mod canvas;

use crate::config::ModelConfig;
use crate::cpu_exec::CpuExec;
use crate::exec::{EngineError, Executor, Out, SlotStep};
#[cfg(feature = "hip")]
use crate::hip_exec::HipExec;
use crate::lookup::{lookup_draft, LookupGate};
use crate::sampler::{Sampler, SamplerParams};
use crate::stop::StopFilter;
#[cfg(feature = "vulkan")]
use crate::vk_exec::VkExec;
use ocak_gguf::GgufFile;
use ocak_kv::{KvFileCache, PagerStats, RadixPager, PAGE_TOKENS};
use ocak_tok::{IncrementalDetokenizer, JsonGrammar, ThinkingGovernor, Tokenizer};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// `eprintln!` when `$log` is set (load-time notes that `fit::assess` keeps quiet).
macro_rules! note {
    ($log:expr, $($t:tt)*) => {
        if $log {
            eprintln!($($t)*)
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Vulkan,
    Hip,
    CpuAvx2,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub backend: BackendKind,
    pub max_ctx: usize,
    pub kv_pages: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            backend: BackendKind::Vulkan,
            max_ctx: 2048,
            kv_pages: 256,
        }
    }
}

/// Which draft model (speculative decoding) a loaded engine uses.
#[derive(Debug, Clone, Default)]
pub enum DraftChoice {
    /// `OCAK_DRAFT_MODEL` / `OCAK_DRAFT_TOKENS` from the environment, if set.
    #[default]
    FromEnv,
    /// No draft model, whatever the environment says.
    Off,
    /// This model, with `tokens` drafted per verify step (default: `OCAK_DRAFT_TOKENS` or 5).
    Model { path: PathBuf, tokens: Option<usize> },
}

/// Output room kept free when an over-long prompt has to be trimmed: the requested `max_tokens`,
/// capped at 1/8 of the window so trimming does not throw away most of the conversation.
fn trim_reserve(max_tokens: usize, max_ctx: usize) -> usize {
    max_tokens.clamp(1, (max_ctx / 8).max(1))
}

/// Keep a short head (system prompt / BOS) plus the most recent tokens when a prompt does not fit
/// in `max_ctx - reserve` (`reserve` = output tokens to leave room for, at least 1).
fn fit_prompt_tokens(tokens: &[u32], max_ctx: usize, reserve: usize) -> (Vec<u32>, usize) {
    if tokens.len() < max_ctx {
        return (tokens.to_vec(), 0);
    }
    let limit = max_ctx.saturating_sub(reserve.max(1)).max(1);
    if tokens.len() <= limit {
        return (tokens.to_vec(), 0);
    }
    let head = (limit / 4).clamp(1, 512);
    let tail = limit - head;
    let mut kept = Vec::with_capacity(limit);
    kept.extend_from_slice(&tokens[..head]);
    kept.extend_from_slice(&tokens[tokens.len() - tail..]);
    (kept, tokens.len() - limit)
}

impl NativeEngine {
    /// Structure-aware trim: keep the system message (or first message) plus the most recent
    /// user turn, dropping whole older turns. Falls back to head+tail when no template markers
    /// are found in the token stream.
    fn fit_prompt_tokens_smart(&self, tokens: &[u32], reserve: usize, ctx: usize) -> (Vec<u32>, usize) {
        const START_MARKERS: &[&str] = &[
            "<|im_start|>",
            "<|start_header_id|>",
            "<|message_user|>",
            "<_user>",
            "<|user|>",
            "<|start|>",
            "<|turn>",
            "<start_of_turn>",
            "<|system|>",
            "[INST]",
        ];
        // Prompts that fit are left alone; once trimming is unavoidable, also free `reserve` tokens
        // for the reply (trimming to max_ctx-1 left room for a single token, so every later turn
        // of an over-long chat ended after one token with finish=length).
        if tokens.len() < ctx {
            return (tokens.to_vec(), 0);
        }
        let limit = ctx.saturating_sub(reserve.max(1)).max(1);
        let mut starts = Vec::new();
        for marker in START_MARKERS {
            let ids = self.tokenizer.encode(marker, false, true);
            if ids.len() == 1 && !starts.contains(&ids[0]) {
                starts.push(ids[0]);
            }
        }
        if starts.is_empty() {
            return fit_prompt_tokens(tokens, ctx, reserve);
        }
        let at: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| starts.contains(t))
            .map(|(i, _)| i)
            .collect();
        if at.len() < 3 {
            return fit_prompt_tokens(tokens, ctx, reserve);
        }
        // at[0]=system, at[1]=first user, at[last]=generation prompt, so at[last-1] starts the
        // most recent user turn. Keep the full system/tools turn up to half the context budget.
        let head_cap = (limit / 2).max(1);
        let head_end = at[1].min(head_cap);
        let mut tail_start = at[at.len() - 2];
        if tail_start <= head_end {
            return fit_prompt_tokens(tokens, ctx, reserve);
        }
        let room = limit - head_end;
        if tokens.len() - tail_start > room {
            if let Some(p) = at.iter().copied().find(|&p| p >= tokens.len() - room && p < at[at.len() - 1]) {
                tail_start = p;
            }
        } else if let Some(p) = at.iter().copied().find(|&p| p > head_end && tokens.len() - p <= room) {
            // Keep as many recent whole turns as fit, not just the latest one.
            tail_start = p.min(tail_start);
        }
        if tokens.len() - tail_start > room {
            tail_start = tokens.len() - room;
        }
        let mut kept = Vec::with_capacity(limit);
        kept.extend_from_slice(&tokens[..head_end]);
        kept.extend_from_slice(&tokens[tail_start..]);
        let trimmed = tokens.len() - kept.len();
        (kept, trimmed)
    }
}

#[derive(Debug, Clone)]
pub struct ThinkingCfg {
    pub max_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct GenRequest {
    pub prompt: std::sync::Arc<str>,
    pub parse_special: bool,
    pub max_tokens: usize,
    pub sampler: SamplerParams,
    pub stop: Vec<String>,
    pub json_mode: bool,
    /// With `json_mode`: constrain the output to this JSON Schema (see `ocak_tok::SchemaGrammar`).
    pub json_schema: Option<std::sync::Arc<serde_json::Value>>,
    /// `Some(k)`: record the log-probability of every generated token and its `k` most likely
    /// alternatives (OpenAI `logprobs` / `top_logprobs`). Turns speculative decoding off for the request.
    pub logprobs: Option<usize>,
    pub thinking: Option<ThinkingCfg>,
    /// Vision-encoder outputs, one per `<|image_pad|>` marker in the prompt (in order). The marker expands to
    /// one KV slot per image token. Image requests skip prefix-cache reuse, speculation and batching.
    pub images: Vec<std::sync::Arc<crate::vision::VisionEmbeds>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Timings {
    pub prompt_n: usize,
    pub cache_n: usize,
    pub prompt_ms: f64,
    pub prompt_per_second: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub predicted_per_second: f64,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
}

/// Log-probability of one generated token under the model's own distribution (before sampling
/// penalties and grammar masks), with its most likely alternatives.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub token: u32,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top: Vec<(u32, Vec<u8>, f32)>,
}

#[derive(Debug, Clone)]
pub struct GenResult {
    pub text: String,
    pub tokens: Vec<u32>,
    /// One entry per generated token when `GenRequest::logprobs` was set (else empty).
    pub logprobs: Vec<TokenLogprob>,
    pub finish_reason: FinishReason,
    /// The caller-supplied stop sequence that ended generation (not part of `text`).
    pub stop_sequence: Option<String>,
    pub timings: Timings,
}

/// Outcome of `NativeEngine::generate_yielding`.
pub enum Generated {
    Done(GenResult),
    /// Stopped between two tokens because another request is waiting: `step_slots` continues it, `close_slot` ends it.
    Slot(Box<ActiveSlot>),
}

/// Allocates KV pages up to position `pos`.
fn ensure_page(pager: &mut RadixPager, pages: &mut Vec<u32>, pos: usize) -> Result<(), EngineError> {
    let need = pos / PAGE_TOKENS + 1;
    while pages.len() < need {
        pages.push(pager.alloc_page().ok_or(EngineError::KvExhausted)?);
    }
    Ok(())
}

/// A single-request generation between two tokens: what `decode_solo` starts from, after a prompt or from a slot.
struct SoloState {
    tokens: Vec<u32>,
    eval_len: usize,
    pages: Vec<u32>,
    has_images: bool,
    cache_keys: Vec<u32>,
    prompt_len: usize,
    cache_n: usize,
    prefill_eval_n: usize,
    prompt_ms: f64,
    t_dec: Instant,
    sampler: Sampler,
    detok: IncrementalDetokenizer,
    json_g: Option<JsonGate>,
    think_gov: Option<ThinkingGovernor>,
    stopf: StopFilter,
    gen_tokens: Vec<u32>,
    full_text: String,
    logits: Vec<f32>,
    lp_out: Vec<TokenLogprob>,
    forced_tok: Option<u32>,
    use_mtp: bool,
    mtp_pos: usize,
    /// `None`: no hidden row to draft from yet, the first step runs without a draft.
    hidden: Option<Vec<f32>>,
    mtp_drafted: usize,
    mtp_accepted: usize,
    use_dflash: bool,
    /// Turn-start or end-of-prompt snapshot for the next turn.
    pending_snap: Option<(Vec<u32>, Vec<u8>)>,
}

/// Where an image's patch tokens start in the expanded prompt, and which request image it is.
struct ImageSpan {
    start: usize,
    image: usize,
}

pub struct NativeEngine {
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    exec: Box<dyn Executor>,
    mtp: Option<crate::mtp::MtpDrafter>,
    /// The executor's own MTP drafter (Qwen4) is attached and has verify state.
    native_mtp: bool,
    /// Small same-vocabulary model that proposes tokens for batched verification (`OCAK_DRAFT_MODEL`).
    draft: Option<Box<NativeEngine>>,
    /// DFlash / DFlash-2 block-diffusion drafter (`dflash-*.gguf` sibling or `OCAK_DFLASH_MODEL`).
    #[cfg(feature = "vulkan")]
    dflash: Option<crate::dflash::DFlashDrafter>,
    /// Most drafted tokens per verify step (`LOOKUP_MAX_DRAFTS` without a draft model).
    draft_cap: usize,
    pager: RadixPager,
    pager_epoch: u64,
    /// Recurrent-state snapshots at page-aligned prompt prefixes (hybrid models only).
    rec: RecSnapCache,
    rec_ok: bool,
    rec_every: usize,
    rec_min: usize,
    /// Free recurrent-state slot ids for hybrid multi-slot decoding.
    rec_slot_free: Vec<usize>,
    rec_slot_next: usize,
    /// A hybrid prompt is being evaluated chunk by chunk and owns the executor's working recurrent state.
    hybrid_pending: bool,
    /// Xing / Inkling keep one linear KV cache (no radix pages): the tokens whose KV (and, for
    /// Inkling, conv state) it holds after the last completed request, for prefix reuse.
    linear_cached: Vec<u32>,
    /// SWA ring pool plan and lease bookkeeping (Gemma 3/4 on Vulkan); `None` when KV pages cover every layer.
    swa: Option<(crate::swa_pool::SwaPlan, crate::swa_pool::SwaLeases)>,
    /// The SWA lease of the single-sequence (`generate`) path while it runs.
    swa_solo: Option<usize>,
    /// Inkling: the conv-history state right after the last prompt's prefill (tokens, blob), valid while the
    /// generation after it stayed short enough not to wrap the sliding-window KV ring.
    linear_snap: Option<(Vec<u32>, Vec<u8>)>,
    /// The executor exports its linear state (`export_linear_state`), so snapshots can be taken; probed at load.
    linear_export: bool,
    /// Earlier sequences parked in host memory (Qwen4): a request that cannot use the live state parks it first, and one
    /// that extends a parked sequence brings it back instead of evaluating its prompt again (`swap_in_parked`).
    parked: Vec<ParkedSeq>,
    park_next: usize,
    park_clock: u64,
    /// Rollbacks done by `rollback_verify` (a generation that stopped right after a verify); read by tests.
    verify_stop_rollbacks: usize,
    prompt_lookup: bool,
    /// Which prompt-lookup drafts are worth a verify on this model.
    lookup_gate: LookupGate,
    /// Times the drafts of a model that drafts for itself (`Executor::self_draft`).
    self_gate: crate::draft_gate::DraftGate,
    /// Drafted tokens per verify whose state is reserved (speculative decoding limit).
    verify_cap: usize,
    max_ctx: usize,
    backend_name: String,
    kv_format: &'static str,
    vram_bytes: u64,
    kv_cache_path: Option<PathBuf>,
    kv_cache_loaded: bool,
    /// The disk KV cache, read once and kept resident so every request can restore its own prefix.
    kv_file: Option<KvFileCache>,
    model_path: PathBuf,
    model_len: u64,
    /// Which RoPE frequency-factor tensor the model runs with (its data offset; Phi-3 LongRoPE picks the short or the
    /// long set from the context size), so cached K rotated with one set is never restored under the other.
    rope_factors: Option<u64>,
}

impl NativeEngine {
    pub fn load(path: impl AsRef<Path>, opts: EngineOptions) -> Result<Self, EngineError> {
        Self::load_with(path, opts, DraftChoice::FromEnv)
    }

    /// Like `load`, with an explicit draft-model choice (per-model presets).
    pub fn load_with_draft(path: impl AsRef<Path>, opts: EngineOptions, draft: DraftChoice) -> Result<Self, EngineError> {
        Self::load_with(path, opts, draft)
    }

    fn load_with(path: impl AsRef<Path>, opts: EngineOptions, draft_choice: DraftChoice) -> Result<Self, EngineError> {
        let model_path = std::fs::canonicalize(path.as_ref()).unwrap_or_else(|_| path.as_ref().to_path_buf());
        let mut gf = GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?;
        if gf
            .arch_u64("rope.scaling.original_context_length")
            .is_some_and(|orig| opts.max_ctx as u64 > orig)
        {
            gf.select_longrope();
        }
        let g = Arc::new(gf);
        let cfg = ModelConfig::from_gguf(&g)?;
        let mut opts = opts;
        opts.backend = effective_backend(&g, &cfg, opts.backend, true);
        let tokenizer = Tokenizer::from_gguf(&g).map_err(|e| EngineError::Gguf(e.to_string()))?;
        // Draft model for speculative decoding: loaded first so it gets its VRAM before the target
        // sizes its own placement (a target that has to spill anyway loses at most a layer).
        let wants_draft = match &draft_choice {
            DraftChoice::FromEnv => std::env::var_os("OCAK_DRAFT_MODEL").is_some_and(|v| !v.is_empty()),
            DraftChoice::Off => false,
            DraftChoice::Model { .. } => true,
        };
        if wants_draft && cfg.is_hybrid {
            eprintln!("ocak: draft model ignored: draft models are not supported on hybrid (recurrent) models yet");
        }
        let draft = if wants_draft && !cfg.is_hybrid {
            load_draft_model(&draft_choice, &tokenizer, &opts)
        } else {
            None
        };
        let prompt_lookup_on = std::env::var("OCAK_PROMPT_LOOKUP").map(|v| v != "0").unwrap_or(true);
        let draft_cap = if draft.is_some() {
            match &draft_choice {
                DraftChoice::Model { tokens: Some(t), .. } => (*t).clamp(1, 12),
                _ => draft_tokens_per_step(),
            }
        } else if !cfg.is_hybrid && matches!(opts.backend, BackendKind::Vulkan) && prompt_lookup_on {
            LOOKUP_MAX_DRAFTS_ADAPTIVE
        } else {
            LOOKUP_MAX_DRAFTS
        };
        // The executor sizes its verify buffers at construction: give it room for the drafts.
        #[cfg(feature = "vulkan")]
        let has_dflash = draft.is_none()
            && (!cfg.is_hybrid || cfg.arch == "lfm3")
            && matches!(opts.backend, BackendKind::Vulkan)
            && crate::dflash::has_dflash_for(&model_path);
        #[cfg(not(feature = "vulkan"))]
        let has_dflash = false;
        #[cfg(feature = "vulkan")]
        let self_drafts = match opts.backend {
            BackendKind::Vulkan => crate::vk_exec::mask_drafts(&cfg),
            _ => 0,
        };
        #[cfg(not(feature = "vulkan"))]
        let self_drafts = 0usize;
        let mut draft_cap = draft_cap;
        crate::exec::set_max_verify(if draft.is_some() {
            draft_cap + 1
        } else if has_dflash {
            if cfg.is_hybrid {
                HYBRID_DFLASH_DRAFTS + 1
            } else {
                16
            }
        } else if self_drafts > 0 {
            self_drafts + 1
        } else if !cfg.is_hybrid && matches!(opts.backend, BackendKind::Vulkan) && prompt_lookup_on {
            LOOKUP_MAX_DRAFTS_ADAPTIVE + 1
        } else {
            0
        });
        let MemPlan {
            n_cpu_moe,
            hip_kv_mode,
            swa_plan,
            n_pages,
            max_ctx,
            kv_format,
            kv_bytes,
            ..
        } = plan_memory(
            &g,
            &cfg,
            opts.backend,
            opts.max_ctx,
            opts.kv_pages,
            placement_free_vram(opts.backend),
            true,
        )?;
        let vram_bytes = g.file_len() + kv_bytes + 32 * 1024 * 1024;
        // Phi-3 LongRoPE: the factor set follows the context actually used (the clamps above may have shrunk the
        // requested one below the original training context).
        let mut g = g;
        if let Some(orig) = g.arch_u64("rope.scaling.original_context_length") {
            match Arc::get_mut(&mut g) {
                Some(gm) => gm.set_longrope(max_ctx as u64 > orig),
                None => eprintln!("ocak: LongRoPE factors kept for the requested context (model file shared)"),
            }
        }
        let mut exec: Box<dyn Executor> = if cfg.arch.starts_with("nemotron_h") {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::nemotron_h_vk::NemotronHVkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    // Mamba2 shapes beyond the Vulkan kernels (head_dim > 64, d_state > 128) run on the CPU.
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("ocak: {why}; using the CPU executor");
                        Box::new(crate::nemotron_h_exec::NemotronHCpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::nemotron_h_exec::NemotronHCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "dory2" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::dory2_vk::Dory2VkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("ocak: {why}; using the CPU executor");
                        Box::new(crate::dory2_exec::Dory2CpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::dory2_exec::Dory2CpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "zaya1" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::zaya_vk::ZayaVkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("ocak: {why}; using the CPU executor");
                        Box::new(crate::zaya_exec::ZayaCpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::zaya_exec::ZayaCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::delta_mla_vk::DeltaMlaVkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("ocak: {why}; using the CPU executor");
                        Box::new(crate::delta_mla_exec::DeltaMlaCpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::delta_mla_exec::DeltaMlaCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "nemochonk" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => Box::new(crate::nemochonk_vk::NemoChonkVkExec::new(Arc::clone(&g), max_ctx)?),
                _ => Box::new(crate::nemochonk_exec::NemoChonkCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "qwen4exp" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => Box::new(crate::qwen4_vk::Qwen4VkExec::new(Arc::clone(&g), max_ctx)?),
                #[cfg(feature = "hip")]
                BackendKind::Hip => match crate::qwen4_hip::Qwen4HipExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => {
                        eprintln!("ocak: qwen4exp running on native HIP graph executor (ROCm)");
                        Box::new(e)
                    }
                    Err(e) => {
                        #[cfg(feature = "vulkan")]
                        {
                            eprintln!("ocak: qwen4 HIP fast path unavailable ({e}); using Vulkan executor");
                            Box::new(crate::qwen4_vk::Qwen4VkExec::new(Arc::clone(&g), max_ctx)?)
                        }
                        #[cfg(not(feature = "vulkan"))]
                        {
                            eprintln!("ocak: qwen4 HIP fast path unavailable ({e}); using CPU reference executor");
                            Box::new(crate::qwen4_exec::Qwen4Exec::new(Arc::clone(&g), max_ctx)?)
                        }
                    }
                },
                _ => Box::new(crate::qwen4_exec::Qwen4Exec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
            match opts.backend {
                #[cfg(feature = "hip")]
                BackendKind::Hip if cfg.arch == "xing4_0" => {
                    Box::new(crate::xing_hip::XingHipExec::new(Arc::clone(&g), max_ctx, n_cpu_moe)?)
                }
                #[cfg(not(feature = "hip"))]
                BackendKind::Hip if cfg.arch == "xing4_0" => return Err(EngineError::Backend("hip feature disabled".into())),
                _ => Box::new(crate::xing_exec::XingExec::new(
                    Arc::clone(&g),
                    opts.backend == BackendKind::Vulkan,
                    max_ctx,
                    n_cpu_moe,
                )?),
            }
        } else if cfg.arch == "inkling2_loop" {
            // 24 physical MoE layers (~14.8 GB NVFP4): keep 12 on RX 6700 XT VRAM (~7.4 GB) + 12 GTT/CPU
            match opts.backend {
                #[cfg(feature = "hip")]
                BackendKind::Hip => Box::new(crate::inkling_hip::InklingHipExec::new(Arc::clone(&g), max_ctx, n_cpu_moe)?),
                #[cfg(not(feature = "hip"))]
                BackendKind::Hip => return Err(EngineError::Backend("hip feature disabled".into())),
                #[cfg(feature = "vulkan")]
                _ => Box::new(crate::inkling_exec::InklingExec::new(
                    Arc::clone(&g),
                    opts.backend == BackendKind::Vulkan,
                    max_ctx,
                    n_cpu_moe,
                )?),
                #[cfg(not(feature = "vulkan"))]
                _ => return Err(EngineError::Backend("inkling2_loop needs the vulkan or hip feature".into())),
            }
        } else {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => Box::new(VkExec::new(Arc::clone(&g), cfg.clone(), n_pages, n_cpu_moe, swa_plan.clone())?),
                #[cfg(not(feature = "vulkan"))]
                BackendKind::Vulkan => return Err(EngineError::Backend("vulkan feature disabled".into())),
                #[cfg(feature = "hip")]
                BackendKind::Hip => Box::new(HipExec::new(
                    Arc::clone(&g),
                    cfg.clone(),
                    n_pages,
                    hip_kv_mode,
                    swa_plan.clone(),
                    n_cpu_moe,
                )?),
                #[cfg(not(feature = "hip"))]
                BackendKind::Hip => return Err(EngineError::Backend("hip feature disabled".into())),
                BackendKind::CpuAvx2 => Box::new(CpuExec::new(Arc::clone(&g), cfg.clone(), n_pages)?),
            }
        };
        let backend_name = exec.name();
        let swa = exec.swa_plan().cloned().map(|p| {
            let leases = crate::swa_pool::SwaLeases::new(p.n_leases);
            (p, leases)
        });
        let mut mtp = if matches!(opts.backend, BackendKind::Vulkan | BackendKind::Hip) {
            crate::mtp::MtpDrafter::try_load(Arc::clone(&g), cfg.clone(), max_ctx)
                .ok()
                .flatten()
        } else {
            None
        };
        // Experimental: borrow the NextN MTP head from another GGUF of the same base model when
        // this file has none (e.g. a quant whose converter dropped blk.{n_layer}).
        if mtp.is_none() && matches!(opts.backend, BackendKind::Vulkan | BackendKind::Hip) {
            if let Ok(path) = std::env::var("OCAK_MTP_FROM") {
                match load_foreign_mtp(&path, &cfg, max_ctx) {
                    Ok(m) => {
                        eprintln!("ocak: MTP head borrowed from {path}");
                        mtp = Some(m);
                    }
                    Err(e) => eprintln!("ocak: OCAK_MTP_FROM={path} not usable: {e}"),
                }
            }
        }
        #[cfg(feature = "vulkan")]
        if let (Some(m), Some((ctx, hb, hty, hk, hm))) = (mtp.as_mut(), exec.mtp_gpu_shared()) {
            if let Err(e) = m.attach_gpu(ctx, hb, hty, hk, hm) {
                eprintln!("ocak: MTP head could not be placed on the GPU ({e}); drafting on CPU");
            }
        }
        #[cfg(feature = "hip")]
        if let (Some(m), Some(shared)) = (mtp.as_mut(), exec.mtp_hip_shared()) {
            // Overcommitting VRAM makes amdgpu evict buffers to GTT and every kernel thrashes
            // (27B Q2_K: 3 tok/s with MTP vs 28 without), so only attach when the head fits.
            let need = m.hip_bytes() + exec.mtp_hip_verify_bytes();
            let free = vram_free_bytes();
            if std::env::var("OCAK_MTP_PROFILE").is_ok() {
                eprintln!(
                    "[mtp-profile] hip head + verify {} MiB, VRAM free {} MiB",
                    need >> 20,
                    free.unwrap_or(0) >> 20
                );
            }
            if ocak_hip::fast_math_enabled() {
                // -ffast-math matmul kernels round the verify path differently from the strict
                // fused decode kernels, so greedy output would change with MTP on.
                eprintln!("ocak: MTP disabled: OCAK_HIP_FAST_MATH breaks lossless speculative decoding");
                mtp = None;
            } else if free.is_some_and(|f| f < need + HIP_MTP_MARGIN) {
                eprintln!(
                    "ocak: MTP disabled: it needs {} MiB, only {} MiB VRAM free",
                    need >> 20,
                    free.unwrap_or(0) >> 20
                );
                mtp = None;
            } else if let Err(e) = m.attach_hip(shared) {
                eprintln!("ocak: MTP disabled: head could not be placed on the GPU ({e})");
                mtp = None;
            }
        }
        // Reserve the speculative-verify state now (see `Executor::reserve_verify_state`).
        let mut verify_cap = 0usize;
        draft_cap = draft_cap.max(exec.self_drafts());
        if mtp.is_some() {
            // Reserve only the configured draft count (same default/clamp as `n_drafts` in generate
            // and `mtp_hip_verify_bytes`); a hardcoded 3 allocated an extra recurrent snapshot.
            let want = std::env::var("OCAK_MTP_DRAFTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 3);
            verify_cap = exec.reserve_verify_state(want);
            if verify_cap == 0 {
                eprintln!("ocak: MTP disabled: no VRAM left for its verify state");
                mtp = None;
            }
        }
        if mtp.is_none() {
            #[cfg(feature = "hip")]
            let room = {
                // amdgpu evicts to GTT instead of failing an allocation, so check free VRAM first.
                let need = exec.mtp_hip_verify_bytes();
                !matches!(opts.backend, BackendKind::Hip) || vram_free_bytes().is_none_or(|f| f >= need + HIP_MTP_MARGIN)
            };
            #[cfg(not(feature = "hip"))]
            let room = true;
            verify_cap = if room { exec.reserve_verify_state(draft_cap) } else { 0 };
        }
        let mut native_mtp = mtp.is_none() && exec.native_mtp();
        if native_mtp {
            let want = std::env::var("OCAK_MTP_DRAFTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 3);
            verify_cap = exec.reserve_verify_state(want);
            if verify_cap == 0 {
                eprintln!("ocak: MTP disabled: no room for its verify state");
                native_mtp = false;
            }
        }
        #[cfg(feature = "vulkan")]
        let dflash = if mtp.is_none() && !native_mtp && draft.is_none() && has_dflash {
            exec.dflash_gpu_shared().and_then(|shared| {
                let mut df = crate::dflash::DFlashDrafter::try_load(&model_path, cfg.n_embd, cfg.n_vocab, cfg.n_layer, shared)?;
                if cfg.is_hybrid {
                    df.short_drafts(HYBRID_DFLASH_DRAFTS);
                }
                exec.set_layer_taps(df.target_layers(), df.sliding_window());
                draft_cap = df.max_drafts();
                verify_cap = exec.reserve_verify_state(draft_cap);
                Some(df)
            })
        } else {
            None
        };
        let cfg_hybrid = cfg.is_hybrid;
        let rec_ok = cfg_hybrid && rec_budget_bytes() > 0 && exec.supports_recurrent_export();
        // CPU fallbacks of these executors keep no exportable state: no snapshots (and no prefill split for one).
        let linear_export =
            cfg_hybrid && !rec_ok && (turn_snap_arch(&cfg.arch) || cfg.arch == "nemochonk") && exec.export_linear_state()?.is_some();
        let rec_budget = rec_budget_bytes();
        Ok(Self {
            cfg,
            tokenizer,
            exec,
            mtp,
            native_mtp,
            pager: RadixPager::new(n_pages),
            pager_epoch: 0,
            rec_ok,
            rec: RecSnapCache::new(rec_budget),
            rec_every: rec_every_tokens(),
            rec_min: rec_min_tokens(),
            rec_slot_free: Vec::new(),
            rec_slot_next: 0,
            hybrid_pending: false,
            linear_cached: Vec::new(),
            swa,
            swa_solo: None,
            linear_snap: None,
            linear_export,
            parked: Vec::new(),
            park_next: 0,
            park_clock: 0,
            verify_stop_rollbacks: 0,
            verify_cap,
            prompt_lookup: std::env::var("OCAK_PROMPT_LOOKUP").map(|v| v != "0").unwrap_or(true),
            lookup_gate: LookupGate::default(),
            self_gate: Default::default(),
            draft,
            #[cfg(feature = "vulkan")]
            dflash,
            draft_cap,
            max_ctx,
            backend_name,
            kv_format,
            vram_bytes,
            kv_cache_path: std::env::var("OCAK_KV_CACHE_FILE")
                .ok()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            kv_cache_loaded: false,
            kv_file: None,
            model_len: g.file_len(),
            rope_factors: g.tensor("rope_freqs.weight").map(|t| t.offset),
            model_path,
        })
    }

    /// Greedy continuation of `ctx` (already tokenized, special tokens included) by up to `k` tokens, for
    /// use as speculative drafts. The draft model's prefix cache keeps the KV of everything it has seen, so
    /// repeated calls over a growing context only evaluate the new tokens. Empty on any error.
    fn draft_tokens(&mut self, ctx: &[u32], k: usize) -> Vec<u32> {
        let req = GenRequest {
            prompt: "".into(),
            parse_special: false,
            max_tokens: k,
            sampler: SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let _ = self.exec.set_rope_delta(0);
        self.generate_impl(&req, Some(ctx), |_, _| true, None)
            .map(|g| self.finished(g))
            .map(|r| r.tokens)
            .unwrap_or_default()
    }

    /// Attaches `path` as a draft model after loading (same effect as `OCAK_DRAFT_MODEL` at load, but
    /// the verify capacity is whatever the executor already has, and the draft loads after the target
    /// has taken its VRAM). Not supported on hybrid models or when the vocabularies are incompatible.
    pub fn attach_draft_model(&mut self, path: impl AsRef<Path>, opts: EngineOptions) -> Result<(), EngineError> {
        if self.cfg.is_hybrid {
            return Err(EngineError::Unsupported("draft models on hybrid (recurrent) models".into()));
        }
        if self.verify_cap == 0 {
            return Err(EngineError::Unsupported("this model has no speculative-verify capacity".into()));
        }
        let d = build_draft_model(path.as_ref(), &self.tokenizer, &opts)?;
        self.draft_cap = LOOKUP_MAX_DRAFTS.max(draft_tokens_per_step()).min(self.verify_cap);
        self.draft = Some(d);
        Ok(())
    }

    /// Detaches the draft model (if any).
    pub fn detach_draft_model(&mut self) {
        self.draft = None;
    }

    /// Enables or disables prompt-lookup speculative decoding (on by default).
    pub fn set_prompt_lookup(&mut self, on: bool) {
        self.prompt_lookup = on;
    }
    /// Shortest prompt (tokens) that gets recurrent-state snapshots on hybrid models.
    pub fn set_rec_snap_min(&mut self, tokens: usize) {
        self.rec_min = tokens;
    }
    /// Draft for the pair (`h`, `tok`) at drafter slot `pos` (the drafter's own or the executor's).
    fn dr_draft(&mut self, h: &[f32], tok: u32, pos: usize) -> Option<u32> {
        if let Some(m) = self.mtp.as_mut() {
            m.draft_token(h, tok, pos).ok()
        } else if self.native_mtp {
            self.exec.mtp_draft(Some(h), tok, pos).ok()
        } else {
            None
        }
    }

    /// Next chained draft from the previous draft's own state.
    fn dr_chain(&mut self, tok: u32, pos: usize) -> Option<u32> {
        if let Some(m) = self.mtp.as_mut() {
            m.draft_token_chain(tok, pos).ok()
        } else if self.native_mtp {
            self.exec.mtp_draft(None, tok, pos).ok()
        } else {
            None
        }
    }

    /// Feeds one accepted pair to the drafter's KV; true when it was taken.
    fn dr_warm(&mut self, h: &[f32], tok: u32, pos: usize) -> bool {
        if let Some(m) = self.mtp.as_mut() {
            m.warmup_kv(h, tok, pos).is_ok()
        } else if self.native_mtp {
            self.exec.mtp_warm(&[h.to_vec()], &[tok], pos).is_ok_and(|n| n == 1)
        } else {
            false
        }
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() || self.native_mtp
    }
    /// Overrides `OCAK_KV_CACHE_FILE` (disk-backed prefix cache) for this engine.
    pub fn set_kv_cache_file(&mut self, path: Option<PathBuf>) {
        self.kv_cache_path = path;
        self.kv_cache_loaded = false;
        self.kv_file = None;
    }
    /// Whether several requests can be decoded together (dense models; hybrid models when the
    /// executor keeps per-sequence recurrent state).
    pub fn supports_multi_slot(&self) -> bool {
        self.cfg.canvas.is_none() && (!self.cfg.is_hybrid || self.exec.supports_hybrid_slots())
    }
    /// Hybrid models run a lone request through `generate` (MTP, prompt lookup, ...) and only use
    /// slots when requests are actually concurrent. So do dense ones if `req` can use drafts.
    ///
    /// When another request arrives, the running one moves to a slot between two tokens (`generate_yielding`).
    /// `OCAK_HYBRID_SOLO=0` sends every request through the slot path instead (no MTP / prompt lookup).
    pub fn slots_only_when_concurrent(&self, req: &GenRequest) -> bool {
        static SOLO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let solo = *SOLO.get_or_init(|| !matches!(std::env::var("OCAK_HYBRID_SOLO").as_deref(), Ok("0" | "false")));
        // A draft model or a DFlash drafter also lives on the single-request path (they only exist in `generate`).
        let drafter = self.draft.is_some() || self.has_dflash();
        // So do prompt lookup and a model's own drafts. An image request would not move to a slot from there.
        let lookup = (self.prompt_lookup || self.exec.self_drafts() > 0)
            && self.verify_cap > 0
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
            && req.images.is_empty();
        (self.cfg.is_hybrid || drafter || lookup) && solo
    }

    fn has_dflash(&self) -> bool {
        #[cfg(feature = "vulkan")]
        return self.dflash.is_some();
        #[cfg(not(feature = "vulkan"))]
        false
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }
    pub fn kv_format(&self) -> &'static str {
        self.kv_format
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    /// Tokens the executor's caches hold room for now (`max_ctx` unless they grow on demand).
    /// Running totals of the routed-expert VRAM caches since load (None without one).
    pub fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        self.exec.expert_cache_totals()
    }

    pub fn kv_capacity(&self) -> usize {
        self.exec.kv_capacity().unwrap_or(self.max_ctx)
    }
    pub fn kv_pages(&self) -> usize {
        self.pager.capacity()
    }
    pub fn estimated_vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
    pub fn pager_stats(&self) -> PagerStats {
        self.pager.stats()
    }
    /// Persists all cached KV prefixes into a compressed disk cache.
    /// Whether every KV-writing layer has the same `(n_head_kv, head_dim)`. The disk KV cache stores one
    /// uniform row width per layer, so mixed-geometry models (Gemma 4) cannot use it.
    fn kv_geometry_uniform(&self) -> bool {
        // Sliding-window layers live in a per-sequence ring, not in addressable pages: nothing to persist.
        if self.swa.is_some() {
            return false;
        }
        let mut geom = None;
        for k in &self.cfg.layer_kinds {
            if let crate::config::LayerKind::FullAttn {
                n_head_kv,
                head_dim,
                writes_kv: true,
                ..
            } = *k
            {
                match geom {
                    None => geom = Some((n_head_kv, head_dim)),
                    Some(g) if g != (n_head_kv, head_dim) => return false,
                    _ => {}
                }
            }
        }
        true
    }

    pub fn save_kv_cache(&self, path: &Path) -> Result<usize, EngineError> {
        if self.cfg.is_hybrid || !self.kv_geometry_uniform() {
            return Ok(0);
        }
        let mut cache = KvFileCache::open(path, 512 * 1024 * 1024, &self.kv_cache_id());
        let kv_dim = self.cfg.kv_dim();
        let per_layer = 2 * PAGE_TOKENS * kv_dim;
        let mut page = vec![0f32; per_layer * self.cfg.n_kv_layers];
        let mut saved = 0;
        for (prefix, pid) in self.pager.export_cached() {
            for layer in 0..self.cfg.n_kv_layers {
                self.exec
                    .export_kv_page(layer, pid, kv_dim, &mut page[layer * per_layer..(layer + 1) * per_layer])?;
            }
            if cache.put(&prefix, &page) {
                saved += 1;
            }
        }
        cache.flush().map_err(|e| EngineError::Backend(format!("KV cache write: {e}")))?;
        Ok(saved)
    }

    /// Whether the prompt ends inside an open `<think>` block (opened by the chat template for
    /// the model to continue), i.e. its last `<think>` comes after its last `</think>`.
    fn prompt_in_think(&self, tokens: &[u32]) -> bool {
        let (Some(open), Some(close)) = (self.tokenizer.token_id("<think>"), self.tokenizer.token_id("</think>")) else {
            return false;
        };
        let last_open = tokens.iter().rposition(|&t| t == open);
        let last_close = tokens.iter().rposition(|&t| t == close);
        last_open.is_some() && last_open > last_close
    }

    /// Identity stamped into the disk KV cache: pages are only valid for the same model file, KV layout (format, layer
    /// count, row width) and RoPE frequency factors.
    fn kv_cache_id(&self) -> String {
        let mut id = format!(
            "{}|{}|{}|{}|{}|{}",
            self.model_path.display(),
            self.model_len,
            self.cfg.arch,
            self.kv_format,
            self.cfg.n_kv_layers,
            self.cfg.kv_dim()
        );
        // Only models with frequency factors get the extra field, so existing cache files of other models stay valid.
        if let Some(off) = self.rope_factors {
            id.push_str(&format!("|rope@{off}"));
        }
        id
    }

    /// Restores cached prefix pages beyond what the radix tree already holds for `tokens` (the cache keys of the
    /// prompt: the tokens, or the image-aware keys). Pages are restored in depth order (16, 32, ... tokens) and
    /// inserted as one radix chain, so every page lands under the node for its own token range; restoring stops
    /// at the first missing depth. The file is read once and kept resident; returns the pages restored.
    pub fn load_kv_cache(&mut self, path: &Path, tokens: &[u32]) -> Result<usize, EngineError> {
        if self.cfg.is_hybrid || !self.kv_geometry_uniform() {
            // Hybrid models never reuse KV prefixes (their recurrent state is not cached); mixed-geometry
            // models (Gemma 4) have no uniform page layout to restore into.
            return Ok(0);
        }
        if !self.kv_cache_loaded {
            self.kv_cache_loaded = true;
            let cache = KvFileCache::open(path, 512 * 1024 * 1024, &self.kv_cache_id());
            eprintln!("ocak: KV cache {} entries from {}", cache.len(), path.display());
            self.kv_file = Some(cache);
        }
        if self.kv_file.as_ref().is_none_or(|c| c.is_empty()) {
            return Ok(0);
        }
        let kv_dim = self.cfg.kv_dim();
        let per_layer = 2 * PAGE_TOKENS * kv_dim;
        let mut page = vec![0f32; per_layer * self.cfg.n_kv_layers];
        // Leave the last token to the forward pass (it needs logits), like prefix matching does.
        let max_depth = tokens.len().saturating_sub(1) / PAGE_TOKENS;
        // Pages the radix tree already has (these hold a reference, so allocation never evicts them).
        let pm = self.pager.match_prefix(&tokens[..max_depth * PAGE_TOKENS]);
        let have = pm.pages.len();
        let mut chain = pm.pages;
        let mut result = Ok(());
        for depth in have + 1..=max_depth {
            let hit = self
                .kv_file
                .as_ref()
                .is_some_and(|c| c.get(&tokens[..depth * PAGE_TOKENS], &mut page));
            if !hit {
                break;
            }
            let Some(pid) = self.pager.alloc_page() else { break };
            chain.push(pid);
            for layer in 0..self.cfg.n_kv_layers {
                if let Err(e) = self
                    .exec
                    .import_kv_page(layer, pid, kv_dim, &page[layer * per_layer..(layer + 1) * per_layer])
                {
                    result = Err(e);
                    break;
                }
            }
            if result.is_err() {
                chain.pop();
                self.pager.release(&[pid]);
                break;
            }
        }
        let restored = chain.len() - have;
        if restored > 0 {
            self.pager.insert_prefix(&tokens[..chain.len() * PAGE_TOKENS], &chain);
        }
        self.pager.release(&chain);
        result.map(|_| restored)
    }

    pub fn clear_kv(&mut self) {
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut() {
            df.reset();
        }
        let _ = self.exec.take_layer_taps();
        if let Some(path) = self.kv_cache_path.clone() {
            eprintln!("ocak: saving KV cache to {}", path.display());
            if let Err(e) = self.save_kv_cache(&path) {
                eprintln!("ocak: could not save KV cache to {}: {e}", path.display());
            }
        }
        self.pager.clear();
        self.rec.clear();
        self.linear_cached.clear();
        self.linear_snap = None;
        for p in std::mem::take(&mut self.parked) {
            self.exec.drop_parked(p.id);
        }
        self.pager_epoch = self.pager_epoch.wrapping_add(1);
        self.kv_cache_loaded = false;
        self.kv_file = None;
    }

    /// Capacity and grace period (ms) for returning a grown context to its base once the batch
    /// loop drains. `None` when the executor does not shrink on idle or a KV cache file is in use.
    pub fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        // A pending prompt owns the working state. Never discard it or a file-backed cache.
        if self.hybrid_pending || self.kv_cache_path.is_some() {
            return None;
        }
        self.exec.idle_shrink_target()
    }

    /// After all slots have been released, drop reusable KV/prefix state and return a grown
    /// context to its base. Call only when no sequence or prompt is live: shrinking reallocates KV,
    /// and no page, snapshot or parked state may outlive the old contents.
    pub fn release_idle_context(&mut self) -> Result<bool, EngineError> {
        let Some((target, _)) = self.idle_shrink_target() else {
            return Ok(false);
        };
        // Reuse normal invalidation, including draft state, layer taps and the pager epoch.
        self.clear_kv();
        self.exec.reserve_context(0, true)?;
        Ok(self.kv_capacity() == target)
    }

    /// Allocates `n` KV pages, releasing the ones already taken if the pool runs out.
    fn alloc_pages(&mut self, n: usize) -> Result<Vec<u32>, EngineError> {
        let mut pages = Vec::with_capacity(n);
        for _ in 0..n {
            match self.pager.alloc_page() {
                Some(p) => pages.push(p),
                None => {
                    self.pager.release(&pages);
                    return Err(EngineError::KvExhausted);
                }
            }
        }
        Ok(pages)
    }

    /// Runs `f`, a forward pass from position 0 outside any chat sequence (embeddings, parity evaluation), so that it
    /// cannot corrupt what later requests reuse: it overwrites the recurrent state and, on the linear-KV executors
    /// (Qwen4, Xing, Inkling), the position-indexed KV, so the in-place and snapshot resume points are dropped; and it
    /// writes its sliding-window keys into a lease of its own instead of a retained one a continuation would adopt.
    fn scratch_eval<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, EngineError>) -> Result<T, EngineError> {
        self.linear_cached.clear();
        self.linear_snap = None;
        let lease = match &mut self.swa {
            Some((_, leases)) => Some(leases.acquire().ok_or(EngineError::SlotsBusy)?),
            None => None,
        };
        if let Some(l) = lease {
            self.exec.set_swa_lease(l);
        }
        let r = f(self);
        self.swa_end(lease, None);
        r
    }

    /// Evaluates `tokens` and returns `(logits, final_hidden)` (used by MTP drafter verification).
    pub fn eval_logits_and_hidden(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        self.scratch_eval(|e| e.eval_logits_and_hidden_inner(tokens))
    }

    fn eval_logits_and_hidden_inner(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let mut res = Ok(());
        for (pos, &tok) in tokens.iter().enumerate() {
            let is_last = pos + 1 == tokens.len();
            if let Err(e) = self.exec.forward(
                tok,
                pos,
                &pages,
                Out {
                    logits: is_last,
                    hidden: is_last,
                },
            ) {
                res = Err(e);
                break;
            }
        }
        let out = (self.exec.logits().to_vec(), self.exec.hidden().to_vec());
        self.pager.release(&pages);
        res?;
        Ok(out)
    }

    /// Evaluates `tokens` from scratch and returns the final token's logits (used by parity tests).
    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::Context("empty token sequence".into()));
        }
        self.scratch_eval(|e| e.eval_logits_inner(tokens))
    }

    fn eval_logits_inner(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let res = self.exec.forward_batch(
            tokens,
            0,
            &pages,
            Out {
                logits: true,
                hidden: false,
            },
        );
        let logits = self.exec.logits().to_vec();
        self.pager.release(&pages);
        res?;
        Ok(logits)
    }

    /// Evaluates `tokens` once and calls `f(pos, logits)` after each of the `steps` tokens from every depth in `depths`
    /// (ascending): the prediction for `tokens[pos + 1]` with `pos + 1` tokens of context.
    pub fn eval_at_depths(
        &mut self,
        tokens: &[u32],
        depths: &[usize],
        steps: usize,
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        self.scratch_eval(|e| {
            e.exec.reset_recurrent()?;
            let _ = e.exec.set_rope_delta(0);
            let pages = e.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
            let mut at = 0;
            let mut run = || -> Result<(), EngineError> {
                for &d in depths {
                    if d > at {
                        let out = Out {
                            logits: false,
                            hidden: false,
                        };
                        e.exec.forward_batch(&tokens[at..d], at, &pages, out)?;
                        at = d;
                    }
                    for _ in 0..steps.min(tokens.len().saturating_sub(at + 1)) {
                        let out = Out {
                            logits: true,
                            hidden: false,
                        };
                        e.exec.forward(tokens[at], at, &pages, out)?;
                        f(at, e.exec.logits());
                        at += 1;
                    }
                }
                Ok(())
            };
            let r = run();
            e.pager.release(&pages);
            r
        })
    }

    /// Mean-pooled, L2-normalized hidden state of `text`, plus the number of tokens it ran.
    pub fn embed_text(&mut self, text: &str) -> Result<(Vec<f32>, usize), EngineError> {
        self.scratch_eval(|e| e.embed_text_inner(text))
    }

    fn embed_text_inner(&mut self, text: &str) -> Result<(Vec<f32>, usize), EngineError> {
        let mut tokens = self.tokenizer.encode(text, true, false);
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_tokens(&tokens)?;
        if tokens.len() > self.max_ctx {
            tokens.truncate(self.max_ctx);
        }
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let mut sum = vec![0f32; self.cfg.n_embd];
        let mut res = Ok(());
        for (pos, &tok) in tokens.iter().enumerate() {
            if let Err(e) = self.exec.forward(
                tok,
                pos,
                &pages,
                Out {
                    logits: false,
                    hidden: true,
                },
            ) {
                res = Err(e);
                break;
            }
            for (s, &h) in sum.iter_mut().zip(self.exec.hidden()) {
                *s += h;
            }
        }
        self.pager.release(&pages);
        res?;
        let n = tokens.len() as f32;
        for s in &mut sum {
            *s /= n;
        }
        let norm = sum.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for s in &mut sum {
            *s /= norm;
        }
        Ok((sum, tokens.len()))
    }

    /// Generates completion tokens with Radix KV prefix reuse and calls `on_chunk` for each decoded UTF-8 piece.
    /// Returning `false` from `on_chunk` cancels generation cleanly.
    fn live_stats_enabled() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("OCAK_LIVE_STATS").map_or(true, |v| v != "0"))
    }

    pub fn generate<F>(&mut self, req: &GenRequest, on_chunk: F) -> Result<GenResult, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        // Slots opened earlier may have left a RoPE offset behind.
        let _ = self.exec.set_rope_delta(0);
        let res = self.generate_impl(req, None, on_chunk, None).map(|g| self.finished(g));
        if !req.images.is_empty() {
            // The RoPE position offset of an image request must not leak into the next request.
            let _ = self.exec.set_rope_delta(0);
        }
        res
    }

    /// `generate` that moves to a slot as soon as `yield_now` returns true (asked between tokens), so that a request
    /// arriving during a long answer does not wait for its end. Nothing is evaluated again and the output does not
    /// change. Only for models where `can_hand_over` is true; others, and image requests, run to the end.
    pub fn generate_yielding<F>(&mut self, req: &GenRequest, on_chunk: F, yield_now: &dyn Fn() -> bool) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        if !self.can_hand_over() || !req.images.is_empty() {
            return self.generate(req, on_chunk).map(Generated::Done);
        }
        // Slots opened earlier may have left a RoPE offset behind.
        let _ = self.exec.set_rope_delta(0);
        self.generate_impl(req, None, on_chunk, Some(yield_now))
    }

    /// Whether a running single-request generation can continue in a slot. A hybrid model's recurrent state moves along
    /// (Qwen4: with its drafter's caches); without device memory for a second one the run goes on to its end.
    pub fn can_hand_over(&self) -> bool {
        self.supports_multi_slot()
    }

    /// Whether a lone request may start on the single-request path right after requests overlapped: it can move to a slot
    /// again, and finds its earlier turns there. Not with `OCAK_QWEN4_SLOT_PREFIX=1`, which keeps them for slots.
    pub fn solo_after_overlap(&self) -> bool {
        self.can_hand_over() && !(self.cfg.arch == "qwen4exp" && slot_prefix_enabled())
    }

    /// Whether the single-request path drafts with the model's MTP head for `req`.
    fn solo_mtp_ok(&self, req: &GenRequest, has_images: bool) -> bool {
        ((self.mtp.is_some() && !has_images) || self.native_mtp)
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
            // Sampled decoding is lossless too: the next token is sampled from the target model's
            // own logits and the draft is accepted only if it equals that sample.
            && std::env::var("OCAK_DISABLE_MTP").is_err()
    }

    /// Whether a slot that runs alone again is better off on the single-request path: where drafts (an MTP head of its
    /// own file, a draft model, prompt lookup) exist only there. Qwen4 slots draft themselves; DFlash needs every row.
    pub fn can_resume_solo(&self, slot: &ActiveSlot, req: &GenRequest) -> bool {
        self.slots_only_when_concurrent(req)
            && self.can_hand_over()
            && !self.native_mtp
            && !self.hybrid_pending
            && (self.cfg.is_hybrid || !self.has_dflash())
            && (self.solo_mtp_ok(req, false) || self.draft.is_some() || self.prompt_lookup || self.exec.self_drafts() > 0)
            && self.verify_cap > 0
            && !slot.done
            && slot.pager_epoch == self.pager_epoch
            && slot.cache_keys.is_empty()
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
            && req.images.is_empty()
    }

    /// The way back from `generate_yielding`: continues a slot, opened for `req`, on the single-request path.
    pub fn resume_solo<F>(
        &mut self,
        mut slot: ActiveSlot,
        req: &GenRequest,
        on_chunk: F,
        yield_now: &dyn Fn() -> bool,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _ = self.exec.set_rope_delta(0);
        if let Some(id) = slot.rec_slot.take() {
            let r = self.exec.slot_state_load(id);
            self.release_rec_slot(id);
            if let Err(e) = r {
                self.pager.release(&slot.pages);
                self.swa_end(slot.swa_lease.take(), None);
                return Err(e);
            }
        }
        if let Some(l) = slot.swa_lease.take() {
            self.swa_solo = Some(l);
            self.exec.set_swa_lease(l);
        }
        let use_mtp = self.solo_mtp_ok(req, false);
        // The drafter still holds the rows from before the hand-over; the tokens since then are missing in its context.
        let mtp_pos = slot.solo_mtp_pos.unwrap_or_else(|| {
            if let Some(m) = &mut self.mtp {
                m.reset();
            }
            0
        });
        let st = SoloState {
            tokens: slot.tokens,
            eval_len: slot.eval_len,
            pages: slot.pages,
            has_images: false,
            cache_keys: Vec::new(),
            prompt_len: slot.prompt_len,
            cache_n: slot.cache_n,
            prefill_eval_n: slot.prefill_eval_n,
            prompt_ms: slot.prompt_ms,
            t_dec: slot.t_dec,
            sampler: slot.sampler,
            detok: slot.detok,
            json_g: slot.json_g,
            think_gov: slot.think_gov,
            stopf: slot.stopf,
            gen_tokens: slot.gen_tokens,
            full_text: slot.full_text,
            logits: slot.logits,
            lp_out: slot.logprobs,
            forced_tok: slot.forced_tok,
            use_mtp,
            mtp_pos,
            hidden: None,
            mtp_drafted: slot.mtp_drafted,
            mtp_accepted: slot.mtp_accepted,
            use_dflash: false,
            pending_snap: slot.park_snap.take().flatten(),
        };
        let r = self.decode_solo(req, st, on_chunk, Some(yield_now));
        self.end_solo_lease();
        r
    }

    /// A lease still held after a run belongs to one that did not finish normally: free it.
    fn end_solo_lease(&mut self) {
        if let Some(l) = self.swa_solo.take() {
            self.swa_end(Some(l), None);
        }
    }

    fn finished(&mut self, g: Generated) -> GenResult {
        match g {
            Generated::Done(r) => r,
            Generated::Slot(s) => self.close_slot(*s),
        }
    }

    /// Refuses a prompt with a token the model has no embedding for: a tuned model whose tokenizer gained tokens without
    /// the embedding table being resized. Only prompts that use such a token are affected.
    fn check_tokens(&self, tokens: &[u32]) -> Result<(), EngineError> {
        match tokens.iter().find(|&&t| t as usize >= self.cfg.n_vocab) {
            Some(&t) => Err(EngineError::Unsupported(format!(
                "the prompt uses token {t} ({:?}), but the model has embeddings for {} tokens only",
                self.tokenizer.token_text(t).unwrap_or("?"),
                self.cfg.n_vocab
            ))),
            None => Ok(()),
        }
    }

    /// `prompt_tokens`: a pre-tokenized prompt used instead of `req.prompt` (no BOS is added).
    fn generate_impl<F>(
        &mut self,
        req: &GenRequest,
        prompt_tokens: Option<&[u32]>,
        on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let r = self.generate_impl_inner(req, prompt_tokens, on_chunk, yield_now);
        self.end_solo_lease();
        r
    }

    fn generate_impl_inner<F>(
        &mut self,
        req: &GenRequest,
        prompt_tokens: Option<&[u32]>,
        on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let mut tokens = match prompt_tokens {
            Some(t) => t.to_vec(),
            None => self.tokenizer.encode(&req.prompt, true, req.parse_special),
        };
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_tokens(&tokens)?;
        if self.cfg.canvas.is_some() {
            Self::check_canvas_request(req)?;
        }
        // Each image marker later expands to its patch tokens, so trim against the context left after them (the
        // markers of dropped turns are not kept, but the expansion check below rejects a prompt that lost one).
        let image_extra: usize = req.images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
        let trim_ctx = self.max_ctx.saturating_sub(image_extra).max(1);
        // A canvas needs its whole length, however few tokens are wanted.
        let reserve = trim_reserve(req.max_tokens, self.max_ctx).max(self.cfg.canvas.as_ref().map_or(0, |c| c.len));
        let (mut tokens, dropped) = self.fit_prompt_tokens_smart(&tokens, reserve, trim_ctx);
        if dropped > 0 {
            eprintln!(
                "ocak: prompt trimmed from {} to {} tokens (max_ctx {})",
                dropped + tokens.len(),
                tokens.len(),
                trim_ctx
            );
        }
        let spans = if req.images.is_empty() {
            Vec::new()
        } else {
            self.expand_image_tokens(&mut tokens, &req.images)?
        };
        let has_images = !spans.is_empty();
        // Radix-cache keys: the pad tokens of an image are replaced by ids derived from the image content (above
        // the vocabulary), so two prompts share KV pages only when their pictures are the same.
        let cache_keys: Vec<u32> = if has_images {
            self.image_cache_keys(&tokens, &spans, &req.images)
        } else {
            Vec::new()
        };
        if let Some(path) = self.kv_cache_path.clone() {
            let keys = if has_images { &cache_keys } else { &tokens };
            match self.load_kv_cache(&path, keys) {
                Ok(n) if n > 0 => eprintln!("ocak: restored {n} cached KV pages from {}", path.display()),
                Ok(_) => {}
                Err(e) => eprintln!("ocak: could not restore KV cache: {e}"),
            }
        }

        // Prefix match via RadixPager: never match the very last token so we always get fresh logits for it.
        // Hybrid models can only resume at a page boundary where a recurrent-state snapshot exists.
        let (cache_n, mut pages) = if has_images && self.cfg.is_hybrid {
            // Hybrid executors keep one sequence's state: nothing of an earlier prompt is reusable here (the live one
            // is parked first where the executor can).
            if !self.rec_ok {
                self.park_live()?;
            }
            (0, Vec::new())
        } else if has_images {
            let pm = self.pager.match_prefix(&cache_keys[..cache_keys.len().saturating_sub(1)]);
            (pm.matched_tokens, pm.pages)
        } else {
            self.match_prefix_for_prompt(&tokens)?
        };
        let (swa_lease, cache_n) = self.swa_begin(&tokens, has_images, cache_n, &mut pages)?;
        if let Some(l) = swa_lease {
            self.swa_solo = Some(l);
            self.exec.set_swa_lease(l);
        }

        // Qwen4 on Vulkan sizes its caches to the context in use: grow for this prompt, or shrink back after a long one.
        if let Err(e) = self.exec.reserve_context(tokens.len() + req.max_tokens.min(256), cache_n == 0) {
            self.pager.release(&pages);
            return Err(e);
        }

        // Image prompts draft with the executor's own MTP head (Qwen4; the drafter is warmed from the text after the
        // last image). The separate `MtpDrafter` path has not been checked with images, so it still skips them.
        let use_mtp = self.solo_mtp_ok(req, has_images);
        if let Some(m) = &mut self.mtp {
            m.reset();
        }
        let _ = self.exec.take_layer_taps();
        let t_prefill = Instant::now();
        let prompt_len = tokens.len();
        if prompt_len > 0 {
            if let Err(e) = ensure_page(&mut self.pager, &mut pages, prompt_len - 1) {
                self.pager.release(&pages);
                return Err(e);
            }
        }
        let mut mid_snap: Option<(Vec<u32>, Vec<u8>)> = None;
        if has_images && self.cfg.is_hybrid {
            // A hybrid executor holds one sequence's state: an image prompt starts from scratch, and whatever
            // state the cached text prefix described is gone afterwards.
            if let Err(e) = self.exec.reset_recurrent() {
                self.pager.release(&pages);
                return Err(e);
            }
            self.linear_cached.clear();
            self.linear_snap = None;
        }
        let mut mtp_pos = 0usize;
        if has_images {
            // The drafter is warmed from the text after the last image (the image rows have no token ids to pair
            // with), so a question about the picture, the usual shape of such a prompt, still drafts from context.
            match self.prefill_with_images(&tokens, &spans, &req.images, &pages, cache_n, use_mtp) {
                Ok(Some((seg_start, rows))) if rows.len() == prompt_len - seg_start && prompt_len - seg_start >= 2 => {
                    let win_start = prompt_len.saturating_sub(256).max(seg_start);
                    let tail_rows = &rows[win_start - seg_start..];
                    let n_rows = prompt_len - 1 - win_start;
                    if self.native_mtp {
                        if let Ok(n) = self
                            .exec
                            .mtp_warm(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos)
                        {
                            mtp_pos += n;
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    self.pager.release(&pages);
                    return Err(e);
                }
            }
        } else if cache_n < prompt_len {
            let snap_points = self.plan_snap_points(&tokens, cache_n);
            // Warm the drafter on the evaluated suffix only: a prefix-cache hit has no hidden rows for the
            // cached part, but the drafter's window is the last 256 tokens anyway.
            let collect_mtp = use_mtp && prompt_len >= 2 && prompt_len - cache_n >= 2;
            let win_start = prompt_len.saturating_sub(256).max(cache_n);
            let mut tail_rows: Vec<Vec<f32>> = Vec::new();
            let mut rows_ok = collect_mtp;
            let mut seg_start = cache_n;
            let mut bounds = snap_points.clone();
            // Linear-state models without recurrent snapshots (Qwen4) keep one state per request, taken just before
            // the final assistant turn: the next chat turn re-renders that turn, but not the text before it.
            let linear_snap_at = self.linear_snap_point(&tokens, cache_n, has_images);
            if let Some(k) = linear_snap_at {
                bounds.push(k);
                bounds.sort_unstable();
                bounds.dedup();
            }
            bounds.push(prompt_len);
            for &seg_end in &bounds {
                let is_last = seg_end == prompt_len;
                let seg = &tokens[seg_start..seg_end];
                let res: Result<(), EngineError> = if collect_mtp && seg_end > win_start {
                    match self.exec.forward_batch_collect_hiddens_tail(seg, seg_start, &pages, 256) {
                        Ok(h) => {
                            if h.len() == seg.len() {
                                let skip = win_start.saturating_sub(seg_start);
                                tail_rows.extend(h.into_iter().skip(skip));
                            } else {
                                rows_ok = false;
                            }
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let out = if is_last {
                        Out {
                            logits: true,
                            hidden: use_mtp,
                        }
                    } else {
                        Out {
                            logits: false,
                            hidden: false,
                        }
                    };
                    // One token goes through the decode step, which records the drafter's rows only when asked to.
                    #[cfg(feature = "vulkan")]
                    self.exec.set_tap_steps(self.dflash.is_some());
                    let r = self.exec.forward_batch(seg, seg_start, &pages, out);
                    self.exec.set_tap_steps(false);
                    r
                };
                if let Err(e) = res {
                    self.pager.release(&pages);
                    return Err(e);
                }
                if !is_last {
                    // Recurrent snapshots are keyed by page; the Qwen4 linear-state point need not be page-aligned.
                    if snap_points.contains(&seg_end) {
                        self.store_snapshot(&tokens, seg_end);
                    }
                    if linear_snap_at == Some(seg_end) {
                        match self.exec.export_linear_state() {
                            Ok(b) => mid_snap = b.map(|b| (tokens[..seg_end].to_vec(), b)),
                            Err(e) => {
                                self.pager.release(&pages);
                                return Err(e);
                            }
                        }
                    }
                }
                seg_start = seg_end;
            }
            if collect_mtp && rows_ok && tail_rows.len() == prompt_len - win_start {
                let n_rows = prompt_len - 1 - win_start;
                if let Some(m) = self.mtp.as_mut() {
                    if let Ok(n) = m.warmup_kv_batch(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos) {
                        mtp_pos += n;
                    }
                } else if self.native_mtp {
                    if let Ok(n) = self
                        .exec
                        .mtp_warm(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos)
                    {
                        mtp_pos += n;
                    }
                }
            }
        }
        let pending_snap = if !has_images && !self.rec_ok && end_snap_arch(&self.cfg.arch) && prompt_len > 1 {
            match self.exec.export_linear_state() {
                Ok(b) => b.map(|b| (tokens[..prompt_len].to_vec(), b)),
                Err(e) => {
                    self.pager.release(&pages);
                    return Err(e);
                }
            }
        } else {
            mid_snap
        };
        #[cfg(feature = "vulkan")]
        let use_dflash = if let Some(df) = self.dflash.as_mut() {
            let taps = self.exec.take_layer_taps();
            let feat_dim = df.target_layers().len() * self.cfg.n_embd;
            let n_tapped = taps.len().checked_div(feat_dim).unwrap_or(0);
            let prefix_ok = df.try_reuse_prefix(&tokens[..cache_n]);
            if !has_images
                && !req.json_mode
                && req.thinking.is_none()
                && req.logprobs.is_none()
                && self.verify_cap > 0
                && prefix_ok
                && n_tapped > 0
            {
                let pos0 = prompt_len.saturating_sub(n_tapped);
                match df.inject(&taps, &tokens[pos0..pos0 + n_tapped], pos0, n_tapped) {
                    Ok(()) => true,
                    Err(e) => {
                        eprintln!("ocak: dflash inject failed ({e}); disabling for this turn");
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(feature = "vulkan"))]
        let use_dflash = false;
        let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefill_eval_n = prompt_len - cache_n;
        if Self::live_stats_enabled() {
            let secs = prompt_ms / 1000.0;
            eprintln!(
                "[speed] prefill: {} tok in {:.2}s = {:.1} tok/s{}",
                prefill_eval_n,
                secs,
                if secs > 0.0 { prefill_eval_n as f64 / secs } else { 0.0 },
                if cache_n > 0 {
                    format!(" (cache {} tok)", cache_n)
                } else {
                    String::new()
                }
            );
        }

        // Register full prompt pages in Radix tree right away. Hybrid models without recurrent-state
        // snapshots never reuse a prefix, so registering would only pin pages until evicted.
        if has_images {
            if !self.cfg.is_hybrid {
                self.pager.insert_prefix(&cache_keys, &pages);
            }
        } else if !self.cfg.is_hybrid || self.rec_ok {
            self.pager.insert_prefix(&tokens, &pages);
        }

        let mut sampler = Sampler::new(req.sampler.clone());
        for &t in &tokens {
            sampler.accept(t);
        }
        let in_think = self.prompt_in_think(&tokens);
        let json_g = req
            .json_mode
            .then(|| JsonGate::new(in_think, self.tokenizer.token_id("</think>"), req.json_schema.as_deref()));
        let think_gov = req.thinking.as_ref().and_then(|tc| {
            let open = self.tokenizer.token_id("<think>")?;
            let close = self.tokenizer.token_id("</think>")?;
            Some(ThinkingGovernor::new(open, close, tc.max_tokens).starting_in_thinking(in_think))
        });

        let hidden = if use_mtp { self.exec.hidden().to_vec() } else { Vec::new() };
        let st = SoloState {
            tokens,
            eval_len: prompt_len,
            pages,
            has_images,
            cache_keys,
            prompt_len,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            t_dec: Instant::now(),
            sampler,
            detok: IncrementalDetokenizer::new(),
            json_g,
            think_gov,
            stopf: StopFilter::new(&req.stop),
            gen_tokens: Vec::new(),
            full_text: String::new(),
            logits: self.exec.logits().to_vec(),
            lp_out: Vec::new(),
            forced_tok: None,
            use_mtp,
            mtp_pos,
            hidden: Some(hidden),
            mtp_drafted: 0,
            mtp_accepted: 0,
            use_dflash,
            pending_snap,
        };
        if self.cfg.canvas.is_some() {
            return self.decode_canvas(req, st, on_chunk).map(Generated::Done);
        }
        self.decode_solo(req, st, on_chunk, yield_now)
    }

    /// The decode loop of the single-request path, with the end of the generation.
    fn decode_solo<F>(
        &mut self,
        req: &GenRequest,
        st: SoloState,
        mut on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let SoloState {
            mut tokens,
            mut eval_len,
            mut pages,
            has_images,
            cache_keys,
            prompt_len,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            t_dec,
            mut sampler,
            mut detok,
            mut json_g,
            mut think_gov,
            mut stopf,
            mut gen_tokens,
            mut full_text,
            logits: mut logits_buf,
            mut lp_out,
            mut forced_tok,
            use_mtp,
            mut mtp_pos,
            hidden,
            mut mtp_drafted,
            mut mtp_accepted,
            mut use_dflash,
            pending_snap,
        } = st;
        // Cleared once a step has given the hidden row that MTP drafts start from.
        let mut no_hidden = hidden.is_none();
        let mut hidden_buf = hidden.unwrap_or_default();
        self.exec.set_tap_steps(use_dflash);
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
            df.gate.new_turn();
        }
        let live_stats = Self::live_stats_enabled();
        let mut stat_t0 = Instant::now();
        let mut stat_n = 0usize;
        let mut stat_total = 0usize;
        let mut stat_drafted0 = mtp_drafted;
        let mut stat_accepted0 = mtp_accepted;
        let mut stat_lookup_d0 = 0usize;
        let mut stat_lookup_a0 = 0usize;
        let mut finish = FinishReason::Length;
        // Set when the recurrent state ran past the kept tokens and could not be rolled back (an early exit right
        // after a verify): the end state then must not be offered for in-place reuse.
        let mut linear_dirty = false;
        let pure_greedy = req.sampler.temperature <= 0.0
            && (req.sampler.repeat_penalty - 1.0).abs() < 1e-6
            && req.sampler.presence_penalty == 0.0
            && req.sampler.frequency_penalty == 0.0
            && json_g.is_none()
            && think_gov.is_none()
            && req.logprobs.is_none()
            && !use_mtp;
        let prof_mtp = std::env::var("OCAK_MTP_PROFILE").is_ok();
        let mtp_fill_gaps = std::env::var("OCAK_MTP_NOFILL").is_err();
        // Greedy MTP drafts per step (chained through the drafter's own hidden state).
        let (mut chain_ema, mut mtp_step) = (0.6f32, 0usize);
        let n_drafts = if self.native_mtp || self.mtp.as_ref().is_some_and(|m| m.has_gpu()) {
            std::env::var("OCAK_MTP_DRAFTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 3)
                .min(self.verify_cap.max(1))
        } else {
            1
        };
        // MTP verification may use device-side argmax when sampling is plain greedy.
        let verify_greedy = req.sampler.temperature <= 0.0
            && (req.sampler.repeat_penalty - 1.0).abs() < 1e-6
            && req.sampler.presence_penalty == 0.0
            && req.sampler.frequency_penalty == 0.0
            && json_g.is_none()
            && think_gov.is_none();
        let (mut ms_draft, mut ms_v2, mut ms_rej) = (0.0f64, 0.0f64, 0.0f64);
        // Prompt-lookup drafting for models without an MTP drafter: propose the tokens that
        // followed the most recent earlier occurrence of the current n-gram, verified by the same
        // batched pass as MTP drafts (lossless). Backs off while proposals keep being rejected.
        let use_draft = self.draft.is_some();
        let mut use_lookup = self.mtp.is_none()
            && !self.native_mtp
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
            && (self.prompt_lookup || use_draft || use_dflash || self.exec.self_drafts() > 0)
            && self.verify_cap > 0;
        let mut use_self = self.exec.self_drafts() > 0;
        // Drafts also where plain steps are faster (to compare the two).
        let self_always = ["OCAK_SELF_DRAFT", "OCAK_ZAYA_DRAFT"]
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| v == "always"));
        let lookup_cap = self.draft_cap.min(self.verify_cap);
        let (mut lk_miss, mut lk_cool) = (0u32, 0u32);
        self.lookup_gate.new_turn();
        self.self_gate.new_turn();
        let mut lk_k = LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1);
        let (mut lk_total_drafted, mut lk_total_accepted) = (0usize, 0usize);

        // Set when the run moves to a slot, with the recurrent-state slot of a hybrid model.
        let mut handed_over: Option<Option<usize>> = None;
        let mut yield_now = yield_now;

        'gen: while gen_tokens.len() < req.max_tokens && tokens.len() < self.max_ctx {
            // Not before the first token: the request that waits would only delay it.
            if !gen_tokens.is_empty() && yield_now.is_some_and(|y| y()) {
                if !self.cfg.is_hybrid {
                    handed_over = Some(None);
                    break;
                }
                let moved = match self.acquire_rec_slot() {
                    Ok(Some(id)) => self
                        .exec
                        .slot_state_save(id)
                        .map(|()| Some(id))
                        .inspect_err(|_| self.release_rec_slot(id)),
                    other => other,
                };
                match moved {
                    Ok(Some(id)) => {
                        handed_over = Some(Some(id));
                        break;
                    }
                    // No memory for another sequence: the waiting request gets its turn after this one.
                    Ok(None) => yield_now = None,
                    Err(e) => {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                }
            }
            // Raw model logits for the log-probabilities, taken before grammar masks and sampling.
            let raw_logits = req.logprobs.map(|_| logits_buf.clone());
            let next_tok = if let Some(ft) = forced_tok.take() {
                ft
            } else if let Some(forced) = think_gov.as_mut().and_then(|g| g.forced_next()) {
                forced
            } else {
                if let Some(jg) = &json_g {
                    jg.mask_logits(&self.tokenizer, &mut logits_buf);
                }
                sampler.sample(&mut logits_buf)
            };
            if let (Some(k), Some(raw)) = (req.logprobs, &raw_logits) {
                lp_out.push(token_logprob(&self.tokenizer, raw, next_tok, k));
            }

            if self.tokenizer.is_eog(next_tok) {
                finish = FinishReason::Stop;
                break;
            }
            sampler.accept(next_tok);
            if let Some(tg) = &mut think_gov {
                tg.observe(next_tok);
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            if let Some(jg) = &mut json_g {
                jg.observe(next_tok, bytes);
            }
            let piece = detok.push(bytes);
            gen_tokens.push(next_tok);
            stat_n += 1;
            stat_total += 1;
            if live_stats && stat_n >= 32 {
                let el = stat_t0.elapsed().as_secs_f64();
                let dd = mtp_drafted.saturating_sub(stat_drafted0);
                let da = mtp_accepted.saturating_sub(stat_accepted0);
                stat_drafted0 = mtp_drafted;
                stat_accepted0 = mtp_accepted;
                let mut suf = String::new();
                if dd > 0 {
                    suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                }
                let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                stat_lookup_d0 = lk_total_drafted;
                stat_lookup_a0 = lk_total_accepted;
                if ld > 0 {
                    suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                }
                eprintln!(
                    "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                    stat_n as f64 / el,
                    stat_n,
                    stat_total,
                    suf
                );
                stat_t0 = Instant::now();
                stat_n = 0;
            }
            tokens.push(next_tok);
            let (emit, stopped) = stopf.push(&piece);
            full_text.push_str(&emit);
            if stopped {
                let _ = on_chunk(next_tok, &emit);
                finish = FinishReason::Stop;
                break;
            }
            if !on_chunk(next_tok, &emit) {
                finish = FinishReason::Cancelled;
                break;
            }
            if gen_tokens.len() >= req.max_tokens {
                break;
            }
            if tokens.len() >= self.max_ctx {
                let shift_on = std::env::var("OCAK_CONTEXT_SHIFT").map(|v| v != "0").unwrap_or(true);
                // A server reply ends where a slot would end it, except with a drafter of its own.
                let as_slot = yield_now.is_some() && self.draft.is_none() && !self.has_dflash();
                if !shift_on || as_slot || self.cfg.is_hybrid || has_images || self.max_ctx < 64 {
                    break;
                }
                // Context shifting: keep the head (system prompt / BOS) plus the most recent ~3/4 of
                // the window, drop ~1/4 of the oldest middle tokens, reset KV pages, and re-prefill so
                // long chats and agent loops continue seamlessly instead of truncating at `max_ctx`.
                let keep_head = (self.max_ctx / 8).clamp(4, 256);
                let drop_n = (self.max_ctx / 4).max(16);
                let tail_start = (keep_head + drop_n).min(tokens.len().saturating_sub(1));
                let mut shifted = Vec::with_capacity(self.max_ctx);
                shifted.extend_from_slice(&tokens[..keep_head]);
                shifted.extend_from_slice(&tokens[tail_start..]);
                let dropped = tokens.len() - shifted.len();
                eprintln!(
                    "ocak: context shift at {} tokens (dropped {dropped}, kept head={keep_head} + tail={})",
                    tokens.len(),
                    shifted.len() - keep_head
                );
                self.pager.release(&pages);
                pages.clear();
                for p in 0..shifted.len() {
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, p) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                }
                if let Err(e) = self.exec.forward_batch(
                    &shifted,
                    0,
                    &pages,
                    Out {
                        logits: true,
                        hidden: false,
                    },
                ) {
                    self.pager.release(&pages);
                    return Err(e);
                }
                logits_buf.copy_from_slice(self.exec.logits());
                eval_len = shifted.len();
                tokens = shifted;
                continue 'gen;
            }

            let pos = tokens.len() - 1;
            // Multi-draft greedy MTP: draft n tokens (chained), verify all in one batch, accept the
            // longest prefix the target model agrees with, roll recurrent state back to it.
            // Adaptive: a chained draft costs a drafter pass plus a verify row, so it is only used
            // while later drafts are being accepted often enough (EMA of P(draft k+1 | draft k)),
            // with a periodic probe to notice when acceptance recovers.
            mtp_step += 1;
            let ema_thresh = if self.native_mtp { 0.65 } else { 0.5 };
            let want = if chain_ema >= ema_thresh || mtp_step % 16 == 0 {
                n_drafts
            } else {
                1
            };
            let nd = want
                .min(req.max_tokens.saturating_sub(gen_tokens.len() + 1))
                .min(self.max_ctx.saturating_sub(tokens.len() + 1));
            // A first draft already written to the drafter KV by the multi-draft path when that path
            // falls through (chain or verify unavailable): the 2-token path reuses it instead of
            // drafting the same pair again at the next slot.
            let mut pre_draft: Option<u32> = None;
            let t_step = Instant::now();
            // Drafting with DFlash only while it is faster than going without (`DraftGate`).
            #[cfg(feature = "vulkan")]
            let dflash_now = use_dflash && self.dflash.as_ref().is_some_and(|d| d.gate.draft_now());
            #[cfg(not(feature = "vulkan"))]
            let dflash_now = false;
            let self_now = use_self && (self_always || self.self_gate.draft_now());
            let drafter_now = dflash_now || self_now;
            let lookup_now = use_lookup && !use_mtp && (self.prompt_lookup || use_draft || drafter_now) && {
                if drafter_now {
                    true
                } else if lk_cool > 0 {
                    lk_cool -= 1;
                    false
                } else {
                    true
                }
            };
            let mtp_now = use_mtp && !std::mem::take(&mut no_hidden);
            if (mtp_now && nd >= 2) || lookup_now {
                let t0 = Instant::now();
                let mut drafts: Vec<u32> = Vec::with_capacity(nd);
                let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
                if lookup_now {
                    let eff_cap = if !drafter_now && !use_draft { lk_k } else { lookup_cap };
                    let k = eff_cap
                        .min(req.max_tokens.saturating_sub(gen_tokens.len() + 1))
                        .min(self.max_ctx.saturating_sub(tokens.len() + 1));
                    #[cfg(feature = "vulkan")]
                    if dflash_now {
                        if let Some(df) = self.dflash.as_mut() {
                            // Steps without drafts since the last one: the drafter catches up.
                            let taps = self.exec.take_layer_taps();
                            let n = (taps.len() / (df.target_layers().len() * self.cfg.n_embd)).min(pos);
                            if let Err(e) = df.inject(&taps, &tokens[pos - n..pos], pos - n, n) {
                                eprintln!("ocak: dflash inject failed ({e}); disabling for this turn");
                                use_dflash = false;
                            }
                            let dtemp = if verify_greedy { 0.0 } else { req.sampler.temperature };
                            match df.draft_sampled(next_tok, pos, k, dtemp) {
                                Ok((d, dists)) => {
                                    drafts = d;
                                    draft_dists = dists;
                                }
                                Err(e) => {
                                    eprintln!("ocak: dflash draft failed ({e}); disabling for this turn");
                                    use_dflash = false;
                                }
                            }
                        }
                    }
                    if self_now {
                        // Near a full KV cache the drafting pass makes do with the pages there are.
                        let reach = (pos + self.exec.self_draft_reach()).min(self.max_ctx - 1);
                        let _ = ensure_page(&mut self.pager, &mut pages, reach);
                        match self.exec.self_draft(next_tok, pos, k, &pages) {
                            Ok(d) => drafts = d,
                            Err(e) => {
                                eprintln!("ocak: drafting failed ({e}); disabling for this turn");
                                use_self = false;
                            }
                        }
                    }
                    if !drafter_now {
                        drafts = match self.draft.as_mut() {
                            Some(d) => d.draft_tokens(&tokens, k),
                            None => match lookup_draft(&tokens, k) {
                                (d, len) if self.lookup_gate.worth(len) => d,
                                _ => Vec::new(),
                            },
                        };
                    }
                } else if let Some(d) = self.dr_draft(&hidden_buf, next_tok, mtp_pos) {
                    mtp_pos += 1;
                    drafts.push(d);
                    while drafts.len() < nd {
                        // Speculative drafter KV slot (overwritten by the true pair if accepted).
                        match self.dr_chain(*drafts.last().unwrap(), mtp_pos + drafts.len() - 1) {
                            Some(d) => drafts.push(d),
                            None => break,
                        }
                    }
                }
                ms_draft += t0.elapsed().as_secs_f64() * 1000.0;
                if drafts.len() >= if lookup_now { 1 } else { 2 } {
                    let nd = drafts.len();
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos + nd) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                    let mut vtoks = Vec::with_capacity(nd + 1);
                    vtoks.push(next_tok);
                    vtoks.extend_from_slice(&drafts);
                    let t2 = Instant::now();
                    // Greedy: device argmax per position. Sampled: full logits per position; each
                    // position's token is sampled from the target model's own logits (one draw per
                    // token, as without MTP) and the draft is kept while it equals that sample.
                    let res = if verify_greedy {
                        self.exec
                            .forward_verify_argmax(&vtoks, pos, &pages)
                            .map(|o| o.map(|(v, hs)| (v, Vec::new(), hs)))
                    } else {
                        self.exec
                            .forward_verify_logits(&vtoks, pos, &pages)
                            .map(|o| o.map(|(ls, hs)| (Vec::new(), ls, hs)))
                    };
                    match res {
                        Ok(Some((v, mut ls, hs))) => {
                            ms_v2 += t2.elapsed().as_secs_f64() * 1000.0;
                            mtp_drafted += nd;
                            if lookup_now {
                                lk_total_drafted += nd;
                            }
                            let mut acc = 0usize;
                            // Token chosen at position acc (argmax, rejection-sampled against DFlash Q, or target sample).
                            let pick = |ls: &mut Vec<Vec<f32>>, i: usize, sampler: &mut crate::sampler::Sampler| -> (u32, bool) {
                                if verify_greedy {
                                    (v[i], v[i] == drafts[i])
                                } else if i < draft_dists.len() {
                                    sampler.verify_draft(&mut ls[i], drafts[i], &draft_dists[i])
                                } else {
                                    let tok = sampler.sample(&mut ls[i]);
                                    (tok, tok == drafts[i])
                                }
                            };
                            let (mut chosen, mut accepted) = pick(&mut ls, 0, &mut sampler);
                            while acc < nd && accepted {
                                if acc >= 1 {
                                    chain_ema = 0.9 * chain_ema + 0.1;
                                }
                                let dt = drafts[acc];
                                mtp_accepted += 1;
                                eval_len = pos + 2 + acc;
                                if self.tokenizer.is_eog(dt) {
                                    // The verify ran the EOG (row acc + 1) but it is not kept: back to row acc.
                                    linear_dirty |= !self.rollback_verify(acc);
                                    finish = FinishReason::Stop;
                                    break 'gen;
                                }
                                sampler.accept(dt);
                                let b2 = self.tokenizer.token_bytes_ref(dt);
                                let p2 = detok.push(b2);
                                gen_tokens.push(dt);
                                stat_n += 1;
                                stat_total += 1;
                                if live_stats && stat_n >= 32 {
                                    let el = stat_t0.elapsed().as_secs_f64();
                                    let dd = mtp_drafted.saturating_sub(stat_drafted0);
                                    let da = mtp_accepted.saturating_sub(stat_accepted0);
                                    stat_drafted0 = mtp_drafted;
                                    stat_accepted0 = mtp_accepted;
                                    let mut suf = String::new();
                                    if dd > 0 {
                                        suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                                    }
                                    let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                                    let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                                    stat_lookup_d0 = lk_total_drafted;
                                    stat_lookup_a0 = lk_total_accepted;
                                    if ld > 0 {
                                        suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                                    }
                                    eprintln!(
                                        "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                                        stat_n as f64 / el,
                                        stat_n,
                                        stat_total,
                                        suf
                                    );
                                    stat_t0 = Instant::now();
                                    stat_n = 0;
                                }
                                tokens.push(dt);
                                let (emit, stopped) = stopf.push(&p2);
                                full_text.push_str(&emit);
                                let early = if stopped {
                                    let _ = on_chunk(dt, &emit);
                                    Some(FinishReason::Stop)
                                } else if !on_chunk(dt, &emit) {
                                    Some(FinishReason::Cancelled)
                                } else {
                                    None
                                };
                                if let Some(f) = early {
                                    // Rows after this draft (acc + 1) were verified but are not kept.
                                    if acc + 1 < nd {
                                        linear_dirty |= !self.rollback_verify(acc + 1);
                                    }
                                    finish = f;
                                    break 'gen;
                                }
                                if mtp_fill_gaps && self.dr_warm(&hs[acc], dt, mtp_pos) {
                                    mtp_pos += 1;
                                }
                                acc += 1;
                                if acc < nd {
                                    (chosen, accepted) = pick(&mut ls, acc, &mut sampler);
                                }
                            }
                            if lookup_now {
                                lk_total_accepted += acc;
                                if !drafter_now {
                                    if acc == 0 {
                                        // A rejected proposal turned a fast decode step into a verify
                                        // step: back off exponentially (4..32 steps) while they keep missing.
                                        lk_miss += 1;
                                        lk_cool = 2u32 << lk_miss.min(4);
                                        lk_k = LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1);
                                    } else {
                                        lk_miss = 0;
                                        lk_cool = 0;
                                        if !use_draft {
                                            if acc == nd {
                                                lk_k = (lk_k + 2).min(lookup_cap);
                                            } else {
                                                lk_k = (acc + 1).clamp(LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1), lookup_cap);
                                            }
                                        }
                                    }
                                }
                            }
                            #[cfg(feature = "vulkan")]
                            if use_dflash {
                                if let Some(df) = self.dflash.as_mut() {
                                    let taps = self.exec.take_layer_taps();
                                    let feat_dim = df.target_layers().len() * self.cfg.n_embd;
                                    // Rows of earlier steps without drafts, then the verified ones, of which the first
                                    // `acc + 1` stay.
                                    let rows = taps.len() / feat_dim;
                                    if let Some(before) = rows.checked_sub(vtoks.len()).map(|n| n.min(pos)) {
                                        let n = before + acc + 1;
                                        let mut toks = tokens[pos - before..pos].to_vec();
                                        toks.extend_from_slice(&vtoks[..acc + 1]);
                                        if let Err(e) = df.inject(&taps[..n * feat_dim], &toks, pos - before, n) {
                                            eprintln!("ocak: dflash inject failed ({e}); disabling");
                                            use_dflash = false;
                                        }
                                    }
                                    let secs = t_step.elapsed().as_secs_f64();
                                    if dflash_now {
                                        df.gate.drafted_step(secs, acc + 1);
                                    } else {
                                        df.gate.plain_step(secs, acc + 1);
                                    }
                                }
                            }
                            if use_self {
                                let secs = t_step.elapsed().as_secs_f64();
                                if self_now {
                                    self.self_gate.drafted_step(secs, acc + 1);
                                } else {
                                    self.self_gate.plain_step(secs, acc + 1);
                                }
                            }
                            if acc >= 1 && acc < nd {
                                chain_ema *= 0.9; // a chained draft after an accepted one was rejected
                            }
                            if acc < nd {
                                eval_len = pos + 1 + acc;
                                let t3 = Instant::now();
                                if let Err(e) = self.exec.restore_recurrent_to(acc) {
                                    self.pager.release(&pages);
                                    return Err(e);
                                }
                                ms_rej += t3.elapsed().as_secs_f64() * 1000.0;
                            }
                            if acc < nd || verify_greedy {
                                // Rejected draft (its position's token was already chosen), or
                                // greedy with all drafts accepted (argmax of the last row).
                                forced_tok = Some(if acc < nd { chosen } else { v[nd] });
                            } else {
                                // Sampled, all drafts accepted: sample the last row next iteration.
                                logits_buf.copy_from_slice(&ls[nd]);
                            }
                            hidden_buf = hs[acc].clone();
                            if lookup_now && !drafter_now && !use_draft {
                                self.lookup_gate.drafted_step(t_step.elapsed().as_secs_f64(), acc + 1);
                            }
                            continue;
                        }
                        Ok(None) => {
                            use_lookup = false;
                        }
                        Err(e) => {
                            self.pager.release(&pages);
                            return Err(e);
                        }
                    }
                }
                if lookup_now {
                    pre_draft = None;
                } else {
                    pre_draft = drafts.first().copied();
                }
            }
            // Real 2-token batched speculative MTP verify when greedy + MTP drafter available
            if mtp_now && gen_tokens.len() + 1 < req.max_tokens && tokens.len() + 1 < self.max_ctx {
                let t0 = Instant::now();
                let draft_tok = pre_draft.or_else(|| {
                    let dt = self.dr_draft(&hidden_buf, next_tok, mtp_pos)?;
                    mtp_pos += 1;
                    Some(dt)
                });
                ms_draft += t0.elapsed().as_secs_f64() * 1000.0;
                if let Some(dt) = draft_tok {
                    mtp_drafted += 1;
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos + 1) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                    let t2 = Instant::now();
                    // Plain greedy: argmax on the device, no logits download / CPU sampling.
                    if verify_greedy {
                        match self.exec.forward_verify2_argmax([next_tok, dt], pos, &pages) {
                            Ok(Some(([v1, v2], [h0, h1]))) => {
                                ms_v2 += t2.elapsed().as_secs_f64() * 1000.0;
                                if v1 == dt {
                                    mtp_accepted += 1;
                                    eval_len = pos + 2;
                                    if self.tokenizer.is_eog(dt) {
                                        // The verify ran the EOG but it is not kept: back to the state after next_tok.
                                        linear_dirty |= !self.rollback_verify(0);
                                        finish = FinishReason::Stop;
                                        break;
                                    }
                                    sampler.accept(dt);
                                    let b2 = self.tokenizer.token_bytes_ref(dt);
                                    let p2 = detok.push(b2);
                                    gen_tokens.push(dt);
                                    stat_n += 1;
                                    stat_total += 1;
                                    if live_stats && stat_n >= 32 {
                                        let el = stat_t0.elapsed().as_secs_f64();
                                        let dd = mtp_drafted.saturating_sub(stat_drafted0);
                                        let da = mtp_accepted.saturating_sub(stat_accepted0);
                                        stat_drafted0 = mtp_drafted;
                                        stat_accepted0 = mtp_accepted;
                                        let mut suf = String::new();
                                        if dd > 0 {
                                            suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                                        }
                                        let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                                        let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                                        stat_lookup_d0 = lk_total_drafted;
                                        stat_lookup_a0 = lk_total_accepted;
                                        if ld > 0 {
                                            suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                                        }
                                        eprintln!(
                                            "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                                            stat_n as f64 / el,
                                            stat_n,
                                            stat_total,
                                            suf
                                        );
                                        stat_t0 = Instant::now();
                                        stat_n = 0;
                                    }
                                    tokens.push(dt);
                                    let (emit, stopped) = stopf.push(&p2);
                                    full_text.push_str(&emit);
                                    if stopped {
                                        let _ = on_chunk(dt, &emit);
                                        finish = FinishReason::Stop;
                                        break;
                                    }
                                    if !on_chunk(dt, &emit) {
                                        finish = FinishReason::Cancelled;
                                        break;
                                    }
                                    forced_tok = Some(v2);
                                    // Feed the accepted pair (hidden after next_tok, draft) to the
                                    // drafter's KV so its context has no gap.
                                    if mtp_fill_gaps && self.dr_warm(&h0, dt, mtp_pos) {
                                        mtp_pos += 1;
                                    }
                                    hidden_buf = h1;
                                } else {
                                    eval_len = pos + 1;
                                    let t3 = Instant::now();
                                    if let Err(e) = self.exec.restore_recurrent() {
                                        self.pager.release(&pages);
                                        return Err(e);
                                    }
                                    ms_rej += t3.elapsed().as_secs_f64() * 1000.0;
                                    forced_tok = Some(v1);
                                    hidden_buf = h0;
                                }
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                self.pager.release(&pages);
                                return Err(e);
                            }
                        }
                    }
                    match self.exec.forward_verify2([next_tok, dt], pos, &pages) {
                        Ok(Some(([mut l0, l1], [h0, h1]))) => {
                            ms_v2 += t2.elapsed().as_secs_f64() * 1000.0;
                            let v1 = sampler.sample(&mut l0);
                            if v1 == dt {
                                // ACCEPTED! Emit draft token immediately and carry forward (l1, h1)!
                                mtp_accepted += 1;
                                eval_len = pos + 2;
                                if self.tokenizer.is_eog(dt) {
                                    linear_dirty |= !self.rollback_verify(0);
                                    finish = FinishReason::Stop;
                                    break;
                                }
                                sampler.accept(dt);
                                let b2 = self.tokenizer.token_bytes_ref(dt);
                                let p2 = detok.push(b2);
                                gen_tokens.push(dt);
                                stat_n += 1;
                                stat_total += 1;
                                if live_stats && stat_n >= 32 {
                                    let el = stat_t0.elapsed().as_secs_f64();
                                    let dd = mtp_drafted.saturating_sub(stat_drafted0);
                                    let da = mtp_accepted.saturating_sub(stat_accepted0);
                                    stat_drafted0 = mtp_drafted;
                                    stat_accepted0 = mtp_accepted;
                                    let mut suf = String::new();
                                    if dd > 0 {
                                        suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                                    }
                                    let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                                    let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                                    stat_lookup_d0 = lk_total_drafted;
                                    stat_lookup_a0 = lk_total_accepted;
                                    if ld > 0 {
                                        suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                                    }
                                    eprintln!(
                                        "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                                        stat_n as f64 / el,
                                        stat_n,
                                        stat_total,
                                        suf
                                    );
                                    stat_t0 = Instant::now();
                                    stat_n = 0;
                                }
                                tokens.push(dt);
                                let (emit, stopped) = stopf.push(&p2);
                                full_text.push_str(&emit);
                                if stopped {
                                    let _ = on_chunk(dt, &emit);
                                    finish = FinishReason::Stop;
                                    break;
                                }
                                if !on_chunk(dt, &emit) {
                                    finish = FinishReason::Cancelled;
                                    break;
                                }
                                logits_buf = l1;
                                if mtp_fill_gaps && self.dr_warm(&h0, dt, mtp_pos) {
                                    mtp_pos += 1;
                                }
                                hidden_buf = h1;
                                continue;
                            } else {
                                // REJECTED: restore exact post-next_tok recurrent state (zero re-forward!)
                                eval_len = pos + 1;
                                let t3 = Instant::now();
                                if let Err(e) = self.exec.restore_recurrent() {
                                    self.pager.release(&pages);
                                    return Err(e);
                                }
                                ms_rej += t3.elapsed().as_secs_f64() * 1000.0;
                                forced_tok = Some(v1);
                                hidden_buf = h0;
                                continue;
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            self.pager.release(&pages);
                            return Err(e);
                        }
                    }
                }
            }

            if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos) {
                self.pager.release(&pages);
                return Err(e);
            }
            if pure_greedy {
                if let Some(tok) = self.exec.forward_argmax(next_tok, pos, &pages).inspect_err(|_e| {
                    self.pager.release(&pages);
                })? {
                    eval_len = pos + 1;
                    forced_tok = Some(tok);
                    self.lookup_gate.plain_step(t_step.elapsed().as_secs_f64());
                    self.self_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    #[cfg(feature = "vulkan")]
                    if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                        df.gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    }
                    continue;
                }
            }
            if let Err(e) = self.exec.forward(
                next_tok,
                pos,
                &pages,
                Out {
                    logits: true,
                    hidden: use_mtp,
                },
            ) {
                self.pager.release(&pages);
                return Err(e);
            }
            eval_len = pos + 1;
            logits_buf.copy_from_slice(self.exec.logits());
            self.lookup_gate.plain_step(t_step.elapsed().as_secs_f64());
            self.self_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            #[cfg(feature = "vulkan")]
            if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                df.gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            }
            if use_mtp {
                hidden_buf.clear();
                hidden_buf.extend_from_slice(self.exec.mtp_hidden());
            }
        }

        // The last steps went without drafts: the drafter gets them now, or it could not reuse this prefix next turn.
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
            let taps = self.exec.take_layer_taps();
            let n = (taps.len() / (df.target_layers().len() * self.cfg.n_embd)).min(eval_len);
            // `tokens` lacks an accepted end-of-turn token that `eval_len` counts; no rows are left then.
            if let Some(toks) = tokens.get(eval_len - n..eval_len) {
                if let Err(e) = df.inject(&taps, toks, eval_len - n, n) {
                    eprintln!("ocak: dflash inject failed ({e})");
                }
            }
        }
        self.exec.set_tap_steps(false);

        if let Some(rec_slot) = handed_over {
            debug_assert_eq!(eval_len, tokens.len());
            let mut park_snap = None;
            if rec_slot.is_some() && !self.rec_ok {
                // As in `prepare_slot`: the working state no longer belongs to this sequence. `close_slot` parks it, with
                // the turn-start snapshot that the end of this function would keep, so the next turn still resumes.
                self.linear_cached.clear();
                let keep = self
                    .linear_snap
                    .take()
                    .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && tokens.starts_with(st));
                park_snap = Some(pending_snap.or(keep));
            }
            let mtp_ok = rec_slot.is_some() && use_mtp && !hidden_buf.is_empty() && self.slot_mtp_ok(req);
            return Ok(Generated::Slot(Box::new(ActiveSlot {
                max_tokens: req.max_tokens,
                stopf,
                eval_len,
                pages,
                pager_epoch: self.pager_epoch,
                logits: logits_buf,
                sampler,
                detok,
                json_g,
                think_gov,
                gen_tokens,
                full_text,
                finish,
                prompt_len,
                cache_n,
                prefill_eval_n,
                prompt_ms,
                t_dec,
                done: false,
                rec_slot,
                swa_lease: self.swa_solo.take(),
                swa_written: if mtp_drafted > 0 { tokens.len() + MAX_VERIFY_SPAN } else { 0 },
                tokens,
                lp_k: req.logprobs,
                logprobs: lp_out,
                rope_delta: 0,
                cache_keys: Vec::new(),
                mtp_ok,
                mtp_paused: false,
                solo_mtp_pos: use_mtp.then_some(mtp_pos),
                mtp_h: if mtp_ok { hidden_buf } else { Vec::new() },
                mtp_pos: if mtp_ok { mtp_pos } else { 0 },
                mtp_ema: 0.80,
                mtp_step: 0,
                forced_tok,
                mtp_drafted,
                mtp_accepted,
                park_snap,
            })));
        }

        // Text still held by the detokenizer (incomplete UTF-8) or the stop filter (a possible
        // stop-sequence start) is released unless a stop sequence ended the generation.
        if !stopf.stopped() {
            let (mut tail, _) = stopf.push(&detok.flush());
            tail.push_str(&stopf.flush());
            if !tail.is_empty() {
                full_text.push_str(&tail);
                let _ = on_chunk(0, &tail);
            }
        }

        // Only cache tokens whose forward pass actually populated the KV cache!
        if has_images {
            let upto = eval_len.min(tokens.len());
            if upto > prompt_len && !self.cfg.is_hybrid {
                let mut keys = cache_keys.clone();
                keys.extend_from_slice(&tokens[prompt_len..upto]);
                self.pager.insert_prefix(&keys, &pages);
            }
        } else if !self.cfg.is_hybrid {
            self.pager.insert_prefix(&tokens[..eval_len.min(tokens.len())], &pages);
        } else if !self.rec_ok && self.linear_reuse() {
            // A failed rollback leaves the live state past the kept tokens: offer only the prompt snapshot.
            if !linear_dirty {
                self.linear_cached = tokens[..eval_len.min(tokens.len())].to_vec();
            }
            // The sliding-window ring is only intact for the snapshot position while the generation
            // stayed within its slack (n_swa + 16 + chunk; 256 is below every executor's).
            // A request that resumed at (or rewrote) the previous turn-start snapshot's prefix, but took no snapshot
            // of its own, keeps that one: the position-indexed KV below it holds the same tokens again. Regenerating
            // a reply sends the same prompt, which resumes at the snapshot and so has no later point to take.
            let keep = self
                .linear_snap
                .take()
                .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && tokens.len() >= st.len() && tokens[..st.len()] == st[..]);
            if eval_len.saturating_sub(prompt_len) <= 256 || self.cfg.arch != "inkling2_loop" {
                self.linear_snap = pending_snap.or(keep);
            }
        }
        self.pager.release(&pages);
        // Keep the ring lease so a continuation of this sequence can adopt it (image prompts cannot). A verify may
        // have written up to `MAX_VERIFY_SPAN` rejected positions past the kept tokens.
        if let Some(l) = self.swa_solo.take() {
            match (&mut self.swa, has_images) {
                (Some((_, leases)), false) => {
                    let keep = tokens[..eval_len.min(tokens.len())].to_vec();
                    let written = keep.len() + if mtp_drafted > 0 { MAX_VERIFY_SPAN } else { 0 };
                    leases.retain_written(l, keep, written);
                }
                _ => self.swa_end(Some(l), None),
            }
        }

        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        if prof_mtp {
            let gpu_ok = self.native_mtp || self.mtp.as_ref().map(|m| m.has_gpu()).unwrap_or(false);
            eprintln!(
                "[mtp-profile] lookup_drafted={lk_total_drafted} lookup_accepted={lk_total_accepted} gpu={gpu_ok} drafted={mtp_drafted} accepted={mtp_accepted} draft={ms_draft:.1}ms v2={ms_v2:.1}ms rej={ms_rej:.1}ms total={dec_ms:.1}ms"
            );
        }
        let timings = Timings {
            prompt_n: prompt_len,
            cache_n,
            prompt_ms,
            prompt_per_second: if prompt_ms > 0.0 {
                prefill_eval_n as f64 / (prompt_ms / 1000.0)
            } else {
                0.0
            },
            predicted_n: gen_tokens.len(),
            predicted_ms: dec_ms,
            predicted_per_second: if dec_ms > 0.0 {
                gen_tokens.len() as f64 / (dec_ms / 1000.0)
            } else {
                0.0
            },
            mtp_drafted,
            mtp_accepted,
        };

        Ok(Generated::Done(GenResult {
            text: full_text,
            tokens: gen_tokens,
            logprobs: lp_out,
            finish_reason: finish,
            stop_sequence: stopf.matched().map(str::to_string),
            timings,
        }))
    }

    /// Greedy decode of `prefix_tokens`, one image (vision-encoder output), `suffix_tokens` (Qwen3-VL).
    /// Image patches take consecutive KV slots; their RoPE ids are (t, h, w) = (p, p + row, p + col) for
    /// start position `p`, and the text after the image continues at `p + max(rows, cols)`.
    pub fn generate_image_greedy(
        &mut self,
        prefix_tokens: &[u32],
        image: &crate::vision::VisionEmbeds,
        suffix_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<String, EngineError> {
        self.exec.reset_recurrent()?;
        let n_img = image.main.len();
        let total_in = prefix_tokens.len() + n_img + suffix_tokens.len();
        if total_in >= self.max_ctx {
            return Err(EngineError::Context(format!(
                "multimodal prompt {total_in} >= max_ctx {}",
                self.max_ctx
            )));
        }
        if image.deepstack.len() != self.cfg.n_deepstack {
            return Err(EngineError::Unsupported(format!(
                "vision encoder gives {} DeepStack taps, decoder expects {}",
                image.deepstack.len(),
                self.cfg.n_deepstack
            )));
        }
        let mut pages = Vec::new();
        let res = self.multimodal_greedy_inner(&mut pages, prefix_tokens, &[], Some(image), suffix_tokens, max_tokens);
        let _ = self.exec.set_rope_delta(0);
        self.pager.release(&pages);
        res
    }

    /// Runs multimodal greedy decode: `prefix_tokens` -> `embds` (audio/vision) -> `suffix_tokens` -> greedy decode.
    pub fn generate_multimodal_greedy(
        &mut self,
        prefix_tokens: &[u32],
        embds: &[Vec<f32>],
        suffix_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<String, EngineError> {
        self.exec.reset_recurrent()?;
        let total_in = prefix_tokens.len() + embds.len() + suffix_tokens.len();
        if total_in >= self.max_ctx {
            return Err(EngineError::Context(format!(
                "multimodal prompt {total_in} >= max_ctx {}",
                self.max_ctx
            )));
        }
        let mut pages = Vec::new();
        let res = self.multimodal_greedy_inner(&mut pages, prefix_tokens, embds, None, suffix_tokens, max_tokens);
        self.pager.release(&pages);
        res
    }

    fn multimodal_greedy_inner(
        &mut self,
        pages: &mut Vec<u32>,
        prefix_tokens: &[u32],
        embds: &[Vec<f32>],
        image: Option<&crate::vision::VisionEmbeds>,
        suffix_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<String, EngineError> {
        let mut pos = 0usize;
        for &tok in prefix_tokens {
            ensure_page(&mut self.pager, pages, pos)?;
            self.exec.forward(
                tok,
                pos,
                pages,
                Out {
                    logits: false,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        // Audio rows are causal with plain positions: one batch, or one by one on executors without batches.
        let zeros = vec![0f32; self.cfg.n_embd];
        let ds = vec![vec![zeros.as_slice(); self.cfg.n_deepstack]; embds.len()];
        let rows: Vec<&[f32]> = embds.iter().map(|e| e.as_slice()).collect();
        let rope: Vec<[i32; 3]> = (pos..pos + embds.len()).map(|p| [p as i32; 3]).collect();
        for p in pos..pos + embds.len() {
            ensure_page(&mut self.pager, pages, p)?;
        }
        let out = Out {
            logits: false,
            hidden: false,
        };
        self.exec.set_media_audio(true);
        let batch = match embds.is_empty() {
            true => Ok(()),
            false => self.exec.forward_image_batch(&rows, &ds, pos, &rope, pages, out),
        };
        self.exec.set_media_audio(false);
        let one_by_one = match batch {
            Ok(()) => {
                pos += embds.len();
                &[]
            }
            Err(EngineError::Unsupported(_)) => embds,
            Err(e) => return Err(e),
        };
        for emb in one_by_one {
            ensure_page(&mut self.pager, pages, pos)?;
            self.exec.forward_embd(
                emb,
                pos,
                pages,
                Out {
                    logits: false,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        if let Some(img) = image {
            let start = pos as i32;
            let cols = img.grid.1;
            for (i, emb) in img.main.iter().enumerate() {
                ensure_page(&mut self.pager, pages, pos)?;
                let ds: Vec<&[f32]> = img.deepstack.iter().map(|t| t[i].as_slice()).collect();
                let rope = [start, start + (i / cols) as i32, start + (i % cols) as i32];
                self.exec.forward_image_embd(
                    emb,
                    &ds,
                    pos,
                    rope,
                    pages,
                    Out {
                        logits: false,
                        hidden: false,
                    },
                )?;
                pos += 1;
            }
            let span = img.grid.0.max(img.grid.1) as i64;
            self.exec.set_rope_delta(span - img.main.len() as i64)?;
        }
        for (i, &tok) in suffix_tokens.iter().enumerate() {
            ensure_page(&mut self.pager, pages, pos)?;
            let is_last = i + 1 == suffix_tokens.len();
            self.exec.forward(
                tok,
                pos,
                pages,
                Out {
                    logits: is_last,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        let mut detok = IncrementalDetokenizer::new();
        let mut text = String::new();
        for step in 0..max_tokens {
            let next_tok = self
                .exec
                .logits()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            if self.tokenizer.is_eog(next_tok) {
                break;
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            text.push_str(&detok.push(bytes));
            if step + 1 == max_tokens || pos >= self.max_ctx {
                break;
            }
            ensure_page(&mut self.pager, pages, pos)?;
            self.exec.forward(
                next_tok,
                pos,
                pages,
                Out {
                    logits: true,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        text.push_str(&detok.flush());
        Ok(text)
    }

    /// Opens a continuous-batching decode slot: matches Radix KV prefix, prefills uncached prompt tokens,
    /// and returns an `ActiveSlot` ready for interleaved multi-slot `step_slots` calls.
    /// Everything `open_slot` does before the prompt is evaluated: tokenizing, trimming, prefix-cache match and
    /// page allocation. On error nothing stays allocated.
    fn prepare_slot(&mut self, req: &GenRequest) -> Result<PreparedSlot, EngineError> {
        let _ = self.exec.set_rope_delta(0);
        if !req.images.is_empty() && self.cfg.is_hybrid {
            return Err(EngineError::Unsupported("image requests on hybrid models".into()));
        }
        let mut tokens = self.tokenizer.encode(&req.prompt, true, req.parse_special);
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_tokens(&tokens)?;
        // As in `generate_impl_inner`: image markers expand to their patch tokens, so trim against what is left after them.
        let image_extra: usize = req.images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
        let trim_ctx = self.max_ctx.saturating_sub(image_extra).max(1);
        let (mut tokens, dropped) = self.fit_prompt_tokens_smart(&tokens, trim_reserve(req.max_tokens, self.max_ctx), trim_ctx);
        let spans = if req.images.is_empty() {
            Vec::new()
        } else {
            self.expand_image_tokens(&mut tokens, &req.images)?
        };
        let has_images = !spans.is_empty();
        let cache_keys: Vec<u32> = if has_images {
            self.image_cache_keys(&tokens, &spans, &req.images)
        } else {
            Vec::new()
        };
        // Qwen-VL: the RoPE position falls behind the KV slot after every image; Gemma image tokens keep plain positions.
        let slot_delta: i64 = if self.cfg.image_linear_positions() {
            0
        } else {
            spans
                .iter()
                .map(|sp| {
                    let img = &req.images[sp.image];
                    img.grid.0.max(img.grid.1) as i64 - img.main.len() as i64
                })
                .sum()
        };
        if dropped > 0 {
            eprintln!(
                "ocak: slot prompt trimmed from {} to {} tokens (max_ctx {})",
                dropped + tokens.len(),
                tokens.len(),
                self.max_ctx
            );
        }
        if let Some(path) = self.kv_cache_path.clone() {
            match self.load_kv_cache(&path, &tokens) {
                Ok(n) if n > 0 => eprintln!("ocak: restored {n} cached KV pages from {}", path.display()),
                Ok(_) => {}
                Err(e) => eprintln!("ocak: could not restore KV cache: {e}"),
            }
        }
        let rec_slot = if self.cfg.is_hybrid {
            match self.acquire_rec_slot()? {
                Some(id) => Some(id),
                None => return Err(EngineError::SlotsBusy),
            }
        } else {
            None
        };
        let matched = if has_images {
            let pm = self.pager.match_prefix(&cache_keys[..cache_keys.len().saturating_sub(1)]);
            Ok((pm.matched_tokens, pm.pages))
        } else {
            self.match_prefix_for_slot(&tokens)
        };
        // The slot takes the working state with it after the prefill (`slot_state_save` exchanges handles) and leaves a
        // fresh one: no in-place or turn-start resume point describes the working state after that.
        let mut turn_snap = None;
        if self.cfg.is_hybrid && !self.rec_ok {
            self.linear_cached.clear();
            turn_snap = self.linear_snap.take().filter(|_| slot_turn_snap(&self.cfg.arch));
        }
        let (cache_n, mut pages) = match matched {
            Ok(v) => v,
            Err(e) => {
                if let Some(id) = rec_slot {
                    self.release_rec_slot(id);
                }
                return Err(e);
            }
        };
        let (swa_lease, cache_n, swa_held) = match self.swa_begin_keeping(&tokens, has_images, cache_n, &mut pages) {
            Ok(v) => v,
            Err(e) => {
                if let Some(id) = rec_slot {
                    self.release_rec_slot(id);
                }
                return Err(e);
            }
        };

        let prompt_len = tokens.len();
        let need_pages = (prompt_len - 1) / PAGE_TOKENS + 1;
        while pages.len() < need_pages {
            match self.pager.alloc_page() {
                Some(p) => pages.push(p),
                None => {
                    self.pager.release(&pages);
                    if let Some(id) = rec_slot {
                        self.release_rec_slot(id);
                    }
                    // Nothing was written to an adopted ring yet: keep it for the retry (the request is requeued).
                    self.swa_end(swa_lease, swa_held);
                    return Err(EngineError::KvExhausted);
                }
            }
        }
        let snap_at = self
            .linear_snap_point(&tokens, cache_n, has_images)
            .filter(|_| slot_turn_snap(&self.cfg.arch));
        Ok(PreparedSlot {
            snap_at,
            turn_snap,
            tokens,
            spans,
            has_images,
            cache_keys,
            slot_delta,
            rec_slot,
            swa_lease,
            cache_n,
            pages,
            prompt_len,
            mtp_rows: Vec::new(),
        })
    }

    pub fn open_slot(&mut self, req: GenRequest) -> Result<ActiveSlot, EngineError> {
        let want_mtp = self.slot_mtp_ok(&req);
        let mut prep = self.prepare_slot(&req)?;
        let (rec_slot, swa_lease, cache_n, prompt_len) = (prep.rec_slot, prep.swa_lease, prep.cache_n, prep.prompt_len);
        let mut mtp_rows: Vec<Vec<f32>> = Vec::new();
        if let Some(l) = swa_lease {
            self.exec.set_swa_lease(l);
        }
        let t_prefill = Instant::now();
        if prep.has_images {
            if let Err(e) = self.prefill_with_images(&prep.tokens, &prep.spans, &req.images, &prep.pages, cache_n, false) {
                self.pager.release(&prep.pages);
                self.swa_end(swa_lease, None);
                let _ = self.exec.set_rope_delta(0);
                return Err(e);
            }
        } else if cache_n < prompt_len {
            let bounds = self.slot_bounds(&prep);
            let mut seg_start = cache_n;
            for &seg_end in &bounds {
                let is_last = seg_end == prompt_len;
                let mut r = if is_last && want_mtp {
                    // Collect the last 256 residual hidden rows for the slot's MTP drafter warm-up.
                    match self
                        .exec
                        .forward_batch_collect_hiddens_tail(&prep.tokens[seg_start..seg_end], seg_start, &prep.pages, 256)
                    {
                        Ok(rows) => {
                            let len = rows.len();
                            let keep = len.min(256);
                            mtp_rows = rows.into_iter().skip(len - keep).collect();
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let out = Out {
                        logits: is_last,
                        hidden: false,
                    };
                    self.exec
                        .forward_batch(&prep.tokens[seg_start..seg_end], seg_start, &prep.pages, out)
                };
                if r.is_ok() && !is_last {
                    r = self.slot_snapshot(&mut prep, seg_end);
                }
                if let Err(e) = r {
                    self.pager.release(&prep.pages);
                    if let Some(id) = rec_slot {
                        self.release_rec_slot(id);
                    }
                    self.swa_end(swa_lease, None);
                    return Err(e);
                }
                seg_start = seg_end;
            }
        }
        prep.mtp_rows = mtp_rows;
        self.finish_slot_open(&req, prep, t_prefill.elapsed().as_secs_f64() * 1000.0)
    }

    /// Prompt positions where a slot's evaluation stops for a snapshot, then the prompt end.
    fn slot_bounds(&self, p: &PreparedSlot) -> Vec<usize> {
        let mut bounds = self.plan_snap_points(&p.tokens, p.cache_n);
        bounds.extend(p.snap_at);
        bounds.sort_unstable();
        bounds.dedup();
        bounds.push(p.prompt_len);
        bounds
    }

    /// The state at position `at` of a slot's prompt, just evaluated: stores the snapshots due there.
    fn slot_snapshot(&mut self, p: &mut PreparedSlot, at: usize) -> Result<(), EngineError> {
        self.store_snapshot(&p.tokens, at);
        if p.snap_at == Some(at) {
            p.turn_snap = self.exec.export_linear_state()?.map(|b| (p.tokens[..at].to_vec(), b));
        }
        Ok(())
    }

    /// Whether `begin_slot_chunked` can interleave this request's prompt evaluation with other slots' decode
    /// steps: text-only requests (image rope offsets are shared executor state) on models with multi-slot decode.
    /// A non-hybrid half-evaluated prompt lives only in its own KV pages. A hybrid one also owns the executor's
    /// working recurrent state (multi-slot decode uses the per-slot state buffers instead), so at most one may be
    /// pending at a time: see `chunked_prefill_exclusive`.
    /// Whether `req` has to run on the single-request path (`generate`): image requests on hybrid models, whose slot
    /// path is text-only.
    pub fn needs_solo(&self, req: &GenRequest) -> bool {
        self.cfg.is_hybrid && !req.images.is_empty()
    }

    pub fn can_chunk_prefill(&self, req: &GenRequest) -> bool {
        req.images.is_empty() && self.supports_multi_slot() && !self.hybrid_pending
    }

    /// Prompt tokens to evaluate per `advance_prefill` call: the executor's own prefill chunk, so a chunked prompt is
    /// computed exactly as an unchunked one would be (same chunk boundaries, bit-identical results).
    pub fn prefill_chunk_hint(&self) -> usize {
        self.exec.prefill_chunk_tokens()
    }

    /// True when only one chunked prompt may be pending at a time (hybrid models).
    pub fn chunked_prefill_exclusive(&self) -> bool {
        self.cfg.is_hybrid
    }

    /// Starts a slot whose prompt is evaluated in chunks by `advance_prefill`. Only valid when
    /// `can_chunk_prefill` is true.
    pub fn begin_slot_chunked(&mut self, req: GenRequest) -> Result<PendingSlot, EngineError> {
        debug_assert!(self.can_chunk_prefill(&req));
        let _ = self.exec.set_rope_delta(0);
        let prep = self.prepare_slot(&req)?;
        // Chunks stop at the recurrent-state snapshot points so the prefix cache keeps getting its snapshots.
        let bounds = self.slot_bounds(&prep);
        if self.cfg.is_hybrid {
            self.hybrid_pending = true;
        }
        Ok(PendingSlot {
            next: prep.cache_n,
            bounds,
            bound_idx: 0,
            prep,
            req,
            prefill_ms: 0.0,
            mtp_tail: Vec::new(),
        })
    }

    /// Evaluates up to `max_tokens` more prompt tokens. Returns `true` when the prompt is complete and the
    /// slot can be finished with `finish_slot`; this must happen before the executor runs anything else, as
    /// the last chunk's logits are still in it.
    pub fn advance_prefill(&mut self, p: &mut PendingSlot, max_tokens: usize) -> Result<bool, EngineError> {
        let prompt_len = p.prep.prompt_len;
        if p.next >= prompt_len {
            return Ok(true);
        }
        // A vision slot stepped between chunks may have left a non-zero rope delta.
        let _ = self.exec.set_rope_delta(0);
        while p.bounds.get(p.bound_idx).is_some_and(|&b| b <= p.next) {
            p.bound_idx += 1;
        }
        let limit = p.bounds.get(p.bound_idx).copied().unwrap_or(prompt_len);
        let end = (p.next + max_tokens.max(1)).min(limit);
        let is_last = end == prompt_len;
        let t0 = Instant::now();
        if let Some(l) = p.prep.swa_lease {
            self.exec.set_swa_lease(l);
        }
        let want_mtp = self.slot_mtp_ok(&p.req);
        let win_start = prompt_len.saturating_sub(256);
        let need_rows = if want_mtp && end > win_start {
            end - p.next.max(win_start)
        } else {
            0
        };
        let chunk_len = end - p.next;
        let r: Result<(), EngineError> = if need_rows > 0 {
            match self
                .exec
                .forward_batch_collect_hiddens_tail(&p.prep.tokens[p.next..end], p.next, &p.prep.pages, need_rows)
            {
                Ok(rows) => {
                    let filled: Vec<Vec<f32>> = rows.into_iter().skip(chunk_len - need_rows).collect();
                    p.mtp_tail.extend(filled);
                    if p.mtp_tail.len() > 256 {
                        let cut = p.mtp_tail.len() - 256;
                        p.mtp_tail.drain(..cut);
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else {
            let out = Out {
                logits: is_last,
                hidden: false,
            };
            self.exec.forward_batch(&p.prep.tokens[p.next..end], p.next, &p.prep.pages, out)
        };
        p.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
        r?;
        p.next = end;
        if !is_last && p.bounds.get(p.bound_idx) == Some(&end) {
            self.slot_snapshot(&mut p.prep, end)?;
            p.bound_idx += 1;
        }
        Ok(is_last)
    }

    /// Completes a pending slot whose prompt has been fully evaluated.
    pub fn finish_slot(&mut self, mut p: PendingSlot) -> Result<ActiveSlot, EngineError> {
        debug_assert!(p.next >= p.prep.prompt_len);
        self.hybrid_pending = false;
        p.prep.mtp_rows = std::mem::take(&mut p.mtp_tail);
        self.finish_slot_open(&p.req, p.prep, p.prefill_ms)
    }

    /// Drops a pending slot (client went away or an error elsewhere), freeing its KV pages.
    pub fn abort_pending(&mut self, p: PendingSlot) {
        self.hybrid_pending = false;
        self.pager.release(&p.prep.pages);
        if let Some(id) = p.prep.rec_slot {
            self.release_rec_slot(id);
        }
        self.swa_end(p.prep.swa_lease, None);
    }

    /// Completes `open_slot` after the prompt has been evaluated: saves recurrent state, publishes the
    /// prefix to the radix cache and builds the slot's sampler / detokenizer state.
    fn finish_slot_open(&mut self, req: &GenRequest, prep: PreparedSlot, prompt_ms: f64) -> Result<ActiveSlot, EngineError> {
        let PreparedSlot {
            tokens,
            has_images,
            cache_keys,
            slot_delta,
            rec_slot,
            swa_lease,
            cache_n,
            pages,
            prompt_len,
            mtp_rows,
            mut turn_snap,
            ..
        } = prep;
        // Native MTP state for multi-slot decode: the prefill collected the prompt tail's residual hidden rows
        // when this request is eligible. Warm the slot's drafter KV on up to 256 prompt pairs while the working
        // state still holds this sequence's prefill result (the slot's own drafter caches travel with `slot_state_save`).
        let prefill_h = if rec_slot.is_some() && !has_images && self.slot_mtp_ok(req) {
            self.exec.mtp_hidden().to_vec()
        } else {
            Vec::new()
        };
        let mtp_ok = !prefill_h.is_empty();
        let mut mtp_pos = 0usize;
        if mtp_ok && std::env::var("OCAK_SLOTS_MTP_WARM").map_or(true, |v| v != "0") && rec_slot.is_some() {
            // Prefix hits and snapshot boundaries may leave less than a full window.
            let pairs = mtp_rows.len().min(prompt_len).saturating_sub(1);
            if pairs > 0 {
                match self.exec.mtp_warm(&mtp_rows[..pairs], &tokens[prompt_len - pairs..prompt_len], 0) {
                    Ok(n) => mtp_pos = n,
                    Err(e) => eprintln!("ocak: qwen4exp slot MTP prompt warm failed: {e}"),
                }
            }
        }
        if let Some(id) = rec_slot {
            let mut r = Ok(());
            if slot_turn_snap(&self.cfg.arch) && end_snap_arch(&self.cfg.arch) && !has_images && park_max() > 0 {
                r = self
                    .exec
                    .export_linear_state()
                    .map(|b| turn_snap = b.map(|b| (tokens[..prompt_len].to_vec(), b)));
            }
            if let Err(e) = r.and_then(|()| self.exec.slot_state_save(id)) {
                self.pager.release(&pages);
                self.release_rec_slot(id);
                self.swa_end(swa_lease, None);
                return Err(e);
            }
        }
        let prefill_eval_n = prompt_len - cache_n;
        if has_images {
            self.pager.insert_prefix(&cache_keys, &pages);
        } else if !self.cfg.is_hybrid || self.rec_ok {
            self.pager.insert_prefix(&tokens, &pages);
        }

        let mut sampler = Sampler::new(req.sampler.clone());
        for &t in &tokens {
            sampler.accept(t);
        }
        let in_think = self.prompt_in_think(&tokens);
        let json_g = req
            .json_mode
            .then(|| JsonGate::new(in_think, self.tokenizer.token_id("</think>"), req.json_schema.as_deref()));
        let think_gov = req.thinking.as_ref().and_then(|tc| {
            let open = self.tokenizer.token_id("<think>")?;
            let close = self.tokenizer.token_id("</think>")?;
            Some(ThinkingGovernor::new(open, close, tc.max_tokens).starting_in_thinking(in_think))
        });
        Ok(ActiveSlot {
            max_tokens: req.max_tokens,
            stopf: StopFilter::new(&req.stop),
            tokens,
            eval_len: prompt_len,
            pages,
            pager_epoch: self.pager_epoch,
            logits: self.exec.logits().to_vec(),
            sampler,
            detok: IncrementalDetokenizer::new(),
            json_g,
            think_gov,
            gen_tokens: Vec::new(),
            full_text: String::new(),
            finish: FinishReason::Length,
            prompt_len,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            t_dec: Instant::now(),
            done: false,
            rec_slot,
            swa_lease,
            swa_written: 0,
            park_snap: (rec_slot.is_some() && slot_turn_snap(&self.cfg.arch)).then_some(turn_snap),
            lp_k: req.logprobs,
            logprobs: Vec::new(),
            rope_delta: slot_delta,
            cache_keys,
            mtp_ok,
            mtp_paused: false,
            solo_mtp_pos: None,
            mtp_h: prefill_h,
            mtp_pos,
            mtp_ema: 0.80,
            mtp_step: 0,
            forced_tok: None,
            mtp_drafted: 0,
            mtp_accepted: 0,
        })
    }

    /// Row-batch concurrent slots. A lone eligible slot may emit additional verified tokens.
    /// Returns `done[i]` for each slot.
    pub fn step_slots<F>(&mut self, slots: &mut [ActiveSlot], mut on_token: F) -> Result<Vec<bool>, EngineError>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        let n_slots = slots.iter().filter(|s| !s.done).count();
        let mut need_fwd: Vec<usize> = Vec::with_capacity(slots.len());
        for (i, s) in slots.iter_mut().enumerate() {
            if s.done {
                continue;
            }
            if s.pager_epoch != self.pager_epoch {
                return Err(EngineError::Context("active slot invalidated by clear_kv".into()));
            }
            if s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx {
                s.done = true;
                let tail = s.drain_tail();
                if !tail.is_empty() {
                    let _ = on_token(i, 0, &tail);
                }
                continue;
            }
            let raw_logits = s.lp_k.map(|_| s.logits.clone());
            let next_tok = if let Some(ft) = s.forced_tok.take() {
                ft
            } else if let Some(forced) = s.think_gov.as_mut().and_then(|g| g.forced_next()) {
                forced
            } else {
                if let Some(jg) = &s.json_g {
                    jg.mask_logits(&self.tokenizer, &mut s.logits);
                }
                s.sampler.sample(&mut s.logits)
            };
            if let (Some(k), Some(raw)) = (s.lp_k, &raw_logits) {
                s.logprobs.push(token_logprob(&self.tokenizer, raw, next_tok, k));
            }
            if self.tokenizer.is_eog(next_tok) {
                s.finish_eog(i, &mut on_token);
                continue;
            }
            s.sampler.accept(next_tok);
            if let Some(tg) = &mut s.think_gov {
                tg.observe(next_tok);
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            if let Some(jg) = &mut s.json_g {
                jg.observe(next_tok, bytes);
            }
            let piece = s.detok.push(bytes);
            s.gen_tokens.push(next_tok);
            s.tokens.push(next_tok);
            let (emit, stopped) = s.stopf.push(&piece);
            s.full_text.push_str(&emit);
            if stopped {
                s.finish = FinishReason::Stop;
                s.done = true;
                let _ = on_token(i, next_tok, &emit);
                continue;
            }
            if !on_token(i, next_tok, &emit) {
                s.finish = FinishReason::Cancelled;
                s.done = true;
                continue;
            }
            if s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx {
                s.done = true;
                let tail = s.drain_tail();
                if !tail.is_empty() {
                    let _ = on_token(i, 0, &tail);
                }
                continue;
            }
            let pos = s.tokens.len() - 1;
            let need = pos / PAGE_TOKENS + 1;
            let mut exhausted = false;
            while s.pages.len() < need {
                match self.pager.alloc_page() {
                    Some(pg) => s.pages.push(pg),
                    None => {
                        exhausted = true;
                        break;
                    }
                }
            }
            if exhausted {
                // Out of KV pages: with other sequences in flight, end this one at its current length
                // (its pages return to the pool when it closes) instead of failing the whole batch.
                if n_slots < 2 {
                    return Err(EngineError::KvExhausted);
                }
                s.finish = FinishReason::Length;
                s.done = true;
                let tail = s.drain_tail();
                if !tail.is_empty() {
                    let _ = on_token(i, 0, &tail);
                }
                continue;
            }
            need_fwd.push(i);
        }

        invalidate_interleaved(slots, &need_fwd, self.hybrid_pending);
        if need_fwd.len() >= 2 {
            let steps: Vec<SlotStep<'_>> = need_fwd
                .iter()
                .map(|&idx| {
                    let s = &slots[idx];
                    SlotStep {
                        token: *s.tokens.last().unwrap(),
                        pos: s.tokens.len() - 1,
                        page_table: &s.pages,
                        rec_slot: s.rec_slot.unwrap_or(usize::MAX),
                        rope_delta: s.rope_delta,
                        swa_lease: s.swa_lease.unwrap_or(0),
                    }
                })
                .collect();
            if let Some(all_logits) = self.exec.forward_multi_slot(&steps)? {
                for (&idx, l) in need_fwd.iter().zip(all_logits) {
                    slots[idx].logits = l;
                    slots[idx].eval_len = slots[idx].tokens.len();
                }
            } else {
                for &idx in &need_fwd {
                    self.forward_one_slot(&mut slots[idx])?;
                }
            }
        } else if let Some(&idx) = need_fwd.first() {
            if slots[idx].mtp_paused && !self.hybrid_pending {
                // Alone again: this step runs without a draft and gives the hidden row for the next one.
                slots[idx].mtp_paused = false;
                slots[idx].mtp_ok = true;
            }
            if slots[idx].mtp_ok && slots[idx].rec_slot.is_some() {
                self.step_slot_mtp(&mut slots[idx], idx, &mut on_token)?;
            } else {
                // While a hybrid prompt is chunk-prefilling, forward_one_slot parks and restores the whole
                // working recurrent state (~600 MiB of copies per token on 27B). The multi-slot path runs
                // on the slot's own state in place, so use it for a single step too.
                let mut done = false;
                if self.hybrid_pending && slots[idx].rec_slot.is_some() {
                    let s = &slots[idx];
                    let step = SlotStep {
                        token: *s.tokens.last().unwrap(),
                        pos: s.tokens.len() - 1,
                        page_table: &s.pages,
                        rec_slot: s.rec_slot.unwrap_or(usize::MAX),
                        rope_delta: s.rope_delta,
                        swa_lease: s.swa_lease.unwrap_or(0),
                    };
                    if let Some(mut l) = self.exec.forward_multi_slot(&[step])? {
                        slots[idx].logits = l.swap_remove(0);
                        slots[idx].eval_len = slots[idx].tokens.len();
                        done = true;
                    }
                }
                if !done {
                    self.forward_one_slot(&mut slots[idx])?;
                }
            }
        }

        Ok(slots.iter().map(|s| s.done).collect())
    }

    /// Finalizes an `ActiveSlot`, registering its evaluated pages in the Radix KV tree and releasing active refs.
    pub fn close_slot(&mut self, mut slot: ActiveSlot) -> GenResult {
        slot.drain_tail();
        if let Some(id) = slot.rec_slot.take() {
            // Error cleanup can close unfinished slots with partially updated recurrent state.
            let solo = slot.park_snap.take();
            let park = if solo.is_some() {
                park_max() > 0
            } else {
                self.slot_parking_enabled()
            };
            if slot.pager_epoch == self.pager_epoch && slot.done && park {
                if let Err(e) = self.park_slot_state(id, &slot.tokens, slot.eval_len, solo) {
                    eprintln!("ocak: could not park slot sequence for prefix reuse: {e}");
                }
            }
            self.release_rec_slot(id);
        }
        // Keep the ring lease for adoption by a continuation (not for image prompts or after a cache clear).
        let keep = (slot.cache_keys.is_empty() && slot.pager_epoch == self.pager_epoch)
            .then(|| slot.tokens[..slot.eval_len.min(slot.tokens.len())].to_vec());
        match (slot.swa_lease.take(), keep, &mut self.swa) {
            (Some(l), Some(t), Some((_, leases))) => leases.retain_written(l, t, slot.swa_written),
            (l, _, _) => self.swa_end(l, None),
        }
        if slot.pager_epoch == self.pager_epoch {
            let upto = slot.eval_len.min(slot.tokens.len());
            if !slot.cache_keys.is_empty() {
                if upto > slot.prompt_len {
                    let mut keys = slot.cache_keys.clone();
                    keys.extend_from_slice(&slot.tokens[slot.prompt_len..upto]);
                    self.pager.insert_prefix(&keys, &slot.pages);
                }
            } else if !self.cfg.is_hybrid {
                self.pager.insert_prefix(&slot.tokens[..upto], &slot.pages);
            }
            self.pager.release(&slot.pages);
        }
        let dec_ms = slot.t_dec.elapsed().as_secs_f64() * 1000.0;
        let timings = Timings {
            prompt_n: slot.prompt_len,
            cache_n: slot.cache_n,
            prompt_ms: slot.prompt_ms,
            prompt_per_second: if slot.prompt_ms > 0.0 {
                slot.prefill_eval_n as f64 / (slot.prompt_ms / 1000.0)
            } else {
                0.0
            },
            predicted_n: slot.gen_tokens.len(),
            predicted_ms: dec_ms,
            predicted_per_second: if dec_ms > 0.0 {
                slot.gen_tokens.len() as f64 / (dec_ms / 1000.0)
            } else {
                0.0
            },
            mtp_drafted: slot.mtp_drafted,
            mtp_accepted: slot.mtp_accepted,
        };
        GenResult {
            stop_sequence: slot.stopf.matched().map(str::to_string),
            text: slot.full_text,
            tokens: slot.gen_tokens,
            logprobs: slot.logprobs,
            finish_reason: slot.finish,
            timings,
        }
    }
}

/// A request prepared for evaluation: prompt tokens, matched prefix pages and allocated KV pages.
struct PreparedSlot {
    tokens: Vec<u32>,
    spans: Vec<ImageSpan>,
    has_images: bool,
    cache_keys: Vec<u32>,
    slot_delta: i64,
    rec_slot: Option<usize>,
    swa_lease: Option<usize>,
    cache_n: usize,
    pages: Vec<u32>,
    prompt_len: usize,
    /// Residual hidden rows of the evaluated prompt tail (last <= 256 tokens) for the slot's MTP warm-up.
    mtp_rows: Vec<Vec<f32>>,
    /// Nemotron-H: where to take the turn-start snapshot, and the one that `close_slot` parks with the sequence.
    snap_at: Option<usize>,
    turn_snap: Option<(Vec<u32>, Vec<u8>)>,
}

/// A slot whose prompt is being evaluated chunk by chunk (see `Engine::begin_slot_chunked`).
pub struct PendingSlot {
    prep: PreparedSlot,
    req: GenRequest,
    next: usize,
    /// Positions where the evaluation must stop to capture a recurrent-state snapshot, then the prompt end.
    bounds: Vec<usize>,
    bound_idx: usize,
    prefill_ms: f64,
    /// Rolling tail (last <= 256) of the evaluated prompt tokens' residual hidden rows for MTP warm-up.
    mtp_tail: Vec<Vec<f32>>,
}

impl PendingSlot {
    /// Prompt tokens still to evaluate.
    pub fn remaining(&self) -> usize {
        self.prep.prompt_len.saturating_sub(self.next)
    }
}

// A plain interleaved forward does not advance the drafter's hidden row or KV position.
fn invalidate_interleaved(slots: &mut [ActiveSlot], rows: &[usize], pending: bool) {
    if rows.len() > 1 || pending {
        for &idx in rows {
            slots[idx].pause_drafter();
        }
    }
}

pub(crate) fn slot_mtp_enabled() -> bool {
    std::env::var_os("OCAK_DISABLE_MTP").is_none() && std::env::var("OCAK_SLOTS_MTP").map_or(true, |v| v != "0")
}

pub struct ActiveSlot {
    max_tokens: usize,
    stopf: StopFilter,
    tokens: Vec<u32>,
    eval_len: usize,
    pages: Vec<u32>,
    pager_epoch: u64,
    logits: Vec<f32>,
    sampler: Sampler,
    detok: IncrementalDetokenizer,
    json_g: Option<JsonGate>,
    think_gov: Option<ThinkingGovernor>,
    gen_tokens: Vec<u32>,
    full_text: String,
    finish: FinishReason,
    prompt_len: usize,
    cache_n: usize,
    prefill_eval_n: usize,
    prompt_ms: f64,
    t_dec: Instant,
    done: bool,
    /// Recurrent-state slot (hybrid models).
    rec_slot: Option<usize>,
    /// SWA ring lease (models with an SWA KV pool).
    swa_lease: Option<usize>,
    /// Ring positions written so far when that may be past `tokens` (rejected drafts before a hand-over), else 0.
    swa_written: usize,
    /// Handed over from the single-request path of an executor that keeps whole sequences (Qwen4): the end of the slot
    /// parks it for that path's next turn, with this turn-start snapshot.
    park_snap: Option<Option<(Vec<u32>, Vec<u8>)>>,
    lp_k: Option<usize>,
    logprobs: Vec<TokenLogprob>,
    /// RoPE position minus KV slot of this sequence (images shift the text that follows them).
    rope_delta: i64,
    /// Radix keys of the prompt when it holds images (pad tokens replaced by content-derived ids); empty otherwise.
    cache_keys: Vec<u32>,
    /// Multi-slot native MTP state: the slot's drafter is warmed on the prompt tail and drafts 1..3 tokens per step.
    mtp_ok: bool,
    /// See `pause_drafter`.
    mtp_paused: bool,
    /// Next position of the single-request path's drafter when this slot came from there (`resume_solo`).
    solo_mtp_pos: Option<usize>,
    /// The slot's MTP drafter KV/indexer caches live in its own `SeqSet` (`slot_state_load`/`slot_state_save`).
    mtp_h: Vec<f32>,
    mtp_pos: usize,
    mtp_ema: f32,
    mtp_step: usize,
    /// Already selected by greedy or sampled verification; do not sample it twice.
    forced_tok: Option<u32>,
    mtp_drafted: usize,
    mtp_accepted: usize,
}

impl ActiveSlot {
    /// Stops drafting while the slot is stepped together with others. Its drafter caches stay: once it runs alone again,
    /// drafts go on from them, with the tokens in between missing from the drafter's context (they are only drafts).
    fn pause_drafter(&mut self) {
        self.mtp_paused |= self.mtp_ok;
        self.mtp_ok = false;
        self.mtp_h = Vec::new();
    }

    fn disable_drafter(&mut self) {
        self.mtp_paused = false;
        self.mtp_ok = false;
        self.mtp_h = Vec::new();
        self.mtp_pos = 0;
    }

    fn finish_eog(&mut self, i: usize, emit: &mut impl FnMut(usize, u32, &str) -> bool) {
        self.finish = FinishReason::Stop;
        self.done = true;
        let tail = self.drain_tail();
        if !tail.is_empty() {
            emit(i, 0, &tail);
        }
    }

    /// Log-probabilities recorded so far (empty unless the request set `GenRequest::logprobs`).
    pub fn logprobs(&self) -> &[TokenLogprob] {
        &self.logprobs
    }
}

/// JSON-mode grammar that only starts after the reasoning block: when the prompt ends inside an
/// open `<think>` (templates that open it for the model), the model must be free to think and
/// to emit `</think>`; the JSON constraint applies to the answer after it.
enum JsonG {
    Free(JsonGrammar),
    Schema(ocak_tok::SchemaGrammar),
}

impl JsonG {
    fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        match self {
            JsonG::Free(g) => g.mask_logits(tok, logits),
            JsonG::Schema(g) => g.mask_logits(tok, logits),
        }
    }
    fn feed_byte(&mut self, b: u8) {
        match self {
            JsonG::Free(g) => {
                g.feed_byte(b);
            }
            JsonG::Schema(g) => {
                g.feed_byte(b);
            }
        }
    }
}

struct JsonGate {
    g: JsonG,
    /// `</think>` id while the generation is still inside the reasoning block.
    wait_close: Option<u32>,
}

impl JsonGate {
    fn new(prompt_in_think: bool, think_close: Option<u32>, schema: Option<&serde_json::Value>) -> Self {
        let g = match schema.map(ocak_tok::SchemaGrammar::new) {
            Some(Ok(g)) => JsonG::Schema(g),
            Some(Err(e)) => {
                eprintln!("ocak: json_schema not enforced ({e}); constraining to a JSON object");
                JsonG::Free(JsonGrammar::new_object())
            }
            None => JsonG::Free(JsonGrammar::new_object()),
        };
        Self {
            g,
            wait_close: think_close.filter(|_| prompt_in_think),
        }
    }

    fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        if self.wait_close.is_none() {
            self.g.mask_logits(tok, logits);
        }
    }

    fn observe(&mut self, id: u32, bytes: &[u8]) {
        match self.wait_close {
            Some(close) => {
                if id == close {
                    self.wait_close = None;
                }
            }
            None => {
                for &b in bytes {
                    self.g.feed_byte(b);
                }
            }
        }
    }
}

impl ActiveSlot {
    /// Releases text held by the detokenizer / stop filter at the end of generation (nothing
    /// after a stop sequence), appends it to `full_text` and returns it for streaming.
    fn drain_tail(&mut self) -> String {
        if self.stopf.stopped() {
            return String::new();
        }
        let (mut tail, _) = self.stopf.push(&self.detok.flush());
        tail.push_str(&self.stopf.flush());
        self.full_text.push_str(&tail);
        tail
    }
}

/// Free VRAM (bytes) left for the KV cache after loading `weight_bytes` of weights, from the
/// amdgpu sysfs counters. Keeps a margin for activations, staging, scratch and other apps.
/// Returns None when no AMD GPU telemetry is available (no clamping is applied then).
/// MTP drafter from another GGUF (`OCAK_MTP_FROM`): same architecture, width, layer count and
/// vocabulary as the loaded model, with a NextN layer.
/// Log-softmax data for `tok` and the `k` most likely tokens of `raw` logits.
fn token_logprob(tokenizer: &Tokenizer, raw: &[f32], tok: u32, k: usize) -> TokenLogprob {
    let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = raw.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    let lp = |i: usize| (raw[i] as f64 - lse) as f32;
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    if k > 0 {
        for (i, &x) in raw.iter().enumerate() {
            if top.len() == k && x <= top[k - 1].1 {
                continue;
            }
            let pos = top.iter().position(|&(_, v)| x > v).unwrap_or(top.len());
            top.insert(pos, (i, x));
            top.truncate(k);
        }
    }
    TokenLogprob {
        token: tok,
        bytes: tokenizer.token_bytes(tok),
        logprob: raw.get(tok as usize).map_or(f32::NEG_INFINITY, |_| lp(tok as usize)),
        top: top
            .into_iter()
            .map(|(i, _)| (i as u32, tokenizer.token_bytes(i as u32), lp(i)))
            .collect(),
    }
}

/// Drafted tokens per verify step with a draft model (`OCAK_DRAFT_TOKENS`, default 5, 1..=12; longer verify passes stop being free).
fn draft_tokens_per_step() -> usize {
    std::env::var("OCAK_DRAFT_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5)
        .clamp(1, 12)
}

/// Loads the model named by `OCAK_DRAFT_MODEL` as a speculative-decoding draft for a target with
/// `target_tok`. `None` (with a message) when it is unset, cannot be loaded, or its vocabulary differs.
fn load_draft_model(choice: &DraftChoice, target_tok: &Tokenizer, opts: &EngineOptions) -> Option<Box<NativeEngine>> {
    let (path, from) = match choice {
        DraftChoice::Model { path, .. } => (path.clone(), "draft-model"),
        DraftChoice::FromEnv => (
            PathBuf::from(std::env::var("OCAK_DRAFT_MODEL").ok().filter(|s| !s.is_empty())?),
            "OCAK_DRAFT_MODEL",
        ),
        DraftChoice::Off => return None,
    };
    match build_draft_model(&path, target_tok, opts) {
        Ok(d) => {
            eprintln!("ocak: draft model {} attached", path.display());
            Some(d)
        }
        Err(e) => {
            eprintln!("ocak: {from}={} ignored: {e}", path.display());
            None
        }
    }
}

/// Loads `path` as a draft for a target with `target_tok`; fails when its vocabulary is not a prefix
/// of the target's (its token ids must mean the same to the target).
fn build_draft_model(path: &Path, target_tok: &Tokenizer, opts: &EngineOptions) -> Result<Box<NativeEngine>, EngineError> {
    let d_opts = EngineOptions {
        backend: opts.backend,
        max_ctx: opts.max_ctx,
        kv_pages: opts.kv_pages,
    };
    let mut d = NativeEngine::load_with(path, d_opts, DraftChoice::Off)?;
    if !target_tok.accepts_draft_vocab(&d.tokenizer) {
        return Err(EngineError::Unsupported(
            "the draft model's vocabulary is not a prefix of the target model's".into(),
        ));
    }
    // The draft only proposes tokens: no speculation of its own.
    d.mtp = None;
    d.prompt_lookup = false;
    d.draft = None;
    Ok(Box::new(d))
}

/// Tokens per DFlash draft on LFM3. A plain step of this small model costs no more than two or three more rows in a verify,
/// and a verify of up to 8 rows reads each weight once, so short drafts win over the drafter's full block of 15.
const HYBRID_DFLASH_DRAFTS: usize = 7;

/// Default drafted tokens per prompt-lookup step (and starting length for adaptive lookup).
const LOOKUP_MAX_DRAFTS: usize = 3;
/// Peak drafted tokens per adaptive prompt-lookup step on pure-attention Vulkan models
/// (`1 + 7 = 8` fits in a single `qmv_q8` / `qmvm` `MAXB = 8` pass with 0 recurrent snapshot VRAM).
const LOOKUP_MAX_DRAFTS_ADAPTIVE: usize = 7;

impl NativeEngine {
    /// Reserves a recurrent-state slot (device memory) for a new hybrid sequence; `None` when the
    /// executor has no memory for another one.
    fn acquire_rec_slot(&mut self) -> Result<Option<usize>, EngineError> {
        let id = self.rec_slot_free.pop().unwrap_or(self.rec_slot_next);
        if !self.exec.slot_state_alloc(id)? {
            return Ok(None);
        }
        if id == self.rec_slot_next {
            self.rec_slot_next += 1;
        }
        Ok(Some(id))
    }

    fn release_rec_slot(&mut self, id: usize) {
        self.exec.slot_state_free(id);
        self.rec_slot_free.push(id);
    }

    /// Only Qwen4 text slots with unconstrained output can use the native drafter.
    fn slot_mtp_ok(&self, req: &GenRequest) -> bool {
        self.native_mtp
            && self.verify_cap >= 1
            && self.cfg.arch == "qwen4exp"
            && req.images.is_empty()
            && slot_mtp_enabled()
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
    }

    /// One multi-slot decode step with native MTP (Qwen4): the slot drafts 1..3 tokens through the shared MTP
    /// head (its own per-slot drafter KV/indexer caches and hidden state), verifies them in one batched pass on
    /// the slot's own recurrent state, accepts the greedy/sampled prefix and rolls the recurrent state back.
    /// On any non-eligible step (grammar, thinking, logprobs) it falls back to a plain single-token step.
    fn step_slot_mtp<F>(&mut self, s: &mut ActiveSlot, i: usize, on_token: &mut F) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        let Some(id) = s.rec_slot else {
            return self.forward_one_slot(s);
        };
        let pos = s.tokens.len() - 1;
        let mtp_ready = s.mtp_ok && s.lp_k.is_none() && s.json_g.is_none() && s.think_gov.is_none();
        if !mtp_ready || s.mtp_h.is_empty() {
            return self.forward_one_slot(s);
        }
        let want_nd = self.verify_cap.min(3);
        let probe = s.mtp_step.is_multiple_of(16);
        s.mtp_step += 1;
        // Skip drafting while recent accept-per-draft is too low to pay for the verify batch
        // (a 2-token verify costs ~1.8x a single token); probe every 16 tokens to notice recovery.
        if !probe && s.mtp_ema < 0.55 {
            return self.forward_one_slot(s);
        }
        let mut nd = if s.mtp_ema >= 0.80 { want_nd } else { 1 };
        let room = s
            .max_tokens
            .saturating_sub(s.gen_tokens.len() + 1)
            .min(self.max_ctx.saturating_sub(s.tokens.len() + 1));
        nd = nd.min(room);
        while nd > 0 && s.pages.len() < (pos + nd) / PAGE_TOKENS + 1 {
            match self.pager.alloc_page() {
                Some(pg) => s.pages.push(pg),
                None => nd -= 1,
            }
        }
        if nd == 0 {
            return self.forward_one_slot(s);
        }
        self.exec.slot_state_load(id)?;
        let outcome = (|| -> Result<(), EngineError> {
            self.exec.set_rope_delta(s.rope_delta)?;
            if let Some(l) = s.swa_lease {
                self.exec.set_swa_lease(l);
            }
            let next_tok = *s.tokens.last().unwrap();
            let p0 = s.mtp_pos;
            let mut drafts: Vec<u32> = Vec::with_capacity(nd);
            if let Some(d) = self.dr_draft(&s.mtp_h, next_tok, p0) {
                drafts.push(d);
                while drafts.len() < nd {
                    let at = p0 + drafts.len();
                    match self.dr_chain(*drafts.last().unwrap(), at) {
                        Some(d2) => drafts.push(d2),
                        None => break,
                    }
                }
            }
            let mut verified = false;
            if !drafts.is_empty() {
                let vtoks: Vec<u32> = std::iter::once(next_tok).chain(drafts.iter().copied()).collect();
                let greedy = {
                    let p = s.sampler.params();
                    p.temperature <= 0.0 && (p.repeat_penalty - 1.0).abs() < 1e-6 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0
                };
                let mut vrows: Option<Vec<u32>> = None;
                let mut lsrows: Option<Vec<Vec<f32>>> = None;
                let mut hs: Vec<Vec<f32>> = Vec::new();
                let mut ok = false;
                if greedy {
                    if let Some((v, h)) = self.exec.forward_verify_argmax(&vtoks, pos, &s.pages)? {
                        vrows = Some(v);
                        hs = h;
                        ok = true;
                    }
                } else if let Some((ls, h)) = self.exec.forward_verify_logits(&vtoks, pos, &s.pages)? {
                    lsrows = Some(ls);
                    hs = h;
                    ok = true;
                }
                if ok {
                    verified = true;
                    let nd = drafts.len();
                    s.mtp_drafted += nd;
                    let mut chosen = if greedy {
                        vrows.as_ref().unwrap()[0]
                    } else {
                        s.sampler.sample(&mut lsrows.as_mut().unwrap()[0])
                    };
                    let mut acc = 0usize;
                    let mut next_pos = p0 + 1;
                    let mut early = false;
                    while acc < nd && chosen == drafts[acc] {
                        let dt = drafts[acc];
                        if self.tokenizer.is_eog(dt) {
                            self.exec.restore_recurrent_to(acc)?;
                            s.finish_eog(i, on_token);
                            s.eval_len = s.tokens.len();
                            early = true;
                            break;
                        }
                        s.mtp_accepted += 1;
                        s.sampler.accept(dt);
                        let b2 = self.tokenizer.token_bytes_ref(dt);
                        let p2 = s.detok.push(b2);
                        s.gen_tokens.push(dt);
                        s.tokens.push(dt);
                        let (emit, stopped) = s.stopf.push(&p2);
                        s.full_text.push_str(&emit);
                        if stopped {
                            let _ = on_token(i, dt, &emit);
                            s.finish = FinishReason::Stop;
                            s.done = true;
                            if acc + 1 < nd {
                                self.exec.restore_recurrent_to(acc + 1)?;
                            }
                            s.eval_len = s.tokens.len();
                            early = true;
                            break;
                        }
                        if !on_token(i, dt, &emit) {
                            s.finish = FinishReason::Cancelled;
                            s.done = true;
                            if acc + 1 < nd {
                                self.exec.restore_recurrent_to(acc + 1)?;
                            }
                            s.eval_len = s.tokens.len();
                            early = true;
                            break;
                        }
                        if s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx {
                            s.done = true;
                            if acc + 1 < nd {
                                self.exec.restore_recurrent_to(acc + 1)?;
                            }
                            s.eval_len = s.tokens.len();
                            let tail = s.drain_tail();
                            if !tail.is_empty() {
                                let _ = on_token(i, 0, &tail);
                            }
                            early = true;
                            break;
                        }
                        if self.dr_warm(&hs[acc], dt, next_pos) {
                            next_pos += 1;
                        }
                        acc += 1;
                        if acc < nd {
                            chosen = if greedy {
                                vrows.as_ref().unwrap()[acc]
                            } else {
                                s.sampler.sample(&mut lsrows.as_mut().unwrap()[acc])
                            };
                        }
                    }
                    if !early {
                        s.mtp_ema = 0.8 * s.mtp_ema + 0.2 * (acc as f32 / nd as f32);
                        if acc < nd {
                            self.exec.restore_recurrent_to(acc)?;
                            s.forced_tok = Some(chosen);
                            s.eval_len = s.tokens.len();
                            s.mtp_h = hs[acc].clone();
                            s.mtp_pos = next_pos;
                        } else {
                            if greedy {
                                s.forced_tok = Some(vrows.as_ref().unwrap()[nd]);
                                s.mtp_h = hs[nd].clone();
                            } else {
                                s.logits.copy_from_slice(&lsrows.as_ref().unwrap()[nd]);
                                s.mtp_h = hs[nd].clone();
                                s.forced_tok = None;
                            }
                            s.eval_len = s.tokens.len();
                            s.mtp_pos = next_pos;
                        }
                    }
                }
            }
            if !verified {
                // Unsupported verification cannot keep a coherent draft history.
                s.disable_drafter();
                self.forward_loaded_slot(s)?;
                s.forced_tok = None;
            }
            Ok(())
        })();
        let save = self.exec.slot_state_save(id);
        outcome.and(save)
    }

    /// One decode step for a single slot through the working state (hybrid: slot state in/out).
    fn forward_one_slot(&mut self, s: &mut ActiveSlot) -> Result<(), EngineError> {
        // A chunked hybrid prompt in progress owns the working recurrent state: park it while this slot uses it.
        let parked = if self.hybrid_pending { self.exec.export_recurrent()? } else { None };
        if self.hybrid_pending && parked.is_none() {
            return Err(EngineError::Backend("cannot park the recurrent state of a pending prompt".into()));
        }
        let result = (|| {
            if let Some(id) = s.rec_slot {
                self.exec.slot_state_load(id)?;
            }
            let forward = self.forward_loaded_slot(s);
            let save = s.rec_slot.map(|id| self.exec.slot_state_save(id)).transpose();
            forward.and(save.map(|_| ()))
        })();
        let restored = parked.map(|state| self.exec.import_recurrent(&state)).transpose();
        result.and(restored.map(|_| ()))
    }

    fn forward_loaded_slot(&mut self, s: &mut ActiveSlot) -> Result<(), EngineError> {
        self.exec.set_rope_delta(s.rope_delta)?;
        if let Some(l) = s.swa_lease {
            self.exec.set_swa_lease(l);
        }
        self.exec.forward(
            *s.tokens.last().unwrap(),
            s.tokens.len() - 1,
            &s.pages,
            Out {
                logits: true,
                hidden: s.mtp_ok,
            },
        )?;
        s.logits.copy_from_slice(self.exec.logits());
        if s.mtp_ok {
            s.mtp_h.clear();
            s.mtp_h.extend_from_slice(self.exec.mtp_hidden());
        }
        s.eval_len = s.tokens.len();
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Recurrent-state prefix reuse (hybrid models)
//
// DeltaNet / ShortConv layers carry a state that summarises the whole prefix, so a cached KV
// prefix is only usable together with the recurrent state at the same position. During prefill the
// engine captures that state at page-aligned positions and keeps it (host memory, LRU, byte budget)
// keyed by a hash of the token prefix. A later prompt resumes from the longest snapshot that is
// still covered by KV pages in the radix tree.
// ---------------------------------------------------------------------------------------------

type SnapKey = (u64, u64);

/// A sequence parked in host memory (`NativeEngine::park_live`): its id in the executor, its valid length, the tokens
/// its live state holds (in-place resume) and its turn-start snapshot.
struct ParkedSeq {
    id: usize,
    len: usize,
    tokens: Vec<u32>,
    snap: Option<(Vec<u32>, Vec<u8>)>,
    used: u64,
    /// A finished slot's full sequence (token history + recurrent state), not the solo working state.
    slot: bool,
}

/// Most sequences kept in host memory (`OCAK_PARK_SEQS`, default 4; 0 turns parking off).
fn park_max() -> usize {
    std::env::var("OCAK_PARK_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

/// Shortest sequence worth parking (`OCAK_PARK_MIN`, default 256 tokens, Nemotron-H 1024): a shorter one costs little to
/// evaluate again. Nemotron-H's Mamba states make even a short sequence 50-170 MiB.
fn park_min(arch: &str) -> usize {
    let default = if arch.starts_with("nemotron_h") { 1024 } else { 256 };
    std::env::var("OCAK_PARK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Reuse a finished slot's full sequence when a later concurrent request extends the same token history.
/// Opt-in: keeping these host/GTT snapshots has a cost even when the prefix is never reused.
fn slot_prefix_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QWEN4_SLOT_PREFIX").is_ok_and(|v| v == "1"))
}

/// A stop, cancellation or length limit can leave a sampled token that never went through forward.
/// Never truncate to the working set's capacity: it can differ from the slot's, and recurrent state cannot rewind.
fn evaluated_history(tokens: &[u32], eval_len: usize, min: usize) -> Option<&[u32]> {
    tokens.get(..eval_len).filter(|t| !t.is_empty() && t.len() >= min)
}

/// Qwen4 load/save swap handles. Restore the working set even on allocation refusal or copy failure.
fn copy_slot_to_host(exec: &mut dyn Executor, slot: usize, id: usize, len: usize) -> Result<bool, EngineError> {
    exec.slot_state_load(slot)?;
    let result = exec.park_sequence(id, len);
    exec.slot_state_save(slot)?;
    result
}

/// Longest parked slot whose exact token history is a prefix of `tokens`. Matching the whole history (not a
/// hash) keeps a mid-conversation edit from silently reusing a state that describes different tokens.
fn slot_park_match(parked: &[ParkedSeq], tokens: &[u32]) -> Option<(usize, usize)> {
    let limit = tokens.len().saturating_sub(1);
    parked
        .iter()
        .enumerate()
        .filter(|(_, p)| p.slot)
        .filter_map(|(i, p)| {
            let n = p.tokens.len();
            (n > 0 && n <= limit && tokens[..n] == p.tokens[..]).then_some((n, i))
        })
        .max_by_key(|&(n, _)| n)
}

/// At slot close no solo swap is in progress, so all occupied indices are visible in the LRU.
fn vacant_park_id(parked: &[ParkedSeq]) -> usize {
    (0..parked.len())
        .find(|&id| parked.iter().all(|p| p.id != id))
        .unwrap_or(parked.len())
}

/// Least recently used parked entry, shared by solo and slot snapshots under `OCAK_PARK_SEQS`.
fn parked_lru_index(parked: &[ParkedSeq]) -> Option<usize> {
    parked.iter().enumerate().min_by_key(|(_, p)| p.used).map(|(i, _)| i)
}

/// Tokens of `prompt` a sequence can resume from: its whole live sequence when the prompt extends it, else its turn-start
/// snapshot when the prompt extends that (both at most `limit`, so one token is left to evaluate).
fn resume_len(live: &[u32], snap: Option<&(Vec<u32>, Vec<u8>)>, prompt: &[u32], limit: usize) -> usize {
    let extends = |t: &[u32]| !t.is_empty() && t.len() <= limit && prompt[..t.len()] == *t;
    if extends(live) {
        live.len()
    } else {
        snap.map_or(0, |(t, _)| if extends(t) { t.len() } else { 0 })
    }
}

/// Shortest prefix (tokens before the final turn) worth a turn-start snapshot (`linear_snap_point`).
fn linear_snap_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_LINEAR_SNAP_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256)
            .max(16)
    })
}

/// Linear-state executors that keep the state taken at the start of the prompt's final turn (`linear_snap_point`,
/// `turn_marker`): the next chat turn re-renders the generation header, not the text before.
fn turn_snap_arch(arch: &str) -> bool {
    arch == "qwen4exp" || arch.starts_with("nemotron_h") || matches!(arch, "dory2" | "zaya1") || crate::delta_mla_exec::is_delta_mla(arch)
}

/// The token that ends the part of a prompt its next turn repeats.
fn turn_marker(arch: &str) -> &'static str {
    if arch == "gigachat4" {
        "<|message_sep|>"
    } else {
        "<|im_start|>"
    }
}

/// Models whose slots keep their sequence for the next turn as the single-request path does (parked in host memory with
/// its turn-start or end-of-prompt snapshot). Qwen4 does so only for a request that came from there: see `slot_prefix_enabled`.
fn slot_turn_snap(arch: &str) -> bool {
    arch.starts_with("nemotron_h") || matches!(arch, "nemochonk" | "dory2" | "zaya1") || crate::delta_mla_exec::is_delta_mla(arch)
}

/// Linear-state executors that keep the state at the end of the prompt: Inkling, and NemoChonk, whose `[INST] .. [/INST]`
/// prompt is a prefix of the next turn's.
fn end_snap_arch(arch: &str) -> bool {
    arch == "inkling2_loop" || arch == "nemochonk"
}

fn rec_budget_bytes() -> usize {
    let mb = std::env::var("OCAK_REC_SNAP_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1536);
    mb * 1024 * 1024
}

/// Prompts shorter than this are not snapshotted: splitting the prefill to capture a state costs an
/// extra pass over the weights (~0.2-0.4 s on a 27B), more than re-prefilling a short prompt saves.
fn rec_min_tokens() -> usize {
    std::env::var("OCAK_REC_SNAP_MIN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024)
}

fn rec_every_tokens() -> usize {
    let n = std::env::var("OCAK_REC_SNAP_EVERY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2048);
    (n.max(PAGE_TOKENS) / PAGE_TOKENS) * PAGE_TOKENS
}

/// Hash of every page-aligned token prefix: `out[j]` covers `tokens[..16 * (j + 1)]`.
fn prefix_page_keys(tokens: &[u32]) -> Vec<SnapKey> {
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut b: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(tokens.len() / PAGE_TOKENS);
    for (i, &t) in tokens.iter().enumerate() {
        a = (a ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3);
        b = (b.rotate_left(5) ^ (t as u64).wrapping_add(0x1234_5678)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        if (i + 1) % PAGE_TOKENS == 0 {
            out.push((a, b ^ (i as u64 + 1)));
        }
    }
    out
}

struct RecSnap {
    state: std::sync::Arc<Vec<u8>>,
    last_use: u64,
}

pub(crate) struct RecSnapCache {
    map: std::collections::HashMap<SnapKey, RecSnap>,
    bytes: usize,
    budget: usize,
    clock: u64,
}

impl RecSnapCache {
    fn new(budget: usize) -> Self {
        Self {
            map: Default::default(),
            bytes: 0,
            budget,
            clock: 0,
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.bytes = 0;
    }

    fn contains(&self, key: &SnapKey) -> bool {
        self.map.contains_key(key)
    }

    /// Longest snapshot among the first `max_pages` page prefixes: `(tokens, state)`.
    fn lookup(&mut self, keys: &[SnapKey], max_pages: usize) -> Option<(usize, std::sync::Arc<Vec<u8>>)> {
        for j in (0..max_pages.min(keys.len())).rev() {
            if let Some(snap) = self.map.get_mut(&keys[j]) {
                self.clock += 1;
                snap.last_use = self.clock;
                return Some(((j + 1) * PAGE_TOKENS, std::sync::Arc::clone(&snap.state)));
            }
        }
        None
    }

    fn insert(&mut self, key: SnapKey, state: Vec<u8>) {
        if state.len() > self.budget {
            return;
        }
        self.clock += 1;
        if let Some(old) = self.map.remove(&key) {
            self.bytes -= old.state.len();
        }
        while self.bytes + state.len() > self.budget {
            let Some(victim) = self.map.iter().min_by_key(|(_, v)| v.last_use).map(|(k, _)| *k) else {
                break;
            };
            let v = self.map.remove(&victim).unwrap();
            self.bytes -= v.state.len();
        }
        self.bytes += state.len();
        self.map.insert(
            key,
            RecSnap {
                state: std::sync::Arc::new(state),
                last_use: self.clock,
            },
        );
    }
}

/// The token that stands for one image in a prompt (expanded to one token per image embedding): Gemma 4
/// `<|image|>` (between `<|image>` and `<image|>`), Gemma 3 `<image_soft_token>` (between `<start_of_image>` and
/// `<end_of_image>`), Qwen-VL `<|image_pad|>` (between `<|vision_start|>` and `<|vision_end|>`).
/// The audio placeholder token (expanded to one token per 40 ms of audio): Gemma 4 `<|audio|>` (between `<|audio>`
/// and `<audio|>`). None for models without audio input.
pub fn audio_pad_token(arch: &str) -> Option<&'static str> {
    crate::arch::arch_spec(arch).and_then(|s| s.audio_pad_token)
}

pub fn image_pad_token(arch: &str) -> &'static str {
    crate::arch::arch_spec(arch).map_or("<|image_pad|>", |s| s.image_pad_token)
}

impl NativeEngine {
    /// Finds the reusable cached prefix for `tokens`: returns `(cached_tokens, pages)` with the
    /// executor's recurrent state already positioned after `cached_tokens` tokens.
    /// Replaces every `<|image_pad|>` marker by one token per image patch and returns where each image sits.
    fn expand_image_tokens(
        &self,
        tokens: &mut Vec<u32>,
        images: &[std::sync::Arc<crate::vision::VisionEmbeds>],
    ) -> Result<Vec<ImageSpan>, EngineError> {
        // Hybrid models cannot take images, except Qwen4 (its executors carry multimodal RoPE positions).
        let linear = self.cfg.image_linear_positions();
        if (self.cfg.rope_sections.is_none() && !linear) || (self.cfg.is_hybrid && self.cfg.arch != "qwen4exp") {
            return Err(EngineError::Unsupported("this model does not take image input".into()));
        }
        let pad_name = image_pad_token(&self.cfg.arch);
        let pad = self
            .tokenizer
            .token_id(pad_name)
            .ok_or_else(|| EngineError::Unsupported(format!("model has no {pad_name} token")))?;
        // Audio clips stand for the audio placeholder (Gemma 4), in prompt order with the images.
        let audio_pad = audio_pad_token(&self.cfg.arch).and_then(|n| self.tokenizer.token_id(n));
        if images.iter().any(|i| i.audio) && audio_pad.is_none() {
            return Err(EngineError::Unsupported("this model does not take audio input".into()));
        }
        let is_marker = |t: u32| t == pad || Some(t) == audio_pad;
        let n_markers = tokens.iter().filter(|&&t| is_marker(t)).count();
        if n_markers != images.len() {
            return Err(EngineError::Context(format!(
                "{n_markers} media markers in the prompt for {} images / audio clips",
                images.len()
            )));
        }
        if let Some(bad) = images.iter().find(|i| i.deepstack.len() != self.cfg.n_deepstack) {
            return Err(EngineError::Unsupported(format!(
                "vision encoder gives {} DeepStack taps, decoder expects {}",
                bad.deepstack.len(),
                self.cfg.n_deepstack
            )));
        }
        let mut out = Vec::with_capacity(tokens.len() + images.iter().map(|i| i.main.len()).sum::<usize>());
        let mut spans = Vec::new();
        let mut k = 0;
        for &t in tokens.iter() {
            if is_marker(t) {
                if images[k].audio != (t != pad) {
                    return Err(EngineError::Context("images and audio clips are not in prompt order".into()));
                }
                spans.push(ImageSpan {
                    start: out.len(),
                    image: k,
                });
                out.extend(std::iter::repeat_n(t, images[k].main.len()));
                k += 1;
            } else {
                out.push(t);
            }
        }
        if out.len() >= self.max_ctx {
            return Err(EngineError::Context(format!(
                "prompt with images is {} tokens, the context window is {}",
                out.len(),
                self.max_ctx
            )));
        }
        *tokens = out;
        Ok(spans)
    }

    /// Cache keys of an expanded image prompt (see `generate_impl`).
    fn image_cache_keys(&self, tokens: &[u32], spans: &[ImageSpan], images: &[std::sync::Arc<crate::vision::VisionEmbeds>]) -> Vec<u32> {
        let mut keys = tokens.to_vec();
        let base = self.cfg.n_vocab as u32 + 1;
        for sp in spans {
            let img = &images[sp.image];
            for i in 0..img.main.len() {
                // splitmix64 of (image hash, patch index) folded into 31 bits above the vocabulary
                let mut z = img.key ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                keys[sp.start + i] = base + (z as u32 & 0x3fff_ffff);
            }
        }
        keys
    }

    /// Prefill from position `from` (earlier positions come from the prefix cache) for a prompt with images:
    /// text runs go through `forward_batch`, image patches one by one with their (t, h, w) RoPE ids and DeepStack
    /// features. After an image the RoPE position falls behind the KV slot by `patches - max(rows, cols)`; the
    /// total offset stays in the executor for the decode steps.
    fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        spans: &[ImageSpan],
        images: &[std::sync::Arc<crate::vision::VisionEmbeds>],
        pages: &[u32],
        from: usize,
        want_hidden: bool,
    ) -> Result<Option<(usize, Vec<Vec<f32>>)>, EngineError> {
        let n = tokens.len();
        let mut tail: Option<(usize, Vec<Vec<f32>>)> = None;
        let len_of = |sp: &ImageSpan| images[sp.image].main.len();
        // Gemma: every image token takes its own plain RoPE position, so there is no offset.
        let linear = self.cfg.image_linear_positions();
        // RoPE offset in effect at a position: images that end at or before it.
        let delta_at = |p: usize| -> i64 {
            if linear {
                return 0;
            }
            spans
                .iter()
                .filter(|sp| sp.start + len_of(sp) <= p)
                .map(|sp| images[sp.image].grid.0.max(images[sp.image].grid.1) as i64 - len_of(sp) as i64)
                .sum()
        };
        let mut pos = from;
        while pos < n {
            if let Some(sp) = spans.iter().find(|sp| sp.start <= pos && pos < sp.start + len_of(sp)) {
                let img = &images[sp.image];
                let start = sp.start as i64 + delta_at(sp.start);
                let cols = img.grid.1;
                let range = (pos - sp.start)..img.main.len();
                // Muse Glimmer RMS-normalises every input row, image embeddings included (the executors apply the
                // norm only after a token lookup).
                let normed: Vec<Vec<f32>> = if self.cfg.embd_norm {
                    let eps = self.cfg.eps;
                    range
                        .clone()
                        .map(|i| {
                            let r = &img.main[i];
                            let ms = r.iter().map(|v| v * v).sum::<f32>() / r.len().max(1) as f32;
                            let inv = 1.0 / (ms + eps).sqrt();
                            r.iter().map(|v| v * inv).collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let embds: Vec<&[f32]> = if self.cfg.embd_norm {
                    normed.iter().map(|v| v.as_slice()).collect()
                } else {
                    range.clone().map(|i| img.main[i].as_slice()).collect()
                };
                let ds: Vec<Vec<&[f32]>> = range
                    .clone()
                    .map(|i| img.deepstack.iter().map(|t| t[i].as_slice()).collect())
                    .collect();
                let rope: Vec<[i32; 3]> = range
                    .map(|i| {
                        if linear {
                            let p = (sp.start + i) as i32;
                            [p, p, p]
                        } else {
                            [start as i32, (start + (i / cols) as i64) as i32, (start + (i % cols) as i64) as i32]
                        }
                    })
                    .collect();
                let last = sp.start + img.main.len() == n;
                self.exec.set_media_audio(img.audio);
                let r = self.exec.forward_image_batch(
                    &embds,
                    &ds,
                    pos,
                    &rope,
                    pages,
                    Out {
                        logits: last,
                        hidden: last && want_hidden,
                    },
                );
                self.exec.set_media_audio(false);
                r?;
                pos = sp.start + img.main.len();
            } else {
                let end = spans.iter().map(|sp| sp.start).find(|&s| s > pos).unwrap_or(n);
                self.exec.set_rope_delta(delta_at(pos))?;
                if want_hidden && end == n && end - pos >= 2 {
                    // The last text run: its hidden states warm the MTP drafter (and the last one is the drafter's input).
                    let rows = self.exec.forward_batch_collect_hiddens_tail(&tokens[pos..end], pos, pages, 256)?;
                    tail = Some((pos, rows));
                } else {
                    self.exec.forward_batch(
                        &tokens[pos..end],
                        pos,
                        pages,
                        Out {
                            logits: end == n,
                            hidden: want_hidden && end == n,
                        },
                    )?;
                }
                pos = end;
            }
        }
        self.exec.set_rope_delta(delta_at(n))?;
        Ok(tail)
    }

    /// Picks the SWA ring lease for a sequence over `tokens` that matched `cache_n` tokens (`pages`) in the radix
    /// tree, returning (lease, resume position). A retained lease whose ring still holds the window before the
    /// match is adopted (resuming at its end); otherwise the match is dropped and the sequence prefills from
    /// scratch with a fresh lease (see `swa_pool`). `Err(SlotsBusy)` when every lease is in use; `pages` is then
    /// already released. A no-op without an SWA pool.
    fn swa_begin(
        &mut self,
        tokens: &[u32],
        has_images: bool,
        cache_n: usize,
        pages: &mut Vec<u32>,
    ) -> Result<(Option<usize>, usize), EngineError> {
        self.swa_begin_keeping(tokens, has_images, cache_n, pages).map(|(l, k, _)| (l, k))
    }

    /// `swa_begin`, also returning the tokens of an adopted ring (see `SwaLeases::adopt_keeping`).
    fn swa_begin_keeping(
        &mut self,
        tokens: &[u32],
        has_images: bool,
        cache_n: usize,
        pages: &mut Vec<u32>,
    ) -> Result<(Option<usize>, usize, Option<Vec<u32>>), EngineError> {
        let Some((plan, leases)) = &mut self.swa else {
            return Ok((None, cache_n, None));
        };
        if cache_n > 0 && !has_images {
            if let Some((lease, k, held)) = leases.adopt_keeping(plan, tokens, cache_n / PAGE_TOKENS) {
                let keep = k / PAGE_TOKENS;
                if keep < pages.len() {
                    self.pager.release(&pages[keep..]);
                    pages.truncate(keep);
                }
                return Ok((Some(lease), k, Some(held)));
            }
        }
        if cache_n > 0 {
            self.pager.release(pages);
            pages.clear();
        }
        match leases.acquire() {
            Some(l) => Ok((Some(l), 0, None)),
            None => Err(EngineError::SlotsBusy),
        }
    }

    /// After a generation stops right after a verify, rolls the recurrent state back to the last kept row `k` (the
    /// tokens after it were verified but are not part of the sequence). Returns false when the rollback failed; the
    /// reply is already out, so the caller only stops offering the end state for reuse.
    fn rollback_verify(&mut self, k: usize) -> bool {
        match self.exec.restore_recurrent_to(k) {
            Ok(()) => {
                self.verify_stop_rollbacks += 1;
                true
            }
            Err(e) => {
                eprintln!("ocak: rollback after a verified stop failed: {e}");
                false
            }
        }
    }

    /// Ends a sequence's SWA lease: kept for adoption when `retain` holds the tokens its ring covers, else freed.
    fn swa_end(&mut self, lease: Option<usize>, retain: Option<Vec<u32>>) {
        if let (Some(l), Some((_, leases))) = (lease, &mut self.swa) {
            match retain {
                Some(t) => leases.retain(l, t),
                None => leases.release(l),
            }
        }
    }

    /// Hybrid executors without paged recurrent snapshots that keep their live state (and one snapshot) for the next
    /// request to resume from. Nemotron-H and NemoChonk only on executors that export their state (the Vulkan ones).
    fn linear_reuse(&self) -> bool {
        match self.cfg.arch.as_str() {
            "xing4_0" | "deepseek2" | "inkling2_loop" | "qwen4exp" => true,
            a => (turn_snap_arch(a) || end_snap_arch(a)) && self.linear_export,
        }
    }

    /// Position at which a Qwen4 / Nemotron-H request snapshots its linear state: the start of the last
    /// `<|im_start|>` turn (the generation prompt), if it lies inside the part still to be evaluated.
    fn linear_snap_point(&self, tokens: &[u32], cache_n: usize, has_images: bool) -> Option<usize> {
        if has_images
            || self.rec_ok
            || !self.linear_export
            || !turn_snap_arch(&self.cfg.arch)
            || std::env::var("OCAK_NO_LINEAR_SNAP").is_ok()
        {
            return None;
        }
        let marker = self.tokenizer.token_id(turn_marker(&self.cfg.arch))?;
        let k = tokens.iter().rposition(|&t| t == marker)?;
        // Taking the state there splits the prefill, an extra pass over the weights (~0.15-0.2 s on a 12 GB card
        // with host-resident experts), which only a later turn with a longer shared prefix pays back.
        (k >= linear_snap_min() && k > cache_n && k + 1 < tokens.len()).then_some(k)
    }

    /// Parks the live sequence (if it is worth keeping) and brings back a parked one that `tokens` extend further than
    /// the live one, so `match_prefix_for_prompt` then resumes from it as from the live state.
    fn swap_in_parked(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        if park_max() == 0 || !self.exec.supports_hybrid_slots() {
            return Ok(());
        }
        let limit = tokens.len().saturating_sub(1);
        let live_n = resume_len(&self.linear_cached, self.linear_snap.as_ref(), tokens, limit);
        let best = self
            .parked
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.slot)
            .map(|(i, p)| (resume_len(&p.tokens, p.snap.as_ref(), tokens, limit), i))
            .max()
            .filter(|&(n, _)| n > live_n);
        if best.is_none() && live_n > 0 {
            return Ok(());
        }
        // The prompt does not continue the live sequence: it is about to be overwritten. The parked one to resume
        // leaves the list first, so parking the live one cannot evict it.
        let resume = best.map(|(_, i)| self.parked.remove(i));
        self.park_live()?;
        if let Some(p) = resume {
            if self.exec.unpark_sequence(p.id)? {
                eprintln!("ocak: resumed a parked {}-token sequence from host memory", p.len);
                self.linear_cached = p.tokens;
                self.linear_snap = p.snap;
            } else {
                self.linear_cached.clear();
                self.linear_snap = None;
            }
        }
        Ok(())
    }

    /// Copies the live sequence into host memory (dropping the least recently used parked one past `OCAK_PARK_SEQS`).
    fn park_live(&mut self) -> Result<(), EngineError> {
        let len = self.linear_cached.len().max(self.linear_snap.as_ref().map_or(0, |(t, _)| t.len()));
        if park_max() == 0 || !self.exec.supports_hybrid_slots() || len < park_min(&self.cfg.arch) {
            return Ok(());
        }
        let tokens = std::mem::take(&mut self.linear_cached);
        let snap = self.linear_snap.take();
        self.park_clock += 1;
        if let Some(p) = self
            .parked
            .iter_mut()
            .find(|p| !p.slot && p.tokens == tokens && p.snap.as_ref().map(|s| &s.0) == snap.as_ref().map(|s| &s.0))
        {
            p.used = self.park_clock;
            return Ok(());
        }
        self.evict_parked();
        let id = self.park_next;
        self.park_next += 1;
        if self.exec.park_sequence(id, len)? {
            self.parked.push(ParkedSeq {
                id,
                len,
                tokens,
                snap,
                used: self.park_clock,
                slot: false,
            });
            eprintln!(
                "ocak: parked a {len}-token sequence in host memory ({} parked, {} MiB)",
                self.parked.len(),
                self.exec.parked_bytes() >> 20
            );
        }
        Ok(())
    }

    /// Gives parked conversations up, least recently used first, while the computer is short of RAM.
    fn trim_parked(&mut self) {
        #[cfg(feature = "vulkan")]
        while !crate::gpu_mem::host_has_room(0) {
            let Some(i) = parked_lru_index(&self.parked) else { break };
            let old = self.parked.remove(i);
            self.exec.drop_parked(old.id);
            eprintln!("ocak: dropped a parked {}-token sequence: little free RAM", old.len);
        }
    }

    /// Drops the least recently used parked snapshot. Solo and slot snapshots share one budget.
    fn evict_parked(&mut self) {
        while self.parked.len() >= park_max() {
            let Some(i) = parked_lru_index(&self.parked) else { break };
            let old = self.parked.remove(i);
            self.exec.drop_parked(old.id);
        }
    }

    fn slot_parking_enabled(&self) -> bool {
        slot_prefix_enabled() && self.cfg.arch == "qwen4exp" && self.exec.supports_hybrid_slots() && park_max() > 0
    }

    /// Brings the longest parked slot sequence whose token history `tokens` extends back into the
    /// working state. `finish_slot_open` then swaps that state into the newly acquired slot.
    fn swap_in_slot_parked(&mut self, tokens: &[u32]) -> Result<Option<usize>, EngineError> {
        if !self.slot_parking_enabled() {
            return Ok(None);
        }
        let Some((n, i)) = slot_park_match(&self.parked, tokens) else {
            return Ok(None);
        };
        // Protect the hit from eviction while preserving a live solo conversation before overwriting it.
        let p = self.parked.remove(i);
        if let Err(e) = self.park_live() {
            self.parked.push(p);
            return Err(e);
        }
        if self.exec.unpark_sequence(p.id)? {
            eprintln!("ocak: reused a parked {n}-token slot sequence");
            Ok(Some(n))
        } else {
            Ok(None)
        }
    }

    /// Slot-path prefix lookup: exact token history first, then the ordinary solo/radix path.
    fn match_prefix_for_slot(&mut self, tokens: &[u32]) -> Result<(usize, Vec<u32>), EngineError> {
        if let Some(n) = self.swap_in_slot_parked(tokens)? {
            return Ok((n, Vec::new()));
        }
        self.match_prefix_for_prompt(tokens)
    }

    /// Saves a finished slot's evaluated sequence into the shared host/GTT parked LRU: for the slot path, or with `solo`
    /// (see `ActiveSlot::park_snap`) for the single-request one.
    fn park_slot_state(
        &mut self,
        id: usize,
        tokens: &[u32],
        eval_len: usize,
        solo: Option<Option<(Vec<u32>, Vec<u8>)>>,
    ) -> Result<(), EngineError> {
        let slot = solo.is_none();
        let snap = solo.flatten();
        let Some(tokens) = evaluated_history(tokens, eval_len, park_min(&self.cfg.arch)) else {
            return Ok(());
        };
        let len = tokens.len();
        self.park_clock = self.park_clock.wrapping_add(1);
        if let Some(p) = self.parked.iter_mut().find(|p| p.slot == slot && p.tokens == tokens) {
            p.used = self.park_clock;
            p.snap = snap.or(p.snap.take());
            return Ok(());
        }
        // Recycle vacant executor indices rather than growing its sparse vector on every slot close.
        let park_id = vacant_park_id(&self.parked);
        self.park_next = self.park_next.max(park_id + 1);
        if copy_slot_to_host(self.exec.as_mut(), id, park_id, len)? {
            self.evict_parked();
            self.parked.push(ParkedSeq {
                id: park_id,
                len,
                tokens: tokens.to_vec(),
                snap,
                used: self.park_clock,
                slot,
            });
            eprintln!("ocak: parked a {len}-token slot sequence for prefix reuse");
        }
        Ok(())
    }

    fn match_prefix_for_prompt(&mut self, tokens: &[u32]) -> Result<(usize, Vec<u32>), EngineError> {
        let hybrid = self.cfg.is_hybrid;
        if hybrid && !self.rec_ok {
            self.swap_in_parked(tokens)?;
            self.trim_parked();
            let cached = std::mem::take(&mut self.linear_cached);
            let snap = self.linear_snap.take();
            let limit = tokens.len().saturating_sub(1);
            let lcp = cached.iter().zip(tokens).take(limit).take_while(|(a, b)| a == b).count();
            if (end_snap_arch(&self.cfg.arch) || turn_snap_arch(&self.cfg.arch)) && !(lcp > 0 && lcp == cached.len()) {
                // The next chat turn re-renders the previous reply, so it rarely extends the whole previous
                // sequence; it does extend the previous prompt, whose end-of-prefill state was kept.
                if let Some((st, blob)) = &snap {
                    let n = st.iter().zip(tokens).take(limit).take_while(|(a, b)| a == b).count();
                    if n > 0 && n == st.len() && self.exec.import_linear_state(blob)? {
                        if turn_snap_arch(&self.cfg.arch) {
                            self.linear_snap = snap;
                        }
                        return Ok((n, Vec::new()));
                    }
                }
            }
            // A turn-start snapshot stays valid while this request's tokens start with its own: the position-indexed
            // KV below it is rewritten with the same tokens (offered again at the end of `generate`). Anything else
            // overwrites that KV, also when the request fails halfway.
            if turn_snap_arch(&self.cfg.arch) {
                self.linear_snap = snap.filter(|(st, _)| tokens.len() >= st.len() && tokens[..st.len()] == st[..]);
            }
            // Xing's cache is pure per-position KV, so any common prefix resumes. Inkling also carries conv
            // histories and a sliding-window ring that only match the end of the previous sequence.
            let usable = match self.cfg.arch.as_str() {
                "xing4_0" | "deepseek2" => lcp,
                a if lcp == cached.len() && (end_snap_arch(a) || turn_snap_arch(a)) && self.linear_reuse() => lcp,
                _ => 0,
            };
            if usable > 0 {
                return Ok((usable, Vec::new()));
            }
            self.exec.reset_recurrent()?;
            return Ok((0, Vec::new()));
        }
        let match_slice = if tokens.len() > 1 { &tokens[..tokens.len() - 1] } else { &[] };
        let pm = self.pager.match_prefix(match_slice);
        if !hybrid {
            return Ok((pm.matched_tokens, pm.pages));
        }
        let mut pages = pm.pages;
        if !pages.is_empty() {
            let keys = prefix_page_keys(&tokens[..pm.matched_tokens]);
            if let Some((len, state)) = self.rec.lookup(&keys, pm.matched_tokens / PAGE_TOKENS) {
                if self.exec.import_recurrent(&state)? {
                    let keep = len / PAGE_TOKENS;
                    self.pager.release(&pages[keep..]);
                    pages.truncate(keep);
                    return Ok((len, pages));
                }
            }
        }
        self.pager.release(&pages);
        self.exec.reset_recurrent()?;
        Ok((0, Vec::new()))
    }

    /// Page-aligned positions in `(cache_n, prompt_len - 1]` where the recurrent state should be
    /// captured during prefill: periodic ones plus one a little before the end of the prompt, which
    /// is where the next turn of a chat diverges (the generation header differs).
    fn plan_snap_points(&self, tokens: &[u32], cache_n: usize) -> Vec<usize> {
        if !self.rec_ok || tokens.len() < self.rec_min {
            return Vec::new();
        }
        let prompt_len = tokens.len();
        let last = prompt_len.saturating_sub(1) / PAGE_TOKENS * PAGE_TOKENS;
        let mut pts: Vec<usize> = (1..)
            .map(|i| i * self.rec_every)
            .take_while(|&p| p <= last)
            .filter(|&p| p > cache_n)
            .collect();
        if last > PAGE_TOKENS && last - PAGE_TOKENS > cache_n {
            pts.push(last - PAGE_TOKENS);
        }
        pts.sort_unstable();
        pts.dedup();
        let keys = prefix_page_keys(&tokens[..last]);
        pts.retain(|&p| !self.rec.contains(&keys[p / PAGE_TOKENS - 1]));
        pts
    }

    /// Captures the executor's recurrent state, which must be positioned after `tokens[..len]`.
    fn store_snapshot(&mut self, tokens: &[u32], len: usize) {
        if len == 0 || !len.is_multiple_of(PAGE_TOKENS) {
            return; // snapshots are keyed by the page that ends at `len`
        }
        let keys = prefix_page_keys(&tokens[..len]);
        match self.exec.export_recurrent() {
            Ok(Some(state)) => self.rec.insert(keys[len / PAGE_TOKENS - 1], state),
            Ok(None) => self.rec_ok = false,
            Err(e) => eprintln!("ocak: recurrent snapshot failed: {e}"),
        }
    }
}

fn load_foreign_mtp(path: &str, cfg: &ModelConfig, max_ctx: usize) -> Result<crate::mtp::MtpDrafter, EngineError> {
    let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
    let other = ModelConfig::from_gguf(&g)?;
    if other.arch != cfg.arch || other.n_embd != cfg.n_embd || other.n_layer != cfg.n_layer || other.n_vocab != cfg.n_vocab {
        return Err(EngineError::Unsupported(format!(
            "model mismatch (arch {} / {}, n_embd {} / {}, n_layer {} / {}, n_vocab {} / {})",
            other.arch, cfg.arch, other.n_embd, cfg.n_embd, other.n_layer, cfg.n_layer, other.n_vocab, cfg.n_vocab
        )));
    }
    crate::mtp::MtpDrafter::try_load(g, cfg.clone(), max_ctx)?
        .ok_or_else(|| EngineError::Unsupported("no NextN MTP layer in that file".into()))
}

/// Most positions a speculative verify writes past the tokens it keeps (1 + up to 3 drafts).
const MAX_VERIFY_SPAN: usize = 4;

/// Headroom left free after attaching the HIP MTP head (driver and runtime allocations).
#[cfg(feature = "hip")]
const HIP_MTP_MARGIN: u64 = 128 * 1024 * 1024;

#[cfg(feature = "hip")]
fn vram_free_bytes() -> Option<u64> {
    let tel = ocak_sysfs::amdgpu::discover_amd_gpu()?.telemetry();
    (tel.vram_total_bytes > 0).then(|| tel.effective_free_bytes())
}

/// The backend a load really uses: HIP falls back to Vulkan for architectures without a HIP path, and for models
/// whose weights exceed free VRAM unless the HIP executor spills experts itself.
pub(crate) fn effective_backend(g: &GgufFile, cfg: &ModelConfig, backend: BackendKind, log: bool) -> BackendKind {
    if backend != BackendKind::Hip {
        return backend;
    }
    let spec = cfg.spec();
    if !spec.hip_supported {
        note!(log, "ocak: {} runs on Vulkan (no HIP path yet)", cfg.arch);
        return BackendKind::Vulkan;
    }
    let spills = spec.hip_spills_experts || cfg.moe.is_some_and(|m| m.gemma4);
    if !spills && vram_total_free().is_some_and(|free| g.file_len() + (1536 << 20) > free) {
        note!(log, "ocak: {} runs on Vulkan (weights exceed free VRAM)", cfg.arch);
        return BackendKind::Vulkan;
    }
    backend
}

/// Free GPU memory the loader budgets against for `backend` (see `placement_free_vram`).
pub(crate) fn load_free_vram(backend: BackendKind) -> Option<u64> {
    placement_free_vram(backend)
}

/// Memory plan of a model load: how many MoE layers keep their experts in host memory, the KV cache size and the
/// context that fits. `Engine::load` and `fit::assess` both use it, so a fit estimate matches a real load.
#[derive(Clone, Debug)]
pub(crate) struct MemPlan {
    pub n_cpu_moe: usize,
    /// Weight bytes budgeted as device-resident (file size less host-side experts; for qwen4exp its minimum resident set).
    pub weight_bytes: u64,
    pub hip_kv_mode: u32,
    pub swa_plan: Option<crate::swa_pool::SwaPlan>,
    pub n_pages: usize,
    pub max_ctx: usize,
    pub page_bytes: u64,
    /// One-off KV bytes outside the pages (sliding-window rings).
    pub fixed_kv_bytes: u64,
    pub kv_format: &'static str,
    pub kv_bytes: u64,
}

/// The plan for `req_ctx` tokens. The experts kept in host memory are first chosen by a fixed reserve
/// (`choose_n_cpu_moe`); when the requested context does not fit next to them, more layers' experts move out, up to
/// three quarters of the MoE layers (a card with nearly all of them outside ran into the GPU watchdog).
pub(crate) fn plan_memory(
    g: &GgufFile,
    cfg: &ModelConfig,
    backend: BackendKind,
    req_ctx: usize,
    kv_pages: usize,
    free_vram: Option<u64>,
    log: bool,
) -> Result<MemPlan, EngineError> {
    let n0 = choose_n_cpu_moe(g, &cfg.arch, backend, free_vram, log);
    let plan = |n: usize, log: bool| plan_memory_with(g, cfg, backend, req_ctx, kv_pages, free_vram, n, log);
    let base = plan(n0, false)?;
    let want = req_ctx.min(cfg.n_ctx_train.max(2048));
    let pinned = std::env::var_os("OCAK_N_CPU_MOE").is_some();
    let most = moe_layer_count(g, &cfg.arch) * 3 / 4;
    let (mut best, mut ctx) = (n0, base.max_ctx);
    if !pinned && base.max_ctx < want && matches!(backend, BackendKind::Vulkan | BackendKind::Hip) && base.page_bytes > 0 {
        for n in n0 + 1..=most {
            let c = plan(n, false)?.max_ctx;
            if c > ctx {
                (best, ctx) = (n, c);
            }
            if ctx >= want {
                break;
            }
        }
    }
    if best != n0 {
        note!(
            log,
            "ocak: a {ctx}-token context needs the experts of {best} layers in host memory instead of {n0} ({} tokens fit with those): slower, a smaller --max-ctx keeps more in VRAM",
            base.max_ctx
        );
    }
    plan(best, log)
}

#[allow(clippy::too_many_arguments)]
fn plan_memory_with(
    g: &GgufFile,
    cfg: &ModelConfig,
    backend: BackendKind,
    req_ctx: usize,
    kv_pages: usize,
    free_vram: Option<u64>,
    n_cpu_moe: usize,
    log: bool,
) -> Result<MemPlan, EngineError> {
    let spec = cfg.spec();
    let mut max_ctx = req_ctx.min(cfg.n_ctx_train.max(2048));
    let mut weight_bytes = g.file_len().saturating_sub(offloaded_expert_bytes(g, &cfg.arch, n_cpu_moe));
    // Vulkan's generic VkExec uses the Q8 KV layout; HIP keeps packed FP16.
    let generic = !spec.custom_exec;
    // A dense model too big for VRAM keeps its last layers in host memory anyway, and `VkExec` reserves the
    // exact KV before placing layers: let the KV push a few more layers out instead of clamping the context
    // to 2048 (KV capped at a quarter of free VRAM).
    if matches!(backend, BackendKind::Vulkan) && generic && cfg.moe.is_none() {
        // Only for weights that spill anyway (with `VkExec`'s 1 GiB reserve): a model that fits keeps its clamp.
        if let Some(free) = free_vram.filter(|&f| weight_bytes + (1 << 30) > f) {
            weight_bytes = weight_bytes.min(free - free / 4);
        }
    }
    let q8_kv = matches!(backend, BackendKind::Vulkan) && generic;
    // HIP's batch quantized-KV writers pack blocks across the whole row, which matches the per-head readers only
    // when heads are whole 32-value blocks; use FP16 otherwise.
    let hip_kv_mode = if matches!(backend, BackendKind::Hip) && generic && cfg.head_dim.is_multiple_of(32) {
        hip_kv_mode_from_env()
    } else {
        0
    };
    let hip_q8 = hip_kv_mode != 0;
    let kv_q8 = q8_kv || hip_q8;
    // u32 words of one 32-value K block plus one V block: 18 for Q8, 14 for K8+V4, 10 for Q4.
    let kv_pair_words: u64 = if q8_kv {
        vk_kv_pair_words()
    } else {
        match hip_kv_mode {
            2 | 4 => 14,
            3 | 5 => 10,
            6 => 8,
            _ => 18,
        }
    };
    let kv_gtt = q8_kv && std::env::var("OCAK_KV_GTT").is_ok();
    // Sliding-window layers keep a small ring per sequence instead of a page per logical page.
    let mut swa_plan = if matches!(backend, BackendKind::Vulkan | BackendKind::Hip) && generic && !kv_gtt {
        crate::swa_pool::SwaPlan::for_model(cfg, max_ctx, matches!(backend, BackendKind::Vulkan))
    } else {
        None
    };
    let mut budget_offset = 0u64;
    let mut swa_pool_bytes = 0u64;
    let clamp = matches!(backend, BackendKind::Vulkan | BackendKind::Hip);
    let mut host_budget = false;
    // Bytes per page of the largest single Vulkan buffer, when that is only part of `page_bytes`.
    let mut vk_buffer_page_bytes: Option<u64> = None;
    let page_bytes = if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
        let x = crate::xing_exec::XingConfig::from_gguf(g)?;
        let hd = x.kv_rank + x.n_rot;
        // Both GPU pipelines keep the MLA latent cache in VRAM as FP16 (the Vulkan host f32 copy is
        // only built for the CPU fallback), so budget it against free VRAM.
        if matches!(backend, BackendKind::Hip | BackendKind::Vulkan) {
            PAGE_TOKENS as u64 * x.n_layer as u64 * hd as u64 * 2
        } else {
            host_budget = true;
            PAGE_TOKENS as u64 * x.n_layer as u64 * hd as u64 * 4
        }
    } else if cfg.arch == "qwen4exp" {
        // The CPU executor keeps its own contiguous KV and the pager pages are bookkeeping only; the Vulkan one
        // holds the KV and indexer caches in VRAM next to the dense weights, so budget them like other models
        // (the routed experts take whatever VRAM is left, see `Qwen4VkExec::new`).
        match (backend, crate::qwen4_exec::Qwen4Mem::from_gguf(g, crate::qwen4_vk_batch())) {
            (BackendKind::Vulkan, Some(plan)) => {
                weight_bytes = plan.min_resident() + crate::qwen4_exec::Qwen4Mem::vision_reserve(g);
                vk_buffer_page_bytes = Some(plan.kv_buffer_page_bytes);
                plan.page_bytes
            }
            _ => 0,
        }
    } else if cfg.arch.starts_with("nemotron_h") {
        // The executor keeps its own KV for the few attention layers.
        0
    } else if matches!(cfg.arch.as_str(), "dory2" | "zaya1") {
        // One KV per attention layer (and loop), in buffers of their own. The CPU executor grows its KV as needed.
        #[cfg(feature = "vulkan")]
        let page = if matches!(backend, BackendKind::Vulkan) {
            let (all, largest) = if cfg.arch == "zaya1" {
                crate::zaya_vk::kv_page_bytes(g)?
            } else {
                crate::dory2_vk::kv_page_bytes(g)?
            };
            vk_buffer_page_bytes = Some(largest);
            all
        } else {
            0
        };
        #[cfg(not(feature = "vulkan"))]
        let page = 0;
        page
    } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
        // The MLA latents. The executor places the experts in the VRAM that is left.
        #[cfg(feature = "vulkan")]
        let page = if matches!(backend, BackendKind::Vulkan) {
            let (all, largest) = crate::delta_mla_vk::kv_page_bytes(g)?;
            vk_buffer_page_bytes = Some(largest);
            let resident = |t: &&ocak_gguf::TensorInfo| !t.name.contains("_exps.") && t.name != "token_embd.weight";
            weight_bytes = g.tensors.iter().filter(resident).map(|t| t.n_bytes).sum::<u64>() + (1 << 30);
            all
        } else {
            0
        };
        #[cfg(not(feature = "vulkan"))]
        let page = 0;
        page
    } else if cfg.arch == "nemochonk" {
        // 8 MQA layers (1 KV head x 256) with tiny KV footprint; NemoChonkVkExec budgets VRAM + GTT MoE directly.
        0
    } else if cfg.arch == "inkling2_loop" {
        let (growth, swa) = inkling_kv_plan(g, max_ctx);
        budget_offset = swa;
        growth
    } else if let Some(plan) = &mut swa_plan {
        let (global, swa) = kv_page_bytes_split(cfg, kv_q8, kv_pair_words, &plan.layer_swa);
        // Room for the rings once the requested context has its pages, and (dense Vulkan models, see
        // `VkExec`'s placement) without pushing layers to host memory.
        if let (Some(free), Some(budget)) = (free_vram, vram_kv_budget(free_vram, weight_bytes)) {
            let pages = (max_ctx.div_ceil(PAGE_TOKENS) as u64 + 16) * global;
            let mut room = budget.saturating_sub(pages);
            if matches!(backend, BackendKind::Vulkan) && cfg.moe.is_none() {
                room = room.min(free.saturating_sub(g.file_len() + pages + (512 << 20)));
            }
            plan.fit_leases(swa * plan.ring_pages as u64, room);
        }
        swa_pool_bytes = swa * plan.pool_pages() as u64;
        budget_offset += swa_pool_bytes;
        note!(
            log,
            "ocak: SWA KV pool: {} leases x {} pages ({} MiB) for the sliding-window layers",
            plan.n_leases,
            plan.ring_pages,
            swa_pool_bytes >> 20
        );
        global
    } else {
        kv_page_bytes(cfg, kv_q8, kv_pair_words, true)
    };
    let mut n_pages = kv_pages.max(max_ctx.div_ceil(PAGE_TOKENS) + 16);
    if cfg.canvas.is_some() {
        // One request at a time, and the text of the last one.
        n_pages = n_pages.min(2 * max_ctx.div_ceil(PAGE_TOKENS) + 16);
    }
    // Shrink the context rather than overcommitting VRAM.
    if kv_gtt && page_bytes > 0 {
        if let Some(ram) = host_kv_budget() {
            let pages = (ram / page_bytes) as usize;
            let need = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            if pages < need {
                let new_ctx = ((pages.saturating_sub(16) * PAGE_TOKENS) / 256 * 256).max(2048).min(max_ctx);
                if new_ctx < max_ctx {
                    note!(log, "ocak: requested max_ctx {max_ctx} does not fit in host RAM; using {new_ctx}");
                    max_ctx = new_ctx;
                }
            }
            // Never below what the (possibly shrunk) context needs: with too little free RAM
            // `pages` could reach 0 and every request would fail with KvExhausted.
            let min_pages = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            if pages < min_pages {
                return Err(EngineError::Backend(format!(
                    "OCAK_KV_GTT: available host RAM fits {pages} KV pages, the minimum {max_ctx}-token context needs {min_pages}"
                )));
            }
            n_pages = n_pages.min(pages).max(min_pages);
        }
    } else if clamp && page_bytes > 0 {
        let budget = if host_budget {
            host_kv_budget()
        } else {
            vram_kv_budget(free_vram, weight_bytes)
        };
        if let Some(budget) = budget {
            let budget = budget.saturating_sub(budget_offset);
            let fit_pages = (budget / page_bytes) as usize;
            let min_pages = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            if fit_pages < min_pages {
                let fit_ctx = (fit_pages.saturating_sub(16) * PAGE_TOKENS) / 256 * 256;
                let new_ctx = fit_ctx.max(2048).min(max_ctx);
                if new_ctx < max_ctx {
                    note!(log, "ocak: requested max_ctx {max_ctx} does not fit in free VRAM; using {new_ctx}");
                    max_ctx = new_ctx;
                }
            }
            let min_pages = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            n_pages = n_pages.min(fit_pages).max(min_pages);
        }
    }
    // A single Vulkan storage buffer cannot be addressed past 4 GiB: a larger KV pool silently reads
    // garbage for the layers beyond that point (found as incoherent output on Qwen3-4B at 32k context).
    if matches!(backend, BackendKind::Vulkan) && !host_budget && page_bytes > 0 {
        let (pages, ctx) = cap_kv_pages_for_vulkan_fixed(n_pages, max_ctx, vk_buffer_page_bytes.unwrap_or(page_bytes), swa_pool_bytes);
        if ctx < max_ctx {
            note!(
                log,
                "ocak: a {max_ctx}-token context needs a KV buffer over Vulkan's 4 GiB limit; using {ctx}"
            );
        } else if pages < n_pages {
            note!(
                log,
                "ocak: KV pool limited to {pages} pages (Vulkan storage buffers are limited to 4 GiB)"
            );
        }
        n_pages = pages;
        max_ctx = ctx;
    }
    #[cfg(feature = "vulkan")]
    let vk_kv_hadamard = matches!(backend, BackendKind::Vulkan)
        && matches!(
            ocak_vk::kv_mode(),
            ocak_vk::KvMode::HQ4 | ocak_vk::KvMode::HK8V4 | ocak_vk::KvMode::HK4V2
        );
    #[cfg(not(feature = "vulkan"))]
    let vk_kv_hadamard = false;
    let kv_hadamard = vk_kv_hadamard || matches!(hip_kv_mode, 4..=6);
    let kv_format = if matches!(backend, BackendKind::CpuAvx2) && generic {
        "f32"
    } else if kv_gtt {
        match (kv_pair_words, kv_hadamard) {
            (8, true) => "hk4v2-gtt",
            (10, true) => "hq4-gtt",
            (10, false) => "q4-gtt",
            (14, true) => "hk8v4-gtt",
            (14, false) => "k8v4-gtt",
            _ => "q8-gtt",
        }
    } else if kv_q8 {
        match (kv_pair_words, kv_hadamard) {
            (8, true) => "hk4v2",
            (10, true) => "hq4",
            (10, false) => "q4",
            (14, true) => "hk8v4",
            (14, false) => "k8v4",
            _ => "q8",
        }
    } else if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
        if host_budget {
            "mla-f32-host"
        } else {
            "mla-f16"
        }
    } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
        "mla-f16"
    } else if cfg.arch == "nemochonk" {
        "nemochonk-kv"
    } else if cfg.arch == "dory2" {
        "dory2-kv"
    } else if cfg.arch == "zaya1" {
        "zaya1-kv"
    } else if cfg.arch.starts_with("nemotron_h") {
        "nemotron-h-kv"
    } else if cfg.arch == "inkling2_loop" {
        "inkling-f16"
    } else {
        "f16"
    };
    let kv_bytes = n_pages as u64 * page_bytes;
    Ok(MemPlan {
        n_cpu_moe,
        weight_bytes,
        hip_kv_mode,
        swa_plan,
        n_pages,
        max_ctx,
        page_bytes,
        fixed_kv_bytes: budget_offset,
        kv_format,
        kv_bytes,
    })
}

/// MoE layers whose experts live in host memory (GTT) instead of VRAM, so the rest of the model plus
/// the KV cache and prefill buffers fit. The fixed defaults (8 for Xing up to 11 GiB, otherwise 12) were
/// tuned on a 12 GB card; when less VRAM is free (a desktop using more of it) the count grows until the
/// device-resident weights fit the free VRAM minus a per-model reserve for KV and scratch, because
/// overcommitting makes amdgpu evict buffers to GTT and every kernel thrash. It never goes below the
/// tuned default. `OCAK_N_CPU_MOE=N` overrides.
fn choose_n_cpu_moe(g: &GgufFile, arch: &str, backend: BackendKind, free_vram: Option<u64>, log: bool) -> usize {
    if let Some(n) = std::env::var("OCAK_N_CPU_MOE").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n;
    }
    let Some(spec) = crate::arch::arch_spec(arch) else {
        return 0;
    };
    let fixed = if arch == "xing4_0" && g.file_len() <= 11 * (1u64 << 30) {
        8
    } else {
        spec.default_cpu_moe
    };
    if spec.moe_vram_reserve_mb == 0 {
        return fixed;
    }
    let reserve = spec.moe_vram_reserve_mb << 20;
    let n_layers = moe_layer_count(g, arch);
    // Only HIP and Vulkan place experts on the device.
    if n_layers == 0 || matches!(backend, BackendKind::CpuAvx2) {
        return fixed;
    }
    let Some(free) = free_vram else { return fixed };
    let budget = free.saturating_sub(reserve);
    let derived = (0..=n_layers)
        .find(|&n| g.file_len().saturating_sub(offloaded_expert_bytes(g, arch, n)) <= budget)
        .unwrap_or(n_layers);
    // The fixed default is tuned for a 12 GB card; with the free VRAM known, a bigger card keeps more layers resident.
    let n = derived.min(n_layers);
    if n != fixed && log {
        eprintln!(
            "ocak: {} MiB VRAM free: keeping the experts of {n} layers in host memory (default {fixed})",
            free >> 20
        );
    }
    n
}

/// Layers with routed experts that `offloaded_expert_bytes` can move (0 for models that place experts themselves).
fn moe_layer_count(g: &GgufFile, arch: &str) -> usize {
    if crate::arch::arch_spec(arch).is_none_or(|s| s.moe_vram_reserve_mb == 0) {
        return 0;
    }
    if arch == "inkling2_loop" {
        return g.arch_u64("block_count").unwrap_or(0) as usize;
    }
    (0..512)
        .filter(|i| {
            g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() || g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")).is_some()
        })
        .count()
}

/// Free VRAM at load, for expert placement and the KV budget: the amdgpu telemetry, else (other Vulkan GPUs, Windows) the selected device's
/// `VK_EXT_memory_budget` free bytes, else its device-local heap size less a 768 MiB desktop reserve.
/// The sysfs figure is read only for an AMD device: with an NVIDIA card selected next to an amdgpu iGPU, sysfs
/// describes the iGPU.
fn placement_free_vram(backend: BackendKind) -> Option<u64> {
    #[cfg(feature = "vulkan")]
    if matches!(backend, BackendKind::Vulkan) {
        let devs = ocak_vk::VkContext::list_devices().ok()?;
        let d = devs.get(ocak_vk::VkContext::selected_device_index(&devs).ok()?)?;
        if d.vendor_id == 0x1002 {
            if let Some(f) = vram_total_free() {
                return Some(f);
            }
        }
        let free = d.vram_free.unwrap_or_else(|| d.vram_bytes.saturating_sub(768 << 20));
        // An integrated GPU's heap is system RAM.
        return Some(if d.discrete { free } else { crate::gpu_mem::clamp_to_host(free) });
    }
    let _ = backend;
    vram_total_free()
}

/// Free GPU-usable memory (bytes) on the AMD GPU (VRAM on discrete cards, VRAM + GTT clamped by
/// available host RAM on APUs), if telemetry is available.
fn vram_total_free() -> Option<u64> {
    let tel = ocak_sysfs::amdgpu::discover_amd_gpu()?.telemetry();
    (tel.vram_total_bytes > 0).then(|| tel.effective_free_bytes())
}

/// KV layout of the HIP backend: 0 packed FP16 (the default), 1 Q8, 2 K8+V4, 3 Q4, 4 HK8V4, 5 HQ4.
/// `OCAK_KV_QUANT=q8|k8v4|hk8v4|q4|hq4` selects a quantized layout (the same switch as on Vulkan);
/// `OCAK_HIP_Q8_KV` alone means Q8.
fn hip_kv_mode_from_env() -> u32 {
    match std::env::var("OCAK_KV_QUANT").ok().map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("q8") => 1,
        Some("k8v4") => 2,
        Some("q4") => 3,
        Some("hk8v4") => 4,
        Some("hq4") => 5,
        Some("hk4v2") => 6,
        _ => u32::from(std::env::var("OCAK_HIP_Q8_KV").is_ok()),
    }
}

/// u32 words of one K block plus one V block (32 values each) in Vulkan's KV layout: 18 (`q8`), 14 (`k8v4`), 10 (`q4`).
fn vk_kv_pair_words() -> u64 {
    #[cfg(feature = "vulkan")]
    {
        (ocak_vk::kv_k_words() + ocak_vk::kv_v_words()) as u64
    }
    #[cfg(not(feature = "vulkan"))]
    {
        18
    }
}

/// Bytes of one 16-token KV page, split into (global layers, sliding-window layers) by the per-layer SWA mask. `q8` is
/// the packed layout used by Vulkan's VkExec (`pair_words` u32 words per 32 values of K plus V, see `vk_kv_pair_words`).
fn kv_page_bytes_split(cfg: &ModelConfig, q8: bool, pair_words: u64, layer_swa: &[bool]) -> (u64, u64) {
    let page = PAGE_TOKENS as u64;
    let (mut global, mut swa) = (0u64, 0u64);
    for (i, (nkv, hd)) in cfg.kv_layer_dims().into_iter().enumerate() {
        let b = if q8 {
            page * (nkv * hd.div_ceil(32)) as u64 * pair_words * 4
        } else {
            2 * page * (nkv * hd) as u64 * 2
        };
        if layer_swa.get(i).copied().unwrap_or(false) {
            swa += b;
        } else {
            global += b;
        }
    }
    (global, swa)
}

/// Bytes of one 16-token KV page across all layers. With `per_layer` (the Vulkan executor) each layer is sized by its
/// own geometry; otherwise every layer is sized for the model-wide one (HIP's layout).
fn kv_page_bytes(cfg: &ModelConfig, q8: bool, pair_words: u64, per_layer: bool) -> u64 {
    let page = PAGE_TOKENS as u64;
    let dims: Vec<(usize, usize)> = if per_layer {
        cfg.kv_layer_dims()
    } else {
        vec![(cfg.n_head_kv, cfg.head_dim); cfg.n_kv_layers]
    };
    dims.iter()
        .map(|&(nkv, hd)| {
            if q8 {
                // Same layout as ocak_vk::kv_page_words: 32-value blocks padded per head.
                page * (nkv * hd.div_ceil(32)) as u64 * pair_words * 4
            } else {
                2 * page * (nkv * hd) as u64 * 2
            }
        })
        .sum()
}

/// Expert tensors placed in GTT/host memory do not consume VRAM, so subtract them from the
/// GGUF file size before budgeting KV cache space.
fn offloaded_expert_bytes(g: &GgufFile, arch: &str, n_cpu: usize) -> u64 {
    let mut sum = 0u64;
    let is_stacked_moe = crate::arch::arch_spec(arch).is_some_and(|s| s.moe_vram_reserve_mb > 0 && arch != "inkling2_loop");
    if is_stacked_moe {
        let mut layers = Vec::new();
        for i in 0..512 {
            if g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some()
                || g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")).is_some()
            {
                layers.push(i);
            }
        }
        for i in layers.into_iter().rev().take(n_cpu) {
            for name in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_up_exps.weight",
            ] {
                if let Some(t) = g.tensor(&format!("blk.{i}.{name}")) {
                    sum += t.n_bytes;
                }
            }
        }
    } else if arch == "inkling2_loop" {
        let n_phys = g.arch_u64("block_count").unwrap_or(0) as usize;
        let start = g.arch_u64("loop.start").unwrap_or(0) as usize;
        let end = g.arch_u64("loop.end").unwrap_or(0) as usize;
        let mut order: Vec<usize> = (start..end.max(start)).collect();
        order.extend(0..start);
        order.extend(end..n_phys);
        for i in order.into_iter().rev().take(n_cpu) {
            for name in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"] {
                if let Some(t) = g.tensor(&format!("blk.{i}.{name}")) {
                    sum += t.n_bytes;
                }
            }
        }
    }
    sum
}

/// Inkling's VRAM KV cache grows only with full-attention slots; SWA slots are capped rings.
/// Returns (bytes per 16 tokens of growth, one-off bytes for the SWA rings).
fn inkling_kv_plan(g: &GgufFile, max_ctx: usize) -> (u64, u64) {
    let n_phys = g.arch_u64("block_count").unwrap_or(0) as usize;
    let start = g.arch_u64("loop.start").unwrap_or(0) as usize;
    let end = g.arch_u64("loop.end").unwrap_or(0) as usize;
    let passes = g.arch_u64("loop.count").unwrap_or(1) as usize;
    let span = end.saturating_sub(start).max(1);
    let n_slot = n_phys + passes.saturating_sub(1) * span;
    let hd = g.arch_u64("attention.key_length").unwrap_or(128) as usize;
    let n_kv = g
        .ints("inkling2_loop.attention.head_count_kv")
        .and_then(|a| a.first().copied())
        .unwrap_or(g.arch_u64("attention.head_count_kv").unwrap_or(1) as i64)
        .max(1) as usize;
    let kv_dim = n_kv * hd;
    let n_swa = g.arch_u64("attention.sliding_window").unwrap_or(0) as usize;
    let pat = g.ints("inkling2_loop.attention.sliding_window_pattern");
    let pb_worst = 2048usize;
    let mut full = 0u64;
    let mut swa = 0u64;
    for il in 0..n_slot {
        let ip = if il < n_phys { il } else { start + (il - n_phys) % span };
        let is_swa = pat.as_ref().and_then(|a| a.get(ip)).map(|&v| v != 0).unwrap_or(false);
        if is_swa {
            swa += (max_ctx.min(n_swa + 16 + pb_worst) * kv_dim * 4) as u64;
        } else {
            full += 1;
        }
    }
    (full.max(1) * PAGE_TOKENS as u64 * kv_dim as u64 * 4, swa)
}

/// Available host RAM for f32/GTT KV caches, reserving a share of host RAM for the OS, weights and runtime.
/// Keeps a 6 GiB margin on >=30 GiB desktops, scaling down to 1 GiB on 8–16 GiB laptops so small-RAM machines
/// still get a usable host KV budget.
fn host_kv_budget_from(total_bytes: u64, available_bytes: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    let reserve = if total_bytes > 0 {
        (total_bytes / 5).clamp(GIB, 6 * GIB)
    } else {
        GIB
    };
    available_bytes.saturating_sub(reserve)
}

fn host_kv_budget() -> Option<u64> {
    let mem = ocak_sysfs::amdgpu::host_memory();
    (mem.available_bytes > 0).then(|| host_kv_budget_from(mem.total_bytes, mem.available_bytes))
}

/// Largest KV buffer a Vulkan executor may allocate: storage buffer ranges end at 4 GiB - 1, and the
/// page size is a whole number of bytes per page across all layers, so keep a little slack.
const VK_MAX_KV_BYTES: u64 = (1u64 << 32) - 64 * 1024 * 1024;

/// Applies the 4 GiB Vulkan buffer limit to a KV pool of `n_pages` pages of `page_bytes` for a
/// `max_ctx`-token context: fewer pages, and a shorter context only when a single full context does
/// not fit. Returns `(n_pages, max_ctx)`.
#[cfg(test)]
fn cap_kv_pages_for_vulkan(n_pages: usize, max_ctx: usize, page_bytes: u64) -> (usize, usize) {
    cap_kv_pages_for_vulkan_fixed(n_pages, max_ctx, page_bytes, 0)
}

/// As `cap_kv_pages_for_vulkan`, with `fixed_bytes` of the same buffer already taken (the SWA ring pool).
fn cap_kv_pages_for_vulkan_fixed(n_pages: usize, max_ctx: usize, page_bytes: u64, fixed_bytes: u64) -> (usize, usize) {
    let cap = (VK_MAX_KV_BYTES.saturating_sub(fixed_bytes) / page_bytes.max(1)) as usize;
    let mut max_ctx = max_ctx;
    let min_pages = |ctx: usize| ctx.div_ceil(PAGE_TOKENS) + 16;
    if cap < min_pages(max_ctx) {
        let fit_ctx = (cap.saturating_sub(16) * PAGE_TOKENS) / 256 * 256;
        max_ctx = fit_ctx.max(2048).min(max_ctx);
    }
    (n_pages.min(cap).max(min_pages(max_ctx)), max_ctx)
}

/// KV budget: the free GPU memory at load (`placement_free_vram`) less the weights and a margin (512 MiB on an AMD APU).
fn vram_kv_budget(free: Option<u64>, weight_bytes: u64) -> Option<u64> {
    let apu = ocak_sysfs::amdgpu::discover_amd_gpu().is_some_and(|d| d.telemetry().is_apu());
    let margin = if apu { 512 << 20 } else { 768 << 20 };
    Some(free?.saturating_sub(weight_bytes).saturating_sub(margin))
}

#[cfg(test)]
mod tests {
    use super::{
        copy_slot_to_host, evaluated_history, fit_prompt_tokens, parked_lru_index, slot_park_match, vacant_park_id, EngineError, Executor,
        Out, ParkedSeq,
    };

    fn draft_slot() -> super::ActiveSlot {
        super::ActiveSlot {
            max_tokens: 32,
            stopf: super::StopFilter::new(&["END".into()]),
            tokens: vec![1],
            eval_len: 1,
            pages: vec![],
            pager_epoch: 0,
            logits: vec![],
            sampler: super::Sampler::new(Default::default()),
            detok: super::IncrementalDetokenizer::new(),
            json_g: None,
            think_gov: None,
            gen_tokens: vec![],
            full_text: String::new(),
            finish: super::FinishReason::Length,
            prompt_len: 1,
            cache_n: 0,
            prefill_eval_n: 1,
            prompt_ms: 0.0,
            t_dec: std::time::Instant::now(),
            done: false,
            rec_slot: Some(0),
            swa_lease: None,
            swa_written: 0,
            park_snap: None,
            lp_k: None,
            logprobs: vec![],
            rope_delta: 0,
            cache_keys: vec![],
            mtp_ok: true,
            mtp_paused: false,
            solo_mtp_pos: None,
            mtp_h: vec![1.0],
            mtp_pos: 7,
            mtp_ema: 0.8,
            mtp_step: 0,
            forced_tok: None,
            mtp_drafted: 0,
            mtp_accepted: 0,
        }
    }

    #[test]
    fn slot_mtp_eog_flushes_partial_stop_once() {
        let mut s = draft_slot();
        let (piece, stopped) = s.stopf.push("hello EN");
        assert!(!stopped);
        s.full_text.push_str(&piece);
        let mut streamed = piece;
        s.finish_eog(2, &mut |i, t, p| {
            assert_eq!((i, t, p), (2, 0, "EN"));
            streamed.push_str(p);
            true
        });
        assert!(s.done && matches!(s.finish, super::FinishReason::Stop));
        assert_eq!(streamed, "hello EN");
        assert_eq!(streamed, s.full_text);
        assert!(s.drain_tail().is_empty());
    }

    #[test]
    fn slot_mtp_never_flushes_matched_stop() {
        let mut s = draft_slot();
        assert_eq!(s.stopf.push("EN"), (String::new(), false));
        assert_eq!(s.stopf.push("Dhidden"), (String::new(), true));
        s.finish_eog(0, &mut |_, _, _| panic!("leaked a stop sequence"));
        assert!(s.full_text.is_empty());
    }

    #[test]
    fn slot_mtp_interleaving_pauses_only_live_drafters() {
        let mut slots = [draft_slot(), draft_slot()];
        super::invalidate_interleaved(&mut slots, &[0], false);
        assert!(slots[0].mtp_ok);
        super::invalidate_interleaved(&mut slots, &[0], true);
        assert!(!slots[0].mtp_ok && slots[0].mtp_paused && slots[0].mtp_h.is_empty());
        assert!(slots[1].mtp_ok);
        super::invalidate_interleaved(&mut slots, &[0, 1], false);
        super::invalidate_interleaved(&mut slots, &[1], false);
        assert!(slots.iter().all(|s| !s.mtp_ok && s.mtp_paused && s.mtp_h.is_empty()));
        slots[0].disable_drafter();
        assert!(!slots[0].mtp_paused && slots[0].mtp_pos == 0);
    }

    #[test]
    fn slot_history_never_includes_an_unevaluated_tail() {
        let tokens = [1, 2, 3, 4];
        assert_eq!(evaluated_history(&tokens, 3, 3), Some(&tokens[..3]));
        assert_eq!(evaluated_history(&tokens, 4, 3), Some(&tokens[..]));
        assert_eq!(evaluated_history(&tokens, 3, 4), None);
        assert_eq!(evaluated_history(&tokens, 0, 0), None);
        assert_eq!(evaluated_history(&tokens, 5, 0), None);
    }

    #[test]
    fn slot_parking_restores_working_state_on_success_refusal_and_error() {
        struct Swaps {
            work: usize,
            slot: usize,
            result: Option<bool>,
        }
        impl Executor for Swaps {
            fn name(&self) -> String {
                "test".into()
            }
            fn forward(&mut self, _: u32, _: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
                unreachable!()
            }
            fn logits(&self) -> &[f32] {
                &[]
            }
            fn hidden(&self) -> &[f32] {
                &[]
            }
            fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
                assert_eq!(id, 7);
                std::mem::swap(&mut self.work, &mut self.slot);
                Ok(())
            }
            fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
                self.slot_state_load(id)
            }
            fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
                assert_eq!((id, len, self.work), (2, 4096, 4096));
                self.result.ok_or_else(|| EngineError::Backend("copy failed".into()))
            }
        }
        for result in [Some(true), Some(false), None] {
            let mut exec = Swaps {
                work: 16,
                slot: 4096,
                result,
            };
            assert_eq!(copy_slot_to_host(&mut exec, 7, 2, 4096).ok(), result);
            assert_eq!((exec.work, exec.slot), (16, 4096));
        }
    }

    #[test]
    fn slot_parking_recycles_indices_without_overwriting_solo() {
        let mut entries = vec![parked(0, &[1], 1, false), parked(2, &[2], 2, true)];
        assert_eq!(vacant_park_id(&entries), 1);
        entries.push(parked(1, &[3], 3, true));
        assert_eq!(vacant_park_id(&entries), 3);
        assert_eq!(vacant_park_id(&[]), 0);
    }

    fn parked(id: usize, tokens: &[u32], used: u64, slot: bool) -> ParkedSeq {
        ParkedSeq {
            id,
            len: tokens.len(),
            tokens: tokens.to_vec(),
            snap: None,
            used,
            slot,
        }
    }

    #[test]
    fn slot_prefix_matches_longest_exact_history_only() {
        let parked = vec![
            parked(1, &[1, 2, 3], 1, true),
            parked(2, &[1, 2, 3, 4, 5], 2, true),
            parked(3, &[1, 9], 3, true),
            parked(4, &[1, 2, 3, 4, 5], 4, false),
        ];
        assert_eq!(slot_park_match(&parked, &[1, 2, 3, 4, 5, 6]), Some((5, 1)));
        assert_eq!(slot_park_match(&parked, &[1, 2, 3, 9]), Some((3, 0)));
        assert_eq!(slot_park_match(&parked, &[1, 2, 9]), None);
        assert_eq!(slot_park_match(&parked, &[9, 1, 2]), None);
        // The final input token is left to the forward pass, so an exact full-length match is not reusable.
        assert_eq!(slot_park_match(&parked, &[1, 2, 3, 4, 5]), Some((3, 0)));
    }

    #[test]
    fn slot_prefix_ignores_solo_parked_entries() {
        let parked = vec![parked(7, &[10, 11, 12, 13], 1, false)];
        assert_eq!(slot_park_match(&parked, &[10, 11, 12, 13, 14]), None);
    }

    #[test]
    fn parked_lru_is_shared_and_oldest_first() {
        let parked = vec![parked(1, &[1], 9, false), parked(2, &[2], 3, true), parked(3, &[3], 5, true)];
        assert_eq!(parked_lru_index(&parked), Some(1));
        assert_eq!(parked_lru_index(&parked[1..]), Some(0));
    }

    /// Per-layer KV sizing leaves uniform models exactly as they were and shrinks Gemma 4 (skipped without the models).
    #[test]
    fn per_layer_kv_page_bytes() {
        use super::kv_page_bytes;
        let home = std::env::var("HOME").unwrap_or_default();
        for (file, shrinks) in [("Qwen3-4B-Q4_K_M.gguf", false), ("gemma-4-12b-it-Q4_K_M.gguf", true)] {
            let path = std::path::PathBuf::from(&home).join("models").join(file);
            if !path.exists() {
                eprintln!("skipping: {} not found", path.display());
                continue;
            }
            let g = ocak_gguf::GgufFile::open(&path).unwrap();
            let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
            for q8 in [true, false] {
                let (uniform, exact) = (kv_page_bytes(&cfg, q8, 18, false), kv_page_bytes(&cfg, q8, 18, true));
                if shrinks {
                    // 40 sliding-window layers of 8 x 256 and 8 global ones of 1 x 512, against 48 x (8 x 512).
                    assert!(exact * 2 < uniform, "{file} q8={q8}: {exact} vs {uniform}");
                } else {
                    assert_eq!(exact, uniform, "{file} q8={q8}");
                }
            }
        }
    }

    #[test]
    fn vulkan_kv_cap_keeps_buffers_under_4_gib() {
        use super::{cap_kv_pages_for_vulkan, PAGE_TOKENS, VK_MAX_KV_BYTES};
        // Qwen3-4B Q8 KV: 1,327,104 bytes per 16-token page. A 32k context with twice-the-context pages is
        // 5 GiB and must be cut down to what fits; one full context (2048 pages) still fits.
        let pb = 1_327_104u64;
        let (pages, ctx) = cap_kv_pages_for_vulkan(4096, 32768, pb);
        assert_eq!(ctx, 32768);
        assert!(pages as u64 * pb <= VK_MAX_KV_BYTES && pages >= 32768 / PAGE_TOKENS + 16, "{pages}");
        // Below the limit nothing changes.
        assert_eq!(cap_kv_pages_for_vulkan(2048, 16384, pb), (2048, 16384));
        // A model whose pages are so large that one 32k context cannot fit gets a shorter context.
        let big = 8 * 1024 * 1024u64; // 8 MiB per page
        let (pages, ctx) = cap_kv_pages_for_vulkan(4096, 32768, big);
        assert!((2048..32768).contains(&ctx), "{ctx}");
        assert!(
            pages as u64 * big <= VK_MAX_KV_BYTES || pages <= ctx / PAGE_TOKENS + 16,
            "{pages} {ctx}"
        );
    }

    #[test]
    fn fit_prompt_keeps_head_and_tail() {
        let toks: Vec<u32> = (0..100).collect();
        let (kept, dropped) = fit_prompt_tokens(&toks, 21, 1);
        assert_eq!(dropped, 80);
        assert_eq!(kept.len(), 20);
        assert_eq!(&kept[..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&kept[5..], (85..100).collect::<Vec<_>>().as_slice());
    }

    #[test]
    fn fit_prompt_leaves_short_prompts_alone() {
        let toks: Vec<u32> = (0..10).collect();
        assert_eq!(fit_prompt_tokens(&toks, 2048, 512), (toks, 0));
    }

    #[test]
    fn fit_prompt_reserves_output_room_when_trimming() {
        let toks: Vec<u32> = (0..100).collect();
        let (kept, dropped) = fit_prompt_tokens(&toks, 64, super::trim_reserve(usize::MAX, 64));
        assert_eq!(kept.len(), 64 - 8);
        assert_eq!(dropped, 100 - 56);
        assert_eq!(*kept.last().unwrap(), 99);
    }

    #[test]
    #[ignore = "needs a ChatML model via OCAK_TEST_MODEL"]
    fn smart_trim_keeps_system_and_last_turn() {
        use super::{BackendKind, EngineOptions, NativeEngine};
        let path = std::env::var("OCAK_TEST_MODEL").expect("set OCAK_TEST_MODEL");
        let eng = NativeEngine::load(
            &path,
            EngineOptions {
                backend: BackendKind::CpuAvx2,
                max_ctx: 64,
                kv_pages: 64,
            },
        )
        .unwrap();
        let prompt = format!(
            "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\nOK<|im_end|>\n<|im_start|>user\nLAST<|im_end|>\n<|im_start|>assistant\n",
            "filler ".repeat(300)
        );
        let ids = eng.tokenizer.encode(&prompt, true, true);
        let (kept, _) = eng.fit_prompt_tokens_smart(&ids, 1, eng.max_ctx);
        let text = eng.tokenizer.decode(&kept);
        assert!(kept.len() <= 63, "kept {} tokens", kept.len());
        assert!(text.contains("SYS"), "system message lost: {text}");
        assert!(text.contains("LAST"), "last user turn lost: {text}");
        assert!(!text.contains("filler"), "middle turn not dropped: {text}");
    }

    /// Phi-3 stores fused QKV and gate/up tensors: the loader must expose them as llama-style row views,
    /// publish the short LongRoPE factors as `rope_freqs.weight` (long ones for large contexts), and the
    /// config must carry the attention factor. Skips when the model is not present.
    #[test]
    fn phi3_fused_tensors_become_llama_views() {
        let Some(home) = std::env::var_os("HOME") else { return };
        let path = std::path::Path::new(&home).join("models-sweep/Phi-3.5-mini-instruct-Q4_K_M.gguf");
        let Ok(mut g) = ocak_gguf::GgufFile::open(&path) else { return };
        let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
        for (name, rows) in [
            ("attn_q", 3072),
            ("attn_k", 3072),
            ("attn_v", 3072),
            ("ffn_gate", 8192),
            ("ffn_up", 8192),
        ] {
            let t = g
                .tensor(&format!("blk.0.{name}.weight"))
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!((t.ne[0], t.ne[1]), (3072, rows), "{name}");
        }
        assert!(g.tensor("blk.0.attn_qkv.weight").is_none());
        assert!((cfg.rope_mscale - 1.19).abs() < 0.01, "mscale {}", cfg.rope_mscale);
        let table = cfg.rope_factor_table(&g).unwrap();
        assert_eq!(table.len(), cfg.n_rot / 2 + 1);
        assert_eq!(*table.last().unwrap(), cfg.rope_mscale);
        let short = table[0];
        g.select_longrope();
        let long = cfg.rope_factor_table(&g).unwrap()[0];
        assert_ne!(short, long, "long and short LongRoPE factors should differ");
    }

    /// OLMo 2 (no pre-norms, whole-vector QK-norm, post-norms) and Gemma 2 (attention/final soft-caps,
    /// alternating local/global layers) configs. Skips when the models are not present.
    #[test]
    fn olmo2_and_gemma2_configs() {
        use crate::config::{LayerKind, ModelConfig};
        let Some(home) = std::env::var_os("HOME") else { return };
        let dir = std::path::Path::new(&home).join("models-sweep");
        if let Ok(g) = ocak_gguf::GgufFile::open(dir.join("OLMo-2-0425-1B-Instruct-Q4_K_M.gguf")) {
            let c = ModelConfig::from_gguf(&g).unwrap();
            assert!(!c.pre_norms && c.has_post_norms);
            assert!(matches!(c.layer_kinds[0], LayerKind::FullAttn { qk_norm: true, .. }));
            assert_eq!(c.attn_softcap, 0.0);
        }
        if let Ok(g) = ocak_gguf::GgufFile::open(dir.join("gemma-2-2b-it-Q4_K_M.gguf")) {
            let c = ModelConfig::from_gguf(&g).unwrap();
            assert!(c.pre_norms && c.has_post_norms && c.act_gelu);
            assert_eq!((c.attn_softcap, c.logit_softcap), (50.0, 30.0));
            let sw: Vec<usize> = c
                .layer_kinds
                .iter()
                .map(|k| match k {
                    LayerKind::FullAttn { sliding_window, .. } => *sliding_window,
                    _ => usize::MAX,
                })
                .collect();
            assert_eq!(&sw[..4], &[4096, 0, 4096, 0], "local layers come first");
            assert!(matches!(c.layer_kinds[0], LayerKind::FullAttn { qk_norm: false, .. }));
        }
    }

    /// Disk prefix cache: pages saved by `clear_kv` and restored by a fresh engine must give the
    /// same result as an in-memory prefix hit. Skips when the model is not present.
    #[test]
    fn disk_kv_cache_restores_like_memory_hit() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_MODEL").unwrap_or_else(|_| format!("{home}/models/minicpm5-2b-abliterated-Q4_K_M.gguf"));
        if !std::path::Path::new(&model).exists() {
            eprintln!("skipping: {model} not found");
            return;
        }
        let dir = std::env::temp_dir().join(format!("ocak-diskkv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("kv.json");
        let opts = EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 1024,
            kv_pages: 128,
        };
        let req = GenRequest {
            prompt: ("The quick brown fox jumps over the lazy dog. ".repeat(12) + "Count from one to ten:").into(),
            parse_special: false,
            max_tokens: 24,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let (mem_text, mem_cache_n) = {
            let mut a = NativeEngine::load(&model, opts.clone()).unwrap();
            a.set_kv_cache_file(Some(cache.clone()));
            a.generate(&req, |_, _| true).unwrap();
            let r = a.generate(&req, |_, _| true).unwrap();
            assert!(r.timings.cache_n >= 64, "in-memory prefix hit expected, got {}", r.timings.cache_n);
            a.clear_kv();
            (r.text, r.timings.cache_n)
        };
        let mut b = NativeEngine::load(&model, opts).unwrap();
        b.set_kv_cache_file(Some(cache.clone()));
        let r = b.generate(&req, |_, _| true).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(r.timings.cache_n, mem_cache_n, "restored prefix length");
        assert_eq!(r.text, mem_text);
    }

    /// Hybrid prefix reuse: a second prompt that extends the first resumes from a recurrent-state
    /// snapshot and must produce exactly the text a full prefill gives. Skips without the model.
    #[test]
    fn hybrid_prefix_reuse_matches_full_prefill() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
        if !std::path::Path::new(&model).exists() {
            eprintln!("skipping: {model} not found");
            return;
        }
        let opts = EngineOptions {
            backend: if std::env::var("OCAK_TEST_HIP").is_ok() {
                BackendKind::Hip
            } else {
                BackendKind::Vulkan
            },
            max_ctx: 2048,
            kv_pages: 160,
        };
        let mk = |prompt: String| GenRequest {
            prompt: prompt.into(),
            parse_special: false,
            max_tokens: 24,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let base = "The quick brown fox jumps over the lazy dog. ".repeat(40);
        let first = mk(base.clone() + "Count from one to ten:");
        let second = mk(base + "Count from one to ten: one two three. Now continue counting:");
        let mut a = NativeEngine::load(&model, opts.clone()).unwrap();
        a.set_rec_snap_min(0);
        assert!(a.rec_ok, "recurrent snapshots should be enabled for a hybrid model");
        a.generate(&first, |_, _| true).unwrap();
        let reused = a.generate(&second, |_, _| true).unwrap();
        assert!(
            reused.timings.cache_n >= 256,
            "expected a snapshot hit, got cache_n={}",
            reused.timings.cache_n
        );
        let mut b = NativeEngine::load(&model, opts).unwrap();
        // Same prefill segmentation as the resumed run, so both end with identical small-batch kernels.
        b.set_rec_snap_min(0);
        let full = b.generate(&second, |_, _| true).unwrap();
        assert_eq!(full.timings.cache_n, 0);
        assert_eq!(reused.text, full.text, "resumed generation differs from full prefill");
    }

    /// Qwen4: a follow-up turn that extends the whole previous sequence resumes the live linear state in place. Its
    /// first-token log-probs must match the run without MTP and prompt lookup, also when turn 1 ended on an accepted MTP
    /// draft of the end-of-turn token (the verify ran it, so the state has to be rolled back; without the rollback the
    /// token is fed twice). Text equality is no oracle here: Qwen4's verify matches decoding only to ~1e-3, so greedy
    /// text can flip at near-ties. An embeddings call between the turns overwrites the state and the position-indexed
    /// KV, so the follow-up must not resume. Needs OCAK_QWEN4_TEST_MODEL (with its mtp-*.gguf sibling) and a GPU.
    #[test]
    #[ignore = "needs OCAK_QWEN4_TEST_MODEL and a GPU"]
    fn qwen4_follow_up_turn_resumes_like_plain_decoding() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let Ok(model) = std::env::var("OCAK_QWEN4_TEST_MODEL") else {
            eprintln!("skipping: OCAK_QWEN4_TEST_MODEL not set");
            return;
        };
        let opts = EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 2048,
            kv_pages: 160,
        };
        let mk = |prompt: String, max_tokens: usize| GenRequest {
            prompt: prompt.into(),
            parse_special: true,
            max_tokens,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let turn = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let follow = |p1: &str, r1: &str| format!("{p1}{r1}<|im_end|>\n{}", turn("Now say that in French."));
        let questions = [
            "Reply with one word: what colour is the sky on a clear day?",
            "What is 2 + 2? Answer with the number only.",
            "Name the capital of France in one word.",
            "Say hello.",
            "What is the opposite of cold? One word.",
        ];
        // Per question: (turn 1, turn 2's cache hit, turn 2's first-token top log-probs). Turn 2 asks for log-probs,
        // which turns speculation off for it, so only turn 1's handling of the state differs between the runs.
        let run = |e: &mut NativeEngine| -> Vec<(String, usize, Vec<(u32, f32)>)> {
            let mut out = Vec::new();
            for q in &questions {
                e.clear_kv();
                let p1 = turn(q);
                let r1 = e.generate(&mk(p1.clone(), 48), |_, _| true).unwrap();
                assert_eq!(
                    r1.finish_reason,
                    super::FinishReason::Stop,
                    "turn 1 should end on its own: {:?}",
                    r1.text
                );
                let mut req = mk(follow(&p1, &r1.text), 1);
                req.logprobs = Some(8);
                let r2 = e.generate(&req, |_, _| true).unwrap();
                let top = r2.logprobs[0].top.iter().map(|(t, _, l)| (*t, *l)).collect();
                out.push((r1.text, r2.timings.cache_n, top));
            }
            out
        };
        // int8 decode activations make one-token decoding and the batched verify / prefill paths round differently,
        // and Qwen4's routing amplifies that (~0.6 nat on these prompts); with f32 activations all paths agree to
        // ~0.06 nat, so a token fed twice stands out. Override via the atomic guard rather than OCAK_QMV_INT8 so
        // earlier GPU tests in the same process do not freeze the OnceLock, and restore on drop.
        #[cfg(feature = "vulkan")]
        let _qmv_f32 = ocak_vk::override_qmv_int8(false);
        let mut e = NativeEngine::load(&model, opts).unwrap();
        assert!(e.native_mtp, "the test needs the MTP head next to the model");
        let with_mtp = run(&mut e);
        let rollbacks = e.verify_stop_rollbacks;

        // An embeddings call between the turns: the follow-up starts over instead of resuming on its state.
        e.clear_kv();
        let p1 = turn(questions[0]);
        let r1 = e.generate(&mk(p1.clone(), 48), |_, _| true).unwrap();
        e.embed_text("Completely unrelated text about mountains, rivers and the weather in spring.")
            .unwrap();
        let r2 = e.generate(&mk(follow(&p1, &r1.text), 4), |_, _| true).unwrap();
        assert_eq!(r2.timings.cache_n, 0, "resumed on the state an embeddings call overwrote");

        e.native_mtp = false;
        e.prompt_lookup = false;
        let plain = run(&mut e);
        eprintln!("rollbacks after a verified stop: {rollbacks}");
        let mut worst = 0f32;
        for ((m1, mc, mt), (p1, pc, pt)) in with_mtp.iter().zip(&plain) {
            assert_eq!(m1, p1, "turn 1 differs with MTP on");
            assert!(*mc > 0 && mc == pc, "follow-up should resume in place in both runs ({mc} vs {pc})");
            // Largest log-prob gap over the plain run's two most likely tokens (a token missing from the MTP run's
            // list counts with that list's smallest log-prob). The tail of the list is noisier than the head.
            let floor = mt.last().map_or(f32::NEG_INFINITY, |x| x.1);
            let d = pt
                .iter()
                .take(2)
                .map(|(t, l)| (mt.iter().find(|x| x.0 == *t).map_or(floor, |x| x.1) - l).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "{m1:?} (cache_n {mc}): max |d logprob| {d:.4}; top {:?} vs {:?}",
                &mt[..2],
                &pt[..2]
            );
            worst = worst.max(d);
        }
        eprintln!("largest first-token log-prob gap: {worst:.4}");
        assert!(worst < 0.3, "a resumed follow-up after an MTP turn is off by {worst:.3} nat");
        assert!(
            rollbacks > 0,
            "no reply ended on an accepted MTP draft: the rollback path was not exercised"
        );
    }

    /// Prompt-lookup speculation is lossless: greedy output equals plain decoding, and on text
    /// that repeats the prompt it accepts drafts. Skips without the model.
    #[test]
    fn prompt_lookup_matches_plain_decoding() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let model =
            std::env::var("OCAK_TEST_LOOKUP_MODEL").unwrap_or_else(|_| format!("{home}/models/minicpm5-2b-abliterated-Q4_K_M.gguf"));
        if !std::path::Path::new(&model).exists() {
            eprintln!("skipping: {model} not found");
            return;
        }
        let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
            BackendKind::Hip
        } else {
            BackendKind::Vulkan
        };
        let opts = EngineOptions {
            backend,
            max_ctx: 2048,
            kv_pages: 160,
        };
        let req = GenRequest {
            prompt: "Repeat this list exactly: alpha, beta, gamma, delta, epsilon, zeta, eta, theta, iota, kappa.\nalpha, beta, gamma, delta, epsilon, zeta, eta, theta, iota, kappa.\nalpha, beta, gamma, delta, epsilon, zeta, eta,".into(),
            parse_special: false,
            max_tokens: 64,
            sampler: SamplerParams { temperature: 0.0, ..Default::default() },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let mut eng = NativeEngine::load(&model, opts).unwrap();
        let with = eng.generate(&req, |_, _| true).unwrap();
        eng.clear_kv();
        eng.set_prompt_lookup(false);
        let without = eng.generate(&req, |_, _| true).unwrap();
        eprintln!(
            "lookup {:.1} tok/s (drafted {}, accepted {}), plain {:.1} tok/s",
            with.timings.predicted_per_second, with.timings.mtp_drafted, with.timings.mtp_accepted, without.timings.predicted_per_second
        );
        assert_eq!(with.text, without.text, "lookup changed the output");
        if eng.exec.max_verify_drafts() > 0 {
            assert!(with.timings.mtp_drafted > 0, "no lookup drafts were verified");
            assert!(with.timings.mtp_accepted > 0, "no lookup draft was accepted on repeating text");
        } else {
            assert_eq!(with.timings.mtp_drafted, 0);
        }
        assert_eq!(without.timings.mtp_drafted, 0);
    }

    /// Qwen3 (dense), Gemma 3 and Gemma 4 answer a trivial question on the Vulkan, HIP and CPU executors, and Gemma
    /// keeps working past its sliding window (counting prompt longer than the 1024-token window of the 4B).
    /// Skips the models that are not present.
    /// Draft-model speculation is lossless: greedy and seeded-sampled output equal plain decoding.
    #[test]
    fn draft_model_matches_plain_decoding() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let target = format!("{home}/models/Qwen3-4B-Q4_K_M.gguf");
        let draft = format!("{home}/models/Qwen3-1.7B-Q4_K_M.gguf");
        if !std::path::Path::new(&target).exists() || !std::path::Path::new(&draft).exists() {
            eprintln!("skipping: {target} or {draft} not found");
            return;
        }
        let opts = EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 2048,
            kv_pages: 160,
        };
        let mut eng = NativeEngine::load(&target, opts.clone()).unwrap();
        eng.set_prompt_lookup(false);
        let mk = |temp: f32| GenRequest {
            prompt: "Write a short paragraph explaining why the sky is blue.".into(),
            parse_special: false,
            max_tokens: 96,
            sampler: SamplerParams {
                temperature: temp,
                seed: 7,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let plain_greedy = eng.generate(&mk(0.0), |_, _| true).unwrap();
        eng.clear_kv();
        let plain_sampled = eng.generate(&mk(0.7), |_, _| true).unwrap();
        eng.clear_kv();
        eng.attach_draft_model(&draft, opts).unwrap();
        let spec_greedy = eng.generate(&mk(0.0), |_, _| true).unwrap();
        eng.clear_kv();
        let spec_sampled = eng.generate(&mk(0.7), |_, _| true).unwrap();
        eprintln!(
            "draft greedy: drafted {} accepted {}; sampled: drafted {} accepted {}",
            spec_greedy.timings.mtp_drafted,
            spec_greedy.timings.mtp_accepted,
            spec_sampled.timings.mtp_drafted,
            spec_sampled.timings.mtp_accepted
        );
        assert_eq!(plain_greedy.tokens, spec_greedy.tokens, "draft model changed the greedy output");
        assert_eq!(
            plain_sampled.tokens, spec_sampled.tokens,
            "draft model changed the seeded sampled output"
        );
        assert!(spec_greedy.timings.mtp_drafted > 0, "no draft tokens were verified");
        assert!(spec_greedy.timings.mtp_accepted > 0, "no draft token was accepted");
    }

    #[test]
    fn qwen3_and_gemma3_basic_generation() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let cases = [
            (
                "Qwen3-1.7B-Q4_K_M.gguf",
                "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ),
            (
                "gemma-3-4b-it-Q4_K_M.gguf",
                "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n",
            ),
            ("gemma-4-E2B-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
            ("gemma-4-E4B-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
            ("gemma-4-12b-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
            ("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
            ("gemma-4-31B-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
            (
                "gemma-3-27b-it-Q4_K_M.gguf",
                "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n",
            ),
            (
                "gemma-3-1b-it-Q4_K_M.gguf",
                "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n",
            ),
        ];
        for (file, prompt) in cases {
            let path = format!("{home}/models/{file}");
            if !std::path::Path::new(&path).exists() {
                eprintln!("skipping {file}: not found");
                continue;
            }
            for backend in [BackendKind::Vulkan, BackendKind::Hip, BackendKind::CpuAvx2] {
                // The 12B on the CPU runs at ~1 token/s, and the 26B / 31B do not fit in memory next to a second copy
                // (HIP loads them on Vulkan anyway): Vulkan only.
                let big = ["12b", "26B", "27b", "31B"].iter().any(|n| file.contains(n));
                if big && backend != BackendKind::Vulkan {
                    continue;
                }
                let Ok(mut eng) = NativeEngine::load(
                    &path,
                    EngineOptions {
                        backend,
                        max_ctx: 4096,
                        kv_pages: 320,
                    },
                ) else {
                    continue;
                };
                let mk = |p: String, n: usize| GenRequest {
                    prompt: p.into(),
                    parse_special: true,
                    max_tokens: n,
                    sampler: SamplerParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    stop: Vec::new(),
                    json_mode: false,
                    json_schema: None,
                    logprobs: None,
                    thinking: None,
                    images: Vec::new(),
                };
                let r = eng.generate(&mk(prompt.to_string(), 8), |_, _| true).unwrap();
                assert!(r.text.contains("Paris"), "{file} on {backend:?}: {:?}", r.text);
                if file.contains("gemma-3-4b") && backend != BackendKind::CpuAvx2 {
                    let long = format!("Counting: {},", (1..=450).map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
                    eng.clear_kv();
                    let r = eng.generate(&mk(long, 12), |_, _| true).unwrap();
                    assert!(
                        r.text.trim_start().starts_with("451, 452"),
                        "{file} on {backend:?} long: {:?}",
                        r.text
                    );
                }
            }
        }
    }

    /// Qwen3-MoE (experts partly in host memory on a 12 GB card): batched slots and prompt-lookup drafts must give
    /// the greedy text of plain single-sequence decoding. One engine only: the model is large. Skips when absent.
    #[test]
    fn qwen3moe_slots_and_lookup_match_plain() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_MOE_MODEL").unwrap_or_else(|_| format!("{home}/models/Qwen3-30B-A3B-Q4_K_M.gguf"));
        if !std::path::Path::new(&model).exists() {
            eprintln!("skipping: {model} not found");
            return;
        }
        let mut eng = NativeEngine::load(
            &model,
            EngineOptions {
                backend: BackendKind::Vulkan,
                max_ctx: 2048,
                kv_pages: 192,
            },
        )
        .unwrap();
        let mk = |p: &str| GenRequest {
            prompt: p.to_string().into(),
            parse_special: true,
            max_tokens: 24,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompts = [
            chat("List the first five prime numbers."),
            chat("Repeat exactly: alpha beta gamma delta alpha beta gamma delta alpha beta gamma"),
            chat("What is the capital of Italy? One word."),
        ];
        eng.set_prompt_lookup(false);
        let want: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| {
                eng.clear_kv();
                eng.generate(&mk(p), |_, _| true).unwrap().tokens
            })
            .collect();
        // Prompt lookup on (verify batches of 2-4 tokens).
        eng.set_prompt_lookup(true);
        for (p, w) in prompts.iter().zip(&want) {
            eng.clear_kv();
            let got = eng.generate(&mk(p), |_, _| true).unwrap();
            assert_eq!(&got.tokens, w, "lookup changed the output");
        }
        // Three concurrent slots.
        eng.clear_kv();
        let mut slots: Vec<_> = prompts.iter().map(|p| eng.open_slot(mk(p)).unwrap()).collect();
        while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
        for (s, w) in slots.into_iter().zip(&want) {
            assert_eq!(&eng.close_slot(s).tokens, w, "slot differs from solo decoding");
        }
    }

    /// A dense model with part of every FFN on the CPU (`fit::CpuSplit`) must give the text it gives from VRAM: alone,
    /// with prompt-lookup drafts and in slots, where the GPU reads the host-memory part. One model per decode path (Gemma 4
    /// steps through the batched one). Skips absent models.
    #[test]
    fn cpu_split_matches_vram() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::fit::CpuSplit;
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let mk = |p: &str| GenRequest {
            prompt: p.to_string().into(),
            parse_special: true,
            max_tokens: 20,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        // Continuations without close calls, which the rounding of another kernel could tip over.
        let prompts = [
            "Counting: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,",
            "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta",
            "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, Monday, Tuesday,",
        ];
        for (name, split) in [
            ("Qwen3-1.7B-Q4_K_M.gguf", CpuSplit { host: 2560, pcie: 768 }),
            ("Qwen3-1.7B-Q4_K_M.gguf", CpuSplit { host: 256, pcie: 0 }),
            ("gemma-4-E4B-it-Q4_K_M.gguf", CpuSplit { host: 3072, pcie: 1024 }),
        ] {
            let model = format!("{home}/models/{name}");
            if !std::path::Path::new(&model).exists() {
                eprintln!("skipping: {model} not found");
                continue;
            }
            let load = |split: Option<CpuSplit>| {
                crate::vk_exec::TEST_CPU_SPLIT.set(split);
                let e = NativeEngine::load(
                    &model,
                    EngineOptions {
                        backend: BackendKind::Vulkan,
                        max_ctx: 2048,
                        kv_pages: 192,
                    },
                );
                crate::vk_exec::TEST_CPU_SPLIT.set(None);
                e.unwrap()
            };
            let solo = |eng: &mut NativeEngine| -> Vec<Vec<u32>> {
                prompts
                    .iter()
                    .map(|p| {
                        eng.clear_kv();
                        eng.generate(&mk(p), |_, _| true).unwrap().tokens
                    })
                    .collect()
            };
            let mut eng = load(None);
            eng.set_prompt_lookup(false);
            let want = solo(&mut eng);
            drop(eng);
            let mut eng = load(Some(split));
            for lookup in [false, true] {
                eng.set_prompt_lookup(lookup);
                assert_eq!(solo(&mut eng), want, "{name} {split:?} lookup={lookup}");
            }
            eng.clear_kv();
            let mut slots: Vec<_> = prompts.iter().map(|p| eng.open_slot(mk(p)).unwrap()).collect();
            while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
            for (s, w) in slots.into_iter().zip(&want) {
                assert_eq!(&eng.close_slot(s).tokens, w, "{name} {split:?} slot");
            }
        }
    }

    /// Greedy output with prompt lookup on and off must be identical on a hybrid model with a long
    /// repetitive prompt (rollback of recurrent state after rejected drafts).
    #[test]
    fn prompt_lookup_lossless_on_hybrid_repetitive_prompt() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
        if !std::path::Path::new(&model).exists() {
            return;
        }
        let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
            BackendKind::Hip
        } else {
            BackendKind::Vulkan
        };
        let opts = EngineOptions {
            backend,
            max_ctx: 2048,
            kv_pages: 160,
        };
        let base = "The quick brown fox jumps over the lazy dog. ".repeat(40);
        let req = GenRequest {
            prompt: (base + "Count from one to ten: one two three. Now continue counting:").into(),
            parse_special: false,
            max_tokens: 24,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let mut eng = NativeEngine::load(&model, opts).unwrap();
        eng.set_prompt_lookup(false);
        let plain = eng.generate(&req, |_, _| true).unwrap();
        eng.clear_kv();
        eng.set_prompt_lookup(true);
        let spec = eng.generate(&req, |_, _| true).unwrap();
        eprintln!("drafted {} accepted {}", spec.timings.mtp_drafted, spec.timings.mtp_accepted);
        assert_eq!(plain.text, spec.text);
        assert_eq!(plain.tokens, spec.tokens);
    }

    /// Hybrid multi-slot decoding: three sequences of different lengths, the third opened while
    /// the others are mid-decode, must each produce the tokens of their solo `generate` run.
    #[test]
    fn hybrid_multi_slot_matches_solo_generate() {
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
        let prompts = [
            "Write the first five prime numbers separated by commas:".to_string(),
            "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is".to_string(),
            "Once upon a time ".repeat(30) + "there was a",
        ];
        multi_slot_matches_solo(&model, &prompts, 2048, 256);
    }

    #[test]
    #[ignore = "requires an exclusive Vulkan GPU and OCAK_QWEN4_TEST_MODEL with MTP"]
    fn qwen4_slot_mtp_matches_plain_and_streams() {
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let model = std::env::var("OCAK_QWEN4_TEST_MODEL").expect("set OCAK_QWEN4_TEST_MODEL");
        let mut engine = NativeEngine::load(
            &model,
            EngineOptions {
                backend: BackendKind::Vulkan,
                max_ctx: 4096,
                kv_pages: 512,
            },
        )
        .unwrap();
        engine.set_prompt_lookup(false);
        assert!(engine.native_mtp && super::slot_mtp_enabled());
        for (temp, cancel) in [(0.0, false), (0.7, false), (0.0, true)] {
            let mut run = |enabled| {
                engine.clear_kv();
                engine.native_mtp = enabled;
                let req = GenRequest {
                    prompt: "<|im_start|>user\nCount from 1 to 100.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".into(),
                    parse_special: true,
                    max_tokens: 96,
                    sampler: SamplerParams {
                        temperature: temp,
                        seed: 1234,
                        ..Default::default()
                    },
                    stop: Vec::new(),
                    json_mode: false,
                    json_schema: None,
                    logprobs: None,
                    thinking: None,
                    images: Vec::new(),
                };
                let mut slot = engine.open_slot(req).unwrap();
                let mut text = String::new();
                let mut count = 0;
                while !slot.done {
                    engine
                        .step_slots(std::slice::from_mut(&mut slot), |_, _, p| {
                            text.push_str(p);
                            count += 1;
                            !cancel || count < 7
                        })
                        .unwrap();
                }
                let r = engine.close_slot(slot);
                assert_eq!(matches!(r.finish_reason, super::FinishReason::Cancelled), cancel);
                assert_eq!(r.text, text);
                assert_eq!(r.timings.mtp_drafted > 0, enabled);
                r.tokens
            };
            let reference = run(false);
            assert_eq!(run(true), reference);
        }
    }

    #[test]
    #[ignore = "requires an exclusive Vulkan GPU and OCAK_QWEN4_TEST_MODEL"]
    fn qwen4_slot_mtp_concurrency_parity() {
        let model = std::env::var("OCAK_QWEN4_TEST_MODEL").expect("set OCAK_QWEN4_TEST_MODEL");
        let prompts: Vec<_> = (1..=8)
            .map(|i| format!("<|im_start|>user\nCount from {i} to 100.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
            .collect();
        for n in [2, 4, 8] {
            multi_slot_matches_solo(&model, &prompts[..n], 4096, 2048);
        }
    }

    /// Qwen4 (`qwen4exp`) slots through the engine (`open_slot` / `step_slots`, as the server runs concurrent requests)
    /// must produce the tokens of solo runs. Needs `OCAK_QWEN4_TEST_MODEL`.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn qwen4_multi_slot_matches_solo_generate() {
        let Ok(model) = std::env::var("OCAK_QWEN4_TEST_MODEL") else {
            return;
        };
        let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompts = [chat("Count to 2."), chat("Count to 3."), chat("Count to 4.")];
        multi_slot_matches_solo(&model, &prompts, 4096, 512);
    }

    /// Like the server with a request arriving while another streams: the second prompt is evaluated in chunks between
    /// the first slot's decode steps (`begin_slot_chunked` / `advance_prefill`); both must match their solo runs.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn qwen4_chunked_slot_matches_solo_generate() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let Ok(model) = std::env::var("OCAK_QWEN4_TEST_MODEL") else {
            return;
        };
        let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompts = [chat("Count to 2."), chat("Count to 4."), chat("Count to 3.")];
        let mk = |p: &str| GenRequest {
            prompt: p.to_string().into(),
            parse_special: true,
            max_tokens: 24,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let opts = EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 4096,
            kv_pages: 512,
        };
        let mut eng = NativeEngine::load(&model, opts).unwrap();
        eng.set_prompt_lookup(false);
        let want: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| {
                eng.clear_kv();
                eng.generate(&mk(p), |_, _| true).unwrap().tokens
            })
            .collect();
        eng.clear_kv();
        // Two slots decode together while the third prompt is evaluated in chunks between their steps.
        let mut live = vec![eng.open_slot(mk(&prompts[0])).unwrap(), eng.open_slot(mk(&prompts[1])).unwrap()];
        let mut ids = vec![0usize, 1];
        let mut pending = Some(eng.begin_slot_chunked(mk(&prompts[2])).unwrap());
        let mut got: Vec<Option<Vec<u32>>> = vec![None, None, None];
        while !live.is_empty() || pending.is_some() {
            if !live.is_empty() {
                let fin = eng.step_slots(&mut live, |_, _, _| true).unwrap();
                for i in (0..fin.len()).rev() {
                    if fin[i] {
                        got[ids.remove(i)] = Some(eng.close_slot(live.remove(i)).tokens);
                    }
                }
            }
            if let Some(mut p) = pending.take() {
                if eng.advance_prefill(&mut p, 4).unwrap() {
                    live.push(eng.finish_slot(p).unwrap());
                    ids.push(2);
                } else {
                    pending = Some(p);
                }
            }
        }
        for (i, w) in want.iter().enumerate() {
            assert_eq!(got[i].as_ref(), Some(w), "slot {i} differs from its solo run");
        }
    }

    /// Gemma 4 decodes several slots as one batch through its batched layer loop: prompts past the
    /// sliding window (512 on E2B/E4B) and long enough for split-K attention must still match solo runs.
    #[test]
    fn gemma4_multi_slot_matches_solo_generate() {
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_GEMMA4_MODEL").unwrap_or_else(|_| format!("{home}/models/gemma-4-E4B-it-Q4_K_M.gguf"));
        let facts: String = (1..=120).map(|i| format!("Item {i} costs {} coins. ", i * 7 % 50 + 3)).collect();
        // Six slots: the 26B-A4B's 8 experts per token exceed one expert-cache lookup (32 ids) past four.
        let prompts = [
            "Write the first five prime numbers separated by commas:".to_string(),
            format!("{facts}\nQuestion: how much does item 17 cost? Answer:"),
            "List three colors of the rainbow:".to_string(),
            "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n".to_string(),
            "The three largest planets of the solar system are".to_string(),
            "Once upon a time ".repeat(150) + "there was a",
        ];
        multi_slot_matches_solo(&model, &prompts, 4096, 1024);
    }

    /// A single-request run handed over to a slot after any number of tokens (drafts in flight, stop strings, a second
    /// slot joining) must give the tokens and the streamed text of an uninterrupted run, and leave a reusable prefix.
    /// `OCAK_TEST_HANDOVER_MODEL` picks another model, e.g. one with a DFlash drafter.
    #[test]
    fn hand_over_to_slot_matches_uninterrupted_run() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, Generated, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let models = match std::env::var("OCAK_TEST_HANDOVER_MODEL") {
            Ok(m) => vec![m],
            // Plain KV pages, and a sliding-window ring.
            // A hybrid model too: its recurrent state moves along.
            Err(_) => ["Qwen3-1.7B-Q4_K_M.gguf", "gemma-3-4b-it-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"]
                .iter()
                .map(|f| format!("{home}/models/{f}"))
                .collect(),
        };
        for model in models.iter().filter(|m| std::path::Path::new(m.as_str()).exists()) {
            let mut eng = NativeEngine::load(
                model,
                EngineOptions {
                    backend: BackendKind::Vulkan,
                    max_ctx: 4096,
                    kv_pages: 256,
                },
            )
            .unwrap();
            eng.set_prompt_lookup(true);
            let mk = |p: &str, temperature: f32, stop: &[&str]| GenRequest {
                prompt: p.to_string().into(),
                parse_special: false,
                max_tokens: 64,
                sampler: SamplerParams {
                    temperature,
                    seed: 7,
                    ..Default::default()
                },
                stop: stop.iter().map(|s| s.to_string()).collect(),
                json_mode: false,
                json_schema: None,
                logprobs: None,
                thinking: None,
                images: Vec::new(),
            };
            let list: String = (1..=120).map(|i| format!("Item {i} costs {} coins.\n", i * 7 % 50 + 3)).collect();
            let cases = [
                mk(&list, 0.0, &[]),
                mk(&list, 0.8, &[]),
                mk("def fibonacci(n):\n    \"\"\"Return the n-th number.\"\"\"\n", 0.0, &["return"]),
            ];
            for (c, req) in cases.iter().enumerate() {
                eng.clear_kv();
                let want = eng.generate(req, |_, _| true).unwrap();
                for after in [1usize, 2, 5, 16, 40] {
                    eng.clear_kv();
                    let streamed = std::cell::RefCell::new(String::new());
                    let calls = std::cell::Cell::new(0usize);
                    let g = eng
                        .generate_yielding(
                            req,
                            |_, p| {
                                streamed.borrow_mut().push_str(p);
                                calls.set(calls.get() + 1);
                                true
                            },
                            &|| calls.get() >= after,
                        )
                        .unwrap();
                    let got = match g {
                        Generated::Done(r) => r,
                        Generated::Slot(s) => {
                            let mut slots = vec![*s];
                            while !eng
                                .step_slots(&mut slots, |_, _, p| {
                                    streamed.borrow_mut().push_str(p);
                                    true
                                })
                                .unwrap()[0]
                            {}
                            eng.close_slot(slots.remove(0))
                        }
                    };
                    let at = format!("{model}, case {c}, after {after}");
                    assert_eq!(got.tokens, want.tokens, "tokens: {at}");
                    assert_eq!(got.text, want.text, "text: {at}");
                    assert_eq!(*streamed.borrow(), want.text, "streamed: {at}");
                    assert_eq!(got.finish_reason, want.finish_reason, "finish: {at}");
                    assert_eq!(got.stop_sequence, want.stop_sequence, "stop: {at}");
                }
            }
            // Back and forth: a few steps in a slot, then on the single-request path again, where the model drafts there.
            let mut back = 0;
            for req in &cases {
                eng.clear_kv();
                let want = eng.generate(req, |_, _| true).unwrap();
                eng.clear_kv();
                let streamed = std::cell::RefCell::new(String::new());
                let calls = std::cell::Cell::new(0usize);
                let mut on = |_: u32, p: &str| {
                    streamed.borrow_mut().push_str(p);
                    calls.set(calls.get() + 1);
                    true
                };
                let mut g = eng.generate_yielding(req, &mut on, &|| calls.get() >= 6).unwrap();
                let got = loop {
                    let s = match g {
                        Generated::Done(r) => break r,
                        Generated::Slot(s) => *s,
                    };
                    let mut slots = vec![s];
                    let mut done = false;
                    for _ in 0..4 {
                        done = eng.step_slots(&mut slots, |_, t, p| on(t, p)).unwrap()[0];
                        if done {
                            break;
                        }
                    }
                    let s = slots.remove(0);
                    if done || !eng.can_resume_solo(&s, req) {
                        let mut slots = vec![s];
                        while !eng.step_slots(&mut slots, |_, t, p| on(t, p)).unwrap()[0] {}
                        break eng.close_slot(slots.remove(0));
                    }
                    back += 1;
                    let until = calls.get() + 9;
                    g = eng.resume_solo(s, req, &mut on, &|| calls.get() >= until).unwrap();
                };
                assert_eq!(got.tokens, want.tokens, "{model}: tokens after going back and forth");
                assert_eq!(got.text, want.text, "{model}: text after going back and forth");
                assert_eq!(*streamed.borrow(), want.text, "{model}: streamed text after going back and forth");
            }
            eprintln!("{model}: {back} returns to the single-request path");
            // The next turn reuses what the handed-over sequence left behind, as after an uninterrupted run.
            eng.clear_kv();
            let next = mk(&format!("{list}{}", eng.generate(&cases[0], |_, _| true).unwrap().text), 0.0, &[]);
            let want = eng.generate(&next, |_, _| true).unwrap();
            eng.clear_kv();
            let Generated::Slot(first) = eng.generate_yielding(&cases[0], |_, _| true, &|| true).unwrap() else {
                panic!("did not yield");
            };
            let mut slots = vec![*first, eng.open_slot(mk("Once upon a time", 0.0, &[])).unwrap()];
            while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
            for s in slots {
                eng.close_slot(s);
            }
            let got = eng.generate(&next, |_, _| true).unwrap();
            eprintln!("{model}: next turn reuses {} tokens", got.timings.cache_n);
            assert_eq!(got.timings.cache_n, want.timings.cache_n, "{model}: prefix reuse after a hand-over");
            assert_eq!(got.tokens, want.tokens, "{model}: turn after a hand-over");
        }
    }

    /// Sequences of different lengths, the last opened while the others are mid-decode, stepped
    /// together with `step_slots`: each must produce the tokens of its solo `generate` run.
    fn multi_slot_matches_solo(model: &str, prompts: &[String], max_ctx: usize, kv_pages: usize) {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        if !std::path::Path::new(model).exists() {
            return;
        }
        let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
            BackendKind::Hip
        } else {
            BackendKind::Vulkan
        };
        let opts = EngineOptions {
            backend,
            max_ctx,
            kv_pages,
        };
        let mk = |p: &str| GenRequest {
            prompt: p.to_string().into(),
            parse_special: p.contains("<|im_start|>"),
            max_tokens: 24,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let mut solo = NativeEngine::load(model, opts.clone()).unwrap();
        solo.set_prompt_lookup(false);
        let want: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| {
                solo.clear_kv();
                solo.generate(&mk(p), |_, _| true).unwrap().tokens
            })
            .collect();
        let solo_backend = solo.backend_name().to_string();
        drop(solo);
        // Freed VRAM shows up late: a HIP load right after the solo engine may fall back to Vulkan, whose
        // greedy text can differ from HIP's. Reload until both runs use the same backend.
        let mut eng = NativeEngine::load(model, opts.clone()).unwrap();
        for _ in 0..5 {
            if eng.backend_name() == solo_backend {
                break;
            }
            drop(eng);
            std::thread::sleep(std::time::Duration::from_secs(2));
            eng = NativeEngine::load(model, opts.clone()).unwrap();
        }
        assert_eq!(eng.backend_name(), solo_backend, "slot engine loaded on another backend");
        assert!(eng.supports_multi_slot(), "multi-slot should be supported");
        let mut last = prompts.len() - 1;
        let mut slots = Vec::new();
        for (i, p) in prompts[..last].iter().enumerate() {
            match eng.open_slot(mk(p)) {
                Ok(s) => slots.push(s),
                // No device memory for another sequence (large models): fewer slots, the last one opened mid-decode.
                Err(super::EngineError::SlotsBusy) if i >= 2 => {
                    eprintln!("{i} slots fit");
                    last = i - 1;
                    let s = slots.pop().unwrap();
                    eng.close_slot(s);
                    break;
                }
                Err(e) => panic!("slot {i}: {e}"),
            }
        }
        let mut order: Vec<usize> = (0..last).collect();
        let mut done: Vec<Option<Vec<u32>>> = vec![None; prompts.len()];
        let mut steps = 0;
        while !slots.is_empty() {
            let fin = eng.step_slots(&mut slots, |_, _, _| true).unwrap();
            steps += 1;
            if steps == 6 {
                slots.push(eng.open_slot(mk(&prompts[last])).unwrap());
                order.push(last);
                continue;
            }
            for i in (0..fin.len()).rev() {
                if fin[i] {
                    let id = order.remove(i);
                    let r = eng.close_slot(slots.remove(i));
                    done[id] = Some(r.tokens);
                }
            }
        }
        for (i, w) in want.iter().enumerate().take(last + 1) {
            assert_eq!(done[i].as_ref().unwrap(), w, "slot {i} differs from solo generate");
        }
    }

    /// Aggregate decode throughput of N concurrent hybrid slots (manual benchmark).
    #[test]
    #[ignore = "benchmark"]
    fn hybrid_multi_slot_throughput() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
        use crate::sampler::SamplerParams;
        let home = std::env::var("HOME").unwrap_or_default();
        let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/Qwen3.5-4B-Q4_K_M.gguf"));
        let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
            BackendKind::Hip
        } else {
            BackendKind::Vulkan
        };
        let mut eng = NativeEngine::load(
            &model,
            EngineOptions {
                backend,
                max_ctx: 2048,
                kv_pages: 512,
            },
        )
        .unwrap();
        // OCAK_TEST_SLOTS=4 (or 1,4,8) picks the slot counts; default 1, 2, 4, 8.
        let counts: Vec<usize> = std::env::var("OCAK_TEST_SLOTS")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![1, 2, 4, 8]);
        for n in counts {
            let mut slots: Vec<_> = (0..n)
                .map(|i| {
                    eng.open_slot(GenRequest {
                        prompt: format!("Story number {i}: once upon a time").into(),
                        parse_special: false,
                        max_tokens: 96,
                        sampler: SamplerParams {
                            temperature: 0.0,
                            ..Default::default()
                        },
                        stop: Vec::new(),
                        json_mode: false,
                        json_schema: None,
                        logprobs: None,
                        thinking: None,
                        images: Vec::new(),
                    })
                    .unwrap()
                })
                .collect();
            let t = std::time::Instant::now();
            let mut total = 0usize;
            while !slots.is_empty() {
                let fin = eng.step_slots(&mut slots, |_, _, _| true).unwrap();
                for i in (0..fin.len()).rev() {
                    if fin[i] {
                        total += eng.close_slot(slots.remove(i)).tokens.len();
                    }
                }
            }
            eprintln!("slots={n}: {:.1} tok/s aggregate", total as f64 / t.elapsed().as_secs_f64());
        }
    }

    /// Prints the derived expert-offload count for the local MoE models (no GPU needed).
    #[test]
    #[ignore = "manual: needs MoE models in ~/models"]
    fn n_cpu_moe_derivation_report() {
        use super::{choose_n_cpu_moe, vram_total_free, BackendKind};
        let home = std::env::var("HOME").unwrap_or_default();
        for m in ["Xing4.0-29B-A4B-IQ3_XXS", "Xing4.0-29B-A4B-IQ3_M", "Inkling-2-Mini-UD-Q4_K_XL"] {
            let p = format!("{home}/models/{m}.gguf");
            let Ok(g) = ocak_gguf::GgufFile::open(&p) else { continue };
            let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
            let free = vram_total_free();
            eprintln!(
                "{m}: free {:?} MiB -> {} (default {})",
                free.map(|f| f >> 20),
                choose_n_cpu_moe(&g, &cfg.arch, BackendKind::Hip, free, false),
                choose_n_cpu_moe(&g, &cfg.arch, BackendKind::Hip, None, false)
            );
            for gib in [8u64, 10, 11, 16, 20, 24] {
                eprintln!(
                    "  with {gib} GiB free -> {}",
                    choose_n_cpu_moe(&g, &cfg.arch, BackendKind::Hip, Some(gib << 30), false)
                );
            }
        }
    }
}
