use crate::config::{BothWays, ModelConfig};
use crate::cpu_exec::CpuExec;
use crate::decision::Decision;
use crate::exec::{EngineError, Executor, Out, SlotStep, NO_TOKEN};
#[cfg(feature = "hip")]
use crate::hip_exec::HipExec;
use crate::linear_snaps::{extra_snaps, LinearSnaps};
use crate::lookup::{Lookup, LookupGate};
use crate::sampler::{argmax_f32, Sampler, SamplerParams};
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

mod canvas;
mod drafts;
mod generate;
mod images;
mod json;
mod kv_file;
pub mod live;
mod memory;
mod prefix;
mod seq_file;
mod slots;

use drafts::{draft_tokens_per_step, load_draft_model, load_foreign_mtp, mtp_drafts};
use generate::{token_logprob, SoloState, LOOKUP_MAX_DRAFTS, LOOKUP_MAX_DRAFTS_ADAPTIVE, MAX_VERIFY_SPAN, SHORT_DFLASH_DRAFTS};
pub use images::{audio_pad_token, image_pad_token};
use images::{images_end, inside_image, ImageSpan};
use json::Gate;
#[cfg(any(test, feature = "vulkan"))]
pub(crate) use memory::kv_budget_margin;
use memory::placement_free_vram;
#[cfg(test)]
use memory::{cap_kv_pages_for_vulkan, choose_n_cpu_moe, kv_page_bytes, vram_total_free, VK_MAX_KV_BYTES};
pub(crate) use memory::{effective_backend, load_free_vram, model_weight_file_bytes, plan_memory, MemPlan};
#[cfg(feature = "hip")]
use memory::{vram_free_bytes, HIP_MTP_MARGIN};
pub(crate) use prefix::RecSnapCache;
#[cfg(test)]
use prefix::{copy_slot_to_host, evaluated_history, parked_lru_index, slot_park_match, vacant_park_id};
use prefix::{
    end_snap_arch, end_snap_holds, park_max, rec_budget_bytes, rec_every_tokens, rec_min_tokens, slot_prefix_enabled, slot_turn_snap,
    turn_snap_arch, ParkedSeq,
};
#[cfg(test)]
use slots::invalidate_interleaved;
#[cfg(feature = "vulkan")]
pub(crate) use slots::slot_mtp_enabled;
pub use slots::{ActiveSlot, PendingSlot};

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

/// What to make an embedding of.
#[derive(Debug, Clone, PartialEq)]
pub enum EmbedInput {
    Text(String),
    /// The model's own token ids, run as they are: no BOS, EOS or other mark is added.
    Tokens(Vec<u32>),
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
    /// The reply must be a tool call, after any reasoning. Goes before `json_mode`; models that write a canvas ignore it.
    pub forced_call: Option<std::sync::Arc<ocak_tok::ForcedCall>>,
    /// `Some(k)`: record the log-probability of every generated token and its `k` most likely
    /// alternatives (OpenAI `logprobs` / `top_logprobs`).
    pub logprobs: Option<usize>,
    pub thinking: Option<ThinkingCfg>,
    /// Vision-encoder outputs, one per `<|image_pad|>` marker in the prompt (in order). The marker expands to
    /// one KV slot per image token. Image requests skip prefix-cache reuse, speculation and batching.
    pub images: Vec<std::sync::Arc<crate::vision::VisionEmbeds>>,
    /// Gets every token of the reply with the hidden state behind it (after the last norm), as MiniCPM-o's speech output
    /// needs them. A token's comes when the token after it is computed, so a reply cut off by its length lacks the last.
    /// Such a request runs alone and without drafts.
    pub hiddens: Option<std::sync::mpsc::Sender<(u32, Vec<f32>)>>,
    /// The tokens that open and close a tool call: their text gets `ocak_tok::tokenizer::CALL_MARK` in front, which tells a
    /// call from the same text in ordinary tokens.
    pub call_tokens: Option<[u32; 2]>,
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

/// Engines made so far: the upper half of `NativeEngine::pager_epoch`, which so is never the same in two of them.
static ENGINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct NativeEngine {
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    /// The text embedding is the last token's hidden state, not the mean (`pooling_type` 3).
    last_token_embeddings: bool,
    /// A reranker's prompt with `{query}` and `{document}`, and its `[label][n_embd]` classifier.
    rerank: Option<(String, Vec<f32>)>,
    /// How a decision model is asked, or why this one cannot be.
    decision: Result<std::sync::Arc<Decision>, String>,
    /// The next prompt's logits are kept here (`prompt_logits`).
    kept_logits: Option<Vec<f32>>,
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
    /// Qwen4: states from further back in the live sequence (`OCAK_LINEAR_SNAPS`). They hold for the working caches only:
    /// a parked sequence and one that moves to a slot take theirs along.
    linear_snaps: LinearSnaps,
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
    /// Incremental prompt-lookup index over the conversation and prepared prompt sources.
    lookup: Lookup,
    /// Which prompt-lookup drafts are worth a verify on this model.
    lookup_gates: [LookupGate; 2],
    /// Times the drafts of a model that drafts for itself (`Executor::self_draft`).
    self_gate: crate::draft_gate::DraftGate,
    /// Whether drafts pay off with that many slots in a step.
    #[cfg(feature = "vulkan")]
    slot_gate: slots::SlotGate,
    /// Drafted tokens per verify whose state is reserved (speculative decoding limit).
    verify_cap: usize,
    max_ctx: usize,
    backend_name: String,
    kv_format: &'static str,
    vram_bytes: u64,
    kv_cache_path: Option<PathBuf>,
    /// The file at `kv_cache_path` was read or, for a saved conversation, is no longer waited for: it is resumed or unusable.
    kv_cache_loaded: bool,
    /// The disk KV cache, read once and kept resident so every request can restore its own prefix.
    kv_file: Option<KvFileCache>,
    /// The conversation read back from the disk (`restore_sequence`): its tokens and those its snapshot covers. Unloading
    /// does not write the same one again.
    seq_on_disk: Option<(Vec<u32>, usize)>,
    /// The saved conversation could not be read back: its length is no reason to keep it.
    seq_damaged: bool,
    model_path: PathBuf,
    model_len: u64,
    /// When the model file was last changed, as it was loaded.
    model_time: Option<std::time::SystemTime>,
    /// Which RoPE frequency-factor tensor the model runs with (its data offset; Phi-3 LongRoPE picks the short or the
    /// long set from the context size), so cached K rotated with one set is never restored under the other.
    rope_factors: Option<u64>,
}

impl NativeEngine {
    pub fn load(path: impl AsRef<Path>, opts: EngineOptions) -> Result<Self, EngineError> {
        Self::load_with(path, opts, DraftChoice::FromEnv, false)
    }

    /// Like `load`, with an explicit draft-model choice (per-model presets).
    pub fn load_with_draft(path: impl AsRef<Path>, opts: EngineOptions, draft: DraftChoice) -> Result<Self, EngineError> {
        Self::load_with(path, opts, draft, false)
    }

    /// `is_draft`: the model drafts for another one.
    fn load_with(path: impl AsRef<Path>, opts: EngineOptions, draft_choice: DraftChoice, is_draft: bool) -> Result<Self, EngineError> {
        let model_path = std::fs::canonicalize(path.as_ref()).unwrap_or_else(|_| path.as_ref().to_path_buf());
        // Read first: a file replaced after this must not pass for the one that was loaded.
        let model_time = std::fs::metadata(&model_path).and_then(|m| m.modified()).ok();
        let mut gf = GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?;
        if gf
            .arch_u64("rope.scaling.original_context_length")
            .is_some_and(|orig| opts.max_ctx as u64 > orig)
        {
            gf.select_longrope();
        }
        let g = Arc::new(gf);
        let split_file = g.get_str("ocak.experts_sidecar").is_some();
        let split_unsupported = || {
            EngineError::Unsupported(
                "this file holds a model without its experts (made by `ocak split-experts`), which runs for NemoChonk and gpt-oss on \
                 Vulkan only; `ocak split-experts --restore` puts the whole model back together"
                    .into(),
            )
        };
        if split_file && !g.get_str("general.architecture").is_some_and(crate::config::runs_split_arch) {
            return Err(split_unsupported());
        }
        let cfg = ModelConfig::from_gguf(&g)?;
        let mut opts = opts;
        opts.backend = effective_backend(&g, &cfg, opts.backend, true);
        if split_file && opts.backend != BackendKind::Vulkan {
            return Err(split_unsupported());
        }
        let _readers = (opts.backend == BackendKind::Vulkan).then(ocak_gguf::coldread::keep_readers);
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
        // Also selects this model's card again when the draft model picked one of `--gpus` for itself.
        #[cfg(feature = "vulkan")]
        let split = crate::split::plan(&g, &cfg, opts.backend, opts.max_ctx, opts.kv_pages, is_draft)?;
        let prompt_lookup_on = std::env::var("OCAK_PROMPT_LOOKUP").map(|v| v != "0").unwrap_or(true);
        let draft_cap = if draft.is_some() {
            match &draft_choice {
                DraftChoice::Model { tokens: Some(t), .. } => (*t).clamp(1, 12),
                _ => draft_tokens_per_step(),
            }
        } else if !cfg.is_hybrid && matches!(opts.backend, BackendKind::Vulkan | BackendKind::CpuAvx2) && prompt_lookup_on {
            LOOKUP_MAX_DRAFTS_ADAPTIVE
        } else {
            LOOKUP_MAX_DRAFTS
        };
        // The executor sizes its verify buffers at construction: give it room for the drafts.
        #[cfg(feature = "vulkan")]
        let draft_gpu = crate::draft_gpu(split.as_ref().map(|s| s.last_card())).map_err(EngineError::Backend)?;
        #[cfg(feature = "vulkan")]
        let can_dflash = draft.is_none() && crate::drafter::supported(&cfg, opts.backend);
        #[cfg(feature = "vulkan")]
        let has_dflash = can_dflash && crate::dflash::has_dflash_for(&model_path);
        #[cfg(feature = "vulkan")]
        if can_dflash && !has_dflash {
            crate::drafter::note_missing(&cfg);
        }
        #[cfg(not(feature = "vulkan"))]
        let has_dflash = false;
        #[cfg(feature = "vulkan")]
        let self_drafts = match opts.backend {
            BackendKind::Vulkan if split.is_none() => crate::vk_exec::mask_drafts(&cfg).max(crate::self_spec::draft_count(&cfg, false)),
            BackendKind::CpuAvx2 => crate::self_spec::draft_count(&cfg, true),
            _ => 0,
        };
        #[cfg(not(feature = "vulkan"))]
        let self_drafts = match opts.backend {
            BackendKind::CpuAvx2 => crate::self_spec::draft_count(&cfg, true),
            _ => 0,
        };
        let mut draft_cap = draft_cap;
        crate::exec::set_max_verify(if draft.is_some() {
            draft_cap + 1
        } else if has_dflash {
            if cfg.is_hybrid {
                SHORT_DFLASH_DRAFTS + 1
            } else {
                MAX_VERIFY_SPAN
            }
        } else if self_drafts > 0 {
            self_drafts + 1
        } else if !cfg.is_hybrid && matches!(opts.backend, BackendKind::Vulkan | BackendKind::CpuAvx2) && prompt_lookup_on {
            LOOKUP_MAX_DRAFTS_ADAPTIVE + 1
        } else {
            0
        });
        #[cfg(feature = "vulkan")]
        let split_mem = split.as_ref().map(|s| s.mem.clone());
        #[cfg(not(feature = "vulkan"))]
        let split_mem: Option<MemPlan> = None;
        let mem = match split_mem {
            Some(m) => m,
            None => plan_memory(
                &g,
                &cfg,
                opts.backend,
                opts.max_ctx,
                opts.kv_pages,
                placement_free_vram(opts.backend),
                memory::selected_gpu_info(),
                true,
            )?,
        };
        let MemPlan {
            n_cpu_moe,
            hip_kv_mode,
            swa_plan,
            n_pages,
            max_ctx,
            kv_format,
            kv_bytes,
            ..
        } = mem;
        let vram_bytes = memory::model_weight_file_bytes(&g) + kv_bytes + 32 * 1024 * 1024;
        // Phi-3 LongRoPE: the factor set follows the context actually used (the clamps above may have shrunk the
        // requested one below the original training context).
        let mut g = g;
        if let Some(orig) = g.arch_u64("rope.scaling.original_context_length") {
            match Arc::get_mut(&mut g) {
                Some(gm) => gm.set_longrope(max_ctx as u64 > orig),
                None => eprintln!("ocak: LongRoPE factors kept for the requested context (model file shared)"),
            }
        }
        let mut exec: Box<dyn Executor> = if crate::nemotron_h_exec::is_nemotron_h(&cfg.arch) {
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
                BackendKind::Vulkan => match split {
                    Some(plan) => Box::new(crate::split::SplitExec::qwen4(&g, max_ctx, plan)?),
                    None => Box::new(crate::qwen4_vk::Qwen4VkExec::new(Arc::clone(&g), max_ctx)?),
                },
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
                BackendKind::Vulkan => match split {
                    Some(plan) => Box::new(crate::split::SplitExec::new(&g, &cfg, plan)?),
                    None => Box::new(VkExec::new(Arc::clone(&g), cfg.clone(), n_pages, n_cpu_moe, swa_plan.clone())?),
                },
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
        let mtp_off = std::env::var_os("OCAK_DISABLE_MTP").is_some();
        let mut mtp = if matches!(opts.backend, BackendKind::Vulkan | BackendKind::Hip) {
            match crate::mtp::MtpDrafter::try_load(Arc::clone(&g), cfg.clone(), max_ctx) {
                // A mixture-of-experts head runs on Vulkan only, and a DFlash drafter drafts more tokens.
                Ok(m) => m.filter(|m| !m.is_moe() || (matches!(opts.backend, BackendKind::Vulkan) && !has_dflash && !mtp_off)),
                Err(e) => {
                    eprintln!("ocak: MTP head not used: {e}");
                    None
                }
            }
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
            if let Err(e) = m.attach_gpu(ctx, hb, hty, hk, hm, n_cpu_moe > 0) {
                if m.is_moe() {
                    eprintln!("ocak: MTP disabled: head could not be placed on the GPU ({e})");
                    mtp = None;
                } else {
                    eprintln!("ocak: MTP head could not be placed on the GPU ({e}); drafting on CPU");
                }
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
            // Copied passages are drafted by prompt lookup next to such a head.
            let copies = prompt_lookup_on && mtp.as_ref().is_some_and(|m| m.is_moe());
            verify_cap = exec.reserve_verify_state(if copies { want.max(LOOKUP_MAX_DRAFTS) } else { want });
            if verify_cap == 0 {
                eprintln!("ocak: MTP disabled: no VRAM left for its verify state");
                mtp = None;
            }
        }
        if mtp.is_none() && !exec.native_mtp() {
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
            let want = mtp_drafts(exec.max_verify_drafts());
            let copies = prompt_lookup_on && exec.copies_beside_self_drafts();
            verify_cap = exec.reserve_verify_state(if copies { want.max(LOOKUP_MAX_DRAFTS) } else { want });
            if verify_cap == 0 {
                eprintln!("ocak: MTP disabled: no room for its verify state");
                native_mtp = false;
            }
        }
        #[cfg(feature = "vulkan")]
        let dflash = if mtp.is_none() && !native_mtp && draft.is_none() && has_dflash {
            exec.dflash_gpu_shared().and_then(|shared| {
                let mut df =
                    crate::dflash::DFlashDrafter::try_load(&model_path, cfg.n_embd, cfg.n_vocab, cfg.n_layer, shared, draft_gpu.as_ref())?;
                if cfg.is_hybrid || (n_cpu_moe == 0 && !exec.cpu_share()) {
                    df.short_drafts(SHORT_DFLASH_DRAFTS);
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
        let extra_snaps_ok = linear_export && cfg.arch == "qwen4exp" && std::env::var("OCAK_NO_LINEAR_SNAP").is_err();
        let rec_budget = rec_budget_bytes();
        let rerank = match (g.tensor("cls.output.weight"), g.get_str("tokenizer.chat_template.rerank")) {
            (Some(t), Some(prompt)) if t.ne[0] == cfg.n_embd as u64 => {
                let w = g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))?;
                Some((prompt.to_string(), w))
            }
            _ => None,
        };
        let decision = match Decision::from_gguf(&g, &tokenizer) {
            Ok(Some(d)) => Ok(std::sync::Arc::new(d)),
            Ok(None) => Err("this is no decision model".to_string()),
            Err(e) => Err(e.to_string()),
        };
        Ok(Self {
            cfg,
            tokenizer,
            last_token_embeddings: g.arch_u64("pooling_type") == Some(3),
            rerank,
            decision,
            kept_logits: None,
            exec,
            mtp,
            native_mtp,
            pager: RadixPager::new(n_pages),
            pager_epoch: ENGINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) << 32,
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
            linear_snaps: LinearSnaps::new(if extra_snaps_ok { extra_snaps() } else { 0 }),
            linear_export,
            parked: Vec::new(),
            park_next: 0,
            park_clock: 0,
            verify_stop_rollbacks: 0,
            verify_cap,
            prompt_lookup: std::env::var("OCAK_PROMPT_LOOKUP").map(|v| v != "0").unwrap_or(true),
            lookup: Lookup::default(),
            lookup_gates: Default::default(),
            self_gate: Default::default(),
            #[cfg(feature = "vulkan")]
            slot_gate: Default::default(),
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
                .map(|s| kv_file::path_for(Path::new(&s), &model_path)),
            kv_cache_loaded: false,
            kv_file: None,
            seq_on_disk: None,
            seq_damaged: false,
            model_len: g.file_len(),
            model_time,
            rope_factors: g.tensor("rope_freqs.weight").map(|t| t.offset),
            model_path,
        })
    }

    /// Enables or disables prompt-lookup speculative decoding (on by default).
    pub fn set_prompt_lookup(&mut self, on: bool) {
        self.prompt_lookup = on;
    }
    /// Shortest prompt (tokens) that gets recurrent-state snapshots on hybrid models.
    pub fn set_rec_snap_min(&mut self, tokens: usize) {
        self.rec_min = tokens;
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() || self.native_mtp
    }
    /// Overrides `OCAK_KV_CACHE_FILE` (disk-backed prefix cache) for this engine; `{model}` in it stands for the model too.
    pub fn set_kv_cache_file(&mut self, path: Option<PathBuf>) {
        self.kv_cache_path = path.map(|p| kv_file::path_for(&p, &self.model_path));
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
        let lookup = (self.prompt_lookup || self.exec.self_drafts() > 0) && self.verify_cap > 0 && req.images.is_empty();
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

    /// The tokens that open and close a reasoning block: `<think>`, Gemma 4's thinking channel, Mistral's `[THINK]`, or
    /// gpt-oss's `analysis` channel, whose close also opens the `final` one for the answer.
    fn think_tokens(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        const TAGS: [(&[&str], &[&str]); 4] = [
            (&["<think>"], &["</think>"]),
            (&["<|channel>"], &["<channel|>"]),
            (&["[THINK]"], &["[/THINK]"]),
            (
                &["<|channel|>", "analysis", "<|message|>"],
                &["<|end|>", "<|start|>", "assistant", "<|channel|>", "final", "<|message|>"],
            ),
        ];
        let ids = |tag: &[&str]| tag.iter().map(|t| self.tokenizer.token_id(t)).collect::<Option<Vec<_>>>();
        TAGS.iter().find_map(|(open, close)| Some((ids(open)?, ids(close)?)))
    }

    /// The reasoning limit of a request. Models with `<think>` or `[THINK]` that are cut in the middle of a sentence often
    /// go on thinking in the answer and write the closing tag again, so the cut gets an ending of its own.
    fn think_governor(&self, cfg: &ThinkingCfg, in_think: bool) -> Option<ThinkingGovernor> {
        let (open, close) = self.think_tokens()?;
        let tagged = ["</think>", "[/THINK]"]
            .iter()
            .any(|t| self.tokenizer.token_id(t) == Some(close[0]));
        let mut gov = ThinkingGovernor::new(open, close, cfg.max_tokens);
        if tagged {
            let ids = |t: &str| self.tokenizer.encode(t, false, false);
            let before = [ids("\n\nI have to give the answer now.\n"), ids("\n")];
            let before = before.into_iter().find(|b| b.len() < cfg.max_tokens).unwrap_or_default();
            gov = gov.with_ending(&before, &ids("\n\n"));
        }
        Some(gov.starting_in_thinking(in_think))
    }

    /// Whether the prompt ends inside an open reasoning block (opened by the chat template for
    /// the model to continue), i.e. its last opening token comes after its last closing one.
    fn prompt_in_think(&self, tokens: &[u32]) -> bool {
        let Some((open, close)) = self.think_tokens() else {
            return false;
        };
        let last_open = tokens.windows(open.len()).rposition(|w| w == open);
        let last_close = tokens.iter().rposition(|&t| t == close[0]);
        last_open.is_some() && last_open > last_close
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
        self.linear_snaps.clear();
        for p in std::mem::take(&mut self.parked) {
            self.exec.drop_parked(p.id);
        }
        self.pager_epoch = self.pager_epoch.wrapping_add(1);
        self.kv_cache_loaded = false;
        self.kv_file = None;
        self.seq_on_disk = None;
        self.seq_damaged = false;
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

    /// Adapts elastic L2 RAM and L1 VRAM expert caches to current host/GPU memory pressure.
    pub fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        self.exec.adapt_memory_pressure()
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
        self.linear_snaps.clear();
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

    /// Evaluates `tokens` from scratch and calls `f(pos, logits)` for every `pos` in `emit_from..tokens.len()`: the
    /// prediction for `tokens[pos + 1]`. The tokens before `emit_from` run without the LM head. At prefill speed on the
    /// dense, hybrid and MoE models of `VkExec`; elsewhere one token at a time.
    pub fn eval_all_logits(&mut self, tokens: &[u32], emit_from: usize, f: &mut dyn FnMut(usize, &[f32])) -> Result<(), EngineError> {
        let (context, scored) = tokens.split_at(emit_from.min(tokens.len()));
        self.scratch_eval(|e| {
            e.exec.reset_recurrent()?;
            let _ = e.exec.set_rope_delta(0);
            let pages = e.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
            let out = Out {
                logits: false,
                hidden: false,
            };
            let r = e
                .exec
                .forward_batch(context, 0, &pages, out)
                .and_then(|()| e.exec.forward_batch_logits(scored, context.len(), &pages, f));
            e.pager.release(&pages);
            r
        })
    }

    /// L2-normalized embedding of `input`, plus the number of tokens it ran: the last token's hidden state for models
    /// made for that (`pooling_type` 3, such as Qwen3-Embedding), else the mean over all tokens.
    pub fn embed(&mut self, input: &EmbedInput) -> Result<(Vec<f32>, usize), EngineError> {
        let tokens = match input {
            EmbedInput::Text(t) => self.embed_tokens(t),
            EmbedInput::Tokens(t) => self.tokenizer.cut_tokens(t, self.max_ctx),
        };
        self.scratch_eval(|e| e.embed_inner(&tokens))
    }

    /// How well a document answers a query, 0 to 1 (Qwen3-Reranker: the probability of its first label, "yes"), and the
    /// number of tokens read. The end of a document that does not fit the context is left out.
    pub fn score_document(&mut self, query: &str, document: &str) -> Result<(f32, usize), EngineError> {
        let Some((prompt, _)) = &self.rerank else {
            return Err(EngineError::Unsupported("this model cannot score documents".into()));
        };
        let (max, mut doc) = (self.max_ctx, document);
        let tokens = loop {
            let text = fill_rerank_prompt(prompt, query, doc);
            let tokens = self.tokenizer.encode(&text, true, true);
            if tokens.len() <= max {
                break tokens;
            }
            if doc.is_empty() {
                return Err(EngineError::Unsupported("the query is longer than the context".into()));
            }
            let mut keep = (doc.len() as f64 * (max as f64 / tokens.len() as f64) * 0.95) as usize;
            while !doc.is_char_boundary(keep) {
                keep -= 1;
            }
            doc = &doc[..keep];
        };
        let hidden = self.scratch_eval(|e| e.last_hidden(&tokens))?;
        let labels = self.rerank.iter().flat_map(|(_, w)| w.chunks_exact(hidden.len()));
        let logits: Vec<f32> = labels.map(|w| w.iter().zip(&hidden).map(|(w, h)| w * h).sum()).collect();
        let first = logits.first().copied().unwrap_or(0.0);
        let score = if logits.len() < 2 {
            1.0 / (1.0 + (-first).exp())
        } else {
            1.0 / logits.iter().map(|l| (l - first).exp()).sum::<f32>()
        };
        Ok((score, tokens.len()))
    }

    /// Answers the questions of a `/v1/systemone` request, by question, and the number of prompt tokens. `None` when
    /// `stop` said so.
    pub fn decide(&mut self, body: &serde_json::Value, stop: &dyn Fn() -> bool) -> Result<Option<(serde_json::Value, usize)>, EngineError> {
        let d = self.decision.clone().map_err(EngineError::Unsupported)?;
        let request = d.parse(body)?;
        let (mut answers, mut n) = (serde_json::Map::new(), 0);
        for i in 0..request.len() {
            let mut scores = Vec::new();
            for p in d.prompts(&self.tokenizer, &request, i)? {
                if stop() {
                    return Ok(None);
                }
                n += p.tokens.len();
                scores.push(p.scores(&self.prompt_logits(&p.tokens)?));
            }
            answers.extend([d.answer(&request, i, &scores)?]);
        }
        Ok(Some((answers.into(), n)))
    }

    /// The logits after a prompt that is only read. Causal models take the start of the prompt from the prefix cache.
    fn prompt_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.check_tokens(tokens)?;
        let both_ways = self.cfg.both_ways != BothWays::No;
        let most = if both_ways {
            self.exec.both_ways_max().min(self.max_ctx)
        } else {
            self.max_ctx - 1
        };
        if tokens.is_empty() || tokens.len() > most {
            return Err(EngineError::Context(format!(
                "the prompt has {} tokens, and this model can read {most} at once here",
                tokens.len()
            )));
        }
        if both_ways {
            let logits = self.scratch_eval(|e| {
                e.exec.reset_recurrent()?;
                let _ = e.exec.set_rope_delta(0);
                let pages = e.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
                let out = Out {
                    logits: true,
                    hidden: false,
                };
                let res = e.exec.forward_both_ways(tokens, &pages, out);
                e.pager.release(&pages);
                res.map(|()| e.exec.logits().to_vec())
            })?;
            return Ok(logits);
        }
        let req = GenRequest {
            prompt: "".into(),
            parse_special: false,
            max_tokens: 1,
            sampler: SamplerParams::greedy(),
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
        };
        let _ = self.exec.set_rope_delta(0);
        self.kept_logits = Some(Vec::new());
        let r = self.generate_impl(&req, Some(tokens), |_, _, _| true, None);
        let logits = self.kept_logits.take().unwrap_or_default();
        r?;
        Ok(logits)
    }

    fn last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.check_tokens(tokens)?;
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0);
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let out = Out {
            logits: false,
            hidden: true,
        };
        let res = self.exec.forward_batch(tokens, 0, &pages, out).map(|_| self.exec.hidden().to_vec());
        self.pager.release(&pages);
        res
    }

    /// The tokens `embed` runs for a text. A text over the context is cut, but keeps its EOS token.
    fn embed_tokens(&self, text: &str) -> Vec<u32> {
        let eos = self.tokenizer.eos().filter(|_| self.tokenizer.add_eos());
        // Some model cards say to write the EOS token into the text.
        let text = match eos.and_then(|t| self.tokenizer.token_text(t)) {
            Some(t) if !t.is_empty() => text.strip_suffix(t).unwrap_or(text),
            _ => text,
        };
        let mut tokens = self.tokenizer.encode(text, true, false);
        tokens.truncate(self.max_ctx - usize::from(eos.is_some()));
        tokens.extend(eos);
        if tokens.is_empty() {
            tokens.push(self.tokenizer.bos().unwrap_or(0));
        }
        tokens
    }

    fn embed_inner(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize), EngineError> {
        const ROWS: usize = 512;
        self.check_tokens(tokens)?;
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let out = Out {
            logits: false,
            hidden: true,
        };
        let mut sum = vec![0f32; self.cfg.n_embd];
        let mut add = |row: &[f32]| sum.iter_mut().zip(row).for_each(|(s, h)| *s += h);
        let exec = &mut self.exec;
        let mut run = || -> Result<(), EngineError> {
            if self.last_token_embeddings {
                exec.forward_batch(tokens, 0, &pages, out)?;
                add(exec.hidden());
            } else if exec.collects_hiddens() {
                for (i, chunk) in tokens.chunks(ROWS).enumerate() {
                    let rows = exec.forward_batch_collect_hiddens(chunk, i * ROWS, &pages, out)?;
                    rows.iter().for_each(|r| add(r));
                }
            } else {
                for (pos, &tok) in tokens.iter().enumerate() {
                    exec.forward(tok, pos, &pages, out)?;
                    add(exec.hidden());
                }
            }
            Ok(())
        };
        let res = run();
        self.pager.release(&pages);
        res?;
        normalize(&mut sum);
        Ok((sum, tokens.len()))
    }
}

/// Puts the texts into a reranker's prompt. Special tokens inside them stay plain text.
fn fill_rerank_prompt(prompt: &str, query: &str, document: &str) -> String {
    let mut out = String::with_capacity(prompt.len() + query.len() + document.len());
    let mut rest = prompt;
    while let Some(at) = rest.find('{') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let (mark, text) = if rest.starts_with("{query}") {
            ("{query}", query)
        } else if rest.starts_with("{document}") {
            ("{document}", document)
        } else {
            ("{", "{")
        };
        if mark == "{" {
            out.push('{');
        } else {
            out.push_str(&ocak_tok::template::literal(text));
        }
        rest = &rest[mark.len()..];
    }
    out + rest
}

/// Scales `v` to length 1.
pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= norm);
}

#[cfg(test)]
mod image_tests;
#[cfg(test)]
mod tests;
