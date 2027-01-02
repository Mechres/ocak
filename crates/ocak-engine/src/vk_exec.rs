use crate::canvas::{CanvasGuess, CanvasStep};
use crate::config::{BothWays, LayerKind, ModelConfig, PrismHadamardConfig};
use crate::exec::{EngineError, Executor, Out, SlotRows, SlotStep};
use crate::expert_cache::copy_experts_first;
use crate::fit::{CpuSplit, Rates};
use crate::split::{Part, Table};
use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{Buffer, Recorder, VkContext, WType};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

mod canvas;
mod kv;
mod layers;
mod load;
mod lora;
mod moe;

use canvas::Canvas;
use kv::{dequant_kv_row, quant_kv_row};
use layers::pre_norm;
#[cfg(test)]
#[cfg(test)]
use load::fit_prefill_batch;
use load::{qk_norm_dims, upload_f32, upload_weight};
use lora::MaskLora;

/// How much of the model's last layer FFN a batched forward computes. Only the rows that are
/// read afterwards matter: the output norm reads just the last row (logits / hidden of the final
/// token), and nothing reads a non-final prefill chunk's output at all.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LastFfn {
    /// Every row (hidden states of all rows are collected, or a verify pass needs them).
    All,
    /// Only the chunk's last row.
    LastRow,
    /// None: the chunk's output is not read (non-final prefill chunk).
    Skip,
}

/// One row of a batched forward that holds a decode step of several sequences (Gemma 4 slots):
/// the row's KV position, its page table's offset in the packed tables, and its RoPE position.
#[derive(Clone, Copy)]
struct SlotRow {
    pos: u32,
    pt_off: u64,
    rope_pos: u32,
}

/// Largest prefill chunk (tokens per batched forward). 512 halves the dispatch count of a long
/// prompt and keeps small matrices (k/v projections: m = 256-1024) from leaving most of the GPU
/// idle (+3-8% prefill on 2-9B models), but its activation buffers cost ~0.3-0.6 MB per token,
/// so models that fill more than half of VRAM keep 256.
const PREFILL_BATCH: usize = 512;
const PREFILL_BATCH_TIGHT: usize = 256;
/// Largest prefill batch of MoE models: each expert gets few rows of a batch, and layers with host-resident experts copy
/// all of them to VRAM once per batch. RX 6700 XT, 2.5K-token prompts, 256 -> 1024 -> 2048: Qwen3-30B-A3B 397 -> 963 ->
/// 1173 tok/s, MiniCPM5-15B-A2.5B 1764 -> 2336 -> 2418. Dense models gain nothing.
pub(crate) const PREFILL_BATCH_MOE: usize = 2048;
/// The same with experts on disk, where every batch reads nearly the whole file once: gpt-oss-20b with split files on an RX
/// 6700 XT, a 3.6K-token prompt from a 2.5 GB/s SSD: 400 -> 862 tok/s.
pub(crate) const PREFILL_BATCH_DISK: usize = 4096;
/// Longest prompt of a model that reads it both ways, VRAM permitting.
const PREFILL_BATCH_BOTH_WAYS: usize = 4096;
/// VRAM left free next to the batch buffers of a MoE model.
const PREFILL_BATCH_MARGIN: u64 = 384 << 20;
/// Most layers recorded per queue submit during batched prefill; `SubmitPacer` lowers it as the context grows.
const LAYERS_PER_SUBMIT: usize = 8;
/// Prefill chunk used when some layer weight format has no tiled matmul kernel.
/// Max tokens in one MTP verification (current token + drafts).
const DEFAULT_MAX_VERIFY: usize = 4;

/// Speculative-verify batch capacity (drafted tokens + 1).
/// `OCAK_VK_PROF_RECORD=1`: per decode token, CPU time spent recording the command buffer versus time in the
/// submit + GPU + read-back, summed over `REC_WINDOW` tokens and printed to stderr.
static REC_NS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
const REC_WINDOW: u64 = 64;

fn rec_prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OCAK_VK_PROF_RECORD").is_some())
}

fn rec_prof_report(record: std::time::Duration, gpu: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    REC_NS[0].fetch_add(record.as_nanos() as u64, Relaxed);
    REC_NS[1].fetch_add(gpu.as_nanos() as u64, Relaxed);
    if REC_NS[2].fetch_add(1, Relaxed) + 1 == REC_WINDOW {
        let (r, g) = (REC_NS[0].swap(0, Relaxed), REC_NS[1].swap(0, Relaxed));
        REC_NS[2].store(0, Relaxed);
        let (r, g) = (r as f64 / REC_WINDOW as f64 / 1e6, g as f64 / REC_WINDOW as f64 / 1e6);
        eprintln!(
            "vk decode ms/token: record {r:.2} | submit+gpu+read {g:.2} | record is {:.0}% of {:.2}",
            100.0 * r / (r + g),
            r + g
        );
    }
}

/// The layer after which a one-token decode step submits what it has recorded so far (see `OCAK_VK_SPLIT`).
fn vk_split_layer(n_layers: usize) -> Option<usize> {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match *ENV.get_or_init(|| std::env::var("OCAK_VK_SPLIT").ok().and_then(|v| v.parse::<usize>().ok())) {
        Some(0) => None,
        Some(l) => Some(l),
        None => (n_layers >= 8).then_some(4),
    }
}

/// `OCAK_VK_AHEAD=0`: record every one-token step only once its token is known.
fn step_ahead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OCAK_VK_AHEAD").map_or(true, |v| v != "0"))
}

/// All that a one-token step's recording depends on besides the buffers.
#[derive(Clone, Copy, PartialEq, Eq)]
struct AheadKey {
    pos: usize,
    rope_pos: u32,
    vis_end: u32,
    hidden: bool,
    argmax: bool,
}

pub(crate) fn max_verify() -> usize {
    crate::exec::max_verify_override()
        .unwrap_or(DEFAULT_MAX_VERIFY)
        .max(DEFAULT_MAX_VERIFY)
}
const SLOW_PREFILL_CHUNK: usize = 16;
/// Largest logits buffer of `forward_batch_logits` (64 rows of a 262144-token vocabulary).
const BATCH_LOGITS_BYTES: usize = 64 << 20;

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

/// Most tokens a masked-diffusion model drafts for itself per step, 0 for other models.
pub(crate) fn mask_drafts(cfg: &ModelConfig) -> usize {
    let on = std::env::var("OCAK_SELF_DRAFT").map_or(true, |v| v != "0");
    // More are rarely right, and from 16 tokens on a verification would use the prompt's attention kernel, whose rounding
    // is not that of plain decoding.
    cfg.mask_drafts.filter(|_| on).map_or(0, |m| (m.block - 1).min(14))
}

/// What the last layer's tail does with the residual stream.
enum LastLayer<'a> {
    /// Add, then the output RMSNorm into this buffer (row `b` at `b * n_embd`).
    Norm(&'a Buffer),
    /// Plain residual add (no logits or hidden state needed).
    Add,
}

/// Executor state of the SWA ring pool: the plan, the lease single-sequence forwards use, and the SWA page
/// table (same layout as `pt_buf`, so a slot's table offset is the same in both).
struct VkSwa {
    plan: crate::swa_pool::SwaPlan,
    lease: usize,
    pt: Buffer,
    last: Vec<u32>,
}

#[derive(Clone)]
struct WeightBuf {
    buf: Arc<Buffer>,
    ty: WType,
    k: u32,
    m: u32,
    hadamard: bool,
    gdn_v_perm: bool,
}

enum VkMixer {
    FullAttn {
        wq: WeightBuf,
        wk: WeightBuf,
        wv: WeightBuf,
        wo: WeightBuf,
        bq: Option<Buffer>,
        bk: Option<Buffer>,
        bv: Option<Buffer>,
        bo: Option<Buffer>,
        attn_sinks: Option<Buffer>,
        q_norm: Option<Buffer>,
        k_norm: Option<Buffer>,
        gated_q: bool,
        n_head_kv: u32,
        /// Per-layer attention geometry (Gemma 4: 256- and 512-wide heads) and whether the layer writes its own KV.
        head_dim: u32,
        n_head: u32,
        n_rot: u32,
        writes_kv: bool,
        kv_layer_idx: usize,
        sliding_window: u32,
        rope_base: f32,
        use_rope_factors: bool,
        head_gate_w: Option<WeightBuf>,
        attn_gate_w: Option<WeightBuf>,
    },
    ShortConv {
        in_proj: WeightBuf,
        out_proj: WeightBuf,
        conv_w: Buffer,
        state: Buffer,
        l_cache: u32,
    },
    DeltaNet {
        wqkv: WeightBuf,
        wgate: WeightBuf,
        walpha: WeightBuf,
        wbeta: WeightBuf,
        wout: WeightBuf,
        conv_w: Buffer,
        dt_bias: Buffer,
        ssm_a: Buffer,
        ssm_norm: Buffer,
        conv_state: Buffer,
        ssm_state: Buffer,
        n_k_heads: u32,
        n_v_heads: u32,
        state_dim: u32,
        k_conv: u32,
        conv_ch: u32,
    },
}

/// Routed-experts FFN of a layer (Qwen3-MoE): the layer's `gate`/`up`/`down` are the stacked expert tensors
/// (`m` rows per expert), `router` is the `[n_expert, n_embd]` gate.
struct VkMoe {
    /// Gemma 4's extra pieces (fused gate/up experts, norms, scales); None for Qwen3-MoE / MiniCPM5 MoE.
    g4: Option<VkG4Moe>,
    router: WeightBuf,
    /// Optional router bias (`blk.{i}.ffn_gate_inp.bias`, `gpt-oss`).
    gate_inp_b: Option<Buffer>,
    /// Optional per-expert biases (`blk.{i}.ffn_{gate,up,down}_exps.bias`, `[m, n_expert]`, `gpt-oss`).
    gate_exps_b: Option<Buffer>,
    up_exps_b: Option<Buffer>,
    down_exps_b: Option<Buffer>,
    /// Optional sigmoid router selection bias (`blk.{i}.exp_probs_b.bias`, MiniCPM5 MoE).
    exp_probs_b: Option<Buffer>,
    /// Optional shared expert `[gate, up, down]` (`ffn_{gate,up,down}_shexp.weight`, MiniCPM5 / GLM-4 MoE / Qwen3.5 MoE).
    shexp: Option<[WeightBuf; 3]>,
    /// Optional scalar sigmoid gate for the shared expert (`ffn_gate_inp_shexp.weight`, Qwen3.5 MoE).
    shexp_gate_inp: Option<WeightBuf>,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    /// Expert tensors live in host-visible system memory (VRAM ran out).
    in_gtt: bool,
    /// They are read from the model file instead (`disk`); the expert buffers are empty stand-ins.
    on_disk: bool,
    /// VRAM LRU cache of this layer's experts (gate, up, down) used for decoding when they live in host memory.
    cache: Option<crate::expert_cache::ExpertCache>,
}

/// Gemma 4 routed layer: a dense MLP (the layer's `gate`/`up`/`down`) runs next to the experts.
struct VkG4Moe {
    /// Fused `[k, 2 * ff, n_expert]` gate|up experts and the `[ff, n_embd, n_expert]` down experts.
    exp_gu: WeightBuf,
    exp_down: WeightBuf,
    gu_slice: u64,
    d_slice: u64,
    /// Per-expert output scale (`ffn_down_exps.scale`).
    escale: Buffer,
    /// `ffn_gate_inp.scale / sqrt(n_embd)`: the weight of the router's input norm.
    router_w: Buffer,
    pre2: Buffer,
    post1: Buffer,
    post2: Buffer,
}

/// The FFN neurons of a dense layer whose weights stay in host memory (`OCAK_CPU_FFN`). During decode the CPU computes them
/// while the GPU computes the others; for prompts the GPU reads the same buffers.
struct CpuFfn {
    neurons: usize,
    /// gate, up, down
    w: [ocak_vk::SharedBuffer; 3],
    ty: [ocak_gguf::GgmlType; 3],
    gpu: [WeightBuf; 3],
    /// More neurons in host memory, which the GPU computes in decode as well: it reads them while the CPU works on its
    /// own. Without that the GPU idles for most of a layer and its clock drops to a fifth.
    pcie: Option<[WeightBuf; 3]>,
}

/// What GPU and CPU share for `CpuFfn`, and the CPU's scratch.
struct CpuFfnIo {
    /// FFN input, then the sequence number of the layer it belongs to.
    xn: ocak_vk::SharedBuffer,
    o: ocak_vk::SharedBuffer,
    seq: u32,
    /// The layer whose neurons the CPU still has to compute, and its input's sequence number.
    due: Option<(usize, u32)>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    pool: rayon::ThreadPool,
}

impl CpuFfn {
    fn run(&self, c: &ModelConfig, io: &mut CpuFfnIo) {
        let (ne, nf) = (c.n_embd, self.neurons);
        let CpuFfnIo {
            xn,
            o,
            gate,
            up,
            act,
            pool,
            ..
        } = io;
        let [wg, wu, wd] = &self.w;
        let [tg, tu, td] = self.ty;
        let x: &[f32] = bytemuck::cast_slice(&xn.bytes()[..ne * 4]);
        let o: &mut [f32] = bytemuck::cast_slice_mut(&mut o.bytes_mut()[..ne * 4]);
        pool.install(|| {
            ocak_cpu::gemv::gemv(tg, wg.bytes(), x, gate, ne, nf);
            ocak_cpu::gemv::gemv(tu, wu.bytes(), x, up, ne, nf);
            if c.gelu_erf {
                ocak_cpu::ops::geglu_erf(gate, up, act);
            } else if c.act_gelu {
                ocak_cpu::ops::geglu(gate, up, act);
            } else {
                ocak_cpu::ops::swiglu(gate, up, act);
            }
            ocak_cpu::gemv::gemv(td, wd.bytes(), act, o, nf, ne);
        });
    }
}

#[cfg(test)]
thread_local! {
    /// Split the FFNs of the next model loaded on this thread like this, whether it fits in VRAM or not.
    pub(crate) static TEST_CPU_SPLIT: std::cell::Cell<Option<CpuSplit>> = const { std::cell::Cell::new(None) };
}

/// An FFN matrix cut by neurons: the first ones in VRAM, then `pcie`, then `cpu` ones in host memory. Neurons are the rows
/// of gate and up, and the columns of down, whose rows are cut at block boundaries.
struct NeuronSplit {
    vram: WeightBuf,
    pcie: Option<WeightBuf>,
    cpu: WeightBuf,
    cpu_mem: ocak_vk::SharedBuffer,
}

struct VkLayer {
    cpu_ffn: Option<CpuFfn>,
    attn_norm: Buffer,
    ffn_norm: Buffer,
    post_attn_norm: Option<Buffer>,
    post_ffw_norm: Option<Buffer>,
    /// Two-stream routers (weight, bias) before the attention and before the FFN (`TwoStreams`).
    routers: Option<[(Buffer, Buffer); 2]>,
    mixer: VkMixer,
    gate: WeightBuf,
    up: WeightBuf,
    down: WeightBuf,
    moe: Option<VkMoe>,
    /// Gemma 4 per-layer embedding branch and the layer output multiplier (1.0 elsewhere).
    ple: Option<VkPle>,
    out_scale: f32,
}

/// Gemma 4 per-layer input branch: `x += post_norm(proj(gelu(inp_gate(x)) * ple))`.
struct VkPle {
    inp_gate: WeightBuf,
    proj: WeightBuf,
    post_norm: Buffer,
}

/// `OCAK_EXPERT_TRACE=<file>` (routed-experts models): appends the expert ids of every decoded token, one byte
/// each, `n_used` per MoE layer in layer order, to the file. For measuring routing skew and cache hit rates.
struct ExpertTrace {
    buf: Buffer,
    file: std::io::BufWriter<std::fs::File>,
    moe_layers: Vec<usize>,
    n_used: usize,
}

impl ExpertTrace {
    fn from_env(ctx: &Arc<VkContext>, cfg: &ModelConfig) -> Option<Self> {
        let path = std::env::var("OCAK_EXPERT_TRACE").ok().filter(|p| !p.is_empty())?;
        let m = cfg.moe.as_ref()?;
        let file = std::fs::File::create(&path).ok()?;
        let buf = ctx.create_device_buffer((cfg.n_layer * m.n_used * 4) as u64).ok()?;
        eprintln!("ocak: tracing routed experts of decoded tokens to {path}");
        Some(Self {
            buf,
            file: std::io::BufWriter::new(file),
            moe_layers: Vec::new(),
            n_used: m.n_used,
        })
    }

    fn write(&mut self, ids: &[u32], cfg: &ModelConfig) {
        use std::io::Write;
        if self.moe_layers.is_empty() {
            self.moe_layers = (0..cfg.n_layer).collect();
            eprintln!(
                "ocak: expert trace: {} layers, {} used of {} experts, 1 byte per id",
                cfg.n_layer,
                self.n_used,
                cfg.moe.as_ref().map_or(0, |m| m.n_expert)
            );
        }
        let bytes: Vec<u8> = ids.iter().map(|&i| i as u8).collect();
        let _ = self.file.write_all(&bytes).and_then(|_| self.file.flush());
    }
}

pub struct VkExec {
    /// The layers this card computes: all of them, unless the model is split over several (`split::SplitExec`).
    span: Range<usize>,
    /// The residual stream after the last of them, row by row, when another card goes on from there.
    hand_over: Vec<f32>,
    ctx: Arc<VkContext>,
    expert_trace: Option<ExpertTrace>,
    /// `OCAK_EXPERT_STATS=N`: print the expert cache's hit/miss totals every N decoded tokens.
    stats_every: usize,
    stats_tokens: usize,
    /// Expert-cache scratch: slot per routed id, and the (expert, slot) list of misses.
    cache_slot_ids: Buffer,
    cache_misses: Buffer,
    cfg: ModelConfig,
    /// Activation buffers hold this many tokens (PREFILL_BATCH or PREFILL_BATCH_TIGHT).
    prefill_max: usize,
    /// Largest prefill chunk: PREFILL_BATCH when every layer matrix has a tiled matmul,
    /// otherwise SLOW_PREFILL_CHUNK (untiled formats run one matvec per token).
    prefill_chunk: usize,
    pacer: crate::submit_pace::SubmitPacer,
    /// When set, hidden collection only downloads the last N rows of the prefill batch.
    hidden_tail: Option<usize>,
    /// Target layer indices whose residual-stream inputs (`inpL`) are captured for DFlash feature fusion.
    tap_layers: Vec<usize>,
    /// GTT buffer `[n_taps, prefill_max, n_embd]` f32 for captured layer inputs (zero VRAM cost).
    tap_buf: Option<Buffer>,
    /// Interleaved `[n_tokens, n_taps, n_embd]` features accumulated since the last `take_layer_taps`.
    tap_accum: Vec<f32>,
    tap_steps: bool,
    cpu_ffn_io: std::sync::Mutex<Option<CpuFfnIo>>,
    /// Experts read from the model file, for the layers `VkMoe::on_disk`.
    disk: std::sync::Mutex<Option<crate::expert_disk::DiskIo>>,
    o_host: Option<Buffer>,
    /// Maximum number of recent token rows kept in `tap_accum` (0 = unbounded).
    tap_max_rows: usize,
    layers: Vec<VkLayer>,
    embd: WeightBuf,
    out_norm: Buffer,
    rope_factors: Buffer,
    /// Qwen3-VL: DeepStack features of the image patch being processed (one `n_embd` vector per tapped layer).
    ds_buf: Buffer,
    /// Batched image prefill: DeepStack features as `[layer][token][n_embd]` and (t, h, w) ids per token.
    ds_batch_buf: Buffer,
    img_pos_buf: Buffer,
    /// End position of a bidirectional image block being prefilled (see `ModelConfig::image_bidirectional`); 0 otherwise.
    image_vis_end: u32,
    /// Set for a model that writes a canvas of tokens at once, and while one runs.
    canvas: Option<Canvas>,
    denoising: bool,
    /// The adapter of a masked-diffusion model's drafting pass, and whether this pass is one.
    mask_lora: Option<MaskLora>,
    drafting: bool,
    draft_len: crate::draft_gate::DraftLength,
    /// The image batches being prefilled are audio (causal; see `Executor::set_media_audio`).
    media_audio: bool,
    /// Set while an image batch is recorded: `x` already holds the embeddings, RoPE uses `img_pos_buf`.
    image_batch: Option<usize>,
    /// Set while several sequences' decode steps are recorded as one batch: row `b` takes the
    /// position and page table of `slot_rows[b]` (empty: rows are consecutive tokens of one sequence).
    slot_rows: Vec<SlotRow>,
    /// Where the running step of several slots leaves the hidden states of its rows (`forward_multi_verify`).
    slot_hiddens: Option<Vec<f32>>,
    /// KV slot -> RoPE position offset (see `Executor::set_rope_delta`).
    rope_delta: i64,
    pending_image: Option<([i32; 3], Vec<f32>)>,
    /// Position of the last one-token step, and the step recorded in advance while it ran.
    step_last: Option<usize>,
    step_ahead: Option<(AheadKey, ocak_vk::Ahead)>,
    head_gate_buf: Buffer,
    /// MoE scratch: router logits, selected expert ids / weights, per-(token, expert) down outputs and the
    /// expert-grouped work list. 4-element dummies for dense models.
    /// Gemma 4 per-layer embeddings: token table, per-layer slices of the model projection, its norm, and scratch
    /// (`raw` `[tok][n_layer * d]`, `tmp` / `buf` `[layer][prefill_max][d]`); all 4-element dummies otherwise.
    ple_tok: Option<WeightBuf>,
    ple_proj: Vec<WeightBuf>,
    ple_proj_norm: Option<Buffer>,
    ple_raw: Buffer,
    ple_tmp: Buffer,
    ple_buf: Buffer,
    /// All-ones weight (512) for the unweighted V norm of Gemma 4.
    ones: Buffer,
    router_logits: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    moe_tmp: Buffer,
    moe_list: Buffer,
    /// VRAM copies of one layer's expert tensors (gate, up, down) that host-resident experts are DMA'd into
    /// for the grouped prefill matmuls.
    moe_stage: Option<[Buffer; 3]>,
    output: Option<WeightBuf>,
    /// One KV buffer per KV layer (`kv_off` is always 0). Non-SWA layers start small on UMA and grow on demand.
    kv: Vec<Buffer>,
    /// u32 words per 16-token KV page for each KV layer.
    kv_page_words: Vec<usize>,
    /// True for sliding-window KV layers (fixed ring pool, never grown).
    kv_is_swa: Vec<bool>,
    /// Currently allocated page capacity for non-SWA KV layers.
    kv_cap_pages: usize,
    /// Maximum logical pages the KV pool may grow to.
    kv_max_pages: usize,
    /// True when `OCAK_KV_GTT` keeps KV buffers in host-visible GTT memory.
    kv_gtt: bool,
    /// SWA ring pool (sliding-window layers use `swa.pt` instead of `pt_buf`).
    swa: Option<VkSwa>,
    /// While set, a batched forward ends after the keys of the layer before this one (`PrefillRows`).
    prefill_stop: Option<usize>,
    pt_buf: Buffer,
    /// Contents last uploaded to pt_buf: the page table changes once per 16-token page, so the
    /// per-step synchronous upload (a submit + fence wait) is skipped when it is unchanged.
    pt_last: Vec<u32>,
    max_pages: usize,
    x: Buffer,
    xn: Buffer,
    /// The two residual streams `[row][2][n_embd]` and the router's coefficients `[row][8]` (`TwoStreams`).
    streams: Buffer,
    stream_coef: Buffer,
    qg: Buffer,
    q: Buffer,
    q_gate: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    o: Buffer,
    bcx: Buffer,
    qkv_raw: Buffer,
    qkv_conv: Buffer,
    z_buf: Buffer,
    alpha_buf: Buffer,
    beta_buf: Buffer,
    dn_out: Buffer,
    dn_norm: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    hidden_buf: Buffer,
    logits_buf: Buffer,
    hidden_buf2: Buffer,
    logits_buf2: Buffer,
    multi_logits_buf: Option<(usize, Buffer)>,
    /// Rows and buffer of `forward_batch_logits`, made on its first use.
    batch_logits_buf: Option<(usize, Buffer)>,
    argmax_buf: Buffer,
    hdmd_block_size: u32,
    hdmd_signs: HashMap<u32, Arc<Buffer>>,
    embd_inv_hadamard: bool,
    hdmd_buf: Buffer,
    rec_snaps: Option<Vec<(Buffer, Option<Buffer>)>>,
    /// Per-sequence recurrent states for hybrid multi-slot decoding, indexed by slot id.
    slot_states: Vec<Option<Vec<(Buffer, Option<Buffer>)>>>,
    slot_scratch: Option<SlotScratch>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

/// One-row scratch for running a recurrent layer's single-token step for one slot of a batch:
/// the kernels bind whole buffers, so a slot's input rows are copied here and its output copied back.
struct SlotScratch {
    qkv_raw: Buffer,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Buffer,
    dn_out: Buffer,
    bcx: Buffer,
    xn: Buffer,
}

impl Executor for VkExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let m = self.cfg.moe.as_ref()?;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for c in self.layers.iter().filter_map(|l| l.moe.as_ref().and_then(|mo| mo.cache.as_ref())) {
            c.add_to(&mut t, &self.ctx, m.n_expert);
            any = true;
        }
        any.then_some(t)
    }

    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        if let Some(io) = self.disk.get_mut().unwrap_or_else(|e| e.into_inner()) {
            io.adapt_memory();
        }
        Ok(())
    }

    fn name(&self) -> String {
        format!("vulkan ({})", self.ctx.device_name())
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for l in &self.layers {
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => {
                    self.ctx.zero_buffer(state).map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    self.ctx.zero_buffer(conv_state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    self.ctx.zero_buffer(ssm_state).map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                VkMixer::FullAttn { .. } => {}
            }
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_inner(Some(token), None, pos, page_table, out, false).map(|_| ())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        self.forward_inner(
            Some(token),
            None,
            pos,
            page_table,
            Out {
                logits: true,
                hidden: false,
            },
            true,
        )
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.len() <= 1 {
            if let Some(&tok) = tokens.first() {
                return self.forward(tok, pos0, page_table, out);
            }
            return Ok(());
        }
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;

        // Keep each single vkQueueSubmit well below Linux amdgpu's 2s TDR timeout on 27B+ models
        let chunk_max = std::env::var("OCAK_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(self.prefill_chunk)
            .clamp(1, self.prefill_max);
        let needed = self.prefill_rows_needed();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let rows = self.pacer.rows(chunk_max, pos0 + offset);
            let chunk = &tokens[offset..(offset + rows).min(tokens.len())];
            let is_last_chunk = offset + chunk.len() == tokens.len();
            let chunk_out = Out {
                logits: is_last_chunk && out.logits,
                hidden: is_last_chunk && out.hidden,
            };
            self.prefill_stop = needed.as_ref().and_then(|n| n.stop(tokens.len() - offset - chunk.len()));
            let r = self.forward_batch_chunk(chunk, pos0 + offset, chunk_out, None);
            self.prefill_stop = None;
            r?;
            offset += chunk.len();
        }
        Ok(())
    }

    fn forward_batch_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        self.ensure_batch_logits()?;
        let mut host = Vec::new();
        let mut offset = 0;
        while offset < tokens.len() {
            let rows = self.pacer.rows(self.prefill_chunk.clamp(1, self.prefill_max), pos0 + offset);
            let chunk = &tokens[offset..(offset + rows).min(tokens.len())];
            self.batch_logits_chunk(chunk, pos0 + offset, &mut host, f)?;
            offset += chunk.len();
        }
        Ok(())
    }

    fn both_ways_max(&self) -> usize {
        self.prefill_max
    }

    fn forward_both_ways(&mut self, tokens: &[u32], page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.len() > self.prefill_max || page_table.len() > self.max_pages {
            return Err(EngineError::Context(format!("{} tokens do not fit one batch", tokens.len())));
        }
        self.upload_pt(page_table)?;
        self.image_vis_end = tokens.len() as u32;
        let r = self.forward_batch_chunk(tokens, 0, out, None);
        self.image_vis_end = 0;
        r
    }

    fn collects_hiddens(&self) -> bool {
        true
    }

    fn forward_batch_collect_hiddens(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            self.forward(
                tokens[0],
                pos0,
                page_table,
                Out {
                    logits: out.logits,
                    hidden: true,
                },
            )?;
            return Ok(vec![self.hidden.clone()]);
        }
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;

        let chunk_max = std::env::var("OCAK_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(self.prefill_chunk)
            .clamp(1, self.prefill_max);
        let orig_tail = self.hidden_tail;
        let keep_from = match orig_tail {
            Some(t) => tokens.len().saturating_sub(t.max(1)),
            None => 0,
        };
        let mut hiddens = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        while offset < tokens.len() {
            let rows = self.pacer.rows(chunk_max, pos0 + offset);
            let chunk = &tokens[offset..(offset + rows).min(tokens.len())];
            let chunk_end = offset + chunk.len();
            let is_last_chunk = chunk_end == tokens.len();
            let chunk_out = Out {
                logits: is_last_chunk && out.logits,
                hidden: is_last_chunk && out.hidden,
            };
            let step = if chunk_end <= keep_from {
                // Chunk lies completely before the requested tail: skip last-layer FFN, rms_norm_batch,
                // GPU->host hidden download, and host row allocations.
                self.forward_batch_chunk(chunk, pos0 + offset, chunk_out, None).map(|()| {
                    hiddens.resize_with(hiddens.len() + chunk.len(), Vec::new);
                })
            } else {
                self.hidden_tail = orig_tail.map(|_| chunk.len() - keep_from.saturating_sub(offset));
                self.forward_batch_chunk(chunk, pos0 + offset, chunk_out, Some(&mut hiddens))
            };
            if let Err(e) = step {
                self.hidden_tail = orig_tail;
                return Err(e);
            }
            offset = chunk_end;
        }
        self.hidden_tail = orig_tail;
        Ok(hiddens)
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.hidden_tail = Some(tail.max(1));
        let res = self.forward_batch_collect_hiddens(
            tokens,
            pos0,
            page_table,
            Out {
                logits: true,
                hidden: true,
            },
        );
        self.hidden_tail = None;
        res
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        // Same kernels as the n-token verify; it reads logits + hiddens back in the submit that
        // runs the forward (one fence wait instead of a wait plus two blocking downloads).
        let Some((mut ls, mut hs)) = self.forward_verify_logits(&tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let l1 = ls.pop().unwrap();
        let l0 = ls.pop().unwrap();
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([l0, l1], [h0, h1])))
    }

    fn forward_verify2_argmax(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        let Some((idx, mut hs)) = self.forward_verify_argmax(&tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([idx[0], idx[1]], [h0, h1])))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self
            .run_verify(tokens, None, pos0, page_table, false)?
            .map(|v| (v.logits, v.hiddens)))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self.run_verify(tokens, None, pos0, page_table, true)?.map(|v| (v.best, v.hiddens)))
    }

    fn snapshot_recurrent(&mut self) -> Result<(), EngineError> {
        self.ensure_rec_snaps()?;
        let snaps = self.rec_snaps.as_ref().unwrap();
        if snaps.is_empty() {
            return Ok(());
        }
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => {
                    rec.copy_buf_bytes(state, &snaps[idx].0, state.size());
                    idx += 1;
                }
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    rec.copy_buf_bytes(conv_state, &snaps[idx].0, conv_state.size());
                    rec.copy_buf_bytes(ssm_state, snaps[idx].1.as_ref().unwrap(), ssm_state.size());
                    idx += 1;
                }
                VkMixer::FullAttn { .. } => {}
            }
        }
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(())
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let Some(snaps) = self.rec_snaps.as_ref() else {
            return Ok(());
        };
        if snaps.is_empty() {
            return Ok(());
        }
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => {
                    let cs = state.size();
                    rec.copy_buf_region(&snaps[idx].0, k as u64 * cs, state, 0, cs);
                    idx += 1;
                }
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    let (cs, ss) = (conv_state.size(), ssm_state.size());
                    rec.copy_buf_region(&snaps[idx].0, k as u64 * cs, conv_state, 0, cs);
                    rec.copy_buf_region(snaps[idx].1.as_ref().unwrap(), k as u64 * ss, ssm_state, 0, ss);
                    idx += 1;
                }
                VkMixer::FullAttn { .. } => {}
            }
        }
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(())
    }

    fn self_drafts(&self) -> usize {
        mask_drafts(&self.cfg).min(max_verify() - 1)
    }

    fn self_draft_reach(&self) -> usize {
        self.self_drafts()
    }

    fn self_draft(&mut self, token: u32, pos: usize, n: usize, page_table: &[u32]) -> Result<Vec<u32>, EngineError> {
        let Some(m) = self.cfg.mask_drafts else {
            return Ok(Vec::new());
        };
        let room = (page_table.len() * ocak_kv::PAGE_TOKENS).saturating_sub(pos + 1);
        let n = n.min(room);
        let n = env_usize("OCAK_SELF_DRAFTS").map_or_else(|| self.draft_len.next(pos, n), |fixed| fixed.min(n));
        if n == 0 {
            return Ok(Vec::new());
        }
        // One step of diffusion: the known token and a mask for every token wanted, all of which see each other.
        let block = n + 1;
        let mut tokens = vec![m.mask_token; block];
        tokens[0] = token;
        // What this writes to the KV cache is overwritten by the verification.
        (self.image_vis_end, self.drafting) = ((pos + block) as u32, true);
        let r = self.forward_verify_argmax(&tokens, pos, page_table);
        (self.image_vis_end, self.drafting) = (0, false);
        let ids = r?.map_or(Vec::new(), |(ids, _)| ids);
        Ok(ids.into_iter().skip(1).collect())
    }

    fn denoise(&mut self, step: &CanvasStep, page_table: &[u32]) -> Result<CanvasGuess, EngineError> {
        if self.canvas.is_none() {
            return Err(EngineError::Unsupported("the model has no canvas".into()));
        }
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        (self.image_vis_end, self.denoising) = ((step.pos + step.tokens.len()) as u32, true);
        let r = self.run_canvas(step);
        (self.image_vis_end, self.denoising) = (0, false);
        r
    }

    fn max_verify_drafts(&self) -> usize {
        // Prompt lookup on ShortConv models drafts one token at a time; only a DFlash drafter asks for more.
        if crate::exec::max_verify_override().is_none()
            && self
                .cfg
                .layer_kinds
                .iter()
                .any(|k| matches!(k, crate::config::LayerKind::ShortConv { .. }))
        {
            1
        } else {
            max_verify() - 1
        }
    }

    fn prefill_chunk_tokens(&self) -> usize {
        std::env::var("OCAK_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(self.prefill_chunk)
            .clamp(1, self.prefill_max)
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if !self.cfg.is_hybrid {
            return Ok(false);
        }
        if self.slot_states.len() <= id {
            self.slot_states.resize_with(id + 1, || None);
        }
        if self.slot_states[id].is_some() {
            return Ok(true);
        }
        let mk = |b: u64| self.ctx.create_device_buffer(b);
        let mut v = Vec::new();
        for l in &self.layers {
            let r = match &l.mixer {
                VkMixer::ShortConv { state, .. } => mk(state.size()).map(|b| Some((b, None))),
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => match (mk(conv_state.size()), mk(ssm_state.size())) {
                    (Ok(a), Ok(b)) => Ok(Some((a, Some(b)))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                },
                VkMixer::FullAttn { .. } => Ok(None),
            };
            match r {
                Ok(Some(p)) => v.push(p),
                Ok(None) => {}
                Err(_) => return Ok(false),
            }
        }
        if self.slot_scratch.is_none() {
            let (mut qkv, mut al, mut be, mut conv, mut dn) = (0u64, 0u64, 0u64, 0u64, 0u64);
            for l in &self.layers {
                if let VkMixer::DeltaNet {
                    wqkv,
                    walpha,
                    wbeta,
                    n_v_heads,
                    state_dim,
                    conv_ch,
                    ..
                } = &l.mixer
                {
                    qkv = qkv.max(wqkv.m as u64);
                    al = al.max(walpha.m as u64);
                    be = be.max(wbeta.m as u64);
                    conv = conv.max(*conv_ch as u64);
                    dn = dn.max((*n_v_heads * *state_dim) as u64);
                }
            }
            let ne = self.cfg.n_embd as u64;
            let mk4 = |n: u64| self.ctx.create_device_buffer(n * 4);
            let built = (|| -> Result<SlotScratch, ocak_vk::VkError> {
                Ok(SlotScratch {
                    qkv_raw: mk4(qkv.max(1))?,
                    alpha: mk4(al.max(1))?,
                    beta: mk4(be.max(1))?,
                    qkv_conv: mk4(conv.max(1))?,
                    dn_out: mk4(dn.max(1))?,
                    bcx: mk4(3 * ne)?,
                    xn: mk4(ne)?,
                })
            })();
            match built {
                Ok(sc) => self.slot_scratch = Some(sc),
                Err(_) => return Ok(false),
            }
        }
        self.slot_states[id] = Some(v);
        Ok(true)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.copy_slot_state(id, true)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.copy_slot_state(id, false)
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(s) = self.slot_states.get_mut(id) {
            *s = None;
        }
    }

    fn supports_hybrid_slots(&self) -> bool {
        self.cfg.is_hybrid
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        if want_drafts.min(self.max_verify_drafts()) == 0 || self.ensure_rec_snaps().is_err() {
            return 0;
        }
        want_drafts.min(self.max_verify_drafts())
    }

    fn swa_plan(&self) -> Option<&crate::swa_pool::SwaPlan> {
        self.swa.as_ref().map(|s| &s.plan)
    }

    fn set_swa_lease(&mut self, lease: usize) {
        if let Some(s) = &mut self.swa {
            s.lease = lease;
        }
    }

    fn can_copy_swa_ring(&self) -> bool {
        self.swa.is_some()
    }

    fn copy_swa_ring(&mut self, from: usize, to: usize) -> Result<(), EngineError> {
        let Some(swa) = &self.swa else { return Ok(()) };
        let copies: Vec<_> = (0..self.kv.len())
            .filter(|&i| self.kv_is_swa[i])
            .map(|i| {
                let at = |lease| swa.plan.page(lease, 0) as u64 * self.kv_page_words[i] as u64 * 4;
                let bytes = (swa.plan.ring_pages * self.kv_page_words[i]) as u64 * 4;
                (&self.kv[i], at(from), &self.kv[i], at(to), bytes)
            })
            .collect();
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.copy_buf_regions(&copies);
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn save_ring_sequence(&self, pages: &[u32], lease: usize, out: &mut dyn std::io::Write) -> Result<bool, EngineError> {
        if self.swa.is_none() || pages.iter().any(|&p| p as usize >= self.kv_cap_pages) {
            return Ok(false);
        }
        if pages.is_empty() {
            return Ok(true);
        }
        let mut piece = Vec::new();
        for (layer, at, n) in self.ring_sequence_pieces(pages, lease) {
            piece.resize(n, 0u8);
            self.ctx
                .download(&self.kv[layer], at, &mut piece)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            out.write_all(&piece).map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(true)
    }

    fn load_ring_sequence(&mut self, pages: &[u32], lease: usize, from: &mut dyn std::io::Read) -> Result<bool, EngineError> {
        let Some(&last) = pages.iter().max().filter(|_| self.swa.is_some()) else {
            return Ok(false);
        };
        self.ensure_kv_cap(last as usize + 1)?;
        let mut piece = Vec::new();
        for (layer, at, n) in self.ring_sequence_pieces(pages, lease) {
            piece.resize(n, 0u8);
            from.read_exact(&mut piece).map_err(|e| EngineError::Backend(e.to_string()))?;
            self.ctx
                .upload(&self.kv[layer], at, &piece)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(true)
    }

    fn supports_recurrent_export(&self) -> bool {
        true
    }

    fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let mut out = Vec::new();
        for l in &self.layers {
            let mut grab = |b: &Buffer| -> Result<(), EngineError> {
                let at = out.len();
                out.resize(at + b.size() as usize, 0u8);
                self.ctx.download(b, 0, &mut out[at..]).map_err(be)
            };
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => grab(state)?,
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    grab(conv_state)?;
                    grab(ssm_state)?;
                }
                VkMixer::FullAttn { .. } => {}
            }
        }
        Ok(Some(out))
    }

    fn import_recurrent(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let mut total = 0usize;
        for l in &self.layers {
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => total += state.size() as usize,
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => total += (conv_state.size() + ssm_state.size()) as usize,
                VkMixer::FullAttn { .. } => {}
            }
        }
        if total != data.len() {
            return Ok(false);
        }
        let mut at = 0usize;
        for l in &self.layers {
            let mut put = |b: &Buffer| -> Result<(), EngineError> {
                let n = b.size() as usize;
                self.ctx.upload(b, 0, &data[at..at + n]).map_err(be)?;
                at += n;
                Ok(())
            };
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => put(state)?,
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    put(conv_state)?;
                    put(ssm_state)?;
                }
                VkMixer::FullAttn { .. } => {}
            }
        }
        Ok(true)
    }

    fn mtp_gpu_shared(&self) -> Option<(Arc<VkContext>, Arc<Buffer>, WType, u32, u32)> {
        let w = self.output.as_ref().unwrap_or(&self.embd);
        Some((Arc::clone(&self.ctx), Arc::clone(&w.buf), w.ty, w.k, w.m))
    }

    fn set_tap_steps(&mut self, on: bool) {
        self.tap_steps = on;
    }

    fn dflash_gpu_shared(&self) -> Option<(Arc<VkContext>, Arc<Buffer>, WType, u32, u32, Arc<Buffer>, WType, u32, u32)> {
        let out = self.output.as_ref().unwrap_or(&self.embd);
        Some((
            Arc::clone(&self.ctx),
            Arc::clone(&self.embd.buf),
            self.embd.ty,
            self.embd.k,
            self.embd.m,
            Arc::clone(&out.buf),
            out.ty,
            out.k,
            out.m,
        ))
    }

    fn cpu_share(&self) -> bool {
        self.layers.iter().any(|l| l.cpu_ffn.is_some())
    }

    fn set_layer_taps(&mut self, layers: &[usize], max_rows: usize) {
        self.tap_layers = layers.to_vec();
        self.tap_max_rows = max_rows;
        self.tap_accum.clear();
        if layers.is_empty() {
            self.tap_buf = None;
        } else {
            let bytes = (layers.len() * self.prefill_max * self.cfg.n_embd * 4).max(4) as u64;
            self.tap_buf = self.ctx.create_gtt_buffer(bytes).ok();
        }
    }

    fn take_layer_taps(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.tap_accum)
    }

    fn forward_multi_slot(&mut self, slots: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        self.run_slots(slots, None)
    }

    fn forward_multi_verify(&mut self, rows: &[SlotStep<'_>]) -> Result<Option<SlotRows>, EngineError> {
        let drafted = rows.windows(2).filter(|w| w[1].follows(&w[0])).count();
        let whole = self.span == (0..self.layers.len());
        if !self.cfg.is_hybrid || self.cfg.spec().batched_decode || !whole || drafted > self.max_verify_drafts() {
            return Ok(None);
        }
        if drafted > 0 {
            self.ensure_rec_snaps()?;
        }
        self.slot_hiddens = Some(vec![0.0; rows.len() * self.cfg.n_embd]);
        let logits = self.run_slots(rows, None);
        let h = self.slot_hiddens.take().unwrap_or_default();
        let hiddens = h.chunks_exact(self.cfg.n_embd).map(|h| h.to_vec()).collect();
        Ok(logits?.map(|logits| SlotRows { logits, hiddens }))
    }

    fn restore_slot_rows(&mut self, back: &[(usize, usize)]) -> Result<(), EngineError> {
        let Some(snaps) = self.rec_snaps.as_ref().filter(|s| !back.is_empty() && !s.is_empty()) else {
            return Ok(());
        };
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        for &(id, k) in back {
            let Some(Some(slot)) = self.slot_states.get(id) else {
                return Err(EngineError::Backend(format!("recurrent slot {id} not allocated")));
            };
            for (st, snap) in slot.iter().zip(snaps) {
                rec.copy_buf_region(&snap.0, k as u64 * st.0.size(), &st.0, 0, st.0.size());
                if let (Some(s), Some(from)) = (&st.1, &snap.1) {
                    rec.copy_buf_region(from, k as u64 * s.size(), s, 0, s.size());
                }
            }
        }
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn forward_embd(&mut self, embd: &[f32], pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_inner(None, Some(embd), pos, page_table, out, false).map(|_| ())
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.rope_delta = delta;
        Ok(())
    }

    fn set_media_audio(&mut self, audio: bool) {
        self.media_audio = audio;
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.check_image(embds, deepstack, rope)?;
        let linear = self.cfg.image_linear_positions();
        // Gemma has no single-token image path: a batch of one goes through the batched layer loop.
        if !linear && embds.len() <= 1 {
            for i in 0..embds.len() {
                let last = i + 1 == embds.len();
                self.forward_image_embd(
                    embds[i],
                    &deepstack[i],
                    pos0 + i,
                    rope[i],
                    page_table,
                    Out {
                        logits: last && out.logits,
                        hidden: last && out.hidden,
                    },
                )?;
            }
            return Ok(());
        }
        let rows = self.image_rows(embds.len())?;
        for at in (0..embds.len()).step_by(rows) {
            let img = ImageRows { embds, deepstack, rope };
            self.run_image(&img, at..(at + rows).min(embds.len()), None, pos0, page_table, out)?;
        }
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        if self.cfg.rope_sections.is_none()
            || deepstack.len() > self.cfg.n_deepstack
            || deepstack.iter().any(|d| d.len() != self.cfg.n_embd)
        {
            return Err(EngineError::Unsupported("image embedding does not fit this model".into()));
        }
        self.pending_image = Some((rope, deepstack.concat()));
        self.forward_inner(None, Some(embd), pos, page_table, out, false).map(|_| ())
    }

    fn export_kv_page(&self, layer: usize, page: u32, kv_dim: usize, out: &mut [f32]) -> Result<(), EngineError> {
        let nkv = kv_dim / self.cfg.head_dim;
        let (rowk, rowv) = ocak_vk::kv_row_words(nkv, self.cfg.head_dim);
        let words_per_page = ocak_vk::kv_page_words(nkv, self.cfg.head_dim);
        if !self.kv_is_swa[layer] && (page as usize) >= self.kv_cap_pages {
            out.fill(0.0);
            return Ok(());
        }
        let off_words = page as u64 * words_per_page as u64;
        let mut words = vec![0u32; words_per_page];
        self.ctx
            .download(&self.kv[layer], off_words * 4, bytemuck::cast_slice_mut(&mut words))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let hd = self.cfg.head_dim;
        let per_plane = 16 * kv_dim;
        for plane in 0..2 {
            let (row, base, block_words) = if plane == 0 {
                (rowk, 0, ocak_vk::kv_k_words())
            } else {
                (rowv, 16 * rowk, ocak_vk::kv_v_words())
            };
            for slot in 0..16 {
                let src = &words[base + slot * row..base + (slot + 1) * row];
                let dst = &mut out[plane * per_plane + slot * kv_dim..plane * per_plane + (slot + 1) * kv_dim];
                dequant_kv_row(src, hd, nkv, block_words, dst);
            }
        }
        Ok(())
    }

    fn import_kv_page(&mut self, layer: usize, page: u32, kv_dim: usize, data: &[f32]) -> Result<(), EngineError> {
        if !self.kv_is_swa[layer] {
            self.ensure_kv_cap(page as usize + 1)?;
        }
        let nkv = kv_dim / self.cfg.head_dim;
        let (rowk, rowv) = ocak_vk::kv_row_words(nkv, self.cfg.head_dim);
        let words_per_page = ocak_vk::kv_page_words(nkv, self.cfg.head_dim);
        let off_words = page as u64 * words_per_page as u64;
        let mut words = vec![0u32; words_per_page];
        let hd = self.cfg.head_dim;
        let per_plane = 16 * kv_dim;
        for plane in 0..2 {
            let (row, base, block_words) = if plane == 0 {
                (rowk, 0, ocak_vk::kv_k_words())
            } else {
                (rowv, 16 * rowk, ocak_vk::kv_v_words())
            };
            for slot in 0..16 {
                let src = &data[plane * per_plane + slot * kv_dim..plane * per_plane + (slot + 1) * kv_dim];
                let dst = &mut words[base + slot * row..base + (slot + 1) * row];
                quant_kv_row(src, hd, nkv, block_words, dst);
            }
        }
        self.ctx
            .upload(&self.kv[layer], off_words * 4, bytemuck::cast_slice(&words))
            .map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

/// A picture or a sound: its embeddings, their DeepStack features and RoPE positions.
pub(crate) struct ImageRows<'a> {
    pub embds: &'a [&'a [f32]],
    pub deepstack: &'a [Vec<&'a [f32]>],
    pub rope: &'a [[i32; 3]],
}

/// What `VkExec::run_verify` finds after each token.
#[derive(Default)]
pub(crate) struct Verified {
    /// The most likely next tokens (greedy), or all logits.
    pub best: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
    pub hiddens: Vec<Vec<f32>>,
}

/// One card's part of a model split over several (`split::SplitExec`).
impl Part for VkExec {
    fn run_verify(
        &mut self,
        tokens: &[u32],
        rows: Option<&[f32]>,
        pos0: usize,
        page_table: &[u32],
        greedy: bool,
    ) -> Result<Option<Verified>, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let n = tokens.len();
        if !(2..=max_verify()).contains(&n) {
            return Ok(None);
        }
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.ensure_rec_snaps()?;
        self.upload_pt(page_table)?;
        let c = &self.cfg;
        let (ne, nv) = (c.n_embd, c.n_vocab);
        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_attn_softcap(c.attn_softcap);
        if !self.drafting {
            rec.set_attn_vis_end(self.image_vis_end);
        }
        rec.set_defer_barriers(true);
        if let Some(r) = rows {
            rec.update(&self.x, 0, bytemuck::cast_slice(r));
        }
        self.record_batch_layers(&mut rec, tokens, pos0, true, self.span.clone(), LastFfn::All)?;
        if self.span.end < self.layers.len() {
            self.hand_over.resize(n * ne, 0.0);
            rec.finish_and_read(&mut [(&self.x, 0, bytemuck::cast_slice_mut(&mut self.hand_over))])
                .map_err(be)?;
            self.collect_taps(n)?;
            return Ok(Some(Verified::default()));
        }
        for t in 0..n as u64 {
            let at = t * ne as u64;
            rec.rms_norm(&self.x, at, &self.out_norm, 0, &self.hidden_buf2, at, ne as u32, c.eps);
        }
        rec.barrier();
        self.record_lm_head(&mut rec, &self.hidden_buf2, 0, &self.logits_buf2, n as u32, true);
        // Greedy: argmax of each row on the device; only n indices and the hidden states cross PCIe instead of
        // n x n_vocab logits.
        let mut best = vec![0u32; if greedy { n } else { 0 }];
        let mut l_all = vec![0f32; if greedy { 0 } else { n * nv }];
        let mut h_all = vec![0f32; n * ne];
        let first: (&Buffer, u64, &mut [u8]) = if greedy {
            for t in 0..n as u32 {
                rec.argmax_at(&self.logits_buf2, t as u64 * nv as u64, &self.argmax_buf, t, nv as u32);
            }
            rec.barrier();
            (&self.argmax_buf, 0, bytemuck::cast_slice_mut(&mut best))
        } else {
            (&self.logits_buf2, 0, bytemuck::cast_slice_mut(&mut l_all))
        };
        rec.finish_and_read(&mut [first, (&self.hidden_buf2, 0, bytemuck::cast_slice_mut(&mut h_all))])
            .map_err(be)?;
        let logits: Vec<Vec<f32>> = l_all.chunks(nv).map(|l| l.to_vec()).collect();
        let hiddens: Vec<Vec<f32>> = h_all.chunks(ne).map(|h| h.to_vec()).collect();
        self.hidden.copy_from_slice(&hiddens[n - 1]);
        if let Some(l) = logits.last() {
            self.logits.copy_from_slice(l);
        }
        self.collect_taps(n)?;
        Ok(Some(Verified { best, logits, hiddens }))
    }

    fn check_image(&self, embds: &[&[f32]], deepstack: &[Vec<&[f32]>], rope: &[[i32; 3]]) -> Result<(), EngineError> {
        let (ne, n_ds) = (self.cfg.n_embd, self.cfg.n_deepstack);
        if (self.cfg.rope_sections.is_none() && !self.cfg.image_linear_positions())
            || embds.len() != rope.len()
            || embds.len() != deepstack.len()
            || embds.iter().any(|e| e.len() != ne)
            || deepstack.iter().any(|d| d.len() != n_ds || d.iter().any(|v| v.len() != ne))
        {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        Ok(())
    }

    fn image_rows(&self, n: usize) -> Result<usize, EngineError> {
        if !self.image_both_ways() {
            return Ok(self.prefill_chunk.min(self.prefill_max).max(1));
        }
        if n > self.prefill_max {
            return Err(EngineError::Context(format!(
                "image of {n} tokens exceeds this model's image limit of {} tokens",
                self.prefill_max
            )));
        }
        Ok(self.prefill_max)
    }

    fn run_image(
        &mut self,
        img: &ImageRows<'_>,
        part: Range<usize>,
        rows: Option<&[f32]>,
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        let (ne, n_ds, n) = (self.cfg.n_embd, self.cfg.n_deepstack, part.len());
        let last = part.end == img.embds.len();
        let flat;
        let x = match rows {
            Some(r) => r,
            None => {
                flat = img.embds[part.clone()].concat();
                &flat
            }
        };
        self.ctx.upload(&self.x, 0, bytemuck::cast_slice(x)).map_err(be)?;
        for k in 0..n_ds {
            let layer: Vec<f32> = img.deepstack[part.clone()].iter().flat_map(|d| d[k].iter().copied()).collect();
            let at = (k * self.prefill_max * ne * 4) as u64;
            self.ctx.upload(&self.ds_batch_buf, at, bytemuck::cast_slice(&layer)).map_err(be)?;
        }
        let ids: Vec<i32> = img.rope[part.clone()].iter().flatten().copied().collect();
        self.ctx.upload(&self.img_pos_buf, 0, bytemuck::cast_slice(&ids)).map_err(be)?;
        self.image_batch = Some(n_ds);
        if self.image_both_ways() {
            self.image_vis_end = (pos0 + part.end) as u32;
        }
        let out = Out {
            logits: last && out.logits,
            hidden: last && out.hidden,
        };
        let r = self.forward_batch_chunk(&vec![0u32; n], pos0 + part.start, out, None);
        self.image_batch = None;
        self.image_vis_end = 0;
        r
    }

    fn linear_images(&self) -> bool {
        self.cfg.image_linear_positions()
    }

    fn takes_slots(&self, slots: &[SlotStep<'_>]) -> bool {
        let has_state = |s: &SlotStep<'_>| matches!(self.slot_states.get(s.rec_slot), Some(Some(_)));
        slots.len() <= self.prefill_max && (!self.cfg.is_hybrid || (self.slot_scratch.is_some() && slots.iter().all(has_state)))
    }

    fn run_slots(&mut self, slots: &[SlotStep<'_>], rows: Option<&[f32]>) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if slots.is_empty() || !self.takes_slots(slots) {
            return Ok(None);
        }
        // Pack all slots' page tables contiguously into self.pt_buf
        let mut pt_packed = Vec::new();
        let mut pt_offs = Vec::with_capacity(slots.len());
        // Drafted rows share the page table of the row before them.
        let drafted: Vec<bool> = (0..slots.len()).map(|b| b > 0 && slots[b].follows(&slots[b - 1])).collect();
        for (s, &d) in slots.iter().zip(&drafted) {
            if d {
                pt_offs.push(pt_offs[pt_offs.len() - 1]);
                continue;
            }
            pt_offs.push(pt_packed.len() as u64);
            pt_packed.extend_from_slice(s.page_table);
        }
        if pt_packed.len() > self.max_pages {
            return Err(EngineError::Context("multi-slot page tables exceed GPU capacity".into()));
        }
        if let Some(swa) = &self.swa {
            // Same packed layout as the global table, each slot's entries from its own ring lease.
            let mut want = Vec::with_capacity(pt_packed.len());
            for (s, _) in slots.iter().zip(&drafted).filter(|(_, &d)| !d) {
                want.extend((0..s.page_table.len()).map(|p| swa.plan.page(s.swa_lease, p)));
            }
            self.upload_swa_pt(&want)?;
        }
        self.upload_global_pt(&pt_packed)?;

        let hands_over = self.span.end < self.layers.len();
        if slots.len() > 2 && !hands_over {
            let need_alloc = self.multi_logits_buf.as_ref().is_none_or(|(cap, _)| *cap < slots.len());
            if need_alloc {
                let cap = slots.len().max(8);
                let buf = self
                    .ctx
                    .create_device_buffer((cap * self.cfg.n_vocab * 4) as u64)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                self.multi_logits_buf = Some((cap, buf));
            }
        }
        if self.cfg.spec().batched_decode {
            return self.forward_multi_slot_batched(slots, rows, &pt_offs).map(Some);
        }

        let c = &self.cfg;
        let batch = slots.len() as u32;
        let ne = c.n_embd as u32;
        let qd = (c.n_head * c.head_dim) as u32;

        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        if let Some(r) = rows {
            rec.update(&self.x, 0, bytemuck::cast_slice(r));
        } else {
            for (b, s) in slots.iter().enumerate() {
                rec.embed(self.embd.ty, &self.embd.buf, s.token, &self.x, (b * c.n_embd) as u64, ne);
            }
            rec.barrier();
            self.maybe_inv_hadamard_embd(&mut rec, batch);
        }

        if !self.span.is_empty() {
            for b in 0..slots.len() {
                pre_norm(
                    &mut rec,
                    c,
                    &self.x,
                    (b * c.n_embd) as u64,
                    &self.layers[self.span.start].attn_norm,
                    &self.xn,
                    (b * c.n_embd) as u64,
                    ne,
                    1,
                );
            }
            rec.barrier();
        }

        let mut rec_idx = 0usize;
        for (li, l) in self.layers.iter().enumerate().take(self.span.end).skip(self.span.start) {
            if !matches!(l.mixer, VkMixer::FullAttn { .. }) {
                let sc = self.slot_scratch.as_ref().unwrap();
                // Keeps the state of row `b`'s sequence if that row is a draft.
                let keep = |rec: &mut ocak_vk::Recorder<'_>, b: usize, st: &(Buffer, Option<Buffer>)| {
                    let Some(snap) = self.rec_snaps.as_ref().filter(|_| drafted[b]).map(|s| &s[rec_idx]) else {
                        return;
                    };
                    let k = drafted[..b].iter().filter(|&&d| d).count() as u64;
                    rec.copy_buf_region(&st.0, 0, &snap.0, k * st.0.size(), st.0.size());
                    if let (Some(s), Some(to)) = (&st.1, &snap.1) {
                        rec.copy_buf_region(s, 0, to, k * s.size(), s.size());
                    }
                    rec.barrier();
                };
                match &l.mixer {
                    VkMixer::ShortConv {
                        in_proj,
                        out_proj,
                        conv_w,
                        l_cache,
                        ..
                    } => {
                        let (xin, xoff) = self.prepare_hadamard(&mut rec, &self.xn, 0, ne, batch, in_proj.hadamard, None);
                        rec.qmm(in_proj.ty, &in_proj.buf, 0, xin, xoff, &self.bcx, 0, in_proj.k, in_proj.m, batch);
                        rec.barrier();
                        for (b, s) in slots.iter().enumerate() {
                            let st = &self.slot_states[s.rec_slot].as_ref().unwrap()[rec_idx];
                            keep(&mut rec, b, st);
                            let st = &st.0;
                            rec.copy(&self.bcx, (b * 3 * c.n_embd) as u64, &sc.bcx, 0, 3 * ne);
                            rec.barrier();
                            rec.shortconv_step_batch(&sc.bcx, conv_w, st, &sc.xn, ne, *l_cache, 1);
                            rec.barrier();
                            rec.copy(&sc.xn, 0, &self.xn, (b * c.n_embd) as u64, ne);
                            rec.barrier();
                        }
                        let (oin, ooff) = self.prepare_hadamard(&mut rec, &self.xn, 0, out_proj.k, batch, out_proj.hadamard, None);
                        rec.qmm(out_proj.ty, &out_proj.buf, 0, oin, ooff, &self.o, 0, out_proj.k, out_proj.m, batch);
                        rec.barrier();
                    }
                    VkMixer::DeltaNet {
                        wqkv,
                        wgate,
                        walpha,
                        wbeta,
                        wout,
                        conv_w,
                        dt_bias,
                        ssm_a,
                        ssm_norm,
                        n_k_heads,
                        n_v_heads,
                        state_dim,
                        k_conv,
                        conv_ch,
                        ..
                    } => {
                        let (xin, xoff) = self.prepare_hadamard(&mut rec, &self.xn, 0, ne, batch, wqkv.hadamard || wgate.hadamard, None);
                        let (ain, aoff) = if walpha.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        let (bin, boff) = if wbeta.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmm(wqkv.ty, &wqkv.buf, 0, xin, xoff, &self.qkv_raw, 0, wqkv.k, wqkv.m, batch);
                        rec.qmm(wgate.ty, &wgate.buf, 0, xin, xoff, &self.z_buf, 0, wgate.k, wgate.m, batch);
                        rec.qmm(walpha.ty, &walpha.buf, 0, ain, aoff, &self.alpha_buf, 0, walpha.k, walpha.m, batch);
                        rec.qmm(wbeta.ty, &wbeta.buf, 0, bin, boff, &self.beta_buf, 0, wbeta.k, wbeta.m, batch);
                        rec.barrier();
                        let dn_row = (*n_v_heads * *state_dim) as u64;
                        for (b, s) in slots.iter().enumerate() {
                            let st = &self.slot_states[s.rec_slot].as_ref().unwrap()[rec_idx];
                            keep(&mut rec, b, st);
                            let (cs, ss) = (&st.0, st.1.as_ref().unwrap());
                            rec.copy(&self.qkv_raw, b as u64 * wqkv.m as u64, &sc.qkv_raw, 0, wqkv.m);
                            rec.copy(&self.alpha_buf, b as u64 * walpha.m as u64, &sc.alpha, 0, walpha.m);
                            rec.copy(&self.beta_buf, b as u64 * wbeta.m as u64, &sc.beta, 0, wbeta.m);
                            rec.barrier();
                            rec.ssm_conv_silu_batch(&sc.qkv_raw, conv_w, cs, &sc.qkv_conv, *conv_ch, *k_conv, 1);
                            rec.barrier();
                            rec.deltanet_step_batch(
                                &sc.qkv_conv,
                                &sc.alpha,
                                &sc.beta,
                                dt_bias,
                                ssm_a,
                                ss,
                                &sc.dn_out,
                                *n_k_heads,
                                *n_v_heads,
                                *state_dim,
                                c.eps,
                                1,
                            );
                            rec.barrier();
                            rec.copy(&sc.dn_out, 0, &self.dn_out, b as u64 * dn_row, dn_row as u32);
                            rec.barrier();
                        }
                        rec.gated_rms_norm_batch(
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                        );
                        rec.barrier();
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        let (oin, ooff) = self.prepare_hadamard(&mut rec, &self.dn_norm, 0, wout.k, batch, wout.hadamard, perm);
                        rec.qmm(wout.ty, &wout.buf, 0, oin, ooff, &self.o, 0, wout.k, wout.m, batch);
                        rec.barrier();
                    }
                    VkMixer::FullAttn { .. } => unreachable!(),
                }
                rec_idx += 1;
            }
            if let VkMixer::FullAttn {
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                bo,
                attn_sinks,
                q_norm,
                k_norm,
                gated_q,
                n_head_kv,
                kv_layer_idx,
                sliding_window,
                rope_base,
                use_rope_factors,
                head_gate_w,
                attn_gate_w,
                n_rot,
                ..
            } = &l.mixer
            {
                let kv_dim = (*n_head_kv as usize) * c.head_dim;
                let (xin, xoff) = self.prepare_hadamard(&mut rec, &self.xn, 0, ne, batch, wq.hadamard || wk.hadamard || wv.hadamard, None);
                if *gated_q {
                    rec.qmm(wq.ty, &wq.buf, 0, xin, xoff, &self.qg, 0, wq.k, wq.m, batch);
                } else {
                    rec.qmm(wq.ty, &wq.buf, 0, xin, xoff, &self.q, 0, wq.k, wq.m, batch);
                }
                rec.qmm(wk.ty, &wk.buf, 0, xin, xoff, &self.k, 0, wk.k, wk.m, batch);
                rec.qmm(wv.ty, &wv.buf, 0, xin, xoff, &self.v, 0, wv.k, wv.m, batch);
                if let Some(hg) = head_gate_w {
                    let (hin, hoff) = if hg.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    rec.qmm(hg.ty, &hg.buf, 0, hin, hoff, &self.head_gate_buf, 0, hg.k, hg.m, batch);
                }
                if let Some(ag) = attn_gate_w {
                    let (ain, aoff) = if ag.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    rec.qmm(ag.ty, &ag.buf, 0, ain, aoff, &self.q_gate, 0, ag.k, ag.m, batch);
                }
                rec.barrier();
                if *gated_q {
                    rec.split_qg_batch(&self.qg, &self.q, &self.q_gate, c.n_head as u32, c.head_dim as u32, batch);
                    rec.barrier();
                }
                if bq.is_some() || bk.is_some() || bv.is_some() {
                    if let Some(bias) = bq {
                        rec.add_bias_batch(&self.q, 0, bias, 0, qd, slots.len() as u32);
                    }
                    if let Some(bias) = bk {
                        rec.add_bias_batch(&self.k, 0, bias, 0, wk.m, slots.len() as u32);
                    }
                    if let Some(bias) = bv {
                        rec.add_bias_batch(&self.v, 0, bias, 0, wv.m, slots.len() as u32);
                    }
                    rec.barrier();
                }
                let norm_qk = |rec: &mut Recorder<'_>, after_rope: bool| {
                    if after_rope != c.spec().qk_norm_after_rope || (q_norm.is_none() && k_norm.is_none()) {
                        return;
                    }
                    for b in 0..slots.len() {
                        if let Some(qn) = q_norm {
                            let (nh, hd) = qk_norm_dims(c, c.n_head as u32, c.head_dim as u32);
                            rec.rms_norm_heads(&self.q, (b * qd as usize) as u64, qn, nh, hd, c.eps);
                        }
                        if let Some(kn) = k_norm {
                            let (nh, hd) = qk_norm_dims(c, *n_head_kv, c.head_dim as u32);
                            rec.rms_norm_heads(&self.k, (b * kv_dim) as u64, kn, nh, hd, c.eps);
                        }
                    }
                    rec.barrier();
                };
                norm_qk(&mut rec, false);
                for (b, s) in slots.iter().enumerate() {
                    rec.rope_ext(
                        &self.q,
                        (b * qd as usize) as u64,
                        &self.k,
                        (b * kv_dim) as u64,
                        &self.rope_factors,
                        *use_rope_factors,
                        c.n_head as u32,
                        *n_head_kv,
                        c.head_dim as u32,
                        *n_rot,
                        (s.pos as i64 + s.rope_delta) as u32,
                        *rope_base,
                        c.rope_mode,
                    );
                }
                rec.barrier();
                norm_qk(&mut rec, true);
                self.grow_queries(&mut rec, qd, slots.iter().map(|s| (s.pos as i64 + s.rope_delta) as usize));
                let kv_buf = &self.kv[*kv_layer_idx];
                for (b, s) in slots.iter().enumerate() {
                    rec.kv_write(
                        &self.k,
                        (b * kv_dim) as u64,
                        &self.v,
                        (b * kv_dim) as u64,
                        kv_buf,
                        0,
                        self.pt_for(*sliding_window),
                        pt_offs[b],
                        s.pos as u32,
                        kv_dim as u32,
                        c.head_dim as u32,
                    );
                }
                rec.barrier();
                rec.set_attn_sinks(attn_sinks.as_ref());
                for (b, s) in slots.iter().enumerate() {
                    rec.attention_swa(
                        &self.q,
                        (b * qd as usize) as u64,
                        kv_buf,
                        0,
                        self.pt_for(*sliding_window),
                        pt_offs[b],
                        &self.attn,
                        (b * qd as usize) as u64,
                        c.n_head as u32,
                        *n_head_kv,
                        c.head_dim as u32,
                        s.pos as u32,
                        *sliding_window,
                    );
                }
                rec.set_attn_sinks(None);
                rec.barrier();
                self.record_attn_out(
                    &mut rec,
                    wo,
                    bo.as_ref(),
                    *gated_q || attn_gate_w.is_some(),
                    head_gate_w.is_some(),
                    batch,
                    true,
                );
            }
            let last = if hands_over { LastLayer::Add } else { LastLayer::Norm(&self.xn) };
            self.record_layer_tail(&mut rec, li, slots.len(), true, None, last)?;
        }
        if hands_over {
            self.hand_over.resize(slots.len() * c.n_embd, 0.0);
            rec.finish_and_read(&mut [(&self.x, 0, bytemuck::cast_slice_mut(&mut self.hand_over))])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            return Ok(Some(Vec::new()));
        }

        // Output logits for all B slots using cached multi-slot buffer (zero per-step VRAM allocs)
        let lbuf = if slots.len() > 2 {
            &self.multi_logits_buf.as_ref().unwrap().1
        } else {
            &self.logits_buf2
        };
        self.record_lm_head(&mut rec, &self.xn, 0, lbuf, batch, true);
        match &mut self.slot_hiddens {
            Some(h) => rec.finish_and_read(&mut [(&self.xn, 0, bytemuck::cast_slice_mut(h))]),
            None => rec.finish_and_wait(),
        }
        .map_err(|e| EngineError::Backend(e.to_string()))?;

        let mut all = vec![0f32; slots.len() * c.n_vocab];
        self.ctx
            .download(lbuf, 0, bytemuck::cast_slice_mut(&mut all))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let out: Vec<Vec<f32>> = all.chunks_exact(c.n_vocab).map(|ch| ch.to_vec()).collect();
        Ok(Some(out))
    }

    fn has_token_table(&self) -> bool {
        self.span.start == 0 || self.output.is_none()
    }

    fn has_layer(&self, layer: usize) -> bool {
        self.span.contains(&layer)
    }

    fn token_table(&self) -> Option<Table> {
        let e = &self.embd;
        Some((Arc::clone(&self.ctx), Arc::clone(&e.buf), e.ty, e.k, e.m))
    }

    fn run_part(
        &mut self,
        tokens: &[u32],
        rows: Option<&[f32]>,
        pos: usize,
        page_table: &[u32],
        out: Out,
        argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        if let ([tok], false) = (tokens, self.cfg.spec().batched_decode) {
            return self.forward_inner(rows.is_none().then_some(*tok), rows, pos, page_table, out, argmax);
        }
        self.start_part(tokens, rows, page_table)?;
        self.forward_batch_chunk(tokens, pos, out, None)?;
        Ok(if argmax { self.logits_argmax() } else { None })
    }

    fn run_last(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos: usize,
        page_table: &[u32],
        out: Out,
        collect: Option<&mut Vec<Vec<f32>>>,
        tail: usize,
    ) -> Result<(), EngineError> {
        if collect.is_none() {
            return self.run_part(tokens, Some(rows), pos, page_table, out, false).map(|_| ());
        }
        self.start_part(tokens, Some(rows), page_table)?;
        self.hidden_tail = (tail < tokens.len()).then_some(tail);
        let r = self.forward_batch_chunk(tokens, pos, out, collect);
        self.hidden_tail = None;
        r
    }

    fn part_logits(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos: usize,
        page_table: &[u32],
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        self.start_part(tokens, Some(rows), page_table)?;
        self.ensure_batch_logits()?;
        self.batch_logits_chunk(tokens, pos, &mut Vec::new(), f)
    }

    fn hand_over(&mut self) -> &mut Vec<f32> {
        &mut self.hand_over
    }

    fn batch_rows(&self, pos: usize) -> usize {
        self.pacer.rows(self.prefill_chunk_tokens(), pos)
    }

    fn device_name(&self) -> String {
        self.ctx.device_name().to_string()
    }

    fn has_kv(&self, layer: usize) -> bool {
        self.kv_page_words[layer] > 0
    }

    fn can_verify(&mut self, n: usize) -> bool {
        (2..=max_verify()).contains(&n)
    }
}

impl VkExec {
    /// Image rows look both ways: every one attends to keys written by the same pass.
    fn image_both_ways(&self) -> bool {
        self.cfg.image_bidirectional() && !self.media_audio
    }

    fn start_part(&mut self, tokens: &[u32], rows: Option<&[f32]>, page_table: &[u32]) -> Result<(), EngineError> {
        if page_table.len() > self.max_pages || tokens.len() > self.prefill_max {
            return Err(EngineError::Context("batch or page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        if let Some(r) = rows {
            self.ctx
                .upload(&self.x, 0, bytemuck::cast_slice(r))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn logits_argmax(&self) -> Option<u32> {
        self.logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
    }

    fn ensure_batch_logits(&mut self) -> Result<(), EngineError> {
        if self.batch_logits_buf.is_none() {
            let row = self.cfg.n_vocab * 4;
            let rows = (BATCH_LOGITS_BYTES / row).clamp(1, self.prefill_max);
            let buf = self
                .ctx
                .create_device_buffer((rows * row) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.batch_logits_buf = Some((rows, buf));
        }
        Ok(())
    }
}

impl VkExec {
    /// Copies the working recurrent state to (`to_slot`) or from slot `id`'s state buffers.
    fn copy_slot_state(&self, id: usize, to_slot: bool) -> Result<(), EngineError> {
        let Some(Some(slot)) = self.slot_states.get(id) else {
            return Err(EngineError::Backend(format!("recurrent slot {id} not allocated")));
        };
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        let mut idx = 0usize;
        for l in &self.layers {
            let mut cp = |work: &Buffer, held: &Buffer| {
                if to_slot {
                    rec.copy_buf_bytes(work, held, work.size())
                } else {
                    rec.copy_buf_bytes(held, work, work.size())
                }
            };
            match &l.mixer {
                VkMixer::ShortConv { state, .. } => {
                    cp(state, &slot[idx].0);
                    idx += 1;
                }
                VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    cp(conv_state, &slot[idx].0);
                    cp(ssm_state, slot[idx].1.as_ref().unwrap());
                    idx += 1;
                }
                VkMixer::FullAttn { .. } => {}
            }
        }
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))
    }
}

impl VkExec {
    fn ensure_rec_snaps(&mut self) -> Result<(), EngineError> {
        if self.rec_snaps.is_none() {
            let mut snaps = Vec::new();
            for l in &self.layers {
                match &l.mixer {
                    VkMixer::ShortConv { state, .. } => {
                        let b = self
                            .ctx
                            .create_device_buffer((max_verify() - 1) as u64 * state.size())
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                        snaps.push((b, None));
                    }
                    VkMixer::DeltaNet { conv_state, ssm_state, .. } => {
                        // MAX_VERIFY - 1 rollback slots (after each verified token but the last).
                        let n = (max_verify() - 1) as u64;
                        let b1 = self
                            .ctx
                            .create_device_buffer(n * conv_state.size())
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                        let b2 = self
                            .ctx
                            .create_device_buffer(n * ssm_state.size())
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                        snaps.push((b1, Some(b2)));
                    }
                    VkMixer::FullAttn { .. } => {}
                }
            }
            self.rec_snaps = Some(snaps);
        }
        Ok(())
    }

    /// One decode step of several sequences through the batched layer loop (the path Gemma 4 decodes
    /// with): row `b` is slot `b`'s token, and RoPE, the KV write and attention use that slot's
    /// position and page table (already uploaded, packed at `pt_offs`).
    fn forward_multi_slot_batched(
        &mut self,
        slots: &[SlotStep<'_>],
        rows: Option<&[f32]>,
        pt_offs: &[u64],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let toks: Vec<u32> = slots.iter().map(|s| s.token).collect();
        self.slot_rows = slots
            .iter()
            .zip(pt_offs)
            .map(|(s, &pt_off)| SlotRow {
                pos: s.pos as u32,
                pt_off,
                rope_pos: (s.pos as i64 + s.rope_delta) as u32,
            })
            .collect();
        let r = self.record_slot_rows(&toks, rows);
        self.slot_rows.clear();
        r
    }

    fn record_slot_rows(&mut self, toks: &[u32], rows: Option<&[f32]>) -> Result<Vec<Vec<f32>>, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let c = &self.cfg;
        let batch = toks.len() as u32;
        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_attn_softcap(c.attn_softcap);
        rec.set_attn_vis_end(0);
        rec.set_defer_barriers(true);
        // Every row is a single-token decode: split-K attention keeps long contexts fast.
        rec.set_attn_split(true);
        if let Some(r) = rows {
            rec.update(&self.x, 0, bytemuck::cast_slice(r));
        }
        self.record_batch_layers(&mut rec, toks, 0, false, self.span.clone(), LastFfn::All)?;
        if self.span.end < self.layers.len() {
            self.hand_over.resize(toks.len() * c.n_embd, 0.0);
            rec.finish_and_read(&mut [(&self.x, 0, bytemuck::cast_slice_mut(&mut self.hand_over))])
                .map_err(be)?;
            return Ok(Vec::new());
        }
        let lbuf = if toks.len() > 2 {
            &self.multi_logits_buf.as_ref().unwrap().1
        } else {
            &self.logits_buf2
        };
        rec.rms_norm_batch(&self.x, 0, &self.out_norm, 0, &self.xn, 0, c.n_embd as u32, c.eps, batch);
        rec.barrier();
        self.record_lm_head(&mut rec, &self.xn, 0, lbuf, batch, true);
        rec.finish_and_wait().map_err(be)?;
        let mut all = vec![0f32; toks.len() * c.n_vocab];
        self.ctx.download(lbuf, 0, bytemuck::cast_slice_mut(&mut all)).map_err(be)?;
        Ok(all.chunks_exact(c.n_vocab).map(|ch| ch.to_vec()).collect())
    }

    /// What the last layers of this model have to compute of a prompt, when that is less than all of it.
    fn prefill_rows_needed(&self) -> Option<crate::swa_pool::PrefillRows> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Rows that are read elsewhere, or a layer range that is not the whole model: every layer runs.
        let whole = self.span.start == 0 && self.span.end == self.layers.len();
        let plain = self.tap_buf.is_none() && self.image_batch.is_none() && self.slot_rows.is_empty() && !self.denoising;
        if !whole
            || !plain
            || self.cfg.spec().batched_decode
            || *OFF.get_or_init(|| std::env::var("OCAK_PREFILL_CONE").is_ok_and(|v| v == "0"))
        {
            return None;
        }
        crate::swa_pool::PrefillRows::new(&self.swa.as_ref()?.plan, &self.cfg.layer_kinds)
    }

    /// Runs the layers `l0..end` of a batch in submits that stay short, up to the last ones that fit in one, which the
    /// caller records with what follows them; returns the first of those.
    fn submit_layers(&mut self, chunk: &[u32], pos0: usize, mut l0: usize, end: usize) -> Result<usize, EngineError> {
        // Small batches (decode-time verify / commit) stay in one submit unless the context makes them slow: each extra
        // submit costs a CPU-GPU round trip.
        let split = chunk.len() > 1;
        // A batch costs about 64 rows' worth of attention on top of its own rows.
        let (rows, most) = match chunk.len() {
            n @ 0..=63 => (n + 64, self.layers.len()),
            n => (n + 64, LAYERS_PER_SUBMIT),
        };
        let keys = pos0 + chunk.len();
        while split && end - l0 > self.pacer.layers_up_to(rows, keys, most) {
            let n = self.pacer.layers_up_to(rows, keys, most);
            let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_attn_softcap(self.cfg.attn_softcap);
            rec.set_attn_vis_end(self.image_vis_end);
            rec.set_defer_barriers(true);
            rec.set_attn_split(false);
            self.record_batch_layers(&mut rec, chunk, pos0, false, l0..l0 + n, LastFfn::All)?;
            let t0 = std::time::Instant::now();
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            self.pacer.record(n, rows, keys, t0.elapsed());
            l0 += n;
        }
        Ok(l0)
    }

    /// Moves row `row` of a batch to row 0, with its per-layer inputs for `layers`, to go on with that row alone.
    fn record_keep_row(&self, rec: &mut ocak_vk::Recorder<'_>, row: usize, layers: std::ops::Range<usize>) {
        let (ne, d) = (self.cfg.n_embd, self.cfg.per_layer_dim);
        rec.copy(&self.x, (row * ne) as u64, &self.x, 0, ne as u32);
        if self.ple_tok.is_some() {
            for l in layers {
                let at = l * self.prefill_max * d;
                rec.copy(&self.ple_buf, (at + row * d) as u64, &self.ple_buf, at as u64, d as u32);
            }
        }
        rec.barrier();
    }

    fn forward_batch_chunk(
        &mut self,
        chunk: &[u32],
        pos0: usize,
        out: Out,
        mut collect_hiddens: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let ne = c.n_embd as u32;
        let hands_over = self.span.end < self.layers.len();
        let n_layer = self.prefill_stop.unwrap_or(self.span.end);
        let mut l0 = self.span.start;
        // OCAK_VK_TRACE_LAYERS=1: one submit per layer, printing the residual stream's statistics of the last token.
        if std::env::var_os("OCAK_VK_TRACE_LAYERS").is_some() {
            let last = chunk.len() - 1;
            for li in l0..n_layer {
                let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.set_attn_softcap(self.cfg.attn_softcap);
                rec.set_attn_vis_end(self.image_vis_end);
                rec.set_defer_barriers(true);
                rec.set_attn_split(false);
                self.record_batch_layers(&mut rec, chunk, pos0, false, li..li + 1, LastFfn::All)?;
                rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                let mut row = vec![0f32; c.n_embd];
                self.ctx
                    .download(&self.x, (last * c.n_embd * 4) as u64, bytemuck::cast_slice_mut(&mut row))
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                let amax = row.iter().fold(0f32, |a, v| a.max(v.abs()));
                let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt();
                eprintln!(
                    "[trace] L{li:02} max|x|={amax:.3} rms={rms:.3} nan={}",
                    row.iter().filter(|v| !v.is_finite()).count()
                );
            }
            l0 = n_layer;
        }
        // Gemma 4 E2B / E4B: the last layers only read the KV cache of earlier ones, so they run for the prompt's last token
        // alone, and not at all when nothing reads this chunk's output.
        let readers = self.cfg.first_kv_reader();
        let last_alone = l0 == self.span.start
            && readers < n_layer
            && chunk.len() > 1
            && collect_hiddens.is_none()
            && self.tap_buf.is_none()
            && self.image_batch.is_none();
        l0 = self.submit_layers(chunk, pos0, l0, if last_alone { readers } else { n_layer })?;
        let c = &self.cfg;
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        // Batched-decode architectures decode through this path with batch 1: keep split-K attention for long contexts.
        rec.set_attn_split(chunk.len() == 1 && self.cfg.spec().batched_decode);
        let last_ffn = if hands_over || collect_hiddens.is_some() || chunk.len() < 2 || c.spec().batched_decode {
            LastFfn::All
        } else if out.logits || out.hidden {
            LastFfn::LastRow
        } else {
            LastFfn::Skip
        };
        // A one-token batched decode step submits the first layers early, like `forward_inner`.
        let early = vk_split_layer(self.span.len()).map(|l| self.span.start + l);
        match early.filter(|&sp| chunk.len() == 1 && c.spec().batched_decode && sp > l0 && sp < n_layer) {
            Some(sp) => {
                self.record_batch_layers(&mut rec, chunk, pos0, false, l0..sp, last_ffn)?;
                rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
                self.record_batch_layers(&mut rec, chunk, pos0, false, sp..n_layer, last_ffn)?;
            }
            None if last_alone => {
                self.record_batch_layers(&mut rec, chunk, pos0, false, l0..readers, LastFfn::All)?;
                if out.logits || out.hidden {
                    let last = chunk.len() - 1;
                    self.record_keep_row(&mut rec, last, readers..n_layer);
                    rec.set_attn_split(true);
                    self.record_batch_layers(&mut rec, &chunk[last..], pos0 + last, false, readers..n_layer, LastFfn::All)?;
                }
            }
            None => self.record_batch_layers(&mut rec, chunk, pos0, false, l0..n_layer, last_ffn)?,
        }

        let last_off = if last_alone { 0 } else { ((chunk.len() - 1) * c.n_embd) as u64 };
        if hands_over {
            let rows = chunk.len() * c.n_embd;
            self.hand_over.resize(rows, 0.0);
            rec.finish_and_read(&mut [(&self.x, 0, bytemuck::cast_slice_mut(&mut self.hand_over))])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.collect_taps(chunk.len())?;
            return Ok(());
        }
        if collect_hiddens.is_some() {
            rec.rms_norm_batch(&self.x, 0, &self.out_norm, 0, &self.xn, 0, ne, c.eps, chunk.len() as u32);
            rec.barrier();
            if out.logits {
                self.record_lm_head(&mut rec, &self.xn, last_off, &self.logits_buf, 1, false);
            }
        } else {
            if out.logits || out.hidden {
                rec.rms_norm(&self.x, last_off, &self.out_norm, 0, &self.hidden_buf, 0, ne, c.eps);
                rec.barrier();
            }
            if out.logits {
                self.record_lm_head(&mut rec, &self.hidden_buf, 0, &self.logits_buf, 1, false);
            }
        }
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;

        if let Some(h_out) = collect_hiddens.as_mut() {
            let rows = self.hidden_tail.unwrap_or(chunk.len()).min(chunk.len());
            let first = chunk.len() - rows;
            let mut batch_h = vec![0f32; rows * c.n_embd];
            self.ctx
                .download(&self.xn, (first * c.n_embd * 4) as u64, bytemuck::cast_slice_mut(&mut batch_h))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            if first > 0 {
                h_out.resize_with(h_out.len() + first, Vec::new);
            }
            for b in 0..rows {
                h_out.push(batch_h[b * c.n_embd..(b + 1) * c.n_embd].to_vec());
            }
            if out.hidden {
                let last = (rows - 1) * c.n_embd;
                self.hidden.copy_from_slice(&batch_h[last..last + c.n_embd]);
            }
        } else if out.hidden {
            self.ctx
                .download(&self.hidden_buf, 0, bytemuck::cast_slice_mut(&mut self.hidden))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        if out.logits {
            self.ctx
                .download(&self.logits_buf, 0, bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        self.collect_taps(chunk.len())?;
        Ok(())
    }

    /// One chunk of `forward_batch_logits`: all layers at once, then the LM head for as many rows at a time as
    /// `batch_logits_buf` holds.
    fn batch_logits_chunk(
        &mut self,
        chunk: &[u32],
        pos0: usize,
        host: &mut Vec<f32>,
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let l0 = self.submit_layers(chunk, pos0, self.span.start, self.layers.len())?;
        let (ne, nv) = (self.cfg.n_embd, self.cfg.n_vocab);
        let (cap, buf) = self.batch_logits_buf.as_ref().expect("made by forward_batch_logits");
        host.resize(chunk.len().min(*cap) * nv, 0.0);
        for first in (0..chunk.len()).step_by(*cap) {
            let n = (chunk.len() - first).min(*cap);
            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            if first == 0 {
                rec.set_attn_softcap(self.cfg.attn_softcap);
                rec.set_attn_vis_end(self.image_vis_end);
                rec.set_attn_split(chunk.len() == 1 && self.cfg.spec().batched_decode);
                self.record_batch_layers(&mut rec, chunk, pos0, false, l0..self.layers.len(), LastFfn::All)?;
                let rows = chunk.len() as u32;
                rec.rms_norm_batch(&self.x, 0, &self.out_norm, 0, &self.xn, 0, ne as u32, self.cfg.eps, rows);
                rec.barrier();
            }
            self.record_lm_head(&mut rec, &self.xn, (first * ne) as u64, buf, n as u32, true);
            let out = &mut host[..n * nv];
            rec.finish_and_read(&mut [(buf, 0, bytemuck::cast_slice_mut(out))]).map_err(be)?;
            for (t, row) in out.chunks_exact(nv).enumerate() {
                f(pos0 + first + t, row);
            }
        }
        Ok(())
    }

    fn collect_taps(&mut self, n: usize) -> Result<(), EngineError> {
        let Some(tbuf) = &self.tap_buf else { return Ok(()) };
        let nt = self.tap_layers.len();
        if nt == 0 || n == 0 {
            return Ok(());
        }
        let ne = self.cfg.n_embd;
        let stride_row = nt * ne;
        let base_len = self.tap_accum.len();
        self.tap_accum.resize(base_len + n * stride_row, 0.0);
        let mut tmp = vec![0f32; n * ne];
        for ti in 0..nt {
            let src_bytes = (ti * self.prefill_max * ne * 4) as u64;
            self.ctx
                .download(tbuf, src_bytes, bytemuck::cast_slice_mut(&mut tmp))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for r in 0..n {
                let dst = base_len + r * stride_row + ti * ne;
                self.tap_accum[dst..dst + ne].copy_from_slice(&tmp[r * ne..(r + 1) * ne]);
            }
        }
        self.trim_taps();
        Ok(())
    }

    /// Keeps the last `tap_max_rows` rows.
    fn trim_taps(&mut self) {
        let max = self.tap_max_rows * self.tap_layers.len() * self.cfg.n_embd;
        if max > 0 && self.tap_accum.len() > max {
            self.tap_accum.drain(..self.tap_accum.len() - max);
        }
    }
}

#[cfg(test)]
mod tests;
