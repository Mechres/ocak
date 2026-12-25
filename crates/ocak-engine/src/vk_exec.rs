use crate::canvas::{CanvasGuess, CanvasStep};
use crate::config::{LayerKind, ModelConfig, PrismHadamardConfig};
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::copy_experts_first;
use crate::fit::{CpuSplit, Rates};
use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{Buffer, Recorder, VkContext, WType};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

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
const PREFILL_BATCH_MOE: usize = 2048;
/// VRAM left free next to the batch buffers of a MoE model.
const PREFILL_BATCH_MARGIN: u64 = 384 << 20;

/// Prompt batches below this read host-resident experts in place (`copy_experts_first`): break-even at about 190 tokens
/// for Qwen3-30B-A3B Q4_K_M, 220 for gpt-oss-20b, 270 for Gemma 4 26B.
const STAGE_MIN_ROWS: u32 = 160;

/// Prefill batch of a MoE model whose batch buffers take `row_bytes` per token, with `free` bytes of VRAM left.
/// `ring_chunk`: sliding-window layers keep a ring of pages, which has room for the window and this many tokens; a larger
/// batch would overwrite keys that its first rows still attend to.
fn moe_prefill_batch(free: u64, row_bytes: u64, ring_chunk: Option<usize>) -> usize {
    let mut pb = ring_chunk.map_or(PREFILL_BATCH_MOE, |c| c.min(PREFILL_BATCH_MOE));
    while pb > PREFILL_BATCH_TIGHT && pb as u64 * row_bytes + PREFILL_BATCH_MARGIN > free {
        pb /= 2;
    }
    pb
}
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

fn max_verify() -> usize {
    crate::exec::max_verify_override()
        .unwrap_or(DEFAULT_MAX_VERIFY)
        .max(DEFAULT_MAX_VERIFY)
}
const SLOW_PREFILL_CHUNK: usize = 16;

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

/// Times both ways of computing with weights in host memory on this machine (about 0.1 s), with the model's own FFN
/// matrices. Also returns the threads the CPU was fastest with: one per core usually, as memory is the limit.
fn measure_rates(ctx: &Arc<VkContext>, g: &GgufFile) -> Option<(Rates, rayon::ThreadPool)> {
    // More than any L3 cache holds.
    const CPU_BYTES: usize = 256 << 20;
    const COPY_BYTES: u64 = 64 << 20;
    let mut mats = Vec::new();
    let mut total = 0;
    for t in g.tensors.iter().filter(|t| t.name.ends_with(".ffn_up.weight")) {
        if total >= CPU_BYTES {
            break;
        }
        let raw = g.tensor_data(t);
        // The memory the CPU will read from in earnest; an error here also means the split cannot work.
        let mut sh = ctx.create_shared_buffer(raw.len() as u64).ok()?;
        sh.bytes_mut()[..raw.len()].copy_from_slice(raw);
        total += raw.len();
        mats.push((t, sh));
    }
    let k = mats.iter().map(|(t, _)| t.n_cols()).max()?;
    let m = mats.iter().map(|(t, _)| t.n_rows()).max()?;
    let x: Vec<f32> = (0..k).map(|i| (i % 101) as f32 * 0.01 - 0.5).collect();
    let mut y = vec![0f32; m];
    let threads = match std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n > 0 => vec![n],
        _ => {
            let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
            let mut v = vec![ocak_sysfs::physical_cores().unwrap_or(logical / 2).clamp(1, logical), logical];
            v.dedup();
            v
        }
    };
    let mut best: Option<(f64, rayon::ThreadPool)> = None;
    for n in threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("ocak-ffn-{i}"))
            .build()
            .ok()?;
        // Best of several: the model file may still be on its way into the page cache.
        let secs = (0..6)
            .map(|_| {
                let t0 = std::time::Instant::now();
                pool.install(|| {
                    for (t, sh) in &mats {
                        ocak_cpu::gemv::gemv(t.ty, sh.bytes(), &x[..t.n_cols()], &mut y[..t.n_rows()], t.n_cols(), t.n_rows());
                    }
                });
                t0.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        let rate = total as f64 / secs;
        // Threads beyond the cores take time from everything else: only for a real gain.
        if best.as_ref().is_none_or(|(r, _)| rate > r * 1.05) {
            best = Some((rate, pool));
        }
    }
    let (cpu, pool) = best?;
    let src = &mats[0].1;
    let n = src.buf.size().min(COPY_BYTES) & !3;
    let dst = ctx.create_device_buffer(n).ok()?;
    let mut secs = f64::MAX;
    for _ in 0..4 {
        let mut rec = ctx.try_begin().ok()?;
        rec.copy_buf_region(&src.buf, 0, &dst, 0, n);
        let t0 = std::time::Instant::now();
        rec.finish_and_wait().ok()?;
        secs = secs.min(t0.elapsed().as_secs_f64());
    }
    Some((
        Rates {
            cpu,
            pcie: n as f64 / secs,
        },
        pool,
    ))
}

/// An FFN matrix cut by neurons: the first ones in VRAM, then `pcie`, then `cpu` ones in host memory. Neurons are the rows
/// of gate and up, and the columns of down, whose rows are cut at block boundaries.
struct NeuronSplit {
    vram: WeightBuf,
    pcie: Option<WeightBuf>,
    cpu: WeightBuf,
    cpu_mem: ocak_vk::SharedBuffer,
}

fn upload_neuron_split(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    ti: &TensorInfo,
    sp: CpuSplit,
    by_cols: bool,
) -> Result<NeuronSplit, EngineError> {
    let (pcie, cpu) = (sp.pcie, sp.host - sp.pcie);
    let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let (k, m, rb) = (ti.n_cols(), ti.n_rows(), ti.row_bytes());
    let n_ff = if by_cols { k } else { m };
    let part = |r: std::ops::Range<usize>| -> std::borrow::Cow<[u8]> {
        if by_cols {
            let at = |n: usize| ti.ty.row_bytes(n).unwrap_or(0);
            let mut v = Vec::with_capacity((at(r.end) - at(r.start)) * m);
            for row in raw.chunks_exact(rb) {
                v.extend_from_slice(&row[at(r.start)..at(r.end)]);
            }
            v.into()
        } else {
            raw[r.start * rb..r.end * rb].into()
        }
    };
    let wb = |buf: Arc<Buffer>, n: usize| WeightBuf {
        buf,
        ty,
        k: if by_cols { n } else { k } as u32,
        m: if by_cols { m } else { n } as u32,
        hadamard: false,
        gdn_v_perm: false,
    };
    let host = |r: std::ops::Range<usize>| -> Result<ocak_vk::SharedBuffer, EngineError> {
        let b = part(r);
        let mut sh = ctx.create_shared_buffer(b.len() as u64).map_err(be)?;
        sh.bytes_mut()[..b.len()].copy_from_slice(&b);
        Ok(sh)
    };
    let (n0, n1) = (n_ff - cpu - pcie, n_ff - cpu);
    let b = part(0..n0);
    let dev = ctx.create_device_buffer(b.len() as u64).map_err(be)?;
    ctx.upload_async(&dev, 0, &b).map_err(be)?;
    let cpu_mem = host(n1..n_ff)?;
    Ok(NeuronSplit {
        vram: wb(Arc::new(dev), n0),
        pcie: if pcie > 0 { Some(wb(host(n0..n1)?.buf, pcie)) } else { None },
        cpu: wb(Arc::clone(&cpu_mem.buf), cpu),
        cpu_mem,
    })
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
    /// KV slot -> RoPE position offset (see `Executor::set_rope_delta`).
    rope_delta: i64,
    pending_image: Option<([i32; 3], Vec<f32>)>,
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

/// `rec.qmm` in groups of 8 rows, which is faster than the prompt tiles for a small matrix.
fn by_eight(rec: &mut Recorder<'_>, w: &WeightBuf, x: &Buffer, y: &Buffer, rows: u32) {
    for at in (0..rows).step_by(8) {
        let (from, to) = (at as u64 * w.k as u64, at as u64 * w.m as u64);
        rec.qmm(w.ty, &w.buf, 0, x, from, y, to, w.k, w.m, (rows - at).min(8));
    }
}

/// The low-rank adapter NVIDIA publishes for the drafting pass of its diffusion models (`linear_spec_lora`): it changes
/// the attention outputs so that more drafts are right.
struct Canvas {
    pre_norm: Buffer,
    /// Gate, up, down.
    ffn: [WeightBuf; 3],
    /// The embedding each position expected in the last step.
    soft: Buffer,
    /// For `CANVAS_ROWS` rows.
    logits: Buffer,
    list: Buffer,
    /// Best token, drawn token, entropy and list length of every position.
    res: Buffer,
}

/// Rows whose logits `denoise` computes together: all 256 would take 268 MB.
const CANVAS_ROWS: usize = 64;

impl Canvas {
    fn load(ctx: &Arc<VkContext>, g: &GgufFile, cfg: &ModelConfig, len: usize, most_ff: usize) -> Result<Self, EngineError> {
        let [norm, gate, up, down] = crate::canvas::self_conditioning(g, cfg.n_embd)?;
        if gate.n_rows() > most_ff {
            return Err(EngineError::Unsupported(format!("self_cond width {}", gate.n_rows())));
        }
        let mk = |n: usize| {
            ctx.create_device_buffer(n as u64 * 4)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        let rows = len.min(CANVAS_ROWS);
        Ok(Self {
            pre_norm: upload_f32(ctx, g, &norm.name)?,
            ffn: [
                upload_weight(ctx, g, gate, None)?,
                upload_weight(ctx, g, up, None)?,
                upload_weight(ctx, g, down, None)?,
            ],
            soft: mk(len * cfg.n_embd)?,
            logits: mk(rows * cfg.n_vocab)?,
            list: mk(rows * 2 * ocak_vk::CANVAS_LIST as usize)?,
            res: mk(len * 4)?,
        })
    }
}

struct MaskLora {
    /// Per layer the two factors, the scale being part of the second.
    layers: Vec<(WeightBuf, WeightBuf)>,
    mid: Buffer,
    out: Buffer,
}

impl MaskLora {
    /// From `linear_spec_lora/` beside the model or the folder `OCAK_SELF_DRAFT_LORA` (`0` = do not use one).
    fn load(ctx: &Arc<VkContext>, g: &GgufFile, cfg: &ModelConfig) -> Option<Self> {
        let dir = match std::env::var_os("OCAK_SELF_DRAFT_LORA") {
            Some(p) if p == "0" => return None,
            Some(p) => std::path::PathBuf::from(p),
            None => g.path.with_file_name("linear_spec_lora"),
        };
        let st = crate::safetensors::Safetensors::open(&dir.join("adapter_model.safetensors"))?;
        match st.and_then(|st| Self::read(ctx, &st, &dir, cfg)) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("ocak: the drafting adapter is not used: {e}");
                None
            }
        }
    }

    fn read(ctx: &Arc<VkContext>, st: &crate::safetensors::Safetensors, dir: &Path, cfg: &ModelConfig) -> Result<Self, String> {
        let json = std::fs::read(dir.join("adapter_config.json")).map_err(|e| format!("adapter_config.json: {e}"))?;
        let json: serde_json::Value = serde_json::from_slice(&json).map_err(|e| format!("adapter_config.json: {e}"))?;
        let (Some(alpha), Some(rank)) = (json["lora_alpha"].as_f64(), json["r"].as_u64().filter(|r| (1..=4096).contains(r))) else {
            return Err("adapter_config.json names no scale".into());
        };
        let (ne, na, rank) = (cfg.n_embd, cfg.n_head * cfg.head_dim, rank as usize);
        let scale = (alpha / rank as f64) as f32;
        let upload = |m: &crate::safetensors::Matrix, scale: f32| {
            let vals: Vec<u16> = (0..m.rows * m.cols)
                .map(|i| half::bf16::from_f32(m.at(i / m.cols, i % m.cols) * scale).to_bits())
                .collect();
            let buf = ctx
                .create_device_buffer_from_slice(bytemuck::cast_slice(&vals))
                .map_err(|e| e.to_string())?;
            Ok::<_, String>(WeightBuf {
                buf: Arc::new(buf),
                ty: WType::BF16,
                k: m.cols as u32,
                m: m.rows as u32,
                hadamard: false,
                gdn_v_perm: false,
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let name = |x: &str| format!("base_model.model.encoder.layers.{i}.self_attn.o_proj.lora_{x}.weight");
            let (a, b) = (st.matrix(&name("A"))?, st.matrix(&name("B"))?);
            if (a.rows, a.cols, b.rows, b.cols) != (rank, na, ne, rank) {
                return Err("it belongs to a model of another size".into());
            }
            layers.push((upload(&a, 1.0)?, upload(&b, scale)?));
        }
        let rows = |n: usize| ctx.create_device_buffer((max_verify() * n * 4) as u64).map_err(|e| e.to_string());
        Ok(Self {
            layers,
            mid: rows(rank)?,
            out: rows(ne)?,
        })
    }
}

fn upload_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Buffer, EngineError> {
    let ti = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
    let data = g.tensor_to_f32(ti);
    let buf = ctx
        .create_device_buffer((data.len() * 4) as u64)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(&data))
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(buf)
}

fn upload_weight(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    ti: &TensorInfo,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<WeightBuf, EngineError> {
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let buf = ctx
        .create_device_buffer_from_slice(raw)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
    let gdn_v_perm = hadamard && hdmd.is_some_and(|h| h.gdn_v_grouped && ti.name.contains(".ssm_out."));
    Ok(WeightBuf {
        buf: Arc::new(buf),
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
        hadamard,
        gdn_v_perm,
    })
}

/// Stand-in for a weight that is never read: zero rows, so a stray matvec would be an empty dispatch.
fn unused_weight(ctx: &Arc<VkContext>) -> Result<WeightBuf, EngineError> {
    Ok(WeightBuf {
        buf: Arc::new(ctx.create_device_buffer(256).map_err(|e| EngineError::Backend(e.to_string()))?),
        ty: WType::F32,
        k: 0,
        m: 0,
        hadamard: false,
        gdn_v_perm: false,
    })
}

/// Like `upload_weight`, but into host-visible memory (read by the GPU over PCIe) when `gtt` is set or the device
/// allocation fails.
fn upload_weight_p(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    gtt: bool,
    ti: &TensorInfo,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<WeightBuf, EngineError> {
    if !gtt {
        return upload_weight(ctx, g, ti, hdmd);
    }
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let buf = ctx
        .create_gtt_buffer_from_slice(g.tensor_data(ti))
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(WeightBuf {
        buf: Arc::new(buf),
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
        hadamard: hdmd.is_some_and(|h| h.needs_forward(&ti.name)),
        gdn_v_perm: false,
    })
}

/// Uploads a fused `[k, 2 * n_ff]` gate|up tensor (`glm4`, `phi3`) as two separate `[k, n_ff]` weights.
fn upload_weight_split_gate_up(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    gtt: bool,
    ti: &TensorInfo,
    n_ff: usize,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<(WeightBuf, WeightBuf), EngineError> {
    if ti.n_rows() != 2 * n_ff {
        return Err(EngineError::Unsupported(format!(
            "fused {} has {} rows (expected {})",
            ti.name,
            ti.n_rows(),
            2 * n_ff
        )));
    }
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let half = raw.len() / 2;
    let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
    let mk_part = |bytes: &[u8]| -> Result<WeightBuf, EngineError> {
        let buf = if gtt {
            ctx.create_gtt_buffer_from_slice(bytes)
                .map_err(|e| EngineError::Backend(e.to_string()))?
        } else {
            ctx.create_device_buffer_from_slice(bytes)
                .map_err(|e| EngineError::Backend(e.to_string()))?
        };
        Ok(WeightBuf {
            buf: Arc::new(buf),
            ty,
            k: ti.n_cols() as u32,
            m: n_ff as u32,
            hadamard,
            gdn_v_perm: false,
        })
    };
    Ok((mk_part(&raw[..half])?, mk_part(&raw[half..])?))
}

/// Uploads a stacked expert tensor (`[k, m, n_expert]`): `m` is the per-expert row count. In host-visible
/// memory when `gtt`, or when the device allocation fails.
fn upload_experts(ctx: &Arc<VkContext>, g: &GgufFile, ti: &TensorInfo, gtt: bool) -> Result<(WeightBuf, u64, bool), EngineError> {
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let (buf, in_gtt) = if gtt {
        (ctx.create_gtt_buffer_from_slice(raw), true)
    } else {
        match ctx.create_device_buffer_from_slice(raw) {
            Ok(b) => (Ok(b), false),
            Err(_) => (ctx.create_gtt_buffer_from_slice(raw), true),
        }
    };
    let buf = buf.map_err(|e| EngineError::Backend(e.to_string()))?;
    let m = ti.ne[1] as u32;
    Ok((
        WeightBuf {
            buf: Arc::new(buf),
            ty,
            k: ti.ne[0] as u32,
            m,
            hadamard: false,
            gdn_v_perm: false,
        },
        (ti.row_bytes() * m as usize) as u64,
        in_gtt,
    ))
}

/// `four`: the plane uses 4-bit blocks (5 words) instead of 8-bit ones (9 words).
fn dequant_q8_words(words: &[u32], head_dim: usize, n_kv_heads: usize, four: bool, out: &mut [f32]) {
    let pairs = head_dim / 2;
    let blocks = pairs.div_ceil(16);
    if four {
        // 4-bit blocks: 4 data words of 8 nibbles (stored q + 8) and the f32 scale word, 5 words per block.
        let head_words = blocks * 5;
        for h in 0..n_kv_heads {
            for blk in 0..blocks {
                let base = h * head_words + blk * 5;
                let d = f32::from_bits(words[base + 4]);
                for wi in 0..4 {
                    let packed = words[base + wi];
                    for j in 0..8 {
                        let e = blk * 32 + wi * 8 + j;
                        let idx = h * head_dim + e;
                        if e < head_dim && idx < out.len() {
                            out[idx] = (((packed >> (4 * j)) & 15) as i32 - 8) as f32 * d;
                        }
                    }
                }
            }
        }
        return;
    }
    let head_words = blocks * 9;
    for h in 0..n_kv_heads {
        for blk in 0..blocks {
            let base = h * head_words + blk * 9;
            let d = f32::from_bits(words[base + 8]);
            for wi in 0..8 {
                let packed = words[base + wi];
                for j in 0..4 {
                    let e = blk * 32 + wi * 4 + j;
                    let idx = h * head_dim + e;
                    if e < head_dim && idx < out.len() {
                        out[idx] = ((packed >> (8 * j)) as u8 as i8) as f32 * d;
                    }
                }
            }
        }
    }
}

/// 4-bit block as `kv_write.comp` makes it: the largest value at -7 or -8, whichever leaves the smaller error with its
/// least-squares scale.
fn quant_q4_block(x: &[f32; 32]) -> (f32, [i32; 32]) {
    let m = x.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    let (mut best, mut out) = (0f32, (1e-20, [0i32; 32]));
    if m.abs() > 1e-18 {
        for top in [7f32, 8.0] {
            let q = x.map(|v| (v * (-top / m)).round().clamp(-8.0, 7.0));
            let xq: f32 = x.iter().zip(&q).map(|(a, b)| a * b).sum();
            let qq: f32 = q.iter().map(|b| b * b).sum();
            if qq > 0.0 && xq * xq > best * qq {
                best = xq * xq / qq;
                out = (xq / qq, q.map(|v| v as i32));
            }
        }
    }
    out
}

fn quant_q8_words(vals: &[f32], head_dim: usize, n_kv_heads: usize, four: bool, out: &mut [u32]) {
    let pairs = head_dim / 2;
    let blocks = pairs.div_ceil(16);
    if four {
        let head_words = blocks * 5;
        for h in 0..n_kv_heads {
            for blk in 0..blocks {
                let base = h * head_words + blk * 5;
                let mut x = [0f32; 32];
                for (j, x) in x.iter_mut().enumerate() {
                    let i = h * head_dim + blk * 32 + j;
                    if blk * 32 + j < head_dim && i < vals.len() {
                        *x = vals[i];
                    }
                }
                let (d, q) = quant_q4_block(&x);
                out[base + 4] = d.to_bits();
                for wi in 0..4 {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        packed |= ((q[wi * 8 + j] + 8) as u32) << (4 * j);
                    }
                    out[base + wi] = packed;
                }
            }
        }
        return;
    }
    let head_words = blocks * 9;
    for h in 0..n_kv_heads {
        for blk in 0..blocks {
            let base = h * head_words + blk * 9;
            let mut amax = 0f32;
            for j in 0..32 {
                let i = h * head_dim + blk * 32 + j;
                if blk * 32 + j < head_dim && i < vals.len() {
                    amax = amax.max(vals[i].abs());
                }
            }
            let d = (amax / 127.0).max(1e-20);
            out[base + 8] = d.to_bits();
            for wi in 0..8 {
                let mut packed = 0u32;
                for j in 0..4 {
                    let e = blk * 32 + wi * 4 + j;
                    let i = h * head_dim + e;
                    let q = if e < head_dim && i < vals.len() {
                        (vals[i] / d).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    packed |= ((q as u8) as u32) << (8 * j);
                }
                out[base + wi] = packed;
            }
        }
    }
}

fn req_tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))
}

/// (n_heads, head_dim) a QK-norm dispatch runs over: per head normally; OLMo 2 normalises the whole projection, which
/// is one "head" as wide as all heads together (its norm weights are `n_head * head_dim` long).
fn qk_norm_dims(c: &ModelConfig, n_heads: u32, head_dim: u32) -> (u32, u32) {
    if c.spec().qk_norm_full_proj {
        (1, n_heads * head_dim)
    } else {
        (n_heads, head_dim)
    }
}

/// What `Recorder::two_streams` does, in this order.
const STREAMS_MERGE: u32 = 1;
const STREAMS_START: u32 = 2;
const STREAMS_ROUTE: u32 = 4;
const STREAMS_MEAN: u32 = 8;

/// Pre-attention / pre-FFN norm: `out = rms_norm(x) * w`, or a plain copy for OLMo 2, whose sub-layers read the
/// raw residual stream. `batch` consecutive rows of `n` floats.
fn pre_norm(rec: &mut Recorder<'_>, c: &ModelConfig, x: &Buffer, x_off: u64, w: &Buffer, out: &Buffer, out_off: u64, n: u32, batch: u32) {
    if c.pre_norms {
        rec.rms_norm_batch(x, x_off, w, 0, out, out_off, n, c.eps, batch);
    } else {
        rec.copy(x, x_off, out, out_off, n * batch);
    }
}

/// Residual add followed by the pre-norm of the next sub-layer (`x += r; out = norm(x)`), fused unless the model has
/// no pre-norms.
fn add_pre_norm(
    rec: &mut Recorder<'_>,
    c: &ModelConfig,
    x: &Buffer,
    x_off: u64,
    r: &Buffer,
    r_off: u64,
    w: &Buffer,
    out: &Buffer,
    out_off: u64,
    n: u32,
    batch: u32,
) {
    if c.pre_norms {
        rec.add_rms_norm_batch(x, x_off, r, r_off, w, 0, out, out_off, n, c.eps, batch);
    } else {
        rec.add(x, x_off, r, r_off, n * batch);
        rec.barrier();
        rec.copy(x, x_off, out, out_off, n * batch);
    }
}

impl VkExec {
    pub fn new(
        g: Arc<GgufFile>,
        cfg: ModelConfig,
        n_pages: usize,
        moe_gtt_layers: usize,
        swa_plan: Option<crate::swa_pool::SwaPlan>,
    ) -> Result<Self, EngineError> {
        // Heads above 256 go through `attention_wide` (up to `max_head_dim`).
        let max_hd = cfg.spec().max_head_dim;
        if cfg.head_dim > max_hd {
            return Err(EngineError::Unsupported(format!(
                "attention.comp shader supports head_dim <= {max_hd} (got {})",
                cfg.head_dim
            )));
        }
        g.prefetch_background();
        let ctx = VkContext::new().map_err(|e| EngineError::Backend(e.to_string()))?;
        let moe_fits_512 = cfg.moe.is_some() && moe_gtt_layers == 0 && g.file_len().saturating_add(2048 << 20) <= ctx.vram_bytes();
        let mk = |elems: usize| -> Result<Buffer, EngineError> {
            ctx.create_device_buffer((elems.max(4) * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        // Expert staging buffers for the grouped prefill matmuls are reserved first, while VRAM is still free.
        let g4_moe = cfg.moe.is_some_and(|m| m.gemma4);
        let stage_names: [&str; 3] = if g4_moe {
            ["ffn_gate_up_exps.weight", "ffn_down_exps.weight", ""]
        } else {
            ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
        };
        let uma = crate::gpu_mem::is_uma(&ctx);
        // Qwen3-MoE / Gemma 4 MoE with host-resident experts: keep fewer layers fully resident and give the others a VRAM expert
        // cache (same total VRAM), see `expert_cache`. On UMA (APU / integrated GPU), VRAM and GTT are the same
        // physical system RAM, so caching or staging GTT experts into "VRAM" only wastes RAM and bandwidth.
        let (resident_layers, cache_slots) = match (&cfg.moe, g4_moe) {
            // A canvas is too many tokens for the cache.
            (Some(m), _) if moe_gtt_layers > 0 && !uma && cfg.canvas.is_none() => crate::expert_cache::plan(
                true,
                crate::expert_cache::TARGET_QWEN3_GEMMA4,
                cfg.n_layer,
                cfg.n_layer.saturating_sub(moe_gtt_layers),
                m.n_expert,
                m.n_used,
                None,
            ),
            _ => (cfg.n_layer.saturating_sub(moe_gtt_layers), 0),
        };
        if cache_slots > 0 {
            eprintln!(
                "ocak: expert cache: {} layers with {cache_slots} of {} experts in VRAM, {resident_layers} layers fully resident",
                cfg.n_layer - resident_layers,
                cfg.moe.as_ref().map_or(0, |m| m.n_expert)
            );
        }
        let moe_gtt_layers = cfg.n_layer - resident_layers;
        let moe_stage: Option<[Buffer; 3]> = if moe_gtt_layers > 0 && cfg.moe.is_some() && !uma {
            let mx = |name: &str| {
                (0..cfg.n_layer)
                    .filter_map(|i| g.tensor(&format!("blk.{i}.{name}")))
                    .map(|t| t.n_bytes)
                    .max()
                    .unwrap_or(0)
                    .max(4)
            };
            let mkb = |n: u64| ctx.create_device_buffer(n).ok();
            match (mkb(mx(stage_names[0])), mkb(mx(stage_names[1])), mkb(mx(stage_names[2]))) {
                (Some(a), Some(b), Some(d)) => Some([a, b, d]),
                _ => None,
            }
        } else {
            None
        };
        let mut layers: Vec<VkLayer> = Vec::with_capacity(cfg.n_layer);
        let mut max_conv_ch = 4usize;
        let mut max_v_dim = 4usize;
        let mut max_v_heads = 4usize;
        let hdmd = cfg.hadamard.as_ref();
        let hdmd_block_size = hdmd.map_or(0, |h| h.block_size as u32);
        let mut hdmd_signs: HashMap<u32, Arc<Buffer>> = HashMap::new();
        if let Some(h) = hdmd {
            for (&width, vals) in &h.signs {
                let bytes = bytemuck::cast_slice(vals);
                let buf = ctx
                    .create_device_buffer(bytes.len() as u64)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                ctx.upload(&buf, 0, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
                hdmd_signs.insert(width as u32, Arc::new(buf));
            }
        }
        let embd_inv_hadamard = hdmd.is_some_and(|h| h.needs_inverse("token_embd.weight"));

        // Weights that do not fit in free VRAM (minus room for KV cache, activations and the tables below) stay in
        // host-visible memory from some layer on: slower (read over PCIe every token) but it runs.
        // An untied token_embd is only gathered (one row per token), so a large one stays in host-visible
        // memory instead of taking 400-550 MiB of VRAM; so does Gemma 4's per-layer token table (1.5-1.8 GiB on
        // E2B / E4B, ~7 KB read per token). `OCAK_EMBD_VRAM=1` keeps both on the device.
        let embd_ti = req_tensor(&g, "token_embd.weight")?;
        let embd_gtt = crate::fit::table_in_host(&cfg, embd_ti);
        let ple_gtt = g
            .tensor("per_layer_token_embd.weight")
            .is_some_and(|t| crate::fit::table_in_host(&cfg, t));
        let mut cpu_split = None;
        let mut cpu_pool = None;
        let first_gtt_layer = if cfg.moe.is_some() {
            cfg.n_layer
        } else {
            let need = crate::fit::DenseLayout::new(&g, &cfg, swa_plan.as_ref(), n_pages);
            let discrete_reserve = need.reserve();
            // On an APU / integrated GPU, weights and KV share system RAM: reserve the KV cache + 512 MiB (at least
            // 768 MiB) so weights do not crowd out the KV cache or the desktop compositor.
            let uma_reserve = if std::env::var("OCAK_VRAM_RESERVE_MB").is_ok_and(|v| v.parse::<u64>().is_ok()) {
                discrete_reserve
            } else {
                discrete_reserve.max(768u64 << 20)
            };
            let (free, reserve) = match crate::gpu_mem::amd_telemetry(&ctx) {
                // On an APU, RADV splits unified memory into a DEVICE_LOCAL heap (ctx.vram_bytes()) and a smaller
                // non-device-local heap. Cap device-local weight placement by both the Vulkan DEVICE_LOCAL heap
                // (minus already-used carve-out) and effective free RAM.
                Some(t) if t.is_apu() => (
                    ctx.vram_bytes().saturating_sub(t.vram_used_bytes).min(t.effective_free_bytes()),
                    uma_reserve,
                ),
                Some(t) => (t.vram_total_bytes.saturating_sub(t.vram_used_bytes), discrete_reserve),
                // Other GPUs: the driver's memory budget (system RAM on an integrated GPU).
                None => match crate::gpu_mem::free_vram(&ctx) {
                    Some(f) if ctx.is_integrated() => (f, uma_reserve),
                    Some(f) => (f, discrete_reserve),
                    None => (u64::MAX, discrete_reserve),
                },
            };
            let mut first = need.first_host_layer(free, reserve);
            // Rather than leaving whole layers in host memory, let the CPU compute a part of every FFN when that is faster.
            // `OCAK_CPU_FFN=0` never does, `1` does whenever it is possible.
            let choice = std::env::var("OCAK_CPU_FFN").ok();
            let force = choice.as_deref().is_some_and(|v| v != "0");
            let may = choice.as_deref() != Some("0") && !crate::gpu_mem::is_uma(&ctx) && crate::fit::cpu_split_ok(&g, &cfg);
            #[cfg(test)]
            let given = TEST_CPU_SPLIT.get();
            #[cfg(not(test))]
            let given: Option<CpuSplit> = None;
            if given.is_some() || (first < cfg.n_layer && may) {
                if let Some((rates, pool)) = measure_rates(&ctx, &g) {
                    if let Some(sp) = given.or_else(|| need.cpu_split(free, reserve, cfg.n_ff, rates, force)) {
                        eprintln!(
                            "ocak: weights exceed free VRAM: the CPU helps with every layer ({} of {} FFN neurons, {} more over PCIe; \
                             CPU {:.0} GB/s, PCIe {:.0} GB/s)",
                            sp.host - sp.pcie,
                            cfg.n_ff,
                            sp.pcie,
                            rates.cpu / 1e9,
                            rates.pcie / 1e9
                        );
                        first = cfg.n_layer;
                        cpu_split = Some(sp);
                        cpu_pool = Some(pool);
                    }
                }
            }
            let hint = first < cfg.n_layer || cpu_split.is_some();
            if first < cfg.n_layer {
                eprintln!(
                    "ocak: weights exceed free VRAM: layers {first}.. ({} of {}) stay in host memory (slower)",
                    cfg.n_layer_phys - first,
                    cfg.n_layer_phys
                );
            }
            if hint {
                if let Some(s) = ocak_gguf::shrink::shrunk_header(&g) {
                    let small = crate::fit::DenseLayout::new(&s, &cfg, swa_plan.as_ref(), n_pages);
                    if small.first_host_layer(free, reserve) == cfg.n_layer {
                        eprintln!(
                            "ocak: a 3-bit copy would fit in VRAM, for some loss of quality: ocak shrink {}",
                            g.path.display()
                        );
                    }
                }
            }
            first
        };
        for (i, &kind) in cfg.layer_kinds.iter().enumerate() {
            let src = cfg.layer_src[i];
            let routers = if cfg.two_streams(i).is_some() {
                let r = |s: &str| -> Result<_, EngineError> {
                    let (w, b) = (format!("blk.{src}.{s}.weight"), format!("blk.{src}.{s}.bias"));
                    let rows = if cfg.mhc.as_ref().is_some_and(|m| m.fixed_identity) { 4 } else { 8 };
                    if req_tensor(&g, &w)?.n_elems() != (rows * 2 * cfg.n_embd) as u64 || req_tensor(&g, &b)?.n_elems() != rows as u64 {
                        return Err(EngineError::Unsupported(format!("{w} has the wrong size")));
                    }
                    Ok((upload_f32(&ctx, &g, &w)?, upload_f32(&ctx, &g, &b)?))
                };
                Some([r("hc_attn_fn")?, r("hc_ffn_fn")?])
            } else {
                None
            };
            if src != i {
                // A later visit of a looped layer: the same weights, its own KV cache or recurrent state.
                let phys: &VkLayer = &layers[src];
                let p = |s: &str| format!("blk.{src}.{s}");
                let mixer = match (kind, &phys.mixer) {
                    (
                        LayerKind::FullAttn { kv_layer_idx, .. },
                        VkMixer::FullAttn {
                            wq,
                            wk,
                            wv,
                            wo,
                            bq,
                            bk,
                            bv,
                            q_norm,
                            k_norm,
                            gated_q,
                            n_head_kv,
                            head_dim,
                            n_head,
                            n_rot,
                            writes_kv,
                            sliding_window,
                            rope_base,
                            use_rope_factors,
                            head_gate_w,
                            attn_gate_w,
                            ..
                        },
                    ) => VkMixer::FullAttn {
                        wq: wq.clone(),
                        wk: wk.clone(),
                        wv: wv.clone(),
                        wo: wo.clone(),
                        bq: if bq.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_q.bias"))?)
                        } else {
                            None
                        },
                        bk: if bk.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_k.bias"))?)
                        } else {
                            None
                        },
                        bv: if bv.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_v.bias"))?)
                        } else {
                            None
                        },
                        bo: None,
                        attn_sinks: None,
                        q_norm: if q_norm.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_q_norm.weight"))?)
                        } else {
                            None
                        },
                        k_norm: if k_norm.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_k_norm.weight"))?)
                        } else {
                            None
                        },
                        gated_q: *gated_q,
                        n_head_kv: *n_head_kv,
                        head_dim: *head_dim,
                        n_head: *n_head,
                        n_rot: *n_rot,
                        writes_kv: *writes_kv,
                        kv_layer_idx,
                        sliding_window: *sliding_window,
                        rope_base: *rope_base,
                        use_rope_factors: *use_rope_factors,
                        head_gate_w: head_gate_w.clone(),
                        attn_gate_w: attn_gate_w.clone(),
                    },
                    (
                        LayerKind::DeltaNet { .. },
                        VkMixer::DeltaNet {
                            wqkv,
                            wgate,
                            walpha,
                            wbeta,
                            wout,
                            conv_state,
                            ssm_state,
                            n_k_heads,
                            n_v_heads,
                            state_dim,
                            k_conv,
                            conv_ch,
                            ..
                        },
                    ) => {
                        let state = |like: &Buffer| -> Result<Buffer, EngineError> {
                            let b = ctx
                                .create_device_buffer(like.size())
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            ctx.zero_buffer(&b).map_err(|e| EngineError::Backend(e.to_string()))?;
                            Ok(b)
                        };
                        VkMixer::DeltaNet {
                            wqkv: wqkv.clone(),
                            wgate: wgate.clone(),
                            walpha: walpha.clone(),
                            wbeta: wbeta.clone(),
                            wout: wout.clone(),
                            conv_w: upload_f32(&ctx, &g, &p("ssm_conv1d.weight"))?,
                            dt_bias: upload_f32(&ctx, &g, &p("ssm_dt.bias"))?,
                            ssm_a: upload_f32(&ctx, &g, &p("ssm_a"))?,
                            ssm_norm: upload_f32(&ctx, &g, &p("ssm_norm.weight"))?,
                            conv_state: state(conv_state)?,
                            ssm_state: state(ssm_state)?,
                            n_k_heads: *n_k_heads,
                            n_v_heads: *n_v_heads,
                            state_dim: *state_dim,
                            k_conv: *k_conv,
                            conv_ch: *conv_ch,
                        }
                    }
                    _ => return Err(EngineError::Unsupported("looped layer kind".into())),
                };
                layers.push(VkLayer {
                    cpu_ffn: None,
                    attn_norm: if cfg.pre_norms {
                        upload_f32(&ctx, &g, &p("attn_norm.weight"))?
                    } else {
                        mk(1)?
                    },
                    ffn_norm: if cfg.pre_norms {
                        upload_f32(&ctx, &g, &p(&cfg.ffn_norm_suffix))?
                    } else {
                        mk(1)?
                    },
                    post_attn_norm: if cfg.has_post_norms {
                        Some(upload_f32(&ctx, &g, &p("post_attention_norm.weight"))?)
                    } else {
                        None
                    },
                    post_ffw_norm: if cfg.has_post_norms {
                        Some(upload_f32(&ctx, &g, &p("post_ffw_norm.weight"))?)
                    } else {
                        None
                    },
                    routers,
                    mixer,
                    gate: phys.gate.clone(),
                    up: phys.up.clone(),
                    down: phys.down.clone(),
                    moe: None,
                    ple: None,
                    out_scale: cfg.layer_out_scale.get(i).copied().unwrap_or(1.0),
                });
                continue;
            }
            let p = |s: &str| format!("blk.{i}.{s}");
            let layer_gtt = i >= first_gtt_layer;
            let mut cpu_ffn = None;
            let mixer = match kind {
                LayerKind::FullAttn {
                    n_head_kv,
                    head_dim,
                    n_head,
                    n_rot,
                    writes_kv,
                    gated_q,
                    qk_norm,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate,
                    attn_gate,
                } => {
                    let b = |s: &str| -> Result<Option<Buffer>, EngineError> {
                        if cfg.qkv_bias {
                            Ok(Some(upload_f32(&ctx, &g, &p(s))?))
                        } else {
                            Ok(None)
                        }
                    };
                    VkMixer::FullAttn {
                        wq: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        // Layers that read another layer's KV may omit K/V projections; Gemma 4 layers without a V
                        // projection use K as V (the same weights run twice).
                        // Gemma 4 layers that read another layer's KV never project K / V (every Gemma 4 step runs the
                        // batched layer loop, which checks `writes_kv`): a zero-row stand-in instead of the weights.
                        wk: match g.tensor(&p("attn_k.weight")) {
                            _ if cfg.spec().batched_decode && !writes_kv => unused_weight(&ctx)?,
                            Some(ti) => upload_weight_p(&ctx, &g, layer_gtt, ti, hdmd)?,
                            None => upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        },
                        wv: match g.tensor(&p("attn_v.weight")).or_else(|| g.tensor(&p("attn_k.weight"))) {
                            _ if cfg.spec().batched_decode && !writes_kv => unused_weight(&ctx)?,
                            Some(ti) => upload_weight_p(&ctx, &g, layer_gtt, ti, hdmd)?,
                            None => upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        },
                        wo: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_output.weight"))?, hdmd)?,
                        bq: b("attn_q.bias")?,
                        bk: b("attn_k.bias")?,
                        bv: b("attn_v.bias")?,
                        bo: b("attn_output.bias")?,
                        attn_sinks: g
                            .tensor(&p("attn_sinks.weight"))
                            .map(|_| upload_f32(&ctx, &g, &p("attn_sinks.weight")))
                            .transpose()?,
                        q_norm: if qk_norm {
                            // A non-default attention scale is folded into the query norm (see `ModelConfig::attn_scale`).
                            let mult = cfg.attn_scale.map_or(1.0, |sc| sc * (head_dim as f32).sqrt());
                            let mut w = g.tensor_to_f32(req_tensor(&g, &p("attn_q_norm.weight"))?);
                            w.iter_mut().for_each(|v| *v *= mult);
                            let buf = ctx
                                .create_device_buffer((w.len() * 4) as u64)
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            ctx.upload(&buf, 0, bytemuck::cast_slice(&w))
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            Some(buf)
                        } else {
                            None
                        },
                        k_norm: if qk_norm {
                            Some(upload_f32(&ctx, &g, &p("attn_k_norm.weight"))?)
                        } else {
                            None
                        },
                        gated_q,
                        n_head_kv: n_head_kv as u32,
                        head_dim: head_dim as u32,
                        n_head: n_head as u32,
                        n_rot: n_rot as u32,
                        writes_kv,
                        kv_layer_idx,
                        sliding_window: sliding_window as u32,
                        rope_base,
                        use_rope_factors,
                        head_gate_w: if head_gate {
                            Some(upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?)
                        } else {
                            None
                        },
                        attn_gate_w: if attn_gate {
                            Some(upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?)
                        } else {
                            None
                        },
                    }
                }
                LayerKind::ShortConv { l_cache } => {
                    let state = mk(cfg.n_embd * (l_cache - 1))?;
                    ctx.zero_buffer(&state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    VkMixer::ShortConv {
                        in_proj: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("shortconv.in_proj.weight"))?, hdmd)?,
                        out_proj: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("shortconv.out_proj.weight"))?, hdmd)?,
                        conv_w: upload_f32(&ctx, &g, &p("shortconv.conv.weight"))?,
                        state,
                        l_cache: l_cache as u32,
                    }
                }
                LayerKind::DeltaNet {
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                } => {
                    let conv_ch = (2 * n_k_heads + n_v_heads) * state_dim;
                    let v_dim = n_v_heads * state_dim;
                    max_conv_ch = max_conv_ch.max(conv_ch);
                    max_v_dim = max_v_dim.max(v_dim);
                    max_v_heads = max_v_heads.max(n_v_heads);
                    let conv_state = mk(conv_ch * (k_conv - 1))?;
                    let ssm_state = mk(n_v_heads * state_dim * state_dim)?;
                    ctx.zero_buffer(&conv_state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    ctx.zero_buffer(&ssm_state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    VkMixer::DeltaNet {
                        wqkv: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_qkv.weight"))?, hdmd)?,
                        wgate: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?,
                        walpha: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ssm_alpha.weight"))?, hdmd)?,
                        wbeta: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ssm_beta.weight"))?, hdmd)?,
                        wout: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ssm_out.weight"))?, hdmd)?,
                        conv_w: upload_f32(&ctx, &g, &p("ssm_conv1d.weight"))?,
                        dt_bias: upload_f32(&ctx, &g, &p("ssm_dt.bias"))?,
                        ssm_a: upload_f32(&ctx, &g, &p("ssm_a"))?,
                        ssm_norm: upload_f32(&ctx, &g, &p("ssm_norm.weight"))?,
                        conv_state,
                        ssm_state,
                        n_k_heads: n_k_heads as u32,
                        n_v_heads: n_v_heads as u32,
                        state_dim: state_dim as u32,
                        k_conv: k_conv as u32,
                        conv_ch: conv_ch as u32,
                    }
                }
            };
            let (gate, up, down, moe) = if g4_moe {
                // Gemma 4 MoE: dense MLP weights as usual, experts (fused gate|up, down) possibly in host memory.
                let gtt = i >= resident_layers;
                let (exp_gu, gu_slice, gu_gtt) = upload_experts(&ctx, &g, req_tensor(&g, &p("ffn_gate_up_exps.weight"))?, gtt)?;
                let (exp_down, d_slice, d_gtt) = upload_experts(&ctx, &g, req_tensor(&g, &p("ffn_down_exps.weight"))?, gtt)?;
                let rs = g.tensor_to_f32(req_tensor(&g, &p("ffn_gate_inp.scale"))?);
                let inv = 1.0 / (cfg.n_embd as f32).sqrt();
                let router_w: Vec<f32> = rs.iter().map(|v| v * inv).collect();
                let host_buf = |data: &[f32]| -> Result<Buffer, EngineError> {
                    let b = ctx
                        .create_device_buffer((data.len() * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    ctx.upload(&b, 0, bytemuck::cast_slice(data))
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    Ok(b)
                };
                (
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate.weight"))?, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up.weight"))?, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    Some(VkMoe {
                        g4: Some(VkG4Moe {
                            exp_gu,
                            exp_down,
                            gu_slice,
                            d_slice,
                            escale: upload_f32(&ctx, &g, &p("ffn_down_exps.scale"))?,
                            router_w: host_buf(&router_w)?,
                            pre2: upload_f32(&ctx, &g, &p("pre_ffw_norm_2.weight"))?,
                            post1: upload_f32(&ctx, &g, &p("post_ffw_norm_1.weight"))?,
                            post2: upload_f32(&ctx, &g, &p("post_ffw_norm_2.weight"))?,
                        }),
                        router: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate_inp.weight"))?, hdmd)?,
                        gate_inp_b: None,
                        gate_exps_b: None,
                        up_exps_b: None,
                        down_exps_b: None,
                        exp_probs_b: None,
                        shexp: None,
                        shexp_gate_inp: None,
                        g_slice: 0,
                        u_slice: 0,
                        d_slice: 0,
                        in_gtt: gu_gtt || d_gtt,
                        cache: if gtt && cache_slots > 0 && gu_gtt && d_gtt {
                            let n = cfg.moe.as_ref().map_or(0, |m| m.n_expert);
                            crate::expert_cache::ExpertCache::new(&ctx, &[gu_slice, d_slice], n, cache_slots)
                        } else {
                            None
                        },
                    }),
                )
            } else if let Some(m) = cfg.moe.filter(|m| i >= m.leading_dense) {
                // The last `moe_gtt_layers` layers keep their experts in host-visible memory.
                let gtt = i >= resident_layers;
                let (gate, g_slice, g_gtt) = upload_experts(&ctx, &g, req_tensor(&g, &p("ffn_gate_exps.weight"))?, gtt)?;
                let (up, u_slice, u_gtt) = upload_experts(&ctx, &g, req_tensor(&g, &p("ffn_up_exps.weight"))?, gtt)?;
                let (down, d_slice, d_gtt) = upload_experts(&ctx, &g, req_tensor(&g, &p("ffn_down_exps.weight"))?, gtt)?;
                let router = upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate_inp.weight"))?, hdmd)?;
                let exp_probs_b = if m.sigmoid && g.tensor(&p("exp_probs_b.bias")).is_some() {
                    Some(upload_f32(&ctx, &g, &p("exp_probs_b.bias"))?)
                } else {
                    None
                };
                let shexp = if m.n_ff_shexp > 0 {
                    Some([
                        upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate_shexp.weight"))?, hdmd)?,
                        upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up_shexp.weight"))?, hdmd)?,
                        upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down_shexp.weight"))?, hdmd)?,
                    ])
                } else {
                    None
                };
                let shexp_gate_inp = if shexp.is_some() {
                    g.tensor(&p("ffn_gate_inp_shexp.weight"))
                        .map(|ti| upload_weight_p(&ctx, &g, layer_gtt, ti, hdmd))
                        .transpose()?
                } else {
                    None
                };
                let gate_inp_b = g
                    .tensor(&p("ffn_gate_inp.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_gate_inp.bias")))
                    .transpose()?;
                let gate_exps_b = g
                    .tensor(&p("ffn_gate_exps.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_gate_exps.bias")))
                    .transpose()?;
                let up_exps_b = g
                    .tensor(&p("ffn_up_exps.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_up_exps.bias")))
                    .transpose()?;
                let down_exps_b = g
                    .tensor(&p("ffn_down_exps.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_down_exps.bias")))
                    .transpose()?;
                (
                    gate,
                    up,
                    down,
                    Some(VkMoe {
                        g4: None,
                        router,
                        gate_inp_b,
                        gate_exps_b,
                        up_exps_b,
                        down_exps_b,
                        exp_probs_b,
                        shexp,
                        shexp_gate_inp,
                        g_slice,
                        u_slice,
                        d_slice,
                        in_gtt: g_gtt || u_gtt || d_gtt,
                        cache: if gtt && cache_slots > 0 && g_gtt && u_gtt && d_gtt {
                            crate::expert_cache::ExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], m.n_expert, cache_slots)
                        } else {
                            None
                        },
                    }),
                )
            } else if let Some(sp) = cpu_split {
                let part = |n: &str, by_cols: bool| -> Result<_, EngineError> {
                    let ti = req_tensor(&g, &p(n))?;
                    Ok((upload_neuron_split(&ctx, &g, ti, sp, by_cols)?, ti.ty))
                };
                let (gs, gt) = part("ffn_gate.weight", false)?;
                let (us, ut) = part("ffn_up.weight", false)?;
                let (ds, dt) = part("ffn_down.weight", true)?;
                cpu_ffn = Some(CpuFfn {
                    neurons: sp.host - sp.pcie,
                    w: [gs.cpu_mem, us.cpu_mem, ds.cpu_mem],
                    ty: [gt, ut, dt],
                    gpu: [gs.cpu, us.cpu, ds.cpu],
                    pcie: match (gs.pcie, us.pcie, ds.pcie) {
                        (Some(a), Some(b), Some(c)) => Some([a, b, c]),
                        _ => None,
                    },
                });
                (gs.vram, us.vram, ds.vram, None)
            } else if let Some(gt) = g.tensor(&p("ffn_gate.weight")) {
                (
                    upload_weight_p(&ctx, &g, layer_gtt, gt, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up.weight"))?, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    None,
                )
            } else {
                let (gw, uw) = upload_weight_split_gate_up(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up.weight"))?, cfg.n_ff, hdmd)?;
                (
                    gw,
                    uw,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    None,
                )
            };
            layers.push(VkLayer {
                routers,
                cpu_ffn,
                // OLMo 2 has no pre-norms: placeholder buffers keep the layer struct uniform.
                attn_norm: if cfg.pre_norms {
                    upload_f32(&ctx, &g, &p("attn_norm.weight"))?
                } else {
                    mk(1)?
                },
                ffn_norm: if cfg.pre_norms {
                    upload_f32(&ctx, &g, &p(&cfg.ffn_norm_suffix))?
                } else {
                    mk(1)?
                },
                post_attn_norm: if cfg.has_post_norms {
                    Some(upload_f32(&ctx, &g, &p("post_attention_norm.weight"))?)
                } else {
                    None
                },
                post_ffw_norm: if cfg.has_post_norms {
                    Some(upload_f32(&ctx, &g, &p("post_ffw_norm.weight"))?)
                } else {
                    None
                },
                mixer,
                gate,
                up,
                down,
                moe,
                ple: if cfg.per_layer_dim > 0 {
                    Some(VkPle {
                        inp_gate: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("inp_gate.weight"))?, hdmd)?,
                        proj: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("proj.weight"))?, hdmd)?,
                        post_norm: upload_f32(&ctx, &g, &p("post_norm.weight"))?,
                    })
                } else {
                    None
                },
                out_scale: cfg.layer_out_scale.get(i).copied().unwrap_or(1.0),
            });
        }
        let embd = upload_weight_p(&ctx, &g, embd_gtt, embd_ti, hdmd)?;
        let out_norm = if cfg.logit_scale != 1.0 {
            // Logit multiplier (Muse Glimmer) folded into the final norm: the head is linear.
            let ti = g
                .tensor(&cfg.output_norm_name)
                .ok_or_else(|| EngineError::Unsupported(format!("missing {}", cfg.output_norm_name)))?;
            let data: Vec<f32> = g.tensor_to_f32(ti).iter().map(|v| v * cfg.logit_scale).collect();
            let buf = ctx
                .create_device_buffer((data.len() * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            ctx.upload(&buf, 0, bytemuck::cast_slice(&data))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            buf
        } else {
            upload_f32(&ctx, &g, &cfg.output_norm_name)?
        };
        let rope_factors = if let Some(f) = cfg.rope_factor_table(&g) {
            let buf = ctx
                .create_device_buffer((f.len() * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            ctx.upload(&buf, 0, bytemuck::cast_slice(&f))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            buf
        } else {
            mk(cfg.head_dim / 2)?
        };
        let output = if cfg.tied_output {
            None
        } else {
            Some(upload_weight(&ctx, &g, req_tensor(&g, "output.weight")?, hdmd)?)
        };

        // Per-layer paged KV cache: one buffer per KV layer (`kv_off = 0`).
        // On UMA (APU / integrated GPU), start with a 256-page (4096-token) pool and grow on demand
        // (unless `OCAK_KV_GROW=0`) so normal chats don't reserve 1.4-2.6 GiB upfront.
        let kv_gtt = std::env::var("OCAK_KV_GTT").is_ok();
        let kv_grow = match std::env::var("OCAK_KV_GROW").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => uma,
        };
        let kv_cap_pages = if kv_grow { n_pages.min(256).max(64.min(n_pages)) } else { n_pages };
        let mut kv: Vec<Buffer> = Vec::with_capacity(cfg.n_kv_layers);
        let mut kv_page_words: Vec<usize> = Vec::with_capacity(cfg.n_kv_layers);
        let mut kv_is_swa: Vec<bool> = Vec::with_capacity(cfg.n_kv_layers);
        let mut init_kv_bytes = 0u64;
        for (i, (nkv, hd)) in cfg.kv_layer_dims().into_iter().enumerate() {
            let pw = ocak_vk::kv_page_words(nkv, hd);
            let is_swa = swa_plan.as_ref().is_some_and(|p| p.layer_swa.get(i).copied().unwrap_or(false));
            let pages = if is_swa {
                swa_plan.as_ref().map_or(kv_cap_pages, |p| p.pool_pages())
            } else {
                kv_cap_pages
            };
            let bytes = ((pages * pw) as u64 * 4).max(16);
            let buf = if kv_gtt {
                ctx.create_gtt_buffer(bytes).map_err(|e| EngineError::Backend(e.to_string()))?
            } else {
                ctx.create_device_buffer(bytes).map_err(|e| EngineError::Backend(e.to_string()))?
            };
            init_kv_bytes += bytes;
            kv.push(buf);
            kv_page_words.push(pw);
            kv_is_swa.push(is_swa);
        }
        if kv_grow && kv_cap_pages < n_pages {
            eprintln!(
                "ocak: growable KV pool: {} tokens ({} MiB) initially, grows up to {} tokens",
                kv_cap_pages * 16,
                init_kv_bytes >> 20,
                n_pages * 16
            );
        }
        let qd = cfg.n_head * cfg.head_dim;
        let max_hdmd_k = cfg.n_embd.max(cfg.n_ff).max(qd).max(max_v_dim);
        // (experts, experts used per token, n_embd) of the MoE scratch buffers; zero for dense models.
        let moe_dims = cfg.moe.map_or((0, 0, 0), |m| (m.n_expert, m.n_used, cfg.n_embd));
        let scratch_ff = cfg.moe.map_or(cfg.n_ff, |m| m.scratch_ff(cfg.n_ff));
        let canvas = match &cfg.canvas {
            Some(c) => Some(Canvas::load(&ctx, &g, &cfg, c.len, scratch_ff)?),
            None => None,
        };
        // Everything large is allocated by now, so the free VRAM is what the batch buffers below can use.
        let pb = match crate::gpu_mem::free_vram(&ctx) {
            Some(free) if cfg.moe.is_some() => {
                let row_floats = (7 + cfg.n_deepstack.max(1)) * cfg.n_embd
                    + 5 * qd
                    + 2 * cfg.kv_dim()
                    + 3 * scratch_ff
                    + moe_dims.1 * moe_dims.2
                    + 2 * (moe_dims.0 + moe_dims.1)
                    + 3 * cfg.per_layer_dim * cfg.n_layer
                    + 2 * max_conv_ch
                    + 3 * max_v_dim
                    + 2 * max_v_heads;
                let pb = moe_prefill_batch(free, row_floats as u64 * 4, swa_plan.as_ref().map(|p| p.chunk));
                // An integrated GPU copies no experts, and is slow enough for one layer over 2048 rows to take seconds.
                if crate::gpu_mem::is_uma(&ctx) {
                    pb.min(PREFILL_BATCH)
                } else {
                    pb
                }
            }
            _ if g.file_len() <= ctx.vram_bytes() / 2 || moe_fits_512 => PREFILL_BATCH,
            _ => PREFILL_BATCH_TIGHT,
        };
        let head_gate_buf = mk(pb * cfg.n_head)?;
        let hdmd_buf = if hdmd.is_some() { mk(pb * max_hdmd_k)? } else { mk(4)? };
        // Gemma 4 per-layer embeddings: the model projection is split per layer (256 rows each) so every layer's
        // `[tok][256]` slice comes out of its own matmul.
        let (ple_tok, ple_proj, ple_proj_norm) = if cfg.per_layer_dim > 0 {
            let d = cfg.per_layer_dim;
            let tok = upload_weight_p(&ctx, &g, ple_gtt, req_tensor(&g, "per_layer_token_embd.weight")?, None)?;
            let mp = req_tensor(&g, "per_layer_model_proj.weight")?;
            let ty = WType::from_ggml(mp.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
            let rb = mp.row_bytes();
            let raw = g.tensor_data(mp);
            let mut per_layer = Vec::with_capacity(cfg.n_layer);
            for l in 0..cfg.n_layer {
                let slice = &raw[l * d * rb..(l + 1) * d * rb];
                let buf = ctx
                    .create_device_buffer(slice.len() as u64)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                ctx.upload_async(&buf, 0, slice).map_err(|e| EngineError::Backend(e.to_string()))?;
                per_layer.push(WeightBuf {
                    buf: Arc::new(buf),
                    ty,
                    k: mp.ne[0] as u32,
                    m: d as u32,
                    hadamard: false,
                    gdn_v_perm: false,
                });
            }
            (Some(tok), per_layer, Some(upload_f32(&ctx, &g, "per_layer_proj_norm.weight")?))
        } else {
            (None, Vec::new(), None)
        };
        let ple_total = cfg.per_layer_dim * cfg.n_layer;
        let ones = {
            // Unit norm weights: per-head norms (<= 512) and the embedding norm (Muse Glimmer).
            let n1 = cfg.n_embd.max(512);
            let b = mk(n1)?;
            ctx.upload(&b, 0, bytemuck::cast_slice(&vec![1.0f32; n1]))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            b
        };
        let all_tiled = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("blk.") && t.n_dims >= 2)
            .all(|t| WType::from_ggml(t.ty).map(ocak_vk::has_tiled_qmm).unwrap_or(false));
        let prefill_chunk = if all_tiled { pb } else { SLOW_PREFILL_CHUNK };
        let expert_trace = ExpertTrace::from_env(&ctx, &cfg);
        // Slot ids of a whole cached batch (fewer than 32 tokens, see `record_moe_ffn`), looked up in groups.
        let cache_slot_ids = ctx
            .create_device_buffer((32 * crate::expert_cache::MAX_IDS * 4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let cache_misses = ctx
            .create_device_buffer(((1 + 2 * crate::expert_cache::MAX_IDS) * 4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let stats_every = std::env::var("OCAK_EXPERT_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let cpu_ffn_io = std::sync::Mutex::new(if let (Some(sp), Some(pool)) = (cpu_split, cpu_pool) {
            let mk = |n: usize| ctx.create_shared_buffer(n as u64).map_err(|e| EngineError::Backend(e.to_string()));
            let mut xn = mk(cfg.n_embd * 4 + 4)?;
            xn.bytes_mut().fill(0);
            Some(CpuFfnIo {
                xn,
                o: mk(cfg.n_embd * 4)?,
                seq: 0,
                due: None,
                gate: vec![0.0; sp.host - sp.pcie],
                up: vec![0.0; sp.host - sp.pcie],
                act: vec![0.0; sp.host - sp.pcie],
                pool,
            })
        } else {
            None
        });
        // Result of the host-memory neurons when the GPU computes them (prompts).
        let o_host = cpu_split
            .is_some()
            .then(|| ctx.create_device_buffer((pb * cfg.n_embd * 4) as u64))
            .transpose()
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if uma {
            ctx.upload_flush();
            g.unmap_pages();
        }
        let mask_lora = (mask_drafts(&cfg) > 0).then(|| MaskLora::load(&ctx, &g, &cfg)).flatten();
        Ok(Self {
            stats_every,
            stats_tokens: 0,
            expert_trace,
            cache_slot_ids,
            cache_misses,
            prefill_chunk,
            pacer: crate::submit_pace::SubmitPacer::for_device(LAYERS_PER_SUBMIT, ctx.is_amd_apu()),
            prefill_max: pb,
            hidden_tail: None,
            tap_layers: Vec::new(),
            tap_buf: None,
            tap_accum: Vec::new(),
            tap_steps: false,
            cpu_ffn_io,
            o_host,
            tap_max_rows: 0,
            kv,
            kv_page_words,
            kv_is_swa,
            kv_cap_pages,
            kv_max_pages: n_pages,
            kv_gtt,
            swa: match swa_plan {
                Some(plan) => Some(VkSwa {
                    plan,
                    lease: 0,
                    pt: mk((n_pages * 8).max(64))?,
                    last: Vec::new(),
                }),
                None => None,
            },
            pt_buf: mk((n_pages * 8).max(64))?,
            pt_last: Vec::new(),
            max_pages: (n_pages * 8).max(64),
            x: mk(pb * cfg.n_embd)?,
            xn: mk(pb * cfg.n_embd)?,
            streams: mk(if cfg.mhc.is_some() { pb * 2 * cfg.n_embd } else { 1 })?,
            stream_coef: mk(if cfg.mhc.is_some() { pb * 8 } else { 1 })?,
            qg: mk(pb * 2 * qd)?,
            q: mk(pb * qd)?,
            q_gate: mk(pb * qd)?,
            k: mk(pb * cfg.kv_dim())?,
            v: mk(pb * cfg.kv_dim())?,
            attn: mk(pb * qd)?,
            o: mk(pb * cfg.n_embd)?,
            bcx: mk(pb * 3 * cfg.n_embd)?,
            qkv_raw: mk(pb * max_conv_ch)?,
            qkv_conv: mk(pb * max_conv_ch)?,
            z_buf: mk(pb * max_v_dim)?,
            alpha_buf: mk(pb * max_v_heads)?,
            beta_buf: mk(pb * max_v_heads)?,
            dn_out: mk(pb * max_v_dim)?,
            dn_norm: mk(pb * max_v_dim)?,
            gate: mk(pb * scratch_ff)?,
            up: mk(pb * scratch_ff)?,
            act: mk(pb * scratch_ff)?,
            ple_tok,
            ple_proj,
            ple_proj_norm,
            ple_raw: mk(pb * ple_total)?,
            ple_tmp: mk(pb * ple_total)?,
            ple_buf: mk(pb * ple_total)?,
            ones,
            router_logits: mk(pb * moe_dims.0)?,
            top_ids: mk(pb * moe_dims.1)?,
            top_w: mk(pb * moe_dims.1)?,
            moe_tmp: mk(pb * moe_dims.1 * moe_dims.2)?,
            moe_list: mk(moe_dims.0 * (pb + 1))?,
            moe_stage,
            hidden_buf: mk(cfg.n_embd)?,
            logits_buf: mk(cfg.n_vocab)?,
            hidden_buf2: mk(max_verify() * cfg.n_embd)?,
            logits_buf2: mk(max_verify() * cfg.n_vocab)?,
            multi_logits_buf: None,
            argmax_buf: mk(max_verify())?,
            hdmd_block_size,
            hdmd_signs,
            embd_inv_hadamard,
            hdmd_buf,
            rec_snaps: None,
            slot_states: Vec::new(),
            slot_scratch: None,
            logits: vec![0.0; cfg.n_vocab],
            hidden: vec![0.0; cfg.n_embd],
            layers,
            embd,
            out_norm,
            rope_factors,
            ds_buf: mk(cfg.n_deepstack.max(1) * cfg.n_embd)?,
            ds_batch_buf: mk(cfg.n_deepstack.max(1) * pb * cfg.n_embd)?,
            img_pos_buf: mk(pb * 3)?,
            image_batch: None,
            slot_rows: Vec::new(),
            image_vis_end: 0,
            canvas,
            denoising: false,
            mask_lora,
            drafting: false,
            draft_len: Default::default(),
            media_audio: false,
            rope_delta: 0,
            pending_image: None,
            head_gate_buf,
            output,
            cfg,
            ctx,
        })
    }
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
        let mut offset = 0usize;
        while offset < tokens.len() {
            let rows = self.pacer.rows(chunk_max, pos0 + offset);
            let chunk = &tokens[offset..(offset + rows).min(tokens.len())];
            let is_last_chunk = offset + chunk.len() == tokens.len();
            let chunk_out = Out {
                logits: is_last_chunk && out.logits,
                hidden: is_last_chunk && out.hidden,
            };
            self.forward_batch_chunk(chunk, pos0 + offset, chunk_out, None)?;
            offset += chunk.len();
        }
        Ok(())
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
        let ne = c.n_embd as u32;
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        self.record_batch_layers(&mut rec, tokens, pos0, true, 0..self.layers.len(), LastFfn::All)?;
        for t in 0..n as u64 {
            rec.rms_norm(
                &self.x,
                t * ne as u64,
                &self.out_norm,
                0,
                &self.hidden_buf2,
                t * ne as u64,
                ne,
                c.eps,
            );
        }
        rec.barrier();
        self.record_lm_head(&mut rec, &self.hidden_buf2, 0, &self.logits_buf2, n as u32, true);
        let mut l_all = vec![0f32; n * c.n_vocab];
        let mut h_all = vec![0f32; n * c.n_embd];
        rec.finish_and_read(&mut [
            (&self.logits_buf2, 0, bytemuck::cast_slice_mut(&mut l_all)),
            (&self.hidden_buf2, 0, bytemuck::cast_slice_mut(&mut h_all)),
        ])
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        let ls: Vec<Vec<f32>> = l_all.chunks(c.n_vocab).map(|l| l.to_vec()).collect();
        let hs: Vec<Vec<f32>> = h_all.chunks(c.n_embd).map(|h| h.to_vec()).collect();
        self.hidden.copy_from_slice(&hs[n - 1]);
        self.logits.copy_from_slice(&ls[n - 1]);
        self.collect_taps(n)?;
        Ok(Some((ls, hs)))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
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
        let ne = c.n_embd as u32;
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        if !self.drafting {
            rec.set_attn_vis_end(self.image_vis_end);
        }
        rec.set_defer_barriers(true);
        self.record_batch_layers(&mut rec, tokens, pos0, true, 0..self.layers.len(), LastFfn::All)?;
        for t in 0..n as u64 {
            rec.rms_norm(
                &self.x,
                t * ne as u64,
                &self.out_norm,
                0,
                &self.hidden_buf2,
                t * ne as u64,
                ne,
                c.eps,
            );
        }
        rec.barrier();
        self.record_lm_head(&mut rec, &self.hidden_buf2, 0, &self.logits_buf2, n as u32, true);
        // Greedy: argmax of each row on the device; only n indices and the hidden states cross
        // PCIe instead of n x n_vocab logits.
        for t in 0..n as u32 {
            rec.argmax_at(
                &self.logits_buf2,
                t as u64 * c.n_vocab as u64,
                &self.argmax_buf,
                t,
                c.n_vocab as u32,
            );
        }
        rec.barrier();
        let mut idx = vec![0u32; n];
        let mut h_all = vec![0f32; n * c.n_embd];
        rec.finish_and_read(&mut [
            (&self.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx)),
            (&self.hidden_buf2, 0, bytemuck::cast_slice_mut(&mut h_all)),
        ])
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        let hs: Vec<Vec<f32>> = h_all.chunks(c.n_embd).map(|h| h.to_vec()).collect();
        self.hidden.copy_from_slice(&hs[n - 1]);
        self.collect_taps(n)?;
        Ok(Some((idx, hs)))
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
        if slots.is_empty() || slots.len() > self.prefill_max {
            return Ok(None);
        }
        if self.cfg.is_hybrid {
            let ready = self.slot_scratch.is_some() && slots.iter().all(|s| matches!(self.slot_states.get(s.rec_slot), Some(Some(_))));
            if !ready {
                return Ok(None);
            }
        }
        // Pack all slots' page tables contiguously into self.pt_buf
        let mut pt_packed = Vec::new();
        let mut pt_offs = Vec::with_capacity(slots.len());
        for s in slots {
            pt_offs.push(pt_packed.len() as u64);
            pt_packed.extend_from_slice(s.page_table);
        }
        if pt_packed.len() > self.max_pages {
            return Err(EngineError::Context("multi-slot page tables exceed GPU capacity".into()));
        }
        if let Some(swa) = &self.swa {
            // Same packed layout as the global table, each slot's entries from its own ring lease.
            let mut want = Vec::with_capacity(pt_packed.len());
            for s in slots {
                want.extend((0..s.page_table.len()).map(|p| swa.plan.page(s.swa_lease, p)));
            }
            self.upload_swa_pt(&want)?;
        }
        self.upload_global_pt(&pt_packed)?;

        if slots.len() > 2 {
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
            return self.forward_multi_slot_batched(slots, &pt_offs).map(Some);
        }

        let c = &self.cfg;
        let batch = slots.len() as u32;
        let ne = c.n_embd as u32;
        let qd = (c.n_head * c.head_dim) as u32;

        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        for (b, s) in slots.iter().enumerate() {
            rec.embed(self.embd.ty, &self.embd.buf, s.token, &self.x, (b * c.n_embd) as u64, ne);
        }
        rec.barrier();
        self.maybe_inv_hadamard_embd(&mut rec, batch);

        if !self.layers.is_empty() {
            for b in 0..slots.len() {
                pre_norm(
                    &mut rec,
                    c,
                    &self.x,
                    (b * c.n_embd) as u64,
                    &self.layers[0].attn_norm,
                    &self.xn,
                    (b * c.n_embd) as u64,
                    ne,
                    1,
                );
            }
            rec.barrier();
        }

        let mut rec_idx = 0usize;
        for (li, l) in self.layers.iter().enumerate() {
            if !matches!(l.mixer, VkMixer::FullAttn { .. }) {
                let sc = self.slot_scratch.as_ref().unwrap();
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
                            let st = &self.slot_states[s.rec_slot].as_ref().unwrap()[rec_idx].0;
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
                            let (cs, ss) = {
                                let p = &self.slot_states[s.rec_slot].as_ref().unwrap()[rec_idx];
                                (&p.0, p.1.as_ref().unwrap())
                            };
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
                if q_norm.is_some() || k_norm.is_some() {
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
                }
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
            self.record_layer_tail(&mut rec, li, slots.len(), true, None, LastLayer::Norm(&self.xn))?;
        }

        // Output logits for all B slots using cached multi-slot buffer (zero per-step VRAM allocs)
        let lbuf = if slots.len() > 2 {
            &self.multi_logits_buf.as_ref().unwrap().1
        } else {
            &self.logits_buf2
        };
        self.record_lm_head(&mut rec, &self.xn, 0, lbuf, batch, true);
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;

        let mut all = vec![0f32; slots.len() * c.n_vocab];
        self.ctx
            .download(lbuf, 0, bytemuck::cast_slice_mut(&mut all))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let out: Vec<Vec<f32>> = all.chunks_exact(c.n_vocab).map(|ch| ch.to_vec()).collect();
        Ok(Some(out))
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
        let ne = self.cfg.n_embd;
        let n_ds = self.cfg.n_deepstack;
        let linear = self.cfg.image_linear_positions();
        if (self.cfg.rope_sections.is_none() && !linear)
            || embds.len() != rope.len()
            || embds.len() != deepstack.len()
            || embds.iter().any(|e| e.len() != ne)
            || deepstack.iter().any(|d| d.len() != n_ds || d.iter().any(|v| v.len() != ne))
        {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        // Gemma has no single-token image path: a batch of one goes through the batched layer loop.
        if !linear && (embds.len() <= 1 || self.cfg.is_hybrid) {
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
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        // A bidirectional image block must be one batch: every token attends to keys written by the same pass.
        let bidir = self.cfg.image_bidirectional() && !self.media_audio;
        if bidir && embds.len() > self.prefill_max {
            return Err(EngineError::Context(format!(
                "image of {} tokens exceeds this model's image limit of {} tokens",
                embds.len(),
                self.prefill_max
            )));
        }
        let chunk_max = if bidir {
            self.prefill_max
        } else {
            self.prefill_chunk.min(self.prefill_max).max(1)
        };
        let mut offset = 0usize;
        while offset < embds.len() {
            let n = (embds.len() - offset).min(chunk_max);
            let flat: Vec<f32> = embds[offset..offset + n].iter().flat_map(|e| e.iter().copied()).collect();
            self.ctx
                .upload(&self.x, 0, bytemuck::cast_slice(&flat))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for k in 0..n_ds {
                let layer: Vec<f32> = (0..n).flat_map(|i| deepstack[offset + i][k].iter().copied()).collect();
                self.ctx
                    .upload(
                        &self.ds_batch_buf,
                        (k * self.prefill_max * ne * 4) as u64,
                        bytemuck::cast_slice(&layer),
                    )
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
            }
            let ids: Vec<i32> = rope[offset..offset + n].iter().flat_map(|r| r.iter().copied()).collect();
            self.ctx
                .upload(&self.img_pos_buf, 0, bytemuck::cast_slice(&ids))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let last = offset + n == embds.len();
            self.image_batch = Some(n_ds);
            if bidir {
                self.image_vis_end = (pos0 + offset + n) as u32;
            }
            let dummy = vec![0u32; n];
            let r = self.forward_batch_chunk(
                &dummy,
                pos0 + offset,
                Out {
                    logits: last && out.logits,
                    hidden: last && out.hidden,
                },
                None,
            );
            self.image_batch = None;
            self.image_vis_end = 0;
            r?;
            offset += n;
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
        let nkv = self.cfg.n_head_kv;
        let per_plane = 16 * kv_dim;
        let mode = ocak_vk::kv_mode();
        for plane in 0..2 {
            let (row, base, four) = if plane == 0 {
                (rowk, 0, matches!(mode, ocak_vk::KvMode::Q4 | ocak_vk::KvMode::HQ4))
            } else {
                (rowv, 16 * rowk, mode != ocak_vk::KvMode::Q8)
            };
            for slot in 0..16 {
                let src = &words[base + slot * row..base + (slot + 1) * row];
                let dst = &mut out[plane * per_plane + slot * kv_dim..plane * per_plane + (slot + 1) * kv_dim];
                dequant_q8_words(src, hd, nkv, four, dst);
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
        let nkv = self.cfg.n_head_kv;
        let per_plane = 16 * kv_dim;
        let mode = ocak_vk::kv_mode();
        for plane in 0..2 {
            let (row, base, four) = if plane == 0 {
                (rowk, 0, matches!(mode, ocak_vk::KvMode::Q4 | ocak_vk::KvMode::HQ4))
            } else {
                (rowv, 16 * rowk, mode != ocak_vk::KvMode::Q8)
            };
            for slot in 0..16 {
                let src = &data[plane * per_plane + slot * kv_dim..plane * per_plane + (slot + 1) * kv_dim];
                let dst = &mut words[base + slot * row..base + (slot + 1) * row];
                quant_q8_words(src, hd, nkv, four, dst);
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
    fn print_expert_cache_stats(&self) {
        let Some(m) = self.cfg.moe.as_ref() else { return };
        let (mut hits, mut misses, mut layers) = (0u64, 0u64, 0usize);
        let mut per_layer = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(cache) = l.moe.as_ref().and_then(|mo| mo.cache.as_ref()) {
                let (h, ms) = cache.stats(&self.ctx, m.n_expert);
                hits += h;
                misses += ms;
                layers += 1;
                per_layer.push(format!("{i}:{:.0}", 100.0 * ms as f64 / (h + ms).max(1) as f64));
            }
        }
        eprintln!(
            "ocak: expert cache stats: {layers} cached layers, {hits} hits, {misses} misses, miss rate {:.1}% (per-layer miss %: {})",
            100.0 * misses as f64 / (hits + misses).max(1) as f64,
            per_layer.join(" ")
        );
    }

    /// Smallest batch that runs a MoE layer's grouped kernels. With experts in host memory it is the same for the layers
    /// in VRAM: the grouped and the per-token kernels round differently, and how many layers fit VRAM depends on what else
    /// uses the card, so the same short prompt would get different greedy answers from one start to the next.
    fn moe_grouped_min(&self) -> u32 {
        if self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.in_gtt)) {
            32
        } else {
            8
        }
    }

    /// Routed-experts FFN of one layer: `o = sum_i w_i * down_i(swiglu(gate_i(xn), up_i(xn)))` for the `n_used`
    /// experts picked per token by the softmax router. Reads `self.xn`, writes `self.o` (`batch` rows).
    fn record_moe_ffn(&self, rec: &mut ocak_vk::Recorder<'_>, l: &VkLayer, moe: &VkMoe, batch: u32) {
        if let Some(g4) = &moe.g4 {
            self.record_gemma4_moe_ffn(rec, l, moe, g4, batch);
            return;
        }
        let c = &self.cfg;
        let m = c.moe.as_ref().expect("moe layer without moe config");
        let (ne, n_used, n_exp, n_ffe) = (c.n_embd as u32, m.n_used as u32, m.n_expert as u32, m.n_ff_exp as u32);
        let (vg, vu, vd) = (&l.gate, &l.up, &l.down);
        if batch == 1 {
            rec.qmv(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.xn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
            );
        } else {
            rec.qmm(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.xn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
                batch,
            );
        }
        rec.barrier();
        if let Some(b) = &moe.gate_inp_b {
            rec.add_bias_batch(&self.router_logits, 0, b, 0, n_exp, batch);
            rec.barrier();
        }
        if m.sigmoid {
            let (bias_buf, has_bias) = match &moe.exp_probs_b {
                Some(b) => (b, true),
                None => (&self.router_logits, false),
            };
            // Bias mode: 0 none, 1 added to the sigmoid probability, 2 added to the raw logit.
            let bias_mode = match (has_bias, m.bias_on_logit) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            };
            rec.moe_topk_batch_mode(
                &self.router_logits,
                bias_buf,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                bias_mode,
                m.norm_weights,
                m.scale,
                batch,
            );
        } else {
            rec.moe_topk_softmax_batch(&self.router_logits, &self.top_ids, &self.top_w, n_exp, n_used, m.scale, None, batch);
        }
        rec.barrier();
        // Grouped (expert-sorted) matmuls pay off for prefill-sized batches; small batches (decode, speculative
        // verify, a few slots) read just the selected experts per token. Host-resident experts must first be copied
        // to VRAM wholesale, which only amortizes over a large batch.
        let grouped = batch >= self.moe_grouped_min()
            && ocak_vk::has_tiled_qmm(vg.ty)
            && ocak_vk::has_tiled_qmm(vu.ty)
            && ocak_vk::has_tiled_qmm(vd.ty)
            && vg.k.is_multiple_of(32)
            && vd.k.is_multiple_of(32);
        // Host-resident experts: one DMA copy per tensor into VRAM so the grouped matmuls read each expert once.
        let staged = match &self.moe_stage {
            Some(st) if grouped && moe.in_gtt && copy_experts_first(&self.ctx, batch, STAGE_MIN_ROWS, &[vg.ty, vu.ty, vd.ty]) => {
                rec.copy_buf_bytes(&vg.buf, &st[0], moe.g_slice * n_exp as u64);
                rec.copy_buf_bytes(&vu.buf, &st[1], moe.u_slice * n_exp as u64);
                rec.copy_buf_bytes(&vd.buf, &st[2], moe.d_slice * n_exp as u64);
                Some(st)
            }
            _ => None,
        };
        let (wg, wu, wd) = match staged {
            Some(st) => (&st[0], &st[1], &st[2]),
            None => (&*vg.buf, &*vu.buf, &*vd.buf),
        };
        // Host-resident experts decode through the VRAM cache (`cache_slot_ids` holds 32 tokens' ids).
        let cached = moe
            .cache
            .as_ref()
            .filter(|c| !grouped && batch <= 32 && (n_used as usize) <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
        if let Some(cache) = cached.filter(|c| batch > c.group_tokens(n_used)) {
            // More ids than one lookup maps (several slots decoding): run the expert FFN in token groups, each group's
            // experts read before the next lookup may evict them.
            let gt = cache.group_tokens(n_used);
            for t0 in (0..batch).step_by(gt as usize) {
                let t1 = (t0 + gt).min(batch);
                cache.record_at(
                    rec,
                    &self.top_ids,
                    t0 * n_used,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    (t1 - t0) * n_used,
                    n_exp,
                    &[&vg.buf, &vu.buf, &vd.buf],
                    &[moe.g_slice, moe.u_slice, moe.d_slice],
                );
                for t in t0..t1 {
                    let (x_off, y_off) = ((t * ne) as u64, (t * n_used * n_ffe) as u64);
                    rec.qmv_id_batch(
                        vg.ty,
                        &cache.bufs[0],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.xn,
                        x_off,
                        0,
                        &self.gate,
                        y_off,
                        vg.k,
                        vg.m,
                        moe.g_slice,
                    );
                    rec.qmv_id_batch(
                        vu.ty,
                        &cache.bufs[1],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.xn,
                        x_off,
                        0,
                        &self.up,
                        y_off,
                        vu.k,
                        vu.m,
                        moe.u_slice,
                    );
                }
                rec.barrier();
                let a_off = (t0 * n_used * n_ffe) as u64;
                let gcnt = (t1 - t0) * n_used;
                if moe.gate_exps_b.is_some() || moe.up_exps_b.is_some() {
                    if let Some(gb) = &moe.gate_exps_b {
                        rec.add_bias_id(&self.gate, a_off, gb, &self.top_ids, t0 * n_used, gcnt, n_ffe);
                    }
                    if let Some(ub) = &moe.up_exps_b {
                        rec.add_bias_id(&self.up, a_off, ub, &self.top_ids, t0 * n_used, gcnt, n_ffe);
                    }
                    rec.barrier();
                }
                if self.cfg.spec().swiglu_oai {
                    rec.swiglu_oai(&self.gate, a_off, &self.up, a_off, &self.act, a_off, gcnt * n_ffe, 1.702, 7.0);
                } else {
                    rec.swiglu(&self.gate, a_off, &self.up, a_off, &self.act, a_off, gcnt * n_ffe);
                }
                rec.barrier();
                for t in t0..t1 {
                    let (a_off, tmp_off) = ((t * n_used * n_ffe) as u64, (t * n_used * ne) as u64);
                    rec.qmv_id_batch(
                        vd.ty,
                        &cache.bufs[2],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.act,
                        a_off,
                        n_ffe,
                        &self.moe_tmp,
                        tmp_off,
                        vd.k,
                        vd.m,
                        moe.d_slice,
                    );
                }
                rec.barrier();
                if let Some(db) = &moe.down_exps_b {
                    rec.add_bias_id(&self.moe_tmp, (t0 * n_used * ne) as u64, db, &self.top_ids, t0 * n_used, gcnt, ne);
                    rec.barrier();
                }
            }
            rec.add_scaled_id_tokens(&self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, batch);
            rec.barrier();
            if let Some(shexp) = &moe.shexp {
                self.record_shexp_add(rec, shexp, moe.shexp_gate_inp.as_ref(), batch);
            }
            return;
        }
        if grouped {
            rec.moe_group(&self.top_ids, &self.moe_list, batch * n_used, n_exp, batch);
            rec.barrier();
            rec.qmm_grouped(
                vg.ty,
                wg,
                0,
                moe.g_slice,
                &self.xn,
                0,
                ne,
                n_used,
                batch,
                &self.gate,
                0,
                vg.k,
                vg.m,
                n_exp,
                Some(&self.moe_list),
                batch,
            );
            rec.qmm_grouped(
                vu.ty,
                wu,
                0,
                moe.u_slice,
                &self.xn,
                0,
                ne,
                n_used,
                batch,
                &self.up,
                0,
                vu.k,
                vu.m,
                n_exp,
                Some(&self.moe_list),
                batch,
            );
        } else {
            if let Some(cache) = cached {
                cache.record(
                    rec,
                    &self.top_ids,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    batch * n_used,
                    n_exp,
                    &[&vg.buf, &vu.buf, &vd.buf],
                    &[moe.g_slice, moe.u_slice, moe.d_slice],
                );
            }
            let (ids, wg, wu) = match cached {
                Some(c) => (&self.cache_slot_ids, &c.bufs[0], &c.bufs[1]),
                None => (&self.top_ids, &*vg.buf, &*vu.buf),
            };
            for t in 0..batch {
                let slot_base = t * n_used;
                let y_off = (t * n_used * n_ffe) as u64;
                rec.qmv_id_batch(
                    vg.ty,
                    wg,
                    ids,
                    slot_base,
                    n_used,
                    &self.xn,
                    (t * ne) as u64,
                    0,
                    &self.gate,
                    y_off,
                    vg.k,
                    vg.m,
                    moe.g_slice,
                );
                rec.qmv_id_batch(
                    vu.ty,
                    wu,
                    ids,
                    slot_base,
                    n_used,
                    &self.xn,
                    (t * ne) as u64,
                    0,
                    &self.up,
                    y_off,
                    vu.k,
                    vu.m,
                    moe.u_slice,
                );
            }
        }
        rec.barrier();
        if moe.gate_exps_b.is_some() || moe.up_exps_b.is_some() {
            if let Some(gb) = &moe.gate_exps_b {
                rec.add_bias_id(&self.gate, 0, gb, &self.top_ids, 0, batch * n_used, n_ffe);
            }
            if let Some(ub) = &moe.up_exps_b {
                rec.add_bias_id(&self.up, 0, ub, &self.top_ids, 0, batch * n_used, n_ffe);
            }
            rec.barrier();
        }
        if self.cfg.spec().swiglu_oai {
            rec.swiglu_oai(&self.gate, 0, &self.up, 0, &self.act, 0, batch * n_used * n_ffe, 1.702, 7.0);
        } else {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * n_used * n_ffe);
        }
        rec.barrier();
        if grouped {
            rec.qmm_grouped(
                vd.ty,
                wd,
                0,
                moe.d_slice,
                &self.act,
                0,
                n_ffe,
                1,
                batch * n_used,
                &self.moe_tmp,
                0,
                vd.k,
                vd.m,
                n_exp,
                Some(&self.moe_list),
                batch,
            );
        } else {
            let wd_ids: (&Buffer, &Buffer) = match cached {
                Some(c) => (&c.bufs[2], &self.cache_slot_ids),
                None => (&*vd.buf, &self.top_ids),
            };
            for t in 0..batch {
                let slot_base = t * n_used;
                let a_off = (t * n_used * n_ffe) as u64;
                let tmp_off = (t * n_used * ne) as u64;
                rec.qmv_id_batch(
                    vd.ty,
                    wd_ids.0,
                    wd_ids.1,
                    slot_base,
                    n_used,
                    &self.act,
                    a_off,
                    n_ffe,
                    &self.moe_tmp,
                    tmp_off,
                    vd.k,
                    vd.m,
                    moe.d_slice,
                );
            }
        }
        rec.barrier();
        if let Some(db) = &moe.down_exps_b {
            rec.add_bias_id(&self.moe_tmp, 0, db, &self.top_ids, 0, batch * n_used, ne);
            rec.barrier();
        }
        rec.add_scaled_id_tokens(&self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, batch);
        rec.barrier();
        if let Some(shexp) = &moe.shexp {
            self.record_shexp_add(rec, shexp, moe.shexp_gate_inp.as_ref(), batch);
        }
    }

    /// Shared expert SwiGLU FFN (`o += [sigmoid(gate_inp . xn) *] down(swiglu(gate(xn), up(xn)))`).
    fn record_shexp_add(&self, rec: &mut ocak_vk::Recorder<'_>, shexp: &[WeightBuf; 3], shexp_gate_inp: Option<&WeightBuf>, batch: u32) {
        let [sg, su, sd] = shexp;
        let ne = self.cfg.n_embd as u32;
        if batch == 1 {
            rec.qmv(sg.ty, &sg.buf, 0, &self.xn, 0, &self.gate, 0, sg.k, sg.m);
            rec.qmv(su.ty, &su.buf, 0, &self.xn, 0, &self.up, 0, su.k, su.m);
            if let Some(gi) = shexp_gate_inp {
                rec.qmv(gi.ty, &gi.buf, 0, &self.xn, 0, &self.router_logits, 0, gi.k, gi.m);
            }
        } else {
            rec.qmm(sg.ty, &sg.buf, 0, &self.xn, 0, &self.gate, 0, sg.k, sg.m, batch);
            rec.qmm(su.ty, &su.buf, 0, &self.xn, 0, &self.up, 0, su.k, su.m, batch);
            if let Some(gi) = shexp_gate_inp {
                rec.qmm(gi.ty, &gi.buf, 0, &self.xn, 0, &self.router_logits, 0, gi.k, gi.m, batch);
            }
        }
        rec.barrier();
        if batch == 1 {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * sg.m);
            rec.barrier();
            rec.qmv(sd.ty, &sd.buf, 0, &self.act, 0, &self.moe_tmp, 0, sd.k, sd.m);
        } else if rec
            .quantize_swiglu_q8(&self.gate, 0, &self.up, 0, &self.act, 0, sg.m, batch, sd.ty, true)
            .is_some()
        {
            rec.qmm(sd.ty, &sd.buf, 0, &self.act, 0, &self.moe_tmp, 0, sd.k, sd.m, batch);
        } else {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * sg.m);
            rec.barrier();
            rec.qmm(sd.ty, &sd.buf, 0, &self.act, 0, &self.moe_tmp, 0, sd.k, sd.m, batch);
        }
        rec.barrier();
        if shexp_gate_inp.is_some() {
            rec.mul_head_sigmoid_batch(&self.moe_tmp, &self.router_logits, 1, ne, batch);
            rec.barrier();
        }
        rec.add(&self.o, 0, &self.moe_tmp, 0, batch * ne);
        rec.barrier();
    }

    /// Gemma 4 routed layer: `o = post1(dense_mlp(xn)) + post2(sum_i w_i * down_i(geglu(gate_up_i(pre2(x)))))`, with the
    /// router fed by `rms_norm(x) * scale / sqrt(n_embd)` and the per-expert scales folded into the weights `w_i`.
    /// Reads `self.x` (attention output) and `self.xn` (its `ffn_norm`), writes `self.o`.
    fn record_gemma4_moe_ffn(&self, rec: &mut ocak_vk::Recorder<'_>, l: &VkLayer, moe: &VkMoe, g4: &VkG4Moe, batch: u32) {
        let c = &self.cfg;
        let m = c.moe.as_ref().expect("moe config");
        let (ne, n_used, n_exp, n_ffe) = (c.n_embd as u32, m.n_used as u32, m.n_expert as u32, m.n_ff_exp as u32);
        // Dense MLP branch.
        if batch == 1 {
            rec.qmv(l.gate.ty, &l.gate.buf, 0, &self.xn, 0, &self.gate, 0, l.gate.k, l.gate.m);
            rec.qmv(l.up.ty, &l.up.buf, 0, &self.xn, 0, &self.up, 0, l.up.k, l.up.m);
        } else {
            rec.qmm(l.gate.ty, &l.gate.buf, 0, &self.xn, 0, &self.gate, 0, l.gate.k, l.gate.m, batch);
            rec.qmm(l.up.ty, &l.up.buf, 0, &self.xn, 0, &self.up, 0, l.up.k, l.up.m, batch);
        }
        rec.barrier();
        rec.geglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * l.gate.m, false);
        rec.barrier();
        if batch == 1 {
            rec.qmv(l.down.ty, &l.down.buf, 0, &self.act, 0, &self.o, 0, l.down.k, l.down.m);
        } else {
            rec.qmm(l.down.ty, &l.down.buf, 0, &self.act, 0, &self.o, 0, l.down.k, l.down.m, batch);
        }
        rec.barrier();
        rec.rms_norm_batch(&self.o, 0, &g4.post1, 0, &self.o, 0, ne, c.eps, batch);
        // Router input and expert input (both from the attention output `x`).
        rec.rms_norm_batch(&self.x, 0, &g4.router_w, 0, &self.attn, 0, ne, c.eps, batch);
        rec.rms_norm_batch(&self.x, 0, &g4.pre2, 0, &self.xn, 0, ne, c.eps, batch);
        rec.barrier();
        if batch == 1 {
            rec.qmv(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.attn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
            );
        } else {
            rec.qmm(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.attn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
                batch,
            );
        }
        rec.barrier();
        rec.moe_topk_softmax_batch(
            &self.router_logits,
            &self.top_ids,
            &self.top_w,
            n_exp,
            n_used,
            m.scale,
            Some(&g4.escale),
            batch,
        );
        rec.barrier();
        let (vgu, vd) = (&g4.exp_gu, &g4.exp_down);
        let grouped = batch >= self.moe_grouped_min()
            && ocak_vk::has_tiled_qmm(vgu.ty)
            && ocak_vk::has_tiled_qmm(vd.ty)
            && vgu.k.is_multiple_of(32)
            && vd.k.is_multiple_of(32);
        if grouped {
            rec.moe_group(&self.top_ids, &self.moe_list, batch * n_used, n_exp, batch);
            rec.barrier();
        }
        let slices = [g4.gu_slice, g4.d_slice];
        let staged = match &self.moe_stage {
            // The tokens of a canvas agree on their experts more than those of a text, so many are not needed.
            Some(st) if grouped && moe.in_gtt && self.denoising && slices.iter().all(|s| s.is_multiple_of(16)) => {
                rec.moe_stage_listed(&self.moe_list, [&vgu.buf, &vd.buf], [&st[0], &st[1]], slices, n_exp);
                rec.barrier();
                Some(st)
            }
            Some(st) if grouped && moe.in_gtt && copy_experts_first(&self.ctx, batch, STAGE_MIN_ROWS, &[vgu.ty, vd.ty]) => {
                rec.copy_buf_bytes(&vgu.buf, &st[0], g4.gu_slice * n_exp as u64);
                rec.copy_buf_bytes(&vd.buf, &st[1], g4.d_slice * n_exp as u64);
                Some(st)
            }
            _ => None,
        };
        let (wgu, wd) = match staged {
            Some(st) => (&st[0], &st[1]),
            None => (&*vgu.buf, &*vd.buf),
        };
        // Host-resident experts decode through the VRAM cache (`cache_slot_ids` holds 32 tokens' ids).
        let cached = moe
            .cache
            .as_ref()
            .filter(|c| !grouped && batch <= 32 && (n_used as usize) <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
        if let Some(cache) = cached.filter(|c| batch > c.group_tokens(n_used)) {
            // More ids than one lookup maps (several slots decoding): token groups, each group's experts read
            // before the next lookup may evict them.
            let gt = cache.group_tokens(n_used);
            for t0 in (0..batch).step_by(gt as usize) {
                let t1 = (t0 + gt).min(batch);
                cache.record_at(
                    rec,
                    &self.top_ids,
                    t0 * n_used,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    (t1 - t0) * n_used,
                    n_exp,
                    &[&vgu.buf, &vd.buf],
                    &[g4.gu_slice, g4.d_slice],
                );
                for t in t0..t1 {
                    let (x_off, y_off) = ((t * ne) as u64, (t * n_used * 2 * n_ffe) as u64);
                    rec.qmv_id_batch(
                        vgu.ty,
                        &cache.bufs[0],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.xn,
                        x_off,
                        0,
                        &self.gate,
                        y_off,
                        vgu.k,
                        vgu.m,
                        g4.gu_slice,
                    );
                }
                rec.barrier();
                // Rows of earlier groups are recomputed from unchanged inputs (same values).
                rec.geglu_split(&self.gate, &self.act, t1 * n_used, n_ffe);
                rec.barrier();
                for t in t0..t1 {
                    let (a_off, tmp_off) = ((t * n_used * n_ffe) as u64, (t * n_used * ne) as u64);
                    rec.qmv_id_batch(
                        vd.ty,
                        &cache.bufs[1],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.act,
                        a_off,
                        n_ffe,
                        &self.moe_tmp,
                        tmp_off,
                        vd.k,
                        vd.m,
                        g4.d_slice,
                    );
                }
                rec.barrier();
            }
        } else {
            if let Some(cache) = cached {
                cache.record(
                    rec,
                    &self.top_ids,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    batch * n_used,
                    n_exp,
                    &[&vgu.buf, &vd.buf],
                    &[g4.gu_slice, g4.d_slice],
                );
            }
            if grouped {
                rec.qmm_grouped(
                    vgu.ty,
                    wgu,
                    0,
                    g4.gu_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    batch,
                    &self.gate,
                    0,
                    vgu.k,
                    vgu.m,
                    n_exp,
                    Some(&self.moe_list),
                    batch,
                );
            } else {
                for t in 0..batch {
                    rec.qmv_id_batch(
                        vgu.ty,
                        cached.map_or(&*vgu.buf, |c| &c.bufs[0]),
                        cached.map_or(&self.top_ids, |_| &self.cache_slot_ids),
                        t * n_used,
                        n_used,
                        &self.xn,
                        (t * ne) as u64,
                        0,
                        &self.gate,
                        (t * n_used * 2 * n_ffe) as u64,
                        vgu.k,
                        vgu.m,
                        g4.gu_slice,
                    );
                }
            }
            rec.barrier();
            rec.geglu_split(&self.gate, &self.act, batch * n_used, n_ffe);
            rec.barrier();
            if grouped {
                rec.qmm_grouped(
                    vd.ty,
                    wd,
                    0,
                    g4.d_slice,
                    &self.act,
                    0,
                    n_ffe,
                    1,
                    batch * n_used,
                    &self.moe_tmp,
                    0,
                    vd.k,
                    vd.m,
                    n_exp,
                    Some(&self.moe_list),
                    batch,
                );
            } else {
                for t in 0..batch {
                    rec.qmv_id_batch(
                        vd.ty,
                        cached.map_or(&*vd.buf, |c| &c.bufs[1]),
                        cached.map_or(&self.top_ids, |_| &self.cache_slot_ids),
                        t * n_used,
                        n_used,
                        &self.act,
                        (t * n_used * n_ffe) as u64,
                        n_ffe,
                        &self.moe_tmp,
                        (t * n_used * ne) as u64,
                        vd.k,
                        vd.m,
                        g4.d_slice,
                    );
                }
            }
            rec.barrier();
        }
        rec.add_scaled_id_tokens(&self.attn, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, batch);
        rec.barrier();
        rec.rms_norm_batch(&self.attn, 0, &g4.post2, 0, &self.attn, 0, ne, c.eps, batch);
        rec.barrier();
        rec.add(&self.o, 0, &self.attn, 0, batch * ne);
        rec.barrier();
    }

    /// Applies the input-embedding scale (Gemma) and the inverse Hadamard (Prism) after an embedding lookup.
    fn maybe_inv_hadamard_embd(&self, rec: &mut ocak_vk::Recorder<'_>, batch: u32) {
        if self.cfg.embd_scale != 1.0 {
            rec.barrier();
            rec.scale(&self.x, 0, batch * self.cfg.n_embd as u32, self.cfg.embd_scale);
            rec.barrier();
        }
        if self.embd_inv_hadamard {
            let ne = self.cfg.n_embd as u32;
            let signs = self.hdmd_signs.get(&ne).map(|b| b.as_ref());
            rec.hadamard(&self.x, 0, signs, &self.x, 0, ne, self.hdmd_block_size, batch, true, None);
            rec.barrier();
        }
        if self.cfg.embd_norm {
            rec.barrier();
            let ne = self.cfg.n_embd as u32;
            rec.rms_norm_batch(&self.x, 0, &self.ones, 0, &self.x, 0, ne, self.cfg.eps, batch);
            rec.barrier();
        }
    }

    /// One projection `out = W * src` for `batch` rows: the single-row `qmv` when `multi` is false,
    /// the batched `qmm` otherwise (the two paths keep their own kernels and numerics).
    #[allow(clippy::too_many_arguments)]
    fn record_proj(&self, rec: &mut Recorder<'_>, w: &WeightBuf, src: &Buffer, src_off: u64, out: &Buffer, batch: u32, multi: bool) {
        if multi {
            rec.qmm(w.ty, &w.buf, 0, src, src_off, out, 0, w.k, w.m, batch);
        } else {
            rec.qmv(w.ty, &w.buf, 0, src, src_off, out, 0, w.k, w.m);
        }
    }

    /// Applies `ModelConfig::query_scale` to the queries, one row of `qd` values per position.
    fn grow_queries(&self, rec: &mut Recorder<'_>, qd: u32, pos: impl Iterator<Item = usize>) {
        if self.cfg.attn_temp.is_none() {
            return;
        }
        let scales: Vec<f32> = pos.map(|p| self.cfg.query_scale(p)).collect();
        let mut row = 0;
        for same in scales.chunk_by(|a, b| a == b) {
            if same[0] != 1.0 {
                rec.scale(&self.q, row * qd as u64, same.len() as u32 * qd, same[0]);
            }
            row += same.len() as u64;
        }
        if scales.iter().any(|s| *s != 1.0) {
            rec.barrier();
        }
    }

    /// Attention output block shared by the decode paths: query/head gates, then the `wo` projection
    /// into `self.o`.
    #[allow(clippy::too_many_arguments)]
    fn record_attn_out(
        &self,
        rec: &mut Recorder<'_>,
        wo: &WeightBuf,
        bo: Option<&Buffer>,
        gated_q: bool,
        head_gate: bool,
        batch: u32,
        multi: bool,
    ) {
        let c = &self.cfg;
        if gated_q {
            rec.mul_sigmoid(&self.attn, &self.q_gate, batch * (c.n_head * c.head_dim) as u32);
            rec.barrier();
        }
        if head_gate {
            if multi {
                rec.mul_head_sigmoid_batch(&self.attn, &self.head_gate_buf, c.n_head as u32, c.head_dim as u32, batch);
            } else {
                rec.mul_head_sigmoid(&self.attn, &self.head_gate_buf, c.n_head as u32, c.head_dim as u32);
            }
            rec.barrier();
        }
        let (oin, ooff) = self.prepare_hadamard(rec, &self.attn, 0, wo.k, batch, wo.hadamard, None);
        self.record_proj(rec, wo, oin, ooff, &self.o, batch, multi);
        rec.barrier();
        if let Some(b) = bo {
            rec.add_bias_batch(&self.o, 0, b, 0, wo.m, batch);
            rec.barrier();
        }
    }

    /// Dense (non-MoE) FFN of layer `l` over `batch` rows of `self.xn`, result in `self.o`.
    fn record_dense_ffn(&self, rec: &mut Recorder<'_>, l: &VkLayer, batch: u32, multi: bool) {
        self.record_ffn(rec, [&l.gate, &l.up, &l.down], &self.o, batch, multi);
        self.record_host_neurons(rec, l, batch, multi);
    }

    /// Adds the neurons in host memory (`CpuFfn`), computed by the GPU, to `self.o`.
    fn record_host_neurons(&self, rec: &mut Recorder<'_>, l: &VkLayer, batch: u32, multi: bool) {
        if let (Some(f), Some(o)) = (&l.cpu_ffn, &self.o_host) {
            for [g, u, d] in std::iter::once(&f.gpu).chain(&f.pcie) {
                self.record_ffn(rec, [g, u, d], o, batch, multi);
                rec.add(&self.o, 0, o, 0, batch * self.cfg.n_embd as u32);
                rec.barrier();
            }
        }
    }

    fn record_ffn(&self, rec: &mut Recorder<'_>, [gate, up, down]: [&WeightBuf; 3], out: &Buffer, batch: u32, multi: bool) {
        let c = &self.cfg;
        let ne = c.n_embd as u32;
        let (fin, foff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, gate.hadamard || up.hadamard, None);
        self.record_proj(rec, gate, fin, foff, &self.gate, batch, multi);
        self.record_proj(rec, up, fin, foff, &self.up, batch, multi);
        rec.barrier();
        if c.act_gelu {
            rec.geglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * gate.m, c.gelu_erf);
        } else {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * gate.m);
        }
        rec.barrier();
        let (din, doff) = self.prepare_hadamard(rec, &self.act, 0, down.k, batch, down.hadamard, None);
        self.record_proj(rec, down, din, doff, out, batch, multi);
        rec.barrier();
    }

    /// `record_dense_ffn` for one row with the CPU doing its share: submits the recording up to and including the GPU's
    /// share and goes on with the sum. The CPU computes when the next part is about to be submitted (`cpu_ffn_finish`),
    /// so that part is recorded while the GPU is busy.
    fn cpu_dense_ffn(&self, rec: &mut Recorder<'_>, li: usize, l: &VkLayer) -> Result<(), EngineError> {
        let nb = (self.cfg.n_embd * 4) as u64;
        let seq = {
            let mut io = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner());
            let io = io.as_mut().expect("CPU FFN buffers");
            io.seq = io.seq.wrapping_add(1).max(1);
            rec.copy_and_signal(&self.xn, &io.xn.buf, nb, nb, io.seq);
            io.seq
        };
        self.record_ffn(rec, [&l.gate, &l.up, &l.down], &self.o, 1, false);
        if let (Some([g, u, d]), Some(o)) = (l.cpu_ffn.as_ref().and_then(|f| f.pcie.as_ref()), &self.o_host) {
            self.record_ffn(rec, [g, u, d], o, 1, false);
            rec.add(&self.o, 0, o, 0, self.cfg.n_embd as u32);
            rec.barrier();
        }
        self.cpu_ffn_finish(rec);
        rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
        let mut io = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner());
        let io = io.as_mut().expect("CPU FFN buffers");
        io.due = Some((li, seq));
        rec.add(&self.o, 0, &io.o.buf, 0, self.cfg.n_embd as u32);
        rec.barrier();
        Ok(())
    }

    /// Computes the CPU's share that the recording since the last `split` waits for, if any. Before every submission.
    fn cpu_ffn_finish(&self, rec: &Recorder<'_>) {
        let mut io = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner());
        let Some(io) = io.as_mut() else { return };
        let Some((li, seq)) = io.due.take() else { return };
        let flag = self.cfg.n_embd * 4;
        let mut spins = 0u32;
        while io.xn.word(flag) != seq {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            // The submission is over: the input is there, or the device is lost, which the next submission reports.
            if spins.is_multiple_of(4096) && !rec.split_running().unwrap_or(false) {
                break;
            }
        }
        self.layers[li].cpu_ffn.as_ref().expect("CPU FFN layer").run(&self.cfg, io);
    }

    /// Two residual streams (`TwoStreams`): `flags` for `batch` rows, with the router of the next block.
    fn record_streams(&self, rec: &mut Recorder<'_>, router: Option<&(Buffer, Buffer)>, flags: u32, batch: u32) {
        let Some(m) = &self.cfg.mhc else { return };
        let it = if m.fixed_identity { 0 } else { m.iterations };
        let router = router.map(|(w, b)| (w, b));
        let ne = self.cfg.n_embd as u32;
        rec.two_streams(
            &self.streams,
            &self.x,
            &self.o,
            &self.stream_coef,
            router,
            ne,
            flags,
            it,
            m.pre_scale,
            batch,
        );
        rec.barrier();
    }

    /// The residual add after the attention: `x` becomes the FFN's input before its norm.
    fn record_streams_mid(&self, rec: &mut Recorder<'_>, l: &VkLayer, batch: u32) {
        self.record_streams(rec, l.routers.as_ref().map(|r| &r[1]), STREAMS_MERGE | STREAMS_ROUTE, batch);
    }

    /// The residual add that ends layer `li` where it or the next layer has two streams (never the model's last layer):
    /// `x` becomes the next layer's input before its norm.
    fn record_streams_end(&self, rec: &mut Recorder<'_>, li: usize, batch: u32) {
        let next = self.layers[li + 1].routers.as_ref().map(|r| &r[0]);
        let starts = self.cfg.two_streams(li + 1).is_some_and(|(_, first)| first);
        if self.layers[li].routers.is_none() {
            rec.add(&self.x, 0, &self.o, 0, batch * self.cfg.n_embd as u32);
            rec.barrier();
        } else if next.is_some() && !starts {
            return self.record_streams(rec, next, STREAMS_MERGE | STREAMS_ROUTE, batch);
        } else {
            self.record_streams(rec, None, STREAMS_MERGE | STREAMS_MEAN, batch);
        }
        if starts {
            self.record_streams(rec, next, STREAMS_START | STREAMS_ROUTE, batch);
        }
    }

    /// Whether `record_streams_end` replaces the residual add that ends layer `li`.
    fn streams_end(&self, li: usize) -> bool {
        self.layers[li].routers.is_some() || self.layers.get(li + 1).is_some_and(|l| l.routers.is_some())
    }

    /// Everything after a layer's mixer output (`self.o`) for `rows` rows of the residual stream: the
    /// post-attention norm, residual add + FFN norm, the FFN (MoE or dense), the post-FFN norm, the
    /// optional DeepStack addend, and the residual add fused with the next layer's input norm (or, for
    /// the last layer, the final norm / a plain add).
    fn record_layer_tail(
        &self,
        rec: &mut Recorder<'_>,
        li: usize,
        rows: usize,
        multi: bool,
        deepstack_off: Option<u64>,
        last: LastLayer<'_>,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let l = &self.layers[li];
        let ne = c.n_embd as u32;
        let row = |b: usize| (b * c.n_embd) as u64;
        if let Some(pan) = &l.post_attn_norm {
            for b in 0..rows {
                rec.rms_norm(&self.o, row(b), pan, 0, &self.o, row(b), ne, c.post_eps);
            }
            rec.barrier();
        }
        if l.routers.is_some() {
            self.record_streams_mid(rec, l, rows as u32);
            pre_norm(rec, c, &self.x, 0, &l.ffn_norm, &self.xn, 0, ne, rows as u32);
        } else {
            for b in 0..rows {
                add_pre_norm(rec, c, &self.x, row(b), &self.o, row(b), &l.ffn_norm, &self.xn, row(b), ne, 1);
            }
        }
        rec.barrier();
        if let Some(moe) = &l.moe {
            self.record_moe_ffn(rec, l, moe, rows as u32);
            if let (Some(tr), 1) = (&self.expert_trace, rows) {
                let nb = (tr.n_used * 4) as u64;
                rec.copy_buf_region(&self.top_ids, 0, &tr.buf, li as u64 * nb, nb);
            }
        } else if l.cpu_ffn.is_some() && rows == 1 && !multi && rec.can_split() {
            self.cpu_dense_ffn(rec, li, l)?;
        } else {
            self.record_dense_ffn(rec, l, rows as u32, multi);
        }
        if let Some(pfn) = &l.post_ffw_norm {
            for b in 0..rows {
                rec.rms_norm(&self.o, row(b), pfn, 0, &self.o, row(b), ne, c.post_eps);
            }
            rec.barrier();
        }
        if let Some(off) = deepstack_off {
            // DeepStack: x += o + ds[li]; folding ds into o keeps the fused add + norm below exact.
            rec.add(&self.o, 0, &self.ds_buf, off, ne);
            rec.barrier();
        }
        if self.streams_end(li) {
            self.record_streams_end(rec, li, rows as u32);
            pre_norm(rec, c, &self.x, 0, &self.layers[li + 1].attn_norm, &self.xn, 0, ne, rows as u32);
        } else if c.loop_norm_after(li) {
            for b in 0..rows {
                rec.add(&self.x, row(b), &self.o, row(b), ne);
            }
            rec.barrier();
            for b in 0..rows {
                rec.rms_norm(&self.x, row(b), &self.out_norm, 0, &self.x, row(b), ne, c.eps);
            }
            rec.barrier();
            for b in 0..rows {
                pre_norm(rec, c, &self.x, row(b), &self.layers[li + 1].attn_norm, &self.xn, row(b), ne, 1);
            }
        } else if li + 1 < self.layers.len() {
            for b in 0..rows {
                add_pre_norm(
                    rec,
                    c,
                    &self.x,
                    row(b),
                    &self.o,
                    row(b),
                    &self.layers[li + 1].attn_norm,
                    &self.xn,
                    row(b),
                    ne,
                    1,
                );
            }
        } else {
            match last {
                LastLayer::Norm(dst) => {
                    for b in 0..rows {
                        rec.add_rms_norm(&self.x, row(b), &self.o, row(b), &self.out_norm, 0, dst, row(b), ne, c.eps);
                    }
                }
                LastLayer::Add => {
                    for b in 0..rows {
                        rec.add(&self.x, row(b), &self.o, row(b), ne);
                    }
                }
            }
        }
        rec.barrier();
        Ok(())
    }

    /// Records the output projection (`rows` hidden rows -> logits, `qmm` when `use_qmm` else the
    /// single-row `qmv`) and, for Gemma 2, the final logit soft-capping. One place for every decode,
    /// prefill and verify path so none of them can forget the softcap.
    #[allow(clippy::too_many_arguments)]
    fn record_lm_head(&self, rec: &mut ocak_vk::Recorder<'_>, src: &Buffer, src_off: u64, out: &Buffer, rows: u32, use_qmm: bool) {
        let w = self.output.as_ref().unwrap_or(&self.embd);
        let (hin, hoff) = self.prepare_hadamard(rec, src, src_off, w.k, rows, w.hadamard, None);
        if use_qmm {
            rec.qmm(w.ty, &w.buf, 0, hin, hoff, out, 0, w.k, w.m, rows);
        } else {
            rec.qmv(w.ty, &w.buf, 0, hin, hoff, out, 0, w.k, w.m);
        }
        rec.barrier();
        if self.cfg.logit_softcap > 0.0 {
            rec.softcap(out, 0, rows * w.m, self.cfg.logit_softcap);
            rec.barrier();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_hadamard<'b>(
        &'b self,
        rec: &mut ocak_vk::Recorder<'_>,
        src: &'b Buffer,
        src_off: u64,
        k: u32,
        batch: u32,
        needed: bool,
        gdn_perm: Option<(u32, u32, u32)>,
    ) -> (&'b Buffer, u64) {
        if !needed {
            return (src, src_off);
        }
        let signs = self.hdmd_signs.get(&k).map(|b| b.as_ref());
        rec.hadamard(
            src,
            src_off,
            signs,
            &self.hdmd_buf,
            0,
            k,
            self.hdmd_block_size,
            batch,
            false,
            gdn_perm,
        );
        rec.barrier();
        (&self.hdmd_buf, 0)
    }

    fn forward_inner(
        &mut self,
        token: Option<u32>,
        embd: Option<&[f32]>,
        pos: usize,
        page_table: &[u32],
        out: Out,
        gpu_argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        if self.cfg.spec().batched_decode {
            // Steps run through the batched layer loop (batch of one).
            let Some(tok) = token else {
                return Err(EngineError::Unsupported(format!("{}: embedding input", self.cfg.arch)));
            };
            self.forward_batch_chunk(&[tok], pos, out, None)?;
            if gpu_argmax {
                let best = self
                    .logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32);
                return Ok(best);
            }
            return Ok(None);
        }
        if let Some(e) = embd {
            self.ctx
                .upload(&self.x, 0, bytemuck::cast_slice(e))
                .map_err(|er| EngineError::Backend(er.to_string()))?;
        }
        let image = self.pending_image.take();
        if let Some((_, ds)) = &image {
            if !ds.is_empty() {
                self.ctx
                    .upload(&self.ds_buf, 0, bytemuck::cast_slice(ds))
                    .map_err(|er| EngineError::Backend(er.to_string()))?;
            }
        }
        let n_ds = image.as_ref().map_or(0, |(_, ds)| ds.len() / self.cfg.n_embd.max(1));
        let rope_pos = (pos as i64 + self.rope_delta) as u32;

        let c = &self.cfg;
        let ne = c.n_embd as u32;
        let t_rec = std::time::Instant::now();
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        if let Some(tok) = token {
            rec.embed(self.embd.ty, &self.embd.buf, tok, &self.x, 0, ne);
            rec.barrier();
            self.maybe_inv_hadamard_embd(&mut rec, 1);
        }

        if !self.layers.is_empty() {
            pre_norm(&mut rec, c, &self.x, 0, &self.layers[0].attn_norm, &self.xn, 0, ne, 1);
            rec.barrier();
        }

        // Submit the first layers while the CPU records the rest, so the GPU starts earlier: decode +5-9% on the 1.7B-4B
        // dense models (recording is 5-9% of a token, and the early submit also hides some submit latency). Layer 4 by
        // default, `OCAK_VK_SPLIT=<layer>` picks another, `OCAK_VK_SPLIT=0` switches it off.
        // The CPU's share of the FFNs (`cpu_dense_ffn`) cuts the recording at every layer already.
        let split_at = vk_split_layer(self.layers.len()).filter(|_| self.o_host.is_none());
        if let Some(io) = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            io.due = None;
        }
        let taps = self.tap_buf.as_ref().filter(|_| self.tap_steps && !self.tap_layers.is_empty());
        for (li, l) in self.layers.iter().enumerate() {
            if split_at == Some(li) && li > 0 {
                rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
            }
            if let (Some(tbuf), Some(ti)) = (taps, self.tap_layers.iter().position(|&x| x == li)) {
                rec.copy(&self.x, 0, tbuf, (ti * self.prefill_max * c.n_embd) as u64, ne);
            }
            match &l.mixer {
                VkMixer::FullAttn {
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
                } => {
                    let (xin, xoff) = self.prepare_hadamard(&mut rec, &self.xn, 0, ne, 1, wq.hadamard || wk.hadamard || wv.hadamard, None);
                    if *gated_q {
                        rec.qmv(wq.ty, &wq.buf, 0, xin, xoff, &self.qg, 0, wq.k, wq.m);
                    } else {
                        rec.qmv(wq.ty, &wq.buf, 0, xin, xoff, &self.q, 0, wq.k, wq.m);
                    }
                    rec.qmv(wk.ty, &wk.buf, 0, xin, xoff, &self.k, 0, wk.k, wk.m);
                    rec.qmv(wv.ty, &wv.buf, 0, xin, xoff, &self.v, 0, wv.k, wv.m);
                    if let Some(hg) = head_gate_w {
                        let (hin, hoff) = if hg.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmv(hg.ty, &hg.buf, 0, hin, hoff, &self.head_gate_buf, 0, hg.k, hg.m);
                    }
                    if let Some(ag) = attn_gate_w {
                        let (ain, aoff) = if ag.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmv(ag.ty, &ag.buf, 0, ain, aoff, &self.q_gate, 0, ag.k, ag.m);
                    }
                    rec.barrier();
                    if *gated_q {
                        rec.split_qg(&self.qg, &self.q, &self.q_gate, c.n_head as u32, c.head_dim as u32);
                        rec.barrier();
                    }
                    if bq.is_some() || bk.is_some() || bv.is_some() {
                        if let Some(b) = bq {
                            rec.add(&self.q, 0, b, 0, (c.n_head * c.head_dim) as u32);
                        }
                        if let Some(b) = bk {
                            rec.add(&self.k, 0, b, 0, wk.m);
                        }
                        if let Some(b) = bv {
                            rec.add(&self.v, 0, b, 0, wv.m);
                        }
                        rec.barrier();
                    }
                    if q_norm.is_some() || k_norm.is_some() {
                        if let Some(qn) = q_norm {
                            let (nh, hd) = qk_norm_dims(c, c.n_head as u32, c.head_dim as u32);
                            rec.rms_norm_heads(&self.q, 0, qn, nh, hd, c.eps);
                        }
                        if let Some(kn) = k_norm {
                            let (nh, hd) = qk_norm_dims(c, *n_head_kv, c.head_dim as u32);
                            rec.rms_norm_heads(&self.k, 0, kn, nh, hd, c.eps);
                        }
                        rec.barrier();
                    }
                    if let (Some((rp, _)), Some(sec)) = (&image, c.rope_sections) {
                        rec.rope_imrope(
                            &self.q,
                            0,
                            &self.k,
                            0,
                            c.n_head as u32,
                            *n_head_kv,
                            c.head_dim as u32,
                            c.n_rot as u32,
                            [rp[0], rp[1], rp[2], 0],
                            [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
                            *rope_base,
                        );
                    } else {
                        rec.rope_ext(
                            &self.q,
                            0,
                            &self.k,
                            0,
                            &self.rope_factors,
                            *use_rope_factors,
                            c.n_head as u32,
                            *n_head_kv,
                            c.head_dim as u32,
                            *n_rot,
                            rope_pos,
                            *rope_base,
                            c.rope_mode,
                        );
                    }
                    rec.barrier();
                    self.grow_queries(&mut rec, wq.m, [rope_pos as usize].into_iter());
                    let kv_buf = &self.kv[*kv_layer_idx];
                    rec.kv_write(
                        &self.k,
                        0,
                        &self.v,
                        0,
                        kv_buf,
                        0,
                        self.pt_for(*sliding_window),
                        0,
                        pos as u32,
                        *n_head_kv * c.head_dim as u32,
                        c.head_dim as u32,
                    );
                    rec.barrier();
                    rec.set_attn_sinks(attn_sinks.as_ref());
                    rec.attention_swa(
                        &self.q,
                        0,
                        kv_buf,
                        0,
                        self.pt_for(*sliding_window),
                        0,
                        &self.attn,
                        0,
                        c.n_head as u32,
                        *n_head_kv,
                        c.head_dim as u32,
                        pos as u32,
                        *sliding_window,
                    );
                    rec.set_attn_sinks(None);
                    rec.barrier();
                    self.record_attn_out(
                        &mut rec,
                        wo,
                        bo.as_ref(),
                        *gated_q || attn_gate_w.is_some(),
                        head_gate_w.is_some(),
                        1,
                        false,
                    );
                }
                VkMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(&mut rec, &self.xn, 0, ne, 1, in_proj.hadamard, None);
                    rec.qmv(in_proj.ty, &in_proj.buf, 0, xin, xoff, &self.bcx, 0, in_proj.k, in_proj.m);
                    rec.barrier();
                    rec.shortconv_step(&self.bcx, conv_w, state, &self.xn, ne, *l_cache);
                    rec.barrier();
                    let (oin, ooff) = self.prepare_hadamard(&mut rec, &self.xn, 0, out_proj.k, 1, out_proj.hadamard, None);
                    rec.qmv(out_proj.ty, &out_proj.buf, 0, oin, ooff, &self.o, 0, out_proj.k, out_proj.m);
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
                    conv_state,
                    ssm_state,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(&mut rec, &self.xn, 0, ne, 1, wqkv.hadamard || wgate.hadamard, None);
                    let (ain, aoff) = if walpha.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    let (bin, boff) = if wbeta.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    rec.qmv(wqkv.ty, &wqkv.buf, 0, xin, xoff, &self.qkv_raw, 0, wqkv.k, wqkv.m);
                    rec.qmv(wgate.ty, &wgate.buf, 0, xin, xoff, &self.z_buf, 0, wgate.k, wgate.m);
                    rec.qmv(walpha.ty, &walpha.buf, 0, ain, aoff, &self.alpha_buf, 0, walpha.k, walpha.m);
                    rec.qmv(wbeta.ty, &wbeta.buf, 0, bin, boff, &self.beta_buf, 0, wbeta.k, wbeta.m);
                    rec.barrier();
                    rec.ssm_conv_silu(&self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv);
                    rec.barrier();
                    rec.deltanet_step(
                        &self.qkv_conv,
                        &self.alpha_buf,
                        &self.beta_buf,
                        dt_bias,
                        ssm_a,
                        ssm_state,
                        &self.dn_out,
                        *n_k_heads,
                        *n_v_heads,
                        *state_dim,
                        c.eps,
                    );
                    rec.barrier();
                    rec.gated_rms_norm(&self.dn_out, ssm_norm, &self.z_buf, &self.dn_norm, *n_v_heads, *state_dim, c.eps);
                    rec.barrier();
                    let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                    let (oin, ooff) = self.prepare_hadamard(&mut rec, &self.dn_norm, 0, wout.k, 1, wout.hadamard, perm);
                    rec.qmv(wout.ty, &wout.buf, 0, oin, ooff, &self.o, 0, wout.k, wout.m);
                    rec.barrier();
                }
            }
            let last = if out.logits || out.hidden {
                LastLayer::Norm(&self.hidden_buf)
            } else {
                LastLayer::Add
            };
            let ds = (li < n_ds).then(|| (li * c.n_embd) as u64);
            self.record_layer_tail(&mut rec, li, 1, false, ds, last)?;
        }

        if out.logits {
            self.record_lm_head(&mut rec, &self.hidden_buf, 0, &self.logits_buf, 1, false);
            if gpu_argmax {
                rec.argmax(&self.logits_buf, 0, &self.argmax_buf, c.n_vocab as u32);
                rec.barrier();
            }
        }
        self.cpu_ffn_finish(&rec);
        // Reads recorded into the same submit (no separate download round trips).
        let mut idx = [0u32; 1];
        {
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(2);
            if out.hidden {
                reads.push((&self.hidden_buf, 0, bytemuck::cast_slice_mut(&mut self.hidden)));
            }
            if out.logits {
                if gpu_argmax {
                    reads.push((&self.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx)));
                } else {
                    reads.push((&self.logits_buf, 0, bytemuck::cast_slice_mut(&mut self.logits)));
                }
            }
            let row = c.n_embd * 4;
            let first = self.tap_accum.len();
            if let Some(tbuf) = taps {
                self.tap_accum.resize(first + self.tap_layers.len() * c.n_embd, 0.0);
                let out: &mut [u8] = bytemuck::cast_slice_mut(&mut self.tap_accum[first..]);
                for (ti, r) in out.chunks_exact_mut(row).enumerate() {
                    reads.push((tbuf, (ti * self.prefill_max * row) as u64, r));
                }
            }
            let mut ids = vec![0u32; self.expert_trace.as_ref().map_or(0, |t| c.n_layer * t.n_used)];
            if let Some(tr) = &self.expert_trace {
                reads.push((&tr.buf, 0, bytemuck::cast_slice_mut(&mut ids)));
            }
            let t_sub = std::time::Instant::now();
            rec.finish_and_read(&mut reads).map_err(|e| EngineError::Backend(e.to_string()))?;
            if rec_prof_on() {
                rec_prof_report(t_sub.duration_since(t_rec), t_sub.elapsed());
            }
            if let Some(tr) = self.expert_trace.as_mut() {
                tr.write(&ids, c);
            }
            if self.stats_every > 0 {
                self.stats_tokens += 1;
                if self.stats_tokens.is_multiple_of(self.stats_every) {
                    self.print_expert_cache_stats();
                }
            }
        }
        if self.tap_steps {
            self.trim_taps();
        }
        if out.logits && gpu_argmax {
            return Ok(Some(idx[0]));
        }
        Ok(None)
    }

    /// Upload the page table unless pt_buf already holds exactly these entries (prefix
    /// comparison is not enough: entries are rewritten when sequences fork / reuse pages).
    fn upload_pt(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if let Some(swa) = &self.swa {
            let mut want = Vec::new();
            swa.plan.fill_table(swa.lease, page_table.len(), &mut want);
            self.upload_swa_pt(&want)?;
        }
        self.upload_global_pt(page_table)
    }

    /// Uploads the SWA page table unless `swa.pt` already holds exactly these entries.
    fn upload_swa_pt(&mut self, want: &[u32]) -> Result<(), EngineError> {
        let Some(swa) = &mut self.swa else { return Ok(()) };
        if swa.last.len() >= want.len() && swa.last[..want.len()] == *want {
            return Ok(());
        }
        self.ctx
            .upload(&swa.pt, 0, bytemuck::cast_slice(want))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if swa.last.len() < want.len() {
            swa.last.resize(want.len(), 0);
        }
        swa.last[..want.len()].copy_from_slice(want);
        Ok(())
    }

    /// The page table for a layer with sliding window `window` (0 = global attention).
    fn pt_for(&self, window: u32) -> &Buffer {
        match &self.swa {
            Some(s) if window > 0 => &s.pt,
            _ => &self.pt_buf,
        }
    }

    /// Grows non-SWA per-layer KV buffers on demand so `need_pages` physical pages fit.
    /// Copies one layer at a time so transient peak memory overhead is a single layer (~few MiB).
    fn ensure_kv_cap(&mut self, need_pages: usize) -> Result<(), EngineError> {
        if need_pages <= self.kv_cap_pages {
            return Ok(());
        }
        if need_pages > self.kv_max_pages {
            return Err(EngineError::Context(format!(
                "KV page {need_pages} exceeds pool limit {}",
                self.kv_max_pages
            )));
        }
        let mut new_cap = self.kv_cap_pages.max(64);
        while new_cap < need_pages {
            new_cap = (new_cap * 2).min(self.kv_max_pages);
        }
        for i in 0..self.kv.len() {
            if self.kv_is_swa[i] {
                continue;
            }
            let pw = self.kv_page_words[i];
            let old_bytes = (self.kv_cap_pages * pw) as u64 * 4;
            let new_bytes = ((new_cap * pw) as u64 * 4).max(16);
            let new_buf = if self.kv_gtt {
                self.ctx
                    .create_gtt_buffer(new_bytes)
                    .map_err(|e| EngineError::Backend(e.to_string()))?
            } else {
                self.ctx
                    .create_device_buffer(new_bytes)
                    .map_err(|e| EngineError::Backend(e.to_string()))?
            };
            if old_bytes > 0 {
                let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.copy_buf_bytes(&self.kv[i], &new_buf, old_bytes);
                rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            }
            self.kv[i] = new_buf;
        }
        self.kv_cap_pages = new_cap;
        Ok(())
    }

    fn upload_global_pt(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if let Some(&max_p) = page_table.iter().max() {
            self.ensure_kv_cap(max_p as usize + 1)?;
        }
        if self.pt_last.len() >= page_table.len() && self.pt_last[..page_table.len()] == *page_table {
            return Ok(());
        }
        self.ctx
            .upload(&self.pt_buf, 0, bytemuck::cast_slice(page_table))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if self.pt_last.len() < page_table.len() {
            self.pt_last.resize(page_table.len(), 0);
        }
        self.pt_last[..page_table.len()].copy_from_slice(page_table);
        Ok(())
    }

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
    fn forward_multi_slot_batched(&mut self, slots: &[SlotStep<'_>], pt_offs: &[u64]) -> Result<Vec<Vec<f32>>, EngineError> {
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
        let r = self.record_slot_rows(&toks);
        self.slot_rows.clear();
        r
    }

    fn record_slot_rows(&self, toks: &[u32]) -> Result<Vec<Vec<f32>>, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let c = &self.cfg;
        let batch = toks.len() as u32;
        let lbuf = if toks.len() > 2 {
            &self.multi_logits_buf.as_ref().unwrap().1
        } else {
            &self.logits_buf2
        };
        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_attn_softcap(c.attn_softcap);
        rec.set_attn_vis_end(0);
        rec.set_defer_barriers(true);
        // Every row is a single-token decode: split-K attention keeps long contexts fast.
        rec.set_attn_split(true);
        self.record_batch_layers(&mut rec, toks, 0, false, 0..self.layers.len(), LastFfn::All)?;
        rec.rms_norm_batch(&self.x, 0, &self.out_norm, 0, &self.xn, 0, c.n_embd as u32, c.eps, batch);
        rec.barrier();
        self.record_lm_head(&mut rec, &self.xn, 0, lbuf, batch, true);
        rec.finish_and_wait().map_err(be)?;
        let mut all = vec![0f32; toks.len() * c.n_vocab];
        self.ctx.download(lbuf, 0, bytemuck::cast_slice_mut(&mut all)).map_err(be)?;
        Ok(all.chunks_exact(c.n_vocab).map(|ch| ch.to_vec()).collect())
    }

    /// Runs the layers of a batch from `l0` on in submits that stay short, up to the last ones that fit in one, which the
    /// caller records with what follows them; returns the first of those.
    fn submit_layers(&mut self, chunk: &[u32], pos0: usize, mut l0: usize) -> Result<usize, EngineError> {
        // Small batches (decode-time verify / commit) stay in one submit unless the context makes them slow: each extra
        // submit costs a CPU-GPU round trip.
        let split = chunk.len() > 1;
        let n_layer = self.layers.len();
        // A batch costs about 64 rows' worth of attention on top of its own rows.
        let (rows, most) = match chunk.len() {
            n @ 0..=63 => (n + 64, n_layer),
            n => (n + 64, LAYERS_PER_SUBMIT),
        };
        let keys = pos0 + chunk.len();
        while split && n_layer - l0 > self.pacer.layers_up_to(rows, keys, most) {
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

    /// `denoise` with the page table uploaded.
    fn run_canvas(&mut self, step: &CanvasStep) -> Result<CanvasGuess, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let n = step.tokens.len();
        let (rows, ne) = (n as u32, self.cfg.n_embd as u32);
        let ctx = self.ctx.clone();
        let canvas = || self.canvas.as_ref().expect("checked by denoise");
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        rec.embed_batch(self.embd.ty, &self.embd.buf, step.tokens, &self.x, 0, ne);
        rec.barrier();
        self.maybe_inv_hadamard_embd(&mut rec, rows);
        if !step.first {
            // What the last step expected here, through a small FFN.
            let cv = canvas();
            rec.rms_norm_batch(&cv.soft, 0, &cv.pre_norm, 0, &self.xn, 0, ne, self.cfg.eps, rows);
            rec.barrier();
            let [gate, up, down] = &cv.ffn;
            self.record_ffn(&mut rec, [gate, up, down], &self.o, rows, true);
            rec.add(&self.x, 0, &self.o, 0, rows * ne);
            rec.barrier();
        }
        rec.rms_norm_batch(&self.x, 0, &self.ones, 0, &self.x, 0, ne, self.cfg.eps, rows);
        rec.finish_and_wait().map_err(be)?;

        let l0 = self.submit_layers(step.tokens, step.pos, 0)?;
        let c = &self.cfg;
        let cv = self.canvas.as_ref().expect("checked by denoise");
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_attn_softcap(c.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        rec.set_attn_split(false);
        self.record_batch_layers(&mut rec, step.tokens, step.pos, false, l0..self.layers.len(), LastFfn::All)?;
        rec.rms_norm_batch(&self.x, 0, &self.out_norm, 0, &self.xn, 0, ne, c.eps, rows);
        rec.barrier();
        for row0 in (0..rows).step_by(CANVAS_ROWS) {
            let part = (rows - row0).min(CANVAS_ROWS as u32);
            let src = row0 as u64 * ne as u64;
            self.record_lm_head(&mut rec, &self.xn, src, &cv.logits, part, true);
            let bufs = [&cv.logits, &cv.res, &cv.list];
            rec.canvas_sample(bufs, c.n_vocab as u32, step.temp, step.seed, row0, part);
            rec.barrier();
            let bufs = [&*self.embd.buf, &cv.list, &cv.res, &cv.soft];
            rec.embed_soft(self.embd.ty, bufs, ne, c.embd_scale, row0, part);
            rec.barrier();
        }
        let mut res = vec![0u32; n * 4];
        rec.finish_and_read(&mut [(&cv.res, 0, bytemuck::cast_slice_mut(&mut res))])
            .map_err(be)?;
        let rows = res.chunks_exact(4);
        Ok(CanvasGuess {
            best: rows.clone().map(|r| r[0]).collect(),
            drawn: rows.clone().map(|r| r[1]).collect(),
            entropy: rows.map(|r| f32::from_bits(r[2])).collect(),
        })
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
        let n_layer = self.layers.len();
        let mut l0 = 0usize;
        // OCAK_VK_TRACE_LAYERS=1: one submit per layer, printing the residual stream's statistics of the last token.
        if std::env::var_os("OCAK_VK_TRACE_LAYERS").is_some() {
            let last = chunk.len() - 1;
            for li in 0..n_layer {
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
        l0 = self.submit_layers(chunk, pos0, l0)?;
        let c = &self.cfg;
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        // Batched-decode architectures decode through this path with batch 1: keep split-K attention for long contexts.
        rec.set_attn_split(chunk.len() == 1 && self.cfg.spec().batched_decode);
        let last_ffn = if collect_hiddens.is_some() || chunk.len() < 2 || c.spec().batched_decode {
            LastFfn::All
        } else if out.logits || out.hidden {
            LastFfn::LastRow
        } else {
            LastFfn::Skip
        };
        // A one-token batched decode step submits the first layers early, like `forward_inner`.
        match vk_split_layer(n_layer).filter(|&sp| chunk.len() == 1 && c.spec().batched_decode && sp > l0 && sp < n_layer) {
            Some(sp) => {
                self.record_batch_layers(&mut rec, chunk, pos0, false, l0..sp, last_ffn)?;
                rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
                self.record_batch_layers(&mut rec, chunk, pos0, false, sp..n_layer, last_ffn)?;
            }
            None => self.record_batch_layers(&mut rec, chunk, pos0, false, l0..n_layer, last_ffn)?,
        }

        let last_off = ((chunk.len() - 1) * c.n_embd) as u64;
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
                .download(&self.xn, (first * c.n_embd) as u64, bytemuck::cast_slice_mut(&mut batch_h))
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

    /// Record layers `layers` of a batched forward pass (token embedding included when the
    /// range starts at layer 0). Activations live in GPU buffers, so consecutive ranges may be
    /// recorded into separate submits.
    fn record_batch_layers(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        chunk: &[u32],
        pos0: usize,
        snap_after_t0: bool,
        layers: std::ops::Range<usize>,
        last_ffn: LastFfn,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let batch = chunk.len() as u32;
        let ne = c.n_embd as u32;
        let l_start = layers.start;
        let image_n_ds = self.image_batch;
        let slot_rows = &self.slot_rows;
        debug_assert!(slot_rows.is_empty() || (slot_rows.len() == chunk.len() && image_n_ds.is_none()));
        // Recurrent-state snapshot slots are numbered over the non-attention layers.
        let mut rec_snap_idx = self.layers[..layers.start]
            .iter()
            .filter(|l| !matches!(l.mixer, VkMixer::FullAttn { .. }))
            .count();

        if layers.start == 0 && image_n_ds.is_none() && !self.denoising {
            rec.embed_batch(self.embd.ty, &self.embd.buf, chunk, &self.x, 0, ne);
            rec.barrier();
            self.maybe_inv_hadamard_embd(rec, batch);
        }
        if layers.start == 0 {
            // Image rows (`x` uploaded, unscaled) take the per-layer token row of token 0, as llama.cpp does:
            // `forward_image_batch` passes zeros as the chunk.
            if let Some(ple_tok) = &self.ple_tok {
                // Gemma 4 per-layer inputs for every layer at once (see `ple_combine.comp`).
                let d = c.per_layer_dim as u32;
                let total = (c.per_layer_dim * c.n_layer) as u32;
                rec.embed_batch(ple_tok.ty, &ple_tok.buf, chunk, &self.ple_raw, 0, total);
                for (l, w) in self.ple_proj.iter().enumerate() {
                    let off = (l * self.prefill_max * c.per_layer_dim) as u64;
                    rec.qmm(w.ty, &w.buf, 0, &self.x, 0, &self.ple_tmp, off, w.k, w.m, batch);
                }
                rec.barrier();
                rec.ple_combine(
                    &self.ple_tmp,
                    &self.ple_raw,
                    self.ple_proj_norm.as_ref().expect("ple norm"),
                    &self.ple_buf,
                    d,
                    c.n_layer as u32,
                    self.prefill_max as u32,
                    batch,
                    c.eps,
                    1.0 / (c.n_embd as f32).sqrt(),
                );
                rec.barrier();
            }
        }

        // The residual add closing each layer is fused with the next layer's attn norm
        // (add_rms_norm_batch: bit-identical to the decode path's add_rms_norm).
        let ends_model = layers.end == self.layers.len();
        let layer_list = &self.layers[layers];
        for (li, l) in layer_list.iter().enumerate() {
            if let (Some(tbuf), Some(ti)) = (&self.tap_buf, self.tap_layers.iter().position(|&x| x == l_start + li)) {
                let dst_off = (ti * self.prefill_max * c.n_embd) as u64;
                rec.copy(&self.x, 0, tbuf, dst_off, batch * ne);
            }
            if li == 0 {
                pre_norm(rec, c, &self.x, 0, &l.attn_norm, &self.xn, 0, ne, batch);
                rec.barrier();
            }
            match &l.mixer {
                VkMixer::FullAttn {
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
                    head_dim: layer_hd,
                    n_head: layer_nh,
                    n_rot: layer_nr,
                    writes_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                } => {
                    // Per-layer geometry (equals the model-wide values except for Gemma 4).
                    let (hd, nh, nr) = (*layer_hd, *layer_nh, *layer_nr);
                    let qd = nh * hd;
                    let kv_dim = (*n_head_kv as usize) * hd as usize;
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, wq.hadamard || wk.hadamard || wv.hadamard, None);
                    if *gated_q {
                        rec.qmm(wq.ty, &wq.buf, 0, xin, xoff, &self.qg, 0, wq.k, wq.m, batch);
                    } else {
                        rec.qmm(wq.ty, &wq.buf, 0, xin, xoff, &self.q, 0, wq.k, wq.m, batch);
                    }
                    if *writes_kv {
                        rec.qmm(wk.ty, &wk.buf, 0, xin, xoff, &self.k, 0, wk.k, wk.m, batch);
                        rec.qmm(wv.ty, &wv.buf, 0, xin, xoff, &self.v, 0, wv.k, wv.m, batch);
                    }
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
                        rec.split_qg_batch(&self.qg, &self.q, &self.q_gate, nh, hd, batch);
                        rec.barrier();
                    }
                    if bq.is_some() || bk.is_some() || bv.is_some() {
                        if let Some(bias) = bq {
                            rec.add_bias_batch(&self.q, 0, bias, 0, qd, batch);
                        }
                        if let Some(bias) = bk {
                            rec.add_bias_batch(&self.k, 0, bias, 0, wk.m, batch);
                        }
                        if let Some(bias) = bv {
                            rec.add_bias_batch(&self.v, 0, bias, 0, wv.m, batch);
                        }
                        rec.barrier();
                    }
                    if q_norm.is_some() || k_norm.is_some() {
                        if let Some(qn) = q_norm {
                            let (qh, qd) = qk_norm_dims(c, nh, hd);
                            rec.rms_norm_heads_batch(&self.q, 0, qn, qh, qd, c.eps, batch);
                        }
                        if *writes_kv {
                            if let Some(kn) = k_norm {
                                let (kh, kd) = qk_norm_dims(c, *n_head_kv, hd);
                                rec.rms_norm_heads_batch(&self.k, 0, kn, kh, kd, c.eps, batch);
                            }
                            if c.spec().v_norm_unweighted {
                                // Unweighted per-head V normalization (e.g. Gemma 4).
                                rec.rms_norm_heads_batch(&self.v, 0, &self.ones, *n_head_kv, hd, c.eps, batch);
                            }
                        }
                        rec.barrier();
                    }
                    if !slot_rows.is_empty() {
                        // One decode step per sequence: each row has its own position and page table.
                        let nkv = if *writes_kv { *n_head_kv } else { 0 };
                        rec.set_attn_sinks(attn_sinks.as_ref());
                        for (b, r) in slot_rows.iter().enumerate() {
                            rec.rope_ext(
                                &self.q,
                                (b * qd as usize) as u64,
                                &self.k,
                                (b * kv_dim) as u64,
                                &self.rope_factors,
                                *use_rope_factors,
                                nh,
                                nkv,
                                hd,
                                nr,
                                r.rope_pos,
                                *rope_base,
                                c.rope_mode,
                            );
                        }
                        rec.barrier();
                        self.grow_queries(rec, qd, slot_rows.iter().map(|r| r.rope_pos as usize));
                        let kv_buf = &self.kv[*kv_layer_idx];
                        let pt = self.pt_for(*sliding_window);
                        if *writes_kv {
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            for (b, r) in slot_rows.iter().enumerate() {
                                rec.kv_write(
                                    &self.k,
                                    (b * kv_dim) as u64,
                                    &self.v,
                                    (b * kv_dim) as u64,
                                    kv_buf,
                                    0,
                                    pt,
                                    r.pt_off,
                                    r.pos,
                                    kv_dim as u32,
                                    hd,
                                );
                            }
                            rec.barrier();
                        }
                        rec.set_attn_sinks(attn_sinks.as_ref());
                        for (b, r) in slot_rows.iter().enumerate() {
                            rec.attention_swa(
                                &self.q,
                                (b * qd as usize) as u64,
                                kv_buf,
                                0,
                                pt,
                                r.pt_off,
                                &self.attn,
                                (b * qd as usize) as u64,
                                nh,
                                *n_head_kv,
                                hd,
                                r.pos,
                                *sliding_window,
                            );
                        }
                    } else {
                        if let (Some(_), Some(sec)) = (image_n_ds, c.rope_sections) {
                            rec.rope_imrope_batch(
                                &self.q,
                                0,
                                &self.k,
                                0,
                                &self.img_pos_buf,
                                c.n_head as u32,
                                *n_head_kv,
                                c.head_dim as u32,
                                c.n_rot as u32,
                                [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
                                *rope_base,
                                batch,
                            );
                        } else {
                            rec.rope_ext_batch(
                                &self.q,
                                0,
                                &self.k,
                                0,
                                &self.rope_factors,
                                *use_rope_factors,
                                nh,
                                if *writes_kv { *n_head_kv } else { 0 },
                                hd,
                                nr,
                                (pos0 as i64 + self.rope_delta) as u32,
                                *rope_base,
                                c.rope_mode,
                                batch,
                            );
                        }
                        rec.barrier();
                        let first = (pos0 as i64 + self.rope_delta) as usize;
                        self.grow_queries(rec, qd, first..first + chunk.len());
                        let kv_buf = &self.kv[*kv_layer_idx];
                        if *writes_kv {
                            rec.kv_write_batch(
                                &self.k,
                                0,
                                &self.v,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                pos0 as u32,
                                kv_dim as u32,
                                hd,
                                batch,
                            );
                            rec.barrier();
                        }
                        if self.denoising && *sliding_window > 0 {
                            // Every row of a canvas has the window of the first (rounded to whole pages), so the keys
                            // before it are cut off by starting there.
                            let page = (pos0 + 1).saturating_sub(*sliding_window as usize) / ocak_kv::PAGE_TOKENS;
                            rec.set_attn_vis_end(self.image_vis_end - (page * ocak_kv::PAGE_TOKENS) as u32);
                            rec.attention_prefill(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                page as u64,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                0,
                                0,
                                batch,
                            );
                            rec.set_attn_vis_end(self.image_vis_end);
                        } else if hd > 256 && batch >= 16 && !rec.prefill_flash_wide(nh, *n_head_kv, hd) {
                            rec.attention_wide(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else if batch >= 16 {
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            rec.attention_prefill(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else if self.image_vis_end > 0 && !self.drafting {
                            // A small bidirectional image block: the split-K decode kernels are causal only.
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            rec.attention_batch(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else {
                            // Small batches (speculative verify): per-token decode attention keeps
                            // split-K parallelism over long contexts.
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            for b in 0..chunk.len() {
                                // Each token of a drafting block sees the whole block.
                                let last = self.image_vis_end.checked_sub(1).unwrap_or((pos0 + b) as u32);
                                rec.attention_swa(
                                    &self.q,
                                    (b * qd as usize) as u64,
                                    kv_buf,
                                    0,
                                    self.pt_for(*sliding_window),
                                    0,
                                    &self.attn,
                                    (b * qd as usize) as u64,
                                    nh,
                                    *n_head_kv,
                                    hd,
                                    last,
                                    *sliding_window,
                                );
                            }
                        }
                    }
                    rec.set_attn_sinks(None);
                    rec.barrier();
                    if *gated_q || attn_gate_w.is_some() {
                        rec.mul_sigmoid(&self.attn, &self.q_gate, batch * qd);
                        rec.barrier();
                    }
                    if head_gate_w.is_some() {
                        rec.mul_head_sigmoid_batch(&self.attn, &self.head_gate_buf, nh, hd, batch);
                        rec.barrier();
                    }
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.attn, 0, wo.k, batch, wo.hadamard, None);
                    rec.qmm(wo.ty, &wo.buf, 0, oin, ooff, &self.o, 0, wo.k, wo.m, batch);
                    let lora = self.mask_lora.as_ref().filter(|_| self.drafting);
                    if let Some(lo) = lora {
                        let (down, _) = &lo.layers[l_start + li];
                        by_eight(rec, down, &self.attn, &lo.mid, batch);
                    }
                    rec.barrier();
                    if let Some(lo) = lora {
                        let (_, up) = &lo.layers[l_start + li];
                        by_eight(rec, up, &lo.mid, &lo.out, batch);
                        rec.barrier();
                        rec.add(&self.o, 0, &lo.out, 0, up.m * batch);
                        rec.barrier();
                    }
                    if let Some(b) = bo {
                        for t in 0..batch {
                            rec.add(&self.o, (t * wo.m) as u64, b, 0, wo.m);
                        }
                        rec.barrier();
                    }
                }
                VkMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, in_proj.hadamard, None);
                    rec.qmm(in_proj.ty, &in_proj.buf, 0, xin, xoff, &self.bcx, 0, in_proj.k, in_proj.m, batch);
                    rec.barrier();
                    if snap_after_t0 && (2..=max_verify() as u32).contains(&batch) {
                        let snap = &self.rec_snaps.as_ref().unwrap()[rec_snap_idx].0;
                        rec.shortconv_step_batch_snap(&self.bcx, conv_w, state, &self.xn, ne, *l_cache, batch, snap);
                        rec.barrier();
                    } else {
                        rec.shortconv_step_batch(&self.bcx, conv_w, state, &self.xn, ne, *l_cache, batch);
                        rec.barrier();
                    }
                    rec_snap_idx += 1;
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.xn, 0, out_proj.k, batch, out_proj.hadamard, None);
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
                    conv_state,
                    ssm_state,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, wqkv.hadamard || wgate.hadamard, None);
                    let (ain, aoff) = if walpha.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    let (bin, boff) = if wbeta.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    rec.qmm(wqkv.ty, &wqkv.buf, 0, xin, xoff, &self.qkv_raw, 0, wqkv.k, wqkv.m, batch);
                    rec.qmm(wgate.ty, &wgate.buf, 0, xin, xoff, &self.z_buf, 0, wgate.k, wgate.m, batch);
                    rec.qmm(walpha.ty, &walpha.buf, 0, ain, aoff, &self.alpha_buf, 0, walpha.k, walpha.m, batch);
                    rec.qmm(wbeta.ty, &wbeta.buf, 0, bin, boff, &self.beta_buf, 0, wbeta.k, wbeta.m, batch);
                    rec.barrier();
                    if snap_after_t0 && (2..=max_verify() as u32).contains(&batch) {
                        // All verified tokens in one dispatch per kernel; the kernels also write
                        // the exact state after each token but the last (rollback points for
                        // rejected drafts) to the snapshot slots from registers.
                        let snaps = self.rec_snaps.as_ref().unwrap();
                        let n = batch - 1;
                        rec.ssm_conv_silu_batch_snap(
                            &self.qkv_raw,
                            conv_w,
                            conv_state,
                            &self.qkv_conv,
                            *conv_ch,
                            *k_conv,
                            batch,
                            Some((&snaps[rec_snap_idx].0, n)),
                        );
                        rec.barrier();
                        rec.deltanet_step_batch_snap(
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                            Some((snaps[rec_snap_idx].1.as_ref().unwrap(), n)),
                        );
                        rec.barrier();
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
                    } else {
                        rec.ssm_conv_silu_batch(&self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv, batch);
                        rec.barrier();
                        rec.deltanet_step_batch(
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                        );
                        rec.barrier();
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
                    }
                    rec_snap_idx += 1;
                    let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.dn_norm, 0, wout.k, batch, wout.hadamard, perm);
                    rec.qmm(wout.ty, &wout.buf, 0, oin, ooff, &self.o, 0, wout.k, wout.m, batch);
                    rec.barrier();
                }
            }
            let model_last = ends_model && li + 1 == layer_list.len();
            // The per-layer embedding branch needs the full residual stream of every row.
            let last_ffn = if model_last && !c.spec().batched_decode {
                last_ffn
            } else {
                LastFfn::All
            };
            if last_ffn == LastFfn::Skip {
                // Nothing reads this chunk's output past the last layer's attention block.
                continue;
            }
            // LastRow: only the final row goes through the FFN (written to row 0 of xn / o).
            let (rows, x_last) = if last_ffn == LastFfn::LastRow {
                (1u32, ((batch - 1) * ne) as u64)
            } else {
                (batch, 0)
            };
            if let Some(pan) = &l.post_attn_norm {
                rec.rms_norm_batch(&self.o, x_last, pan, 0, &self.o, x_last, ne, c.post_eps, rows);
                rec.barrier();
            }
            if l.routers.is_some() {
                self.record_streams_mid(rec, l, rows);
                pre_norm(rec, c, &self.x, 0, &l.ffn_norm, &self.xn, 0, ne, rows);
            } else {
                add_pre_norm(rec, c, &self.x, x_last, &self.o, x_last, &l.ffn_norm, &self.xn, 0, ne, rows);
            }
            rec.barrier();
            let batch = rows;
            if let Some(moe) = &l.moe {
                self.record_moe_ffn(rec, l, moe, batch);
            } else if l.cpu_ffn.is_some() && chunk.len() == 1 && rec.can_split() {
                self.cpu_dense_ffn(rec, l_start + li, l)?;
            } else {
                let (fin, foff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, l.gate.hadamard || l.up.hadamard, None);
                rec.qmm(l.gate.ty, &l.gate.buf, 0, fin, foff, &self.gate, 0, l.gate.k, l.gate.m, batch);
                rec.qmm(l.up.ty, &l.up.buf, 0, fin, foff, &self.up, 0, l.up.k, l.up.m, batch);
                rec.barrier();
                if c.act_gelu {
                    rec.geglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * l.gate.m, c.gelu_erf);
                    rec.barrier();
                    let (din, doff) = self.prepare_hadamard(rec, &self.act, 0, l.down.k, batch, l.down.hadamard, None);
                    rec.qmm(l.down.ty, &l.down.buf, 0, din, doff, &self.o, 0, l.down.k, l.down.m, batch);
                } else if !l.down.hadamard
                    && rec
                        .quantize_swiglu_q8(&self.gate, 0, &self.up, 0, &self.act, 0, l.gate.m, batch, l.down.ty, true)
                        .is_some()
                {
                    rec.qmm(l.down.ty, &l.down.buf, 0, &self.act, 0, &self.o, 0, l.down.k, l.down.m, batch);
                } else {
                    rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * l.gate.m);
                    rec.barrier();
                    let (din, doff) = self.prepare_hadamard(rec, &self.act, 0, l.down.k, batch, l.down.hadamard, None);
                    rec.qmm(l.down.ty, &l.down.buf, 0, din, doff, &self.o, 0, l.down.k, l.down.m, batch);
                }
                rec.barrier();
                self.record_host_neurons(rec, l, batch, true);
            }
            if let Some(pfn) = &l.post_ffw_norm {
                rec.rms_norm_batch(&self.o, 0, pfn, 0, &self.o, 0, ne, c.post_eps, batch);
                rec.barrier();
            }
            if let Some(n_ds) = image_n_ds {
                let abs_li = l_start + li;
                if abs_li < n_ds {
                    // DeepStack: x += o + ds[layer] (folded into o so the fused add + norm stays exact).
                    let off = (abs_li * self.prefill_max * c.n_embd) as u64;
                    rec.add(&self.o, 0, &self.ds_batch_buf, off, batch * ne);
                    rec.barrier();
                }
            }
            let out_scale = match &c.canvas {
                Some(cv) if self.denoising => cv.out_scale[l_start + li],
                _ => l.out_scale,
            };
            if l.ple.is_some() || out_scale != 1.0 {
                // Per-layer embedding branch / layer output scale epilogue.
                rec.add(&self.x, 0, &self.o, 0, batch * ne);
                rec.barrier();
                if let Some(ple) = &l.ple {
                    let d = c.per_layer_dim as u32;
                    rec.qmm(
                        ple.inp_gate.ty,
                        &ple.inp_gate.buf,
                        0,
                        &self.x,
                        0,
                        &self.gate,
                        0,
                        ple.inp_gate.k,
                        ple.inp_gate.m,
                        batch,
                    );
                    rec.barrier();
                    let ple_off = ((l_start + li) * self.prefill_max * c.per_layer_dim) as u64;
                    rec.geglu(&self.gate, 0, &self.ple_buf, ple_off, &self.act, 0, batch * d, false);
                    rec.barrier();
                    rec.qmm(
                        ple.proj.ty,
                        &ple.proj.buf,
                        0,
                        &self.act,
                        0,
                        &self.o,
                        0,
                        ple.proj.k,
                        ple.proj.m,
                        batch,
                    );
                    rec.barrier();
                    rec.rms_norm_batch(&self.o, 0, &ple.post_norm, 0, &self.o, 0, ne, c.eps, batch);
                    rec.barrier();
                    rec.add(&self.x, 0, &self.o, 0, batch * ne);
                    rec.barrier();
                }
                if out_scale != 1.0 {
                    rec.scale(&self.x, 0, batch * ne, out_scale);
                    rec.barrier();
                }
                if c.loop_norm_after(l_start + li) {
                    rec.add(&self.x, x_last, &self.o, 0, batch * ne);
                    rec.barrier();
                    rec.rms_norm_batch(&self.x, x_last, &self.out_norm, 0, &self.x, x_last, ne, c.eps, batch);
                    rec.barrier();
                    if let Some(next) = layer_list.get(li + 1) {
                        pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                        rec.barrier();
                    }
                    continue;
                }
                if let Some(next) = layer_list.get(li + 1) {
                    pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                    rec.barrier();
                }
                continue;
            }
            if c.loop_norm_after(l_start + li) {
                rec.add(&self.x, x_last, &self.o, 0, batch * ne);
                rec.barrier();
                rec.rms_norm_batch(&self.x, x_last, &self.out_norm, 0, &self.x, x_last, ne, c.eps, batch);
                rec.barrier();
                if let Some(next) = layer_list.get(li + 1) {
                    pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                    rec.barrier();
                }
                continue;
            }
            if self.streams_end(l_start + li) {
                self.record_streams_end(rec, l_start + li, batch);
                if let Some(next) = layer_list.get(li + 1) {
                    pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                    rec.barrier();
                }
                continue;
            }
            if let Some(next) = layer_list.get(li + 1) {
                add_pre_norm(rec, c, &self.x, 0, &self.o, 0, &next.attn_norm, &self.xn, 0, ne, batch);
            } else {
                rec.add(&self.x, x_last, &self.o, 0, batch * ne);
            }
            rec.barrier();
        }
        self.cpu_ffn_finish(rec);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_prefill_batch_fits_vram_and_ring() {
        let row = 300 << 10; // Qwen3-30B-A3B: about 300 KB per token
        assert_eq!(moe_prefill_batch(4 << 30, row, None), 2048);
        assert_eq!(moe_prefill_batch(800 << 20, row, None), 1024);
        assert_eq!(moe_prefill_batch(100 << 20, row, None), PREFILL_BATCH_TIGHT);
        // A batch must never exceed what the sliding-window ring absorbs, however much VRAM is free.
        assert_eq!(moe_prefill_batch(u64::MAX, row, Some(512)), 512);
        const { assert!(PREFILL_BATCH <= crate::swa_pool::SWA_CHUNK) };
    }
}
