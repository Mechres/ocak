//! Native hybrid GPU+CPU executor for `inkling2_loop` (`Inkling-2-Mini`, 26.4B looped MoE):
//! - 24 physical layers with middle 12 (`[6..18)`) looped 3x (48 logical layer visits & cache slots)
//! - Depth-wise Attention Residuals (`mix` over block outputs) + cross-pass loop controllers (`gain`/`forget`)
//! - Causal `ShortConv` on K, V, attn_out, ffn_out (with dynamic per-head taps on full-attention layers)
//! - Relative-position bias + per-query attention sinks + Q/K/R L2 clipping + log-scaled full attention
//! - 128-expert / 8-active MoE with `NVFP4` weights, per-expert `.scale`, sigmoid routing + `SITU` activation
//! - Hybrid VRAM+RAM MoE: dense/attention/loop/output + `gpu_moe` expert layers on Vulkan, rest zero-copy `mmap` CPU.

use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::ExpertCache;
use crate::expert_disk::DiskIo;
use crate::seq_store::{RowSeq, SeqSet, SeqShape, SeqStore, PAGE_TOKENS};
use ocak_gguf::{quant::dequantize_row, GgmlType, GgufFile};
use ocak_vk::{Buffer, VkContext, WType};
use rayon::prelude::*;
use std::sync::Arc;

use crate::neutrino::draft::DraftHead;
use crate::neutrino::{
    self,
    gpu::{GpuPacked, Inputs, Layer, Scratch},
    NfMat, Packed, Trellis,
};

struct Mat2D {
    name: String,
    ty: GgmlType,
    k: usize,
    m: usize,
    gpu: Option<(Buffer, WType)>,
    /// Neutrino-2's packed codes; `name` and `ty` are not used then.
    nf: Option<NfMat>,
}

struct MoEExps {
    gu_name: String,
    dn_name: String,
    gu_ty: GgmlType,
    dn_ty: GgmlType,
    gu_stride: usize,
    dn_stride: usize,
    gu_scale: Vec<f32>,
    dn_scale: Vec<f32>,
    gpu_gu: Option<(Buffer, WType)>,
    gpu_dn: Option<(Buffer, WType)>,
    /// Expert tensors live in host memory (GTT) because VRAM ran out.
    gtt: bool,
    /// Not even there: read from the model file (`InklingExec::disk`), the buffers above are empty stand-ins. `gtt` is set too.
    on_disk: bool,
    /// LRU cache of some of this layer's experts in VRAM (decode reads these instead of host memory).
    cache: Option<ExpertCache>,
    /// Neutrino-2's trellis-coded gate-up and down experts, instead of the tensors above.
    packed: Option<[Trellis; 2]>,
}

/// A layer's routed expert tensors, in the order of its `ExpertCache` buffers.
const EXPERT_TENSORS: [&str; 2] = ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"];

/// `InklingExec::layers_after`. The first pass over the core `a..b` and the layers after it are numbered as they are, later
/// passes over the core from `n_phys` on.
fn layers_after(il: usize, (a, b): (usize, usize), n_phys: usize, n_passes: usize) -> impl Iterator<Item = usize> {
    let extra = n_passes.saturating_sub(1) * (b - a);
    let at = match il {
        _ if il < b => il,
        _ if il < n_phys => il + extra,
        _ => b + il - n_phys,
    };
    (at + 1..n_phys + extra).map(move |t| match t {
        _ if t < b => t,
        _ if t < b + extra => a + (t - b) % (b - a),
        _ => t - extra,
    })
}

/// Tokens per batched-prefill chunk.
/// Batched-prefill chunk sizes, largest first. Bigger chunks give each MoE expert more tokens
/// per weight pass (128 experts, top-8: 16 tokens per expert at 256, 128 at 2048), but the
/// activation buffers cost ~0.8 MB per token, so the size is picked from free VRAM at load.
const INK_PB_CHOICES: [usize; 4] = [2048, 1024, 512, 256];
/// VRAM kept free beyond the KV cache and prefill buffers (transient / desktop allocations).
const INK_PB_VRAM_MARGIN: u64 = 512 << 20;
/// Most layer passes recorded per queue submit during batched prefill; `SubmitPacer` lowers it as the context grows.
const INK_LAYERS_PER_SUBMIT: usize = 4;

/// Most drafted tokens per verified batch.
const INK_DRAFTS: usize = ocak_vk::CONV_LOG as usize - 1;

/// For checking drafted tokens: results of every row, and what it takes to forget the rows of rejected ones.
struct InklingVerify {
    /// The inputs of the convolutions, for `Recorder::hist_back`; in the order of `hists`.
    logs: [Buffer; 4],
    hidden: Buffer,
    logits: Buffer,
    ids: Buffer,
}

/// What a batch returns.
#[derive(Clone, Copy, PartialEq)]
enum Want {
    /// The state of the last row.
    Last(Out),
    /// The best token of every row.
    Tokens,
    /// The logits of every row.
    Logits,
}

/// Activation buffers for batched prefill, sized for `pb` tokens. Multi-part buffers are
/// laid out part-major ([part][pb][dim]) so every part is a contiguous token batch.
struct InklingBatch {
    cur: Buffer,
    inp_sa: Buffer,
    prelude_cur: Buffer,
    bank_out: Buffer,
    ffn_inp: Buffer,
    blocks_norm: Buffer, // [16][PB][ne]
    bank_norm: Buffer,   // [16][PB][ne]
    inputs: Buffer,      // [3][PB][ne]
    in_norm: Buffer,     // [3][PB][ne]
    msgs: Buffer,        // [4][PB][ne]
    ctrl_cat: Buffer,    // [3][PB][2ne]
    ctrl_gate: Buffer,   // [3][PB][rank]
    ctrl_gf: Buffer,     // [3][2][PB][ne] (gain block, then forget block)
    proj: Buffer,        // per-projection regions [PB][m]
    k_conv: Buffer,      // [PB][kv_dim]
    v_conv: Buffer,
    attn_cat: Buffer, // [PB][n_head * hd]
    o_proj: Buffer,   // [PB][ne]
    x_moe: Buffer,
    router: Buffer,  // [PB][n_expert]
    top_ids: Buffer, // [PB * n_used]
    top_w: Buffer,
    moe_list: Buffer, // moe_group layout
    moe_gu: Buffer,   // [PB * n_used][2 * n_ff]
    moe_mid: Buffer,  // [PB * n_used][n_ff]
    moe_tmp: Buffer,  // [PB * n_used][ne]
    moe_out: Buffer,  // [PB][ne]
    /// Of the packed matrices.
    packed: Option<Scratch>,
    /// VRAM staging for GTT-resident experts (gate_up, down), when it could be allocated.
    stage: Option<(Buffer, Buffer)>,
}

struct LoopLayer {
    msg_query: Vec<f32>, // [4 * n_embd]
    ctrl_down: [Mat2D; 4],
    ctrl_gain: [Mat2D; 4],
    ctrl_forget: [Mat2D; 4],
}

struct PhysLayer {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    n_extent: usize,
    wq: Mat2D,
    wk: Mat2D,
    wv: Mat2D,
    wo: Mat2D,
    wqkv_gate: Mat2D,
    attn_q_clip: Vec<f32>,
    attn_sink_proj: Mat2D,
    attn_rel: Mat2D,
    attn_rel_bias: Vec<f32>, // [n_extent * n_rel]
    attn_rel_clip: Vec<f32>,
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    // SWA vs Full norms & dynamic conv proj
    attn_norm: Option<Vec<f32>>,
    attn_q_inp_norm: Option<Vec<f32>>,
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    attn_k_conv_proj: Option<Mat2D>,
    attn_v_conv_proj: Option<Mat2D>,
    // Attention residuals
    attn_res_query: Option<Vec<f32>>, // [n_embd] (SWA) or [3 * n_embd] (Full)
    ffn_res_query: Vec<f32>,
    // MoE
    ffn_norm: Vec<f32>,
    ffn_gate_inp: Mat2D,
    exp_probs_b: Option<Vec<f32>>,
    exps: MoEExps,
}

struct SlotState {
    // KV cache: [max_ctx * n_head_kv * head_dim]
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    // ShortConv history: (n_conv - 1) slots per channel
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
    attn_post_hist: Vec<f32>,
    ffn_post_hist: Vec<f32>,
}

struct InklingGpuPhys {
    attn_q_clip: Buffer,
    attn_rel_bias: Buffer,
    attn_rel_clip: Buffer,
    attn_k_conv: Buffer,
    attn_v_conv: Buffer,
    attn_post_conv: Buffer,
    ffn_post_conv: Buffer,
    attn_norm: Option<Buffer>,
    attn_q_inp_norm: Option<Buffer>,
    attn_k_inp_norm: Option<Buffer>,
    attn_v_inp_norm: Option<Buffer>,
    attn_res_query: Option<Buffer>,
    ffn_res_query: Buffer,
    ffn_norm: Buffer,
    exp_probs_b: Option<Buffer>,
    gu_scale: Buffer,
    dn_scale: Buffer,
}

struct InklingGpuLoop {
    msg_query: Buffer,
    ctrl_down: [(Buffer, WType, u32, u32); 4],
    ctrl_gain: [(Buffer, WType, u32, u32); 4],
    ctrl_forget: [(Buffer, WType, u32, u32); 4],
}

struct InklingGpuState {
    phys: Vec<InklingGpuPhys>,
    loops: Vec<InklingGpuLoop>,
    /// Tokens of the ring of every logical layer, if it has a sliding window.
    rings: Vec<Option<u32>>,
    ones: Buffer,
    tok_norm: Buffer,
    output_norm: Buffer,
    output_res_query: Buffer,
    dummy_bias: Buffer,
    dummy_dyn: Buffer,
    // Activations & ping-pong
    cur: Buffer,
    inp_sa: Buffer,
    prelude_cur: Buffer,
    bank_out: Buffer,
    ffn_inp: Buffer,
    blocks_norm: Buffer,
    bank_norm: Buffer,
    inputs_buf: Buffer,  // 3 * ne
    in_norm_buf: Buffer, // 3 * ne
    msgs_buf: Buffer,    // 4 * ne
    ctrl_cat: Buffer,    // 2 * ne
    ctrl_gate: Buffer,   // 3 * rank
    ctrl_gf: Buffer,     // 6 * ne
    ctrl_rank: u32,
    proj_buf: Buffer,      // q + k + v + r + sinks + gate + k_dyn + v_dyn
    k_conv_buf: Buffer,    // kv_dim
    v_conv_buf: Buffer,    // kv_dim
    attn_cat: Buffer,      // n_head * hd
    o_proj: Buffer,        // ne
    x_moe: Buffer,         // ne
    router_logits: Buffer, // n_expert
    top_ids: Buffer,       // n_expert_used
    /// Expert-cache scratch: slot per routed id, and the (expert, slot) list of misses to copy in.
    cache_slot_ids: Buffer,
    cache_misses: Buffer,
    top_w: Buffer,      // n_expert_used
    moe_gu: Buffer,     // n_expert_used * 2 * n_ff_exp
    moe_mid: Buffer,    // n_expert_used * n_ff_exp
    moe_tmp: Buffer,    // n_expert_used * ne
    moe_out: Buffer,    // ne
    hidden_buf: Buffer, // ne
    logits_buf: Buffer, // n_vocab_padded
    /// Device-side greedy pick (`forward_argmax`).
    argmax_buf: Buffer,
    /// The sequences: of each one the histories of the convolutions (see `hists`), and the keys (`kv[2 * il]`) and values
    /// (`kv[2 * il + 1]`) of every logical layer.
    seq: SeqStore,
    kv_dim: usize,
    packed: Option<GpuPacked>,
}

fn upload_f32(c: &Arc<VkContext>, v: &[f32]) -> Result<Buffer, EngineError> {
    let bytes = bytemuck::cast_slice(v);
    let b = c
        .create_device_buffer(bytes.len() as u64)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    c.upload(&b, 0, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(b)
}

fn upload_mat_gtt_or_vram(g: &GgufFile, c: &Arc<VkContext>, name: &str) -> Result<(Buffer, WType, u32, u32), EngineError> {
    let t = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
    let wt = WType::from_ggml(t.ty).map_err(|e| EngineError::Backend(e.to_string()))?;
    let data = g.tensor_data(t);
    let buf = if let Ok(b) = c.create_device_buffer(data.len() as u64) {
        c.upload(&b, 0, data).map_err(|e| EngineError::Backend(e.to_string()))?;
        b
    } else {
        c.create_gtt_buffer_from_slice(data)
            .map_err(|e| EngineError::Backend(e.to_string()))?
    };
    Ok((buf, wt, t.n_cols() as u32, t.n_rows() as u32))
}

/// `OCAK_EXPERT_TRACE=<file>`: appends the routed expert ids of every decoded token (one byte each, one
/// group of `n_used` per logical layer slot) to the file, for measuring routing skew.
struct ExpertTrace {
    buf: Buffer,
    file: std::io::BufWriter<std::fs::File>,
    announced: bool,
}

impl ExpertTrace {
    fn from_env(vk: &Option<Arc<VkContext>>, n_slot: usize, n_used: usize) -> Option<Self> {
        let path = std::env::var("OCAK_EXPERT_TRACE").ok().filter(|p| !p.is_empty())?;
        let ctx = vk.as_ref()?;
        let file = std::fs::File::create(&path).ok()?;
        let buf = ctx.create_device_buffer((n_slot * n_used * 4) as u64).ok()?;
        eprintln!("ocak: tracing routed experts of decoded tokens to {path}");
        Some(Self {
            buf,
            file: std::io::BufWriter::new(file),
            announced: false,
        })
    }

    fn write(&mut self, ids: &[u32], n_slot: usize, n_used: usize, loop_info: (usize, usize, usize, usize)) {
        use std::io::Write;
        if !self.announced {
            self.announced = true;
            let (n_phys, a, b, passes) = loop_info;
            eprintln!(
                "ocak: expert trace: {n_slot} layer slots ({n_phys} physical, loop {a}..{b} x{passes}), {n_used} used, 1 byte per id"
            );
        }
        let bytes: Vec<u8> = ids.iter().map(|&i| i as u8).collect();
        let _ = self.file.write_all(&bytes).and_then(|_| self.file.flush());
    }
}

pub struct InklingExec {
    gguf: Arc<GgufFile>,
    pacer: crate::submit_pace::SubmitPacer,
    vk: Option<Arc<VkContext>>,
    expert_trace: Option<ExpertTrace>,
    n_phys: usize,
    core_start: usize,
    core_end: usize,
    n_passes: usize,
    n_embd: usize,
    n_ff_exp: usize,
    head_dim: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_rel: usize,
    n_swa: usize,
    n_conv: usize,
    block_size: usize,
    n_vocab_unpadded: usize,
    eps: f32,
    qk_clip: f32,
    rel_clip: f32,
    log_scale_floor: f32,
    log_scale_alpha: f32,
    exp_w_scale: f32,
    situ_beta: f32,
    situ_lin_beta: f32,
    softcap: f32,
    max_ctx: usize,
    tok_embd_name: String,
    tok_embd_ty: GgmlType,
    tok_norm: Vec<f32>,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    output_w: Mat2D,
    /// Set for the packed weights of Neutrino-2; `output_w` is unused then.
    packed: Option<Packed>,
    phys: Vec<PhysLayer>,
    loop_layers: Vec<LoopLayer>,
    slots: Vec<SlotState>,
    // GPU scratch buffers
    gpu_x: Option<Buffer>,
    gpu_y: Option<Buffer>,
    gpu_gu: Option<Buffer>,
    gpu_mid: Option<Buffer>,
    gpu_sum: Option<Buffer>,
    gpu_moe_count: usize,
    cpu_moe_count: usize,
    /// Experts read from the model file (`OCAK_EXPERT_DISK_CACHE`).
    disk: std::sync::Mutex<Option<DiskIo>>,
    gpu_pipe: Option<InklingGpuState>,
    /// Batched-prefill buffers, allocated on first use (None if allocation failed).
    batch: Option<InklingBatch>,
    batch_tried: bool,
    verify: Option<InklingVerify>,
    /// Row of the last verified batch that the next one continues after, if not the last.
    go_back: Option<usize>,
    /// Neutrino-2's own, if its file is beside the model.
    head: Option<DraftHead>,
    /// The batch is too far before the end of the prompt for the draft head.
    far_back: bool,
    /// A step of one of several sequences: not for the draft head, which follows the working one.
    one_of_slots: bool,
    /// The sequences of the rows of `run_batch_gpu`; empty: all are tokens of the working one.
    rows: Vec<RowSeq>,
    /// Batched-prefill chunk size (tokens), chosen at load from free VRAM.
    pb: usize,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

fn load_f32_vec(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let t = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
    let n = t.n_elems() as usize;
    let mut out = vec![0f32; n];
    dequantize_row(t.ty, g.tensor_data(t), &mut out, n);
    Ok(out)
}

fn load_mat(g: &GgufFile, vk: Option<&Arc<VkContext>>, name: &str, to_gpu: bool) -> Result<Mat2D, EngineError> {
    let t = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
    let (k, m) = (t.n_cols(), t.n_rows());
    let gpu = if to_gpu {
        if let (Some(c), Ok(wt)) = (vk, WType::from_ggml(t.ty)) {
            let data = g.tensor_data(t);
            let buf = c
                .create_device_buffer(data.len() as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            c.upload(&buf, 0, data).map_err(|e| EngineError::Backend(e.to_string()))?;
            Some((buf, wt))
        } else {
            None
        }
    } else {
        None
    };
    Ok(Mat2D {
        name: name.to_string(),
        ty: t.ty,
        k,
        m,
        gpu,
        nf: None,
    })
}

fn packed_mat(nf: NfMat) -> Mat2D {
    Mat2D {
        name: nf.name.clone(),
        ty: GgmlType::I32,
        k: nf.k,
        m: nf.m,
        gpu: None,
        nf: Some(nf),
    }
}

#[inline]
fn rms_norm_unweighted(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().map(|v| v * s).collect()
}

#[inline]
fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, wt)| v * s * wt).collect()
}

#[inline]
fn clip_heads(x: &mut [f32], scale: Option<&[f32]>, head_dim: usize, n_head: usize, threshold: f32) {
    for h in 0..n_head {
        let sl = &mut x[h * head_dim..(h + 1) * head_dim];
        if let Some(sc) = scale {
            let ssc = &sc[h * head_dim..(h + 1) * head_dim];
            for (v, &s) in sl.iter_mut().zip(ssc) {
                *v *= s;
            }
        }
        let norm = sl.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > threshold {
            let f = threshold / norm;
            for v in sl.iter_mut() {
                *v *= f;
            }
        }
    }
}

/// SITU gate of `gu` (gate half, then up half), each times `scale`.
fn situ(gu: &[f32], beta: f32, lin_beta: f32, scale: f32, out: &mut [f32]) {
    let (gate, up) = gu.split_at(out.len());
    for ((o, g), u) in out.iter_mut().zip(gate).zip(up) {
        let (g, u) = (g * scale, u * scale);
        let act = beta * (g / beta).tanh() * (1.0 / (1.0 + (-g).exp()));
        *o = act * if lin_beta > 0.0 { lin_beta * (u / lin_beta).tanh() } else { u };
    }
}

#[inline]
fn mix_depth(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], n_embd: usize, n_q: usize) -> Vec<Vec<f32>> {
    // states = [rms_norm(b) for b in blocks] + [rms_norm(cur)]
    let n_st = blocks.len() + 1;
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(n_st);
    for b in blocks {
        states.push(rms_norm_unweighted(b, 1e-6));
    }
    states.push(rms_norm_unweighted(cur, 1e-6));

    let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
    let mut outs = Vec::with_capacity(n_q);
    for q in 0..n_q {
        let qv = &query[q * n_embd..(q + 1) * n_embd];
        let mut sc = vec![0f32; n_st];
        let mut mx = f32::NEG_INFINITY;
        for (i, st) in states.iter().enumerate() {
            let mut dot = 0f32;
            for j in 0..n_embd {
                dot += st[j] * qv[j];
            }
            sc[i] = dot * inv_sqrt;
            if sc[i] > mx {
                mx = sc[i];
            }
        }
        let mut sum = 0f32;
        for v in &mut sc {
            *v = (*v - mx).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        let mut out = vec![0f32; n_embd];
        for (i, st) in states.iter().enumerate() {
            let w = sc[i] * inv;
            for j in 0..n_embd {
                out[j] += w * st[j];
            }
        }
        outs.push(out);
    }
    outs
}

fn convolve_step(
    cur: &[f32],
    weight: &[f32],          // [n_channels * n_conv]
    dynamic: Option<&[f32]>, // [n_heads * n_conv]
    hist: &mut [f32],        // [n_channels * (n_conv - 1)]
    n_conv: usize,
) -> Vec<f32> {
    let n_ch = cur.len();
    let nh = n_conv - 1;
    let mut out = vec![0f32; n_ch];
    let scale = 1.0 / ((if dynamic.is_some() { 2 } else { 1 } * n_conv + 1) as f32).sqrt();
    let n_heads = dynamic.map(|d| d.len() / n_conv).unwrap_or(0);
    let head_ch = n_ch.checked_div(n_heads).unwrap_or(0);

    for c in 0..n_ch {
        let h_off = c * nh;
        let w_off = c * n_conv;
        // x = [hist[0], hist[1], ..., hist[nh-1], cur[c]]
        let mut acc = 0f32;
        for k in 0..nh {
            acc += hist[h_off + k] * weight[w_off + k];
        }
        acc += cur[c] * weight[w_off + nh];

        if let Some(dyn_taps) = dynamic {
            let h = c / head_ch;
            let d_off = h * n_conv;
            // lag=0 -> cur[c], lag=1 -> hist[nh-1], ..., lag=nh -> hist[0]
            acc += cur[c] * dyn_taps[d_off];
            for lag in 1..n_conv {
                acc += hist[h_off + (nh - lag)] * dyn_taps[d_off + lag];
            }
        }

        // Shift history left and append cur[c]
        for k in 0..nh - 1 {
            hist[h_off + k] = hist[h_off + k + 1];
        }
        hist[h_off + nh - 1] = cur[c];

        out[c] = (cur[c] + acc) * scale;
    }
    out
}

impl InklingExec {
    pub fn new(g: Arc<GgufFile>, use_vulkan: bool, max_ctx: usize, n_cpu_moe: usize) -> Result<Self, EngineError> {
        let vk = if use_vulkan {
            Some(VkContext::new().map_err(|e| EngineError::Backend(e.to_string()))?)
        } else {
            None
        };
        let req = |s: &str| {
            g.arch_u64(s)
                .ok_or_else(|| EngineError::Unsupported(format!("missing inkling2_loop.{s}")))
        };
        let n_phys = req("block_count")? as usize;
        let core_start = req("loop.start")? as usize;
        let core_end = req("loop.end")? as usize;
        let n_passes = req("loop.count")? as usize;
        let n_slot = n_phys + (n_passes - 1) * (core_end - core_start);
        let n_embd = req("embedding_length")? as usize;
        let n_ff_exp = g
            .arch_u64("expert_feed_forward_length")
            .or_else(|| g.arch_u64("feed_forward_length"))
            .unwrap_or(1152) as usize;
        let head_dim = g.arch_u64("attention.key_length").unwrap_or(128) as usize;
        let n_expert = req("expert_count")? as usize;
        let n_expert_used = req("expert_used_count")? as usize;
        let n_rel = g.arch_u64("attention.relative_length").unwrap_or(16) as usize;
        if use_vulkan {
            if head_dim != 128 {
                return Err(EngineError::Unsupported(format!(
                    "inkling_attn.comp requires head_dim == 128 (got {head_dim})"
                )));
            }
            if n_rel > 32 {
                return Err(EngineError::Unsupported(format!(
                    "inkling_attn.comp supports n_rel <= 32 (got {n_rel})"
                )));
            }
            if n_embd > 4096 {
                return Err(EngineError::Unsupported(format!(
                    "inkling_mix.comp supports n_embd <= 4096 (got {n_embd})"
                )));
            }
        }
        let n_rel_ext = g.arch_u64("attention.relative_extent").unwrap_or(1024) as usize;
        let n_swa = g.arch_u64("attention.sliding_window").unwrap_or(1024) as usize;
        let n_conv = g.arch_u64("shortconv.l_cache").unwrap_or(4) as usize;
        let block_size = g.arch_u64("attn_res.block_size").unwrap_or(6) as usize;
        let n_vocab_padded = g.arch_u64("vocab_size").unwrap_or(201024) as usize;
        let n_vocab_unpadded = g.arch_u64("vocab_size_unpadded").unwrap_or(n_vocab_padded as u64) as usize;
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let qk_clip = g.arch_f64("attention.qk_clip").unwrap_or(22.627417) as f32;
        let rel_clip = g.arch_f64("attention.relative_clip").unwrap_or(8.0) as f32;
        let log_scale_floor = g.arch_u64("attention.log_scale_floor").unwrap_or(8192) as f32;
        let log_scale_alpha = g.arch_f64("attention.log_scale_alpha").unwrap_or(0.1) as f32;
        let exp_w_scale = g.arch_f64("expert_weights_scale").unwrap_or(8.0) as f32;
        let situ_beta = g.arch_f64("activation.situ_beta").unwrap_or(4.0) as f32;
        let situ_lin_beta = g.arch_f64("activation.situ_linear_beta").unwrap_or(25.0) as f32;
        let softcap = g.arch_f64("final_logit_softcapping").unwrap_or(30.0) as f32;

        let head_arr = g
            .ints("inkling2_loop.attention.head_count")
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![24; n_phys]);
        let kv_arr = g
            .ints("inkling2_loop.attention.head_count_kv")
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![8; n_phys]);
        let swa_arr = g
            .ints("inkling2_loop.attention.sliding_window_pattern")
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![1; n_phys]);

        let tok_t = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("missing token_embd.weight".into()))?;
        let tok_embd_ty = tok_t.ty;
        let tok_norm = load_f32_vec(&g, "token_embd_norm.weight")?;
        let output_norm = load_f32_vec(&g, "output_norm.weight")?;
        let output_res_query = load_f32_vec(&g, "output_res_query.weight")?;
        let packed = neutrino::is_packed(&g)
            .then(|| Packed::load(&g, n_embd, n_vocab_padded))
            .transpose()?;
        let output_w = match &packed {
            Some(_) => Mat2D {
                name: "output".into(),
                ty: GgmlType::I32,
                k: n_embd,
                m: n_vocab_padded,
                gpu: None,
                nf: None,
            },
            None => load_mat(&g, vk.as_ref(), "output.weight", vk.is_some())?,
        };

        let gpu_moe_limit = if vk.is_some() { n_phys.saturating_sub(n_cpu_moe) } else { 0 };
        let mut pb = INK_PB_CHOICES[INK_PB_CHOICES.len() - 1];
        let mut gpu_moe_count = 0usize;
        let mut cpu_moe_count = 0usize;
        let mut phys = Vec::with_capacity(n_phys);

        for i in 0..n_phys {
            let is_swa = swa_arr.get(i).copied().unwrap_or(1) != 0;
            let n_head = head_arr.get(i).copied().unwrap_or(24) as usize;
            let n_head_kv = kv_arr.get(i).copied().unwrap_or(8) as usize;
            let n_extent = if is_swa { n_swa } else { n_rel_ext };

            let [wq, wk, wv, wo, wqkv_gate, attn_rel] = if packed.is_some() {
                let (q, kv) = (n_head * head_dim, n_head_kv * head_dim);
                let rows = [q, kv, kv, n_embd, q, n_head * n_rel];
                neutrino::attention(&g, i, n_embd, rows)?.map(packed_mat)
            } else {
                let load = |s: &str| load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_{s}.weight"), vk.is_some());
                [load("q")?, load("k")?, load("v")?, load("output")?, load("gate")?, load("rel")?]
            };
            let attn_q_clip = load_f32_vec(&g, &format!("blk.{i}.attn_q_clip.weight"))?;
            let attn_sink_proj = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_sink_proj.weight"), vk.is_some())?;
            let attn_rel_bias = load_f32_vec(&g, &format!("blk.{i}.attn_rel_bias.weight"))?;
            let attn_rel_clip = load_f32_vec(&g, &format!("blk.{i}.attn_rel_clip.weight"))?;
            let attn_k_conv = load_f32_vec(&g, &format!("blk.{i}.attn_k_conv.weight"))?;
            let attn_v_conv = load_f32_vec(&g, &format!("blk.{i}.attn_v_conv.weight"))?;
            let attn_post_conv = load_f32_vec(&g, &format!("blk.{i}.attn_post_conv.weight"))?;
            let ffn_post_conv = load_f32_vec(&g, &format!("blk.{i}.ffn_post_conv.weight"))?;

            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm, attn_k_conv_proj, attn_v_conv_proj) = if is_swa {
                (
                    Some(load_f32_vec(&g, &format!("blk.{i}.attn_norm.weight"))?),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            } else {
                (
                    None,
                    Some(load_f32_vec(&g, &format!("blk.{i}.attn_q_inp_norm.weight"))?),
                    Some(load_f32_vec(&g, &format!("blk.{i}.attn_k_inp_norm.weight"))?),
                    Some(load_f32_vec(&g, &format!("blk.{i}.attn_v_inp_norm.weight"))?),
                    Some(load_mat(
                        &g,
                        vk.as_ref(),
                        &format!("blk.{i}.attn_k_conv_proj.weight"),
                        vk.is_some(),
                    )?),
                    Some(load_mat(
                        &g,
                        vk.as_ref(),
                        &format!("blk.{i}.attn_v_conv_proj.weight"),
                        vk.is_some(),
                    )?),
                )
            };

            let attn_res_query = if i > 0 {
                Some(load_f32_vec(&g, &format!("blk.{i}.attn_res_query.weight"))?)
            } else {
                None
            };
            let ffn_res_query = load_f32_vec(&g, &format!("blk.{i}.ffn_res_query.weight"))?;
            let ffn_norm = load_f32_vec(&g, &format!("blk.{i}.ffn_norm.weight"))?;
            let ffn_gate_inp = load_mat(&g, vk.as_ref(), &format!("blk.{i}.ffn_gate_inp.weight"), vk.is_some())?;
            let exp_probs_b = load_f32_vec(&g, &format!("blk.{i}.exp_probs_b.bias")).ok();

            let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{i}.ffn_down_exps.weight");
            let packed_exps = match &packed {
                Some(_) => Some(neutrino::experts(&g, i, n_embd, n_ff_exp, n_expert)?),
                None => None,
            };
            let stride = |name: &str, k: usize, m: usize| {
                if packed_exps.is_some() {
                    return Ok((GgmlType::I32, 0));
                }
                let t = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
                Ok::<_, EngineError>((t.ty, t.ty.row_bytes(k).unwrap() * m))
            };
            let (gu_ty, gu_stride) = stride(&gu_name, n_embd, 2 * n_ff_exp)?;
            let (dn_ty, dn_stride) = stride(&dn_name, n_ff_exp, n_embd)?;
            let gu_scale = load_f32_vec(&g, &format!("blk.{i}.ffn_gate_up_exps.scale")).unwrap_or_else(|_| vec![1.0; n_expert]);
            let dn_scale = load_f32_vec(&g, &format!("blk.{i}.ffn_down_exps.scale")).unwrap_or_else(|_| vec![1.0; n_expert]);

            // Defer MoE expert GPU placement until after all non-MoE weights are placed so we can
            // prioritize VRAM for the 3x-looped core (core_start..core_end) before prelude/postlude!
            phys.push(PhysLayer {
                is_swa,
                n_head,
                n_head_kv,
                n_extent,
                wq,
                wk,
                wv,
                wo,
                wqkv_gate,
                attn_q_clip,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip,
                attn_k_conv,
                attn_v_conv,
                attn_post_conv,
                ffn_post_conv,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_res_query,
                ffn_res_query,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                exps: MoEExps {
                    gu_name,
                    dn_name,
                    gu_ty,
                    dn_ty,
                    gu_stride,
                    dn_stride,
                    gu_scale,
                    dn_scale,
                    gpu_gu: None,
                    gpu_dn: None,
                    gtt: false,
                    on_disk: false,
                    cache: None,
                    packed: packed_exps,
                },
            });
        }

        // Upload MoE experts with VRAM priority: 3x-looped core FIRST, then prelude & postlude!
        let mut moe_order: Vec<usize> = Vec::with_capacity(n_phys);
        for i in core_start..core_end {
            moe_order.push(i);
        }
        for i in 0..core_start {
            moe_order.push(i);
        }
        for i in core_end..n_phys {
            moe_order.push(i);
        }
        let mut vram_moe_placed = 0usize;
        let mut packed_gpu = None;
        if let (Some(p), Some(c)) = (&packed, &vk) {
            // Expert tiles go to VRAM as far as they leave room for the KV cache and a prefill batch, core layers first.
            let kv_dim = phys[0].n_head_kv * head_dim;
            let chunk = |c| {
                prefill_chunk_bytes(
                    &phys,
                    n_slot,
                    n_phys,
                    core_start,
                    core_end,
                    n_embd,
                    kv_dim,
                    head_dim,
                    n_expert,
                    n_expert_used,
                    n_ff_exp,
                    max_ctx,
                    n_swa,
                    c,
                )
            };
            let bytes = |i: usize| phys[i].exps.packed.as_ref().map_or(0, |e| Layer::expert_bytes(&g, e));
            let others: u64 = 512 << 20; // attention, output table, scales
            let mut room = vram_free_after_margin(c).map_or(u64::MAX, |f| f.saturating_sub(others));
            let all: u64 = (0..n_phys).map(bytes).sum();
            let reserve = INK_PB_CHOICES.iter().map(|&c| chunk(c)).find(|r| r + all <= room);
            room = room.saturating_sub(reserve.unwrap_or_else(|| chunk(INK_PB_CHOICES[INK_PB_CHOICES.len() - 1])));
            let mut layers: Vec<Option<Layer>> = (0..n_phys).map(|_| None).collect();
            for (at, &i) in moe_order.iter().enumerate() {
                let ph = &phys[i];
                let vram = at < gpu_moe_limit && bytes(i) <= room;
                room -= if vram { bytes(i) } else { 0 };
                vram_moe_placed += usize::from(vram);
                let mats = [&ph.wq, &ph.wk, &ph.wv, &ph.wo, &ph.wqkv_gate, &ph.attn_rel].map(|m| m.nf.as_ref().unwrap());
                layers[i] = Some(Layer::new(c, &g, mats, ph.exps.packed.as_ref().unwrap(), vram)?);
            }
            gpu_moe_count = n_phys;
            if vram_moe_placed < n_phys {
                eprintln!("ocak: {vram_moe_placed} of {n_phys} expert layers fit in VRAM, the others are read from host memory");
            }
            packed_gpu = Some(GpuPacked::new(
                c,
                &g,
                p,
                layers.into_iter().flatten().collect(),
                n_expert_used,
                n_expert,
            )?);
        }
        // Expert cache: some layers' experts stay in host memory with a VRAM cache of `cache_slots` experts, paid
        // for by keeping fewer layers fully resident (same total VRAM): R resident layers + n_phys - R cached
        // ones, R * n_expert + (n_phys - R) * cache_slots = resident layers * n_expert.
        let max_total = vk.as_ref().and_then(|c| {
            let free = vram_free_after_margin(c)?;
            let kv_dim = phys[0].n_head_kv * head_dim;
            let want = prefill_chunk_bytes(
                &phys,
                n_slot,
                n_phys,
                core_start,
                core_end,
                n_embd,
                kv_dim,
                head_dim,
                n_expert,
                n_expert_used,
                n_ff_exp,
                max_ctx,
                n_swa,
                INK_PB_CHOICES[0],
            );
            let t0 = g.tensor(&phys[0].exps.gu_name)?.n_bytes + g.tensor(&phys[0].exps.dn_name)?.n_bytes;
            let slot_bytes = (phys[0].exps.gu_stride + phys[0].exps.dn_stride) as u64;
            // Chunk buffers + the staging layer + 1 GiB of slack (other buffers allocated after the experts) come
            // out of the free VRAM first.
            let room = free.checked_sub(want + t0 + (1024 << 20))?;
            Some((room / slot_bytes) as usize)
        });
        let (resident_layers, cache_slots) = crate::expert_cache::plan(
            vk.is_some(),
            crate::expert_cache::TARGET_INKLING,
            n_phys,
            gpu_moe_limit,
            n_expert,
            n_expert_used,
            max_total,
        );
        let disk = match &vk {
            Some(c) if packed.is_none() => {
                let name = |i: usize, s: &str| format!("blk.{i}.{s}");
                let outside = &moe_order[resident_layers.min(n_phys)..];
                let can = cache_slots >= n_expert_used && n_expert <= 256;
                DiskIo::open(c, &g, (n_phys, n_expert_used, n_expert), &name, &EXPERT_TENSORS, outside, can)?
            }
            _ => None,
        };
        // Host memory for experts on a discrete card; layers past it run on the CPU.
        let mut gtt_left = vk.as_ref().filter(|c| !crate::gpu_mem::is_uma(c)).map_or(u64::MAX, |c| {
            let free = match crate::gpu_mem::amd_telemetry(c) {
                Some(_) => crate::gpu_mem::free_gtt(c),
                None => crate::gpu_mem::clamp_to_host(u64::MAX),
            };
            free.saturating_sub(crate::gpu_mem::host_reserve(1536))
        });
        for &i in &moe_order {
            let ex = &mut phys[i].exps;
            if ex.packed.is_some() {
                cpu_moe_count += usize::from(packed_gpu.is_none());
                continue;
            }
            let t_gu = g.tensor(&ex.gu_name).unwrap();
            let t_dn = g.tensor(&ex.dn_name).unwrap();
            let put_vram = vram_moe_placed < resident_layers;
            let mut to_gtt = |c: &Arc<VkContext>| {
                let need = t_gu.n_bytes + t_dn.n_bytes;
                if need > gtt_left {
                    return None;
                }
                let b_gu = c.create_gtt_buffer_from_slice(g.tensor_data(t_gu)).ok()?;
                let b_dn = c.create_gtt_buffer_from_slice(g.tensor_data(t_dn)).ok()?;
                gtt_left -= need;
                Some((b_gu, b_dn))
            };
            let (gpu_gu, gpu_dn) =
                if let (Some(c), Ok(wt_gu), Ok(wt_dn)) = (vk.as_ref(), WType::from_ggml(t_gu.ty), WType::from_ggml(t_dn.ty)) {
                    if put_vram {
                        let b_gu = c.create_device_buffer(t_gu.n_bytes).ok();
                        let b_dn = c.create_device_buffer(t_dn.n_bytes).ok();
                        if let (Some(b_gu), Some(b_dn)) = (b_gu, b_dn) {
                            c.upload(&b_gu, 0, g.tensor_data(t_gu))
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            c.upload(&b_dn, 0, g.tensor_data(t_dn))
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            vram_moe_placed += 1;
                            gpu_moe_count += 1;
                            (Some((b_gu, wt_gu)), Some((b_dn, wt_dn)))
                        } else if let Some((b_gu, b_dn)) = to_gtt(c) {
                            gpu_moe_count += 1;
                            ex.gtt = true;
                            (Some((b_gu, wt_gu)), Some((b_dn, wt_dn)))
                        } else {
                            cpu_moe_count += 1;
                            (None, None)
                        }
                    } else if disk.is_some() {
                        let stand_in = || c.create_device_buffer(64).map_err(|e| EngineError::Backend(e.to_string()));
                        gpu_moe_count += 1;
                        (ex.gtt, ex.on_disk) = (true, true);
                        (Some((stand_in()?, wt_gu)), Some((stand_in()?, wt_dn)))
                    } else if let Some((b_gu, b_dn)) = to_gtt(c) {
                        gpu_moe_count += 1;
                        ex.gtt = true;
                        (Some((b_gu, wt_gu)), Some((b_dn, wt_dn)))
                    } else {
                        cpu_moe_count += 1;
                        (None, None)
                    }
                } else {
                    cpu_moe_count += 1;
                    (None, None)
                };
            ex.gpu_gu = gpu_gu;
            ex.gpu_dn = gpu_dn;
            if let Some(c) = vk.as_ref().filter(|_| ex.gtt && cache_slots > 0) {
                ex.cache = ExpertCache::new(c, &[ex.gu_stride as u64, ex.dn_stride as u64], n_expert, cache_slots);
            }
            if ex.on_disk && ex.cache.is_none() {
                return Err(EngineError::Backend("expert disk mode: no VRAM left for the expert caches".into()));
            }
        }
        if cache_slots > 0 && packed.is_none() {
            let cached = phys.iter().filter(|p| p.exps.cache.is_some()).count();
            let from = if disk.is_some() { "the model file" } else { "host memory" };
            eprintln!(
                "ocak: inkling expert cache: {cached} layers with {cache_slots} of {n_expert} experts in VRAM, the others from {from}; {resident_layers} layers fully resident"
            );
        }

        let mut loop_layers = Vec::with_capacity(core_end - core_start);
        for ip in core_start..core_end {
            let msg_query = load_f32_vec(&g, &format!("blk.{ip}.loop_msg_query.weight"))?;
            let names = ["q", "k", "v", "ffn"];
            let mut down = Vec::with_capacity(4);
            let mut gain = Vec::with_capacity(4);
            let mut forget = Vec::with_capacity(4);
            for nm in names {
                down.push(load_mat(&g, vk.as_ref(), &format!("blk.{ip}.loop_{nm}_ctrl_down.weight"), false)?);
                gain.push(load_mat(&g, vk.as_ref(), &format!("blk.{ip}.loop_{nm}_ctrl_gain.weight"), false)?);
                forget.push(load_mat(&g, vk.as_ref(), &format!("blk.{ip}.loop_{nm}_ctrl_forget.weight"), false)?);
            }
            loop_layers.push(LoopLayer {
                msg_query,
                ctrl_down: down.try_into().ok().unwrap(),
                ctrl_gain: gain.try_into().ok().unwrap(),
                ctrl_forget: forget.try_into().ok().unwrap(),
            });
        }

        let mut slots = Vec::with_capacity(n_slot);
        for il in 0..n_slot {
            let ip = if il < n_phys {
                il
            } else {
                core_start + (il - n_phys) % (core_end - core_start)
            };
            let kv_dim = phys[ip].n_head_kv * head_dim;
            let ctx_cap = if phys[ip].is_swa { max_ctx.min(n_swa + 16) } else { max_ctx };
            slots.push(SlotState {
                k_cache: vec![0f32; ctx_cap * kv_dim],
                v_cache: vec![0f32; ctx_cap * kv_dim],
                k_hist: vec![0f32; kv_dim * (n_conv - 1)],
                v_hist: vec![0f32; kv_dim * (n_conv - 1)],
                attn_post_hist: vec![0f32; n_embd * (n_conv - 1)],
                ffn_post_hist: vec![0f32; n_embd * (n_conv - 1)],
            });
        }

        let max_dim = n_vocab_padded.max(n_embd * 8);
        let (gpu_x, gpu_y, gpu_gu, gpu_mid, gpu_sum) = if let Some(c) = &vk {
            (
                Some(
                    c.create_device_buffer((n_embd * 3 * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?,
                ),
                Some(
                    c.create_device_buffer((max_dim * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?,
                ),
                Some(
                    c.create_device_buffer((2 * n_ff_exp * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?,
                ),
                Some(
                    c.create_device_buffer((n_ff_exp * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?,
                ),
                Some(
                    c.create_device_buffer((n_embd * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?,
                ),
            )
        } else {
            (None, None, None, None, None)
        };

        let gpu_pipe = if let Some(c) = &vk {
            if cpu_moe_count == 0 && (output_w.gpu.is_some() || packed_gpu.is_some()) {
                let mut g_phys = Vec::with_capacity(n_phys);
                for p in &phys {
                    g_phys.push(InklingGpuPhys {
                        attn_q_clip: upload_f32(c, &p.attn_q_clip)?,
                        attn_rel_bias: upload_f32(c, &p.attn_rel_bias)?,
                        attn_rel_clip: upload_f32(c, &p.attn_rel_clip)?,
                        attn_k_conv: upload_f32(c, &p.attn_k_conv)?,
                        attn_v_conv: upload_f32(c, &p.attn_v_conv)?,
                        attn_post_conv: upload_f32(c, &p.attn_post_conv)?,
                        ffn_post_conv: upload_f32(c, &p.ffn_post_conv)?,
                        attn_norm: p.attn_norm.as_ref().map(|v| upload_f32(c, v)).transpose()?,
                        attn_q_inp_norm: p.attn_q_inp_norm.as_ref().map(|v| upload_f32(c, v)).transpose()?,
                        attn_k_inp_norm: p.attn_k_inp_norm.as_ref().map(|v| upload_f32(c, v)).transpose()?,
                        attn_v_inp_norm: p.attn_v_inp_norm.as_ref().map(|v| upload_f32(c, v)).transpose()?,
                        attn_res_query: p.attn_res_query.as_ref().map(|v| upload_f32(c, v)).transpose()?,
                        ffn_res_query: upload_f32(c, &p.ffn_res_query)?,
                        ffn_norm: upload_f32(c, &p.ffn_norm)?,
                        exp_probs_b: p.exp_probs_b.as_ref().map(|v| upload_f32(c, v)).transpose()?,
                        gu_scale: upload_f32(c, &p.exps.gu_scale)?,
                        dn_scale: upload_f32(c, &p.exps.dn_scale)?,
                    });
                }
                let mut g_loops = Vec::with_capacity(core_end - core_start);
                for (idx_l, ip) in (core_start..core_end).enumerate() {
                    let mq = upload_f32(c, &loop_layers[idx_l].msg_query)?;
                    let names = ["q", "k", "v", "ffn"];
                    let mut dn = Vec::with_capacity(4);
                    let mut gn = Vec::with_capacity(4);
                    let mut fg = Vec::with_capacity(4);
                    for nm in names {
                        dn.push(upload_mat_gtt_or_vram(&g, c, &format!("blk.{ip}.loop_{nm}_ctrl_down.weight"))?);
                        gn.push(upload_mat_gtt_or_vram(&g, c, &format!("blk.{ip}.loop_{nm}_ctrl_gain.weight"))?);
                        fg.push(upload_mat_gtt_or_vram(&g, c, &format!("blk.{ip}.loop_{nm}_ctrl_forget.weight"))?);
                    }
                    g_loops.push(InklingGpuLoop {
                        msg_query: mq,
                        ctrl_down: dn.try_into().ok().unwrap(),
                        ctrl_gain: gn.try_into().ok().unwrap(),
                        ctrl_forget: fg.try_into().ok().unwrap(),
                    });
                }
                let kv_dim = phys[0].n_head_kv * head_dim;
                pb = pick_prefill_chunk(
                    c,
                    &phys,
                    n_slot,
                    n_phys,
                    core_start,
                    core_end,
                    n_embd,
                    kv_dim,
                    head_dim,
                    n_expert,
                    n_expert_used,
                    n_ff_exp,
                    max_ctx,
                    n_swa,
                    &g,
                );
                eprintln!("ocak: inkling batched prefill chunk: {pb} tokens");
                let ring = |il: usize| {
                    let ip = if il < n_phys {
                        il
                    } else {
                        core_start + (il - n_phys) % (core_end - core_start)
                    };
                    // A batched prefill chunk writes pb keys before attending, so the SWA ring
                    // must hold the window plus a full chunk.
                    phys[ip].is_swa.then(|| max_ctx.min(n_swa + 16 + pb))
                };
                let rings: Vec<Option<usize>> = (0..n_slot).map(ring).collect();
                let mk = |n: usize| {
                    c.create_device_buffer((n * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))
                };
                let hist_bytes = |channels: usize| (n_slot * channels * (n_conv - 1) * 4) as u64;
                let shape = SeqShape {
                    n_rec: 2,
                    conv_bytes: hist_bytes(kv_dim),
                    state_bytes: hist_bytes(n_embd),
                    kv_page_bytes: vec![(PAGE_TOKENS * kv_dim * 2) as u64; 2 * n_slot],
                    // About 130 KiB of VRAM per token until the rings are full.
                    first_cap: 1024,
                    kv_rings: rings.iter().flat_map(|&r| [r, r]).collect(),
                    max_ctx,
                };
                let mut seq = SeqStore::new(Arc::clone(c), shape)?;
                seq.reset()?;
                let rank = g_loops.first().map(|l| l.ctrl_down[0].3 as usize).unwrap_or(64);
                let n_head_max = phys[0].n_head;
                Some(InklingGpuState {
                    phys: g_phys,
                    loops: g_loops,
                    rings: rings.iter().map(|r| r.map(|n| n as u32)).collect(),
                    ones: upload_f32(c, &vec![1.0f32; n_embd])?,
                    tok_norm: upload_f32(c, &tok_norm)?,
                    output_norm: upload_f32(c, &output_norm)?,
                    output_res_query: upload_f32(c, &output_res_query)?,
                    dummy_bias: upload_f32(c, &vec![0.0f32; n_expert])?,
                    dummy_dyn: upload_f32(c, &[0.0f32; 4])?,
                    cur: mk(n_embd)?,
                    inp_sa: mk(n_embd)?,
                    prelude_cur: mk(n_embd)?,
                    bank_out: mk(n_embd)?,
                    ffn_inp: mk(n_embd)?,
                    blocks_norm: mk(16 * n_embd)?,
                    bank_norm: mk(16 * n_embd)?,
                    inputs_buf: mk(3 * n_embd)?,
                    in_norm_buf: mk(3 * n_embd)?,
                    msgs_buf: mk(4 * n_embd)?,
                    ctrl_cat: mk(6 * n_embd)?,
                    ctrl_gate: mk(3 * rank)?,
                    ctrl_gf: mk(6 * n_embd)?,
                    ctrl_rank: rank as u32,
                    proj_buf: mk(n_embd * 8)?,
                    k_conv_buf: mk(kv_dim)?,
                    v_conv_buf: mk(kv_dim)?,
                    attn_cat: mk(n_head_max * head_dim)?,
                    o_proj: mk(n_embd)?,
                    x_moe: mk(n_embd)?,
                    router_logits: mk(n_expert)?,
                    top_ids: mk(n_expert_used)?,
                    cache_slot_ids: mk(crate::expert_cache::MAX_IDS)?,
                    cache_misses: mk(1 + 2 * crate::expert_cache::MAX_IDS)?,
                    top_w: mk(n_expert_used)?,
                    moe_gu: mk(n_expert_used * 2 * n_ff_exp)?,
                    moe_mid: mk(n_expert_used * n_ff_exp)?,
                    moe_tmp: mk(n_expert_used * n_embd)?,
                    moe_out: mk(n_embd)?,
                    hidden_buf: mk(n_embd)?,
                    logits_buf: mk(n_vocab_padded)?,
                    argmax_buf: mk(4)?,
                    seq,
                    kv_dim,
                    packed: packed_gpu,
                })
            } else {
                None
            }
        } else {
            None
        };
        if gpu_pipe.is_some() {
            // The GPU pipeline keeps its own fp16 KV cache; the host copy (~6 GB at 65k context)
            // would never be used.
            for s in &mut slots {
                s.k_cache = Vec::new();
                s.v_cache = Vec::new();
            }
        }

        let head = match (&vk, &gpu_pipe, n_passes) {
            (Some(c), Some(gp), 3) if gp.packed.is_some() => {
                let per_tok = batch_floats_per_token(&phys, n_embd, gp.kv_dim, head_dim, n_expert, n_expert_used, n_ff_exp);
                let span = core_end - core_start;
                let taps = [core_start + span, core_start + 2 * span, core_start + 3 * span, n_slot];
                load_draft_head(c, &g, n_embd, n_vocab_unpadded, taps, pb, max_ctx, 4 * (per_tok * pb) as u64)
            }
            _ => None,
        };
        let expert_trace = ExpertTrace::from_env(&vk, n_slot, n_expert_used);
        Ok(Self {
            gguf: g,
            pacer: crate::submit_pace::SubmitPacer::for_device(INK_LAYERS_PER_SUBMIT, vk.as_ref().is_some_and(|c| c.is_amd_apu())),
            vk,
            expert_trace,
            n_phys,
            core_start,
            core_end,
            n_passes,
            n_embd,
            n_ff_exp,
            head_dim,
            n_expert,
            n_expert_used,
            n_rel,
            n_swa,
            n_conv,
            block_size,
            n_vocab_unpadded,
            eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            exp_w_scale,
            situ_beta,
            situ_lin_beta,
            softcap,
            max_ctx,
            tok_embd_name: "token_embd.weight".into(),
            tok_embd_ty,
            tok_norm,
            output_norm,
            output_res_query,
            output_w,
            packed,
            phys,
            loop_layers,
            slots,
            gpu_x,
            gpu_y,
            gpu_gu,
            gpu_mid,
            gpu_sum,
            gpu_moe_count,
            cpu_moe_count,
            disk: std::sync::Mutex::new(disk),
            gpu_pipe,
            batch: None,
            batch_tried: false,
            verify: None,
            go_back: None,
            head,
            far_back: false,
            one_of_slots: false,
            rows: Vec::new(),
            pb,
            hidden: vec![0f32; n_embd],
            logits: vec![0f32; n_vocab_unpadded],
        })
    }

    fn matvec(&self, m: &Mat2D, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        if let (Some(p), Some(nf)) = (&self.packed, &m.nf) {
            return p.mul(&self.gguf, nf, &x[..m.k]);
        }
        let mut y = vec![0f32; m.m];
        if let (Some(c), Some((buf, wt)), Some(bx), Some(by)) = (&self.vk, &m.gpu, &self.gpu_x, &self.gpu_y) {
            c.upload(bx, 0, bytemuck::cast_slice(&x[..m.k]))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.qmv(*wt, buf, 0, bx, 0, by, 0, m.k as u32, m.m as u32);
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            c.download(by, 0, bytemuck::cast_slice_mut(&mut y))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        } else {
            let t = self.gguf.tensor(&m.name).unwrap();
            ocak_cpu::gemv(m.ty, self.gguf.tensor_data(t), &x[..m.k], &mut y, m.k, m.m);
        }
        Ok(y)
    }

    fn control(&self, cur: &[f32], msg: &[f32], lp: &LoopLayer, ctrl: usize) -> Result<Vec<f32>, EngineError> {
        let mut cat = rms_norm_unweighted(cur, 1e-6);
        cat.extend_from_slice(&rms_norm_unweighted(msg, 1e-6));
        let (gain, forget) = if let (Some(c), Some(bx), Some(by), Some((bd, wtd)), Some((bg, wtg)), Some((bf, wtf))) = (
            &self.vk,
            &self.gpu_x,
            &self.gpu_y,
            &lp.ctrl_down[ctrl].gpu,
            &lp.ctrl_gain[ctrl].gpu,
            &lp.ctrl_forget[ctrl].gpu,
        ) {
            let rank = lp.ctrl_down[ctrl].m as u32;
            let ne = self.n_embd as u32;
            c.upload(bx, 0, bytemuck::cast_slice(&cat))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            // down -> by[0..rank], gain -> by[rank..rank+ne], forget -> by[rank+ne..rank+2*ne]
            rec.qmv(*wtd, bd, 0, bx, 0, by, 0, 2 * ne, rank);
            rec.qmv(*wtg, bg, 0, by, 0, by, rank as u64, rank, ne);
            rec.qmv(*wtf, bf, 0, by, 0, by, (rank + ne) as u64, rank, ne);
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut gf = vec![0f32; 2 * self.n_embd];
            c.download(by, (rank as u64) * 4, bytemuck::cast_slice_mut(&mut gf))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            (gf[..self.n_embd].to_vec(), gf[self.n_embd..].to_vec())
        } else {
            let gate = self.matvec(&lp.ctrl_down[ctrl], &cat)?;
            (self.matvec(&lp.ctrl_gain[ctrl], &gate)?, self.matvec(&lp.ctrl_forget[ctrl], &gate)?)
        };
        let mut out = vec![0f32; self.n_embd];
        for i in 0..self.n_embd {
            let g = gain[i].tanh();
            let f = forget[i].tanh();
            out[i] = cur[i] - f * cur[i] + g * msg[i];
        }
        Ok(out)
    }

    fn run_layer(
        &mut self,
        il: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        cur_in: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        loop_idx: Option<usize>,
    ) -> Result<Vec<f32>, EngineError> {
        let is_swa = self.phys[ip].is_swa;
        let n_head = self.phys[ip].n_head;
        let n_head_kv = self.phys[ip].n_head_kv;
        let n_extent = self.phys[ip].n_extent;
        let hd = self.head_dim;
        let kv_dim = n_head_kv * hd;
        let inp_sa = cur_in.clone();

        // 1. Attention residual mix
        let mut inputs = [cur_in.clone(), cur_in.clone(), cur_in];
        if let Some(ref rq) = self.phys[ip].attn_res_query {
            let n_q = if is_swa { 1 } else { 3 };
            let mixed = mix_depth(blocks, &inp_sa, rq, self.n_embd, n_q);
            if is_swa {
                inputs = [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()];
            } else {
                inputs = [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()];
            }
        }

        // 2. Cross-pass loop controllers for Q, K, V
        if let (Some(msgs), Some(li)) = (messages, loop_idx) {
            for j in 0..3 {
                inputs[j] = self.control(&inputs[j], &msgs[j], &self.loop_layers[li], j)?;
            }
        }

        // 3. Input RMSNorm
        if is_swa {
            let nw = self.phys[ip].attn_norm.as_ref().unwrap();
            if messages.is_some() {
                for j in 0..3 {
                    inputs[j] = rms_norm_weighted(&inputs[j], nw, self.eps);
                }
            } else {
                inputs[0] = rms_norm_weighted(&inputs[0], nw, self.eps);
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            }
        } else {
            inputs[0] = rms_norm_weighted(&inputs[0], self.phys[ip].attn_q_inp_norm.as_ref().unwrap(), self.eps);
            inputs[1] = rms_norm_weighted(&inputs[1], self.phys[ip].attn_k_inp_norm.as_ref().unwrap(), self.eps);
            inputs[2] = rms_norm_weighted(&inputs[2], self.phys[ip].attn_v_inp_norm.as_ref().unwrap(), self.eps);
        }

        // 4. Fused Q, K, V, R, Sink, Gate (+ dynamic conv) projections in ONE Vulkan submission
        let (mut q, k_raw, v_raw, mut r, sinks, gate, k_dyn, v_dyn) =
            if let (Some(c), Some(bx), Some(by)) = (&self.vk, &self.gpu_x, &self.gpu_y) {
                let p = &self.phys[ip];
                if let (Some((bq, wtq)), Some((bk, wtk)), Some((bv, wtv)), Some((br, wtr)), Some((bs, wts)), Some((bg, wtg))) = (
                    &p.wq.gpu,
                    &p.wk.gpu,
                    &p.wv.gpu,
                    &p.attn_rel.gpu,
                    &p.attn_sink_proj.gpu,
                    &p.wqkv_gate.gpu,
                ) {
                    let mut x_pack = Vec::with_capacity(3 * self.n_embd);
                    x_pack.extend_from_slice(&inputs[0]);
                    x_pack.extend_from_slice(&inputs[1]);
                    x_pack.extend_from_slice(&inputs[2]);
                    c.upload(bx, 0, bytemuck::cast_slice(&x_pack))
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    let o_q = 0u64;
                    let o_k = o_q + p.wq.m as u64;
                    let o_v = o_k + p.wk.m as u64;
                    let o_r = o_v + p.wv.m as u64;
                    let o_s = o_r + p.attn_rel.m as u64;
                    let o_g = o_s + p.attn_sink_proj.m as u64;
                    let o_kd = o_g + p.wqkv_gate.m as u64;
                    let mut total = o_kd;
                    let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                    let ne = self.n_embd as u32;
                    rec.qmv(*wtq, bq, 0, bx, 0, by, o_q, ne, p.wq.m as u32);
                    rec.qmv(*wtk, bk, 0, bx, ne as u64, by, o_k, ne, p.wk.m as u32);
                    rec.qmv(*wtv, bv, 0, bx, (2 * ne) as u64, by, o_v, ne, p.wv.m as u32);
                    rec.qmv(*wtr, br, 0, bx, 0, by, o_r, ne, p.attn_rel.m as u32);
                    rec.qmv(*wts, bs, 0, bx, 0, by, o_s, ne, p.attn_sink_proj.m as u32);
                    rec.qmv(*wtg, bg, 0, bx, 0, by, o_g, ne, p.wqkv_gate.m as u32);
                    let mut o_vd = o_kd;
                    if let (Some(kp), Some(vp)) = (&p.attn_k_conv_proj, &p.attn_v_conv_proj) {
                        if let (Some((bkd, wtkd)), Some((bvd, wtvd))) = (&kp.gpu, &vp.gpu) {
                            o_vd = o_kd + kp.m as u64;
                            total = o_vd + vp.m as u64;
                            rec.qmv(*wtkd, bkd, 0, bx, ne as u64, by, o_kd, ne, kp.m as u32);
                            rec.qmv(*wtvd, bvd, 0, bx, (2 * ne) as u64, by, o_vd, ne, vp.m as u32);
                        }
                    }
                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                    let mut y_pack = vec![0f32; total as usize];
                    c.download(by, 0, bytemuck::cast_slice_mut(&mut y_pack))
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    let q = y_pack[o_q as usize..o_k as usize].to_vec();
                    let k_raw = y_pack[o_k as usize..o_v as usize].to_vec();
                    let v_raw = y_pack[o_v as usize..o_r as usize].to_vec();
                    let r = y_pack[o_r as usize..o_s as usize].to_vec();
                    let sinks = y_pack[o_s as usize..o_g as usize].to_vec();
                    let gate = y_pack[o_g as usize..o_kd as usize].to_vec();
                    let (k_dyn, v_dyn) = if total > o_kd {
                        (
                            Some(y_pack[o_kd as usize..o_vd as usize].to_vec()),
                            Some(y_pack[o_vd as usize..total as usize].to_vec()),
                        )
                    } else {
                        (None, None)
                    };
                    (q, k_raw, v_raw, r, sinks, gate, k_dyn, v_dyn)
                } else {
                    let q = self.matvec(&self.phys[ip].wq, &inputs[0])?;
                    let k_raw = self.matvec(&self.phys[ip].wk, &inputs[1])?;
                    let v_raw = self.matvec(&self.phys[ip].wv, &inputs[2])?;
                    let k_dyn = if let Some(ref p) = self.phys[ip].attn_k_conv_proj {
                        Some(self.matvec(p, &inputs[1])?)
                    } else {
                        None
                    };
                    let v_dyn = if let Some(ref p) = self.phys[ip].attn_v_conv_proj {
                        Some(self.matvec(p, &inputs[2])?)
                    } else {
                        None
                    };
                    let r = self.matvec(&self.phys[ip].attn_rel, &inputs[0])?;
                    let sinks = self.matvec(&self.phys[ip].attn_sink_proj, &inputs[0])?;
                    let gate = self.matvec(&self.phys[ip].wqkv_gate, &inputs[0])?;
                    (q, k_raw, v_raw, r, sinks, gate, k_dyn, v_dyn)
                }
            } else {
                let q = self.matvec(&self.phys[ip].wq, &inputs[0])?;
                let k_raw = self.matvec(&self.phys[ip].wk, &inputs[1])?;
                let v_raw = self.matvec(&self.phys[ip].wv, &inputs[2])?;
                let k_dyn = if let Some(ref p) = self.phys[ip].attn_k_conv_proj {
                    Some(self.matvec(p, &inputs[1])?)
                } else {
                    None
                };
                let v_dyn = if let Some(ref p) = self.phys[ip].attn_v_conv_proj {
                    Some(self.matvec(p, &inputs[2])?)
                } else {
                    None
                };
                let r = self.matvec(&self.phys[ip].attn_rel, &inputs[0])?;
                let sinks = self.matvec(&self.phys[ip].attn_sink_proj, &inputs[0])?;
                let gate = self.matvec(&self.phys[ip].wqkv_gate, &inputs[0])?;
                (q, k_raw, v_raw, r, sinks, gate, k_dyn, v_dyn)
            };
        let mut k = convolve_step(
            &k_raw,
            &self.phys[ip].attn_k_conv,
            k_dyn.as_deref(),
            &mut self.slots[il].k_hist,
            self.n_conv,
        );
        let mut v = convolve_step(
            &v_raw,
            &self.phys[ip].attn_v_conv,
            v_dyn.as_deref(),
            &mut self.slots[il].v_hist,
            self.n_conv,
        );

        // 5. Clip Q, K, R; RMSNorm V; apply tau on full-attention layers
        clip_heads(&mut q, Some(&self.phys[ip].attn_q_clip), hd, n_head, self.qk_clip);
        clip_heads(&mut k, None, hd, n_head_kv, self.qk_clip);
        for h in 0..n_head_kv {
            let sl = &mut v[h * hd..(h + 1) * hd];
            let ms = sl.iter().map(|x| x * x).sum::<f32>() / hd as f32;
            let inv = 1.0 / (ms + self.eps).sqrt();
            for x in sl.iter_mut() {
                *x *= inv;
            }
        }
        clip_heads(&mut r, Some(&self.phys[ip].attn_rel_clip), self.n_rel, n_head, self.rel_clip);
        if !is_swa {
            for x in &mut q {
                *x *= tau;
            }
            for x in &mut r {
                *x *= tau;
            }
        }

        // 6. Store K, V in slot cache (ring buffer for SWA, linear for Full)
        if self.slots[il].k_cache.is_empty() {
            return Err(EngineError::Backend(
                "inkling: host KV cache not allocated (GPU pipeline active)".into(),
            ));
        }
        let cap = self.slots[il].k_cache.len() / kv_dim;
        let slot_pos = if is_swa { pos % cap } else { pos };
        self.slots[il].k_cache[slot_pos * kv_dim..(slot_pos + 1) * kv_dim].copy_from_slice(&k);
        self.slots[il].v_cache[slot_pos * kv_dim..(slot_pos + 1) * kv_dim].copy_from_slice(&v);

        // 7. Attention with relative-position bias + zero sink (parallel across heads)
        let t_start = if is_swa { pos.saturating_sub(self.n_swa - 1) } else { 0 };
        let t_len = pos - t_start + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let gqa = n_head / n_head_kv;
        let k_cache = &self.slots[il].k_cache;
        let v_cache = &self.slots[il].v_cache;
        let rel_bias = &self.phys[ip].attn_rel_bias;
        let n_rel = self.n_rel;

        let attn_out_heads: Vec<Vec<f32>> = (0..n_head)
            .into_par_iter()
            .map(|h| {
                let qh = &q[h * hd..(h + 1) * hd];
                let rh = &r[h * n_rel..(h + 1) * n_rel];
                let kvh = h / gqa;
                let sink_t = sinks[h];
                let mut scores = vec![0f32; t_len];
                let mut mx = 0.0f32; // zero sink logit = 0.0
                for (idx, t) in (t_start..=pos).enumerate() {
                    let sp = if is_swa { t % cap } else { t };
                    let kh = &k_cache[sp * kv_dim + kvh * hd..sp * kv_dim + (kvh + 1) * hd];
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[d];
                    }
                    let dist = pos - t;
                    let rb = if dist < n_extent {
                        let row = &rel_bias[dist * n_rel..(dist + 1) * n_rel];
                        let mut b = 0f32;
                        for j in 0..n_rel {
                            b += row[j] * rh[j];
                        }
                        b
                    } else {
                        0.0
                    };
                    let sc = dot * scale + rb - sink_t;
                    scores[idx] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut denom = (-mx).exp(); // zero sink contribution
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                let inv = 1.0 / denom;
                let mut oh = vec![0f32; hd];
                for (idx, t) in (t_start..=pos).enumerate() {
                    let w = scores[idx] * inv;
                    let sp = if is_swa { t % cap } else { t };
                    let vh = &v_cache[sp * kv_dim + kvh * hd..sp * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        oh[d] += w * vh[d];
                    }
                }
                oh
            })
            .collect();

        let mut attn_cat = vec![0f32; n_head * hd];
        for h in 0..n_head {
            for d in 0..hd {
                let g = 1.0 / (1.0 + (-gate[h * hd + d]).exp());
                attn_cat[h * hd + d] = attn_out_heads[h][d] * g;
            }
        }
        let o_proj = self.matvec(&self.phys[ip].wo, &attn_cat)?;
        let mut cur = convolve_step(
            &o_proj,
            &self.phys[ip].attn_post_conv,
            None,
            &mut self.slots[il].attn_post_hist,
            self.n_conv,
        );

        // 8. Block boundary vs residual add
        if ip.is_multiple_of(self.block_size) {
            blocks.push(inp_sa);
        } else {
            for i in 0..self.n_embd {
                cur[i] += inp_sa[i];
            }
        }
        let ffn_inp = cur.clone();

        // 9. FFN residual mix + loop controller + norm
        cur = mix_depth(blocks, &cur, &self.phys[ip].ffn_res_query, self.n_embd, 1).pop().unwrap();
        if let (Some(msgs), Some(li)) = (messages, loop_idx) {
            cur = self.control(&cur, &msgs[3], &self.loop_layers[li], 3)?;
        }
        let x_moe = rms_norm_weighted(&cur, &self.phys[ip].ffn_norm, self.eps);

        // 10. 128-expert / 8-active MoE (sigmoid router + exp_probs_b + SITU + NVFP4 .scale)
        let r_logits = self.matvec(&self.phys[ip].ffn_gate_inp, &x_moe)?;
        let mut probs = vec![0f32; self.n_expert];
        let mut biased = vec![0f32; self.n_expert];
        for e in 0..self.n_expert {
            let p = 1.0 / (1.0 + (-r_logits[e]).exp());
            probs[e] = p;
            biased[e] = p + self.phys[ip].exp_probs_b.as_ref().map_or(0.0, |b| b[e]);
        }
        let mut idx: Vec<usize> = (0..self.n_expert).collect();
        idx.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]));
        idx.truncate(self.n_expert_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
        let top_w: Vec<(usize, f32)> = idx.into_iter().map(|e| (e, probs[e] / wsum * self.exp_w_scale)).collect();

        let exps = &self.phys[ip].exps;
        let n_ff = self.n_ff_exp;
        let beta = self.situ_beta;
        let lb = self.situ_lin_beta;
        let mut moe_out = vec![0f32; self.n_embd];

        if let (Some(p), Some([gu, dn])) = (&self.packed, &exps.packed) {
            let ids: Vec<usize> = top_w.iter().map(|&(e, _)| e).collect();
            let gate_up = p.mul_experts(&self.gguf, gu, &ids, &x_moe)?;
            let mut mid = vec![0f32; ids.len() * n_ff];
            for (mid, gu) in mid.chunks_exact_mut(n_ff).zip(gate_up.chunks_exact(2 * n_ff)) {
                situ(gu, beta, lb, 1.0, mid);
            }
            let down = p.mul_experts(&self.gguf, dn, &ids, &mid)?;
            for (&(_, ew), y) in top_w.iter().zip(down.chunks_exact(self.n_embd)) {
                moe_out.iter_mut().zip(y).for_each(|(o, y)| *o += ew * y);
            }
        } else if let (Some(c), Some((b_gu, wt_gu)), Some((b_dn, wt_dn)), Some(bx), Some(bgu), Some(bmid), Some(by), Some(bsum)) = (
            &self.vk,
            &exps.gpu_gu,
            &exps.gpu_dn,
            &self.gpu_x,
            &self.gpu_gu,
            &self.gpu_mid,
            &self.gpu_y,
            &self.gpu_sum,
        ) {
            // Single-command-buffer fused GPU MoE (all 8 active experts: NVFP4 gate_up -> SITU -> NVFP4 down -> add_scaled)
            c.upload(bx, 0, bytemuck::cast_slice(&x_moe))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.zero_buf(bsum);
            for &(e, ew) in &top_w {
                rec.qmv(
                    *wt_gu,
                    b_gu,
                    (e * exps.gu_stride) as u64,
                    bx,
                    0,
                    bgu,
                    0,
                    self.n_embd as u32,
                    (2 * n_ff) as u32,
                );
                rec.situ(bgu, 0, bmid, 0, n_ff as u32, exps.gu_scale[e], beta, lb);
                rec.qmv(
                    *wt_dn,
                    b_dn,
                    (e * exps.dn_stride) as u64,
                    bmid,
                    0,
                    by,
                    0,
                    n_ff as u32,
                    self.n_embd as u32,
                );
                rec.add_scaled(bsum, 0, by, 0, self.n_embd as u32, ew * exps.dn_scale[e]);
            }
            rec.finish_and_wait().map_err(|er| EngineError::Backend(er.to_string()))?;
            c.download(bsum, 0, bytemuck::cast_slice_mut(&mut moe_out))
                .map_err(|er| EngineError::Backend(er.to_string()))?;
        } else {
            let t_gu = self.gguf.tensor(&exps.gu_name).unwrap();
            let t_dn = self.gguf.tensor(&exps.dn_name).unwrap();
            let d_gu = self.gguf.tensor_data(t_gu);
            let d_dn = self.gguf.tensor_data(t_dn);
            let mut gu_buf = vec![0f32; 2 * n_ff];
            let mut mid = vec![0f32; n_ff];
            let mut dn_buf = vec![0f32; self.n_embd];
            for &(e, ew) in &top_w {
                ocak_cpu::gemv(
                    exps.gu_ty,
                    &d_gu[e * exps.gu_stride..(e + 1) * exps.gu_stride],
                    &x_moe,
                    &mut gu_buf,
                    self.n_embd,
                    2 * n_ff,
                );
                let gs = exps.gu_scale[e];
                situ(&gu_buf, beta, lb, gs, &mut mid);
                ocak_cpu::gemv(
                    exps.dn_ty,
                    &d_dn[e * exps.dn_stride..(e + 1) * exps.dn_stride],
                    &mid,
                    &mut dn_buf,
                    n_ff,
                    self.n_embd,
                );
                let ds = ew * exps.dn_scale[e];
                for j in 0..self.n_embd {
                    moe_out[j] += ds * dn_buf[j];
                }
            }
        }

        // 11. FFN post ShortConv + residual add
        let ffn_out = convolve_step(
            &moe_out,
            &self.phys[ip].ffn_post_conv,
            None,
            &mut self.slots[il].ffn_post_hist,
            self.n_conv,
        );
        let mut out = vec![0f32; self.n_embd];
        for i in 0..self.n_embd {
            out[i] = ffn_inp[i] + ffn_out[i];
        }
        Ok(out)
    }
    fn record_layer_gpu(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        gp: &InklingGpuState,
        il: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        blk_count: &mut u32,
        loop_idx: Option<usize>,
    ) -> Result<(), EngineError> {
        let p = &self.phys[ip];
        let gph = &gp.phys[ip];
        let ne = self.n_embd as u32;
        let hd = self.head_dim as u32;
        let kv_dim = gp.kv_dim as u32;
        let nh_hist = (self.n_conv - 1) as u32;

        // Save inp_sa + 1. Attention residual mix -> inputs_buf[3 * ne] (parallel!)
        rec.copy(&gp.cur, 0, &gp.inp_sa, 0, ne);
        if let Some(ref rq) = gph.attn_res_query {
            let n_q = if p.is_swa { 1u32 } else { 3u32 };
            rec.inkling_mix(&gp.blocks_norm, &gp.cur, rq, &gp.inputs_buf, ne, 0, *blk_count, n_q);
            rec.barrier();
            if p.is_swa {
                rec.copy(&gp.inputs_buf, 0, &gp.inputs_buf, ne as u64, ne);
                rec.copy(&gp.inputs_buf, 0, &gp.inputs_buf, (2 * ne) as u64, ne);
                rec.barrier();
            }
        } else {
            rec.copy(&gp.cur, 0, &gp.inputs_buf, 0, ne);
            rec.copy(&gp.cur, 0, &gp.inputs_buf, ne as u64, ne);
            rec.copy(&gp.cur, 0, &gp.inputs_buf, (2 * ne) as u64, ne);
            rec.barrier();
        }

        // 2. Cross-pass loop controllers for Q, K, V (all 3 in parallel!)
        if let Some(li) = loop_idx {
            let gl = &gp.loops[li];
            let rk = gp.ctrl_rank;
            for j in 0..3u32 {
                let off = (j * ne) as u64;
                let coff = (j * 2 * ne) as u64;
                rec.rms_norm(&gp.inputs_buf, off, &gp.ones, 0, &gp.ctrl_cat, coff, ne, 1e-6);
                rec.rms_norm(&gp.msgs_buf, off, &gp.ones, 0, &gp.ctrl_cat, coff + ne as u64, ne, 1e-6);
            }
            rec.barrier();
            for j in 0..3u32 {
                let (ref bd, wtd, kd, md) = gl.ctrl_down[j as usize];
                rec.qmv(
                    wtd,
                    bd,
                    0,
                    &gp.ctrl_cat,
                    (j * 2 * ne) as u64,
                    &gp.ctrl_gate,
                    (j * rk) as u64,
                    kd,
                    md,
                );
            }
            rec.barrier();
            for j in 0..3u32 {
                let (ref bg, wtg, kg, mg) = gl.ctrl_gain[j as usize];
                let (ref bf, wtf, kf, mf) = gl.ctrl_forget[j as usize];
                let goff = (j * rk) as u64;
                let foff = (j * 2 * ne) as u64;
                rec.qmv(wtg, bg, 0, &gp.ctrl_gate, goff, &gp.ctrl_gf, foff, kg, mg);
                rec.qmv(wtf, bf, 0, &gp.ctrl_gate, goff, &gp.ctrl_gf, foff + ne as u64, kf, mf);
            }
            rec.barrier();
            for j in 0..3u32 {
                let off = (j * ne) as u64;
                rec.inkling_ctrl(&gp.inputs_buf, off, &gp.msgs_buf, off, &gp.ctrl_gf, (j * 2 * ne) as u64, ne);
            }
            rec.barrier();
        }

        // 3. Input RMSNorm -> in_norm_buf[3 * ne] (all 3 in parallel!)
        if p.is_swa {
            let nw = gph.attn_norm.as_ref().unwrap();
            for j in 0..3u32 {
                let off = (j * ne) as u64;
                rec.rms_norm(&gp.inputs_buf, off, nw, 0, &gp.in_norm_buf, off, ne, self.eps);
            }
        } else {
            rec.rms_norm(
                &gp.inputs_buf,
                0,
                gph.attn_q_inp_norm.as_ref().unwrap(),
                0,
                &gp.in_norm_buf,
                0,
                ne,
                self.eps,
            );
            rec.rms_norm(
                &gp.inputs_buf,
                ne as u64,
                gph.attn_k_inp_norm.as_ref().unwrap(),
                0,
                &gp.in_norm_buf,
                ne as u64,
                ne,
                self.eps,
            );
            rec.rms_norm(
                &gp.inputs_buf,
                (2 * ne) as u64,
                gph.attn_v_inp_norm.as_ref().unwrap(),
                0,
                &gp.in_norm_buf,
                (2 * ne) as u64,
                ne,
                self.eps,
            );
        }
        rec.barrier();

        // 4. Q, K, V, R, Sink, Gate (+ k_dyn, v_dyn) -> proj_buf (all 6-8 in parallel!)
        let o_q = 0u64;
        let o_k = o_q + p.wq.m as u64;
        let o_v = o_k + p.wk.m as u64;
        let o_r = o_v + p.wv.m as u64;
        let o_s = o_r + p.attn_rel.m as u64;
        let o_g = o_s + p.attn_sink_proj.m as u64;
        let o_kd = o_g + p.wqkv_gate.m as u64;
        if let Some(pk) = &gp.packed {
            let inputs = Inputs {
                x: &gp.in_norm_buf,
                part: ne as u64,
                n: 1,
            };
            pk.rotate_inputs(rec, ip, &pk.one, &inputs);
            rec.barrier();
            pk.project(rec, ip, &pk.one, 1, &gp.proj_buf, [o_q, o_k, o_v, o_r, o_g]);
            let (bs, wts) = p.attn_sink_proj.gpu.as_ref().unwrap();
            rec.qmv(*wts, bs, 0, &gp.in_norm_buf, 0, &gp.proj_buf, o_s, ne, p.attn_sink_proj.m as u32);
        } else {
            let mats = [
                (&p.wq, 0, o_q),
                (&p.wk, ne as u64, o_k),
                (&p.wv, (2 * ne) as u64, o_v),
                (&p.attn_rel, 0, o_r),
                (&p.attn_sink_proj, 0, o_s),
                (&p.wqkv_gate, 0, o_g),
            ];
            for (m, x_off, off) in mats {
                let (b, wt) = m.gpu.as_ref().unwrap();
                rec.qmv(*wt, b, 0, &gp.in_norm_buf, x_off, &gp.proj_buf, off, ne, m.m as u32);
            }
        }

        let mut has_dyn = false;
        let mut o_vd = o_kd;
        if let (Some(kp), Some(vp)) = (&p.attn_k_conv_proj, &p.attn_v_conv_proj) {
            let (bkd, wtkd) = kp.gpu.as_ref().unwrap();
            let (bvd, wtvd) = vp.gpu.as_ref().unwrap();
            o_vd = o_kd + kp.m as u64;
            rec.qmv(*wtkd, bkd, 0, &gp.in_norm_buf, ne as u64, &gp.proj_buf, o_kd, ne, kp.m as u32);
            rec.qmv(*wtvd, bvd, 0, &gp.in_norm_buf, (2 * ne) as u64, &gp.proj_buf, o_vd, ne, vp.m as u32);
            has_dyn = true;
        }
        rec.barrier();
        if let Some(pk) = &gp.packed {
            pk.correct_q(rec, ip, &pk.one, 1, &gp.proj_buf, o_q);
        }

        // 5. ShortConv on K and V (both in parallel!)
        let [k_hist, v_hist, attn_post_hist, ffn_post_hist] = hists(&gp.seq.work);
        let kv_hist_off = (il as u32 * kv_dim * nh_hist) as u64;
        let (dy_buf, kd_off, vd_off) = if has_dyn {
            (&gp.proj_buf, o_kd, o_vd)
        } else {
            (&gp.dummy_dyn, 0, 0)
        };
        rec.inkling_conv(
            &gp.proj_buf,
            o_k,
            &gph.attn_k_conv,
            dy_buf,
            kd_off,
            k_hist,
            kv_hist_off,
            &gp.k_conv_buf,
            0,
            kv_dim,
            self.n_conv as u32,
            has_dyn,
            hd,
        );
        rec.inkling_conv(
            &gp.proj_buf,
            o_v,
            &gph.attn_v_conv,
            dy_buf,
            vd_off,
            v_hist,
            kv_hist_off,
            &gp.v_conv_buf,
            0,
            kv_dim,
            self.n_conv as u32,
            has_dyn,
            hd,
        );
        rec.barrier();

        // 6. Attention (clip Q/K/R, norm V, KV store, relative bias + zero sink + sigmoid gate) -> attn_cat
        rec.inkling_attn(
            &gp.proj_buf,
            &gp.k_conv_buf,
            &gp.v_conv_buf,
            &gp.proj_buf,
            &gp.proj_buf,
            &gp.proj_buf,
            &gph.attn_q_clip,
            &gph.attn_rel_clip,
            &gph.attn_rel_bias,
            &gp.seq.work.kv[2 * il],
            &gp.seq.work.kv[2 * il + 1],
            &gp.attn_cat,
            o_q as u32,
            o_r as u32,
            o_s as u32,
            o_g as u32,
            p.n_head as u32,
            p.n_head_kv as u32,
            hd,
            self.n_rel as u32,
            p.n_extent as u32,
            self.n_swa as u32,
            p.is_swa,
            gp.rings[il].unwrap_or(0),
            pos as u32,
            0,
            self.qk_clip,
            self.rel_clip,
            tau,
            self.eps,
        );
        rec.barrier();

        // 7. wo + attn_post_conv -> cur
        if let Some(pk) = &gp.packed {
            pk.attention_out(rec, ip, &pk.one, 1, &gp.attn_cat, &gp.o_proj);
        } else {
            let (bwo, wtwo) = p.wo.gpu.as_ref().unwrap();
            rec.qmv(*wtwo, bwo, 0, &gp.attn_cat, 0, &gp.o_proj, 0, p.wo.k as u32, ne);
            rec.barrier();
        }
        let post_hist_off = (il as u32 * ne * nh_hist) as u64;
        rec.inkling_conv(
            &gp.o_proj,
            0,
            &gph.attn_post_conv,
            &gp.dummy_dyn,
            0,
            attn_post_hist,
            post_hist_off,
            &gp.cur,
            0,
            ne,
            self.n_conv as u32,
            false,
            1,
        );

        // 8. Block boundary vs residual add
        if ip.is_multiple_of(self.block_size) {
            rec.rms_norm(&gp.inp_sa, 0, &gp.ones, 0, &gp.blocks_norm, (*blk_count * ne) as u64, ne, 1e-6);
            *blk_count += 1;
            rec.barrier();
        } else {
            rec.barrier();
            rec.add(&gp.cur, 0, &gp.inp_sa, 0, ne);
            rec.barrier();
        }

        // 9. Save ffn_inp + FFN mix (parallel into o_proj!) + loop controller 3 + ffn_norm -> x_moe
        rec.copy(&gp.cur, 0, &gp.ffn_inp, 0, ne);
        rec.inkling_mix(&gp.blocks_norm, &gp.cur, &gph.ffn_res_query, &gp.o_proj, ne, 0, *blk_count, 1);
        rec.barrier();
        if let Some(li) = loop_idx {
            let gl = &gp.loops[li];
            let off = (3 * ne) as u64;
            rec.rms_norm(&gp.o_proj, 0, &gp.ones, 0, &gp.ctrl_cat, 0, ne, 1e-6);
            rec.rms_norm(&gp.msgs_buf, off, &gp.ones, 0, &gp.ctrl_cat, ne as u64, ne, 1e-6);
            rec.barrier();
            let (ref bd, wtd, kd, md) = gl.ctrl_down[3];
            let (ref bg, wtg, kg, mg) = gl.ctrl_gain[3];
            let (ref bf, wtf, kf, mf) = gl.ctrl_forget[3];
            rec.qmv(wtd, bd, 0, &gp.ctrl_cat, 0, &gp.ctrl_gate, 0, kd, md);
            rec.barrier();
            rec.qmv(wtg, bg, 0, &gp.ctrl_gate, 0, &gp.ctrl_gf, 0, kg, mg);
            rec.qmv(wtf, bf, 0, &gp.ctrl_gate, 0, &gp.ctrl_gf, ne as u64, kf, mf);
            rec.barrier();
            rec.inkling_ctrl(&gp.o_proj, 0, &gp.msgs_buf, off, &gp.ctrl_gf, 0, ne);
            rec.barrier();
        }
        rec.rms_norm(&gp.o_proj, 0, &gph.ffn_norm, 0, &gp.x_moe, 0, ne, self.eps);
        rec.barrier();

        // 10. 128-expert / 8-active batched 2D MoE (4 dispatches total!)
        let (bgi, wtgi) = p.ffn_gate_inp.gpu.as_ref().unwrap();
        rec.qmv(*wtgi, bgi, 0, &gp.x_moe, 0, &gp.router_logits, 0, ne, self.n_expert as u32);
        rec.barrier();
        let (bias_b, has_b) = match &gph.exp_probs_b {
            Some(b) => (b, true),
            None => (&gp.dummy_bias, false),
        };
        let n_used = self.n_expert_used as u32;
        rec.moe_topk(
            &gp.router_logits,
            bias_b,
            &gp.top_ids,
            &gp.top_w,
            self.n_expert as u32,
            n_used,
            has_b,
            true,
            self.exp_w_scale,
        );
        if let Some(tr) = &self.expert_trace {
            rec.copy_buf_region(
                &gp.top_ids,
                0,
                &tr.buf,
                (il * self.n_expert_used * 4) as u64,
                (self.n_expert_used * 4) as u64,
            );
        }
        rec.barrier();
        if let Some(pk) = &gp.packed {
            pk.experts(rec, ip, &pk.one, false, &gp.x_moe, &gp.top_ids, None, 1, n_used, &gp.moe_gu);
            rec.situ_id_batch(
                &gp.moe_gu,
                &gp.moe_mid,
                &gp.top_ids,
                &gph.gu_scale,
                self.n_ff_exp as u32,
                0,
                n_used,
                self.situ_beta,
                self.situ_lin_beta,
            );
            rec.barrier();
            pk.experts(rec, ip, &pk.one, true, &gp.moe_mid, &gp.top_ids, None, 1, n_used, &gp.moe_tmp);
        } else {
            let (b_gu, wt_gu) = p.exps.gpu_gu.as_ref().unwrap();
            let (b_dn, wt_dn) = p.exps.gpu_dn.as_ref().unwrap();
            // With an expert cache the matmuls read the VRAM copies through slot ids; scales and weights below keep
            // using the real expert ids.
            let (b_gu, b_dn, mm_ids) = match &p.exps.cache {
                Some(cache) => {
                    let slices = [p.exps.gu_stride as u64, p.exps.dn_stride as u64];
                    let (ids, slots, misses) = (&gp.top_ids, &gp.cache_slot_ids, &gp.cache_misses);
                    let n_exp = self.n_expert as u32;
                    if p.exps.on_disk {
                        let mut io = self.disk.lock().unwrap_or_else(|e| e.into_inner());
                        let io = io.as_mut().expect("disk layer without its store");
                        io.lookup(rec, ip, cache, (ids, 0, n_used), slots, misses, n_exp, &slices)?;
                    } else {
                        cache.record(rec, ids, slots, misses, n_used, n_exp, &[b_gu, b_dn], &slices);
                    }
                    (&cache.bufs[0], &cache.bufs[1], &gp.cache_slot_ids)
                }
                None => (b_gu, b_dn, &gp.top_ids),
            };
            rec.qmv_id_batch(
                *wt_gu,
                b_gu,
                mm_ids,
                0,
                n_used,
                &gp.x_moe,
                0,
                0,
                &gp.moe_gu,
                0,
                ne,
                (2 * self.n_ff_exp) as u32,
                p.exps.gu_stride as u64,
            );
            rec.barrier();
            rec.situ_id_batch(
                &gp.moe_gu,
                &gp.moe_mid,
                &gp.top_ids,
                &gph.gu_scale,
                self.n_ff_exp as u32,
                0,
                n_used,
                self.situ_beta,
                self.situ_lin_beta,
            );
            rec.barrier();
            rec.qmv_id_batch(
                *wt_dn,
                b_dn,
                mm_ids,
                0,
                n_used,
                &gp.moe_mid,
                0,
                self.n_ff_exp as u32,
                &gp.moe_tmp,
                0,
                self.n_ff_exp as u32,
                ne,
                p.exps.dn_stride as u64,
            );
            rec.barrier();
        }
        rec.add_scaled_exp_id_batch(&gp.moe_out, &gp.moe_tmp, &gp.top_w, &gp.top_ids, &gph.dn_scale, ne, 0, n_used, true);
        rec.barrier();

        // 11. FFN post ShortConv + residual add -> cur
        rec.inkling_conv(
            &gp.moe_out,
            0,
            &gph.ffn_post_conv,
            &gp.dummy_dyn,
            0,
            ffn_post_hist,
            post_hist_off,
            &gp.cur,
            0,
            ne,
            self.n_conv as u32,
            false,
            1,
        );
        rec.barrier();
        rec.add(&gp.cur, 0, &gp.ffn_inp, 0, ne);
        rec.barrier();
        Ok(())
    }
}

/// Floats per token across the `InklingBatch` buffers (ctrl rank bounded by 256).
fn batch_floats_per_token(phys: &[PhysLayer], ne: usize, kv_dim: usize, head_dim: usize, n_expert: usize, nu: usize, n_ff: usize) -> usize {
    let n_head_max = phys.iter().map(|p| p.n_head).max().unwrap_or(1);
    let proj_max = phys.iter().map(proj_total).max().unwrap_or(1);
    let packed = phys.iter().any(|p| p.exps.packed.is_some());
    let scratch = if packed { Scratch::floats_per_token(nu) } else { 0 };
    ne * 68 + 3 * 256 + proj_max + 2 * kv_dim + n_head_max * head_dim + 2 * n_expert + 2 * nu + nu * 3 * n_ff + nu * ne + scratch
}

/// VRAM staging for GTT-resident experts: the largest such layer's gate/up and down tensors.
fn expert_stage_bytes(g: &GgufFile, phys: &[PhysLayer]) -> u64 {
    let (mut gu_max, mut dn_max) = (0u64, 0u64);
    for p in phys.iter().filter(|p| p.exps.gtt) {
        if let (Some(tg), Some(td)) = (g.tensor(&p.exps.gu_name), g.tensor(&p.exps.dn_name)) {
            gu_max = gu_max.max(tg.n_bytes);
            dn_max = dn_max.max(td.n_bytes);
        }
    }
    gu_max + dn_max
}

/// GPU-usable memory currently free, minus the safety margin (None when the driver reports no figure).
/// The draft head in the file beside the model, if the VRAM has room for it next to the `batch` bytes of the prompt's buffers.
fn load_draft_head(
    c: &Arc<VkContext>,
    model: &GgufFile,
    n_embd: usize,
    n_vocab: usize,
    taps: [usize; 4],
    pb: usize,
    max_ctx: usize,
    batch: u64,
) -> Option<DraftHead> {
    if std::env::var("OCAK_DFLASH").is_ok_and(|v| v == "0") {
        return None;
    }
    let path = match std::env::var_os("OCAK_DFLASH_MODEL") {
        Some(p) => p.into(),
        None => crate::drafter::find(&model.path)?,
    };
    let g = match GgufFile::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ocak: draft head {} not used: {e}", path.display());
            return None;
        }
    };
    if !crate::neutrino::draft::is_draft_head(&g, n_embd) {
        return None;
    }
    let need = DraftHead::bytes(&g, pb);
    let free = vram_free_after_margin(c).map_or(u64::MAX, |f| f.saturating_sub(batch));
    if free < need {
        eprintln!(
            "ocak: draft head not used: it needs {} MiB of VRAM, {} MiB are left",
            need >> 20,
            free >> 20
        );
        return None;
    }
    match DraftHead::new(Arc::clone(c), &g, n_embd, n_vocab, taps, pb, max_ctx) {
        Ok(h) => {
            eprintln!("ocak: draft head attached ({} tokens per step, {} MiB)", h.drafts(), need >> 20);
            Some(h)
        }
        Err(e) => {
            eprintln!("ocak: draft head {} not used: {e}", path.display());
            None
        }
    }
}

fn vram_free_after_margin(ctx: &VkContext) -> Option<u64> {
    Some(crate::gpu_mem::free_vram(ctx)?.saturating_sub(INK_PB_VRAM_MARGIN))
}

/// Largest batched-prefill chunk for which the KV cache (SWA rings grow with the chunk) and the
/// activation buffers (see `InklingExec::ensure_batch`) fit in the VRAM still free after the
/// weights, with a safety margin.
/// `OCAK_PREFILL_CHUNK` overrides it (rounded to one of the supported sizes).
#[allow(clippy::too_many_arguments)]
fn pick_prefill_chunk(
    ctx: &VkContext,
    phys: &[PhysLayer],
    n_slot: usize,
    n_phys: usize,
    core_start: usize,
    core_end: usize,
    ne: usize,
    kv_dim: usize,
    head_dim: usize,
    n_expert: usize,
    nu: usize,
    n_ff: usize,
    max_ctx: usize,
    n_swa: usize,
    gguf: &GgufFile,
) -> usize {
    let smallest = INK_PB_CHOICES[INK_PB_CHOICES.len() - 1];
    if let Some(v) = std::env::var("OCAK_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()) {
        return INK_PB_CHOICES.iter().copied().find(|&c| c <= v).unwrap_or(smallest);
    }
    let Some(free) = vram_free_after_margin(ctx) else { return smallest };
    let free = free.saturating_sub(expert_stage_bytes(gguf, phys));
    INK_PB_CHOICES
        .iter()
        .copied()
        .find(|&c| {
            prefill_chunk_bytes(
                phys, n_slot, n_phys, core_start, core_end, ne, kv_dim, head_dim, n_expert, nu, n_ff, max_ctx, n_swa, c,
            ) <= free
        })
        .unwrap_or(smallest)
}

/// VRAM a batched-prefill chunk of `c` tokens needs: its activation buffers plus the FP16 K/V cache (the SWA
/// rings grow with the chunk, same caps as `InklingExec::new`).
#[allow(clippy::too_many_arguments)]
fn prefill_chunk_bytes(
    phys: &[PhysLayer],
    n_slot: usize,
    n_phys: usize,
    core_start: usize,
    core_end: usize,
    ne: usize,
    kv_dim: usize,
    head_dim: usize,
    n_expert: usize,
    nu: usize,
    n_ff: usize,
    max_ctx: usize,
    n_swa: usize,
    c: usize,
) -> u64 {
    let per_tok = batch_floats_per_token(phys, ne, kv_dim, head_dim, n_expert, nu, n_ff);
    let is_swa = |il: usize| {
        let ip = if il < n_phys {
            il
        } else {
            core_start + (il - n_phys) % (core_end - core_start).max(1)
        };
        phys[ip].is_swa
    };
    let kv: u64 = (0..n_slot)
        .map(|il| if is_swa(il) { max_ctx.min(n_swa + 16 + c) } else { max_ctx })
        .map(|cap| (cap * kv_dim * 2 * 2) as u64)
        .sum();
    c as u64 * per_tok as u64 * 4 + kv
}

/// Float offsets of the per-projection regions in `InklingBatch::proj` for one physical layer:
/// (q, k, v, r, sinks, gate, k_dyn, v_dyn), each region `pb` rows of that projection's width.
fn proj_regions(p: &PhysLayer, pb: usize) -> [u64; 8] {
    let pbm = |m: usize| (pb * m) as u64;
    let o_q = 0u64;
    let o_k = o_q + pbm(p.wq.m);
    let o_v = o_k + pbm(p.wk.m);
    let o_r = o_v + pbm(p.wv.m);
    let o_s = o_r + pbm(p.attn_rel.m);
    let o_g = o_s + pbm(p.attn_sink_proj.m);
    let o_kd = o_g + pbm(p.wqkv_gate.m);
    let o_vd = o_kd + p.attn_k_conv_proj.as_ref().map_or(0, |m| pbm(m.m));
    let end = o_vd + p.attn_v_conv_proj.as_ref().map_or(0, |m| pbm(m.m));
    let _ = end;
    [o_q, o_k, o_v, o_r, o_s, o_g, o_kd, o_vd]
}

/// Upper bound on block-boundary norms alive at once in a batched traversal: one per `block_size`-th
/// physical layer, plus the core layers revisited by a pass (the count resets to the prelude's each pass).
fn max_block_norms(n_phys: usize, core_span: usize, block_size: usize) -> usize {
    let bs = block_size.max(1);
    n_phys.div_ceil(bs) + core_span.div_ceil(bs) + 1
}

fn proj_total(p: &PhysLayer) -> usize {
    p.wq.m
        + p.wk.m
        + p.wv.m
        + p.attn_rel.m
        + p.attn_sink_proj.m
        + p.wqkv_gate.m
        + p.attn_k_conv_proj.as_ref().map_or(0, |m| m.m)
        + p.attn_v_conv_proj.as_ref().map_or(0, |m| m.m)
}

impl InklingExec {
    /// Allocate the batched-prefill buffers once; false if unavailable (falls back to per-token).
    fn ensure_batch(&mut self) -> bool {
        if self.batch.is_some() {
            return true;
        }
        if self.batch_tried {
            return false;
        }
        self.batch_tried = true;
        let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) else {
            return false;
        };
        // Re-check against the VRAM actually free now (KV cache and all weights allocated); the
        // load-time choice is an upper bound (it sized the SWA rings).
        if std::env::var("OCAK_PREFILL_CHUNK").is_err() {
            if let Some(free) = vram_free_after_margin(c) {
                let free = free.saturating_sub(expert_stage_bytes(&self.gguf, &self.phys));
                let per_tok = batch_floats_per_token(
                    &self.phys,
                    self.n_embd,
                    gp.kv_dim,
                    self.head_dim,
                    self.n_expert,
                    self.n_expert_used,
                    self.n_ff_exp,
                ) as u64
                    * 4;
                let smallest = INK_PB_CHOICES[INK_PB_CHOICES.len() - 1];
                let fit = INK_PB_CHOICES
                    .iter()
                    .copied()
                    .find(|&c| c <= self.pb && c as u64 * per_tok <= free)
                    .unwrap_or(smallest);
                if fit < self.pb {
                    eprintln!("ocak: inkling batched prefill chunk reduced to {fit} tokens (free VRAM)");
                    self.pb = fit;
                }
            }
        }
        let pb = self.pb;
        let ne = self.n_embd;
        let nu = self.n_expert_used;
        let max_blk = max_block_norms(self.phys.len(), self.core_end - self.core_start, self.block_size);
        let rank = gp.ctrl_rank as usize;
        let kv_dim = gp.kv_dim;
        let n_head_max = self.phys.iter().map(|p| p.n_head).max().unwrap_or(1);
        let proj_max = self.phys.iter().map(proj_total).max().unwrap_or(1);
        let mk = |n: usize| c.create_device_buffer((n.max(4) * 4) as u64).ok();
        let bufs = (|| {
            Some(InklingBatch {
                cur: mk(pb * ne)?,
                inp_sa: mk(pb * ne)?,
                prelude_cur: mk(pb * ne)?,
                bank_out: mk(pb * ne)?,
                ffn_inp: mk(pb * ne)?,
                blocks_norm: mk(max_blk * pb * ne)?,
                bank_norm: mk(max_blk * pb * ne)?,
                inputs: mk(3 * pb * ne)?,
                in_norm: mk(3 * pb * ne)?,
                msgs: mk(4 * pb * ne)?,
                ctrl_cat: mk(3 * pb * 2 * ne)?,
                ctrl_gate: mk(3 * pb * rank)?,
                ctrl_gf: mk(3 * 2 * pb * ne)?,
                proj: mk(pb * proj_max)?,
                k_conv: mk(pb * kv_dim)?,
                v_conv: mk(pb * kv_dim)?,
                attn_cat: mk(pb * n_head_max * self.head_dim)?,
                o_proj: mk(pb * ne)?,
                x_moe: mk(pb * ne)?,
                router: mk(pb * self.n_expert)?,
                top_ids: mk(pb * nu)?,
                top_w: mk(pb * nu)?,
                moe_list: mk(self.n_expert * (pb + 1))?,
                moe_gu: mk(pb * nu * 2 * self.n_ff_exp)?,
                moe_mid: mk(pb * nu * self.n_ff_exp)?,
                moe_tmp: mk(pb * nu * ne)?,
                moe_out: mk(pb * ne)?,
                packed: match gp.packed {
                    Some(_) => Some(Scratch::new(c, pb, nu, self.n_expert).ok()?),
                    None => None,
                },
                stage: None,
            })
        })();
        let Some(mut bb) = bufs else {
            eprintln!("ocak: inkling batched prefill buffers unavailable; using per-token prefill");
            return false;
        };
        let on_disk = self.phys.iter().any(|p| p.exps.on_disk);
        // Staging for GTT-resident experts (sized for the largest such layer).
        let (mut gu_max, mut dn_max) = (0u64, 0u64);
        for p in self.phys.iter().filter(|p| p.exps.gtt) {
            if let (Some(tg), Some(td)) = (self.gguf.tensor(&p.exps.gu_name), self.gguf.tensor(&p.exps.dn_name)) {
                gu_max = gu_max.max(tg.n_bytes);
                dn_max = dn_max.max(td.n_bytes);
            }
        }
        if gu_max > 0 {
            if let (Ok(a), Ok(b)) = (c.create_device_buffer(gu_max), c.create_device_buffer(dn_max)) {
                bb.stage = Some((a, b));
            } else if on_disk {
                eprintln!("ocak: no VRAM to stage inkling experts from the model file; using per-token prefill");
                return false;
            } else {
                eprintln!("ocak: no VRAM for inkling expert staging; GTT experts are read over PCIe during prefill");
            }
        }
        self.batch = Some(bb);
        true
    }

    /// Record one layer pass for `nb` tokens: as many of each of `seqs`, from its position on (batched mirror of
    /// record_layer_gpu).
    fn record_layer_gpu_batch(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        gp: &InklingGpuState,
        bb: &InklingBatch,
        il: usize,
        ip: usize,
        seqs: &[(&SeqSet, u32)],
        nb: usize,
        blk_count: &mut u32,
        loop_idx: Option<usize>,
        verify: Option<&InklingVerify>,
    ) -> Result<bool, EngineError> {
        let p = &self.phys[ip];
        let gph = &gp.phys[ip];
        let ne = self.n_embd as u32;
        let hd = self.head_dim as u32;
        let kv_dim = gp.kv_dim as u32;
        let nh_hist = (self.n_conv - 1) as u32;
        // Log `i` of `InklingVerify::logs` for this layer.
        let log = |i: usize, n_ch: u32| verify.map(|v| (&v.logs[i], (il as u32 * n_ch * (nh_hist + ocak_vk::CONV_LOG)) as u64));
        let pb = self.pb as u32;
        let b = nb as u32;
        // Tokens of each sequence.
        let each = b / seqs.len() as u32;
        let first_row = |s: usize| s as u64 * each as u64;
        let part = (pb * ne) as u64; // floats between parts of a multi-part buffer
        let n = b * ne; // floats in the active token batch

        // 1. Attention residual mix -> inputs [3][PB][ne]
        rec.copy(&bb.cur, 0, &bb.inp_sa, 0, n);
        if let Some(ref rq) = gph.attn_res_query {
            let n_q = if p.is_swa { 1u32 } else { 3u32 };
            rec.inkling_mix_batch(
                &bb.blocks_norm,
                &bb.cur,
                rq,
                &bb.inputs,
                ne,
                0,
                *blk_count,
                n_q,
                pb * ne,
                pb * ne,
                b,
            );
            rec.barrier();
            if p.is_swa {
                rec.copy(&bb.inputs, 0, &bb.inputs, part, n);
                rec.copy(&bb.inputs, 0, &bb.inputs, 2 * part, n);
                rec.barrier();
            }
        } else {
            for j in 0..3u64 {
                rec.copy(&bb.cur, 0, &bb.inputs, j * part, n);
            }
            rec.barrier();
        }

        // 2. Cross-pass loop controllers for Q, K, V
        let cc = (pb * 2 * ne) as u64;
        let gfp = (2 * pb * ne) as u64;
        if let Some(li) = loop_idx {
            let gl = &gp.loops[li];
            let gr = (pb * gp.ctrl_rank) as u64;
            for j in 0..3u64 {
                rec.rms_norm_batch_io(&bb.inputs, j * part, ne, &gp.ones, 0, &bb.ctrl_cat, j * cc, 2 * ne, ne, 1e-6, b);
                rec.rms_norm_batch_io(
                    &bb.msgs,
                    j * part,
                    ne,
                    &gp.ones,
                    0,
                    &bb.ctrl_cat,
                    j * cc + ne as u64,
                    2 * ne,
                    ne,
                    1e-6,
                    b,
                );
            }
            rec.barrier();
            for j in 0..3usize {
                let (ref bd, wtd, kd, md) = gl.ctrl_down[j];
                rec.qmm(wtd, bd, 0, &bb.ctrl_cat, j as u64 * cc, &bb.ctrl_gate, j as u64 * gr, kd, md, b);
            }
            rec.barrier();
            for j in 0..3usize {
                let (ref bg, wtg, kg, mg) = gl.ctrl_gain[j];
                let (ref bf, wtf, kf, mf) = gl.ctrl_forget[j];
                rec.qmm(wtg, bg, 0, &bb.ctrl_gate, j as u64 * gr, &bb.ctrl_gf, j as u64 * gfp, kg, mg, b);
                rec.qmm(
                    wtf,
                    bf,
                    0,
                    &bb.ctrl_gate,
                    j as u64 * gr,
                    &bb.ctrl_gf,
                    j as u64 * gfp + n as u64,
                    kf,
                    mf,
                    b,
                );
            }
            rec.barrier();
            for j in 0..3u64 {
                rec.inkling_ctrl(&bb.inputs, j * part, &bb.msgs, j * part, &bb.ctrl_gf, j * gfp, n);
            }
            rec.barrier();
        }

        // 3. Input RMSNorm -> in_norm [3][PB][ne]
        if p.is_swa {
            let nw = gph.attn_norm.as_ref().unwrap();
            for j in 0..3u64 {
                rec.rms_norm_batch(&bb.inputs, j * part, nw, 0, &bb.in_norm, j * part, ne, self.eps, b);
            }
        } else {
            rec.rms_norm_batch(
                &bb.inputs,
                0,
                gph.attn_q_inp_norm.as_ref().unwrap(),
                0,
                &bb.in_norm,
                0,
                ne,
                self.eps,
                b,
            );
            rec.rms_norm_batch(
                &bb.inputs,
                part,
                gph.attn_k_inp_norm.as_ref().unwrap(),
                0,
                &bb.in_norm,
                part,
                ne,
                self.eps,
                b,
            );
            rec.rms_norm_batch(
                &bb.inputs,
                2 * part,
                gph.attn_v_inp_norm.as_ref().unwrap(),
                0,
                &bb.in_norm,
                2 * part,
                ne,
                self.eps,
                b,
            );
        }
        rec.barrier();

        // 4. Projections (each into its own [PB][m] region)
        let [o_q, o_k, o_v, o_r, o_s, o_g, o_kd, o_vd] = proj_regions(p, self.pb);
        let packed = gp.packed.as_ref().zip(bb.packed.as_ref());
        if let Some((pk, scratch)) = packed {
            let inputs = Inputs {
                x: &bb.in_norm,
                part,
                n: b,
            };
            pk.rotate_inputs(rec, ip, scratch, &inputs);
            rec.barrier();
            pk.project(rec, ip, scratch, b, &bb.proj, [o_q, o_k, o_v, o_r, o_g]);
            let (bs, wts) = p.attn_sink_proj.gpu.as_ref().unwrap();
            rec.qmm(*wts, bs, 0, &bb.in_norm, 0, &bb.proj, o_s, ne, p.attn_sink_proj.m as u32, b);
        } else {
            let mats = [
                (&p.wq, 0, o_q),
                (&p.wk, part, o_k),
                (&p.wv, 2 * part, o_v),
                (&p.attn_rel, 0, o_r),
                (&p.attn_sink_proj, 0, o_s),
                (&p.wqkv_gate, 0, o_g),
            ];
            for (m, x_off, off) in mats {
                let (w, wt) = m.gpu.as_ref().unwrap();
                rec.qmm(*wt, w, 0, &bb.in_norm, x_off, &bb.proj, off, ne, m.m as u32, b);
            }
        }
        let mut dyn_w = (0u32, 0u32);
        if let (Some(kp), Some(vp)) = (&p.attn_k_conv_proj, &p.attn_v_conv_proj) {
            let (bkd, wtkd) = kp.gpu.as_ref().unwrap();
            let (bvd, wtvd) = vp.gpu.as_ref().unwrap();
            rec.qmm(*wtkd, bkd, 0, &bb.in_norm, part, &bb.proj, o_kd, ne, kp.m as u32, b);
            rec.qmm(*wtvd, bvd, 0, &bb.in_norm, 2 * part, &bb.proj, o_vd, ne, vp.m as u32, b);
            dyn_w = (kp.m as u32, vp.m as u32);
        }
        let has_dyn = dyn_w.0 > 0;
        rec.barrier();
        if let Some((pk, scratch)) = packed {
            pk.correct_q(rec, ip, scratch, b, &bb.proj, o_q);
        }

        // 5. ShortConv on K and V over the token batch
        let kv_hist_off = (il as u32 * kv_dim * nh_hist) as u64;
        let nconv = self.n_conv as u32;
        let (kdb, kdo, kds) = if has_dyn {
            (&bb.proj, o_kd, dyn_w.0)
        } else {
            (&gp.dummy_dyn, 0, 0)
        };
        let (vdb, vdo, vds) = if has_dyn {
            (&bb.proj, o_vd, dyn_w.1)
        } else {
            (&gp.dummy_dyn, 0, 0)
        };
        for (s, (set, _)) in seqs.iter().enumerate() {
            let [k_hist, v_hist, ..] = hists(set);
            let at = first_row(s);
            let convs = [
                (o_k, p.wk.m as u32, &gph.attn_k_conv, (kdb, kdo, kds), k_hist, &bb.k_conv),
                (o_v, p.wv.m as u32, &gph.attn_v_conv, (vdb, vdo, vds), v_hist, &bb.v_conv),
            ];
            for (i, (off, width, conv, (db, d_off, d_width), hist, out)) in convs.into_iter().enumerate() {
                rec.inkling_conv_batch(
                    &bb.proj,
                    off + at * width as u64,
                    width,
                    conv,
                    db,
                    d_off + at * d_width as u64,
                    d_width,
                    hist,
                    kv_hist_off,
                    out,
                    at * kv_dim as u64,
                    kv_dim,
                    kv_dim,
                    nconv,
                    has_dyn,
                    hd,
                    each,
                    log(i, kv_dim),
                );
            }
        }
        rec.barrier();

        // 6. Store K/V for the whole batch, then attend
        let ring = gp.rings[il];
        for (s, &(set, pos)) in seqs.iter().enumerate() {
            let at = first_row(s) * kv_dim as u64;
            rec.inkling_kv_store(
                &bb.k_conv,
                at,
                &bb.v_conv,
                at,
                &set.kv[2 * il],
                &set.kv[2 * il + 1],
                kv_dim,
                p.n_head_kv as u32,
                hd,
                p.is_swa,
                ring.unwrap_or(0),
                pos,
                0,
                self.qk_clip,
                self.eps,
                each,
            );
        }
        rec.barrier();
        let row_offs = [
            (o_q as u32, p.wq.m as u32),
            (o_r as u32, p.attn_rel.m as u32),
            (o_s as u32, p.attn_sink_proj.m as u32),
            (o_g as u32, p.wqkv_gate.m as u32),
        ];
        if let [(set, pos0)] = seqs {
            let [q, r, s, g] = row_offs;
            rec.inkling_attn_batch(
                &bb.proj,
                &bb.proj,
                &bb.proj,
                &bb.proj,
                &gph.attn_q_clip,
                &gph.attn_rel_clip,
                &gph.attn_rel_bias,
                &set.kv[2 * il],
                &set.kv[2 * il + 1],
                &bb.attn_cat,
                q,
                r,
                s,
                g,
                p.n_head as u32,
                p.n_head_kv as u32,
                hd,
                self.n_rel as u32,
                p.n_extent as u32,
                self.n_swa as u32,
                p.is_swa,
                ring.unwrap_or(0),
                *pos0,
                0,
                self.qk_clip,
                self.rel_clip,
                self.log_scale_alpha,
                self.log_scale_floor,
                b,
            );
        } else {
            let caches: Vec<_> = seqs.iter().map(|&(set, pos)| (&set.kv[2 * il], &set.kv[2 * il + 1], pos)).collect();
            let inputs = &bb.proj;
            rec.inkling_attn_slots(
                [
                    inputs,
                    inputs,
                    inputs,
                    inputs,
                    &gph.attn_q_clip,
                    &gph.attn_rel_clip,
                    &gph.attn_rel_bias,
                ],
                &bb.attn_cat,
                row_offs,
                [p.n_head as u32, p.n_head_kv as u32],
                [self.n_rel as u32, p.n_extent as u32, self.n_swa as u32],
                ring,
                [self.qk_clip, self.rel_clip, self.log_scale_alpha, self.log_scale_floor],
                &caches,
            );
        }
        rec.barrier();

        // 7. wo + attn_post_conv -> cur
        if let Some((pk, scratch)) = packed {
            pk.attention_out(rec, ip, scratch, b, &bb.attn_cat, &bb.o_proj);
        } else {
            let (bwo, wtwo) = p.wo.gpu.as_ref().unwrap();
            rec.qmm(*wtwo, bwo, 0, &bb.attn_cat, 0, &bb.o_proj, 0, p.wo.k as u32, ne, b);
            rec.barrier();
        }
        // Convolution `i` of `hists`, from `x` to `cur`.
        let post_conv = |rec: &mut ocak_vk::Recorder<'_>, x: &Buffer, conv: &Buffer, i: usize| {
            for (s, (set, _)) in seqs.iter().enumerate() {
                let at = first_row(s) * ne as u64;
                rec.inkling_conv_batch(
                    x,
                    at,
                    ne,
                    conv,
                    &gp.dummy_dyn,
                    0,
                    0,
                    hists(set)[i],
                    (il as u32 * ne * nh_hist) as u64,
                    &bb.cur,
                    at,
                    ne,
                    ne,
                    nconv,
                    false,
                    1,
                    each,
                    log(i, ne),
                );
            }
        };
        post_conv(rec, &bb.o_proj, &gph.attn_post_conv, 2);

        // 8. Block boundary vs residual add
        if ip.is_multiple_of(self.block_size) {
            rec.rms_norm_batch(&bb.inp_sa, 0, &gp.ones, 0, &bb.blocks_norm, *blk_count as u64 * part, ne, 1e-6, b);
            *blk_count += 1;
            rec.barrier();
        } else {
            rec.barrier();
            rec.add(&bb.cur, 0, &bb.inp_sa, 0, n);
            rec.barrier();
        }

        // 9. FFN residual mix + loop controller 3 + ffn_norm -> x_moe
        rec.copy(&bb.cur, 0, &bb.ffn_inp, 0, n);
        rec.inkling_mix_batch(
            &bb.blocks_norm,
            &bb.cur,
            &gph.ffn_res_query,
            &bb.o_proj,
            ne,
            0,
            *blk_count,
            1,
            pb * ne,
            pb * ne,
            b,
        );
        rec.barrier();
        if let Some(li) = loop_idx {
            let gl = &gp.loops[li];
            rec.rms_norm_batch_io(&bb.o_proj, 0, ne, &gp.ones, 0, &bb.ctrl_cat, 0, 2 * ne, ne, 1e-6, b);
            rec.rms_norm_batch_io(&bb.msgs, 3 * part, ne, &gp.ones, 0, &bb.ctrl_cat, ne as u64, 2 * ne, ne, 1e-6, b);
            rec.barrier();
            let (ref bd, wtd, kd, md) = gl.ctrl_down[3];
            let (ref bgn, wtg2, kg, mg) = gl.ctrl_gain[3];
            let (ref bf, wtf, kf, mf) = gl.ctrl_forget[3];
            rec.qmm(wtd, bd, 0, &bb.ctrl_cat, 0, &bb.ctrl_gate, 0, kd, md, b);
            rec.barrier();
            rec.qmm(wtg2, bgn, 0, &bb.ctrl_gate, 0, &bb.ctrl_gf, 0, kg, mg, b);
            rec.qmm(wtf, bf, 0, &bb.ctrl_gate, 0, &bb.ctrl_gf, n as u64, kf, mf, b);
            rec.barrier();
            rec.inkling_ctrl(&bb.o_proj, 0, &bb.msgs, 3 * part, &bb.ctrl_gf, 0, n);
            rec.barrier();
        }
        rec.rms_norm_batch(&bb.o_proj, 0, &gph.ffn_norm, 0, &bb.x_moe, 0, ne, self.eps, b);
        rec.barrier();

        // 10. MoE: router, top-k, grouped gate_up / down over the token batch
        let (bgi, wtgi) = p.ffn_gate_inp.gpu.as_ref().unwrap();
        let n_exp = self.n_expert as u32;
        let nu = self.n_expert_used as u32;
        let n_ff = self.n_ff_exp as u32;
        rec.qmm(*wtgi, bgi, 0, &bb.x_moe, 0, &bb.router, 0, ne, n_exp, b);
        rec.barrier();
        let (bias_b, has_b) = match &gph.exp_probs_b {
            Some(bb_) => (bb_, true),
            None => (&gp.dummy_bias, false),
        };
        rec.moe_topk_batch(
            &bb.router,
            bias_b,
            &bb.top_ids,
            &bb.top_w,
            n_exp,
            nu,
            has_b,
            true,
            self.exp_w_scale,
            b,
        );
        let mut waited = false;
        if let Some((pk, scratch)) = packed {
            rec.barrier();
            rec.moe_group(&bb.top_ids, &bb.moe_list, b * nu, n_exp, b);
            rec.barrier();
            let list = Some((&bb.moe_list, n_exp, b));
            pk.experts(rec, ip, scratch, false, &bb.x_moe, &bb.top_ids, list, b, nu, &bb.moe_gu);
            rec.situ_id_batch(
                &bb.moe_gu,
                &bb.moe_mid,
                &bb.top_ids,
                &gph.gu_scale,
                n_ff,
                0,
                b * nu,
                self.situ_beta,
                self.situ_lin_beta,
            );
            rec.barrier();
            pk.experts(rec, ip, scratch, true, &bb.moe_mid, &bb.top_ids, list, b, nu, &bb.moe_tmp);
        } else {
            let (b_gu, wt_gu) = p.exps.gpu_gu.as_ref().unwrap();
            let (b_dn, wt_dn) = p.exps.gpu_dn.as_ref().unwrap();
            let group = |rec: &mut ocak_vk::Recorder<'_>| {
                rec.barrier();
                rec.moe_group(&bb.top_ids, &bb.moe_list, b * nu, n_exp, b);
                rec.barrier();
            };
            let (gu_buf, dn_buf) = match &bb.stage {
                Some((sg, sd)) if p.exps.on_disk => {
                    group(rec);
                    let mut io = self.disk.lock().unwrap_or_else(|e| e.into_inner());
                    let (io, vk) = io.as_mut().zip(self.vk.as_ref()).expect("disk layer without its store");
                    let slices = [p.exps.gu_stride as u64, p.exps.dn_stride as u64];
                    let counts = (&bb.moe_list, self.n_expert);
                    io.stage(vk, rec, ip, &mut self.layers_after(il), b, counts, &[sg, sd], &slices)?;
                    waited = true;
                    (sg, sd)
                }
                Some((sg, sd))
                    if p.exps.gtt
                        && b >= 32
                        && self
                            .vk
                            .as_ref()
                            .is_some_and(|vk| crate::expert_cache::copy_experts_first(vk, b, 256, &[*wt_gu, *wt_dn])) =>
                {
                    rec.copy_buf_bytes(b_gu, sg, (p.exps.gu_stride * self.n_expert) as u64);
                    rec.copy_buf_bytes(b_dn, sd, (p.exps.dn_stride * self.n_expert) as u64);
                    (sg, sd)
                }
                _ => (b_gu, b_dn),
            };
            if !waited {
                group(rec);
            }
            let ok_gu = rec.qmm_grouped(
                *wt_gu,
                gu_buf,
                0,
                p.exps.gu_stride as u64,
                &bb.x_moe,
                0,
                ne,
                nu,
                b,
                &bb.moe_gu,
                0,
                ne,
                2 * n_ff,
                n_exp,
                Some(&bb.moe_list),
                b,
            );
            if !ok_gu {
                for t in 0..b {
                    rec.qmv_id_batch(
                        *wt_gu,
                        gu_buf,
                        &bb.top_ids,
                        t * nu,
                        nu,
                        &bb.x_moe,
                        (t * ne) as u64,
                        0,
                        &bb.moe_gu,
                        (t * nu * 2 * n_ff) as u64,
                        ne,
                        2 * n_ff,
                        p.exps.gu_stride as u64,
                    );
                }
            }
            rec.barrier();
            rec.situ_id_batch(
                &bb.moe_gu,
                &bb.moe_mid,
                &bb.top_ids,
                &gph.gu_scale,
                n_ff,
                0,
                b * nu,
                self.situ_beta,
                self.situ_lin_beta,
            );
            rec.barrier();
            let ok_dn = rec.qmm_grouped(
                *wt_dn,
                dn_buf,
                0,
                p.exps.dn_stride as u64,
                &bb.moe_mid,
                0,
                n_ff,
                1,
                b * nu,
                &bb.moe_tmp,
                0,
                n_ff,
                ne,
                n_exp,
                Some(&bb.moe_list),
                b,
            );
            if !ok_dn {
                for t in 0..b {
                    rec.qmv_id_batch(
                        *wt_dn,
                        dn_buf,
                        &bb.top_ids,
                        t * nu,
                        nu,
                        &bb.moe_mid,
                        (t * nu * n_ff) as u64,
                        n_ff,
                        &bb.moe_tmp,
                        (t * nu * ne) as u64,
                        n_ff,
                        ne,
                        p.exps.dn_stride as u64,
                    );
                }
            }
            rec.barrier();
        }
        rec.add_scaled_exp_id_tokens(&bb.moe_out, &bb.moe_tmp, &bb.top_w, &bb.top_ids, &gph.dn_scale, ne, 0, nu, true, b);
        rec.barrier();

        // 11. FFN post ShortConv + residual add -> cur
        post_conv(rec, &bb.moe_out, &gph.ffn_post_conv, 3);
        rec.barrier();
        rec.add(&bb.cur, 0, &bb.ffn_inp, 0, n);
        rec.barrier();
        Ok(waited)
    }

    /// The layers that run after pass `il` (see `record_layer_gpu_batch`), in order.
    fn layers_after(&self, il: usize) -> impl Iterator<Item = usize> {
        layers_after(il, (self.core_start, self.core_end), self.n_phys, self.n_passes)
    }

    /// Batched GPU prefill of up to `pb` tokens at positions pos0..
    fn forward_batch_gpu(&mut self, chunk: &[u32], pos0: usize, want: Want) -> Result<(Vec<u32>, Vec<f32>), EngineError> {
        let ne = self.n_embd;
        let te = self.gguf.tensor(&self.tok_embd_name).unwrap();
        let rb = self.tok_embd_ty.row_bytes(ne).unwrap();
        let data = self.gguf.tensor_data(te);
        let mut emb = vec![0f32; chunk.len() * ne];
        for (t, &tok) in chunk.iter().enumerate() {
            let row = &data[tok as usize * rb..(tok as usize + 1) * rb];
            dequantize_row(self.tok_embd_ty, row, &mut emb[t * ne..(t + 1) * ne], ne);
        }
        self.run_batch_gpu(&emb, true, pos0, want)
    }

    /// `forward_batch_gpu` on input rows `[nb][n_embd]`: token embeddings (`tokens`) are normalised first, image
    /// embeddings go in as they are.
    fn run_batch_gpu(&mut self, emb: &[f32], tokens: bool, pos0: usize, want: Want) -> Result<(Vec<u32>, Vec<f32>), EngineError> {
        let nb = emb.len() / self.n_embd;
        let slots = !self.rows.is_empty();
        if !slots {
            self.reserve_kv(pos0 + nb)?;
        }
        let (out, rows) = match want {
            Want::Last(out) => (out, None),
            _ => (
                Out {
                    logits: false,
                    hidden: false,
                },
                self.verify.as_ref(),
            ),
        };
        let go_back = if slots { None } else { self.go_back.take() };
        let drafting = self.head.is_some() && !self.far_back && !slots;
        let ne = self.n_embd;
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let (Some(c), Some(gp), Some(bb)) = (&self.vk, &self.gpu_pipe, &self.batch) else {
            return Err(EngineError::Backend("inkling batched prefill unavailable".into()));
        };
        let seqs = if slots {
            gp.seq.of_rows(&self.rows)
        } else {
            vec![(&gp.seq.work, pos0 as u32)]
        };
        let logs = rows.filter(|_| !slots);
        let ne32 = ne as u32;
        let b = nb as u32;
        let part = (self.pb * ne) as u64;
        let n = b * ne32;
        c.upload(&bb.cur, 0, bytemuck::cast_slice(emb)).map_err(be)?;
        let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);
        self.record_go_back(&mut rec, gp, go_back);
        if tokens {
            rec.rms_norm_batch(&bb.cur, 0, &gp.tok_norm, 0, &bb.cur, 0, ne32, self.eps, b);
            rec.barrier();
        }
        let mut blk_count = 0u32;
        let mut passes_recorded = 0usize;
        macro_rules! layer {
            ($il:expr, $ip:expr, $loop_idx:expr) => {{
                if self.record_layer_gpu_batch(&mut rec, gp, bb, $il, $ip, &seqs, nb, &mut blk_count, $loop_idx, logs)? {
                    passes_recorded = 0;
                }
                passes_recorded += 1;
                if nb > INK_DRAFTS + 1 && passes_recorded >= self.pacer.layers(nb, pos0 + nb) {
                    let t0 = std::time::Instant::now();
                    rec.finish_and_wait().map_err(be)?;
                    self.pacer.record(passes_recorded, nb, pos0 + nb, t0.elapsed());
                    passes_recorded = 0;
                    rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                    rec.set_defer_barriers(true);
                }
            }};
        }
        for il in 0..self.core_start {
            layer!(il, il, None);
        }
        rec.copy(&bb.cur, 0, &bb.prelude_cur, 0, n);
        rec.barrier();
        let prelude_blk_count = blk_count;
        for pass in 0..self.n_passes {
            let mut bank_count = 0u32;
            if pass > 0 {
                let bank_start = prelude_blk_count + 1;
                bank_count = blk_count.saturating_sub(bank_start);
                if bank_count > 0 {
                    rec.copy(
                        &bb.blocks_norm,
                        bank_start as u64 * part,
                        &bb.bank_norm,
                        0,
                        bank_count * part as u32,
                    );
                }
                rec.copy(&bb.cur, 0, &bb.bank_out, 0, n);
                if let Some(h) = self.head.as_ref().filter(|_| drafting) {
                    h.tap(&mut rec, pass - 1, &bb.cur, b);
                }
                rec.barrier();
                rec.copy(&bb.prelude_cur, 0, &bb.cur, 0, n);
                rec.barrier();
                blk_count = prelude_blk_count;
            }
            for ip in self.core_start..self.core_end {
                let il = if pass == 0 {
                    ip
                } else {
                    self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start)
                };
                if pass == 0 {
                    layer!(il, ip, None);
                } else {
                    let li = ip - self.core_start;
                    rec.inkling_mix_batch(
                        &bb.bank_norm,
                        &bb.bank_out,
                        &gp.loops[li].msg_query,
                        &bb.msgs,
                        ne32,
                        0,
                        bank_count,
                        4,
                        part as u32,
                        part as u32,
                        b,
                    );
                    rec.barrier();
                    layer!(il, ip, Some(li));
                }
            }
        }
        if let Some(h) = self.head.as_ref().filter(|_| drafting) {
            h.tap(&mut rec, self.n_passes - 1, &bb.cur, b);
            rec.barrier();
        }
        for il in self.core_end..self.n_phys {
            layer!(il, il, None);
        }
        if out.logits || out.hidden || rows.is_some() || drafting {
            rec.inkling_mix_batch(
                &bb.blocks_norm,
                &bb.cur,
                &gp.output_res_query,
                &bb.o_proj,
                ne32,
                0,
                blk_count,
                1,
                part as u32,
                part as u32,
                b,
            );
            rec.barrier();
        }
        if rows.is_some() || drafting {
            let states = rows.map_or(&bb.x_moe, |v| &v.hidden);
            rec.rms_norm_batch(&bb.o_proj, 0, &gp.output_norm, 0, states, 0, ne32, self.eps, b);
            rec.barrier();
            if let Some(h) = self.head.as_mut().filter(|_| drafting) {
                h.record_context(&mut rec, states, pos0, nb);
            }
        }
        if let Some(v) = rows {
            let nv = self.output_w.m as u32;
            if let Some(pk) = &gp.packed {
                pk.logits(&mut rec, bb.packed.as_ref(), &v.hidden, b, &v.logits, nv);
            } else {
                let (bo, wto) = self.output_w.gpu.as_ref().unwrap();
                rec.qmm(*wto, bo, 0, &v.hidden, 0, &v.logits, 0, ne32, nv, b);
                rec.barrier();
            }
            if want == Want::Tokens {
                let mut ids = vec![0u32; nb];
                for i in 0..b {
                    rec.argmax_at(&v.logits, i as u64 * nv as u64, &v.ids, i, self.n_vocab_unpadded as u32);
                }
                rec.barrier();
                rec.finish_and_read(&mut [(&v.ids, 0, bytemuck::cast_slice_mut(&mut ids))])
                    .map_err(be)?;
                return Ok((ids, Vec::new()));
            }
            let mut logits = vec![0f32; nb * nv as usize];
            rec.finish_and_read(&mut [(&v.logits, 0, bytemuck::cast_slice_mut(&mut logits))])
                .map_err(be)?;
            return Ok((Vec::new(), logits));
        }
        if out.logits || out.hidden {
            rec.rms_norm(
                &bb.o_proj,
                ((nb - 1) * ne) as u64,
                &gp.output_norm,
                0,
                &gp.hidden_buf,
                0,
                ne32,
                self.eps,
            );
            rec.barrier();
        }
        if out.logits {
            if let Some(pk) = &gp.packed {
                pk.logits(&mut rec, None, &gp.hidden_buf, 1, &gp.logits_buf, 0);
            } else {
                let (bo, wto) = self.output_w.gpu.as_ref().unwrap();
                rec.qmv(*wto, bo, 0, &gp.hidden_buf, 0, &gp.logits_buf, 0, ne32, self.output_w.m as u32);
                rec.barrier();
            }
        }
        rec.finish_and_wait().map_err(be)?;
        let mut hidden = Vec::new();
        let mut full = Vec::new();
        if out.hidden {
            hidden = vec![0f32; ne];
            c.download(&gp.hidden_buf, 0, bytemuck::cast_slice_mut(&mut hidden)).map_err(be)?;
        }
        if out.logits {
            full = vec![0f32; self.n_vocab_unpadded];
            c.download(&gp.logits_buf, 0, bytemuck::cast_slice_mut(&mut full)).map_err(be)?;
        }
        if out.hidden {
            self.hidden.copy_from_slice(&hidden);
        }
        if out.logits {
            for i in 0..self.n_vocab_unpadded {
                let v = full[i];
                self.logits[i] = if self.softcap > 0.0 {
                    self.softcap * (v / self.softcap).tanh()
                } else {
                    v
                };
            }
        }
        Ok((Vec::new(), Vec::new()))
    }

    /// The row of `token` in the embedding table, which stays in host memory.
    fn embedding(&self, token: u32) -> Vec<f32> {
        let te = self.gguf.tensor(&self.tok_embd_name).unwrap();
        let rb = self.tok_embd_ty.row_bytes(self.n_embd).unwrap();
        let row = &self.gguf.tensor_data(te)[token as usize * rb..(token as usize + 1) * rb];
        let mut out = vec![0f32; self.n_embd];
        dequantize_row(self.tok_embd_ty, row, &mut out, self.n_embd);
        out
    }

    /// Takes the convolution histories back to what they were after row `row` of the last verified batch.
    fn record_go_back(&self, rec: &mut ocak_vk::Recorder<'_>, gp: &InklingGpuState, row: Option<usize>) {
        let (Some(row), Some(v)) = (row, &self.verify) else { return };
        let nh = (self.n_conv - 1) as u32;
        for (log, hist) in v.logs.iter().zip(hists(&gp.seq.work)) {
            rec.hist_back(log, hist, (hist.size() / 4) as u32 / nh, nh, row as u32 + 1);
        }
        rec.barrier();
    }

    /// Does now what the next batch would start with, for those who read the histories.
    fn settle(&mut self) -> Result<(), EngineError> {
        let go_back = self.go_back.take();
        if let (Some(c), Some(gp), Some(_)) = (&self.vk, &self.gpu_pipe, go_back) {
            let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            self.record_go_back(&mut rec, gp, go_back);
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn ensure_verify(&mut self) -> bool {
        if self.verify.is_none() && self.gpu_pipe.is_some() && self.ensure_batch() {
            let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) else {
                return false;
            };
            let (kv_dim, n_slot) = (gp.kv_dim as u64, gp.rings.len() as u64);
            let mk = |floats: u64| c.create_device_buffer(floats * 4).ok();
            let nh = self.n_conv as u64 - 1;
            let rows = INK_DRAFTS as u64 + 1;
            self.verify = (|| {
                let log = |channels: u64| mk(n_slot * channels * (nh + ocak_vk::CONV_LOG as u64));
                let ne = self.n_embd as u64;
                Some(InklingVerify {
                    logs: [log(kv_dim)?, log(kv_dim)?, log(ne)?, log(ne)?],
                    hidden: mk(rows * self.n_embd as u64)?,
                    logits: mk(rows * self.output_w.m as u64)?,
                    ids: mk(rows)?,
                })
            })();
        }
        self.verify.is_some()
    }

    /// Room for `need` tokens in the working sequence.
    fn reserve_kv(&mut self, need: usize) -> Result<(), EngineError> {
        let Some(gp) = &mut self.gpu_pipe else { return Ok(()) };
        if need > 0 && gp.seq.work.cap == 0 {
            return Err(EngineError::Backend("inkling: no working sequence".into()));
        }
        gp.seq.ensure_cap(need)
    }

    /// Exchanges the working sequence with that of slot `id`.
    fn swap_slot(&mut self, id: usize) -> Result<(), EngineError> {
        self.settle()?;
        if let Some(gp) = &mut self.gpu_pipe {
            gp.seq.slot_swap(id)?;
        }
        Ok(())
    }

    /// The draft head's context is of a sequence that is not the working one any more.
    fn forget_draft_context(&mut self) {
        if let Some(h) = &mut self.head {
            h.forget();
        }
    }

    /// One token of slot `s`, for its logits.
    fn step_slot(&mut self, s: &SlotStep<'_>) -> Result<Vec<f32>, EngineError> {
        self.swap_slot(s.rec_slot)?;
        self.one_of_slots = true;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let r = self.forward(s.token, s.pos, s.page_table, out);
        self.one_of_slots = false;
        self.swap_slot(s.rec_slot)?;
        r.map(|()| self.logits.clone())
    }

    /// Logits of every row as the model means them.
    fn row_logits(&self, all: &[f32]) -> Vec<Vec<f32>> {
        let (n, cap) = (self.n_vocab_unpadded, self.softcap);
        let row = |r: &[f32]| {
            let mut r = r[..n].to_vec();
            if cap > 0.0 {
                r.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
            }
            r
        };
        all.par_chunks(self.output_w.m).map(row).collect()
    }

    fn check_drafts(&mut self, tokens: &[u32], pos0: usize, want: Want) -> Result<Option<(Vec<u32>, Vec<f32>)>, EngineError> {
        if tokens.len() > self.max_verify_drafts() + 1 || pos0 + tokens.len() > self.max_ctx || !self.ensure_verify() {
            return Ok(None);
        }
        self.far_back = false;
        self.forward_batch_gpu(tokens, pos0, want).map(Some)
    }
}

/// The histories of the convolutions of a sequence, [slot * channels][n_conv - 1] each: keys, values, after the attention,
/// after the experts.
fn hists(s: &SeqSet) -> [&Buffer; 4] {
    [&s.conv[0], &s.conv[1], &s.state[0], &s.state[1]]
}

type Verified<T> = Option<(Vec<T>, Vec<Vec<f32>>)>;

impl Executor for InklingExec {
    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        if let Some(io) = self.disk.get_mut().unwrap_or_else(|e| e.into_inner()) {
            io.adapt_memory();
        }
        Ok(())
    }

    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let c = self.vk.as_ref()?;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for ca in self.phys.iter().filter_map(|p| p.exps.cache.as_ref()) {
            ca.add_to(&mut t, c, self.n_expert);
            any = true;
        }
        any.then_some(t)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.len() > 1 && self.gpu_pipe.is_some() && self.ensure_batch() {
            if pos0 + tokens.len() > self.max_ctx {
                return Err(EngineError::Context(format!(
                    "pos {} >= max_ctx {}",
                    pos0 + tokens.len() - 1,
                    self.max_ctx
                )));
            }
            let mut off = 0usize;
            while off < tokens.len() {
                let rows = self.pacer.rows(self.pb, pos0 + off);
                let chunk = &tokens[off..(off + rows).min(tokens.len())];
                let is_last = off + chunk.len() == tokens.len();
                self.far_back = self.head.as_ref().is_some_and(|h| off + chunk.len() + h.reach() < tokens.len());
                self.forward_batch_gpu(
                    chunk,
                    pos0 + off,
                    Want::Last(Out {
                        logits: is_last && out.logits,
                        hidden: is_last && out.hidden,
                    }),
                )?;
                off += chunk.len();
            }
            return Ok(());
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            self.forward(
                tok,
                pos0 + i,
                page_table,
                Out {
                    logits: is_last && out.logits,
                    hidden: is_last && out.hidden,
                },
            )?;
        }
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        _deepstack: &[&[f32]],
        pos: usize,
        _rope: [i32; 3],
        _page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        if embd.len() != self.n_embd {
            return Err(EngineError::Unsupported("image embedding width differs from the model's".into()));
        }
        self.forward_row(embd, false, pos, out, false).map(|_| ())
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
        let n = embds.len();
        if n < 2 || self.gpu_pipe.is_none() || !self.ensure_batch() {
            for (i, e) in embds.iter().enumerate() {
                let last = i + 1 == n;
                let o = Out {
                    logits: last && out.logits,
                    hidden: last && out.hidden,
                };
                self.forward_image_embd(e, &deepstack[i], pos0 + i, rope[i], page_table, o)?;
            }
            return Ok(());
        }
        if embds.iter().any(|e| e.len() != self.n_embd) {
            return Err(EngineError::Unsupported("image embedding width differs from the model's".into()));
        }
        if pos0 + n > self.max_ctx {
            return Err(EngineError::Context(format!("pos {} >= max_ctx {}", pos0 + n - 1, self.max_ctx)));
        }
        let mut off = 0usize;
        while off < n {
            let rows = self.pacer.rows(self.pb, pos0 + off).min(n - off);
            let last = off + rows == n;
            self.far_back = self.head.as_ref().is_some_and(|h| off + rows + h.reach() < n);
            self.run_batch_gpu(
                &embds[off..off + rows].concat(),
                false,
                pos0 + off,
                Want::Last(Out {
                    logits: last && out.logits,
                    hidden: last && out.hidden,
                }),
            )?;
            off += rows;
        }
        Ok(())
    }

    fn name(&self) -> String {
        if let Some(c) = &self.vk {
            format!(
                "vulkan-inkling-1sub ({}, gpu_moe={}, cpu_moe={})",
                c.device_name(),
                self.gpu_moe_count,
                self.cpu_moe_count
            )
        } else {
            format!("cpu-inkling (cpu_moe={})", self.cpu_moe_count)
        }
    }

    fn max_verify_drafts(&self) -> usize {
        // A batch reads experts in host memory past their VRAM cache: checking drafts costs more there than it saves.
        if self.gpu_pipe.is_some() && !self.phys.iter().any(|p| p.exps.gtt) {
            INK_DRAFTS
        } else {
            0
        }
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        let drafts = want_drafts.min(self.max_verify_drafts());
        if drafts > 0 && self.ensure_verify() {
            drafts
        } else {
            0
        }
    }

    fn forward_verify_argmax(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Verified<u32>, EngineError> {
        let r = self.check_drafts(tokens, pos0, Want::Tokens)?;
        Ok(r.map(|(ids, _)| (ids, vec![Vec::new(); tokens.len()])))
    }

    fn forward_verify_logits(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Verified<Vec<f32>>, EngineError> {
        let Some((_, all)) = self.check_drafts(tokens, pos0, Want::Logits)? else {
            return Ok(None);
        };
        Ok(Some((self.row_logits(&all), vec![Vec::new(); tokens.len()])))
    }

    fn supports_hybrid_slots(&self) -> bool {
        let splits =
            |p: &PhysLayer| ocak_vk::inkling_attn_splits(p.n_head as u32, p.n_head_kv as u32, self.head_dim as u32, self.n_rel as u32);
        self.gpu_pipe.is_some() && self.phys.iter().all(splits)
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        self.gpu_pipe.as_mut().map_or(Ok(false), |gp| gp.seq.slot_alloc(id))
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.forget_draft_context();
        self.swap_slot(id)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.forget_draft_context();
        self.swap_slot(id)
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(gp) = &mut self.gpu_pipe {
            gp.seq.slot_free(id);
        }
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        let Some(gp) = &mut self.gpu_pipe else { return Ok(None) };
        if !gp.seq.grow_slots(steps)? {
            return Ok(None);
        }
        // A batch reads experts in host memory past their VRAM cache: one after another is faster there.
        let together = steps.len() > 1 && self.max_verify_drafts() > 0 && self.ensure_verify();
        let mut out = Vec::with_capacity(steps.len());
        for g in steps.chunks(if together { INK_DRAFTS + 1 } else { 1 }) {
            if let [s] = g {
                out.push(self.step_slot(s)?);
                continue;
            }
            let tokens: Vec<u32> = g.iter().map(|s| s.token).collect();
            self.rows = g.iter().map(RowSeq::of).collect();
            let r = self.forward_batch_gpu(&tokens, 0, Want::Logits);
            self.rows.clear();
            out.extend(self.row_logits(&r?.1));
        }
        Ok(Some(out))
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        self.settle()?;
        self.gpu_pipe.as_mut().map_or(Ok(false), |gp| gp.seq.park(id, len))
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        self.go_back = None;
        self.forget_draft_context();
        self.gpu_pipe.as_mut().map_or(Ok(false), |gp| gp.seq.unpark(id))
    }

    fn drop_parked(&mut self, id: usize) {
        if let Some(gp) = &mut self.gpu_pipe {
            gp.seq.drop_parked(id);
        }
    }

    fn parked_bytes(&self) -> u64 {
        self.gpu_pipe.as_ref().map_or(0, |gp| gp.seq.parked_bytes())
    }

    /// Between two chunks of a long prompt the other sequences go on.
    fn prefill_chunk_tokens(&self) -> usize {
        self.pb.min(512)
    }

    fn self_drafts(&self) -> usize {
        self.head.as_ref().map_or(0, |h| h.drafts())
    }

    fn copies_beside_self_drafts(&self) -> bool {
        true
    }

    fn self_draft(&mut self, token: u32, pos: usize, n: usize, _pt: &[u32]) -> Result<Vec<u32>, EngineError> {
        let Some(h) = &self.head else {
            return Ok(Vec::new());
        };
        h.draft(&self.embedding(token), pos, n)
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        if k > INK_DRAFTS || self.verify.is_none() {
            return Err(EngineError::Backend(format!("inkling: no state after token {k}")));
        }
        self.go_back = Some(k);
        if let Some(h) = &mut self.head {
            h.go_back(k);
        }
        Ok(())
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.go_back = None;
        for s in &mut self.slots {
            s.k_hist.fill(0.0);
            s.v_hist.fill(0.0);
            s.attn_post_hist.fill(0.0);
            s.ffn_post_hist.fill(0.0);
        }
        if let Some(gp) = &mut self.gpu_pipe {
            gp.seq.reset()?;
        }
        Ok(())
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.settle()?;
        if let Some(gp) = &self.gpu_pipe {
            return gp.seq.export().map(Some);
        }
        let mut out = Vec::new();
        for s in &self.slots {
            for h in [&s.k_hist, &s.v_hist, &s.attn_post_hist, &s.ffn_post_hist] {
                out.extend_from_slice(bytemuck::cast_slice(h));
            }
        }
        Ok(Some(out))
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        if let Some(gp) = &self.gpu_pipe {
            let same = gp.seq.import(data)?;
            if same {
                self.go_back = None;
            }
            return Ok(same);
        }
        let total: usize = self
            .slots
            .iter()
            .map(|s| (s.k_hist.len() + s.v_hist.len() + s.attn_post_hist.len() + s.ffn_post_hist.len()) * 4)
            .sum();
        if data.len() != total {
            return Ok(false);
        }
        let mut at = 0usize;
        for s in &mut self.slots {
            for h in [&mut s.k_hist, &mut s.v_hist, &mut s.attn_post_hist, &mut s.ffn_post_hist] {
                let n = h.len() * 4;
                bytemuck::cast_slice_mut::<f32, u8>(h).copy_from_slice(&data[at..at + n]);
                at += n;
            }
        }
        Ok(true)
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_inner(token, pos, out, false).map(|_| ())
    }

    /// Greedy decode: argmax on the device (softcap's tanh is monotonic, so the pick is exact);
    /// only the index crosses PCIe. `None` (caller falls back) without the full GPU pipeline.
    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        if self.gpu_pipe.is_none() {
            return Ok(None);
        }
        self.forward_inner(
            token,
            pos,
            Out {
                logits: true,
                hidden: false,
            },
            true,
        )
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

impl InklingExec {
    /// Single-token forward; with `argmax` (GPU pipeline only) returns the greedy token instead
    /// of reading back logits.
    /// `OCAK_EXPERT_STATS=N`: every N decoded tokens, print the expert caches' hit rate (core / outer layers).
    fn print_expert_stats(&self) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static TOKENS: AtomicU64 = AtomicU64::new(0);
        static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let every = *EVERY.get_or_init(|| std::env::var("OCAK_EXPERT_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        if every == 0 || TOKENS.fetch_add(1, Relaxed) % every != every - 1 {
            return;
        }
        let Some(c) = &self.vk else { return };
        let (mut core, mut outer) = ([0u64; 2], [0u64; 2]);
        for (i, p) in self.phys.iter().enumerate() {
            let Some(cache) = &p.exps.cache else { continue };
            let mut v = [0u32; 2];
            let off = ((1 + self.n_expert + 2 * cache.slots as usize) * 4) as u64;
            let _ = c.download(&cache.state, off, bytemuck::cast_slice_mut(&mut v));
            let t = if (self.core_start..self.core_end).contains(&i) {
                &mut core
            } else {
                &mut outer
            };
            t[0] += v[0] as u64;
            t[1] += v[1] as u64;
        }
        let rate = |t: [u64; 2]| 100.0 * t[0] as f64 / (t[0] + t[1]).max(1) as f64;
        eprintln!(
            "[expert-stats] core hits {} misses {} ({:.1}%), outer hits {} misses {} ({:.1}%)",
            core[0],
            core[1],
            rate(core),
            outer[0],
            outer[1],
            rate(outer)
        );
    }

    fn forward_inner(&mut self, token: u32, pos: usize, out: Out, argmax: bool) -> Result<Option<u32>, EngineError> {
        let emb = self.embedding(token);
        self.forward_row(&emb, true, pos, out, argmax)
    }

    /// One input row: a token embedding (`token`), which is normalised first, or an image embedding.
    fn forward_row(&mut self, emb: &[f32], token: bool, pos: usize, out: Out, argmax: bool) -> Result<Option<u32>, EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
        }
        let tau = 1.0 + self.log_scale_alpha * (((pos as f32 + 1.0) / self.log_scale_floor).max(1.0)).ln();
        self.print_expert_stats();
        self.reserve_kv(pos + 1)?;

        // Fast path: ENTIRE 48-layer looped forward pass in ONE SINGLE Vulkan vkQueueSubmit!
        let go_back = self.go_back.take();
        if let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) {
            let ne = self.n_embd as u32;
            c.upload(&gp.cur, 0, bytemuck::cast_slice(emb))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_defer_barriers(true);
            self.record_go_back(&mut rec, gp, go_back);
            if token {
                rec.rms_norm(&gp.cur, 0, &gp.tok_norm, 0, &gp.cur, 0, ne, self.eps);
                rec.barrier();
            }
            let mut blk_count = 0u32;

            // Prelude: 0..core_start
            for il in 0..self.core_start {
                self.record_layer_gpu(&mut rec, gp, il, il, pos, tau, &mut blk_count, None)?;
            }
            // Save prelude state
            rec.copy(&gp.cur, 0, &gp.prelude_cur, 0, ne);
            rec.barrier();
            let prelude_blk_count = blk_count;

            // Looped core: n_passes over core_start..core_end
            for pass in 0..self.n_passes {
                let mut bank_count = 0u32;
                if pass > 0 {
                    let bank_start = prelude_blk_count + 1;
                    bank_count = blk_count.saturating_sub(bank_start);
                    if bank_count > 0 {
                        rec.copy(&gp.blocks_norm, (bank_start * ne) as u64, &gp.bank_norm, 0, bank_count * ne);
                    }
                    rec.copy(&gp.cur, 0, &gp.bank_out, 0, ne);
                    if let Some(h) = self.head.as_ref().filter(|_| !self.one_of_slots) {
                        h.tap(&mut rec, pass - 1, &gp.cur, 1);
                    }
                    rec.barrier();
                    rec.copy(&gp.prelude_cur, 0, &gp.cur, 0, ne);
                    rec.barrier();
                    blk_count = prelude_blk_count;
                }
                for ip in self.core_start..self.core_end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start)
                    };
                    if pass == 0 {
                        self.record_layer_gpu(&mut rec, gp, il, ip, pos, tau, &mut blk_count, None)?;
                    } else {
                        let li = ip - self.core_start;
                        rec.inkling_mix(
                            &gp.bank_norm,
                            &gp.bank_out,
                            &gp.loops[li].msg_query,
                            &gp.msgs_buf,
                            ne,
                            0,
                            bank_count,
                            4,
                        );
                        rec.barrier();
                        self.record_layer_gpu(&mut rec, gp, il, ip, pos, tau, &mut blk_count, Some(li))?;
                    }
                }
            }

            // Postlude: core_end..n_phys
            if let Some(h) = self.head.as_ref().filter(|_| !self.one_of_slots) {
                h.tap(&mut rec, self.n_passes - 1, &gp.cur, 1);
                rec.barrier();
            }
            for il in self.core_end..self.n_phys {
                self.record_layer_gpu(&mut rec, gp, il, il, pos, tau, &mut blk_count, None)?;
            }

            // Output mix + norm + lm_head
            if out.logits || out.hidden || (self.head.is_some() && !self.one_of_slots) {
                rec.inkling_mix(&gp.blocks_norm, &gp.cur, &gp.output_res_query, &gp.o_proj, ne, 0, blk_count, 1);
                rec.barrier();
                rec.rms_norm(&gp.o_proj, 0, &gp.output_norm, 0, &gp.hidden_buf, 0, ne, self.eps);
                rec.barrier();
                if let Some(h) = self.head.as_mut().filter(|_| !self.one_of_slots) {
                    h.record_context(&mut rec, &gp.hidden_buf, pos, 1);
                }
            }
            if out.logits {
                if let Some(pk) = &gp.packed {
                    pk.logits(&mut rec, None, &gp.hidden_buf, 1, &gp.logits_buf, 0);
                } else {
                    let (bo, wto) = self.output_w.gpu.as_ref().unwrap();
                    rec.qmv(*wto, bo, 0, &gp.hidden_buf, 0, &gp.logits_buf, 0, ne, self.output_w.m as u32);
                    rec.barrier();
                }
            }
            if argmax {
                rec.argmax(&gp.logits_buf, 0, &gp.argmax_buf, self.n_vocab_unpadded as u32);
                rec.barrier();
                let mut idx = [0u32; 1];
                let n_slot = self.n_phys + (self.n_passes - 1) * (self.core_end - self.core_start);
                let mut ids = vec![0u32; self.expert_trace.as_ref().map_or(0, |_| n_slot * self.n_expert_used)];
                if let Some(tr) = &self.expert_trace {
                    rec.finish_and_read(&mut [
                        (&gp.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx)),
                        (&tr.buf, 0, bytemuck::cast_slice_mut(&mut ids)),
                    ])
                } else {
                    rec.finish_and_read(&mut [(&gp.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx))])
                }
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                let info = (self.n_phys, self.core_start, self.core_end, self.n_passes);
                if let Some(tr) = self.expert_trace.as_mut() {
                    tr.write(&ids, n_slot, self.n_expert_used, info);
                }
                return Ok(Some(idx[0]));
            }
            // Hidden state and logits are read back inside the same submit, straight into the
            // executor's buffers (no per-token allocation).
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(2);
            if out.hidden {
                reads.push((&gp.hidden_buf, 0, bytemuck::cast_slice_mut(&mut self.hidden)));
            }
            if out.logits {
                reads.push((
                    &gp.logits_buf,
                    0,
                    bytemuck::cast_slice_mut(&mut self.logits[..self.n_vocab_unpadded]),
                ));
            }
            let n_slot = self.n_phys + (self.n_passes - 1) * (self.core_end - self.core_start);
            let mut ids = vec![0u32; self.expert_trace.as_ref().map_or(0, |_| n_slot * self.n_expert_used)];
            if let Some(tr) = &self.expert_trace {
                reads.push((&tr.buf, 0, bytemuck::cast_slice_mut(&mut ids)));
            }
            rec.finish_and_read(&mut reads).map_err(|e| EngineError::Backend(e.to_string()))?;
            let info = (self.n_phys, self.core_start, self.core_end, self.n_passes);
            if let Some(tr) = self.expert_trace.as_mut() {
                tr.write(&ids, n_slot, self.n_expert_used, info);
            }
            if out.logits && self.softcap > 0.0 {
                let sc = self.softcap;
                for v in &mut self.logits[..self.n_vocab_unpadded] {
                    *v = sc * (*v / sc).tanh();
                }
            }
            return Ok(None);
        }

        let mut cur = if token {
            rms_norm_weighted(emb, &self.tok_norm, self.eps)
        } else {
            emb.to_vec()
        };

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        // Prelude: 0..core_start
        for il in 0..self.core_start {
            cur = self.run_layer(il, il, pos, tau, cur, &mut blocks, None, None)?;
        }

        // Looped core: n_passes over core_start..core_end
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..self.n_passes {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();
            if pass > 0 {
                bank.extend_from_slice(&blocks[prelude_blocks.len() + 1..]);
                bank_out = cur;
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for ip in self.core_start..self.core_end {
                let il = if pass == 0 {
                    ip
                } else {
                    self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start)
                };
                if pass == 0 {
                    cur = self.run_layer(il, ip, pos, tau, cur, &mut blocks, None, None)?;
                } else {
                    let li = ip - self.core_start;
                    let msgs = mix_depth(&bank, &bank_out, &self.loop_layers[li].msg_query, self.n_embd, 4);
                    cur = self.run_layer(il, ip, pos, tau, cur, &mut blocks, Some(&msgs), Some(li))?;
                }
            }
        }

        // Postlude: core_end..n_phys
        for il in self.core_end..self.n_phys {
            cur = self.run_layer(il, il, pos, tau, cur, &mut blocks, None, None)?;
        }

        // Output mix + norm
        cur = mix_depth(&blocks, &cur, &self.output_res_query, self.n_embd, 1).pop().unwrap();
        cur = rms_norm_weighted(&cur, &self.output_norm, self.eps);
        if out.hidden {
            self.hidden.copy_from_slice(&cur);
        }
        if out.logits {
            let full = match &self.packed {
                Some(p) => p.logits(&self.gguf, &cur)?,
                None => self.matvec(&self.output_w, &cur)?,
            };
            for i in 0..self.n_vocab_unpadded {
                let v = full[i];
                self.logits[i] = if self.softcap > 0.0 {
                    self.softcap * (v / self.softcap).tanh()
                } else {
                    v
                };
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checked drafts give the logits of single steps, also after going back to any of them.
    #[test]
    #[ignore = "manual: needs OCAK_TEST_INKLING, a model whose experts fit in VRAM"]
    fn drafts_match_single_steps_bitwise() {
        let g = Arc::new(GgufFile::open(std::env::var("OCAK_TEST_INKLING").unwrap()).unwrap());
        let mut e = InklingExec::new(g, true, 4096, 0).unwrap();
        assert_eq!(e.reserve_verify_state(INK_DRAFTS), INK_DRAFTS);
        let out = Out {
            logits: true,
            hidden: false,
        };
        let ids: Vec<u32> = (0..620u32).map(|i| 1000 + i * 7919 % 50000).collect();
        let (prompt, next) = ids.split_at(600);
        e.reset_recurrent().unwrap();
        e.forward_batch(prompt, 0, &[], out).unwrap();
        let start = e.export_linear_state().unwrap().unwrap();
        let mut steps = Vec::new();
        for (i, &t) in next.iter().enumerate() {
            e.forward(t, 600 + i, &[], out).unwrap();
            steps.push(e.logits().to_vec());
        }
        for n in 1..=INK_DRAFTS + 1 {
            for keep in 0..n {
                assert!(e.import_linear_state(&start).unwrap());
                let mut toks = next[..n].to_vec();
                toks[keep + 1..].fill(1234);
                let (rows, _) = e.forward_verify_logits(&toks, 600, &[]).unwrap().unwrap();
                assert!(rows[..=keep] == steps[..=keep], "{n} tokens");
                e.restore_recurrent_to(keep).unwrap();
                e.forward(next[keep + 1], 601 + keep, &[], out).unwrap();
                assert!(e.logits() == steps[keep + 1], "{n} tokens, back to {keep}");
            }
        }
    }

    /// Several sequences stepped together, with a prompt evaluated in between, a slot that grows, and one parked and
    /// brought back, give the logits of each one alone.
    #[test]
    #[ignore = "manual: needs OCAK_TEST_INKLING"]
    fn slots_match_single_sequences_bitwise() {
        let g = Arc::new(GgufFile::open(std::env::var("OCAK_TEST_INKLING").unwrap()).unwrap());
        // Layers with their experts in host memory: five sequences need about 2 GB of VRAM.
        let n_cpu_moe = std::env::var("OCAK_TEST_INKLING_CPU_MOE").map_or(0, |v| v.parse().unwrap());
        let mut e = InklingExec::new(g, true, 8192, n_cpu_moe).unwrap();
        assert!(e.supports_hybrid_slots());
        let out = Out {
            logits: true,
            hidden: false,
        };
        const STEPS: usize = 12;
        // Past the first window, with a ring that wrapped, over the first capacity of a slot, and short.
        let lens = [700usize, 5000, 4090, 3, 1020];
        let text = |s: usize, n: usize| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7919 + s as u32 * 331) % 50000).collect() };
        let seqs: Vec<Vec<u32>> = lens.iter().enumerate().map(|(s, &n)| text(s, n + STEPS)).collect();
        let mut want = Vec::new();
        for (s, (t, &n)) in seqs.iter().zip(&lens).enumerate() {
            e.reset_recurrent().unwrap();
            // The last one is evaluated in two parts below: other batches can round differently.
            let first = if s == 4 { 600 } else { 0 };
            if first > 0 {
                e.forward_batch(&t[..first], 0, &[], out).unwrap();
            }
            e.forward_batch(&t[first..n], first, &[], out).unwrap();
            let mut rows = vec![e.logits().to_vec()];
            for i in n..n + STEPS {
                e.forward(t[i], i, &[], out).unwrap();
                rows.push(e.logits().to_vec());
            }
            want.push(rows);
        }
        let step = |s: usize, i: usize| SlotStep {
            token: seqs[s][lens[s] + i],
            pos: lens[s] + i,
            page_table: &[],
            rec_slot: s,
            rope_delta: 0,
            swa_lease: 0,
        };
        let open = |e: &mut InklingExec, s: usize| {
            assert!(e.slot_state_alloc(s).unwrap());
            e.reset_recurrent().unwrap();
            e.forward_batch(&seqs[s][..lens[s]], 0, &[], out).unwrap();
            assert!(e.logits() == want[s][0], "prompt {s}");
            e.slot_state_save(s).unwrap();
        };
        for s in 0..4 {
            open(&mut e, s);
        }
        let check = |e: &mut InklingExec, at: &[(usize, usize)]| {
            let steps: Vec<SlotStep> = at.iter().map(|&(s, i)| step(s, i)).collect();
            let rows = e.forward_multi_slot(&steps).unwrap().unwrap();
            for (r, &(s, i)) in rows.iter().zip(at) {
                assert!(*r == want[s][i + 1], "sequence {s}, step {i} of {at:?}");
            }
        };
        for i in 0..4 {
            check(&mut e, &[(0, i), (1, i), (2, i), (3, i)]);
        }
        // A prompt in the working buffers between two steps of the others.
        assert!(e.slot_state_alloc(4).unwrap());
        e.reset_recurrent().unwrap();
        e.forward_batch(&seqs[4][..600], 0, &[], out).unwrap();
        check(&mut e, &[(2, 4), (0, 4)]);
        check(&mut e, &[(1, 4)]);
        e.forward_batch(&seqs[4][600..lens[4]], 600, &[], out).unwrap();
        e.slot_state_save(4).unwrap();
        for i in 0..3 {
            check(&mut e, &[(4, i), (3, 4 + i), (1, 5 + i), (2, 5 + i), (0, 5 + i)]);
        }
        // Parked in host memory, its buffers used by another, and back.
        e.slot_state_load(1).unwrap();
        assert!(e.park_sequence(0, lens[1] + 8).unwrap());
        e.slot_state_save(1).unwrap();
        e.slot_state_free(1);
        open(&mut e, 1);
        assert!(e.unpark_sequence(0).unwrap());
        for i in 8..STEPS {
            e.forward(seqs[1][lens[1] + i], lens[1] + i, &[], out).unwrap();
            assert!(e.logits() == want[1][i + 1], "after parking, step {i}");
        }
    }
}

#[cfg(test)]
mod order_tests {
    use super::layers_after;

    #[test]
    fn layers_to_read_ahead_follow_the_loop() {
        // Layers 0 1 | 2 3 | 4 5, the core three times: passes 2 3, 6 7, 8 9.
        let after = |il| layers_after(il, (2, 4), 6, 3).collect::<Vec<_>>();
        assert_eq!(after(0), [1, 2, 3, 2, 3, 2, 3, 4, 5]);
        assert_eq!(after(3), [2, 3, 2, 3, 4, 5]);
        assert_eq!(after(6), [3, 2, 3, 4, 5]);
        assert_eq!(after(9), [4, 5]);
        assert_eq!(after(4), [5]);
        assert!(after(5).is_empty());
    }
}
