//! Native hybrid GPU+CPU executor for `inkling2_loop` (`Inkling-2-Mini`, 26.4B looped MoE):
//! - 24 physical layers with middle 12 (`[6..18)`) looped 3x (48 logical layer visits & cache slots)
//! - Depth-wise Attention Residuals (`mix` over block outputs) + cross-pass loop controllers (`gain`/`forget`)
//! - Causal `ShortConv` on K, V, attn_out, ffn_out (with dynamic per-head taps on full-attention layers)
//! - Relative-position bias + per-query attention sinks + Q/K/R L2 clipping + log-scaled full attention
//! - 128-expert / 8-active MoE with `NVFP4` weights, per-expert `.scale`, sigmoid routing + `SITU` activation
//! - Hybrid VRAM+RAM MoE: dense/attention/loop/output + `gpu_moe` expert layers on Vulkan, rest zero-copy `mmap` CPU.

use crate::exec::{EngineError, Executor, Out};
use ocak_gguf::{quant::dequantize_row, GgmlType, GgufFile};
use ocak_vk::{Buffer, VkContext, WType};
use rayon::prelude::*;
use std::sync::Arc;

struct Mat2D {
    name: String,
    ty: GgmlType,
    k: usize,
    m: usize,
    gpu: Option<(Buffer, WType)>,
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
    /// LRU cache of some of this layer's experts in VRAM (decode reads these instead of host memory).
    cache: Option<ExpertCache>,
}

/// VRAM cache of `slots` experts of one layer: gate-up and down slices stacked by slot, plus the LRU state
/// that `moe_cache_resolve` maintains on the GPU.
struct ExpertCache {
    gu: Buffer,
    dn: Buffer,
    state: Buffer,
    slots: u32,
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
    slot_kv_offsets: Vec<u32>,
    slot_caps: Vec<u32>,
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
    // Persistent slot states (KV + ShortConv histories)
    k_cache: Buffer,
    v_cache: Buffer,
    k_hist: Buffer,
    v_hist: Buffer,
    attn_post_hist: Buffer,
    ffn_post_hist: Buffer,
    kv_dim: usize,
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
    gpu_pipe: Option<InklingGpuState>,
    /// Batched-prefill buffers, allocated on first use (None if allocation failed).
    batch: Option<InklingBatch>,
    batch_tried: bool,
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
    })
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
        let output_w = load_mat(&g, vk.as_ref(), "output.weight", vk.is_some())?;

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

            let wq = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_q.weight"), vk.is_some())?;
            let wk = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_k.weight"), vk.is_some())?;
            let wv = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_v.weight"), vk.is_some())?;
            let wo = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_output.weight"), vk.is_some())?;
            let wqkv_gate = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_gate.weight"), vk.is_some())?;
            let attn_q_clip = load_f32_vec(&g, &format!("blk.{i}.attn_q_clip.weight"))?;
            let attn_sink_proj = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_sink_proj.weight"), vk.is_some())?;
            let attn_rel = load_mat(&g, vk.as_ref(), &format!("blk.{i}.attn_rel.weight"), vk.is_some())?;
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
            let t_gu = g
                .tensor(&gu_name)
                .ok_or_else(|| EngineError::Unsupported(format!("missing {gu_name}")))?;
            let t_dn = g
                .tensor(&dn_name)
                .ok_or_else(|| EngineError::Unsupported(format!("missing {dn_name}")))?;
            let gu_stride = t_gu.ty.row_bytes(n_embd).unwrap() * (2 * n_ff_exp);
            let dn_stride = t_dn.ty.row_bytes(n_ff_exp).unwrap() * n_embd;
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
                    gu_ty: t_gu.ty,
                    dn_ty: t_dn.ty,
                    gu_stride,
                    dn_stride,
                    gu_scale,
                    dn_scale,
                    gpu_gu: None,
                    gpu_dn: None,
                    gtt: false,
                    cache: None,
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
        let mut vram_moe_placed = 0usize;
        for &i in &moe_order {
            let ex = &mut phys[i].exps;
            let t_gu = g.tensor(&ex.gu_name).unwrap();
            let t_dn = g.tensor(&ex.dn_name).unwrap();
            let put_vram = vram_moe_placed < resident_layers;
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
                        } else if let (Ok(b_gu), Ok(b_dn)) = (
                            c.create_gtt_buffer_from_slice(g.tensor_data(t_gu)),
                            c.create_gtt_buffer_from_slice(g.tensor_data(t_dn)),
                        ) {
                            gpu_moe_count += 1;
                            ex.gtt = true;
                            (Some((b_gu, wt_gu)), Some((b_dn, wt_dn)))
                        } else {
                            cpu_moe_count += 1;
                            (None, None)
                        }
                    } else if let (Ok(b_gu), Ok(b_dn)) = (
                        c.create_gtt_buffer_from_slice(g.tensor_data(t_gu)),
                        c.create_gtt_buffer_from_slice(g.tensor_data(t_dn)),
                    ) {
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
            if let (true, Some(c), Some((b_gu, _)), Some((b_dn, _))) = (ex.gtt && cache_slots > 0, vk.as_ref(), &ex.gpu_gu, &ex.gpu_dn) {
                let _ = (b_gu, b_dn);
                if ex.gu_stride % 16 == 0 && ex.dn_stride % 16 == 0 {
                    let n = cache_slots;
                    let st_words = 1 + n_expert + 2 * n + 2;
                    if let (Ok(gu), Ok(dn), Ok(state)) = (
                        c.create_device_buffer((n * ex.gu_stride) as u64),
                        c.create_device_buffer((n * ex.dn_stride) as u64),
                        c.create_device_buffer((st_words * 4) as u64),
                    ) {
                        c.upload(&state, 0, &vec![0u8; st_words * 4])
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                        ex.cache = Some(ExpertCache {
                            gu,
                            dn,
                            state,
                            slots: n as u32,
                        });
                    }
                }
            }
        }
        if cache_slots > 0 {
            let cached = phys.iter().filter(|p| p.exps.cache.is_some()).count();
            eprintln!(
                "ocak: inkling expert cache: {cached} layers with {cache_slots} of {n_expert} experts in VRAM, {resident_layers} layers fully resident"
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
            if cpu_moe_count == 0 && output_w.gpu.is_some() {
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
                let mut slot_kv_offsets = Vec::with_capacity(n_slot);
                let mut slot_caps = Vec::with_capacity(n_slot);
                let mut total_kv_u32 = 0usize;
                for il in 0..n_slot {
                    let ip = if il < n_phys {
                        il
                    } else {
                        core_start + (il - n_phys) % (core_end - core_start)
                    };
                    // A batched prefill chunk writes pb keys before attending, so the SWA ring
                    // must hold the window plus a full chunk.
                    let cap = if phys[ip].is_swa { max_ctx.min(n_swa + 16 + pb) } else { max_ctx };
                    slot_kv_offsets.push(total_kv_u32 as u32);
                    slot_caps.push(cap as u32);
                    total_kv_u32 += cap * (kv_dim / 2);
                }
                let mk = |n: usize| {
                    c.create_device_buffer((n * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))
                };
                let k_hist = mk(n_slot * kv_dim * (n_conv - 1))?;
                let v_hist = mk(n_slot * kv_dim * (n_conv - 1))?;
                let attn_post_hist = mk(n_slot * n_embd * (n_conv - 1))?;
                let ffn_post_hist = mk(n_slot * n_embd * (n_conv - 1))?;
                c.zero_buffer(&k_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
                c.zero_buffer(&v_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
                c.zero_buffer(&attn_post_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
                c.zero_buffer(&ffn_post_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
                let rank = g_loops.first().map(|l| l.ctrl_down[0].3 as usize).unwrap_or(64);
                let n_head_max = phys[0].n_head;
                Some(InklingGpuState {
                    phys: g_phys,
                    loops: g_loops,
                    slot_kv_offsets,
                    slot_caps,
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
                    k_cache: mk(total_kv_u32)?,
                    v_cache: mk(total_kv_u32)?,
                    k_hist,
                    v_hist,
                    attn_post_hist,
                    ffn_post_hist,
                    kv_dim,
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
            gpu_pipe,
            batch: None,
            batch_tried: false,
            pb,
            hidden: vec![0f32; n_embd],
            logits: vec![0f32; n_vocab_unpadded],
        })
    }

    fn matvec(&self, m: &Mat2D, x: &[f32]) -> Result<Vec<f32>, EngineError> {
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

        if let (Some(c), Some((b_gu, wt_gu)), Some((b_dn, wt_dn)), Some(bx), Some(bgu), Some(bmid), Some(by), Some(bsum)) = (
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
                for j in 0..n_ff {
                    let g = gu_buf[j] * gs;
                    let u = gu_buf[n_ff + j] * gs;
                    let act = beta * (g / beta).tanh() * (1.0 / (1.0 + (-g).exp()));
                    let lin = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
                    mid[j] = act * lin;
                }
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
    ) {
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
        let (bq, wtq) = p.wq.gpu.as_ref().unwrap();
        let (bk, wtk) = p.wk.gpu.as_ref().unwrap();
        let (bv, wtv) = p.wv.gpu.as_ref().unwrap();
        let (br, wtr) = p.attn_rel.gpu.as_ref().unwrap();
        let (bs, wts) = p.attn_sink_proj.gpu.as_ref().unwrap();
        let (bg, wtg) = p.wqkv_gate.gpu.as_ref().unwrap();
        rec.qmv(*wtq, bq, 0, &gp.in_norm_buf, 0, &gp.proj_buf, o_q, ne, p.wq.m as u32);
        rec.qmv(*wtk, bk, 0, &gp.in_norm_buf, ne as u64, &gp.proj_buf, o_k, ne, p.wk.m as u32);
        rec.qmv(*wtv, bv, 0, &gp.in_norm_buf, (2 * ne) as u64, &gp.proj_buf, o_v, ne, p.wv.m as u32);
        rec.qmv(*wtr, br, 0, &gp.in_norm_buf, 0, &gp.proj_buf, o_r, ne, p.attn_rel.m as u32);
        rec.qmv(*wts, bs, 0, &gp.in_norm_buf, 0, &gp.proj_buf, o_s, ne, p.attn_sink_proj.m as u32);
        rec.qmv(*wtg, bg, 0, &gp.in_norm_buf, 0, &gp.proj_buf, o_g, ne, p.wqkv_gate.m as u32);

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

        // 5. ShortConv on K and V (both in parallel!)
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
            &gp.k_hist,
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
            &gp.v_hist,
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
            &gp.k_cache,
            &gp.v_cache,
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
            gp.slot_caps[il],
            pos as u32,
            gp.slot_kv_offsets[il],
            self.qk_clip,
            self.rel_clip,
            tau,
            self.eps,
        );
        rec.barrier();

        // 7. wo + attn_post_conv -> cur
        let (bwo, wtwo) = p.wo.gpu.as_ref().unwrap();
        rec.qmv(*wtwo, bwo, 0, &gp.attn_cat, 0, &gp.o_proj, 0, p.wo.k as u32, ne);
        rec.barrier();
        let post_hist_off = (il as u32 * ne * nh_hist) as u64;
        rec.inkling_conv(
            &gp.o_proj,
            0,
            &gph.attn_post_conv,
            &gp.dummy_dyn,
            0,
            &gp.attn_post_hist,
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
        let (b_gu, wt_gu) = p.exps.gpu_gu.as_ref().unwrap();
        let (b_dn, wt_dn) = p.exps.gpu_dn.as_ref().unwrap();
        // With an expert cache the matmuls read the VRAM copies through slot ids; scales and weights below keep
        // using the real expert ids.
        let (b_gu, b_dn, mm_ids) = match &p.exps.cache {
            Some(cache) => {
                rec.moe_cache_resolve(
                    &gp.top_ids,
                    &cache.state,
                    &gp.cache_slot_ids,
                    &gp.cache_misses,
                    n_used,
                    self.n_expert as u32,
                    cache.slots,
                );
                rec.barrier();
                rec.moe_cache_fill(
                    &gp.cache_misses,
                    b_gu,
                    &cache.gu,
                    b_dn,
                    &cache.dn,
                    (p.exps.gu_stride / 16) as u32,
                    (p.exps.dn_stride / 16) as u32,
                    n_used,
                );
                rec.barrier();
                (&cache.gu, &cache.dn, &gp.cache_slot_ids)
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
        rec.add_scaled_exp_id_batch(&gp.moe_out, &gp.moe_tmp, &gp.top_w, &gp.top_ids, &gph.dn_scale, ne, 0, n_used, true);
        rec.barrier();

        // 11. FFN post ShortConv + residual add -> cur
        rec.inkling_conv(
            &gp.moe_out,
            0,
            &gph.ffn_post_conv,
            &gp.dummy_dyn,
            0,
            &gp.ffn_post_hist,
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
    }
}

/// Floats per token across the `InklingBatch` buffers (ctrl rank bounded by 256).
fn batch_floats_per_token(phys: &[PhysLayer], ne: usize, kv_dim: usize, head_dim: usize, n_expert: usize, nu: usize, n_ff: usize) -> usize {
    let n_head_max = phys.iter().map(|p| p.n_head).max().unwrap_or(1);
    let proj_max = phys.iter().map(proj_total).max().unwrap_or(1);
    ne * 68 + 3 * 256 + proj_max + 2 * kv_dim + n_head_max * head_dim + 2 * n_expert + 2 * nu + nu * 3 * n_ff + nu * ne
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
                stage: None,
            })
        })();
        let Some(mut bb) = bufs else {
            eprintln!("ocak: inkling batched prefill buffers unavailable; using per-token prefill");
            return false;
        };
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
            } else {
                eprintln!("ocak: no VRAM for inkling expert staging; GTT experts are read over PCIe during prefill");
            }
        }
        self.batch = Some(bb);
        true
    }

    /// Record one layer pass for `nb` tokens at positions pos0.. (batched mirror of record_layer_gpu).
    fn record_layer_gpu_batch(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        gp: &InklingGpuState,
        bb: &InklingBatch,
        il: usize,
        ip: usize,
        pos0: usize,
        nb: usize,
        blk_count: &mut u32,
        loop_idx: Option<usize>,
    ) {
        let p = &self.phys[ip];
        let gph = &gp.phys[ip];
        let ne = self.n_embd as u32;
        let hd = self.head_dim as u32;
        let kv_dim = gp.kv_dim as u32;
        let nh_hist = (self.n_conv - 1) as u32;
        let pb = self.pb as u32;
        let b = nb as u32;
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
        let (bq, wtq) = p.wq.gpu.as_ref().unwrap();
        let (bk, wtk) = p.wk.gpu.as_ref().unwrap();
        let (bv, wtv) = p.wv.gpu.as_ref().unwrap();
        let (br, wtr) = p.attn_rel.gpu.as_ref().unwrap();
        let (bs, wts) = p.attn_sink_proj.gpu.as_ref().unwrap();
        let (bg, wtg) = p.wqkv_gate.gpu.as_ref().unwrap();
        rec.qmm(*wtq, bq, 0, &bb.in_norm, 0, &bb.proj, o_q, ne, p.wq.m as u32, b);
        rec.qmm(*wtk, bk, 0, &bb.in_norm, part, &bb.proj, o_k, ne, p.wk.m as u32, b);
        rec.qmm(*wtv, bv, 0, &bb.in_norm, 2 * part, &bb.proj, o_v, ne, p.wv.m as u32, b);
        rec.qmm(*wtr, br, 0, &bb.in_norm, 0, &bb.proj, o_r, ne, p.attn_rel.m as u32, b);
        rec.qmm(*wts, bs, 0, &bb.in_norm, 0, &bb.proj, o_s, ne, p.attn_sink_proj.m as u32, b);
        rec.qmm(*wtg, bg, 0, &bb.in_norm, 0, &bb.proj, o_g, ne, p.wqkv_gate.m as u32, b);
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
        rec.inkling_conv_batch(
            &bb.proj,
            o_k,
            p.wk.m as u32,
            &gph.attn_k_conv,
            kdb,
            kdo,
            kds,
            &gp.k_hist,
            kv_hist_off,
            &bb.k_conv,
            0,
            kv_dim,
            kv_dim,
            nconv,
            has_dyn,
            hd,
            b,
        );
        rec.inkling_conv_batch(
            &bb.proj,
            o_v,
            p.wv.m as u32,
            &gph.attn_v_conv,
            vdb,
            vdo,
            vds,
            &gp.v_hist,
            kv_hist_off,
            &bb.v_conv,
            0,
            kv_dim,
            kv_dim,
            nconv,
            has_dyn,
            hd,
            b,
        );
        rec.barrier();

        // 6. Store K/V for the whole batch, then attend
        let cap = gp.slot_caps[il];
        let kv_off = gp.slot_kv_offsets[il];
        rec.inkling_kv_store(
            &bb.k_conv,
            0,
            &bb.v_conv,
            0,
            &gp.k_cache,
            &gp.v_cache,
            kv_dim,
            p.n_head_kv as u32,
            hd,
            p.is_swa,
            cap,
            pos0 as u32,
            kv_off,
            self.qk_clip,
            self.eps,
            b,
        );
        rec.barrier();
        rec.inkling_attn_batch(
            &bb.proj,
            &bb.proj,
            &bb.proj,
            &bb.proj,
            &gph.attn_q_clip,
            &gph.attn_rel_clip,
            &gph.attn_rel_bias,
            &gp.k_cache,
            &gp.v_cache,
            &bb.attn_cat,
            (o_q as u32, p.wq.m as u32),
            (o_r as u32, p.attn_rel.m as u32),
            (o_s as u32, p.attn_sink_proj.m as u32),
            (o_g as u32, p.wqkv_gate.m as u32),
            p.n_head as u32,
            p.n_head_kv as u32,
            hd,
            self.n_rel as u32,
            p.n_extent as u32,
            self.n_swa as u32,
            p.is_swa,
            cap,
            pos0 as u32,
            kv_off,
            self.qk_clip,
            self.rel_clip,
            self.log_scale_alpha,
            self.log_scale_floor,
            b,
        );
        rec.barrier();

        // 7. wo + attn_post_conv -> cur
        let (bwo, wtwo) = p.wo.gpu.as_ref().unwrap();
        rec.qmm(*wtwo, bwo, 0, &bb.attn_cat, 0, &bb.o_proj, 0, p.wo.k as u32, ne, b);
        rec.barrier();
        let post_hist_off = (il as u32 * ne * nh_hist) as u64;
        rec.inkling_conv_batch(
            &bb.o_proj,
            0,
            ne,
            &gph.attn_post_conv,
            &gp.dummy_dyn,
            0,
            0,
            &gp.attn_post_hist,
            post_hist_off,
            &bb.cur,
            0,
            ne,
            ne,
            nconv,
            false,
            1,
            b,
        );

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
        let (b_gu, wt_gu) = p.exps.gpu_gu.as_ref().unwrap();
        let (b_dn, wt_dn) = p.exps.gpu_dn.as_ref().unwrap();
        let (gu_buf, dn_buf) = match &bb.stage {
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
        rec.barrier();
        rec.moe_group(&bb.top_ids, &bb.moe_list, b * nu, n_exp, b);
        rec.barrier();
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
        rec.add_scaled_exp_id_tokens(&bb.moe_out, &bb.moe_tmp, &bb.top_w, &bb.top_ids, &gph.dn_scale, ne, 0, nu, true, b);
        rec.barrier();

        // 11. FFN post ShortConv + residual add -> cur
        rec.inkling_conv_batch(
            &bb.moe_out,
            0,
            ne,
            &gph.ffn_post_conv,
            &gp.dummy_dyn,
            0,
            0,
            &gp.ffn_post_hist,
            post_hist_off,
            &bb.cur,
            0,
            ne,
            ne,
            nconv,
            false,
            1,
            b,
        );
        rec.barrier();
        rec.add(&bb.cur, 0, &bb.ffn_inp, 0, n);
        rec.barrier();
    }

    /// Batched GPU prefill of up to `pb` tokens at positions pos0..
    fn forward_batch_gpu(&mut self, chunk: &[u32], pos0: usize, out: Out) -> Result<(), EngineError> {
        let nb = chunk.len();
        let ne = self.n_embd;
        let te = self.gguf.tensor(&self.tok_embd_name).unwrap();
        let rb = self.tok_embd_ty.row_bytes(ne).unwrap();
        let data = self.gguf.tensor_data(te);
        let mut emb = vec![0f32; nb * ne];
        for (t, &tok) in chunk.iter().enumerate() {
            let row = &data[tok as usize * rb..(tok as usize + 1) * rb];
            dequantize_row(self.tok_embd_ty, row, &mut emb[t * ne..(t + 1) * ne], ne);
        }
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let (Some(c), Some(gp), Some(bb)) = (&self.vk, &self.gpu_pipe, &self.batch) else {
            return Err(EngineError::Backend("inkling batched prefill unavailable".into()));
        };
        let ne32 = ne as u32;
        let b = nb as u32;
        let part = (self.pb * ne) as u64;
        let n = b * ne32;
        c.upload(&bb.cur, 0, bytemuck::cast_slice(&emb)).map_err(be)?;
        let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);
        rec.rms_norm_batch(&bb.cur, 0, &gp.tok_norm, 0, &bb.cur, 0, ne32, self.eps, b);
        rec.barrier();
        let mut blk_count = 0u32;
        let mut passes_recorded = 0usize;
        macro_rules! layer {
            ($il:expr, $ip:expr, $loop_idx:expr) => {{
                self.record_layer_gpu_batch(&mut rec, gp, bb, $il, $ip, pos0, nb, &mut blk_count, $loop_idx);
                passes_recorded += 1;
                if passes_recorded >= self.pacer.layers(nb, pos0 + nb) {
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
        for il in self.core_end..self.n_phys {
            layer!(il, il, None);
        }
        if out.logits || out.hidden {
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
            let (bo, wto) = self.output_w.gpu.as_ref().unwrap();
            rec.qmv(*wto, bo, 0, &gp.hidden_buf, 0, &gp.logits_buf, 0, ne32, self.output_w.m as u32);
            rec.barrier();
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
        Ok(())
    }
}

impl Executor for InklingExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let c = self.vk.as_ref()?;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for ca in self.phys.iter().filter_map(|p| p.exps.cache.as_ref()) {
            let bytes = (ca.gu.size() + ca.dn.size()) / ca.slots.max(1) as u64;
            t.add(crate::expert_cache::read_counters(c, &ca.state, self.n_expert, ca.slots), bytes);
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
                self.forward_batch_gpu(
                    chunk,
                    pos0 + off,
                    Out {
                        logits: is_last && out.logits,
                        hidden: is_last && out.hidden,
                    },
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

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for s in &mut self.slots {
            s.k_hist.fill(0.0);
            s.v_hist.fill(0.0);
            s.attn_post_hist.fill(0.0);
            s.ffn_post_hist.fill(0.0);
        }
        if let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) {
            c.zero_buffer(&gp.k_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
            c.zero_buffer(&gp.v_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
            c.zero_buffer(&gp.attn_post_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
            c.zero_buffer(&gp.ffn_post_hist).map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let mut out = Vec::new();
        if let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) {
            for b in [&gp.k_hist, &gp.v_hist, &gp.attn_post_hist, &gp.ffn_post_hist] {
                let at = out.len();
                out.resize(at + b.size() as usize, 0u8);
                c.download(b, 0, &mut out[at..]).map_err(be)?;
            }
        } else {
            for s in &self.slots {
                for h in [&s.k_hist, &s.v_hist, &s.attn_post_hist, &s.ffn_post_hist] {
                    out.extend_from_slice(bytemuck::cast_slice(h));
                }
            }
        }
        Ok(Some(out))
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        if let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) {
            let bufs = [&gp.k_hist, &gp.v_hist, &gp.attn_post_hist, &gp.ffn_post_hist];
            if data.len() != bufs.iter().map(|b| b.size() as usize).sum::<usize>() {
                return Ok(false);
            }
            let mut at = 0usize;
            for b in bufs {
                let n = b.size() as usize;
                c.upload(b, 0, &data[at..at + n]).map_err(be)?;
                at += n;
            }
            return Ok(true);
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
        if pos >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
        }
        let tau = 1.0 + self.log_scale_alpha * (((pos as f32 + 1.0) / self.log_scale_floor).max(1.0)).ln();
        self.print_expert_stats();

        // Token embedding
        let te = self.gguf.tensor(&self.tok_embd_name).unwrap();
        let rb = self.tok_embd_ty.row_bytes(self.n_embd).unwrap();
        let row = &self.gguf.tensor_data(te)[token as usize * rb..(token as usize + 1) * rb];
        let mut emb = vec![0f32; self.n_embd];
        dequantize_row(self.tok_embd_ty, row, &mut emb, self.n_embd);

        // Fast path: ENTIRE 48-layer looped forward pass in ONE SINGLE Vulkan vkQueueSubmit!
        if let (Some(c), Some(gp)) = (&self.vk, &self.gpu_pipe) {
            let ne = self.n_embd as u32;
            c.upload(&gp.cur, 0, bytemuck::cast_slice(&emb))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut rec = c.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_defer_barriers(true);
            rec.rms_norm(&gp.cur, 0, &gp.tok_norm, 0, &gp.cur, 0, ne, self.eps);
            rec.barrier();
            let mut blk_count = 0u32;

            // Prelude: 0..core_start
            for il in 0..self.core_start {
                self.record_layer_gpu(&mut rec, gp, il, il, pos, tau, &mut blk_count, None);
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
                        self.record_layer_gpu(&mut rec, gp, il, ip, pos, tau, &mut blk_count, None);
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
                        self.record_layer_gpu(&mut rec, gp, il, ip, pos, tau, &mut blk_count, Some(li));
                    }
                }
            }

            // Postlude: core_end..n_phys
            for il in self.core_end..self.n_phys {
                self.record_layer_gpu(&mut rec, gp, il, il, pos, tau, &mut blk_count, None);
            }

            // Output mix + norm + lm_head
            if out.logits || out.hidden {
                rec.inkling_mix(&gp.blocks_norm, &gp.cur, &gp.output_res_query, &gp.o_proj, ne, 0, blk_count, 1);
                rec.barrier();
                rec.rms_norm(&gp.o_proj, 0, &gp.output_norm, 0, &gp.hidden_buf, 0, ne, self.eps);
                rec.barrier();
            }
            if out.logits {
                let (bo, wto) = self.output_w.gpu.as_ref().unwrap();
                rec.qmv(*wto, bo, 0, &gp.hidden_buf, 0, &gp.logits_buf, 0, ne, self.output_w.m as u32);
                rec.barrier();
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

        let mut cur = rms_norm_weighted(&emb, &self.tok_norm, self.eps);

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
            let full = self.matvec(&self.output_w, &cur)?;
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
