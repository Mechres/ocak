use crate::canvas::{sample_row, self_conditioning, CanvasGuess, CanvasStep, SOFT_MIN};
use crate::config::{BothWays, LayerKind, ModelConfig, PrismHadamardConfig};
use crate::exec::{EngineError, Executor, Out};
use ocak_cpu::{gemm, gemm_is_exact, gemm_multi, gemv, gemv_multi, ops};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use std::sync::Arc;

enum CpuMixer {
    FullAttn {
        wq: TensorInfo,
        wk: TensorInfo,
        wv: TensorInfo,
        wo: TensorInfo,
        bq: Option<Vec<f32>>,
        bk: Option<Vec<f32>>,
        bv: Option<Vec<f32>>,
        bo: Option<Vec<f32>>,
        attn_sinks: Option<Vec<f32>>,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        gated_q: bool,
        n_head_kv: usize,
        head_dim: usize,
        n_head: usize,
        n_rot: usize,
        writes_kv: bool,
        kv_layer_idx: usize,
        sliding_window: usize,
        rope_base: f32,
        use_rope_factors: bool,
        head_gate_w: Option<TensorInfo>,
        attn_gate_w: Option<TensorInfo>,
    },
    ShortConv {
        in_proj: TensorInfo,
        out_proj: TensorInfo,
        conv_w: Vec<f32>,
        l_cache: usize,
        state: Vec<f32>,
    },
    DeltaNet {
        wqkv: TensorInfo,
        wgate: TensorInfo,
        walpha: TensorInfo,
        wbeta: TensorInfo,
        wout: TensorInfo,
        conv_w: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_norm: Vec<f32>,
        conv_state: Vec<f32>,
        ssm_state: Vec<f32>,
        n_k_heads: usize,
        n_v_heads: usize,
        state_dim: usize,
        k_conv: usize,
    },
}

/// Gemma 4 routed-experts branch: dense MLP (`gate`/`up`/`down` on `Layer`) + routed fused `gate_up` / `down` experts.
struct CpuG4Moe {
    exp_gu: TensorInfo,
    exp_down: TensorInfo,
    escale: Vec<f32>,
    router_w: Vec<f32>,
    pre2: Vec<f32>,
    post1: Vec<f32>,
    post2: Vec<f32>,
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_attn_norm: Option<Vec<f32>>,
    post_ffw_norm: Option<Vec<f32>>,
    /// Two-stream routers (weight, bias) before the attention and before the FFN (`TwoStreams`).
    routers: Option<[(Vec<f32>, Vec<f32>); 2]>,
    mixer: CpuMixer,
    /// Dense FFN matrices, or the stacked expert tensors (`[k, m, n_expert]`) of a routed-experts layer.
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    /// Router `[n_expert, n_embd]` of a routed-experts layer.
    router: Option<TensorInfo>,
    /// Optional router / expert biases (`gpt-oss`).
    gate_inp_b: Option<Vec<f32>>,
    gate_exps_b: Option<Vec<f32>>,
    up_exps_b: Option<Vec<f32>>,
    down_exps_b: Option<Vec<f32>>,
    /// Optional sigmoid router selection bias (`blk.{i}.exp_probs_b.bias`, MiniCPM5 MoE).
    exp_probs_b: Option<Vec<f32>>,
    /// Optional shared expert `[gate, up, down]` (`ffn_{gate,up,down}_shexp.weight`, MiniCPM5 / GLM-4 MoE / Qwen3.5 MoE).
    shexp: Option<[TensorInfo; 3]>,
    /// Optional scalar sigmoid gate for the shared expert (`ffn_gate_inp_shexp.weight`, Qwen3.5 MoE).
    shexp_gate_inp: Option<Vec<f32>>,
    /// Gemma 4 routed-experts metadata and weights.
    g4: Option<CpuG4Moe>,
    /// Gemma 4 per-layer input embedding branch.
    ple: Option<Ple>,
}

/// Gemma 4 per-layer embedding branch: `x += post_norm(proj(gelu(inp_gate(x)) * input))`.
struct Ple {
    inp_gate: TensorInfo,
    proj: TensorInfo,
    post_norm: Vec<f32>,
}

/// Rows whose logits `denoise` computes together.
const CANVAS_ROWS: usize = 16;

/// Self-conditioning of a canvas model.
struct CpuCanvas {
    pre_norm: Vec<f32>,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    /// The embedding each position expected in the last step.
    soft: Vec<f32>,
}

/// Reusable single-token decode scratch buffers so `run_layers` avoids per-token/per-layer heap allocations.
#[derive(Default)]
struct CpuScratch {
    xn: Vec<f32>,
    o: Vec<f32>,
    norm_tmp: Vec<f32>,
    gate_ff: Vec<f32>,
    up_ff: Vec<f32>,
    act_ff: Vec<f32>,
    q: Vec<f32>,
    qg: Vec<f32>,
    q_gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    qkv_raw: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    qkv_conv: Vec<f32>,
    dn_out: Vec<f32>,
    dn_norm: Vec<f32>,
}

/// Paged KV cache backing store for one layer of `CpuExec`: uses IEEE-754 F16 on x86_64 hosts with hardware F16C
/// (halving KV memory footprint and long-context memory bandwidth) unless `OCAK_CPU_KV_F32=1`.
enum CpuKv {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

impl CpuKv {
    fn new(len: usize) -> Self {
        let force_f32 = std::env::var("OCAK_CPU_KV_F32").is_ok_and(|v| v == "1");
        if !force_f32 && ops::kv_f16_fast_available() {
            Self::F16(vec![0u16; len])
        } else {
            Self::F32(vec![0f32; len])
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F16(v) => v.len() * 2,
            Self::F32(v) => v.len() * 4,
        }
    }

    fn resize(&mut self, new_len: usize) {
        match self {
            Self::F16(v) => v.resize(new_len, 0),
            Self::F32(v) => v.resize(new_len, 0.0),
        }
    }

    #[inline]
    fn write(&mut self, k: &[f32], v: &[f32], layer_off: usize, page_table: &[u32], pos: usize, kv_dim: usize) {
        match self {
            Self::F16(buf) => ops::kv_write_f16(k, v, buf, layer_off, page_table, pos, kv_dim),
            Self::F32(buf) => ops::kv_write(k, v, buf, layer_off, page_table, pos, kv_dim),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &[f32],
        layer_off: usize,
        page_table: &[u32],
        out: &mut [f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos: usize,
        vis_end: usize,
        sliding_window: usize,
        softcap: f32,
        sinks: Option<&[f32]>,
    ) {
        match self {
            Self::F16(buf) => ops::attention_swa_cap_vis_sinks_f16(
                q,
                buf,
                layer_off,
                page_table,
                out,
                n_heads,
                n_kv_heads,
                head_dim,
                pos,
                vis_end,
                sliding_window,
                softcap,
                sinks,
            ),
            Self::F32(buf) => ops::attention_swa_cap_vis_sinks(
                q,
                buf,
                layer_off,
                page_table,
                out,
                n_heads,
                n_kv_heads,
                head_dim,
                pos,
                vis_end,
                sliding_window,
                softcap,
                sinks,
            ),
        }
    }
}

enum CpuRecSnap {
    ShortConv(Vec<f32>),
    DeltaNet { conv: Vec<f32>, ssm: Vec<f32> },
}

fn max_verify() -> usize {
    crate::exec::max_verify_override().unwrap_or(4)
}

pub struct CpuExec {
    canvas: Option<CpuCanvas>,
    g: Arc<GgufFile>,
    cfg: ModelConfig,
    layers: Vec<Layer>,
    embd: TensorInfo,
    out_norm: Vec<f32>,
    rope_factors: Option<Vec<f32>>,
    output: TensorInfo,
    /// Gemma 4: per-layer token embedding table, the projection of the scaled embedding and its norm.
    ple_tok: Option<TensorInfo>,
    ple_model_proj: Option<TensorInfo>,
    ple_proj_norm: Vec<f32>,
    /// Per-KV-layer paged caches (growable on demand for non-SWA layers; fixed ring pool for SWA layers).
    kv_layers: Vec<CpuKv>,
    /// Per-KV-layer `kv_dim` (`n_head_kv * head_dim`, supporting heterogeneous head dims like Gemma 4).
    kv_layer_dims: Vec<usize>,
    /// Per-KV-layer flag: true when this layer uses the SWA ring pool.
    kv_is_swa: Vec<bool>,
    /// Currently allocated physical pages for non-SWA layers.
    kv_cap_pages: usize,
    /// Maximum physical pages allowed for non-SWA layers.
    kv_max_pages: usize,
    /// SWA ring pool plan when enabled.
    swa_plan: Option<crate::swa_pool::SwaPlan>,
    /// Active SWA lease index for single-sequence forwards.
    swa_lease: usize,
    /// Scratch ring page table mapping logical page `p` to `swa_lease * ring_pages + p % ring_pages`.
    swa_pt: Vec<u32>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    scratch: CpuScratch,
    /// Whether a batch gives exactly the results of single steps, which checking drafts needs (`gemm_is_exact`).
    exact_batches: bool,
    /// Per-token recurrent rollback snapshots for speculative verification (`[snap_slot][rec_layer]`).
    verify_rec_snaps: Vec<Vec<CpuRecSnap>>,
    /// Set by `forward_embd` so the next `forward` starts from a supplied embedding.
    pending_embd: Option<Vec<f32>>,
    /// Set by `forward_image_embd`: (t, h, w) rope ids and the DeepStack features for the next forward.
    pending_image: Option<([i32; 3], Vec<Vec<f32>>)>,
    rope_delta: i64,
    /// The image batches being prefilled are audio (causal; see `Executor::set_media_audio`).
    media_audio: bool,
}

/// Input rotation of a PrismML Hadamard-rotated weight: `H * (signs * x)` over blocks of `block_size`, for every
/// matrix listed in `prism.hadamard.weight_names` (the sign vector is keyed by the input width).
fn rotate_input(hd: Option<&PrismHadamardConfig>, ti: &TensorInfo, x: &mut [f32]) {
    if let Some(h) = hd.filter(|h| h.needs_forward(&ti.name)) {
        let k = x.len();
        ops::hadamard_forward(x, h.signs.get(&k).map(|v| v.as_slice()), h.block_size);
    }
}

/// `y = W x` for one activation vector (rotated first when the model ships Hadamard-rotated weights).
fn mvh(g: &GgufFile, hd: Option<&PrismHadamardConfig>, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
    let k = ti.n_cols();
    if hd.is_some_and(|h| h.needs_forward(&ti.name)) {
        let mut xr = x[..k].to_vec();
        rotate_input(hd, ti, &mut xr);
        gemv(ti.ty, g.tensor_data(ti), &xr, y, k, ti.n_rows());
    } else {
        gemv(ti.ty, g.tensor_data(ti), x, y, k, ti.n_rows());
    }
}

/// `y_i = W_i x` for multiple matrices sharing `x`, fused into one quantization and one Rayon barrier
/// whenever none of the matrices require Hadamard input rotation and all share column width `k`.
fn mvh_multi(g: &GgufFile, hd: Option<&PrismHadamardConfig>, x: &[f32], pairs: &mut [(&TensorInfo, &mut [f32])]) {
    if pairs.is_empty() {
        return;
    }
    let k = pairs[0].0.n_cols();
    let can_fuse = pairs
        .iter()
        .all(|(ti, _)| ti.n_cols() == k && !hd.is_some_and(|h| h.needs_forward(&ti.name)));
    if can_fuse {
        let mut targets: Vec<(ocak_gguf::GgmlType, &[u8], &mut [f32], usize)> = pairs
            .iter_mut()
            .map(|(ti, y)| (ti.ty, g.tensor_data(ti), &mut **y, ti.n_rows()))
            .collect();
        gemv_multi(x, k, &mut targets);
    } else {
        for (ti, y) in pairs.iter_mut() {
            mvh(g, hd, ti, x, y);
        }
    }
}

/// Batched `ys_i = W_i xs` for multiple matrices sharing `xs` (`n` tokens), fused into one `Q8Batch`
/// quantization and one Rayon barrier when none require Hadamard input rotation.
fn gm_multi(g: &GgufFile, hd: Option<&PrismHadamardConfig>, xs: &[f32], n: usize, pairs: &mut [(&TensorInfo, &mut [f32])]) {
    if pairs.is_empty() {
        return;
    }
    let k = pairs[0].0.n_cols();
    let can_fuse = pairs
        .iter()
        .all(|(ti, _)| ti.n_cols() == k && !hd.is_some_and(|h| h.needs_forward(&ti.name)));
    if can_fuse {
        let mut targets: Vec<(ocak_gguf::GgmlType, &[u8], &mut [f32], usize)> = pairs
            .iter_mut()
            .map(|(ti, y)| (ti.ty, g.tensor_data(ti), &mut **y, ti.n_rows()))
            .collect();
        gemm_multi(xs, k, n, &mut targets);
    } else {
        for (ti, y) in pairs.iter_mut() {
            gm(g, hd, ti, xs, y, n);
        }
    }
}

/// Batched matrix product `ys[t] = W xs[t]` for `n` activation vectors.
fn gm(g: &GgufFile, hd: Option<&PrismHadamardConfig>, ti: &TensorInfo, xs: &[f32], ys: &mut [f32], n: usize) {
    let k = ti.n_cols();
    if hd.is_some_and(|h| h.needs_forward(&ti.name)) {
        let mut xr = xs[..n * k].to_vec();
        for row in xr.chunks_exact_mut(k) {
            rotate_input(hd, ti, row);
        }
        gemm(ti.ty, g.tensor_data(ti), &xr, ys, k, ti.n_rows(), n);
    } else {
        gemm(ti.ty, g.tensor_data(ti), xs, ys, k, ti.n_rows(), n);
    }
}

fn t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("missing tensor {name}")))
}

/// Unweighted RMS norm of an input embedding (Muse Glimmer).
fn embd_rms_norm(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

fn f32t(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let ti = t(g, name)?;
    Ok(g.tensor_to_f32(&ti))
}

/// The norm of queries or keys: of every head, or of all together where the weight is as long (OLMo 2).
fn norm_heads(x: &mut [f32], w: &Option<Vec<f32>>, heads: usize, hd: usize, eps: f32) {
    if let Some(w) = w {
        let (heads, hd) = if w.len() == x.len() { (1, x.len()) } else { (heads, hd) };
        ops::rms_norm_heads(x, w, heads, hd, eps);
    }
}

impl CpuExec {
    pub fn new(g: Arc<GgufFile>, cfg: ModelConfig, n_pages: usize) -> Result<Self, EngineError> {
        Self::new_with_swa(g, cfg, n_pages, None)
    }

    pub fn new_with_swa(
        g: Arc<GgufFile>,
        cfg: ModelConfig,
        n_pages: usize,
        swa_plan: Option<crate::swa_pool::SwaPlan>,
    ) -> Result<Self, EngineError> {
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (i, &kind) in cfg.layer_kinds.iter().enumerate() {
            let phys = cfg.layer_src[i];
            let p = |s: &str| format!("blk.{phys}.{s}");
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
                    let bias = |s: &str| if cfg.qkv_bias { f32t(&g, &p(s)).map(Some) } else { Ok(None) };
                    CpuMixer::FullAttn {
                        wq: t(&g, &p("attn_q.weight"))?,
                        wk: t(&g, &p("attn_k.weight"))?,
                        // Gemma 4 layers without a V projection reuse K as V.
                        wv: t(&g, &p("attn_v.weight")).or_else(|_| t(&g, &p("attn_k.weight")))?,
                        wo: t(&g, &p("attn_output.weight"))?,
                        bq: bias("attn_q.bias")?,
                        bk: bias("attn_k.bias")?,
                        bv: bias("attn_v.bias")?,
                        bo: g.tensor(&p("attn_output.bias")).map(|ti| g.tensor_to_f32(ti)),
                        attn_sinks: g.tensor(&p("attn_sinks.weight")).map(|ti| g.tensor_to_f32(ti)),
                        q_norm: if qk_norm {
                            // A non-default attention scale is folded into the query norm (see `ModelConfig::attn_scale`).
                            let mult = cfg.attn_scale.map_or(1.0, |sc| sc * (head_dim as f32).sqrt());
                            let mut w = f32t(&g, &p("attn_q_norm.weight"))?;
                            w.iter_mut().for_each(|v| *v *= mult);
                            Some(w)
                        } else {
                            None
                        },
                        k_norm: if qk_norm { Some(f32t(&g, &p("attn_k_norm.weight"))?) } else { None },
                        gated_q,
                        n_head_kv,
                        head_dim,
                        n_head,
                        n_rot,
                        writes_kv,
                        kv_layer_idx,
                        sliding_window,
                        rope_base,
                        use_rope_factors,
                        head_gate_w: if head_gate { Some(t(&g, &p("attn_gate.weight"))?) } else { None },
                        attn_gate_w: if attn_gate { Some(t(&g, &p("attn_gate.weight"))?) } else { None },
                    }
                }
                LayerKind::ShortConv { l_cache } => CpuMixer::ShortConv {
                    in_proj: t(&g, &p("shortconv.in_proj.weight"))?,
                    out_proj: t(&g, &p("shortconv.out_proj.weight"))?,
                    conv_w: f32t(&g, &p("shortconv.conv.weight"))?,
                    l_cache,
                    state: vec![0f32; cfg.n_embd * (l_cache - 1)],
                },
                LayerKind::DeltaNet {
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                } => {
                    let conv_ch = (2 * n_k_heads + n_v_heads) * state_dim;
                    CpuMixer::DeltaNet {
                        wqkv: t(&g, &p("attn_qkv.weight"))?,
                        wgate: t(&g, &p("attn_gate.weight"))?,
                        walpha: t(&g, &p("ssm_alpha.weight"))?,
                        wbeta: t(&g, &p("ssm_beta.weight"))?,
                        wout: t(&g, &p("ssm_out.weight"))?,
                        conv_w: f32t(&g, &p("ssm_conv1d.weight"))?,
                        dt_bias: f32t(&g, &p("ssm_dt.bias"))?,
                        ssm_a: f32t(&g, &p("ssm_a"))?,
                        ssm_norm: f32t(&g, &p("ssm_norm.weight"))?,
                        conv_state: vec![0f32; conv_ch * (k_conv - 1)],
                        ssm_state: vec![0f32; n_v_heads * state_dim * state_dim],
                        n_k_heads,
                        n_v_heads,
                        state_dim,
                        k_conv,
                    }
                }
            };
            let routed_std = cfg.moe.is_some_and(|m| !m.gemma4 && i >= m.leading_dense);
            let routed_g4 = cfg.moe.is_some_and(|m| m.gemma4 && i >= m.leading_dense);
            let (gate, up) = if routed_std {
                (t(&g, &p("ffn_gate_exps.weight"))?, t(&g, &p("ffn_up_exps.weight"))?)
            } else if let Some(gt) = g.tensor(&p("ffn_gate.weight")) {
                (gt.clone(), t(&g, &p("ffn_up.weight"))?)
            } else {
                // Fused gate|up tensor (`glm4`, `phi3`): first n_ff rows are gate, second n_ff rows are up.
                let ut = t(&g, &p("ffn_up.weight"))?;
                if ut.n_rows() != 2 * cfg.n_ff {
                    return Err(EngineError::Unsupported(format!(
                        "missing {} and {} has {} rows (expected {})",
                        p("ffn_gate.weight"),
                        p("ffn_up.weight"),
                        ut.n_rows(),
                        2 * cfg.n_ff
                    )));
                }
                let half = ut.n_bytes / 2;
                let mut g_half = ut.clone();
                g_half.ne[1] = cfg.n_ff as u64;
                g_half.n_bytes = half;
                let mut u_half = g_half.clone();
                u_half.offset += half;
                (g_half, u_half)
            };
            layers.push(Layer {
                attn_norm: if cfg.pre_norms {
                    f32t(&g, &p("attn_norm.weight"))?
                } else {
                    Vec::new()
                },
                ffn_norm: if cfg.pre_norms {
                    f32t(&g, &p(&cfg.ffn_norm_suffix))?
                } else {
                    Vec::new()
                },
                post_attn_norm: if cfg.has_post_norms {
                    Some(f32t(&g, &p("post_attention_norm.weight"))?)
                } else {
                    None
                },
                post_ffw_norm: if cfg.has_post_norms {
                    Some(f32t(&g, &p("post_ffw_norm.weight"))?)
                } else {
                    None
                },
                routers: if cfg.two_streams(i).is_some() {
                    let r = |s: &str| -> Result<_, EngineError> {
                        let (w, b) = (f32t(&g, &p(&format!("{s}.weight")))?, f32t(&g, &p(&format!("{s}.bias")))?);
                        if b.len() < 4 || w.len() != b.len() * 2 * cfg.n_embd {
                            return Err(EngineError::Unsupported(p(&format!("{s} has the wrong size"))));
                        }
                        Ok((w, b))
                    };
                    Some([r("hc_attn_fn")?, r("hc_ffn_fn")?])
                } else {
                    None
                },
                mixer,
                gate,
                up,
                down: t(&g, &p(if routed_std { "ffn_down_exps.weight" } else { "ffn_down.weight" }))?,
                router: if cfg.moe.is_some_and(|m| i >= m.leading_dense) {
                    Some(t(&g, &p("ffn_gate_inp.weight"))?)
                } else {
                    None
                },
                gate_inp_b: g.tensor(&p("ffn_gate_inp.bias")).map(|ti| g.tensor_to_f32(ti)),
                gate_exps_b: g.tensor(&p("ffn_gate_exps.bias")).map(|ti| g.tensor_to_f32(ti)),
                up_exps_b: g.tensor(&p("ffn_up_exps.bias")).map(|ti| g.tensor_to_f32(ti)),
                down_exps_b: g.tensor(&p("ffn_down_exps.bias")).map(|ti| g.tensor_to_f32(ti)),
                exp_probs_b: if cfg.moe.is_some_and(|m| m.sigmoid && i >= m.leading_dense) {
                    crate::config::router_bias_name(&g, i)
                        .and_then(|n| g.tensor(&n))
                        .map(|ti| g.tensor_to_f32(ti))
                } else {
                    None
                },
                shexp: if cfg.moe.is_some_and(|m| !m.gemma4 && m.n_ff_shexp > 0 && i >= m.leading_dense) {
                    Some([
                        t(&g, &p("ffn_gate_shexp.weight"))?,
                        t(&g, &p("ffn_up_shexp.weight"))?,
                        t(&g, &p("ffn_down_shexp.weight"))?,
                    ])
                } else {
                    None
                },
                shexp_gate_inp: if cfg.moe.is_some_and(|m| !m.gemma4 && m.n_ff_shexp > 0 && i >= m.leading_dense) {
                    g.tensor(&p("ffn_gate_inp_shexp.weight")).map(|ti| g.tensor_to_f32(ti))
                } else {
                    None
                },
                g4: if routed_g4 {
                    Some(CpuG4Moe {
                        exp_gu: t(&g, &p("ffn_gate_up_exps.weight"))?,
                        exp_down: t(&g, &p("ffn_down_exps.weight"))?,
                        escale: f32t(&g, &p("ffn_down_exps.scale"))?,
                        router_w: f32t(&g, &p("ffn_gate_inp.scale"))?
                            .into_iter()
                            .map(|v| v / (cfg.n_embd as f32).sqrt())
                            .collect(),
                        pre2: f32t(&g, &p("pre_ffw_norm_2.weight"))?,
                        post1: f32t(&g, &p("post_ffw_norm_1.weight"))?,
                        post2: f32t(&g, &p("post_ffw_norm_2.weight"))?,
                    })
                } else {
                    None
                },
                ple: if cfg.per_layer_dim > 0 {
                    Some(Ple {
                        inp_gate: t(&g, &p("inp_gate.weight"))?,
                        proj: t(&g, &p("proj.weight"))?,
                        post_norm: f32t(&g, &p("post_norm.weight"))?,
                    })
                } else {
                    None
                },
            });
        }
        let embd = t(&g, "token_embd.weight")?;
        let output = if cfg.tied_output { embd.clone() } else { t(&g, "output.weight")? };
        let kv_dims_raw = cfg.kv_layer_dims();
        let kv_layer_dims: Vec<usize> = kv_dims_raw.iter().map(|&(nkv, hd)| nkv * hd).collect();
        let kv_is_swa: Vec<bool> = match &swa_plan {
            Some(p) => (0..cfg.n_kv_layers).map(|i| p.layer_swa.get(i).copied().unwrap_or(false)).collect(),
            None => vec![false; cfg.n_kv_layers],
        };
        // Growable KV pool: start global layers at up to 256 pages (4096 tokens) and double on demand up to n_pages.
        const INIT_PAGES: usize = 256;
        let kv_cap_pages = n_pages.min(INIT_PAGES);
        let swa_pages = swa_plan.as_ref().map_or(0, |p| p.pool_pages());
        let kv_layers: Vec<CpuKv> = (0..cfg.n_kv_layers)
            .map(|i| {
                let pages = if kv_is_swa[i] { swa_pages } else { kv_cap_pages };
                let dim = kv_layer_dims.get(i).copied().unwrap_or_else(|| cfg.kv_dim());
                CpuKv::new(pages * 2 * ops::PAGE * dim)
            })
            .collect();
        if kv_cap_pages < n_pages && kv_is_swa.iter().any(|&s| !s) {
            let init_mb: usize = kv_layers.iter().map(|k| k.byte_len()).sum::<usize>() >> 20;
            eprintln!(
                "ocak: cpu KV: growable pool {} tokens ({} MiB) initially, grows up to {} tokens",
                kv_cap_pages * ops::PAGE,
                init_mb,
                n_pages * ops::PAGE
            );
        }
        let (ple_tok, ple_model_proj, ple_proj_norm) = if cfg.per_layer_dim > 0 {
            (
                Some(t(&g, "per_layer_token_embd.weight")?),
                Some(t(&g, "per_layer_model_proj.weight")?),
                f32t(&g, "per_layer_proj_norm.weight")?,
            )
        } else {
            (None, None, Vec::new())
        };
        let canvas = match &cfg.canvas {
            Some(_) => {
                let [norm, gate, up, down] = self_conditioning(&g, cfg.n_embd)?;
                Some(CpuCanvas {
                    pre_norm: g.tensor_to_f32(norm),
                    gate: gate.clone(),
                    up: up.clone(),
                    down: down.clone(),
                    soft: Vec::new(),
                })
            }
            None => None,
        };
        // The token embedding is only multiplied when it is the output matrix too.
        let tied = g.tensor("output.weight").is_none();
        let exact_batches = g
            .tensors
            .iter()
            .all(|t| gemm_is_exact(t.ty) || (t.name == "token_embd.weight" && !tied));
        Ok(Self {
            canvas,
            ple_tok,
            ple_model_proj,
            ple_proj_norm,
            // Logit multiplier (Muse Glimmer) folded into the final norm: the head is linear.
            out_norm: f32t(&g, &cfg.output_norm_name)?.into_iter().map(|v| v * cfg.logit_scale).collect(),
            rope_factors: cfg.rope_factor_table(&g),
            kv_layers,
            kv_layer_dims,
            kv_is_swa,
            kv_cap_pages,
            kv_max_pages: n_pages,
            swa_plan,
            swa_lease: 0,
            swa_pt: Vec::new(),
            logits: vec![0.0; cfg.n_vocab],
            hidden: vec![0.0; cfg.n_embd],
            scratch: CpuScratch::default(),
            exact_batches,
            verify_rec_snaps: Vec::new(),
            pending_embd: None,
            pending_image: None,
            rope_delta: 0,
            media_audio: false,
            layers,
            embd,
            output,
            cfg,
            g,
        })
    }

    fn mv(&self, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
        mvh(&self.g, self.cfg.hadamard.as_ref(), ti, x, y);
    }

    /// Routed-experts FFN: softmax or sigmoid (+ optional bias) router, top-`n_used` experts, SwiGLU experts + optional shared expert.
    fn moe_ffn(&self, li: usize, router: &TensorInfo, m: &crate::config::MoeConfig, xn: &[f32], out: &mut [f32]) {
        let l = &self.layers[li];
        let mut logits = vec![0f32; m.n_expert];
        self.mv(router, xn, &mut logits);
        if let Some(b) = &l.gate_inp_b {
            ops::add(&mut logits, b);
        }
        let (sel, weights): (Vec<usize>, Vec<f32>) = if m.sigmoid {
            let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let biased: Vec<f32> = match &l.exp_probs_b {
                Some(b) if m.bias_on_logit => logits.iter().zip(b).map(|(&v, &bi)| v + bi).collect(),
                Some(b) => probs.iter().zip(b).map(|(&p, &bi)| p + bi).collect(),
                None => probs.clone(),
            };
            let mut order: Vec<usize> = (0..m.n_expert).collect();
            order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then(a.cmp(&b)));
            let sel: Vec<usize> = order[..m.n_used].to_vec();
            let ps: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
            let mult = if m.norm_weights {
                m.scale / (ps.iter().sum::<f32>() + 1e-20)
            } else {
                m.scale
            };
            (sel, ps.into_iter().map(|p| p * mult).collect())
        } else {
            let mut order: Vec<usize> = (0..m.n_expert).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            let sel: Vec<usize> = order[..m.n_used].to_vec();
            let mx = logits[sel[0]];
            let ps: Vec<f32> = sel.iter().map(|&e| (logits[e] - mx).exp()).collect();
            let sum: f32 = ps.iter().sum();
            (sel, ps.into_iter().map(|p| p / sum * m.scale).collect())
        };
        out.fill(0.0);
        let (gd, ud, dd) = (self.g.tensor_data(&l.gate), self.g.tensor_data(&l.up), self.g.tensor_data(&l.down));
        let slice = |ti: &TensorInfo| ti.row_bytes() * ti.ne[1] as usize;
        let (gs, us, ds) = (slice(&l.gate), slice(&l.up), slice(&l.down));
        let hd = self.cfg.hadamard.as_ref();
        let (rg, ru, rd) = (
            hd.is_some_and(|h| h.needs_forward(&l.gate.name)),
            hd.is_some_and(|h| h.needs_forward(&l.up.name)),
            hd.is_some_and(|h| h.needs_forward(&l.down.name)),
        );
        let (mut xg, mut xu) = (xn.to_vec(), xn.to_vec());
        if rg {
            rotate_input(hd, &l.gate, &mut xg);
        }
        if ru {
            rotate_input(hd, &l.up, &mut xu);
        }
        let (ne, ff) = (self.cfg.n_embd, m.n_ff_exp);
        let ns = sel.len();
        let (mut gs_out, mut us_out) = (vec![0f32; ns * ff], vec![0f32; ns * ff]);
        let gate = sel.iter().zip(gs_out.chunks_exact_mut(ff));
        let gate = gate.map(|(&e, y)| (l.gate.ty, &gd[e * gs..(e + 1) * gs], &xg[..l.gate.n_cols()], y));
        let up_x = if rg || ru || l.up.n_cols() != l.gate.n_cols() { &xu } else { &xg };
        let up = sel.iter().zip(us_out.chunks_exact_mut(ff));
        let up = up.map(|(&e, y)| (l.up.ty, &ud[e * us..(e + 1) * us], &up_x[..l.up.n_cols()], y));
        ocak_cpu::gemv_each(&mut gate.chain(up).collect::<Vec<_>>());
        let mut acts = vec![0f32; ns * ff];
        for (i, &e) in sel.iter().enumerate() {
            let r = i * ff..(i + 1) * ff;
            let (g, u, a) = (&mut gs_out[r.clone()], &mut us_out[r.clone()], &mut acts[r]);
            if let Some(gb) = &l.gate_exps_b {
                ops::add(g, &gb[e * ff..(e + 1) * ff]);
            }
            if let Some(ub) = &l.up_exps_b {
                ops::add(u, &ub[e * ff..(e + 1) * ff]);
            }
            if self.cfg.spec().swiglu_oai {
                ops::swiglu_oai(g, u, a, 1.702, 7.0);
            } else {
                ops::swiglu(g, u, a);
            }
            if rd {
                rotate_input(hd, &l.down, a);
            }
        }
        let mut parts = vec![0f32; ns * ne];
        let down = sel.iter().zip(acts.chunks_exact(ff)).zip(parts.chunks_exact_mut(ne));
        let down = down.map(|((&e, a), y)| (l.down.ty, &dd[e * ds..(e + 1) * ds], a, y));
        ocak_cpu::gemv_each(&mut down.collect::<Vec<_>>());
        for (i, &e) in sel.iter().enumerate() {
            if let Some(db) = &l.down_exps_b {
                ops::add(&mut parts[i * ne..(i + 1) * ne], &db[e * ne..(e + 1) * ne]);
            }
        }
        for (ei, &w) in weights.iter().enumerate() {
            ops::axpy_f32(out, &parts[ei * ne..(ei + 1) * ne], w);
        }
        if let Some([sg, su, sd]) = &l.shexp {
            let ff_sh = sg.n_rows();
            let mut g_sh = vec![0f32; ff_sh];
            let mut u_sh = vec![0f32; ff_sh];
            let mut a_sh = vec![0f32; ff_sh];
            let mut d_sh = vec![0f32; self.cfg.n_embd];
            mvh_multi(&self.g, hd, xn, &mut [(sg, &mut g_sh), (su, &mut u_sh)]);
            ops::swiglu(&g_sh, &u_sh, &mut a_sh);
            self.mv(sd, &a_sh, &mut d_sh);
            if let Some(gw) = &l.shexp_gate_inp {
                let dot = ops::dot_f32(gw, xn);
                let s = 1.0 / (1.0 + (-dot).exp());
                ops::axpy_f32(out, &d_sh, s);
            } else {
                ops::add(out, &d_sh);
            }
        }
    }

    /// Gemma 4 routed layer: `post1(dense_mlp(xn)) + post2(sum_i w_i * down_i(geglu(gate_up_i(pre2(x)))))`.
    #[allow(clippy::too_many_arguments)]
    fn gemma4_moe_ffn(
        &self,
        li: usize,
        router: &TensorInfo,
        m: &crate::config::MoeConfig,
        g4: &CpuG4Moe,
        x: &[f32],
        xn: &[f32],
        out: &mut [f32],
    ) {
        let l = &self.layers[li];
        let (ne, eps) = (self.cfg.n_embd, self.cfg.eps);
        let ff = l.gate.n_rows();
        let mut gf = vec![0f32; ff];
        let mut uf = vec![0f32; ff];
        let mut af = vec![0f32; ff];
        let mut dense = vec![0f32; ne];
        self.mv(&l.gate, xn, &mut gf);
        self.mv(&l.up, xn, &mut uf);
        ops::geglu(&gf, &uf, &mut af);
        self.mv(&l.down, &af, &mut dense);
        ops::rms_norm(&dense, &g4.post1, out, eps);

        let mut r_in = vec![0f32; ne];
        let mut e_in = vec![0f32; ne];
        ops::rms_norm(x, &g4.router_w, &mut r_in, eps);
        ops::rms_norm(x, &g4.pre2, &mut e_in, eps);
        let mut logits = vec![0f32; m.n_expert];
        self.mv(router, &r_in, &mut logits);
        let mut order: Vec<usize> = (0..m.n_expert).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let sel = &order[..m.n_used];
        let mx = logits[sel[0]];
        let ps: Vec<f32> = sel.iter().map(|&e| (logits[e] - mx).exp()).collect();
        let sum: f32 = ps.iter().sum();

        let gu_data = self.g.tensor_data(&g4.exp_gu);
        let dn_data = self.g.tensor_data(&g4.exp_down);
        let slice = |ti: &TensorInfo| ti.row_bytes() * ti.ne[1] as usize;
        let (gu_slice, dn_slice) = (slice(&g4.exp_gu), slice(&g4.exp_down));
        let ffe = m.n_ff_exp;
        let mut gu = vec![0f32; 2 * ffe];
        let mut act = vec![0f32; ffe];
        let mut d = vec![0f32; ne];
        let mut routed = vec![0f32; ne];
        for (k, &e) in sel.iter().enumerate() {
            let w = (ps[k] / sum) * m.scale * g4.escale[e];
            gemv(
                g4.exp_gu.ty,
                &gu_data[e * gu_slice..(e + 1) * gu_slice],
                &e_in,
                &mut gu,
                g4.exp_gu.n_cols(),
                2 * ffe,
            );
            ops::geglu(&gu[..ffe], &gu[ffe..], &mut act);
            gemv(
                g4.exp_down.ty,
                &dn_data[e * dn_slice..(e + 1) * dn_slice],
                &act,
                &mut d,
                g4.exp_down.n_cols(),
                ne,
            );
            for (o, v) in routed.iter_mut().zip(&d) {
                *o += w * v;
            }
        }
        let mut routed_n = vec![0f32; ne];
        ops::rms_norm(&routed, &g4.post2, &mut routed_n, eps);
        ops::add(out, &routed_n);
    }
}

impl CpuExec {
    /// Grows non-SWA per-layer KV buffers on demand so `need_pages` physical pages fit.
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
        for (i, kv) in self.kv_layers.iter_mut().enumerate() {
            if self.kv_is_swa[i] {
                continue;
            }
            let dim = self.kv_layer_dims[i];
            kv.resize(new_cap * 2 * ops::PAGE * dim);
        }
        self.kv_cap_pages = new_cap;
        Ok(())
    }

    fn ensure_kv_cap_for_pt(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if let Some(&max_p) = page_table.iter().max() {
            self.ensure_kv_cap(max_p as usize + 1)?;
        }
        Ok(())
    }

    fn prepare_swa_pt(&mut self, max_pos: usize) {
        let Some(plan) = &self.swa_plan else { return };
        let need = max_pos / ops::PAGE + 1;
        let base = self.swa_lease * plan.ring_pages;
        self.swa_pt.resize(need, 0);
        for (p, dst) in self.swa_pt.iter_mut().enumerate() {
            *dst = (base + p % plan.ring_pages) as u32;
        }
    }

    /// Runs `layers` over the hidden state `x` of the token at KV slot `pos`. `vis_end`: keys below it are visible
    /// even ahead of `pos` (see `ops::attention_swa_cap_vis`); `kv_only` stops each attention layer after writing
    /// its key and value (the first pass over a bidirectional image block).
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &mut self,
        x_io: &mut Vec<f32>,
        ple_in: &[f32],
        pos: usize,
        rope_pos: i32,
        rope4: [i32; 4],
        image: Option<&([i32; 3], Vec<Vec<f32>>)>,
        page_table: &[u32],
        layers: std::ops::Range<usize>,
        vis_end: usize,
        kv_only: bool,
    ) -> Result<(), EngineError> {
        self.ensure_kv_cap_for_pt(page_table)?;
        self.prepare_swa_pt(pos.max(vis_end.saturating_sub(1)));
        let c = &self.cfg;
        let mut x = std::mem::take(x_io);
        let trace = std::env::var_os("OCAK_CPU_TRACE_LAYERS").is_some();
        let mut sc = std::mem::take(&mut self.scratch);
        sc.xn.resize(c.n_embd, 0.0);
        sc.o.resize(c.n_embd, 0.0);
        sc.norm_tmp.resize(c.n_embd, 0.0);
        sc.gate_ff.resize(c.n_ff, 0.0);
        sc.up_ff.resize(c.n_ff, 0.0);
        sc.act_ff.resize(c.n_ff, 0.0);

        // The two residual streams (`TwoStreams`) and the router's coefficients for the block being run.
        let mut streams = Vec::new();
        let mut route = [0f32; 6];

        for li in layers {
            if let (Some((m, first)), Some([(w, b), _])) = (c.two_streams(li), &self.layers[li].routers) {
                if first {
                    streams = [&x[..], &x[..]].concat();
                }
                route = ops::two_stream_route(&streams, w, b, m.iterations, m.pre_scale, &mut x);
            }
            if c.pre_norms {
                ops::rms_norm(&x, &self.layers[li].attn_norm, &mut sc.xn, c.eps);
            } else {
                sc.xn.copy_from_slice(&x);
            }
            match &mut self.layers[li].mixer {
                CpuMixer::FullAttn {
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
                    head_dim,
                    n_head,
                    n_rot,
                    writes_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                } => {
                    let (hd, n_h, n_kv) = (*head_dim, *n_head, *n_head_kv);
                    let q_dim = n_h * hd;
                    let kv_dim = n_kv * hd;
                    sc.q.resize(q_dim, 0.0);
                    sc.k.resize(kv_dim, 0.0);
                    sc.v.resize(kv_dim, 0.0);
                    if *gated_q {
                        sc.q_gate.resize(q_dim, 0.0);
                        sc.qg.resize(2 * q_dim, 0.0);
                        if *writes_kv {
                            mvh_multi(
                                &self.g,
                                self.cfg.hadamard.as_ref(),
                                &sc.xn,
                                &mut [(wq, &mut sc.qg), (wk, &mut sc.k), (wv, &mut sc.v)],
                            );
                        } else {
                            mvh(&self.g, self.cfg.hadamard.as_ref(), wq, &sc.xn, &mut sc.qg);
                        }
                        for h in 0..n_h {
                            sc.q[h * hd..(h + 1) * hd].copy_from_slice(&sc.qg[h * 2 * hd..h * 2 * hd + hd]);
                            sc.q_gate[h * hd..(h + 1) * hd].copy_from_slice(&sc.qg[(h * 2 + 1) * hd..(h * 2 + 2) * hd]);
                        }
                    } else if *writes_kv {
                        mvh_multi(
                            &self.g,
                            self.cfg.hadamard.as_ref(),
                            &sc.xn,
                            &mut [(wq, &mut sc.q), (wk, &mut sc.k), (wv, &mut sc.v)],
                        );
                    } else {
                        mvh(&self.g, self.cfg.hadamard.as_ref(), wq, &sc.xn, &mut sc.q);
                    }
                    let q = &mut sc.q[..q_dim];
                    let k = &mut sc.k[..kv_dim];
                    let v = &mut sc.v[..kv_dim];
                    if let Some(b) = bq {
                        ops::add(q, b);
                    }
                    if let Some(b) = bk {
                        ops::add(k, b);
                    }
                    if let Some(b) = bv {
                        ops::add(v, b);
                    }
                    let late = c.spec().qk_norm_after_rope;
                    if !late {
                        norm_heads(q, q_norm, n_h, hd, c.eps);
                    }
                    if *writes_kv {
                        if !late {
                            norm_heads(k, k_norm, n_kv, hd, c.eps);
                        }
                        if c.spec().v_norm_unweighted {
                            // Unweighted per-head V normalization (e.g. Gemma 4).
                            ops::rms_norm_heads(v, &vec![1.0; hd], n_kv, hd, c.eps);
                        }
                    }
                    let rf = if *use_rope_factors { self.rope_factors.as_deref() } else { None };
                    // Text has the same position in every section, which is the plain rotation.
                    if let Some(sec) = c.rope_sections.filter(|_| rope4 != [rope_pos; 4]) {
                        ops::rope_sections(q, n_h, hd, *n_rot, rope4, sec, c.spec().rope_sections_in_order, *rope_base);
                        if *writes_kv {
                            ops::rope_sections(k, n_kv, hd, *n_rot, rope4, sec, c.spec().rope_sections_in_order, *rope_base);
                        }
                    } else {
                        ops::rope_ext(q, rf, n_h, hd, *n_rot, rope_pos as usize, *rope_base, c.rope_mode);
                        if *writes_kv {
                            ops::rope_ext(k, rf, n_kv, hd, *n_rot, rope_pos as usize, *rope_base, c.rope_mode);
                        }
                    }
                    if late {
                        norm_heads(q, q_norm, n_h, hd, c.eps);
                        if *writes_kv {
                            norm_heads(k, k_norm, n_kv, hd, c.eps);
                        }
                    }
                    let grow = c.query_scale(rope_pos as usize);
                    if grow != 1.0 {
                        q.iter_mut().for_each(|x| *x *= grow);
                    }
                    let pt = if self.kv_is_swa[*kv_layer_idx] {
                        &self.swa_pt[..]
                    } else {
                        page_table
                    };
                    if *writes_kv {
                        self.kv_layers[*kv_layer_idx].write(k, v, 0, pt, pos, kv_dim);
                    }
                    if kv_only {
                        // The image block's keys and values of this layer are in; its attention comes in a second pass.
                        continue;
                    }
                    sc.attn.resize(q_dim, 0.0);
                    let attn = &mut sc.attn[..q_dim];
                    self.kv_layers[*kv_layer_idx].attention(
                        q,
                        0,
                        pt,
                        attn,
                        n_h,
                        n_kv,
                        hd,
                        pos,
                        vis_end,
                        *sliding_window,
                        c.attn_softcap,
                        attn_sinks.as_deref(),
                    );
                    if *gated_q {
                        ops::mul_sigmoid_inplace(attn, &sc.q_gate[..q_dim]);
                    }
                    if let Some(hg) = head_gate_w {
                        let mut hgv = vec![0f32; n_h];
                        mvh(&self.g, self.cfg.hadamard.as_ref(), hg, &sc.xn, &mut hgv);
                        ops::mul_head_sigmoid_inplace(attn, &hgv, n_h, hd);
                    }
                    if let Some(ag) = attn_gate_w {
                        let mut agv = vec![0f32; q_dim];
                        mvh(&self.g, self.cfg.hadamard.as_ref(), ag, &sc.xn, &mut agv);
                        ops::mul_sigmoid_inplace(attn, &agv);
                    }
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wo, attn, &mut sc.o);
                    if let Some(b) = bo {
                        ops::add(&mut sc.o, b);
                    }
                }
                CpuMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    l_cache,
                    state,
                } => {
                    let mut bcx = vec![0f32; 3 * c.n_embd];
                    mvh(&self.g, self.cfg.hadamard.as_ref(), in_proj, &sc.xn, &mut bcx);
                    let mut sc_buf = vec![0f32; c.n_embd];
                    ops::shortconv_step(&bcx, conv_w, state, &mut sc_buf, c.n_embd, *l_cache);
                    mvh(&self.g, self.cfg.hadamard.as_ref(), out_proj, &sc_buf, &mut sc.o);
                }
                CpuMixer::DeltaNet {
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
                } => {
                    let conv_ch = (2 * *n_k_heads + *n_v_heads) * *state_dim;
                    let v_dim = *n_v_heads * *state_dim;
                    sc.qkv_raw.resize(conv_ch, 0.0);
                    sc.z.resize(v_dim, 0.0);
                    sc.alpha.resize(*n_v_heads, 0.0);
                    sc.beta.resize(*n_v_heads, 0.0);
                    mvh_multi(
                        &self.g,
                        self.cfg.hadamard.as_ref(),
                        &sc.xn,
                        &mut [
                            (wqkv, &mut sc.qkv_raw[..conv_ch]),
                            (wgate, &mut sc.z[..v_dim]),
                            (walpha, &mut sc.alpha[..*n_v_heads]),
                            (wbeta, &mut sc.beta[..*n_v_heads]),
                        ],
                    );
                    sc.qkv_conv.resize(conv_ch, 0.0);
                    ops::ssm_conv_silu(
                        &sc.qkv_raw[..conv_ch],
                        conv_w,
                        conv_state,
                        &mut sc.qkv_conv[..conv_ch],
                        conv_ch,
                        *k_conv,
                    );
                    sc.dn_out.resize(v_dim, 0.0);
                    ops::deltanet_step(
                        &sc.qkv_conv[..conv_ch],
                        &sc.alpha[..*n_v_heads],
                        &sc.beta[..*n_v_heads],
                        dt_bias,
                        ssm_a,
                        ssm_state,
                        &mut sc.dn_out[..v_dim],
                        *n_k_heads,
                        *n_v_heads,
                        *state_dim,
                        c.eps,
                    );
                    sc.dn_norm.resize(v_dim, 0.0);
                    ops::gated_rms_norm_heads(
                        &sc.dn_out[..v_dim],
                        ssm_norm,
                        &sc.z[..v_dim],
                        &mut sc.dn_norm[..v_dim],
                        *n_v_heads,
                        *state_dim,
                        c.eps,
                    );
                    let mut dn_perm = Vec::new();
                    let wout_in: &[f32] = if self
                        .cfg
                        .hadamard
                        .as_ref()
                        .is_some_and(|h| h.gdn_v_grouped && h.needs_forward(&wout.name))
                        && wout.name.contains(".ssm_out.")
                    {
                        // Value heads of a Hadamard-rotated model are stored grouped [n_k, rep, hd], not tiled.
                        dn_perm.resize(v_dim, 0f32);
                        ops::gdn_v_tiled_to_grouped(&sc.dn_norm[..v_dim], &mut dn_perm, *n_k_heads, *n_v_heads, *state_dim);
                        &dn_perm
                    } else {
                        &sc.dn_norm[..v_dim]
                    };
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wout, wout_in, &mut sc.o);
                }
            }
            if let Some(pan) = &self.layers[li].post_attn_norm {
                sc.norm_tmp.copy_from_slice(&sc.o);
                ops::rms_norm(&sc.norm_tmp, pan, &mut sc.o, c.post_eps);
            }
            if let (Some((m, _)), Some([_, (w, b)])) = (c.two_streams(li), &self.layers[li].routers) {
                ops::two_stream_merge(&mut streams, &sc.o, &route);
                route = ops::two_stream_route(&streams, w, b, m.iterations, m.pre_scale, &mut x);
            } else {
                ops::add(&mut x, &sc.o);
            }
            if c.pre_norms {
                ops::rms_norm(&x, &self.layers[li].ffn_norm, &mut sc.xn, c.eps);
            } else {
                sc.xn.copy_from_slice(&x);
            }
            if let (Some(m), Some(router)) = (c.moe, &self.layers[li].router) {
                if let Some(g4) = &self.layers[li].g4 {
                    self.gemma4_moe_ffn(li, router, &m, g4, &x, &sc.xn, &mut sc.o);
                } else {
                    self.moe_ffn(li, router, &m, &sc.xn, &mut sc.o);
                }
            } else {
                mvh_multi(
                    &self.g,
                    self.cfg.hadamard.as_ref(),
                    &sc.xn,
                    &mut [(&self.layers[li].gate, &mut sc.gate_ff), (&self.layers[li].up, &mut sc.up_ff)],
                );
                if c.gelu_erf {
                    ops::geglu_erf(&sc.gate_ff, &sc.up_ff, &mut sc.act_ff);
                } else if c.act_gelu {
                    ops::geglu(&sc.gate_ff, &sc.up_ff, &mut sc.act_ff);
                } else {
                    ops::swiglu(&sc.gate_ff, &sc.up_ff, &mut sc.act_ff);
                }
                self.mv(&self.layers[li].down, &sc.act_ff, &mut sc.o);
            }
            if let Some(pfn) = &self.layers[li].post_ffw_norm {
                sc.norm_tmp.copy_from_slice(&sc.o);
                ops::rms_norm(&sc.norm_tmp, pfn, &mut sc.o, c.post_eps);
            }
            if self.layers[li].routers.is_some() {
                ops::two_stream_merge(&mut streams, &sc.o, &route);
                let (a, b) = streams.split_at(c.n_embd);
                x.iter_mut().zip(a.iter().zip(b)).for_each(|(x, (a, b))| *x = 0.5 * (a + b));
            } else {
                ops::add(&mut x, &sc.o);
            }
            if let Some(ds) = image.and_then(|(_, d)| d.get(li)) {
                ops::add(&mut x, ds);
            }
            if let (Some(ple), false) = (&self.layers[li].ple, ple_in.is_empty()) {
                let d = c.per_layer_dim;
                let mut gt = vec![0f32; d];
                self.mv(&ple.inp_gate, &x, &mut gt);
                let inp = &ple_in[li * d..(li + 1) * d];
                // gelu(gate) * input (the gated-GELU op with the per-layer input as the "up" side)
                let mut act = vec![0f32; d];
                ops::geglu(&gt, inp, &mut act);
                let mut pr = vec![0f32; c.n_embd];
                self.mv(&ple.proj, &act, &mut pr);
                let mut pn = vec![0f32; c.n_embd];
                ops::rms_norm(&pr, &ple.post_norm, &mut pn, c.eps);
                ops::add(&mut x, &pn);
            }
            if let Some(&sc_out) = c.layer_out_scale.get(li) {
                if sc_out != 1.0 {
                    x.iter_mut().for_each(|v| *v *= sc_out);
                }
            }
            if c.loop_norm_after(li) {
                sc.norm_tmp.copy_from_slice(&x);
                ops::rms_norm(&sc.norm_tmp, &self.out_norm, &mut x, c.eps);
            }
            if trace {
                let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
                let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
                eprintln!("[cpu-trace] L{li:02} max|x|={amax:.3} rms={rms:.3}");
            }
        }
        self.scratch = sc;
        *x_io = x;
        Ok(())
    }

    /// Gemma 4 per-layer inputs of the token `token` with hidden state `x`:
    /// (token row * sqrt(d) + norm(model_proj(x) / sqrt(n_embd))) / sqrt(2); empty without the branch.
    fn ple_inputs(&self, x: &[f32], token: u32) -> Vec<f32> {
        // Gemma 4 per-layer inputs: (token embedding * sqrt(d) + norm(model_proj(x) / sqrt(n_embd))) / sqrt(2).
        let c = &self.cfg;
        match (&self.ple_tok, &self.ple_model_proj) {
            (Some(tok), Some(mp)) if c.per_layer_dim > 0 => {
                let (d, nl) = (c.per_layer_dim, c.n_layer);
                let mut proj = vec![0f32; d * nl];
                mvh(&self.g, self.cfg.hadamard.as_ref(), mp, x, &mut proj);
                let ps = 1.0 / (c.n_embd as f32).sqrt();
                proj.iter_mut().for_each(|v| *v *= ps);
                for l in 0..nl {
                    let seg = proj[l * d..(l + 1) * d].to_vec();
                    ops::rms_norm(&seg, &self.ple_proj_norm, &mut proj[l * d..(l + 1) * d], c.eps);
                }
                // A supplied embedding (image, audio) has token id 0: its token row is added too, as llama.cpp does.
                let rb = tok.row_bytes();
                let r = token as usize;
                let mut e = vec![0f32; d * nl];
                dequantize_row(tok.ty, &self.g.tensor_data(tok)[r * rb..(r + 1) * rb], &mut e, d * nl);
                if let Some(h) = c.hadamard.as_ref().filter(|h| h.needs_inverse(&tok.name)) {
                    ops::hadamard_inverse(&mut e, h.signs.get(&(d * nl)).map(|v| v.as_slice()), h.block_size);
                }
                let es = (d as f32).sqrt();
                for (pv, ev) in proj.iter_mut().zip(&e) {
                    *pv = (*pv + ev * es) * std::f32::consts::FRAC_1_SQRT_2;
                }
                proj
            }
            _ => Vec::new(),
        }
    }

    /// True when `forward_batch` can use the batched path: no per-layer embeddings, no pending image / embedding (so the
    /// rope has one position per token). Every mixer kind (attention, short conv, DeltaNet) and routed-experts FFNs are handled.
    fn batchable(&self) -> bool {
        self.pending_embd.is_none()
            && self.pending_image.is_none()
            && self.ple_tok.is_none()
            && !self.layers.is_empty()
            && self.layers.iter().all(|l| l.ple.is_none())
    }

    fn mm(&self, ti: &TensorInfo, xs: &[f32], ys: &mut [f32], n: usize) {
        gm(&self.g, self.cfg.hadamard.as_ref(), ti, xs, ys, n);
    }

    /// Routed-experts FFN for `n` tokens at once: route every token, group the (token, slot) pairs by expert and run
    /// each expert's matrices once over its tokens. Each token's output is summed in routing-rank order, exactly as
    /// `moe_ffn` does, so the result is bit-identical.
    fn moe_ffn_batched(&self, li: usize, router: &TensorInfo, m: &crate::config::MoeConfig, xn: &[f32], out: &mut [f32], n: usize) {
        let e = self.cfg.n_embd;
        let l = &self.layers[li];
        let mut logits = vec![0f32; n * m.n_expert];
        self.mm(router, xn, &mut logits, n);
        if let Some(b) = &l.gate_inp_b {
            for t in 0..n {
                ops::add(&mut logits[t * m.n_expert..(t + 1) * m.n_expert], b);
            }
        }
        let mut sel = vec![0usize; n * m.n_used];
        let mut wts = vec![0f32; n * m.n_used];
        let mut lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m.n_expert];
        for t in 0..n {
            let lg = &logits[t * m.n_expert..(t + 1) * m.n_expert];
            if m.sigmoid {
                let probs: Vec<f32> = lg.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let biased: Vec<f32> = match &l.exp_probs_b {
                    Some(b) if m.bias_on_logit => lg.iter().zip(b).map(|(&v, &bi)| v + bi).collect(),
                    Some(b) => probs.iter().zip(b).map(|(&p, &bi)| p + bi).collect(),
                    None => probs.clone(),
                };
                let mut order: Vec<usize> = (0..m.n_expert).collect();
                order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then(a.cmp(&b)));
                let top = &order[..m.n_used];
                let ps: Vec<f32> = top.iter().map(|&ex| probs[ex]).collect();
                let mult = if m.norm_weights {
                    m.scale / (ps.iter().sum::<f32>() + 1e-20)
                } else {
                    m.scale
                };
                for (slot, (&ex, &p)) in top.iter().zip(&ps).enumerate() {
                    sel[t * m.n_used + slot] = ex;
                    wts[t * m.n_used + slot] = p * mult;
                    lists[ex].push((t, slot));
                }
            } else {
                let mut order: Vec<usize> = (0..m.n_expert).collect();
                order.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
                let top = &order[..m.n_used];
                let mx = lg[top[0]];
                let ps: Vec<f32> = top.iter().map(|&x| (lg[x] - mx).exp()).collect();
                let sum: f32 = ps.iter().sum();
                for (slot, (&ex, &p)) in top.iter().zip(&ps).enumerate() {
                    sel[t * m.n_used + slot] = ex;
                    wts[t * m.n_used + slot] = p / sum * m.scale;
                    lists[ex].push((t, slot));
                }
            }
        }
        let (gd, ud, dd) = (self.g.tensor_data(&l.gate), self.g.tensor_data(&l.up), self.g.tensor_data(&l.down));
        let slice = |ti: &TensorInfo| ti.row_bytes() * ti.ne[1] as usize;
        let (gs, us, ds) = (slice(&l.gate), slice(&l.up), slice(&l.down));
        let kin = l.gate.n_cols();
        let ffe = m.n_ff_exp;
        let mut slot_out = vec![0f32; n * m.n_used * e];
        for (ex, list) in lists.iter().enumerate() {
            let cnt = list.len();
            if cnt == 0 {
                continue;
            }
            let mut xs = vec![0f32; cnt * kin];
            for (i, &(t, _)) in list.iter().enumerate() {
                xs[i * kin..(i + 1) * kin].copy_from_slice(&xn[t * kin..(t + 1) * kin]);
            }
            let mut g = vec![0f32; cnt * ffe];
            let mut u = vec![0f32; cnt * ffe];
            let mut a = vec![0f32; cnt * ffe];
            let hd = self.cfg.hadamard.as_ref();
            let (mut xg, mut xu) = (xs.clone(), xs);
            for row in xg.chunks_exact_mut(kin) {
                rotate_input(hd, &l.gate, row);
            }
            for row in xu.chunks_exact_mut(kin) {
                rotate_input(hd, &l.up, row);
            }
            gemm(l.gate.ty, &gd[ex * gs..(ex + 1) * gs], &xg, &mut g, kin, ffe, cnt);
            gemm(l.up.ty, &ud[ex * us..(ex + 1) * us], &xu, &mut u, l.up.n_cols(), ffe, cnt);
            for i in 0..cnt {
                let r = i * ffe..(i + 1) * ffe;
                if let Some(gb) = &l.gate_exps_b {
                    ops::add(&mut g[r.clone()], &gb[ex * ffe..(ex + 1) * ffe]);
                }
                if let Some(ub) = &l.up_exps_b {
                    ops::add(&mut u[r.clone()], &ub[ex * ffe..(ex + 1) * ffe]);
                }
                if self.cfg.spec().swiglu_oai {
                    ops::swiglu_oai(&g[r.clone()], &u[r.clone()], &mut a[r], 1.702, 7.0);
                } else {
                    ops::swiglu(&g[r.clone()], &u[r.clone()], &mut a[r]);
                }
            }
            for row in a.chunks_exact_mut(ffe) {
                rotate_input(hd, &l.down, row);
            }
            let mut d = vec![0f32; cnt * e];
            gemm(l.down.ty, &dd[ex * ds..(ex + 1) * ds], &a, &mut d, l.down.n_cols(), e, cnt);
            if let Some(db) = &l.down_exps_b {
                for i in 0..cnt {
                    ops::add(&mut d[i * e..(i + 1) * e], &db[ex * e..(ex + 1) * e]);
                }
            }
            for (i, &(t, slot)) in list.iter().enumerate() {
                let dst = (t * m.n_used + slot) * e;
                slot_out[dst..dst + e].copy_from_slice(&d[i * e..(i + 1) * e]);
            }
        }
        for t in 0..n {
            let o = &mut out[t * e..(t + 1) * e];
            o.fill(0.0);
            for slot in 0..m.n_used {
                let w = wts[t * m.n_used + slot];
                let so = &slot_out[(t * m.n_used + slot) * e..(t * m.n_used + slot + 1) * e];
                ops::axpy_f32(o, so, w);
            }
        }
        if let Some([sg, su, sd]) = &l.shexp {
            let ff_sh = sg.n_rows();
            let mut g_sh = vec![0f32; n * ff_sh];
            let mut u_sh = vec![0f32; n * ff_sh];
            let mut a_sh = vec![0f32; n * ff_sh];
            let mut d_sh = vec![0f32; n * e];
            self.mm(sg, xn, &mut g_sh, n);
            self.mm(su, xn, &mut u_sh, n);
            for t in 0..n {
                let r = t * ff_sh..(t + 1) * ff_sh;
                ops::swiglu(&g_sh[r.clone()], &u_sh[r.clone()], &mut a_sh[r]);
            }
            self.mm(sd, &a_sh, &mut d_sh, n);
            if let Some(gw) = &l.shexp_gate_inp {
                for t in 0..n {
                    let xr = &xn[t * e..(t + 1) * e];
                    let dot = ops::dot_f32(gw, xr);
                    let s = 1.0 / (1.0 + (-dot).exp());
                    ops::axpy_f32(&mut out[t * e..(t + 1) * e], &d_sh[t * e..(t + 1) * e], s);
                }
            } else {
                ops::add(out, &d_sh);
            }
        }
    }

    /// Runs `tokens` (a few dozen to a couple of hundred) through all layers together: each weight matrix is read once
    /// for the whole batch (`gemm`) instead of once per token. Norms, rope, KV writes, attention and the recurrent
    /// state updates stay per token (in order). When `need_last_row` is false (non-final chunks), the final layer stops
    /// after updating its KV/recurrent state; when true, only the final token runs the final layer's output + FFN.
    fn run_layers_batched(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        need_last_row: bool,
    ) -> Result<Vec<f32>, EngineError> {
        let x = self.embed_rows(tokens)?;
        let x = self.layers_batched(x, pos0, page_table, false, Some(need_last_row), false)?;
        Ok(x[x.len() - self.cfg.n_embd..].to_vec())
    }

    /// `forward_embd` for several positions at once, `[position][n_embd]`: bit-identical to one after another for the
    /// formats of `gemm_is_exact`.
    pub(crate) fn forward_embds(&mut self, embds: &[f32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let e = self.cfg.n_embd;
        if embds.len() <= e || !self.batchable() {
            for (i, x) in embds.chunks_exact(e).enumerate() {
                let last = (i + 1) * e == embds.len();
                let out = Out {
                    logits: last && out.logits,
                    hidden: last && out.hidden,
                };
                self.forward_embd(x, pos0 + i, page_table, out)?;
            }
            return Ok(());
        }
        let x = self.layers_batched(embds.to_vec(), pos0, page_table, false, Some(out.logits || out.hidden), false)?;
        self.finish(&x[x.len() - e..], out);
        Ok(())
    }

    fn ensure_verify_rec_snaps(&mut self, n_slots: usize) {
        if !self.cfg.is_hybrid || n_slots == 0 {
            return;
        }
        while self.verify_rec_snaps.len() < n_slots {
            let mut slot = Vec::new();
            for l in &self.layers {
                match &l.mixer {
                    CpuMixer::ShortConv { state, .. } => slot.push(CpuRecSnap::ShortConv(vec![0.0; state.len()])),
                    CpuMixer::DeltaNet { conv_state, ssm_state, .. } => slot.push(CpuRecSnap::DeltaNet {
                        conv: vec![0.0; conv_state.len()],
                        ssm: vec![0.0; ssm_state.len()],
                    }),
                    CpuMixer::FullAttn { .. } => {}
                }
            }
            self.verify_rec_snaps.push(slot);
        }
    }

    /// Runs `tokens` (2..=max_verify) in one batched pass, returning flattened `(logits[n*V], hidden[n*E])`
    /// and saving per-token recurrent rollback snapshots for hybrid models. Bit-identical to single-token `forward`.
    fn verify_forward_raw(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32]) -> Result<Option<(Vec<f32>, Vec<f32>)>, EngineError> {
        let n = tokens.len();
        if !(2..=max_verify()).contains(&n) || !self.batchable() || !self.exact_batches || std::env::var_os("OCAK_CPU_NO_BATCH").is_some() {
            return Ok(None);
        }
        let save_rec = self.cfg.is_hybrid;
        if save_rec {
            self.ensure_verify_rec_snaps(n - 1);
        }
        let x = self.embed_rows(tokens)?;
        let x = self.layers_batched(x, pos0, page_table, false, None, save_rec)?;
        let e = self.cfg.n_embd;
        let v = self.cfg.n_vocab;
        let eps = self.cfg.eps;
        let mut h_all = vec![0f32; n * e];
        for t in 0..n {
            ops::rms_norm(&x[t * e..(t + 1) * e], &self.out_norm, &mut h_all[t * e..(t + 1) * e], eps);
        }
        let mut l_all = vec![0f32; n * v];
        self.mm(&self.output, &h_all, &mut l_all, n);
        if self.cfg.logit_softcap > 0.0 {
            let cap = self.cfg.logit_softcap;
            l_all.iter_mut().for_each(|val| *val = (*val / cap).tanh() * cap);
        }
        self.hidden.copy_from_slice(&h_all[(n - 1) * e..]);
        self.logits.copy_from_slice(&l_all[(n - 1) * v..]);
        Ok(Some((l_all, h_all)))
    }

    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        let n = tokens.len();
        let e = self.cfg.n_embd;
        let mut x = vec![0f32; n * e];
        {
            let rb = self.embd.row_bytes();
            let data = self.g.tensor_data(&self.embd);
            for (t, &tok) in tokens.iter().enumerate() {
                let r = tok as usize;
                if r >= self.embd.n_rows() {
                    return Err(EngineError::Backend(format!("token {tok} out of range")));
                }
                let xt = &mut x[t * e..(t + 1) * e];
                dequantize_row(self.embd.ty, &data[r * rb..(r + 1) * rb], xt, e);
                if let Some(h) = self.cfg.hadamard.as_ref().filter(|h| h.needs_inverse(&self.embd.name)) {
                    ops::hadamard_inverse(xt, h.signs.get(&e).map(|v| v.as_slice()), h.block_size);
                }
                if self.cfg.embd_scale != 1.0 {
                    let sc = self.cfg.embd_scale;
                    xt.iter_mut().for_each(|v| *v *= sc);
                }
                if self.cfg.embd_norm {
                    embd_rms_norm(xt, self.cfg.eps);
                }
            }
        }
        Ok(x)
    }

    /// `run_layers_batched` from the embeddings `x` to the output of every row. The rows of a `canvas` see each other.
    /// When `last_layer_need_row` is `Some(keep)`, the final layer skips work for non-final tokens (or all tokens when
    /// `keep == false`) after updating KV/recurrent state.
    fn layers_batched(
        &mut self,
        mut x: Vec<f32>,
        pos0: usize,
        page_table: &[u32],
        canvas: bool,
        last_layer_need_row: Option<bool>,
        save_rec_snaps: bool,
    ) -> Result<Vec<f32>, EngineError> {
        let e = self.cfg.n_embd;
        let n = x.len() / e;
        self.ensure_kv_cap_for_pt(page_table)?;
        if n > 0 {
            self.prepare_swa_pt(pos0 + n - 1);
        }
        let c = self.cfg.clone();
        let ff = c.n_ff;
        let mut xn = vec![0f32; n * e];
        let mut o = vec![0f32; n * e];
        let mut gate_ff = vec![0f32; n * ff];
        let mut up_ff = vec![0f32; n * ff];
        let mut act_ff = vec![0f32; n * ff];
        let mut streams = vec![0f32; if c.mhc.is_some() { n * 2 * e } else { 0 }];
        let mut routes = vec![[0f32; 6]; n];
        let mut rec_snaps = if save_rec_snaps {
            std::mem::take(&mut self.verify_rec_snaps)
        } else {
            Vec::new()
        };
        let mut rec_idx = 0usize;
        for li in 0..c.n_layer {
            let last_skip =
                li + 1 == c.n_layer && !canvas && c.two_streams(li).is_none() && !c.loop_norm_after(li) && last_layer_need_row.is_some();
            let keep_last_row = last_layer_need_row.unwrap_or(true);
            let t_last = n - 1;
            for t in 0..n {
                let (xt, nt) = (&mut x[t * e..(t + 1) * e], &mut xn[t * e..(t + 1) * e]);
                if let (Some((m, first)), Some([(w, b), _])) = (c.two_streams(li), &self.layers[li].routers) {
                    let st = &mut streams[t * 2 * e..(t + 1) * 2 * e];
                    if first {
                        st[..e].copy_from_slice(xt);
                        st[e..].copy_from_slice(xt);
                    }
                    routes[t] = ops::two_stream_route(st, w, b, m.iterations, m.pre_scale, xt);
                }
                if c.pre_norms {
                    ops::rms_norm(xt, &self.layers[li].attn_norm, nt, c.eps);
                } else {
                    nt.copy_from_slice(xt);
                }
            }
            let g = &self.g;
            match &mut self.layers[li].mixer {
                CpuMixer::FullAttn {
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
                    head_dim,
                    n_head,
                    n_rot,
                    writes_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                } => {
                    let (hd, n_h, n_kv) = (*head_dim, *n_head, *n_head_kv);
                    let (q_dim, kv_dim) = (n_h * hd, n_kv * hd);
                    let late = c.spec().qk_norm_after_rope;
                    let rf = if *use_rope_factors { self.rope_factors.as_deref() } else { None };
                    let pt = if self.kv_is_swa[*kv_layer_idx] {
                        &self.swa_pt[..]
                    } else {
                        page_table
                    };
                    if last_skip {
                        if *writes_kv {
                            let mut k = vec![0f32; n * kv_dim];
                            let mut v = vec![0f32; n * kv_dim];
                            gm_multi(g, self.cfg.hadamard.as_ref(), &xn, n, &mut [(wk, &mut k), (wv, &mut v)]);
                            for t in 0..n {
                                let rope_pos = ((pos0 + t) as i64 + self.rope_delta) as usize;
                                let kt = &mut k[t * kv_dim..(t + 1) * kv_dim];
                                let vt = &mut v[t * kv_dim..(t + 1) * kv_dim];
                                if let Some(b) = bk {
                                    ops::add(kt, b);
                                }
                                if let Some(b) = bv {
                                    ops::add(vt, b);
                                }
                                if !late {
                                    norm_heads(kt, k_norm, n_kv, hd, c.eps);
                                }
                                if c.spec().v_norm_unweighted {
                                    ops::rms_norm_heads(vt, &vec![1.0; hd], n_kv, hd, c.eps);
                                }
                                ops::rope_ext(kt, rf, n_kv, hd, *n_rot, rope_pos, *rope_base, c.rope_mode);
                                if late {
                                    norm_heads(kt, k_norm, n_kv, hd, c.eps);
                                }
                                self.kv_layers[*kv_layer_idx].write(kt, vt, 0, pt, pos0 + t, kv_dim);
                            }
                        }
                        if !keep_last_row {
                            return Ok(x);
                        }
                        let xn_last = &xn[t_last * e..(t_last + 1) * e];
                        let mut q = vec![0f32; q_dim];
                        let mut q_gate = if *gated_q { vec![0f32; q_dim] } else { Vec::new() };
                        if *gated_q {
                            let mut qg = vec![0f32; 2 * q_dim];
                            mvh(g, self.cfg.hadamard.as_ref(), wq, xn_last, &mut qg);
                            for h in 0..n_h {
                                q[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
                                q_gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
                            }
                        } else {
                            mvh(g, self.cfg.hadamard.as_ref(), wq, xn_last, &mut q);
                        }
                        if let Some(b) = bq {
                            ops::add(&mut q, b);
                        }
                        if !late {
                            norm_heads(&mut q, q_norm, n_h, hd, c.eps);
                        }
                        let rope_pos = ((pos0 + t_last) as i64 + self.rope_delta) as usize;
                        ops::rope_ext(&mut q, rf, n_h, hd, *n_rot, rope_pos, *rope_base, c.rope_mode);
                        if late {
                            norm_heads(&mut q, q_norm, n_h, hd, c.eps);
                        }
                        let grow = c.query_scale(rope_pos);
                        if grow != 1.0 {
                            q.iter_mut().for_each(|x| *x *= grow);
                        }
                        let mut attn = vec![0f32; q_dim];
                        self.kv_layers[*kv_layer_idx].attention(
                            &q,
                            0,
                            pt,
                            &mut attn,
                            n_h,
                            n_kv,
                            hd,
                            pos0 + t_last,
                            0,
                            *sliding_window,
                            c.attn_softcap,
                            attn_sinks.as_deref(),
                        );
                        if *gated_q {
                            ops::mul_sigmoid_inplace(&mut attn, &q_gate);
                        }
                        if let Some(hg) = head_gate_w {
                            let mut hgv = vec![0f32; n_h];
                            mvh(g, self.cfg.hadamard.as_ref(), hg, xn_last, &mut hgv);
                            ops::mul_head_sigmoid_inplace(&mut attn, &hgv, n_h, hd);
                        }
                        if let Some(ag) = attn_gate_w {
                            let mut agv = vec![0f32; q_dim];
                            mvh(g, self.cfg.hadamard.as_ref(), ag, xn_last, &mut agv);
                            ops::mul_sigmoid_inplace(&mut attn, &agv);
                        }
                        let ot = &mut o[t_last * e..(t_last + 1) * e];
                        mvh(g, self.cfg.hadamard.as_ref(), wo, &attn, ot);
                        if let Some(b) = bo {
                            ops::add(ot, b);
                        }
                    } else {
                        let mut q = vec![0f32; n * q_dim];
                        let mut q_gate = if *gated_q { vec![0f32; n * q_dim] } else { Vec::new() };
                        let mut k = vec![0f32; n * kv_dim];
                        let mut v = vec![0f32; n * kv_dim];
                        if *gated_q {
                            let mut qg = vec![0f32; n * 2 * q_dim];
                            if *writes_kv {
                                gm_multi(
                                    g,
                                    self.cfg.hadamard.as_ref(),
                                    &xn,
                                    n,
                                    &mut [(wq, &mut qg), (wk, &mut k), (wv, &mut v)],
                                );
                            } else {
                                gm(g, self.cfg.hadamard.as_ref(), wq, &xn, &mut qg, n);
                            }
                            for t in 0..n {
                                for h in 0..n_h {
                                    let src = t * 2 * q_dim + h * 2 * hd;
                                    let dst = t * q_dim + h * hd;
                                    q[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
                                    q_gate[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
                                }
                            }
                        } else if *writes_kv {
                            gm_multi(
                                g,
                                self.cfg.hadamard.as_ref(),
                                &xn,
                                n,
                                &mut [(wq, &mut q), (wk, &mut k), (wv, &mut v)],
                            );
                        } else {
                            gm(g, self.cfg.hadamard.as_ref(), wq, &xn, &mut q, n);
                        }
                        for t in 0..n {
                            let qt = &mut q[t * q_dim..(t + 1) * q_dim];
                            if let Some(b) = bq {
                                ops::add(qt, b);
                            }
                            if !late {
                                norm_heads(qt, q_norm, n_h, hd, c.eps);
                            }
                            let rope_pos = ((pos0 + t) as i64 + self.rope_delta) as usize;
                            ops::rope_ext(qt, rf, n_h, hd, *n_rot, rope_pos, *rope_base, c.rope_mode);
                            if late {
                                norm_heads(qt, q_norm, n_h, hd, c.eps);
                            }
                            let grow = c.query_scale(rope_pos);
                            if grow != 1.0 {
                                qt.iter_mut().for_each(|x| *x *= grow);
                            }
                            if *writes_kv {
                                let kt = &mut k[t * kv_dim..(t + 1) * kv_dim];
                                let vt = &mut v[t * kv_dim..(t + 1) * kv_dim];
                                if let Some(b) = bk {
                                    ops::add(kt, b);
                                }
                                if let Some(b) = bv {
                                    ops::add(vt, b);
                                }
                                if !late {
                                    norm_heads(kt, k_norm, n_kv, hd, c.eps);
                                }
                                if c.spec().v_norm_unweighted {
                                    ops::rms_norm_heads(vt, &vec![1.0; hd], n_kv, hd, c.eps);
                                }
                                ops::rope_ext(kt, rf, n_kv, hd, *n_rot, rope_pos, *rope_base, c.rope_mode);
                                if late {
                                    norm_heads(kt, k_norm, n_kv, hd, c.eps);
                                }
                                self.kv_layers[*kv_layer_idx].write(kt, vt, 0, pt, pos0 + t, kv_dim);
                            }
                        }
                        // Every key / value of the batch is in the cache; token t attends to positions <= pos0 + t.
                        let mut attn = vec![0f32; n * q_dim];
                        let kv = &self.kv_layers[*kv_layer_idx];
                        let sk = attn_sinks.as_deref();
                        #[derive(Copy, Clone)]
                        struct SyncMutF32(*mut f32);
                        impl SyncMutF32 {
                            #[inline(always)]
                            fn ptr(self) -> *mut f32 {
                                self.0
                            }
                        }
                        // SAFETY: Each token `t` writes exclusively to `attn[t * q_dim..(t + 1) * q_dim]`.
                        unsafe impl Sync for SyncMutF32 {}
                        unsafe impl Send for SyncMutF32 {}
                        let attn_ptr = SyncMutF32(attn.as_mut_ptr());
                        ocak_cpu::pool::parallel_for(n, |t| {
                            // The window of every canvas row is that of the first.
                            let causal = !canvas || (c.both_ways == BothWays::FullLayers && *sliding_window > 0);
                            let (pos, vis_end) = if causal { (pos0 + t, 0) } else { (pos0, pos0 + n) };
                            let at = unsafe { std::slice::from_raw_parts_mut(attn_ptr.ptr().add(t * q_dim), q_dim) };
                            kv.attention(
                                &q[t * q_dim..(t + 1) * q_dim],
                                0,
                                pt,
                                at,
                                n_h,
                                n_kv,
                                hd,
                                pos,
                                vis_end,
                                *sliding_window,
                                c.attn_softcap,
                                sk,
                            );
                        });
                        if *gated_q {
                            for t in 0..n {
                                ops::mul_sigmoid_inplace(&mut attn[t * q_dim..(t + 1) * q_dim], &q_gate[t * q_dim..(t + 1) * q_dim]);
                            }
                        }
                        if let Some(hg) = head_gate_w {
                            let mut hgv = vec![0f32; n * n_h];
                            gm(g, self.cfg.hadamard.as_ref(), hg, &xn, &mut hgv, n);
                            for t in 0..n {
                                ops::mul_head_sigmoid_inplace(&mut attn[t * q_dim..(t + 1) * q_dim], &hgv[t * n_h..(t + 1) * n_h], n_h, hd);
                            }
                        }
                        if let Some(ag) = attn_gate_w {
                            let mut agv = vec![0f32; n * q_dim];
                            gm(g, self.cfg.hadamard.as_ref(), ag, &xn, &mut agv, n);
                            for t in 0..n {
                                ops::mul_sigmoid_inplace(&mut attn[t * q_dim..(t + 1) * q_dim], &agv[t * q_dim..(t + 1) * q_dim]);
                            }
                        }
                        gm(g, self.cfg.hadamard.as_ref(), wo, &attn, &mut o, n);
                        if let Some(b) = bo {
                            for t in 0..n {
                                ops::add(&mut o[t * e..(t + 1) * e], b);
                            }
                        }
                    }
                }
                CpuMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    l_cache,
                    state,
                } => {
                    let mut bcx = vec![0f32; n * 3 * e];
                    gm(g, self.cfg.hadamard.as_ref(), in_proj, &xn, &mut bcx, n);
                    let mut sc = vec![0f32; n * e];
                    for t in 0..n {
                        ops::shortconv_step(
                            &bcx[t * 3 * e..(t + 1) * 3 * e],
                            conv_w,
                            state,
                            &mut sc[t * e..(t + 1) * e],
                            e,
                            *l_cache,
                        );
                        if save_rec_snaps && t + 1 < n {
                            if let CpuRecSnap::ShortConv(dst) = &mut rec_snaps[t][rec_idx] {
                                dst.copy_from_slice(state);
                            }
                        }
                    }
                    rec_idx += 1;
                    if last_skip {
                        if !keep_last_row {
                            if save_rec_snaps {
                                self.verify_rec_snaps = rec_snaps;
                            }
                            return Ok(x);
                        }
                        mvh(
                            g,
                            self.cfg.hadamard.as_ref(),
                            out_proj,
                            &sc[t_last * e..(t_last + 1) * e],
                            &mut o[t_last * e..(t_last + 1) * e],
                        );
                    } else {
                        gm(g, self.cfg.hadamard.as_ref(), out_proj, &sc, &mut o, n);
                    }
                }
                CpuMixer::DeltaNet {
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
                } => {
                    let conv_ch = (2 * *n_k_heads + *n_v_heads) * *state_dim;
                    let v_dim = *n_v_heads * *state_dim;
                    let nv = *n_v_heads;
                    let mut qkv_raw = vec![0f32; n * conv_ch];
                    let mut z = vec![0f32; n * v_dim];
                    let mut alpha = vec![0f32; n * nv];
                    let mut beta = vec![0f32; n * nv];
                    gm_multi(
                        g,
                        self.cfg.hadamard.as_ref(),
                        &xn,
                        n,
                        &mut [(wqkv, &mut qkv_raw), (wgate, &mut z), (walpha, &mut alpha), (wbeta, &mut beta)],
                    );
                    let mut dn_norm = vec![0f32; n * v_dim];
                    if save_rec_snaps {
                        let mut qkv_conv = vec![0f32; conv_ch];
                        let mut dn_out = vec![0f32; v_dim];
                        for t in 0..n {
                            ops::ssm_conv_silu(
                                &qkv_raw[t * conv_ch..(t + 1) * conv_ch],
                                conv_w,
                                conv_state,
                                &mut qkv_conv,
                                conv_ch,
                                *k_conv,
                            );
                            ops::deltanet_step(
                                &qkv_conv,
                                &alpha[t * nv..(t + 1) * nv],
                                &beta[t * nv..(t + 1) * nv],
                                dt_bias,
                                ssm_a,
                                ssm_state,
                                &mut dn_out,
                                *n_k_heads,
                                nv,
                                *state_dim,
                                c.eps,
                            );
                            ops::gated_rms_norm_heads(
                                &dn_out,
                                ssm_norm,
                                &z[t * v_dim..(t + 1) * v_dim],
                                &mut dn_norm[t * v_dim..(t + 1) * v_dim],
                                nv,
                                *state_dim,
                                c.eps,
                            );
                            if t + 1 < n {
                                if let CpuRecSnap::DeltaNet { conv, ssm } = &mut rec_snaps[t][rec_idx] {
                                    conv.copy_from_slice(conv_state);
                                    ssm.copy_from_slice(ssm_state);
                                }
                            }
                        }
                    } else {
                        ops::deltanet_batch(
                            &qkv_raw,
                            &z,
                            &alpha,
                            &beta,
                            conv_w,
                            dt_bias,
                            ssm_a,
                            ssm_norm,
                            conv_state,
                            ssm_state,
                            &mut dn_norm,
                            n,
                            *n_k_heads,
                            nv,
                            *state_dim,
                            *k_conv,
                            c.eps,
                        );
                    }
                    rec_idx += 1;
                    if self
                        .cfg
                        .hadamard
                        .as_ref()
                        .is_some_and(|h| h.gdn_v_grouped && h.needs_forward(&wout.name))
                        && wout.name.contains(".ssm_out.")
                    {
                        let mut perm = vec![0f32; n * v_dim];
                        for t in 0..n {
                            ops::gdn_v_tiled_to_grouped(
                                &dn_norm[t * v_dim..(t + 1) * v_dim],
                                &mut perm[t * v_dim..(t + 1) * v_dim],
                                *n_k_heads,
                                nv,
                                *state_dim,
                            );
                        }
                        dn_norm = perm;
                    }
                    if last_skip {
                        if !keep_last_row {
                            if save_rec_snaps {
                                self.verify_rec_snaps = rec_snaps;
                            }
                            return Ok(x);
                        }
                        mvh(
                            g,
                            self.cfg.hadamard.as_ref(),
                            wout,
                            &dn_norm[t_last * v_dim..(t_last + 1) * v_dim],
                            &mut o[t_last * e..(t_last + 1) * e],
                        );
                    } else {
                        gm(g, self.cfg.hadamard.as_ref(), wout, &dn_norm, &mut o, n);
                    }
                }
            }
            let layer = &self.layers[li];
            let t_range = if last_skip { t_last..n } else { 0..n };
            for t in t_range.clone() {
                let ot = &mut o[t * e..(t + 1) * e];
                if let Some(pan) = &layer.post_attn_norm {
                    let tmp = ot.to_vec();
                    ops::rms_norm(&tmp, pan, ot, c.post_eps);
                }
                let xt = &mut x[t * e..(t + 1) * e];
                if let (Some((m, _)), Some([_, (w, b)])) = (c.two_streams(li), &layer.routers) {
                    let st = &mut streams[t * 2 * e..(t + 1) * 2 * e];
                    ops::two_stream_merge(st, ot, &routes[t]);
                    routes[t] = ops::two_stream_route(st, w, b, m.iterations, m.pre_scale, xt);
                } else {
                    ops::add(xt, ot);
                }
                let nt = &mut xn[t * e..(t + 1) * e];
                if c.pre_norms {
                    ops::rms_norm(xt, &layer.ffn_norm, nt, c.eps);
                } else {
                    nt.copy_from_slice(xt);
                }
            }
            if let (Some(m), Some(router)) = (c.moe, &layer.router) {
                if let Some(g4) = &layer.g4 {
                    for t in t_range.clone() {
                        self.gemma4_moe_ffn(
                            li,
                            router,
                            &m,
                            g4,
                            &x[t * e..(t + 1) * e],
                            &xn[t * e..(t + 1) * e],
                            &mut o[t * e..(t + 1) * e],
                        );
                    }
                } else if last_skip {
                    self.moe_ffn(
                        li,
                        router,
                        &m,
                        &xn[t_last * e..(t_last + 1) * e],
                        &mut o[t_last * e..(t_last + 1) * e],
                    );
                } else {
                    self.moe_ffn_batched(li, router, &m, &xn, &mut o, n);
                }
            } else if last_skip {
                let xn_last = &xn[t_last * e..(t_last + 1) * e];
                mvh_multi(
                    &self.g,
                    self.cfg.hadamard.as_ref(),
                    xn_last,
                    &mut [(&layer.gate, &mut gate_ff[..ff]), (&layer.up, &mut up_ff[..ff])],
                );
                if c.gelu_erf {
                    ops::geglu_erf(&gate_ff[..ff], &up_ff[..ff], &mut act_ff[..ff]);
                } else if c.act_gelu {
                    ops::geglu(&gate_ff[..ff], &up_ff[..ff], &mut act_ff[..ff]);
                } else {
                    ops::swiglu(&gate_ff[..ff], &up_ff[..ff], &mut act_ff[..ff]);
                }
                self.mv(&layer.down, &act_ff[..ff], &mut o[t_last * e..(t_last + 1) * e]);
            } else {
                gm_multi(
                    &self.g,
                    self.cfg.hadamard.as_ref(),
                    &xn,
                    n,
                    &mut [(&layer.gate, &mut gate_ff), (&layer.up, &mut up_ff)],
                );
                for t in 0..n {
                    let r = t * ff..(t + 1) * ff;
                    if c.gelu_erf {
                        ops::geglu_erf(&gate_ff[r.clone()], &up_ff[r.clone()], &mut act_ff[r]);
                    } else if c.act_gelu {
                        ops::geglu(&gate_ff[r.clone()], &up_ff[r.clone()], &mut act_ff[r]);
                    } else {
                        ops::swiglu(&gate_ff[r.clone()], &up_ff[r.clone()], &mut act_ff[r]);
                    }
                }
                self.mm(&layer.down, &act_ff, &mut o, n);
            }
            let scales = match &c.canvas {
                Some(cv) if canvas => &cv.out_scale,
                _ => &c.layer_out_scale,
            };
            let sc = scales.get(li).copied().unwrap_or(1.0);
            for t in t_range {
                let ot = &mut o[t * e..(t + 1) * e];
                if let Some(pfn) = &layer.post_ffw_norm {
                    let tmp = ot.to_vec();
                    ops::rms_norm(&tmp, pfn, ot, c.post_eps);
                }
                let xt = &mut x[t * e..(t + 1) * e];
                if layer.routers.is_some() {
                    let st = &mut streams[t * 2 * e..(t + 1) * 2 * e];
                    ops::two_stream_merge(st, ot, &routes[t]);
                    let (a, b) = st.split_at(e);
                    xt.iter_mut().zip(a.iter().zip(b)).for_each(|(x, (a, b))| *x = 0.5 * (a + b));
                } else {
                    ops::add(xt, ot);
                }
                if sc != 1.0 {
                    xt.iter_mut().for_each(|v| *v *= sc);
                }
                if c.loop_norm_after(li) {
                    let tmp = xt.to_vec();
                    ops::rms_norm(&tmp, &self.out_norm, xt, c.eps);
                }
            }
        }
        if save_rec_snaps {
            self.verify_rec_snaps = rec_snaps;
        }
        Ok(x)
    }

    /// Final norm and logits of the last hidden state `x`.
    fn finish(&mut self, x: &[f32], out: Out) {
        let c = &self.cfg;
        if out.logits || out.hidden {
            ops::rms_norm(x, &self.out_norm, &mut self.hidden, c.eps);
        }
        if out.logits {
            let h = self.hidden.clone();
            let output = self.output.clone();
            let mut lg = std::mem::take(&mut self.logits);
            self.mv(&output, &h, &mut lg);
            if c.logit_softcap > 0.0 {
                let cap = c.logit_softcap;
                lg.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
            }
            self.logits = lg;
        }
    }
}

impl Executor for CpuExec {
    fn name(&self) -> String {
        "cpu-avx2".into()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.pending_embd = None;
        self.pending_image = None;
        self.rope_delta = 0;
        for l in &mut self.layers {
            match &mut l.mixer {
                CpuMixer::ShortConv { state, .. } => state.fill(0.0),
                CpuMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    conv_state.fill(0.0);
                    ssm_state.fill(0.0);
                }
                CpuMixer::FullAttn { .. } => {}
            }
        }
        Ok(())
    }

    fn supports_recurrent_export(&self) -> bool {
        true
    }

    fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let mut out = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                CpuMixer::ShortConv { state, .. } => out.extend_from_slice(bytemuck::cast_slice(state)),
                CpuMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    out.extend_from_slice(bytemuck::cast_slice(conv_state));
                    out.extend_from_slice(bytemuck::cast_slice(ssm_state));
                }
                CpuMixer::FullAttn { .. } => {}
            }
        }
        Ok(Some(out))
    }

    fn import_recurrent(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let mut total = 0usize;
        for l in &self.layers {
            match &l.mixer {
                CpuMixer::ShortConv { state, .. } => total += state.len() * 4,
                CpuMixer::DeltaNet { conv_state, ssm_state, .. } => total += (conv_state.len() + ssm_state.len()) * 4,
                CpuMixer::FullAttn { .. } => {}
            }
        }
        if total != data.len() {
            return Ok(false);
        }
        let mut at = 0usize;
        let mut take = |dst: &mut Vec<f32>| {
            let n = dst.len() * 4;
            for (d, c) in dst.iter_mut().zip(data[at..at + n].chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            at += n;
        };
        for l in &mut self.layers {
            match &mut l.mixer {
                CpuMixer::ShortConv { state, .. } => take(state),
                CpuMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    take(conv_state);
                    take(ssm_state);
                }
                CpuMixer::FullAttn { .. } => {}
            }
        }
        Ok(true)
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let c = &self.cfg;
        let image = self.pending_image.take();
        let rope_pos = (pos as i64 + self.rope_delta) as i32;
        let rope4 = match &image {
            Some((r, _)) => [r[0], r[1], r[2], 0],
            None => [rope_pos; 4],
        };
        let mut x = vec![0f32; c.n_embd];
        if let Some(e) = self.pending_embd.take() {
            let n = e.len().min(c.n_embd);
            x[..n].copy_from_slice(&e[..n]);
        } else {
            let rb = self.embd.row_bytes();
            let data = self.g.tensor_data(&self.embd);
            let r = token as usize;
            if r >= self.embd.n_rows() {
                return Err(EngineError::Backend(format!("token {token} out of range")));
            }
            dequantize_row(self.embd.ty, &data[r * rb..(r + 1) * rb], &mut x, c.n_embd);
            if let Some(h) = c.hadamard.as_ref().filter(|h| h.needs_inverse(&self.embd.name)) {
                ops::hadamard_inverse(&mut x, h.signs.get(&c.n_embd).map(|v| v.as_slice()), h.block_size);
            }
            if c.embd_scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= c.embd_scale);
            }
            if c.embd_norm {
                embd_rms_norm(&mut x, c.eps);
            }
        }
        let ple_in = self.ple_inputs(&x, token);
        // Layers that only read the KV cache of earlier ones do nothing for a token whose output is not read.
        let n_run = if out.logits || out.hidden { c.n_layer } else { c.first_kv_reader() };
        self.run_layers(
            &mut x,
            &ple_in,
            pos,
            rope_pos,
            rope4,
            image.as_ref(),
            page_table,
            0..n_run,
            0,
            false,
        )?;
        self.finish(&x, out);
        Ok(())
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        // Larger chunks amortise weight reads across more packed 8-token tiles.
        let chunk_len: usize = if self.cfg.moe.is_some() { 128 } else { 64 };
        if tokens.len() < 2 || std::env::var_os("OCAK_CPU_NO_BATCH").is_some() || !self.batchable() {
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
            return Ok(());
        }
        let chunks: Vec<&[u32]> = tokens.chunks(chunk_len).collect();
        let n_chunks = chunks.len();
        let mut last = Vec::new();
        for (ci, chunk) in chunks.into_iter().enumerate() {
            let need_last_row = ci + 1 == n_chunks && (out.logits || out.hidden);
            last = self.run_layers_batched(chunk, pos0 + ci * chunk_len, page_table, need_last_row)?;
        }
        self.finish(&last, out);
        Ok(())
    }

    fn forward_both_ways(&mut self, tokens: &[u32], page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if !self.batchable() {
            return Err(EngineError::Unsupported(
                "the CPU cannot read a prompt both ways with this model".into(),
            ));
        }
        let x = self.embed_rows(tokens)?;
        let x = self.layers_batched(x, 0, page_table, true, None, false)?;
        self.finish(&x[x.len() - self.cfg.n_embd..], out);
        Ok(())
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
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
        let Some((l_all, h_all)) = self.verify_forward_raw(tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let ls = l_all.chunks_exact(self.cfg.n_vocab).map(|r| r.to_vec()).collect();
        let hs = h_all.chunks_exact(self.cfg.n_embd).map(|r| r.to_vec()).collect();
        Ok(Some((ls, hs)))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        let Some((l_all, h_all)) = self.verify_forward_raw(tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let idx = l_all
            .chunks_exact(self.cfg.n_vocab)
            .map(|row| {
                let i = crate::sampler::argmax_f32(row);
                if row[i as usize].is_nan() {
                    crate::exec::NO_TOKEN
                } else {
                    i
                }
            })
            .collect();
        let hs = h_all.chunks_exact(self.cfg.n_embd).map(|r| r.to_vec()).collect();
        Ok(Some((idx, hs)))
    }

    fn snapshot_recurrent(&mut self) -> Result<(), EngineError> {
        if !self.cfg.is_hybrid {
            return Ok(());
        }
        self.ensure_verify_rec_snaps(1);
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                CpuMixer::ShortConv { state, .. } => {
                    if let CpuRecSnap::ShortConv(dst) = &mut self.verify_rec_snaps[0][idx] {
                        dst.copy_from_slice(state);
                    }
                    idx += 1;
                }
                CpuMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    if let CpuRecSnap::DeltaNet { conv, ssm } = &mut self.verify_rec_snaps[0][idx] {
                        conv.copy_from_slice(conv_state);
                        ssm.copy_from_slice(ssm_state);
                    }
                    idx += 1;
                }
                CpuMixer::FullAttn { .. } => {}
            }
        }
        Ok(())
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        if !self.cfg.is_hybrid {
            return Ok(());
        }
        let Some(snaps) = self.verify_rec_snaps.get(k) else {
            return Err(EngineError::Unsupported(format!("CPU recurrent snapshot {k} missing")));
        };
        let mut idx = 0usize;
        for l in &mut self.layers {
            match &mut l.mixer {
                CpuMixer::ShortConv { state, .. } => {
                    if let CpuRecSnap::ShortConv(src) = &snaps[idx] {
                        state.copy_from_slice(src);
                    }
                    idx += 1;
                }
                CpuMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    if let CpuRecSnap::DeltaNet { conv, ssm } = &snaps[idx] {
                        conv_state.copy_from_slice(conv);
                        ssm_state.copy_from_slice(ssm);
                    }
                    idx += 1;
                }
                CpuMixer::FullAttn { .. } => {}
            }
        }
        Ok(())
    }

    fn max_verify_drafts(&self) -> usize {
        if !self.batchable() || !self.exact_batches {
            return 0;
        }
        if crate::exec::max_verify_override().is_none()
            && self
                .cfg
                .layer_kinds
                .iter()
                .any(|k| matches!(k, crate::config::LayerKind::ShortConv { .. }))
        {
            1
        } else {
            max_verify().saturating_sub(1)
        }
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.rope_delta = delta;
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
        if self.cfg.rope_sections.is_none() {
            if !self.cfg.image_linear_positions() {
                return Err(EngineError::Unsupported("model has no M-RoPE sections".into()));
            }
            // Gemma: a plain RoPE position, no DeepStack features.
            self.pending_embd = Some(embd.to_vec());
            return self.forward(0, pos, page_table, out);
        }
        self.pending_embd = Some(embd.to_vec());
        self.pending_image = Some((rope, deepstack.iter().map(|d| d.to_vec()).collect()));
        self.forward(0, pos, page_table, out)
    }

    fn set_media_audio(&mut self, audio: bool) {
        self.media_audio = audio;
    }

    /// A run of image patches. Gemma 3 and Gemma 4 12B+ let the tokens of one image attend to each other in both
    /// directions, so those go through the layers together: per layer, every token's key and value are written
    /// first, then every token attends to the whole block (what the GPU executors do in one batch). Everything else
    /// (Qwen3-VL, Gemma audio and the causal Gemma 4 E2B / E4B images) goes token by token.
    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let bidir = c.image_linear_positions() && c.image_bidirectional() && !self.media_audio && embds.len() > 1;
        if !bidir {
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
        let (n, n_layer, n_embd) = (embds.len(), c.n_layer, c.n_embd);
        if embds.iter().any(|e| e.len() != n_embd) || !self.layers.iter().all(|l| matches!(l.mixer, CpuMixer::FullAttn { .. })) {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        let vis_end = pos0 + n;
        let mut xs: Vec<Vec<f32>> = embds.iter().map(|e| e.to_vec()).collect();
        // Token id 0's per-layer row plus the projection of the image embedding, like the GPU executors.
        let ples: Vec<Vec<f32>> = xs.iter().map(|x| self.ple_inputs(x, 0)).collect();
        let delta = self.rope_delta;
        for li in 0..n_layer {
            for pass_kv in [true, false] {
                for t in 0..n {
                    let rp = ((pos0 + t) as i64 + delta) as i32;
                    self.run_layers(
                        &mut xs[t],
                        &ples[t],
                        pos0 + t,
                        rp,
                        [rp; 4],
                        None,
                        page_table,
                        li..li + 1,
                        vis_end,
                        pass_kv,
                    )?;
                }
            }
        }
        self.finish(&xs[n - 1], out);
        Ok(())
    }

    fn denoise(&mut self, step: &CanvasStep, page_table: &[u32]) -> Result<CanvasGuess, EngineError> {
        use rayon::prelude::*;
        let mut x = self.embed_rows(step.tokens)?;
        let Some(cv) = &self.canvas else {
            return Err(EngineError::Unsupported("the model has no canvas".into()));
        };
        let (n, e, eps) = (step.tokens.len(), self.cfg.n_embd, self.cfg.eps);
        if !step.first {
            // What the last step expected here, through a small FFN.
            let ff = cv.gate.n_rows();
            let mut h = vec![0f32; n * e];
            for (h, s) in h.chunks_exact_mut(e).zip(cv.soft.chunks_exact(e)) {
                ops::rms_norm(s, &cv.pre_norm, h, eps);
            }
            let (mut gate, mut up, mut act) = (vec![0f32; n * ff], vec![0f32; n * ff], vec![0f32; n * ff]);
            self.mm(&cv.gate, &h, &mut gate, n);
            self.mm(&cv.up, &h, &mut up, n);
            ops::geglu(&gate, &up, &mut act);
            self.mm(&cv.down, &act, &mut h, n);
            ops::add(&mut x, &h);
        }
        x.chunks_exact_mut(e).for_each(|r| embd_rms_norm(r, eps));
        let x = self.layers_batched(x, step.pos, page_table, true, None, false)?;

        let (nv, cap) = (self.cfg.n_vocab, self.cfg.logit_softcap);
        let mut guess = CanvasGuess::default();
        let mut soft = vec![0f32; n * e];
        let rb = self.embd.row_bytes();
        for (part, (x, soft)) in x.chunks(CANVAS_ROWS * e).zip(soft.chunks_mut(CANVAS_ROWS * e)).enumerate() {
            let rows = x.len() / e;
            let mut h = vec![0f32; rows * e];
            for (h, x) in h.chunks_exact_mut(e).zip(x.chunks_exact(e)) {
                ops::rms_norm(x, &self.out_norm, h, eps);
            }
            let mut p = vec![0f32; rows * nv];
            self.mm(&self.output, &h, &mut p, rows);
            let data = self.g.tensor_data(&self.embd);
            let picks: Vec<_> = p
                .par_chunks_mut(nv)
                .zip(soft.par_chunks_mut(e))
                .enumerate()
                .map(|(r, (p, soft))| {
                    if cap > 0.0 {
                        p.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
                    }
                    let pick = sample_row(p, step, part * CANVAS_ROWS + r);
                    let mut row = vec![0f32; e];
                    for (v, &p) in p.iter().enumerate().filter(|(_, p)| **p >= SOFT_MIN) {
                        dequantize_row(self.embd.ty, &data[v * rb..(v + 1) * rb], &mut row, e);
                        soft.iter_mut().zip(&row).for_each(|(s, r)| *s += p * self.cfg.embd_scale * r);
                    }
                    pick
                })
                .collect();
            for (best, drawn, entropy) in picks {
                guess.best.push(best);
                guess.drawn.push(drawn);
                guess.entropy.push(entropy);
            }
        }
        if let Some(cv) = &mut self.canvas {
            cv.soft = soft;
        }
        Ok(guess)
    }

    fn forward_embd(&mut self, embd: &[f32], pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.pending_embd = Some(embd.to_vec());
        self.forward(0, pos, page_table, out)
    }

    fn swa_plan(&self) -> Option<&crate::swa_pool::SwaPlan> {
        self.swa_plan.as_ref()
    }

    fn set_swa_lease(&mut self, lease: usize) {
        self.swa_lease = lease;
    }

    fn export_kv_page(&self, layer: usize, page: u32, kv_dim: usize, out: &mut [f32]) -> Result<(), EngineError> {
        let Some(kv) = self.kv_layers.get(layer) else {
            return Err(EngineError::Backend("KV layer out of range".into()));
        };
        let n = 2 * ops::PAGE * kv_dim;
        let base = page as usize * n;
        if base + n > kv.len() || out.len() < n {
            return Err(EngineError::Backend("KV page export out of range".into()));
        }
        match kv {
            CpuKv::F16(buf) => ops::f16_to_f32_slice(&buf[base..base + n], &mut out[..n]),
            CpuKv::F32(buf) => out[..n].copy_from_slice(&buf[base..base + n]),
        }
        Ok(())
    }

    fn import_kv_page(&mut self, layer: usize, page: u32, kv_dim: usize, data: &[f32]) -> Result<(), EngineError> {
        if layer >= self.kv_layers.len() {
            return Err(EngineError::Backend("KV layer out of range".into()));
        }
        if !self.kv_is_swa[layer] {
            self.ensure_kv_cap(page as usize + 1)?;
        }
        let kv = &mut self.kv_layers[layer];
        let n = 2 * ops::PAGE * kv_dim;
        let base = page as usize * n;
        if base + n > kv.len() || data.len() < n {
            return Err(EngineError::Backend("KV page import out of range".into()));
        }
        match kv {
            CpuKv::F16(buf) => ops::f32_to_f16_slice(&data[..n], &mut buf[base..base + n]),
            CpuKv::F32(buf) => buf[base..base + n].copy_from_slice(&data[..n]),
        }
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checking drafts must give exactly the logits of single steps, and rolling back must restore exactly the state after
    /// the kept tokens: `OCAK_VERIFY_MODEL=file.gguf cargo test --release -p ocak-engine cpu_verify -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs a model"]
    fn cpu_verify_matches_single_steps_bitwise() {
        let Ok(p) = std::env::var("OCAK_VERIFY_MODEL") else {
            return;
        };
        let g = Arc::new(GgufFile::open(&p).unwrap());
        let cfg = ModelConfig::from_gguf(&g).unwrap();
        let hybrid = cfg.is_hybrid;
        crate::exec::set_max_verify(if hybrid { 0 } else { 8 });
        let mut e = CpuExec::new(g, cfg, 32).unwrap();
        let most = e.max_verify_drafts() + 1;
        if most == 1 {
            eprintln!("{p}: no drafts on the CPU");
            return;
        }
        let toks: Vec<u32> = (0..400u32).map(|i| 1000 + (i * 7919) % 20000).collect();
        let pt: Vec<u32> = (0..32).collect();
        let out = Out {
            logits: true,
            hidden: false,
        };
        let (mut done, mut bad) = (0, 0);
        for (at, n) in [(3usize, 2usize), (12, 8), (60, 4), (120, 3), (200, 8)] {
            let n = n.min(most);
            e.forward_batch(&toks[done..at], done, &pt, out).unwrap();
            e.snapshot_recurrent().unwrap();
            let single: Vec<Vec<f32>> = (at..=at + n)
                .map(|i| {
                    e.forward(toks[i], i, &pt, out).unwrap();
                    e.logits().to_vec()
                })
                .collect();
            for keep in 1..=n {
                // Back to the state before the first of the `n` tokens.
                e.restore_recurrent().unwrap();
                let (rows, _) = e.forward_verify_logits(&toks[at..at + n], at, &pt).unwrap().unwrap();
                for (i, (a, b)) in single.iter().zip(&rows).enumerate().filter(|(_, (a, b))| a != b) {
                    bad += 1;
                    let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                    eprintln!("token {} of {n} at {at}: logits differ by up to {d}", i + 1);
                }
                if keep < n {
                    e.restore_recurrent_to(keep - 1).unwrap();
                }
                e.forward(toks[at + keep], at + keep, &pt, out).unwrap();
                if e.logits() != single[keep] {
                    bad += 1;
                    eprintln!("after keeping {keep} of {n} at {at}: logits differ");
                }
                if hybrid {
                    // The snapshots now belong to this pass: rebuild the state from the start.
                    e.reset_recurrent().unwrap();
                    e.forward_batch(&toks[..at], 0, &pt, out).unwrap();
                    e.snapshot_recurrent().unwrap();
                }
            }
            e.restore_recurrent().unwrap();
            e.forward_batch(&toks[at..at + n], at, &pt, out).unwrap();
            done = at + n;
        }
        assert_eq!(bad, 0, "{p}: rows that differ");
        eprintln!("{p}: bit-identical, up to {} drafts", most - 1);
    }
}
