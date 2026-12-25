use crate::canvas::{sample_row, self_conditioning, CanvasGuess, CanvasStep, SOFT_MIN};
use crate::config::{LayerKind, ModelConfig, PrismHadamardConfig};
use crate::exec::{EngineError, Executor, Out};
use ocak_cpu::{gemm, gemv, ops};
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
    kv: Vec<f32>,
    layer_stride: usize,
    logits: Vec<f32>,
    hidden: Vec<f32>,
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

impl CpuExec {
    pub fn new(g: Arc<GgufFile>, cfg: ModelConfig, n_pages: usize) -> Result<Self, EngineError> {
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
                    g.tensor(&p("exp_probs_b.bias")).map(|ti| g.tensor_to_f32(ti))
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
        let layer_stride = n_pages * 2 * ops::PAGE * cfg.kv_dim();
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
        Ok(Self {
            canvas,
            ple_tok,
            ple_model_proj,
            ple_proj_norm,
            // Logit multiplier (Muse Glimmer) folded into the final norm: the head is linear.
            out_norm: f32t(&g, &cfg.output_norm_name)?.into_iter().map(|v| v * cfg.logit_scale).collect(),
            rope_factors: cfg.rope_factor_table(&g),
            kv: vec![0f32; layer_stride * cfg.n_kv_layers],
            layer_stride,
            logits: vec![0.0; cfg.n_vocab],
            hidden: vec![0.0; cfg.n_embd],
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
        let mut g = vec![0f32; m.n_ff_exp];
        let mut u = vec![0f32; m.n_ff_exp];
        let mut a = vec![0f32; m.n_ff_exp];
        let mut d = vec![0f32; self.cfg.n_embd];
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
        for (&e, &w) in sel.iter().zip(&weights) {
            gemv(l.gate.ty, &gd[e * gs..(e + 1) * gs], &xg, &mut g, l.gate.n_cols(), m.n_ff_exp);
            gemv(l.up.ty, &ud[e * us..(e + 1) * us], &xu, &mut u, l.up.n_cols(), m.n_ff_exp);
            if let Some(gb) = &l.gate_exps_b {
                ops::add(&mut g, &gb[e * m.n_ff_exp..(e + 1) * m.n_ff_exp]);
            }
            if let Some(ub) = &l.up_exps_b {
                ops::add(&mut u, &ub[e * m.n_ff_exp..(e + 1) * m.n_ff_exp]);
            }
            if self.cfg.spec().swiglu_oai {
                ops::swiglu_oai(&g, &u, &mut a, 1.702, 7.0);
            } else {
                ops::swiglu(&g, &u, &mut a);
            }
            if rd {
                rotate_input(hd, &l.down, &mut a);
            }
            gemv(l.down.ty, &dd[e * ds..(e + 1) * ds], &a, &mut d, l.down.n_cols(), self.cfg.n_embd);
            if let Some(db) = &l.down_exps_b {
                ops::add(&mut d, &db[e * self.cfg.n_embd..(e + 1) * self.cfg.n_embd]);
            }
            for (o, v) in out.iter_mut().zip(&d) {
                *o += w * v;
            }
        }
        if let Some([sg, su, sd]) = &l.shexp {
            let ff_sh = sg.n_rows();
            let mut g_sh = vec![0f32; ff_sh];
            let mut u_sh = vec![0f32; ff_sh];
            let mut a_sh = vec![0f32; ff_sh];
            let mut d_sh = vec![0f32; self.cfg.n_embd];
            self.mv(sg, xn, &mut g_sh);
            self.mv(su, xn, &mut u_sh);
            ops::swiglu(&g_sh, &u_sh, &mut a_sh);
            self.mv(sd, &a_sh, &mut d_sh);
            if let Some(gw) = &l.shexp_gate_inp {
                let dot: f32 = gw.iter().zip(xn).map(|(a, b)| a * b).sum();
                let s = 1.0 / (1.0 + (-dot).exp());
                for (o, v) in out.iter_mut().zip(&d_sh) {
                    *o += s * v;
                }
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
        let c = &self.cfg;
        let mut x = std::mem::take(x_io);
        let trace = std::env::var_os("OCAK_CPU_TRACE_LAYERS").is_some();
        let mut xn = vec![0f32; c.n_embd];
        let mut o = vec![0f32; c.n_embd];
        let mut gate_ff = vec![0f32; c.n_ff];
        let mut up_ff = vec![0f32; c.n_ff];
        let mut act_ff = vec![0f32; c.n_ff];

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
                ops::rms_norm(&x, &self.layers[li].attn_norm, &mut xn, c.eps);
            } else {
                xn.copy_from_slice(&x);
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
                    let kv_dim = n_kv * hd;
                    let mut q = vec![0f32; n_h * hd];
                    let mut q_gate = if *gated_q { vec![0f32; n_h * hd] } else { Vec::new() };
                    if *gated_q {
                        let mut qg = vec![0f32; 2 * n_h * hd];
                        mvh(&self.g, self.cfg.hadamard.as_ref(), wq, &xn, &mut qg);
                        for h in 0..n_h {
                            q[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
                            q_gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[(h * 2 + 1) * hd..(h * 2 + 2) * hd]);
                        }
                    } else {
                        mvh(&self.g, self.cfg.hadamard.as_ref(), wq, &xn, &mut q);
                    }
                    let mut k = vec![0f32; kv_dim];
                    let mut v = vec![0f32; kv_dim];
                    if *writes_kv {
                        mvh(&self.g, self.cfg.hadamard.as_ref(), wk, &xn, &mut k);
                        mvh(&self.g, self.cfg.hadamard.as_ref(), wv, &xn, &mut v);
                    }
                    if let Some(b) = bq {
                        ops::add(&mut q, b);
                    }
                    if let Some(b) = bk {
                        ops::add(&mut k, b);
                    }
                    if let Some(b) = bv {
                        ops::add(&mut v, b);
                    }
                    if let Some(qn) = q_norm {
                        // OLMo 2 normalises the whole projection (weight length n_head * head_dim).
                        if qn.len() == q.len() && n_h > 1 {
                            let n = q.len();
                            ops::rms_norm_heads(&mut q, qn, 1, n, c.eps);
                        } else {
                            ops::rms_norm_heads(&mut q, qn, n_h, hd, c.eps);
                        }
                    }
                    if *writes_kv {
                        if let Some(kn) = k_norm {
                            if kn.len() == k.len() && n_kv > 1 {
                                let n = k.len();
                                ops::rms_norm_heads(&mut k, kn, 1, n, c.eps);
                            } else {
                                ops::rms_norm_heads(&mut k, kn, n_kv, hd, c.eps);
                            }
                        }
                        if c.spec().v_norm_unweighted {
                            // Unweighted per-head V normalization (e.g. Gemma 4).
                            ops::rms_norm_heads(&mut v, &vec![1.0; hd], n_kv, hd, c.eps);
                        }
                    }
                    let rf = if *use_rope_factors { self.rope_factors.as_deref() } else { None };
                    if let Some(sec) = c.rope_sections {
                        ops::rope_imrope(&mut q, n_h, hd, *n_rot, rope4, sec, *rope_base);
                        if *writes_kv {
                            ops::rope_imrope(&mut k, n_kv, hd, *n_rot, rope4, sec, *rope_base);
                        }
                    } else {
                        ops::rope_ext(&mut q, rf, n_h, hd, *n_rot, rope_pos as usize, *rope_base, c.rope_mode);
                        if *writes_kv {
                            ops::rope_ext(&mut k, rf, n_kv, hd, *n_rot, rope_pos as usize, *rope_base, c.rope_mode);
                        }
                    }
                    let grow = c.query_scale(rope_pos as usize);
                    if grow != 1.0 {
                        q.iter_mut().for_each(|x| *x *= grow);
                    }
                    let off = *kv_layer_idx * self.layer_stride;
                    if *writes_kv {
                        ops::kv_write(&k, &v, &mut self.kv, off, page_table, pos, kv_dim);
                    }
                    if kv_only {
                        // The image block's keys and values of this layer are in; its attention comes in a second pass.
                        continue;
                    }
                    let mut attn = vec![0f32; n_h * hd];
                    ops::attention_swa_cap_vis_sinks(
                        &q,
                        &self.kv,
                        off,
                        page_table,
                        &mut attn,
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
                        ops::mul_sigmoid_inplace(&mut attn, &q_gate);
                    }
                    if let Some(hg) = head_gate_w {
                        let mut hgv = vec![0f32; n_h];
                        mvh(&self.g, self.cfg.hadamard.as_ref(), hg, &xn, &mut hgv);
                        ops::mul_head_sigmoid_inplace(&mut attn, &hgv, n_h, hd);
                    }
                    if let Some(ag) = attn_gate_w {
                        let mut agv = vec![0f32; n_h * hd];
                        mvh(&self.g, self.cfg.hadamard.as_ref(), ag, &xn, &mut agv);
                        ops::mul_sigmoid_inplace(&mut attn, &agv);
                    }
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wo, &attn, &mut o);
                    if let Some(b) = bo {
                        ops::add(&mut o, b);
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
                    mvh(&self.g, self.cfg.hadamard.as_ref(), in_proj, &xn, &mut bcx);
                    let mut sc = vec![0f32; c.n_embd];
                    ops::shortconv_step(&bcx, conv_w, state, &mut sc, c.n_embd, *l_cache);
                    mvh(&self.g, self.cfg.hadamard.as_ref(), out_proj, &sc, &mut o);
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
                    let mut qkv_raw = vec![0f32; conv_ch];
                    let mut z = vec![0f32; v_dim];
                    let mut alpha = vec![0f32; *n_v_heads];
                    let mut beta = vec![0f32; *n_v_heads];
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wqkv, &xn, &mut qkv_raw);
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wgate, &xn, &mut z);
                    mvh(&self.g, self.cfg.hadamard.as_ref(), walpha, &xn, &mut alpha);
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wbeta, &xn, &mut beta);
                    let mut qkv_conv = vec![0f32; conv_ch];
                    ops::ssm_conv_silu(&qkv_raw, conv_w, conv_state, &mut qkv_conv, conv_ch, *k_conv);
                    let mut dn_out = vec![0f32; v_dim];
                    ops::deltanet_step(
                        &qkv_conv,
                        &alpha,
                        &beta,
                        dt_bias,
                        ssm_a,
                        ssm_state,
                        &mut dn_out,
                        *n_k_heads,
                        *n_v_heads,
                        *state_dim,
                        c.eps,
                    );
                    let mut dn_norm = vec![0f32; v_dim];
                    ops::gated_rms_norm_heads(&dn_out, ssm_norm, &z, &mut dn_norm, *n_v_heads, *state_dim, c.eps);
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
                        ops::gdn_v_tiled_to_grouped(&dn_norm, &mut dn_perm, *n_k_heads, *n_v_heads, *state_dim);
                        &dn_perm
                    } else {
                        &dn_norm
                    };
                    mvh(&self.g, self.cfg.hadamard.as_ref(), wout, wout_in, &mut o);
                }
            }
            if let Some(pan) = &self.layers[li].post_attn_norm {
                let tmp = o.clone();
                ops::rms_norm(&tmp, pan, &mut o, c.post_eps);
            }
            if let (Some((m, _)), Some([_, (w, b)])) = (c.two_streams(li), &self.layers[li].routers) {
                ops::two_stream_merge(&mut streams, &o, &route);
                route = ops::two_stream_route(&streams, w, b, m.iterations, m.pre_scale, &mut x);
            } else {
                ops::add(&mut x, &o);
            }
            if c.pre_norms {
                ops::rms_norm(&x, &self.layers[li].ffn_norm, &mut xn, c.eps);
            } else {
                xn.copy_from_slice(&x);
            }
            if let (Some(m), Some(router)) = (c.moe, &self.layers[li].router) {
                if let Some(g4) = &self.layers[li].g4 {
                    self.gemma4_moe_ffn(li, router, &m, g4, &x, &xn, &mut o);
                } else {
                    self.moe_ffn(li, router, &m, &xn, &mut o);
                }
            } else {
                self.mv(&self.layers[li].gate, &xn, &mut gate_ff);
                self.mv(&self.layers[li].up, &xn, &mut up_ff);
                if c.gelu_erf {
                    ops::geglu_erf(&gate_ff, &up_ff, &mut act_ff);
                } else if c.act_gelu {
                    ops::geglu(&gate_ff, &up_ff, &mut act_ff);
                } else {
                    ops::swiglu(&gate_ff, &up_ff, &mut act_ff);
                }
                self.mv(&self.layers[li].down, &act_ff, &mut o);
            }
            if let Some(pfn) = &self.layers[li].post_ffw_norm {
                let tmp = o.clone();
                ops::rms_norm(&tmp, pfn, &mut o, c.post_eps);
            }
            if self.layers[li].routers.is_some() {
                ops::two_stream_merge(&mut streams, &o, &route);
                let (a, b) = streams.split_at(c.n_embd);
                x.iter_mut().zip(a.iter().zip(b)).for_each(|(x, (a, b))| *x = 0.5 * (a + b));
            } else {
                ops::add(&mut x, &o);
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
            if let Some(&sc) = c.layer_out_scale.get(li) {
                if sc != 1.0 {
                    x.iter_mut().for_each(|v| *v *= sc);
                }
            }
            if c.loop_norm_after(li) {
                let tmp = x.clone();
                ops::rms_norm(&tmp, &self.out_norm, &mut x, c.eps);
            }
            if trace {
                let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
                let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
                eprintln!("[cpu-trace] L{li:02} max|x|={amax:.3} rms={rms:.3}");
            }
        }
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

    /// True when `forward_batch` can use the batched path: no per-layer embeddings, no multi-section rope, no pending
    /// image / embedding. Every mixer kind (attention, short conv, DeltaNet) and routed-experts FFNs are handled.
    fn batchable(&self) -> bool {
        self.pending_embd.is_none()
            && self.pending_image.is_none()
            && self.cfg.rope_sections.is_none()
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
                for (ov, v) in o.iter_mut().zip(so) {
                    *ov += w * v;
                }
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
                    let dot: f32 = gw.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let s = 1.0 / (1.0 + (-dot).exp());
                    for (o, v) in out[t * e..(t + 1) * e].iter_mut().zip(&d_sh[t * e..(t + 1) * e]) {
                        *o += s * v;
                    }
                }
            } else {
                ops::add(out, &d_sh);
            }
        }
    }

    /// Runs `tokens` (a few dozen to a couple of hundred) through all layers together: each weight matrix is read once
    /// for the whole batch (`gemm`) instead of once per token. Norms, rope, KV writes, attention and the recurrent
    /// state updates stay per token (in order). Returns the hidden state of the last token.
    fn run_layers_batched(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32]) -> Result<Vec<f32>, EngineError> {
        let x = self.embed_rows(tokens)?;
        let x = self.layers_batched(x, pos0, page_table, false);
        Ok(x[x.len() - self.cfg.n_embd..].to_vec())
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
    fn layers_batched(&mut self, mut x: Vec<f32>, pos0: usize, page_table: &[u32], canvas: bool) -> Vec<f32> {
        use rayon::prelude::*;
        let e = self.cfg.n_embd;
        let n = x.len() / e;
        let c = self.cfg.clone();
        let ff = c.n_ff;
        let mut xn = vec![0f32; n * e];
        let mut o = vec![0f32; n * e];
        let mut gate_ff = vec![0f32; n * ff];
        let mut up_ff = vec![0f32; n * ff];
        let mut act_ff = vec![0f32; n * ff];
        let mut streams = vec![0f32; if c.mhc.is_some() { n * 2 * e } else { 0 }];
        let mut routes = vec![[0f32; 6]; n];
        for li in 0..c.n_layer {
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
                    let mut q = vec![0f32; n * q_dim];
                    let mut q_gate = if *gated_q { vec![0f32; n * q_dim] } else { Vec::new() };
                    if *gated_q {
                        let mut qg = vec![0f32; n * 2 * q_dim];
                        gm(g, self.cfg.hadamard.as_ref(), wq, &xn, &mut qg, n);
                        for t in 0..n {
                            for h in 0..n_h {
                                let src = t * 2 * q_dim + h * 2 * hd;
                                let dst = t * q_dim + h * hd;
                                q[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
                                q_gate[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
                            }
                        }
                    } else {
                        gm(g, self.cfg.hadamard.as_ref(), wq, &xn, &mut q, n);
                    }
                    let mut k = vec![0f32; n * kv_dim];
                    let mut v = vec![0f32; n * kv_dim];
                    if *writes_kv {
                        gm(g, self.cfg.hadamard.as_ref(), wk, &xn, &mut k, n);
                        gm(g, self.cfg.hadamard.as_ref(), wv, &xn, &mut v, n);
                    }
                    let rf = if *use_rope_factors { self.rope_factors.as_deref() } else { None };
                    let off = *kv_layer_idx * self.layer_stride;
                    for t in 0..n {
                        let qt = &mut q[t * q_dim..(t + 1) * q_dim];
                        if let Some(b) = bq {
                            ops::add(qt, b);
                        }
                        if let Some(qn) = q_norm {
                            if qn.len() == qt.len() && n_h > 1 {
                                let l = qt.len();
                                ops::rms_norm_heads(qt, qn, 1, l, c.eps);
                            } else {
                                ops::rms_norm_heads(qt, qn, n_h, hd, c.eps);
                            }
                        }
                        let rope_pos = ((pos0 + t) as i64 + self.rope_delta) as usize;
                        ops::rope_ext(qt, rf, n_h, hd, *n_rot, rope_pos, *rope_base, c.rope_mode);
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
                            if let Some(kn) = k_norm {
                                if kn.len() == kt.len() && n_kv > 1 {
                                    let l = kt.len();
                                    ops::rms_norm_heads(kt, kn, 1, l, c.eps);
                                } else {
                                    ops::rms_norm_heads(kt, kn, n_kv, hd, c.eps);
                                }
                            }
                            if c.spec().v_norm_unweighted {
                                ops::rms_norm_heads(vt, &vec![1.0; hd], n_kv, hd, c.eps);
                            }
                            ops::rope_ext(kt, rf, n_kv, hd, *n_rot, rope_pos, *rope_base, c.rope_mode);
                            ops::kv_write(kt, vt, &mut self.kv, off, page_table, pos0 + t, kv_dim);
                        }
                    }
                    // Every key / value of the batch is in the cache; token t attends to positions <= pos0 + t.
                    let mut attn = vec![0f32; n * q_dim];
                    let kv = &self.kv;
                    let sk = attn_sinks.as_deref();
                    attn.par_chunks_mut(q_dim).enumerate().for_each(|(t, at)| {
                        // The window of every canvas row is that of the first.
                        let (pos, vis_end) = if canvas { (pos0, pos0 + n) } else { (pos0 + t, 0) };
                        ops::attention_swa_cap_vis_sinks(
                            &q[t * q_dim..(t + 1) * q_dim],
                            kv,
                            off,
                            page_table,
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
                    }
                    gm(g, self.cfg.hadamard.as_ref(), out_proj, &sc, &mut o, n);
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
                    gm(g, self.cfg.hadamard.as_ref(), wqkv, &xn, &mut qkv_raw, n);
                    gm(g, self.cfg.hadamard.as_ref(), wgate, &xn, &mut z, n);
                    gm(g, self.cfg.hadamard.as_ref(), walpha, &xn, &mut alpha, n);
                    gm(g, self.cfg.hadamard.as_ref(), wbeta, &xn, &mut beta, n);
                    let mut qkv_conv = vec![0f32; conv_ch];
                    let mut dn_out = vec![0f32; v_dim];
                    let mut dn_norm = vec![0f32; n * v_dim];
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
                    }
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
                    gm(g, self.cfg.hadamard.as_ref(), wout, &dn_norm, &mut o, n);
                }
            }
            let layer = &self.layers[li];
            for t in 0..n {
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
                    for t in 0..n {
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
                } else {
                    self.moe_ffn_batched(li, router, &m, &xn, &mut o, n);
                }
            } else {
                self.mm(&layer.gate, &xn, &mut gate_ff, n);
                self.mm(&layer.up, &xn, &mut up_ff, n);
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
            for t in 0..n {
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
        x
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
        self.run_layers(
            &mut x,
            &ple_in,
            pos,
            rope_pos,
            rope4,
            image.as_ref(),
            page_table,
            0..c.n_layer,
            0,
            false,
        )?;
        self.finish(&x, out);
        Ok(())
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        // Routed-experts models need more tokens per expert to amortise the expert weights.
        let chunk_len: usize = if self.cfg.moe.is_some() { 128 } else { 32 };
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
        let mut last = Vec::new();
        for (ci, chunk) in tokens.chunks(chunk_len).enumerate() {
            last = self.run_layers_batched(chunk, pos0 + ci * chunk_len, page_table)?;
        }
        self.finish(&last, out);
        Ok(())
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
        let x = self.layers_batched(x, step.pos, page_table, true);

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

    fn export_kv_page(&self, layer: usize, page: u32, kv_dim: usize, out: &mut [f32]) -> Result<(), EngineError> {
        let n = 2 * ops::PAGE * kv_dim;
        let base = layer * self.layer_stride + page as usize * n;
        if base + n > self.kv.len() || out.len() < n {
            return Err(EngineError::Backend("KV page export out of range".into()));
        }
        out[..n].copy_from_slice(&self.kv[base..base + n]);
        Ok(())
    }

    fn import_kv_page(&mut self, layer: usize, page: u32, kv_dim: usize, data: &[f32]) -> Result<(), EngineError> {
        let n = 2 * ops::PAGE * kv_dim;
        let base = layer * self.layer_stride + page as usize * n;
        if base + n > self.kv.len() || data.len() < n {
            return Err(EngineError::Backend("KV page import out of range".into()));
        }
        self.kv[base..base + n].copy_from_slice(&data[..n]);
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}
