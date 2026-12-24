//! CPU reference executor and shared configuration for the hybrids of gated delta attention and multi-head latent
//! attention (MLA) with routed experts:
//!
//! - GigaChat 4 (`gigachat4`, llama.cpp PR #32767): Gated DeltaNet layers whose key heads serve two value heads each, a
//!   gated RMS norm everywhere (`Norm`), sandwich norms, YaRN RoPE in the MLA layers, clamped SwiGLU, capped logits. Its
//!   lightning indexer limits attention to 2048 chosen tokens; here the MLA layers see all of them.
//! - Raon-1 mini (`raon1`): delta layers with a decay per key dimension and a write gate besides the erase gate, MLA
//!   without positions, SiTU, four residual streams mixed by routers (`Streams`). The `ffn_effort_steer` vectors of its
//!   reasoning-effort levels are not applied, which is the level "max".
//!
//! A layer is one mixer and one dense or routed FFN. Position-indexed state is only the MLA latent (512 + 64 values).

use std::sync::Arc;

use ocak_cpu::{gemv, ops};
use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::exec::{EngineError, Executor, Out};
use crate::xing_exec::{yarn_consts, YarnConsts};

/// Values and rank of GigaChat's norm gates, which the Vulkan kernel has built in.
pub(crate) const GATE_RANK: usize = 16;

pub fn is_delta_mla(arch: &str) -> bool {
    matches!(arch, "gigachat4" | "raon1")
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// `silu(min(g, limit)) * clamp(u, -limit, limit)`
    Clamped(f32),
    /// `beta * tanh(g / beta) * sigmoid(g) * lin * tanh(u / lin)`
    Situ { beta: f32, lin: f32 },
}

impl Act {
    fn apply(self, g: &mut [f32], u: &[f32]) {
        for (g, &u) in g.iter_mut().zip(u) {
            *g = match self {
                Act::Clamped(m) => {
                    let g = g.min(m);
                    g * sigmoid(g) * u.clamp(-m, m)
                }
                Act::Situ { beta, lin } => beta * (*g / beta).tanh() * sigmoid(*g) * lin * (u / lin).tanh(),
            };
        }
    }

    /// The two bounds as the Vulkan kernel takes them.
    #[cfg(feature = "vulkan")]
    pub fn bounds(self) -> (f32, f32) {
        match self {
            Act::Clamped(m) => (m, 0.0),
            Act::Situ { beta, lin } => (beta, lin),
        }
    }
}

/// Raon's delta layers.
#[derive(Clone, Copy, Debug)]
pub struct VectorDecay {
    /// Rank of the decay projection.
    pub rank: usize,
    pub lower: f32,
}

#[derive(Clone, Debug)]
pub struct DeltaMlaCfg {
    pub arch: String,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub eps: f32,
    /// Per layer: gated delta attention (else MLA).
    pub delta: Vec<bool>,

    /// Value heads, and the key heads that serve them in equal groups.
    pub hv: usize,
    pub hk: usize,
    pub d_state: usize,
    pub v_dim: usize,
    pub d_conv: usize,
    pub vector_decay: Option<VectorDecay>,
    /// Factor on the delta layers' normed output.
    pub delta_scale: f32,

    pub n_head: usize,
    pub q_rank: usize,
    pub latent: usize,
    pub n_rot: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub latent_eps: f32,
    /// Factors on the normed query and key-value latents.
    pub latent_scale: (f32, f32),
    pub rope_base: f32,
    pub rope_factor: f32,
    pub(crate) yarn: YarnConsts,

    /// Gated norms, one before and one after each block.
    pub gated_norms: bool,
    /// `(epsilon, magnitude)` of the four residual streams.
    pub streams: Option<(f32, f32)>,

    pub n_dense: usize,
    pub n_ff: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub exp_scale: f32,
    pub act: Act,
    /// Soft cap of the logits (0: none).
    pub logit_cap: f32,
}

fn bad(why: impl std::fmt::Display) -> EngineError {
    EngineError::Unsupported(why.to_string())
}

impl DeltaMlaCfg {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let arch = g.architecture().unwrap_or("").to_string();
        let raon = match arch.as_str() {
            "gigachat4" => false,
            "raon1" => true,
            a => return Err(bad(format!("expected gigachat4 or raon1, got {a}"))),
        };
        let req = |k: &str| {
            g.arch_u64(k)
                .map(|v| v as usize)
                .ok_or_else(|| bad(format!("{arch}: missing {arch}.{k}")))
        };
        let real = |k: &str, d: f64| g.arch_f64(k).unwrap_or(d) as f32;
        let blocks = req("block_count")?;
        let n_layer = blocks.saturating_sub(g.arch_u64("nextn_predict_layers").unwrap_or(0) as usize);
        let kinds = g
            .ints(&format!(
                "{arch}.attention.{}",
                if raon { "head_count_kv" } else { "recurrent_layers" }
            ))
            .filter(|v| v.len() >= n_layer)
            .ok_or_else(|| bad(format!("{arch}: no layer kinds")))?;
        let delta: Vec<bool> = kinds[..n_layer].iter().map(|&k| (k == 0) == raon).collect();
        let embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| bad(format!("{arch}: missing token_embd.weight")))?;
        let (n_embd, n_head) = (req("embedding_length")?, req("attention.head_count")?);
        let (q_rank, latent) = (req("attention.q_lora_rank")?, req("attention.kv_lora_rank")?);
        let (n_rot, key_dim) = (req("rope.dimension_count")?, req("attention.key_length_mla")?);
        let eps = real("attention.layer_norm_rms_epsilon", 1e-6);
        let (hv, hk, d_state, d_inner) = if raon {
            let d = req("kda.head_dim")?;
            (n_head, n_head, d, d * n_head)
        } else {
            (
                req("ssm.time_step_rank")?,
                req("ssm.group_count")?,
                req("ssm.state_size")?,
                req("ssm.inner_size")?,
            )
        };
        if raon && req("hyper_connection.count")? != 4 {
            return Err(bad("raon1: only 4 residual streams are supported"));
        }
        let rope_base = real("rope.freq_base", 1e4);
        let rope_factor = real("rope.scaling.factor", 1.0).max(1.0);
        let up = |n: usize| (n_embd as f32 / n.max(1) as f32).sqrt();
        let act = if raon {
            Act::Situ {
                beta: real("activation.situ_beta", 4.0),
                lin: real("activation.situ_linear_beta", 25.0),
            }
        } else {
            let limits = |k: &str| g.floats(&format!("{arch}.{k}")).map_or(&[][..], |v| &v[..]);
            let all: Vec<f64> = [limits("swiglu_clamp_exp"), limits("swiglu_clamp_shexp")].concat();
            let first = all.first().copied().unwrap_or(0.0);
            if all.iter().any(|v| *v != first) {
                return Err(bad("gigachat4: layers with different SwiGLU limits"));
            }
            Act::Clamped(if first > 0.0 { first as f32 } else { f32::MAX })
        };
        let n_ff_exp = req("expert_feed_forward_length")?;
        let c = Self {
            n_vocab: embd.n_rows(),
            n_ctx: g.arch_u64("context_length").unwrap_or(4096) as usize,
            eps,
            delta,
            hv,
            hk,
            d_state,
            v_dim: d_inner / hv.max(1),
            d_conv: req("ssm.conv_kernel")?,
            vector_decay: if raon {
                Some(VectorDecay {
                    rank: req("ssm.time_step_rank")?,
                    lower: g
                        .arch_f64("kda.gate_lower_bound")
                        .ok_or_else(|| bad("raon1: missing kda.gate_lower_bound"))? as f32,
                })
            } else {
                None
            },
            delta_scale: if raon { 1.0 } else { 2.0 },
            n_head,
            q_rank,
            latent,
            n_rot,
            key_dim,
            value_dim: req("attention.value_length_mla")?,
            latent_eps: real("attention.latent_norm_rms_epsilon", eps as f64),
            latent_scale: if raon { (1.0, 1.0) } else { (up(q_rank), up(latent)) },
            rope_base,
            rope_factor,
            yarn: if raon {
                // No positions: a scaling factor that stops every rotation.
                YarnConsts {
                    low: -1.0,
                    high: -1.0,
                    rope_mscale: 1.0,
                    kq_scale: 1.0 / (key_dim as f32).sqrt(),
                }
            } else {
                yarn_consts(
                    (n_rot.max(1), key_dim),
                    rope_base,
                    (rope_factor, real("rope.scaling.original_context_length", 32768.0)),
                    // The file has the multiplier times 0.1.
                    real("rope.scaling.yarn_log_multiplier", 0.0) * 10.0,
                    (real("rope.scaling.yarn_beta_fast", 32.0), real("rope.scaling.yarn_beta_slow", 1.0)),
                )
            },
            gated_norms: !raon,
            streams: raon.then(|| (real("hyper_connection.epsilon", 1e-5), real("hyper_connection.magnitude", 2.0))),
            n_dense: req("leading_dense_block_count")?,
            n_ff: req("feed_forward_length")?,
            n_ff_exp,
            n_ff_shexp: n_ff_exp * g.arch_u64("expert_shared_count").unwrap_or(0) as usize,
            n_expert: req("expert_count")?,
            n_used: req("expert_used_count")?,
            exp_scale: real("expert_weights_scale", 1.0),
            act,
            logit_cap: real("final_logit_softcapping", 0.0),
            n_embd,
            arch,
        };
        let sizes = [
            c.n_embd,
            c.n_vocab,
            c.hv,
            c.hk,
            c.d_state,
            c.v_dim,
            c.n_head,
            c.q_rank,
            c.latent,
            c.n_rot,
            c.key_dim,
            c.value_dim,
            c.n_ff,
            c.n_ff_exp,
            c.n_expert,
            c.n_used,
        ];
        let rank = c.vector_decay.map_or(1, |v| v.rank);
        if sizes.iter().any(|&n| n == 0 || n > 1 << 20)
            || c.delta.is_empty()
            || !c.hv.is_multiple_of(c.hk)
            || c.v_dim * c.hv != d_inner
            || !(2..=64).contains(&c.d_conv)
            || c.key_dim <= c.n_rot
            || !c.n_rot.is_multiple_of(2)
            || !c.latent.is_multiple_of(2)
            || c.n_used > c.n_expert
            || !(1..=1 << 16).contains(&rank)
            || c.n_ff_shexp > 1 << 20
        {
            return Err(bad(format!("{}: invalid layer sizes", c.arch)));
        }
        if g.arch_u64("expert_gating_func").unwrap_or(2) != 2 || g.get_bool(&format!("{}.expert_weights_norm", c.arch)) == Some(false) {
            return Err(bad(format!(
                "{}: only sigmoid routing with normalized weights is supported",
                c.arch
            )));
        }
        Ok(c)
    }

    pub fn n_layer(&self) -> usize {
        self.delta.len()
    }

    pub fn nope(&self) -> usize {
        self.key_dim - self.n_rot
    }

    /// Width of a delta layer's keys and values.
    pub fn kd(&self) -> usize {
        self.hk * self.d_state
    }

    pub fn vd(&self) -> usize {
        self.hv * self.v_dim
    }

    /// Channels of the short convolution, ordered q, k, v.
    pub fn conv_channels(&self) -> usize {
        2 * self.kd() + self.vd()
    }

    pub fn state_len(&self) -> usize {
        self.vd() * self.d_state
    }

    /// RoPE factor as the kernels take it: huge without positions.
    pub fn kernel_rope_factor(&self) -> f32 {
        if self.vector_decay.is_some() {
            1e30
        } else {
            self.rope_factor
        }
    }

    pub fn n_mla(&self) -> usize {
        self.delta.iter().filter(|d| !**d).count()
    }

    fn missing(&self, name: &str) -> EngineError {
        bad(format!("{}: missing tensor {name}", self.arch))
    }

    /// A tensor of `n` values as f32.
    pub(crate) fn f32s(&self, g: &GgufFile, name: &str, n: usize) -> Result<Vec<f32>, EngineError> {
        let t = g.tensor(name).ok_or_else(|| self.missing(name))?;
        if t.n_elems() != n as u64 {
            return Err(bad(format!("{}: {name} has {} values, expected {n}", self.arch, t.n_elems())));
        }
        g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))
    }

    /// `n` stacked matrices with `cols` inputs and `rows` outputs each.
    pub(crate) fn mats(&self, g: &GgufFile, name: &str, cols: usize, rows: usize, n: usize) -> Result<TensorInfo, EngineError> {
        let t = g.tensor(name).ok_or_else(|| self.missing(name))?;
        if t.ne != [cols as u64, rows as u64, n as u64, 1] || !gemv::supported(t.ty) || t.ty.row_bytes(cols).is_none() {
            return Err(bad(format!(
                "{}: {name} is {:?} {}, expected {cols}x{rows}x{n}",
                self.arch,
                t.ne,
                t.ty.name()
            )));
        }
        Ok(t.clone())
    }

    pub(crate) fn mat(&self, g: &GgufFile, name: &str, cols: usize, rows: usize) -> Result<TensorInfo, EngineError> {
        self.mats(g, name, cols, rows, 1)
    }

    pub(crate) fn norm(&self, g: &GgufFile, name: &str, n: usize) -> Result<Norm, EngineError> {
        let gate = if self.gated_norms {
            Some((
                self.f32s(g, &format!("{name}_gate_up.weight"), n * GATE_RANK)?,
                self.f32s(g, &format!("{name}_gate_down.weight"), n * GATE_RANK)?,
            ))
        } else {
            None
        };
        Ok(Norm {
            w: self.f32s(g, &format!("{name}.weight"), n)?,
            gate,
        })
    }

    pub(crate) fn layer(&self, g: &GgufFile, il: usize) -> Result<Layer, EngineError> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let ne = self.n_embd;
        let m = |s: &str, cols: usize, rows: usize| self.mat(g, &p(s), cols, rows);
        let v = |s: &str, n: usize| self.f32s(g, &p(s), n);
        let (kd, vd, d) = (self.kd(), self.vd(), self.d_conv);
        let mixer = if self.delta[il] {
            let raon = self.vector_decay;
            Mixer::Delta(Box::new(Delta {
                qkv: if raon.is_some() {
                    vec![
                        m("attn_q.weight", ne, kd)?,
                        m("attn_k.weight", ne, kd)?,
                        m("attn_v.weight", ne, vd)?,
                    ]
                } else {
                    vec![m("attn_qkv.weight", ne, 2 * kd + vd)?]
                },
                conv: if raon.is_some() {
                    [
                        v("ssm_conv1d_q.weight", d * kd)?,
                        v("ssm_conv1d_k.weight", d * kd)?,
                        v("ssm_conv1d_v.weight", d * vd)?,
                    ]
                    .concat()
                } else {
                    v("ssm_conv1d.weight", d * (2 * kd + vd))?
                },
                alpha: match raon {
                    Some(r) => vec![m("ssm_f_a.weight", ne, r.rank)?, m("ssm_f_b.weight", r.rank, kd)?],
                    None => vec![m("ssm_alpha.weight", ne, self.hv)?],
                },
                rda: raon.map(|_| m("ssm_rda.weight", ne, self.hv)).transpose()?,
                beta: m("ssm_beta.weight", ne, self.hv)?,
                a: v("ssm_a", self.hv)?,
                dt: v("ssm_dt.bias", if raon.is_some() { kd } else { self.hv })?,
                gate: m(if raon.is_some() { "ssm_g.weight" } else { "attn_gate.weight" }, ne, vd)?,
                norm: v("ssm_norm.weight", self.v_dim)?,
                out: m(if raon.is_some() { "attn_output.weight" } else { "ssm_out.weight" }, vd, ne)?,
            }))
        } else {
            let od = self.n_head * self.value_dim;
            Mixer::Mla(Box::new(Mla {
                q_a: m("attn_q_a.weight", ne, self.q_rank)?,
                q_norm: self.norm(g, &p("attn_q_a_norm"), self.q_rank)?,
                q_b: m("attn_q_b.weight", self.q_rank, self.n_head * self.key_dim)?,
                kv_a: m("attn_kv_a_mqa.weight", ne, self.latent + self.n_rot)?,
                kv_norm: self.norm(g, &p("attn_kv_a_norm"), self.latent)?,
                k_b: self.mats(g, &p("attn_k_b.weight"), self.nope(), self.latent, self.n_head)?,
                v_b: self.mats(g, &p("attn_v_b.weight"), self.latent, self.value_dim, self.n_head)?,
                gate: m("attn_gate.weight", ne, od)?,
                out: m("attn_output.weight", od, ne)?,
            }))
        };
        let glu = |suffix: &str, ff: usize| -> Result<[TensorInfo; 3], EngineError> {
            Ok([
                m(&format!("ffn_gate{suffix}.weight"), ne, ff)?,
                m(&format!("ffn_up{suffix}.weight"), ne, ff)?,
                m(&format!("ffn_down{suffix}.weight"), ff, ne)?,
            ])
        };
        let ffn = if il < self.n_dense {
            Ffn::Dense(Box::new(glu("", self.n_ff)?))
        } else {
            let (ff, n) = (self.n_ff_exp, self.n_expert);
            Ffn::Moe(Box::new(Moe {
                router: m("ffn_gate_inp.weight", ne, n)?,
                bias: v("exp_probs_b.bias", n)?,
                experts: [
                    self.mats(g, &p("ffn_gate_exps.weight"), ne, ff, n)?,
                    self.mats(g, &p("ffn_up_exps.weight"), ne, ff, n)?,
                    self.mats(g, &p("ffn_down_exps.weight"), ff, ne, n)?,
                ],
                shared: (self.n_ff_shexp > 0).then(|| glu("_shexp", self.n_ff_shexp)).transpose()?,
            }))
        };
        let router = |s: &str| -> Result<(Vec<f32>, Vec<f32>), EngineError> {
            let b = [v(&format!("hc_{s}_base.weight"), 17)?, v(&format!("hc_{s}_scale.weight"), 4)?].concat();
            Ok((v(&format!("hc_{s}_fn.weight"), 17 * 4 * ne)?, b))
        };
        let post = |s: &str| self.gated_norms.then(|| self.norm(g, &p(s), ne)).transpose();
        Ok(Layer {
            norms: [self.norm(g, &p("attn_norm"), ne)?, self.norm(g, &p("ffn_norm"), ne)?],
            post: [post("post_attention_norm")?, post("post_ffw_norm")?],
            routers: self
                .streams
                .map(|_| Ok::<_, EngineError>([router("attn")?, router("ffn")?]))
                .transpose()?,
            mixer,
            ffn,
        })
    }
}

/// RMS norm; with a gate, `v = rms_norm(x) * w` becomes `v * 2 sigmoid(down silu(up v))`.
pub(crate) struct Norm {
    pub w: Vec<f32>,
    pub gate: Option<(Vec<f32>, Vec<f32>)>,
}

impl Norm {
    fn apply(&self, x: &[f32], eps: f32, mul: f32) -> Vec<f32> {
        let mut y = vec![0.0; x.len()];
        ops::rms_norm(x, &self.w, &mut y, eps);
        if let Some((up, down)) = &self.gate {
            let h: Vec<f32> = up
                .chunks(x.len())
                .map(|u| {
                    let v = dot(u, &y);
                    v * sigmoid(v)
                })
                .collect();
            for (y, d) in y.iter_mut().zip(down.chunks(GATE_RANK)) {
                *y *= 2.0 * sigmoid(dot(d, &h));
            }
        }
        y.iter_mut().for_each(|y| *y *= mul);
        y
    }
}

pub(crate) struct Delta {
    /// One matrix for q, k and v, or one each.
    pub qkv: Vec<TensorInfo>,
    pub conv: Vec<f32>,
    /// The decay's projection: one matrix, or two of low rank.
    pub alpha: Vec<TensorInfo>,
    pub beta: TensorInfo,
    pub rda: Option<TensorInfo>,
    pub a: Vec<f32>,
    pub dt: Vec<f32>,
    pub gate: TensorInfo,
    pub norm: Vec<f32>,
    pub out: TensorInfo,
}

pub(crate) struct Mla {
    pub q_a: TensorInfo,
    pub q_norm: Norm,
    pub q_b: TensorInfo,
    pub kv_a: TensorInfo,
    pub kv_norm: Norm,
    pub k_b: TensorInfo,
    pub v_b: TensorInfo,
    pub gate: TensorInfo,
    pub out: TensorInfo,
}

pub(crate) enum Mixer {
    Delta(Box<Delta>),
    Mla(Box<Mla>),
}

pub(crate) struct Moe {
    pub router: TensorInfo,
    pub bias: Vec<f32>,
    /// Gate, up, down.
    pub experts: [TensorInfo; 3],
    pub shared: Option<[TensorInfo; 3]>,
}

pub(crate) enum Ffn {
    Dense(Box<[TensorInfo; 3]>),
    Moe(Box<Moe>),
}

/// The tensors of a layer, checked against the sizes in the metadata. `[0]` belongs to the mixer, `[1]` to the FFN.
pub(crate) struct Layer {
    pub norms: [Norm; 2],
    pub post: [Option<Norm>; 2],
    /// Weight `[17][4 n_embd]`, and the 17 bias and 4 scale values.
    pub routers: Option<[(Vec<f32>, Vec<f32>); 2]>,
    pub mixer: Mixer,
    pub ffn: Ffn,
}

fn mv(g: &GgufFile, t: &TensorInfo, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0; t.n_rows()];
    gemv(t.ty, g.tensor_data(t), x, &mut y, t.n_cols(), t.n_rows());
    y
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn glu(g: &GgufFile, [gate, up, down]: &[TensorInfo; 3], act: Act, x: &[f32]) -> Vec<f32> {
    let mut h = mv(g, gate, x);
    act.apply(&mut h, &mv(g, up, x));
    mv(g, down, &h)
}

/// The routed experts `ids` (`n_used` per row of `x`) with their weights `ws`, summed per row.
pub(crate) fn cpu_experts(g: &GgufFile, experts: &[TensorInfo; 3], act: Act, ids: &[u32], ws: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let [ne, ff, n_expert] = [0, 1, 2].map(|i| experts[0].ne[i] as usize);
    let used = ids.len() / rows.max(1);
    let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
    for (i, (&e, &w)) in ids.iter().zip(ws).enumerate() {
        if let Some(l) = by_expert.get_mut(e as usize) {
            l.push((i / used, w));
        }
    }
    let run = |t: &TensorInfo, e: usize, x: &[f32], n: usize| {
        let (k, m) = (t.ne[0] as usize, t.ne[1] as usize);
        let raw = g.tensor_data(t);
        let slice = raw.len() / n_expert;
        let mut y = vec![0.0f32; m * n];
        gemv::gemm_serial(t.ty, &raw[e * slice..(e + 1) * slice], x, &mut y, k, m, n);
        y
    };
    let parts: Vec<(usize, Vec<f32>)> = (0..n_expert)
        .into_par_iter()
        .filter(|&e| !by_expert[e].is_empty())
        .map(|e| {
            let n = by_expert[e].len();
            let xs: Vec<f32> = by_expert[e]
                .iter()
                .flat_map(|&(t, _)| x[t * ne..(t + 1) * ne].iter().copied())
                .collect();
            let mut h = run(&experts[0], e, &xs, n);
            act.apply(&mut h, &run(&experts[1], e, &xs, n));
            debug_assert_eq!(h.len(), n * ff);
            (e, run(&experts[2], e, &h, n))
        })
        .collect();
    let mut out = vec![0.0f32; rows * ne];
    for (e, y) in &parts {
        for (&(t, w), y) in by_expert[*e].iter().zip(y.chunks(ne)) {
            out[t * ne..(t + 1) * ne].iter_mut().zip(y).for_each(|(o, y)| *o += w * y);
        }
    }
    out
}

/// Input of a block from the four streams, and what `merge` needs afterwards: a weight for the block's output and the
/// combination matrix `[to][from]`. See `helmert_streams.comp`.
fn route(s: &[f32], (w, b): &(Vec<f32>, Vec<f32>), (eps, magnitude): (f32, f32)) -> (Vec<f32>, [f32; 4], [[f32; 4]; 4]) {
    let n = s.len() / 4;
    let rms = 1.0 / (dot(s, s) / s.len() as f32 + eps).sqrt();
    let z: Vec<f32> = w
        .chunks(4 * n)
        .enumerate()
        .map(|(i, w)| dot(w, s) * rms * b[17 + (i / 4).min(2)] + b[i])
        .collect();
    let helmert = |i: usize, j: usize| {
        let d = 1.0 / (((j + 1) * (j + 2)) as f32).sqrt();
        match i {
            _ if i <= j => d,
            _ if i == j + 1 => -((j + 1) as f32) * d,
            _ => 0.0,
        }
    };
    let id = |i: usize, j: usize| if i == j { 1.0f32 } else { 0.0 };
    let base = |i: usize, j: usize| 0.5 * id(i, j) + 0.125;
    let mut e = [[0.0f32; 4]; 4];
    let mut over = 0.0f32;
    for (i, row) in e.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            for q in 0..9 {
                *v += helmert(i, q / 3) * helmert(j, q % 3) * z[8 + q];
            }
            over = over.max(-*v / base(i, j));
        }
    }
    let eta = sigmoid(b[20]);
    for (i, row) in e.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let phi = base(i, j) + *v / (1.0 + over);
            *v = id(i, j) + eta * (phi - id(i, j));
        }
    }
    let mut x = vec![0.0f32; n];
    for (s, z) in s.chunks(n).zip(&z) {
        let p = sigmoid(*z);
        x.iter_mut().zip(s).for_each(|(x, s)| *x += p * s);
    }
    (x, [4, 5, 6, 7].map(|i| magnitude * sigmoid(z[i])), e)
}

fn merge(s: &mut [f32], out: &[f32], post: &[f32; 4], comb: &[[f32; 4]; 4]) {
    let n = out.len();
    for i in 0..n {
        let old = [0, 1, 2, 3].map(|j| s[j * n + i]);
        for j in 0..4 {
            s[j * n + i] = dot(&comb[j], &old) + post[j] * out[i];
        }
    }
}

pub struct DeltaMlaCpuExec {
    g: Arc<GgufFile>,
    cfg: DeltaMlaCfg,
    max_ctx: usize,
    layers: Vec<Layer>,
    embd: TensorInfo,
    output: TensorInfo,
    output_norm: Norm,
    /// Per delta layer: conv history `[d_conv - 1][channels]` and state `[value head][value][d_state]`.
    states: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per MLA layer: `[position][latent + n_rot]`, grown as needed.
    kv: Vec<Vec<f32>>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

impl DeltaMlaCpuExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = DeltaMlaCfg::from_gguf(&g)?;
        let layers = (0..cfg.n_layer()).map(|l| cfg.layer(&g, l)).collect::<Result<Vec<_>, _>>()?;
        let embd = cfg.mat(&g, "token_embd.weight", cfg.n_embd, cfg.n_vocab)?;
        let output = match g.tensor("output.weight") {
            Some(_) => cfg.mat(&g, "output.weight", cfg.n_embd, cfg.n_vocab)?,
            None => embd.clone(),
        };
        let state = (vec![0.0; (cfg.d_conv - 1) * cfg.conv_channels()], vec![0.0; cfg.state_len()]);
        Ok(Self {
            states: vec![state; cfg.n_layer() - cfg.n_mla()],
            kv: vec![Vec::new(); cfg.n_mla()],
            output_norm: cfg.norm(&g, "output_norm", cfg.n_embd)?,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            max_ctx: max_ctx.min(cfg.n_ctx).max(1),
            embd,
            output,
            layers,
            cfg,
            g,
        })
    }
}

impl DeltaMlaCfg {
    fn delta_step(&self, g: &GgufFile, l: &Delta, (hist, state): &mut (Vec<f32>, Vec<f32>), x: &[f32]) -> Vec<f32> {
        let raw = l.qkv.iter().map(|t| mv(g, t, x)).collect::<Vec<_>>().concat();
        let mut mixed = vec![0.0f32; raw.len()];
        ops::ssm_conv_silu(&raw, &l.conv, hist, &mut mixed, raw.len(), self.d_conv);
        let (d, vd, kd) = (self.d_state, self.v_dim, self.kd());
        let alpha = l.alpha[1..].iter().fold(mv(g, &l.alpha[0], x), |a, t| mv(g, t, &a));
        let beta = mv(g, &l.beta, x);
        let rda = l.rda.as_ref().map(|t| mv(g, t, x));
        let mut y = vec![0.0f32; self.vd()];
        y.par_chunks_mut(vd)
            .zip(state.par_chunks_mut(vd * d))
            .enumerate()
            .for_each(|(h, (y, s))| {
                let kh = h / (self.hv / self.hk);
                let (q, k) = (&mixed[kh * d..(kh + 1) * d], &mixed[kd + kh * d..kd + (kh + 1) * d]);
                let v = &mixed[2 * kd + h * vd..2 * kd + (h + 1) * vd];
                let unit = |x: &[f32]| match self.vector_decay {
                    Some(_) => 1.0 / dot(x, x).sqrt().max(1e-6),
                    None => 1.0 / (dot(x, x) + 1e-6).sqrt(),
                };
                let decay: Vec<f32> = match self.vector_decay {
                    Some(r) => (h * d..(h + 1) * d)
                        .map(|i| (r.lower * sigmoid(-l.a[h] * (alpha[i] + l.dt[i]))).exp())
                        .collect(),
                    None => vec![(softplus(alpha[h] + l.dt[h]) * l.a[h]).exp(); d],
                };
                let write = rda
                    .as_ref()
                    .map_or(1.0, |r| (softplus(-beta[h]) - softplus(-(beta[h] + r[h]))).exp());
                let (qs, ks, b) = (unit(q) / (d as f32).sqrt(), unit(k), sigmoid(beta[h]));
                for ((y, v), s) in y.iter_mut().zip(v).zip(s.chunks_mut(d)) {
                    s.iter_mut().zip(&decay).for_each(|(s, d)| *s *= d);
                    let delta = (v * write - dot(s, k) * ks) * b * ks;
                    s.iter_mut().zip(k).for_each(|(s, k)| *s += delta * k);
                    *y = dot(s, q) * qs;
                }
            });
        let gate = mv(g, &l.gate, x);
        let mut out = vec![0.0f32; y.len()];
        for (y, o) in y.chunks(vd).zip(out.chunks_mut(vd)) {
            ops::rms_norm(y, &l.norm, o, self.eps);
        }
        out.iter_mut().zip(&gate).for_each(|(o, z)| *o *= self.delta_scale * sigmoid(*z));
        mv(g, &l.out, &out)
    }

    fn rotate(&self, x: &mut [f32], pos: usize) {
        for (i, p) in x.chunks_mut(2).enumerate() {
            let y = &self.yarn;
            let mut freq = self.rope_base.powf(-2.0 * i as f32 / self.n_rot as f32);
            let factor = self.kernel_rope_factor();
            if factor > 1.0 {
                let ramp = if (y.high - y.low).abs() < 1e-6 {
                    if (i as f32) < y.low {
                        0.0
                    } else {
                        1.0
                    }
                } else {
                    ((i as f32 - y.low) / (y.high - y.low)).clamp(0.0, 1.0)
                };
                freq *= (1.0 - ramp) + ramp / factor;
            }
            let (s, c) = (pos as f32 * freq).sin_cos();
            let (s, c) = (s * y.rope_mscale, c * y.rope_mscale);
            (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
        }
    }

    fn mla_step(&self, g: &GgufFile, l: &Mla, kv: &mut Vec<f32>, x: &[f32], pos: usize) -> Vec<f32> {
        let (lat, nope, w) = (self.latent, self.nope(), self.latent + self.n_rot);
        let q = l.q_norm.apply(&mv(g, &l.q_a, x), self.latent_eps, self.latent_scale.0);
        let mut q = mv(g, &l.q_b, &q);
        let raw = mv(g, &l.kv_a, x);
        kv.resize((pos + 1) * w, 0.0);
        let row = &mut kv[pos * w..];
        row[..lat].copy_from_slice(&l.kv_norm.apply(&raw[..lat], self.latent_eps, self.latent_scale.1));
        row[lat..].copy_from_slice(&raw[lat..]);
        self.rotate(&mut row[lat..], pos);
        let (kb, vb) = (g.tensor_data(&l.k_b), g.tensor_data(&l.v_b));
        let (ks, vs) = (kb.len() / self.n_head, vb.len() / self.n_head);
        let vd = self.value_dim;
        let mut y = vec![0.0f32; self.n_head * vd];
        y.par_chunks_mut(vd)
            .zip(q.par_chunks_mut(self.key_dim))
            .enumerate()
            .for_each(|(h, (y, q))| {
                self.rotate(&mut q[nope..], pos);
                let mut query = vec![0.0f32; w];
                gemv::gemm_serial(l.k_b.ty, &kb[h * ks..(h + 1) * ks], &q[..nope], &mut query[..lat], nope, lat, 1);
                query[lat..].copy_from_slice(&q[nope..]);
                let mut p: Vec<f32> = kv.chunks(w).map(|k| dot(&query, k) * self.yarn.kq_scale).collect();
                let top = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                p.iter_mut().for_each(|p| *p = (*p - top).exp());
                let sum: f32 = p.iter().sum();
                let mut v = vec![0.0f32; lat];
                for (p, k) in p.iter().zip(kv.chunks(w)) {
                    v.iter_mut().zip(k).for_each(|(v, k)| *v += p / sum * k);
                }
                gemv::gemm_serial(l.v_b.ty, &vb[h * vs..(h + 1) * vs], &v, y, lat, vd, 1);
            });
        y.iter_mut().zip(mv(g, &l.gate, x)).for_each(|(y, z)| *y *= sigmoid(z));
        mv(g, &l.out, &y)
    }

    /// The experts of a token and their weights.
    fn pick(&self, logits: &[f32], bias: &[f32]) -> (Vec<u32>, Vec<f32>) {
        let p: Vec<f32> = logits.iter().map(|l| sigmoid(*l)).collect();
        let mut ids: Vec<u32> = (0..p.len() as u32).collect();
        let key = |i: u32| p[i as usize] + bias[i as usize];
        ids.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        ids.truncate(self.n_used);
        let sum: f32 = ids.iter().map(|&i| p[i as usize]).sum();
        let ws = ids.iter().map(|&i| p[i as usize] / sum * self.exp_scale).collect();
        (ids, ws)
    }

    fn ffn_step(&self, g: &GgufFile, l: &Ffn, x: &[f32]) -> Vec<f32> {
        match l {
            Ffn::Dense(t) => glu(g, t, self.act, x),
            Ffn::Moe(m) => {
                let (ids, ws) = self.pick(&mv(g, &m.router, x), &m.bias);
                let mut y = cpu_experts(g, &m.experts, self.act, &ids, &ws, x, 1);
                if let Some(t) = &m.shared {
                    ops::add(&mut y, &glu(g, t, self.act, x));
                }
                y
            }
        }
    }
}

impl Executor for DeltaMlaCpuExec {
    fn name(&self) -> String {
        format!("cpu ({})", self.cfg.arch)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for (c, s) in &mut self.states {
            c.fill(0.0);
            s.fill(0.0);
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
        }
        let (c, g) = (&self.cfg, &*self.g);
        let ne = c.n_embd;
        let rb = self.embd.row_bytes();
        let at = token as usize * rb;
        let mut x = vec![0.0f32; ne];
        dequantize_row(self.embd.ty, &g.tensor_data(&self.embd)[at..at + rb], &mut x, ne);
        if c.streams.is_some() {
            x = x.repeat(4);
        }
        let (mut n_delta, mut n_mla) = (0, 0);
        for l in &self.layers {
            for part in 0..2 {
                let routed = l.routers.as_ref().zip(c.streams).map(|(r, s)| route(&x, &r[part], s));
                let cur = l.norms[part].apply(routed.as_ref().map_or(&x, |r| &r.0), c.eps, 1.0);
                let mut y = match (&l.mixer, part) {
                    (_, 1) => c.ffn_step(g, &l.ffn, &cur),
                    (Mixer::Delta(d), _) => {
                        n_delta += 1;
                        c.delta_step(g, d, &mut self.states[n_delta - 1], &cur)
                    }
                    (Mixer::Mla(m), _) => {
                        n_mla += 1;
                        c.mla_step(g, m, &mut self.kv[n_mla - 1], &cur, pos)
                    }
                };
                if let Some(n) = &l.post[part] {
                    y = n.apply(&y, c.eps, 1.0);
                }
                match &routed {
                    Some((_, post, comb)) => merge(&mut x, &y, post, comb),
                    None => ops::add(&mut x, &y),
                }
            }
        }
        if c.streams.is_some() {
            x = (0..ne).map(|i| (0..4).map(|s| x[s * ne + i]).sum::<f32>() / 4.0).collect();
        }
        self.last_hidden = self.output_norm.apply(&x, c.eps, 1.0);
        if out.logits {
            let t = &self.output;
            gemv(t.ty, g.tensor_data(t), &self.last_hidden, &mut self.last_logits, ne, c.n_vocab);
            if c.logit_cap > 0.0 {
                self.last_logits
                    .iter_mut()
                    .for_each(|l| *l = (*l / c.logit_cap).tanh() * c.logit_cap);
            }
        }
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}
