//! CPU reference executor and shared configuration for NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`, e.g.
//! Nemotron 3 Nano 30B-A3B).
//!
//! Architecture summary (llama.cpp `src/models/nemotron-h.cpp` + `mamba-base.cpp`): every block is
//! `x += op(rms_norm(x))` with exactly one op per block, read from the per-layer GGUF arrays:
//! - `attention.head_count_kv[i] > 0`: GQA attention without positional encoding and without QK-norm.
//! - `feed_forward_length[i] > 0`: squared-ReLU FFN (no gate matrix), either dense (`ffn_up` / `ffn_down`) or routed
//!   experts (sigmoid router with `exp_probs_b` selection bias, normalized weights times `expert_weights_scale`) plus a
//!   shared expert.
//! - otherwise Mamba2: `ssm_in` -> `z | xBC | dt`, causal conv (+ bias, SiLU) on `xBC`, a selective scan with one scalar
//!   decay per head, `y = (scan + D x) * silu(z)`, RMS norm per group of `d_inner / n_group`, `ssm_out`.

use std::collections::HashMap;
use std::sync::Arc;

use ocak_cpu::{gemv, ops};
use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};

use crate::exec::{EngineError, Executor, Out};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NhKind {
    Mamba,
    Attn,
    Ffn,
}

#[derive(Clone, Debug)]
pub struct NemotronHCfg {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub kinds: Vec<NhKind>,
    pub head_count_kv: Vec<usize>,
    pub n_ff: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub exp_scale: f32,
    pub exp_norm: bool,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_head: usize,
    pub ssm_n_group: usize,
    pub eps: f32,
    pub n_ctx: usize,
}

impl NemotronHCfg {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let arch = g
            .architecture()
            .ok_or_else(|| EngineError::Unsupported("nemotron_h: no architecture".into()))?
            .to_string();
        let req = |k: &str| {
            g.arch_u64(k)
                .ok_or_else(|| EngineError::Unsupported(format!("{arch}: missing {arch}.{k}")))
        };
        let n_layer = req("block_count")? as usize;
        let n_embd = req("embedding_length")? as usize;
        let n_head = g
            .arch_u64("attention.head_count")
            .or_else(|| {
                g.ints(&format!("{arch}.attention.head_count"))
                    .and_then(|a| a.iter().copied().max().map(|v| v as u64))
            })
            .ok_or_else(|| EngineError::Unsupported(format!("{arch}: missing attention.head_count")))? as usize;
        let head_dim = g
            .arch_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        let n_vocab = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported(format!("{arch}: missing token_embd.weight")))?
            .n_rows();
        let int_arr = |k: &str| -> Vec<usize> {
            if let Some(a) = g.ints(&format!("{arch}.{k}")) {
                a.iter().take(n_layer).map(|&v| v.max(0) as usize).collect()
            } else {
                vec![g.arch_u64(k).map(|v| v as usize).unwrap_or(0); n_layer]
            }
        };
        let head_count_kv = int_arr("attention.head_count_kv");
        let n_ff = int_arr("feed_forward_length");
        if head_count_kv.len() != n_layer || n_ff.len() != n_layer {
            return Err(EngineError::Unsupported(format!("{arch}: per-layer array length mismatch")));
        }
        let kinds: Vec<NhKind> = (0..n_layer)
            .map(|i| {
                if head_count_kv[i] > 0 {
                    NhKind::Attn
                } else if n_ff[i] > 0 {
                    NhKind::Ffn
                } else {
                    NhKind::Mamba
                }
            })
            .collect();
        let n_expert = g.arch_u64("expert_count").unwrap_or(0) as usize;
        // Scalar, or one count per layer (Nemotron 3.5 Bolt: 9 on MoE layers, 0 elsewhere); every MoE layer must agree.
        let n_used = match g.ints(&format!("{arch}.expert_used_count")) {
            Some(a) => {
                let used: Vec<usize> = a.iter().filter(|&&v| v > 0).map(|&v| v as usize).collect();
                if used.windows(2).any(|w| w[0] != w[1]) {
                    return Err(EngineError::Unsupported(format!("{arch}: per-layer expert_used_count differs")));
                }
                used.first().copied().unwrap_or(0)
            }
            None => g.arch_u64("expert_used_count").unwrap_or(0) as usize,
        };
        if n_expert > 512 || n_used > n_expert {
            return Err(EngineError::Unsupported(format!("{arch}: {n_expert} experts / {n_used} used")));
        }
        let n_ff_exp = g.arch_u64("expert_feed_forward_length").map(|v| v as usize).unwrap_or(0);
        let n_ff_shexp = g.arch_u64("expert_shared_feed_forward_length").map(|v| v as usize).unwrap_or(0);
        let exp_scale = g
            .arch_f64("expert_weights_scale")
            .map(|v| v as f32)
            .filter(|&v| v != 0.0)
            .unwrap_or(1.0);
        let exp_norm = g.get_bool(&format!("{arch}.expert_weights_norm")).unwrap_or(false);
        let grouped =
            |k: &str| g.ints(&format!("{arch}.{k}")).is_some_and(|a| a.iter().any(|&v| v > 1)) || g.arch_u64(k).is_some_and(|v| v > 1);
        if grouped("expert_group_count") || grouped("expert_group_used_count") {
            return Err(EngineError::Unsupported(format!("{arch}: grouped expert routing")));
        }
        let ssm_d_conv = req("ssm.conv_kernel")? as usize;
        let ssm_d_inner = req("ssm.inner_size")? as usize;
        let ssm_d_state = req("ssm.state_size")? as usize;
        let ssm_n_head = req("ssm.time_step_rank")? as usize;
        let ssm_n_group = req("ssm.group_count")? as usize;
        if ssm_d_conv < 2
            || ssm_n_head == 0
            || ssm_n_group == 0
            || !ssm_d_inner.is_multiple_of(ssm_n_head)
            || !ssm_d_inner.is_multiple_of(ssm_n_group)
            || !ssm_n_head.is_multiple_of(ssm_n_group)
        {
            return Err(EngineError::Unsupported(format!("{arch}: invalid ssm dimensions")));
        }
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let n_ctx = g.arch_u64("context_length").unwrap_or(4096) as usize;
        Ok(Self {
            arch,
            n_layer,
            n_embd,
            n_vocab,
            n_head,
            head_dim,
            kinds,
            head_count_kv,
            n_ff,
            n_expert,
            n_used,
            n_ff_exp,
            n_ff_shexp,
            exp_scale,
            exp_norm,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_n_head,
            ssm_n_group,
            eps,
            n_ctx,
        })
    }

    /// Conv channels of a Mamba2 layer: `x | B | C`.
    #[inline]
    pub fn conv_channels(&self) -> usize {
        self.ssm_d_inner + 2 * self.ssm_n_group * self.ssm_d_state
    }

    /// Width of `ssm_in`'s output: `z | xBC | dt`.
    #[inline]
    pub fn in_proj_width(&self) -> usize {
        self.ssm_d_inner + self.conv_channels() + self.ssm_n_head
    }

    #[inline]
    pub fn ssm_head_dim(&self) -> usize {
        self.ssm_d_inner / self.ssm_n_head
    }

    pub fn n_attn_layers(&self) -> usize {
        self.kinds.iter().filter(|&&k| k == NhKind::Attn).count()
    }

    pub fn n_mamba_layers(&self) -> usize {
        self.kinds.iter().filter(|&&k| k == NhKind::Mamba).count()
    }
}

/// `log(1 + exp(x))` as llama.cpp's `ggml_compute_softplus_f32`.
#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn relu2(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

/// Scalar output scales of matmul weights: `X.scale` (one float) next to `X.weight`, keyed by the weight's name.
/// Per-expert scales are not supported.
pub(crate) fn weight_scales(g: &GgufFile) -> Result<HashMap<String, f32>, EngineError> {
    let mut m = HashMap::new();
    for t in &g.tensors {
        let Some(base) = t.name.strip_suffix(".scale") else { continue };
        let w = format!("{base}.weight");
        if g.tensor(&w).is_none() {
            continue;
        }
        let v = g.tensor_to_f32(t);
        if v.len() != 1 {
            return Err(EngineError::Unsupported(format!("nemotron_h: {} has {} scales", t.name, v.len())));
        }
        m.insert(w, v[0]);
    }
    Ok(m)
}

fn req_t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("nemotron_h: missing tensor {name}")))
}

fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let t = req_t(g, name)?;
    Ok(g.tensor_to_f32(&t))
}

#[allow(clippy::large_enum_variant)]
enum CpuOp {
    Mamba {
        ssm_in: TensorInfo,
        conv_w: Vec<f32>,
        conv_b: Vec<f32>,
        dt_b: Vec<f32>,
        a: Vec<f32>,
        d: Vec<f32>,
        norm: Vec<f32>,
        ssm_out: TensorInfo,
        idx: usize,
    },
    Attn {
        wq: TensorInfo,
        wk: TensorInfo,
        wv: TensorInfo,
        wo: TensorInfo,
        n_kv: usize,
        idx: usize,
    },
    Dense {
        up: TensorInfo,
        down: TensorInfo,
    },
    Moe {
        gate_inp: TensorInfo,
        exp_probs_b: Option<Vec<f32>>,
        latent_down: Option<TensorInfo>,
        latent_up: Option<TensorInfo>,
        up_exps: TensorInfo,
        down_exps: TensorInfo,
        up_shexp: Option<TensorInfo>,
        down_shexp: Option<TensorInfo>,
    },
}

struct CpuLayer {
    norm: Vec<f32>,
    op: CpuOp,
}

struct MambaState {
    /// Conv history `[d_conv - 1][channels]`, oldest first.
    conv: Vec<f32>,
    /// Scan state `[n_head][head_dim][d_state]`.
    ssm: Vec<f32>,
}

struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct NemotronHCpuExec {
    g: Arc<GgufFile>,
    cfg: NemotronHCfg,
    max_ctx: usize,
    tok_embd: TensorInfo,
    output_norm: Vec<f32>,
    output: TensorInfo,
    layers: Vec<CpuLayer>,
    mamba: Vec<MambaState>,
    kv: Vec<KvCache>,
    /// Per-tensor output scales (`X.scale` next to `X.weight`, e.g. NVFP4 projections of Nemotron 3.5 Bolt).
    scales: HashMap<String, f32>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

impl NemotronHCpuExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemotronHCfg::from_gguf(&g)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let tok_embd = req_t(&g, "token_embd.weight")?;
        let output = g.tensor("output.weight").cloned().unwrap_or_else(|| tok_embd.clone());
        let output_norm = req_f32(&g, "output_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let (mut n_mamba, mut n_attn) = (0usize, 0usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let op = match cfg.kinds[i] {
                NhKind::Mamba => {
                    let conv_b = match g.tensor(&p("ssm_conv1d.bias")) {
                        Some(t) => g.tensor_to_f32(t),
                        None => vec![0.0; cfg.conv_channels()],
                    };
                    let op = CpuOp::Mamba {
                        ssm_in: req_t(&g, &p("ssm_in.weight"))?,
                        conv_w: req_f32(&g, &p("ssm_conv1d.weight"))?,
                        conv_b,
                        dt_b: req_f32(&g, &p("ssm_dt.bias"))?,
                        a: req_f32(&g, &p("ssm_a"))?,
                        d: req_f32(&g, &p("ssm_d"))?,
                        norm: req_f32(&g, &p("ssm_norm.weight"))?,
                        ssm_out: req_t(&g, &p("ssm_out.weight"))?,
                        idx: n_mamba,
                    };
                    n_mamba += 1;
                    op
                }
                NhKind::Attn => {
                    let op = CpuOp::Attn {
                        wq: req_t(&g, &p("attn_q.weight"))?,
                        wk: req_t(&g, &p("attn_k.weight"))?,
                        wv: req_t(&g, &p("attn_v.weight"))?,
                        wo: req_t(&g, &p("attn_output.weight"))?,
                        n_kv: cfg.head_count_kv[i],
                        idx: n_attn,
                    };
                    n_attn += 1;
                    op
                }
                NhKind::Ffn => {
                    if g.tensor(&p("ffn_gate_inp.weight")).is_some() {
                        CpuOp::Moe {
                            gate_inp: req_t(&g, &p("ffn_gate_inp.weight"))?,
                            exp_probs_b: g.tensor(&p("exp_probs_b.bias")).map(|t| g.tensor_to_f32(t)),
                            latent_down: g.tensor(&p("ffn_latent_down.weight")).cloned(),
                            latent_up: g.tensor(&p("ffn_latent_up.weight")).cloned(),
                            up_exps: req_t(&g, &p("ffn_up_exps.weight"))?,
                            down_exps: req_t(&g, &p("ffn_down_exps.weight"))?,
                            up_shexp: g.tensor(&p("ffn_up_shexp.weight")).cloned(),
                            down_shexp: g.tensor(&p("ffn_down_shexp.weight")).cloned(),
                        }
                    } else {
                        CpuOp::Dense {
                            up: req_t(&g, &p("ffn_up.weight"))?,
                            down: req_t(&g, &p("ffn_down.weight"))?,
                        }
                    }
                }
            };
            layers.push(CpuLayer {
                norm: req_f32(&g, &p("attn_norm.weight"))?,
                op,
            });
        }
        let ch = cfg.conv_channels();
        let mamba = (0..n_mamba)
            .map(|_| MambaState {
                conv: vec![0.0; (cfg.ssm_d_conv - 1) * ch],
                ssm: vec![0.0; cfg.ssm_d_inner * cfg.ssm_d_state],
            })
            .collect();
        let kv = cfg
            .kinds
            .iter()
            .zip(&cfg.head_count_kv)
            .filter(|(k, _)| **k == NhKind::Attn)
            .map(|(_, &nkv)| KvCache {
                k: vec![0.0; max_ctx * nkv * cfg.head_dim],
                v: vec![0.0; max_ctx * nkv * cfg.head_dim],
            })
            .collect();
        let scales = weight_scales(&g)?;
        Ok(Self {
            g,
            scales,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            cfg,
            max_ctx,
            tok_embd,
            output_norm,
            output,
            layers,
            mamba,
            kv,
        })
    }

    fn mv(&self, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
        gemv(ti.ty, self.g.tensor_data(ti), x, y, ti.n_cols(), ti.n_rows());
        if let Some(&s) = self.scales.get(&ti.name) {
            y.iter_mut().for_each(|v| *v *= s);
        }
    }

    /// One Mamba2 step for a single token; `cur` is the normed input, `out` receives `ssm_out`'s result.
    #[allow(clippy::too_many_arguments)]
    fn mamba_step(&mut self, li: usize, cur: &[f32], out: &mut [f32]) {
        let c = self.cfg.clone();
        let CpuOp::Mamba {
            ssm_in,
            conv_w,
            conv_b,
            dt_b,
            a,
            d,
            norm,
            ssm_out,
            idx,
        } = &self.layers[li].op
        else {
            unreachable!()
        };
        let (di, ch, nh, ng, ds, kc) = (
            c.ssm_d_inner,
            c.conv_channels(),
            c.ssm_n_head,
            c.ssm_n_group,
            c.ssm_d_state,
            c.ssm_d_conv,
        );
        let hd = c.ssm_head_dim();
        let mut zxbcdt = vec![0.0f32; c.in_proj_width()];
        self.mv(ssm_in, cur, &mut zxbcdt);
        let (z, rest) = zxbcdt.split_at(di);
        let (xbc_raw, dt) = rest.split_at(ch);

        let st = &mut self.mamba[*idx];
        // Causal conv over the history plus this token, + bias, SiLU.
        let mut xbc = vec![0.0f32; ch];
        for ci in 0..ch {
            let mut acc = conv_b[ci];
            for tap in 0..kc - 1 {
                acc += st.conv[tap * ch + ci] * conv_w[ci * kc + tap];
            }
            acc += xbc_raw[ci] * conv_w[ci * kc + kc - 1];
            xbc[ci] = acc / (1.0 + (-acc).exp());
        }
        if kc > 2 {
            st.conv.copy_within(ch.., 0);
        }
        st.conv[(kc - 2) * ch..].copy_from_slice(xbc_raw);

        let (x, bc) = xbc.split_at(di);
        let (bm, cm) = bc.split_at(ng * ds);
        let heads_per_group = nh / ng;
        let mut y = vec![0.0f32; di];
        for h in 0..nh {
            let dt_sp = softplus(dt[h] + dt_b[h]);
            let da = (dt_sp * a[h]).exp();
            let gi = h / heads_per_group;
            let bg = &bm[gi * ds..(gi + 1) * ds];
            let cg = &cm[gi * ds..(gi + 1) * ds];
            for i in 0..hd {
                let ii = h * hd + i;
                let x_dt = x[ii] * dt_sp;
                let row = &mut st.ssm[ii * ds..(ii + 1) * ds];
                let mut sum = 0.0f32;
                for s in 0..ds {
                    let v = row[s] * da + bg[s] * x_dt;
                    row[s] = v;
                    sum += v * cg[s];
                }
                y[ii] = sum + x[ii] * d[h];
            }
        }
        for i in 0..di {
            let zv = z[i];
            y[i] *= zv / (1.0 + (-zv).exp());
        }
        let gs = di / ng;
        let mut normed = vec![0.0f32; di];
        for gi in 0..ng {
            let r = gi * gs..(gi + 1) * gs;
            ops::rms_norm(&y[r.clone()], &norm[r.clone()], &mut normed[r], c.eps);
        }
        self.mv(ssm_out, &normed, out);
    }
}

impl Executor for NemotronHCpuExec {
    fn name(&self) -> String {
        format!("cpu ({})", self.cfg.arch)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for st in &mut self.mamba {
            st.conv.fill(0.0);
            st.ssm.fill(0.0);
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
        }
        let ne = self.cfg.n_embd;
        let mut x = vec![0.0f32; ne];
        {
            let data = self.g.tensor_data(&self.tok_embd);
            let rb = self.tok_embd.ty.row_bytes(ne).unwrap_or(0);
            let r = token as usize;
            dequantize_row(self.tok_embd.ty, &data[r * rb..(r + 1) * rb], &mut x, ne);
        }
        let mut cur = vec![0.0f32; ne];
        let mut upd = vec![0.0f32; ne];
        for li in 0..self.cfg.n_layer {
            ops::rms_norm(&x, &self.layers[li].norm, &mut cur, self.cfg.eps);
            upd.fill(0.0);
            match &self.layers[li].op {
                CpuOp::Mamba { .. } => self.mamba_step(li, &cur, &mut upd),
                CpuOp::Attn { wq, wk, wv, wo, n_kv, idx } => {
                    let (hd, nh, nkv) = (self.cfg.head_dim, self.cfg.n_head, *n_kv);
                    let kvd = nkv * hd;
                    let mut q = vec![0.0f32; nh * hd];
                    let mut k = vec![0.0f32; kvd];
                    let mut v = vec![0.0f32; kvd];
                    self.mv(wq, &cur, &mut q);
                    self.mv(wk, &cur, &mut k);
                    self.mv(wv, &cur, &mut v);
                    let cache = &mut self.kv[*idx];
                    cache.k[pos * kvd..(pos + 1) * kvd].copy_from_slice(&k);
                    cache.v[pos * kvd..(pos + 1) * kvd].copy_from_slice(&v);
                    let cache = &self.kv[*idx];
                    let scale = 1.0 / (hd as f32).sqrt();
                    let group = nh / nkv.max(1);
                    let mut att = vec![0.0f32; nh * hd];
                    let mut sc = vec![0.0f32; pos + 1];
                    for h in 0..nh {
                        let kh = h / group;
                        let qh = &q[h * hd..(h + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (p, s) in sc.iter_mut().enumerate() {
                            let kp = &cache.k[p * kvd + kh * hd..p * kvd + (kh + 1) * hd];
                            *s = qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(*s);
                        }
                        let mut sum = 0.0f32;
                        for s in &mut sc {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let oh = &mut att[h * hd..(h + 1) * hd];
                        for (p, &s) in sc.iter().enumerate() {
                            let w = s / sum;
                            let vp = &cache.v[p * kvd + kh * hd..p * kvd + (kh + 1) * hd];
                            for i in 0..hd {
                                oh[i] += w * vp[i];
                            }
                        }
                    }
                    self.mv(wo, &att, &mut upd);
                }
                CpuOp::Dense { up, down } => {
                    let mut u = vec![0.0f32; up.n_rows()];
                    self.mv(up, &cur, &mut u);
                    u.iter_mut().for_each(|v| *v = relu2(*v));
                    self.mv(down, &u, &mut upd);
                }
                CpuOp::Moe {
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    up_exps,
                    down_exps,
                    up_shexp,
                    down_shexp,
                } => {
                    let c = &self.cfg;
                    let n_exp = gate_inp.n_rows();
                    let mut logits = vec![0.0f32; n_exp];
                    self.mv(gate_inp, &cur, &mut logits);
                    let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    let mut order: Vec<(usize, f32)> = (0..n_exp)
                        .map(|e| (e, probs[e] + exp_probs_b.as_ref().map_or(0.0, |b| b[e])))
                        .collect();
                    order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    order.truncate(c.n_used);
                    let wsum: f32 = order.iter().map(|&(e, _)| probs[e]).sum();
                    let mult = if c.exp_norm { c.exp_scale / (wsum + 1e-20) } else { c.exp_scale };
                    // Latent MoE (Bolt): the routed experts work in `moe_latent_size` dims between two projections.
                    let xin = match latent_down {
                        Some(ld) => {
                            let mut l = vec![0.0f32; ld.n_rows()];
                            self.mv(ld, &cur, &mut l);
                            l
                        }
                        None => cur.clone(),
                    };
                    let (din, nf) = (up_exps.ne[0] as usize, up_exps.ne[1] as usize);
                    let dout = down_exps.ne[1] as usize;
                    let ud = self.g.tensor_data(up_exps);
                    let dd = self.g.tensor_data(down_exps);
                    let (us, dsl) = (ud.len() / n_exp, dd.len() / n_exp);
                    let mut eu = vec![0.0f32; nf];
                    let mut ed = vec![0.0f32; dout];
                    let mut acc = vec![0.0f32; dout];
                    for &(e, _) in &order {
                        gemv(up_exps.ty, &ud[e * us..(e + 1) * us], &xin, &mut eu, din, nf);
                        eu.iter_mut().for_each(|v| *v = relu2(*v));
                        gemv(down_exps.ty, &dd[e * dsl..(e + 1) * dsl], &eu, &mut ed, nf, dout);
                        let w = probs[e] * mult;
                        for i in 0..dout {
                            acc[i] += w * ed[i];
                        }
                    }
                    match latent_up {
                        Some(lu) => self.mv(lu, &acc, &mut upd),
                        None => upd.copy_from_slice(&acc),
                    }
                    if let (Some(us), Some(ds)) = (up_shexp, down_shexp) {
                        let mut su = vec![0.0f32; us.n_rows()];
                        let mut sd = vec![0.0f32; ne];
                        self.mv(us, &cur, &mut su);
                        su.iter_mut().for_each(|v| *v = relu2(*v));
                        self.mv(ds, &su, &mut sd);
                        ops::add(&mut upd, &sd);
                    }
                }
            }
            ops::add(&mut x, &upd);
        }
        ops::rms_norm(&x, &self.output_norm, &mut self.last_hidden, self.cfg.eps);
        if out.logits {
            let (g, o) = (&self.g, &self.output);
            gemv(
                o.ty,
                g.tensor_data(o),
                &self.last_hidden,
                &mut self.last_logits,
                o.n_cols(),
                o.n_rows(),
            );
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
