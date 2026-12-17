//! CPU reference executor and shared configuration for Mistral 5 (`nemochonk`, e.g. NemoChonk-Nano-95B-A7B-Preview).
//!
//! Architecture summary (matching llama.cpp PR #35028 `src/models/nemochonk.cpp`):
//! - 3-stream static hyper-connections (`hc_attn_{read,write,mix}`, `hc_ffn_{read,write,mix}`,
//!   `hc_moe_read`, `hc_head_read`).
//! - Hybrid mixer: 32 Gated Delta Product (GDP, `r = 3` Householder micro-steps, `d = 128`, `v = 64`)
//!   layers + 8 MQA layers (`head_count_kv = 1`, `head_dim = 256`, no RoPE) with Lightning sparse indexer.
//! - FFN: soft-capped squared ReLU (`max(0, 16 * tanh(x / 16))^2`), either dense (`up + down`) or
//!   Latent MoE (`768`-dim latent space, 512 experts, top-10 sigmoid router with bias + 1 shared expert).

use std::sync::Arc;

use ocak_cpu::{gemv, ops};
use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};

use crate::exec::{EngineError, Executor, Out};

#[derive(Clone, Debug)]
pub struct NemoChonkCfg {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub head_count_kv: Vec<usize>,
    pub n_ff: Vec<usize>,
    pub n_ff_exp: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub moe_latent: usize,
    pub exp_scale: f32,
    pub exp_norm: bool,
    pub router_bias_on_logits: bool,
    pub ssm_n_group: usize,
    pub ssm_d_state: usize,
    pub ssm_d_inner: usize,
    pub ssm_v_dim: usize,
    pub ssm_d_conv: usize,
    pub ssm_r: usize,
    pub ssm_decay_min: f32,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub eps: f32,
    pub ln_eps: f32,
    pub relu_clamp: f32,
    pub n_ctx: usize,
}

impl NemoChonkCfg {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let req = |k: &str| {
            g.arch_u64(k)
                .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing nemochonk.{k}")))
        };
        let n_layer = req("block_count")? as usize;
        let n_embd = req("embedding_length")? as usize;
        let n_head = req("attention.head_count")? as usize;
        let head_dim = req("attention.key_length")? as usize;
        let n_vocab = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("nemochonk: missing token_embd.weight".into()))?
            .n_rows();

        let int_arr = |k: &str, default_val: usize| -> Vec<usize> {
            if let Some(a) = g.ints(&format!("nemochonk.{k}")) {
                a.iter().take(n_layer).map(|&v| v.max(0) as usize).collect()
            } else {
                vec![g.arch_u64(k).map(|v| v as usize).unwrap_or(default_val); n_layer]
            }
        };
        let head_count_kv = int_arr("attention.head_count_kv", 0);
        let n_ff = int_arr("feed_forward_length", 0);
        let n_ff_exp = int_arr("expert_feed_forward_length", 0);
        if head_count_kv.len() != n_layer || n_ff.len() != n_layer || n_ff_exp.len() != n_layer {
            return Err(EngineError::Unsupported("nemochonk: per-layer array length mismatch".into()));
        }

        let n_expert = req("expert_count")? as usize;
        let n_used = req("expert_used_count")? as usize;
        let moe_latent = req("moe_latent_size")? as usize;
        let exp_scale = g.arch_f64("expert_weights_scale").unwrap_or(1.0) as f32;
        let exp_norm = g.get_bool("nemochonk.expert_weights_norm").unwrap_or(true);
        let bias_space = g.arch_str("router_bias_space").unwrap_or("score");
        let router_bias_on_logits = match bias_space {
            "score" => false,
            "logit" => true,
            other => {
                return Err(EngineError::Unsupported(format!(
                    "nemochonk: unsupported router_bias_space '{other}'"
                )));
            }
        };

        let ssm_n_group = req("ssm.group_count")? as usize;
        let ssm_d_state = req("ssm.state_size")? as usize;
        let ssm_d_inner = req("ssm.inner_size")? as usize;
        let ssm_d_conv = req("ssm.conv_kernel")? as usize;
        let ssm_decay_min = g.arch_f64("ssm.decay_min").unwrap_or(0.0) as f32;
        let ssm_v_dim = ssm_d_inner / ssm_n_group.max(1);
        let ssm_r = 3usize;
        if ssm_n_group == 0 || ssm_d_state == 0 || ssm_d_state > 128 || ssm_v_dim * ssm_n_group != ssm_d_inner {
            return Err(EngineError::Unsupported("nemochonk: invalid ssm dimensions".into()));
        }

        let idx_n_head = req("attention.indexer.head_count")? as usize;
        let idx_head_dim = req("attention.indexer.key_length")? as usize;
        let idx_top_k = req("attention.indexer.top_k")? as usize;
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let ln_eps = g.arch_f64("attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        let n_ctx = g.arch_u64("context_length").unwrap_or(4096) as usize;

        Ok(Self {
            n_layer,
            n_embd,
            n_vocab,
            n_head,
            head_dim,
            head_count_kv,
            n_ff,
            n_ff_exp,
            n_expert,
            n_used,
            moe_latent,
            exp_scale,
            exp_norm,
            router_bias_on_logits,
            ssm_n_group,
            ssm_d_state,
            ssm_d_inner,
            ssm_v_dim,
            ssm_d_conv,
            ssm_r,
            ssm_decay_min,
            idx_n_head,
            idx_head_dim,
            idx_top_k,
            eps,
            ln_eps,
            relu_clamp: 16.0,
            n_ctx,
        })
    }

    #[inline]
    pub fn is_recr(&self, il: usize) -> bool {
        self.head_count_kv[il] == 0
    }

    pub fn n_mqa_layers(&self) -> usize {
        self.head_count_kv.iter().filter(|&&kv| kv > 0).count()
    }

    pub fn n_gdp_layers(&self) -> usize {
        self.head_count_kv.iter().filter(|&&kv| kv == 0).count()
    }

    #[inline]
    pub fn gdp_conv_channels(&self) -> usize {
        let hd = self.ssm_n_group * self.ssm_d_state;
        let hv = self.ssm_d_inner;
        hd + self.ssm_r * (hd + hv)
    }
}

#[inline]
pub(crate) fn relu2_clamp_scalar(x: f32, limit: f32) -> f32 {
    let v = if limit > 0.0 { limit * (x / limit).tanh() } else { x };
    let r = v.max(0.0);
    r * r
}

fn layer_norm_cpu(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn req_t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing tensor {name}")))
}

fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let t = req_t(g, name)?;
    Ok(g.tensor_to_f32(&t))
}

fn req_arr3(g: &GgufFile, name: &str) -> Result<[f32; 3], EngineError> {
    let v = req_f32(g, name)?;
    if v.len() != 3 {
        return Err(EngineError::Unsupported(format!("{name}: expected 3 floats, got {}", v.len())));
    }
    Ok([v[0], v[1], v[2]])
}

fn req_arr9(g: &GgufFile, name: &str) -> Result<[f32; 9], EngineError> {
    let v = req_f32(g, name)?;
    if v.len() != 9 {
        return Err(EngineError::Unsupported(format!("{name}: expected 9 floats, got {}", v.len())));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]])
}

enum CpuMixer {
    Gdp {
        wq: TensorInfo,
        wk: TensorInfo,
        wv: TensorInfo,
        wo: TensorInfo,
        wg: TensorInfo,
        ssm_conv1d: Vec<f32>,
        ssm_alpha: TensorInfo,
        ssm_beta: TensorInfo,
        ssm_a: Vec<f32>,
        ssm_dt_b: Vec<f32>,
        ssm_norm: Vec<f32>,
        gdp_idx: usize,
    },
    Mqa {
        wq: TensorInfo,
        wk: TensorInfo,
        wv: TensorInfo,
        wo: TensorInfo,
        idx_q_norm: Vec<f32>,
        idx_q_norm_b: Vec<f32>,
        idx_k_norm: Vec<f32>,
        idx_k_norm_b: Vec<f32>,
        idx_q_b: TensorInfo,
        idx_k: TensorInfo,
        idx_proj: TensorInfo,
        mqa_idx: usize,
    },
}

#[allow(clippy::large_enum_variant)]
enum CpuFfn {
    None,
    Dense {
        ffn_norm: Vec<f32>,
        hc_read: [f32; 3],
        hc_write: [f32; 3],
        hc_mix: [f32; 9],
        up: TensorInfo,
        down: TensorInfo,
    },
    Moe {
        ffn_norm: Vec<f32>,
        hc_read: [f32; 3],
        hc_write: [f32; 3],
        hc_mix: [f32; 9],
        hc_moe_read: [f32; 3],
        pre_exp_norm: Vec<f32>,
        gate_inp: TensorInfo,
        exp_probs_b: Vec<f32>,
        latent_down: TensorInfo,
        latent_up: TensorInfo,
        routed_norm: Vec<f32>,
        up_exps: TensorInfo,
        down_exps: TensorInfo,
        up_shexp: TensorInfo,
        down_shexp: TensorInfo,
        n_ff_exp: usize,
    },
}

struct CpuLayer {
    attn_norm: Vec<f32>,
    hc_attn_read: [f32; 3],
    hc_attn_write: [f32; 3],
    hc_attn_mix: [f32; 9],
    mixer: CpuMixer,
    ffn: CpuFfn,
}

struct GdpState {
    /// Conv history: `[d_conv - 1, channels]`
    conv: Vec<f32>,
    /// Recurrent state: `[n_group, v_dim, d_state]`
    state: Vec<f32>,
}

struct MqaCache {
    k: Vec<f32>,
    v: Vec<f32>,
    idx_k: Vec<f32>,
}

pub struct NemoChonkCpuExec {
    g: Arc<GgufFile>,
    cfg: NemoChonkCfg,
    max_ctx: usize,
    tok_embd: TensorInfo,
    output_norm: Vec<f32>,
    hc_head_read: [f32; 3],
    output: TensorInfo,
    layers: Vec<CpuLayer>,
    gdp_states: Vec<GdpState>,
    mqa_caches: Vec<MqaCache>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

impl NemoChonkCpuExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemoChonkCfg::from_gguf(&g)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let tok_embd = req_t(&g, "token_embd.weight")?;
        let output = req_t(&g, "output.weight")?;
        let output_norm = req_f32(&g, "output_norm.weight")?;
        let hc_head_read = req_arr3(&g, "hc_head_read.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut gdp_idx = 0usize;
        let mut mqa_idx = 0usize;

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let attn_norm = req_f32(&g, &p("attn_norm.weight"))?;
            let hc_attn_read = req_arr3(&g, &p("hc_attn_read.weight"))?;
            let hc_attn_write = req_arr3(&g, &p("hc_attn_write.weight"))?;
            let hc_attn_mix = req_arr9(&g, &p("hc_attn_mix.weight"))?;

            let mixer = if cfg.is_recr(i) {
                let ssm_a = g
                    .tensor(&p("ssm_a.weight"))
                    .or_else(|| g.tensor(&p("ssm_a")))
                    .map(|ti| g.tensor_to_f32(ti))
                    .ok_or_else(|| EngineError::Unsupported(format!("missing {}", p("ssm_a"))))?;
                let m = CpuMixer::Gdp {
                    wq: req_t(&g, &p("attn_q.weight"))?,
                    wk: req_t(&g, &p("attn_k.weight"))?,
                    wv: req_t(&g, &p("attn_v.weight"))?,
                    wo: req_t(&g, &p("attn_output.weight"))?,
                    wg: req_t(&g, &p("attn_gate.weight"))?,
                    ssm_conv1d: req_f32(&g, &p("ssm_conv1d.weight"))?,
                    ssm_alpha: req_t(&g, &p("ssm_alpha.weight"))?,
                    ssm_beta: req_t(&g, &p("ssm_beta.weight"))?,
                    ssm_a,
                    ssm_dt_b: req_f32(&g, &p("ssm_dt.bias"))?,
                    ssm_norm: req_f32(&g, &p("ssm_norm.weight"))?,
                    gdp_idx,
                };
                gdp_idx += 1;
                m
            } else {
                let m = CpuMixer::Mqa {
                    wq: req_t(&g, &p("attn_q.weight"))?,
                    wk: req_t(&g, &p("attn_k.weight"))?,
                    wv: req_t(&g, &p("attn_v.weight"))?,
                    wo: req_t(&g, &p("attn_output.weight"))?,
                    idx_q_norm: req_f32(&g, &p("indexer.q_norm.weight"))?,
                    idx_q_norm_b: req_f32(&g, &p("indexer.q_norm.bias"))?,
                    idx_k_norm: req_f32(&g, &p("indexer.k_norm.weight"))?,
                    idx_k_norm_b: req_f32(&g, &p("indexer.k_norm.bias"))?,
                    idx_q_b: req_t(&g, &p("indexer.attn_q_b.weight"))?,
                    idx_k: req_t(&g, &p("indexer.attn_k.weight"))?,
                    idx_proj: req_t(&g, &p("indexer.proj.weight"))?,
                    mqa_idx,
                };
                mqa_idx += 1;
                m
            };

            let ffn = if cfg.n_ff[i] == 0 && cfg.n_ff_exp[i] == 0 {
                CpuFfn::None
            } else if cfg.n_ff_exp[i] == 0 {
                CpuFfn::Dense {
                    ffn_norm: req_f32(&g, &p("ffn_norm.weight"))?,
                    hc_read: req_arr3(&g, &p("hc_ffn_read.weight"))?,
                    hc_write: req_arr3(&g, &p("hc_ffn_write.weight"))?,
                    hc_mix: req_arr9(&g, &p("hc_ffn_mix.weight"))?,
                    up: req_t(&g, &p("ffn_up.weight"))?,
                    down: req_t(&g, &p("ffn_down.weight"))?,
                }
            } else {
                CpuFfn::Moe {
                    ffn_norm: req_f32(&g, &p("ffn_norm.weight"))?,
                    hc_read: req_arr3(&g, &p("hc_ffn_read.weight"))?,
                    hc_write: req_arr3(&g, &p("hc_ffn_write.weight"))?,
                    hc_mix: req_arr9(&g, &p("hc_ffn_mix.weight"))?,
                    hc_moe_read: req_arr3(&g, &p("hc_moe_read.weight"))?,
                    pre_exp_norm: req_f32(&g, &p("ffn_pre_exp_norm.weight"))?,
                    gate_inp: req_t(&g, &p("ffn_gate_inp.weight"))?,
                    exp_probs_b: req_f32(&g, &p("exp_probs_b.bias"))?,
                    latent_down: req_t(&g, &p("ffn_latent_down.weight"))?,
                    latent_up: req_t(&g, &p("ffn_latent_up.weight"))?,
                    routed_norm: req_f32(&g, &p("ffn_routed_norm.weight"))?,
                    up_exps: req_t(&g, &p("ffn_up_exps.weight"))?,
                    down_exps: req_t(&g, &p("ffn_down_exps.weight"))?,
                    up_shexp: req_t(&g, &p("ffn_up_shexp.weight"))?,
                    down_shexp: req_t(&g, &p("ffn_down_shexp.weight"))?,
                    n_ff_exp: cfg.n_ff_exp[i],
                }
            };

            layers.push(CpuLayer {
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn,
            });
        }

        let conv_ch = cfg.gdp_conv_channels();
        let state_len = cfg.ssm_n_group * cfg.ssm_v_dim * cfg.ssm_d_state;
        let gdp_states = (0..gdp_idx)
            .map(|_| GdpState {
                conv: vec![0.0; (cfg.ssm_d_conv - 1) * conv_ch],
                state: vec![0.0; state_len],
            })
            .collect();
        let mqa_caches = (0..mqa_idx)
            .map(|_| MqaCache {
                k: vec![0.0; max_ctx * cfg.head_dim],
                v: vec![0.0; max_ctx * cfg.head_dim],
                idx_k: vec![0.0; max_ctx * cfg.idx_head_dim],
            })
            .collect();

        Ok(Self {
            g,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            cfg,
            max_ctx,
            tok_embd,
            output_norm,
            hc_head_read,
            output,
            layers,
            gdp_states,
            mqa_caches,
        })
    }

    fn mv_g(g: &GgufFile, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
        gemv(ti.ty, g.tensor_data(ti), x, y, ti.n_cols(), ti.n_rows());
    }

    fn mv(&self, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
        Self::mv_g(&self.g, ti, x, y);
    }

    fn hc3_read(streams: &[f32], ne: usize, w: [f32; 3], out: &mut [f32]) {
        for i in 0..ne {
            out[i] = w[0] * streams[i] + w[1] * streams[ne + i] + w[2] * streams[2 * ne + i];
        }
    }

    fn hc3_write(streams: &mut [f32], ne: usize, mix: [f32; 9], w: [f32; 3], upd: &[f32]) {
        for i in 0..ne {
            let s0 = streams[i];
            let s1 = streams[ne + i];
            let s2 = streams[2 * ne + i];
            let u = upd[i];
            streams[i] = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w[0] * u;
            streams[ne + i] = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w[1] * u;
            streams[2 * ne + i] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w[2] * u;
        }
    }
}

impl Executor for NemoChonkCpuExec {
    fn name(&self) -> String {
        "cpu (nemochonk)".into()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for st in &mut self.gdp_states {
            st.conv.fill(0.0);
            st.state.fill(0.0);
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
        }
        let c = &self.cfg;
        let ne = c.n_embd;

        // 1. Token embedding replicated across the 3 hyper-connection streams.
        let mut x0 = vec![0.0f32; ne];
        let embd_data = self.g.tensor_data(&self.tok_embd);
        let rb = self.tok_embd.ty.row_bytes(ne).unwrap_or(0);
        let r = token as usize;
        dequantize_row(self.tok_embd.ty, &embd_data[r * rb..(r + 1) * rb], &mut x0, ne);
        let mut streams = vec![0.0f32; 3 * ne];
        streams[..ne].copy_from_slice(&x0);
        streams[ne..2 * ne].copy_from_slice(&x0);
        streams[2 * ne..].copy_from_slice(&x0);

        let mut tmp = vec![0.0f32; ne];
        let mut cur = vec![0.0f32; ne];
        let mut shortcut = vec![0.0f32; ne];
        let mut upd = vec![0.0f32; ne];

        for li in 0..c.n_layer {
            let l = &self.layers[li];
            Self::hc3_read(&streams, ne, l.hc_attn_read, &mut tmp);
            ops::rms_norm(&tmp, &l.attn_norm, &mut cur, c.eps);

            let has_shortcut = if let CpuFfn::Moe {
                hc_moe_read, pre_exp_norm, ..
            } = &l.ffn
            {
                Self::hc3_read(&streams, ne, *hc_moe_read, &mut tmp);
                ops::rms_norm(&tmp, pre_exp_norm, &mut shortcut, c.eps);
                true
            } else {
                false
            };

            match &l.mixer {
                CpuMixer::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    ssm_conv1d,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_b,
                    ssm_norm,
                    gdp_idx,
                } => {
                    let h = c.ssm_n_group;
                    let d = c.ssm_d_state;
                    let vd = c.ssm_v_dim;
                    let r = c.ssm_r;
                    let hd_tot = h * d;
                    let hv_tot = h * vd;
                    let ch = c.gdp_conv_channels();
                    let mut qkv = vec![0.0f32; ch];
                    self.mv(wq, &cur, &mut qkv[..hd_tot]);
                    self.mv(wk, &cur, &mut qkv[hd_tot..hd_tot * (1 + r)]);
                    self.mv(wv, &cur, &mut qkv[hd_tot * (1 + r)..]);

                    // Conv1d (k = 4) + SiLU
                    let st = &mut self.gdp_states[*gdp_idx];
                    let k_conv = c.ssm_d_conv;
                    let mut mixed = vec![0.0f32; ch];
                    for ci in 0..ch {
                        let mut acc = 0.0f32;
                        for tap in 0..(k_conv - 1) {
                            acc += st.conv[tap * ch + ci] * ssm_conv1d[ci * k_conv + tap];
                        }
                        acc += qkv[ci] * ssm_conv1d[ci * k_conv + (k_conv - 1)];
                        mixed[ci] = acc / (1.0 + (-acc).exp());
                    }
                    // Shift conv history
                    for tap in 0..(k_conv - 2) {
                        st.conv.copy_within((tap + 1) * ch..(tap + 2) * ch, tap * ch);
                    }
                    st.conv[(k_conv - 2) * ch..].copy_from_slice(&qkv);

                    let mut alpha = vec![0.0f32; h];
                    let mut beta = vec![0.0f32; h * r];
                    Self::mv_g(&self.g, ssm_alpha, &cur, &mut alpha);
                    Self::mv_g(&self.g, ssm_beta, &cur, &mut beta);

                    let mut gdp_out = vec![0.0f32; hv_tot];
                    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
                    for hh in 0..h {
                        let ab = alpha[hh] + ssm_dt_b[hh];
                        let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
                        let mut g_val = sp * ssm_a[hh];
                        if c.ssm_decay_min < 0.0 {
                            g_val = g_val.clamp(c.ssm_decay_min, 0.0);
                        }
                        let decay = g_val.exp();

                        let q_sl = &mixed[hh * d..(hh + 1) * d];
                        let qq: f32 = q_sl.iter().map(|&v| v * v).sum();
                        let q_scl = (1.0 / (qq + 1e-6).sqrt()) * inv_sqrt_d;

                        for sr in 0..r {
                            let k_off = hd_tot + (sr * h + hh) * d;
                            let v_off = hd_tot * (1 + r) + (sr * h + hh) * vd;
                            let k_sl = &mixed[k_off..k_off + d];
                            let v_sl = &mixed[v_off..v_off + vd];
                            let kk: f32 = k_sl.iter().map(|&v| v * v).sum();
                            let k_scl = 1.0 / (kk + 1e-6).sqrt();
                            let b_step = 1.0 / (1.0 + (-beta[sr * h + hh]).exp());
                            let g_step = if sr == 0 { decay } else { 1.0 };

                            for j in 0..vd {
                                let row = &mut st.state[(hh * vd + j) * d..(hh * vd + j + 1) * d];
                                let mut sk = 0.0f32;
                                for i in 0..d {
                                    sk += row[i] * k_sl[i];
                                }
                                let dj = (v_sl[j] - g_step * sk * k_scl) * b_step;
                                let kd = k_scl * dj;
                                for i in 0..d {
                                    row[i] = g_step * row[i] + k_sl[i] * kd;
                                }
                            }
                        }
                        for j in 0..vd {
                            let row = &st.state[(hh * vd + j) * d..(hh * vd + j + 1) * d];
                            let mut sq = 0.0f32;
                            for i in 0..d {
                                sq += row[i] * q_sl[i];
                            }
                            gdp_out[hh * vd + j] = sq * q_scl;
                        }
                    }

                    // out = rms_norm_per_head(out * silu(wg @ cur)) * ssm_norm
                    let mut gate = vec![0.0f32; hv_tot];
                    self.mv(wg, &cur, &mut gate);
                    for i in 0..hv_tot {
                        let gv = gate[i];
                        gdp_out[i] *= gv / (1.0 + (-gv).exp());
                    }
                    let mut normed = vec![0.0f32; hv_tot];
                    for hh in 0..h {
                        let r0 = hh * vd..(hh + 1) * vd;
                        ops::rms_norm(&gdp_out[r0.clone()], &ssm_norm[r0.clone()], &mut normed[r0], c.eps);
                    }
                    self.mv(wo, &normed, &mut upd);
                }
                CpuMixer::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_q_b,
                    idx_k,
                    idx_proj,
                    mqa_idx,
                } => {
                    let hd = c.head_dim;
                    let nh = c.n_head;
                    let mut q = vec![0.0f32; nh * hd];
                    let mut k = vec![0.0f32; hd];
                    let mut v = vec![0.0f32; hd];
                    self.mv(wq, &cur, &mut q);
                    self.mv(wk, &cur, &mut k);
                    self.mv(wv, &cur, &mut v);

                    // Indexer key
                    let idim = c.idx_head_dim;
                    let inh = c.idx_n_head;
                    let mut ik_raw = vec![0.0f32; idim];
                    let mut ik = vec![0.0f32; idim];
                    self.mv(idx_k, &cur, &mut ik_raw);
                    layer_norm_cpu(&ik_raw, idx_k_norm, idx_k_norm_b, c.ln_eps, &mut ik);

                    let cache = &mut self.mqa_caches[*mqa_idx];
                    cache.k[pos * hd..(pos + 1) * hd].copy_from_slice(&k);
                    cache.v[pos * hd..(pos + 1) * hd].copy_from_slice(&v);
                    cache.idx_k[pos * idim..(pos + 1) * idim].copy_from_slice(&ik);

                    let n_kv = pos + 1;
                    let selected: Vec<usize> = if n_kv <= c.idx_top_k {
                        (0..n_kv).collect()
                    } else {
                        let mut qn = vec![0.0f32; ne];
                        layer_norm_cpu(&cur, idx_q_norm, idx_q_norm_b, c.ln_eps, &mut qn);
                        let mut iq = vec![0.0f32; inh * idim];
                        let mut iw = vec![0.0f32; inh];
                        Self::mv_g(&self.g, idx_q_b, &qn, &mut iq);
                        Self::mv_g(&self.g, idx_proj, &cur, &mut iw);
                        let wscale = 1.0 / ((idim * inh) as f32).sqrt();
                        for w in &mut iw {
                            *w *= wscale;
                        }
                        let mut scores: Vec<(usize, f32)> = (0..n_kv)
                            .map(|p| {
                                let kp = &cache.idx_k[p * idim..(p + 1) * idim];
                                let mut s = 0.0f32;
                                for h in 0..inh {
                                    let qh = &iq[h * idim..(h + 1) * idim];
                                    let d: f32 = qh.iter().zip(kp).map(|(a, b)| a * b).sum();
                                    s += iw[h] * d.max(0.0);
                                }
                                (p, s)
                            })
                            .collect();
                        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        scores.truncate(c.idx_top_k);
                        scores.into_iter().map(|(p, _)| p).collect()
                    };

                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut attn_out = vec![0.0f32; nh * hd];
                    let mut logits_a = vec![0.0f32; selected.len()];
                    for h in 0..nh {
                        let qh = &q[h * hd..(h + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (si, &p) in selected.iter().enumerate() {
                            let kp = &cache.k[p * hd..(p + 1) * hd];
                            let dot: f32 = qh.iter().zip(kp).map(|(a, b)| a * b).sum();
                            let v_s = dot * scale;
                            logits_a[si] = v_s;
                            if v_s > mx {
                                mx = v_s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in &mut logits_a {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let inv = 1.0 / sum;
                        let oh = &mut attn_out[h * hd..(h + 1) * hd];
                        for (si, &p) in selected.iter().enumerate() {
                            let w = logits_a[si] * inv;
                            let vp = &cache.v[p * hd..(p + 1) * hd];
                            for i in 0..hd {
                                oh[i] += w * vp[i];
                            }
                        }
                    }
                    self.mv(wo, &attn_out, &mut upd);
                }
            }

            Self::hc3_write(&mut streams, ne, l.hc_attn_mix, l.hc_attn_write, &upd);

            match &l.ffn {
                CpuFfn::None => {}
                CpuFfn::Dense {
                    ffn_norm,
                    hc_read,
                    hc_write,
                    hc_mix,
                    up,
                    down,
                } => {
                    Self::hc3_read(&streams, ne, *hc_read, &mut tmp);
                    ops::rms_norm(&tmp, ffn_norm, &mut cur, c.eps);
                    let mut u = vec![0.0f32; up.n_rows()];
                    self.mv(up, &cur, &mut u);
                    for v in &mut u {
                        *v = relu2_clamp_scalar(*v, c.relu_clamp);
                    }
                    self.mv(down, &u, &mut upd);
                    Self::hc3_write(&mut streams, ne, *hc_mix, *hc_write, &upd);
                }
                CpuFfn::Moe {
                    ffn_norm,
                    hc_read,
                    hc_write,
                    hc_mix,
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    routed_norm,
                    up_exps,
                    down_exps,
                    up_shexp,
                    down_shexp,
                    n_ff_exp,
                    ..
                } => {
                    debug_assert!(has_shortcut);
                    Self::hc3_read(&streams, ne, *hc_read, &mut tmp);
                    ops::rms_norm(&tmp, ffn_norm, &mut cur, c.eps);

                    // Router on shortcut
                    let mut r_logits = vec![0.0f32; c.n_expert];
                    self.mv(gate_inp, &shortcut, &mut r_logits);
                    let probs: Vec<f32> = r_logits.iter().map(|&lv| 1.0 / (1.0 + (-lv).exp())).collect();
                    let mut scored: Vec<(usize, f32)> = (0..c.n_expert)
                        .map(|e| {
                            let base = if c.router_bias_on_logits { r_logits[e] } else { probs[e] };
                            (e, base + exp_probs_b[e])
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    scored.truncate(c.n_used);
                    let wsum: f32 = scored.iter().map(|&(e, _)| probs[e]).sum();
                    let mult = if c.exp_norm { c.exp_scale / (wsum + 1e-20) } else { c.exp_scale };

                    // Latent down + routed experts (ReLU² clamp, no gate matrix)
                    let ld = c.moe_latent;
                    let mut lat_in = vec![0.0f32; ld];
                    self.mv(latent_down, &shortcut, &mut lat_in);
                    let mut lat_out = vec![0.0f32; ld];
                    let ud = self.g.tensor_data(up_exps);
                    let dd = self.g.tensor_data(down_exps);
                    let u_slice = ud.len() / c.n_expert;
                    let d_slice = dd.len() / c.n_expert;
                    let mut eu = vec![0.0f32; *n_ff_exp];
                    let mut ed = vec![0.0f32; ld];
                    for &(e, _) in &scored {
                        let w = probs[e] * mult;
                        gemv(up_exps.ty, &ud[e * u_slice..(e + 1) * u_slice], &lat_in, &mut eu, ld, *n_ff_exp);
                        for v in &mut eu {
                            *v = relu2_clamp_scalar(*v, c.relu_clamp);
                        }
                        gemv(down_exps.ty, &dd[e * d_slice..(e + 1) * d_slice], &eu, &mut ed, *n_ff_exp, ld);
                        for i in 0..ld {
                            lat_out[i] += w * ed[i];
                        }
                    }
                    let mut lat_normed = vec![0.0f32; ld];
                    ops::rms_norm(&lat_out, routed_norm, &mut lat_normed, c.eps);
                    self.mv(latent_up, &lat_normed, &mut upd);

                    // Shared expert on cur
                    let mut sh_u = vec![0.0f32; up_shexp.n_rows()];
                    let mut sh_d = vec![0.0f32; ne];
                    self.mv(up_shexp, &cur, &mut sh_u);
                    for v in &mut sh_u {
                        *v = relu2_clamp_scalar(*v, c.relu_clamp);
                    }
                    self.mv(down_shexp, &sh_u, &mut sh_d);
                    ops::add(&mut upd, &sh_d);

                    Self::hc3_write(&mut streams, ne, *hc_mix, *hc_write, &upd);
                }
            }
        }

        Self::hc3_read(&streams, ne, self.hc_head_read, &mut tmp);
        ops::rms_norm(&tmp, &self.output_norm, &mut self.last_hidden, c.eps);
        if out.logits {
            Self::mv_g(&self.g, &self.output, &self.last_hidden, &mut self.last_logits);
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
