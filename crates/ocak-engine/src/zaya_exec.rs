//! CPU reference executor and shared configuration for Zyphra ZAYA1 and ZAYA1.5 (`zaya1`), with the TiDAR draft heads of
//! ZAYA1.5-8B-Diffusion (llama.cpp PRs #32071 and #35031).
//!
//! Every layer is an attention block and a routed FFN with one of 16 experts per token (or none: the "skip" class). The
//! queries and keys pass two short convolutions over the last tokens, and the second value head holds the value of the
//! previous token, so attention has a small recurrent state: the raw q, k and v rows of the last two tokens.
//!
//! TiDAR: the model drafts for itself. A forward pass can carry a canvas, `CANVAS` mask tokens after the last sampled
//! token, whose rows see the context and each other but which nothing else sees. The canvas rows predict the tokens that
//! follow; the next pass verifies them like any draft, so the output does not change.

use std::sync::Arc;

use ocak_cpu::{gemm, gemv, ops};
use ocak_gguf::{quant, quant::dequantize_row, GgmlType, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::exec::{EngineError, Executor, Out};
use crate::nn::gelu_erf;

/// Drafted tokens one pass verifies at most.
pub(crate) const MAX_DRAFTS: usize = 7;
/// Mask tokens of a canvas (the block size the model was trained with).
pub(crate) const CANVAS: usize = 16;

#[derive(Clone, Debug)]
pub struct ZayaCfg {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub theta: f32,
    pub n_exp: usize,
    pub n_ff: usize,
    pub n_router: usize,
    pub eps: f32,
    pub n_ctx: usize,
    pub mask_token: u32,
}

/// KV heads: the current token's value and the previous one's.
pub(crate) const N_KV: usize = 2;

fn bad(why: impl std::fmt::Display) -> EngineError {
    EngineError::Unsupported(format!("zaya1: {why}"))
}

/// A tensor with exactly the dimensions `ne`.
pub(crate) fn req(g: &GgufFile, name: &str, ne: &[usize]) -> Result<TensorInfo, EngineError> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
    let dim = |i: usize| t.ne.get(i).copied().unwrap_or(1);
    if (0..t.ne.len().max(ne.len())).any(|i| dim(i) != ne.get(i).copied().unwrap_or(1) as u64) {
        return Err(bad(format!("{name} is {:?}, expected {ne:?}", t.ne)));
    }
    Ok(t.clone())
}

pub(crate) fn req_f32(g: &GgufFile, name: &str, ne: &[usize]) -> Result<Vec<f32>, EngineError> {
    Ok(g.tensor_to_f32(&req(g, name, ne)?))
}

impl ZayaCfg {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let key = |k: &str| g.arch_u64(k).map(|v| v as usize).ok_or_else(|| bad(format!("missing zaya1.{k}")));
        let embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| bad("missing tensor token_embd.weight"))?;
        let head_dim = key("attention.key_length")?;
        let c = Self {
            n_layer: key("block_count")?,
            n_embd: key("embedding_length")?,
            n_vocab: embd.n_rows(),
            n_head: key("attention.head_count")?,
            head_dim,
            n_rot: g.arch_u64("rope.dimension_count").map_or(head_dim, |v| v as usize),
            theta: g.arch_f64("rope.freq_base").unwrap_or(10000.0) as f32,
            n_exp: key("expert_count")?,
            n_ff: key("expert_feed_forward_length")?,
            n_router: key("router_hidden_size")?,
            eps: g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            n_ctx: g.arch_u64("context_length").unwrap_or(4096) as usize,
            mask_token: g.get_u64("tokenizer.ggml.mask_token_id").unwrap_or(4) as u32,
        };
        let sizes = [
            c.n_layer, c.n_embd, c.n_vocab, c.n_head, c.head_dim, c.n_rot, c.n_exp, c.n_ff, c.n_router,
        ];
        if sizes.iter().any(|&n| n == 0 || n > 1 << 20)
            || !c.n_head.is_multiple_of(N_KV)
            || !c.head_dim.is_multiple_of(4)
            || c.head_dim > 256
            || !c.n_rot.is_multiple_of(2)
            || c.n_rot > c.head_dim
            || c.n_exp > 256
            || c.n_layer > 1000
            || c.mask_token as usize >= c.n_vocab
        {
            return Err(bad("invalid layer sizes"));
        }
        if key("attention.head_count_kv")? != N_KV
            || key("attention.value_length")? != head_dim
            || key("expert_used_count")? != 1
            || key("ssm.conv_kernel")? != 2
        {
            return Err(bad(
                "only 2 KV heads of the key size, 1 expert per token and convolutions over 2 tokens",
            ));
        }
        Ok(c)
    }

    /// Channels of the convolutions: the query heads, then the key heads.
    pub fn qk(&self) -> usize {
        (self.n_head + N_KV) * self.head_dim
    }

    /// Values of a raw row: q, k, v. The state of a layer is the last two.
    pub fn raw(&self) -> usize {
        self.qk() + N_KV * self.head_dim
    }
}

/// The f32 vectors and small matrices of a layer.
pub(crate) struct LayerVecs {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// Residual around attention and around the FFN: `x = f(x) * hs + x * res + bias`.
    pub attn_res: [Vec<f32>; 3],
    pub ffn_res: [Vec<f32>; 3],
    /// Depthwise convolution: weight `[channel][2]` (previous, current), bias.
    pub conv: Vec<f32>,
    pub conv_bias: Vec<f32>,
    /// Grouped convolution: weight `[tap][head][out][in]`, bias.
    pub grp: Vec<f32>,
    pub grp_bias: Vec<f32>,
    pub temp: Vec<f32>,
    /// Router: input projection, its share of the previous layer's state (not in the first layer), norm, two hidden
    /// layers, output over the experts and "skip", and the bias on the resulting probabilities.
    pub r_in: (Vec<f32>, Vec<f32>),
    pub r_prev: Option<Vec<f32>>,
    pub r_norm: Vec<f32>,
    pub r_fc1: (Vec<f32>, Vec<f32>),
    pub r_fc2: (Vec<f32>, Vec<f32>),
    pub r_out: Vec<f32>,
    pub r_bias: Vec<f32>,
}

/// The quantized matrices of a layer.
#[derive(Clone)]
pub(crate) struct LayerMats {
    pub q: TensorInfo,
    pub k: TensorInfo,
    pub v: TensorInfo,
    pub out: TensorInfo,
    /// `[expert][2 * n_ff][n_embd]`: gate rows, then up rows.
    pub gate_up: TensorInfo,
    pub down: TensorInfo,
}

pub(crate) fn load_layer(g: &GgufFile, c: &ZayaCfg, l: usize) -> Result<(LayerVecs, LayerMats), EngineError> {
    let (ne, hd, nr) = (c.n_embd, c.head_dim, c.n_router);
    let name = |s: &str| format!("blk.{l}.{s}");
    let f = |s: &str, ne: &[usize]| req_f32(g, &name(s), ne);
    let t = |s: &str, ne: &[usize]| req(g, &name(s), ne);
    let heads = c.n_head + N_KV;
    let linear = |s: &str, i: usize, o: usize| Ok::<_, EngineError>((f(&format!("{s}.weight"), &[i, o])?, f(&format!("{s}.bias"), &[o])?));
    let res = |a: &str, b: &str| {
        Ok::<_, EngineError>([
            f(&format!("{a}.weight"), &[ne])?,
            f(&format!("{b}.weight"), &[ne])?,
            f(&format!("{b}.bias"), &[ne])?,
        ])
    };
    let vecs = LayerVecs {
        attn_norm: f("attn_norm.weight", &[ne])?,
        ffn_norm: f("ffn_norm.weight", &[ne])?,
        attn_res: res("attn_res_scale_hs", "attn_resid_scale")?,
        ffn_res: res("ffn_res_scale_hs", "ffn_resid_scale")?,
        conv: f("ssm_conv1d.weight", &[2, c.qk()])?,
        conv_bias: f("ssm_conv1d.bias", &[c.qk()])?,
        grp: f("cca_conv_grp.weight", &[hd, hd, heads, 2])?,
        grp_bias: f("cca_conv_grp.bias", &[c.qk()])?,
        temp: f("cca_temp.weight", &[N_KV])?,
        r_in: linear("ffn_gate_inp", ne, nr)?,
        r_prev: (l > 0).then(|| f("ffn_router_eda.weight", &[nr])).transpose()?,
        r_norm: f("ffn_router_norm.weight", &[nr])?,
        r_fc1: linear("ffn_router_fc1", nr, nr)?,
        r_fc2: linear("ffn_router_fc2", nr, nr)?,
        r_out: f("ffn_router_out.weight", &[nr, c.n_exp + 1])?,
        r_bias: f("exp_probs_b.bias", &[c.n_exp + 1])?,
    };
    let mats = LayerMats {
        q: t("attn_q.weight", &[ne, c.n_head * hd])?,
        k: t("attn_k.weight", &[ne, N_KV * hd])?,
        v: t("attn_v.weight", &[ne, N_KV * hd])?,
        out: t("attn_output.weight", &[c.n_head * hd, ne])?,
        gate_up: t("ffn_gate_up_exps.weight", &[ne, 2 * c.n_ff, c.n_exp])?,
        down: t("ffn_down_exps.weight", &[c.n_ff, ne, c.n_exp])?,
    };
    Ok((vecs, mats))
}

/// A matrix of the draft heads, `m` rows of `k` values.
pub(crate) struct HeadMat {
    pub ty: GgmlType,
    pub data: Vec<u8>,
    pub k: usize,
}

/// TiDAR draft heads. The logits of a drafted token are `out * h + w2 * w1[previous token]`, with `h` the final-norm
/// state of its canvas row.
pub(crate) struct DraftHeads {
    pub out: HeadMat,
    pub w1: HeadMat,
    pub w2: HeadMat,
}

/// `n` rows of `k` values from `row(i, buf)`, as Q8_0 where the row size allows.
fn head_mat(n: usize, k: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> HeadMat {
    let q8 = k.is_multiple_of(32);
    let rows: Vec<Vec<u8>> = (0..n.div_ceil(1024))
        .into_par_iter()
        .map(|chunk| {
            let mut out = Vec::new();
            let mut buf = vec![0.0f32; k];
            for i in chunk * 1024..((chunk + 1) * 1024).min(n) {
                row(i, &mut buf);
                if q8 {
                    quant::quantize_q8_0(&buf, &mut out);
                } else {
                    out.extend_from_slice(bytemuck::cast_slice(&buf));
                }
            }
            out
        })
        .collect();
    HeadMat {
        ty: if q8 { GgmlType::Q8_0 } else { GgmlType::F32 },
        data: rows.concat(),
        k,
    }
}

/// Whether the model should draft for itself. Off by default: a pass with drafts runs some 18 rows, which pick many
/// different experts, so it costs about 6 plain steps on an RX 6700 XT and gives 2 to 3 tokens. It takes a GPU whose memory
/// is far faster to come out ahead.
pub(crate) fn drafting() -> bool {
    std::env::var("OCAK_ZAYA_DRAFT").is_ok_and(|v| !v.is_empty() && v != "0")
}

impl DraftHeads {
    /// The heads of the model file, else those of `draft-heads.safetensors` (or
    /// `OCAK_ZAYA_HEADS`) beside it.
    pub fn load(g: &GgufFile, c: &ZayaCfg) -> Option<Self> {
        match Self::from_gguf(g, c).or_else(|| Self::from_safetensors(g, c)) {
            Some(Ok(h)) => Some(h),
            Some(Err(e)) => {
                eprintln!("ocak: draft heads not used: {e}");
                None
            }
            None => {
                eprintln!("ocak: no draft heads found (draft-heads.safetensors beside the model)");
                None
            }
        }
    }

    fn from_gguf(g: &GgufFile, c: &ZayaCfg) -> Option<Result<Self, EngineError>> {
        let rank = g.tensor("dspark_markov_w1.weight")?.n_cols();
        g.tensor("tidar_output.weight")?;
        let mat = |name: &str, k: usize| {
            let t = req(g, name, &[k, c.n_vocab])?;
            let rb = t.ty.row_bytes(k).ok_or_else(|| bad(format!("{name} has an unknown row size")))?;
            let raw = g.tensor_data(&t);
            Ok::<_, EngineError>(head_mat(c.n_vocab, k, |i, out| {
                dequantize_row(t.ty, &raw[i * rb..(i + 1) * rb], out, k)
            }))
        };
        let load = || {
            Ok(Self {
                out: mat("tidar_output.weight", c.n_embd)?,
                w1: mat("dspark_markov_w1.weight", rank)?,
                w2: mat("dspark_markov_w2.weight", rank)?,
            })
        };
        Some(load())
    }

    fn from_safetensors(g: &GgufFile, c: &ZayaCfg) -> Option<Result<Self, EngineError>> {
        let path = match std::env::var_os("OCAK_ZAYA_HEADS") {
            Some(p) => std::path::PathBuf::from(p),
            None => g.path.with_file_name("draft-heads.safetensors"),
        };
        let file = std::fs::File::open(&path).ok()?;
        Some(Self::read_safetensors(&file, c).map_err(|e| bad(format!("{}: {e}", path.display()))))
    }

    fn read_safetensors(file: &std::fs::File, c: &ZayaCfg) -> Result<Self, EngineError> {
        use std::io::{Read, Seek, SeekFrom};
        let read = |at: u64, n: usize| -> Result<Vec<u8>, EngineError> {
            let mut f = file;
            if at
                .checked_add(n as u64)
                .is_none_or(|end| f.metadata().map_or(true, |m| end > m.len()))
            {
                return Err(bad("the file is cut off"));
            }
            let mut buf = vec![0u8; n];
            f.seek(SeekFrom::Start(at)).and_then(|_| f.read_exact(&mut buf)).map_err(bad)?;
            Ok(buf)
        };
        let len = u64::from_le_bytes(read(0, 8)?.try_into().unwrap_or_default());
        if len > 1 << 24 {
            return Err(bad("not a safetensors file"));
        }
        let json: serde_json::Value = serde_json::from_slice(&read(8, len as usize)?).map_err(bad)?;
        // Little-endian bf16 values and the shape of a tensor.
        let tensor = |name: &str| -> Result<(Vec<u8>, usize, usize), EngineError> {
            let t = &json[name];
            let num = |v: &serde_json::Value| v.as_u64().filter(|v| *v < 1 << 40).map(|v| v as usize);
            let (rows, cols) = (num(&t["shape"][0]), num(&t["shape"][1]));
            let at = (num(&t["data_offsets"][0]), num(&t["data_offsets"][1]));
            let (Some(rows), Some(cols), (Some(a), Some(b))) = (rows, cols, at) else {
                return Err(bad(format!("no tensor {name}")));
            };
            if t["dtype"] != "BF16" || rows.checked_mul(cols).and_then(|n| n.checked_mul(2)) != b.checked_sub(a) {
                return Err(bad(format!("{name} is not a bf16 matrix")));
            }
            Ok((read(8 + len + a as u64, b - a)?, rows, cols))
        };
        let val = |raw: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32) << 16);
        let (out, w1, w2) = (
            tensor("diffusion_output_layer.weight")?,
            tensor("diffusion_markov_head.w1")?,
            tensor("diffusion_markov_head.w2")?,
        );
        let (nv, rank) = (c.n_vocab, w1.2);
        if out.2 != c.n_embd || w2.1 != rank || rank == 0 || [out.1, w1.1, w2.2].iter().any(|&n| n < nv) {
            return Err(bad("the sizes do not fit the model"));
        }
        let by_row = |t: &(Vec<u8>, usize, usize)| {
            head_mat(nv, t.2, |i, buf| {
                buf.iter_mut().enumerate().for_each(|(j, v)| *v = val(&t.0, i * t.2 + j));
            })
        };
        Ok(Self {
            out: by_row(&out),
            w1: by_row(&w1),
            // `[rank][vocab]` in the file.
            w2: head_mat(nv, rank, |i, buf| {
                buf.iter_mut().enumerate().for_each(|(j, v)| *v = val(&w2.0, j * w2.2 + i));
            }),
        })
    }
}

/// The canvas rows an executor still holds from its last pass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CanvasState {
    /// Mask tokens of a canvas, at most `CANVAS`.
    pub len: usize,
    /// Tokens drafted per pass, at most `MAX_DRAFTS`.
    pub drafts: usize,
    /// Position of the token the canvas followed.
    anchor: Option<usize>,
    /// The next verification runs with a canvas.
    pub attach: bool,
}

impl CanvasState {
    /// The model was trained with 16 mask tokens and 7 drafts; 12 and 5 get about as many tokens accepted per pass and
    /// make a pass cheaper.
    pub fn new() -> Self {
        let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok());
        Self {
            len: env("OCAK_ZAYA_CANVAS").unwrap_or(12).clamp(1, CANVAS),
            drafts: env("OCAK_ZAYA_DRAFTS").unwrap_or(5).clamp(1, MAX_DRAFTS),
            anchor: None,
            attach: false,
        }
    }

    pub fn set(&mut self, anchor: usize) {
        self.anchor = Some(anchor);
    }

    pub fn clear(&mut self) {
        self.anchor = None;
    }

    /// The first canvas row that predicts a token after position `pos`, and how many do, at most `n`: row `c` predicts
    /// position `anchor + 1 + c`.
    pub fn rows(&self, pos: usize, n: usize) -> Option<(usize, usize)> {
        let first = pos.checked_sub(self.anchor?)?;
        (first < self.len).then(|| (first, n.min(self.len - first).min(self.drafts)))
    }
}

/// The rows of a pass: the first token, its canvas (if any), the other tokens. Row `r` follows row `prev(r)`; negative
/// rows are the ones of the state.
#[derive(Clone, Copy)]
pub(crate) struct RowPlan {
    pub canvas: usize,
}

impl RowPlan {
    pub fn prev(&self, r: isize) -> isize {
        if self.canvas > 0 && r == self.canvas as isize + 1 {
            0
        } else {
            r - 1
        }
    }

    pub fn is_canvas(&self, r: usize) -> bool {
        (1..=self.canvas).contains(&r)
    }
}

struct Layer {
    v: LayerVecs,
    m: LayerMats,
    /// Raw rows of the last two tokens.
    state: Vec<f32>,
    /// State before the last verification and the raw rows of its tokens.
    snap: Vec<f32>,
    /// `[position][2 * head_dim]`
    k: Vec<f32>,
    val: Vec<f32>,
}

pub struct ZayaCpuExec {
    g: Arc<GgufFile>,
    cfg: ZayaCfg,
    max_ctx: usize,
    layers: Vec<Layer>,
    embd: TensorInfo,
    scale_in: (Vec<f32>, Vec<f32>),
    output_norm: Vec<f32>,
    heads: Option<DraftHeads>,
    canvas: CanvasState,
    canvas_h: Vec<f32>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

fn sq_norm(a: &[f32]) -> f32 {
    a.iter().map(|a| a * a).sum()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn affine((w, b): &(Vec<f32>, Vec<f32>), x: &[f32]) -> Vec<f32> {
    w.chunks(x.len()).zip(b).map(|(w, b)| dot(w, x) + b).collect()
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

impl LayerVecs {
    /// Expert of a token and the weight of its output (0: the token skips the experts). `state` is the router's state,
    /// taken from the previous layer and left for the next one.
    fn route(&self, c: &ZayaCfg, x: &[f32], state: &mut Vec<f32>) -> (usize, f32) {
        let mut r = affine(&self.r_in, x);
        if let Some(w) = &self.r_prev {
            r.iter_mut().zip(state.iter().zip(w)).for_each(|(r, (s, w))| *r += s * w);
        }
        let mut h = vec![0.0; r.len()];
        ops::rms_norm(&r, &self.r_norm, &mut h, c.eps);
        *state = r;
        for fc in [&self.r_fc1, &self.r_fc2] {
            h = affine(fc, &h);
            h.iter_mut().for_each(|v| *v = gelu_erf(*v));
        }
        let logits: Vec<f32> = self.r_out.chunks(h.len()).map(|w| dot(w, &h)).collect();
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
        let sum: f32 = e.iter().sum();
        let score: Vec<f32> = e.iter().zip(&self.r_bias).map(|(e, b)| e / sum + b).collect();
        let best = argmax(&score[..c.n_exp]) as usize;
        (best, if score[c.n_exp] > score[best] { 0.0 } else { e[best] / sum })
    }

    /// Queries and keys (`qk` values, without rotary positions) of a token with raw row `cur` after `p1` and `p2`.
    fn mix(&self, c: &ZayaCfg, p2: &[f32], p1: &[f32], cur: &[f32]) -> Vec<f32> {
        let hd = c.head_dim;
        let (nh, n_rep) = (c.n_head, c.n_head / N_KV);
        let dw = |a: &[f32], b: &[f32], i: usize| a[i] * self.conv[2 * i] + b[i] * self.conv[2 * i + 1] + self.conv_bias[i];
        let mut y = vec![0.0f32; c.qk()];
        for (h, y) in y.chunks_mut(hd).enumerate() {
            let at = h * hd;
            let before: Vec<f32> = (at..at + hd).map(|i| dw(p2, p1, i)).collect();
            let now: Vec<f32> = (at..at + hd).map(|i| dw(p1, cur, i)).collect();
            let w = |tap: usize, o: usize| &self.grp[((tap * (nh + N_KV) + h) * hd + o) * hd..][..hd];
            for (o, y) in y.iter_mut().enumerate() {
                let q_res = |q: usize| 0.5 * (cur[q * hd + o] + cur[(nh + q / n_rep) * hd + o]);
                let res = if h < nh {
                    q_res(h)
                } else {
                    let first = (h - nh) * n_rep;
                    (first..first + n_rep).map(q_res).sum::<f32>() / n_rep as f32
                };
                *y = dot(w(0, o), &before) + dot(w(1, o), &now) + self.grp_bias[at + o] + res;
            }
            let t = if h < nh { 1.0 } else { self.temp[h - nh] };
            let s = t * (hd as f32).sqrt() / sq_norm(y).sqrt().max(1e-6);
            y.iter_mut().for_each(|v| *v *= s);
        }
        y
    }
}

impl ZayaCpuExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        Self::with_drafts(g, max_ctx, drafting())
    }

    pub fn with_drafts(g: Arc<GgufFile>, max_ctx: usize, drafts: bool) -> Result<Self, EngineError> {
        let cfg = ZayaCfg::from_gguf(&g)?;
        let ne = cfg.n_embd;
        let layers = (0..cfg.n_layer)
            .map(|l| {
                let (v, m) = load_layer(&g, &cfg, l)?;
                Ok(Layer {
                    v,
                    m,
                    state: vec![0.0; 2 * cfg.raw()],
                    snap: Vec::new(),
                    k: Vec::new(),
                    val: Vec::new(),
                })
            })
            .collect::<Result<_, EngineError>>()?;
        let heads = if drafts { DraftHeads::load(&g, &cfg) } else { None };
        Ok(Self {
            embd: req(&g, "token_embd.weight", &[ne, cfg.n_vocab])?,
            scale_in: (req_f32(&g, "res_scale_in.weight", &[ne])?, req_f32(&g, "res_scale_in.bias", &[ne])?),
            output_norm: req_f32(&g, "output_norm.weight", &[ne])?,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; ne],
            max_ctx: max_ctx.min(cfg.n_ctx).max(1),
            heads,
            canvas: CanvasState::new(),
            canvas_h: Vec::new(),
            layers,
            g,
            cfg,
        })
    }

    /// Final-norm states of every row of a pass over `tokens` at `pos0..`; with `canvas`, the rows after the first token's are the canvas.
    /// Without `commit` only the canvas is wanted and the state stays.
    fn run(&mut self, tokens: &[u32], pos0: usize, canvas: bool, commit: bool) -> Result<Vec<f32>, EngineError> {
        let last = pos0 + tokens.len() - 1;
        if last >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {last} >= max_ctx {}", self.max_ctx)));
        }
        let (c, g) = (&self.cfg, &*self.g);
        let (ne, hd, nh, raw_n, kvd) = (c.n_embd, c.head_dim, c.n_head, c.raw(), N_KV * c.head_dim);
        let plan = RowPlan {
            canvas: if canvas { self.canvas.len } else { 0 },
        };
        let mask = vec![c.mask_token; plan.canvas];
        let ids: Vec<u32> = tokens[..1].iter().chain(&mask).chain(&tokens[1..]).copied().collect();
        let n = ids.len();
        let pos_of = |r: usize| if r > plan.canvas { pos0 + r - plan.canvas } else { pos0 + r };
        let mut x = vec![0.0f32; n * ne];
        let rb = self.embd.ty.row_bytes(ne).unwrap_or(0);
        let data = g.tensor_data(&self.embd);
        for (x, &id) in x.chunks_mut(ne).zip(&ids) {
            let at = id as usize * rb;
            dequantize_row(self.embd.ty, &data[at..at + rb], x, ne);
            for (i, x) in x.iter_mut().enumerate() {
                *x = (*x + self.scale_in.1[i]) * self.scale_in.0[i];
            }
        }
        let norm = |x: &[f32], w: &[f32]| {
            let mut y = vec![0.0f32; x.len()];
            y.chunks_mut(ne).zip(x.chunks(ne)).for_each(|(y, x)| ops::rms_norm(x, w, y, c.eps));
            y
        };
        let mm = |t: &TensorInfo, x: &[f32]| {
            let (k, m) = (t.n_cols(), t.n_rows());
            let mut y = vec![0.0f32; n * m];
            gemm(t.ty, g.tensor_data(t), x, &mut y, k, m, n);
            y
        };
        let residual = |x: &mut [f32], upd: &[f32], [hs, res, b]: &[Vec<f32>; 3]| {
            for (x, u) in x.chunks_mut(ne).zip(upd.chunks(ne)) {
                for i in 0..ne {
                    x[i] = u[i] * hs[i] + x[i] * res[i] + b[i];
                }
            }
        };
        let mut routers = vec![vec![0.0f32; c.n_router]; n];
        for l in &mut self.layers {
            let cur = norm(&x, &l.v.attn_norm);
            let (q, k, v) = (mm(&l.m.q, &cur), mm(&l.m.k, &cur), mm(&l.m.v, &cur));
            // State, then the raw row of every row.
            let mut raw = l.state.clone();
            for r in 0..n {
                raw.extend_from_slice(&q[r * nh * hd..(r + 1) * nh * hd]);
                raw.extend_from_slice(&k[r * kvd..(r + 1) * kvd]);
                raw.extend_from_slice(&v[r * kvd..(r + 1) * kvd]);
            }
            let row = |r: isize| &raw[(r + 2) as usize * raw_n..][..raw_n];
            let mixed: Vec<Vec<f32>> = (0..n)
                .into_par_iter()
                .map(|r| {
                    let p1 = plan.prev(r as isize);
                    let mut y = l.v.mix(c, row(plan.prev(p1)), row(p1), row(r as isize));
                    ops::rope(&mut y, nh + N_KV, hd, c.n_rot, pos_of(r), c.theta, 1);
                    y
                })
                .collect();
            let value = |r: usize| {
                let v = c.qk();
                [&row(r as isize)[v..v + hd], &row(plan.prev(r as isize))[v + hd..v + 2 * hd]].concat()
            };
            let end = (last + 1) * kvd;
            if l.k.len() < end {
                l.k.resize(end, 0.0);
                l.val.resize(end, 0.0);
            }
            for r in (0..n).filter(|&r| !plan.is_canvas(r)) {
                let at = pos_of(r) * kvd;
                l.k[at..at + kvd].copy_from_slice(&mixed[r][nh * hd..]);
                l.val[at..at + kvd].copy_from_slice(&value(r));
            }
            let canvas_v: Vec<Vec<f32>> = (1..=plan.canvas).map(value).collect();
            let mut y = vec![0.0f32; n * nh * hd];
            y.par_chunks_mut(hd).enumerate().for_each(|(i, y)| {
                let (r, h) = (i / nh, i % nh);
                let kh = h / (nh / N_KV) * hd;
                let q = &mixed[r][h * hd..(h + 1) * hd];
                let on = plan.is_canvas(r);
                let past = if on { pos0 + 1 } else { pos_of(r) + 1 };
                let keys = (0..past).map(|p| (&l.k[p * kvd + kh..][..hd], &l.val[p * kvd + kh..][..hd]));
                let own = canvas_v[..if on { plan.canvas } else { 0 }]
                    .iter()
                    .enumerate()
                    .map(|(j, v)| (&mixed[j + 1][nh * hd + kh..][..hd], &v[kh..kh + hd]));
                let kv: Vec<(&[f32], &[f32])> = keys.chain(own).collect();
                let mut w: Vec<f32> = kv.iter().map(|(k, _)| dot(q, k) / (hd as f32).sqrt()).collect();
                let top = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                w.iter_mut().for_each(|w| *w = (*w - top).exp());
                let sum: f32 = w.iter().sum();
                for (w, (_, v)) in w.iter().zip(&kv) {
                    y.iter_mut().zip(*v).for_each(|(y, v)| *y += w / sum * v);
                }
            });
            if commit {
                // The state before this pass and its tokens' rows; the last two are the new state.
                l.snap.clear();
                l.snap.extend_from_slice(&raw[..3 * raw_n]);
                l.snap.extend_from_slice(&raw[(3 + plan.canvas) * raw_n..]);
                l.state.copy_from_slice(&l.snap[l.snap.len() - 2 * raw_n..]);
            }
            residual(&mut x, &mm(&l.m.out, &y), &l.v.attn_res);

            let cur = norm(&x, &l.v.ffn_norm);
            let mut upd = vec![0.0f32; n * ne];
            let slice = |t: &TensorInfo, e: usize| {
                let d = g.tensor_data(t);
                let size = d.len() / c.n_exp;
                &d[e * size..(e + 1) * size]
            };
            for ((x, upd), state) in cur.chunks(ne).zip(upd.chunks_mut(ne)).zip(&mut routers) {
                let (e, w) = l.v.route(c, x, state);
                if w == 0.0 {
                    continue;
                }
                let mut gu = vec![0.0f32; 2 * c.n_ff];
                gemv(l.m.gate_up.ty, slice(&l.m.gate_up, e), x, &mut gu, ne, 2 * c.n_ff);
                let (gate, up) = gu.split_at(c.n_ff);
                let mut h = vec![0.0f32; c.n_ff];
                ops::swiglu(gate, up, &mut h);
                gemv(l.m.down.ty, slice(&l.m.down, e), &h, upd, c.n_ff, ne);
                upd.iter_mut().for_each(|v| *v *= w);
            }
            residual(&mut x, &upd, &l.v.ffn_res);
        }
        let mut h = norm(&x, &self.output_norm);
        if canvas {
            self.canvas_h = h.drain(ne..(1 + plan.canvas) * ne).collect();
            self.canvas.set(pos0);
        }
        Ok(h)
    }

    fn logits_of(&self, h: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; self.cfg.n_vocab];
        gemv(
            self.embd.ty,
            self.g.tensor_data(&self.embd),
            h,
            &mut y,
            self.cfg.n_embd,
            self.cfg.n_vocab,
        );
        y
    }

    /// Logits and final-norm state after every token.
    fn verify(&mut self, tokens: &[u32], pos0: usize) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        if tokens.is_empty() || tokens.len() > MAX_DRAFTS + 1 {
            return Ok(None);
        }
        let canvas = std::mem::take(&mut self.canvas.attach);
        self.canvas.clear();
        let h = self.run(tokens, pos0, canvas, true)?;
        let hs: Vec<Vec<f32>> = h.chunks(self.cfg.n_embd).map(<[f32]>::to_vec).collect();
        Ok(Some((hs.iter().map(|h| self.logits_of(h)).collect(), hs)))
    }
}

type Verified<T> = Option<(Vec<T>, Vec<Vec<f32>>)>;

impl Executor for ZayaCpuExec {
    fn name(&self) -> String {
        "cpu (zaya1)".into()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.canvas.clear();
        self.layers.iter_mut().for_each(|l| l.state.fill(0.0));
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_batch(&[token], pos, page_table, out)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.canvas.clear();
        for (i, chunk) in tokens.chunks(64).enumerate() {
            let h = self.run(chunk, pos0 + i * 64, false, true)?;
            self.last_hidden.copy_from_slice(&h[h.len() - self.cfg.n_embd..]);
        }
        if out.logits && !tokens.is_empty() {
            self.last_logits = self.logits_of(&self.last_hidden);
        }
        Ok(())
    }

    fn max_verify_drafts(&self) -> usize {
        MAX_DRAFTS
    }

    fn forward_verify_argmax(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Verified<u32>, EngineError> {
        let r = self.verify(tokens, pos0)?;
        Ok(r.map(|(l, h)| (l.iter().map(|l| argmax(l)).collect(), h)))
    }

    fn forward_verify_logits(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Verified<Vec<f32>>, EngineError> {
        self.verify(tokens, pos0)
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let n = self.cfg.raw();
        for l in &mut self.layers {
            let rows = l
                .snap
                .get((k + 1) * n..(k + 3) * n)
                .ok_or_else(|| EngineError::Backend("zaya1: no state to go back to".into()))?;
            l.state.copy_from_slice(rows);
        }
        Ok(())
    }

    fn self_drafts(&self) -> usize {
        if self.heads.is_some() {
            self.canvas.drafts
        } else {
            0
        }
    }

    fn self_draft(&mut self, token: u32, pos: usize, n: usize) -> Result<Vec<u32>, EngineError> {
        if self.heads.is_none() || n == 0 || pos >= self.max_ctx {
            return Ok(Vec::new());
        }
        if self.canvas.rows(pos, n).is_none() {
            self.run(&[token], pos, true, false)?;
        }
        self.canvas.attach = true;
        let (Some((row, n)), Some(heads)) = (self.canvas.rows(pos, n), &self.heads) else {
            return Ok(Vec::new());
        };
        let (ne, nv) = (self.cfg.n_embd, self.cfg.n_vocab);
        let mut prev = token;
        let mut drafts = Vec::with_capacity(n);
        for r in row..row + n {
            let h = &self.canvas_h[r * ne..(r + 1) * ne];
            let (mut a, mut b, mut e) = (vec![0.0f32; nv], vec![0.0f32; nv], vec![0.0f32; heads.w1.k]);
            gemv(heads.out.ty, &heads.out.data, h, &mut a, ne, nv);
            let rb = heads.w1.data.len() / nv;
            dequantize_row(heads.w1.ty, &heads.w1.data[prev as usize * rb..][..rb], &mut e, heads.w1.k);
            gemv(heads.w2.ty, &heads.w2.data, &e, &mut b, heads.w2.k, nv);
            ops::add(&mut a, &b);
            prev = argmax(&a);
            drafts.push(prev);
        }
        Ok(drafts)
    }

    fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}
