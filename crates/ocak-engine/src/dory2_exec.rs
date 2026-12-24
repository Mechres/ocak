//! CPU reference executor and shared configuration for NVIDIA Nemotron-Labs-Dory 2.0 (`dory2`).
//!
//! A looped hybrid (llama.cpp PR #32766, `src/models/dory2.cpp`): input layers, a recurrent block that runs `n_loops`
//! times, output layers. A layer is one op with one norm: a Gated Delta Product (as in NemoChonk, but the query and key
//! heads are shared by groups of value heads), full attention without positional encoding, or a squared-ReLU MLP.
//! Every loop keeps its own recurrent states and, by default, its own KV.
//!
//! The recurrent and output layers are conditioned on the loop: scale and shift after the norm, a low-rank adapter, a
//! gate on the result. The condition depends only on the loop number and the loop count, so all of these are plain
//! vectors computed at load (`LoopCond`).

use std::sync::Arc;

use ocak_cpu::{gemv, ops};
use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};

use crate::exec::{EngineError, Executor, Out};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoryKind {
    Gdp,
    Attn,
    Mlp,
}

#[derive(Clone, Debug)]
pub struct Dory2Cfg {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    /// Kind of every layer in the file.
    pub kinds: Vec<DoryKind>,
    pub n_input: usize,
    pub n_recurrent: usize,
    pub n_loops: usize,
    pub max_loops: usize,
    pub cond_dim: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
    /// One KV per attention layer that every loop overwrites, instead of one per loop.
    pub last_loop_kv: bool,
    /// Value heads, and the key heads they share in equal groups.
    pub hv: usize,
    pub hk: usize,
    pub d_state: usize,
    pub v_dim: usize,
    pub d_conv: usize,
    /// Householder steps per token.
    pub r: usize,
    pub eps: f32,
    pub n_ctx: usize,
}

/// One layer run: a layer of the file, in a loop for the recurrent ones.
#[derive(Clone, Copy, Debug)]
pub struct DoryRun {
    pub layer: usize,
    /// Loop whose condition applies (`None` in the input block).
    pub cond: Option<usize>,
    /// Index of its recurrent state (GDP) or KV cache (attention).
    pub idx: usize,
}

fn bad(why: impl std::fmt::Display) -> EngineError {
    EngineError::Unsupported(format!("dory2: {why}"))
}

pub(crate) fn req_t<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name).ok_or_else(|| bad(format!("missing tensor {name}")))
}

/// A tensor of `n` values as f32.
pub(crate) fn req_f32(g: &GgufFile, name: &str, n: usize) -> Result<Vec<f32>, EngineError> {
    let t = req_t(g, name)?;
    let have = t.ne.iter().product::<u64>();
    if have != n as u64 {
        return Err(bad(format!("{name} has {have} values, expected {n}")));
    }
    Ok(g.tensor_to_f32(t))
}

/// A matrix tensor with `cols` inputs and `rows` outputs.
pub(crate) fn req_m(g: &GgufFile, name: &str, cols: usize, rows: usize) -> Result<TensorInfo, EngineError> {
    let t = req_t(g, name)?;
    if t.n_cols() != cols || t.n_rows() != rows {
        return Err(bad(format!("{name} is {}x{}, expected {cols}x{rows}", t.n_cols(), t.n_rows())));
    }
    Ok(t.clone())
}

impl Dory2Cfg {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let req = |k: &str| g.arch_u64(k).map(|v| v as usize).ok_or_else(|| bad(format!("missing dory2.{k}")));
        let pattern = g.arch_str("layer_pattern").ok_or_else(|| bad("missing dory2.layer_pattern"))?;
        let kinds = pattern
            .chars()
            .map(|c| match c {
                'M' => Ok(DoryKind::Gdp),
                '*' => Ok(DoryKind::Attn),
                '-' => Ok(DoryKind::Mlp),
                c => Err(bad(format!("layer kind '{c}'"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (n_input, n_recurrent, n_output) = (req("input_layer_count")?, req("recurrent_layer_count")?, req("output_layer_count")?);
        let n_layer = req("block_count")?;
        if kinds.len() != n_layer
            || n_recurrent == 0
            || [n_input, n_recurrent, n_output].iter().any(|&n| n > n_layer)
            || n_input + n_recurrent + n_output != n_layer
        {
            return Err(bad("the layer counts do not add up"));
        }
        let max_loops = req("loop_conditioning.max_loops")?;
        if !(1..=64).contains(&max_loops) {
            return Err(bad(format!("loop_conditioning.max_loops {max_loops}")));
        }
        let env = |k: &str| std::env::var(k).ok();
        let n_loops = env("OCAK_DORY_LOOPS")
            .and_then(|v| v.parse().ok())
            .unwrap_or(req("num_loops")?)
            .clamp(1, max_loops);
        let kv_mode = env("OCAK_DORY_KV").or_else(|| g.arch_str("recurrent_kv_cache_mode").map(str::to_string));
        let last_loop_kv = match kv_mode.as_deref() {
            Some("last_loop") => true,
            Some("per_loop") | None => false,
            Some(m) => return Err(bad(format!("recurrent_kv_cache_mode '{m}'"))),
        };
        let (hv, hk, d_inner) = (req("ssm.time_step_rank")?, req("ssm.group_count")?, req("ssm.inner_size")?);
        let c = Self {
            n_embd: req("embedding_length")?,
            n_vocab: req_t(g, "token_embd.weight")?.n_rows(),
            n_head: req("attention.head_count")?,
            n_kv: req("attention.head_count_kv")?,
            head_dim: req("attention.key_length")?,
            n_ff: req("feed_forward_length")?,
            kinds,
            n_input,
            n_recurrent,
            n_loops,
            max_loops,
            cond_dim: req("loop_conditioning.hidden_size")?,
            adapter_rank: req("loop_adapter_rank")?,
            input_mixing: g.get_bool("dory2.loop_input_mixing").unwrap_or(false),
            last_loop_kv,
            hv,
            hk,
            d_state: req("ssm.state_size")?,
            v_dim: d_inner / hv.max(1),
            d_conv: req("ssm.conv_kernel")?,
            r: req("ssm.householder_count")?,
            eps: g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            n_ctx: g.arch_u64("context_length").unwrap_or(4096) as usize,
        };
        let sizes = [
            c.n_embd, c.n_vocab, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.hv, c.hk, c.d_state, c.v_dim, c.r,
        ];
        if sizes.iter().any(|&n| n == 0 || n > 1 << 20)
            || !c.n_head.is_multiple_of(c.n_kv)
            || !c.hv.is_multiple_of(c.hk)
            || c.v_dim * c.hv != d_inner
            || c.r > 16
            || !(2..=64).contains(&c.d_conv)
            || c.cond_dim < 2
            || !c.cond_dim.is_multiple_of(2)
            || c.cond_dim > c.n_embd
            || c.adapter_rank > c.n_embd
        {
            return Err(bad("invalid layer sizes"));
        }
        Ok(c)
    }

    /// Every layer run of a token, in order.
    pub fn runs(&self) -> Vec<DoryRun> {
        let end = self.n_input + self.n_recurrent;
        let block = (0..self.n_loops).flat_map(|k| (self.n_input..end).map(move |l| (l, Some(k))));
        let order = (0..self.n_input)
            .map(|l| (l, None))
            .chain(block)
            .chain((end..self.kinds.len()).map(|l| (l, Some(self.n_loops - 1))));
        let (mut n_gdp, mut n_kv) = (0, 0);
        let mut shared = vec![None; self.kinds.len()];
        order
            .map(|(layer, cond)| {
                let idx = match self.kinds[layer] {
                    DoryKind::Mlp => 0,
                    DoryKind::Gdp => {
                        n_gdp += 1;
                        n_gdp - 1
                    }
                    DoryKind::Attn => match shared[layer] {
                        Some(i) if self.last_loop_kv => i,
                        _ => {
                            n_kv += 1;
                            shared[layer] = Some(n_kv - 1);
                            n_kv - 1
                        }
                    },
                };
                DoryRun { layer, cond, idx }
            })
            .collect()
    }

    /// Recurrent states and KV caches of a sequence.
    pub fn n_states(&self) -> (usize, usize) {
        self.runs().iter().fold((0, 0), |(g, a), r| match self.kinds[r.layer] {
            DoryKind::Gdp => (g + 1, a),
            DoryKind::Attn => (g, a.max(r.idx + 1)),
            DoryKind::Mlp => (g, a),
        })
    }

    /// First layer run after which the loop state changes, i.e. the run index where loop `k` starts.
    pub fn loop_start(&self, k: usize) -> usize {
        self.n_input + k * self.n_recurrent
    }

    pub fn kd(&self) -> usize {
        self.hk * self.d_state
    }

    pub fn vd(&self) -> usize {
        self.hv * self.v_dim
    }

    /// Channels of the short convolution, ordered q, k (`r` steps), v (`r` steps).
    pub fn conv_channels(&self) -> usize {
        self.kd() + self.r * (self.kd() + self.vd())
    }

    /// The file has the convolution's channels as v, k, q.
    pub fn conv_weight(&self, g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
        let w = req_f32(g, name, self.conv_channels() * self.d_conv)?;
        let (v, rest) = w.split_at(self.r * self.vd() * self.d_conv);
        let (k, q) = rest.split_at(self.r * self.kd() * self.d_conv);
        Ok([q, k, v].concat())
    }
}

/// `W c + b` of the conditioning layers.
fn linear(g: &GgufFile, name: &str, c: &[f32], rows: usize) -> Result<Vec<f32>, EngineError> {
    let w = req_m(g, &format!("{name}.weight"), c.len(), rows)?;
    let b = req_f32(g, &format!("{name}.bias"), rows)?;
    let mut y = vec![0.0; rows];
    gemv(w.ty, g.tensor_data(&w), c, &mut y, c.len(), rows);
    ops::add(&mut y, &b);
    Ok(y)
}

fn plus1(mut v: Vec<f32>) -> Vec<f32> {
    v.iter_mut().for_each(|x| *x += 1.0);
    v
}

/// What the condition of one loop does to one layer.
pub(crate) struct LoopCond {
    /// `attn_norm * (1 + gamma)`: the weight of the RMS norm.
    pub norm: Vec<f32>,
    pub shift: Vec<f32>,
    /// `1 + gate`, on the layer's result.
    pub gate: Vec<f32>,
    /// Per adapter channel (empty without an adapter).
    pub adapter: Vec<f32>,
}

/// What happens around loop `k`.
pub(crate) struct LoopEdge {
    /// Norm weight, shift and share of the input block's output for the loop's input (not in the first loop).
    pub entry: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    /// `softplus(alpha) * exit gate`: the state moves by `sigmoid(W in + b) * exit * (out - state)`.
    pub exit: Vec<f32>,
}

pub(crate) struct LoopPlan {
    /// `[loop]`
    conds: Vec<Vec<f32>>,
    pub edges: Vec<LoopEdge>,
}

impl LoopPlan {
    pub fn new(g: &GgufFile, c: &Dory2Cfg) -> Result<Self, EngineError> {
        let ne = c.n_embd;
        let half = c.cond_dim / 2;
        let embed = |x: f32| -> Vec<f32> {
            let arg = |i: usize| 100.0 * x * (-(100.0f32.ln()) / half as f32 * i as f32).exp();
            (0..half).map(|i| arg(i).cos()).chain((0..half).map(|i| arg(i).sin())).collect()
        };
        let budget = c.n_loops as f32 / c.max_loops as f32;
        let alpha = req_f32(g, "state_alpha.weight", ne)?;
        let entry_norm = req_f32(g, "loop_entry_norm.weight", ne)?;
        let (mut conds, mut edges) = (Vec::new(), Vec::new());
        for k in 0..c.n_loops {
            let x = [embed((k + 1) as f32 / c.n_loops as f32), embed(budget)].concat();
            let mut h = linear(g, "loop_cond_up", &x, c.cond_dim)?;
            h.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
            let cond = linear(g, "loop_cond_down", &h, c.cond_dim)?;
            let entry = if k == 0 {
                None
            } else {
                let mut w = plus1(linear(g, "loop_entry_gamma", &cond, ne)?);
                w.iter_mut().zip(&entry_norm).for_each(|(w, n)| *w *= n);
                let mix = if c.input_mixing {
                    linear(g, "loop_input_mix", &cond, ne)?
                } else {
                    vec![0.0; ne]
                };
                Some((w, linear(g, "loop_entry_beta", &cond, ne)?, mix))
            };
            let mut exit = linear(g, "loop_exit_gate", &cond, ne)?;
            for (e, a) in exit.iter_mut().zip(&alpha) {
                let first = if k == 0 { 1.0 } else { 0.0 };
                *e = (*e + first) * a.exp().ln_1p();
            }
            conds.push(cond);
            edges.push(LoopEdge { entry, exit });
        }
        Ok(Self { conds, edges })
    }

    /// The norm weight and conditioning vectors of layer `l` in loop `k`.
    pub fn layer(&self, g: &GgufFile, c: &Dory2Cfg, l: usize, k: usize) -> Result<LoopCond, EngineError> {
        let (ne, cond) = (c.n_embd, &self.conds[k]);
        let film = |s: &str, n: usize| linear(g, &format!("blk.{l}.{s}"), cond, n);
        let mut norm = plus1(film("loop_gamma", ne)?);
        let w = req_f32(g, &format!("blk.{l}.attn_norm.weight"), ne)?;
        norm.iter_mut().zip(&w).for_each(|(n, w)| *n *= w);
        Ok(LoopCond {
            norm,
            shift: film("loop_beta", ne)?,
            gate: plus1(film("loop_gate", ne)?),
            adapter: if c.adapter_rank > 0 {
                film("loop_adapter_gate", c.adapter_rank)?
            } else {
                Vec::new()
            },
        })
    }
}

#[allow(clippy::large_enum_variant)]
enum Op {
    Gdp {
        /// q, k, v, output gate
        proj: [TensorInfo; 4],
        alpha: TensorInfo,
        beta: TensorInfo,
        conv: Vec<f32>,
        a: Vec<f32>,
        dt: Vec<f32>,
        norm: Vec<f32>,
        out: TensorInfo,
    },
    Attn {
        q: TensorInfo,
        k: TensorInfo,
        v: TensorInfo,
        out: TensorInfo,
    },
    Mlp {
        up: TensorInfo,
        down: TensorInfo,
    },
}

/// The tensors of layer `l`, checked against the sizes in the metadata.
fn load_op(g: &GgufFile, c: &Dory2Cfg, l: usize) -> Result<Op, EngineError> {
    let ne = c.n_embd;
    let n = |s: &str| format!("blk.{l}.{s}");
    let m = |s: &str, cols: usize, rows: usize| req_m(g, &n(s), cols, rows);
    let (kd, vd) = (c.kd(), c.vd());
    Ok(match c.kinds[l] {
        DoryKind::Gdp => Op::Gdp {
            proj: [
                m("attn_q.weight", ne, kd)?,
                m("attn_k.weight", ne, c.r * kd)?,
                m("attn_v.weight", ne, c.r * vd)?,
                m("attn_gate.weight", ne, vd)?,
            ],
            alpha: m("ssm_alpha.weight", ne, c.hv)?,
            beta: m("ssm_beta.weight", ne, c.r * c.hv)?,
            conv: c.conv_weight(g, &n("ssm_conv1d.weight"))?,
            a: req_f32(g, &n("ssm_a"), c.hv)?,
            dt: req_f32(g, &n("ssm_dt.bias"), c.hv)?,
            norm: req_f32(g, &n("ssm_norm.weight"), vd)?,
            out: m("ssm_out.weight", vd, ne)?,
        },
        DoryKind::Attn => {
            let (qd, kvd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
            Op::Attn {
                q: m("attn_q.weight", ne, qd)?,
                k: m("attn_k.weight", ne, kvd)?,
                v: m("attn_v.weight", ne, kvd)?,
                out: m("attn_output.weight", qd, ne)?,
            }
        }
        DoryKind::Mlp => Op::Mlp {
            up: m("ffn_up.weight", ne, c.n_ff)?,
            down: m("ffn_down.weight", c.n_ff, ne)?,
        },
    })
}

pub struct Dory2CpuExec {
    g: Arc<GgufFile>,
    cfg: Dory2Cfg,
    max_ctx: usize,
    runs: Vec<DoryRun>,
    plan: LoopPlan,
    ops: Vec<Op>,
    /// Norm of the input layers.
    norms: Vec<Vec<f32>>,
    /// Conditioning of each run (none in the input block).
    conds: Vec<Option<LoopCond>>,
    adapters: Vec<Option<(TensorInfo, TensorInfo)>>,
    state_update: (TensorInfo, Vec<f32>),
    output_norm: Vec<f32>,
    /// Per GDP run: conv history `[d_conv - 1][channels]` and state `[value head][value][d_state]`.
    states: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per KV cache: keys and values, `[position][n_kv * head_dim]`, grown as needed.
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

impl Dory2CpuExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = Dory2Cfg::from_gguf(&g)?;
        let plan = LoopPlan::new(&g, &cfg)?;
        let runs = cfg.runs();
        let ne = cfg.n_embd;
        let n_layer = cfg.kinds.len();
        let ops = (0..n_layer).map(|l| load_op(&g, &cfg, l)).collect::<Result<_, _>>()?;
        let norms = (0..cfg.n_input)
            .map(|l| req_f32(&g, &format!("blk.{l}.attn_norm.weight"), ne))
            .collect::<Result<_, _>>()?;
        let conds = runs
            .iter()
            .map(|r| r.cond.map(|k| plan.layer(&g, &cfg, r.layer, k)).transpose())
            .collect::<Result<_, _>>()?;
        let rank = cfg.adapter_rank;
        let adapters = (0..n_layer)
            .map(|l| {
                (l >= cfg.n_input && rank > 0)
                    .then(|| {
                        Ok((
                            req_m(&g, &format!("blk.{l}.loop_adapter_down.weight"), ne, rank)?,
                            req_m(&g, &format!("blk.{l}.loop_adapter_up.weight"), rank, ne)?,
                        ))
                    })
                    .transpose()
            })
            .collect::<Result<_, EngineError>>()?;
        req_m(&g, "token_embd.weight", ne, cfg.n_vocab)?;
        let (n_gdp, n_kv) = cfg.n_states();
        let (conv_len, state_len) = ((cfg.d_conv - 1) * cfg.conv_channels(), cfg.vd() * cfg.d_state);
        Ok(Self {
            state_update: (req_m(&g, "state_update.weight", ne, ne)?, req_f32(&g, "state_update.bias", ne)?),
            output_norm: req_f32(&g, "output_norm.weight", ne)?,
            states: vec![(vec![0.0; conv_len], vec![0.0; state_len]); n_gdp],
            kv: vec![Default::default(); n_kv],
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; ne],
            max_ctx: max_ctx.min(cfg.n_ctx).max(1),
            g,
            cfg,
            runs,
            plan,
            ops,
            norms,
            conds,
            adapters,
        })
    }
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

impl Executor for Dory2CpuExec {
    fn name(&self) -> String {
        "cpu (dory2)".into()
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
        let c = &self.cfg;
        let g = &*self.g;
        let ne = c.n_embd;
        let tok = req_t(g, "token_embd.weight")?;
        let rb = tok.ty.row_bytes(ne).unwrap_or(0);
        let mut x = vec![0.0f32; ne];
        let at = token as usize * rb;
        dequantize_row(tok.ty, &g.tensor_data(tok)[at..at + rb], &mut x, ne);

        // Output of the input block, the loop state, and the input of the running loop.
        let (mut input_h, mut state, mut loop_in) = (Vec::new(), Vec::new(), Vec::new());
        let mut cur = vec![0.0f32; ne];
        for (ri, run) in self.runs.iter().enumerate() {
            let done = ri
                .checked_sub(c.n_input)
                .filter(|n| n.is_multiple_of(c.n_recurrent))
                .map(|n| n / c.n_recurrent);
            if let Some(k) = done.filter(|k| *k <= c.n_loops) {
                if k == 0 {
                    input_h = x.clone();
                    state = x.clone();
                } else {
                    self.end_loop(k - 1, &loop_in, &x, &mut state);
                    x.copy_from_slice(&state);
                }
                if k < c.n_loops {
                    ops::add(&mut x, &input_h);
                    loop_in = x.clone();
                    if let Some((w, shift, mix)) = &self.plan.edges[k].entry {
                        ops::rms_norm(&loop_in, w, &mut x, c.eps);
                        for i in 0..ne {
                            x[i] += shift[i] + input_h[i] * mix[i];
                        }
                    }
                }
            }
            let cond = self.conds[ri].as_ref();
            ops::rms_norm(&x, cond.map_or_else(|| &self.norms[run.layer], |f| &f.norm), &mut cur, c.eps);
            if let Some(f) = cond {
                ops::add(&mut cur, &f.shift);
                if let Some((down, up)) = &self.adapters[run.layer] {
                    let mut a = mv(g, down, &cur);
                    a.iter_mut().zip(&f.adapter).for_each(|(a, s)| *a *= s);
                    ops::add(&mut cur, &mv(g, up, &a));
                }
            }
            let mut upd = match &self.ops[run.layer] {
                Op::Mlp { up, down } => {
                    let mut h = mv(g, up, &cur);
                    h.iter_mut().for_each(|v| *v = v.max(0.0).powi(2));
                    mv(g, down, &h)
                }
                Op::Attn { q, k, v, out } => {
                    let (hd, kvd) = (c.head_dim, c.n_kv * c.head_dim);
                    let (kc, vc) = &mut self.kv[run.idx];
                    let end = (pos + 1) * kvd;
                    if kc.len() < end {
                        kc.resize(end, 0.0);
                        vc.resize(end, 0.0);
                    }
                    kc[end - kvd..end].copy_from_slice(&mv(g, k, &cur));
                    vc[end - kvd..end].copy_from_slice(&mv(g, v, &cur));
                    let q = mv(g, q, &cur);
                    let mut y = vec![0.0f32; q.len()];
                    let scale = 1.0 / (hd as f32).sqrt();
                    for (h, (q, y)) in q.chunks(hd).zip(y.chunks_mut(hd)).enumerate() {
                        let at = |p: usize| p * kvd + h / (c.n_head / c.n_kv) * hd;
                        let mut w: Vec<f32> = (0..=pos).map(|p| dot(q, &kc[at(p)..at(p) + hd]) * scale).collect();
                        let top = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        w.iter_mut().for_each(|w| *w = (*w - top).exp());
                        let sum: f32 = w.iter().sum();
                        for (p, w) in w.iter().enumerate() {
                            y.iter_mut().zip(&vc[at(p)..at(p) + hd]).for_each(|(y, v)| *y += w / sum * v);
                        }
                    }
                    mv(g, out, &y)
                }
                Op::Gdp {
                    proj: [wq, wk, wv, wz],
                    alpha,
                    beta,
                    conv,
                    a,
                    dt,
                    norm,
                    out,
                } => {
                    let (hist, st) = &mut self.states[run.idx];
                    let raw = [mv(g, wq, &cur), mv(g, wk, &cur), mv(g, wv, &cur)].concat();
                    let ch = raw.len();
                    let taps = c.d_conv;
                    let mixed: Vec<f32> = (0..ch)
                        .map(|i| {
                            let w = &conv[i * taps..(i + 1) * taps];
                            let s = (0..taps - 1).map(|t| hist[t * ch + i] * w[t]).sum::<f32>() + raw[i] * w[taps - 1];
                            s / (1.0 + (-s).exp())
                        })
                        .collect();
                    hist.copy_within(ch.., 0);
                    let last = hist.len() - ch;
                    hist[last..].copy_from_slice(&raw);

                    let (d, vd, kd) = (c.d_state, c.v_dim, c.kd());
                    let (alpha, beta) = (mv(g, alpha, &cur), mv(g, beta, &cur));
                    let mut y = vec![0.0f32; c.vd()];
                    let unit = |k: &[f32]| 1.0 / (dot(k, k) + 1e-6).sqrt();
                    for h in 0..c.hv {
                        let kh = h / (c.hv / c.hk);
                        let s = alpha[h] + dt[h];
                        let softplus = if s > 20.0 { s } else { s.exp().ln_1p() };
                        let decay = (softplus * a[h]).exp();
                        let q = &mixed[kh * d..(kh + 1) * d];
                        let q_scale = unit(q) / (d as f32).sqrt();
                        let rows = &mut st[h * vd * d..(h + 1) * vd * d];
                        for step in 0..c.r {
                            let k0 = kd + (step * c.hk + kh) * d;
                            let k = &mixed[k0..k0 + d];
                            let ks = unit(k);
                            let v0 = kd * (1 + c.r) + (step * c.hv + h) * vd;
                            let b = sigmoid(beta[step * c.hv + h]);
                            let keep = if step == 0 { decay } else { 1.0 };
                            for (row, v) in rows.chunks_mut(d).zip(&mixed[v0..v0 + vd]) {
                                let delta = (v - keep * dot(row, k) * ks) * b * ks;
                                row.iter_mut().zip(k).for_each(|(s, k)| *s = keep * *s + k * delta);
                            }
                        }
                        for (y, row) in y[h * vd..].iter_mut().zip(rows.chunks(d)) {
                            *y = dot(row, q) * q_scale;
                        }
                    }
                    for (y, z) in y.iter_mut().zip(mv(g, wz, &cur)) {
                        *y *= z / (1.0 + (-z).exp());
                    }
                    let mut yn = vec![0.0f32; y.len()];
                    let group = c.vd() / c.hk;
                    for i in 0..c.hk {
                        let r = i * group..(i + 1) * group;
                        ops::rms_norm(&y[r.clone()], &norm[r.clone()], &mut yn[r], c.eps);
                    }
                    mv(g, out, &yn)
                }
            };
            if let Some(f) = cond {
                upd.iter_mut().zip(&f.gate).for_each(|(u, g)| *u *= g);
            }
            ops::add(&mut x, &upd);
        }
        if self.runs.len() == c.loop_start(c.n_loops) {
            // No output block.
            self.end_loop(c.n_loops - 1, &loop_in, &x, &mut state);
            x = state;
        }
        ops::rms_norm(&x, &self.output_norm, &mut self.last_hidden, c.eps);
        if out.logits {
            let w = g.tensor("output.weight").unwrap_or(tok);
            gemv(w.ty, g.tensor_data(w), &self.last_hidden, &mut self.last_logits, ne, c.n_vocab);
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

impl Dory2CpuExec {
    /// Moves the loop state towards the output `x` of loop `k`, whose input was `loop_in`.
    fn end_loop(&self, k: usize, loop_in: &[f32], x: &[f32], state: &mut [f32]) {
        let (w, b) = &self.state_update;
        let u = mv(&self.g, w, loop_in);
        let exit = &self.plan.edges[k].exit;
        for i in 0..state.len() {
            state[i] += sigmoid(u[i] + b[i]) * exit[i] * (x[i] - state[i]);
        }
    }
}
