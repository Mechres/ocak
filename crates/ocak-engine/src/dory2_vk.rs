//! Vulkan executor for NVIDIA Nemotron-Labs-Dory 2.0 (`dory2`); see `dory2_exec.rs` for the architecture and the shared
//! configuration. The delta layers use NemoChonk's kernel with shared key heads, attention the paged GQA kernels without
//! RoPE. The weights of the recurrent block are stored once; every loop has its own conditioning vectors, recurrent
//! states and (unless `last_loop`) KV.

use std::sync::Arc;

use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, Recorder, VkContext};

use crate::dory2_exec::{req_f32, req_m, Dory2Cfg, DoryKind, DoryRun, LoopPlan};
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::nemochonk_vk::{upload_f32, upload_weight, WeightBuf};
use crate::seq_store::{RowSeq, SeqShape, SeqStore, PAGE_TOKENS};
use crate::submit_pace::{SubmitPacer, MIN_ROWS};

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// Rows of one multi-slot step.
const SLOT_ROWS: usize = 4;

enum VkOp {
    Gdp(Box<GdpWeights>),
    Attn {
        q: WeightBuf,
        k: WeightBuf,
        v: WeightBuf,
        out: WeightBuf,
    },
    Mlp {
        up: WeightBuf,
        down: WeightBuf,
    },
}

struct GdpWeights {
    q: WeightBuf,
    k: WeightBuf,
    v: WeightBuf,
    gate: WeightBuf,
    alpha: WeightBuf,
    beta: WeightBuf,
    conv: Buffer,
    a: Buffer,
    dt: Buffer,
    norm: Buffer,
    out: WeightBuf,
}

/// `LoopCond` in VRAM.
struct Cond {
    norm: Buffer,
    shift: Buffer,
    gate: Buffer,
    adapter: Option<Buffer>,
}

struct Edge {
    entry: Option<[Buffer; 3]>,
    exit: Buffer,
}

struct Scratch {
    x: Buffer,
    cur: Buffer,
    upd: Buffer,
    /// Output of the input block, loop state, input of the running loop, `state_update` of it.
    input_h: Buffer,
    state: Buffer,
    loop_in: Buffer,
    state_upd: Buffer,
    adapt: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    qkv: Buffer,
    alpha: Buffer,
    beta: Buffer,
    gate: Buffer,
    y: Buffer,
    mid: Buffer,
    logits: Buffer,
    argmax: Buffer,
    pt: Buffer,
}

pub struct Dory2VkExec {
    ctx: Arc<VkContext>,
    cfg: Dory2Cfg,
    runs: Vec<DoryRun>,
    max_ctx: usize,
    pb: usize,
    pacer: SubmitPacer,
    attn_pacer: SubmitPacer,
    /// Layer runs after which decode submits what it has, so that the GPU starts while the CPU records the rest.
    decode_split: usize,
    tok_embd: WeightBuf,
    output: Option<WeightBuf>,
    output_norm: Buffer,
    /// Norm of the input layers.
    norms: Vec<Buffer>,
    ops: Vec<VkOp>,
    /// Adapter (down, up) of each layer after the input block.
    adapters: Vec<Option<(WeightBuf, WeightBuf)>>,
    /// Conditioning of each run (none in the input block).
    conds: Vec<Option<Cond>>,
    edges: Vec<Edge>,
    state_update: (WeightBuf, Buffer),
    seq: SeqStore,
    /// Sequences of the running multi-slot step (empty: all rows belong to the working sequence).
    rows: Vec<RowSeq>,
    b: Scratch,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

/// KV bytes per page of one attention layer run.
fn kv_page(c: &Dory2Cfg) -> u64 {
    ocak_vk::kv_page_words(c.n_kv, c.head_dim) as u64 * 4
}

/// KV bytes per page of a sequence, and of its largest buffer.
pub(crate) fn kv_page_bytes(g: &GgufFile) -> Result<(u64, u64), EngineError> {
    let c = Dory2Cfg::from_gguf(g)?;
    Ok((c.n_states().1 as u64 * kv_page(&c), kv_page(&c)))
}

impl Dory2VkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = Dory2Cfg::from_gguf(&g)?;
        if cfg.d_state > 128 || cfg.r > 4 || !cfg.v_dim.is_multiple_of(32) || cfg.d_conv > 9 {
            return Err(EngineError::Unsupported(format!(
                "dory2: state size {}, {} steps, value size {} or conv {} beyond the Vulkan kernels",
                cfg.d_state, cfg.r, cfg.v_dim, cfg.d_conv
            )));
        }
        let ctx = VkContext::new().map_err(be)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok());
        let pb = env("OCAK_DORY_PB").unwrap_or(512).clamp(16, 2048).min(max_ctx.max(16));
        let decode_split = env("OCAK_DORY_SPLIT").unwrap_or(12);

        let ne = cfg.n_embd;
        let runs = cfg.runs();
        let n_layer = cfg.kinds.len();
        let weight = |name: &str, cols: usize, rows: usize| upload_weight(&ctx, &g, &req_m(&g, name, cols, rows)?, false);
        let vec = |name: &str, n: usize| upload_f32(&ctx, &req_f32(&g, name, n)?);
        let (kd, vd) = (cfg.kd(), cfg.vd());
        let (qd, kvd) = (cfg.n_head * cfg.head_dim, cfg.n_kv * cfg.head_dim);

        let tok_embd = weight("token_embd.weight", ne, cfg.n_vocab)?;
        let output = g
            .tensor("output.weight")
            .is_some()
            .then(|| weight("output.weight", ne, cfg.n_vocab))
            .transpose()?;
        let mut ops = Vec::with_capacity(n_layer);
        let mut adapters = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let w = |s: &str, cols: usize, rows: usize| weight(&format!("blk.{l}.{s}"), cols, rows);
            let f = |s: &str, n: usize| vec(&format!("blk.{l}.{s}"), n);
            ops.push(match cfg.kinds[l] {
                DoryKind::Gdp => VkOp::Gdp(Box::new(GdpWeights {
                    q: w("attn_q.weight", ne, kd)?,
                    k: w("attn_k.weight", ne, cfg.r * kd)?,
                    v: w("attn_v.weight", ne, cfg.r * vd)?,
                    gate: w("attn_gate.weight", ne, vd)?,
                    alpha: w("ssm_alpha.weight", ne, cfg.hv)?,
                    beta: w("ssm_beta.weight", ne, cfg.r * cfg.hv)?,
                    conv: upload_f32(&ctx, &cfg.conv_weight(&g, &format!("blk.{l}.ssm_conv1d.weight"))?)?,
                    a: f("ssm_a", cfg.hv)?,
                    dt: f("ssm_dt.bias", cfg.hv)?,
                    norm: f("ssm_norm.weight", vd)?,
                    out: w("ssm_out.weight", vd, ne)?,
                })),
                DoryKind::Attn => VkOp::Attn {
                    q: w("attn_q.weight", ne, qd)?,
                    k: w("attn_k.weight", ne, kvd)?,
                    v: w("attn_v.weight", ne, kvd)?,
                    out: w("attn_output.weight", qd, ne)?,
                },
                DoryKind::Mlp => VkOp::Mlp {
                    up: w("ffn_up.weight", ne, cfg.n_ff)?,
                    down: w("ffn_down.weight", cfg.n_ff, ne)?,
                },
            });
            adapters.push(if l >= cfg.n_input && cfg.adapter_rank > 0 {
                Some((
                    w("loop_adapter_down.weight", ne, cfg.adapter_rank)?,
                    w("loop_adapter_up.weight", cfg.adapter_rank, ne)?,
                ))
            } else {
                None
            });
        }
        let norms = (0..cfg.n_input)
            .map(|l| vec(&format!("blk.{l}.attn_norm.weight"), ne))
            .collect::<Result<_, _>>()?;

        let plan = LoopPlan::new(&g, &cfg)?;
        let up = |v: &[f32]| upload_f32(&ctx, v);
        let conds = runs
            .iter()
            .map(|r| {
                let Some(k) = r.cond else { return Ok(None) };
                let c = plan.layer(&g, &cfg, r.layer, k)?;
                Ok(Some(Cond {
                    norm: up(&c.norm)?,
                    shift: up(&c.shift)?,
                    gate: up(&c.gate)?,
                    adapter: (!c.adapter.is_empty()).then(|| up(&c.adapter)).transpose()?,
                }))
            })
            .collect::<Result<_, EngineError>>()?;
        let edges = plan
            .edges
            .iter()
            .map(|e| {
                let entry = match &e.entry {
                    Some((w, s, m)) => Some([up(w)?, up(s)?, up(m)?]),
                    None => None,
                };
                Ok(Edge { entry, exit: up(&e.exit)? })
            })
            .collect::<Result<_, EngineError>>()?;

        let (n_gdp, n_kv) = cfg.n_states();
        let seq = SeqStore::new(
            Arc::clone(&ctx),
            SeqShape {
                n_rec: n_gdp,
                conv_bytes: ((cfg.d_conv - 1) * cfg.conv_channels() * 4) as u64,
                state_bytes: (vd * cfg.d_state * 4) as u64,
                kv_page_bytes: vec![kv_page(&cfg); n_kv],
                max_ctx,
            },
        )?;
        eprintln!(
            "ocak: dory2 vk: {} layers, {} of them looped {}x ({} delta and {} attention runs, KV {}), max_ctx={max_ctx}, pb={pb}",
            n_layer,
            cfg.n_recurrent,
            cfg.n_loops,
            n_gdp,
            runs.iter().filter(|r| cfg.kinds[r.layer] == DoryKind::Attn).count(),
            if cfg.last_loop_kv { "of the last loop" } else { "per loop" },
        );

        let mk = |n: usize| ctx.create_device_buffer((n.max(16) * 4) as u64).map_err(be);
        let row = |n: usize| mk(pb * n);
        let pages: Vec<u32> = (0..max_ctx.div_ceil(PAGE_TOKENS) as u32).collect();
        let pt = mk(pages.len())?;
        ctx.upload(&pt, 0, bytemuck::cast_slice(&pages)).map_err(be)?;
        let b = Scratch {
            x: row(ne)?,
            cur: row(ne)?,
            upd: row(ne)?,
            input_h: row(ne)?,
            state: row(ne)?,
            loop_in: row(ne)?,
            state_upd: row(ne)?,
            adapt: row(cfg.adapter_rank)?,
            q: row(kd.max(qd))?,
            k: row((cfg.r * kd).max(kvd))?,
            v: row((cfg.r * vd).max(kvd))?,
            qkv: row(cfg.conv_channels())?,
            alpha: row(cfg.hv)?,
            beta: row(cfg.r * cfg.hv)?,
            gate: row(vd)?,
            y: row(vd.max(qd))?,
            mid: row(cfg.n_ff)?,
            logits: mk(SLOT_ROWS * cfg.n_vocab)?,
            argmax: mk(16)?,
            pt,
        };
        let apu = ctx.is_amd_apu();
        let mut exec = Self {
            state_update: (weight("state_update.weight", ne, ne)?, vec("state_update.bias", ne)?),
            output_norm: vec("output_norm.weight", ne)?,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; ne],
            pacer: SubmitPacer::for_device(16, apu),
            attn_pacer: SubmitPacer::for_device(1, apu),
            ctx: Arc::clone(&ctx),
            cfg,
            runs,
            max_ctx,
            pb,
            decode_split,
            tok_embd,
            output,
            norms,
            ops,
            adapters,
            conds,
            edges,
            seq,
            rows: Vec::new(),
            b,
        };
        exec.reset_recurrent()?;
        Ok(exec)
    }

    fn proj(rec: &mut Recorder<'_>, w: &WeightBuf, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m);
        } else {
            rec.qmm(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m, bt);
        }
    }

    /// Records one layer on the normed input `b.cur`, result in `b.upd`.
    fn record_op(&self, rec: &mut Recorder<'_>, run: &DoryRun, seqs: &[(&crate::seq_store::SeqSet, u32)], pos0: u32, bt: u32) {
        let c = &self.cfg;
        let b = &self.b;
        match &self.ops[run.layer] {
            VkOp::Gdp(w) => {
                let (kd, vd, r) = (c.kd() as u32, c.vd() as u32, c.r as u32);
                for (w, y) in [
                    (&w.q, &b.q),
                    (&w.k, &b.k),
                    (&w.v, &b.v),
                    (&w.gate, &b.gate),
                    (&w.alpha, &b.alpha),
                    (&w.beta, &b.beta),
                ] {
                    Self::proj(rec, w, &b.cur, y, bt);
                }
                rec.barrier();
                // (sequence, first row, rows)
                let parts: Vec<_> = if seqs.is_empty() {
                    vec![(&self.seq.work, 0, bt)]
                } else {
                    seqs.iter().enumerate().map(|(t, (s, _))| (*s, t as u32, 1)).collect()
                };
                let all = c.conv_channels() as u32;
                for &(s, row0, n) in &parts {
                    for (x, sec) in [(&b.q, (0, kd, all)), (&b.k, (kd, r * kd, all)), (&b.v, (kd + r * kd, r * vd, all))] {
                        rec.ssm_conv_silu_section(x, &w.conv, &s.conv[run.idx], &b.qkv, sec, c.d_conv as u32, row0, n);
                    }
                }
                rec.barrier();
                for &(s, row0, n) in &parts {
                    rec.gdp_step_shared_keys(
                        [&b.qkv, &b.alpha, &b.beta, &w.dt, &w.a, &s.state[run.idx], &b.y],
                        [c.hv as u32, c.hk as u32, c.d_state as u32, c.v_dim as u32, r],
                        1e-6,
                        row0,
                        n,
                    );
                }
                rec.barrier();
                rec.swiglu(&b.gate, 0, &b.y, 0, &b.y, 0, bt * vd);
                rec.barrier();
                rec.rms_norm_groups_io(&b.y, 0, vd, &w.norm, 0, &b.gate, 0, vd, vd / c.hk as u32, c.eps, bt, c.hk as u32);
                rec.barrier();
                Self::proj(rec, &w.out, &b.gate, &b.upd, bt);
            }
            VkOp::Attn { q, k, v, out } => {
                let (nh, n_kv, hd) = (c.n_head as u32, c.n_kv as u32, c.head_dim as u32);
                let kvd = n_kv * hd;
                Self::proj(rec, q, &b.cur, &b.q, bt);
                Self::proj(rec, k, &b.cur, &b.k, bt);
                Self::proj(rec, v, &b.cur, &b.v, bt);
                rec.barrier();
                let work = &self.seq.work.kv;
                if seqs.is_empty() {
                    rec.kv_write_batch(&b.k, 0, &b.v, 0, &work[run.idx], 0, &b.pt, 0, pos0, kvd, hd, bt);
                }
                for (t, (s, pos)) in seqs.iter().enumerate() {
                    let off = t as u64 * kvd as u64;
                    rec.kv_write_batch(&b.k, off, &b.v, off, &s.kv[run.idx], 0, &b.pt, 0, *pos, kvd, hd, 1);
                }
                rec.barrier();
                if bt >= 16 {
                    rec.attention_prefill(&b.q, 0, &work[run.idx], 0, &b.pt, 0, &b.y, 0, nh, n_kv, hd, pos0, 0, bt);
                } else {
                    for t in 0..bt {
                        let (kv, pos) = seqs
                            .get(t as usize)
                            .map_or_else(|| (&work[run.idx], pos0 + t), |(s, p)| (&s.kv[run.idx], *p));
                        let off = t as u64 * (nh * hd) as u64;
                        rec.attention_swa(&b.q, off, kv, 0, &b.pt, 0, &b.y, off, nh, n_kv, hd, pos, 0);
                    }
                }
                rec.barrier();
                Self::proj(rec, out, &b.y, &b.upd, bt);
            }
            VkOp::Mlp { up, down } => {
                Self::proj(rec, up, &b.cur, &b.mid, bt);
                rec.barrier();
                rec.relu2_clamp(&b.mid, 0, &b.mid, 0, bt * up.m, 0.0);
                rec.barrier();
                Self::proj(rec, down, &b.mid, &b.upd, bt);
            }
        }
        rec.barrier();
    }

    /// Runs `tokens`; `all_rows`: logits of every row (at most `SLOT_ROWS`) into the returned vectors, else what `out` asks
    /// of the last row, or its best token.
    fn run_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        out: Out,
        argmax: bool,
        all_rows: bool,
    ) -> Result<(Option<u32>, Vec<Vec<f32>>), EngineError> {
        let bt = tokens.len() as u32;
        if bt == 0 {
            return Ok((None, Vec::new()));
        }
        if self.rows.is_empty() {
            let end = pos0 + tokens.len();
            if end > self.max_ctx {
                return Err(EngineError::Context(format!("pos {} >= max_ctx {}", end - 1, self.max_ctx)));
            }
            self.seq.ensure_cap(end)?;
        }
        let c = &self.cfg;
        let b = &self.b;
        let (ne, eps) = (c.n_embd as u32, c.eps);
        let seqs = self.seq.of_rows(&self.rows);
        let begin = || -> Result<Recorder<'_>, EngineError> {
            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            Ok(rec)
        };
        let mut rec = begin()?;
        rec.embed_batch(self.tok_embd.ty, &self.tok_embd.buf, tokens, &b.x, 0, ne);
        rec.barrier();
        let want_out = out.logits || out.hidden || argmax || all_rows;
        let block_end = c.loop_start(c.n_loops);
        let n_runs = self.runs.len();
        // The layer before this one left its result in `upd` (with its gate, when conditioned).
        let mut pending = false;
        let mut paced = 0usize;
        for (ri, run) in self.runs.iter().enumerate() {
            if ri >= c.n_input && ri < block_end && (ri - c.n_input).is_multiple_of(c.n_recurrent) {
                let k = (ri - c.n_input) / c.n_recurrent;
                if k == 0 {
                    if pending {
                        rec.add(&b.x, 0, &b.upd, 0, bt * ne);
                        rec.barrier();
                    }
                    rec.copy(&b.x, 0, &b.input_h, 0, bt * ne);
                    rec.copy(&b.x, 0, &b.state, 0, bt * ne);
                    rec.barrier();
                }
                let e = &self.edges[k];
                rec.loop_entry(
                    &b.state,
                    &b.input_h,
                    e.entry.as_ref().map(|e| [&e[0], &e[1], &e[2]]),
                    &b.loop_in,
                    &b.x,
                    ne,
                    eps,
                    bt,
                );
                rec.barrier();
                Self::proj(&mut rec, &self.state_update.0, &b.loop_in, &b.state_upd, bt);
                pending = false;
            }
            if ri + 1 == n_runs && !want_out && c.kinds[run.layer] == DoryKind::Mlp {
                break;
            }
            match &self.conds[ri] {
                None if pending => rec.add_rms_norm_batch(&b.x, 0, &b.upd, 0, &self.norms[run.layer], 0, &b.cur, 0, ne, eps, bt),
                None => rec.rms_norm_batch(&b.x, 0, &self.norms[run.layer], 0, &b.cur, 0, ne, eps, bt),
                Some(f) => {
                    let before = pending.then(|| self.conds[ri - 1].as_ref()).flatten().map(|p| (&b.upd, &p.gate));
                    rec.loop_norm(&b.x, before, &f.norm, Some(&f.shift), &b.cur, ne, eps, 0, bt);
                    if let (Some((down, up)), Some(gate)) = (&self.adapters[run.layer], &f.adapter) {
                        rec.barrier();
                        Self::proj(&mut rec, down, &b.cur, &b.adapt, bt);
                        rec.barrier();
                        rec.mul_cols_act(&b.adapt, 0, Some(gate), bt * down.m, down.m, 1.0, false);
                        rec.barrier();
                        Self::proj(&mut rec, up, &b.adapt, &b.upd, bt);
                        rec.barrier();
                        rec.add(&b.cur, 0, &b.upd, 0, bt * ne);
                    }
                }
            }
            rec.barrier();
            self.record_op(&mut rec, run, &seqs, pos0 as u32, bt);
            pending = true;
            if ri >= c.n_input && ri < block_end && (ri + 1 - c.n_input).is_multiple_of(c.n_recurrent) {
                let k = (ri - c.n_input) / c.n_recurrent;
                if let Some(f) = &self.conds[ri] {
                    let e = &self.edges[k];
                    rec.loop_exit(
                        [&b.x, &b.upd, &f.gate, &b.state_upd, &self.state_update.1, &e.exit, &b.state],
                        ne,
                        bt,
                    );
                    rec.barrier();
                }
                pending = false;
            }
            if ri + 1 == n_runs {
                break;
            }
            if bt as usize >= MIN_ROWS {
                // Only attention gets slower with depth: each is a submission of its own, with its own pacer.
                let rows = bt as usize;
                let is_attn = |r: &DoryRun| c.kinds[r.layer] == DoryKind::Attn;
                paced += 1;
                let (pacer, keys) = if is_attn(run) {
                    (&self.attn_pacer, pos0 + rows)
                } else {
                    (&self.pacer, 0)
                };
                if is_attn(run) || is_attn(&self.runs[ri + 1]) || paced >= pacer.layers(rows, keys) {
                    let t0 = std::time::Instant::now();
                    rec.finish_and_wait().map_err(be)?;
                    pacer.record(paced, rows, keys, t0.elapsed());
                    paced = 0;
                    rec = begin()?;
                }
            } else if self.decode_split > 0 && (ri + 1).is_multiple_of(self.decode_split) && (ri + 1 == self.decode_split || bt > 1) {
                rec.split().map_err(be)?;
            }
        }

        let (row0, n_out) = if all_rows { (0, bt) } else { (bt - 1, 1) };
        if want_out {
            let before = pending
                .then(|| self.conds[n_runs - 1].as_ref())
                .flatten()
                .map(|p| (&b.upd, &p.gate));
            rec.loop_norm(&b.x, before, &self.output_norm, None, &b.cur, ne, eps, row0, n_out);
            rec.barrier();
            if out.logits || argmax || all_rows {
                Self::proj(&mut rec, self.output.as_ref().unwrap_or(&self.tok_embd), &b.cur, &b.logits, n_out);
                rec.barrier();
            }
            if argmax {
                rec.argmax(&b.logits, 0, &b.argmax, c.n_vocab as u32);
                rec.barrier();
            }
        }
        let mut id = [0u32; 1];
        let mut all = vec![0.0f32; if all_rows { bt as usize * c.n_vocab } else { 0 }];
        let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::new();
        if out.hidden {
            reads.push((&b.cur, 0, bytemuck::cast_slice_mut(&mut self.last_hidden)));
        }
        if all_rows {
            reads.push((&b.logits, 0, bytemuck::cast_slice_mut(&mut all)));
        } else if out.logits {
            reads.push((&b.logits, 0, bytemuck::cast_slice_mut(&mut self.last_logits)));
        }
        if argmax {
            reads.push((&b.argmax, 0, bytemuck::cast_slice_mut(&mut id)));
        }
        if reads.is_empty() {
            rec.finish_and_wait().map_err(be)?;
        } else {
            rec.finish_and_read(&mut reads).map_err(be)?;
        }
        Ok((argmax.then_some(id[0]), all.chunks(c.n_vocab).map(<[f32]>::to_vec).collect()))
    }
}

const NOTHING: Out = Out {
    logits: false,
    hidden: false,
};

impl Executor for Dory2VkExec {
    fn name(&self) -> String {
        format!("vulkan (dory2, {})", self.ctx.device_name())
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        self.seq.slot_alloc(id)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.seq.slot_swap(id)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.seq.slot_swap(id)
    }

    fn slot_state_free(&mut self, id: usize) {
        self.seq.slot_free(id);
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if !self.seq.grow_slots(steps)? {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(steps.len());
        for g in steps.chunks(SLOT_ROWS) {
            self.rows = g.iter().map(RowSeq::of).collect();
            let tokens: Vec<u32> = g.iter().map(|s| s.token).collect();
            let r = self.run_chunk(&tokens, 0, NOTHING, false, true);
            self.rows.clear();
            out.extend(r?.1);
        }
        Ok(Some(out))
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        self.seq.park(id, len)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        self.seq.unpark(id)
    }

    fn drop_parked(&mut self, id: usize) {
        self.seq.drop_parked(id);
    }

    fn parked_bytes(&self) -> u64 {
        self.seq.parked_bytes()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.seq.reset()
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.run_chunk(&[token], pos, out, false, false).map(drop)
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        Ok(self.run_chunk(&[token], pos, NOTHING, true, false)?.0)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let mut off = 0;
        while off < tokens.len() {
            let end = (off + self.attn_pacer.rows(self.pb, pos0 + off)).min(tokens.len());
            let want = if end == tokens.len() { out } else { NOTHING };
            self.run_chunk(&tokens[off..end], pos0 + off, want, false, false)?;
            off = end;
        }
        Ok(())
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.seq.export().map(Some)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.seq.import(data)
    }

    fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}
