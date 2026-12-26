//! Vulkan executor for Zyphra ZAYA1 and ZAYA1.5 (`zaya1`); see `zaya_exec.rs` for the architecture, the shared
//! configuration and what a canvas is.
//!
//! The state of a layer is the raw q, k and v rows of the last two tokens. The keys and values of a canvas take the KV
//! positions after its token; the verified tokens overwrite them once the canvas rows have attended.

use std::sync::Arc;

use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, Recorder, VkContext, WType};

use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::nemochonk_vk::{upload_experts, upload_f32, upload_weight, WeightBuf};
use crate::seq_store::{RowSeq, SeqSet, SeqShape, SeqStore, PAGE_TOKENS};
use crate::submit_pace::{SubmitPacer, MIN_ROWS};
use crate::zaya_exec::{
    drafting, load_layer, req, req_f32, CanvasState, DraftHeads, HeadMat, LayerVecs, ZayaCfg, CANVAS, MAX_DRAFTS, N_KV,
};

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn begin(ctx: &VkContext) -> Result<Recorder<'_>, EngineError> {
    let mut rec = ctx.try_begin().map_err(be)?;
    rec.set_defer_barriers(true);
    Ok(rec)
}

/// Sequences of one multi-slot step.
const SLOT_ROWS: usize = 8;
/// From this many rows on the experts run grouped (one matmul per expert) instead of row by row.
const GROUPED_ROWS: u32 = 16;

struct Layer {
    q: WeightBuf,
    k: WeightBuf,
    v: WeightBuf,
    out: WeightBuf,
    /// Convolutions and temperatures (cca_mix.comp).
    conv: Buffer,
    /// Scales of the residual around attention, then the FFN norm (scaled_residual_norm.comp).
    mid: Buffer,
    /// Scales of the residual around the FFN, then the norm of the next layer or the output.
    end: Buffer,
    router_in: WeightBuf,
    /// How the state moves (scaled_residual_norm.comp).
    router_mid: Buffer,
    /// The hidden layers with their biases.
    router_fc: [(WeightBuf, Buffer); 2],
    router_out: WeightBuf,
    router_bias: Buffer,
    /// The experts, with the bytes of one.
    gate_up: (WeightBuf, u64),
    down: (WeightBuf, u64),
    /// State before the last verification and the rows of its tokens.
    snap: Buffer,
}

struct Heads {
    out: WeightBuf,
    w1: WeightBuf,
    w2: WeightBuf,
    /// Final-norm states of the canvas rows.
    h: Buffer,
    logits: Buffer,
    markov: Buffer,
    y: Buffer,
    /// The last token, then the drafts.
    ids: Buffer,
}

struct Scratch {
    x: Buffer,
    cur: Buffer,
    upd: Buffer,
    /// Raw and mixed q, k, v rows (sections, see `kv_base`).
    raw: Buffer,
    qkv: Buffer,
    y: Buffer,
    router_y: Buffer,
    router_h: Buffer,
    router_state: Buffer,
    ids: Buffer,
    ws: Buffer,
    list: Buffer,
    gate_up: Buffer,
    mid: Buffer,
    /// Final-norm states and logits of the wanted rows.
    h_out: Buffer,
    logits: Buffer,
    argmax: Buffer,
    pt: Buffer,
}

/// What a pass returns.
#[derive(Clone, Copy, PartialEq)]
enum Want {
    /// What `Out` asks of the last row.
    Last(Out),
    /// The best token of every row (at most `MAX_DRAFTS + 1`).
    Argmax,
    /// The logits of every row.
    Logits,
}

const NOTHING: Want = Want::Last(Out {
    logits: false,
    hidden: false,
});

/// How the tokens of a pass run.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The state moves on, nothing else is kept.
    Plain,
    /// Keeps the states after every token (`restore_recurrent_to`); `true`: with a canvas after the first token.
    Verify(bool),
    /// A token and its canvas, for the canvas alone: the state stays.
    Canvas,
}

pub struct ZayaVkExec {
    ctx: Arc<VkContext>,
    cfg: ZayaCfg,
    max_ctx: usize,
    pb: usize,
    pacer: SubmitPacer,
    /// Layers after which decode submits what it has, so that the GPU starts while the CPU records the rest.
    decode_split: usize,
    tok_embd: WeightBuf,
    output: Option<WeightBuf>,
    scale_in: (Buffer, Buffer),
    /// Only the last quarter is used: the norm of the first layer.
    first_norm: Buffer,
    layers: Vec<Layer>,
    heads: Option<Heads>,
    canvas: CanvasState,
    seq: SeqStore,
    /// The next pass starts from the state after this token of the last verification.
    go_back: Option<usize>,
    /// Sequences of the running multi-slot step (empty: all rows belong to the working sequence).
    rows: Vec<RowSeq>,
    b: Scratch,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

/// KV bytes per page of a sequence, and of its largest buffer.
pub(crate) fn kv_page_bytes(g: &GgufFile) -> Result<(u64, u64), EngineError> {
    let c = ZayaCfg::from_gguf(g)?;
    let page = ocak_vk::kv_page_words(N_KV, c.head_dim) as u64 * 4;
    Ok((c.n_layer as u64 * page, page))
}

/// Rounded to bf16, two values per word. The published weights are bf16 to begin with.
fn bf16_words(v: &[f32]) -> Vec<u32> {
    let half = |x: f32| {
        let b = x.to_bits();
        if x.is_finite() {
            ((b >> 16) + (b >> 15 & 1)) & 0xffff
        } else {
            b >> 16
        }
    };
    v.chunks(2)
        .map(|p| half(p[0]) | half(p.get(1).copied().unwrap_or(0.0)) << 16)
        .collect()
}

fn words(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The layout of cca_mix.comp.
fn conv_params(v: &LayerVecs) -> Vec<u32> {
    let vecs = [&v.conv[..], &v.conv_bias, &v.grp_bias, &v.temp, &[0.0; 2]].concat();
    [words(&vecs), bf16_words(&v.grp)].concat()
}

/// Router logits per row: the experts and "skip", padded.
fn router_classes(c: &ZayaCfg) -> usize {
    (c.n_exp + 1).next_multiple_of(16)
}

impl Heads {
    fn new(ctx: &Arc<VkContext>, c: &ZayaCfg, h: &DraftHeads) -> Result<Self, EngineError> {
        let up = |m: &HeadMat| {
            let buf = ctx.create_device_buffer(m.data.len() as u64).map_err(be)?;
            ctx.upload(&buf, 0, &m.data).map_err(be)?;
            Ok::<_, EngineError>(WeightBuf {
                buf,
                ty: WType::from_ggml(m.ty).map_err(be)?,
                k: m.k as u32,
                m: c.n_vocab as u32,
            })
        };
        let mk = |n: usize| ctx.create_device_buffer((n.max(16) * 4) as u64).map_err(be);
        Ok(Self {
            out: up(&h.out)?,
            w1: up(&h.w1)?,
            w2: up(&h.w2)?,
            h: mk(CANVAS * c.n_embd)?,
            logits: mk(MAX_DRAFTS * c.n_vocab)?,
            markov: mk(h.w1.k)?,
            y: mk(c.n_vocab)?,
            ids: mk(MAX_DRAFTS + 1)?,
        })
    }
}

impl ZayaVkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        Self::with_drafts(g, max_ctx, drafting())
    }

    pub fn with_drafts(g: Arc<GgufFile>, max_ctx: usize, drafts: bool) -> Result<Self, EngineError> {
        let cfg = ZayaCfg::from_gguf(&g)?;
        if !cfg.n_router.is_multiple_of(32) || cfg.n_exp > 255 || !cfg.head_dim.is_multiple_of(16) {
            return Err(EngineError::Unsupported(format!(
                "zaya1: {} experts, a router of {} or heads of {} beyond the Vulkan kernels",
                cfg.n_exp, cfg.n_router, cfg.head_dim
            )));
        }
        let ctx = VkContext::new().map_err(be)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok());
        let pb = env("OCAK_ZAYA_PB").unwrap_or(1024).clamp(32, 2048);
        let (ne, nv, nr, raw) = (cfg.n_embd, cfg.n_vocab, cfg.n_router, cfg.raw());

        let up = |v: &[f32]| upload_f32(&ctx, v);
        let up_words = |v: &[u32]| upload_f32(&ctx, bytemuck::cast_slice(v));
        let matrix = |v: &[f32], k: usize| {
            Ok::<_, EngineError>(WeightBuf {
                buf: up_words(&bf16_words(v))?,
                ty: WType::BF16,
                k: k as u32,
                m: (v.len() / k) as u32,
            })
        };
        let tok_embd = upload_weight(&ctx, &g, &req(&g, "token_embd.weight", &[ne, nv])?, false)?;
        let output = g
            .tensor("output.weight")
            .is_some()
            .then(|| upload_weight(&ctx, &g, &req(&g, "output.weight", &[ne, nv])?, false))
            .transpose()?;
        let loaded = (0..cfg.n_layer).map(|l| load_layer(&g, &cfg, l)).collect::<Result<Vec<_>, _>>()?;
        let output_norm = req_f32(&g, "output_norm.weight", &[ne])?;
        let mk = |n: usize| ctx.create_device_buffer((n.max(16) * 4) as u64).map_err(be);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (l, (v, m)) in loaded.iter().enumerate() {
            let next = loaded.get(l + 1).map_or(&output_norm, |(v, _)| &v.attn_norm);
            let experts = |t| upload_experts(&ctx, &g, t, false).map(|(w, slice, _)| (w, slice));
            let mut router_out = v.r_out.clone();
            router_out.resize(router_classes(&cfg) * nr, 0.0);
            layers.push(Layer {
                q: upload_weight(&ctx, &g, &m.q, false)?,
                k: upload_weight(&ctx, &g, &m.k, false)?,
                v: upload_weight(&ctx, &g, &m.v, false)?,
                out: upload_weight(&ctx, &g, &m.out, false)?,
                conv: up_words(&conv_params(v))?,
                mid: up(&[&v.attn_res.concat()[..], &v.ffn_norm].concat())?,
                end: up(&[&v.ffn_res.concat()[..], next].concat())?,
                router_in: matrix(&v.r_in.0, ne)?,
                router_mid: up(&[
                    &vec![1.0; nr][..],
                    v.r_prev.as_ref().unwrap_or(&vec![0.0; nr]),
                    &v.r_in.1,
                    &v.r_norm,
                ]
                .concat())?,
                router_fc: [
                    (matrix(&v.r_fc1.0, nr)?, up(&v.r_fc1.1)?),
                    (matrix(&v.r_fc2.0, nr)?, up(&v.r_fc2.1)?),
                ],
                router_out: matrix(&router_out, nr)?,
                router_bias: up(&v.r_bias)?,
                gate_up: experts(&m.gate_up)?,
                down: experts(&m.down)?,
                snap: mk((2 + MAX_DRAFTS + 1) * raw)?,
            });
        }
        let first_norm = up(&[&vec![0.0; 3 * ne][..], &loaded[0].0.attn_norm].concat())?;

        // A canvas takes KV positions after the last token.
        let room = max_ctx + CANVAS;
        let seq = SeqStore::new(
            Arc::clone(&ctx),
            SeqShape {
                n_rec: cfg.n_layer,
                conv_bytes: (2 * raw * 4) as u64,
                state_bytes: 0,
                kv_page_bytes: vec![kv_page_bytes(&g)?.1; cfg.n_layer],
                max_ctx: room,
            },
        )?;
        let rows = pb.max(1 + CANVAS + MAX_DRAFTS);
        let row = |n: usize| mk(rows * n);
        let pages: Vec<u32> = (0..room.div_ceil(PAGE_TOKENS) as u32).collect();
        let pt = mk(pages.len())?;
        ctx.upload(&pt, 0, bytemuck::cast_slice(&pages)).map_err(be)?;
        let b = Scratch {
            x: row(ne)?,
            cur: row(ne)?,
            upd: row(ne)?,
            raw: row(raw)?,
            qkv: row(raw)?,
            y: row(cfg.n_head * cfg.head_dim)?,
            router_y: row(nr.max(router_classes(&cfg)))?,
            router_h: row(nr.max(router_classes(&cfg)))?,
            router_state: row(nr)?,
            ids: row(1)?,
            ws: row(1)?,
            list: mk((rows + 1) * cfg.n_exp)?,
            gate_up: row(2 * cfg.n_ff)?,
            mid: row(cfg.n_ff)?,
            h_out: mk((MAX_DRAFTS + 1) * ne)?,
            logits: mk((MAX_DRAFTS + 1) * nv)?,
            argmax: mk(MAX_DRAFTS + 1)?,
            pt,
        };
        let heads = if drafts { DraftHeads::load(&g, &cfg) } else { None };
        let heads = heads.and_then(|h| match Heads::new(&ctx, &cfg, &h) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("ocak: draft heads not used: {e}");
                None
            }
        });
        eprintln!(
            "ocak: zaya1 vk: {} layers, {} experts, {}, max_ctx={max_ctx}, pb={pb}",
            cfg.n_layer,
            cfg.n_exp,
            if heads.is_some() { "drafts for itself" } else { "no drafts" },
        );
        let mut exec = Self {
            scale_in: (
                up(&req_f32(&g, "res_scale_in.weight", &[ne])?)?,
                up(&req_f32(&g, "res_scale_in.bias", &[ne])?)?,
            ),
            last_logits: vec![0.0; nv],
            last_hidden: vec![0.0; ne],
            pacer: SubmitPacer::for_device(8, ctx.is_amd_apu()),
            decode_split: env("OCAK_ZAYA_SPLIT").unwrap_or(8),
            ctx: Arc::clone(&ctx),
            cfg,
            max_ctx,
            pb,
            tok_embd,
            output,
            first_norm,
            layers,
            heads,
            canvas: CanvasState::new(),
            seq,
            go_back: None,
            rows: Vec::new(),
            b,
        };
        exec.reset_recurrent()?;
        Ok(exec)
    }

    fn proj(rec: &mut Recorder<'_>, w: &WeightBuf, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, rows: u32) {
        if rows == 1 {
            rec.qmv(w.ty, &w.buf, 0, x, x_off, y, y_off, w.k, w.m);
        } else {
            rec.qmm(w.ty, &w.buf, 0, x, x_off, y, y_off, w.k, w.m, rows);
        }
    }

    /// Row `i` of `ids` picks the expert that maps row `i` of `x` to row `i` of `y`.
    fn experts(&self, rec: &mut Recorder<'_>, (w, slice): &(WeightBuf, u64), x: &Buffer, y: &Buffer, rows: u32) {
        let (b, n_exp) = (&self.b, self.cfg.n_exp as u32);
        let grouped = rows >= GROUPED_ROWS
            && rec.qmm_grouped(
                w.ty,
                &w.buf,
                0,
                *slice,
                x,
                0,
                w.k,
                1,
                rows,
                y,
                0,
                w.k,
                w.m,
                n_exp,
                Some(&b.list),
                rows,
            );
        if !grouped {
            // The int8 kernels take up to 32 rows.
            for at in (0..rows).step_by(32) {
                let n = (rows - at).min(32);
                let (xo, yo) = (at as u64 * w.k as u64, at as u64 * w.m as u64);
                rec.qmv_id_batch(w.ty, &w.buf, &b.ids, at, n, x, xo, w.k, y, yo, w.k, w.m, *slice);
            }
        }
    }

    /// Where the k and the v rows start in the `raw` and `qkv` buffers.
    fn kv_base(&self) -> [u32; 2] {
        let rows = self.pb.max(1 + CANVAS + MAX_DRAFTS);
        let (qd, kvd) = (self.cfg.n_head * self.cfg.head_dim, N_KV * self.cfg.head_dim);
        [(rows * qd) as u32, (rows * (qd + kvd)) as u32]
    }

    /// Attention of layer `l` on the normed input `b.cur`, result in `b.upd`: `bt` rows, of which `canvas` after the
    /// first are a canvas.
    fn record_attention(&self, rec: &mut Recorder<'_>, l: usize, seqs: &[(&SeqSet, u32)], pos0: u32, bt: u32, canvas: u32, mode: Mode) {
        let (c, b, w) = (&self.cfg, &self.b, &self.layers[l]);
        let (nh, hd, n_kv) = (c.n_head as u32, c.head_dim as u32, N_KV as u32);
        let (qd, kvd) = (nh * hd, n_kv * hd);
        let base = self.kv_base();
        let [kb, vb] = base.map(u64::from);
        for (w, off) in [(&w.q, 0), (&w.k, kb), (&w.v, vb)] {
            Self::proj(rec, w, &b.cur, 0, &b.raw, off, bt);
        }
        rec.barrier();
        // (sequence, first row, position, rows)
        let parts: Vec<_> = if seqs.is_empty() {
            vec![(&self.seq.work, 0, pos0, bt)]
        } else {
            seqs.iter().enumerate().map(|(t, (s, pos))| (*s, t as u32, *pos, 1)).collect()
        };
        for &(s, row0, pos, n) in &parts {
            let bufs = [&b.raw, &s.conv[l], &w.conv, &b.qkv];
            rec.cca_mix(bufs, [nh, hd, c.n_rot as u32], c.theta, base, row0, pos, canvas, n);
        }
        rec.barrier();
        let kv_write = |rec: &mut Recorder<'_>, s: &SeqSet, row: u32, pos: u32, n: u32| {
            let off = row as u64 * kvd as u64;
            rec.kv_write_batch(&b.qkv, kb + off, &b.qkv, vb + off, &s.kv[l], 0, &b.pt, 0, pos, kvd, hd, n);
        };
        let attend = |rec: &mut Recorder<'_>, s: &SeqSet, row: u32, pos: u32, n: u32| {
            let off = row as u64 * qd as u64;
            if n >= 16 {
                rec.attention_prefill(&b.qkv, off, &s.kv[l], 0, &b.pt, 0, &b.y, off, nh, n_kv, hd, pos, 0, n);
            } else {
                for t in 0..n {
                    let off = off + t as u64 * qd as u64;
                    rec.attention_swa(&b.qkv, off, &s.kv[l], 0, &b.pt, 0, &b.y, off, nh, n_kv, hd, pos + t, 0);
                }
            }
        };
        if mode != Mode::Canvas {
            for &(s, row0, _, n) in &parts {
                let snap = matches!(mode, Mode::Verify(_)).then_some(&w.snap);
                rec.cca_state(&b.raw, &s.conv[l], snap, [nh, hd], base, row0, n - canvas, canvas);
            }
        }
        if canvas > 0 {
            let s = &self.seq.work;
            kv_write(rec, s, 0, pos0, 1 + canvas);
            rec.barrier();
            attend(rec, s, 0, pos0, 1);
            rec.set_attn_vis_end(pos0 + 1 + canvas);
            attend(rec, s, 1, pos0 + 1, canvas);
            rec.set_attn_vis_end(0);
            let rest = bt - 1 - canvas;
            if rest > 0 {
                rec.barrier();
                kv_write(rec, s, 1 + canvas, pos0 + 1, rest);
                rec.barrier();
                attend(rec, s, 1 + canvas, pos0 + 1, rest);
            }
        } else {
            for &(s, row0, pos, n) in &parts {
                kv_write(rec, s, row0, pos, n);
            }
            rec.barrier();
            for &(s, row0, pos, n) in &parts {
                attend(rec, s, row0, pos, n);
            }
        }
        rec.barrier();
        Self::proj(rec, &w.out, &b.y, 0, &b.upd, 0, bt);
        rec.barrier();
    }

    /// The routed FFN of layer `l` on the normed input `b.cur`: result in `b.upd`, weight of each row in `b.ws`.
    fn record_ffn(&self, rec: &mut Recorder<'_>, l: usize, bt: u32) {
        let (c, b, w) = (&self.cfg, &self.b, &self.layers[l]);
        Self::proj(rec, &w.router_in, &b.cur, 0, &b.router_y, 0, bt);
        rec.barrier();
        let nr = c.n_router as u32;
        // The state of the previous layer is part of this one's.
        let rows = [0, 0, bt];
        rec.scaled_residual_norm(
            &b.router_state,
            Some(&b.router_y),
            None,
            &w.router_mid,
            &b.router_h,
            nr,
            c.eps,
            l == 0,
            rows,
        );
        rec.barrier();
        let (mut x, mut y) = (&b.router_h, &b.router_y);
        for (fc, bias) in &w.router_fc {
            Self::proj(rec, fc, x, 0, y, 0, bt);
            rec.barrier();
            rec.bias_act_mode(y, 0, bias, bt * nr, nr, 2);
            rec.barrier();
            (x, y) = (y, x);
        }
        Self::proj(rec, &w.router_out, x, 0, y, 0, bt);
        rec.barrier();
        rec.zaya_route([y, &w.router_bias, &b.ids, &b.ws], c.n_exp as u32, w.router_out.m, bt);
        rec.barrier();
        if bt >= GROUPED_ROWS {
            rec.moe_group(&b.ids, &b.list, bt, c.n_exp as u32, bt);
            rec.barrier();
        }
        self.experts(rec, &w.gate_up, &b.cur, &b.gate_up, bt);
        rec.barrier();
        rec.swiglu_split(&b.gate_up, &b.mid, bt, c.n_ff as u32);
        rec.barrier();
        self.experts(rec, &w.down, &b.mid, &b.upd, bt);
        rec.barrier();
    }

    /// Records the return to the state that `restore_recurrent_to` asked for.
    fn record_go_back(&self, rec: &mut Recorder<'_>, k: usize) {
        let row = self.cfg.raw() as u64 * 4;
        for (l, s) in self.layers.iter().zip(&self.seq.work.conv) {
            rec.copy_buf_region(&l.snap, (k as u64 + 1) * row, s, 0, 2 * row);
        }
        rec.barrier();
    }

    /// Before the working state is read or handed over.
    fn settle(&mut self) -> Result<(), EngineError> {
        self.canvas.clear();
        if let Some(k) = self.go_back.take() {
            let mut rec = begin(&self.ctx)?;
            self.record_go_back(&mut rec, k);
            rec.finish_and_wait().map_err(be)?;
        }
        Ok(())
    }

    /// Runs `tokens`; the best tokens or the logits of every row, as `want` says.
    fn run(&mut self, tokens: &[u32], pos0: usize, want: Want, mode: Mode) -> Result<(Vec<u32>, Vec<Vec<f32>>), EngineError> {
        let n_tok = tokens.len() as u32;
        if n_tok == 0 {
            return Ok(Default::default());
        }
        let canvas = if matches!(mode, Mode::Verify(true) | Mode::Canvas) {
            self.canvas.len as u32
        } else {
            0
        };
        if self.rows.is_empty() {
            let end = pos0 + tokens.len();
            if end > self.max_ctx {
                return Err(EngineError::Context(format!("pos {} >= max_ctx {}", end - 1, self.max_ctx)));
            }
            self.seq.ensure_cap(end.max(pos0 + 1 + canvas as usize))?;
            self.canvas.clear();
        }
        let back = if self.rows.is_empty() { self.go_back.take() } else { None };
        let (c, b) = (&self.cfg, &self.b);
        let (ne, nv) = (c.n_embd as u32, c.n_vocab as u32);
        let bt = n_tok + canvas;
        let seqs = self.seq.of_rows(&self.rows);
        let mut rec = begin(&self.ctx)?;
        if let Some(k) = back {
            self.record_go_back(&mut rec, k);
        }
        let mask = [c.mask_token; CANVAS];
        let ids: Vec<u32> = [&tokens[..1], &mask[..canvas as usize], &tokens[1..]].concat();
        rec.embed_batch(self.tok_embd.ty, &self.tok_embd.buf, &ids, &b.x, 0, ne);
        rec.barrier();
        rec.bias_act_mode(&b.x, 0, &self.scale_in.1, bt * ne, ne, 0);
        rec.barrier();
        rec.mul_cols_act(&b.x, 0, Some(&self.scale_in.0), bt * ne, ne, 1.0, false);
        rec.barrier();
        rec.scaled_residual_norm(&b.x, None, None, &self.first_norm, &b.cur, ne, c.eps, false, [0, 0, bt]);
        rec.barrier();
        let n_layer = self.layers.len();
        let mut paced = 0usize;
        for (l, w) in self.layers.iter().enumerate() {
            self.record_attention(&mut rec, l, &seqs, pos0 as u32, bt, canvas, mode);
            if l + 1 == n_layer && want == NOTHING && canvas == 0 {
                break;
            }
            rec.scaled_residual_norm(&b.x, Some(&b.upd), None, &w.mid, &b.cur, ne, c.eps, false, [0, 0, bt]);
            rec.barrier();
            self.record_ffn(&mut rec, l, bt);
            rec.scaled_residual_norm(&b.x, Some(&b.upd), Some(&b.ws), &w.end, &b.cur, ne, c.eps, false, [0, 0, bt]);
            rec.barrier();
            if l + 1 == n_layer {
                break;
            }
            if bt as usize >= MIN_ROWS {
                let (rows, keys) = (bt as usize, pos0 + bt as usize);
                paced += 1;
                if paced >= self.pacer.layers(rows, keys) {
                    let t0 = std::time::Instant::now();
                    rec.finish_and_wait().map_err(be)?;
                    self.pacer.record(paced, rows, keys, t0.elapsed());
                    paced = 0;
                    rec = begin(&self.ctx)?;
                }
            } else if self.decode_split > 0 && (l + 1).is_multiple_of(self.decode_split) && (l + 1 == self.decode_split || bt > 1) {
                rec.split().map_err(be)?;
            }
        }
        if let (true, Some(h)) = (canvas > 0, &self.heads) {
            rec.copy(&b.cur, ne as u64, &h.h, 0, canvas * ne);
        }
        // The wanted rows of `cur`, back to back.
        let (n_out, logits, best) = match want {
            Want::Last(o) => ((o.logits || o.hidden) as u32, o.logits, false),
            Want::Argmax => (n_tok, false, true),
            Want::Logits => (n_tok, true, false),
        };
        if n_out > 0 {
            if n_out == 1 {
                rec.copy(&b.cur, (bt - 1) as u64 * ne as u64, &b.h_out, 0, ne);
            } else {
                rec.copy(&b.cur, 0, &b.h_out, 0, ne);
                let from = (1 + canvas) as u64 * ne as u64;
                rec.copy(&b.cur, from, &b.h_out, ne as u64, (n_out - 1) * ne);
            }
            rec.barrier();
        }
        if logits || best {
            Self::proj(
                &mut rec,
                self.output.as_ref().unwrap_or(&self.tok_embd),
                &b.h_out,
                0,
                &b.logits,
                0,
                n_out,
            );
            rec.barrier();
        }
        if best {
            for i in 0..n_out {
                rec.argmax_at(&b.logits, i as u64 * nv as u64, &b.argmax, i, nv);
            }
            rec.barrier();
        }
        let mut ids = vec![0u32; if best { n_out as usize } else { 0 }];
        let mut all = vec![0.0f32; if want == Want::Logits { n_out as usize * c.n_vocab } else { 0 }];
        let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::new();
        match want {
            Want::Argmax => reads.push((&b.argmax, 0, bytemuck::cast_slice_mut(&mut ids))),
            Want::Logits => reads.push((&b.logits, 0, bytemuck::cast_slice_mut(&mut all))),
            Want::Last(o) => {
                if o.hidden {
                    reads.push((&b.h_out, 0, bytemuck::cast_slice_mut(&mut self.last_hidden)));
                }
                if o.logits {
                    reads.push((&b.logits, 0, bytemuck::cast_slice_mut(&mut self.last_logits)));
                }
            }
        }
        if reads.is_empty() {
            rec.finish_and_wait().map_err(be)?;
        } else {
            rec.finish_and_read(&mut reads).map_err(be)?;
        }
        if canvas > 0 {
            self.canvas.set(pos0);
        }
        Ok((ids, all.chunks(c.n_vocab).map(<[f32]>::to_vec).collect()))
    }

    fn verify(&mut self, tokens: &[u32], pos0: usize, want: Want) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        if tokens.is_empty() || tokens.len() > MAX_DRAFTS + 1 {
            return Ok(None);
        }
        let canvas = std::mem::take(&mut self.canvas.attach) && self.heads.is_some();
        self.run(tokens, pos0, want, Mode::Verify(canvas)).map(Some)
    }
}

type Verified<T> = Option<(Vec<T>, Vec<Vec<f32>>)>;

impl Executor for ZayaVkExec {
    fn name(&self) -> String {
        format!("vulkan (zaya1, {})", self.ctx.device_name())
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        self.seq.slot_alloc(id)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.settle()?;
        self.seq.slot_swap(id)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.settle()?;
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
            let r = self.run(&tokens, 0, Want::Logits, Mode::Plain);
            self.rows.clear();
            out.extend(r?.1);
        }
        Ok(Some(out))
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        self.settle()?;
        self.seq.park(id, len)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        self.settle()?;
        self.seq.unpark(id)
    }

    fn drop_parked(&mut self, id: usize) {
        self.seq.drop_parked(id);
    }

    fn parked_bytes(&self) -> u64 {
        self.seq.parked_bytes()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.canvas.clear();
        self.go_back = None;
        self.seq.reset()
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.run(&[token], pos, Want::Last(out), Mode::Plain).map(drop)
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        Ok(self.run(&[token], pos, Want::Argmax, Mode::Plain)?.0.first().copied())
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let mut off = 0;
        while off < tokens.len() {
            let end = (off + self.pacer.rows(self.pb, pos0 + off)).min(tokens.len());
            let want = if end == tokens.len() { Want::Last(out) } else { NOTHING };
            self.run(&tokens[off..end], pos0 + off, want, Mode::Plain)?;
            off = end;
        }
        Ok(())
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb
    }

    fn max_verify_drafts(&self) -> usize {
        MAX_DRAFTS
    }

    fn forward_verify_argmax(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Verified<u32>, EngineError> {
        let r = self.verify(tokens, pos0, Want::Argmax)?;
        Ok(r.map(|(ids, _)| (ids, vec![Vec::new(); tokens.len()])))
    }

    fn forward_verify_logits(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Verified<Vec<f32>>, EngineError> {
        let r = self.verify(tokens, pos0, Want::Logits)?;
        Ok(r.map(|(_, logits)| (logits, vec![Vec::new(); tokens.len()])))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        if k > MAX_DRAFTS {
            return Err(EngineError::Backend(format!("zaya1: no state after token {k}")));
        }
        self.go_back = Some(k);
        Ok(())
    }

    fn self_drafts(&self) -> usize {
        if self.heads.is_some() {
            self.canvas.drafts
        } else {
            0
        }
    }

    fn self_draft(&mut self, token: u32, pos: usize, n: usize, _pt: &[u32]) -> Result<Vec<u32>, EngineError> {
        if self.heads.is_none() || n == 0 || pos >= self.max_ctx {
            return Ok(Vec::new());
        }
        if self.canvas.rows(pos, n).is_none() {
            self.run(&[token], pos, NOTHING, Mode::Canvas)?;
        }
        self.canvas.attach = true;
        let (Some((row, n)), Some(h)) = (self.canvas.rows(pos, n), &self.heads) else {
            return Ok(Vec::new());
        };
        let (ne, nv) = (self.cfg.n_embd as u64, self.cfg.n_vocab as u32);
        let mut rec = begin(&self.ctx)?;
        rec.update(&h.ids, 0, bytemuck::bytes_of(&token));
        Self::proj(&mut rec, &h.out, &h.h, row as u64 * ne, &h.logits, 0, n as u32);
        rec.barrier();
        for i in 0..n as u32 {
            let at = i as u64 * nv as u64;
            rec.embed_id(h.w1.ty, &h.w1.buf, &h.ids, i, &h.markov, 0, h.w1.k);
            rec.barrier();
            Self::proj(&mut rec, &h.w2, &h.markov, 0, &h.y, 0, 1);
            rec.barrier();
            rec.add(&h.logits, at, &h.y, 0, nv);
            rec.barrier();
            rec.argmax_at(&h.logits, at, &h.ids, i + 1, nv);
            rec.barrier();
        }
        let mut drafts = vec![0u32; n];
        let mut reads: [(&Buffer, u64, &mut [u8]); 1] = [(&h.ids, 4, bytemuck::cast_slice_mut(&mut drafts))];
        rec.finish_and_read(&mut reads).map_err(be)?;
        Ok(drafts)
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.settle()?;
        self.seq.export().map(Some)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.settle()?;
        self.seq.import(data)
    }

    fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}
