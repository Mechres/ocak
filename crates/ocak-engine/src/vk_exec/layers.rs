//! Recording of the layers: one token, or a batch of rows.

use super::*;

/// `rec.qmm` in groups of 8 rows, which is faster than the prompt tiles for a small matrix.
fn by_eight(rec: &mut Recorder<'_>, w: &WeightBuf, x: &Buffer, y: &Buffer, rows: u32) {
    for at in (0..rows).step_by(8) {
        let (from, to) = (at as u64 * w.k as u64, at as u64 * w.m as u64);
        rec.qmm(w.ty, &w.buf, 0, x, from, y, to, w.k, w.m, (rows - at).min(8));
    }
}

/// What `Recorder::two_streams` does, in this order.
const STREAMS_MERGE: u32 = 1;
const STREAMS_START: u32 = 2;
const STREAMS_ROUTE: u32 = 4;
const STREAMS_MEAN: u32 = 8;

/// Pre-attention / pre-FFN norm: `out = rms_norm(x) * w`, or a plain copy for OLMo 2, whose sub-layers read the
/// raw residual stream. `batch` consecutive rows of `n` floats.
pub(super) fn pre_norm(
    rec: &mut Recorder<'_>,
    c: &ModelConfig,
    x: &Buffer,
    x_off: u64,
    w: &Buffer,
    out: &Buffer,
    out_off: u64,
    n: u32,
    batch: u32,
) {
    if c.pre_norms {
        rec.rms_norm_batch(x, x_off, w, 0, out, out_off, n, c.eps, batch);
    } else {
        rec.copy(x, x_off, out, out_off, n * batch);
    }
}

/// Residual add followed by the pre-norm of the next sub-layer (`x += r; out = norm(x)`), fused unless the model has
/// no pre-norms.
fn add_pre_norm(
    rec: &mut Recorder<'_>,
    c: &ModelConfig,
    x: &Buffer,
    x_off: u64,
    r: &Buffer,
    r_off: u64,
    w: &Buffer,
    out: &Buffer,
    out_off: u64,
    n: u32,
    batch: u32,
) {
    if c.pre_norms {
        rec.add_rms_norm_batch(x, x_off, r, r_off, w, 0, out, out_off, n, c.eps, batch);
    } else {
        rec.add(x, x_off, r, r_off, n * batch);
        rec.barrier();
        rec.copy(x, x_off, out, out_off, n * batch);
    }
}

impl VkExec {
    /// Applies the input-embedding scale (Gemma) and the inverse Hadamard (Prism) after an embedding lookup.
    pub(super) fn maybe_inv_hadamard_embd(&self, rec: &mut ocak_vk::Recorder<'_>, batch: u32) {
        if self.cfg.embd_scale != 1.0 {
            rec.barrier();
            rec.scale(&self.x, 0, batch * self.cfg.n_embd as u32, self.cfg.embd_scale);
            rec.barrier();
        }
        if self.embd_inv_hadamard {
            let ne = self.cfg.n_embd as u32;
            let signs = self.hdmd_signs.get(&ne).map(|b| b.as_ref());
            rec.hadamard(&self.x, 0, signs, &self.x, 0, ne, self.hdmd_block_size, batch, true, None);
            rec.barrier();
        }
        if self.cfg.embd_norm {
            rec.barrier();
            let ne = self.cfg.n_embd as u32;
            rec.rms_norm_batch(&self.x, 0, &self.ones, 0, &self.x, 0, ne, self.cfg.eps, batch);
            rec.barrier();
        }
    }

    /// One projection `out = W * src` for `batch` rows: the single-row `qmv` when `multi` is false,
    /// the batched `qmm` otherwise (the two paths keep their own kernels and numerics).
    #[allow(clippy::too_many_arguments)]
    fn record_proj(&self, rec: &mut Recorder<'_>, w: &WeightBuf, src: &Buffer, src_off: u64, out: &Buffer, batch: u32, multi: bool) {
        if multi {
            rec.qmm(w.ty, &w.buf, 0, src, src_off, out, 0, w.k, w.m, batch);
        } else {
            rec.qmv(w.ty, &w.buf, 0, src, src_off, out, 0, w.k, w.m);
        }
    }

    /// Applies `ModelConfig::query_scale` to the queries, one row of `qd` values per position.
    pub(super) fn grow_queries(&self, rec: &mut Recorder<'_>, qd: u32, pos: impl Iterator<Item = usize>) {
        if self.cfg.attn_temp.is_none() {
            return;
        }
        let scales: Vec<f32> = pos.map(|p| self.cfg.query_scale(p)).collect();
        let mut row = 0;
        for same in scales.chunk_by(|a, b| a == b) {
            if same[0] != 1.0 {
                rec.scale(&self.q, row * qd as u64, same.len() as u32 * qd, same[0]);
            }
            row += same.len() as u64;
        }
        if scales.iter().any(|s| *s != 1.0) {
            rec.barrier();
        }
    }

    /// Attention output block shared by the decode paths: query/head gates, then the `wo` projection
    /// into `self.o`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_attn_out(
        &self,
        rec: &mut Recorder<'_>,
        wo: &WeightBuf,
        bo: Option<&Buffer>,
        gated_q: bool,
        head_gate: bool,
        batch: u32,
        multi: bool,
    ) {
        let c = &self.cfg;
        if gated_q {
            rec.mul_sigmoid(&self.attn, &self.q_gate, batch * (c.n_head * c.head_dim) as u32);
            rec.barrier();
        }
        if head_gate {
            if multi {
                rec.mul_head_sigmoid_batch(&self.attn, &self.head_gate_buf, c.n_head as u32, c.head_dim as u32, batch);
            } else {
                rec.mul_head_sigmoid(&self.attn, &self.head_gate_buf, c.n_head as u32, c.head_dim as u32);
            }
            rec.barrier();
        }
        let (oin, ooff) = self.prepare_hadamard(rec, &self.attn, 0, wo.k, batch, wo.hadamard, None);
        self.record_proj(rec, wo, oin, ooff, &self.o, batch, multi);
        rec.barrier();
        if let Some(b) = bo {
            rec.add_bias_batch(&self.o, 0, b, 0, wo.m, batch);
            rec.barrier();
        }
    }

    /// Dense (non-MoE) FFN of layer `l` over `batch` rows of `self.xn`, result in `self.o`.
    fn record_dense_ffn(&self, rec: &mut Recorder<'_>, l: &VkLayer, batch: u32, multi: bool) {
        self.record_ffn(rec, [&l.gate, &l.up, &l.down], &self.o, batch, multi);
        self.record_host_neurons(rec, l, batch, multi);
    }

    /// Adds the neurons in host memory (`CpuFfn`), computed by the GPU, to `self.o`.
    fn record_host_neurons(&self, rec: &mut Recorder<'_>, l: &VkLayer, batch: u32, multi: bool) {
        if let (Some(f), Some(o)) = (&l.cpu_ffn, &self.o_host) {
            for [g, u, d] in std::iter::once(&f.gpu).chain(&f.pcie) {
                self.record_ffn(rec, [g, u, d], o, batch, multi);
                rec.add(&self.o, 0, o, 0, batch * self.cfg.n_embd as u32);
                rec.barrier();
            }
        }
    }

    pub(super) fn record_ffn(&self, rec: &mut Recorder<'_>, [gate, up, down]: [&WeightBuf; 3], out: &Buffer, batch: u32, multi: bool) {
        let c = &self.cfg;
        let ne = c.n_embd as u32;
        let (fin, foff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, gate.hadamard || up.hadamard, None);
        self.record_proj(rec, gate, fin, foff, &self.gate, batch, multi);
        self.record_proj(rec, up, fin, foff, &self.up, batch, multi);
        rec.barrier();
        if c.act_gelu {
            rec.geglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * gate.m, c.gelu_erf);
        } else if batch == 1 && !multi && !down.hadamard {
            rec.swiglu_for_matvec(&self.gate, &self.up, &self.act, 0, 1, (down.ty, down.k, down.m), None);
        } else {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * gate.m);
        }
        rec.barrier();
        let (din, doff) = self.prepare_hadamard(rec, &self.act, 0, down.k, batch, down.hadamard, None);
        self.record_proj(rec, down, din, doff, out, batch, multi);
        rec.barrier();
    }

    /// `record_dense_ffn` for one row with the CPU doing its share: submits the recording up to and including the GPU's
    /// share and goes on with the sum. The CPU computes when the next part is about to be submitted (`cpu_ffn_finish`),
    /// so that part is recorded while the GPU is busy.
    fn cpu_dense_ffn(&self, rec: &mut Recorder<'_>, li: usize, l: &VkLayer) -> Result<(), EngineError> {
        let nb = (self.cfg.n_embd * 4) as u64;
        let seq = {
            let mut io = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner());
            let io = io.as_mut().expect("CPU FFN buffers");
            io.seq = io.seq.wrapping_add(1).max(1);
            rec.copy_and_signal(&self.xn, &io.xn.buf, nb, nb, io.seq);
            io.seq
        };
        self.record_ffn(rec, [&l.gate, &l.up, &l.down], &self.o, 1, false);
        if let (Some([g, u, d]), Some(o)) = (l.cpu_ffn.as_ref().and_then(|f| f.pcie.as_ref()), &self.o_host) {
            self.record_ffn(rec, [g, u, d], o, 1, false);
            rec.add(&self.o, 0, o, 0, self.cfg.n_embd as u32);
            rec.barrier();
        }
        self.cpu_ffn_finish(rec);
        rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
        let mut io = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner());
        let io = io.as_mut().expect("CPU FFN buffers");
        io.due = Some((li, seq));
        rec.add(&self.o, 0, &io.o.buf, 0, self.cfg.n_embd as u32);
        rec.barrier();
        Ok(())
    }

    /// Computes the CPU's share that the recording since the last `split` waits for, if any. Before every submission.
    fn cpu_ffn_finish(&self, rec: &Recorder<'_>) {
        let mut io = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner());
        let Some(io) = io.as_mut() else { return };
        let Some((li, seq)) = io.due.take() else { return };
        let flag = self.cfg.n_embd * 4;
        let mut spins = 0u32;
        while io.xn.word(flag) != seq {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            // The submission is over: the input is there, or the device is lost, which the next submission reports.
            if spins.is_multiple_of(4096) && !rec.split_running().unwrap_or(false) {
                break;
            }
        }
        self.layers[li].cpu_ffn.as_ref().expect("CPU FFN layer").run(&self.cfg, io);
    }

    /// Two residual streams (`TwoStreams`): `flags` for `batch` rows, with the router of the next block.
    fn record_streams(&self, rec: &mut Recorder<'_>, router: Option<&(Buffer, Buffer)>, flags: u32, batch: u32) {
        let Some(m) = &self.cfg.mhc else { return };
        let it = if m.fixed_identity { 0 } else { m.iterations };
        let router = router.map(|(w, b)| (w, b));
        let ne = self.cfg.n_embd as u32;
        rec.two_streams(
            &self.streams,
            &self.x,
            &self.o,
            &self.stream_coef,
            router,
            ne,
            flags,
            it,
            m.pre_scale,
            batch,
        );
        rec.barrier();
    }

    /// The residual add after the attention: `x` becomes the FFN's input before its norm.
    fn record_streams_mid(&self, rec: &mut Recorder<'_>, l: &VkLayer, batch: u32) {
        self.record_streams(rec, l.routers.as_ref().map(|r| &r[1]), STREAMS_MERGE | STREAMS_ROUTE, batch);
    }

    /// The residual add that ends layer `li` where it or the next layer has two streams (never the model's last layer):
    /// `x` becomes the next layer's input before its norm.
    fn record_streams_end(&self, rec: &mut Recorder<'_>, li: usize, batch: u32) {
        let next = self.layers[li + 1].routers.as_ref().map(|r| &r[0]);
        let starts = self.cfg.two_streams(li + 1).is_some_and(|(_, first)| first);
        if self.layers[li].routers.is_none() {
            rec.add(&self.x, 0, &self.o, 0, batch * self.cfg.n_embd as u32);
            rec.barrier();
        } else if next.is_some() && !starts {
            return self.record_streams(rec, next, STREAMS_MERGE | STREAMS_ROUTE, batch);
        } else {
            self.record_streams(rec, None, STREAMS_MERGE | STREAMS_MEAN, batch);
        }
        if starts {
            self.record_streams(rec, next, STREAMS_START | STREAMS_ROUTE, batch);
        }
    }

    /// Whether `record_streams_end` replaces the residual add that ends layer `li`.
    fn streams_end(&self, li: usize) -> bool {
        self.layers[li].routers.is_some() || self.layers.get(li + 1).is_some_and(|l| l.routers.is_some())
    }

    /// Everything after a layer's mixer output (`self.o`) for `rows` rows of the residual stream: the
    /// post-attention norm, residual add + FFN norm, the FFN (MoE or dense), the post-FFN norm, the
    /// optional DeepStack addend, and the residual add fused with the next layer's input norm (or, for
    /// the last layer, the final norm / a plain add).
    pub(super) fn record_layer_tail(
        &self,
        rec: &mut Recorder<'_>,
        li: usize,
        rows: usize,
        multi: bool,
        deepstack_off: Option<u64>,
        last: LastLayer<'_>,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let l = &self.layers[li];
        let ne = c.n_embd as u32;
        let row = |b: usize| (b * c.n_embd) as u64;
        let skip_ffn = self.self_spec_active && rows == 1 && !multi && self.self_spec.as_ref().is_some_and(|s| s.should_skip_ffn(li));
        let next_li = if self.self_spec_active && rows == 1 && !multi {
            self.self_spec.as_ref().and_then(|s| s.next_active_layer(li, self.span.end))
        } else if li + 1 < self.span.end {
            Some(li + 1)
        } else {
            None
        };
        if skip_ffn {
            if let Some(pan) = &l.post_attn_norm {
                rec.rms_norm(&self.o, 0, pan, 0, &self.o, 0, ne, c.post_eps);
                rec.barrier();
            }
            if let Some(off) = deepstack_off {
                rec.add(&self.o, 0, &self.ds_buf, off, ne);
                rec.barrier();
            }
            if let Some(nli) = next_li {
                add_pre_norm(rec, c, &self.x, 0, &self.o, 0, &self.layers[nli].attn_norm, &self.xn, 0, ne, 1);
            } else {
                match last {
                    LastLayer::Norm(dst) => {
                        rec.add_rms_norm(&self.x, 0, &self.o, 0, &self.out_norm, 0, dst, 0, ne, c.eps);
                    }
                    LastLayer::Add => {
                        rec.add(&self.x, 0, &self.o, 0, ne);
                    }
                }
            }
            rec.barrier();
            return Ok(());
        }
        if let Some(pan) = &l.post_attn_norm {
            for b in 0..rows {
                rec.rms_norm(&self.o, row(b), pan, 0, &self.o, row(b), ne, c.post_eps);
            }
            rec.barrier();
        }
        if l.routers.is_some() {
            self.record_streams_mid(rec, l, rows as u32);
            pre_norm(rec, c, &self.x, 0, &l.ffn_norm, &self.xn, 0, ne, rows as u32);
        } else {
            for b in 0..rows {
                add_pre_norm(rec, c, &self.x, row(b), &self.o, row(b), &l.ffn_norm, &self.xn, row(b), ne, 1);
            }
        }
        rec.barrier();
        if let Some(moe) = &l.moe {
            self.record_moe_ffn(rec, li, moe, rows as u32)?;
            if let (Some(tr), 1) = (&self.expert_trace, rows) {
                let nb = (tr.n_used * 4) as u64;
                rec.copy_buf_region(&self.top_ids, 0, &tr.buf, li as u64 * nb, nb);
            }
        } else if l.cpu_ffn.is_some() && rows == 1 && !multi && rec.can_split() {
            self.cpu_dense_ffn(rec, li, l)?;
        } else {
            self.record_dense_ffn(rec, l, rows as u32, multi);
        }
        if let Some(pfn) = &l.post_ffw_norm {
            for b in 0..rows {
                rec.rms_norm(&self.o, row(b), pfn, 0, &self.o, row(b), ne, c.post_eps);
            }
            rec.barrier();
        }
        if let Some(off) = deepstack_off {
            // DeepStack: x += o + ds[li]; folding ds into o keeps the fused add + norm below exact.
            rec.add(&self.o, 0, &self.ds_buf, off, ne);
            rec.barrier();
        }
        if self.streams_end(li) {
            self.record_streams_end(rec, li, rows as u32);
            pre_norm(rec, c, &self.x, 0, &self.layers[li + 1].attn_norm, &self.xn, 0, ne, rows as u32);
        } else if c.loop_norm_after(li) {
            for b in 0..rows {
                rec.add(&self.x, row(b), &self.o, row(b), ne);
            }
            rec.barrier();
            for b in 0..rows {
                rec.rms_norm(&self.x, row(b), &self.out_norm, 0, &self.x, row(b), ne, c.eps);
            }
            rec.barrier();
            for b in 0..rows {
                pre_norm(rec, c, &self.x, row(b), &self.layers[li + 1].attn_norm, &self.xn, row(b), ne, 1);
            }
        } else if let Some(nli) = next_li {
            for b in 0..rows {
                add_pre_norm(
                    rec,
                    c,
                    &self.x,
                    row(b),
                    &self.o,
                    row(b),
                    &self.layers[nli].attn_norm,
                    &self.xn,
                    row(b),
                    ne,
                    1,
                );
            }
        } else {
            match last {
                LastLayer::Norm(dst) => {
                    for b in 0..rows {
                        rec.add_rms_norm(&self.x, row(b), &self.o, row(b), &self.out_norm, 0, dst, row(b), ne, c.eps);
                    }
                }
                LastLayer::Add => {
                    for b in 0..rows {
                        rec.add(&self.x, row(b), &self.o, row(b), ne);
                    }
                }
            }
        }
        rec.barrier();
        Ok(())
    }

    /// Records the output projection (`rows` hidden rows -> logits, `qmm` when `use_qmm` else the
    /// single-row `qmv`) and, for Gemma 2, the final logit soft-capping. One place for every decode,
    /// prefill and verify path so none of them can forget the softcap.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_lm_head(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        src: &Buffer,
        src_off: u64,
        out: &Buffer,
        rows: u32,
        use_qmm: bool,
    ) {
        let w = self.output.as_ref().unwrap_or(&self.embd);
        let (hin, hoff) = self.prepare_hadamard(rec, src, src_off, w.k, rows, w.hadamard, None);
        if use_qmm {
            rec.qmm(w.ty, &w.buf, 0, hin, hoff, out, 0, w.k, w.m, rows);
        } else {
            rec.qmv(w.ty, &w.buf, 0, hin, hoff, out, 0, w.k, w.m);
        }
        rec.barrier();
        if self.cfg.logit_softcap > 0.0 {
            rec.softcap(out, 0, rows * w.m, self.cfg.logit_softcap);
            rec.barrier();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_hadamard<'b>(
        &'b self,
        rec: &mut ocak_vk::Recorder<'_>,
        src: &'b Buffer,
        src_off: u64,
        k: u32,
        batch: u32,
        needed: bool,
        gdn_perm: Option<(u32, u32, u32)>,
    ) -> (&'b Buffer, u64) {
        if !needed {
            return (src, src_off);
        }
        let signs = self.hdmd_signs.get(&k).map(|b| b.as_ref());
        rec.hadamard(
            src,
            src_off,
            signs,
            &self.hdmd_buf,
            0,
            k,
            self.hdmd_block_size,
            batch,
            false,
            gdn_perm,
        );
        rec.barrier();
        (&self.hdmd_buf, 0)
    }

    pub(super) fn forward_inner(
        &mut self,
        token: Option<u32>,
        embd: Option<&[f32]>,
        pos: usize,
        page_table: &[u32],
        out: Out,
        gpu_argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        if page_table.len() > self.max_pages {
            return Err(EngineError::Context("page table exceeds GPU capacity".into()));
        }
        self.upload_pt(page_table)?;
        if self.cfg.spec().batched_decode {
            // Steps run through the batched layer loop (batch of one).
            let Some(tok) = token else {
                return Err(EngineError::Unsupported(format!("{}: embedding input", self.cfg.arch)));
            };
            self.forward_batch_chunk(&[tok], pos, out, None)?;
            if gpu_argmax {
                return Ok(self.logits_argmax());
            }
            return Ok(None);
        }
        // Rows from another card go into the step's own submission.
        let handed = embd.filter(|_| self.span.start > 0);
        if let Some(e) = embd.filter(|_| handed.is_none()) {
            self.ctx
                .upload(&self.x, 0, bytemuck::cast_slice(e))
                .map_err(|er| EngineError::Backend(er.to_string()))?;
        }
        let image = self.pending_image.take();
        if let Some((_, ds)) = &image {
            if !ds.is_empty() {
                self.ctx
                    .upload(&self.ds_buf, 0, bytemuck::cast_slice(ds))
                    .map_err(|er| EngineError::Backend(er.to_string()))?;
            }
        }
        let rope_pos = (pos as i64 + self.rope_delta) as u32;

        let t_rec = std::time::Instant::now();
        let key = AheadKey {
            pos,
            rope_pos,
            vis_end: self.image_vis_end,
            hidden: out.hidden,
            argmax: gpu_argmax,
        };
        let follows = self.step_last.replace(pos).is_some_and(|p| p + 1 == pos);
        let prepared = self.step_ahead.take();
        let ctx = Arc::clone(&self.ctx);
        let mut rec = ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        self.setup_step(&mut rec);
        if let Some(row) = handed {
            rec.update(&self.x, 0, bytemuck::cast_slice(row));
        }
        if let Some(tok) = token {
            rec.embed(self.embd.ty, &self.embd.buf, tok, &self.x, 0, self.cfg.n_embd as u32);
            rec.barrier();
            self.maybe_inv_hadamard_embd(&mut rec, 1);
        }
        let reads = self.step_reads(out, gpu_argmax);
        // Steps that follow one another: the GPU runs one while the next is recorded, all but the token's embedding.
        let ahead_ok = step_ahead_on()
            && !self.self_spec_active
            && token.is_some()
            && out.logits
            && image.is_none()
            && self.step_taps().is_none()
            && self.expert_trace.is_none()
            && self.o_host.is_none()
            && self.disk.lock().unwrap_or_else(|e| e.into_inner()).is_none()
            && self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner()).is_none()
            && rec.can_split()
            && rec.reads_fit(&reads);
        if ahead_ok && follows {
            let ready = prepared.filter(|(k, a)| *k == key && rec.ahead_valid(*a)).map(|(_, a)| a);
            if ready.is_none() {
                self.record_step(&mut rec, pos, rope_pos, out, gpu_argmax, None, true)?;
                rec.record_reads(&reads);
            }
            let vk = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
            rec.submit(ready).map_err(vk)?;
            let t_sub = std::time::Instant::now();
            let mut next = None;
            if pos + 1 < self.max_pages * crate::seq_store::PAGE_TOKENS {
                rec.begin_ahead().map_err(vk)?;
                self.record_step(&mut rec, pos + 1, rope_pos + 1, out, gpu_argmax, None, false)?;
                rec.record_reads(&reads);
                let a = rec.end_ahead().map_err(vk)?;
                let key = AheadKey {
                    pos: pos + 1,
                    rope_pos: rope_pos + 1,
                    ..key
                };
                next = Some((key, a));
            }
            drop(reads);
            let mut idx = [0u32; 1];
            let mut outs: Vec<&mut [u8]> = Vec::with_capacity(2);
            if out.hidden {
                outs.push(bytemuck::cast_slice_mut(&mut self.hidden));
            }
            if gpu_argmax {
                outs.push(bytemuck::cast_slice_mut(&mut idx));
            } else {
                outs.push(bytemuck::cast_slice_mut(&mut self.logits));
            }
            rec.wait_and_read(&mut outs).map_err(vk)?;
            self.step_ahead = next;
            if rec_prof_on() {
                rec_prof_report(t_sub.duration_since(t_rec), t_sub.elapsed());
            }
            self.count_step();
            return Ok(gpu_argmax.then_some(idx[0]));
        }
        drop(reads);
        self.record_step(&mut rec, pos, rope_pos, out, gpu_argmax, image.as_ref(), true)?;
        let c = &self.cfg;
        let taps = self.tap_buf.as_ref().filter(|_| self.tap_steps && !self.tap_layers.is_empty());
        self.cpu_ffn_finish(&rec);
        // Reads recorded into the same submit (no separate download round trips).
        let mut idx = [0u32; 1];
        {
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(2);
            if self.span.end < c.n_layer {
                self.hand_over.resize(c.n_embd, 0.0);
                reads.push((&self.x, 0, bytemuck::cast_slice_mut(&mut self.hand_over)));
            }
            if out.hidden {
                reads.push((&self.hidden_buf, 0, bytemuck::cast_slice_mut(&mut self.hidden)));
            }
            if out.logits {
                if gpu_argmax {
                    reads.push((&self.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx)));
                } else {
                    reads.push((&self.logits_buf, 0, bytemuck::cast_slice_mut(&mut self.logits)));
                }
            }
            let row = c.n_embd * 4;
            let first = self.tap_accum.len();
            if let Some(tbuf) = taps {
                self.tap_accum.resize(first + self.tap_layers.len() * c.n_embd, 0.0);
                let out: &mut [u8] = bytemuck::cast_slice_mut(&mut self.tap_accum[first..]);
                for (ti, r) in out.chunks_exact_mut(row).enumerate() {
                    reads.push((tbuf, (ti * self.prefill_max * row) as u64, r));
                }
            }
            let mut ids = vec![0u32; self.expert_trace.as_ref().map_or(0, |t| c.n_layer * t.n_used)];
            if let Some(tr) = &self.expert_trace {
                reads.push((&tr.buf, 0, bytemuck::cast_slice_mut(&mut ids)));
            }
            let t_sub = std::time::Instant::now();
            rec.finish_and_read(&mut reads).map_err(|e| EngineError::Backend(e.to_string()))?;
            if rec_prof_on() {
                rec_prof_report(t_sub.duration_since(t_rec), t_sub.elapsed());
            }
            if let Some(tr) = self.expert_trace.as_mut() {
                tr.write(&ids, c);
            }
            self.count_step();
        }
        if self.tap_steps {
            self.trim_taps();
        }
        if out.logits && gpu_argmax {
            return Ok(Some(idx[0]));
        }
        Ok(None)
    }

    fn count_step(&mut self) {
        if self.stats_every > 0 {
            self.stats_tokens += 1;
            if self.stats_tokens.is_multiple_of(self.stats_every) {
                self.print_expert_cache_stats();
            }
        }
    }

    fn setup_step(&self, rec: &mut Recorder<'_>) {
        rec.set_attn_softcap(self.cfg.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
    }

    fn step_taps(&self) -> Option<&Buffer> {
        self.tap_buf.as_ref().filter(|_| self.tap_steps && !self.tap_layers.is_empty())
    }

    /// What a one-token step hands back: `(buffer, offset, bytes)`.
    fn step_reads(&self, out: Out, gpu_argmax: bool) -> Vec<(&Buffer, u64, u64)> {
        let mut reads = Vec::with_capacity(2);
        if out.hidden {
            reads.push((&self.hidden_buf, 0, std::mem::size_of_val(&self.hidden[..]) as u64));
        }
        if out.logits {
            if gpu_argmax {
                reads.push((&self.argmax_buf, 0, 4));
            } else {
                reads.push((&self.logits_buf, 0, std::mem::size_of_val(&self.logits[..]) as u64));
            }
        }
        reads
    }

    /// Records a one-token step from the embedding in `self.x` to the logits.
    #[allow(clippy::too_many_arguments)]
    fn record_step(
        &self,
        rec: &mut Recorder<'_>,
        pos: usize,
        rope_pos: u32,
        out: Out,
        gpu_argmax: bool,
        image: Option<&([i32; 3], Vec<f32>)>,
        may_split: bool,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let ne = c.n_embd as u32;
        let n_ds = image.map_or(0, |(_, ds)| ds.len() / c.n_embd.max(1));
        let span = self.span.clone();
        let active_spec = self.self_spec_active.then(|| self.self_spec.as_ref()).flatten();
        if !span.is_empty() {
            let first_li = active_spec
                .and_then(|s| (span.start..span.end).find(|&j| !s.should_skip_layer(j)))
                .unwrap_or(span.start);
            pre_norm(rec, c, &self.x, 0, &self.layers[first_li].attn_norm, &self.xn, 0, ne, 1);
            rec.barrier();
        }

        // Submit the first layers while the CPU records the rest, so the GPU starts earlier: decode +5-9% on the 1.7B-4B
        // dense models (recording is 5-9% of a token, and the early submit also hides some submit latency). Layer 4 by
        // default, `OCAK_VK_SPLIT=<layer>` picks another, `OCAK_VK_SPLIT=0` switches it off.
        // The CPU's share of the FFNs (`cpu_dense_ffn`) cuts the recording at every layer already.
        let split_at = vk_split_layer(span.len())
            .map(|l| span.start + l)
            .filter(|_| may_split && self.o_host.is_none());
        if let Some(io) = self.cpu_ffn_io.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            io.due = None;
        }
        let mut last_split = None;
        let taps = self.step_taps();
        for (li, l) in self.layers.iter().enumerate().take(span.end).skip(span.start) {
            if active_spec.is_some_and(|s| s.should_skip_layer(li)) {
                continue;
            }
            // Later on, submit again whenever the GPU has run out of work before the recording is done: many small layers
            // (Bienenelfe's 50: 200 -> 230 tok/s). Where the GPU is still busy, another submit only costs time (about 1%).
            let dry = |rec: &Recorder<'_>, at: usize| li >= at + 4 && rec.can_split() && !rec.split_running().unwrap_or(true);
            if li > span.start && (split_at == Some(li) || last_split.is_some_and(|at| dry(rec, at))) {
                rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
                last_split = Some(li);
            }
            if let (Some(tbuf), Some(ti)) = (taps, self.tap_layers.iter().position(|&x| x == li)) {
                rec.copy(&self.x, 0, tbuf, (ti * self.prefill_max * c.n_embd) as u64, ne);
            }
            match &l.mixer {
                VkMixer::FullAttn {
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
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                    n_rot,
                    ..
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, 1, wq.hadamard || wk.hadamard || wv.hadamard, None);
                    if *gated_q {
                        rec.qmv(wq.ty, &wq.buf, 0, xin, xoff, &self.qg, 0, wq.k, wq.m);
                    } else {
                        rec.qmv(wq.ty, &wq.buf, 0, xin, xoff, &self.q, 0, wq.k, wq.m);
                    }
                    rec.qmv(wk.ty, &wk.buf, 0, xin, xoff, &self.k, 0, wk.k, wk.m);
                    rec.qmv(wv.ty, &wv.buf, 0, xin, xoff, &self.v, 0, wv.k, wv.m);
                    if let Some(hg) = head_gate_w {
                        let (hin, hoff) = if hg.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmv(hg.ty, &hg.buf, 0, hin, hoff, &self.head_gate_buf, 0, hg.k, hg.m);
                    }
                    if let Some(ag) = attn_gate_w {
                        let (ain, aoff) = if ag.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmv(ag.ty, &ag.buf, 0, ain, aoff, &self.q_gate, 0, ag.k, ag.m);
                    }
                    rec.barrier();
                    if *gated_q {
                        rec.split_qg(&self.qg, &self.q, &self.q_gate, c.n_head as u32, c.head_dim as u32);
                        rec.barrier();
                    }
                    if bq.is_some() || bk.is_some() || bv.is_some() {
                        if let Some(b) = bq {
                            rec.add(&self.q, 0, b, 0, (c.n_head * c.head_dim) as u32);
                        }
                        if let Some(b) = bk {
                            rec.add(&self.k, 0, b, 0, wk.m);
                        }
                        if let Some(b) = bv {
                            rec.add(&self.v, 0, b, 0, wv.m);
                        }
                        rec.barrier();
                    }
                    let norm_qk = |rec: &mut Recorder<'_>, after_rope: bool| {
                        if after_rope != c.spec().qk_norm_after_rope || (q_norm.is_none() && k_norm.is_none()) {
                            return;
                        }
                        if let Some(qn) = q_norm {
                            let (nh, hd) = qk_norm_dims(c, c.n_head as u32, c.head_dim as u32);
                            rec.rms_norm_heads(&self.q, 0, qn, nh, hd, c.eps);
                        }
                        if let Some(kn) = k_norm {
                            let (nh, hd) = qk_norm_dims(c, *n_head_kv, c.head_dim as u32);
                            rec.rms_norm_heads(&self.k, 0, kn, nh, hd, c.eps);
                        }
                        rec.barrier();
                    };
                    norm_qk(rec, false);
                    if let (Some((rp, _)), Some(sec)) = (image, c.rope_sections) {
                        rec.rope_imrope(
                            &self.q,
                            0,
                            &self.k,
                            0,
                            c.n_head as u32,
                            *n_head_kv,
                            c.head_dim as u32,
                            c.n_rot as u32,
                            [rp[0], rp[1], rp[2], 0],
                            [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
                            c.spec().rope_sections_in_order,
                            *rope_base,
                        );
                    } else {
                        rec.rope_ext(
                            &self.q,
                            0,
                            &self.k,
                            0,
                            &self.rope_factors,
                            *use_rope_factors,
                            c.n_head as u32,
                            *n_head_kv,
                            c.head_dim as u32,
                            *n_rot,
                            rope_pos,
                            *rope_base,
                            c.rope_mode,
                        );
                    }
                    rec.barrier();
                    norm_qk(rec, true);
                    self.grow_queries(rec, wq.m, [rope_pos as usize].into_iter());
                    let kv_buf = &self.kv[*kv_layer_idx];
                    rec.kv_write(
                        &self.k,
                        0,
                        &self.v,
                        0,
                        kv_buf,
                        0,
                        self.pt_for(*sliding_window),
                        0,
                        pos as u32,
                        *n_head_kv * c.head_dim as u32,
                        c.head_dim as u32,
                    );
                    rec.barrier();
                    let eff_sw = active_spec.map_or(*sliding_window, |s| s.draft_sliding_window(*sliding_window as usize, pos) as u32);
                    rec.set_attn_sinks(attn_sinks.as_ref());
                    rec.attention_swa(
                        &self.q,
                        0,
                        kv_buf,
                        0,
                        self.pt_for(*sliding_window),
                        0,
                        &self.attn,
                        0,
                        c.n_head as u32,
                        *n_head_kv,
                        c.head_dim as u32,
                        pos as u32,
                        eff_sw,
                    );
                    rec.set_attn_sinks(None);
                    rec.barrier();
                    self.record_attn_out(
                        rec,
                        wo,
                        bo.as_ref(),
                        *gated_q || attn_gate_w.is_some(),
                        head_gate_w.is_some(),
                        1,
                        false,
                    );
                }
                VkMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, 1, in_proj.hadamard, None);
                    rec.qmv(in_proj.ty, &in_proj.buf, 0, xin, xoff, &self.bcx, 0, in_proj.k, in_proj.m);
                    rec.barrier();
                    rec.shortconv_step(&self.bcx, conv_w, state, &self.xn, ne, *l_cache);
                    rec.barrier();
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.xn, 0, out_proj.k, 1, out_proj.hadamard, None);
                    rec.qmv(out_proj.ty, &out_proj.buf, 0, oin, ooff, &self.o, 0, out_proj.k, out_proj.m);
                    rec.barrier();
                }
                VkMixer::DeltaNet {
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
                    conv_ch,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, 1, wqkv.hadamard || wgate.hadamard, None);
                    let (ain, aoff) = if walpha.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    let (bin, boff) = if wbeta.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    rec.qmv(wqkv.ty, &wqkv.buf, 0, xin, xoff, &self.qkv_raw, 0, wqkv.k, wqkv.m);
                    rec.qmv(wgate.ty, &wgate.buf, 0, xin, xoff, &self.z_buf, 0, wgate.k, wgate.m);
                    rec.qmv(walpha.ty, &walpha.buf, 0, ain, aoff, &self.alpha_buf, 0, walpha.k, walpha.m);
                    rec.qmv(wbeta.ty, &wbeta.buf, 0, bin, boff, &self.beta_buf, 0, wbeta.k, wbeta.m);
                    rec.barrier();
                    rec.ssm_conv_silu(&self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv);
                    rec.barrier();
                    rec.deltanet_step(
                        &self.qkv_conv,
                        &self.alpha_buf,
                        &self.beta_buf,
                        dt_bias,
                        ssm_a,
                        ssm_state,
                        &self.dn_out,
                        *n_k_heads,
                        *n_v_heads,
                        *state_dim,
                        c.eps,
                    );
                    rec.barrier();
                    rec.gated_rms_norm(&self.dn_out, ssm_norm, &self.z_buf, &self.dn_norm, *n_v_heads, *state_dim, c.eps);
                    rec.barrier();
                    let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.dn_norm, 0, wout.k, 1, wout.hadamard, perm);
                    rec.qmv(wout.ty, &wout.buf, 0, oin, ooff, &self.o, 0, wout.k, wout.m);
                    rec.barrier();
                }
            }
            let last = if out.logits || out.hidden {
                LastLayer::Norm(&self.hidden_buf)
            } else {
                LastLayer::Add
            };
            let ds = (li < n_ds).then(|| (li * c.n_embd) as u64);
            self.record_layer_tail(rec, li, 1, false, ds, last)?;
        }

        if out.logits {
            self.record_lm_head(rec, &self.hidden_buf, 0, &self.logits_buf, 1, false);
            if gpu_argmax {
                rec.argmax(&self.logits_buf, 0, &self.argmax_buf, c.n_vocab as u32);
                rec.barrier();
            }
        }
        Ok(())
    }

    /// Record layers `layers` of a batched forward pass (token embedding included when the
    /// range starts at layer 0). Activations live in GPU buffers, so consecutive ranges may be
    /// recorded into separate submits.
    pub(super) fn record_batch_layers(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        chunk: &[u32],
        pos0: usize,
        snap_after_t0: bool,
        layers: std::ops::Range<usize>,
        last_ffn: LastFfn,
    ) -> Result<(), EngineError> {
        let c = &self.cfg;
        let batch = chunk.len() as u32;
        let ne = c.n_embd as u32;
        let l_start = layers.start;
        let image_n_ds = self.image_batch;
        let slot_rows = &self.slot_rows;
        debug_assert!(slot_rows.is_empty() || (slot_rows.len() == chunk.len() && image_n_ds.is_none()));
        // Recurrent-state snapshot slots are numbered over the non-attention layers.
        let mut rec_snap_idx = self.layers[..layers.start]
            .iter()
            .filter(|l| !matches!(l.mixer, VkMixer::FullAttn { .. }))
            .count();

        if layers.start == 0 && image_n_ds.is_none() && !self.denoising {
            rec.embed_batch(self.embd.ty, &self.embd.buf, chunk, &self.x, 0, ne);
            rec.barrier();
            self.maybe_inv_hadamard_embd(rec, batch);
        }
        if layers.start == 0 {
            // Image rows (`x` uploaded, unscaled) take the per-layer token row of token 0, as llama.cpp does:
            // `forward_image_batch` passes zeros as the chunk.
            if let Some(ple_tok) = &self.ple_tok {
                // Gemma 4 per-layer inputs for every layer at once (see `ple_combine.comp`).
                let d = c.per_layer_dim as u32;
                let total = (c.per_layer_dim * c.n_layer) as u32;
                rec.embed_batch(ple_tok.ty, &ple_tok.buf, chunk, &self.ple_raw, 0, total);
                for (l, w) in self.ple_proj.iter().enumerate() {
                    let off = (l * self.prefill_max * c.per_layer_dim) as u64;
                    rec.qmm(w.ty, &w.buf, 0, &self.x, 0, &self.ple_tmp, off, w.k, w.m, batch);
                }
                rec.barrier();
                rec.ple_combine(
                    &self.ple_tmp,
                    &self.ple_raw,
                    self.ple_proj_norm.as_ref().expect("ple norm"),
                    &self.ple_buf,
                    d,
                    c.n_layer as u32,
                    self.prefill_max as u32,
                    batch,
                    c.eps,
                    1.0 / (c.n_embd as f32).sqrt(),
                );
                rec.barrier();
            }
        }

        // The residual add closing each layer is fused with the next layer's attn norm
        // (add_rms_norm_batch: bit-identical to the decode path's add_rms_norm).
        let ends_model = layers.end == self.layers.len();
        let layer_list = &self.layers[layers];
        for (li, l) in layer_list.iter().enumerate() {
            if let (Some(tbuf), Some(ti)) = (&self.tap_buf, self.tap_layers.iter().position(|&x| x == l_start + li)) {
                let dst_off = (ti * self.prefill_max * c.n_embd) as u64;
                rec.copy(&self.x, 0, tbuf, dst_off, batch * ne);
            }
            if li == 0 {
                pre_norm(rec, c, &self.x, 0, &l.attn_norm, &self.xn, 0, ne, batch);
                rec.barrier();
            }
            match &l.mixer {
                VkMixer::FullAttn {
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
                    head_dim: layer_hd,
                    n_head: layer_nh,
                    n_rot: layer_nr,
                    writes_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                } => {
                    // Per-layer geometry (equals the model-wide values except for Gemma 4).
                    let (hd, nh, nr) = (*layer_hd, *layer_nh, *layer_nr);
                    let qd = nh * hd;
                    let kv_dim = (*n_head_kv as usize) * hd as usize;
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, wq.hadamard || wk.hadamard || wv.hadamard, None);
                    if *gated_q {
                        rec.qmm(wq.ty, &wq.buf, 0, xin, xoff, &self.qg, 0, wq.k, wq.m, batch);
                    } else {
                        rec.qmm(wq.ty, &wq.buf, 0, xin, xoff, &self.q, 0, wq.k, wq.m, batch);
                    }
                    if *writes_kv {
                        rec.qmm(wk.ty, &wk.buf, 0, xin, xoff, &self.k, 0, wk.k, wk.m, batch);
                        rec.qmm(wv.ty, &wv.buf, 0, xin, xoff, &self.v, 0, wv.k, wv.m, batch);
                    }
                    if let Some(hg) = head_gate_w {
                        let (hin, hoff) = if hg.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmm(hg.ty, &hg.buf, 0, hin, hoff, &self.head_gate_buf, 0, hg.k, hg.m, batch);
                    }
                    if let Some(ag) = attn_gate_w {
                        let (ain, aoff) = if ag.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                        rec.qmm(ag.ty, &ag.buf, 0, ain, aoff, &self.q_gate, 0, ag.k, ag.m, batch);
                    }
                    rec.barrier();
                    if *gated_q {
                        rec.split_qg_batch(&self.qg, &self.q, &self.q_gate, nh, hd, batch);
                        rec.barrier();
                    }
                    if bq.is_some() || bk.is_some() || bv.is_some() {
                        if let Some(bias) = bq {
                            rec.add_bias_batch(&self.q, 0, bias, 0, qd, batch);
                        }
                        if let Some(bias) = bk {
                            rec.add_bias_batch(&self.k, 0, bias, 0, wk.m, batch);
                        }
                        if let Some(bias) = bv {
                            rec.add_bias_batch(&self.v, 0, bias, 0, wv.m, batch);
                        }
                        rec.barrier();
                    }
                    let norm_qk = |rec: &mut Recorder<'_>, after_rope: bool| {
                        if after_rope != c.spec().qk_norm_after_rope || (q_norm.is_none() && k_norm.is_none()) {
                            return;
                        }
                        if let Some(qn) = q_norm {
                            let (qh, qd) = qk_norm_dims(c, nh, hd);
                            rec.rms_norm_heads_batch(&self.q, 0, qn, qh, qd, c.eps, batch);
                        }
                        if *writes_kv {
                            if let Some(kn) = k_norm {
                                let (kh, kd) = qk_norm_dims(c, *n_head_kv, hd);
                                rec.rms_norm_heads_batch(&self.k, 0, kn, kh, kd, c.eps, batch);
                            }
                            if c.spec().v_norm_unweighted {
                                // Unweighted per-head V normalization (e.g. Gemma 4).
                                rec.rms_norm_heads_batch(&self.v, 0, &self.ones, *n_head_kv, hd, c.eps, batch);
                            }
                        }
                        rec.barrier();
                    };
                    norm_qk(rec, false);
                    if !slot_rows.is_empty() {
                        // One decode step per sequence: each row has its own position and page table.
                        let nkv = if *writes_kv { *n_head_kv } else { 0 };
                        rec.set_attn_sinks(attn_sinks.as_ref());
                        for (b, r) in slot_rows.iter().enumerate() {
                            rec.rope_ext(
                                &self.q,
                                (b * qd as usize) as u64,
                                &self.k,
                                (b * kv_dim) as u64,
                                &self.rope_factors,
                                *use_rope_factors,
                                nh,
                                nkv,
                                hd,
                                nr,
                                r.rope_pos,
                                *rope_base,
                                c.rope_mode,
                            );
                        }
                        rec.barrier();
                        norm_qk(rec, true);
                        self.grow_queries(rec, qd, slot_rows.iter().map(|r| r.rope_pos as usize));
                        let kv_buf = &self.kv[*kv_layer_idx];
                        let pt = self.pt_for(*sliding_window);
                        if *writes_kv {
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            for (b, r) in slot_rows.iter().enumerate() {
                                rec.kv_write(
                                    &self.k,
                                    (b * kv_dim) as u64,
                                    &self.v,
                                    (b * kv_dim) as u64,
                                    kv_buf,
                                    0,
                                    pt,
                                    r.pt_off,
                                    r.pos,
                                    kv_dim as u32,
                                    hd,
                                );
                            }
                            rec.barrier();
                        }
                        rec.set_attn_sinks(attn_sinks.as_ref());
                        rec.hold_attn_merges();
                        for (b, r) in slot_rows.iter().enumerate() {
                            rec.attention_swa(
                                &self.q,
                                (b * qd as usize) as u64,
                                kv_buf,
                                0,
                                pt,
                                r.pt_off,
                                &self.attn,
                                (b * qd as usize) as u64,
                                nh,
                                *n_head_kv,
                                hd,
                                r.pos,
                                *sliding_window,
                            );
                        }
                        rec.finish_attn_merges();
                    } else {
                        if let (Some(_), Some(sec)) = (image_n_ds, c.rope_sections) {
                            rec.rope_imrope_batch(
                                &self.q,
                                0,
                                &self.k,
                                0,
                                &self.img_pos_buf,
                                c.n_head as u32,
                                *n_head_kv,
                                c.head_dim as u32,
                                c.n_rot as u32,
                                [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
                                c.spec().rope_sections_in_order,
                                *rope_base,
                                batch,
                            );
                        } else {
                            rec.rope_ext_batch(
                                &self.q,
                                0,
                                &self.k,
                                0,
                                &self.rope_factors,
                                *use_rope_factors,
                                nh,
                                if *writes_kv { *n_head_kv } else { 0 },
                                hd,
                                nr,
                                (pos0 as i64 + self.rope_delta) as u32,
                                *rope_base,
                                c.rope_mode,
                                batch,
                            );
                        }
                        rec.barrier();
                        norm_qk(rec, true);
                        let first = (pos0 as i64 + self.rope_delta) as usize;
                        self.grow_queries(rec, qd, first..first + chunk.len());
                        let kv_buf = &self.kv[*kv_layer_idx];
                        if *writes_kv {
                            rec.kv_write_batch(
                                &self.k,
                                0,
                                &self.v,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                pos0 as u32,
                                kv_dim as u32,
                                hd,
                                batch,
                            );
                            rec.barrier();
                        }
                        let causal_layer = self.cfg.both_ways == BothWays::FullLayers && *sliding_window > 0;
                        if causal_layer {
                            rec.set_attn_vis_end(0);
                        }
                        if self.denoising && *sliding_window > 0 {
                            // Every row of a canvas has the window of the first (rounded to whole pages), so the keys
                            // before it are cut off by starting there.
                            let page = (pos0 + 1).saturating_sub(*sliding_window as usize) / ocak_kv::PAGE_TOKENS;
                            rec.set_attn_vis_end(self.image_vis_end - (page * ocak_kv::PAGE_TOKENS) as u32);
                            rec.attention_prefill(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                page as u64,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                0,
                                0,
                                batch,
                            );
                            rec.set_attn_vis_end(self.image_vis_end);
                        } else if hd > 256 && batch >= 16 && !rec.prefill_flash_wide(nh, *n_head_kv, hd) {
                            rec.attention_wide(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else if batch >= 16 {
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            rec.attention_prefill(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else if pos0 >= self.image_vis_end as usize {
                            // Small batches (speculative verify).
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            rec.attention_tokens(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else if !self.drafting {
                            // A small bidirectional image block: the split-K decode kernels are causal only.
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            rec.attention_batch(
                                &self.q,
                                0,
                                kv_buf,
                                0,
                                self.pt_for(*sliding_window),
                                0,
                                &self.attn,
                                0,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                *sliding_window,
                                batch,
                            );
                        } else {
                            // Each token of a drafting block sees the whole block.
                            rec.set_attn_sinks(attn_sinks.as_ref());
                            rec.hold_attn_merges();
                            for b in 0..chunk.len() {
                                rec.attention_swa(
                                    &self.q,
                                    (b * qd as usize) as u64,
                                    kv_buf,
                                    0,
                                    self.pt_for(*sliding_window),
                                    0,
                                    &self.attn,
                                    (b * qd as usize) as u64,
                                    nh,
                                    *n_head_kv,
                                    hd,
                                    self.image_vis_end - 1,
                                    *sliding_window,
                                );
                            }
                            rec.finish_attn_merges();
                        }
                    }
                    rec.set_attn_vis_end(self.image_vis_end);
                    rec.set_attn_sinks(None);
                    rec.barrier();
                    if *gated_q || attn_gate_w.is_some() {
                        rec.mul_sigmoid(&self.attn, &self.q_gate, batch * qd);
                        rec.barrier();
                    }
                    if head_gate_w.is_some() {
                        rec.mul_head_sigmoid_batch(&self.attn, &self.head_gate_buf, nh, hd, batch);
                        rec.barrier();
                    }
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.attn, 0, wo.k, batch, wo.hadamard, None);
                    rec.qmm(wo.ty, &wo.buf, 0, oin, ooff, &self.o, 0, wo.k, wo.m, batch);
                    let lora = self.mask_lora.as_ref().filter(|_| self.drafting);
                    if let Some(lo) = lora {
                        let (down, _) = &lo.layers[l_start + li];
                        by_eight(rec, down, &self.attn, &lo.mid, batch);
                    }
                    rec.barrier();
                    if let Some(lo) = lora {
                        let (_, up) = &lo.layers[l_start + li];
                        by_eight(rec, up, &lo.mid, &lo.out, batch);
                        rec.barrier();
                        rec.add(&self.o, 0, &lo.out, 0, up.m * batch);
                        rec.barrier();
                    }
                    if let Some(b) = bo {
                        for t in 0..batch {
                            rec.add(&self.o, (t * wo.m) as u64, b, 0, wo.m);
                        }
                        rec.barrier();
                    }
                }
                VkMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, in_proj.hadamard, None);
                    rec.qmm(in_proj.ty, &in_proj.buf, 0, xin, xoff, &self.bcx, 0, in_proj.k, in_proj.m, batch);
                    rec.barrier();
                    if snap_after_t0 && (2..=max_verify() as u32).contains(&batch) {
                        let snap = &self.rec_snaps.as_ref().unwrap()[rec_snap_idx].0;
                        rec.shortconv_step_batch_snap(&self.bcx, conv_w, state, &self.xn, ne, *l_cache, batch, snap);
                        rec.barrier();
                    } else {
                        rec.shortconv_step_batch(&self.bcx, conv_w, state, &self.xn, ne, *l_cache, batch);
                        rec.barrier();
                    }
                    rec_snap_idx += 1;
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.xn, 0, out_proj.k, batch, out_proj.hadamard, None);
                    rec.qmm(out_proj.ty, &out_proj.buf, 0, oin, ooff, &self.o, 0, out_proj.k, out_proj.m, batch);
                    rec.barrier();
                }
                VkMixer::DeltaNet {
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
                    conv_ch,
                } => {
                    let (xin, xoff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, wqkv.hadamard || wgate.hadamard, None);
                    let (ain, aoff) = if walpha.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    let (bin, boff) = if wbeta.hadamard { (xin, xoff) } else { (&self.xn, 0) };
                    rec.qmm(wqkv.ty, &wqkv.buf, 0, xin, xoff, &self.qkv_raw, 0, wqkv.k, wqkv.m, batch);
                    rec.qmm(wgate.ty, &wgate.buf, 0, xin, xoff, &self.z_buf, 0, wgate.k, wgate.m, batch);
                    rec.qmm(walpha.ty, &walpha.buf, 0, ain, aoff, &self.alpha_buf, 0, walpha.k, walpha.m, batch);
                    rec.qmm(wbeta.ty, &wbeta.buf, 0, bin, boff, &self.beta_buf, 0, wbeta.k, wbeta.m, batch);
                    rec.barrier();
                    if snap_after_t0 && (2..=max_verify() as u32).contains(&batch) {
                        // All verified tokens in one dispatch per kernel; the kernels also write
                        // the exact state after each token but the last (rollback points for
                        // rejected drafts) to the snapshot slots from registers.
                        let snaps = self.rec_snaps.as_ref().unwrap();
                        let n = batch - 1;
                        rec.ssm_conv_silu_batch_snap(
                            &self.qkv_raw,
                            conv_w,
                            conv_state,
                            &self.qkv_conv,
                            *conv_ch,
                            *k_conv,
                            batch,
                            Some((&snaps[rec_snap_idx].0, n)),
                        );
                        rec.barrier();
                        rec.deltanet_step_batch_snap(
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                            Some((snaps[rec_snap_idx].1.as_ref().unwrap(), n)),
                        );
                        rec.barrier();
                        rec.gated_rms_norm_batch(
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                        );
                        rec.barrier();
                    } else {
                        rec.ssm_conv_silu_batch(&self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv, batch);
                        rec.barrier();
                        rec.deltanet_step_batch(
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                        );
                        rec.barrier();
                        rec.gated_rms_norm_batch(
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            c.eps,
                            batch,
                        );
                        rec.barrier();
                    }
                    rec_snap_idx += 1;
                    let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                    let (oin, ooff) = self.prepare_hadamard(rec, &self.dn_norm, 0, wout.k, batch, wout.hadamard, perm);
                    rec.qmm(wout.ty, &wout.buf, 0, oin, ooff, &self.o, 0, wout.k, wout.m, batch);
                    rec.barrier();
                }
            }
            let model_last = ends_model && li + 1 == layer_list.len();
            // The per-layer embedding branch needs the full residual stream of every row.
            let last_ffn = if model_last && !c.spec().batched_decode {
                last_ffn
            } else {
                LastFfn::All
            };
            if last_ffn == LastFfn::Skip {
                // Nothing reads this chunk's output past the last layer's attention block.
                continue;
            }
            // LastRow: only the final row goes through the FFN (written to row 0 of xn / o).
            let (rows, x_last) = if last_ffn == LastFfn::LastRow {
                (1u32, ((batch - 1) * ne) as u64)
            } else {
                (batch, 0)
            };
            if let Some(pan) = &l.post_attn_norm {
                rec.rms_norm_batch(&self.o, x_last, pan, 0, &self.o, x_last, ne, c.post_eps, rows);
                rec.barrier();
            }
            if l.routers.is_some() {
                self.record_streams_mid(rec, l, rows);
                pre_norm(rec, c, &self.x, 0, &l.ffn_norm, &self.xn, 0, ne, rows);
            } else {
                add_pre_norm(rec, c, &self.x, x_last, &self.o, x_last, &l.ffn_norm, &self.xn, 0, ne, rows);
            }
            rec.barrier();
            let batch = rows;
            if let Some(moe) = &l.moe {
                self.record_moe_ffn(rec, l_start + li, moe, batch)?;
            } else if l.cpu_ffn.is_some() && chunk.len() == 1 && rec.can_split() {
                self.cpu_dense_ffn(rec, l_start + li, l)?;
            } else {
                let (fin, foff) = self.prepare_hadamard(rec, &self.xn, 0, ne, batch, l.gate.hadamard || l.up.hadamard, None);
                rec.qmm(l.gate.ty, &l.gate.buf, 0, fin, foff, &self.gate, 0, l.gate.k, l.gate.m, batch);
                rec.qmm(l.up.ty, &l.up.buf, 0, fin, foff, &self.up, 0, l.up.k, l.up.m, batch);
                rec.barrier();
                if c.act_gelu {
                    rec.geglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * l.gate.m, c.gelu_erf);
                    rec.barrier();
                    let (din, doff) = self.prepare_hadamard(rec, &self.act, 0, l.down.k, batch, l.down.hadamard, None);
                    rec.qmm(l.down.ty, &l.down.buf, 0, din, doff, &self.o, 0, l.down.k, l.down.m, batch);
                } else if !l.down.hadamard
                    && rec
                        .quantize_swiglu_q8(&self.gate, 0, &self.up, 0, &self.act, 0, l.gate.m, batch, l.down.ty, true)
                        .is_some()
                {
                    rec.qmm(l.down.ty, &l.down.buf, 0, &self.act, 0, &self.o, 0, l.down.k, l.down.m, batch);
                } else {
                    rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * l.gate.m);
                    rec.barrier();
                    let (din, doff) = self.prepare_hadamard(rec, &self.act, 0, l.down.k, batch, l.down.hadamard, None);
                    rec.qmm(l.down.ty, &l.down.buf, 0, din, doff, &self.o, 0, l.down.k, l.down.m, batch);
                }
                rec.barrier();
                self.record_host_neurons(rec, l, batch, true);
            }
            if let Some(pfn) = &l.post_ffw_norm {
                rec.rms_norm_batch(&self.o, 0, pfn, 0, &self.o, 0, ne, c.post_eps, batch);
                rec.barrier();
            }
            if let Some(n_ds) = image_n_ds {
                let abs_li = l_start + li;
                if abs_li < n_ds {
                    // DeepStack: x += o + ds[layer] (folded into o so the fused add + norm stays exact).
                    let off = (abs_li * self.prefill_max * c.n_embd) as u64;
                    rec.add(&self.o, 0, &self.ds_batch_buf, off, batch * ne);
                    rec.barrier();
                }
            }
            let out_scale = match &c.canvas {
                Some(cv) if self.denoising => cv.out_scale[l_start + li],
                _ => l.out_scale,
            };
            if l.ple.is_some() || out_scale != 1.0 {
                // Per-layer embedding branch / layer output scale epilogue.
                rec.add(&self.x, 0, &self.o, 0, batch * ne);
                rec.barrier();
                if let Some(ple) = &l.ple {
                    let d = c.per_layer_dim as u32;
                    rec.qmm(
                        ple.inp_gate.ty,
                        &ple.inp_gate.buf,
                        0,
                        &self.x,
                        0,
                        &self.gate,
                        0,
                        ple.inp_gate.k,
                        ple.inp_gate.m,
                        batch,
                    );
                    rec.barrier();
                    let ple_off = ((l_start + li) * self.prefill_max * c.per_layer_dim) as u64;
                    rec.geglu(&self.gate, 0, &self.ple_buf, ple_off, &self.act, 0, batch * d, false);
                    rec.barrier();
                    rec.qmm(
                        ple.proj.ty,
                        &ple.proj.buf,
                        0,
                        &self.act,
                        0,
                        &self.o,
                        0,
                        ple.proj.k,
                        ple.proj.m,
                        batch,
                    );
                    rec.barrier();
                    rec.rms_norm_batch(&self.o, 0, &ple.post_norm, 0, &self.o, 0, ne, c.eps, batch);
                    rec.barrier();
                    rec.add(&self.x, 0, &self.o, 0, batch * ne);
                    rec.barrier();
                }
                if out_scale != 1.0 {
                    rec.scale(&self.x, 0, batch * ne, out_scale);
                    rec.barrier();
                }
                if c.loop_norm_after(l_start + li) {
                    rec.add(&self.x, x_last, &self.o, 0, batch * ne);
                    rec.barrier();
                    rec.rms_norm_batch(&self.x, x_last, &self.out_norm, 0, &self.x, x_last, ne, c.eps, batch);
                    rec.barrier();
                    if let Some(next) = layer_list.get(li + 1) {
                        pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                        rec.barrier();
                    }
                    continue;
                }
                if let Some(next) = layer_list.get(li + 1) {
                    pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                    rec.barrier();
                }
                continue;
            }
            if c.loop_norm_after(l_start + li) {
                rec.add(&self.x, x_last, &self.o, 0, batch * ne);
                rec.barrier();
                rec.rms_norm_batch(&self.x, x_last, &self.out_norm, 0, &self.x, x_last, ne, c.eps, batch);
                rec.barrier();
                if let Some(next) = layer_list.get(li + 1) {
                    pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                    rec.barrier();
                }
                continue;
            }
            if self.streams_end(l_start + li) {
                self.record_streams_end(rec, l_start + li, batch);
                if let Some(next) = layer_list.get(li + 1) {
                    pre_norm(rec, c, &self.x, 0, &next.attn_norm, &self.xn, 0, ne, batch);
                    rec.barrier();
                }
                continue;
            }
            if let Some(next) = layer_list.get(li + 1) {
                add_pre_norm(rec, c, &self.x, 0, &self.o, 0, &next.attn_norm, &self.xn, 0, ne, batch);
            } else {
                rec.add(&self.x, x_last, &self.o, 0, batch * ne);
            }
            rec.barrier();
        }
        self.cpu_ffn_finish(rec);
        Ok(())
    }
}
