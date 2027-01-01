//! Recording of mixture-of-experts layers.

use super::*;

/// Prompt batches below this read host-resident experts in place (`copy_experts_first`): break-even at about 190 tokens
/// for Qwen3-30B-A3B Q4_K_M, 220 for gpt-oss-20b, 270 for Gemma 4 26B.
const STAGE_MIN_ROWS: u32 = 160;
/// The same with 256 experts, of which a prompt uses fewer: about 500 tokens for Ornith 35B Q4_K_M.
const STAGE_MIN_ROWS_256: u32 = 400;

impl VkExec {
    pub(super) fn print_expert_cache_stats(&self) {
        let Some(m) = self.cfg.moe.as_ref() else { return };
        let (mut hits, mut misses, mut layers) = (0u64, 0u64, 0usize);
        let mut per_layer = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(cache) = l.moe.as_ref().and_then(|mo| mo.cache.as_ref()) {
                let (h, ms) = cache.stats(&self.ctx, m.n_expert);
                hits += h;
                misses += ms;
                layers += 1;
                per_layer.push(format!("{i}:{:.0}", 100.0 * ms as f64 / (h + ms).max(1) as f64));
            }
        }
        eprintln!(
            "ocak: expert cache stats: {layers} cached layers, {hits} hits, {misses} misses, miss rate {:.1}% (per-layer miss %: {})",
            100.0 * misses as f64 / (hits + misses).max(1) as f64,
            per_layer.join(" ")
        );
    }

    /// Smallest batch that runs a MoE layer's grouped kernels. With experts in host memory it is the same for the layers
    /// in VRAM: the grouped and the per-token kernels round differently, and how many layers fit VRAM depends on what else
    /// uses the card, so the same short prompt would get different greedy answers from one start to the next.
    fn moe_grouped_min(&self) -> u32 {
        if self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.in_gtt)) {
            32
        } else {
            // Not the 8 rows that check 7 drafts: they must give exactly what single steps give.
            9
        }
    }

    /// Routed-experts FFN of one layer: `o = sum_i w_i * down_i(swiglu(gate_i(xn), up_i(xn)))` for the `n_used`
    /// experts picked per token by the softmax router. Reads `self.xn`, writes `self.o` (`batch` rows).
    pub(super) fn record_moe_ffn(&self, rec: &mut ocak_vk::Recorder<'_>, li: usize, moe: &VkMoe, batch: u32) -> Result<(), EngineError> {
        if let Some(g4) = &moe.g4 {
            return self.record_gemma4_moe_ffn(rec, li, moe, g4, batch);
        }
        let l = &self.layers[li];
        let c = &self.cfg;
        let m = c.moe.as_ref().expect("moe layer without moe config");
        let (ne, n_used, n_exp, n_ffe) = (c.n_embd as u32, m.n_used as u32, m.n_expert as u32, m.n_ff_exp as u32);
        let (vg, vu, vd) = (&l.gate, &l.up, &l.down);
        // One token: the shared expert runs next to the routed ones, in the part of the buffers behind theirs.
        let (ff_off, tmp_off) = ((n_used * n_ffe).next_multiple_of(64) as u64, (n_used * ne) as u64);
        let side = moe.shexp.as_ref().filter(|[sg, _, sd]| {
            let fits = |b: &Buffer, end: u64| end * 4 <= b.size();
            batch < self.moe_grouped_min().min(2)
                && !moe.on_disk
                && moe.shexp_gate_inp.is_none()
                && !(sg.hadamard || sd.hadamard)
                && [&self.gate, &self.up, &self.act].iter().all(|b| fits(b, ff_off + sg.m as u64))
                && fits(&self.moe_tmp, tmp_off + ne as u64)
        });
        let mut xn_q8 = None;
        if batch == 1 {
            if let Some([sg, su, _]) = side {
                rec.qmv(sg.ty, &sg.buf, 0, &self.xn, 0, &self.gate, ff_off, sg.k, sg.m);
                rec.qmv(su.ty, &su.buf, 0, &self.xn, 0, &self.up, ff_off, su.k, su.m);
            }
            rec.prequantize_for_experts(&self.xn, 0, vg.k, vg.m, vg.ty, n_used, moe.g_slice);
            xn_q8 = rec.q8_keep(&self.xn, 0, ne, 1).filter(|_| !moe.on_disk);
            rec.qmv(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.xn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
            );
        } else {
            rec.qmm(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.xn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
                batch,
            );
        }
        rec.barrier();
        if let Some(b) = &moe.gate_inp_b {
            rec.add_bias_batch(&self.router_logits, 0, b, 0, n_exp, batch);
            rec.barrier();
        }
        if m.sigmoid {
            let (bias_buf, has_bias) = match &moe.exp_probs_b {
                Some(b) => (b, true),
                None => (&self.router_logits, false),
            };
            // Bias mode: 0 none, 1 added to the sigmoid probability, 2 added to the raw logit.
            let bias_mode = match (has_bias, m.bias_on_logit) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            };
            rec.moe_topk_batch_mode(
                &self.router_logits,
                bias_buf,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                bias_mode,
                m.norm_weights,
                m.scale,
                batch,
            );
        } else {
            rec.moe_topk_softmax_batch(&self.router_logits, &self.top_ids, &self.top_w, n_exp, n_used, m.scale, None, batch);
        }
        let mut act_q8 = None;
        if let Some([sg, _, sd]) = side {
            rec.swiglu_for_matvec(&self.gate, &self.up, &self.act, ff_off, 1, (sd.ty, sd.k, sd.m), None);
            act_q8 = rec.q8_keep(&self.act, ff_off, sg.m, 1);
        }
        rec.barrier();
        // Grouped (expert-sorted) matmuls pay off for prefill-sized batches; small batches (decode, speculative
        // verify, a few slots) read just the selected experts per token. Host-resident experts must first be copied
        // to VRAM wholesale, which only amortizes over a large batch.
        let grouped = batch >= self.moe_grouped_min()
            && ocak_vk::has_tiled_qmm(vg.ty)
            && ocak_vk::has_tiled_qmm(vu.ty)
            && ocak_vk::has_tiled_qmm(vd.ty)
            && vg.k.is_multiple_of(32)
            && vd.k.is_multiple_of(32);
        // Host-resident experts: one DMA copy per tensor into VRAM so the grouped matmuls read each expert once.
        let stage_min = if n_exp >= 256 { STAGE_MIN_ROWS_256 } else { STAGE_MIN_ROWS };
        if grouped {
            rec.moe_group(&self.top_ids, &self.moe_list, batch * n_used, n_exp, batch);
            rec.barrier();
        }
        let staged = match &self.moe_stage {
            Some(st) if grouped && moe.on_disk => {
                self.disk_stage(rec, li, batch, &[&st[0], &st[1], &st[2]], &[moe.g_slice, moe.u_slice, moe.d_slice])?;
                Some(st)
            }
            Some(st) if grouped && moe.in_gtt && copy_experts_first(&self.ctx, batch, stage_min, &[vg.ty, vu.ty, vd.ty]) => {
                rec.copy_buf_bytes(&vg.buf, &st[0], moe.g_slice * n_exp as u64);
                rec.copy_buf_bytes(&vu.buf, &st[1], moe.u_slice * n_exp as u64);
                rec.copy_buf_bytes(&vd.buf, &st[2], moe.d_slice * n_exp as u64);
                Some(st)
            }
            _ => None,
        };
        let (wg, wu, wd) = match staged {
            Some(st) => (&st[0], &st[1], &st[2]),
            None => (&*vg.buf, &*vu.buf, &*vd.buf),
        };
        // Host-resident experts decode through the VRAM cache (`cache_slot_ids` holds 32 tokens' ids).
        let cached = moe
            .cache
            .as_ref()
            .filter(|c| !grouped && batch <= 32 && (n_used as usize) <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
        if let Some(cache) = cached.filter(|c| batch > c.group_tokens(n_used)) {
            // More ids than one lookup maps (several slots decoding): run the expert FFN in token groups, each group's
            // experts read before the next lookup may evict them.
            let gt = cache.group_tokens(n_used);
            for t0 in (0..batch).step_by(gt as usize) {
                let t1 = (t0 + gt).min(batch);
                let slices = [moe.g_slice, moe.u_slice, moe.d_slice];
                self.record_cached(
                    rec,
                    li,
                    moe,
                    cache,
                    t0 * n_used,
                    (t1 - t0) * n_used,
                    &[&vg.buf, &vu.buf, &vd.buf],
                    &slices,
                )?;
                for t in t0..t1 {
                    let (x_off, y_off) = ((t * ne) as u64, (t * n_used * n_ffe) as u64);
                    rec.qmv_id_batch(
                        vg.ty,
                        &cache.bufs[0],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.xn,
                        x_off,
                        0,
                        &self.gate,
                        y_off,
                        vg.k,
                        vg.m,
                        moe.g_slice,
                    );
                    rec.qmv_id_batch(
                        vu.ty,
                        &cache.bufs[1],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.xn,
                        x_off,
                        0,
                        &self.up,
                        y_off,
                        vu.k,
                        vu.m,
                        moe.u_slice,
                    );
                }
                rec.barrier();
                let a_off = (t0 * n_used * n_ffe) as u64;
                let gcnt = (t1 - t0) * n_used;
                if moe.gate_exps_b.is_some() || moe.up_exps_b.is_some() {
                    if let Some(gb) = &moe.gate_exps_b {
                        rec.add_bias_id(&self.gate, a_off, gb, &self.top_ids, t0 * n_used, gcnt, n_ffe);
                    }
                    if let Some(ub) = &moe.up_exps_b {
                        rec.add_bias_id(&self.up, a_off, ub, &self.top_ids, t0 * n_used, gcnt, n_ffe);
                    }
                    rec.barrier();
                }
                if self.cfg.spec().swiglu_oai {
                    rec.swiglu_oai(&self.gate, a_off, &self.up, a_off, &self.act, a_off, gcnt * n_ffe, 1.702, 7.0);
                } else {
                    rec.swiglu(&self.gate, a_off, &self.up, a_off, &self.act, a_off, gcnt * n_ffe);
                }
                rec.barrier();
                for t in t0..t1 {
                    let (a_off, tmp_off) = ((t * n_used * n_ffe) as u64, (t * n_used * ne) as u64);
                    rec.qmv_id_batch(
                        vd.ty,
                        &cache.bufs[2],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.act,
                        a_off,
                        n_ffe,
                        &self.moe_tmp,
                        tmp_off,
                        vd.k,
                        vd.m,
                        moe.d_slice,
                    );
                }
                rec.barrier();
                if let Some(db) = &moe.down_exps_b {
                    rec.add_bias_id(&self.moe_tmp, (t0 * n_used * ne) as u64, db, &self.top_ids, t0 * n_used, gcnt, ne);
                    rec.barrier();
                }
            }
            rec.add_scaled_id_tokens(&self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, batch);
            rec.barrier();
            if let Some(shexp) = &moe.shexp {
                self.record_shexp_add(rec, shexp, moe.shexp_gate_inp.as_ref(), batch);
            }
            return Ok(());
        }
        if grouped {
            rec.qmm_grouped(
                vg.ty,
                wg,
                0,
                moe.g_slice,
                &self.xn,
                0,
                ne,
                n_used,
                batch,
                &self.gate,
                0,
                vg.k,
                vg.m,
                n_exp,
                Some(&self.moe_list),
                batch,
            );
            rec.qmm_grouped(
                vu.ty,
                wu,
                0,
                moe.u_slice,
                &self.xn,
                0,
                ne,
                n_used,
                batch,
                &self.up,
                0,
                vu.k,
                vu.m,
                n_exp,
                Some(&self.moe_list),
                batch,
            );
        } else {
            if let Some(cache) = cached {
                let slices = [moe.g_slice, moe.u_slice, moe.d_slice];
                self.record_cached(rec, li, moe, cache, 0, batch * n_used, &[&vg.buf, &vu.buf, &vd.buf], &slices)?;
            }
            let (ids, wg, wu) = match cached {
                Some(c) => (&self.cache_slot_ids, &c.bufs[0], &c.bufs[1]),
                None => (&self.top_ids, &*vg.buf, &*vu.buf),
            };
            if let Some([_, _, sd]) = side {
                rec.q8_restore(act_q8);
                rec.qmv(sd.ty, &sd.buf, 0, &self.act, ff_off, &self.moe_tmp, tmp_off, sd.k, sd.m);
            }
            rec.q8_restore(xn_q8);
            for t in 0..batch {
                let slot_base = t * n_used;
                let y_off = (t * n_used * n_ffe) as u64;
                rec.qmv_id_batch(
                    vg.ty,
                    wg,
                    ids,
                    slot_base,
                    n_used,
                    &self.xn,
                    (t * ne) as u64,
                    0,
                    &self.gate,
                    y_off,
                    vg.k,
                    vg.m,
                    moe.g_slice,
                );
                rec.qmv_id_batch(
                    vu.ty,
                    wu,
                    ids,
                    slot_base,
                    n_used,
                    &self.xn,
                    (t * ne) as u64,
                    0,
                    &self.up,
                    y_off,
                    vu.k,
                    vu.m,
                    moe.u_slice,
                );
            }
        }
        rec.barrier();
        if moe.gate_exps_b.is_some() || moe.up_exps_b.is_some() {
            if let Some(gb) = &moe.gate_exps_b {
                rec.add_bias_id(&self.gate, 0, gb, &self.top_ids, 0, batch * n_used, n_ffe);
            }
            if let Some(ub) = &moe.up_exps_b {
                rec.add_bias_id(&self.up, 0, ub, &self.top_ids, 0, batch * n_used, n_ffe);
            }
            rec.barrier();
        }
        if self.cfg.spec().swiglu_oai {
            rec.swiglu_oai(&self.gate, 0, &self.up, 0, &self.act, 0, batch * n_used * n_ffe, 1.702, 7.0);
        } else if batch == 1 && n_ffe == vd.k {
            rec.swiglu_for_matvec(&self.gate, &self.up, &self.act, 0, n_used, (vd.ty, vd.k, vd.m), Some(moe.d_slice));
        } else {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * n_used * n_ffe);
        }
        rec.barrier();
        if grouped {
            rec.qmm_grouped(
                vd.ty,
                wd,
                0,
                moe.d_slice,
                &self.act,
                0,
                n_ffe,
                1,
                batch * n_used,
                &self.moe_tmp,
                0,
                vd.k,
                vd.m,
                n_exp,
                Some(&self.moe_list),
                batch,
            );
        } else {
            let wd_ids: (&Buffer, &Buffer) = match cached {
                Some(c) => (&c.bufs[2], &self.cache_slot_ids),
                None => (&*vd.buf, &self.top_ids),
            };
            for t in 0..batch {
                let slot_base = t * n_used;
                let a_off = (t * n_used * n_ffe) as u64;
                let tmp_off = (t * n_used * ne) as u64;
                rec.qmv_id_batch(
                    vd.ty,
                    wd_ids.0,
                    wd_ids.1,
                    slot_base,
                    n_used,
                    &self.act,
                    a_off,
                    n_ffe,
                    &self.moe_tmp,
                    tmp_off,
                    vd.k,
                    vd.m,
                    moe.d_slice,
                );
            }
        }
        rec.barrier();
        if let Some(db) = &moe.down_exps_b {
            rec.add_bias_id(&self.moe_tmp, 0, db, &self.top_ids, 0, batch * n_used, ne);
            rec.barrier();
        }
        rec.add_scaled_id_tokens(&self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, batch);
        rec.barrier();
        if side.is_some() {
            rec.add(&self.o, 0, &self.moe_tmp, tmp_off, ne);
            rec.barrier();
        } else if let Some(shexp) = &moe.shexp {
            self.record_shexp_add(rec, shexp, moe.shexp_gate_inp.as_ref(), batch);
        }
        Ok(())
    }

    /// Puts the experts of disk layer `li` that the `batch` rows of `moe_list` use into the staging buffers `dst`.
    fn disk_stage(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        li: usize,
        batch: u32,
        dst: &[&Buffer],
        slices: &[u64],
    ) -> Result<(), EngineError> {
        let n_expert = self.cfg.moe.as_ref().map_or(0, |m| m.n_expert);
        let mut io = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        let io = io.as_mut().expect("disk layer without its store");
        // The model's last layer is mostly run for one row alone.
        let last = self.cfg.n_layer - 1;
        io.stage(
            &self.ctx,
            rec,
            li,
            &mut (li + 1..last),
            batch,
            (&self.moe_list, n_expert),
            dst,
            slices,
        )
    }

    /// The lookup of `count` routed ids from `id_off` on in a layer's cache, and the copies of the missing experts from host
    /// memory (`srcs`) or the model file.
    #[allow(clippy::too_many_arguments)]
    fn record_cached(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        li: usize,
        moe: &VkMoe,
        cache: &crate::expert_cache::ExpertCache,
        id_off: u32,
        count: u32,
        srcs: &[&Buffer],
        slices: &[u64],
    ) -> Result<(), EngineError> {
        let n_exp = self.cfg.moe.as_ref().map_or(0, |m| m.n_expert as u32);
        let (ids, slots, misses) = (&self.top_ids, &self.cache_slot_ids, &self.cache_misses);
        if moe.on_disk {
            let mut io = self.disk.lock().unwrap_or_else(|e| e.into_inner());
            let io = io.as_mut().expect("disk layer without its store");
            return io.lookup(rec, li, cache, (ids, id_off, count), slots, misses, n_exp, slices);
        }
        if id_off == 0 {
            cache.record(rec, ids, slots, misses, count, n_exp, srcs, slices);
        } else {
            cache.record_at(rec, ids, id_off, slots, misses, count, n_exp, srcs, slices);
        }
        Ok(())
    }

    /// Shared expert SwiGLU FFN (`o += [sigmoid(gate_inp . xn) *] down(swiglu(gate(xn), up(xn)))`).
    fn record_shexp_add(&self, rec: &mut ocak_vk::Recorder<'_>, shexp: &[WeightBuf; 3], shexp_gate_inp: Option<&WeightBuf>, batch: u32) {
        let [sg, su, sd] = shexp;
        let ne = self.cfg.n_embd as u32;
        if batch == 1 {
            rec.qmv(sg.ty, &sg.buf, 0, &self.xn, 0, &self.gate, 0, sg.k, sg.m);
            rec.qmv(su.ty, &su.buf, 0, &self.xn, 0, &self.up, 0, su.k, su.m);
            if let Some(gi) = shexp_gate_inp {
                rec.qmv(gi.ty, &gi.buf, 0, &self.xn, 0, &self.router_logits, 0, gi.k, gi.m);
            }
        } else {
            rec.qmm(sg.ty, &sg.buf, 0, &self.xn, 0, &self.gate, 0, sg.k, sg.m, batch);
            rec.qmm(su.ty, &su.buf, 0, &self.xn, 0, &self.up, 0, su.k, su.m, batch);
            if let Some(gi) = shexp_gate_inp {
                rec.qmm(gi.ty, &gi.buf, 0, &self.xn, 0, &self.router_logits, 0, gi.k, gi.m, batch);
            }
        }
        rec.barrier();
        if batch == 1 {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * sg.m);
            rec.barrier();
            rec.qmv(sd.ty, &sd.buf, 0, &self.act, 0, &self.moe_tmp, 0, sd.k, sd.m);
        } else if rec
            .quantize_swiglu_q8(&self.gate, 0, &self.up, 0, &self.act, 0, sg.m, batch, sd.ty, true)
            .is_some()
        {
            rec.qmm(sd.ty, &sd.buf, 0, &self.act, 0, &self.moe_tmp, 0, sd.k, sd.m, batch);
        } else {
            rec.swiglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * sg.m);
            rec.barrier();
            rec.qmm(sd.ty, &sd.buf, 0, &self.act, 0, &self.moe_tmp, 0, sd.k, sd.m, batch);
        }
        rec.barrier();
        if shexp_gate_inp.is_some() {
            rec.mul_head_sigmoid_batch(&self.moe_tmp, &self.router_logits, 1, ne, batch);
            rec.barrier();
        }
        rec.add(&self.o, 0, &self.moe_tmp, 0, batch * ne);
        rec.barrier();
    }

    /// Gemma 4 routed layer: `o = post1(dense_mlp(xn)) + post2(sum_i w_i * down_i(geglu(gate_up_i(pre2(x)))))`, with the
    /// router fed by `rms_norm(x) * scale / sqrt(n_embd)` and the per-expert scales folded into the weights `w_i`.
    /// Reads `self.x` (attention output) and `self.xn` (its `ffn_norm`), writes `self.o`.
    fn record_gemma4_moe_ffn(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        li: usize,
        moe: &VkMoe,
        g4: &VkG4Moe,
        batch: u32,
    ) -> Result<(), EngineError> {
        let (c, l) = (&self.cfg, &self.layers[li]);
        let m = c.moe.as_ref().expect("moe config");
        let (ne, n_used, n_exp, n_ffe) = (c.n_embd as u32, m.n_used as u32, m.n_expert as u32, m.n_ff_exp as u32);
        // Dense MLP branch.
        if batch == 1 {
            rec.qmv(l.gate.ty, &l.gate.buf, 0, &self.xn, 0, &self.gate, 0, l.gate.k, l.gate.m);
            rec.qmv(l.up.ty, &l.up.buf, 0, &self.xn, 0, &self.up, 0, l.up.k, l.up.m);
        } else {
            rec.qmm(l.gate.ty, &l.gate.buf, 0, &self.xn, 0, &self.gate, 0, l.gate.k, l.gate.m, batch);
            rec.qmm(l.up.ty, &l.up.buf, 0, &self.xn, 0, &self.up, 0, l.up.k, l.up.m, batch);
        }
        rec.barrier();
        rec.geglu(&self.gate, 0, &self.up, 0, &self.act, 0, batch * l.gate.m, false);
        rec.barrier();
        if batch == 1 {
            rec.qmv(l.down.ty, &l.down.buf, 0, &self.act, 0, &self.o, 0, l.down.k, l.down.m);
        } else {
            rec.qmm(l.down.ty, &l.down.buf, 0, &self.act, 0, &self.o, 0, l.down.k, l.down.m, batch);
        }
        rec.barrier();
        rec.rms_norm_batch(&self.o, 0, &g4.post1, 0, &self.o, 0, ne, c.eps, batch);
        // Router input and expert input (both from the attention output `x`).
        rec.rms_norm_batch(&self.x, 0, &g4.router_w, 0, &self.attn, 0, ne, c.eps, batch);
        rec.rms_norm_batch(&self.x, 0, &g4.pre2, 0, &self.xn, 0, ne, c.eps, batch);
        rec.barrier();
        if batch == 1 {
            rec.qmv(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.attn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
            );
        } else {
            rec.qmm(
                moe.router.ty,
                &moe.router.buf,
                0,
                &self.attn,
                0,
                &self.router_logits,
                0,
                moe.router.k,
                moe.router.m,
                batch,
            );
        }
        rec.barrier();
        rec.moe_topk_softmax_batch(
            &self.router_logits,
            &self.top_ids,
            &self.top_w,
            n_exp,
            n_used,
            m.scale,
            Some(&g4.escale),
            batch,
        );
        rec.barrier();
        let (vgu, vd) = (&g4.exp_gu, &g4.exp_down);
        let grouped = batch >= self.moe_grouped_min()
            && ocak_vk::has_tiled_qmm(vgu.ty)
            && ocak_vk::has_tiled_qmm(vd.ty)
            && vgu.k.is_multiple_of(32)
            && vd.k.is_multiple_of(32);
        if grouped {
            rec.moe_group(&self.top_ids, &self.moe_list, batch * n_used, n_exp, batch);
            rec.barrier();
        }
        let slices = [g4.gu_slice, g4.d_slice];
        let staged = match &self.moe_stage {
            Some(st) if grouped && moe.on_disk => {
                self.disk_stage(rec, li, batch, &[&st[0], &st[1]], &slices)?;
                Some(st)
            }
            // The tokens of a canvas agree on their experts more than those of a text, so many are not needed.
            Some(st) if grouped && moe.in_gtt && self.denoising && slices.iter().all(|s| s.is_multiple_of(16)) => {
                rec.moe_stage_listed(&self.moe_list, [&vgu.buf, &vd.buf], [&st[0], &st[1]], slices, n_exp);
                rec.barrier();
                Some(st)
            }
            Some(st) if grouped && moe.in_gtt && copy_experts_first(&self.ctx, batch, STAGE_MIN_ROWS, &[vgu.ty, vd.ty]) => {
                rec.copy_buf_bytes(&vgu.buf, &st[0], g4.gu_slice * n_exp as u64);
                rec.copy_buf_bytes(&vd.buf, &st[1], g4.d_slice * n_exp as u64);
                Some(st)
            }
            _ => None,
        };
        let (wgu, wd) = match staged {
            Some(st) => (&st[0], &st[1]),
            None => (&*vgu.buf, &*vd.buf),
        };
        // Host-resident experts decode through the VRAM cache (`cache_slot_ids` holds 32 tokens' ids).
        let cached = moe
            .cache
            .as_ref()
            .filter(|c| !grouped && batch <= 32 && (n_used as usize) <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
        if let Some(cache) = cached.filter(|c| batch > c.group_tokens(n_used)) {
            // More ids than one lookup maps (several slots decoding): token groups, each group's experts read
            // before the next lookup may evict them.
            let gt = cache.group_tokens(n_used);
            for t0 in (0..batch).step_by(gt as usize) {
                let t1 = (t0 + gt).min(batch);
                self.record_cached(rec, li, moe, cache, t0 * n_used, (t1 - t0) * n_used, &[&vgu.buf, &vd.buf], &slices)?;
                for t in t0..t1 {
                    let (x_off, y_off) = ((t * ne) as u64, (t * n_used * 2 * n_ffe) as u64);
                    rec.qmv_id_batch(
                        vgu.ty,
                        &cache.bufs[0],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.xn,
                        x_off,
                        0,
                        &self.gate,
                        y_off,
                        vgu.k,
                        vgu.m,
                        g4.gu_slice,
                    );
                }
                rec.barrier();
                // Rows of earlier groups are recomputed from unchanged inputs (same values).
                rec.geglu_split(&self.gate, &self.act, t1 * n_used, n_ffe);
                rec.barrier();
                for t in t0..t1 {
                    let (a_off, tmp_off) = ((t * n_used * n_ffe) as u64, (t * n_used * ne) as u64);
                    rec.qmv_id_batch(
                        vd.ty,
                        &cache.bufs[1],
                        &self.cache_slot_ids,
                        t * n_used,
                        n_used,
                        &self.act,
                        a_off,
                        n_ffe,
                        &self.moe_tmp,
                        tmp_off,
                        vd.k,
                        vd.m,
                        g4.d_slice,
                    );
                }
                rec.barrier();
            }
        } else {
            if let Some(cache) = cached {
                self.record_cached(rec, li, moe, cache, 0, batch * n_used, &[&vgu.buf, &vd.buf], &slices)?;
            }
            if grouped {
                rec.qmm_grouped(
                    vgu.ty,
                    wgu,
                    0,
                    g4.gu_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    batch,
                    &self.gate,
                    0,
                    vgu.k,
                    vgu.m,
                    n_exp,
                    Some(&self.moe_list),
                    batch,
                );
            } else {
                for t in 0..batch {
                    rec.qmv_id_batch(
                        vgu.ty,
                        cached.map_or(&*vgu.buf, |c| &c.bufs[0]),
                        cached.map_or(&self.top_ids, |_| &self.cache_slot_ids),
                        t * n_used,
                        n_used,
                        &self.xn,
                        (t * ne) as u64,
                        0,
                        &self.gate,
                        (t * n_used * 2 * n_ffe) as u64,
                        vgu.k,
                        vgu.m,
                        g4.gu_slice,
                    );
                }
            }
            rec.barrier();
            rec.geglu_split(&self.gate, &self.act, batch * n_used, n_ffe);
            rec.barrier();
            if grouped {
                rec.qmm_grouped(
                    vd.ty,
                    wd,
                    0,
                    g4.d_slice,
                    &self.act,
                    0,
                    n_ffe,
                    1,
                    batch * n_used,
                    &self.moe_tmp,
                    0,
                    vd.k,
                    vd.m,
                    n_exp,
                    Some(&self.moe_list),
                    batch,
                );
            } else {
                for t in 0..batch {
                    rec.qmv_id_batch(
                        vd.ty,
                        cached.map_or(&*vd.buf, |c| &c.bufs[1]),
                        cached.map_or(&self.top_ids, |_| &self.cache_slot_ids),
                        t * n_used,
                        n_used,
                        &self.act,
                        (t * n_used * n_ffe) as u64,
                        n_ffe,
                        &self.moe_tmp,
                        (t * n_used * ne) as u64,
                        vd.k,
                        vd.m,
                        g4.d_slice,
                    );
                }
            }
            rec.barrier();
        }
        rec.add_scaled_id_tokens(&self.attn, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, batch);
        rec.barrier();
        rec.rms_norm_batch(&self.attn, 0, &g4.post2, 0, &self.attn, 0, ne, c.eps, batch);
        rec.barrier();
        rec.add(&self.o, 0, &self.attn, 0, batch * ne);
        rec.barrier();
        Ok(())
    }
}
