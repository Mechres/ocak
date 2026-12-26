//! Mixture-of-experts layers.

use super::*;

impl HipExec {
    /// MoE router projection: uses wide 256-thread/row F32 matvec for long-K few-row routers (`<= 4` tokens).
    fn router_proj(
        &self,
        s: &HipStream,
        moe_ops: &ocak_hip::HipMoeOps,
        router: &HipWeight,
        src: &HipBuffer,
        rows: u32,
    ) -> Result<(), ocak_hip::HipError> {
        if rows <= 4 && router.ty == HipWType::F32 && router.k >= 2048 && router.k.is_multiple_of(4) && router.m <= 512 {
            moe_ops.qmv_f32_wg(s, &router.buf, src, &self.router_logits, router.k, router.m, rows)
        } else {
            self.qmm(router, s, src, &self.router_logits, rows)
        }
    }

    /// Single-token MoE FFN (`minicpm5_moe`, `qwen3moe`): router + top-k + `sdot4` indexed expert matvecs + optional shared expert.
    /// Expects `self.xn` and its Q8 quantization (`self.xq`/`self.xsc`) to hold the FFN-normed hidden state; writes `self.o`.
    pub(super) fn record_moe_decode(
        &self,
        s: &HipStream,
        sb: &HipStream,
        sc: &HipStream,
        l: &HipLayer,
        moe: &HipMoe,
    ) -> Result<(), ocak_hip::HipError> {
        let m = self.cfg.moe.as_ref().expect("moe config");
        let moe_ops = self.moe_ops.as_ref().expect("moe_ops");
        let tbl = self.iq_tbl.as_ref().expect("iq_tbl");
        let (ne, n_exp, n_used, n_ffe) = (self.cfg.n_embd as u32, m.n_expert as u32, m.n_used as u32, m.n_ff_exp as u32);

        // Overlap shared-expert gate/up on stream_c while router + routed experts run on s/sb (all read self.xq/xsc).
        if let Some([sg, su, _]) = &moe.shexp {
            self.ev_fork.record(s)?;
            sc.wait_event(&self.ev_fork)?;
            self.qmv(sg, sc, &self.xn, &self.shexp_gate)?;
            self.qmv(su, sc, &self.xn, &self.shexp_up)?;
            self.ev_join_c.record(sc)?;
        }

        self.router_proj(s, moe_ops, &moe.router, &self.xn, 1)?;
        if let Some(br) = &moe.b_router {
            self.ops.add_bias(s, &self.router_logits, br, n_exp, 1)?;
        }
        if m.sigmoid {
            let (bias, has_bias) = match &moe.exp_probs_b {
                Some(b) => (b, true),
                None => (&self.router_logits, false),
            };
            moe_ops.moe_topk(
                s,
                &self.router_logits,
                bias,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                has_bias,
                m.norm_weights,
                m.scale,
                1,
            )?;
        } else {
            moe_ops.moe_topk_softmax(s, &self.router_logits, &self.top_ids, &self.top_w, n_exp, n_used, m.scale, None, 1)?;
        }

        let cached = moe
            .cache
            .as_ref()
            .filter(|c| n_used <= c.slots && (n_used as usize) <= crate::expert_cache::MAX_IDS);
        if let Some(cache) = cached {
            cache.record(
                s,
                moe_ops,
                &self.top_ids,
                &self.cache_slot_ids,
                &self.cache_misses,
                n_used,
                n_exp,
                &[&l.gate.buf, &l.up.buf, &l.down.buf],
                &[moe.g_slice, moe.u_slice, moe.d_slice],
            )?;
        }
        let (ids_buf, g_buf, u_buf, d_buf) = match cached {
            Some(c) => (&self.cache_slot_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2]),
            None => (&self.top_ids, &*l.gate.buf, &*l.up.buf, &*l.down.buf),
        };

        self.ev_fork.record(s)?;
        sb.wait_event(&self.ev_fork)?;
        if !moe_ops.qmv_id_q8_batch(
            s,
            l.gate.ty,
            g_buf,
            &self.xq,
            &self.xsc,
            tbl,
            ids_buf,
            0,
            n_used,
            &self.gate,
            0,
            l.gate.k,
            l.gate.m,
            moe.g_slice,
            0,
        )? {
            moe_ops.qmv_id_batch(
                s,
                l.gate.ty,
                g_buf,
                tbl,
                ids_buf,
                0,
                n_used,
                &self.xn,
                0,
                0,
                &self.gate,
                0,
                l.gate.k,
                l.gate.m,
                moe.g_slice,
            )?;
        }
        if !moe_ops.qmv_id_q8_batch(
            sb,
            l.up.ty,
            u_buf,
            &self.xq,
            &self.xsc,
            tbl,
            ids_buf,
            0,
            n_used,
            &self.up,
            0,
            l.up.k,
            l.up.m,
            moe.u_slice,
            0,
        )? {
            moe_ops.qmv_id_batch(
                sb,
                l.up.ty,
                u_buf,
                tbl,
                ids_buf,
                0,
                n_used,
                &self.xn,
                0,
                0,
                &self.up,
                0,
                l.up.k,
                l.up.m,
                moe.u_slice,
            )?;
        }
        self.ev_join_b.record(sb)?;
        s.wait_event(&self.ev_join_b)?;

        if moe.shexp.is_some() {
            // Ensure stream_c finished reading self.xq/self.xsc before swiglu_q8 overwrites them.
            s.wait_event(&self.ev_join_c)?;
        }

        if let Some(bg) = &moe.bg {
            moe_ops.add_bias_id(s, &self.gate, bg, &self.top_ids, 0, 0, n_ffe, n_used)?;
        }
        if let Some(bu) = &moe.bu {
            moe_ops.add_bias_id(s, &self.up, bu, &self.top_ids, 0, 0, n_ffe, n_used)?;
        }
        if self.cfg.spec().swiglu_oai {
            self.ops
                .swiglu_oai_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, n_used * n_ffe, 1.702, 7.0)?;
        } else {
            self.ops
                .swiglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, n_used * n_ffe)?;
        }
        if !moe_ops.qmv_id_q8_batch(
            s,
            l.down.ty,
            d_buf,
            &self.xq,
            &self.xsc,
            tbl,
            ids_buf,
            0,
            n_used,
            &self.moe_tmp,
            0,
            l.down.k,
            l.down.m,
            moe.d_slice,
            n_ffe / 32,
        )? {
            moe_ops.qmv_id_batch(
                s,
                l.down.ty,
                d_buf,
                tbl,
                ids_buf,
                0,
                n_used,
                &self.act,
                0,
                n_ffe,
                &self.moe_tmp,
                0,
                l.down.k,
                l.down.m,
                moe.d_slice,
            )?;
        }
        if let Some(bd) = &moe.bd {
            moe_ops.add_bias_id(s, &self.moe_tmp, bd, &self.top_ids, 0, 0, ne, n_used)?;
        }
        moe_ops.add_scaled_id(s, &self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, 1)?;

        if let Some([sg, _, sd]) = &moe.shexp {
            self.ops
                .swiglu_q8(s, &self.shexp_gate, &self.shexp_up, &self.act, &self.xq, &self.xsc, sg.m)?;
            self.qmv(sd, s, &self.act, &self.moe_tmp)?;
            if let Some(gi) = &moe.shexp_gate_inp {
                if gi.ty.uses_q8_act() {
                    self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, ne / 32)?;
                }
                self.qmv(gi, s, &self.xn, &self.router_logits)?;
                self.hops.mul_head_sigmoid(s, &self.moe_tmp, &self.router_logits, 1, ne, 1)?;
            }
            self.ops.add(s, &self.o, &self.moe_tmp, &self.o, ne)?;
        }
        Ok(())
    }

    /// Batched MoE FFN (`minicpm5_moe`, `qwen3moe`, `gemma4`) over `rows` rows of `self.xn`, result in `self.o`.
    pub(super) fn record_moe_batch(&self, s: &HipStream, l: &HipLayer, moe: &HipMoe, rows: u32) -> Result<(), ocak_hip::HipError> {
        if let Some(g4) = &moe.g4 {
            return self.record_gemma4_moe_batch(s, l, moe, g4, rows);
        }
        let m = self.cfg.moe.as_ref().expect("moe config");
        let moe_ops = self.moe_ops.as_ref().expect("moe_ops");
        let tbl = self.iq_tbl.as_ref().expect("iq_tbl");
        let (ne, n_exp, n_used, n_ffe) = (self.cfg.n_embd as u32, m.n_expert as u32, m.n_used as u32, m.n_ff_exp as u32);

        if moe.router.ty.uses_q8_act() || l.gate.ty.uses_q8_act() || l.up.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
        }
        self.router_proj(s, moe_ops, &moe.router, &self.xn, rows)?;
        if let Some(br) = &moe.b_router {
            self.ops.add_bias(s, &self.router_logits, br, n_exp, rows)?;
        }
        if m.sigmoid {
            let (bias, has_bias) = match &moe.exp_probs_b {
                Some(b) => (b, true),
                None => (&self.router_logits, false),
            };
            moe_ops.moe_topk(
                s,
                &self.router_logits,
                bias,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                has_bias,
                m.norm_weights,
                m.scale,
                rows,
            )?;
        } else {
            moe_ops.moe_topk_softmax(
                s,
                &self.router_logits,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                m.scale,
                None,
                rows,
            )?;
        }

        if rows >= 8 {
            moe_ops.moe_group(s, &self.top_ids, &self.moe_list, rows * n_used, n_exp, rows)?;
            if !moe_ops.qmm_grouped_q8(
                s,
                l.gate.ty,
                &l.gate.buf,
                &self.xq,
                &self.xsc,
                tbl,
                moe.g_slice,
                n_used,
                &self.gate,
                0,
                l.gate.k,
                l.gate.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    l.gate.ty,
                    &l.gate.buf,
                    tbl,
                    moe.g_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    &self.gate,
                    0,
                    l.gate.k,
                    l.gate.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
            if !moe_ops.qmm_grouped_q8(
                s,
                l.up.ty,
                &l.up.buf,
                &self.xq,
                &self.xsc,
                tbl,
                moe.u_slice,
                n_used,
                &self.up,
                0,
                l.up.k,
                l.up.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    l.up.ty,
                    &l.up.buf,
                    tbl,
                    moe.u_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    &self.up,
                    0,
                    l.up.k,
                    l.up.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
            if let Some(bg) = &moe.bg {
                moe_ops.add_bias_id(s, &self.gate, bg, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if let Some(bu) = &moe.bu {
                moe_ops.add_bias_id(s, &self.up, bu, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if self.cfg.spec().swiglu_oai {
                self.ops
                    .swiglu_oai(s, &self.gate, &self.up, &self.act, rows * n_used * n_ffe, 1.702, 7.0)?;
            } else {
                self.ops.swiglu(s, &self.gate, &self.up, &self.act, rows * n_used * n_ffe)?;
            }
            self.kernels
                .quant_q8(s, &self.act, &self.xq, &self.xsc, rows * n_used * n_ffe / 32)?;
            if !moe_ops.qmm_grouped_q8(
                s,
                l.down.ty,
                &l.down.buf,
                &self.xq,
                &self.xsc,
                tbl,
                moe.d_slice,
                1,
                &self.moe_tmp,
                0,
                l.down.k,
                l.down.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    l.down.ty,
                    &l.down.buf,
                    tbl,
                    moe.d_slice,
                    &self.act,
                    0,
                    n_ffe,
                    1,
                    &self.moe_tmp,
                    0,
                    l.down.k,
                    l.down.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
        } else {
            let xq_row_bytes = ne as usize;
            let xsc_row_bytes = (ne as usize / 32) * 16;
            for t in 0..rows {
                let slot_base = t * n_used;
                let y_off = t * n_used * n_ffe;
                let xq_t = self.xq.sub_buffer(t as usize * xq_row_bytes, xq_row_bytes)?;
                let xsc_t = self.xsc.sub_buffer(t as usize * xsc_row_bytes, xsc_row_bytes)?;
                if !moe_ops.qmv_id_q8_batch(
                    s,
                    l.gate.ty,
                    &l.gate.buf,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    &self.top_ids,
                    slot_base,
                    n_used,
                    &self.gate,
                    y_off,
                    l.gate.k,
                    l.gate.m,
                    moe.g_slice,
                    0,
                )? {
                    moe_ops.qmv_id_batch(
                        s,
                        l.gate.ty,
                        &l.gate.buf,
                        tbl,
                        &self.top_ids,
                        slot_base,
                        n_used,
                        &self.xn,
                        t * ne,
                        0,
                        &self.gate,
                        y_off,
                        l.gate.k,
                        l.gate.m,
                        moe.g_slice,
                    )?;
                }
                if !moe_ops.qmv_id_q8_batch(
                    s,
                    l.up.ty,
                    &l.up.buf,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    &self.top_ids,
                    slot_base,
                    n_used,
                    &self.up,
                    y_off,
                    l.up.k,
                    l.up.m,
                    moe.u_slice,
                    0,
                )? {
                    moe_ops.qmv_id_batch(
                        s,
                        l.up.ty,
                        &l.up.buf,
                        tbl,
                        &self.top_ids,
                        slot_base,
                        n_used,
                        &self.xn,
                        t * ne,
                        0,
                        &self.up,
                        y_off,
                        l.up.k,
                        l.up.m,
                        moe.u_slice,
                    )?;
                }
            }
            if let Some(bg) = &moe.bg {
                moe_ops.add_bias_id(s, &self.gate, bg, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if let Some(bu) = &moe.bu {
                moe_ops.add_bias_id(s, &self.up, bu, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if self.cfg.spec().swiglu_oai {
                self.ops.swiglu_oai_q8(
                    s,
                    &self.gate,
                    &self.up,
                    &self.act,
                    &self.xq,
                    &self.xsc,
                    rows * n_used * n_ffe,
                    1.702,
                    7.0,
                )?;
            } else {
                self.ops
                    .swiglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, rows * n_used * n_ffe)?;
            }
            if !moe_ops.qmv_id_q8_batch(
                s,
                l.down.ty,
                &l.down.buf,
                &self.xq,
                &self.xsc,
                tbl,
                &self.top_ids,
                0,
                rows * n_used,
                &self.moe_tmp,
                0,
                l.down.k,
                l.down.m,
                moe.d_slice,
                n_ffe / 32,
            )? {
                for t in 0..rows {
                    let slot_base = t * n_used;
                    let a_off = t * n_used * n_ffe;
                    let tmp_off = t * n_used * ne;
                    moe_ops.qmv_id_batch(
                        s,
                        l.down.ty,
                        &l.down.buf,
                        tbl,
                        &self.top_ids,
                        slot_base,
                        n_used,
                        &self.act,
                        a_off,
                        n_ffe,
                        &self.moe_tmp,
                        tmp_off,
                        l.down.k,
                        l.down.m,
                        moe.d_slice,
                    )?;
                }
            }
        }
        if let Some(bd) = &moe.bd {
            moe_ops.add_bias_id(s, &self.moe_tmp, bd, &self.top_ids, 0, 0, ne, rows * n_used)?;
        }
        moe_ops.add_scaled_id(s, &self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, rows)?;

        if let Some([sg, su, sd]) = &moe.shexp {
            if sg.ty.uses_q8_act() || su.ty.uses_q8_act() || moe.shexp_gate_inp.as_ref().is_some_and(|gi| gi.ty.uses_q8_act()) {
                self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
            }
            self.qmm(sg, s, &self.xn, &self.gate, rows)?;
            self.qmm(su, s, &self.xn, &self.up, rows)?;
            if let Some(gi) = &moe.shexp_gate_inp {
                self.qmm(gi, s, &self.xn, &self.router_logits, rows)?;
            }
            self.ops.swiglu(s, &self.gate, &self.up, &self.act, rows * sg.m)?;
            if sd.ty.uses_q8_act() {
                self.kernels.quant_q8(s, &self.act, &self.xq, &self.xsc, rows * sd.k / 32)?;
            }
            self.qmm(sd, s, &self.act, &self.moe_tmp, rows)?;
            if moe.shexp_gate_inp.is_some() {
                self.hops.mul_head_sigmoid(s, &self.moe_tmp, &self.router_logits, 1, ne, rows)?;
            }
            self.ops.add(s, &self.o, &self.moe_tmp, &self.o, rows * ne)?;
        }
        Ok(())
    }

    /// Executes Gemma 4 routed experts (`exp_gu` -> `geglu_split` -> `exp_down`) over token range `t0..t1`.
    /// Note arena aliasing: `self.act` aliases `self.gate` in-place, so `geglu_split` writes `&self.up`.
    #[allow(clippy::too_many_arguments)]
    fn run_g4_expert_range(
        &self,
        s: &HipStream,
        moe_ops: &ocak_hip::HipMoeOps,
        tbl: &HipBuffer,
        g4: &HipG4Moe,
        w_gu: &HipBuffer,
        w_d: &HipBuffer,
        ids_buf: &HipBuffer,
        t0: u32,
        t1: u32,
        ne: u32,
        n_used: u32,
        n_ffe: u32,
    ) -> Result<(), ocak_hip::HipError> {
        let gt_toks = t1 - t0;
        let gt_exps = gt_toks * n_used;
        let vgu = &g4.exp_gu;
        let vd = &g4.exp_down;

        if vgu.ty.uses_q8_act() {
            let xn_g = self.xn.sub_buffer((t0 * ne) as usize * 4, (gt_toks * ne) as usize * 4)?;
            self.kernels.quant_q8(s, &xn_g, &self.xq, &self.xsc, gt_toks * ne / 32)?;
        }
        for t in t0..t1 {
            let y_off = t * n_used * 2 * n_ffe;
            let dispatched = if vgu.ty.uses_q8_act() {
                let lt = t - t0;
                let xq_t = self.xq.sub_buffer((lt * ne) as usize, ne as usize)?;
                let xsc_t = self.xsc.sub_buffer((lt * ne / 32) as usize * 16, (ne / 32) as usize * 16)?;
                moe_ops.qmv_id_q8_batch(
                    s,
                    vgu.ty,
                    w_gu,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.gate,
                    y_off,
                    vgu.k,
                    vgu.m,
                    g4.gu_slice,
                    0,
                )?
            } else {
                false
            };
            if !dispatched {
                moe_ops.qmv_id_batch(
                    s,
                    vgu.ty,
                    w_gu,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.xn,
                    t * ne,
                    0,
                    &self.gate,
                    y_off,
                    vgu.k,
                    vgu.m,
                    g4.gu_slice,
                )?;
            }
        }
        let gate_g = self
            .gate
            .sub_buffer((t0 * n_used * 2 * n_ffe) as usize * 4, (gt_exps * 2 * n_ffe) as usize * 4)?;
        let up_g = self
            .up
            .sub_buffer((t0 * n_used * n_ffe) as usize * 4, (gt_exps * n_ffe) as usize * 4)?;
        moe_ops.geglu_split(s, &gate_g, &up_g, gt_exps, n_ffe)?;

        if vd.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &up_g, &self.xq, &self.xsc, gt_exps * n_ffe / 32)?;
        }
        let xq_row = (n_used * n_ffe) as usize;
        let xsc_row = (n_used * n_ffe / 32) as usize * 16;
        for t in t0..t1 {
            let tmp_off = t * n_used * ne;
            let dispatched = if vd.ty.uses_q8_act() {
                let lt = t - t0;
                let xq_t = self.xq.sub_buffer(lt as usize * xq_row, xq_row)?;
                let xsc_t = self.xsc.sub_buffer(lt as usize * xsc_row, xsc_row)?;
                moe_ops.qmv_id_q8_batch(
                    s,
                    vd.ty,
                    w_d,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.moe_tmp,
                    tmp_off,
                    vd.k,
                    vd.m,
                    g4.d_slice,
                    n_ffe / 32,
                )?
            } else {
                false
            };
            if !dispatched {
                moe_ops.qmv_id_batch(
                    s,
                    vd.ty,
                    w_d,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.up,
                    t * n_used * n_ffe,
                    n_ffe,
                    &self.moe_tmp,
                    tmp_off,
                    vd.k,
                    vd.m,
                    g4.d_slice,
                )?;
            }
        }
        Ok(())
    }

    /// Gemma 4 routed layer on HIP: `o = post1(dense_mlp(xn)) + post2(sum_i w_i * down_i(geglu(gate_up_i(pre2(x)))))`.
    /// Reads `&self.x` and `&self.xn` (`ffn_norm(x)`), writes `&self.o`. Respects arena aliasing (`self.attn`
    /// overlaps `self.gate`/`up`, so router norm uses `&self.moe_tmp`; `self.act` aliases `self.gate`).
    fn record_gemma4_moe_batch(
        &self,
        s: &HipStream,
        l: &HipLayer,
        moe: &HipMoe,
        g4: &HipG4Moe,
        rows: u32,
    ) -> Result<(), ocak_hip::HipError> {
        let m = self.cfg.moe.as_ref().expect("moe config");
        let moe_ops = self.moe_ops.as_ref().expect("moe_ops");
        let tbl = self.iq_tbl.as_ref().expect("iq_tbl");
        let eps = self.cfg.eps;
        let (ne, n_exp, n_used, n_ffe) = (self.cfg.n_embd as u32, m.n_expert as u32, m.n_used as u32, m.n_ff_exp as u32);

        // 1) Dense MLP branch -> self.o (via self.gate/up/act).
        if l.gate.hadamard || l.up.hadamard {
            self.hadamard_q8(s, &self.xn, ne, rows, None)?;
        } else if l.gate.ty.uses_q8_act() || l.up.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
        }
        self.qmm(&l.gate, s, &self.xn, &self.gate, rows)?;
        self.qmm(&l.up, s, &self.xn, &self.up, rows)?;
        self.ops.geglu(s, &self.gate, &self.up, &self.act, rows * l.gate.m)?;
        self.prep_act(s, &l.down, &self.act, l.down.k, rows)?;
        self.qmm(&l.down, s, &self.act, &self.o, rows)?;
        self.kernels.rms_norm(s, &self.o, &g4.post1, &self.o, ne, rows, eps)?;

        // 2) Router input (-> self.moe_tmp) and expert input (-> self.xn), both from self.x.
        self.kernels.rms_norm(s, &self.x, &g4.router_w, &self.moe_tmp, ne, rows, eps)?;
        self.kernels.rms_norm(s, &self.x, &g4.pre2, &self.xn, ne, rows, eps)?;
        self.prep_act(s, &moe.router, &self.moe_tmp, ne, rows)?;
        self.router_proj(s, moe_ops, &moe.router, &self.moe_tmp, rows)?;
        moe_ops.moe_topk_softmax(
            s,
            &self.router_logits,
            &self.top_ids,
            &self.top_w,
            n_exp,
            n_used,
            m.scale,
            Some(&g4.escale),
            rows,
        )?;

        // 3) Routed experts -> self.moe_tmp (per-expert uncombined outputs).
        let (vgu, vd) = (&g4.exp_gu, &g4.exp_down);
        let grouped = rows >= if moe.in_gtt { 32 } else { 8 };
        let cached = moe
            .cache
            .as_ref()
            .filter(|c| !grouped && rows <= 32 && (n_used as usize) <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
        if let Some(cache) = cached.filter(|c| rows > c.group_tokens(n_used)) {
            let gt = cache.group_tokens(n_used);
            for t0 in (0..rows).step_by(gt as usize) {
                let t1 = (t0 + gt).min(rows);
                cache.record_at(
                    s,
                    moe_ops,
                    &self.top_ids,
                    t0 * n_used,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    (t1 - t0) * n_used,
                    n_exp,
                    &[&vgu.buf, &vd.buf],
                    &[g4.gu_slice, g4.d_slice],
                )?;
                self.run_g4_expert_range(
                    s,
                    moe_ops,
                    tbl,
                    g4,
                    &cache.bufs[0],
                    &cache.bufs[1],
                    &self.cache_slot_ids,
                    t0,
                    t1,
                    ne,
                    n_used,
                    n_ffe,
                )?;
            }
        } else if grouped {
            moe_ops.moe_group(s, &self.top_ids, &self.moe_list, rows * n_used, n_exp, rows)?;
            if vgu.ty.uses_q8_act() {
                self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
            }
            if !moe_ops.qmm_grouped_q8(
                s,
                vgu.ty,
                &vgu.buf,
                &self.xq,
                &self.xsc,
                tbl,
                g4.gu_slice,
                n_used,
                &self.gate,
                0,
                vgu.k,
                vgu.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    vgu.ty,
                    &vgu.buf,
                    tbl,
                    g4.gu_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    &self.gate,
                    0,
                    vgu.k,
                    vgu.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
            moe_ops.geglu_split(s, &self.gate, &self.up, rows * n_used, n_ffe)?;
            if vd.ty.uses_q8_act() {
                self.kernels
                    .quant_q8(s, &self.up, &self.xq, &self.xsc, rows * n_used * n_ffe / 32)?;
            }
            if !moe_ops.qmm_grouped_q8(
                s,
                vd.ty,
                &vd.buf,
                &self.xq,
                &self.xsc,
                tbl,
                g4.d_slice,
                1,
                &self.moe_tmp,
                0,
                vd.k,
                vd.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    vd.ty,
                    &vd.buf,
                    tbl,
                    g4.d_slice,
                    &self.up,
                    0,
                    n_ffe,
                    1,
                    &self.moe_tmp,
                    0,
                    vd.k,
                    vd.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
        } else {
            if let Some(cache) = cached {
                cache.record(
                    s,
                    moe_ops,
                    &self.top_ids,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    rows * n_used,
                    n_exp,
                    &[&vgu.buf, &vd.buf],
                    &[g4.gu_slice, g4.d_slice],
                )?;
            }
            let (wgu, wd, ids_buf) = match cached {
                Some(c) => (&c.bufs[0], &c.bufs[1], &self.cache_slot_ids),
                None => (&*vgu.buf, &*vd.buf, &self.top_ids),
            };
            self.run_g4_expert_range(s, moe_ops, tbl, g4, wgu, wd, ids_buf, 0, rows, ne, n_used, n_ffe)?;
        }

        // 4) Combine routed outputs (self.xn is free now), apply post2, and add to dense branch in self.o.
        moe_ops.add_scaled_id(s, &self.xn, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, rows)?;
        self.kernels.rms_norm(s, &self.xn, &g4.post2, &self.xn, ne, rows, eps)?;
        self.ops.add(s, &self.o, &self.xn, &self.o, rows * ne)
    }
}
