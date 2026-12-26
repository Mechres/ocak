//! Mixture-of-experts routing and expert matmuls.
use crate::*;

impl<'a> Recorder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk(
        &mut self,
        logits: &Buffer,
        bias: &Buffer,
        ids: &Buffer,
        weights: &Buffer,
        n_exp: u32,
        n_used: u32,
        has_bias: bool,
        norm_w: bool,
        scale: f32,
    ) {
        self.moe_topk_batch(logits, bias, ids, weights, n_exp, n_used, has_bias, norm_w, scale, 1);
    }

    /// Softmax-gated router with renormalized top-k weights (Qwen3-MoE), one workgroup per token.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_softmax_batch(
        &mut self,
        logits: &Buffer,
        ids: &Buffer,
        weights: &Buffer,
        n_exp: u32,
        n_used: u32,
        scale: f32,
        expert_scale: Option<&Buffer>,
        batch: u32,
    ) {
        assert!(n_exp <= 256 && n_used <= n_exp, "moe_topk supports up to 256 experts");
        let pc = [n_exp, n_used, scale.to_bits(), expert_scale.is_some() as u32];
        self.dispatch_raw(
            &self.ctx.pipelines.moe_topk_softmax,
            &[logits.buf, ids.buf, weights.buf, expert_scale.unwrap_or(logits).buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_batch(
        &mut self,
        logits: &Buffer,
        bias: &Buffer,
        ids: &Buffer,
        weights: &Buffer,
        n_exp: u32,
        n_used: u32,
        has_bias: bool,
        norm_w: bool,
        scale: f32,
        batch: u32,
    ) {
        self.moe_topk_batch_mode(logits, bias, ids, weights, n_exp, n_used, has_bias as u32, norm_w, scale, batch);
    }

    /// `bias_mode`: 0 = none, 1 = add bias to sigmoid prob ("score"), 2 = add bias to raw logit ("logit").
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_batch_mode(
        &mut self,
        logits: &Buffer,
        bias: &Buffer,
        ids: &Buffer,
        weights: &Buffer,
        n_exp: u32,
        n_used: u32,
        bias_mode: u32,
        norm_w: bool,
        scale: f32,
        batch: u32,
    ) {
        assert!(n_exp <= 512 && n_used <= n_exp, "moe_topk supports up to 512 experts");
        let pc = [n_exp, n_used, bias_mode, norm_w as u32, scale.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.moe_topk,
            &[logits.buf, bias.buf, ids.buf, weights.buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    pub fn qmv_id(
        &mut self,
        ty: WType,
        w: &Buffer,
        ids: &Buffer,
        slot: u32,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        slice_bytes: u64,
    ) {
        self.qmv_id_batch(ty, w, ids, slot, 1, x, x_off, 0, y, y_off, k, m, slice_bytes);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qmv_id_batch(
        &mut self,
        ty: WType,
        w: &Buffer,
        ids: &Buffer,
        slot_base: u32,
        count: u32,
        x: &Buffer,
        x_off: u64,
        x_stride: u32,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        slice_bytes: u64,
    ) {
        // The expert ids are GPU data (clamped to the expert count by the router); one slice must hold the matrix.
        assert!(
            ty.row_bytes(k) as u64 * m as u64 <= slice_bytes && slice_bytes <= w.size,
            "an expert of {k} x {m} {ty:?} weights does not fit its {slice_bytes}-byte slice: the model file's shapes and metadata disagree"
        );
        let pc = [
            slot_base,
            off_u32(x_off),
            off_u32(y_off),
            k,
            m,
            ty.row_bytes(k),
            off_u32(slice_bytes),
            x_stride,
        ];
        let gx = m.div_ceil(4);
        // Integer-dot path (K-quants, IQ formats, Q8_0; NVFP4 keeps its hand-written id shader, faster for `down`): one shared activation row (gate/up) or one row per slot (down), quantized once.
        let qi = match ty {
            WType::Q4K => Some((0usize, m.div_ceil(4))),
            WType::Q6K => Some((1, m.div_ceil(4))),
            WType::IQ4XS => Some((2, m.div_ceil(16))),
            WType::IQ3S => Some((3, m.div_ceil(16))),
            WType::IQ3XXS => Some((4, m.div_ceil(16))),
            WType::IQ2XS => Some((5, m.div_ceil(16))),
            WType::Q8_0 => Some((6, m.div_ceil(4))),
            WType::Q5K => Some((7, m.div_ceil(4))),
            WType::Q2K => Some((8, m.div_ceil(4))),
            WType::Q3K => Some((9, m.div_ceil(4))),
            WType::IQ2XXS => Some((10, m.div_ceil(16))),
            WType::IQ2S => Some((11, m.div_ceil(16))),
            WType::IQ1S => Some((12, m.div_ceil(16))),
            WType::IQ1M => Some((13, m.div_ceil(16))),
            WType::IQ4NL => Some((14, m.div_ceil(16))),
            WType::MXFP4 => Some((15, m.div_ceil(4))),
            WType::Q2_0 => Some((16, m.div_ceil(4))),
            _ => None,
        };
        let k_ok = if matches!(ty, WType::Q8_0 | WType::IQ4NL | WType::MXFP4 | WType::Q2_0) {
            k.is_multiple_of(32)
        } else {
            k.is_multiple_of(256)
        };
        if let (Some((qi, gx_qi)), true) = (qi, qmv_int8_enabled() && count <= 32 && k_ok && (x_stride == 0 || x_stride == k)) {
            let per_slot = x_stride != 0;
            let rows = if per_slot { count } else { 1 };
            if let (true, Some(q_off)) = (off_u32(slice_bytes).is_multiple_of(4), self.quantize_q8(x, x_off, k, rows)) {
                let n = rows as u64 * k as u64;
                let pc = [
                    0,
                    off_u32(q_off / 8),
                    off_u32((q_off + n) / 16),
                    off_u32(y_off),
                    k,
                    m,
                    ty.row_bytes(k),
                    1,
                    slot_base,
                    off_u32(slice_bytes),
                    per_slot as u32,
                ];
                let mut saved = std::mem::take(&mut self.q8_cache);
                saved.retain(|e| e.0 != y.buf);
                let q8 = self.ctx.q8_scratch;
                self.dispatch_raw(
                    &self.ctx.pipelines.qmvqi[qi],
                    &[w.buf, q8, q8, y.buf, self.ctx.iq_buf, ids.buf],
                    bytemuck::cast_slice(&pc),
                    gx_qi,
                    count,
                    1,
                );
                self.q8_cache = saved;
                self.q8_cache_put((x.buf, x_off, k, rows, q_off));
                return;
            }
        }
        // Hand-written id shaders exist for Q4_K and NVFP4, where they beat the generic kernel.
        let classic = matches!(ty, WType::NVFP4 | WType::Q4K);
        if !classic || qmvm_beats_qmv(ty) {
            let p = &self.ctx.pipelines.qmvi[qmmt_index(ty)];
            self.dispatch_raw(
                p,
                &[w.buf, x.buf, y.buf, self.ctx.iq_buf, ids.buf],
                bytemuck::cast_slice(&pc),
                gx,
                count,
                1,
            );
            return;
        }
        match ty {
            WType::NVFP4 => self.dispatch_raw(
                &self.ctx.pipelines.qmv_nvfp4_id,
                &[w.buf, x.buf, y.buf, ids.buf],
                bytemuck::cast_slice(&pc),
                gx,
                count,
                1,
            ),
            WType::Q4K => self.dispatch_raw(
                &self.ctx.pipelines.qmv_q4_k_id,
                &[w.buf, x.buf, y.buf, ids.buf],
                bytemuck::cast_slice(&pc),
                gx,
                count,
                1,
            ),
            _ => panic!("qmv_id: unsupported type {ty:?}"),
        }
    }

    pub fn add_scaled_id(&mut self, a: &Buffer, a_off: u64, b: &Buffer, b_off: u64, weights: &Buffer, n: u32, slot: u32) {
        self.add_scaled_id_batch(a, a_off, b, b_off, weights, n, slot, 1, false);
    }

    #[allow(clippy::too_many_arguments)]
    /// Bucket `n_entries` MoE routing entries (ids[i] = expert of entry i) by expert into `list`
    /// (layout documented in moe_group.comp). `list` needs n_groups * (cap + 1) u32s.
    pub fn moe_group(&mut self, ids: &Buffer, list: &Buffer, n_entries: u32, n_groups: u32, cap: u32) {
        assert!(n_groups <= 512, "moe_group supports <= 512 experts");
        let pc = [n_entries, n_groups, cap];
        self.dispatch_raw(
            &self.ctx.pipelines.moe_group,
            &[ids.buf, list.buf],
            bytemuck::cast_slice(&pc),
            1,
            1,
            1,
        );
    }

    /// Maps one layer use's routed `ids` to slots of that layer's expert cache (LRU, see moe_cache_resolve.comp
    /// for the `state` layout, which needs `1 + n_expert + 2 * n_slots + 2` u32s) and lists the misses in `misses`
    /// (`1 + 2 * n_used` u32s).
    pub fn moe_cache_resolve(
        &mut self,
        ids: &Buffer,
        state: &Buffer,
        slot_ids: &Buffer,
        misses: &Buffer,
        n_used: u32,
        n_expert: u32,
        n_slots: u32,
    ) {
        self.moe_cache_resolve_at(ids, 0, state, slot_ids, misses, n_used, n_expert, n_slots);
    }

    /// `moe_cache_resolve` for the ids at `ids[id_off..id_off + n_used]`; their slots go to the same indices of `slot_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_cache_resolve_at(
        &mut self,
        ids: &Buffer,
        id_off: u32,
        state: &Buffer,
        slot_ids: &Buffer,
        misses: &Buffer,
        n_used: u32,
        n_expert: u32,
        n_slots: u32,
    ) {
        assert!((n_used as usize..=128).contains(&(n_slots as usize)) && n_used <= 128);
        let pc = [n_used, n_expert, n_slots, id_off];
        self.dispatch_raw(
            &self.ctx.pipelines.moe_cache_resolve,
            &[ids.buf, state.buf, slot_ids.buf, misses.buf],
            bytemuck::cast_slice(&pc),
            1,
            1,
            1,
        );
    }

    /// Copies the experts listed in `misses` from the full gate-up / down tensors (`src_*`, stacked by expert)
    /// into the cache buffers (`dst_*`, stacked by slot). `*_vec4` are the per-expert slice sizes in 16-byte units.
    pub fn moe_cache_fill(
        &mut self,
        misses: &Buffer,
        src_gu: &Buffer,
        dst_gu: &Buffer,
        src_dn: &Buffer,
        dst_dn: &Buffer,
        gu_vec4: u32,
        dn_vec4: u32,
        n_used: u32,
    ) {
        const CHUNKS: u32 = 32;
        let pc = [gu_vec4, dn_vec4, CHUNKS];
        let mut saved = std::mem::take(&mut self.q8_cache);
        saved.retain(|e| e.0 != dst_gu.buf && e.0 != dst_dn.buf);
        self.dispatch_raw(
            &self.ctx.pipelines.moe_cache_fill,
            &[misses.buf, src_gu.buf, dst_gu.buf, src_dn.buf, dst_dn.buf],
            bytemuck::cast_slice(&pc),
            n_used,
            CHUNKS,
            1,
        );
        self.q8_cache = saved;
    }

    /// Copies the experts for which `moe_group` listed a row in `list` from the gate-up and down tensors `src` to the same
    /// place in `dst`; `bytes`: the sizes of one expert, multiples of 16.
    pub fn moe_stage_listed(&mut self, list: &Buffer, src: [&Buffer; 2], dst: [&Buffer; 2], bytes: [u64; 2], n_expert: u32) {
        const CHUNKS: u32 = 32;
        assert!(bytes.iter().all(|b| b.is_multiple_of(16)));
        let pc = [off_u32(bytes[0] / 16), off_u32(bytes[1] / 16), CHUNKS];
        self.dispatch_raw(
            &self.ctx.pipelines.moe_stage_listed,
            &[list.buf, src[0].buf, dst[0].buf, src[1].buf, dst[1].buf],
            bytemuck::cast_slice(&pc),
            n_expert,
            CHUNKS,
            1,
        );
    }

    /// Grouped tiled matmul. For each group g (expert or head), multiplies weight slice
    /// `w_off + g * slice_bytes` ([m, k]) with the group's columns:
    /// - `list = Some(buf)`: columns are the entries moe_group wrote for g (at most `cols` = cap);
    /// - `list = None`: columns are entries `j * n_groups + g` for j < `cols`.
    ///
    /// Entry e reads X row `(e / x_div) * x_stride` (in floats from x_off) and writes Y row
    /// `e * m`. Returns false (nothing recorded) when the weight format has no tiled kernel.
    /// `x_rows`: number of X rows the entries address (max entry / x_div + 1), used to size the
    /// int8 quantization of X.
    pub fn qmm_grouped(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        slice_bytes: u64,
        x: &Buffer,
        x_off: u64,
        x_stride: u32,
        x_div: u32,
        x_rows: u32,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        n_groups: u32,
        list: Option<&Buffer>,
        cols: u32,
    ) -> bool {
        assert!(
            !k.is_multiple_of(32) || (ty.row_bytes(k) as u64 * m as u64 <= slice_bytes && w_off + slice_bytes * n_groups as u64 <= w.size),
            "{n_groups} groups of {k} x {m} {ty:?} weights do not fit their tensor: the model file's shapes and metadata disagree"
        );
        let i = qmmt_index(ty);
        if !k.is_multiple_of(32) {
            return false;
        }
        let use_list = list.is_some() as u32;
        let lbuf = list.map(|b| b.buf).unwrap_or(self.ctx.iq_buf);
        if let Some(qi) = self.mmq_prefill.then(|| qmmq_index(ty)).flatten() {
            if x_stride == k && w_off.is_multiple_of(4) && slice_bytes.is_multiple_of(4) {
                if let Some(q_off) = self.quantize_q8(x, x_off, k, x_rows) {
                    let n = x_rows as u64 * k as u64;
                    let pc = [
                        off_u32(w_off),
                        off_u32(q_off / 16),
                        off_u32((q_off + n) / 16),
                        off_u32(y_off),
                        k,
                        m,
                        ty.row_bytes(k),
                        x_div,
                        off_u32(slice_bytes),
                        n_groups,
                        cols,
                        use_list,
                        cols,
                    ];
                    let q8 = self.ctx.q8_scratch;
                    self.dispatch_raw(
                        &self.ctx.pipelines.qmmqg[qi],
                        &[w.buf, q8, q8, y.buf, self.ctx.iq_buf, lbuf],
                        bytemuck::cast_slice(&pc),
                        m.div_ceil(QMMT_BM),
                        n_groups,
                        cols.div_ceil(QMMQG_BN),
                    );
                    self.q8_cache_put((x.buf, x_off, k, x_rows, q_off));
                    return true;
                }
            }
        }
        let pc = [
            off_u32(w_off),
            off_u32(x_off),
            off_u32(y_off),
            k,
            m,
            ty.row_bytes(k),
            x_stride,
            x_div,
            off_u32(slice_bytes),
            n_groups,
            cols,
            use_list,
            cols,
        ];
        let p = &self.ctx.pipelines.qmmg[i];
        self.dispatch_raw(
            p,
            &[w.buf, x.buf, y.buf, self.ctx.iq_buf, lbuf],
            bytemuck::cast_slice(&pc),
            m.div_ceil(QMMT_BM),
            n_groups,
            cols.div_ceil(QMMG_BN),
        );
        true
    }

    /// `add_scaled_id_batch` for `batch` consecutive tokens (token t: a row t, b rows
    /// t*count.., weights slot_base + t*count..).
    pub fn add_scaled_id_tokens(
        &mut self,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        weights: &Buffer,
        n: u32,
        slot_base: u32,
        count: u32,
        overwrite: bool,
        batch: u32,
    ) {
        let pc = [off_u32(a_off), off_u32(b_off), n, slot_base, count, overwrite as u32];
        let (pipe, gx) = if n.is_multiple_of(4) && a_off.is_multiple_of(16) && b_off.is_multiple_of(16) {
            (&self.ctx.pipelines.add_scaled_id4, (n / 4).div_ceil(256))
        } else {
            (&self.ctx.pipelines.add_scaled_id, n.div_ceil(256))
        };
        self.dispatch_raw(pipe, &[a.buf, b.buf, weights.buf], bytemuck::cast_slice(&pc), gx, batch, 1);
    }

    pub fn add_scaled_id_batch(
        &mut self,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        weights: &Buffer,
        n: u32,
        slot_base: u32,
        count: u32,
        overwrite: bool,
    ) {
        let pc = [off_u32(a_off), off_u32(b_off), n, slot_base, count, overwrite as u32];
        let (pipe, gx) = if n.is_multiple_of(4) && a_off.is_multiple_of(16) && b_off.is_multiple_of(16) {
            (&self.ctx.pipelines.add_scaled_id4, (n / 4).div_ceil(256))
        } else {
            (&self.ctx.pipelines.add_scaled_id, n.div_ceil(256))
        };
        self.dispatch_raw(pipe, &[a.buf, b.buf, weights.buf], bytemuck::cast_slice(&pc), gx, 1, 1);
    }

    pub fn qmv_nvfp4_id(
        &mut self,
        w: &Buffer,
        ids: &Buffer,
        slot: u32,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        slice_bytes: u64,
    ) {
        self.qmv_id_batch(WType::NVFP4, w, ids, slot, 1, x, x_off, 0, y, y_off, k, m, slice_bytes);
    }

    pub fn situ_id(&mut self, gu: &Buffer, out: &Buffer, ids: &Buffer, scales: &Buffer, n_ff: u32, slot: u32, beta: f32, lin_beta: f32) {
        self.situ_id_batch(gu, out, ids, scales, n_ff, slot, 1, beta, lin_beta);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn situ_id_batch(
        &mut self,
        gu: &Buffer,
        out: &Buffer,
        ids: &Buffer,
        scales: &Buffer,
        n_ff: u32,
        slot_base: u32,
        count: u32,
        beta: f32,
        lin_beta: f32,
    ) {
        let pc = [n_ff, slot_base, beta.to_bits(), lin_beta.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.situ_id,
            &[gu.buf, out.buf, ids.buf, scales.buf],
            bytemuck::cast_slice(&pc),
            n_ff.div_ceil(256),
            count,
            1,
        );
    }

    pub fn add_scaled_exp_id(&mut self, a: &Buffer, b: &Buffer, weights: &Buffer, ids: &Buffer, dn_scales: &Buffer, n: u32, slot: u32) {
        self.add_scaled_exp_id_batch(a, b, weights, ids, dn_scales, n, slot, 1, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_scaled_exp_id_batch(
        &mut self,
        a: &Buffer,
        b: &Buffer,
        weights: &Buffer,
        ids: &Buffer,
        dn_scales: &Buffer,
        n: u32,
        slot_base: u32,
        count: u32,
        overwrite: bool,
    ) {
        self.add_scaled_exp_id_tokens(a, b, weights, ids, dn_scales, n, slot_base, count, overwrite, 1);
    }
    /// Token-batched `add_scaled_exp_id_batch`: token t accumulates into a row t from b rows
    /// t*count.. with weights/ids at slot_base + t*count..
    pub fn add_scaled_exp_id_tokens(
        &mut self,
        a: &Buffer,
        b: &Buffer,
        weights: &Buffer,
        ids: &Buffer,
        dn_scales: &Buffer,
        n: u32,
        slot_base: u32,
        count: u32,
        overwrite: bool,
        batch: u32,
    ) {
        let pc = [n, slot_base, count, overwrite as u32];
        self.dispatch_raw(
            &self.ctx.pipelines.add_scaled_exp_id,
            &[a.buf, b.buf, weights.buf, ids.buf, dn_scales.buf],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            batch,
            1,
        );
    }
}
