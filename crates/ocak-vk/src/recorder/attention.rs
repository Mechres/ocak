//! Attention kernels: paged / split-K / flash prefill, SWA, MLA and Inkling attention, KV writes.
use crate::*;

impl<'a> Recorder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn(
        &mut self,
        q_lat: &Buffer,
        q_full: &Buffer,
        kv_cache: &Buffer,
        out: &Buffer,
        nh: u32,
        key_dim: u32,
        nope: u32,
        n_rot: u32,
        latent: u32,
        pos: u32,
        kv_layer_off: u32,
        kq_scale: f32,
    ) {
        self.mla_attn_batch(
            q_lat,
            q_full,
            kv_cache,
            out,
            nh,
            key_dim,
            nope,
            n_rot,
            latent,
            pos,
            kv_layer_off,
            kq_scale,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn_batch(
        &mut self,
        q_lat: &Buffer,
        q_full: &Buffer,
        kv_cache: &Buffer,
        out: &Buffer,
        nh: u32,
        key_dim: u32,
        nope: u32,
        n_rot: u32,
        latent: u32,
        pos: u32,
        kv_layer_off: u32,
        kq_scale: f32,
        batch: u32,
    ) {
        assert!(latent <= 512 && n_rot <= 128, "mla_attn supports latent <= 512, n_rot <= 128");
        if self.flash_attn && batch >= 16 && latent == 512 && n_rot == 64 && nh.is_multiple_of(32) {
            // Prefill: flash-style tiles (32 heads of one token share each staged key tile).
            let pc = [key_dim, nope, pos, kv_layer_off, kq_scale.to_bits(), batch];
            let p = self
                .ctx
                .pipelines
                .mla_attn_prefill_f2
                .as_ref()
                .unwrap_or(&self.ctx.pipelines.mla_attn_prefill);
            self.dispatch_raw(
                p,
                &[q_lat.buf, q_full.buf, kv_cache.buf, out.buf],
                bytemuck::cast_slice(&pc),
                nh / 32,
                batch.div_ceil(MLA_PREFILL_TOKS),
                1,
            );
            return;
        }
        let max_nt = pos + batch; // longest context in the batch (token b attends pos + b + 1)
                                  // Smaller chunks for short contexts keep enough workgroups in flight (each covers 8 heads).
        let mla_chunk: u32 = if max_nt <= 1024 { 16 } else { 64 };
        let scratch = self.ctx.attn_scratch;
        let gx = nh.div_ceil(8);
        if max_nt <= mla_chunk {
            let pc = [key_dim, nope, n_rot, latent, pos, kv_layer_off, kq_scale.to_bits(), max_nt, 0, nh];
            self.dispatch_raw(
                &self.ctx.pipelines.mla_attn,
                &[q_lat.buf, q_full.buf, kv_cache.buf, out.buf, scratch],
                bytemuck::cast_slice(&pc),
                gx,
                batch,
                1,
            );
            return;
        }
        // Split-K over context chunks (each workgroup: 8 heads x one chunk), then merge per (token, head).
        let per_split = nh as u64 * batch as u64 * (latent as u64 + 2) * 4;
        let mut n_splits = max_nt.div_ceil(mla_chunk);
        while n_splits > 1 && per_split * n_splits as u64 > self.ctx.attn_scratch_bytes {
            n_splits = n_splits.div_ceil(2);
        }
        if n_splits <= 1 {
            // Large batch: (heads/8 x batch) workgroups already fill the GPU, and a single split
            // writes normalized output directly (the merge pass would read unwritten scratch).
            let pc = [key_dim, nope, n_rot, latent, pos, kv_layer_off, kq_scale.to_bits(), max_nt, 0, nh];
            self.dispatch_raw(
                &self.ctx.pipelines.mla_attn,
                &[q_lat.buf, q_full.buf, kv_cache.buf, out.buf, scratch],
                bytemuck::cast_slice(&pc),
                gx,
                batch,
                1,
            );
            return;
        }
        let chunk = max_nt.div_ceil(n_splits);
        let bytes = per_split * n_splits as u64;
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            self.barrier();
            self.scratch_cursor = 0;
        }
        let scratch_off = off_u32(self.scratch_cursor / 4);
        self.scratch_cursor += bytes;
        let pc = [
            key_dim,
            nope,
            n_rot,
            latent,
            pos,
            kv_layer_off,
            kq_scale.to_bits(),
            chunk,
            scratch_off,
            nh,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.mla_attn,
            &[q_lat.buf, q_full.buf, kv_cache.buf, out.buf, scratch],
            bytemuck::cast_slice(&pc),
            gx,
            batch,
            n_splits,
        );
        self.dep_barrier();
        assert!(n_splits <= 1024, "attention_merge supports <= 1024 splits");
        let pc2 = [scratch_off, 0, latent, n_splits, 0];
        self.dispatch_raw(
            &self.ctx.pipelines.attention_merge,
            &[scratch, out.buf, out.buf],
            bytemuck::cast_slice(&pc2),
            nh * batch,
            latent.div_ceil(128),
            1,
        );
    }

    /// Whether `mla_mha_prefill` is available (see `VkContext::has_mla_mha_prefill`).
    pub fn has_mla_mha_prefill(&self) -> bool {
        self.ctx.has_mla_mha_prefill()
    }

    /// Latent part of MLA cache rows `k_lo .. k_lo + n` (latent 512, rope 64, f16) as f32 rows of 512 in `out`.
    pub fn mla_unpack_latent(&mut self, kv_cache: &Buffer, kv_layer_off: u32, k_lo: u32, n: u32, out: &Buffer) {
        if n == 0 {
            return;
        }
        let pc = [kv_layer_off, k_lo];
        self.dispatch_raw(
            &self.ctx.pipelines.mla_unpack_latent,
            &[kv_cache.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n,
            1,
            1,
        );
    }

    /// Unabsorbed MLA prefill attention (mla_mha_prefill.comp; latent 512, rope 64, nope = value = 128) of `batch`
    /// queries at `pos ..` over keys `k_lo .. k_lo + k_n`, whose per-head K nope / V rows (n_heads * 128 f32 each,
    /// from key `k_lo`) are in `k_dec` / `v_dec`. `first`: no earlier range to resume; `last`: write normalized output.
    /// Between ranges, `out` holds unnormalized sums and `ml` (n_heads * batch * 2 floats) the running max and sum.
    pub fn mla_mha_prefill(
        &mut self,
        q_full: &Buffer,
        kv_cache: &Buffer,
        k_dec: &Buffer,
        v_dec: &Buffer,
        out: &Buffer,
        ml: &Buffer,
        nh: u32,
        kv_layer_off: u32,
        pos: u32,
        batch: u32,
        k_lo: u32,
        k_n: u32,
        first: bool,
        last: bool,
        kq_scale: f32,
    ) {
        let (p, rows) = self
            .ctx
            .pipelines
            .mla_mha_prefill
            .as_ref()
            .expect("mla_mha_prefill is not available");
        let flags = u32::from(first) | (u32::from(last) << 1);
        let pc = [kv_layer_off, pos, batch, k_lo, k_n, flags, kq_scale.to_bits()];
        self.dispatch_raw(
            p,
            &[q_full.buf, kv_cache.buf, k_dec.buf, v_dec.buf, out.buf, ml.buf],
            bytemuck::cast_slice(&pc),
            nh,
            batch.div_ceil(*rows),
            1,
        );
    }

    /// Unabsorbed MLA prefill attention for nope = 192, value = 256 (GLM-4.7-Flash / DeepSeek2).
    pub fn mla_mha_prefill_256(
        &mut self,
        q_full: &Buffer,
        kv_cache: &Buffer,
        k_dec: &Buffer,
        v_dec: &Buffer,
        out: &Buffer,
        ml: &Buffer,
        nh: u32,
        kv_layer_off: u32,
        pos: u32,
        batch: u32,
        k_lo: u32,
        k_n: u32,
        first: bool,
        last: bool,
        kq_scale: f32,
    ) {
        let (p, rows) = self
            .ctx
            .pipelines
            .mla_mha_prefill_256
            .as_ref()
            .expect("mla_mha_prefill_256 is not available");
        let flags = u32::from(first) | (u32::from(last) << 1);
        let pc = [kv_layer_off, pos, batch, k_lo, k_n, flags, kq_scale.to_bits()];
        self.dispatch_raw(
            p,
            &[q_full.buf, kv_cache.buf, k_dec.buf, v_dec.buf, out.buf, ml.buf],
            bytemuck::cast_slice(&pc),
            nh,
            batch.div_ceil(*rows),
            1,
        );
    }

    pub fn inkling_mix(
        &mut self,
        blocks: &Buffer,
        cur: &Buffer,
        query: &Buffer,
        out: &Buffer,
        ne: u32,
        blk_start: u32,
        n_blk: u32,
        n_q: u32,
    ) {
        self.inkling_mix_batch(blocks, cur, query, out, ne, blk_start, n_blk, n_q, ne, ne, 1);
    }
    /// Token-batched depth mix: token t's rows sit at t*ne in `cur`, block b at b*blk_stride + t*ne,
    /// and query q's output at q*out_q_stride + t*ne.
    pub fn inkling_mix_batch(
        &mut self,
        blocks: &Buffer,
        cur: &Buffer,
        query: &Buffer,
        out: &Buffer,
        ne: u32,
        blk_start: u32,
        n_blk: u32,
        n_q: u32,
        blk_stride: u32,
        out_q_stride: u32,
        batch: u32,
    ) {
        let pc = [ne, blk_start, n_blk, n_q, blk_stride, ne, out_q_stride];
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_mix,
            &[blocks.buf, cur.buf, query.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_q,
            batch,
            1,
        );
    }

    pub fn inkling_ctrl(&mut self, cur: &Buffer, cur_off: u64, msg: &Buffer, msg_off: u64, gf: &Buffer, gf_off: u64, ne: u32) {
        let pc = [off_u32(cur_off), off_u32(msg_off), off_u32(gf_off), ne];
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_ctrl,
            &[cur.buf, msg.buf, gf.buf],
            bytemuck::cast_slice(&pc),
            ne.div_ceil(256),
            1,
            1,
        );
    }

    pub fn inkling_conv(
        &mut self,
        inp: &Buffer,
        inp_off: u64,
        wt: &Buffer,
        dy: &Buffer,
        dy_off: u64,
        hist: &Buffer,
        hist_off: u64,
        out: &Buffer,
        out_off: u64,
        n_ch: u32,
        n_conv: u32,
        has_dyn: bool,
        head_ch: u32,
    ) {
        self.inkling_conv_batch(
            inp, inp_off, n_ch, wt, dy, dy_off, 0, hist, hist_off, out, out_off, n_ch, n_ch, n_conv, has_dyn, head_ch, 1,
        );
    }
    /// Short convolution over `n_tok` consecutive tokens (rows inp_stride / dy_stride / out_stride
    /// apart), updating the history once at the end.
    pub fn inkling_conv_batch(
        &mut self,
        inp: &Buffer,
        inp_off: u64,
        inp_stride: u32,
        wt: &Buffer,
        dy: &Buffer,
        dy_off: u64,
        dy_stride: u32,
        hist: &Buffer,
        hist_off: u64,
        out: &Buffer,
        out_off: u64,
        out_stride: u32,
        n_ch: u32,
        n_conv: u32,
        has_dyn: bool,
        head_ch: u32,
        n_tok: u32,
    ) {
        assert!(n_conv <= 9, "inkling_conv supports n_conv <= 9");
        let pc = [
            off_u32(inp_off),
            off_u32(dy_off),
            off_u32(hist_off),
            off_u32(out_off),
            n_ch,
            n_conv,
            has_dyn as u32,
            head_ch,
            n_tok,
            inp_stride,
            dy_stride,
            out_stride,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_conv,
            &[inp.buf, wt.buf, dy.buf, hist.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_ch.div_ceil(32),
            1,
            1,
        );
    }

    /// Batched Inkling prefill pass 1: clip/normalize and store K/V for tokens pos..pos+n_tok.
    pub fn inkling_kv_store(
        &mut self,
        k: &Buffer,
        k_off: u64,
        v: &Buffer,
        v_off: u64,
        k_cache: &Buffer,
        v_cache: &Buffer,
        kv_dim: u32,
        n_head_kv: u32,
        hd: u32,
        is_swa: bool,
        cap: u32,
        pos: u32,
        kv_slot_off: u32,
        qk_clip: f32,
        eps: f32,
        n_tok: u32,
    ) {
        let pc = [
            off_u32(k_off),
            off_u32(v_off),
            kv_dim,
            n_head_kv,
            hd,
            is_swa as u32,
            cap,
            pos,
            kv_slot_off,
            qk_clip.to_bits(),
            eps.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_kv_store,
            &[k.buf, v.buf, k_cache.buf, v_cache.buf],
            bytemuck::cast_slice(&pc),
            n_head_kv,
            n_tok,
            1,
        );
    }

    /// Batched Inkling prefill pass 2: attention for query tokens pos..pos+n_tok (K/V already
    /// stored). `q/r/s/g` are (offset, row stride) pairs in floats; output rows are n_head*hd.
    pub fn inkling_attn_batch(
        &mut self,
        q: &Buffer,
        r: &Buffer,
        sinks: &Buffer,
        gate: &Buffer,
        q_clip: &Buffer,
        r_clip: &Buffer,
        r_bias: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        qs: (u32, u32),
        rs: (u32, u32),
        ss: (u32, u32),
        gs: (u32, u32),
        n_head: u32,
        n_head_kv: u32,
        hd: u32,
        n_rel: u32,
        n_extent: u32,
        n_swa: u32,
        is_swa: bool,
        cap: u32,
        pos: u32,
        kv_slot_off: u32,
        qk_clip: f32,
        rel_clip: f32,
        log_alpha: f32,
        log_floor: f32,
        n_tok: u32,
    ) {
        // Flash-style kernel: head_dim 128, n_rel <= 16, and 64 / group query tokens per tile
        // small enough that the staged relative-bias rows cover the tile (group >= 2).
        let group = n_head / n_head_kv.max(1);
        if self.flash_attn && hd == 128 && n_rel <= 16 && n_head.is_multiple_of(n_head_kv) && (2..=64).contains(&group) {
            let pc = [
                qs.0,
                qs.1,
                rs.0,
                rs.1,
                ss.0,
                ss.1,
                gs.0,
                gs.1,
                n_head,
                n_head_kv,
                hd,
                n_rel,
                n_extent,
                n_swa,
                is_swa as u32,
                cap,
                pos,
                kv_slot_off,
                qk_clip.to_bits(),
                rel_clip.to_bits(),
                log_alpha.to_bits(),
                log_floor.to_bits(),
                n_tok,
            ];
            let p = self
                .ctx
                .pipelines
                .inkling_attn_prefill_f2
                .as_ref()
                .unwrap_or(&self.ctx.pipelines.inkling_attn_prefill);
            self.dispatch_raw(
                p,
                &[
                    q.buf,
                    r.buf,
                    sinks.buf,
                    gate.buf,
                    q_clip.buf,
                    r_clip.buf,
                    r_bias.buf,
                    k_cache.buf,
                    v_cache.buf,
                    out.buf,
                ],
                bytemuck::cast_slice(&pc),
                n_head_kv,
                n_tok.div_ceil(64 / group),
                1,
            );
            return;
        }
        let pc = [
            qs.0,
            qs.1,
            rs.0,
            rs.1,
            ss.0,
            ss.1,
            gs.0,
            gs.1,
            n_head,
            n_head_kv,
            hd,
            n_rel,
            n_extent,
            n_swa,
            is_swa as u32,
            cap,
            pos,
            kv_slot_off,
            qk_clip.to_bits(),
            rel_clip.to_bits(),
            log_alpha.to_bits(),
            log_floor.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_attn_batch,
            &[
                q.buf,
                r.buf,
                sinks.buf,
                gate.buf,
                q_clip.buf,
                r_clip.buf,
                r_bias.buf,
                k_cache.buf,
                v_cache.buf,
                out.buf,
            ],
            bytemuck::cast_slice(&pc),
            n_head,
            n_tok,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling_attn(
        &mut self,
        q: &Buffer,
        k_cur: &Buffer,
        v_cur: &Buffer,
        r: &Buffer,
        sinks: &Buffer,
        gate: &Buffer,
        q_clip: &Buffer,
        r_clip: &Buffer,
        r_bias: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        q_off: u32,
        r_off: u32,
        s_off: u32,
        g_off: u32,
        n_head: u32,
        n_head_kv: u32,
        hd: u32,
        n_rel: u32,
        n_extent: u32,
        n_swa: u32,
        is_swa: bool,
        cap: u32,
        pos: u32,
        kv_slot_off: u32,
        qk_clip: f32,
        rel_clip: f32,
        tau: f32,
        eps: f32,
    ) {
        // Split-K path: store K/V (inkling_kv_store), partial attention per (kv head, key range)
        // for all query heads of the group, merge with sink + gate. The single-kernel version
        // below runs one workgroup per head over the whole context (decode halved at 5.7k tokens).
        let group = n_head / n_head_kv.max(1);
        if hd == 128 && n_rel <= 16 && n_head.is_multiple_of(n_head_kv) && (1..=4).contains(&group) {
            let t_start = if is_swa && pos + 1 > n_swa { pos + 1 - n_swa } else { 0 };
            let t_len = pos + 1 - t_start;
            let splits = t_len.div_ceil(256).clamp(1, 32);
            let chunk = t_len.div_ceil(splits);
            let splits = t_len.div_ceil(chunk);
            let part_floats = (splits * n_head * (hd + 2)) as u64;
            if part_floats * 4 <= self.ctx.attn_scratch_bytes {
                let bytes = part_floats * 4;
                if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                    self.barrier();
                    self.scratch_cursor = 0;
                }
                let part_off = off_u32(self.scratch_cursor / 4);
                self.scratch_cursor += bytes;
                let scratch = self.ctx.attn_scratch;
                self.inkling_kv_store(
                    k_cur,
                    0,
                    v_cur,
                    0,
                    k_cache,
                    v_cache,
                    n_head_kv * hd,
                    n_head_kv,
                    hd,
                    is_swa,
                    cap,
                    pos,
                    kv_slot_off,
                    qk_clip,
                    eps,
                    1,
                );
                self.dep_barrier();
                let pc = [
                    q_off,
                    r_off,
                    s_off,
                    n_head,
                    n_head_kv,
                    n_rel,
                    n_extent,
                    is_swa as u32,
                    cap,
                    pos,
                    kv_slot_off,
                    qk_clip.to_bits(),
                    rel_clip.to_bits(),
                    tau.to_bits(),
                    t_start,
                    chunk,
                    part_off,
                ];
                self.dispatch_raw(
                    &self.ctx.pipelines.inkling_attn_split,
                    &[
                        q.buf,
                        r.buf,
                        sinks.buf,
                        q_clip.buf,
                        r_clip.buf,
                        r_bias.buf,
                        k_cache.buf,
                        v_cache.buf,
                        scratch,
                    ],
                    bytemuck::cast_slice(&pc),
                    n_head_kv,
                    splits,
                    1,
                );
                self.dep_barrier();
                let pcm = [g_off, n_head, splits, part_off];
                self.dispatch_raw(
                    &self.ctx.pipelines.inkling_attn_merge,
                    &[scratch, gate.buf, out.buf],
                    bytemuck::cast_slice(&pcm),
                    n_head,
                    1,
                    1,
                );
                return;
            }
        }
        let pc = [
            q_off,
            r_off,
            s_off,
            g_off,
            n_head,
            n_head_kv,
            hd,
            n_rel,
            n_extent,
            n_swa,
            is_swa as u32,
            cap,
            pos,
            kv_slot_off,
            qk_clip.to_bits(),
            rel_clip.to_bits(),
            tau.to_bits(),
            eps.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_attn,
            &[
                q.buf,
                k_cur.buf,
                v_cur.buf,
                r.buf,
                sinks.buf,
                gate.buf,
                q_clip.buf,
                r_clip.buf,
                r_bias.buf,
                k_cache.buf,
                v_cache.buf,
                out.buf,
            ],
            bytemuck::cast_slice(&pc),
            n_head,
            1,
            1,
        );
    }

    pub fn kv_write(
        &mut self,
        k: &Buffer,
        k_off: u64,
        v: &Buffer,
        v_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        pos: u32,
        kv_dim: u32,
        head_dim: u32,
    ) {
        self.kv_write_batch(k, k_off, v, v_off, kv, layer_kv_off, page_table, pt_off, pos, kv_dim, head_dim, 1);
    }
    /// Write K/V rows for tokens pos..pos+batch (rows of kv_dim = n_kv_heads * head_dim floats)
    /// into the paged cache.
    pub fn kv_write_batch(
        &mut self,
        k: &Buffer,
        k_off: u64,
        v: &Buffer,
        v_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        pos: u32,
        kv_dim: u32,
        head_dim: u32,
        batch: u32,
    ) {
        assert!(
            head_dim > 0 && kv_dim.is_multiple_of(head_dim),
            "kv_dim {kv_dim} is not a multiple of head_dim {head_dim}"
        );
        let hk = kv_hadamard_k_bs(head_dim);
        let hv = kv_hadamard_v_bs(head_dim);
        if let Some(bs) = hk {
            self.hadamard(k, k_off, None, k, k_off, kv_dim, bs, batch, false, None);
        }
        if let Some(bs) = hv {
            self.hadamard(v, v_off, None, v, v_off, kv_dim, bs, batch, false, None);
        }
        if hk.is_some() || hv.is_some() {
            self.dep_barrier();
        }
        let pc = [
            off_u32(k_off),
            off_u32(v_off),
            off_u32(layer_kv_off),
            off_u32(pt_off),
            pos,
            kv_dim,
            head_dim,
        ];
        // One invocation per 32-value block (K and V both), padded per head.
        let n_blocks = (kv_dim / head_dim) * head_dim.div_ceil(32);
        self.dispatch_raw(
            &self.ctx.pipelines.kv_write,
            &[k.buf, v.buf, kv.buf, page_table.buf],
            bytemuck::cast_slice(&pc),
            n_blocks.div_ceil(256),
            batch,
            1,
        );
    }

    /// Sets the attention-logit soft-cap for the attention dispatches recorded from now on (0 = none).
    pub fn set_attn_softcap(&mut self, cap: f32) {
        self.attn_softcap = cap;
    }

    /// Keys at positions below `end` become visible to every query of the attention dispatches recorded from now
    /// on, also ahead of the query (a bidirectional image block ending at `end`); 0 restores causal attention.
    /// Implemented by the plain and flash-prefill kernels; the split-K decode path ignores it (an image block is
    /// always prefilled as one batch of at least 16 tokens).
    pub fn set_attn_vis_end(&mut self, end: u32) {
        self.attn_vis_end = end;
    }

    pub fn set_attn_sinks(&mut self, sinks: Option<&Buffer>) {
        self.attn_sinks = sinks.map(|b| b.buf);
    }

    pub fn attention(
        &mut self,
        q: &Buffer,
        q_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        out: &Buffer,
        out_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos: u32,
    ) {
        self.attention_swa(
            q,
            q_off,
            kv,
            layer_kv_off,
            page_table,
            pt_off,
            out,
            out_off,
            n_heads,
            n_kv_heads,
            head_dim,
            pos,
            0,
        );
    }
    /// Qwen4 sparse attention over the Q8 paged KV cache for `batch` tokens at `pos0..`: each (head, token) attends the
    /// blocks listed in `ids`/`cnt` (from `idx_topk`) plus its own incomplete block.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse(
        &mut self,
        q: &Buffer,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        out: &Buffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        batch: u32,
    ) {
        assert_eq!(head_dim, 256, "attn_sparse is written for 256-wide heads");
        assert_eq!(n_heads / n_kv_heads, 8, "attn_sparse is written for 8 query heads per KV head");
        // Decode-sized batches would run only `n_kv_heads * batch` workgroups, each walking the whole context:
        // split the positions over several workgroups and merge their partial softmax states.
        let stride = head_dim + 2;
        // 16 splits for decode-sized batches, unless their partials would not fit the context's scratch.
        let split_bytes = batch as u64 * n_heads as u64 * 16 * stride as u64 * 4;
        let n_splits: u32 = if batch <= 4 && split_bytes <= self.ctx.attn_scratch_bytes {
            16
        } else {
            1
        };
        let scratch = self.ctx.attn_scratch;
        let mut scratch_off = 0u32;
        if n_splits > 1 {
            let bytes = batch as u64 * n_heads as u64 * n_splits as u64 * stride as u64 * 4;
            if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                self.barrier();
                self.scratch_cursor = 0;
            }
            scratch_off = off_u32(self.scratch_cursor / 4);
            self.scratch_cursor += bytes;
        }
        let pc = [
            off_u32(layer_kv_off),
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            kpool,
            top,
            scale.to_bits(),
            n_splits,
            scratch_off,
        ];
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, 0, None, q, 0, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        self.dispatch_raw(
            &self.ctx.pipelines.attn_sparse,
            &[q.buf, kv.buf, page_table.buf, ids.buf, cnt.buf, out.buf, scratch],
            bytemuck::cast_slice(&pc),
            n_kv_heads,
            batch,
            n_splits,
        );
        if n_splits > 1 {
            self.dep_barrier();
            for t in 0..batch {
                let pc2 = [
                    scratch_off + t * n_heads * n_splits * stride,
                    t * n_heads * head_dim,
                    head_dim,
                    n_splits,
                    0,
                ];
                self.dispatch_raw(
                    &self.ctx.pipelines.attention_merge,
                    &[scratch, out.buf, out.buf],
                    bytemuck::cast_slice(&pc2),
                    n_heads,
                    head_dim.div_ceil(128),
                    1,
                );
            }
        }
        if let Some(bs) = kv_hadamard_v_bs(head_dim) {
            self.dep_barrier();
            self.hadamard(out, 0, None, out, 0, n_heads * head_dim, bs, batch, true, None);
        }
    }

    /// Whether `attention_prefill` has a flash kernel for this shape above head_dim 256 (the 512-wide build).
    pub fn prefill_flash_wide(&self, n_heads: u32, n_kv_heads: u32, head_dim: u32) -> bool {
        let group = n_heads / n_kv_heads.max(1);
        head_dim > 256
            && head_dim <= 512
            && head_dim.is_multiple_of(2)
            && n_heads.is_multiple_of(n_kv_heads.max(1))
            && group != 0
            && self.prefill_build(head_dim, group, u32::MAX).is_some()
    }

    /// The `attention_prefill` build for this head size and heads per KV head, with its query rows per workgroup: the
    /// register-resident one made for exactly this head_dim (and for `n_keys` tokens of context), else a shared-memory one.
    fn prefill_build(&self, head_dim: u32, group: u32, n_keys: u32) -> Option<(&'a PipelineBundle, u32)> {
        let p = &self.ctx.pipelines;
        if head_dim > 256 && !attn_prefill_512_enabled() {
            return None;
        }
        let fits = |b: &&'a (u32, PipelineBundle, u32)| b.0 == head_dim && group <= b.2;
        let short = p
            .attention_prefill_short
            .iter()
            .find(fits)
            .filter(|_| n_keys <= crate::pipelines::PREFILL_SHORT_KEYS);
        let reg = short.or_else(|| p.attention_prefill_q.iter().find(fits));
        if let Some((_, pipe, rows)) = reg {
            return Some((pipe, *rows));
        }
        let (pipe, rows) = match head_dim {
            0..=128 => (p.attention_prefill_128_f2.as_ref().unwrap_or(&p.attention_prefill_128), 64),
            129..=256 => match &p.attention_prefill_256_f2 {
                Some(f2) => (f2, 64),
                None => (&p.attention_prefill_256, p.attention_prefill_256_rows),
            },
            257..=512 => (p.attention_prefill_512.as_ref()?, 32),
            _ => return None,
        };
        (group <= rows).then_some((pipe, rows))
    }

    /// Flash-style causal prefill attention (attention_prefill.comp) for queries at pos..pos+batch:
    /// each workgroup stages K/V tiles once for group * (rows / group) query rows of one KV head.
    /// Falls back to `attention_batch` when head_dim > 512, the GQA group exceeds the row count (`prefill_build`) or
    /// no build fits the device's shared memory.
    pub fn attention_prefill(
        &mut self,
        q: &Buffer,
        q_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        out: &Buffer,
        out_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos: u32,
        sliding_window: u32,
        batch: u32,
    ) {
        let group = n_heads / n_kv_heads.max(1);
        let shape_ok = group != 0 && n_heads.is_multiple_of(n_kv_heads) && head_dim.is_multiple_of(2);
        let build = if shape_ok {
            self.prefill_build(head_dim, group, pos + batch)
        } else {
            None
        };
        let Some((pipe, rows)) = build else {
            self.attention_batch(
                q,
                q_off,
                kv,
                layer_kv_off,
                page_table,
                pt_off,
                out,
                out_off,
                n_heads,
                n_kv_heads,
                head_dim,
                pos,
                sliding_window,
                batch,
            );
            return;
        };
        let has_sinks = self.attn_sinks.is_some() as u32;
        let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
        let pc = [
            off_u32(q_off),
            off_u32(layer_kv_off),
            off_u32(pt_off),
            off_u32(out_off),
            n_heads,
            n_kv_heads,
            head_dim,
            pos,
            sliding_window,
            batch,
            self.attn_vis_end,
            self.attn_softcap.to_bits(),
            has_sinks,
        ];
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        self.dispatch_raw(
            pipe,
            &[q.buf, kv.buf, page_table.buf, out.buf, sinks_buf],
            bytemuck::cast_slice(&pc),
            n_kv_heads,
            batch.div_ceil(rows / group),
            1,
        );
        if let Some(bs) = kv_hadamard_v_bs(head_dim) {
            self.dep_barrier();
            self.hadamard(out, out_off, None, out, out_off, n_heads * head_dim, bs, batch, true, None);
        }
    }

    /// Causal prefill attention for queries at pos..pos+batch in one single-pass dispatch.
    /// q/out rows are n_heads*head_dim floats; K/V for all those positions must already be written.
    pub fn attention_batch(
        &mut self,
        q: &Buffer,
        q_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        out: &Buffer,
        out_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos: u32,
        sliding_window: u32,
        batch: u32,
    ) {
        let has_sinks = self.attn_sinks.is_some() as u32;
        let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
        let pc = [
            off_u32(q_off),
            off_u32(layer_kv_off),
            off_u32(pt_off),
            off_u32(out_off),
            n_heads,
            n_kv_heads,
            head_dim,
            pos,
            sliding_window,
            self.attn_softcap.to_bits(),
            self.attn_vis_end,
            has_sinks,
        ];
        assert!(head_dim <= 512, "attention_batch supports head_dim <= 512");
        let pipeline = if head_dim > 256 {
            &self.ctx.pipelines.attention_wide
        } else {
            &self.ctx.pipelines.attention
        };
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        self.dispatch_raw(
            pipeline,
            &[q.buf, kv.buf, page_table.buf, out.buf, sinks_buf],
            bytemuck::cast_slice(&pc),
            n_heads,
            batch,
            1,
        );
        if let Some(bs) = kv_hadamard_v_bs(head_dim) {
            self.dep_barrier();
            self.hadamard(out, out_off, None, out, out_off, n_heads * head_dim, bs, batch, true, None);
        }
    }
    /// Plain (non-split) attention for head widths up to 512 over the paged Q8 cache, `batch` query tokens at
    /// positions `pos0..` (one workgroup per head and token). Used for Gemma 4's global layers.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_wide(
        &mut self,
        q: &Buffer,
        q_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        out: &Buffer,
        out_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        sliding_window: u32,
        batch: u32,
    ) {
        assert!(head_dim <= 512, "attention_wide supports head_dim <= 512");
        let has_sinks = self.attn_sinks.is_some() as u32;
        let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
        let pc = [
            off_u32(q_off),
            off_u32(layer_kv_off),
            off_u32(pt_off),
            off_u32(out_off),
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            sliding_window,
            self.attn_softcap.to_bits(),
            self.attn_vis_end,
            has_sinks,
        ];
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        self.dispatch_raw(
            &self.ctx.pipelines.attention_wide,
            &[q.buf, kv.buf, page_table.buf, out.buf, sinks_buf],
            bytemuck::cast_slice(&pc),
            n_heads,
            batch,
            1,
        );
        if let Some(bs) = kv_hadamard_v_bs(head_dim) {
            self.dep_barrier();
            self.hadamard(out, out_off, None, out, out_off, n_heads * head_dim, bs, batch, true, None);
        }
    }

    pub fn attention_swa(
        &mut self,
        q: &Buffer,
        q_off: u64,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        pt_off: u64,
        out: &Buffer,
        out_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos: u32,
        sliding_window: u32,
    ) {
        let t_start = if sliding_window > 0 && pos >= sliding_window {
            pos + 1 - sliding_window
        } else {
            0
        };
        let n_t = pos + 1 - t_start;
        // Split-K partials must fit the context's scratch (8 MiB on a light context): otherwise run unsplit. The chunk
        // is the one the split below uses (GQA grows it with the context).
        let group = n_heads / n_kv_heads.max(1);
        let gqa = attn_gqa_enabled() && group >= 2 && n_heads.is_multiple_of(n_kv_heads) && head_dim <= 512 && head_dim.is_multiple_of(2);
        let chunk = if gqa { attn_gqa_chunk(n_t) } else { attn_split_chunk(n_t) };
        let max_split_bytes = n_heads as u64 * n_t.div_ceil(chunk) as u64 * (head_dim as u64 + 2) * 4;
        if !self.attn_split || n_t <= attn_split_min_tokens() || max_split_bytes > self.ctx.attn_scratch_bytes || pos < self.attn_vis_end {
            if let Some(bs) = kv_hadamard_k_bs(head_dim) {
                self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, 1, false, None);
                self.dep_barrier();
            }
            let has_sinks = self.attn_sinks.is_some() as u32;
            let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
            let pc = [
                off_u32(q_off),
                off_u32(layer_kv_off),
                off_u32(pt_off),
                off_u32(out_off),
                n_heads,
                n_kv_heads,
                head_dim,
                pos,
                sliding_window,
                self.attn_softcap.to_bits(),
                self.attn_vis_end,
                has_sinks,
            ];
            let pipe = if head_dim > 256 {
                &self.ctx.pipelines.attention_wide
            } else {
                &self.ctx.pipelines.attention
            };
            self.dispatch_raw(
                pipe,
                &[q.buf, kv.buf, page_table.buf, out.buf, sinks_buf],
                bytemuck::cast_slice(&pc),
                n_heads,
                1,
                1,
            );
            if let Some(bs) = kv_hadamard_v_bs(head_dim) {
                self.dep_barrier();
                self.hadamard(out, out_off, None, out, out_off, n_heads * head_dim, bs, 1, true, None);
            }
            return;
        }
        // Split-K: partial passes per (query head, split) -- or per (KV head, split) for all of its
        // query heads at once (GQA) -- then a per-head merge.
        // (pipeline, workgroups per KV head)
        let gqa_pipe =
            if attn_gqa_enabled() && group >= 2 && n_heads.is_multiple_of(n_kv_heads) && head_dim <= 512 && head_dim.is_multiple_of(2) {
                // head_dim 257..=512 (Gemma 4 global layers): 4 heads per workgroup, 4 words per lane.
                let hpw = if group <= 4 || head_dim > 256 { 4 } else { attn_gqa_hpw() };
                let pipe = if head_dim > 256 {
                    &self.ctx.pipelines.attention_split_gqa4_wide
                } else if hpw == 4 && head_dim <= 128 {
                    &self.ctx.pipelines.attention_split_gqa4_n1
                } else if hpw == 4 {
                    &self.ctx.pipelines.attention_split_gqa4
                } else {
                    &self.ctx.pipelines.attention_split_gqa8
                };
                Some((pipe, group.div_ceil(hpw)))
            } else {
                None
            };
        let chunk = if gqa_pipe.is_some() {
            attn_gqa_chunk(n_t)
        } else {
            attn_split_chunk(n_t)
        };
        let n_splits = n_t.div_ceil(chunk);
        let bytes = n_heads as u64 * n_splits as u64 * (head_dim as u64 + 2) * 4;
        assert!(
            bytes <= self.ctx.attn_scratch_bytes,
            "attention scratch too small: need {bytes} bytes"
        );
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            // Reusing scratch: make sure every earlier split/merge in this recording has finished.
            self.run_held_merges();
            self.barrier();
            self.scratch_cursor = 0;
        }
        let scratch_off = off_u32(self.scratch_cursor / 4);
        self.scratch_cursor += bytes;
        let scratch = self.ctx.attn_scratch;
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, 1, false, None);
            self.dep_barrier();
        }
        let pc1 = [
            off_u32(q_off),
            off_u32(layer_kv_off),
            off_u32(pt_off),
            scratch_off,
            n_heads,
            n_kv_heads,
            head_dim,
            pos,
            t_start,
            chunk,
            self.attn_softcap.to_bits(),
        ];
        match gqa_pipe {
            Some((pipe, nsub)) => self.dispatch_raw(
                pipe,
                &[q.buf, kv.buf, page_table.buf, scratch],
                bytemuck::cast_slice(&pc1),
                n_kv_heads * nsub,
                n_splits,
                1,
            ),
            None => self.dispatch_raw(
                if head_dim > 256 {
                    &self.ctx.pipelines.attention_split_wide
                } else {
                    &self.ctx.pipelines.attention_split
                },
                &[q.buf, kv.buf, page_table.buf, scratch],
                bytemuck::cast_slice(&pc1),
                n_heads,
                n_splits,
                1,
            ),
        }
        assert!(n_splits <= 1024, "attention_merge supports <= 1024 splits");
        let has_sinks = self.attn_sinks.is_some() as u32;
        let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
        let merge = AttnMerge {
            bufs: [scratch, out.buf, sinks_buf],
            pc: [scratch_off, off_u32(out_off), head_dim, n_splits, has_sinks],
            n_heads,
        };
        let had = kv_hadamard_v_bs(head_dim);
        if let (Some(held), None) = (&mut self.held_merges, had) {
            held.push(merge);
            return;
        }
        self.dep_barrier();
        self.attention_merge(merge);
        if let Some(bs) = had {
            self.dep_barrier();
            self.hadamard(out, out_off, None, out, out_off, n_heads * head_dim, bs, 1, true, None);
        }
    }

    fn attention_merge(&mut self, m: AttnMerge) {
        self.dispatch_raw(
            &self.ctx.pipelines.attention_merge,
            &m.bufs,
            bytemuck::cast_slice(&m.pc),
            m.n_heads,
            m.pc[2].div_ceil(128),
            1,
        );
    }

    /// Between this and `finish_attn_merges`, the split passes of several rows run side by side and their merges after
    /// them, with one barrier instead of one per row. The rows must not read each other's output.
    pub fn hold_attn_merges(&mut self) {
        self.held_merges = Some(Vec::new());
    }

    pub fn finish_attn_merges(&mut self) {
        self.run_held_merges();
        self.held_merges = None;
    }

    fn run_held_merges(&mut self) {
        let held = self.held_merges.as_mut().map(std::mem::take).unwrap_or_default();
        if !held.is_empty() {
            self.dep_barrier();
        }
        held.into_iter().for_each(|m| self.attention_merge(m));
    }
}
