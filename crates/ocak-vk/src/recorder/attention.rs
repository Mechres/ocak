//! Attention kernels: paged / split-K / flash prefill, SWA, MLA and Inkling attention, KV writes.
use crate::*;

/// Scratch bytes of one context split of MLA attention for `rows` (token, head) pairs.
fn mla_split_bytes(rows: u32, latent: u32) -> u64 {
    rows as u64 * (latent as u64 + 2) * 4
}

/// What the attention of an Inkling layer has in common for all tokens.
struct InklingAttn {
    n_head: u32,
    n_head_kv: u32,
    n_rel: u32,
    n_extent: u32,
    n_swa: u32,
    is_swa: bool,
    cap: u32,
    kv_slot_off: u32,
    qk_clip: f32,
    rel_clip: f32,
}

/// A token: where its inputs are, its position and its temperature.
struct InklingRow {
    q_off: u32,
    r_off: u32,
    s_off: u32,
    g_off: u32,
    pos: u32,
    tau: f32,
    /// Its sequence's keys and values.
    kv: [vk::Buffer; 2],
}

/// Prompts of up to this many tokens after at least `PARTS_MIN_KEYS` go through `attention_parts`. RX 6700 XT, 64 tokens at
/// 4000 / 12000 / 33000: 0.45 / 1.2 / 3.4 ms instead of 0.48 / 1.4 / 3.9 (head size 128), 0.46 / 1.3 / 3.7 instead of 0.61 /
/// 2.0 / 5.3 (512); 16 tokens up to 5x faster. At 1000 it does not pay.
const PARTS_MAX_ROWS: u32 = 64;
const PARTS_MIN_KEYS: u32 = 4000;

/// Whether inkling_attn_split.comp takes this shape, as `Recorder::inkling_attn_slots` needs.
pub fn inkling_attn_splits(n_head: u32, n_head_kv: u32, hd: u32, n_rel: u32) -> bool {
    let kv = n_head_kv.max(1);
    hd == 128 && n_rel <= 16 && n_head.is_multiple_of(kv) && (1..=4).contains(&(n_head / kv))
}

/// Temperature of the token at `pos`.
fn inkling_tau(pos: u32, log_alpha: f32, log_floor: f32) -> f32 {
    1.0 + log_alpha * ((pos as f32 + 1.0) / log_floor).max(1.0).ln()
}

impl InklingAttn {
    fn splits(&self, hd: u32) -> bool {
        inkling_attn_splits(self.n_head, self.n_head_kv, hd, self.n_rel)
    }

    /// First key, keys per split and splits for the token at `pos`.
    fn ranges(&self, pos: u32) -> (u32, u32, u32) {
        let t_start = if self.is_swa { (pos + 1).saturating_sub(self.n_swa) } else { 0 };
        let t_len = pos + 1 - t_start;
        let chunk = t_len.div_ceil(t_len.div_ceil(256).clamp(1, 32));
        (t_start, chunk, t_len.div_ceil(chunk))
    }

    fn part_floats(&self, pos: u32) -> u64 {
        self.ranges(pos).2 as u64 * self.n_head as u64 * 130
    }
}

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
        let scratch = self.ctx.attn_scratch;
        let gx = nh.div_ceil(8);
        let (n_splits, chunk) = self.mla_splits(max_nt, nh * batch, latent);
        if n_splits == 1 {
            // A short context, or a large batch whose (heads/8 x batch) workgroups already fill the GPU: a single split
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
        // Split-K over context chunks (each workgroup: 8 heads x one chunk), then merge per (token, head).
        let bytes = mla_split_bytes(nh * batch, latent) * n_splits as u64;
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

    /// (splits, keys per split) of MLA attention over `n_keys` keys for `rows` (token, head) pairs.
    fn mla_splits(&self, n_keys: u32, rows: u32, latent: u32) -> (u32, u32) {
        // Smaller chunks for short contexts keep enough workgroups in flight (each covers 8 heads).
        let chunk: u32 = if n_keys <= 1024 { 16 } else { 64 };
        let mut n = n_keys.div_ceil(chunk);
        while n > 1 && mla_split_bytes(rows, latent) * n as u64 > self.ctx.attn_scratch_bytes {
            n = n.div_ceil(2);
        }
        (n, n_keys.div_ceil(n))
    }

    /// `mla_attn` for `rows` tokens from `pos` on, each split over the context as it would be alone, so that every row is
    /// bit-identical to its single step. For checking drafts; `mla_attn_batch` is faster for more tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn_rows(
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
        rows: u32,
    ) {
        assert!(latent <= 512 && n_rot <= 128, "mla_attn supports latent <= 512, n_rot <= 128");
        let scratch = self.ctx.attn_scratch;
        let mut merges: Vec<[u32; 5]> = Vec::new();
        for row in 0..rows {
            let (n_splits, chunk) = self.mla_splits(pos + row + 1, nh, latent);
            let mut scratch_off = 0;
            if n_splits > 1 {
                let bytes = mla_split_bytes(nh, latent) * n_splits as u64;
                if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                    self.mla_merge_rows(&mut merges, out, nh);
                    self.barrier();
                    self.scratch_cursor = 0;
                }
                scratch_off = off_u32(self.scratch_cursor / 4);
                self.scratch_cursor += bytes;
                merges.push([scratch_off, row * nh * latent, latent, n_splits, 0]);
            }
            let pc = [
                key_dim,
                nope,
                n_rot,
                latent,
                pos + row,
                kv_layer_off,
                kq_scale.to_bits(),
                chunk,
                scratch_off,
                nh,
                row,
            ];
            self.dispatch_raw(
                &self.ctx.pipelines.mla_attn_row,
                &[q_lat.buf, q_full.buf, kv_cache.buf, out.buf, scratch],
                bytemuck::cast_slice(&pc),
                nh.div_ceil(8),
                1,
                n_splits,
            );
        }
        self.mla_merge_rows(&mut merges, out, nh);
    }

    fn mla_merge_rows(&mut self, merges: &mut Vec<[u32; 5]>, out: &Buffer, nh: u32) {
        if merges.is_empty() {
            return;
        }
        self.dep_barrier();
        let scratch = self.ctx.attn_scratch;
        for pc in merges.drain(..) {
            assert!(pc[3] <= 1024, "attention_merge supports <= 1024 splits");
            self.dispatch_raw(
                &self.ctx.pipelines.attention_merge,
                &[scratch, out.buf, out.buf],
                bytemuck::cast_slice(&pc),
                nh,
                pc[2].div_ceil(128),
                1,
            );
        }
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
            inp, inp_off, n_ch, wt, dy, dy_off, 0, hist, hist_off, out, out_off, n_ch, n_ch, n_conv, has_dyn, head_ch, 1, None,
        );
    }
    /// Short convolution over `n_tok` consecutive tokens (rows inp_stride / dy_stride / out_stride
    /// apart), updating the history once at the end. For at most `CONV_LOG` tokens, `log` (`nh + CONV_LOG` floats per
    /// channel from the offset) lets `hist_back` undo a part of them.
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
        log: Option<(&Buffer, u64)>,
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
            log.map_or(0, |l| off_u32(l.1)),
            n_conv - 1 + CONV_LOG,
        ];
        if let Some((log, _)) = log {
            assert!(n_tok <= CONV_LOG);
            let bufs = [inp.buf, wt.buf, dy.buf, hist.buf, out.buf, log.buf];
            self.dispatch_raw(
                &self.ctx.pipelines.inkling_conv_log,
                &bufs,
                bytemuck::cast_slice(&pc),
                n_ch.div_ceil(32),
                1,
                1,
            );
            return;
        }
        self.dispatch_raw(
            &self.ctx.pipelines.inkling_conv,
            &[inp.buf, wt.buf, dy.buf, hist.buf, out.buf],
            bytemuck::cast_slice(&pc[..12]),
            n_ch.div_ceil(32),
            1,
            1,
        );
    }

    /// `out[t][c] = sum over i < 4 of x[i][t][c] * w[i][c]` for `rows` tokens of `n` channels, `x[i]` being `x_part` floats
    /// apart.
    #[allow(clippy::too_many_arguments)]
    pub fn tap_mix(&mut self, x: &Buffer, x_off: u64, x_part: u32, w: &Buffer, out: &Buffer, out_off: u64, n: u32, rows: u32) {
        let pc = [n, off_u32(x_off), x_part, off_u32(out_off)];
        self.dispatch_raw(
            &self.ctx.pipelines.tap_mix,
            &[x.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            rows,
            1,
        );
    }

    /// Sets `n_ch` convolution histories of `nh` inputs to what they were after `keep` tokens of the last `inkling_conv_batch`
    /// that logged to `log`.
    pub fn hist_back(&mut self, log: &Buffer, hist: &Buffer, n_ch: u32, nh: u32, keep: u32) {
        let pc = [n_ch, nh, nh + CONV_LOG, keep];
        let (gx, gy) = super::ops::groups_1d(n_ch * nh, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.hist_back,
            &[log.buf, hist.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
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
        // The kernels below cost the same for one token as for a full tile.
        let shape = InklingAttn {
            n_head,
            n_head_kv,
            n_rel,
            n_extent,
            n_swa,
            is_swa,
            cap,
            kv_slot_off,
            qk_clip,
            rel_clip,
        };
        let row = |t: u32| InklingRow {
            q_off: qs.0 + t * qs.1,
            r_off: rs.0 + t * rs.1,
            s_off: ss.0 + t * ss.1,
            g_off: gs.0 + t * gs.1,
            pos: pos + t,
            tau: inkling_tau(pos + t, log_alpha, log_floor),
            kv: [k_cache.buf, v_cache.buf],
        };
        if n_tok <= CONV_LOG && shape.splits(hd) {
            let rows: Vec<InklingRow> = (0..n_tok).map(row).collect();
            if rows.iter().map(|r| shape.part_floats(r.pos)).sum::<u64>() * 4 <= self.ctx.attn_scratch_bytes {
                self.inkling_attn_rows(&shape, [q, r, sinks, q_clip, r_clip, r_bias], gate, out, &rows);
                return;
            }
        }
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

    /// `inkling_attn_batch` for a token of each of `seqs` (at most `CONV_LOG`): the buffers of its sequence's keys and values,
    /// which start with this layer's, and its position. Only for shapes that `inkling_attn_splits` takes.
    /// `bufs`: q, relative positions, sinks, gate, the clips of q and of the relative positions, and their bias.
    pub fn inkling_attn_slots(
        &mut self,
        bufs: [&Buffer; 7],
        out: &Buffer,
        [qs, rs, ss, gs]: [(u32, u32); 4],
        [n_head, n_head_kv]: [u32; 2],
        [n_rel, n_extent, n_swa]: [u32; 3],
        ring: Option<u32>,
        [qk_clip, rel_clip, log_alpha, log_floor]: [f32; 4],
        seqs: &[(&Buffer, &Buffer, u32)],
    ) {
        assert!(seqs.len() <= CONV_LOG as usize && inkling_attn_splits(n_head, n_head_kv, 128, n_rel));
        let shape = InklingAttn {
            n_head,
            n_head_kv,
            n_rel,
            n_extent,
            n_swa,
            is_swa: ring.is_some(),
            cap: ring.unwrap_or(0),
            kv_slot_off: 0,
            qk_clip,
            rel_clip,
        };
        let row = |(t, &(k, v, pos)): (u32, &(&Buffer, &Buffer, u32))| InklingRow {
            q_off: qs.0 + t * qs.1,
            r_off: rs.0 + t * rs.1,
            s_off: ss.0 + t * ss.1,
            g_off: gs.0 + t * gs.1,
            pos,
            tau: inkling_tau(pos, log_alpha, log_floor),
            kv: [k.buf, v.buf],
        };
        let rows: Vec<InklingRow> = (0u32..).zip(seqs).map(row).collect();
        let [q, r, sinks, gate, q_clip, r_clip, r_bias] = bufs;
        self.inkling_attn_rows(&shape, [q, r, sinks, q_clip, r_clip, r_bias], gate, out, &rows);
    }

    /// Split attention of single tokens whose keys and values are stored: all their partial passes side by side, then a
    /// merge for each. Row `i` of `out` gets the result of `rows[i]`. `bufs`: q, relative positions, sinks, their clips and
    /// bias, as `inkling_attn` takes them. Without a sliding window, tokens of a sequence that split their keys the same
    /// way share a dispatch in which they read each key range side by side: at 45K tokens the reads of one token (1.5 GB
    /// for all layers of Neutrino-2) are limited by VRAM, and the others then find them in the GPU's caches.
    fn inkling_attn_rows(&mut self, a: &InklingAttn, bufs: [&Buffer; 6], gate: &Buffer, out: &Buffer, rows: &[InklingRow]) {
        const HD: u32 = 128;
        let bytes = rows.iter().map(|r| a.part_floats(r.pos)).sum::<u64>() * 4;
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            self.barrier();
            self.scratch_cursor = 0;
        }
        let scratch = self.ctx.attn_scratch;
        let mut parts = Vec::with_capacity(rows.len());
        let [q, rel, sinks, q_clip, r_clip, r_bias] = bufs.map(|b| b.buf);
        let mut rest = rows;
        while let Some(r) = rest.first() {
            let part_off = off_u32(self.scratch_cursor / 4);
            let (t_start, chunk, splits) = a.ranges(r.pos);
            let bound = [q, rel, sinks, q_clip, r_clip, r_bias, r.kv[0], r.kv[1], scratch];
            let alike = |o: &&InklingRow| !a.is_swa && o.kv == r.kv && a.ranges(o.pos) == (t_start, chunk, splits);
            let n = rest.iter().take_while(alike).count().clamp(1, CONV_LOG as usize);
            let part_stride = splits * a.n_head * (HD + 2);
            self.scratch_cursor += n as u64 * part_stride as u64 * 4;
            parts.extend((0..n as u32).map(|i| (splits, part_off + i * part_stride)));
            let mut pc = vec![
                r.q_off,
                r.r_off,
                r.s_off,
                a.n_head,
                a.n_head_kv,
                a.n_rel,
                a.n_extent,
                a.is_swa as u32,
                a.cap,
                r.pos,
                a.kv_slot_off,
                a.qk_clip.to_bits(),
                a.rel_clip.to_bits(),
                r.tau.to_bits(),
                t_start,
                chunk,
                part_off,
            ];
            if n > 1 {
                let o = &rest[1];
                pc.extend([o.q_off - r.q_off, o.r_off - r.r_off, o.s_off - r.s_off, part_stride]);
                pc.extend((0..CONV_LOG as usize).map(|i| rest[i.min(n - 1)].tau.to_bits()));
                pc.push(n as u32);
                let p = &self.ctx.pipelines.inkling_attn_split_rows;
                self.dispatch_raw(p, &bound, bytemuck::cast_slice(&pc), (n as u32).div_ceil(2), a.n_head_kv, splits);
            } else {
                let p = &self.ctx.pipelines.inkling_attn_split;
                self.dispatch_raw(p, &bound, bytemuck::cast_slice(&pc), a.n_head_kv, splits, 1);
            }
            rest = &rest[n..];
        }
        self.dep_barrier();
        for (i, (r, (splits, part_off))) in rows.iter().zip(parts).enumerate() {
            let pc = [r.g_off, a.n_head, splits, part_off, i as u32 * a.n_head * HD];
            self.dispatch_raw(
                &self.ctx.pipelines.inkling_attn_merge,
                &[scratch, gate.buf, out.buf],
                bytemuck::cast_slice(&pc),
                a.n_head,
                1,
                1,
            );
        }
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
        let row = InklingRow {
            q_off,
            r_off,
            s_off,
            g_off,
            pos,
            tau,
            kv: [k_cache.buf, v_cache.buf],
        };
        let shape = InklingAttn {
            n_head,
            n_head_kv,
            n_rel,
            n_extent,
            n_swa,
            is_swa,
            cap,
            kv_slot_off,
            qk_clip,
            rel_clip,
        };
        if shape.splits(hd) && shape.part_floats(pos) * 4 <= self.ctx.attn_scratch_bytes {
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
            let bufs = [q, r, sinks, q_clip, r_clip, r_bias];
            self.inkling_attn_rows(&shape, bufs, gate, out, &[row]);
            return;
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
        self.attn_sparse_from(
            q,
            kv,
            layer_kv_off,
            page_table,
            ids,
            cnt,
            out,
            0,
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            kpool,
            top,
            scale,
            batch,
        );
    }

    /// `attn_sparse` for the token rows of `q`, `ids` and `out` from `row` on (`cnt` always from its start). One KV head may
    /// have a multiple of 8 query heads.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_from(
        &mut self,
        q: &Buffer,
        kv: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        out: &Buffer,
        row: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        batch: u32,
    ) {
        self.attn_sparse_impl(
            q,
            kv,
            None,
            layer_kv_off,
            page_table,
            ids,
            cnt,
            out,
            row,
            0,
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            kpool,
            top,
            scale,
            batch,
            true,
        );
    }

    /// `attn_sparse` over a pure-VRAM RBA bank `kv_bank` (all required pages guaranteed resident,
    /// e.g. Phase 2 NVMe with `abort_on_overflow` adaptive slicing). Reads `q`, `ids`, `cnt`, and `out`
    /// starting at token row `row`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_slice(
        &mut self,
        q: &Buffer,
        kv_bank: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        out: &Buffer,
        row: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        batch: u32,
        allow_split: bool,
    ) {
        self.attn_sparse_impl(
            q,
            kv_bank,
            None,
            layer_kv_off,
            page_table,
            ids,
            cnt,
            out,
            row,
            row,
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            kpool,
            top,
            scale,
            batch,
            allow_split,
        );
    }

    /// `attn_sparse` over an RBA VRAM bank `kv_bank` with transparent fallback to `kv_cold` (Host GTT)
    /// for any page still marked `0xFFFFFFFF` in `page_table` (e.g. during sub-sliced prefill or
    /// `bt = 3..4` speculative verify). Reads `q`, `ids`, `cnt`, and `out` starting at token row `row`.
    /// Set `allow_split = true` only when the whole attention call is a decode/verify batch (`bt <= 4`),
    /// and `false` for prefill sub-slices so even a `1..=4`-token tail slice stays bit-exact with prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_rba_from(
        &mut self,
        q: &Buffer,
        kv_bank: &Buffer,
        kv_cold: &Buffer,
        layer_kv_off: u64,
        page_table: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        out: &Buffer,
        row: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        batch: u32,
        allow_split: bool,
    ) {
        self.attn_sparse_impl(
            q,
            kv_bank,
            Some(kv_cold),
            layer_kv_off,
            page_table,
            ids,
            cnt,
            out,
            row,
            row,
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            kpool,
            top,
            scale,
            batch,
            allow_split,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_sparse_impl(
        &mut self,
        q: &Buffer,
        kv: &Buffer,
        kv_cold: Option<&Buffer>,
        layer_kv_off: u64,
        page_table: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        out: &Buffer,
        row: u32,
        cnt_off: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        batch: u32,
        allow_split: bool,
    ) {
        assert_eq!(head_dim, 256, "attn_sparse is written for 256-wide heads");
        // The shader takes 8 query heads per KV head: more of them on a single KV head run as several passes.
        let passes = n_heads / n_kv_heads / 8;
        assert!(
            n_heads == 8 * passes * n_kv_heads && (passes == 1 || n_kv_heads == 1),
            "attn_sparse is written for 8 query heads per KV head"
        );
        let row_floats = (n_heads * head_dim) as u64;
        let (row_off, ids_off) = (row as u64 * row_floats, (row * top) as u64 * 4);
        // Decode-sized batches would run only `n_kv_heads * batch` workgroups, each walking the whole context:
        // split the positions over several workgroups and merge their partial softmax states.
        let stride = head_dim + 2;
        // 16 splits for decode/verify batches (`allow_split && batch <= 4`), unless their partials would not fit
        // the context's scratch (prefill sub-slices pass `allow_split = false` so tail slices match full prefill).
        let split_bytes = batch as u64 * n_heads as u64 * 16 * stride as u64 * 4;
        let n_splits: u32 = if allow_split && batch <= 4 && split_bytes <= self.ctx.attn_scratch_bytes {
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
        let pc = |pass: u32| {
            [
                off_u32(layer_kv_off),
                n_heads,
                n_kv_heads,
                head_dim,
                pos0,
                kpool,
                top,
                scale.to_bits(),
                n_splits,
                scratch_off + pass * 8 * n_splits * stride,
                cnt_off,
            ]
        };
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, row_off, None, q, row_off, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        for pass in 0..passes {
            let heads = (row_off + (pass * 8 * head_dim) as u64) * 4;
            if let Some(cold) = kv_cold {
                self.dispatch_at(
                    self.ctx
                        .pipelines
                        .attn_sparse_rba
                        .as_ref()
                        .expect("attn_sparse_rba requires shaderFloat16"),
                    &[q.buf, kv.buf, page_table.buf, ids.buf, cnt.buf, out.buf, scratch, cold.buf],
                    &[heads, 0, 0, ids_off, 0, heads, 0, 0],
                    bytemuck::cast_slice(&pc(pass)),
                    n_kv_heads,
                    batch,
                    n_splits,
                );
            } else {
                self.dispatch_at(
                    self.ctx.pipelines.attn_sparse.as_ref().expect("attn_sparse requires shaderFloat16"),
                    &[q.buf, kv.buf, page_table.buf, ids.buf, cnt.buf, out.buf, scratch],
                    &[heads, 0, 0, ids_off, 0, heads],
                    bytemuck::cast_slice(&pc(pass)),
                    n_kv_heads,
                    batch,
                    n_splits,
                );
            }
        }
        if n_splits > 1 {
            self.dep_barrier();
            for t in 0..batch {
                let pc2 = [
                    scratch_off + t * n_heads * n_splits * stride,
                    off_u32(row_off) + t * n_heads * head_dim,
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
            self.hadamard(out, row_off, None, out, row_off, n_heads * head_dim, bs, batch, true, None);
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
        // The build whose rows these heads fill best, the smaller one when both do.
        let unused = |rows: u32| (rows % group) * 1000 / rows;
        if let Some((_, pipe, rows)) = p.attention_prefill_rows.iter().filter(fits).min_by_key(|b| unused(b.2)) {
            return Some((pipe, *rows));
        }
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
        // A few tokens after a long context, such as a short question in a long chat: they leave most of the GPU idle unless
        // the keys are split up.
        if batch <= PARTS_MAX_ROWS
            && pos >= PARTS_MIN_KEYS
            && self.attention_parts(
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
            )
        {
            return;
        }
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
        let cm = self.ctx.pipelines.attention_prefill_cm.as_ref();
        let (pipe, rows) = match cm {
            Some(cm) if crate::coopmat_attn::fits(head_dim, group, sliding_window, self.attn_sinks.is_some()) => {
                (cm, crate::coopmat_attn::ROWS)
            }
            _ => (pipe, rows),
        };
        let in_rows = self.ctx.pipelines.attention_prefill_rows.iter().any(|b| std::ptr::eq(&b.1, pipe));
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
            0,
            0,
        ];
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        self.dispatch_raw(
            pipe,
            &[q.buf, kv.buf, page_table.buf, out.buf, sinks_buf],
            // Only the builds without shared memory have the last two words.
            bytemuck::cast_slice(&pc[..if in_rows { 15 } else { 13 }]),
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
        if self.attention_parts(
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
            1,
        ) {
            return;
        }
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
        let small_gpu = self.ctx.is_small_gpu();
        let chunk = if gqa {
            attn_gqa_chunk(n_t, small_gpu)
        } else {
            attn_split_chunk(n_t)
        };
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
            attn_gqa_chunk(n_t, small_gpu)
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

    /// Attention for the tokens at `pos` and `pos + 1` (adjacent rows of `q` and `out`) in one split pass that reads the
    /// KV cache once. Only between `hold_attn_merges` and `finish_attn_merges`, without a sliding window. Returns false,
    /// with nothing recorded, where the two have to go through `attention_swa` one by one.
    pub fn attention_pair(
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
    ) -> bool {
        let group = n_heads / n_kv_heads.max(1);
        // More than 256 would need twice the registers of the wide build.
        let gqa = attn_gqa_enabled() && group >= 2 && n_heads.is_multiple_of(n_kv_heads) && head_dim <= 256 && head_dim.is_multiple_of(4);
        let small_gpu = self.ctx.is_small_gpu();
        let n_t = pos + 1;
        let chunk = attn_gqa_chunk(n_t, small_gpu);
        let n_splits = n_t.div_ceil(chunk);
        let row_floats = n_heads as u64 * n_splits as u64 * (head_dim as u64 + 2);
        let bytes = 2 * row_floats * 4;
        if !gqa
            || (group > 4 && attn_gqa_hpw() != 4)
            || !self.attn_split
            || self.held_merges.is_none()
            || n_t <= attn_split_min_tokens()
            || pos < self.attn_vis_end
            || bytes > self.ctx.attn_scratch_bytes
            || kv_hadamard_k_bs(head_dim).is_some()
            || kv_hadamard_v_bs(head_dim).is_some()
            // Both tokens must be split as they would be alone, or the sums round differently.
            || attn_gqa_chunk(n_t + 1, small_gpu) != chunk
            || (n_t + 1).div_ceil(chunk) != n_splits
        {
            return false;
        }
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            self.run_held_merges();
            self.barrier();
            self.scratch_cursor = 0;
        }
        let scratch_off = off_u32(self.scratch_cursor / 4);
        self.scratch_cursor += bytes;
        let scratch = self.ctx.attn_scratch;
        let pc = [
            off_u32(q_off),
            off_u32(layer_kv_off),
            off_u32(pt_off),
            scratch_off,
            n_heads,
            n_kv_heads,
            head_dim,
            pos,
            0,
            chunk,
            self.attn_softcap.to_bits(),
        ];
        let pipe = if head_dim <= 128 {
            &self.ctx.pipelines.attention_split_gqa4_pair_n1
        } else {
            &self.ctx.pipelines.attention_split_gqa4_pair
        };
        self.dispatch_raw(
            pipe,
            &[q.buf, kv.buf, page_table.buf, scratch],
            bytemuck::cast_slice(&pc),
            n_kv_heads * group.div_ceil(4),
            n_splits,
            1,
        );
        let has_sinks = self.attn_sinks.is_some() as u32;
        let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
        for t in 0..2u64 {
            let merge = AttnMerge {
                bufs: [scratch, out.buf, sinks_buf],
                pc: [
                    scratch_off + off_u32(t * row_floats),
                    off_u32(out_off + t * (n_heads * head_dim) as u64),
                    head_dim,
                    n_splits,
                    has_sinks,
                ],
                n_heads,
            };
            self.held_merges.as_mut().unwrap().push(merge);
        }
        true
    }

    /// Attention for `batch` tokens from `pos` on (adjacent rows of `q` and `out`), for decoding and for checking drafts: in
    /// one pass over the KV cache where `attention_parts` can, else token by token, in pairs where they pay.
    pub fn attention_tokens(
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
        if self.attention_parts(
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
        ) {
            return;
        }
        let held = self.held_merges.is_some();
        if !held {
            self.hold_attn_merges();
        }
        // Long contexts: two tokens per pass, so the KV cache is read half as often.
        let pairs = sliding_window == 0
            && self.attn_vis_end == 0
            && self.ctx.attn_pairs_pay(n_heads, n_kv_heads, head_dim, batch as usize, pos as usize);
        let mut t = 0;
        while t < batch {
            let row = (t * n_heads * head_dim) as u64;
            let (qo, oo, p) = (q_off + row, out_off + row, pos + t);
            if pairs
                && t + 1 < batch
                && self.attention_pair(
                    q,
                    qo,
                    kv,
                    layer_kv_off,
                    page_table,
                    pt_off,
                    out,
                    oo,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    p,
                )
            {
                t += 2;
                continue;
            }
            self.attention_swa(
                q,
                qo,
                kv,
                layer_kv_off,
                page_table,
                pt_off,
                out,
                oo,
                n_heads,
                n_kv_heads,
                head_dim,
                p,
                sliding_window,
            );
            t += 1;
        }
        if !held {
            self.finish_attn_merges();
        }
    }

    /// `attention_tokens` with the kernel of `attention_prefill_rows` on parts of the KV cache, side by side, then the merges.
    /// The parts depend on a token's position only, so it gets the same result alone and with others. Returns false, with
    /// nothing recorded, where the tokens have to take another way.
    fn attention_parts(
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
    ) -> bool {
        let p = &self.ctx.pipelines;
        let group = n_heads / n_kv_heads.max(1);
        if group == 0 || !n_heads.is_multiple_of(n_kv_heads) || batch == 0 {
            return false;
        }
        let build = |need: u32| {
            let few = p.attention_prefill_few.iter().find(|b| b.0 == head_dim && need <= b.2);
            let many = p.attention_prefill_rows.iter().filter(|b| b.0 == head_dim && group <= b.2);
            few.or_else(|| many.min_by_key(|b| (b.2 % group) * 1000 / b.2))
        };
        // (first part, parts) of n tokens from position p on; a multiple of 4 parts, as attention_merge.comp adds them up
        // in fours: an empty part at the end changes nothing then.
        let parts = |p: u32, n: u32, chunk: u32| {
            let from = if sliding_window > 0 {
                (p + 1).saturating_sub(sliding_window)
            } else {
                0
            };
            (from / chunk, ((p + n).div_ceil(chunk) - from / chunk).next_multiple_of(4))
        };
        // Part size for the token at position p, by the keys it sees.
        let part_keys = |p: u32| part_keys(if sliding_window > 0 { (p + 1).min(sliding_window) } else { p + 1 });
        let row_floats = |parts: u32| n_heads as u64 * parts as u64 * (head_dim as u64 + 2);
        let limit = self.ctx.attn_scratch_bytes / 4;
        let last = pos + batch - 1;
        let fits = |p: u32| {
            let n = parts(p, 1, part_keys(p)).1;
            n <= 1024 && row_floats(n) <= limit
        };
        if build(group).is_none()
            || self.no_parts
            || self.ctx.is_small_gpu()
            || pos < attn_split_min_tokens()
            || pos < self.attn_vis_end
            || !fits(pos)
            || !fits(last)
        {
            return false;
        }
        let row = (n_heads * head_dim) as u64;
        if let Some(bs) = kv_hadamard_k_bs(head_dim) {
            self.hadamard(q, q_off, None, q, q_off, n_heads * head_dim, bs, batch, false, None);
            self.dep_barrier();
        }
        let held = self.held_merges.is_some();
        if !held {
            self.hold_attn_merges();
        }
        let scratch = self.ctx.attn_scratch;
        let has_sinks = self.attn_sinks.is_some() as u32;
        let sinks_buf = self.attn_sinks.unwrap_or(out.buf);
        let mut t = 0;
        while t < batch {
            let at = pos + t;
            let chunk = part_keys(at);
            let mut n = 1;
            while t + n < batch
                && part_keys(at + n) == chunk
                && parts(at + n, 1, chunk).0 == parts(at, 1, chunk).0
                && (n + 1) as u64 * row_floats(parts(at, n + 1, chunk).1) <= limit
                && parts(at, n + 1, chunk).1 <= 1024
            {
                n += 1;
            }
            let (first, n_parts) = parts(at, n, chunk);
            let bytes = n as u64 * row_floats(n_parts) * 4;
            if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                // Reusing scratch: every earlier part and merge in this recording has to be done.
                self.run_held_merges();
                self.barrier();
                self.scratch_cursor = 0;
            }
            let scratch_off = off_u32(self.scratch_cursor / 4);
            self.scratch_cursor += bytes;
            let (_, pipe, rows) = build(group * n).expect("checked above");
            let pc = [
                off_u32(q_off + t as u64 * row),
                off_u32(layer_kv_off),
                off_u32(pt_off),
                scratch_off,
                n_heads,
                n_kv_heads,
                head_dim,
                at,
                sliding_window,
                n,
                0,
                self.attn_softcap.to_bits(),
                0,
                chunk,
                first,
            ];
            self.dispatch_raw(
                pipe,
                &[q.buf, kv.buf, page_table.buf, scratch, sinks_buf],
                bytemuck::cast_slice(&pc),
                n_kv_heads,
                n.div_ceil(rows / group),
                n_parts,
            );
            // One merge for all rows, except that the sinks are per head.
            let per = if has_sinks != 0 { 1 } else { n };
            for u in (0..n).step_by(per as usize) {
                let merge = AttnMerge {
                    bufs: [scratch, out.buf, sinks_buf],
                    pc: [
                        scratch_off + off_u32(u as u64 * row_floats(n_parts)),
                        off_u32(out_off + (t + u) as u64 * row),
                        head_dim,
                        n_parts,
                        has_sinks,
                    ],
                    n_heads: n_heads * per,
                };
                self.held_merges.as_mut().unwrap().push(merge);
            }
            t += n;
        }
        let had = kv_hadamard_v_bs(head_dim);
        if !held || had.is_some() {
            self.run_held_merges();
        }
        if !held {
            self.held_merges = None;
        }
        if let Some(bs) = had {
            self.dep_barrier();
            self.hadamard(out, out_off, None, out, out_off, n_heads * head_dim, bs, batch, true, None);
        }
        true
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
