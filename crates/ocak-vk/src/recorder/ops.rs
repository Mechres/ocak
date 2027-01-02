//! Element-wise ops, norms, RoPE, convolutions, recurrent (DeltaNet) steps, copies and argmax.
use super::check_floats;
use crate::*;
use ash::vk;

/// Workgroup grid for `n` elements at `wg` per group: one row of `n / wg` groups, or several rows once that exceeds the
/// 65535 limit per dispatch dimension (the shader linearises with `gid.x + gid.y * numWorkGroups.x * wg`).
pub(super) fn groups_1d(n: u32, wg: u32) -> (u32, u32) {
    let groups = n.div_ceil(wg).max(1);
    if groups <= 65535 {
        (groups, 1)
    } else {
        (65535, groups.div_ceil(65535))
    }
}

/// `0..n` as `(start, length)` pieces that one row of 256-wide workgroups can cover each (65535 groups is what every device
/// supports). One piece for nearly every call.
fn pieces(n: u32) -> impl Iterator<Item = (u64, u32)> {
    const MOST: u32 = 65535 * 256;
    (0..n).step_by(MOST as usize).map(move |at| (at as u64, (n - at).min(MOST)))
}

/// Panics when `token` has no row in the embedding table (the engine refuses such prompts before this).
fn check_token(ty: WType, table: &Buffer, token: u32, k: u32) {
    let rows = table.size / ty.row_bytes(k).max(1) as u64;
    assert!((token as u64) < rows, "token {token} is outside the {rows}-row embedding table");
}

/// Shape and scratch of NemoChonk's indexer (`idx_score_signed`, `idx_pick`).
pub struct IdxPick<'a> {
    /// Order keys: rows of `stride` (a multiple of 64) u32.
    pub score: &'a Buffer,
    /// First row of `score` to use.
    pub score_row: u32,
    pub ids: &'a Buffer,
    pub cnt: &'a Buffer,
    pub top: u32,
    pub n_heads: u32,
    pub dim: u32,
    pub stride: u32,
}

impl IdxPick<'_> {
    fn pc(&self, pos: u32, row: u32) -> [u32; 8] {
        let wscale = 1.0 / ((self.n_heads * self.dim) as f32).sqrt();
        [pos, 1, self.top, self.n_heads, self.dim, self.stride, wscale.to_bits(), row]
    }

    fn score_off(&self) -> u64 {
        self.score_row as u64 * self.stride as u64 * 4
    }
}

impl<'a> Recorder<'a> {
    pub fn rms_norm(&mut self, x: &Buffer, x_off: u64, w: &Buffer, w_off: u64, out: &Buffer, out_off: u64, n: u32, eps: f32) {
        self.rms_norm_batch(x, x_off, w, w_off, out, out_off, n, eps, 1);
    }
    /// RMS-normalize `batch` consecutive rows of `n` floats in one dispatch.
    pub fn rms_norm_batch(
        &mut self,
        x: &Buffer,
        x_off: u64,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        n: u32,
        eps: f32,
        batch: u32,
    ) {
        self.rms_norm_batch_strided(x, x_off, w, w_off, out, out_off, n, n, eps, batch);
    }
    /// Like `rms_norm_batch`, but rows are `stride` floats apart (normalizes the first n of each).
    pub fn rms_norm_batch_strided(
        &mut self,
        x: &Buffer,
        x_off: u64,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        n: u32,
        stride: u32,
        eps: f32,
        batch: u32,
    ) {
        self.rms_norm_batch_io(x, x_off, stride, w, w_off, out, out_off, stride, n, eps, batch);
    }
    /// Batched RMS norm with independent input / output row strides (in floats).
    pub fn rms_norm_batch_io(
        &mut self,
        x: &Buffer,
        x_off: u64,
        x_stride: u32,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        out_stride: u32,
        n: u32,
        eps: f32,
        batch: u32,
    ) {
        check_floats("a norm", w, w_off, n as u64);
        let pc = [
            off_u32(x_off),
            off_u32(w_off),
            off_u32(out_off),
            n,
            eps.to_bits(),
            x_stride,
            out_stride,
            0,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.rms_norm,
            &[x.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    /// Like `rms_norm_batch_io` over `groups` consecutive `n`-float groups per row, each with its own `n` weights
    /// (`w` advances by `n` per group; offsets are those of group 0).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups_io(
        &mut self,
        x: &Buffer,
        x_off: u64,
        x_stride: u32,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        out_stride: u32,
        n: u32,
        eps: f32,
        batch: u32,
        groups: u32,
    ) {
        self.rms_norm_groups_impl(x, x_off, x_stride, w, w_off, out, out_off, out_stride, n, eps, batch, groups, false);
    }

    /// `rms_norm_groups_io` plus fused Q8 quantization of the output rows into the q8 scratch
    /// (same blocks/formulas as quantize_q8_mode, cache-seeded for the following matmul).
    /// Falls back to plain rms_norm_groups_io when the int8 path cannot quantize this shape
    /// (same gates as quantize_q8_mode, plus n % 512 == 0 for the fused reduction mapping)
    /// or Q256 mode is on.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups_quant_io(
        &mut self,
        x: &Buffer,
        x_off: u64,
        x_stride: u32,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        out_stride: u32,
        n: u32,
        eps: f32,
        batch: u32,
        groups: u32,
    ) {
        self.rms_norm_groups_impl(x, x_off, x_stride, w, w_off, out, out_off, out_stride, n, eps, batch, groups, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_groups_impl(
        &mut self,
        x: &Buffer,
        x_off: u64,
        x_stride: u32,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        out_stride: u32,
        n: u32,
        eps: f32,
        batch: u32,
        groups: u32,
        quantize: bool,
    ) {
        check_floats("a norm", w, w_off, n as u64 * groups as u64);
        if quantize {
            let total = batch as u64 * out_stride as u64;
            let bytes = (total + total / 2).next_multiple_of(256);
            if crate::select::prefill_q256()
                || !self.mmq
                || !self.mmq_prefill
                || batch < 32
                || !x_off.is_multiple_of(4)
                || !w_off.is_multiple_of(4)
                || !out_off.is_multiple_of(4)
                || !n.is_multiple_of(512)
                || !out_stride.is_multiple_of(32)
                || bytes > self.ctx.q8_scratch_bytes
            {
                self.rms_norm_groups_io(x, x_off, x_stride, w, w_off, out, out_off, out_stride, n, eps, batch, groups);
                return;
            }
            if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
                self.barrier();
                self.q8_restart();
            }
            let q_off = self.q8_cursor;
            self.q8_cursor += bytes;
            let pc = [
                off_u32(x_off),
                off_u32(w_off),
                off_u32(out_off),
                n,
                eps.to_bits(),
                x_stride,
                out_stride,
                if groups > 1 { n } else { 0 },
                (q_off / 4) as u32,
                ((q_off + total) / 16) as u32,
            ];
            let q8 = self.ctx.q8_scratch;
            self.dispatch_raw(
                &self.ctx.pipelines.rms_norm_quant,
                &[x.buf, w.buf, out.buf, q8, q8],
                bytemuck::cast_slice(&pc),
                groups,
                batch,
                1,
            );
            self.q8_cache_put((out.buf, out_off, out_stride, batch, q_off));
            return;
        }
        let pc = [
            off_u32(x_off),
            off_u32(w_off),
            off_u32(out_off),
            n,
            eps.to_bits(),
            x_stride,
            out_stride,
            if groups > 1 { n } else { 0 },
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.rms_norm,
            &[x.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            groups,
            batch,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm(
        &mut self,
        x: &Buffer,
        x_off: u64,
        r: &Buffer,
        r_off: u64,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        n: u32,
        eps: f32,
    ) {
        self.add_rms_norm_batch(x, x_off, r, r_off, w, w_off, out, out_off, n, eps, 1);
    }

    /// `batch` rows of `n` floats (back to back in x, r and out): x += r, out = rms_norm(x) * w,
    /// bit-identical per row to `add_rms_norm` (one workgroup per row, same reduction).
    /// For prefill batches (`batch >= 32`) on int8-matmul-capable devices, also quantizes `out`
    /// into the Q8 scratch in the same pass so the following `qmm` projections hit `q8_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm_batch(
        &mut self,
        x: &Buffer,
        x_off: u64,
        r: &Buffer,
        r_off: u64,
        w: &Buffer,
        w_off: u64,
        out: &Buffer,
        out_off: u64,
        n: u32,
        eps: f32,
        batch: u32,
    ) {
        check_floats("a norm", w, w_off, n as u64);
        let total = batch as u64 * n as u64;
        let bytes = (total + total / 2).next_multiple_of(256);
        if !crate::select::prefill_q256()
            && self.mmq
            && self.mmq_prefill
            && batch >= 32
            && x_off.is_multiple_of(4)
            && r_off.is_multiple_of(4)
            && w_off.is_multiple_of(4)
            && out_off.is_multiple_of(4)
            && n.is_multiple_of(512)
            && bytes <= self.ctx.q8_scratch_bytes
        {
            if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
                self.barrier();
                self.q8_restart();
            }
            let q_off = self.q8_cursor;
            self.q8_cursor += bytes;
            let pc = [
                off_u32(x_off),
                off_u32(r_off),
                off_u32(w_off),
                off_u32(out_off),
                n,
                eps.to_bits(),
                (q_off / 4) as u32,
                ((q_off + total) / 16) as u32,
            ];
            let q8 = self.ctx.q8_scratch;
            self.dispatch_raw(
                &self.ctx.pipelines.add_rms_norm_quant,
                &[x.buf, r.buf, w.buf, out.buf, q8, q8],
                bytemuck::cast_slice(&pc),
                1,
                batch,
                1,
            );
            self.q8_cache_put((out.buf, out_off, n, batch, q_off));
            return;
        }
        let pc = [off_u32(x_off), off_u32(r_off), off_u32(w_off), off_u32(out_off), n, eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.add_rms_norm,
            &[x.buf, r.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    pub fn argmax(&mut self, x: &Buffer, x_off: u64, out: &Buffer, n: u32) {
        self.argmax_at(x, x_off, out, 0, n);
    }

    /// Probability of the best of `n` logits, token `ids[id_idx]`, as a float to `ids[out_idx]`. `cap`: the logits' soft
    /// cap (0: none), not applied yet.
    pub fn token_prob(&mut self, x: &Buffer, ids: &Buffer, id_idx: u32, out_idx: u32, n: u32, cap: f32) {
        let parts = n.div_ceil(2048).clamp(1, 128);
        let bytes = parts as u64 * 4;
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            self.barrier();
            self.scratch_cursor = 0;
        }
        let at = off_u32(self.scratch_cursor / 4);
        self.scratch_cursor += bytes.next_multiple_of(256);
        let scratch = self.ctx.attn_scratch;
        for (mode, groups) in [(0, parts), (1, 1)] {
            let pc = [n, mode, at, parts, id_idx, out_idx, cap.to_bits()];
            let p = &self.ctx.pipelines.token_prob;
            self.dispatch_raw(p, &[x.buf, ids.buf, scratch], bytemuck::cast_slice(&pc), groups, 1, 1);
            if mode == 0 {
                self.dep_barrier();
            }
        }
    }

    /// Argmax of x[x_off .. x_off + n] written to out word `out_idx`.
    pub fn argmax_at(&mut self, x: &Buffer, x_off: u64, out: &Buffer, out_idx: u32, n: u32) {
        // Two passes: partial maxima over up to 128 slices (in the attention scratch), then one
        // workgroup reduces them (a single workgroup scanning a 200k+ vocabulary took ~250 us).
        let parts = n.div_ceil(2048).clamp(1, 128);
        let bytes = parts as u64 * 8;
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            self.barrier();
            self.scratch_cursor = 0;
        }
        let p_off = off_u32(self.scratch_cursor / 4);
        self.scratch_cursor += bytes.next_multiple_of(256);
        let scratch = self.ctx.attn_scratch;
        let pc0 = [off_u32(x_off), n, 0, p_off, parts, out_idx];
        self.dispatch_raw(
            &self.ctx.pipelines.argmax,
            &[x.buf, out.buf, scratch],
            bytemuck::cast_slice(&pc0),
            parts,
            1,
            1,
        );
        self.dep_barrier();
        let pc1 = [off_u32(x_off), n, 1, p_off, parts, out_idx];
        self.dispatch_raw(
            &self.ctx.pipelines.argmax,
            &[x.buf, out.buf, scratch],
            bytemuck::cast_slice(&pc1),
            1,
            1,
            1,
        );
    }

    /// `out[out_idx]` = the softmax probability of the largest of `x[x_off .. x_off + n]`.
    pub fn top_prob(&mut self, x: &Buffer, x_off: u64, out: &Buffer, out_idx: u32, n: u32) {
        let pc = [off_u32(x_off), n, out_idx];
        self.dispatch_raw(&self.ctx.pipelines.top_prob, &[x.buf, out.buf], bytemuck::cast_slice(&pc), 1, 1, 1);
    }

    pub fn add(&mut self, a: &Buffer, a_off: u64, b: &Buffer, b_off: u64, n: u32) {
        let pc = [off_u32(a_off), off_u32(b_off), n];
        let (gx, gy) = groups_1d(n, 256);
        self.dispatch_raw(&self.ctx.pipelines.add, &[a.buf, b.buf], bytemuck::cast_slice(&pc), gx, gy, 1);
    }

    /// Adds 1-D bias `b[b_off..b_off+n]` to each of `batch` contiguous rows of `a[a_off..]`.
    pub fn add_bias_batch(&mut self, a: &Buffer, a_off: u64, b: &Buffer, b_off: u64, n: u32, batch: u32) {
        if batch == 0 || n == 0 {
            return;
        }
        let pc = [off_u32(a_off), off_u32(b_off), n];
        let (gx, gy) = groups_1d(n, 256);
        self.dispatch_raw(&self.ctx.pipelines.add, &[a.buf, b.buf], bytemuck::cast_slice(&pc), gx, gy, batch);
    }

    /// `a[t][i] += b[t][i] * s[i]` for `rows` rows of width `m`.
    pub fn add_scaled_rows(&mut self, a: &Buffer, b: &Buffer, s: &Buffer, m: u32, rows: u32) {
        let pc = [m, m * rows];
        let (gx, gy) = groups_1d(m * rows, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.add_scaled_rows,
            &[a.buf, b.buf, s.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    pub fn add_scaled(&mut self, a: &Buffer, a_off: u64, b: &Buffer, b_off: u64, n: u32, scale: f32) {
        let pc = [off_u32(a_off), off_u32(b_off), n, scale.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.add_scaled,
            &[a.buf, b.buf],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            1,
            1,
        );
    }

    pub fn copy_buf_bytes(&mut self, src: &Buffer, dst: &Buffer, bytes: u64) {
        self.copy_buf_region(src, 0, dst, 0, bytes);
    }

    /// Transfer-queue copy of `bytes` from src[src_off..] to dst[dst_off..] (byte offsets), with
    /// compute <-> transfer barriers around it.
    /// Copies `bytes` of `src` to the start of `dst`, which the CPU reads, then writes `seq` to the word at `flag_off`:
    /// once the CPU sees it (`SharedBuffer::word`), the copy is there, while the GPU goes on with what follows.
    pub fn copy_and_signal(&mut self, src: &Buffer, dst: &Buffer, bytes: u64, flag_off: u64, seq: u32) {
        self.copy_buf_region(src, 0, dst, 0, bytes);
        unsafe {
            let dev = &self.ctx.device;
            let bar = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_WRITE)];
            for flag in [false, true] {
                if flag {
                    dev.cmd_fill_buffer(self.exec.cmd_buf, dst.buf, flag_off, 4, seq);
                }
                dev.cmd_pipeline_barrier(
                    self.exec.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &bar,
                    &[],
                    &[],
                );
            }
        }
    }

    /// Copies to a buffer that the CPU reads once the recording up to here has run.
    pub fn copy_to_host(&mut self, src: &Buffer, src_off: u64, dst: &crate::SharedBuffer, dst_off: u64, bytes: u64) {
        self.copy_buf_region(src, src_off, &dst.buf, dst_off, bytes);
        let bar = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &bar,
                &[],
                &[],
            );
        }
    }

    /// Fills `dst` with zeros (after a `flush`: nothing before it may still use the buffer).
    pub fn fill_zero(&mut self, dst: &Buffer) {
        unsafe { self.ctx.device.cmd_fill_buffer(self.exec.cmd_buf, dst.buf, 0, vk::WHOLE_SIZE, 0) };
    }

    pub fn copy_buf_region(&mut self, src: &Buffer, src_off: u64, dst: &Buffer, dst_off: u64, bytes: u64) {
        self.copy_buf_regions(&[(src, src_off, dst, dst_off, bytes)]);
    }

    /// Batches multiple `vkCmdCopyBuffer` regions under a single pre- and post-transfer barrier,
    /// avoiding per-slice GPU pipeline stalls when uploading several missed experts into VRAM.
    pub fn copy_buf_regions(&mut self, copies: &[(&Buffer, u64, &Buffer, u64, u64)]) {
        if !copies.iter().any(|c| c.4 > 0) {
            return;
        }
        self.q8_cache.clear();
        unsafe {
            let pre = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &pre,
                &[],
                &[],
            );
            for &(src, src_off, dst, dst_off, bytes) in copies {
                if bytes == 0 {
                    continue;
                }
                let reg = [vk::BufferCopy::default().src_offset(src_off).dst_offset(dst_off).size(bytes)];
                self.ctx.device.cmd_copy_buffer(self.exec.cmd_buf, src.buf, dst.buf, &reg);
            }
            let post = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &post,
                &[],
                &[],
            );
        }
    }

    pub fn zero_buf(&mut self, dst: &Buffer) {
        self.q8_cache.clear();
        unsafe {
            let pre = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &pre,
                &[],
                &[],
            );
            self.ctx.device.cmd_fill_buffer(self.exec.cmd_buf, dst.buf, 0, vk::WHOLE_SIZE, 0);
            let bar = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &bar,
                &[],
                &[],
            );
        }
    }

    pub fn copy(&mut self, src: &Buffer, s_off: u64, dst: &Buffer, d_off: u64, n: u32) {
        for (at, n) in pieces(n) {
            let pc = [off_u32(s_off + at), off_u32(d_off + at), n];
            self.dispatch_raw(
                &self.ctx.pipelines.copy,
                &[src.buf, dst.buf],
                bytemuck::cast_slice(&pc),
                n.div_ceil(256),
                1,
                1,
            );
        }
    }

    pub fn swiglu(&mut self, gate: &Buffer, g_off: u64, up: &Buffer, u_off: u64, out: &Buffer, o_off: u64, n: u32) {
        for (at, n) in pieces(n) {
            let pc = [off_u32(g_off + at), off_u32(u_off + at), off_u32(o_off + at), n];
            self.dispatch_raw(
                &self.ctx.pipelines.swiglu,
                &[gate.buf, up.buf, out.buf],
                bytemuck::cast_slice(&pc),
                n.div_ceil(256),
                1,
                1,
            );
        }
    }

    /// Clamped SwiGLU (`gpt-oss`): `out = (x / (1 + exp(-alpha * x))) * (y + 1)` with `x = min(gate, limit)`, `y = clamp(up, -limit, limit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_oai(
        &mut self,
        gate: &Buffer,
        g_off: u64,
        up: &Buffer,
        u_off: u64,
        out: &Buffer,
        o_off: u64,
        n: u32,
        alpha: f32,
        limit: f32,
    ) {
        for (at, n) in pieces(n) {
            let pc = [
                off_u32(g_off + at),
                off_u32(u_off + at),
                off_u32(o_off + at),
                n,
                alpha.to_bits(),
                limit.to_bits(),
            ];
            self.dispatch_raw(
                &self.ctx.pipelines.swiglu_oai,
                &[gate.buf, up.buf, out.buf],
                bytemuck::cast_slice(&pc),
                n.div_ceil(256),
                1,
                1,
            );
        }
    }

    /// Add per-expert bias: `y[y_off + s * m + col] += bias[ids[slot_base + s] * m + col]` for `s in 0..count`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_bias_id(&mut self, y: &Buffer, y_off: u64, bias: &Buffer, ids: &Buffer, slot_base: u32, count: u32, m: u32) {
        let pc = [off_u32(y_off), slot_base, m];
        self.dispatch_raw(
            &self.ctx.pipelines.add_bias_id,
            &[y.buf, bias.buf, ids.buf],
            bytemuck::cast_slice(&pc),
            m.div_ceil(256),
            count,
            1,
        );
    }

    /// Gated GELU: `out = gelu(gate) * up`, in the tanh form or (`erf`) the exact one.
    #[allow(clippy::too_many_arguments)]
    pub fn geglu(&mut self, gate: &Buffer, g_off: u64, up: &Buffer, u_off: u64, out: &Buffer, o_off: u64, n: u32, erf: bool) {
        let pipe = if erf {
            &self.ctx.pipelines.geglu_erf
        } else {
            &self.ctx.pipelines.geglu
        };
        for (at, n) in pieces(n) {
            let pc = [off_u32(g_off + at), off_u32(u_off + at), off_u32(o_off + at), n];
            self.dispatch_raw(pipe, &[gate.buf, up.buf, out.buf], bytemuck::cast_slice(&pc), n.div_ceil(256), 1, 1);
        }
    }

    /// Gated GELU over a fused gate|up projection (`rows` rows of `2 * ff` values): `out = gelu(gate) * up`.
    pub fn geglu_split(&mut self, gu: &Buffer, out: &Buffer, rows: u32, ff: u32) {
        let pc = [rows, ff];
        let (gx, gy) = groups_1d(rows * ff, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.geglu_split,
            &[gu.buf, out.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    /// In-place logit soft-capping `x = tanh(x / cap) * cap` over `x[off..off + n]`.
    pub fn softcap(&mut self, x: &Buffer, off: u64, n: u32, cap: f32) {
        for (at, n) in pieces(n) {
            let pc = [off_u32(off + at), n, cap.to_bits()];
            self.dispatch_raw(
                &self.ctx.pipelines.softcap,
                &[x.buf],
                bytemuck::cast_slice(&pc),
                n.div_ceil(256),
                1,
                1,
            );
        }
    }

    /// Gemma 4 per-layer inputs, see `ple_combine.comp`: `proj` / `out` are `[layer][tok_stride][d]`, `raw` is
    /// `[tok][n_layer * d]`; one workgroup per (layer, token).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_combine(
        &mut self,
        proj: &Buffer,
        raw: &Buffer,
        w: &Buffer,
        out: &Buffer,
        d: u32,
        n_layer: u32,
        tok_stride: u32,
        batch: u32,
        eps: f32,
        proj_scale: f32,
    ) {
        let pc = [
            d,
            n_layer,
            tok_stride,
            n_layer * d,
            eps.to_bits(),
            (d as f32).sqrt().to_bits(),
            proj_scale.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.ple_combine,
            &[proj.buf, raw.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_layer,
            batch,
            1,
        );
    }

    /// In-place `x[off..off + n] *= s`.
    pub fn scale(&mut self, x: &Buffer, off: u64, n: u32, s: f32) {
        for (at, n) in pieces(n) {
            let pc = [off_u32(off + at), n, s.to_bits()];
            self.dispatch_raw(
                &self.ctx.pipelines.scale,
                &[x.buf],
                bytemuck::cast_slice(&pc),
                n.div_ceil(256),
                1,
                1,
            );
        }
    }

    pub fn situ(&mut self, gu: &Buffer, gu_off: u64, out: &Buffer, o_off: u64, n_ff: u32, scale: f32, beta: f32, lin_beta: f32) {
        let pc = [
            off_u32(gu_off),
            off_u32(o_off),
            n_ff,
            scale.to_bits(),
            beta.to_bits(),
            lin_beta.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.situ,
            &[gu.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_ff.div_ceil(256),
            1,
            1,
        );
    }

    pub fn hc_sinkhorn(&mut self, mixes: &Buffer, params: &Buffer, out_hc: &Buffer, iters: u32, hc_eps: f32) {
        self.hc_sinkhorn_batch(mixes, params, out_hc, iters, hc_eps, 1);
    }

    pub fn hc_sinkhorn_batch(&mut self, mixes: &Buffer, params: &Buffer, out_hc: &Buffer, iters: u32, hc_eps: f32, batch: u32) {
        let pc = [iters, hc_eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.hc_sinkhorn,
            &[mixes.buf, params.buf, out_hc.buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    pub fn hc_mix(&mut self, streams: &Buffer, blk: &Buffer, hc: &Buffer, out: &Buffer, ne: u32, mode: u32) {
        self.hc_mix_batch(streams, blk, hc, out, ne, mode, 1);
    }

    pub fn hc_mix_batch(&mut self, streams: &Buffer, blk: &Buffer, hc: &Buffer, out: &Buffer, ne: u32, mode: u32, batch: u32) {
        let pc = [ne, mode];
        self.dispatch_raw(
            &self.ctx.pipelines.hc_mix,
            &[streams.buf, blk.buf, hc.buf, out.buf],
            bytemuck::cast_slice(&pc),
            ne.div_ceil(256),
            batch,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_yarn_mla(
        &mut self,
        q_full: &Buffer,
        kv_raw: &Buffer,
        kv_cache: &Buffer,
        nh: u32,
        key_dim: u32,
        nope: u32,
        n_rot: u32,
        latent: u32,
        pos: u32,
        kv_layer_off: u32,
        rope_base: f32,
        factor: f32,
        low: f32,
        high: f32,
        mscale: f32,
    ) {
        self.rope_yarn_mla_batch(
            q_full,
            kv_raw,
            kv_cache,
            nh,
            key_dim,
            nope,
            n_rot,
            latent,
            pos,
            kv_layer_off,
            rope_base,
            factor,
            low,
            high,
            mscale,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_yarn_mla_batch(
        &mut self,
        q_full: &Buffer,
        kv_raw: &Buffer,
        kv_cache: &Buffer,
        nh: u32,
        key_dim: u32,
        nope: u32,
        n_rot: u32,
        latent: u32,
        pos: u32,
        kv_layer_off: u32,
        rope_base: f32,
        factor: f32,
        low: f32,
        high: f32,
        mscale: f32,
        batch: u32,
    ) {
        let pc = [
            nh,
            key_dim,
            nope,
            n_rot,
            latent,
            pos,
            kv_layer_off,
            rope_base.to_bits(),
            factor.to_bits(),
            low.to_bits(),
            high.to_bits(),
            mscale.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.rope_yarn_mla,
            &[q_full.buf, kv_raw.buf, kv_cache.buf],
            bytemuck::cast_slice(&pc),
            nh + 1,
            batch,
            1,
        );
    }

    pub fn rope(
        &mut self,
        q: &Buffer,
        q_off: u64,
        k: &Buffer,
        k_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos: u32,
        freq_base: f32,
        mode: u32,
    ) {
        let pc = [
            off_u32(q_off),
            off_u32(k_off),
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            pos,
            mode,
            freq_base.to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.rope,
            &[q.buf, k.buf],
            bytemuck::cast_slice(&pc),
            n_heads + n_kv_heads,
            1,
            1,
        );
    }

    pub fn embed(&mut self, ty: WType, table: &Buffer, token: u32, out: &Buffer, out_off: u64, k: u32) {
        check_token(ty, table, token, k);
        let pc = [ty.ggml().id(), token, off_u32(out_off), k, ty.row_bytes(k), 0];
        self.dispatch_raw(
            &self.ctx.pipelines.embed,
            &[table.buf, out.buf, self.ctx.iq_buf, self.ctx.attn_scratch],
            bytemuck::cast_slice(&pc),
            k.div_ceil(256),
            1,
            1,
        );
    }

    /// Batched embedding lookup: writes `tokens.len()` rows of `k` floats to `out[out_off ..]`
    /// in a single dispatch, bit-identical per row to calling `embed` in a loop.
    pub fn embed_batch(&mut self, ty: WType, table: &Buffer, tokens: &[u32], out: &Buffer, out_off: u64, k: u32) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() == 1 {
            self.embed(ty, table, tokens[0], out, out_off, k);
            return;
        }
        for &t in tokens {
            check_token(ty, table, t, k);
        }
        let bytes = (tokens.len() as u64 * 4).next_multiple_of(256);
        if bytes > self.ctx.attn_scratch_bytes {
            for (b, &tok) in tokens.iter().enumerate() {
                self.embed(ty, table, tok, out, out_off + b as u64 * k as u64, k);
            }
            return;
        }
        if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
            self.barrier();
            self.scratch_cursor = 0;
        }
        let t_off = self.scratch_cursor;
        self.scratch_cursor += bytes;
        let scratch = self.ctx.attn_scratch;
        let data: &[u8] = bytemuck::cast_slice(tokens);
        unsafe {
            let pre = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &pre,
                &[],
                &[],
            );
            for (i, ch) in data.chunks(65536).enumerate() {
                self.ctx
                    .device
                    .cmd_update_buffer(self.exec.cmd_buf, scratch, t_off + (i * 65536) as u64, ch);
            }
            let post = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &post,
                &[],
                &[],
            );
        }
        let pc = [
            ty.ggml().id(),
            off_u32(t_off / 4),
            off_u32(out_off),
            k,
            ty.row_bytes(k),
            tokens.len() as u32,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.embed,
            &[table.buf, out.buf, self.ctx.iq_buf, scratch],
            bytemuck::cast_slice(&pc),
            k.div_ceil(256),
            tokens.len() as u32,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hadamard(
        &mut self,
        x: &Buffer,
        x_off: u64,
        signs: Option<&Buffer>,
        y: &Buffer,
        y_off: u64,
        k: u32,
        block_size: u32,
        batch: u32,
        inverse: bool,
        gdn_perm: Option<(u32, u32, u32)>,
    ) {
        debug_assert!(block_size.is_power_of_two() && block_size <= 1024 && k.is_multiple_of(block_size));
        let (nk, rep, hd) = gdn_perm.unwrap_or((0, 0, 0));
        let pc = [
            off_u32(x_off),
            off_u32(y_off),
            k,
            block_size,
            u32::from(signs.is_some()),
            u32::from(inverse),
            nk,
            rep,
            hd,
        ];
        let s_buf = signs.map_or(x.buf, |b| b.buf);
        self.dispatch_raw(
            &self.ctx.pipelines.hadamard,
            &[x.buf, s_buf, y.buf],
            bytemuck::cast_slice(&pc),
            k / block_size,
            batch,
            1,
        );
    }

    pub fn rms_norm_heads(&mut self, x: &Buffer, x_off: u64, w: &Buffer, n_heads: u32, head_dim: u32, eps: f32) {
        self.rms_norm_heads_batch(x, x_off, w, n_heads, head_dim, eps, 1);
    }
    pub fn rms_norm_heads_batch(&mut self, x: &Buffer, x_off: u64, w: &Buffer, n_heads: u32, head_dim: u32, eps: f32, batch: u32) {
        check_floats("a head norm", w, 0, head_dim as u64);
        let pc = [off_u32(x_off), n_heads, head_dim, eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.rms_norm_heads,
            &[x.buf, w.buf],
            bytemuck::cast_slice(&pc),
            n_heads,
            batch,
            1,
        );
    }

    pub fn shortconv_step(&mut self, bcx: &Buffer, cw: &Buffer, state: &Buffer, out: &Buffer, n_embd: u32, l_cache: u32) {
        self.shortconv_step_batch(bcx, cw, state, out, n_embd, l_cache, 1);
    }

    pub fn shortconv_step_batch(&mut self, bcx: &Buffer, cw: &Buffer, state: &Buffer, out: &Buffer, n_embd: u32, l_cache: u32, batch: u32) {
        assert!(
            (2..=9).contains(&l_cache),
            "conv kernels keep at most 8 history taps (l_cache = {l_cache})"
        );
        let pc = [n_embd, l_cache, batch];
        self.dispatch_raw(
            &self.ctx.pipelines.shortconv_step,
            &[bcx.buf, cw.buf, state.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_embd.div_ceil(256),
            1,
            1,
        );
    }

    /// `shortconv_step_batch` that also writes the state after each token but the last to `snap`, one state after another.
    #[allow(clippy::too_many_arguments)]
    pub fn shortconv_step_batch_snap(
        &mut self,
        bcx: &Buffer,
        cw: &Buffer,
        state: &Buffer,
        out: &Buffer,
        n_embd: u32,
        l_cache: u32,
        batch: u32,
        snap: &Buffer,
    ) {
        assert!(
            (2..=9).contains(&l_cache),
            "conv kernels keep at most 8 history taps (l_cache = {l_cache})"
        );
        let pc = [n_embd, l_cache, batch];
        self.dispatch_raw(
            &self.ctx.pipelines.shortconv_step_snap,
            &[bcx.buf, cw.buf, state.buf, out.buf, snap.buf],
            bytemuck::cast_slice(&pc),
            n_embd.div_ceil(256),
            1,
            1,
        );
    }

    pub fn ssm_conv_silu(&mut self, x: &Buffer, cw: &Buffer, state: &Buffer, out: &Buffer, channels: u32, k_conv: u32) {
        self.ssm_conv_silu_batch(x, cw, state, out, channels, k_conv, 1);
    }

    pub fn ssm_conv_silu_batch(&mut self, x: &Buffer, cw: &Buffer, state: &Buffer, out: &Buffer, channels: u32, k_conv: u32, batch: u32) {
        self.ssm_conv_silu_batch_snap(x, cw, state, out, channels, k_conv, batch, None);
    }

    /// `ssm_conv_silu_batch` on rows `row0 .. row0 + rows` of `x` and `out` (rows of several sequences in one step).
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv_silu_rows(
        &mut self,
        x: &Buffer,
        cw: &Buffer,
        state: &Buffer,
        out: &Buffer,
        channels: u32,
        k_conv: u32,
        row0: u32,
        rows: u32,
    ) {
        self.ssm_conv_silu_inner(x, cw, state, out, channels, k_conv, row0, rows, None);
    }

    /// `snap = Some((buf, n))`: also write the conv history after each token t < n to slot t of
    /// `buf` (MTP rollback points, slot = channels * (k_conv - 1) floats), without copies.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv_silu_batch_snap(
        &mut self,
        x: &Buffer,
        cw: &Buffer,
        state: &Buffer,
        out: &Buffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
        snap: Option<(&Buffer, u32)>,
    ) {
        self.ssm_conv_silu_inner(x, cw, state, out, channels, k_conv, 0, batch, snap);
    }

    #[allow(clippy::too_many_arguments)]
    fn ssm_conv_silu_inner(
        &mut self,
        x: &Buffer,
        cw: &Buffer,
        state: &Buffer,
        out: &Buffer,
        channels: u32,
        k_conv: u32,
        row0: u32,
        batch: u32,
        snap: Option<(&Buffer, u32)>,
    ) {
        assert!(
            (2..=9).contains(&k_conv),
            "conv kernels keep at most 8 history taps (k_conv = {k_conv})"
        );
        let (sb, sn) = snap.map_or((out.buf, 0), |(b, n)| (b.buf, n));
        let pc = [channels, k_conv, batch, sn, row0];
        let pipe = if k_conv == 4 {
            &self.ctx.pipelines.ssm_conv_silu_d3
        } else {
            &self.ctx.pipelines.ssm_conv_silu
        };
        self.dispatch_raw(
            pipe,
            &[x.buf, cw.buf, state.buf, out.buf, sb],
            bytemuck::cast_slice(&pc),
            channels.div_ceil(256),
            1,
            1,
        );
    }

    /// Mamba2 causal conv + bias + SiLU (Nemotron-H): input rows `x[t * x_stride + x_off ..][..channels]` (the xBC
    /// slice of the fused in_proj output), contiguous output rows of `channels`; `state` is `[channels][k_conv - 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_conv(
        &mut self,
        x: &Buffer,
        x_off: u32,
        x_stride: u32,
        cw: &Buffer,
        cb: &Buffer,
        state: &Buffer,
        out: &Buffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
    ) {
        self.mamba2_conv_snap(x, x_off, x_stride, cw, cb, state, out, channels, k_conv, batch, None, 0);
    }

    #[allow(clippy::too_many_arguments)]
    /// `row0`: first token row in `x` and `out` (without `snap` only).
    pub fn mamba2_conv_snap(
        &mut self,
        x: &Buffer,
        x_off: u32,
        x_stride: u32,
        cw: &Buffer,
        cb: &Buffer,
        state: &Buffer,
        out: &Buffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
        snap: Option<(&Buffer, u32)>,
        row0: u32,
    ) {
        assert!(
            (2..=9).contains(&k_conv),
            "mamba2_conv keeps at most 8 history taps (k_conv = {k_conv})"
        );
        let (snap_buf, snap_n) = match snap {
            Some((b, n)) if n > 0 => (b.buf, n),
            _ => (state.buf, 0u32),
        };
        let pc = [channels, k_conv, batch, x_stride, x_off, snap_n, row0];
        self.dispatch_raw(
            &self.ctx.pipelines.mamba2_conv,
            &[x.buf, cw.buf, cb.buf, state.buf, out.buf, snap_buf],
            bytemuck::cast_slice(&pc),
            channels.div_ceil(256),
            1,
            1,
        );
    }

    /// Mamba2 selective scan with the `D` skip and the `silu(z)` gate (Nemotron-H) over `batch` tokens.
    /// Small batches (or `head_dim` not a multiple of 16) use `mamba2_scan_tok` (32 lanes/row, no LDS or barriers);
    /// prefill batches use `mamba2_scan` (16 lanes/row, 16-token LDS staging).
    /// `xbc`: conv output rows `x | B | C` (stride `conv_ch`); `zxd`: fused in_proj rows (stride
    /// `in_w`, z at 0, dt at `d_inner + conv_ch`); `state`: `[n_head][head_dim][d_state]`; `y`: rows of `d_inner`.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_scan(
        &mut self,
        xbc: &Buffer,
        zxd: &Buffer,
        dt_b: &Buffer,
        a: &Buffer,
        d: &Buffer,
        state: &Buffer,
        y: &Buffer,
        d_inner: u32,
        conv_ch: u32,
        in_w: u32,
        n_head: u32,
        n_group: u32,
        d_state: u32,
        batch: u32,
    ) {
        self.mamba2_scan_snap(
            xbc, zxd, dt_b, a, d, state, y, d_inner, conv_ch, in_w, n_head, n_group, d_state, batch, None, 0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_scan_snap(
        &mut self,
        xbc: &Buffer,
        zxd: &Buffer,
        dt_b: &Buffer,
        a: &Buffer,
        d: &Buffer,
        state: &Buffer,
        y: &Buffer,
        d_inner: u32,
        conv_ch: u32,
        in_w: u32,
        n_head: u32,
        n_group: u32,
        d_state: u32,
        batch: u32,
        snap: Option<(&Buffer, u32)>,
        row0: u32,
    ) {
        let head_dim = d_inner / n_head;
        assert!(
            head_dim <= 64 && d_state <= 128 && d_state.is_multiple_of(4) && n_head.is_multiple_of(n_group),
            "mamba2_scan: head_dim {head_dim} > 64 or d_state {d_state} unsupported"
        );
        let (snap_buf, snap_n) = match snap {
            Some((b, n)) if n > 0 => (b.buf, n),
            _ => (state.buf, 0u32),
        };
        if snap_n > 0 || row0 > 0 || batch < 16 || !head_dim.is_multiple_of(16) {
            let pc = [d_inner, conv_ch, in_w, n_head, n_group, d_state, head_dim, batch, snap_n, row0];
            self.dispatch_raw(
                &self.ctx.pipelines.mamba2_scan_tok,
                &[xbc.buf, zxd.buf, dt_b.buf, a.buf, d.buf, state.buf, y.buf, snap_buf],
                bytemuck::cast_slice(&pc),
                d_inner.div_ceil(8),
                1,
                1,
            );
        } else {
            let pc = [d_inner, conv_ch, in_w, n_head, n_group, d_state, head_dim, batch];
            self.dispatch_raw(
                &self.ctx.pipelines.mamba2_scan,
                &[xbc.buf, zxd.buf, dt_b.buf, a.buf, d.buf, state.buf, y.buf],
                bytemuck::cast_slice(&pc),
                d_inner / 16,
                1,
                1,
            );
        }
    }

    pub fn deltanet_step(
        &mut self,
        qkv: &Buffer,
        alpha: &Buffer,
        beta: &Buffer,
        dt_bias: &Buffer,
        ssm_a: &Buffer,
        state: &Buffer,
        out: &Buffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
    ) {
        self.deltanet_step_batch(qkv, alpha, beta, dt_bias, ssm_a, state, out, n_k_heads, n_v_heads, head_dim, eps, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step_batch(
        &mut self,
        qkv: &Buffer,
        alpha: &Buffer,
        beta: &Buffer,
        dt_bias: &Buffer,
        ssm_a: &Buffer,
        state: &Buffer,
        out: &Buffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
    ) {
        self.deltanet_step_batch_snap(
            qkv, alpha, beta, dt_bias, ssm_a, state, out, n_k_heads, n_v_heads, head_dim, eps, batch, None,
        );
    }

    /// `snap = Some((buf, n))` (batches < 16 only): also write the recurrent state after each token
    /// t < n to slot t of `buf` (MTP rollback points, slot = n_v_heads * head_dim^2 floats).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step_batch_snap(
        &mut self,
        qkv: &Buffer,
        alpha: &Buffer,
        beta: &Buffer,
        dt_bias: &Buffer,
        ssm_a: &Buffer,
        state: &Buffer,
        out: &Buffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        snap: Option<(&Buffer, u32)>,
    ) {
        self.deltanet_step_batch_ext(
            qkv, alpha, beta, dt_bias, ssm_a, state, out, n_k_heads, n_v_heads, head_dim, eps, batch, snap, 0,
        );
    }

    /// Extended `deltanet_step_batch_snap`: `snap = Some((dst, u32::MAX))` enables double-buffer mode
    /// (reads `state` without modifying it and writes only the final state to `dst`), and `ab_stride > 0`
    /// reads interleaved `[beta(vh), alpha(vh)]` rows from `beta` with that stride.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step_batch_ext(
        &mut self,
        qkv: &Buffer,
        alpha: &Buffer,
        beta: &Buffer,
        dt_bias: &Buffer,
        ssm_a: &Buffer,
        state: &Buffer,
        out: &Buffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        snap: Option<(&Buffer, u32)>,
        ab_stride: u32,
    ) {
        assert!(head_dim <= 128, "deltanet_step supports head_dim <= 128 (got {head_dim})");
        if batch < 16 || !head_dim.is_multiple_of(32) {
            // Decode / MTP verify: 8 rows (32-lane clusters) per workgroup, 16 with `OCAK_VK_DELTANET_SG16`; no token
            // staging.
            let (sb, sn) = snap.map_or((out.buf, 0), |(b, n)| (b.buf, n));
            let pc = [n_k_heads, n_v_heads, head_dim, eps.to_bits(), batch, sn, ab_stride];
            let bufs = [qkv.buf, alpha.buf, beta.buf, dt_bias.buf, ssm_a.buf, state.buf, out.buf, sb];
            self.dispatch_raw(
                &self.ctx.pipelines.deltanet_step_tok,
                &bufs,
                bytemuck::cast_slice(&pc),
                (n_v_heads * head_dim).div_ceil(self.ctx.pipelines.deltanet_tok_rows),
                1,
                1,
            );
            return;
        }
        assert!(
            snap.is_none() && ab_stride == 0,
            "deltanet snapshots/interleaved ab are only supported for batches < 16"
        );
        let pc = [n_k_heads, n_v_heads, head_dim, eps.to_bits(), batch];
        let bufs = [qkv.buf, alpha.buf, beta.buf, dt_bias.buf, ssm_a.buf, state.buf, out.buf];
        // 32 state rows (8-lane clusters) per 256-thread workgroup.
        let pipe = if head_dim == 128 && batch >= 256 && crate::select::deltanet_chunk() {
            &self.ctx.pipelines.deltanet_chunk_128
        } else if head_dim == 128 {
            &self.ctx.pipelines.deltanet_step_128
        } else {
            &self.ctx.pipelines.deltanet_step
        };
        self.dispatch_raw(pipe, &bufs, bytemuck::cast_slice(&pc), (n_v_heads * head_dim).div_ceil(32), 1, 1);
    }

    pub fn gated_rms_norm(&mut self, x: &Buffer, w: &Buffer, z: &Buffer, out: &Buffer, n_heads: u32, head_dim: u32, eps: f32) {
        self.gated_rms_norm_batch(x, w, z, out, n_heads, head_dim, eps, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_rms_norm_batch(
        &mut self,
        x: &Buffer,
        w: &Buffer,
        z: &Buffer,
        out: &Buffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
    ) {
        let pc = [n_heads, head_dim, eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.gated_rms_norm,
            &[x.buf, w.buf, z.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_heads,
            batch,
            1,
        );
    }

    /// Qwen4 hyper-connection gate split: `lo = silu(li[..n_lo] * inv)`, `inj = li[n_lo..n_lo + n_inj] * inv`.
    pub fn hc_lo(&mut self, li: &Buffer, lo: &Buffer, inj: &Buffer, n_lo: u32, n_inj: u32, inv: f32) {
        self.hc_lo_batch(li, lo, inj, n_lo, n_inj, inv, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_lo_batch(&mut self, li: &Buffer, lo: &Buffer, inj: &Buffer, n_lo: u32, n_inj: u32, inv: f32, batch: u32) {
        let pc = [n_lo, n_inj, inv.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.hc_lo,
            &[li.buf, lo.buf, inj.buf],
            bytemuck::cast_slice(&pc),
            (n_lo + n_inj).div_ceil(64),
            batch,
            1,
        );
    }

    /// SenseNova Loop's two residual streams (see `two_streams.comp`): what `flags` (`TWO_STREAMS_*`) says, for `batch`
    /// rows of width `n`. `router` is the (weight, bias) of the next block's router.
    #[allow(clippy::too_many_arguments)]
    pub fn two_streams(
        &mut self,
        streams: &Buffer,
        x: &Buffer,
        out: &Buffer,
        coef: &Buffer,
        router: Option<(&Buffer, &Buffer)>,
        n: u32,
        flags: u32,
        iterations: u32,
        pre_scale: f32,
        batch: u32,
    ) {
        let (w, b) = router.unwrap_or((out, out));
        self.dispatch_raw(
            &self.ctx.pipelines.two_streams,
            &[streams.buf, x.buf, out.buf, coef.buf, w.buf, b.buf],
            bytemuck::cast_slice(&[n, flags, iterations, pre_scale.to_bits()]),
            1,
            batch,
            1,
        );
    }

    /// Raon-1's four residual streams (see `helmert_streams.comp`); `flags` as in `two_streams`. `router` is the weight
    /// and the 17 bias + 4 scale values of the next block's router.
    #[allow(clippy::too_many_arguments)]
    pub fn helmert_streams(
        &mut self,
        streams: &Buffer,
        x: &Buffer,
        out: &Buffer,
        coef: &Buffer,
        router: Option<(&Buffer, &Buffer)>,
        n: u32,
        flags: u32,
        eps: f32,
        magnitude: f32,
        batch: u32,
    ) {
        let (w, b) = router.unwrap_or((out, out));
        self.dispatch_raw(
            &self.ctx.pipelines.helmert_streams,
            &[streams.buf, x.buf, out.buf, coef.buf, w.buf, b.buf],
            bytemuck::cast_slice(&[n, flags, eps.to_bits(), magnitude.to_bits()]),
            1,
            batch,
            1,
        );
    }

    /// GigaChat 4's gated RMS norm (`gated_norm.comp`) of `batch` rows of `x` from `row0` on, each the first `n` of
    /// `stride` values. `norm` is the weight, the gate's up `[16][n]` and down `[n][16]` matrix. `add`: add the result to
    /// `out`, whose rows have `out_stride` values, instead of storing it.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(
        &mut self,
        x: &Buffer,
        [w, up, down]: [&Buffer; 3],
        out: &Buffer,
        (n, stride, out_stride): (u32, u32, u32),
        row0: u32,
        add: bool,
        eps: f32,
        mul: f32,
        batch: u32,
    ) {
        self.dispatch_raw(
            &self.ctx.pipelines.gated_norm,
            &[x.buf, w.buf, up.buf, down.buf, out.buf],
            bytemuck::cast_slice(&[n, stride, out_stride, row0, add as u32, eps.to_bits(), mul.to_bits()]),
            1,
            batch,
            1,
        );
    }

    /// `out = act(gate, up)` over `n` values: SiTU with the bounds `a` and `lin`, or, for `lin == 0`, SwiGLU of inputs
    /// clamped to `a` (`glu_limited.comp`).
    pub fn glu_limited(&mut self, gate: &Buffer, up: &Buffer, out: &Buffer, n: u32, a: f32, lin: f32) {
        let groups = n.div_ceil(256);
        self.dispatch_raw(
            &self.ctx.pipelines.glu_limited,
            &[gate.buf, up.buf, out.buf],
            bytemuck::cast_slice(&[n, a.to_bits(), lin.to_bits()]),
            groups.min(65535),
            groups.div_ceil(65535),
            1,
        );
    }

    /// `mixed[d] = mean_s xn[s][d] * sigmoid(gate[s][d])` over `hc` streams of `n` values.
    pub fn hc_gate_mix(&mut self, xn: &Buffer, gate: &Buffer, mixed: &Buffer, n: u32, hc: u32) {
        self.hc_gate_mix_batch(xn, gate, mixed, n, hc, 1);
    }

    pub fn hc_gate_mix_batch(&mut self, xn: &Buffer, gate: &Buffer, mixed: &Buffer, n: u32, hc: u32, batch: u32) {
        let pc = [n, hc];
        self.dispatch_raw(
            &self.ctx.pipelines.hc_gate_mix,
            &[xn.buf, gate.buf, mixed.buf],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            batch,
            1,
        );
    }

    /// `hc_gate_mix_batch` plus fused Q8 quantization of the mixed rows into the q8 scratch
    /// (same blocks/formulas as quantize_q8_mode, cache-seeded for the following matmuls).
    /// Falls back to plain gate_mix when the int8 path cannot quantize this shape or Q256 is on.
    pub fn hc_gate_mix_quant(&mut self, xn: &Buffer, gate: &Buffer, mixed: &Buffer, n: u32, hc: u32, batch: u32) {
        let total = batch as u64 * n as u64;
        let bytes = (total + total / 2).next_multiple_of(256);
        if crate::select::prefill_q256() || !self.mmq || !self.mmq_prefill || !n.is_multiple_of(32) || bytes > self.ctx.q8_scratch_bytes {
            self.hc_gate_mix_batch(xn, gate, mixed, n, hc, batch);
            return;
        }
        if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
            self.barrier();
            self.q8_restart();
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let pc = [n, hc, q_off as u32, ((q_off + total) / 16) as u32];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(
            &self.ctx.pipelines.hc_gate_mix_quant,
            &[xn.buf, gate.buf, mixed.buf, q8, q8],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            batch,
            1,
        );
        self.q8_cache_put((mixed.buf, 0, n, batch, q_off));
    }

    /// Qwen4 PLE gate: `g[t][s][:] = value[t][:] * sigmoid(signed-sqrt(dot(keyn, queryn) / sqrt(n)))` for `batch` tokens of `hc` streams.
    pub fn ple_gate(&mut self, keyn: &Buffer, queryn: &Buffer, value: &Buffer, g: &Buffer, n: u32, hc: u32, batch: u32) {
        let pc = [n, hc];
        self.dispatch_raw(
            &self.ctx.pipelines.ple_gate,
            &[keyn.buf, queryn.buf, value.buf, g.buf],
            bytemuck::cast_slice(&pc),
            hc,
            batch,
            1,
        );
    }

    /// Qwen4 PLE dilated depthwise conv over `[hist (hl rows); cur (batch rows)]` plus the residual update.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &mut self,
        hist: &Buffer,
        cur: &Buffer,
        w: &Buffer,
        g: &Buffer,
        res: &Buffer,
        ch: u32,
        kern: u32,
        dil: u32,
        batch: u32,
    ) {
        let pc = [ch, kern, dil, (kern - 1) * dil];
        self.dispatch_raw(
            &self.ctx.pipelines.ple_conv,
            &[hist.buf, cur.buf, w.buf, g.buf, res.buf],
            bytemuck::cast_slice(&pc),
            ch.div_ceil(256),
            batch,
            1,
        );
    }

    /// `res[s][d] += block[d] * 2 * sigmoid(inj[s])`.
    pub fn hc_combine(&mut self, res: &Buffer, block: &Buffer, inj: &Buffer, n: u32, hc: u32) {
        self.hc_combine_batch(res, block, inj, n, hc, 1);
    }

    pub fn hc_combine_batch(&mut self, res: &Buffer, block: &Buffer, inj: &Buffer, n: u32, hc: u32, batch: u32) {
        let pc = [n, hc];
        let (pipe, gx) = if n.is_multiple_of(4) {
            (&self.ctx.pipelines.hc_combine4, (n * hc / 4).div_ceil(256))
        } else {
            (&self.ctx.pipelines.hc_combine, (n * hc).div_ceil(256))
        };
        self.dispatch_raw(pipe, &[res.buf, block.buf, inj.buf], bytemuck::cast_slice(&pc), gx, batch, 1);
    }

    /// `hc_combine_batch` on the block `a + b` (the two expert outputs summed on the fly).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_add_batch(&mut self, res: &Buffer, a: &Buffer, b: &Buffer, inj: &Buffer, n: u32, hc: u32, batch: u32) {
        let pc = [n, hc];
        let (pipe, gx) = if n.is_multiple_of(4) {
            (&self.ctx.pipelines.hc_combine_add4, (n * hc / 4).div_ceil(256))
        } else {
            (&self.ctx.pipelines.hc_combine_add, (n * hc).div_ceil(256))
        };
        self.dispatch_raw(pipe, &[res.buf, a.buf, b.buf, inj.buf], bytemuck::cast_slice(&pc), gx, batch, 1);
    }

    /// Gated per-head RMS norm with a sigmoid output gate (Qwen4); `gated_rms_norm` uses silu.
    pub fn gated_rms_norm_sigmoid(&mut self, x: &Buffer, w: &Buffer, z: &Buffer, out: &Buffer, n_heads: u32, head_dim: u32, eps: f32) {
        self.gated_rms_norm_sigmoid_batch(x, w, z, out, n_heads, head_dim, eps, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_rms_norm_sigmoid_batch(
        &mut self,
        x: &Buffer,
        w: &Buffer,
        z: &Buffer,
        out: &Buffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
    ) {
        let pc = [n_heads, head_dim, eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.gated_rms_norm_sig,
            &[x.buf, w.buf, z.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n_heads,
            batch,
            1,
        );
    }

    /// Qwen4 indexer: pools blocks `b_lo..b_lo + n_blocks` of `kpool` raw indexer keys (mean, RMS norm with `w`,
    /// rotary on the first `n_rot` dims at the block's first position, taken from `pos3` as a multimodal triple per
    /// cache position) into `pooled`.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_pool(
        &mut self,
        raw: &Buffer,
        w: &Buffer,
        pooled: &Buffer,
        pos3: &Buffer,
        b_lo: u32,
        n_blocks: u32,
        kpool: u32,
        dim: u32,
        n_rot: u32,
        base: f32,
        eps: f32,
        sections: [u32; 3],
    ) {
        self.idx_pool_ext(
            raw, w, pooled, pos3, b_lo, n_blocks, kpool, dim, n_rot, base, eps, sections, 0, false,
        );
    }

    /// Extended `idx_pool` supporting ring-buffered `raw` (`raw_ring_toks > 0`) and packed FP16 `pooled` (`pooled_f16`).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_pool_ext(
        &mut self,
        raw: &Buffer,
        w: &Buffer,
        pooled: &Buffer,
        pos3: &Buffer,
        b_lo: u32,
        n_blocks: u32,
        kpool: u32,
        dim: u32,
        n_rot: u32,
        base: f32,
        eps: f32,
        sections: [u32; 3],
        raw_ring_toks: u32,
        pooled_f16: bool,
    ) {
        assert_eq!(dim, 128, "idx_pool is written for 128-wide indexer keys");
        let pc = [
            b_lo,
            kpool,
            dim,
            n_rot,
            base.to_bits(),
            eps.to_bits(),
            sections[0],
            sections[1],
            sections[2],
            raw_ring_toks,
        ];
        let pipe = if pooled_f16 {
            &self.ctx.pipelines.idx_pool_f16
        } else {
            &self.ctx.pipelines.idx_pool
        };
        self.dispatch_raw(
            pipe,
            &[raw.buf, w.buf, pooled.buf, pos3.buf],
            bytemuck::cast_slice(&pc),
            n_blocks,
            1,
            1,
        );
    }

    /// Qwen4 indexer selection for `batch` tokens at `pos0..`: top `top` pooled blocks per token into `ids`/`cnt`.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk(
        &mut self,
        q: &Buffer,
        pooled: &Buffer,
        score: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        pos0: u32,
        kpool: u32,
        top: u32,
        n_heads: u32,
        dim: u32,
        stride: u32,
        wscale: f32,
        batch: u32,
    ) {
        self.idx_topk_ext(
            q, pooled, score, ids, cnt, pos0, kpool, top, n_heads, dim, stride, wscale, batch, false,
        );
    }

    /// Extended `idx_topk` supporting packed FP16 `pooled` keys (`pooled_f16`) and dynamic `score` row slicing.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk_ext(
        &mut self,
        q: &Buffer,
        pooled: &Buffer,
        score: &Buffer,
        ids: &Buffer,
        cnt: &Buffer,
        pos0: u32,
        kpool: u32,
        top: u32,
        n_heads: u32,
        dim: u32,
        stride: u32,
        wscale: f32,
        batch: u32,
        pooled_f16: bool,
    ) {
        assert!(
            n_heads * dim <= 1024 && n_heads <= 8,
            "idx_topk keeps q in 1024 floats of shared memory and at most 8 heads"
        );
        // Scores first, spread over (tokens, 64-block tiles) so concurrent workgroups share
        // pooled-key tiles in L2; the last token sees the most blocks. The score buffer holds
        // at most `score.size() / (4 * stride)` token rows (bounded <= 64 MiB), so long batches loop over slices.
        let buf_rows = (score.size() / 4 / (stride as u64).max(1)).max(1);
        let slice = (crate::select::idx_score_slice() as u64).min(buf_rows).max(1) as u32;
        let mut base = 0u32;
        while base < batch {
            let len = slice.min(batch - base);
            let pc = [pos0 + base, kpool, top, n_heads, dim, stride, wscale.to_bits(), base];
            let nv_max = (pos0 + base + len) / kpool;
            if nv_max > top {
                // Register-q variant for the Qwen4 indexer shape (4 heads x 128 dims); same scores. Picked where the
                // driver reports 64-wide subgroups (RADV); the shader still handles a 32-wide launch.
                let nh4 = n_heads == 4 && dim == 128 && self.ctx.subgroup_size == 64;
                let score_pipe = match (pooled_f16, nh4) {
                    (true, true) => &self.ctx.pipelines.idx_score4_f16,
                    (true, false) => &self.ctx.pipelines.idx_score_f16,
                    (false, true) => &self.ctx.pipelines.idx_score4,
                    (false, false) => &self.ctx.pipelines.idx_score,
                };
                self.dispatch_raw(
                    score_pipe,
                    &[q.buf, pooled.buf, score.buf, ids.buf, cnt.buf],
                    bytemuck::cast_slice(&pc),
                    len,
                    nv_max.div_ceil(64),
                    1,
                );
                self.dep_barrier();
            }
            self.dispatch_raw(
                &self.ctx.pipelines.idx_topk,
                &[q.buf, pooled.buf, score.buf, ids.buf, cnt.buf],
                bytemuck::cast_slice(&pc),
                len,
                1,
                1,
            );
            if base + len < batch {
                self.dep_barrier();
            }
            base += len;
        }
    }

    /// Resolves sparse-attention KV pages (`ids`/`cnt` + tail + `dirty_lo..=dirty_hi`) into the VRAM
    /// RBA bank (`pt_vram` / `state`) and writes `(logical_page, bank_slot)` misses/refreshes to `misses`.
    #[allow(clippy::too_many_arguments)]
    pub fn rba_resolve(
        &mut self,
        ids: &Buffer,
        cnt: &Buffer,
        pt_vram: &Buffer,
        state: &Buffer,
        misses: &Buffer,
        pos0: u32,
        bt: u32,
        kpool: u32,
        top: u32,
        n_slots: u32,
        cap_pages: u32,
        dirty_lo: u32,
        dirty_hi: u32,
    ) {
        self.rba_resolve_at(
            ids, cnt, pt_vram, state, misses, pos0, 0, bt, kpool, top, n_slots, cap_pages, dirty_lo, dirty_hi,
        );
    }

    /// `rba_resolve` for token slice `tok_off .. tok_off + bt` inside a larger chunk's `ids`/`cnt` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rba_resolve_at(
        &mut self,
        ids: &Buffer,
        cnt: &Buffer,
        pt_vram: &Buffer,
        state: &Buffer,
        misses: &Buffer,
        pos0: u32,
        tok_off: u32,
        bt: u32,
        kpool: u32,
        top: u32,
        n_slots: u32,
        cap_pages: u32,
        dirty_lo: u32,
        dirty_hi: u32,
    ) {
        self.rba_resolve_checked(
            ids, cnt, pt_vram, state, misses, pos0, tok_off, bt, kpool, top, n_slots, cap_pages, dirty_lo, dirty_hi, 0,
        );
    }

    /// `rba_resolve_at` with explicit `overflow_mode`:
    /// - `0`: Phase 1 GTT fallback (unadmitted misses stay `u32::MAX` for `kv_cold[log_page]`).
    /// - `1`: Phase 2 strict abort (`bt <= 4`: writes `misses[0] = u32::MAX` with 0 mutations if
    ///   `nm_total > MAX_MISSES || nm_total > n_untouched`).
    /// - `2`: Phase 2 staged-overflow prefill (`bt > 4`: aborts only if `nm_total > MAX_MISSES`;
    ///   admits `min(nm_total, n_untouched)` into VRAM and tags remaining misses with
    ///   `0x80000000u | k` in `pt_vram` and `misses[]` for temporary `overflow_stage[k]` reads).
    #[allow(clippy::too_many_arguments)]
    pub fn rba_resolve_checked(
        &mut self,
        ids: &Buffer,
        cnt: &Buffer,
        pt_vram: &Buffer,
        state: &Buffer,
        misses: &Buffer,
        pos0: u32,
        tok_off: u32,
        bt: u32,
        kpool: u32,
        top: u32,
        n_slots: u32,
        cap_pages: u32,
        dirty_lo: u32,
        dirty_hi: u32,
        overflow_mode: u32,
    ) {
        assert!(bt > 0 && bt != u32::MAX && n_slots <= 2048);
        let pc = [pos0, bt, kpool, top, n_slots, cap_pages, dirty_lo, dirty_hi, tok_off, overflow_mode];
        self.dispatch_raw(
            &self.ctx.pipelines.rba_resolve,
            &[ids.buf, cnt.buf, pt_vram.buf, state.buf, misses.buf],
            bytemuck::cast_slice(&pc),
            1,
            1,
            1,
        );
    }

    /// Restores the `ov_count` temporary tagged overflow entries (`0x80000000u | k`) listed at
    /// `misses[1 + 2 * ov_start ..]` back to `u32::MAX` (`UNMAPPED`) in `pt_vram[]`.
    pub fn rba_clear_overflow(&mut self, pt_vram: &Buffer, misses: &Buffer, ov_start: u32, ov_count: u32, cap_pages: u32) {
        if ov_count == 0 {
            return;
        }
        let pc = [0u32, u32::MAX, 0u32, 0u32, 0u32, cap_pages, ov_start, ov_count, 0u32, 0u32];
        self.dispatch_raw(
            &self.ctx.pipelines.rba_resolve,
            &[misses.buf, misses.buf, pt_vram.buf, misses.buf, misses.buf],
            bytemuck::cast_slice(&pc),
            1,
            1,
            1,
        );
    }

    /// Invalidates all RBA VRAM bank slots holding logical page >= `from_page` (`0` clears the bank).
    pub fn rba_invalidate(&mut self, pt_vram: &Buffer, state: &Buffer, from_page: u32, n_slots: u32, cap_pages: u32) {
        assert!(n_slots <= 2048);
        let pc = [0u32, 0u32, 0u32, 0u32, n_slots, cap_pages, from_page, 0u32, 0u32, 0u32];
        self.dispatch_raw(
            &self.ctx.pipelines.rba_resolve,
            &[state.buf, state.buf, pt_vram.buf, state.buf, state.buf],
            bytemuck::cast_slice(&pc),
            1,
            1,
            1,
        );
    }

    /// Copies the `(logical_page, bank_slot)` KV pages listed in `misses` from `kv_cold` (Host GTT)
    /// into `kv_bank` (VRAM). Dispatches `max_copies` workgroups; surplus groups exit immediately.
    pub fn rba_admit(&mut self, misses: &Buffer, kv_cold: &Buffer, kv_bank: &Buffer, page_vec4: u32, max_copies: u32) {
        if max_copies == 0 {
            return;
        }
        let pc = [page_vec4, 0u32, 0u32, 0u32, page_vec4];
        self.dispatch_raw(
            &self.ctx.pipelines.rba_admit,
            &[misses.buf, kv_cold.buf, kv_bank.buf],
            bytemuck::cast_slice(&pc),
            max_copies,
            1,
            1,
        );
    }

    /// Copies `count` sequential pages staged at 4K-aligned stride `src_stride_vec4` inside `stage_buf`
    /// into the bank slots listed in `misses[base_j .. base_j + count]` (Phase 2 NVMe backing).
    #[allow(clippy::too_many_arguments)]
    pub fn rba_admit_staged(
        &mut self,
        misses: &Buffer,
        stage_buf: &Buffer,
        kv_bank: &Buffer,
        page_vec4: u32,
        src_stride_vec4: u32,
        base_j: u32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let pc = [page_vec4, 1u32, base_j, count, src_stride_vec4];
        self.dispatch_raw(
            &self.ctx.pipelines.rba_admit,
            &[misses.buf, stage_buf.buf, kv_bank.buf],
            bytemuck::cast_slice(&pc),
            count,
            1,
            1,
        );
    }

    /// LayerNorm of `rows` rows of `n` (even, at most 256) floats into packed f16 rows, from row `out_row` of `out` on.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_rows_f16(
        &mut self,
        x: &Buffer,
        x_off: u64,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        out_row: u32,
        n: u32,
        rows: u32,
        eps: f32,
    ) {
        assert!(
            n <= 256 && n.is_multiple_of(2),
            "layernorm_rows_f16 packs rows of at most 256 floats"
        );
        let pc = [off_u32(x_off), off_u32(out_row as u64 * n as u64), n, eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.layernorm_rows_f16,
            &[x.buf, w.buf, b.buf, out.buf],
            bytemuck::cast_slice(&pc),
            rows,
            1,
            1,
        );
    }

    /// Scores of NemoChonk's indexer: for token rows `row..row + n` (at `pos..`) of `q` and `weight` (one weight per head),
    /// every position up to the token's own, as order keys from row `s.score_row` of `s.score` on. Needs a barrier before `idx_pick`.
    pub fn idx_score_signed(&mut self, q: &Buffer, weight: &Buffer, keys: &Buffer, s: &IdxPick<'_>, pos: u32, row: u32, n: u32) {
        assert!(
            s.n_heads * s.dim <= 1024 && s.n_heads <= 8,
            "the indexer shaders hold at most 1024 floats and 8 heads"
        );
        if pos + n <= s.top {
            return;
        }
        let pipe = if s.n_heads == 4 && s.dim == 128 && self.ctx.subgroup_size == 64 {
            &self.ctx.pipelines.idx_score4_signed
        } else {
            &self.ctx.pipelines.idx_score_signed
        };
        self.dispatch_at(
            pipe,
            &[q.buf, keys.buf, s.score.buf, weight.buf, s.cnt.buf],
            &[0, 0, s.score_off()],
            bytemuck::cast_slice(&s.pc(pos, row)),
            n,
            (pos + n).div_ceil(64),
            1,
        );
    }

    /// The best `s.top` positions of those rows into `s.ids` / `s.cnt` (all of them while there are no more).
    pub fn idx_pick(&mut self, s: &IdxPick<'_>, pos: u32, row: u32, n: u32) {
        self.dispatch_at(
            &self.ctx.pipelines.idx_topk_signed,
            &[s.ids.buf, s.ids.buf, s.score.buf, s.ids.buf, s.cnt.buf],
            &[0, 0, s.score_off()],
            bytemuck::cast_slice(&s.pc(pos, row)),
            n,
            1,
            1,
        );
    }

    pub fn split_qg(&mut self, qg: &Buffer, q: &Buffer, g: &Buffer, n_heads: u32, head_dim: u32) {
        self.split_qg_batch(qg, q, g, n_heads, head_dim, 1);
    }

    pub fn split_qg_batch(&mut self, qg: &Buffer, q: &Buffer, g: &Buffer, n_heads: u32, head_dim: u32, batch: u32) {
        let pc = [n_heads, head_dim];
        let total = n_heads * head_dim;
        self.dispatch_raw(
            &self.ctx.pipelines.split_qg,
            &[qg.buf, q.buf, g.buf],
            bytemuck::cast_slice(&pc),
            total.div_ceil(256),
            batch,
            1,
        );
    }

    pub fn mul_sigmoid(&mut self, x: &Buffer, g: &Buffer, n: u32) {
        let pc = [n];
        self.dispatch_raw(
            &self.ctx.pipelines.mul_sigmoid,
            &[x.buf, g.buf],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            1,
            1,
        );
    }

    pub fn mul_head_sigmoid(&mut self, x: &Buffer, g: &Buffer, n_heads: u32, head_dim: u32) {
        self.mul_head_sigmoid_batch(x, g, n_heads, head_dim, 1);
    }

    pub fn mul_head_sigmoid_batch(&mut self, x: &Buffer, g: &Buffer, n_heads: u32, head_dim: u32, batch: u32) {
        let pc = [n_heads, head_dim];
        self.dispatch_raw(
            &self.ctx.pipelines.mul_head_sigmoid,
            &[x.buf, g.buf],
            bytemuck::cast_slice(&pc),
            (n_heads * head_dim).div_ceil(256),
            batch,
            1,
        );
    }

    pub fn rope_ext(
        &mut self,
        q: &Buffer,
        q_off: u64,
        k: &Buffer,
        k_off: u64,
        factors: &Buffer,
        use_factors: bool,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos: u32,
        freq_base: f32,
        mode: u32,
    ) {
        self.rope_ext_batch(
            q,
            q_off,
            k,
            k_off,
            factors,
            use_factors,
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            pos,
            freq_base,
            mode,
            1,
        );
    }
    /// `rope_imrope` for `batch` tokens whose (t, h, w) ids are in `pos` (`[batch][3]` i32); e = 0.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_imrope_batch(
        &mut self,
        q: &Buffer,
        q_off: u64,
        k: &Buffer,
        k_off: u64,
        pos: &Buffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        sections: [u32; 4],
        in_order: bool,
        freq_base: f32,
        batch: u32,
    ) {
        let pc = [
            off_u32(q_off),
            off_u32(k_off),
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            freq_base.to_bits(),
            sections[0],
            sections[1],
            sections[2],
            sections.iter().sum::<u32>().max(1),
        ];
        self.dispatch_raw(
            if in_order {
                &self.ctx.pipelines.rope_mrope_batch
            } else {
                &self.ctx.pipelines.rope_imrope_batch
            },
            &[q.buf, k.buf, pos.buf],
            bytemuck::cast_slice(&pc),
            n_heads + n_kv_heads,
            batch,
            1,
        );
    }
    /// LayerNorm with bias of `rows` rows of width `n` (`x` and `out` must be different buffers).
    pub fn layernorm_rows(
        &mut self,
        x: &Buffer,
        x_off: u64,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        out_off: u64,
        n: u32,
        rows: u32,
        eps: f32,
    ) {
        let pc = [off_u32(x_off), off_u32(out_off), n, eps.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.layernorm_rows,
            &[x.buf, w.buf, b.buf, out.buf],
            bytemuck::cast_slice(&pc),
            rows,
            1,
            1,
        );
    }
    /// `y[i] = act(y[i] + bias[i % m])` over `n` elements; `gelu` selects the tanh GELU.
    /// `y[i] = act(y[i] * s * w[i % m])` over `n` elements from `y_off` (no `w`: no column scale); `silu`: SiLU after.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_cols_act(&mut self, y: &Buffer, y_off: u64, w: Option<&Buffer>, n: u32, m: u32, s: f32, silu: bool) {
        let pc = [off_u32(y_off), n, m.max(1), s.to_bits(), silu as u32, w.is_some() as u32];
        let (gx, gy) = groups_1d(n, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.mul_cols_act,
            &[y.buf, w.unwrap_or(y).buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    /// Gemma 4 audio conformer attention (see `audio_local_attn.comp`): `n` rows of width `d`, heads of `head_dim`
    /// (at most 128), each row sees itself and the `n_keys - 1` rows before it; `p` holds `n_keys` relative-position rows.
    #[allow(clippy::too_many_arguments)]
    pub fn audio_local_attn(
        &mut self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        p: &Buffer,
        out: &Buffer,
        n: u32,
        d: u32,
        head_dim: u32,
        n_keys: u32,
        softcap: f32,
    ) {
        assert!(head_dim <= 128 && n_keys <= 32 && d.is_multiple_of(head_dim));
        let pc = [d, head_dim, n_keys, softcap.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.audio_local_attn,
            &[q.buf, k.buf, v.buf, p.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n,
            d / head_dim,
            1,
        );
    }

    /// Attention of one query row `q` (`[d]`) over the first `n` rows of `k` / `v`, without positions or mask (see
    /// `attention_one.comp`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_one(&mut self, q: &Buffer, k: &Buffer, v: &Buffer, out: &Buffer, n: u32, d: u32, head_dim: u32, scale: f32) {
        assert!(head_dim <= 64 && head_dim.is_multiple_of(4) && (1..=2048).contains(&n) && d.is_multiple_of(head_dim));
        let pc = [n, d, head_dim, scale.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.attention_one,
            &[q.buf, k.buf, v.buf, out.buf],
            bytemuck::cast_slice(&pc),
            d / head_dim,
            1,
            1,
        );
    }

    /// GLU over `gl` (`n` rows of `2 * d`) followed by a causal depthwise convolution with `taps` taps per channel
    /// (`w`: `[d][taps]`), see `glu_dwconv.comp`.
    pub fn glu_dwconv(&mut self, gl: &Buffer, w: &Buffer, out: &Buffer, n: u32, d: u32, taps: u32) {
        let pc = [n, d, taps];
        let (gx, gy) = groups_1d(n * d, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.glu_dwconv,
            &[gl.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    pub fn bias_act(&mut self, y: &Buffer, y_off: u64, bias: &Buffer, n: u32, m: u32, gelu: bool) {
        self.bias_act_mode(y, y_off, bias, n, m, gelu as u32);
    }

    /// Conformer convolution over a GLU's input `gl` (`[n][2d]`): depthwise kernel `w` (`[d][taps]`, centred), bias, SiLU.
    pub fn conformer_conv(&mut self, gl: &Buffer, w: &Buffer, bias: &Buffer, out: &Buffer, n: u32, d: u32, taps: u32) {
        let pc = [n, d, taps];
        let (gx, gy) = groups_1d(n * d, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.conformer_conv,
            &[gl.buf, w.buf, bias.buf, out.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    /// A 3x3 convolution with stride 2 and padding 1 over `x` = `[h][w][c_in]`: depthwise, or `c_in` 1 for all `ch` outputs.
    /// `act` (1 ReLU, 2 SiLU, 0 none) with the bias `bin` applies to the input. `k` = `[ch][3][3]`, `b` the output bias.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_s2(
        &mut self,
        x: &Buffer,
        bin: &Buffer,
        out: &Buffer,
        k: &Buffer,
        b: &Buffer,
        h: u32,
        w: u32,
        ch: u32,
        c_in: u32,
        act: u32,
    ) {
        let pc = [h, w, ch, c_in, act];
        let (gx, gy) = groups_1d(h.div_ceil(2) * w.div_ceil(2) * ch, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.conv2d_s2,
            &[x.buf, bin.buf, out.buf, k.buf, b.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    /// `act(x + bin)` of `[h][w][ch]`, stored as `[h][ch][w]`.
    pub fn conv2d_flat(&mut self, x: &Buffer, bin: &Buffer, out: &Buffer, h: u32, w: u32, ch: u32, act: u32) {
        let pc = [h, w, ch, ch, act];
        let (gx, gy) = groups_1d(h * w * ch, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.conv2d_flat,
            &[x.buf, bin.buf, out.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }

    /// RMSNorm of the heads of `rows` rows, then rotary positions `pos..` unless `theta` is 0, in place. Row `r` has
    /// `heads` heads from `x_off + r * stride` on; `w[w_off..]` is the norm's weight.
    #[allow(clippy::too_many_arguments)]
    pub fn head_norm_rope(
        &mut self,
        x: &Buffer,
        x_off: u64,
        stride: u32,
        rows: u32,
        heads: u32,
        head_dim: u32,
        w: &Buffer,
        w_off: u32,
        eps: f32,
        theta: f32,
        pos: u32,
    ) {
        assert!(head_dim.is_multiple_of(2));
        let pc = [off_u32(x_off), stride, head_dim, w_off, eps.to_bits(), theta.to_bits(), pos];
        self.dispatch_raw(
            &self.ctx.pipelines.qk_norm_rope,
            &[x.buf, w.buf],
            bytemuck::cast_slice(&pc),
            heads,
            rows,
            1,
        );
    }

    /// `embed` of the token that `ids[idx]` holds (a valid one), written by an earlier dispatch.
    pub fn embed_id(&mut self, ty: WType, table: &Buffer, ids: &Buffer, idx: u32, out: &Buffer, out_off: u64, k: u32) {
        let pc = [ty.ggml().id(), idx, off_u32(out_off), k, ty.row_bytes(k), 1];
        self.dispatch_raw(
            &self.ctx.pipelines.embed,
            &[table.buf, out.buf, self.ctx.iq_buf, ids.buf],
            bytemuck::cast_slice(&pc),
            k.div_ceil(256),
            1,
            1,
        );
    }

    /// Best token, drawn token, entropy and likely tokens of the canvas rows `row0..row0 + rows`, whose logits are at the
    /// start of `logits` (canvas_sample.comp). `res`: 4 values per canvas row, `list`: `2 * CANVAS_LIST` per row here.
    #[allow(clippy::too_many_arguments)]
    pub fn canvas_sample(&mut self, [logits, res, list]: [&Buffer; 3], n_vocab: u32, temp: f32, seed: u32, row0: u32, rows: u32) {
        assert!(list.size() >= rows as u64 * 8 * CANVAS_LIST as u64 && res.size() >= 16 * (row0 + rows) as u64);
        let pc = [n_vocab, (1.0 / temp).to_bits(), seed, row0];
        self.dispatch_raw(
            &self.ctx.pipelines.canvas_sample,
            &[logits.buf, res.buf, list.buf],
            bytemuck::cast_slice(&pc),
            rows,
            1,
            1,
        );
    }

    /// The mean embedding (times `scale`) of the tokens `canvas_sample` listed for `rows` rows, into the rows
    /// `row0..row0 + rows` of `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_soft(&mut self, ty: WType, [table, list, res, out]: [&Buffer; 4], k: u32, scale: f32, row0: u32, rows: u32) {
        let pc = [ty.ggml().id(), row0, k, ty.row_bytes(k), scale.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.embed_soft,
            &[table.buf, out.buf, self.ctx.iq_buf, list.buf, res.buf],
            bytemuck::cast_slice(&pc),
            k.div_ceil(256),
            rows,
            1,
        );
    }

    /// Queries, keys and values of compressed convolutional attention for the rows `row0..row0 + n` of one sequence
    /// (cca_mix.comp); `kv_base`: where the k and the v rows start in `x` and `out`, `canvas`: mask rows after the first.
    #[allow(clippy::too_many_arguments)]
    pub fn cca_mix(
        &mut self,
        [x, state, w, out]: [&Buffer; 4],
        [heads, head_dim, n_rot]: [u32; 3],
        theta: f32,
        kv_base: [u32; 2],
        row0: u32,
        pos: u32,
        canvas: u32,
        n: u32,
    ) {
        assert!(head_dim <= 256);
        let pc = [
            heads,
            head_dim,
            n_rot,
            theta.to_bits(),
            kv_base[0],
            kv_base[1],
            row0,
            pos,
            n,
            canvas,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.cca_mix,
            &[x.buf, state.buf, w.buf, out.buf],
            bytemuck::cast_slice(&pc),
            heads + 4,
            n.div_ceil(8),
            1,
        );
    }

    /// The state after `n` tokens whose raw rows are in `x`; `snap` keeps what is needed to go back to one of them.
    #[allow(clippy::too_many_arguments)]
    pub fn cca_state(
        &mut self,
        x: &Buffer,
        state: &Buffer,
        snap: Option<&Buffer>,
        [heads, head_dim]: [u32; 2],
        kv_base: [u32; 2],
        row0: u32,
        n: u32,
        canvas: u32,
    ) {
        let pc = [heads, head_dim, kv_base[0], kv_base[1], row0, n, canvas, snap.is_some() as u32];
        self.dispatch_raw(
            &self.ctx.pipelines.cca_state,
            &[x.buf, state.buf, snap.unwrap_or(x).buf],
            bytemuck::cast_slice(&pc),
            ((heads + 4) * head_dim).div_ceil(256),
            1,
            1,
        );
    }

    /// The expert of every row of router logits (`stride` values each) and the weight of its output, 0 for none
    /// (zaya_route.comp).
    pub fn zaya_route(&mut self, [logits, bias, ids, ws]: [&Buffer; 4], n_exp: u32, stride: u32, rows: u32) {
        assert!(n_exp < stride);
        let pc = [n_exp, stride, rows];
        self.dispatch_raw(
            &self.ctx.pipelines.zaya_route,
            &[logits.buf, bias.buf, ids.buf, ws.buf],
            bytemuck::cast_slice(&pc),
            rows.div_ceil(64),
            1,
            1,
        );
    }

    /// `x = u * weight * w0 + x * w1 + w2` (without `u`: only the norm), then `out = rmsnorm(x) * w3`, with the four
    /// vectors back to back in `w` and one weight per row (`None`: 1), for the rows `row0..row0 + rows`. `fresh`: `x`
    /// counts as 0 before.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_residual_norm(
        &mut self,
        x: &Buffer,
        u: Option<&Buffer>,
        weights: Option<&Buffer>,
        w: &Buffer,
        out: &Buffer,
        n: u32,
        eps: f32,
        fresh: bool,
        [row0, out0, rows]: [u32; 3],
    ) {
        let pc = [
            n,
            eps.to_bits(),
            if fresh { 2 } else { u.is_some() as u32 },
            weights.is_some() as u32,
            row0,
            out0,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.scaled_residual_norm,
            &[x.buf, u.unwrap_or(w).buf, w.buf, weights.unwrap_or(w).buf, out.buf],
            bytemuck::cast_slice(&pc),
            1,
            rows,
            1,
        );
    }

    /// `geglu_split` with a SiLU gate.
    pub fn swiglu_split(&mut self, gu: &Buffer, out: &Buffer, rows: u32, ff: u32) {
        let pc = [rows, ff];
        self.dispatch_raw(
            &self.ctx.pipelines.swiglu_split,
            &[gu.buf, out.buf],
            bytemuck::cast_slice(&pc),
            (rows * ff).div_ceil(256),
            1,
            1,
        );
    }

    /// `attention_one` for heads of up to 128 channels and grouped keys / values: `k` / `v` rows have `kd` channels.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_one_wide(
        &mut self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        n: u32,
        d: u32,
        kd: u32,
        head_dim: u32,
        scale: f32,
    ) {
        assert!(head_dim <= 128 && head_dim.is_multiple_of(4) && (1..=2048).contains(&n));
        assert!(d.is_multiple_of(kd) && kd.is_multiple_of(head_dim));
        let pc = [n, d, head_dim, scale.to_bits(), kd];
        self.dispatch_raw(
            &self.ctx.pipelines.attention_one_wide,
            &[q.buf, k.buf, v.buf, out.buf],
            bytemuck::cast_slice(&pc),
            d / head_dim,
            1,
            1,
        );
    }

    /// Head widths of `attention_bidir_wide` / `attention_rel`.
    pub const WIDE_HEADS: [u32; 3] = [96, 128, 160];
    pub const REL_HEADS: [u32; 1] = [128];

    /// Bidirectional attention over fused qkv rows `[n][q | k | v]` for heads of 96, 128 or 160 channels.
    pub fn attention_bidir_wide(&mut self, qkv: &Buffer, out: &Buffer, n: u32, heads: u32, head_dim: u32, scale: f32) {
        if head_dim == 96 {
            return self.attention_bidir(qkv, out, n, heads, head_dim, heads * head_dim, scale);
        }
        let pipe = match head_dim {
            128 => &self.ctx.pipelines.attention_bidir_128,
            160 => &self.ctx.pipelines.attention_bidir_160,
            _ => panic!("attention_bidir_wide: unsupported head_dim {head_dim}"),
        };
        let pc = [n, heads * head_dim, scale.to_bits()];
        self.dispatch_raw(pipe, &[qkv.buf, out.buf], bytemuck::cast_slice(&pc), heads, n.div_ceil(16), 1);
    }

    /// The same with relative positions: `p` = projected positions `n - 1` down to `1 - n` (`[2n - 1][d]`), `uv` =
    /// `[content bias | position bias]`. Heads of 128 channels.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rel(&mut self, qkv: &Buffer, p: &Buffer, uv: &Buffer, out: &Buffer, n: u32, heads: u32, head_dim: u32, scale: f32) {
        assert!(Self::REL_HEADS.contains(&head_dim));
        let pc = [n, heads * head_dim, scale.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.attention_rel_128,
            &[qkv.buf, out.buf, p.buf, uv.buf],
            bytemuck::cast_slice(&pc),
            heads,
            n.div_ceil(16),
            1,
        );
    }
    /// `bias_act` with the activation by number: 0 none, 1 tanh GELU, 2 erf GELU.
    pub fn bias_act_mode(&mut self, y: &Buffer, y_off: u64, bias: &Buffer, n: u32, m: u32, act: u32) {
        let pc = [off_u32(y_off), n, m, act];
        let (gx, gy) = groups_1d(n, 256);
        self.dispatch_raw(
            &self.ctx.pipelines.bias_act,
            &[y.buf, bias.buf],
            bytemuck::cast_slice(&pc),
            gx,
            gy,
            1,
        );
    }
    /// 2D vision RoPE on fused qkv rows (`pos` holds a (row, column) pair per token).
    pub fn rope_vision(&mut self, qkv: &Buffer, pos: &Buffer, n_tokens: u32, n_heads: u32, head_dim: u32, d: u32, freq_base: f32) {
        let pc = [n_heads, head_dim, d, freq_base.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.rope_vision,
            &[qkv.buf, pos.buf],
            bytemuck::cast_slice(&pc),
            2 * n_heads,
            n_tokens,
            1,
        );
    }
    /// Gemma 4 vision 2D RoPE on planar q rows (`[n][d]` at 0) and k rows (at `k_off`); `pos` holds (row, column).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_vision_g4(
        &mut self,
        qk: &Buffer,
        pos: &Buffer,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        d: u32,
        freq_base: f32,
        k_off: u32,
    ) {
        self.rope_vision_2d(qk, pos, n_tokens, n_heads, head_dim, d, freq_base, k_off, false);
    }
    /// `rope_vision_g4`, or with `adjacent` the pairs (2i, 2i + 1) of each half (ggml rope mode 0, Muse Glimmer).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_vision_2d(
        &mut self,
        qk: &Buffer,
        pos: &Buffer,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        d: u32,
        freq_base: f32,
        k_off: u32,
        adjacent: bool,
    ) {
        let pc = [n_heads, head_dim, d, freq_base.to_bits(), k_off, adjacent as u32];
        self.dispatch_raw(
            &self.ctx.pipelines.rope_vision_g4,
            &[qk.buf, pos.buf],
            bytemuck::cast_slice(&pc),
            2 * n_heads,
            n_tokens,
            1,
        );
    }
    /// In-place `y = clamp(y, lo, hi)` over `n` elements from `off`.
    pub fn clamp(&mut self, y: &Buffer, off: u64, n: u32, lo: f32, hi: f32) {
        let pc = [off_u32(off), n, lo.to_bits(), hi.to_bits()];
        let (gx, gy) = groups_1d(n, 256);
        self.dispatch_raw(&self.ctx.pipelines.clamp, &[y.buf], bytemuck::cast_slice(&pc), gx, gy, 1);
    }
    /// Bidirectional flash attention over fused qkv rows (`head_dim` 64, 72, 80 or 96).
    pub fn attention_bidir(&mut self, qkv: &Buffer, out: &Buffer, n: u32, n_heads: u32, head_dim: u32, d: u32, scale: f32) {
        self.attention_bidir_strided(qkv, out, n, n_heads, head_dim, d, scale, 3 * d, d, 2 * d);
    }
    /// `attention_bidir` for heads of 64 channels where row `q` sees only the rows before the end of its chunk of
    /// `ATTENTION_CHUNK` rows.
    pub fn attention_chunked(&mut self, qkv: &Buffer, out: &Buffer, n: u32, n_heads: u32, d: u32, scale: f32) {
        let pc = [n, n_heads, 64, d, scale.to_bits(), 3 * d, d, 2 * d, 0];
        let pipe = &self.ctx.pipelines.attention_chunk50_64;
        self.dispatch_raw(pipe, &[qkv.buf, out.buf], bytemuck::cast_slice(&pc), n_heads, n.div_ceil(16), 1);
    }
    pub const ATTENTION_CHUNK: usize = 50;
    /// `attention_bidir` with explicit addressing: row `s` of q / k / v starts at `s * rs` (+ `k_off` / `v_off`),
    /// e.g. planar `[3][n][d]` blocks: `rs = d`, `k_off = n * d`, `v_off = 2 * n * d`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_bidir_strided(
        &mut self,
        qkv: &Buffer,
        out: &Buffer,
        n: u32,
        n_heads: u32,
        head_dim: u32,
        d: u32,
        scale: f32,
        rs: u32,
        k_off: u32,
        v_off: u32,
    ) {
        self.attention_bidir_rows(qkv, out, n, n_heads, head_dim, d, scale, rs, k_off, v_off, 0);
    }
    /// `attention_bidir_strided` over the `n` tokens of rows `base..base + n` only (queries, keys, values and outputs).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_bidir_rows(
        &mut self,
        qkv: &Buffer,
        out: &Buffer,
        n: u32,
        n_heads: u32,
        head_dim: u32,
        d: u32,
        scale: f32,
        rs: u32,
        k_off: u32,
        v_off: u32,
        base: u32,
    ) {
        let pc = [n, n_heads, head_dim, d, scale.to_bits(), rs, k_off, v_off, base];
        let pipe = match head_dim {
            64 => &self.ctx.pipelines.attention_bidir_64,
            72 => &self.ctx.pipelines.attention_bidir_72,
            80 => &self.ctx.pipelines.attention_bidir_80,
            96 => &self.ctx.pipelines.attention_bidir_96,
            _ => panic!("attention_bidir: unsupported head_dim {head_dim}"),
        };
        self.dispatch_raw(pipe, &[qkv.buf, out.buf], bytemuck::cast_slice(&pc), n_heads, n.div_ceil(16), 1);
    }

    /// DFlash-2 dynamic depthwise convolution across a noise block of `n_tokens` tokens.
    pub fn dflash2_conv(
        &mut self,
        x: &Buffer,
        dyn_w: &Buffer,
        base: &Buffer,
        y: &Buffer,
        hidden_size: u32,
        n_tokens: u32,
        kernel_size: u32,
        group_size: u32,
        side: u32,
    ) {
        let n_groups = hidden_size / group_size.max(1);
        let pc = [hidden_size, n_tokens, kernel_size, group_size, n_groups, side];
        self.dispatch_raw(
            &self.ctx.pipelines.dflash2_conv,
            &[x.buf, dyn_w.buf, base.buf, y.buf],
            bytemuck::cast_slice(&pc),
            hidden_size.div_ceil(256),
            n_tokens,
            1,
        );
    }

    /// Non-causal GQA attention for DFlash noise blocks over cached ring KV + block KV.
    pub fn dflash_attn(
        &mut self,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        k_blk: &Buffer,
        v_blk: &Buffer,
        out: &Buffer,
        q_len: u32,
        ctx_start: u32,
        ctx_len: u32,
        ring_cap: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        scale: f32,
    ) {
        let pc = [q_len, ctx_start, ctx_len, ring_cap, n_head, n_kv, head_dim, scale.to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.dflash_attn,
            &[q.buf, k_cache.buf, v_cache.buf, k_blk.buf, v_blk.buf, out.buf],
            bytemuck::cast_slice(&pc),
            q_len,
            n_head,
            1,
        );
    }

    /// Exact top-k (k <= 32) per row of logits `[n_rows, n_vocab]`, writing `k` ids and values per row.
    pub fn dflash_topk(&mut self, logits: &Buffer, out_ids: &Buffer, out_vals: &Buffer, n_rows: u32, n_vocab: u32, top_k: u32) {
        debug_assert!(top_k <= 32);
        let pc = [n_rows, n_vocab, top_k];
        self.dispatch_raw(
            &self.ctx.pipelines.dflash_topk16,
            &[logits.buf, out_ids.buf, out_vals.buf],
            bytemuck::cast_slice(&pc),
            n_rows,
            1,
            1,
        );
    }
    /// Interleaved multi-section RoPE of one token with (t, h, w, e) position ids (Qwen3-VL image patches); `in_order`: the
    /// sections one after the other (Qwen2-VL).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_imrope(
        &mut self,
        q: &Buffer,
        q_off: u64,
        k: &Buffer,
        k_off: u64,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos: [i32; 4],
        sections: [u32; 4],
        in_order: bool,
        freq_base: f32,
    ) {
        let pc = [
            off_u32(q_off),
            off_u32(k_off),
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            freq_base.to_bits(),
            pos[0] as u32,
            pos[1] as u32,
            pos[2] as u32,
            pos[3] as u32,
            sections[0],
            sections[1],
            sections[2],
            sections.iter().sum::<u32>().max(1),
        ];
        self.dispatch_raw(
            if in_order {
                &self.ctx.pipelines.rope_mrope
            } else {
                &self.ctx.pipelines.rope_imrope
            },
            &[q.buf, k.buf],
            bytemuck::cast_slice(&pc),
            n_heads + n_kv_heads,
            1,
            1,
        );
    }
    /// RoPE for tokens pos..pos+batch; q rows are n_heads*head_dim, k rows n_kv_heads*head_dim.
    pub fn rope_ext_batch(
        &mut self,
        q: &Buffer,
        q_off: u64,
        k: &Buffer,
        k_off: u64,
        factors: &Buffer,
        use_factors: bool,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos: u32,
        freq_base: f32,
        mode: u32,
        batch: u32,
    ) {
        if n_rot == 0 {
            return; // NoPE layer
        }
        let pc = [
            off_u32(q_off),
            off_u32(k_off),
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            pos,
            mode,
            freq_base.to_bits(),
            use_factors as u32,
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.rope_ext,
            &[q.buf, k.buf, factors.buf],
            bytemuck::cast_slice(&pc),
            n_heads + n_kv_heads,
            batch,
            1,
        );
    }

    /// Soft-capped squared ReLU (NemoChonk): `y = max(0, limit * tanh(x / limit))^2`.
    pub fn relu2_clamp(&mut self, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, n: u32, limit: f32) {
        for (at, n) in pieces(n) {
            let pc = [off_u32(x_off + at), off_u32(y_off + at), n, limit.to_bits()];
            self.dispatch_raw(
                &self.ctx.pipelines.relu2_clamp,
                &[x.buf, y.buf],
                bytemuck::cast_slice(&pc),
                n.div_ceil(256),
                1,
                1,
            );
        }
    }

    /// Static 3-stream hyper-connection read (NemoChonk): `out[t] = sum_s w[s] * streams[t, s]`.
    pub fn hc3_read(&mut self, streams: &Buffer, out: &Buffer, ne: u32, batch: u32, w: [f32; 3]) {
        let pc = [ne, batch, w[0].to_bits(), w[1].to_bits(), w[2].to_bits()];
        self.dispatch_raw(
            &self.ctx.pipelines.hc3_read,
            &[streams.buf, out.buf],
            bytemuck::cast_slice(&pc),
            ne.div_ceil(256),
            batch,
            1,
        );
    }

    /// Static 3-stream hyper-connection write + mix (NemoChonk):
    /// `streams_new[t, s] = sum_k mix[s*3 + k] * streams[t, k] + w[s] * upd[t]`.
    pub fn hc3_write(&mut self, streams: &Buffer, upd: &Buffer, ne: u32, batch: u32, mix: [f32; 9], w: [f32; 3]) {
        let pc = [
            ne,
            batch,
            mix[0].to_bits(),
            mix[1].to_bits(),
            mix[2].to_bits(),
            mix[3].to_bits(),
            mix[4].to_bits(),
            mix[5].to_bits(),
            mix[6].to_bits(),
            mix[7].to_bits(),
            mix[8].to_bits(),
            w[0].to_bits(),
            w[1].to_bits(),
            w[2].to_bits(),
        ];
        self.dispatch_raw(
            &self.ctx.pipelines.hc3_write,
            &[streams.buf, upd.buf],
            bytemuck::cast_slice(&pc),
            ne.div_ceil(256),
            batch,
            1,
        );
    }

    /// Gated Delta Product (NemoChonk) recurrence over `batch` tokens (`r_steps` Householder updates per token).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_step(
        &mut self,
        qkv: &Buffer,
        alpha: &Buffer,
        beta: &Buffer,
        dt_bias: &Buffer,
        ssm_a: &Buffer,
        state: &Buffer,
        out: &Buffer,
        n_heads: u32,
        d_state: u32,
        v_dim: u32,
        r_steps: u32,
        eps: f32,
        decay_min: f32,
        row0: u32,
        batch: u32,
    ) {
        let pc = [n_heads, d_state, v_dim, r_steps, eps.to_bits(), decay_min.to_bits(), batch, row0];
        let total_rows = n_heads * v_dim;
        self.dispatch_raw(
            &self.ctx.pipelines.gdp_step,
            &[qkv.buf, alpha.buf, beta.buf, dt_bias.buf, ssm_a.buf, state.buf, out.buf],
            bytemuck::cast_slice(&pc),
            total_rows.div_ceil(32),
            1,
            1,
        );
    }

    /// `gdp_step` with `k_heads` query/key heads, each shared by `n_heads / k_heads` value heads (Dory 2.0). `qkv` rows
    /// hold q `[k_heads][d_state]`, k `[r_steps][k_heads][d_state]`, v `[r_steps][n_heads][v_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_step_shared_keys(
        &mut self,
        [qkv, alpha, beta, dt_bias, ssm_a, state, out]: [&Buffer; 7],
        [n_heads, k_heads, d_state, v_dim, r_steps]: [u32; 5],
        eps: f32,
        row0: u32,
        batch: u32,
    ) {
        assert!(d_state <= 128 && r_steps <= 4 && v_dim.is_multiple_of(32), "gdp_step sizes");
        let pc = [n_heads, d_state, v_dim, r_steps, eps.to_bits(), 0, batch, row0, k_heads];
        self.dispatch_raw(
            &self.ctx.pipelines.gdp_step_kh,
            &[qkv.buf, alpha.buf, beta.buf, dt_bias.buf, ssm_a.buf, state.buf, out.buf],
            bytemuck::cast_slice(&pc),
            (n_heads * v_dim).div_ceil(32),
            1,
            1,
        );
    }

    /// `gdp_step` for Raon-1: one step, a decay per key dimension from `alpha` and `dt_bias` (`[n_heads][d_state]`) down to
    /// `exp(lower)`, and a write gate of its own (`rda`). `qkv` rows hold q, k `[n_heads][d_state]`, v `[n_heads][v_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_step_vector_decay(
        &mut self,
        [qkv, alpha, beta, dt_bias, ssm_a, state, out, rda]: [&Buffer; 8],
        [n_heads, d_state, v_dim]: [u32; 3],
        eps: f32,
        lower: f32,
        row0: u32,
        batch: u32,
    ) {
        assert!(d_state <= 128 && v_dim.is_multiple_of(32), "gdp_step sizes");
        let pc = [n_heads, d_state, v_dim, 1, eps.to_bits(), lower.to_bits(), batch, row0];
        self.dispatch_raw(
            &self.ctx.pipelines.gdp_step_vd,
            &[qkv.buf, alpha.buf, beta.buf, dt_bias.buf, ssm_a.buf, state.buf, out.buf, rda.buf],
            bytemuck::cast_slice(&pc),
            (n_heads * v_dim).div_ceil(32),
            1,
            1,
        );
    }

    /// `ssm_conv_silu_rows` for `channels` of `all` channels, from `ch0` on: `x` holds rows of only those, while weight,
    /// history and output are laid out for all.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv_silu_section(
        &mut self,
        x: &Buffer,
        cw: &Buffer,
        state: &Buffer,
        out: &Buffer,
        (ch0, channels, all): (u32, u32, u32),
        k_conv: u32,
        row0: u32,
        rows: u32,
    ) {
        assert!(
            (2..=9).contains(&k_conv),
            "conv kernels keep at most 8 history taps (k_conv = {k_conv})"
        );
        let pc = [channels, k_conv, rows, 0, row0, ch0, all];
        self.dispatch_raw(
            &self.ctx.pipelines.ssm_conv_silu_sec,
            &[x.buf, cw.buf, state.buf, out.buf, out.buf],
            bytemuck::cast_slice(&pc),
            channels.div_ceil(256),
            1,
            1,
        );
    }

    /// `x += r * gate` (with `add = Some((r, gate))`), then `out = rms_norm(x) * w + shift`, for `batch` rows of `n` from
    /// row `row0` of `x` and `r`; `out` starts at its row 0.
    #[allow(clippy::too_many_arguments)]
    pub fn loop_norm(
        &mut self,
        x: &Buffer,
        add: Option<(&Buffer, &Buffer)>,
        w: &Buffer,
        shift: Option<&Buffer>,
        out: &Buffer,
        n: u32,
        eps: f32,
        row0: u32,
        batch: u32,
    ) {
        let (r, g) = add.unwrap_or((w, w));
        let pc = [n, eps.to_bits(), add.is_some() as u32, shift.is_some() as u32, row0, 0];
        self.dispatch_raw(
            &self.ctx.pipelines.loop_norm,
            &[x.buf, r.buf, g.buf, w.buf, shift.unwrap_or(w).buf, out.buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    /// Input of a loop: `loop_in = state + input`, and `x = loop_in`, or with `cond = (w, shift, mix)`
    /// `x = rms_norm(loop_in) * w + shift + input * mix`.
    #[allow(clippy::too_many_arguments)]
    pub fn loop_entry(
        &mut self,
        state: &Buffer,
        input: &Buffer,
        cond: Option<[&Buffer; 3]>,
        loop_in: &Buffer,
        x: &Buffer,
        n: u32,
        eps: f32,
        batch: u32,
    ) {
        let [w, s, m] = cond.unwrap_or([input; 3]);
        let pc = [n, eps.to_bits(), cond.is_none() as u32];
        self.dispatch_raw(
            &self.ctx.pipelines.loop_entry,
            &[state.buf, input.buf, w.buf, s.buf, m.buf, loop_in.buf, x.buf],
            bytemuck::cast_slice(&pc),
            1,
            batch,
            1,
        );
    }

    /// End of a loop: `x += r * gate`, `state += sigmoid(u + bias) * exit * (x - state)`, `x = state`.
    pub fn loop_exit(&mut self, [x, r, gate, u, bias, exit, state]: [&Buffer; 7], n: u32, batch: u32) {
        self.dispatch_raw(
            &self.ctx.pipelines.loop_exit,
            &[x.buf, r.buf, gate.buf, u.buf, bias.buf, exit.buf, state.buf],
            bytemuck::cast_slice(&[n]),
            n.div_ceil(256),
            batch,
            1,
        );
    }
}
