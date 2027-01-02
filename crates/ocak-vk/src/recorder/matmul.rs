//! Dense matvec / matmul dispatch (float, int8 and tiled kernels, split-K).
use super::check_matmul;
use crate::recorder::moe::qmv_id_int8;
use crate::select::QmmBuild;
use crate::*;

impl<'a> Recorder<'a> {
    fn try_qmv_wg(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        let pipe = match ty {
            WType::F32 if k.is_multiple_of(4) => &self.ctx.pipelines.qmv_f32_wg,
            WType::F16 if k.is_multiple_of(8) => &self.ctx.pipelines.qmv_f16_wg,
            WType::BF16 if k.is_multiple_of(8) => &self.ctx.pipelines.qmv_bf16_wg,
            _ => return false,
        };
        if k < 1024 || m > 512 || !w_off.is_multiple_of(16) || !x_off.is_multiple_of(4) {
            return false;
        }
        let mut t = 0u32;
        while t < batch {
            let nb = (batch - t).min(4);
            let pc = [
                off_u32(w_off),
                off_u32(x_off + t as u64 * k as u64),
                off_u32(y_off + t as u64 * m as u64),
                k,
                m,
                ty.row_bytes(k),
                nb,
            ];
            self.dispatch_raw(pipe, &[w.buf, x.buf, y.buf], bytemuck::cast_slice(&pc), m, 1, 1);
            t += nb;
        }
        true
    }

    pub fn qmv(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32) {
        check_matmul(ty, w, w_off, x, x_off, y, y_off, k, m, 1);
        if self.qmv_p16(ty, w, w_off, x, x_off, y, y_off, k, m, 1) {
            return;
        }
        if self.qmv_int8(ty, w, w_off, x, x_off, y, y_off, k, m, 1) {
            return;
        }
        // Wide float matrices with few rows (Gemma 4 per_layer_model_proj, Inkling/Xing/Qwen4): one workgroup per row.
        if self.try_qmv_wg(ty, w, w_off, x, x_off, y, y_off, k, m, 1) {
            return;
        }
        // Same kernel as the 2..8-token path (qmm) so MTP verification reproduces single-token
        // decode bit for bit (speculative decoding stays lossless). Large matrices already take
        // the int8 path above; this only affects small / Q8_0 ones.
        if k.is_multiple_of(32) && (!matches!(ty, WType::BF16 | WType::F16 | WType::F32) || w_off.is_multiple_of(16)) {
            static BF16_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let bf16_v2 = *BF16_V2.get_or_init(|| std::env::var("OCAK_BF16_V2").as_deref() == Ok("1"));
            if bf16_v2 && ty == WType::BF16 && x_off.is_multiple_of(4) && k.is_multiple_of(8) {
                if let Some(p) = self.ctx.pipelines.qmv_bf16_v2.as_ref() {
                    let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), 1];
                    self.dispatch_raw(
                        p,
                        &[w.buf, x.buf, y.buf, self.ctx.iq_buf],
                        bytemuck::cast_slice(&pc),
                        m.div_ceil(8),
                        1,
                        1,
                    );
                    return;
                }
            }
            let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), 1];
            let p = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
            self.dispatch_raw(
                p,
                &[w.buf, x.buf, y.buf, self.ctx.iq_buf],
                bytemuck::cast_slice(&pc),
                m.div_ceil(4),
                1,
                1,
            );
            return;
        }
        self.qmv_classic(ty, w, w_off, x, x_off, y, y_off, k, m);
    }

    /// The hand-written per-format single-token matvec shaders (reference implementation).
    pub fn qmv_classic(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32) {
        check_matmul(ty, w, w_off, x, x_off, y, y_off, k, m, 1);
        let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k)];
        let gx = match ty {
            WType::IQ2XS => m.div_ceil(16),
            _ => m.div_ceil(4),
        };
        let (pipe, needs_iq) = match ty {
            WType::F32 => (&self.ctx.pipelines.qmv_f32, false),
            WType::F16 => (&self.ctx.pipelines.qmv_f16, false),
            WType::BF16 => (&self.ctx.pipelines.qmv_bf16, false),
            WType::Q8_0 => (&self.ctx.pipelines.qmv_q8_0, false),
            WType::Q4_0 => (&self.ctx.pipelines.qmv_q4_0, false),
            WType::Q5_0 => (&self.ctx.pipelines.qmv_q5_0, false),
            WType::Q5_1 => (&self.ctx.pipelines.qmv_q5_1, false),
            WType::Q4K => (&self.ctx.pipelines.qmv_q4_k, false),
            WType::Q5K => (&self.ctx.pipelines.qmv_q5_k, false),
            WType::Q6K => (&self.ctx.pipelines.qmv_q6_k, false),
            WType::Q2K => (&self.ctx.pipelines.qmv_q2_k, false),
            WType::Q3K => (&self.ctx.pipelines.qmv_q3_k, false),
            WType::IQ2XXS => (&self.ctx.pipelines.qmv_iq2_xxs, true),
            WType::IQ2XS => (&self.ctx.pipelines.qmv_iq2_xs, true),
            WType::IQ2S => (&self.ctx.pipelines.qmv_iq2_s, true),
            WType::IQ3XXS => (&self.ctx.pipelines.qmv_iq3_xxs, true),
            WType::IQ3S => (&self.ctx.pipelines.qmv_iq3_s, true),
            WType::IQ1S => (&self.ctx.pipelines.qmv_iq1_s, true),
            WType::IQ1M => (&self.ctx.pipelines.qmv_iq1_m, true),
            WType::IQ4NL => (&self.ctx.pipelines.qmv_iq4_nl, true),
            WType::IQ4XS => (&self.ctx.pipelines.qmv_iq4_xs, true),
            WType::NVFP4 => (&self.ctx.pipelines.qmv_nvfp4, false),
            WType::PTQ1_0 => (&self.ctx.pipelines.qmv_ptq1_0, false),
            WType::MXFP4 | WType::Q2_0 => {
                let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), 1];
                let p = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
                self.dispatch_raw(
                    p,
                    &[w.buf, x.buf, y.buf, self.ctx.iq_buf],
                    bytemuck::cast_slice(&pc),
                    m.div_ceil(4),
                    1,
                    1,
                );
                return;
            }
        };
        if needs_iq {
            self.dispatch_raw(pipe, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, 1, 1);
        } else {
            self.dispatch_raw(pipe, &[w.buf, x.buf, y.buf], bytemuck::cast_slice(&pc), gx, 1, 1);
        }
    }

    /// Quantize `rows` activation rows of k floats (contiguous at x_off) to int8 blocks in the
    /// q8 scratch, or reuse the previous quantization of the same rows. Returns the scratch
    /// byte offset of the quantized words (scales follow at + rows * k), or None if unsupported.
    pub(crate) fn quantize_q8(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32) -> Option<u64> {
        self.quantize_q8_mode(x, x_off, k, rows, false)
    }

    /// `g256`: one scale per 256 values (quant_q8.comp -DGROUP256; k % 256 == 0). The cache
    /// key marks it with k's top bit so the two quantizations of one input never alias.
    pub(crate) fn quantize_q8_mode(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32, g256: bool) -> Option<u64> {
        let n = rows as u64 * k as u64;
        let bytes = (n + n / 2).next_multiple_of(256);
        if !self.mmq || !x_off.is_multiple_of(4) || !k.is_multiple_of(32) || bytes > self.ctx.q8_scratch_bytes {
            return None;
        }
        let key = (x.buf, x_off, k | ((g256 as u32) << 31), rows);
        if let Some(q_off) = self.q8_cache_get(key) {
            return Some(q_off);
        }
        if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
            // Earlier matmuls may still read the region being reused.
            self.barrier();
            self.q8_restart();
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [off_u32(x_off / 4), off_u32(q_off / 4), off_u32((q_off + n) / 16), n_blocks];
        let q8 = self.ctx.q8_scratch;
        let qp = if g256 {
            &self.ctx.pipelines.quant_q8_256
        } else {
            &self.ctx.pipelines.quant_q8
        };
        self.dispatch_raw(qp, &[x.buf, q8, q8], bytemuck::cast_slice(&pc), n_blocks.div_ceil(32), 1, 1);
        if self.defer_barriers {
            self.barrier();
        }
        Some(q_off)
    }

    /// Pack `rows` activation rows of `k` floats into block-normalized fp16 pairs in `q8_scratch`
    /// for experimental `qmv_p16` (cached under bit 30 of `k` so it never aliases `quantize_q8`).
    pub(crate) fn pack_f16(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32) -> Option<u64> {
        let pipe = self.ctx.pipelines.pack_f16.as_ref()?;
        let n = rows as u64 * k as u64;
        let bytes = (n * 2 + n / 2).next_multiple_of(256);
        if !self.mmq || !x_off.is_multiple_of(4) || !k.is_multiple_of(32) || bytes > self.ctx.q8_scratch_bytes {
            return None;
        }
        let key = (x.buf, x_off, k | (1u32 << 30), rows);
        if let Some(q_off) = self.q8_cache_get(key) {
            return Some(q_off);
        }
        if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
            self.barrier();
            self.q8_restart();
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [off_u32(x_off / 4), off_u32(q_off / 8), off_u32((q_off + n * 2) / 16), n_blocks];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(pipe, &[x.buf, q8, q8], bytemuck::cast_slice(&pc), n_blocks.div_ceil(32), 1, 1);
        if self.defer_barriers {
            self.barrier();
        }
        Some(q_off)
    }

    /// Fused swiglu + int8 quantization of gate/up rows into the Q8 scratch. Output layout and
    /// cache key match `quantize_q8` on the swiglu output, registered under `act`'s key so a
    /// following `quantize_q8(act, ...)` hits the cache and skips re-quantizing. Returns None
    /// (nothing recorded) when fused quantization is off or the shapes do not fit.
    pub fn quantize_swiglu_q8(
        &mut self,
        gate: &Buffer,
        gate_off: u64,
        up: &Buffer,
        up_off: u64,
        act: &Buffer,
        act_off: u64,
        k: u32,
        rows: u32,
        down_ty: WType,
        require_min_batch: bool,
    ) -> Option<u64> {
        let q = self.quantize_swiglu_q8_deferred(gate, gate_off, up, up_off, act, act_off, k, rows, down_ty, require_min_batch);
        if q.is_some() && self.defer_barriers {
            self.barrier();
        }
        q
    }

    /// The same without the barrier: the caller must place one before the matmul.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantize_swiglu_q8_deferred(
        &mut self,
        gate: &Buffer,
        gate_off: u64,
        up: &Buffer,
        up_off: u64,
        act: &Buffer,
        act_off: u64,
        k: u32,
        rows: u32,
        down_ty: WType,
        require_min_batch: bool,
    ) -> Option<u64> {
        if !swiglu_fuse_enabled()
            || !self.mmq
            || !self.mmq_prefill
            || !gate_off.is_multiple_of(4)
            || !up_off.is_multiple_of(4)
            || !act_off.is_multiple_of(4)
            || !k.is_multiple_of(32)
            || qmmq_index(down_ty).is_none()
            || (require_min_batch && rows < self.ctx.qmmt_min)
            || (prefill_q256() && k.is_multiple_of(256))
        {
            return None;
        }
        let n = rows as u64 * k as u64;
        let bytes = (n + n / 2).next_multiple_of(256);
        if bytes > self.ctx.q8_scratch_bytes {
            return None;
        }
        let key = (act.buf, act_off, k, rows);
        if let Some(q_off) = self.q8_cache_get(key) {
            return Some(q_off);
        }
        if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
            self.barrier();
            self.q8_restart();
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [
            off_u32(gate_off / 4),
            off_u32(up_off / 4),
            off_u32(q_off / 4),
            off_u32((q_off + n) / 16),
            n_blocks,
        ];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(
            &self.ctx.pipelines.quant_swiglu_q8,
            &[gate.buf, up.buf, q8, q8],
            bytemuck::cast_slice(&pc),
            n_blocks.div_ceil(32),
            1,
            1,
        );
        self.q8_cache_put((act.buf, act_off, k, rows, q_off));
        Some(q_off)
    }

    /// `act = swiglu(gate, up)` for `rows` rows of `down.k` values that only the matvec(s) `down` read (`experts`: one
    /// `qmv_id_batch` row per expert). Where those take int8 inputs, `act` is written in that form only, which saves a
    /// dispatch and a barrier. The caller places the barrier before `down`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_for_matvec(
        &mut self,
        gate: &Buffer,
        up: &Buffer,
        act: &Buffer,
        off: u64,
        rows: u32,
        down: (WType, u32, u32),
        experts: Option<u64>,
    ) {
        let (ty, k, m) = down;
        let int8 = match experts {
            Some(slice) => qmv_id_int8(ty, k, m, rows, k, slice).is_some(),
            None => rows == 1 && !self.ctx.qmv_p16 && qmv_takes_int8(ty, k, m),
        };
        if !int8
            || self
                .quantize_swiglu_q8_deferred(gate, off, up, off, act, off, k, rows, ty, false)
                .is_none()
        {
            self.swiglu(gate, off, up, off, act, off, rows * k);
        }
    }

    /// Quantizes `x` for experts that `qmv_id_batch` will read it with (one row for all), while other work runs.
    pub fn prequantize_for_experts(&mut self, x: &Buffer, x_off: u64, k: u32, m: u32, ty: WType, count: u32, slice_bytes: u64) {
        if qmv_id_int8(ty, k, m, count, 0, slice_bytes).is_some() {
            self.prequantize_q8_deferred(x, x_off, k, 1);
        }
    }

    /// Pre-quantizes `rows` activation rows of `k` floats at `x_off` into the Q8 scratch and caches
    /// the entry so a subsequent `qmv_int8` / `qmv_id_batch` hits the cache without emitting a barrier.
    /// Does NOT emit a trailing barrier: the caller must synchronize before reading the quantized rows.
    pub fn prequantize_q8_deferred(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32) {
        if !qmv_int8_enabled() || !self.mmq || !x_off.is_multiple_of(4) || !k.is_multiple_of(32) {
            return;
        }
        let n = rows as u64 * k as u64;
        let bytes = (n + n / 2).next_multiple_of(256);
        if bytes > self.ctx.q8_scratch_bytes {
            return;
        }
        let key = (x.buf, x_off, k, rows);
        if self.q8_cache_get(key).is_some() {
            return;
        }
        let mut saved = std::mem::take(&mut self.q8_cache);
        if self.q8_cursor + bytes > self.ctx.q8_scratch_bytes {
            self.barrier();
            self.q8_restart();
            saved.clear();
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [off_u32(x_off / 4), off_u32(q_off / 4), off_u32((q_off + n) / 16), n_blocks];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(
            &self.ctx.pipelines.quant_q8,
            &[x.buf, q8, q8],
            bytemuck::cast_slice(&pc),
            n_blocks.div_ceil(32),
            1,
            1,
        );
        self.q8_cache = saved;
        self.q8_cache_put((x.buf, x_off, k, rows, q_off));
    }

    /// Experimental packed-fp16 matvec for 1..8 tokens (`qmv_p16.comp`, opt-in via `OCAK_QMV_P16=1`).
    pub(crate) fn qmv_p16(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        if !self.ctx.qmv_p16 || self.row_tiles || batch == 0 || batch > 8 || self.ctx.pipelines.qmv_p16.is_empty() {
            return false;
        }
        if !qmv_takes_int8(ty, k, m) || !w_off.is_multiple_of(4) {
            return false;
        }
        let Some(qi) = qmmq_index(ty) else { return false };
        let Some(q_off) = self.pack_f16(x, x_off, k, batch) else {
            return false;
        };
        let rpw = if matches!(
            ty,
            WType::IQ1S
                | WType::IQ1M
                | WType::IQ2XS
                | WType::IQ2XXS
                | WType::IQ2S
                | WType::IQ3XXS
                | WType::IQ3S
                | WType::IQ4NL
                | WType::IQ4XS
        ) {
            16
        } else {
            4
        };
        let n = batch as u64 * k as u64;
        let pc = [
            off_u32(w_off),
            off_u32(q_off / 16),
            off_u32((q_off + n * 2) / 16),
            off_u32(y_off),
            k,
            m,
            ty.row_bytes(k),
            batch,
        ];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(
            &self.ctx.pipelines.qmv_p16[qi],
            &[w.buf, q8, q8, y.buf, self.ctx.iq_buf],
            bytemuck::cast_slice(&pc),
            m.div_ceil(rpw),
            1,
            1,
        );
        self.q8_cache_put((x.buf, x_off, k | (1u32 << 30), batch, q_off));
        true
    }

    /// Integer-dot matvec for 1..8 tokens (decode / MTP verify): activations quantized to int8
    /// blocks (shared with other matvecs on the same input), weights unpacked to int8.
    pub(crate) fn qmv_int8(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        if !qmv_takes_int8(ty, k, m) {
            return false;
        }
        self.qmv_int8_dispatch(ty, w, w_off, x, x_off, y, y_off, k, m, batch)
    }

    /// Most tokens that one int8 matvec takes.
    fn max_matvec_rows(&self, ty: WType) -> u32 {
        if self.row_tiles && qmvqr_index(ty).is_some() {
            16
        } else {
            8
        }
    }

    /// qmv_int8 without the size / format heuristics (also used directly by tests).
    pub(crate) fn qmv_int8_dispatch(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        if m == 0 || batch == 0 {
            return true; // nothing to compute
        }
        let Some(qi) = qmmq_index(ty) else { return false };
        if batch == 0 || batch > self.max_matvec_rows(ty) || !w_off.is_multiple_of(4) {
            return false;
        }
        let Some(q_off) = self.quantize_q8(x, x_off, k, batch) else {
            return false;
        };
        let n = batch as u64 * k as u64;
        let pc = [
            off_u32(w_off),
            off_u32(q_off / 8),
            off_u32((q_off + n) / 16),
            off_u32(y_off),
            k,
            m,
            ty.row_bytes(k),
            batch,
        ];
        let q8 = self.ctx.q8_scratch;
        // Rows per workgroup (qmv_q8.comp RPW): 16 for formats with a shared-memory lookup table.
        let rpw = if matches!(
            ty,
            WType::IQ1S
                | WType::IQ1M
                | WType::IQ2XS
                | WType::IQ2XXS
                | WType::IQ2S
                | WType::IQ3XXS
                | WType::IQ3S
                | WType::IQ4NL
                | WType::IQ4XS
        ) {
            16
        } else {
            4
        };
        let several = qmvqr_index(ty).filter(|_| batch > 1 && self.row_tiles);
        let two_rows = match crate::select::qmvqr5_env() {
            Some(on) => on,
            None => !self.ctx.rdna3_plus && !self.ctx.is_amd_apu() && crate::select::two_row_tiles(ty, k, m),
        };
        let (pipe, rpw_eff) = match several {
            Some(i) if batch > 8 => (&self.ctx.pipelines.qmvqr16[i], rpw),
            Some(i) if batch <= 5 && i < 4 && two_rows => (&self.ctx.pipelines.qmvqr5r2c[i], 2),
            Some(i) => (&self.ctx.pipelines.qmvqr[i], rpw),
            None => (&self.ctx.pipelines.qmvq[qi], rpw),
        };
        self.dispatch_raw(
            pipe,
            &[w.buf, q8, q8, y.buf, self.ctx.iq_buf],
            bytemuck::cast_slice(&pc),
            m.div_ceil(rpw_eff),
            1,
            1,
        );
        self.q8_cache_put((x.buf, x_off, k, batch, q_off));
        true
    }

    /// Integer-dot prefill matmul: quantizes X to int8 blocks (reusing the previous
    /// quantization when the same X feeds consecutive matmuls), then runs qmm_q8.comp.
    /// Returns false when the format / shape is not supported.
    pub(crate) fn qmm_int8(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        let Some(qi) = qmmq_index(ty) else { return false };
        if !w_off.is_multiple_of(4) {
            return false;
        }
        let g256 = prefill_q256() && k.is_multiple_of(256);
        let Some(q_off) = self.quantize_q8_mode(x, x_off, k, batch, g256) else {
            return false;
        };
        // The matrix units, when on, have no build for 256-value activation groups and lose on short prompts.
        let cm = self.ctx.coopmat && !g256 && batch > QMMT_BN;
        // One smaller tile covers a short prompt; the wide one would be half empty.
        let short = self.ctx.use_tn16 && batch <= QMMT_BN && !g256;
        let pipe = if cm {
            &self.ctx.pipelines.qmmqcm[qi]
        } else if g256 {
            &self.ctx.pipelines.qmmq256[qi]
        } else if short {
            &self.ctx.pipelines.qmmq_short[qi]
        } else {
            &self.ctx.pipelines.qmmq[qi]
        };
        let n = batch as u64 * k as u64;
        let q8 = self.ctx.q8_scratch;
        // Formats with a block minimum keep the smaller tile (`HAS_MIN` in qmm_q8.comp).
        let bn = if cm || self.ctx.use_tn16 && !short && !matches!(ty, WType::Q4K | WType::Q5K | WType::Q2K | WType::Q5_1) {
            QMMQ_BN
        } else {
            QMMT_BN
        };
        let (gx, gy) = (m.div_ceil(QMMT_BM), batch.div_ceil(bn));
        let kblocks = k / 32;
        // Small m (e.g. 48-row gate projections, 1024-row KV projections) gives too few
        // workgroups: split the K blocks across workgroup z and sum the partials.
        let target = crate::select::qmm_splitk_target(kblocks, self.ctx.is_small_gpu());
        let splits = if gx * gy < target {
            (target / (gx * gy)).min(kblocks / 32).clamp(1, 32)
        } else {
            1
        };
        let pipe = if cm || g256 || short {
            pipe
        } else {
            match crate::select::qmm_build(ty, k, gx * gy * splits, splits, self.ctx.qmm_cus) {
                QmmBuild::Plain => None,
                QmmBuild::Acc => crate::select::qmmq_acc_index(ty).and_then(|i| self.ctx.pipelines.qmmq_acc.get(i)),
                QmmBuild::AccOneGroup => self.ctx.pipelines.qmmq_acc1_q8_0.as_ref(),
            }
            .unwrap_or(pipe)
        };
        let part = batch as u64 * m as u64 * 4;
        if splits >= 2 && part * splits as u64 <= self.ctx.attn_scratch_bytes {
            let bytes = part * splits as u64;
            if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                self.barrier();
                self.scratch_cursor = 0;
            }
            let s_off = self.scratch_cursor;
            self.scratch_cursor += bytes;
            let kbchunk = kblocks.div_ceil(splits);
            let splits = kblocks.div_ceil(kbchunk);
            let scratch = self.ctx.attn_scratch;
            let pcs = [
                off_u32(w_off),
                off_u32(q_off / 16),
                off_u32((q_off + n) / 16),
                off_u32(s_off / 4),
                k,
                m,
                ty.row_bytes(k),
                batch,
                kbchunk,
                batch * m,
            ];
            self.dispatch_raw(
                pipe,
                &[w.buf, q8, q8, scratch, self.ctx.iq_buf],
                bytemuck::cast_slice(&pcs),
                gx,
                gy,
                splits,
            );
            self.dep_barrier();
            let nn = batch * m;
            let pcr = [off_u32(s_off / 4), off_u32(y_off), nn, splits];
            self.dispatch_raw(
                &self.ctx.pipelines.sum_splits,
                &[scratch, y.buf],
                bytemuck::cast_slice(&pcr),
                nn.div_ceil(256),
                1,
                1,
            );
        } else {
            let pc = [
                off_u32(w_off),
                off_u32(q_off / 16),
                off_u32((q_off + n) / 16),
                off_u32(y_off),
                k,
                m,
                ty.row_bytes(k),
                batch,
                kblocks,
                0,
            ];
            self.dispatch_raw(pipe, &[w.buf, q8, q8, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, gy, 1);
        }
        self.q8_cache_put((x.buf, x_off, k | ((g256 as u32) << 31), batch, q_off));
        true
    }

    pub fn qmm(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32, batch: u32) {
        if m == 0 || batch == 0 {
            return;
        }
        if batch <= 1 {
            self.qmv(ty, w, w_off, x, x_off, y, y_off, k, m);
            return;
        }
        check_matmul(ty, w, w_off, x, x_off, y, y_off, k, m, batch);
        let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), batch];
        let gx = m.div_ceil(4);
        // Wide float matrices with few rows (Gemma 4 per_layer_model_proj, Inkling/Xing/Qwen4): one workgroup per row in chunks of 4.
        if batch < self.ctx.qmmt_min && self.try_qmv_wg(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
            return;
        }
        if batch <= 8 && self.qmv_p16(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
            return;
        }
        if batch <= self.max_matvec_rows(ty) && self.qmv_int8(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
            return;
        }
        // 9..31 tokens (short prompts, below the tiled-matmul threshold): int8 matvec in groups of
        // 8 tokens (one weight read per group) instead of the old 8-token float kernels.
        if batch > 8 && batch < self.ctx.qmmt_min && x_off.is_multiple_of(4) && self.qmv_int8(ty, w, w_off, x, x_off, y, y_off, k, m, 8) {
            let mut t = 8u32;
            while t < batch {
                let nb = (batch - t).min(8);
                let ok = self.qmv_int8(ty, w, w_off, x, x_off + (t * k) as u64, y, y_off + (t * m) as u64, k, m, nb);
                debug_assert!(ok, "int8 matvec accepted the first group but not a later one");
                t += nb;
            }
            return;
        }
        let qmvm_aligned = !matches!(ty, WType::BF16 | WType::F16 | WType::F32) || w_off.is_multiple_of(16);
        if batch > 8 && batch < self.ctx.qmmt_min && k.is_multiple_of(32) && qmvm_aligned {
            // 9..31 tokens the int8 path declined (Q8_0, small or float matrices): float
            // small-batch matvec in groups of 8 tokens (one weight read per group).
            let mut t = 0u32;
            while t < batch {
                let nb = (batch - t).min(8);
                let pcg = [
                    off_u32(w_off),
                    off_u32(x_off) + t * k,
                    off_u32(y_off) + t * m,
                    k,
                    m,
                    ty.row_bytes(k),
                    nb,
                ];
                let p = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
                self.dispatch_raw(p, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pcg), gx, 1, 1);
                t += nb;
            }
            return;
        }
        if batch <= 8 && k.is_multiple_of(32) && qmvm_aligned {
            static BF16_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let bf16_v2 = *BF16_V2.get_or_init(|| std::env::var("OCAK_BF16_V2").as_deref() == Ok("1"));
            if bf16_v2 && ty == WType::BF16 && batch <= 5 && x_off.is_multiple_of(4) {
                if let Some(p) = self.ctx.pipelines.qmv_bf16_v2.as_ref() {
                    self.dispatch_raw(
                        p,
                        &[w.buf, x.buf, y.buf, self.ctx.iq_buf],
                        bytemuck::cast_slice(&pc),
                        m.div_ceil(8),
                        1,
                        1,
                    );
                    return;
                }
            }
            // Small batch: one weight read for all tokens.
            let p = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
            self.dispatch_raw(p, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, 1, 1);
            return;
        }
        if batch >= self.ctx.qmmt_min && k.is_multiple_of(32) {
            if self.mmq_prefill && self.qmm_int8(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
                return;
            }
            let p = &self.ctx.pipelines.qmmt[qmmt_index(ty)];
            let (gx, gy) = (m.div_ceil(QMMT_BM), batch.div_ceil(QMMT_BN));
            // Small m with large k (e.g. 24-row hyper-connection / router weights) gives only a
            // few workgroups: split K across workgroup z and sum the partials. On AMD APUs (2-16 CUs),
            // use smaller thresholds so medium K/V projections do not over-split.
            let (split_thresh, split_target) = if self.ctx.is_small_gpu() { (16u32, 32u32) } else { (40u32, 160u32) };
            let splits = if gx * gy < split_thresh {
                (split_target / (gx * gy)).min(k / 512).min(32)
            } else {
                1
            };
            let part = batch as u64 * m as u64 * 4;
            if splits >= 2 && self.scratch_cursor.is_multiple_of(4) && part * splits as u64 <= self.ctx.attn_scratch_bytes {
                let bytes = part * splits as u64;
                if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                    self.barrier();
                    self.scratch_cursor = 0;
                }
                let s_off = self.scratch_cursor;
                self.scratch_cursor += bytes;
                let kchunk = k.div_ceil(splits).next_multiple_of(32);
                let splits = k.div_ceil(kchunk);
                let scratch = self.ctx.attn_scratch;
                let pcs = [
                    off_u32(w_off),
                    off_u32(x_off),
                    off_u32(s_off / 4),
                    k,
                    m,
                    ty.row_bytes(k),
                    batch,
                    kchunk,
                    batch * m,
                ];
                self.dispatch_raw(
                    p,
                    &[w.buf, x.buf, scratch, self.ctx.iq_buf],
                    bytemuck::cast_slice(&pcs),
                    gx,
                    gy,
                    splits,
                );
                self.dep_barrier();
                let n = batch * m;
                let pcr = [off_u32(s_off / 4), off_u32(y_off), n, splits];
                self.dispatch_raw(
                    &self.ctx.pipelines.sum_splits,
                    &[scratch, y.buf],
                    bytemuck::cast_slice(&pcr),
                    n.div_ceil(256),
                    1,
                    1,
                );
                return;
            }
            let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), batch, k, 0];
            self.dispatch_raw(p, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, gy, 1);
            return;
        }
        // Only k not a multiple of 32 (float weights) gets here: one matvec per token. That is `batch` dispatches per
        // matmul: thousands of them in one command buffer hung the GPU in the Qwen3-VL 8B vision encoder (4304-wide
        // FFN), which now pads such widths instead. Say so once if it happens again.
        if batch > 64 {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!("ocak: matmul with k={k} (not a multiple of 32) over {batch} rows runs one matvec per row; pad the weights");
            });
        }
        for b in 0..batch {
            self.qmv(ty, w, w_off, x, x_off + (b * k) as u64, y, y_off + (b * m) as u64, k, m);
        }
    }
}

/// Whether one-token matvecs of this size read their input as int8 (`qmv_int8`).
fn qmv_takes_int8(ty: WType, k: u32, m: u32) -> bool {
    // Tiny matvecs (e.g. Xing's per-head absorbed projections, ~1500 per token) would pay an
    // activation-quantize dispatch and barrier each, serializing work that otherwise overlaps.
    // For Q8_0, narrow matrices (k < 4096, e.g. Inkling's dense layers) stay on the float
    // kernel; wide large Q8_0 matrices (k >= 4096 and >= 2M weights, e.g. Qwen4 hc_down
    // 260x8192) use int8 dot4 for both batch=1 and batch=2..8 (keeping decode/verify identical).
    if !qmv_int8_enabled() || (k as u64) * (m as u64) < (1 << 20) {
        return false;
    }
    // Opt-in `OCAK_Q8_INT8_ALL=1`: all Q8_0 matrices from 1M weights (e.g. Qwen4 attn_q, shexp) use int8 dot4.
    static Q8_INT8_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let q8_all = *Q8_INT8_ALL.get_or_init(|| std::env::var("OCAK_Q8_INT8_ALL").as_deref() == Ok("1"));
    if ty == WType::Q8_0 && !q8_all && ((k as u64) * (m as u64) < (2 << 20) || (k < 4096 && (k as u64) * (m as u64) < (32 << 20))) {
        return false;
    }
    // Q5_1 stays on float decode matvec (qmmq_q5_1 / qmmqg_q5_1 still run in prefill):
    // in Nemotron-H / Cascade-3 shared experts, an un-deferred quant_q8 barrier hurts decode overlap.
    if ty == WType::Q5_1 {
        return false;
    }
    qmmq_index(ty).is_some()
}
