//! Small steps shared by decode and prefill: projections, norms and embeddings.

use super::*;

impl HipExec {
    /// Applies `ModelConfig::query_scale` to the queries, one row of `qd` values per position.
    pub(super) fn grow_queries(&self, s: &HipStream, qd: u32, pos: impl Iterator<Item = usize>) -> Result<(), ocak_hip::HipError> {
        if self.cfg.attn_temp.is_none() {
            return Ok(());
        }
        let scales: Vec<f32> = pos.map(|p| self.cfg.query_scale(p)).collect();
        let (mut row, row_bytes) = (0, qd as usize * 4);
        for same in scales.chunk_by(|a, b| a == b) {
            if same[0] != 1.0 {
                let q = self.q.sub_buffer(row * row_bytes, same.len() * row_bytes)?;
                self.ops.scale(s, &q, same[0], same.len() as u32 * qd)?;
            }
            row += same.len();
        }
        Ok(())
    }

    pub(super) fn qmv(&self, w: &HipWeight, s: &HipStream, x_f32: &HipBuffer, y: &HipBuffer) -> Result<(), ocak_hip::HipError> {
        if w.ty.is_iq() {
            self.iq_kernels
                .as_ref()
                .unwrap()
                .qmv(w.ty, s, &w.buf, &self.xq, &self.xsc, y, self.iq_tbl.as_ref().unwrap(), w.k, w.m, 1)
        } else {
            self.kernels.qmv(w.ty, s, &w.buf, x_f32, &self.xq, &self.xsc, y, w.k, w.m, 1)
        }
    }

    pub(super) fn qmm(&self, w: &HipWeight, s: &HipStream, x_f32: &HipBuffer, y: &HipBuffer, batch: u32) -> Result<(), ocak_hip::HipError> {
        if w.ty.is_iq() {
            self.iq_kernels.as_ref().unwrap().qmm_with_split(
                w.ty,
                s,
                &w.buf,
                &self.xq,
                &self.xsc,
                y,
                self.iq_tbl.as_ref().unwrap(),
                Some(&self.split_buf),
                w.k,
                w.m,
                batch,
            )
        } else {
            self.kernels.qmm_with_split(
                w.ty,
                s,
                &w.buf,
                x_f32,
                &self.xq,
                &self.xsc,
                y,
                Some(&self.split_buf),
                w.k,
                w.m,
                batch,
            )
        }
    }

    pub(super) fn hadamard_q8(
        &self,
        s: &HipStream,
        src: &HipBuffer,
        k: u32,
        batch: u32,
        gdn_perm: Option<(u32, u32, u32)>,
    ) -> Result<(), ocak_hip::HipError> {
        let signs = self.hdmd_signs.get(&k).map(|b| b.as_ref());
        self.ops
            .hadamard_q8(s, src, signs, None, &self.xq, &self.xsc, k, self.hdmd_block_size, batch, gdn_perm)
    }

    /// Gated FFN activation `act = f(gate) * up` (SwiGLU, or gated GELU for Gemma).
    pub(super) fn act_gate(&self, s: &HipStream, n: u32) -> Result<(), ocak_hip::HipError> {
        if self.cfg.act_gelu {
            self.ops.geglu(s, &self.gate, &self.up, &self.act, n)
        } else {
            self.ops.swiglu(s, &self.gate, &self.up, &self.act, n)
        }
    }

    /// Applies the input-embedding scale (Gemma) and the inverse Hadamard (Prism) after an embedding lookup.
    pub(super) fn kv_hadamard_bs(hd: u32) -> Option<u32> {
        if hd.is_power_of_two() && (32..=1024).contains(&hd) {
            Some(hd)
        } else if hd.is_multiple_of(32) {
            Some(32)
        } else {
            None
        }
    }

    pub(super) fn maybe_inv_hadamard_embd(&self, s: &HipStream, batch: u32) -> Result<(), ocak_hip::HipError> {
        self.embd_post(s, batch, true)
    }

    /// `maybe_inv_hadamard_embd`; `scale`: false for image embeddings, which the model takes unscaled.
    pub(super) fn embd_post(&self, s: &HipStream, batch: u32, scale: bool) -> Result<(), ocak_hip::HipError> {
        if scale && self.cfg.embd_scale != 1.0 {
            self.ops.scale(s, &self.x, self.cfg.embd_scale, batch * self.cfg.n_embd as u32)?;
        }
        if self.embd_inv_hadamard {
            let ne = self.cfg.n_embd as u32;
            let signs = self.hdmd_signs.get(&ne).map(|b| b.as_ref());
            self.ops
                .hadamard(s, &self.x, signs, &self.x, ne, self.hdmd_block_size, batch, true, None)?;
        }
        if scale && self.cfg.embd_norm {
            // Image embeddings arrive normalized.
            self.kernels
                .rms_norm(s, &self.x, &self.ones, &self.x, self.cfg.n_embd as u32, batch, self.cfg.eps)?;
        }
        Ok(())
    }

    pub(super) fn pre_norm(
        &self,
        s: &HipStream,
        norm: Option<&HipBuffer>,
        ne: u32,
        batch: u32,
        with_q8: bool,
    ) -> Result<(), ocak_hip::HipError> {
        match norm {
            Some(w) if with_q8 => self.ops.rms_norm_q8(s, &self.x, w, &self.xn, &self.xq, &self.xsc, ne, self.cfg.eps),
            Some(w) => self.kernels.rms_norm(s, &self.x, w, &self.xn, ne, batch, self.cfg.eps),
            None => {
                self.xn.copy_from_at_async(0, &self.x, 0, (ne * batch) as usize * 4, s)?;
                if with_q8 {
                    self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, ne * batch / 32)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn add_post_and_next_norm_q8(
        &self,
        s: &HipStream,
        post_norm: Option<&HipBuffer>,
        next_norm: Option<&HipBuffer>,
        ne: u32,
        eps: f32,
    ) -> Result<(), ocak_hip::HipError> {
        match (post_norm, next_norm) {
            (Some(pn), Some(nn)) if self.cfg.post_eps != eps => {
                self.kernels.rms_norm(s, &self.o, pn, &self.o, ne, 1, self.cfg.post_eps)?;
                self.ops
                    .add_rms_norm_q8(s, &self.x, &self.o, nn, &self.xn, &self.xq, &self.xsc, ne, eps)
            }
            (Some(pn), Some(nn)) => self
                .hops
                .post_rms_add_rms_norm_q8(s, &self.x, &self.o, pn, nn, &self.xn, &self.xq, &self.xsc, ne, eps),
            (None, Some(nn)) => self
                .ops
                .add_rms_norm_q8(s, &self.x, &self.o, nn, &self.xn, &self.xq, &self.xsc, ne, eps),
            (Some(pn), None) => {
                self.kernels.rms_norm(s, &self.o, pn, &self.o, ne, 1, self.cfg.post_eps)?;
                self.ops.add(s, &self.x, &self.o, &self.x, ne)?;
                self.pre_norm(s, None, ne, 1, true)
            }
            (None, None) => {
                self.ops.add(s, &self.x, &self.o, &self.x, ne)?;
                self.pre_norm(s, None, ne, 1, true)
            }
        }
    }

    pub(super) fn add_next_norm_batch(
        &self,
        s: &HipStream,
        next_norm: Option<&HipBuffer>,
        ne: u32,
        batch: u32,
    ) -> Result<(), ocak_hip::HipError> {
        match next_norm {
            Some(nn) => self.ops.add_rms_norm(s, &self.x, &self.o, nn, &self.xn, ne, batch, self.cfg.eps),
            None => {
                self.ops.add(s, &self.x, &self.o, &self.x, ne * batch)?;
                self.pre_norm(s, None, ne, batch, false)
            }
        }
    }

    /// Prepares the activation operand of `w` for `rows` rows of `src` (row length `k`): the Hadamard
    /// rotation + Q8 quantization, or plain Q8 quantization for quantized weight types, or nothing.
    pub(super) fn prep_act(&self, s: &HipStream, w: &HipWeight, src: &HipBuffer, k: u32, rows: u32) -> Result<(), ocak_hip::HipError> {
        if w.hadamard {
            self.hadamard_q8(s, src, k, rows, None)
        } else if w.ty.uses_q8_act() {
            self.kernels.quant_q8(s, src, &self.xq, &self.xsc, rows * k / 32)
        } else {
            Ok(())
        }
    }

    /// Attention output projection (`wo`) of `rows` rows of `self.attn` into `self.o`.
    pub(super) fn record_wo_batch(&self, s: &HipStream, wo: &HipWeight, rows: u32) -> Result<(), ocak_hip::HipError> {
        self.prep_act(s, wo, &self.attn, wo.k, rows)?;
        self.qmm(wo, s, &self.attn, &self.o, rows)
    }
}
