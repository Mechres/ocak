//! `OCAK_HIP_CHECK=1`: looks at the GPU buffers after a prompt whose logits are NaN or all zero, to tell a bad readback
//! from a bad kernel (issue #172). Nothing runs on the GPU before the logits are known to be bad.

use super::*;
use ocak_kv::PAGE_TOKENS;

/// "ok", or what is wrong with these values.
fn describe(v: &[f32]) -> String {
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    if bad > 0 {
        let first = v.iter().find(|x| !x.is_finite()).map_or(0, |x| x.to_bits());
        format!("{bad} of {} NaN or infinite (first bits {first:08x})", v.len())
    } else if v.iter().all(|&x| x == 0.0) {
        "all zero".into()
    } else {
        "ok".into()
    }
}

/// Whether a row of packed FP16 values holds a NaN or infinity, or only zeros.
fn bad_f16_row(row: &[u16]) -> bool {
    row.iter().any(|h| h & 0x7c00 == 0x7c00) || row.iter().all(|h| h & 0x7fff == 0)
}

impl HipExec {
    /// Prints where the values went wrong if `self.logits` is bad. The chunk held `batch` tokens from `pos0` on, and the
    /// logits came from row `row`.
    pub(super) fn check_logits(&self, pos0: usize, batch: usize, row: usize) -> Result<(), ocak_hip::HipError> {
        if std::env::var_os("OCAK_HIP_CHECK").is_none() || describe(&self.logits) == "ok" {
            return Ok(());
        }
        let read = |b: &HipBuffer, at: usize, n: usize| -> Result<String, ocak_hip::HipError> {
            let mut v = vec![0f32; n];
            b.download_at(at * 4, bytemuck::cast_slice_mut(&mut v))?;
            Ok(describe(&v))
        };
        let ne = self.cfg.n_embd;
        eprintln!(
            "[hip-check] bad logits after tokens {pos0}..{}: {}",
            pos0 + batch,
            describe(&self.logits)
        );
        eprintln!("[hip-check] logits read again: {}", read(&self.logits_buf, 0, self.logits.len())?);
        eprintln!("[hip-check] input of the output head: {}", read(&self.hidden_buf, 0, ne)?);
        eprintln!("[hip-check] last hidden state (normed): {}", read(&self.xn, row * ne, ne)?);
        eprintln!("[hip-check] last hidden state: {}", read(&self.x, row * ne, ne)?);
        self.check_kv(pos0, batch)?;
        if self.run_lm_head(&self.hidden_buf).is_ok() {
            self.stream.synchronize()?;
            eprintln!(
                "[hip-check] output head run again: {}",
                read(&self.logits_buf, 0, self.logits.len())?
            );
        }
        Ok(())
    }

    /// The layers whose keys or values are bad; the first one shows in which layer the fault began.
    fn check_kv(&self, pos0: usize, batch: usize) -> Result<(), ocak_hip::HipError> {
        if self.kv_mode != 0 || self.swa.is_some() {
            eprintln!("[hip-check] keys and values: not checked (only for FP16 without sliding windows)");
            return Ok(());
        }
        let mut n_bad = 0;
        for (li, (nkv, hd)) in self.cfg.kv_layer_dims().into_iter().enumerate() {
            let dim = nkv * hd;
            let mut bad = [Vec::new(), Vec::new()];
            let mut buf = vec![0u16; dim];
            for pos in pos0..pos0 + batch {
                let page = self.pt_last[pos / PAGE_TOKENS] as usize;
                for (plane, bad) in bad.iter_mut().enumerate() {
                    // A page holds 16 rows of keys, then 16 rows of values.
                    let at = ((page * 2 + plane) * PAGE_TOKENS + pos % PAGE_TOKENS) * dim * 2;
                    self.kv
                        .download_at(self.kv_layer_off[li] + at, bytemuck::cast_slice_mut(&mut buf))?;
                    if bad_f16_row(&buf) {
                        bad.push(pos);
                    }
                }
            }
            if !(bad[0].is_empty() && bad[1].is_empty()) {
                if n_bad == 0 {
                    eprintln!(
                        "[hip-check] first bad layer {li}: bad keys at tokens {:?}, bad values at tokens {:?}",
                        bad[0], bad[1]
                    );
                }
                n_bad += 1;
            }
        }
        eprintln!("[hip-check] layers with bad keys or values: {n_bad}");
        Ok(())
    }
}
