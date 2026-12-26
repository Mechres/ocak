//! Page tables, KV buffers that grow, and KV pages as text for the disk cache.

use super::*;

/// `four`: the plane uses 4-bit blocks (5 words) instead of 8-bit ones (9 words).
pub(super) fn dequant_q8_words(words: &[u32], head_dim: usize, n_kv_heads: usize, four: bool, out: &mut [f32]) {
    let pairs = head_dim / 2;
    let blocks = pairs.div_ceil(16);
    if four {
        // 4-bit blocks: 4 data words of 8 nibbles (stored q + 8) and the f32 scale word, 5 words per block.
        let head_words = blocks * 5;
        for h in 0..n_kv_heads {
            for blk in 0..blocks {
                let base = h * head_words + blk * 5;
                let d = f32::from_bits(words[base + 4]);
                for wi in 0..4 {
                    let packed = words[base + wi];
                    for j in 0..8 {
                        let e = blk * 32 + wi * 8 + j;
                        let idx = h * head_dim + e;
                        if e < head_dim && idx < out.len() {
                            out[idx] = (((packed >> (4 * j)) & 15) as i32 - 8) as f32 * d;
                        }
                    }
                }
            }
        }
        return;
    }
    let head_words = blocks * 9;
    for h in 0..n_kv_heads {
        for blk in 0..blocks {
            let base = h * head_words + blk * 9;
            let d = f32::from_bits(words[base + 8]);
            for wi in 0..8 {
                let packed = words[base + wi];
                for j in 0..4 {
                    let e = blk * 32 + wi * 4 + j;
                    let idx = h * head_dim + e;
                    if e < head_dim && idx < out.len() {
                        out[idx] = ((packed >> (8 * j)) as u8 as i8) as f32 * d;
                    }
                }
            }
        }
    }
}

/// 4-bit block as `kv_write.comp` makes it: the largest value at -7 or -8, whichever leaves the smaller error with its
/// least-squares scale.
fn quant_q4_block(x: &[f32; 32]) -> (f32, [i32; 32]) {
    let m = x.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    let (mut best, mut out) = (0f32, (1e-20, [0i32; 32]));
    if m.abs() > 1e-18 {
        for top in [7f32, 8.0] {
            let q = x.map(|v| (v * (-top / m)).round().clamp(-8.0, 7.0));
            let xq: f32 = x.iter().zip(&q).map(|(a, b)| a * b).sum();
            let qq: f32 = q.iter().map(|b| b * b).sum();
            if qq > 0.0 && xq * xq > best * qq {
                best = xq * xq / qq;
                out = (xq / qq, q.map(|v| v as i32));
            }
        }
    }
    out
}

pub(super) fn quant_q8_words(vals: &[f32], head_dim: usize, n_kv_heads: usize, four: bool, out: &mut [u32]) {
    let pairs = head_dim / 2;
    let blocks = pairs.div_ceil(16);
    if four {
        let head_words = blocks * 5;
        for h in 0..n_kv_heads {
            for blk in 0..blocks {
                let base = h * head_words + blk * 5;
                let mut x = [0f32; 32];
                for (j, x) in x.iter_mut().enumerate() {
                    let i = h * head_dim + blk * 32 + j;
                    if blk * 32 + j < head_dim && i < vals.len() {
                        *x = vals[i];
                    }
                }
                let (d, q) = quant_q4_block(&x);
                out[base + 4] = d.to_bits();
                for wi in 0..4 {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        packed |= ((q[wi * 8 + j] + 8) as u32) << (4 * j);
                    }
                    out[base + wi] = packed;
                }
            }
        }
        return;
    }
    let head_words = blocks * 9;
    for h in 0..n_kv_heads {
        for blk in 0..blocks {
            let base = h * head_words + blk * 9;
            let mut amax = 0f32;
            for j in 0..32 {
                let i = h * head_dim + blk * 32 + j;
                if blk * 32 + j < head_dim && i < vals.len() {
                    amax = amax.max(vals[i].abs());
                }
            }
            let d = (amax / 127.0).max(1e-20);
            out[base + 8] = d.to_bits();
            for wi in 0..8 {
                let mut packed = 0u32;
                for j in 0..4 {
                    let e = blk * 32 + wi * 4 + j;
                    let i = h * head_dim + e;
                    let q = if e < head_dim && i < vals.len() {
                        (vals[i] / d).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    packed |= ((q as u8) as u32) << (8 * j);
                }
                out[base + wi] = packed;
            }
        }
    }
}

impl VkExec {
    /// Upload the page table unless pt_buf already holds exactly these entries (prefix
    /// comparison is not enough: entries are rewritten when sequences fork / reuse pages).
    pub(super) fn upload_pt(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if let Some(swa) = &self.swa {
            let mut want = Vec::new();
            swa.plan.fill_table(swa.lease, page_table.len(), &mut want);
            self.upload_swa_pt(&want)?;
        }
        self.upload_global_pt(page_table)
    }

    /// Uploads the SWA page table unless `swa.pt` already holds exactly these entries.
    pub(super) fn upload_swa_pt(&mut self, want: &[u32]) -> Result<(), EngineError> {
        let Some(swa) = &mut self.swa else { return Ok(()) };
        if swa.last.len() >= want.len() && swa.last[..want.len()] == *want {
            return Ok(());
        }
        self.ctx
            .upload(&swa.pt, 0, bytemuck::cast_slice(want))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if swa.last.len() < want.len() {
            swa.last.resize(want.len(), 0);
        }
        swa.last[..want.len()].copy_from_slice(want);
        Ok(())
    }

    /// The page table for a layer with sliding window `window` (0 = global attention).
    pub(super) fn pt_for(&self, window: u32) -> &Buffer {
        match &self.swa {
            Some(s) if window > 0 => &s.pt,
            _ => &self.pt_buf,
        }
    }

    /// Grows non-SWA per-layer KV buffers on demand so `need_pages` physical pages fit.
    /// Copies one layer at a time so transient peak memory overhead is a single layer (~few MiB).
    pub(super) fn ensure_kv_cap(&mut self, need_pages: usize) -> Result<(), EngineError> {
        if need_pages <= self.kv_cap_pages {
            return Ok(());
        }
        if need_pages > self.kv_max_pages {
            return Err(EngineError::Context(format!(
                "KV page {need_pages} exceeds pool limit {}",
                self.kv_max_pages
            )));
        }
        let mut new_cap = self.kv_cap_pages.max(64);
        while new_cap < need_pages {
            new_cap = (new_cap * 2).min(self.kv_max_pages);
        }
        for i in 0..self.kv.len() {
            if self.kv_is_swa[i] {
                continue;
            }
            let pw = self.kv_page_words[i];
            let old_bytes = (self.kv_cap_pages * pw) as u64 * 4;
            let new_bytes = ((new_cap * pw) as u64 * 4).max(16);
            let new_buf = if self.kv_gtt {
                self.ctx
                    .create_gtt_buffer(new_bytes)
                    .map_err(|e| EngineError::Backend(e.to_string()))?
            } else {
                self.ctx
                    .create_device_buffer(new_bytes)
                    .map_err(|e| EngineError::Backend(e.to_string()))?
            };
            if old_bytes > 0 {
                let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.copy_buf_bytes(&self.kv[i], &new_buf, old_bytes);
                rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            }
            self.kv[i] = new_buf;
        }
        self.kv_cap_pages = new_cap;
        Ok(())
    }

    pub(super) fn upload_global_pt(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if let Some(&max_p) = page_table.iter().max() {
            self.ensure_kv_cap(max_p as usize + 1)?;
        }
        if self.pt_last.len() >= page_table.len() && self.pt_last[..page_table.len()] == *page_table {
            return Ok(());
        }
        self.ctx
            .upload(&self.pt_buf, 0, bytemuck::cast_slice(page_table))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if self.pt_last.len() < page_table.len() {
            self.pt_last.resize(page_table.len(), 0);
        }
        self.pt_last[..page_table.len()].copy_from_slice(page_table);
        Ok(())
    }
}
