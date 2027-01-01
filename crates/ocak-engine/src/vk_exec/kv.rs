//! Page tables, KV buffers that grow, and KV pages as text for the disk cache.

use super::*;

/// `four`: the plane uses 4-bit blocks (5 words) instead of 8-bit ones (9 words).
/// Row of a KV page, in blocks of 32 values of `block_words` words (see `kv_row_words`): 9 (8 bits), 5 (4 bits) or 3
/// (2 bits). The values stay rotated where the layout rotates them.
pub(super) fn dequant_kv_row(words: &[u32], head_dim: usize, n_kv_heads: usize, block_words: u32, out: &mut [f32]) {
    if block_words == 3 {
        let blocks = head_dim.div_ceil(32);
        for (i, v) in out.iter_mut().enumerate().take(n_kv_heads * head_dim) {
            let (h, e) = (i / head_dim, i % head_dim);
            let base = (h * blocks + e / 32) * 3;
            let code = (words[base + e % 32 / 16] >> (2 * (e % 16))) & 3;
            *v = (code as f32 - 1.5) * f32::from_bits(words[base + 2]);
        }
        return;
    }
    let four = block_words == 5;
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

/// 2-bit block of values that come from one (levels -1.5, -0.5, 0.5 and 1.5 times the scale): finds its scale again, which
/// `kv_write.comp` takes from the values before rounding.
fn requant_q2_block(x: &[f32]) -> [u32; 3] {
    let (lo, hi) = x.iter().fold((f32::MAX, 0f32), |(lo, hi), v| (lo.min(v.abs()), hi.max(v.abs())));
    // Only one size of value: all of them can be the inner levels.
    let d = (if lo > 0.66 * hi { 2.0 * hi } else { hi / 1.5 }).max(1e-20);
    let mut out = [0xAAAA_AAAA, 0xAAAA_AAAA, d.to_bits()];
    for (j, v) in x.iter().enumerate() {
        let code = (v / d + 2.0).floor().clamp(0.0, 3.0) as u32;
        let (w, at) = (j / 16, 2 * (j % 16));
        out[w] = (out[w] & !(3 << at)) | (code << at);
    }
    out
}

pub(super) fn quant_kv_row(vals: &[f32], head_dim: usize, n_kv_heads: usize, block_words: u32, out: &mut [u32]) {
    if block_words == 3 {
        let heads = vals.chunks_exact(head_dim).take(n_kv_heads);
        for (block, out) in heads.flat_map(|h| h.chunks(32)).zip(out.chunks_exact_mut(3)) {
            out.copy_from_slice(&requant_q2_block(block));
        }
        return;
    }
    let four = block_words == 5;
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

    /// Where a sequence's KV lies (`SwaPlan::page_runs`), layer by layer: KV layer, byte offset and bytes, at most
    /// `SEQ_PIECE` each.
    pub(super) fn ring_sequence_pieces(&self, pages: &[u32], lease: usize) -> Vec<(usize, u64, usize)> {
        let Some(swa) = &self.swa else { return Vec::new() };
        let mut out = Vec::new();
        for (layer, &words) in self.kv_page_words.iter().enumerate() {
            let page_bytes = words * 4;
            let most = (crate::qwen4_vk::SEQ_PIECE / page_bytes).max(1);
            for (first, n) in swa.plan.page_runs(layer, lease, pages) {
                for at in (0..n).step_by(most) {
                    out.push((
                        layer,
                        (first as usize + at) as u64 * page_bytes as u64,
                        (n - at).min(most) * page_bytes,
                    ));
                }
            }
        }
        out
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

#[cfg(test)]
mod row_tests {
    use super::*;

    /// A page that goes to disk and back keeps its values, in every layout and with heads that are no multiple of 32.
    #[test]
    fn kv_rows_survive_the_round_trip() {
        for (hd, heads) in [(128usize, 2usize), (80, 3)] {
            for (bw, err) in [(9u32, 0.01f32), (5, 0.16), (3, 1.6)] {
                let words = heads * hd.div_ceil(32) * bw as usize;
                let x: Vec<f32> = (0..heads * hd).map(|i| (i as f32 * 0.7).sin() * (1.0 + (i / 32) as f32)).collect();
                let (mut w, mut once, mut twice) = (vec![0u32; words], vec![0f32; x.len()], vec![0f32; x.len()]);
                if bw == 3 {
                    // As `kv_write.comp` makes them: any codes and a scale per block.
                    for (i, b) in w.chunks_exact_mut(3).enumerate() {
                        b.copy_from_slice(&[0x1B2D_93C6u32.rotate_left(i as u32), 0xE471_0FA5, (0.3 + i as f32).to_bits()]);
                    }
                } else {
                    quant_kv_row(&x, hd, heads, bw, &mut w);
                }
                dequant_kv_row(&w, hd, heads, bw, &mut once);
                if bw != 3 {
                    let most = x.iter().zip(&once).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(most < err * (1.0 + (x.len() / 32) as f32), "{bw}: {most}");
                }
                quant_kv_row(&once, hd, heads, bw, &mut w);
                dequant_kv_row(&w, hd, heads, bw, &mut twice);
                for (a, b) in once.iter().zip(&twice) {
                    assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{bw} words, head {hd}: {a} became {b}");
                }
            }
        }
        // Blocks with one size of value, and zeros.
        for x in [vec![0.5f32; 32], vec![-3.0; 20], vec![0.0; 32]] {
            let (mut w, mut y) = ([0u32; 3], vec![0f32; x.len()]);
            quant_kv_row(&x, x.len(), 1, 3, &mut w);
            dequant_kv_row(&w, x.len(), 1, 3, &mut y);
            assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5), "{x:?} {y:?}");
        }
    }
}
