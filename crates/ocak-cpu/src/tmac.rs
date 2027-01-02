//! Experimental CPU low-bit kernels:
//! 1. T-MAC-style AVX2 `vpshufb` LUT GEMV for Q4_0 (4 bit-planes, 4 weights/nibble) and Q2_0 (2 bit-planes).
//! 2. 4-row interleaved weight repacking (`_R4`) for Q4_0 and Q4_K (zero extra bytes, lossless vs GGML).
//!
//! All paths here are opt-in / standalone so default `ocak-cpu` kernels remain untouched.

use crate::q8::{Q8Act, Q8Batch};
use half::f16;
use ocak_gguf::quant::get_scale_min_k4;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
fn h(b: &[u8], o: usize) -> f32 {
    f16::from_le_bytes([b[o], b[o + 1]]).to_f32()
}

// ============================================================================
// 1. 4-Row Interleaved Q4_0 (`RepackedQ4_0R4`) — lossless, zero-overhead layout
// ============================================================================

/// 4-row interleaved Q4_0 matrix: groups of 4 rows are stored block-by-block so one
/// activation block load serves 4 rows with sequential cache-line access.
pub struct RepackedQ4_0R4 {
    pub k: usize,
    pub m: usize,
    /// Per 4-row group `g` and block `b`: `[d0, d1, d2, d3]` as pre-converted `f32`.
    pub scales: Vec<[f32; 4]>,
    /// Per 4-row group `g` and block `b`: `4 * 16 = 64` bytes of raw Q4_0 nibbles (1 cache line).
    pub qs: Vec<[u8; 64]>,
}

impl RepackedQ4_0R4 {
    pub fn from_q4_0(w: &[u8], k: usize, m: usize) -> Self {
        assert!(k.is_multiple_of(32));
        let nb = k / 32;
        let rb = nb * 18;
        assert!(w.len() >= rb * m);
        let ng = m.div_ceil(4);
        let mut scales = vec![[0.0f32; 4]; ng * nb];
        let mut qs = vec![[0u8; 64]; ng * nb];
        for g in 0..ng {
            for b in 0..nb {
                let idx = g * nb + b;
                for r in 0..4 {
                    let row = g * 4 + r;
                    if row < m {
                        let blk = &w[row * rb + b * 18..row * rb + (b + 1) * 18];
                        scales[idx][r] = h(blk, 0);
                        qs[idx][r * 16..(r + 1) * 16].copy_from_slice(&blk[2..18]);
                    }
                }
            }
        }
        Self { k, m, scales, qs }
    }

    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        assert!(x.len() >= self.k && y.len() >= self.m);
        crate::q8::with_quantized(&x[..self.k], |a| self.gemv_q8(a, y));
    }

    pub fn gemv_q8(&self, a: &Q8Act, y: &mut [f32]) {
        let nb = self.k / 32;
        let ng = self.m.div_ceil(4);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let chunk = 8usize; // 32 rows per job
            let n_jobs = ng.div_ceil(chunk);
            let y_ptr = SyncMutF32(y.as_mut_ptr());
            crate::pool::parallel_for(n_jobs, |ji| {
                let g0 = ji * chunk;
                let g1 = (g0 + chunk).min(ng);
                for g in g0..g1 {
                    let out4 = unsafe { dot4rows_q4_0_r4_avx2(&self.scales[g * nb..], &self.qs[g * nb..], nb, a) };
                    let r0 = g * 4;
                    let rem = (self.m - r0).min(4);
                    unsafe {
                        for r in 0..rem {
                            *y_ptr.ptr().add(r0 + r) = out4[r];
                        }
                    }
                }
            });
            return;
        }
        for g in 0..ng {
            let mut acc = [0.0f32; 4];
            for b in 0..nb {
                let idx = g * nb + b;
                let d4 = self.scales[idx];
                let q64 = &self.qs[idx];
                let xq = &a.qs[b * 32..b * 32 + 32];
                let xd = a.d[b];
                let xsum = a.sum[b] * 8;
                for r in 0..4 {
                    let mut isum = 0i32;
                    for j in 0..16 {
                        let byte = q64[r * 16 + j];
                        isum += (byte & 0x0F) as i32 * xq[j] as i32;
                        isum += (byte >> 4) as i32 * xq[j + 16] as i32;
                    }
                    acc[r] += d4[r] * xd * (isum - xsum) as f32;
                }
            }
            for r in 0..4 {
                if g * 4 + r < self.m {
                    y[g * 4 + r] = acc[r];
                }
            }
        }
    }

    pub fn gemm(&self, xs: &[f32], ys: &mut [f32], n: usize) {
        if n == 1 {
            return self.gemv(xs, ys);
        }
        let nb = self.k / 32;
        let ng = self.m.div_ceil(4);
        let ys_ptr = SyncMutF32(ys.as_mut_ptr());
        crate::q8::with_batch(xs, self.k, n, true, |batch| {
            let n_threads = crate::pool::num_threads();
            let g_chunk = ng.div_ceil(n_threads * 2).max(4);
            let n_jobs = ng.div_ceil(g_chunk);
            crate::pool::parallel_for(n_jobs, |ji| {
                let g0 = ji * g_chunk;
                let g1 = (g0 + g_chunk).min(ng);
                for g in g0..g1 {
                    let r0 = g * 4;
                    let rem_r = (self.m - r0).min(4);
                    for tile in 0..batch.n_tiles {
                        let t0 = tile * 8;
                        let rem_t = (n - t0).min(8);
                        #[cfg(target_arch = "x86_64")]
                        let out = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                            unsafe { dot4rows_tile8_q4_0_r4_avx2(&self.scales[g * nb..], &self.qs[g * nb..], nb, batch, tile) }
                        } else {
                            [[0.0f32; 8]; 4]
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let out = [[0.0f32; 8]; 4];
                        unsafe {
                            for j in 0..rem_t {
                                let dst = ys_ptr.ptr().add((t0 + j) * self.m + r0);
                                for r in 0..rem_r {
                                    *dst.add(r) = out[r][j];
                                }
                            }
                        }
                    }
                }
            });
        });
    }
}

// ============================================================================
// 2. 4-Row Interleaved Q4_K (`RepackedQ4KR4`) — lossless, EXACT same byte size
// ============================================================================

/// 4-row interleaved Q4_K matrix: exact same 144 bytes per 256-weight superblock (zero RAM bloat).
/// Each 4-row group stores superblock `sb` as 4 contiguous 16-byte headers followed by 4 contiguous
/// 128-byte nibble payloads (`576` bytes = 9 cache lines), so one Q8 activation load serves 4 rows.
pub struct RepackedQ4KR4 {
    pub k: usize,
    pub m: usize,
    /// `[ng * n_sb]` blocks of 4 interleaved Q4_K superblocks (`4 * 144 = 576` bytes).
    /// Layout inside each 576-byte superblock group:
    /// - `[0..64)`   : 4 x 16B headers (`d: f16, dmin: f16, scales[12]`)
    /// - `[64..576)` : for `g = 0..4` (32-byte nibble slice), 4 rows x 32B (`128B` per `g`).
    pub data: Vec<u8>,
}

const Q4K_R4_SB_BYTES: usize = 4 * 144; // 576

impl RepackedQ4KR4 {
    pub fn from_q4_k(w: &[u8], k: usize, m: usize) -> Self {
        assert!(k.is_multiple_of(256));
        let n_sb = k / 256;
        let rb = n_sb * 144;
        assert!(w.len() >= rb * m);
        let ng = m.div_ceil(4);
        let mut data = vec![0u8; ng * n_sb * Q4K_R4_SB_BYTES];
        for g in 0..ng {
            for sb in 0..n_sb {
                let dst = &mut data[(g * n_sb + sb) * Q4K_R4_SB_BYTES..][..Q4K_R4_SB_BYTES];
                for r in 0..4 {
                    let row = g * 4 + r;
                    if row < m {
                        let src = &w[row * rb + sb * 144..row * rb + (sb + 1) * 144];
                        dst[r * 16..(r + 1) * 16].copy_from_slice(&src[0..16]);
                        for sub in 0..4 {
                            let qdst = 64 + sub * 128 + r * 32;
                            dst[qdst..qdst + 32].copy_from_slice(&src[16 + sub * 32..16 + (sub + 1) * 32]);
                        }
                    }
                }
            }
        }
        Self { k, m, data }
    }

    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        assert!(x.len() >= self.k && y.len() >= self.m);
        crate::q8::with_quantized(&x[..self.k], |a| self.gemv_q8(a, y));
    }

    pub fn gemv_q8(&self, a: &Q8Act, y: &mut [f32]) {
        let n_sb = self.k / 256;
        let ng = self.m.div_ceil(4);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            let chunk = 8usize; // 32 rows per job
            let n_jobs = ng.div_ceil(chunk);
            let y_ptr = SyncMutF32(y.as_mut_ptr());
            let sb_stride = n_sb * Q4K_R4_SB_BYTES;
            crate::pool::parallel_for(n_jobs, |ji| {
                let g0 = ji * chunk;
                let g1 = (g0 + chunk).min(ng);
                for g in g0..g1 {
                    let out4 = unsafe { dot4rows_q4_k_r4_avx2(self.data.as_ptr().add(g * sb_stride), n_sb, a) };
                    let r0 = g * 4;
                    let rem = (self.m - r0).min(4);
                    unsafe {
                        for r in 0..rem {
                            *y_ptr.ptr().add(r0 + r) = out4[r];
                        }
                    }
                }
            });
            return;
        }
        // Scalar fallback
        for g in 0..ng {
            let mut acc = [0.0f32; 4];
            for sb in 0..n_sb {
                let blk = &self.data[(g * n_sb + sb) * Q4K_R4_SB_BYTES..][..Q4K_R4_SB_BYTES];
                for r in 0..4 {
                    let hdr = &blk[r * 16..(r + 1) * 16];
                    let d = h(hdr, 0);
                    let dmin = h(hdr, 2);
                    let sc = &hdr[4..16];
                    for sub in 0..4 {
                        let (s0, m0) = get_scale_min_k4(2 * sub, sc);
                        let (s1, m1) = get_scale_min_k4(2 * sub + 1, sc);
                        let qp = &blk[64 + sub * 128 + r * 32..][..32];
                        let bi0 = sb * 8 + 2 * sub;
                        let bi1 = bi0 + 1;
                        let mut i0 = 0i32;
                        let mut i1 = 0i32;
                        for j in 0..32 {
                            i0 += (qp[j] & 0x0F) as i32 * a.qs[bi0 * 32 + j] as i32;
                            i1 += (qp[j] >> 4) as i32 * a.qs[bi1 * 32 + j] as i32;
                        }
                        acc[r] += d * s0 as f32 * a.d[bi0] * i0 as f32 - dmin * m0 as f32 * a.dsum[bi0];
                        acc[r] += d * s1 as f32 * a.d[bi1] * i1 as f32 - dmin * m1 as f32 * a.dsum[bi1];
                    }
                }
            }
            for r in 0..4 {
                if g * 4 + r < self.m {
                    y[g * 4 + r] = acc[r];
                }
            }
        }
    }

    pub fn gemm(&self, xs: &[f32], ys: &mut [f32], n: usize) {
        if n == 1 {
            return self.gemv(xs, ys);
        }
        let n_sb = self.k / 256;
        let ng = self.m.div_ceil(4);
        let sb_stride = n_sb * Q4K_R4_SB_BYTES;
        let ys_ptr = SyncMutF32(ys.as_mut_ptr());
        crate::q8::with_batch(xs, self.k, n, true, |batch| {
            let n_threads = crate::pool::num_threads();
            let g_chunk = ng.div_ceil(n_threads * 2).max(4);
            let n_jobs = ng.div_ceil(g_chunk);
            crate::pool::parallel_for(n_jobs, |ji| {
                let g0 = ji * g_chunk;
                let g1 = (g0 + g_chunk).min(ng);
                for g in g0..g1 {
                    let r0 = g * 4;
                    let rem_r = (self.m - r0).min(4);
                    for tile in 0..batch.n_tiles {
                        let t0 = tile * 8;
                        let rem_t = (n - t0).min(8);
                        #[cfg(target_arch = "x86_64")]
                        let out = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
                        {
                            unsafe { dot4rows_tile8_q4_k_r4_avx2(self.data.as_ptr().add(g * sb_stride), n_sb, batch, tile) }
                        } else {
                            [[0.0f32; 8]; 4]
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let out = [[0.0f32; 8]; 4];
                        unsafe {
                            for j in 0..rem_t {
                                let dst = ys_ptr.ptr().add((t0 + j) * self.m + r0);
                                for r in 0..rem_r {
                                    *dst.add(r) = out[r][j];
                                }
                            }
                        }
                    }
                }
            });
        });
    }
}

// ============================================================================
// 3. T-MAC AVX2 `vpshufb` Bit-Serial LUT for Q4_0 and Q2_0
// ============================================================================

/// Precomputed 16-entry signed `i8` LUTs for T-MAC bit-serial lookup over an activation vector `x`:
/// For each 32-element block `b`, `x` is quantized into `[-31, 31]` (so any subset sum of 4 values
/// fits strictly in `[-124, 124] ⊂ i8` with zero overflow!). Each 4-element group `g = 0..7` gets a
/// 16-byte table `lut[mask] = sum_{j: (mask>>j)&1 == 1} xq[4g+j]`, stored as 4 YMM pairs (`8 x 16B`).
pub struct TmacLut {
    pub n_blocks: usize,
    /// `n_blocks * 8 * 16` bytes = 128 bytes per 32-element block (one 16-byte LUT per 4 elements).
    pub luts: Vec<i8>,
    /// Block scales `amax / 31.0` (`f32`).
    pub d: Vec<f32>,
    /// `d[b] * sum(xq[b*32..b*32+32])` for subtracting zero-point offsets (`-8` for Q4_0, `-1` for Q2_0).
    pub dsum: Vec<f32>,
}

impl TmacLut {
    pub fn build(x: &[f32]) -> Self {
        assert!(x.len().is_multiple_of(32));
        let nb = x.len() / 32;
        let mut luts = vec![0i8; nb * 128];
        let mut d = vec![0.0f32; nb];
        let mut dsum = vec![0.0f32; nb];
        for b in 0..nb {
            let xb = &x[b * 32..b * 32 + 32];
            let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = amax / 31.0;
            let inv = if amax > 0.0 { 31.0 / amax } else { 0.0 };
            d[b] = scale;
            let mut sum = 0i32;
            let mut q = [0i8; 32];
            for j in 0..32 {
                let r = (xb[j] * inv).round().clamp(-31.0, 31.0) as i32;
                q[j] = r as i8;
                sum += r;
            }
            dsum[b] = scale * sum as f32;
            // Build 8 16-byte LUTs (one per 4 consecutive weights).
            for g in 0..8 {
                let (x0, x1, x2, x3) = (q[4 * g], q[4 * g + 1], q[4 * g + 2], q[4 * g + 3]);
                let dst = &mut luts[b * 128 + g * 16..][..16];
                dst[0] = 0;
                dst[1] = x0;
                dst[2] = x1;
                dst[3] = x0 + x1;
                dst[4] = x2;
                dst[5] = x0 + x2;
                dst[6] = x1 + x2;
                dst[7] = x0 + x1 + x2;
                dst[8] = x3;
                dst[9] = x0 + x3;
                dst[10] = x1 + x3;
                dst[11] = x0 + x1 + x3;
                dst[12] = x2 + x3;
                dst[13] = x0 + x2 + x3;
                dst[14] = x1 + x2 + x3;
                dst[15] = x0 + x1 + x2 + x3;
            }
        }
        Self {
            n_blocks: nb,
            luts,
            d,
            dsum,
        }
    }
}

/// Bit-serial T-MAC repacked Q4_0 matrix (16 rows per tile for high LUT reuse in AVX2 `vpshufb`).
/// For each 16-row tile, block `b`, and bit-plane `p ∈ 0..4`:
/// - `8` 4-element groups `g = 0..8`, each holding 16 4-bit indices (one per row!) packed into
///   `8` bytes (`lo` nibble = row `0..8`, `hi` nibble = row `8..16`), OR `16` bytes unpacked for
///   zero-shift `vpshufb` across 16 rows in ONE instruction!
/// Storing 16 rows packed as `8` bytes (`lo` = rows 0..8, `hi` = rows 8..16) -> 16 bytes per pair of
/// groups `(2g, 2g+1)`, keeping EXACTLY 4 bits/weight (ZERO weight bloat vs Q4_0!).
/// Even better: 32 rows per tile (`lo` nibble = rows 0..16, `hi` nibble = rows 16..32) = 16 bytes per
/// group `g` per bit-plane `p`, so ONE `_mm_loadu_si128` + mask/shift feeds TWO 16-row `_mm_shuffle_epi8`
/// (or ONE 32-row `_mm256_shuffle_epi8` with duplicated 16-byte LUT in both 128-bit lanes!!)!
pub struct RepackedQ4_0Tmac {
    pub k: usize,
    pub m: usize,
    /// Per 32-row tile `t` and block `b`: 32 `f32` scales.
    pub scales: Vec<[f32; 32]>,
    /// Per 32-row tile `t`, block `b`, bit-plane `p ∈ 0..4`, group `g ∈ 0..8`:
    /// 16 bytes where byte `r ∈ 0..16` holds `(idx_row_{r+16} << 4) | idx_row_r`.
    /// Total bytes = `nt * nb * 4 * 8 * 16 = nt * nb * 512` = 16 bytes/row/block = EXACTLY 4 bits/weight!
    pub planes: Vec<u8>,
}

impl RepackedQ4_0Tmac {
    pub fn from_q4_0(w: &[u8], k: usize, m: usize) -> Self {
        assert!(k.is_multiple_of(32));
        let nb = k / 32;
        let rb = nb * 18;
        assert!(w.len() >= rb * m);
        let nt = m.div_ceil(32);
        let mut scales = vec![[0.0f32; 32]; nt * nb];
        let mut planes = vec![0u8; nt * nb * 512];
        for t in 0..nt {
            for b in 0..nb {
                let mut w32 = [[0u8; 32]; 32];
                for r in 0..32 {
                    let row = t * 32 + r;
                    if row < m {
                        let blk = &w[row * rb + b * 18..row * rb + (b + 1) * 18];
                        scales[t * nb + b][r] = h(blk, 0);
                        for j in 0..16 {
                            w32[r][j] = blk[2 + j] & 0x0F;
                            w32[r][j + 16] = blk[2 + j] >> 4;
                        }
                    }
                }
                let dst = &mut planes[(t * nb + b) * 512..][..512];
                for p in 0..4 {
                    for g in 0..8 {
                        let off = (p * 8 + g) * 16;
                        for r in 0..16 {
                            let mut lo = 0u8;
                            let mut hi = 0u8;
                            for j in 0..4 {
                                lo |= ((w32[r][4 * g + j] >> p) & 1) << j;
                                hi |= ((w32[r + 16][4 * g + j] >> p) & 1) << j;
                            }
                            dst[off + r] = lo | (hi << 4);
                        }
                    }
                }
            }
        }
        Self { k, m, scales, planes }
    }

    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        let lut = TmacLut::build(&x[..self.k]);
        self.gemv_lut(&lut, y);
    }

    pub fn gemv_lut(&self, lut: &TmacLut, y: &mut [f32]) {
        let nb = self.k / 32;
        let nt = self.m.div_ceil(32);
        let y_ptr = SyncMutF32(y.as_mut_ptr());
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        crate::pool::parallel_for(nt, |t| {
            let out32 = if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    tmac_tile32_q4_0_avx2(&self.scales[t * nb..], &self.planes[t * nb * 512..], nb, lut)
                }
                #[cfg(not(target_arch = "x86_64"))]
                [0.0f32; 32]
            } else {
                tmac_tile32_q4_0_scalar(&self.scales[t * nb..], &self.planes[t * nb * 512..], nb, lut)
            };
            let r0 = t * 32;
            let rem = (self.m - r0).min(32);
            unsafe {
                for r in 0..rem {
                    *y_ptr.ptr().add(r0 + r) = out32[r];
                }
            }
        });
    }
}

/// Bit-serial T-MAC repacked Q2_0 matrix (2 bit-planes -> HALF the `vpshufb` instructions of Q4_0!).
/// Q2_0 stores 64 weights per 18-byte block (2 bytes f16 scale + 16 bytes of 2-bit codes `c ∈ {0,1,2,3}`,
/// weight = `d * (c - 1)`). Stored with exact 2.25 bpw (zero byte bloat: 32 f16 scales per 64-element block).
pub struct RepackedQ2_0Tmac {
    pub k: usize,
    pub m: usize,
    /// Per 32-row tile `t` and 64-element block `b64`: 32 `f16` scales (64 bytes = 2 bytes/row/64-blk, exact Q2_0 size).
    pub scales: Vec<[u16; 32]>,
    /// Per 32-row tile `t`, 32-element sub-block `b`, bit-plane `p ∈ 0..2`, group `g ∈ 0..8`: 16 bytes.
    pub planes: Vec<u8>,
}

impl RepackedQ2_0Tmac {
    pub fn from_q2_0(w: &[u8], k: usize, m: usize) -> Self {
        assert!(k.is_multiple_of(64));
        let nb64 = k / 64;
        let nb = k / 32;
        let rb = nb64 * 18;
        assert!(w.len() >= rb * m);
        let nt = m.div_ceil(32);
        let mut scales = vec![[0u16; 32]; nt * nb64];
        let mut planes = vec![0u8; nt * nb * 256];
        for t in 0..nt {
            for b64 in 0..nb64 {
                for r in 0..32 {
                    let row = t * 32 + r;
                    if row < m {
                        let blk = &w[row * rb + b64 * 18..row * rb + (b64 + 1) * 18];
                        scales[t * nb64 + b64][r] = u16::from_le_bytes([blk[0], blk[1]]);
                    }
                }
                for half_i in 0..2 {
                    let b = b64 * 2 + half_i;
                    let mut w32 = [[0u8; 32]; 32];
                    for r in 0..32 {
                        let row = t * 32 + r;
                        if row < m {
                            let blk = &w[row * rb + b64 * 18..row * rb + (b64 + 1) * 18];
                            let src = &blk[2 + half_i * 8..2 + (half_i + 1) * 8];
                            for j in 0..8 {
                                let byte = src[j];
                                w32[r][4 * j] = byte & 3;
                                w32[r][4 * j + 1] = (byte >> 2) & 3;
                                w32[r][4 * j + 2] = (byte >> 4) & 3;
                                w32[r][4 * j + 3] = (byte >> 6) & 3;
                            }
                        }
                    }
                    let dst = &mut planes[(t * nb + b) * 256..][..256];
                    for p in 0..2 {
                        for g in 0..8 {
                            let off = (p * 8 + g) * 16;
                            for r in 0..16 {
                                let mut lo = 0u8;
                                let mut hi = 0u8;
                                for j in 0..4 {
                                    lo |= ((w32[r][4 * g + j] >> p) & 1) << j;
                                    hi |= ((w32[r + 16][4 * g + j] >> p) & 1) << j;
                                }
                                dst[off + r] = lo | (hi << 4);
                            }
                        }
                    }
                }
            }
        }
        Self { k, m, scales, planes }
    }

    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        let lut = TmacLut::build(&x[..self.k]);
        self.gemv_lut(&lut, y);
    }

    pub fn gemv_lut(&self, lut: &TmacLut, y: &mut [f32]) {
        let nb64 = self.k / 64;
        let nb = self.k / 32;
        let nt = self.m.div_ceil(32);
        let y_ptr = SyncMutF32(y.as_mut_ptr());
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        crate::pool::parallel_for(nt, |t| {
            let out32 = if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    tmac_tile32_q2_0_avx2(&self.scales[t * nb64..], &self.planes[t * nb * 256..], nb64, lut)
                }
                #[cfg(not(target_arch = "x86_64"))]
                [0.0f32; 32]
            } else {
                tmac_tile32_q2_0_scalar(&self.scales[t * nb64..], &self.planes[t * nb * 256..], nb64, lut)
            };
            let r0 = t * 32;
            let rem = (self.m - r0).min(32);
            unsafe {
                for r in 0..rem {
                    *y_ptr.ptr().add(r0 + r) = out32[r];
                }
            }
        });
    }

    /// Batched T-MAC GEMM: builds LUTs once per token and reuses each 32-row tile of weights across all `n` tokens.
    pub fn gemm(&self, xs: &[f32], ys: &mut [f32], n: usize) {
        if n == 1 {
            return self.gemv(xs, ys);
        }
        let nb64 = self.k / 64;
        let nb = self.k / 32;
        let nt = self.m.div_ceil(32);
        let luts: Vec<TmacLut> = (0..n).map(|tok| TmacLut::build(&xs[tok * self.k..(tok + 1) * self.k])).collect();
        let ys_ptr = SyncMutF32(ys.as_mut_ptr());
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        crate::pool::parallel_for(nt, |t| {
            let r0 = t * 32;
            let rem = (self.m - r0).min(32);
            let sc = &self.scales[t * nb64..];
            let pl = &self.planes[t * nb * 256..];
            for (tok, lut) in luts.iter().enumerate() {
                let out32 = if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        tmac_tile32_q2_0_avx2(sc, pl, nb64, lut)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    [0.0f32; 32]
                } else {
                    tmac_tile32_q2_0_scalar(sc, pl, nb64, lut)
                };
                unsafe {
                    let dst = ys_ptr.ptr().add(tok * self.m + r0);
                    for r in 0..rem {
                        *dst.add(r) = out32[r];
                    }
                }
            }
        });
    }
}

fn tmac_tile32_q4_0_scalar(scales: &[[f32; 32]], planes: &[u8], nb: usize, lut: &TmacLut) -> [f32; 32] {
    let mut acc = [0.0f32; 32];
    for b in 0..nb {
        let l = &lut.luts[b * 128..][..128];
        let pbase = &planes[b * 512..][..512];
        let mut s = [0i32; 32];
        for p in 0..4 {
            let sh = 1i32 << p;
            for g in 0..8 {
                let lg = &l[g * 16..][..16];
                let pg = &pbase[(p * 8 + g) * 16..][..16];
                for r in 0..16 {
                    s[r] += lg[(pg[r] & 0x0F) as usize] as i32 * sh;
                    s[r + 16] += lg[(pg[r] >> 4) as usize] as i32 * sh;
                }
            }
        }
        let xd = lut.d[b];
        let off = 8.0 * lut.dsum[b];
        for r in 0..32 {
            acc[r] += scales[b][r] * (s[r] as f32 * xd - off);
        }
    }
    acc
}

fn tmac_tile32_q2_0_scalar(scales: &[[u16; 32]], planes: &[u8], nb64: usize, lut: &TmacLut) -> [f32; 32] {
    let mut acc = [0.0f32; 32];
    for b64 in 0..nb64 {
        let sc: [f32; 32] = std::array::from_fn(|r| f16::from_bits(scales[b64][r]).to_f32());
        for half_i in 0..2 {
            let b = b64 * 2 + half_i;
            let l = &lut.luts[b * 128..][..128];
            let pbase = &planes[b * 256..][..256];
            let mut s = [0i32; 32];
            for p in 0..2 {
                let sh = 1i32 << p;
                for g in 0..8 {
                    let lg = &l[g * 16..][..16];
                    let pg = &pbase[(p * 8 + g) * 16..][..16];
                    for r in 0..16 {
                        s[r] += lg[(pg[r] & 0x0F) as usize] as i32 * sh;
                        s[r + 16] += lg[(pg[r] >> 4) as usize] as i32 * sh;
                    }
                }
            }
            let xd = lut.d[b];
            let off = lut.dsum[b];
            for r in 0..32 {
                acc[r] += sc[r] * (s[r] as f32 * xd - off);
            }
        }
    }
    acc
}

#[derive(Copy, Clone)]
struct SyncMutF32(*mut f32);
impl SyncMutF32 {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}
unsafe impl Sync for SyncMutF32 {}
unsafe impl Send for SyncMutF32 {}

// ============================================================================
// AVX2 Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4rows_q4_0_r4_avx2(scales: &[[f32; 4]], qs: &[[u8; 64]], nb: usize, a: &Q8Act) -> [f32; 4] {
    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut min0 = 0.0f32;
    let mut min1 = 0.0f32;
    let mut min2 = 0.0f32;
    let mut min3 = 0.0f32;
    for b in 0..nb {
        let xv = _mm256_loadu_si256(a.qs.as_ptr().add(b * 32) as *const __m256i);
        let xd = a.d[b];
        let xoff = 8.0 * a.dsum[b];
        let d4 = *scales.get_unchecked(b);
        let qp = qs.get_unchecked(b).as_ptr();

        let r0 = _mm_loadu_si128(qp as *const __m128i);
        let r1 = _mm_loadu_si128(qp.add(16) as *const __m128i);
        let r2 = _mm_loadu_si128(qp.add(32) as *const __m128i);
        let r3 = _mm_loadu_si128(qp.add(48) as *const __m128i);

        let w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(r0), mask), _mm_and_si128(r0, mask));
        let w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(r1), mask), _mm_and_si128(r1, mask));
        let w2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(r2), mask), _mm_and_si128(r2, mask));
        let w3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(r3), mask), _mm_and_si128(r3, mask));

        let p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones));
        let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), ones));
        let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones));
        let p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv), ones));

        acc0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(d4[0] * xd), acc0);
        acc1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(d4[1] * xd), acc1);
        acc2 = _mm256_fmadd_ps(p2, _mm256_set1_ps(d4[2] * xd), acc2);
        acc3 = _mm256_fmadd_ps(p3, _mm256_set1_ps(d4[3] * xd), acc3);

        min0 += d4[0] * xoff;
        min1 += d4[1] * xoff;
        min2 += d4[2] * xoff;
        min3 += d4[3] * xoff;
    }
    [
        hsum256(acc0) - min0,
        hsum256(acc1) - min1,
        hsum256(acc2) - min2,
        hsum256(acc3) - min3,
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot8_u8_block_local(wu: __m256i, xq: *const u8, ones: __m256i) -> __m256i {
    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq as *const __m256i)), ones);
    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(32) as *const __m256i)), ones);
    let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(64) as *const __m256i)), ones);
    let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(96) as *const __m256i)), ones);
    let p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(128) as *const __m256i)), ones);
    let p5 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(160) as *const __m256i)), ones);
    let p6 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(192) as *const __m256i)), ones);
    let p7 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256(xq.add(224) as *const __m256i)), ones);
    let s01 = _mm256_hadd_epi32(p0, p1);
    let s23 = _mm256_hadd_epi32(p2, p3);
    let s45 = _mm256_hadd_epi32(p4, p5);
    let s67 = _mm256_hadd_epi32(p6, p7);
    let t0 = _mm256_hadd_epi32(s01, s23);
    let t1 = _mm256_hadd_epi32(s45, s67);
    let lo = _mm256_permute2x128_si256::<0x20>(t0, t1);
    let hi = _mm256_permute2x128_si256::<0x31>(t0, t1);
    _mm256_add_epi32(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4rows_tile8_q4_0_r4_avx2(scales: &[[f32; 4]], qs: &[[u8; 64]], nb: usize, batch: &Q8Batch, tile: usize) -> [[f32; 8]; 4] {
    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let eight = _mm256_set1_ps(8.0);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut xq = batch.qs.as_ptr().add(tile * nb * 256) as *const u8;
    let mut dp = batch.d.as_ptr().add(tile * nb * 8);
    let mut dsp = batch.dsum.as_ptr().add(tile * nb * 8);
    for b in 0..nb {
        let xd = _mm256_loadu_ps(dp);
        let xoff = _mm256_mul_ps(eight, _mm256_loadu_ps(dsp));
        let d4 = *scales.get_unchecked(b);
        let qp = qs.get_unchecked(b).as_ptr();
        for r in 0..4 {
            let raw = _mm_loadu_si128(qp.add(r * 16) as *const __m128i);
            let wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask), _mm_and_si128(raw, mask));
            let f = _mm256_cvtepi32_ps(dot8_u8_block_local(wu, xq, ones));
            let vd = _mm256_set1_ps(d4[r]);
            acc[r] = _mm256_fmadd_ps(vd, _mm256_fmsub_ps(f, xd, xoff), acc[r]);
        }
        xq = xq.add(256);
        dp = dp.add(8);
        dsp = dsp.add(8);
    }
    let mut out = [[0.0f32; 8]; 4];
    for r in 0..4 {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn f16_bits_local(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_sc_min_k4(sc_ptr: *const u8) -> ([f32; 8], [f32; 8]) {
    let mut s = [0.0f32; 8];
    let mut m = [0.0f32; 8];
    let p = std::slice::from_raw_parts(sc_ptr, 12);
    for j in 0..4 {
        s[j] = (p[j] & 63) as f32;
        m[j] = (p[j + 4] & 63) as f32;
    }
    for j in 4..8 {
        s[j] = ((p[j + 4] & 0x0F) | ((p[j - 4] >> 6) << 4)) as f32;
        m[j] = ((p[j + 4] >> 4) | ((p[j] >> 6) << 4)) as f32;
    }
    (s, m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4rows_q4_k_r4_avx2(mut wp: *const u8, n_sb: usize, a: &Q8Act) -> [f32; 4] {
    let mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut min0 = 0.0f32;
    let mut min1 = 0.0f32;
    let mut min2 = 0.0f32;
    let mut min3 = 0.0f32;
    for sb in 0..n_sb {
        let mut sc = [[0.0f32; 8]; 4];
        let mut mn = [[0.0f32; 8]; 4];
        let mut ds = [0.0f32; 4];
        let mut dm = [0.0f32; 4];
        for r in 0..4 {
            let hp = wp.add(r * 16);
            ds[r] = f16_bits_local(std::ptr::read_unaligned(hp as *const u16));
            dm[r] = f16_bits_local(std::ptr::read_unaligned(hp.add(2) as *const u16));
            let (s, m) = unpack_sc_min_k4(hp.add(4));
            sc[r] = s;
            mn[r] = m;
        }
        let dsum_sb = &a.dsum[sb * 8..sb * 8 + 8];
        let mut m0 = 0.0f32;
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        let mut m3 = 0.0f32;
        for j in 0..8 {
            let dsv = *dsum_sb.get_unchecked(j);
            m0 += mn[0][j] * dsv;
            m1 += mn[1][j] * dsv;
            m2 += mn[2][j] * dsv;
            m3 += mn[3][j] * dsv;
        }
        min0 += dm[0] * m0;
        min1 += dm[1] * m1;
        min2 += dm[2] * m2;
        min3 += dm[3] * m3;

        let qbase = wp.add(64);
        for sub in 0..4 {
            let bi0 = sb * 8 + 2 * sub;
            let bi1 = bi0 + 1;
            let xlo = _mm256_loadu_si256(a.qs.as_ptr().add(bi0 * 32) as *const __m256i);
            let xhi = _mm256_loadu_si256(a.qs.as_ptr().add(bi1 * 32) as *const __m256i);
            let d_lo = *a.d.get_unchecked(bi0);
            let d_hi = *a.d.get_unchecked(bi1);
            let qp = qbase.add(sub * 128);

            let raw0 = _mm256_loadu_si256(qp as *const __m256i);
            let raw1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
            let raw2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
            let raw3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);

            let p0l = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw0, mask), xlo), ones));
            let p1l = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw1, mask), xlo), ones));
            let p2l = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw2, mask), xlo), ones));
            let p3l = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw3, mask), xlo), ones));
            acc0 = _mm256_fmadd_ps(p0l, _mm256_set1_ps(ds[0] * sc[0][2 * sub] * d_lo), acc0);
            acc1 = _mm256_fmadd_ps(p1l, _mm256_set1_ps(ds[1] * sc[1][2 * sub] * d_lo), acc1);
            acc2 = _mm256_fmadd_ps(p2l, _mm256_set1_ps(ds[2] * sc[2][2 * sub] * d_lo), acc2);
            acc3 = _mm256_fmadd_ps(p3l, _mm256_set1_ps(ds[3] * sc[3][2 * sub] * d_lo), acc3);

            let p0h = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask), xhi),
                ones,
            ));
            let p1h = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw1), mask), xhi),
                ones,
            ));
            let p2h = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw2), mask), xhi),
                ones,
            ));
            let p3h = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw3), mask), xhi),
                ones,
            ));
            acc0 = _mm256_fmadd_ps(p0h, _mm256_set1_ps(ds[0] * sc[0][2 * sub + 1] * d_hi), acc0);
            acc1 = _mm256_fmadd_ps(p1h, _mm256_set1_ps(ds[1] * sc[1][2 * sub + 1] * d_hi), acc1);
            acc2 = _mm256_fmadd_ps(p2h, _mm256_set1_ps(ds[2] * sc[2][2 * sub + 1] * d_hi), acc2);
            acc3 = _mm256_fmadd_ps(p3h, _mm256_set1_ps(ds[3] * sc[3][2 * sub + 1] * d_hi), acc3);
        }
        wp = wp.add(Q4K_R4_SB_BYTES);
    }
    [
        hsum256(acc0) - min0,
        hsum256(acc1) - min1,
        hsum256(acc2) - min2,
        hsum256(acc3) - min3,
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4rows_tile8_q4_k_r4_avx2(wp0: *const u8, n_sb: usize, batch: &Q8Batch, tile: usize) -> [[f32; 8]; 4] {
    let mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    let nb = n_sb * 8;
    // Pass 1: dot products only (keeps `minacc` out of the hot loop -> zero YMM spills).
    let mut wp = wp0;
    let mut xq = batch.qs.as_ptr().add(tile * nb * 256) as *const u8;
    let mut dp = batch.d.as_ptr().add(tile * nb * 8);
    for _ in 0..n_sb {
        let mut sc = [[0.0f32; 8]; 4];
        let mut ds = [0.0f32; 4];
        for r in 0..4 {
            let hp = wp.add(r * 16);
            ds[r] = f16_bits_local(std::ptr::read_unaligned(hp as *const u16));
            let (s, _) = unpack_sc_min_k4(hp.add(4));
            sc[r] = s;
        }
        let qbase = wp.add(64);
        for sub in 0..4 {
            let qp = qbase.add(sub * 128);
            let vd_lo = _mm256_loadu_ps(dp);
            let vd_hi = _mm256_loadu_ps(dp.add(8));
            for r in 0..4 {
                let raw = _mm256_loadu_si256(qp.add(r * 32) as *const __m256i);
                let lo = _mm256_and_si256(raw, mask);
                let f_lo = _mm256_cvtepi32_ps(dot8_u8_block_local(lo, xq, ones));
                acc[r] = _mm256_fmadd_ps(f_lo, _mm256_mul_ps(_mm256_set1_ps(ds[r] * sc[r][2 * sub]), vd_lo), acc[r]);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask);
                let f_hi = _mm256_cvtepi32_ps(dot8_u8_block_local(hi, xq.add(256), ones));
                acc[r] = _mm256_fmadd_ps(f_hi, _mm256_mul_ps(_mm256_set1_ps(ds[r] * sc[r][2 * sub + 1]), vd_hi), acc[r]);
            }
            xq = xq.add(512);
            dp = dp.add(16);
        }
        wp = wp.add(Q4K_R4_SB_BYTES);
    }
    // Pass 2: L1-hot `minacc` subtraction.
    let mut wp_m = wp0;
    let mut dsp = batch.dsum.as_ptr().add(tile * nb * 8);
    let mut minacc = [_mm256_setzero_ps(); 4];
    for _ in 0..n_sb {
        for r in 0..4 {
            let hp = wp_m.add(r * 16);
            let dm = f16_bits_local(std::ptr::read_unaligned(hp.add(2) as *const u16));
            let (_, mn) = unpack_sc_min_k4(hp.add(4));
            let mut msb = _mm256_setzero_ps();
            for j in 0..8 {
                msb = _mm256_fmadd_ps(_mm256_set1_ps(mn[j]), _mm256_loadu_ps(dsp.add(j * 8)), msb);
            }
            minacc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dm), msb, minacc[r]);
        }
        dsp = dsp.add(64);
        wp_m = wp_m.add(Q4K_R4_SB_BYTES);
    }
    let mut out = [[0.0f32; 8]; 4];
    for r in 0..4 {
        _mm256_storeu_ps(out[r].as_mut_ptr(), _mm256_sub_ps(acc[r], minacc[r]));
    }
    out
}

/// Core T-MAC AVX2 `vpshufb` accumulation for one bit-plane over 8 groups (32 elements) x 32 rows.
/// Returns two `__m256i` vectors of 16 `i16` sums: `(rows 0..16, rows 16..32)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tmac_plane32_avx2(lut_blk: *const i8, plane: *const u8) -> (__m256i, __m256i) {
    let mask = _mm_set1_epi8(0x0F);
    let mut s_lo = _mm256_setzero_si256(); // 16 x i16 for rows 0..16
    let mut s_hi = _mm256_setzero_si256(); // 16 x i16 for rows 16..32
    for g in 0..8 {
        let l16 = _mm_loadu_si128(lut_blk.add(g * 16) as *const __m128i);
        let packed = _mm_loadu_si128(plane.add(g * 16) as *const __m128i);
        let idx_lo = _mm_and_si128(packed, mask);
        let idx_hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
        let v_lo = _mm_shuffle_epi8(l16, idx_lo);
        let v_hi = _mm_shuffle_epi8(l16, idx_hi);
        s_lo = _mm256_add_epi16(s_lo, _mm256_cvtepi8_epi16(v_lo));
        s_hi = _mm256_add_epi16(s_hi, _mm256_cvtepi8_epi16(v_hi));
    }
    (s_lo, s_hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tmac_tile32_q4_0_avx2(scales: &[[f32; 32]], planes: &[u8], nb: usize, lut: &TmacLut) -> [f32; 32] {
    let mut acc0 = _mm256_setzero_ps(); // rows 0..8
    let mut acc1 = _mm256_setzero_ps(); // rows 8..16
    let mut acc2 = _mm256_setzero_ps(); // rows 16..24
    let mut acc3 = _mm256_setzero_ps(); // rows 24..32
    for b in 0..nb {
        let lptr = lut.luts.as_ptr().add(b * 128);
        let pptr = planes.as_ptr().add(b * 512);
        let (p0l, p0h) = tmac_plane32_avx2(lptr, pptr);
        let (p1l, p1h) = tmac_plane32_avx2(lptr, pptr.add(128));
        let (p2l, p2h) = tmac_plane32_avx2(lptr, pptr.add(256));
        let (p3l, p3h) = tmac_plane32_avx2(lptr, pptr.add(384));
        // Combine 4 bit-planes in i16: max magnitude = 15 * 8 * 124 = 14880 < 32767 (ZERO i16 overflow!).
        let tot_l = _mm256_add_epi16(
            _mm256_add_epi16(p0l, _mm256_slli_epi16::<1>(p1l)),
            _mm256_add_epi16(_mm256_slli_epi16::<2>(p2l), _mm256_slli_epi16::<3>(p3l)),
        );
        let tot_h = _mm256_add_epi16(
            _mm256_add_epi16(p0h, _mm256_slli_epi16::<1>(p1h)),
            _mm256_add_epi16(_mm256_slli_epi16::<2>(p2h), _mm256_slli_epi16::<3>(p3h)),
        );
        let xd = _mm256_set1_ps(lut.d[b]);
        let off = _mm256_set1_ps(8.0 * lut.dsum[b]);
        let sp = scales.get_unchecked(b).as_ptr();
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_l)));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(tot_l)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_h)));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(tot_h)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(sp), _mm256_fmsub_ps(f0, xd, off), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(8)), _mm256_fmsub_ps(f1, xd, off), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(16)), _mm256_fmsub_ps(f2, xd, off), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(24)), _mm256_fmsub_ps(f3, xd, off), acc3);
    }
    let mut out = [0.0f32; 32];
    _mm256_storeu_ps(out.as_mut_ptr(), acc0);
    _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
    _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
    _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tmac_tile32_q2_0_avx2(scales: &[[u16; 32]], planes: &[u8], nb64: usize, lut: &TmacLut) -> [f32; 32] {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    for b64 in 0..nb64 {
        let sp = scales.get_unchecked(b64).as_ptr();
        let s0 = _mm256_cvtph_ps(_mm_loadu_si128(sp as *const __m128i));
        let s1 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(8) as *const __m128i));
        let s2 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(16) as *const __m128i));
        let s3 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(24) as *const __m128i));
        for half_i in 0..2 {
            let b = b64 * 2 + half_i;
            let lptr = lut.luts.as_ptr().add(b * 128);
            let pptr = planes.as_ptr().add(b * 256);
            let (p0l, p0h) = tmac_plane32_avx2(lptr, pptr);
            let (p1l, p1h) = tmac_plane32_avx2(lptr, pptr.add(128));
            let tot_l = _mm256_add_epi16(p0l, _mm256_slli_epi16::<1>(p1l));
            let tot_h = _mm256_add_epi16(p0h, _mm256_slli_epi16::<1>(p1h));
            let xd = _mm256_set1_ps(lut.d[b]);
            let off = _mm256_set1_ps(lut.dsum[b]);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_l)));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(tot_l)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_h)));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(tot_h)));
            acc0 = _mm256_fmadd_ps(s0, _mm256_fmsub_ps(f0, xd, off), acc0);
            acc1 = _mm256_fmadd_ps(s1, _mm256_fmsub_ps(f1, xd, off), acc1);
            acc2 = _mm256_fmadd_ps(s2, _mm256_fmsub_ps(f2, xd, off), acc2);
            acc3 = _mm256_fmadd_ps(s3, _mm256_fmsub_ps(f3, xd, off), acc3);
        }
    }
    let mut out = [0.0f32; 32];
    _mm256_storeu_ps(out.as_mut_ptr(), acc0);
    _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
    _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
    _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemv::{gemm, gemv};
    use ocak_gguf::GgmlType;

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    fn make_weights(ty: GgmlType, k: usize, m: usize, rng: &mut Lcg) -> Vec<u8> {
        let rb = ty.row_bytes(k).unwrap();
        let mut v = vec![0u8; rb * m];
        for b in &mut v {
            *b = rng.next_u32() as u8;
        }
        let (bs, bb) = ty.block().unwrap();
        for blk in v.chunks_exact_mut(bb) {
            match ty {
                GgmlType::Q4_0 | GgmlType::Q2_0 => {
                    blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.1).to_le_bytes());
                }
                GgmlType::Q4K => {
                    blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
                _ => unreachable!(),
            }
            let _ = bs;
        }
        v
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    }

    #[test]
    fn repacked_r4_and_tmac_match_reference() {
        let mut rng = Lcg(0x1234_5678);
        let (k, m) = (1024usize, 73usize);
        let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();

        // 1. Q4_0_R4 vs standard Q4_0 gemv & gemm
        let w40 = make_weights(GgmlType::Q4_0, k, m, &mut rng);
        let r40 = RepackedQ4_0R4::from_q4_0(&w40, k, m);
        let (mut y_ref, mut y_r4) = (vec![0.0f32; m], vec![0.0f32; m]);
        gemv(GgmlType::Q4_0, &w40, &x, &mut y_ref, k, m);
        r40.gemv(&x, &mut y_r4);
        let max_diff = y_ref.iter().zip(&y_r4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Q4_0_R4 gemv max_diff={max_diff}");
        let xs: Vec<f32> = (0..k * 8).map(|_| rng.f()).collect();
        let (mut ym_ref, mut ym_r4) = (vec![0.0f32; m * 8], vec![0.0f32; m * 8]);
        gemm(GgmlType::Q4_0, &w40, &xs, &mut ym_ref, k, m, 8);
        r40.gemm(&xs, &mut ym_r4, 8);
        let max_diff_m = ym_ref.iter().zip(&ym_r4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff_m < 1e-4, "Q4_0_R4 gemm max_diff={max_diff_m}");

        // 2. Q4_K_R4 vs standard Q4_K gemv & gemm
        let w4k = make_weights(GgmlType::Q4K, k, m, &mut rng);
        let r4k = RepackedQ4KR4::from_q4_k(&w4k, k, m);
        gemv(GgmlType::Q4K, &w4k, &x, &mut y_ref, k, m);
        r4k.gemv(&x, &mut y_r4);
        let max_diff_k = y_ref.iter().zip(&y_r4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff_k < 1e-3, "Q4_K_R4 gemv max_diff={max_diff_k}");
        gemm(GgmlType::Q4K, &w4k, &xs, &mut ym_ref, k, m, 8);
        r4k.gemm(&xs, &mut ym_r4, 8);
        let max_diff_km = ym_ref.iter().zip(&ym_r4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff_km < 1e-3, "Q4_K_R4 gemm max_diff={max_diff_km}");

        // 3. Q4_0 T-MAC LUT vs standard Q4_0
        let t40 = RepackedQ4_0Tmac::from_q4_0(&w40, k, m);
        let mut y_tm = vec![0.0f32; m];
        gemv(GgmlType::Q4_0, &w40, &x, &mut y_ref, k, m);
        t40.gemv(&x, &mut y_tm);
        let c40 = cosine(&y_ref, &y_tm);
        assert!(c40 > 0.999, "Q4_0 T-MAC cosine={c40}");

        // 4. Q2_0 T-MAC LUT vs standard Q2_0
        let w20 = make_weights(GgmlType::Q2_0, k, m, &mut rng);
        let t20 = RepackedQ2_0Tmac::from_q2_0(&w20, k, m);
        gemv(GgmlType::Q2_0, &w20, &x, &mut y_ref, k, m);
        t20.gemv(&x, &mut y_tm);
        let c20 = cosine(&y_ref, &y_tm);
        assert!(c20 > 0.999, "Q2_0 T-MAC cosine={c20}");
    }

    #[test]
    #[ignore = "benchmark"]
    fn tmac_and_repack_bench() {
        let mut rng = Lcg(0xCAFE_BABE);
        for &(k, m) in &[(2048usize, 6144usize), (2560, 9728)] {
            let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
            let xs: Vec<f32> = (0..k * 64).map(|_| rng.f()).collect();
            let mut y = vec![0.0f32; m];
            let mut ym = vec![0.0f32; m * 64];

            let w40 = make_weights(GgmlType::Q4_0, k, m, &mut rng);
            let r40 = RepackedQ4_0R4::from_q4_0(&w40, k, m);
            let t40 = RepackedQ4_0Tmac::from_q4_0(&w40, k, m);

            let w4k = make_weights(GgmlType::Q4K, k, m, &mut rng);
            let r4k = RepackedQ4KR4::from_q4_k(&w4k, k, m);

            let w20 = make_weights(GgmlType::Q2_0, k, m, &mut rng);
            let t20 = RepackedQ2_0Tmac::from_q2_0(&w20, k, m);

            fn run_bench(name: &str, m: usize, k: usize, iters: usize, ops: f64, mut f: impl FnMut()) {
                for _ in 0..3 {
                    f();
                }
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    f();
                }
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                println!("  {name:24} ({m}x{k}): {:6.3} ms ({:6.1} GOPS/s)", dt * 1e3, ops / dt / 1e9);
            }

            println!("=== Shape m={m}, k={k} ===");
            let ops1 = 2.0 * k as f64 * m as f64;
            let ops64 = ops1 * 64.0;
            run_bench("Q4_0  gemv (stock)", m, k, 40, ops1, || {
                gemv(GgmlType::Q4_0, &w40, &x, &mut y, k, m);
                std::hint::black_box(&y);
            });
            run_bench("Q4_0  gemv (_R4)  ", m, k, 40, ops1, || {
                r40.gemv(&x, &mut y);
                std::hint::black_box(&y);
            });
            run_bench("Q4_0  gemv (TMAC) ", m, k, 40, ops1, || {
                t40.gemv(&x, &mut y);
                std::hint::black_box(&y);
            });
            run_bench("Q2_0  gemv (stock)", m, k, 40, ops1, || {
                gemv(GgmlType::Q2_0, &w20, &x, &mut y, k, m);
                std::hint::black_box(&y);
            });
            run_bench("Q2_0  gemv (TMAC) ", m, k, 40, ops1, || {
                t20.gemv(&x, &mut y);
                std::hint::black_box(&y);
            });
            run_bench("Q4_K  gemv (stock)", m, k, 40, ops1, || {
                gemv(GgmlType::Q4K, &w4k, &x, &mut y, k, m);
                std::hint::black_box(&y);
            });
            run_bench("Q4_K  gemv (_R4)  ", m, k, 40, ops1, || {
                r4k.gemv(&x, &mut y);
                std::hint::black_box(&y);
            });
            run_bench("Q4_0  gemm64(stock)", m, k, 10, ops64, || {
                gemm(GgmlType::Q4_0, &w40, &xs, &mut ym, k, m, 64);
                std::hint::black_box(&ym);
            });
            run_bench("Q4_0  gemm64(_R4)  ", m, k, 10, ops64, || {
                r40.gemm(&xs, &mut ym, 64);
                std::hint::black_box(&ym);
            });
            run_bench("Q4_K  gemm64(stock)", m, k, 10, ops64, || {
                gemm(GgmlType::Q4K, &w4k, &xs, &mut ym, k, m, 64);
                std::hint::black_box(&ym);
            });
            run_bench("Q4_K  gemm64(_R4)  ", m, k, 10, ops64, || {
                r4k.gemm(&xs, &mut ym, 64);
                std::hint::black_box(&ym);
            });
            run_bench("Q2_0  gemm64(stock)", m, k, 10, ops64, || {
                gemm(GgmlType::Q2_0, &w20, &xs, &mut ym, k, m, 64);
                std::hint::black_box(&ym);
            });
            run_bench("Q2_0  gemm64(TMAC) ", m, k, 10, ops64, || {
                t20.gemm(&xs, &mut ym, 64);
                std::hint::black_box(&ym);
            });
        }
    }
}
