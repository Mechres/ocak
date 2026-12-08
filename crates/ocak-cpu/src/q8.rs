//! Integer-dot kernels: the activation vector is quantised once to Q8 (blocks of 32) and the quantised
//! weights are multiplied with `maddubs`/`madd` instead of being converted to f32 element by element.
//! Same idea as llama.cpp's `vec_dot` with Q8_0/Q8_K activations. AVX2 only; other CPUs use the f32 path.
use half::f16;
use ocak_gguf::quant::get_scale_min_k4;
use ocak_gguf::GgmlType;
use std::cell::RefCell;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Activation quantised in blocks of 32: `d[b] * qs[32b..32b+32]`, plus `sum[b] = sum(qs)` of the block.
#[derive(Default)]
pub struct Q8Act {
    pub qs: Vec<i8>,
    pub d: Vec<f32>,
    pub sum: Vec<i32>,
}

impl Q8Act {
    pub fn quantize(&mut self, x: &[f32]) {
        let nb = x.len() / 32;
        self.qs.resize(nb * 32, 0);
        self.d.resize(nb, 0.0);
        self.sum.resize(nb, 0);
        for b in 0..nb {
            let xb = &x[b * 32..b * 32 + 32];
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut s = 0i32;
            for (q, v) in self.qs[b * 32..b * 32 + 32].iter_mut().zip(xb) {
                let r = (v * id).round() as i32;
                *q = r as i8;
                s += r;
            }
            self.d[b] = d;
            self.sum[b] = s;
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Q8Act> = RefCell::new(Q8Act::default());
}

/// Runs `f` with `x` quantised (scratch buffer reused across calls on this thread).
pub fn with_quantized<R>(x: &[f32], f: impl FnOnce(&Q8Act) -> R) -> R {
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.quantize(x);
        f(&s)
    })
}

/// Types with an integer kernel (row length must be a multiple of 32; K-quants already need 256).
pub fn supported(ty: GgmlType) -> bool {
    cfg!(target_arch = "x86_64")
        && matches!(
            ty,
            GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Q2K
                | GgmlType::Q3K
        )
}

#[inline]
pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("OCAK_CPU_Q8").map(|v| v != "0").unwrap_or(true)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    })
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    #[inline(always)]
    fn h(b: &[u8], o: usize) -> f32 {
        f16::from_le_bytes([b[o], b[o + 1]]).to_f32()
    }

    /// u8 x i8 -> 8 x i32 partial sums.
    #[inline(always)]
    unsafe fn dot_u8_i8(u: __m256i, s: __m256i) -> __m256i {
        _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1))
    }

    /// i8 x i8 -> 8 x i32 (sign trick: |w| is the unsigned operand, x takes w's sign).
    #[inline(always)]
    unsafe fn dot_i8_i8(w: __m256i, x: __m256i) -> __m256i {
        dot_u8_i8(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w))
    }

    #[inline(always)]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    }

    #[inline(always)]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01001110>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10110001>(s));
        _mm_cvtsi128_si32(s)
    }

    #[inline(always)]
    unsafe fn ld(p: *const u8) -> __m256i {
        _mm256_loadu_si256(p as *const __m256i)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0(w: &[u8], a: &Q8Act) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(34).enumerate() {
            let dw = h(blk, 0);
            let wv = _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i);
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * a.d[b]), acc);
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_0(w: &[u8], a: &Q8Act) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let dw = h(blk, 0);
            let q = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let wv = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * a.d[b]), acc);
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k(w: &[u8], a: &Q8Act) -> f32 {
        let mask = _mm256_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut minacc = 0f32;
        for (sb, blk) in w.chunks_exact(144).enumerate() {
            let (d, dmin) = (h(blk, 0), h(blk, 2));
            let scales = &blk[4..16];
            for g in 0..4 {
                let q = ld(blk.as_ptr().add(16 + g * 32));
                let lo = _mm256_and_si256(q, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask);
                let b0 = sb * 8 + 2 * g;
                let (sc1, m1) = get_scale_min_k4(2 * g, scales);
                let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
                let p0 = _mm256_cvtepi32_ps(dot_u8_i8(lo, ld(a.qs.as_ptr().add(b0 * 32) as *const u8)));
                let p1 = _mm256_cvtepi32_ps(dot_u8_i8(hi, ld(a.qs.as_ptr().add((b0 + 1) * 32) as *const u8)));
                acc = _mm256_fmadd_ps(p0, _mm256_set1_ps(d * sc1 as f32 * a.d[b0]), acc);
                acc = _mm256_fmadd_ps(p1, _mm256_set1_ps(d * sc2 as f32 * a.d[b0 + 1]), acc);
                minacc += dmin * (m1 as f32 * a.d[b0] * a.sum[b0] as f32 + m2 as f32 * a.d[b0 + 1] * a.sum[b0 + 1] as f32);
            }
        }
        hsum_ps(acc) - minacc
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5_0(w: &[u8], a: &Q8Act) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let sixteen = _mm256_set1_epi8(16);
        let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let sel = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(22).enumerate() {
            let dw = h(blk, 0);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            let q = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let nib = _mm256_set_m128i(hi, lo);
            let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), sel);
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bits), bits);
            let wv = _mm256_sub_epi8(_mm256_or_si256(nib, _mm256_and_si256(set, sixteen)), sixteen);
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * a.d[b]), acc);
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5k(w: &[u8], a: &Q8Act) -> f32 {
        let mask = _mm256_set1_epi8(0x0F);
        let sixteen = _mm256_set1_epi8(16);
        let mut acc = _mm256_setzero_ps();
        let mut minacc = 0f32;
        for (sb, blk) in w.chunks_exact(176).enumerate() {
            let (d, dmin) = (h(blk, 0), h(blk, 2));
            let scales = &blk[4..16];
            let qh = ld(blk.as_ptr().add(16));
            for g in 0..4 {
                let q = ld(blk.as_ptr().add(48 + g * 32));
                let m1b = _mm256_set1_epi8((1u8 << (2 * g)) as i8);
                let m2b = _mm256_set1_epi8((2u8 << (2 * g)) as i8);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m1b), m1b), sixteen);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m2b), m2b), sixteen);
                let lo = _mm256_or_si256(_mm256_and_si256(q, mask), h1);
                let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(q), mask), h2);
                let b0 = sb * 8 + 2 * g;
                let (sc1, m1) = get_scale_min_k4(2 * g, scales);
                let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
                let p0 = _mm256_cvtepi32_ps(dot_u8_i8(lo, ld(a.qs.as_ptr().add(b0 * 32) as *const u8)));
                let p1 = _mm256_cvtepi32_ps(dot_u8_i8(hi, ld(a.qs.as_ptr().add((b0 + 1) * 32) as *const u8)));
                acc = _mm256_fmadd_ps(p0, _mm256_set1_ps(d * sc1 as f32 * a.d[b0]), acc);
                acc = _mm256_fmadd_ps(p1, _mm256_set1_ps(d * sc2 as f32 * a.d[b0 + 1]), acc);
                minacc += dmin * (m1 as f32 * a.d[b0] * a.sum[b0] as f32 + m2 as f32 * a.d[b0 + 1] * a.sum[b0 + 1] as f32);
            }
        }
        hsum_ps(acc) - minacc
    }

    /// Per-16 scale vector: first 8 i16 lanes (elements 0..16) get `lo`, the other 8 (16..32) get `hi`.
    #[inline(always)]
    unsafe fn scale_pair(lo: i16, hi: i16) -> __m256i {
        _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(lo))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q2k(w: &[u8], a: &Q8Act) -> f32 {
        let m3 = _mm256_set1_epi8(3);
        let ones = _mm256_set1_epi8(1);
        let mut acc = _mm256_setzero_ps();
        let mut macc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(84).enumerate() {
            let scales = &blk[0..16];
            let (d, dmin) = (h(blk, 80), h(blk, 82));
            for half in 0..2 {
                let q = ld(blk.as_ptr().add(16 + half * 32));
                for j in 0..4 {
                    let it = half * 4 + j;
                    let qv = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let bi = sb * 8 + it;
                    let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                    let (s0, s1) = (scales[2 * it], scales[2 * it + 1]);
                    let dsc = scale_pair((s0 & 0xF) as i16, (s1 & 0xF) as i16);
                    let msc = scale_pair((s0 >> 4) as i16, (s1 >> 4) as i16);
                    let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(qv, xv), dsc);
                    let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, xv), msc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d * a.d[bi]), acc);
                    macc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sx), _mm256_set1_ps(dmin * a.d[bi]), macc);
                }
            }
        }
        hsum_ps(acc) - hsum_ps(macc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q3k(w: &[u8], a: &Q8Act) -> f32 {
        const KM1: u32 = 0x03030303;
        const KM2: u32 = 0x0f0f0f0f;
        let m3 = _mm256_set1_epi8(3);
        let four = _mm256_set1_epi8(4);
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(110).enumerate() {
            let hm = ld(blk.as_ptr());
            let mut aux = [
                u32::from_le_bytes(blk[96..100].try_into().unwrap()),
                u32::from_le_bytes(blk[100..104].try_into().unwrap()),
                u32::from_le_bytes(blk[104..108].try_into().unwrap()),
                0u32,
            ];
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & KM2) | (((tmp >> 4) & KM1) << 4);
            aux[3] = ((aux[1] >> 4) & KM2) | (((tmp >> 6) & KM1) << 4);
            aux[0] = (aux[0] & KM2) | ((tmp & KM1) << 4);
            aux[1] = (aux[1] & KM2) | (((tmp >> 2) & KM1) << 4);
            let mut scales = [0i16; 16];
            for k in 0..4 {
                let bytes = aux[k].to_le_bytes();
                for j in 0..4 {
                    scales[k * 4 + j] = bytes[j] as i8 as i16 - 32;
                }
            }
            let d = h(blk, 108);
            for half in 0..2 {
                let q = ld(blk.as_ptr().add(32 + half * 32));
                for j in 0..4 {
                    let it = half * 4 + j;
                    let bit = _mm256_set1_epi8((1u8 << it) as i8);
                    let hset = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), bit);
                    let q2 = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let wv = _mm256_sub_epi8(q2, _mm256_andnot_si256(hset, four));
                    let bi = sb * 8 + it;
                    let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
                    let sv = scale_pair(scales[2 * it], scales[2 * it + 1]);
                    let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, sv));
                    acc = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a.d[bi]), acc);
                }
            }
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6k(w: &[u8], a: &Q8Act) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let m3 = _mm256_set1_epi8(0x03);
        let off = _mm256_set1_epi8(32);
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(210).enumerate() {
            let d = h(blk, 208);
            let sc = &blk[192..208];
            for n in 0..2 {
                let ql0 = ld(blk.as_ptr().add(64 * n));
                let ql1 = ld(blk.as_ptr().add(64 * n + 32));
                let qh = ld(blk.as_ptr().add(128 + 32 * n));
                let q = [
                    _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16::<4>(_mm256_and_si256(qh, m3))),
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh), m3)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh), m3)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh), m3)),
                    ),
                ];
                for (j, qj) in q.iter().enumerate() {
                    let wv = _mm256_sub_epi8(*qj, off);
                    let bi = sb * 8 + n * 4 + j;
                    let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
                    let s0 = sc[8 * n + 2 * j] as i8 as i16;
                    let s1 = sc[8 * n + 2 * j + 1] as i8 as i16;
                    let sv = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
                    let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, sv));
                    acc = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a.d[bi]), acc);
                }
            }
        }
        hsum_ps(acc)
    }

    #[allow(dead_code)]
    pub unsafe fn _unused(v: __m256i) -> i32 {
        hsum_epi32(v)
    }
}

/// Dot of one quantised row with the quantised activation. Caller checks `supported` and `enabled`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn row_dot_q8(ty: GgmlType, w: &[u8], a: &Q8Act) -> f32 {
    unsafe {
        match ty {
            GgmlType::Q8_0 => avx2::dot_q8_0(w, a),
            GgmlType::Q4_0 => avx2::dot_q4_0(w, a),
            GgmlType::Q5_0 => avx2::dot_q5_0(w, a),
            GgmlType::Q4K => avx2::dot_q4k(w, a),
            GgmlType::Q5K => avx2::dot_q5k(w, a),
            GgmlType::Q6K => avx2::dot_q6k(w, a),
            GgmlType::Q2K => avx2::dot_q2k(w, a),
            GgmlType::Q3K => avx2::dot_q3k(w, a),
            _ => unreachable!(),
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn row_dot_q8(_ty: GgmlType, _w: &[u8], _a: &Q8Act) -> f32 {
    unreachable!()
}
