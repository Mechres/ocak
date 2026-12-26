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
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            unsafe {
                avx2::quantize_avx2(x, &mut self.qs, &mut self.d, &mut self.sum);
            }
            return;
        }
        self.quantize_scalar(x);
    }

    fn quantize_scalar(&mut self, x: &[f32]) {
        let nb = x.len() / 32;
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

/// Activations quantized to int8 with one scale per 256 values (llama.cpp's Q8_K layout without block sums), for IQ
/// grid formats whose 256-weight superblocks can then accumulate in integers.
#[derive(Default)]
pub struct Q8KAct {
    pub qs: Vec<i8>,
    pub d: Vec<f32>,
}

impl Q8KAct {
    pub fn quantize(&mut self, x: &[f32]) {
        let nb = x.len() / 256;
        self.qs.resize(nb * 256, 0);
        self.d.resize(nb, 0.0);
        for b in 0..nb {
            let xs = &x[b * 256..(b + 1) * 256];
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            self.d[b] = d;
            for (q, &v) in self.qs[b * 256..(b + 1) * 256].iter_mut().zip(xs) {
                *q = (v * id).round() as i8;
            }
        }
    }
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
                | GgmlType::IQ4NL
                | GgmlType::IQ4XS
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ3XXS
                | GgmlType::IQ3S
                | GgmlType::Q4_1
                | GgmlType::Q5_1
                | GgmlType::MXFP4
                | GgmlType::NVFP4
                | GgmlType::PTQ1_0
                | GgmlType::Q2_0
                | GgmlType::IQ1S
                | GgmlType::IQ1M
        )
}

#[cfg(target_arch = "x86_64")]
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

/// The int8 kernels need AVX2.
#[cfg(not(target_arch = "x86_64"))]
pub fn enabled() -> bool {
    false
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_avx2(x: &[f32], qs: &mut [i8], d_out: &mut [f32], sum_out: &mut [i32]) {
        let nb = x.len() / 32;
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let xp = x.as_ptr();
        let qp = qs.as_mut_ptr();
        for b in 0..nb {
            let base = xp.add(b * 32);
            let v0 = _mm256_loadu_ps(base);
            let v1 = _mm256_loadu_ps(base.add(8));
            let v2 = _mm256_loadu_ps(base.add(16));
            let v3 = _mm256_loadu_ps(base.add(24));

            let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
            let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
            let m = _mm256_max_ps(m01, m23);
            let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let amax = _mm_cvtss_f32(_mm_max_ss(m128, _mm_shuffle_ps::<1>(m128, m128)));

            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let vid = _mm256_set1_ps(id);

            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

            let s01 = _mm256_add_epi32(i0, i1);
            let s23 = _mm256_add_epi32(i2, i3);
            let s = hsum_epi32(_mm256_add_epi32(s01, s23));

            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
            _mm256_storeu_si256(qp.add(b * 32) as *mut __m256i, packed);

            *d_out.get_unchecked_mut(b) = d;
            *sum_out.get_unchecked_mut(b) = s;
        }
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

    /// 32 sign bits (bit e = element e) -> 32 bytes of +1 / -1.
    #[inline(always)]
    unsafe fn signs_pm1(bits: u32) -> __m256i {
        let bitmask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let sel = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), sel);
        let neg = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bitmask), bitmask);
        _mm256_or_si256(neg, _mm256_set1_epi8(1))
    }

    /// One 32-element sub-block of a grid type: unsigned grid bytes `g`, sign bits, integer scales for the two 16-element
    /// halves, quantised activation block `bi`. Returns 8 f32 partial sums already multiplied by `k * a.d[bi]`.
    #[inline(always)]
    unsafe fn grid_block(g: __m256i, sign_bits: u32, sc: __m256i, k: f32, a: &Q8Act, bi: usize) -> __m256 {
        let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
        let xs = _mm256_sign_epi8(xv, signs_pm1(sign_bits));
        let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(g, xs), sc));
        _mm256_mul_ps(p, _mm256_set1_ps(k * a.d[bi]))
    }

    /// Builds the vector in registers: storing the looked-up words to a stack array and reloading them as one
    /// 256-bit load stalls on store-to-load forwarding (~2x slower IQ2/IQ3 dot products).
    #[inline(always)]
    unsafe fn ld_u64x4(v: &[u64; 4]) -> __m256i {
        _mm256_set_epi64x(v[3] as i64, v[2] as i64, v[1] as i64, v[0] as i64)
    }

    #[inline(always)]
    unsafe fn ld_u32x8(v: &[u32; 8]) -> __m256i {
        _mm256_set_epi32(
            v[7] as i32,
            v[6] as i32,
            v[5] as i32,
            v[4] as i32,
            v[3] as i32,
            v[2] as i32,
            v[1] as i32,
            v[0] as i32,
        )
    }

    #[inline(always)]
    fn sign_u32(t: &[u8; 128], i: [u32; 4]) -> u32 {
        t[i[0] as usize] as u32 | (t[i[1] as usize] as u32) << 8 | (t[i[2] as usize] as u32) << 16 | (t[i[3] as usize] as u32) << 24
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq2xxs(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::{IQ2XXS_GRID, KSIGNS_IQ2XS};
        let grid: &[u64; 256] = &IQ2XXS_GRID;
        let ks: &[u8; 128] = &KSIGNS_IQ2XS;
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(66).enumerate() {
            let d = h(blk, 0);
            for ib in 0..8 {
                let a0 = u32::from_le_bytes(blk[2 + ib * 8..6 + ib * 8].try_into().unwrap());
                let a1 = u32::from_le_bytes(blk[6 + ib * 8..10 + ib * 8].try_into().unwrap());
                let g = [
                    grid[(a0 & 0xFF) as usize],
                    grid[((a0 >> 8) & 0xFF) as usize],
                    grid[((a0 >> 16) & 0xFF) as usize],
                    grid[(a0 >> 24) as usize],
                ];
                let sg = sign_u32(ks, [a1 & 127, (a1 >> 7) & 127, (a1 >> 14) & 127, (a1 >> 21) & 127]);
                let s = (1 + 2 * (a1 >> 28)) as i16;
                acc = _mm256_add_ps(acc, grid_block(ld_u64x4(&g), sg, scale_pair(s, s), d * 0.125, a, sb * 8 + ib));
            }
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq2xs(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::{IQ2XS_GRID, KSIGNS_IQ2XS};
        let grid: &[u64; 512] = &IQ2XS_GRID;
        let ks: &[u8; 128] = &KSIGNS_IQ2XS;
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(74).enumerate() {
            let d = h(blk, 0);
            let scales = &blk[66..74];
            for ib in 0..8 {
                let q = |l: usize| u16::from_le_bytes([blk[2 + 2 * (4 * ib + l)], blk[3 + 2 * (4 * ib + l)]]) as u32;
                let g = [
                    grid[(q(0) & 511) as usize],
                    grid[(q(1) & 511) as usize],
                    grid[(q(2) & 511) as usize],
                    grid[(q(3) & 511) as usize],
                ];
                let sg = sign_u32(ks, [q(0) >> 9, q(1) >> 9, q(2) >> 9, q(3) >> 9]);
                let sc = scale_pair((1 + 2 * (scales[ib] & 0xF)) as i16, (1 + 2 * (scales[ib] >> 4)) as i16);
                acc = _mm256_add_ps(acc, grid_block(ld_u64x4(&g), sg, sc, d * 0.125, a, sb * 8 + ib));
            }
        }
        hsum_ps(acc)
    }

    /// IQ2_XS row . activations quantized with one scale per 256 (`Q8KAct`): integer accumulation over the whole
    /// superblock (one float conversion per 256 weights). Four 32-weight groups per step: the 7 sign bits of each
    /// 8-weight lane plus their parity bit are expanded to +-1 bytes in registers (byte shuffles instead of 16 table
    /// loads), and each 32-weight group's four grid entries come from one `vpgatherdq` (Zen 3: 255 -> 235 us per
    /// 4096x768 expert matrix; gathering the sign table instead was much slower, and IQ3_S's 8-entry u32 gather lost).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq2xs_q8k(w: &[u8], a: &Q8KAct) -> f32 {
        use ocak_gguf::iq_tables::IQ2XS_GRID;
        let grid: &[u64; 512] = &IQ2XS_GRID;
        let mone = _mm256_set1_epi8(1);
        let m511 = _mm256_set1_epi16(511);
        // 0x80 where the 4-bit index has odd parity: the 8th sign bit that makes the lane's sign count even
        let bit_helper = _mm256_setr_epi8(
            0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0, 0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128,
            0, -128, -128, 0,
        );
        let bsel = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let shuf1 = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6,
        );
        let shuf2 = _mm256_setr_epi8(
            8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14,
        );
        let m4 = _mm_set1_epi8(0x0F);
        let m1 = _mm_set1_epi8(1);
        let mut idx = [0u16; 16];
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(74).enumerate() {
            let d = h(blk, 0) * a.d[sb] * 0.125;
            let qp = blk.as_ptr().add(2);
            let xq = a.qs.as_ptr().add(sb * 256) as *const u8;
            // 16 sub-scales (2 * s + 1) in weight order
            let st = _mm_set1_epi64x(std::ptr::read_unaligned(blk.as_ptr().add(66) as *const i64));
            let st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16::<4>(st), m4));
            let scales = _mm_add_epi8(_mm_slli_epi16::<1>(st), m1);
            let mut sumi = _mm256_setzero_si256();
            for half in 0..2 {
                let q2 = _mm256_loadu_si256(qp.add(half * 32) as *const __m256i);
                _mm256_storeu_si256(idx.as_mut_ptr() as *mut __m256i, _mm256_and_si256(q2, m511));
                let ps = _mm256_srli_epi16::<9>(q2);
                let odd = _mm256_shuffle_epi8(bit_helper, _mm256_xor_si256(ps, _mm256_srli_epi16::<13>(q2)));
                let fs = _mm256_or_si256(ps, odd);
                let fs_lo = _mm256_permute2x128_si256::<0x00>(fs, fs);
                let fs_hi = _mm256_permute2x128_si256::<0x11>(fs, fs);
                for j in 0..4 {
                    let gi = _mm_cvtepu16_epi32(_mm_loadl_epi64(idx.as_ptr().add(4 * j) as *const __m128i));
                    let g = _mm256_i32gather_epi64::<8>(grid.as_ptr() as *const i64, gi);
                    let sbits = _mm256_shuffle_epi8(if j < 2 { fs_lo } else { fs_hi }, if j % 2 == 0 { shuf1 } else { shuf2 });
                    let sg = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bsel), bsel), mone);
                    let ib = half * 4 + j;
                    let xs = _mm256_sign_epi8(ld(xq.add(ib * 32)), sg);
                    let sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                        scales,
                        _mm_set_epi64x(
                            (0x0101010101010101u64 * (2 * ib as u64 + 1)) as i64,
                            (0x0101010101010101u64 * (2 * ib as u64)) as i64,
                        ),
                    ));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(g, xs), sc));
                }
            }
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d), acc);
        }
        hsum_ps(acc)
    }

    /// Multi-row IQ2_XS . Q8KAct: hoists all SIMD constants and scale-shuffle masks outside the row
    /// loop and keeps grid indices in registers (no stack store-to-load forwarding stall). Bit-identical
    /// to calling `dot_iq2xs_q8k` per row.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq2xs_q8k_rows(w: &[u8], rb: usize, a: &Q8KAct, out: &mut [f32]) {
        use ocak_gguf::iq_tables::IQ2XS_GRID;
        let grid_ptr = IQ2XS_GRID.as_ptr() as *const i64;
        let mone = _mm256_set1_epi8(1);
        let m511 = _mm256_set1_epi16(511);
        let bit_helper = _mm256_setr_epi8(
            0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0, 0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128,
            0, -128, -128, 0,
        );
        let bsel = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let shuf1 = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6,
        );
        let shuf2 = _mm256_setr_epi8(
            8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14,
        );
        let m4 = _mm_set1_epi8(0x0F);
        let m1 = _mm_set1_epi8(1);
        let sc_shuf: [__m128i; 8] = std::array::from_fn(|ib| {
            _mm_set_epi64x(
                (0x0101010101010101u64 * (2 * ib as u64 + 1)) as i64,
                (0x0101010101010101u64 * (2 * ib as u64)) as i64,
            )
        });
        let n_sb = rb / 74;
        for (r, dst) in out.iter_mut().enumerate() {
            let wr = w.as_ptr().add(r * rb);
            let mut acc = _mm256_setzero_ps();
            for sb in 0..n_sb {
                let blk = wr.add(sb * 74);
                let d = h(std::slice::from_raw_parts(blk, 2), 0) * a.d[sb] * 0.125;
                let qp = blk.add(2);
                let xq = a.qs.as_ptr().add(sb * 256) as *const u8;
                let st = _mm_set1_epi64x(std::ptr::read_unaligned(blk.add(66) as *const i64));
                let st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16::<4>(st), m4));
                let scales = _mm_add_epi8(_mm_slli_epi16::<1>(st), m1);
                let mut sumi = _mm256_setzero_si256();
                for half in 0..2 {
                    let q2 = _mm256_loadu_si256(qp.add(half * 32) as *const __m256i);
                    let qidx = _mm256_and_si256(q2, m511);
                    let qi_lo = _mm256_castsi256_si128(qidx);
                    let qi_hi = _mm256_extracti128_si256::<1>(qidx);
                    let ps = _mm256_srli_epi16::<9>(q2);
                    let odd = _mm256_shuffle_epi8(bit_helper, _mm256_xor_si256(ps, _mm256_srli_epi16::<13>(q2)));
                    let fs = _mm256_or_si256(ps, odd);
                    let fs_lo = _mm256_permute2x128_si256::<0x00>(fs, fs);
                    let fs_hi = _mm256_permute2x128_si256::<0x11>(fs, fs);
                    for j in 0..4 {
                        let q128 = match j {
                            0 => qi_lo,
                            1 => _mm_srli_si128::<8>(qi_lo),
                            2 => qi_hi,
                            _ => _mm_srli_si128::<8>(qi_hi),
                        };
                        let g = _mm256_i32gather_epi64::<8>(grid_ptr, _mm_cvtepu16_epi32(q128));
                        let sbits = _mm256_shuffle_epi8(if j < 2 { fs_lo } else { fs_hi }, if j % 2 == 0 { shuf1 } else { shuf2 });
                        let sg = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bsel), bsel), mone);
                        let ib = half * 4 + j;
                        let xs = _mm256_sign_epi8(ld(xq.add(ib * 32)), sg);
                        let sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sc_shuf[ib]));
                        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(g, xs), sc));
                    }
                }
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d), acc);
            }
            *dst = hsum_ps(acc);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq2s(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::IQ2S_GRID;
        let grid: &[u64; 1024] = &IQ2S_GRID;
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(82).enumerate() {
            let d = h(blk, 0);
            let (qs, signs, qh, scales) = (&blk[2..34], &blk[34..66], &blk[66..74], &blk[74..82]);
            for ib in 0..8 {
                let gi = |l: usize| (qs[ib * 4 + l] as usize) | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                let g = [grid[gi(0)], grid[gi(1)], grid[gi(2)], grid[gi(3)]];
                let sg = u32::from_le_bytes(signs[ib * 4..ib * 4 + 4].try_into().unwrap());
                let sc = scale_pair((1 + 2 * (scales[ib] & 0xF)) as i16, (1 + 2 * (scales[ib] >> 4)) as i16);
                acc = _mm256_add_ps(acc, grid_block(ld_u64x4(&g), sg, sc, d * 0.125, a, sb * 8 + ib));
            }
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq3xxs(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
        let grid: &[u32; 256] = &IQ3XXS_GRID;
        let ks: &[u8; 128] = &KSIGNS_IQ2XS;
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(98).enumerate() {
            let d = h(blk, 0);
            for ib in 0..8 {
                let aux = u32::from_le_bytes(blk[66 + ib * 4..70 + ib * 4].try_into().unwrap());
                let qs = &blk[2 + ib * 8..10 + ib * 8];
                let mut g = [0u32; 8];
                for i in 0..8 {
                    g[i] = grid[qs[i] as usize];
                }
                let sg = sign_u32(ks, [aux & 127, (aux >> 7) & 127, (aux >> 14) & 127, (aux >> 21) & 127]);
                let s = (1 + 2 * (aux >> 28)) as i16;
                acc = _mm256_add_ps(acc, grid_block(ld_u32x8(&g), sg, scale_pair(s, s), d * 0.25, a, sb * 8 + ib));
            }
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq3s(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::IQ3S_GRID;
        let grid: &[u32; 512] = &IQ3S_GRID;
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(110).enumerate() {
            let d = h(blk, 0);
            for ib in 0..8 {
                let qs = &blk[2 + ib * 8..10 + ib * 8];
                let qh = blk[66 + ib] as usize;
                let mut g = [0u32; 8];
                for l in 0..4 {
                    g[2 * l] = grid[(qs[2 * l] as usize) | ((qh << (8 - 2 * l)) & 256)];
                    g[2 * l + 1] = grid[(qs[2 * l + 1] as usize) | ((qh << (7 - 2 * l)) & 256)];
                }
                let sg = u32::from_le_bytes(blk[74 + ib * 4..78 + ib * 4].try_into().unwrap());
                let nib = if ib % 2 == 0 {
                    blk[106 + ib / 2] & 0xF
                } else {
                    blk[106 + ib / 2] >> 4
                };
                let s = (1 + 2 * nib) as i16;
                acc = _mm256_add_ps(acc, grid_block(ld_u32x8(&g), sg, scale_pair(s, s), d, a, sb * 8 + ib));
            }
        }
        hsum_ps(acc)
    }

    /// IQ3_S row . activations quantized with one scale per 256 (`Q8KAct`): integer accumulation over the whole
    /// superblock (one float conversion per 256 weights instead of 8).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq3s_q8k(w: &[u8], a: &Q8KAct) -> f32 {
        use ocak_gguf::iq_tables::IQ3S_GRID;
        let grid: &[u32; 512] = &IQ3S_GRID;
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(110).enumerate() {
            let d = h(blk, 0) * a.d[sb];
            let xq = a.qs.as_ptr().add(sb * 256) as *const u8;
            let mut sumi = _mm256_setzero_si256();
            for ib in 0..8 {
                let qs = &blk[2 + ib * 8..10 + ib * 8];
                let qh = blk[66 + ib] as usize;
                let g = _mm256_set_epi32(
                    grid[(qs[7] as usize) | ((qh << 1) & 256)] as i32,
                    grid[(qs[6] as usize) | ((qh << 2) & 256)] as i32,
                    grid[(qs[5] as usize) | ((qh << 3) & 256)] as i32,
                    grid[(qs[4] as usize) | ((qh << 4) & 256)] as i32,
                    grid[(qs[3] as usize) | ((qh << 5) & 256)] as i32,
                    grid[(qs[2] as usize) | ((qh << 6) & 256)] as i32,
                    grid[(qs[1] as usize) | ((qh << 7) & 256)] as i32,
                    grid[(qs[0] as usize) | ((qh << 8) & 256)] as i32,
                );
                let sg = std::ptr::read_unaligned(blk.as_ptr().add(74 + ib * 4) as *const u32);
                let xs = _mm256_sign_epi8(ld(xq.add(ib * 32)), signs_pm1(sg));
                let nib = if ib % 2 == 0 {
                    blk[106 + ib / 2] & 0xF
                } else {
                    blk[106 + ib / 2] >> 4
                };
                let s = (1 + 2 * nib) as i16;
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, xs), _mm256_set1_epi16(s));
                sumi = _mm256_add_epi32(sumi, p);
            }
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d), acc);
        }
        hsum_ps(acc)
    }

    #[inline(always)]
    unsafe fn iq4_values(q: __m128i) -> __m256i {
        let lut = _mm_loadu_si128(ocak_gguf::iq_tables::KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mask = _mm_set1_epi8(0x0F);
        let lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, mask));
        let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(q), mask));
        _mm256_set_m128i(hi, lo)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4nl(w: &[u8], a: &Q8Act) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let wv = iq4_values(_mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i));
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(h(blk, 0) * a.d[b]), acc);
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4xs(w: &[u8], a: &Q8Act) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(136).enumerate() {
            let d = h(blk, 0);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            for ib in 0..8 {
                let ls = (((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let wv = iq4_values(_mm_loadu_si128(blk.as_ptr().add(8 + ib * 16) as *const __m128i));
                let bi = sb * 8 + ib;
                let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
                acc = _mm256_fmadd_ps(p, _mm256_set1_ps(d * (ls - 32) as f32 * a.d[bi]), acc);
            }
        }
        hsum_ps(acc)
    }

    /// 32 bits (bit e = element e) -> 32 bytes of 0xFF (bit set) / 0x00.
    #[inline(always)]
    unsafe fn bits_to_mask(bits: u32) -> __m256i {
        let bitmask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let sel = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), sel);
        _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bitmask), bitmask)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_1(w: &[u8], a: &Q8Act) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut minacc = 0f32;
        for (b, blk) in w.chunks_exact(20).enumerate() {
            let (d, m) = (h(blk, 0), h(blk, 2));
            let q = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_u8_i8(_mm256_set_m128i(hi, lo), xv));
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a.d[b]), acc);
            minacc += m * a.d[b] * a.sum[b] as f32;
        }
        hsum_ps(acc) + minacc
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5_1(w: &[u8], a: &Q8Act) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let sixteen = _mm256_set1_epi8(16);
        let mut acc = _mm256_setzero_ps();
        let mut minacc = 0f32;
        for (b, blk) in w.chunks_exact(24).enumerate() {
            let (d, m) = (h(blk, 0), h(blk, 2));
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let q = _mm_loadu_si128(blk.as_ptr().add(8) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let wv = _mm256_or_si256(_mm256_set_m128i(hi, lo), _mm256_and_si256(bits_to_mask(qh), sixteen));
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_u8_i8(wv, xv));
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a.d[b]), acc);
            minacc += m * a.d[b] * a.sum[b] as f32;
        }
        hsum_ps(acc) + minacc
    }

    fn ue4m3_table() -> &'static [f32; 256] {
        use std::sync::OnceLock;
        static T: OnceLock<[f32; 256]> = OnceLock::new();
        T.get_or_init(|| {
            let mut t = [0f32; 256];
            for (i, v) in t.iter_mut().enumerate() {
                *v = ocak_gguf::quant::ue4m3_to_fp32(i as u8);
            }
            t
        })
    }

    fn e8m0_half_table() -> &'static [f32; 256] {
        static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
        T.get_or_init(|| {
            let mut t = [0f32; 256];
            for (i, v) in t.iter_mut().enumerate() {
                *v = ocak_gguf::quant::e8m0_to_fp32_half(i as u8);
            }
            t
        })
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4(w: &[u8], a: &Q8Act) -> f32 {
        let kv = ocak_gguf::iq_tables::KVALUES_FP4;
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
        let mask = _mm_set1_epi8(0x0F);
        let tbl = e8m0_half_table();
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(17).enumerate() {
            let q = _mm_loadu_si128(blk.as_ptr().add(1) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let idx = _mm256_set_m128i(hi, lo);
            let wv = _mm256_shuffle_epi8(lut, idx);
            let xv = ld(a.qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
            let d = tbl[blk[0] as usize] * a.d[b];
            acc = _mm256_fmadd_ps(p, _mm256_set1_ps(d), acc);
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_nvfp4(w: &[u8], a: &Q8Act) -> f32 {
        let kv = ocak_gguf::iq_tables::KVALUES_FP4;
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
        let mask = _mm_set1_epi8(0x0F);
        let tbl = ue4m3_table();
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(36).enumerate() {
            for pair in 0..2 {
                let s0 = pair * 2;
                let unpack = |s: usize| {
                    let q = _mm_loadl_epi64(blk.as_ptr().add(4 + s * 8) as *const __m128i);
                    let lo = _mm_and_si128(q, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
                    _mm_unpacklo_epi64(lo, hi)
                };
                let idx = _mm256_set_m128i(unpack(s0 + 1), unpack(s0));
                let wv = _mm256_shuffle_epi8(lut, idx);
                let bi = b * 2 + pair;
                let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
                let (d0, d1) = (tbl[blk[s0] as usize] * a.d[bi], tbl[blk[s0 + 1] as usize] * a.d[bi]);
                let sc = _mm256_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1);
                acc = _mm256_fmadd_ps(p, sc, acc);
            }
        }
        hsum_ps(acc)
    }

    // ---- four-token kernels: each weight block is decoded once and dotted with four activations ----

    /// `acc[t] += cvt(dot(w, x_t)) * scale_t` for one 32-weight block (`wv` signed weights, `wa = |wv|`).
    #[inline(always)]
    unsafe fn acc4_i8(acc: &mut [__m256; 4], wv: __m256i, wa: __m256i, a: &[&Q8Act; 4], b: usize, dw: f32) {
        for t in 0..4 {
            let xv = ld(a[t].qs.as_ptr().add(b * 32) as *const u8);
            let p = _mm256_cvtepi32_ps(dot_u8_i8(wa, _mm256_sign_epi8(xv, wv)));
            acc[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * a[t].d[b]), acc[t]);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q8_0(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (b, blk) in w.chunks_exact(34).enumerate() {
            let wv = _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i);
            acc4_i8(&mut acc, wv, _mm256_sign_epi8(wv, wv), &a, b, h(blk, 0));
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q4_0(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let mut acc = [_mm256_setzero_ps(); 4];
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let q = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let wv = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
            acc4_i8(&mut acc, wv, _mm256_sign_epi8(wv, wv), &a, b, h(blk, 0));
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q4k(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mask = _mm256_set1_epi8(0x0F);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut minacc = [0f32; 4];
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
                let (s1, s2) = (d * sc1 as f32, d * sc2 as f32);
                for t in 0..4 {
                    let at = a[t];
                    let p0 = _mm256_cvtepi32_ps(dot_u8_i8(lo, ld(at.qs.as_ptr().add(b0 * 32) as *const u8)));
                    let p1 = _mm256_cvtepi32_ps(dot_u8_i8(hi, ld(at.qs.as_ptr().add((b0 + 1) * 32) as *const u8)));
                    acc[t] = _mm256_fmadd_ps(p0, _mm256_set1_ps(s1 * at.d[b0]), acc[t]);
                    acc[t] = _mm256_fmadd_ps(p1, _mm256_set1_ps(s2 * at.d[b0 + 1]), acc[t]);
                    minacc[t] += dmin * (m1 as f32 * at.d[b0] * at.sum[b0] as f32 + m2 as f32 * at.d[b0 + 1] * at.sum[b0 + 1] as f32);
                }
            }
        }
        [
            hsum_ps(acc[0]) - minacc[0],
            hsum_ps(acc[1]) - minacc[1],
            hsum_ps(acc[2]) - minacc[2],
            hsum_ps(acc[3]) - minacc[3],
        ]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q6k(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let m4 = _mm256_set1_epi8(0x0F);
        let m3 = _mm256_set1_epi8(0x03);
        let off = _mm256_set1_epi8(32);
        let mut acc = [_mm256_setzero_ps(); 4];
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
                    let wa = _mm256_sign_epi8(wv, wv);
                    let bi = sb * 8 + n * 4 + j;
                    let s0 = sc[8 * n + 2 * j] as i8 as i16;
                    let s1 = sc[8 * n + 2 * j + 1] as i8 as i16;
                    let sv = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
                    for t in 0..4 {
                        let xv = ld(a[t].qs.as_ptr().add(bi * 32) as *const u8);
                        let p16 = _mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv));
                        let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, sv));
                        acc[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a[t].d[bi]), acc[t]);
                    }
                }
            }
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q5_0(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mask = _mm_set1_epi8(0x0F);
        let sixteen = _mm256_set1_epi8(16);
        let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let sel = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let mut acc = [_mm256_setzero_ps(); 4];
        for (b, blk) in w.chunks_exact(22).enumerate() {
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            let q = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
            let nib = _mm256_set_m128i(hi, lo);
            let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), sel);
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bits), bits);
            let wv = _mm256_sub_epi8(_mm256_or_si256(nib, _mm256_and_si256(set, sixteen)), sixteen);
            acc4_i8(&mut acc, wv, _mm256_sign_epi8(wv, wv), &a, b, h(blk, 0));
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_iq4nl(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let wv = iq4_values(_mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i));
            acc4_i8(&mut acc, wv, _mm256_sign_epi8(wv, wv), &a, b, h(blk, 0));
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_iq4xs(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (sb, blk) in w.chunks_exact(136).enumerate() {
            let d = h(blk, 0);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            for ib in 0..8 {
                let ls = (((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let wv = iq4_values(_mm_loadu_si128(blk.as_ptr().add(8 + ib * 16) as *const __m128i));
                acc4_i8(&mut acc, wv, _mm256_sign_epi8(wv, wv), &a, sb * 8 + ib, d * (ls - 32) as f32);
            }
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q5k(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mask = _mm256_set1_epi8(0x0F);
        let sixteen = _mm256_set1_epi8(16);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut minacc = [0f32; 4];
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
                for t in 0..4 {
                    let at = a[t];
                    let p0 = _mm256_cvtepi32_ps(dot_u8_i8(lo, ld(at.qs.as_ptr().add(b0 * 32) as *const u8)));
                    let p1 = _mm256_cvtepi32_ps(dot_u8_i8(hi, ld(at.qs.as_ptr().add((b0 + 1) * 32) as *const u8)));
                    acc[t] = _mm256_fmadd_ps(p0, _mm256_set1_ps(d * sc1 as f32 * at.d[b0]), acc[t]);
                    acc[t] = _mm256_fmadd_ps(p1, _mm256_set1_ps(d * sc2 as f32 * at.d[b0 + 1]), acc[t]);
                    minacc[t] += dmin * (m1 as f32 * at.d[b0] * at.sum[b0] as f32 + m2 as f32 * at.d[b0 + 1] * at.sum[b0 + 1] as f32);
                }
            }
        }
        [
            hsum_ps(acc[0]) - minacc[0],
            hsum_ps(acc[1]) - minacc[1],
            hsum_ps(acc[2]) - minacc[2],
            hsum_ps(acc[3]) - minacc[3],
        ]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q2k(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let m3 = _mm256_set1_epi8(3);
        let ones = _mm256_set1_epi8(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut macc = [_mm256_setzero_ps(); 4];
        for (sb, blk) in w.chunks_exact(84).enumerate() {
            let scales = &blk[0..16];
            let (d, dmin) = (h(blk, 80), h(blk, 82));
            for half in 0..2 {
                let q = ld(blk.as_ptr().add(16 + half * 32));
                for j in 0..4 {
                    let it = half * 4 + j;
                    let qv = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let bi = sb * 8 + it;
                    let (s0, s1) = (scales[2 * it], scales[2 * it + 1]);
                    let dsc = scale_pair((s0 & 0xF) as i16, (s1 & 0xF) as i16);
                    let msc = scale_pair((s0 >> 4) as i16, (s1 >> 4) as i16);
                    for t in 0..4 {
                        let xv = ld(a[t].qs.as_ptr().add(bi * 32) as *const u8);
                        let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(qv, xv), dsc);
                        let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, xv), msc);
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d * a[t].d[bi]), acc[t]);
                        macc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sx), _mm256_set1_ps(dmin * a[t].d[bi]), macc[t]);
                    }
                }
            }
        }
        [
            hsum_ps(acc[0]) - hsum_ps(macc[0]),
            hsum_ps(acc[1]) - hsum_ps(macc[1]),
            hsum_ps(acc[2]) - hsum_ps(macc[2]),
            hsum_ps(acc[3]) - hsum_ps(macc[3]),
        ]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q3k(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        const KM1: u32 = 0x03030303;
        const KM2: u32 = 0x0f0f0f0f;
        let m3 = _mm256_set1_epi8(3);
        let four = _mm256_set1_epi8(4);
        let mut acc = [_mm256_setzero_ps(); 4];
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
                    let wa = _mm256_sign_epi8(wv, wv);
                    let bi = sb * 8 + it;
                    let sv = scale_pair(scales[2 * it], scales[2 * it + 1]);
                    for t in 0..4 {
                        let xv = ld(a[t].qs.as_ptr().add(bi * 32) as *const u8);
                        let p16 = _mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv));
                        let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, sv));
                        acc[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a[t].d[bi]), acc[t]);
                    }
                }
            }
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_ptq1_0(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mut acc0 = [_mm256_setzero_ps(); 4];
        let mut acc1 = [_mm256_setzero_ps(); 4];
        for (sb, blk) in w.chunks_exact(28).enumerate() {
            let d = h(blk, 26);
            let q16 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
            let q8 = _mm_loadl_epi64(blk.as_ptr().add(16) as *const __m128i);
            let (h0, h1) = (blk[24] as i16, blk[25] as i16);
            let qrep = _mm_setr_epi16(h0, h1, h0, h1, h0, h1, h0, h1);
            let qm = _mm_mullo_epi16(qrep, _mm_setr_epi16(1, 1, 3, 3, 9, 9, 27, 27));
            let qh = _mm_packus_epi16(_mm_and_si128(qm, _mm_set1_epi16(0xFF)), _mm_setzero_si128());
            let g0 = _mm256_set_m128i(mul3_128(q16), q16);
            let g1 = mul3_256(mul3_256(g0));
            let q16_81 = mul3_128(mul3_128(_mm256_castsi256_si128(g1)));
            let q8_3 = mul3_128(q8);
            let q8_9 = mul3_128(q8_3);
            let q8_27 = mul3_128(q8_9);
            let q8_81 = mul3_128(q8_27);
            let g2 = _mm256_set_m128i(_mm_unpacklo_epi64(q8, q8_3), q16_81);
            let g3 = _mm256_set_m128i(_mm_unpacklo_epi64(q8_81, qh), _mm_unpacklo_epi64(q8_9, q8_27));
            let ws = [trit_vals(g0), trit_vals(g1), trit_vals(g2), trit_vals(g3)];
            for t in 0..4 {
                let xq = a[t].qs.as_ptr().add(sb * 128) as *const u8;
                let dot = |g: usize| {
                    let s = _mm256_sign_epi8(ld(xq.add(32 * g)), ws[g]);
                    let t16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), s);
                    _mm256_cvtepi32_ps(_mm256_madd_epi16(t16, _mm256_set1_epi16(1)))
                };
                let sc = |g: usize| _mm256_set1_ps(d * a[t].d[sb * 4 + g]);
                acc0[t] = _mm256_fmadd_ps(dot(0), sc(0), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(dot(1), sc(1), acc1[t]);
                acc0[t] = _mm256_fmadd_ps(dot(2), sc(2), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(dot(3), sc(3), acc1[t]);
            }
        }
        [
            hsum_ps(_mm256_add_ps(acc0[0], acc1[0])),
            hsum_ps(_mm256_add_ps(acc0[1], acc1[1])),
            hsum_ps(_mm256_add_ps(acc0[2], acc1[2])),
            hsum_ps(_mm256_add_ps(acc0[3], acc1[3])),
        ]
    }

    /// 32 weights (-1, 0, 1, 2) from 8 bytes of 2-bit codes.
    #[inline(always)]
    unsafe fn q2_vals(p: *const u8) -> __m256i {
        let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
        let t = _mm256_and_si256(_mm256_or_si256(b, _mm256_slli_epi32::<12>(b)), _mm256_set1_epi32(0x000F_000F));
        let t = _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32::<6>(t)), _mm256_set1_epi8(3));
        _mm256_sub_epi8(t, _mm256_set1_epi8(1))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q2_0(w: &[u8], a: &Q8Act) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let dw = h(blk, 0);
            for half in 0..2 {
                let bi = 2 * b + half;
                let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                let p = _mm256_cvtepi32_ps(dot_i8_i8(q2_vals(blk.as_ptr().add(2 + 8 * half)), xv));
                acc = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * a.d[bi]), acc);
            }
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q2_0(w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let dw = h(blk, 0);
            for half in 0..2 {
                let bi = 2 * b + half;
                let wv = q2_vals(blk.as_ptr().add(2 + 8 * half));
                for t in 0..4 {
                    let xv = ld(a[t].qs.as_ptr().add(bi * 32) as *const u8);
                    let p = _mm256_cvtepi32_ps(dot_i8_i8(wv, xv));
                    acc[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * a[t].d[bi]), acc[t]);
                }
            }
        }
        [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
    }

    #[inline(always)]
    unsafe fn mul3_128(q: __m128i) -> __m128i {
        _mm_add_epi8(q, _mm_add_epi8(q, q))
    }

    #[inline(always)]
    unsafe fn mul3_256(q: __m256i) -> __m256i {
        _mm256_add_epi8(q, _mm256_add_epi8(q, q))
    }

    /// 32 ternary weights as i8 (-1/0/1) from bytes `q = code * 3^p (mod 256)`: digit = floor(3q / 256), i.e.
    /// 0 for q <= 85, 2 for q >= 171, else 1; the weight is digit - 1.
    #[inline(always)]
    unsafe fn trit_vals(q: __m256i) -> __m256i {
        let qs = _mm256_xor_si256(q, _mm256_set1_epi8(-128));
        let lo = _mm256_cmpgt_epi8(_mm256_set1_epi8(-42), qs); // q < 86 -> -1
        let hi = _mm256_cmpgt_epi8(qs, _mm256_set1_epi8(42)); // q >= 171 -> -1, subtracted -> +1
        _mm256_sub_epi8(lo, hi)
    }

    /// `sum(trit * x)` of 32 elements, as 8 i32 lanes in f32.
    #[inline(always)]
    unsafe fn trit_dot32(q: __m256i, xv: __m256i) -> __m256 {
        let s = _mm256_sign_epi8(xv, trit_vals(q)); // x * sign(w), 0 where w = 0
        let t = _mm256_maddubs_epi16(_mm256_set1_epi8(1), s);
        _mm256_cvtepi32_ps(_mm256_madd_epi16(t, _mm256_set1_epi16(1)))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_ptq1_0(w: &[u8], a: &Q8Act) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(28).enumerate() {
            let d = h(blk, 26);
            let xq = a.qs.as_ptr().add(sb * 128) as *const u8;
            let q16 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
            let q8 = _mm_loadl_epi64(blk.as_ptr().add(16) as *const __m128i);
            let (h0, h1) = (blk[24] as i16, blk[25] as i16);
            let qrep = _mm_setr_epi16(h0, h1, h0, h1, h0, h1, h0, h1);
            let qm = _mm_mullo_epi16(qrep, _mm_setr_epi16(1, 1, 3, 3, 9, 9, 27, 27));
            let qh = _mm_packus_epi16(_mm_and_si128(qm, _mm_set1_epi16(0xFF)), _mm_setzero_si128());
            // group 0: digits 0 (low lane) and 1 (high lane) of the 16 bytes
            let g0 = _mm256_set_m128i(mul3_128(q16), q16);
            let g1 = mul3_256(mul3_256(g0));
            let q16_81 = mul3_128(mul3_128(_mm256_castsi256_si128(g1)));
            let q8_3 = mul3_128(q8);
            let q8_9 = mul3_128(q8_3);
            let q8_27 = mul3_128(q8_9);
            let q8_81 = mul3_128(q8_27);
            let g2 = _mm256_set_m128i(_mm_unpacklo_epi64(q8, q8_3), q16_81);
            let g3 = _mm256_set_m128i(_mm_unpacklo_epi64(q8_81, qh), _mm_unpacklo_epi64(q8_9, q8_27));
            let sc = |g: usize| _mm256_set1_ps(d * a.d[sb * 4 + g]);
            acc0 = _mm256_fmadd_ps(trit_dot32(g0, ld(xq)), sc(0), acc0);
            acc1 = _mm256_fmadd_ps(trit_dot32(g1, ld(xq.add(32))), sc(1), acc1);
            acc0 = _mm256_fmadd_ps(trit_dot32(g2, ld(xq.add(64))), sc(2), acc0);
            acc1 = _mm256_fmadd_ps(trit_dot32(g3, ld(xq.add(96))), sc(3), acc1);
        }
        hsum_ps(_mm256_add_ps(acc0, acc1))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq1s(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::IQ1S_GRID;
        let grid: &[u64; 2048] = &IQ1S_GRID;
        let mut acc = _mm256_setzero_ps();
        let mut minacc = 0f32;
        for (sb, blk) in w.chunks_exact(50).enumerate() {
            let d = h(blk, 0);
            for ib in 0..8 {
                let qhb = u16::from_le_bytes([blk[34 + 2 * ib], blk[35 + 2 * ib]]);
                let sc = (2 * ((qhb >> 12) & 7) + 1) as f32;
                let delta = if qhb & 0x8000 != 0 { -0.125f32 } else { 0.125 };
                let gi = |l: usize| (blk[2 + ib * 4 + l] as usize) | ((((qhb >> (3 * l)) & 7) as usize) << 8);
                let g = [grid[gi(0)], grid[gi(1)], grid[gi(2)], grid[gi(3)]];
                let bi = sb * 8 + ib;
                let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                let p = _mm256_cvtepi32_ps(dot_i8_i8(ld_u64x4(&g), xv));
                let scl = d * sc * a.d[bi];
                acc = _mm256_fmadd_ps(p, _mm256_set1_ps(scl), acc);
                minacc += scl * delta * a.sum[bi] as f32;
            }
        }
        hsum_ps(acc) + minacc
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq1m(w: &[u8], a: &Q8Act) -> f32 {
        use ocak_gguf::iq_tables::IQ1S_GRID;
        let grid: &[u64; 2048] = &IQ1S_GRID;
        let ones = _mm256_set1_epi8(1);
        let mut acc = _mm256_setzero_ps();
        for (sb, blk) in w.chunks_exact(56).enumerate() {
            let (qs, qh) = (&blk[0..32], &blk[32..48]);
            let sc = [
                u16::from_le_bytes([blk[48], blk[49]]),
                u16::from_le_bytes([blk[50], blk[51]]),
                u16::from_le_bytes([blk[52], blk[53]]),
                u16::from_le_bytes([blk[54], blk[55]]),
            ];
            let d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            let d = f16::from_bits(d_bits).to_f32();
            for ib in 0..8 {
                let s16 = sc[ib / 2];
                let sh = 6 * (ib % 2);
                let a1 = (2 * ((s16 >> sh) & 7) + 1) as i16;
                let a2 = (2 * ((s16 >> (sh + 3)) & 7) + 1) as i16;
                let (q0, q1) = (qh[ib * 2] as usize, qh[ib * 2 + 1] as usize);
                let idx = [
                    (qs[ib * 4] as usize) | ((q0 << 8) & 0x700),
                    (qs[ib * 4 + 1] as usize) | ((q0 << 4) & 0x700),
                    (qs[ib * 4 + 2] as usize) | ((q1 << 8) & 0x700),
                    (qs[ib * 4 + 3] as usize) | ((q1 << 4) & 0x700),
                ];
                let sg = |bit: bool| if bit { -1i16 } else { 1 };
                let (s0, s1, s2, s3) = (sg(q0 & 0x08 != 0), sg(q0 & 0x80 != 0), sg(q1 & 0x08 != 0), sg(q1 & 0x80 != 0));
                let g = [grid[idx[0]], grid[idx[1]], grid[idx[2]], grid[idx[3]]];
                let gv = ld_u64x4(&g);
                let bi = sb * 8 + ib;
                let xv = ld(a.qs.as_ptr().add(bi * 32) as *const u8);
                let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(gv, gv), _mm256_sign_epi8(xv, gv));
                let main = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, scale_pair(a1, a2)));
                let sx = _mm256_maddubs_epi16(ones, xv);
                let wv = _mm256_setr_epi16(
                    a1 * s0,
                    a1 * s0,
                    a1 * s0,
                    a1 * s0,
                    a1 * s1,
                    a1 * s1,
                    a1 * s1,
                    a1 * s1,
                    a2 * s2,
                    a2 * s2,
                    a2 * s2,
                    a2 * s2,
                    a2 * s3,
                    a2 * s3,
                    a2 * s3,
                    a2 * s3,
                );
                let mn = _mm256_cvtepi32_ps(_mm256_madd_epi16(sx, wv));
                acc = _mm256_fmadd_ps(main, _mm256_set1_ps(d * a.d[bi]), acc);
                acc = _mm256_fmadd_ps(mn, _mm256_set1_ps(d * 0.125 * a.d[bi]), acc);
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

/// True when `row_dot4_q8` has a four-token kernel for `ty`.
pub fn has_dot4(ty: GgmlType) -> bool {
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
                | GgmlType::IQ4NL
                | GgmlType::IQ4XS
                | GgmlType::PTQ1_0
                | GgmlType::Q2_0
        )
}

/// Dot products of one weight row with four quantised activations (only for types where `has_dot4`).
#[cfg(target_arch = "x86_64")]
pub fn row_dot4_q8(ty: GgmlType, w: &[u8], a: [&Q8Act; 4]) -> [f32; 4] {
    unsafe {
        match ty {
            GgmlType::Q8_0 => avx2::dot4_q8_0(w, a),
            GgmlType::Q4_0 => avx2::dot4_q4_0(w, a),
            GgmlType::Q4K => avx2::dot4_q4k(w, a),
            GgmlType::Q6K => avx2::dot4_q6k(w, a),
            GgmlType::Q5_0 => avx2::dot4_q5_0(w, a),
            GgmlType::Q5K => avx2::dot4_q5k(w, a),
            GgmlType::Q2K => avx2::dot4_q2k(w, a),
            GgmlType::Q3K => avx2::dot4_q3k(w, a),
            GgmlType::IQ4NL => avx2::dot4_iq4nl(w, a),
            GgmlType::IQ4XS => avx2::dot4_iq4xs(w, a),
            GgmlType::PTQ1_0 => avx2::dot4_ptq1_0(w, a),
            GgmlType::Q2_0 => avx2::dot4_q2_0(w, a),
            _ => unreachable!(),
        }
    }
}
#[cfg(not(target_arch = "x86_64"))]
pub fn row_dot4_q8(_ty: GgmlType, _w: &[u8], _a: [&Q8Act; 4]) -> [f32; 4] {
    unreachable!()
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
            GgmlType::IQ4NL => avx2::dot_iq4nl(w, a),
            GgmlType::IQ4XS => avx2::dot_iq4xs(w, a),
            GgmlType::IQ2XXS => avx2::dot_iq2xxs(w, a),
            GgmlType::IQ2XS => avx2::dot_iq2xs(w, a),
            GgmlType::IQ2S => avx2::dot_iq2s(w, a),
            GgmlType::IQ3XXS => avx2::dot_iq3xxs(w, a),
            GgmlType::IQ3S => avx2::dot_iq3s(w, a),
            GgmlType::Q4_1 => avx2::dot_q4_1(w, a),
            GgmlType::Q5_1 => avx2::dot_q5_1(w, a),
            GgmlType::MXFP4 => avx2::dot_mxfp4(w, a),
            GgmlType::NVFP4 => avx2::dot_nvfp4(w, a),
            GgmlType::PTQ1_0 => avx2::dot_ptq1_0(w, a),
            GgmlType::Q2_0 => avx2::dot_q2_0(w, a),
            GgmlType::IQ1S => avx2::dot_iq1s(w, a),
            GgmlType::IQ1M => avx2::dot_iq1m(w, a),
            _ => unreachable!(),
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn row_dot_q8(_ty: GgmlType, _w: &[u8], _a: &Q8Act) -> f32 {
    unreachable!()
}

/// Formats with a `Q8KAct` (one activation scale per 256) kernel.
pub fn q8k_supported(ty: GgmlType) -> bool {
    cfg!(target_arch = "x86_64") && matches!(ty, GgmlType::IQ2XS | GgmlType::IQ3S)
}

/// Dot of one quantised row with `Q8KAct` activations. Caller checks `q8k_supported` and `enabled`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn row_dot_q8k(ty: GgmlType, w: &[u8], a: &Q8KAct) -> f32 {
    unsafe {
        match ty {
            GgmlType::IQ2XS => avx2::dot_iq2xs_q8k(w, a),
            GgmlType::IQ3S => avx2::dot_iq3s_q8k(w, a),
            _ => unreachable!(),
        }
    }
}
#[cfg(not(target_arch = "x86_64"))]
pub fn row_dot_q8k(_ty: GgmlType, _w: &[u8], _a: &Q8KAct) -> f32 {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
pub fn rows_dot_q8k(ty: GgmlType, w: &[u8], rb: usize, a: &Q8KAct, out: &mut [f32]) {
    unsafe {
        match ty {
            GgmlType::IQ2XS => avx2::dot_iq2xs_q8k_rows(w, rb, a, out),
            GgmlType::IQ3S => {
                for (r, y) in out.iter_mut().enumerate() {
                    *y = avx2::dot_iq3s_q8k(&w[r * rb..(r + 1) * rb], a);
                }
            }
            _ => unreachable!(),
        }
    }
}
#[cfg(not(target_arch = "x86_64"))]
pub fn rows_dot_q8k(_ty: GgmlType, _w: &[u8], _rb: usize, _a: &Q8KAct, _out: &mut [f32]) {
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_quantize_avx2_matches_scalar() {
        let mut x = vec![0.0f32; 4096];
        // Include zeros, positive, negative, tiny, and large values across 128 blocks.
        for (i, v) in x.iter_mut().enumerate() {
            let block = i / 32;
            if block == 3 {
                *v = 0.0;
            } else {
                let s = ((i.wrapping_mul(2654435761) >> 16) as i32 - 32768) as f32 / 32768.0;
                *v = s * (1.0 + (block % 7) as f32 * 0.37);
            }
        }
        let mut fast = Q8Act::default();
        fast.quantize(&x);
        let mut ref_act = Q8Act::default();
        ref_act.qs.resize(x.len(), 0);
        ref_act.d.resize(x.len() / 32, 0.0);
        ref_act.sum.resize(x.len() / 32, 0);
        ref_act.quantize_scalar(&x);

        assert_eq!(fast.d, ref_act.d);
        for (i, (&a, &b)) in fast.qs.iter().zip(&ref_act.qs).enumerate() {
            assert!((a as i32 - b as i32).abs() <= 1, "qs mismatch at {i}: fast={a} ref={b}");
        }
        for (b, &s) in fast.sum.iter().enumerate() {
            let exact: i32 = fast.qs[b * 32..b * 32 + 32].iter().map(|&q| q as i32).sum();
            assert_eq!(s, exact, "sum mismatch at block {b}");
        }
    }

    #[test]
    fn rows_dot_q8k_matches_row_dot_q8k_bitwise() {
        if !enabled() {
            return;
        }
        let k = 768usize;
        let rows = 16usize;
        let rb = GgmlType::IQ2XS.row_bytes(k).unwrap();
        let raw: Vec<u8> = (0..rb * rows).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
        let x: Vec<f32> = (0..k).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut a = Q8KAct::default();
        a.quantize(&x);
        let mut batch = vec![0.0f32; rows];
        rows_dot_q8k(GgmlType::IQ2XS, &raw, rb, &a, &mut batch);
        for r in 0..rows {
            let single = row_dot_q8k(GgmlType::IQ2XS, &raw[r * rb..(r + 1) * rb], &a);
            assert_eq!(batch[r].to_bits(), single.to_bits(), "row {r}: {} vs {}", batch[r], single);
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn q8_quantize_bench() {
        let x: Vec<f32> = (0usize..5120)
            .map(|i| (((i.wrapping_mul(2654435761) >> 16) as i32 - 32768) as f32) / 16384.0)
            .collect();
        let mut a = Q8Act::default();
        let iters = 50_000;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            a.quantize(&x);
            std::hint::black_box(&a.qs);
        }
        let dt_fast = t0.elapsed();

        let mut b = Q8Act::default();
        b.qs.resize(x.len(), 0);
        b.d.resize(x.len() / 32, 0.0);
        b.sum.resize(x.len() / 32, 0);
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            b.quantize_scalar(&x);
            std::hint::black_box(&b.qs);
        }
        let dt_scalar = t1.elapsed();
        println!(
            "Q8Act::quantize (5120 f32, {iters} iters): scalar={:.3} us/call, avx2={:.3} us/call ({:.2}x)",
            dt_scalar.as_secs_f64() * 1e6 / iters as f64,
            dt_fast.as_secs_f64() * 1e6 / iters as f64,
            dt_scalar.as_secs_f64() / dt_fast.as_secs_f64()
        );
    }

    #[test]
    fn iq2xs_q8k_matches_f32_reference() {
        if !enabled() {
            return;
        }
        let (k, m) = (768usize, 64usize);
        let rb = GgmlType::IQ2XS.row_bytes(k).unwrap();
        let mut w: Vec<u8> = (0..rb * m).map(|i| (i.wrapping_mul(2654435761) >> 9) as u8).collect();
        for sb in 0..w.len() / 74 {
            // d = 0.01 (f16) per superblock
            let d = half::f16::from_f32(0.01).to_le_bytes();
            w[sb * 74] = d[0];
            w[sb * 74 + 1] = d[1];
        }
        let x: Vec<f32> = (0..k).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02).collect();
        let mut a = Q8KAct::default();
        a.quantize(&x);
        let mut a32 = Q8Act::default();
        a32.quantize(&x);
        // Error relative to the row's |w| . |x| (the scale int8 rounding errors grow with), against the per-32 kernel's.
        let (mut err_k, mut err_32) = (0f32, 0f32);
        let mut wf = vec![0f32; k];
        for r in 0..m {
            let row = &w[r * rb..(r + 1) * rb];
            ocak_gguf::quant::dequantize_row(GgmlType::IQ2XS, row, &mut wf, k);
            let mag: f32 = wf.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f32>().max(1e-6);
            let want = crate::gemv::row_dot(GgmlType::IQ2XS, row, &x);
            err_k = err_k.max((row_dot_q8k(GgmlType::IQ2XS, row, &a) - want).abs() / mag);
            err_32 = err_32.max((row_dot_q8(GgmlType::IQ2XS, row, &a32) - want).abs() / mag);
        }
        assert!(err_k < 1e-2, "q8k err {err_k} (per-32 kernel {err_32})");
    }

    #[test]
    fn iq3s_q8k_matches_f32_reference() {
        if !enabled() {
            return;
        }
        let (k, m) = (768usize, 64usize);
        let rb = GgmlType::IQ3S.row_bytes(k).unwrap();
        let mut w: Vec<u8> = (0..rb * m).map(|i| (i.wrapping_mul(2654435761) >> 9) as u8).collect();
        for sb in 0..w.len() / 110 {
            let d = half::f16::from_f32(0.01).to_le_bytes();
            w[sb * 110] = d[0];
            w[sb * 110 + 1] = d[1];
        }
        let x: Vec<f32> = (0..k).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02).collect();
        let mut a = Q8KAct::default();
        a.quantize(&x);
        let mut a32 = Q8Act::default();
        a32.quantize(&x);
        let (mut err_k, mut err_32) = (0f32, 0f32);
        let mut wf = vec![0f32; k];
        for r in 0..m {
            let row = &w[r * rb..(r + 1) * rb];
            ocak_gguf::quant::dequantize_row(GgmlType::IQ3S, row, &mut wf, k);
            let mag: f32 = wf.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f32>().max(1e-6);
            let want = crate::gemv::row_dot(GgmlType::IQ3S, row, &x);
            err_k = err_k.max((row_dot_q8k(GgmlType::IQ3S, row, &a) - want).abs() / mag);
            err_32 = err_32.max((row_dot_q8(GgmlType::IQ3S, row, &a32) - want).abs() / mag);
        }
        assert!(err_k < 1e-2, "q8k iq3s err {err_k} (per-32 kernel {err_32})");
    }

    #[test]
    #[ignore = "benchmark"]
    fn iq_expert_par_bench() {
        // 10 IQ2_XS experts (768 -> 4096) over all threads in 512-row tasks, weights spread over 400 MB.
        use rayon::prelude::*;
        let (k, m, ne) = (768usize, 4096usize, 512usize);
        let rb = GgmlType::IQ2XS.row_bytes(k).unwrap();
        let raw: Vec<u8> = (0..rb * m * ne).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
        let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let mut a = Q8KAct::default();
        a.quantize(&x);
        for chunk in [128usize, 256, 512, 1024, 4096] {
            let mut best = f64::MAX;
            for it in 0..30 {
                let experts: Vec<usize> = (0..10).map(|j| (it * 131 + j * 47) % ne).collect();
                let tasks: Vec<(usize, usize)> = experts.iter().flat_map(|&e| (0..m).step_by(chunk).map(move |r| (e, r))).collect();
                let t = std::time::Instant::now();
                let s: f32 = tasks
                    .par_iter()
                    .map(|&(e, r0)| {
                        let mut tmp = vec![0.0f32; chunk];
                        let off = (e * m + r0) * rb;
                        rows_dot_q8k(GgmlType::IQ2XS, &raw[off..off + chunk * rb], rb, &a, &mut tmp);
                        tmp.iter().sum::<f32>()
                    })
                    .sum();
                std::hint::black_box(s);
                if it > 2 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            println!(
                "par chunk {chunk}: {:.0} us for 10 experts ({:.1} GB/s)",
                best * 1e6,
                (10 * m * rb) as f64 / best / 1e9
            );
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn iq_expert_gemv_bench() {
        // NemoChonk latent expert shapes (up 768 -> 4096, down 4096 -> 768): single-thread rows/s on cache-resident
        // weights (pure compute) and on 64 MB of weights (memory included).
        use crate::gemv::gemm_serial;
        for (ty, k, m) in [
            (GgmlType::IQ2XS, 768usize, 4096usize),
            (GgmlType::IQ2XS, 4096, 768),
            (GgmlType::IQ3S, 4096, 768),
        ] {
            let rb = ty.row_bytes(k).unwrap();
            let copies = (64usize << 20) / (rb * m) + 1;
            let raw: Vec<u8> = (0..rb * m * copies).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
            // valid f16 scales: zero the d field of every superblock (keeps timing representative)
            let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
            let mut y = vec![0f32; m];
            for (label, n_copies) in [("hot", 1usize), ("cold", copies)] {
                let iters = 40;
                let t = std::time::Instant::now();
                for it in 0..iters {
                    let c = it % n_copies;
                    gemm_serial(ty, &raw[c * rb * m..(c + 1) * rb * m], &x, &mut y, k, m, 1);
                    std::hint::black_box(&y);
                }
                let dt = t.elapsed().as_secs_f64() / iters as f64;
                if q8k_supported(ty) {
                    let mut a = Q8KAct::default();
                    let t2 = std::time::Instant::now();
                    for it in 0..iters {
                        let c = it % n_copies;
                        a.quantize(&x);
                        let w = &raw[c * rb * m..(c + 1) * rb * m];
                        for r in 0..m {
                            y[r] = row_dot_q8k(ty, &w[r * rb..(r + 1) * rb], &a);
                        }
                        std::hint::black_box(&y);
                    }
                    let dt2 = t2.elapsed().as_secs_f64() / iters as f64;
                    println!("   q8k variant: {:.1} us ({:.2}x)", dt2 * 1e6, dt / dt2);
                }
                println!(
                    "{ty:?} k={k} m={m} {label}: {:.1} us/expert-matrix, {:.2} GB/s, {:.1} ns/superblock",
                    dt * 1e6,
                    (rb * m) as f64 / dt / 1e9,
                    dt * 1e9 / (m * k / 256) as f64
                );
            }
        }
    }
}
