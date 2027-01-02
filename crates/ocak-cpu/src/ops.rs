//! Transformer elementwise ops and paged GQA attention on the CPU.
use std::cell::RefCell;

pub const PAGE: usize = 16;

thread_local! {
    static ATTN_SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_raw_avx2(xp: *const f32, wp: *const f32, op: *mut f32, n: usize, eps: f32) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        let v1 = _mm256_loadu_ps(xp.add(i + 8));
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
        i += 16;
    }
    if i + 8 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        i += 8;
    }
    let acc = _mm256_add_ps(a0, a1);
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        let v = *xp.add(i);
        sum += v * v;
        i += 1;
    }
    let sc = 1.0 / (sum / n as f32 + eps).sqrt();
    let vsc = _mm256_set1_ps(sc);
    i = 0;
    while i + 16 <= n {
        let y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vsc), _mm256_loadu_ps(wp.add(i)));
        let y1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vsc), _mm256_loadu_ps(wp.add(i + 8)));
        _mm256_storeu_ps(op.add(i), y0);
        _mm256_storeu_ps(op.add(i + 8), y1);
        i += 16;
    }
    while i + 8 <= n {
        let y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vsc), _mm256_loadu_ps(wp.add(i)));
        _mm256_storeu_ps(op.add(i), y0);
        i += 8;
    }
    while i < n {
        *op.add(i) = *xp.add(i) * sc * *wp.add(i);
        i += 1;
    }
}

pub fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len();
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && w.len() >= n && out.len() >= n && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: feature-detected avx2+fma and lengths verified above.
        unsafe { rms_norm_raw_avx2(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), n, eps) };
        return;
    }
    // 8-way unrolled sum-of-squares breaks the serial FP add latency chain for SIMD auto-vectorization.
    let mut acc = [0.0f32; 8];
    let chunks = x.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        for j in 0..8 {
            acc[j] += c[j] * c[j];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for &v in rem {
        sum += v * v;
    }
    let s = 1.0 / (sum / n as f32 + eps).sqrt();
    for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(w) {
        *o = xi * s * wi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_avx2(a: &mut [f32], b: &[f32]) {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_mut_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        _mm256_storeu_ps(ap.add(i), _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))));
        _mm256_storeu_ps(
            ap.add(i + 8),
            _mm256_add_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8))),
        );
        i += 16;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(ap.add(i), _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))));
        i += 8;
    }
    while i < n {
        *ap.add(i) += *bp.add(i);
        i += 1;
    }
}

pub fn add(a: &mut [f32], b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 16 && is_x86_feature_detected!("avx2") {
        // SAFETY: feature-detected avx2 and bounded by min length.
        unsafe { add_avx2(a, b) };
        return;
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// In-place normalized Sylvester Walsh-Hadamard transform over contiguous `block_size` chunks
/// (where `block_size` is a power of two). Symmetric orthogonal: `H^{-1} = H`.
pub fn fwht_inplace(x: &mut [f32], block_size: usize) {
    assert!(
        block_size.is_power_of_two() && x.len().is_multiple_of(block_size),
        "fwht block_size must be a power of two dividing the length"
    );
    let scale = 1.0 / (block_size as f32).sqrt();
    for blk in x.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let step = h * 2;
            let mut i = 0;
            while i < block_size {
                for j in 0..h {
                    let a = blk[i + j];
                    let b = blk[i + j + h];
                    blk[i + j] = a + b;
                    blk[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Forward PrismML Hadamard rotation: `H * (signs * x)`.
pub fn hadamard_forward(x: &mut [f32], signs: Option<&[f32]>, block_size: usize) {
    if let Some(s) = signs {
        for (v, &sg) in x.iter_mut().zip(s) {
            *v *= sg;
        }
    }
    fwht_inplace(x, block_size);
}

/// Inverse PrismML Hadamard rotation (for `token_embd.weight`): `signs * (H * x)`.
pub fn hadamard_inverse(x: &mut [f32], signs: Option<&[f32]>, block_size: usize) {
    fwht_inplace(x, block_size);
    if let Some(s) = signs {
        for (v, &sg) in x.iter_mut().zip(s) {
            *v *= sg;
        }
    }
}

/// GDN value-head permutation for `prism.hadamard.gdn_v_grouped`:
/// tiled `[rep, n_k_heads, head_dim]` -> grouped `[n_k_heads, rep, head_dim]`.
pub fn gdn_v_tiled_to_grouped(src: &[f32], dst: &mut [f32], n_k_heads: usize, n_v_heads: usize, head_dim: usize) {
    let rep = n_v_heads / n_k_heads;
    for r in 0..rep {
        for k in 0..n_k_heads {
            let src_h = r * n_k_heads + k;
            let dst_h = k * rep + r;
            dst[dst_h * head_dim..(dst_h + 1) * head_dim].copy_from_slice(&src[src_h * head_dim..(src_h + 1) * head_dim]);
        }
    }
}

/// Gated GELU (tanh form, Gemma): `out = gelu(gate) * up`.
pub fn geglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        let t = 0.797_884_6 * (g + 0.044715 * g * g * g);
        *o = 0.5 * g * (1.0 + t.tanh()) * u;
    }
}

/// Gated GELU, exact (erf) form: `out = gelu(gate) * up`.
pub fn geglu_erf(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        // Abramowitz & Stegun 7.1.26 (error below 1.5e-7).
        let z = g * std::f32::consts::FRAC_1_SQRT_2;
        let a = z.abs();
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let e = 1.0 - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t * (-a * a).exp();
        *o = 0.5 * g * (1.0 + e.copysign(z)) * u;
    }
}

/// Fast AVX2+FMA `exp(x)` on 8 f32 lanes (Cody-Waite range reduction + degree-6 polynomial;
/// max relative error < 5e-7, flushes x < -87.33654 to 0.0 and clamps x > 88.37626).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x_hi = _mm256_set1_ps(88.376_26_f32);
    let x_lo = _mm256_set1_ps(-87.336_54_f32);
    let xc = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(xc, log2e));
    // Cody-Waite split of ln(2) = 710/1024 - 2.1219444e-4
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(710.0_f32 / 1024.0_f32), xc);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.121_944_4e-4_f32), r);
    // Degree-6 Taylor/minimax polynomial on [-ln(2)/2, ln(2)/2]
    let mut p = _mm256_set1_ps(1.388_888_9e-3_f32);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_334e-3_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_666_8e-2_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_7e-1_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5_f32));
    let r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0_f32)));
    let ki = _mm256_cvtps_epi32(k);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ki, _mm256_set1_epi32(127))));
    let res = _mm256_mul_ps(p, pow2k);
    let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(x, x_lo);
    _mm256_and_ps(res, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_avx2(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg0 = _mm256_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.add(i));
        let u = _mm256_loadu_ps(up.add(i));
        let e = exp_ps_avx2(_mm256_xor_ps(g, neg0));
        let silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(silu, u));
        i += 8;
    }
    while i < n {
        let g = *gate.add(i);
        *out.add(i) = g / (1.0 + (-g).exp()) * *up.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_exp_sum_avx2(row: &mut [f32], max_val: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let p = row.as_mut_ptr();
    let vm = _mm256_set1_ps(max_val);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let e = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), vm));
        _mm256_storeu_ps(p.add(i), e);
        acc = _mm256_add_ps(acc, e);
        i += 8;
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        let e = (*p.add(i) - max_val).exp();
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_slice_avx2(row: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = row.len();
    let p = row.as_mut_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vs));
        _mm256_storeu_ps(p.add(i + 8), _mm256_mul_ps(_mm256_loadu_ps(p.add(i + 8)), vs));
        i += 16;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vs));
        i += 8;
    }
    while i < n {
        *p.add(i) *= scale;
        i += 1;
    }
}

#[inline]
fn softmax_row_inplace(row: &mut [f32], max_val: f32, sink: Option<f32>, use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && row.len() >= 16 {
        let mut sum = unsafe { softmax_exp_sum_avx2(row, max_val) };
        if let Some(sk) = sink {
            sum += (sk - max_val).exp();
        }
        unsafe { scale_slice_avx2(row, 1.0 / sum) };
        return;
    }
    let _ = use_avx2;
    let mut sum = 0f32;
    for s in row.iter_mut() {
        *s = (*s - max_val).exp();
        sum += *s;
    }
    if let Some(sk) = sink {
        sum += (sk - max_val).exp();
    }
    let inv_sum = 1.0 / sum;
    for s in row.iter_mut() {
        *s *= inv_sum;
    }
}

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len().min(gate.len()).min(up.len());
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: feature-detected avx2+fma and bounded by min length `n`.
        unsafe { swiglu_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    for ((o, &g), &u) in out[..n].iter_mut().zip(&gate[..n]).zip(&up[..n]) {
        *o = g / (1.0 + (-g).exp()) * u;
    }
}

/// Clamped SwiGLU (`gpt-oss`): `(x / (1 + exp(-alpha * x))) * (y + 1)` with `x = min(gate, limit)`, `y = clamp(up, -limit, limit)`.
pub fn swiglu_oai(gate: &[f32], up: &[f32], out: &mut [f32], alpha: f32, limit: f32) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        let x = g.min(limit);
        let y = u.clamp(-limit, limit);
        *o = (x / (1.0 + (-alpha * x).exp())) * (y + 1.0);
    }
}

/// Rotates the first `n_rot` dims of each head. mode 0: adjacent pairs, mode 1: split halves.
pub fn rope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, freq_base: f32, mode: u32) {
    rope_ext(v, None, n_heads, head_dim, n_rot, pos, freq_base, mode);
}

pub fn rope_ext(
    v: &mut [f32],
    factors: Option<&[f32]>,
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    pos: usize,
    freq_base: f32,
    mode: u32,
) {
    // The angle depends only on (pos, i): compute sin/cos once and apply it to every head.
    let half = n_rot / 2;
    if half == 0 {
        return;
    }
    // An extra trailing factor element is the cos/sin magnitude scale (LongRoPE attention factor).
    let mscale = factors.and_then(|f| f.get(half).copied()).unwrap_or(1.0);
    let mut stack_sc = [(0.0f32, 0.0f32); 256];
    let mut heap_sc = Vec::new();
    let sc: &mut [(f32, f32)] = if half <= stack_sc.len() {
        &mut stack_sc[..half]
    } else {
        heap_sc.resize(half, (0.0, 0.0));
        &mut heap_sc
    };
    let step = (freq_base as f64).powf(-2.0 / n_rot as f64);
    let pos_f = pos as f64;
    let mut inv_freq = 1.0f64;
    for (i, slot) in sc.iter_mut().enumerate() {
        let inv_f = factors.map(|f| 1.0 / f[i] as f64).unwrap_or(1.0);
        let theta = (pos_f * inv_freq * inv_f) as f32;
        let (s, c) = theta.sin_cos();
        *slot = (s * mscale, c * mscale);
        inv_freq *= step;
    }
    if mode == 0 {
        for h in 0..n_heads {
            let hv = &mut v[h * head_dim..(h + 1) * head_dim];
            for (i, &(s, c)) in sc.iter().enumerate() {
                let (x0, x1) = (hv[2 * i], hv[2 * i + 1]);
                hv[2 * i] = x0 * c - x1 * s;
                hv[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    } else {
        for h in 0..n_heads {
            let hv = &mut v[h * head_dim..(h + 1) * head_dim];
            let (lo, hi) = hv.split_at_mut(half);
            for ((x0, x1), &(s, c)) in lo.iter_mut().zip(hi.iter_mut()).zip(sc.iter()) {
                let (a, b) = (*x0, *x1);
                *x0 = a * c - b * s;
                *x1 = a * s + b * c;
            }
        }
    }
}

/// Interleaved multi-section RoPE (Qwen3-VL "IMROPE"), split-halves pairing (i, i + n_rot/2).
/// `pos` holds the (t, h, w, e) position ids; rotation pair `i` takes its angle from h when `i % 3 == 1`
/// (below `3 * sections[1]`), from w when `i % 3 == 2` (below `3 * sections[2]`), from t when `i % 3 == 0`
/// (below `3 * sections[0]`) and from e otherwise. With all four equal this is plain NEOX RoPE.
pub fn rope_imrope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: [i32; 4], sections: [usize; 4], freq_base: f32) {
    rope_sections(v, n_heads, head_dim, n_rot, pos, sections, false, freq_base);
}

/// `rope_imrope`, or with `in_order` the sections one after the other (Qwen2-VL): the first `sections[0]` pairs turn with t,
/// the next `sections[1]` with h, then `sections[2]` with w and the rest with e.
#[allow(clippy::too_many_arguments)]
pub fn rope_sections(
    v: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    pos: [i32; 4],
    sections: [usize; 4],
    in_order: bool,
    freq_base: f32,
) {
    let sect_dims: usize = sections.iter().sum();
    let half = n_rot / 2;
    if half == 0 {
        return;
    }
    let mut stack_cs = [(0.0f32, 0.0f32); 256];
    let mut heap_cs = Vec::new();
    let cs: &mut [(f32, f32)] = if half <= stack_cs.len() {
        &mut stack_cs[..half]
    } else {
        heap_cs.resize(half, (0.0, 0.0));
        &mut heap_cs
    };
    let step = (freq_base as f64).powf(-2.0 / n_rot as f64);
    let mut inv_freq = 1.0f64;
    let mod_d = sect_dims.max(1);
    for (i, slot) in cs.iter_mut().enumerate() {
        let sector = i % mod_d;
        let p = if in_order {
            let mut end = 0;
            let of = |s: &usize| {
                end += s;
                sector < end
            };
            pos[sections[..3].iter().position(of).unwrap_or(3)]
        } else if sector % 3 == 1 && sector < 3 * sections[1] {
            pos[1]
        } else if sector % 3 == 2 && sector < 3 * sections[2] {
            pos[2]
        } else if sector.is_multiple_of(3) && sector < 3 * sections[0] {
            pos[0]
        } else {
            pos[3]
        };
        let theta = (p as f64 * inv_freq) as f32;
        let (s, c) = theta.sin_cos();
        *slot = (c, s);
        inv_freq *= step;
    }
    for h in 0..n_heads {
        let hv = &mut v[h * head_dim..(h + 1) * head_dim];
        let (lo, hi) = hv.split_at_mut(half);
        for ((x0, x1), &(c, s)) in lo.iter_mut().zip(hi.iter_mut()).zip(cs.iter()) {
            let (a, b) = (*x0, *x1);
            *x0 = a * c - b * s;
            *x1 = a * s + b * c;
        }
    }
}

#[inline]
pub fn kv_index(page: usize, kv: usize, slot: usize, kv_dim: usize) -> usize {
    ((page * 2 + kv) * PAGE + slot) * kv_dim
}

/// `ln(1 + exp(x))`
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Two-stream router (SenseNova Loop, see `TwoStreams` in ocak-engine): reads the streams `s = [a, b]` through the
/// `[2n -> 8 or 4]` matrix `w` and bias `b`, writes the block's input `a * i0 + b * i1` to `x` and returns
/// `[p0, p1, m00, m01, m10, m11]` for `two_stream_merge`.
pub fn two_stream_route(s: &[f32], w: &[f32], b: &[f32], iterations: u32, pre_scale: f32, x: &mut [f32]) -> [f32; 6] {
    let n = x.len();
    let mean = s.iter().map(|v| v * v).sum::<f32>() / s.len() as f32;
    let scale = 1.0 / (mean + 1e-6).sqrt();
    let r = |i: usize| w[i * 2 * n..(i + 1) * 2 * n].iter().zip(s).map(|(a, b)| a * b).sum::<f32>() * scale + b[i];
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let (i0, i1) = (sig(r(0)) * pre_scale, sig(r(1)) * pre_scale);
    for (i, v) in x.iter_mut().enumerate() {
        *v = s[i] * i0 + s[n + i] * i1;
    }
    let mut c = [2.0 * sig(r(2)), 2.0 * sig(r(3)), 1.0, 0.0, 0.0, 1.0];
    if b.len() >= 8 {
        // Sinkhorn on a 2x2 matrix: only the log-ratios within the rows (d0, d1) and columns (ca, cb) matter.
        let (mut d0, mut d1) = (r(4) - r(5), r(6) - r(7));
        let (mut ca, mut cb) = (0.0, 0.0);
        for _ in 0..iterations {
            ca = softplus(-d1) - softplus(-d0);
            cb = softplus(d1) - softplus(d0);
            d0 = softplus(-cb) - softplus(-ca);
            d1 = softplus(cb) - softplus(ca);
        }
        c[2..].copy_from_slice(&[sig(ca), sig(cb), sig(-ca), sig(-cb)]);
    }
    c
}

/// `[a, b] = [[c2, c3], [c4, c5]] * [a, b] + [c0, c1] * out` (see `two_stream_route`).
pub fn two_stream_merge(s: &mut [f32], out: &[f32], c: &[f32; 6]) {
    let (sa, sb) = s.split_at_mut(out.len());
    for ((a, b), o) in sa.iter_mut().zip(sb).zip(out) {
        let (x, y) = (*a, *b);
        *a = x * c[2] + y * c[3] + o * c[0];
        *b = x * c[4] + y * c[5] + o * c[1];
    }
}

/// True when hardware F16C + AVX2 + FMA are available so an F16 KV cache is faster than F32.
#[inline]
pub fn kv_f16_fast_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True when hardware AVX2 + FMA are available for integer-dot Q8_0 KV attention.
#[inline]
pub fn kv_q8_fast_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Quantize `src` f32 values (multiple of 32) into symmetric 32-element Q8_0 blocks:
/// `dst_q[i] in [-127, 127]` and `dst_s[i / 32] = amax / 127.0` (so `x ~= dst_s[b] * dst_q[i]`).
pub fn f32_to_q8_slice(src: &[f32], dst_q: &mut [i8], dst_s: &mut [f32]) {
    let n = src.len().min(dst_q.len());
    debug_assert!(n.is_multiple_of(32) && dst_s.len() >= n / 32);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: feature-detected avx2 and lengths verified above.
        unsafe { f32_to_q8_avx2(src.as_ptr(), dst_q.as_mut_ptr(), dst_s.as_mut_ptr(), n) };
        return;
    }
    for (b, (xs, qs)) in src[..n].chunks_exact(32).zip(dst_q[..n].chunks_exact_mut(32)).enumerate() {
        let mut amax = 0.0f32;
        for &v in xs {
            amax = amax.max(v.abs());
        }
        let scale = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        dst_s[b] = scale;
        for (q, &v) in qs.iter_mut().zip(xs) {
            *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f32_to_q8_avx2(src: *const f32, dst_q: *mut i8, dst_s: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let max127 = _mm256_set1_ps(127.0);
    let min127 = _mm256_set1_ps(-127.0);
    let n_blk = n / 32;
    for b in 0..n_blk {
        let sp = src.add(b * 32);
        let v0 = _mm256_loadu_ps(sp);
        let v1 = _mm256_loadu_ps(sp.add(8));
        let v2 = _mm256_loadu_ps(sp.add(16));
        let v3 = _mm256_loadu_ps(sp.add(24));
        let a01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        let a23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        let a = _mm256_max_ps(a01, a23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64)));
        *dst_s.add(b) = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let vinv = _mm256_set1_ps(inv);
        let q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, vinv), min127), max127));
        let q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, vinv), min127), max127));
        let q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, vinv), min127), max127));
        let q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, vinv), min127), max127));
        // Pack 4x8 i32 -> 2x16 i16 -> 32 i8 in exact linear lane order.
        let p01 = _mm256_packs_epi32(q0, q1); // [q0[0..4], q1[0..4] | q0[4..8], q1[4..8]]
        let p23 = _mm256_packs_epi32(q2, q3);
        let b01 = _mm256_packs_epi16(p01, p23); // per 128b lane: [q0[0..4], q1[0..4], q2[0..4], q3[0..4]] | [...[4..8]]
        let lo0 = _mm256_castsi256_si128(b01);
        let hi0 = _mm256_extracti128_si256::<1>(b01);
        // Reorder 4-byte groups: [q0_lo, q0_hi, q1_lo, q1_hi] and [q2_lo, q2_hi, q3_lo, q3_hi].
        let r0 = _mm_unpacklo_epi32(lo0, hi0);
        let r1 = _mm_unpackhi_epi32(lo0, hi0);
        let dp = dst_q.add(b * 32);
        _mm_storeu_si128(dp as *mut __m128i, r0);
        _mm_storeu_si128(dp.add(16) as *mut __m128i, r1);
    }
}

/// Dequantize symmetric 32-element Q8_0 blocks back to f32.
pub fn q8_to_f32_slice(src_q: &[i8], src_s: &[f32], dst: &mut [f32]) {
    let n = src_q.len().min(dst.len());
    debug_assert!(n.is_multiple_of(32) && src_s.len() >= n / 32);
    for (b, (qs, out)) in src_q[..n].chunks_exact(32).zip(dst[..n].chunks_exact_mut(32)).enumerate() {
        let s = src_s[b];
        for (d, &q) in out.iter_mut().zip(qs) {
            *d = q as f32 * s;
        }
    }
}

/// Writes one token's K and V into the paged Q8_0 cache slot of `pos`. `layer_off` is in elements (multiple of 32).
pub fn kv_write_q8(
    k: &[f32],
    v: &[f32],
    kv_q: &mut [i8],
    kv_s: &mut [f32],
    layer_off: usize,
    page_table: &[u32],
    pos: usize,
    kv_dim: usize,
) {
    let page = page_table[pos / PAGE] as usize;
    let slot = pos % PAGE;
    let ko = layer_off + kv_index(page, 0, slot, kv_dim);
    let vo = layer_off + kv_index(page, 1, slot, kv_dim);
    f32_to_q8_slice(&k[..kv_dim], &mut kv_q[ko..ko + kv_dim], &mut kv_s[ko / 32..(ko + kv_dim) / 32]);
    f32_to_q8_slice(&v[..kv_dim], &mut kv_q[vo..vo + kv_dim], &mut kv_s[vo / 32..(vo + kv_dim) / 32]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_to_f16_avx2(src: *const f32, dst: *mut u16, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= n {
        let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.add(i)));
        let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.add(i + 8)));
        _mm_storeu_si128(dst.add(i) as *mut __m128i, h0);
        _mm_storeu_si128(dst.add(i + 8) as *mut __m128i, h1);
        i += 16;
    }
    while i + 8 <= n {
        let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.add(i)));
        _mm_storeu_si128(dst.add(i) as *mut __m128i, h0);
        i += 8;
    }
    while i < n {
        *dst.add(i) = half::f16::from_f32(*src.add(i)).to_bits();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_to_f32_avx2(src: *const u16, dst: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= n {
        let f0 = _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as *const __m128i));
        let f1 = _mm256_cvtph_ps(_mm_loadu_si128(src.add(i + 8) as *const __m128i));
        _mm256_storeu_ps(dst.add(i), f0);
        _mm256_storeu_ps(dst.add(i + 8), f1);
        i += 16;
    }
    while i + 8 <= n {
        let f0 = _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as *const __m128i));
        _mm256_storeu_ps(dst.add(i), f0);
        i += 8;
    }
    while i < n {
        *dst.add(i) = half::f16::from_bits(*src.add(i)).to_f32();
        i += 1;
    }
}

/// Convert `src` f32 values into IEEE-754 f16 bits in `dst` (hardware F16C when available).
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        // SAFETY: feature-detected avx2+f16c and lengths bounded by `n`.
        unsafe { f32_to_f16_avx2(src.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d = half::f16::from_f32(s).to_bits();
    }
}

/// Convert `src` IEEE-754 f16 bits into f32 values in `dst` (hardware F16C when available).
pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        // SAFETY: feature-detected avx2+f16c and lengths bounded by `n`.
        unsafe { f16_to_f32_avx2(src.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d = half::f16::from_bits(s).to_f32();
    }
}

/// Writes one token's K and V into the paged f16 cache slot of `pos`. `layer_off` is in f16 elements.
pub fn kv_write_f16(k: &[f32], v: &[f32], kv: &mut [u16], layer_off: usize, page_table: &[u32], pos: usize, kv_dim: usize) {
    let page = page_table[pos / PAGE] as usize;
    let slot = pos % PAGE;
    let ko = layer_off + kv_index(page, 0, slot, kv_dim);
    let vo = layer_off + kv_index(page, 1, slot, kv_dim);
    f32_to_f16_slice(&k[..kv_dim], &mut kv[ko..ko + kv_dim]);
    f32_to_f16_slice(&v[..kv_dim], &mut kv[vo..vo + kv_dim]);
}

/// Writes one token's K and V into the paged cache slot of `pos`. `layer_off` is in f32 elements.
pub fn kv_write(k: &[f32], v: &[f32], kv: &mut [f32], layer_off: usize, page_table: &[u32], pos: usize, kv_dim: usize) {
    let page = page_table[pos / PAGE] as usize;
    let slot = pos % PAGE;
    let ko = layer_off + kv_index(page, 0, slot, kv_dim);
    let vo = layer_off + kv_index(page, 1, slot, kv_dim);
    kv[ko..ko + kv_dim].copy_from_slice(&k[..kv_dim]);
    kv[vo..vo + kv_dim].copy_from_slice(&v[..kv_dim]);
}

/// Single-token GQA attention over keys 0..=pos.
pub fn attention(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
) {
    attention_swa(q, kv, layer_off, page_table, out, n_heads, n_kv_heads, head_dim, pos, 0);
}

pub fn attention_swa(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    sliding_window: usize,
) {
    attention_swa_cap(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        sliding_window,
        0.0,
    );
}

/// `attention_swa` with Gemma 2 attention-logit soft-capping: `cap * tanh(score / cap)` before the
/// softmax (`softcap == 0` disables it).
pub fn attention_swa_cap(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    sliding_window: usize,
    softcap: f32,
) {
    attention_swa_cap_vis(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        0,
        sliding_window,
        softcap,
    );
}

/// `attention_swa_cap` for the query at `pos` when the keys up to `vis_end - 1` are visible even ahead of it (the
/// tokens of one image on Gemma 3 and Gemma 4 12B+ attend to each other in both directions); `vis_end <= pos + 1`
/// is plain causal attention.
#[allow(clippy::too_many_arguments)]
pub fn attention_swa_cap_vis(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
) {
    attention_swa_cap_vis_sinks(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        vis_end,
        sliding_window,
        softcap,
        None,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_2q_avx2(q0: *const f32, q1: *const f32, k: *const f32, n: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let kv = _mm256_loadu_ps(k.add(i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv, a1);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    };
    let (mut s0, mut s1) = (hsum(a0), hsum(a1));
    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        i += 1;
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_4q_avx2(q0: *const f32, q1: *const f32, q2: *const f32, q3: *const f32, k: *const f32, n: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let kv = _mm256_loadu_ps(k.add(i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i)), kv, a3);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    };
    let mut res = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while i < n {
        let kv = *k.add(i);
        res[0] += *q0.add(i) * kv;
        res[1] += *q1.add(i) * kv;
        res[2] += *q2.add(i) * kv;
        res[3] += *q3.add(i) * kv;
        i += 1;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_2q_avx2(d0: *mut f32, d1: *mut f32, v: *const f32, w0: f32, w1: f32, n: usize) {
    use std::arch::x86_64::*;
    let vw0 = _mm256_set1_ps(w0);
    let vw1 = _mm256_set1_ps(w1);
    let mut i = 0usize;
    while i + 8 <= n {
        let vv = _mm256_loadu_ps(v.add(i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(d1.add(i))));
        i += 8;
    }
    while i < n {
        let vv = *v.add(i);
        *d0.add(i) += w0 * vv;
        *d1.add(i) += w1 * vv;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_4q_avx2(d0: *mut f32, d1: *mut f32, d2: *mut f32, d3: *mut f32, v: *const f32, w: [f32; 4], n: usize) {
    use std::arch::x86_64::*;
    let vw0 = _mm256_set1_ps(w[0]);
    let vw1 = _mm256_set1_ps(w[1]);
    let vw2 = _mm256_set1_ps(w[2]);
    let vw3 = _mm256_set1_ps(w[3]);
    let mut i = 0usize;
    while i + 8 <= n {
        let vv = _mm256_loadu_ps(v.add(i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(d1.add(i))));
        _mm256_storeu_ps(d2.add(i), _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(d2.add(i))));
        _mm256_storeu_ps(d3.add(i), _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(d3.add(i))));
        i += 8;
    }
    while i < n {
        let vv = *v.add(i);
        *d0.add(i) += w[0] * vv;
        *d1.add(i) += w[1] * vv;
        *d2.add(i) += w[2] * vv;
        *d3.add(i) += w[3] * vv;
        i += 1;
    }
}

/// Process one KV head and all `group` query heads sharing it, iterating page-by-page so each
/// K and V vector is loaded from memory once for the whole group (2x-4x less KV cache traffic).
#[allow(clippy::too_many_arguments)]
fn attention_kv_group(
    q_grp: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out_grp: &mut [f32],
    kvh: usize,
    h0: usize,
    group: usize,
    kv_dim: usize,
    head_dim: usize,
    t_start: usize,
    t_last: usize,
    scale: f32,
    softcap: f32,
    sinks: Option<&[f32]>,
    use_avx2: bool,
) {
    let seq_len = t_last + 1 - t_start;
    let p_start = t_start / PAGE;
    let p_end = t_last / PAGE;
    ATTN_SCORES.with(|cell| {
        let mut scores = cell.borrow_mut();
        scores.resize(group * seq_len, 0.0);
        let mut mx = [f32::NEG_INFINITY; 16];
        let mut mx_vec = if group > mx.len() {
            vec![f32::NEG_INFINITY; group]
        } else {
            Vec::new()
        };
        let mx_sl: &mut [f32] = if group <= mx.len() { &mut mx[..group] } else { &mut mx_vec };

        // 1. QK^T pass: page-by-page, sharing each K vector across all `group` query heads.
        let mut idx = 0usize;
        for p_idx in p_start..=p_end {
            let page = page_table[p_idx] as usize;
            let s0 = if p_idx == p_start { t_start % PAGE } else { 0 };
            let s1 = if p_idx == p_end { (t_last % PAGE) + 1 } else { PAGE };
            let mut ko = layer_off + kv_index(page, 0, s0, kv_dim) + kvh * head_dim;
            for _ in s0..s1 {
                let kk = &kv[ko..ko + head_dim];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && group == 4 {
                    let qp = q_grp.as_ptr();
                    let dots = unsafe {
                        dot_f32_4q_avx2(
                            qp,
                            qp.add(head_dim),
                            qp.add(2 * head_dim),
                            qp.add(3 * head_dim),
                            kk.as_ptr(),
                            head_dim,
                        )
                    };
                    for g in 0..4 {
                        let mut s = dots[g] * scale;
                        if softcap > 0.0 {
                            s = softcap * (s / softcap).tanh();
                        }
                        scores[g * seq_len + idx] = s;
                        mx_sl[g] = mx_sl[g].max(s);
                    }
                    ko += kv_dim;
                    idx += 1;
                    continue;
                } else if use_avx2 && group == 2 {
                    let qp = q_grp.as_ptr();
                    let (d0, d1) = unsafe { dot_f32_2q_avx2(qp, qp.add(head_dim), kk.as_ptr(), head_dim) };
                    for (g, dot) in [(0, d0), (1, d1)] {
                        let mut s = dot * scale;
                        if softcap > 0.0 {
                            s = softcap * (s / softcap).tanh();
                        }
                        scores[g * seq_len + idx] = s;
                        mx_sl[g] = mx_sl[g].max(s);
                    }
                    ko += kv_dim;
                    idx += 1;
                    continue;
                }
                for g in 0..group {
                    let qh = &q_grp[g * head_dim..(g + 1) * head_dim];
                    #[cfg(target_arch = "x86_64")]
                    let dot = if use_avx2 {
                        unsafe { dot_f32_avx2(qh, kk) }
                    } else {
                        dot_f32_scalar(qh, kk)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let dot = dot_f32_scalar(qh, kk);
                    let mut s = dot * scale;
                    if softcap > 0.0 {
                        s = softcap * (s / softcap).tanh();
                    }
                    scores[g * seq_len + idx] = s;
                    mx_sl[g] = mx_sl[g].max(s);
                }
                ko += kv_dim;
                idx += 1;
            }
        }

        // 2. Softmax normalization per query head (stored normalized in-place).
        for g in 0..group {
            let mut m = mx_sl[g];
            let sk = sinks.map(|s| s[h0 + g]);
            if let Some(sv) = sk {
                m = m.max(sv);
            }
            let row = &mut scores[g * seq_len..(g + 1) * seq_len];
            softmax_row_inplace(row, m, sk, use_avx2);
        }

        // 3. P * V pass: page-by-page, sharing each V vector across all `group` query heads.
        out_grp.fill(0.0);
        let mut idx = 0usize;
        for p_idx in p_start..=p_end {
            let page = page_table[p_idx] as usize;
            let s0 = if p_idx == p_start { t_start % PAGE } else { 0 };
            let s1 = if p_idx == p_end { (t_last % PAGE) + 1 } else { PAGE };
            let mut vo = layer_off + kv_index(page, 1, s0, kv_dim) + kvh * head_dim;
            for _ in s0..s1 {
                let vv = &kv[vo..vo + head_dim];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && group == 4 {
                    let op = out_grp.as_mut_ptr();
                    let ws = [
                        scores[idx],
                        scores[seq_len + idx],
                        scores[2 * seq_len + idx],
                        scores[3 * seq_len + idx],
                    ];
                    unsafe {
                        axpy_f32_4q_avx2(
                            op,
                            op.add(head_dim),
                            op.add(2 * head_dim),
                            op.add(3 * head_dim),
                            vv.as_ptr(),
                            ws,
                            head_dim,
                        );
                    }
                    vo += kv_dim;
                    idx += 1;
                    continue;
                } else if use_avx2 && group == 2 {
                    let op = out_grp.as_mut_ptr();
                    unsafe {
                        axpy_f32_2q_avx2(op, op.add(head_dim), vv.as_ptr(), scores[idx], scores[seq_len + idx], head_dim);
                    }
                    vo += kv_dim;
                    idx += 1;
                    continue;
                }
                for g in 0..group {
                    let oh = &mut out_grp[g * head_dim..(g + 1) * head_dim];
                    let w = scores[g * seq_len + idx];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { axpy_f32_avx2(oh, vv, w) };
                        continue;
                    }
                    axpy_f32_scalar(oh, vv, w);
                }
                vo += kv_dim;
                idx += 1;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn attention_swa_cap_vis_sinks(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
    sinks: Option<&[f32]>,
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let t_start = if sliding_window > 0 && pos >= sliding_window {
        pos + 1 - sliding_window
    } else {
        0
    };
    // Keys ahead of the query (bidirectional image tokens) are visible below `vis_end`, whatever the window.
    let t_last = pos.max(vis_end.saturating_sub(1));
    let seq_len = t_last + 1 - t_start;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let grp_stride = group * head_dim;
    // Parallelize across KV heads during long-context single-token decode (never nest inside an outer parallel region).
    if n_kv_heads >= 4 && seq_len >= 128 && !crate::pool::in_parallel() {
        assert!(out.len() >= n_heads * head_dim);
        let out_ptr = SyncMutF32(out.as_mut_ptr());
        crate::pool::parallel_for(n_kv_heads, |kvh| {
            let h0 = kvh * group;
            let q_grp = &q[h0 * head_dim..(h0 + group) * head_dim];
            // SAFETY: Each `kvh` owns a strictly disjoint `grp_stride` slice of `out`.
            let out_grp = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(h0 * head_dim), grp_stride) };
            attention_kv_group(
                q_grp, kv, layer_off, page_table, out_grp, kvh, h0, group, kv_dim, head_dim, t_start, t_last, scale, softcap, sinks,
                use_avx2,
            );
        });
    } else {
        for kvh in 0..n_kv_heads {
            let h0 = kvh * group;
            let q_grp = &q[h0 * head_dim..(h0 + group) * head_dim];
            let out_grp = &mut out[h0 * head_dim..(h0 + group) * head_dim];
            attention_kv_group(
                q_grp, kv, layer_off, page_table, out_grp, kvh, h0, group, kv_dim, head_dim, t_start, t_last, scale, softcap, sinks,
                use_avx2,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16k_avx2(q: *const f32, k: *const u16, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 8) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), k0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 8)), k1, a1);
        i += 16;
    }
    if i + 8 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), k0, a0);
        i += 8;
    }
    let acc = _mm256_add_ps(a0, a1);
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut total = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        total += *q.add(i) * half::f16::from_bits(*k.add(i)).to_f32();
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_2q_f16k_avx2(q0: *const f32, q1: *const f32, k: *const u16, n: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut a00 = _mm256_setzero_ps();
    let mut a01 = _mm256_setzero_ps();
    let mut a10 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 8) as *const __m128i));
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), k0, a00);
        a01 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), k1, a01);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), k0, a10);
        a11 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i + 8)), k1, a11);
        i += 16;
    }
    if i + 8 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), k0, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), k0, a10);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    };
    let (mut s0, mut s1) = (hsum(_mm256_add_ps(a00, a01)), hsum(_mm256_add_ps(a10, a11)));
    while i < n {
        let kv = half::f16::from_bits(*k.add(i)).to_f32();
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        i += 1;
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_4q_f16k_avx2(q0: *const f32, q1: *const f32, q2: *const f32, q3: *const f32, k: *const u16, n: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let kv = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i)), kv, a3);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    };
    let mut res = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while i < n {
        let kv = half::f16::from_bits(*k.add(i)).to_f32();
        res[0] += *q0.add(i) * kv;
        res[1] += *q1.add(i) * kv;
        res[2] += *q2.add(i) * kv;
        res[3] += *q3.add(i) * kv;
        i += 1;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_f16v_avx2(dst: *mut f32, v: *const u16, w: f32, n: usize) {
    use std::arch::x86_64::*;
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i + 8) as *const __m128i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(dst.add(i))));
        _mm256_storeu_ps(dst.add(i + 8), _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(dst.add(i + 8))));
        i += 16;
    }
    while i + 8 <= n {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(dst.add(i))));
        i += 8;
    }
    while i < n {
        *dst.add(i) += w * half::f16::from_bits(*v.add(i)).to_f32();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_2q_f16v_avx2(d0: *mut f32, d1: *mut f32, v: *const u16, w0: f32, w1: f32, n: usize) {
    use std::arch::x86_64::*;
    let vw0 = _mm256_set1_ps(w0);
    let vw1 = _mm256_set1_ps(w1);
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i + 8) as *const __m128i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(vw0, v0, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d0.add(i + 8), _mm256_fmadd_ps(vw0, v1, _mm256_loadu_ps(d0.add(i + 8))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(vw1, v0, _mm256_loadu_ps(d1.add(i))));
        _mm256_storeu_ps(d1.add(i + 8), _mm256_fmadd_ps(vw1, v1, _mm256_loadu_ps(d1.add(i + 8))));
        i += 16;
    }
    while i + 8 <= n {
        let vv = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(d1.add(i))));
        i += 8;
    }
    while i < n {
        let vv = half::f16::from_bits(*v.add(i)).to_f32();
        *d0.add(i) += w0 * vv;
        *d1.add(i) += w1 * vv;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_4q_f16v_avx2(d0: *mut f32, d1: *mut f32, d2: *mut f32, d3: *mut f32, v: *const u16, w: [f32; 4], n: usize) {
    use std::arch::x86_64::*;
    let vw0 = _mm256_set1_ps(w[0]);
    let vw1 = _mm256_set1_ps(w[1]);
    let vw2 = _mm256_set1_ps(w[2]);
    let vw3 = _mm256_set1_ps(w[3]);
    let mut i = 0usize;
    while i + 8 <= n {
        let vv = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(d1.add(i))));
        _mm256_storeu_ps(d2.add(i), _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(d2.add(i))));
        _mm256_storeu_ps(d3.add(i), _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(d3.add(i))));
        i += 8;
    }
    while i < n {
        let vv = half::f16::from_bits(*v.add(i)).to_f32();
        *d0.add(i) += w[0] * vv;
        *d1.add(i) += w[1] * vv;
        *d2.add(i) += w[2] * vv;
        *d3.add(i) += w[3] * vv;
        i += 1;
    }
}

/// Process one KV head against an f16 paged KV cache, sharing each loaded f16 K/V vector across
/// all `group` query heads via hardware F16C `_mm256_cvtph_ps` (2x lower KV memory & bandwidth).
#[allow(clippy::too_many_arguments)]
fn attention_kv_group_f16(
    q_grp: &[f32],
    kv: &[u16],
    layer_off: usize,
    page_table: &[u32],
    out_grp: &mut [f32],
    kvh: usize,
    h0: usize,
    group: usize,
    kv_dim: usize,
    head_dim: usize,
    t_start: usize,
    t_last: usize,
    scale: f32,
    softcap: f32,
    sinks: Option<&[f32]>,
    use_f16c: bool,
) {
    let seq_len = t_last + 1 - t_start;
    let p_start = t_start / PAGE;
    let p_end = t_last / PAGE;
    ATTN_SCORES.with(|cell| {
        let mut scores = cell.borrow_mut();
        scores.resize(group * seq_len, 0.0);
        let mut mx = [f32::NEG_INFINITY; 16];
        let mut mx_vec = if group > mx.len() {
            vec![f32::NEG_INFINITY; group]
        } else {
            Vec::new()
        };
        let mx_sl: &mut [f32] = if group <= mx.len() { &mut mx[..group] } else { &mut mx_vec };

        let mut idx = 0usize;
        for p_idx in p_start..=p_end {
            let page = page_table[p_idx] as usize;
            let s0 = if p_idx == p_start { t_start % PAGE } else { 0 };
            let s1 = if p_idx == p_end { (t_last % PAGE) + 1 } else { PAGE };
            let mut ko = layer_off + kv_index(page, 0, s0, kv_dim) + kvh * head_dim;
            for _ in s0..s1 {
                let kk = &kv[ko..ko + head_dim];
                #[cfg(target_arch = "x86_64")]
                if use_f16c && group.is_multiple_of(4) {
                    let qp = q_grp.as_ptr();
                    let mut g = 0usize;
                    while g < group {
                        let dots = unsafe {
                            dot_f32_4q_f16k_avx2(
                                qp.add(g * head_dim),
                                qp.add((g + 1) * head_dim),
                                qp.add((g + 2) * head_dim),
                                qp.add((g + 3) * head_dim),
                                kk.as_ptr(),
                                head_dim,
                            )
                        };
                        for k in 0..4 {
                            let mut s = dots[k] * scale;
                            if softcap > 0.0 {
                                s = softcap * (s / softcap).tanh();
                            }
                            scores[(g + k) * seq_len + idx] = s;
                            mx_sl[g + k] = mx_sl[g + k].max(s);
                        }
                        g += 4;
                    }
                    ko += kv_dim;
                    idx += 1;
                    continue;
                } else if use_f16c && group == 2 {
                    let qp = q_grp.as_ptr();
                    let (d0, d1) = unsafe { dot_f32_2q_f16k_avx2(qp, qp.add(head_dim), kk.as_ptr(), head_dim) };
                    for (g, dot) in [(0, d0), (1, d1)] {
                        let mut s = dot * scale;
                        if softcap > 0.0 {
                            s = softcap * (s / softcap).tanh();
                        }
                        scores[g * seq_len + idx] = s;
                        mx_sl[g] = mx_sl[g].max(s);
                    }
                    ko += kv_dim;
                    idx += 1;
                    continue;
                }
                for g in 0..group {
                    let qh = &q_grp[g * head_dim..(g + 1) * head_dim];
                    #[cfg(target_arch = "x86_64")]
                    let dot = if use_f16c {
                        unsafe { dot_f32_f16k_avx2(qh.as_ptr(), kk.as_ptr(), head_dim) }
                    } else {
                        qh.iter().zip(kk).map(|(&a, &b)| a * half::f16::from_bits(b).to_f32()).sum()
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let dot: f32 = qh.iter().zip(kk).map(|(&a, &b)| a * half::f16::from_bits(b).to_f32()).sum();
                    let mut s = dot * scale;
                    if softcap > 0.0 {
                        s = softcap * (s / softcap).tanh();
                    }
                    scores[g * seq_len + idx] = s;
                    mx_sl[g] = mx_sl[g].max(s);
                }
                ko += kv_dim;
                idx += 1;
            }
        }

        for g in 0..group {
            let mut m = mx_sl[g];
            let sk = sinks.map(|s| s[h0 + g]);
            if let Some(sv) = sk {
                m = m.max(sv);
            }
            let row = &mut scores[g * seq_len..(g + 1) * seq_len];
            softmax_row_inplace(row, m, sk, use_f16c);
        }

        out_grp.fill(0.0);
        let mut idx = 0usize;
        for p_idx in p_start..=p_end {
            let page = page_table[p_idx] as usize;
            let s0 = if p_idx == p_start { t_start % PAGE } else { 0 };
            let s1 = if p_idx == p_end { (t_last % PAGE) + 1 } else { PAGE };
            let mut vo = layer_off + kv_index(page, 1, s0, kv_dim) + kvh * head_dim;
            for _ in s0..s1 {
                let vv = &kv[vo..vo + head_dim];
                #[cfg(target_arch = "x86_64")]
                if use_f16c && group.is_multiple_of(4) {
                    let op = out_grp.as_mut_ptr();
                    let mut g = 0usize;
                    while g < group {
                        let ws = [
                            scores[g * seq_len + idx],
                            scores[(g + 1) * seq_len + idx],
                            scores[(g + 2) * seq_len + idx],
                            scores[(g + 3) * seq_len + idx],
                        ];
                        unsafe {
                            axpy_f32_4q_f16v_avx2(
                                op.add(g * head_dim),
                                op.add((g + 1) * head_dim),
                                op.add((g + 2) * head_dim),
                                op.add((g + 3) * head_dim),
                                vv.as_ptr(),
                                ws,
                                head_dim,
                            );
                        }
                        g += 4;
                    }
                    vo += kv_dim;
                    idx += 1;
                    continue;
                } else if use_f16c && group == 2 {
                    let op = out_grp.as_mut_ptr();
                    unsafe {
                        axpy_f32_2q_f16v_avx2(op, op.add(head_dim), vv.as_ptr(), scores[idx], scores[seq_len + idx], head_dim);
                    }
                    vo += kv_dim;
                    idx += 1;
                    continue;
                }
                for g in 0..group {
                    let oh = &mut out_grp[g * head_dim..(g + 1) * head_dim];
                    let w = scores[g * seq_len + idx];
                    #[cfg(target_arch = "x86_64")]
                    if use_f16c {
                        unsafe { axpy_f32_f16v_avx2(oh.as_mut_ptr(), vv.as_ptr(), w, head_dim) };
                        continue;
                    }
                    for (o, &b) in oh.iter_mut().zip(vv) {
                        *o += w * half::f16::from_bits(b).to_f32();
                    }
                }
                vo += kv_dim;
                idx += 1;
            }
        }
    });
}

/// Paged GQA attention against an f16 KV cache (hardware F16C `_mm256_cvtph_ps` on x86_64).
#[allow(clippy::too_many_arguments)]
pub fn attention_swa_cap_vis_sinks_f16(
    q: &[f32],
    kv: &[u16],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
    sinks: Option<&[f32]>,
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let t_start = if sliding_window > 0 && pos >= sliding_window {
        pos + 1 - sliding_window
    } else {
        0
    };
    let t_last = pos.max(vis_end.saturating_sub(1));
    let seq_len = t_last + 1 - t_start;
    let use_f16c = kv_f16_fast_available();

    let grp_stride = group * head_dim;
    if n_kv_heads >= 4 && seq_len >= 128 && !crate::pool::in_parallel() {
        assert!(out.len() >= n_heads * head_dim);
        let out_ptr = SyncMutF32(out.as_mut_ptr());
        crate::pool::parallel_for(n_kv_heads, |kvh| {
            let h0 = kvh * group;
            let q_grp = &q[h0 * head_dim..(h0 + group) * head_dim];
            // SAFETY: Each `kvh` owns a strictly disjoint `grp_stride` slice of `out`.
            let out_grp = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(h0 * head_dim), grp_stride) };
            attention_kv_group_f16(
                q_grp, kv, layer_off, page_table, out_grp, kvh, h0, group, kv_dim, head_dim, t_start, t_last, scale, softcap, sinks,
                use_f16c,
            );
        });
    } else {
        for kvh in 0..n_kv_heads {
            let h0 = kvh * group;
            let q_grp = &q[h0 * head_dim..(h0 + group) * head_dim];
            let out_grp = &mut out[h0 * head_dim..(h0 + group) * head_dim];
            attention_kv_group_f16(
                q_grp, kv, layer_off, page_table, out_grp, kvh, h0, group, kv_dim, head_dim, t_start, t_last, scale, softcap, sinks,
                use_f16c,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_1q_q8k_avx2(q_q: *const i8, q_s: *const f32, k_q: *const i8, k_s: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let nb = n / 32;
    for b in 0..nb {
        let vk = _mm256_loadu_si256(k_q.add(b * 32) as *const __m256i);
        let ak = _mm256_sign_epi8(vk, vk);
        let vq = _mm256_loadu_si256(q_q.add(b * 32) as *const __m256i);
        let sq = _mm256_sign_epi8(vq, vk);
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, sq), ones);
        let sc = _mm256_set1_ps(*q_s.add(b) * *k_s.add(b));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sc, acc);
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_2q_q8k_avx2(
    q0: *const i8,
    qs0: *const f32,
    q1: *const i8,
    qs1: *const f32,
    k_q: *const i8,
    k_s: *const f32,
    n: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let nb = n / 32;
    for b in 0..nb {
        let vk = _mm256_loadu_si256(k_q.add(b * 32) as *const __m256i);
        let ak = _mm256_sign_epi8(vk, vk);
        let ks = *k_s.add(b);
        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(q0.add(b * 32) as *const __m256i), vk)),
            ones,
        );
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(q1.add(b * 32) as *const __m256i), vk)),
            ones,
        );
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(*qs0.add(b) * ks), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(*qs1.add(b) * ks), a1);
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    };
    (hsum(a0), hsum(a1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q8_4q_q8k_avx2(
    q0: *const i8,
    qs0: *const f32,
    q1: *const i8,
    qs1: *const f32,
    q2: *const i8,
    qs2: *const f32,
    q3: *const i8,
    qs3: *const f32,
    k_q: *const i8,
    k_s: *const f32,
    n: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let nb = n / 32;
    for b in 0..nb {
        let off = b * 32;
        let vk = _mm256_loadu_si256(k_q.add(off) as *const __m256i);
        let ak = _mm256_sign_epi8(vk, vk);
        let ks = *k_s.add(b);
        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(q0.add(off) as *const __m256i), vk)),
            ones,
        );
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(q1.add(off) as *const __m256i), vk)),
            ones,
        );
        let p2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(q2.add(off) as *const __m256i), vk)),
            ones,
        );
        let p3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(q3.add(off) as *const __m256i), vk)),
            ones,
        );
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(*qs0.add(b) * ks), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(*qs1.add(b) * ks), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(*qs2.add(b) * ks), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(*qs3.add(b) * ks), a3);
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    };
    [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_1q_q8v_avx2(dst: *mut f32, v_q: *const i8, v_s: *const f32, w: f32, n: usize) {
    use std::arch::x86_64::*;
    let nb = n / 32;
    for b in 0..nb {
        let vw = _mm256_set1_ps(w * *v_s.add(b));
        let vp = v_q.add(b * 32);
        let dp = dst.add(b * 32);
        for j in (0..32).step_by(8) {
            let vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(vp.add(j) as *const __m128i)));
            _mm256_storeu_ps(dp.add(j), _mm256_fmadd_ps(vw, vv, _mm256_loadu_ps(dp.add(j))));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_2q_q8v_avx2(d0: *mut f32, d1: *mut f32, v_q: *const i8, v_s: *const f32, w0: f32, w1: f32, n: usize) {
    use std::arch::x86_64::*;
    let nb = n / 32;
    for b in 0..nb {
        let vs = *v_s.add(b);
        let vw0 = _mm256_set1_ps(w0 * vs);
        let vw1 = _mm256_set1_ps(w1 * vs);
        let vp = v_q.add(b * 32);
        let off = b * 32;
        for j in (0..32).step_by(8) {
            let vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(vp.add(j) as *const __m128i)));
            _mm256_storeu_ps(d0.add(off + j), _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(d0.add(off + j))));
            _mm256_storeu_ps(d1.add(off + j), _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(d1.add(off + j))));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy_f32_4q_q8v_avx2(
    d0: *mut f32,
    d1: *mut f32,
    d2: *mut f32,
    d3: *mut f32,
    v_q: *const i8,
    v_s: *const f32,
    w: [f32; 4],
    n: usize,
) {
    use std::arch::x86_64::*;
    let nb = n / 32;
    for b in 0..nb {
        let vs = *v_s.add(b);
        let vw0 = _mm256_set1_ps(w[0] * vs);
        let vw1 = _mm256_set1_ps(w[1] * vs);
        let vw2 = _mm256_set1_ps(w[2] * vs);
        let vw3 = _mm256_set1_ps(w[3] * vs);
        let vp = v_q.add(b * 32);
        let off = b * 32;
        for j in (0..32).step_by(8) {
            let vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(vp.add(j) as *const __m128i)));
            _mm256_storeu_ps(d0.add(off + j), _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(d0.add(off + j))));
            _mm256_storeu_ps(d1.add(off + j), _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(d1.add(off + j))));
            _mm256_storeu_ps(d2.add(off + j), _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(d2.add(off + j))));
            _mm256_storeu_ps(d3.add(off + j), _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(d3.add(off + j))));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_kv_group_q8(
    q_grp: &[f32],
    kv_q: &[i8],
    kv_s: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out_grp: &mut [f32],
    kvh: usize,
    h0: usize,
    group: usize,
    kv_dim: usize,
    head_dim: usize,
    t_start: usize,
    t_last: usize,
    scale: f32,
    softcap: f32,
    sinks: Option<&[f32]>,
    use_avx2: bool,
) {
    let seq_len = t_last + 1 - t_start;
    let p_start = t_start / PAGE;
    let p_end = t_last / PAGE;
    let nb = head_dim / 32;
    let mut qq = vec![0i8; group * head_dim];
    let mut qs = vec![0.0f32; group * nb];
    f32_to_q8_slice(q_grp, &mut qq, &mut qs);
    ATTN_SCORES.with(|cell| {
        let mut scores = cell.borrow_mut();
        scores.resize(group * seq_len, 0.0);
        let mut mx = [f32::NEG_INFINITY; 16];
        let mut mx_vec = if group > mx.len() {
            vec![f32::NEG_INFINITY; group]
        } else {
            Vec::new()
        };
        let mx_sl: &mut [f32] = if group <= mx.len() { &mut mx[..group] } else { &mut mx_vec };

        let mut idx = 0usize;
        for p_idx in p_start..=p_end {
            let page = page_table[p_idx] as usize;
            let s0 = if p_idx == p_start { t_start % PAGE } else { 0 };
            let s1 = if p_idx == p_end { (t_last % PAGE) + 1 } else { PAGE };
            let mut ko = layer_off + kv_index(page, 0, s0, kv_dim) + kvh * head_dim;
            for _ in s0..s1 {
                let kq = &kv_q[ko..ko + head_dim];
                let ks = &kv_s[ko / 32..ko / 32 + nb];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && group.is_multiple_of(4) {
                    let qqp = qq.as_ptr();
                    let qsp = qs.as_ptr();
                    let mut g = 0usize;
                    while g < group {
                        let dots = unsafe {
                            dot_q8_4q_q8k_avx2(
                                qqp.add(g * head_dim),
                                qsp.add(g * nb),
                                qqp.add((g + 1) * head_dim),
                                qsp.add((g + 1) * nb),
                                qqp.add((g + 2) * head_dim),
                                qsp.add((g + 2) * nb),
                                qqp.add((g + 3) * head_dim),
                                qsp.add((g + 3) * nb),
                                kq.as_ptr(),
                                ks.as_ptr(),
                                head_dim,
                            )
                        };
                        for k in 0..4 {
                            let mut s = dots[k] * scale;
                            if softcap > 0.0 {
                                s = softcap * (s / softcap).tanh();
                            }
                            scores[(g + k) * seq_len + idx] = s;
                            mx_sl[g + k] = mx_sl[g + k].max(s);
                        }
                        g += 4;
                    }
                    ko += kv_dim;
                    idx += 1;
                    continue;
                } else if use_avx2 && group == 2 {
                    let qqp = qq.as_ptr();
                    let qsp = qs.as_ptr();
                    let (d0, d1) =
                        unsafe { dot_q8_2q_q8k_avx2(qqp, qsp, qqp.add(head_dim), qsp.add(nb), kq.as_ptr(), ks.as_ptr(), head_dim) };
                    for (g, dot) in [(0, d0), (1, d1)] {
                        let mut s = dot * scale;
                        if softcap > 0.0 {
                            s = softcap * (s / softcap).tanh();
                        }
                        scores[g * seq_len + idx] = s;
                        mx_sl[g] = mx_sl[g].max(s);
                    }
                    ko += kv_dim;
                    idx += 1;
                    continue;
                }
                for g in 0..group {
                    #[cfg(target_arch = "x86_64")]
                    let dot = if use_avx2 {
                        unsafe {
                            dot_q8_1q_q8k_avx2(
                                qq.as_ptr().add(g * head_dim),
                                qs.as_ptr().add(g * nb),
                                kq.as_ptr(),
                                ks.as_ptr(),
                                head_dim,
                            )
                        }
                    } else {
                        let qqh = &qq[g * head_dim..(g + 1) * head_dim];
                        let qsh = &qs[g * nb..(g + 1) * nb];
                        let mut acc = 0.0f32;
                        for b in 0..nb {
                            let mut isum = 0i32;
                            for j in 0..32 {
                                isum += qqh[b * 32 + j] as i32 * kq[b * 32 + j] as i32;
                            }
                            acc += isum as f32 * qsh[b] * ks[b];
                        }
                        acc
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let dot = {
                        let qqh = &qq[g * head_dim..(g + 1) * head_dim];
                        let qsh = &qs[g * nb..(g + 1) * nb];
                        let mut acc = 0.0f32;
                        for b in 0..nb {
                            let mut isum = 0i32;
                            for j in 0..32 {
                                isum += qqh[b * 32 + j] as i32 * kq[b * 32 + j] as i32;
                            }
                            acc += isum as f32 * qsh[b] * ks[b];
                        }
                        acc
                    };
                    let mut s = dot * scale;
                    if softcap > 0.0 {
                        s = softcap * (s / softcap).tanh();
                    }
                    scores[g * seq_len + idx] = s;
                    mx_sl[g] = mx_sl[g].max(s);
                }
                ko += kv_dim;
                idx += 1;
            }
        }

        for g in 0..group {
            let mut m = mx_sl[g];
            let sk = sinks.map(|s| s[h0 + g]);
            if let Some(sv) = sk {
                m = m.max(sv);
            }
            let row = &mut scores[g * seq_len..(g + 1) * seq_len];
            softmax_row_inplace(row, m, sk, use_avx2);
        }

        out_grp.fill(0.0);
        let mut idx = 0usize;
        for p_idx in p_start..=p_end {
            let page = page_table[p_idx] as usize;
            let s0 = if p_idx == p_start { t_start % PAGE } else { 0 };
            let s1 = if p_idx == p_end { (t_last % PAGE) + 1 } else { PAGE };
            let mut vo = layer_off + kv_index(page, 1, s0, kv_dim) + kvh * head_dim;
            for _ in s0..s1 {
                let vq = &kv_q[vo..vo + head_dim];
                let vs = &kv_s[vo / 32..vo / 32 + nb];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && group.is_multiple_of(4) {
                    let op = out_grp.as_mut_ptr();
                    let mut g = 0usize;
                    while g < group {
                        let ws = [
                            scores[g * seq_len + idx],
                            scores[(g + 1) * seq_len + idx],
                            scores[(g + 2) * seq_len + idx],
                            scores[(g + 3) * seq_len + idx],
                        ];
                        unsafe {
                            axpy_f32_4q_q8v_avx2(
                                op.add(g * head_dim),
                                op.add((g + 1) * head_dim),
                                op.add((g + 2) * head_dim),
                                op.add((g + 3) * head_dim),
                                vq.as_ptr(),
                                vs.as_ptr(),
                                ws,
                                head_dim,
                            );
                        }
                        g += 4;
                    }
                    vo += kv_dim;
                    idx += 1;
                    continue;
                } else if use_avx2 && group == 2 {
                    let op = out_grp.as_mut_ptr();
                    unsafe {
                        axpy_f32_2q_q8v_avx2(
                            op,
                            op.add(head_dim),
                            vq.as_ptr(),
                            vs.as_ptr(),
                            scores[idx],
                            scores[seq_len + idx],
                            head_dim,
                        );
                    }
                    vo += kv_dim;
                    idx += 1;
                    continue;
                }
                for g in 0..group {
                    let oh = &mut out_grp[g * head_dim..(g + 1) * head_dim];
                    let w = scores[g * seq_len + idx];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { axpy_f32_1q_q8v_avx2(oh.as_mut_ptr(), vq.as_ptr(), vs.as_ptr(), w, head_dim) };
                        continue;
                    }
                    for b in 0..nb {
                        let ws = w * vs[b];
                        for j in 0..32 {
                            oh[b * 32 + j] += ws * vq[b * 32 + j] as f32;
                        }
                    }
                }
                vo += kv_dim;
                idx += 1;
            }
        }
    });
}

/// Paged GQA attention against a symmetric 32-block Q8_0 KV cache (AVX2 integer-dot K + dequant V).
/// Uses 1.125 bytes/element (43.75% less RAM and bandwidth than F16). `head_dim` must be a multiple of 32.
#[allow(clippy::too_many_arguments)]
pub fn attention_swa_cap_vis_sinks_q8(
    q: &[f32],
    kv_q: &[i8],
    kv_s: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
    sinks: Option<&[f32]>,
) {
    assert!(head_dim.is_multiple_of(32), "Q8 KV cache requires head_dim % 32 == 0");
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let t_start = if sliding_window > 0 && pos >= sliding_window {
        pos + 1 - sliding_window
    } else {
        0
    };
    let t_last = pos.max(vis_end.saturating_sub(1));
    let seq_len = t_last + 1 - t_start;
    let use_avx2 = kv_q8_fast_available();

    let grp_stride = group * head_dim;
    if n_kv_heads >= 4 && seq_len >= 128 && !crate::pool::in_parallel() {
        assert!(out.len() >= n_heads * head_dim);
        let out_ptr = SyncMutF32(out.as_mut_ptr());
        crate::pool::parallel_for(n_kv_heads, |kvh| {
            let h0 = kvh * group;
            let q_grp = &q[h0 * head_dim..(h0 + group) * head_dim];
            // SAFETY: Each `kvh` owns a strictly disjoint `grp_stride` slice of `out`.
            let out_grp = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(h0 * head_dim), grp_stride) };
            attention_kv_group_q8(
                q_grp, kv_q, kv_s, layer_off, page_table, out_grp, kvh, h0, group, kv_dim, head_dim, t_start, t_last, scale, softcap,
                sinks, use_avx2,
            );
        });
    } else {
        for kvh in 0..n_kv_heads {
            let h0 = kvh * group;
            let q_grp = &q[h0 * head_dim..(h0 + group) * head_dim];
            let out_grp = &mut out[h0 * head_dim..(h0 + group) * head_dim];
            attention_kv_group_q8(
                q_grp, kv_q, kv_s, layer_off, page_table, out_grp, kvh, h0, group, kv_dim, head_dim, t_start, t_last, scale, softcap,
                sinks, use_avx2,
            );
        }
    }
}

/// Fast f32 dot product (AVX2/FMA when available).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_f32_avx2(a, b) };
    }
    dot_f32_scalar(a, b)
}

/// Fast f32 axpy `dst += w * src` (AVX2/FMA when available).
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    if dst.len().min(src.len()) >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { axpy_f32_avx2(dst, src, w) };
        return;
    }
    axpy_f32_scalar(dst, src, w)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn axpy_f32_scalar(dst: &mut [f32], src: &[f32], w: f32) {
    for (o, &v) in dst.iter_mut().zip(src) {
        *o += w * v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        i += 16;
    }
    if i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut total = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i)));
        let d1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sp.add(i + 8)), _mm256_loadu_ps(dp.add(i + 8)));
        _mm256_storeu_ps(dp.add(i), d0);
        _mm256_storeu_ps(dp.add(i + 8), d1);
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i)));
        _mm256_storeu_ps(dp.add(i), d0);
        i += 8;
    }
    while i < n {
        *dp.add(i) += w * *sp.add(i);
        i += 1;
    }
}

pub fn rms_norm_heads(x: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = head_dim >= 16 && w.len() >= head_dim && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for h in 0..n_heads {
        let sl = &mut x[h * head_dim..(h + 1) * head_dim];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: feature-detected avx2+fma; raw pointers derived from `sl` avoid aliasing `&`/`&mut` references.
            unsafe {
                let p = sl.as_mut_ptr();
                rms_norm_raw_avx2(p as *const f32, w.as_ptr(), p, head_dim, eps);
            }
            continue;
        }
        let ss: f32 = sl.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let sc = 1.0 / (ss + eps).sqrt();
        for d in 0..head_dim {
            sl[d] = sl[d] * sc * w[d];
        }
    }
}

/// LFM2 ShortConv: bcx has [B (E), C (E), X (E)]; state has [E, d_conv] where d_conv = l_cache - 1;
/// conv_w has [E, l_cache] (ne[0] = l_cache contiguous per channel).
pub fn shortconv_step(bcx: &[f32], conv_w: &[f32], state: &mut [f32], out: &mut [f32], n_embd: usize, l_cache: usize) {
    if l_cache == 0 {
        out[..n_embd].fill(0.0);
        return;
    }
    let d_conv = l_cache - 1;
    let b = &bcx[0..n_embd];
    let c = &bcx[n_embd..2 * n_embd];
    let x = &bcx[2 * n_embd..3 * n_embd];
    for e in 0..n_embd {
        let bx_cur = b[e] * x[e];
        let w = &conv_w[e * l_cache..(e + 1) * l_cache];
        let mut acc = bx_cur * w[d_conv];
        if d_conv > 0 {
            let st = &mut state[e * d_conv..(e + 1) * d_conv];
            for t in 0..d_conv {
                acc += st[t] * w[t];
            }
            for t in 0..d_conv - 1 {
                st[t] = st[t + 1];
            }
            st[d_conv - 1] = bx_cur;
        }
        out[e] = c[e] * acc;
    }
}

/// Qwen3.5 SSM causal depthwise 1D conv + SiLU over `channels` channels, kernel size `k_conv` (4).
pub fn ssm_conv_silu(x: &[f32], conv_w: &[f32], state: &mut [f32], out: &mut [f32], channels: usize, k_conv: usize) {
    assert!(k_conv >= 2, "ssm_conv_silu needs k_conv >= 2");
    let d_conv = k_conv - 1;
    for ch in 0..channels {
        let st = &mut state[ch * d_conv..(ch + 1) * d_conv];
        let w = &conv_w[ch * k_conv..(ch + 1) * k_conv];
        let mut acc = 0f32;
        for t in 0..d_conv {
            acc += st[t] * w[t];
        }
        acc += x[ch] * w[d_conv];
        for t in 0..d_conv - 1 {
            st[t] = st[t + 1];
        }
        st[d_conv - 1] = x[ch];
        out[ch] = acc / (1.0 + (-acc).exp());
    }
}

/// One row of a Mamba2 scan: `state = state * decay + b * x`, returns `dot(state, c)`.
#[inline]
pub fn ssm_scan_row(state: &mut [f32], b: &[f32], c: &[f32], decay: f32, x: f32) -> f32 {
    let n = state.len();
    assert!(b.len() == n && c.len() == n);
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the features are there and the three slices have the same length.
        return unsafe { ssm_scan_row_avx2(state, b, c, decay, x) };
    }
    let mut sum = 0.0f32;
    for ((s, &b), &c) in state.iter_mut().zip(b).zip(c) {
        *s = *s * decay + b * x;
        sum += *s * c;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ssm_scan_row_avx2(state: &mut [f32], b: &[f32], c: &[f32], decay: f32, x: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = state.len();
    let (sp, bp, cp) = (state.as_mut_ptr(), b.as_ptr(), c.as_ptr());
    let (vd, vx) = (_mm256_set1_ps(decay), _mm256_set1_ps(x));
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), vd, _mm256_mul_ps(_mm256_loadu_ps(bp.add(i)), vx));
        _mm256_storeu_ps(sp.add(i), v);
        let a = &mut acc[i / 8 % 4];
        *a = _mm256_fmadd_ps(v, _mm256_loadu_ps(cp.add(i)), *a);
        i += 8;
    }
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<1>(t, t)));
    while i < n {
        let v = *sp.add(i) * decay + *bp.add(i) * x;
        *sp.add(i) = v;
        sum += v * *cp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn deltanet_row_avx2(row: &mut [f32], k_norm: &[f32], q_norm: &[f32], g: f32, v_j: f32, b: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let rp = row.as_mut_ptr();
    let kp = k_norm.as_ptr();
    let qp = q_norm.as_ptr();
    let vg = _mm256_set1_ps(g);
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let r0 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(i)), vg);
        let r1 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(i + 8)), vg);
        _mm256_storeu_ps(rp.add(i), r0);
        _mm256_storeu_ps(rp.add(i + 8), r1);
        s0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(kp.add(i)), s0);
        s1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(kp.add(i + 8)), s1);
        i += 16;
    }
    while i + 8 <= n {
        let r0 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(i)), vg);
        _mm256_storeu_ps(rp.add(i), r0);
        s0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(kp.add(i)), s0);
        i += 8;
    }
    let acc = _mm256_add_ps(s0, s1);
    let t = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    let mut sk = _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<1>(t, t)));
    while i < n {
        *rp.add(i) *= g;
        sk += *rp.add(i) * *kp.add(i);
        i += 1;
    }

    let dj = (v_j - sk) * b;
    let vdj = _mm256_set1_ps(dj);
    let mut o0 = _mm256_setzero_ps();
    let mut o1 = _mm256_setzero_ps();
    i = 0;
    while i + 16 <= n {
        let r0 = _mm256_fmadd_ps(_mm256_loadu_ps(kp.add(i)), vdj, _mm256_loadu_ps(rp.add(i)));
        let r1 = _mm256_fmadd_ps(_mm256_loadu_ps(kp.add(i + 8)), vdj, _mm256_loadu_ps(rp.add(i + 8)));
        _mm256_storeu_ps(rp.add(i), r0);
        _mm256_storeu_ps(rp.add(i + 8), r1);
        o0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(qp.add(i)), o0);
        o1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(qp.add(i + 8)), o1);
        i += 16;
    }
    while i + 8 <= n {
        let r0 = _mm256_fmadd_ps(_mm256_loadu_ps(kp.add(i)), vdj, _mm256_loadu_ps(rp.add(i)));
        _mm256_storeu_ps(rp.add(i), r0);
        o0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(qp.add(i)), o0);
        i += 8;
    }
    let acc = _mm256_add_ps(o0, o1);
    let t = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    let mut oj = _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<1>(t, t)));
    while i < n {
        *rp.add(i) += *kp.add(i) * dj;
        oj += *rp.add(i) * *qp.add(i);
        i += 1;
    }
    oj
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn deltanet_head_step(
    qh: &[f32],
    kh_v: &[f32],
    vh: &[f32],
    alpha_h: f32,
    beta_h: f32,
    dt_bias_h: f32,
    ssm_a_h: f32,
    sh: &mut [f32],
    oh: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    head_dim: usize,
    q_scale: f32,
    eps: f32,
    use_avx2: bool,
) {
    let q_inv = 1.0 / (dot_f32(qh, qh) + eps).sqrt() * q_scale;
    let k_inv = 1.0 / (dot_f32(kh_v, kh_v) + eps).sqrt();
    for i in 0..head_dim {
        q_norm[i] = qh[i] * q_inv;
        k_norm[i] = kh_v[i] * k_inv;
    }
    let ab = alpha_h + dt_bias_h;
    let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
    let g = (sp * ssm_a_h).exp();
    let b = 1.0 / (1.0 + (-beta_h).exp());

    for j in 0..head_dim {
        let row = &mut sh[j * head_dim..(j + 1) * head_dim];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            oh[j] = unsafe { deltanet_row_avx2(row, k_norm, q_norm, g, vh[j], b) };
            continue;
        }
        let mut sk = 0f32;
        for i in 0..head_dim {
            row[i] *= g;
            sk += row[i] * k_norm[i];
        }
        let dj = (vh[j] - sk) * b;
        let mut o_j = 0f32;
        for i in 0..head_dim {
            row[i] += k_norm[i] * dj;
            o_j += row[i] * q_norm[i];
        }
        oh[j] = o_j;
    }
}

/// Qwen3.5 Gated DeltaNet autoregressive step.
/// `qkv` = [Q (n_k_heads*dk), K (n_k_heads*dk), V (n_v_heads*dv)], dk == dv == head_dim.
/// `state` = [n_v_heads, dv, dk] (row j = v_dim, col i = k_dim).
#[allow(clippy::too_many_arguments)]
pub fn deltanet_step(
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let k_total = n_k_heads * head_dim;
    let q_all = &qkv[0..k_total];
    let k_all = &qkv[k_total..2 * k_total];
    let v_all = &qkv[2 * k_total..2 * k_total + n_v_heads * head_dim];
    let q_scale = 1.0 / (head_dim as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = head_dim >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    if n_v_heads >= 8 && head_dim >= 64 && !crate::pool::in_parallel() {
        assert!(state.len() >= n_v_heads * head_dim * head_dim && out.len() >= n_v_heads * head_dim);
        let state_ptr = SyncMutF32(state.as_mut_ptr());
        let out_ptr = SyncMutF32(out.as_mut_ptr());
        let st_stride = head_dim * head_dim;
        crate::pool::parallel_for(n_v_heads, |h| {
            // SAFETY: Each head `h` owns disjoint slices in `state` and `out`.
            let sh = unsafe { std::slice::from_raw_parts_mut(state_ptr.ptr().add(h * st_stride), st_stride) };
            let oh = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(h * head_dim), head_dim) };
            let mut q_stack = [0f32; 256];
            let mut k_stack = [0f32; 256];
            let mut q_heap = Vec::new();
            let mut k_heap = Vec::new();
            let (q_norm, k_norm): (&mut [f32], &mut [f32]) = if head_dim <= 256 {
                (&mut q_stack[..head_dim], &mut k_stack[..head_dim])
            } else {
                q_heap.resize(head_dim, 0.0);
                k_heap.resize(head_dim, 0.0);
                (&mut q_heap, &mut k_heap)
            };
            let kh = h % n_k_heads;
            deltanet_head_step(
                &q_all[kh * head_dim..(kh + 1) * head_dim],
                &k_all[kh * head_dim..(kh + 1) * head_dim],
                &v_all[h * head_dim..(h + 1) * head_dim],
                alpha[h],
                beta[h],
                dt_bias[h],
                ssm_a[h],
                sh,
                oh,
                q_norm,
                k_norm,
                head_dim,
                q_scale,
                eps,
                use_avx2,
            );
        });
        return;
    }

    let mut q_stack = [0f32; 256];
    let mut k_stack = [0f32; 256];
    let mut q_heap = Vec::new();
    let mut k_heap = Vec::new();
    let (q_norm, k_norm): (&mut [f32], &mut [f32]) = if head_dim <= 256 {
        (&mut q_stack[..head_dim], &mut k_stack[..head_dim])
    } else {
        q_heap.resize(head_dim, 0.0);
        k_heap.resize(head_dim, 0.0);
        (&mut q_heap, &mut k_heap)
    };
    for h in 0..n_v_heads {
        let kh = h % n_k_heads;
        deltanet_head_step(
            &q_all[kh * head_dim..(kh + 1) * head_dim],
            &k_all[kh * head_dim..(kh + 1) * head_dim],
            &v_all[h * head_dim..(h + 1) * head_dim],
            alpha[h],
            beta[h],
            dt_bias[h],
            ssm_a[h],
            &mut state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim],
            &mut out[h * head_dim..(h + 1) * head_dim],
            q_norm,
            k_norm,
            head_dim,
            q_scale,
            eps,
            use_avx2,
        );
    }
}

#[derive(Copy, Clone)]
struct SyncMutF32(*mut f32);
impl SyncMutF32 {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: Used only when parallel tasks write to strictly disjoint head slices `out[t * v_dim + h * head_dim ..]`.
unsafe impl Sync for SyncMutF32 {}
unsafe impl Send for SyncMutF32 {}

/// Batched Qwen3.5 DeltaNet prefill over `n` tokens: runs `ssm_conv_silu`, head-parallel L2-resident
/// DeltaNet recurrence (keeping each head's `head_dim x head_dim` state hot in L2 across all `n` tokens),
/// and `gated_rms_norm_heads`. Bit-identical to calling the three ops sequentially per token.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_batch(
    qkv_raw: &[f32],
    z: &[f32],
    alpha: &[f32],
    beta: &[f32],
    conv_w: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    ssm_norm: &[f32],
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    n: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    k_conv: usize,
    eps: f32,
) {
    assert!(k_conv >= 2);
    if n == 0 {
        return;
    }
    let conv_ch = (2 * n_k_heads + n_v_heads) * head_dim;
    let v_dim = n_v_heads * head_dim;
    let k_total = n_k_heads * head_dim;
    let d_conv = k_conv - 1;
    assert!(
        qkv_raw.len() >= n * conv_ch
            && z.len() >= n * v_dim
            && alpha.len() >= n * n_v_heads
            && beta.len() >= n * n_v_heads
            && out.len() >= n * v_dim
    );

    // 1. Causal depthwise conv1d + SiLU over `n` tokens (channel-parallel across chunks).
    assert!(conv_state.len() >= conv_ch * d_conv && ssm_state.len() >= n_v_heads * head_dim * head_dim);
    let mut qkv_conv = vec![0.0f32; n * conv_ch];
    let qkv_conv_ptr = SyncMutF32(qkv_conv.as_mut_ptr());
    let conv_st_ptr = SyncMutF32(conv_state.as_mut_ptr());
    let ch_chunk = 256usize;
    let n_ch_chunks = conv_ch.div_ceil(ch_chunk);
    crate::pool::parallel_for(n_ch_chunks, |ci| {
        let ch0 = ci * ch_chunk;
        let ch_len = (conv_ch - ch0).min(ch_chunk);
        // SAFETY: Each chunk `ch0..ch0+ch_len` owns disjoint channel slices in `conv_state` and `qkv_conv`.
        let st_chunk = unsafe { std::slice::from_raw_parts_mut(conv_st_ptr.ptr().add(ch0 * d_conv), ch_len * d_conv) };
        for local in 0..ch_len {
            let ch = ch0 + local;
            let st = &mut st_chunk[local * d_conv..(local + 1) * d_conv];
            let w = &conv_w[ch * k_conv..(ch + 1) * k_conv];
            for t in 0..n {
                let x = qkv_raw[t * conv_ch + ch];
                let mut acc = 0.0f32;
                for d in 0..d_conv {
                    acc += st[d] * w[d];
                }
                acc += x * w[d_conv];
                for d in 0..d_conv - 1 {
                    st[d] = st[d + 1];
                }
                st[d_conv - 1] = x;
                unsafe {
                    *qkv_conv_ptr.ptr().add(t * conv_ch + ch) = acc / (1.0 + (-acc).exp());
                }
            }
        }
    });

    // 2. Head-parallel DeltaNet recurrence + gated RMSNorm: each head's state stays in L2 across all `n` tokens.
    let q_scale = 1.0 / (head_dim as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = head_dim >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    let out_ptr = SyncMutF32(out.as_mut_ptr());
    let ssm_st_ptr = SyncMutF32(ssm_state.as_mut_ptr());
    let st_stride = head_dim * head_dim;

    crate::pool::parallel_for(n_v_heads, |h| {
        // SAFETY: Each head `h` owns disjoint slices of `ssm_state` and `out[t * v_dim + h * head_dim ..]`.
        let sh = unsafe { std::slice::from_raw_parts_mut(ssm_st_ptr.ptr().add(h * st_stride), st_stride) };
        let mut q_stack = [0f32; 256];
        let mut k_stack = [0f32; 256];
        let mut dn_stack = [0f32; 256];
        let mut q_heap = Vec::new();
        let mut k_heap = Vec::new();
        let mut dn_heap = Vec::new();
        let (q_norm, k_norm, dn_out): (&mut [f32], &mut [f32], &mut [f32]) = if head_dim <= 256 {
            (&mut q_stack[..head_dim], &mut k_stack[..head_dim], &mut dn_stack[..head_dim])
        } else {
            q_heap.resize(head_dim, 0.0);
            k_heap.resize(head_dim, 0.0);
            dn_heap.resize(head_dim, 0.0);
            (&mut q_heap, &mut k_heap, &mut dn_heap)
        };
        let kh = h % n_k_heads;
        let q_off = kh * head_dim;
        let k_off = k_total + kh * head_dim;
        let v_off = 2 * k_total + h * head_dim;
        let dt_b = dt_bias[h];
        let sa = ssm_a[h];
        for t in 0..n {
            let tc = t * conv_ch;
            deltanet_head_step(
                &qkv_conv[tc + q_off..tc + q_off + head_dim],
                &qkv_conv[tc + k_off..tc + k_off + head_dim],
                &qkv_conv[tc + v_off..tc + v_off + head_dim],
                alpha[t * n_v_heads + h],
                beta[t * n_v_heads + h],
                dt_b,
                sa,
                sh,
                dn_out,
                q_norm,
                k_norm,
                head_dim,
                q_scale,
                eps,
                use_avx2,
            );
            let base = t * v_dim + h * head_dim;
            let z_h = &z[base..base + head_dim];
            let ss: f32 = dn_out.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
            let sc = 1.0 / (ss + eps).sqrt();
            unsafe {
                let dst = out_ptr.ptr().add(base);
                for d in 0..head_dim {
                    let zv = z_h[d];
                    let silu = zv / (1.0 + (-zv).exp());
                    *dst.add(d) = dn_out[d] * sc * ssm_norm[d] * silu;
                }
            }
        }
    });
}

pub fn gated_rms_norm_heads(x: &[f32], w: &[f32], z: &[f32], out: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let base = h * head_dim;
        let ss: f32 = x[base..base + head_dim].iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let sc = 1.0 / (ss + eps).sqrt();
        for d in 0..head_dim {
            let zv = z[base + d];
            let silu = zv / (1.0 + (-zv).exp());
            out[base + d] = x[base + d] * sc * w[d] * silu;
        }
    }
}

pub fn mul_head_sigmoid_inplace(x: &mut [f32], gate: &[f32], n_heads: usize, head_dim: usize) {
    for h in 0..n_heads {
        let s = 1.0 / (1.0 + (-gate[h]).exp());
        for d in 0..head_dim {
            x[h * head_dim + d] *= s;
        }
    }
}

pub fn mul_sigmoid_inplace(x: &mut [f32], gate: &[f32]) {
    for (a, &g) in x.iter_mut().zip(gate) {
        *a *= 1.0 / (1.0 + (-g).exp());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn imrope_with_equal_positions_is_plain_neox_rope() {
        let (heads, hd) = (2usize, 128usize);
        let v: Vec<f32> = (0..heads * hd).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let (mut a, mut b) = (v.clone(), v.clone());
        rope_ext(&mut a, None, heads, hd, hd, 1234, 5e6, 1);
        rope_imrope(&mut b, heads, hd, hd, [1234; 4], [24, 20, 20, 0], 5e6);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6);
        }
        // An image token (e = 0) leaves the last interleaved pairs unrotated, and h/w differ from t.
        let mut c = v.clone();
        rope_imrope(&mut c, heads, hd, hd, [10, 13, 17, 0], [24, 20, 20, 0], 5e6);
        // In order: pair 15 still turns with t, 16 with h, 40 with w.
        let (mut d, mut e) = (a.clone(), a.clone());
        rope_sections(&mut d, heads, hd, hd, [7; 4], [16, 24, 24, 0], true, 1e6);
        rope_sections(&mut e, heads, hd, hd, [7, 8, 9, 0], [16, 24, 24, 0], true, 1e6);
        assert_eq!(d[..16], e[..16]);
        assert_ne!(d[16], e[16]);
        let mut f = a.clone();
        rope_sections(&mut f, heads, hd, hd, [0, 0, 9, 0], [16, 24, 24, 0], true, 1e6);
        assert_eq!(e[40..64], f[40..64]);
        assert!(c.iter().zip(&v).any(|(x, y)| (x - y).abs() > 1e-3));
        assert_eq!(c[61], v[61]); // pair 61 uses e = 0
    }

    use super::*;
    #[test]
    fn rms_norm_unit() {
        let x = [3.0f32, 4.0];
        let mut o = [0.0; 2];
        rms_norm(&x, &[1.0, 1.0], &mut o, 0.0);
        let r = (12.5f32).sqrt();
        assert!((o[0] - 3.0 / r).abs() < 1e-6 && (o[1] - 4.0 / r).abs() < 1e-6);
    }
    #[test]
    fn rope_pos0_identity_and_norm_preserved() {
        let mut v: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.5).collect();
        let orig = v.clone();
        rope(&mut v, 2, 8, 8, 0, 10000.0, 0);
        assert_eq!(v, orig);
        rope(&mut v, 2, 8, 6, 5, 10000.0, 1);
        let n0: f32 = orig.iter().map(|a| a * a).sum();
        let n1: f32 = v.iter().map(|a| a * a).sum();
        assert!((n0 - n1).abs() < 1e-4);
        assert_eq!(v[6], orig[6]); // dims beyond n_rot untouched
    }
    #[test]
    fn attention_gqa_multipage_matches_scalar_reference() {
        let hd = 64usize;
        for (nh, nkv) in [(4usize, 4usize), (8, 4), (16, 4)] {
            let kv_dim = nkv * hd;
            let pos = 43usize;
            let n_pages = (pos + 1).div_ceil(PAGE);
            let kv: Vec<f32> = (0..n_pages * 2 * PAGE * kv_dim)
                .map(|i| ((i.wrapping_mul(2654435761) >> 20) as f32 - 2048.0) * 1e-4)
                .collect();
            let pt: Vec<u32> = (0..n_pages as u32).rev().collect();
            let q: Vec<f32> = (0..nh * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let sinks: Vec<f32> = (0..nh).map(|h| (h as f32) * 0.1 - 0.3).collect();
            let mut got = vec![0.0f32; nh * hd];
            attention_swa_cap_vis_sinks(&q, &kv, 0, &pt, &mut got, nh, nkv, hd, pos, 0, 25, 30.0, Some(&sinks));

            // Reference scalar calculation
            let group = nh / nkv;
            let scale = 1.0 / (hd as f32).sqrt();
            let t_start = pos + 1 - 25;
            let mut want = vec![0.0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / group;
                let qh = &q[h * hd..(h + 1) * hd];
                let mut scores = vec![0.0f32; pos + 1];
                let mut mx = sinks[h];
                for t in t_start..=pos {
                    let p = pt[t / PAGE] as usize;
                    let o = kv_index(p, 0, t % PAGE, kv_dim) + kvh * hd;
                    let dot: f32 = qh.iter().zip(&kv[o..o + hd]).map(|(a, b)| a * b).sum();
                    let s = 30.0 * (dot * scale / 30.0).tanh();
                    scores[t] = s;
                    mx = mx.max(s);
                }
                let mut sum = (sinks[h] - mx).exp();
                for s in &mut scores[t_start..=pos] {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let oh = &mut want[h * hd..(h + 1) * hd];
                for t in t_start..=pos {
                    let p = pt[t / PAGE] as usize;
                    let o = kv_index(p, 1, t % PAGE, kv_dim) + kvh * hd;
                    let w = scores[t] / sum;
                    for d in 0..hd {
                        oh[d] += w * kv[o + d];
                    }
                }
            }
            for i in 0..got.len() {
                let tol = 1e-5 * (1.0 + want[i].abs());
                assert!(
                    (got[i] - want[i]).abs() < tol,
                    "nh={nh} nkv={nkv} idx={i}: got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn deltanet_batch_is_bit_identical_to_sequential() {
        let (n, nk, nv, hd, kc) = (12usize, 4usize, 8usize, 32usize, 4usize);
        let conv_ch = (2 * nk + nv) * hd;
        let v_dim = nv * hd;
        let gen = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(2654435761) ^ seed) % 199) as f32 - 99.0) * 0.01)
                .collect()
        };
        let qkv_raw = gen(n * conv_ch, 1);
        let z = gen(n * v_dim, 2);
        let alpha = gen(n * nv, 3);
        let beta = gen(n * nv, 4);
        let conv_w = gen(conv_ch * kc, 5);
        let dt_bias = gen(nv, 6);
        let ssm_a: Vec<f32> = (0..nv).map(|i| -0.1 - 0.05 * i as f32).collect();
        let ssm_norm = gen(hd, 7);

        let mut c_st1 = vec![0.0f32; conv_ch * (kc - 1)];
        let mut s_st1 = vec![0.0f32; nv * hd * hd];
        let mut out1 = vec![0.0f32; n * v_dim];
        let mut qkv_c = vec![0.0f32; conv_ch];
        let mut dn_o = vec![0.0f32; v_dim];
        for t in 0..n {
            ssm_conv_silu(
                &qkv_raw[t * conv_ch..(t + 1) * conv_ch],
                &conv_w,
                &mut c_st1,
                &mut qkv_c,
                conv_ch,
                kc,
            );
            deltanet_step(
                &qkv_c,
                &alpha[t * nv..(t + 1) * nv],
                &beta[t * nv..(t + 1) * nv],
                &dt_bias,
                &ssm_a,
                &mut s_st1,
                &mut dn_o,
                nk,
                nv,
                hd,
                1e-6,
            );
            gated_rms_norm_heads(
                &dn_o,
                &ssm_norm,
                &z[t * v_dim..(t + 1) * v_dim],
                &mut out1[t * v_dim..(t + 1) * v_dim],
                nv,
                hd,
                1e-6,
            );
        }

        let mut c_st2 = vec![0.0f32; conv_ch * (kc - 1)];
        let mut s_st2 = vec![0.0f32; nv * hd * hd];
        let mut out2 = vec![0.0f32; n * v_dim];
        deltanet_batch(
            &qkv_raw, &z, &alpha, &beta, &conv_w, &dt_bias, &ssm_a, &ssm_norm, &mut c_st2, &mut s_st2, &mut out2, n, nk, nv, hd, kc, 1e-6,
        );
        assert_eq!(out1, out2);
        assert_eq!(c_st1, c_st2);
        assert_eq!(s_st1, s_st2);
    }

    #[test]
    fn attention_single_key_returns_value() {
        let (nh, nkv, hd) = (4, 2, 4);
        let kv_dim = nkv * hd;
        let mut kv = vec![0f32; 2 * 2 * PAGE * kv_dim * 3];
        let k: Vec<f32> = (0..kv_dim).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| 10.0 + i as f32).collect();
        let pt = [2u32];
        kv_write(&k, &v, &mut kv, 0, &pt, 0, kv_dim);
        let q = vec![1.0f32; nh * hd];
        let mut out = vec![0f32; nh * hd];
        attention(&q, &kv, 0, &pt, &mut out, nh, nkv, hd, 0);
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            for d in 0..hd {
                assert!((out[h * hd + d] - v[kvh * hd + d]).abs() < 1e-6);
            }
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn rope_ext_bench() {
        let (nh, hd, n_rot) = (32usize, 128usize, 128usize);
        let mut v: Vec<f32> = (0..nh * hd).map(|i| (i as f32) * 0.001 - 1.0).collect();
        let iters = 100_000usize;
        let t0 = std::time::Instant::now();
        for pos in 0..iters {
            rope(&mut v, nh, hd, n_rot, pos & 4095, 1_000_000.0, 1);
        }
        std::hint::black_box(&v);
        let dt = t0.elapsed();
        println!(
            "rope_ext (32x128, {iters} iters): {:.3} us/call",
            dt.as_secs_f64() * 1e6 / iters as f64
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn attention_cpu_bench() {
        let (nh, nkv, hd, pos) = (32usize, 8usize, 128usize, 1023usize);
        let kv_dim = nkv * hd;
        let n_pages = (pos + 1).div_ceil(PAGE);
        let kv: Vec<f32> = (0..n_pages * 2 * PAGE * kv_dim)
            .map(|i| ((i.wrapping_mul(2654435761) >> 20) as f32 - 2048.0) * 1e-4)
            .collect();
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let q: Vec<f32> = (0..nh * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let mut out = vec![0.0f32; nh * hd];
        let iters = 200;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            attention(&q, &kv, 0, &pt, &mut out, nh, nkv, hd, pos);
            std::hint::black_box(&out);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("cpu attention (32q/8kv, hd=128, pos=1023): {ms:.3} ms/call");
    }

    #[test]
    fn attention_f16_kv_matches_f32_reference() {
        for &(nh, nkv, hd, pos) in &[
            (16usize, 8usize, 128usize, 45usize),
            (32, 8, 128, 37),
            (16, 2, 64, 51),
            (4, 4, 24, 19),
        ] {
            let kv_dim = nkv * hd;
            let n_pages = (pos + 1).div_ceil(PAGE);
            let pt: Vec<u32> = (0..n_pages as u32).rev().collect();
            let mut kv_f32 = vec![0.0f32; n_pages * 2 * PAGE * kv_dim];
            let mut kv_f16 = vec![0u16; n_pages * 2 * PAGE * kv_dim];
            for t in 0..=pos {
                let k: Vec<f32> = (0..kv_dim).map(|i| (((t * 131 + i * 37) % 101) as f32 - 50.0) * 0.03).collect();
                let v: Vec<f32> = (0..kv_dim).map(|i| (((t * 97 + i * 53) % 103) as f32 - 51.0) * 0.03).collect();
                kv_write(&k, &v, &mut kv_f32, 0, &pt, t, kv_dim);
                kv_write_f16(&k, &v, &mut kv_f16, 0, &pt, t, kv_dim);
            }
            let q: Vec<f32> = (0..nh * hd).map(|i| ((i * 29 % 89) as f32 - 44.0) * 0.04).collect();
            let sinks: Vec<f32> = (0..nh).map(|h| (h as f32) * 0.1 - 0.5).collect();
            let mut want = vec![0.0f32; nh * hd];
            let mut got = vec![0.0f32; nh * hd];
            attention_swa_cap_vis_sinks(&q, &kv_f32, 0, &pt, &mut want, nh, nkv, hd, pos, 0, 25, 30.0, Some(&sinks));
            attention_swa_cap_vis_sinks_f16(&q, &kv_f16, 0, &pt, &mut got, nh, nkv, hd, pos, 0, 25, 30.0, Some(&sinks));
            let mut max_err = 0.0f32;
            for (&a, &b) in want.iter().zip(&got) {
                max_err = max_err.max((a - b).abs());
            }
            assert!(max_err < 2e-3, "f16 kv attn mismatch ({nh}q/{nkv}kv hd={hd}): max_err={max_err}");
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn attention_cpu_f16_bench() {
        let (nh, nkv, hd, pos) = (32usize, 8usize, 128usize, 1023usize);
        let kv_dim = nkv * hd;
        let n_pages = (pos + 1).div_ceil(PAGE);
        let kv_f32: Vec<f32> = (0..n_pages * 2 * PAGE * kv_dim)
            .map(|i| ((i.wrapping_mul(2654435761) >> 20) as f32 - 2048.0) * 1e-4)
            .collect();
        let mut kv_f16 = vec![0u16; kv_f32.len()];
        f32_to_f16_slice(&kv_f32, &mut kv_f16);
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let q: Vec<f32> = (0..nh * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let mut out = vec![0.0f32; nh * hd];
        let iters = 200;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            attention_swa_cap_vis_sinks(&q, &kv_f32, 0, &pt, &mut out, nh, nkv, hd, pos, 0, 0, 0.0, None);
            std::hint::black_box(&out);
        }
        let ms32 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            attention_swa_cap_vis_sinks_f16(&q, &kv_f16, 0, &pt, &mut out, nh, nkv, hd, pos, 0, 0, 0.0, None);
            std::hint::black_box(&out);
        }
        let ms16 = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!(
            "cpu attention (32q/8kv, hd=128, pos=1023): f32={ms32:.3} ms/call, f16={ms16:.3} ms/call ({:.2}x)",
            ms32 / ms16
        );
    }

    #[test]
    fn avx2_swiglu_and_softmax_match_scalar() {
        let n = 1029usize;
        let gate: Vec<f32> = (0..n)
            .map(|i| match i {
                0 => 0.0,
                1 => -100.0,
                2 => -87.3,
                3 => 80.0,
                _ => ((i as f32 * 0.137) % 30.0) - 15.0,
            })
            .collect();
        let up: Vec<f32> = (0..n).map(|i| ((i * 31 % 97) as f32 - 48.0) * 0.05).collect();
        let mut got = vec![0.0f32; n];
        swiglu(&gate, &up, &mut got);
        for i in 0..n {
            let want = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            let err = (got[i] - want).abs();
            let tol = 2e-6 * (1.0 + want.abs());
            assert!(err <= tol, "swiglu[{i}] g={}: got={} want={} err={err}", gate[i], got[i], want);
        }
        let mut row: Vec<f32> = (0..517).map(|i| ((i * 73 % 211) as f32 - 105.0) * 0.1).collect();
        let mut row_ref = row.clone();
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        softmax_row_inplace(&mut row, mx, Some(0.5), true);
        softmax_row_inplace(&mut row_ref, mx, Some(0.5), false);
        for i in 0..row.len() {
            assert!(
                (row[i] - row_ref[i]).abs() < 2e-6,
                "softmax[{i}]: got={} want={}",
                row[i],
                row_ref[i]
            );
        }
    }

    #[test]
    fn q8_kv_attention_matches_f32() {
        for &(nh, nkv, hd) in &[(32, 8, 128), (16, 8, 128), (8, 4, 256), (4, 4, 64)] {
            let pos = 191usize;
            let n_pages = (pos + 1).div_ceil(PAGE);
            let kv_dim = nkv * hd;
            let total = n_pages * 2 * PAGE * kv_dim;
            let mut kv_f32 = vec![0.0f32; total];
            let mut kv_q = vec![0i8; total];
            let mut kv_s = vec![0.0f32; total / 32];
            let pt: Vec<u32> = (0..n_pages as u32).collect();
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = || -> f32 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((rng >> 33) as i32 as f32) / (i32::MAX as f32) * 2.0 - 1.0
            };
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            for p in 0..=pos {
                for x in &mut k {
                    *x = next();
                }
                for x in &mut v {
                    *x = next();
                }
                kv_write(&k, &v, &mut kv_f32, 0, &pt, p, kv_dim);
                kv_write_q8(&k, &v, &mut kv_q, &mut kv_s, 0, &pt, p, kv_dim);
            }
            let q: Vec<f32> = (0..nh * hd).map(|_| next()).collect();
            let mut out_f32 = vec![0.0f32; nh * hd];
            let mut out_q8 = vec![0.0f32; nh * hd];
            attention_swa_cap_vis_sinks(&q, &kv_f32, 0, &pt, &mut out_f32, nh, nkv, hd, pos, 0, 0, 0.0, None);
            attention_swa_cap_vis_sinks_q8(&q, &kv_q, &kv_s, 0, &pt, &mut out_q8, nh, nkv, hd, pos, 0, 0, 0.0, None);
            let dot: f64 = out_f32.iter().zip(&out_q8).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = out_f32.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = out_q8.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb);
            assert!(cos > 0.9995, "nh={nh} nkv={nkv} hd={hd}: cosine={cos}");
        }
    }

    #[test]
    fn ssm_scan_row_matches_the_plain_loop() {
        for n in [3usize, 16, 37, 128] {
            let v = |m: usize| -> Vec<f32> { (0..n).map(|i| ((i * m % 97) as f32 - 48.0) * 0.02).collect() };
            let (mut state, b, c) = (v(31), v(17), v(53));
            let mut want = state.clone();
            let mut sum = 0.0f32;
            for i in 0..n {
                want[i] = want[i] * 0.9 + b[i] * 0.3;
                sum += want[i] * c[i];
            }
            let got = ssm_scan_row(&mut state, &b, &c, 0.9, 0.3);
            assert!((got - sum).abs() < 1e-4, "n={n}: {got} != {sum}");
            assert!(state.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "state, n={n}");
        }
    }
}
