//! Transformer elementwise ops and paged GQA attention on the CPU.
use rayon::prelude::*;
pub const PAGE: usize = 16;

pub fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len();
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

pub fn add(a: &mut [f32], b: &[f32]) {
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

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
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
        let p = if sector % 3 == 1 && sector < 3 * sections[1] {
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
    let mut scores = vec![0f32; t_last + 1];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for h in 0..n_heads {
        let kvh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut mx = f32::NEG_INFINITY;
        for t in t_start..=t_last {
            let page = page_table[t / PAGE] as usize;
            let o = layer_off + kv_index(page, 0, t % PAGE, kv_dim) + kvh * head_dim;
            let kk = &kv[o..o + head_dim];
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
            scores[t] = s;
            mx = mx.max(s);
        }
        if let Some(sk) = sinks {
            mx = mx.max(sk[h]);
        }
        let mut sum = 0f32;
        for s in scores[t_start..=t_last].iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        if let Some(sk) = sinks {
            sum += (sk[h] - mx).exp();
        }
        let inv_sum = 1.0 / sum;
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in t_start..=t_last {
            let page = page_table[t / PAGE] as usize;
            let o = layer_off + kv_index(page, 1, t % PAGE, kv_dim) + kvh * head_dim;
            let w = scores[t] * inv_sum;
            let vv = &kv[o..o + head_dim];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { axpy_f32_avx2(oh, vv, w) };
                continue;
            }
            axpy_f32_scalar(oh, vv, w);
        }
    }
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
    for h in 0..n_heads {
        let sl = &mut x[h * head_dim..(h + 1) * head_dim];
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

/// Qwen3.5 Gated DeltaNet autoregressive step.
/// `qkv` = [Q (n_k_heads*dk), K (n_k_heads*dk), V (n_v_heads*dv)], dk == dv == head_dim.
/// `state` = [n_v_heads, dv, dk] (row j = v_dim, col i = k_dim).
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

    let hd2 = head_dim * head_dim;
    // v-heads are independent; split the 2 MiB state across cores (16 heads in the model).
    state
        .par_chunks_mut(hd2)
        .zip(out.par_chunks_mut(head_dim))
        .enumerate()
        .for_each(|(h, (sh, oh))| {
            if h >= n_v_heads {
                return;
            }
            let kh = h % n_k_heads;
            let qh = &q_all[kh * head_dim..(kh + 1) * head_dim];
            let kh_v = &k_all[kh * head_dim..(kh + 1) * head_dim];
            let q_inv = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt() * q_scale;
            let k_inv = 1.0 / (kh_v.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let mut q_norm = [0f32; 256];
            let mut k_norm = [0f32; 256];
            let (q_norm, k_norm) = (&mut q_norm[..head_dim], &mut k_norm[..head_dim]);
            for i in 0..head_dim {
                q_norm[i] = qh[i] * q_inv;
                k_norm[i] = kh_v[i] * k_inv;
            }
            let ab = alpha[h] + dt_bias[h];
            let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
            let g = (sp * ssm_a[h]).exp();
            let b = 1.0 / (1.0 + (-beta[h]).exp());
            let vh = &v_all[h * head_dim..(h + 1) * head_dim];
            for j in 0..head_dim {
                let row = &mut sh[j * head_dim..(j + 1) * head_dim];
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
}
