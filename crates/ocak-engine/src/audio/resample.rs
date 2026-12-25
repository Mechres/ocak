//! Band-limited resampling to 16 kHz.

use rayon::prelude::*;

/// Modified Bessel function of the first kind, order 0 (power series).
#[inline]
fn bessel_i0(v: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0f64, 1.0f64, 1.0f64);
    while term > 1e-12 * sum {
        term *= (v / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Evaluates the Kaiser-windowed sinc kernel at offset `d` (in input samples).
#[inline]
fn kaiser_sinc(d: f64, fc: f64, half: f64, beta: f64, inv_norm: f64) -> f64 {
    if d.abs() > half {
        return 0.0;
    }
    let a = 2.0 * fc * d;
    let sinc = if a.abs() < 1e-9 {
        1.0
    } else {
        (std::f64::consts::PI * a).sin() / (std::f64::consts::PI * a)
    };
    let r = d / half;
    let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) * inv_norm;
    2.0 * fc * sinc * w
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn dot_lerp_f32_scalar(x: &[f32], w0: &[f32], w1: &[f32], alpha: f32) -> f32 {
    let (mut acc0, mut acc1) = (0f32, 0f32);
    for i in 0..x.len() {
        let xv = x[i];
        acc0 += xv * w0[i];
        acc1 += xv * w1[i];
    }
    acc0 + alpha * (acc1 - acc0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        v0 = _mm256_fmadd_ps(a0, b0, v0);
        v1 = _mm256_fmadd_ps(a1, b1, v1);
        i += 16;
    }
    v0 = _mm256_add_ps(v0, v1);
    if i + 8 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        v0 = _mm256_fmadd_ps(a0, b0, v0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(v0, 1);
    let lo = _mm256_castps256_ps128(v0);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_lerp_f32_avx2(x: &[f32], w0: &[f32], w1: &[f32], alpha: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len().min(w0.len()).min(w1.len());
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(w0.as_ptr().add(i));
        let b1 = _mm256_loadu_ps(w1.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(xv, b0, acc0);
        acc1 = _mm256_fmadd_ps(xv, b1, acc1);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
    };
    let mut s0 = hsum(acc0);
    let mut s1 = hsum(acc1);
    while i < n {
        let xv = *x.get_unchecked(i);
        s0 += xv * *w0.get_unchecked(i);
        s1 += xv * *w1.get_unchecked(i);
        i += 1;
    }
    s0 + alpha * (s1 - s0)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller checked `avx2` + `fma` CPU features.
        return unsafe { dot_f32_avx2(a, b) };
    }
    let _ = use_avx2;
    dot_f32_scalar(a, b)
}

#[inline]
fn dot_lerp_f32(x: &[f32], w0: &[f32], w1: &[f32], alpha: f32, use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller checked `avx2` + `fma` CPU features.
        return unsafe { dot_lerp_f32_avx2(x, w0, w1, alpha) };
    }
    let _ = use_avx2;
    dot_lerp_f32_scalar(x, w0, w1, alpha)
}

/// Direct reference Kaiser-windowed sinc resampler (used for tiny clips and accuracy tests).
fn resample_direct(x: &[f32], ratio: f64, out_len: usize) -> Vec<f32> {
    const ZERO_CROSSINGS: f64 = 32.0;
    const BETA: f64 = 8.0;
    let fc = 0.5 * (1.0f64).min(1.0 / ratio) * 0.99;
    let half = ZERO_CROSSINGS / (2.0 * fc);
    let inv_norm = 1.0 / bessel_i0(BETA);
    let n = x.len() as isize;
    (0..out_len)
        .into_par_iter()
        .map(|i| {
            let t = i as f64 * ratio;
            let lo = (t - half).ceil() as isize;
            let hi = (t + half).floor() as isize;
            let mut acc = 0f64;
            for k in lo.max(0)..=hi.min(n - 1) {
                acc += x[k as usize] as f64 * kaiser_sinc(t - k as f64, fc, half, BETA, inv_norm);
            }
            acc as f32
        })
        .collect()
}

/// Band-limited resampling: each output sample is a Kaiser-windowed sinc sum of the input (32 zero crossings per
/// side), low-passed at 99% of the lower Nyquist frequency so content above 8 kHz cannot alias into speech.
/// `ratio` is input samples per output sample. Measured on a 16 kHz clip taken to 44.1 kHz (float) and back, Gemma 4
/// E4B audio embeddings against the original: linear interpolation (the old method) and a 95% cutoff left 86-87 of
/// 275 tokens below cosine 0.99 (the encoder reads the 7.6-8 kHz band of quiet passages), this 8 (llama.cpp's
/// miniaudio resampler: 11).
///
/// Uses a single-phase kernel for integer ratios (e.g. 48 kHz -> 16 kHz) and a 512-phase linearly interpolated
/// polyphase filter bank for fractional ratios (e.g. 44.1 kHz -> 16 kHz), with AVX2+FMA inner products.
pub(crate) fn resample(x: &[f32], ratio: f64, out_len: usize) -> Vec<f32> {
    if x.is_empty() || out_len == 0 {
        return vec![0.0; out_len];
    }
    const ZERO_CROSSINGS: f64 = 32.0;
    const BETA: f64 = 8.0;
    const PHASES: usize = 512;
    // Cutoff in cycles per input sample.
    let fc = 0.5 * (1.0f64).min(1.0 / ratio) * 0.99;
    let half = ZERO_CROSSINGS / (2.0 * fc);
    let half_i = half.ceil() as isize;
    let taps = (2 * half_i + 1) as usize;
    let inv_norm = 1.0 / bessel_i0(BETA);
    let n = x.len() as isize;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    // Fast path for exact integer ratios (e.g. 48/32/96/192 kHz -> 16 kHz): only 1 phase exists.
    let ratio_round = ratio.round();
    if ratio_round >= 1.0 && (ratio - ratio_round).abs() < 1e-12 {
        let step = ratio_round as isize;
        let kernel: Vec<f32> = (0..taps)
            .map(|j| {
                let d = (half_i - j as isize) as f64;
                kaiser_sinc(d, fc, half, BETA, inv_norm) as f32
            })
            .collect();
        return (0..out_len)
            .into_par_iter()
            .map(|i| {
                let base = i as isize * step - half_i;
                if base >= 0 && base + taps as isize <= n {
                    let b = base as usize;
                    dot_f32(&x[b..b + taps], &kernel, use_avx2)
                } else {
                    let lo = base.max(0);
                    let hi = (base + taps as isize).min(n);
                    if lo >= hi {
                        return 0.0;
                    }
                    let w_off = (lo - base) as usize;
                    let len = (hi - lo) as usize;
                    dot_f32(&x[lo as usize..hi as usize], &kernel[w_off..w_off + len], use_avx2)
                }
            })
            .collect();
    }

    // For very short clips, building the 512-phase table would exceed the direct cost.
    if out_len < PHASES {
        return resample_direct(x, ratio, out_len);
    }

    // General fractional ratio: precompute PHASES + 1 polyphase kernels and linearly interpolate.
    // For frac in [0, 1), all taps with |t - k| <= half fall inside [t_floor - half_i ..= t_floor + half_i].
    let mut table = vec![0.0f32; (PHASES + 1) * taps];
    table.par_chunks_mut(taps).enumerate().for_each(|(p, row)| {
        let frac = p as f64 / PHASES as f64;
        for (j, slot) in row.iter_mut().enumerate() {
            let d = frac + (half_i - j as isize) as f64;
            *slot = kaiser_sinc(d, fc, half, BETA, inv_norm) as f32;
        }
    });

    (0..out_len)
        .into_par_iter()
        .map(|i| {
            let t = i as f64 * ratio;
            let t_floor = t.floor() as isize;
            let frac = t - t_floor as f64;
            let pos = frac * PHASES as f64;
            let p = (pos as usize).min(PHASES - 1);
            let alpha = (pos - p as f64) as f32;
            let w0 = &table[p * taps..(p + 1) * taps];
            let base = t_floor - half_i;
            if alpha == 0.0 {
                if base >= 0 && base + taps as isize <= n {
                    let b = base as usize;
                    dot_f32(&x[b..b + taps], w0, use_avx2)
                } else {
                    let lo = base.max(0);
                    let hi = (base + taps as isize).min(n);
                    if lo >= hi {
                        return 0.0;
                    }
                    let w_off = (lo - base) as usize;
                    let len = (hi - lo) as usize;
                    dot_f32(&x[lo as usize..hi as usize], &w0[w_off..w_off + len], use_avx2)
                }
            } else {
                let w1 = &table[(p + 1) * taps..(p + 2) * taps];
                if base >= 0 && base + taps as isize <= n {
                    let b = base as usize;
                    dot_lerp_f32(&x[b..b + taps], w0, w1, alpha, use_avx2)
                } else {
                    let lo = base.max(0);
                    let hi = (base + taps as isize).min(n);
                    if lo >= hi {
                        return 0.0;
                    }
                    let w_off = (lo - base) as usize;
                    let len = (hi - lo) as usize;
                    dot_lerp_f32(
                        &x[lo as usize..hi as usize],
                        &w0[w_off..w_off + len],
                        &w1[w_off..w_off + len],
                        alpha,
                        use_avx2,
                    )
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    /// A 1 kHz sine at 44.1 kHz resampled to 16 kHz matches the 16 kHz sine; a 12 kHz tone is filtered out.
    #[test]
    fn sinc_resampler_keeps_speech_band_and_stops_aliases() {
        let fin = 44100.0;
        let tone = |f: f64, rate: f64, n: usize| {
            (0..n)
                .map(|i| (2.0 * std::f64::consts::PI * f * i as f64 / rate).sin() as f32)
                .collect::<Vec<f32>>()
        };
        let x = tone(1000.0, fin, 44100);
        let ratio = fin / 16000.0;
        let out_len = (x.len() as f64 / ratio).round() as usize;
        let y = super::resample(&x, ratio, out_len);
        let want = tone(1000.0, 16000.0, out_len);
        let err = y[200..out_len - 200]
            .iter()
            .zip(&want[200..])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-3, "1 kHz error {err}");
        let hf = super::resample(&tone(12000.0, fin, 44100), ratio, out_len);
        let peak = hf[200..out_len - 200].iter().map(|v| v.abs()).fold(0f32, f32::max);
        assert!(peak < 1e-3, "12 kHz leaks {peak}");
    }

    /// SNR of a resampled clip against a reference at 16 kHz (`OCAK_RESAMPLE_CHECK=resampled.wav,reference.wav`).
    #[test]
    #[ignore = "needs OCAK_RESAMPLE_CHECK"]
    fn resampled_matches_reference() {
        let Ok(spec) = std::env::var("OCAK_RESAMPLE_CHECK") else { return };
        let (a, b) = spec.split_once(',').unwrap();
        let x = crate::audio::decode::parse_wav_mono_16k(&std::fs::read(a).unwrap()).unwrap();
        let y = crate::audio::decode::parse_wav_mono_16k(&std::fs::read(b).unwrap()).unwrap();
        let n = x.len().min(y.len());
        for lag in -3i64..=3 {
            let (mut sig, mut err) = (0f64, 0f64);
            for i in 100..n - 100 {
                let j = (i as i64 + lag) as usize;
                sig += (y[i] as f64).powi(2);
                err += (x[j] as f64 - y[i] as f64).powi(2);
            }
            eprintln!(
                "len {} vs {}, lag {lag}: SNR {:.2} dB",
                x.len(),
                y.len(),
                10.0 * (sig / err).log10()
            );
        }
    }

    #[test]
    fn polyphase_resample_matches_direct() {
        for rate in [8000.0f64, 24000.0, 44100.0, 48000.0] {
            let n = (rate * 0.2) as usize; // 200 ms (> 512 output samples at 16 kHz)
            let x: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f64 / rate;
                    ((2.0 * std::f64::consts::PI * 440.0 * t).sin()
                        + 0.4 * (2.0 * std::f64::consts::PI * 3100.0 * t).cos()
                        + 0.2 * (2.0 * std::f64::consts::PI * 7500.0 * t).sin()) as f32
                })
                .collect();
            let ratio = rate / 16000.0;
            let out_len = (n as f64 / ratio).round() as usize;
            let fast = super::resample(&x, ratio, out_len);
            let direct = super::resample_direct(&x, ratio, out_len);
            assert_eq!(fast.len(), direct.len());
            let max_err = fast.iter().zip(&direct).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_err < 1e-5, "rate={rate} max_err={max_err}");
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn resample_bench() {
        for (label, rate) in [("48kHz->16kHz (30s)", 48000.0f64), ("44.1kHz->16kHz (30s)", 44100.0f64)] {
            let n = (rate * 30.0) as usize;
            let x: Vec<f32> = (0..n)
                .map(|i| (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / rate).sin() as f32)
                .collect();
            let ratio = rate / 16000.0;
            let out_len = (n as f64 / ratio).round() as usize;

            let t0 = std::time::Instant::now();
            let direct = super::resample_direct(&x, ratio, out_len);
            let dt_direct = t0.elapsed();

            let t1 = std::time::Instant::now();
            let fast = super::resample(&x, ratio, out_len);
            let dt_fast = t1.elapsed();

            let max_err = fast.iter().zip(&direct).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!(
                "{label}: direct={:.2} ms, polyphase+AVX2={:.2} ms ({:.1}x), max_err={max_err:.2e}",
                dt_direct.as_secs_f64() * 1e3,
                dt_fast.as_secs_f64() * 1e3,
                dt_direct.as_secs_f64() / dt_fast.as_secs_f64(),
            );
        }
    }
}
