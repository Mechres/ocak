//! Log-mel spectrograms: Whisper's (also Qwen3-ASR's) and NeMo's (Parakeet, Cohere Transcribe).

use rayon::prelude::*;
use std::f32::consts::PI;

/// Samples from one frame to the next (10 ms).
const HOP: usize = 160;

fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

/// Precomputed twiddle tables for a 400-point real FFT factorized as 25 x 16 (Cooley-Tukey).
struct Fft400Tables {
    /// cos/sin(2*pi*k1*n1/25) for k1 in 1..=12, n1 in 0..25
    c25: [[f32; 25]; 12],
    s25: [[f32; 25]; 12],
    /// cos/sin(2*pi*q/400) for q in 0..400 (inter-stage twiddles W_400^{k1*n2})
    c400: [f32; 400],
    s400: [f32; 400],
    /// cos/sin(2*pi*k/16) for k in 0..8 (16-pt radix-2 FFT twiddles)
    c16: [f32; 8],
    s16: [f32; 8],
}

impl Fft400Tables {
    fn get() -> &'static Self {
        use std::sync::OnceLock;
        static TABLES: OnceLock<Fft400Tables> = OnceLock::new();
        TABLES.get_or_init(|| {
            let mut c25 = [[0.0f32; 25]; 12];
            let mut s25 = [[0.0f32; 25]; 12];
            for k1 in 1..=12 {
                for n1 in 0..25 {
                    let a = 2.0 * std::f64::consts::PI * (k1 * n1) as f64 / 25.0;
                    c25[k1 - 1][n1] = a.cos() as f32;
                    s25[k1 - 1][n1] = a.sin() as f32;
                }
            }
            let mut c400 = [0.0f32; 400];
            let mut s400 = [0.0f32; 400];
            for q in 0..400 {
                let a = 2.0 * std::f64::consts::PI * q as f64 / 400.0;
                c400[q] = a.cos() as f32;
                s400[q] = a.sin() as f32;
            }
            let mut c16 = [0.0f32; 8];
            let mut s16 = [0.0f32; 8];
            for k in 0..8 {
                let a = 2.0 * std::f64::consts::PI * k as f64 / 16.0;
                c16[k] = a.cos() as f32;
                s16[k] = a.sin() as f32;
            }
            Self {
                c25,
                s25,
                c400,
                s400,
                c16,
                s16,
            }
        })
    }

    /// Computes `|DFT(x)[k]|^2` for `k = 0..201` on stack buffers via 25x16 Cooley-Tukey FFT.
    fn mag2(&self, x: &[f32; 400], mag2: &mut [f32; 201]) {
        const BITREV16: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        // Step 1: 16 real 25-point DFTs (Hermitian symmetry: only k1 = 0..=12 computed).
        let mut yr = [[0.0f32; 16]; 25];
        let mut yi = [[0.0f32; 16]; 25];
        for n2 in 0..16 {
            let mut col = [0.0f32; 25];
            let mut sum = 0.0f32;
            for n1 in 0..25 {
                let v = x[16 * n1 + n2];
                col[n1] = v;
                sum += v;
            }
            yr[0][n2] = sum;
            for k1 in 1..=12 {
                let cc = &self.c25[k1 - 1];
                let ss = &self.s25[k1 - 1];
                let (mut r, mut im) = (0.0f32, 0.0f32);
                for n1 in 0..25 {
                    let v = col[n1];
                    r += v * cc[n1];
                    im -= v * ss[n1];
                }
                yr[k1][n2] = r;
                yi[k1][n2] = im;
                yr[25 - k1][n2] = r;
                yi[25 - k1][n2] = -im;
            }
        }
        // Step 2: 25 twiddle-multiplied 16-point radix-2 FFTs.
        for k1 in 0..25 {
            let mut re = [0.0f32; 16];
            let mut im = [0.0f32; 16];
            for n2 in 0..16 {
                let q = (k1 * n2) % 400;
                let wr = self.c400[q];
                let wi = -self.s400[q];
                let a = yr[k1][n2];
                let b = yi[k1][n2];
                let idx = BITREV16[n2];
                re[idx] = a * wr - b * wi;
                im[idx] = a * wi + b * wr;
            }
            let mut half = 1usize;
            while half < 16 {
                let len = half << 1;
                let step = 16 / len;
                let mut base = 0usize;
                while base < 16 {
                    for k in 0..half {
                        let q = k * step;
                        let wr = self.c16[q];
                        let wi = -self.s16[q];
                        let i = base + k;
                        let j = i + half;
                        let tr = wr * re[j] - wi * im[j];
                        let ti = wr * im[j] + wi * re[j];
                        re[j] = re[i] - tr;
                        im[j] = im[i] - ti;
                        re[i] += tr;
                        im[i] += ti;
                    }
                    base += len;
                }
                half = len;
            }
            for k2 in 0..16 {
                let k = k1 + 25 * k2;
                if k <= 200 {
                    mag2[k] = re[k2] * re[k2] + im[k2] * im[k2];
                }
            }
        }
    }
}

/// Slaney mel filterbank for 16 kHz audio: `[n_mel][n_fft / 2 + 1]`.
pub(crate) fn mel_filters(n_mel: usize, n_fft: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(8000.0);
    let mel_pts: Vec<f64> = (0..n_mel + 2)
        .map(|i| mel_to_hz_slaney(mel_min + (mel_max - mel_min) * i as f64 / (n_mel + 1) as f64))
        .collect();
    let mut fb = vec![0f32; n_mel * bins];
    for m in 0..n_mel {
        let (f_l, f_c, f_r) = (mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]);
        let enorm = 2.0 / (f_r - f_l);
        for k in 0..bins {
            let f = k as f64 * 16000.0 / n_fft as f64;
            let lo = (f - f_l) / (f_c - f_l);
            let hi = (f_r - f) / (f_r - f_c);
            fb[m * bins + k] = (lo.min(hi).max(0.0) * enorm) as f32;
        }
    }
    fb
}

/// Log10 mel spectrogram as Whisper computes it (25 ms Hann windows every 10 ms, Slaney mel bands): `[frames][n_mel]`.
pub(crate) fn log_mel_frames(samples: &[f32], n_mel: usize) -> Vec<Vec<f32>> {
    const N_FFT: usize = 400;
    const HOP: usize = 160;
    const N_BINS: usize = N_FFT / 2 + 1;

    if samples.is_empty() {
        return Vec::new();
    }
    let pad = N_FFT / 2;
    let mut padded = vec![0f32; samples.len() + 2 * pad];
    for i in 0..pad {
        let src = pad - i;
        padded[i] = if src < samples.len() { samples[src] } else { 0.0 };
    }
    padded[pad..pad + samples.len()].copy_from_slice(samples);
    for i in 0..pad {
        let src = samples.len() as isize - 2 - i as isize;
        padded[pad + samples.len() + i] = if src >= 0 { samples[src as usize] } else { 0.0 };
    }

    // Periodic Hann window
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos()))
        .collect();

    let fb = mel_filters(n_mel, N_FFT);
    let fft400 = Fft400Tables::get();

    let n_frames_full = if padded.len() >= N_FFT {
        (padded.len() - N_FFT) / HOP + 1
    } else {
        0
    };
    let n_eff = n_frames_full.min(samples.len() / HOP + 1);
    if n_eff == 0 {
        return Vec::new();
    }

    // Compute power spectrum -> mel -> log10 in parallel across frames
    (0..n_eff)
        .into_par_iter()
        .map(|f| {
            let off = f * HOP;
            let mut win = [0f32; N_FFT];
            for n in 0..N_FFT {
                win[n] = padded[off + n] * hann[n];
            }
            let mut mag2 = [0f32; N_BINS];
            fft400.mag2(&win, &mut mag2);
            let mut mel = vec![0f32; n_mel];
            for m in 0..n_mel {
                let row = &fb[m * N_BINS..(m + 1) * N_BINS];
                let mut s = 0f32;
                for k in 0..N_BINS {
                    s += row[k] * mag2[k];
                }
                mel[m] = s.max(1e-10).log10();
            }
            mel
        })
        .collect()
}

/// Computes Whisper/Qwen3A-compatible 128-bin log-mel spectrogram windows (`[n_mel=128, n_frames_padded]`, multiple of 100).
pub fn compute_qwen3a_mel_windows(samples: &[f32]) -> Vec<(Vec<f32>, usize)> {
    const N_MEL: usize = 128;
    const CHUNK: usize = 100;
    const WINDOW: usize = 800;

    let frame_mels = log_mel_frames(samples, N_MEL);
    let n_eff = frame_mels.len();
    let mut mmax = f32::NEG_INFINITY;
    for fm in &frame_mels {
        for &v in fm {
            if v > mmax {
                mmax = v;
            }
        }
    }
    let floor = mmax - 8.0;

    // Split into <=800-frame windows padded to multiple of 100 frames
    let mut windows = Vec::new();
    let mut off = 0usize;
    while off < n_eff {
        let win_eff = WINDOW.min(n_eff - off);
        let n_chunks = win_eff.div_ceil(CHUNK);
        let n_pad = n_chunks * CHUNK;
        let mut data = vec![0f32; N_MEL * n_pad];
        for t in 0..win_eff {
            let fm = &frame_mels[off + t];
            for m in 0..N_MEL {
                data[m * n_pad + t] = (fm[m].max(floor) + 4.0) / 4.0;
            }
        }
        windows.push((data, n_pad));
        off += WINDOW;
    }
    windows
}

/// Log-mel frames as NeMo computes them (pre-emphasis, 25 ms windows every 10 ms, each band normalized over the
/// recording): `[frames][n_mel]` and the number of frames.
pub(crate) fn nemo_log_mel(samples: &[f32], n_mel: usize) -> (Vec<f32>, usize) {
    const N: usize = 512;
    const WIN: usize = 400;
    const BINS: usize = N / 2 + 1;
    let n = samples.len() / HOP;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let x: Vec<f32> = (0..samples.len())
        .map(|i| if i == 0 { samples[0] } else { samples[i] - 0.97 * samples[i - 1] })
        .collect();
    let tau = 2.0 * std::f64::consts::PI;
    let hann: Vec<f32> = (0..WIN)
        .map(|i| (0.5 - 0.5 * (tau * i as f64 / (WIN - 1) as f64).cos()) as f32)
        .collect();
    let tw: Vec<(f32, f32)> = (0..N / 2)
        .map(|i| {
            let a = -tau * i as f64 / N as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .collect();
    let fb = mel_filters(n_mel, N);
    // First and last bin of each band.
    let span: Vec<(usize, usize)> = fb
        .chunks_exact(BINS)
        .map(|r| {
            let a = r.iter().position(|v| *v > 0.0).unwrap_or(0);
            (a, r.iter().rposition(|v| *v > 0.0).map_or(a, |b| b + 1))
        })
        .collect();
    let mut mel = vec![0f32; n * n_mel];
    mel.par_chunks_mut(n_mel).enumerate().for_each(|(f, out)| {
        // The window is centred on sample `f * HOP`; outside the recording is silence.
        let mut c = [(0f32, 0f32); N];
        for (i, h) in hann.iter().enumerate() {
            if let Some(v) = (f * HOP + i).checked_sub(WIN / 2).and_then(|p| x.get(p)) {
                let at = (N - WIN) / 2 + i;
                c[(at as u32).reverse_bits() as usize >> (32 - N.trailing_zeros())].0 = v * h;
            }
        }
        let mut half = 1;
        while half < N {
            for s in (0..N).step_by(2 * half) {
                for j in 0..half {
                    let (wr, wi) = tw[j * (N / 2 / half)];
                    let (a, b) = (c[s + j], c[s + j + half]);
                    let t = (b.0 * wr - b.1 * wi, b.0 * wi + b.1 * wr);
                    c[s + j] = (a.0 + t.0, a.1 + t.1);
                    c[s + j + half] = (a.0 - t.0, a.1 - t.1);
                }
            }
            half *= 2;
        }
        for (m, o) in out.iter_mut().enumerate() {
            let (a, b) = span[m];
            let e: f32 = (a..b).map(|k| fb[m * BINS + k] * (c[k].0 * c[k].0 + c[k].1 * c[k].1)).sum();
            *o = (e + 2f32.powi(-24)).ln();
        }
    });
    for m in 0..n_mel {
        let col = || (0..n).map(|f| mel[f * n_mel + m] as f64);
        let mean = col().sum::<f64>() / n as f64;
        let var = col().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
        let s = 1.0 / (var.sqrt() + 1e-5);
        for f in 0..n {
            mel[f * n_mel + m] = ((mel[f * n_mel + m] as f64 - mean) * s) as f32;
        }
    }
    (mel, n)
}

#[cfg(test)]
mod tests {
    #[test]
    fn wav_parser_and_mel_spectrogram_smoke() {
        // Synthesize 0.25s 440 Hz sine wave WAV (16 kHz, 16-bit mono PCM)
        let sr = 16000u32;
        let n = 4000usize;
        let data_bytes = (n * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let s = ((2.0 * super::PI * 440.0 * i as f32 / sr as f32).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let samples = crate::audio::decode::parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(samples.len(), n);
        let wins = super::compute_qwen3a_mel_windows(&samples);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].1, 100); // padded to 1 chunk of 100 frames
        assert_eq!(wins[0].0.len(), 128 * 100);
    }

    #[test]
    fn fft400_mag2_matches_dft() {
        let mut x = [0.0f32; 400];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin() + 0.4 * ((i as f32) * 0.61).cos();
        }
        let mut fast = [0.0f32; 201];
        super::Fft400Tables::get().mag2(&x, &mut fast);
        let mut max_rel = 0.0f32;
        for (k, &f) in fast.iter().enumerate() {
            let base = 2.0 * std::f64::consts::PI * k as f64 / 400.0;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, &v) in x.iter().enumerate() {
                let a = base * n as f64;
                re += v as f64 * a.cos();
                im -= v as f64 * a.sin();
            }
            let r = (re * re + im * im) as f32;
            let rel = (f - r).abs() / r.max(1.0);
            max_rel = max_rel.max(rel);
        }
        assert!(max_rel < 1e-4, "fft400_mag2 max_rel={max_rel}");
    }

    #[test]
    #[ignore = "benchmark"]
    fn fft400_mag2_bench() {
        let mut x = [0.0f32; 400];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin();
        }
        let tbl = super::Fft400Tables::get();
        let frames = 3000usize;
        let mut mag2 = [0.0f32; 201];

        let t0 = std::time::Instant::now();
        for _ in 0..frames {
            tbl.mag2(&x, &mut mag2);
            std::hint::black_box(&mag2);
        }
        let dt_fft = t0.elapsed();

        let mut cos_t = vec![0f32; 201 * 400];
        let mut sin_t = vec![0f32; 201 * 400];
        let t1 = std::time::Instant::now();
        for k in 0..201 {
            let base = 2.0 * std::f32::consts::PI * k as f32 / 400.0;
            for n in 0..400 {
                let a = base * n as f32;
                cos_t[k * 400 + n] = a.cos();
                sin_t[k * 400 + n] = a.sin();
            }
        }
        for _ in 0..frames {
            for k in 0..201 {
                let (mut re, mut im) = (0f32, 0f32);
                let cb = &cos_t[k * 400..(k + 1) * 400];
                let sb = &sin_t[k * 400..(k + 1) * 400];
                for n in 0..400 {
                    re += x[n] * cb[n];
                    im -= x[n] * sb[n];
                }
                mag2[k] = re * re + im * im;
            }
            std::hint::black_box(&mag2);
        }
        let dt_dft = t1.elapsed();
        println!(
            "qwen3a 30s (3000 frames) STFT: dft={:.2} ms, fft400={:.2} ms ({:.1}x)",
            dt_dft.as_secs_f64() * 1e3,
            dt_fft.as_secs_f64() * 1e3,
            dt_dft.as_secs_f64() / dt_fft.as_secs_f64()
        );
    }
}
