//! Native `Qwen3-ASR-1.7B` audio frontend (`qwen3a` mmproj + `qwen3vl` decoder):
//! - Zero-dependency PCM/float WAV parser + 16 kHz mono resampler
//! - Whisper-style 128-bin Slaney log-mel spectrogram (n_fft=400, hop=160, center reflection pad)
//! - 3x Conv2D(3x3, stride=2, pad=1) + GELU_ERF + conv_out + per-chunk pos_embd
//! - 24-layer Pre-LN Transformer encoder + `a.post_ln` + 2-layer GELU_ERF projector (`1024 -> 2048`)
//! - Feeds projected audio embeddings directly into `NativeEngine` (`VkExec`) for transcription.

use crate::audio_enc::{add, lin, AudioEncoder, Norm};
use crate::engine::{BackendKind, EngineOptions, NativeEngine};
use crate::exec::EngineError;
use crate::vision_gemma::Lin;
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

#[inline]
pub(crate) fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun erf approximation (max err < 1.5e-7)
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t * (-a * a).exp();
    0.5 * x * (1.0 + sign * y)
}

#[inline]
pub(crate) fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().enumerate().map(|(i, &v)| (v - mean) * inv * w[i] + b[i]).collect()
}

pub use crate::whisper::{AsrSegment, Transcript};

/// Parses a RIFF WAVE file (16-bit PCM or 32-bit float, mono/stereo) into 16 kHz mono f32 samples in [-1, 1].
pub fn parse_wav_mono_16k(data: &[u8]) -> Result<Vec<f32>, EngineError> {
    parse_wav(data, MAX_CHAT_SAMPLES)
}

fn parse_wav(data: &[u8], max: usize) -> Result<Vec<f32>, EngineError> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(EngineError::Unsupported("invalid WAV header (expected RIFF/WAVE)".into()));
    }
    let mut off = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 16000u32;
    let mut bits_per_sample = 16u16;
    let mut pcm: Option<&[u8]> = None;

    while off + 8 <= data.len() {
        let id = &data[off..off + 4];
        let sz = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let body_start = off + 8;
        let body_end = (body_start + sz).min(data.len());
        if id == b"fmt " && body_end >= body_start + 16 {
            audio_fmt = u16::from_le_bytes(data[body_start..body_start + 2].try_into().unwrap());
            channels = u16::from_le_bytes(data[body_start + 2..body_start + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(data[body_start + 4..body_start + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(data[body_start + 14..body_start + 16].try_into().unwrap());
            if !(1..=8).contains(&channels) {
                return Err(EngineError::Unsupported(format!(
                    "invalid WAV channels={channels} (expected 1..=8)"
                )));
            }
            if !(8000..=192000).contains(&sample_rate) {
                return Err(EngineError::Unsupported(format!(
                    "invalid WAV sample_rate={sample_rate} (expected 8000..=192000)"
                )));
            }
        } else if id == b"data" {
            pcm = Some(&data[body_start..body_end]);
            break;
        }
        off = body_start + sz + (sz & 1);
    }
    let pcm = pcm.ok_or_else(|| EngineError::Unsupported("WAV missing data chunk".into()))?;
    let mut mono = Vec::new();
    let ch = channels as usize;
    if audio_fmt == 1 && bits_per_sample == 16 {
        let frame_bytes = 2 * ch;
        for frame in pcm.chunks_exact(frame_bytes) {
            let mut sum = 0f32;
            for c in 0..ch {
                let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]) as f32 / 32768.0;
                sum += s;
            }
            mono.push(sum / ch as f32);
        }
    } else if audio_fmt == 3 && bits_per_sample == 32 {
        let frame_bytes = 4 * ch;
        for frame in pcm.chunks_exact(frame_bytes) {
            let mut sum = 0f32;
            for c in 0..ch {
                let s = f32::from_le_bytes(frame[4 * c..4 * c + 4].try_into().unwrap());
                sum += s;
            }
            mono.push(sum / ch as f32);
        }
    } else {
        return Err(EngineError::Unsupported(format!(
            "unsupported WAV format={audio_fmt} bits={bits_per_sample} (expected 16-bit PCM or 32-bit float)"
        )));
    }
    to_16k(mono, sample_rate, max)
}

/// Longest audio for a chat message (10 minutes at 16 kHz) and for a transcription (2 hours).
const MAX_CHAT_SAMPLES: usize = 16000 * 600;
const MAX_ASR_SAMPLES: usize = 16000 * 7200;

/// Mono samples at `sample_rate` to 16 kHz (non-finite samples zeroed), refusing more than `max`.
fn to_16k(mut mono: Vec<f32>, sample_rate: u32, max: usize) -> Result<Vec<f32>, EngineError> {
    for v in mono.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    if sample_rate == 16000 || mono.is_empty() {
        if mono.len() > max {
            return Err(EngineError::Unsupported(format!("audio too long ({} samples > {max})", mono.len())));
        }
        return Ok(mono);
    }
    let ratio = sample_rate as f64 / 16000.0;
    let out_len = ((mono.len() as f64) / ratio).round() as usize;
    if out_len > max {
        return Err(EngineError::Unsupported(format!("audio too long ({out_len} samples > {max})")));
    }
    Ok(resample(&mono, ratio, out_len))
}

/// Decodes an audio file to 16 kHz mono samples in [-1, 1], the format taken from the content: WAV (16-bit PCM or
/// 32-bit float) with the built-in parser; MP3, FLAC, Ogg Vorbis, AAC-LC (MP4 / M4A or raw ADTS), ALAC and WebM / MKV
/// with symphonia; Opus (Ogg `.opus`, WebM) with the pure-Rust `opus-decoder` on symphonia's packets. HE-AAC and
/// multichannel Opus are refused. `ext_hint` is the file extension when the caller knows it (the content is probed
/// either way).
pub fn decode_audio_mono_16k(data: &[u8]) -> Result<Vec<f32>, EngineError> {
    decode_guarded(data, None, MAX_CHAT_SAMPLES)
}

/// `decode_audio_mono_16k` for transcriptions: longer recordings, and the file extension as a probe hint (raw AAC and MP3
/// have weak signatures).
pub fn decode_audio_mono_16k_hinted(data: &[u8], ext_hint: Option<&str>) -> Result<Vec<f32>, EngineError> {
    decode_guarded(data, ext_hint, MAX_ASR_SAMPLES)
}

fn decode_guarded(data: &[u8], ext_hint: Option<&str>, max: usize) -> Result<Vec<f32>, EngineError> {
    // The container readers panic on some damaged files: that is a bad upload, not a server error.
    std::panic::catch_unwind(|| decode_audio(data, ext_hint, max))
        .unwrap_or_else(|_| Err(EngineError::Unsupported("unreadable audio: the file is damaged".into())))
}

fn decode_audio(data: &[u8], ext_hint: Option<&str>, max: usize) -> Result<Vec<f32>, EngineError> {
    if data.starts_with(b"RIFF") {
        return parse_wav(data, max);
    }
    use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    let bad = |e: String| {
        EngineError::Unsupported(format!(
            "unreadable audio (expected WAV, MP3, FLAC, Ogg Vorbis / Opus, AAC-LC / M4A, ALAC or WebM): {e}"
        ))
    };
    let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(data.to_vec())), Default::default());
    let mut hint = Hint::new();
    if let Some(e) = ext_hint.filter(|e| !e.is_empty() && e.len() <= 8) {
        hint.with_extension(e);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| bad(e.to_string()))?;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| bad("no audio track".into()))?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| bad("no audio codec parameters".into()))?;
    if params.codec == CODEC_ID_OPUS {
        let (channels, pre_skip) = opus_head(params.extra_data.as_deref()).map_err(bad)?;
        let track_id = track.id;
        let mut packets = Vec::new();
        loop {
            match format.next_packet() {
                Ok(Some(p)) if p.track_id == track_id => packets.push(p.data),
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(bad(e.to_string())),
            }
        }
        return decode_opus(packets.iter().map(|p| &p[..]), channels, pre_skip, max).and_then(|m| to_16k(m, 48000, max));
    }
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| bad(e.to_string()))?;
    let track_id = track.id;
    let (mut mono, mut rate, mut buf) = (Vec::new(), 0u32, Vec::<f32>::new());
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(bad(e.to_string())),
        };
        if packet.track_id != track_id {
            continue;
        }
        let audio = match decoder.decode(&packet) {
            Ok(a) => a,
            // A corrupt frame: skip it, as players do.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(bad(e.to_string())),
        };
        let (r, ch) = (audio.spec().rate(), audio.spec().channels().count().max(1));
        if rate == 0 {
            rate = r;
            if !(8000..=192000).contains(&rate) {
                return Err(bad(format!("sample rate {rate}")));
            }
        } else if r != rate {
            return Err(bad("the sample rate changes inside the stream".into()));
        }
        buf.resize(audio.samples_interleaved(), 0.0);
        audio.copy_to_slice_interleaved(&mut buf);
        mono.extend(buf.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
        // Bound the decoded size before resampling (a small file can expand a lot).
        if mono.len() as u64 * 16000 > max as u64 * rate as u64 + rate as u64 {
            return Err(EngineError::Unsupported(format!("audio too long (over {} s)", max / 16000)));
        }
    }
    if mono.is_empty() {
        return Err(bad("no samples decoded".into()));
    }
    to_16k(mono, rate, max)
}

/// Channel count and pre-skip (48 kHz samples) of an `OpusHead` (RFC 7845); only mono and stereo (mapping family 0).
fn opus_head(extra: Option<&[u8]>) -> Result<(usize, usize), String> {
    let h = extra
        .filter(|e| e.len() >= 19 && &e[..8] == b"OpusHead")
        .ok_or("Opus stream without an OpusHead")?;
    let (channels, pre_skip, family) = (h[9] as usize, u16::from_le_bytes([h[10], h[11]]) as usize, h[18]);
    if family != 0 || !(1..=2).contains(&channels) {
        return Err(format!(
            "Opus with {channels} channels (mapping family {family}): only mono and stereo are read"
        ));
    }
    Ok((channels, pre_skip))
}

/// Decodes Opus packets (48 kHz), drops the encoder delay (`pre_skip`) and mixes to mono. A corrupt packet is skipped.
fn decode_opus<'a>(packets: impl Iterator<Item = &'a [u8]>, channels: usize, pre_skip: usize, max: usize) -> Result<Vec<f32>, EngineError> {
    const MAX_FRAME: usize = 5760; // 120 ms at 48 kHz, per channel
    let bad = |e: String| EngineError::Unsupported(format!("unreadable audio (Opus): {e}"));
    let mut dec = opus_decoder::OpusDecoder::new(48000, channels).map_err(|e| bad(e.to_string()))?;
    let mut buf = vec![0f32; MAX_FRAME * channels];
    let mut mono: Vec<f32> = Vec::new();
    for p in packets {
        // The decoder is safe code, but a malformed stream must not take the request down with a panic.
        let n = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.decode_float(p, &mut buf, false))) {
            Ok(Ok(n)) => n,
            Ok(Err(_)) => continue,
            Err(_) => return Err(bad("the decoder failed on this stream".into())),
        };
        mono.extend(
            buf[..n * channels]
                .chunks_exact(channels)
                .map(|f| f.iter().sum::<f32>() / channels as f32),
        );
        if mono.len() > max * 3 + 48000 {
            return Err(EngineError::Unsupported(format!("audio too long (over {} s)", max / 16000)));
        }
    }
    mono.drain(..pre_skip.min(mono.len()));
    if mono.is_empty() {
        return Err(bad("no samples decoded".into()));
    }
    Ok(mono)
}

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

/// A 3x3 convolution with stride 2 and padding 1 as a matrix over unfolded inputs: row = `[ic][ky][kx]`, padded to a
/// multiple of 32.
struct Conv2 {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    k: usize,
}

impl Conv2 {
    fn load(g: &GgufFile, base: &str, c_in: usize, c_out: usize) -> Result<Self, EngineError> {
        let get = |n: String, len: usize| -> Result<Vec<f32>, EngineError> {
            let t = g
                .tensor(&n)
                .ok_or_else(|| EngineError::Unsupported(format!("qwen3a missing {n}")))?;
            let v = g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))?;
            if v.len() != len {
                return Err(EngineError::Unsupported(format!(
                    "qwen3a: {n} has {} values, expected {len}",
                    v.len()
                )));
            }
            Ok(v)
        };
        // ggml [3, 3, c_in, c_out]: already one row per output channel.
        let w = get(format!("{base}.weight"), 9 * c_in * c_out)?;
        let k = (9 * c_in).next_multiple_of(32);
        let mut p = vec![0f32; k * c_out];
        for (d, r) in p.chunks_exact_mut(k).zip(w.chunks_exact(9 * c_in)) {
            d[..9 * c_in].copy_from_slice(r);
        }
        Ok(Self {
            w: p,
            b: get(format!("{base}.bias"), c_out)?,
            c_in,
            k,
        })
    }

    /// Unfolds `x` (`[h * w][c_in]`) into one row per output position.
    fn unfold(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let (c, wo) = (self.c_in, w.div_ceil(2));
        let mut y = vec![0f32; h.div_ceil(2) * wo * self.k];
        y.par_chunks_mut(self.k).enumerate().for_each(|(i, row)| {
            for ky in 0..3 {
                for kx in 0..3 {
                    let at = |o: usize, k: usize, n: usize| (2 * o + k).checked_sub(1).filter(|v| *v < n);
                    if let (Some(iy), Some(ix)) = (at(i / wo, ky, h), at(i % wo, kx, w)) {
                        for (ic, v) in x[(iy * w + ix) * c..][..c].iter().enumerate() {
                            row[ic * 9 + ky * 3 + kx] = *v;
                        }
                    }
                }
            }
        });
        y
    }

    fn run_cpu(&self, u: &[f32]) -> Vec<f32> {
        let (rows, m) = (u.len() / self.k, self.b.len());
        let mut y = vec![0f32; rows * m];
        ocak_cpu::gemv::gemm(ocak_gguf::GgmlType::F32, bytemuck::cast_slice(&self.w), u, &mut y, self.k, m, rows);
        y.par_chunks_mut(m).for_each(|r| {
            for (v, b) in r.iter_mut().zip(&self.b) {
                *v = gelu_erf(*v + b);
            }
        });
        y
    }
}

#[cfg(feature = "vulkan")]
struct Qwen3AGpu {
    ctx: Arc<ocak_vk::VkContext>,
    convs: Vec<[ocak_vk::Buffer; 2]>,
    enc: crate::audio_enc::vk::AudioEncoderVk,
}

/// Mel bands of the front end, and the channels of its convolutions.
const Q3A_MEL: usize = 128;
const Q3A_CH: usize = 480;

pub struct Qwen3AEncoder {
    convs: [Conv2; 3],
    conv_out: Lin,
    pos_embd: Vec<f32>,
    enc: AudioEncoder,
    post: Norm,
    mm: [Lin; 2],
    #[cfg(feature = "vulkan")]
    gpu: Option<Qwen3AGpu>,
}

impl Qwen3AEncoder {
    /// Loads the encoder for the CPU.
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(mmproj_path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let num = |k: &str, d: u64| g.get_u64(&format!("clip.audio.{k}")).unwrap_or(d) as usize;
        let d = num("embedding_length", 1024);
        let d_ff = num("feed_forward_length", 4096);
        let d_proj = num("projection_dim", 2048);
        let eps = g.get_f64("clip.audio.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let names = ["ln1", "attn_q", "attn_k", "attn_v", "attn_out", "ln2", "ffn_up", "ffn_down"];
        let enc = AudioEncoder::load(
            Arc::clone(&g),
            "a.blk",
            names,
            num("block_count", 24),
            d,
            d_ff,
            num("attention.head_count", 16),
            eps,
        )?;
        let pos = g
            .tensor("a.position_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("qwen3a missing a.position_embd.weight".into()))?;
        let pos_embd = g.try_tensor_to_f32(pos).map_err(|e| EngineError::Gguf(e.to_string()))?;
        // One second of audio (100 frames) leaves 13 columns after the three convolutions.
        if pos_embd.len() < 13 * d {
            return Err(EngineError::Unsupported("qwen3a: position table is too short".into()));
        }
        Ok(Self {
            convs: [
                Conv2::load(&g, "a.conv2d.1", 1, Q3A_CH)?,
                Conv2::load(&g, "a.conv2d.2", Q3A_CH, Q3A_CH)?,
                Conv2::load(&g, "a.conv2d.3", Q3A_CH, Q3A_CH)?,
            ],
            conv_out: lin(&g, "a.conv_out", Q3A_CH * Q3A_MEL / 8, d)?,
            pos_embd,
            enc,
            post: Norm::load(&g, "a.post_ln", d)?,
            mm: [lin(&g, "mm.a.mlp.1", d, d)?, lin(&g, "mm.a.mlp.2", d, d_proj)?],
            #[cfg(feature = "vulkan")]
            gpu: None,
        })
    }

    /// Moves the convolutions and the transformer to the GPU.
    #[cfg(feature = "vulkan")]
    pub fn use_gpu(&mut self) -> Result<(), EngineError> {
        use crate::vision_gemma_vk::{be, up_vec};
        let ctx = ocak_vk::VkContext::new_light().map_err(be)?;
        let convs = self
            .convs
            .iter()
            .map(|c| Ok([up_vec(&ctx, &c.w)?, up_vec(&ctx, &c.b)?]))
            .collect::<Result<_, EngineError>>()?;
        self.gpu = Some(Qwen3AGpu {
            enc: crate::audio_enc::vk::AudioEncoderVk::new(&ctx, &self.enc)?,
            convs,
            ctx,
        });
        Ok(())
    }

    fn conv(&self, i: usize, x: &[f32], h: usize, w: usize) -> Result<Vec<f32>, EngineError> {
        let c = &self.convs[i];
        let u = c.unfold(x, h, w);
        #[cfg(feature = "vulkan")]
        if let Some(g) = &self.gpu {
            return crate::audio_enc::vk::unfolded_conv(&g.ctx, &g.convs[i][0], &g.convs[i][1], &u, c.k, c.b.len());
        }
        Ok(c.run_cpu(&u))
    }

    /// Encodes 16 kHz mono samples into projected `[N_tokens][2048]` embeddings for the Qwen3-ASR decoder.
    pub fn encode_samples(&self, samples: &[f32]) -> Result<Vec<Vec<f32>>, EngineError> {
        let d = self.enc.d;
        let g = &self.enc.g;
        let mut all_out = Vec::new();
        for (mel, n_frames) in compute_qwen3a_mel_windows(samples) {
            let mut hid: Vec<f32> = Vec::new();
            for ch in 0..n_frames / 100 {
                // One second: [128 bands][100 frames].
                let mut x = Vec::with_capacity(Q3A_MEL * 100);
                for m in 0..Q3A_MEL {
                    x.extend_from_slice(&mel[m * n_frames + ch * 100..][..100]);
                }
                let (mut h, mut w) = (Q3A_MEL, 100);
                for i in 0..3 {
                    x = self.conv(i, &x, h, w)?;
                    (h, w) = (h.div_ceil(2), w.div_ceil(2));
                }
                // One token per column, its features ordered [channel][band].
                let mut feat = vec![0f32; w * Q3A_CH * h];
                for (p, r) in x.chunks_exact(Q3A_CH).enumerate() {
                    let (oy, ox) = (p / w, p % w);
                    for (c, v) in r.iter().enumerate() {
                        feat[(ox * Q3A_CH + c) * h + oy] = *v;
                    }
                }
                let mut t = self.conv_out.apply(g, &feat, w);
                add(&mut t, &self.pos_embd);
                hid.extend(t);
            }
            let n = hid.len() / d;
            #[cfg(feature = "vulkan")]
            let hid = match &self.gpu {
                Some(v) => v.enc.run(&hid, n)?,
                None => self.enc.run(hid, n),
            };
            #[cfg(not(feature = "vulkan"))]
            let hid = self.enc.run(hid, n);
            let mut y = self.mm[0].apply(g, &self.post.rows(&hid, self.enc.eps), n);
            y.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
            let y = self.mm[1].apply(g, &y, n);
            all_out.extend(y.chunks_exact(self.mm[1].out_width()).map(|r| r.to_vec()));
        }
        Ok(all_out)
    }
}

/// Cuts a recording into pieces of at most `max` samples, each cut at the quietest tenth of a second in the last quarter
/// of its piece, so that words stay whole.
pub(crate) fn split_at_pauses(x: &[f32], max: usize) -> Vec<&[f32]> {
    const STEP: usize = 1600;
    let mut out = Vec::new();
    let mut rest = x;
    while rest.len() > max {
        let from = max - max / 4;
        let energy = |i: usize| rest[i..i + STEP].iter().map(|v| v * v).sum::<f32>();
        let at = (from..max - STEP)
            .step_by(STEP / 2)
            .min_by(|a, b| energy(*a).total_cmp(&energy(*b)))
            .map_or(max, |i| i + STEP / 2);
        let (a, b) = rest.split_at(at);
        out.push(a);
        rest = b;
    }
    out.push(rest);
    out
}

pub struct Qwen3AsrEngine {
    pub encoder: Qwen3AEncoder,
    pub decoder: NativeEngine,
}

impl Qwen3AsrEngine {
    pub fn load(model_path: impl AsRef<Path>, mmproj_path: impl AsRef<Path>, use_vulkan: bool) -> Result<Self, EngineError> {
        let backend = if use_vulkan { BackendKind::Vulkan } else { BackendKind::CpuAvx2 };
        Self::load_with_backend(model_path, mmproj_path, backend)
    }

    pub fn load_with_backend(
        model_path: impl AsRef<Path>,
        mmproj_path: impl AsRef<Path>,
        backend: BackendKind,
    ) -> Result<Self, EngineError> {
        #[allow(unused_mut)]
        let mut encoder = Qwen3AEncoder::load(mmproj_path)?;
        #[cfg(feature = "vulkan")]
        if backend != BackendKind::CpuAvx2 {
            if let Err(e) = encoder.use_gpu() {
                eprintln!("[asr] audio encoder on the CPU: {e}");
            }
        }
        let decoder = NativeEngine::load(
            model_path,
            EngineOptions {
                backend,
                max_ctx: 4096,
                kv_pages: 256,
            },
        )?;
        Ok(Self { encoder, decoder })
    }

    pub fn transcribe_wav(&mut self, wav_bytes: &[u8], max_tokens: usize) -> Result<String, EngineError> {
        let samples = parse_wav_mono_16k(wav_bytes)?;
        self.transcribe_samples(&samples, max_tokens)
    }

    /// Transcribes an audio file of any format `decode_audio_mono_16k` reads (`ext_hint`: the file extension, if known).
    pub fn transcribe_audio(&mut self, data: &[u8], ext_hint: Option<&str>, max_tokens: usize) -> Result<String, EngineError> {
        let samples = decode_audio_mono_16k_hinted(data, ext_hint)?;
        self.transcribe_samples(&samples, max_tokens)
    }

    /// Transcribes 16 kHz mono samples in [-1, 1].
    pub fn transcribe_samples(&mut self, samples: &[f32], max_tokens: usize) -> Result<String, EngineError> {
        let audio_embds = self.encoder.encode_samples(samples)?;
        let prefix = self.decoder.tokenizer.encode("<|im_start|>user\n<|audio_start|>", false, true);
        let suffix = self
            .decoder
            .tokenizer
            .encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n", false, true);
        self.decoder.generate_multimodal_greedy(&prefix, &audio_embds, &suffix, max_tokens)
    }
}

/// The audio projector next to a model: the first `mmproj*.gguf` in its folder.
pub fn find_mmproj(model: &Path) -> Option<std::path::PathBuf> {
    let mut found: Vec<_> = std::fs::read_dir(model.parent()?)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// A loaded speech-to-text model of any supported kind.
pub enum AsrEngine {
    Qwen3(Box<Qwen3AsrEngine>),
    Whisper(Box<crate::whisper::WhisperEngine>),
    Parakeet(Box<crate::parakeet::ParakeetEngine>),
}

impl AsrEngine {
    /// `mmproj`: the audio projector, for models that have one. HIP runs Whisper and Parakeet on Vulkan, like the image encoders.
    pub fn load(model: &Path, mmproj: Option<&Path>, backend: BackendKind) -> Result<Self, EngineError> {
        let g = GgufFile::open(model).map_err(|e| EngineError::Gguf(e.to_string()))?;
        if g.architecture() == Some("whisper") {
            let e = crate::whisper::WhisperEngine::load(model, backend != BackendKind::CpuAvx2)?;
            return Ok(Self::Whisper(Box::new(e)));
        }
        if g.architecture() == Some("parakeet") {
            let e = crate::parakeet::ParakeetEngine::load(model, backend != BackendKind::CpuAvx2)?;
            return Ok(Self::Parakeet(Box::new(e)));
        }
        let mmproj = mmproj.ok_or_else(|| EngineError::Unsupported("this speech model needs its mmproj file".into()))?;
        Ok(Self::Qwen3(Box::new(Qwen3AsrEngine::load_with_backend(model, mmproj, backend)?)))
    }

    pub fn backend_name(&self) -> String {
        match self {
            Self::Qwen3(e) => e.decoder.backend_name().to_string(),
            Self::Whisper(e) => e.backend_name().to_string(),
            Self::Parakeet(e) => e.backend_name().to_string(),
        }
    }

    /// Transcribes 16 kHz mono samples. `language`: an ISO 639-1 code, or None to detect it.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<Transcript, EngineError> {
        match self {
            Self::Whisper(e) => e.transcribe(samples, language),
            Self::Parakeet(e) => e.transcribe(samples),
            Self::Qwen3(e) => {
                let mut out = Transcript {
                    duration: samples.len() as f32 / 16000.0,
                    ..Default::default()
                };
                // Two minutes are about 1600 audio tokens; the context holds 4096.
                let mut at = 0usize;
                for part in split_at_pauses(samples, 120 * 16000) {
                    if crate::whisper::is_silent(part) {
                        at += part.len();
                        continue;
                    }
                    let raw = e.transcribe_samples(part, 64 + 12 * (part.len() / 16000))?;
                    let (head, text) = raw.split_once("<asr_text>").unwrap_or(("", &raw));
                    let start = at as f32 / 16000.0;
                    at += part.len();
                    if let Some(l) = head.trim().strip_prefix("language ").map(str::trim) {
                        if !l.is_empty() && l != "None" {
                            out.language.get_or_insert(l.to_string());
                        }
                    }
                    let text = text.trim();
                    if !text.is_empty() {
                        if !out.text.is_empty() {
                            out.text.push(' ');
                        }
                        out.text.push_str(text);
                        out.segments.push(AsrSegment {
                            start,
                            end: at as f32 / 16000.0,
                            text: text.to_string(),
                        });
                    }
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_recordings_are_cut_in_pauses() {
        // Loud, with quiet spots at 90 and 180 (in units of 1600 samples).
        let x: Vec<f32> = (0..250 * 1600)
            .map(|i| if [90, 180].contains(&(i / 1600)) { 0.0 } else { 0.5 })
            .collect();
        let p = split_at_pauses(&x, 100 * 1600);
        assert_eq!(p.iter().map(|a| a.len()).sum::<usize>(), x.len());
        assert!(p.iter().all(|a| a.len() <= 100 * 1600));
        assert_eq!(p[0].len() / 1600, 90);
        assert_eq!((p[0].len() + p[1].len()) / 1600, 180);
        assert_eq!(split_at_pauses(&x[..10], 100).len(), 1);
    }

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
            let s = ((2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let samples = parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(samples.len(), n);
        let wins = compute_qwen3a_mel_windows(&samples);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].1, 100); // padded to 1 chunk of 100 frames
        assert_eq!(wins[0].0.len(), 128 * 100);
    }
}

#[cfg(test)]
mod resample_tests {
    /// Compressed files decode to the WAV original (`OCAK_DECODE_CHECK=reference.wav,file1,file2,...`): SNR per file.
    #[test]
    #[ignore = "needs OCAK_DECODE_CHECK"]
    fn compressed_audio_decodes_like_the_wav() {
        let Ok(spec) = std::env::var("OCAK_DECODE_CHECK") else { return };
        let mut it = spec.split(',');
        let y = super::decode_audio_mono_16k(&std::fs::read(it.next().unwrap()).unwrap()).unwrap();
        for f in it {
            let x = super::decode_audio_mono_16k(&std::fs::read(f).unwrap()).unwrap();
            // Encoders add a delay (MP3: up to ~1100 samples): take the best lag.
            let best = (-2000i64..=2000)
                .step_by(1)
                .map(|lag| {
                    let (mut sig, mut err) = (0f64, 0f64);
                    for i in 2000..y.len().min(x.len()) - 2000 {
                        let j = (i as i64 + lag) as usize;
                        sig += (y[i] as f64).powi(2);
                        err += (x[j] as f64 - y[i] as f64).powi(2);
                    }
                    (10.0 * (sig / err.max(1e-30)).log10(), lag)
                })
                .fold((f64::MIN, 0), |a, b| if b.0 > a.0 { b } else { a });
            eprintln!(
                "{f}: {} samples (wav {}), best SNR {:.1} dB at lag {}",
                x.len(),
                y.len(),
                best.0,
                best.1
            );
            assert!(best.0 > 15.0, "{f}: SNR {:.1}", best.0);
        }
    }

    /// Every container / codec the decoder reads gives back the 440 Hz tone (amplitude 0.5) the fixtures were made from.
    #[test]
    fn decodes_aac_alac_opus_and_webm_fixtures() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio");
        for name in [
            "tone-aac.m4a",
            "tone-aac.aac",
            "tone-alac.m4a",
            "tone-opus.opus",
            "tone-opus.webm",
            "tone-vorbis.webm",
        ] {
            let x = super::decode_audio_mono_16k(&std::fs::read(dir.join(name)).unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
            // 0.5 s, plus or minus codec delay / padding (AAC frames are 1024 samples).
            assert!((7000..9500).contains(&x.len()), "{name}: {} samples", x.len());
            // Least-squares fit of a sine + cosine at 440 Hz over the middle of the clip.
            let w = 2.0 * std::f64::consts::PI * 440.0 / 16000.0;
            let range = 1500..x.len() - 1500;
            let (mut ss, mut cc, mut sc, mut sx, mut cx, mut xx) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            for i in range.clone() {
                let (s, c, v) = ((w * i as f64).sin(), (w * i as f64).cos(), x[i] as f64);
                (ss, cc, sc, sx, cx, xx) = (ss + s * s, cc + c * c, sc + s * c, sx + s * v, cx + c * v, xx + v * v);
            }
            let det = ss * cc - sc * sc;
            let (a, b) = ((sx * cc - cx * sc) / det, (cx * ss - sx * sc) / det);
            let amp = (a * a + b * b).sqrt();
            let resid = xx - (a * sx + b * cx);
            assert!((0.45..0.55).contains(&amp), "{name}: amplitude {amp}");
            assert!(
                resid / xx < 0.02,
                "{name}: {:.1}% of the energy is not the tone",
                100.0 * resid / xx
            );
        }
    }

    /// A damaged Opus stream is an error or a shorter clip, never a panic.
    #[test]
    fn damaged_opus_does_not_panic() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio");
        let good = std::fs::read(dir.join("tone-opus.opus")).unwrap();
        for step in [7usize, 13, 31] {
            let mut bad = good.clone();
            for i in (60..bad.len()).step_by(step) {
                bad[i] ^= 0xA5;
            }
            let _ = super::decode_audio_mono_16k(&bad);
        }
        let _ = super::decode_audio_mono_16k(&good[..good.len() / 2]);
    }

    #[test]
    fn garbage_audio_is_an_error() {
        let e = super::decode_audio_mono_16k(b"definitely not an audio file, just text").unwrap_err();
        assert!(e.to_string().contains("unreadable audio"), "{e}");
    }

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
        let x = super::parse_wav_mono_16k(&std::fs::read(a).unwrap()).unwrap();
        let y = super::parse_wav_mono_16k(&std::fs::read(b).unwrap()).unwrap();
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
