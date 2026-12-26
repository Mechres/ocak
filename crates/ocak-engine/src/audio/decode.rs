//! Audio files to 16 kHz mono samples: WAV with a parser of our own, the other formats through symphonia and
//! `opus-decoder`.

use super::resample::resample;
use crate::exec::EngineError;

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

#[cfg(test)]
mod tests {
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
}
