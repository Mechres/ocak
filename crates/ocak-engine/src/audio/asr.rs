//! Speech to text: one interface over the supported model families.

use super::cohere::CohereEngine;
use super::parakeet::ParakeetEngine;
use super::qwen3::Qwen3AsrEngine;
use super::whisper::WhisperEngine;
use crate::engine::BackendKind;
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use std::path::Path;

/// A stretch of speech with its place in the recording, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrSegment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    /// ISO 639-1 code, when the model tells.
    pub language: Option<String>,
    pub segments: Vec<AsrSegment>,
    /// Length of the recording in seconds.
    pub duration: f32,
}

/// Nothing louder than -66 dB: speech models write "Thank you." for that.
pub(crate) fn is_silent(x: &[f32]) -> bool {
    x.iter().all(|v| v.abs() < 5e-4)
}

/// Whether a text repeats itself: Whisper's usual failure on music, noise and silence. OpenAI looks at how well the text
/// compresses; the share of different token triples says the same.
pub(crate) fn is_looping(t: &[u32]) -> bool {
    if t.len() < 32 {
        return false;
    }
    let all = t.len() - 2;
    let distinct: std::collections::HashSet<&[u32]> = t.windows(3).collect();
    (distinct.len() as f32) < 0.4 * all as f32
}

/// Seconds of silence that start a new segment.
const GAP_S: f32 = 2.0;

/// Bytes that a SentencePiece token writes: `▁` is a space, `<0x41>` one byte.
pub(crate) fn piece_bytes(t: &str) -> Vec<u8> {
    if let Some(b) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2) {
        if let Ok(b) = u8::from_str_radix(b, 16) {
            return vec![b];
        }
    }
    t.replace('▁', " ").into_bytes()
}

/// Joins pieces of text (start and end in seconds) into sentences: cut after `.`, `?` or `!` and at long pauses.
pub(crate) fn sentences<'a>(pieces: impl Iterator<Item = (f32, f32, &'a [u8])>) -> Vec<(f32, f32, String)> {
    let mut out: Vec<(f32, f32, Vec<u8>)> = Vec::new();
    for (a, b, p) in pieces {
        if p.is_empty() {
            continue;
        }
        let joins = out.last().is_some_and(|(_, end, text)| {
            let wide = ["。", "？", "！"].iter().any(|e| text.ends_with(e.as_bytes()));
            let done = text.ends_with(b".") || text.ends_with(b"?") || text.ends_with(b"!") || text.ends_with("…".as_bytes());
            !(wide || (p[0] == b' ' && (done || a - end > GAP_S)))
        });
        match out.last_mut() {
            Some(s) if joins => {
                s.2.extend_from_slice(p);
                // Punctuation comes late, often after the pause: it does not move the end.
                if std::str::from_utf8(p).map_or(true, |p| p.chars().any(char::is_alphanumeric)) {
                    s.1 = b;
                }
            }
            _ => out.push((a, b, p.to_vec())),
        }
    }
    out.into_iter()
        .map(|(a, b, t)| (a, b, String::from_utf8_lossy(&t).trim().to_string()))
        .filter(|s| !s.2.is_empty())
        .collect()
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
    Whisper(Box<WhisperEngine>),
    Parakeet(Box<ParakeetEngine>),
    Cohere(Box<CohereEngine>),
}

impl AsrEngine {
    /// `mmproj`: the audio projector, for models that have one. HIP runs the others on Vulkan, like the image encoders.
    pub fn load(model: &Path, mmproj: Option<&Path>, backend: BackendKind) -> Result<Self, EngineError> {
        let g = GgufFile::open(model).map_err(|e| EngineError::Gguf(e.to_string()))?;
        if g.architecture() == Some("whisper") {
            let e = WhisperEngine::load(model, backend != BackendKind::CpuAvx2)?;
            return Ok(Self::Whisper(Box::new(e)));
        }
        if g.architecture() == Some("parakeet") {
            let e = ParakeetEngine::load(model, backend != BackendKind::CpuAvx2)?;
            return Ok(Self::Parakeet(Box::new(e)));
        }
        if g.architecture() == Some("cohere_v2") {
            let e = CohereEngine::load(model, backend != BackendKind::CpuAvx2)?;
            return Ok(Self::Cohere(Box::new(e)));
        }
        let mmproj = mmproj.ok_or_else(|| EngineError::Unsupported("this speech model needs its mmproj file".into()))?;
        Ok(Self::Qwen3(Box::new(Qwen3AsrEngine::load_with_backend(model, mmproj, backend)?)))
    }

    pub fn backend_name(&self) -> String {
        match self {
            Self::Qwen3(e) => e.decoder.backend_name().to_string(),
            Self::Whisper(e) => e.backend_name().to_string(),
            Self::Parakeet(e) => e.backend_name().to_string(),
            Self::Cohere(e) => e.backend_name().to_string(),
        }
    }

    /// Transcribes 16 kHz mono samples. `language`: an ISO 639-1 code, or None to detect it.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<Transcript, EngineError> {
        match self {
            Self::Whisper(e) => e.transcribe(samples, language),
            Self::Parakeet(e) => e.transcribe(samples),
            Self::Cohere(e) => e.transcribe(samples, language),
            Self::Qwen3(e) => {
                let mut out = Transcript {
                    duration: samples.len() as f32 / 16000.0,
                    ..Default::default()
                };
                // Two minutes are about 1600 audio tokens; the context holds 4096.
                let mut at = 0usize;
                for part in split_at_pauses(samples, 120 * 16000) {
                    if is_silent(part) {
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
    fn tokens_become_sentences() {
        let run = |p: &[(&str, f32, f32)]| {
            let p: Vec<_> = p.iter().map(|(t, a, b)| (*a, *b, piece_bytes(t))).collect();
            sentences(p.iter().map(|(a, b, t)| (*a, *b, &t[..])))
        };
        let s = run(&[
            ("▁Hel", 0.0, 0.1),
            ("lo", 0.1, 0.4),
            (".", 0.8, 0.9),
            ("", 0.9, 1.0),
            ("▁You", 1.6, 2.0),
            ("?", 2.0, 2.1),
            ("▁You", 8.0, 8.1),
        ]);
        let texts: Vec<&str> = s.iter().map(|s| s.2.as_str()).collect();
        assert_eq!(texts, ["Hello.", "You?", "You"]);
        assert_eq!((s[0].1, s[1].0), (0.4, 1.6));
        // A long pause, text without spaces, and a letter in two byte tokens.
        assert_eq!(run(&[("▁a", 0.0, 0.1), ("▁b", 0.2, 0.3), ("▁c", 5.0, 5.1)]).len(), 2);
        assert_eq!(run(&[("好。", 0.0, 0.1), ("好", 0.2, 0.3)]).len(), 2);
        assert_eq!(run(&[("▁<", 0.0, 0.1), ("<0xC3>", 0.0, 0.1), ("<0xA9>", 0.0, 0.1)])[0].2, "<é");
    }
}
