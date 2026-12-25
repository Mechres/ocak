//! Speech to text: one interface over the supported model families.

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
}

impl AsrEngine {
    /// `mmproj`: the audio projector, for models that have one. HIP runs Whisper and Parakeet on Vulkan, like the image encoders.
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
}
