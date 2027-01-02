//! Model discovery across model directories.
use crate::digest::cached_sha256;
use crate::gguf::GgufFile;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    pub id: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub arch: String,
    pub quant_summary: String,
    pub n_layers: u64,
    pub n_ctx_train: u64,
    pub sha256: Option<String>,
    /// A companion file, not a model to load or chat with: a vision / audio projector (`mmproj-*`, arch `clip`, or `is_audio_projector`), a
    /// DFlash drafter (arch `dflash`) or a speculative-decoding head (`mtp-*.gguf`), both loaded next to their model. Only files whose name starts with `mtp-`
    /// count as heads: models with "mtp" elsewhere in the name carry their own NextN layer and are full models.
    pub is_mmproj: bool,
    /// Scores documents for a query (`cls.output`), and cannot chat.
    pub is_reranker: bool,
    /// Answers typed questions with its label tokens (`/v1/systemone`).
    pub is_decision: bool,
}

/// Architectures that only turn speech into text. They run from one file and cannot chat.
pub fn is_speech_arch(arch: &str) -> bool {
    matches!(arch, "whisper" | "parakeet" | "cohere_v2")
}

/// Architectures that turn text into speech. They cannot chat.
pub fn is_tts_arch(arch: &str) -> bool {
    arch == "kokoro"
}

/// Architectures that read a text at once and give an embedding or a score (`text_encoder`). They cannot chat.
pub fn is_encoder_arch(arch: &str) -> bool {
    matches!(arch, "bert" | "nomic-bert" | "gemma-embedding" | "gemma-embedding2")
}

/// Whether a model is for speech to text: by its architecture, or by the word `asr` in its name (Qwen3-ASR's decoder has
/// a chat model's architecture).
pub fn is_speech_model(id: &str, arch: &str) -> bool {
    is_speech_arch(arch) || id.split(|c: char| !c.is_alphanumeric()).any(|w| w.eq_ignore_ascii_case("asr"))
}

impl CatalogEntry {
    pub fn is_speech(&self) -> bool {
        !self.is_mmproj && is_speech_model(&self.id, &self.arch)
    }

    pub fn is_tts(&self) -> bool {
        !self.is_mmproj && is_tts_arch(&self.arch)
    }

    pub fn is_encoder(&self) -> bool {
        !self.is_mmproj && is_encoder_arch(&self.arch)
    }
}

/// Whether a file is the audio encoder of MiniCPM-o: Whisper's encoder and a projector into the chat model, without a decoder.
pub fn is_audio_projector(g: &GgufFile) -> bool {
    g.architecture() == Some("whisper") && g.tensor("audio_projector.linear1.weight").is_some()
}

/// What the files of a repository's subfolder are when it keeps the parts of a multimodal model there, as OpenBMB does for
/// MiniCPM-o: `mmproj` (pictures), `audio` (audio input) or `speech` (speech output). None for models.
pub fn companion_folder(path: &str) -> Option<&'static str> {
    match path.split_once('/')?.0 {
        "vision" => Some("mmproj"),
        "audio" => Some("audio"),
        d if SPEECH_FOLDERS.contains(&d) => Some("speech"),
        _ => None,
    }
}

/// The subfolders with MiniCPM-o's speech output. They are kept next to the model as they are: their files have names like
/// `encoder.gguf`.
const SPEECH_FOLDERS: [&str; 2] = ["tts", "token2wav-gguf"];

/// Whether a file in one of these folders belongs to the voice. Other models may be in a folder of that name too.
fn is_speech_file(path: &Path) -> bool {
    let name = |p: Option<&std::ffi::OsStr>| p.and_then(|n| n.to_str()).unwrap_or("").to_string();
    let file = name(path.file_name());
    match name(path.parent().and_then(|d| d.file_name())).as_str() {
        "tts" => file.contains("-tts-") || file.contains("-projector-"),
        "token2wav-gguf" => {
            ["encoder", "flow_matching", "flow_extra", "causal_hift", "prompt_cache"].contains(&file.trim_end_matches(".gguf"))
        }
        _ => false,
    }
}

/// The subfolder in which a file of a repository is saved (see `SPEECH_FOLDERS`); None for all others.
pub fn kept_folder(path: &str) -> Option<&'static str> {
    let dir = path.split_once('/')?.0;
    SPEECH_FOLDERS.into_iter().find(|d| *d == dir)
}

fn quant_summary(g: &GgufFile) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for t in &g.tensors {
        if t.n_dims < 2 {
            continue;
        }
        let n = t.ty.name();
        match counts.iter_mut().find(|(k, _)| *k == n) {
            Some(c) => c.1 += 1,
            None => counts.push((n, 1)),
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    counts.iter().map(|(k, c)| format!("{k}x{c}")).collect::<Vec<_>>().join(",")
}

pub fn describe(path: &Path) -> Option<CatalogEntry> {
    // A split model is one entry: its first part, named without the `-00001-of-0000N` suffix; the other parts are not
    // models of their own. Without all its parts it is not listed.
    let id = match crate::gguf::split_name(path) {
        Some((_, no, _)) if no > 1 => return None,
        Some((prefix, 1, count)) if count > 1 => prefix,
        _ => path.file_stem()?.to_string_lossy().to_string(),
    };
    let g = GgufFile::open(path).ok()?;
    let is_mmproj =
        id.starts_with("mmproj") || id.starts_with("mtp-") || matches!(g.architecture(), Some("clip" | "dflash")) || is_audio_projector(&g);
    Some(CatalogEntry {
        id,
        path: path.to_path_buf(),
        size_bytes: g.file_len(),
        arch: g.architecture().unwrap_or("?").to_string(),
        quant_summary: quant_summary(&g),
        is_decision: g.arch_str("decision.type").is_some(),
        is_reranker: !is_mmproj && g.tensor("cls.output.weight").is_some(),
        n_layers: g.arch_u64("block_count").unwrap_or(0),
        n_ctx_train: g.arch_u64("context_length").unwrap_or(0),
        sha256: cached_sha256(path),
        is_mmproj,
    })
}

/// Scans `dirs` for `*.gguf` (top level plus one subdirectory level, e.g. `Qwen3-ASR-1.7B/`).
pub fn scan(dirs: &[PathBuf]) -> Vec<CatalogEntry> {
    let mut out = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(d) else { continue };
        let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let mut files = Vec::new();
            if p.is_dir() {
                if let Ok(sub) = std::fs::read_dir(&p) {
                    let mut sp: Vec<_> = sub.filter_map(|e| e.ok()).map(|e| e.path()).collect();
                    sp.sort();
                    files.extend(sp);
                }
            } else {
                files.push(p);
            }
            for f in files {
                if f.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && !is_speech_file(&f) {
                    if let Some(e) = describe(&f) {
                        out.push(e);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_voice_is_hidden_in_its_folders() {
        for voice in [
            "m/tts/MiniCPM-o-5_5-tts-F16.gguf",
            "m/tts/MiniCPM-o-5_5-projector-F16.gguf",
            "m/token2wav-gguf/encoder.gguf",
            "m/token2wav-gguf/causal_hift.gguf",
        ] {
            assert!(is_speech_file(Path::new(voice)), "{voice}");
        }
        for model in [
            "m/tts/Qwen3-1.7B-Q4_K_M.gguf",
            "m/token2wav-gguf/Qwen3-1.7B-Q4_K_M.gguf",
            "m/encoder.gguf",
            "encoder.gguf",
        ] {
            assert!(!is_speech_file(Path::new(model)), "{model}");
        }
    }
}
