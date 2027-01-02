//! Which drafter file (DFlash, or the draft head of Neutrino-2) belongs to which model, and whether Ocak can draft with it.
use crate::config::ModelConfig;
use crate::engine::{effective_backend, BackendKind};
use ocak_gguf::GgufFile;
use std::path::{Path, PathBuf};

/// Whether a file name is a drafter's: `dflash-<model>-<quant>.gguf`, `<model>-DFlash2-<quant>.gguf`, `<model>-DSpark-*.gguf` or `neutrino-2-draft.gguf`.
fn is_drafter_name(lower: &str) -> bool {
    lower.starts_with("dflash-") || lower.contains("-dflash") || lower.contains("-dspark") || neutrino_draft(lower).is_some()
}

/// The model that a draft head of Neutrino is for, from its file name.
fn neutrino_draft(lower: &str) -> Option<&str> {
    lower
        .split_once("-draft")
        .map(|(base, _)| base)
        .filter(|b| b.starts_with("neutrino-"))
}

/// Whether the drafter file `drafter` belongs to the model file stem `model` (both lower case). `<model>-dflash2-*` names
/// the model it was made for, which the stem must start with; `dflash-*` has to contain the stem's first three parts
/// (`Muse-Glimmer-1.5-30B-INT4-Q4_K` -> `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`).
fn drafter_fits(drafter: &str, model: &str) -> bool {
    let name = drafter.strip_prefix("dflash-").unwrap_or(drafter);
    if let Some(base) = name
        .split_once("-dflash")
        .or_else(|| name.split_once("-dspark"))
        .map(|(base, _)| base)
        .or(neutrino_draft(name))
    {
        return !base.is_empty()
            && model
                .strip_prefix(base)
                .is_some_and(|r| r.is_empty() || r.starts_with(['-', '.', '_']));
    }
    let prefix = model.split('-').take(3).collect::<Vec<_>>().join("-");
    drafter.starts_with("dflash-") && !prefix.is_empty() && name.contains(&prefix)
}

/// The drafter for the model file `model` among `files` (names without folders, and sizes): the smallest and so fastest one.
pub fn pick<'a>(files: impl Iterator<Item = (&'a str, u64)>, model: &str) -> Option<&'a str> {
    let model = model.to_ascii_lowercase();
    let stem = model.strip_suffix(".gguf").unwrap_or(&model);
    if is_drafter_name(stem) {
        return None;
    }
    files
        .filter(|(name, _)| {
            let name = name.to_ascii_lowercase();
            name.ends_with(".gguf") && drafter_fits(&name, stem)
        })
        .min_by_key(|&(name, size)| (size, name))
        .map(|(name, _)| name)
}

/// The drafter on disk that belongs to `model_path`: next to it, else in a folder named after a drafter, since a drafter
/// with a repository of its own is downloaded into its own folder.
pub(crate) fn find(model_path: &Path) -> Option<PathBuf> {
    let model = model_path.file_name()?.to_str()?;
    let dir = model_path.parent()?;
    let in_dir = |d: &Path| {
        let files: Vec<(String, u64)> = std::fs::read_dir(d)
            .ok()?
            .flatten()
            .filter_map(|e| Some((e.file_name().into_string().ok()?, std::fs::metadata(e.path()).ok()?.len())))
            .collect();
        pick(files.iter().map(|(n, s)| (n.as_str(), *s)), model).map(|n| d.join(n))
    };
    in_dir(dir).or_else(|| {
        let mut folders: Vec<PathBuf> = [Some(dir), dir.parent()]
            .into_iter()
            .flatten()
            .filter_map(|d| std::fs::read_dir(d).ok())
            .flat_map(|d| d.flatten())
            .filter(|e| e.file_name().to_string_lossy().to_ascii_lowercase().contains("dflash"))
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        folders.sort();
        folders.iter().find_map(|d| in_dir(d))
    })
}

/// Whether Ocak can draft with DFlash for this model: the standard Vulkan executor does.
pub(crate) fn supported(cfg: &ModelConfig, backend: BackendKind) -> bool {
    matches!(backend, BackendKind::Vulkan) && !cfg.spec().custom_exec && (!cfg.is_hybrid || cfg.arch == "lfm3")
}

/// The file and repository of a drafter that Ocak was measured to be faster with, for a model that has none next to it.
#[cfg(any(feature = "vulkan", test))]
pub(crate) fn known_for(arch: &str, n_embd: usize, n_layer: usize) -> Option<(&'static str, &'static str)> {
    match (arch, n_embd, n_layer) {
        ("muse-glimmer", 6656, 52) => Some(("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "unsloth/Muse-Glimmer-1.5-30B-GGUF")),
        ("lfm3", 2048, 24) => Some(("LFM3-1.7B-DFlash2-Q4_0.gguf", "LiquidAI/LFM3-1.7B-DFlash2-GGUF")),
        _ => None,
    }
}

/// Says so when a model runs without the drafter that it could have.
#[cfg(feature = "vulkan")]
pub(crate) fn note_missing(cfg: &ModelConfig) {
    if std::env::var("OCAK_DFLASH").is_ok_and(|v| v == "0") {
        return;
    }
    if let Ok(p) = std::env::var("OCAK_DFLASH_MODEL") {
        eprintln!("ocak: OCAK_DFLASH_MODEL: there is no file {p}");
    } else if let Some((file, repo)) = known_for(&cfg.arch, cfg.n_embd, cfg.n_layer) {
        eprintln!("ocak: this model can answer faster with its drafter: put {file} from {repo} next to it");
    }
}

/// Whether `drafter` can draft for `model` here. Both may be headers only.
pub fn usable(model: &GgufFile, drafter: &GgufFile, backend: BackendKind) -> bool {
    let Ok(cfg) = ModelConfig::from_gguf(model) else { return false };
    let backend = effective_backend(model, &cfg, backend, false);
    #[cfg(feature = "vulkan")]
    if cfg.arch == "inkling2_loop" {
        return matches!(backend, BackendKind::Vulkan)
            && crate::neutrino::is_packed(model)
            && crate::neutrino::draft::is_draft_head(drafter, cfg.n_embd);
    }
    supported(&cfg, backend) && drafter.architecture() == Some("dflash") && drafter.arch_u64("embedding_length") == Some(cfg.n_embd as u64)
}

#[cfg(test)]
mod tests {
    use super::{drafter_fits, find, is_drafter_name, pick};

    #[test]
    fn drafters_go_with_their_model() {
        let muse = "dflash-muse-glimmer-1.5-30b-q4_k_m.gguf";
        assert!(drafter_fits(muse, "muse-glimmer-1.5-30b-int4-q4_k"));
        assert!(!drafter_fits(muse, "lfm3-1.7b-q4_k_m"));
        for d in ["lfm3-1.7b-dflash2-q8_0.gguf", "dflash-lfm3-1.7b-dflash2-q8_0.gguf"] {
            assert!(drafter_fits(d, "lfm3-1.7b-q4_k_m"));
            assert!(drafter_fits(d, "lfm3-1.7b-ad-q6_k"));
            assert!(drafter_fits(d, "lfm3-1.7b"));
            assert!(!drafter_fits(d, "lfm3-vl-2b-q4_k_m"));
            assert!(!drafter_fits(d, "lfm3-1.7bx-q4_k_m"));
        }
        assert!(!drafter_fits("lfm3-1.7b-q8_0.gguf", "lfm3-1.7b-q4_k_m"));
        assert!(drafter_fits("spark-x2.6-4b-dspark-q4_k_m.gguf", "spark-x2.6-4b-q8_0"));
        assert!(!drafter_fits("spark-x2.6-4b-dspark-q4_k_m.gguf", "muse-glimmer-1.5-30b-iq3_xxs"));
        assert!(is_drafter_name("spark-x2.6-4b-dspark.gguf"));
        for m in ["neutrino-2-trellis", "neutrino-2-packed"] {
            assert!(drafter_fits("neutrino-2-draft.gguf", m));
        }
        assert!(!drafter_fits("neutrino-2-draft.gguf", "neutrino-3-packed"));
        assert!(!is_drafter_name("qwen3-0.6b-draft") && is_drafter_name("neutrino-2-draft"));
    }

    #[test]
    fn a_suggested_drafter_would_be_found() {
        for (arch, n_embd, n_layer, model) in [
            ("muse-glimmer", 6656, 52, "muse-glimmer-1.5-30b-int4-q4_k"),
            ("lfm3", 2048, 24, "lfm3-1.7b-q4_k_m"),
        ] {
            let (file, _) = super::known_for(arch, n_embd, n_layer).unwrap();
            assert!(drafter_fits(&file.to_ascii_lowercase(), model), "{file}");
        }
        assert!(super::known_for("qwen3", 2048, 28).is_none());
    }

    #[test]
    fn picks_the_smallest_matching_file() {
        let files = [
            ("dflash-Muse-Glimmer-1.5-30B-BF16.gguf", 50),
            ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 18),
            ("dflash-Other-1-7B-Q4_K_M.gguf", 5),
            ("Muse-Glimmer-1.5-30B-Q2_K.gguf", 10),
        ];
        let p = |m| pick(files.iter().copied(), m);
        assert_eq!(
            p("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
            Some("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        );
        assert_eq!(
            p("Muse-Glimmer-1.5-30B-Q8_0-00001-of-00002.gguf"),
            Some("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        );
        assert_eq!(p("LFM3-1.7B-Q4_K_M.gguf"), None);
        assert_eq!(p("dflash-Muse-Glimmer-1.5-30B-BF16.gguf"), None);
    }

    #[test]
    fn finds_a_drafter_downloaded_from_its_own_repository() {
        let root = std::env::temp_dir().join(format!("ocak-drafter-{}", std::process::id()));
        let model = root.join("LiquidAI_LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf");
        let own = root.join("LiquidAI_LFM3-1.7B-DFlash2-GGUF/LFM3-1.7B-DFlash2-Q4_0.gguf");
        let other = root.join("unrelated/LFM3-1.7B-DFlash2-Q8_0.gguf");
        for f in [&model, &own, &other] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "x").unwrap();
        }
        assert_eq!(find(&model), Some(own.clone()));
        let next_to_it = model.with_file_name("LFM3-1.7B-DFlash2-Q8_0.gguf");
        std::fs::write(&next_to_it, "xyz").unwrap();
        assert_eq!(find(&model), Some(next_to_it));
        std::fs::remove_dir_all(&root).ok();
    }
}
