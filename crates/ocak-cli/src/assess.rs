//! `ocak assess`: will a model fit this machine, with which context, and where do its weights go?

use anyhow::{bail, Context, Result};
use ocak_engine::fit::{self, FitReport, FreeMem, Verdict};
use ocak_engine::BackendKind;
use std::path::{Path, PathBuf};

/// Whether `model` names something to look up on Hugging Face (`owner/repo[:QUANT]`, `owner/repo/file.gguf`) or a URL,
/// rather than a local file or model id.
fn is_remote(model: &str) -> bool {
    if model.starts_with("https://") || model.starts_with("http://") {
        return true;
    }
    let path = model.split(':').next().unwrap_or(model);
    let parts: Vec<&str> = path.split('/').collect();
    let gguf = path.to_ascii_lowercase().ends_with(".gguf");
    !model.contains('\\')
        && !parts.iter().any(|p| p.is_empty() || p.starts_with(['.', '~']))
        && if gguf { parts.len() >= 3 } else { parts.len() == 2 }
}

/// A model file: an existing path, else the id (exact, else a unique case-insensitive substring) of a model in
/// `models_dir`, as `ocak inspect` lists them.
pub fn resolve(model: &str, models_dir: &Path) -> Result<PathBuf> {
    let p = Path::new(model);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    let all: Vec<_> = ocak_gguf::catalog::scan(&[models_dir.to_path_buf()])
        .into_iter()
        // Not draft heads either: `dflash-*` speculative-decoding models go with their target.
        .filter(|e| !e.is_mmproj && !e.id.to_ascii_lowercase().starts_with("dflash"))
        .collect();
    if let Some(e) = all.iter().find(|e| e.id.eq_ignore_ascii_case(model)) {
        return Ok(e.path.clone());
    }
    let want = model.to_ascii_lowercase();
    let hits: Vec<_> = all.iter().filter(|e| e.id.to_ascii_lowercase().contains(&want)).collect();
    match hits.as_slice() {
        [e] => Ok(e.path.clone()),
        [] => bail!(
            "no model file or model in {} matches '{model}' (ocak inspect lists them; ocak pull downloads one)",
            models_dir.display()
        ),
        _ => bail!(
            "'{model}' matches several models: {}",
            hits.iter().map(|e| e.id.as_str()).collect::<Vec<_>>().join(", ")
        ),
    }
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

fn verdict_line(r: &FitReport) -> String {
    match r.verdict {
        Verdict::Fits => "fits in VRAM".into(),
        Verdict::FitsExpertsInHost => format!(
            "fits, with the experts of {} of {} MoE layers in system RAM (decode is slower than fully on the GPU)",
            r.host_expert_layers, r.moe_layers
        ),
        Verdict::FitsExpertsStreamed => {
            "fits: the dense part stays in VRAM, the experts stream from system RAM through a VRAM cache".into()
        }
        Verdict::LayersInHost if r.cpu_ffn_bytes > 0 => format!(
            "larger than free VRAM: {} of the weights stay in system RAM, and the CPU helps with them (much slower than all in VRAM)",
            gib(r.cpu_ffn_bytes)
        ),
        Verdict::LayersInHost if r.host_layers > 0 => format!(
            "larger than free VRAM: {} of {} layers run from system RAM (much slower)",
            r.host_layers, r.dense_layers
        ),
        Verdict::LayersInHost => {
            "larger than free VRAM: the last layers run from system RAM (much slower; a smaller quant or model fits better)".into()
        }
        Verdict::Cpu => "runs on the CPU from system RAM".into(),
        Verdict::TooBig => "too big for this machine: it exceeds VRAM and system RAM together".into(),
    }
}

pub fn print(r: &FitReport, name: &str) {
    println!("{name}");
    println!("  architecture   {} ({} backend)", r.arch, r.backend);
    println!("  file           {}", gib(r.file_bytes));
    let mem = |v: Option<u64>| v.map_or("unknown".to_string(), gib);
    if r.backend != "cpu" {
        println!("  free VRAM      {}", mem(r.free_vram));
    }
    println!("  free RAM       {}", mem(r.host_available));
    if r.backend != "cpu" {
        println!(
            "  in VRAM        {} weights + {} KV cache ({})",
            gib(r.vram_weight_bytes),
            gib(r.kv_bytes),
            r.kv_format
        );
    }
    println!(
        "  context        {} tokens (asked {}, trained {}, most that fits {})",
        r.ctx, r.requested_ctx, r.n_ctx_train, r.max_fit_ctx
    );
    println!("  verdict        {}", verdict_line(r));
    for n in &r.notes {
        println!("  note           {n}");
    }
}

pub struct AssessOpts {
    pub backend: BackendKind,
    pub ctx: usize,
    pub vram_gib: Option<f64>,
    pub json: bool,
    pub token: Option<String>,
}

pub fn run(model: &str, models_dir: &Path, o: AssessOpts) -> Result<()> {
    let g = if !Path::new(model).exists() && is_remote(model) {
        crate::hf::remote_model(model, o.token)?
    } else {
        let path = resolve(model, models_dir)?;
        ocak_gguf::GgufFile::open(&path).with_context(|| format!("reading {}", path.display()))?
    };
    let mut free = FreeMem::now(o.backend);
    if let Some(v) = o.vram_gib {
        free.vram = Some((v * (1u64 << 30) as f64) as u64);
        free.uma = false;
    }
    let r = fit::assess(&g, o.backend, o.ctx, free).map_err(|e| anyhow::anyhow!("{e}"))?;
    if o.json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        let name = ocak_gguf::split_name(&g.path)
            .map(|(prefix, _, _)| prefix)
            .or_else(|| g.path.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| model.to_string());
        print(&r, &name);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::is_remote;

    #[test]
    fn remote_specs_are_told_from_local_paths() {
        for m in [
            "unsloth/Qwen3-4B-GGUF",
            "unsloth/Qwen3-4B-GGUF:Q8_0",
            "a/b/sub/x.gguf",
            "https://huggingface.co/a/b/x.gguf",
        ] {
            assert!(is_remote(m), "{m}");
        }
        for m in [
            "Qwen3-4B",
            "x.gguf",
            "models/x.gguf",
            "./a/b.gguf",
            "../a/b/c.gguf",
            "/m/a/x.gguf",
            "~/m/x.gguf",
            "C:\\m\\x.gguf",
        ] {
            assert!(!is_remote(m), "{m}");
        }
    }
}
