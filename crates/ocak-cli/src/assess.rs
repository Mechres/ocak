//! `ocak assess`: will a model fit this machine, with which context, and where do its weights go?

use anyhow::{bail, Context, Result};
use ocak_engine::fit::{self, FitReport, Verdict};
use ocak_engine::BackendKind;
use std::path::{Path, PathBuf};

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
        Verdict::LayersInHost => {
            "larger than free VRAM: the last layers run from system RAM (much slower; a smaller quant or model fits better)".into()
        }
        Verdict::Cpu => "runs on the CPU from system RAM".into(),
        Verdict::TooBig => "larger than free system RAM too: weights would page from disk (very slow; pick a smaller quant)".into(),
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

pub fn run(model: &str, models_dir: &Path, backend: BackendKind, ctx: usize, vram_gib: Option<f64>, json: bool) -> Result<()> {
    let path = resolve(model, models_dir)?;
    let g = ocak_gguf::GgufFile::open(&path).with_context(|| format!("reading {}", path.display()))?;
    let free = match vram_gib {
        Some(v) => Some((v * (1u64 << 30) as f64) as u64),
        None => fit::free_vram(backend),
    };
    let r = fit::assess(&g, backend, ctx, free).map_err(|e| anyhow::anyhow!("{e}"))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        let name = ocak_gguf::gguf::split_name(&path)
            .map(|(prefix, _, _)| prefix)
            .or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| model.to_string());
        print(&r, &name);
    }
    Ok(())
}
