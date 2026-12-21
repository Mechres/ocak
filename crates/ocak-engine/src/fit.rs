//! Will a model fit? An estimate from the GGUF header and the free memory, made with the same memory plan
//! `Engine::load` uses (`engine::plan_memory`), without loading any weights.

use crate::config::ModelConfig;
use crate::engine::{effective_backend, load_free_vram, plan_memory, BackendKind};
use crate::EngineError;
use ocak_gguf::GgufFile;
use serde::Serialize;

/// Reserve `VkExec` keeps next to the weights before it moves dense layers to host memory.
const DENSE_RESERVE: u64 = 1 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Weights and KV cache fit in free VRAM.
    Fits,
    /// Fits with the routed experts of some MoE layers in host memory (decode is slower).
    FitsExpertsInHost,
    /// Routed experts stream from host memory through a VRAM cache (qwen4exp, nemochonk).
    FitsExpertsStreamed,
    /// A dense model larger than free VRAM: its last layers run from host memory (much slower).
    LayersInHost,
    /// Runs on the CPU from system RAM.
    Cpu,
    /// Larger than the available system RAM as well: the OS pages weights from disk (very slow).
    TooBig,
}

#[derive(Debug, Clone, Serialize)]
pub struct FitReport {
    pub arch: String,
    /// Backend the load would use (HIP falls back to Vulkan for some models): "vulkan", "hip" or "cpu".
    pub backend: &'static str,
    pub file_bytes: u64,
    pub free_vram: Option<u64>,
    pub host_available: Option<u64>,
    pub n_ctx_train: usize,
    pub requested_ctx: usize,
    /// Context a load with `requested_ctx` would get.
    pub ctx: usize,
    /// Largest context that fits (asked for the training context).
    pub max_fit_ctx: usize,
    /// MoE layers with routed experts, and how many of them keep their experts in host memory.
    pub moe_layers: usize,
    pub host_expert_layers: usize,
    /// Weight bytes held in VRAM (estimate).
    pub vram_weight_bytes: u64,
    pub kv_bytes: u64,
    pub kv_format: &'static str,
    pub verdict: Verdict,
    pub notes: Vec<String>,
}

/// Free system RAM, when the platform reports it.
pub fn host_available() -> Option<u64> {
    match ocak_sysfs::amdgpu::host_memory().available_bytes {
        0 => None,
        a => Some(a),
    }
}

/// Free GPU memory the loader would budget against on `backend`.
pub fn free_vram(backend: BackendKind) -> Option<u64> {
    load_free_vram(backend)
}

fn fmt_gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

fn moe_layers(g: &GgufFile, arch: &str) -> usize {
    if arch == "inkling2_loop" {
        return g.arch_u64("block_count").unwrap_or(0) as usize;
    }
    (0..512)
        .filter(|i| {
            g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() || g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")).is_some()
        })
        .count()
}

/// Fit of `g` on `backend` with a `req_ctx`-token context. `free_vram`: the free GPU memory to plan with (None: unknown,
/// as the loader treats it).
pub fn assess(g: &GgufFile, backend: BackendKind, req_ctx: usize, free_vram: Option<u64>) -> Result<FitReport, EngineError> {
    let cfg = ModelConfig::from_gguf(g)?;
    let backend = effective_backend(g, &cfg, backend, false);
    let gpu = !matches!(backend, BackendKind::CpuAvx2);
    let free_vram = if gpu { free_vram } else { None };
    let plan = plan_memory(g, &cfg, backend, req_ctx, 0, free_vram, false)?;
    let widest = plan_memory(g, &cfg, backend, cfg.n_ctx_train.max(req_ctx), 0, free_vram, false)?;
    let file = g.file_len();
    let host = host_available();
    let moe = moe_layers(g, &cfg.arch);
    let mut notes = Vec::new();
    // These executors place routed experts themselves: VRAM as far as it goes, the rest in host memory behind a VRAM
    // cache of hot experts.
    let streamed =
        matches!(backend, BackendKind::Vulkan) && (cfg.arch == "qwen4exp" || cfg.arch == "nemochonk" || cfg.arch.starts_with("nemotron_h"));
    // File size less host-side experts; for a dense model that spills, the share VRAM keeps; for qwen4exp its minimum
    // resident set.
    let vram_weights = if streamed && cfg.arch != "qwen4exp" {
        free_vram.map_or(file, |f| f.saturating_sub(DENSE_RESERVE).min(file))
    } else {
        plan.weight_bytes.min(file)
    };
    let host_bytes = if gpu { file.saturating_sub(vram_weights) } else { file };
    let has_experts = moe > 0 || streamed;
    let verdict = if host.is_some_and(|h| host_bytes > h) && !has_experts {
        Verdict::TooBig
    } else if !gpu {
        Verdict::Cpu
    } else if streamed {
        Verdict::FitsExpertsStreamed
    } else if plan.n_cpu_moe > 0 && moe > 0 {
        Verdict::FitsExpertsInHost
    } else if cfg.moe.is_none() && free_vram.is_some_and(|f| file + DENSE_RESERVE > f) {
        Verdict::LayersInHost
    } else {
        Verdict::Fits
    };
    if has_experts && host.is_some_and(|h| host_bytes > h) {
        notes.push(format!(
            "the {} kept in system RAM exceed the free RAM: rarely used experts are read from disk when needed",
            fmt_gib(host_bytes)
        ));
    }
    if free_vram.is_none() && gpu {
        notes.push("free VRAM unknown: the estimate assumes everything fits".into());
    }
    if plan.max_ctx < req_ctx.min(cfg.n_ctx_train.max(2048)) {
        notes.push(format!("a {req_ctx}-token context does not fit; a load gets {}", plan.max_ctx));
    }
    if req_ctx > cfg.n_ctx_train.max(2048) {
        notes.push(format!(
            "the model was trained for {} tokens; the context is capped there",
            cfg.n_ctx_train
        ));
    }
    if plan.page_bytes == 0 && gpu {
        notes.push(format!("{} sizes its KV cache itself: the context is not checked here", cfg.arch));
    }
    Ok(FitReport {
        arch: cfg.arch.clone(),
        backend: match backend {
            BackendKind::Vulkan => "vulkan",
            BackendKind::Hip => "hip",
            BackendKind::CpuAvx2 => "cpu",
        },
        file_bytes: file,
        free_vram,
        host_available: host,
        n_ctx_train: cfg.n_ctx_train,
        requested_ctx: req_ctx,
        ctx: plan.max_ctx,
        max_fit_ctx: widest.max_ctx,
        moe_layers: moe,
        host_expert_layers: if moe > 0 { plan.n_cpu_moe.min(moe) } else { 0 },
        vram_weight_bytes: vram_weights,
        kv_bytes: plan.kv_bytes + plan.fixed_kv_bytes,
        kv_format: plan.kv_format,
        verdict,
        notes,
    })
}
