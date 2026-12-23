//! Will a model fit? An estimate from the GGUF header and the free memory, made with the same memory plan
//! `Engine::load` uses (`engine::plan_memory`), without loading any weights.

use crate::config::ModelConfig;
use crate::engine::{effective_backend, load_free_vram, plan_memory, BackendKind};
use crate::EngineError;
use ocak_gguf::{GgufFile, TensorInfo};
use serde::Serialize;

/// Whether `VkExec` leaves this embedding table in host memory: read a row per token, it is not worth its VRAM.
/// `OCAK_EMBD_VRAM=1` keeps them on the device.
pub(crate) fn table_in_host(cfg: &ModelConfig, t: &TensorInfo) -> bool {
    let gathered_only = t.name == "per_layer_token_embd.weight" || (t.name == "token_embd.weight" && !cfg.tied_output);
    gathered_only && t.n_bytes >= (64 << 20) && std::env::var("OCAK_EMBD_VRAM").is_err()
}

/// What a dense model needs in VRAM on `VkExec`, which moves its last layers to host memory when that is too much.
pub(crate) struct DenseLayout {
    /// Weights outside the layers, less the tables in host memory.
    fixed: u64,
    /// Weights of each layer.
    layers: Vec<u64>,
    /// The FFN matrices' part of each.
    ffn: Vec<u64>,
    /// KV cache, as it is allocated.
    kv: u64,
    n_layer: usize,
}

impl DenseLayout {
    pub(crate) fn new(g: &GgufFile, cfg: &ModelConfig, swa: Option<&crate::swa_pool::SwaPlan>, n_pages: usize) -> Self {
        let mut layers = vec![0; cfg.n_layer_phys];
        let mut ffn = vec![0; cfg.n_layer_phys];
        let mut fixed = 0;
        for t in &g.tensors {
            match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                Some((i, name)) => {
                    let i = i.parse().unwrap_or(usize::MAX);
                    if let Some(l) = layers.get_mut(i) {
                        *l += t.n_bytes;
                        if matches!(name, "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight") {
                            ffn[i] += t.n_bytes;
                        }
                    }
                }
                None if table_in_host(cfg, t) => {}
                None => fixed += t.n_bytes,
            }
        }
        let kv = if std::env::var("OCAK_KV_GTT").is_ok() {
            0
        } else {
            cfg.kv_layer_dims()
                .into_iter()
                .enumerate()
                .map(|(i, (nkv, hd))| {
                    let pages = match swa {
                        Some(p) if p.layer_swa.get(i).copied().unwrap_or(false) => p.pool_pages(),
                        _ => n_pages,
                    };
                    (pages * ocak_vk::kv_page_words(nkv, hd)) as u64 * 4
                })
                .sum()
        };
        Self {
            fixed,
            layers,
            ffn,
            kv,
            n_layer: cfg.n_layer,
        }
    }

    /// VRAM kept free on a discrete GPU for the KV cache, activations and driver overhead. `OCAK_VRAM_RESERVE_MB`
    /// overrides the whole reserve. (A fixed 2.5 GiB pushed a 10.1 GiB model off a 12 GB card even with a small
    /// context, where the real need beyond the weights was about 0.55 GiB in total.)
    pub(crate) fn reserve(&self) -> u64 {
        std::env::var("OCAK_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(self.kv + (512u64 << 20), |mb| mb << 20)
    }

    /// The first layer whose weights stay in host memory; the model's layer count when all fit.
    pub(crate) fn first_host_layer(&self, free: u64, reserve: u64) -> usize {
        let mut left = free.saturating_sub(self.fixed).saturating_sub(reserve);
        for (i, &b) in self.layers.iter().enumerate() {
            if b > left {
                return i;
            }
            left -= b;
        }
        self.n_layer
    }

    /// How many of the `n_ff` FFN neurons of each of the last `n` layers stay in host memory when everything else is in
    /// VRAM, in steps of 256; `None` when that is not enough. For `OCAK_CPU_FFN`.
    pub(crate) fn host_neurons(&self, free: u64, reserve: u64, n: usize, n_ff: usize) -> Option<usize> {
        let over = (self.fixed + reserve + self.layers.iter().sum::<u64>()).saturating_sub(free);
        let ffn: u64 = self.ffn.iter().rev().take(n).sum();
        let steps = (n_ff / 256) as u64;
        let k = (over * steps).div_ceil(ffn.max(1));
        (n_ff.is_multiple_of(256) && k <= steps).then_some(k as usize * 256)
    }

    /// Weight bytes in VRAM with the layers from `first` on in host memory.
    fn vram_weights(&self, first: usize) -> u64 {
        self.fixed + self.layers.iter().take(first).sum::<u64>()
    }
}

/// Whether `ocak shrink` is of use for this model: dense, on the generic executor. MoE models keep their experts in
/// host memory at little cost, and the custom executors do not take every weight type.
pub fn can_shrink(g: &GgufFile) -> Result<bool, EngineError> {
    let cfg = ModelConfig::from_gguf(g)?;
    Ok(cfg.moe.is_none() && !cfg.spec().custom_exec)
}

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
    /// The part outside VRAM exceeds system RAM as well: a load fails, or (CPU) pages weights from disk all the time.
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
    /// Layers of a dense model, and how many of them run from host memory (Vulkan).
    pub dense_layers: usize,
    pub host_layers: usize,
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

/// Memory to plan a load with; `None` where it is unknown.
#[derive(Debug, Clone, Copy, Default)]
pub struct FreeMem {
    /// Free GPU memory the loader budgets against.
    pub vram: Option<u64>,
    /// Free system RAM.
    pub host: Option<u64>,
    /// System RAM the GPU may still map (amdgpu's GTT limit, by default half the RAM).
    pub gtt: Option<u64>,
}

impl FreeMem {
    pub fn now(backend: BackendKind) -> Self {
        // sysfs describes the AMD card, which may not be the selected one.
        let devs = crate::list_gpu_devices();
        let selected = crate::resolve_gpu_index(&devs, crate::preferred_gpu().as_deref())
            .ok()
            .and_then(|i| devs.iter().find(|d| d.index == i));
        let amd = selected.is_none_or(|d| d.vendor_id == 0x1002);
        let gtt = ocak_sysfs::amdgpu::discover_amd_gpu().filter(|_| amd).and_then(|d| {
            let t = d.telemetry();
            (t.gtt_total_bytes > 0).then(|| t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes))
        });
        Self {
            vram: load_free_vram(backend),
            host: host_available(),
            gtt,
        }
    }

    /// As if a loaded model holding `bytes` in all were gone: VRAM grows up to `vram_cap`, what is left was in RAM.
    pub fn released(mut self, bytes: u64, vram_cap: u64) -> Self {
        let Some(free) = self.vram else { return self };
        let from_vram = bytes.min(vram_cap.saturating_sub(free));
        let from_host = bytes - from_vram;
        self.vram = Some(free + from_vram);
        self.host = self.host.map(|h| h + from_host);
        self.gtt = self.gtt.map(|h| h + from_host);
        self
    }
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

/// Fit of `g` on `backend` with a `req_ctx`-token context and `free` memory.
pub fn assess(g: &GgufFile, backend: BackendKind, req_ctx: usize, free: FreeMem) -> Result<FitReport, EngineError> {
    let cfg = ModelConfig::from_gguf(g)?;
    let backend = effective_backend(g, &cfg, backend, false);
    let gpu = !matches!(backend, BackendKind::CpuAvx2);
    let free_vram = if gpu { free.vram } else { None };
    let plan = plan_memory(g, &cfg, backend, req_ctx, 0, free_vram, false)?;
    let widest = plan_memory(g, &cfg, backend, cfg.n_ctx_train.max(req_ctx), 0, free_vram, false)?;
    let file = g.file_len();
    let host = free.host;
    let moe = moe_layers(g, &cfg.arch);
    let mut notes = Vec::new();
    // These executors place routed experts themselves: VRAM as far as it goes, the rest in host memory behind a VRAM
    // cache of hot experts.
    let streamed =
        matches!(backend, BackendKind::Vulkan) && (cfg.arch == "qwen4exp" || cfg.arch == "nemochonk" || cfg.arch.starts_with("nemotron_h"));
    // Where `VkExec` puts a dense model's layers.
    let dense = (matches!(backend, BackendKind::Vulkan) && cfg.moe.is_none() && !cfg.spec().custom_exec)
        .then(|| DenseLayout::new(g, &cfg, plan.swa_plan.as_ref(), plan.n_pages));
    let first_host = |d: &DenseLayout| free_vram.map_or(cfg.n_layer, |f| d.first_host_layer(f, d.reserve()));
    let host_layers = dense.as_ref().map_or(0, |d| cfg.n_layer_phys.saturating_sub(first_host(d)));
    // File size less host-side experts; for a dense model that spills, the share VRAM keeps; for qwen4exp its minimum
    // resident set.
    let vram_weights = if streamed && cfg.arch != "qwen4exp" {
        free_vram.map_or(file, |f| f.saturating_sub(DENSE_RESERVE).min(file))
    } else if let Some(d) = &dense {
        d.vram_weights(first_host(d))
    } else {
        plan.weight_bytes.min(file)
    };
    let host_bytes = if gpu { file.saturating_sub(vram_weights) } else { file };
    let has_experts = moe > 0 || streamed;
    // The generic executors copy what stays in host memory into GPU-visible buffers. The custom ones and the CPU read
    // it from the mapped file, so rarely used experts may stay on disk.
    let pinned = gpu && !cfg.spec().custom_exec;
    let room = if pinned {
        [host, free.gtt].into_iter().flatten().min()
    } else {
        host
    };
    let over = room.is_some_and(|r| host_bytes > r);
    let verdict = if over && (pinned || !has_experts) {
        Verdict::TooBig
    } else if !gpu {
        Verdict::Cpu
    } else if streamed {
        Verdict::FitsExpertsStreamed
    } else if plan.n_cpu_moe > 0 && moe > 0 {
        Verdict::FitsExpertsInHost
    } else if host_layers > 0 || (dense.is_none() && cfg.moe.is_none() && free_vram.is_some_and(|f| file + DENSE_RESERVE > f)) {
        Verdict::LayersInHost
    } else {
        Verdict::Fits
    };
    if over && pinned {
        notes.push(format!(
            "{} would have to stay in system RAM, but the GPU can use only {} of it: pick a smaller quantization",
            fmt_gib(host_bytes),
            fmt_gib(room.unwrap_or(0))
        ));
    } else if over && has_experts {
        notes.push(format!(
            "the {} kept in system RAM exceed the free RAM: rarely used experts are read from disk when needed",
            fmt_gib(host_bytes)
        ));
    }
    if host_layers > 0 {
        // The same plan for a 3-bit copy (the KV cache does not change).
        if let Some(small) = ocak_gguf::shrink::shrunk_header(g) {
            let d = DenseLayout::new(&small, &cfg, plan.swa_plan.as_ref(), plan.n_pages);
            let left = cfg.n_layer_phys.saturating_sub(first_host(&d));
            if left < host_layers {
                notes.push(format!(
                    "a 3-bit copy ({}, some loss of quality) would {}: `ocak shrink` makes one",
                    fmt_gib(small.file_len()),
                    if left == 0 {
                        "fit in VRAM".to_string()
                    } else {
                        format!("leave {left} instead of {host_layers} layers in system RAM")
                    }
                ));
            }
        }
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
        dense_layers: if cfg.moe.is_none() { cfg.n_layer_phys } else { 0 },
        host_layers,
        vram_weight_bytes: vram_weights,
        kv_bytes: plan.kv_bytes + plan.fixed_kv_bytes,
        kv_format: plan.kv_format,
        verdict,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn released_memory_goes_to_vram_then_host() {
        let f = FreeMem {
            vram: Some(2),
            host: Some(20),
            gtt: None,
        };
        let r = f.released(15, 11);
        assert_eq!((r.vram, r.host, r.gtt), (Some(11), Some(26), None));
        let r = f.released(5, 1); // a cap below what is already free takes nothing away
        assert_eq!((r.vram, r.host), (Some(2), Some(25)));
    }

    /// A header-only model must plan exactly like the file itself. Every model in `OCAK_MODELS_DIR` (~/models):
    /// `cargo test -p ocak-engine --lib -- --ignored header_only_plans --nocapture`.
    #[test]
    #[ignore = "needs local models"]
    fn header_only_plans_like_the_file() {
        let dir = std::env::var("OCAK_MODELS_DIR").unwrap_or_else(|_| format!("{}/models", std::env::var("HOME").unwrap()));
        let mut n = 0;
        for e in ocak_gguf::catalog::scan(&[PathBuf::from(dir)]) {
            let full = GgufFile::open(&e.path).unwrap();
            let parts = ocak_gguf::model_files(&e.path)
                .iter()
                .map(|p| ocak_gguf::read_header(p.clone(), p.metadata().unwrap().len(), &mut std::fs::File::open(p).unwrap()).unwrap())
                .collect();
            let head = GgufFile::from_headers(parts).unwrap();
            for (backend, gib) in [(BackendKind::Vulkan, 12), (BackendKind::Vulkan, 24), (BackendKind::CpuAvx2, 0)] {
                let run = |g: &GgufFile| {
                    let free = FreeMem {
                        vram: Some(gib << 30),
                        host: Some(32 << 30),
                        gtt: Some(16 << 30),
                    };
                    assess(g, backend, 32768, free).map(|r| serde_json::to_string(&r).unwrap())
                };
                match (run(&full), run(&head)) {
                    (Ok(a), Ok(b)) => {
                        assert_eq!(a, b, "{}", e.id);
                        n += 1;
                    }
                    (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "{}", e.id),
                    (a, b) => panic!("{}: {a:?} vs {b:?}", e.id),
                }
            }
        }
        eprintln!("{n} plans compared");
        assert!(n > 0);
    }
}
