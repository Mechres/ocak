//! Will a model fit? An estimate from the GGUF header and the free memory, made with the same memory plan
//! `Engine::load` uses (`engine::plan_memory`), without loading any weights.

use crate::config::ModelConfig;
use crate::engine::{effective_backend, load_free_vram, plan_memory, BackendKind};
use crate::EngineError;
use ocak_gguf::{GgufFile, TensorInfo};
use serde::Serialize;
use std::ops::Range;

/// Whether `VkExec` leaves this embedding table in host memory: read a row per token, it is not worth its VRAM.
/// `OCAK_EMBD_VRAM=1` keeps them on the device.
/// `layers`: the ones on this card; without the last layer it does not compute the output either.
pub(crate) fn table_in_host(cfg: &ModelConfig, t: &TensorInfo, layers: &Range<usize>) -> bool {
    let read_whole = cfg.tied_output && layers.end == cfg.n_layer;
    let gathered_only = t.name == "per_layer_token_embd.weight" || (t.name == "token_embd.weight" && !read_whole);
    gathered_only && t.n_bytes >= (64 << 20) && std::env::var("OCAK_EMBD_VRAM").is_err()
}

/// Whether a card with `layers` needs this tensor from outside the layers: the first reads the tokens, the last writes
/// the output.
pub(crate) fn table_on_card(cfg: &ModelConfig, name: &str, layers: &Range<usize>) -> bool {
    let (first, last) = (layers.start == 0, layers.end == cfg.n_layer);
    match name {
        "token_embd.weight" => first || (last && cfg.tied_output),
        n if n.starts_with("per_layer_") => first,
        _ => last,
    }
}

/// Words of one 16-token KV page (same formula as `ocak_vk::kv_page_words`, kept here so non-Vulkan builds compile).
pub(crate) fn kv_page_words(n_kv_heads: usize, head_dim: usize) -> usize {
    #[cfg(feature = "vulkan")]
    {
        ocak_vk::kv_page_words(n_kv_heads, head_dim)
    }
    #[cfg(not(feature = "vulkan"))]
    {
        16 * 2 * n_kv_heads * head_dim.div_ceil(32) * 9
    }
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

/// Weight bytes per second: the CPU computing with them from RAM, and the GPU reading them over PCIe.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rates {
    pub cpu: f64,
    pub pcie: f64,
}

/// FFN neurons per layer whose weights stay in host memory, and how many of those the GPU computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuSplit {
    pub host: usize,
    pub pcie: usize,
}

/// Whether `CpuSplit` works for this model: plain dense FFNs (gate, up, down), which the CPU kernels can compute.
pub(crate) fn cpu_split_ok(g: &GgufFile, cfg: &ModelConfig) -> bool {
    cfg.moe.is_none()
        && cfg.hadamard.is_none()
        && !cfg.spec().custom_exec
        && cfg.n_layer == cfg.n_layer_phys
        && (0..cfg.n_layer).all(|i| {
            ["gate", "up", "down"].iter().all(|n| {
                g.tensor(&format!("blk.{i}.ffn_{n}.weight")).is_some_and(|t| {
                    let n_ff = if *n == "down" { t.n_cols() } else { t.n_rows() };
                    n_ff == cfg.n_ff && t.ty.block().is_some_and(|(e, _)| 256 % e == 0) && ocak_cpu::gemv::supported(t.ty)
                })
            })
        })
}

/// Overhead reserved beyond the KV cache on a discrete GPU: 256 MiB on <=4 GiB cards (matching the smaller Vulkan
/// scratch buffers), 512 MiB on larger cards and integrated GPUs.
pub(crate) fn dense_reserve_overhead(total_vram: Option<u64>, discrete: bool) -> u64 {
    match total_vram {
        Some(t) if discrete && t > 0 && t <= (4u64 << 30) => 256u64 << 20,
        _ => 512u64 << 20,
    }
}

impl DenseLayout {
    pub(crate) fn new(g: &GgufFile, cfg: &ModelConfig, swa: Option<&crate::swa_pool::SwaPlan>, n_pages: usize) -> Self {
        Self::of_layers(g, cfg, swa, n_pages, 0..cfg.n_layer)
    }

    /// The same for a card that computes only `span` of the layers (the others count as 0 bytes).
    pub(crate) fn of_layers(
        g: &GgufFile,
        cfg: &ModelConfig,
        swa: Option<&crate::swa_pool::SwaPlan>,
        n_pages: usize,
        span: Range<usize>,
    ) -> Self {
        let whole = span == (0..cfg.n_layer);
        let here = |i: usize| whole || span.contains(&i);
        let mut layers = vec![0; cfg.n_layer_phys];
        let mut ffn = vec![0; cfg.n_layer_phys];
        let mut fixed = 0;
        for t in &g.tensors {
            match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                Some((i, name)) => {
                    let i = i.parse().unwrap_or(usize::MAX);
                    if let Some(l) = layers.get_mut(i).filter(|_| here(i)) {
                        *l += t.n_bytes;
                        if matches!(name, "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight") {
                            ffn[i] += t.n_bytes;
                        }
                    }
                }
                None if !table_on_card(cfg, &t.name, &span) || table_in_host(cfg, t, &span) => {}
                None => fixed += t.n_bytes,
            }
        }
        let kv = if std::env::var("OCAK_KV_GTT").is_ok() {
            0
        } else {
            cfg.kv_layer_dims()
                .into_iter()
                .enumerate()
                .zip(cfg.kv_writers())
                .filter(|(_, layer)| here(*layer))
                .map(|((i, (nkv, hd)), _)| {
                    let pages = match swa {
                        Some(p) if p.layer_swa.get(i).copied().unwrap_or(false) => p.pool_pages(),
                        _ => n_pages,
                    };
                    (pages * kv_page_words(nkv, hd)) as u64 * 4
                })
                .sum()
        };
        if !whole {
            ffn = ffn[span].to_vec();
        }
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
    pub(crate) fn reserve(&self, total_vram: Option<u64>, discrete: bool) -> u64 {
        std::env::var("OCAK_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(self.kv + dense_reserve_overhead(total_vram, discrete), |mb| mb << 20)
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn kv_bytes(&self) -> u64 {
        self.kv
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn largest_layer(&self) -> u64 {
        self.layers.iter().copied().max().unwrap_or(0)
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

    /// How to share the FFN of every layer between GPU and CPU when the model does not fit, instead of leaving whole
    /// layers in host memory. `None` when that is not possible, or not faster with these rates (`force`: whenever possible).
    pub(crate) fn cpu_split(&self, free: u64, reserve: u64, n_ff: usize, rates: Rates, force: bool) -> Option<CpuSplit> {
        const STEP: usize = 256; // a block of every K-quant
        /// Weights a GPU reads from its VRAM per second: only decides how long it is busy with its own share.
        const VRAM_RATE: f64 = 350e9;
        /// What a layer's hand-over between GPU and CPU costs.
        const SYNC: f64 = 150e-6;
        let ffn: u64 = self.ffn.iter().sum();
        let over = (self.fixed + reserve + self.layers.iter().sum::<u64>()).saturating_sub(free);
        if over == 0 || ffn == 0 || self.ffn.contains(&0) {
            return None;
        }
        // What does not divide by the step stays in VRAM.
        let steps = n_ff / STEP;
        let host = (over * n_ff as u64).div_ceil(ffn * STEP as u64) as usize;
        if host >= steps {
            return None; // not enough even with every FFN in host memory
        }
        // One layer, in seconds; `b` is one step's weights.
        let b = (ffn * STEP as u64) as f64 / (self.ffn.len() * n_ff) as f64;
        let (cpu, pcie) = (b / rates.cpu, b / rates.pcie);
        let own = (steps - host) as f64 * b / VRAM_RATE;
        // The GPU takes what it can read while the CPU works on the rest.
        let share = ((host as f64 * cpu - own) / (cpu + pcie)).max(0.0).round() as usize;
        let share = share.clamp(usize::from(host > 1), host - 1);
        let split = ((host - share) as f64 * cpu).max(own + share as f64 * pcie) + SYNC;
        let plain = own + host as f64 * pcie;
        (force || split < 0.9 * plain).then_some(CpuSplit {
            host: host * STEP,
            pcie: share * STEP,
        })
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
    /// The routed experts exceed the RAM too: they are read from the model file while it runs (slow, but it works).
    ExpertsOnDisk,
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
    /// Instead of whole layers, this much of the FFN weights stays in system RAM and the CPU computes with most of it
    /// (0: not possible for this model). A load decides by the machine's speed.
    pub cpu_ffn_bytes: u64,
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
    /// Total device-local VRAM of the selected GPU (used to keep <=4 GiB rules off busy larger cards).
    pub vram_total: Option<u64>,
    /// Free system RAM.
    pub host: Option<u64>,
    /// All system RAM, free or not.
    pub host_total: Option<u64>,
    /// System RAM the GPU may still map (amdgpu's GTT limit, by default half the RAM).
    pub gtt: Option<u64>,
    /// True when GPU memory and host RAM are the same physical pool (APU / integrated GPU).
    pub uma: bool,
    /// An integrated GPU: its memory is the system RAM.
    pub shared: bool,
}

impl FreeMem {
    pub fn now(backend: BackendKind) -> Self {
        let selected = crate::selected_gpu();
        let selected = selected.as_ref();
        let amd = selected.is_none_or(|d| d.vendor_id == 0x1002);
        let amd_tel = crate::amd_gpu_in_use(backend).filter(|_| amd).map(|d| d.telemetry());
        let gtt = amd_tel.and_then(|t| (t.gtt_total_bytes > 0).then(|| t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes)));
        let uma = amd_tel.map_or_else(|| selected.is_some_and(|d| !d.discrete), |t| t.is_apu());
        Self {
            vram: load_free_vram(backend),
            vram_total: selected.map(|d| d.vram_bytes),
            host: host_available(),
            host_total: Some(ocak_sysfs::amdgpu::host_memory().total_bytes).filter(|&b| b > 0),
            gtt,
            uma,
            shared: selected.is_some_and(|d| !d.discrete),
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
    #[cfg(feature = "vulkan")]
    let split_manifest = crate::disk_expert_store::StrippedExpertManifest::from_gguf(g);
    let has = |name: &str| {
        if g.tensor(name).is_some() {
            return true;
        }
        #[cfg(feature = "vulkan")]
        if split_manifest.as_ref().is_some_and(|m| m.tensor(name).is_some()) {
            return true;
        }
        false
    };
    (0..512)
        .filter(|i| has(&format!("blk.{i}.ffn_gate_exps.weight")) || has(&format!("blk.{i}.ffn_gate_up_exps.weight")))
        .count()
}

/// The GPUs of this PC, for estimates that look at more than the selected one.
#[derive(Default)]
pub struct Gpus {
    #[cfg(feature = "vulkan")]
    cards: Option<crate::split::Cards>,
}

impl Gpus {
    pub fn now() -> Self {
        Self {
            #[cfg(feature = "vulkan")]
            cards: crate::split::cards_here(),
        }
    }

    /// `assess`, and what the other GPUs change: with `--gpus` the estimate is for all of them, without it a note tells
    /// when they would help.
    pub fn assess(&self, g: &GgufFile, backend: BackendKind, req_ctx: usize, free: FreeMem) -> Result<FitReport, EngineError> {
        let one = assess(g, backend, req_ctx, free)?;
        #[cfg(feature = "vulkan")]
        if let Some(cards) = &self.cards {
            return crate::split::assess_cards(g, req_ctx, free, one, cards);
        }
        Ok(one)
    }
}

/// Fit of `g` on `backend` with a `req_ctx`-token context and `free` memory.
pub fn assess(g: &GgufFile, backend: BackendKind, req_ctx: usize, free: FreeMem) -> Result<FitReport, EngineError> {
    let cfg = ModelConfig::from_gguf(g)?;
    let backend = effective_backend(g, &cfg, backend, false);
    let gpu = !matches!(backend, BackendKind::CpuAvx2);
    let free_vram = if gpu { free.vram } else { None };
    let vram_info = free.vram_total.or(free.vram).map(|t| (t, !free.shared));
    let plan = plan_memory(g, &cfg, backend, req_ctx, 0, free_vram, vram_info, false)?;
    let widest = plan_memory(g, &cfg, backend, cfg.n_ctx_train.max(req_ctx), 0, free_vram, vram_info, false)?;
    let file = crate::engine::model_weight_file_bytes(g);
    let host = free.host;
    let moe = moe_layers(g, &cfg.arch);
    let mut notes = Vec::new();
    // These executors place routed experts themselves: VRAM as far as it goes, the rest in host memory behind a VRAM
    // cache of hot experts.
    let streamed = matches!(backend, BackendKind::Vulkan)
        && (cfg.arch == "qwen4exp"
            || cfg.arch == "nemochonk"
            || crate::nemotron_h_exec::is_nemotron_h(&cfg.arch)
            || crate::delta_mla_exec::is_delta_mla(&cfg.arch));
    // Where `VkExec` puts a dense model's layers.
    let dense = (matches!(backend, BackendKind::Vulkan) && cfg.moe.is_none() && !cfg.spec().custom_exec)
        .then(|| DenseLayout::new(g, &cfg, plan.swa_plan.as_ref(), plan.n_pages));
    let total_vram = free.vram_total.or(free.vram);
    let discrete = !free.shared;
    let first_host = |d: &DenseLayout| free_vram.map_or(cfg.n_layer, |f| d.first_host_layer(f, d.reserve(total_vram, discrete)));
    let host_layers = dense.as_ref().map_or(0, |d| cfg.n_layer_phys.saturating_sub(first_host(d)));
    // Typical rates: only a load measures them.
    let typical = Rates { cpu: 40e9, pcie: 25e9 };
    let cpu_ffn_bytes = match (&dense, free_vram) {
        (Some(d), Some(f))
            if host_layers > 0 && !free.shared && cpu_split_ok(g, &cfg) && std::env::var("OCAK_CPU_FFN").as_deref() != Ok("0") =>
        {
            d.cpu_split(f, d.reserve(total_vram, discrete), cfg.n_ff, typical, false)
                .map_or(0, |s| (d.ffn.iter().sum::<u64>() as f64 * s.host as f64 / cfg.n_ff as f64) as u64)
        }
        _ => 0,
    };
    // File size less host-side experts; for a dense model that spills, the share VRAM keeps; for qwen4exp its minimum
    // resident set.
    let vram_weights = if streamed && cfg.arch != "qwen4exp" {
        free_vram.map_or(file, |f| f.saturating_sub(DENSE_RESERVE).min(file))
    } else if let Some(d) = dense.as_ref().filter(|_| cpu_ffn_bytes > 0) {
        d.vram_weights(cfg.n_layer).saturating_sub(cpu_ffn_bytes)
    } else if let Some(d) = &dense {
        d.vram_weights(first_host(d))
    } else {
        plan.weight_bytes.min(file)
    };
    let host_bytes = if gpu { file.saturating_sub(vram_weights) } else { file };
    let total_kv = plan.kv_bytes + plan.fixed_kv_bytes;
    // On unified memory (APU / integrated GPU), VRAM weights, host weights, and KV cache all come
    // out of the same physical system RAM pool, so check their combined footprint against host RAM.
    let uma_total_bytes = vram_weights.saturating_add(host_bytes).saturating_add(total_kv);
    let has_experts = moe > 0 || streamed;
    // The generic executors copy what stays in host memory into GPU-visible buffers. The custom ones and the CPU read
    // it from the mapped file, so rarely used experts may stay on disk.
    let pinned = gpu && !cfg.spec().custom_exec;
    let room = if pinned {
        [host, free.gtt].into_iter().flatten().min()
    } else {
        host
    };
    let uma_over = gpu && free.uma && host.is_some_and(|h| uma_total_bytes > h);
    let over = uma_over || room.is_some_and(|r| host_bytes > r);
    // `expert_disk`: a model with experts larger than RAM (or exceeding unified RAM on an APU) reads them from the
    // file, if each layer can keep the experts of one token in its cache.
    let on_disk = over
        && pinned
        && matches!(backend, BackendKind::Vulkan)
        && cfg.canvas.is_none()
        && (uma_over || free.host_total.is_some_and(|r| host_bytes > r))
        && cfg.moe.is_some_and(|m| {
            let in_vram = moe.saturating_sub(plan.n_cpu_moe) * m.n_expert;
            moe > 0 && in_vram.saturating_sub(m.n_expert / 2) >= moe * m.n_used
        });
    let verdict = if on_disk {
        Verdict::ExpertsOnDisk
    } else if over && (pinned || !has_experts) {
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
    if on_disk {
        notes.push(
            "expect a few tokens per second: slower at first, faster once the experts in use are cached. A fast SSD matters most".into(),
        );
    } else if uma_over && pinned {
        notes.push(format!(
            "weights + KV need {} of unified memory, but only {} of system RAM is free: pick a smaller quantization",
            fmt_gib(uma_total_bytes),
            fmt_gib(host.unwrap_or(0))
        ));
    } else if over && pinned {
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
                        "leave less of it in system RAM".to_string()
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
        cpu_ffn_bytes,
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

    /// Muse Glimmer 30B Q4_K with the rates of a Ryzen 5 5600 and PCIe 4.0 x16, where sweeps gave 12.2 tok/s with 1536 of
    /// 5120 neurons on the GPU (12.0 with 1280, 11.7 with 1792) against 6.8 with whole layers in host memory.
    #[test]
    fn cpu_split_balances_gpu_and_cpu() {
        let gib = |x: f64| (x * (1u64 << 30) as f64) as u64;
        let d = DenseLayout {
            fixed: gib(0.705),
            layers: vec![gib(0.254); 52],
            ffn: vec![gib(0.209); 52],
            kv: 0,
            n_layer: 52,
        };
        let pc = Rates { cpu: 43e9, pcie: 28e9 };
        let run = |free: f64, r: Rates, force: bool| d.cpu_split(gib(free), gib(0.7), 19968, r, force);
        let s = run(11.85, pc, false).unwrap();
        assert!((4864..=5632).contains(&s.host) && (1024..=1792).contains(&s.pcie), "{s:?}");
        assert_eq!(run(20.0, pc, false), None, "fits");
        assert_eq!(run(3.0, pc, false), None, "attention alone does not fit");
        // A very slow CPU is no help; a slow bus makes the split worth it even for a slow CPU.
        let slow = Rates { cpu: 3e9, pcie: 28e9 };
        assert_eq!(run(11.85, slow, false), None);
        assert!(run(11.85, slow, true).is_some());
        assert!(run(11.85, Rates { cpu: 15e9, pcie: 7e9 }, false).is_some());
        for free in 70..120 {
            for r in [pc, slow] {
                if let Some(s) = run(free as f64 / 10.0, r, true) {
                    assert!(s.pcie < s.host && s.host < 19968 && s.host % 256 == 0 && s.pcie % 256 == 0, "{s:?}");
                }
            }
        }
    }

    #[test]
    fn low_vram_reserve_and_kv_margin() {
        let half_gb = 512u64 << 20;
        let two_gb = 2u64 << 30;
        let four_gb = 4u64 << 30;
        let twelve_gb = 12u64 << 30;

        // 12 GB discrete card with only 3 GiB free keeps the full 512 / 768 MiB reserves.
        assert_eq!(dense_reserve_overhead(Some(twelve_gb), true), 512u64 << 20);
        // <=4 GiB discrete cards get the 256 MiB dense overhead.
        assert_eq!(dense_reserve_overhead(Some(two_gb), true), 256u64 << 20);
        assert_eq!(dense_reserve_overhead(Some(four_gb), true), 256u64 << 20);
        // Integrated GPUs and unknown total VRAM keep 512 MiB.
        assert_eq!(dense_reserve_overhead(Some(half_gb), false), 512u64 << 20);
        assert_eq!(dense_reserve_overhead(None, true), 512u64 << 20);
        assert_eq!(dense_reserve_overhead(Some(0), true), 512u64 << 20);

        use crate::engine::kv_budget_margin;
        // 12 GB discrete card keeps 768 MiB (256 MiB above dense_reserve_overhead).
        assert_eq!(kv_budget_margin(Some(twelve_gb), true, false, false), 768u64 << 20);
        assert!(kv_budget_margin(Some(twelve_gb), true, false, false) - dense_reserve_overhead(Some(twelve_gb), true) >= 256u64 << 20);
        // <=4 GiB discrete cards keep 384 MiB (128 MiB above dense_reserve_overhead).
        assert_eq!(kv_budget_margin(Some(two_gb), true, false, false), 384u64 << 20);
        assert_eq!(kv_budget_margin(Some(four_gb), true, false, false), 384u64 << 20);
        assert!(kv_budget_margin(Some(two_gb), true, false, false) - dense_reserve_overhead(Some(two_gb), true) >= 128u64 << 20);
        assert!(kv_budget_margin(Some(four_gb), true, false, false) - dense_reserve_overhead(Some(four_gb), true) >= 128u64 << 20);
        // Layers spill anyway: the context comes first.
        assert_eq!(kv_budget_margin(Some(two_gb), true, false, true), 256u64 << 20);
        assert_eq!(kv_budget_margin(Some(twelve_gb), true, false, true), 768u64 << 20);
        // AMD APU keeps 512 MiB; non-AMD integrated GPU with 512 MiB aperture keeps 768 MiB.
        assert_eq!(kv_budget_margin(Some(half_gb), false, true, false), 512u64 << 20);
        assert_eq!(kv_budget_margin(Some(half_gb), false, false, false), 768u64 << 20);
        assert_eq!(kv_budget_margin(None, true, false, false), 768u64 << 20);
    }

    #[test]
    fn released_memory_goes_to_vram_then_host() {
        let f = FreeMem {
            vram: Some(2),
            vram_total: None,
            host: Some(20),
            host_total: None,
            gtt: None,
            uma: false,
            shared: false,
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
                        vram_total: Some(gib << 30),
                        host: Some(32 << 30),
                        host_total: Some(32 << 30),
                        gtt: Some(16 << 30),
                        uma: false,
                        shared: false,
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
