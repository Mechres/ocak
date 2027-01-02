//! Memory planning at load: backend, expert layers in host memory, KV pages and context.

use super::*;

/// Headroom left free after attaching the HIP MTP head (driver and runtime allocations).
#[cfg(feature = "hip")]
pub(super) const HIP_MTP_MARGIN: u64 = 128 * 1024 * 1024;

#[cfg(feature = "hip")]
pub(super) fn vram_free_bytes() -> Option<u64> {
    vram_total_free(BackendKind::Hip)
}

/// The backend a load really uses: HIP falls back to Vulkan for architectures without a HIP path, and for models
/// whose weights exceed free VRAM unless the HIP executor spills experts itself.
pub(crate) fn effective_backend(g: &GgufFile, cfg: &ModelConfig, backend: BackendKind, log: bool) -> BackendKind {
    if backend != BackendKind::Hip {
        return backend;
    }
    let spec = cfg.spec();
    if !spec.hip_supported {
        note!(log, "ocak: {} runs on Vulkan (no HIP path yet)", cfg.arch);
        return BackendKind::Vulkan;
    }
    if g.tensor("trellis_codebook").is_some() {
        note!(log, "ocak: Neutrino-2's packed weights run on Vulkan (no HIP path yet)");
        return BackendKind::Vulkan;
    }
    if g.get_str("ocak.experts_sidecar").is_some() {
        note!(
            log,
            "ocak: {} split backbone runs on Vulkan (no HIP path for split files)",
            cfg.arch
        );
        return BackendKind::Vulkan;
    }
    let spills = spec.hip_spills_experts || cfg.moe.is_some_and(|m| m.gemma4);
    if !spills && vram_total_free(BackendKind::Hip).is_some_and(|free| model_weight_file_bytes(g) + (1536 << 20) > free) {
        note!(log, "ocak: {} runs on Vulkan (weights exceed free VRAM)", cfg.arch);
        return BackendKind::Vulkan;
    }
    backend
}

/// Free GPU memory the loader budgets against for `backend` (see `placement_free_vram`).
pub(crate) fn load_free_vram(backend: BackendKind) -> Option<u64> {
    placement_free_vram(backend)
}

/// Memory plan of a model load: how many MoE layers keep their experts in host memory, the KV cache size and the
/// context that fits. `Engine::load` and `fit::assess` both use it, so a fit estimate matches a real load.
#[derive(Clone, Debug)]
pub(crate) struct MemPlan {
    pub n_cpu_moe: usize,
    /// Weight bytes budgeted as device-resident (file size less host-side experts; for qwen4exp its minimum resident set).
    pub weight_bytes: u64,
    pub hip_kv_mode: u32,
    pub swa_plan: Option<crate::swa_pool::SwaPlan>,
    pub n_pages: usize,
    pub max_ctx: usize,
    pub page_bytes: u64,
    /// One-off KV bytes outside the pages (sliding-window rings).
    pub fixed_kv_bytes: u64,
    pub kv_format: &'static str,
    pub kv_bytes: u64,
}

/// The plan for `req_ctx` tokens. The experts kept in host memory are first chosen by a fixed reserve
/// (`choose_n_cpu_moe`); when the requested context does not fit next to them, more layers' experts move out, up to
/// three quarters of the MoE layers (a card with nearly all of them outside ran into the GPU watchdog).
pub(crate) fn plan_memory(
    g: &GgufFile,
    cfg: &ModelConfig,
    backend: BackendKind,
    req_ctx: usize,
    kv_pages: usize,
    free_vram: Option<u64>,
    vram_info: Option<(u64, bool)>,
    log: bool,
) -> Result<MemPlan, EngineError> {
    let n0 = choose_n_cpu_moe(g, &cfg.arch, backend, free_vram, log);
    let plan = |n: usize, log: bool| plan_memory_with(g, cfg, backend, req_ctx, kv_pages, free_vram, vram_info, n, log);
    let base = plan(n0, false)?;
    let mut want = req_ctx.min(cfg.n_ctx_train.max(2048));
    if matches!(backend, BackendKind::Vulkan) && !cfg.spec().custom_exec {
        // Experts make room for 4 GiB of KV at most. A longer context takes only the VRAM that is left: it is not worth
        // slower replies.
        want = cap_kv_pages_for_vulkan_fixed(0, want, base.page_bytes, base.fixed_kv_bytes).1;
    }
    let pinned = std::env::var_os("OCAK_N_CPU_MOE").is_some();
    let most = moe_layer_count(g, &cfg.arch) * 3 / 4;
    let (mut best, mut ctx) = (n0, base.max_ctx);
    if !pinned && base.max_ctx < want && matches!(backend, BackendKind::Vulkan | BackendKind::Hip) && base.page_bytes > 0 {
        for n in n0 + 1..=most {
            let c = plan(n, false)?.max_ctx;
            if c > ctx {
                (best, ctx) = (n, c);
            }
            if ctx >= want {
                break;
            }
        }
    }
    if best != n0 {
        note!(
            log,
            "ocak: a {ctx}-token context needs the experts of {best} layers in host memory instead of {n0} ({} tokens fit with those): slower, a smaller --max-ctx keeps more in VRAM",
            base.max_ctx
        );
    }
    plan(best, log)
}

#[allow(clippy::too_many_arguments)]
fn plan_memory_with(
    g: &GgufFile,
    cfg: &ModelConfig,
    backend: BackendKind,
    req_ctx: usize,
    kv_pages: usize,
    free_vram: Option<u64>,
    vram_info: Option<(u64, bool)>,
    n_cpu_moe: usize,
    log: bool,
) -> Result<MemPlan, EngineError> {
    let spec = cfg.spec();
    let mut max_ctx = req_ctx.min(cfg.n_ctx_train.max(2048));
    let in_host = offloaded_expert_bytes(g, &cfg.arch, n_cpu_moe);
    let mut weight_bytes = model_weight_file_bytes(g).saturating_sub(in_host);
    // Vulkan's generic VkExec uses the Q8 KV layout; HIP keeps packed FP16.
    let generic = !spec.custom_exec;
    let (total_vram, discrete) = vram_info.map_or((None, false), |(t, d)| (Some(t), d));
    let dense_overhead = crate::fit::dense_reserve_overhead(total_vram, discrete);
    // A dense model too big for VRAM keeps its last layers in host memory anyway, and `VkExec` reserves the
    // exact KV before placing layers: let the KV push a few more layers out instead of clamping the context
    // to 2048 (KV capped at a quarter of free VRAM).
    let mut spills = false;
    if matches!(backend, BackendKind::Vulkan) && generic && cfg.moe.is_none() {
        // Only for weights that spill anyway (with `VkExec`'s reserve): a model that fits keeps its clamp.
        if let Some(free) = free_vram.filter(|&f| weight_bytes + dense_overhead * 2 > f) {
            weight_bytes = weight_bytes.min(free - free / 4);
            spills = true;
        }
    }
    let q8_kv = matches!(backend, BackendKind::Vulkan) && generic;
    // HIP's batch quantized-KV writers pack blocks across the whole row, which matches the per-head readers only
    // when heads are whole 32-value blocks; use FP16 otherwise.
    let hip_kv_mode = if matches!(backend, BackendKind::Hip) && generic && cfg.head_dim.is_multiple_of(32) {
        hip_kv_mode_from_env()
    } else {
        0
    };
    let hip_q8 = hip_kv_mode != 0;
    let cpu_kv_mode = if matches!(backend, BackendKind::CpuAvx2) && generic {
        let all_hd_32 = cfg.kv_layer_dims().iter().all(|&(_, hd)| hd % 32 == 0);
        Some(crate::cpu_exec::CpuKvMode::from_env(all_hd_32))
    } else {
        None
    };
    let cpu_q8 = cpu_kv_mode == Some(crate::cpu_exec::CpuKvMode::Q8);
    let kv_q8 = q8_kv || hip_q8 || cpu_q8;
    // u32 words of one 32-value K block plus one V block: 18 for Q8, 14 for K8+V4, 10 for Q4.
    let kv_pair_words: u64 = if q8_kv {
        vk_kv_pair_words()
    } else if cpu_q8 {
        18
    } else {
        match hip_kv_mode {
            2 | 4 => 14,
            3 | 5 => 10,
            6 => 8,
            _ => 18,
        }
    };
    let kv_gtt = q8_kv && std::env::var("OCAK_KV_GTT").is_ok();
    // Sliding-window layers keep a small ring per sequence instead of a page per logical page.
    let mut swa_plan = if matches!(backend, BackendKind::Vulkan | BackendKind::Hip) && generic && !kv_gtt {
        crate::swa_pool::SwaPlan::for_model(cfg, max_ctx, vk_moe_batch(backend, in_host))
    } else {
        None
    };
    let mut budget_offset = 0u64;
    let mut swa_pool_bytes = 0u64;
    let clamp = matches!(backend, BackendKind::Vulkan | BackendKind::Hip);
    let mut host_budget = false;
    // Bytes per page of the largest single Vulkan buffer, when that is only part of `page_bytes`.
    let mut vk_buffer_page_bytes: Option<u64> = None;
    let page_bytes = if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
        let x = crate::xing_exec::XingConfig::from_gguf(g)?;
        let hd = x.kv_rank + x.n_rot;
        // Both GPU pipelines keep the MLA latent cache in VRAM as FP16 (the Vulkan host f32 copy is
        // only built for the CPU fallback), so budget it against free VRAM.
        if matches!(backend, BackendKind::Hip | BackendKind::Vulkan) {
            PAGE_TOKENS as u64 * x.n_layer as u64 * hd as u64 * 2
        } else {
            host_budget = true;
            PAGE_TOKENS as u64 * x.n_layer as u64 * hd as u64 * 4
        }
    } else if cfg.arch == "qwen4exp" {
        // The CPU executor keeps its own contiguous KV and the pager pages are bookkeeping only; the Vulkan one
        // holds the KV and indexer caches in VRAM next to the dense weights, so budget them like other models
        // (the routed experts take whatever VRAM is left, see `Qwen4VkExec::new`).
        match (backend, crate::qwen4_exec::Qwen4Mem::from_gguf(g, crate::qwen4_vk_batch())) {
            (BackendKind::Vulkan, Some(plan)) => {
                weight_bytes = plan.min_resident() + crate::qwen4_exec::Qwen4Mem::vision_reserve(g);
                let rba_cfg = crate::rba_kv::RbaConfig::from_env(total_vram.unwrap_or(u64::MAX));
                let free_host = ocak_sysfs::amdgpu::host_memory().available_bytes;
                let cold_kv = plan.cold_kv_bytes(max_ctx);
                if plan.kpool > 0 && rba_cfg.nvme_hint_needed(max_ctx, cold_kv, free_host, !discrete) {
                    note!(
                        log,
                        "ocak: Qwen4 KV at {max_ctx} tokens needs {} MiB; set OCAK_RBA_COLD=nvme to spill cold KV pages to temporary NVMe files",
                        cold_kv >> 20
                    );
                }
                let rba_tier = if plan.kpool > 0 {
                    rba_cfg.tier_for(max_ctx, cold_kv, free_host, !discrete)
                } else {
                    crate::rba_kv::RbaTier::Off
                };
                if rba_tier != crate::rba_kv::RbaTier::Off {
                    // Largest per-layer VRAM buffer is `ix.pooled` (not `kv`), so 256K-1M stays well under Vulkan's 4 GiB limit.
                    vk_buffer_page_bytes = Some((plan.pooled_page_bytes / plan.n_full.max(1)).max(16));
                    budget_offset += plan.rba_bank_bytes(rba_cfg.pages) + (64 << 20);
                    plan.rba_page_bytes()
                } else {
                    vk_buffer_page_bytes = Some(plan.kv_buffer_page_bytes);
                    plan.page_bytes
                }
            }
            _ => 0,
        }
    } else if crate::nemotron_h_exec::is_nemotron_h(&cfg.arch) {
        // The executor keeps its own KV for the few attention layers.
        0
    } else if matches!(cfg.arch.as_str(), "dory2" | "zaya1") {
        // One KV per attention layer (and loop), in buffers of their own. The CPU executor grows its KV as needed.
        #[cfg(feature = "vulkan")]
        let page = if matches!(backend, BackendKind::Vulkan) {
            let (all, largest) = if cfg.arch == "zaya1" {
                crate::zaya_vk::kv_page_bytes(g)?
            } else {
                crate::dory2_vk::kv_page_bytes(g)?
            };
            vk_buffer_page_bytes = Some(largest);
            all
        } else {
            0
        };
        #[cfg(not(feature = "vulkan"))]
        let page = 0;
        page
    } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
        // The MLA latents. The executor places the experts in the VRAM that is left.
        #[cfg(feature = "vulkan")]
        let page = if matches!(backend, BackendKind::Vulkan) {
            let (all, largest) = crate::delta_mla_vk::kv_page_bytes(g)?;
            vk_buffer_page_bytes = Some(largest);
            let resident = |t: &&ocak_gguf::TensorInfo| !t.name.contains("_exps.") && t.name != "token_embd.weight";
            weight_bytes = g.tensors.iter().filter(resident).map(|t| t.n_bytes).sum::<u64>() + (1 << 30);
            all
        } else {
            0
        };
        #[cfg(not(feature = "vulkan"))]
        let page = 0;
        page
    } else if cfg.arch == "nemochonk" {
        // 8 MQA layers (1 KV head x 256) with tiny KV footprint; NemoChonkVkExec budgets VRAM + GTT MoE directly.
        0
    } else if cfg.arch == "inkling2_loop" {
        let (growth, swa) = inkling_kv_plan(g, max_ctx);
        budget_offset = swa;
        growth
    } else if let Some(plan) = &mut swa_plan {
        let (global, swa) = kv_page_bytes_split(cfg, kv_q8, kv_pair_words, &plan.layer_swa);
        // Room for the rings once the requested context has its pages, and (dense Vulkan models, see
        // `VkExec`'s placement) without pushing layers to host memory.
        if let (Some(free), Some(budget)) = (free_vram, vram_kv_budget(backend, free_vram, weight_bytes, vram_info, spills)) {
            let pages = (max_ctx.div_ceil(PAGE_TOKENS) as u64 + 16) * global;
            let mut room = budget.saturating_sub(pages);
            if matches!(backend, BackendKind::Vulkan) && cfg.moe.is_none() {
                room = room.min(free.saturating_sub(g.file_len() + pages + dense_overhead));
            }
            plan.fit_leases(swa * plan.ring_pages as u64, room);
        }
        swa_pool_bytes = swa * plan.pool_pages() as u64;
        budget_offset += swa_pool_bytes;
        note!(
            log,
            "ocak: SWA KV pool: {} leases x {} pages ({} MiB) for the sliding-window layers",
            plan.n_leases,
            plan.ring_pages,
            swa_pool_bytes >> 20
        );
        global
    } else {
        kv_page_bytes(cfg, kv_q8, kv_pair_words, true)
    };
    let mut n_pages = kv_pages.max(max_ctx.div_ceil(PAGE_TOKENS) + 16);
    if cfg.canvas.is_some() {
        // One request at a time, and the text of the last one.
        n_pages = n_pages.min(2 * max_ctx.div_ceil(PAGE_TOKENS) + 16);
    }
    // Shrink the context rather than overcommitting VRAM.
    if kv_gtt && page_bytes > 0 {
        if let Some(ram) = host_kv_budget() {
            let pages = (ram / page_bytes) as usize;
            let need = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            if pages < need {
                let new_ctx = ((pages.saturating_sub(16) * PAGE_TOKENS) / 256 * 256).max(2048).min(max_ctx);
                if new_ctx < max_ctx {
                    note!(log, "ocak: requested max_ctx {max_ctx} does not fit in host RAM; using {new_ctx}");
                    max_ctx = new_ctx;
                }
            }
            // Never below what the (possibly shrunk) context needs: with too little free RAM
            // `pages` could reach 0 and every request would fail with KvExhausted.
            let min_pages = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            if pages < min_pages {
                return Err(EngineError::Backend(format!(
                    "OCAK_KV_GTT: available host RAM fits {pages} KV pages, the minimum {max_ctx}-token context needs {min_pages}"
                )));
            }
            n_pages = n_pages.min(pages).max(min_pages);
        }
    } else if clamp && page_bytes > 0 {
        let budget = if host_budget {
            host_kv_budget()
        } else {
            vram_kv_budget(backend, free_vram, weight_bytes, vram_info, spills)
        };
        if let Some(budget) = budget {
            let budget = budget.saturating_sub(budget_offset);
            let fit_pages = (budget / page_bytes) as usize;
            let min_pages = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            if fit_pages < min_pages {
                let fit_ctx = (fit_pages.saturating_sub(16) * PAGE_TOKENS) / 256 * 256;
                let new_ctx = fit_ctx.max(2048).min(max_ctx);
                if new_ctx < max_ctx {
                    note!(log, "ocak: requested max_ctx {max_ctx} does not fit in free VRAM; using {new_ctx}");
                    max_ctx = new_ctx;
                }
            }
            let min_pages = max_ctx.div_ceil(PAGE_TOKENS) + 16;
            n_pages = n_pages.min(fit_pages).max(min_pages);
        }
    }
    // A single Vulkan storage buffer cannot be addressed past 4 GiB: a larger KV pool silently reads
    // garbage for the layers beyond that point (found as incoherent output on Qwen3-4B at 32k context).
    if matches!(backend, BackendKind::Vulkan) && !host_budget && page_bytes > 0 {
        let (mut pages, mut ctx) =
            cap_kv_pages_for_vulkan_fixed(n_pages, max_ctx, vk_buffer_page_bytes.unwrap_or(page_bytes), swa_pool_bytes);
        let mut why = "Vulkan storage buffers are limited to 4 GiB";
        if q8_kv {
            // `VkExec` has a buffer for each layer, so one context may take more than 4 GiB in all. The pages beyond one
            // context stay within 4 GiB: nobody asked for that VRAM.
            let dims = cfg.kv_layer_dims();
            let largest = dims.iter().map(|&(n, hd)| crate::fit::kv_page_words(n, hd) as u64 * 4).max();
            let (one, longest) = cap_kv_pages_for_vulkan_fixed(0, max_ctx, largest.unwrap_or(page_bytes), 0);
            (pages, ctx) = (pages.max(one), longest);
            why = "above 4 GiB it holds one context only";
        }
        if ctx < max_ctx {
            note!(
                log,
                "ocak: a {max_ctx}-token context needs a KV buffer over Vulkan's 4 GiB limit; using {ctx}"
            );
        } else if pages < n_pages {
            note!(log, "ocak: KV pool limited to {pages} pages ({why})");
        }
        n_pages = pages;
        max_ctx = ctx;
    }
    #[cfg(feature = "vulkan")]
    let vk_kv_hadamard = matches!(backend, BackendKind::Vulkan)
        && matches!(
            ocak_vk::kv_mode(),
            ocak_vk::KvMode::HQ4 | ocak_vk::KvMode::HK8V4 | ocak_vk::KvMode::HK4V2
        );
    #[cfg(not(feature = "vulkan"))]
    let vk_kv_hadamard = false;
    let kv_hadamard = vk_kv_hadamard || matches!(hip_kv_mode, 4..=6);
    let kv_format = if let Some(mode) = cpu_kv_mode {
        mode.as_str()
    } else if kv_gtt {
        match (kv_pair_words, kv_hadamard) {
            (8, true) => "hk4v2-gtt",
            (10, true) => "hq4-gtt",
            (10, false) => "q4-gtt",
            (14, true) => "hk8v4-gtt",
            (14, false) => "k8v4-gtt",
            _ => "q8-gtt",
        }
    } else if kv_q8 {
        match (kv_pair_words, kv_hadamard) {
            (8, true) => "hk4v2",
            (10, true) => "hq4",
            (10, false) => "q4",
            (14, true) => "hk8v4",
            (14, false) => "k8v4",
            _ => "q8",
        }
    } else if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
        if host_budget {
            "mla-f32-host"
        } else {
            "mla-f16"
        }
    } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
        "mla-f16"
    } else if cfg.arch == "nemochonk" {
        "nemochonk-kv"
    } else if cfg.arch == "dory2" {
        "dory2-kv"
    } else if cfg.arch == "zaya1" {
        "zaya1-kv"
    } else if crate::nemotron_h_exec::is_nemotron_h(&cfg.arch) {
        "nemotron-h-kv"
    } else if cfg.arch == "inkling2_loop" {
        "inkling-f16"
    } else {
        "f16"
    };
    let kv_bytes = n_pages as u64 * page_bytes;
    Ok(MemPlan {
        n_cpu_moe,
        weight_bytes,
        hip_kv_mode,
        swa_plan,
        n_pages,
        max_ctx,
        page_bytes,
        fixed_kv_bytes: budget_offset,
        kv_format,
        kv_bytes,
    })
}

/// MoE layers whose experts live in host memory (GTT) instead of VRAM, so the rest of the model plus
/// the KV cache and prefill buffers fit. The fixed defaults (8 for Xing up to 11 GiB, otherwise 12) were
/// tuned on a 12 GB card; when less VRAM is free (a desktop using more of it) the count grows until the
/// device-resident weights fit the free VRAM minus a per-model reserve for KV and scratch, because
/// overcommitting makes amdgpu evict buffers to GTT and every kernel thrash. It never goes below the
/// tuned default. `OCAK_N_CPU_MOE=N` overrides.
pub(super) fn choose_n_cpu_moe(g: &GgufFile, arch: &str, backend: BackendKind, free_vram: Option<u64>, log: bool) -> usize {
    if let Some(n) = std::env::var("OCAK_N_CPU_MOE").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n;
    }
    let Some(spec) = crate::arch::arch_spec(arch) else {
        return 0;
    };
    let fixed = if arch == "xing4_0" && g.file_len() <= 11 * (1u64 << 30) {
        8
    } else {
        spec.default_cpu_moe
    };
    if spec.moe_vram_reserve_mb == 0 {
        return fixed;
    }
    // gpt-oss leaves about 500 MiB free with 1 GiB on Vulkan. HIP needs more next to the weights (FP16 KV) and cannot spill.
    let hip_extra = if arch == "gpt-oss" && matches!(backend, BackendKind::Hip) {
        512
    } else {
        0
    };
    let reserve = (spec.moe_vram_reserve_mb + hip_extra) << 20;
    let n_layers = moe_layer_count(g, arch);
    // Only HIP and Vulkan place experts on the device.
    if n_layers == 0 || matches!(backend, BackendKind::CpuAvx2) {
        return fixed;
    }
    let Some(free) = free_vram else { return fixed };
    let budget = free.saturating_sub(reserve);
    let total_model_bytes = model_weight_file_bytes(g);
    let derived = (0..=n_layers)
        .find(|&n| total_model_bytes.saturating_sub(offloaded_expert_bytes(g, arch, n)) <= budget)
        .unwrap_or(n_layers);
    // The fixed default is tuned for a 12 GB card; with the free VRAM known, a bigger card keeps more layers resident.
    let n = derived.min(n_layers);
    if n != fixed && log {
        eprintln!(
            "ocak: {} MiB VRAM free: keeping the experts of {n} layers in host memory (default {fixed})",
            free >> 20
        );
    }
    n
}

/// Total model weight file bytes, including experts stripped into a companion `.ocak-exp` sidecar.
pub(crate) fn model_weight_file_bytes(g: &GgufFile) -> u64 {
    #[cfg(feature = "vulkan")]
    if let Some(m) = crate::disk_expert_store::StrippedExpertManifest::from_gguf(g) {
        return g.file_len().saturating_add(m.total_expert_bytes());
    }
    g.file_len()
}

/// Layers with routed experts that `offloaded_expert_bytes` can move (0 for models that place experts themselves).
fn moe_layer_count(g: &GgufFile, arch: &str) -> usize {
    if crate::arch::arch_spec(arch).is_none_or(|s| s.moe_vram_reserve_mb == 0) {
        return 0;
    }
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

/// Free VRAM at load, for expert placement and the KV budget: the amdgpu telemetry, else (other Vulkan GPUs, Windows) the selected device's
/// `VK_EXT_memory_budget` free bytes, else its device-local heap size less a 768 MiB desktop reserve.
/// The sysfs figure is read only for an AMD device: with an NVIDIA card selected next to an amdgpu iGPU, sysfs
/// describes the iGPU.
pub(super) fn placement_free_vram(backend: BackendKind) -> Option<u64> {
    #[cfg(feature = "vulkan")]
    if matches!(backend, BackendKind::Vulkan) {
        let devs = ocak_vk::VkContext::list_devices().ok()?;
        let d = devs.get(ocak_vk::VkContext::selected_device_index(&devs).ok()?)?;
        if d.vendor_id == 0x1002 {
            if let Some(f) = vram_total_free(backend) {
                return Some(f);
            }
        }
        let free = d.vram_free.unwrap_or_else(|| d.vram_bytes.saturating_sub(768 << 20));
        // An integrated GPU's heap is system RAM.
        return Some(if d.discrete { free } else { crate::gpu_mem::clamp_to_host(free) });
    }
    vram_total_free(backend)
}

/// Free GPU-usable memory (bytes) on the AMD GPU that `backend` runs on (VRAM on discrete cards, VRAM + GTT clamped by
/// available host RAM on APUs), if telemetry is available.
pub(super) fn vram_total_free(backend: BackendKind) -> Option<u64> {
    let tel = crate::amd_gpu_in_use(backend)?.telemetry();
    (tel.vram_total_bytes > 0).then(|| tel.effective_free_bytes())
}

/// KV layout of the HIP backend: 0 packed FP16 (the default), 1 Q8, 2 K8+V4, 3 Q4, 4 HK8V4, 5 HQ4.
/// `OCAK_KV_QUANT=q8|k8v4|hk8v4|q4|hq4` selects a quantized layout (the same switch as on Vulkan);
/// `OCAK_HIP_Q8_KV` alone means Q8.
fn hip_kv_mode_from_env() -> u32 {
    match std::env::var("OCAK_KV_QUANT").ok().map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("q8") => 1,
        Some("k8v4") => 2,
        Some("q4") => 3,
        Some("hk8v4") => 4,
        Some("hq4") => 5,
        Some("hk4v2") => 6,
        _ => u32::from(std::env::var("OCAK_HIP_Q8_KV").is_ok()),
    }
}

/// u32 words of one K block plus one V block (32 values each) in Vulkan's KV layout: 18 (`q8`), 14 (`k8v4`), 10 (`q4`).
fn vk_kv_pair_words() -> u64 {
    #[cfg(feature = "vulkan")]
    {
        (ocak_vk::kv_k_words() + ocak_vk::kv_v_words()) as u64
    }
    #[cfg(not(feature = "vulkan"))]
    {
        18
    }
}

/// Bytes of one 16-token KV page, split into (global layers, sliding-window layers) by the per-layer SWA mask. `q8` is
/// the packed layout used by Vulkan's VkExec (`pair_words` u32 words per 32 values of K plus V, see `vk_kv_pair_words`).
fn kv_page_bytes_split(cfg: &ModelConfig, q8: bool, pair_words: u64, layer_swa: &[bool]) -> (u64, u64) {
    let page = PAGE_TOKENS as u64;
    let (mut global, mut swa) = (0u64, 0u64);
    for (i, (nkv, hd)) in cfg.kv_layer_dims().into_iter().enumerate() {
        let b = if q8 {
            page * (nkv * hd.div_ceil(32)) as u64 * pair_words * 4
        } else {
            2 * page * (nkv * hd) as u64 * 2
        };
        if layer_swa.get(i).copied().unwrap_or(false) {
            swa += b;
        } else {
            global += b;
        }
    }
    (global, swa)
}

/// Bytes of one 16-token KV page across all layers. With `per_layer` (the Vulkan executor) each layer is sized by its
/// own geometry; otherwise every layer is sized for the model-wide one (HIP's layout).
pub(super) fn kv_page_bytes(cfg: &ModelConfig, q8: bool, pair_words: u64, per_layer: bool) -> u64 {
    let page = PAGE_TOKENS as u64;
    let dims: Vec<(usize, usize)> = if per_layer {
        cfg.kv_layer_dims()
    } else {
        vec![(cfg.n_head_kv, cfg.head_dim); cfg.n_kv_layers]
    };
    dims.iter()
        .map(|&(nkv, hd)| {
            if q8 {
                // Same layout as ocak_vk::kv_page_words: 32-value blocks padded per head.
                page * (nkv * hd.div_ceil(32)) as u64 * pair_words * 4
            } else {
                2 * page * (nkv * hd) as u64 * 2
            }
        })
        .sum()
}

/// The largest batch in which `VkExec` prefills a MoE model with `in_host` bytes of experts outside VRAM.
#[cfg(feature = "vulkan")]
fn vk_moe_batch(backend: BackendKind, in_host: u64) -> Option<usize> {
    matches!(backend, BackendKind::Vulkan).then(|| crate::expert_disk::largest_batch(in_host))
}

#[cfg(not(feature = "vulkan"))]
fn vk_moe_batch(_: BackendKind, _: u64) -> Option<usize> {
    None
}

/// Expert tensors placed in GTT/host memory do not consume VRAM, so subtract them from the
/// GGUF file size before budgeting KV cache space.
fn offloaded_expert_bytes(g: &GgufFile, arch: &str, n_cpu: usize) -> u64 {
    let mut sum = 0u64;
    let is_stacked_moe = crate::arch::arch_spec(arch).is_some_and(|s| s.moe_vram_reserve_mb > 0 && arch != "inkling2_loop");
    if is_stacked_moe {
        #[cfg(feature = "vulkan")]
        let split_manifest = crate::disk_expert_store::StrippedExpertManifest::from_gguf(g);
        let bytes_of = |name: &str| -> Option<u64> {
            if let Some(t) = g.tensor(name) {
                return Some(t.n_bytes);
            }
            #[cfg(feature = "vulkan")]
            if let Some(m) = split_manifest.as_ref().and_then(|m| m.tensor(name)) {
                return Some(m.n_bytes);
            }
            None
        };
        let mut layers = Vec::new();
        for i in 0..512 {
            if bytes_of(&format!("blk.{i}.ffn_gate_exps.weight")).is_some()
                || bytes_of(&format!("blk.{i}.ffn_gate_up_exps.weight")).is_some()
            {
                layers.push(i);
            }
        }
        for i in layers.into_iter().rev().take(n_cpu) {
            for name in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_up_exps.weight",
            ] {
                if let Some(b) = bytes_of(&format!("blk.{i}.{name}")) {
                    sum += b;
                }
            }
        }
    } else if arch == "inkling2_loop" {
        let n_phys = g.arch_u64("block_count").unwrap_or(0) as usize;
        let start = g.arch_u64("loop.start").unwrap_or(0) as usize;
        let end = g.arch_u64("loop.end").unwrap_or(0) as usize;
        let mut order: Vec<usize> = (start..end.max(start)).collect();
        order.extend(0..start);
        order.extend(end..n_phys);
        for i in order.into_iter().rev().take(n_cpu) {
            for name in [
                "ffn_gate_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_up_exps.tb_data",
                "ffn_down_exps.tb_data",
            ] {
                if let Some(t) = g.tensor(&format!("blk.{i}.{name}")) {
                    sum += t.n_bytes;
                }
            }
        }
    }
    sum
}

/// Inkling's VRAM KV cache grows only with full-attention slots; SWA slots are capped rings.
/// Returns (bytes per 16 tokens of growth, one-off bytes for the SWA rings).
fn inkling_kv_plan(g: &GgufFile, max_ctx: usize) -> (u64, u64) {
    let n_phys = g.arch_u64("block_count").unwrap_or(0) as usize;
    let start = g.arch_u64("loop.start").unwrap_or(0) as usize;
    let end = g.arch_u64("loop.end").unwrap_or(0) as usize;
    let passes = g.arch_u64("loop.count").unwrap_or(1) as usize;
    let span = end.saturating_sub(start).max(1);
    let n_slot = n_phys + passes.saturating_sub(1) * span;
    let hd = g.arch_u64("attention.key_length").unwrap_or(128) as usize;
    let n_kv = g
        .ints("inkling2_loop.attention.head_count_kv")
        .and_then(|a| a.first().copied())
        .unwrap_or(g.arch_u64("attention.head_count_kv").unwrap_or(1) as i64)
        .max(1) as usize;
    let kv_dim = n_kv * hd;
    let n_swa = g.arch_u64("attention.sliding_window").unwrap_or(0) as usize;
    let pat = g.ints("inkling2_loop.attention.sliding_window_pattern");
    let pb_worst = 2048usize;
    let mut full = 0u64;
    let mut swa = 0u64;
    for il in 0..n_slot {
        let ip = if il < n_phys { il } else { start + (il - n_phys) % span };
        let is_swa = pat.as_ref().and_then(|a| a.get(ip)).map(|&v| v != 0).unwrap_or(false);
        if is_swa {
            swa += (max_ctx.min(n_swa + 16 + pb_worst) * kv_dim * 4) as u64;
        } else {
            full += 1;
        }
    }
    (full.max(1) * PAGE_TOKENS as u64 * kv_dim as u64 * 4, swa)
}

/// Available host RAM for f32/GTT KV caches, reserving a share of host RAM for the OS, weights and runtime.
/// Keeps a 6 GiB margin on >=30 GiB desktops, scaling down to 1 GiB on 8–16 GiB laptops so small-RAM machines
/// still get a usable host KV budget.
fn host_kv_budget_from(total_bytes: u64, available_bytes: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    let reserve = if total_bytes > 0 {
        (total_bytes / 5).clamp(GIB, 6 * GIB)
    } else {
        GIB
    };
    available_bytes.saturating_sub(reserve)
}

fn host_kv_budget() -> Option<u64> {
    let mem = ocak_sysfs::amdgpu::own_memory();
    (mem.available_bytes > 0).then(|| host_kv_budget_from(mem.total_bytes, mem.available_bytes))
}

/// Largest KV buffer a Vulkan executor may allocate: storage buffer ranges end at 4 GiB - 1, and the
/// page size is a whole number of bytes per page across all layers, so keep a little slack.
pub(super) const VK_MAX_KV_BYTES: u64 = (1u64 << 32) - 64 * 1024 * 1024;

/// Applies the 4 GiB Vulkan buffer limit to a KV pool of `n_pages` pages of `page_bytes` for a
/// `max_ctx`-token context: fewer pages, and a shorter context only when a single full context does
/// not fit. Returns `(n_pages, max_ctx)`.
#[cfg(test)]
pub(super) fn cap_kv_pages_for_vulkan(n_pages: usize, max_ctx: usize, page_bytes: u64) -> (usize, usize) {
    cap_kv_pages_for_vulkan_fixed(n_pages, max_ctx, page_bytes, 0)
}

/// As `cap_kv_pages_for_vulkan`, with `fixed_bytes` of the same buffer already taken (the SWA ring pool).
fn cap_kv_pages_for_vulkan_fixed(n_pages: usize, max_ctx: usize, page_bytes: u64, fixed_bytes: u64) -> (usize, usize) {
    let cap = (VK_MAX_KV_BYTES.saturating_sub(fixed_bytes) / page_bytes.max(1)) as usize;
    let mut max_ctx = max_ctx;
    let min_pages = |ctx: usize| ctx.div_ceil(PAGE_TOKENS) + 16;
    if cap < min_pages(max_ctx) {
        let fit_ctx = (cap.saturating_sub(16) * PAGE_TOKENS) / 256 * 256;
        max_ctx = fit_ctx.max(2048).min(max_ctx);
    }
    (n_pages.min(cap).max(min_pages(max_ctx)), max_ctx)
}

/// Headroom left free when sizing the KV cache: 512 MiB on AMD APUs, 384 MiB on <=4 GiB discrete cards
/// (128 MiB above `dense_reserve_overhead`'s 256 MiB so `VkContext::new()` allocations never push clamped
/// contexts into host-memory layer spills), and 768 MiB on larger or integrated GPUs. A model that `spills` layers to host
/// memory in any case gets 256 MiB on the small cards: there the context is worth more than a part of a layer.
pub(crate) fn kv_budget_margin(total_vram: Option<u64>, discrete: bool, apu: bool, spills: bool) -> u64 {
    if apu {
        512 << 20
    } else if discrete && total_vram.is_some_and(|t| t > 0 && t <= (4u64 << 30)) {
        if spills {
            256 << 20
        } else {
            384 << 20
        }
    } else {
        768 << 20
    }
}

/// Total device-local VRAM and whether the selected Vulkan device is discrete.
pub(crate) fn selected_gpu_info() -> Option<(u64, bool)> {
    crate::selected_gpu().map(|d| (d.vram_bytes, d.discrete))
}

/// KV budget: the free GPU memory at load (`placement_free_vram`) less the weights and a margin.
fn vram_kv_budget(backend: BackendKind, free: Option<u64>, weight_bytes: u64, vram_info: Option<(u64, bool)>, spills: bool) -> Option<u64> {
    let free = free?;
    let apu = crate::amd_gpu_in_use(backend).is_some_and(|d| d.telemetry().is_apu());
    let (total_vram, discrete) = match vram_info {
        Some((t, d)) => (Some(t), d),
        None => (None, false),
    };
    let margin = kv_budget_margin(total_vram, discrete, apu, spills);
    Some(free.saturating_sub(weight_bytes).saturating_sub(margin))
}
