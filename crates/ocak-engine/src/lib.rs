//! Native transformer engine: llama/qwen2/qwen3/gemma3 dense and Qwen3-MoE GGUF models on Vulkan or CPU.
#[cfg(feature = "vulkan")]
mod alloc_ahead;
pub mod arch;
pub mod audio;
pub mod canvas;
pub mod config;
pub mod cpu_exec;
pub mod decision;
pub mod delta_mla_exec;
#[cfg(feature = "vulkan")]
pub mod delta_mla_vk;
#[cfg(feature = "vulkan")]
pub mod dflash;
#[cfg(feature = "vulkan")]
pub mod disk_expert_store;
pub mod dory2_exec;
#[cfg(feature = "vulkan")]
pub mod dory2_vk;
mod draft_gate;
#[cfg(feature = "vulkan")]
mod draft_window;
pub mod drafter;
pub mod engine;
pub mod exec;
pub mod expert_cache;
#[cfg(feature = "vulkan")]
mod expert_disk;
pub mod fit;
mod gemma_encoder;
#[cfg(feature = "vulkan")]
pub mod gpu_mem;
#[cfg(feature = "hip")]
pub mod hip_exec;
#[cfg(feature = "vulkan")]
pub mod inkling_exec;
#[cfg(feature = "hip")]
pub mod inkling_hip;
pub mod linear_snaps;
mod lookup;
pub mod mtp;
pub mod nemochonk_exec;
#[cfg(feature = "vulkan")]
pub mod nemochonk_mtp;
#[cfg(feature = "vulkan")]
pub mod nemochonk_vk;
pub mod nemotron_h_exec;
#[cfg(feature = "vulkan")]
pub mod nemotron_h_vk;
#[cfg(feature = "vulkan")]
mod neutrino;
mod nn;
pub mod qwen4_exec;
#[cfg(feature = "hip")]
pub mod qwen4_hip;
#[cfg(feature = "vulkan")]
pub mod qwen4_vk;
pub mod rba_kv;
pub mod rba_nvme;
mod safetensors;
pub mod sampler;
#[cfg(feature = "vulkan")]
mod seq_store;
mod source;
#[cfg(feature = "vulkan")]
pub mod split;
pub mod stop;
mod submit_pace;
pub mod swa_pool;
pub mod text_encoder;
pub mod vision;
pub mod vision_gemma;
#[cfg(feature = "vulkan")]
pub mod vision_gemma_vk;
pub mod vision_minicpm;
#[cfg(feature = "vulkan")]
pub mod vision_minicpm_vk;
pub mod vision_muse;
#[cfg(feature = "vulkan")]
pub mod vision_muse_vk;
pub mod vision_qwen25;
#[cfg(feature = "vulkan")]
pub mod vision_qwen25_vk;
#[cfg(feature = "vulkan")]
pub mod vision_vk;
#[cfg(feature = "vulkan")]
pub mod vk_exec;
pub mod xing_exec;
#[cfg(feature = "hip")]
pub mod xing_hip;
pub mod zaya_exec;
#[cfg(feature = "vulkan")]
pub mod zaya_vk;

pub use config::{is_native_arch, ModelConfig};
pub use engine::{
    normalize, ActiveSlot, BackendKind, DraftChoice, EmbedInput, EngineOptions, FinishReason, GenRequest, GenResult, Generated,
    NativeEngine, PendingSlot, ThinkingCfg, Timings, TokenLogprob,
};
pub use exec::{EngineError, Executor, Out, SlotStep};
pub use sampler::{Sampler, SamplerParams};

/// Eligible GPU device summary (for `ocak hw` and the Web UI device switcher).
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub subgroup_size: u32,
    pub vram_bytes: u64,
    pub discrete: bool,
    /// PCI address ("0000:0d:00.0"), when the driver reports it.
    pub pci: Option<String>,
}

/// Lists eligible Vulkan 1.3+ compute GPUs in 0-based selection order.
pub fn list_gpu_devices() -> Vec<GpuDeviceInfo> {
    #[cfg(feature = "vulkan")]
    {
        ocak_vk::VkContext::list_devices()
            .unwrap_or_default()
            .into_iter()
            .map(|d| GpuDeviceInfo {
                index: d.index,
                name: d.name,
                vendor_id: d.vendor_id,
                subgroup_size: d.subgroup_size,
                vram_bytes: d.vram_bytes,
                discrete: d.discrete,
                pci: d.pci,
            })
            .collect()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Vec::new()
    }
}

/// Returns the active GPU selector (`None` = automatic).
pub fn preferred_gpu() -> Option<String> {
    #[cfg(feature = "vulkan")]
    {
        ocak_vk::preferred_gpu()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        std::env::var("OCAK_GPU")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    }
}

/// Set once a single GPU was chosen at run time (Web UI): the list of `--gpus` no longer counts.
static ONE_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `OCAK_GPUS` / `--gpus`: the cards one model may be split over, as given.
pub fn gpu_list() -> Option<String> {
    let list = std::env::var("OCAK_GPUS").ok()?.trim().to_string();
    (!list.is_empty() && !ONE_GPU.load(std::sync::atomic::Ordering::Relaxed)).then_some(list)
}

/// Passes the GPU options of the command line on to the engine. Call before other threads run: it sets variables.
pub fn set_gpu_options(gpu: Option<&str>, gpus: Option<&str>, split: Option<&str>, draft: Option<&str>) -> Result<(), String> {
    let given = |v: Option<&str>| v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let (gpu, gpus, split) = (given(gpu), given(gpus), given(split));
    if gpu.is_some() && gpus.is_some() {
        return Err("--gpu picks one card and --gpus several: give only one of them (or OCAK_GPU / OCAK_GPUS)".into());
    }
    if split.is_some() && gpus.is_none() {
        return Err("--gpu-split needs --gpus".into());
    }
    let vars = [
        ("OCAK_GPU", gpu),
        ("OCAK_GPUS", gpus),
        ("OCAK_GPU_SPLIT", split),
        ("OCAK_DRAFT_GPU", given(draft)),
    ];
    for (name, v) in vars {
        if let Some(v) = v {
            std::env::set_var(name, v);
        }
    }
    Ok(())
}

/// Sets the process-wide preferred GPU for subsequent Vulkan and HIP context creations.
pub fn set_preferred_gpu(selector: Option<String>) {
    ONE_GPU.store(true, std::sync::atomic::Ordering::Relaxed);
    #[cfg(feature = "vulkan")]
    ocak_vk::set_preferred_gpu(selector.clone());
    #[cfg(feature = "hip")]
    ocak_hip::set_preferred_gpu(selector);
    #[cfg(not(any(feature = "vulkan", feature = "hip")))]
    let _ = selector;
}

/// Validates `selector` (`None` = auto) against `devices` and returns the matching index.
pub fn resolve_gpu_index(devices: &[GpuDeviceInfo], selector: Option<&str>) -> Result<usize, String> {
    #[cfg(feature = "vulkan")]
    {
        let vk_devs: Vec<ocak_vk::VkDeviceInfo> = devices
            .iter()
            .map(|d| ocak_vk::VkDeviceInfo {
                index: d.index,
                name: d.name.clone(),
                vendor_id: d.vendor_id,
                subgroup_size: d.subgroup_size,
                vram_bytes: d.vram_bytes,
                vram_free: None,
                discrete: d.discrete,
                pci: d.pci.clone(),
            })
            .collect();
        ocak_vk::VkContext::resolve_device_index(&vk_devs, selector).map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (devices, selector);
        Err("Vulkan backend not enabled".into())
    }
}

/// The Vulkan GPU that will be used (cached per GPU preference, so planning loops and status requests do not create a
/// Vulkan instance each time).
pub fn selected_gpu() -> Option<GpuDeviceInfo> {
    type Cached = Option<(Option<String>, Option<GpuDeviceInfo>)>;
    static LAST: std::sync::Mutex<Cached> = std::sync::Mutex::new(None);
    let want = preferred_gpu();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, r)) = last.as_ref().filter(|(w, _)| *w == want) {
        return r.clone();
    }
    let mut devs = list_gpu_devices();
    let r = resolve_gpu_index(&devs, want.as_deref())
        .ok()
        .and_then(|i| devs.iter().position(|d| d.index == i))
        .map(|p| devs.swap_remove(p));
    *last = Some((want, r.clone()));
    r
}

/// `OCAK_DRAFT_GPU` / `--draft-gpu`: the card for the DFlash drafter, if it is another one than the model's: `last` for a
/// model on several cards, where the drafter uses the last one's tables, else the selected card.
/// An error when it names no card here.
pub(crate) fn draft_gpu(last: Option<usize>) -> Result<Option<GpuDeviceInfo>, String> {
    let sel = std::env::var("OCAK_DRAFT_GPU").unwrap_or_default();
    let sel = sel.trim();
    if sel.is_empty() || sel.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let mut devs = list_gpu_devices();
    let index = resolve_gpu_index(&devs, Some(sel)).map_err(|e| format!("--draft-gpu: {}", e.replace("OCAK_GPU", "OCAK_DRAFT_GPU")))?;
    // For tests on a machine with one card: a second context with its own copies on the same card.
    let force = std::env::var("OCAK_DRAFT_GPU_FORCE").is_ok_and(|v| v == "1");
    if !force && last.or_else(|| selected_gpu().map(|d| d.index)) == Some(index) {
        return Ok(None);
    }
    Ok(devs.iter().position(|d| d.index == index).map(|p| devs.swap_remove(p)))
}

/// The AMD card that `backend` runs on, for its memory figures. With several AMD cards it is found by its PCI address.
/// `None` when the selected GPU is not an AMD one.
pub fn amd_gpu_in_use(backend: BackendKind) -> Option<ocak_sysfs::amdgpu::GpuDevice> {
    use ocak_sysfs::amdgpu::{amd_gpu_at, discover_amd_gpu};
    match backend {
        BackendKind::Vulkan => match selected_gpu() {
            Some(d) if d.vendor_id != 0x1002 => None,
            Some(d) => amd_gpu_at(d.pci.as_deref()),
            None => discover_amd_gpu(),
        },
        // HIP numbers its devices on its own. Its library is only asked when there is a choice.
        #[cfg(feature = "hip")]
        BackendKind::Hip if ocak_sysfs::amdgpu::amd_gpu_count() > 1 => amd_gpu_at(ocak_hip::HipContext::selected_pci().as_deref()),
        _ => discover_amd_gpu(),
    }
}

/// Whether the GPU that will be used is an AMD integrated one. An AMD iGPU next to the discrete GPU in use does not count.
pub fn amd_apu_selected() -> bool {
    selected_gpu().is_some_and(|d| !d.discrete && d.vendor_id == 0x1002)
}

/// On integrated GPUs (AMD APUs or Intel iGPUs) with at most 16 GiB of RAM, or discrete GPUs with at most 4 GiB of
/// VRAM: `hk8v4` instead of `q8` as the default KV layout (22 % smaller). The 4-bit-key layouts are smaller still, but
/// break small models with outlier-heavy keys, the ones such machines run: Qwen3-1.7B has a KL of 0.5 against `q8` with
/// `hq4` and 0.02 with `hk8v4`. Call before any Vulkan context exists.
pub fn configure_apu_defaults() {
    #[cfg(feature = "vulkan")]
    {
        let ram = ocak_sysfs::amdgpu::host_memory().total_bytes;
        let sel = selected_gpu();
        if ram > 0 && ram <= (16u64 << 30) && sel.as_ref().is_some_and(|d| !d.discrete) {
            ocak_vk::set_default_kv_mode(ocak_vk::KvMode::HK8V4);
            return;
        }
        let low_vram = sel.is_some_and(|d| d.discrete && d.vram_bytes > 0 && d.vram_bytes <= (4u64 << 30));
        if low_vram {
            ocak_vk::set_default_kv_mode(ocak_vk::KvMode::HK8V4);
        }
    }
}

/// GPU tests load whole models; run concurrently on one card they thrash VRAM and can wedge the
/// amdgpu driver (threads stuck on buffer-object locks), so they take this lock.
#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Prefill chunk (tokens) of the Qwen4 Vulkan executor for a GPU with `vram_bytes` of device-local
/// memory: 2048 on 14+ GiB GPUs (fills grouped MoE BN=64 tiles for ~+7.6% prefill on 16 GB cards),
/// 1024 on <=12 GiB GPUs (avoids spending +416 MiB scratch at the expense of expert caches / max_ctx).
/// `OCAK_QWEN4_PB` (clamped to 256..=3072) overrides it.
pub(crate) fn qwen4_vk_batch_for(vram_bytes: u64) -> usize {
    if let Ok(v) = std::env::var("OCAK_QWEN4_PB") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(256, 3072);
        }
    }
    if vram_bytes >= (14u64 << 30) {
        2048
    } else {
        1024
    }
}

/// Prefill chunk (tokens) of the Qwen4 Vulkan executor, shared with the engine's VRAM planning.
/// Sized, like the executor's own choice, from the selected Vulkan device's device-local heap.
pub(crate) fn qwen4_vk_batch() -> usize {
    #[cfg(feature = "vulkan")]
    let vram = ocak_vk::VkContext::list_devices().ok().and_then(|devs| {
        devs.get(ocak_vk::VkContext::selected_device_index(&devs).ok()?)
            .map(|d| d.vram_bytes)
    });
    #[cfg(not(feature = "vulkan"))]
    let vram: Option<u64> = None;
    qwen4_vk_batch_for(vram.unwrap_or_else(|| {
        ocak_sysfs::amdgpu::discover_amd_gpu()
            .map(|d| d.telemetry().vram_total_bytes)
            .unwrap_or(0)
    }))
}
