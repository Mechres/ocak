//! Native transformer engine: llama/qwen2/qwen3/gemma3 dense and Qwen3-MoE GGUF models on Vulkan or CPU.
pub mod arch;
pub mod audio;
pub mod canvas;
pub mod config;
pub mod cpu_exec;
pub mod delta_mla_exec;
#[cfg(feature = "vulkan")]
pub mod delta_mla_vk;
#[cfg(feature = "vulkan")]
pub mod dflash;
pub mod dory2_exec;
#[cfg(feature = "vulkan")]
pub mod dory2_vk;
mod draft_gate;
pub mod drafter;
pub mod engine;
pub mod exec;
pub mod expert_cache;
pub mod fit;
#[cfg(feature = "vulkan")]
pub mod gpu_mem;
#[cfg(feature = "hip")]
pub mod hip_exec;
#[cfg(feature = "vulkan")]
pub mod inkling_exec;
#[cfg(feature = "hip")]
pub mod inkling_hip;
mod lookup;
pub mod mtp;
pub mod nemochonk_exec;
#[cfg(feature = "vulkan")]
pub mod nemochonk_vk;
pub mod nemotron_h_exec;
#[cfg(feature = "vulkan")]
pub mod nemotron_h_vk;
mod nn;
pub mod qwen4_exec;
#[cfg(feature = "hip")]
pub mod qwen4_hip;
#[cfg(feature = "vulkan")]
pub mod qwen4_vk;
mod safetensors;
pub mod sampler;
#[cfg(feature = "vulkan")]
mod seq_store;
pub mod stop;
#[cfg(feature = "vulkan")]
mod submit_pace;
pub mod swa_pool;
pub mod vision;
pub mod vision_gemma;
#[cfg(feature = "vulkan")]
pub mod vision_gemma_vk;
pub mod vision_muse;
#[cfg(feature = "vulkan")]
pub mod vision_muse_vk;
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
    ActiveSlot, BackendKind, DraftChoice, EngineOptions, FinishReason, GenRequest, GenResult, Generated, NativeEngine, PendingSlot,
    ThinkingCfg, Timings, TokenLogprob,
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

/// Sets the process-wide preferred GPU for subsequent Vulkan and HIP context creations.
pub fn set_preferred_gpu(selector: Option<String>) {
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

/// Whether the GPU that will be used is an AMD integrated one. An AMD iGPU next to the discrete GPU in use does not count.
pub fn amd_apu_selected() -> bool {
    #[cfg(feature = "vulkan")]
    {
        type Cached = Option<(Option<String>, bool)>;
        static LAST: std::sync::Mutex<Cached> = std::sync::Mutex::new(None);
        let want = preferred_gpu();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, r)) = last.as_ref().filter(|(w, _)| *w == want) {
            return *r;
        }
        let devs = list_gpu_devices();
        let r = resolve_gpu_index(&devs, want.as_deref())
            .ok()
            .and_then(|i| devs.iter().find(|d| d.index == i))
            .is_some_and(|d| !d.discrete && d.vendor_id == 0x1002);
        *last = Some((want, r));
        r
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

/// On AMD APUs with at most 16 GiB of RAM: `hk8v4` instead of `q8` as the default KV layout (22 % smaller). The 4-bit-key
/// layouts are smaller still, but break small models with outlier-heavy keys, the ones such machines run: Qwen3-1.7B has a
/// KL of 0.5 against `q8` with `hq4` and 0.02 with `hk8v4`. Call before any Vulkan context exists.
pub fn configure_apu_defaults() {
    #[cfg(feature = "vulkan")]
    {
        let ram = ocak_sysfs::amdgpu::host_memory().total_bytes;
        if ram > 0 && ram <= (16u64 << 30) && amd_apu_selected() {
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
