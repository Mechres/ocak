//! Native transformer engine: llama/qwen2/qwen3/gemma3 dense and Qwen3-MoE GGUF models on Vulkan or CPU.
pub mod arch;
pub mod asr;
pub mod audio_gemma;
#[cfg(feature = "vulkan")]
pub mod audio_gemma_vk;
pub mod config;
pub mod cpu_exec;
pub mod engine;
pub mod exec;
pub mod expert_cache;
#[cfg(feature = "hip")]
pub mod hip_exec;
#[cfg(feature = "vulkan")]
pub mod inkling_exec;
#[cfg(feature = "hip")]
pub mod inkling_hip;
pub mod mtp;
pub mod nemochonk_exec;
#[cfg(feature = "vulkan")]
pub mod nemochonk_vk;
pub mod qwen4_exec;
#[cfg(feature = "vulkan")]
pub mod qwen4_vk;
pub mod sampler;
pub mod stop;
pub mod swa_pool;
pub mod vision;
pub mod vision_gemma;
#[cfg(feature = "vulkan")]
pub mod vision_gemma_vk;
#[cfg(feature = "vulkan")]
pub mod vision_vk;
#[cfg(feature = "vulkan")]
pub mod vk_exec;
pub mod xing_exec;
#[cfg(feature = "hip")]
pub mod xing_hip;

pub use config::{is_native_arch, ModelConfig};
pub use engine::{
    ActiveSlot, BackendKind, DraftChoice, EngineOptions, FinishReason, GenRequest, GenResult, NativeEngine, PendingSlot, ThinkingCfg,
    Timings, TokenLogprob,
};
pub use exec::{EngineError, Executor, Out, SlotStep};
pub use sampler::{Sampler, SamplerParams};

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
pub(crate) fn qwen4_vk_batch() -> usize {
    let vram = ocak_sysfs::amdgpu::discover_amd_gpu()
        .map(|d| d.telemetry().vram_total_bytes)
        .unwrap_or(0);
    qwen4_vk_batch_for(vram)
}
