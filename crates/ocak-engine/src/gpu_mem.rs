//! Free GPU memory of the device ocak actually runs on, for placement decisions.
//!
//! amdgpu's sysfs is the most precise source (it counts every process and, on an APU, GTT too), but it describes an AMD
//! card: with an NVIDIA or Intel GPU selected next to an amdgpu (often integrated) one it would describe the wrong
//! device. Every other GPU gets the driver's own `VK_EXT_memory_budget` figure.

use ocak_sysfs::amdgpu::GpuTelemetry;
use ocak_vk::VkContext;

const AMD: u32 = 0x1002;

/// amdgpu telemetry, only when `ctx` is an AMD device.
pub fn amd_telemetry(ctx: &VkContext) -> Option<GpuTelemetry> {
    if ctx.vendor_id() != AMD {
        return None;
    }
    ocak_sysfs::amdgpu::discover_amd_gpu()
        .map(|d| d.telemetry())
        .filter(|t| t.vram_total_bytes > 0)
}

/// Free GPU-usable memory now: the amdgpu figure on AMD (VRAM + GTT clamped by available RAM on an APU), otherwise the
/// driver's memory budget (clamped by available RAM on an integrated GPU, whose heap is system RAM). `None` when neither
/// is known.
pub fn free_vram(ctx: &VkContext) -> Option<u64> {
    if let Some(t) = amd_telemetry(ctx) {
        return Some(t.effective_free_bytes());
    }
    let f = ctx.vram_free()?;
    Some(if ctx.is_integrated() { clamp_to_host(f) } else { f })
}

/// Whether the GPU's memory is system RAM (an AMD APU by the sysfs heuristic, or any integrated GPU).
pub fn is_uma(ctx: &VkContext) -> bool {
    amd_telemetry(ctx).map_or_else(|| ctx.is_integrated(), |t| t.is_apu())
}

/// `bytes` clamped by the host's available RAM, when known.
pub fn clamp_to_host(bytes: u64) -> u64 {
    match ocak_sysfs::amdgpu::host_memory().available_bytes {
        0 => bytes,
        a => bytes.min(a),
    }
}

/// Whether keeping `bytes` more of parked conversations in host memory leaves enough RAM free (`OCAK_PARK_RESERVE_MB`,
/// default 2048); true when the available RAM is unknown.
pub(crate) fn host_has_room(bytes: u64) -> bool {
    let mb = std::env::var("OCAK_PARK_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok());
    let want = bytes + (mb.unwrap_or(2048) << 20);
    clamp_to_host(want) == want
}
