//! Device setup (`VkContext`), uploads / downloads and the shared execution state.
use crate::*;
use ash::{vk, Device, Entry, Instance};
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) struct ExecState {
    pub(crate) cmd_pool: vk::CommandPool,
    pub(crate) cmd_buf: vk::CommandBuffer,
    pub(crate) desc_pool: vk::DescriptorPool,
    pub(crate) fence: vk::Fence,
    pub(crate) staging_buf: vk::Buffer,
    pub(crate) staging_mem: vk::DeviceMemory,
    pub(crate) staging_ptr: *mut u8,
    pub(crate) staging_cap: u64,
    /// GPU profiling (OCAK_GPU_PROFILE=1): timestamp pool and the pipeline name of each
    /// timed dispatch in the current recording.
    pub(crate) qpool: vk::QueryPool,
    pub(crate) q_names: Vec<&'static str>,
    /// Pipelined weight uploads (`upload_async`): two command buffers / fences, each owning half
    /// of the staging buffer, so the CPU copy of one chunk overlaps the DMA of the previous one.
    /// Every other use of this state drains them first (`drain_async`).
    pub(crate) up_cmds: [vk::CommandBuffer; 2],
    pub(crate) up_fences: [vk::Fence; 2],
    pub(crate) up_pending: [bool; 2],
    pub(crate) up_next: usize,
    /// `Recorder::split`: the second command buffer / fence a recording alternates with. While `split_pending` the
    /// previously submitted part is still in flight on `alt_fence`.
    pub(crate) alt_cmd: vk::CommandBuffer,
    pub(crate) alt_fence: vk::Fence,
    pub(crate) split_pending: bool,
    /// Steps recorded in advance (`Recorder::begin_ahead`): two command buffers in turn, as one can still run while the
    /// next is recorded. `ahead_last` is the one recorded last, `ahead_ticket` its number and `ahead_frees` the value of
    /// `VkContext::frees` when its recording began.
    pub(crate) ahead_cmds: [vk::CommandBuffer; 2],
    pub(crate) ahead_last: usize,
    pub(crate) ahead_ticket: u64,
    pub(crate) ahead_frees: u64,
}

unsafe impl Send for ExecState {}

pub struct VkContext {
    pub(crate) _entry: Entry,
    pub(crate) instance: Instance,
    pub(crate) _phys: vk::PhysicalDevice,
    pub(crate) device: Device,
    pub(crate) push_desc: Option<ash::khr::push_descriptor::Device>,
    pub(crate) queue: vk::Queue,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(crate) device_name: String,
    pub(crate) pci: Option<String>,
    pub(crate) subgroup_size: u32,
    pub(crate) vram_bytes: u64,
    pub(crate) discrete: bool,
    pub(crate) use_tn16: bool,
    /// Compute units, for `select::qmm_build`. 0, and no pipelines for it, unless `OCAK_QMM_ACC=auto` and the GPU is like the
    /// one its choices were measured on: RDNA before RDNA3, not with RADV (not measured), with an int8 dot product.
    pub(crate) qmm_cus: u32,
    /// Prefill matmuls on the matrix units (`coopmat::pick`): `false` unless asked for.
    pub(crate) coopmat: bool,
    /// Whether batched prefill matmuls use the int8 dot-product kernel (`select::use_mmq_prefill`).
    pub(crate) use_mmq_prefill: bool,
    /// Whether matvecs for several tokens take 4 rows per subgroup (`select::row_tiles`).
    pub(crate) row_tiles: bool,
    /// Smallest batch for the tiled matmuls (`select::qmmt_min_batch`).
    pub(crate) qmmt_min: u32,
    /// AMD RDNA3 or later (`select::is_rdna3_plus`).
    pub(crate) rdna3_plus: bool,
    /// Whether the device supports `shaderFloat16` (required only for the fp16 tiled matmul / flash prefill kernels).
    pub(crate) has_fp16: bool,
    /// `shaderInt16`: the trellis decoder does its hash on two states at a time.
    pub(crate) has_int16: bool,
    /// Whether `VK_EXT_memory_budget` is supported on this physical device (cached once to avoid re-enumerating extensions).
    pub(crate) has_memory_budget: bool,
    pub(crate) pipelines: Pipelines,
    /// Built when a model with packed weights is loaded.
    pub(crate) packed: std::sync::OnceLock<crate::recorder::packed::PackedPipelines>,
    pub(crate) iq_buf: vk::Buffer,
    pub(crate) iq_mem: vk::DeviceMemory,
    /// Device-local scratch for split-K attention partials (bump-allocated per recording).
    pub(crate) attn_scratch: vk::Buffer,
    /// Size of `attn_scratch` (differs between `new`, `new_light`, and low-VRAM GPUs).
    pub(crate) attn_scratch_bytes: u64,
    pub(crate) attn_scratch_mem: vk::DeviceMemory,
    pub(crate) q8_scratch: vk::Buffer,
    /// Size of `q8_scratch` (smaller on <=4 GiB GPUs).
    pub(crate) q8_scratch_bytes: u64,
    pub(crate) q8_scratch_mem: vk::DeviceMemory,
    pub(crate) exec: Mutex<ExecState>,
    /// Set while `upload_async` copies may be in flight, so `Buffer::drop` knows to wait for
    /// them (cleared by `drain_async`). Never set while a `Recorder` holds `exec`.
    pub(crate) async_pending: AtomicBool,
    /// Buffers freed so far: a step recorded in advance is not used after one (`Recorder::ahead_valid`).
    pub(crate) frees: std::sync::atomic::AtomicU64,
    pub(crate) ts_period_ns: f64,
    /// Async copy queue (`copy_async`), when the device has a second compute queue family.
    pub(crate) copyq: Option<crate::copyq::CopyQueue>,
    /// Queue families sharing every user buffer (main + copy queue), empty without a copy queue.
    pub(crate) share_families: Vec<u32>,
}

pub(crate) const MIXED_DOT_EXT: &CStr = c"VK_VALVE_shader_mixed_float_dot_product";

/// VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE (not in ash 0.38).
#[repr(C)]
pub(crate) struct MixedDotFeatures {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    pub(crate) f16_acc32: vk::Bool32,
    pub(crate) f16_acc16: vk::Bool32,
    pub(crate) bf16_acc: vk::Bool32,
    pub(crate) f8_acc32: vk::Bool32,
}

impl Default for MixedDotFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_673_000),
            p_next: std::ptr::null_mut(),
            f16_acc32: 0,
            f16_acc16: 0,
            bf16_acc: 0,
            f8_acc32: 0,
        }
    }
}

pub(crate) const STAGING_SIZE: u64 = 64 * 1024 * 1024;

/// `copy_nonoverlapping` of `n` bytes, split over a few threads when large. Loading weights is copy-bound: one core
/// copies a fresh mmap into the staging buffer at ~5 GB/s, and into a new GTT mapping at ~1 GB/s (every first write
/// to a page of the mapping faults it in), so several cores load faster.
///
/// # Safety
/// As for `copy_nonoverlapping`.
unsafe fn par_copy(src: *const u8, dst: *mut u8, n: usize) {
    const MIN_PART: usize = 4 << 20;
    // Weights that are still on disk: large reads instead of page faults.
    if ocak_gguf::coldread::copy(src, dst, n) {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 6);
    let parts = (n / MIN_PART).clamp(1, threads);
    if parts == 1 {
        std::ptr::copy_nonoverlapping(src, dst, n);
        return;
    }
    let part = n.div_ceil(parts).next_multiple_of(4096);
    let (src, dst) = (src as usize, dst as usize);
    std::thread::scope(|sc| {
        for i in 1..parts {
            let off = (i * part).min(n);
            let len = ((i + 1) * part).min(n) - off;
            if len > 0 {
                // SAFETY: disjoint sub-ranges of the caller's valid, non-overlapping regions.
                sc.spawn(move || unsafe { std::ptr::copy_nonoverlapping((src + off) as *const u8, (dst + off) as *mut u8, len) });
            }
        }
        // SAFETY: as above, the first sub-range.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, part.min(n)) };
    });
}
/// Split-K attention scratch (partial softmax states); wraps with a barrier when exhausted.
pub(crate) const ATTN_SCRATCH_BYTES: u64 = 32 * 1024 * 1024;
/// Contexts at or below this many attended tokens use the single-pass attention kernel
/// (override with `OCAK_ATTN_SPLIT_MIN` for tuning / A-B testing).
pub(crate) fn attn_split_min_tokens() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_ATTN_SPLIT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}
/// Tokens per split-K chunk.
/// Flash prefill attention for head_dim 257..=512 (Gemma 4 global layers) is on unless OCAK_ATTN_PREFILL_512=0.
pub(crate) fn attn_prefill_512_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_ATTN_PREFILL_512").map(|v| v != "0").unwrap_or(true))
}

/// GQA split-K decode attention (attention_split_gqa.comp) is on unless OCAK_ATTN_GQA=0.
pub(crate) fn attn_gqa_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_ATTN_GQA").map(|v| v != "0").unwrap_or(true))
}

/// Query heads per GQA split-K workgroup: 4 (default) or 8 (OCAK_ATTN_GQA_HPW). Larger groups
/// are split across several workgroups.
pub(crate) fn attn_gqa_hpw() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        if std::env::var("OCAK_ATTN_GQA_HPW").ok().as_deref() == Some("8") {
            8
        } else {
            4
        }
    })
}

/// Tokens per GQA split-K workgroup: about 40 splits per context, at least 32 tokens
/// (OCAK_ATTN_GQA_CHUNK overrides the minimum). On AMD APUs (2-16 CUs), default to at least
/// 128 tokens and ~12 splits so decode does not flood a few CUs with hundreds of tiny
/// workgroups and a deep merge pass. Shorter chunks lengthen nothing but the fixed
/// per-workgroup cost (loading the group's queries, combining partial states) and the merge,
/// whose cost grows with the split count; longer ones lengthen each wave's dependent per-token
/// chain. Measured on minicpm5 / Qwen3.5 at 512-1900 tokens and Renoir APU at 512-2048 tokens.
pub(crate) fn attn_gqa_chunk(n_t: u32, amd_apu: bool) -> u32 {
    static OVERRIDE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let over = *OVERRIDE.get_or_init(|| {
        std::env::var("OCAK_ATTN_GQA_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .map(|v: u32| v.max(4))
    });
    if let Some(c) = over {
        return c.max(n_t.div_ceil(40));
    }
    let (min_chunk, target_splits) = if amd_apu { (128, 12) } else { (32, 40) };
    min_chunk.max(n_t.div_ceil(target_splits))
}

/// Keys per part of `Recorder::attention_parts` for a token that sees `n_keys` of context: small parts fill the GPU at short
/// contexts, large ones save merging at long ones. RX 6700 XT, one token / eight, us: 64 keys at 1000 14 / 47, 256 at 4000
/// 38 / 76, 512 at 12000 90 / 159. Multiples of the kernel's 32-key tiles.
pub(crate) fn part_keys(n_keys: u32) -> u32 {
    match n_keys {
        0..=400 => 32,
        401..=1500 => 64,
        1501..=3000 => 128,
        3001..=8192 => 256,
        8193..=49152 => 512,
        _ => n_keys.div_ceil(96).next_power_of_two(),
    }
}

/// Context length from which two draft tokens share one attention pass (`attention_pair`); `OCAK_ATTN_PAIR_MIN` overrides.
const ATTN_PAIR_MIN_TOKENS: u32 = 2048;
/// Fewest workgroups per split, over all tokens of a batch, for pairs. A pair takes 1.5-1.7x as long as one token, which only
/// pays when the single passes fill the GPU. RX 9060 XT: 8 lost 0.6% (Qwen3.5-2B), 16 was even, 32 gained.
const ATTN_PAIR_MIN_GROUPS: u32 = 16;

/// `OCAK_ATTN_PAIR_MIN`, if set.
fn attn_pair_min_override() -> Option<u32> {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_ATTN_PAIR_MIN").ok().and_then(|v| v.parse().ok()))
}

/// Tokens per split-K decode-attention workgroup for a context of `n_t` tokens. Each of the
/// workgroup's 8 waves walks its share of the chunk serially, so short chunks keep that dependent
/// chain short; the split count is capped at 256 so the merge pass stays cheap at long context.
pub(crate) fn attn_split_chunk(n_t: u32) -> u32 {
    static MIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let min = *MIN.get_or_init(|| {
        std::env::var("OCAK_ATTN_SPLIT_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64)
            .max(8)
    });
    min.max(n_t.div_ceil(256))
}

/// Layout of the paged KV cache (`OCAK_KV_QUANT`): `q8` (default) stores K and V as 8-bit blocks, `k8v4` keeps K 8-bit
/// and stores V as 4-bit blocks, `q4` stores both 4-bit, `hq4` applies a normalized Walsh-Hadamard rotation per head
/// to K and V before 4-bit quantization (same 1.8x VRAM savings as `q4` with 2.5-3.0x lower KL), and `hk8v4` rotates
/// V before 4-bit quantization while keeping K 8-bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KvMode {
    Q8,
    K8V4,
    HK8V4,
    Q4,
    HQ4,
    HK4V2,
}

static DEFAULT_KV_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the fallback KV layout used when `OCAK_KV_QUANT` is unset. Must be called before `kv_mode()` is first read
/// (e.g. at CLI / daemon startup for low-RAM APUs).
pub fn set_default_kv_mode(mode: KvMode) {
    let code = match mode {
        KvMode::Q8 => 0,
        KvMode::K8V4 => 1,
        KvMode::HK8V4 => 2,
        KvMode::Q4 => 3,
        KvMode::HQ4 => 4,
        KvMode::HK4V2 => 5,
    };
    DEFAULT_KV_MODE.store(code, std::sync::atomic::Ordering::Relaxed);
}

fn default_kv_mode() -> KvMode {
    match DEFAULT_KV_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => KvMode::K8V4,
        2 => KvMode::HK8V4,
        3 => KvMode::Q4,
        4 => KvMode::HQ4,
        5 => KvMode::HK4V2,
        _ => KvMode::Q8,
    }
}

/// The KV layout. Read once; it picks the KV shaders at context creation and sizes every KV buffer, so it cannot
/// change within a process.
pub fn kv_mode() -> KvMode {
    static V: std::sync::OnceLock<KvMode> = std::sync::OnceLock::new();
    *V.get_or_init(
        || match std::env::var("OCAK_KV_QUANT").ok().map(|v| v.to_ascii_lowercase()).as_deref() {
            None | Some("") => default_kv_mode(),
            Some("q8") => KvMode::Q8,
            Some("q4") => KvMode::Q4,
            Some("hq4") => KvMode::HQ4,
            Some("hk4v2") => KvMode::HK4V2,
            Some("k8v4") => KvMode::K8V4,
            Some("hk8v4") => KvMode::HK8V4,
            Some(other) => {
                eprintln!("ocak: OCAK_KV_QUANT={other} is not q8, k8v4, hk8v4, q4, hq4 or hk4v2; using q8");
                KvMode::Q8
            }
        },
    )
}

fn hadamard_block_for(head_dim: u32) -> Option<u32> {
    if head_dim.is_power_of_two() && (32..=1024).contains(&head_dim) {
        Some(head_dim)
    } else if head_dim.is_multiple_of(32) {
        Some(32)
    } else {
        None
    }
}

/// Hadamard rotation block size for the K/Q plane (`OCAK_KV_QUANT=hq4` or `hk4v2`).
pub fn kv_hadamard_k_bs(head_dim: u32) -> Option<u32> {
    matches!(kv_mode(), KvMode::HQ4 | KvMode::HK4V2)
        .then(|| hadamard_block_for(head_dim))
        .flatten()
}

/// Hadamard rotation block size for the V/output plane (`OCAK_KV_QUANT=hq4`, `hk8v4`, or `hk4v2`).
pub fn kv_hadamard_v_bs(head_dim: u32) -> Option<u32> {
    matches!(kv_mode(), KvMode::HQ4 | KvMode::HK8V4 | KvMode::HK4V2)
        .then(|| hadamard_block_for(head_dim))
        .flatten()
}

/// u32 words per 32-value block of the K plane / the V plane: 8 int8 data words + 1 f32 scale (Q8), 4 words of 8
/// nibbles + 1 scale (Q4 / HQ4), or 2 words of 16 2-bit codes + 1 scale (HK4V2 V plane).
pub fn kv_k_words() -> u32 {
    if matches!(kv_mode(), KvMode::Q4 | KvMode::HQ4 | KvMode::HK4V2) {
        5
    } else {
        9
    }
}
pub fn kv_v_words() -> u32 {
    match kv_mode() {
        KvMode::Q8 => 9,
        KvMode::HK4V2 => 3,
        _ => 5,
    }
}

/// u32 words of one K row and one V row of `n_kv_heads` heads of `head_dim` values: 32-value blocks, zero-padded so
/// blocks never span two heads.
pub fn kv_row_words(n_kv_heads: usize, head_dim: usize) -> (usize, usize) {
    let blocks = n_kv_heads * head_dim.div_ceil(32);
    (blocks * kv_k_words() as usize, blocks * kv_v_words() as usize)
}

/// u32 words of one 16-token page of one layer: 16 K rows then 16 V rows.
pub fn kv_page_words(n_kv_heads: usize, head_dim: usize) -> usize {
    let (k, v) = kv_row_words(n_kv_heads, head_dim);
    16 * (k + v)
}

pub(crate) const MAX_DESC_SETS: u32 = 65536;

/// Runtime GPU preference override (`None` = defer to `OCAK_GPU` env var, `Some(None)` = explicit auto,
/// `Some(Some(s))` = explicit index or name substring).
static PREFERRED_GPU: std::sync::RwLock<Option<Option<String>>> = std::sync::RwLock::new(None);

/// Sets or clears the process-wide preferred GPU used by subsequent [`VkContext`] creations.
/// Pass `None` (or empty string) to reset to automatic selection.
pub fn set_preferred_gpu(selector: Option<String>) {
    let clean = selector
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
    if let Ok(mut g) = PREFERRED_GPU.write() {
        *g = Some(clean);
    }
}

/// Returns the active GPU selector (runtime override if set, otherwise `OCAK_GPU` env var).
pub fn preferred_gpu() -> Option<String> {
    if let Ok(g) = PREFERRED_GPU.read() {
        if let Some(over) = g.as_ref() {
            return over.clone();
        }
    }
    std::env::var("OCAK_GPU")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
}

/// Summary of a Vulkan 1.3+ compute-capable device returned by [`VkContext::list_devices`].
#[derive(Debug, Clone)]
pub struct VkDeviceInfo {
    /// Zero-based index among eligible Vulkan compute devices (pass to `--gpu <index>` or `OCAK_GPU`).
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub subgroup_size: u32,
    pub vram_bytes: u64,
    /// Device-local memory still free for this process (`VK_EXT_memory_budget`: heap budget minus heap usage of the
    /// largest device-local heap), when the driver reports it.
    pub vram_free: Option<u64>,
    pub discrete: bool,
    /// PCI address as Linux writes it ("0000:0d:00.0"), when the driver reports it (`VK_EXT_pci_bus_info`).
    pub pci: Option<String>,
}

fn select_device_index(devices: &[VkDeviceInfo], selector: Option<&str>) -> Result<usize, VkError> {
    if devices.is_empty() {
        return Err(VkError::NoDevice(String::new()));
    }
    let sel = selector.map(str::trim).filter(|s| !s.is_empty());
    let Some(sel) = sel else {
        let mut best_idx = 0usize;
        let mut best_score = i32::MIN;
        for (i, d) in devices.iter().enumerate() {
            let mut score = 0i32;
            if d.discrete {
                score += 100;
            }
            if d.vendor_id == 0x1002 {
                score += 50;
            }
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        return Ok(best_idx);
    };
    let avail = || {
        devices
            .iter()
            .map(|d| format!("[{}] {}", d.index, d.name))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if let Ok(idx) = sel.parse::<usize>() {
        if idx < devices.len() {
            return Ok(idx);
        }
        // Allow 3+ digit GPU model substrings like `--gpu 9070` or `--gpu 5060` before reporting out-of-range.
        if sel.len() >= 3 {
            if let Some(pos) = devices.iter().position(|d| d.name.contains(sel)) {
                return Ok(pos);
            }
        }
        return Err(VkError::NoDevice(format!("OCAK_GPU={sel} out of range (available: {})", avail())));
    }
    let needle = sel.to_ascii_lowercase();
    if let Some(pos) = devices.iter().position(|d| d.name.to_ascii_lowercase().contains(&needle)) {
        return Ok(pos);
    }
    Err(VkError::NoDevice(format!(
        "OCAK_GPU={sel:?} matched no device (available: {})",
        avail()
    )))
}

struct EligibleDev {
    pd: vk::PhysicalDevice,
    qf: u32,
    info: VkDeviceInfo,
}

unsafe fn has_extension(instance: &ash::Instance, pd: vk::PhysicalDevice, name: &CStr) -> bool {
    instance
        .enumerate_device_extension_properties(pd)
        .is_ok_and(|exts| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name))
}

/// See [`VkDeviceInfo::pci`] (a physical-device query: the extension only has to be supported, not enabled).
unsafe fn pci_address(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<String> {
    if !has_extension(instance, pd, ash::ext::pci_bus_info::NAME) {
        return None;
    }
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
    instance.get_physical_device_properties2(pd, &mut props2);
    Some(format!(
        "{:04x}:{:02x}:{:02x}.{:x}",
        pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
    ))
}

unsafe fn query_memory_budget(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
) -> (
    vk::PhysicalDeviceMemoryProperties,
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static>,
) {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    instance.get_physical_device_memory_properties2(pd, &mut mp2);
    (mp2.memory_properties, budget)
}

/// Free bytes of the largest device-local heap per `VK_EXT_memory_budget`, assuming the caller already checked that
/// the extension is supported on `pd`.
unsafe fn device_local_free_unchecked(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<u64> {
    let (mp, budget) = query_memory_budget(instance, pd);
    let (i, _) = mp.memory_heaps[..mp.memory_heap_count as usize]
        .iter()
        .enumerate()
        .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, h)| h.size)?;
    (budget.heap_budget[i] > 0).then(|| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
}

/// Free bytes of the largest device-local heap per `VK_EXT_memory_budget` (a physical-device query: the extension
/// only has to be supported, not enabled). `None` without the extension or a budget.
unsafe fn device_local_free(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<u64> {
    if !has_extension(instance, pd, ash::ext::memory_budget::NAME) {
        return None;
    }
    device_local_free_unchecked(instance, pd)
}

/// Free bytes of the largest host-visible (`HOST_VISIBLE | HOST_COHERENT`, non-`DEVICE_LOCAL`) heap per
/// `VK_EXT_memory_budget` (shared GPU memory / GTT on discrete cards), assuming the caller already checked that
/// the extension is supported on `pd`.
unsafe fn host_heap_free_unchecked(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<u64> {
    let (mp, budget) = query_memory_budget(instance, pd);
    let gtt_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let types = &mp.memory_types[..mp.memory_type_count as usize];
    let (i, _) = mp.memory_heaps[..mp.memory_heap_count as usize]
        .iter()
        .enumerate()
        .filter(|(idx, h)| {
            !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && types.iter().any(|mt| {
                    mt.heap_index as usize == *idx
                        && mt.property_flags.contains(gtt_flags)
                        && !mt.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
        })
        .max_by_key(|(_, h)| h.size)?;
    (budget.heap_budget[i] > 0).then(|| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
}

unsafe fn enumerate_eligible_devices(instance: &ash::Instance) -> Result<(Vec<EligibleDev>, Vec<String>), VkError> {
    let devs = instance.enumerate_physical_devices()?;
    let mut eligible = Vec::new();
    let mut rejected = Vec::new();
    for pd in devs {
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        instance.get_physical_device_properties2(pd, &mut props2);
        let props = props2.properties;
        let dev_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        if props.api_version < vk::make_api_version(0, 1, 3, 0) {
            let v = props.api_version;
            rejected.push(format!(
                "{dev_name}: Vulkan {}.{}.{} < 1.3 (update the GPU driver)",
                vk::api_version_major(v),
                vk::api_version_minor(v),
                vk::api_version_patch(v)
            ));
            continue;
        }
        if sg.subgroup_size < 32 {
            rejected.push(format!("{dev_name}: subgroup size {} < 32", sg.subgroup_size));
            continue;
        }
        let mut avail12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut avail2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut avail12);
        instance.get_physical_device_features2(pd, &mut avail2);
        if avail12.storage_buffer8_bit_access == 0 || avail12.shader_int8 == 0 {
            rejected.push(format!(
                "{dev_name}: missing features storageBuffer8BitAccess={} shaderInt8={}",
                avail12.storage_buffer8_bit_access, avail12.shader_int8
            ));
            continue;
        }
        let qfs = instance.get_physical_device_queue_family_properties(pd);
        let qf = match qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)) {
            Some(i) => i as u32,
            None => {
                rejected.push(format!("{dev_name}: no compute queue"));
                continue;
            }
        };
        let mp = instance.get_physical_device_memory_properties(pd);
        let vram: u64 = mp.memory_heaps[..mp.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let vram_free = device_local_free(instance, pd);
        let index = eligible.len();
        eligible.push(EligibleDev {
            pd,
            qf,
            info: VkDeviceInfo {
                index,
                name: dev_name,
                vendor_id: props.vendor_id,
                subgroup_size: sg.subgroup_size,
                vram_bytes: vram,
                vram_free,
                discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                pci: pci_address(instance, pd),
            },
        });
    }
    Ok((eligible, rejected))
}

impl VkContext {
    /// Lists all eligible Vulkan 1.3+ compute devices in selection-index order (`0, 1, ...`).
    pub fn list_devices() -> Result<Vec<VkDeviceInfo>, VkError> {
        unsafe {
            let entry = Entry::load().map_err(|e| VkError::Load(e.to_string()))?;
            let app_name = CString::new("ocak").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = entry.create_instance(&inst_ci, None)?;
            let res = enumerate_eligible_devices(&instance);
            instance.destroy_instance(None);
            let (eligible, _) = res?;
            Ok(eligible.into_iter().map(|e| e.info).collect())
        }
    }

    /// Returns the index in `devices` that [`VkContext::new`] would pick under the current GPU preference.
    pub fn selected_device_index(devices: &[VkDeviceInfo]) -> Result<usize, VkError> {
        let sel = preferred_gpu();
        select_device_index(devices, sel.as_deref())
    }

    /// Validates `selector` (`None` = auto) against `devices` and returns the matching index.
    pub fn resolve_device_index(devices: &[VkDeviceInfo], selector: Option<&str>) -> Result<usize, VkError> {
        select_device_index(devices, selector)
    }
}

impl VkContext {
    pub fn new() -> Result<Arc<Self>, VkError> {
        Self::create(false, None)
    }

    /// A context on device `index` of [`Self::list_devices`], whatever GPU is preferred.
    pub fn new_on(index: usize) -> Result<Arc<Self>, VkError> {
        Self::create(false, Some(index))
    }

    /// A context for work that needs neither the large staging buffer nor the attention scratch (the vision encoder,
    /// which lives next to a decoder's own context): 8 MiB of staging (transfers are chunked; staging is host memory)
    /// and an 8 MiB split-K scratch (every split-K site checks its partials against `attn_scratch_bytes` and runs
    /// unsplit when they do not fit). Saves 24 MiB of VRAM over `new`; the 64 MiB int8 activation scratch stays.
    pub fn new_light() -> Result<Arc<Self>, VkError> {
        Self::create(true, None)
    }

    fn create(light: bool, device: Option<usize>) -> Result<Arc<Self>, VkError> {
        unsafe {
            let entry = Entry::load().map_err(|e| VkError::Load(e.to_string()))?;
            let app_name = CString::new("ocak").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let val_layer = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
            let mut layers = Vec::new();
            if std::env::var("OCAK_VK_VALIDATION").ok().as_deref() == Some("1") {
                layers.push(val_layer.as_ptr());
            }
            let inst_ci = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_layer_names(&layers);
            let instance = entry.create_instance(&inst_ci, None)?;

            let (eligible, rejected) = enumerate_eligible_devices(&instance)?;
            if eligible.is_empty() {
                instance.destroy_instance(None);
                return Err(VkError::NoDevice(rejected.join("; ")));
            }
            let infos: Vec<VkDeviceInfo> = eligible.iter().map(|e| e.info.clone()).collect();
            let sel_env = device.map(|i| i.to_string()).or_else(preferred_gpu);
            let chosen_idx = match select_device_index(&infos, sel_env.as_deref()) {
                Ok(i) => i,
                Err(e) => {
                    instance.destroy_instance(None);
                    return Err(e);
                }
            };
            let chosen = &eligible[chosen_idx];
            let (phys, qf, device_name, vendor_id, subgroup_size, vram_bytes) = (
                chosen.pd,
                chosen.qf,
                chosen.info.name.clone(),
                chosen.info.vendor_id,
                chosen.info.subgroup_size,
                chosen.info.vram_bytes,
            );
            let radv = {
                let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
                instance.get_physical_device_properties2(phys, &mut props2);
                p12.driver_id == vk::DriverId::MESA_RADV
            };
            let (int8_dot, mixed_sign_dot, lanes32) = {
                let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
                instance.get_physical_device_properties2(phys, &mut props2);
                (
                    p13.integer_dot_product4x8_bit_packed_signed_accelerated != 0,
                    p13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated != 0,
                    p13.min_subgroup_size <= 32,
                )
            };
            let rdna3_plus = crate::select::is_rdna3_plus(vendor_id, mixed_sign_dot);
            let use_tn16 = crate::select::use_qmm_tn16(rdna3_plus);
            let use_mmq_prefill = crate::select::use_mmq_prefill(vendor_id, !chosen.info.discrete, int8_dot);
            let row_tiles = crate::select::row_tiles(radv, int8_dot);
            let qmmt_min = crate::select::qmmt_min_batch(vendor_id, !chosen.info.discrete);
            // Scale down scratch and staging buffers on low-VRAM (<=4 GiB) discrete GPUs and integrated GPUs.
            let discrete = chosen.info.discrete;
            let attn_scratch_bytes = crate::select::attn_scratch_bytes(vram_bytes, discrete, light);
            let q8_scratch_bytes = crate::select::q8_scratch_bytes(vram_bytes, discrete);
            let staging_size = crate::select::staging_size(vram_bytes, discrete, light);
            let mem_props = instance.get_physical_device_memory_properties(phys);

            let exts = instance.enumerate_device_extension_properties(phys)?;
            // GCN, the AMD GPUs without 32-lane subgroups, has the extension too.
            let has_core_props = exts
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::amd::shader_core_properties2::NAME));
            let qmm_acc = crate::select::qmm_acc() && use_mmq_prefill && !use_tn16;
            let qmm_cus = if qmm_acc && has_core_props && int8_dot && lanes32 && !radv && !rdna3_plus {
                let mut core = vk::PhysicalDeviceShaderCoreProperties2AMD::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut core);
                instance.get_physical_device_properties2(phys, &mut props2);
                core.active_compute_unit_count
            } else {
                0
            };
            let has_push_desc_ext = exts
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::push_descriptor::NAME);
            let use_push_desc = if has_push_desc_ext {
                let mut pd_props = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pd_props);
                instance.get_physical_device_properties2(phys, &mut props2);
                pd_props.max_push_descriptors >= 16
            } else {
                false
            };
            let has_int16 = instance.get_physical_device_features(phys).shader_int16 != 0;
            let has_fp16 = {
                let mut avail12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut avail2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut avail12);
                instance.get_physical_device_features2(phys, &mut avail2);
                avail12.shader_float16 != 0
            };
            let coopmat_k = has_fp16
                .then(|| crate::coopmat::pick(&entry, &instance, phys, &exts, radv, &device_name))
                .flatten();
            let coopmat = coopmat_k.is_some();
            let coopmat_attn = has_fp16 && crate::coopmat_attn::pick(&entry, &instance, phys, coopmat);
            let mut dev_exts: Vec<*const std::ffi::c_char> = Vec::new();
            if coopmat {
                dev_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if use_push_desc {
                dev_exts.push(ash::khr::push_descriptor::NAME.as_ptr());
            }
            // VK_VALVE_shader_mixed_float_dot_product: fp16 x fp16 dot with fp32 accumulate
            // (v_dot2_f32_f16 on RDNA), used by the prefill attention kernels when present.
            let has_mixed_dot = has_fp16
                && exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == MIXED_DOT_EXT)
                && std::env::var("OCAK_NO_FDOT2").is_err()
                && {
                    let mut q = MixedDotFeatures::default();
                    let mut f2 = vk::PhysicalDeviceFeatures2 {
                        p_next: &mut q as *mut MixedDotFeatures as *mut std::ffi::c_void,
                        ..Default::default()
                    };
                    instance.get_physical_device_features2(phys, &mut f2);
                    q.f16_acc32 != 0
                };
            if has_mixed_dot {
                dev_exts.push(MIXED_DOT_EXT.as_ptr());
            }

            // The shaders are written for subgroups of at least 32 lanes (subgroupClusteredAdd(x,
            // 32), wave index = tid >> 5); 64-lane subgroups are fine (RADV compiles some
            // kernels as wave64). Drivers that may go narrower (Intel: SIMD8/16 although the
            // default reports 32) get every pipeline pinned to 32. Where 32 is merely allowed,
            // only the int8 prefill matmuls are pinned: wave32 measured faster for them
            // (+3-10% prefill) and slower for the decode matvecs (-10-19% per kernel).
            let (sg_min_below_32, sg32_allowed, sg16_allowed, full_subgroups) = {
                let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
                instance.get_physical_device_properties2(phys, &mut props2);
                let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
                instance.get_physical_device_features2(phys, &mut f2);
                let allowed = f13.subgroup_size_control != 0
                    && p13.min_subgroup_size <= 32
                    && p13.max_subgroup_size >= 32
                    && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
                let allowed16 = f13.subgroup_size_control != 0
                    && p13.min_subgroup_size <= 16
                    && p13.max_subgroup_size >= 16
                    && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
                (p13.min_subgroup_size < 32, allowed, allowed16, f13.compute_full_subgroups != 0)
            };
            let attn_rows = has_fp16 && sg32_allowed && crate::select::attn_rows(radv) && {
                let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
                instance.get_physical_device_properties2(phys, &mut p2);
                full_subgroups && sg.supported_operations.contains(vk::SubgroupFeatureFlags::SHUFFLE)
            };
            let sg_policy = match (sg_min_below_32, sg32_allowed) {
                (true, true) if crate::select::qmm_any_width(vendor_id, !chosen.info.discrete) => Sg32Policy::AllButMatmuls,
                (true, true) => Sg32Policy::All,
                (false, true) if crate::select::pin_dense_matmuls(vendor_id, rdna3_plus) => Sg32Policy::DenseMatmuls,
                (false, true) => Sg32Policy::SparseAttn,
                (true, false) => {
                    eprintln!("ocak: warning: {device_name} may run compute shaders with fewer than 32 lanes and cannot be pinned to 32; results may be wrong");
                    Sg32Policy::None
                }
                (false, false) => Sg32Policy::None,
            };
            // DeltaNet kernels with 16-lane clusters, pinned to 16-lane subgroups where the driver allows it (Intel Xe runs
            // out of registers in them at 32 lanes). Reported only when asked for.
            let dn16 = !light && crate::select::deltanet_sg16(vendor_id, !chosen.info.discrete, sg16_allowed);
            let dn16_pin = dn16 && sg16_allowed;
            if dn16 && std::env::var_os("OCAK_VK_DELTANET_SG16").is_some() {
                eprintln!(
                    "ocak: DeltaNet kernels use 16-lane clusters{}",
                    if dn16_pin {
                        ", pinned to 16-lane subgroups"
                    } else {
                        " (this device cannot pin subgroups to 16 lanes; they run at its native width)"
                    }
                );
            }
            // The same for the prompt attention kernels.
            let attn16 = if light {
                crate::pipelines::AttnSg16::Off
            } else {
                crate::select::attn_sg16(vendor_id, !chosen.info.discrete, sg16_allowed, has_fp16)
            };
            let attn16_pin = attn16 != crate::pipelines::AttnSg16::Off && sg16_allowed;
            if attn16 != crate::pipelines::AttnSg16::Off && std::env::var_os("OCAK_VK_ATTN_SG16").is_some() {
                eprintln!(
                    "ocak: prompt attention uses its 16-lane builds{}",
                    if attn16_pin {
                        ", pinned to 16-lane subgroups"
                    } else {
                        " (this device cannot pin subgroups to 16 lanes; they run at its native width)"
                    }
                );
            }
            let prio = [1.0f32];
            let has_timeline = {
                let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
                instance.get_physical_device_features2(phys, &mut f2);
                f12.timeline_semaphore != 0
            };
            // Integrated GPUs stage from RAM into RAM: a second staging set there only costs shared memory.
            let copy_family = if has_timeline && chosen.info.discrete {
                crate::copyq::pick_copy_family(&instance.get_physical_device_queue_family_properties(phys), qf)
            } else {
                None
            };
            let mut qci = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
            if let Some(cf) = copy_family {
                qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(cf).queue_priorities(&prio));
            }
            let mut feat12 = vk::PhysicalDeviceVulkan12Features::default()
                .storage_buffer8_bit_access(true)
                .shader_int8(true)
                .shader_float16(has_fp16)
                .vulkan_memory_model(coopmat)
                // With the memory model on, the atomics and barriers of the other shaders need this too.
                .vulkan_memory_model_device_scope(coopmat)
                .timeline_semaphore(copy_family.is_some());
            // shaderIntegerDotProduct is a required Vulkan 1.3 feature (int8 dot matmul).
            let mut feat13 = vk::PhysicalDeviceVulkan13Features::default()
                .shader_integer_dot_product(true)
                .subgroup_size_control(sg_policy != Sg32Policy::None || dn16_pin || attn16_pin || coopmat || attn_rows)
                .compute_full_subgroups(coopmat || attn_rows);
            let mut feat2 = vk::PhysicalDeviceFeatures2::default()
                .features(vk::PhysicalDeviceFeatures::default().shader_int16(has_int16))
                .push_next(&mut feat12)
                .push_next(&mut feat13);
            let mut mixed = MixedDotFeatures {
                f16_acc32: 1,
                ..Default::default()
            };
            if has_mixed_dot {
                mixed.p_next = feat2.p_next;
                feat2.p_next = &mut mixed as *mut MixedDotFeatures as *mut std::ffi::c_void;
            }
            let mut cm_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            if coopmat {
                feat2 = feat2.push_next(&mut cm_feat);
            }
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&dev_exts)
                .push_next(&mut feat2);
            let device = instance.create_device(phys, &dci, None)?;
            let push_desc = if use_push_desc {
                Some(ash::khr::push_descriptor::Device::new(&instance, &device))
            } else {
                None
            };
            let queue = device.get_device_queue(qf, 0);
            let copyq = match copy_family {
                Some(cf) => Some(crate::copyq::CopyQueue::new(&device, cf)?),
                None => None,
            };
            let share_families = match &copyq {
                Some(c) => vec![qf, c.family],
                None => Vec::new(),
            };

            // Persistent pipeline cache (keyed by the driver's cache UUID): skips shader recompilation on
            // drivers without their own disk cache. The driver validates the blob header, so stale or
            // foreign data is ignored; any I/O failure just means no cache.
            let cache_path = pipeline_cache_path(&instance, phys);
            let initial = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
            let cache = device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&initial), None)
                .or_else(|_| device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))
                .unwrap_or(vk::PipelineCache::null());
            // OCAK_VK_SHARED_MAX lowers the reported limit, to run the smaller builds on a device that has more.
            let shared_max = instance.get_physical_device_properties(phys).limits.max_compute_shared_memory_size;
            let shared_max = std::env::var("OCAK_VK_SHARED_MAX")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map_or(shared_max, |v| v.min(shared_max));
            let pipelines = Pipelines::create(
                &device,
                use_push_desc,
                has_mixed_dot,
                shared_max,
                crate::pipelines::AttnQreg::pick(radv),
                sg_policy,
                use_tn16,
                qmm_cus > 0,
                vendor_id == 0x1002 && has_fp16,
                dn16,
                dn16_pin,
                attn16,
                attn16_pin,
                row_tiles || cfg!(test),
                coopmat_k,
                coopmat_attn,
                attn_rows,
                has_fp16,
                cache,
            );
            if cache != vk::PipelineCache::null() {
                if let (Ok(data), Some(path)) = (device.get_pipeline_cache_data(cache), cache_path.as_ref()) {
                    if !data.is_empty() && data.len() != initial.len() {
                        if let Some(dir) = path.parent() {
                            let _ = std::fs::create_dir_all(dir);
                        }
                        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
                        if std::fs::write(&tmp, &data).is_ok() && std::fs::rename(&tmp, path).is_err() {
                            let _ = std::fs::remove_file(&tmp);
                        }
                    }
                }
                device.destroy_pipeline_cache(cache, None);
            }
            let pipelines = pipelines?;

            let cmd_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd_buf = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            // With push descriptors the pool is never used: keep a minimal one.
            let n_sets = if use_push_desc { 1 } else { MAX_DESC_SETS };
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(n_sets * 12)];
            let desc_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(n_sets).pool_sizes(&pool_sizes),
                None,
            )?;
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let alt_cmd = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            let alt_fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let up_cmd_vec = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )?;
            let up_cmds = [up_cmd_vec[0], up_cmd_vec[1]];
            let ahead_cmd_vec = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )?;
            let up_fences = [
                device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                device.create_fence(&vk::FenceCreateInfo::default(), None)?,
            ];

            // Host-cached staging when available: downloads (e.g. 1 MB of logits per sampled token)
            // read it back on the CPU, and uncached (write-combined) memory reads at ~200 MB/s.
            let staging_usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let host_cc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let (staging_buf, staging_mem) = alloc_raw_buffer(
                &device,
                &mem_props,
                staging_size,
                staging_usage,
                host_cc | vk::MemoryPropertyFlags::HOST_CACHED,
                &[],
            )
            .or_else(|_| alloc_raw_buffer(&device, &mem_props, staging_size, staging_usage, host_cc, &[]))?;
            let staging_ptr = device.map_memory(staging_mem, 0, staging_size, vk::MemoryMapFlags::empty())? as *mut u8;
            let iq_data = ocak_gguf::iq_tables::packed_gpu_table();
            let iq_bytes = bytemuck::cast_slice::<u32, u8>(&iq_data);
            let (iq_buf, iq_mem) = alloc_raw_buffer(
                &device,
                &mem_props,
                iq_bytes.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                &[],
            )?;
            std::ptr::copy_nonoverlapping(iq_bytes.as_ptr(), staging_ptr, iq_bytes.len());
            device.begin_command_buffer(
                cmd_buf,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let reg = [vk::BufferCopy::default().src_offset(0).dst_offset(0).size(iq_bytes.len() as u64)];
            device.cmd_copy_buffer(cmd_buf, staging_buf, iq_buf, &reg);
            device.end_command_buffer(cmd_buf)?;
            let bufs = [cmd_buf];
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&bufs)], fence)?;
            device.wait_for_fences(&[fence], true, u64::MAX)?;
            device.reset_fences(&[fence])?;
            let (attn_scratch, attn_scratch_mem) = alloc_raw_buffer(
                &device,
                &mem_props,
                attn_scratch_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                &[],
            )?;

            let (q8_scratch, q8_scratch_mem) = alloc_raw_buffer(
                &device,
                &mem_props,
                q8_scratch_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                &[],
            )?;
            let ts_period_ns = instance.get_physical_device_properties(phys).limits.timestamp_period as f64;
            let qpool = if gpu_profile() {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(PROF_QUERIES),
                    None,
                )?
            } else {
                vk::QueryPool::null()
            };
            let has_memory_budget = has_extension(&instance, phys, ash::ext::memory_budget::NAME);
            Ok(Arc::new(Self {
                _entry: entry,
                instance,
                _phys: phys,
                device,
                push_desc,
                queue,
                mem_props,
                device_name,
                pci: chosen.info.pci.clone(),
                subgroup_size,
                vram_bytes,
                discrete,
                use_tn16,
                qmm_cus,
                coopmat,
                use_mmq_prefill,
                row_tiles,
                qmmt_min,
                rdna3_plus,
                has_fp16,
                has_int16,
                has_memory_budget,
                pipelines,
                packed: std::sync::OnceLock::new(),
                iq_buf,
                iq_mem,
                attn_scratch,
                attn_scratch_bytes,
                attn_scratch_mem,
                q8_scratch,
                q8_scratch_bytes,
                q8_scratch_mem,
                async_pending: AtomicBool::new(false),
                frees: std::sync::atomic::AtomicU64::new(0),
                exec: Mutex::new(ExecState {
                    cmd_pool,
                    cmd_buf,
                    desc_pool,
                    fence,
                    staging_buf,
                    staging_mem,
                    staging_ptr,
                    staging_cap: staging_size,
                    qpool,
                    q_names: Vec::new(),
                    up_cmds,
                    up_fences,
                    up_pending: [false; 2],
                    up_next: 0,
                    alt_cmd,
                    alt_fence,
                    split_pending: false,
                    ahead_cmds: [ahead_cmd_vec[0], ahead_cmd_vec[1]],
                    ahead_last: 0,
                    ahead_ticket: 0,
                    ahead_frees: 0,
                }),
                ts_period_ns,
                copyq,
                share_families,
            }))
        }
    }

    pub fn device_name(&self) -> String {
        self.device_name.clone()
    }
    pub fn subgroup_size(&self) -> u32 {
        self.subgroup_size
    }
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Whether the device supports `shaderFloat16` compute arithmetic.
    pub fn has_fp16(&self) -> bool {
        self.has_fp16
    }

    /// PCI address of the device ("0000:0d:00.0"), when the driver reports it.
    pub fn pci(&self) -> Option<&str> {
        self.pci.as_deref()
    }

    /// PCI vendor id of the device (0x1002 AMD, 0x10de NVIDIA, 0x8086 Intel).
    pub fn vendor_id(&self) -> u32 {
        unsafe { self.instance.get_physical_device_properties(self._phys).vendor_id }
    }

    /// Whether to check a batch of `rows` draft tokens starting at `pos` in pairs (`Recorder::attention_pair`).
    ///
    /// Heads wider than 128 only on RDNA3 and later: their pairs need twice the registers, and an RX 6700 XT lost
    /// 1-2% (Spark 4B, Qwen3.5-4B, 8K and 14K) where heads of 128 gained 3-10%. A set `OCAK_ATTN_PAIR_MIN` overrides this.
    pub fn attn_pairs_pay(&self, n_heads: u32, n_kv_heads: u32, head_dim: u32, rows: usize, pos: usize) -> bool {
        let per_row = n_kv_heads * (n_heads / n_kv_heads.max(1)).div_ceil(4);
        let min = attn_pair_min_override();
        pos >= min.unwrap_or(ATTN_PAIR_MIN_TOKENS) as usize
            && per_row * rows as u32 >= ATTN_PAIR_MIN_GROUPS
            && (head_dim <= 128 || self.rdna3_plus || min.is_some())
    }

    /// An AMD integrated GPU. The settings that trade speed for a responsive desktop or were tuned on one (Vega 7) are for
    /// these only; other integrated GPUs keep the defaults they were measured with.
    pub fn is_amd_apu(&self) -> bool {
        self.vendor_id() == 0x1002 && self.is_integrated()
    }

    /// Whether split-K heuristics should target smaller workgroup counts (AMD APUs or discrete GPUs with <=2 GiB VRAM).
    pub fn is_small_gpu(&self) -> bool {
        crate::select::is_small_gpu(self.is_amd_apu(), self.discrete, self.vram_bytes)
    }

    /// Whether the device is an integrated GPU (its device-local heap is system RAM).
    pub fn is_integrated(&self) -> bool {
        unsafe { self.instance.get_physical_device_properties(self._phys).device_type == vk::PhysicalDeviceType::INTEGRATED_GPU }
    }

    /// Whether the unabsorbed MLA prefill kernel (`Recorder::mla_mha_prefill`) is available (always, unless
    /// `OCAK_ATTN_QREG=0` on a device without VK_VALVE_shader_mixed_float_dot_product).
    pub fn has_mla_mha_prefill(&self) -> bool {
        self.pipelines.mla_mha_prefill.is_some()
    }

    /// Device-local memory still free right now per `VK_EXT_memory_budget` (heap budget minus heap usage of the
    /// largest device-local heap), when the driver reports it.
    pub fn vram_free(&self) -> Option<u64> {
        self.has_memory_budget
            .then(|| unsafe { device_local_free_unchecked(&self.instance, self._phys) })
            .flatten()
    }

    /// Host-visible (`HOST_VISIBLE | HOST_COHERENT`, non-`DEVICE_LOCAL`) memory still free right now per
    /// `VK_EXT_memory_budget`, when the driver reports it.
    pub fn host_free(&self) -> Option<u64> {
        self.has_memory_budget
            .then(|| unsafe { host_heap_free_unchecked(&self.instance, self._phys) })
            .flatten()
    }

    pub fn create_device_buffer(self: &Arc<Self>, bytes: u64) -> Result<Buffer, VkError> {
        let size = bytes.max(16);
        let (buf, mem) = unsafe {
            alloc_raw_buffer(
                &self.device,
                &self.mem_props,
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                &self.share_families,
            )?
        };
        Ok(Buffer {
            ctx: Arc::clone(self),
            buf,
            mem,
            size,
            mapped: false,
        })
    }

    /// Allocates a device-local storage buffer and populates it with `data`.
    /// On AMD APUs, writes directly into `DEVICE_LOCAL | HOST_VISIBLE` memory when
    /// available (skipping the staging buffer + DMA copy); otherwise falls back to `upload_async`.
    pub fn create_device_buffer_from_slice(self: &Arc<Self>, data: &[u8]) -> Result<Buffer, VkError> {
        let size = (data.len() as u64).max(16);
        if self.is_amd_apu() {
            let direct = unsafe {
                alloc_raw_buffer(
                    &self.device,
                    &self.mem_props,
                    size,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    &self.share_families,
                )
            };
            if let Ok((buf, mem)) = direct {
                let buffer = Buffer {
                    ctx: Arc::clone(self),
                    buf,
                    mem,
                    size,
                    mapped: false,
                };
                unsafe {
                    if let Ok(ptr) = self.device.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) {
                        par_copy(data.as_ptr(), ptr as *mut u8, data.len());
                        self.device.unmap_memory(mem);
                        return Ok(buffer);
                    }
                }
            }
        }
        let buf = self.create_device_buffer(size)?;
        self.upload_async(&buf, 0, data)?;
        Ok(buf)
    }

    /// Allocates an empty GPU-readable GTT (`HOST_VISIBLE | HOST_COHERENT`) storage buffer.
    pub fn create_gtt_buffer(self: &Arc<Self>, bytes: u64) -> Result<Buffer, VkError> {
        let size = bytes.max(16);
        let (buf, mem) = unsafe {
            alloc_raw_buffer(
                &self.device,
                &self.mem_props,
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                &self.share_families,
            )?
        };
        Ok(Buffer {
            ctx: Arc::clone(self),
            buf,
            mem,
            size,
            mapped: false,
        })
    }

    /// Allocates a GPU-readable GTT (`HOST_VISIBLE | HOST_COHERENT`) storage buffer and copies `data` directly
    /// from host memory (no staging copy). Ideal for sparse MoE weights that spill beyond 12 GiB VRAM.
    pub fn create_gtt_buffer_from_slice(self: &Arc<Self>, data: &[u8]) -> Result<Buffer, VkError> {
        let buffer = self.create_gtt_weights(data.len() as u64)?;
        self.fill_gtt_weights(&buffer, data)?;
        Ok(buffer)
    }

    /// The allocation of `create_gtt_buffer_from_slice` alone, for `fill_gtt_weights`. May run on another thread than the
    /// rest of the load: Vulkan lets threads create, allocate, bind and map different objects at the same time.
    pub fn create_gtt_weights(self: &Arc<Self>, bytes: u64) -> Result<Buffer, VkError> {
        let size = bytes.max(16);
        let (buf, mem) = unsafe {
            alloc_raw_buffer(
                &self.device,
                &self.mem_props,
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                &self.share_families,
            )?
        };
        Ok(Buffer {
            ctx: Arc::clone(self),
            buf,
            mem,
            size,
            mapped: false,
        })
    }

    /// Copies `data` to the start of a new buffer from `create_gtt_weights`, which the GPU does not use yet.
    pub fn fill_gtt_weights(&self, buffer: &Buffer, data: &[u8]) -> Result<(), VkError> {
        assert!(data.len() as u64 <= buffer.size, "vk upload out of bounds");
        unsafe {
            let ptr = self.device.map_memory(buffer.mem, 0, buffer.size, vk::MemoryMapFlags::empty())? as *mut u8;
            par_copy(data.as_ptr(), ptr, data.len());
            self.device.unmap_memory(buffer.mem);
        }
        Ok(())
    }

    /// A host-memory buffer the CPU reads and writes at full speed (cached) while the GPU uses it too, mapped for its
    /// whole life.
    pub fn create_shared_buffer(self: &Arc<Self>, bytes: u64) -> Result<SharedBuffer, VkError> {
        let (buffer, ptr) = self.create_uma_mapped_buffer(bytes)?;
        let len = buffer.size as usize;
        Ok(SharedBuffer {
            buf: Arc::new(buffer),
            ptr,
            len,
        })
    }

    /// Like `create_shared_buffer`, returning the owned `Buffer` and its persistent host-mapped pointer directly
    /// (for zero-copy UMA expert caches filled from disk without a GPU staging copy).
    pub fn create_uma_mapped_buffer(self: &Arc<Self>, bytes: u64) -> Result<(Buffer, *mut u8), VkError> {
        let size = bytes.max(16);
        let host_cc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (buf, mem) = unsafe {
            alloc_raw_buffer(
                &self.device,
                &self.mem_props,
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                host_cc | vk::MemoryPropertyFlags::HOST_CACHED,
                &self.share_families,
            )
            .or_else(|_| {
                alloc_raw_buffer(
                    &self.device,
                    &self.mem_props,
                    size,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    host_cc,
                    &self.share_families,
                )
            })?
        };
        let ptr = match unsafe { self.device.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u8,
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
                return Err(e.into());
            }
        };
        Ok((
            Buffer {
                ctx: Arc::clone(self),
                buf,
                mem,
                size,
                mapped: true,
            },
            ptr,
        ))
    }

    /// Wait for pipelined uploads still in flight (they use the staging buffer).
    pub(crate) fn drain_async(&self, exec: &mut ExecState) {
        if exec.split_pending {
            unsafe {
                let _ = self.device.wait_for_fences(&[exec.alt_fence], true, u64::MAX);
                let _ = self.device.reset_fences(&[exec.alt_fence]);
            }
            exec.split_pending = false;
        }
        for i in 0..2 {
            if exec.up_pending[i] {
                unsafe {
                    let _ = self.device.wait_for_fences(&[exec.up_fences[i]], true, u64::MAX);
                    let _ = self.device.reset_fences(&[exec.up_fences[i]]);
                }
                exec.up_pending[i] = false;
            }
        }
        self.async_pending.store(false, Ordering::Release);
    }

    /// Like `upload`, but returns once the copy is submitted: the next call's CPU copy (into the
    /// other half of the staging buffer) overlaps this DMA. Any later operation on the context
    /// waits for it, so callers need no explicit flush; `upload_flush` makes it explicit.
    pub fn upload_async(&self, dst: &Buffer, dst_off: u64, data: &[u8]) -> Result<(), VkError> {
        if data.is_empty() {
            return Ok(());
        }
        assert!(dst_off.saturating_add(data.len() as u64) <= dst.size, "vk upload out of bounds");
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        let half = (exec.staging_cap / 2) as usize;
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(half);
            let slot = exec.up_next;
            exec.up_next ^= 1;
            unsafe {
                if exec.up_pending[slot] {
                    self.device.wait_for_fences(&[exec.up_fences[slot]], true, u64::MAX)?;
                    self.device.reset_fences(&[exec.up_fences[slot]])?;
                    exec.up_pending[slot] = false;
                }
                par_copy(data.as_ptr().add(off), exec.staging_ptr.add(slot * half), chunk);
                let cb = exec.up_cmds[slot];
                self.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
                self.device.begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let region = [vk::BufferCopy::default()
                    .src_offset((slot * half) as u64)
                    .dst_offset(dst_off + off as u64)
                    .size(chunk as u64)];
                self.device.cmd_copy_buffer(cb, exec.staging_buf, dst.buf, &region);
                let bar = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &bar,
                    &[],
                    &[],
                );
                self.device.end_command_buffer(cb)?;
                let bufs = [cb];
                let si = [vk::SubmitInfo::default().command_buffers(&bufs)];
                self.device.queue_submit(self.queue, &si, exec.up_fences[slot])?;
                exec.up_pending[slot] = true;
                self.async_pending.store(true, Ordering::Release);
            }
            off += chunk;
        }
        Ok(())
    }

    /// Wait for all `upload_async` copies.
    pub fn upload_flush(&self) {
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_async(&mut exec);
    }

    pub fn upload(&self, dst: &Buffer, dst_off: u64, data: &[u8]) -> Result<(), VkError> {
        if data.is_empty() {
            return Ok(());
        }
        assert!(dst_off.saturating_add(data.len() as u64) <= dst.size, "vk upload out of bounds");
        // Larger than half the staging buffer: double-buffer it, the CPU copy of one half overlapping the DMA of the
        // other, then wait for the last copies.
        let half_cap = {
            let exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
            exec.staging_cap / 2
        };
        if data.len() as u64 > half_cap {
            {
                let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
                self.drain_async(&mut exec);
            }
            self.upload_async(dst, dst_off, data)?;
            self.upload_flush();
            return Ok(());
        }
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_async(&mut exec);
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(exec.staging_cap as usize);
            unsafe {
                par_copy(data.as_ptr().add(off), exec.staging_ptr, chunk);
                self.device
                    .reset_command_buffer(exec.cmd_buf, vk::CommandBufferResetFlags::empty())?;
                self.device.begin_command_buffer(
                    exec.cmd_buf,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(dst_off + off as u64)
                    .size(chunk as u64)];
                self.device.cmd_copy_buffer(exec.cmd_buf, exec.staging_buf, dst.buf, &region);
                let compute_bar = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                self.device.cmd_pipeline_barrier(
                    exec.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &compute_bar,
                    &[],
                    &[],
                );
                self.device.end_command_buffer(exec.cmd_buf)?;
                self.submit_wait(&exec)?;
            }
            off += chunk;
        }
        Ok(())
    }

    pub fn download(&self, src: &Buffer, src_off: u64, out: &mut [u8]) -> Result<(), VkError> {
        if out.is_empty() {
            return Ok(());
        }
        assert!(src_off.saturating_add(out.len() as u64) <= src.size, "vk download out of bounds");
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_async(&mut exec);
        let mut off = 0usize;
        while off < out.len() {
            let chunk = (out.len() - off).min(exec.staging_cap as usize);
            unsafe {
                self.device
                    .reset_command_buffer(exec.cmd_buf, vk::CommandBufferResetFlags::empty())?;
                self.device.begin_command_buffer(
                    exec.cmd_buf,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let pre_bar = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                self.device.cmd_pipeline_barrier(
                    exec.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &pre_bar,
                    &[],
                    &[],
                );
                let region = [vk::BufferCopy::default()
                    .src_offset(src_off + off as u64)
                    .dst_offset(0)
                    .size(chunk as u64)];
                self.device.cmd_copy_buffer(exec.cmd_buf, src.buf, exec.staging_buf, &region);
                let host_bar = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                self.device.cmd_pipeline_barrier(
                    exec.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host_bar,
                    &[],
                    &[],
                );
                self.device.end_command_buffer(exec.cmd_buf)?;
                self.submit_wait(&exec)?;
                std::ptr::copy_nonoverlapping(exec.staging_ptr, out.as_mut_ptr().add(off), chunk);
            }
            off += chunk;
        }
        Ok(())
    }

    pub(crate) unsafe fn submit_wait(&self, exec: &ExecState) -> Result<(), VkError> {
        self.device.reset_fences(&[exec.fence])?;
        let bufs = [exec.cmd_buf];
        let si = [vk::SubmitInfo::default().command_buffers(&bufs)];
        self.device.queue_submit(self.queue, &si, exec.fence)?;
        self.device.wait_for_fences(&[exec.fence], true, u64::MAX)?;
        Ok(())
    }

    pub fn zero_buffer(&self, dst: &Buffer) -> Result<(), VkError> {
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_async(&mut exec);
        unsafe {
            self.device
                .reset_command_buffer(exec.cmd_buf, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                exec.cmd_buf,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.device.cmd_fill_buffer(exec.cmd_buf, dst.buf, 0, vk::WHOLE_SIZE, 0);
            let bar = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.device.cmd_pipeline_barrier(
                exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &bar,
                &[],
                &[],
            );
            self.device.end_command_buffer(exec.cmd_buf)?;
            self.submit_wait(&exec)?;
        }
        Ok(())
    }

    /// Starts a recording; panics if the driver refuses (tests and tools). Engine code uses `try_begin` so a
    /// lost device surfaces as an error the server can recover from.
    pub fn begin(&self) -> Recorder<'_> {
        self.try_begin().unwrap_or_else(|e| panic!("vkBeginCommandBuffer: {e}"))
    }

    pub fn try_begin(&self) -> Result<Recorder<'_>, VkError> {
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_async(&mut exec);
        unsafe {
            if self.push_desc.is_none() {
                self.device
                    .reset_descriptor_pool(exec.desc_pool, vk::DescriptorPoolResetFlags::empty())?;
            }
            self.device
                .reset_command_buffer(exec.cmd_buf, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                exec.cmd_buf,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        let mut exec = exec;
        if exec.qpool != vk::QueryPool::null() {
            unsafe { self.device.cmd_reset_query_pool(exec.cmd_buf, exec.qpool, 0, PROF_QUERIES) };
            exec.q_names.clear();
        }
        Ok(Recorder {
            ctx: self,
            exec,
            defer_barriers: false,
            scratch_cursor: 0,
            attn_split: true,
            no_parts: false,
            held_merges: None,
            q8_cursor: 0,
            q8_wraps: 0,
            q8_cache: Vec::new(),
            mmq: mmq_enabled(),
            mmq_prefill: self.use_mmq_prefill,
            row_tiles: self.row_tiles,
            flash_attn: true,
            attn_softcap: 0.0,
            attn_vis_end: 0,
            attn_sinks: None,
            sync_wait: 0,
            sync_signal: 0,
            in_flight: false,
            in_ahead: false,
        })
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            {
                let exec = self.exec.get_mut().unwrap_or_else(|e| e.into_inner());
                if exec.qpool != vk::QueryPool::null() {
                    self.device.destroy_query_pool(exec.qpool, None);
                }
                self.device.unmap_memory(exec.staging_mem);
                self.device.destroy_buffer(exec.staging_buf, None);
                self.device.free_memory(exec.staging_mem, None);
                self.device.destroy_fence(exec.fence, None);
                self.device.destroy_fence(exec.alt_fence, None);
                for f in exec.up_fences {
                    self.device.destroy_fence(f, None);
                }
                self.device.destroy_descriptor_pool(exec.desc_pool, None);
                self.device.destroy_command_pool(exec.cmd_pool, None);
            }
            self.device.destroy_buffer(self.iq_buf, None);
            self.device.free_memory(self.iq_mem, None);
            self.device.destroy_buffer(self.attn_scratch, None);
            self.device.free_memory(self.attn_scratch_mem, None);
            self.device.destroy_buffer(self.q8_scratch, None);
            self.device.free_memory(self.q8_scratch_mem, None);
            self.pipelines.destroy(&self.device);
            if let Some(p) = self.packed.get() {
                p.destroy(&self.device);
            }
            if let Some(c) = &self.copyq {
                c.destroy(&self.device);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// `$XDG_CACHE_HOME/ocak/vk/pipeline-cache-<driver cache UUID>.bin` (or `~/.cache/...`); `None` when no cache
/// directory can be determined. Disabled with `OCAK_VK_PIPELINE_CACHE=0`.
fn pipeline_cache_path(instance: &ash::Instance, phys: vk::PhysicalDevice) -> Option<std::path::PathBuf> {
    if std::env::var("OCAK_VK_PIPELINE_CACHE").is_ok_and(|v| v == "0") {
        return None;
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        })
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))?;
    let props = unsafe { instance.get_physical_device_properties(phys) };
    let uuid: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    Some(base.join("ocak").join("vk").join(format!("pipeline-cache-{uuid}.bin")))
}

#[cfg(test)]
mod device_select_tests {
    use super::*;

    fn sample_devices() -> Vec<VkDeviceInfo> {
        vec![
            VkDeviceInfo {
                index: 0,
                name: "Intel(R) UHD Graphics".into(),
                vendor_id: 0x8086,
                subgroup_size: 32,
                vram_bytes: 4 << 30,
                vram_free: None,
                discrete: false,
                pci: None,
            },
            VkDeviceInfo {
                index: 1,
                name: "NVIDIA GeForce RTX 5060".into(),
                vendor_id: 0x10de,
                subgroup_size: 32,
                vram_bytes: 8 << 30,
                vram_free: None,
                discrete: true,
                pci: None,
            },
            VkDeviceInfo {
                index: 2,
                name: "AMD Radeon RX 9070".into(),
                vendor_id: 0x1002,
                subgroup_size: 64,
                vram_bytes: 16 << 30,
                vram_free: None,
                discrete: true,
                pci: None,
            },
        ]
    }

    #[test]
    fn select_default_prefers_discrete_amd() {
        let devs = sample_devices();
        assert_eq!(select_device_index(&devs, None).unwrap(), 2);
        assert_eq!(select_device_index(&devs, Some("  ")).unwrap(), 2);
    }

    #[test]
    fn select_by_index_and_substring() {
        let devs = sample_devices();
        assert_eq!(select_device_index(&devs, Some("0")).unwrap(), 0);
        assert_eq!(select_device_index(&devs, Some("1")).unwrap(), 1);
        assert_eq!(select_device_index(&devs, Some("rtx 5060")).unwrap(), 1);
        assert_eq!(select_device_index(&devs, Some("9070")).unwrap(), 2);
        assert_eq!(select_device_index(&devs, Some("intel")).unwrap(), 0);
    }

    #[test]
    fn select_rejects_bad_index_or_name() {
        let devs = sample_devices();
        assert!(select_device_index(&devs, Some("9")).is_err());
        assert!(select_device_index(&devs, Some("no-such-gpu")).is_err());
    }
}
