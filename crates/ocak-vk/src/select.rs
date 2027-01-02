//! Kernel-selection helpers, tuning knobs (environment variables read once) and tile sizes.
use crate::pipelines::AttnSg16;
use crate::*;

/// Weight formats with a tiled prefill matmul (`qmm_tiled.comp`), in `Pipelines::qmmt` order.
pub(crate) fn qmmt_index(ty: WType) -> usize {
    match ty {
        WType::Q4K => 0,
        WType::Q5K => 1,
        WType::Q6K => 2,
        WType::Q2K => 3,
        WType::Q3K => 4,
        WType::Q8_0 => 5,
        WType::Q4_0 => 6,
        WType::F16 => 7,
        WType::F32 => 8,
        WType::IQ3S => 9,
        WType::IQ3XXS => 10,
        WType::IQ2XS => 11,
        WType::IQ2S => 12,
        WType::IQ2XXS => 13,
        WType::IQ1S => 14,
        WType::IQ1M => 15,
        WType::IQ4XS => 16,
        WType::IQ4NL => 17,
        WType::BF16 => 18,
        WType::NVFP4 => 19,
        WType::PTQ1_0 => 20,
        WType::Q5_0 => 21,
        WType::Q5_1 => 22,
        WType::MXFP4 => 23,
        WType::Q2_0 => 24,
    }
}

/// Formats with an integer-dot (int8 activations) prefill matmul.
pub(crate) fn qmmq_index(ty: WType) -> Option<usize> {
    match ty {
        WType::Q4K => Some(0),
        WType::Q5K => Some(1),
        WType::Q6K => Some(2),
        WType::Q8_0 => Some(3),
        WType::Q2K => Some(4),
        WType::Q3K => Some(5),
        WType::IQ4NL => Some(6),
        WType::IQ4XS => Some(7),
        WType::IQ3S => Some(8),
        WType::IQ3XXS => Some(9),
        WType::IQ2XS => Some(10),
        WType::IQ2S => Some(11),
        WType::IQ2XXS => Some(12),
        WType::IQ1S => Some(13),
        WType::IQ1M => Some(14),
        WType::NVFP4 => Some(15),
        WType::PTQ1_0 => Some(16),
        WType::Q5_0 => Some(17),
        WType::Q4_0 => Some(18),
        WType::Q5_1 => Some(19),
        WType::MXFP4 => Some(20),
        WType::Q2_0 => Some(21),
        _ => None,
    }
}

/// Integer-dot prefill matmuls are on unless OCAK_MMQ=0.
/// Fused swiglu+quantize for the grouped down projection (env `OCAK_SWIGLU_FUSE=0` disables).
/// Measured (daemon, 64K-token prefill, adjacent pairs): on 945.1/944.3 vs off
/// 933.8/940.5 tok/s, output bit-identical, so on by default.
pub(crate) fn swiglu_fuse_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_SWIGLU_FUSE").map_or(true, |v| v != "0"))
}

pub(crate) fn mmq_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_MMQ").map_or(true, |v| v != "0"))
}

static QMV_INT8_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Scoped override for `qmv_int8_enabled()` (for tests that need f32 decode activations even after
/// earlier tests in the same process have initialized the `OCAK_QMV_INT8` cache). Restores the
/// previous state on drop.
pub struct QmvInt8Guard(u8);

impl Drop for QmvInt8Guard {
    fn drop(&mut self) {
        QMV_INT8_OVERRIDE.store(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Temporarily override `qmv_int8_enabled()` until the returned guard is dropped.
pub fn override_qmv_int8(enabled: bool) -> QmvInt8Guard {
    let prev = QMV_INT8_OVERRIDE.swap(if enabled { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    QmvInt8Guard(prev)
}

/// Integer-dot decode matvec (qmv_q8.comp) unless OCAK_QMV_INT8=0.
pub(crate) fn qmv_int8_enabled() -> bool {
    match QMV_INT8_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *V.get_or_init(|| std::env::var("OCAK_QMV_INT8").map_or(true, |v| v != "0"))
        }
    }
}

/// Default device scratch for int8-quantized activations (bump-allocated per recording).
pub(crate) const Q8_SCRATCH_BYTES: u64 = 64 * 1024 * 1024;
/// Reduced scratch and staging sizes for low-VRAM (<=4 GiB) GPUs.
pub(crate) const LOW_VRAM_THRESHOLD: u64 = 4u64 << 30;
pub(crate) const SMALL_GPU_VRAM_THRESHOLD: u64 = 2u64 << 30;
pub(crate) const LOW_VRAM_ATTN_SCRATCH_BYTES: u64 = 8 << 20;
pub(crate) const IGPU_ATTN_SCRATCH_BYTES: u64 = 16 << 20;
pub(crate) const LOW_VRAM_Q8_SCRATCH_BYTES: u64 = 16 << 20;
/// Int8 activation scratch when batched prefill does not use int8 matmuls (`!use_mmq_prefill`):
/// only 1..16-token decode/verify matvecs use it (< 2 MiB even at k = 16384).
pub(crate) const DECODE_ONLY_Q8_SCRATCH_BYTES: u64 = 8 << 20;
pub(crate) const LOW_VRAM_STAGING_SIZE: u64 = 16 << 20;

/// Whether a discrete GPU has a small reported VRAM budget (<=4 GiB).
/// Integrated GPUs (APUs) are excluded because `vram_bytes` may only reflect the fixed BIOS UMA aperture.
pub(crate) fn is_low_vram(vram_bytes: u64, discrete: bool) -> bool {
    discrete && vram_bytes > 0 && vram_bytes <= LOW_VRAM_THRESHOLD
}

/// Whether split-K heuristics should use smaller targets (AMD APUs or <=2 GiB discrete GPUs).
pub(crate) fn is_small_gpu(amd_apu: bool, discrete: bool, vram_bytes: u64) -> bool {
    amd_apu || (discrete && vram_bytes > 0 && vram_bytes <= SMALL_GPU_VRAM_THRESHOLD)
}

/// Split-K attention scratch buffer size in bytes.
pub(crate) fn attn_scratch_bytes(vram_bytes: u64, discrete: bool, light: bool) -> u64 {
    if light || is_low_vram(vram_bytes, discrete) {
        LOW_VRAM_ATTN_SCRATCH_BYTES
    } else if !discrete {
        IGPU_ATTN_SCRATCH_BYTES
    } else {
        crate::context::ATTN_SCRATCH_BYTES
    }
}

/// Int8 activation scratch buffer size in bytes.
pub(crate) fn q8_scratch_bytes(vram_bytes: u64, discrete: bool, use_mmq_prefill: bool) -> u64 {
    if !use_mmq_prefill {
        DECODE_ONLY_Q8_SCRATCH_BYTES
    } else if is_low_vram(vram_bytes, discrete) {
        LOW_VRAM_Q8_SCRATCH_BYTES
    } else {
        Q8_SCRATCH_BYTES
    }
}

/// Host staging buffer size in bytes.
pub(crate) fn staging_size(vram_bytes: u64, discrete: bool, light: bool) -> u64 {
    if light {
        8 << 20
    } else if !discrete || is_low_vram(vram_bytes, discrete) {
        LOW_VRAM_STAGING_SIZE
    } else {
        crate::context::STAGING_SIZE
    }
}

/// Whether batched (prefill) matmuls of this weight format use a tiled kernel. Formats without
/// one fall back to a per-token matvec loop, so callers should keep prefill chunks small.
pub fn has_tiled_qmm(ty: WType) -> bool {
    let _ = qmmt_index(ty); // every format has one
    true
}

/// Tile shape of qmm_tiled.comp (16*TM rows x 16*TN tokens); keep in sync with the shader defaults.
pub(crate) const QMMT_BM: u32 = 64;
pub(crate) const QMMT_BN: u32 = 128;
/// Column tile of the dense int8 kernel (qmm_q8.comp TN=16).
pub(crate) const QMMQ_BN: u32 = 256;
/// Column tile of the grouped variant (16 * TN with -DGROUPED).
pub(crate) const QMMG_BN: u32 = 32;

/// Formats with the several-token matvec that takes 4 rows per subgroup.
pub(crate) fn qmvqr_index(ty: WType) -> Option<usize> {
    match ty {
        WType::Q4K => Some(0),
        WType::Q5K => Some(1),
        WType::Q6K => Some(2),
        WType::Q8_0 => Some(3),
        WType::Q2K => Some(4),
        WType::Q3K => Some(5),
        WType::NVFP4 => Some(6),
        WType::Q5_0 => Some(7),
        WType::Q4_0 => Some(8),
        WType::Q5_1 => Some(9),
        WType::MXFP4 => Some(10),
        WType::Q2_0 => Some(11),
        _ => None,
    }
}

/// `OCAK_QMVQR5`: `1` (or `3`) takes the kernels with 2 rows per subgroup for every matvec of 2 to 5 tokens that has
/// them, `0` for none.
pub(crate) fn qmvqr5_env() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("OCAK_QMVQR5").as_deref() {
        Ok("1" | "3") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    })
}

/// Whether a `k` x `m` matvec for 2 to 5 tokens is faster with 2 rows per subgroup than with 4 (`vk_row_tiles_bench` on an
/// RX 6700 XT, 27 shapes). Q6_K and Q8_0: 0 to 16 % faster, at worst 2 % slower. Q4_K and Q5_K: up to 20 % faster with few
/// rows, or where 4 rows of a power-of-two length compete for the same memory channels, but up to 18 % slower elsewhere.
pub(crate) fn two_row_tiles(ty: WType, k: u32, m: u32) -> bool {
    match ty {
        WType::Q6K | WType::Q8_0 => true,
        WType::Q4K | WType::Q5K => m <= 2560 || (k.is_multiple_of(4096) && (4096..=32768).contains(&m)),
        _ => false,
    }
}

/// Tokens per workgroup in mla_attn_prefill.comp (its TOKS).
pub(crate) const MLA_PREFILL_TOKS: u32 = 2;

/// Column tile of the grouped integer-dot kernel (qmm_q8.comp -DGROUPED: TN = 4).
pub(crate) const QMMQG_BN: u32 = 64;

/// Whether the generic multi-token matvec (qmv_multi.comp) is faster than the hand-written
/// single-token qmv shader for this format at batch 1. Measured on RX 6700 XT end to end
/// (decode tok/s): big wins for Q8_0 / F16 / IQ3 / IQ1-2 / Q2_K / Q3_K / IQ4 (Qwen3.8-27B Q2_K
/// 9.3 -> 16.7 tok/s), small losses for Q4_K / Q5_K / Q6_K / NVFP4 / IQ2_XS.
pub(crate) fn qmvm_beats_qmv(ty: WType) -> bool {
    !matches!(ty, WType::Q4K | WType::Q5K | WType::Q6K | WType::NVFP4 | WType::IQ2XS)
}

/// Opt-in coarser prefill activation quantization (env `OCAK_PREFILL_Q256=1`): one int8 scale
/// per 256 values instead of 32 for the batched int8 matmuls (lossy; faster fix-up).
pub(crate) fn prefill_q256() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_PREFILL_Q256").is_ok_and(|v| v != "0"))
}

/// Tokens per idx_score buffer slice (env OCAK_IDX_SLICE, default 128). The score scratch is
/// sliced so its allocation stays ~17MB at any context instead of PB rows x all blocks
/// (403MB at PB=3072/128K), which is what keeps experts resident through the 128K tier.
pub fn idx_score_slice() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_IDX_SLICE")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .map(|v| v.clamp(16, 16384))
            .unwrap_or(128)
    })
}

/// Number of token rows allocated for the indexer score scratch at context `cap`, bounded to at most 64 MiB
/// even at 512k–1M context while keeping `idx_score_slice().min(pb)` rows at shorter contexts.
pub fn idx_score_rows(cap: usize, kpool: usize, pb: usize) -> usize {
    let cols = cap / kpool.max(1) + 8;
    let max_by_mem = ((64usize << 20) / (cols.max(1) * 4)).max(1);
    (idx_score_slice() as usize).min(pb.max(1)).min(max_by_mem).max(1)
}

/// Chunkwise-parallel DeltaNet for large prefill batches (deltanet_chunk_128;
/// env OCAK_DELTANET_CHUNK=1 enables). Reassociates the recurrence within a chunk.
/// Measured (daemon, 64K-token prefill, adjacent pairs): on 939.6/944.4 vs off
/// 896.6/921.2 tok/s (+2.5..4.8%), but a 185K-token prompt gave 512 tok of `!`.
/// Likely NaN: the product of a chunk's gates could underflow to 0 and was divided
/// by; it is a sum of logs now. That prompt was not measured again.
/// RX 9060 XT (RADV), Qwen4 35B-A3B IQ3_XXS, medians of 3: on 1522 vs off 1789 tok/s at
/// 16K tokens (-15%), 1439 vs 1679 at 64K (-14%). Off by default for that (on in tests).
pub(crate) fn deltanet_chunk() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| cfg!(test) || std::env::var("OCAK_DELTANET_CHUNK").is_ok_and(|v| v != "0"))
}

/// Split-K target workgroup count for small-m tiled matmuls (env `OCAK_QMM_SPLITK`).
/// Discrete GPUs (32–80 CUs) default to 160 / 384; AMD APUs (2-16 CUs) use
/// smaller targets (48 / 96) to avoid over-splitting and `sum_splits` overhead.
pub(crate) fn qmm_splitk_target(kblocks: u32, amd_apu: bool) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("OCAK_QMM_SPLITK").ok().and_then(|s| s.parse().ok()));
    env.unwrap_or(match (amd_apu, kblocks >= 128) {
        (true, true) => 96,
        (true, false) => 48,
        (false, true) => 384,
        (false, false) => 160,
    })
}

/// Whether to use the wider TN=16 (BN=256) dense int8 GEMM variant for non-`HAS_MIN` formats.
/// RDNA3/4 (larger VGPR file) gains 16–19% on IQ4_XS; RDNA2 (RX 6700 XT) spills VGPRs (-26..-45%),
/// so default to TN=16 only on AMD RDNA3+ GPUs (overrideable with `OCAK_QMM_TN16=0|1`).
pub(crate) fn use_qmm_tn16(rdna3_plus: bool) -> bool {
    if let Ok(v) = std::env::var("OCAK_QMM_TN16") {
        return v != "0";
    }
    rdna3_plus
}

/// Whether `qmm_build` picks the build of each dense int8 prefill matmul (128-token tiles): `OCAK_QMM_ACC=auto`. Any other
/// value leaves it off.
pub(crate) fn qmm_acc() -> bool {
    std::env::var("OCAK_QMM_ACC").is_ok_and(|v| v == "auto")
}

/// The builds of the dense int8 prefill matmuls `qmm_build` picks from. They give the same bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum QmmBuild {
    /// The one without the accumulating instruction (189-227 vector registers: one workgroup per compute unit).
    Plain,
    /// With it, the shortest loop: two workgroups per compute unit. It cannot saturate, see `ACC` in qmm_q8.comp.
    Acc,
    /// Nearly the same loop, but more than 128 vector registers: one workgroup per compute unit (`ONE_GROUP`).
    AccOneGroup,
}

/// Which build of a dense int8 prefill matmul to run, for `groups` workgroups in all, K cut in `splits`, on `cus` compute
/// units (0: always the plain one). From the kernels timed on an RX 6900 XT (Qwen4 and Muse shapes).
///
/// Two workgroups on a compute unit take about twice as long each, so what counts is how many rounds the card needs. With
/// few workgroups, the last round of two leaves many units idle: 192 workgroups on 80 units are 3 rounds of one, but 2 of
/// two, which take as long as 4 of one.
///
/// Known loss: Qwen4's attn_q (Q8_0, k = 2048) gets `Acc` at 5 rounds against 6 too, about 10% slower than `AccOneGroup` at
/// 384 tokens and 4% at 320, but 3% faster at 257.
pub(crate) fn qmm_build(ty: WType, k: u32, groups: u32, splits: u32, cus: u32) -> QmmBuild {
    if cus == 0 {
        return QmmBuild::Plain;
    }
    let (one, two) = (groups.div_ceil(cus), 2 * groups.div_ceil(2 * cus));
    let idle = two * 4 > one * 5;
    match ty {
        // No build beat the plain one on split K (hc_down).
        WType::Q8_0 if splits > 1 => QmmBuild::Plain,
        // Long rows of 8-bit weights gain nothing from two workgroups at once.
        WType::Q8_0 if idle || k >= 4096 => QmmBuild::AccOneGroup,
        WType::Q8_0 => QmmBuild::Acc,
        // These gain enough from the shorter loop to make up for idle units.
        WType::Q6K | WType::IQ4XS | WType::IQ2XS | WType::IQ2S | WType::IQ2XXS => QmmBuild::Acc,
        WType::IQ3S | WType::IQ3XXS if !idle => QmmBuild::Acc,
        // Idle units, or a format not timed yet.
        _ => QmmBuild::Plain,
    }
}

/// Index into `pipelines.qmmq_acc`: the formats `qmm_build` may give `QmmBuild::Acc`.
pub(crate) fn qmmq_acc_index(ty: WType) -> Option<usize> {
    match ty {
        WType::Q6K => Some(0),
        WType::Q8_0 => Some(1),
        WType::IQ4XS => Some(2),
        WType::IQ3S => Some(3),
        WType::IQ3XXS => Some(4),
        WType::IQ2XS => Some(5),
        WType::IQ2S => Some(6),
        WType::IQ2XXS => Some(7),
        _ => None,
    }
}

/// Whether the GPU is AMD's RDNA3 or later, the first with an int8 dot product of mixed signedness. The name does not
/// tell: "AMD Radeon AI PRO R9700" is RDNA4, "AMD Radeon Graphics" can be anything.
pub(crate) fn is_rdna3_plus(vendor_id: u32, mixed_sign_dot: bool) -> bool {
    vendor_id == 0x1002 && mixed_sign_dot
}

/// Whether the dense int8 prefill matmuls (`qmmq_*`) run in 32-lane subgroups on a GPU that also has wider ones: AMD
/// before RDNA3. RX 6700 XT, 512-token prompts: +3% (Q4_K 545 -> 503 us per call, Q6_K 816 -> 767, Q8_0 361 -> 331);
/// an RDNA3 card (gfx1102) is 3-17% faster at its own width.
pub(crate) fn pin_dense_matmuls(vendor_id: u32, rdna3_plus: bool) -> bool {
    vendor_id == 0x1002 && !rdna3_plus
}

/// Whether to use the integer-dot prefill matmul (`qmm_q8`) by default for this device. AMD GPUs before RDNA2 (GCN 5 /
/// Vega APUs and discrete Vega 56/64/VII) have no int8 dot product (drivers emulate it) but packed fp16 at twice the rate,
/// so the fp16 tiles are ~45-50 % faster there; decode keeps `qmv_int8`. `OCAK_MMQ=0|1` overrides this.
pub(crate) fn use_mmq_prefill(vendor_id: u32, integrated: bool, int8_dot: bool, has_fp16: bool) -> bool {
    if let Ok(v) = std::env::var("OCAK_MMQ") {
        return v != "0";
    }
    use_mmq_prefill_default(vendor_id, integrated, int8_dot, has_fp16)
}

fn use_mmq_prefill_default(vendor_id: u32, integrated: bool, int8_dot: bool, has_fp16: bool) -> bool {
    !(vendor_id == 0x1002 && !int8_dot && (integrated || has_fp16))
}

/// Whether the int8 matvec for 2 to 8 tokens takes 4 rows per subgroup (`qmv_q8r.comp`), which reads the activations a
/// quarter as often. RX 6700 XT, Q4_K, 5120 x 17408: 4 tokens 169 -> 147 us, 8 tokens 230 -> 177 us. It needs some 110
/// registers per lane, far more than Intel has at 32 lanes, and is untested on NVIDIA. AMD's Windows driver runs it 10-100%
/// slower than one row (RX 6900 XT; Qwen4 with drafts lost 3-8%), so only AMD GPUs with Mesa's driver and an int8 dot
/// product use it unless `OCAK_QMV_ROWS` = 0 or 1 says otherwise.
pub(crate) fn row_tiles(radv: bool, int8_dot: bool) -> bool {
    match std::env::var("OCAK_QMV_ROWS") {
        Ok(v) => v != "0",
        Err(_) => radv && int8_dot,
    }
}

/// Smallest batch that uses the tiled prefill matmul (env `OCAK_QMMT_MIN`, default 9 = `qmv_q8` `MAXB + 1`).
pub(crate) fn qmmt_min_batch(vendor_id: u32, integrated: bool) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("OCAK_QMMT_MIN").ok().and_then(|s| s.parse().ok()))
        .unwrap_or_else(|| qmmt_default(vendor_id, integrated, qmm_any_width(vendor_id, integrated)))
}

/// Prompt attention without shared memory (`attention_prefill_rows.comp`), given 32-lane subgroups. Tuned on RADV: it needs
/// 256 registers per lane. `OCAK_ATTN_ROWS=0|1` overrides it; asking for other builds with `OCAK_ATTN_QREG` turns it off.
pub(crate) fn attn_rows(radv: bool) -> bool {
    match std::env::var("OCAK_ATTN_ROWS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => radv && std::env::var_os("OCAK_ATTN_QREG").is_none(),
    }
}

/// Whether the tiled matmuls run at the width the driver picks on GPUs whose pipelines are pinned to 32 lanes (Intel). At
/// 32 lanes Mesa's compiler spills registers 900-1000 times in the dense int8 ones for Iris Xe, at the 8 lanes it picks
/// itself 0-46 times: 976 tokens of Ornith-1.5-35B-A3B Q4_K_M went from 34 (matvecs only) to 95 tok/s there (issue #9).
/// Default on Intel's integrated GPUs; Arc cards are unmeasured. `OCAK_VK_QMM_ANY_WIDTH=0|1` overrides it.
pub(crate) fn qmm_any_width(vendor_id: u32, integrated: bool) -> bool {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    V.get_or_init(|| match std::env::var("OCAK_VK_QMM_ANY_WIDTH").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    })
    .unwrap_or_else(|| qmm_any_width_default(vendor_id, integrated))
}

fn qmm_any_width_default(vendor_id: u32, integrated: bool) -> bool {
    vendor_id == 0x8086 && integrated
}

/// Whether the DeltaNet and prompt attention kernels run at 16 lanes by default. At 32 lanes they run out of registers on
/// Intel Xe: on an Iris Xe a 976-token prompt of Ornith-1.5-35B-A3B Q4_K_M went from 101 to 163 tok/s (issue #9). Only on
/// Intel's integrated GPUs that can be pinned to 16 lanes; Arc cards are unmeasured.
fn sg16_default(vendor_id: u32, integrated: bool, can_pin: bool) -> bool {
    vendor_id == 0x8086 && integrated && can_pin
}

/// 16-lane DeltaNet kernels; `OCAK_VK_DELTANET_SG16=0|1` overrides the default.
pub(crate) fn deltanet_sg16(vendor_id: u32, integrated: bool, can_pin: bool) -> bool {
    match std::env::var("OCAK_VK_DELTANET_SG16").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => sg16_default(vendor_id, integrated, can_pin),
    }
}

/// 16-lane prompt attention, in packed fp16 where the GPU has it; `OCAK_VK_ATTN_SG16=0|1|2` overrides the default.
pub(crate) fn attn_sg16(vendor_id: u32, integrated: bool, can_pin: bool, fp16: bool) -> AttnSg16 {
    match std::env::var("OCAK_VK_ATTN_SG16").as_deref() {
        Ok("0") => AttnSg16::Off,
        Ok("1") => AttnSg16::On,
        Ok("2") => AttnSg16::Packed,
        _ => match (sg16_default(vendor_id, integrated, can_pin), fp16) {
            (false, _) => AttnSg16::Off,
            (true, false) => AttnSg16::On,
            (true, true) => AttnSg16::Packed,
        },
    }
}

/// Pinned to 32 lanes, the tiled matmuls never pay on Intel's integrated GPUs: on an Iris Xe the matvecs are 2.9x / 2.3x / 2.9x as fast for 35 /
/// 183 / 976 tokens (Ornith-1.5-35B-A3B Q4_K_M, issue #9). Arc cards are unmeasured: only short batches avoid them.
fn qmmt_default(vendor_id: u32, integrated: bool, any_width: bool) -> u32 {
    if any_width {
        return 9;
    }
    match (vendor_id == 0x8086, integrated) {
        (true, true) => u32::MAX,
        (true, false) => 64,
        _ => 9,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn dense_matmuls_pinned_before_rdna3() {
        let pin = |vendor, mixed_sign_dot| super::pin_dense_matmuls(vendor, super::is_rdna3_plus(vendor, mixed_sign_dot));
        assert!(pin(0x1002, false));
        assert!(!pin(0x1002, true));
        assert!(!pin(0x10de, true));
    }

    #[test]
    fn tiled_matmul_threshold_by_gpu() {
        let default = |v, i| super::qmmt_default(v, i, super::qmm_any_width_default(v, i));
        assert_eq!(default(0x8086, true), 9);
        assert_eq!(default(0x8086, false), 64);
        assert_eq!(default(0x1002, true), 9);
        assert_eq!(default(0x10de, false), 9);
        assert_eq!(super::qmmt_default(0x8086, true, false), u32::MAX);
        for (v, i) in [(0x8086, false), (0x1002, true), (0x1002, false), (0x10de, false)] {
            assert!(!super::qmm_any_width_default(v, i));
        }
    }

    #[test]
    fn qmm_build_takes_the_fastest_measured_one() {
        use super::QmmBuild::*;
        use crate::WType;
        // Kernels timed on 80 compute units: 3072 tokens for Qwen4, 256 for Muse. (format, k, workgroups, splits)
        for (ty, k, groups, splits, want) in [
            (WType::Q6K, 2048, 3072, 1, Acc),         // attn_qkv
            (WType::Q6K, 2048, 1536, 1, Acc),         // attn_gate
            (WType::Q8_0, 2048, 3072, 1, Acc),        // attn_q
            (WType::Q8_0, 256, 3072, 1, Acc),         // hc_up
            (WType::Q8_0, 512, 768, 1, Acc),          // shared expert, down
            (WType::Q8_0, 2048, 192, 1, AccOneGroup), // shared expert, up
            (WType::Q8_0, 4096, 768, 1, AccOneGroup), // ssm_out
            (WType::Q8_0, 8192, 360, 3, Plain),       // hc_down
            (WType::IQ3S, 19968, 208, 1, Plain),      // Muse ffn_down
            (WType::IQ3XXS, 19968, 208, 1, Plain),
            (WType::IQ4XS, 19968, 208, 1, Acc),
            (WType::IQ2XS, 19968, 208, 1, Acc),
            (WType::IQ2S, 19968, 208, 1, Acc),
            (WType::IQ2XXS, 19968, 208, 1, Acc),
            (WType::IQ3S, 6656, 624, 1, Acc), // Muse ffn_up
            (WType::IQ3S, 6656, 384, 3, Acc), // Muse attn_q
            (WType::IQ3XXS, 6656, 384, 3, Acc),
            (WType::Q4K, 2048, 3072, 1, Plain), // not timed
        ] {
            assert_eq!(super::qmm_build(ty, k, groups, splits, 80), want, "{ty:?} k={k} groups={groups}");
            assert_eq!(super::qmm_build(ty, k, groups, splits, 0), Plain);
            assert!(want != Acc || super::qmmq_acc_index(ty).is_some());
            assert!(want != AccOneGroup || ty == WType::Q8_0);
        }
    }

    #[test]
    fn splitk_target_scales_down_on_amd_apus() {
        assert!(super::qmm_splitk_target(64, true) < super::qmm_splitk_target(64, false));
        assert!(super::qmm_splitk_target(256, true) < super::qmm_splitk_target(256, false));
    }

    #[test]
    fn mmq_prefill_disabled_only_on_amd_without_int8_dot() {
        assert!(!super::use_mmq_prefill_default(0x1002, true, false, true));
        assert!(!super::use_mmq_prefill_default(0x1002, true, false, false));
        assert!(!super::use_mmq_prefill_default(0x1002, false, false, true));
        assert!(super::use_mmq_prefill_default(0x1002, false, false, false));
        assert!(super::use_mmq_prefill_default(0x1002, true, true, true));
        assert!(super::use_mmq_prefill_default(0x1002, false, true, true));
        assert!(super::use_mmq_prefill_default(0x8086, true, false, true));
        assert!(super::use_mmq_prefill_default(0x10de, false, true, true));
    }

    #[test]
    fn sixteen_lanes_only_on_intel_integrated_gpus() {
        assert!(super::sg16_default(0x8086, true, true));
        // Arc cards, a driver that cannot pin 16 lanes, AMD APUs and NVIDIA.
        for (vendor, integrated, can_pin) in [
            (0x8086, false, true),
            (0x8086, true, false),
            (0x1002, true, true),
            (0x10de, false, true),
        ] {
            assert!(!super::sg16_default(vendor, integrated, can_pin));
        }
    }

    #[test]
    fn low_vram_scratch_and_small_gpu_thresholds() {
        let half_gb = 512u64 << 20;
        let two_gb = 2u64 << 30;
        let four_gb = 4u64 << 30;
        let twelve_gb = 12u64 << 30;
        assert_eq!(super::attn_scratch_bytes(two_gb, true, false), 8 << 20);
        assert_eq!(super::attn_scratch_bytes(four_gb, true, false), 8 << 20);
        assert_eq!(
            super::attn_scratch_bytes(twelve_gb, true, false),
            crate::context::ATTN_SCRATCH_BYTES
        );
        assert_eq!(super::attn_scratch_bytes(twelve_gb, true, true), 8 << 20);
        // Integrated GPUs use a 16 MiB attention scratch (saving BIOS carveout VRAM while keeping split-K intact).
        assert_eq!(super::attn_scratch_bytes(half_gb, false, false), 16 << 20);

        assert_eq!(super::q8_scratch_bytes(two_gb, true, true), 16 << 20);
        assert_eq!(super::q8_scratch_bytes(four_gb, true, true), 16 << 20);
        assert_eq!(super::q8_scratch_bytes(twelve_gb, true, true), super::Q8_SCRATCH_BYTES);
        assert_eq!(super::q8_scratch_bytes(half_gb, false, true), super::Q8_SCRATCH_BYTES);
        assert_eq!(super::q8_scratch_bytes(half_gb, false, false), 8 << 20);

        assert_eq!(super::staging_size(two_gb, true, false), 16 << 20);
        assert_eq!(super::staging_size(four_gb, true, false), 16 << 20);
        assert_eq!(super::staging_size(twelve_gb, false, false), 16 << 20);
        assert_eq!(super::staging_size(twelve_gb, true, false), crate::context::STAGING_SIZE);
        assert_eq!(super::staging_size(twelve_gb, true, true), 8 << 20);

        assert!(super::is_small_gpu(true, false, half_gb));
        assert!(super::is_small_gpu(true, true, twelve_gb));
        assert!(super::is_small_gpu(false, true, two_gb));
        assert!(!super::is_small_gpu(false, false, half_gb));
        assert!(!super::is_small_gpu(false, true, four_gb));
        assert!(!super::is_small_gpu(false, true, twelve_gb));
        assert!(!super::is_small_gpu(false, true, 0));
    }
}
