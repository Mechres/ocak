//! Kernel-selection helpers, tuning knobs (environment variables read once) and tile sizes.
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

/// Device scratch for int8-quantized activations (bump-allocated per recording).
pub(crate) const Q8_SCRATCH_BYTES: u64 = 64 * 1024 * 1024;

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

/// Chunkwise-parallel DeltaNet for large prefill batches (deltanet_chunk_128;
/// env OCAK_DELTANET_CHUNK=1 enables). Reassociates the recurrence within a chunk.
/// Measured (daemon, 64K-token prefill, adjacent pairs): on 939.6/944.4 vs off
/// 896.6/921.2 tok/s (+2.5..4.8%), but at 185K tokens the chunkwise recurrence
/// degenerates (512 tok of `!` in reasoning) while sequential stays coherent -
/// float drift in the recurrent state over extreme lengths. Off by default.
pub(crate) fn deltanet_chunk() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_DELTANET_CHUNK").is_ok_and(|v| v != "0"))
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

/// Whether the GPU is AMD's RDNA3 or later, by its name.
pub(crate) fn is_rdna3_plus(vendor_id: u32, device_name: &str) -> bool {
    let up = device_name.to_ascii_uppercase();
    let named = [
        "RX 7", "RX 8", "RX 9", "W7", "W8", "W9", "RADEON 7", "RADEON 8", "780M", "760M", "880M", "890M", "8050S", "8060S", "GFX11",
        "GFX12",
    ]
    .iter()
    .any(|p| up.contains(p));
    vendor_id == 0x1002 && named
}

/// Whether the dense int8 prefill matmuls (`qmmq_*`) run in 32-lane subgroups on a GPU that also has wider ones: AMD
/// before RDNA3. RX 6700 XT, 512-token prompts: +3% (Q4_K 545 -> 503 us per call, Q6_K 816 -> 767, Q8_0 361 -> 331);
/// an RDNA3 card (gfx1102) is 3-17% faster at its own width.
pub(crate) fn pin_dense_matmuls(vendor_id: u32, rdna3_plus: bool) -> bool {
    vendor_id == 0x1002 && !rdna3_plus
}

/// Whether to use the integer-dot prefill matmul (`qmm_q8`) by default for this device. AMD APUs before RDNA2 (GCN 5 /
/// Vega) have no int8 dot product (drivers emulate it) but packed fp16 at twice the rate, so the fp16 tiles are ~45-50 %
/// faster there; decode keeps `qmv_int8`. `OCAK_MMQ=0|1` overrides this.
pub(crate) fn use_mmq_prefill(vendor_id: u32, integrated: bool, int8_dot: bool) -> bool {
    if let Ok(v) = std::env::var("OCAK_MMQ") {
        return v != "0";
    }
    use_mmq_prefill_default(vendor_id, integrated, int8_dot)
}

fn use_mmq_prefill_default(vendor_id: u32, integrated: bool, int8_dot: bool) -> bool {
    vendor_id != 0x1002 || !integrated || int8_dot
}

/// Whether the int8 matvec for 2 to 8 tokens takes 4 rows per subgroup (`qmv_q8r.comp`), which reads the activations a
/// quarter as often. RX 6700 XT, Q4_K, 5120 x 17408: 4 tokens 169 -> 147 us, 8 tokens 230 -> 177 us. It needs some 110
/// registers per lane, far more than Intel has at 32 lanes, and is untested on NVIDIA, so only AMD GPUs with an int8 dot
/// product use it unless `OCAK_QMV_ROWS` = 0 or 1 says otherwise.
pub(crate) fn row_tiles(vendor_id: u32, int8_dot: bool) -> bool {
    match std::env::var("OCAK_QMV_ROWS") {
        Ok(v) => v != "0",
        Err(_) => vendor_id == 0x1002 && int8_dot,
    }
}

/// Smallest batch that uses the tiled prefill matmul (env `OCAK_QMMT_MIN`, default 9 = `qmv_q8` `MAXB + 1`).
pub(crate) fn qmmt_min_batch(vendor_id: u32, integrated: bool) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("OCAK_QMMT_MIN").ok().and_then(|s| s.parse().ok()))
        .unwrap_or_else(|| qmmt_default(vendor_id, integrated, qmm_any_width(vendor_id, integrated)))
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
        let pin = |vendor, name| super::pin_dense_matmuls(vendor, super::is_rdna3_plus(vendor, name));
        assert!(pin(0x1002, "AMD Radeon RX 6700 XT (RADV NAVI22)"));
        assert!(pin(0x1002, "AMD Radeon RX 5700 (RADV NAVI10)"));
        assert!(!pin(0x1002, "AMD Radeon RX 7600 (RADV NAVI33)"));
        assert!(!pin(0x1002, "AMD Radeon Graphics (RADV GFX1102)"));
        assert!(!pin(0x10de, "NVIDIA GeForce RTX 4090"));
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
    fn splitk_target_scales_down_on_amd_apus() {
        assert!(super::qmm_splitk_target(64, true) < super::qmm_splitk_target(64, false));
        assert!(super::qmm_splitk_target(256, true) < super::qmm_splitk_target(256, false));
    }

    #[test]
    fn mmq_prefill_disabled_only_on_amd_apus_without_int8_dot() {
        assert!(!super::use_mmq_prefill_default(0x1002, true, false));
        assert!(super::use_mmq_prefill_default(0x1002, true, true));
        assert!(super::use_mmq_prefill_default(0x1002, false, false));
        assert!(super::use_mmq_prefill_default(0x8086, true, false));
        assert!(super::use_mmq_prefill_default(0x10de, false, true));
    }
}
