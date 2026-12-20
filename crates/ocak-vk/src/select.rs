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

/// Integer-dot decode matvec (qmv_q8.comp) unless OCAK_QMV_INT8=0.
pub(crate) fn qmv_int8_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QMV_INT8").map_or(true, |v| v != "0"))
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
/// Tokens per workgroup in mla_attn_prefill.comp (its TOKS).
pub(crate) const MLA_PREFILL_TOKS: u32 = 2;
/// Query tokens per workgroup in mla_mha_prefill.comp (its R).
pub(crate) const MLA_MHA_ROWS: u32 = 64;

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

/// Whether the dense prefill matmul for weight type `ty` should use the float tiled kernel instead of the
/// integer-dot one. Env `OCAK_QMM_FLOAT=Q8_0,Q6K` (or `all`) forces the float path for those formats;
/// `OCAK_QMM_INT8=0` forces it for every format. Empty/unset uses the integer-dot kernel.
pub(crate) fn qmm_use_float(ty: WType) -> bool {
    static V: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    let list = V.get_or_init(|| {
        let mut v = Vec::new();
        if std::env::var("OCAK_QMM_INT8").is_ok_and(|x| x == "0") {
            v.push("all".to_string());
        }
        if let Ok(s) = std::env::var("OCAK_QMM_FLOAT") {
            for part in s.split(',') {
                let p = part.trim().trim_end_matches('_').to_ascii_uppercase().replace('_', "");
                if !p.is_empty() {
                    v.push(p);
                }
            }
        }
        (!v.is_empty()).then_some(v)
    });
    let Some(list) = list else { return false };
    let name = format!("{ty:?}").to_ascii_uppercase().replace('_', "");
    list.iter().any(|p| p == "ALL" || *p == name)
}

/// Whether the grouped MoE prefill matmul should use the float tiled kernel (env `OCAK_QMMQG_FLOAT=1`).
pub(crate) fn qmmqg_use_float() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QMMQG_FLOAT").is_ok_and(|v| v == "1"))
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

/// Split-K target workgroup count for small-m tiled matmuls (env OCAK_QMM_SPLITK, default 160).
pub(crate) fn qmm_splitk_target(kblocks: u32) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("OCAK_QMM_SPLITK").ok().and_then(|s| s.parse().ok()));
    // Large-K down projections (k >= 4096) amortize sum_splits easily and avoid tail-wave stalls
    // on small-m (e.g. 2048-row) dense layers.
    env.unwrap_or(if kblocks >= 128 { 384 } else { 160 })
}

/// Whether to use the wider TN=16 (BN=256) dense int8 GEMM variant for non-`HAS_MIN` formats.
/// RDNA3/4 (larger VGPR file) gains 16–19% on IQ4_XS; RDNA2 (RX 6700 XT) spills VGPRs (-26..-45%),
/// so default to TN=16 only on AMD RDNA3+ GPUs (overrideable with `OCAK_QMM_TN16=0|1`).
pub(crate) fn use_qmm_tn16(vendor_id: u32, device_name: &str) -> bool {
    if let Ok(v) = std::env::var("OCAK_QMM_TN16") {
        return v != "0";
    }
    if vendor_id != 0x1002 {
        return false;
    }
    let up = device_name.to_ascii_uppercase();
    [
        "RX 7", "RX 8", "RX 9", "W7", "W8", "W9", "RADEON 7", "RADEON 8", "780M", "760M", "880M", "890M", "8050S", "8060S", "GFX11",
        "GFX12",
    ]
    .iter()
    .any(|p| up.contains(p))
}

/// Smallest batch that uses the tiled prefill matmul (env `OCAK_QMMT_MIN`, default 32).
pub(crate) fn qmmt_min_batch() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QMMT_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(32))
}
