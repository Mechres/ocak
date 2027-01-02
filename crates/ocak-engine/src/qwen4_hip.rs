//! Native AMD HIP executor for `qwen4exp` (Qwen4-35B-A3B): dense weights (attention, DeltaNet, hyper-connections,
//! shared experts, router, indexer, output head) live in VRAM with a host-mapped GTT fallback, while the 14 GB PLE
//! table, all routed experts and the token embedding stay host-resident and run on the CPU. The HIP side does every
//! dense matvec and the elementwise kernels, including the PLE projections/gate/conv on the device; the n-gram table
//! gather remains on the host, mirroring the `Qwen4Exec` reference maths.
use crate::exec::{EngineError, Executor, Out};
use crate::hip_exec::hip_wtype;
use crate::qwen4_exec::{main_layers, Hc, Mat, Mixer, State};
use ocak_cpu::{gemv, ops};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use ocak_hip::blas::{tuned_f16_solution, BlasOps, RocBlasGemm, ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE};
use ocak_hip::{
    audit, HipBuffer, HipContext, HipDenseOps, HipError, HipEvent, HipGraphExec, HipHybridOps, HipIqKernels, HipKernels, HipMoeOps,
    HipQwen4Ops, HipStream, HipWType,
};
use rayon::prelude::*;
use std::sync::Arc;

/// Default max rows per batched prefill pass (dense qmm scratch is sized for this).
/// `OCAK_QWEN4_BATCH_MAX` overrides it at load time (`env_batch_max`); larger chunks cut the number
/// of full expert-weight passes over GTT at the cost of proportionally larger batch scratch.
/// 1024 (was 512): same output bit for bit; on an RX 6700 XT +18.7% IQ3 512/128 prefill with decode
/// unchanged, and IQ4 keeps its 13/40 VRAM placement.
const BATCH_MAX: usize = 1024;

/// `BATCH_MAX` override for batched prefill chunks: `OCAK_QWEN4_BATCH_MAX=N` with `64 <= N <= 2048`;
/// anything else warns and keeps the default.
fn env_batch_max() -> usize {
    match std::env::var("OCAK_QWEN4_BATCH_MAX") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if (64..=2048).contains(&n) => n,
            _ => {
                eprintln!("ocak: qwen4exp HIP OCAK_QWEN4_BATCH_MAX={v:?} invalid (expected 64..=2048); using {BATCH_MAX}");
                BATCH_MAX
            }
        },
        Err(_) => BATCH_MAX,
    }
}
/// Sparse prefill attention tokens per block-split launch (scratch sized for this many tokens).
const SPARSE_ATTN_SPLIT_TILE: usize = 64;
/// Per-token stride of the expert-cache miss lists (>= (1 + 2 * MAX_IDS) * 4).
const CACHE_MISS_STRIDE: usize = 512;
/// Keep Split-K selection at the historical 256-token chunk's geometry so larger prefill chunks
/// preserve the exact per-token arithmetic of the 256-token goldens.
const PREFILL_SPLIT_GY_CAP: u32 = 2;
const FP16_WINS: &[(u8, u32, u32, u32)] = &[
    (0, 256, 8192, 64),
    (0, 256, 8192, 128),
    (0, 256, 8192, 256),
    (0, 256, 8192, 512),
    (0, 256, 8192, 1024),
    (0, 256, 8192, 2048),
    (0, 512, 2048, 64),
    (0, 512, 2048, 128),
    (0, 512, 2048, 256),
    (0, 512, 2048, 512),
    (0, 512, 2048, 1024),
    (0, 512, 2048, 2048),
    (0, 2048, 128, 64),
    (0, 2048, 128, 128),
    (0, 2048, 128, 256),
    (0, 2048, 128, 512),
    (0, 2048, 256, 64),
    (0, 2048, 256, 128),
    (0, 2048, 256, 256),
    (0, 2048, 256, 512),
    (0, 2048, 512, 64),
    (0, 2048, 512, 128),
    (0, 2048, 512, 256),
    (0, 2048, 512, 512),
    (0, 2048, 512, 2048),
    (0, 2048, 2048, 64),
    (0, 2048, 2048, 128),
    (0, 2048, 2048, 256),
    (0, 2048, 2048, 512),
    (0, 2048, 4096, 64),
    (0, 2048, 4096, 128),
    (0, 2048, 4096, 256),
    (0, 2048, 4096, 512),
    (0, 2048, 4096, 1024),
    (0, 2048, 4096, 2048),
    (0, 2048, 8192, 64),
    (0, 2048, 8192, 128),
    (0, 2048, 8192, 256),
    (0, 2048, 8192, 512),
    (0, 4096, 2048, 64),
    (0, 4096, 2048, 128),
    (0, 4096, 2048, 256),
    (0, 4096, 2048, 512),
    (0, 4096, 2048, 1024),
    (0, 4096, 2048, 2048),
    (0, 8192, 256, 64),
    (0, 8192, 256, 128),
    (0, 8192, 256, 256),
    (0, 8192, 256, 512),
    (0, 8192, 256, 1024),
    (0, 8192, 256, 2048),
    (1, 256, 8192, 64),
    (1, 256, 8192, 128),
    (1, 256, 8192, 256),
    (1, 256, 8192, 512),
    (1, 256, 8192, 1024),
    (1, 256, 8192, 2048),
    (1, 512, 2048, 64),
    (1, 512, 2048, 128),
    (1, 512, 2048, 256),
    (1, 512, 2048, 512),
    (1, 512, 2048, 1024),
    (1, 512, 2048, 2048),
    (1, 2048, 128, 64),
    (1, 2048, 128, 128),
    (1, 2048, 128, 256),
    (1, 2048, 128, 512),
    (1, 2048, 256, 64),
    (1, 2048, 256, 128),
    (1, 2048, 256, 256),
    (1, 2048, 256, 512),
    (1, 2048, 512, 64),
    (1, 2048, 512, 128),
    (1, 2048, 512, 256),
    (1, 2048, 512, 512),
    (1, 2048, 512, 2048),
    (1, 2048, 2048, 64),
    (1, 2048, 2048, 128),
    (1, 2048, 2048, 256),
    (1, 2048, 2048, 512),
    (1, 2048, 4096, 64),
    (1, 2048, 4096, 128),
    (1, 2048, 4096, 256),
    (1, 2048, 4096, 512),
    (1, 2048, 4096, 1024),
    (1, 2048, 4096, 2048),
    (1, 2048, 8192, 64),
    (1, 2048, 8192, 128),
    (1, 2048, 8192, 256),
    (1, 2048, 8192, 512),
    (1, 4096, 2048, 64),
    (1, 4096, 2048, 128),
    (1, 4096, 2048, 256),
    (1, 4096, 2048, 512),
    (1, 4096, 2048, 1024),
    (1, 4096, 2048, 2048),
    (1, 8192, 256, 64),
    (1, 8192, 256, 128),
    (1, 8192, 256, 256),
    (1, 8192, 256, 512),
    (1, 8192, 256, 1024),
    (2, 256, 8192, 64),
    (2, 256, 8192, 128),
    (2, 256, 8192, 256),
    (2, 256, 8192, 512),
    (2, 256, 8192, 1024),
    (2, 256, 8192, 2048),
    (2, 512, 2048, 64),
    (2, 512, 2048, 128),
    (2, 512, 2048, 256),
    (2, 512, 2048, 512),
    (2, 512, 2048, 1024),
    (2, 512, 2048, 2048),
    (2, 2048, 128, 64),
    (2, 2048, 128, 128),
    (2, 2048, 128, 256),
    (2, 2048, 128, 512),
    (2, 2048, 256, 64),
    (2, 2048, 256, 128),
    (2, 2048, 256, 256),
    (2, 2048, 256, 512),
    (2, 2048, 512, 64),
    (2, 2048, 512, 128),
    (2, 2048, 512, 256),
    (2, 2048, 512, 512),
    (2, 2048, 512, 2048),
    (2, 2048, 2048, 64),
    (2, 2048, 2048, 128),
    (2, 2048, 2048, 256),
    (2, 2048, 2048, 512),
    (2, 2048, 4096, 64),
    (2, 2048, 4096, 128),
    (2, 2048, 4096, 256),
    (2, 2048, 4096, 512),
    (2, 2048, 4096, 1024),
    (2, 2048, 4096, 2048),
    (2, 2048, 8192, 64),
    (2, 2048, 8192, 128),
    (2, 2048, 8192, 256),
    (2, 2048, 8192, 512),
    (2, 4096, 2048, 64),
    (2, 4096, 2048, 128),
    (2, 4096, 2048, 256),
    (2, 4096, 2048, 512),
    (2, 4096, 2048, 1024),
    (2, 4096, 2048, 2048),
    (2, 8192, 256, 64),
    (2, 8192, 256, 128),
    (2, 8192, 256, 256),
    (2, 8192, 256, 512),
    (2, 8192, 256, 1024),
    (2, 8192, 256, 2048),
];

const FP32_WINS: &[(u8, u32, u32, u32)] = &[
    (0, 256, 8192, 64),
    (0, 256, 8192, 1024),
    (0, 256, 8192, 2048),
    (0, 512, 2048, 64),
    (0, 512, 2048, 128),
    (0, 512, 2048, 256),
    (0, 512, 2048, 512),
    (0, 512, 2048, 1024),
    (0, 512, 2048, 2048),
    (0, 2048, 512, 64),
    (0, 2048, 512, 128),
    (0, 2048, 512, 256),
    (0, 2048, 512, 512),
    (0, 2048, 512, 1024),
    (0, 2048, 512, 2048),
    (0, 2048, 4096, 64),
    (0, 2048, 4096, 128),
    (0, 2048, 4096, 256),
    (0, 2048, 4096, 512),
    (0, 2048, 4096, 1024),
    (0, 2048, 4096, 2048),
    (0, 4096, 2048, 64),
    (0, 4096, 2048, 128),
    (0, 4096, 2048, 256),
    (0, 4096, 2048, 512),
    (0, 4096, 2048, 1024),
    (0, 4096, 2048, 2048),
    (0, 8192, 256, 256),
    (0, 8192, 256, 512),
    (0, 8192, 256, 1024),
    (0, 8192, 256, 2048),
    (1, 256, 8192, 1024),
    (1, 256, 8192, 2048),
    (1, 512, 2048, 64),
    (1, 512, 2048, 128),
    (1, 512, 2048, 256),
    (1, 512, 2048, 512),
    (1, 512, 2048, 1024),
    (1, 512, 2048, 2048),
    (1, 2048, 512, 64),
    (1, 2048, 512, 128),
    (1, 2048, 512, 256),
    (1, 2048, 512, 512),
    (1, 2048, 512, 1024),
    (1, 2048, 512, 2048),
    (1, 2048, 4096, 64),
    (1, 2048, 4096, 128),
    (1, 2048, 4096, 256),
    (1, 2048, 4096, 512),
    (1, 2048, 4096, 1024),
    (1, 2048, 4096, 2048),
    (1, 4096, 2048, 64),
    (1, 4096, 2048, 128),
    (1, 4096, 2048, 256),
    (1, 4096, 2048, 512),
    (1, 4096, 2048, 1024),
    (1, 4096, 2048, 2048),
    (1, 8192, 256, 256),
    (1, 8192, 256, 512),
    (1, 8192, 256, 1024),
    (1, 8192, 256, 2048),
    (2, 256, 8192, 1024),
    (2, 256, 8192, 2048),
    (2, 512, 2048, 64),
    (2, 512, 2048, 128),
    (2, 512, 2048, 256),
    (2, 512, 2048, 512),
    (2, 512, 2048, 1024),
    (2, 512, 2048, 2048),
    (2, 2048, 512, 128),
    (2, 2048, 512, 256),
    (2, 2048, 512, 512),
    (2, 2048, 512, 1024),
    (2, 2048, 512, 2048),
    (2, 2048, 4096, 64),
    (2, 2048, 4096, 128),
    (2, 2048, 4096, 256),
    (2, 2048, 4096, 512),
    (2, 2048, 4096, 1024),
    (2, 2048, 4096, 2048),
    (2, 4096, 2048, 64),
    (2, 4096, 2048, 128),
    (2, 4096, 2048, 256),
    (2, 4096, 2048, 512),
    (2, 4096, 2048, 1024),
    (2, 4096, 2048, 2048),
    (2, 8192, 256, 256),
    (2, 8192, 256, 512),
    (2, 8192, 256, 1024),
    (2, 8192, 256, 2048),
];
const BLAS_BUCKETS: [u32; 6] = [64, 128, 256, 512, 1024, 2048];

/// Nearest measured batch bucket for the opt-in BLAS tables (n >= 64 is checked by the caller).
fn blas_bucket(n: usize) -> u32 {
    let n = n.clamp(BLAS_BUCKETS[0] as usize, BLAS_BUCKETS[BLAS_BUCKETS.len() - 1] as usize) as u32;
    *BLAS_BUCKETS.iter().min_by_key(|&&b| b.abs_diff(n)).unwrap()
}

fn win_in(table: &[(u8, u32, u32, u32)], ty: u8, k: u32, m: u32, n: u32) -> bool {
    table.iter().any(|&(t, kk, mm, nn)| t == ty && kk == k && mm == m && nn == n)
}
/// Base device KV capacity (default initial allocation and shrink target). Grows on demand up to max_ctx.
const DEV_KV_BASE: usize = 5120;
/// Q8 device KV block: 32 values -> 8 int8 data words + one f32 scale word.
const KV_Q8_WORDS_PER_BLOCK: usize = 9;

/// True when the Qwen4 device KV cache uses packed 9-word Q8 blocks. Default: auto, Q8 when
/// `max_ctx > idx_top_k` (long-context configurations); `OCAK_QWEN4_KV_Q8=0` forces f32 and
/// `OCAK_QWEN4_KV_Q8=1` forces Q8.
fn kv_q8_enabled(max_ctx: usize, idx_top_k: usize) -> bool {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| match std::env::var("OCAK_QWEN4_KV_Q8").ok().as_deref() {
        Some("0") | Some("false") | Some("FALSE") => Some(false),
        Some("1") | Some("true") | Some("TRUE") => Some(true),
        _ => None,
    });
    match env {
        Some(v) => v,
        None => max_ctx > idx_top_k,
    }
}

fn kv_q8_row_words(row_vals: usize) -> usize {
    (row_vals / 32) * KV_Q8_WORDS_PER_BLOCK
}

fn kv_q8_buffer_bytes(kv_cap: usize, row_vals: usize) -> usize {
    kv_cap * kv_q8_row_words(row_vals) * 4
}

/// Parse `OCAK_QWEN4_KV_BASE` (default `DEV_KV_BASE`), clamped to `max_ctx`; `0` disables device KV.
fn kv_base_cap(max_ctx: usize) -> usize {
    let base = std::env::var("OCAK_QWEN4_KV_BASE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEV_KV_BASE);
    if base == 0 {
        0
    } else {
        base.min(max_ctx)
    }
}

fn kv_tier_for(base: usize, max_ctx: usize, need: usize) -> usize {
    if need >= max_ctx {
        return max_ctx;
    }
    let mut c = base.max(1);
    while c < need {
        c = c.saturating_mul(2);
    }
    c.min(max_ctx)
}

fn kv_grow_enabled() -> bool {
    !matches!(
        std::env::var("OCAK_QWEN4_KV_GROW").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE")
    )
}

fn kv_shrink_enabled() -> bool {
    !matches!(
        std::env::var("OCAK_QWEN4_SHRINK").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE")
    )
}

fn kv_reserve_mb() -> usize {
    std::env::var("OCAK_QWEN4_KV_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512)
}

/// Opt-in rocBLAS dense prefill path (`OCAK_HIP_PREFILL_BLAS=1`). Off by default because it
/// changes floating-point reduction order vs the custom HIP qmm kernels.
fn prefill_blas_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("OCAK_HIP_PREFILL_BLAS").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        )
    })
}

fn idle_grace_ms_env() -> u64 {
    std::env::var("OCAK_QWEN4_IDLE_SHRINK_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(30000)
}

/// Host dequantizer for the device Q8 KV block layout (used for host fallback past `kv_cap`).
fn dequant_kv_q8_row(words: &[u32], row_vals: usize, out: &mut [f32]) {
    let blocks = row_vals / 32;
    for b in 0..blocks {
        let base = b * KV_Q8_WORDS_PER_BLOCK;
        let d = f32::from_bits(words[base + 8]);
        for w in 0..8 {
            let word = words[base + w];
            for k in 0..4 {
                let q = ((word >> (8 * k)) & 0xFF) as u8 as i8;
                out[b * 32 + w * 4 + k] = q as f32 * d;
            }
        }
    }
}

fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::Unsupported(msg.into())
}

fn be(e: HipError) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// Host-phase timings under `HIP_AUDIT=1`: the kernel profile only covers GPU time, this shows where the
/// wall clock of the executor goes (host elementwise work, attention/DeltaNet loops, round-trips).
/// Printed at exit. `ffn` contains the nested `experts_gpu`/`experts_cpu` counters.
mod phase {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const EMBED: usize = 0;
    pub const PLE: usize = 1;
    pub const HC: usize = 2;
    pub const ATTN: usize = 3;
    pub const GDN: usize = 4;
    pub const FFN: usize = 5;
    pub const EXPERTS_GPU: usize = 6;
    pub const EXPERTS_CPU: usize = 7;
    pub const HEAD: usize = 8;
    const NAMES: [&str; 9] = [
        "embed",
        "ple",
        "hc_mix",
        "attention",
        "deltanet",
        "ffn (dense+experts)",
        "  experts_gpu",
        "  experts_cpu",
        "lm_head",
    ];

    struct Stats {
        nanos: [AtomicU64; NAMES.len()],
        calls: [AtomicU64; NAMES.len()],
    }

    fn stats() -> &'static Stats {
        static S: OnceLock<Stats> = OnceLock::new();
        S.get_or_init(|| {
            unsafe extern "C" {
                fn atexit(cb: extern "C" fn()) -> i32;
            }
            extern "C" fn rep() {
                report();
            }
            unsafe {
                atexit(rep);
            }
            Stats {
                nanos: Default::default(),
                calls: Default::default(),
            }
        })
    }

    /// Times one scope into phase `idx` (no-op unless HIP_AUDIT is on).
    pub struct Guard {
        idx: usize,
        t0: Option<Instant>,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(t0) = self.t0 {
                let s = stats();
                s.nanos[self.idx].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                s.calls[self.idx].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn begin(idx: usize) -> Guard {
        Guard {
            idx,
            t0: super::audit::enabled().then(Instant::now),
        }
    }

    fn report() {
        if !super::audit::enabled() {
            return;
        }
        let s = stats();
        let total: f64 = (0..NAMES.len())
            .filter(|&i| !matches!(i, EXPERTS_GPU | EXPERTS_CPU))
            .map(|i| s.nanos[i].load(Ordering::Relaxed) as f64)
            .sum();
        if total == 0.0 {
            return;
        }
        eprintln!("[hip-phase] host-side wall clock (nested counters indented):");
        for (i, name) in NAMES.iter().enumerate() {
            let ms = s.nanos[i].load(Ordering::Relaxed) as f64 / 1e6;
            if ms == 0.0 {
                continue;
            }
            eprintln!(
                "[hip-phase] {:>10.1} ms {:>8} calls  {name}",
                ms,
                s.calls[i].load(Ordering::Relaxed)
            );
        }
        eprintln!("[hip-phase] {:>10.1} ms total (expert counters excluded)", total / 1e6);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Serial matvec (one thread): used inside already-parallel sections (per expert, per head).
fn gemv_serial(ty: ocak_gguf::quant::GgmlType, w: &[u8], x: &[f32], y: &mut [f32], k: usize, m: usize) {
    gemv::gemm_serial(ty, w, x, y, k, m, 1);
}

/// Default budget for routed experts pinned in host-mapped GTT memory: free GTT (if amdgpu telemetry is
/// available), capped so ~6 GiB of RAM stay free for the PLE shard's page cache, the process and host KV.
fn default_gtt_budget() -> usize {
    let gtt_free = crate::amd_gpu_in_use(crate::BackendKind::Hip)
        .map(|d| d.telemetry())
        .map(|t| t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes))
        .unwrap_or(0);
    let by_ram = ocak_sysfs::amdgpu::host_memory().available_bytes.saturating_sub(6 << 30) as usize;
    if gtt_free > 0 {
        (gtt_free as usize).min(by_ram)
    } else {
        (2usize << 30).min(by_ram)
    }
}

/// True when the VRAM-resident residual pipeline is enabled. It is the default; `OCAK_QWEN4_RES_DEV=0`
/// (or `false`) falls back to the host-residual path, e.g. for A/B measurements or if experts are all
/// on the CPU (the device path needs the MoE kernels).
fn res_dev_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_RES_DEV").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the device-resident batched prefill path is enabled (`OCAK_QWEN4_BATCH_DEV=0` or
/// `false` falls back to the host-orchestrated `run_batch`).
fn batch_dev_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_BATCH_DEV").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// Debug bisect for the res_dev path: bit 1 forces host attention, 2 host GDN, 4 host FFN
/// (`OCAK_QWEN4_RES_DEV_HOST`). The HC kernels stay on device regardless.
fn res_dev_host_mask() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_QWEN4_RES_DEV_HOST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// True when hipGraph replay of layers 2.. + head mixer is allowed (`OCAK_QWEN4_HIP_GRAPH=0` disables it).
fn hip_graph_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_HIP_GRAPH").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the MTP head's routed experts are placed in pinned GTT instead of running on the CPU
/// (`OCAK_QWEN4_MTP_EXPERTS=0` disables it).
fn mtp_experts_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_MTP_EXPERTS").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when per-kernel eager profiling is requested (`OCAK_HIP_PROFILE=1` plus
/// `OCAK_HIP_PROFILE_KERNELS=1`). Plain `OCAK_HIP_PROFILE=1` is capture-safe and reports whole graph
/// launches as `hipGraph`; only the eager kernel breakdown disables graph capture.
fn hip_profile_kernels_only() -> bool {
    std::env::var_os("OCAK_HIP_PROFILE").is_some() && std::env::var_os("OCAK_HIP_PROFILE_KERNELS").is_some()
}

/// Profiling aid: keep the batched verify path (same kernels as the captured verify graph) while
/// graph capture is off for per-kernel profiling. Without this the verify profile falls back to the
/// per-token step path and does not match production decode.
fn profile_batch_enabled() -> bool {
    std::env::var("OCAK_HIP_PROFILE_BATCH").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// True when adjacent decode kernels may be fused into one launch (`hc_ffn_combine_norm_q8` for the FFN
/// epilogue+norm, `moe_topk_swiglu_q8` for top-k+shared SwiGLU). `OCAK_QWEN4_DECODE_FUSE=0` runs the exact
/// unfused sequence instead.
fn decode_fuse_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_DECODE_FUSE").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when small-K Q8_0/Q6_K decode matvecs use the subwarp-specialized kernels (`OCAK_QWEN4_QMV_SW=0`
/// falls back to the generic `qmv1_q8_0`).
fn qmv_subwarp_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_QMV_SW").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the 2..5-token verify chunk runs as one batched device graph (`OCAK_QWEN4_VERIFY_BATCH=0`
/// falls back to the per-token sequential verify graph).
fn verify_batch_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_VERIFY_BATCH").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the MTP draft block may use the device path (its own KV/indexer buffers and a cached draft
/// graph). `OCAK_QWEN4_MTP_DEV=0` forces the host-orchestrated draft path.
fn mtp_dev_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_MTP_DEV").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the chunkwise WY GDN prefill kernel is forced (`OCAK_QWEN4_GDN_CHUNK=1`). Default off:
/// the batched step kernel is ~2x faster on long prefill (IQ3 6.2k: 291 vs 600 ms; wall 5.49 vs
/// 5.86 s) and still ahead on 512/128 (1136 vs 1094 tok/s); both agree within the tolerance test
/// `hip_deltanet_chunk_matches_step` and the parity gate, and `OCAK_QWEN4_GDN_CHUNK=1` restores the
/// WY chunkwise path.
fn gdn_chunk_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("OCAK_QWEN4_GDN_CHUNK").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        )
    })
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

/// Overlap cache fills with the shared-expert branch and gate/up matvecs (default on; A/B switch).
fn cache_overlap_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        !matches!(
            std::env::var("OCAK_QWEN4_CACHE_OVERLAP").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Default MTP expert-cache slots (matching the Vulkan default); `OCAK_QWEN4_MTP_CACHE` overrides.
fn mtp_cache_slots() -> usize {
    std::env::var("OCAK_QWEN4_MTP_CACHE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(48)
        .min(128)
}

/// Per-expert byte slices (gate, up, down) of the MTP block's routed experts, for cache sizing.
fn mtp_cache_slices(mg: &GgufFile, n_layers: usize) -> Option<[u64; 3]> {
    let il = mg.arch_u64("block_count")? as usize - 1;
    if mg.arch_u64("nextn_predict_layers") != Some(1) || il != n_layers {
        return None;
    }
    let p = format!("blk.{il}");
    let slice = |name: &str| -> Option<u64> {
        let ti = mg.tensor(&format!("{p}.{name}"))?;
        let ty = hip_wtype(ti.ty).ok()?;
        let k = ti.ne[0] as u32;
        let rows = ti.ne[1] as u32;
        Some(ty.row_bytes(k) as u64 * rows as u64)
    };
    Some([
        slice("ffn_gate_exps.weight")?,
        slice("ffn_up_exps.weight")?,
        slice("ffn_down_exps.weight")?,
    ])
}

/// VRAM reserved for the MTP expert cache, carved from the existing expert-cache budget.
fn mtp_cache_reserve(g: &GgufFile, n_layers: usize, n_used: usize) -> usize {
    let slots = mtp_cache_slots();
    if !mtp_experts_enabled() || slots < 8 || slots < n_used {
        return 0;
    }
    let Some(path) = find_mtp_file(g) else {
        return 0;
    };
    let slices = if path == g.path {
        mtp_cache_slices(g, n_layers)
    } else {
        GgufFile::open(&path).ok().and_then(|mg| mtp_cache_slices(&mg, n_layers))
    };
    match slices {
        Some(s) => {
            let bytes = slots as u64 * s.iter().sum::<u64>() + 4096;
            bytes.try_into().unwrap_or(0)
        }
        None => 0,
    }
}

/// The MTP GGUF belonging to `g`: `OCAK_MTP_FROM`, the embedded block, or `mtp-<file name>` next to it.
fn find_mtp_file(g: &GgufFile) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("OCAK_MTP_FROM") {
        return Some(p.into());
    }
    if crate::qwen4_exec::has_embedded_mtp(g) {
        return Some(g.path.clone());
    }
    [Some(g.path.clone()), std::fs::canonicalize(&g.path).ok()]
        .into_iter()
        .flatten()
        .find_map(|path| {
            let name = path.file_name()?.to_str()?;
            let p = path.with_file_name(format!("mtp-{name}"));
            p.is_file().then_some(p)
        })
}

/// Host-side matvec through the CPU gemv (auto-Q8), for host-resident matrices (PLE projections, experts, head).
fn hmv(g: &GgufFile, m: &Mat, x: &[f32], y: &mut [f32]) {
    let k = m.info.ne[0] as usize;
    let rows = m.info.ne[1] as usize;
    gemv::gemv(m.info.ty, g.tensor_data(&m.info), x, y, k, rows);
}

/// A weight matrix uploaded to VRAM (or GTT when VRAM is full), consumed by `qmv`/`qmm`.
struct HipMat {
    buf: HipBuffer,
    ty: HipWType,
    k: u32,
    m: u32,
}

fn upload_mat(ctx: &Arc<HipContext>, g: &GgufFile, ti: &TensorInfo) -> Result<HipMat, EngineError> {
    let ty = hip_wtype(ti.ty)?;
    let k = ti.ne[0] as u32;
    let m = ti.ne[1].max(1) as u32;
    let raw = g.tensor_data(ti);
    let buf = match ctx.buffer_from_slice(raw) {
        Ok(b) => {
            audit::record_tensor(&ti.ty.name(), "vram", raw.len() as u64);
            b
        }
        Err(_) => {
            audit::note_dispatch(format!("{} ({}) dense: VRAM full, using host-mapped GTT", ti.name, ti.ty.name()));
            let b = ctx.host_mapped_buffer_from_slice(raw).map_err(be)?;
            audit::record_tensor(&ti.ty.name(), "gtt", raw.len() as u64);
            b
        }
    };
    Ok(HipMat { buf, ty, k, m })
}

/// Copy of the reference `PleHash` (private there): the n-gram table addressing.
#[derive(Clone)]
struct PleHash {
    ngram: usize,
    per_gram: usize,
    conv_kernel: usize,
    eos: u32,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab: Vec<u64>,
}

fn ple_rows_for(h: &PleHash, toks: &[u32], pos: usize) -> Vec<usize> {
    let mut ctx = vec![0u64; h.ngram];
    ctx[0] = toks[pos] as u64;
    let mut cut = false;
    for s in 1..h.ngram {
        let t = if cut || pos < s { None } else { Some(toks[pos - s]) };
        cut = cut || t.is_none() || t == Some(h.eos);
        ctx[s] = if cut { h.eos as u64 } else { t.unwrap() as u64 };
    }
    let mut rows = Vec::with_capacity((h.ngram - 1) * h.per_gram);
    for n in 2..=h.ngram {
        let mut mixed = ctx[0].wrapping_mul(h.multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(h.multipliers[j]);
        }
        let base = (n - 2) * h.per_gram;
        for gi in 0..h.per_gram {
            let hi = base + gi;
            rows.push((mixed % h.vocab[hi] + h.offsets[hi]) as usize);
        }
    }
    rows
}

/// Fault the mmap pages for the PLE table rows of tokens `start..start+n` into the page cache.
fn prefetch_ple_pages(g: &GgufFile, h: &PleHash, info: &TensorInfo, toks: &[u32], start: usize, n: usize) {
    let rows_per = (h.ngram - 1) * h.per_gram;
    let mut rows = Vec::with_capacity(n * rows_per);
    for i in 0..n {
        rows.extend(ple_rows_for(h, toks, start + i));
    }
    let rb = info.ty.row_bytes(info.ne[0] as usize).unwrap_or(0);
    if rb == 0 {
        return;
    }
    let data = g.tensor_data(info);
    let len = data.len();
    rows.par_iter().for_each(|&row| {
        let off = row.saturating_mul(rb);
        if off < len {
            unsafe {
                let p = data.as_ptr().add(off);
                std::ptr::read_volatile(p);
                if rb > 1 {
                    std::ptr::read_volatile(p.add(rb - 1));
                }
            }
        }
    });
}

/// Spawn a background prefetch of the PLE table pages for every chunk after the first, while
/// the first chunk runs on the GPU: the random mmap rows dominate PLE host time, and later
/// gathers then hit the page cache.
fn spawn_ple_prefetch(ex: &Qwen4HipExec, tokens: &[u32], pos0: usize) -> Option<std::thread::JoinHandle<()>> {
    let on = !std::env::var("OCAK_PLE_PREFETCH").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
    if !on || tokens.len() <= ex.batch_max || pos0 > ex.st.toks.len() {
        return None;
    }
    let hash = ex.ple_hash.as_ref()?;
    let table = ex.ple_table.as_ref()?;
    let g = Arc::clone(&ex.g);
    let hash = hash.clone();
    let info = table.info.clone();
    let mut hist = Vec::with_capacity(pos0 + tokens.len());
    hist.extend_from_slice(&ex.st.toks[..pos0]);
    hist.extend_from_slice(tokens);
    let start = pos0 + ex.batch_max;
    let end = pos0 + tokens.len();
    Some(std::thread::spawn(move || {
        prefetch_ple_pages(&g, &hash, &info, &hist, start, end - start);
    }))
}

/// One hyper-connection mixer's weights on the HIP side. The norm is host-resident (elementwise); the
/// low-rank down projection (with its inject tail), silu and up projection run on the GPU.
struct HipHc {
    norm_host: Vec<f32>,
    /// `norm_host` in VRAM (the res_dev path normalizes on device).
    norm_dev: HipBuffer,
    /// Layer mixers: `down_inject` (k=hc*n) with a trailing-hc inject tail. Head mixer: `down` (k=hc*rank), no inject.
    down_inject: Option<HipMat>,
    down: Option<HipMat>,
    up: HipMat,
}

fn upload_hc(g: &GgufFile, ctx: &Arc<HipContext>, pfx: &str, with_inject: bool) -> Result<HipHc, EngineError> {
    let ti = |n: String| -> Result<TensorInfo, EngineError> {
        g.tensor(&n)
            .cloned()
            .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {n}")))
    };
    let norm = {
        let t = ti(format!("{pfx}_norm.weight"))?;
        let v = g
            .try_tensor_to_f32(&t)
            .map_err(|e| unsupported(format!("qwen4exp: {pfx}_norm.weight: {e}")))?;
        audit::record_tensor(&t.ty.name(), "cpu", (v.len() * 4) as u64);
        v
    };
    let (down_inject, down) = if with_inject {
        (Some(upload_mat(ctx, g, &ti(format!("{pfx}_down_inject.weight"))?)?), None)
    } else {
        (None, Some(upload_mat(ctx, g, &ti(format!("{pfx}_down.weight"))?)?))
    };
    let up = upload_mat(ctx, g, &ti(format!("{pfx}_up.weight"))?)?;
    let norm_dev = ctx.buffer_from_slice(&norm).map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(HipHc {
        norm_host: norm,
        norm_dev,
        down_inject,
        down,
        up,
    })
}

/// Uploads a hyper-connection mixer whose weights were already parsed by `Qwen4Exec::load_mtp`.
fn upload_hc_from(g: &GgufFile, ctx: &Arc<HipContext>, h: &Hc) -> Result<HipHc, EngineError> {
    let up = |m: &Mat| upload_mat(ctx, g, &m.info);
    audit::record_tensor("F32", "cpu", (h.norm.len() * 4) as u64);
    let norm_dev = ctx.buffer_from_slice(&h.norm).map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(HipHc {
        norm_host: h.norm.clone(),
        norm_dev,
        down_inject: match &h.down_inject {
            Some(m) => Some(up(m)?),
            None => None,
        },
        down: match &h.down {
            Some(m) => Some(up(m)?),
            None => None,
        },
        up: up(&h.up)?,
    })
}

struct HipMixer {
    // Dense weights on the GPU; elementwise vectors host-resident.
    q: Option<HipMat>,
    k: Option<HipMat>,
    v: Option<HipMat>,
    o: Option<HipMat>,
    q_norm_host: Option<Vec<f32>>,
    k_norm_host: Option<Vec<f32>>,
    // Linear attention.
    qkvz: Option<HipMat>,
    beta_alpha: Option<HipMat>,
    ssm_out: Option<HipMat>,
    /// Gated DeltaNet device state, weights and scratch (linear-attention layers).
    gdn: Option<GdnDev>,
    // Indexer.
    idx_q: Option<HipMat>,
    idx_k: Option<HipMat>,
    idx_q_norm: Option<Vec<f32>>,
    idx_k_norm: Option<Vec<f32>>,
}

/// Device-resident GDN state for one linear-attention layer: the conv and SSM recurrent states (the
/// source of truth during inference; the host `State` fields are only verify snapshots) plus the small
/// weights and per-token scratch.
struct GdnDev {
    conv: HipBuffer,
    ssm: HipBuffer,
    conv_w: HipBuffer,
    dt_bias: HipBuffer,
    a: HipBuffer,
    norm_w: HipBuffer,
    qkv: HipBuffer,
    core: HipBuffer,
    normed: HipBuffer,
    /// conv input row (conv_ch) and the z gate (value_dim), plus the beta/alpha pair.
    inp: HipBuffer,
    z: HipBuffer,
    ba: HipBuffer,
}

struct HipFfn {
    router: Option<HipMat>,
    // Routed experts are computed on the CPU from the mmap, or from VRAM copies when they fit.
    gate_exps: Mat,
    up_exps: Mat,
    down_exps: Mat,
    gate_exps_gpu: Option<HipBuffer>,
    up_exps_gpu: Option<HipBuffer>,
    down_exps_gpu: Option<HipBuffer>,
    /// The three buffers above live in pinned host-mapped GTT memory (not VRAM).
    exps_gtt: bool,
    /// VRAM LRU cache of this layer's routed experts (GTT-resident layers, decode path).
    cache: Option<crate::expert_cache::HipExpertCache>,
    gate_sh: HipMat,
    up_sh: HipMat,
    down_sh: HipMat,
    gate_sh_inp: Vec<f32>,
    /// `gate_sh_inp` in VRAM for the device shared-expert scalar gate.
    gate_inp_dev: Option<HipBuffer>,
}

/// Scratch buffers for VRAM-resident routed experts (decode and batched prefill).
struct HipExScratch {
    gate: HipBuffer,
    up: HipBuffer,
    act: HipBuffer,
    down: HipBuffer,
    out: HipBuffer,
    qbuf: HipBuffer,
    qsc: HipBuffer,
    ids: HipBuffer,
    wts: HipBuffer,
    list: HipBuffer,
}

/// Device sparse-indexer caches of one full-attention layer (Stage 3E): raw keys per position and
/// pooled/normalized/roped keys per complete `kpool` block, plus the device norm weights.
struct IdxDev {
    raw: HipBuffer,
    pooled: HipBuffer,
    q_norm: HipBuffer,
    k_norm: HipBuffer,
}

/// Device attention state of one full-attention layer: f32 or Q8 KV cache plus the Q/K norm weights.
struct AttnDev {
    kvk: HipBuffer,
    kvv: HipBuffer,
    q_norm: HipBuffer,
    k_norm: HipBuffer,
    idx: Option<IdxDev>,
    /// `kvk`/`kvv` hold 9-word Q8 blocks (32 values each) instead of f32 rows.
    q8: bool,
}

fn ex_q8_type(ty: HipWType) -> bool {
    matches!(
        ty,
        HipWType::NVFP4
            | HipWType::IQ3XXS
            | HipWType::IQ3S
            | HipWType::IQ4XS
            | HipWType::IQ2XXS
            | HipWType::IQ2XS
            | HipWType::IQ2S
            | HipWType::IQ1M
            | HipWType::Q8_0
            | HipWType::Q6K
            | HipWType::Q4K
            | HipWType::Q5K
    )
}

struct HipLayer {
    hc_attn: HipHc,
    hc_ffn: HipHc,
    mixer: HipMixer,
    ffn: HipFfn,
    // PLE projections/norms/conv: host copies for the fallback path, device copies for the default
    // device path (the n-gram table gather itself stays host-side).
    ple_key: Option<Mat>,
    ple_value: Option<Mat>,
    ple_norm_key: Option<Vec<f32>>,
    ple_norm_query: Option<Vec<f32>>,
    ple_norm_conv: Option<Vec<f32>>,
    ple_conv: Option<Vec<f32>>,
    ple_key_dev: Option<HipMat>,
    ple_value_dev: Option<HipMat>,
    ple_norm_key_dev: Option<HipBuffer>,
    ple_norm_query_dev: Option<HipBuffer>,
    ple_norm_conv_dev: Option<HipBuffer>,
    ple_conv_dev: Option<HipBuffer>,
    /// Dilated-conv history `[(kern-1)*dil][ch]` on device, oldest first.
    ple_hist_dev: Option<HipBuffer>,
}

/// State of the MTP drafter's own full-attention / indexer caches (positions start at slot 0).
#[derive(Default)]
struct MtpState {
    kv_k: Vec<f32>,
    kv_v: Vec<f32>,
    idx_k: Vec<f32>,
    idx_p: Vec<f32>,
    rope_pos: Vec<[i32; 3]>,
}

struct MtpHip {
    g: Arc<GgufFile>,
    layer: HipLayer,
    eh_proj: HipMat,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head: HipHc,
    st: MtpState,
    /// Device-resident draft state (its own KV/indexer cache + cached draft graph), when supported.
    dev: Option<MtpDev>,
    /// 4-stream residual after the last draft block, for chained drafting (`h` None).
    last_res: Vec<f32>,
    /// Scratch for the draft head logits (keeps `self.logits` untouched).
    logits: Vec<f32>,
}

/// Device state of the MTP draft block: its own f32 KV/indexer caches and one cached draft graph.
struct MtpDev {
    ad: AttnDev,
    graph: Option<HipGraphExec>,
}

/// Host-side speculative-verify state: DeltaNet rollback snapshots and per-row outputs.
struct HipVer {
    /// Per linear layer and slot: conv state after token `slot`.
    conv_snaps: Vec<Vec<Vec<f32>>>,
    /// Per linear layer and slot: SSM state after token `slot`.
    ssm_snaps: Vec<Vec<Vec<f32>>>,
    /// PLE history after token `slot`.
    ple_snaps: Vec<Vec<Vec<f32>>>,
    start_pos: usize,
    bt: usize,
    vlogits: Vec<Vec<f32>>,
    vargmax: Vec<u32>,
    vrows: Vec<Vec<f32>>,
    /// Verify ran on the sequential device path (PLE history snapshots are D2D buffers).
    ple_dev: bool,
}

/// One staged copy of a GTT layer's routed experts (gate/up/down tensors) in VRAM.
struct HipStageSet {
    gate: HipBuffer,
    up: HipBuffer,
    down: HipBuffer,
}

/// Double-buffered GTT->VRAM staging for batched prefill (Stage 2B). The shared arena holds both
/// staging sets and (aliased with them) the per-GTT-layer decode cache slots. The copy stream fills
/// set `k` for `gtt_layers[k]` after the main stream records `free[k]` (once every matmul reading
/// set `k` is enqueued) and records `staged[k]` when the copy is done; the main stream waits
/// `staged[k]` before the next GTT layer reads the set. The caller invalidates each staged layer's
/// cache after its chunk completes, so the aliased slots are never read while stale.
struct HipPrefillStage {
    /// Parent allocation; the set/cache sub-buffer views share it via Arc so this only documents ownership.
    #[allow(dead_code)]
    arena: HipBuffer,
    sets: [HipStageSet; 2],
    copy_stream: HipStream,
    staged: [HipEvent; 2],
    free: [HipEvent; 2],
    gtt_layers: Vec<usize>,
    layer_bytes: Vec<(usize, usize, usize)>,
    pos_of_layer: Vec<Option<usize>>,
}

pub struct Qwen4HipExec {
    g: Arc<GgufFile>,
    ctx: Arc<HipContext>,
    stream: HipStream,
    /// Second stream for overlapping expert cache fills with shared-expert compute.
    cache_stream: HipStream,
    cache_fork: HipEvent,
    cache_gateup: HipEvent,
    cache_down: HipEvent,
    /// Per-token gate/up and down fill events for pipelined short-batch verify.
    kernels: HipKernels,
    iq_kernels: HipIqKernels,
    iq_tbl: HipBuffer,
    ops: HipDenseOps,
    hops: HipHybridOps,
    qops: HipQwen4Ops,
    /// Opt-in rocBLAS dense prefill path (`OCAK_HIP_PREFILL_BLAS=1`).
    blas: Option<(BlasOps, RocBlasGemm)>,
    /// Tuned FP16 solution table matches this GPU arch and rocBLAS build.
    blas_tuned: bool,
    /// Reusable f32 weight-conversion scratch for the opt-in BLAS prefill path.
    blas_scratch: std::cell::RefCell<Option<HipBuffer>>,
    /// Reusable F16 activation scratch for the opt-in FP16 BLAS prefill path.
    blas_act_f16: std::cell::RefCell<Option<HipBuffer>>,
    /// Reusable F16 output scratch for the opt-in FP16 BLAS prefill path.
    blas_out_f16: std::cell::RefCell<Option<HipBuffer>>,
    /// Reusable F16 weight scratch for the opt-in FP16 BLAS prefill path.
    blas_w_f16: std::cell::RefCell<Option<HipBuffer>>,
    layers: Vec<HipLayer>,
    tok_embd: Mat,
    output: Mat,
    /// `output.weight` in VRAM (None: the CPU gemv head). The GPU head downloads only the logits row.
    output_gpu: Option<HipMat>,
    logit_buf: HipBuffer,
    head: HipHc,
    ple_table: Option<Mat>,
    ple_hash: Option<PleHash>,
    st: State,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    n_embd: usize,
    hc: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    eps: f32,
    ssm_k_heads: usize,
    ssm_v_heads: usize,
    ssm_dim: usize,
    ssm_conv: usize,
    n_expert: usize,
    n_used: usize,
    n_ff_sh: usize,
    max_ctx: usize,
    /// Rows per batched prefill pass (`OCAK_QWEN4_BATCH_MAX`, default [`BATCH_MAX`]).
    batch_max: usize,
    idx_heads: usize,
    idx_dim: usize,
    idx_top_k: usize,
    kpool: usize,
    rope_delta: i64,
    rope_sections: [usize; 4],
    // Activation scratch: xn (hc*n), lo (down_out), gate (hc*n), x (n), plus silu targets.
    xn: HipBuffer,
    lo: HipBuffer,
    gate: HipBuffer,
    x: HipBuffer,
    xq: HipBuffer,
    xsc: HipBuffer,
    /// Separate activation buffers for the shared expert branch so it can overlap expert-cache fills.
    sh_x: HipBuffer,
    sh_xq: HipBuffer,
    sh_xsc: HipBuffer,
    // Device PLE scratch: emb (n_embd), key/keyn/qn/g/nrm (hc*n_embd), value (n_embd).
    ple_emb: HipBuffer,
    ple_key_buf: HipBuffer,
    ple_keyn_buf: HipBuffer,
    ple_qn_buf: HipBuffer,
    ple_val_buf: HipBuffer,
    ple_g_buf: HipBuffer,
    ple_nrm_buf: HipBuffer,
    /// Batched PLE norm/conv scratch for prefill chunks (`[batch_max][hc*n_embd]` each).
    ple_g_batch: HipBuffer,
    ple_nrm_batch: HipBuffer,
    /// Host and device PLE histories differ until the next sync in that direction.
    ple_dev_hist_dirty: bool,
    ple_host_hist_dirty: bool,
    /// Hyper-connection inject tails (`batch_max * hc` floats) written by the `hc_lo_f32` epilogue.
    hc_inject: HipBuffer,
    // Batched prefill scratch (MAX_BATCH rows).
    bx: HipBuffer,
    /// Split-K scratch for batched prefill matmuls (small-m matrices get extra parallelism).
    split_buf: HipBuffer,
    /// Q8 / beta-alpha batch scratch for the device GDN loop (`batch_max * 2*vh` floats).
    ba_batch: HipBuffer,
    /// Per full-attention layer: device KV cache (f32 or Q8) and Q/K norm weights.
    kv_dev: Vec<Option<AttnDev>>,
    /// Tokens the device KV cache covers (growable up to max_ctx).
    kv_cap: usize,
    /// Initial/shrink-target device KV capacity (tokens).
    kv_base: usize,
    /// Set once a sequence has begun using the host fallback past the (old) kv_cap; prevents mid-sequence growth.
    kv_fallback_started: bool,
    /// Device KV cache uses packed Q8 blocks (Stage 4C).
    kv_q8: bool,
    /// Staging for batched attention q/o (`batch_max * n_heads * head_dim` floats each).
    attn_q: HipBuffer,
    attn_o: HipBuffer,
    /// Attention output gate (`batch_max * n_heads * head_dim` floats), kept separate from `attn_q`.
    attn_g: HipBuffer,
    /// Batched prefill K/V staging (`batch_max * 2 * n_kv * head_dim` floats).
    attn_kv: HipBuffer,
    /// Partial softmax states for block-split decode attention (`n_tokens <= 4`).
    attn_split: HipBuffer,
    /// `res_dev` pipeline (OCAK_QWEN4_RES_DEV=1): the 4-stream residual, the mixed vector, the shared-expert
    /// gate scalar, and the inject tail all stay in VRAM between layers.
    res_dev: HipBuffer,
    cur_dev: HipBuffer,
    y_dev: HipBuffer,
    inject_dev: HipBuffer,
    sg_dev: HipBuffer,
    bxq: HipBuffer,
    bxsc: HipBuffer,
    by: HipBuffer,
    // Device-resident batched prefill scratch (allocated before the expert budget): the batch residual,
    // the mixed activation, the sub-layer output, PLE embeddings, the shared-expert gates and the HC
    // low-rank activations all stay in VRAM across the whole layer loop.
    res_batch: HipBuffer,
    cur_batch: HipBuffer,
    y_batch: HipBuffer,
    ple_emb_batch: HipBuffer,
    sg_batch: HipBuffer,
    hc_inp_batch: HipBuffer,
    // VRAM routed experts (None when every layer runs on the CPU).
    moe_ops: Option<HipMoeOps>,
    ex: Option<HipExScratch>,
    // Optional native MTP drafter (embedded block or sibling mtp-*.gguf).
    mtp: Option<MtpHip>,
    /// 4-stream residual after the last main layer of the last forward needing MTP context.
    h_last: Vec<f32>,
    ver: Option<HipVer>,
    ver_cap: usize,
    /// Device GDN state snapshots for verify rollback, indexed `[layer][snapshot]` (allocated by
    /// `reserve_verify_state`; empty host snapshot vectors are kept as the fallback).
    ver_snap_conv: Vec<Option<HipBuffer>>,
    ver_snap_ssm: Vec<Option<HipBuffer>>,
    /// Per-slot D2D snapshots of the 4-stream residual for the sequential verify path.
    ver_snap_res: Vec<HipBuffer>,
    /// Per-slot D2D snapshots of the PLE conv history for the sequential verify path.
    ver_snap_ple: Vec<HipBuffer>,
    /// Scratch for the expert cache: slot per routed id and the (expert, slot) list of misses.
    cache_slot_ids: HipBuffer,
    cache_misses: HipBuffer,
    /// Double-buffered GTT->VRAM staging for batched prefill (Stage 2B); None when staging is off.
    stage: Option<HipPrefillStage>,
    /// Minimum batch size that takes the staging path (OCAK_QWEN4_STAGE_MIN, default 64; see `stage_wanted`).
    stage_min: usize,
    /// Stage 3E device sparse-indexer scratch (only allocated when `max_ctx > indexer.top_k`).
    idx_scratch: Option<HipBuffer>,
    idx_scores: Option<HipBuffer>,
    idx_ids: Option<HipBuffer>,
    idx_cnt: Option<HipBuffer>,
    /// Device argmax scratch for verify (vocab parts + output index).
    argmax_pv: HipBuffer,
    argmax_pi: HipBuffer,
    argmax_out: HipBuffer,
    /// Verify input/output staging for the batched verify-argmax graph (up to 5 tokens).
    verify_res: HipBuffer,
    verify_ple: HipBuffer,
    verify_pos: HipBuffer,
    verify_hidden: HipBuffer,
    verify_argmax: HipBuffer,
    /// Full logits rows for the cached verify graph (`n * n_vocab` f32, up to 5 tokens).
    verify_logits: HipBuffer,
    verify_graph: Option<(usize, HipGraphExec)>,
    last_argmax: u32,
    /// `[0, pos, 0]` device buffer: position parameter of the graph-replayable kernels (RoPE reads
    /// `[1]+[2]`, attention/KV store read `[0]`).
    pos_meta: HipBuffer,
    /// Cached graph of layers 2.. + head mixer (captured once, replayed per token).
    graph_exec: Option<HipGraphExec>,
}

/// Mean over the streams of xn * sigmoid(gate) -> `mixed [n]`.
fn hc_reduce(xn: &[f32], gate: &[f32], hc: usize, n: usize) -> Vec<f32> {
    let inv = 1.0 / hc as f32;
    let mut mixed = vec![0f32; n];
    for s in 0..hc {
        for d in 0..n {
            mixed[d] += xn[s * n + d] * sigmoid(gate[s * n + d]);
        }
    }
    for v in &mut mixed {
        *v *= inv;
    }
    mixed
}

/// The pieces of the executor the hyper-connection mixer needs, extracted as disjoint borrows by the caller
/// (`HcParts::of(&mut self)`), so `self.layers` and the scratch buffers can be borrowed at once.
struct HcParts<'a> {
    lo: &'a HipBuffer,
    gate: &'a HipBuffer,
    stream: &'a HipStream,
    kernels: &'a HipKernels,
    iq_kernels: &'a HipIqKernels,
    iq_tbl: &'a HipBuffer,
    x: &'a HipBuffer,
    xq: &'a HipBuffer,
    xsc: &'a HipBuffer,
    inject: &'a HipBuffer,
    n: usize,
    hc: usize,
    eps: f32,
}

impl<'a> HcParts<'a> {
    fn of(s: &'a Qwen4HipExec) -> HcParts<'a> {
        HcParts {
            lo: &s.lo,
            gate: &s.gate,
            stream: &s.stream,
            kernels: &s.kernels,
            iq_kernels: &s.iq_kernels,
            iq_tbl: &s.iq_tbl,
            x: &s.x,
            xq: &s.xq,
            xsc: &s.xsc,
            inject: &s.hc_inject,
            n: s.n_embd,
            hc: s.hc,
            eps: s.eps,
        }
    }

    fn gpu_mv(&self, w: &HipMat, x: &[f32], y: &HipBuffer) -> Result<(), EngineError> {
        if w.ty.uses_q8_act() {
            self.x.upload(bytemuck::cast_slice(x)).map_err(be)?;
            self.kernels
                .quant_q8(self.stream, self.x, self.xq, self.xsc, (x.len() / 32) as u32)
                .map_err(be)?;
        } else {
            self.x.upload(bytemuck::cast_slice(x)).map_err(be)?;
        }
        if w.ty.is_iq() {
            self.iq_kernels
                .qmv(w.ty, self.stream, &w.buf, self.xq, self.xsc, y, self.iq_tbl, w.k, w.m, 1)
                .map_err(be)?;
        } else {
            self.kernels
                .qmv(w.ty, self.stream, &w.buf, self.x, self.xq, self.xsc, y, w.k, w.m, 1)
                .map_err(be)?;
        }
        Ok(())
    }

    fn sync(&self) -> Result<(), EngineError> {
        self.stream.synchronize().map_err(be)
    }

    /// `inp = silu(li[..rows-hc] / hc)` on the device, moving the trailing inject rows to `inject`.
    fn hc_lo_split(&self, rows: usize, hc: usize, inject: bool) -> Result<(), EngineError> {
        self.kernels
            .hc_lo(self.stream, self.lo, self.x, self.inject, rows as u32, hc as u32, inject, 1)
            .map_err(be)
    }

    /// Matvec against the activation already in `x`/`xq` (no upload, no quantization).
    fn mv_prepared(&self, w: &HipMat, y: &HipBuffer) -> Result<(), EngineError> {
        if w.ty.is_iq() {
            self.iq_kernels
                .qmv(w.ty, self.stream, &w.buf, self.xq, self.xsc, y, self.iq_tbl, w.k, w.m, 1)
                .map_err(be)
        } else {
            self.kernels
                .qmv(w.ty, self.stream, &w.buf, self.x, self.xq, self.xsc, y, w.k, w.m, 1)
                .map_err(be)
        }
    }
}

/// Same math as `Qwen4HipExec::hc_mix` (grouped RMS norm, low-rank gate, stream mean); `hcw` stays disjoint
/// from the `HcParts` borrow, so both can be alive at once.
fn hc_mix(p: &HcParts<'_>, hcw: &HipHc, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let _p = phase::begin(phase::HC);
    let (n, hc, eps) = (p.n, p.hc, p.eps);
    let mut xn = vec![0f32; hc * n];
    for st_i in 0..hc {
        ops::rms_norm(
            &x[st_i * n..(st_i + 1) * n],
            &hcw.norm_host[st_i * n..(st_i + 1) * n],
            &mut xn[st_i * n..(st_i + 1) * n],
            eps,
        );
    }
    let (down, with_inject) = match (hcw.down_inject.as_ref(), hcw.down.as_ref()) {
        (Some(di), _) => (di, true),
        (None, Some(d)) => (d, false),
        (None, None) => return Err(unsupported("qwen4exp: hyper-connection has no down projection")),
    };
    p.gpu_mv(down, &xn, p.lo)?;
    // The scale/silu/split epilogue stays on the device: one sync for both matvecs.
    let rows = down.m as usize;
    let inp_rows = rows - if with_inject { hc } else { 0 };
    p.hc_lo_split(rows, hc, with_inject)?;
    if hcw.up.ty.uses_q8_act() {
        p.kernels.quant_q8(p.stream, p.x, p.xq, p.xsc, (inp_rows / 32) as u32).map_err(be)?;
    }
    p.mv_prepared(&hcw.up, p.gate)?;
    p.sync()?;
    let mut gate = vec![0f32; hc * n];
    p.gate.download(bytemuck::cast_slice_mut(&mut gate)).map_err(be)?;
    let mut inject = vec![0f32; hc];
    if with_inject {
        p.inject.download(bytemuck::cast_slice_mut(&mut inject)).map_err(be)?;
    }
    let mixed = hc_reduce(&xn, &gate, hc, n);
    Ok((mixed, inject))
}

/// MTP `eh_proj` input: per stream `[enorm(e); hnorm(h_s)]`.
fn mtp_fuse_input(ex: &Qwen4HipExec, m: &MtpHip, h: &[f32], emb: &[f32]) -> Result<Vec<f32>, EngineError> {
    let (n, hc) = (ex.n_embd, ex.hc);
    if h.len() != hc * n {
        return Err(unsupported("MTP residual width mismatch"));
    }
    let mut e_norm = vec![0f32; n];
    ops::rms_norm(emb, &m.enorm, &mut e_norm, ex.eps);
    let mut in4 = vec![0f32; hc * 2 * n];
    for s in 0..hc {
        in4[s * 2 * n..s * 2 * n + n].copy_from_slice(&e_norm);
        let mut hn = vec![0f32; n];
        let hw = &m.hnorm[s * n..(s + 1) * n];
        ops::rms_norm(&h[s * n..(s + 1) * n], hw, &mut hn, ex.eps);
        in4[s * 2 * n + n..(s + 1) * 2 * n].copy_from_slice(&hn);
    }
    Ok(in4)
}

/// MTP `eh_proj` input -> 4-stream residual on the host.
fn mtp_fuse(ex: &Qwen4HipExec, m: &MtpHip, h: &[f32], emb: &[f32]) -> Result<Vec<f32>, EngineError> {
    let in4 = mtp_fuse_input(ex, m, h, emb)?;
    ex.gpu_mm_download(&m.eh_proj, &in4, ex.hc)
}

fn mtp_set_rope(st: &mut MtpState, pos: usize, triple: [i32; 3]) {
    if st.rope_pos.len() > pos {
        st.rope_pos.truncate(pos);
    }
    while st.rope_pos.len() < pos {
        st.rope_pos.push(triple);
    }
    st.rope_pos.push(triple);
}

/// Indexer K cache update for MTP warmup (skips Q projection and attention selection).
fn mtp_indexer_update_k(ex: &Qwen4HipExec, mixer: &HipMixer, st: &mut MtpState, x: &[f32], pos: usize) -> Result<(), EngineError> {
    let (Some(ik), Some(kn)) = (mixer.idx_k.as_ref(), mixer.idx_k_norm.as_ref()) else {
        return Ok(());
    };
    let (kpool, idim) = (ex.kpool, ex.idx_dim);
    if kpool == 0 || idim == 0 {
        return Ok(());
    }
    if st.idx_k.len() != pos * idim {
        return Ok(());
    }
    ex.prepare_x(x, ik.ty.uses_q8_act())?;
    ex.gpu_mv_prepared(ik, &ex.lo)?;
    ex.sync()?;
    let mut k_raw = vec![0f32; idim];
    ex.lo.download(bytemuck::cast_slice_mut(&mut k_raw)).map_err(be)?;
    st.idx_k.truncate(pos * idim);
    st.idx_k.extend_from_slice(&k_raw);
    st.idx_p.truncate((pos / kpool) * idim);
    let nv = (pos + 1) / kpool;
    if (pos + 1).is_multiple_of(kpool) {
        let b = nv - 1;
        let mut pooled = vec![0f32; idim];
        for m in 0..kpool {
            let row = &st.idx_k[(b * kpool + m) * idim..(b * kpool + m + 1) * idim];
            for d in 0..idim {
                pooled[d] += row[d] / kpool as f32;
            }
        }
        let mut normed = vec![0f32; idim];
        ops::rms_norm(&pooled, kn, &mut normed, ex.eps);
        let first = st.rope_pos[b * kpool];
        ex.rope_at(&mut normed, 1, idim, first);
        st.idx_p.extend_from_slice(&normed);
    }
    Ok(())
}

fn mtp_indexer_select(
    ex: &Qwen4HipExec,
    mixer: &HipMixer,
    st: &mut MtpState,
    x: &[f32],
    pos: usize,
    triple: [i32; 3],
) -> Result<Option<Vec<usize>>, EngineError> {
    let (Some(ik), Some(iq)) = (mixer.idx_k.as_ref(), mixer.idx_q.as_ref()) else {
        return Ok(None);
    };
    let (kpool, idim, nih) = (ex.kpool, ex.idx_dim, ex.idx_heads);
    if kpool == 0 || idim == 0 {
        return Ok(None);
    }
    let top_pool = ex.idx_top_k / kpool;
    if st.idx_k.len() != pos * idim {
        return Ok(None);
    }
    {
        let need_q8 = ik.ty.uses_q8_act() || iq.ty.uses_q8_act();
        ex.prepare_x(x, need_q8)?;
        ex.gpu_mv_prepared(ik, &ex.lo)?;
        ex.gpu_mv_prepared(iq, &ex.gate)?;
    }
    ex.sync()?;
    let mut k_raw = vec![0f32; idim];
    ex.lo.download(bytemuck::cast_slice_mut(&mut k_raw)).map_err(be)?;
    let mut q = vec![0f32; nih * idim];
    ex.gate.download(bytemuck::cast_slice_mut(&mut q)).map_err(be)?;
    st.idx_k.truncate(pos * idim);
    st.idx_k.extend_from_slice(&k_raw);
    st.idx_p.truncate((pos / kpool) * idim);
    let nv = (pos + 1) / kpool;
    if (pos + 1).is_multiple_of(kpool) {
        let b = nv - 1;
        let mut pooled = vec![0f32; idim];
        for m in 0..kpool {
            let row = &st.idx_k[(b * kpool + m) * idim..(b * kpool + m + 1) * idim];
            for d in 0..idim {
                pooled[d] += row[d] / kpool as f32;
            }
        }
        let mut normed = vec![0f32; idim];
        let kn = mixer.idx_k_norm.as_ref().unwrap();
        ops::rms_norm(&pooled, kn, &mut normed, ex.eps);
        let first = st.rope_pos[b * kpool];
        ex.rope_at(&mut normed, 1, idim, first);
        st.idx_p.extend_from_slice(&normed);
    }
    let qn = mixer.idx_q_norm.as_ref().unwrap();
    ops::rms_norm_heads(&mut q, qn, nih, idim, ex.eps);
    ex.rope_at(&mut q, nih, idim, triple);
    if nv <= top_pool {
        return Ok(None);
    }
    let wscale = 1.0 / (idim as f32).sqrt();
    let pools = &st.idx_p;
    let mut score: Vec<(f32, usize)> = (0..nv)
        .map(|b| {
            let kp = &pools[b * idim..(b + 1) * idim];
            let mut s = 0f32;
            for h in 0..nih {
                let qh = &q[h * idim..(h + 1) * idim];
                s += qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wscale;
            }
            (s, b)
        })
        .collect();
    score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    score.truncate(top_pool);
    let mut blocks: Vec<usize> = score.iter().map(|&(_, b)| b).collect();
    blocks.sort_unstable();
    let mut ts: Vec<usize> = blocks.iter().flat_map(|&b| b * kpool..(b + 1) * kpool).collect();
    let n_tail = (pos + 1) % kpool;
    ts.extend(pos + 1 - n_tail..=pos);
    if n_tail == 0 {
        ts.sort_unstable();
        return Ok(Some(ts));
    }
    Ok(Some(ts))
}

fn mtp_full_attn(
    ex: &Qwen4HipExec,
    mixer: &HipMixer,
    st: &mut MtpState,
    x: &[f32],
    pos: usize,
    triple: [i32; 3],
) -> Result<Vec<f32>, EngineError> {
    let (nh, nkv, hd) = (ex.n_head, ex.n_head_kv, ex.head_dim);
    let sel = mtp_indexer_select(ex, mixer, st, x, pos, triple)?;
    let (q, k, v, o) = (
        mixer.q.as_ref().unwrap(),
        mixer.k.as_ref().unwrap(),
        mixer.v.as_ref().unwrap(),
        mixer.o.as_ref().unwrap(),
    );
    let (q_rows, k_rows, v_rows, o_rows) = (q.m as usize, k.m as usize, v.m as usize, o.m as usize);
    let need_q8 = q.ty.uses_q8_act() || k.ty.uses_q8_act() || v.ty.uses_q8_act();
    ex.prepare_x(x, need_q8)?;
    ex.gpu_mv_prepared(q, &ex.xn)?;
    ex.gpu_mv_prepared(k, &ex.lo)?;
    ex.gpu_mv_prepared(v, &ex.gate)?;
    ex.sync()?;
    let mut qfull = vec![0f32; q_rows];
    ex.xn.download(bytemuck::cast_slice_mut(&mut qfull)).map_err(be)?;
    let mut kc = vec![0f32; k_rows];
    ex.lo.download(bytemuck::cast_slice_mut(&mut kc)).map_err(be)?;
    let mut vc = vec![0f32; v_rows];
    ex.gate.download(bytemuck::cast_slice_mut(&mut vc)).map_err(be)?;
    let mut qh = vec![0f32; nh * hd];
    let mut gate = vec![0f32; nh * hd];
    for h in 0..nh {
        qh[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd..h * 2 * hd + hd]);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd + hd..(h + 1) * 2 * hd]);
    }
    let q_norm = mixer.q_norm_host.as_ref().unwrap();
    let k_norm = mixer.k_norm_host.as_ref().unwrap();
    ops::rms_norm_heads(&mut qh, q_norm, nh, hd, ex.eps);
    ops::rms_norm_heads(&mut kc, k_norm, nkv, hd, ex.eps);
    ex.rope_at(&mut qh, nh, hd, triple);
    ex.rope_at(&mut kc, nkv, hd, triple);
    st.kv_k.truncate(pos * nkv * hd);
    st.kv_v.truncate(pos * nkv * hd);
    st.kv_k.extend_from_slice(&kc);
    st.kv_v.extend_from_slice(&vc);
    let ts: Vec<usize> = sel.unwrap_or_else(|| (0..=pos).collect());
    let n_t = ts.len();
    let (ck, cv) = (&st.kv_k, &st.kv_v);
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let mut att = vec![0f32; nh * hd];
    let mut sc = vec![0f32; n_t];
    for h in 0..nh {
        let kvh = h / group;
        let qv = &qh[h * hd..(h + 1) * hd];
        let mut mx = f32::NEG_INFINITY;
        for (i, &t) in ts.iter().enumerate() {
            let kv = &ck[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
            let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
            sc[i] = s;
            mx = mx.max(s);
        }
        let mut sum = 0f32;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let out = &mut att[h * hd..(h + 1) * hd];
        for (i, &t) in ts.iter().enumerate() {
            let w = sc[i] / sum;
            let vv = &cv[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
            for d in 0..hd {
                out[d] += w * vv[d];
            }
        }
    }
    ops::mul_sigmoid_inplace(&mut att, &gate);
    ex.gpu_mv(o, &att, &ex.xn)?;
    ex.sync()?;
    let mut out = vec![0f32; o_rows];
    ex.xn.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
    Ok(out)
}

/// MTP warmup pass: updates the drafter's KV / indexer caches at slot `pos`, skipping attention and FFN.
fn mtp_kv_only(ex: &Qwen4HipExec, m: &mut MtpHip, h: &[f32], emb: &[f32], pos: usize) -> Result<(), EngineError> {
    let triple = [(pos as i64 + ex.rope_delta) as i32; 3];
    mtp_set_rope(&mut m.st, pos, triple);
    let res = mtp_fuse(ex, m, h, emb)?;
    let (cur, _) = hc_mix(&HcParts::of(ex), &m.layer.hc_attn, &res)?;
    let mixer = &m.layer.mixer;
    let st = &mut m.st;
    let (k, v) = (mixer.k.as_ref().unwrap(), mixer.v.as_ref().unwrap());
    let (nkv, hd) = (ex.n_head_kv, ex.head_dim);
    let (k_rows, v_rows) = (k.m as usize, v.m as usize);
    let need_q8 = k.ty.uses_q8_act() || v.ty.uses_q8_act();
    ex.prepare_x(&cur, need_q8)?;
    ex.gpu_mv_prepared(k, &ex.lo)?;
    ex.gpu_mv_prepared(v, &ex.gate)?;
    ex.sync()?;
    let mut kc = vec![0f32; k_rows];
    ex.lo.download(bytemuck::cast_slice_mut(&mut kc)).map_err(be)?;
    let mut vc = vec![0f32; v_rows];
    ex.gate.download(bytemuck::cast_slice_mut(&mut vc)).map_err(be)?;
    let k_norm = mixer.k_norm_host.as_ref().unwrap();
    ops::rms_norm_heads(&mut kc, k_norm, nkv, hd, ex.eps);
    ex.rope_at(&mut kc, nkv, hd, triple);
    st.kv_k.truncate(pos * nkv * hd);
    st.kv_v.truncate(pos * nkv * hd);
    st.kv_k.extend_from_slice(&kc);
    st.kv_v.extend_from_slice(&vc);
    mtp_indexer_update_k(ex, mixer, st, &cur, pos)?;
    Ok(())
}

impl Qwen4HipExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let batch_max = env_batch_max();
        let req = |s: &str| g.arch_u64(s).ok_or_else(|| unsupported(format!("qwen4exp: missing {s}")));
        let n_layer = main_layers(&g).ok_or_else(|| unsupported("qwen4exp: missing block_count"))?;
        let n_embd = req("embedding_length")? as usize;
        let hc = req("hyper_connection.count")? as usize;
        let hc_rank = req("hyper_connection.low_rank")? as usize;
        let n_head = req("attention.head_count")? as usize;
        let n_head_kv = req("attention.head_count_kv")? as usize;
        let head_dim = req("attention.key_length")? as usize;
        let n_rot = req("rope.dimension_count")? as usize;
        let ssm_dim = req("ssm.state_size")? as usize;
        let ssm_k_heads = req("ssm.group_count")? as usize;
        let ssm_v_heads = req("ssm.time_step_rank")? as usize;
        let ssm_conv = req("ssm.conv_kernel")? as usize;
        let n_expert = req("expert_count")? as usize;
        let n_used = req("expert_used_count")? as usize;
        let n_ff_sh = req("expert_shared_feed_forward_length")? as usize;
        let idx_heads = g.arch_u64("attention.indexer.head_count").unwrap_or(0) as usize;
        let idx_dim = g.arch_u64("attention.indexer.key_length").unwrap_or(0) as usize;
        let idx_top_k = g.arch_u64("attention.indexer.top_k").unwrap_or(0) as usize;
        let kpool = g
            .ints("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .unwrap_or(0) as usize;
        let rope_sections = g
            .ints("qwen4exp.rope.dimension_sections")
            .filter(|v| v.len() == 4)
            .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
            .unwrap_or([0, 0, 0, 0]);
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let rope_base = g.arch_f64("rope.freq_base").unwrap_or(1e7) as f32;
        let interval = g.arch_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
        let is_recr = |i: usize| !(i + 1).is_multiple_of(interval);

        let mat = |name: &str| -> Result<Mat, EngineError> {
            let info = g
                .tensor(name)
                .cloned()
                .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {name}")))?;
            if !gemv::supported(info.ty) {
                return Err(unsupported(format!("qwen4exp: tensor {name} has type {}", info.ty.name())));
            }
            Ok(Mat { info })
        };
        let vecf = |name: &str| -> Result<Vec<f32>, EngineError> {
            let t = g
                .tensor(name)
                .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {name}")))?;
            let v = g.try_tensor_to_f32(t).map_err(|e| unsupported(format!("qwen4exp: {name}: {e}")))?;
            audit::record_tensor(&t.ty.name(), "cpu", (v.len() * 4) as u64);
            Ok(v)
        };

        let ple_layers: Vec<usize> = g
            .ints("qwen4exp.ple.layers")
            .map(|v| v.iter().map(|&x| x as usize).collect())
            .unwrap_or_default();
        let ple_hash = if ple_layers.is_empty() {
            None
        } else {
            let ngram = req("ple.ngram_size")? as usize;
            let per_gram = req("ple.heads_per_ngram")? as usize;
            let ints = |k: &str| -> Result<Vec<u64>, EngineError> {
                g.ints(&format!("qwen4exp.{k}"))
                    .map(|v| v.iter().map(|&x| x as u64).collect())
                    .ok_or_else(|| unsupported(format!("qwen4exp: missing {k}")))
            };
            let h = PleHash {
                ngram,
                per_gram,
                conv_kernel: req("ple.conv_kernel")? as usize,
                eos: req("ple.eos_token_id")? as u32,
                multipliers: ints("ple.layer_multipliers")?,
                offsets: ints("ple.head_offsets")?,
                vocab: ints("ple.head_vocab_sizes")?,
            };
            let n_heads = (ngram - 1) * per_gram;
            if h.multipliers.len() < ngram || h.offsets.len() < n_heads || h.vocab.len() < n_heads {
                return Err(unsupported("qwen4exp: PLE hash arrays too short"));
            }
            Some(h)
        };

        let ctx = HipContext::new_default().map_err(be)?;
        let stream = ctx.create_stream().map_err(be)?;
        let cache_stream = ctx.create_stream().map_err(be)?;
        let cache_fork = ctx.create_event(false).map_err(be)?;
        let cache_gateup = ctx.create_event(false).map_err(be)?;
        let cache_down = ctx.create_event(false).map_err(be)?;
        let kernels = HipKernels::compile(&ctx).map_err(be)?;
        let iq_kernels = HipIqKernels::compile(&ctx).map_err(be)?;
        let iq_tbl = ctx.buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table()).map_err(be)?;
        let ops = HipDenseOps::compile(&ctx).map_err(be)?;
        let hops = HipHybridOps::compile(&ctx).map_err(be)?;
        let qops = HipQwen4Ops::compile(&ctx).map_err(be)?;
        let mut blas_tuned = false;
        let blas = if prefill_blas_enabled() {
            match (BlasOps::compile(&ctx), RocBlasGemm::new(&stream)) {
                (Ok(bops), Ok(bgemm)) => {
                    // Warm rocBLAS kernels to avoid first-use latency.
                    let (wm, wn, wk) = (8i32, 8i32, 8i32);
                    if let (Ok(a32), Ok(b32), Ok(c32)) = (
                        ctx.alloc_buffer((wm * wk * 4) as usize),
                        ctx.alloc_buffer((wk * wn * 4) as usize),
                        ctx.alloc_buffer((wm * wn * 4) as usize),
                    ) {
                        let _ = unsafe {
                            bgemm.gemm_f32(
                                ROCBLAS_OPERATION_TRANSPOSE,
                                ROCBLAS_OPERATION_NONE,
                                wm,
                                wn,
                                wk,
                                a32.as_device_ptr(),
                                wk,
                                b32.as_device_ptr(),
                                wk,
                                c32.as_device_ptr(),
                                wm,
                            )
                        };
                        let _ = stream.synchronize();
                    }
                    if let (Ok(a16), Ok(b16), Ok(c16)) = (
                        ctx.alloc_buffer((wm * wk * 2) as usize),
                        ctx.alloc_buffer((wk * wn * 2) as usize),
                        ctx.alloc_buffer((wm * wn * 2) as usize),
                    ) {
                        let _ = unsafe {
                            bgemm.gemm_f16(
                                ROCBLAS_OPERATION_TRANSPOSE,
                                ROCBLAS_OPERATION_NONE,
                                wm,
                                wn,
                                wk,
                                a16.as_device_ptr(),
                                wk,
                                b16.as_device_ptr(),
                                wk,
                                c16.as_device_ptr(),
                                wm,
                            )
                        };
                        let _ = stream.synchronize();
                    }
                    let ver = bgemm.version().to_string();
                    let tuned = ctx.info.gfx_arch == "gfx1030" && ver.starts_with("5.8.0");
                    eprintln!(
                        "ocak: qwen4exp HIP prefill BLAS enabled (rocBLAS {ver}, tuned solutions {})",
                        if tuned { "on" } else { "off" }
                    );
                    blas_tuned = tuned;
                    Some((bops, bgemm))
                }
                (Err(e), _) => {
                    eprintln!("ocak: qwen4exp HIP prefill BLAS unavailable (ops: {e}); using qmm");
                    None
                }
                (_, Err(e)) => {
                    eprintln!("ocak: qwen4exp HIP prefill BLAS unavailable (rocBLAS: {e}); using qmm");
                    None
                }
            }
        } else {
            None
        };
        let map_e = be;
        let mk_f32 = |n: usize| ctx.alloc_buffer(n * 4).map_err(map_e);

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{i}");
            let mixer = if is_recr(i) {
                let gdn = GdnDev {
                    conv: mk_f32((2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim) * (ssm_conv - 1))?,
                    ssm: mk_f32(ssm_v_heads * ssm_dim * ssm_dim)?,
                    conv_w: ctx.buffer_from_slice(&vecf(&format!("{p}.ssm_conv1d.weight"))?).map_err(map_e)?,
                    dt_bias: ctx.buffer_from_slice(&vecf(&format!("{p}.ssm_dt.bias"))?).map_err(map_e)?,
                    a: ctx.buffer_from_slice(&vecf(&format!("{p}.ssm_a"))?).map_err(map_e)?,
                    norm_w: ctx.buffer_from_slice(&vecf(&format!("{p}.ssm_norm.weight"))?).map_err(map_e)?,
                    qkv: mk_f32(2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim)?,
                    core: mk_f32(ssm_v_heads * ssm_dim)?,
                    normed: mk_f32(ssm_v_heads * ssm_dim)?,
                    inp: mk_f32(2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim)?,
                    z: mk_f32(ssm_v_heads * ssm_dim)?,
                    ba: mk_f32(2 * ssm_v_heads)?,
                };
                gdn.conv.zero().map_err(map_e)?;
                gdn.ssm.zero().map_err(map_e)?;
                HipMixer {
                    q: None,
                    k: None,
                    v: None,
                    o: None,
                    q_norm_host: None,
                    k_norm_host: None,
                    qkvz: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.attn_qkv_gate.weight"))?.info)?),
                    beta_alpha: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.ssm_beta_alpha.weight"))?.info)?),
                    ssm_out: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.ssm_out.weight"))?.info)?),
                    gdn: Some(gdn),
                    idx_q: None,
                    idx_k: None,
                    idx_q_norm: None,
                    idx_k_norm: None,
                }
            } else {
                let idx_present = g.tensor(&format!("{p}.indexer.q_proj.weight")).is_some() && kpool > 0;
                let (idx_q, idx_k) = if idx_present {
                    (
                        Some(upload_mat(&ctx, &g, &mat(&format!("{p}.indexer.q_proj.weight"))?.info)?),
                        Some(upload_mat(&ctx, &g, &mat(&format!("{p}.indexer.k_proj.weight"))?.info)?),
                    )
                } else {
                    (None, None)
                };
                HipMixer {
                    q: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.attn_q.weight"))?.info)?),
                    k: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.attn_k.weight"))?.info)?),
                    v: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.attn_v.weight"))?.info)?),
                    o: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.attn_output.weight"))?.info)?),
                    q_norm_host: Some(vecf(&format!("{p}.attn_q_norm.weight"))?),
                    k_norm_host: Some(vecf(&format!("{p}.attn_k_norm.weight"))?),
                    qkvz: None,
                    beta_alpha: None,
                    ssm_out: None,
                    gdn: None,
                    idx_q,
                    idx_k,
                    idx_q_norm: if idx_present {
                        Some(vecf(&format!("{p}.indexer.q_norm.weight"))?)
                    } else {
                        None
                    },
                    idx_k_norm: if idx_present {
                        Some(vecf(&format!("{p}.indexer.k_norm.weight"))?)
                    } else {
                        None
                    },
                }
            };
            let ple_on = ple_layers.contains(&i);
            let ple_key = if ple_on { Some(mat(&format!("{p}.ple_key.weight"))?) } else { None };
            let ple_value = if ple_on {
                Some(mat(&format!("{p}.ple_value.weight"))?)
            } else {
                None
            };
            let ple_norm_key = if ple_on {
                Some(vecf(&format!("{p}.ple_norm_key.weight"))?)
            } else {
                None
            };
            let ple_norm_query = if ple_on {
                Some(vecf(&format!("{p}.ple_norm_query.weight"))?)
            } else {
                None
            };
            let ple_norm_conv = if ple_on {
                Some(vecf(&format!("{p}.ple_norm_conv.weight"))?)
            } else {
                None
            };
            let ple_conv = if ple_on {
                Some(vecf(&format!("{p}.ple_conv1d.weight"))?)
            } else {
                None
            };
            let (ple_key_dev, ple_value_dev) = match (&ple_key, &ple_value) {
                (Some(k), Some(v)) => (Some(upload_mat(&ctx, &g, &k.info)?), Some(upload_mat(&ctx, &g, &v.info)?)),
                _ => (None, None),
            };
            let dev_f32 = |v: &Option<Vec<f32>>| -> Result<Option<HipBuffer>, EngineError> {
                match v {
                    Some(v) => Ok(Some(ctx.buffer_from_slice(v).map_err(map_e)?)),
                    None => Ok(None),
                }
            };
            let ple_norm_key_dev = dev_f32(&ple_norm_key)?;
            let ple_norm_query_dev = dev_f32(&ple_norm_query)?;
            let ple_norm_conv_dev = dev_f32(&ple_norm_conv)?;
            let ple_conv_dev = dev_f32(&ple_conv)?;
            let ple_hist_dev = if ple_on {
                let (kern, dil) = ple_hash.as_ref().map_or((0, 0), |h| (h.conv_kernel, h.ngram));
                let b = mk_f32(kern.saturating_sub(1) * dil * hc * n_embd)?;
                b.zero().map_err(map_e)?;
                Some(b)
            } else {
                None
            };
            let (gate_sh, up_sh, down_sh) = (
                upload_mat(&ctx, &g, &mat(&format!("{p}.ffn_gate_shexp.weight"))?.info)?,
                upload_mat(&ctx, &g, &mat(&format!("{p}.ffn_up_shexp.weight"))?.info)?,
                upload_mat(&ctx, &g, &mat(&format!("{p}.ffn_down_shexp.weight"))?.info)?,
            );
            let gate_sh_inp = vecf(&format!("{p}.ffn_gate_inp_shexp.weight"))?;
            let gate_inp_dev = ctx.buffer_from_slice(&gate_sh_inp).ok();
            layers.push(HipLayer {
                hc_attn: upload_hc(&g, &ctx, &format!("{p}.hc_attn"), true)?,
                hc_ffn: upload_hc(&g, &ctx, &format!("{p}.hc_ffn"), true)?,
                mixer,
                ffn: HipFfn {
                    router: Some(upload_mat(&ctx, &g, &mat(&format!("{p}.ffn_gate_inp.weight"))?.info)?),
                    gate_exps: mat(&format!("{p}.ffn_gate_exps.weight"))?,
                    up_exps: mat(&format!("{p}.ffn_up_exps.weight"))?,
                    down_exps: mat(&format!("{p}.ffn_down_exps.weight"))?,
                    gate_exps_gpu: None,
                    up_exps_gpu: None,
                    down_exps_gpu: None,
                    exps_gtt: false,
                    cache: None,
                    gate_sh,
                    up_sh,
                    down_sh,
                    gate_sh_inp,
                    gate_inp_dev,
                },
                ple_key,
                ple_value,
                ple_norm_key,
                ple_norm_query,
                ple_norm_conv,
                ple_conv,
                ple_key_dev,
                ple_value_dev,
                ple_norm_key_dev,
                ple_norm_query_dev,
                ple_norm_conv_dev,
                ple_conv_dev,
                ple_hist_dev,
            });
        }
        let ple_table = if ple_hash.is_some() {
            Some(mat("per_layer_token_embd.weight")?)
        } else {
            None
        };
        if let Some(t) = &ple_table {
            audit::record_tensor(&t.info.ty.name(), "cpu-mmap", t.info.n_bytes);
        }
        for l in &layers {
            for m in [&l.ple_key, &l.ple_value].into_iter().flatten() {
                audit::record_tensor(&m.info.ty.name(), "cpu-mmap", m.info.n_bytes);
            }
        }
        // The n-gram table (14 GB) is read one row at a time at random: read-ahead off (see `Qwen4Exec::new`).
        #[cfg(unix)]
        if let Some(t) = &ple_table {
            if std::env::var_os("OCAK_PLE_READAHEAD").is_none() {
                let d = g.tensor_data(&t.info);
                let start = d.as_ptr() as usize & !4095;
                let len = d.as_ptr() as usize + d.len() - start;
                // SAFETY: the range is inside the model's read-only file mapping; MADV_RANDOM only changes read-ahead.
                unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_RANDOM) };
            }
        }
        let head = upload_hc(&g, &ctx, "output_hc", false)?;
        let tok_embd = mat("token_embd.weight")?;
        audit::record_tensor(&tok_embd.info.ty.name(), "cpu-mmap", tok_embd.info.n_bytes);
        let output = mat("output.weight")?;
        audit::record_tensor(&output.info.ty.name(), "cpu-mmap", output.info.n_bytes);
        // The 398 MiB Q6_K head is read in full for every generated token on the CPU (~6 ms): on a
        // 10 GiB+ GPU it is kept in VRAM and the GPU qmv runs instead, downloading only the 1 MB logits
        // row. Measured +2.9 tok/s on a 12 GB RX 6700 XT even though it evicts ~1.2 expert layers.
        // OCAK_QWEN4_GPU_HEAD=0 keeps it on the CPU.
        let head_env = std::env::var("OCAK_QWEN4_GPU_HEAD").ok();
        let head_on = match head_env.as_deref() {
            Some("0") | Some("false") => false,
            Some(_) => true,
            None => ctx.info.total_vram_bytes >= (10 << 30),
        };
        let output_gpu = if head_on { upload_mat(&ctx, &g, &output.info).ok() } else { None };
        if tok_embd.info.ne[0] as usize != n_embd
            || head.up.m as usize != hc * n_embd
            || head.down.is_none()
            || head.down.as_ref().unwrap().m as usize != hc_rank
        {
            return Err(unsupported(format!(
                "qwen4exp: unexpected tensor shapes (tok_embd.k={}, head.up.m={}, head.down.m={}, hc_rank={})",
                tok_embd.info.ne[0],
                head.up.m,
                head.down.as_ref().map_or(0, |d| d.m),
                hc_rank
            )));
        }
        let n_vocab = output.info.ne[1] as usize;
        let logit_buf = mk_f32(n_vocab)?;

        let mut st = State::default();
        for l in &layers {
            let _ = l;
            st.conv.push(if is_recr(st.conv.len()) {
                vec![0.0; (2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim) * (ssm_conv - 1)]
            } else {
                Vec::new()
            });
            st.ssm.push(if is_recr(st.ssm.len()) {
                vec![0.0; ssm_v_heads * ssm_dim * ssm_dim]
            } else {
                Vec::new()
            });
            st.kv_k.push(Vec::new());
            st.kv_v.push(Vec::new());
            st.idx_k.push(Vec::new());
            st.idx_p.push(Vec::new());
        }

        // Scratch sized for the largest dense matvec inputs: hc*n (down_inject), hc_rank (down), hc*n (up), n.
        let ch = hc * n_embd;
        let di_rows = layers
            .iter()
            .flat_map(|l| [l.hc_attn.down_inject.as_ref(), l.hc_ffn.down_inject.as_ref()])
            .map(|d| d.map_or(0, |d| d.m as usize))
            .max()
            .unwrap_or(0)
            .max(hc);
        // Max rows any `lo` consumer produces: ssm_out (n_embd), down_inject tails, indexer q, router, shared-expert gate.
        let lo_rows = di_rows
            .max(n_embd)
            .max(if kpool > 0 { idx_heads * idx_dim } else { 0 })
            .max(n_expert)
            .max(n_ff_sh);
        // xn holds the widest dense output: the linear layer's qkv_gate (conv_ch + vh*dim rows).
        let xn_rows = layers
            .iter()
            .filter_map(|l| l.mixer.qkvz.as_ref())
            .map(|m| m.m as usize)
            .max()
            .unwrap_or(ch)
            .max(ch);
        let xn = mk_f32(xn_rows)?;
        let lo = mk_f32(lo_rows)?;
        let gate = mk_f32(ch)?;
        let x = mk_f32(ch)?; // must hold ch elements when quantizing hc-row inputs (up gemv)
        let xq = ctx.alloc_buffer(ch.max(256)).map_err(map_e)?;
        let xsc = ctx.alloc_buffer((ch / 32 + 1) * 16).map_err(map_e)?;
        // Room for the shared expert's rows of a short verify batch (`shared_ffn_batch_dev`, up to 8 tokens).
        let sh = ch.max(8 * n_ff_sh);
        let sh_x = mk_f32(sh)?;
        let sh_xq = ctx.alloc_buffer(sh.max(256)).map_err(map_e)?;
        let sh_xsc = ctx.alloc_buffer((sh / 32 + 1) * 16).map_err(map_e)?;
        let ple_emb = mk_f32(n_embd)?;
        let ple_key_buf = mk_f32(ch)?;
        let ple_keyn_buf = mk_f32(ch)?;
        let ple_qn_buf = mk_f32(ch)?;
        let ple_val_buf = mk_f32(n_embd)?;
        let ple_g_buf = mk_f32(ch)?;
        let ple_nrm_buf = mk_f32(ch)?;
        let ple_g_batch = mk_f32(batch_max * ch)?;
        let ple_nrm_batch = mk_f32(batch_max * ch)?;
        let hc_inject = mk_f32(batch_max * hc)?;
        let bx = ctx.alloc_buffer(batch_max * ch * 4).map_err(map_e)?;
        let ba_batch = ctx.alloc_buffer(batch_max * 2 * ssm_v_heads * 4).map_err(map_e)?;
        let bxq = ctx.alloc_buffer(batch_max * ch).map_err(map_e)?;
        let bxsc = ctx.alloc_buffer(batch_max * (ch / 32) * 16).map_err(map_e)?;
        let by = ctx.alloc_buffer(batch_max * xn_rows * 4).map_err(map_e)?;
        let split_buf = mk_f32(2 * 1024 * 1024)?;
        // Device-resident batched prefill scratch (allocated before the expert budget; ~393 KiB per
        // batch row: ~196 MiB at 512, ~393 MiB at the 1024 default), so `OCAK_QWEN4_BATCH_MAX` trades
        // VRAM budget for chunk size.
        let max_hc_up_k = layers
            .iter()
            .flat_map(|l| [&l.hc_attn, &l.hc_ffn])
            .chain(std::iter::once(&head))
            .map(|h| h.up.k as usize)
            .max()
            .unwrap_or(ch);
        let res_batch = mk_f32(batch_max * ch)?;
        let cur_batch = mk_f32(batch_max * n_embd)?;
        let y_batch = mk_f32(batch_max * n_embd)?;
        let ple_emb_batch = mk_f32(batch_max * n_embd)?;
        let sg_batch = mk_f32(batch_max)?;
        let hc_inp_batch = mk_f32(batch_max * max_hc_up_k)?;
        // Device KV cache of the full-attention layers, allocated before the expert budget. Up to
        // `top_k` (2048) every causal position is selected, so dense attention is exact; up to
        // `DEV_KV_MAX` positions Stage 3E/4C's device sparse indexer/attention handles the selection.
        // Past `kv_cap` the host sparse path takes over after rebuilding its caches from the device buffers.
        let kv_base = kv_base_cap(max_ctx);
        let kv_cap = kv_base;
        let top_pool = idx_top_k.checked_div(kpool).unwrap_or(0);
        let idx_dev_on = idx_heads > 0 && idx_dim > 0 && idx_dim <= 128 && kpool > 0 && top_pool > 0 && max_ctx > idx_top_k;
        let idx_pool_rows = if idx_dev_on { kv_cap / kpool + 1 } else { 0 };
        let kv_row_vals = n_head_kv * head_dim;
        let kv_q8 = kv_q8_enabled(max_ctx, idx_top_k) && res_dev_enabled() && res_dev_host_mask() == 0 && kv_row_vals.is_multiple_of(32);
        let kv_layer_bytes = if kv_q8 {
            kv_q8_buffer_bytes(kv_cap, kv_row_vals)
        } else {
            kv_cap * kv_row_vals * 4
        };
        let mut kv_dev: Vec<Option<AttnDev>> = Vec::with_capacity(n_layer);
        let mut idx_dev_ok = true;
        for i in 0..n_layer {
            if is_recr(i) || kv_cap == 0 {
                kv_dev.push(None);
                continue;
            }
            let qn = layers[i].mixer.q_norm_host.as_ref().unwrap();
            let kn = layers[i].mixer.k_norm_host.as_ref().unwrap();
            let idx = if idx_dev_on {
                match (
                    layers[i].mixer.idx_q.as_ref(),
                    layers[i].mixer.idx_k.as_ref(),
                    layers[i].mixer.idx_q_norm.as_ref(),
                    layers[i].mixer.idx_k_norm.as_ref(),
                ) {
                    (Some(_), Some(_), Some(iqn), Some(ikn)) => match (
                        ctx.buffer_from_slice(iqn),
                        ctx.buffer_from_slice(ikn),
                        ctx.alloc_buffer(kv_cap * idx_dim * 4),
                        ctx.alloc_buffer(idx_pool_rows * idx_dim * 4),
                    ) {
                        (Ok(q_norm), Ok(k_norm), Ok(raw), Ok(pooled)) => Some(IdxDev {
                            raw,
                            pooled,
                            q_norm,
                            k_norm,
                        }),
                        _ => {
                            idx_dev_ok = false;
                            None
                        }
                    },
                    _ => None,
                }
            } else {
                None
            };
            match (
                ctx.alloc_buffer(kv_layer_bytes),
                ctx.alloc_buffer(kv_layer_bytes),
                ctx.buffer_from_slice(qn),
                ctx.buffer_from_slice(kn),
            ) {
                (Ok(kvk), Ok(kvv), Ok(q_norm), Ok(k_norm)) => kv_dev.push(Some(AttnDev {
                    kvk,
                    kvv,
                    q_norm,
                    k_norm,
                    idx,
                    q8: kv_q8,
                })),
                _ => {
                    return Err(unsupported("the KV cache does not fit in VRAM"));
                }
            }
        }
        // Past `top_k` attention without the indexer would silently attend to everything.
        if idx_heads > 0 && max_ctx > idx_top_k && !(idx_dev_on && idx_dev_ok && idx_heads <= 16) {
            return Err(unsupported("no device indexer for contexts past top_k"));
        }
        let idx_scratch = if idx_dev_on {
            Some(mk_f32(batch_max * idx_heads * idx_dim)?)
        } else {
            None
        };
        let idx_scores = if idx_dev_on {
            Some(mk_f32(batch_max * idx_pool_rows)?)
        } else {
            None
        };
        let idx_ids = if idx_dev_on {
            Some(ctx.alloc_buffer(batch_max * top_pool * 4).map_err(map_e)?)
        } else {
            None
        };
        let idx_cnt = if idx_dev_on { Some(mk_f32(batch_max)?) } else { None };
        let attn_q = mk_f32(batch_max * n_head * head_dim)?;
        let attn_o = mk_f32(batch_max * n_head * head_dim)?;
        let attn_g = mk_f32(batch_max * n_head * head_dim)?;
        let attn_kv = mk_f32(batch_max * 2 * n_head_kv * head_dim)?;
        let split_slots =
            (SPARSE_ATTN_SPLIT_TILE * HipMoeOps::QWEN4_SPARSE_SPLITS as usize).max(4 * HipHybridOps::QWEN4_ATTN_MAX_SPLITS as usize);
        let attn_split = mk_f32(split_slots * n_head * (head_dim + 2))?;
        // res_dev pipeline buffers (allocated before the expert budget, like every other device buffer).
        let res_dev = mk_f32(hc * n_embd)?;
        let cur_dev = mk_f32(n_embd)?;
        let y_dev = mk_f32(n_embd)?;
        let inject_dev = mk_f32(hc)?;
        let sg_dev = mk_f32(1)?;
        let argmax_pv = mk_f32(256)?;
        let argmax_pi = ctx.alloc_buffer(256 * 4).map_err(map_e)?;
        let argmax_out = ctx.alloc_buffer(4).map_err(map_e)?;
        let verify_res = mk_f32(5 * hc * n_embd)?;
        let verify_ple = mk_f32(5 * n_embd)?;
        let verify_pos = ctx.alloc_buffer(5 * 3 * 4).map_err(map_e)?;
        let verify_hidden = mk_f32(5 * hc * n_embd)?;
        let verify_argmax = ctx.alloc_buffer(5 * 4).map_err(map_e)?;
        let verify_logits = mk_f32(5 * n_vocab)?;
        let pos_meta = ctx.alloc_buffer(3 * 4).map_err(map_e)?;

        // Routed experts, three tiers: VRAM (`hipMalloc`) first, then pinned host-mapped GTT
        // (`hipHostMallocMapped` + `hipHostGetDevicePointer`, read zero-copy by the kernels), then the CPU mmap.
        // OCAK_QWEN4_VRAM_EXPERTS_MB / OCAK_QWEN4_GTT_EXPERTS_MB override the budgets;
        // OCAK_QWEN4_HIP_EXPERTS=0 keeps every layer on the CPU.
        let exps_on = !std::env::var("OCAK_QWEN4_HIP_EXPERTS").is_ok_and(|v| v == "0" || v == "false");
        let env_mb = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|mb| (mb as usize) << 20)
        };
        let (free_vram, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        // HIP may not see what other programs use; the driver's own numbers do.
        let free_vram = crate::engine::load_free_vram(crate::BackendKind::Hip).map_or(free_vram, |f| free_vram.min(f as usize));
        // VRAM LRU cache for the GTT-resident experts is carved out of the expert budget first.
        let experts_total: usize = (0..layers.len())
            .map(|il| {
                let f = &layers[il].ffn;
                (f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes) as usize
            })
            .sum();
        let vram_override = env_mb("OCAK_QWEN4_VRAM_EXPERTS_MB");
        let reserve = if output_gpu.is_some() { 1536usize << 20 } else { 1024 << 20 };
        // MTP experts get their own small VRAM cache (Vulkan default 48 slots), carved from the same
        // cache budget so total planned VRAM = free - reserve is unchanged.
        let mtp_reserve = if exps_on { mtp_cache_reserve(&g, layers.len(), n_used) } else { 0 };
        // Default cache: keep ~35 expert slots per GTT layer (the old sweep saturated there), so a model
        // with large experts and many GTT layers (UD-IQ4_XS) gets more cache while a smaller one stays near
        // 640 MiB. GTT layer count depends on the cache budget, so iterate the fixed point a few times.
        let want_four_drafts = std::env::var("OCAK_MTP_DRAFTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| n >= 4);
        let cache_override = env_mb("OCAK_QWEN4_EXPERT_CACHE_MB");
        let mut cache_budget = cache_override.unwrap_or_else(|| {
            if total_vram < (10 << 30) || experts_total.saturating_add(1024 << 20) <= free_vram {
                return 0;
            }
            let avg_layer = (experts_total / layers.len().max(1)) as u64;
            let avg_expert = (avg_layer / n_expert.max(1) as u64).max(1);
            // The 4-draft verify batch needs >= 40 slots/layer for the batched cache overlap path.
            let target_slots = if want_four_drafts { 44u64 } else { 35u64 };
            let max_cache = ((if want_four_drafts { 2048usize } else { 1536usize }) << 20)
                .saturating_sub(mtp_reserve)
                .max(640 << 20);
            let mut cache = (640usize << 20).min(max_cache);
            for _ in 0..4 {
                let vb = free_vram.saturating_sub(reserve).saturating_sub(cache).saturating_sub(mtp_reserve);
                let n_vram = ((vb as u64) / avg_layer.max(1)).min(layers.len() as u64);
                let n_gtt = (layers.len() as u64).saturating_sub(n_vram).max(1);
                let need = n_gtt * target_slots * avg_expert;
                let next = (need as usize).clamp(640 << 20, max_cache);
                let aligned = ((next + ((1 << 20) - 1)) & !((1 << 20) - 1)).min(max_cache);
                if aligned == cache {
                    break;
                }
                cache = aligned;
            }
            cache
        });
        let mut vram_budget = if exps_on {
            // amdgpu happily overcommits VRAM and then migrates live buffers to GTT, which is 20-40x
            // slower for every weight touched; a hard hipMalloc failure at load is the good case.
            vram_override
                .unwrap_or_else(|| {
                    free_vram
                        .saturating_sub(reserve)
                        .saturating_sub(cache_budget)
                        .saturating_sub(mtp_reserve)
                })
                .min(free_vram.saturating_sub(128 << 20))
        } else {
            0
        };
        let gtt_budget = if exps_on {
            env_mb("OCAK_QWEN4_GTT_EXPERTS_MB").unwrap_or_else(default_gtt_budget)
        } else {
            0
        };
        let shape_ok = |f: &HipFfn| -> bool {
            let (gk, gm) = (f.gate_exps.info.ne[0] as usize, f.gate_exps.info.ne[1] as usize);
            let (uk, um) = (f.up_exps.info.ne[0] as usize, f.up_exps.info.ne[1] as usize);
            let (dk, dm) = (f.down_exps.info.ne[0] as usize, f.down_exps.info.ne[1] as usize);
            gk == n_embd
                && uk == n_embd
                && gm == um
                && dk == gm
                && dm == n_embd
                && gk % 32 == 0
                && gm % 32 == 0
                && matches!(
                    (
                        hip_wtype(f.gate_exps.info.ty),
                        hip_wtype(f.up_exps.info.ty),
                        hip_wtype(f.down_exps.info.ty)
                    ),
                    (Ok(_), Ok(_), Ok(_))
                )
        };
        let mut cands: Vec<(usize, usize)> = Vec::new();
        if exps_on && (vram_budget > 0 || gtt_budget > 0) {
            for (il, l) in layers.iter().enumerate() {
                if !shape_ok(&l.ffn) {
                    continue;
                }
                let bytes = (l.ffn.gate_exps.info.n_bytes + l.ffn.up_exps.info.n_bytes + l.ffn.down_exps.info.n_bytes) as usize;
                cands.push((bytes, il));
            }
            cands.sort_unstable();
        }
        // Smallest layers first fill VRAM (the most layers per byte); the remaining largest go to GTT
        // (they are the most expensive on the CPU during prefill).
        let align256 = |b: usize| (b + 255) & !255;
        let place = |vram_b: usize| -> (Vec<usize>, Vec<usize>) {
            let mut in_vram = vec![false; layers.len()];
            let mut vram_pick = Vec::new();
            let mut vram_plan = 0usize;
            for &(bytes, il) in &cands {
                if vram_plan + bytes <= vram_b {
                    vram_plan += bytes;
                    in_vram[il] = true;
                    vram_pick.push(il);
                }
            }
            let mut gtt_pick = Vec::new();
            let mut gtt_plan = 0usize;
            for &(bytes, il) in cands.iter().rev() {
                if in_vram[il] {
                    continue;
                }
                if gtt_plan + bytes <= gtt_budget {
                    gtt_plan += bytes;
                    gtt_pick.push(il);
                }
            }
            (vram_pick, gtt_pick)
        };
        let (mut vram_pick, mut gtt_pick) = place(vram_budget);
        // Stage 2B: size the shared staging arena from the first pass's GTT layers (2 sets of the
        // largest GTT layer tensors, 256-byte aligned) and re-run placement with the smaller VRAM
        // budget. Accept the second plan only if every VRAM layer is kept, so the VRAM placement is
        // unchanged from the baseline (26 layers). The sets alias the decode cache region of the
        // arena; the caller invalidates each staged layer's cache after its chunk completes.
        let mut arena_budget = cache_budget;
        let mut set_bytes = 0usize;
        let (mut gm, mut um, mut dm) = (0usize, 0usize, 0usize);
        // Staging is on by default for every GTT expert format, IQ4_XS included (approved 2026-12-31):
        // with the 1024-row default chunk and the tiled/X2 kernels it gives 25-60% IQ4 prefill gains
        // and is bitwise-identical to direct reads; measured cost is ~7% graphed decode. The staging
        // sets alias the decode cache region, and each staged layer's cache is invalidated after its
        // chunk completes. `OCAK_QWEN4_NO_STAGE=1` disables staging; `OCAK_QWEN4_STAGE_MIN=N` changes
        // the minimum chunk size (default 64).
        let mut stage_on = exps_on
            && cache_budget > 0
            && !gtt_pick.is_empty()
            && vram_override.is_none()
            && !std::env::var("OCAK_QWEN4_NO_STAGE").is_ok_and(|v| v == "1" || v == "true");
        if stage_on {
            for &il in &gtt_pick {
                let f = &layers[il].ffn;
                gm = gm.max(f.gate_exps.info.n_bytes as usize);
                um = um.max(f.up_exps.info.n_bytes as usize);
                dm = dm.max(f.down_exps.info.n_bytes as usize);
            }
            set_bytes = align256(gm) + align256(um) + align256(dm);
            let arena_needed = 2 * set_bytes;
            let vram_budget_2 = free_vram
                .saturating_sub(reserve)
                .saturating_sub(arena_needed.max(cache_budget))
                .saturating_sub(mtp_reserve)
                .min(free_vram.saturating_sub(128 << 20));
            let (vp2, gp2) = place(vram_budget_2);
            if vp2.len() >= vram_pick.len() {
                arena_budget = arena_needed.max(cache_budget);
                vram_budget = vram_budget_2;
                vram_pick = vp2;
                gtt_pick = gp2;
            } else {
                stage_on = false;
                arena_budget = cache_budget;
                set_bytes = 0;
            }
        }
        if cache_override.is_none() && vram_override.is_none() && cache_budget > 0 {
            // Give VRAM left over below the placed layer count to the expert cache instead of
            // leaving it idle; the layer placement stays unchanged.
            let planned: usize = vram_pick
                .iter()
                .map(|&il| {
                    let f = &layers[il].ffn;
                    (f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes) as usize
                })
                .sum();
            let slack = vram_budget.saturating_sub(planned) & !((1usize << 20) - 1);
            if slack > 0 {
                cache_budget = arena_budget + slack;
                if stage_on {
                    arena_budget = cache_budget;
                }
            }
        }
        let want_any = !vram_pick.is_empty() || !gtt_pick.is_empty();
        // Device attention needs these kernels too, so they are compiled even when all experts stay on the CPU.
        let moe_ops = Some(HipMoeOps::compile(&ctx).map_err(map_e)?);
        let mut placed: Vec<usize> = Vec::new();
        let (mut vram_used, mut gtt_used) = (0usize, 0usize);
        if want_any {
            let order: Vec<(usize, bool)> = vram_pick
                .iter()
                .map(|&i| (i, false))
                .chain(gtt_pick.iter().map(|&i| (i, true)))
                .collect();
            for (il, want_gtt) in order {
                let need = {
                    let f = &layers[il].ffn;
                    (f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes) as usize
                };
                let alloc = |in_gtt: bool| -> Option<(HipBuffer, HipBuffer, HipBuffer, usize)> {
                    let f = &layers[il].ffn;
                    let one = |m: &Mat| -> Option<(HipBuffer, usize)> {
                        let raw = g.tensor_data(&m.info);
                        let b = if in_gtt {
                            ctx.host_mapped_buffer_from_slice(raw).ok()?
                        } else {
                            ctx.buffer_from_slice(raw).ok()?
                        };
                        Some((b, raw.len()))
                    };
                    let (gb, gl) = one(&f.gate_exps)?;
                    let (ub, ul) = one(&f.up_exps)?;
                    let (db, dl) = one(&f.down_exps)?;
                    Some((gb, ub, db, gl + ul + dl))
                };
                let mut in_gtt = want_gtt;
                let got = alloc(in_gtt).or_else(|| {
                    if !in_gtt && gtt_used + need <= gtt_budget {
                        in_gtt = true;
                        alloc(true)
                    } else {
                        None
                    }
                });
                let Some((gb, ub, db, bytes)) = got else {
                    eprintln!("ocak: qwen4exp HIP expert placement stopped at layer {il} (VRAM and GTT full)");
                    continue;
                };
                let f = &mut layers[il].ffn;
                f.gate_exps_gpu = Some(gb);
                f.up_exps_gpu = Some(ub);
                f.down_exps_gpu = Some(db);
                f.exps_gtt = in_gtt;
                if in_gtt {
                    gtt_used += bytes;
                } else {
                    vram_used += bytes;
                }
                placed.push(il);
            }
            let n_vram = placed.iter().filter(|&&il| !layers[il].ffn.exps_gtt).count();
            eprintln!(
                "ocak: qwen4exp HIP routed experts: {n_vram}/{} layers in VRAM ({:.0} MiB of {:.0} MiB), {} in pinned GTT ({:.0} MiB of {:.0} MiB), {} on CPU",
                layers.len(),
                vram_used as f64 / (1024.0 * 1024.0),
                vram_budget as f64 / (1024.0 * 1024.0),
                placed.len() - n_vram,
                gtt_used as f64 / (1024.0 * 1024.0),
                gtt_budget as f64 / (1024.0 * 1024.0),
                layers.len() - placed.len()
            );
        }
        let stage_min = std::env::var("OCAK_QWEN4_STAGE_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64);
        let mut stage: Option<HipPrefillStage> = None;
        let mut cache_slots_per_layer = 0usize;
        if cache_budget > 0 && moe_ops.is_some() {
            let mut gtt_layers: Vec<usize> = placed.iter().copied().filter(|&il| layers[il].ffn.exps_gtt).collect();
            // Stage 2B: the FFN runs layers in ascending `il` order, so the double-buffer slot parity must
            // follow that processing order. `placed` is not necessarily sorted by `il`; sort so
            // `gtt_layers[j]` is the j-th GTT layer in processing order and `pos_of_layer[il]` is its slot.
            gtt_layers.sort_unstable();
            if !gtt_layers.is_empty() {
                let per = cache_budget / gtt_layers.len();
                // Stage 2B: the decode cache slots and both staging sets share one arena; the sets
                // alias the cache region, so each staged layer's cache is invalidated after its chunk.
                let mut arena = if stage_on {
                    match ctx.alloc_buffer(arena_budget) {
                        Ok(a) => Some(a),
                        Err(e) => {
                            eprintln!("ocak: qwen4exp HIP staging arena allocation failed ({e}); staging off");
                            None
                        }
                    }
                } else {
                    None
                };
                let mut cur = 0usize;
                for &il in &gtt_layers {
                    let f = &layers[il].ffn;
                    let (gk, gm0) = (f.gate_exps.info.ne[0] as u32, f.gate_exps.info.ne[1] as u32);
                    let (uk, um0) = (f.up_exps.info.ne[0] as u32, f.up_exps.info.ne[1] as u32);
                    let (dk, dm0) = (f.down_exps.info.ne[0] as u32, f.down_exps.info.ne[1] as u32);
                    let (Ok(tg), Ok(tu), Ok(td)) = (
                        hip_wtype(f.gate_exps.info.ty),
                        hip_wtype(f.up_exps.info.ty),
                        hip_wtype(f.down_exps.info.ty),
                    ) else {
                        continue;
                    };
                    let slices = [
                        tg.row_bytes(gk) as u64 * gm0 as u64,
                        tu.row_bytes(uk) as u64 * um0 as u64,
                        td.row_bytes(dk) as u64 * dm0 as u64,
                    ];
                    let total: u64 = slices.iter().sum();
                    let slots = (per as u64 / total.max(1)) as usize;
                    if slots < n_used {
                        continue;
                    }
                    let cache = match &arena {
                        Some(a) => crate::expert_cache::HipExpertCache::new_in_arena(&ctx, a, cur, &slices, n_expert, slots),
                        None => crate::expert_cache::HipExpertCache::new(&ctx, &slices, n_expert, slots),
                    };
                    if let Some(c) = cache {
                        if arena.is_some() {
                            cur += slices.iter().map(|&b| align256(b as usize * slots)).sum::<usize>();
                        }
                        audit::register_expert_cache(c.state.clone(), (crate::expert_cache::counter_offset(n_expert, c.slots) * 4) as u64);
                        layers[il].ffn.cache = Some(c);
                        cache_slots_per_layer = slots;
                    } else if cache_slots_per_layer == 0 {
                        eprintln!(
                            "ocak: qwen4exp expert cache slot pool did not fit in VRAM ({slots} slots of {:.2} MiB)",
                            total as f64 / (1024.0 * 1024.0)
                        );
                        break;
                    }
                }
                if cache_slots_per_layer > 0 {
                    eprintln!(
                        "ocak: qwen4exp HIP expert cache: {cache_slots_per_layer} VRAM slots in each of {} GTT layers ({:.0} MiB)",
                        gtt_layers.len(),
                        cache_budget as f64 / (1024.0 * 1024.0)
                    );
                }
                // Carve the two staging sets from the arena at offset 0 (aliased with the cache region).
                if stage_on {
                    if let Some(a) = arena.as_mut() {
                        if 2 * set_bytes <= a.size() {
                            let (ga, ua, da) = (align256(gm), align256(um), align256(dm));
                            let set = |off: usize| -> Option<HipStageSet> {
                                Some(HipStageSet {
                                    gate: a.sub_buffer(off, ga).ok()?,
                                    up: a.sub_buffer(off + ga, ua).ok()?,
                                    down: a.sub_buffer(off + ga + ua, da).ok()?,
                                })
                            };
                            match (
                                set(0),
                                set(set_bytes),
                                ctx.create_stream(),
                                ctx.create_event(false),
                                ctx.create_event(false),
                                ctx.create_event(false),
                                ctx.create_event(false),
                            ) {
                                (Some(s0), Some(s1), Ok(cs), Ok(e0), Ok(e1), Ok(f0), Ok(f1)) => {
                                    let mut pos_of_layer = vec![None; layers.len()];
                                    for (k, &il) in gtt_layers.iter().enumerate() {
                                        pos_of_layer[il] = Some(k);
                                    }
                                    let layer_bytes: Vec<(usize, usize, usize)> = gtt_layers
                                        .iter()
                                        .map(|&il| {
                                            let f = &layers[il].ffn;
                                            (
                                                f.gate_exps.info.n_bytes as usize,
                                                f.up_exps.info.n_bytes as usize,
                                                f.down_exps.info.n_bytes as usize,
                                            )
                                        })
                                        .collect();
                                    stage = Some(HipPrefillStage {
                                        arena: a.clone(),
                                        sets: [s0, s1],
                                        copy_stream: cs,
                                        staged: [e0, e1],
                                        free: [f0, f1],
                                        gtt_layers: gtt_layers.clone(),
                                        layer_bytes,
                                        pos_of_layer,
                                    });
                                    eprintln!(
                                        "ocak: qwen4exp HIP prefill staging: 2 x {:.0} MiB (shared expert arena {:.0} MiB)",
                                        set_bytes as f64 / (1024.0 * 1024.0),
                                        arena_budget as f64 / (1024.0 * 1024.0)
                                    );
                                }
                                _ => eprintln!("ocak: qwen4exp HIP staging setup failed; running without staging"),
                            }
                        } else {
                            eprintln!("ocak: qwen4exp HIP staging sets exceed the arena; running without staging");
                        }
                    }
                }
            }
        }
        // Room for every routed id of a full batch (small-batch verify resolves per token at an offset).
        let cache_slot_ids = ctx.alloc_buffer(batch_max * n_used * 4).map_err(map_e)?;
        // One miss list per batch token for the pipelined short-batch verify path (512-byte stride).
        let cache_misses = ctx.alloc_buffer(batch_max * CACHE_MISS_STRIDE).map_err(map_e)?;
        if audit::enabled() {
            for (il, l) in layers.iter().enumerate() {
                let dev = if !placed.contains(&il) {
                    "cpu-expert"
                } else if l.ffn.exps_gtt {
                    "gtt-expert"
                } else {
                    "vram-expert"
                };
                for m in [&l.ffn.gate_exps, &l.ffn.up_exps, &l.ffn.down_exps] {
                    audit::record_tensor(&m.info.ty.name(), dev, m.info.n_bytes);
                }
            }
        }
        let ex = if placed.is_empty() {
            None
        } else {
            let (mut max_gu, mut max_dn, mut max_q) = (0usize, 0usize, 0usize);
            for &il in &placed {
                let f = &layers[il].ffn;
                let rows_gu = f.gate_exps.info.ne[1] as usize;
                let k_gu = f.gate_exps.info.ne[0] as usize;
                let rows_d = f.down_exps.info.ne[1] as usize;
                let k_d = f.down_exps.info.ne[0] as usize;
                max_gu = max_gu.max(rows_gu);
                max_dn = max_dn.max(rows_d);
                max_q = max_q.max(k_gu).max(n_used * k_d).max(n_used * rows_gu);
            }
            let mk_f32 = |n: usize| ctx.alloc_buffer(n * 4).map_err(map_e);
            let gu = batch_max * n_used * max_gu;
            let dn = batch_max * n_used * max_dn;
            let out = batch_max * max_dn.max(n_embd);
            let qbuf = batch_max * max_q;
            let qsc = (batch_max * max_q / 32 + 1) * 16;
            let list = (n_expert * (batch_max + 1)) * 4;
            Some(HipExScratch {
                gate: mk_f32(gu)?,
                up: mk_f32(gu)?,
                act: mk_f32(gu)?,
                down: mk_f32(dn)?,
                out: mk_f32(out)?,
                qbuf: ctx.alloc_buffer(qbuf).map_err(map_e)?,
                qsc: ctx.alloc_buffer(qsc).map_err(map_e)?,
                ids: ctx.alloc_buffer(batch_max * n_used * 4).map_err(map_e)?,
                wts: mk_f32(batch_max * n_used)?,
                list: ctx.alloc_buffer(list).map_err(map_e)?,
            })
        };

        {
            let exb = ex.as_ref().map_or(0usize, |s| {
                [
                    s.gate.size(),
                    s.up.size(),
                    s.act.size(),
                    s.down.size(),
                    s.out.size(),
                    s.qbuf.size(),
                    s.qsc.size(),
                    s.ids.size(),
                    s.wts.size(),
                    s.list.size(),
                ]
                .iter()
                .sum()
            });
            let mx = |o: &Option<HipBuffer>| o.as_ref().map_or(0usize, |b| b.size());
            let tot = ple_g_batch.size()
                + ple_nrm_batch.size()
                + hc_inject.size()
                + bx.size()
                + ba_batch.size()
                + bxq.size()
                + bxsc.size()
                + by.size()
                + res_batch.size()
                + cur_batch.size()
                + y_batch.size()
                + ple_emb_batch.size()
                + sg_batch.size()
                + hc_inp_batch.size()
                + mx(&idx_scratch)
                + mx(&idx_scores)
                + mx(&idx_ids)
                + mx(&idx_cnt)
                + attn_q.size()
                + attn_o.size()
                + attn_g.size()
                + attn_kv.size()
                + cache_slot_ids.size()
                + cache_misses.size()
                + exb;
            eprintln!(
                "ocak: qwen4exp HIP prefill batch: {batch_max} rows, {:.1} MiB batch scratch",
                tot as f64 / (1024.0 * 1024.0)
            );
        }
        let mtp_path = if std::env::var_os("OCAK_DISABLE_MTP").is_some() || std::env::var("OCAK_QWEN4_MTP").is_ok_and(|v| v == "0") {
            None
        } else {
            find_mtp_file(&g)
        };
        let mut ex = Self {
            g,
            ctx,
            stream,
            cache_stream,
            cache_fork,
            cache_gateup,
            cache_down,
            kernels,
            iq_kernels,
            iq_tbl,
            ops,
            hops,
            qops,
            blas,
            blas_tuned,
            blas_scratch: std::cell::RefCell::new(None),
            blas_act_f16: std::cell::RefCell::new(None),
            blas_out_f16: std::cell::RefCell::new(None),
            blas_w_f16: std::cell::RefCell::new(None),
            layers,
            tok_embd,
            output,
            output_gpu,
            logit_buf,
            head,
            ple_table,
            ple_hash,
            st,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n_embd],
            n_embd,
            hc,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            rope_base,
            eps,
            ssm_k_heads,
            ssm_v_heads,
            ssm_dim,
            ssm_conv,
            n_expert,
            n_used,
            n_ff_sh,
            max_ctx,
            batch_max,
            idx_heads,
            idx_dim,
            idx_top_k,
            kpool,
            rope_delta: 0,
            rope_sections,
            xn,
            lo,
            gate,
            x,
            xq,
            xsc,
            sh_x,
            sh_xq,
            sh_xsc,
            ple_emb,
            ple_key_buf,
            ple_keyn_buf,
            ple_qn_buf,
            ple_val_buf,
            ple_g_buf,
            ple_nrm_buf,
            ple_g_batch,
            ple_nrm_batch,
            ple_dev_hist_dirty: false,
            ple_host_hist_dirty: false,
            hc_inject,
            bx,
            split_buf,
            ba_batch,
            kv_dev,
            kv_cap,
            kv_base,
            kv_fallback_started: false,
            kv_q8,
            attn_q,
            attn_o,
            attn_g,
            attn_kv,
            attn_split,
            res_dev,
            cur_dev,
            y_dev,
            inject_dev,
            sg_dev,
            bxq,
            bxsc,
            by,
            res_batch,
            cur_batch,
            y_batch,
            ple_emb_batch,
            sg_batch,
            hc_inp_batch,
            moe_ops,
            ex,
            mtp: None,
            h_last: vec![0.0; ch],
            ver: None,
            ver_cap: 0,
            ver_snap_conv: vec![None; n_layer],
            ver_snap_ssm: vec![None; n_layer],
            ver_snap_res: Vec::new(),
            ver_snap_ple: Vec::new(),
            cache_slot_ids,
            cache_misses,
            stage,
            stage_min,
            idx_scratch,
            idx_scores,
            idx_ids,
            idx_cnt,
            argmax_pv,
            argmax_pi,
            argmax_out,
            verify_res,
            verify_ple,
            verify_pos,
            verify_hidden,
            verify_argmax,
            verify_logits,
            verify_graph: None,
            last_argmax: 0,
            pos_meta,
            graph_exec: None,
        };
        if let Some(path) = mtp_path {
            if let Ok(mg) = GgufFile::open(&path) {
                let mg = Arc::new(mg);
                match ex.attach_mtp(mg) {
                    Ok(()) => eprintln!("ocak: qwen4exp HIP MTP head attached ({})", path.display()),
                    Err(e) => eprintln!("ocak: qwen4exp HIP MTP head not usable: {e}"),
                }
            }
        }
        if audit::enabled() {
            let total: u64 = ex.g.tensors.iter().map(|t| t.n_bytes).sum();
            let rec = audit::recorded_tensor_bytes();
            eprintln!(
                "[hip-audit] inventory: {:.1} MiB recorded; main GGUF has {:.1} MiB of tensors",
                rec as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(ex)
    }

    /// Uploads the MTP head from `mg` (see `Qwen4Exec::load_mtp_for`): one full-attention block with its own
    /// KV/indexer caches, `eh_proj`, and the head mixer; its routed experts stay host-resident.
    fn attach_mtp(&mut self, mg: Arc<GgufFile>) -> Result<(), EngineError> {
        let n_layers = self.layers.len();
        let w = crate::qwen4_exec::Qwen4Exec::load_mtp_for(&mg, n_layers, self.n_embd, self.kpool)
            .ok_or_else(|| unsupported("not a matching Qwen4 MTP file"))?;
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            idx,
        } = &w.layer.mixer
        else {
            return Err(unsupported("MTP block is not a full-attention layer"));
        };
        let upm = |m: &Mat| upload_mat(&self.ctx, &mg, &m.info);
        let mixer = HipMixer {
            q: Some(upm(q)?),
            k: Some(upm(k)?),
            v: Some(upm(v)?),
            o: Some(upm(o)?),
            q_norm_host: Some(q_norm.clone()),
            k_norm_host: Some(k_norm.clone()),
            qkvz: None,
            beta_alpha: None,
            ssm_out: None,
            gdn: None,
            idx_q: match idx {
                Some(ix) => Some(upm(&ix.q_proj)?),
                None => None,
            },
            idx_k: match idx {
                Some(ix) => Some(upm(&ix.k_proj)?),
                None => None,
            },
            idx_q_norm: idx.as_ref().map(|ix| ix.q_norm.clone()),
            idx_k_norm: idx.as_ref().map(|ix| ix.k_norm.clone()),
        };
        let f = &w.layer.ffn;
        let mut ffn = HipFfn {
            router: Some(upm(&f.router)?),
            gate_exps: Mat {
                info: f.gate_exps.info.clone(),
            },
            up_exps: Mat {
                info: f.up_exps.info.clone(),
            },
            down_exps: Mat {
                info: f.down_exps.info.clone(),
            },
            gate_exps_gpu: None,
            up_exps_gpu: None,
            down_exps_gpu: None,
            exps_gtt: false,
            cache: None,
            gate_sh: upm(&f.gate_sh)?,
            up_sh: upm(&f.up_sh)?,
            down_sh: upm(&f.down_sh)?,
            gate_sh_inp: f.gate_sh_inp.clone(),
            gate_inp_dev: self.ctx.buffer_from_slice(&f.gate_sh_inp).ok(),
        };
        // Stage 3B: the MTP head's 432 MiB of Q4_K experts go to pinned GTT (device-readable, no VRAM
        // budget impact) so draft/verify use the GPU expert path instead of CPU matvecs.
        let mut mtp_experts_gtt = false;
        if mtp_experts_enabled() && self.moe_ops.is_some() && self.ex.is_some() {
            let up_gtt = |m: &Mat| -> Option<HipBuffer> {
                let raw = mg.tensor_data(&m.info);
                self.ctx.host_mapped_buffer_from_slice(raw).ok()
            };
            match (up_gtt(&f.gate_exps), up_gtt(&f.up_exps), up_gtt(&f.down_exps)) {
                (Some(gb), Some(ub), Some(db)) => {
                    ffn.gate_exps_gpu = Some(gb);
                    ffn.up_exps_gpu = Some(ub);
                    ffn.down_exps_gpu = Some(db);
                    ffn.exps_gtt = true;
                    mtp_experts_gtt = true;
                }
                _ => {
                    eprintln!("ocak: qwen4exp HIP MTP experts could not be placed in pinned GTT; using CPU");
                }
            }
        }
        if mtp_experts_gtt {
            let slots = mtp_cache_slots();
            if slots >= 8 && slots >= self.n_used {
                let (gk, gm0) = (ffn.gate_exps.info.ne[0] as u32, ffn.gate_exps.info.ne[1] as u32);
                let (uk, um0) = (ffn.up_exps.info.ne[0] as u32, ffn.up_exps.info.ne[1] as u32);
                let (dk, dm0) = (ffn.down_exps.info.ne[0] as u32, ffn.down_exps.info.ne[1] as u32);
                if let (Ok(tg), Ok(tu), Ok(td)) = (
                    hip_wtype(ffn.gate_exps.info.ty),
                    hip_wtype(ffn.up_exps.info.ty),
                    hip_wtype(ffn.down_exps.info.ty),
                ) {
                    let slices = [
                        tg.row_bytes(gk) as u64 * gm0 as u64,
                        tu.row_bytes(uk) as u64 * um0 as u64,
                        td.row_bytes(dk) as u64 * dm0 as u64,
                    ];
                    match crate::expert_cache::HipExpertCache::new(&self.ctx, &slices, self.n_expert, slots) {
                        Some(c) => {
                            audit::register_expert_cache(
                                c.state.clone(),
                                (crate::expert_cache::counter_offset(self.n_expert, c.slots) * 4) as u64,
                            );
                            eprintln!(
                                "ocak: qwen4exp HIP MTP expert cache: {slots} VRAM slots ({:.1} MiB)",
                                (slices.iter().sum::<u64>() * slots as u64) as f64 / (1024.0 * 1024.0)
                            );
                            ffn.cache = Some(c);
                        }
                        None => eprintln!("ocak: qwen4exp HIP MTP expert cache did not fit in VRAM; reading GTT experts"),
                    }
                }
            }
        }
        for m in [&f.gate_exps, &f.up_exps, &f.down_exps] {
            audit::record_tensor(
                &m.info.ty.name(),
                if mtp_experts_gtt { "gtt-expert" } else { "cpu-expert" },
                m.info.n_bytes,
            );
        }
        audit::record_tensor("F32", "cpu", ((w.enorm.len() + w.hnorm.len() + f.gate_sh_inp.len()) * 4) as u64);
        let hc_attn = upload_hc_from(&mg, &self.ctx, &w.layer.hc_attn)?;
        let hc_ffn = upload_hc_from(&mg, &self.ctx, &w.layer.hc_ffn)?;
        let head = upload_hc_from(&mg, &self.ctx, &w.head)?;
        let eh_proj = upload_mat(&self.ctx, &mg, &w.eh_proj.info)?;
        let mtp_dev = self.alloc_mtp_attn_dev(&mixer).map(|ad| MtpDev { ad, graph: None });
        let layer = HipLayer {
            hc_attn,
            hc_ffn,
            mixer,
            ffn,
            ple_key: None,
            ple_value: None,
            ple_norm_key: None,
            ple_norm_query: None,
            ple_norm_conv: None,
            ple_conv: None,
            ple_key_dev: None,
            ple_value_dev: None,
            ple_norm_key_dev: None,
            ple_norm_query_dev: None,
            ple_norm_conv_dev: None,
            ple_conv_dev: None,
            ple_hist_dev: None,
        };
        self.mtp = Some(MtpHip {
            g: mg,
            layer,
            eh_proj,
            enorm: w.enorm,
            hnorm: w.hnorm,
            head,
            st: MtpState::default(),
            dev: mtp_dev,
            last_res: vec![0.0; self.hc * self.n_embd],
            logits: vec![0.0; self.output.info.ne[1] as usize],
        });
        Ok(())
    }

    /// Device path for the MTP draft block is usable on this run: requires the res_dev pipeline, a
    /// capturable graph, the device output head, MoE/FFN scratch and a context that fits the device KV.
    fn mtp_dev_eligible(&self) -> bool {
        mtp_dev_enabled()
            && res_dev_enabled()
            && hip_graph_enabled()
            && !hip_profile_kernels_only()
            && res_dev_host_mask() == 0
            && self.moe_ops.is_some()
            && self.ex.is_some()
            && self.output_gpu.is_some()
            && self.kv_cap > 0
    }

    /// Allocates the MTP draft block's own device KV/indexer state (same layout as a main full-attention
    /// layer). Returns None when the device draft path is not eligible or the buffers do not fit.
    fn alloc_mtp_attn_dev(&self, mixer: &HipMixer) -> Option<AttnDev> {
        if std::env::var_os("OCAK_MTP_PROFILE").is_some() {
            eprintln!(
                "[mtp-profile] mtp device state: enabled={} res_dev={} graph={} profile={} mask={} moe={} ex={} out={} kv_cap={} max_ctx={} idx_top_k={}",
                mtp_dev_enabled(),
                res_dev_enabled(),
                hip_graph_enabled(),
                std::env::var_os("OCAK_HIP_PROFILE").is_some(),
                res_dev_host_mask(),
                self.moe_ops.is_some(),
                self.ex.is_some(),
                self.output_gpu.is_some(),
                self.kv_cap,
                self.max_ctx,
                self.idx_top_k,
            );
        }
        if !self.mtp_dev_eligible() {
            return None;
        }
        let (Some(qn), Some(kn)) = (mixer.q_norm_host.as_ref(), mixer.k_norm_host.as_ref()) else {
            return None;
        };
        let idx_dev_on = self.idx_heads > 0
            && self.idx_dim > 0
            && self.idx_dim <= 128
            && self.kpool > 0
            && self.idx_top_k / self.kpool > 0
            && self.max_ctx > self.idx_top_k;
        let need_idx = mixer.idx_k.is_some() && self.max_ctx > self.idx_top_k;
        if need_idx && (self.idx_scores.is_none() || self.idx_ids.is_none() || self.idx_cnt.is_none()) {
            return None;
        }
        let idx = if idx_dev_on {
            match (
                mixer.idx_q.as_ref(),
                mixer.idx_k.as_ref(),
                mixer.idx_q_norm.as_ref(),
                mixer.idx_k_norm.as_ref(),
            ) {
                (Some(_), Some(_), Some(iqn), Some(ikn)) => {
                    let pool_rows = self.kv_cap / self.kpool + 1;
                    match (
                        self.ctx.buffer_from_slice(iqn),
                        self.ctx.buffer_from_slice(ikn),
                        self.ctx.alloc_buffer(self.kv_cap * self.idx_dim * 4),
                        self.ctx.alloc_buffer(pool_rows * self.idx_dim * 4),
                    ) {
                        (Ok(q_norm), Ok(k_norm), Ok(raw), Ok(pooled)) => Some(IdxDev {
                            raw,
                            pooled,
                            q_norm,
                            k_norm,
                        }),
                        _ => return None,
                    }
                }
                _ => {
                    if need_idx {
                        return None;
                    }
                    None
                }
            }
        } else {
            None
        };
        if need_idx && idx.is_none() {
            return None;
        }
        let kv_row_vals = self.n_head_kv * self.head_dim;
        let kv_bytes = if self.kv_q8 {
            kv_q8_buffer_bytes(self.kv_cap, kv_row_vals)
        } else {
            self.kv_cap * kv_row_vals * 4
        };
        match (
            self.ctx.alloc_buffer(kv_bytes),
            self.ctx.alloc_buffer(kv_bytes),
            self.ctx.buffer_from_slice(qn),
            self.ctx.buffer_from_slice(kn),
        ) {
            (Ok(kvk), Ok(kvv), Ok(q_norm), Ok(k_norm)) => Some(AttnDev {
                kvk,
                kvv,
                q_norm,
                k_norm,
                idx,
                q8: self.kv_q8,
            }),
            _ => {
                eprintln!("ocak: qwen4exp MTP device KV cache does not fit; MTP draft stays on the host");
                None
            }
        }
    }

    /// Uploads the `eh_proj` input (`mtp_fuse_input`) and the draft position for the device MTP path.
    fn mtp_dev_upload_input(&self, m: &MtpHip, h: &[f32], emb: &[f32], pos: usize) -> Result<(), EngineError> {
        let in4 = mtp_fuse_input(self, m, h, emb)?;
        self.pos_meta.upload(bytemuck::cast_slice(&[0u32, pos as u32, 0u32])).map_err(be)?;
        self.bx.upload(bytemuck::cast_slice(&in4)).map_err(be)?;
        Ok(())
    }

    /// One device-side KV/indexer warm row (used for the MTP prompt warmup when `dev` is active).
    fn mtp_kv_only_dev(&self, m: &MtpHip, h: &[f32], emb: &[f32], pos: usize) -> Result<(), EngineError> {
        let dev = m.dev.as_ref().ok_or_else(|| unsupported("MTP device state missing"))?;
        let ad = &dev.ad;
        let mixer = &m.layer.mixer;
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: MTP device path needs the MoE kernels"))?;
        let (nkv, hd) = (self.n_head_kv, self.head_dim);
        self.mtp_dev_upload_input(m, h, emb, pos)?;
        if m.eh_proj.ty.uses_q8_act() {
            self.kernels
                .quant_q8(
                    &self.stream,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    (self.hc * 2 * self.n_embd / 32) as u32,
                )
                .map_err(be)?;
        }
        self.gpu_mm_launch(&m.eh_proj, self.hc, &self.res_dev)?;
        self.hc_mix_dev(
            &m.layer.hc_attn,
            m.layer.hc_attn.down_inject.is_some(),
            &self.res_dev,
            &self.cur_dev,
            &self.inject_dev,
        )?;
        self.mv_from_dev(mixer.k.as_ref().unwrap(), &self.cur_dev, &self.lo)?;
        self.mv_from_dev(mixer.v.as_ref().unwrap(), &self.cur_dev, &self.gate)?;
        self.ops
            .rms_norm_heads_rope(
                &self.stream,
                &self.lo,
                &ad.k_norm,
                nkv as u32,
                hd as u32,
                self.n_rot as u32,
                pos as u32,
                Some(&self.pos_meta),
                self.rope_base,
                1,
                1,
                self.eps,
            )
            .map_err(be)?;
        let row = (nkv * hd) as u32;
        self.kv_store_dev(ad, &self.lo, &self.gate, row, 1)?;
        if let Some(ix) = ad.idx.as_ref() {
            self.mv_from_dev(mixer.idx_k.as_ref().unwrap(), &self.cur_dev, &self.lo)?;
            moe.idx_store_raw(&self.stream, &ix.raw, &self.lo, &self.pos_meta, self.idx_dim as u32)
                .map_err(be)?;
            moe.idx_pool(
                &self.stream,
                &ix.raw,
                &ix.k_norm,
                &ix.pooled,
                Some(&self.pos_meta),
                0,
                1,
                self.kpool as u32,
                self.idx_dim as u32,
                self.n_rot as u32,
                self.rope_base,
                self.eps,
            )
            .map_err(be)?;
        }
        self.sync()
    }

    /// Batched device KV/indexer warmup: builds `eh_proj` inputs for a group of tokens, runs `eh_proj`,
    /// HC mix, K/V and indexer projections as batched matmuls, and stores consecutive KV/indexer rows.
    fn mtp_warm_rows_dev(&self, m: &MtpHip, hs: &[Vec<f32>], embs: &[Vec<f32>], pos0: usize) -> Result<(), EngineError> {
        let dev = m.dev.as_ref().ok_or_else(|| unsupported("MTP device state missing"))?;
        let ad = &dev.ad;
        let mixer = &m.layer.mixer;
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: MTP device path needs the MoE kernels"))?;
        let (n_embd, hc) = (self.n_embd, self.hc);
        let row_vals = self.n_head_kv * self.head_dim;
        // bx holds batch_max * hc * n_embd floats; one token's eh_proj input is hc * 2 * n_embd floats.
        let group_max = self.batch_max / 2;
        let mut g0 = 0usize;
        while g0 < hs.len() {
            let grp = (hs.len() - g0).min(group_max);
            self.sync()?;
            let mut in4 = Vec::with_capacity(grp * hc * 2 * n_embd);
            for i in g0..g0 + grp {
                in4.extend_from_slice(&mtp_fuse_input(self, m, &hs[i], &embs[i])?);
            }
            self.pos_meta
                .upload(bytemuck::cast_slice(&[0u32, (pos0 + g0) as u32, 0u32]))
                .map_err(be)?;
            self.bx.upload(bytemuck::cast_slice(&in4)).map_err(be)?;
            if m.eh_proj.ty.uses_q8_act() {
                self.kernels
                    .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (in4.len() / 32) as u32)
                    .map_err(be)?;
            }
            self.gpu_mm_launch_exact(&m.eh_proj, grp * hc, &self.bx, &self.bxq, &self.bxsc, &self.res_batch)?;
            self.hc_mix_batch_dev(
                &m.layer.hc_attn,
                m.layer.hc_attn.down_inject.is_some(),
                &self.res_batch,
                &self.cur_batch,
                &self.hc_inject,
                grp,
                true,
                true,
            )?;
            self.gpu_mm_launch_exact(mixer.k.as_ref().unwrap(), grp, &self.cur_batch, &self.bxq, &self.bxsc, &self.by)?;
            self.ops
                .rms_norm_heads_rope(
                    &self.stream,
                    &self.by,
                    &ad.k_norm,
                    self.n_head_kv as u32,
                    self.head_dim as u32,
                    self.n_rot as u32,
                    (pos0 + g0) as u32,
                    Some(&self.pos_meta),
                    self.rope_base,
                    1,
                    grp as u32,
                    self.eps,
                )
                .map_err(be)?;
            self.kv_store_one_dev(ad, &ad.kvk, &self.by, row_vals as u32, grp as u32)?;
            self.gpu_mm_launch_exact(
                mixer.v.as_ref().unwrap(),
                grp,
                &self.cur_batch,
                &self.bxq,
                &self.bxsc,
                &self.y_batch,
            )?;
            self.kv_store_one_dev(ad, &ad.kvv, &self.y_batch, row_vals as u32, grp as u32)?;
            if let Some(ix) = ad.idx.as_ref() {
                if let Some(ik) = mixer.idx_k.as_ref() {
                    self.gpu_mm_launch_exact(ik, grp, &self.cur_batch, &self.bxq, &self.bxsc, &self.attn_q)?;
                    moe.idx_store_raw_rows(&self.stream, &ix.raw, &self.attn_q, &self.pos_meta, self.idx_dim as u32, grp as u32)
                        .map_err(be)?;
                    let b_lo = ((pos0 + g0) / self.kpool.max(1)) as u32;
                    let b_hi = ((pos0 + g0 + grp) / self.kpool.max(1)) as u32;
                    if b_hi > b_lo {
                        moe.idx_pool(
                            &self.stream,
                            &ix.raw,
                            &ix.k_norm,
                            &ix.pooled,
                            None,
                            b_lo,
                            b_hi - b_lo,
                            self.kpool as u32,
                            self.idx_dim as u32,
                            self.n_rot as u32,
                            self.rope_base,
                            self.eps,
                        )
                        .map_err(be)?;
                    }
                }
            }
            g0 += grp;
        }
        self.sync()
    }

    /// Enqueues the device draft body: fuse -> HC -> attention -> HC -> FFN -> head -> lm_head -> argmax.
    fn mtp_draft_enqueue(&self, m: &MtpHip, pos: usize) -> Result<(), EngineError> {
        let dev = m.dev.as_ref().ok_or_else(|| unsupported("MTP device state missing"))?;
        let n_vocab = (self.logit_buf.size() / 4) as u32;
        let in_ch = self.hc * 2 * self.n_embd;
        if m.eh_proj.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (in_ch / 32) as u32)
                .map_err(be)?;
        }
        self.gpu_mm_launch(&m.eh_proj, self.hc, &self.res_dev)?;
        self.hc_mix_dev(
            &m.layer.hc_attn,
            m.layer.hc_attn.down_inject.is_some(),
            &self.res_dev,
            &self.cur_dev,
            &self.inject_dev,
        )?;
        self.full_attn_dev_parts(&m.layer.mixer, &dev.ad, pos, &self.cur_dev, &self.y_dev)?;
        self.hc_mix_dev_after_combine(
            &m.layer.hc_ffn,
            m.layer.hc_ffn.down_inject.is_some(),
            &self.res_dev,
            &self.y_dev,
            &self.inject_dev,
            &self.cur_dev,
        )?;
        if !self.ffn_dev_for(&m.layer.ffn, &self.cur_dev, false)? {
            return Err(unsupported("MTP FFN fell back inside the draft graph"));
        }
        self.hc_mix_dev_after_ffn_combine(&m.head, false, &self.res_dev, &self.cur_dev)?;
        self.lm_head_dev(&self.cur_dev)?;
        self.ops
            .argmax(
                &self.stream,
                &self.logit_buf,
                &self.argmax_pv,
                &self.argmax_pi,
                &self.argmax_out,
                n_vocab,
            )
            .map_err(be)
    }

    /// Full device draft: captured once as a graph (all position-dependent work goes through
    /// `pos_meta`, including the raw indexer key store); one sync and one small residual download
    /// per draft.
    fn mtp_draft_dev(&self, m: &mut MtpHip, h: &[f32], emb: &[f32], pos: usize) -> Result<u32, EngineError> {
        self.mtp_dev_upload_input(m, h, emb, pos)?;
        if hip_profile_kernels_only() {
            // Per-kernel eager profiling: run the draft block directly so its kernels are timed
            // individually instead of appearing as one hipGraph replay.
            self.mtp_draft_enqueue(m, pos)?;
            self.sync()?;
        } else {
            if m.dev.as_ref().unwrap().graph.is_none() {
                let exec = self
                    .stream
                    .capture_graph_labeled("hipGraph:draft", |_s| {
                        self.mtp_draft_enqueue(m, pos).map_err(|e| HipError::InvalidArg(e.to_string()))
                    })
                    .map_err(be)?;
                m.dev.as_mut().unwrap().graph = Some(exec);
            }
            m.dev.as_ref().unwrap().graph.as_ref().unwrap().launch(&self.stream).map_err(be)?;
            self.sync()?;
        }
        let mut idx = [0u32; 1];
        self.argmax_out.download(bytemuck::cast_slice_mut(&mut idx)).map_err(be)?;
        let mut res = vec![0f32; self.hc * self.n_embd];
        self.res_dev.download(bytemuck::cast_slice_mut(&mut res)).map_err(be)?;
        m.last_res = res;
        Ok(idx[0])
    }

    /// One MTP draft: greedy next token for the pair (`h`, `token`) at drafter slot `pos`; `h` None chains from
    /// the previous draft's 4-stream residual.
    fn mtp_draft_step(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        let _ = self.ensure_kv_cap(pos + 1);
        if self.mtp.as_ref().is_some_and(|m| m.dev.is_some()) && self.mtp_dev_eligible() && pos < self.kv_cap {
            let mut mp = self.mtp.take().ok_or_else(|| unsupported("no MTP head"))?;
            let h_owned: Option<Vec<f32>> = if h.is_none() { Some(mp.last_res.clone()) } else { None };
            let h_in: &[f32] = match h {
                Some(v) => v,
                None => h_owned.as_deref().unwrap(),
            };
            let r = (|| -> Result<u32, EngineError> {
                if token as usize >= self.tok_embd.info.ne[1] as usize {
                    return Err(EngineError::Context(format!("token id {token} out of range")));
                }
                let emb = self.embed_row(token);
                self.mtp_draft_dev(&mut mp, h_in, &emb, pos)
            })();
            self.mtp = Some(mp);
            return r;
        }
        let mut mp = self.mtp.take().ok_or_else(|| unsupported("no MTP head"))?;
        if let Err(e) = self.mtp_restore_host_prefix(&mut mp, pos) {
            self.mtp = Some(mp);
            return Err(e);
        }
        let r = (|| -> Result<u32, EngineError> {
            if token as usize >= self.tok_embd.info.ne[1] as usize {
                return Err(EngineError::Context(format!("token id {token} out of range")));
            }
            let emb = self.embed_row(token);
            let h_in: &[f32] = match h {
                Some(v) => v,
                None => &mp.last_res,
            };
            let mut res = mtp_fuse(self, &mp, h_in, &emb)?;
            let triple = [(pos as i64 + self.rope_delta) as i32; 3];
            mtp_set_rope(&mut mp.st, pos, triple);
            let (cur, inject) = hc_mix(&HcParts::of(self), &mp.layer.hc_attn, &res)?;
            let block = mtp_full_attn(self, &mp.layer.mixer, &mut mp.st, &cur, pos, triple)?;
            self.hc_combine(&mut res, &block, &inject);
            let (cur, inject) = hc_mix(&HcParts::of(self), &mp.layer.hc_ffn, &res)?;
            let ffn = self.ffn_for(&mp.g, &mp.layer.ffn, &cur)?;
            self.hc_combine(&mut res, &ffn, &inject);
            mp.last_res = res;
            let (mixed, _) = hc_mix(&HcParts::of(self), &mp.head, &mp.last_res)?;
            if self.output_gpu.is_some() {
                // The 398 MiB Q6_K head on the GPU costs ~1 ms instead of ~6.5 ms per draft.
                mp.logits = self.lm_head(&mixed)?;
            } else {
                hmv(&self.g, &self.output, &mixed, &mut mp.logits);
            }
            Ok(argmax_f32(&mp.logits))
        })();
        self.mtp = Some(mp);
        r
    }

    /// Feeds (`hs[i]`, `tokens[i]`) to the MTP drafter at slots `pos0 + i` (KV/indexer only), returning how many
    /// pairs were taken.
    fn mtp_warm_rows(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let hw = self.hc * self.n_embd;
        let cnt = hs.len().min(tokens.len()).min(256);
        if cnt == 0 {
            return Ok(0);
        }
        if self.mtp.is_none() {
            return Err(unsupported("no MTP head"));
        }
        let _ = self.ensure_kv_cap(pos0 + cnt);
        if hs[..cnt].iter().any(|h| h.len() != hw) {
            return Ok(0);
        }
        if tokens[..cnt].iter().any(|&t| t as usize >= self.tok_embd.info.ne[1] as usize) {
            return Err(EngineError::Context("MTP warm token out of range".into()));
        }
        let embs: Vec<Vec<f32>> = tokens[..cnt].iter().map(|&t| self.embed_row(t)).collect();
        let mut mp = self.mtp.take().ok_or_else(|| unsupported("no MTP head"))?;
        let device = mp.dev.is_some() && self.mtp_dev_eligible() && pos0 + cnt <= self.kv_cap;
        if !device {
            if let Err(e) = self.mtp_restore_host_prefix(&mut mp, pos0) {
                self.mtp = Some(mp);
                return Err(e);
            }
        }
        let r = (|| -> Result<usize, EngineError> {
            if device && cnt >= 64 {
                self.mtp_warm_rows_dev(&mp, &hs[..cnt], &embs[..cnt], pos0)?;
            } else {
                for i in 0..cnt {
                    if device {
                        self.mtp_kv_only_dev(&mp, &hs[i], &embs[i], pos0 + i)?;
                    } else {
                        mtp_kv_only(self, &mut mp, &hs[i], &embs[i], pos0 + i)?;
                    }
                }
            }
            Ok(cnt)
        })();
        self.mtp = Some(mp);
        r
    }

    fn sync(&self) -> Result<(), EngineError> {
        self.stream.synchronize().map_err(be)
    }

    /// Enqueue the output-head qmv reading a device-resident hidden row, writing `self.logit_buf`.
    /// Used inside the decode graph so the logits are ready at the same sync as the hidden state.
    fn lm_head_dev(&self, hidden_dev: &HipBuffer) -> Result<(), EngineError> {
        self.lm_head_dev_to(hidden_dev, &self.logit_buf)
    }

    /// Same as `lm_head_dev` but writes the logits row into `dst` (e.g. one row of `verify_logits`).
    fn lm_head_dev_to(&self, hidden_dev: &HipBuffer, dst: &HipBuffer) -> Result<(), EngineError> {
        if let Some(w) = self.output_gpu.as_ref() {
            if !w.ty.uses_q8_act() {
                self.x
                    .copy_from_at_async(0, hidden_dev, 0, self.n_embd * 4, &self.stream)
                    .map_err(be)?;
            }
            self.mv_from_dev(w, hidden_dev, dst)?;
        }
        Ok(())
    }

    /// Full-vocabulary logits of one hidden row: a GPU qmv of the head when it lives in VRAM, else the CPU gemv.
    fn lm_head(&self, hidden: &[f32]) -> Result<Vec<f32>, EngineError> {
        match self.output_gpu.as_ref() {
            Some(w) => {
                self.gpu_mv(w, hidden, &self.logit_buf)?;
                self.sync()?;
                let mut out = vec![0f32; self.logit_buf.size() / 4];
                self.logit_buf.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
                Ok(out)
            }
            None => {
                let mut out = vec![0f32; self.output.info.ne[1] as usize];
                hmv(&self.g, &self.output, hidden, &mut out);
                Ok(out)
            }
        }
    }

    /// Fills the Q8 activation scratch `xq`/`xsc` from host f32 `v` (n elements).
    fn push_xq(&self, v: &[f32]) -> Result<(), EngineError> {
        self.x.upload(bytemuck::cast_slice(v)).map_err(be)?;
        self.kernels
            .quant_q8(&self.stream, &self.x, &self.xq, &self.xsc, (v.len() / 32) as u32)
            .map_err(be)
    }

    /// Dense matvec on the GPU: `x` (f32, batch 1) times `w` -> `y` (m rows), quantizing the activation when needed.
    fn gpu_mv(&self, w: &HipMat, x: &[f32], y: &HipBuffer) -> Result<(), EngineError> {
        if w.ty.uses_q8_act() {
            self.push_xq(x)?;
        } else {
            self.x.upload(bytemuck::cast_slice(x)).map_err(be)?;
        }
        if w.ty.is_iq() {
            self.iq_kernels
                .qmv(w.ty, &self.stream, &w.buf, &self.xq, &self.xsc, y, &self.iq_tbl, w.k, w.m, 1)
                .map_err(be)?;
        } else {
            self.kernels
                .qmv(w.ty, &self.stream, &w.buf, &self.x, &self.xq, &self.xsc, y, w.k, w.m, 1)
                .map_err(be)?;
        }
        Ok(())
    }

    /// Upload `x` once and quantize it for Q8-activation matvecs; pair with `gpu_mv_prepared`.
    fn prepare_x(&self, x: &[f32], need_q8: bool) -> Result<(), EngineError> {
        self.x.upload(bytemuck::cast_slice(x)).map_err(be)?;
        if need_q8 {
            self.kernels
                .quant_q8(&self.stream, &self.x, &self.xq, &self.xsc, (x.len() / 32) as u32)
                .map_err(be)?;
        }
        Ok(())
    }

    /// Launch a matvec against the activation already placed by `prepare_x`.
    fn gpu_mv_prepared(&self, w: &HipMat, y: &HipBuffer) -> Result<(), EngineError> {
        if w.ty.is_iq() {
            self.iq_kernels
                .qmv(w.ty, &self.stream, &w.buf, &self.xq, &self.xsc, y, &self.iq_tbl, w.k, w.m, 1)
                .map_err(be)?;
        } else {
            self.kernels
                .qmv(w.ty, &self.stream, &w.buf, &self.x, &self.xq, &self.xsc, y, w.k, w.m, 1)
                .map_err(be)?;
        }
        Ok(())
    }

    fn grouped_norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let n = self.n_embd;
        let mut out = vec![0f32; self.hc * n];
        for s in 0..self.hc {
            ops::rms_norm(
                &x[s * n..(s + 1) * n],
                &w[s * n..(s + 1) * n],
                &mut out[s * n..(s + 1) * n],
                self.eps,
            );
        }
        out
    }

    fn rope_at(&self, v: &mut [f32], n_heads: usize, head_dim: usize, triple: [i32; 3]) {
        if triple[0] == triple[1] && triple[1] == triple[2] {
            ops::rope(v, n_heads, head_dim, self.n_rot, triple[0].max(0) as usize, self.rope_base, 1);
        } else {
            let sec = self.rope_sections;
            ops::rope_imrope(
                v,
                n_heads,
                head_dim,
                self.n_rot,
                [triple[0], triple[1], triple[2], 0],
                sec,
                self.rope_base,
            );
        }
    }

    fn hc_combine(&self, res: &mut [f32], block: &[f32], inject: &[f32]) {
        let n = self.n_embd;
        for s in 0..self.hc {
            let w = 2.0 * sigmoid(inject[s]);
            for d in 0..n {
                res[s * n + d] += block[d] * w;
            }
        }
    }

    /// PLE n-gram table row indices for the token at absolute position `pos` in `toks`.
    fn ple_rows_at(&self, toks: &[u32], pos: usize) -> Vec<usize> {
        ple_rows_for(self.ple_hash.as_ref().unwrap(), toks, pos)
    }

    fn ple_embedding(&self, toks: &[u32]) -> Vec<f32> {
        let _p = phase::begin(phase::PLE);
        let table = self.ple_table.as_ref().unwrap();
        let rows = self.ple_rows_at(toks, toks.len() - 1);
        let dim = table.info.ne[0] as usize;
        let rb = table.info.ty.row_bytes(dim).unwrap_or(0);
        let data = self.g.tensor_data(&table.info);
        // The 16 table rows are independent random reads from a table far larger than RAM: fetch them in parallel.
        let mut out = vec![0f32; dim * rows.len()];
        let ty = table.info.ty;
        out.par_chunks_mut(dim).zip(rows.par_iter()).for_each(|(dst, &row)| {
            dequantize_row(ty, &data[row * rb..(row + 1) * rb], dst, dim);
        });
        out
    }

    /// Batched `ple_embedding`: gathers the n-gram rows for positions `start..start+n` and dequantizes
    /// all of them in one parallel pass instead of one per-token rayon pass per prefill token.
    fn ple_embeddings_batch(&self, toks: &[u32], start: usize, n: usize) -> Vec<Vec<f32>> {
        let _p = phase::begin(phase::PLE);
        if n == 0 {
            return Vec::new();
        }
        let h = self.ple_hash.as_ref().unwrap();
        let table = self.ple_table.as_ref().unwrap();
        let rows_per = (h.ngram - 1) * h.per_gram;
        let mut rows = Vec::with_capacity(n * rows_per);
        for i in 0..n {
            rows.extend(self.ple_rows_at(toks, start + i));
        }
        let dim = table.info.ne[0] as usize;
        let rb = table.info.ty.row_bytes(dim).unwrap_or(0);
        let data = self.g.tensor_data(&table.info);
        let ty = table.info.ty;
        let mut flat = vec![0f32; dim * rows.len()];
        flat.par_chunks_mut(dim).zip(rows.par_iter()).for_each(|(dst, &row)| {
            dequantize_row(ty, &data[row * rb..(row + 1) * rb], dst, dim);
        });
        flat.chunks_exact(dim * rows_per).map(|c| c.to_vec()).collect()
    }

    fn ple_sync_host_to_dev(&mut self) -> Result<(), EngineError> {
        if !self.ple_dev_hist_dirty {
            return Ok(());
        }
        let Some(il) = self.layers.iter().position(|l| l.ple_hist_dev.is_some()) else {
            self.ple_dev_hist_dirty = false;
            return Ok(());
        };
        let (kern, dil) = self.ple_hash.as_ref().map_or((0, 0), |h| (h.conv_kernel, h.ngram));
        let (ch, hist_len) = (self.hc * self.n_embd, kern.saturating_sub(1) * dil);
        if hist_len == 0 {
            self.ple_dev_hist_dirty = false;
            self.ple_host_hist_dirty = false;
            return Ok(());
        }
        let mut flat = vec![0f32; hist_len * ch];
        let rows: Vec<&Vec<f32>> = self.st.ple_hist.iter().rev().take(hist_len).collect();
        let take = rows.len();
        for (i, row) in rows.into_iter().rev().enumerate() {
            if row.len() == ch {
                flat[(hist_len - take + i) * ch..(hist_len - take + i + 1) * ch].copy_from_slice(row);
            }
        }
        // Uploading to a buffer a queued kernel may still read requires draining the stream first.
        self.sync()?;
        self.layers[il]
            .ple_hist_dev
            .as_ref()
            .unwrap()
            .upload(bytemuck::cast_slice(&flat))
            .map_err(be)?;
        self.ple_dev_hist_dirty = false;
        self.ple_host_hist_dirty = false;
        Ok(())
    }

    fn ple_sync_dev_to_host(&mut self) -> Result<(), EngineError> {
        if !self.ple_host_hist_dirty {
            return Ok(());
        }
        let Some(il) = self.layers.iter().position(|l| l.ple_hist_dev.is_some()) else {
            self.ple_host_hist_dirty = false;
            return Ok(());
        };
        let (kern, dil) = self.ple_hash.as_ref().map_or((0, 0), |h| (h.conv_kernel, h.ngram));
        let (ch, hist_len) = (self.hc * self.n_embd, kern.saturating_sub(1) * dil);
        if hist_len == 0 {
            self.ple_host_hist_dirty = false;
            return Ok(());
        }
        let mut flat = vec![0f32; hist_len * ch];
        self.sync()?;
        self.layers[il]
            .ple_hist_dev
            .as_ref()
            .unwrap()
            .download(bytemuck::cast_slice_mut(&mut flat))
            .map_err(be)?;
        self.st.ple_hist.clear();
        for row in flat.chunks_exact(ch) {
            self.st.ple_hist.push_back(row.to_vec());
        }
        self.ple_dev_hist_dirty = false;
        self.ple_host_hist_dirty = false;
        Ok(())
    }

    /// PLE layer entirely on the device, reading the PLE embedding already uploaded to `self.ple_emb`:
    /// key/value projections, grouped norms, gate, conv + history shift and residual add, reading/writing
    /// `res_dev` without a host round-trip.
    fn ple_apply_dev_preuploaded(&self, il: usize) -> Result<(), EngineError> {
        let _p = phase::begin(phase::PLE);
        let l = &self.layers[il];
        let (n, hc) = (self.n_embd, self.hc);
        let (key_w, val_w) = (l.ple_key_dev.as_ref().unwrap(), l.ple_value_dev.as_ref().unwrap());
        self.kernels
            .quant_q8(&self.stream, &self.ple_emb, &self.xq, &self.xsc, (n / 32) as u32)
            .map_err(be)?;
        self.mv_from_dev(key_w, &self.ple_emb, &self.ple_key_buf)?;
        self.mv_from_dev(val_w, &self.ple_emb, &self.ple_val_buf)?;
        let st = &self.stream;
        let ch = (hc * n) as u32;
        self.qops
            .ple_norm_fused(
                st,
                &self.ple_key_buf,
                l.ple_norm_key_dev.as_ref().unwrap(),
                &self.ple_keyn_buf,
                &self.res_dev,
                l.ple_norm_query_dev.as_ref().unwrap(),
                &self.ple_qn_buf,
                &self.ple_val_buf,
                l.ple_norm_conv_dev.as_ref().unwrap(),
                &self.ple_g_buf,
                &self.ple_nrm_buf,
                n as u32,
                hc as u32,
                self.eps,
            )
            .map_err(be)?;
        let (kern, dil) = self.ple_hash.as_ref().map_or((0, 0), |h| (h.conv_kernel, h.ngram));
        self.qops
            .ple_conv(
                st,
                l.ple_hist_dev.as_ref().unwrap(),
                &self.ple_nrm_buf,
                l.ple_conv_dev.as_ref().unwrap(),
                &self.ple_g_buf,
                &self.res_dev,
                ch,
                kern as u32,
                dil as u32,
            )
            .map_err(be)?;
        Ok(())
    }

    fn ple_apply_dev(&self, il: usize, emb: &[f32]) -> Result<(), EngineError> {
        self.ple_emb.upload(bytemuck::cast_slice(emb)).map_err(be)?;
        self.ple_apply_dev_preuploaded(il)
    }

    fn ple_apply(&mut self, il: usize, res: &mut [f32], emb: &[f32]) -> Result<(), EngineError> {
        if self.ple_host_hist_dirty {
            self.ple_sync_dev_to_host()?;
        }
        let _p = phase::begin(phase::PLE);
        let (n, hc) = (self.n_embd, self.hc);
        let hash = self.ple_hash.as_ref().unwrap();
        let (kern, dil) = (hash.conv_kernel, hash.ngram);
        let hist_len = (kern - 1) * dil;
        let (gated, normalized, conv_w);
        {
            let l = &self.layers[il];
            let (key_m, value_m) = (l.ple_key.as_ref().unwrap(), l.ple_value.as_ref().unwrap());
            let mut key = vec![0f32; hc * n];
            hmv(&self.g, key_m, emb, &mut key);
            let mut value = vec![0f32; n];
            hmv(&self.g, value_m, emb, &mut value);
            let key = self.grouped_norm(&key, &l.ple_norm_key.clone().unwrap());
            let query = self.grouped_norm(res, &l.ple_norm_query.clone().unwrap());
            let mut g = vec![0f32; hc * n];
            for s in 0..hc {
                let mut dot = 0f32;
                for d in 0..n {
                    dot += key[s * n + d] * query[s * n + d];
                }
                let sc = dot / (n as f32).sqrt();
                let mag = sc.abs().max(1e-6).sqrt();
                let gate = sigmoid(sc.signum() * mag);
                for d in 0..n {
                    g[s * n + d] = value[d] * gate;
                }
            }
            normalized = self.grouped_norm(&g, &l.ple_norm_conv.clone().unwrap());
            gated = g;
            conv_w = l.ple_conv.clone().unwrap();
        }
        // History of earlier normalized vectors, oldest first; missing entries are zero.
        let ch = hc * n;
        let mut conv_out = vec![0f32; ch];
        for k in 0..kern {
            // x[t - (kern-1-k) * dil]
            let back = (kern - 1 - k) * dil;
            if back == 0 {
                for c in 0..ch {
                    conv_out[c] += conv_w[c * kern + k] * normalized[c];
                }
            } else if back <= self.st.ple_hist.len() {
                let h = &self.st.ple_hist[self.st.ple_hist.len() - back];
                for c in 0..ch {
                    conv_out[c] += conv_w[c * kern + k] * h[c];
                }
            }
        }
        for v in &mut conv_out {
            *v = silu(*v);
        }
        self.st.ple_hist.push_back(normalized);
        while self.st.ple_hist.len() > hist_len {
            self.st.ple_hist.pop_front();
        }
        for i in 0..ch {
            res[i] += gated[i] + conv_out[i];
        }
        self.ple_dev_hist_dirty = true;
        self.ple_host_hist_dirty = false;
        Ok(())
    }

    /// Enqueues one token of a GDN layer: conv+SiLU into the layer's `qkv`, the delta-rule recurrence,
    /// then the sigmoid-gated RMS norm with fused Q8 into `normed`/`xq`/`xsc`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_token_dev(
        &self,
        il: usize,
        x: &HipBuffer,
        z: &HipBuffer,
        alpha: &HipBuffer,
        beta: &HipBuffer,
        normed: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
    ) -> Result<(), EngineError> {
        let g = self.layers[il]
            .mixer
            .gdn
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let conv_ch = 2 * kh * dim + vh * dim;
        self.hops
            .ssm_conv_silu(&self.stream, x, &g.conv_w, &g.conv, &g.qkv, conv_ch as u32, self.ssm_conv as u32, 1)
            .map_err(be)?;
        self.hops
            .deltanet_step(
                &self.stream,
                &g.qkv,
                alpha,
                beta,
                &g.dt_bias,
                &g.a,
                &g.ssm,
                &g.core,
                kh as u32,
                vh as u32,
                dim as u32,
                self.eps,
                1,
            )
            .map_err(be)?;
        self.hops
            .gated_rms_norm_sig_q8(
                &self.stream,
                &g.core,
                &g.norm_w,
                z,
                normed,
                xq,
                xsc,
                vh as u32,
                dim as u32,
                self.eps,
            )
            .map_err(be)
    }

    /// One GDN token for the single-token path, returning the normed value rows. `snap` receives the
    /// post-token conv/SSM state for verify rollback (costs the sync that the normed download needs anyway).
    /// Runs one token of GDN on the device (conv, recurrence, gated norm + fused Q8) without syncing or
    /// downloading: the normed activation stays in the layer's `normed` buffer, its Q8 in `xq`/`xsc`.
    fn gdn_token_dev_inputs(&self, il: usize, row: &[f32], ba: &[f32]) -> Result<(), EngineError> {
        let g = self.layers[il]
            .mixer
            .gdn
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let conv_ch = 2 * kh * dim + vh * dim;
        let value_dim = vh * dim;
        g.inp.upload(bytemuck::cast_slice(&row[..conv_ch])).map_err(be)?;
        g.z.upload(bytemuck::cast_slice(&row[conv_ch..conv_ch + value_dim])).map_err(be)?;
        g.ba.upload(bytemuck::cast_slice(&ba[..2 * vh])).map_err(be)?;
        let alpha = g.ba.sub_buffer(vh * 4, vh * 4).map_err(be)?;
        let beta = g.ba.sub_buffer(0, vh * 4).map_err(be)?;
        self.gdn_token_dev(il, &g.inp, &g.z, &alpha, &beta, &g.normed, &self.xq, &self.xsc)
    }

    fn linear_attn(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let _p = phase::begin(phase::GDN);
        let (q_rows, ba_rows, out_rows) = {
            let l = &self.layers[il];
            (
                l.mixer.qkvz.as_ref().unwrap().m as usize,
                l.mixer.beta_alpha.as_ref().unwrap().m as usize,
                l.mixer.ssm_out.as_ref().unwrap().m as usize,
            )
        };
        {
            let l = &self.layers[il];
            let qkvz = l.mixer.qkvz.as_ref().unwrap();
            let ba = l.mixer.beta_alpha.as_ref().unwrap();
            let need_q8 = qkvz.ty.uses_q8_act() || ba.ty.uses_q8_act();
            self.prepare_x(x, need_q8)?;
            self.gpu_mv_prepared(qkvz, &self.xn)?;
            self.gpu_mv_prepared(ba, &self.gate)?;
        }
        self.sync()?;
        let mut qkvz_o = vec![0f32; q_rows];
        self.xn.download(bytemuck::cast_slice_mut(&mut qkvz_o)).map_err(be)?;
        let mut ba = vec![0f32; ba_rows];
        self.gate.download(bytemuck::cast_slice_mut(&mut ba)).map_err(be)?;
        self.gdn_token_dev_inputs(il, &qkvz_o, &ba)?;
        {
            // The normed activation and its Q8 are already on the device: project straight from them.
            let l = &self.layers[il];
            let g = l.mixer.gdn.as_ref().unwrap();
            self.mv_from_dev(l.mixer.ssm_out.as_ref().unwrap(), &g.normed, &self.lo)?;
        }
        self.sync()?;
        let mut o = vec![0f32; out_rows];
        self.lo.download(bytemuck::cast_slice_mut(&mut o)).map_err(be)?;
        Ok(o)
    }

    /// Store `batch` rows starting at `pos_meta[1]` into one device KV plane (f32 or Q8).
    fn kv_store_one_dev(&self, ad: &AttnDev, dst: &HipBuffer, src: &HipBuffer, row: u32, batch: u32) -> Result<(), EngineError> {
        if ad.q8 {
            self.hops
                .kv_store_q8(&self.stream, dst, src, &self.pos_meta, row, batch)
                .map_err(be)
        } else {
            self.hops.kv_store(&self.stream, dst, src, &self.pos_meta, row, batch).map_err(be)
        }
    }

    /// Store `batch` K/V rows starting at `pos_meta[1]` into the layer's device KV cache (f32 or Q8).
    fn kv_store_dev(&self, ad: &AttnDev, k: &HipBuffer, v: &HipBuffer, row: u32, batch: u32) -> Result<(), EngineError> {
        self.kv_store_one_dev(ad, &ad.kvk, k, row, batch)?;
        self.kv_store_one_dev(ad, &ad.kvv, v, row, batch)
    }

    /// Download `positions` KV rows from the device cache into host f32 vectors, dequantizing Q8.
    fn kv_download_prefix(&self, ad: &AttnDev, positions: usize, dst_k: &mut Vec<f32>, dst_v: &mut Vec<f32>) -> Result<(), EngineError> {
        let row_vals = self.n_head_kv * self.head_dim;
        if ad.q8 {
            let row_words = kv_q8_row_words(row_vals);
            let mut kw = vec![0u32; positions * row_words];
            let mut vw = vec![0u32; positions * row_words];
            ad.kvk.download_at(0, bytemuck::cast_slice_mut(&mut kw)).map_err(be)?;
            ad.kvv.download_at(0, bytemuck::cast_slice_mut(&mut vw)).map_err(be)?;
            dst_k.resize(positions * row_vals, 0.0);
            dst_v.resize(positions * row_vals, 0.0);
            for p in 0..positions {
                dequant_kv_q8_row(
                    &kw[p * row_words..(p + 1) * row_words],
                    row_vals,
                    &mut dst_k[p * row_vals..(p + 1) * row_vals],
                );
                dequant_kv_q8_row(
                    &vw[p * row_words..(p + 1) * row_words],
                    row_vals,
                    &mut dst_v[p * row_vals..(p + 1) * row_vals],
                );
            }
        } else {
            dst_k.resize(positions * row_vals, 0.0);
            dst_v.resize(positions * row_vals, 0.0);
            ad.kvk.download_at(0, bytemuck::cast_slice_mut(dst_k)).map_err(be)?;
            ad.kvv.download_at(0, bytemuck::cast_slice_mut(dst_v)).map_err(be)?;
        }
        Ok(())
    }

    /// Appends token `pos`'s K/V to the layer's device KV cache (no-op without one or past its cap).
    /// Rollback needs no copy: attention reads only `0..=pos`, and re-appended tokens overwrite.
    fn kv_append_dev(&self, il: usize, pos: usize, kc: &[f32], vc: &[f32]) -> Result<(), EngineError> {
        let Some(ad) = self.kv_dev[il].as_ref() else {
            return Ok(());
        };
        if pos >= self.kv_cap {
            return Ok(());
        }
        let row_vals = self.n_head_kv * self.head_dim;
        if ad.q8 {
            self.lo.upload(bytemuck::cast_slice(kc)).map_err(be)?;
            self.gate.upload(bytemuck::cast_slice(vc)).map_err(be)?;
            self.hops
                .kv_store_q8_pos(&self.stream, &ad.kvk, &self.lo, pos as u32, row_vals as u32)
                .map_err(be)?;
            self.hops
                .kv_store_q8_pos(&self.stream, &ad.kvv, &self.gate, pos as u32, row_vals as u32)
                .map_err(be)
        } else {
            let row = row_vals * 4;
            ad.kvk.upload_at(pos * row, bytemuck::cast_slice(kc)).map_err(be)?;
            ad.kvv.upload_at(pos * row, bytemuck::cast_slice(vc)).map_err(be)
        }
    }

    /// 8-warp Split-K attention for `n_tokens` consecutive tokens starting at `pos0` over the device KV
    /// cache (one launch for the whole chunk). None when the layer has no device cache or the range
    /// exceeds its capacity. Single-token and verify calls use `n_tokens = 1`, which the kernel computes
    /// identically to a batched launch.
    /// Runs dense Qwen4 attention over a device KV cache into `attn_o`. Decode/verify/MTP-sized
    /// launches (`n_tokens <= 5`) use block-level Split-K when `OCAK_QWEN4_ATTN_SPLIT` is not `0`
    /// (`<= 16` can pick the split count); larger prefill batches use the single-block kernel.
    /// Block-split count for decode/verify-sized launches (`n_tokens <= 5`): default 8,
    /// `OCAK_QWEN4_ATTN_SPLIT=0` disables, `2..=16` overrides; prefill-sized batches use 1.
    fn attn_split_count(n_tokens: u32) -> u32 {
        if n_tokens <= 5 {
            match std::env::var("OCAK_QWEN4_ATTN_SPLIT") {
                Ok(v) if v == "0" || v.eq_ignore_ascii_case("false") => 1u32,
                Ok(v) => v
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| (2..=HipHybridOps::QWEN4_ATTN_MAX_SPLITS).contains(&n))
                    .unwrap_or(HipHybridOps::QWEN4_ATTN_SPLITS),
                Err(_) => HipHybridOps::QWEN4_ATTN_SPLITS,
            }
        } else {
            1u32
        }
    }

    fn qwen4_attn_dev(&self, ad: &AttnDev, pos_buf: Option<&HipBuffer>, pos0: u32, n_tokens: u32) -> Result<(), EngineError> {
        let (nh, nkv, hd) = (self.n_head as u32, self.n_head_kv as u32, self.head_dim as u32);
        let scale = 1.0 / (hd as f32).sqrt();
        let n_splits = Self::attn_split_count(n_tokens);
        if n_splits > 1 {
            return self
                .hops
                .qwen4_attn_split(
                    &self.stream,
                    &self.attn_q,
                    &ad.kvk,
                    &ad.kvv,
                    &self.attn_o,
                    pos_buf,
                    nh,
                    nkv,
                    hd,
                    pos0,
                    n_tokens,
                    scale,
                    ad.q8,
                    &self.attn_split,
                    n_splits,
                )
                .map_err(be);
        }
        self.hops
            .qwen4_attn(
                &self.stream,
                &self.attn_q,
                &ad.kvk,
                &ad.kvv,
                &self.attn_o,
                pos_buf,
                nh,
                nkv,
                hd,
                pos0,
                n_tokens,
                scale,
                ad.q8,
            )
            .map_err(be)
    }

    /// Sparse indexed attention over the device KV cache into `attn_o` (indexer `ids`/`cnt` held by
    /// the executor). Decode/verify-sized launches (`n_tokens <= 4`) use block-level Split-K with the
    /// same split count/scratch as dense attention and merge through `qwen4_attn_merge`; larger
    /// prefill batches use the single-block GQA-grouped kernel.
    fn qwen4_attn_sparse_dev(&self, ad: &AttnDev, pos_buf: Option<&HipBuffer>, pos0: u32, n_tokens: u32) -> Result<(), EngineError> {
        let (nh, nkv, hd) = (self.n_head as u32, self.n_head_kv as u32, self.head_dim as u32);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let top_pool = (self.idx_top_k / self.kpool.max(1)) as u32;
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: sparse attention needs the MoE kernels"))?;
        let ids = self.idx_ids.as_ref().ok_or_else(|| unsupported("qwen4exp: missing indexer ids"))?;
        let cnt = self.idx_cnt.as_ref().ok_or_else(|| unsupported("qwen4exp: missing indexer cnt"))?;
        // Lossless sparse split is fixed at 8 workgroups (the original kernel's 8 warp slices);
        // the same on/off env switch as dense attention controls it. Prefill tokens are tiled to the
        // scratch capacity, each tile bit-identical to the single-block kernel.
        let n_splits = if Self::attn_split_count(1) > 1 {
            HipMoeOps::QWEN4_SPARSE_SPLITS
        } else {
            1
        };
        if n_splits > 1 {
            let slots = (nh as usize) * (n_splits as usize) * (hd as usize + 2);
            let tile = (self.attn_split.size() / (slots * 4)).clamp(1, SPARSE_ATTN_SPLIT_TILE) as u32;
            let old_attn = std::env::var_os("OCAK_QWEN4_SPARSE_ATTN_OLD").is_some();
            let gqa8_attn = !std::env::var("OCAK_QWEN4_SPARSE_ATTN_GQA8").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
            let mut t0 = 0u32;
            while t0 < n_tokens {
                let nt = tile.min(n_tokens - t0);
                if old_attn {
                    moe.qwen4_attn_sparse_split(
                        &self.stream,
                        &self.attn_q,
                        &ad.kvk,
                        &ad.kvv,
                        &self.attn_o,
                        ids,
                        cnt,
                        pos_buf,
                        nh,
                        nkv,
                        hd,
                        pos0,
                        nt,
                        self.kpool as u32,
                        top_pool,
                        scale,
                        ad.q8,
                        &self.attn_split,
                        n_splits,
                        t0,
                    )
                    .map_err(be)?;
                } else {
                    let attn = if gqa8_attn {
                        moe.qwen4_attn_sparse_split_gqa8(
                            &self.stream,
                            &self.attn_q,
                            &ad.kvk,
                            &ad.kvv,
                            &self.attn_o,
                            ids,
                            cnt,
                            pos_buf,
                            nh,
                            nkv,
                            hd,
                            pos0,
                            nt,
                            self.kpool as u32,
                            top_pool,
                            scale,
                            ad.q8,
                            &self.attn_split,
                            n_splits,
                            t0,
                        )
                    } else {
                        moe.qwen4_attn_sparse_split_gqa4(
                            &self.stream,
                            &self.attn_q,
                            &ad.kvk,
                            &ad.kvv,
                            &self.attn_o,
                            ids,
                            cnt,
                            pos_buf,
                            nh,
                            nkv,
                            hd,
                            pos0,
                            nt,
                            self.kpool as u32,
                            top_pool,
                            scale,
                            ad.q8,
                            &self.attn_split,
                            n_splits,
                            t0,
                        )
                    };
                    attn.map_err(be)?;
                }
                let o_tile = self
                    .attn_o
                    .sub_buffer(
                        t0 as usize * nh as usize * hd as usize * 4,
                        nt as usize * nh as usize * hd as usize * 4,
                    )
                    .map_err(be)?;
                self.hops
                    .qwen4_attn_merge(&self.stream, &self.attn_split, &o_tile, nh, hd, nt, n_splits)
                    .map_err(be)?;
                t0 += nt;
            }
            return Ok(());
        }
        moe.qwen4_attn_sparse(
            &self.stream,
            &self.attn_q,
            &ad.kvk,
            &ad.kvv,
            &self.attn_o,
            ids,
            cnt,
            pos_buf,
            nh,
            nkv,
            hd,
            pos0,
            n_tokens,
            self.kpool as u32,
            top_pool,
            scale,
            ad.q8,
        )
        .map_err(be)
    }

    /// Launches 8-warp Split-K attention for `n_tokens` consecutive tokens starting at `pos0` over the
    /// device KV cache, leaving the result in `attn_o` (no sync). False when the layer has no device
    /// cache or the range exceeds its capacity.
    fn attn_dev_launch(&self, il: usize, pos0: usize, n_tokens: usize, qh: &[f32]) -> Result<bool, EngineError> {
        let Some(ad) = self.kv_dev[il].as_ref() else {
            return Ok(false);
        };
        if pos0 + n_tokens > self.kv_cap {
            return Ok(false);
        }
        self.attn_q.upload(bytemuck::cast_slice(qh)).map_err(be)?;
        self.qwen4_attn_dev(ad, None, pos0 as u32, n_tokens as u32)?;
        Ok(true)
    }

    /// Attention output tail on the device: `attn_o *= sigmoid(attn_g[gate_off..])` for `n_rows` rows,
    /// then the Q8 activation (into `xq`/`xsc`) when the output projection needs it. Shared by the
    /// single-token and verify paths so their gate rounding is identical.
    fn attn_gate_q8(&self, il: usize, n_rows: usize, gate_off: usize, xq: &HipBuffer, xsc: &HipBuffer) -> Result<(), EngineError> {
        let o_w = self.layers[il].mixer.o.as_ref().unwrap();
        self.attn_gate_q8_w(o_w, n_rows, gate_off, xq, xsc)
    }

    /// `attn_gate_q8` with an explicit output projection (also used by the MTP draft block).
    fn attn_gate_q8_w(&self, o_w: &HipMat, n_rows: usize, gate_off: usize, xq: &HipBuffer, xsc: &HipBuffer) -> Result<(), EngineError> {
        let (nh, hd) = (self.n_head, self.head_dim);
        let n = (n_rows * nh * hd) as u32;
        let g = self.attn_g.sub_buffer(gate_off * 4, n as usize * 4).map_err(be)?;
        if o_w.ty.uses_q8_act() {
            self.hops.mul_sigmoid_q8(&self.stream, &self.attn_o, &g, xq, xsc, n).map_err(be)?;
        } else {
            self.hops.mul_sigmoid(&self.stream, &self.attn_o, &g, n).map_err(be)?;
        }
        Ok(())
    }

    /// Opt-in rocBLAS dense prefill matmul (`OCAK_HIP_PREFILL_BLAS=1`). Converts the weight matrix
    /// to f32 scratch when it is not already F32, then runs `y[n, m] = W[m, k] * x[n, k]^T`.
    /// Returns false when disabled, unsupported, or allocation/conversion/rocBLAS fails, so the
    /// caller falls back to the exact HIP qmm path.
    fn try_blas_qmm(&self, w: &HipMat, n: usize, x_dev: &HipBuffer, y: &HipBuffer) -> Result<bool, EngineError> {
        let Some((bops, bgemm)) = self.blas.as_ref() else {
            return Ok(false);
        };
        if n < 64 {
            return Ok(false);
        }
        // F32/F16/BF16 only: converting Q8_0 (and other quantized weights) to F32 and running
        // rocBLAS was slower than the specialized HIP qmm kernels in measurement.
        if !matches!(w.ty, HipWType::F32 | HipWType::F16 | HipWType::BF16) {
            return Ok(false);
        }
        let (k, m) = (w.k as usize, w.m as usize);
        if k == 0 || m == 0 {
            return Ok(false);
        }
        // FP16-native path for F32/BF16/F16 dense weights where measurement showed a win
        // (FP16 total beats FP32 total). Non-bitwise; falls through to the F32 BLAS path otherwise.
        let type_code: u8 = match w.ty {
            HipWType::F32 => 0,
            HipWType::BF16 => 1,
            HipWType::F16 => 2,
            _ => 255,
        };
        let bucket = blas_bucket(n);
        let use_fp16 = type_code != 255 && win_in(FP16_WINS, type_code, k as u32, m as u32, bucket);
        if use_fp16 {
            let act_bytes = n * k * 2;
            let out_bytes = n * m * 2;
            let w_bytes = k * m * 2;
            let mut act_scratch = self.blas_act_f16.borrow_mut();
            if act_scratch.as_ref().is_none_or(|b| b.size() < act_bytes) {
                if let Ok(b) = self.ctx.alloc_buffer(act_bytes) {
                    *act_scratch = Some(b);
                }
            }
            let mut out_scratch = self.blas_out_f16.borrow_mut();
            if out_scratch.as_ref().is_none_or(|b| b.size() < out_bytes) {
                if let Ok(b) = self.ctx.alloc_buffer(out_bytes) {
                    *out_scratch = Some(b);
                }
            }
            // weight -> f16 scratch
            let mut w_scratch_opt = if w.ty == HipWType::F16 {
                None
            } else {
                Some(self.blas_w_f16.borrow_mut())
            };
            if w.ty != HipWType::F16 {
                let ws = w_scratch_opt.as_mut().unwrap();
                if ws.as_ref().is_none_or(|b| b.size() < w_bytes) {
                    if let Ok(b) = self.ctx.alloc_buffer(w_bytes) {
                        **ws = Some(b);
                    }
                }
            }
            let wptr: Option<*const std::ffi::c_void> = if w.ty == HipWType::F16 {
                Some(w.buf.as_device_ptr())
            } else {
                let ws = w_scratch_opt.as_ref().unwrap();
                if let Some(wbuf) = ws.as_ref() {
                    let ok = if w.ty == HipWType::F32 {
                        bops.f32_to_f16_rows(&self.stream, &w.buf, wbuf, (k * m) as u32).is_ok()
                    } else {
                        // BF16 -> F16 via dequant_rows_f16 (dequant_elem supports BF16)
                        bops.dequant_rows_f16(&self.stream, &w.buf, &self.iq_tbl, wbuf, w.m, w.k, w.ty.row_bytes(w.k), w.ty.code())
                            .is_ok()
                    };
                    if ok {
                        Some(wbuf.as_device_ptr())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            // release borrow of w_scratch before using act/out
            drop(w_scratch_opt);
            if let (Some(abuf), Some(obuf), Some(wp)) = (act_scratch.as_ref(), out_scratch.as_ref(), wptr) {
                if bops.f32_to_f16_rows(&self.stream, x_dev, abuf, (n * k) as u32).is_ok() {
                    let sol = if self.blas_tuned {
                        tuned_f16_solution(w.m, w.k, bucket)
                    } else {
                        None
                    };
                    let call_default = || unsafe {
                        bgemm.gemm_f16(
                            ROCBLAS_OPERATION_TRANSPOSE,
                            ROCBLAS_OPERATION_NONE,
                            m as i32,
                            n as i32,
                            k as i32,
                            wp,
                            k as i32,
                            abuf.as_device_ptr(),
                            k as i32,
                            obuf.as_device_ptr(),
                            m as i32,
                        )
                    };
                    let gemm_res = match sol {
                        Some(solution) => unsafe {
                            bgemm.gemm_f16_solution(
                                ROCBLAS_OPERATION_TRANSPOSE,
                                ROCBLAS_OPERATION_NONE,
                                m as i32,
                                n as i32,
                                k as i32,
                                wp,
                                k as i32,
                                abuf.as_device_ptr(),
                                k as i32,
                                obuf.as_device_ptr(),
                                m as i32,
                                solution,
                            )
                        }
                        .or_else(|_| call_default()),
                        None => call_default(),
                    };
                    if gemm_res.is_ok() && bops.f16_to_f32_rows(&self.stream, obuf, y, (n * m) as u32).is_ok() {
                        return Ok(true);
                    }
                }
            }
        }
        if type_code == 255 || !win_in(FP32_WINS, type_code, k as u32, m as u32, bucket) {
            return Ok(false);
        }
        let weight_ptr = if w.ty == HipWType::F32 {
            w.buf.as_device_ptr()
        } else {
            let Some(bytes) = k.checked_mul(m).and_then(|e| e.checked_mul(4)) else {
                return Ok(false);
            };
            let mut scratch = self.blas_scratch.borrow_mut();
            if scratch.as_ref().is_none_or(|b| b.size() < bytes) {
                match self.ctx.alloc_buffer(bytes) {
                    Ok(b) => *scratch = Some(b),
                    Err(e) => {
                        eprintln!(
                            "ocak: qwen4exp HIP prefill BLAS scratch ({:.0} MiB) unavailable ({e}); using qmm",
                            bytes as f64 / (1024.0 * 1024.0)
                        );
                        return Ok(false);
                    }
                }
            }
            let buf = scratch.as_ref().unwrap();
            if let Err(e) = bops.dequant_rows_f32(&self.stream, &w.buf, &self.iq_tbl, buf, w.m, w.k, w.ty.row_bytes(w.k), w.ty.code()) {
                eprintln!("ocak: qwen4exp HIP prefill BLAS dequant failed ({e}); using qmm");
                return Ok(false);
            }
            buf.as_device_ptr()
        };
        match unsafe {
            bgemm.gemm_f32(
                ROCBLAS_OPERATION_TRANSPOSE,
                ROCBLAS_OPERATION_NONE,
                m as i32,
                n as i32,
                k as i32,
                weight_ptr,
                k as i32,
                x_dev.as_device_ptr(),
                k as i32,
                y.as_device_ptr(),
                m as i32,
            )
        } {
            Ok(()) => Ok(true),
            Err(e) => {
                eprintln!("ocak: qwen4exp HIP prefill BLAS GEMM failed ({e}); using qmm");
                Ok(false)
            }
        }
    }

    /// Batched matmul of `w` against the activation in `x_dev`/`bxq`/`bxsc` (n rows) into `y`.
    /// Split-K is only enabled for full prefill chunks (`n >= 64`): small batches keep the exact
    /// non-split accumulation used by short prompts and verify paths.
    fn gpu_mm_launch_from_x(&self, w: &HipMat, n: usize, x_dev: &HipBuffer, y: &HipBuffer) -> Result<(), EngineError> {
        if self.try_blas_qmm(w, n, x_dev, y)? {
            return Ok(());
        }
        let split = (n >= 64).then_some(&self.split_buf);
        if w.ty.is_iq() {
            self.iq_kernels
                .qmm_with_split_capped(
                    w.ty,
                    &self.stream,
                    &w.buf,
                    &self.bxq,
                    &self.bxsc,
                    y,
                    &self.iq_tbl,
                    split,
                    w.k,
                    w.m,
                    n as u32,
                    PREFILL_SPLIT_GY_CAP,
                )
                .map_err(be)
        } else {
            self.kernels
                .qmm_with_split_capped(
                    w.ty,
                    &self.stream,
                    &w.buf,
                    x_dev,
                    &self.bxq,
                    &self.bxsc,
                    y,
                    split,
                    w.k,
                    w.m,
                    n as u32,
                    PREFILL_SPLIT_GY_CAP,
                )
                .map_err(be)
        }
    }

    /// Like `gpu_mm_launch_from_x`, but against explicit `x_f32`/`xq`/`xsc` buffers (no BLAS path; used
    /// for the small-batch shared expert branch that overlaps routed-expert cache fills).
    #[allow(clippy::too_many_arguments)]
    fn gpu_mm_launch_from_x_q8(
        &self,
        w: &HipMat,
        n: usize,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
    ) -> Result<(), EngineError> {
        let split = (n >= 64).then_some(&self.split_buf);
        if w.ty.is_iq() {
            self.iq_kernels
                .qmm_with_split_capped(
                    w.ty,
                    &self.stream,
                    &w.buf,
                    xq,
                    xsc,
                    y,
                    &self.iq_tbl,
                    split,
                    w.k,
                    w.m,
                    n as u32,
                    PREFILL_SPLIT_GY_CAP,
                )
                .map_err(be)
        } else {
            self.kernels
                .qmm_with_split_capped(
                    w.ty,
                    &self.stream,
                    &w.buf,
                    x_f32,
                    xq,
                    xsc,
                    y,
                    split,
                    w.k,
                    w.m,
                    n as u32,
                    PREFILL_SPLIT_GY_CAP,
                )
                .map_err(be)
        }
    }

    /// Run a batched matmul in groups of up to 8 rows through the decode `qmv` kernels, which keep
    /// each row's accumulation order identical to a single-token matvec. Used by the MTP warmup path
    /// when its KV state must stay bit-identical to the per-token path.
    #[allow(clippy::too_many_arguments)]
    fn gpu_mm_launch_exact(
        &self,
        w: &HipMat,
        n: usize,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
    ) -> Result<(), EngineError> {
        if n == 0 {
            return Ok(());
        }
        let (k, m) = (w.k as usize, w.m as usize);
        let mut r = 0usize;
        while r < n {
            let nb = (n - r).min(8);
            let y_r = y.sub_buffer(r * m * 4, nb * m * 4).map_err(be)?;
            if w.ty.is_iq() {
                let xq_r = xq.sub_buffer(r * k, nb * k).map_err(be)?;
                let xsc_r = xsc.sub_buffer(r * (k / 32) * 16, nb * (k / 32) * 16).map_err(be)?;
                self.iq_kernels
                    .qmv(w.ty, &self.stream, &w.buf, &xq_r, &xsc_r, &y_r, &self.iq_tbl, w.k, w.m, nb as u32)
                    .map_err(be)?;
            } else {
                let x_r = x_f32.sub_buffer(r * k * 4, nb * k * 4).map_err(be)?;
                let xq_r = xq.sub_buffer(r * k, nb * k).map_err(be)?;
                let xsc_r = xsc.sub_buffer(r * (k / 32) * 16, nb * (k / 32) * 16).map_err(be)?;
                self.kernels
                    .qmv(w.ty, &self.stream, &w.buf, &x_r, &xq_r, &xsc_r, &y_r, w.k, w.m, nb as u32)
                    .map_err(be)?;
            }
            r += nb;
        }
        Ok(())
    }

    /// Matvec of `w` against an activation held in explicit `x_dev` (f32) and `xq`/`xsc` (Q8).
    #[allow(clippy::too_many_arguments)]
    fn mv_from_dev_q8(&self, w: &HipMat, x_dev: &HipBuffer, xq: &HipBuffer, xsc: &HipBuffer, y: &HipBuffer) -> Result<(), EngineError> {
        if matches!(w.ty, HipWType::Q8_0 | HipWType::Q6K) && qmv_subwarp_enabled() {
            if let Some(moe) = self.moe_ops.as_ref() {
                let handled = match w.ty {
                    HipWType::Q8_0 => moe
                        .qmv1_q8_0_subwarp(&self.stream, &w.buf, xq, xsc, y, w.k, w.m, w.ty.row_bytes(w.k))
                        .map_err(be)?,
                    _ => moe
                        .qmv1_q6_k_subwarp(&self.stream, &w.buf, xq, xsc, y, w.k, w.m, w.ty.row_bytes(w.k))
                        .map_err(be)?,
                };
                if handled {
                    return Ok(());
                }
            }
        }
        if w.ty.is_iq() {
            self.iq_kernels
                .qmv(w.ty, &self.stream, &w.buf, xq, xsc, y, &self.iq_tbl, w.k, w.m, 1)
                .map_err(be)
        } else {
            self.kernels
                .qmv(w.ty, &self.stream, &w.buf, x_dev, xq, xsc, y, w.k, w.m, 1)
                .map_err(be)
        }
    }

    /// Matvec of `w` against an activation that already sits in `x_dev` (f32) and `self.xq`/`self.xsc` (Q8).
    fn mv_from_dev(&self, w: &HipMat, x_dev: &HipBuffer, y: &HipBuffer) -> Result<(), EngineError> {
        self.mv_from_dev_q8(w, x_dev, &self.xq, &self.xsc, y)
    }

    /// Runs the 4-stream hyper-connection mixer on device: `res_dev` -> `cur_dev` (+ the inject tail).
    fn hc_mix_dev(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res_dev: &HipBuffer,
        cur_dev: &HipBuffer,
        inject_dev: &HipBuffer,
    ) -> Result<(), EngineError> {
        let (n, hc) = (self.n_embd, self.hc);
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
        // Per-stream RMS norm (each stream has its own weight slice) with the Q8 form written in the
        // same launch: one kernel instead of hc norm launches + quant_q8.
        moe.rms_norm_strided_q8(
            &self.stream,
            res_dev,
            0,
            n as u32,
            &hcw.norm_dev,
            n as u32,
            &self.xn,
            0,
            n as u32,
            &self.xq,
            &self.xsc,
            n as u32,
            hc as u32,
            self.eps,
        )
        .map_err(be)?;
        self.hc_mix_dev_after_norm(hcw, with_inject, cur_dev, inject_dev)
    }

    /// Rest of `hc_mix_dev` once `self.xn` and the Q8 `self.xq`/`self.xsc` hold the stream RMSNorm:
    /// down matvec, `hc_lo_q8`, up matvec, and the fused reduce + Q8 into `cur_dev`.
    fn hc_mix_dev_after_norm(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        cur_dev: &HipBuffer,
        inject_dev: &HipBuffer,
    ) -> Result<(), EngineError> {
        let (n, hc) = (self.n_embd, self.hc);
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
        let down = match (hcw.down_inject.as_ref(), hcw.down.as_ref()) {
            (Some(di), _) => di,
            (None, Some(d)) => d,
            (None, None) => return Err(unsupported("qwen4exp: hyper-connection has no down projection")),
        };
        self.mv_from_dev(down, &self.xn, &self.lo)?;
        let rows = down.m as usize;
        self.kernels
            .hc_lo_q8(
                &self.stream,
                &self.lo,
                &self.x,
                inject_dev,
                &self.xq,
                &self.xsc,
                rows as u32,
                hc as u32,
                with_inject,
            )
            .map_err(be)?;
        self.mv_from_dev(&hcw.up, &self.x, &self.gate)?;
        // Reduce and Q8-quantize `cur_dev` in one launch; the sublayer matmul consumes xq/xsc directly.
        moe.hc_reduce_q8(
            &self.stream,
            &self.xn,
            &self.gate,
            cur_dev,
            &self.xq,
            &self.xsc,
            n as u32,
            hc as u32,
        )
        .map_err(be)
    }

    /// `hc_mix_dev` whose leading `rms_norm_strided_q8` is fused with the preceding `hc_combine` of
    /// `prev_y` (`hc_combine_norm_q8`): `res[s*n+d] += 2*sigmoid(inject[s])*prev_y[d]`, then RMSNorm(res)
    /// with Q8 in one launch, then the rest of hc_mix (down matvec, hc_lo_q8, up matvec, hc_reduce_q8).
    /// Replaces the separate `hc_combine_dev(res, prev_y)` + `hc_mix_dev(...)` pair on the FFN path.
    /// `inject_dev` is read here and later overwritten by hc_lo_q8 in the same stream: keep this order.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_dev_after_combine(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res_dev: &HipBuffer,
        prev_y: &HipBuffer,
        inject_dev: &HipBuffer,
        cur_dev: &HipBuffer,
    ) -> Result<(), EngineError> {
        let (n, hc) = (self.n_embd, self.hc);
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
        // Fused hc_combine + per-stream RMS norm (each stream has its own weight slice) with the Q8 form
        // written in the same launch: one kernel instead of hc norm launches + quant_q8 + hc_combine.
        moe.hc_combine_norm_q8(
            &self.stream,
            res_dev,
            prev_y,
            inject_dev,
            &hcw.norm_dev,
            &self.xn,
            &self.xq,
            &self.xsc,
            n as u32,
            hc as u32,
            self.eps,
        )
        .map_err(be)?;
        self.hc_mix_dev_after_norm(hcw, with_inject, cur_dev, inject_dev)
    }

    /// `hc_mix_dev` whose leading norm is fused with the preceding FFN epilogue (`hc_scaled_add_combine`
    /// of `ex.out` + `lo`*`sg`): updates `res_dev`, then RMSNorm + Q8 in one launch followed by the
    /// rest of hc_mix. Bit-identical to `hc_scaled_add_combine` then `hc_mix_dev`.
    fn hc_mix_dev_after_ffn_combine(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res_dev: &HipBuffer,
        cur_dev: &HipBuffer,
    ) -> Result<(), EngineError> {
        let (n, hc) = (self.n_embd, self.hc);
        if !decode_fuse_enabled() {
            self.flush_ffn_combine()?;
            return self.hc_mix_dev(hcw, with_inject, res_dev, cur_dev, &self.inject_dev);
        }
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
        let ex = self
            .ex
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: missing expert scratch for FFN epilogue"))?;
        moe.hc_ffn_combine_norm_q8(
            &self.stream,
            res_dev,
            &ex.out,
            &self.lo,
            &self.sg_dev,
            &self.inject_dev,
            &hcw.norm_dev,
            &self.xn,
            &self.xq,
            &self.xsc,
            n as u32,
            hc as u32,
            self.eps,
        )
        .map_err(be)?;
        self.hc_mix_dev_after_norm(hcw, with_inject, cur_dev, &self.inject_dev)
    }

    /// Applies the pending FFN epilogue (`add_scaled_id` + `hc_scaled_add_combine`) into `res_dev`
    /// without the following norm; used before a PLE layer reads `res_dev`.
    fn flush_ffn_combine(&self) -> Result<(), EngineError> {
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
        let ex = self
            .ex
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: missing expert scratch for FFN epilogue"))?;
        moe.hc_scaled_add_combine(
            &self.stream,
            &self.res_dev,
            &ex.out,
            &self.lo,
            &self.sg_dev,
            &self.inject_dev,
            self.n_embd as u32,
            self.hc as u32,
        )
        .map_err(be)
    }

    /// Updates the 4-stream residual on device: `res[s] += y * 2*sigmoid(inject[s])`.
    fn hc_combine_dev(&self, res_dev: &HipBuffer, y_dev: &HipBuffer, inject_dev: &HipBuffer) -> Result<(), EngineError> {
        self.kernels
            .hc_combine(&self.stream, res_dev, y_dev, inject_dev, self.n_embd as u32, self.hc as u32)
            .map_err(be)
    }

    /// Batched hyper-connection mixer on the device: `res` (`[batch][hc*n]`) -> `cur` (`[batch][n]`)
    /// plus the inject tail in `hc_inject` (`[batch][hc]`), with no host round-trip. The per-stream RMS
    /// norm writes the `[t][s][d]` Q8 layout directly (`rms_norm_strided_q8`) and the epilogue runs the
    /// same `hc_lo` arithmetic (including the `1/hc` scaling before the head/inject split).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_batch_dev(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res: &HipBuffer,
        cur: &HipBuffer,
        inject: &HipBuffer,
        batch: usize,
        write_q8: bool,
        exact_proj: bool,
    ) -> Result<(), EngineError> {
        self.hc_mix_batch_dev_pre(hcw, with_inject, res, cur, inject, batch, write_q8, exact_proj, None, false)
    }

    /// `hc_mix_batch_dev` with the preceding sublayer combine folded into the leading RMSNorm:
    /// `res += 2*sigmoid(inject)*y` then normalize into `bx`/`bxq`/`bxsc` in one launch.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_batch_dev_after_combine(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res: &HipBuffer,
        y: &HipBuffer,
        cur: &HipBuffer,
        inject: &HipBuffer,
        batch: usize,
        write_q8: bool,
        exact_proj: bool,
    ) -> Result<(), EngineError> {
        self.hc_mix_batch_dev_pre(hcw, with_inject, res, cur, inject, batch, write_q8, exact_proj, Some(y), false)
    }

    /// `hc_mix_batch_dev` with the previous layer's FFN epilogue folded into the leading RMSNorm.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_batch_dev_after_ffn_epilogue(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res: &HipBuffer,
        cur: &HipBuffer,
        inject: &HipBuffer,
        batch: usize,
        write_q8: bool,
        exact_proj: bool,
    ) -> Result<(), EngineError> {
        self.hc_mix_batch_dev_pre(hcw, with_inject, res, cur, inject, batch, write_q8, exact_proj, None, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mix_batch_dev_pre(
        &self,
        hcw: &HipHc,
        with_inject: bool,
        res: &HipBuffer,
        cur: &HipBuffer,
        inject: &HipBuffer,
        batch: usize,
        write_q8: bool,
        exact_proj: bool,
        combine_y: Option<&HipBuffer>,
        ffn_epilogue: bool,
    ) -> Result<(), EngineError> {
        let _p = phase::begin(phase::HC);
        let (n_embd, hc) = (self.n_embd, self.hc);
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: batch_dev needs the MoE kernels"))?;
        if ffn_epilogue {
            let sc = self
                .ex
                .as_ref()
                .ok_or_else(|| unsupported("qwen4exp: batch_dev needs MoE scratch"))?;
            moe.hc_ffn_combine_norm_batch_q8(
                &self.stream,
                res,
                &sc.out,
                &self.by,
                &self.sg_batch,
                inject,
                &hcw.norm_dev,
                &self.bx,
                &self.bxq,
                &self.bxsc,
                n_embd as u32,
                hc as u32,
                batch as u32,
                self.eps,
            )
            .map_err(be)?;
        } else if let Some(y) = combine_y {
            moe.hc_combine_norm_batch_q8(
                &self.stream,
                res,
                y,
                inject,
                &hcw.norm_dev,
                &self.bx,
                &self.bxq,
                &self.bxsc,
                n_embd as u32,
                hc as u32,
                batch as u32,
                self.eps,
            )
            .map_err(be)?;
        } else {
            moe.rms_norm_hc_batch_q8(
                &self.stream,
                res,
                &hcw.norm_dev,
                &self.bx,
                &self.bxq,
                &self.bxsc,
                n_embd as u32,
                hc as u32,
                batch as u32,
                self.eps,
            )
            .map_err(be)?;
        }
        let down = match (hcw.down_inject.as_ref(), hcw.down.as_ref()) {
            (Some(di), _) => di,
            (None, Some(d)) => d,
            (None, None) => return Err(unsupported("qwen4exp: hyper-connection has no down projection")),
        };
        if exact_proj {
            self.gpu_mm_launch_exact(down, batch, &self.bx, &self.bxq, &self.bxsc, &self.by)?;
        } else {
            self.gpu_mm_launch(down, batch, &self.by)?;
        }
        let rows = down.m as usize;
        let inp_rows = rows - if with_inject { hc } else { 0 };
        let up_q8 = hcw.up.ty.uses_q8_act();
        if up_q8 && inp_rows.is_multiple_of(32) {
            moe.hc_lo_batch_q8(
                &self.stream,
                &self.by,
                &self.hc_inp_batch,
                inject,
                &self.bxq,
                &self.bxsc,
                rows as u32,
                hc as u32,
                with_inject,
                batch as u32,
            )
            .map_err(be)?;
        } else {
            self.kernels
                .hc_lo(
                    &self.stream,
                    &self.by,
                    &self.hc_inp_batch,
                    inject,
                    rows as u32,
                    hc as u32,
                    with_inject,
                    batch as u32,
                )
                .map_err(be)?;
            if up_q8 {
                self.kernels
                    .quant_q8(
                        &self.stream,
                        &self.hc_inp_batch,
                        &self.bxq,
                        &self.bxsc,
                        (batch * inp_rows / 32) as u32,
                    )
                    .map_err(be)?;
            }
        }
        if exact_proj {
            self.gpu_mm_launch_exact(&hcw.up, batch, &self.hc_inp_batch, &self.bxq, &self.bxsc, &self.by)?;
        } else {
            self.gpu_mm_launch_from_x(&hcw.up, batch, &self.hc_inp_batch, &self.by)?;
        }
        if write_q8 {
            moe.hc_reduce_batch_q8(
                &self.stream,
                &self.bx,
                &self.by,
                cur,
                &self.bxq,
                &self.bxsc,
                n_embd as u32,
                hc as u32,
                batch as u32,
            )
            .map_err(be)?;
        } else {
            self.kernels
                .hc_reduce_batch(&self.stream, &self.bx, &self.by, cur, n_embd as u32, hc as u32, batch as u32)
                .map_err(be)?;
        }
        Ok(())
    }

    /// Batched device PLE for one layer: the per-token n-gram embeddings are already in `ple_emb_batch`;
    /// each token runs the PLE projections/norms/gate/conv on the stream in order (history updates
    /// sequentially), updating `res_batch[t]` in place with no host uploads or syncs.
    fn ple_batch_dev(&self, il: usize, batch: usize, snap: bool) -> Result<(), EngineError> {
        let _p = phase::begin(phase::PLE);
        let l = &self.layers[il];
        let (n_embd, hc) = (self.n_embd, self.hc);
        let ch = hc * n_embd;
        let key_w = l.ple_key_dev.as_ref().unwrap();
        let val_w = l.ple_value_dev.as_ref().unwrap();
        let (kern, dil) = self.ple_hash.as_ref().map_or((0, 0), |h| (h.conv_kernel, h.ngram));
        // For full prefill chunks, project every token's PLE key/value in two batched matmuls instead of
        // two per-token qmv calls (the key weight alone is 8192 x 2048 BF16, re-read per token otherwise).
        // Verify batches (snap) also batch the projections; the per-token norms/conv below keep their
        // sequential history/snapshot order and stay bit-identical.
        let proj_batch = batch >= 64 || (snap && batch >= 2);
        if proj_batch {
            if key_w.ty.uses_q8_act() || val_w.ty.uses_q8_act() {
                self.kernels
                    .quant_q8(
                        &self.stream,
                        &self.ple_emb_batch,
                        &self.bxq,
                        &self.bxsc,
                        (batch * n_embd / 32) as u32,
                    )
                    .map_err(be)?;
            }
            self.gpu_mm_launch_from_x(key_w, batch, &self.ple_emb_batch, &self.by)?;
            self.gpu_mm_launch_from_x(val_w, batch, &self.ple_emb_batch, &self.y_batch)?;
        }
        // Prefill chunks: one batched norm/gate launch and one batched conv launch across the chunk
        // (conv carries the history recurrence token by token inside the kernel).
        if proj_batch && !snap {
            let st = &self.stream;
            self.qops
                .ple_norm_batch(
                    st,
                    &self.by,
                    l.ple_norm_key_dev.as_ref().unwrap(),
                    &self.res_batch,
                    l.ple_norm_query_dev.as_ref().unwrap(),
                    &self.y_batch,
                    l.ple_norm_conv_dev.as_ref().unwrap(),
                    &self.ple_g_batch,
                    &self.ple_nrm_batch,
                    n_embd as u32,
                    hc as u32,
                    batch as u32,
                    self.eps,
                )
                .map_err(be)?;
            self.qops
                .ple_conv_batch(
                    st,
                    l.ple_hist_dev.as_ref().unwrap(),
                    &self.ple_nrm_batch,
                    l.ple_conv_dev.as_ref().unwrap(),
                    &self.ple_g_batch,
                    &self.res_batch,
                    ch as u32,
                    batch as u32,
                    kern as u32,
                    dil as u32,
                )
                .map_err(be)?;
            return Ok(());
        }
        for t in 0..batch {
            let (key_t, val_t) = if proj_batch {
                (
                    self.by.sub_buffer(t * ch * 4, ch * 4).map_err(be)?,
                    self.y_batch.sub_buffer(t * n_embd * 4, n_embd * 4).map_err(be)?,
                )
            } else {
                let emb = self.ple_emb_batch.sub_buffer(t * n_embd * 4, n_embd * 4).map_err(be)?;
                self.kernels
                    .quant_q8(&self.stream, &emb, &self.xq, &self.xsc, (n_embd / 32) as u32)
                    .map_err(be)?;
                self.mv_from_dev(key_w, &emb, &self.ple_key_buf)?;
                self.mv_from_dev(val_w, &emb, &self.ple_val_buf)?;
                (self.ple_key_buf.clone(), self.ple_val_buf.clone())
            };
            let res = self.res_batch.sub_buffer(t * ch * 4, ch * 4).map_err(be)?;
            let st = &self.stream;
            self.qops
                .ple_norm_fused(
                    st,
                    &key_t,
                    l.ple_norm_key_dev.as_ref().unwrap(),
                    &self.ple_keyn_buf,
                    &res,
                    l.ple_norm_query_dev.as_ref().unwrap(),
                    &self.ple_qn_buf,
                    &val_t,
                    l.ple_norm_conv_dev.as_ref().unwrap(),
                    &self.ple_g_buf,
                    &self.ple_nrm_buf,
                    n_embd as u32,
                    hc as u32,
                    self.eps,
                )
                .map_err(be)?;
            self.qops
                .ple_conv(
                    st,
                    l.ple_hist_dev.as_ref().unwrap(),
                    &self.ple_nrm_buf,
                    l.ple_conv_dev.as_ref().unwrap(),
                    &self.ple_g_buf,
                    &res,
                    ch as u32,
                    kern as u32,
                    dil as u32,
                )
                .map_err(be)?;
            if snap && t + 1 < batch {
                if let Some(snap_buf) = self.ver_snap_ple.get(t) {
                    let bytes = (kern.saturating_sub(1) * dil) * ch * 4;
                    snap_buf
                        .copy_from_at_async(0, l.ple_hist_dev.as_ref().unwrap(), 0, bytes, &self.stream)
                        .map_err(be)?;
                }
            }
        }
        Ok(())
    }

    /// Batched device GDN for one layer: `cur_batch` (D2D-copied to `bx`, quantized when needed) ->
    /// qkvz/beta_alpha matmuls on device -> chunk/step/per-token recurrence -> gated norm + Q8 ->
    /// `ssm_out` qmm into `y_batch`. No host round-trip.
    fn gdn_batch_dev(&self, il: usize, batch: usize, snap: bool) -> Result<(), EngineError> {
        let _p = phase::begin(phase::GDN);
        let l = &self.layers[il];
        let g = l.mixer.gdn.as_ref().ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let value_dim = vh * dim;
        let conv_ch = 2 * kh * dim + value_dim;
        let qkvz = l.mixer.qkvz.as_ref().unwrap();
        let ba = l.mixer.beta_alpha.as_ref().unwrap();
        let (q_rows, ba_rows) = (qkvz.m as usize, ba.m as usize);
        self.bx
            .copy_from_at_async(0, &self.cur_batch, 0, batch * self.n_embd * 4, &self.stream)
            .map_err(be)?;
        // hc_mix_batch_dev already wrote the Q8 form of cur_batch into bxq/bxsc.
        self.gpu_mm_launch(qkvz, batch, &self.by)?;
        self.gpu_mm_launch(ba, batch, &self.ba_batch)?;
        if batch >= 256 && dim == 128 && gdn_chunk_enabled() {
            self.hops
                .ssm_conv_silu_rows(
                    &self.stream,
                    &self.by,
                    &g.conv_w,
                    &g.conv,
                    &self.bx,
                    conv_ch as u32,
                    self.ssm_conv as u32,
                    batch as u32,
                    q_rows as u32,
                    conv_ch as u32,
                )
                .map_err(be)?;
            let alpha = self.ba_batch.sub_buffer(vh * 4, (batch * ba_rows - vh) * 4).map_err(be)?;
            self.hops
                .deltanet_chunk(
                    &self.stream,
                    &self.bx,
                    &alpha,
                    &self.ba_batch,
                    &g.dt_bias,
                    &g.a,
                    &g.ssm,
                    &self.attn_q,
                    kh as u32,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    batch as u32,
                    ba_rows as u32,
                )
                .map_err(be)?;
            let z = self.by.sub_buffer(conv_ch * 4, (batch * q_rows - conv_ch) * 4).map_err(be)?;
            self.hops
                .gated_rms_norm_sig_q8_batch(
                    &self.stream,
                    &self.attn_q,
                    &g.norm_w,
                    &z,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    batch as u32,
                    q_rows as u32,
                )
                .map_err(be)?;
        } else if batch >= 16 {
            self.hops
                .ssm_conv_silu_rows(
                    &self.stream,
                    &self.by,
                    &g.conv_w,
                    &g.conv,
                    &self.bx,
                    conv_ch as u32,
                    self.ssm_conv as u32,
                    batch as u32,
                    q_rows as u32,
                    conv_ch as u32,
                )
                .map_err(be)?;
            let alpha = self.ba_batch.sub_buffer(vh * 4, (batch * ba_rows - vh) * 4).map_err(be)?;
            self.hops
                .deltanet_step_ab(
                    &self.stream,
                    &self.bx,
                    &alpha,
                    &self.ba_batch,
                    &g.dt_bias,
                    &g.a,
                    &g.ssm,
                    &self.attn_q,
                    kh as u32,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    batch as u32,
                    ba_rows as u32,
                )
                .map_err(be)?;
            let z = self.by.sub_buffer(conv_ch * 4, (batch * q_rows - conv_ch) * 4).map_err(be)?;
            self.hops
                .gated_rms_norm_sig_q8_batch(
                    &self.stream,
                    &self.attn_q,
                    &g.norm_w,
                    &z,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    batch as u32,
                    q_rows as u32,
                )
                .map_err(be)?;
        } else if snap && (2..=5).contains(&batch) && dim <= 128 && self.ver_snap_conv[il].is_some() && self.ver_snap_ssm[il].is_some() {
            // Verify batch: conv+SiLU, recurrence and gated RMSNorm run batched over all tokens;
            // the conv and SSM snapshots for rollback are written directly after tokens 0..n-2.
            let n_snaps = (batch - 1) as u32;
            let dc = self.ver_snap_conv[il].as_ref().unwrap();
            let ds = self.ver_snap_ssm[il].as_ref().unwrap();
            self.hops
                .ssm_conv_silu_snap_rows(
                    &self.stream,
                    &self.by,
                    &g.conv_w,
                    &g.conv,
                    &self.bx,
                    dc,
                    conv_ch as u32,
                    self.ssm_conv as u32,
                    batch as u32,
                    n_snaps,
                    q_rows as u32,
                    conv_ch as u32,
                )
                .map_err(be)?;
            let alpha = self.ba_batch.sub_buffer(vh * 4, (batch * ba_rows - vh) * 4).map_err(be)?;
            self.hops
                .deltanet_step_snap_ab(
                    &self.stream,
                    &self.bx,
                    &alpha,
                    &self.ba_batch,
                    &g.dt_bias,
                    &g.a,
                    &g.ssm,
                    &self.attn_q,
                    ds,
                    kh as u32,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    batch as u32,
                    n_snaps,
                    ba_rows as u32,
                )
                .map_err(be)?;
            let z = self.by.sub_buffer(conv_ch * 4, (batch * q_rows - conv_ch) * 4).map_err(be)?;
            self.hops
                .gated_rms_norm_sig_q8_batch(
                    &self.stream,
                    &self.attn_q,
                    &g.norm_w,
                    &z,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    batch as u32,
                    q_rows as u32,
                )
                .map_err(be)?;
        } else {
            for t in 0..batch {
                let x_t = self.by.sub_buffer(t * q_rows * 4, conv_ch * 4).map_err(be)?;
                let z_t = self.by.sub_buffer(t * q_rows * 4 + conv_ch * 4, value_dim * 4).map_err(be)?;
                let alpha_t = self.ba_batch.sub_buffer(t * ba_rows * 4 + vh * 4, vh * 4).map_err(be)?;
                let beta_t = self.ba_batch.sub_buffer(t * ba_rows * 4, vh * 4).map_err(be)?;
                let normed_t = self.bx.sub_buffer(t * value_dim * 4, value_dim * 4).map_err(be)?;
                let xq_t = self.bxq.sub_buffer(t * value_dim, value_dim).map_err(be)?;
                let xsc_t = self.bxsc.sub_buffer(t * (value_dim / 32) * 16, (value_dim / 32) * 16).map_err(be)?;
                self.gdn_token_dev(il, &x_t, &z_t, &alpha_t, &beta_t, &normed_t, &xq_t, &xsc_t)?;
                if snap && t + 1 < batch {
                    if let (Some(dc), Some(ds)) = (self.ver_snap_conv[il].as_ref(), self.ver_snap_ssm[il].as_ref()) {
                        let cbytes = self.st.conv[il].len() * 4;
                        let sbytes = self.st.ssm[il].len() * 4;
                        dc.copy_from_at_async(t * cbytes, &g.conv, 0, cbytes, &self.stream).map_err(be)?;
                        ds.copy_from_at_async(t * sbytes, &g.ssm, 0, sbytes, &self.stream).map_err(be)?;
                    }
                }
            }
        }
        self.gpu_mm_launch(l.mixer.ssm_out.as_ref().unwrap(), batch, &self.y_batch)?;
        Ok(())
    }

    /// Batched dense causal attention for one layer: `cur_batch` -> D2D `bx` -> Q/K/V qmm -> split ->
    /// per-head norms -> batched RoPE (`pos0`) -> KV store -> one Split-K attention launch -> gate/Q8 ->
    /// `o` qmm into `y_batch`. `pos_meta` holds `[0, pos0, 0]` and is uploaded once per chunk.
    fn attn_batch_dev(&self, il: usize, pos0: usize, batch: usize, exact_heads: bool) -> Result<(), EngineError> {
        let _p = phase::begin(phase::ATTN);
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        let l = &self.layers[il];
        let ad = self.kv_dev[il]
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: no device KV cache"))?;
        let k_rows = l.mixer.k.as_ref().unwrap().m as usize;
        let (q_w, k_w, v_w, o_w) = (
            l.mixer.q.as_ref().unwrap(),
            l.mixer.k.as_ref().unwrap(),
            l.mixer.v.as_ref().unwrap(),
            l.mixer.o.as_ref().unwrap(),
        );
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: batch_dev needs the MoE kernels"))?;
        let idx_k_w = l.mixer.idx_k.as_ref();
        let idx_q_w = l.mixer.idx_q.as_ref();
        self.bx
            .copy_from_at_async(0, &self.cur_batch, 0, batch * self.n_embd * 4, &self.stream)
            .map_err(be)?;
        // hc_mix_batch_dev already wrote the Q8 form of cur_batch into bxq/bxsc.
        let top_pool = (self.idx_top_k / self.kpool.max(1)) as u32;
        // The verify graph (`exact_heads`) is replayed at later positions, also past `top_k`, and must match single-token
        // decode: it always takes the sparse kernels, which keep every block while there are at most `top_pool`.
        let any_sparse = ((exact_heads && ad.idx.is_some()) || (pos0 + batch) / self.kpool.max(1) > top_pool as usize)
            && std::env::var_os("OCAK_QWEN4_DENSE").is_none();
        if let Some(ix) = ad.idx.as_ref() {
            let idim = self.idx_dim;
            if let (Some(ik), Some(scratch)) = (idx_k_w, self.idx_scratch.as_ref()) {
                self.gpu_mm_launch(ik, batch, scratch)?;
                moe.idx_store_raw_rows(&self.stream, &ix.raw, scratch, &self.pos_meta, idim as u32, batch as u32)
                    .map_err(be)?;
                if exact_heads {
                    // Verify graph: pool whichever block completes at each of the batch positions
                    // using the device position buffer, so graph replay stays position-safe.
                    moe.idx_pool_pos_rows(
                        &self.stream,
                        &ix.raw,
                        &ix.k_norm,
                        &ix.pooled,
                        &self.pos_meta,
                        batch as u32,
                        self.kpool as u32,
                        idim as u32,
                        self.n_rot as u32,
                        self.rope_base,
                        self.eps,
                    )
                    .map_err(be)?;
                } else {
                    let b_lo = (pos0 / self.kpool) as u32;
                    let b_hi = ((pos0 + batch) / self.kpool) as u32;
                    if b_hi > b_lo {
                        moe.idx_pool(
                            &self.stream,
                            &ix.raw,
                            &ix.k_norm,
                            &ix.pooled,
                            None,
                            b_lo,
                            b_hi - b_lo,
                            self.kpool as u32,
                            idim as u32,
                            self.n_rot as u32,
                            self.rope_base,
                            self.eps,
                        )
                        .map_err(be)?;
                    }
                }
            }
            if any_sparse {
                let iq = idx_q_w.ok_or_else(|| unsupported("qwen4exp: missing indexer q projection"))?;
                let scratch = self
                    .idx_scratch
                    .as_ref()
                    .ok_or_else(|| unsupported("qwen4exp: missing indexer scratch"))?;
                self.gpu_mm_launch(iq, batch, scratch)?;
                let pos_buf = exact_heads.then_some(&self.pos_meta);
                if exact_heads {
                    self.ops
                        .rms_norm_heads_rope(
                            &self.stream,
                            scratch,
                            &ix.q_norm,
                            self.idx_heads as u32,
                            idim as u32,
                            self.n_rot as u32,
                            pos0 as u32,
                            Some(&self.pos_meta),
                            self.rope_base,
                            1,
                            batch as u32,
                            self.eps,
                        )
                        .map_err(be)?;
                } else {
                    moe.rms_norm_strided(
                        &self.stream,
                        scratch,
                        0,
                        idim as u32,
                        &ix.q_norm,
                        scratch,
                        0,
                        idim as u32,
                        idim as u32,
                        (batch * self.idx_heads) as u32,
                        self.eps,
                    )
                    .map_err(be)?;
                    self.ops
                        .rope_or_meta(
                            &self.stream,
                            scratch,
                            self.idx_heads as u32,
                            idim as u32,
                            self.n_rot as u32,
                            pos0 as u32,
                            pos_buf,
                            self.rope_base,
                            1,
                            batch as u32,
                        )
                        .map_err(be)?;
                }
                let scores = self
                    .idx_scores
                    .as_ref()
                    .ok_or_else(|| unsupported("qwen4exp: missing indexer scratch"))?;
                let ids = self.idx_ids.as_ref().ok_or_else(|| unsupported("qwen4exp: missing indexer ids"))?;
                let cnt = self.idx_cnt.as_ref().ok_or_else(|| unsupported("qwen4exp: missing indexer cnt"))?;
                let stride = self.idx_stride();
                moe.idx_score(
                    &self.stream,
                    scratch,
                    &ix.pooled,
                    scores,
                    pos_buf,
                    pos0 as u32,
                    batch as u32,
                    self.kpool as u32,
                    top_pool,
                    self.idx_heads as u32,
                    idim as u32,
                    stride,
                    1.0f32 / (idim as f32).sqrt(),
                )
                .map_err(be)?;
                moe.idx_topk(
                    &self.stream,
                    scores,
                    ids,
                    cnt,
                    pos_buf,
                    pos0 as u32,
                    batch as u32,
                    self.kpool as u32,
                    top_pool,
                    stride,
                )
                .map_err(be)?;
            }
        }
        self.gpu_mm_launch(q_w, batch, &self.by)?;
        let kb = self.attn_kv.sub_buffer(0, batch * k_rows * 4).map_err(be)?;
        let vb = self.attn_kv.sub_buffer(batch * k_rows * 4, batch * k_rows * 4).map_err(be)?;
        self.gpu_mm_launch(k_w, batch, &kb)?;
        self.gpu_mm_launch(v_w, batch, &vb)?;
        self.hops
            .split_qg(
                &self.stream,
                &self.by,
                &self.attn_q,
                &self.attn_g,
                nh as u32,
                hd as u32,
                batch as u32,
            )
            .map_err(be)?;
        if exact_heads {
            // Verify must match the per-token `rms_norm_heads` arithmetic exactly.
            self.ops
                .rms_norm_heads_rope(
                    &self.stream,
                    &self.attn_q,
                    &ad.q_norm,
                    nh as u32,
                    hd as u32,
                    self.n_rot as u32,
                    pos0 as u32,
                    Some(&self.pos_meta),
                    self.rope_base,
                    1,
                    batch as u32,
                    self.eps,
                )
                .map_err(be)?;
            self.ops
                .rms_norm_heads_rope(
                    &self.stream,
                    &kb,
                    &ad.k_norm,
                    nkv as u32,
                    hd as u32,
                    self.n_rot as u32,
                    pos0 as u32,
                    Some(&self.pos_meta),
                    self.rope_base,
                    1,
                    batch as u32,
                    self.eps,
                )
                .map_err(be)?;
        } else {
            moe.rms_norm_strided(
                &self.stream,
                &self.attn_q,
                0,
                hd as u32,
                &ad.q_norm,
                &self.attn_q,
                0,
                hd as u32,
                hd as u32,
                (batch * nh) as u32,
                self.eps,
            )
            .map_err(be)?;
            moe.rms_norm_strided(
                &self.stream,
                &kb,
                0,
                hd as u32,
                &ad.k_norm,
                &kb,
                0,
                hd as u32,
                hd as u32,
                (batch * nkv) as u32,
                self.eps,
            )
            .map_err(be)?;
            self.ops
                .rope_or_meta(
                    &self.stream,
                    &self.attn_q,
                    nh as u32,
                    hd as u32,
                    self.n_rot as u32,
                    pos0 as u32,
                    None,
                    self.rope_base,
                    1,
                    batch as u32,
                )
                .map_err(be)?;
            self.ops
                .rope_or_meta(
                    &self.stream,
                    &kb,
                    nkv as u32,
                    hd as u32,
                    self.n_rot as u32,
                    pos0 as u32,
                    None,
                    self.rope_base,
                    1,
                    batch as u32,
                )
                .map_err(be)?;
        }
        let row = (nkv * hd) as u32;
        self.kv_store_dev(ad, &kb, &vb, row, batch as u32)?;
        if any_sparse && ad.idx.is_some() {
            self.qwen4_attn_sparse_dev(ad, Some(&self.pos_meta), pos0 as u32, batch as u32)?;
        } else {
            self.qwen4_attn_dev(ad, Some(&self.pos_meta), pos0 as u32, batch as u32)?;
        }
        self.hops
            .mul_sigmoid(&self.stream, &self.attn_o, &self.attn_g, (batch * nh * hd) as u32)
            .map_err(be)?;
        if o_w.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, &self.attn_o, &self.bxq, &self.bxsc, (batch * nh * hd / 32) as u32)
                .map_err(be)?;
        }
        self.gpu_mm_launch_from_x(o_w, batch, &self.attn_o, &self.y_batch)?;
        Ok(())
    }

    /// Batched device FFN for one layer: `cur_batch` -> D2D `bx` -> router/top-k/shared gate+up on device
    /// -> preloaded grouped routed experts -> shared SwiGLU/Q8/down -> per-row sigmoid gate combine ->
    /// D2D `sc.out` to `y_batch`. No host loop, upload or sync.
    /// Stage 2B: fill staging set `k % 2` with GTT layer `gtt_layers[k]` on the copy stream, waiting the
    /// set's `free` event first (recorded by the layer two positions back) so it is never overwritten while
    /// a queued kernel still reads it. Sources are the static read-only GTT tensors; copies use the source
    /// layer's actual tensor byte lengths (the set is sized to the max GTT layer, tail never read).
    fn stage_fill(&self, s: &HipPrefillStage, k: usize) -> Result<(), EngineError> {
        let slot = k % 2;
        let nl = s.gtt_layers[k];
        let nf = &self.layers[nl].ffn;
        let (Some(bg), Some(bu), Some(bd)) = (nf.gate_exps_gpu.as_ref(), nf.up_exps_gpu.as_ref(), nf.down_exps_gpu.as_ref()) else {
            return Err(unsupported("staged layer lost its GTT experts"));
        };
        let (cg, cu, cd) = s.layer_bytes[k];
        s.copy_stream.wait_event(&s.free[slot]).map_err(be)?;
        s.sets[slot].gate.copy_from_at_async(0, bg, 0, cg, &s.copy_stream).map_err(be)?;
        s.sets[slot].up.copy_from_at_async(0, bu, 0, cu, &s.copy_stream).map_err(be)?;
        s.sets[slot].down.copy_from_at_async(0, bd, 0, cd, &s.copy_stream).map_err(be)?;
        s.staged[slot].record(&s.copy_stream).map_err(be)?;
        Ok(())
    }

    fn ffn_batch_dev(&self, il: usize, batch: usize, stage: Option<&HipPrefillStage>) -> Result<(), EngineError> {
        let _p = phase::begin(phase::FFN);
        let (Some(moe), Some(sc)) = (self.moe_ops.as_ref(), self.ex.as_ref()) else {
            return Err(unsupported("qwen4exp: batch_dev needs the MoE kernels and scratch"));
        };
        let f = &self.layers[il].ffn;
        let (Some(gb), Some(ub), Some(db)) = (f.gate_exps_gpu.as_ref(), f.up_exps_gpu.as_ref(), f.down_exps_gpu.as_ref()) else {
            return Err(unsupported("qwen4exp: batch_dev needs device experts"));
        };
        let Some(gin) = f.gate_inp_dev.as_ref() else {
            return Err(unsupported("qwen4exp: batch_dev needs the shared-expert gate input"));
        };
        // Stage 2B: a staged GTT layer reads its routed experts from the VRAM set instead of GTT. The main
        // stream waits the set's staged event before the grouped matmuls; router/shared launches above run
        // before the wait so they overlap any copy tail.
        let st = stage;
        let staged_k = st
            .and_then(|s| s.pos_of_layer.get(il).copied().flatten())
            .filter(|_| batch >= self.stage_min);
        let (gb, ub, db) = match staged_k {
            Some(k) => {
                let s = st.unwrap();
                self.stream.wait_event(&s.staged[k % 2]).map_err(be)?;
                (&s.sets[k % 2].gate, &s.sets[k % 2].up, &s.sets[k % 2].down)
            }
            None => (gb, ub, db),
        };
        self.bx
            .copy_from_at_async(0, &self.cur_batch, 0, batch * self.n_embd * 4, &self.stream)
            .map_err(be)?;
        let router = f.router.as_ref().unwrap();
        // hc_mix_batch_dev already wrote the Q8 form of cur_batch into bxq/bxsc.
        self.gpu_mm_launch(router, batch, &self.by)?;
        moe.moe_topk_softmax(
            &self.stream,
            &self.by,
            &sc.ids,
            &sc.wts,
            self.n_expert as u32,
            self.n_used as u32,
            1.0,
            None,
            batch as u32,
        )
        .map_err(be)?;
        let n_ff = self.n_ff_sh;
        let gs_buf = self.by.sub_buffer(0, batch * n_ff * 4).map_err(be)?;
        let us_buf = self.by.sub_buffer(batch * n_ff * 4, batch * n_ff * 4).map_err(be)?;
        self.gpu_mm_launch(&f.gate_sh, batch, &gs_buf)?;
        self.gpu_mm_launch(&f.up_sh, batch, &us_buf)?;
        if batch < 8
            && batch * self.n_used <= crate::expert_cache::MAX_IDS_LIMIT
            && self.cache_overlap_ok(f)
            && f.cache.as_ref().is_some_and(|c| c.slots as usize >= batch * self.n_used)
        {
            // Pipelined verify batch: resolve every token up front and stream all fills while the
            // shared branch and earlier tokens' matvecs run on the main stream.
            self.routed_experts_batch_gpu_launch_overlap(moe, sc, f, gb, ub, db, batch, &gs_buf, &us_buf, gin)?;
        } else if batch < 8 && self.cache_overlap_ok(f) {
            // Cache too small for all tokens at once: still overlap each token's down fill with its
            // gate/up matvecs; token 0 hides the shared-expert branch behind its gate/up copy.
            let k = f.gate_exps.info.ne[0] as usize;
            let xsc_bytes = (k / 32) * 16;
            for t in 0..batch {
                let xq_t = self.bxq.sub_buffer(t * k, k).map_err(be)?;
                let xsc_t = self.bxsc.sub_buffer(t * xsc_bytes, xsc_bytes).map_err(be)?;
                let id_off = (t * self.n_used) as u32;
                let row_off = (t * self.n_embd) as u32;
                let ok = if t == 0 {
                    self.routed_experts_gpu_launch_overlap_at(
                        moe,
                        sc,
                        f,
                        gb,
                        ub,
                        db,
                        &self.bx,
                        row_off,
                        &xq_t,
                        &xsc_t,
                        id_off,
                        row_off,
                        || self.shared_ffn_batch_dev(f, batch, &gs_buf, &us_buf, gin),
                    )?
                } else {
                    self.routed_experts_gpu_launch_overlap_at(
                        moe,
                        sc,
                        f,
                        gb,
                        ub,
                        db,
                        &self.bx,
                        row_off,
                        &xq_t,
                        &xsc_t,
                        id_off,
                        row_off,
                        || Ok(()),
                    )?
                };
                if !ok {
                    return Err(EngineError::Backend("qwen4exp: cache overlap unsupported in batch verify".into()));
                }
            }
        } else {
            self.routed_experts_batch_gpu_launch(moe, sc, f, gb, ub, db, &[], &[], &[], batch, true)?;
            // Stage 2B: the set is free once all three weight-reading matmuls are enqueued; record it on the
            // main stream and prefetch the next same-parity GTT layer into it on the copy stream.
            if let Some(k) = staged_k {
                let s = st.unwrap();
                s.free[k % 2].record(&self.stream).map_err(be)?;
                if k + 2 < s.gtt_layers.len() {
                    self.stage_fill(s, k + 2)?;
                }
            }
            self.ops
                .swiglu_q8(
                    &self.stream,
                    &gs_buf,
                    &us_buf,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    (batch * n_ff) as u32,
                )
                .map_err(be)?;
            self.gpu_mm_launch(&f.down_sh, batch, &self.by)?;
            self.kernels
                .dot_sig(&self.stream, &self.cur_batch, gin, &self.sg_batch, self.n_embd as u32, batch as u32)
                .map_err(be)?;
        }
        // The FFN epilogue is left in `sc.out`/`self.by`/`sg_batch` (and the inject in `hc_inject`):
        // the next batch consumer folds the residual update into its leading HC norm.
        Ok(())
    }

    /// Apply a deferred FFN epilogue to `res_batch` (used before PLE layers and at the end of verify).
    fn ffn_epilogue_batch_dev(&self, batch: usize) -> Result<(), EngineError> {
        let sc = self
            .ex
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: batch_dev needs MoE scratch"))?;
        self.kernels
            .hc_combine_scaled_add_batch(
                &self.stream,
                &self.res_batch,
                &sc.out,
                &self.by,
                &self.sg_batch,
                &self.hc_inject,
                self.n_embd as u32,
                self.hc as u32,
                batch as u32,
            )
            .map_err(be)
    }

    /// Every layer has its experts and (for full attention) its KV cache on the device: a captured graph cannot
    /// fall back to the host for a single layer.
    fn layers_on_device(&self) -> bool {
        self.moe_ops.is_some()
            && self.ex.is_some()
            && self.layers.iter().zip(&self.kv_dev).all(|(l, kv)| {
                let f = &l.ffn;
                (l.mixer.qkvz.is_some() || kv.is_some())
                    && f.gate_exps_gpu.is_some()
                    && f.up_exps_gpu.is_some()
                    && f.down_exps_gpu.is_some()
                    && f.gate_inp_dev.is_some()
            })
    }

    /// One decoder layer on the device: HC mix -> sub-layer -> combine -> HC mix -> FFN.
    /// `pending_ffn` means the previous layer left its FFN epilogue uncombined in `ex.out`/`lo`/`sg_dev`;
    /// the leading HC mix then folds that epilogue into its RMSNorm (`hc_ffn_combine_norm_q8`).
    /// The same helper runs inside a captured graph and outside it.
    fn layer_dev(&self, il: usize, pos: usize, pending_ffn: bool) -> Result<(), EngineError> {
        if pending_ffn {
            self.hc_mix_dev_after_ffn_combine(&self.layers[il].hc_attn, true, &self.res_dev, &self.cur_dev)?;
        } else {
            self.hc_mix_dev(&self.layers[il].hc_attn, true, &self.res_dev, &self.cur_dev, &self.inject_dev)?;
        }
        let is_recr = self.layers[il].mixer.qkvz.is_some();
        if is_recr {
            self.linear_attn_dev(il, &self.cur_dev, &self.y_dev)?;
        } else if !self.full_attn_dev(il, pos, &self.cur_dev, &self.y_dev)? {
            return Err(unsupported("dense attention fell back inside the graph region"));
        }
        // Fused: hc_combine(res, y_dev) folded into the FFN hc_mix's leading rms_norm (hc_combine_norm_q8).
        self.hc_mix_dev_after_combine(
            &self.layers[il].hc_ffn,
            true,
            &self.res_dev,
            &self.y_dev,
            &self.inject_dev,
            &self.cur_dev,
        )?;
        if !self.ffn_dev(il, &self.cur_dev, false)? {
            return Err(unsupported("FFN fell back inside the graph region"));
        }
        // The FFN epilogue is left for the next layer's `hc_mix_dev_after_ffn_combine`; PLE layers and
        // the final head mixer flush it explicitly first.
        Ok(())
    }

    /// Captures (once) all layers + the head mixer (+ output head when it lives in VRAM) into a graph
    /// and replays it at `pos` (read by the kernels from `pos_meta`). PLE reads the embedding already
    /// uploaded to `self.ple_emb`; the head mixer output lands in `cur_dev` and logits in `logit_buf`.
    fn run_graphed(&mut self, pos: usize) -> Result<(), EngineError> {
        if self.graph_exec.is_none() {
            let exec = self
                .stream
                .capture_graph_labeled("hipGraph:layers", |_s| {
                    let mape = |e: EngineError| HipError::InvalidArg(e.to_string());
                    let mut pending_ffn = false;
                    for il in 0..self.layers.len() {
                        if self.layers[il].ple_key.is_some() {
                            // PLE reads res_dev before the HC mix: flush the pending FFN epilogue first.
                            if pending_ffn {
                                self.flush_ffn_combine().map_err(mape)?;
                                pending_ffn = false;
                            }
                            self.ple_apply_dev_preuploaded(il).map_err(mape)?;
                        }
                        self.layer_dev(il, pos, pending_ffn).map_err(mape)?;
                        pending_ffn = true;
                    }
                    if pending_ffn {
                        self.hc_mix_dev_after_ffn_combine(&self.head, false, &self.res_dev, &self.cur_dev)
                            .map_err(mape)?;
                    } else {
                        self.hc_mix_dev(&self.head, false, &self.res_dev, &self.cur_dev, &self.inject_dev)
                            .map_err(mape)?;
                    }
                    self.lm_head_dev(&self.cur_dev).map_err(mape)?;
                    Ok(())
                })
                .map_err(be)?;
            self.graph_exec = Some(exec);
        }
        self.graph_exec.as_ref().unwrap().launch(&self.stream).map_err(be)
    }

    /// `linear_attn` with `x_dev` input and the projection result left in `y_dev` (no host round-trip).
    fn linear_attn_dev(&self, il: usize, x_dev: &HipBuffer, y_dev: &HipBuffer) -> Result<(), EngineError> {
        let g = self.layers[il]
            .mixer
            .gdn
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let conv_ch = 2 * kh * dim + vh * dim;
        let value_dim = vh * dim;
        let l = &self.layers[il];
        self.mv_from_dev(l.mixer.qkvz.as_ref().unwrap(), x_dev, &self.xn)?;
        self.mv_from_dev(l.mixer.beta_alpha.as_ref().unwrap(), x_dev, &self.gate)?;
        let x_conv = self.xn.sub_buffer(0, conv_ch * 4).map_err(be)?;
        let z = self.xn.sub_buffer(conv_ch * 4, value_dim * 4).map_err(be)?;
        let alpha = self.gate.sub_buffer(vh * 4, vh * 4).map_err(be)?;
        let beta = self.gate.sub_buffer(0, vh * 4).map_err(be)?;
        self.gdn_token_dev(il, &x_conv, &z, &alpha, &beta, &g.normed, &self.xq, &self.xsc)?;
        self.mv_from_dev(l.mixer.ssm_out.as_ref().unwrap(), &g.normed, y_dev)
    }

    /// `full_attn` for the res_dev path: `x_dev` in, the gated o_proj result in `y_dev`, no host round-trip.
    /// False when the layer is outside the device KV cache or uses M-RoPE (the caller runs the host path).
    fn full_attn_dev(&self, il: usize, pos: usize, x_dev: &HipBuffer, y_dev: &HipBuffer) -> Result<bool, EngineError> {
        let text_rope = {
            let t = self.st.rope_pos[pos];
            t[0] == t[1] && t[1] == t[2]
        };
        let Some(ad) = self.kv_dev[il].as_ref().filter(|_| pos < self.kv_cap && text_rope) else {
            return Ok(false);
        };
        self.full_attn_dev_parts(&self.layers[il].mixer, ad, pos, x_dev, y_dev)?;
        Ok(true)
    }

    /// `full_attn_dev` for an explicit full-attention mixer and its device KV/indexer state (main layers
    /// and the MTP draft block). The caller must have set `pos_meta` to `[0, pos, 0]`.
    fn full_attn_dev_parts(
        &self,
        mixer: &HipMixer,
        ad: &AttnDev,
        pos: usize,
        x_dev: &HipBuffer,
        y_dev: &HipBuffer,
    ) -> Result<(), EngineError> {
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        let moe = self
            .moe_ops
            .as_ref()
            .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
        let top_pool = (self.idx_top_k / self.kpool.max(1)) as u32;
        let use_idx = ad.idx.is_some() && std::env::var_os("OCAK_QWEN4_DENSE").is_none();
        if let Some(ix) = ad.idx.as_ref() {
            let ih = self.idx_heads as u32;
            let idim = self.idx_dim as u32;
            let kp = self.kpool as u32;
            // Keep this layer's raw/pooled indexer keys current for the token just processed.
            self.mv_from_dev(mixer.idx_k.as_ref().unwrap(), x_dev, &self.lo)?;
            moe.idx_store_raw(&self.stream, &ix.raw, &self.lo, &self.pos_meta, self.idx_dim as u32)
                .map_err(be)?;
            moe.idx_pool(
                &self.stream,
                &ix.raw,
                &ix.k_norm,
                &ix.pooled,
                Some(&self.pos_meta),
                0,
                1,
                kp,
                idim,
                self.n_rot as u32,
                self.rope_base,
                self.eps,
            )
            .map_err(be)?;
            if use_idx {
                // Query projection, norm, RoPE and top-k selection (all blocks while nv <= top_pool).
                self.mv_from_dev(mixer.idx_q.as_ref().unwrap(), x_dev, &self.lo)?;
                self.ops
                    .rms_norm_heads_rope(
                        &self.stream,
                        &self.lo,
                        &ix.q_norm,
                        ih,
                        idim,
                        self.n_rot as u32,
                        pos as u32,
                        Some(&self.pos_meta),
                        self.rope_base,
                        1,
                        1,
                        self.eps,
                    )
                    .map_err(be)?;
                let scores = self
                    .idx_scores
                    .as_ref()
                    .ok_or_else(|| unsupported("qwen4exp: missing indexer scratch"))?;
                let ids = self.idx_ids.as_ref().ok_or_else(|| unsupported("qwen4exp: missing indexer ids"))?;
                let cnt = self.idx_cnt.as_ref().ok_or_else(|| unsupported("qwen4exp: missing indexer cnt"))?;
                let stride = self.idx_stride();
                moe.idx_score(
                    &self.stream,
                    &self.lo,
                    &ix.pooled,
                    scores,
                    Some(&self.pos_meta),
                    pos as u32,
                    1,
                    kp,
                    top_pool,
                    ih,
                    idim,
                    stride,
                    1.0f32 / (idim as f32).sqrt(),
                )
                .map_err(be)?;
                moe.idx_topk(
                    &self.stream,
                    scores,
                    ids,
                    cnt,
                    Some(&self.pos_meta),
                    pos as u32,
                    1,
                    kp,
                    top_pool,
                    stride,
                )
                .map_err(be)?;
            }
        }
        self.mv_from_dev(mixer.q.as_ref().unwrap(), x_dev, &self.xn)?;
        self.mv_from_dev(mixer.k.as_ref().unwrap(), x_dev, &self.lo)?;
        self.mv_from_dev(mixer.v.as_ref().unwrap(), x_dev, &self.gate)?;
        self.hops
            .split_qg(&self.stream, &self.xn, &self.attn_q, &self.attn_g, nh as u32, hd as u32, 1)
            .map_err(be)?;
        self.ops
            .rms_norm_heads_rope(
                &self.stream,
                &self.attn_q,
                &ad.q_norm,
                nh as u32,
                hd as u32,
                self.n_rot as u32,
                pos as u32,
                Some(&self.pos_meta),
                self.rope_base,
                1,
                1,
                self.eps,
            )
            .map_err(be)?;
        self.ops
            .rms_norm_heads_rope(
                &self.stream,
                &self.lo,
                &ad.k_norm,
                nkv as u32,
                hd as u32,
                self.n_rot as u32,
                pos as u32,
                Some(&self.pos_meta),
                self.rope_base,
                1,
                1,
                self.eps,
            )
            .map_err(be)?;
        let row = (nkv * hd) as u32;
        self.kv_store_dev(ad, &self.lo, &self.gate, row, 1)?;
        if use_idx {
            self.qwen4_attn_sparse_dev(ad, Some(&self.pos_meta), pos as u32, 1)?;
        } else {
            self.qwen4_attn_dev(ad, Some(&self.pos_meta), pos as u32, 1)?;
        }
        let o_w = mixer.o.as_ref().unwrap();
        self.attn_gate_q8_w(o_w, 1, 0, &self.xq, &self.xsc)?;
        self.mv_from_dev(o_w, &self.attn_o, y_dev)?;
        Ok(())
    }

    /// `ffn` with `x_dev` in and the shared+routed result left in `sc.out`. False when a layer has no device experts.
    fn ffn_dev(&self, il: usize, x_dev: &HipBuffer, combine: bool) -> Result<bool, EngineError> {
        self.ffn_dev_for(&self.layers[il].ffn, x_dev, combine)
    }

    /// `ffn_dev` for an explicit FFN block (main layers and the MTP draft block), folding the epilogue
    /// (`add_scaled_id` + `hc_combine`) into `self.res_dev` via `self.inject_dev`.
    fn ffn_dev_for(&self, f: &HipFfn, x_dev: &HipBuffer, combine: bool) -> Result<bool, EngineError> {
        let (Some(moe), Some(sc)) = (self.moe_ops.as_ref(), self.ex.as_ref()) else {
            return Ok(false);
        };
        let (Some(gb), Some(ub), Some(db)) = (f.gate_exps_gpu.as_ref(), f.up_exps_gpu.as_ref(), f.down_exps_gpu.as_ref()) else {
            return Ok(false);
        };
        let Some(gin) = f.gate_inp_dev.as_ref() else {
            return Ok(false);
        };
        // Non-Q8 expert types read the f32 activation from `self.x`: refresh it (D2D) so the routed
        // launch never sees another stage's leftovers.
        self.x.copy_from_at_async(0, x_dev, 0, self.n_embd * 4, &self.stream).map_err(be)?;
        let router = f.router.as_ref().unwrap();
        let prep_fused = router.ty == HipWType::F32
            && f.gate_sh.ty == HipWType::Q8_0
            && f.up_sh.ty == HipWType::Q8_0
            && router.k == f.gate_sh.k
            && router.k == f.up_sh.k
            && moe
                .qwen4_ffn_prep(
                    &self.stream,
                    &router.buf,
                    x_dev,
                    &self.gate,
                    router.m,
                    &f.gate_sh.buf,
                    &f.up_sh.buf,
                    &self.xq,
                    &self.xsc,
                    &self.lo,
                    &self.xn,
                    router.k,
                    f.gate_sh.m,
                    f.up_sh.m,
                    HipWType::Q8_0.row_bytes(router.k),
                )
                .map_err(be)?;
        if !prep_fused {
            self.mv_from_dev(router, x_dev, &self.gate)?;
            self.mv_from_dev(&f.gate_sh, x_dev, &self.lo)?;
            self.mv_from_dev(&f.up_sh, x_dev, &self.xn)?;
        }
        let q8_shared = prep_fused && f.down_sh.ty == HipWType::Q8_0;
        let shared_done = q8_shared && decode_fuse_enabled();
        if shared_done {
            moe.moe_topk_swiglu_q8(
                &self.stream,
                &self.gate,
                &sc.ids,
                &sc.wts,
                self.n_expert as u32,
                self.n_used as u32,
                1.0,
                &self.lo,
                &self.xn,
                &self.sh_x,
                &self.sh_xq,
                &self.sh_xsc,
                self.n_ff_sh as u32,
            )
            .map_err(be)?;
        } else {
            moe.moe_topk_softmax(
                &self.stream,
                &self.gate,
                &sc.ids,
                &sc.wts,
                self.n_expert as u32,
                self.n_used as u32,
                1.0,
                None,
                1,
            )
            .map_err(be)?;
        }
        let overlap = self.routed_experts_gpu_launch_overlap_at(moe, sc, f, gb, ub, db, &self.x, 0, &self.xq, &self.xsc, 0, 0, || {
            self.shared_ffn_dev(moe, f, x_dev, gin, &self.sh_x, &self.sh_xq, &self.sh_xsc, shared_done)
        })?;
        if !overlap {
            self.routed_experts_gpu_launch(moe, sc, f, gb, ub, db, &[], &[], &[], true, true)?;
            self.shared_ffn_dev(moe, f, x_dev, gin, &self.sh_x, &self.sh_xq, &self.sh_xsc, shared_done)?;
        }
        if combine {
            // Fused add_scaled_id + hc_combine: val = fma(sg[0], lo, sc.out); res[s*n+d] += 2*sigmoid(inject[s])*val.
            // Writes the updated residual directly into res_dev (the following layer runs a plain rms_norm).
            self.flush_ffn_combine()?;
        }
        // When `combine` is false the caller's next `hc_mix_dev_after_ffn_combine` consumes
        // `sc.out`/`self.lo`/`self.sg_dev` directly in the fused combine+norm launch.
        Ok(true)
    }

    /// `step_emb` with the 4-stream residual resident in VRAM (OCAK_QWEN4_RES_DEV=1). PLE still runs on the
    /// host (syncing `res_dev` at its layers); GDN, Attention and FFN are device-in/device-out.
    fn step_emb_dev(
        &mut self,
        emb: Vec<f32>,
        hist_tok: u32,
        pos: usize,
        rope: [i32; 3],
        want_logits: bool,
        want_argmax: bool,
    ) -> Result<(), EngineError> {
        if pos > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        self.st.toks.truncate(pos);
        self.st.toks.push(hist_tok);
        self.st.rope_pos.truncate(pos);
        self.st.rope_pos.push(rope);
        if pos >= self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        let _ = self.ensure_kv_cap(pos + 1);
        let (n, hc) = (self.n_embd, self.hc);
        let mut res = vec![0f32; hc * n];
        for s in 0..hc {
            res[s * n..(s + 1) * n].copy_from_slice(&emb);
        }
        // Gather the host-side PLE n-gram rows before draining the stream so this CPU work can
        // overlap with any still-queued GPU work from the previous token.
        let ple_emb = if self.ple_hash.is_some() {
            Some(self.ple_embedding(&self.st.toks))
        } else {
            None
        };
        // The previous token's queued snapshot copies may still be reading res_dev: a host upload is
        // not ordered with this non-blocking stream, so drain it first.
        self.sync()?;
        self.pos_meta.upload(bytemuck::cast_slice(&[0u32, pos as u32, 0u32])).map_err(be)?;
        self.res_dev.upload(bytemuck::cast_slice(&res)).map_err(be)?;
        let mut cur_host = vec![0f32; n];
        let graph_ok = hip_graph_enabled()
            && res_dev_host_mask() == 0
            && self.layers_on_device()
            && pos < self.kv_cap
            && !hip_profile_kernels_only()
            && self.layers.iter().all(|l| l.ple_key.is_none() || l.ple_key_dev.is_some())
            && {
                let t = rope;
                t[0] == t[1] && t[1] == t[2]
            };
        if graph_ok && self.ple_hash.is_some() {
            self.ple_sync_host_to_dev()?;
            if let Some(pe) = ple_emb.as_ref() {
                self.ple_emb.upload(bytemuck::cast_slice(pe)).map_err(be)?;
            }
        }
        let mut graphed = false;
        let mut pending_ffn = false;
        for il in 0..self.layers.len() {
            if il == 0 && graph_ok {
                self.run_graphed(pos)?;
                graphed = true;
                if self.ple_hash.is_some() && self.layers.iter().any(|l| l.ple_key_dev.is_some()) {
                    self.ple_dev_hist_dirty = false;
                    self.ple_host_hist_dirty = true;
                }
                break;
            }
            if self.layers[il].ple_key.is_some() {
                if pending_ffn {
                    self.flush_ffn_combine()?;
                    pending_ffn = false;
                }
                let pe = ple_emb.as_ref().unwrap();
                if self.layers[il].ple_key_dev.is_some() {
                    self.ple_sync_host_to_dev()?;
                    self.ple_apply_dev(il, pe)?;
                    self.ple_dev_hist_dirty = false;
                    self.ple_host_hist_dirty = true;
                } else {
                    self.sync()?;
                    self.res_dev.download(bytemuck::cast_slice_mut(&mut res)).map_err(be)?;
                    self.ple_apply(il, &mut res, pe)?;
                    self.res_dev.upload(bytemuck::cast_slice(&res)).map_err(be)?;
                }
            }
            let is_recr = self.layers[il].mixer.qkvz.is_some();
            let host_mask = res_dev_host_mask();
            if pending_ffn {
                self.hc_mix_dev_after_ffn_combine(&self.layers[il].hc_attn, true, &self.res_dev, &self.cur_dev)?;
                pending_ffn = false;
            } else {
                self.hc_mix_dev(&self.layers[il].hc_attn, true, &self.res_dev, &self.cur_dev, &self.inject_dev)?;
            }
            if il
                == std::env::var("OCAK_QWEN4_RES_DEBUG")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(usize::MAX)
                && il < self.layers.len()
            {
                // Compare the device HC stages against the host reference on the actual current res.
                self.sync()?;
                let mut resh = vec![0f32; hc * n];
                self.res_dev.download(bytemuck::cast_slice_mut(&mut resh)).map_err(be)?;
                let mut xnh = vec![0f32; hc * n];
                self.xn.download(bytemuck::cast_slice_mut(&mut xnh)).map_err(be)?;
                let mut gateh = vec![0f32; hc * n];
                self.gate.download(bytemuck::cast_slice_mut(&mut gateh)).map_err(be)?;
                let mut curh = vec![0f32; n];
                self.cur_dev.download(bytemuck::cast_slice_mut(&mut curh)).map_err(be)?;
                let mut maxn = 0f32;
                for s in 0..hc {
                    let mut w = vec![0f32; n];
                    ops::rms_norm(
                        &resh[s * n..(s + 1) * n],
                        &self.layers[il].hc_attn.norm_host[s * n..(s + 1) * n],
                        &mut w,
                        self.eps,
                    );
                    for d in 0..n {
                        maxn = maxn.max((w[d] - xnh[s * n + d]).abs());
                    }
                }
                let mut mixed = vec![0f32; n];
                for s in 0..hc {
                    for d in 0..n {
                        mixed[d] += xnh[s * n + d] * sigmoid(gateh[s * n + d]);
                    }
                }
                for v in mixed.iter_mut() {
                    *v /= hc as f32;
                }
                let maxr = (0..n).fold(0f32, |a, d| a.max((mixed[d] - curh[d]).abs()));
                let mut loh = vec![0f32; self.layers[il].hc_attn.down_inject.as_ref().unwrap().m as usize];
                self.lo.download(bytemuck::cast_slice_mut(&mut loh)).map_err(be)?;
                let mut injh = vec![0f32; hc];
                self.inject_dev.download(bytemuck::cast_slice_mut(&mut injh)).map_err(be)?;
                let mut xh = vec![0f32; self.layers[il].hc_attn.up.k as usize];
                self.x.download(bytemuck::cast_slice_mut(&mut xh)).map_err(be)?;
                let rows = loh.len();
                let mut maxi = 0f32;
                let mut maxx = 0f32;
                for s in 0..hc {
                    maxi = maxi.max((injh[s] - loh[rows - hc + s] / hc as f32).abs());
                }
                for i in 0..xh.len() {
                    let v = loh[i] / hc as f32;
                    maxx = maxx.max((xh[i] - v / (1.0 + (-v).exp())).abs());
                }
                eprintln!(
                    "[res-debug] layer0 norm maxdiff {maxn:.6}, reduce maxdiff {maxr:.6}, inject maxdiff {maxi:.6}, silu maxdiff {maxx:.6}"
                );
            }
            let done = if is_recr {
                if host_mask & 2 != 0 {
                    false
                } else {
                    self.linear_attn_dev(il, &self.cur_dev, &self.y_dev)?;
                    true
                }
            } else if host_mask & 1 != 0 {
                false
            } else {
                self.full_attn_dev(il, pos, &self.cur_dev, &self.y_dev)?
            };
            if !done {
                self.sync()?;
                self.cur_dev.download(bytemuck::cast_slice_mut(&mut cur_host)).map_err(be)?;
                let block = if is_recr {
                    self.linear_attn(il, &cur_host)?
                } else {
                    self.full_attn(il, &cur_host, pos)?
                };
                self.y_dev.upload(bytemuck::cast_slice(&block)).map_err(be)?;
            }
            if std::env::var("OCAK_QWEN4_RES_DUMP").is_ok() {
                self.sync()?;
                self.res_dev.download(bytemuck::cast_slice_mut(&mut res)).map_err(be)?;
                let mut yh = vec![0f32; n];
                self.y_dev.download(bytemuck::cast_slice_mut(&mut yh)).map_err(be)?;
                let mut jh = vec![0f32; hc];
                self.inject_dev.download(bytemuck::cast_slice_mut(&mut jh)).map_err(be)?;
                let mut ch = vec![0f32; n];
                self.cur_dev.download(bytemuck::cast_slice_mut(&mut ch)).map_err(be)?;
                eprintln!(
                    "[res-dump] dev {il} {:.6} y {:.6} inj {:.6} cur {:.6} cur0 {:.6} {:.6} {:.6}",
                    res.iter().sum::<f32>(),
                    yh.iter().sum::<f32>(),
                    jh.iter().sum::<f32>(),
                    ch.iter().sum::<f32>(),
                    ch[0],
                    ch[1],
                    ch[2]
                );
            }
            // Fused: hc_combine(res, y_dev) folded into the FFN hc_mix's leading rms_norm (hc_combine_norm_q8).
            self.hc_mix_dev_after_combine(
                &self.layers[il].hc_ffn,
                true,
                &self.res_dev,
                &self.y_dev,
                &self.inject_dev,
                &self.cur_dev,
            )?;
            let done = if host_mask & 4 != 0 {
                false
            } else {
                self.ffn_dev(il, &self.cur_dev, false)?
            };
            if !done {
                self.sync()?;
                self.cur_dev.download(bytemuck::cast_slice_mut(&mut cur_host)).map_err(be)?;
                let block = self.ffn(il, &cur_host)?;
                self.y_dev.upload(bytemuck::cast_slice(&block)).map_err(be)?;
            }
            let ffn_out = if done { &self.ex.as_ref().unwrap().out } else { &self.y_dev };
            // The device FFN leaves its epilogue pending for the next layer's fused combine+norm
            // (or the head mixer below); only the host fallback needs the explicit combine now.
            if done {
                pending_ffn = true;
            } else {
                self.hc_combine_dev(&self.res_dev, ffn_out, &self.inject_dev)?;
            }
            if !done && std::env::var("OCAK_QWEN4_RES_DUMP").is_ok() {
                self.sync()?;
                self.res_dev.download(bytemuck::cast_slice_mut(&mut res)).map_err(be)?;
                let mut yh = vec![0f32; n];
                ffn_out.download(bytemuck::cast_slice_mut(&mut yh)).map_err(be)?;
                let mut jh = vec![0f32; hc];
                self.inject_dev.download(bytemuck::cast_slice_mut(&mut jh)).map_err(be)?;
                let mut ch = vec![0f32; n];
                self.cur_dev.download(bytemuck::cast_slice_mut(&mut ch)).map_err(be)?;
                eprintln!(
                    "[res-dump] dev {il} {:.6} y {:.6} inj {:.6} cur {:.6} cur0 {:.6} {:.6} {:.6}",
                    res.iter().sum::<f32>(),
                    yh.iter().sum::<f32>(),
                    jh.iter().sum::<f32>(),
                    ch.iter().sum::<f32>(),
                    ch[0],
                    ch[1],
                    ch[2]
                );
            }
        }
        if !graphed {
            if pending_ffn {
                self.hc_mix_dev_after_ffn_combine(&self.head, false, &self.res_dev, &self.cur_dev)?;
            } else {
                self.hc_mix_dev(&self.head, false, &self.res_dev, &self.cur_dev, &self.inject_dev)?;
            }
        }
        if std::env::var("OCAK_QWEN4_RES_DEBUG").is_ok() {
            self.sync()?;
            let mut resh = vec![0f32; hc * n];
            self.res_dev.download(bytemuck::cast_slice_mut(&mut resh)).map_err(be)?;
            let mut curh = vec![0f32; n];
            self.cur_dev.download(bytemuck::cast_slice_mut(&mut curh)).map_err(be)?;
            // Host reference for the head mixer (pure function; the shared scratch is dead at step end).
            let (mixed, _) = hc_mix(&HcParts::of(self), &self.head, &resh)?;
            let mx = (0..n).fold(0f32, |a, d| a.max((mixed[d] - curh[d]).abs()));
            eprintln!("[res-debug] head maxdiff {mx:.6}");
        }
        // Non-graph fallback: enqueue the output head on the device before the single readback sync.
        // The graph path already did this in run_graphed.
        if !graphed && (want_logits || want_argmax) && self.output_gpu.is_some() {
            self.lm_head_dev(&self.cur_dev)?;
        }
        if want_argmax && self.output_gpu.is_some() {
            let nv = (self.logit_buf.size() / 4) as u32;
            self.ops
                .argmax(
                    &self.stream,
                    &self.logit_buf,
                    &self.argmax_pv,
                    &self.argmax_pi,
                    &self.argmax_out,
                    nv,
                )
                .map_err(be)?;
        }
        // One sync before reading anything back: the res/cur downloads are synchronous memcpys, not
        // ordered with this non-blocking stream.
        self.sync()?;
        self.res_dev.download(bytemuck::cast_slice_mut(&mut res)).map_err(be)?;
        self.h_last.clear();
        self.h_last.extend_from_slice(&res);
        let mut cur = vec![0f32; n];
        self.cur_dev.download(bytemuck::cast_slice_mut(&mut cur)).map_err(be)?;
        self.hidden.copy_from_slice(&cur);
        if want_logits {
            let _p = phase::begin(phase::HEAD);
            if self.output_gpu.is_some() {
                let mut lg = vec![0f32; self.logit_buf.size() / 4];
                self.logit_buf.download(bytemuck::cast_slice_mut(&mut lg)).map_err(be)?;
                self.logits = lg;
            } else {
                self.logits = self.lm_head(&cur)?;
            }
        }
        if want_argmax {
            if self.output_gpu.is_some() {
                let mut idx = [0u32; 1];
                self.argmax_out.download(bytemuck::cast_slice_mut(&mut idx)).map_err(be)?;
                self.last_argmax = idx[0];
            } else {
                if !want_logits {
                    self.logits = self.lm_head(&cur)?;
                }
                self.last_argmax = argmax_f32(&self.logits);
            }
        }
        Ok(())
    }

    /// Restore the MTP host prefix from its device KV/indexer buffers when host fallback starts.
    fn mtp_restore_host_prefix(&mut self, mp: &mut MtpHip, need_pos: usize) -> Result<(), EngineError> {
        if mp.dev.is_none() {
            return Ok(());
        }
        let prefix = need_pos.min(self.kv_cap);
        if prefix == 0 {
            return Ok(());
        }
        let row = self.n_head_kv * self.head_dim;
        if mp.st.kv_k.len() < prefix * row {
            self.sync()?;
            let mut k = Vec::new();
            let mut v = Vec::new();
            {
                let dev = mp.dev.as_ref().unwrap();
                self.kv_download_prefix(&dev.ad, prefix, &mut k, &mut v)?;
            }
            mp.st.kv_k = k;
            mp.st.kv_v = v;
        }
        if self.idx_dim > 0 && self.kpool > 0 {
            let raw_need = prefix * self.idx_dim;
            if mp.st.idx_k.len() < raw_need {
                let has_idx = mp.dev.as_ref().unwrap().ad.idx.is_some();
                if has_idx {
                    self.sync()?;
                    let mut raw = vec![0f32; raw_need];
                    let pool_need = (prefix / self.kpool) * self.idx_dim;
                    let mut pooled = vec![0f32; pool_need];
                    {
                        let dev = mp.dev.as_ref().unwrap();
                        let ix = dev.ad.idx.as_ref().unwrap();
                        ix.raw.download_at(0, bytemuck::cast_slice_mut(&mut raw)).map_err(be)?;
                        if pool_need > 0 {
                            ix.pooled.download_at(0, bytemuck::cast_slice_mut(&mut pooled)).map_err(be)?;
                        }
                    }
                    mp.st.idx_k = raw;
                    mp.st.idx_p = pooled;
                }
            }
        }
        // Reconstruct rope_pos for the restored prefix.
        if mp.st.rope_pos.len() < prefix {
            mp.st.rope_pos.clear();
            for pos in 0..prefix {
                let p = (pos as i64 + self.rope_delta) as i32;
                mp.st.rope_pos.push([p; 3]);
            }
        }
        Ok(())
    }

    /// Stage 3E: before the host path touches a full layer past the device KV range, rebuild the host
    /// KV mirror and indexer caches from the device caches for positions `0..min(need_pos, kv_cap)`.
    /// If the host caches already cover that prefix, this is a no-op.
    fn restore_host_prefix(&mut self, il: usize, need_pos: usize) -> Result<(), EngineError> {
        let prefix = need_pos.min(self.kv_cap);
        if prefix == 0 {
            return Ok(());
        }
        let Some(ad) = self.kv_dev[il].as_ref() else {
            return Ok(());
        };
        let row = self.n_head_kv * self.head_dim;
        if self.st.kv_k[il].len() < prefix * row {
            self.sync()?;
            let mut k = Vec::new();
            let mut v = Vec::new();
            self.kv_download_prefix(ad, prefix, &mut k, &mut v)?;
            self.st.kv_k[il] = k;
            self.st.kv_v[il] = v;
        }
        if let Some(ix) = ad.idx.as_ref() {
            if self.idx_dim > 0 && self.kpool > 0 {
                let raw_need = prefix * self.idx_dim;
                if self.st.idx_k[il].len() < raw_need {
                    self.sync()?;
                    let mut raw = vec![0f32; raw_need];
                    ix.raw.download_at(0, bytemuck::cast_slice_mut(&mut raw)).map_err(be)?;
                    self.st.idx_k[il] = raw;
                    let pool_need = (prefix / self.kpool) * self.idx_dim;
                    let mut pooled = vec![0f32; pool_need];
                    if pool_need > 0 {
                        ix.pooled.download_at(0, bytemuck::cast_slice_mut(&mut pooled)).map_err(be)?;
                    }
                    self.st.idx_p[il] = pooled;
                }
            }
        }
        Ok(())
    }

    /// Copies the indexer keys that the host path computed for `pos0..pos0 + n` to the device caches, which later
    /// device decode steps score.
    fn idx_push_dev(&self, il: usize, pos0: usize, n: usize) -> Result<(), EngineError> {
        let Some(ix) = self.kv_dev[il].as_ref().and_then(|ad| ad.idx.as_ref()) else {
            return Ok(());
        };
        let (d, end) = (self.idx_dim, pos0 + n);
        if end > self.kv_cap || self.st.idx_k[il].len() != end * d {
            return Ok(());
        }
        ix.raw
            .upload_at(pos0 * d * 4, bytemuck::cast_slice(&self.st.idx_k[il][pos0 * d..end * d]))
            .map_err(be)?;
        let (b0, b1) = (pos0 / self.kpool, end / self.kpool);
        if b1 > b0 && self.st.idx_p[il].len() >= b1 * d {
            ix.pooled
                .upload_at(b0 * d * 4, bytemuck::cast_slice(&self.st.idx_p[il][b0 * d..b1 * d]))
                .map_err(be)?;
        }
        Ok(())
    }

    fn full_attn(&mut self, il: usize, x: &[f32], pos: usize) -> Result<Vec<f32>, EngineError> {
        let _p = phase::begin(phase::ATTN);
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        self.restore_host_prefix(il, pos)?;
        let sel = self.indexer_select(il, x, pos)?;
        self.idx_push_dev(il, pos, 1)?;
        let (q_rows, k_rows, v_rows, o_rows, q_norm, k_norm) = {
            let l = &self.layers[il];
            (
                l.mixer.q.as_ref().unwrap().m as usize,
                l.mixer.k.as_ref().unwrap().m as usize,
                l.mixer.v.as_ref().unwrap().m as usize,
                l.mixer.o.as_ref().unwrap().m as usize,
                l.mixer.q_norm_host.clone().unwrap(),
                l.mixer.k_norm_host.clone().unwrap(),
            )
        };
        {
            let l = &self.layers[il];
            let q = l.mixer.q.as_ref().unwrap();
            let k = l.mixer.k.as_ref().unwrap();
            let v = l.mixer.v.as_ref().unwrap();
            let need_q8 = q.ty.uses_q8_act() || k.ty.uses_q8_act() || v.ty.uses_q8_act();
            self.prepare_x(x, need_q8)?;
            self.gpu_mv_prepared(q, &self.xn)?;
            self.gpu_mv_prepared(k, &self.lo)?;
            self.gpu_mv_prepared(v, &self.gate)?;
        }
        // Device path (text positions, no sparse selection): Q/K norm, RoPE and the KV append run in VRAM,
        // then Split-K attention and the gated o_proj. The host KV is still appended below (only K/V are
        // downloaded back) so the sparse fallback past the cache cap keeps working.
        let text_rope = {
            let t = self.st.rope_pos[pos];
            t[0] == t[1] && t[1] == t[2]
        };
        if sel.is_none() && text_rope {
            if let Some(ad) = self.kv_dev[il].as_ref().filter(|_| pos < self.kv_cap) {
                self.hops
                    .split_qg(&self.stream, &self.xn, &self.attn_q, &self.attn_g, nh as u32, hd as u32, 1)
                    .map_err(be)?;
                self.ops
                    .rms_norm_heads_rope(
                        &self.stream,
                        &self.attn_q,
                        &ad.q_norm,
                        nh as u32,
                        hd as u32,
                        self.n_rot as u32,
                        pos as u32,
                        None,
                        self.rope_base,
                        1,
                        1,
                        self.eps,
                    )
                    .map_err(be)?;
                self.ops
                    .rms_norm_heads_rope(
                        &self.stream,
                        &self.lo,
                        &ad.k_norm,
                        nkv as u32,
                        hd as u32,
                        self.n_rot as u32,
                        pos as u32,
                        None,
                        self.rope_base,
                        1,
                        1,
                        self.eps,
                    )
                    .map_err(be)?;
                let row = nkv * hd * 4;
                if ad.q8 {
                    self.hops
                        .kv_store_q8_pos(&self.stream, &ad.kvk, &self.lo, pos as u32, (nkv * hd) as u32)
                        .map_err(be)?;
                    self.hops
                        .kv_store_q8_pos(&self.stream, &ad.kvv, &self.gate, pos as u32, (nkv * hd) as u32)
                        .map_err(be)?;
                } else {
                    ad.kvk.copy_from_at_async(pos * row, &self.lo, 0, row, &self.stream).map_err(be)?;
                    ad.kvv.copy_from_at_async(pos * row, &self.gate, 0, row, &self.stream).map_err(be)?;
                }
                self.qwen4_attn_dev(ad, None, pos as u32, 1)?;
                self.attn_gate_q8(il, 1, 0, &self.xq, &self.xsc)?;
                let o_w = self.layers[il].mixer.o.as_ref().unwrap();
                self.mv_from_dev(o_w, &self.attn_o, &self.xn)?;
                self.sync()?;
                let mut out = vec![0f32; o_rows];
                self.xn.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
                // The host K/V mirror is only needed once the sparse fallback can run (past the cap).
                if pos + 1 >= self.kv_cap {
                    let mut kc = vec![0f32; k_rows];
                    self.lo.download(bytemuck::cast_slice_mut(&mut kc)).map_err(be)?;
                    let mut vc = vec![0f32; v_rows];
                    self.gate.download(bytemuck::cast_slice_mut(&mut vc)).map_err(be)?;
                    self.st.kv_k[il].truncate(pos * nkv * hd);
                    self.st.kv_v[il].truncate(pos * nkv * hd);
                    self.st.kv_k[il].extend_from_slice(&kc);
                    self.st.kv_v[il].extend_from_slice(&vc);
                }
                return Ok(out);
            }
        }
        self.sync()?;
        // The device path stops mirroring K/V to the host below the device cache cap: restore the
        // prefix from VRAM the first time the sparse/host path needs it.
        let row = nkv * hd;
        if self.st.kv_k[il].len() < (pos + 1) * row && self.st.kv_k[il].len() < self.kv_cap * row {
            if let Some(ad) = self.kv_dev[il].as_ref() {
                let mut k = Vec::new();
                let mut v = Vec::new();
                self.kv_download_prefix(ad, self.kv_cap, &mut k, &mut v)?;
                self.st.kv_k[il] = k;
                self.st.kv_v[il] = v;
            }
        }
        let mut qfull = vec![0f32; q_rows];
        self.xn.download(bytemuck::cast_slice_mut(&mut qfull)).map_err(be)?;
        let mut kc = vec![0f32; k_rows];
        self.lo.download(bytemuck::cast_slice_mut(&mut kc)).map_err(be)?;
        let mut vc = vec![0f32; v_rows];
        self.gate.download(bytemuck::cast_slice_mut(&mut vc)).map_err(be)?;
        let mut qh = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for h in 0..nh {
            qh[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        ops::rms_norm_heads(&mut qh, &q_norm, nh, hd, self.eps);
        ops::rms_norm_heads(&mut kc, &k_norm, nkv, hd, self.eps);
        let triple = self.st.rope_pos[pos];
        self.rope_at(&mut qh, nh, hd, triple);
        self.rope_at(&mut kc, nkv, hd, triple);
        self.st.kv_k[il].truncate(pos * nkv * hd);
        self.st.kv_v[il].truncate(pos * nkv * hd);
        self.st.kv_k[il].extend_from_slice(&kc);
        self.st.kv_v[il].extend_from_slice(&vc);
        self.kv_append_dev(il, pos, &kc, &vc)?;
        if sel.is_none() && self.attn_dev_launch(il, pos, 1, &qh)? {
            // Attention output stays in VRAM: gate, Q8 and o_proj all run on the device.
            self.attn_g.upload(bytemuck::cast_slice(&gate)).map_err(be)?;
            self.attn_gate_q8(il, 1, 0, &self.xq, &self.xsc)?;
            let o_w = self.layers[il].mixer.o.as_ref().unwrap();
            self.mv_from_dev(o_w, &self.attn_o, &self.xn)?;
            self.sync()?;
            let mut out = vec![0f32; o_rows];
            self.xn.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
            return Ok(out);
        }
        let mut att = {
            let ts: Vec<usize> = sel.unwrap_or_else(|| (0..=pos).collect());
            let n_t = ts.len();
            let (ck, cv) = (&self.st.kv_k[il], &self.st.kv_v[il]);
            let scale = 1.0 / (hd as f32).sqrt();
            let group = nh / nkv;
            let mut att = vec![0f32; nh * hd];
            let mut sc = vec![0f32; n_t];
            for h in 0..nh {
                let kvh = h / group;
                let qv = &qh[h * hd..(h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for (i, &t) in ts.iter().enumerate() {
                    let kv = &ck[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    sc[i] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let out = &mut att[h * hd..(h + 1) * hd];
                for (i, &t) in ts.iter().enumerate() {
                    let w = sc[i] / sum;
                    let vv = &cv[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    for d in 0..hd {
                        out[d] += w * vv[d];
                    }
                }
            }
            att
        };
        ops::mul_sigmoid_inplace(&mut att, &gate);
        {
            let l = &self.layers[il];
            self.gpu_mv(l.mixer.o.as_ref().unwrap(), &att, &self.xn)?;
        }
        self.sync()?;
        let mut out = vec![0f32; o_rows];
        self.xn.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
        Ok(out)
    }

    fn indexer_select(&mut self, il: usize, x: &[f32], pos: usize) -> Result<Option<Vec<usize>>, EngineError> {
        let has_idx = self.layers[il].mixer.idx_q.is_some() && self.layers[il].mixer.idx_k.is_some();
        if !has_idx {
            return Ok(None);
        }
        let (kpool, idim, nih) = (self.kpool, self.idx_dim, self.idx_heads);
        let top_pool = self.idx_top_k / kpool;
        if self.st.idx_k[il].len() != pos * idim {
            // The device attention path does not update the indexer caches: never index a stale one.
            // Dense causal attention (selection None) is exact, just slower, until the caches are rebuilt.
            return Ok(None);
        }
        // Below top_k every causal position is selected, so the query projection and scoring are
        // skipped; only the key cache (needed once the sequence passes top_k) is still updated.
        let need_sel = (pos + 1) / kpool > top_pool;
        {
            let l = &self.layers[il];
            let ik = l.mixer.idx_k.as_ref().unwrap();
            let iq = if need_sel { l.mixer.idx_q.as_ref() } else { None };
            let need_q8 = ik.ty.uses_q8_act() || iq.is_some_and(|q| q.ty.uses_q8_act());
            self.prepare_x(x, need_q8)?;
            self.gpu_mv_prepared(ik, &self.lo)?;
            if let Some(iq) = iq {
                self.gpu_mv_prepared(iq, &self.gate)?;
            }
        }
        self.sync()?;
        let mut k_raw = vec![0f32; idim];
        self.lo.download(bytemuck::cast_slice_mut(&mut k_raw)).map_err(be)?;
        let mut q = vec![0f32; nih * idim];
        if need_sel {
            self.gate.download(bytemuck::cast_slice_mut(&mut q)).map_err(be)?;
        }
        self.st.idx_k[il].truncate(pos * idim);
        self.st.idx_k[il].extend_from_slice(&k_raw);
        self.st.idx_p[il].truncate((pos / kpool) * idim);
        let nv = (pos + 1) / kpool;
        if (pos + 1).is_multiple_of(kpool) {
            let b = nv - 1;
            let mut pooled = vec![0f32; idim];
            for m in 0..kpool {
                let row = &self.st.idx_k[il][(b * kpool + m) * idim..(b * kpool + m + 1) * idim];
                for d in 0..idim {
                    pooled[d] += row[d] / kpool as f32;
                }
            }
            let mut normed = vec![0f32; idim];
            let kn = self.layers[il].mixer.idx_k_norm.clone().unwrap();
            ops::rms_norm(&pooled, &kn, &mut normed, self.eps);
            let first = self.st.rope_pos[b * kpool];
            self.rope_at(&mut normed, 1, idim, first);
            self.st.idx_p[il].extend_from_slice(&normed);
        }
        let qn = self.layers[il].mixer.idx_q_norm.clone().unwrap();
        ops::rms_norm_heads(&mut q, &qn, nih, idim, self.eps);
        let own = self.st.rope_pos[pos];
        self.rope_at(&mut q, nih, idim, own);
        if nv <= top_pool || std::env::var_os("OCAK_QWEN4_DENSE").is_some() {
            return Ok(None);
        }
        let wscale = 1.0 / (idim as f32).sqrt();
        let pools = &self.st.idx_p[il];
        let mut score: Vec<(f32, usize)> = (0..nv)
            .map(|b| {
                let kp = &pools[b * idim..(b + 1) * idim];
                let mut s = 0f32;
                for h in 0..nih {
                    let qh = &q[h * idim..(h + 1) * idim];
                    s += qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wscale;
                }
                (s, b)
            })
            .collect();
        score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        score.truncate(top_pool);
        let mut blocks: Vec<usize> = score.iter().map(|&(_, b)| b).collect();
        blocks.sort_unstable();
        let mut ts: Vec<usize> = blocks.iter().flat_map(|&b| b * kpool..(b + 1) * kpool).collect();
        let n_tail = (pos + 1) % kpool;
        ts.extend(pos + 1 - n_tail..=pos);
        if n_tail == 0 {
            ts.sort_unstable();
            return Ok(Some(ts));
        }
        Ok(Some(ts))
    }

    fn ffn(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let _p = phase::begin(phase::FFN);
        let ffn = &self.layers[il].ffn;
        self.ffn_for(&self.g, ffn, x)
    }

    fn ffn_for(&self, g: &GgufFile, f: &HipFfn, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let _p = phase::begin(phase::FFN);
        let n_ff = self.n_ff_sh;
        let gate_inp = f.gate_sh_inp.clone();
        let mut logits = vec![0f32; self.n_expert];
        let mut gs = vec![0f32; n_ff];
        let mut us = vec![0f32; n_ff];
        let gpu_experts = self.moe_ops.is_some()
            && self.ex.is_some()
            && f.gate_exps_gpu.is_some()
            && f.up_exps_gpu.is_some()
            && f.down_exps_gpu.is_some();
        {
            let router = f.router.as_ref().ok_or_else(|| unsupported("qwen4exp: missing router"))?;
            let gsh = &f.gate_sh;
            let ush = &f.up_sh;
            let need_q8 = router.ty.uses_q8_act() || gsh.ty.uses_q8_act() || ush.ty.uses_q8_act() || gpu_experts;
            self.prepare_x(x, need_q8)?;
            self.gpu_mv_prepared(router, &self.gate)?;
            if gpu_experts {
                // Router stays on the device: the same softmax/top-k kernel as the verify path fills the
                // expert ids and weights that `qmv_id_q8_batch` consumes.
                let (moe, sc) = (self.moe_ops.as_ref().unwrap(), self.ex.as_ref().unwrap());
                moe.moe_topk_softmax(
                    &self.stream,
                    &self.gate,
                    &sc.ids,
                    &sc.wts,
                    self.n_expert as u32,
                    self.n_used as u32,
                    1.0,
                    None,
                    1,
                )
                .map_err(be)?;
            }
            self.gpu_mv_prepared(gsh, &self.lo)?;
            self.gpu_mv_prepared(ush, &self.xn)?;
        }
        self.sync()?;
        if !gpu_experts {
            self.gate.download(bytemuck::cast_slice_mut(&mut logits)).map_err(be)?;
            self.lo.download(bytemuck::cast_slice_mut(&mut gs)).map_err(be)?;
            self.xn.download(bytemuck::cast_slice_mut(&mut us)).map_err(be)?;
            let mut out = self.routed_experts_for(g, f, x, &logits)?;
            let mut mids = vec![0f32; n_ff];
            ops::swiglu(&gs, &us, &mut mids);
            {
                let dsh = &f.down_sh;
                self.prepare_x(&mids, dsh.ty.uses_q8_act())?;
                self.gpu_mv_prepared(dsh, &self.lo)?;
            }
            self.sync()?;
            let mut sh = vec![0f32; self.n_embd];
            self.lo.download(bytemuck::cast_slice_mut(&mut sh)).map_err(be)?;
            let sg = sigmoid(x.iter().zip(&gate_inp).map(|(a, b)| a * b).sum::<f32>());
            for (o, s) in out.iter_mut().zip(&sh) {
                *o += s * sg;
            }
            return Ok(out);
        }
        // GPU experts: routed experts, the shared-expert SwiGLU+Q8 and its down projection are all
        // enqueued before one sync; the shared gate scalar is computed on the host while the GPU runs.
        let (moe, sc) = (self.moe_ops.as_ref().unwrap(), self.ex.as_ref().unwrap());
        self.routed_experts_gpu_launch(
            moe,
            sc,
            f,
            f.gate_exps_gpu.as_ref().unwrap(),
            f.up_exps_gpu.as_ref().unwrap(),
            f.down_exps_gpu.as_ref().unwrap(),
            &[],
            &[],
            x,
            true,
            true,
        )?;
        self.ops
            .swiglu_q8(&self.stream, &self.lo, &self.xn, &self.x, &self.xq, &self.xsc, n_ff as u32)
            .map_err(be)?;
        self.gpu_mv_prepared(&f.down_sh, &self.lo)?;
        let sg = sigmoid(x.iter().zip(&gate_inp).map(|(a, b)| a * b).sum::<f32>());
        moe.add_scaled(&self.stream, &sc.out, 0, &self.lo, 0, self.n_embd as u32, sg)
            .map_err(be)?;
        self.sync()?;
        let mut out = vec![0f32; self.n_embd];
        sc.out.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
        Ok(out)
    }

    fn routed_experts_for(&self, g: &GgufFile, f: &HipFfn, x: &[f32], logits: &[f32]) -> Result<Vec<f32>, EngineError> {
        let (ne, nu) = (self.n_expert, self.n_used);
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        let mut idx: Vec<usize> = (0..ne).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        idx.truncate(nu);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum();
        let wts: Vec<f32> = idx.iter().map(|&e| probs[e] / wsum).collect();
        if let (Some(moe), Some(sc), Some(gb), Some(ub), Some(db)) = (
            self.moe_ops.as_ref(),
            self.ex.as_ref(),
            f.gate_exps_gpu.as_ref(),
            f.up_exps_gpu.as_ref(),
            f.down_exps_gpu.as_ref(),
        ) {
            return self.routed_experts_gpu(moe, sc, f, gb, ub, db, &idx, &wts, x, false);
        }
        audit::note_dispatch("routed experts: CPU path for a layer without VRAM/GTT experts");
        Ok(self.routed_experts_cpu(g, f, x, &idx, &wts))
    }
    /// CPU fallback for routed experts (non-resident layers and the MTP head).
    fn routed_experts_cpu(&self, g: &GgufFile, f: &HipFfn, x: &[f32], idx: &[usize], wts: &[f32]) -> Vec<f32> {
        let _p = phase::begin(phase::EXPERTS_CPU);
        let n = self.n_embd;
        let gate_m = &f.gate_exps;
        let up_m = &f.up_exps;
        let down_m = &f.down_exps;
        let (rows_gu, rows_d) = (gate_m.info.ne[1] as usize, down_m.info.ne[1] as usize);
        let (k_gu, k_d) = (gate_m.info.ne[0] as usize, down_m.info.ne[0] as usize);
        let (ty_g, ty_u, ty_d) = (gate_m.info.ty, up_m.info.ty, down_m.info.ty);
        let (rb_gu, rb_d) = (ty_g.row_bytes(k_gu).unwrap_or(0), ty_d.row_bytes(k_d).unwrap_or(0));
        let (gate_all, up_all, down_all) = (g.tensor_data(&gate_m.info), g.tensor_data(&up_m.info), g.tensor_data(&down_m.info));
        let mut out = vec![0f32; n];
        let parts: Vec<Vec<f32>> = idx
            .par_iter()
            .zip(wts.par_iter())
            .map(|(&e, &w)| {
                let mut gate = vec![0f32; rows_gu];
                let mut up = vec![0f32; rows_gu];
                gemv_serial(
                    ty_g,
                    &gate_all[e * rows_gu * rb_gu..(e + 1) * rows_gu * rb_gu],
                    x,
                    &mut gate,
                    k_gu,
                    rows_gu,
                );
                gemv_serial(
                    ty_u,
                    &up_all[e * rows_gu * rb_gu..(e + 1) * rows_gu * rb_gu],
                    x,
                    &mut up,
                    k_gu,
                    rows_gu,
                );
                let mut mid = vec![0f32; rows_gu];
                ops::swiglu(&gate, &up, &mut mid);
                let mut down = vec![0f32; rows_d];
                gemv_serial(
                    ty_d,
                    &down_all[e * rows_d * rb_d..(e + 1) * rows_d * rb_d],
                    &mid,
                    &mut down,
                    k_d,
                    rows_d,
                );
                for v in &mut down {
                    *v *= w;
                }
                down
            })
            .collect();
        for part in &parts {
            for d in 0..n {
                out[d] += part[d];
            }
        }
        out
    }

    /// Shared-expert SwiGLU + Q8 + down + scalar gate, writing `lo`/`sg_dev`. The caller supplies the
    /// activation buffers so the overlap path can use separate scratch from the routed expert input.
    #[allow(clippy::too_many_arguments)]
    fn shared_ffn_dev(
        &self,
        moe: &HipMoeOps,
        f: &HipFfn,
        x_dev: &HipBuffer,
        gin: &HipBuffer,
        x: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        swiglu_done: bool,
    ) -> Result<(), EngineError> {
        if !swiglu_done {
            self.ops
                .swiglu_q8(&self.stream, &self.lo, &self.xn, x, xq, xsc, self.n_ff_sh as u32)
                .map_err(be)?;
        }
        let down_fused = f.down_sh.ty == HipWType::Q8_0
            && moe
                .qwen4_sh_down_dotsig(
                    &self.stream,
                    &f.down_sh.buf,
                    xq,
                    xsc,
                    &self.lo,
                    f.down_sh.k,
                    f.down_sh.m,
                    HipWType::Q8_0.row_bytes(f.down_sh.k),
                    x_dev,
                    gin,
                    &self.sg_dev,
                    self.n_embd as u32,
                )
                .map_err(be)?;
        if !down_fused {
            self.mv_from_dev_q8(&f.down_sh, x, xq, xsc, &self.lo)?;
            self.kernels
                .dot_sig(&self.stream, x_dev, gin, &self.sg_dev, self.n_embd as u32, 1)
                .map_err(be)?;
        }
        Ok(())
    }

    /// Shared-expert SwiGLU + Q8 + down + scalar gate for a short batch, using the separate overlap
    /// buffers so the routed-token cache fill can run concurrently.
    fn shared_ffn_batch_dev(&self, f: &HipFfn, batch: usize, gs: &HipBuffer, us: &HipBuffer, gin: &HipBuffer) -> Result<(), EngineError> {
        self.ops
            .swiglu_q8(
                &self.stream,
                gs,
                us,
                &self.sh_x,
                &self.sh_xq,
                &self.sh_xsc,
                (batch * self.n_ff_sh) as u32,
            )
            .map_err(be)?;
        self.gpu_mm_launch_from_x_q8(&f.down_sh, batch, &self.sh_x, &self.sh_xq, &self.sh_xsc, &self.by)?;
        self.kernels
            .dot_sig(&self.stream, &self.cur_batch, gin, &self.sg_batch, self.n_embd as u32, batch as u32)
            .map_err(be)?;
        Ok(())
    }

    /// Whether a GTT-cached layer can take the overlapped fill path.
    fn cache_overlap_ok(&self, f: &HipFfn) -> bool {
        if !cache_overlap_enabled() || f.cache.is_none() {
            return false;
        }
        let (Ok(ty_g), Ok(ty_u), Ok(ty_d)) = (
            hip_wtype(f.gate_exps.info.ty),
            hip_wtype(f.up_exps.info.ty),
            hip_wtype(f.down_exps.info.ty),
        ) else {
            return false;
        };
        ex_q8_type(ty_g) && ex_q8_type(ty_u) && ex_q8_type(ty_d)
    }

    /// Pipelined short-batch overlap for a GTT-cached layer. All `batch * n_used` lookups resolve at
    /// once (safe when `slots >= batch * n_used` and at most `MAX_IDS` ids), then the cache stream
    /// copies every token's gate/up and down experts under two events. The main stream runs the
    /// shared-expert branch while those copies start, then each token's gate/up matvecs, one batched
    /// routed SwiGLU+Q8 over all token-expert rows, the per-token down matvecs and one batched routed
    /// `add_scaled_id` into `sc.out`. Token-expert rows live at `(t * n_used + e)` offsets in the
    /// per-token scratch buffers, so the result matches the per-token loop and the captured graph.
    #[allow(clippy::too_many_arguments)]
    fn routed_experts_batch_gpu_launch_overlap(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        batch: usize,
        gs_buf: &HipBuffer,
        us_buf: &HipBuffer,
        gin: &HipBuffer,
    ) -> Result<(), EngineError> {
        let cache = f.cache.as_ref().expect("cache_overlap_ok checked");
        let gate_m = &f.gate_exps;
        let up_m = &f.up_exps;
        let down_m = &f.down_exps;
        let (k_gu, rows_gu) = (gate_m.info.ne[0] as u32, gate_m.info.ne[1] as u32);
        let (k_d, rows_d) = (down_m.info.ne[0] as u32, down_m.info.ne[1] as u32);
        let (Ok(ty_g), Ok(ty_u), Ok(ty_d)) = (hip_wtype(gate_m.info.ty), hip_wtype(up_m.info.ty), hip_wtype(down_m.info.ty)) else {
            return Err(EngineError::Backend("qwen4exp: cache overlap type mismatch".into()));
        };
        let (g_slice, u_slice, d_slice) = (
            ty_g.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_u.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_d.row_bytes(k_d) as u64 * rows_d as u64,
        );
        let count = self.n_used as u32;
        let total_ids = batch as u32 * count;
        let srcs = [gb, ub, db];
        let slices = [g_slice, u_slice, d_slice];
        let miss_bytes = (1 + 2 * (batch * self.n_used)) * 4;
        let miss_all = self.cache_misses.sub_buffer(0, miss_bytes).map_err(be)?;
        cache
            .resolve_at(
                &self.stream,
                moe,
                &sc.ids,
                0,
                &self.cache_slot_ids,
                &miss_all,
                total_ids,
                self.n_expert as u32,
            )
            .map_err(be)?;
        self.cache_fork.record(&self.stream).map_err(be)?;
        self.cache_stream.wait_event(&self.cache_fork).map_err(be)?;
        cache
            .fill_tensors(&self.cache_stream, moe, &miss_all, total_ids, &srcs, &slices, 0, 2)
            .map_err(be)?;
        self.cache_gateup.record(&self.cache_stream).map_err(be)?;
        cache
            .fill_tensors(&self.cache_stream, moe, &miss_all, total_ids, &srcs, &slices, 2, 3)
            .map_err(be)?;
        self.cache_down.record(&self.cache_stream).map_err(be)?;
        self.shared_ffn_batch_dev(f, batch, gs_buf, us_buf, gin)?;
        self.stream.wait_event(&self.cache_gateup).map_err(be)?;
        for (ty, w, y, slice) in [(ty_g, &cache.bufs[0], &sc.gate, g_slice), (ty_u, &cache.bufs[1], &sc.up, u_slice)] {
            if !moe
                .qmv_id_q8_batch_grouped(
                    &self.stream,
                    ty,
                    w,
                    &self.bxq,
                    &self.bxsc,
                    &self.iq_tbl,
                    &self.cache_slot_ids,
                    0,
                    total_ids,
                    y,
                    0,
                    k_gu,
                    rows_gu,
                    slice,
                    k_gu / 32,
                    count,
                )
                .map_err(be)?
            {
                return Err(EngineError::Backend(format!(
                    "qwen4exp: qmv_id_q8_batch_grouped unavailable for {ty:?}"
                )));
            }
        }
        self.ops
            .swiglu_q8(&self.stream, &sc.gate, &sc.up, &sc.act, &sc.qbuf, &sc.qsc, total_ids * rows_gu)
            .map_err(be)?;
        self.stream.wait_event(&self.cache_down).map_err(be)?;
        if !moe
            .qmv_id_q8_batch_grouped(
                &self.stream,
                ty_d,
                &cache.bufs[2],
                &sc.qbuf,
                &sc.qsc,
                &self.iq_tbl,
                &self.cache_slot_ids,
                0,
                total_ids,
                &sc.down,
                0,
                k_d,
                rows_d,
                d_slice,
                k_d / 32,
                1,
            )
            .map_err(be)?
        {
            return Err(EngineError::Backend(format!(
                "qwen4exp: qmv_id_q8_batch_grouped unavailable for {ty_d:?}"
            )));
        }
        moe.add_scaled_id(
            &self.stream,
            &sc.out,
            0,
            &sc.down,
            0,
            &sc.wts,
            self.n_embd as u32,
            0,
            count,
            true,
            batch as u32,
        )
        .map_err(be)?;
        Ok(())
    }

    /// Cached routed-expert FFN at a routed-id/activation/output offset: resolve ids on the main stream,
    /// fill gate/up and down on the cache stream, run `pre_gateup` on the main stream while gate/up
    /// copies, then run gate/up matvecs while the down copy finishes. Returns false when this shape/type
    /// cannot use it (before touching `pre_gateup`).
    #[allow(clippy::too_many_arguments)]
    fn routed_experts_gpu_launch_overlap_at<F>(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        x_buf: &HipBuffer,
        x_off: u32,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        id_off: u32,
        out_off: u32,
        pre_gateup: F,
    ) -> Result<bool, EngineError>
    where
        F: FnOnce() -> Result<(), EngineError>,
    {
        if !self.cache_overlap_ok(f) {
            return Ok(false);
        }
        let cache = f.cache.as_ref().unwrap();
        let gate_m = &f.gate_exps;
        let up_m = &f.up_exps;
        let down_m = &f.down_exps;
        let (k_gu, rows_gu) = (gate_m.info.ne[0] as u32, gate_m.info.ne[1] as u32);
        let (k_d, rows_d) = (down_m.info.ne[0] as u32, down_m.info.ne[1] as u32);
        let (Ok(ty_g), Ok(ty_u), Ok(ty_d)) = (hip_wtype(gate_m.info.ty), hip_wtype(up_m.info.ty), hip_wtype(down_m.info.ty)) else {
            return Ok(false);
        };
        let (g_slice, u_slice, d_slice) = (
            ty_g.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_u.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_d.row_bytes(k_d) as u64 * rows_d as u64,
        );
        let count = self.n_used as u32;
        let srcs = [gb, ub, db];
        let slices = [g_slice, u_slice, d_slice];
        cache
            .resolve_at(
                &self.stream,
                moe,
                &sc.ids,
                id_off,
                &self.cache_slot_ids,
                &self.cache_misses,
                count,
                self.n_expert as u32,
            )
            .map_err(be)?;
        self.cache_fork.record(&self.stream).map_err(be)?;
        self.cache_stream.wait_event(&self.cache_fork).map_err(be)?;
        cache
            .fill_tensors(&self.cache_stream, moe, &self.cache_misses, count, &srcs, &slices, 0, 2)
            .map_err(be)?;
        self.cache_gateup.record(&self.cache_stream).map_err(be)?;
        cache
            .fill_tensors(&self.cache_stream, moe, &self.cache_misses, count, &srcs, &slices, 2, 3)
            .map_err(be)?;
        self.cache_down.record(&self.cache_stream).map_err(be)?;
        // Caller work (shared expert branch) runs on the main stream while gate/up fill is in flight.
        pre_gateup()?;
        self.stream.wait_event(&self.cache_gateup).map_err(be)?;
        let mut done = moe
            .qmv_id_q8_batch(
                &self.stream,
                ty_g,
                &cache.bufs[0],
                xq,
                xsc,
                &self.iq_tbl,
                &self.cache_slot_ids,
                id_off,
                count,
                &sc.gate,
                0,
                k_gu,
                rows_gu,
                g_slice,
                0,
            )
            .map_err(be)?;
        if !done {
            moe.qmv_id_batch(
                &self.stream,
                ty_g,
                &cache.bufs[0],
                &self.iq_tbl,
                &self.cache_slot_ids,
                id_off,
                count,
                x_buf,
                x_off,
                0,
                &sc.gate,
                0,
                k_gu,
                rows_gu,
                g_slice,
            )
            .map_err(be)?;
        }
        done = moe
            .qmv_id_q8_batch(
                &self.stream,
                ty_u,
                &cache.bufs[1],
                xq,
                xsc,
                &self.iq_tbl,
                &self.cache_slot_ids,
                id_off,
                count,
                &sc.up,
                0,
                k_gu,
                rows_gu,
                u_slice,
                0,
            )
            .map_err(be)?;
        if !done {
            moe.qmv_id_batch(
                &self.stream,
                ty_u,
                &cache.bufs[1],
                &self.iq_tbl,
                &self.cache_slot_ids,
                id_off,
                count,
                x_buf,
                x_off,
                0,
                &sc.up,
                0,
                k_gu,
                rows_gu,
                u_slice,
            )
            .map_err(be)?;
        }
        self.ops
            .swiglu_q8(&self.stream, &sc.gate, &sc.up, &sc.act, &sc.qbuf, &sc.qsc, count * rows_gu)
            .map_err(be)?;
        // The down weight copy overlaps the gate/up matvecs and routed activation.
        self.stream.wait_event(&self.cache_down).map_err(be)?;
        done = moe
            .qmv_id_q8_batch(
                &self.stream,
                ty_d,
                &cache.bufs[2],
                &sc.qbuf,
                &sc.qsc,
                &self.iq_tbl,
                &self.cache_slot_ids,
                id_off,
                count,
                &sc.down,
                0,
                k_d,
                rows_d,
                d_slice,
                k_d / 32,
            )
            .map_err(be)?;
        if !done {
            moe.qmv_id_batch(
                &self.stream,
                ty_d,
                &cache.bufs[2],
                &self.iq_tbl,
                &self.cache_slot_ids,
                id_off,
                count,
                &sc.act,
                0,
                0,
                &sc.down,
                0,
                k_d,
                rows_d,
                d_slice,
            )
            .map_err(be)?;
        }
        moe.add_scaled_id(
            &self.stream,
            &sc.out,
            out_off,
            &sc.down,
            0,
            &sc.wts,
            self.n_embd as u32,
            id_off,
            count,
            true,
            1,
        )
        .map_err(be)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_experts_gpu_launch(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        idx: &[usize],
        wts: &[f32],
        x: &[f32],
        preloaded: bool,
        prepared: bool,
    ) -> Result<(), EngineError> {
        let x_host = (!prepared).then_some(x);
        self.routed_experts_gpu_launch_at(
            moe, sc, f, gb, ub, db, idx, wts, preloaded, x_host, &self.x, 0, &self.xq, &self.xsc, 0, 0,
        )
    }

    /// `routed_experts_gpu_launch` at a specific routed-id slot and output offset. Lets a small
    /// multi-token batch run each token's expert matvecs on the same stream with no host round-trip:
    /// `id_off`/`wts_off` index `sc.ids`/`sc.wts`, `x_buf`/`x_off` hold the f32 activation row,
    /// `xq`/`xsc` hold its Q8 form, and `out_off` selects the `sc.out` row.
    #[allow(clippy::too_many_arguments)]
    fn routed_experts_gpu_launch_at(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        idx: &[usize],
        wts: &[f32],
        preloaded: bool,
        x_host: Option<&[f32]>,
        x_buf: &HipBuffer,
        x_off: u32,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        id_off: u32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let _p = phase::begin(phase::EXPERTS_GPU);
        let (e, ne, nu) = (self.n_embd, self.n_expert, self.n_used);
        let gate_m = &f.gate_exps;
        let up_m = &f.up_exps;
        let down_m = &f.down_exps;
        let (k_gu, rows_gu) = (gate_m.info.ne[0] as u32, gate_m.info.ne[1] as u32);
        let (k_d, rows_d) = (down_m.info.ne[0] as u32, down_m.info.ne[1] as u32);
        let (ty_g, ty_u, ty_d) = (hip_wtype(gate_m.info.ty)?, hip_wtype(up_m.info.ty)?, hip_wtype(down_m.info.ty)?);
        let (g_slice, u_slice, d_slice) = (
            ty_g.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_u.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_d.row_bytes(k_d) as u64 * rows_d as u64,
        );
        if !preloaded {
            let ids: Vec<u32> = idx.iter().map(|&v| v as u32).collect();
            sc.ids.upload(bytemuck::cast_slice(&ids)).map_err(be)?;
            sc.wts.upload(bytemuck::cast_slice(wts)).map_err(be)?;
        }
        let count = nu as u32;
        // GTT-resident layer with a VRAM LRU cache: resolve the routed ids to cache slots and fill the
        // misses (all device-side, so the captured graph stays valid), then read from the slot pool.
        if let Some(cache) = f.cache.as_ref() {
            cache
                .record_at(
                    &self.stream,
                    moe,
                    &sc.ids,
                    id_off,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    count,
                    self.n_expert as u32,
                    &[gb, ub, db],
                    &[g_slice, u_slice, d_slice],
                )
                .map_err(be)?;
        }
        let (wg, wu, wd, ex_ids) = match f.cache.as_ref() {
            Some(c) => (&c.bufs[0], &c.bufs[1], &c.bufs[2], &self.cache_slot_ids),
            None => (gb, ub, db, &sc.ids),
        };
        if let Some(xh) = x_host {
            self.prepare_x(xh, ex_q8_type(ty_g) || ex_q8_type(ty_u))?;
        }
        let mut done = false;
        if ex_q8_type(ty_g) {
            done = moe
                .qmv_id_q8_batch(
                    &self.stream,
                    ty_g,
                    wg,
                    xq,
                    xsc,
                    &self.iq_tbl,
                    ex_ids,
                    id_off,
                    count,
                    &sc.gate,
                    0,
                    k_gu,
                    rows_gu,
                    g_slice,
                    0,
                )
                .map_err(be)?;
        }
        if !done {
            audit::note_dispatch(format!("{ty_g:?}: qmv_id_q8_batch unavailable -> qmv_id_batch"));
            moe.qmv_id_batch(
                &self.stream,
                ty_g,
                wg,
                &self.iq_tbl,
                ex_ids,
                id_off,
                count,
                x_buf,
                x_off,
                0,
                &sc.gate,
                0,
                k_gu,
                rows_gu,
                g_slice,
            )
            .map_err(be)?;
        }
        let mut done = false;
        if ex_q8_type(ty_u) {
            done = moe
                .qmv_id_q8_batch(
                    &self.stream,
                    ty_u,
                    wu,
                    xq,
                    xsc,
                    &self.iq_tbl,
                    ex_ids,
                    id_off,
                    count,
                    &sc.up,
                    0,
                    k_gu,
                    rows_gu,
                    u_slice,
                    0,
                )
                .map_err(be)?;
        }
        if !done {
            audit::note_dispatch(format!("{ty_u:?}: qmv_id_q8_batch unavailable -> qmv_id_batch"));
            moe.qmv_id_batch(
                &self.stream,
                ty_u,
                wu,
                &self.iq_tbl,
                ex_ids,
                id_off,
                count,
                x_buf,
                x_off,
                0,
                &sc.up,
                0,
                k_gu,
                rows_gu,
                u_slice,
            )
            .map_err(be)?;
        }
        let mut done = false;
        if ex_q8_type(ty_d) {
            self.ops
                .swiglu_q8(&self.stream, &sc.gate, &sc.up, &sc.act, &sc.qbuf, &sc.qsc, count * rows_gu)
                .map_err(be)?;
            done = moe
                .qmv_id_q8_batch(
                    &self.stream,
                    ty_d,
                    wd,
                    &sc.qbuf,
                    &sc.qsc,
                    &self.iq_tbl,
                    ex_ids,
                    id_off,
                    count,
                    &sc.down,
                    0,
                    k_d,
                    rows_d,
                    d_slice,
                    k_d / 32,
                )
                .map_err(be)?;
        }
        if !ex_q8_type(ty_d) {
            self.ops
                .swiglu(&self.stream, &sc.gate, &sc.up, &sc.act, count * rows_gu)
                .map_err(be)?;
        }
        if !done {
            if ex_q8_type(ty_d) {
                audit::note_dispatch(format!("{ty_d:?}: qmv_id_q8_batch unavailable -> qmv_id_batch"));
            }
            moe.qmv_id_batch(
                &self.stream,
                ty_d,
                wd,
                &self.iq_tbl,
                ex_ids,
                id_off,
                count,
                &sc.act,
                0,
                k_d,
                &sc.down,
                0,
                k_d,
                rows_d,
                d_slice,
            )
            .map_err(be)?;
        }
        moe.add_scaled_id(
            &self.stream,
            &sc.out,
            out_off,
            &sc.down,
            0,
            &sc.wts,
            e as u32,
            id_off,
            count,
            true,
            1,
        )
        .map_err(be)?;
        let _ = ne;
        Ok(())
    }

    /// `routed_experts_gpu_launch` + the sync and download of the summed expert output.
    #[allow(clippy::too_many_arguments)]
    fn routed_experts_gpu(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        idx: &[usize],
        wts: &[f32],
        x: &[f32],
        preloaded: bool,
    ) -> Result<Vec<f32>, EngineError> {
        self.routed_experts_gpu_launch(moe, sc, f, gb, ub, db, idx, wts, x, preloaded, false)?;
        self.sync()?;
        let mut out = vec![0f32; self.n_embd];
        sc.out.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
        Ok(out)
    }

    /// Batched matmul of `w` against the activation already in `bx`/`bxq`/`bxsc` (`n` rows), writing `n`
    /// rows of `w.m` into `y`. No synchronization: the caller decides when to download.
    fn gpu_mm_launch(&self, w: &HipMat, n: usize, y: &HipBuffer) -> Result<(), EngineError> {
        if self.try_blas_qmm(w, n, &self.bx, y)? {
            return Ok(());
        }
        let split = (n >= 64).then_some(&self.split_buf);
        if w.ty.is_iq() {
            self.iq_kernels
                .qmm_with_split_capped(
                    w.ty,
                    &self.stream,
                    &w.buf,
                    &self.bxq,
                    &self.bxsc,
                    y,
                    &self.iq_tbl,
                    split,
                    w.k,
                    w.m,
                    n as u32,
                    PREFILL_SPLIT_GY_CAP,
                )
                .map_err(be)
        } else {
            self.kernels
                .qmm_with_split_capped(
                    w.ty,
                    &self.stream,
                    &w.buf,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    y,
                    split,
                    w.k,
                    w.m,
                    n as u32,
                    PREFILL_SPLIT_GY_CAP,
                )
                .map_err(be)
        }
    }

    /// Batched dense matmul on the GPU: `xs` is `n` rows of `w.k`, returns `n` rows of `w.m`.
    fn gpu_mm_download(&self, w: &HipMat, xs: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
        let (k, m) = (w.k as usize, w.m as usize);
        if n == 0 || n > self.batch_max {
            return Err(EngineError::Backend(format!("qwen4exp: batch {n} out of range")));
        }
        if xs.len() != n * k {
            return Err(EngineError::Backend(format!("qwen4exp: gpu_mm input {} != {n}*{k}", xs.len())));
        }
        self.bx.upload(bytemuck::cast_slice(xs)).map_err(be)?;
        if w.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (xs.len() / 32) as u32)
                .map_err(be)?;
        }
        self.gpu_mm_launch(w, n, &self.by)?;
        self.sync()?;
        let mut out = vec![0f32; n * m];
        self.by.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
        Ok(out)
    }

    fn hc_mix_batch(&self, hcw: &HipHc, res: &[Vec<f32>]) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), EngineError> {
        let _p = phase::begin(phase::HC);
        let (n_embd, hc, eps) = (self.n_embd, self.hc, self.eps);
        let n = res.len();
        let ch = hc * n_embd;
        let mut xn_flat = vec![0f32; n * ch];
        for (t, r) in res.iter().enumerate() {
            for st_i in 0..hc {
                let src = &r[st_i * n_embd..(st_i + 1) * n_embd];
                let w = &hcw.norm_host[st_i * n_embd..(st_i + 1) * n_embd];
                let dst = &mut xn_flat[t * ch + st_i * n_embd..t * ch + (st_i + 1) * n_embd];
                ops::rms_norm(src, w, dst, eps);
            }
        }
        let (down, with_inject) = match (hcw.down_inject.as_ref(), hcw.down.as_ref()) {
            (Some(di), _) => (di, true),
            (None, Some(d)) => (d, false),
            (None, None) => return Err(unsupported("qwen4exp: hyper-connection has no down projection")),
        };
        // Same kernel sequence as the single-token `hc_mix`, only the matmuls are batched: the epilogue
        // runs the identical `hc_lo_f32` per row, so verify stays bit-exact.
        self.bx.upload(bytemuck::cast_slice(&xn_flat)).map_err(be)?;
        if down.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (xn_flat.len() / 32) as u32)
                .map_err(be)?;
        }
        self.gpu_mm_launch(down, n, &self.by)?;
        let rows = down.m as usize;
        let inp_rows = rows - if with_inject { hc } else { 0 };
        self.kernels
            .hc_lo(
                &self.stream,
                &self.by,
                &self.bx,
                &self.hc_inject,
                rows as u32,
                hc as u32,
                with_inject,
                n as u32,
            )
            .map_err(be)?;
        if hcw.up.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (n * inp_rows / 32) as u32)
                .map_err(be)?;
        }
        self.gpu_mm_launch(&hcw.up, n, &self.by)?;
        self.sync()?;
        let mut gate = vec![0f32; n * ch];
        self.by.download(bytemuck::cast_slice_mut(&mut gate)).map_err(be)?;
        let mut inj_flat = vec![0f32; n * hc];
        if with_inject {
            self.hc_inject.download(bytemuck::cast_slice_mut(&mut inj_flat)).map_err(be)?;
        }
        let mut out = Vec::with_capacity(n);
        for t in 0..n {
            let xn = &xn_flat[t * ch..(t + 1) * ch];
            let g = &gate[t * ch..(t + 1) * ch];
            out.push(hc_reduce(xn, g, hc, n_embd));
        }
        let injects = (0..n)
            .map(|t| {
                if with_inject {
                    inj_flat[t * hc..(t + 1) * hc].to_vec()
                } else {
                    Vec::new()
                }
            })
            .collect();
        Ok((out, injects))
    }

    fn linear_attn_batch(&mut self, il: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.linear_attn_batch_inner(il, xs, None)
    }

    /// `linear_attn_batch` for speculative verify: also snapshots conv/SSM state after every token but the last.
    fn linear_attn_batch_capture(
        &mut self,
        il: usize,
        xs: &[Vec<f32>],
        snap_conv: &mut Vec<Vec<f32>>,
        snap_ssm: &mut Vec<Vec<f32>>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.linear_attn_batch_inner(il, xs, Some((snap_conv, snap_ssm)))
    }

    /// Batched GDN on the device: the qkvz/beta_alpha matmuls stay in VRAM, every token runs the same
    /// conv/recurrence/norm kernels as the single-token path (so verify stays bit-identical to sequential
    /// decode), and only the normed batch and the final output are downloaded. With `snap`, the conv/SSM
    /// state after each token but the last is downloaded for rollback.
    fn linear_attn_batch_inner(
        &mut self,
        il: usize,
        xs: &[Vec<f32>],
        mut snap: Option<(&mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let _p = phase::begin(phase::GDN);
        let n = xs.len();
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let value_dim = vh * dim;
        let conv_ch = 2 * kh * dim + value_dim;
        let flat: Vec<f32> = xs.iter().flat_map(|r| r.iter().copied()).collect();
        let (q_rows, ba_rows, out_rows) = {
            let l = &self.layers[il];
            (
                l.mixer.qkvz.as_ref().unwrap().m as usize,
                l.mixer.beta_alpha.as_ref().unwrap().m as usize,
                l.mixer.ssm_out.as_ref().unwrap().m as usize,
            )
        };
        self.bx.upload(bytemuck::cast_slice(&flat)).map_err(be)?;
        {
            let l = &self.layers[il];
            let qkvz = l.mixer.qkvz.as_ref().unwrap();
            let ba = l.mixer.beta_alpha.as_ref().unwrap();
            if qkvz.ty.uses_q8_act() || ba.ty.uses_q8_act() {
                self.kernels
                    .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (flat.len() / 32) as u32)
                    .map_err(be)?;
            }
            // qkvz -> by and beta_alpha -> ba_batch stay on the device; the loop reads sub-ranges.
            self.gpu_mm_launch(qkvz, n, &self.by)?;
            self.gpu_mm_launch(ba, n, &self.ba_batch)?;
        }
        if n >= 256 && snap.is_none() && dim == 128 && gdn_chunk_enabled() {
            // Chunkwise WY solve for prefill (matches the Vulkan reference). Short chunks keep the
            // per-token path below so verify stays bit-identical to sequential decode.
            let g = self.layers[il]
                .mixer
                .gdn
                .as_ref()
                .ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
            self.hops
                .ssm_conv_silu_rows(
                    &self.stream,
                    &self.by,
                    &g.conv_w,
                    &g.conv,
                    &self.bx,
                    conv_ch as u32,
                    self.ssm_conv as u32,
                    n as u32,
                    q_rows as u32,
                    conv_ch as u32,
                )
                .map_err(be)?;
            let alpha = self.ba_batch.sub_buffer(vh * 4, (n * ba_rows - vh) * 4).map_err(be)?;
            self.hops
                .deltanet_chunk(
                    &self.stream,
                    &self.bx,
                    &alpha,
                    &self.ba_batch,
                    &g.dt_bias,
                    &g.a,
                    &g.ssm,
                    &self.attn_q,
                    kh as u32,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    n as u32,
                    ba_rows as u32,
                )
                .map_err(be)?;
            // The chunk kernel returns the raw recurrence output (with q/k norms folded in); the z-gated
            // RMS norm + Q8 still runs on it before `ssm_out`, exactly like the step branch below.
            let z = self.by.sub_buffer(conv_ch * 4, (n * q_rows - conv_ch) * 4).map_err(be)?;
            self.hops
                .gated_rms_norm_sig_q8_batch(
                    &self.stream,
                    &self.attn_q,
                    &g.norm_w,
                    &z,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    n as u32,
                    q_rows as u32,
                )
                .map_err(be)?;
        } else if n >= 16 {
            // Whole-chunk GDN for prefill: one launch per stage (the kernels walk the token batch in
            // order, updating the recurrent state). Short chunks keep the per-token path below so
            // verify stays bit-identical to sequential decode.
            let g = self.layers[il]
                .mixer
                .gdn
                .as_ref()
                .ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
            self.hops
                .ssm_conv_silu_rows(
                    &self.stream,
                    &self.by,
                    &g.conv_w,
                    &g.conv,
                    &self.bx,
                    conv_ch as u32,
                    self.ssm_conv as u32,
                    n as u32,
                    q_rows as u32,
                    conv_ch as u32,
                )
                .map_err(be)?;
            let alpha = self.ba_batch.sub_buffer(vh * 4, (n * ba_rows - vh) * 4).map_err(be)?;
            self.hops
                .deltanet_step_ab(
                    &self.stream,
                    &self.bx,
                    &alpha,
                    &self.ba_batch,
                    &g.dt_bias,
                    &g.a,
                    &g.ssm,
                    &self.attn_q,
                    kh as u32,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    n as u32,
                    ba_rows as u32,
                )
                .map_err(be)?;
            let z = self.by.sub_buffer(conv_ch * 4, (n * q_rows - conv_ch) * 4).map_err(be)?;
            self.hops
                .gated_rms_norm_sig_q8_batch(
                    &self.stream,
                    &self.attn_q,
                    &g.norm_w,
                    &z,
                    &self.bx,
                    &self.bxq,
                    &self.bxsc,
                    vh as u32,
                    dim as u32,
                    self.eps,
                    n as u32,
                    q_rows as u32,
                )
                .map_err(be)?;
        } else {
            for t in 0..n {
                let x_t = self.by.sub_buffer(t * q_rows * 4, conv_ch * 4).map_err(be)?;
                let z_t = self.by.sub_buffer(t * q_rows * 4 + conv_ch * 4, value_dim * 4).map_err(be)?;
                let alpha_t = self.ba_batch.sub_buffer(t * ba_rows * 4 + vh * 4, vh * 4).map_err(be)?;
                let beta_t = self.ba_batch.sub_buffer(t * ba_rows * 4, vh * 4).map_err(be)?;
                let normed_t = self.bx.sub_buffer(t * value_dim * 4, value_dim * 4).map_err(be)?;
                let xq_t = self.bxq.sub_buffer(t * value_dim, value_dim).map_err(be)?;
                let xsc_t = self.bxsc.sub_buffer(t * (value_dim / 32) * 16, (value_dim / 32) * 16).map_err(be)?;
                self.gdn_token_dev(il, &x_t, &z_t, &alpha_t, &beta_t, &normed_t, &xq_t, &xsc_t)?;
                if let Some((sc, ss)) = snap.as_mut() {
                    if t + 1 < n {
                        let g = self.layers[il]
                            .mixer
                            .gdn
                            .as_ref()
                            .ok_or_else(|| unsupported("qwen4exp: no GDN device state"))?;
                        match (self.ver_snap_conv[il].as_ref(), self.ver_snap_ssm[il].as_ref()) {
                            (Some(dc), Some(ds)) => {
                                // Stream-ordered D2D copy: no host sync, no PCIe traffic.
                                let cbytes = self.st.conv[il].len() * 4;
                                let sbytes = self.st.ssm[il].len() * 4;
                                dc.copy_from_at_async(t * cbytes, &g.conv, 0, cbytes, &self.stream).map_err(be)?;
                                ds.copy_from_at_async(t * sbytes, &g.ssm, 0, sbytes, &self.stream).map_err(be)?;
                            }
                            _ => {
                                self.sync()?;
                                let mut c = vec![0f32; self.st.conv[il].len()];
                                g.conv.download(bytemuck::cast_slice_mut(&mut c)).map_err(be)?;
                                let mut s = vec![0f32; self.st.ssm[il].len()];
                                g.ssm.download(bytemuck::cast_slice_mut(&mut s)).map_err(be)?;
                                sc.push(c);
                                ss.push(s);
                            }
                        }
                    }
                }
            }
        }
        {
            let l = &self.layers[il];
            self.gpu_mm_launch(l.mixer.ssm_out.as_ref().unwrap(), n, &self.by)?;
        }
        self.sync()?;
        let mut o = vec![0f32; n * out_rows];
        self.by.download(bytemuck::cast_slice_mut(&mut o)).map_err(be)?;
        Ok((0..n).map(|t| o[t * out_rows..(t + 1) * out_rows].to_vec()).collect())
    }

    fn full_attn_batch(&mut self, il: usize, xs: &[Vec<f32>], pos0: usize) -> Result<Vec<Vec<f32>>, EngineError> {
        let _p = phase::begin(phase::ATTN);
        let n = xs.len();
        // Verify chunks run the single-token function per token, so their kernel sequence (and rounding)
        // is identical to sequential decode by construction. Prefill keeps the batched path below.
        if n < 8 {
            let mut out = Vec::with_capacity(n);
            for t in 0..n {
                out.push(self.full_attn(il, &xs[t], pos0 + t)?);
            }
            return Ok(out);
        }
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        let flat: Vec<f32> = xs.iter().flat_map(|r| r.iter().copied()).collect();
        let (kpool, idim, nih, top_pool) = (self.kpool, self.idx_dim, self.idx_heads, self.idx_top_k / self.kpool.max(1));
        let has_idx = {
            let l = &self.layers[il];
            l.mixer.idx_q.is_some() && l.mixer.idx_k.is_some()
        };
        // Stage 3E: rebuild the host KV mirror and indexer caches from the device prefix when a host
        // chunk starts after a device-resident prefill/decode segment.
        self.restore_host_prefix(il, pos0)?;
        let idx_fresh = !has_idx || (self.st.idx_k[il].len() == pos0 * idim && self.st.idx_p[il].len() == (pos0 / kpool.max(1)) * idim);
        let mut sels: Vec<Option<Vec<usize>>> = vec![None; n];
        if has_idx && idx_fresh {
            let (kraw, qraw, kn) = {
                let l = &self.layers[il];
                (
                    self.gpu_mm_download(l.mixer.idx_k.as_ref().unwrap(), &flat, n)?,
                    self.gpu_mm_download(l.mixer.idx_q.as_ref().unwrap(), &flat, n)?,
                    l.mixer.idx_k_norm.clone().unwrap(),
                )
            };
            let qn = self.layers[il].mixer.idx_q_norm.clone().unwrap();
            for t in 0..n {
                let pos = pos0 + t;
                let k_raw = &kraw[t * idim..(t + 1) * idim];
                self.st.idx_k[il].truncate(pos * idim);
                self.st.idx_k[il].extend_from_slice(k_raw);
                self.st.idx_p[il].truncate((pos / kpool) * idim);
                let nv = (pos + 1) / kpool;
                if (pos + 1).is_multiple_of(kpool) {
                    let b = nv - 1;
                    let mut pooled = vec![0f32; idim];
                    for m in 0..kpool {
                        let row = &self.st.idx_k[il][(b * kpool + m) * idim..(b * kpool + m + 1) * idim];
                        for d in 0..idim {
                            pooled[d] += row[d] / kpool as f32;
                        }
                    }
                    let mut normed = vec![0f32; idim];
                    ops::rms_norm(&pooled, &kn, &mut normed, self.eps);
                    let first = self.st.rope_pos[b * kpool];
                    self.rope_at(&mut normed, 1, idim, first);
                    self.st.idx_p[il].extend_from_slice(&normed);
                }
                let mut q = qraw[t * nih * idim..(t + 1) * nih * idim].to_vec();
                ops::rms_norm_heads(&mut q, &qn, nih, idim, self.eps);
                let own = self.st.rope_pos[pos];
                self.rope_at(&mut q, nih, idim, own);
                if nv <= top_pool || std::env::var_os("OCAK_QWEN4_DENSE").is_some() {
                    sels[t] = None;
                    continue;
                }
                let wscale = 1.0 / (idim as f32).sqrt();
                let pools = &self.st.idx_p[il];
                let mut score: Vec<(f32, usize)> = (0..nv)
                    .map(|b| {
                        let kp = &pools[b * idim..(b + 1) * idim];
                        let mut s = 0f32;
                        for h in 0..nih {
                            let qh = &q[h * idim..(h + 1) * idim];
                            s += qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wscale;
                        }
                        (s, b)
                    })
                    .collect();
                score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                score.truncate(top_pool);
                let mut blocks: Vec<usize> = score.iter().map(|&(_, b)| b).collect();
                blocks.sort_unstable();
                let mut ts: Vec<usize> = blocks.iter().flat_map(|&b| b * kpool..(b + 1) * kpool).collect();
                let n_tail = (pos + 1) % kpool;
                ts.extend(pos + 1 - n_tail..=pos);
                if n_tail == 0 {
                    ts.sort_unstable();
                }
                sels[t] = Some(ts);
            }
        }
        self.idx_push_dev(il, pos0, n)?;
        // Dense prefill on the device: Q/K/V stay in VRAM (split -> per-head norm -> RoPE -> batched KV
        // append -> one Split-K launch -> gate -> o_proj), one download per layer. The host path below
        // remains for sparse selections, M-RoPE positions and sequences past the device KV cache.
        let text_rope = {
            let t = self.st.rope_pos[pos0];
            t[0] == t[1] && t[1] == t[2]
        };
        if sels.iter().all(|s| s.is_none()) && text_rope && pos0 + n <= self.kv_cap {
            if let Some(ad) = self.kv_dev[il].as_ref() {
                self.pos_meta.upload(bytemuck::cast_slice(&[0u32, pos0 as u32, 0u32])).map_err(be)?;
                let l = &self.layers[il];
                let (q_rows, k_rows, o_rows) = (
                    l.mixer.q.as_ref().unwrap().m as usize,
                    l.mixer.k.as_ref().unwrap().m as usize,
                    l.mixer.o.as_ref().unwrap().m as usize,
                );
                let _ = q_rows;
                self.bx.upload(bytemuck::cast_slice(&flat)).map_err(be)?;
                if l.mixer.q.as_ref().unwrap().ty.uses_q8_act()
                    || l.mixer.k.as_ref().unwrap().ty.uses_q8_act()
                    || l.mixer.v.as_ref().unwrap().ty.uses_q8_act()
                {
                    self.kernels
                        .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (flat.len() / 32) as u32)
                        .map_err(be)?;
                }
                self.gpu_mm_launch(l.mixer.q.as_ref().unwrap(), n, &self.by)?;
                let kb = self.attn_kv.sub_buffer(0, n * k_rows * 4).map_err(be)?;
                let vb = self.attn_kv.sub_buffer(n * k_rows * 4, n * k_rows * 4).map_err(be)?;
                self.gpu_mm_launch(l.mixer.k.as_ref().unwrap(), n, &kb)?;
                self.gpu_mm_launch(l.mixer.v.as_ref().unwrap(), n, &vb)?;
                self.hops
                    .split_qg(&self.stream, &self.by, &self.attn_q, &self.attn_g, nh as u32, hd as u32, n as u32)
                    .map_err(be)?;
                let moe = self
                    .moe_ops
                    .as_ref()
                    .ok_or_else(|| unsupported("qwen4exp: res_dev needs the MoE kernels"))?;
                moe.rms_norm_strided(
                    &self.stream,
                    &self.attn_q,
                    0,
                    hd as u32,
                    &ad.q_norm,
                    &self.attn_q,
                    0,
                    hd as u32,
                    hd as u32,
                    (n * nh) as u32,
                    self.eps,
                )
                .map_err(be)?;
                moe.rms_norm_strided(
                    &self.stream,
                    &kb,
                    0,
                    hd as u32,
                    &ad.k_norm,
                    &kb,
                    0,
                    hd as u32,
                    hd as u32,
                    (n * nkv) as u32,
                    self.eps,
                )
                .map_err(be)?;
                self.ops
                    .rope(
                        &self.stream,
                        &self.attn_q,
                        nh as u32,
                        hd as u32,
                        self.n_rot as u32,
                        pos0 as u32,
                        self.rope_base,
                        1,
                        n as u32,
                    )
                    .map_err(be)?;
                self.ops
                    .rope(
                        &self.stream,
                        &kb,
                        nkv as u32,
                        hd as u32,
                        self.n_rot as u32,
                        pos0 as u32,
                        self.rope_base,
                        1,
                        n as u32,
                    )
                    .map_err(be)?;
                self.kv_store_dev(ad, &kb, &vb, (nkv * hd) as u32, n as u32)?;
                self.qwen4_attn_dev(ad, Some(&self.pos_meta), pos0 as u32, n as u32)?;
                self.hops
                    .mul_sigmoid(&self.stream, &self.attn_o, &self.attn_g, (n * nh * hd) as u32)
                    .map_err(be)?;
                let o_w = l.mixer.o.as_ref().unwrap();
                if o_w.ty.uses_q8_act() {
                    self.kernels
                        .quant_q8(&self.stream, &self.attn_o, &self.bxq, &self.bxsc, (n * nh * hd / 32) as u32)
                        .map_err(be)?;
                }
                self.gpu_mm_launch_from_x(o_w, n, &self.attn_o, &self.by)?;
                self.sync()?;
                let mut o = vec![0f32; n * o_rows];
                self.by.download(bytemuck::cast_slice_mut(&mut o)).map_err(be)?;
                return Ok((0..n).map(|t| o[t * o_rows..(t + 1) * o_rows].to_vec()).collect());
            }
        }
        let (qfull, kc_all, vc_all, q_rows, k_rows, v_rows, o_rows, q_norm, k_norm) = {
            let l = &self.layers[il];
            (
                self.gpu_mm_download(l.mixer.q.as_ref().unwrap(), &flat, n)?,
                self.gpu_mm_download(l.mixer.k.as_ref().unwrap(), &flat, n)?,
                self.gpu_mm_download(l.mixer.v.as_ref().unwrap(), &flat, n)?,
                l.mixer.q.as_ref().unwrap().m as usize,
                l.mixer.k.as_ref().unwrap().m as usize,
                l.mixer.v.as_ref().unwrap().m as usize,
                l.mixer.o.as_ref().unwrap().m as usize,
                l.mixer.q_norm_host.clone().unwrap(),
                l.mixer.k_norm_host.clone().unwrap(),
            )
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut att_flat = vec![0f32; n * nh * hd];
        for t in 0..n {
            let pos = pos0 + t;
            let mut qh = vec![0f32; nh * hd];
            let mut gate = vec![0f32; nh * hd];
            let qrow = &qfull[t * q_rows..(t + 1) * q_rows];
            for h in 0..nh {
                qh[h * hd..(h + 1) * hd].copy_from_slice(&qrow[h * 2 * hd..h * 2 * hd + hd]);
                gate[h * hd..(h + 1) * hd].copy_from_slice(&qrow[h * 2 * hd + hd..(h + 1) * 2 * hd]);
            }
            let mut kc = kc_all[t * k_rows..(t + 1) * k_rows].to_vec();
            let vc = &vc_all[t * v_rows..(t + 1) * v_rows];
            ops::rms_norm_heads(&mut qh, &q_norm, nh, hd, self.eps);
            ops::rms_norm_heads(&mut kc, &k_norm, nkv, hd, self.eps);
            let triple = self.st.rope_pos[pos];
            self.rope_at(&mut qh, nh, hd, triple);
            self.rope_at(&mut kc, nkv, hd, triple);
            self.st.kv_k[il].truncate(pos * nkv * hd);
            self.st.kv_v[il].truncate(pos * nkv * hd);
            self.st.kv_k[il].extend_from_slice(&kc);
            self.st.kv_v[il].extend_from_slice(vc);
            let ts: Vec<usize> = sels[t].clone().unwrap_or_else(|| (0..=pos).collect());
            let n_t = ts.len();
            let (ck, cv) = (&self.st.kv_k[il], &self.st.kv_v[il]);
            let mut att = vec![0f32; nh * hd];
            let mut sc = vec![0f32; n_t];
            for h in 0..nh {
                let kvh = h / group;
                let qv = &qh[h * hd..(h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for (i, &tk) in ts.iter().enumerate() {
                    let kv = &ck[(tk * nkv + kvh) * hd..(tk * nkv + kvh + 1) * hd];
                    let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    sc[i] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0f32;
                for v in sc.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                let out = &mut att[h * hd..(h + 1) * hd];
                for (i, &tk) in ts.iter().enumerate() {
                    let w = sc[i] / sum;
                    let vv = &cv[(tk * nkv + kvh) * hd..(tk * nkv + kvh + 1) * hd];
                    for d in 0..hd {
                        out[d] += w * vv[d];
                    }
                }
            }
            ops::mul_sigmoid_inplace(&mut att, &gate);
            att_flat[t * nh * hd..(t + 1) * nh * hd].copy_from_slice(&att);
        }
        let out = {
            let l = &self.layers[il];
            self.gpu_mm_download(l.mixer.o.as_ref().unwrap(), &att_flat, n)?
        };
        Ok((0..n).map(|t| out[t * o_rows..(t + 1) * o_rows].to_vec()).collect())
    }

    fn routed_experts_batch(&self, il: usize, xs: &[f32], logits: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
        let (ne, nu, e) = (self.n_expert, self.n_used, self.n_embd);
        let mut wts = vec![0f32; n * nu];
        let mut ids = vec![0u32; n * nu];
        let mut lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for t in 0..n {
            let lg = &logits[t * ne..(t + 1) * ne];
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = lg.iter().map(|l| (l - mx).exp()).collect();
            let sum: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= sum;
            }
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            idx.truncate(nu);
            let wsum: f32 = idx.iter().map(|&x| probs[x]).sum();
            for (slot, &ex) in idx.iter().enumerate() {
                wts[t * nu + slot] = probs[ex] / wsum;
                ids[t * nu + slot] = ex as u32;
                lists[ex].push((t, slot));
            }
        }
        let f = &self.layers[il].ffn;
        if let (Some(moe), Some(sc), Some(gb), Some(ub), Some(db)) = (
            self.moe_ops.as_ref(),
            self.ex.as_ref(),
            f.gate_exps_gpu.as_ref(),
            f.up_exps_gpu.as_ref(),
            f.down_exps_gpu.as_ref(),
        ) {
            return self.routed_experts_batch_gpu(moe, sc, f, gb, ub, db, xs, &ids, &wts, n, false);
        }
        let (rows_gu, rows_d) = (f.gate_exps.info.ne[1] as usize, f.down_exps.info.ne[1] as usize);
        let (k_gu, k_d) = (f.gate_exps.info.ne[0] as usize, f.down_exps.info.ne[0] as usize);
        let (ty_g, ty_u, ty_d) = (f.gate_exps.info.ty, f.up_exps.info.ty, f.down_exps.info.ty);
        let (rb_gu, rb_d) = (ty_g.row_bytes(k_gu).unwrap_or(0), ty_d.row_bytes(k_d).unwrap_or(0));
        let (gate_all, up_all, down_all) = (
            self.g.tensor_data(&f.gate_exps.info),
            self.g.tensor_data(&f.up_exps.info),
            self.g.tensor_data(&f.down_exps.info),
        );
        let _p = phase::begin(phase::EXPERTS_CPU);
        let done: Vec<(usize, Vec<f32>)> = lists
            .par_iter()
            .enumerate()
            .filter(|(_, list)| !list.is_empty())
            .map(|(ex, list)| {
                let cnt = list.len();
                let mut x = vec![0f32; cnt * k_gu];
                for (i, &(t, _)) in list.iter().enumerate() {
                    x[i * k_gu..(i + 1) * k_gu].copy_from_slice(&xs[t * k_gu..(t + 1) * k_gu]);
                }
                let mut g = vec![0f32; cnt * rows_gu];
                let mut u = vec![0f32; cnt * rows_gu];
                gemv::gemm_serial(
                    ty_g,
                    &gate_all[ex * rows_gu * rb_gu..(ex + 1) * rows_gu * rb_gu],
                    &x,
                    &mut g,
                    k_gu,
                    rows_gu,
                    cnt,
                );
                gemv::gemm_serial(
                    ty_u,
                    &up_all[ex * rows_gu * rb_gu..(ex + 1) * rows_gu * rb_gu],
                    &x,
                    &mut u,
                    k_gu,
                    rows_gu,
                    cnt,
                );
                let mut mid = vec![0f32; cnt * rows_gu];
                for i in 0..cnt {
                    let r = i * rows_gu..(i + 1) * rows_gu;
                    ops::swiglu(&g[r.clone()], &u[r.clone()], &mut mid[r]);
                }
                let mut d = vec![0f32; cnt * rows_d];
                gemv::gemm_serial(
                    ty_d,
                    &down_all[ex * rows_d * rb_d..(ex + 1) * rows_d * rb_d],
                    &mid,
                    &mut d,
                    k_d,
                    rows_d,
                    cnt,
                );
                (ex, d)
            })
            .collect();
        let mut slot_out = vec![0f32; n * nu * e];
        for (ex, d) in &done {
            for (i, &(t, slot)) in lists[*ex].iter().enumerate() {
                let w = wts[t * nu + slot];
                let dst = (t * nu + slot) * e;
                for (o, v) in slot_out[dst..dst + e].iter_mut().zip(&d[i * rows_d..i * rows_d + e]) {
                    *o = v * w;
                }
            }
        }
        let mut out = vec![0f32; n * e];
        for t in 0..n {
            let o = &mut out[t * e..(t + 1) * e];
            for slot in 0..nu {
                let so = &slot_out[(t * nu + slot) * e..(t * nu + slot + 1) * e];
                for (ov, v) in o.iter_mut().zip(so) {
                    *ov += v;
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_experts_batch_gpu_launch(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        xs: &[f32],
        ids: &[u32],
        wts: &[f32],
        n: usize,
        preloaded: bool,
    ) -> Result<(), EngineError> {
        let _p = phase::begin(phase::EXPERTS_GPU);
        if n == 0 || n > self.batch_max {
            return Err(EngineError::Backend(format!("qwen4exp: expert batch {n} out of range")));
        }
        let (e, ne, nu) = (self.n_embd, self.n_expert, self.n_used);
        let gate_m = &f.gate_exps;
        if n < 8 {
            // Keep short batches (verify chunks) on the decode kernels so their logits match single-token steps.
            let k = gate_m.info.ne[0] as usize;
            if preloaded {
                // VRAM-resident layers need no cache resolve/fill: batch the gate/up outputs, one
                // SwiGLU+Q8 over all token-expert rows and one routed `add_scaled_id`.
                if f.cache.is_none() && self.routed_experts_vram_batch_preloaded(moe, sc, f, gb, ub, db, n)? {
                    return Ok(());
                }
                // The batch's Q8 activation is in bxq/bxsc; run each token's routed experts on the same
                // stream with no sync so the whole batch can be captured in one graph.
                let xq_bytes = k;
                let xsc_bytes = (k / 32) * 16;
                for t in 0..n {
                    let xq_t = self.bxq.sub_buffer(t * xq_bytes, xq_bytes).map_err(be)?;
                    let xsc_t = self.bxsc.sub_buffer(t * xsc_bytes, xsc_bytes).map_err(be)?;
                    self.routed_experts_gpu_launch_at(
                        moe,
                        sc,
                        f,
                        gb,
                        ub,
                        db,
                        &[],
                        &[],
                        true,
                        None,
                        &self.bx,
                        (t * e) as u32,
                        &xq_t,
                        &xsc_t,
                        (t * nu) as u32,
                        (t * e) as u32,
                    )?;
                }
                return Ok(());
            }
            // Host-routed short batches: run each token's decode FFN and gather the routed sums.
            let mut out = vec![0f32; n * e];
            for t in 0..n {
                let idx: Vec<usize> = ids[t * nu..(t + 1) * nu].iter().map(|&v| v as usize).collect();
                let o = self.routed_experts_gpu(
                    moe,
                    sc,
                    f,
                    gb,
                    ub,
                    db,
                    &idx,
                    &wts[t * nu..(t + 1) * nu],
                    &xs[t * k..(t + 1) * k],
                    false,
                )?;
                out[t * e..(t + 1) * e].copy_from_slice(&o);
            }
            // Leave the routed sums where the fused shared-expert tail expects them.
            sc.out.upload(bytemuck::cast_slice(&out)).map_err(be)?;
            return Ok(());
        }
        let up_m = &f.up_exps;
        let down_m = &f.down_exps;
        let (k_gu, rows_gu) = (gate_m.info.ne[0] as u32, gate_m.info.ne[1] as u32);
        let (k_d, rows_d) = (down_m.info.ne[0] as u32, down_m.info.ne[1] as u32);
        let (ty_g, ty_u, ty_d) = (hip_wtype(gate_m.info.ty)?, hip_wtype(up_m.info.ty)?, hip_wtype(down_m.info.ty)?);
        let (g_slice, u_slice, d_slice) = (
            ty_g.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_u.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_d.row_bytes(k_d) as u64 * rows_d as u64,
        );
        let total_slots = (n * nu) as u32;
        if !preloaded {
            sc.ids.upload(bytemuck::cast_slice(ids)).map_err(be)?;
            sc.wts.upload(bytemuck::cast_slice(wts)).map_err(be)?;
            self.bx.upload(bytemuck::cast_slice(xs)).map_err(be)?;
            if ex_q8_type(ty_g) || ex_q8_type(ty_u) {
                self.kernels
                    .quant_q8(&self.stream, &self.bx, &sc.qbuf, &sc.qsc, (n * k_gu as usize / 32) as u32)
                    .map_err(be)?;
            }
        }
        // The Q8 activation of a device-routed batch is already in bxq/bxsc (quantized once for the router).
        let (xq, xsc) = if preloaded { (&self.bxq, &self.bxsc) } else { (&sc.qbuf, &sc.qsc) };
        moe.moe_group(&self.stream, &sc.ids, &sc.list, total_slots, ne as u32, n as u32)
            .map_err(be)?;
        let mut done = false;
        if ex_q8_type(ty_g) {
            done = moe
                .qmm_grouped_q8(
                    &self.stream,
                    ty_g,
                    gb,
                    xq,
                    xsc,
                    &self.iq_tbl,
                    g_slice,
                    nu as u32,
                    &sc.gate,
                    0,
                    k_gu,
                    rows_gu,
                    ne as u32,
                    Some(&sc.list),
                    n as u32,
                )
                .map_err(be)?;
        }
        if !done {
            audit::note_dispatch(format!("{ty_g:?}: qmm_grouped_q8 unavailable -> qmm_grouped"));
            moe.qmm_grouped(
                &self.stream,
                ty_g,
                gb,
                &self.iq_tbl,
                g_slice,
                &self.bx,
                0,
                k_gu,
                nu as u32,
                &sc.gate,
                0,
                k_gu,
                rows_gu,
                ne as u32,
                Some(&sc.list),
                n as u32,
            )
            .map_err(be)?;
        }
        let mut done = false;
        if ex_q8_type(ty_u) {
            done = moe
                .qmm_grouped_q8(
                    &self.stream,
                    ty_u,
                    ub,
                    xq,
                    xsc,
                    &self.iq_tbl,
                    u_slice,
                    nu as u32,
                    &sc.up,
                    0,
                    k_gu,
                    rows_gu,
                    ne as u32,
                    Some(&sc.list),
                    n as u32,
                )
                .map_err(be)?;
        }
        if !done {
            moe.qmm_grouped(
                &self.stream,
                ty_u,
                ub,
                &self.iq_tbl,
                u_slice,
                &self.bx,
                0,
                k_gu,
                nu as u32,
                &sc.up,
                0,
                k_gu,
                rows_gu,
                ne as u32,
                Some(&sc.list),
                n as u32,
            )
            .map_err(be)?;
        }
        let mut done = false;
        if ex_q8_type(ty_d) {
            self.ops
                .swiglu_q8(&self.stream, &sc.gate, &sc.up, &sc.act, &sc.qbuf, &sc.qsc, total_slots * rows_gu)
                .map_err(be)?;
            done = moe
                .qmm_grouped_q8(
                    &self.stream,
                    ty_d,
                    db,
                    &sc.qbuf,
                    &sc.qsc,
                    &self.iq_tbl,
                    d_slice,
                    1,
                    &sc.down,
                    0,
                    k_d,
                    rows_d,
                    ne as u32,
                    Some(&sc.list),
                    n as u32,
                )
                .map_err(be)?;
        }
        if !ex_q8_type(ty_d) {
            self.ops
                .swiglu(&self.stream, &sc.gate, &sc.up, &sc.act, total_slots * rows_gu)
                .map_err(be)?;
        }
        if !done {
            if ex_q8_type(ty_d) {
                audit::note_dispatch(format!("{ty_d:?}: qmm_grouped_q8 unavailable -> qmm_grouped"));
            }
            moe.qmm_grouped(
                &self.stream,
                ty_d,
                db,
                &self.iq_tbl,
                d_slice,
                &sc.act,
                0,
                k_d,
                1,
                &sc.down,
                0,
                k_d,
                rows_d,
                ne as u32,
                Some(&sc.list),
                n as u32,
            )
            .map_err(be)?;
        }
        moe.add_scaled_id(
            &self.stream,
            &sc.out,
            0,
            &sc.down,
            0,
            &sc.wts,
            e as u32,
            0,
            nu as u32,
            true,
            n as u32,
        )
        .map_err(be)?;
        Ok(())
    }

    /// Short preloaded batch for a VRAM-resident routed-expert layer (no cache): per-token gate/up
    /// matvecs into `(t * n_used + e)` scratch rows, one SwiGLU+Q8 over all rows, per-token down
    /// matvecs and one batch `add_scaled_id`. Returns false if a weight type has no Q8 path.
    #[allow(clippy::too_many_arguments)]
    fn routed_experts_vram_batch_preloaded(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        batch: usize,
    ) -> Result<bool, EngineError> {
        let gate_m = &f.gate_exps;
        let up_m = &f.up_exps;
        let down_m = &f.down_exps;
        let (k_gu, rows_gu) = (gate_m.info.ne[0] as u32, gate_m.info.ne[1] as u32);
        let (k_d, rows_d) = (down_m.info.ne[0] as u32, down_m.info.ne[1] as u32);
        let (Ok(ty_g), Ok(ty_u), Ok(ty_d)) = (hip_wtype(gate_m.info.ty), hip_wtype(up_m.info.ty), hip_wtype(down_m.info.ty)) else {
            return Ok(false);
        };
        if !ex_q8_type(ty_g) || !ex_q8_type(ty_u) || !ex_q8_type(ty_d) {
            return Ok(false);
        }
        let (g_slice, u_slice, d_slice) = (
            ty_g.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_u.row_bytes(k_gu) as u64 * rows_gu as u64,
            ty_d.row_bytes(k_d) as u64 * rows_d as u64,
        );
        let count = self.n_used as u32;
        let total_ids = batch as u32 * count;
        // One launch per matrix over all (token, expert) slots: gate/up share each token's
        // activation row (slot_group = n_used), down reads one row per slot.
        for (ty, w, y, slice) in [(ty_g, gb, &sc.gate, g_slice), (ty_u, ub, &sc.up, u_slice)] {
            if !moe
                .qmv_id_q8_batch_grouped(
                    &self.stream,
                    ty,
                    w,
                    &self.bxq,
                    &self.bxsc,
                    &self.iq_tbl,
                    &sc.ids,
                    0,
                    total_ids,
                    y,
                    0,
                    k_gu,
                    rows_gu,
                    slice,
                    k_gu / 32,
                    count,
                )
                .map_err(be)?
            {
                return Err(EngineError::Backend(format!(
                    "qwen4exp: qmv_id_q8_batch_grouped unavailable for {ty:?}"
                )));
            }
        }
        self.ops
            .swiglu_q8(&self.stream, &sc.gate, &sc.up, &sc.act, &sc.qbuf, &sc.qsc, total_ids * rows_gu)
            .map_err(be)?;
        if !moe
            .qmv_id_q8_batch_grouped(
                &self.stream,
                ty_d,
                db,
                &sc.qbuf,
                &sc.qsc,
                &self.iq_tbl,
                &sc.ids,
                0,
                total_ids,
                &sc.down,
                0,
                k_d,
                rows_d,
                d_slice,
                k_d / 32,
                1,
            )
            .map_err(be)?
        {
            return Err(EngineError::Backend(format!(
                "qwen4exp: qmv_id_q8_batch_grouped unavailable for {ty_d:?}"
            )));
        }
        moe.add_scaled_id(
            &self.stream,
            &sc.out,
            0,
            &sc.down,
            0,
            &sc.wts,
            self.n_embd as u32,
            0,
            count,
            true,
            batch as u32,
        )
        .map_err(be)?;
        Ok(true)
    }

    /// `routed_experts_batch_gpu_launch` + the sync and download of the summed expert output.
    #[allow(clippy::too_many_arguments)]
    fn routed_experts_batch_gpu(
        &self,
        moe: &HipMoeOps,
        sc: &HipExScratch,
        f: &HipFfn,
        gb: &HipBuffer,
        ub: &HipBuffer,
        db: &HipBuffer,
        xs: &[f32],
        ids: &[u32],
        wts: &[f32],
        n: usize,
        preloaded: bool,
    ) -> Result<Vec<f32>, EngineError> {
        self.routed_experts_batch_gpu_launch(moe, sc, f, gb, ub, db, xs, ids, wts, n, preloaded)?;
        self.sync()?;
        let mut out = vec![0f32; n * self.n_embd];
        sc.out.download(bytemuck::cast_slice_mut(&mut out)).map_err(be)?;
        Ok(out)
    }

    fn ffn_batch(&mut self, il: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngineError> {
        let _p = phase::begin(phase::FFN);
        let n = xs.len();
        let flat: Vec<f32> = xs.iter().flat_map(|r| r.iter().copied()).collect();
        let ne = self.n_expert;
        let gpu_experts = self.moe_ops.is_some()
            && self.ex.is_some()
            && self.layers[il].ffn.gate_exps_gpu.is_some()
            && self.layers[il].ffn.up_exps_gpu.is_some()
            && self.layers[il].ffn.down_exps_gpu.is_some();
        if gpu_experts {
            // Router, top-k and the shared gate/up all read one activation upload; no router download.
            let (moe, sc) = (self.moe_ops.as_ref().unwrap(), self.ex.as_ref().unwrap());
            let router = self.layers[il].ffn.router.as_ref().unwrap();
            self.bx.upload(bytemuck::cast_slice(&flat)).map_err(be)?;
            if router.ty.uses_q8_act() || self.layers[il].ffn.gate_sh.ty.uses_q8_act() || self.layers[il].ffn.up_sh.ty.uses_q8_act() {
                self.kernels
                    .quant_q8(&self.stream, &self.bx, &self.bxq, &self.bxsc, (flat.len() / 32) as u32)
                    .map_err(be)?;
            }
            self.gpu_mm_launch(router, n, &self.by)?;
            moe.moe_topk_softmax(
                &self.stream,
                &self.by,
                &sc.ids,
                &sc.wts,
                ne as u32,
                self.n_used as u32,
                1.0,
                None,
                n as u32,
            )
            .map_err(be)?;
            let n_ff = self.n_ff_sh;
            let gs_buf = self.by.sub_buffer(0, n * n_ff * 4).map_err(be)?;
            let us_buf = self.by.sub_buffer(n * n_ff * 4, n * n_ff * 4).map_err(be)?;
            self.gpu_mm_launch(&self.layers[il].ffn.gate_sh, n, &gs_buf)?;
            self.gpu_mm_launch(&self.layers[il].ffn.up_sh, n, &us_buf)?;
            self.routed_experts_batch_gpu_launch(
                moe,
                sc,
                &self.layers[il].ffn,
                self.layers[il].ffn.gate_exps_gpu.as_ref().unwrap(),
                self.layers[il].ffn.up_exps_gpu.as_ref().unwrap(),
                self.layers[il].ffn.down_exps_gpu.as_ref().unwrap(),
                &flat,
                &[],
                &[],
                n,
                true,
            )?;
            // Shared experts continue on the same stream: SwiGLU+Q8, down, then the per-row sigmoid
            // gate combine with the routed sums (same kernel and operand order as single-token decode).
            self.ops
                .swiglu_q8(&self.stream, &gs_buf, &us_buf, &self.bx, &self.bxq, &self.bxsc, (n * n_ff) as u32)
                .map_err(be)?;
            self.gpu_mm_launch(&self.layers[il].ffn.down_sh, n, &self.by)?;
            let gate_inp = self.layers[il].ffn.gate_sh_inp.clone();
            for t in 0..n {
                let sg = sigmoid(xs[t].iter().zip(&gate_inp).map(|(a, b)| a * b).sum::<f32>());
                moe.add_scaled(
                    &self.stream,
                    &sc.out,
                    (t * self.n_embd) as u32,
                    &self.by,
                    (t * self.n_embd) as u32,
                    self.n_embd as u32,
                    sg,
                )
                .map_err(be)?;
            }
            self.sync()?;
            let mut o = vec![0f32; n * self.n_embd];
            sc.out.download(bytemuck::cast_slice_mut(&mut o)).map_err(be)?;
            return Ok((0..n).map(|t| o[t * self.n_embd..(t + 1) * self.n_embd].to_vec()).collect());
        }
        let logits = {
            let l = &self.layers[il];
            self.gpu_mm_download(l.ffn.router.as_ref().unwrap(), &flat, n)?
        };
        let routed = self.routed_experts_batch(il, &flat, &logits, n)?;
        let (gs, us) = {
            let l = &self.layers[il];
            (
                self.gpu_mm_download(&l.ffn.gate_sh, &flat, n)?,
                self.gpu_mm_download(&l.ffn.up_sh, &flat, n)?,
            )
        };
        let (gate_inp, n_ff_sh) = (self.layers[il].ffn.gate_sh_inp.clone(), self.n_ff_sh);
        let mut mids = vec![0f32; n * n_ff_sh];
        for t in 0..n {
            ops::swiglu(
                &gs[t * n_ff_sh..(t + 1) * n_ff_sh],
                &us[t * n_ff_sh..(t + 1) * n_ff_sh],
                &mut mids[t * n_ff_sh..(t + 1) * n_ff_sh],
            );
        }
        let sh = {
            let l = &self.layers[il];
            self.gpu_mm_download(&l.ffn.down_sh, &mids, n)?
        };
        let e = self.n_embd;
        let mut out = Vec::with_capacity(n);
        for t in 0..n {
            let sg = sigmoid(xs[t].iter().zip(&gate_inp).map(|(a, b)| a * b).sum::<f32>());
            let mut row = vec![0f32; e];
            for d in 0..e {
                row[d] = routed[t * e + d] + sh[t * e + d] * sg;
            }
            out.push(row);
        }
        let _ = ne;
        Ok(out)
    }

    /// True when a text prefill chunk can run entirely on the device batch pipeline: routed experts and
    /// the MoE kernels are resident, all layer weights/state needed by the path are on device, the chunk
    /// is long enough for the grouped-expert kernels (n >= 8) and fits the device KV cache, RoPE is plain
    /// text positions, the dense indexer covers the chunk, and the HC low-rank input widths are Q8-aligned.
    fn batch_dev_eligible(&self, n: usize, pos0: usize) -> bool {
        (8..=self.batch_max).contains(&n) && self.batch_dev_common_eligible(n, pos0)
    }

    /// Shared eligibility for the device batch pipeline (also used by the batched verify graph, whose
    /// chunks are 2..4 tokens and therefore run the per-token grouped-expert/GDN fallbacks).
    fn batch_dev_common_eligible(&self, n: usize, pos0: usize) -> bool {
        if !batch_dev_enabled() || !res_dev_enabled() || res_dev_host_mask() != 0 {
            return false;
        }
        if self.moe_ops.is_none() || self.ex.is_none() {
            return false;
        }
        if n == 0 || n > self.batch_max || self.hc == 0 || !self.n_embd.is_multiple_of(32) {
            return false;
        }
        if self.rope_delta != 0 || pos0 + n > self.kv_cap {
            return false;
        }
        for i in 0..n {
            let p = (pos0 + i) as i32;
            if self.st.rope_pos.get(pos0 + i).copied() != Some([p; 3]) {
                return false;
            }
        }
        let kpool = self.kpool.max(1);
        let top_pool = self.idx_top_k / kpool;
        let nv = (pos0 + n) / kpool;
        if !self.head.up.k.is_multiple_of(32) || self.head.down.is_none() {
            return false;
        }
        for (il, l) in self.layers.iter().enumerate() {
            let f = &l.ffn;
            if f.gate_exps_gpu.is_none()
                || f.up_exps_gpu.is_none()
                || f.down_exps_gpu.is_none()
                || f.gate_inp_dev.is_none()
                || f.router.is_none()
            {
                return false;
            }
            if l.ple_key.is_some()
                && (self.ple_hash.is_none()
                    || l.ple_key_dev.is_none()
                    || l.ple_value_dev.is_none()
                    || l.ple_norm_key_dev.is_none()
                    || l.ple_norm_query_dev.is_none()
                    || l.ple_norm_conv_dev.is_none()
                    || l.ple_conv_dev.is_none()
                    || l.ple_hist_dev.is_none())
            {
                return false;
            }
            if l.hc_attn.up.k % 32 != 0 || l.hc_ffn.up.k % 32 != 0 {
                return false;
            }
            if l.hc_attn.down_inject.is_none() || l.hc_ffn.down_inject.is_none() {
                return false;
            }
            if l.mixer.qkvz.is_some() {
                if l.mixer.gdn.is_none() || l.mixer.beta_alpha.is_none() || l.mixer.ssm_out.is_none() {
                    return false;
                }
                if !self.ssm_dim.is_multiple_of(32) {
                    return false;
                }
            } else {
                let Some(ad) = self.kv_dev.get(il).and_then(|k| k.as_ref()) else {
                    return false;
                };
                if l.mixer.q.is_none() || l.mixer.k.is_none() || l.mixer.v.is_none() || l.mixer.o.is_none() {
                    return false;
                }
                if l.mixer.idx_q.is_some() && l.mixer.idx_k.is_some() && nv > top_pool && ad.idx.is_none() {
                    return false;
                }
            }
        }
        true
    }

    /// Device-resident batched prefill: token/PLE embeddings and `pos_meta` are uploaded once after a
    /// sync, every layer runs on the stream with no host round-trip, and only the final residual rows
    /// and head hidden row are downloaded after one sync.
    fn run_batch_dev(
        &mut self,
        toks: &[u32],
        pos0: usize,
        want_logits: bool,
        collect_from: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let r = self.run_batch_dev_inner(toks, pos0, want_logits, collect_from);
        if r.is_err() {
            // Staging may have overwritten cached experts already: forget them.
            if let Some(s) = self.stage.as_ref() {
                let _ = s.copy_stream.synchronize();
                let _ = self.stream.synchronize();
                for &il in &s.gtt_layers {
                    if let Some(c) = &self.layers[il].ffn.cache {
                        c.state.zero().map_err(be)?;
                    }
                }
            }
        }
        r
    }

    fn run_batch_dev_inner(
        &mut self,
        toks: &[u32],
        pos0: usize,
        want_logits: bool,
        collect_from: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let n = toks.len();
        let n_e = self.n_embd;
        let hc = self.hc;
        let ch = hc * n_e;
        let mut res = vec![0f32; n * ch];
        for (t, &tok) in toks.iter().enumerate() {
            let emb = self.embed_row(tok);
            for s in 0..hc {
                res[t * ch + s * n_e..t * ch + (s + 1) * n_e].copy_from_slice(&emb);
            }
        }
        let ple_on = self.ple_hash.is_some() && self.layers.iter().any(|l| l.ple_key.is_some());
        let ple_embs: Option<Vec<Vec<f32>>> = if ple_on {
            Some(self.ple_embeddings_batch(&self.st.toks, pos0, n))
        } else {
            None
        };
        if ple_on {
            self.ple_sync_host_to_dev()?;
        }
        // Drain prior stream work before uploading to buffers queued kernels may still read.
        self.sync()?;
        self.pos_meta.upload(bytemuck::cast_slice(&[0u32, pos0 as u32, 0u32])).map_err(be)?;
        self.res_batch.upload(bytemuck::cast_slice(&res[..n * ch])).map_err(be)?;
        if let Some(pe) = &ple_embs {
            let flat: Vec<f32> = pe.iter().flat_map(|r| r.iter().copied()).collect();
            self.ple_emb_batch.upload(bytemuck::cast_slice(&flat[..n * n_e])).map_err(be)?;
        }
        // Stage 2B: kick off the double-buffered staging pipeline for this chunk. Both sets are free at
        // chunk start, so record both free events and fill the first two GTT layers on the copy stream;
        // later same-parity layers are prefetched from ffn_batch_dev as each set is released.
        let stage = self.stage.as_ref();
        let stage_active = stage.is_some() && n >= self.stage_min && !stage.unwrap().gtt_layers.is_empty();
        if stage_active {
            let s = stage.unwrap();
            s.free[0].record(&self.stream).map_err(be)?;
            s.free[1].record(&self.stream).map_err(be)?;
            self.stage_fill(s, 0)?;
            if s.gtt_layers.len() > 1 {
                self.stage_fill(s, 1)?;
            }
        }
        let mut pending_ffn = false;
        for il in 0..self.layers.len() {
            if self.layers[il].ple_key.is_some() {
                if pending_ffn {
                    self.ffn_epilogue_batch_dev(n)?;
                    pending_ffn = false;
                }
                self.ple_batch_dev(il, n, false)?;
            }
            let is_recr = self.layers[il].mixer.qkvz.is_some();
            if pending_ffn {
                self.hc_mix_batch_dev_after_ffn_epilogue(
                    &self.layers[il].hc_attn,
                    true,
                    &self.res_batch,
                    &self.cur_batch,
                    &self.hc_inject,
                    n,
                    true,
                    false,
                )?;
            } else {
                self.hc_mix_batch_dev(
                    &self.layers[il].hc_attn,
                    true,
                    &self.res_batch,
                    &self.cur_batch,
                    &self.hc_inject,
                    n,
                    true,
                    false,
                )?;
            }
            if is_recr {
                self.gdn_batch_dev(il, n, false)?;
            } else {
                self.attn_batch_dev(il, pos0, n, false)?;
            }
            self.hc_mix_batch_dev_after_combine(
                &self.layers[il].hc_ffn,
                true,
                &self.res_batch,
                &self.y_batch,
                &self.cur_batch,
                &self.hc_inject,
                n,
                true,
                false,
            )?;
            self.ffn_batch_dev(il, n, stage)?;
            pending_ffn = true;
        }
        // Stage 2B: drain the copy stream once per chunk, then invalidate each staged GTT layer's decode
        // cache (staging overwrote the shared-arena region its slots live in); zeroing the state resets the
        // hit/miss counters on the main stream so the next decode refills rather than reads stale slots.
        if stage_active {
            let s = stage.unwrap();
            s.copy_stream.synchronize().map_err(be)?;
            for &il in &s.gtt_layers {
                if let Some(c) = &self.layers[il].ffn.cache {
                    c.state.zero_async(&self.stream).map_err(be)?;
                }
            }
        }
        if ple_on {
            self.ple_dev_hist_dirty = false;
            self.ple_host_hist_dirty = true;
        }
        if pending_ffn {
            self.hc_mix_batch_dev_after_ffn_epilogue(
                &self.head,
                false,
                &self.res_batch,
                &self.cur_batch,
                &self.hc_inject,
                n,
                false,
                false,
            )?;
        } else {
            self.hc_mix_batch_dev(
                &self.head,
                false,
                &self.res_batch,
                &self.cur_batch,
                &self.hc_inject,
                n,
                false,
                false,
            )?;
        }
        self.sync()?;
        if self.h_last.len() != ch {
            self.h_last.resize(ch, 0.0);
        }
        self.res_batch
            .download_at((n - 1) * ch * 4, bytemuck::cast_slice_mut(&mut self.h_last))
            .map_err(be)?;
        let collected = match collect_from {
            Some(f) if f < n => {
                let rows = n - f;
                let mut flat = vec![0f32; rows * ch];
                self.res_batch
                    .download_at(f * ch * 4, bytemuck::cast_slice_mut(&mut flat))
                    .map_err(be)?;
                flat.chunks_exact(ch).map(|r| r.to_vec()).collect()
            }
            _ => Vec::new(),
        };
        self.cur_batch
            .download_at((n - 1) * n_e * 4, bytemuck::cast_slice_mut(&mut self.hidden))
            .map_err(be)?;
        if want_logits {
            let _p = phase::begin(phase::HEAD);
            self.logits = self.lm_head(&self.hidden)?;
        }
        // The device dense batch does not maintain the host indexer caches: invalidate them so a stale
        // length can never be mistaken for a current selection by a later host sparse call.
        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            if l.mixer.idx_q.is_some() && l.mixer.idx_k.is_some() {
                self.st.idx_k[il].clear();
                self.st.idx_p[il].clear();
            }
        }
        Ok(collected)
    }

    fn run_batch(
        &mut self,
        toks: &[u32],
        pos0: usize,
        want_logits: bool,
        collect_from: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let n = toks.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if pos0 > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        if pos0 + n > self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        let _ = self.ensure_kv_cap(pos0 + n);
        for &t in toks {
            if t as usize >= self.tok_embd.info.ne[1] as usize {
                return Err(EngineError::Context(format!("token id {t} out of range")));
            }
        }
        self.st.toks.truncate(pos0);
        self.st.rope_pos.truncate(pos0);
        for (i, &tok) in toks.iter().enumerate() {
            self.st.toks.push(tok);
            let p = (pos0 + i) as i64 + self.rope_delta;
            self.st.rope_pos.push([p as i32; 3]);
        }
        if self.batch_dev_eligible(n, pos0) {
            return self.run_batch_dev(toks, pos0, want_logits, collect_from);
        }
        // Too short for the batched kernels: the decode path keeps the device KV and indexer caches current.
        if n < 8 && res_dev_enabled() && self.moe_ops.is_some() {
            let mut rows = Vec::new();
            for (i, &tok) in toks.iter().enumerate() {
                self.step(tok, pos0 + i, want_logits && i + 1 == n)?;
                if collect_from.is_some_and(|f| i >= f) {
                    rows.push(self.h_last.clone());
                }
            }
            return Ok(rows);
        }
        let n_e = self.n_embd;
        let mut res: Vec<Vec<f32>> = Vec::with_capacity(n);
        for &tok in toks {
            let emb = self.embed_row(tok);
            let mut r = Vec::with_capacity(self.hc * n_e);
            for _ in 0..self.hc {
                r.extend_from_slice(&emb);
            }
            res.push(r);
        }
        let ple_embs: Option<Vec<Vec<f32>>> = if self.ple_hash.is_some() {
            Some(self.ple_embeddings_batch(&self.st.toks, pos0, n))
        } else {
            None
        };
        for il in 0..self.layers.len() {
            if self.layers[il].ple_key.is_some() {
                let pe = ple_embs.as_ref().unwrap();
                for t in 0..n {
                    self.ple_apply(il, &mut res[t], &pe[t])?;
                }
            }
            let is_recr = self.layers[il].mixer.qkvz.is_some();
            let (cur, inject) = self.hc_mix_batch(&self.layers[il].hc_attn, &res)?;
            let blocks = if is_recr {
                self.linear_attn_batch(il, &cur)?
            } else {
                self.full_attn_batch(il, &cur, pos0)?
            };
            for t in 0..n {
                self.hc_combine(&mut res[t], &blocks[t], &inject[t]);
            }
            let (cur, inject) = self.hc_mix_batch(&self.layers[il].hc_ffn, &res)?;
            let blocks = self.ffn_batch(il, &cur)?;
            for t in 0..n {
                self.hc_combine(&mut res[t], &blocks[t], &inject[t]);
            }
        }
        self.h_last.clear();
        self.h_last.extend_from_slice(&res[n - 1]);
        let collected = match collect_from {
            Some(f) if f < n => res[f..].to_vec(),
            _ => Vec::new(),
        };
        let (cur, _) = self.hc_mix_batch(&self.head, &res)?;
        self.hidden.copy_from_slice(&cur[n - 1]);
        if want_logits {
            let _p = phase::begin(phase::HEAD);
            self.logits = self.lm_head(&cur[n - 1])?;
        }
        Ok(collected)
    }

    /// Runs a verify chunk (2..=5 tokens) in one batch, recording recurrent/PLE rollback snapshots and the
    /// per-position argmax / logits and 4-stream residuals.
    fn run_verify(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        let _ = self.ensure_kv_cap(pos0 + tokens.len());
        if res_dev_enabled() && self.moe_ops.is_some() {
            return self.run_verify_dev(tokens, pos0, want_logits);
        }
        let n = tokens.len();
        if pos0 > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        if pos0 + n > self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        for &t in tokens {
            if t as usize >= self.tok_embd.info.ne[1] as usize {
                return Err(EngineError::Context(format!("token id {t} out of range")));
            }
        }
        self.st.toks.truncate(pos0);
        self.st.rope_pos.truncate(pos0);
        for (i, &tok) in tokens.iter().enumerate() {
            self.st.toks.push(tok);
            let p = (pos0 + i) as i64 + self.rope_delta;
            self.st.rope_pos.push([p as i32; 3]);
        }
        let n_e = self.n_embd;
        let mut res: Vec<Vec<f32>> = Vec::with_capacity(n);
        for &tok in tokens {
            let emb = self.embed_row(tok);
            let mut r = Vec::with_capacity(self.hc * n_e);
            for _ in 0..self.hc {
                r.extend_from_slice(&emb);
            }
            res.push(r);
        }
        let ple_embs: Option<Vec<Vec<f32>>> = if self.ple_hash.is_some() {
            Some(self.ple_embeddings_batch(&self.st.toks, pos0, n))
        } else {
            None
        };
        let mut conv_snaps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.layers.len()];
        let mut ssm_snaps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.layers.len()];
        let mut ple_snaps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n];
        for il in 0..self.layers.len() {
            if self.layers[il].ple_key.is_some() {
                let pe = ple_embs.as_ref().unwrap();
                for t in 0..n {
                    self.ple_apply(il, &mut res[t], &pe[t])?;
                    if t + 1 < n {
                        ple_snaps[t] = self.st.ple_hist.iter().cloned().collect();
                    }
                }
            }
            let is_recr = self.layers[il].mixer.qkvz.is_some();
            let (cur, inject) = self.hc_mix_batch(&self.layers[il].hc_attn, &res)?;
            let blocks = if is_recr {
                self.linear_attn_batch_capture(il, &cur, &mut conv_snaps[il], &mut ssm_snaps[il])?
            } else {
                self.full_attn_batch(il, &cur, pos0)?
            };
            for t in 0..n {
                self.hc_combine(&mut res[t], &blocks[t], &inject[t]);
            }
            let (cur, inject) = self.hc_mix_batch(&self.layers[il].hc_ffn, &res)?;
            let blocks = self.ffn_batch(il, &cur)?;
            for t in 0..n {
                self.hc_combine(&mut res[t], &blocks[t], &inject[t]);
            }
        }
        let (mixed, _) = self.hc_mix_batch(&self.head, &res)?;
        let mut vlogits = Vec::new();
        let mut vargmax = Vec::with_capacity(n);
        for t in 0..n {
            let lg = {
                let _p = phase::begin(phase::HEAD);
                self.lm_head(&mixed[t])?
            };
            vargmax.push(argmax_f32(&lg));
            if want_logits {
                vlogits.push(lg);
            }
        }
        self.ver = Some(HipVer {
            conv_snaps,
            ssm_snaps,
            ple_snaps,
            start_pos: pos0,
            bt: n,
            vlogits,
            vargmax,
            vrows: res,
            ple_dev: false,
        });
        Ok(())
    }

    /// Enqueues a 2..4-token verify chunk as one batched device pass: every layer runs the batch
    /// prefill kernels (which reduce to the exact single-token arithmetic for matvecs and attention
    /// rows), with GDN/PLE state updated in token order and per-token rollback snapshots recorded.
    fn verify_batch_enqueue(&self, pos0: usize, n: usize) -> Result<(), EngineError> {
        let hc_n = self.hc * self.n_embd;
        let mut pending_ffn = false;
        for il in 0..self.layers.len() {
            if self.layers[il].ple_key.is_some() {
                if pending_ffn {
                    self.ffn_epilogue_batch_dev(n)?;
                    pending_ffn = false;
                }
                self.ple_batch_dev(il, n, true)?;
            }
            let is_recr = self.layers[il].mixer.qkvz.is_some();
            if pending_ffn {
                self.hc_mix_batch_dev_after_ffn_epilogue(
                    &self.layers[il].hc_attn,
                    true,
                    &self.res_batch,
                    &self.cur_batch,
                    &self.hc_inject,
                    n,
                    true,
                    false,
                )?;
            } else {
                self.hc_mix_batch_dev(
                    &self.layers[il].hc_attn,
                    true,
                    &self.res_batch,
                    &self.cur_batch,
                    &self.hc_inject,
                    n,
                    true,
                    false,
                )?;
            }
            if is_recr {
                self.gdn_batch_dev(il, n, true)?;
            } else {
                self.attn_batch_dev(il, pos0, n, true)?;
            }
            self.hc_mix_batch_dev_after_combine(
                &self.layers[il].hc_ffn,
                true,
                &self.res_batch,
                &self.y_batch,
                &self.cur_batch,
                &self.hc_inject,
                n,
                true,
                false,
            )?;
            self.ffn_batch_dev(il, n, None)?;
            pending_ffn = true;
        }
        if pending_ffn {
            self.ffn_epilogue_batch_dev(n)?;
        }
        for i in 0..n - 1 {
            self.ver_snap_res[i]
                .copy_from_at_async(0, &self.res_batch, i * hc_n * 4, hc_n * 4, &self.stream)
                .map_err(be)?;
        }
        // Leave `res_dev` holding the last token's residual, as the sequential verify path does.
        self.res_dev
            .copy_from_at_async(0, &self.res_batch, (n - 1) * hc_n * 4, hc_n * 4, &self.stream)
            .map_err(be)?;
        let n_vocab = self.logit_buf.size() / 4;
        let n_embd = self.n_embd;
        let head_batched = match self.output_gpu.as_ref() {
            Some(w) if !w.ty.is_iq() => {
                // Head mixer per token into a contiguous hidden batch, then one batched output-head
                // matvec reads the Q6_K output weight once instead of once per verify row.
                for i in 0..n {
                    let res_row = self.res_batch.sub_buffer(i * hc_n * 4, hc_n * 4).map_err(be)?;
                    let hidden_row = self.y_batch.sub_buffer(i * n_embd * 4, n_embd * 4).map_err(be)?;
                    self.hc_mix_dev(&self.head, false, &res_row, &hidden_row, &self.inject_dev)?;
                }
                if w.ty.uses_q8_act() {
                    self.kernels
                        .quant_q8(&self.stream, &self.y_batch, &self.xq, &self.xsc, ((n * n_embd) / 32) as u32)
                        .map_err(be)?;
                }
                self.kernels
                    .qmv(
                        w.ty,
                        &self.stream,
                        &w.buf,
                        &self.y_batch,
                        &self.xq,
                        &self.xsc,
                        &self.verify_logits,
                        w.k,
                        w.m,
                        n as u32,
                    )
                    .map_err(be)?;
                true
            }
            _ => false,
        };
        for i in 0..n {
            let logits_row = self.verify_logits.sub_buffer(i * n_vocab * 4, n_vocab * 4).map_err(be)?;
            if !head_batched {
                let res_row = self.res_batch.sub_buffer(i * hc_n * 4, hc_n * 4).map_err(be)?;
                self.hc_mix_dev(&self.head, false, &res_row, &self.cur_dev, &self.inject_dev)?;
                self.lm_head_dev_to(&self.cur_dev, &logits_row)?;
            }
            self.ops
                .argmax(
                    &self.stream,
                    &logits_row,
                    &self.argmax_pv,
                    &self.argmax_pi,
                    &self.argmax_out,
                    n_vocab as u32,
                )
                .map_err(be)?;
            self.verify_argmax
                .copy_from_at_async(i * 4, &self.argmax_out, 0, 4, &self.stream)
                .map_err(be)?;
            self.verify_hidden
                .copy_from_at_async(i * hc_n * 4, &self.res_batch, i * hc_n * 4, hc_n * 4, &self.stream)
                .map_err(be)?;
        }
        Ok(())
    }

    /// Fast verify path: runs all `n` verify tokens sequentially inside one cached graph, recording
    /// per-token snapshots, device argmax and every logits row (`verify_logits`), then syncs once.
    /// Each token uses the same device kernel sequence as single-token decode, so argmax/rows/logits
    /// match sequential decode. `want_logits` only controls whether the logits rows are downloaded
    /// (the graph always writes them). Returns Ok(false) when the shape/state does not allow the graph
    /// (caller falls back to the step loop).
    fn run_verify_argmax_graph(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<bool, EngineError> {
        let n = tokens.len();
        let _ = self.ensure_kv_cap(pos0 + n);
        if !(2..=5).contains(&n) || n > self.ver_cap + 1 {
            return Ok(false);
        }
        let prof_batch = hip_profile_kernels_only() && profile_batch_enabled();
        if (hip_profile_kernels_only() && !prof_batch)
            || res_dev_host_mask() != 0
            || self.rope_delta != 0
            || self.moe_ops.is_none()
            || self.output_gpu.is_none()
            || pos0 + n > self.kv_cap
            || !self.layers_on_device()
        {
            return Ok(false);
        }
        if !self.layers.iter().all(|l| l.ple_key.is_none() || l.ple_key_dev.is_some()) {
            return Ok(false);
        }
        for i in 0..n - 1 {
            if self.ver_snap_res.get(i).is_none() {
                return Ok(false);
            }
            if self.ple_hash.is_some() && self.ver_snap_ple.get(i).is_none() {
                return Ok(false);
            }
        }
        for (il, l) in self.layers.iter().enumerate() {
            if l.mixer.gdn.is_some() && (self.ver_snap_conv[il].is_none() || self.ver_snap_ssm[il].is_none()) {
                return Ok(false);
            }
        }
        let (n_embd, hc, hc_n) = (self.n_embd, self.hc, self.hc * self.n_embd);
        let need_capture = !matches!(self.verify_graph.as_ref(), Some((gn, _)) if *gn == n);
        self.st.toks.truncate(pos0);
        self.st.rope_pos.truncate(pos0);
        let mut res_all = vec![0f32; n * hc_n];
        let mut ple_all = vec![0f32; n * n_embd];
        let mut pos_all = vec![0u32; n * 3];
        for i in 0..n {
            let tok = tokens[i];
            self.st.toks.push(tok);
            self.st.rope_pos.push([(pos0 + i) as i32; 3]);
            let emb = self.embed_row(tok);
            for s in 0..hc {
                res_all[(i * hc + s) * n_embd..(i * hc + s + 1) * n_embd].copy_from_slice(&emb);
            }
            pos_all[i * 3 + 1] = (pos0 + i) as u32;
        }
        if self.ple_hash.is_some() {
            let pe_all = self.ple_embeddings_batch(&self.st.toks, pos0, n);
            for (i, pe) in pe_all.iter().enumerate() {
                ple_all[i * n_embd..(i + 1) * n_embd].copy_from_slice(pe);
            }
        }
        if self.ple_hash.is_some() {
            self.ple_sync_host_to_dev()?;
        }
        // Previous step/snapshot copies may still be reading these buffers: drain before host uploads.
        self.sync()?;
        let batch_path = verify_batch_enabled() && self.batch_dev_common_eligible(n, pos0);
        if batch_path {
            self.res_batch.upload(bytemuck::cast_slice(&res_all)).map_err(be)?;
            if self.ple_hash.is_some() {
                self.ple_emb_batch.upload(bytemuck::cast_slice(&ple_all)).map_err(be)?;
            }
            // Grammar/batch path uses pos0 as the batch's first position.
            self.pos_meta.upload(bytemuck::cast_slice(&[0u32, pos0 as u32, 0u32])).map_err(be)?;
        } else {
            self.verify_res.upload(bytemuck::cast_slice(&res_all)).map_err(be)?;
            if self.ple_hash.is_some() {
                self.verify_ple.upload(bytemuck::cast_slice(&ple_all)).map_err(be)?;
            }
            self.verify_pos.upload(bytemuck::cast_slice(&pos_all)).map_err(be)?;
        }
        let n_vocab = self.logit_buf.size() / 4;
        let mut eager_batch = false;
        if need_capture && batch_path {
            if prof_batch {
                eager_batch = true;
            } else {
                let label = format!("hipGraph:verify_batch{n}");
                let exec = self
                    .stream
                    .capture_graph_labeled(&label, |_s| {
                        self.verify_batch_enqueue(pos0, n).map_err(|e| HipError::InvalidArg(e.to_string()))
                    })
                    .map_err(be)?;
                self.verify_graph = Some((n, exec));
            }
        }
        if need_capture && !batch_path {
            let n_vocab = n_vocab as u32;
            let label = format!("hipGraph:verify_step{n}");
            let exec = self
                .stream
                .capture_graph_labeled(&label, |_s| {
                    let mape = |e: EngineError| HipError::InvalidArg(e.to_string());
                    let maph = |e: HipError| e;
                    for i in 0..n {
                        self.pos_meta
                            .copy_from_at_async(0, &self.verify_pos, i * 12, 12, &self.stream)
                            .map_err(maph)?;
                        if self.ple_hash.is_some() {
                            self.ple_emb
                                .copy_from_at_async(0, &self.verify_ple, i * n_embd * 4, n_embd * 4, &self.stream)
                                .map_err(maph)?;
                        }
                        self.res_dev
                            .copy_from_at_async(0, &self.verify_res, i * hc_n * 4, hc_n * 4, &self.stream)
                            .map_err(maph)?;
                        let mut pending_ffn = false;
                        for il in 0..self.layers.len() {
                            if self.layers[il].ple_key.is_some() {
                                if pending_ffn {
                                    self.flush_ffn_combine().map_err(mape)?;
                                    pending_ffn = false;
                                }
                                self.ple_apply_dev_preuploaded(il).map_err(mape)?;
                            }
                            self.layer_dev(il, pos0 + i, pending_ffn).map_err(mape)?;
                            pending_ffn = true;
                        }
                        if pending_ffn {
                            self.hc_mix_dev_after_ffn_combine(&self.head, false, &self.res_dev, &self.cur_dev)
                                .map_err(mape)?;
                        } else {
                            self.hc_mix_dev(&self.head, false, &self.res_dev, &self.cur_dev, &self.inject_dev)
                                .map_err(mape)?;
                        }
                        let logits_row = self
                            .verify_logits
                            .sub_buffer(i * n_vocab as usize * 4, n_vocab as usize * 4)
                            .map_err(maph)?;
                        self.lm_head_dev_to(&self.cur_dev, &logits_row).map_err(mape)?;
                        self.ops
                            .argmax(
                                &self.stream,
                                &logits_row,
                                &self.argmax_pv,
                                &self.argmax_pi,
                                &self.argmax_out,
                                n_vocab,
                            )
                            .map_err(maph)?;
                        self.verify_argmax
                            .copy_from_at_async(i * 4, &self.argmax_out, 0, 4, &self.stream)
                            .map_err(maph)?;
                        self.verify_hidden
                            .copy_from_at_async(i * hc_n * 4, &self.res_dev, 0, hc_n * 4, &self.stream)
                            .map_err(maph)?;
                        if i + 1 < n {
                            for il in 0..self.layers.len() {
                                if let Some(g) = self.layers[il].mixer.gdn.as_ref() {
                                    let dc = self.ver_snap_conv[il].as_ref().unwrap();
                                    let ds = self.ver_snap_ssm[il].as_ref().unwrap();
                                    let cbytes = self.st.conv[il].len() * 4;
                                    let sbytes = self.st.ssm[il].len() * 4;
                                    dc.copy_from_at_async(i * cbytes, &g.conv, 0, cbytes, &self.stream).map_err(maph)?;
                                    ds.copy_from_at_async(i * sbytes, &g.ssm, 0, sbytes, &self.stream).map_err(maph)?;
                                }
                            }
                            self.ver_snap_res[i]
                                .copy_from_at_async(0, &self.res_dev, 0, hc_n * 4, &self.stream)
                                .map_err(maph)?;
                            if let Some(h) = self.ple_hash.as_ref() {
                                let il = self.layers.iter().position(|l| l.ple_hist_dev.is_some()).unwrap();
                                let bytes = (h.conv_kernel.saturating_sub(1) * h.ngram) * hc_n * 4;
                                self.ver_snap_ple[i]
                                    .copy_from_at_async(0, self.layers[il].ple_hist_dev.as_ref().unwrap(), 0, bytes, &self.stream)
                                    .map_err(maph)?;
                            }
                        }
                    }
                    Ok(())
                })
                .map_err(be)?;
            self.verify_graph = Some((n, exec));
        }
        if eager_batch {
            self.verify_batch_enqueue(pos0, n)?;
        } else {
            self.verify_graph.as_ref().unwrap().1.launch(&self.stream).map_err(be)?;
        }
        self.sync()?;
        if self.ple_hash.is_some() && self.layers.iter().any(|l| l.ple_key_dev.is_some()) {
            self.ple_dev_hist_dirty = false;
            self.ple_host_hist_dirty = true;
        }
        let mut argmax = vec![0u32; n];
        self.verify_argmax.download(bytemuck::cast_slice_mut(&mut argmax)).map_err(be)?;
        let mut hidden = vec![0f32; n * hc_n];
        self.verify_hidden.download(bytemuck::cast_slice_mut(&mut hidden)).map_err(be)?;
        let vrows: Vec<Vec<f32>> = hidden.chunks_exact(hc_n).map(|c| c.to_vec()).collect();
        let (vlogits, vargmax) = if want_logits {
            let mut all = vec![0f32; n * n_vocab];
            self.verify_logits.download(bytemuck::cast_slice_mut(&mut all)).map_err(be)?;
            let rows: Vec<Vec<f32>> = all.chunks_exact(n_vocab).map(|c| c.to_vec()).collect();
            let idx = rows.iter().map(|l| argmax_f32(l)).collect();
            (rows, idx)
        } else {
            (Vec::new(), argmax)
        };
        self.h_last.clear();
        self.h_last.extend_from_slice(&vrows[n - 1]);
        let mut cur = vec![0f32; n_embd];
        self.cur_dev.download(bytemuck::cast_slice_mut(&mut cur)).map_err(be)?;
        self.hidden.copy_from_slice(&cur);
        self.ver = Some(HipVer {
            conv_snaps: vec![Vec::new(); self.layers.len()],
            ssm_snaps: vec![Vec::new(); self.layers.len()],
            ple_snaps: vec![Vec::new(); n],
            start_pos: pos0,
            bt: n,
            vlogits,
            vargmax,
            vrows,
            ple_dev: true,
        });
        Ok(true)
    }

    /// `run_verify` on the sequential dev path (OCAK_QWEN4_RES_DEV=1): every token runs the same
    /// `step_emb_dev` as single-token decode, with D2D snapshots of the GDN state and `res_dev` after each
    /// token but the last, so verify rows are bit-identical to sequential decode by construction.
    fn run_verify_dev(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        let n = tokens.len();
        if pos0 > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        if pos0 + n > self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        for &t in tokens {
            if t as usize >= self.tok_embd.info.ne[1] as usize {
                return Err(EngineError::Context(format!("token id {t} out of range")));
            }
        }
        if self.run_verify_argmax_graph(tokens, pos0, want_logits)? {
            return Ok(());
        }
        let mut vrows = Vec::with_capacity(n);
        let mut vargmax = Vec::with_capacity(n);
        let mut vlogits = Vec::new();
        let mut ple_snaps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n];
        for i in 0..n {
            if want_logits {
                self.step(tokens[i], pos0 + i, true)?;
                vlogits.push(self.logits.clone());
                vargmax.push(argmax_f32(&self.logits));
            } else {
                vargmax.push(self.step_argmax(tokens[i], pos0 + i)?);
            }
            vrows.push(self.h_last.clone());
            if i + 1 < n {
                for il in 0..self.layers.len() {
                    let Some(g) = self.layers[il].mixer.gdn.as_ref() else {
                        continue;
                    };
                    let (Some(dc), Some(ds)) = (self.ver_snap_conv[il].as_ref(), self.ver_snap_ssm[il].as_ref()) else {
                        continue;
                    };
                    let cbytes = self.st.conv[il].len() * 4;
                    let sbytes = self.st.ssm[il].len() * 4;
                    dc.copy_from_at_async(i * cbytes, &g.conv, 0, cbytes, &self.stream).map_err(be)?;
                    ds.copy_from_at_async(i * sbytes, &g.ssm, 0, sbytes, &self.stream).map_err(be)?;
                }
                if let Some(snap) = self.ver_snap_res.get(i) {
                    snap.copy_from_at_async(0, &self.res_dev, 0, self.hc * self.n_embd * 4, &self.stream)
                        .map_err(be)?;
                }
                if self.ple_hash.is_some() {
                    if let (Some(snap), Some(il)) = (self.ver_snap_ple.get(i), self.layers.iter().position(|l| l.ple_hist_dev.is_some())) {
                        let h = self.ple_hash.as_ref().unwrap();
                        let bytes = (h.conv_kernel.saturating_sub(1) * h.ngram) * self.hc * self.n_embd * 4;
                        snap.copy_from_at_async(0, self.layers[il].ple_hist_dev.as_ref().unwrap(), 0, bytes, &self.stream)
                            .map_err(be)?;
                    } else {
                        // Rare fallback (VRAM snapshot allocation failed): copy the history to host.
                        ple_snaps[i] = self.ple_hist_host_snapshot()?;
                    }
                }
            }
        }
        self.ver = Some(HipVer {
            conv_snaps: vec![Vec::new(); self.layers.len()],
            ssm_snaps: vec![Vec::new(); self.layers.len()],
            ple_snaps,
            start_pos: pos0,
            bt: n,
            vlogits,
            vargmax,
            vrows,
            ple_dev: true,
        });
        Ok(())
    }

    /// Host copy of the device PLE history (one row per position, oldest first), for the rare
    /// snapshot fallback when device verify snapshots could not be allocated.
    fn ple_hist_host_snapshot(&mut self) -> Result<Vec<Vec<f32>>, EngineError> {
        let Some(il) = self.layers.iter().position(|l| l.ple_hist_dev.is_some()) else {
            return Ok(Vec::new());
        };
        let (kern, dil) = self.ple_hash.as_ref().map_or((0, 0), |h| (h.conv_kernel, h.ngram));
        let (ch, hist_len) = (self.hc * self.n_embd, kern.saturating_sub(1) * dil);
        if hist_len == 0 {
            return Ok(Vec::new());
        }
        let mut flat = vec![0f32; hist_len * ch];
        self.sync()?;
        self.layers[il]
            .ple_hist_dev
            .as_ref()
            .unwrap()
            .download(bytemuck::cast_slice_mut(&mut flat))
            .map_err(be)?;
        Ok(flat.chunks_exact(ch).map(|r| r.to_vec()).collect())
    }

    fn verify(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<bool, EngineError> {
        let _ = self.ensure_kv_cap(pos0 + tokens.len());
        if self.ver_cap == 0 || !(2..=self.ver_cap + 1).contains(&tokens.len()) {
            return Ok(false);
        }
        self.run_verify(tokens, pos0, want_logits)?;
        Ok(true)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let Some(ver) = self.ver.as_ref() else {
            return Err(unsupported("no verify state"));
        };
        let bt = ver.bt;
        if k + 1 >= bt {
            return Ok(());
        }
        let start = ver.start_pos;
        let keep = start + k + 1;
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        let (idim, kpool) = (self.idx_dim, self.kpool);
        self.st.toks.truncate(keep);
        self.st.rope_pos.truncate(keep);
        if let Some(h) = self.ple_hash.as_ref() {
            let ple_dev = ver.ple_dev;
            let ple_snap_host = ver.ple_snaps.get(k).cloned();
            let ple_il = self.layers.iter().position(|l| l.ple_hist_dev.is_some());
            let mut restored_dev = false;
            if ple_dev {
                if let (Some(snap), Some(il)) = (self.ver_snap_ple.get(k), ple_il) {
                    let bytes = (h.conv_kernel.saturating_sub(1) * h.ngram) * self.hc * self.n_embd * 4;
                    let hist = self.layers[il].ple_hist_dev.as_ref().unwrap();
                    hist.copy_from_at_async(0, snap, 0, bytes, &self.stream).map_err(be)?;
                    self.st.ple_hist.clear();
                    self.ple_host_hist_dirty = true;
                    self.ple_dev_hist_dirty = false;
                    restored_dev = true;
                }
            }
            if !restored_dev {
                self.st.ple_hist.clear();
                if let Some(hist) = ple_snap_host {
                    for v in hist {
                        self.st.ple_hist.push_back(v);
                    }
                }
                self.ple_dev_hist_dirty = true;
                self.ple_host_hist_dirty = false;
            }
        }
        let mut lags = Vec::new();
        for il in 0..self.layers.len() {
            if self.layers[il].mixer.qkvz.is_some() {
                let c = ver.conv_snaps[il].get(k).cloned();
                let s = ver.ssm_snaps[il].get(k).cloned();
                lags.push((il, c, s));
            } else {
                let kv = keep * nkv * hd;
                self.st.kv_k[il].truncate(kv);
                self.st.kv_v[il].truncate(kv);
                if idim > 0 {
                    self.st.idx_k[il].truncate(keep * idim);
                    if let Some(pooled) = keep.checked_div(kpool) {
                        self.st.idx_p[il].truncate(pooled * idim);
                    }
                }
            }
        }
        for (il, c, s) in lags {
            if let (Some(dc), Some(ds)) = (self.ver_snap_conv[il].as_ref(), self.ver_snap_ssm[il].as_ref()) {
                let g = self.layers[il].mixer.gdn.as_ref().unwrap();
                let cbytes = self.st.conv[il].len() * 4;
                let sbytes = self.st.ssm[il].len() * 4;
                g.conv.copy_from_at_async(0, dc, k * cbytes, cbytes, &self.stream).map_err(be)?;
                g.ssm.copy_from_at_async(0, ds, k * sbytes, sbytes, &self.stream).map_err(be)?;
                continue;
            }
            match (c, s) {
                (Some(c), Some(s)) => {
                    if let Some(g) = self.layers[il].mixer.gdn.as_ref() {
                        g.conv.upload(bytemuck::cast_slice(&c)).map_err(be)?;
                        g.ssm.upload(bytemuck::cast_slice(&s)).map_err(be)?;
                    }
                    self.st.conv[il] = c;
                    self.st.ssm[il] = s;
                }
                _ => return Err(unsupported("missing verify snapshot")),
            }
        }
        if let Some(snap) = self.ver_snap_res.get(k) {
            self.res_dev
                .copy_from_at_async(0, snap, 0, self.hc * self.n_embd * 4, &self.stream)
                .map_err(be)?;
        }
        self.sync()?;
        let _ = nh;
        Ok(())
    }

    fn step(&mut self, token: u32, pos: usize, want_logits: bool) -> Result<(), EngineError> {
        if token as usize >= self.tok_embd.info.ne[1] as usize {
            return Err(EngineError::Context(format!("token id {token} out of range")));
        }
        let emb = self.embed_row(token);
        let p = (pos as i64 + self.rope_delta) as i32;
        self.step_emb(emb, token, pos, [p; 3], want_logits)
    }

    /// Single-token decode step that only needs the argmax: runs the same device sequence as `step`
    /// but leaves logits on the device and returns the device argmax.
    fn step_argmax(&mut self, token: u32, pos: usize) -> Result<u32, EngineError> {
        if token as usize >= self.tok_embd.info.ne[1] as usize {
            return Err(EngineError::Context(format!("token id {token} out of range")));
        }
        let emb = self.embed_row(token);
        let p = (pos as i64 + self.rope_delta) as i32;
        self.step_emb_dev(emb, token, pos, [p; 3], false, true)?;
        Ok(self.last_argmax)
    }

    fn step_emb(&mut self, emb: Vec<f32>, hist_tok: u32, pos: usize, rope: [i32; 3], want_logits: bool) -> Result<(), EngineError> {
        if std::env::var("OCAK_QWEN4_RES_DUMP").is_ok() {
            // Post-prefill GDN state of layer 0: identical in the default and res_dev runs if the
            // prefill-to-decode hand-off is sound.
            if let Some(g) = self.layers[0].mixer.gdn.as_ref() {
                let mut cs = vec![0f32; self.st.conv[0].len()];
                g.conv.download(bytemuck::cast_slice_mut(&mut cs)).map_err(be)?;
                let mut ss = vec![0f32; self.st.ssm[0].len()];
                g.ssm.download(bytemuck::cast_slice_mut(&mut ss)).map_err(be)?;
                eprintln!(
                    "[res-dump] state0 pos {pos} conv {:.6} ssm {:.6} kv {}",
                    cs.iter().sum::<f32>(),
                    ss.iter().sum::<f32>(),
                    self.st.kv_k[0].len()
                );
            }
        }
        if res_dev_enabled() && self.moe_ops.is_some() {
            return self.step_emb_dev(emb, hist_tok, pos, rope, want_logits, false);
        }
        if pos > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        self.st.toks.truncate(pos);
        self.st.toks.push(hist_tok);
        self.st.rope_pos.truncate(pos);
        self.st.rope_pos.push(rope);
        if pos >= self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        let n = self.n_embd;
        let mut res = Vec::with_capacity(self.hc * n);
        for _ in 0..self.hc {
            res.extend_from_slice(&emb);
        }
        let ple_emb = if self.ple_hash.is_some() {
            Some(self.ple_embedding(&self.st.toks))
        } else {
            None
        };
        for il in 0..self.layers.len() {
            if self.layers[il].ple_key.is_some() {
                let pe = ple_emb.as_ref().unwrap();
                self.ple_apply(il, &mut res, pe)?;
            }
            let is_recr = self.layers[il].mixer.qkvz.is_some();
            let (cur, inject) = hc_mix(&HcParts::of(self), &self.layers[il].hc_attn, &res)?;
            let block = if is_recr {
                self.linear_attn(il, &cur)?
            } else {
                self.full_attn(il, &cur, pos)?
            };
            self.hc_combine(&mut res, &block, &inject);
            if std::env::var("OCAK_QWEN4_RES_DUMP").is_ok() {
                eprintln!(
                    "[res-dump] host {il} {:.6} y {:.6} inj {:.6} cur {:.6} cur0 {:.6} {:.6} {:.6}",
                    res.iter().sum::<f32>(),
                    block.iter().sum::<f32>(),
                    inject.iter().sum::<f32>(),
                    cur.iter().sum::<f32>(),
                    cur[0],
                    cur[1],
                    cur[2]
                );
            }
            let (cur, inject) = hc_mix(&HcParts::of(self), &self.layers[il].hc_ffn, &res)?;
            let block = self.ffn(il, &cur)?;
            self.hc_combine(&mut res, &block, &inject);
            if std::env::var("OCAK_QWEN4_RES_DUMP").is_ok() {
                eprintln!(
                    "[res-dump] host {il} {:.6} y {:.6} inj {:.6} cur {:.6} cur0 {:.6} {:.6} {:.6}",
                    res.iter().sum::<f32>(),
                    block.iter().sum::<f32>(),
                    inject.iter().sum::<f32>(),
                    cur.iter().sum::<f32>(),
                    cur[0],
                    cur[1],
                    cur[2]
                );
            }
        }
        self.h_last.clear();
        self.h_last.extend_from_slice(&res);
        let (cur, _) = hc_mix(&HcParts::of(self), &self.head, &res)?;
        self.hidden.copy_from_slice(&cur);
        if want_logits {
            let _p = phase::begin(phase::HEAD);
            self.logits = self.lm_head(&cur)?;
        }
        Ok(())
    }

    fn embed_row(&self, token: u32) -> Vec<f32> {
        let _p = phase::begin(phase::EMBED);
        let n = self.n_embd;
        let mut emb = vec![0f32; n];
        let rb = self.tok_embd.info.ty.row_bytes(n).unwrap_or(0);
        let data = self.g.tensor_data(&self.tok_embd.info);
        dequantize_row(
            self.tok_embd.info.ty,
            &data[token as usize * rb..(token as usize + 1) * rb],
            &mut emb,
            n,
        );
        emb
    }
}

impl Qwen4HipExec {
    // --- dynamic device KV cache helpers ---

    fn idx_stride(&self) -> u32 {
        (self.kv_cap / self.kpool.max(1) + 1) as u32
    }

    fn kv_growth_delta(&self, new_cap: usize) -> (usize, usize) {
        let kv_row_vals = self.n_head_kv * self.head_dim;
        let kv_bytes_new = if self.kv_q8 {
            kv_q8_buffer_bytes(new_cap, kv_row_vals)
        } else {
            new_cap * kv_row_vals * 4
        };
        let mut delta = 0usize;
        let mut max_new_buf = 0usize;
        for ad in self.kv_dev.iter().flatten() {
            delta = delta.saturating_add(kv_bytes_new.saturating_sub(ad.kvk.size()));
            delta = delta.saturating_add(kv_bytes_new.saturating_sub(ad.kvv.size()));
            max_new_buf = max_new_buf.max(kv_bytes_new);
            if let Some(ix) = &ad.idx {
                let raw_new = new_cap * self.idx_dim * 4;
                let pooled_new = (new_cap / self.kpool.max(1) + 1) * self.idx_dim * 4;
                delta = delta.saturating_add(raw_new.saturating_sub(ix.raw.size()));
                delta = delta.saturating_add(pooled_new.saturating_sub(ix.pooled.size()));
                max_new_buf = max_new_buf.max(raw_new).max(pooled_new);
            }
        }
        if let Some(m) = &self.mtp {
            if let Some(d) = &m.dev {
                let ad = &d.ad;
                delta = delta.saturating_add(kv_bytes_new.saturating_sub(ad.kvk.size()));
                delta = delta.saturating_add(kv_bytes_new.saturating_sub(ad.kvv.size()));
                max_new_buf = max_new_buf.max(kv_bytes_new);
                if let Some(ix) = &ad.idx {
                    let raw_new = new_cap * self.idx_dim * 4;
                    let pooled_new = (new_cap / self.kpool.max(1) + 1) * self.idx_dim * 4;
                    delta = delta.saturating_add(raw_new.saturating_sub(ix.raw.size()));
                    delta = delta.saturating_add(pooled_new.saturating_sub(ix.pooled.size()));
                    max_new_buf = max_new_buf.max(raw_new).max(pooled_new);
                }
            }
        }
        if let Some(b) = &self.idx_scores {
            let scores_new = self.batch_max * (new_cap / self.kpool.max(1) + 1) * 4;
            delta = delta.saturating_add(scores_new.saturating_sub(b.size()));
            max_new_buf = max_new_buf.max(scores_new);
        }
        (delta, max_new_buf)
    }

    fn invalidate_kv_graphs(&mut self) {
        self.graph_exec = None;
        self.verify_graph = None;
        if let Some(m) = self.mtp.as_mut() {
            if let Some(d) = m.dev.as_mut() {
                d.graph = None;
            }
        }
    }

    fn resize_attn_dev_static(
        ctx: &Arc<HipContext>,
        stream: &HipStream,
        ad: &mut AttnDev,
        new_cap: usize,
        kv_row_vals: usize,
        kv_q8: bool,
        kpool: usize,
        idx_dim: usize,
        keep_prefix: bool,
    ) -> Result<(), EngineError> {
        let kv_bytes = if kv_q8 {
            kv_q8_buffer_bytes(new_cap, kv_row_vals)
        } else {
            new_cap * kv_row_vals * 4
        };
        // kvk
        if ad.kvk.size() != kv_bytes {
            let old_size = ad.kvk.size();
            let new_buf = ctx.alloc_buffer(kv_bytes).map_err(be)?;
            if keep_prefix {
                let copy = old_size.min(kv_bytes);
                if copy > 0 {
                    new_buf.copy_from_at_async(0, &ad.kvk, 0, copy, stream).map_err(be)?;
                    stream.synchronize().map_err(be)?;
                }
            } else {
                stream.synchronize().map_err(be)?;
            }
            ad.kvk = new_buf;
        }
        if ad.kvv.size() != kv_bytes {
            let old_size = ad.kvv.size();
            let new_buf = ctx.alloc_buffer(kv_bytes).map_err(be)?;
            if keep_prefix {
                let copy = old_size.min(kv_bytes);
                if copy > 0 {
                    new_buf.copy_from_at_async(0, &ad.kvv, 0, copy, stream).map_err(be)?;
                    stream.synchronize().map_err(be)?;
                }
            } else {
                stream.synchronize().map_err(be)?;
            }
            ad.kvv = new_buf;
        }
        if let Some(ix) = ad.idx.as_mut() {
            let raw_bytes = new_cap * idx_dim * 4;
            if ix.raw.size() != raw_bytes {
                let old_size = ix.raw.size();
                let new_buf = ctx.alloc_buffer(raw_bytes).map_err(be)?;
                if keep_prefix {
                    let copy = old_size.min(raw_bytes);
                    if copy > 0 {
                        new_buf.copy_from_at_async(0, &ix.raw, 0, copy, stream).map_err(be)?;
                        stream.synchronize().map_err(be)?;
                    }
                } else {
                    stream.synchronize().map_err(be)?;
                }
                ix.raw = new_buf;
            }
            let pool_rows = new_cap / kpool.max(1) + 1;
            let pooled_bytes = pool_rows * idx_dim * 4;
            if ix.pooled.size() != pooled_bytes {
                let old_size = ix.pooled.size();
                let new_buf = ctx.alloc_buffer(pooled_bytes).map_err(be)?;
                if keep_prefix {
                    let copy = old_size.min(pooled_bytes);
                    if copy > 0 {
                        new_buf.copy_from_at_async(0, &ix.pooled, 0, copy, stream).map_err(be)?;
                        stream.synchronize().map_err(be)?;
                    }
                } else {
                    stream.synchronize().map_err(be)?;
                }
                ix.pooled = new_buf;
            }
        }
        Ok(())
    }

    fn grow_kv(&mut self, want: usize) -> Result<bool, EngineError> {
        let want = want.min(self.max_ctx);
        if want <= self.kv_cap {
            return Ok(false);
        }
        if !kv_grow_enabled() {
            return Ok(false);
        }
        if self.kv_fallback_started {
            return Ok(false);
        }
        if self.kv_cap == 0 {
            return Ok(false);
        }
        let target_tier = kv_tier_for(self.kv_base, self.max_ctx, want);
        // candidate tiers
        let mut tiers: Vec<usize> = Vec::new();
        let mut c = self.kv_base.max(1);
        while c <= target_tier {
            if c > self.kv_cap {
                tiers.push(c);
            }
            let nc = c.saturating_mul(2);
            if nc == c {
                break;
            }
            c = nc;
            if c > self.max_ctx {
                break;
            }
        }
        if target_tier == self.max_ctx && self.max_ctx > self.kv_cap && !tiers.contains(&self.max_ctx) {
            tiers.push(self.max_ctx);
        }
        tiers.sort();
        tiers.dedup();
        if tiers.is_empty() {
            return Ok(false);
        }
        let floor = kv_reserve_mb() << 20;
        let mut chosen: Option<usize> = None;
        for &t in tiers.iter().rev() {
            let (delta, slack) = self.kv_growth_delta(t);
            let required = delta.saturating_add(slack).saturating_add(floor);
            let free = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            if free >= required {
                chosen = Some(t);
                break;
            }
        }
        let Some(chosen) = chosen else {
            eprintln!(
                "ocak: qwen4exp HIP KV cache could not grow (insufficient VRAM); keeping {}",
                self.kv_cap
            );
            return Ok(false);
        };
        self.sync()?;
        self.invalidate_kv_graphs();
        let kv_row_vals = self.n_head_kv * self.head_dim;
        let kpool = self.kpool;
        let idx_dim = self.idx_dim;
        let kv_q8 = self.kv_q8;
        let ctx = Arc::clone(&self.ctx);
        let stream = &self.stream;
        // resize main layers
        for i in 0..self.kv_dev.len() {
            if self.kv_dev[i].is_some() {
                let ad = self.kv_dev[i].as_mut().unwrap();
                Self::resize_attn_dev_static(&ctx, stream, ad, chosen, kv_row_vals, kv_q8, kpool, idx_dim, true)?;
            }
        }
        // resize mtp
        if let Some(m) = self.mtp.as_mut() {
            if let Some(d) = m.dev.as_mut() {
                Self::resize_attn_dev_static(&ctx, stream, &mut d.ad, chosen, kv_row_vals, kv_q8, kpool, idx_dim, true)?;
            }
        }
        // idx_scores
        if let Some(b) = &mut self.idx_scores {
            let scores_bytes = self.batch_max * (chosen / kpool.max(1) + 1) * 4;
            if b.size() != scores_bytes {
                let old_size = b.size();
                let new_buf = ctx.alloc_buffer(scores_bytes).map_err(be)?;
                let copy = old_size.min(scores_bytes);
                if copy > 0 {
                    new_buf.copy_from_at_async(0, b, 0, copy, stream).map_err(be)?;
                    stream.synchronize().map_err(be)?;
                }
                *b = new_buf;
            }
        }
        stream.synchronize().map_err(be)?;
        // clear host mirrors for device-backed layers
        for il in 0..self.st.kv_k.len() {
            if self.kv_dev.get(il).and_then(|x| x.as_ref()).is_some() {
                self.st.kv_k[il].clear();
                self.st.kv_v[il].clear();
                self.st.idx_k[il].clear();
                self.st.idx_p[il].clear();
            }
        }
        if let Some(m) = self.mtp.as_mut() {
            if m.dev.is_some() {
                m.st.kv_k.clear();
                m.st.kv_v.clear();
                m.st.idx_k.clear();
                m.st.idx_p.clear();
            }
        }
        let old = self.kv_cap;
        self.kv_cap = chosen;
        eprintln!("ocak: qwen4exp HIP KV cache {} -> {} tokens", old, chosen);
        Ok(true)
    }

    fn shrink_kv(&mut self, target: usize) -> Result<bool, EngineError> {
        if !kv_shrink_enabled() {
            return Ok(false);
        }
        let target = target.max(self.kv_base).min(self.max_ctx);
        if target >= self.kv_cap {
            return Ok(false);
        }
        if self.kv_fallback_started {
            return Ok(false);
        }
        self.sync()?;
        self.invalidate_kv_graphs();
        let kv_row_vals = self.n_head_kv * self.head_dim;
        let kpool = self.kpool;
        let idx_dim = self.idx_dim;
        let kv_q8 = self.kv_q8;
        let ctx = Arc::clone(&self.ctx);

        // Allocate all smaller buffers first; if any allocation fails, leave the old (larger) state intact.
        let mut new_kv_dev: Vec<Option<AttnDev>> = Vec::with_capacity(self.kv_dev.len());
        for ad_opt in &self.kv_dev {
            if let Some(ad) = ad_opt {
                let kv_bytes = if kv_q8 {
                    kv_q8_buffer_bytes(target, kv_row_vals)
                } else {
                    target * kv_row_vals * 4
                };
                let new_kvk = ctx.alloc_buffer(kv_bytes).map_err(be)?;
                let new_kvv = ctx.alloc_buffer(kv_bytes).map_err(be)?;
                let new_idx = if let Some(ix) = &ad.idx {
                    let raw_bytes = target * idx_dim * 4;
                    let pooled_bytes = (target / kpool.max(1) + 1) * idx_dim * 4;
                    let new_raw = ctx.alloc_buffer(raw_bytes).map_err(be)?;
                    let new_pooled = ctx.alloc_buffer(pooled_bytes).map_err(be)?;
                    Some(IdxDev {
                        raw: new_raw,
                        pooled: new_pooled,
                        q_norm: ix.q_norm.clone(),
                        k_norm: ix.k_norm.clone(),
                    })
                } else {
                    None
                };
                new_kv_dev.push(Some(AttnDev {
                    kvk: new_kvk,
                    kvv: new_kvv,
                    q_norm: ad.q_norm.clone(),
                    k_norm: ad.k_norm.clone(),
                    idx: new_idx,
                    q8: ad.q8,
                }));
            } else {
                new_kv_dev.push(None);
            }
        }

        let mut new_mtp_ad: Option<AttnDev> = None;
        if let Some(m) = &self.mtp {
            if let Some(d) = &m.dev {
                let ad = &d.ad;
                let kv_bytes = if kv_q8 {
                    kv_q8_buffer_bytes(target, kv_row_vals)
                } else {
                    target * kv_row_vals * 4
                };
                let new_kvk = ctx.alloc_buffer(kv_bytes).map_err(be)?;
                let new_kvv = ctx.alloc_buffer(kv_bytes).map_err(be)?;
                let new_idx = if let Some(ix) = &ad.idx {
                    let raw_bytes = target * idx_dim * 4;
                    let pooled_bytes = (target / kpool.max(1) + 1) * idx_dim * 4;
                    let new_raw = ctx.alloc_buffer(raw_bytes).map_err(be)?;
                    let new_pooled = ctx.alloc_buffer(pooled_bytes).map_err(be)?;
                    Some(IdxDev {
                        raw: new_raw,
                        pooled: new_pooled,
                        q_norm: ix.q_norm.clone(),
                        k_norm: ix.k_norm.clone(),
                    })
                } else {
                    None
                };
                new_mtp_ad = Some(AttnDev {
                    kvk: new_kvk,
                    kvv: new_kvv,
                    q_norm: ad.q_norm.clone(),
                    k_norm: ad.k_norm.clone(),
                    idx: new_idx,
                    q8: ad.q8,
                });
            }
        }

        let new_scores = if self.idx_scores.is_some() {
            let scores_bytes = self.batch_max * (target / kpool.max(1) + 1) * 4;
            Some(ctx.alloc_buffer(scores_bytes).map_err(be)?)
        } else {
            None
        };

        // All allocations succeeded; swap in.
        self.kv_dev = new_kv_dev;
        if let Some(m) = self.mtp.as_mut() {
            if let Some(d) = m.dev.as_mut() {
                if let Some(nad) = new_mtp_ad.take() {
                    d.ad = nad;
                }
            }
        }
        if let Some(ns) = new_scores {
            self.idx_scores = Some(ns);
        }
        self.sync()?;
        for il in 0..self.st.kv_k.len() {
            if self.kv_dev.get(il).and_then(|x| x.as_ref()).is_some() {
                self.st.kv_k[il].clear();
                self.st.kv_v[il].clear();
                self.st.idx_k[il].clear();
                self.st.idx_p[il].clear();
            }
        }
        if let Some(m) = self.mtp.as_mut() {
            if m.dev.is_some() {
                m.st.kv_k.clear();
                m.st.kv_v.clear();
                m.st.idx_k.clear();
                m.st.idx_p.clear();
            }
        }
        let old = self.kv_cap;
        self.kv_cap = target;
        self.kv_fallback_started = false;
        eprintln!("ocak: qwen4exp HIP KV cache {} -> {} tokens", old, target);
        Ok(true)
    }

    fn alloc_verify_snapshots(&mut self, n: usize) -> Result<(), HipError> {
        for il in 0..self.layers.len() {
            if self.layers[il].mixer.gdn.is_some() {
                self.ver_snap_conv[il] = Some(self.ctx.alloc_buffer(n * self.st.conv[il].len() * 4)?);
                self.ver_snap_ssm[il] = Some(self.ctx.alloc_buffer(n * self.st.ssm[il].len() * 4)?);
            }
        }
        if let Some(h) = self
            .ple_hash
            .as_ref()
            .filter(|_| self.layers.iter().any(|l| l.ple_hist_dev.is_some()))
        {
            let bytes = (h.conv_kernel.saturating_sub(1) * h.ngram) * self.hc * self.n_embd * 4;
            for _ in 0..n {
                self.ver_snap_ple.push(self.ctx.alloc_buffer(bytes)?);
            }
        }
        for _ in 0..n {
            self.ver_snap_res.push(self.ctx.alloc_buffer(self.hc * self.n_embd * 4)?);
        }
        Ok(())
    }

    fn ensure_kv_cap(&mut self, need: usize) -> Result<bool, EngineError> {
        if need <= self.kv_cap {
            return Ok(false);
        }
        if need > self.max_ctx {
            return Ok(false);
        }
        if self.kv_cap == 0 {
            return Ok(false);
        }
        if self.kv_dev.iter().all(|x| x.is_none()) && self.mtp.as_ref().map(|m| m.dev.is_none()).unwrap_or(true) {
            // no device KV at all; nothing to grow
            self.kv_fallback_started = true;
            return Ok(false);
        }
        if self.kv_fallback_started {
            // set? already set
            return Ok(false);
        }
        if !kv_grow_enabled() {
            self.kv_fallback_started = true;
            return Ok(false);
        }
        match self.grow_kv(need) {
            Ok(true) => {
                // A smaller tier than asked: rows past it live on the host only, so do not grow again.
                self.kv_fallback_started = self.kv_cap < need;
                Ok(true)
            }
            Ok(false) => {
                self.kv_fallback_started = true;
                Ok(false)
            }
            Err(e) => {
                eprintln!("ocak: qwen4exp HIP KV grow failed: {e}");
                self.kv_fallback_started = true;
                Ok(false)
            }
        }
    }
}

impl Executor for Qwen4HipExec {
    fn name(&self) -> String {
        "HIP (qwen4exp)".into()
    }

    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for l in &self.layers {
            if let Some(c) = l.ffn.cache.as_ref() {
                c.add_to(&mut t, self.n_expert);
                any = true;
            }
        }
        any.then_some(t)
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.kv_cap)
    }

    fn reserve_context(&mut self, tokens: usize, fresh: bool) -> Result<(), EngineError> {
        if fresh {
            self.kv_fallback_started = false;
        }
        let want = kv_tier_for(self.kv_base, self.max_ctx, tokens.max(1));
        if want > self.kv_cap {
            // try grow
            if let Err(e) = self.grow_kv(want) {
                eprintln!("ocak: qwen4exp HIP KV grow failed: {e}");
            }
        } else if fresh && kv_shrink_enabled() && want < self.kv_cap {
            if let Err(e) = self.shrink_kv(want) {
                eprintln!("ocak: qwen4exp HIP KV shrink failed: {e}");
            }
        }
        Ok(())
    }

    fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        if !kv_shrink_enabled() || self.kv_cap <= self.kv_base {
            return None;
        }
        let grace = idle_grace_ms_env();
        if grace == 0 {
            None
        } else {
            Some((self.kv_base, grace))
        }
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for c in &mut self.st.conv {
            c.fill(0.0);
        }
        for s in &mut self.st.ssm {
            s.fill(0.0);
        }
        for l in &self.layers {
            if let Some(g) = l.mixer.gdn.as_ref() {
                g.conv.zero().map_err(be)?;
                g.ssm.zero().map_err(be)?;
            }
        }
        for k in &mut self.st.kv_k {
            k.clear();
        }
        for v in &mut self.st.kv_v {
            v.clear();
        }
        for v in self.st.idx_k.iter_mut().chain(self.st.idx_p.iter_mut()) {
            v.clear();
        }
        self.st.toks.clear();
        self.st.rope_pos.clear();
        self.st.ple_hist.clear();
        for l in &self.layers {
            if let Some(h) = l.ple_hist_dev.as_ref() {
                h.zero().map_err(be)?;
            }
        }
        self.ple_dev_hist_dirty = false;
        self.ple_host_hist_dirty = false;
        self.kv_fallback_started = false;
        if let Some(m) = self.mtp.as_mut() {
            m.st.kv_k.clear();
            m.st.kv_v.clear();
            m.st.idx_k.clear();
            m.st.idx_p.clear();
            m.st.rope_pos.clear();
            m.last_res.fill(0.0);
        }
        self.ver = None;
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.step(token, pos, out.logits)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let _ = self.ensure_kv_cap(pos0 + tokens.len());
        if tokens.len() <= 1 || std::env::var_os("OCAK_QWEN4_HIP_NOBATCH").is_some() {
            for (i, &tok) in tokens.iter().enumerate() {
                self.step(tok, pos0 + i, out.logits && i + 1 == tokens.len())?;
            }
            return Ok(());
        }
        let mut prefetch = spawn_ple_prefetch(self, tokens, pos0);
        let mut at = 0;
        while at < tokens.len() {
            let end = (at + self.batch_max).min(tokens.len());
            let last = end == tokens.len();
            self.run_batch(&tokens[at..end], pos0 + at, last && out.logits, None)?;
            if let Some(h) = prefetch.take() {
                let _ = h.join();
            }
            at = end;
        }
        Ok(())
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.rope_delta = delta;
        Ok(())
    }

    // `rope_delta` and the image rows' 3-D positions do not reach the device kernels yet (`pos_meta` holds the plain
    // position), so image prompts are refused instead of answered with wrong positions.
    fn forward_image_embd(
        &mut self,
        _embd: &[f32],
        _deepstack: &[&[f32]],
        _pos: usize,
        _rope: [i32; 3],
        _page_table: &[u32],
        _out: Out,
    ) -> Result<(), EngineError> {
        Err(unsupported("qwen4 HIP does not support image embeddings yet"))
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    fn mtp_hidden(&self) -> &[f32] {
        &self.h_last
    }

    fn native_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        self.mtp_draft_step(h, token, pos)
    }

    fn mtp_warm(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        self.mtp_warm_rows(hs, tokens, pos0)
    }

    fn max_verify_drafts(&self) -> usize {
        if std::env::var("OCAK_MTP_DRAFTS")
            .ok()
            .is_some_and(|v| v.parse::<usize>().ok().is_some_and(|n| n >= 4))
        {
            4
        } else {
            3
        }
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        self.verify_graph = None;
        self.ver_cap = 0;
        // Device snapshots of every linear layer's conv and SSM state, the residual and the PLE history, so rollback
        // is a D2D copy instead of a PCIe round-trip. Allocated once, sized for the largest draft count.
        if self.ver_snap_res.is_empty() {
            if let Err(e) = self.alloc_verify_snapshots(self.max_verify_drafts()) {
                eprintln!("ocak: qwen4exp verify snapshots do not fit in VRAM ({e}); no drafts");
                self.ver_snap_conv
                    .iter_mut()
                    .chain(self.ver_snap_ssm.iter_mut())
                    .for_each(|b| *b = None);
                self.ver_snap_res.clear();
                self.ver_snap_ple.clear();
                return 0;
            }
        }
        self.ver_cap = want_drafts.clamp(1, self.max_verify_drafts());
        self.ver_cap
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        if !self.verify(tokens, pos0, false)? {
            return Ok(None);
        }
        let v = self.ver.as_ref().unwrap();
        Ok(Some((v.vargmax.clone(), v.vrows.clone())))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        if !self.verify(tokens, pos0, true)? {
            return Ok(None);
        }
        let v = self.ver.as_ref().unwrap();
        Ok(Some((v.vlogits.clone(), v.vrows.clone())))
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, true)? {
            return Ok(None);
        }
        let v = self.ver.as_ref().unwrap();
        let l: [Vec<f32>; 2] = [v.vlogits[0].clone(), v.vlogits[1].clone()];
        let h: [Vec<f32>; 2] = [v.vrows[0].clone(), v.vrows[1].clone()];
        let _ = page_table;
        Ok(Some((l, h)))
    }

    fn forward_verify2_argmax(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, false)? {
            return Ok(None);
        }
        let v = self.ver.as_ref().unwrap();
        let a = [v.vargmax[0], v.vargmax[1]];
        let h: [Vec<f32>; 2] = [v.vrows[0].clone(), v.vrows[1].clone()];
        Ok(Some((a, h)))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        Qwen4HipExec::restore_recurrent_to(self, 0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        Qwen4HipExec::restore_recurrent_to(self, k)
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let total = tokens.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let hw = self.hc * self.n_embd;
        let from = total.saturating_sub(tail);
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); total];
        let mut prefetch = spawn_ple_prefetch(self, tokens, pos0);
        let mut at = 0;
        while at < total {
            let end = (at + self.batch_max).min(total);
            let last = end == total;
            let collect_from = (end > from).then(|| from.max(at) - at);
            let got = self.run_batch(&tokens[at..end], pos0 + at, last, collect_from)?;
            if let Some(h) = prefetch.take() {
                let _ = h.join();
            }
            if let Some(f) = collect_from {
                if got.len() == end - from.max(at) {
                    for (i, row) in got.into_iter().enumerate() {
                        rows[at + f + i] = row;
                    }
                } else {
                    // Fall back to the final mixed hidden width if a chunk returned nothing.
                    let _ = hw;
                    for i in 0..got.len().min(end - from.max(at)) {
                        rows[at + f + i] = got[i].clone();
                    }
                }
            }
            at = end;
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::{blas_bucket, kv_tier_for, tuned_f16_solution, win_in, FP16_WINS, FP32_WINS};

    #[test]
    fn kv_tier_for_base5120() {
        let base = 5120usize;
        let max = 131072usize;
        assert_eq!(kv_tier_for(base, max, 5120), 5120);
        assert_eq!(kv_tier_for(base, max, 5121), 10240);
        assert_eq!(kv_tier_for(base, max, 10240), 10240);
        assert_eq!(kv_tier_for(base, max, 10241), 20480);
        assert_eq!(kv_tier_for(base, max, 131072), 131072);
        // monotonic and <= max
        let mut prev = 0usize;
        for need in [1usize, 5120, 5121, 8000, 10240, 10241, 20480, 50000, 131072] {
            let t = kv_tier_for(base, max, need);
            assert!(t >= prev);
            assert!(t <= max);
            prev = t;
        }
    }

    #[test]
    fn kv_tier_for_base256() {
        let base = 256usize;
        let max = 2048usize;
        assert_eq!(kv_tier_for(base, max, 256), 256);
        assert_eq!(kv_tier_for(base, max, 257), 512);
        assert_eq!(kv_tier_for(base, max, 2048), 2048);
    }

    #[test]
    fn kv_tier_for_clamped() {
        let base = 5120usize;
        let max = 6000usize;
        assert_eq!(kv_tier_for(base, max, 5200), 6000);
    }

    #[test]
    fn blas_win_tables_and_buckets() {
        assert_eq!(FP16_WINS.len(), 152);
        assert_eq!(FP32_WINS.len(), 90);
        // FP16 must beat both FP32 and Ocak; these lost to Ocak in blasbench_full.log.
        assert!(win_in(FP16_WINS, 2, 8192, 256, 64));
        assert!(win_in(FP16_WINS, 2, 8192, 256, 128));
        assert!(win_in(FP16_WINS, 1, 8192, 256, 64));
        assert!(win_in(FP16_WINS, 1, 8192, 256, 128));
        assert!(win_in(FP16_WINS, 1, 256, 8192, 128));
        // Measured wins (tuned FP16 solution table).
        assert!(win_in(FP16_WINS, 0, 2048, 256, 512));
        assert!(win_in(FP16_WINS, 1, 2048, 8192, 512));
        assert!(win_in(FP16_WINS, 1, 2048, 2048, 512));
        assert!(win_in(FP16_WINS, 2, 2048, 512, 64));
        assert!(win_in(FP16_WINS, 1, 2048, 4096, 512));
        // BF16 256x8192 at batch 64: FP32 BLAS also loses to qmm.
        assert!(!win_in(FP32_WINS, 1, 256, 8192, 64));
        // F32 2048x512 at batch 512 prefers FP32 BLAS.
        assert!(win_in(FP32_WINS, 0, 2048, 512, 512));
        assert_eq!(tuned_f16_solution(8192, 2048, 512), Some(-1086328466));
        assert_eq!(tuned_f16_solution(256, 2048, 512), Some(-1086328332));
        assert_eq!(tuned_f16_solution(123, 2048, 512), None);
        assert_eq!(blas_bucket(64), 64);
        assert_eq!(blas_bucket(130), 128);
        assert_eq!(blas_bucket(233), 256);
        assert_eq!(blas_bucket(2048), 2048);
    }
}
