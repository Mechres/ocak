//! Vulkan executor for Mistral 5 (`nemochonk`, e.g. NemoChonk-Nano-95B-A7B-Preview).
//!
//! Shares `NemoChonkCfg` with `nemochonk_exec.rs` (CPU reference) and reuses `ocak-vk`'s
//! int8 matmul/matvec, `ssm_conv_silu`, `gdp_step`, `hc3_read`/`hc3_write`, `relu2_clamp`,
//! `moe_topk` (up to 512 experts), `moe_group`, `qmm_grouped`/`qmv_id_batch`, and `ExpertCache`
//! for automatic VRAM + host-memory MoE splitting on consumer GPUs (e.g. 12 GB RX 6700 XT).

use std::sync::Arc;

use ocak_cpu::gemv::gemm_serial;
use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use ocak_vk::{Buffer, SharedBuffer, VkContext, WType};
use rayon::prelude::*;

use crate::disk_expert_store::{DiskExpertStore, HalfLayerPrefillPrefetcher, StrippedExpertManifest, TensorPrefillPrefetcher};
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::{copy_experts_first, ExpertCache};
use crate::nemochonk_exec::{relu2_clamp_scalar, NemoChonkCfg};
use crate::seq_store::{RowSeq, SeqShape, SeqStore, PAGE_TOKENS, SLOT_CAP0};

/// Policy for `MoeStorage::DiskCached` (`OCAK_EXPERT_DISK_CACHE`: `0` | `auto` | `1`, off by default).
#[derive(Clone, Copy, PartialEq, Debug)]
enum DiskCacheMode {
    /// Activate automatically when `VRAM + GTT` would otherwise spill MoE layers to `CPU-mmap`.
    Auto,
    /// Force `DiskCached` for all non-resident MoE layers (0 MiB GTT).
    Force,
    /// Disable `DiskCached` (default upstream `VRAM + GTT + CPU-mmap` behavior).
    Off,
}

impl DiskCacheMode {
    fn from_env() -> Self {
        match std::env::var("OCAK_EXPERT_DISK_CACHE").as_deref() {
            Ok("auto") => Self::Auto,
            Ok("1") | Ok("on") | Ok("true") | Ok("force") => Self::Force,
            _ => Self::Off,
        }
    }
}

/// Most rows of one multi-slot step.
const SLOT_ROWS: usize = 4;

pub(crate) struct WeightBuf {
    pub(crate) buf: Buffer,
    pub(crate) ty: WType,
    pub(crate) k: u32,
    pub(crate) m: u32,
}

fn req_t<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name)
        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing tensor {name}")))
}

fn req_f32_vec(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let t = req_t(g, name)?;
    Ok(g.tensor_to_f32(t))
}

fn req_arr3(g: &GgufFile, name: &str) -> Result<[f32; 3], EngineError> {
    let v = req_f32_vec(g, name)?;
    if v.len() != 3 {
        return Err(EngineError::Unsupported(format!("{name}: expected 3 floats, got {}", v.len())));
    }
    Ok([v[0], v[1], v[2]])
}

fn req_arr9(g: &GgufFile, name: &str) -> Result<[f32; 9], EngineError> {
    let v = req_f32_vec(g, name)?;
    if v.len() != 9 {
        return Err(EngineError::Unsupported(format!("{name}: expected 9 floats, got {}", v.len())));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]])
}

pub(crate) fn upload_f32(ctx: &Arc<VkContext>, v: &[f32]) -> Result<Buffer, EngineError> {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let buf = match ctx.create_device_buffer(bytes.len().max(4) as u64) {
        Ok(b) => {
            ctx.upload(&b, 0, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
            b
        }
        Err(_) => ctx
            .create_gtt_buffer_from_slice(bytes)
            .map_err(|e| EngineError::Backend(e.to_string()))?,
    };
    Ok(buf)
}

pub(crate) fn upload_weight(ctx: &Arc<VkContext>, g: &GgufFile, ti: &TensorInfo, gtt: bool) -> Result<WeightBuf, EngineError> {
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let buf = if gtt {
        ctx.create_gtt_buffer_from_slice(raw)
    } else {
        match ctx.create_device_buffer(raw.len().max(4) as u64) {
            Ok(b) => {
                ctx.upload(&b, 0, raw).map_err(|e| EngineError::Backend(e.to_string()))?;
                Ok(b)
            }
            Err(_) => ctx.create_gtt_buffer_from_slice(raw),
        }
    }
    .map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(WeightBuf {
        buf,
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
    })
}

pub(crate) fn upload_experts_raw(
    ctx: &Arc<VkContext>,
    ty: GgmlType,
    ne: [u64; 4],
    raw: &[u8],
    gtt: bool,
) -> Result<(WeightBuf, u64, bool), EngineError> {
    let wty = WType::from_ggml(ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let n_exp = ne[2].max(1);
    let slice_bytes = raw.len() as u64 / n_exp;
    let (buf, in_gtt) = if gtt {
        (
            ctx.create_gtt_buffer_from_slice(raw)
                .map_err(|e| EngineError::Backend(e.to_string()))?,
            true,
        )
    } else {
        match ctx.create_device_buffer(raw.len() as u64) {
            Ok(b) => {
                ctx.upload(&b, 0, raw).map_err(|e| EngineError::Backend(e.to_string()))?;
                (b, false)
            }
            Err(_) => (
                ctx.create_gtt_buffer_from_slice(raw)
                    .map_err(|e| EngineError::Backend(e.to_string()))?,
                true,
            ),
        }
    };
    Ok((
        WeightBuf {
            buf,
            ty: wty,
            k: ne[0] as u32,
            m: ne[1] as u32,
        },
        slice_bytes,
        in_gtt,
    ))
}

pub(crate) fn upload_experts(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    ti: &TensorInfo,
    gtt: bool,
) -> Result<(WeightBuf, u64, bool), EngineError> {
    upload_experts_raw(ctx, ti.ty, ti.ne, g.tensor_data(ti), gtt)
}

#[allow(clippy::large_enum_variant)]
enum VkMixer {
    Gdp {
        wq: WeightBuf,
        wk: WeightBuf,
        wv: WeightBuf,
        wo: WeightBuf,
        wg: WeightBuf,
        ssm_conv1d: Buffer,
        ssm_alpha: WeightBuf,
        ssm_beta: WeightBuf,
        ssm_a: Buffer,
        ssm_dt_b: Buffer,
        ssm_norm: Buffer,
        gdp_idx: usize,
    },
    Mqa {
        wq: WeightBuf,
        wk: WeightBuf,
        wv: WeightBuf,
        wo: WeightBuf,
        mqa_idx: usize,
        /// Absent when the indexer is not used (see `Indexer`).
        idx: Option<MqaIndexer>,
    },
}

/// Weights of one attention layer's indexer.
struct MqaIndexer {
    q_norm: [Buffer; 2],
    k_norm: [Buffer; 2],
    q_b: WeightBuf,
    key: WeightBuf,
    proj: WeightBuf,
}

/// The "Lightning" indexer: past `top` tokens, each token attends only the `top` positions that score best for it. The
/// positions' keys (packed f16) lie behind the KV buffers of the sequence, one buffer per attention layer.
struct Indexer {
    top: u32,
    heads: u32,
    dim: u32,
    /// Order keys of `score_rows` tokens, `stride` positions each.
    score: Buffer,
    score_rows: u32,
    stride: u32,
    cnt: Buffer,
    /// `top`, as the count of a row that is known to have that many.
    full: Buffer,
}

impl Indexer {
    /// Scratch for the scores: at most this, but always the rows of a multi-slot step.
    const SCORE_BYTES: u64 = 16 << 20;

    fn score_shape(max_ctx: usize) -> (u32, u32) {
        let stride = max_ctx.next_multiple_of(64) as u64;
        let rows = (Self::SCORE_BYTES / (stride * 4)).clamp(SLOT_ROWS as u64 * 2, 128);
        (rows as u32, stride as u32)
    }

    /// Whether a context of `max_ctx` tokens needs the indexer and this GPU can run it.
    fn wanted(ctx: &VkContext, cfg: &NemoChonkCfg, max_ctx: usize) -> bool {
        if max_ctx <= cfg.idx_top_k || cfg.n_mqa_layers() == 0 || std::env::var("OCAK_NEMOCHONK_DENSE").is_ok_and(|v| v != "0") {
            return false;
        }
        let heads_ok = cfg.head_dim == 256 && cfg.n_head > 0 && cfg.n_head.is_multiple_of(8);
        let idx_ok = (1..=8).contains(&cfg.idx_n_head)
            && cfg.idx_n_head * cfg.idx_head_dim <= 1024
            && cfg.idx_head_dim <= 256
            && cfg.idx_head_dim.is_multiple_of(2)
            && cfg.idx_top_k > 0;
        // The rows of a multi-slot step are bound at their offset.
        let aligned = (cfg.idx_top_k * 4).is_multiple_of(256);
        let ok = ctx.has_fp16() && heads_ok && idx_ok && aligned;
        if !ok {
            eprintln!(
                "ocak: nemochonk vk: the sparse attention past {} tokens does not run on this GPU or model shape; attending every position instead",
                cfg.idx_top_k
            );
        }
        ok
    }
}

enum MoeStorage {
    Gpu {
        up_exps: WeightBuf,
        down_exps: WeightBuf,
        u_slice: u64,
        d_slice: u64,
        in_gtt: bool,
        cache: Option<ExpertCache>,
    },
    /// L1 VRAM `ExpertCache` LRU backed by `DiskExpertStore` (L2 elastic bounded RAM + L3 direct NVMe, 0 MiB GTT).
    DiskCached {
        up_ty: WType,
        up_k: u32,
        up_m: u32,
        down_ty: WType,
        down_k: u32,
        down_m: u32,
        u_slice: u64,
        d_slice: u64,
        cache: ExpertCache,
    },
    /// Overflow layers that exceed VRAM + AMDGPU GTT cap run their 10 active latent experts
    /// directly from the mmap'd GGUF on CPU (only 3 KiB/token PCIe transfer for 768-dim latent!).
    Cpu { up_ti: TensorInfo, down_ti: TensorInfo },
}

#[allow(clippy::large_enum_variant)]
enum VkFfn {
    None,
    Dense {
        ffn_norm: Buffer,
        hc_read: [f32; 3],
        hc_write: [f32; 3],
        hc_mix: [f32; 9],
        up: WeightBuf,
        down: WeightBuf,
    },
    Moe {
        ffn_norm: Buffer,
        hc_read: [f32; 3],
        hc_write: [f32; 3],
        hc_mix: [f32; 9],
        hc_moe_read: [f32; 3],
        pre_exp_norm: Buffer,
        gate_inp: WeightBuf,
        exp_probs_b: Buffer,
        latent_down: WeightBuf,
        latent_up: WeightBuf,
        routed_norm: Buffer,
        storage: MoeStorage,
        up_shexp: WeightBuf,
        down_shexp: WeightBuf,
        n_ff_exp: u32,
    },
}

struct VkLayer {
    attn_norm: Buffer,
    hc_attn_read: [f32; 3],
    hc_attn_write: [f32; 3],
    hc_attn_mix: [f32; 9],
    mixer: VkMixer,
    ffn: VkFfn,
}

struct VkScratch {
    streams: Buffer,
    tmp: Buffer,
    cur: Buffer,
    shortcut: Buffer,
    upd: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    qkv_raw: Buffer,
    qkv_conv: Buffer,
    alpha: Buffer,
    beta: Buffer,
    gdp_out: Buffer,
    gdp_gate: Buffer,
    attn_out: Buffer,
    ffn_mid: Buffer,
    r_logits: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    moe_list: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    lat_in: Buffer,
    lat_out: Buffer,
    e_up: Buffer,
    e_tmp: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    logits: Buffer,
    argmax_out: Buffer,
    pt: Buffer,
    indexer: Option<Indexer>,
}

/// CPU-side L1 VRAM expert slot manager for `MoeStorage::DiskCached` layers.
/// Eliminates the `moe_cache_resolve` GPU dispatch + 84-byte readback (only `top_ids` is read back)
/// and uses decaying LFU-LRU eviction so hot experts survive one-shot routing bursts on tight VRAM caches.
struct CpuL1Cache {
    slots: usize,
    n_expert: usize,
    table: Vec<u16>, // expert -> slot + 1 (0 = not resident)
    owner: Vec<u16>, // slot -> expert + 1 (0 = empty)
    stamp: Vec<u64>, // slot -> last-use clock
    freq: Vec<u16>,  // expert -> decaying frequency counter
    clock: u64,
    hits: u64,
    misses: u64,
}

impl CpuL1Cache {
    const DECAY_PERIOD: u64 = 64;
    const FREQ_CAP: u16 = 32;
    const FREQ_WEIGHT: u64 = 16;

    fn new(n_expert: usize, slots: usize) -> Self {
        Self {
            slots,
            n_expert,
            table: vec![0; n_expert],
            owner: vec![0; slots],
            stamp: vec![0; slots],
            freq: vec![0; n_expert],
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    #[inline]
    fn contains(&self, expert: usize) -> bool {
        expert < self.n_expert && self.table[expert] != 0
    }

    fn seed_frequencies(&mut self, counts: &[u32]) {
        for (e, &c) in counts.iter().enumerate().take(self.n_expert) {
            if c > 0 {
                self.freq[e] = self.freq[e].saturating_add(c.min(Self::FREQ_CAP as u32) as u16);
            }
        }
    }

    fn slot_score(&self, s: usize) -> u64 {
        let own = self.owner[s];
        if own == 0 {
            return 0;
        }
        let f = self.freq[(own - 1) as usize].min(Self::FREQ_CAP) as u64;
        f * Self::FREQ_WEIGHT + self.stamp[s]
    }

    /// Pre-warms up to `self.slots` hot experts from prefill into L1 slots without disturbing any already-resident
    /// expert in `hot`. Returns only the `(expert_id, dst_slot)` pairs that must be copied into VRAM.
    fn install_prewarmed(&mut self, hot: &[(usize, u32)]) -> Vec<(usize, u32)> {
        let take = hot.len().min(self.slots);
        if take == 0 {
            return Vec::new();
        }
        self.clock += 1;
        let mut pinned = [false; crate::expert_cache::MAX_SLOTS];
        let mut to_copy = Vec::with_capacity(take);
        // Pass 1: pin experts from `hot` that are already resident in VRAM.
        for &(e, c) in &hot[..take] {
            if e >= self.n_expert {
                continue;
            }
            self.freq[e] = self.freq[e].saturating_add(c.min(Self::FREQ_CAP as u32) as u16);
            if self.table[e] != 0 {
                let s = (self.table[e] - 1) as usize;
                pinned[s] = true;
                self.stamp[s] = self.clock;
            }
        }
        // Pass 2: assign missing experts from `hot` into empty or coldest unpinned slots.
        for &(e, _) in &hot[..take] {
            if e >= self.n_expert || self.table[e] != 0 {
                continue;
            }
            let Some(v) = self.pick_victim(&pinned) else {
                break;
            };
            let old = self.owner[v];
            if old != 0 {
                self.table[(old - 1) as usize] = 0;
            }
            self.table[e] = (v + 1) as u16;
            self.owner[v] = (e + 1) as u16;
            self.stamp[v] = self.clock;
            pinned[v] = true;
            to_copy.push((e, v as u32));
        }
        to_copy
    }

    fn pick_victim(&self, pinned: &[bool; crate::expert_cache::MAX_SLOTS]) -> Option<usize> {
        let mut best: Option<(usize, u64)> = None;
        for s in 0..self.slots {
            if pinned[s] {
                continue;
            }
            if self.owner[s] == 0 {
                return Some(s);
            }
            let sc = self.slot_score(s);
            if best.is_none_or(|(_, bsc)| sc < bsc) {
                best = Some((s, sc));
            }
        }
        best.map(|(s, _)| s)
    }

    /// Resolves `ids` (length <= `self.slots`) into VRAM slot indices `out_slot_ids`, appending unique
    /// `(expert_id, dst_slot)` misses to `out_misses`. Guarantees no slot needed by `ids` is evicted.
    fn resolve(&mut self, ids: &[u32], out_slot_ids: &mut [u32], out_misses: &mut Vec<(usize, u32)>) {
        debug_assert!(ids.len() <= self.slots && out_slot_ids.len() >= ids.len());
        out_misses.clear();
        self.clock += 1;
        if self.clock.is_multiple_of(Self::DECAY_PERIOD) {
            for f in &mut self.freq {
                if *f > 0 {
                    *f = ((*f as u32 * 7) >> 3) as u16;
                }
            }
        }
        let mut pinned = [false; crate::expert_cache::MAX_SLOTS];
        // Pass 1: hits first so misses never evict a slot needed by another expert in this group.
        for (i, &raw) in ids.iter().enumerate() {
            let e = (raw as usize).min(self.n_expert.saturating_sub(1));
            self.freq[e] = self.freq[e].saturating_add(1);
            let t = self.table[e];
            if t != 0 {
                let s = (t - 1) as usize;
                pinned[s] = true;
                self.stamp[s] = self.clock;
                out_slot_ids[i] = s as u32;
                self.hits += 1;
            } else {
                out_slot_ids[i] = u32::MAX;
            }
        }
        // Pass 2: assign slots for unique misses (deduplicating repeated ids across multi-token groups).
        for (i, &raw) in ids.iter().enumerate() {
            if out_slot_ids[i] != u32::MAX {
                continue;
            }
            let e = (raw as usize).min(self.n_expert.saturating_sub(1));
            let t = self.table[e];
            if t != 0 {
                let s = (t - 1) as usize;
                out_slot_ids[i] = s as u32;
                self.hits += 1;
                continue;
            }
            let v = self.pick_victim(&pinned).expect("CpuL1Cache slots >= group count");
            let old = self.owner[v];
            if old != 0 {
                self.table[(old - 1) as usize] = 0;
            }
            self.table[e] = (v + 1) as u16;
            self.owner[v] = (e + 1) as u16;
            self.stamp[v] = self.clock;
            pinned[v] = true;
            out_slot_ids[i] = v as u32;
            out_misses.push((e, v as u32));
            self.misses += 1;
        }
    }
}

/// Policy for inter-layer predictive MoE lookahead (`OCAK_EXPERT_LOOKAHEAD`: `auto` | `1` | `0`, default `auto`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum LookaheadMode {
    /// Adaptive per-transition precision gate (pauses transitions < 55% after warmup, periodically re-probes).
    Auto,
    /// Always prefetch without gating (useful for A/B precision studies).
    Force,
    /// Disabled.
    Off,
}

impl LookaheadMode {
    fn from_env() -> Self {
        match std::env::var("OCAK_EXPERT_LOOKAHEAD").as_deref() {
            Ok("0") | Ok("off") | Ok("false") => Self::Off,
            Ok("1") | Ok("on") | Ok("true") | Ok("force") => Self::Force,
            _ => Self::Auto,
        }
    }
}

/// Precomputed linear fold of `hc_moe_read(next_li)` through `li`'s `hc_ffn_mix`/`hc_ffn_write`
/// (and optional intermediate `GDP + None` layer's `hc_attn_mix`) so Phase B can predict `next_li`'s
/// router input from post-Mixer `streams` + `sh_out` without copying `streams`.
#[derive(Clone, Copy, Debug)]
struct LookaheadPlan {
    next_li: usize,
    eff_read: [f32; 3],
    sh_alpha: f32,
    across_none: bool,
}

/// Folds a 3-stream read vector `r` backward through `hc3_write`'s mixing matrix `mix` (`streams_new[s] = sum_k mix[3*s+k]*streams[k]`).
#[inline]
fn fold_hc3_read(r: [f32; 3], mix: [f32; 9]) -> [f32; 3] {
    [
        r[0] * mix[0] + r[1] * mix[3] + r[2] * mix[6],
        r[0] * mix[1] + r[1] * mix[4] + r[2] * mix[7],
        r[0] * mix[2] + r[1] * mix[5] + r[2] * mix[8],
    ]
}

/// Opt-in Cache-Aware L3 Tail Pruning (`OCAK_EXPERT_L3_PRUNE_THRESH`, default `0` = off / bit-exact).
/// Never prunes experts already resident in L1 VRAM, L2 RAM, or pending Lookahead; drops only low-weight
/// L3 NVMe misses (lowest weight first) up to `max_drop` while keeping at least `min_keep` experts per layer.
#[derive(Clone, Copy, Debug)]
struct L3PruneCfg {
    /// Drop an L3-only miss when `w_k / sum(w) < share_thresh` (`0.0` disables pruning).
    share_thresh: f32,
    max_drop: usize,
    min_keep: usize,
    renorm: bool,
}

impl L3PruneCfg {
    fn from_env() -> Self {
        let share_thresh = std::env::var("OCAK_EXPERT_L3_PRUNE_THRESH")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.0)
            .max(0.0);
        let max_drop = std::env::var("OCAK_EXPERT_L3_PRUNE_MAX_DROP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4);
        let min_keep = std::env::var("OCAK_EXPERT_L3_PRUNE_MIN_KEEP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(5)
            .max(1);
        let renorm = !matches!(
            std::env::var("OCAK_EXPERT_L3_PRUNE_RENORM").as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        );
        Self {
            share_thresh,
            max_drop,
            min_keep,
            renorm,
        }
    }

    #[inline]
    fn enabled(&self) -> bool {
        self.share_thresh > 0.0 && self.max_drop > 0
    }
}

#[derive(Default)]
struct L3PruneStats {
    layers: u64,
    l3_candidates: u64,
    l3_dropped: u64,
    kept_total: u64,
    dropped_share_sum: f64,
    /// 8-bin histogram of L3-only miss relative weight shares:
    /// `[<4%, 4-6%, 6-8%, 8-10%, 10-12%, 12-15%, 15-20%, >=20%]`.
    share_hist: [u64; 8],
}

fn share_hist_bin(share: f32) -> usize {
    if share < 0.04 {
        0
    } else if share < 0.06 {
        1
    } else if share < 0.08 {
        2
    } else if share < 0.10 {
        3
    } else if share < 0.12 {
        4
    } else if share < 0.15 {
        5
    } else if share < 0.20 {
        6
    } else {
        7
    }
}

/// Pure cache-aware L3 tail pruner: keeps all cached (`in_cache[k] == true`) experts unconditionally,
/// drops lowest-weight uncached L3 misses meeting `cfg` thresholds up to `cfg.max_drop` while keeping
/// at least `cfg.min_keep` experts, preserves original relative order, and optionally renormalizes weights.
fn prune_l3_tail(ids: &[u32], weights: &[f32], in_cache: &[bool], cfg: &L3PruneCfg) -> (Vec<u32>, Vec<f32>, usize, f64) {
    let nu = ids.len();
    debug_assert_eq!(weights.len(), nu);
    debug_assert_eq!(in_cache.len(), nu);
    let sum_all: f32 = weights.iter().copied().sum();
    if !cfg.enabled() || sum_all <= 1e-12 || nu <= cfg.min_keep {
        return (ids.to_vec(), weights.to_vec(), 0, 0.0);
    }

    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(nu);
    for k in 0..nu {
        if in_cache[k] {
            continue;
        }
        let share = weights[k] / sum_all;
        if share < cfg.share_thresh {
            cands.push((k, share));
        }
    }
    if cands.is_empty() {
        return (ids.to_vec(), weights.to_vec(), 0, 0.0);
    }
    cands.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let budget = cfg.max_drop.min(nu.saturating_sub(cfg.min_keep));
    let n_drop = cands.len().min(budget);
    let mut dropped = vec![false; nu];
    let mut drop_share_sum = 0.0f64;
    for &(k, sh) in &cands[..n_drop] {
        dropped[k] = true;
        drop_share_sum += sh as f64;
    }

    let mut kept_ids = Vec::with_capacity(nu - n_drop);
    let mut kept_w = Vec::with_capacity(nu - n_drop);
    let mut sum_kept = 0.0f32;
    for k in 0..nu {
        if !dropped[k] {
            kept_ids.push(ids[k]);
            kept_w.push(weights[k]);
            sum_kept += weights[k];
        }
    }
    if cfg.renorm && sum_kept > 1e-12 {
        let scale = sum_all / sum_kept;
        for w in &mut kept_w {
            *w *= scale;
        }
    }
    (kept_ids, kept_w, n_drop, drop_share_sum)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Recurrent-state rollback snapshots and verify argmax scratch for speculative decoding
/// (`1..=cap` drafts -> `2..=cap+1` verified tokens, saving GDP conv+state after rows `0..cap`).
struct NemoVerState {
    /// Per GDP layer: `(conv_snaps, state_snaps)`, each holding `cap` contiguous snapshots.
    snaps: Vec<(Buffer, Buffer)>,
    /// Device-side argmax token ids for up to `cap + 1` verified rows (`u32`).
    argmax_buf: Buffer,
    /// Maximum drafts supported (`cap`, so verify chunks have up to `cap + 1` tokens).
    cap: usize,
}

pub struct NemoChonkVkExec {
    g: Arc<GgufFile>,
    ctx: Arc<VkContext>,
    cfg: NemoChonkCfg,
    max_ctx: usize,
    pb: usize,
    tok_embd: WeightBuf,
    output_norm: Buffer,
    hc_head_read: [f32; 3],
    output: WeightBuf,
    layers: Vec<VkLayer>,
    seq: SeqStore,
    /// Sequences of the running multi-slot step (empty: all rows belong to the working sequence).
    rows: Vec<RowSeq>,
    b: VkScratch,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
    /// Hidden state fed to the MTP drafter (post-`output_norm` by default, or pre-`output_norm` `hc3_read` residual when `OCAK_NEMOCHONK_MTP_POST_NORM=0`).
    last_mtp_hidden: Vec<f32>,
    /// Optional hybrid CPU + shared-GPU native MTP drafter (`mtp-NemoChonk-*.gguf`).
    mtp: Option<crate::nemochonk_mtp::NemoChonkMtp>,
    /// Speculative verify rollback snapshots + argmax buffer.
    ver: Option<NemoVerState>,
    ver_cap: usize,
    ver_active: bool,
    ver_bt: usize,
    ver_logits: Vec<Vec<f32>>,
    ver_argmax: Vec<u32>,
    ver_hiddens: Vec<Vec<f32>>,
    /// Prefill tail hidden collection (`forward_batch_collect_hiddens_tail`).
    collect_from: Option<usize>,
    collected: Vec<f32>,
    /// The last chunk needs buffers to stream experts from the SSD that there is no memory for (see `run_in_pieces`).
    no_prefill_bufs: bool,
    noted_pieces: bool,
    /// Logits of the rows of a multi-slot step.
    row_logits: Vec<Vec<f32>>,
    /// `OCAK_NEMOCHONK_PROF=1`: per-token decode phase times, printed every 32 tokens.
    prof: Option<[f64; 5]>,
    /// VRAM buffer that CPU-tier / DiskCached expert tensors stream through, a range of experts at a time, so a prefill chunk of
    /// at least `STREAM_MIN_BT` tokens runs those layers' routed experts on the GPU (grouped matmul) instead of the CPU.
    stream: Option<Buffer>,
    /// The `moe_list` counts and entries of one streamed range of experts.
    moe_list_chunk: Buffer,
    /// Bounded elastic L2 RAM + L3 direct-NVMe store backing `MoeStorage::DiskCached` layers.
    disk_store: Option<DiskExpertStore>,
    /// CPU-side L1 VRAM LFU-LRU slot managers (indexed by layer `0..n_layer`) for `DiskCached` layers.
    cpu_l1: Vec<Option<CpuL1Cache>>,
    /// Persistently mapped staging buffer for uploading L1-missed experts into VRAM `ExpertCache` slots.
    miss_stage: Option<SharedBuffer>,
    miss_stage_cap: usize,
    miss_stage_stride: usize,
    /// Inter-layer predictive MoE lookahead (`li -> next_moe`, 100% lossless NVMe overlap during GPU wait).
    lookahead_mode: LookaheadMode,
    lookahead_k: usize,
    lookahead_plans: Vec<Option<LookaheadPlan>>,
    /// Per-source-layer adaptive gate: `(hits, issued, skip_cooldown)`.
    lookahead_gate: Vec<(u32, u32, u32)>,
    pred_ids: Option<SharedBuffer>,
    pred_w: Option<SharedBuffer>,
    /// Opt-in Cache-Aware L3 Tail Pruning config & running diagnostics.
    prune_cfg: L3PruneCfg,
    prune_stats: L3PruneStats,
    /// Reusable host bounce buffer for low-RAM `stream_layer_tensor` prefill fallback.
    stream_host_buf: Vec<u8>,
}

/// Smallest prefill chunk whose CPU-tier / DiskCached experts stream full tensors through VRAM.
const STREAM_MIN_BT: u32 = 64;
/// Sub-batch cap for `ffn_mid` on the 4 dense FFN layers (saves ~144 MiB at `pb = 2048` / ~336 MiB at `pb = 4096`).
const MAX_DENSE_BT: usize = 512;
/// Sub-batch cap for MoE intermediate buffers (`e_up`, `e_tmp`, `moe_list`) so `pb = 2048/4096` avoids duplicating
/// the 190 MiB/1k-tok expert activation scratch while still reading each MoE weight tensor from NVMe only once.
const MAX_MOE_BT: usize = 1024;

impl NemoChonkVkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemoChonkCfg::from_gguf(&g)?;
        let ctx = VkContext::new().map_err(|e| EngineError::Backend(e.to_string()))?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);

        // Large untied embedding table goes to GTT (only row-gathered, never multiplied).
        let embd_ti = req_t(&g, "token_embd.weight")?;
        let tok_embd = upload_weight(&ctx, &g, embd_ti, embd_ti.n_bytes > (64 << 20))?;
        let output_norm = upload_f32(&ctx, &req_f32_vec(&g, "output_norm.weight")?)?;
        let hc_head_read = req_arr3(&g, "hc_head_read.weight")?;
        let output = upload_weight(&ctx, &g, req_t(&g, "output.weight")?, false)?;

        // Allocate KV caches (8 MQA layers x 1 KV head x 256 dim -> very small) and GDP states first.
        let n_pages = max_ctx.div_ceil(PAGE_TOKENS);
        let conv_ch = cfg.gdp_conv_channels();
        let use_indexer = Indexer::wanted(&ctx, &cfg, max_ctx);
        let mut kv_page_bytes = vec![ocak_vk::kv_page_words(1, cfg.head_dim) as u64 * 4; cfg.n_mqa_layers()];
        if use_indexer {
            kv_page_bytes.extend(vec![(PAGE_TOKENS * cfg.idx_head_dim * 2) as u64; cfg.n_mqa_layers()]);
        }
        let shape = SeqShape {
            n_rec: cfg.n_gdp_layers(),
            conv_bytes: ((cfg.ssm_d_conv - 1) * conv_ch * 4) as u64,
            state_bytes: (cfg.ssm_n_group * cfg.ssm_v_dim * cfg.ssm_d_state * 4) as u64,
            kv_page_bytes,
            kv_rings: Vec::new(),
            first_cap: SLOT_CAP0,
            max_ctx,
        };
        let seq = SeqStore::new(Arc::clone(&ctx), shape)?;

        // Compute MoE layer sizes and dense trunk footprint BEFORE sizing `pb` & `VkScratch`,
        // so `pb` adapts automatically to any GPU's free VRAM (e.g. 4096 on 16 GiB, 2048 on 8 GiB, 512-1024 on 6 GiB).
        let ne = cfg.n_embd;
        let hd_tot = cfg.ssm_n_group * cfg.ssm_d_state;
        let hv_tot = cfg.ssm_d_inner;
        let max_ff = cfg.n_ff.iter().copied().max().unwrap_or(0).max(1);
        let max_ff_exp = cfg.n_ff_exp.iter().copied().max().unwrap_or(0).max(1);
        let q_max = (cfg.n_head * cfg.head_dim).max(hd_tot);
        let k_max = cfg.head_dim.max(hd_tot * cfg.ssm_r);
        let v_max = cfg.head_dim.max(hv_tot * cfg.ssm_r);

        let mut moe_layer_indices = Vec::new();
        for i in 0..cfg.n_layer {
            if cfg.n_ff_exp[i] > 0 {
                moe_layer_indices.push(i);
            }
        }
        let split_manifest = StrippedExpertManifest::from_gguf(&g);
        if split_manifest.is_none() && g.get_str("ocak.experts_sidecar").is_some() {
            return Err(EngineError::Unsupported(
                "nemochonk: the list of split experts in this file is damaged".into(),
            ));
        }
        if let Some(m) = &split_manifest {
            for &il in &moe_layer_indices {
                for (slot, t) in ["ffn_up_exps.weight", "ffn_down_exps.weight"].iter().enumerate() {
                    let fits = m
                        .tensor(&format!("blk.{il}.{t}"))
                        .is_some_and(|e| (e.layer, e.slot, e.n_expert()) == (il, slot, cfg.n_expert));
                    if !fits {
                        return Err(EngineError::Unsupported(format!(
                            "nemochonk: the split file has no usable blk.{il}.{t}"
                        )));
                    }
                }
            }
        }
        let exp_meta = |name: &str| -> Option<(GgmlType, [u64; 4], u64)> {
            if let Some(t) = g.tensor(name) {
                Some((t.ty, t.ne, t.n_bytes))
            } else {
                split_manifest
                    .as_ref()
                    .and_then(|m| m.tensor(name))
                    .map(|m| (m.ty, m.ne, m.n_bytes))
            }
        };

        // Real per-layer expert bytes: quant mixes differ between layers (e.g. a few IQ3_S `down` layers among IQ2_XS
        // ones, 1.10 vs 0.89 GiB), so sizing every layer like the first one under-fills VRAM and GTT.
        let moe_layer_bytes: Vec<u64> = moe_layer_indices
            .iter()
            .map(|&i| {
                let u = exp_meta(&format!("blk.{i}.ffn_up_exps.weight")).map_or(0, |t| t.2);
                let d = exp_meta(&format!("blk.{i}.ffn_down_exps.weight")).map_or(0, |t| t.2);
                u + d
            })
            .collect();

        let uma = crate::gpu_mem::is_uma(&ctx);
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let free_vram_pre_scratch = match &tel {
            Some(t) if t.is_apu() => t.effective_free_bytes(),
            Some(t) => t.vram_total_bytes.saturating_sub(t.vram_used_bytes),
            None => crate::gpu_mem::free_vram(&ctx).unwrap_or(ctx.vram_bytes()),
        };
        let default_reserve_mb: u64 = if cfg!(windows) { 1024 } else { 512 };
        let reserve: u64 = std::env::var("OCAK_VRAM_RESERVE_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(default_reserve_mb)
            << 20;
        let mut trunk_non_exp: u64 = 0;
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            for s in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_gate.weight",
                "ssm_alpha.weight",
                "ssm_beta.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                "ffn_gate_inp.weight",
                "ffn_latent_down.weight",
                "ffn_latent_up.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                if let Some(t) = g.tensor(&p(s)) {
                    trunk_non_exp += t.n_bytes;
                }
            }
            if use_indexer {
                for s in ["indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight"] {
                    trunk_non_exp += g.tensor(&p(s)).map_or(0, |t| t.n_bytes);
                }
            }
            for s in [
                "attn_norm.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_norm.weight",
                "ffn_norm.weight",
                "ffn_pre_exp_norm.weight",
                "ffn_routed_norm.weight",
                "exp_probs_b.bias",
            ] {
                if let Some(t) = g.tensor(&p(s)) {
                    trunk_non_exp += t.n_bytes.max(t.n_elems() * 4);
                }
            }
            if let Some(t) = g.tensor(&p("ssm_a.weight")).or_else(|| g.tensor(&p("ssm_a"))) {
                trunk_non_exp += t.n_bytes.max(t.n_elems() * 4);
            }
        }
        // In an attention layer the buffers of the linear layers are free: the indexer borrows them (see `record_indexer`).
        let conv_w = if use_indexer { conv_ch.max(ne).max(cfg.idx_top_k) } else { conv_ch };
        let hv_w = if use_indexer {
            hv_tot.max(cfg.idx_n_head * cfg.idx_head_dim)
        } else {
            hv_tot
        };
        let beta_w = if use_indexer {
            (cfg.ssm_n_group * cfg.ssm_r).max(cfg.idx_n_head)
        } else {
            cfg.ssm_n_group * cfg.ssm_r
        };
        let (score_rows, score_stride) = Indexer::score_shape(max_ctx);
        let score_len = if use_indexer {
            score_rows as usize * score_stride as usize
        } else {
            0
        };
        let scratch_bytes_for = |cand_pb: usize| -> u64 {
            let d_pb = cand_pb.min(MAX_DENSE_BT);
            let m_pb = cand_pb.min(MAX_MOE_BT);
            let floats = cand_pb * (8 * ne + q_max + k_max + v_max + 2 * conv_w
                + cfg.ssm_n_group + beta_w
                + 2 * hv_w + cfg.n_head * cfg.head_dim
                + cfg.n_expert + 3 * cfg.n_used + 2 * cfg.moe_latent + max_ff_exp)
                + d_pb * max_ff
                + m_pb * (cfg.n_used * max_ff_exp + cfg.n_used * cfg.moe_latent)
                + 2 * (cfg.n_expert + cfg.n_expert * m_pb) // moe_list + moe_list_chunk
                + SLOT_ROWS.max(5) * cfg.n_vocab
                + 1 + cand_pb * cfg.n_used * 2
                + score_len;
            (floats as u64) * 4
        };
        let disk_mode = match (DiskCacheMode::from_env(), split_manifest.is_some()) {
            (DiskCacheMode::Off, true) => DiskCacheMode::Force,
            (m, _) => m,
        };
        let pb: usize = if let Some(explicit) = std::env::var("OCAK_NEMOCHONK_PB").ok().and_then(|s| s.parse::<usize>().ok()) {
            explicit.clamp(32, 4096)
        } else if disk_mode != DiskCacheMode::Off && !moe_layer_bytes.is_empty() {
            // Pick the largest prefill chunk in [4096, 2048, 1024, 512] without starving L1 decode cache:
            // require >= 36 L1 slots/layer before stepping up to `pb = 4096` (12+ GiB GPUs), and >= 28 for `pb <= 2048`
            // so 8 GiB GPUs keep `pb = 2048` with ~40 L1 slots/layer instead of shrinking L1 to 29 slots.
            let n_moe_u = moe_layer_bytes.len() as u64;
            let max_exp_b = moe_layer_bytes
                .iter()
                .map(|&b| b / cfg.n_expert.max(1) as u64)
                .max()
                .unwrap_or(1)
                .max(1);
            let avail_for_all = free_vram_pre_scratch.saturating_sub(reserve).saturating_sub(trunk_non_exp);
            [(4096usize, 36u64), (2048, 28), (1024, 24), (512, 16)]
                .into_iter()
                .find(|&(cand, min_slots)| {
                    let min_l1_plus_stream = n_moe_u * (min_slots * max_exp_b + (1u64 << 20)) + (128u64 << 20);
                    avail_for_all >= scratch_bytes_for(cand) + min_l1_plus_stream
                })
                .map_or(1024, |(cand, _)| cand)
        } else {
            1024
        };
        let dense_pb = pb.min(MAX_DENSE_BT);
        let moe_pb = pb.min(MAX_MOE_BT);

        // Scratch buffers
        let mk = |n_f32: usize| -> Result<Buffer, EngineError> {
            ctx.create_device_buffer((n_f32.max(1) * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };

        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let pt_bytes: &[u8] = bytemuck::cast_slice(&pt_vec);
        let pt = ctx
            .create_device_buffer(pt_bytes.len().max(4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        ctx.upload(&pt, 0, pt_bytes).map_err(|e| EngineError::Backend(e.to_string()))?;

        let indexer = if use_indexer {
            let full = mk(SLOT_ROWS)?;
            ctx.upload(&full, 0, bytemuck::cast_slice(&[cfg.idx_top_k as u32; SLOT_ROWS]))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            Some(Indexer {
                top: cfg.idx_top_k as u32,
                heads: cfg.idx_n_head as u32,
                dim: cfg.idx_head_dim as u32,
                score: mk(score_len)?,
                score_rows,
                stride: score_stride,
                cnt: mk(pb)?,
                full,
            })
        } else {
            None
        };
        let b = VkScratch {
            streams: mk(pb * 3 * ne)?,
            tmp: mk(pb * ne)?,
            cur: mk(pb * ne)?,
            shortcut: mk(pb * ne)?,
            upd: mk(pb * ne)?,
            q: mk(pb * q_max)?,
            k: mk(pb * k_max)?,
            v: mk(pb * v_max)?,
            qkv_raw: mk(pb * conv_w)?,
            qkv_conv: mk(pb * conv_w)?,
            alpha: mk(pb * cfg.ssm_n_group)?,
            beta: mk(pb * beta_w)?,
            gdp_out: mk(pb * hv_w)?,
            gdp_gate: mk(pb * hv_w)?,
            attn_out: mk(pb * cfg.n_head * cfg.head_dim)?,
            ffn_mid: mk(dense_pb * max_ff)?,
            r_logits: mk(pb * cfg.n_expert)?,
            top_ids: mk(pb * cfg.n_used)?,
            top_w: mk(pb * cfg.n_used)?,
            moe_list: mk(cfg.n_expert + cfg.n_expert * moe_pb)?,
            cache_ids: mk(pb * cfg.n_used)?,
            cache_misses: mk(1 + pb * cfg.n_used * 2)?,
            lat_in: mk(pb * cfg.moe_latent)?,
            lat_out: mk(pb * cfg.moe_latent)?,
            e_up: mk(moe_pb * cfg.n_used * max_ff_exp)?,
            e_tmp: mk(moe_pb * cfg.n_used * cfg.moe_latent)?,
            sh_mid: mk(pb * max_ff_exp)?,
            sh_out: mk(pb * ne)?,
            logits: mk(SLOT_ROWS.max(5) * cfg.n_vocab)?,
            argmax_out: mk(8)?,
            pt,
            indexer,
        };

        // Re-query exact remaining VRAM after `VkScratch` allocation for MoE experts & caches.
        let tel_after = crate::gpu_mem::amd_telemetry(&ctx);
        let free_vram = match &tel_after {
            Some(t) if t.is_apu() => t.effective_free_bytes(),
            Some(t) => t.vram_total_bytes.saturating_sub(t.vram_used_bytes),
            None => crate::gpu_mem::free_vram(&ctx).unwrap_or(ctx.vram_bytes()),
        };
        let free_gtt = if uma { 0 } else { crate::gpu_mem::free_gtt(&ctx) };
        let gtt_reserve = crate::gpu_mem::host_reserve(768); // keep GTT headroom for command submission & staging
        let moe_list_chunk_bytes = ((cfg.n_expert + cfg.n_expert * moe_pb) * 4) as u64;
        let exp_budget = free_vram
            .saturating_sub(reserve)
            .saturating_sub(trunk_non_exp)
            .saturating_sub(moe_list_chunk_bytes);
        let gtt_budget = free_gtt.saturating_sub(gtt_reserve);
        let n_moe = moe_layer_indices.len();

        // First-fit baseline check: 0 = VRAM, 1 = GTT, 2 = CPU-mmap, 3 = DiskCached.
        let mut tier = vec![2u8; n_moe];
        let mut vram_left = exp_budget;
        for (j, &b) in moe_layer_bytes.iter().enumerate() {
            if b <= vram_left {
                tier[j] = 0;
                vram_left -= b;
            }
        }
        let mut gtt_left = gtt_budget;
        for (j, &b) in moe_layer_bytes.iter().enumerate() {
            if tier[j] == 2 && b <= gtt_left {
                tier[j] = 1;
                gtt_left -= b;
            }
        }
        let baseline_cpu = tier.iter().filter(|&&x| x == 2).count();
        let use_disk_cached = n_moe > 0
            && (disk_mode == DiskCacheMode::Force || (disk_mode == DiskCacheMode::Auto && baseline_cpu > 0))
            && tier.iter().any(|&x| x != 0);

        let mut stream_bytes: u64 = 0;
        let mut stream_slice_max: u64 = 0;
        let mut cache_slots: usize = 0;
        if use_disk_cached {
            // Option A: prioritize uniform L1 VRAM `ExpertCache` across DiskCached layers (0 MiB GTT).
            // Only keep `r` resident layers if the remaining `n_moe - r` DiskCached layers still get >= target_slots.
            let target_slots = 32usize.max(cfg.n_used);
            let max_exp_bytes = moe_layer_bytes
                .iter()
                .map(|&b| b / cfg.n_expert.max(1) as u64)
                .max()
                .unwrap_or(1)
                .max(1);
            // Stream buffer for DiskCached prefill (discrete GPU staging or low-RAM chunk fallback): default cap 128 MiB
            // so maximum leftover VRAM goes to L1 decode cache slots (+2 slots/layer on 8 GiB GPUs).
            let want_stream = std::env::var("OCAK_NEMOCHONK_STREAM").map_or(true, |v| v != "0");
            let mut tensor_max = 0u64;
            let mut slice_max = 0u64;
            for &i in &moe_layer_indices {
                for s in ["ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    if let Some((_, ne, nb)) = exp_meta(&format!("blk.{i}.{s}")) {
                        tensor_max = tensor_max.max(nb);
                        slice_max = slice_max.max(nb / ne[2].max(1));
                    }
                }
            }
            let stream_cap = std::env::var("OCAK_NEMOCHONK_STREAM_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(128u64 << 20, |mb| mb << 20);
            let calc_stream = |avail: u64| -> u64 {
                if !want_stream || slice_max == 0 {
                    return 0;
                }
                let want = tensor_max.min(avail).min(stream_cap);
                let n = want / slice_max;
                if n >= 32 {
                    n * slice_max
                } else {
                    0
                }
            };

            let mut best: Option<(usize, usize, u64)> = None;
            for r in (0..n_moe).rev() {
                let res_b: u64 = moe_layer_bytes[..r].iter().sum();
                if res_b >= exp_budget {
                    continue;
                }
                let disk_n = (n_moe - r) as u64;
                let rem0 = exp_budget - res_b;
                // Only take stream buffer if leaving it still allows >= n_used L1 slots/layer.
                let sb = calc_stream(rem0);
                let sb = if rem0.saturating_sub(sb) / disk_n / max_exp_bytes >= cfg.n_used as u64 {
                    sb
                } else {
                    0
                };
                let rem = rem0 - sb;
                // Reserve ~1 MiB per layer for ExpertCache state buffers & Vulkan alignment slack.
                let state_overhead = disk_n * (1u64 << 20);
                let slots = ((rem.saturating_sub(state_overhead) / disk_n / max_exp_bytes) as usize).min(cfg.n_expert.saturating_sub(1));
                if slots >= target_slots {
                    best = Some((r, slots, sb));
                    break;
                }
                if r == 0 && slots >= cfg.n_used {
                    best = Some((0, slots, sb));
                }
            }

            if let Some((r, slots, sb)) = best {
                tier.fill(3);
                for x in &mut tier[..r] {
                    *x = 0;
                }
                cache_slots = slots;
                stream_bytes = sb;
                stream_slice_max = slice_max;
                vram_left = 0;
            } else {
                // Not enough VRAM for even `n_used` L1 slots/layer -> fall back to baseline 3-tier placement.
                eprintln!(
                    "ocak: nemochonk vk: DiskCached skipped (exp_budget={} MiB too small for {} slots x {} layers); using baseline placement",
                    exp_budget >> 20,
                    cfg.n_used,
                    n_moe
                );
            }
        }

        let count = |t: u8| tier.iter().filter(|&&x| x == t).count();
        let (gtt_moe, cpu_moe, disk_moe) = (count(1), count(2), count(3));
        if split_manifest.is_some() && cpu_moe > 0 {
            return Err(EngineError::Unsupported(
                "nemochonk: not enough free VRAM to run a split model; free some, use a smaller context, or restore the whole \
                 model with `ocak split-experts --restore`"
                    .into(),
            ));
        }
        // CPU layers stream a chunk in one go, through buffers that hold `MAX_MOE_BT` tokens.
        let pb = if cpu_moe > 0 { pb.min(MAX_MOE_BT) } else { pb };
        if disk_moe == 0 {
            // Leftover VRAM goes first to the prefill stream buffer when some layers run on the CPU: up to the largest
            // CPU-tier expert tensor, in whole experts of the largest slice, and only if it holds a useful range (32).
            (stream_bytes, stream_slice_max) = if cpu_moe > 0 && std::env::var("OCAK_NEMOCHONK_STREAM").map_or(true, |v| v != "0") {
                let (mut tensor_max, mut slice_max) = (0u64, 0u64);
                for (j, &i) in moe_layer_indices.iter().enumerate() {
                    if tier[j] != 2 {
                        continue;
                    }
                    for s in ["ffn_up_exps.weight", "ffn_down_exps.weight"] {
                        if let Some(t) = g.tensor(&format!("blk.{i}.{s}")) {
                            tensor_max = tensor_max.max(t.n_bytes);
                            slice_max = slice_max.max(t.n_bytes / t.ne[2].max(1));
                        }
                    }
                }
                // `OCAK_NEMOCHONK_STREAM_MB` caps it (less VRAM, more ranges per tensor).
                let cap = std::env::var("OCAK_NEMOCHONK_STREAM_MB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .map_or(u64::MAX, |mb| mb << 20);
                let want = tensor_max.min(vram_left).min(cap);
                match want.checked_div(slice_max) {
                    Some(n) if n >= 32 => (n * slice_max, slice_max),
                    _ => (0, 0),
                }
            } else {
                (0, 0)
            };
            vram_left -= stream_bytes;
            // Spend leftover VRAM budget on per-layer ExpertCache LRU slots for GTT MoE layers (only when every routed
            // expert of a token fits: ExpertCache needs at least n_used slots).
            let per_exp_bytes = (0..n_moe)
                .filter(|&j| tier[j] == 1)
                .map(|j| moe_layer_bytes[j] / cfg.n_expert.max(1) as u64)
                .max()
                .unwrap_or(0);
            let raw_slots: usize = if gtt_moe > 0 && per_exp_bytes > 0 {
                ((vram_left / gtt_moe as u64 / per_exp_bytes) as usize).min(cfg.n_expert)
            } else {
                0
            };
            // Only enable the LRU cache when enough slots fit to get real hits (>= 1/8 of experts, e.g. 64 of 512).
            // A tiny cache (e.g. 16/512 slots) thrashes every token and wastes GPU time in moe_cache_fill.
            let min_useful_slots = (cfg.n_expert / 8).max(cfg.n_used);
            cache_slots = if raw_slots >= min_useful_slots { raw_slots } else { 0 };
        }

        // Build DiskExpertStore + miss staging buffer when any layer uses `DiskCached` (or when loading a split
        // backbone that needs `.ocak-exp` to upload VRAM/GTT-resident MoE layers too).
        let (disk_store, miss_stage, miss_stage_cap, miss_stage_stride) = if disk_moe > 0 || split_manifest.is_some() {
            let mut max_exp_bytes = 0usize;
            for (j, &il) in moe_layer_indices.iter().enumerate() {
                if tier[j] == 3 {
                    let (_, _, ub) = exp_meta(&format!("blk.{il}.ffn_up_exps.weight"))
                        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing blk.{il}.ffn_up_exps.weight")))?;
                    let (_, _, db) = exp_meta(&format!("blk.{il}.ffn_down_exps.weight"))
                        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing blk.{il}.ffn_down_exps.weight")))?;
                    let e_b = ((ub + db) / cfg.n_expert.max(1) as u64) as usize;
                    max_exp_bytes = max_exp_bytes.max(e_b);
                }
            }
            let policy = DiskExpertStore::configured_policy();
            let ds = if let Some(manifest) = split_manifest.as_ref() {
                let mut active = vec![false; cfg.n_layer];
                let mut on_disk = active.clone();
                for (j, &il) in moe_layer_indices.iter().enumerate() {
                    active[il] = true;
                    on_disk[il] = tier[j] == 3;
                }
                DiskExpertStore::from_split_sidecar(manifest, &active, &on_disk, policy)?
            } else {
                let mut disk_layer_tensors: Vec<Option<[&TensorInfo; 2]>> = vec![None; cfg.n_layer];
                for (j, &il) in moe_layer_indices.iter().enumerate() {
                    if tier[j] == 3 {
                        let u_ti = req_t(&g, &format!("blk.{il}.ffn_up_exps.weight"))?;
                        let d_ti = req_t(&g, &format!("blk.{il}.ffn_down_exps.weight"))?;
                        disk_layer_tensors[il] = Some([u_ti, d_ti]);
                    }
                }
                DiskExpertStore::from_gguf_pairs_with_policy(&g, &disk_layer_tensors, policy)?
            };
            if disk_moe > 0 {
                let stride = max_exp_bytes.next_multiple_of(4096);
                // Size miss staging for up to 2x n_used (20 experts ~44 MiB) so multi-token speculative verify
                // uploads its deduplicated misses in a single submit without mid-layer GPU waits.
                let cap = (cfg.n_used * 2).clamp(1, 24);
                let ms = ctx
                    .create_shared_buffer((cap * stride).max(4096) as u64)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                eprintln!(
                    "ocak: nemochonk DiskCached: L2 RAM={} MiB ({}, max={} MiB, reserve={} MiB), direct_io={} (prefill={}), sidecar={} (split={}), miss_stage={} MiB",
                    ds.l2_capacity_bytes() >> 20,
                    if policy.dynamic { "elastic" } else { "fixed" },
                    policy.max_bytes >> 20,
                    policy.reserve_bytes >> 20,
                    ds.is_direct_io(),
                    ds.is_prefill_direct_io(),
                    ds.has_sidecar(),
                    ds.is_split_backbone(),
                    ((cap * stride) >> 20).max(1)
                );
                (Some(ds), Some(ms), cap, stride)
            } else {
                (Some(ds), None, 0, 0)
            }
        } else {
            (None, None, 0, 0)
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut cpu_l1: Vec<Option<CpuL1Cache>> = (0..cfg.n_layer).map(|_| None).collect();
        let mut gdp_idx = 0usize;
        let mut mqa_idx = 0usize;
        let mut moe_seen = 0usize;

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let attn_norm = upload_f32(&ctx, &req_f32_vec(&g, &p("attn_norm.weight"))?)?;
            let hc_attn_read = req_arr3(&g, &p("hc_attn_read.weight"))?;
            let hc_attn_write = req_arr3(&g, &p("hc_attn_write.weight"))?;
            let hc_attn_mix = req_arr9(&g, &p("hc_attn_mix.weight"))?;

            let mixer = if cfg.is_recr(i) {
                let ssm_a_vec = g
                    .tensor(&p("ssm_a.weight"))
                    .or_else(|| g.tensor(&p("ssm_a")))
                    .map(|ti| g.tensor_to_f32(ti))
                    .ok_or_else(|| EngineError::Unsupported(format!("missing {}", p("ssm_a"))))?;
                let m = VkMixer::Gdp {
                    wq: upload_weight(&ctx, &g, req_t(&g, &p("attn_q.weight"))?, false)?,
                    wk: upload_weight(&ctx, &g, req_t(&g, &p("attn_k.weight"))?, false)?,
                    wv: upload_weight(&ctx, &g, req_t(&g, &p("attn_v.weight"))?, false)?,
                    wo: upload_weight(&ctx, &g, req_t(&g, &p("attn_output.weight"))?, false)?,
                    wg: upload_weight(&ctx, &g, req_t(&g, &p("attn_gate.weight"))?, false)?,
                    ssm_conv1d: upload_f32(&ctx, &req_f32_vec(&g, &p("ssm_conv1d.weight"))?)?,
                    ssm_alpha: upload_weight(&ctx, &g, req_t(&g, &p("ssm_alpha.weight"))?, false)?,
                    ssm_beta: upload_weight(&ctx, &g, req_t(&g, &p("ssm_beta.weight"))?, false)?,
                    ssm_a: upload_f32(&ctx, &ssm_a_vec)?,
                    ssm_dt_b: upload_f32(&ctx, &req_f32_vec(&g, &p("ssm_dt.bias"))?)?,
                    ssm_norm: upload_f32(&ctx, &req_f32_vec(&g, &p("ssm_norm.weight"))?)?,
                    gdp_idx,
                };
                gdp_idx += 1;
                m
            } else {
                let m = VkMixer::Mqa {
                    wq: upload_weight(&ctx, &g, req_t(&g, &p("attn_q.weight"))?, false)?,
                    wk: upload_weight(&ctx, &g, req_t(&g, &p("attn_k.weight"))?, false)?,
                    wv: upload_weight(&ctx, &g, req_t(&g, &p("attn_v.weight"))?, false)?,
                    wo: upload_weight(&ctx, &g, req_t(&g, &p("attn_output.weight"))?, false)?,
                    mqa_idx,
                    idx: if use_indexer {
                        let vec = |s: &str| upload_f32(&ctx, &req_f32_vec(&g, &p(s))?);
                        let mat = |s: &str| upload_weight(&ctx, &g, req_t(&g, &p(s))?, false);
                        Some(MqaIndexer {
                            q_norm: [vec("indexer.q_norm.weight")?, vec("indexer.q_norm.bias")?],
                            k_norm: [vec("indexer.k_norm.weight")?, vec("indexer.k_norm.bias")?],
                            q_b: mat("indexer.attn_q_b.weight")?,
                            key: mat("indexer.attn_k.weight")?,
                            proj: mat("indexer.proj.weight")?,
                        })
                    } else {
                        None
                    },
                };
                mqa_idx += 1;
                m
            };

            let ffn = if cfg.n_ff[i] == 0 && cfg.n_ff_exp[i] == 0 {
                VkFfn::None
            } else if cfg.n_ff_exp[i] == 0 {
                VkFfn::Dense {
                    ffn_norm: upload_f32(&ctx, &req_f32_vec(&g, &p("ffn_norm.weight"))?)?,
                    hc_read: req_arr3(&g, &p("hc_ffn_read.weight"))?,
                    hc_write: req_arr3(&g, &p("hc_ffn_write.weight"))?,
                    hc_mix: req_arr9(&g, &p("hc_ffn_mix.weight"))?,
                    up: upload_weight(&ctx, &g, req_t(&g, &p("ffn_up.weight"))?, false)?,
                    down: upload_weight(&ctx, &g, req_t(&g, &p("ffn_down.weight"))?, false)?,
                }
            } else {
                let idx_moe = moe_seen;
                moe_seen += 1;
                let storage = if tier[idx_moe] == 3 {
                    let (u_ggml, u_ne, u_nb) = exp_meta(&p("ffn_up_exps.weight"))
                        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing {}", p("ffn_up_exps.weight"))))?;
                    let (d_ggml, d_ne, d_nb) = exp_meta(&p("ffn_down_exps.weight"))
                        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing {}", p("ffn_down_exps.weight"))))?;
                    let up_ty = WType::from_ggml(u_ggml).map_err(|e| EngineError::Unsupported(e.to_string()))?;
                    let down_ty = WType::from_ggml(d_ggml).map_err(|e| EngineError::Unsupported(e.to_string()))?;
                    let u_slice = u_nb / cfg.n_expert.max(1) as u64;
                    let d_slice = d_nb / cfg.n_expert.max(1) as u64;
                    let cache = ExpertCache::new(&ctx, &[u_slice, d_slice], cfg.n_expert, cache_slots).ok_or_else(|| {
                        EngineError::Backend(format!(
                            "nemochonk: failed to allocate L1 ExpertCache ({cache_slots} slots) for layer {i}"
                        ))
                    })?;
                    cpu_l1[i] = Some(CpuL1Cache::new(cfg.n_expert, cache.slots as usize));
                    MoeStorage::DiskCached {
                        up_ty,
                        up_k: u_ne[0] as u32,
                        up_m: u_ne[1] as u32,
                        down_ty,
                        down_k: d_ne[0] as u32,
                        down_m: d_ne[1] as u32,
                        u_slice,
                        d_slice,
                        cache,
                    }
                } else if tier[idx_moe] == 2 {
                    MoeStorage::Cpu {
                        up_ti: req_t(&g, &p("ffn_up_exps.weight"))?.clone(),
                        down_ti: req_t(&g, &p("ffn_down_exps.weight"))?.clone(),
                    }
                } else {
                    let gtt = tier[idx_moe] == 1;
                    let ((up_exps, u_slice, u_gtt), (down_exps, d_slice, d_gtt)) = if split_manifest.is_some() {
                        let ds_ro = disk_store.as_ref().expect("split sidecar store");
                        let (u_ggml, u_ne, _) = exp_meta(&p("ffn_up_exps.weight"))
                            .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing {}", p("ffn_up_exps.weight"))))?;
                        let (d_ggml, d_ne, _) = exp_meta(&p("ffn_down_exps.weight"))
                            .ok_or_else(|| EngineError::Unsupported(format!("nemochonk: missing {}", p("ffn_down_exps.weight"))))?;
                        let u_raw = ds_ro.read_sidecar_tensor(i, 0)?;
                        let d_raw = ds_ro.read_sidecar_tensor(i, 1)?;
                        (
                            upload_experts_raw(&ctx, u_ggml, u_ne, &u_raw, gtt)?,
                            upload_experts_raw(&ctx, d_ggml, d_ne, &d_raw, gtt)?,
                        )
                    } else {
                        (
                            upload_experts(&ctx, &g, req_t(&g, &p("ffn_up_exps.weight"))?, gtt)?,
                            upload_experts(&ctx, &g, req_t(&g, &p("ffn_down_exps.weight"))?, gtt)?,
                        )
                    };
                    let in_gtt = u_gtt || d_gtt;
                    let cache = if in_gtt && cache_slots > 0 {
                        ExpertCache::new(&ctx, &[u_slice, d_slice], cfg.n_expert, cache_slots)
                    } else {
                        None
                    };
                    MoeStorage::Gpu {
                        up_exps,
                        down_exps,
                        u_slice,
                        d_slice,
                        in_gtt,
                        cache,
                    }
                };
                VkFfn::Moe {
                    ffn_norm: upload_f32(&ctx, &req_f32_vec(&g, &p("ffn_norm.weight"))?)?,
                    hc_read: req_arr3(&g, &p("hc_ffn_read.weight"))?,
                    hc_write: req_arr3(&g, &p("hc_ffn_write.weight"))?,
                    hc_mix: req_arr9(&g, &p("hc_ffn_mix.weight"))?,
                    hc_moe_read: req_arr3(&g, &p("hc_moe_read.weight"))?,
                    pre_exp_norm: upload_f32(&ctx, &req_f32_vec(&g, &p("ffn_pre_exp_norm.weight"))?)?,
                    gate_inp: upload_weight(&ctx, &g, req_t(&g, &p("ffn_gate_inp.weight"))?, false)?,
                    exp_probs_b: upload_f32(&ctx, &req_f32_vec(&g, &p("exp_probs_b.bias"))?)?,
                    latent_down: upload_weight(&ctx, &g, req_t(&g, &p("ffn_latent_down.weight"))?, false)?,
                    latent_up: upload_weight(&ctx, &g, req_t(&g, &p("ffn_latent_up.weight"))?, false)?,
                    routed_norm: upload_f32(&ctx, &req_f32_vec(&g, &p("ffn_routed_norm.weight"))?)?,
                    storage,
                    up_shexp: upload_weight(&ctx, &g, req_t(&g, &p("ffn_up_shexp.weight"))?, false)?,
                    down_shexp: upload_weight(&ctx, &g, req_t(&g, &p("ffn_down_shexp.weight"))?, false)?,
                    n_ff_exp: cfg.n_ff_exp[i] as u32,
                }
            };

            layers.push(VkLayer {
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn,
            });
        }

        // Allocate the optional prefill stream buffer, capping against live post-upload free VRAM in baseline mode
        // and shrinking gracefully on fragmentation instead of failing load with ERROR_OUT_OF_DEVICE_MEMORY.
        let stream = if stream_bytes > 0 && stream_slice_max > 0 {
            let capped = if disk_moe == 0 {
                let live_free = match crate::gpu_mem::amd_telemetry(&ctx) {
                    Some(t) => Some(t.vram_total_bytes.saturating_sub(t.vram_used_bytes)),
                    None => crate::gpu_mem::free_vram(&ctx),
                };
                match live_free {
                    Some(f) => stream_bytes.min(f.saturating_sub(reserve)),
                    None => stream_bytes,
                }
            } else {
                stream_bytes
            };
            let mut n = capped / stream_slice_max;
            let mut got = None;
            while n >= 32 {
                if let Ok(buf) = ctx.create_device_buffer(n * stream_slice_max) {
                    got = Some(buf);
                    break;
                }
                let next = (n * 3) / 4;
                n = if next < n { next } else { n.saturating_sub(1) };
            }
            got
        } else {
            None
        };
        let actual_stream_bytes = stream.as_ref().map_or(0, Buffer::size);
        let (mut actual_vram_moe, mut actual_gtt_moe, mut actual_disk_moe, mut actual_cpu_moe) = (0usize, 0usize, 0usize, 0usize);
        for l in &layers {
            if let VkFfn::Moe { storage, .. } = &l.ffn {
                match storage {
                    MoeStorage::Gpu { in_gtt: false, .. } => actual_vram_moe += 1,
                    MoeStorage::Gpu { in_gtt: true, .. } => actual_gtt_moe += 1,
                    MoeStorage::DiskCached { .. } => actual_disk_moe += 1,
                    MoeStorage::Cpu { .. } => actual_cpu_moe += 1,
                }
            }
        }
        eprintln!(
            "ocak: nemochonk vk: {} layers ({} GDP, {} MQA, {} MoE: {} VRAM + {} GTT{} + {} DiskCached{} + {} CPU-mmap{}), max_ctx={}, pb={}",
            cfg.n_layer,
            cfg.n_gdp_layers(),
            cfg.n_mqa_layers(),
            n_moe,
            actual_vram_moe,
            actual_gtt_moe,
            if actual_gtt_moe > 0 {
                format!(" [{cache_slots} LRU slots/layer]")
            } else {
                String::new()
            },
            actual_disk_moe,
            if actual_disk_moe > 0 {
                format!(" [{cache_slots} L1 slots/layer]")
            } else {
                String::new()
            },
            actual_cpu_moe,
            if actual_stream_bytes > 0 {
                format!(", {} MiB prefill stream", actual_stream_bytes >> 20)
            } else {
                String::new()
            },
            max_ctx,
            pb
        );
        let moe_list_chunk = match ctx.create_device_buffer(moe_list_chunk_bytes) {
            Ok(b) => b,
            Err(_) => ctx
                .create_gtt_buffer(moe_list_chunk_bytes)
                .map_err(|e| EngineError::Backend(e.to_string()))?,
        };
        let mut disk_expert_bytes: u64 = 0;
        let mut l1_disk_bytes: u64 = 0;
        let mut cpu_mmap_expert_bytes: u64 = 0;
        for l in &layers {
            match &l.ffn {
                VkFfn::Moe {
                    storage: MoeStorage::DiskCached {
                        u_slice, d_slice, cache, ..
                    },
                    ..
                } => {
                    let exp_b = *u_slice + *d_slice;
                    disk_expert_bytes += exp_b * cfg.n_expert as u64;
                    l1_disk_bytes += exp_b * cache.slots as u64;
                }
                VkFfn::Moe {
                    storage: MoeStorage::Cpu { up_ti, down_ti },
                    ..
                } => {
                    cpu_mmap_expert_bytes += up_ti.n_bytes + down_ti.n_bytes;
                }
                _ => {}
            }
        }
        let l2_max_bytes: u64 = if disk_store.is_some() {
            DiskExpertStore::configured_policy().max_bytes
        } else {
            0
        };
        let off_gpu_expert_bytes = disk_expert_bytes + cpu_mmap_expert_bytes;
        let cpu_ram_backed = if cpu_mmap_expert_bytes > 0 {
            let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
            if avail == 0 {
                cpu_mmap_expert_bytes
            } else {
                avail
            }
        } else {
            0
        };
        let ram_backed_bytes = l1_disk_bytes + l2_max_bytes + cpu_ram_backed;
        let mtp = if crate::nemochonk_mtp::should_enable_mtp(off_gpu_expert_bytes, ram_backed_bytes) {
            crate::nemochonk_mtp::NemoChonkMtp::try_load(&g, &cfg, max_ctx)
        } else {
            if let Some((p, _)) = g.tensor("token_embd.weight").and_then(|t| g.tensor_file_location(t)) {
                if crate::nemochonk_mtp::find_mtp_file(p).is_some() {
                    let cov = (ram_backed_bytes as f64 * 100.0 / off_gpu_expert_bytes.max(1) as f64).min(100.0);
                    if std::env::var("OCAK_NEMOCHONK_MTP").is_ok() {
                        eprintln!(
                            "ocak: nemochonk MTP auto-skipped on NVMe-bound experts (L1+RAM covers {cov:.0}% of off-GPU experts; set OCAK_NEMOCHONK_MTP=1 to force)"
                        );
                    } else {
                        eprintln!("ocak: nemochonk MTP drafter found, not used by default (OCAK_NEMOCHONK_MTP=auto or 1 turns it on)");
                    }
                }
            }
            None
        };
        let lookahead_mode = if actual_disk_moe > 0 {
            LookaheadMode::from_env()
        } else {
            LookaheadMode::Off
        };
        let lookahead_k = std::env::var("OCAK_EXPERT_LOOKAHEAD_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 4);
        let across_none_on = !matches!(
            std::env::var("OCAK_EXPERT_LOOKAHEAD_ACROSS_NONE").as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        );
        let mut lookahead_plans: Vec<Option<LookaheadPlan>> = vec![None; cfg.n_layer];
        let mut n_la_consec = 0usize;
        let mut n_la_none = 0usize;
        if lookahead_mode != LookaheadMode::Off {
            for li in 0..cfg.n_layer {
                let VkFfn::Moe {
                    hc_mix: ffn_mix,
                    hc_write: ffn_write,
                    storage: MoeStorage::DiskCached { .. },
                    ..
                } = &layers[li].ffn
                else {
                    continue;
                };
                if li + 1 < cfg.n_layer {
                    if let VkFfn::Moe {
                        hc_moe_read: next_r,
                        storage: MoeStorage::DiskCached { .. },
                        ..
                    } = &layers[li + 1].ffn
                    {
                        lookahead_plans[li] = Some(LookaheadPlan {
                            next_li: li + 1,
                            eff_read: fold_hc3_read(*next_r, *ffn_mix),
                            sh_alpha: dot3(*next_r, *ffn_write),
                            across_none: false,
                        });
                        n_la_consec += 1;
                    } else if across_none_on && matches!(layers[li + 1].ffn, VkFfn::None) && li + 2 < cfg.n_layer {
                        if let VkFfn::Moe {
                            hc_moe_read: next_r,
                            storage: MoeStorage::DiskCached { .. },
                            ..
                        } = &layers[li + 2].ffn
                        {
                            let r_mid = fold_hc3_read(*next_r, layers[li + 1].hc_attn_mix);
                            lookahead_plans[li] = Some(LookaheadPlan {
                                next_li: li + 2,
                                eff_read: fold_hc3_read(r_mid, *ffn_mix),
                                sh_alpha: dot3(r_mid, *ffn_write),
                                across_none: true,
                            });
                            n_la_none += 1;
                        }
                    }
                }
            }
        }
        let (pred_ids, pred_w) = if n_la_consec + n_la_none > 0 {
            let bytes = ((cfg.n_used.max(1) * 4) as u64).next_multiple_of(64);
            let pids = ctx.create_shared_buffer(bytes).ok();
            let pw = ctx.create_shared_buffer(bytes).ok();
            if pids.is_some() && pw.is_some() {
                eprintln!(
                    "ocak: nemochonk Lookahead: mode={:?}, K={}, transitions={} ({} consecutive + {} across-None)",
                    lookahead_mode,
                    lookahead_k,
                    n_la_consec + n_la_none,
                    n_la_consec,
                    n_la_none
                );
            }
            (pids, pw)
        } else {
            (None, None)
        };
        let lookahead_gate = vec![(0u32, 0u32, 0u32); cfg.n_layer];
        let prune_cfg = L3PruneCfg::from_env();
        if prune_cfg.enabled() && actual_disk_moe > 0 {
            eprintln!(
                "ocak: nemochonk L3 tail pruning: share<{:.3}, max_drop={}, min_keep={}, renorm={} (lossy, opt-in)",
                prune_cfg.share_thresh, prune_cfg.max_drop, prune_cfg.min_keep, prune_cfg.renorm
            );
        }
        let mut exec = Self {
            g,
            ctx,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            last_mtp_hidden: vec![0.0; cfg.n_embd],
            mtp,
            ver: None,
            ver_cap: 0,
            ver_active: false,
            ver_bt: 0,
            ver_logits: Vec::new(),
            ver_argmax: Vec::new(),
            ver_hiddens: Vec::new(),
            collect_from: None,
            collected: Vec::new(),
            no_prefill_bufs: false,
            noted_pieces: false,
            row_logits: Vec::new(),
            prof: std::env::var("OCAK_NEMOCHONK_PROF").is_ok_and(|v| v != "0").then_some([0.0; 5]),
            stream,
            moe_list_chunk,
            disk_store,
            cpu_l1,
            miss_stage,
            miss_stage_cap,
            miss_stage_stride,
            lookahead_mode,
            lookahead_k,
            lookahead_plans,
            lookahead_gate,
            pred_ids,
            pred_w,
            prune_cfg,
            prune_stats: L3PruneStats::default(),
            stream_host_buf: Vec::new(),
            cfg,
            max_ctx,
            pb,
            tok_embd,
            output_norm,
            hc_head_read,
            output,
            layers,
            seq,
            rows: Vec::new(),
            b,
        };
        exec.reset_recurrent()?;
        // Warm the remaining CPU-mmap MoE layers into the OS page cache in the background after VRAM/GTT
        // allocations settle, so short-prompt decode avoids cold random NVMe page faults.
        #[cfg(unix)]
        if cpu_moe > 0 && std::env::var("OCAK_NEMOCHONK_WARM_CPU").map_or(true, |v| v != "0") {
            let mut cpu_tis: Vec<TensorInfo> = Vec::with_capacity(cpu_moe * 2);
            for l in &exec.layers {
                if let VkFfn::Moe {
                    storage: MoeStorage::Cpu { up_ti, down_ti },
                    ..
                } = &l.ffn
                {
                    cpu_tis.push(up_ti.clone());
                    cpu_tis.push(down_ti.clone());
                }
            }
            exec.g.will_need(cpu_tis);
        }
        Ok(exec)
    }

    fn record_proj(rec: &mut ocak_vk::Recorder<'_>, w: &WeightBuf, x: &Buffer, y: &Buffer, y_off: u64, bt: u32) {
        Self::record_proj_off(rec, w, x, 0, y, y_off, bt);
    }

    fn record_proj_off(rec: &mut ocak_vk::Recorder<'_>, w: &WeightBuf, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, bt: u32) {
        if bt == 1 {
            rec.qmv(w.ty, &w.buf, 0, x, x_off, y, y_off, w.k, w.m);
        } else {
            rec.qmm(w.ty, &w.buf, 0, x, x_off, y, y_off, w.k, w.m, bt);
        }
    }

    /// Stores the indexer keys of the rows in `cur` and, for those past `top` tokens, leaves the positions to attend in
    /// `qkv_conv` (`top` ids per row) and `Indexer::cnt`. `seqs`: see `run_chunk_inner`. Borrows `gdp_out` (raw keys),
    /// `qkv_raw` (normed input), `gdp_gate` (queries) and `beta` (head weights) from the linear layers.
    fn record_indexer(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        ix: &Indexer,
        w: &MqaIndexer,
        mqa_idx: usize,
        seqs: &[(&crate::seq_store::SeqSet, u32)],
        pos0: u32,
        bt: u32,
    ) {
        let (b, ln_eps) = (&self.b, self.cfg.ln_eps);
        let key_at = self.cfg.n_mqa_layers() + mqa_idx;
        // (keys, first position, first row, rows) of every sequence.
        let parts: Vec<(&Buffer, u32, u32, u32)> = match seqs {
            [] => vec![(&self.seq.work.kv[key_at], pos0, 0, bt)],
            s => s
                .iter()
                .enumerate()
                .map(|(t, (s, pos))| (&s.kv[key_at], *pos, t as u32, 1))
                .collect(),
        };
        let sparse = parts.iter().any(|p| p.1 + p.3 > ix.top);
        Self::record_proj(rec, &w.key, &b.cur, &b.gdp_out, 0, bt);
        if sparse {
            let ne = self.cfg.n_embd as u32;
            rec.layernorm_rows(&b.cur, 0, &w.q_norm[0], &w.q_norm[1], &b.qkv_raw, 0, ne, bt, ln_eps);
            Self::record_proj(rec, &w.proj, &b.cur, &b.beta, 0, bt);
        }
        rec.barrier();
        for &(keys, pos, row, n) in &parts {
            let x_off = row as u64 * ix.dim as u64;
            rec.layernorm_rows_f16(&b.gdp_out, x_off, &w.k_norm[0], &w.k_norm[1], keys, pos, ix.dim, n, ln_eps);
        }
        if !sparse {
            return;
        }
        Self::record_proj(rec, &w.q_b, &b.qkv_raw, &b.gdp_gate, 0, bt);
        rec.barrier();
        let pick = |score_row: u32| ocak_vk::IdxPick {
            score: &ix.score,
            score_row,
            ids: &b.qkv_conv,
            cnt: &ix.cnt,
            top: ix.top,
            n_heads: ix.heads,
            dim: ix.dim,
            stride: ix.stride,
        };
        if seqs.is_empty() {
            let mut at = 0;
            while at < bt {
                let n = ix.score_rows.min(bt - at);
                rec.idx_score_signed(&b.gdp_gate, &b.beta, parts[0].0, &pick(0), pos0 + at, at, n);
                rec.barrier();
                rec.idx_pick(&pick(0), pos0 + at, at, n);
                rec.barrier();
                at += n;
            }
        } else {
            for &(keys, pos, row, n) in &parts {
                rec.idx_score_signed(&b.gdp_gate, &b.beta, keys, &pick(row), pos, row, n);
            }
            rec.barrier();
            for &(_, pos, row, n) in parts.iter().filter(|p| p.1 + p.3 > ix.top) {
                rec.idx_pick(&pick(row), pos, row, n);
            }
            rec.barrier();
        }
    }

    fn run_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        want_hidden: bool,
        argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        let mut r = self.run_chunk_inner(tokens, pos0, want_logits, want_hidden, argmax);
        if std::mem::take(&mut self.no_prefill_bufs) {
            r = self.run_in_pieces(tokens, pos0, want_logits, want_hidden, argmax);
        }
        if r.is_err() {
            // An expert gets its slot before it is read: after a failed read the slots may not hold what the tables say.
            for l1 in self.cpu_l1.iter_mut().flatten() {
                *l1 = CpuL1Cache::new(l1.n_expert, l1.slots);
            }
            if let Some(ds) = self.disk_store.as_mut() {
                ds.discard_lookahead();
                ds.clear_pending_l2_admits();
            }
        }
        r
    }

    /// Runs a chunk that found no memory to stream the experts on the SSD in smaller pieces: one sub-batch needs one buffer
    /// instead of two, and below `STREAM_MIN_BT` tokens experts are read one by one, as in decode. Slow, but it answers.
    fn run_in_pieces(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        want_hidden: bool,
        argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        let n = if tokens.len() > MAX_MOE_BT {
            MAX_MOE_BT
        } else {
            STREAM_MIN_BT as usize - 1
        };
        if !std::mem::replace(&mut self.noted_pieces, true) {
            eprintln!("ocak: too little free memory to read the experts of a long prompt ahead: it is read in small pieces, which is slow");
        }
        let from = self.collect_from.take();
        let mut collected = Vec::new();
        let mut best = None;
        for (i, piece) in tokens.chunks(n).enumerate() {
            let (off, last) = (i * n, i * n + piece.len() == tokens.len());
            self.collect_from = from.filter(|&f| f < off + piece.len()).map(|f| f.max(off) - off);
            let collects = self.collect_from.is_some();
            best = self.run_chunk(piece, pos0 + off, want_logits && last, want_hidden && last, argmax && last)?;
            if collects {
                collected.append(&mut self.collected);
            }
        }
        self.collect_from = from;
        self.collected = collected;
        Ok(best)
    }

    fn run_chunk_inner(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        want_hidden: bool,
        argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        let bt = tokens.len() as u32;
        if bt == 0 {
            return Ok(None);
        }
        if pos0 + tokens.len() > self.max_ctx {
            return Err(EngineError::Context(format!(
                "pos {} >= max_ctx {}",
                pos0 + tokens.len() - 1,
                self.max_ctx
            )));
        }

        if self.rows.is_empty() {
            self.seq.ensure_cap(pos0 + tokens.len())?;
        }
        // GDP states and KV caches of every row's own sequence; everything else runs on all rows at once.
        let seqs = self.seq.of_rows(&self.rows);

        let ne = self.cfg.n_embd as u32;
        let eps = self.cfg.eps;
        let hd_tot = (self.cfg.ssm_n_group * self.cfg.ssm_d_state) as u32;
        let hv_tot = self.cfg.ssm_d_inner as u32;
        let r_steps = self.cfg.ssm_r as u32;
        let conv_ch = self.cfg.gdp_conv_channels() as u32;
        let k_conv = self.cfg.ssm_d_conv as u32;
        let n_exp = self.cfg.n_expert as u32;
        let n_used = self.cfg.n_used as u32;
        let ld = self.cfg.moe_latent as u32;
        let bias_mode = if self.cfg.router_bias_on_logits { 2u32 } else { 1u32 };

        let t_start = std::time::Instant::now();
        let prewarm_on = !matches!(std::env::var("OCAK_EXPERT_PREWARM").as_deref(), Ok("0") | Ok("off") | Ok("false"));
        let min_pf_bufs = if bt > MAX_MOE_BT as u32 { 2 } else { 1 };
        let force_sc_pf = matches!(
            std::env::var("OCAK_EXPERT_SIDECAR_PREFILL").as_deref(),
            Ok("1") | Ok("on") | Ok("true")
        );
        let disk_layers: Vec<usize> = if bt >= STREAM_MIN_BT {
            self.layers
                .iter()
                .enumerate()
                .filter_map(|(il, l)| {
                    matches!(
                        l.ffn,
                        VkFfn::Moe {
                            storage: MoeStorage::DiskCached { .. },
                            ..
                        }
                    )
                    .then_some(il)
                })
                .collect()
        } else {
            Vec::new()
        };
        let use_half_pf = !disk_layers.is_empty()
            && self
                .disk_store
                .as_ref()
                .is_some_and(|ds| ds.is_split_backbone() || (force_sc_pf && ds.has_sidecar()));
        let from_disk = !disk_layers.is_empty();
        let mut half_prefetcher: Option<HalfLayerPrefillPrefetcher> = if use_half_pf {
            self.disk_store
                .as_ref()
                .and_then(|ds| ds.start_prefill_prefetch_halves(&self.ctx, disk_layers.clone()))
        } else {
            None
        };
        let mut disk_prefetcher: Option<TensorPrefillPrefetcher> = if !disk_layers.is_empty() && half_prefetcher.is_none() {
            self.disk_store
                .as_ref()
                .and_then(|ds| ds.start_prefill_prefetch_tensors(&self.ctx, disk_layers, min_pf_bufs))
        } else {
            None
        };
        let tensors_fit = disk_prefetcher
            .as_ref()
            .is_some_and(|p| bt <= MAX_MOE_BT as u32 || p.is_double_buffered());
        if from_disk && half_prefetcher.is_none() && !tensors_fit && self.stream.is_none() {
            // Nothing was computed yet: `run_chunk` starts over with smaller pieces.
            self.no_prefill_bufs = true;
            return Ok(None);
        }
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);

        // 1. Embed tokens into `cur` and replicate across the 3 streams.
        rec.embed_batch(self.tok_embd.ty, &self.tok_embd.buf, tokens, &self.b.cur, 0, ne);
        rec.barrier();
        for t in 0..bt {
            let src_off = (t * ne) as u64;
            for s in 0..3u32 {
                rec.copy(&self.b.cur, src_off, &self.b.streams, ((t * 3 + s) * ne) as u64, ne);
            }
        }
        rec.barrier();

        let mut top_ids_host: Vec<u32> = if bt < STREAM_MIN_BT {
            vec![0u32; (bt * n_used) as usize]
        } else {
            Vec::new()
        };
        let want_top_w = bt == 1 && !self.ver_active && (n_used as usize) <= 32 && (self.prune_cfg.enabled() || self.prof.is_some());
        let mut top_w_host: Vec<f32> = if want_top_w { vec![0.0f32; n_used as usize] } else { Vec::new() };
        let max_group_ids = ((bt * n_used) as usize).max(crate::expert_cache::MAX_IDS_LIMIT);
        let mut l1_miss_pairs: Vec<(usize, u32)> = Vec::with_capacity(max_group_ids);
        let mut l1_slot_ids = vec![0u32; max_group_ids];
        let mut l1_miss_eids = vec![0usize; max_group_ids];
        let mut lookahead_src: Option<(usize, usize)> = None; // (src_li, target_li) for currently in-flight lookahead
        let mut la_cands: Vec<(usize, f32)> = Vec::with_capacity(n_used as usize);
        let mut la_eids: Vec<usize> = Vec::with_capacity(n_used as usize);

        for li in 0..self.cfg.n_layer {
            let l = &self.layers[li];
            let disk_overlap = bt < STREAM_MIN_BT
                && matches!(
                    l.ffn,
                    VkFfn::Moe {
                        storage: MoeStorage::DiskCached { .. },
                        ..
                    }
                );
            let mut overlap_gpu_wait_s = 0.0f64;

            if disk_overlap {
                // Phase A: NemoChonk's MoE router reads `shortcut` from the pre-mixer residual streams,
                // so we can run `shortcut -> gate_inp -> moe_topk` BEFORE the mixer, read back only
                // `top_ids` (40 B at bt=1), and then overlap the entire Mixer + Shared Expert on the GPU
                // with CPU L1 resolve + L2/L3 NVMe reads via `rec.split()`.
                if let VkFfn::Moe {
                    hc_moe_read,
                    pre_exp_norm,
                    gate_inp,
                    exp_probs_b,
                    ..
                } = &l.ffn
                {
                    rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, *hc_moe_read);
                    rec.barrier();
                    rec.rms_norm_batch(&self.b.tmp, 0, pre_exp_norm, 0, &self.b.shortcut, 0, ne, eps, bt);
                    rec.barrier();
                    Self::record_proj(&mut rec, gate_inp, &self.b.shortcut, &self.b.r_logits, 0, bt);
                    rec.barrier();
                    rec.moe_topk_batch_mode(
                        &self.b.r_logits,
                        exp_probs_b,
                        &self.b.top_ids,
                        &self.b.top_w,
                        n_exp,
                        n_used,
                        bias_mode,
                        self.cfg.exp_norm,
                        self.cfg.exp_scale,
                        bt,
                    );
                    let tp0 = std::time::Instant::now();
                    let top_bytes = (bt * n_used * 4) as u64;
                    let has_pending = self.disk_store.as_ref().is_some_and(|s| s.has_pending_l2_admits());
                    if want_top_w {
                        let read_descs = [(&self.b.top_ids, 0, top_bytes), (&self.b.top_w, 0, top_bytes)];
                        if has_pending && rec.can_split() && rec.reads_fit(&read_descs) {
                            rec.record_reads(&read_descs);
                            rec.submit(None).map_err(|e| EngineError::Backend(e.to_string()))?;
                            if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                                store.flush_pending_l2_admits(ms.bytes());
                            }
                            rec.wait_and_read(&mut [
                                bytemuck::cast_slice_mut(&mut top_ids_host),
                                bytemuck::cast_slice_mut(&mut top_w_host),
                            ])
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                        } else {
                            if has_pending {
                                if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                                    store.flush_pending_l2_admits(ms.bytes());
                                }
                            }
                            rec.finish_and_read(&mut [
                                (&self.b.top_ids, 0, bytemuck::cast_slice_mut(&mut top_ids_host)),
                                (&self.b.top_w, 0, bytemuck::cast_slice_mut(&mut top_w_host)),
                            ])
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                        }
                    } else if has_pending && rec.can_split() && rec.reads_fit(&[(&self.b.top_ids, 0, top_bytes)]) {
                        // Overlap previous MoE layer's L2 RAM admission (`miss_stage -> L2 OsChunks`, read-only on `miss_stage`)
                        // with the GPU compute/DMA window (`copy_buf_regions` + MoE + this layer's router, ~1.2 ms).
                        rec.record_reads(&[(&self.b.top_ids, 0, top_bytes)]);
                        rec.submit(None).map_err(|e| EngineError::Backend(e.to_string()))?;
                        if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                            store.flush_pending_l2_admits(ms.bytes());
                        }
                        rec.wait_and_read(&mut [bytemuck::cast_slice_mut(&mut top_ids_host)])
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                    } else {
                        if has_pending {
                            if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                                store.flush_pending_l2_admits(ms.bytes());
                            }
                        }
                        rec.finish_and_read(&mut [(&self.b.top_ids, 0, bytemuck::cast_slice_mut(&mut top_ids_host))])
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                    }
                    overlap_gpu_wait_s = tp0.elapsed().as_secs_f64();
                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                    rec.set_defer_barriers(true);
                }
                rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, l.hc_attn_read);
                rec.barrier();
                rec.rms_norm_batch(&self.b.tmp, 0, &l.attn_norm, 0, &self.b.cur, 0, ne, eps, bt);
                rec.barrier();
            } else {
                rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, l.hc_attn_read);
                rec.barrier();
                rec.rms_norm_batch(&self.b.tmp, 0, &l.attn_norm, 0, &self.b.cur, 0, ne, eps, bt);
                rec.barrier();

                if let VkFfn::Moe {
                    hc_moe_read, pre_exp_norm, ..
                } = &l.ffn
                {
                    rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, *hc_moe_read);
                    rec.barrier();
                    rec.rms_norm_batch(&self.b.tmp, 0, pre_exp_norm, 0, &self.b.shortcut, 0, ne, eps, bt);
                    rec.barrier();
                }
            }

            match &l.mixer {
                VkMixer::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    ssm_conv1d,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_b,
                    ssm_norm,
                    gdp_idx,
                } => {
                    if bt == 1 {
                        rec.qmv(wq.ty, &wq.buf, 0, &self.b.cur, 0, &self.b.qkv_raw, 0, wq.k, wq.m);
                        rec.qmv(wk.ty, &wk.buf, 0, &self.b.cur, 0, &self.b.qkv_raw, hd_tot as u64, wk.k, wk.m);
                        rec.qmv(
                            wv.ty,
                            &wv.buf,
                            0,
                            &self.b.cur,
                            0,
                            &self.b.qkv_raw,
                            (hd_tot * (1 + r_steps)) as u64,
                            wv.k,
                            wv.m,
                        );
                    } else {
                        rec.qmm(wq.ty, &wq.buf, 0, &self.b.cur, 0, &self.b.q, 0, wq.k, wq.m, bt);
                        rec.qmm(wk.ty, &wk.buf, 0, &self.b.cur, 0, &self.b.k, 0, wk.k, wk.m, bt);
                        rec.qmm(wv.ty, &wv.buf, 0, &self.b.cur, 0, &self.b.v, 0, wv.k, wv.m, bt);
                    }
                    Self::record_proj(&mut rec, ssm_alpha, &self.b.cur, &self.b.alpha, 0, bt);
                    Self::record_proj(&mut rec, ssm_beta, &self.b.cur, &self.b.beta, 0, bt);
                    Self::record_proj(&mut rec, wg, &self.b.cur, &self.b.gdp_gate, 0, bt);
                    rec.barrier();

                    if bt > 1 {
                        for t in 0..bt {
                            let dst = (t * conv_ch) as u64;
                            rec.copy(&self.b.q, (t * hd_tot) as u64, &self.b.qkv_raw, dst, hd_tot);
                            rec.copy(
                                &self.b.k,
                                (t * hd_tot * r_steps) as u64,
                                &self.b.qkv_raw,
                                dst + hd_tot as u64,
                                hd_tot * r_steps,
                            );
                            rec.copy(
                                &self.b.v,
                                (t * hv_tot * r_steps) as u64,
                                &self.b.qkv_raw,
                                dst + (hd_tot * (1 + r_steps)) as u64,
                                hv_tot * r_steps,
                            );
                        }
                        rec.barrier();
                    }

                    if self.ver_active && seqs.is_empty() && bt >= 2 {
                        let ver = self.ver.as_ref().expect("verify state allocated");
                        let conv = &self.seq.work.conv[*gdp_idx];
                        let state = &self.seq.work.state[*gdp_idx];
                        let cs = conv.size();
                        let ss = state.size();
                        let (snap_c, snap_s) = &ver.snaps[*gdp_idx];
                        for r in 0..bt {
                            rec.ssm_conv_silu_rows(&self.b.qkv_raw, ssm_conv1d, conv, &self.b.qkv_conv, conv_ch, k_conv, r, 1);
                            rec.barrier();
                            rec.gdp_step(
                                &self.b.qkv_conv,
                                &self.b.alpha,
                                &self.b.beta,
                                ssm_dt_b,
                                ssm_a,
                                state,
                                &self.b.gdp_out,
                                self.cfg.ssm_n_group as u32,
                                self.cfg.ssm_d_state as u32,
                                self.cfg.ssm_v_dim as u32,
                                r_steps,
                                1e-6,
                                self.cfg.ssm_decay_min,
                                r,
                                1,
                            );
                            rec.barrier();
                            if (r as usize) + 1 < bt as usize {
                                rec.copy_buf_region(conv, 0, snap_c, r as u64 * cs, cs);
                                rec.copy_buf_region(state, 0, snap_s, r as u64 * ss, ss);
                                rec.barrier();
                            }
                        }
                    } else {
                        // (sequence, first row, rows)
                        let runs: Vec<_> = if seqs.is_empty() {
                            vec![(&self.seq.work, 0, bt)]
                        } else {
                            seqs.iter().enumerate().map(|(t, (s, _))| (*s, t as u32, 1)).collect()
                        };
                        for &(s, row0, n) in &runs {
                            rec.ssm_conv_silu_rows(
                                &self.b.qkv_raw,
                                ssm_conv1d,
                                &s.conv[*gdp_idx],
                                &self.b.qkv_conv,
                                conv_ch,
                                k_conv,
                                row0,
                                n,
                            );
                        }
                        rec.barrier();
                        for &(s, row0, n) in &runs {
                            rec.gdp_step(
                                &self.b.qkv_conv,
                                &self.b.alpha,
                                &self.b.beta,
                                ssm_dt_b,
                                ssm_a,
                                &s.state[*gdp_idx],
                                &self.b.gdp_out,
                                self.cfg.ssm_n_group as u32,
                                self.cfg.ssm_d_state as u32,
                                self.cfg.ssm_v_dim as u32,
                                r_steps,
                                1e-6,
                                self.cfg.ssm_decay_min,
                                row0,
                                n,
                            );
                        }
                        rec.barrier();
                    }
                    // out = rms_norm_per_head(out * silu(gate)) * ssm_norm
                    rec.swiglu(&self.b.gdp_gate, 0, &self.b.gdp_out, 0, &self.b.gdp_out, 0, bt * hv_tot);
                    rec.barrier();
                    rec.rms_norm_groups_io(
                        &self.b.gdp_out,
                        0,
                        hv_tot,
                        ssm_norm,
                        0,
                        &self.b.gdp_gate,
                        0,
                        hv_tot,
                        self.cfg.ssm_v_dim as u32,
                        eps,
                        bt,
                        self.cfg.ssm_n_group as u32,
                    );
                    rec.barrier();
                    Self::record_proj(&mut rec, wo, &self.b.gdp_gate, &self.b.upd, 0, bt);
                    rec.barrier();
                }
                VkMixer::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    mqa_idx,
                    idx,
                } => {
                    Self::record_proj(&mut rec, wq, &self.b.cur, &self.b.q, 0, bt);
                    Self::record_proj(&mut rec, wk, &self.b.cur, &self.b.k, 0, bt);
                    Self::record_proj(&mut rec, wv, &self.b.cur, &self.b.v, 0, bt);
                    rec.barrier();
                    let kv = &seqs.first().map_or(&self.seq.work, |(s, _)| *s).kv[*mqa_idx];
                    let hd = self.cfg.head_dim as u32;
                    let nh = self.cfg.n_head as u32;
                    if !seqs.is_empty() {
                        for (t, (s, pos)) in seqs.iter().enumerate() {
                            let off = t as u64 * hd as u64;
                            rec.kv_write(&self.b.k, off, &self.b.v, off, &s.kv[*mqa_idx], 0, &self.b.pt, 0, *pos, hd, hd);
                        }
                    } else if bt == 1 {
                        rec.kv_write(&self.b.k, 0, &self.b.v, 0, kv, 0, &self.b.pt, 0, pos0 as u32, hd, hd);
                    } else {
                        rec.kv_write_batch(&self.b.k, 0, &self.b.v, 0, kv, 0, &self.b.pt, 0, pos0 as u32, hd, hd, bt);
                    }
                    let ix = self.b.indexer.as_ref();
                    if let (Some(ix), Some(w)) = (ix, idx) {
                        self.record_indexer(&mut rec, ix, w, *mqa_idx, &seqs, pos0 as u32, bt);
                    }
                    rec.barrier();
                    let scale = 1.0 / (hd as f32).sqrt();
                    let sparse = ix.filter(|ix| seqs.is_empty() && pos0 as u32 + bt > ix.top);
                    if let Some(ix) = sparse {
                        let (q, ids, o) = (&self.b.q, &self.b.qkv_conv, &self.b.attn_out);
                        rec.attn_sparse(q, kv, 0, &self.b.pt, ids, &ix.cnt, o, nh, 1, hd, pos0 as u32, 1, ix.top, scale, bt);
                    } else if bt >= 16 {
                        rec.attention_prefill(
                            &self.b.q,
                            0,
                            kv,
                            0,
                            &self.b.pt,
                            0,
                            &self.b.attn_out,
                            0,
                            nh,
                            1,
                            hd,
                            pos0 as u32,
                            0,
                            bt,
                        );
                    } else if seqs.is_empty() {
                        let (q, o) = (&self.b.q, &self.b.attn_out);
                        rec.attention_tokens(q, 0, kv, 0, &self.b.pt, 0, o, 0, nh, 1, hd, pos0 as u32, 0, bt);
                    } else {
                        let qd = (nh * hd) as u64;
                        for (t, (s, pos)) in seqs.iter().enumerate() {
                            let (t, kv, pos) = (t as u64, &s.kv[*mqa_idx], *pos);
                            if let Some(ix) = ix.filter(|ix| pos + 1 > ix.top) {
                                let (q, ids, o) = (&self.b.q, &self.b.qkv_conv, &self.b.attn_out);
                                let (row, pt) = (t as u32, &self.b.pt);
                                rec.attn_sparse_from(q, kv, 0, pt, ids, &ix.full, o, row, nh, 1, hd, pos, 1, ix.top, scale, 1);
                                continue;
                            }
                            rec.attention_swa(&self.b.q, t * qd, kv, 0, &self.b.pt, 0, &self.b.attn_out, t * qd, nh, 1, hd, pos, 0);
                        }
                    }
                    rec.barrier();
                    Self::record_proj(&mut rec, wo, &self.b.attn_out, &self.b.upd, 0, bt);
                    rec.barrier();
                }
            }

            rec.hc3_write(&self.b.streams, &self.b.upd, ne, bt, l.hc_attn_mix, l.hc_attn_write);
            rec.barrier();

            match &l.ffn {
                VkFfn::None => {}
                VkFfn::Dense {
                    ffn_norm,
                    hc_read,
                    hc_write,
                    hc_mix,
                    up,
                    down,
                } => {
                    rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, *hc_read);
                    rec.barrier();
                    rec.rms_norm_batch(&self.b.tmp, 0, ffn_norm, 0, &self.b.cur, 0, ne, eps, bt);
                    rec.barrier();
                    let mut d0 = 0u32;
                    while d0 < bt {
                        let dn = (bt - d0).min(MAX_DENSE_BT as u32);
                        Self::record_proj_off(&mut rec, up, &self.b.cur, (d0 * ne) as u64, &self.b.ffn_mid, 0, dn);
                        rec.barrier();
                        rec.relu2_clamp(&self.b.ffn_mid, 0, &self.b.ffn_mid, 0, dn * up.m, self.cfg.relu_clamp);
                        rec.barrier();
                        Self::record_proj_off(&mut rec, down, &self.b.ffn_mid, 0, &self.b.upd, (d0 * ne) as u64, dn);
                        rec.barrier();
                        d0 += dn;
                    }
                    rec.hc3_write(&self.b.streams, &self.b.upd, ne, bt, *hc_mix, *hc_write);
                    rec.barrier();
                }
                VkFfn::Moe {
                    ffn_norm,
                    hc_read,
                    hc_write,
                    hc_mix,
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    routed_norm,
                    storage,
                    up_shexp,
                    down_shexp,
                    n_ff_exp,
                    ..
                } => {
                    rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, *hc_read);
                    rec.barrier();
                    rec.rms_norm_batch(&self.b.tmp, 0, ffn_norm, 0, &self.b.cur, 0, ne, eps, bt);
                    rec.barrier();

                    let mut pred_target: Option<usize> = None;
                    if disk_overlap {
                        // Phase B: `gate_inp` + `moe_topk` already ran in Phase A. Record `latent_down` + Shared Expert
                        // and (at `bt == 1`) an optional predictive router for `next_moe` into host-coherent `pred_ids`/`pred_w`,
                        // then immediately submit asynchronously (`rec.split()`) so the GPU runs them in parallel while
                        // the CPU resolves L1 and fetches L2/L3 missed experts of `li` from NVMe.
                        Self::record_proj(&mut rec, latent_down, &self.b.shortcut, &self.b.lat_in, 0, bt);
                        Self::record_proj(&mut rec, up_shexp, &self.b.cur, &self.b.sh_mid, 0, bt);
                        rec.barrier();
                        rec.relu2_clamp(&self.b.sh_mid, 0, &self.b.sh_mid, 0, bt * up_shexp.m, self.cfg.relu_clamp);
                        rec.barrier();
                        Self::record_proj(&mut rec, down_shexp, &self.b.sh_mid, &self.b.sh_out, 0, bt);
                        if bt == 1 && rec.can_split() {
                            if let (Some(plan), Some(pids), Some(pw)) =
                                (self.lookahead_plans[li], self.pred_ids.as_ref(), self.pred_w.as_ref())
                            {
                                let (gh, gi, gcool) = &mut self.lookahead_gate[li];
                                let allowed = match self.lookahead_mode {
                                    LookaheadMode::Off => false,
                                    LookaheadMode::Force => true,
                                    LookaheadMode::Auto => {
                                        if *gcool > 0 {
                                            *gcool -= 1;
                                            false
                                        } else if *gi >= 16 && (*gh as u64) * 100 < (*gi as u64) * 55 {
                                            // Pause low-precision transition for 32 tokens, then re-probe.
                                            *gcool = 32;
                                            false
                                        } else {
                                            true
                                        }
                                    }
                                };
                                if allowed {
                                    if let VkFfn::Moe {
                                        pre_exp_norm: next_norm,
                                        gate_inp: next_gate,
                                        exp_probs_b: next_bias,
                                        ..
                                    } = &self.layers[plan.next_li].ffn
                                    {
                                        rec.barrier();
                                        rec.hc3_read(&self.b.streams, &self.b.tmp, ne, 1, plan.eff_read);
                                        rec.barrier();
                                        if plan.sh_alpha.abs() > 1e-7 {
                                            rec.add_scaled(&self.b.tmp, 0, &self.b.sh_out, 0, ne, plan.sh_alpha);
                                            rec.barrier();
                                        }
                                        rec.rms_norm(&self.b.tmp, 0, next_norm, 0, &self.b.cur, 0, ne, eps);
                                        rec.barrier();
                                        rec.qmv(
                                            next_gate.ty,
                                            &next_gate.buf,
                                            0,
                                            &self.b.cur,
                                            0,
                                            &self.b.r_logits,
                                            0,
                                            next_gate.k,
                                            next_gate.m,
                                        );
                                        rec.barrier();
                                        rec.moe_topk_batch_mode(
                                            &self.b.r_logits,
                                            next_bias,
                                            &pids.buf,
                                            &pw.buf,
                                            n_exp,
                                            n_used,
                                            bias_mode,
                                            self.cfg.exp_norm,
                                            self.cfg.exp_scale,
                                            1,
                                        );
                                        pred_target = Some(plan.next_li);
                                    }
                                }
                            }
                        }
                        rec.split().map_err(|e| EngineError::Backend(e.to_string()))?;
                    } else {
                        // Router + latent down on shortcut, shared expert up on cur
                        Self::record_proj(&mut rec, gate_inp, &self.b.shortcut, &self.b.r_logits, 0, bt);
                        Self::record_proj(&mut rec, latent_down, &self.b.shortcut, &self.b.lat_in, 0, bt);
                        Self::record_proj(&mut rec, up_shexp, &self.b.cur, &self.b.sh_mid, 0, bt);
                        rec.barrier();

                        rec.moe_topk_batch_mode(
                            &self.b.r_logits,
                            exp_probs_b,
                            &self.b.top_ids,
                            &self.b.top_w,
                            n_exp,
                            n_used,
                            bias_mode,
                            self.cfg.exp_norm,
                            self.cfg.exp_scale,
                            bt,
                        );
                        rec.relu2_clamp(&self.b.sh_mid, 0, &self.b.sh_mid, 0, bt * up_shexp.m, self.cfg.relu_clamp);
                        rec.barrier();
                        Self::record_proj(&mut rec, down_shexp, &self.b.sh_mid, &self.b.sh_out, 0, bt);
                    }

                    match storage {
                        MoeStorage::Gpu {
                            up_exps,
                            down_exps,
                            u_slice,
                            d_slice,
                            in_gtt,
                            cache,
                        } => {
                            let use_grouped = bt >= 8;
                            if use_grouped {
                                let mut b0 = 0u32;
                                while b0 < bt {
                                    let bn = (bt - b0).min(MAX_MOE_BT as u32);
                                    if b0 == 0 {
                                        rec.moe_group(&self.b.top_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                    } else {
                                        rec.copy_buf_region(
                                            &self.b.top_ids,
                                            (b0 * n_used * 4) as u64,
                                            &self.b.cache_ids,
                                            0,
                                            (bn * n_used * 4) as u64,
                                        );
                                        rec.barrier();
                                        rec.moe_group(&self.b.cache_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                    }
                                    rec.barrier();
                                    let stage_gtt = *in_gtt
                                        && bn >= STREAM_MIN_BT
                                        && copy_experts_first(&self.ctx, bn, 256, &[up_exps.ty, down_exps.ty])
                                        && self.stream.is_some()
                                        && std::env::var("OCAK_NEMOCHONK_GTT_STAGE").map_or(true, |v| v != "0");
                                    if stage_gtt {
                                        let stream = self.stream.as_ref().expect("checked above");
                                        for (pass, (wb, slice)) in [(up_exps, *u_slice), (down_exps, *d_slice)].into_iter().enumerate() {
                                            let per = ((stream.size() / slice) as u32).clamp(1, n_exp);
                                            let (x, x_off, x_stride, x_div, x_rows, y) = if pass == 0 {
                                                (&self.b.lat_in, (b0 * ld) as u64, ld, n_used, bn, &self.b.e_up)
                                            } else {
                                                rec.relu2_clamp(
                                                    &self.b.e_up,
                                                    0,
                                                    &self.b.e_up,
                                                    0,
                                                    bn * n_used * *n_ff_exp,
                                                    self.cfg.relu_clamp,
                                                );
                                                rec.barrier();
                                                (&self.b.e_up, 0u64, *n_ff_exp, 1, bn * n_used, &self.b.e_tmp)
                                            };
                                            let mut e0 = 0u32;
                                            while e0 < n_exp {
                                                let e1 = (e0 + per).min(n_exp);
                                                let n = e1 - e0;
                                                rec.copy_buf_region(&wb.buf, e0 as u64 * slice, stream, 0, n as u64 * slice);
                                                let list = if n == n_exp {
                                                    &self.b.moe_list
                                                } else {
                                                    let lc = &self.moe_list_chunk;
                                                    rec.copy_buf_region(&self.b.moe_list, e0 as u64 * 4, lc, 0, n as u64 * 4);
                                                    rec.copy_buf_region(
                                                        &self.b.moe_list,
                                                        (n_exp + e0 * bn) as u64 * 4,
                                                        lc,
                                                        n as u64 * 4,
                                                        (n * bn) as u64 * 4,
                                                    );
                                                    lc
                                                };
                                                rec.barrier();
                                                rec.qmm_grouped(
                                                    wb.ty,
                                                    stream,
                                                    0,
                                                    slice,
                                                    x,
                                                    x_off,
                                                    x_stride,
                                                    x_div,
                                                    x_rows,
                                                    y,
                                                    0,
                                                    wb.k,
                                                    wb.m,
                                                    n,
                                                    Some(list),
                                                    bn,
                                                );
                                                rec.barrier();
                                                e0 = e1;
                                            }
                                        }
                                    } else {
                                        let list = Some(&self.b.moe_list);
                                        rec.qmm_grouped(
                                            up_exps.ty,
                                            &up_exps.buf,
                                            0,
                                            *u_slice,
                                            &self.b.lat_in,
                                            (b0 * ld) as u64,
                                            ld,
                                            n_used,
                                            bn,
                                            &self.b.e_up,
                                            0,
                                            up_exps.k,
                                            up_exps.m,
                                            n_exp,
                                            list,
                                            bn,
                                        );
                                        rec.barrier();
                                        rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bn * n_used * *n_ff_exp, self.cfg.relu_clamp);
                                        rec.barrier();
                                        rec.qmm_grouped(
                                            down_exps.ty,
                                            &down_exps.buf,
                                            0,
                                            *d_slice,
                                            &self.b.e_up,
                                            0,
                                            *n_ff_exp,
                                            1,
                                            bn * n_used,
                                            &self.b.e_tmp,
                                            0,
                                            down_exps.k,
                                            down_exps.m,
                                            n_exp,
                                            list,
                                            bn,
                                        );
                                    }
                                    rec.barrier();
                                    rec.add_scaled_id_tokens(
                                        &self.b.lat_out,
                                        (b0 * ld) as u64,
                                        &self.b.e_tmp,
                                        0,
                                        &self.b.top_w,
                                        ld,
                                        b0 * n_used,
                                        n_used,
                                        true,
                                        bn,
                                    );
                                    rec.barrier();
                                    b0 += bn;
                                }
                            } else {
                                // One resolve maps every routed entry of the chunk to a distinct slot: they must all fit (at most 32 per call).
                                let cached = cache.as_ref().filter(|c| *in_gtt && bt * n_used <= c.slots.min(32));
                                let (ids, wu, wd) = if let Some(c) = cached {
                                    let srcs = [&up_exps.buf, &down_exps.buf];
                                    let sizes = [*u_slice, *d_slice];
                                    c.record(
                                        &mut rec,
                                        &self.b.top_ids,
                                        &self.b.cache_ids,
                                        &self.b.cache_misses,
                                        bt * n_used,
                                        n_exp,
                                        &srcs,
                                        &sizes,
                                    );
                                    (&self.b.cache_ids, &c.bufs[0], &c.bufs[1])
                                } else {
                                    (&self.b.top_ids, &up_exps.buf, &down_exps.buf)
                                };
                                for t in 0..bt {
                                    rec.qmv_id_batch(
                                        up_exps.ty,
                                        wu,
                                        ids,
                                        t * n_used,
                                        n_used,
                                        &self.b.lat_in,
                                        (t * ld) as u64,
                                        0,
                                        &self.b.e_up,
                                        (t * n_used * *n_ff_exp) as u64,
                                        up_exps.k,
                                        up_exps.m,
                                        *u_slice,
                                    );
                                }
                                rec.barrier();
                                rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * *n_ff_exp, self.cfg.relu_clamp);
                                rec.barrier();
                                for t in 0..bt {
                                    rec.qmv_id_batch(
                                        down_exps.ty,
                                        wd,
                                        ids,
                                        t * n_used,
                                        n_used,
                                        &self.b.e_up,
                                        (t * n_used * *n_ff_exp) as u64,
                                        *n_ff_exp,
                                        &self.b.e_tmp,
                                        (t * n_used * ld) as u64,
                                        down_exps.k,
                                        down_exps.m,
                                        *d_slice,
                                    );
                                }
                                rec.barrier();
                                rec.add_scaled_id_tokens(&self.b.lat_out, 0, &self.b.e_tmp, 0, &self.b.top_w, ld, 0, n_used, true, bt);
                                rec.barrier();
                            }
                        }
                        MoeStorage::DiskCached {
                            up_ty,
                            up_k,
                            up_m,
                            down_ty,
                            down_k,
                            down_m,
                            u_slice,
                            d_slice,
                            cache,
                        } if bt >= STREAM_MIN_BT => {
                            // Long prefill (`bt >= 64`): per-tensor double-buffered async NVMe prefetcher (`NO_BUFFERING`)
                            // + sub-batching at `MAX_MOE_BT` (1024) so `pb = 2048/4096` reads each MoE weight tensor ONCE
                            // from NVMe, plus zero-I/O L2 pre-warming from prompt expert counts.
                            let _ = cache;
                            let stage_to_vram = self.stream.is_some()
                                && copy_experts_first(&self.ctx, bt.min(MAX_MOE_BT as u32), 256, &[*up_ty, *down_ty])
                                && std::env::var("OCAK_NEMOCHONK_GTT_STAGE").map_or(true, |v| v != "0");

                            if let Some(hpf) = half_prefetcher.as_mut() {
                                // Half-layer ping-pong prefill directly from `.ocak-exp` (`0..n_exp/2`, `n_exp/2..n_exp`):
                                // each ~591 MiB SharedBuffer holds BOTH `up` and `down` for 256 experts, keeping double-buffered
                                // NVMe<->GPU overlap active on 16 GiB laptops even for multi-sub-batch prefills (`bt > MAX_MOE_BT`).
                                let mut l1_copies: Vec<(usize, u32)> = Vec::new();
                                let mut l2_hot: Vec<(usize, u32)> = Vec::new();
                                let single_sub = bt <= MAX_MOE_BT as u32;
                                if single_sub {
                                    rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
                                    rec.barrier();
                                    if prewarm_on {
                                        let mut counts = vec![0u32; n_exp as usize];
                                        rec.finish_and_read(&mut [(&self.b.moe_list, 0, bytemuck::cast_slice_mut(&mut counts))])
                                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                                        rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                        rec.set_defer_barriers(true);
                                        let mut hot: Vec<(usize, u32)> =
                                            counts.iter().enumerate().filter_map(|(e, &c)| (c >= 1).then_some((e, c))).collect();
                                        hot.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
                                        let k_l1 = (cache.slots as usize).min(hot.len());
                                        if let Some(l1) = self.cpu_l1[li].as_mut() {
                                            l1.seed_frequencies(&counts);
                                            l1_copies = l1.install_prewarmed(&hot[..k_l1]);
                                        }
                                        if let Some(ds) = self.disk_store.as_mut() {
                                            ds.seed_frequencies(li, &counts);
                                        }
                                        l2_hot = hot[k_l1..].iter().copied().filter(|&(_, c)| c >= 2).take(32).collect();
                                    }
                                }

                                for half in 0..2usize {
                                    let hf = hpf.take_half(li, half)?;
                                    if let Some(ds) = self.disk_store.as_mut() {
                                        ds.record_prefill_stats(hf.read_bytes, hf.read_s);
                                    }
                                    let h_start = hf.e_start as u32;
                                    let h_count = hf.e_count as u32;
                                    let mut b0 = 0u32;
                                    while b0 < bt {
                                        let bn = (bt - b0).min(MAX_MOE_BT as u32);
                                        if !single_sub {
                                            if b0 == 0 {
                                                rec.moe_group(&self.b.top_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                            } else {
                                                rec.copy_buf_region(
                                                    &self.b.top_ids,
                                                    (b0 * n_used * 4) as u64,
                                                    &self.b.cache_ids,
                                                    0,
                                                    (bn * n_used * 4) as u64,
                                                );
                                                rec.barrier();
                                                rec.moe_group(&self.b.cache_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                            }
                                            rec.barrier();
                                            if prewarm_on && half == 0 && b0 == 0 {
                                                let mut counts = vec![0u32; n_exp as usize];
                                                rec.finish_and_read(&mut [(&self.b.moe_list, 0, bytemuck::cast_slice_mut(&mut counts))])
                                                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                                                rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                                rec.set_defer_barriers(true);
                                                let mut hot: Vec<(usize, u32)> =
                                                    counts.iter().enumerate().filter_map(|(e, &c)| (c >= 1).then_some((e, c))).collect();
                                                hot.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
                                                let k_l1 = (cache.slots as usize).min(hot.len());
                                                if let Some(l1) = self.cpu_l1[li].as_mut() {
                                                    l1.seed_frequencies(&counts);
                                                    l1_copies = l1.install_prewarmed(&hot[..k_l1]);
                                                }
                                                if let Some(ds) = self.disk_store.as_mut() {
                                                    ds.seed_frequencies(li, &counts);
                                                }
                                                l2_hot = hot[k_l1..].iter().copied().filter(|&(_, c)| c >= 2).take(32).collect();
                                            }
                                        }

                                        for (pass, (ty, k, m, slice, base_off)) in [
                                            (*up_ty, *up_k, *up_m, *u_slice, 0u64),
                                            (*down_ty, *down_k, *down_m, *d_slice, hf.dn_off),
                                        ]
                                        .into_iter()
                                        .enumerate()
                                        {
                                            let (x, x_off, x_stride, x_div, x_rows, y) = if pass == 0 {
                                                (&self.b.lat_in, (b0 * ld) as u64, ld, n_used, bn, &self.b.e_up)
                                            } else {
                                                rec.relu2_clamp(
                                                    &self.b.e_up,
                                                    0,
                                                    &self.b.e_up,
                                                    0,
                                                    bn * n_used * *n_ff_exp,
                                                    self.cfg.relu_clamp,
                                                );
                                                rec.barrier();
                                                if !single_sub {
                                                    rec.zero_buf(&self.b.e_tmp);
                                                }
                                                (&self.b.e_up, 0u64, *n_ff_exp, 1, bn * n_used, &self.b.e_tmp)
                                            };
                                            if stage_to_vram {
                                                let stream = self.stream.as_ref().expect("checked above");
                                                let per = ((stream.size() / slice) as u32).clamp(1, h_count);
                                                let mut loc = 0u32;
                                                while loc < h_count {
                                                    let n = (h_count - loc).min(per);
                                                    let g_e0 = h_start + loc;
                                                    rec.copy_buf_region(
                                                        &hf.sb.buf,
                                                        base_off + loc as u64 * slice,
                                                        stream,
                                                        0,
                                                        n as u64 * slice,
                                                    );
                                                    let lc = &self.moe_list_chunk;
                                                    rec.copy_buf_region(&self.b.moe_list, g_e0 as u64 * 4, lc, 0, n as u64 * 4);
                                                    rec.copy_buf_region(
                                                        &self.b.moe_list,
                                                        (n_exp + g_e0 * bn) as u64 * 4,
                                                        lc,
                                                        n as u64 * 4,
                                                        (n * bn) as u64 * 4,
                                                    );
                                                    rec.barrier();
                                                    rec.qmm_grouped(
                                                        ty,
                                                        stream,
                                                        0,
                                                        slice,
                                                        x,
                                                        x_off,
                                                        x_stride,
                                                        x_div,
                                                        x_rows,
                                                        y,
                                                        0,
                                                        k,
                                                        m,
                                                        n,
                                                        Some(lc),
                                                        bn,
                                                    );
                                                    rec.barrier();
                                                    loc += n;
                                                }
                                            } else {
                                                let lc = &self.moe_list_chunk;
                                                rec.copy_buf_region(&self.b.moe_list, h_start as u64 * 4, lc, 0, h_count as u64 * 4);
                                                rec.copy_buf_region(
                                                    &self.b.moe_list,
                                                    (n_exp + h_start * bn) as u64 * 4,
                                                    lc,
                                                    h_count as u64 * 4,
                                                    (h_count * bn) as u64 * 4,
                                                );
                                                rec.barrier();
                                                rec.qmm_grouped(
                                                    ty,
                                                    &hf.sb.buf,
                                                    base_off,
                                                    slice,
                                                    x,
                                                    x_off,
                                                    x_stride,
                                                    x_div,
                                                    x_rows,
                                                    y,
                                                    0,
                                                    k,
                                                    m,
                                                    h_count,
                                                    Some(lc),
                                                    bn,
                                                );
                                                rec.barrier();
                                            }
                                        }

                                        if !single_sub {
                                            rec.add_scaled_id_tokens(
                                                &self.b.lat_out,
                                                (b0 * ld) as u64,
                                                &self.b.e_tmp,
                                                0,
                                                &self.b.top_w,
                                                ld,
                                                b0 * n_used,
                                                n_used,
                                                half == 0,
                                                bn,
                                            );
                                            rec.barrier();
                                        }
                                        b0 += bn;
                                    }

                                    // Zero-I/O L1 & L2 prewarm for hot experts falling in this half (`hf.e_start..hf.e_start + hf.e_count`).
                                    if prewarm_on {
                                        let mut copies = Vec::new();
                                        for &(e, slot) in &l1_copies {
                                            if e >= hf.e_start && e < hf.e_start + hf.e_count {
                                                let rel = (e - hf.e_start) as u64;
                                                copies.push((
                                                    &*hf.sb.buf,
                                                    rel * *u_slice,
                                                    &cache.bufs[0],
                                                    slot as u64 * *u_slice,
                                                    *u_slice,
                                                ));
                                                copies.push((
                                                    &*hf.sb.buf,
                                                    hf.dn_off + rel * *d_slice,
                                                    &cache.bufs[1],
                                                    slot as u64 * *d_slice,
                                                    *d_slice,
                                                ));
                                            }
                                        }
                                        if !copies.is_empty() {
                                            rec.copy_buf_regions(&copies);
                                        }
                                        if let Some(ds) = self.disk_store.as_mut() {
                                            if !l2_hot.is_empty() {
                                                let raw = hf.sb.bytes();
                                                let up_end = hf.e_count * *u_slice as usize;
                                                let dn_start = hf.dn_off as usize;
                                                let dn_end = dn_start + hf.e_count * *d_slice as usize;
                                                ds.prewarm_pairs_from_half_slices(
                                                    li,
                                                    hf.e_start,
                                                    hf.e_count,
                                                    &l2_hot,
                                                    &[&raw[..up_end], &raw[dn_start..dn_end]],
                                                );
                                            }
                                        }
                                    }

                                    if single_sub && half == 1 {
                                        rec.add_scaled_id_tokens(
                                            &self.b.lat_out,
                                            0,
                                            &self.b.e_tmp,
                                            0,
                                            &self.b.top_w,
                                            ld,
                                            0,
                                            n_used,
                                            true,
                                            bt,
                                        );
                                        rec.barrier();
                                    }
                                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    hpf.recycle(hf.sb);
                                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec.set_defer_barriers(true);
                                }
                            } else if let Some(pf) = disk_prefetcher
                                .as_mut()
                                .filter(|p| bt <= MAX_MOE_BT as u32 || p.is_double_buffered())
                            {
                                if bt <= MAX_MOE_BT as u32 {
                                    // Single sub-batch: recycle `sb_up` IMMEDIATELY after `up` so NVMe reads next tensor while GPU runs `down`!
                                    rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
                                    rec.barrier();
                                    let mut counts = vec![0u32; n_exp as usize];
                                    if prewarm_on {
                                        rec.finish_and_read(&mut [(&self.b.moe_list, 0, bytemuck::cast_slice_mut(&mut counts))])
                                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                                        rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                        rec.set_defer_barriers(true);
                                    }
                                    // Pass 0: `up`
                                    let (sb_up, len_up, t_up) = pf.take_tensor(li, 0)?;
                                    if let Some(ds) = self.disk_store.as_mut() {
                                        ds.record_prefill_stats(len_up, t_up);
                                    }
                                    if stage_to_vram {
                                        let stream = self.stream.as_ref().expect("checked above");
                                        let per = ((stream.size() / *u_slice) as u32).clamp(1, n_exp);
                                        let mut e0 = 0u32;
                                        while e0 < n_exp {
                                            let e1 = (e0 + per).min(n_exp);
                                            let n = e1 - e0;
                                            rec.copy_buf_region(&sb_up.buf, e0 as u64 * *u_slice, stream, 0, n as u64 * *u_slice);
                                            let list = if n == n_exp {
                                                &self.b.moe_list
                                            } else {
                                                let lc = &self.moe_list_chunk;
                                                rec.copy_buf_region(&self.b.moe_list, e0 as u64 * 4, lc, 0, n as u64 * 4);
                                                rec.copy_buf_region(
                                                    &self.b.moe_list,
                                                    (n_exp + e0 * bt) as u64 * 4,
                                                    lc,
                                                    n as u64 * 4,
                                                    (n * bt) as u64 * 4,
                                                );
                                                lc
                                            };
                                            rec.barrier();
                                            rec.qmm_grouped(
                                                *up_ty,
                                                stream,
                                                0,
                                                *u_slice,
                                                &self.b.lat_in,
                                                0,
                                                ld,
                                                n_used,
                                                bt,
                                                &self.b.e_up,
                                                0,
                                                *up_k,
                                                *up_m,
                                                n,
                                                Some(list),
                                                bt,
                                            );
                                            rec.barrier();
                                            e0 = e1;
                                        }
                                    } else {
                                        rec.qmm_grouped(
                                            *up_ty,
                                            &sb_up.buf,
                                            0,
                                            *u_slice,
                                            &self.b.lat_in,
                                            0,
                                            ld,
                                            n_used,
                                            bt,
                                            &self.b.e_up,
                                            0,
                                            *up_k,
                                            *up_m,
                                            n_exp,
                                            Some(&self.b.moe_list),
                                            bt,
                                        );
                                        rec.barrier();
                                    }
                                    rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * *n_ff_exp, self.cfg.relu_clamp);
                                    rec.barrier();
                                    // Exclusive L1/L2 pre-warming:
                                    // - Ranks 0..cache.slots go straight into L1 VRAM (`cache.bufs[0/1]`, 0 extra NVMe I/O).
                                    // - Next up to 48 recurring experts (`c >= 2`) go exclusively into L2 RAM (0 duplication with L1!).
                                    let mut l1_copies: Vec<(usize, u32)> = Vec::new();
                                    let mut l2_prewarm_eids: Vec<(usize, u32)> = Vec::new();
                                    if prewarm_on {
                                        let mut hot: Vec<(usize, u32)> =
                                            counts.iter().enumerate().filter_map(|(e, &c)| (c >= 1).then_some((e, c))).collect();
                                        hot.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
                                        let k_l1 = (cache.slots as usize).min(hot.len());
                                        if let Some(l1) = self.cpu_l1[li].as_mut() {
                                            l1.seed_frequencies(&counts);
                                            l1_copies = l1.install_prewarmed(&hot[..k_l1]);
                                        }
                                        let up_copies: Vec<_> = l1_copies
                                            .iter()
                                            .map(|&(e, slot)| {
                                                (&*sb_up.buf, e as u64 * *u_slice, &cache.bufs[0], slot as u64 * *u_slice, *u_slice)
                                            })
                                            .collect();
                                        rec.copy_buf_regions(&up_copies);
                                        l2_prewarm_eids = hot[k_l1..].iter().copied().filter(|&(_, c)| c >= 2).take(32).collect();
                                        let us = *u_slice as usize;
                                        self.stream_host_buf.resize(l2_prewarm_eids.len() * us, 0);
                                        let up_bytes = &sb_up.bytes()[..len_up as usize];
                                        for (idx, &(e, _)) in l2_prewarm_eids.iter().enumerate() {
                                            self.stream_host_buf[idx * us..(idx + 1) * us].copy_from_slice(&up_bytes[e * us..(e + 1) * us]);
                                        }
                                    }
                                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    pf.recycle(sb_up);
                                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec.set_defer_barriers(true);

                                    // Pass 1: `down`
                                    let (sb_dn, len_dn, t_dn) = pf.take_tensor(li, 1)?;
                                    if let Some(ds) = self.disk_store.as_mut() {
                                        ds.record_prefill_stats(len_dn, t_dn);
                                        if prewarm_on {
                                            ds.seed_frequencies(li, &counts);
                                            if !l2_prewarm_eids.is_empty() {
                                                let us = *u_slice as usize;
                                                let dn_bytes = &sb_dn.bytes()[..len_dn as usize];
                                                ds.prewarm_compact_pairs(
                                                    li,
                                                    &l2_prewarm_eids,
                                                    &self.stream_host_buf[..l2_prewarm_eids.len() * us],
                                                    dn_bytes,
                                                );
                                            }
                                        }
                                    }
                                    if prewarm_on && !l1_copies.is_empty() {
                                        let dn_copies: Vec<_> = l1_copies
                                            .iter()
                                            .map(|&(e, slot)| {
                                                (&*sb_dn.buf, e as u64 * *d_slice, &cache.bufs[1], slot as u64 * *d_slice, *d_slice)
                                            })
                                            .collect();
                                        rec.copy_buf_regions(&dn_copies);
                                    }
                                    if stage_to_vram {
                                        let stream = self.stream.as_ref().expect("checked above");
                                        let per = ((stream.size() / *d_slice) as u32).clamp(1, n_exp);
                                        let mut e0 = 0u32;
                                        while e0 < n_exp {
                                            let e1 = (e0 + per).min(n_exp);
                                            let n = e1 - e0;
                                            rec.copy_buf_region(&sb_dn.buf, e0 as u64 * *d_slice, stream, 0, n as u64 * *d_slice);
                                            let list = if n == n_exp {
                                                &self.b.moe_list
                                            } else {
                                                let lc = &self.moe_list_chunk;
                                                rec.copy_buf_region(&self.b.moe_list, e0 as u64 * 4, lc, 0, n as u64 * 4);
                                                rec.copy_buf_region(
                                                    &self.b.moe_list,
                                                    (n_exp + e0 * bt) as u64 * 4,
                                                    lc,
                                                    n as u64 * 4,
                                                    (n * bt) as u64 * 4,
                                                );
                                                lc
                                            };
                                            rec.barrier();
                                            rec.qmm_grouped(
                                                *down_ty,
                                                stream,
                                                0,
                                                *d_slice,
                                                &self.b.e_up,
                                                0,
                                                *n_ff_exp,
                                                1,
                                                bt * n_used,
                                                &self.b.e_tmp,
                                                0,
                                                *down_k,
                                                *down_m,
                                                n,
                                                Some(list),
                                                bt,
                                            );
                                            rec.barrier();
                                            e0 = e1;
                                        }
                                    } else {
                                        rec.qmm_grouped(
                                            *down_ty,
                                            &sb_dn.buf,
                                            0,
                                            *d_slice,
                                            &self.b.e_up,
                                            0,
                                            *n_ff_exp,
                                            1,
                                            bt * n_used,
                                            &self.b.e_tmp,
                                            0,
                                            *down_k,
                                            *down_m,
                                            n_exp,
                                            Some(&self.b.moe_list),
                                            bt,
                                        );
                                        rec.barrier();
                                    }
                                    rec.add_scaled_id_tokens(&self.b.lat_out, 0, &self.b.e_tmp, 0, &self.b.top_w, ld, 0, n_used, true, bt);
                                    rec.barrier();
                                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    pf.recycle(sb_dn);
                                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec.set_defer_barriers(true);
                                } else {
                                    // Multi-sub-batch (`bt > MAX_MOE_BT`, e.g. 1557..4096): fetch `sb_up` and `sb_down` ONCE
                                    // from NVMe, run all 1024-token sub-batches against them, pre-warm L2 directly, then recycle both!
                                    let (sb_up, len_up, t_up) = pf.take_tensor(li, 0)?;
                                    let (sb_dn, len_dn, t_dn) = pf.take_tensor(li, 1)?;
                                    if let Some(ds) = self.disk_store.as_mut() {
                                        ds.record_prefill_stats(len_up + len_dn, t_up + t_dn);
                                    }
                                    let mut total_counts = vec![0u32; n_exp as usize];
                                    let mut b0 = 0u32;
                                    while b0 < bt {
                                        let bn = (bt - b0).min(MAX_MOE_BT as u32);
                                        if b0 == 0 {
                                            rec.moe_group(&self.b.top_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                        } else {
                                            rec.copy_buf_region(
                                                &self.b.top_ids,
                                                (b0 * n_used * 4) as u64,
                                                &self.b.cache_ids,
                                                0,
                                                (bn * n_used * 4) as u64,
                                            );
                                            rec.barrier();
                                            rec.moe_group(&self.b.cache_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                        }
                                        rec.barrier();
                                        if prewarm_on && b0 == 0 {
                                            rec.finish_and_read(&mut [(&self.b.moe_list, 0, bytemuck::cast_slice_mut(&mut total_counts))])
                                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                                            rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                            rec.set_defer_barriers(true);
                                        }
                                        if stage_to_vram {
                                            let stream = self.stream.as_ref().expect("checked above");
                                            for (pass, (ty, k, m, slice, src_buf)) in [
                                                (*up_ty, *up_k, *up_m, *u_slice, &sb_up.buf),
                                                (*down_ty, *down_k, *down_m, *d_slice, &sb_dn.buf),
                                            ]
                                            .into_iter()
                                            .enumerate()
                                            {
                                                let per = ((stream.size() / slice) as u32).clamp(1, n_exp);
                                                let (x, x_off, x_stride, x_div, x_rows, y) = if pass == 0 {
                                                    (&self.b.lat_in, (b0 * ld) as u64, ld, n_used, bn, &self.b.e_up)
                                                } else {
                                                    rec.relu2_clamp(
                                                        &self.b.e_up,
                                                        0,
                                                        &self.b.e_up,
                                                        0,
                                                        bn * n_used * *n_ff_exp,
                                                        self.cfg.relu_clamp,
                                                    );
                                                    rec.barrier();
                                                    (&self.b.e_up, 0u64, *n_ff_exp, 1, bn * n_used, &self.b.e_tmp)
                                                };
                                                let mut e0 = 0u32;
                                                while e0 < n_exp {
                                                    let e1 = (e0 + per).min(n_exp);
                                                    let n = e1 - e0;
                                                    rec.copy_buf_region(src_buf, e0 as u64 * slice, stream, 0, n as u64 * slice);
                                                    let list = if n == n_exp {
                                                        &self.b.moe_list
                                                    } else {
                                                        let lc = &self.moe_list_chunk;
                                                        rec.copy_buf_region(&self.b.moe_list, e0 as u64 * 4, lc, 0, n as u64 * 4);
                                                        rec.copy_buf_region(
                                                            &self.b.moe_list,
                                                            (n_exp + e0 * bn) as u64 * 4,
                                                            lc,
                                                            n as u64 * 4,
                                                            (n * bn) as u64 * 4,
                                                        );
                                                        lc
                                                    };
                                                    rec.barrier();
                                                    rec.qmm_grouped(
                                                        ty,
                                                        stream,
                                                        0,
                                                        slice,
                                                        x,
                                                        x_off,
                                                        x_stride,
                                                        x_div,
                                                        x_rows,
                                                        y,
                                                        0,
                                                        k,
                                                        m,
                                                        n,
                                                        Some(list),
                                                        bn,
                                                    );
                                                    rec.barrier();
                                                    e0 = e1;
                                                }
                                            }
                                        } else {
                                            let list = Some(&self.b.moe_list);
                                            rec.qmm_grouped(
                                                *up_ty,
                                                &sb_up.buf,
                                                0,
                                                *u_slice,
                                                &self.b.lat_in,
                                                (b0 * ld) as u64,
                                                ld,
                                                n_used,
                                                bn,
                                                &self.b.e_up,
                                                0,
                                                *up_k,
                                                *up_m,
                                                n_exp,
                                                list,
                                                bn,
                                            );
                                            rec.barrier();
                                            rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bn * n_used * *n_ff_exp, self.cfg.relu_clamp);
                                            rec.barrier();
                                            rec.qmm_grouped(
                                                *down_ty,
                                                &sb_dn.buf,
                                                0,
                                                *d_slice,
                                                &self.b.e_up,
                                                0,
                                                *n_ff_exp,
                                                1,
                                                bn * n_used,
                                                &self.b.e_tmp,
                                                0,
                                                *down_k,
                                                *down_m,
                                                n_exp,
                                                list,
                                                bn,
                                            );
                                            rec.barrier();
                                        }
                                        rec.add_scaled_id_tokens(
                                            &self.b.lat_out,
                                            (b0 * ld) as u64,
                                            &self.b.e_tmp,
                                            0,
                                            &self.b.top_w,
                                            ld,
                                            b0 * n_used,
                                            n_used,
                                            true,
                                            bn,
                                        );
                                        rec.barrier();
                                        b0 += bn;
                                    }
                                    if prewarm_on {
                                        let mut hot: Vec<(usize, u32)> = total_counts
                                            .iter()
                                            .enumerate()
                                            .filter_map(|(e, &c)| (c >= 1).then_some((e, c)))
                                            .collect();
                                        hot.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
                                        let k_l1 = (cache.slots as usize).min(hot.len());
                                        if let Some(l1) = self.cpu_l1[li].as_mut() {
                                            l1.seed_frequencies(&total_counts);
                                            let l1_copies = l1.install_prewarmed(&hot[..k_l1]);
                                            let mut copies = Vec::with_capacity(l1_copies.len() * 2);
                                            for (e, slot) in l1_copies {
                                                copies.push((
                                                    &*sb_up.buf,
                                                    e as u64 * *u_slice,
                                                    &cache.bufs[0],
                                                    slot as u64 * *u_slice,
                                                    *u_slice,
                                                ));
                                                copies.push((
                                                    &*sb_dn.buf,
                                                    e as u64 * *d_slice,
                                                    &cache.bufs[1],
                                                    slot as u64 * *d_slice,
                                                    *d_slice,
                                                ));
                                            }
                                            rec.copy_buf_regions(&copies);
                                        }
                                        if let Some(ds) = self.disk_store.as_mut() {
                                            ds.seed_frequencies(li, &total_counts);
                                            let l2_hot: Vec<(usize, u32)> =
                                                hot[k_l1..].iter().copied().filter(|&(_, c)| c >= 2).take(32).collect();
                                            if !l2_hot.is_empty() {
                                                ds.prewarm_pairs_from_slices(
                                                    li,
                                                    &l2_hot,
                                                    &[&sb_up.bytes()[..len_up as usize], &sb_dn.bytes()[..len_dn as usize]],
                                                );
                                            }
                                        }
                                    }
                                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    pf.recycle(sb_up);
                                    pf.recycle(sb_dn);
                                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec.set_defer_barriers(true);
                                }
                            } else if let Some(stream) = self.stream.as_ref() {
                                // Low-RAM fallback: stream tensor chunks directly from NVMe into VRAM `self.stream`.
                                let store = self.disk_store.as_mut().expect("disk store");
                                let mut rec_opt = Some(rec);
                                let mut b0 = 0u32;
                                while b0 < bt {
                                    let bn = (bt - b0).min(MAX_MOE_BT as u32);
                                    {
                                        let r = rec_opt.as_mut().expect("active recorder");
                                        if b0 == 0 {
                                            r.moe_group(&self.b.top_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                        } else {
                                            r.copy_buf_region(
                                                &self.b.top_ids,
                                                (b0 * n_used * 4) as u64,
                                                &self.b.cache_ids,
                                                0,
                                                (bn * n_used * 4) as u64,
                                            );
                                            r.barrier();
                                            r.moe_group(&self.b.cache_ids, &self.b.moe_list, bn * n_used, n_exp, bn);
                                        }
                                        r.barrier();
                                    }
                                    for (pass, (ty, k, m, slice)) in
                                        [(*up_ty, *up_k, *up_m, *u_slice), (*down_ty, *down_k, *down_m, *d_slice)]
                                            .into_iter()
                                            .enumerate()
                                    {
                                        let per = ((stream.size() / slice) as u32).clamp(1, n_exp);
                                        let chunk_bytes = (per as u64 * slice) as usize;
                                        let (x, x_off, x_stride, x_div, x_rows, y) = if pass == 0 {
                                            (&self.b.lat_in, (b0 * ld) as u64, ld, n_used, bn, &self.b.e_up)
                                        } else {
                                            let r = rec_opt.as_mut().expect("active recorder");
                                            r.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bn * n_used * *n_ff_exp, self.cfg.relu_clamp);
                                            r.barrier();
                                            (&self.b.e_up, 0u64, *n_ff_exp, 1, bn * n_used, &self.b.e_tmp)
                                        };
                                        let mut e0 = 0u32;
                                        store.stream_layer_tensor(li, pass, chunk_bytes, &mut self.stream_host_buf, |_off, bytes| {
                                            let n = (bytes.len() as u64 / slice) as u32;
                                            let e1 = (e0 + n).min(n_exp);
                                            let n = e1 - e0;
                                            if let Some(r) = rec_opt.take() {
                                                r.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                            }
                                            self.ctx
                                                .upload_async(stream, 0, &bytes[..(n as u64 * slice) as usize])
                                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                                            let mut r = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                            r.set_defer_barriers(true);
                                            let list = if n == n_exp {
                                                &self.b.moe_list
                                            } else {
                                                let lc = &self.moe_list_chunk;
                                                r.copy_buf_region(&self.b.moe_list, e0 as u64 * 4, lc, 0, n as u64 * 4);
                                                r.copy_buf_region(
                                                    &self.b.moe_list,
                                                    (n_exp + e0 * bn) as u64 * 4,
                                                    lc,
                                                    n as u64 * 4,
                                                    (n * bn) as u64 * 4,
                                                );
                                                lc
                                            };
                                            r.qmm_grouped(
                                                ty,
                                                stream,
                                                0,
                                                slice,
                                                x,
                                                x_off,
                                                x_stride,
                                                x_div,
                                                x_rows,
                                                y,
                                                0,
                                                k,
                                                m,
                                                n,
                                                Some(list),
                                                bn,
                                            );
                                            r.barrier();
                                            rec_opt = Some(r);
                                            e0 = e1;
                                            Ok(())
                                        })?;
                                    }
                                    {
                                        let r = rec_opt.as_mut().expect("active recorder");
                                        r.add_scaled_id_tokens(
                                            &self.b.lat_out,
                                            (b0 * ld) as u64,
                                            &self.b.e_tmp,
                                            0,
                                            &self.b.top_w,
                                            ld,
                                            b0 * n_used,
                                            n_used,
                                            true,
                                            bn,
                                        );
                                        r.barrier();
                                    }
                                    b0 += bn;
                                }
                                rec = rec_opt.expect("active recorder after stream");
                            } else {
                                return Err(EngineError::Backend(
                                    "nemochonk DiskCached prefill requires either async prefetcher or stream buffer".into(),
                                ));
                            }
                        }
                        MoeStorage::DiskCached {
                            up_ty,
                            up_k,
                            up_m,
                            down_ty,
                            down_k,
                            down_m,
                            u_slice,
                            d_slice,
                            cache,
                        } => {
                            // Phase C (decode & short prompts `bt < STREAM_MIN_BT`):
                            // Mixer + Shared Expert are ALREADY running asynchronously on the GPU via `rec.split()`.
                            // Resolve L1 on the CPU (LFU-LRU, 0 GPU dispatch), fetch L2/L3 misses from NVMe in parallel
                            // with GPU Mixer/Shared Expert, upload into VRAM L1 slots, and run `qmv_id_batch`.
                            let l1_slots = self.cpu_l1[li].as_ref().expect("CpuL1Cache for DiskCached layer").slots as u32;
                            let group_toks = (l1_slots / n_used).max(1);
                            let mut eff_n_used = n_used;
                            let mut t0 = 0u32;
                            while t0 < bt {
                                let gn = (bt - t0).min(group_toks);
                                let mut count = (gn * n_used) as usize;
                                let id_off = (t0 * n_used) as usize;
                                let tp1 = std::time::Instant::now();
                                if want_top_w && bt == 1 {
                                    let nu = n_used as usize;
                                    let mut in_cache = [false; 32];
                                    let sum_all: f32 = top_w_host[..nu].iter().copied().sum();
                                    let l1_ro = self.cpu_l1[li].as_ref().expect("CpuL1Cache for DiskCached layer");
                                    let ds_ro = self.disk_store.as_ref().expect("disk store");
                                    let mut n_l3_cands = 0u64;
                                    for k in 0..nu {
                                        let e = (top_ids_host[k] as usize).min(self.cfg.n_expert.saturating_sub(1));
                                        let cached = l1_ro.contains(e) || ds_ro.contains_l2(li, e) || ds_ro.is_lookahead_pending(li, e);
                                        in_cache[k] = cached;
                                        if !cached {
                                            n_l3_cands += 1;
                                            if sum_all > 1e-12 {
                                                self.prune_stats.share_hist[share_hist_bin(top_w_host[k] / sum_all)] += 1;
                                            }
                                        }
                                    }
                                    self.prune_stats.layers += 1;
                                    self.prune_stats.l3_candidates += n_l3_cands;
                                    if self.prune_cfg.enabled() {
                                        let (kept_ids, kept_w, dropped_n, drop_sh) =
                                            prune_l3_tail(&top_ids_host[..nu], &top_w_host[..nu], &in_cache[..nu], &self.prune_cfg);
                                        self.prune_stats.l3_dropped += dropped_n as u64;
                                        self.prune_stats.kept_total += kept_ids.len() as u64;
                                        self.prune_stats.dropped_share_sum += drop_sh;
                                        if dropped_n > 0 {
                                            count = kept_ids.len();
                                            eff_n_used = count as u32;
                                            self.cpu_l1[li].as_mut().expect("CpuL1Cache for DiskCached layer").resolve(
                                                &kept_ids,
                                                &mut l1_slot_ids[..count],
                                                &mut l1_miss_pairs,
                                            );
                                            rec.update(&self.b.top_w, 0, bytemuck::cast_slice(&kept_w));
                                        } else {
                                            self.cpu_l1[li].as_mut().expect("CpuL1Cache for DiskCached layer").resolve(
                                                &top_ids_host[id_off..id_off + count],
                                                &mut l1_slot_ids[..count],
                                                &mut l1_miss_pairs,
                                            );
                                        }
                                    } else {
                                        self.prune_stats.kept_total += nu as u64;
                                        self.cpu_l1[li].as_mut().expect("CpuL1Cache for DiskCached layer").resolve(
                                            &top_ids_host[id_off..id_off + count],
                                            &mut l1_slot_ids[..count],
                                            &mut l1_miss_pairs,
                                        );
                                    }
                                } else {
                                    self.cpu_l1[li].as_mut().expect("CpuL1Cache for DiskCached layer").resolve(
                                        &top_ids_host[id_off..id_off + count],
                                        &mut l1_slot_ids[..count],
                                        &mut l1_miss_pairs,
                                    );
                                }
                                let nm = l1_miss_pairs.len();

                                rec.update(&self.b.cache_ids, (id_off * 4) as u64, bytemuck::cast_slice(&l1_slot_ids[..count]));

                                if nm > 0 {
                                    let cap = self.miss_stage_cap.max(1);
                                    let stride = self.miss_stage_stride;
                                    let mut m0 = 0usize;
                                    while m0 < nm {
                                        let chunk_n = (nm - m0).min(cap);
                                        for j in 0..chunk_n {
                                            l1_miss_eids[j] = l1_miss_pairs[m0 + j].0;
                                        }
                                        let defer_this_chunk = m0 + chunk_n == nm && t0 + gn == bt;
                                        {
                                            let store = self.disk_store.as_mut().expect("disk store");
                                            let ms = self.miss_stage.as_mut().expect("miss stage");
                                            let (la_h, la_i) = store.fetch_experts_batch_with_lookahead_deferred(
                                                li,
                                                &l1_miss_eids[..chunk_n],
                                                ms.bytes_mut(),
                                                stride,
                                                defer_this_chunk,
                                            )?;
                                            if la_i > 0 {
                                                if let Some((src_li, tgt_li)) = lookahead_src.take() {
                                                    if tgt_li == li {
                                                        let g = &mut self.lookahead_gate[src_li];
                                                        g.0 = g.0.saturating_add(la_h as u32);
                                                        g.1 = g.1.saturating_add(la_i as u32);
                                                    }
                                                }
                                            }
                                        }
                                        {
                                            let ms_buf: &Buffer = &self.miss_stage.as_ref().unwrap().buf;
                                            let mut copies = Vec::with_capacity(chunk_n * 2);
                                            for j in 0..chunk_n {
                                                let slot = l1_miss_pairs[m0 + j].1 as u64;
                                                let base = (j * stride) as u64;
                                                copies.push((ms_buf, base, &cache.bufs[0], slot * *u_slice, *u_slice));
                                                copies.push((ms_buf, base + *u_slice, &cache.bufs[1], slot * *d_slice, *d_slice));
                                            }
                                            rec.copy_buf_regions(&copies);
                                        }
                                        m0 += chunk_n;
                                        if m0 < nm {
                                            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                            rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                            rec.set_defer_barriers(true);
                                        }
                                    }
                                    rec.barrier();
                                } else if let Some((src_li, tgt_li)) = lookahead_src.take() {
                                    if let Some(store) = self.disk_store.as_mut() {
                                        let (_, la_i) = store.fetch_experts_batch_with_lookahead(li, &[], &mut [], 0)?;
                                        if tgt_li == li && la_i > 0 {
                                            self.lookahead_gate[src_li].1 = self.lookahead_gate[src_li].1.saturating_add(la_i as u32);
                                        }
                                    }
                                }
                                let tp2 = std::time::Instant::now();
                                if let Some(p) = self.prof.as_mut().filter(|_| bt == 1 || self.ver_active) {
                                    p[0] += overlap_gpu_wait_s;
                                    p[1] += (tp2 - tp1).as_secs_f64();
                                }

                                for t in t0..(t0 + gn) {
                                    rec.qmv_id_batch(
                                        *up_ty,
                                        &cache.bufs[0],
                                        &self.b.cache_ids,
                                        t * eff_n_used,
                                        eff_n_used,
                                        &self.b.lat_in,
                                        (t * ld) as u64,
                                        0,
                                        &self.b.e_up,
                                        (t * eff_n_used * *n_ff_exp) as u64,
                                        *up_k,
                                        *up_m,
                                        *u_slice,
                                    );
                                }
                                rec.barrier();
                                let act_off = (t0 * eff_n_used * *n_ff_exp) as u64;
                                rec.relu2_clamp(
                                    &self.b.e_up,
                                    act_off,
                                    &self.b.e_up,
                                    act_off,
                                    gn * eff_n_used * *n_ff_exp,
                                    self.cfg.relu_clamp,
                                );
                                rec.barrier();
                                for t in t0..(t0 + gn) {
                                    rec.qmv_id_batch(
                                        *down_ty,
                                        &cache.bufs[1],
                                        &self.b.cache_ids,
                                        t * eff_n_used,
                                        eff_n_used,
                                        &self.b.e_up,
                                        (t * eff_n_used * *n_ff_exp) as u64,
                                        *n_ff_exp,
                                        &self.b.e_tmp,
                                        (t * eff_n_used * ld) as u64,
                                        *down_k,
                                        *down_m,
                                        *d_slice,
                                    );
                                }
                                rec.barrier();
                                t0 += gn;
                                // For multi-group short prompts (`bt > group_toks`), wait before the next group
                                // overwrites `miss_stage` on the CPU (never triggered during `bt == 1` decode).
                                if t0 < bt {
                                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec.set_defer_barriers(true);
                                }
                            }
                            rec.add_scaled_id_tokens(&self.b.lat_out, 0, &self.b.e_tmp, 0, &self.b.top_w, ld, 0, eff_n_used, true, bt);
                            rec.barrier();
                        }
                        MoeStorage::Cpu { up_ti, down_ti } if bt >= STREAM_MIN_BT && self.stream.is_some() => {
                            // Prefill: stream this layer's expert tensors through VRAM, a range of experts at a time,
                            // and run the same grouped matmul as a VRAM layer. Each range's slice of the moe_group
                            // list (counts, then entries) is copied to `moe_list_chunk` as a list of its own.
                            let stream = self.stream.as_ref().expect("checked by the guard");
                            rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
                            rec.barrier();
                            for (pass, ti) in [up_ti, down_ti].into_iter().enumerate() {
                                let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
                                let raw = self.g.tensor_data(ti);
                                let slice = raw.len() as u64 / n_exp as u64;
                                let per = ((stream.size() / slice) as u32).clamp(1, n_exp);
                                let (x, x_stride, x_div, x_rows, y) = if pass == 0 {
                                    (&self.b.lat_in, ld, n_used, bt, &self.b.e_up)
                                } else {
                                    rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * *n_ff_exp, self.cfg.relu_clamp);
                                    rec.barrier();
                                    (&self.b.e_up, *n_ff_exp, 1, bt * n_used, &self.b.e_tmp)
                                };
                                let mut e0 = 0u32;
                                while e0 < n_exp {
                                    let e1 = (e0 + per).min(n_exp);
                                    // The GPU must be done with the previous range before the buffer is overwritten.
                                    rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    self.ctx
                                        .upload_async(stream, 0, &raw[(e0 as u64 * slice) as usize..(e1 as u64 * slice) as usize])
                                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                                    rec.set_defer_barriers(true);
                                    let n = e1 - e0;
                                    let list = if n == n_exp {
                                        &self.b.moe_list
                                    } else {
                                        let lc = &self.moe_list_chunk;
                                        rec.copy_buf_region(&self.b.moe_list, e0 as u64 * 4, lc, 0, n as u64 * 4);
                                        rec.copy_buf_region(
                                            &self.b.moe_list,
                                            (n_exp + e0 * bt) as u64 * 4,
                                            lc,
                                            n as u64 * 4,
                                            (n * bt) as u64 * 4,
                                        );
                                        lc
                                    };
                                    rec.qmm_grouped(
                                        ty,
                                        stream,
                                        0,
                                        slice,
                                        x,
                                        0,
                                        x_stride,
                                        x_div,
                                        x_rows,
                                        y,
                                        0,
                                        ti.ne[0] as u32,
                                        ti.ne[1] as u32,
                                        n,
                                        Some(list),
                                        bt,
                                    );
                                    rec.barrier();
                                    e0 = e1;
                                }
                            }
                            rec.add_scaled_id_tokens(&self.b.lat_out, 0, &self.b.e_tmp, 0, &self.b.top_w, ld, 0, n_used, true, bt);
                            rec.barrier();
                        }
                        MoeStorage::Cpu { up_ti, down_ti } => {
                            // Routed experts of this layer run on the CPU from the mmap'd GGUF: one submit that also
                            // reads back the routing + latent input, then (expert, row-chunk) tasks over all threads,
                            // and the latent output goes back inside the next command buffer.
                            rec.barrier();
                            let t0 = std::time::Instant::now();
                            let n_tok = bt as usize;
                            let nu = n_used as usize;
                            let ld_u = ld as usize;
                            let ffe = *n_ff_exp as usize;
                            let mut ids = vec![0u32; n_tok * nu];
                            let mut ws = vec![0.0f32; n_tok * nu];
                            let mut lat_in = vec![0.0f32; n_tok * ld_u];
                            {
                                let mut reads: [(&Buffer, u64, &mut [u8]); 3] = [
                                    (&self.b.top_ids, 0, bytemuck::cast_slice_mut(&mut ids)),
                                    (&self.b.top_w, 0, bytemuck::cast_slice_mut(&mut ws)),
                                    (&self.b.lat_in, 0, bytemuck::cast_slice_mut(&mut lat_in)),
                                ];
                                rec.finish_and_read(&mut reads).map_err(|e| EngineError::Backend(e.to_string()))?;
                            }
                            let t1 = std::time::Instant::now();
                            let lat_out = cpu_latent_experts(
                                &self.g,
                                up_ti,
                                down_ti,
                                self.cfg.n_expert,
                                &ids,
                                &ws,
                                &lat_in,
                                n_tok,
                                nu,
                                ld_u,
                                ffe,
                                self.cfg.relu_clamp,
                            );
                            let t2 = std::time::Instant::now();
                            let lat_bytes: &[u8] = bytemuck::cast_slice(&lat_out);
                            if lat_bytes.len() > 65536 {
                                self.ctx
                                    .upload(&self.b.lat_out, 0, lat_bytes)
                                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                            }
                            rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                            rec.set_defer_barriers(true);
                            if lat_bytes.len() <= 65536 {
                                rec.update(&self.b.lat_out, 0, lat_bytes);
                            }
                            if let Some(p) = self.prof.as_mut().filter(|_| bt == 1) {
                                p[0] += (t1 - t0).as_secs_f64();
                                p[1] += (t2 - t1).as_secs_f64();
                            }
                        }
                    }
                    rec.rms_norm_batch(&self.b.lat_out, 0, routed_norm, 0, &self.b.lat_in, 0, ld, eps, bt);
                    rec.barrier();
                    Self::record_proj(&mut rec, latent_up, &self.b.lat_in, &self.b.upd, 0, bt);
                    rec.barrier();
                    rec.add(&self.b.upd, 0, &self.b.sh_out, 0, bt * ne);
                    rec.barrier();
                    rec.hc3_write(&self.b.streams, &self.b.upd, ne, bt, *hc_mix, *hc_write);
                    rec.barrier();

                    // Launch non-blocking L3 NVMe lookahead for `next_li` RIGHT BEFORE the next layer's
                    // `rec.finish_and_read(exact_top_ids)` blocks for ~1.22 ms on the GPU!
                    // Only read `pred_ids`/`pred_w` if Phase B's `rec.split()` fence has already signaled (zero stall).
                    if let Some(next_li) = pred_target {
                        if rec.can_split() && !rec.split_running().unwrap_or(true) {
                            if let (Some(pids), Some(pw), Some(store), Some(next_l1)) = (
                                self.pred_ids.as_ref(),
                                self.pred_w.as_ref(),
                                self.disk_store.as_mut(),
                                self.cpu_l1[next_li].as_ref(),
                            ) {
                                let nu = n_used as usize;
                                let ids_u32: &[u32] = bytemuck::cast_slice(&pids.bytes()[..nu * 4]);
                                let ws_f32: &[f32] = bytemuck::cast_slice(&pw.bytes()[..nu * 4]);
                                la_cands.clear();
                                for j in 0..nu {
                                    let e = ids_u32[j] as usize;
                                    if e < self.cfg.n_expert && !next_l1.contains(e) && !store.contains_l2(next_li, e) {
                                        la_cands.push((e, ws_f32[j]));
                                    }
                                }
                                if !la_cands.is_empty() {
                                    la_cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                                    la_eids.clear();
                                    la_eids.extend(la_cands.iter().map(|&(e, _)| e));
                                    let q = store.start_lookahead(next_li, &la_eids, self.lookahead_k);
                                    if q > 0 {
                                        lookahead_src = Some((li, next_li));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(store) = self.disk_store.as_mut() {
            store.discard_lookahead();
        }

        if !seqs.is_empty() {
            // The logits of every row, read by `forward_multi_slot`.
            rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, self.hc_head_read);
            rec.barrier();
            rec.rms_norm_batch(&self.b.tmp, 0, &self.output_norm, 0, &self.b.cur, 0, ne, eps, bt);
            rec.barrier();
            Self::record_proj(&mut rec, &self.output, &self.b.cur, &self.b.logits, 0, bt);
            rec.barrier();
            if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                store.flush_pending_l2_admits(ms.bytes());
            }
            let mut out = vec![0.0f32; tokens.len() * self.cfg.n_vocab];
            rec.finish_and_read(&mut [(&self.b.logits, 0, bytemuck::cast_slice_mut(&mut out))])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.row_logits.extend(out.chunks(self.cfg.n_vocab).map(<[f32]>::to_vec));
            return Ok(None);
        }

        let post_norm_mtp = self.mtp.as_ref().is_some_and(|m| m.wants_post_norm_hidden());

        if self.ver_active {
            let n_tok = bt as usize;
            let ne_u = self.cfg.n_embd;
            let nv = self.cfg.n_vocab;
            let ver = self.ver.as_ref().expect("verify state allocated");
            rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, self.hc_head_read);
            rec.barrier();
            rec.rms_norm_batch(&self.b.tmp, 0, &self.output_norm, 0, &self.b.cur, 0, ne, eps, bt);
            rec.barrier();
            Self::record_proj(&mut rec, &self.output, &self.b.cur, &self.b.logits, 0, bt);
            rec.barrier();
            if !want_logits {
                for t in 0..bt {
                    rec.argmax_at(&self.b.logits, (t as u64) * (nv as u64), &ver.argmax_buf, t, nv as u32);
                }
                rec.barrier();
            }
            let h_buf = if post_norm_mtp { &self.b.cur } else { &self.b.tmp };
            let mut h_flat = vec![0.0f32; n_tok * ne_u];
            let tf = std::time::Instant::now();
            if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                store.flush_pending_l2_admits(ms.bytes());
            }
            if want_logits {
                let mut l_flat = vec![0.0f32; n_tok * nv];
                rec.finish_and_read(&mut [
                    (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut l_flat)),
                    (h_buf, 0, bytemuck::cast_slice_mut(&mut h_flat)),
                ])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                self.ver_logits = l_flat.chunks(nv).map(<[f32]>::to_vec).collect();
                self.ver_argmax.clear();
            } else {
                let mut ids = vec![0u32; n_tok];
                rec.finish_and_read(&mut [
                    (&ver.argmax_buf, 0, bytemuck::cast_slice_mut(&mut ids)),
                    (h_buf, 0, bytemuck::cast_slice_mut(&mut h_flat)),
                ])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                self.ver_argmax = ids;
                self.ver_logits.clear();
            }
            self.ver_hiddens = h_flat.chunks(ne_u).map(<[f32]>::to_vec).collect();
            self.ver_bt = n_tok;
            if let Some(p) = self.prof.as_mut() {
                p[2] += tf.elapsed().as_secs_f64();
                p[3] += t_start.elapsed().as_secs_f64();
                p[4] += 1.0;
                if (p[4] as u32).is_multiple_of(32) {
                    self.print_prof_summary(&format!("verify(bt={bt})"));
                }
            }
            return Ok(None);
        }

        // Final readout for the last token in the chunk (and optional tail hidden collection for MTP warmup).
        let last_off = ((bt - 1) * ne) as u64;
        if self.collect_from.is_some() || want_logits || want_hidden || argmax {
            rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, self.hc_head_read);
            rec.barrier();
        }
        if let Some(from) = self.collect_from {
            let n_rows = (bt as usize).saturating_sub(from);
            if n_rows > 0 && post_norm_mtp {
                rec.rms_norm_batch(
                    &self.b.tmp,
                    (from * self.cfg.n_embd) as u64,
                    &self.output_norm,
                    0,
                    &self.b.upd,
                    0,
                    ne,
                    eps,
                    n_rows as u32,
                );
                rec.barrier();
            }
        }
        if want_logits || want_hidden || argmax {
            rec.rms_norm(&self.b.tmp, last_off, &self.output_norm, 0, &self.b.cur, 0, ne, eps);
            rec.barrier();
            if want_logits || argmax {
                rec.qmv(
                    self.output.ty,
                    &self.output.buf,
                    0,
                    &self.b.cur,
                    0,
                    &self.b.logits,
                    0,
                    ne,
                    self.cfg.n_vocab as u32,
                );
                rec.barrier();
            }
            if argmax {
                rec.argmax(&self.b.logits, 0, &self.b.argmax_out, self.cfg.n_vocab as u32);
                rec.barrier();
            }
        }

        let tf = std::time::Instant::now();
        let has_pending = self.disk_store.as_ref().is_some_and(|s| s.has_pending_l2_admits());
        if has_pending && rec.can_split() {
            rec.submit(None).map_err(|e| EngineError::Backend(e.to_string()))?;
            if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                store.flush_pending_l2_admits(ms.bytes());
            }
            rec.wait_and_read(&mut []).map_err(|e| EngineError::Backend(e.to_string()))?;
        } else {
            if has_pending {
                if let (Some(store), Some(ms)) = (self.disk_store.as_mut(), self.miss_stage.as_ref()) {
                    store.flush_pending_l2_admits(ms.bytes());
                }
            }
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        if let Some(p) = self.prof.as_mut().filter(|_| bt == 1) {
            p[2] += tf.elapsed().as_secs_f64();
            p[3] += t_start.elapsed().as_secs_f64();
            p[4] += 1.0;
            if (p[4] as u32).is_multiple_of(32) {
                self.print_prof_summary("decode");
            }
        }

        if let Some(from) = self.collect_from {
            let n_rows = (bt as usize).saturating_sub(from);
            self.collected.resize(n_rows * self.cfg.n_embd, 0.0);
            if n_rows > 0 {
                if post_norm_mtp {
                    self.ctx
                        .download(&self.b.upd, 0, bytemuck::cast_slice_mut(&mut self.collected))
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                } else {
                    self.ctx
                        .download(
                            &self.b.tmp,
                            (from * self.cfg.n_embd * 4) as u64,
                            bytemuck::cast_slice_mut(&mut self.collected),
                        )
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                }
            }
        }
        if want_hidden {
            self.ctx
                .download(&self.b.cur, 0, bytemuck::cast_slice_mut(&mut self.last_hidden))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            if post_norm_mtp {
                self.last_mtp_hidden.copy_from_slice(&self.last_hidden);
            } else {
                self.ctx
                    .download(&self.b.tmp, last_off * 4, bytemuck::cast_slice_mut(&mut self.last_mtp_hidden))
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
            }
        }
        if want_logits {
            self.ctx
                .download(&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.last_logits))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        if argmax {
            let mut id = [0u32; 1];
            self.ctx
                .download(&self.b.argmax_out, 0, bytemuck::cast_slice_mut(&mut id))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            return Ok(Some(id[0]));
        }
        Ok(None)
    }

    fn ensure_ver(&mut self, cap: usize) -> Result<(), EngineError> {
        if self.ver.as_ref().is_some_and(|v| v.cap >= cap) {
            return Ok(());
        }
        let n_gdp = self.seq.work.conv.len();
        let need: u64 = (0..n_gdp)
            .map(|i| (self.seq.work.conv[i].size() + self.seq.work.state[i].size()) * cap as u64)
            .sum();
        let tel = crate::gpu_mem::amd_telemetry(&self.ctx);
        let free_vram = match &tel {
            Some(t) if t.is_apu() => t.effective_free_bytes(),
            Some(t) => t.vram_total_bytes.saturating_sub(t.vram_used_bytes),
            None => crate::gpu_mem::free_vram(&self.ctx).unwrap_or(0),
        };
        let vram_guard: u64 = if cfg!(windows) { 512 << 20 } else { 256 << 20 };
        let try_vram = free_vram >= need + vram_guard;
        let mut snaps = Vec::with_capacity(n_gdp);
        let mut all_vram = try_vram;
        for i in 0..n_gdp {
            let c_bytes = (self.seq.work.conv[i].size() * cap as u64).max(64);
            let s_bytes = (self.seq.work.state[i].size() * cap as u64).max(64);
            let mk_snap = |bytes: u64, allow_vram: &mut bool| -> Result<Buffer, EngineError> {
                if *allow_vram {
                    match self.ctx.create_device_buffer(bytes) {
                        Ok(b) => return Ok(b),
                        Err(_) => *allow_vram = false,
                    }
                }
                self.ctx.create_gtt_buffer(bytes).map_err(|e| EngineError::Backend(e.to_string()))
            };
            let cb = mk_snap(c_bytes, &mut all_vram)?;
            let sb = mk_snap(s_bytes, &mut all_vram)?;
            snaps.push((cb, sb));
        }
        let argmax_bytes = ((cap + 1) * 4).max(16) as u64;
        let argmax_buf = match self.ctx.create_device_buffer(argmax_bytes) {
            Ok(b) => b,
            Err(_) => self
                .ctx
                .create_gtt_buffer(argmax_bytes)
                .map_err(|e| EngineError::Backend(e.to_string()))?,
        };
        eprintln!(
            "ocak: nemochonk verify state: cap={} drafts ({} MiB in {})",
            cap,
            need >> 20,
            if all_vram { "VRAM" } else { "GTT" }
        );
        self.ver = Some(NemoVerState { snaps, argmax_buf, cap });
        Ok(())
    }

    fn verify(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<bool, EngineError> {
        let bt = tokens.len();
        if bt < 2 || bt > SLOT_ROWS.max(5) {
            return Ok(false);
        }
        let need_cap = bt - 1;
        if self.ver.as_ref().is_none_or(|v| v.cap < need_cap) {
            if need_cap > self.max_verify_drafts() {
                return Ok(false);
            }
            if self.ensure_ver(need_cap).is_err() {
                return Ok(false);
            }
        }
        self.ver_active = true;
        let res = self.run_chunk(tokens, pos0, want_logits, false, !want_logits);
        self.ver_active = false;
        res?;
        Ok(true)
    }

    fn print_prof_summary(&mut self, label: &str) {
        if let Some(p) = self.prof.as_mut() {
            let n = p[4] * 1e-3;
            eprintln!(
                "nemochonk {label} ms/step: gpu wait + readback {:.2}, cpu/L2/L3 {:.2}, final gpu wait {:.2}, total {:.2}",
                p[0] / n,
                p[1] / n,
                p[2] / n,
                p[3] / n
            );
            *p = [0.0; 5];
        }
        let (mut h, mut m) = (0u64, 0u64);
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(l1) = self.cpu_l1[il].as_ref() {
                let (a, b) = l1.stats();
                h += a;
                m += b;
            } else if let VkFfn::Moe {
                storage: MoeStorage::Gpu { cache: Some(c), .. },
                ..
            } = &l.ffn
            {
                let (a, b) = c.stats(&self.ctx, self.cfg.n_expert);
                h += a;
                m += b;
            }
        }
        if h + m > 0 {
            eprintln!(
                "nemochonk L1 expert cache: {:.1}% hits ({h} / {})",
                h as f64 * 100.0 / (h + m) as f64,
                h + m
            );
        }
        if let Some(ds) = self.disk_store.as_ref() {
            let s = ds.stats();
            let l2_tot = s.l2_hits + s.l3_reads;
            let l2_pct = if l2_tot > 0 {
                s.l2_hits as f64 * 100.0 / l2_tot as f64
            } else {
                0.0
            };
            let l3_gbs = if s.l3_time_s > 0.0 {
                (s.l3_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / s.l3_time_s
            } else {
                0.0
            };
            let pf_gbs = if s.prefill_time_s > 0.0 {
                (s.prefill_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / s.prefill_time_s
            } else {
                0.0
            };
            eprintln!(
                "nemochonk DiskCached: L2 {:.1}% hits ({}/{}) cap={} MiB (+{}/-{}, prewarm={}), L3 {} reads ({:.0} MiB @ {:.2} GB/s), prefill {:.0} MiB @ {:.2} GB/s",
                l2_pct,
                s.l2_hits,
                l2_tot,
                ds.l2_capacity_bytes() >> 20,
                s.l2_grows,
                s.l2_shrinks,
                s.l2_prewarms,
                s.l3_reads,
                s.l3_bytes as f64 / (1024.0 * 1024.0),
                l3_gbs,
                s.prefill_bytes as f64 / (1024.0 * 1024.0),
                pf_gbs
            );
            let prof_tot = s.prof_la_wait_s + s.prof_l2_copy_s + s.prof_la_copy_s + s.l3_time_s + s.prof_l2_admit_s;
            if prof_tot > 0.0 {
                let sb_tot = (s.prof_l3_seek_ns + s.prof_l3_bounce_ns).max(1) as f64;
                let seek_share = s.prof_l3_seek_ns as f64 / sb_tot;
                let bounce_share = s.prof_l3_bounce_ns as f64 / sb_tot;
                eprintln!(
                    "nemochonk L2/L3 breakdown (cumul {:.2}s): L3_wall={:.2}s ({:.1}% -> seek={:.1}% / bounce_copy={:.1}%), L2_admit={:.2}s ({:.1}%, hidden={:.2}s), L2_hit_copy={:.2}s ({:.1}%), LA_wait={:.2}s ({:.1}%), LA_hit_copy={:.2}s ({:.1}%)",
                    prof_tot,
                    s.l3_time_s,
                    s.l3_time_s * 100.0 / prof_tot,
                    seek_share * 100.0,
                    bounce_share * 100.0,
                    s.prof_l2_admit_s,
                    s.prof_l2_admit_s * 100.0 / prof_tot,
                    s.prof_l2_admit_deferred_s,
                    s.prof_l2_copy_s,
                    s.prof_l2_copy_s * 100.0 / prof_tot,
                    s.prof_la_wait_s,
                    s.prof_la_wait_s * 100.0 / prof_tot,
                    s.prof_la_copy_s,
                    s.prof_la_copy_s * 100.0 / prof_tot,
                );
            }
            if s.lookahead_issued > 0 {
                let (mut ch, mut ci, mut nh, mut ni, mut active, mut total) = (0u64, 0u64, 0u64, 0u64, 0usize, 0usize);
                for (li, plan_opt) in self.lookahead_plans.iter().enumerate() {
                    if let Some(plan) = plan_opt {
                        total += 1;
                        let (gh, gi, gcool) = self.lookahead_gate[li];
                        if gcool == 0 {
                            active += 1;
                        }
                        if plan.across_none {
                            nh += gh as u64;
                            ni += gi as u64;
                        } else {
                            ch += gh as u64;
                            ci += gi as u64;
                        }
                    }
                }
                let pct = s.lookahead_hits as f64 * 100.0 / s.lookahead_issued as f64;
                let cpct = if ci > 0 { ch as f64 * 100.0 / ci as f64 } else { 0.0 };
                let npct = if ni > 0 { nh as f64 * 100.0 / ni as f64 } else { 0.0 };
                eprintln!(
                    "nemochonk Lookahead: {:.1}% precision ({}/{}, {:.0} MiB overlapped; consec {:.1}% {}/{}, across-None {:.1}% {}/{}, active={}/{})",
                    pct,
                    s.lookahead_hits,
                    s.lookahead_issued,
                    s.lookahead_bytes as f64 / (1024.0 * 1024.0),
                    cpct,
                    ch,
                    ci,
                    npct,
                    nh,
                    ni,
                    active,
                    total
                );
            }
            if self.prune_stats.layers > 0 {
                let ps = &self.prune_stats;
                let drop_pct = if ps.l3_candidates > 0 {
                    ps.l3_dropped as f64 * 100.0 / ps.l3_candidates as f64
                } else {
                    0.0
                };
                let avg_kept = ps.kept_total as f64 / ps.layers as f64;
                let avg_drop_w = ps.dropped_share_sum * 100.0 / ps.layers as f64;
                let h = &ps.share_hist;
                let htot = h.iter().sum::<u64>().max(1) as f64;
                eprintln!(
                    "nemochonk L3 prune: dropped {}/{} L3-misses ({:.1}%), avg_kept={:.2}/{}, avg_dropped_weight={:.2}%/layer | L3-miss weight hist: <4%={:.1}% 4-6%={:.1}% 6-8%={:.1}% 8-10%={:.1}% 10-12%={:.1}% 12-15%={:.1}% 15-20%={:.1}% >=20%={:.1}%",
                    ps.l3_dropped,
                    ps.l3_candidates,
                    drop_pct,
                    avg_kept,
                    self.cfg.n_used,
                    avg_drop_w,
                    h[0] as f64 * 100.0 / htot,
                    h[1] as f64 * 100.0 / htot,
                    h[2] as f64 * 100.0 / htot,
                    h[3] as f64 * 100.0 / htot,
                    h[4] as f64 * 100.0 / htot,
                    h[5] as f64 * 100.0 / htot,
                    h[6] as f64 * 100.0 / htot,
                    h[7] as f64 * 100.0 / htot,
                );
            }
        }
    }
}

/// Rows per CPU task: enough tasks to keep every thread busy on one token's 10 experts (the slowest task bounds a layer).
const CPU_UP_ROWS: usize = 512;
const CPU_DOWN_ROWS: usize = 128;

/// Routed latent experts on the CPU: `lat_out[t] = sum_k w[t,k] * down_e(relu2(up_e(lat_in[t])))` with the weights read
/// from the mmap'd GGUF. Work is split into (expert, row-chunk) tasks; summation order matches a per-expert loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_latent_experts(
    g: &GgufFile,
    up_ti: &TensorInfo,
    down_ti: &TensorInfo,
    n_expert: usize,
    ids: &[u32],
    ws: &[f32],
    lat_in: &[f32],
    n_tok: usize,
    nu: usize,
    ld: usize,
    ffe: usize,
    relu_clamp: f32,
) -> Vec<f32> {
    let ud = g.tensor_data(up_ti);
    let dd = g.tensor_data(down_ti);
    let u_sl = ud.len() / n_expert;
    let d_sl = dd.len() / n_expert;
    let u_rb = u_sl / ffe;
    let d_rb = d_sl / ld;
    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
    for t in 0..n_tok {
        for k in 0..nu {
            let e = ids[t * nu + k] as usize;
            if e < n_expert {
                groups[e].push((t, ws[t * nu + k]));
            }
        }
    }
    let active: Vec<(usize, Vec<(usize, f32)>)> = groups.into_iter().enumerate().filter(|(_, p)| !p.is_empty()).collect();
    // Fast zero-alloc decode path (`n_tok == 1`): quantize `lat_in` once for all active experts,
    // write directly into flat output buffers via `par_chunks_mut`, and use hoisted `rows_dot_q8k`.
    if n_tok == 1 && ffe.is_multiple_of(256) && ld.is_multiple_of(CPU_DOWN_ROWS) {
        let up_q8k = ocak_cpu::q8::enabled() && ocak_cpu::q8::q8k_supported(up_ti.ty) && ld.is_multiple_of(256);
        let dn_q8k = ocak_cpu::q8::enabled() && ocak_cpu::q8::q8k_supported(down_ti.ty) && ffe.is_multiple_of(256);
        let n_act = active.len();
        let mut eu = vec![0.0f32; n_act * ffe];
        let up_chunk = 256usize.min(ffe);
        if up_q8k {
            let mut a = ocak_cpu::q8::Q8KAct::default();
            a.quantize(&lat_in[..ld]);
            eu.par_chunks_mut(up_chunk).enumerate().for_each(|(ci, dst)| {
                let cpe = ffe.div_ceil(up_chunk);
                let ai = ci / cpe;
                let r0 = (ci % cpe) * up_chunk;
                let e = active[ai].0;
                let rows = dst.len();
                let wr = &ud[e * u_sl + r0 * u_rb..e * u_sl + (r0 + rows) * u_rb];
                ocak_cpu::q8::rows_dot_q8k(up_ti.ty, wr, u_rb, &a, dst);
                for v in dst.iter_mut() {
                    *v = relu2_clamp_scalar(*v, relu_clamp);
                }
            });
        } else if ocak_cpu::q8::enabled() && ocak_cpu::q8::supported(up_ti.ty) && ld.is_multiple_of(32) {
            let mut a = ocak_cpu::q8::Q8Act::default();
            a.quantize(&lat_in[..ld]);
            eu.par_chunks_mut(up_chunk).enumerate().for_each(|(ci, dst)| {
                let cpe = ffe.div_ceil(up_chunk);
                let ai = ci / cpe;
                let r0 = (ci % cpe) * up_chunk;
                let e = active[ai].0;
                let rows = dst.len();
                let wr = &ud[e * u_sl + r0 * u_rb..e * u_sl + (r0 + rows) * u_rb];
                ocak_cpu::q8::rows_dot_q8(up_ti.ty, wr, u_rb, &a, dst);
                for v in dst.iter_mut() {
                    *v = relu2_clamp_scalar(*v, relu_clamp);
                }
            });
        } else {
            eu.par_chunks_mut(up_chunk).enumerate().for_each(|(ci, dst)| {
                let cpe = ffe.div_ceil(up_chunk);
                let ai = ci / cpe;
                let r0 = (ci % cpe) * up_chunk;
                let e = active[ai].0;
                let rows = dst.len();
                let wr = &ud[e * u_sl + r0 * u_rb..e * u_sl + (r0 + rows) * u_rb];
                gemm_serial(up_ti.ty, wr, &lat_in[..ld], dst, ld, rows, 1);
                for v in dst.iter_mut() {
                    *v = relu2_clamp_scalar(*v, relu_clamp);
                }
            });
        }
        let mut ed = vec![0.0f32; n_act * ld];
        let dn_chunk = CPU_DOWN_ROWS.min(ld);
        if dn_q8k {
            let acts: Vec<ocak_cpu::q8::Q8KAct> = eu
                .par_chunks_exact(ffe)
                .map(|row| {
                    let mut a = ocak_cpu::q8::Q8KAct::default();
                    a.quantize(row);
                    a
                })
                .collect();
            ed.par_chunks_mut(dn_chunk).enumerate().for_each(|(ci, dst)| {
                let cpe = ld.div_ceil(dn_chunk);
                let ai = ci / cpe;
                let r0 = (ci % cpe) * dn_chunk;
                let e = active[ai].0;
                let rows = dst.len();
                let wr = &dd[e * d_sl + r0 * d_rb..e * d_sl + (r0 + rows) * d_rb];
                ocak_cpu::q8::rows_dot_q8k(down_ti.ty, wr, d_rb, &acts[ai], dst);
            });
        } else {
            ed.par_chunks_mut(dn_chunk).enumerate().for_each(|(ci, dst)| {
                let cpe = ld.div_ceil(dn_chunk);
                let ai = ci / cpe;
                let r0 = (ci % cpe) * dn_chunk;
                let e = active[ai].0;
                let rows = dst.len();
                let wr = &dd[e * d_sl + r0 * d_rb..e * d_sl + (r0 + rows) * d_rb];
                gemm_serial(down_ti.ty, wr, &eu[ai * ffe..(ai + 1) * ffe], dst, ffe, rows, 1);
            });
        }
        let mut lat_out = vec![0.0f32; ld];
        for (ai, (_, pairs)) in active.iter().enumerate() {
            let w: f32 = pairs.iter().map(|&(_, w)| w).sum();
            let e_out = &ed[ai * ld..(ai + 1) * ld];
            for d in 0..ld {
                lat_out[d] += w * e_out[d];
            }
        }
        return lat_out;
    }

    let xs: Vec<Vec<f32>> = active
        .iter()
        .map(|(_, pairs)| {
            let mut x = Vec::with_capacity(pairs.len() * ld);
            for &(t, _) in pairs {
                x.extend_from_slice(&lat_in[t * ld..(t + 1) * ld]);
            }
            x
        })
        .collect();

    // One phase of (expert, row-chunk) tasks: y_e[t, r] = W_e[r, :] . x_e[t, :] for rows r of each chunk. IQ2_XS rows
    // use the integer superblock kernel on activations quantized once per (expert, token) with one scale per 256.
    let phase =
        |w: &[u8], sl: usize, rb: usize, ty: GgmlType, k: usize, m: usize, chunk: usize, xin: &[Vec<f32>], relu: bool| -> Vec<Vec<f32>> {
            let q8k = ocak_cpu::q8::enabled() && ocak_cpu::q8::q8k_supported(ty) && k.is_multiple_of(256);
            let acts: Vec<Vec<ocak_cpu::q8::Q8KAct>> = if q8k {
                xin.par_iter()
                    .map(|x| {
                        x.chunks_exact(k)
                            .map(|row| {
                                let mut a = ocak_cpu::q8::Q8KAct::default();
                                a.quantize(row);
                                a
                            })
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let tasks: Vec<(usize, usize)> = (0..active.len())
                .flat_map(|ai| (0..m).step_by(chunk).map(move |r0| (ai, r0)))
                .collect();
            let parts: Vec<Vec<f32>> = tasks
                .par_iter()
                .map(|&(ai, r0)| {
                    let e = active[ai].0;
                    let n_e = active[ai].1.len();
                    let rows = chunk.min(m - r0);
                    let mut y = vec![0.0f32; n_e * rows];
                    let wr = &w[e * sl + r0 * rb..e * sl + (r0 + rows) * rb];
                    if q8k {
                        for (t, a) in acts[ai].iter().enumerate() {
                            ocak_cpu::q8::rows_dot_q8k(ty, wr, rb, a, &mut y[t * rows..(t + 1) * rows]);
                        }
                    } else {
                        gemm_serial(ty, wr, &xin[ai], &mut y, k, rows, n_e);
                    }
                    if relu {
                        for v in &mut y {
                            *v = relu2_clamp_scalar(*v, relu_clamp);
                        }
                    }
                    y
                })
                .collect();
            let mut out: Vec<Vec<f32>> = active.iter().map(|(_, p)| vec![0.0f32; p.len() * m]).collect();
            for (&(ai, r0), y) in tasks.iter().zip(parts) {
                let n_e = active[ai].1.len();
                let rows = chunk.min(m - r0);
                for t in 0..n_e {
                    out[ai][t * m + r0..t * m + r0 + rows].copy_from_slice(&y[t * rows..(t + 1) * rows]);
                }
            }
            out
        };
    let eu = phase(ud, u_sl, u_rb, up_ti.ty, ld, ffe, CPU_UP_ROWS, &xs, true);
    let ed = phase(dd, d_sl, d_rb, down_ti.ty, ffe, ld, CPU_DOWN_ROWS, &eu, false);

    let mut lat_out = vec![0.0f32; n_tok * ld];
    for ((_, pairs), e_out) in active.iter().zip(&ed) {
        for (j, &(t, w)) in pairs.iter().enumerate() {
            let o_row = &mut lat_out[t * ld..(t + 1) * ld];
            let e_row = &e_out[j * ld..(j + 1) * ld];
            for i in 0..ld {
                o_row[i] += w * e_row[i];
            }
        }
    }
    lat_out
}

impl Executor for NemoChonkVkExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for (il, l) in self.layers.iter().enumerate() {
            match &l.ffn {
                VkFfn::Moe {
                    storage: MoeStorage::DiskCached { u_slice, d_slice, .. },
                    ..
                } => {
                    if let Some(l1) = self.cpu_l1[il].as_ref() {
                        let (h, m) = l1.stats();
                        t.hits += h;
                        t.misses += m;
                        t.fill_bytes += m * (*u_slice + *d_slice);
                        any = true;
                    }
                }
                VkFfn::Moe {
                    storage: MoeStorage::Gpu { cache: Some(c), .. },
                    ..
                } => {
                    c.add_to(&mut t, &self.ctx, self.cfg.n_expert);
                    any = true;
                }
                _ => {}
            }
        }
        any.then_some(t)
    }

    fn name(&self) -> String {
        format!("vulkan (nemochonk, {})", self.ctx.device_name())
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        self.seq.slot_alloc(id)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.seq.slot_swap(id)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.seq.slot_swap(id)
    }

    fn slot_state_free(&mut self, id: usize) {
        self.seq.slot_free(id);
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if !self.seq.grow_slots(steps)? {
            return Ok(None);
        }
        // Rows whose routed experts would not all fit in the smallest expert cache read them over PCIe: fewer at once.
        let ids = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                VkFfn::Moe {
                    storage: MoeStorage::Gpu { cache: Some(c), .. } | MoeStorage::DiskCached { cache: c, .. },
                    ..
                } => Some(c.slots.min(crate::expert_cache::MAX_IDS as u32) as usize),
                _ => None,
            })
            .min()
            .unwrap_or(usize::MAX);
        let group = (ids / self.cfg.n_used.max(1)).clamp(1, SLOT_ROWS);
        self.row_logits.clear();
        for g in steps.chunks(group) {
            self.rows = g.iter().map(RowSeq::of).collect();
            let tokens: Vec<u32> = g.iter().map(|s| s.token).collect();
            let r = self.run_chunk(&tokens, 0, false, false, false);
            self.rows.clear();
            r?;
        }
        Ok(Some(std::mem::take(&mut self.row_logits)))
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        self.seq.park(id, len)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        self.seq.unpark(id)
    }

    fn drop_parked(&mut self, id: usize) {
        self.seq.drop_parked(id);
    }

    fn parked_bytes(&self) -> u64 {
        self.seq.parked_bytes()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        if let Some(m) = self.mtp.as_mut() {
            m.reset();
        }
        self.seq.reset()
    }

    fn native_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn mtp_hidden(&self) -> &[f32] {
        &self.last_mtp_hidden
    }

    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        let head_h = {
            let m = self.mtp.as_mut().ok_or_else(|| EngineError::Unsupported("no native MTP".into()))?;
            m.step(&self.g, h, token, pos, false)?
                .ok_or_else(|| EngineError::Backend("nemochonk mtp: missing head_h".into()))?
        };
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);
        rec.update(&self.b.cur, 0, bytemuck::cast_slice(head_h));
        rec.barrier();
        rec.qmv(
            self.output.ty,
            &self.output.buf,
            0,
            &self.b.cur,
            0,
            &self.b.logits,
            0,
            self.cfg.n_embd as u32,
            self.cfg.n_vocab as u32,
        );
        rec.barrier();
        rec.argmax(&self.b.logits, 0, &self.b.argmax_out, self.cfg.n_vocab as u32);
        let mut id = [0u32; 1];
        rec.finish_and_read(&mut [(&self.b.argmax_out, 0, bytemuck::cast_slice_mut(&mut id))])
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(id[0])
    }

    fn mtp_warm(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let Some(m) = self.mtp.as_mut() else {
            return Err(EngineError::Unsupported("no native MTP".into()));
        };
        m.warm(&self.g, hs, tokens, pos0)
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let total = tokens.len();
        let ne = self.cfg.n_embd;
        let from = total.saturating_sub(tail);
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); total];
        let mut off = 0usize;
        while off < total {
            let end = (off + self.pb).min(total);
            let is_last = end == total;
            self.collect_from = (end > from).then(|| from.max(off) - off);
            let r = self.run_chunk(&tokens[off..end], pos0 + off, is_last, is_last, false);
            let cf = self.collect_from.take();
            r?;
            if let Some(f) = cf {
                for (i, row) in self.collected.chunks(ne).enumerate() {
                    rows[off + f + i] = row.to_vec();
                }
            }
            off = end;
        }
        Ok(rows)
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
        let cap_max = self.max_verify_drafts();
        let want = want_drafts.clamp(1, cap_max);
        match self.ensure_ver(want) {
            Ok(()) => {
                self.ver_cap = want;
                want
            }
            Err(e) => {
                eprintln!("ocak: nemochonk verify state not allocated ({e}); speculation off");
                self.ver_cap = 0;
                0
            }
        }
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self
            .verify(tokens, pos0, false)?
            .then(|| (std::mem::take(&mut self.ver_argmax), std::mem::take(&mut self.ver_hiddens))))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self
            .verify(tokens, pos0, true)?
            .then(|| (std::mem::take(&mut self.ver_logits), std::mem::take(&mut self.ver_hiddens))))
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, true)? {
            return Ok(None);
        }
        let mut ls = std::mem::take(&mut self.ver_logits);
        let mut hs = std::mem::take(&mut self.ver_hiddens);
        let l1 = ls.pop().unwrap();
        let l0 = ls.pop().unwrap();
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([l0, l1], [h0, h1])))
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
        let ids = std::mem::take(&mut self.ver_argmax);
        let mut hs = std::mem::take(&mut self.ver_hiddens);
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([ids[0], ids[1]], [h0, h1])))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let bt = self.ver_bt;
        if k + 1 >= bt {
            return Ok(());
        }
        let Some(v) = self.ver.as_ref() else {
            return Err(EngineError::Unsupported("no verify state".into()));
        };
        if k >= v.cap {
            return Err(EngineError::Unsupported(format!("rollback index {k} >= cap {}", v.cap)));
        }
        let mut rec = self.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        let mut copies = Vec::with_capacity(self.seq.work.conv.len() * 2);
        for i in 0..self.seq.work.conv.len() {
            let conv = &self.seq.work.conv[i];
            let state = &self.seq.work.state[i];
            let cs = conv.size();
            let ss = state.size();
            copies.push((&v.snaps[i].0, k as u64 * cs, conv, 0u64, cs));
            copies.push((&v.snaps[i].1, k as u64 * ss, state, 0u64, ss));
        }
        rec.copy_buf_regions(&copies);
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.run_chunk(&[token], pos, out.logits, out.hidden, false)?;
        Ok(())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        self.run_chunk(&[token], pos, false, false, true)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.pb).min(tokens.len());
            let is_last = end == tokens.len();
            self.run_chunk(&tokens[off..end], pos0 + off, is_last && out.logits, is_last && out.hidden, false)?;
            off = end;
        }
        Ok(())
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.seq.export().map(Some)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.seq.import(data)
    }

    fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn cpu_l1_lfu_protects_hot_expert_and_prewarm_is_deduped() {
        let mut l1 = CpuL1Cache::new(64, 4);
        // Pre-warm top 3 experts (10, 20, 30) with high counts.
        let c1 = l1.install_prewarmed(&[(10, 30), (20, 25), (30, 15)]);
        assert_eq!(c1.len(), 3);
        // Re-prewarming with overlap (10, 20) + one new (40) only copies (40).
        let c2 = l1.install_prewarmed(&[(10, 10), (20, 10), (40, 5)]);
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].0, 40);

        // One-shot burst (50, 51, 52) must evict lowest-frequency (40) & previous one-shots, NOT hot (10, 20)!
        let mut slots = [0u32; 4];
        let mut misses = Vec::new();
        l1.resolve(&[10, 50], &mut slots[..2], &mut misses);
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].0, 50);
        // Verify duplicate expert id in the same multi-token group is fetched only once.
        l1.resolve(&[51, 51, 20], &mut slots[..3], &mut misses);
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].0, 51);
        assert_eq!(slots[0], slots[1]);
        // Hot (10) and (20) must still be resident (hits)!
        l1.resolve(&[10, 20], &mut slots[..2], &mut misses);
        assert!(misses.is_empty(), "hot experts 10 and 20 must survive one-shot burst");
    }

    #[test]
    fn hc3_lookahead_fold_matches_explicit_write_then_read() {
        let s = [1.25f32, -0.75, 2.5];
        let u = 0.8f32;
        let mix = [0.9, 0.1, -0.05, 0.05, 0.85, 0.12, -0.04, 0.08, 0.92];
        let w = [0.4, -0.3, 0.6];
        let r_next = [0.5, 0.3, 0.2];
        // Explicit: hc3_write(s, u) then hc3_read(s_new, r_next)
        let s_new = [
            mix[0] * s[0] + mix[1] * s[1] + mix[2] * s[2] + w[0] * u,
            mix[3] * s[0] + mix[4] * s[1] + mix[5] * s[2] + w[1] * u,
            mix[6] * s[0] + mix[7] * s[1] + mix[8] * s[2] + w[2] * u,
        ];
        let explicit = dot3(r_next, s_new);
        // Folded: dot(fold_hc3_read(r_next, mix), s) + dot(r_next, w) * u
        let eff_r = fold_hc3_read(r_next, mix);
        let alpha = dot3(r_next, w);
        let folded = dot3(eff_r, s) + alpha * u;
        assert!((explicit - folded).abs() < 1e-5, "explicit={explicit} folded={folded}");

        // Across an intermediate None layer (with mix_mid and 0 delta)
        let mix_mid = [0.8, 0.15, 0.05, -0.1, 0.9, 0.2, 0.05, -0.05, 0.95];
        let s_mid = [
            mix_mid[0] * s_new[0] + mix_mid[1] * s_new[1] + mix_mid[2] * s_new[2],
            mix_mid[3] * s_new[0] + mix_mid[4] * s_new[1] + mix_mid[5] * s_new[2],
            mix_mid[6] * s_new[0] + mix_mid[7] * s_new[1] + mix_mid[8] * s_new[2],
        ];
        let explicit2 = dot3(r_next, s_mid);
        let r_mid = fold_hc3_read(r_next, mix_mid);
        let eff_r2 = fold_hc3_read(r_mid, mix);
        let alpha2 = dot3(r_mid, w);
        let folded2 = dot3(eff_r2, s) + alpha2 * u;
        assert!((explicit2 - folded2).abs() < 1e-5, "explicit2={explicit2} folded2={folded2}");
    }

    /// Time of a step with 1..4 rows (rows from different texts), an estimate for batched slots.
    #[test]
    #[ignore = "benchmark: OCAK_NEMOCHONK_TEST_MODEL"]
    fn step_rows_throughput() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(m) = std::env::var("OCAK_NEMOCHONK_TEST_MODEL") else {
            return;
        };
        let g = Arc::new(GgufFile::open(&m).unwrap());
        let tok = ocak_tok::Tokenizer::from_gguf(&g).unwrap();
        let mut ex = NemoChonkVkExec::new(g, 16384).unwrap();
        let kv: u64 = ex.seq.work.kv.iter().map(|b| b.size()).sum();
        let st: u64 = ex.seq.work.states().map(|b| b.size()).sum();
        eprintln!(
            "KV of 16384 tokens {} MiB ({} layers), recurrent state {} MiB",
            kv >> 20,
            ex.seq.work.kv.len(),
            st >> 20
        );
        let texts = [
            "def insert(self, key):\n    if self.root is None:\n        self.root = Node(key)\n        return\n    current = self.root\n    while True:\n        if key < current.key:\n            if current.left is None:\n                current.left = Node(key)\n                break\n            current = current.left\n        else:\n            if current.right is None:\n                current.right = Node(key)\n                break\n            current = current.right\n",
            "The Danube is the second-longest river in Europe. It flows through ten countries, more than any other river in the world, from the Black Forest in Germany to the Black Sea. Along its banks lie Vienna, Bratislava, Budapest and Belgrade, and for centuries it marked the frontier of the Roman Empire.",
            "Um einen Hefeteig zu machen, erwaermt man die Milch leicht und loest die Hefe darin auf. Dann gibt man Mehl, Zucker, Butter und ein Ei dazu und knetet alles zu einem glatten Teig, der an einem warmen Ort eine Stunde gehen muss, bis er sich verdoppelt hat.",
            "To solve the quadratic equation 3x^2 - 12x + 9 = 0, first divide both sides by 3 to get x^2 - 4x + 3 = 0. This factors into (x - 1)(x - 3) = 0, so the solutions are x = 1 and x = 3. We can check: 3 - 12 + 9 = 0 and 27 - 36 + 9 = 0.",
        ];
        let t: Vec<Vec<u32>> = texts.iter().map(|s| tok.encode(s, false, false)).collect();
        let n0 = 512usize;
        let ctx: Vec<u32> = (0..n0).map(|i| t[i / 60 % 4][i % 60]).collect();
        ex.reset_recurrent().unwrap();
        ex.forward_batch(
            &ctx,
            0,
            &[],
            Out {
                logits: true,
                hidden: false,
            },
        )
        .unwrap();
        for round in 0..3 {
            for n in 1usize..=4 {
                let mut pos = n0;
                let reps = 48;
                let mut t0 = Instant::now();
                for r in 0..reps + 8 {
                    if r == 8 {
                        t0 = Instant::now();
                    }
                    let row: Vec<u32> = (0..n).map(|i| t[i][(r + 3) % t[i].len()]).collect();
                    if n == 1 {
                        // Every text in turn, as separate chats would be stepped.
                        ex.forward_argmax(t[r % 4][(r / 4 + 3) % 60], pos, &[]).unwrap();
                    } else {
                        ex.forward_batch(
                            &row,
                            pos,
                            &[],
                            Out {
                                logits: true,
                                hidden: false,
                            },
                        )
                        .unwrap();
                    }
                    pos += n;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                eprintln!("round {round} rows {n}: {ms:.2} ms/step, {:.1} tok/s", n as f64 * 1e3 / ms);
            }
        }
    }

    #[test]
    fn cache_aware_l3_prune_never_drops_cached_and_renorms_weights() {
        let ids = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        // Shares sum to 2.0 (simulating exp_scale = 2.0); relative shares are 20%, 15%, 14%, 13%, 10%, 9%, 7%, 5%, 4%, 3%.
        let weights = [0.40f32, 0.30, 0.28, 0.26, 0.20, 0.18, 0.14, 0.10, 0.08, 0.06];
        // Mark the lowest-weight expert (index 9, 3%) as CACHED — it MUST NOT be pruned!
        // Uncached misses are indices 5 (9%), 6 (7%), 7 (5%), 8 (4%).
        let in_cache = [true, true, true, true, true, false, false, false, false, true];
        let cfg = L3PruneCfg {
            share_thresh: 0.08,
            max_drop: 2,
            min_keep: 5,
            renorm: true,
        };
        let (k_ids, k_w, dropped, drop_sh) = prune_l3_tail(&ids, &weights, &in_cache, &cfg);
        // Should drop ONLY the 2 lowest uncached misses < 8%: index 8 (4%) and index 7 (5%) -> keeps index 6 (7%) & cached index 9 (3%)!
        assert_eq!(dropped, 2);
        assert_eq!(k_ids, vec![10, 20, 30, 40, 50, 60, 70, 100]);
        assert!((drop_sh - 0.09).abs() < 1e-5, "dropped share={drop_sh}");
        let sum_w: f32 = k_w.iter().sum();
        assert!((sum_w - 2.0).abs() < 1e-5, "renormalized sum={sum_w} must match 2.0");
    }

    #[test]
    fn cache_aware_l3_prune_respects_min_keep_and_noop_when_disabled() {
        let ids = [1u32, 2, 3, 4, 5, 6];
        let weights = [0.50f32, 0.10, 0.10, 0.10, 0.10, 0.10];
        let all_miss = [false; 6];

        // Disabled (`share_thresh = 0.0`) must return exact unchanged inputs.
        let off = L3PruneCfg {
            share_thresh: 0.0,
            max_drop: 4,
            min_keep: 1,
            renorm: true,
        };
        let (k_ids, k_w, dropped, drop_sh) = prune_l3_tail(&ids, &weights, &all_miss, &off);
        assert_eq!(dropped, 0);
        assert_eq!(drop_sh, 0.0);
        assert_eq!(k_ids, ids);
        assert_eq!(k_w, weights);

        // Enabled with `min_keep = 5` can drop at most `6 - 5 = 1` expert even when `max_drop = 4`,
        // and `renorm = false` leaves surviving weights unscaled.
        let capped = L3PruneCfg {
            share_thresh: 0.20,
            max_drop: 4,
            min_keep: 5,
            renorm: false,
        };
        let (k_ids2, k_w2, dropped2, _) = prune_l3_tail(&ids, &weights, &all_miss, &capped);
        assert_eq!(dropped2, 1);
        assert_eq!(k_ids2.len(), 5);
        let sum_unscaled: f32 = k_w2.iter().sum();
        assert!((sum_unscaled - 0.90).abs() < 1e-5, "unscaled sum={sum_unscaled}");
    }
}
