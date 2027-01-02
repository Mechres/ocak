//! Vulkan executor for `qwen4exp`: hyper-connection mixers, gated DeltaNet / gated attention, router, shared
//! expert, routed experts and the output head all run on the GPU in one submit per token (two when the PLE layer
//! is reached). The routed experts live in VRAM for as many layers as fit, the rest in host-visible GTT memory that
//! the GPU reads over PCIe; layers that fit in neither fall back to the CPU (`Qwen4Exec`, which is also the
//! numerical reference and does the PLE n-gram gather).
use crate::alloc_ahead::AllocAhead;
use crate::disk_expert_store::DiskExpertStore;
use crate::draft_window::DraftWindow;
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::qwen4_exec::{split_linear_state, Hc, Mat, Mixer, Qwen4Exec};
use crate::split::Part;
use crate::vk_exec::{ImageRows, Verified};
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, SharedBuffer, VkContext, WType};
use std::ops::Range;
use std::sync::Arc;

/// Builds the bounded L2 RAM + L3 NVMe expert store and shared miss-staging buffer for `Place::DiskCached` layers.
fn build_disk_store(
    ctx: &Arc<VkContext>,
    g: &Arc<GgufFile>,
    layers_w: &[crate::qwen4_exec::Layer],
    layers: &[GLayer],
) -> Result<(DiskExpertStore, SharedBuffer, usize, usize), EngineError> {
    let layer_ts: Vec<Option<[&ocak_gguf::TensorInfo; 3]>> = layers_w
        .iter()
        .enumerate()
        .map(|(il, l)| {
            layers[il].exp.as_ref().is_some_and(|e| e.is_disk()).then_some([
                &l.ffn.gate_exps.info,
                &l.ffn.up_exps.info,
                &l.ffn.down_exps.info,
            ])
        })
        .collect();
    let policy = DiskExpertStore::configured_policy();
    let store = DiskExpertStore::from_gguf_with_policy(g, &layer_ts, policy)?;
    let max_exp = layers
        .iter()
        .filter_map(|l| l.exp.as_ref().filter(|e| e.is_disk()))
        .map(|e| (e.g_slice + e.u_slice + e.d_slice) as usize)
        .max()
        .unwrap_or(1)
        .next_multiple_of(16);
    let stage_cap = crate::expert_cache::MAX_IDS; // 32 experts (~39 MiB for IQ3_S)
    let ms = ctx.create_shared_buffer((stage_cap * max_exp) as u64).map_err(be)?;
    if policy.dynamic {
        eprintln!(
            "ocak: qwen4exp disk expert store: L2 RAM auto {}..{} MiB (initial {} MiB / {} slots, reserve {} MiB), direct_io={}, miss_stage {} MiB",
            policy.min_bytes >> 20,
            policy.max_bytes >> 20,
            store.l2_capacity_bytes() >> 20,
            store.l2_capacity_slots(),
            policy.reserve_bytes >> 20,
            store.is_direct_io(),
            (stage_cap * max_exp) >> 20
        );
    } else {
        eprintln!(
            "ocak: qwen4exp disk expert store: L2 RAM fixed {} MiB ({} slots), direct_io={}, miss_stage {} MiB",
            store.l2_capacity_bytes() >> 20,
            store.l2_capacity_slots(),
            store.is_direct_io(),
            (stage_cap * max_exp) >> 20
        );
    }
    Ok((store, ms, stage_cap, max_exp))
}

/// Whether lossy expert pruning / cache-routing bias may apply to this model.
/// Controlled by `OCAK_EXPERT_PRUNE_MODELS` (comma-separated case-insensitive substrings matched against
/// `general.name` and the GGUF filename). When unset or empty, returns `true` for backward compatibility.
fn expert_prune_allowed(allow_list: Option<&str>, model_name: &str, path_name: &str) -> bool {
    let Some(raw) = allow_list else {
        return true;
    };
    let pats: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if pats.is_empty() {
        return true;
    }
    let name = model_name.to_ascii_lowercase();
    let path = path_name.to_ascii_lowercase();
    pats.iter().any(|p| name.contains(p) || path.contains(p))
}

/// `(OCAK_EXPERT_K_ACTIVE, OCAK_EXPERT_K_ACTIVE_MIN_LAYER)`: from that layer on, only the first so many of a token's
/// experts run (0 = all).
fn active_experts() -> (u32, usize) {
    static V: std::sync::OnceLock<(u32, usize)> = std::sync::OnceLock::new();
    let read = |name| std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    *V.get_or_init(|| (read("OCAK_EXPERT_K_ACTIVE"), read("OCAK_EXPERT_K_ACTIVE_MIN_LAYER") as usize))
}

/// `(OCAK_CACHE_ROUTE_BIAS, OCAK_MISS_SKIP_THRESH)`, 0 = off: see `moe_topk_softmax_cecar_batch`.
fn cache_routing() -> (f32, f32) {
    static V: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    let read = |name| {
        let v = std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok());
        v.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    };
    *V.get_or_init(|| (read("OCAK_CACHE_ROUTE_BIAS"), read("OCAK_MISS_SKIP_THRESH")))
}

/// Optional MTP-only (layer `self.layers.len()`) routing override: `(OCAK_MTP_EXPERT_K_ACTIVE, OCAK_MTP_CACHE_ROUTE_BIAS)`.
/// Strictly lossless because target-model verify still validates every draft token against the full model.
fn mtp_routing() -> (u32, f32) {
    static V: std::sync::OnceLock<(u32, f32)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let k = std::env::var("OCAK_MTP_EXPERT_K_ACTIVE")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        let b = std::env::var("OCAK_MTP_CACHE_ROUTE_BIAS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        (k, b)
    })
}

/// Records with deferred barriers (OCAK_QWEN4_DEFER=0 turns them off): a dispatch is followed by a barrier only where
/// the recording asks for one, so independent work in one phase (the down experts' cache fill next to the gate/up
/// matvecs, the shared expert next to the routed ones, q/k/v and the router) can overlap on the GPU.
fn defer_barriers() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QWEN4_DEFER").map_or(true, |v| v != "0"))
}

/// Main-queue sync points reserved for one prefill chunk (`run_inputs`): on drop, the ones never submitted (early
/// exit, error) are signaled from the host so no copy waits on them forever.
struct MainPoints<'a>(&'a Arc<VkContext>, u64, bool);

impl Drop for MainPoints<'_> {
    fn drop(&mut self) {
        if self.2 {
            self.0.release_main_points(self.1);
        }
    }
}

fn be(e: ocak_vk::VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

struct GMat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    row_bytes: u64,
}

impl GMat {
    fn rows_off(&self, rows: u32) -> u64 {
        rows as u64 * self.row_bytes
    }
}

struct GHc {
    norm: Buffer,
    down: GMat,
    up: GMat,
    /// Whether `down` also produces the `hc` inject values (4 extra rows).
    inject: bool,
}

/// Sparse-attention indexer of a full layer on the device, with its caches of raw and pooled keys.
struct GIdx {
    q_proj: GMat,
    k_proj: GMat,
    q_norm: Buffer,
    k_norm: Buffer,
    raw: Buffer,
    pooled: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum GMixer {
    Linear {
        qkvz: GMat,
        ba: GMat,
        out: GMat,
        conv_w: Buffer,
        dt_bias: Buffer,
        a: Buffer,
        norm: Buffer,
        conv_state: Buffer,
        ssm_state: Buffer,
    },
    Full {
        q: GMat,
        k: GMat,
        v: GMat,
        o: GMat,
        q_norm: Buffer,
        k_norm: Buffer,
        /// This layer's own KV buffer (one per attention layer: no shared 4 GiB-limited buffer, and a layer can be
        /// replaced by a bigger one without touching the others). In RBA mode this holds the canonical cold KV in GTT.
        kv: Buffer,
        idx: Option<GIdx>,
        /// Optional fixed-size VRAM LRFU KV-page bank backing sparse attention at long context.
        rba: Option<Box<crate::rba_kv::RbaGpuBank>>,
    },
}

/// Geometry of a quantized expert matrix without owning a device buffer.
#[derive(Clone, Copy)]
struct GMatMeta {
    ty: WType,
    k: u32,
    m: u32,
    row_bytes: u64,
}

impl GMatMeta {
    fn from_gmat(m: &GMat) -> Self {
        Self {
            ty: m.ty,
            k: m.k,
            m: m.m,
            row_bytes: m.row_bytes,
        }
    }

    fn from_mat(m: &Mat) -> Result<Self, EngineError> {
        let ty = WType::from_ggml(m.info.ty).map_err(be)?;
        let k = m.info.ne[0] as u32;
        Ok(Self {
            ty,
            k,
            m: m.info.ne[1] as u32,
            row_bytes: ty.row_bytes(k) as u64,
        })
    }
}

enum ExpBacking {
    /// Stacked `[n_expert]` buffers in VRAM (`in_gtt == false`) or host-visible GTT (`in_gtt == true`).
    Buffers {
        gate: Buffer,
        up: Buffer,
        down: Buffer,
        in_gtt: bool,
    },
    /// No full-layer GTT allocation: L1 LRU cache in VRAM backed by `DiskExpertStore` (L2 RAM + L3 NVMe).
    Disk,
}

/// Routed experts of one layer on the device: stacked `[n_expert]` tensors in VRAM or GTT, or disk-backed L1 cache.
struct GExp {
    gate: GMatMeta,
    up: GMatMeta,
    down: GMatMeta,
    backing: ExpBacking,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    /// VRAM LRU cache of this host-resident or disk-backed layer's experts (decode and short batches).
    cache: Option<crate::expert_cache::ExpertCache>,
}

impl GExp {
    fn in_gtt(&self) -> bool {
        matches!(self.backing, ExpBacking::Buffers { in_gtt: true, .. })
    }

    fn is_disk(&self) -> bool {
        matches!(self.backing, ExpBacking::Disk)
    }

    fn buffers(&self) -> Option<(&Buffer, &Buffer, &Buffer)> {
        match &self.backing {
            ExpBacking::Buffers { gate, up, down, .. } => Some((gate, up, down)),
            ExpBacking::Disk => None,
        }
    }
}

/// Per-token embedding (PLE) layer on the device: low-rank key/value projections of the n-gram embedding gate the
/// residual streams, plus a dilated depthwise conv over the history of earlier normalized vectors.
struct GPle {
    key: GMat,
    value: GMat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv: Buffer,
}

/// Rows of the prompt tail the MTP head can warm its KV with in one submit.
const MTP_WARM_ROWS: usize = 256;
/// Most pairs that wait for the next draft (`pending_mtp_warm`); they fit before a full warm-up.
const MTP_WAITING: usize = 4;

/// The MTP head on the device: one full-attention block with its own KV / indexer caches, the `eh_proj` fusing the
/// token embedding with the main model's 4-stream residual, and its head mixer. Its routed experts live in host memory.
struct GMtp {
    layer: GLayer,
    /// Independent token capacity for the MTP drafter's own KV/indexer buffers (starts at `MTP_CAP0`,
    /// grows only if a single response generates past it, instead of scaling with prompt context).
    cap: usize,
    eh: GMat,
    enorm: Buffer,
    hnorm: Buffer,
    head: GHc,
    /// `[stream][enorm(e); hnorm(h_s)]` input rows of `eh_proj`.
    in4: Buffer,
    emb: Buffer,
    /// Warm-up inputs: residual rows and embeddings of up to `MTP_WARM_ROWS` pairs.
    hrows: Buffer,
    erows: Buffer,
    amax: Buffer,
}

/// Speculative-verify state: DeltaNet rollback snapshots (one slot per verified token but the last), the PLE history
/// before the chunk, and per-row logits / argmax outputs.
struct Ver {
    /// Per linear layer: (conv snapshots, ssm snapshot or double-buffer backup, replay qkv_conv, replay interleaved ba).
    snaps: Vec<(Buffer, Buffer, Buffer, Buffer)>,
    ple_snap: Buffer,
    vlogits: Buffer,
    vargmax: Buffer,
    cap: usize,
    dblbuf: bool,
}

fn dn_dblbuf_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_VK_DN_DBLBUF").map_or(true, |v| v != "0"))
}

struct GLayer {
    ple: Option<GPle>,
    exp: Option<GExp>,
    hc_attn: GHc,
    hc_ffn: GHc,
    mixer: GMixer,
    router: GMat,
    gate_sh: GMat,
    up_sh: GMat,
    down_sh: GMat,
    sg: GMat,
}

struct Bufs {
    ple_e: Buffer,
    ple_key: Arc<Buffer>,
    ple_keyn: Arc<Buffer>,
    ple_qn: Arc<Buffer>,
    ple_val: Arc<Buffer>,
    ple_g: Arc<Buffer>,
    ple_nrm: Buffer,
    /// The last `(kern - 1) * dil` normalized PLE vectors before the current chunk, oldest first (zero when missing).
    ple_hist: Buffer,
    ple_tmp: Buffer,
    res: Buffer,
    xn: Buffer,
    li: Buffer,
    lo: Buffer,
    inj_a: Buffer,
    inj_f: Buffer,
    gate: Buffer,
    mixed: Buffer,
    block: Buffer,
    moe_up: Buffer,
    qkv_raw: Arc<Buffer>,
    z: Arc<Buffer>,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Arc<Buffer>,
    dn_out: Arc<Buffer>,
    dn_norm: Arc<Buffer>,
    q_full: Arc<Buffer>,
    q: Buffer,
    g: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    router: Buffer,
    sh_g: Buffer,
    sh_u: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    moe_list: Buffer,
    factors: Buffer,
    /// (t, h, w) RoPE triple of each token of the chunk, and of every cache position (for the indexer's block keys).
    rope_pos: Buffer,
    pos3_all: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    idx_k: Buffer,
    idx_q: Buffer,
    idx_score: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    rba_misses: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    e_gate: Arc<Buffer>,
    e_up: Arc<Buffer>,
    e_act: Arc<Buffer>,
    e_tmp: Buffer,
    logits: Buffer,
    pt: Buffer,
}

/// Model widths the chunk-sized scratch (`Bufs`) is built from (`make_bufs`).
#[derive(Clone)]
struct BufDims {
    n: usize,
    hc: usize,
    q_dim: usize,
    conv_ch: usize,
    vh_sd: usize,
    vh: usize,
    kv_dim: usize,
    n_exp: usize,
    n_used: usize,
    ple_dim: usize,
    ple_hist_rows: usize,
    hc_out: usize,
    n_ff_sh: usize,
    n_ff_exp: usize,
    idx_dim: usize,
    idx_heads: usize,
    idx_top_k: usize,
    idx_kpool: usize,
    n_vocab: usize,
}

/// The scratch for prefill chunks of `p` tokens (and the sequence buffers sized with it: PLE history, the RoPE triples
/// for `cap` positions plus `pad`, the page table `pt`).
fn make_bufs(ctx: &Arc<VkContext>, d: &BufDims, p: usize, cap: usize, pad: usize, pt: Buffer) -> Result<Bufs, EngineError> {
    let z = |n: usize| zeros(ctx, n);
    // Scratch with disjoint lifetimes shares memory. The PLE temporaries are live only inside `rec_ple`, between
    // two layers, when the mixer scratch of the previous layer is dead; the routed-expert intermediates are live
    // only in the FFN half of a layer, when the DeltaNet scratch is dead. A global barrier separates the halves.
    let own = |len: usize| zeros(ctx, len).map(Arc::new);
    let share = |donor: &Arc<Buffer>, len: usize| -> Result<Arc<Buffer>, EngineError> {
        if donor.size() >= (len * 4) as u64 {
            Ok(donor.clone())
        } else {
            own(len)
        }
    };
    let (qkv_raw, qkv_conv, q_full) = (own(p * d.conv_ch)?, own(p * d.conv_ch)?, own(p * 2 * d.q_dim)?);
    let (dn_z, dn_out, dn_norm) = (own(p * d.vh_sd)?, own(p * d.vh_sd)?, own(p * d.vh_sd)?);
    let ple_key = share(&qkv_raw, p * d.hc * d.n)?;
    let ple_keyn = share(&qkv_conv, p * d.hc * d.n)?;
    let ple_qn = share(&q_full, p * d.hc * d.n)?;
    // `ple_key` is dead once its norm is written, before `ple_gate` writes `ple_g` (a barrier sits between).
    let ple_g = ple_key.clone();
    let ple_val = share(&dn_norm, p * d.n)?;
    let e_gate = share(&dn_z, p * d.n_used * d.n_ff_exp.max(512))?;
    let e_up = share(&dn_out, p * d.n_used * d.n_ff_exp.max(512))?;
    let e_act = share(&dn_norm, p * d.n_used * d.n_ff_exp.max(512))?;
    Ok(Bufs {
        res: z(p * d.hc * d.n)?,
        xn: z(p * d.hc * d.n)?,
        li: z(p * (d.hc * d.n).min(512).max(d.hc_out))?,
        ple_e: z(p * d.ple_dim)?,
        ple_key,
        ple_keyn,
        ple_qn,
        ple_val,
        ple_g,
        ple_nrm: z(p * d.hc * d.n)?,
        ple_hist: z(d.ple_hist_rows * d.hc * d.n)?,
        ple_tmp: z(d.ple_hist_rows * d.hc * d.n)?,
        lo: z(p * d.hc_out.max(256))?,
        inj_a: z(p * d.hc.max(4))?,
        inj_f: z(p * d.hc.max(4))?,
        gate: z(p * d.hc * d.n)?,
        mixed: z(p * d.n)?,
        block: z(p * d.n)?,
        moe_up: z(p * d.n)?,
        qkv_raw,
        z: dn_z,
        alpha: z(p * d.vh)?,
        beta: z(p * d.vh * 2)?,
        qkv_conv,
        dn_out,
        dn_norm,
        q_full,
        q: z(p * d.q_dim)?,
        g: z(p * d.q_dim)?,
        k: z(p * d.kv_dim)?,
        v: z(p * d.kv_dim)?,
        attn: z(p * d.q_dim)?,
        router: z(p * d.n_exp)?,
        sh_g: z(p * d.n_ff_sh.max(512))?,
        sh_u: z(p * d.n_ff_sh.max(512))?,
        sh_mid: z(p * d.n_ff_sh.max(512))?,
        sh_out: z(p * d.n)?,
        sg: z(p * 4)?,
        moe_list: z(d.n_exp * (p + 1))?,
        factors: z(16)?,
        rope_pos: z(p * 3)?,
        pos3_all: z((cap + pad) * 3)?,
        cache_ids: z((p * d.n_used).max(crate::expert_cache::MAX_IDS_LIMIT))?,
        cache_misses: z(1 + 2 * crate::expert_cache::MAX_IDS_LIMIT)?,
        idx_k: z(p * d.idx_dim.max(1))?,
        idx_q: z(p * d.idx_heads.max(1) * d.idx_dim.max(1))?,
        idx_score: z(ocak_vk::idx_score_rows(cap, d.idx_kpool, p) * (cap / d.idx_kpool.max(1) + 8))?,
        idx_ids: z(p * (d.idx_top_k / d.idx_kpool.max(1)).max(1))?,
        idx_cnt: z(p)?,
        rba_misses: z(1 + 2 * crate::rba_kv::RBA_MAX_PAGES)?,
        top_ids: z(p * d.n_used)?,
        top_w: z(p * d.n_used)?,
        e_gate,
        e_up,
        e_act,
        e_tmp: z(p * d.n_used.max(d.hc) * d.n)?,
        logits: z(d.n_vocab)?,
        pt,
    })
}

/// Everything one sequence leaves behind on the device and the CPU: full-attention KV and indexer key caches, DeltaNet
/// conv/SSM states, the RoPE triples of its positions, the PLE conv history and the token history. The working
/// sequence's set lives in the layers and `Bufs`; each multi-slot sequence owns one, exchanged with the working one by
/// handle (`swap_seq`), so loading or saving a slot copies nothing.
struct SeqSet {
    cap: usize,
    /// Whether this set's buffers are in host-visible GTT memory (VRAM was full when it was made).
    gtt: bool,
    /// Per full-attention layer: KV, and the indexer's (raw, pooled) key caches.
    full: Vec<(Buffer, Option<(Buffer, Buffer)>)>,
    /// Per linear layer: (conv state, SSM state).
    lin: Vec<(Buffer, Buffer)>,
    pos3_all: Buffer,
    ple_hist: Buffer,
    cpu: crate::qwen4_exec::State,
    /// Per-slot MTP drafter state (own KV / indexer caches and capacity), swapped with `GMtp` around a step.
    mtp: Option<MtpSlot>,
    /// Deferred single-row drafter KV gap-fills belonging to this slot (see `pending_mtp_warm`).
    pending_warm: Vec<(Vec<f32>, u32, usize)>,
    /// High-water token position written in this sequence (swapped with `seq_written_pos`).
    written_pos: usize,
}

/// Bytes of a sequence copied at a time between the GPU and the disk (`save_sequence`, `save_ring_sequence`).
pub(crate) const SEQ_PIECE: usize = 64 << 20;

/// One allocation plan is used both for placement and for creating the buffers.
#[derive(Clone, Copy)]
struct DraftLayout {
    cap: usize,
    kv: u64,
    index: Option<(u64, u64)>,
    raw_gtt: bool,
}

impl DraftLayout {
    fn vram(self) -> u64 {
        self.kv + self.index.map_or(0, |(raw, pooled)| pooled + if self.raw_gtt { 0 } else { raw })
    }
}

#[test]
fn slot_mtp_budget_counts_only_device_buffers() {
    let mut plan = DraftLayout {
        cap: 256,
        kv: 4096,
        index: Some((1024, 512)),
        raw_gtt: false,
    };
    assert_eq!(plan.vram(), 5632);
    plan.raw_gtt = true;
    assert_eq!(plan.vram(), 4608);
    plan.index = None;
    assert_eq!(plan.vram(), 4096);
}

/// Per-slot buffers of the native MTP drafter block (Qwen4 multi-slot MTP).
struct MtpSlot {
    kv: Buffer,
    raw: Option<Buffer>,
    pooled: Option<Buffer>,
    cap: usize,
}

/// One row of a multi-slot decode step: the sequence's slot, its cache position and its RoPE position.
#[derive(Clone, Copy)]
struct RowSeq {
    slot: usize,
    pos: usize,
    rope: i32,
}

/// Most sequences one multi-slot submit carries (more are run in groups).
const MAX_ROWS: usize = 8;

/// Per-row scratch of a multi-slot step: the sequence-state kernels read and write rows at offset 0, so each row's
/// slice is copied here, stepped against its own sequence's state, and copied back.
struct RowScratch {
    qkv_raw: Buffer,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Buffer,
    dn_out: Buffer,
    q: Buffer,
    attn: Buffer,
    idx_q: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    ple_nrm: Buffer,
    ple_g: Buffer,
    ple_res: Buffer,
    ple_tmp: Buffer,
}

pub struct Qwen4VkExec {
    cpu: Qwen4Exec,
    ctx: Arc<VkContext>,
    layers: Vec<GLayer>,
    head: GHc,
    output: GMat,
    b: Bufs,
    /// VRAM copies of one layer's experts (gate, up, down) for the grouped matmuls over host-resident layers.
    stage: Option<[Buffer; 3]>,
    /// Second staging set (`stage_overlap`): prefill copies the next host layer's experts into one set while the
    /// current layer's matmuls read the other.
    stage2: Option<[Buffer; 3]>,
    /// Host-resident experts are read in place by the prefill matmuls, with no staging copy (`direct_host_experts`).
    direct_host: bool,
    /// Bounded L2 RAM + L3 NVMe store backing `Place::DiskCached` layers (0 MiB GTT).
    disk_store: Option<DiskExpertStore>,
    /// Persistently mapped staging buffer for uploading missed experts into L1 VRAM slots.
    miss_stage: Option<SharedBuffer>,
    /// Maximum experts that fit in `miss_stage` at once, and byte stride per expert record.
    miss_stage_cap: usize,
    miss_stage_stride: usize,
    /// Reusable bounce buffer for streaming full `DiskCached` layers into `stage` on long prefills.
    prefill_bounce: Vec<u8>,
    /// Timestamps throttling live L1 VRAM pressure checks and replans.
    last_vram_check: std::time::Instant,
    last_vram_replan: std::time::Instant,
    /// Context limit, and the token capacity the KV, indexer and MTP caches are allocated for now (`grow`).
    max_ctx: usize,
    cap: usize,
    /// Prefill chunk (tokens): 2048 on 14+ GiB GPUs, 1024 on <=12 GiB GPUs (`OCAK_QWEN4_PB` overrides). Raised to
    /// `pb_lend` while a long prompt borrows expert-cache VRAM (`lend_for`).
    pb: usize,
    pb_base: usize,
    /// Bigger chunk a long prompt may borrow expert-cache VRAM for (0: never).
    pb_lend: usize,
    /// Chunk padding of the sequence buffers: `max(pb_base, pb_lend)`.
    pb_pad: usize,
    /// VRAM the expert caches have lent to the bigger chunk's scratch right now (0 when not lending).
    lent: u64,
    /// Per-tensor byte sizes of one on-demand `DiskCached` prefill staging set (`[gate, up, down]`), and VRAM
    /// temporarily borrowed from L1 caches while `stage` is live for streamed prefill.
    disk_stage_need: [u64; 3],
    stage_lent: u64,
    bd: BufDims,
    /// First capacity: the tiers are this doubled.
    cap_base: usize,
    shrink_on: bool,
    prune_allowed: bool,
    gguf: Arc<GgufFile>,
    gs: GrowState,
    /// Text RoPE offset (positions after images) and, for the chunk being recorded, whether it needs the multimodal
    /// rotary kernel (and otherwise at which position its rotation starts).
    delta: i64,
    /// OCAK_QWEN4_PROF: wall-clock seconds per phase of single-token steps, summed (see `run_inputs`).
    prof: Option<([f64; 8], usize)>,
    /// OCAK_QWEN4_TRACE=file: the routed expert ids of every layer for every decoded token (cache studies).
    trace: Option<(Buffer, std::io::BufWriter<std::fs::File>)>,
    chunk_mrope: bool,
    chunk_rope0: i64,
    /// `keep_linear_state`: the position asked for, then what was kept.
    keep_at: Option<usize>,
    kept: Option<(usize, Vec<u8>)>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    ple_layer: Option<usize>,
    mtp: Option<GMtp>,
    ver: Option<Ver>,
    /// Drafted tokens per verify the snapshots are sized for (set by `reserve_verify_state`).
    ver_cap: usize,
    /// Tokens of the verify chunk being run (0 outside verify).
    vbt: usize,
    /// Whether the running verify chunk reads its per-row logits back (sampled verify); greedy verify needs only the
    /// device argmax of each row (~1 MB of logits per row saved).
    vlogits_out: bool,
    /// Verify outputs of the last verify: logits rows, argmax per row, and the 4-stream residual rows.
    vout: (Vec<Vec<f32>>, Vec<u32>, Vec<f32>),
    /// Logits rows handed back by `recycle_logits`, for the next verify.
    spare_logits: Vec<Vec<f32>>,
    /// Also read back the last token's 4-stream residual (the MTP head's `h`) after a plain forward.
    want_h: bool,
    h_last: Vec<f32>,
    /// Prefill tail collection: first chunk-local row whose residual is wanted, and the rows read back.
    collect_from: Option<usize>,
    collected: Vec<f32>,
    /// Single-row MTP KV gap-fills deferred from `mtp_warm` and folded into the next `mtp_draft_step` submit.
    pending_mtp_warm: Vec<(Vec<f32>, u32, usize)>,
    /// The part of the vocabulary the MTP head looks at.
    mtp_window: DraftWindow,
    /// Copies of the linear state to take between prefill chunks (`plan_linear_snaps`), and those taken.
    snap_plan: Option<crate::linear_snaps::SnapPlan>,
    snaps: Vec<(usize, bool, Vec<u8>)>,
    /// PLE conv kernel and dilation (1, 1 without PLE).
    ple_conv: (u32, u32),
    n_vocab: usize,
    /// Multi-slot sequence states by slot id (`slot_state_alloc`).
    slots: Vec<Option<SeqSet>>,
    /// Finished sequences parked in host memory by the engine (`park_sequence`): the valid length and a copy of the set.
    parked: Vec<Option<(usize, SeqSet)>>,
    /// Whether the working sequence's buffers are in GTT (a slot's set swapped in).
    seq_gtt: bool,
    /// Rows of the multi-slot step being recorded (empty: the chunk is consecutive tokens of the working sequence).
    rows: Vec<RowSeq>,
    row_scratch: Vec<RowScratch>,
    /// Logits of every row of a multi-slot step (`MAX_ROWS` x vocabulary), and the last step's rows read back.
    row_logits_buf: Option<Buffer>,
    row_logits: Vec<f32>,
    /// Token capacity the capacity-sized scratch (`idx_score`, the identity page table) is allocated for: the largest
    /// capacity of the working set and every slot set.
    scratch_cap: usize,
    /// The model's number of `layers[0]`, and whether its last layer is here: a part of a split model (`Part`).
    first: usize,
    is_last: bool,
    /// The residuals after this part's last layer, for the next card.
    handed: Vec<f32>,
    /// RBA VRAM KV-page bank configuration and live state.
    rba_cfg: crate::rba_kv::RbaConfig,
    rba_tier: crate::rba_kv::RbaTier,
    rba_nvme_cfg: crate::rba_nvme::RbaNvmeConfig,
    rba_nvme: Option<crate::rba_nvme::RbaNvmeStore>,
    rba_nvme_bufs: Option<RbaNvmeBufs>,
    /// Per-full-layer upper bound (exclusive) of dense pages (`0..n`) currently mirrored in `bank.bank`.
    rba_nvme_dense_synced: Vec<u32>,
    /// Per-full-layer adaptive sparse-prefill slice size (`0` = default `rba_cfg.prefill_slice`).
    rba_nvme_slice: Vec<u32>,
    is_apu: bool,
    pooled_f16: bool,
    rba_inval_from: Option<u32>,
    rba_last_pos: usize,
    /// High-water token position written in the current sequence (for exact VRAM/GTT -> NVMe migration).
    seq_written_pos: usize,
    /// True while `ensure_slot_cap` temporarily removes a slot from `self.slots` to grow it,
    /// keeping `slot_mode()` true even when only one slot is active.
    in_slot_op: bool,
    /// True once the one-line `OCAK_RBA_COLD=nvme` opt-in hint has been printed for this instance.
    rba_nvme_hinted: bool,
    verify_pos0: usize,
    rba_prof_steps: usize,
}

/// Persistently mapped staging buffers used when `Qwen4VkExec` runs Phase 2 NVMe cold KV.
struct RbaNvmeBufs {
    /// Mapped `rba_misses` buffer (`1 + 2 * RBA_MAX_PAGES` u32s).
    misses: SharedBuffer,
    /// Shared 4K-aligned staging buffer (`stage_pages * disk_stride` bytes), reused sequentially across
    /// full-attention layers for both `kv_write_batch` prefill chunks and `fetch_misses_to_stage`.
    stage: SharedBuffer,
    stage_pages: usize,
    /// Per-layer decode/verify `kv_write` staging (`n_full * 2 * page_bytes` bytes).
    tail: SharedBuffer,
    /// Lazily allocated packed (`page_bytes` stride) overflow staging buffer (`RBA_MAX_MISSES * page_bytes`)
    /// for 64-token sparse prefill slices whose union of unique pages exceeds VRAM bank capacity.
    overflow_stage: Option<SharedBuffer>,
    /// Reusable CPU scratch for extracting missed logical page IDs before fetching into `stage`.
    miss_pages: Vec<u32>,
    /// Reusable CPU scratch for extracting tagged overflow page IDs before fetching into `overflow_stage`.
    ov_pages: Vec<u32>,
    /// Cumulative overflow pages served via `overflow_stage` (for `OCAK_RBA_PROF=1`).
    ov_served_pages: u64,
}

/// One input position: its embedding (token or image; on every card but the first the residuals of all streams), the token the PLE hash sees, and its RoPE triple.
struct Inp {
    emb: Vec<f32>,
    hist_tok: u32,
    rope: [i32; 3],
}

fn upload_mat(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    let raw = g.tensor_data(&m.info);
    let buf = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
    ctx.upload(&buf, 0, raw).map_err(be)?;
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

/// Bytes of host memory that `experts_ahead` allocates before they are needed.
const EXPERTS_AHEAD: u64 = 256 << 20;

/// Allocates the host memory of the experts of all `Place::Host` layers on another thread, in the order `build_exp` takes
/// it. Windows with a discrete card only: not measured elsewhere, and with shared memory it would compete with the
/// buffers in "VRAM". Where the layers go is decided before and does not depend on it.
fn experts_ahead(ctx: &Arc<VkContext>, g: &GgufFile, layers: &[[&Mat; 3]], place: &[Place]) -> Option<AllocAhead<Buffer>> {
    if !cfg!(windows) || ctx.is_integrated() {
        return None;
    }
    let host = layers.iter().zip(place).filter(|(_, p)| matches!(p, Place::Host(_)));
    let sizes: Vec<u64> = host.flat_map(|(w, _)| w.map(|m| g.tensor_data(&m.info).len() as u64)).collect();
    if sizes.is_empty() {
        return None;
    }
    let ctx = Arc::clone(ctx);
    AllocAhead::start(sizes, EXPERTS_AHEAD, move |bytes| ctx.create_gtt_weights(bytes).ok())
}

/// Uploads a stacked expert tensor to VRAM (`gtt == false`) or into host-visible GTT memory, allocated by `ahead` if given.
fn upload_experts(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat, gtt: bool, ahead: Option<&AllocAhead<Buffer>>) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    let raw = g.tensor_data(&m.info);
    let ready = if gtt { ahead.and_then(|a| a.take(raw.len() as u64)) } else { None };
    let buf = if let Some(b) = ready {
        ctx.fill_gtt_weights(&b, raw).map_err(be)?;
        b
    } else if gtt {
        ctx.create_gtt_buffer_from_slice(raw).map_err(be)?
    } else {
        let b = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
        ctx.upload(&b, 0, raw).map_err(be)?;
        b
    };
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

fn upload_f32(ctx: &Arc<VkContext>, data: &[f32]) -> Result<Buffer, EngineError> {
    let buf = ctx.create_device_buffer((data.len() * 4).max(16) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(data)).map_err(be)?;
    Ok(buf)
}

fn zeros(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    upload_f32(ctx, &vec![0f32; n.max(4)])
}

fn zeros_gtt(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    let data = vec![0f32; n.max(4)];
    ctx.create_gtt_buffer_from_slice(bytemuck::cast_slice(&data)).map_err(be)
}

fn zeros_idx_raw(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    if crate::qwen4_exec::qwen4_raw_in_gtt() {
        zeros_gtt(ctx, n)
    } else {
        zeros(ctx, n)
    }
}

/// Replaces `buf` with a `new_bytes` one (zeroed when `zero`); growing (or migrating heap) copies the old contents over.
fn regrow_in(ctx: &Arc<VkContext>, buf: &mut Buffer, new_bytes: u64, zero: bool, in_gtt: bool) -> Result<(), EngineError> {
    regrow_in_heap(ctx, buf, new_bytes, zero, in_gtt, false)
}

fn regrow_in_heap(
    ctx: &Arc<VkContext>,
    buf: &mut Buffer,
    new_bytes: u64,
    zero: bool,
    in_gtt: bool,
    force_realloc: bool,
) -> Result<(), EngineError> {
    if new_bytes == buf.size() && !force_realloc {
        return Ok(());
    }
    let nb = if in_gtt {
        if zero {
            zeros_gtt(ctx, (new_bytes / 4) as usize)?
        } else {
            ctx.create_gtt_buffer(new_bytes).map_err(be)?
        }
    } else if zero {
        zeros(ctx, (new_bytes / 4) as usize)?
    } else {
        ctx.create_device_buffer(new_bytes).map_err(be)?
    };
    // Growing or migrating VRAM <-> GTT keeps the existing prefix; shrinking in place only runs on dead buffers.
    let keep = if new_bytes > buf.size() || force_realloc {
        buf.size().min(new_bytes)
    } else {
        0
    };
    if keep > 0 {
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.copy_buf_region(buf, 0, &nb, 0, keep);
        rec.finish_and_wait().map_err(be)?;
    }
    *buf = nb;
    Ok(())
}

/// Whether prefill reads host-resident experts in place instead of copying each layer into VRAM staging buffers first.
/// On an APU / integrated GPU "VRAM" is the same system RAM, so the copy only moves bytes from RAM to RAM; there it is
/// on by default. `OCAK_QWEN4_NO_STAGE=1` forces it (a discrete card then reads them over PCIe, slower), `0` keeps the
/// copies. Output is bit-identical either way.
fn direct_host_experts(ctx: &VkContext, tel: Option<&ocak_sysfs::amdgpu::GpuTelemetry>) -> bool {
    match std::env::var("OCAK_QWEN4_NO_STAGE").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => ctx.is_integrated() || tel.is_some_and(|t| t.is_apu()),
    }
}

/// The bigger prefill chunk a long prompt may borrow expert-cache VRAM for: `OCAK_QWEN4_PB_LEND` (256-3072, `0` off),
/// default 3072; 0 (never) when it is not bigger than the normal chunk `pb`.
fn qwen4_pb_lend(pb: usize) -> usize {
    let n = match std::env::var("OCAK_QWEN4_PB_LEND").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => return 0,
        Some(n) => n.clamp(256, 3072),
        None => 3072,
    };
    if n > pb {
        n
    } else {
        0
    }
}

/// Free dedicated VRAM now: amdgpu's figure on an AMD card, the driver's memory budget on other discrete GPUs; `None`
/// on an APU / integrated GPU (no separate VRAM) or when neither is known.
fn dgpu_free(ctx: &VkContext) -> Option<u64> {
    match crate::gpu_mem::amd_telemetry(ctx) {
        Some(t) if t.is_apu() => None,
        Some(t) => Some(t.vram_total_bytes.saturating_sub(t.vram_used_bytes)),
        None if ctx.is_integrated() => None,
        None => ctx.vram_free(),
    }
}

/// Whether `bytes` more fit in VRAM with 256 MiB left free (true without a figure: there only a failed allocation
/// tells).
pub(crate) fn vram_fits(ctx: &VkContext, bytes: u64) -> bool {
    dgpu_free(ctx).is_none_or(|free| free >= bytes + (256 << 20))
}

/// Missing or malformed values use the default grace. Zero explicitly disables idle shrink.
fn idle_grace_ms(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(30_000)
}

/// First capacity of a multi-slot sequence's caches (`OCAK_QWEN4_SLOT_CAP0`, default 2048 tokens).
fn slot_cap0() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_QWEN4_SLOT_CAP0")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2048)
            .max(256)
    })
}

fn regrow(ctx: &Arc<VkContext>, buf: &mut Buffer, new_bytes: u64, zero: bool) -> Result<(), EngineError> {
    regrow_in(ctx, buf, new_bytes, zero, false)
}

fn upload_hc(ctx: &Arc<VkContext>, g: &GgufFile, hc: &Hc) -> Result<GHc, EngineError> {
    let (down, inject) = match (&hc.down_inject, &hc.down) {
        (Some(d), _) => (upload_mat(ctx, g, d)?, true),
        (None, Some(d)) => (upload_mat(ctx, g, d)?, false),
        _ => unreachable!(),
    };
    Ok(GHc {
        norm: upload_f32(ctx, &hc.norm)?,
        down,
        up: upload_mat(ctx, g, &hc.up)?,
        inject,
    })
}

/// The MTP GGUF that belongs to `g`: `OCAK_MTP_FROM`, or `mtp-<file name>` next to it.
fn find_mtp_file(g: &GgufFile) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("OCAK_MTP_FROM") {
        return Some(p.into());
    }
    // A combined file carries its own MTP block.
    if crate::qwen4_exec::has_embedded_mtp(g) {
        return Some(g.path.clone());
    }
    // Next to the path as given, then next to the file a symlink points at.
    [Some(g.path.clone()), std::fs::canonicalize(&g.path).ok()]
        .into_iter()
        .flatten()
        .find_map(|path| {
            let name = path.file_name()?.to_str()?;
            let p = path.with_file_name(format!("mtp-{name}"));
            p.is_file().then_some(p)
        })
}

/// VRAM per cached token of the MTP head: its KV (2 KB) and indexer keys (128 floats).
/// MTP head KV + indexer bytes per token (~2.5 KB).
const MTP_KV_PER_TOK: u64 = 2048 + 128 * 4;
/// Initial MTP drafter KV/indexer token capacity (4k tokens = ~10 MiB; `mtp_pos` resets to 0 on every
/// request and only tracks <= 255 warmup rows + generated tokens, never the full prompt context).
const MTP_CAP0: usize = 4096;

/// Default minimum free VRAM safety margin kept for Windows/apps during elastic L1 adaptation (MiB).
const DEFAULT_EXPERT_VRAM_RESERVE_MB: u64 = 384;
const VRAM_ADAPT_HYSTERESIS: u64 = 384 << 20;
const VRAM_ADAPT_MIN_GAIN: u64 = 192 << 20;
const VRAM_ADAPT_SHRINK_EXTRA: u64 = 64 << 20;
const VRAM_ADAPT_GROW_MARGIN: u64 = 192 << 20;
const VRAM_ADAPT_MIN_SHRINK: u64 = 64 << 20;

fn vram_adapt_enabled() -> bool {
    std::env::var("OCAK_EXPERT_VRAM_ADAPT").as_deref() != Ok("0")
}

fn vram_reserve_bytes() -> u64 {
    std::env::var("OCAK_EXPERT_VRAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_EXPERT_VRAM_RESERVE_MB)
        << 20
}

/// Pure elastic L1 VRAM budget controller (returns `Some(target_vram_budget)` when a replan is warranted).
/// - Shrinks whenever `free < reserve` to restore `reserve + 128 MiB` headroom (never below `min_vram`).
/// - Regrows only when `allow_grow` and `free >= reserve + 384 MiB` (deadband hysteresis) and at least
///   `192 MiB` of expert VRAM can be reclaimed without exceeding `plan_cap`.
fn vram_adapt_decision(free: u64, held: u64, plan_cap: u64, min_vram: u64, reserve: u64, allow_grow: bool) -> Option<u64> {
    if free < reserve {
        let target = held
            .saturating_add(free)
            .saturating_sub(reserve.saturating_add(VRAM_ADAPT_SHRINK_EXTRA))
            .max(min_vram)
            .min(plan_cap);
        if target.saturating_add(VRAM_ADAPT_MIN_SHRINK) < held {
            return Some(target);
        }
        return None;
    }
    if allow_grow && free >= reserve.saturating_add(VRAM_ADAPT_HYSTERESIS) {
        let target = held
            .saturating_add(free)
            .saturating_sub(reserve.saturating_add(VRAM_ADAPT_GROW_MARGIN))
            .min(plan_cap);
        if target >= held.saturating_add(VRAM_ADAPT_MIN_GAIN) {
            return Some(target);
        }
    }
    None
}

/// Policy for `Place::DiskCached` (`OCAK_EXPERT_DISK_CACHE`: `0` | `auto` | `1`, off by default).
#[derive(Clone, Copy, PartialEq, Debug)]
enum DiskCacheMode {
    /// Activate automatically when `Host`+`Resident` would otherwise spill layers to `Place::Cpu`.
    Auto,
    /// Force `DiskCached` for all non-resident layers (0 MiB GTT).
    Force,
    /// Disable `DiskCached` (default upstream behavior).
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

/// Where a layer's routed experts live.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    /// All experts in VRAM.
    Resident,
    /// In host-visible memory, with a VRAM LRU cache of this many experts (0: none).
    Host(usize),
    /// L1 VRAM LRU cache of this many experts backed by `DiskExpertStore` (L2 bounded RAM + L3 NVMe, 0 MiB GTT).
    DiskCached(usize),
    /// Computed on the CPU from the mmap'd weights.
    Cpu,
}

/// Uploads one layer's routed experts for `pl` (`None` for the CPU): VRAM when resident, host-visible memory with an
/// optional VRAM cache otherwise, or L1 VRAM cache alone when `DiskCached`.
fn build_exp(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    w: [&Mat; 3],
    pl: Place,
    n_exp_total: usize,
    ahead: Option<&AllocAhead<Buffer>>,
) -> Result<Option<GExp>, EngineError> {
    if pl == Place::Cpu {
        return Ok(None);
    }
    if let Place::DiskCached(slots) = pl {
        let gate = GMatMeta::from_mat(w[0])?;
        let up = GMatMeta::from_mat(w[1])?;
        let down = GMatMeta::from_mat(w[2])?;
        let (g_slice, u_slice, d_slice) = (
            gate.m as u64 * gate.row_bytes,
            up.m as u64 * up.row_bytes,
            down.m as u64 * down.row_bytes,
        );
        let cache = if slots > 0 {
            crate::expert_cache::ExpertCache::new(ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots)
        } else {
            None
        };
        let Some(cache) = cache else {
            return Ok(None);
        };
        return Ok(Some(GExp {
            gate,
            up,
            down,
            backing: ExpBacking::Disk,
            g_slice,
            u_slice,
            d_slice,
            cache: Some(cache),
        }));
    }
    let gtt = pl != Place::Resident;
    let gate_m = upload_experts(ctx, g, w[0], gtt, ahead)?;
    let up_m = upload_experts(ctx, g, w[1], gtt, ahead)?;
    let down_m = upload_experts(ctx, g, w[2], gtt, ahead)?;
    let (g_slice, u_slice, d_slice) = (
        gate_m.m as u64 * gate_m.row_bytes,
        up_m.m as u64 * up_m.row_bytes,
        down_m.m as u64 * down_m.row_bytes,
    );
    let cache = match pl {
        Place::Host(slots) if slots > 0 => crate::expert_cache::ExpertCache::new(ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots),
        _ => None,
    };
    Ok(Some(GExp {
        gate: GMatMeta::from_gmat(&gate_m),
        up: GMatMeta::from_gmat(&up_m),
        down: GMatMeta::from_gmat(&down_m),
        backing: ExpBacking::Buffers {
            gate: gate_m.buf,
            up: up_m.buf,
            down: down_m.buf,
            in_gtt: gtt,
        },
        g_slice,
        u_slice,
        d_slice,
        cache,
    }))
}

/// State `grow` needs: the VRAM expert budget for a capacity, what the placement depends on, and the placement now.
struct GrowState {
    budget: Box<dyn Fn(usize) -> u64 + Send + Sync>,
    /// Whether the budget for a capacity leaves room for the second staging set (prefill copy overlap).
    stage2_room: Box<dyn Fn(usize) -> bool + Send + Sync>,
    /// `stage2_room` for the capacity planned last.
    room2: bool,
    pi: PlanInputs,
    place: Vec<Place>,
}

/// The layers that give up their whole expert cache so that at most `left` bytes of the caches stay (`held`: each layer's cache
/// in bytes): the biggest caches first, the first layer among equals, so always the same layers and as few as possible.
fn caches_to_empty(held: &[u64], left: u64) -> Vec<usize> {
    let mut by_size: Vec<usize> = (0..held.len()).collect();
    by_size.sort_by_key(|&il| std::cmp::Reverse(held[il]));
    let mut kept: u64 = held.iter().sum();
    by_size
        .into_iter()
        .take_while(|&il| {
            let more = kept > left;
            kept = kept.saturating_sub(held[il]);
            more
        })
        .collect()
}

/// What the expert placement depends on besides the VRAM budget.
struct PlanInputs {
    lbytes: Vec<u64>,
    /// Layers that live in host memory (the largest ones that fit the host-visible budget).
    host_set: Vec<bool>,
    max_expert_bytes: u64,
    max_all_expert_bytes: u64,
    gtt_budget: u64,
    cache_off: bool,
    min_slots: usize,
    disk_mode: DiskCacheMode,
}

impl PlanInputs {
    fn new_with_mode(lbytes: Vec<u64>, n_exp_total: usize, gtt_budget: u64, disk_mode: DiskCacheMode, is_apu: bool) -> Self {
        let n_l = lbytes.len();
        // Host-resident layers: the largest ones that fit the host-visible budget (the smaller rest stays in VRAM).
        let mut by_size: Vec<usize> = (0..n_l).collect();
        by_size.sort_by_key(|&i| std::cmp::Reverse(lbytes[i]));
        let (mut host_set, mut h) = (vec![false; n_l], 0u64);
        for &i in &by_size {
            if h + lbytes[i] <= gtt_budget {
                h += lbytes[i];
                host_set[i] = true;
            }
        }
        let max_expert_bytes = (0..n_l)
            .filter(|&i| host_set[i])
            .map(|i| lbytes[i] / n_exp_total.max(1) as u64)
            .max()
            .unwrap_or(1);
        let max_all_expert_bytes = lbytes.iter().map(|&b| b / n_exp_total.max(1) as u64).max().unwrap_or(1);
        // Smallest per-layer cache worth having. Decode with the VRAM budget set just above each size (9 layers resident,
        // 31 cached, 12 GB RX 6700 XT, greedy, 120 tokens): no cache 34.5 tok/s, 8 slots 36.2, 13 slots 46.9, 18 slots
        // 49.2, 25 slots 46.9-53.9 (31 slots 53.9). The knee is near 12; it used to be 24, which dropped the cache entirely
        // for any `max_ctx` above about 20k. OCAK_QWEN4_MIN_SLOTS overrides it.
        let min_slots = std::env::var("OCAK_QWEN4_MIN_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(12);
        Self {
            lbytes,
            host_set,
            max_expert_bytes,
            max_all_expert_bytes,
            gtt_budget,
            cache_off: std::env::var("OCAK_EXPERT_CACHE").is_ok_and(|v| v == "0"),
            min_slots,
            disk_mode: if is_apu { DiskCacheMode::Off } else { disk_mode },
        }
    }

    /// Where each layer's routed experts live for `vram_budget` bytes of VRAM, and the cache slots per host/disk layer of
    /// the cached plan. Preferred plan: as many layers as host memory can hold keep their experts there with a VRAM
    /// LRU cache each (routing is skewed: a 32-slot cache hit 78% and a 96-slot one 95% on a 300-token story), the
    /// rest stay fully resident; the VRAM budget is split between the two. When VRAM + GTT cannot fit all layers without
    /// falling back to `Place::Cpu` (or when `OCAK_EXPERT_DISK_CACHE=1`), all non-resident layers use `Place::DiskCached`
    /// (L1 VRAM LRU cache + L2 bounded RAM + L3 NVMe, 0 MiB GTT).
    fn plan(&self, vram_budget: u64) -> (Vec<Place>, Option<usize>) {
        let n_l = self.lbytes.len();
        let total_bytes: u64 = self.lbytes.iter().sum();
        let n_host = self.host_set.iter().filter(|&&x| x).count();
        let resident_bytes: u64 = (0..n_l).filter(|&i| !self.host_set[i]).map(|i| self.lbytes[i]).sum();
        let cached_plan = {
            let left = vram_budget.saturating_sub(resident_bytes);
            let slots = if n_host > 0 {
                (left / (n_host as u64 * self.max_expert_bytes.max(1))) as usize
            } else {
                0
            };
            (self.disk_mode != DiskCacheMode::Force
                && !self.cache_off
                && vram_budget < total_bytes
                && resident_bytes <= vram_budget
                && slots >= self.min_slots)
                .then(|| slots.min(128))
        };
        let mut place = vec![Place::Cpu; n_l];
        if let Some(slots) = cached_plan {
            for il in 0..n_l {
                place[il] = if self.host_set[il] { Place::Host(slots) } else { Place::Resident };
            }
            return (place, Some(slots));
        }

        // DiskCached fallback (Auto when VRAM + GTT would spill to CPU, or Force): L1 VRAM LRU cache on every layer,
        // 0 MiB GTT, 0 CPU layers.
        let want_disk = match self.disk_mode {
            DiskCacheMode::Off => false,
            DiskCacheMode::Force => !self.cache_off && vram_budget < total_bytes && n_l > 0,
            DiskCacheMode::Auto => {
                !self.cache_off && vram_budget < total_bytes && vram_budget.saturating_add(self.gtt_budget) < total_bytes && n_l > 0
            }
        };
        if want_disk {
            let raw_slots = (vram_budget / (n_l as u64 * self.max_all_expert_bytes.max(1))) as usize;
            if raw_slots >= self.min_slots {
                let slots = raw_slots.min(128);
                // If VRAM exceeds 128 slots/layer across all layers, promote the smallest layers to full Resident.
                let mut left = vram_budget.saturating_sub(n_l as u64 * slots as u64 * self.max_all_expert_bytes);
                let mut by_small: Vec<usize> = (0..n_l).collect();
                by_small.sort_by_key(|&i| self.lbytes[i]);
                for il in 0..n_l {
                    place[il] = Place::DiskCached(slots);
                }
                if slots == 128 {
                    let slot_cost = 128u64 * self.max_all_expert_bytes;
                    for &il in &by_small {
                        let extra = self.lbytes[il].saturating_sub(slot_cost);
                        if extra <= left {
                            left -= extra;
                            place[il] = Place::Resident;
                        }
                    }
                }
                return (place, Some(slots));
            }
        }

        let (mut v, mut h) = (0u64, 0u64);
        for il in 0..n_l {
            place[il] = if v + self.lbytes[il] <= vram_budget {
                v += self.lbytes[il];
                Place::Resident
            } else if h + self.lbytes[il] <= self.gtt_budget {
                h += self.lbytes[il];
                Place::Host(0)
            } else {
                Place::Cpu
            };
        }
        (place, None)
    }
}

/// The file of the MTP head that goes with `g`, unless drafting is off.
fn mtp_file(g: &Arc<GgufFile>) -> Option<Arc<GgufFile>> {
    if std::env::var_os("OCAK_DISABLE_MTP").is_some() || std::env::var("OCAK_QWEN4_MTP").is_ok_and(|v| v == "0") {
        return None;
    }
    find_mtp_file(g).and_then(|p| GgufFile::open(p).ok()).map(Arc::new)
}

/// VRAM for the MTP head on the card with the last layer.
pub(crate) fn mtp_vram(g: &Arc<GgufFile>) -> u64 {
    mtp_file(g).map_or(0, |m| mtp_memory(&m, MTP_CAP0).0)
}

/// `(VRAM, host-visible bytes)` the MTP head needs: dense weights, KV and indexer caches, a 48-expert cache and the
/// verify snapshots in VRAM; its routed experts in host memory.
fn mtp_memory(m: &GgufFile, max_ctx: usize) -> (u64, u64) {
    let (mut dense, mut exps, mut slice) = (0u64, 0u64, 0u64);
    // Only the MTP block: a combined file also holds the main layers.
    let pfx = format!("blk.{}.", m.arch_u64("block_count").unwrap_or(1).saturating_sub(1));
    for t in m.tensors.iter().filter(|t| t.name.starts_with(&pfx)) {
        if t.name.contains("_exps.") {
            exps += t.n_bytes;
            slice += t.n_bytes / t.ne[2].max(1);
        } else {
            dense += t.n_bytes;
        }
    }
    let kv = max_ctx as u64 * MTP_KV_PER_TOK;
    (dense + kv + 48 * slice + (128 << 20), exps)
}

impl Qwen4VkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let ctx = VkContext::new().map_err(be)?;
        Self::new_part_with_rba(ctx, g, max_ctx, None, None)
    }

    #[cfg(test)]
    fn new_with_rba(g: Arc<GgufFile>, max_ctx: usize, rba_cfg: crate::rba_kv::RbaConfig) -> Result<Self, EngineError> {
        let ctx = VkContext::new().map_err(be)?;
        Self::new_part_with_rba(ctx, g, max_ctx, None, Some(rba_cfg))
    }

    /// The layers `span` of a model that is split over several cards (`split::SplitExec`), on `ctx`; `None`: all.
    /// Everything here numbers them from 0.
    pub(crate) fn new_part(ctx: Arc<VkContext>, g: Arc<GgufFile>, max_ctx: usize, span: Option<Range<usize>>) -> Result<Self, EngineError> {
        Self::new_part_with_rba(ctx, g, max_ctx, span, None)
    }

    fn new_part_with_rba(
        ctx: Arc<VkContext>,
        g: Arc<GgufFile>,
        max_ctx: usize,
        span: Option<Range<usize>>,
        rba_override: Option<crate::rba_kv::RbaConfig>,
    ) -> Result<Self, EngineError> {
        let mut cpu = Qwen4Exec::new(Arc::clone(&g), max_ctx)?;
        let n_all = cpu.weights().0.len();
        let span = span.unwrap_or(0..n_all);
        let is_last = span.end == n_all;
        if !cpu.weights().0[span.clone()].iter().any(|l| l.ple.is_some()) {
            cpu.set_ple_elsewhere();
        }
        let (n, hc, n_head, n_kv, hd, _n_rot) = cpu.dims();
        let (kh, vh, sd, k_conv) = cpu.ssm_dims();
        let (idx_heads, idx_dim, idx_top_k, idx_kpool) = cpu.idx_params();
        let _ = (idx_heads, idx_top_k);
        // attn_sparse.comp is written for head_dim 256 and 8 query heads per KV head and requires shaderFloat16.
        if idx_dim > 0 && !ctx.has_fp16() {
            return Err(EngineError::Unsupported(
                "qwen4exp sparse attention requires Vulkan shaderFloat16".into(),
            ));
        }
        if idx_dim > 0 && (hd != 256 || n_head != 8 * n_kv) {
            return Err(EngineError::Unsupported(format!(
                "qwen4exp sparse attention supports head_dim 256 with 8 query heads per KV head (got head_dim {hd}, {n_head} heads, {n_kv} KV heads)"
            )));
        }
        let (all_layers, output_w, head_w) = cpu.weights();
        let layers_w = &all_layers[span.clone()];
        let page_words = ocak_vk::kv_page_words(n_kv, hd);
        let mut layers = Vec::with_capacity(layers_w.len());
        let mut ple_layer = None;
        // Expert placement: VRAM first (OCAK_QWEN4_VRAM_EXPERTS_MB, default 6500), then host-visible GTT; layers
        // that fit in neither keep their routed experts on the CPU.
        let pb = crate::qwen4_vk_batch_for(ctx.vram_bytes());
        // Sequence buffers padded by a prefill chunk (`cap + pb`) are padded for the biggest chunk used, the lent one
        // included, so a lend never has to resize them.
        let pb_lend = qwen4_pb_lend(pb);
        let pb_pad = pb.max(pb_lend);
        let plan = crate::qwen4_exec::Qwen4Mem::of_layers(&g, pb, span.clone());
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let direct_host = direct_host_experts(&ctx, tel.as_ref());
        // The encoder of pictures runs on the first card.
        let vision = if span.start == 0 {
            crate::qwen4_exec::Qwen4Mem::vision_reserve(&g)
        } else {
            0
        };
        let env_mb = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(|v| v << 20);
        // MTP head: a sibling `mtp-<model>.gguf` (or OCAK_MTP_FROM). Its experts take host-visible memory and its dense
        // weights, KV, expert cache and the verify snapshots VRAM, so both budgets shrink by that much.
        // On by default with one draft per step (OCAK_QWEN4_MTP=0 turns it off): every extra verified token needs its own
        // routed experts, so more drafts cost more than they win (see docs/DESIGN-qwen4exp.md).
        let mtp_file = mtp_file(&g).filter(|m| is_last && cpu.load_mtp(m).is_some());
        // Growth: the KV and indexer caches start at `cap` tokens (not `max_ctx`) and are reallocated when a request reaches
        // further (`grow`); see docs/DESIGN-kv-grow.md. On APUs, start at 4096 tokens instead of allocating `max_ctx` up front
        // so normal chats do not reserve gigabytes of unified RAM. OCAK_QWEN4_GROW=0 allocates `max_ctx` up front as before.
        let is_apu_early = tel.as_ref().is_some_and(|t| t.is_apu()) || ctx.is_integrated();
        let grow_off = std::env::var("OCAK_QWEN4_GROW").is_ok_and(|v| v == "0");
        let default_cap0 = if is_apu_early { 4096 } else { 16384 };
        let cap = if grow_off {
            max_ctx
        } else {
            std::env::var("OCAK_QWEN4_CAP0")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_cap0)
                .clamp(256, max_ctx.max(256))
                .min(max_ctx)
        };
        let n_pages = cap.div_ceil(16) + 1;
        let is_apu = tel.as_ref().is_some_and(|t| t.is_apu()) || ctx.is_integrated();
        let rba_cfg = rba_override.unwrap_or_else(|| crate::rba_kv::RbaConfig::from_env(ctx.vram_bytes()));
        let rba_nvme_cfg = crate::rba_nvme::RbaNvmeConfig::from_env(is_apu);
        let pooled_f16 = crate::qwen4_exec::qwen4_pooled_f16();
        let n_full_idx = layers_w
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Full { idx: Some(_), .. }))
            .count();
        let cold_kv_cap = n_pages as u64 * n_full_idx as u64 * page_words as u64 * 4;
        let cold_kv_max = (max_ctx.div_ceil(16) as u64 + 1) * n_full_idx as u64 * page_words as u64 * 4;
        let host_avail_load = ocak_sysfs::amdgpu::host_memory().available_bytes;
        let rba_nvme_hinted = idx_dim > 0 && n_full_idx > 0 && rba_cfg.nvme_hint_needed(max_ctx, cold_kv_max, host_avail_load, is_apu);
        let rba_tier = if idx_dim > 0 && n_full_idx > 0 {
            rba_cfg.tier_for(cap, cold_kv_cap, host_avail_load, is_apu)
        } else {
            crate::rba_kv::RbaTier::Off
        };
        let raw_ring_toks = (pb_pad + 64).next_multiple_of(idx_kpool.max(64));
        let pooled_elem_bytes = if pooled_f16 { 2usize } else { 4usize };
        let mtp_cap0 = MTP_CAP0.min(max_ctx.max(256));
        let (mtp_base_vram, mtp_gtt) = mtp_file.as_ref().map_or((0, 0), |m| mtp_memory(m, 0));
        let mtp_kv_fixed = if mtp_file.is_some() { mtp_cap0 as u64 * MTP_KV_PER_TOK } else { 0 };
        let mtp_vram = mtp_base_vram + mtp_kv_fixed;
        // VRAM left for routed experts when the caches hold `cap` tokens: free VRAM at load minus the dense weights,
        // scratch, one staging layer, the KV/indexer caches (or fixed RBA bank) for `cap`, the MTP head's fixed-window
        // caches and a margin.
        let vk_vram = ctx.vram_bytes();
        let vk_free = dgpu_free(&ctx);
        let budget_for: Box<dyn Fn(usize) -> u64 + Send + Sync> = match env_mb("OCAK_QWEN4_VRAM_EXPERTS_MB") {
            Some(v) => Box::new(move |_| v),
            None => match (&plan, &tel) {
                // On an APU, VRAM and GTT are the same physical RAM: skip a separate VRAM expert cache
                // so GTT isn't double-counted and place GPU-accessible experts via `gtt_budget` below.
                (_, Some(t)) if t.is_apu() => Box::new(|_| 0),
                (Some(p), Some(t)) => {
                    let free = t.vram_total_bytes.saturating_sub(t.vram_used_bytes);
                    let fixed = (512 << 20) + vision + p.min_resident() + mtp_vram;
                    let plan_copy = *p;
                    let has_idx = idx_dim > 0;
                    Box::new(move |c| {
                        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
                        let rba_p = (has_idx && rba_cfg.active_for(c, plan_copy.cold_kv_bytes(c), avail, is_apu)).then_some(rba_cfg.pages);
                        free.saturating_sub(fixed + plan_copy.vram_for_cap(c, rba_p, pb))
                    })
                }
                // Not an amdgpu device (NVIDIA / Intel, Windows): the driver's memory budget, else Vulkan's
                // DEVICE_LOCAL heap less a 768 MiB desktop reserve.
                (Some(p), None) if vk_vram > 0 => {
                    // With the driver's figure the same 512 MiB margin as on amdgpu. With the heap fallback 256 MiB:
                    // that keeps every expert resident through the 128K tier on a big card (the KV/indexer term below
                    // otherwise squeezes the budget under the expert total).
                    let (free, margin) = match vk_free {
                        Some(f) => (f, 512u64 << 20),
                        None => (vk_vram.saturating_sub(768 << 20), 256 << 20),
                    };
                    let fixed = margin + vision + p.min_resident() + mtp_vram;
                    let plan_copy = *p;
                    let has_idx = idx_dim > 0;
                    Box::new(move |c| {
                        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
                        let rba_p = (has_idx && rba_cfg.active_for(c, plan_copy.cold_kv_bytes(c), avail, is_apu)).then_some(rba_cfg.pages);
                        free.saturating_sub(fixed + plan_copy.vram_for_cap(c, rba_p, pb))
                    })
                }
                _ => Box::new(|_| 6500 << 20),
            },
        };
        // The second staging set (prefill copy overlap) comes out of the expert budget, needed only when some experts
        // end up in host memory.
        let stage2_bytes = match &plan {
            Some(p) if crate::qwen4_exec::qwen4_stage_overlap() && ctx.has_copy_queue() => p.expert_layer,
            _ => 0,
        };
        // Near max context the budget can be smaller than the set: then there is none and the experts keep what is left.
        let raw: Arc<dyn Fn(usize) -> u64 + Send + Sync> = Arc::from(budget_for);
        type Room = Box<dyn Fn(usize) -> bool + Send + Sync>;
        let (budget_for, stage2_room): (Box<dyn Fn(usize) -> u64 + Send + Sync>, Room) = match (&plan, stage2_bytes) {
            (Some(p), s2) if s2 > 0 => {
                let all = p.experts;
                let (r1, r2) = (Arc::clone(&raw), raw);
                (
                    Box::new(move |c| {
                        let b = r1(c);
                        if b >= all || b < s2 {
                            b
                        } else {
                            b - s2
                        }
                    }),
                    Box::new(move |c| {
                        let b = r2(c);
                        b < all && b >= s2
                    }),
                )
            }
            _ => (Box::new(move |c| raw(c)), Box::new(|_| false)),
        };
        let room2 = stage2_room(cap);
        let vram_budget = budget_for(cap);
        let disk_mode = DiskCacheMode::from_env();
        let (free_host, host_reserve) = (crate::gpu_mem::free_gtt(&ctx), crate::gpu_mem::host_reserve(1536));
        let gtt_budget = env_mb("OCAK_QWEN4_GTT_EXPERTS_MB").unwrap_or_else(|| match (&plan, &tel) {
            (Some(p), Some(t)) if t.is_apu() => {
                let rba_p = (idx_dim > 0 && rba_tier != crate::rba_kv::RbaTier::Off).then_some(rba_cfg.pages);
                let ctx_mem = p.vram_for_cap(cap, rba_p, pb);
                let rba_l2 = if rba_tier == crate::rba_kv::RbaTier::Nvme {
                    rba_nvme_cfg.ram_policy.min_bytes
                } else {
                    0
                };
                t.effective_free_bytes()
                    .saturating_sub((512 << 20) + vision + p.min_resident() + ctx_mem + rba_l2 + mtp_vram + mtp_gtt)
            }
            (Some(p), Some(t)) if t.gtt_total_bytes > 0 => {
                let rba_host = match rba_tier {
                    crate::rba_kv::RbaTier::Gtt => p.cold_kv_bytes(cap),
                    crate::rba_kv::RbaTier::Nvme => rba_nvme_cfg.ram_policy.min_bytes,
                    crate::rba_kv::RbaTier::Off => 0,
                };
                free_host.saturating_sub(host_reserve + mtp_gtt + rba_host)
            }
            (_, Some(t)) if t.gtt_total_bytes > 0 => free_host.saturating_sub(host_reserve + mtp_gtt),
            _ if disk_mode != DiskCacheMode::Off || rba_tier != crate::rba_kv::RbaTier::Off => {
                // On Windows without amdgpu telemetry, WDDM caps shared GPU memory at ~50% of physical RAM;
                // apply that conservative cap here (and reserve room for `cold_kv` / `rba_nvme` L2) so
                // neither DiskCache nor RBA over-commits WDDM shared memory.
                #[cfg(windows)]
                let host_cap = {
                    let hm = ocak_sysfs::amdgpu::host_memory();
                    let wddm_cap = if hm.total_bytes > 0 { hm.total_bytes / 2 } else { 8u64 << 30 };
                    crate::gpu_mem::clamp_to_host(wddm_cap)
                };
                #[cfg(not(windows))]
                let host_cap = free_host;
                let rba_host = match rba_tier {
                    crate::rba_kv::RbaTier::Gtt => plan.as_ref().map_or(0, |p| p.cold_kv_bytes(cap)),
                    crate::rba_kv::RbaTier::Nvme => rba_nvme_cfg.ram_policy.min_bytes,
                    crate::rba_kv::RbaTier::Off => 0,
                };
                host_cap.saturating_sub(host_reserve + mtp_gtt + rba_host)
            }
            _ => crate::gpu_mem::clamp_to_host(14500 << 20),
        });
        let n_exp_total = cpu.n_expert_used().0;
        let n_l = layers_w.len();
        let pi = PlanInputs::new_with_mode(
            layers_w
                .iter()
                .map(|l| l.ffn.gate_exps.info.n_bytes + l.ffn.up_exps.info.n_bytes + l.ffn.down_exps.info.n_bytes)
                .collect(),
            n_exp_total,
            gtt_budget,
            disk_mode,
            is_apu,
        );
        // When DiskCached is chosen (0 GTT host layers), fold the 384 MiB extra margin for the 120 Vulkan
        // ExpertCache allocations + WDDM page-table overhead into `budget_for` itself so both initial load
        // AND `grow()` / `replan()` at 32K+ stay cleanly inside 8 GB VRAM without ever spilling to GTT/CPU.
        let mut vram_budget = vram_budget;
        let mut pb_lend = pb_lend;
        let (mut place, mut cached_plan) = pi.plan(vram_budget);
        let uses_disk = place.iter().any(|p| matches!(p, Place::DiskCached(_)));
        let budget_for: Box<dyn Fn(usize) -> u64 + Send + Sync> = if uses_disk && std::env::var_os("OCAK_QWEN4_VRAM_EXPERTS_MB").is_none() {
            let inner = budget_for;
            Box::new(move |c| inner(c).saturating_sub(384 << 20))
        } else {
            budget_for
        };
        if uses_disk {
            // Borrowing 832 MiB for 3072-token scratch is too tight on 8 GB GPUs, whereas 2048 tokens
            // only borrows +416 MiB from L1 (which is unused during streamed prefill) and halves NVMe sweeps!
            if std::env::var_os("OCAK_QWEN4_PB_LEND").is_none() {
                pb_lend = pb_lend.min(2048);
            }
            vram_budget = budget_for(cap);
            (place, cached_plan) = pi.plan(vram_budget);
        }
        let n_host = pi.host_set.iter().filter(|&&x| x).count();
        eprintln!(
            "ocak: qwen4exp expert budgets: VRAM {} MiB, host-visible {} MiB; {n_host} of {n_l} layers fit host memory",
            vram_budget >> 20,
            gtt_budget >> 20
        );
        if cap < max_ctx {
            eprintln!("ocak: qwen4exp KV capacity {cap} of {max_ctx} tokens (grows on demand)");
        }
        let (mut vram_used, mut gtt_used) = (0u64, 0u64);
        let (mut n_vram, mut n_gtt, mut n_disk, mut n_cpu, mut n_cached) = (0usize, 0usize, 0usize, 0usize, 0usize);
        // Staging must fit the largest host-resident layer (mixed-quant GGUFs differ per layer).
        let mut stage_max = [0u64; 3];
        let experts: Vec<[&Mat; 3]> = layers_w
            .iter()
            .map(|l| [&l.ffn.gate_exps, &l.ffn.up_exps, &l.ffn.down_exps])
            .collect();
        let ahead = experts_ahead(&ctx, &g, &experts, &place);
        for (il, l) in layers_w.iter().enumerate() {
            if l.ple.is_some() {
                ple_layer = Some(il);
            }
            let mixer = match &l.mixer {
                Mixer::Linear {
                    qkvz,
                    conv1d,
                    dt_bias,
                    a,
                    beta_alpha,
                    norm,
                    out,
                } => {
                    let conv_ch = 2 * kh * sd + vh * sd;
                    GMixer::Linear {
                        qkvz: upload_mat(&ctx, &g, qkvz)?,
                        ba: upload_mat(&ctx, &g, beta_alpha)?,
                        out: upload_mat(&ctx, &g, out)?,
                        conv_w: upload_f32(&ctx, conv1d)?,
                        dt_bias: upload_f32(&ctx, dt_bias)?,
                        a: upload_f32(&ctx, a)?,
                        norm: upload_f32(&ctx, norm)?,
                        conv_state: zeros(&ctx, conv_ch * (k_conv - 1))?,
                        ssm_state: zeros(&ctx, vh * sd * sd)?,
                    }
                }
                Mixer::Full {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    o,
                    idx,
                } => {
                    let kv_bytes = ((n_pages * page_words) as u64 * 4).max(16);
                    let kv = match rba_tier {
                        crate::rba_kv::RbaTier::Nvme => ctx.create_device_buffer(16).map_err(be)?,
                        crate::rba_kv::RbaTier::Gtt => ctx.create_gtt_buffer(kv_bytes).map_err(be)?,
                        crate::rba_kv::RbaTier::Off => ctx.create_device_buffer(kv_bytes).map_err(be)?,
                    };
                    let rba = if rba_tier != crate::rba_kv::RbaTier::Off && idx.is_some() {
                        Some(Box::new(crate::rba_kv::RbaGpuBank::new(&ctx, rba_cfg.pages, n_pages, page_words)?))
                    } else {
                        None
                    };
                    let pooled_words = ((cap / idx_kpool.max(1) + 8) * idx_dim * pooled_elem_bytes).div_ceil(4);
                    GMixer::Full {
                        q: upload_mat(&ctx, &g, q)?,
                        k: upload_mat(&ctx, &g, k)?,
                        v: upload_mat(&ctx, &g, v)?,
                        o: upload_mat(&ctx, &g, o)?,
                        q_norm: upload_f32(&ctx, q_norm)?,
                        k_norm: upload_f32(&ctx, k_norm)?,
                        kv,
                        idx: match idx {
                            Some(w) => Some(GIdx {
                                q_proj: upload_mat(&ctx, &g, &w.q_proj)?,
                                k_proj: upload_mat(&ctx, &g, &w.k_proj)?,
                                q_norm: upload_f32(&ctx, &w.q_norm)?,
                                k_norm: upload_f32(&ctx, &w.k_norm)?,
                                raw: zeros_idx_raw(&ctx, raw_ring_toks * idx_dim)?,
                                pooled: zeros(&ctx, pooled_words)?,
                            }),
                            None => None,
                        },
                        rba,
                    }
                }
            };
            let f = &l.ffn;
            let sg = {
                let buf = upload_f32(&ctx, &f.gate_sh_inp)?;
                GMat {
                    buf,
                    ty: WType::F32,
                    k: f.gate_sh_inp.len() as u32,
                    m: 1,
                    row_bytes: f.gate_sh_inp.len() as u64 * 4,
                }
            };
            let bytes = f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes;
            let w = [&f.gate_exps, &f.up_exps, &f.down_exps];
            let exp = build_exp(&ctx, &g, w, place[il], n_exp_total, ahead.as_ref())?;
            match &exp {
                None => n_cpu += 1,
                Some(e) if e.is_disk() => {
                    n_disk += 1;
                    n_cached += usize::from(e.cache.is_some());
                    vram_used += e.cache.as_ref().map_or(0, |c| c.bufs.iter().map(|b| b.size()).sum::<u64>());
                    for (m, t) in stage_max.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                        *m = (*m).max(t.info.n_bytes);
                    }
                }
                Some(e) if e.in_gtt() => {
                    gtt_used += bytes;
                    n_gtt += 1;
                    n_cached += usize::from(e.cache.is_some());
                    for (m, t) in stage_max.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                        *m = (*m).max(t.info.n_bytes);
                    }
                }
                Some(_) => {
                    vram_used += bytes;
                    n_vram += 1;
                }
            }
            let ple = match &l.ple {
                Some(p) => Some(GPle {
                    key: upload_mat(&ctx, &g, &p.key)?,
                    value: upload_mat(&ctx, &g, &p.value)?,
                    norm_key: upload_f32(&ctx, &p.norm_key)?,
                    norm_query: upload_f32(&ctx, &p.norm_query)?,
                    norm_conv: upload_f32(&ctx, &p.norm_conv)?,
                    conv: upload_f32(&ctx, &p.conv)?,
                }),
                None => None,
            };
            layers.push(GLayer {
                ple,
                exp,
                hc_attn: upload_hc(&ctx, &g, &l.hc_attn)?,
                hc_ffn: upload_hc(&ctx, &g, &l.hc_ffn)?,
                mixer,
                router: upload_mat(&ctx, &g, &f.router)?,
                gate_sh: upload_mat(&ctx, &g, &f.gate_sh)?,
                up_sh: upload_mat(&ctx, &g, &f.up_sh)?,
                down_sh: upload_mat(&ctx, &g, &f.down_sh)?,
                sg,
            });
        }
        drop(ahead);
        let (disk_store, miss_stage, miss_stage_cap, miss_stage_stride) = if n_disk > 0 {
            let (store, ms, stage_cap, max_exp) = build_disk_store(&ctx, &g, layers_w, &layers)?;
            (Some(store), Some(ms), stage_cap, max_exp)
        } else {
            (None, None, 0, 0)
        };
        eprintln!(
            "ocak: qwen4exp experts: {n_vram} layers in VRAM ({} MiB), {n_gtt} in host memory ({} MiB), {n_disk} disk-cached ({n_cached} with a VRAM cache of {} experts), {n_cpu} on the CPU",
            vram_used >> 20,
            gtt_used >> 20,
            cached_plan.unwrap_or(0)
        );
        let head = upload_hc(&ctx, &g, head_w)?;
        let n_vocab = output_w.info.ne[1] as usize;
        let output = if is_last {
            upload_mat(&ctx, &g, output_w)?
        } else {
            GMat {
                buf: zeros(&ctx, 4)?,
                ty: WType::F32,
                k: 0,
                m: 0,
                row_bytes: 0,
            }
        };
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((n_pages * 4).max(16) as u64).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        let q_dim = n_head * hd;
        let conv_ch = 2 * kh * sd + vh * sd;
        let (n_exp, n_used) = cpu.n_expert_used();
        let p = pb;
        let (ple_kern, ple_dil, ple_dim) = cpu.ple_params().unwrap_or((1, 1, 0));
        let ple_hist_rows = (ple_kern - 1) * ple_dil;
        // Scratch widths follow the model instead of the 35B-A3B constants.
        let hc_out = layers.iter().flat_map(|l| [l.hc_attn.down.m, l.hc_ffn.down.m]).max().unwrap_or(0) as usize;
        let n_ff_sh = layers.iter().map(|l| l.gate_sh.m as usize).max().unwrap_or(0);
        let n_ff_exp = layers_w.iter().map(|l| l.ffn.gate_exps.info.ne[1] as usize).max().unwrap_or(0);
        let bd = BufDims {
            n,
            hc,
            q_dim,
            conv_ch,
            vh_sd: vh * sd,
            vh,
            kv_dim: n_kv * hd,
            n_exp,
            n_used,
            ple_dim,
            ple_hist_rows,
            hc_out,
            n_ff_sh,
            n_ff_exp,
            idx_dim,
            idx_heads,
            idx_top_k,
            idx_kpool,
            n_vocab,
        };
        let b = make_bufs(&ctx, &bd, p, cap, pb_pad, pt_buf)?;
        // Pure DiskCached mode allocates `stage` on demand only during streamed prefills (`bt >= 64`)
        // so its ~312 MiB of VRAM stays available for L1 expert-cache slots during decode.
        let stage = if n_gtt > 0 && !direct_host {
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            Some([mk(stage_max[0])?, mk(stage_max[1])?, mk(stage_max[2])?])
        } else {
            None
        };
        let stage2 = if room2 && n_gtt > 0 && n_disk == 0 && n_cpu == 0 && !direct_host {
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            Some([mk(stage_max[0])?, mk(stage_max[1])?, mk(stage_max[2])?])
        } else {
            None
        };
        let trace = match std::env::var("OCAK_QWEN4_TRACE") {
            // The trace buffer holds 8 expert ids for each of up to 64 layers (the MTP block included).
            Ok(_) if n_used != 8 || layers.len() + 1 > 64 => {
                eprintln!("ocak: OCAK_QWEN4_TRACE needs 8 experts per token and at most 63 layers; ignored");
                None
            }
            Ok(path) => Some((
                zeros(&ctx, 64 * 8)?,
                std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| EngineError::Backend(e.to_string()))?),
            )),
            Err(_) => None,
        };
        let (rba_nvme, rba_nvme_bufs) = if rba_tier == crate::rba_kv::RbaTier::Nvme {
            let (st, sb) = Self::build_rba_nvme(&ctx, n_full_idx, page_words * 4, pb_pad, rba_cfg.pages, &rba_nvme_cfg)?;
            (Some(st), Some(sb))
        } else {
            (None, None)
        };
        let mut ex = Self {
            cpu,
            ctx,
            layers,
            head,
            output,
            b,
            stage,
            stage2,
            direct_host,
            disk_store,
            miss_stage,
            miss_stage_cap,
            miss_stage_stride,
            prefill_bounce: Vec::new(),
            last_vram_check: std::time::Instant::now() - std::time::Duration::from_secs(10),
            last_vram_replan: std::time::Instant::now() - std::time::Duration::from_secs(10),
            max_ctx,
            cap,
            pb,
            pb_base: pb,
            pb_lend,
            pb_pad,
            lent: 0,
            disk_stage_need: stage_max,
            stage_lent: 0,
            bd,
            cap_base: cap,
            shrink_on: !grow_off && !std::env::var("OCAK_QWEN4_SHRINK").is_ok_and(|v| v == "0"),
            prune_allowed: {
                let allow = std::env::var("OCAK_EXPERT_PRUNE_MODELS").ok();
                let mname = g.get_str("general.name").unwrap_or("");
                let pname = g.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let ok = expert_prune_allowed(allow.as_deref(), mname, pname);
                let (ak, _) = active_experts();
                let (ab, ms) = cache_routing();
                if ak > 0 || ab > 0.0 || ms > 0.0 {
                    eprintln!(
                        "ocak: qwen4 expert_prune={ok} for {mname} ({pname}) [allow={:?}, k_active={ak}, cache_bias={ab}]",
                        allow.as_deref().unwrap_or("*")
                    );
                }
                ok
            },
            gguf: Arc::clone(&g),
            gs: GrowState {
                budget: budget_for,
                stage2_room,
                room2,
                pi,
                place: place.clone(),
            },
            delta: 0,
            prof: std::env::var_os("OCAK_QWEN4_PROF").map(|_| ([0.0; 8], 0)),
            trace,
            chunk_mrope: false,
            chunk_rope0: 0,
            keep_at: None,
            kept: None,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n],
            ple_layer,
            mtp: None,
            ver: None,
            ver_cap: 3,
            vbt: 0,
            vlogits_out: false,
            vout: (Vec::new(), Vec::new(), Vec::new()),
            spare_logits: Vec::new(),
            want_h: false,
            h_last: Vec::new(),
            collect_from: None,
            collected: Vec::new(),
            pending_mtp_warm: Vec::new(),
            mtp_window: match &mtp_file {
                Some(_) => DraftWindow::new(g.strings("tokenizer.ggml.tokens")),
                None => DraftWindow::default(),
            },
            snap_plan: None,
            snaps: Vec::new(),
            ple_conv: (ple_kern as u32, ple_dil as u32),
            n_vocab,
            slots: Vec::new(),
            parked: Vec::new(),
            seq_gtt: false,
            rows: Vec::new(),
            row_scratch: Vec::new(),
            row_logits_buf: None,
            row_logits: Vec::new(),
            scratch_cap: cap,
            first: span.start,
            is_last,
            handed: Vec::new(),
            rba_cfg,
            rba_tier,
            rba_nvme_cfg,
            rba_nvme,
            rba_nvme_bufs,
            rba_nvme_dense_synced: vec![0; n_full_idx],
            rba_nvme_slice: vec![0; n_full_idx],
            is_apu,
            pooled_f16,
            rba_inval_from: None,
            rba_last_pos: 0,
            seq_written_pos: 0,
            in_slot_op: false,
            rba_nvme_hinted,
            verify_pos0: 0,
            rba_prof_steps: 0,
        };
        if rba_tier != crate::rba_kv::RbaTier::Off {
            let n_full = ex
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, GMixer::Full { rba: Some(_), .. }))
                .count();
            let bank_mib = (n_full as u64 * rba_cfg.pages as u64 * page_words as u64 * 4) >> 20;
            let cold_desc = match &ex.rba_nvme {
                Some(st) => format!(
                    "cold KV on NVMe (L2 {} MiB, direct={})",
                    st.l2_capacity_bytes() >> 20,
                    st.direct_active()
                ),
                None => "cold KV in GTT".to_string(),
            };
            eprintln!(
                "ocak: qwen4exp RBA KV bank active ({} pages/layer = {} MiB VRAM across {n_full} full layers, {cold_desc}, pooled={})",
                rba_cfg.pages,
                bank_mib,
                if pooled_f16 { "f16" } else { "f32" }
            );
        }
        if let Some(m) = &mtp_file {
            match ex.attach_mtp(m) {
                Ok(()) => eprintln!("ocak: qwen4exp MTP head attached ({})", m.path.display()),
                Err(e) => eprintln!("ocak: qwen4exp MTP head not usable: {e}"),
            }
        }
        Ok(ex)
    }

    /// The capacity tier that holds `need` tokens: the first capacity doubled until it fits, at most `max_ctx`.
    fn tier_for(&self, need: usize) -> usize {
        let mut c = self.tier_base().max(256);
        while c < need {
            c *= 2;
        }
        c.min(self.max_ctx)
    }

    /// First capacity of the working set's tiers: while slots hold sequences, sets grow from the small slot base
    /// (each sequence pays only for its own length) instead of the solo `cap_base`.
    fn tier_base(&self) -> usize {
        if self.slot_mode() {
            slot_cap0().min(self.cap_base)
        } else {
            self.cap_base
        }
    }

    /// True while any multi-slot sequence state is allocated (or temporarily taken out for growth).
    fn slot_mode(&self) -> bool {
        self.in_slot_op || self.slots.iter().any(Option::is_some)
    }

    /// Makes room for `need` tokens (a request reached past the capacity): `grow` to the next tier.
    fn ensure_cap(&mut self, need: usize) -> Result<(), EngineError> {
        if need <= self.cap || self.cap >= self.max_ctx {
            return Ok(());
        }
        self.grow(self.tier_for(need))
    }

    /// Fixed capacity (tokens) of each full layer's ring-buffered `ix.raw` tensor.
    fn raw_ring_toks(&self) -> usize {
        let kpool = self.cpu.idx_params().3.max(1);
        (self.pb_pad + 64).next_multiple_of(kpool.max(64))
    }

    fn pooled_elem_bytes(&self) -> usize {
        if self.pooled_f16 {
            2
        } else {
            4
        }
    }

    fn pooled_bytes_for(&self, cap: usize) -> u64 {
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        ((cap / kpool.max(1) + 8) * idx_dim * self.pooled_elem_bytes()) as u64
    }

    /// Writes `bt` raw indexer keys from `src[src_tok_off..]` into the circular `raw` buffer at `pos0 % ring_toks`.
    #[allow(clippy::too_many_arguments)]
    fn rec_write_idx_raw(
        rec: &mut ocak_vk::Recorder<'_>,
        src: &Buffer,
        src_tok_off: usize,
        raw: &Buffer,
        pos0: usize,
        bt: usize,
        idim: usize,
        ring_toks: usize,
    ) {
        debug_assert!(bt <= ring_toks);
        let start = pos0 % ring_toks;
        let first = bt.min(ring_toks - start);
        rec.copy(src, (src_tok_off * idim) as u64, raw, (start * idim) as u64, (first * idim) as u32);
        let rem = bt - first;
        if rem > 0 {
            rec.copy(src, ((src_tok_off + first) * idim) as u64, raw, 0, (rem * idim) as u32);
        }
    }

    #[inline]
    fn rba_active(&self) -> bool {
        self.rba_tier != crate::rba_kv::RbaTier::Off
    }

    fn build_rba_nvme(
        ctx: &Arc<VkContext>,
        n_full: usize,
        page_bytes: usize,
        pb_pad: usize,
        rba_pages: usize,
        cfg: &crate::rba_nvme::RbaNvmeConfig,
    ) -> Result<(crate::rba_nvme::RbaNvmeStore, RbaNvmeBufs), EngineError> {
        let store = crate::rba_nvme::RbaNvmeStore::new(n_full, page_bytes, cfg)?;
        let disk_stride = store.disk_stride();
        let stage_pages = (pb_pad.div_ceil(16) + 2).max(rba_pages);
        let misses = ctx
            .create_shared_buffer(((1 + 2 * crate::rba_kv::RBA_MAX_PAGES) * 4) as u64)
            .map_err(be)?;
        let stage = ctx.create_shared_buffer((stage_pages * disk_stride) as u64).map_err(be)?;
        let tail = ctx.create_shared_buffer((n_full.max(1) * 2 * page_bytes) as u64).map_err(be)?;
        let bufs = RbaNvmeBufs {
            misses,
            stage,
            stage_pages,
            tail,
            overflow_stage: None,
            miss_pages: Vec::with_capacity(crate::rba_kv::RBA_MAX_PAGES),
            ov_pages: Vec::with_capacity(crate::rba_kv::RBA_MAX_MISSES),
            ov_served_pages: 0,
        };
        Ok((store, bufs))
    }

    fn rba_tier_for_cap(&self, cap: usize) -> crate::rba_kv::RbaTier {
        let (_, idx_dim, _, _) = self.cpu.idx_params();
        if idx_dim == 0 || self.slot_mode() {
            return crate::rba_kv::RbaTier::Off;
        }
        let n_full = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, GMixer::Full { idx: Some(_), .. }))
            .count();
        if n_full == 0 {
            return crate::rba_kv::RbaTier::Off;
        }
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let cold_kv = (cap.div_ceil(16) as u64 + 1) * n_full as u64 * page_bytes;
        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        self.rba_cfg.tier_for(cap, cold_kv, avail, self.is_apu)
    }

    fn mark_rba_inval(&mut self, from_page: u32) {
        if self.rba_active() {
            self.rba_inval_from = Some(self.rba_inval_from.map_or(from_page, |p| p.min(from_page)));
        }
    }

    fn log_rba_stats(&self, tag: &str) {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let mut agg = crate::rba_kv::RbaStats::default();
        let mut n_banks = 0usize;
        for l in &self.layers {
            if let GMixer::Full { rba: Some(bank), .. } = &l.mixer {
                if let Ok(st) = bank.read_stats(&self.ctx) {
                    agg.add(st);
                    n_banks += 1;
                }
            }
        }
        if n_banks == 0 || (agg.hits + agg.misses + agg.refreshes) == 0 {
            return;
        }
        let mib_total = agg.pcie_bytes(page_bytes) as f64 / (1024.0 * 1024.0);
        let mib_per_step = if agg.steps > 0 { mib_total / agg.steps as f64 } else { 0.0 };
        if let Some(store) = &self.rba_nvme {
            let ns = store.stats();
            let nvme_ms_per_step = if agg.steps > 0 {
                (ns.l3_time_s * 1e3) / agg.steps as f64
            } else {
                0.0
            };
            let ov_served = self.rba_nvme_bufs.as_ref().map_or(0, |b| b.ov_served_pages);
            eprintln!(
                "ocak: RBA[{tag}]: {:.2}% L1 hit ({} hits, {} misses, {} refreshes over {} steps, {n_banks} layers, {:.2} MiB/tok PCIe) | NVMe: {:.1}% L2 RAM hit ({} RAM, {} L3 reads/{} ops {:.1} MiB, {:.2} ms/step, L2={} MiB, {} wr, {} ov, zc={})",
                agg.hit_rate() * 100.0,
                agg.hits,
                agg.misses,
                agg.refreshes,
                agg.steps,
                mib_per_step,
                ns.l2_hit_rate() * 100.0,
                ns.ram_hits(),
                ns.l3_reads,
                ns.l3_ops,
                ns.l3_bytes as f64 / (1024.0 * 1024.0),
                nvme_ms_per_step,
                store.l2_capacity_bytes() >> 20,
                ns.writes_pages,
                ov_served,
                store.zero_copy_active(),
            );
        } else {
            eprintln!(
                "ocak: RBA[{tag}]: {:.2}% hit ({} hits, {} misses, {} refreshes over {} steps, {n_banks} layers, {:.2} MiB/tok PCIe)",
                agg.hit_rate() * 100.0,
                agg.hits,
                agg.misses,
                agg.refreshes,
                agg.steps,
                mib_per_step
            );
        }
    }

    /// Gives VRAM back after a long request: moves to the smaller capacity `new_cap` and the expert placement a fresh load
    /// with that context would choose. Only for a request that reuses nothing in the caches (their contents are dropped).
    fn shrink(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let t0 = std::time::Instant::now();
        let old_cap = self.cap;
        self.mark_rba_inval(0);
        self.rba_last_pos = 0;
        self.seq_written_pos = 0;
        self.rba_nvme_dense_synced.fill(0);
        self.rba_nvme_slice.fill(0);
        // Reset first: if anything below fails, the next `ensure_cap` rebuilds every buffer for the tier it needs.
        self.cap = 256;
        self.resize_buffers(new_cap)?;
        self.cap = new_cap;
        // Other programs may have taken VRAM since load: never plan past what is free now. The driver releases freed
        // buffers lazily, so wait (up to 3 s) for the telemetry to show the memory just given back, until what it shows gives
        // the planned placement: the caches stop at 128 experts, so that may take less than the whole budget. It can also stay
        // a little below the plan for good (RX 6700 XT: 85 MiB): stop too when it rose and then held still for 0.3 s.
        let plan_budget = self.plan_budget(new_cap);
        self.gs.room2 = (self.gs.stage2_room)(new_cap);
        let mut budget = plan_budget;
        let target = self.gs.pi.plan(plan_budget).0;
        let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
        let (mut first, mut last, mut still) = (None, 0, 0);
        for _ in 0..30 {
            let Some(free) = dgpu_free(&self.ctx) else {
                break;
            };
            let first = *first.get_or_insert(free);
            still = if free > last { 0 } else { still + 1 };
            last = free;
            let live = (held + free).saturating_sub(512 << 20);
            budget = plan_budget.min(live);
            if self.gs.pi.plan(budget).0 == target || (free > first && still >= 3) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        self.try_replan(budget)?;
        self.log_capacity(old_cap, t0);
        Ok(())
    }

    /// VRAM the expert placement may use at capacity `cap`: the load-time plan's budget less what is lent to a bigger
    /// prefill chunk or on-demand `DiskCached` prefill staging right now.
    fn plan_budget(&self, cap: usize) -> u64 {
        (self.gs.budget)(cap).saturating_sub(self.lent.saturating_add(self.stage_lent))
    }

    fn is_pure_disk(&self) -> bool {
        self.disk_store.is_some() && !self.gs.place.iter().any(|p| matches!(p, Place::Host(_)))
    }

    /// Allocates `self.stage` on demand before a streamed `DiskCached` prefill (`bt >= 64`), borrowing
    /// VRAM from L1 expert caches only if live free VRAM does not already cover `stage + reserve`.
    fn ensure_disk_stage(&mut self) -> Result<(), EngineError> {
        if !self.is_pure_disk() || self.direct_host || self.stage.is_some() || self.disk_stage_need.iter().all(|&n| n == 0) {
            return Ok(());
        }
        let need = self.disk_stage_need;
        let total: u64 = need.iter().sum();
        let reserve = vram_reserve_bytes();
        let need_borrow = dgpu_free(&self.ctx).is_some_and(|free| free < total.saturating_add(reserve));
        if need_borrow {
            let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
            let live_budget = dgpu_free(&self.ctx).map_or(u64::MAX, |free| {
                held.saturating_add(free)
                    .saturating_sub(reserve.saturating_add(VRAM_ADAPT_SHRINK_EXTRA))
            });
            let budget = self.plan_budget(self.cap).min(live_budget).saturating_sub(total);
            let (target, slots) = self.gs.pi.plan(budget);
            let only_caches = slots.is_some()
                && target.iter().zip(&self.gs.place).all(|(t, c)| match (t, c) {
                    (Place::DiskCached(a), Place::DiskCached(b)) => a <= b,
                    (a, b) => a == b,
                });
            if !only_caches {
                return Ok(());
            }
            self.stage_lent = total;
            if let Err(e) = self.replan(budget) {
                self.stage_lent = 0;
                // Without the staging buffers the prompt takes the path of the cached experts.
                return if e.is_device_lost() { Err(e) } else { Ok(()) };
            }
        }
        let mk = |bytes: u64| self.ctx.create_device_buffer(bytes.max(16)).map_err(be);
        match (mk(need[0]), mk(need[1]), mk(need[2])) {
            (Ok(b0), Ok(b1), Ok(b2)) => {
                self.stage = Some([b0, b1, b2]);
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                eprintln!("ocak: qwen4exp could not allocate on-demand prefill stage ({e}); falling back to cached path");
                self.release_disk_stage()?;
            }
        }
        Ok(())
    }

    /// Drops the on-demand `DiskCached` prefill staging buffers when returning to decode (`bt < 64`)
    /// and restores any VRAM borrowed from L1 expert caches.
    fn release_disk_stage(&mut self) -> Result<(), EngineError> {
        if !self.is_pure_disk() || (self.stage.is_none() && self.stage_lent == 0) {
            return Ok(());
        }
        let free0 = dgpu_free(&self.ctx);
        let freed = self.stage.as_ref().map_or(0, |s| s.iter().map(|b| b.size()).sum::<u64>());
        self.stage = None;
        let was_lent = self.stage_lent;
        self.stage_lent = 0;
        if was_lent > 0 {
            if let Some(f0) = free0 {
                let mut waited = 0;
                while waited < 20 && dgpu_free(&self.ctx).is_some_and(|f| f < f0 + freed * 3 / 4) {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    waited += 1;
                }
            }
            let plan_budget = self.plan_budget(self.cap);
            let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
            let reserve = vram_reserve_bytes();
            let budget = dgpu_free(&self.ctx).map_or(plan_budget, |free| {
                plan_budget.min(
                    held.saturating_add(free)
                        .saturating_sub(reserve.saturating_add(VRAM_ADAPT_SHRINK_EXTRA)),
                )
            });
            self.try_replan(budget)?;
        }
        Ok(())
    }

    /// The memory this card's layers take, with prefill chunks of `p` tokens.
    fn mem_plan(&self, p: usize) -> Option<crate::qwen4_exec::Qwen4Mem> {
        crate::qwen4_exec::Qwen4Mem::of_layers(&self.gguf, p, self.first..self.first + self.layers.len())
    }

    /// Activation scratch of prefill chunks of `p` tokens, as the load-time plan counts it.
    fn scratch_bytes(&self, p: usize) -> u64 {
        self.mem_plan(p).map_or(0, |m| m.scratch)
    }

    /// A prompt of `n` tokens that needs fewer chunks at `pb_lend` borrows the bigger chunk's scratch from the expert
    /// caches: some layers give up theirs (`empty_caches`), or all of them shrink when experts are read from disk (every
    /// layer keeps its kind, so no weights move), and the chunk-sized buffers are rebuilt;
    /// `unlend` reverses both at the first short call after the prompt. Long prompts then stream the host-resident experts over PCIe fewer
    /// times, without the bigger scratch costing decode its cache all the time. Returns whether it lent.
    fn lend_for(&mut self, n: usize) -> Result<bool, EngineError> {
        let big = self.pb_lend;
        // Lending and giving back take ~0.4 s together on a 12 GB card; a chunk saved is ~0.3 s. Once lent, the bigger
        // chunk stays until a call of at most one normal chunk (decode, verify, slot steps: `run_inputs`), so the
        // segments one long prompt arrives in (snapshot points) share one lend.
        if self.lent > 0 {
            return Ok(true);
        }
        let min_saved = if self.disk_store.is_some() { 1 } else { 2 };
        if big <= self.pb || n.div_ceil(self.pb) < n.div_ceil(big) + min_saved || self.slot_mode() {
            return Ok(false);
        }
        if self.gs.place.iter().all(|p| *p == Place::Resident) {
            return Ok(false); // nothing streams over PCIe: a bigger chunk gains little
        }
        let extra = self.scratch_bytes(big).saturating_sub(self.scratch_bytes(self.pb));
        let stage_extra = if self.is_pure_disk() && !self.direct_host && self.stage.is_none() {
            self.disk_stage_need.iter().sum::<u64>()
        } else {
            0
        };
        let total_extra = extra.saturating_add(stage_extra);
        let budget = if self.disk_store.is_some() {
            let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
            let reserve = vram_reserve_bytes();
            let live_budget = dgpu_free(&self.ctx).map_or(u64::MAX, |free| {
                held.saturating_add(free)
                    .saturating_sub(reserve.saturating_add(VRAM_ADAPT_SHRINK_EXTRA))
            });
            self.plan_budget(self.cap).min(live_budget).saturating_sub(total_extra)
        } else {
            self.plan_budget(self.cap).saturating_sub(extra)
        };
        let (target, slots) = self.gs.pi.plan(budget);
        let only_caches = slots.is_some()
            && target.iter().zip(&self.gs.place).all(|(t, c)| match (t, c) {
                (Place::Host(a), Place::Host(b)) => a <= b,
                (Place::DiskCached(a), Place::DiskCached(b)) => a <= b,
                (a, b) => a == b,
            });
        if !only_caches {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        self.lent = extra;
        self.stage_lent = stage_extra;
        let emptied = self.empty_caches(&target);
        let res = if emptied.is_some() { Ok(()) } else { self.replan(budget) };
        let res = res.and_then(|()| self.rebuild_chunk_bufs(big)).and_then(|()| {
            if stage_extra > 0 {
                let need = self.disk_stage_need;
                let mk = |bytes: u64| self.ctx.create_device_buffer(bytes.max(16)).map_err(be);
                self.stage = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
            }
            Ok(())
        });
        if let Err(e) = res {
            eprintln!(
                "ocak: qwen4exp could not lend {} MiB of expert cache to {big}-token prefill chunks: {e}",
                total_extra >> 20
            );
            self.unlend(false)?;
            return Ok(false);
        }
        if std::env::var_os("OCAK_QWEN4_PROF").is_some() {
            eprintln!(
                "ocak: qwen4exp prefill chunk {} -> {big} tokens for {n} tokens ({} MiB from the expert caches{}, {:.0} ms)",
                self.pb_base,
                total_extra >> 20,
                emptied.map_or(String::new(), |k| format!(" of {k} layers")),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(true)
    }

    /// Makes the room `replan` would make by shrinking every host layer's expert cache to `target`, but by dropping some whole
    /// caches: the others are neither reallocated nor emptied, and `unlend` only builds the missing ones. No chunk reads a
    /// cache while the VRAM is lent (it has more than `pb_base` tokens). Returns the number of caches dropped; `None`, with
    /// nothing changed, when layers read their experts from disk: they cannot do without a cache.
    fn empty_caches(&mut self, target: &[Place]) -> Option<usize> {
        if target.iter().any(|p| matches!(p, Place::DiskCached(_))) {
            return None;
        }
        let bytes = |e: &GExp| e.cache.as_ref().map_or(0, |c| c.bufs.iter().map(|b| b.size()).sum::<u64>());
        let held: Vec<u64> = self.layers.iter().map(|l| l.exp.as_ref().map_or(0, bytes)).collect();
        let hosts = target.iter().enumerate().filter(|(_, p)| matches!(p, Place::Host(_)));
        let left = hosts.map(|(il, &p)| self.held_vram(p, il)).sum();
        let empty = caches_to_empty(&held, left);
        for (il, &size) in held.iter().enumerate() {
            // A cache that could not be allocated earlier counts as given up too: `unlend` tries it again.
            if matches!(self.gs.place[il], Place::Host(_)) && (size == 0 || empty.contains(&il)) {
                if let Some(e) = self.layers[il].exp.as_mut() {
                    e.cache = None;
                }
                self.gs.place[il] = Place::Host(0);
            }
        }
        Some(empty.len())
    }

    /// Gives the lent VRAM back: the normal chunk scratch (and on-demand `DiskCached` stage when `!keep_stage`),
    /// then the expert caches as planned for the capacity. A no-op when nothing is lent.
    fn unlend(&mut self, keep_stage: bool) -> Result<(), EngineError> {
        if self.lent == 0 && self.pb == self.pb_base {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let free0 = dgpu_free(&self.ctx);
        let mut freed = self.scratch_bytes(self.pb).saturating_sub(self.scratch_bytes(self.pb_base));
        if !keep_stage && self.is_pure_disk() && self.stage.is_some() {
            freed += self.stage.as_ref().map_or(0, |s| s.iter().map(|b| b.size()).sum::<u64>());
            self.stage = None;
            self.stage_lent = 0;
        }
        self.rebuild_chunk_bufs(self.pb_base)?;
        self.lent = 0;
        // The driver may release freed buffers lazily, and on amdgpu caches allocated before the scratch's memory shows
        // as free would push other buffers out of VRAM rather than fail. Wait (up to 1 s) until the free figure has grown
        // by most of what was freed; on RADV it already has (0 polls measured).
        let mut waited = 0;
        if let Some(f0) = free0 {
            while waited < 40 && dgpu_free(&self.ctx).is_some_and(|f| f < f0 + freed * 3 / 4) {
                std::thread::sleep(std::time::Duration::from_millis(25));
                waited += 1;
            }
        }
        let t_wait = t0.elapsed().as_secs_f64() * 1e3;
        // Never past what is free now (other programs may have taken VRAM meanwhile).
        let plan_budget = self.plan_budget(self.cap);
        let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
        let headroom = if self.disk_store.is_some() {
            vram_reserve_bytes().saturating_add(VRAM_ADAPT_SHRINK_EXTRA)
        } else {
            512 << 20
        };
        let budget = dgpu_free(&self.ctx).map_or(plan_budget, |free| {
            plan_budget.min(held.saturating_add(free).saturating_sub(headroom))
        });
        self.try_replan(budget)?;
        if std::env::var_os("OCAK_QWEN4_PROF").is_some() {
            eprintln!(
                "ocak: qwen4exp expert caches restored in {:.0} ms (scratch + wait {t_wait:.0} ms, {waited} polls; budget {} of {} MiB)",
                t0.elapsed().as_secs_f64() * 1e3,
                budget >> 20,
                plan_budget >> 20
            );
        }
        Ok(())
    }

    /// Rebuilds the chunk-sized scratch for chunks of `p` tokens, keeping the sequence buffers in it. The old scratch is
    /// freed before the new one is made, so the two never coexist; if the new one does not fit, the old size is rebuilt.
    fn rebuild_chunk_bufs(&mut self, p: usize) -> Result<(), EngineError> {
        if p == self.pb {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        let tiny = make_bufs(&ctx, &self.bd, 1, 0, 0, zeros(&ctx, 4)?)?;
        let keep = {
            let old = std::mem::replace(&mut self.b, tiny);
            let Bufs {
                ple_hist,
                ple_tmp,
                pos3_all,
                idx_score,
                rba_misses,
                logits,
                pt,
                factors,
                ..
            } = old;
            (ple_hist, ple_tmp, pos3_all, idx_score, rba_misses, logits, pt, factors)
        };
        let (nb, p) = match make_bufs(&ctx, &self.bd, p, 0, 0, zeros(&ctx, 4)?) {
            Ok(b) => (b, p),
            Err(e) if p != self.pb => {
                eprintln!("ocak: qwen4exp {p}-token prefill scratch did not fit ({e}); keeping {}", self.pb);
                (make_bufs(&ctx, &self.bd, self.pb, 0, 0, zeros(&ctx, 4)?)?, self.pb)
            }
            Err(e) => return Err(e),
        };
        let mut nb = nb;
        (
            nb.ple_hist,
            nb.ple_tmp,
            nb.pos3_all,
            nb.idx_score,
            nb.rba_misses,
            nb.logits,
            nb.pt,
            nb.factors,
        ) = keep;
        self.b = nb;
        self.pb = p;
        Ok(())
    }

    fn held_vram(&self, p: Place, il: usize) -> u64 {
        let n_exp = self.cpu.n_expert_used().0.max(1) as u64;
        match p {
            Place::Resident => self.gs.pi.lbytes[il],
            Place::Host(s) | Place::DiskCached(s) => s as u64 * self.gs.pi.lbytes[il] / n_exp,
            Place::Cpu => 0,
        }
    }

    /// Checks live host RAM (L2) and GPU VRAM (L1) headroom and adapts `Place::DiskCached` expert caches safely.
    /// No-op when `OCAK_EXPERT_DISK_CACHE` is off (`self.disk_store.is_none()`).
    /// - `allow_l1_grow`: only enabled at request boundaries or when idle (never mid-generation).
    /// - `force`: bypasses routine polling intervals (still respects L1 replan cooldown unless emergency).
    fn adapt_memory(&mut self, allow_l1_grow: bool, force: bool) -> Result<(), EngineError> {
        if let Some(st) = self.rba_nvme.as_mut() {
            st.adapt_memory(force);
        }
        let Some(ds) = self.disk_store.as_mut() else {
            return Ok(());
        };
        ds.adapt_memory(force);
        if !vram_adapt_enabled() || self.slot_mode() || self.lent > 0 || self.stage_lent > 0 {
            return Ok(());
        }
        let has_cache = self.gs.place.iter().any(|p| matches!(p, Place::DiskCached(_)));
        if !has_cache {
            return Ok(());
        }
        let now = std::time::Instant::now();
        if !force && now.duration_since(self.last_vram_check) < std::time::Duration::from_secs(2) {
            return Ok(());
        }
        self.last_vram_check = now;
        let Some(free) = dgpu_free(&self.ctx) else {
            return Ok(());
        };
        let reserve = vram_reserve_bytes();
        let emergency = free < (reserve / 2).max(256 << 20);
        if !emergency && now.duration_since(self.last_vram_replan) < std::time::Duration::from_secs(3) {
            return Ok(());
        }
        let n_l = self.gs.place.len();
        let held: u64 = (0..n_l).map(|il| self.held_vram(self.gs.place[il], il)).sum();
        let plan_cap = self.plan_budget(self.cap);
        let min_vram = n_l as u64 * self.gs.pi.min_slots as u64 * self.gs.pi.max_all_expert_bytes;
        let Some(target_budget) = vram_adapt_decision(free, held, plan_cap, min_vram, reserve, allow_l1_grow) else {
            return Ok(());
        };
        let (target_place, target_slots) = self.gs.pi.plan(target_budget);
        if target_place == self.gs.place {
            return Ok(());
        }
        let old_slots = self
            .gs
            .place
            .iter()
            .find_map(|p| match *p {
                Place::DiskCached(s) => Some(s),
                _ => None,
            })
            .unwrap_or(0);
        let t0 = std::time::Instant::now();
        self.try_replan(target_budget)?;
        self.last_vram_replan = std::time::Instant::now();
        let new_held: u64 = (0..n_l).map(|il| self.held_vram(self.gs.place[il], il)).sum();
        let action = if new_held < held { "shrunk" } else { "expanded" };
        eprintln!(
            "ocak: L1 expert VRAM cache {action} {} -> {} MiB ({old_slots} -> {} slots/layer, free VRAM {} MiB, reserve {} MiB, {:.0} ms)",
            held >> 20,
            new_held >> 20,
            target_slots.unwrap_or(0),
            free >> 20,
            reserve >> 20,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// Raises the token capacity of the KV, indexer and MTP caches to `new_cap`. The expert placement is first re-planned
    /// for the VRAM the caches will take (caches shrink, resident layers move to host memory or the CPU, never the other
    /// way), then each buffer is reallocated and copied one at a time so a layer's old and new copy never coexist with
    /// another's. A failure leaves `cap` unchanged and every buffer valid.
    fn grow(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let t0 = std::time::Instant::now();
        let old_cap = self.cap;
        if self.slot_mode() {
            // Other sequences' caches hold VRAM the expert plan does not know about: never re-plan the experts here
            // (a smaller capacity's plan would move experts into VRAM), only resize this sequence's own caches, in
            // GTT when VRAM is full. amdgpu often grants a VRAM allocation past what is free by evicting other buffers
            // (the experts), so check the telemetry first rather than waiting for an allocation to fail.
            if !self.seq_gtt && !vram_fits(&self.ctx, self.seq_vram_bytes(new_cap).saturating_sub(self.seq_vram_bytes(old_cap))) {
                eprintln!("ocak: qwen4exp request caches move to GTT at {new_cap} tokens (VRAM full): attention will be slower");
                self.seq_gtt = true;
            }
            if let Err(e) = self.resize_buffers(new_cap) {
                if self.seq_gtt {
                    return Err(e);
                }
                self.seq_gtt = true;
                self.resize_buffers(new_cap)?;
            }
            self.cap = new_cap;
            if new_cap > slot_cap0() * 4 {
                self.log_capacity(old_cap, t0);
            }
            return Ok(());
        }
        // Physical check (the plan's budget keeps a margin; this stops an over-large limit from losing the device).
        let free_now = match crate::gpu_mem::amd_telemetry(&self.ctx) {
            Some(t) if t.is_apu() => Some(t.effective_free_bytes()),
            Some(t) => Some(t.vram_total_bytes.saturating_sub(t.vram_used_bytes)),
            None => dgpu_free(&self.ctx),
        };
        let disk_mode = self.disk_store.is_some();
        let want_rba = self.rba_tier_for_cap(new_cap) != crate::rba_kv::RbaTier::Off;
        let mut live_cap_budget: Option<u64> = None;
        if let (Some(p), Some(free_now)) = (self.mem_plan(self.pb), free_now) {
            let old_vram = p.vram_for_cap(old_cap, self.rba_active().then_some(self.rba_cfg.pages), self.pb);
            let new_vram = p.vram_for_cap(new_cap, want_rba.then_some(self.rba_cfg.pages), self.pb);
            let delta = new_vram.saturating_sub(old_vram);
            let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
            let freed = if disk_mode {
                // DiskCached layers can shrink down to `min_slots` in VRAM without spilling to GTT/CPU.
                let min_vram = self.gs.pi.lbytes.len() as u64 * self.gs.pi.min_slots as u64 * self.gs.pi.max_all_expert_bytes;
                held.saturating_sub(min_vram) as i64
            } else {
                self.replan_gain(self.plan_budget(new_cap))
            };
            let free = free_now.saturating_add_signed(freed);
            if free < delta + (96 << 20) {
                return Err(EngineError::Backend(format!(
                    "a {new_cap}-token context needs {} MiB more VRAM than is free ({} MiB, with every expert cache given up)",
                    delta >> 20,
                    free >> 20
                )));
            }
            if disk_mode {
                // Target a live VRAM budget that leaves room for `delta` plus a 256 MiB WDDM headroom right on attempt 0.
                live_cap_budget = Some((held + free_now).saturating_sub(delta + (256 << 20)));
            }
        }
        // First try the planned budget (experts resident when it fits). If the physical
        // allocations do not fit, retry with a partial-resident plan: cache_off forces
        // first-fit placement (layers resident in order until the budget is spent, the
        // rest host-streamed without cache), which frees VRAM a layer at a time while
        // keeping almost every layer resident - instead of the cached plan's cliff to
        // zero resident. Budget steps down 256MiB from just under the expert total.
        // regrow() is idempotent at equal sizes, so retries after a partial resize converge.
        let mut budget = self.plan_budget(new_cap);
        if let Some(cap_b) = live_cap_budget {
            budget = budget.min(cap_b);
        }
        self.gs.room2 = (self.gs.stage2_room)(new_cap);
        let total_experts: u64 = self.gs.pi.lbytes.iter().sum();
        let saved_cache_off = self.gs.pi.cache_off;
        let mut attempt = 0;
        let result = loop {
            match self.replan(budget).and_then(|()| self.resize_buffers(new_cap)) {
                Ok(()) => break Ok(()),
                Err(e) => {
                    if attempt >= 7 {
                        break Err(e);
                    }
                    attempt += 1;
                    if attempt == 1 {
                        // Retry the same plan once: a failed resize may have freed partial
                        // allocations that now coalesce into a usable block.
                        eprintln!(
                            "ocak: grow to {new_cap} tokens did not fit VRAM (attempt {attempt}); retrying same expert budget {} MiB",
                            budget >> 20
                        );
                    } else if attempt == 2 && !saved_cache_off && !disk_mode {
                        self.gs.pi.cache_off = true;
                        budget = budget.min(total_experts.saturating_sub(256 << 20));
                        eprintln!("ocak: grow to {new_cap} tokens did not fit VRAM (attempt {attempt}); retrying partial-resident with expert budget {} MiB (cache_off={})", budget >> 20, self.gs.pi.cache_off);
                    } else {
                        budget = budget.saturating_sub(256 << 20);
                        eprintln!("ocak: grow to {new_cap} tokens did not fit VRAM (attempt {attempt}); retrying with expert budget {} MiB (cache_off={})", budget >> 20, self.gs.pi.cache_off);
                    }
                }
            }
        };
        self.gs.pi.cache_off = saved_cache_off;
        result?;
        self.cap = new_cap;
        if self.rba_active() {
            if let Some(ds) = self.disk_store.as_mut() {
                ds.adapt_memory(true);
            }
        }
        self.log_capacity(old_cap, t0);
        Ok(())
    }

    fn resize_buffers(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let page_words = ocak_vk::kv_page_words(n_kv, hd);
        let page_bytes = page_words as u64 * 4;
        let new_pages = (new_cap.div_ceil(16) + 1) as u64;
        let pooled_bytes = self.pooled_bytes_for(new_cap);
        let gtt = self.seq_gtt;
        let old_tier = self.rba_tier;
        let want_tier = self.rba_tier_for_cap(new_cap);
        let want_rba = want_tier != crate::rba_kv::RbaTier::Off;
        let rba_pages = self.rba_cfg.pages;

        if want_tier == crate::rba_kv::RbaTier::Nvme {
            let n_full = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, GMixer::Full { idx: Some(_), .. }))
                .count();
            if self.rba_nvme.is_none() {
                let (st, sb) = Self::build_rba_nvme(&ctx, n_full, page_bytes as usize, self.pb_pad, rba_pages, &self.rba_nvme_cfg)?;
                self.rba_nvme = Some(st);
                self.rba_nvme_bufs = Some(sb);
                self.rba_nvme_dense_synced = vec![0; n_full];
                self.rba_nvme_slice = vec![0; n_full];
            }
            let live_tokens = self.seq_written_pos;
            let live_pages = live_tokens.div_ceil(16);
            let last_partial = (live_tokens & 15) != 0;
            let store = self.rba_nvme.as_mut().expect("rba_nvme initialized");
            let mut mig_buf: Vec<u8> = Vec::new();
            let mut fi = 0usize;
            for l in &mut self.layers {
                if let GMixer::Full { kv, idx, rba, .. } = &mut l.mixer {
                    let has_idx = idx.is_some();
                    if has_idx {
                        // Migrate live pages from VRAM/GTT `kv` into `RbaNvmeStore` (idempotent if already 16-byte dummy).
                        let avail_pages = (kv.size() / page_bytes) as usize;
                        if avail_pages > 0 {
                            let copy_pages = live_pages.min(avail_pages);
                            if copy_pages > 0 {
                                let chunk_max = 128usize;
                                mig_buf.resize(chunk_max * page_bytes as usize, 0);
                                let mut p0 = 0usize;
                                while p0 < copy_pages {
                                    let cnt = (copy_pages - p0).min(chunk_max);
                                    let bytes = cnt * page_bytes as usize;
                                    ctx.download(kv, p0 as u64 * page_bytes, &mut mig_buf[..bytes]).map_err(be)?;
                                    let chunk_partial = last_partial && (p0 + cnt == copy_pages);
                                    store.ingest_prefill_chunk(
                                        fi,
                                        p0 as u32,
                                        &mig_buf[..bytes],
                                        cnt,
                                        page_bytes as usize,
                                        chunk_partial,
                                    )?;
                                    p0 += cnt;
                                }
                            }
                            *kv = ctx.create_device_buffer(16).map_err(be)?;
                        }
                        if let Some(ix) = idx {
                            regrow_in(&ctx, &mut ix.pooled, pooled_bytes, true, gtt)?;
                        }
                        if let Some(bank) = rba.as_mut() {
                            bank.grow_pt(&ctx, new_pages as usize)?;
                        } else {
                            *rba = Some(Box::new(crate::rba_kv::RbaGpuBank::new(
                                &ctx,
                                rba_pages,
                                new_pages as usize,
                                page_words,
                            )?));
                        }
                        fi += 1;
                    } else {
                        regrow_in(&ctx, kv, new_pages * page_bytes, false, gtt)?;
                    }
                }
            }
            self.rba_nvme_dense_synced.fill(0);
            if old_tier == crate::rba_kv::RbaTier::Off {
                self.mark_rba_inval(0);
            }
        } else {
            if old_tier == crate::rba_kv::RbaTier::Nvme {
                // Returning from NVMe tier (e.g. `shrink()` on fresh conversation): release L2 RAM & temp files.
                self.rba_nvme = None;
                self.rba_nvme_bufs = None;
                self.rba_nvme_dense_synced.fill(0);
            }
            let kv_gtt = gtt || want_tier == crate::rba_kv::RbaTier::Gtt;
            for l in &mut self.layers {
                if let GMixer::Full { kv, idx, rba, .. } = &mut l.mixer {
                    let layer_had_rba = rba.is_some();
                    if !want_rba && layer_had_rba {
                        // Release the VRAM bank before moving KV back into VRAM (shrink path).
                        *rba = None;
                    }
                    let force_move = (want_tier == crate::rba_kv::RbaTier::Gtt) != (old_tier == crate::rba_kv::RbaTier::Gtt)
                        || old_tier == crate::rba_kv::RbaTier::Nvme;
                    regrow_in_heap(&ctx, kv, new_pages * page_bytes, false, kv_gtt, force_move)?;
                    if let Some(ix) = idx {
                        // `ix.raw` is a fixed-size ring buffer (`raw_ring_toks`) and never needs resizing.
                        regrow_in(&ctx, &mut ix.pooled, pooled_bytes, true, gtt)?;
                    }
                    if want_rba && idx.is_some() {
                        if let Some(bank) = rba.as_mut() {
                            bank.grow_pt(&ctx, new_pages as usize)?;
                        } else {
                            *rba = Some(Box::new(crate::rba_kv::RbaGpuBank::new(
                                &ctx,
                                rba_pages,
                                new_pages as usize,
                                page_words,
                            )?));
                        }
                    }
                }
            }
        }
        if want_tier != old_tier && want_rba {
            let n_full = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, GMixer::Full { rba: Some(_), .. }))
                .count();
            let bank_mib = (n_full as u64 * rba_pages as u64 * page_bytes) >> 20;
            let cold_desc = match &self.rba_nvme {
                Some(st) => format!(
                    "cold KV on NVMe (L2 {} MiB, direct={})",
                    st.l2_capacity_bytes() >> 20,
                    st.direct_active()
                ),
                None => "cold KV in GTT".to_string(),
            };
            eprintln!(
                "ocak: qwen4exp RBA KV bank activated at {new_cap} tokens ({rba_pages} pages/layer = {bank_mib} MiB VRAM, {cold_desc})"
            );
        }
        if !self.rba_nvme_hinted && !self.slot_mode() && want_tier != crate::rba_kv::RbaTier::Nvme {
            let n_full = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, GMixer::Full { idx: Some(_), .. }))
                .count();
            let cold_kv = new_pages * n_full as u64 * page_bytes;
            let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
            if n_full > 0 && self.rba_cfg.nvme_hint_needed(new_cap, cold_kv, avail, self.is_apu) {
                eprintln!(
                    "ocak: Qwen4 KV at {new_cap} tokens needs {} MiB; set OCAK_RBA_COLD=nvme to spill cold KV pages to temporary NVMe files",
                    cold_kv >> 20
                );
                self.rba_nvme_hinted = true;
            }
        }
        self.rba_tier = want_tier;
        regrow_in(&ctx, &mut self.b.pos3_all, ((new_cap + self.pb_pad) * 12) as u64, true, gtt)?;
        let scratch = self.slots.iter().flatten().map(|s| s.cap).fold(new_cap, usize::max);
        self.fit_scratch(scratch)
    }

    /// Disables the RBA tier before entering multi-slot mode, materializing any live NVMe KV pages
    /// into full-sized normal KV buffers so `swap_seq` and `rec_full_rows` always see real buffers.
    fn leave_rba_for_slots(&mut self) -> Result<(), EngineError> {
        if !self.rba_active() {
            return Ok(());
        }
        if self.rba_tier == crate::rba_kv::RbaTier::Gtt {
            for l in &mut self.layers {
                if let GMixer::Full { rba, .. } = &mut l.mixer {
                    *rba = None;
                }
            }
            self.rba_tier = crate::rba_kv::RbaTier::Off;
            self.rba_inval_from = None;
            self.rba_last_pos = 0;
            return Ok(());
        }
        if let Some(store) = self.rba_nvme.as_ref() {
            store.flush_async()?;
        }
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) * 4;
        let cap_pages = self.cap.div_ceil(16) + 1;
        let kv_bytes = cap_pages as u64 * page_bytes as u64;
        let n_full = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, GMixer::Full { idx: Some(_), .. }))
            .count();
        let total_kv = n_full as u64 * kv_bytes;
        let alloc_kvs = |gtt: bool| -> Result<Vec<Buffer>, EngineError> {
            let mut out = Vec::with_capacity(n_full);
            for _ in 0..n_full {
                let b = if gtt {
                    ctx.create_gtt_buffer(kv_bytes)
                } else {
                    ctx.create_device_buffer(kv_bytes)
                }
                .map_err(be)?;
                out.push(b);
            }
            Ok(out)
        };
        let new_kvs = if self.seq_gtt || !vram_fits(&ctx, total_kv) {
            alloc_kvs(true)?
        } else {
            alloc_kvs(false).or_else(|_| alloc_kvs(true))?
        };
        let live_pages = self.seq_written_pos.div_ceil(16).min(cap_pages);
        if live_pages > 0 {
            if let Some(store) = self.rba_nvme.as_mut() {
                let chunk_max = 128usize;
                let mut mig_buf = vec![0u8; chunk_max.min(live_pages) * page_bytes];
                for (fi, dst_kv) in new_kvs.iter().enumerate() {
                    let mut p0 = 0usize;
                    while p0 < live_pages {
                        let cnt = (live_pages - p0).min(chunk_max);
                        for i in 0..cnt {
                            let off = i * page_bytes;
                            store.read_page_into(fi, (p0 + i) as u32, &mut mig_buf[off..off + page_bytes])?;
                        }
                        ctx.upload(dst_kv, (p0 * page_bytes) as u64, &mig_buf[..cnt * page_bytes])
                            .map_err(be)?;
                        p0 += cnt;
                    }
                }
            }
        }
        let mut kv_iter = new_kvs.into_iter();
        for l in &mut self.layers {
            if let GMixer::Full { kv, idx: Some(_), rba, .. } = &mut l.mixer {
                *kv = kv_iter.next().expect("n_full matches");
                *rba = None;
            }
        }
        self.rba_nvme = None;
        self.rba_nvme_bufs = None;
        self.rba_nvme_dense_synced.fill(0);
        self.rba_nvme_slice.fill(0);
        self.rba_tier = crate::rba_kv::RbaTier::Off;
        self.rba_inval_from = None;
        self.rba_last_pos = 0;
        Ok(())
    }

    /// Exchanges the working sequence's state with `s` (buffer handles only).
    fn swap_seq(&mut self, s: &mut SeqSet) {
        use std::mem::swap;
        let (mut fi, mut li) = (0, 0);
        for l in &mut self.layers {
            match &mut l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let f = &mut s.full[fi];
                    fi += 1;
                    swap(kv, &mut f.0);
                    if let (Some(ix), Some((raw, pooled))) = (idx.as_mut(), f.1.as_mut()) {
                        swap(&mut ix.raw, raw);
                        swap(&mut ix.pooled, pooled);
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let x = &mut s.lin[li];
                    li += 1;
                    swap(conv_state, &mut x.0);
                    swap(ssm_state, &mut x.1);
                }
            }
        }
        swap(&mut self.b.pos3_all, &mut s.pos3_all);
        swap(&mut self.b.ple_hist, &mut s.ple_hist);
        swap(&mut self.cap, &mut s.cap);
        swap(&mut self.seq_gtt, &mut s.gtt);
        self.cpu.swap_state(&mut s.cpu);
        // The MTP drafter's own caches travel with the sequence: each slot has its own drafter state.
        if let (Some(m), Some(ms)) = (&mut self.mtp, &mut s.mtp) {
            if let GMixer::Full { kv, idx, .. } = &mut m.layer.mixer {
                swap(kv, &mut ms.kv);
                if let (Some(ix), Some(raw), Some(pooled)) = (idx.as_mut(), ms.raw.as_mut(), ms.pooled.as_mut()) {
                    swap(&mut ix.raw, raw);
                    swap(&mut ix.pooled, pooled);
                }
            }
            swap(&mut m.cap, &mut ms.cap);
        }
        swap(&mut self.pending_mtp_warm, &mut s.pending_warm);
        swap(&mut self.seq_written_pos, &mut s.written_pos);
        self.mark_rba_inval(0);
        self.rba_last_pos = 0;
    }

    /// Copies the working sequence's state into `set` (`to_set`) or back, each buffer up to the smaller of the two sizes:
    /// every cache is indexed by position, so a set sized for fewer tokens holds their prefix.
    fn copy_seq(&self, set: &SeqSet, to_set: bool) -> Result<(), EngineError> {
        let mut rec = self.ctx.try_begin().map_err(be)?;
        let mut cp = |work: &Buffer, other: &Buffer| {
            let n = work.size().min(other.size());
            if to_set {
                rec.copy_buf_region(work, 0, other, 0, n);
            } else {
                rec.copy_buf_region(other, 0, work, 0, n);
            }
        };
        let (mut fi, mut li) = (0, 0);
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let f = &set.full[fi];
                    fi += 1;
                    cp(kv, &f.0);
                    if let (Some(ix), Some((raw, pooled))) = (idx.as_ref(), f.1.as_ref()) {
                        cp(&ix.raw, raw);
                        cp(&ix.pooled, pooled);
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let x = &set.lin[li];
                    li += 1;
                    cp(conv_state, &x.0);
                    cp(ssm_state, &x.1);
                }
            }
        }
        cp(&self.b.pos3_all, &set.pos3_all);
        cp(&self.b.ple_hist, &set.ple_hist);
        rec.finish_and_wait().map_err(be)
    }

    /// The buffers of `set`, or of the working sequence (those of `copy_seq`), each with the bytes its first `len` positions
    /// take.
    fn seq_parts<'a>(&'a self, set: Option<&'a SeqSet>, len: usize) -> Vec<(&'a Buffer, u64)> {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kv_bytes = (len.div_ceil(16) * ocak_vk::kv_page_words(n_kv, hd) * 4) as u64;
        let raw_ring = self.raw_ring_toks();
        let elem_bytes = self.pooled_elem_bytes();
        let mut parts = Vec::new();
        let (mut fi, mut li) = (0, 0);
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let (kv, idx) = match set {
                        Some(s) => (&s.full[fi].0, s.full[fi].1.as_ref().map(|(raw, pooled)| (raw, pooled))),
                        None => (kv, idx.as_ref().map(|ix| (&ix.raw, &ix.pooled))),
                    };
                    fi += 1;
                    parts.push((kv, kv_bytes));
                    if let Some((raw, pooled)) = idx {
                        parts.push((raw, (len.min(raw_ring) * idx_dim * 4) as u64));
                        parts.push((pooled, (len.div_ceil(kpool.max(1)) * idx_dim * elem_bytes) as u64));
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let (conv, ssm) = set.map_or((conv_state, ssm_state), |s| (&s.lin[li].0, &s.lin[li].1));
                    li += 1;
                    parts.push((conv, conv.size()));
                    parts.push((ssm, ssm.size()));
                }
            }
        }
        let (pos3, hist) = set.map_or((&self.b.pos3_all, &self.b.ple_hist), |s| (&s.pos3_all, &s.ple_hist));
        parts.push((pos3, (len * 12) as u64));
        parts.push((hist, hist.size()));
        parts
    }

    /// Values of the PLE conv history and bytes of the DeltaNet states in `export_linear_state`.
    fn linear_state_sizes(&self) -> (usize, usize) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let hist = if self.ple_layer.is_some() { hl * streams * n } else { 0 };
        let device = self.layers.iter().map(|l| match &l.mixer {
            GMixer::Linear { conv_state, ssm_state, .. } => (conv_state.size() + ssm_state.size()) as usize,
            GMixer::Full { .. } => 0,
        });
        (hist, device.sum::<usize>() + self.raw_blocks(0).iter().map(|b| b.2).sum::<usize>())
    }

    /// Where the raw indexer keys of the block with position `pos` are in each full layer: buffer, offset and length in bytes.
    /// The ring overwrites them, but the block is pooled only once it is complete, so a state taken inside it keeps them.
    fn raw_blocks(&self, pos: usize) -> Vec<(&Buffer, u64, usize)> {
        let (_, dim, _, kpool) = self.cpu.idx_params();
        if kpool == 0 {
            return Vec::new();
        }
        let ring = self.raw_ring_toks();
        debug_assert!(ring.is_multiple_of(kpool));
        let at = (pos / kpool * kpool % ring * dim * 4) as u64;
        let raw = self.layers.iter().filter_map(|l| match &l.mixer {
            GMixer::Full { idx: Some(ix), .. } => Some(&ix.raw),
            _ => None,
        });
        raw.map(|b| (b, at, kpool * dim * 4)).collect()
    }

    /// A fresh (zeroed) sequence state for `cap` tokens, in VRAM or else in GTT.
    fn new_seq(&self, cap: usize) -> Result<SeqSet, EngineError> {
        let draft = self.mtp.as_ref().filter(|_| crate::engine::slot_mtp_enabled()).and_then(|m| {
            let GMixer::Full { kv, idx, .. } = &m.layer.mixer else {
                return None;
            };
            Some(DraftLayout {
                cap: m.cap,
                kv: kv.size(),
                index: idx.as_ref().map(|i| (i.raw.size(), i.pooled.size())),
                raw_gtt: crate::qwen4_exec::qwen4_raw_in_gtt(),
            })
        });
        let bytes = self.seq_vram_bytes(cap).saturating_add(draft.map_or(0, DraftLayout::vram));
        if std::env::var("OCAK_QWEN4_SLOT_GTT").is_ok_and(|v| v == "1") || !vram_fits(&self.ctx, bytes) {
            return self.new_seq_in(cap, true, draft);
        }
        self.new_seq_in(cap, false, draft).or_else(|_| self.new_seq_in(cap, true, draft))
    }

    /// VRAM one sequence's caches take at `cap` tokens when they are not in GTT.
    fn seq_vram_bytes(&self, cap: usize) -> u64 {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, _) = self.cpu.idx_params();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let raw_gtt = crate::qwen4_exec::qwen4_raw_in_gtt();
        let raw_bytes = if raw_gtt { 0 } else { (self.raw_ring_toks() * idx_dim * 4) as u64 };
        let pooled_bytes = self.pooled_bytes_for(cap);
        let mut bytes = ((cap + self.pb_pad) * 12) as u64 + self.b.ple_hist.size();
        for l in &self.layers {
            bytes += match &l.mixer {
                GMixer::Full { idx, .. } => {
                    let kv = (cap.div_ceil(16) + 1) as u64 * page_bytes;
                    let ix = match idx {
                        Some(_) => raw_bytes + pooled_bytes,
                        None => 0,
                    };
                    kv + ix
                }
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
            };
        }
        bytes
    }

    fn new_seq_in(&self, cap: usize, gtt: bool, draft: Option<DraftLayout>) -> Result<SeqSet, EngineError> {
        let ctx = &self.ctx;
        let z = |n: usize| if gtt { zeros_gtt(ctx, n) } else { zeros(ctx, n) };
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, _) = self.cpu.idx_params();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let kv_bytes = (cap.div_ceil(16) + 1) as u64 * page_bytes;
        let raw_ring = self.raw_ring_toks();
        let pooled_words = (self.pooled_bytes_for(cap) as usize).div_ceil(4);
        let mut full = Vec::new();
        let mut lin = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { idx, .. } => {
                    let kv = if gtt {
                        ctx.create_gtt_buffer(kv_bytes)
                    } else {
                        ctx.create_device_buffer(kv_bytes)
                    }
                    .map_err(be)?;
                    let ix = match idx {
                        Some(_) => {
                            let raw = if gtt || crate::qwen4_exec::qwen4_raw_in_gtt() {
                                zeros_gtt(ctx, raw_ring * idx_dim)?
                            } else {
                                zeros(ctx, raw_ring * idx_dim)?
                            };
                            Some((raw, z(pooled_words)?))
                        }
                        None => None,
                    };
                    full.push((kv, ix));
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    lin.push((z(conv_state.size() as usize / 4)?, z(ssm_state.size() as usize / 4)?));
                }
            }
        }
        // Parked snapshots never carry draft buffers: resumed requests warm a new drafter.
        let mtp = if let Some(plan) = draft {
            let kv = if gtt {
                ctx.create_gtt_buffer(plan.kv)
            } else {
                ctx.create_device_buffer(plan.kv)
            }
            .map_err(be)?;
            let (raw, pooled) = if let Some((r, p)) = plan.index {
                let raw = if gtt || plan.raw_gtt {
                    zeros_gtt(ctx, r as usize / 4)?
                } else {
                    zeros(ctx, r as usize / 4)?
                };
                (Some(raw), Some(z(p as usize / 4)?))
            } else {
                (None, None)
            };
            Some(MtpSlot {
                kv,
                raw,
                pooled,
                cap: plan.cap,
            })
        } else {
            None
        };
        Ok(SeqSet {
            cap,
            gtt,
            full,
            lin,
            pos3_all: z((cap + self.pb_pad) * 3)?,
            ple_hist: z(self.b.ple_hist.size() as usize / 4)?,
            cpu: Default::default(),
            mtp,
            pending_warm: Vec::new(),
            written_pos: 0,
        })
    }

    /// Host memory of a parked sequence with room for `cap` tokens (the buffers of `new_seq_in`).
    fn parked_seq_bytes(&self, cap: usize) -> u64 {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, _) = self.cpu.idx_params();
        let kv = ((cap.div_ceil(16) + 1) * ocak_vk::kv_page_words(n_kv, hd) * 4) as u64;
        let index = (self.raw_ring_toks() * idx_dim * 4) as u64 + self.pooled_bytes_for(cap);
        let layers: u64 = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Full { idx, .. } => kv + if idx.is_some() { index } else { 0 },
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
            })
            .sum();
        layers + ((cap + self.pb_pad) * 12) as u64 + self.b.ple_hist.size()
    }

    /// Makes room for `need` tokens in slot `id`'s caches (grown in place through the working set).
    fn ensure_slot_cap(&mut self, id: usize, need: usize) -> Result<(), EngineError> {
        let Some(mut set) = self.slots.get_mut(id).and_then(Option::take) else {
            return Err(EngineError::Backend(format!("qwen4exp slot {id} not allocated")));
        };
        let r = if need > set.cap && set.cap < self.max_ctx {
            self.swap_seq(&mut set);
            let want = self.tier_for(need);
            self.in_slot_op = true;
            let r = self.grow(want);
            self.in_slot_op = false;
            self.swap_seq(&mut set);
            r
        } else {
            Ok(())
        };
        self.slots[id] = Some(set);
        r?;
        let m = self.slots.iter().flatten().map(|s| s.cap).fold(self.cap, usize::max);
        if m > self.scratch_cap {
            self.fit_scratch(m)?;
        }
        Ok(())
    }

    fn ensure_row_scratch(&mut self) -> Result<(), EngineError> {
        if self.row_scratch.len() >= MAX_ROWS && self.row_logits_buf.is_some() {
            return Ok(());
        }
        let ctx = &self.ctx;
        let z = |n: usize| zeros(ctx, n);
        let (n, streams, n_head, _, hd, _) = self.cpu.dims();
        let (kh, vh, sd, _) = self.cpu.ssm_dims();
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let conv_ch = 2 * kh * sd + vh * sd;
        let ch = n * streams;
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let mut v = Vec::with_capacity(MAX_ROWS);
        for _ in 0..MAX_ROWS {
            v.push(RowScratch {
                qkv_raw: z(conv_ch)?,
                alpha: z(vh)?,
                beta: z(vh)?,
                qkv_conv: z(conv_ch)?,
                dn_out: z(vh * sd)?,
                q: z(n_head * hd)?,
                attn: z(n_head * hd)?,
                idx_q: z(ih.max(1) * idim.max(1))?,
                idx_ids: z((itop / kpool.max(1)).max(1))?,
                idx_cnt: z(1)?,
                ple_nrm: z(ch)?,
                ple_g: z(ch)?,
                ple_res: z(ch)?,
                ple_tmp: z(hl.max(1) * ch)?,
            });
        }
        let lb = ctx.create_device_buffer((MAX_ROWS * self.n_vocab * 4) as u64).map_err(be)?;
        self.row_scratch = v;
        self.row_logits_buf = Some(lb);
        Ok(())
    }

    /// Sizes the capacity-dependent scratch (`idx_score`, the identity page table) for `cap` tokens.
    fn fit_scratch(&mut self, cap: usize) -> Result<(), EngineError> {
        if cap == self.scratch_cap {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        let kpool = self.cpu.idx_params().3.max(1);
        let pages = (cap.div_ceil(16) + 1) as u64;
        let score = zeros(&ctx, ocak_vk::idx_score_rows(cap, kpool, self.pb) * (cap / kpool + 8))?;
        let pt: Vec<u32> = (0..pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((pages * 4).max(16)).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        self.b.idx_score = score;
        self.b.pt = pt_buf;
        self.scratch_cap = cap;
        Ok(())
    }

    fn log_capacity(&self, old_cap: usize, t0: std::time::Instant) {
        let new_cap = self.cap;
        let (mut nres, mut nhost, mut ndisk, mut ncpu) = (0, 0, 0, 0);
        for p in &self.gs.place {
            match p {
                Place::Resident => nres += 1,
                Place::Host(_) => nhost += 1,
                Place::DiskCached(_) => ndisk += 1,
                Place::Cpu => ncpu += 1,
            }
        }
        eprintln!(
            "ocak: qwen4exp context capacity {old_cap} -> {new_cap} tokens in {:.0} ms (experts: {nres} resident, {nhost} host, {ndisk} disk, {ncpu} CPU)",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    /// VRAM a `replan` to `budget` releases. While the caches lend, what the layers `empty_caches` emptied get back counts
    /// against it, so it can be negative.
    fn replan_gain(&self, budget: u64) -> i64 {
        let target = self.gs.pi.plan(budget).0;
        let least = if self.lent > 0 { i64::MIN } else { 0 };
        (0..target.len())
            .map(|il| (self.held_vram(self.gs.place[il], il) as i64 - self.held_vram(target[il], il) as i64).max(least))
            .sum()
    }

    /// Moves the expert placement exactly onto the plan for `budget` bytes of VRAM, the one a fresh load with that context
    /// would choose. Experts are not state (their weights are the mmap'd GGUF), so layers may move in either direction;
    /// everything that changes is released before anything is allocated. After an error the layers that miss something run on
    /// the CPU, so the next request still works; the next re-plan moves them back.
    fn replan(&mut self, budget: u64) -> Result<(), EngineError> {
        let res = self.move_experts(budget);
        if res.is_err() {
            self.unfinished_to_cpu();
        }
        res
    }

    /// `replan` where nothing depends on the plan being reached: after a failure the request goes on with what there is.
    fn try_replan(&mut self, budget: u64) -> Result<(), EngineError> {
        match self.replan(budget) {
            Err(e) if !e.is_device_lost() => {
                eprintln!("ocak: qwen4exp could not move the experts ({e}); some layers may run on the CPU for now");
                Ok(())
            }
            res => res,
        }
    }

    /// Puts every layer on the CPU that a failed `move_experts` left without its disk store, its cache or a staging buffer.
    fn unfinished_to_cpu(&mut self) {
        let lw = &self.cpu.weights().0[self.first..];
        for (il, (l, w)) in self.layers.iter_mut().zip(lw).enumerate() {
            let Some(e) = &l.exp else {
                self.gs.place[il] = Place::Cpu;
                continue;
            };
            let works = if e.is_disk() {
                e.cache.is_some() && self.miss_stage.is_some() && self.disk_store.as_ref().is_some_and(|d| d.has_layer(il))
            } else {
                let t = [&w.ffn.gate_exps, &w.ffn.up_exps, &w.ffn.down_exps];
                let fits = |s: &[Buffer; 3]| s.iter().zip(t).all(|(b, t)| b.size() >= t.info.n_bytes.max(16));
                !e.in_gtt() || self.direct_host || self.stage.as_ref().is_some_and(fits)
            };
            if !works {
                l.exp = None;
                self.gs.place[il] = Place::Cpu;
            } else if e.in_gtt() && e.cache.is_none() {
                self.gs.place[il] = Place::Host(0);
            }
        }
        // The second staging set is only used while no layer runs on the CPU, and then has to fit every host layer.
        self.stage2 = None;
    }

    fn move_experts(&mut self, budget: u64) -> Result<(), EngineError> {
        let _readers = ocak_gguf::coldread::keep_readers();
        let (target, _) = self.gs.pi.plan(budget);
        let ctx = Arc::clone(&self.ctx);
        let g = Arc::clone(&self.gguf);
        let n_exp_total = self.cpu.n_expert_used().0;
        let lw = &self.cpu.weights().0[self.first..self.first + self.layers.len()];
        let before = self.gs.place.clone();
        // Release first, then allocate: what a layer gives up pays for what another takes. A layer whose build fails
        // stays on the CPU, which is always valid.
        let only_cache: Vec<bool> = (0..target.len())
            .map(|il| {
                let same = matches!(
                    (before[il], target[il]),
                    (Place::Host(_), Place::Host(_)) | (Place::DiskCached(_), Place::DiskCached(_))
                );
                same && self.layers[il].exp.is_some()
            })
            .collect();
        for il in 0..target.len() {
            let (cur, eff) = (before[il], target[il]);
            if cur == eff {
                continue;
            }
            if only_cache[il] {
                if let Some(e) = self.layers[il].exp.as_mut() {
                    e.cache = None;
                }
            } else {
                self.layers[il].exp = None;
                self.gs.place[il] = Place::Cpu;
            }
        }
        for il in 0..target.len() {
            let (cur, eff) = (before[il], target[il]);
            if cur == eff {
                continue;
            }
            let f = &lw[il].ffn;
            if only_cache[il] {
                let b = match eff {
                    Place::Host(b) | Place::DiskCached(b) => b,
                    _ => 0,
                };
                if let Some(e) = self.layers[il].exp.as_mut() {
                    if b > 0 {
                        e.cache = crate::expert_cache::ExpertCache::new(&ctx, &[e.g_slice, e.u_slice, e.d_slice], n_exp_total, b);
                    }
                }
            } else if eff != Place::Cpu {
                let w = [&f.gate_exps, &f.up_exps, &f.down_exps];
                self.layers[il].exp = build_exp(&ctx, &g, w, eff, n_exp_total, None)?;
            }
            // No VRAM for the cache of a disk layer: it cannot run on the GPU without one.
            if self.layers[il].exp.as_ref().is_some_and(|e| e.is_disk() && e.cache.is_none()) {
                self.layers[il].exp = None;
            }
            self.gs.place[il] = if self.layers[il].exp.is_some() { eff } else { Place::Cpu };
        }
        let left = (0..target.len())
            .filter(|&il| matches!(target[il], Place::DiskCached(_)) && self.layers[il].exp.is_none())
            .count();
        if left > 0 {
            eprintln!("ocak: qwen4exp: no VRAM for the expert cache of {left} disk layers; they run on the CPU for now");
        }
        // Layers that are on disk for the first time: the store has to know them.
        let on_disk = |l: &GLayer| l.exp.as_ref().is_some_and(|e| e.is_disk());
        let known = |il: usize| self.disk_store.as_ref().is_some_and(|d| d.has_layer(il));
        if (0..self.layers.len()).any(|il| on_disk(&self.layers[il]) && !known(il)) {
            (self.disk_store, self.miss_stage) = (None, None);
            let (store, ms, stage_cap, max_exp) = build_disk_store(&ctx, &g, lw, &self.layers)?;
            (self.disk_store, self.miss_stage) = (Some(store), Some(ms));
            (self.miss_stage_cap, self.miss_stage_stride) = (stage_cap, max_exp);
            let mut need = self.disk_stage_need;
            for (_, w) in self.layers.iter().zip(lw).filter(|(l, _)| on_disk(l)) {
                for (m, t) in need.iter_mut().zip([&w.ffn.gate_exps, &w.ffn.up_exps, &w.ffn.down_exps]) {
                    *m = (*m).max(t.info.n_bytes);
                }
            }
            self.disk_stage_need = need;
            // One that was made for host layers can be too small; `ensure_disk_stage` makes the next one.
            if self.stage.as_ref().is_some_and(|s| s.iter().zip(need).any(|(b, n)| b.size() < n)) {
                self.stage = None;
            }
        }
        // The staging buffers hold one host layer; pure DiskCached manages `self.stage` on demand for prefill.
        let mut need = [0u64; 3];
        let mut any_gtt = false;
        for (il, l) in self.layers.iter().enumerate() {
            if !self.direct_host && l.exp.as_ref().is_some_and(|e| e.in_gtt()) {
                any_gtt = true;
                let f = &lw[il].ffn;
                for (m, t) in need.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                    *m = (*m).max(t.info.n_bytes);
                }
            }
        }
        let fits = !any_gtt
            || need.iter().all(|&n| n == 0)
            || self
                .stage
                .as_ref()
                .is_some_and(|s| s.iter().zip(need).all(|(b, n)| b.size() >= n.max(16)));
        if !fits {
            self.stage = None;
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            self.stage = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
        }
        // The second set follows the first (dropped while no layer is host-resident or some run on the CPU).
        let want2 = self.gs.room2 && any_gtt && need.iter().any(|&n| n > 0) && self.layers.iter().all(|l| l.exp.is_some());
        let fits2 = self
            .stage2
            .as_ref()
            .is_some_and(|s| s.iter().zip(need).all(|(b, n)| b.size() >= n.max(16)));
        if !want2 {
            self.stage2 = None;
        } else if !fits2 {
            self.stage2 = None;
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            self.stage2 = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
        }
        Ok(())
    }

    /// Uploads the MTP head from `mg` (see `Qwen4Exec::load_mtp`); its experts go to host-visible memory.
    fn attach_mtp(&mut self, mg: &Arc<GgufFile>) -> Result<(), EngineError> {
        let w = self
            .cpu
            .load_mtp(mg)
            .ok_or_else(|| EngineError::Unsupported("not a matching Qwen4 MTP file".into()))?;
        let ctx = Arc::clone(&self.ctx);
        let (n, hc, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, _) = self.cpu.idx_params();
        let mtp_cap = MTP_CAP0.min(self.max_ctx.max(256));
        let n_pages = mtp_cap.div_ceil(16) + 1;
        let page_words = ocak_vk::kv_page_words(n_kv, hd);
        let l = &w.layer;
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            idx,
        } = &l.mixer
        else {
            return Err(EngineError::Unsupported("MTP block is not a full-attention layer".into()));
        };
        let raw_ring = self.raw_ring_toks();
        let mtp_pooled_words = (self.pooled_bytes_for(mtp_cap) as usize).div_ceil(4);
        let mixer = GMixer::Full {
            q: upload_mat(&ctx, mg, q)?,
            k: upload_mat(&ctx, mg, k)?,
            v: upload_mat(&ctx, mg, v)?,
            o: upload_mat(&ctx, mg, o)?,
            q_norm: upload_f32(&ctx, q_norm)?,
            k_norm: upload_f32(&ctx, k_norm)?,
            kv: ctx.create_device_buffer(((n_pages * page_words) as u64 * 4).max(16)).map_err(be)?,
            idx: match idx {
                Some(w) => Some(GIdx {
                    q_proj: upload_mat(&ctx, mg, &w.q_proj)?,
                    k_proj: upload_mat(&ctx, mg, &w.k_proj)?,
                    q_norm: upload_f32(&ctx, &w.q_norm)?,
                    k_norm: upload_f32(&ctx, &w.k_norm)?,
                    raw: zeros_idx_raw(&ctx, raw_ring * idx_dim)?,
                    pooled: zeros(&ctx, mtp_pooled_words)?,
                }),
                None => None,
            },
            rba: None,
        };
        // The MTP block runs one token at a time, so its experts never take the grouped path that copies a layer
        // into the staging buffers: their size does not matter here.
        let f = &l.ffn;
        let gate = upload_experts(&ctx, mg, &f.gate_exps, true, None)?;
        let up = upload_experts(&ctx, mg, &f.up_exps, true, None)?;
        let down = upload_experts(&ctx, mg, &f.down_exps, true, None)?;
        let (g_slice, u_slice, d_slice) = (
            gate.m as u64 * gate.row_bytes,
            up.m as u64 * up.row_bytes,
            down.m as u64 * down.row_bytes,
        );
        let n_exp_total = f.router.info.ne[1] as usize;
        let slots = std::env::var("OCAK_QWEN4_MTP_CACHE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48usize);
        let cache = if slots >= 8 {
            crate::expert_cache::ExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots)
        } else {
            None
        };
        let sg = GMat {
            buf: upload_f32(&ctx, &f.gate_sh_inp)?,
            ty: WType::F32,
            k: f.gate_sh_inp.len() as u32,
            m: 1,
            row_bytes: f.gate_sh_inp.len() as u64 * 4,
        };
        let layer = GLayer {
            ple: None,
            exp: Some(GExp {
                gate: GMatMeta::from_gmat(&gate),
                up: GMatMeta::from_gmat(&up),
                down: GMatMeta::from_gmat(&down),
                backing: ExpBacking::Buffers {
                    gate: gate.buf,
                    up: up.buf,
                    down: down.buf,
                    in_gtt: true,
                },
                g_slice,
                u_slice,
                d_slice,
                cache,
            }),
            hc_attn: upload_hc(&ctx, mg, &l.hc_attn)?,
            hc_ffn: upload_hc(&ctx, mg, &l.hc_ffn)?,
            mixer,
            router: upload_mat(&ctx, mg, &f.router)?,
            gate_sh: upload_mat(&ctx, mg, &f.gate_sh)?,
            up_sh: upload_mat(&ctx, mg, &f.up_sh)?,
            down_sh: upload_mat(&ctx, mg, &f.down_sh)?,
            sg,
        };
        self.mtp = Some(GMtp {
            layer,
            cap: mtp_cap,
            eh: upload_mat(&ctx, mg, &w.eh_proj)?,
            enorm: upload_f32(&ctx, &w.enorm)?,
            hnorm: upload_f32(&ctx, &w.hnorm)?,
            head: upload_hc(&ctx, mg, &w.head)?,
            in4: zeros(&ctx, hc * 2 * n)?,
            emb: zeros(&ctx, n)?,
            hrows: zeros(&ctx, (MTP_WARM_ROWS + MTP_WAITING) * hc * n)?,
            erows: zeros(&ctx, (MTP_WARM_ROWS + MTP_WAITING) * n)?,
            amax: zeros(&ctx, 4)?,
        });
        Ok(())
    }

    /// Records one MTP block pass for the pair (residual `b.res`, embedding `emb`) at drafter slot `pos`; the block's
    /// output residual is left in `b.res` (the next chained draft's `h`).
    fn rec_mtp_block(&self, rec: &mut ocak_vk::Recorder<'_>, m: &GMtp, emb: (&Buffer, u64), pos: usize) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let l = &m.layer;
        // Compute enorm(e) once and copy to the other streams, in parallel with per-stream hnorm(h_s).
        rec.rms_norm_batch_io(emb.0, emb.1, nn, &m.enorm, 0, &m.in4, 0, nn, nn, eps, 1);
        for s in 0..streams {
            let o = (s * n) as u64;
            rec.rms_norm_batch_io(
                &b.res,
                o,
                nn,
                &m.hnorm,
                o,
                &m.in4,
                s as u64 * 2 * n as u64 + n as u64,
                nn,
                nn,
                eps,
                1,
            );
        }
        rec.barrier();
        for s in 1..streams {
            rec.copy(&m.in4, 0, &m.in4, s as u64 * 2 * n as u64, nn);
        }
        rec.barrier();
        Self::mm(rec, &m.eh, 0, m.eh.m, &m.in4, &b.res, st);
        rec.barrier();
        let rope0 = (pos as i64 + self.delta) as u32;
        self.rec_hc_mix(rec, &l.hc_attn, &b.inj_a, 1);
        self.rec_full(rec, l, pos, 1, rope0, false);
        rec.hc_combine_batch(&b.res, &b.block, &b.inj_a, nn, st, 1);
        rec.barrier();
        self.rec_hc_mix(rec, &l.hc_ffn, &b.inj_f, 1);
        self.rec_ffn_in(rec, l, 1);
        self.rec_routed(rec, l.exp.as_ref().unwrap(), 1, self.layers.len(), Some(l), None, false);
        rec.hc_combine_add_batch(&b.res, &b.sh_out, &b.moe_up, &b.inj_f, nn, st, 1);
        rec.barrier();
    }

    /// Records only the KV and indexer cache writes of the MTP block for `bt` pairs (`h_in`, `e_in`) starting at
    /// drafter slot `pos0`. Skips Q projection, attention, output projection, and the FFN/MoE block, none of which
    /// affect persistent state when warming the drafter's KV cache.
    fn rec_mtp_kv_only(&self, rec: &mut ocak_vk::Recorder<'_>, m: &GMtp, h_in: (&Buffer, u64), e_in: (&Buffer, u64), pos0: usize, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let l = &m.layer;
        let in_buf = if bt == 1 { &m.in4 } else { &b.e_tmp };
        let h_stride = st * nn;
        let in_stride = st * 2 * nn;
        if bt == 1 {
            rec.rms_norm_batch_io(e_in.0, e_in.1, nn, &m.enorm, 0, in_buf, 0, nn, nn, eps, 1);
            for s in 0..streams {
                let o = (s * n) as u64;
                rec.rms_norm_batch_io(
                    h_in.0,
                    h_in.1 + o,
                    h_stride,
                    &m.hnorm,
                    o,
                    in_buf,
                    s as u64 * 2 * n as u64 + n as u64,
                    in_stride,
                    nn,
                    eps,
                    1,
                );
            }
            rec.barrier();
            for s in 1..streams {
                rec.copy(in_buf, 0, in_buf, s as u64 * 2 * n as u64, nn);
            }
            rec.barrier();
        } else {
            for s in 0..streams {
                let o = (s * n) as u64;
                rec.rms_norm_batch_io(
                    e_in.0,
                    e_in.1,
                    nn,
                    &m.enorm,
                    0,
                    in_buf,
                    s as u64 * 2 * n as u64,
                    in_stride,
                    nn,
                    eps,
                    bt,
                );
                rec.rms_norm_batch_io(
                    h_in.0,
                    h_in.1 + o,
                    h_stride,
                    &m.hnorm,
                    o,
                    in_buf,
                    s as u64 * 2 * n as u64 + n as u64,
                    in_stride,
                    nn,
                    eps,
                    bt,
                );
            }
            rec.barrier();
        }
        Self::mm(rec, &m.eh, 0, m.eh.m, in_buf, &b.res, bt * st);
        rec.barrier();
        let rope0 = (pos0 as i64 + self.delta) as u32;
        self.rec_hc_mix(rec, &l.hc_attn, &b.inj_a, bt);
        self.rec_full_kv_only(rec, l, pos0, bt, rope0);
    }

    /// Ensures the MTP drafter's own KV/indexer buffers can hold `need` tokens (independent of main `self.cap`).
    fn ensure_mtp_cap(&mut self, need: usize) -> Result<(), EngineError> {
        let Some(cur_cap) = self.mtp.as_ref().map(|m| m.cap) else {
            return Ok(());
        };
        if need <= cur_cap {
            return Ok(());
        }
        let mut new_cap = cur_cap.max(256);
        while new_cap < need {
            new_cap = new_cap.saturating_mul(2);
        }
        let new_cap = new_cap.min(self.max_ctx.max(need));
        if new_cap > self.cap {
            self.ensure_cap(new_cap)?;
        }
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let new_pages = (new_cap.div_ceil(16) + 1) as u64;
        let pooled_bytes = self.pooled_bytes_for(new_cap);
        if let Some(m) = &mut self.mtp {
            if let GMixer::Full { kv, idx, .. } = &mut m.layer.mixer {
                regrow(&ctx, kv, new_pages * page_bytes, false)?;
                if let Some(ix) = idx {
                    // `ix.raw` is a fixed-size ring buffer (`raw_ring_toks`).
                    regrow(&ctx, &mut ix.pooled, pooled_bytes, true)?;
                }
            }
            m.cap = new_cap;
        }
        Ok(())
    }

    /// One MTP draft: greedy next-token prediction for the pair (`h`, `token`) at drafter slot `pos`. `h` is the main
    /// model's 4-stream residual, or None to chain from the previous draft's output. Any deferred 1-row gap-fill warms
    /// from `mtp_warm_rows` are folded into this submit (KV/indexer only) so they pay no extra fence wait or FFN work.
    fn mtp_draft_step(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        let max_pos = self.pending_mtp_warm.iter().map(|w| w.2).fold(pos, usize::max);
        self.ensure_mtp_cap(max_pos + 8)?;
        let ctx = Arc::clone(&self.ctx);
        let pending = std::mem::take(&mut self.pending_mtp_warm);
        let pending_embs: Vec<Vec<f32>> = pending.iter().map(|w| self.cpu.embed_row(w.1)).collect();
        let emb = self.cpu.embed_row(token);
        let m = self.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("no MTP head".into()))?;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        for ((wh, _, wpos), wemb) in pending.iter().zip(&pending_embs) {
            rec.update(&self.b.res, 0, bytemuck::cast_slice(wh));
            rec.update(&m.emb, 0, bytemuck::cast_slice(wemb));
            rec.barrier();
            self.rec_mtp_kv_only(&mut rec, m, (&self.b.res, 0), (&m.emb, 0), *wpos, 1);
        }
        rec.update(&m.emb, 0, bytemuck::cast_slice(&emb));
        if let Some(h) = h {
            rec.update(&self.b.res, 0, bytemuck::cast_slice(h));
        }
        rec.barrier();
        self.rec_mtp_block(&mut rec, m, (&m.emb, 0), pos);
        self.rec_hc_mix(&mut rec, &m.head, &self.b.inj_a, 1);
        let o = &self.output;
        let look = self.mtp_window.pick(token, h.is_some(), o.m);
        for (at, rows, out) in look.pieces() {
            rec.qmv(
                o.ty,
                &o.buf,
                at as u64 * o.row_bytes,
                &self.b.mixed,
                0,
                &self.b.logits,
                out as u64,
                o.k,
                rows,
            );
        }
        rec.barrier();
        rec.argmax(&self.b.logits, 0, &m.amax, look.rows());
        rec.barrier();
        let mut out = [0u32; 1];
        rec.finish_and_read(&mut [(&m.amax, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(look.token(out[0]))
    }

    /// Feeds pairs (`hs[i]`, `tokens[i]`) to the drafter at slots `pos0 + i` (KV only, no prediction), one submit.
    /// Single-row gap-fills during decode are deferred and folded into the next `mtp_draft_step` submit.
    fn mtp_warm_rows(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hw = n * streams;
        let cnt = hs.len().min(tokens.len()).min(MTP_WARM_ROWS);
        if cnt == 0 {
            return Ok(0);
        }
        if self.mtp.is_none() {
            return Err(EngineError::Unsupported("no MTP head".into()));
        }
        if cnt == 1 && self.pending_mtp_warm.len() < MTP_WAITING {
            if hs[0].len() != hw {
                return Ok(0);
            }
            self.ensure_mtp_cap(pos0 + 8)?;
            self.pending_mtp_warm.push((hs[0].clone(), tokens[0], pos0));
            return Ok(1);
        }
        // Pairs that wait for the slots just before these go first; others are of an earlier reply.
        let mut waiting = std::mem::take(&mut self.pending_mtp_warm);
        if waiting.iter().rev().zip(1..).any(|(w, back)| w.2 + back != pos0) {
            waiting.clear();
        }
        let first = waiting.first().map_or(pos0, |w| w.2);
        self.ensure_mtp_cap(pos0 + MTP_WARM_ROWS + 8)?;
        let ctx = Arc::clone(&self.ctx);
        let m = self.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("no MTP head".into()))?;
        let rows = waiting.len() + cnt;
        let mut h_all = Vec::with_capacity(rows * hw);
        let mut e_all = Vec::with_capacity(rows * n);
        for (h, &token) in waiting.iter().map(|w| (&w.0, &w.1)).chain(hs.iter().zip(tokens).take(cnt)) {
            if h.len() != hw {
                return Ok(0);
            }
            h_all.extend_from_slice(h);
            e_all.extend(self.cpu.embed_row(token));
        }
        ctx.upload(&m.hrows, 0, bytemuck::cast_slice(&h_all)).map_err(be)?;
        ctx.upload(&m.erows, 0, bytemuck::cast_slice(&e_all)).map_err(be)?;
        let t0 = std::time::Instant::now();
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        let max_bt = ((self.b.e_tmp.size() as usize / 4) / (streams * 2 * n)).max(1);
        let mut off = 0usize;
        while off < rows {
            let bt = (rows - off).min(max_bt);
            self.rec_mtp_kv_only(
                &mut rec,
                m,
                (&m.hrows, (off * hw) as u64),
                (&m.erows, (off * n) as u64),
                first + off,
                bt as u32,
            );
            off += bt;
        }
        rec.finish_and_wait().map_err(be)?;
        if std::env::var_os("OCAK_QWEN4_PROF").is_some() {
            eprintln!("ocak: mtp warm {rows} rows in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(cnt)
    }

    fn swap_dn_states(&mut self) {
        if let Some(v) = self.ver.as_mut().filter(|v| v.dblbuf) {
            let mut li = 0;
            for l in &mut self.layers {
                if let GMixer::Linear { ssm_state, .. } = &mut l.mixer {
                    std::mem::swap(ssm_state, &mut v.snaps[li].1);
                    li += 1;
                }
            }
        }
    }

    /// Allocates the speculative-verify state (rollback snapshots, per-row logits) for up to `cap` drafted tokens.
    fn ensure_ver(&mut self, cap: usize) -> Result<(), EngineError> {
        if self.ver.as_ref().is_some_and(|v| v.cap >= cap) {
            return Ok(());
        }
        self.ver = None;
        let ctx = &self.ctx;
        let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
        let (kh, vh, sd, _) = self.cpu.ssm_dims();
        // Other widths keep one snapshot per token (`merge_ba` in `rec_linear`).
        let dblbuf = dn_dblbuf_enabled() && sd.is_multiple_of(32);
        let conv_ch = (2 * kh * sd + vh * sd) as u64;
        let max_bt = cap as u64 + 1;
        let mut snaps = Vec::new();
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                let ssm_bytes = if dblbuf { ssm_state.size() } else { ssm_state.size() * cap as u64 };
                let rq = if dblbuf { mk(max_bt * conv_ch * 4)? } else { mk(16)? };
                let rab = if dblbuf { mk(max_bt * (2 * vh as u64) * 4)? } else { mk(16)? };
                snaps.push((mk(conv_state.size() * cap as u64)?, mk(ssm_bytes)?, rq, rab));
            }
        }
        self.ver = Some(Ver {
            snaps,
            ple_snap: mk(self.b.ple_hist.size())?,
            vlogits: mk((cap as u64 + 1) * self.n_vocab as u64 * 4)?,
            vargmax: mk((cap as u64 + 1) * 4)?,
            cap,
            dblbuf,
        });
        Ok(())
    }

    /// Runs a verify chunk (2..=4 tokens); false when verification is unavailable.
    fn verify(&mut self, tokens: &[u32], pos0: usize, logits: bool) -> Result<bool, EngineError> {
        self.verify_from(tokens, None, pos0, logits)
    }

    /// `rows` as for `run_from`.
    fn verify_from(&mut self, tokens: &[u32], rows: Option<&[f32]>, pos0: usize, logits: bool) -> Result<bool, EngineError> {
        if !self.can_verify(tokens.len()) {
            return Ok(false);
        }
        let inputs = self.text_inputs(tokens, rows, pos0)?;
        self.vbt = tokens.len();
        self.verify_pos0 = pos0;
        self.vlogits_out = logits;
        let r = self.run_inputs(&inputs, pos0, true);
        self.vbt = 0;
        r.map(|_| true)
    }

    /// Between two chunks of a prompt, the next one ending at `next`: copies the linear state after token `at` if the plan
    /// asks for it and the computer has the RAM.
    fn snap_between(&mut self, at: usize, next: usize) -> Result<(), EngineError> {
        let Some(pinned) = self.snap_plan.as_mut().and_then(|p| p.wants(at, next)) else {
            return Ok(());
        };
        let bytes: u64 = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
                GMixer::Full { .. } => 0,
            })
            .sum::<u64>()
            + self.b.ple_hist.size()
            + at as u64 * 4;
        if !crate::gpu_mem::host_has_room(bytes) {
            eprintln!("ocak: no state kept at token {at}: little free RAM");
            return Ok(());
        }
        if let Some(mut state) = self.export_linear_state()? {
            state.shrink_to_fit();
            self.snaps.push((at, pinned, state));
        }
        Ok(())
    }

    /// The logits rows (moved out) and the residual rows of the last verify.
    fn verify_rows(&mut self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let hw = self.vout.2.len() / self.vout.1.len().max(1);
        (
            std::mem::take(&mut self.vout.0),
            self.vout.2.chunks(hw.max(1)).map(<[f32]>::to_vec).collect(),
        )
    }

    /// Matmul of `bt` token rows: matvec for a single token (bit-identical to the decode path), tiled matmul otherwise.
    #[allow(clippy::too_many_arguments)]
    fn mm(rec: &mut ocak_vk::Recorder<'_>, m: &GMat, w_off: u64, rows: u32, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows);
        } else {
            rec.qmm(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows, bt);
        }
    }

    /// Hyper-connection mixer on the GPU for `bt` tokens: `res` -> `mixed` (and the inject values into `inj`).
    fn rec_hc_mix(&self, rec: &mut ocak_vk::Recorder<'_>, hc: &GHc, inj: &Buffer, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        rec.rms_norm_groups_quant_io(&b.res, 0, st * nn, &hc.norm, 0, &b.xn, 0, st * nn, nn, eps, bt, st);
        rec.barrier();
        Self::mm(rec, &hc.down, 0, hc.down.m, &b.xn, &b.li, bt);
        rec.barrier();
        let n_inj = if hc.inject { st } else { 0 };
        rec.hc_lo_batch(&b.li, &b.lo, inj, hc.down.m - n_inj, n_inj, 1.0 / streams as f32, bt);
        rec.barrier();
        Self::mm(rec, &hc.up, 0, hc.up.m, &b.lo, &b.gate, bt);
        rec.barrier();
        rec.hc_gate_mix_quant(&b.xn, &b.gate, &b.mixed, nn, st, bt);
        rec.barrier();
    }

    /// PLE layer on the GPU for `bt` tokens (their embeddings are in `b.ple_e`): updates `res` and the conv history.
    fn rec_ple(&self, rec: &mut ocak_vk::Recorder<'_>, p: &GPle, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        if let (Some(v), true) = (&self.ver, self.vbt >= 2) {
            rec.copy_buf_region(&b.ple_hist, 0, &v.ple_snap, 0, (hl * ch) as u64 * 4);
        }
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_conv(&b.ple_hist, &b.ple_nrm, &p.conv, &b.ple_g, &b.res, ch, kern, dil, bt);
        rec.barrier();
        // New history = last `hl` rows of [history; chunk].
        let rb = ch as u64 * 4;
        if bt >= hl {
            rec.copy_buf_region(&b.ple_nrm, (bt - hl) as u64 * rb, &b.ple_hist, 0, hl as u64 * rb);
        } else {
            let keep = (hl - bt) as u64 * rb;
            rec.copy_buf_region(&b.ple_hist, bt as u64 * rb, &b.ple_tmp, 0, keep);
            rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
            rec.copy_buf_region(&b.ple_nrm, 0, &b.ple_hist, keep, bt as u64 * rb);
        }
        rec.barrier();
    }

    fn rec_linear(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32, snap: Option<&(Buffer, Buffer, Buffer, Buffer)>) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            conv_state,
            ssm_state,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let vhu = vh as u32;
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let b = &self.b;
        let merge_ba = bt < 16 && sd.is_multiple_of(32);
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        if merge_ba {
            Self::mm(rec, ba, 0, 2 * vhu, &b.mixed, &b.beta, bt);
        } else {
            Self::mm(rec, ba, 0, vhu, &b.mixed, &b.beta, bt);
            Self::mm(rec, ba, ba.rows_off(vhu), vhu, &b.mixed, &b.alpha, bt);
        }
        rec.barrier();
        let n_snap = bt.saturating_sub(1);
        let snap = snap.filter(|_| (2..=9).contains(&bt));
        match snap {
            Some((cs, _, _, _)) => rec.ssm_conv_silu_batch_snap(
                &b.qkv_raw,
                conv_w,
                conv_state,
                &b.qkv_conv,
                conv_ch,
                k_conv as u32,
                bt,
                Some((cs, n_snap)),
            ),
            None => rec.ssm_conv_silu_batch(&b.qkv_raw, conv_w, conv_state, &b.qkv_conv, conv_ch, k_conv as u32, bt),
        }
        rec.barrier();
        let dblbuf = self.ver.as_ref().is_some_and(|v| v.dblbuf) && snap.is_some() && merge_ba;
        let dn_snap = if dblbuf {
            snap.map(|(_, ss, _, _)| (ss, u32::MAX))
        } else {
            snap.map(|(_, ss, _, _)| (ss, n_snap))
        };
        let ab_stride = if merge_ba { 2 * vhu } else { 0 };
        rec.deltanet_step_batch_ext(
            &b.qkv_conv,
            &b.alpha,
            &b.beta,
            dt_bias,
            a,
            ssm_state,
            &b.dn_out,
            kh as u32,
            vhu,
            sd as u32,
            eps,
            bt,
            dn_snap,
            ab_stride,
        );
        if dblbuf {
            if let Some((_, _, rq, rab)) = snap {
                // Save compact inputs (~130 KiB/layer) alongside deltanet_step so partial rejects can replay from ssm_bak.
                rec.copy_buf_region(&b.qkv_conv, 0, rq, 0, (bt * conv_ch) as u64 * 4);
                if merge_ba {
                    rec.copy_buf_region(&b.beta, 0, rab, 0, (bt * 2 * vhu) as u64 * 4);
                } else {
                    rec.copy_buf_region(&b.beta, 0, rab, 0, (bt * vhu) as u64 * 4);
                    rec.copy_buf_region(&b.alpha, 0, rab, (bt * vhu) as u64 * 4, (bt * vhu) as u64 * 4);
                }
            }
        }
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vhu, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    /// Records only the KV and indexer key writes of a full-attention layer (used for MTP prompt warmup and
    /// 1-row gap-fills, where the layer's attention output and FFN are discarded).
    fn rec_full_kv_only(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, pos0: usize, bt: u32, rope0: u32) {
        let GMixer::Full { k, v, k_norm, kv, idx, .. } = &l.mixer else {
            unreachable!()
        };
        let (_, _, _, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nkv, hdu) = (n_kv as u32, hd as u32);
        let (_, idim, _, kpool) = self.cpu.idx_params();
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        if let Some(ix) = idx {
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
        }
        rec.barrier();
        let raw_ring = self.raw_ring_toks();
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        if let Some(ix) = idx {
            Self::rec_write_idx_raw(rec, &b.idx_k, 0, &ix.raw, pos0, bt as usize, idim, raw_ring);
        }
        rec.barrier();
        if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, 0, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, 0, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        if let Some(ix) = idx {
            let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
            if b_hi > b_lo {
                let secs = self.cpu.rope_sections().map(|v| v as u32);
                rec.idx_pool_ext(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    b_lo as u32,
                    (b_hi - b_lo) as u32,
                    kpool as u32,
                    idim as u32,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                    raw_ring as u32,
                    self.pooled_f16,
                );
            }
        }
        rec.barrier();
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_full(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, pos0: usize, bt: u32, rope0: u32, mrope: bool) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            kv,
            idx,
            rba,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        let secs = self.cpu.rope_sections().map(|v| v as u32);
        if mrope {
            rec.rope_imrope_batch(&b.q, 0, &b.k, 0, &b.rope_pos, nh, nkv, hdu, n_rot as u32, secs, false, base, bt);
        } else if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, nh, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, nh, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        rec.barrier();
        // Indexer: keep the raw/pooled key caches current; past ~2050 tokens also pick the blocks to attend.
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let top_pool = (itop / kpool.max(1)) as u32;
        let sparse =
            idx.is_some() && pos0 + bt as usize > top_pool as usize * kpool + kpool - 1 && std::env::var("OCAK_QWEN4_DENSE").is_err();
        let raw_ring = self.raw_ring_toks();
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            Self::rec_write_idx_raw(rec, &b.idx_k, 0, &ix.raw, pos0, bt as usize, idim, raw_ring);
            if sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            if sparse {
                // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                if mrope {
                    rec.rope_imrope_batch(
                        &b.idx_q,
                        0,
                        &b.idx_k,
                        0,
                        &b.rope_pos,
                        ihu,
                        1,
                        idu,
                        n_rot as u32,
                        secs,
                        false,
                        base,
                        bt,
                    );
                } else if bt == 1 {
                    rec.rope(&b.idx_q, 0, &b.idx_k, 0, ihu, 1, idu, n_rot as u32, rope0, base, 1);
                } else {
                    rec.rope_ext_batch(
                        &b.idx_q,
                        0,
                        &b.idx_k,
                        0,
                        &b.factors,
                        false,
                        ihu,
                        1,
                        idu,
                        n_rot as u32,
                        rope0,
                        base,
                        1,
                        bt,
                    );
                }
            }
            let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
            if b_hi > b_lo {
                rec.idx_pool_ext(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    b_lo as u32,
                    (b_hi - b_lo) as u32,
                    kp,
                    idu,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                    raw_ring as u32,
                    self.pooled_f16,
                );
            }
            rec.barrier();
            if sparse {
                let stride = (self.cap / kpool + 8) as u32;
                let wscale = 1.0 / (idim as f32).sqrt();
                rec.idx_topk_ext(
                    &b.idx_q,
                    &ix.pooled,
                    &b.idx_score,
                    &b.idx_ids,
                    &b.idx_cnt,
                    pos0 as u32,
                    kp,
                    top_pool,
                    ihu,
                    idu,
                    stride,
                    wscale,
                    bt,
                    self.pooled_f16,
                );
                rec.barrier();
            }
        }
        if sparse {
            let scale = 1.0 / (hd as f32).sqrt();
            if let Some(bank) = rba
                .as_ref()
                .filter(|_| bt as usize <= self.rba_cfg.max_batch_for(top_pool as usize))
            {
                let dirty_lo = (pos0 >> 4) as u32;
                let dirty_hi = ((pos0 + bt as usize - 1) >> 4) as u32;
                rec.rba_resolve(
                    &b.idx_ids,
                    &b.idx_cnt,
                    &bank.pt_vram,
                    &bank.state,
                    &b.rba_misses,
                    pos0 as u32,
                    bt,
                    kpool as u32,
                    top_pool,
                    bank.n_slots,
                    bank.cap_pages,
                    dirty_lo,
                    dirty_hi,
                );
                rec.barrier();
                let max_copies = (bt * top_pool + bt + (dirty_hi - dirty_lo + 1)).min(bank.n_slots);
                rec.rba_admit(&b.rba_misses, kv, &bank.bank, bank.page_vec4, max_copies);
                rec.barrier();
                rec.attn_sparse(
                    &b.q,
                    &bank.bank,
                    0,
                    &bank.pt_vram,
                    &b.idx_ids,
                    &b.idx_cnt,
                    &b.attn,
                    nh,
                    nkv,
                    hdu,
                    pos0 as u32,
                    kpool as u32,
                    top_pool,
                    scale,
                    bt,
                );
            } else if let Some(bank) = rba.as_ref().filter(|_| self.rba_cfg.prefill_slice > 0) {
                // Sub-sliced RBA prefill: invalidate any stale slots in this chunk's written range, then
                // step through `prefill_slice`-token slices via `rba_resolve_at` + `rba_admit` +
                // `attn_sparse_rba_from` (transparently reading any rare overflow page from `kv_cold`).
                // Cuts prefill PCIe traffic ~10x and leaves `bank` pre-warmed for decode token 0!
                rec.rba_invalidate(&bank.pt_vram, &bank.state, (pos0 >> 4) as u32, bank.n_slots, bank.cap_pages);
                rec.barrier();
                let slice = self.rba_cfg.prefill_slice as u32;
                let mut sub = 0u32;
                while sub < bt {
                    let len = slice.min(bt - sub);
                    rec.rba_resolve_at(
                        &b.idx_ids,
                        &b.idx_cnt,
                        &bank.pt_vram,
                        &bank.state,
                        &b.rba_misses,
                        pos0 as u32 + sub,
                        sub,
                        len,
                        kpool as u32,
                        top_pool,
                        bank.n_slots,
                        bank.cap_pages,
                        1,
                        0,
                    );
                    rec.barrier();
                    rec.rba_admit(&b.rba_misses, kv, &bank.bank, bank.page_vec4, bank.n_slots);
                    rec.barrier();
                    rec.attn_sparse_rba_from(
                        &b.q,
                        &bank.bank,
                        kv,
                        0,
                        &bank.pt_vram,
                        &b.idx_ids,
                        &b.idx_cnt,
                        &b.attn,
                        sub,
                        nh,
                        nkv,
                        hdu,
                        pos0 as u32 + sub,
                        kpool as u32,
                        top_pool,
                        scale,
                        len,
                        bt <= 4,
                    );
                    rec.barrier();
                    sub += len;
                }
            } else {
                rec.attn_sparse(
                    &b.q,
                    kv,
                    0,
                    &b.pt,
                    &b.idx_ids,
                    &b.idx_cnt,
                    &b.attn,
                    nh,
                    nkv,
                    hdu,
                    pos0 as u32,
                    kpool as u32,
                    top_pool,
                    scale,
                    bt,
                );
            }
        } else if bt >= 16 {
            rec.attention_prefill(&b.q, 0, kv, 0, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
        } else {
            // Small batches (MTP speculative verify).
            rec.attention_tokens(&b.q, 0, kv, 0, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
        }
        rec.barrier();
        rec.mul_sigmoid(&b.attn, &b.g, bt * nh * hdu);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    /// Fetches `total` resolved `(logical_page, bank_slot)` entries listed in `bufs.misses` from
    /// `store` (active_tail -> in_flight -> L2 RAM -> parallel L3 NVMe) into `bufs.stage` and admits
    /// them into `bank.bank` via `rba_admit_staged` (chunked if `total > bufs.stage_pages`).
    fn admit_nvme_misses<'a>(
        ctx: &'a Arc<VkContext>,
        mut rec: ocak_vk::Recorder<'a>,
        store: &mut crate::rba_nvme::RbaNvmeStore,
        bufs: &mut RbaNvmeBufs,
        bank: &crate::rba_kv::RbaGpuBank,
        fi: usize,
        total: usize,
    ) -> Result<ocak_vk::Recorder<'a>, EngineError> {
        if total == 0 {
            return Ok(rec);
        }
        bufs.miss_pages.clear();
        for j in 0..total {
            bufs.miss_pages.push(bufs.misses.word((1 + 2 * j) * 4));
        }
        let disk_stride = store.disk_stride();
        let stride_vec4 = (disk_stride / 16) as u32;
        let cap = bufs.stage_pages.max(1);
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(cap);
            store.fetch_misses_to_stage(fi, &bufs.miss_pages[off..off + chunk], bufs.stage.bytes_mut())?;
            rec.rba_admit_staged(
                &bufs.misses.buf,
                &bufs.stage.buf,
                &bank.bank,
                bank.page_vec4,
                stride_vec4,
                off as u32,
                chunk as u32,
            );
            off += chunk;
            if off < total {
                // Flush before reusing `bufs.stage` for the remaining misses.
                rec.finish_and_wait().map_err(be)?;
                rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(defer_barriers());
            }
        }
        rec.barrier();
        Ok(rec)
    }

    /// Phase 2 NVMe cold KV path for a full-attention layer (`il`, full-layer index `fi`).
    /// Keeps VRAM KV fixed in `bank.bank` and host RAM bounded in `RbaNvmeStore` (0 MiB `kv_cold` GTT)
    /// while remaining 100% bit-exact with direct VRAM `attn_sparse` across dense chunk 0, sparse
    /// prefill (adaptive sub-slicing on overflow), single-token decode, and `bt = 2..4` verify.
    #[allow(clippy::too_many_arguments)]
    fn run_full_nvme<'a>(
        &mut self,
        ctx: &'a Arc<VkContext>,
        mut rec: ocak_vk::Recorder<'a>,
        il: usize,
        fi: usize,
        pos0: usize,
        bt: u32,
        rope0: u32,
        mrope: bool,
    ) -> Result<ocak_vk::Recorder<'a>, EngineError> {
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let secs = self.cpu.rope_sections().map(|v| v as u32);
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        let top_pool = (itop / kpool.max(1)) as u32;
        let has_idx = matches!(self.layers[il].mixer, GMixer::Full { idx: Some(_), .. });
        let sparse = has_idx && pos0 + bt as usize > top_pool as usize * kpool + kpool - 1 && std::env::var("OCAK_QWEN4_DENSE").is_err();
        let raw_ring = self.raw_ring_toks();
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) * 4;
        let p_lo = (pos0 >> 4) as u32;
        let p_hi = ((pos0 + bt as usize - 1) >> 4) as u32;
        let n_dirty = (p_hi - p_lo + 1) as usize;
        let last_partial = ((pos0 + bt as usize) & 15) != 0;
        let pos_rel = (pos0 & 15) as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let use_tail = bt <= 4;
        let tail_off = fi * 2 * page_bytes;

        // If `pos0` lands mid-page, pre-populate slot 0 of the `kv_write` staging buffer with the
        // existing partial page so `kv_write` preserves tokens `0 .. (pos0 & 15)`.
        if !use_tail && pos_rel != 0 {
            // Ensure no earlier layer's `rba_admit_staged` in `rec` is still reading `stage`.
            rec.finish_and_wait().map_err(be)?;
            rec = ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(defer_barriers());
        }
        if !sparse && self.rba_nvme_dense_synced.get(fi).copied().unwrap_or(0) < p_lo {
            // Restore earlier dense pages `0..p_lo` into `bank.bank` (e.g. after `load_sequence` or migration).
            rec.finish_and_wait().map_err(be)?;
            let store = self.rba_nvme.as_mut().expect("rba_nvme");
            let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                unreachable!()
            };
            let mut tmp = vec![0u8; page_bytes];
            for pg in 0..p_lo {
                store.read_page_into(fi, pg, &mut tmp)?;
                ctx.upload(&bank.bank, pg as u64 * page_bytes as u64, &tmp).map_err(be)?;
            }
            if let Some(s) = self.rba_nvme_dense_synced.get_mut(fi) {
                *s = p_lo;
            }
            rec = ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(defer_barriers());
        }
        if pos_rel != 0 {
            let store = self.rba_nvme.as_mut().expect("rba_nvme");
            let bufs = self.rba_nvme_bufs.as_mut().expect("rba_nvme_bufs");
            if use_tail {
                store.read_page_into(fi, p_lo, &mut bufs.tail.bytes_mut()[tail_off..tail_off + page_bytes])?;
            } else {
                store.read_page_into(fi, p_lo, &mut bufs.stage.bytes_mut()[..page_bytes])?;
            }
        }

        // Phase A: Q/K/V projections, norms, RoPE, staged `kv_write`, and indexer projections/pooling/top-k.
        {
            let GMixer::Full {
                q,
                k,
                v,
                q_norm,
                k_norm,
                idx,
                rba,
                ..
            } = &self.layers[il].mixer
            else {
                unreachable!()
            };
            let bank = rba.as_ref().expect("RBA bank required in NVMe mode");
            let b = &self.b;
            let bufs = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs");

            Self::mm(&mut rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
            Self::mm(&mut rec, k, 0, k.m, &b.mixed, &b.k, bt);
            Self::mm(&mut rec, v, 0, v.m, &b.mixed, &b.v, bt);
            rec.barrier();
            rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
            rec.barrier();
            rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
            rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
            rec.barrier();
            if mrope {
                rec.rope_imrope_batch(&b.q, 0, &b.k, 0, &b.rope_pos, nh, nkv, hdu, n_rot as u32, secs, false, base, bt);
            } else if bt == 1 {
                rec.rope(&b.q, 0, &b.k, 0, nh, nkv, hdu, n_rot as u32, rope0, base, 1);
            } else {
                rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, nh, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
            }
            rec.barrier();

            let (write_buf, write_word_off, write_byte_off) = if use_tail {
                (&bufs.tail.buf, (tail_off / 4) as u64, tail_off as u64)
            } else {
                (&bufs.stage.buf, 0u64, 0u64)
            };
            if bt == 1 {
                rec.kv_write(&b.k, 0, &b.v, 0, write_buf, write_word_off, &b.pt, 0, pos_rel, nkv * hdu, hdu);
            } else {
                rec.kv_write_batch(&b.k, 0, &b.v, 0, write_buf, write_word_off, &b.pt, 0, pos_rel, nkv * hdu, hdu, bt);
            }
            rec.barrier();

            if !sparse {
                // Dense mode (`pos0 + bt <= 2051` -> `<= 129` pages): mirror into `bank.bank` at identity pages
                // and run full VRAM dense attention immediately.
                rec.copy_buf_region(
                    write_buf,
                    write_byte_off,
                    &bank.bank,
                    p_lo as u64 * page_bytes as u64,
                    (n_dirty * page_bytes) as u64,
                );
                rec.barrier();
            }

            if let Some(ix) = idx {
                let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
                Self::mm(&mut rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
                if sparse {
                    Self::mm(&mut rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
                }
                rec.barrier();
                Self::rec_write_idx_raw(&mut rec, &b.idx_k, 0, &ix.raw, pos0, bt as usize, idim, raw_ring);
                if sparse {
                    rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
                }
                rec.barrier();
                if sparse {
                    if mrope {
                        rec.rope_imrope_batch(
                            &b.idx_q,
                            0,
                            &b.idx_k,
                            0,
                            &b.rope_pos,
                            ihu,
                            1,
                            idu,
                            n_rot as u32,
                            secs,
                            false,
                            base,
                            bt,
                        );
                    } else if bt == 1 {
                        rec.rope(&b.idx_q, 0, &b.idx_k, 0, ihu, 1, idu, n_rot as u32, rope0, base, 1);
                    } else {
                        rec.rope_ext_batch(
                            &b.idx_q,
                            0,
                            &b.idx_k,
                            0,
                            &b.factors,
                            false,
                            ihu,
                            1,
                            idu,
                            n_rot as u32,
                            rope0,
                            base,
                            1,
                            bt,
                        );
                    }
                }
                let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
                if b_hi > b_lo {
                    rec.idx_pool_ext(
                        &ix.raw,
                        &ix.k_norm,
                        &ix.pooled,
                        &b.pos3_all,
                        b_lo as u32,
                        (b_hi - b_lo) as u32,
                        kp,
                        idu,
                        n_rot as u32,
                        base,
                        eps,
                        [secs[0], secs[1], secs[2]],
                        raw_ring as u32,
                        self.pooled_f16,
                    );
                }
                rec.barrier();
                if sparse {
                    let stride = (self.cap / kpool + 8) as u32;
                    let wscale = 1.0 / (idim as f32).sqrt();
                    rec.idx_topk_ext(
                        &b.idx_q,
                        &ix.pooled,
                        &b.idx_score,
                        &b.idx_ids,
                        &b.idx_cnt,
                        pos0 as u32,
                        kp,
                        top_pool,
                        ihu,
                        idu,
                        stride,
                        wscale,
                        bt,
                        self.pooled_f16,
                    );
                    rec.barrier();
                }
            }

            if !sparse {
                let GMixer::Full { o, .. } = &self.layers[il].mixer else {
                    unreachable!()
                };
                if bt >= 16 {
                    rec.attention_prefill(&b.q, 0, &bank.bank, 0, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
                } else {
                    rec.attention_tokens(&b.q, 0, &bank.bank, 0, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
                }
                rec.barrier();
                rec.mul_sigmoid(&b.attn, &b.g, bt * nh * hdu);
                rec.barrier();
                Self::mm(&mut rec, o, 0, o.m, &b.attn, &b.block, bt);
                rec.barrier();
            } else if use_tail {
                let max_bt = self.rba_cfg.max_batch_for(top_pool as usize).max(1) as u32;
                rec.rba_resolve_checked(
                    &b.idx_ids,
                    &b.idx_cnt,
                    &bank.pt_vram,
                    &bank.state,
                    &bufs.misses.buf,
                    pos0 as u32,
                    0,
                    bt,
                    kpool as u32,
                    top_pool,
                    bank.n_slots,
                    bank.cap_pages,
                    p_lo,
                    p_hi,
                    u32::from(bt > max_bt),
                );
            } else {
                // Sparse prefill: invalidate any bank slots in this chunk's written range before sub-slicing.
                rec.rba_invalidate(&bank.pt_vram, &bank.state, p_lo, bank.n_slots, bank.cap_pages);
            }
        }

        // Synchronize once to read written KV pages (and `misses[0]` for decode/verify).
        rec.finish_and_wait().map_err(be)?;

        // Ingest newly written KV pages into `RbaNvmeStore`.
        {
            let store = self.rba_nvme.as_mut().expect("rba_nvme");
            let bufs = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs");
            if use_tail {
                store.ingest_decode_pages(fi, p_lo, &bufs.tail.bytes()[tail_off..], n_dirty, page_bytes, last_partial)?;
            } else {
                store.ingest_prefill_chunk(fi, p_lo, bufs.stage.bytes(), n_dirty, page_bytes, last_partial)?;
            }
        }

        rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());

        if !sparse {
            if let Some(s) = self.rba_nvme_dense_synced.get_mut(fi) {
                *s = (*s).max(p_hi + 1);
            }
            // Dense path wrote identity pages directly into `bank.bank`, so reset `pt_vram` when entering sparse.
            self.mark_rba_inval(0);
            return Ok(rec);
        }

        // Sparse path remaps `bank.bank` slots via LRFU, overwriting identity dense pages `0..129`.
        if let Some(s) = self.rba_nvme_dense_synced.get_mut(fi) {
            *s = 0;
        }

        // Phase B (sparse): resolve/admit misses from L2 RAM + L3 NVMe into `bank.bank`, then pure-VRAM `attn_sparse`.
        let max_bt = self.rba_cfg.max_batch_for(top_pool as usize).max(1) as u32;
        if use_tail {
            let raw_total = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs").misses.word(0);
            if raw_total != u32::MAX {
                let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                    unreachable!()
                };
                let store = self.rba_nvme.as_mut().expect("rba_nvme");
                let bufs = self.rba_nvme_bufs.as_mut().expect("rba_nvme_bufs");
                rec = Self::admit_nvme_misses(ctx, rec, store, bufs, bank, fi, raw_total as usize)?;
                rec.attn_sparse_slice(
                    &self.b.q,
                    &bank.bank,
                    0,
                    &bank.pt_vram,
                    &self.b.idx_ids,
                    &self.b.idx_cnt,
                    &self.b.attn,
                    0,
                    nh,
                    nkv,
                    hdu,
                    pos0 as u32,
                    kpool as u32,
                    top_pool,
                    scale,
                    bt,
                    true,
                );
            } else {
                // Rare `bt = 3..4` verify overflow: `pt_vram`/`state` untouched; invalidate dirty pages and split.
                {
                    let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                        unreachable!()
                    };
                    rec.rba_invalidate(&bank.pt_vram, &bank.state, p_lo, bank.n_slots, bank.cap_pages);
                    rec.barrier();
                }
                let mut sub = 0u32;
                let mut cur_slice = (bt / 2).max(max_bt);
                while sub < bt {
                    let mut len = cur_slice.min(bt - sub);
                    loop {
                        {
                            let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                                unreachable!()
                            };
                            let bufs = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs");
                            rec.rba_resolve_checked(
                                &self.b.idx_ids,
                                &self.b.idx_cnt,
                                &bank.pt_vram,
                                &bank.state,
                                &bufs.misses.buf,
                                pos0 as u32 + sub,
                                sub,
                                len,
                                kpool as u32,
                                top_pool,
                                bank.n_slots,
                                bank.cap_pages,
                                1,
                                0,
                                u32::from(len > max_bt),
                            );
                        }
                        rec.finish_and_wait().map_err(be)?;
                        let total = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs").misses.word(0);
                        rec = ctx.try_begin().map_err(be)?;
                        rec.set_defer_barriers(defer_barriers());
                        if total == u32::MAX && len > max_bt {
                            len = (len / 2).max(max_bt);
                            cur_slice = len;
                            continue;
                        }
                        let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                            unreachable!()
                        };
                        let store = self.rba_nvme.as_mut().expect("rba_nvme");
                        let bufs = self.rba_nvme_bufs.as_mut().expect("rba_nvme_bufs");
                        rec = Self::admit_nvme_misses(ctx, rec, store, bufs, bank, fi, total as usize)?;
                        rec.attn_sparse_slice(
                            &self.b.q,
                            &bank.bank,
                            0,
                            &bank.pt_vram,
                            &self.b.idx_ids,
                            &self.b.idx_cnt,
                            &self.b.attn,
                            sub,
                            nh,
                            nkv,
                            hdu,
                            pos0 as u32 + sub,
                            kpool as u32,
                            top_pool,
                            scale,
                            len,
                            true,
                        );
                        rec.barrier();
                        break;
                    }
                    sub += len;
                }
            }
        } else {
            // Sparse prefill (`bt > 4`): staged-overflow 64-token slicing (`overflow_mode = 2`)
            // admits up to `n_untouched` misses into VRAM and serves any remaining misses of the
            // slice from `overflow_stage` (`0x80000000 | k`), clearing the temporary `pt_vram` tags
            // immediately after `attn_sparse_rba_from`. AIMD halving still protects against extreme
            // slices exceeding `RBA_MAX_MISSES` (1536 unique misses).
            let init_slice = (self.rba_cfg.prefill_slice as u32).max(max_bt);
            let mut cur_slice = self
                .rba_nvme_slice
                .get(fi)
                .copied()
                .filter(|&s| s >= max_bt && s <= init_slice)
                .unwrap_or(init_slice);
            let mut clean_streak = 0u32;
            let mut probe_after = 4u32;
            let mut probing = false;
            let mut sub = 0u32;
            while sub < bt {
                let mut len = cur_slice.min(bt - sub);
                let mut overflowed = false;
                loop {
                    {
                        let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                            unreachable!()
                        };
                        let bufs = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs");
                        rec.rba_resolve_checked(
                            &self.b.idx_ids,
                            &self.b.idx_cnt,
                            &bank.pt_vram,
                            &bank.state,
                            &bufs.misses.buf,
                            pos0 as u32 + sub,
                            sub,
                            len,
                            kpool as u32,
                            top_pool,
                            bank.n_slots,
                            bank.cap_pages,
                            1,
                            0,
                            if len > max_bt { 2 } else { 0 },
                        );
                    }
                    rec.finish_and_wait().map_err(be)?;
                    let total = self.rba_nvme_bufs.as_ref().expect("rba_nvme_bufs").misses.word(0);
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                    if total == u32::MAX && len > max_bt {
                        len = (len / 2).max(max_bt);
                        cur_slice = len;
                        overflowed = true;
                        continue;
                    }
                    let total_usize = total as usize;
                    let GMixer::Full { rba: Some(bank), .. } = &self.layers[il].mixer else {
                        unreachable!()
                    };
                    let store = self.rba_nvme.as_mut().expect("rba_nvme");
                    let bufs = self.rba_nvme_bufs.as_mut().expect("rba_nvme_bufs");
                    // Split resolved entries: VRAM admits (`slot < 0x80000000`) always precede
                    // temporary tagged overflow entries (`slot = 0x80000000 | k`).
                    let mut n_admit = 0usize;
                    bufs.ov_pages.clear();
                    for j in 0..total_usize {
                        let slot = bufs.misses.word((2 + 2 * j) * 4);
                        if slot < 0x8000_0000 {
                            debug_assert!(bufs.ov_pages.is_empty());
                            n_admit += 1;
                        } else {
                            let pg = bufs.misses.word((1 + 2 * j) * 4);
                            bufs.ov_pages.push(pg);
                        }
                    }
                    let n_ov = bufs.ov_pages.len();
                    if n_admit > 0 {
                        rec = Self::admit_nvme_misses(ctx, rec, store, bufs, bank, fi, n_admit)?;
                    }
                    if n_ov > 0 {
                        if bufs.overflow_stage.is_none() {
                            let ov_bytes = (crate::rba_kv::RBA_MAX_MISSES * page_bytes) as u64;
                            bufs.overflow_stage = Some(ctx.create_shared_buffer(ov_bytes).map_err(be)?);
                        }
                        let ov_stage = bufs.overflow_stage.as_mut().expect("overflow_stage initialized");
                        store.fetch_misses_packed(fi, &bufs.ov_pages, ov_stage.bytes_mut())?;
                        bufs.ov_served_pages += n_ov as u64;
                        rec.attn_sparse_rba_from(
                            &self.b.q,
                            &bank.bank,
                            &ov_stage.buf,
                            0,
                            &bank.pt_vram,
                            &self.b.idx_ids,
                            &self.b.idx_cnt,
                            &self.b.attn,
                            sub,
                            nh,
                            nkv,
                            hdu,
                            pos0 as u32 + sub,
                            kpool as u32,
                            top_pool,
                            scale,
                            len,
                            false,
                        );
                        rec.barrier();
                        rec.rba_clear_overflow(&bank.pt_vram, &bufs.misses.buf, n_admit as u32, n_ov as u32, bank.cap_pages);
                        rec.barrier();
                    } else {
                        rec.attn_sparse_slice(
                            &self.b.q,
                            &bank.bank,
                            0,
                            &bank.pt_vram,
                            &self.b.idx_ids,
                            &self.b.idx_cnt,
                            &self.b.attn,
                            sub,
                            nh,
                            nkv,
                            hdu,
                            pos0 as u32 + sub,
                            kpool as u32,
                            top_pool,
                            scale,
                            len,
                            false,
                        );
                        rec.barrier();
                    }
                    break;
                }
                sub += len;
                if overflowed {
                    probe_after = if probing { (probe_after * 2).min(32) } else { 4 };
                    clean_streak = 0;
                    probing = false;
                } else {
                    if probing {
                        probe_after = 4;
                        probing = false;
                    }
                    clean_streak += 1;
                    if sub < bt && cur_slice < init_slice && clean_streak >= probe_after {
                        cur_slice = (cur_slice * 2).min(init_slice);
                        clean_streak = 0;
                        probing = true;
                    }
                }
            }
            if let Some(slot) = self.rba_nvme_slice.get_mut(fi) {
                *slot = cur_slice;
            }
        }

        let GMixer::Full { o, .. } = &self.layers[il].mixer else {
            unreachable!()
        };
        rec.barrier();
        rec.mul_sigmoid(&self.b.attn, &self.b.g, bt * nh * hdu);
        rec.barrier();
        Self::mm(&mut rec, o, 0, o.m, &self.b.attn, &self.b.block, bt);
        rec.barrier();
        Ok(rec)
    }

    fn row_set(&self, r: &RowSeq) -> &SeqSet {
        self.slots[r.slot].as_ref().expect("multi-slot row without a sequence state")
    }

    /// `rec_ple` for the rows of a multi-slot step: the projections and norms run batched, the conv and the history
    /// update per row against that row's sequence.
    fn rec_ple_rows(&self, rec: &mut ocak_vk::Recorder<'_>, p: &GPle) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        let off = |r: usize| (r * ch as usize) as u64;
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            rec.copy(&b.ple_nrm, off(r), &rs.ple_nrm, 0, ch);
            rec.copy(&b.ple_g, off(r), &rs.ple_g, 0, ch);
            rec.copy(&b.res, off(r), &rs.ple_res, 0, ch);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let hist = &self.row_set(row).ple_hist;
            rec.ple_conv(hist, &rs.ple_nrm, &p.conv, &rs.ple_g, &rs.ple_res, ch, kern, dil, 1);
        }
        rec.barrier();
        // Each sequence's history moves on by its one row: drop the oldest, append the new one.
        for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
            rec.copy(&rs.ple_res, 0, &b.res, off(r), ch);
            if hl > 1 {
                rec.copy(&self.row_set(row).ple_hist, ch as u64, &rs.ple_tmp, 0, (hl - 1) * ch);
            }
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let hist = &self.row_set(row).ple_hist;
            if hl > 1 {
                rec.copy(&rs.ple_tmp, 0, hist, 0, (hl - 1) * ch);
            }
            if hl > 0 {
                rec.copy(&rs.ple_nrm, 0, hist, ((hl - 1) * ch) as u64, ch);
            }
        }
        rec.barrier();
    }

    /// `rec_linear` for the rows of a multi-slot step: projections batched, the conv and DeltaNet step of each row on
    /// its own sequence's states (linear layer `li`).
    fn rec_linear_rows(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, li: usize) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let (vhu, dn) = (vh as u32, (vh * sd) as u32);
        let b = &self.b;
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        Self::mm(rec, ba, 0, vhu, &b.mixed, &b.beta, bt);
        Self::mm(rec, ba, ba.rows_off(vhu), vhu, &b.mixed, &b.alpha, bt);
        rec.barrier();
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            let r = r as u64;
            rec.copy(&b.qkv_raw, r * conv_ch as u64, &rs.qkv_raw, 0, conv_ch);
            rec.copy(&b.alpha, r * vhu as u64, &rs.alpha, 0, vhu);
            rec.copy(&b.beta, r * vhu as u64, &rs.beta, 0, vhu);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let (cs, _) = &self.row_set(row).lin[li];
            rec.ssm_conv_silu_batch(&rs.qkv_raw, conv_w, cs, &rs.qkv_conv, conv_ch, k_conv as u32, 1);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let (_, ss) = &self.row_set(row).lin[li];
            rec.deltanet_step_batch_snap(
                &rs.qkv_conv,
                &rs.alpha,
                &rs.beta,
                dt_bias,
                a,
                ss,
                &rs.dn_out,
                kh as u32,
                vhu,
                sd as u32,
                eps,
                1,
                None,
            );
        }
        rec.barrier();
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            rec.copy(&rs.dn_out, 0, &b.dn_out, r as u64 * dn as u64, dn);
        }
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vhu, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    /// `rec_full` for the rows of a multi-slot step: projections batched; RoPE, the KV and indexer-key writes, the
    /// block selection and attention per row, each at its own position in its own sequence's caches (full layer `fi`).
    fn rec_full_rows(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, fi: usize) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            idx,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        let (qd, kvd) = (nh * hdu, nkv * hdu);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        for (r, row) in rows.iter().enumerate() {
            let r = r as u64;
            rec.rope(
                &b.q,
                r * qd as u64,
                &b.k,
                r * kvd as u64,
                nh,
                nkv,
                hdu,
                n_rot as u32,
                row.rope as u32,
                base,
                1,
            );
        }
        rec.barrier();
        for (r, row) in rows.iter().enumerate() {
            let r = r as u64;
            let kv = &self.row_set(row).full[fi].0;
            rec.kv_write(
                &b.k,
                r * kvd as u64,
                &b.v,
                r * kvd as u64,
                kv,
                0,
                &b.pt,
                0,
                row.pos as u32,
                kvd,
                hdu,
            );
        }
        rec.barrier();
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let top_pool = (itop / kpool.max(1)) as u32;
        let dense_env = std::env::var("OCAK_QWEN4_DENSE").is_ok();
        let sparse: Vec<bool> = rows
            .iter()
            .map(|r| idx.is_some() && r.pos + 1 > top_pool as usize * kpool + kpool - 1 && !dense_env)
            .collect();
        let any_sparse = sparse.iter().any(|&x| x);
        let raw_ring = self.raw_ring_toks();
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            let secs = self.cpu.rope_sections().map(|v| v as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if any_sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            for (r, row) in rows.iter().enumerate() {
                let (raw, _) = self.row_set(row).full[fi].1.as_ref().expect("indexer caches");
                Self::rec_write_idx_raw(rec, &b.idx_k, r, raw, row.pos, 1, idim, raw_ring);
            }
            if any_sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            for (r, row) in rows.iter().enumerate() {
                if sparse[r] {
                    // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                    let (qo, ko) = ((r * ih * idim) as u64, (r * idim) as u64);
                    rec.rope(&b.idx_q, qo, &b.idx_k, ko, ihu, 1, idu, n_rot as u32, row.rope as u32, base, 1);
                }
                if (row.pos + 1).is_multiple_of(kpool) {
                    let set = self.row_set(row);
                    let (raw, pooled) = set.full[fi].1.as_ref().expect("indexer caches");
                    rec.idx_pool_ext(
                        raw,
                        &ix.k_norm,
                        pooled,
                        &set.pos3_all,
                        (row.pos / kpool) as u32,
                        1,
                        kp,
                        idu,
                        n_rot as u32,
                        base,
                        eps,
                        [secs[0], secs[1], secs[2]],
                        raw_ring as u32,
                        self.pooled_f16,
                    );
                }
            }
            rec.barrier();
            if any_sparse {
                for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
                    if sparse[r] {
                        rec.copy(&b.idx_q, (r * ih * idim) as u64, &rs.idx_q, 0, ihu * idu);
                        rec.copy(&b.q, r as u64 * qd as u64, &rs.q, 0, qd);
                    }
                }
                rec.barrier();
                let wscale = 1.0 / (idim as f32).sqrt();
                // The rows share the score scratch: one selection at a time.
                for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
                    if !sparse[r] {
                        continue;
                    }
                    let set = self.row_set(row);
                    let pooled = &set.full[fi].1.as_ref().expect("indexer caches").1;
                    let stride = (set.cap / kpool + 8) as u32;
                    rec.idx_topk_ext(
                        &rs.idx_q,
                        pooled,
                        &b.idx_score,
                        &rs.idx_ids,
                        &rs.idx_cnt,
                        row.pos as u32,
                        kp,
                        top_pool,
                        ihu,
                        idu,
                        stride,
                        wscale,
                        1,
                        self.pooled_f16,
                    );
                    rec.barrier();
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
            let kv = &self.row_set(row).full[fi].0;
            if sparse[r] {
                rec.attn_sparse(
                    &rs.q,
                    kv,
                    0,
                    &b.pt,
                    &rs.idx_ids,
                    &rs.idx_cnt,
                    &rs.attn,
                    nh,
                    nkv,
                    hdu,
                    row.pos as u32,
                    kpool as u32,
                    top_pool,
                    scale,
                    1,
                );
            } else {
                let off = r as u64 * qd as u64;
                rec.attention_swa(&b.q, off, kv, 0, &b.pt, 0, &b.attn, off, nh, nkv, hdu, row.pos as u32, 0);
            }
        }
        rec.barrier();
        if any_sparse {
            for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
                if sparse[r] {
                    rec.copy(&rs.attn, 0, &b.attn, r as u64 * qd as u64, qd);
                }
            }
            rec.barrier();
        }
        rec.mul_sigmoid(&b.attn, &b.g, bt * qd);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    /// Router logits and the shared expert (gated) for the FFN input in `mixed`.
    /// Router and shared-expert input projections (one phase).
    fn rec_ffn_in(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        Self::mm(rec, &l.router, 0, l.router.m, &b.mixed, &b.router, bt);
        Self::mm(rec, &l.gate_sh, 0, l.gate_sh.m, &b.mixed, &b.sh_g, bt);
        Self::mm(rec, &l.up_sh, 0, l.up_sh.m, &b.mixed, &b.sh_u, bt);
        Self::mm(rec, &l.sg, 0, l.sg.m, &b.mixed, &b.sg, bt);
        rec.barrier();
    }

    fn rec_ffn_dense(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        self.rec_ffn_in(rec, l, bt);
        rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        rec.barrier();
        Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
        rec.barrier();
        rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
        rec.barrier();
    }

    /// Whether a prompt chunk of `bt` tokens copies this layer's experts to VRAM before its matmuls.
    fn copies_experts(&self, e: &GExp, bt: u32) -> bool {
        let types = [e.gate.ty, e.up.ty, e.down.ty];
        e.in_gtt() && self.grouped_for(e, bt) && crate::expert_cache::copy_experts_first(&self.ctx, bt, 160, &types)
    }

    /// Whether `rec_routed` runs `bt` tokens through the expert-grouped matmuls (host-resident layers then read a
    /// VRAM staging copy of all their experts).
    fn grouped_for(&self, e: &GExp, bt: u32) -> bool {
        // Read in place, a host layer is faster grouped from a few tokens on; a copy of all experts needs more of them.
        let types = [e.gate.ty, e.up.ty, e.down.ty];
        let in_place = |rows| e.in_gtt() && !crate::expert_cache::copy_experts_first(&self.ctx, rows, 160, &types);
        bt >= if (e.in_gtt() || e.is_disk()) && !in_place(bt.min(31)) {
            32
        } else {
            8
        } && ocak_vk::has_tiled_qmm(e.gate.ty)
            && ocak_vk::has_tiled_qmm(e.up.ty)
            && ocak_vk::has_tiled_qmm(e.down.ty)
            && e.gate.k.is_multiple_of(32)
            && e.down.k.is_multiple_of(32)
    }

    /// Routed experts on the GPU: router top-k, gate/up/down, weighted sum into `moe_up`. Prefill-sized batches use
    /// the expert-grouped matmuls (host-resident layers are first copied wholesale into the VRAM staging buffers).
    /// With `sh` (decode-sized, after `rec_ffn_in`) the shared expert's remaining steps are recorded inside the routed
    /// experts' barrier phases instead of before them, so they overlap the router, lookup and PCIe copies.
    fn rec_routed(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        e: &GExp,
        bt: u32,
        il: usize,
        sh: Option<&GLayer>,
        pre: Option<&[Buffer; 3]>,
        multi: bool,
    ) {
        let b = &self.b;
        debug_assert!(sh.is_none() || bt <= 5);
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let (n, _, _, _, _, _) = self.cpu.dims();
        let (n_exp, n_used, ne) = (n_exp as u32, n_used as u32, n as u32);
        let n_ffe = e.gate.m;
        if let Some(l) = sh {
            rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        }
        let grouped = !multi && self.grouped_for(e, bt);
        let (mut cache_bias, miss_skip) = if self.prune_allowed { cache_routing() } else { (0.0, 0.0) };
        let (mut k_max, mut k_from) = if self.prune_allowed { active_experts() } else { (0, 0) };
        if il == self.layers.len() {
            let (mk, mb) = mtp_routing();
            if mk > 0 {
                k_max = mk;
                k_from = 0;
            }
            if mb > 0.0 {
                cache_bias = mb;
            }
        }
        let k_active = if k_max > 0 && k_max < n_used && self.first + il >= k_from && !grouped && e.cache.is_some() {
            k_max
        } else {
            0
        };
        if (cache_bias > 0.0 || miss_skip > 0.0 || k_active > 0) && !grouped {
            if let Some(c) = &e.cache {
                rec.moe_topk_softmax_cecar_batch(
                    &b.router, &b.top_ids, &b.top_w, n_exp, n_used, 1.0, &c.state, cache_bias, miss_skip, k_active, bt,
                );
            } else {
                rec.moe_topk_softmax_batch(&b.router, &b.top_ids, &b.top_w, n_exp, n_used, 1.0, None, bt);
            }
        } else {
            rec.moe_topk_softmax_batch(&b.router, &b.top_ids, &b.top_w, n_exp, n_used, 1.0, None, bt);
        }
        rec.barrier();
        if let (Some((buf, _)), 1) = (&self.trace, bt) {
            rec.copy_buf_region(&b.top_ids, 0, buf, (il * 32) as u64, 32);
        }
        let (eg_buf, eu_buf, ed_buf) = e.buffers().expect("rec_routed requires Buffers-backed GExp");
        let in_gtt = e.in_gtt();
        if grouped {
            let stage = self.stage.as_ref().filter(|_| self.copies_experts(e, bt));
            let (wg, wu, wd) = match (pre.or(stage), in_gtt) {
                (Some(st), true) if pre.is_some() => (&st[0], &st[1], &st[2]),
                (Some(st), true) => {
                    rec.copy_buf_bytes(eg_buf, &st[0], e.g_slice * n_exp as u64);
                    rec.copy_buf_bytes(eu_buf, &st[1], e.u_slice * n_exp as u64);
                    (&st[0], &st[1], &st[2])
                }
                _ => (eg_buf, eu_buf, ed_buf),
            };
            rec.moe_group(&b.top_ids, &b.moe_list, bt * n_used, n_exp, bt);
            rec.barrier();
            let list = Some(&b.moe_list);
            // Stage the down experts alongside the gate/up matmuls; the barrier after gate/up synchronises it.
            if let (Some(st), true, None) = (stage, in_gtt, pre) {
                rec.copy_buf_bytes(ed_buf, &st[2], e.d_slice * n_exp as u64);
            }
            rec.qmm_grouped(
                e.gate.ty, wg, 0, e.g_slice, &b.mixed, 0, ne, n_used, bt, &b.e_gate, 0, e.gate.k, e.gate.m, n_exp, list, bt,
            );
            rec.qmm_grouped(
                e.up.ty, wu, 0, e.u_slice, &b.mixed, 0, ne, n_used, bt, &b.e_up, 0, e.up.k, e.up.m, n_exp, list, bt,
            );
            rec.barrier();
            if rec
                .quantize_swiglu_q8(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, n_ffe, bt * n_used, e.down.ty, false)
                .is_none()
            {
                rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
                rec.barrier();
            }
            rec.qmm_grouped(
                e.down.ty,
                wd,
                0,
                e.d_slice,
                &b.e_act,
                0,
                n_ffe,
                1,
                bt * n_used,
                &b.e_tmp,
                0,
                e.down.k,
                e.down.m,
                n_exp,
                list,
                bt,
            );
        } else {
            // Host-resident layers with a cache serve short batches from VRAM slots (up to 32 routed ids, or up to
            // `MAX_IDS_LIMIT` for the batched multi-slot decode where one pass covers several rows).
            let max_ids = if multi || bt <= 5 {
                crate::expert_cache::MAX_IDS_LIMIT
            } else {
                crate::expert_cache::MAX_IDS
            };
            let cached = e.cache.as_ref().filter(|c| (bt * n_used) as usize <= max_ids.min(c.slots as usize));
            if let Some(l) = sh {
                Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
            }
            let mut sh_done = false;
            if let Some(c) = cached {
                let srcs = [eg_buf, eu_buf, ed_buf];
                let sizes = [e.g_slice, e.u_slice, e.d_slice];
                // Gate and up are copied first; the down copy shares the phase of the gate/up matvecs (it is needed
                // only after the barrier that follows them).
                c.record_head(
                    rec,
                    &b.top_ids,
                    &b.cache_ids,
                    &b.cache_misses,
                    bt * n_used,
                    n_exp,
                    &srcs,
                    &sizes,
                    2,
                    |rec| {
                        if let Some(l) = sh {
                            rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
                        }
                        // Pre-quantize all `bt` rows of `mixed` in this phase so `qmv_id_batch` hits `q8_cache`
                        // after `fill_from(down)` without inserting a barrier that stalls the down copy.
                        if matches!(e.gate.ty, WType::Q4K | WType::Q5K | WType::Q6K | WType::IQ4XS | WType::Q8_0)
                            || matches!(e.up.ty, WType::Q4K | WType::Q5K | WType::Q6K | WType::IQ4XS | WType::Q8_0)
                        {
                            if ocak_vk::Recorder::moe_dedup_enabled() && (2..=8).contains(&bt) {
                                rec.prequantize_q8_deferred(&b.mixed, 0, ne, bt);
                            } else {
                                for t in 0..bt {
                                    rec.prequantize_q8_deferred(&b.mixed, (t * ne) as u64, ne, 1);
                                }
                            }
                        }
                    },
                );
                c.fill_from(rec, &b.cache_misses, bt * n_used, &srcs, &sizes, 2);
                sh_done = true;
            }
            let (ids, wg, wu, wd) = match cached {
                Some(c) => (&b.cache_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2]),
                None => (&b.top_ids, eg_buf, eu_buf, ed_buf),
            };
            let n_run = if k_active > 0 { k_active } else { n_used };
            let g_dedup = rec.qmv_id_dedup_batch(
                e.gate.ty, wg, ids, 0, bt, n_run, n_used, &b.mixed, 0, false, &b.e_gate, 0, e.gate.k, e.gate.m, e.g_slice,
            );
            let u_dedup = rec.qmv_id_dedup_batch(
                e.up.ty, wu, ids, 0, bt, n_run, n_used, &b.mixed, 0, false, &b.e_up, 0, e.up.k, e.up.m, e.u_slice,
            );
            if !g_dedup || !u_dedup {
                for t in 0..bt {
                    let y_off = (t * n_used * n_ffe) as u64;
                    let x_off = (t * ne) as u64;
                    if !g_dedup {
                        rec.qmv_id_batch(
                            e.gate.ty,
                            wg,
                            ids,
                            t * n_used,
                            n_run,
                            &b.mixed,
                            x_off,
                            0,
                            &b.e_gate,
                            y_off,
                            e.gate.k,
                            e.gate.m,
                            e.g_slice,
                        );
                    }
                    if !u_dedup {
                        rec.qmv_id_batch(
                            e.up.ty,
                            wu,
                            ids,
                            t * n_used,
                            n_run,
                            &b.mixed,
                            x_off,
                            0,
                            &b.e_up,
                            y_off,
                            e.up.k,
                            e.up.m,
                            e.u_slice,
                        );
                    }
                }
            }
            rec.barrier();
            if let (Some(l), false) = (sh, sh_done) {
                // Uncached layer: the shared expert's down projection ran with the gate/up matvecs.
                rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
            }
            let rows = if bt == 1 { n_run } else { bt * n_used };
            rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, rows * n_ffe);
            rec.barrier();
            if e.down.ty == WType::Q4K
                && ocak_vk::Recorder::vk_down_sum_enabled()
                && rec.qmv_id_down_sum_from_f32_q4k(
                    e.down.ty, wd, ids, &b.top_w, 0, bt, n_run, n_used, &b.e_act, 0, &b.moe_up, 0, e.down.k, e.down.m, e.d_slice,
                )
            {
                rec.barrier();
                return;
            }
            for t in 0..bt {
                let a_off = (t * n_used * n_ffe) as u64;
                rec.qmv_id_batch(
                    e.down.ty,
                    wd,
                    ids,
                    t * n_used,
                    n_run,
                    &b.e_act,
                    a_off,
                    n_ffe,
                    &b.e_tmp,
                    (t * n_used * ne) as u64,
                    e.down.k,
                    e.down.m,
                    e.d_slice,
                );
            }
        }
        rec.barrier();
        rec.add_scaled_id_tokens(&b.moe_up, 0, &b.e_tmp, 0, &b.top_w, ne, 0, n_used, true, bt);
        rec.barrier();
    }

    /// Routed experts for a `Place::DiskCached` layer:
    /// - Decode & short prompts (`bt < 64` or `multi`): resolves routed expert ids against the L1 VRAM LRU cache,
    ///   fetches only the missing experts from L2 RAM / L3 NVMe (`DiskExpertStore`) into `miss_stage`, copies them
    ///   into their VRAM slots, and runs the standard GPU `qmv_id_batch` kernels.
    /// - Long prefills (`!multi && bt >= 64` with `stage`): streams the layer's 3 stacked expert tensors straight
    ///   from disk into `self.stage[0..3]` (0 MiB GTT, 0 `mmap` faults) and runs GPU `qmm_grouped`.
    fn run_disk_routed<'a>(
        &mut self,
        ctx: &'a Arc<VkContext>,
        mut rec: ocak_vk::Recorder<'a>,
        il: usize,
        bt: u32,
        fused: bool,
        multi: bool,
        prefetcher: &mut Option<crate::disk_expert_store::PrefillPrefetcher>,
    ) -> Result<ocak_vk::Recorder<'a>, EngineError> {
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let (n, _, _, _, _, _) = self.cpu.dims();
        let (n_exp, n_used, ne) = (n_exp as u32, n_used as u32, n as u32);
        let (gate, up, down, g_slice, u_slice, d_slice, cache_slots) = {
            let e = self.layers[il].exp.as_ref().expect("disk layer exp");
            let slots = e.cache.as_ref().expect("disk layer L1 cache").slots;
            (e.gate, e.up, e.down, e.g_slice, e.u_slice, e.d_slice, slots)
        };
        let n_ffe = gate.m;
        let stream_prefill = !multi
            && bt >= 64
            && self.stage.is_some()
            && ocak_vk::has_tiled_qmm(gate.ty)
            && ocak_vk::has_tiled_qmm(up.ty)
            && ocak_vk::has_tiled_qmm(down.ty)
            && gate.k.is_multiple_of(32)
            && down.k.is_multiple_of(32);

        if fused {
            let l = &self.layers[il];
            rec.swiglu(&self.b.sh_g, 0, &self.b.sh_u, 0, &self.b.sh_mid, 0, bt * l.gate_sh.m);
        }

        let (cache_bias, miss_skip) = if self.prune_allowed { cache_routing() } else { (0.0, 0.0) };
        let (k_max, k_from) = if self.prune_allowed { active_experts() } else { (0, 0) };
        let k_active = if k_max < n_used && self.first + il >= k_from && !stream_prefill {
            k_max
        } else {
            0
        };
        if (cache_bias > 0.0 || miss_skip > 0.0 || k_active > 0) && !stream_prefill {
            let c = self.layers[il].exp.as_ref().unwrap().cache.as_ref().unwrap();
            rec.moe_topk_softmax_cecar_batch(
                &self.b.router,
                &self.b.top_ids,
                &self.b.top_w,
                n_exp,
                n_used,
                1.0,
                &c.state,
                cache_bias,
                miss_skip,
                k_active,
                bt,
            );
        } else {
            rec.moe_topk_softmax_batch(&self.b.router, &self.b.top_ids, &self.b.top_w, n_exp, n_used, 1.0, None, bt);
        }
        rec.barrier();
        if let (Some((buf, _)), 1) = (&self.trace, bt) {
            rec.copy_buf_region(&self.b.top_ids, 0, buf, (il * 32) as u64, 32);
        }

        if stream_prefill {
            rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
            rec.barrier();
            let mut hold_sb: Option<SharedBuffer> = None;
            if let Some(pf) = prefetcher.as_mut() {
                let (sb, offs, lens, read_s) = pf.take_layer(il)?;
                let st = self.stage.as_ref().expect("prefill stage");
                rec.copy_buf_region(&sb.buf, offs[0], &st[0], 0, lens[0]);
                rec.copy_buf_region(&sb.buf, offs[1], &st[1], 0, lens[1]);
                rec.copy_buf_region(&sb.buf, offs[2], &st[2], 0, lens[2]);
                rec.barrier();
                if let Some(store) = self.disk_store.as_mut() {
                    store.record_prefill_stats(lens[0] + lens[1] + lens[2], read_s);
                }
                if !pf.is_double_buffered() {
                    // Single staging buffer: finish the 1-shot PCIe copy now and hand `sb` back immediately
                    // so NVMe reads layer `il + 1` while the GPU runs `qmm_grouped` on `stage`.
                    rec.finish_and_wait().map_err(be)?;
                    pf.recycle(sb);
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                } else {
                    // Double-buffered: keep `sb` alive through this layer's single submit while the other
                    // buffer is already being filled by the background NVMe thread for layer `il + 1`.
                    hold_sb = Some(sb);
                }
            } else {
                rec.finish_and_wait().map_err(be)?;
                let store = self.disk_store.as_mut().expect("disk store");
                let st = self.stage.as_ref().expect("prefill stage");
                for which in 0..3 {
                    store.stream_layer_tensor(il, which, 16 << 20, &mut self.prefill_bounce, |off, chunk| {
                        ctx.upload(&st[which], off, chunk).map_err(be)
                    })?;
                }
                rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(defer_barriers());
            }
            let b = &self.b;
            let st = self.stage.as_ref().expect("prefill stage");
            let list = Some(&b.moe_list);
            rec.qmm_grouped(
                gate.ty, &st[0], 0, g_slice, &b.mixed, 0, ne, n_used, bt, &b.e_gate, 0, gate.k, gate.m, n_exp, list, bt,
            );
            rec.qmm_grouped(
                up.ty, &st[1], 0, u_slice, &b.mixed, 0, ne, n_used, bt, &b.e_up, 0, up.k, up.m, n_exp, list, bt,
            );
            rec.barrier();
            if rec
                .quantize_swiglu_q8(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, n_ffe, bt * n_used, down.ty, false)
                .is_none()
            {
                rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
                rec.barrier();
            }
            rec.qmm_grouped(
                down.ty,
                &st[2],
                0,
                d_slice,
                &b.e_act,
                0,
                n_ffe,
                1,
                bt * n_used,
                &b.e_tmp,
                0,
                down.k,
                down.m,
                n_exp,
                list,
                bt,
            );
            rec.barrier();
            rec.add_scaled_id_tokens(&b.moe_up, 0, &b.e_tmp, 0, &b.top_w, ne, 0, n_used, true, bt);
            rec.barrier();
            if let Some(sb) = hold_sb {
                // Single submit per layer: wait for copy+compute, then recycle `sb` to prefetch layer `il + 2`.
                rec.finish_and_wait().map_err(be)?;
                if let Some(pf) = prefetcher.as_mut() {
                    pf.recycle(sb);
                }
                rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(defer_barriers());
            }
            return Ok(rec);
        }

        // Cached L1 VRAM + L2 RAM + L3 NVMe path (decode, MTP verify, multi-slot, and short prompts < 64 tokens).
        let max_ids = (crate::expert_cache::MAX_IDS as u32).min(cache_slots);
        let group_tokens = (max_ids / n_used.max(1)).max(1);
        let n_run = if k_active > 0 { k_active } else { n_used };
        let mut miss_words = [0u32; 1 + 2 * crate::expert_cache::MAX_IDS_LIMIT];

        if fused {
            let l = &self.layers[il];
            Self::mm(&mut rec, &l.down_sh, 0, l.down_sh.m, &self.b.sh_mid, &self.b.sh_out, bt);
        }

        let mut t0 = 0u32;
        while t0 < bt {
            let gn = (bt - t0).min(group_tokens);
            let id_off = t0 * n_used;
            let count = gn * n_used;
            {
                let c = self.layers[il].exp.as_ref().unwrap().cache.as_ref().unwrap();
                rec.moe_cache_resolve_at(
                    &self.b.top_ids,
                    id_off,
                    &c.state,
                    &self.b.cache_ids,
                    &self.b.cache_misses,
                    count,
                    n_exp,
                    c.slots,
                );
            }
            if fused && t0 == 0 {
                let l = &self.layers[il];
                rec.barrier();
                rec.mul_head_sigmoid_batch(&self.b.sh_out, &self.b.sg, 1, l.down_sh.m, bt);
            }
            let read_len = 1 + 2 * count as usize;
            rec.finish_and_read(&mut [(&self.b.cache_misses, 0, bytemuck::cast_slice_mut(&mut miss_words[..read_len]))])
                .map_err(be)?;

            let nm = (miss_words[0] as usize).min(count as usize);
            rec = ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(defer_barriers());

            if nm > 0 {
                let cap = self.miss_stage_cap.max(1);
                let stride = self.miss_stage_stride;
                let mut m0 = 0usize;
                let mut miss_eids = [0usize; crate::expert_cache::MAX_IDS_LIMIT];
                while m0 < nm {
                    let chunk_n = (nm - m0).min(cap);
                    for j in 0..chunk_n {
                        miss_eids[j] = miss_words[1 + 2 * (m0 + j)] as usize;
                    }
                    {
                        let store = self.disk_store.as_mut().expect("disk store");
                        let ms = self.miss_stage.as_mut().expect("miss stage");
                        store.fetch_experts_batch(il, &miss_eids[..chunk_n], ms.bytes_mut(), stride)?;
                    }
                    {
                        let ms_buf = &self.miss_stage.as_ref().unwrap().buf;
                        let c = self.layers[il].exp.as_ref().unwrap().cache.as_ref().unwrap();
                        for j in 0..chunk_n {
                            let slot = miss_words[2 + 2 * (m0 + j)] as u64;
                            let base = (j * stride) as u64;
                            rec.copy_buf_region(ms_buf, base, &c.bufs[0], slot * g_slice, g_slice);
                            rec.copy_buf_region(ms_buf, base + g_slice, &c.bufs[1], slot * u_slice, u_slice);
                            rec.copy_buf_region(ms_buf, base + g_slice + u_slice, &c.bufs[2], slot * d_slice, d_slice);
                        }
                    }
                    m0 += chunk_n;
                    if m0 < nm {
                        // Flush this staging chunk before overwriting `miss_stage` for the remaining misses.
                        rec.finish_and_wait().map_err(be)?;
                        rec = ctx.try_begin().map_err(be)?;
                        rec.set_defer_barriers(defer_barriers());
                    }
                }
                rec.barrier();
            }

            let b = &self.b;
            let c = self.layers[il].exp.as_ref().unwrap().cache.as_ref().unwrap();
            for t in t0..(t0 + gn) {
                let y_off = (t * n_used * n_ffe) as u64;
                let x_off = (t * ne) as u64;
                rec.qmv_id_batch(
                    gate.ty,
                    &c.bufs[0],
                    &b.cache_ids,
                    t * n_used,
                    n_run,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_gate,
                    y_off,
                    gate.k,
                    gate.m,
                    g_slice,
                );
                rec.qmv_id_batch(
                    up.ty,
                    &c.bufs[1],
                    &b.cache_ids,
                    t * n_used,
                    n_run,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_up,
                    y_off,
                    up.k,
                    up.m,
                    u_slice,
                );
            }
            rec.barrier();
            let act_off = (t0 * n_used * n_ffe) as u64;
            let rows = if bt == 1 { n_run } else { gn * n_used };
            rec.swiglu(&b.e_gate, act_off, &b.e_up, act_off, &b.e_act, act_off, rows * n_ffe);
            rec.barrier();
            for t in t0..(t0 + gn) {
                let a_off = (t * n_used * n_ffe) as u64;
                rec.qmv_id_batch(
                    down.ty,
                    &c.bufs[2],
                    &b.cache_ids,
                    t * n_used,
                    n_run,
                    &b.e_act,
                    a_off,
                    n_ffe,
                    &b.e_tmp,
                    (t * n_used * ne) as u64,
                    down.k,
                    down.m,
                    d_slice,
                );
            }
            rec.barrier();
            t0 += gn;
        }
        rec.add_scaled_id_tokens(&self.b.moe_up, 0, &self.b.e_tmp, 0, &self.b.top_w, ne, 0, n_used, true, bt);
        rec.barrier();
        Ok(rec)
    }

    /// Before the prefill chunk `chunk` (positions): exports the state for `keep_linear_state` if the chunk holds its position.
    fn keep_before(&mut self, chunk: std::ops::Range<usize>) -> Result<(), EngineError> {
        if self.keep_at.is_some_and(|k| chunk.contains(&k)) {
            self.keep_at = None;
            self.kept = self.export_linear_state()?.map(|b| (chunk.start, b));
        }
        Ok(())
    }

    /// Runs `tokens` (at most `PB`) starting at position `pos0` through all layers; the logits and the final hidden
    /// state of the last token are produced when `want_logits`.
    fn run(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        self.run_from(tokens, None, pos0, want_logits)
    }

    /// `rows`: what the card before made of the tokens (`Part::run_part`).
    fn run_from(&mut self, tokens: &[u32], rows: Option<&[f32]>, pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        let inputs = self.text_inputs(tokens, rows, pos0)?;
        self.run_inputs(&inputs, pos0, want_logits)
    }

    fn text_inputs(&self, tokens: &[u32], rows: Option<&[f32]>, pos0: usize) -> Result<Vec<Inp>, EngineError> {
        let mut inputs = Vec::with_capacity(tokens.len());
        for (i, &t) in tokens.iter().enumerate() {
            inputs.push(Inp {
                emb: match rows {
                    Some(r) => self.handed_row(r, i)?,
                    None => self.cpu.embed_row(t),
                },
                hist_tok: t,
                rope: [(pos0 as i64 + i as i64 + self.delta) as i32; 3],
            });
        }
        Ok(inputs)
    }

    /// Row `i` of what the card before handed over: the residuals of all streams.
    fn handed_row(&self, rows: &[f32], i: usize) -> Result<Vec<f32>, EngineError> {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hw = n * streams;
        let row = rows.get(i * hw..(i + 1) * hw);
        row.map(<[f32]>::to_vec)
            .ok_or_else(|| EngineError::Backend("a row from the card before is missing".into()))
    }

    /// Runs up to `PB` inputs (token embeddings or image embeddings) starting at cache position `pos0` through all
    /// layers; the logits and final hidden state of the last one are produced when `want_logits`.
    fn run_inputs(&mut self, inputs: &[Inp], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        // Positions up to a few drafted tokens past the chunk may be written (verify, MTP slots). Multi-slot rows
        // live in their own sequences' caches (`forward_multi_slot` sizes those).
        let multi = !self.rows.is_empty();
        debug_assert!(!multi || (self.rows.len() == inputs.len() && want_logits && self.vbt == 0));
        if self.lent > 0 && inputs.len() <= self.pb_base {
            let keep_stage = !multi && inputs.len() >= 64;
            self.unlend(keep_stage)?; // the long prompt is done: the expert caches get their VRAM back
        }
        if !multi && inputs.len() >= 64 {
            self.ensure_disk_stage()?;
        } else {
            self.release_disk_stage()?;
        }
        // Check elastic L2 RAM & L1 VRAM safety margins: allow L1 expansion only at fresh request
        // boundaries (`pos0 == 0`), while allowing defensive shrinks during long runs.
        self.adapt_memory(pos0 == 0, false)?;
        if !multi {
            self.ensure_cap(pos0 + inputs.len() + 8)?;
        }
        let tokens = inputs;
        let bt = tokens.len() as u32;
        debug_assert!(!tokens.is_empty() && tokens.len() <= self.pb);
        let t_start = std::time::Instant::now();
        let mut laps = [0f64; 8];
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let ctx = Arc::clone(&self.ctx);
        let mut res = Vec::with_capacity(tokens.len() * streams * n);
        let mut ple_embs = Vec::with_capacity(tokens.len());
        for (i, inp) in tokens.iter().enumerate() {
            if multi {
                // Each row extends its own sequence's token history (the PLE n-gram hash reads it).
                let row = self.rows[i];
                let set = self.slots[row.slot].as_mut().expect("multi-slot row without a sequence state");
                self.cpu.swap_state(&mut set.cpu);
                let e = self.cpu.begin_input(inp.hist_tok, row.pos, inp.rope);
                self.cpu.swap_state(&mut set.cpu);
                ple_embs.push(e?);
            }
            if self.first > 0 && inp.emb.len() == n * streams {
                res.extend_from_slice(&inp.emb);
                continue;
            }
            if inp.emb.len() != n {
                return Err(EngineError::Unsupported("input embedding width does not match the model".into()));
            }
            for _ in 0..streams {
                res.extend_from_slice(&inp.emb);
            }
        }
        // RoPE positions of the chunk: plain split-half rotation while they are one consecutive run of equal
        // triples (all text), the multimodal kernel otherwise.
        let first = tokens[0].rope[0] as i64;
        self.chunk_rope0 = first;
        self.chunk_mrope = tokens.iter().enumerate().any(|(i, t)| t.rope != [(first + i as i64) as i32; 3]);
        let triples: Vec<i32> = tokens.iter().flat_map(|t| t.rope).collect();
        // Prefill computes the PLE embeddings of the whole chunk in one parallel pass: the n-gram table reads are
        // random and dominated by their latency, so overlapping all tokens beats one parallel region per token.
        let batch_pe: Option<Vec<f32>> = if multi {
            None
        } else {
            let hist: Vec<(u32, [i32; 3])> = tokens.iter().map(|inp| (inp.hist_tok, inp.rope)).collect();
            self.cpu.begin_inputs_batch(&hist, pos0)?
        };
        laps[0] = t_start.elapsed().as_secs_f64(); // CPU: PLE gather, embeddings
                                                   // Decode-sized chunks put their small inputs into the same command buffer; prefill chunks upload them first.
        let small = bt <= 4 || (self.vbt >= 2 && bt <= 5);
        let mut pe: Vec<f32> = Vec::new();
        if self.ple_layer.is_some() {
            if let Some(flat) = batch_pe {
                pe = flat;
            } else {
                for e in &ple_embs {
                    pe.extend_from_slice(e.as_deref().unwrap_or(&[]));
                }
            }
        }
        if !small {
            ctx.upload(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples)).map_err(be)?;
            if !multi {
                ctx.upload(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples))
                    .map_err(be)?;
            }
            ctx.upload(&self.b.res, 0, bytemuck::cast_slice(&res)).map_err(be)?;
            if self.ple_layer.is_some() {
                ctx.upload(&self.b.ple_e, 0, bytemuck::cast_slice(&pe)).map_err(be)?;
            }
        }
        let lim = std::env::var("OCAK_QWEN4_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        let n_layers = self.layers.len().min(lim);
        // Nothing reads what comes after the last mixer.
        let no_reader = self.is_last && !want_logits && self.collect_from.is_none();
        let n_exp = self.cpu.n_expert_used().0;
        let mut ffn_in = vec![0f32; tokens.len() * n];
        let mut router = vec![0f32; tokens.len() * n_exp];
        laps[1] = t_start.elapsed().as_secs_f64(); // uploads done
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        if multi {
            for (row, t) in self.rows.iter().zip(triples.chunks_exact(3)) {
                let set = self.slots[row.slot].as_ref().expect("multi-slot row without a sequence state");
                rec.update(&set.pos3_all, (row.pos * 12) as u64, bytemuck::cast_slice(t));
            }
        }
        if small {
            rec.update(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples));
            if !multi {
                rec.update(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples));
            }
            rec.update(&self.b.res, 0, bytemuck::cast_slice(&res));
            if self.ple_layer.is_some() {
                rec.update(&self.b.ple_e, 0, bytemuck::cast_slice(&pe));
            }
        }
        // Track exact written frontier for VRAM/GTT -> NVMe migration on `grow` (also handles rollbacks).
        if !multi {
            self.seq_written_pos = pos0 + tokens.len();
        }
        // Keep the RBA VRAM KV bank strictly coherent with `kv_cold` across prefill chunks, rollbacks,
        // and backwards position jumps without extra submits.
        if !multi && self.rba_active() {
            let (_, _, itop, kpool) = self.cpu.idx_params();
            let kpool = kpool.max(1);
            let top_pool = itop / kpool;
            let will_use_rba = pos0 + tokens.len() > top_pool * kpool + kpool - 1
                && std::env::var("OCAK_QWEN4_DENSE").is_err()
                && (self.rba_nvme.is_some() || tokens.len() <= self.rba_cfg.max_batch_for(top_pool) || self.rba_cfg.prefill_slice > 0);
            if pos0 < self.rba_last_pos {
                self.mark_rba_inval((pos0 >> 4) as u32);
                if let Some(store) = self.rba_nvme.as_mut() {
                    store.rollback_to(pos0)?;
                }
                for s in &mut self.rba_nvme_dense_synced {
                    *s = (*s).min((pos0 >> 4) as u32);
                }
            }
            if will_use_rba {
                if let Some(from_page) = self.rba_inval_from.take() {
                    for l in &self.layers {
                        if let GMixer::Full { rba: Some(bank), .. } = &l.mixer {
                            rec.rba_invalidate(&bank.pt_vram, &bank.state, from_page, bank.n_slots, bank.cap_pages);
                        }
                    }
                    rec.barrier();
                }
            } else {
                self.mark_rba_inval((pos0 >> 4) as u32);
            }
            self.rba_last_pos = pos0 + tokens.len();
        }
        let split_at = std::env::var("OCAK_QWEN4_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(10);
        let split_every = std::env::var("OCAK_QWEN4_PREFILL_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(8);
        // Prefill chunks over host-resident layers: the copy queue stages the experts of host layer k into set k % 2,
        // two layers ahead, so the PCIe copy runs alongside the compute instead of stalling it (`qwen4_stage_overlap`).
        // Main sync point `base + k + 1` marks host layer k's matmuls done (its set free again); copy point `cvals[k]`
        // marks its experts staged.
        let host: Vec<usize> = match (&self.stage, &self.stage2) {
            (Some(_), Some(_))
                if !small && !multi && ctx.has_copy_queue() && rec.can_split() && self.layers.iter().all(|l| l.exp.is_some()) =>
            {
                // A chunk that stops after the last mixer never runs that layer's experts: no copy for it.
                let ffn_layers = if no_reader { n_layers - 1 } else { n_layers };
                (0..ffn_layers)
                    .filter(|&il| self.layers[il].exp.as_ref().is_some_and(|e| self.copies_experts(e, bt)))
                    .collect()
            }
            _ => Vec::new(),
        };
        let base = if host.is_empty() {
            0
        } else {
            ctx.reserve_main_points(host.len() as u64)
        };
        let _points = MainPoints(&ctx, base + host.len() as u64, !host.is_empty());
        let issue_copy = |ctx: &Arc<VkContext>,
                          layers: &[GLayer],
                          stage: Option<&[Buffer; 3]>,
                          stage2: Option<&[Buffer; 3]>,
                          il: usize,
                          set_idx: usize,
                          wait_main: u64|
         -> Result<u64, EngineError> {
            let e = layers[il].exp.as_ref().expect("host layer");
            let (eg, eu, ed) = e.buffers().expect("host layer buffers");
            let st = if set_idx.is_multiple_of(2) { stage } else { stage2 }.expect("staging set");
            let ne = n_exp as u64;
            ctx.copy_async(
                &[
                    (eg, &st[0], e.g_slice * ne),
                    (eu, &st[1], e.u_slice * ne),
                    (ed, &st[2], e.d_slice * ne),
                ],
                wait_main,
            )
            .map_err(be)
        };
        let mut cvals: Vec<u64> = Vec::with_capacity(host.len());
        for k in 0..host.len().min(2) {
            cvals.push(issue_copy(
                &ctx,
                &self.layers,
                self.stage.as_ref(),
                self.stage2.as_ref(),
                host[k],
                k,
                0,
            )?);
        }
        let mut host_k = 0usize;
        // True while the previous layer's routed experts came from the CPU and still have to be folded in.
        let mut pending_cpu = false;
        let (nn, st) = (n as u32, streams as u32);
        // Async NVMe prefetcher for streamed DiskCached prefill chunks (`bt >= 64`): overlaps
        // sequential `NO_BUFFERING` reads of layer `il + 1` with GPU compute of layer `il`.
        let mut disk_prefetcher = if !multi && bt >= 64 && self.stage.is_some() {
            let disk_layers: Vec<usize> = (0..n_layers)
                .filter(|&il| {
                    if il + 1 == n_layers && no_reader {
                        return false;
                    }
                    self.layers[il].exp.as_ref().is_some_and(|e| {
                        e.is_disk()
                            && ocak_vk::has_tiled_qmm(e.gate.ty)
                            && ocak_vk::has_tiled_qmm(e.up.ty)
                            && ocak_vk::has_tiled_qmm(e.down.ty)
                            && e.gate.k.is_multiple_of(32)
                            && e.down.k.is_multiple_of(32)
                    })
                })
                .collect();
            self.disk_store.as_ref().and_then(|ds| ds.start_prefill_prefetch(&ctx, disk_layers))
        } else {
            None
        };
        let mut lin_idx = 0usize;
        let mut full_idx = 0usize;
        for il in 0..n_layers {
            let l = &self.layers[il];
            if small && il == split_at && split_at > 0 {
                // The GPU starts on the first layers while the rest is still being recorded.
                rec.split().map_err(be)?;
            } else if !small && il > 0 && il % split_every == 0 {
                // A full prefill chunk is one long GPU job; amdgpu kills jobs that run past its hang timeout (2 s by
                // default), which a 2048-token chunk deep into a long prompt can reach on mid-range cards (issue #8).
                if rec.can_split() {
                    rec.split().map_err(be)?;
                } else {
                    // Profiling, or a driver without push descriptors.
                    rec.finish_and_wait().map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                }
            }
            if pending_cpu {
                rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                rec.barrier();
                pending_cpu = false;
            }
            if let Some(p) = &l.ple {
                if multi {
                    self.rec_ple_rows(&mut rec, p);
                } else {
                    self.rec_ple(&mut rec, p, bt);
                }
            }
            self.rec_hc_mix(&mut rec, &l.hc_attn, &self.b.inj_a, bt);
            let full_is_nvme = !multi && self.rba_nvme.is_some() && matches!(self.layers[il].mixer, GMixer::Full { rba: Some(_), .. });
            if full_is_nvme {
                rec = self.run_full_nvme(&ctx, rec, il, full_idx, pos0, bt, self.chunk_rope0 as u32, self.chunk_mrope)?;
                full_idx += 1;
            } else {
                let l = &self.layers[il];
                match &l.mixer {
                    GMixer::Linear { .. } if multi => self.rec_linear_rows(&mut rec, l, lin_idx),
                    GMixer::Linear { .. } => {
                        let snap = self.ver.as_ref().filter(|_| self.vbt >= 2).map(|v| &v.snaps[lin_idx]);
                        self.rec_linear(&mut rec, l, bt, snap)
                    }
                    GMixer::Full { .. } if multi => self.rec_full_rows(&mut rec, l, full_idx),
                    GMixer::Full { .. } => self.rec_full(&mut rec, l, pos0, bt, self.chunk_rope0 as u32, self.chunk_mrope),
                }
                match &l.mixer {
                    GMixer::Linear { .. } => lin_idx += 1,
                    GMixer::Full { .. } => full_idx += 1,
                }
            }
            rec.hc_combine_batch(&self.b.res, &self.b.block, &self.b.inj_a, nn, st, bt);
            rec.barrier();
            if il + 1 == n_layers && no_reader {
                break; // nothing after the last mixer feeds the state
            }
            let l = &self.layers[il];
            self.rec_hc_mix(&mut rec, &l.hc_ffn, &self.b.inj_f, bt);
            let fused = bt == 1 && l.exp.is_some();
            if fused {
                self.rec_ffn_in(&mut rec, l, bt);
            } else {
                self.rec_ffn_dense(&mut rec, l, bt);
            }
            let exp_kind = match &self.layers[il].exp {
                Some(e) if e.is_disk() => 2u8,
                Some(_) => 1u8,
                None => 0u8,
            };
            match exp_kind {
                2 => {
                    rec = self.run_disk_routed(&ctx, rec, il, bt, fused, multi, &mut disk_prefetcher)?;
                    rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                    rec.barrier();
                }
                1 => {
                    let l = &self.layers[il];
                    let e = l.exp.as_ref().unwrap();
                    let pre = if host.get(host_k) == Some(&il) {
                        // The part from here waits for this layer's copy and, once done, frees its set.
                        rec.split().map_err(be)?;
                        rec.set_submit_sync(cvals[host_k], base + host_k as u64 + 1);
                        Some(
                            if host_k.is_multiple_of(2) {
                                self.stage.as_ref()
                            } else {
                                self.stage2.as_ref()
                            }
                            .expect("staging set"),
                        )
                    } else {
                        None
                    };
                    self.rec_routed(&mut rec, e, bt, il, fused.then_some(l), pre, multi);
                    if pre.is_some() {
                        if host_k + 2 < host.len() {
                            cvals.push(issue_copy(
                                &ctx,
                                &self.layers,
                                self.stage.as_ref(),
                                self.stage2.as_ref(),
                                host[host_k + 2],
                                host_k + 2,
                                base + host_k as u64 + 1,
                            )?);
                        }
                        host_k += 1;
                    }
                    rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                    rec.barrier();
                }
                _ => {
                    rec.finish_and_read(&mut [
                        (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut ffn_in)),
                        (&self.b.router, 0, bytemuck::cast_slice_mut(&mut router)),
                    ])
                    .map_err(be)?;
                    let moe = self.cpu.ffn_routed_batch(self.first + il, &ffn_in, &router, tokens.len());
                    ctx.upload(&self.b.moe_up, 0, bytemuck::cast_slice(&moe)).map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                    pending_cpu = true;
                }
            }
        }
        if pending_cpu {
            rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
            rec.barrier();
        }
        let hw = (st * nn) as usize; // floats of one 4-stream residual row
        if !self.is_last {
            // The next card goes on from the residuals.
            self.handed.resize(bt as usize * hw, 0.0);
            rec.finish_and_read(&mut [(&self.b.res, 0, bytemuck::cast_slice_mut(&mut self.handed))])
                .map_err(be)?;
            if self.vbt >= 2 {
                self.swap_dn_states();
            }
            // `restore_recurrent_to` needs the number of verified tokens.
            self.vout = (Vec::new(), vec![0; if self.vbt >= 2 { bt as usize } else { 0 }], Vec::new());
            return Ok(());
        }
        if multi {
            // Multi-slot step: head and logits for every row.
            let nv = self.n_vocab;
            let lb = self.row_logits_buf.as_ref().expect("multi-slot scratch");
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, bt);
            Self::mm(&mut rec, &self.output, 0, self.output.m, &self.b.mixed, lb, bt);
            rec.barrier();
            let mut lg = std::mem::take(&mut self.row_logits);
            lg.resize(bt as usize * nv, 0.0);
            rec.finish_and_read(&mut [(lb, 0, bytemuck::cast_slice_mut(&mut lg))]).map_err(be)?;
            self.row_logits = lg;
            return Ok(());
        }
        if self.vbt >= 2 {
            // Verify chunk: head and logits for every row (batched), plus the residual rows for the MTP head.
            let nv = self.n_vocab;
            let v = self.ver.as_ref().expect("verify state");
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, bt);
            let o = &self.output;
            Self::mm(&mut rec, o, 0, o.m, &self.b.mixed, &v.vlogits, bt);
            rec.barrier();
            for r in 0..bt {
                rec.argmax_at(&v.vlogits, r as u64 * nv as u64, &v.vargmax, r, nv as u32);
            }
            rec.barrier();
            let mut lg: Vec<Vec<f32>> = (0..if self.vlogits_out { bt } else { 0 })
                .map(|_| self.spare_logits.pop().unwrap_or_else(|| vec![0f32; nv]))
                .collect();
            let mut am = vec![0u32; bt as usize];
            let mut rows = vec![0f32; bt as usize * hw];
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = vec![
                (&v.vargmax, 0, bytemuck::cast_slice_mut(&mut am)),
                (&self.b.res, 0, bytemuck::cast_slice_mut(&mut rows)),
            ];
            for (r, row) in lg.iter_mut().enumerate() {
                reads.push((&v.vlogits, (r * nv * 4) as u64, bytemuck::cast_slice_mut(row)));
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
            self.swap_dn_states();
            self.vout = (lg, am, rows);
            return Ok(());
        }
        let mut collected_rows: Option<(usize, Vec<f32>)> = None;
        if let Some(from) = self.collect_from.filter(|&f| f < bt as usize) {
            // Prefill tail for the MTP drafter: copy the residual rows `from..bt` into `e_tmp` (dead after the
            // layer loop), saving the 32 MiB a dedicated `rows_buf` would keep allocated.
            let cnt = bt as usize - from;
            rec.copy(&self.b.res, (from * hw) as u64, &self.b.e_tmp, 0, (cnt * hw) as u32);
            rec.barrier();
            collected_rows = Some((cnt, vec![0f32; cnt * hw]));
        }
        if want_logits {
            // Only the last token needs the head: move its residual into slot 0 and mix that single row.
            if bt > 1 {
                rec.copy(&self.b.res, ((bt - 1) * st * nn) as u64, &self.b.res, 0, st * nn);
                rec.barrier();
            }
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, 1);
            let o = &self.output;
            rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
            rec.barrier();
            laps[6] = t_start.elapsed().as_secs_f64(); // everything recorded
            let mut tr_ids = [0u32; 64 * 8];
            if self.want_h {
                self.h_last.resize(hw, 0.0);
            }
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = vec![
                (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut self.hidden)),
                (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.logits)),
            ];
            if let (Some((buf, _)), 1) = (&self.trace, bt) {
                reads.push((buf, 0, bytemuck::cast_slice_mut(&mut tr_ids)));
            }
            if self.want_h {
                reads.push((&self.b.res, 0, bytemuck::cast_slice_mut(&mut self.h_last)));
            }
            if let Some((_, rows)) = &mut collected_rows {
                reads.push((&self.b.e_tmp, 0, bytemuck::cast_slice_mut(rows)));
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
            if let Some((_, rows)) = collected_rows.take() {
                self.collected = rows;
            }
            if let (Some((_, f)), 1) = (&mut self.trace, bt) {
                use std::io::Write;
                for il in 0..n_layers {
                    let ids = &tr_ids[il * 8..il * 8 + 8];
                    let _ = writeln!(f, "{} {}", il, ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
                }
                let _ = f.flush();
            }
            laps[7] = t_start.elapsed().as_secs_f64(); // GPU ran the rest, logits read back
            if self.rba_cfg.prof && self.rba_active() && bt == 1 {
                self.rba_prof_steps += 1;
                if self.rba_prof_steps.is_multiple_of(32) {
                    self.log_rba_stats("decode");
                }
            }
            if let (Some((acc, cnt)), 1) = (&mut self.prof, bt) {
                for i in 0..8 {
                    acc[i] += laps[i];
                }
                *cnt += 1;
                if *cnt % 32 == 0 {
                    let n_exp_cfg = self.cpu.n_expert_used().0;
                    let (mut hits, mut misses) = (0u64, 0u64);
                    for l in &self.layers {
                        if let Some(c) = l.exp.as_ref().and_then(|e| e.cache.as_ref()) {
                            let (h, m) = c.stats(&self.ctx, n_exp_cfg);
                            hits += h;
                            misses += m;
                        }
                    }
                    if hits + misses > 0 {
                        eprintln!(
                            "expert cache: {:.1}% hits ({hits} hits, {misses} misses)",
                            hits as f64 * 100.0 / (hits + misses) as f64
                        );
                    }
                    if let Some(ds) = &self.disk_store {
                        let s = ds.stats();
                        let l2_tot = s.l2_hits + s.l3_reads;
                        if l2_tot > 0 {
                            eprintln!(
                                "disk store: L2 {:.1}% hits ({} hits, {} L3 NVMe reads, {:.1} MiB, {:.1} ms total; L2={} MiB, +{} grows / -{} shrinks)",
                                s.l2_hits as f64 * 100.0 / l2_tot as f64,
                                s.l2_hits,
                                s.l3_reads,
                                s.l3_bytes as f64 / (1024.0 * 1024.0),
                                s.l3_time_s * 1e3,
                                ds.l2_capacity_bytes() >> 20,
                                s.l2_grows,
                                s.l2_shrinks
                            );
                        }
                    }
                    let a = |i: usize| acc[i] / *cnt as f64 * 1e3;
                    let (d, bar) = (
                        ocak_vk::DISPATCHES.swap(0, std::sync::atomic::Ordering::Relaxed),
                        ocak_vk::BARRIERS.swap(0, std::sync::atomic::Ordering::Relaxed),
                    );
                    eprintln!("dispatches/token {:.0}, barriers/token {:.0}", d as f64 / 32.0, bar as f64 / 32.0);
                    eprintln!(
                        "prof/token ms: cpu-embed {:.2} | upload {:.2} | record {:.2} | gpu+readback {:.2} | total {:.2}",
                        a(0),
                        a(1) - a(0),
                        a(6) - a(1),
                        a(7) - a(6),
                        a(7)
                    );
                }
            }
            if std::env::var("OCAK_QWEN4_TOP").is_ok() {
                let l = &self.logits;
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + l.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top: Vec<String> = idx[..6].iter().map(|&i| format!("{i}:{:.3}", l[i] - lse)).collect();
                eprintln!("TOP pos={} {}", pos0 + tokens.len() - 1, top.join(" "));
                let h = &self.hidden;
                eprintln!("HID l2={:.4} {:?}", h.iter().map(|v| v * v).sum::<f32>().sqrt(), &h[..6]);
            }
        } else {
            match &mut collected_rows {
                Some((_, rows)) => rec.finish_and_read(&mut [(&self.b.e_tmp, 0, bytemuck::cast_slice_mut(rows))]),
                None => rec.finish_and_wait(),
            }
            .map_err(be)?;
            if let Some((_, rows)) = collected_rows.take() {
                self.collected = rows;
            }
        }
        Ok(())
    }
}

impl Drop for Qwen4VkExec {
    fn drop(&mut self) {
        if self.rba_cfg.prof && self.rba_active() {
            self.log_rba_stats("final");
        }
    }
}

impl Executor for Qwen4VkExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let n = self.cpu.n_expert_used().0;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for c in self.layers.iter().filter_map(|l| l.exp.as_ref().and_then(|e| e.cache.as_ref())) {
            c.add_to(&mut t, &self.ctx, n);
            any = true;
        }
        any.then_some(t)
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.cap)
    }
    fn reserve_context(&mut self, tokens: usize, fresh: bool) -> Result<(), EngineError> {
        let want = self.tier_for(tokens + 8);
        if want > self.cap {
            self.grow(want)?;
            if let Some(ds) = self.disk_store.as_mut() {
                ds.adapt_memory(true);
            }
            Ok(())
        } else if fresh && self.shrink_on && want < self.cap && !self.slot_mode() {
            self.shrink(want)?;
            if let Some(ds) = self.disk_store.as_mut() {
                ds.adapt_memory(true);
            }
            Ok(())
        } else if !self.slot_mode() && self.rba_tier != self.rba_tier_for_cap(self.cap) {
            if fresh {
                self.seq_written_pos = 0;
            }
            self.grow(self.cap)?;
            if let Some(ds) = self.disk_store.as_mut() {
                ds.adapt_memory(true);
            }
            Ok(())
        } else {
            self.adapt_memory(true, true)
        }
    }
    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        self.adapt_memory(true, true)
    }
    fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        // close_slot / abort_pending free their sequence state before the batch drains.
        // A remaining slot still owns KV; never force it out of slot mode.
        if !self.shrink_on || self.cap <= self.cap_base || self.slot_mode() {
            return None;
        }
        let base = self.tier_for(8); // same target as reserve_context(0, true)
        let grace_ms = idle_grace_ms(std::env::var("OCAK_QWEN4_IDLE_SHRINK_MS").ok().as_deref());
        (self.cap > base && grace_ms != 0).then_some((base, grace_ms))
    }
    fn name(&self) -> String {
        "Vulkan (qwen4exp)".into()
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, || None);
        }
        if self.slots[id].is_some() {
            return Ok(true);
        }
        if self.rba_active() {
            if let Err(e) = self.leave_rba_for_slots() {
                eprintln!("ocak: qwen4exp slot {id} could not leave RBA tier: {e}");
                return Ok(false);
            }
        }
        match self.new_seq(slot_cap0().min(self.max_ctx)) {
            Ok(set) => {
                if set.gtt {
                    eprintln!("ocak: qwen4exp slot {id} state is in GTT (VRAM full): its attention will be slower");
                }
                self.slots[id] = Some(set);
                Ok(true)
            }
            Err(e) => {
                eprintln!("ocak: qwen4exp slot {id} state not allocated: {e}");
                Ok(false)
            }
        }
    }

    // Saving and loading exchange buffer handles: `save` after a slot's prefill hands it the working set (and the
    // fresh set it was allocated with becomes the working one), `load` / `save` around a single-slot step swap its
    // set in and back out.
    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        let mut set = self
            .slots
            .get_mut(id)
            .and_then(Option::take)
            .ok_or_else(|| EngineError::Backend(format!("qwen4exp slot {id} not allocated")))?;
        self.swap_seq(&mut set);
        self.slots[id] = Some(set);
        Ok(())
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.slot_state_save(id)
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        if len == 0 || len > self.cap || self.rba_nvme.is_some() {
            return Ok(false);
        }
        let cap = len.next_multiple_of(16);
        if !crate::gpu_mem::host_has_room(self.parked_seq_bytes(cap)) {
            return Ok(false);
        }
        let Ok(mut set) = self.new_seq_in(cap, true, None) else {
            return Ok(false);
        };
        self.copy_seq(&set, true)?;
        set.cpu = self.cpu.state_clone();
        if self.parked.len() <= id {
            self.parked.resize_with(id + 1, || None);
        }
        self.parked[id] = Some((len, set));
        Ok(true)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        let Some((len, set)) = self.parked.get_mut(id).and_then(Option::take) else {
            return Ok(false);
        };
        self.ensure_cap(len + 1)?;
        self.copy_seq(&set, false)?;
        if let Some(store) = self.rba_nvme.as_mut() {
            // Parked sequence KV buffers reside in `set.full`; ingest them into `RbaNvmeStore`.
            let (_, _, _, n_kv, hd, _) = self.cpu.dims();
            let page_bytes = ocak_vk::kv_page_words(n_kv, hd) * 4;
            let live_pages = len.div_ceil(16);
            let last_partial = (len & 15) != 0;
            store.reset()?;
            let mut mig_buf = vec![0u8; 128 * page_bytes];
            let (mut full_i, mut nvme_fi) = (0usize, 0usize);
            for l in &self.layers {
                if let GMixer::Full { idx, .. } = &l.mixer {
                    let src_kv = &set.full[full_i].0;
                    full_i += 1;
                    if idx.is_some() {
                        let copy_pages = live_pages.min((src_kv.size() as usize) / page_bytes);
                        let mut p0 = 0usize;
                        while p0 < copy_pages {
                            let cnt = (copy_pages - p0).min(128);
                            let nbytes = cnt * page_bytes;
                            self.ctx
                                .download(src_kv, (p0 * page_bytes) as u64, &mut mig_buf[..nbytes])
                                .map_err(be)?;
                            let chunk_partial = last_partial && (p0 + cnt == copy_pages);
                            store.ingest_prefill_chunk(nvme_fi, p0 as u32, &mig_buf[..nbytes], cnt, page_bytes, chunk_partial)?;
                            p0 += cnt;
                        }
                        nvme_fi += 1;
                    }
                }
            }
        }
        let mut cpu = set.cpu;
        self.cpu.swap_state(&mut cpu);
        self.pending_mtp_warm.clear();
        self.mark_rba_inval(0);
        self.rba_last_pos = 0;
        self.seq_written_pos = len;
        self.rba_nvme_dense_synced.fill(0);
        self.rba_nvme_slice.fill(0);
        Ok(true)
    }

    fn drop_parked(&mut self, id: usize) {
        if let Some(p) = self.parked.get_mut(id) {
            *p = None;
        }
    }

    fn parked_bytes(&self) -> u64 {
        self.parked
            .iter()
            .flatten()
            .map(|(_, s)| {
                let b = |x: &Buffer| x.size();
                s.full
                    .iter()
                    .map(|(kv, ix)| b(kv) + ix.as_ref().map_or(0, |(r, p)| b(r) + b(p)))
                    .chain(s.lin.iter().map(|(c, m)| b(c) + b(m)))
                    .sum::<u64>()
                    + b(&s.pos3_all)
                    + b(&s.ple_hist)
            })
            .sum()
    }

    /// u64 history tokens, u64 buffer bytes, the history (for the PLE n-gram hash), then the buffers of `seq_parts`.
    fn save_sequence(&self, parked: Option<usize>, len: usize, out: &mut dyn std::io::Write) -> Result<bool, EngineError> {
        let io = |e: std::io::Error| EngineError::Backend(e.to_string());
        if len == 0 {
            return Ok(true);
        }
        let set = match parked {
            Some(id) => match self.parked.get(id) {
                Some(Some((_, s))) => Some(s),
                _ => return Ok(false),
            },
            None => None,
        };
        if len > set.map_or(self.cap, |s| s.cap) {
            return Ok(false);
        }
        let toks = set.map_or_else(|| self.cpu.cpu_snapshot().0, |s| s.cpu.toks.clone());
        let parts = self.seq_parts(set, len);
        let bytes: u64 = parts.iter().map(|p| p.1).sum();
        out.write_all(&(toks.len() as u64).to_le_bytes()).map_err(io)?;
        out.write_all(&bytes.to_le_bytes()).map_err(io)?;
        out.write_all(bytemuck::cast_slice(&toks)).map_err(io)?;
        let mut piece = vec![0u8; SEQ_PIECE];
        if let (None, Some(store)) = (set, self.rba_nvme.as_ref()) {
            let (_, _, _, n_kv, hd, _) = self.cpu.dims();
            let (_, idx_dim, _, kpool) = self.cpu.idx_params();
            let page_bytes = ocak_vk::kv_page_words(n_kv, hd) * 4;
            let kv_pages = len.div_ceil(16);
            let raw_ring = self.raw_ring_toks();
            let elem_bytes = self.pooled_elem_bytes();
            let mut page_buf = vec![0u8; page_bytes];
            let mut fi = 0usize;
            let write_buf = |buf: &Buffer, n: u64, piece: &mut [u8], out: &mut dyn std::io::Write| -> Result<(), EngineError> {
                for at in (0..n).step_by(SEQ_PIECE) {
                    let p = &mut piece[..(n - at).min(SEQ_PIECE as u64) as usize];
                    self.ctx.download(buf, at, p).map_err(be)?;
                    out.write_all(p).map_err(io)?;
                }
                Ok(())
            };
            for l in &self.layers {
                match &l.mixer {
                    GMixer::Full { kv, idx, .. } => {
                        if idx.is_some() {
                            for pg in 0..kv_pages as u32 {
                                store.read_page_snapshot(fi, pg, &mut page_buf)?;
                                out.write_all(&page_buf).map_err(io)?;
                            }
                            fi += 1;
                        } else {
                            write_buf(kv, (kv_pages * page_bytes) as u64, &mut piece, out)?;
                        }
                        if let Some(ix) = idx {
                            write_buf(&ix.raw, (len.min(raw_ring) * idx_dim * 4) as u64, &mut piece, out)?;
                            write_buf(
                                &ix.pooled,
                                (len.div_ceil(kpool.max(1)) * idx_dim * elem_bytes) as u64,
                                &mut piece,
                                out,
                            )?;
                        }
                    }
                    GMixer::Linear { conv_state, ssm_state, .. } => {
                        write_buf(conv_state, conv_state.size(), &mut piece, out)?;
                        write_buf(ssm_state, ssm_state.size(), &mut piece, out)?;
                    }
                }
            }
            write_buf(&self.b.pos3_all, (len * 12) as u64, &mut piece, out)?;
            write_buf(&self.b.ple_hist, self.b.ple_hist.size(), &mut piece, out)?;
        } else {
            for (buf, n) in parts {
                for at in (0..n).step_by(SEQ_PIECE) {
                    let p = &mut piece[..(n - at).min(SEQ_PIECE as u64) as usize];
                    self.ctx.download(buf, at, p).map_err(be)?;
                    out.write_all(p).map_err(io)?;
                }
            }
        }
        Ok(true)
    }

    fn sequence_len(&self, parked: Option<usize>) -> Option<usize> {
        match parked {
            Some(id) => self.parked.get(id)?.as_ref().map(|(_, s)| s.cpu.toks.len()),
            None => Some(self.cpu.cpu_snapshot().0.len()),
        }
    }

    fn load_sequence(&mut self, len: usize, from: &mut dyn std::io::Read) -> Result<bool, EngineError> {
        let io = |e: std::io::Error| EngineError::Backend(e.to_string());
        let mut head = [0u64; 2];
        from.read_exact(bytemuck::cast_slice_mut(&mut head)).map_err(io)?;
        let (n_toks, bytes) = (head[0], head[1]);
        if len == 0 || n_toks != len as u64 || n_toks > self.max_ctx as u64 {
            return Ok(false);
        }
        if bytes != self.seq_parts(None, len).iter().map(|p| p.1).sum::<u64>() {
            return Ok(false);
        }
        let mut toks = vec![0u32; n_toks as usize];
        from.read_exact(bytemuck::cast_slice_mut(&mut toks)).map_err(io)?;
        self.ensure_cap(len + 1)?;
        if len > self.cap {
            return Ok(false);
        }
        let mut piece = vec![0u8; SEQ_PIECE];
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let raw_ring = self.raw_ring_toks();
        let elem_bytes = self.pooled_elem_bytes();
        if let Some(store) = self.rba_nvme.as_mut() {
            let page_bytes = ocak_vk::kv_page_words(n_kv, hd) * 4;
            let kv_pages = len.div_ceil(16);
            let last_partial = (len & 15) != 0;
            let chunk_pages = 128usize;
            let mut kv_buf = vec![0u8; chunk_pages * page_bytes];
            let ctx = Arc::clone(&self.ctx);
            store.reset()?;
            let mut fi = 0usize;
            let read_upload = |buf: &Buffer, n: u64, piece: &mut [u8], from: &mut dyn std::io::Read| -> Result<(), EngineError> {
                for at in (0..n).step_by(SEQ_PIECE) {
                    let p = &mut piece[..(n - at).min(SEQ_PIECE as u64) as usize];
                    from.read_exact(p).map_err(io)?;
                    ctx.upload(buf, at, p).map_err(be)?;
                }
                Ok(())
            };
            for l in &self.layers {
                match &l.mixer {
                    GMixer::Full { kv, idx, .. } => {
                        if idx.is_some() {
                            let mut p0 = 0usize;
                            while p0 < kv_pages {
                                let cnt = (kv_pages - p0).min(chunk_pages);
                                let nbytes = cnt * page_bytes;
                                from.read_exact(&mut kv_buf[..nbytes]).map_err(io)?;
                                let chunk_partial = last_partial && (p0 + cnt == kv_pages);
                                store.ingest_prefill_chunk(fi, p0 as u32, &kv_buf[..nbytes], cnt, page_bytes, chunk_partial)?;
                                p0 += cnt;
                            }
                            fi += 1;
                        } else {
                            read_upload(kv, (kv_pages * page_bytes) as u64, &mut piece, from)?;
                        }
                        if let Some(ix) = idx {
                            read_upload(&ix.raw, (len.min(raw_ring) * idx_dim * 4) as u64, &mut piece, from)?;
                            read_upload(
                                &ix.pooled,
                                (len.div_ceil(kpool.max(1)) * idx_dim * elem_bytes) as u64,
                                &mut piece,
                                from,
                            )?;
                        }
                    }
                    GMixer::Linear { conv_state, ssm_state, .. } => {
                        read_upload(conv_state, conv_state.size(), &mut piece, from)?;
                        read_upload(ssm_state, ssm_state.size(), &mut piece, from)?;
                    }
                }
            }
            read_upload(&self.b.pos3_all, (len * 12) as u64, &mut piece, from)?;
            read_upload(&self.b.ple_hist, self.b.ple_hist.size(), &mut piece, from)?;
        } else {
            for (buf, n) in self.seq_parts(None, len) {
                for at in (0..n).step_by(SEQ_PIECE) {
                    let p = &mut piece[..(n - at).min(SEQ_PIECE as u64) as usize];
                    from.read_exact(p).map_err(io)?;
                    self.ctx.upload(buf, at, p).map_err(be)?;
                }
            }
        }
        // Only text conversations are kept, so every position's RoPE triple is the plain one, not one of the last sequence.
        self.cpu.reset_state();
        self.cpu.cpu_restore(toks, &[]);
        self.pending_mtp_warm.clear();
        self.mark_rba_inval(0);
        self.rba_last_pos = 0;
        self.seq_written_pos = len;
        self.rba_nvme_dense_synced.fill(0);
        Ok(true)
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(s) = self.slots.get_mut(id) {
            *s = None;
        }
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        self.run_slots(steps, None)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.pending_mtp_warm.clear();
        self.mtp_window.reset();
        self.cpu.reset_state();
        self.mark_rba_inval(0);
        self.rba_last_pos = 0;
        self.seq_written_pos = 0;
        self.rba_nvme_dense_synced.fill(0);
        self.rba_nvme_slice.fill(0);
        if let Some(store) = self.rba_nvme.as_mut() {
            store.reset()?;
        }
        self.ctx
            .upload(&self.b.ple_hist, 0, &vec![0u8; self.b.ple_hist.size() as usize])
            .map_err(be)?;
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let z = vec![0u8; st.size() as usize];
                    self.ctx.upload(st, 0, &z).map_err(be)?;
                }
            }
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.want_h = out.hidden && out.logits;
        let r = self.run(&[token], pos, out.logits);
        self.want_h = false;
        r
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_batch_until(tokens, pos0, page_table, out, None, &mut || false)
            .map(|_| ())
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self.verify(tokens, pos0, true)?.then(|| self.verify_rows()))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self
            .verify(tokens, pos0, false)?
            .then(|| (self.vout.1.clone(), self.verify_rows().1)))
    }

    fn recycle_logits(&mut self, rows: Vec<Vec<f32>>) {
        let room = (self.ver_cap + 1).saturating_sub(self.spare_logits.len());
        self.spare_logits
            .extend(rows.into_iter().filter(|r| r.len() == self.n_vocab).take(room));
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
        let (mut l, mut h) = self.verify_rows();
        let (l1, h1) = (l.pop().unwrap(), h.pop().unwrap());
        Ok(Some(([l.pop().unwrap(), l1], [h.pop().unwrap(), h1])))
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
        let mut h = self.verify_rows().1;
        let h1 = h.pop().unwrap();
        Ok(Some(([self.vout.1[0], self.vout.1[1]], [h.pop().unwrap(), h1])))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    /// State after verified token `k` (0-based): DeltaNet conv/SSM from the snapshots, the PLE history rebuilt from the
    /// chunk's normalized vectors. Nothing to do when `k` is the last verified token.
    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let bt = self.vout.1.len();
        if k + 1 >= bt {
            return Ok(());
        }
        if self.ver.is_none() {
            return Err(EngineError::Unsupported("no verify state".into()));
        }
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, _) = self.cpu.ssm_dims();
        let vhu = vh as u32;
        let merge_ba = bt < 16 && sd.is_multiple_of(32);
        // The CPU history still holds the rejected verify tokens; an export before the next forward must not see them.
        self.cpu.cpu_drop_last(bt - k - 1);
        let rollback_pos = self.verify_pos0 + k + 1;
        self.mark_rba_inval((rollback_pos >> 4) as u32);
        self.rba_last_pos = rollback_pos;
        self.seq_written_pos = rollback_pos;
        for s in &mut self.rba_nvme_dense_synced {
            *s = (*s).min((rollback_pos >> 4) as u32);
        }
        if let Some(store) = self.rba_nvme.as_mut() {
            store.rollback_to(rollback_pos)?;
        }
        let v = self.ver.as_ref().unwrap();
        let mut rec = self.ctx.try_begin().map_err(be)?;
        let mut li = 0;
        for l in &self.layers {
            if let GMixer::Linear {
                conv_state,
                ssm_state,
                dt_bias,
                a,
                ..
            } = &l.mixer
            {
                let (cs, ss) = (conv_state.size(), ssm_state.size());
                rec.copy_buf_region(&v.snaps[li].0, k as u64 * cs, conv_state, 0, cs);
                if v.dblbuf && merge_ba {
                    // Replay k+1 tokens from `v.snaps[li].1` (previous committed state) into `ssm_state`.
                    let ab_stride = if merge_ba { 2 * vhu } else { 0 };
                    rec.deltanet_step_batch_ext(
                        &v.snaps[li].2,
                        &v.snaps[li].3,
                        &v.snaps[li].3,
                        dt_bias,
                        a,
                        &v.snaps[li].1,
                        &self.b.dn_out,
                        kh as u32,
                        vhu,
                        sd as u32,
                        eps,
                        (k + 1) as u32,
                        Some((ssm_state, u32::MAX)),
                        ab_stride,
                    );
                } else {
                    rec.copy_buf_region(&v.snaps[li].1, k as u64 * ss, ssm_state, 0, ss);
                }
                li += 1;
            }
        }
        if self.ple_layer.is_some() {
            let (n, streams, _, _, _, _) = self.cpu.dims();
            let rb = (n * streams * 4) as u64;
            let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as u64;
            let m = k as u64 + 1; // chunk rows kept
            let b = &self.b;
            if m >= hl {
                rec.copy_buf_region(&b.ple_nrm, (m - hl) * rb, &b.ple_hist, 0, hl * rb);
            } else {
                let keep = (hl - m) * rb;
                rec.copy_buf_region(&v.ple_snap, m * rb, &b.ple_tmp, 0, keep);
                rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
                rec.copy_buf_region(&b.ple_nrm, 0, &b.ple_hist, keep, m * rb);
            }
        }
        rec.finish_and_wait().map_err(be)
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

    fn copies_beside_self_drafts(&self) -> bool {
        true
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
        // Allocated now, sized for the drafts the engine will use, so a shortage turns speculation off at load
        // instead of pushing buffers out of VRAM at the first verify.
        let cap_max = self.max_verify_drafts();
        self.ver_cap = want_drafts.clamp(1, cap_max);
        if let Err(e) = self.ensure_ver(self.ver_cap) {
            eprintln!("ocak: qwen4exp verify state not allocated ({e}); speculation off");
            self.ver_cap = 0;
        }
        self.ver_cap
    }

    fn mtp_hidden(&self) -> &[f32] {
        &self.h_last
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let out = Out {
            logits: true,
            hidden: true,
        };
        self.forward_batch_until(tokens, pos0, page_table, out, Some(tail), &mut || false)
            .map(|(_, rows)| rows)
    }

    /// Every chunk is waited for and leaves the KV, the recurrent states and the token history at its last token, so a
    /// prompt can end after any of them.
    fn forward_batch_until(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
        out: Out,
        tail: Option<usize>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, Vec<Vec<f32>>), EngineError> {
        let total = tokens.len();
        if tail.is_none() && std::env::var("OCAK_QWEN4_NOBATCH").is_ok() {
            for (i, &t) in tokens.iter().enumerate() {
                self.run(&[t], pos0 + i, out.logits && i + 1 == total)?;
            }
            return Ok((total, Vec::new()));
        }
        let hw = {
            let (n, streams, _, _, _, _) = self.cpu.dims();
            n * streams
        };
        let from = total.saturating_sub(tail.unwrap_or(0));
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); total];
        let lent = self.lend_for(total)?;
        let mut at = 0;
        let mut r = Ok(());
        while at < total {
            if at > 0 && stop() {
                break;
            }
            let end = (at + self.pb).min(total);
            let last = end == total;
            self.collect_from = (end > from).then(|| from.max(at) - at);
            self.want_h = last && out.hidden && out.logits;
            r = self
                .keep_before(pos0 + at..pos0 + end)
                .and_then(|()| self.run(&tokens[at..end], pos0 + at, last && out.logits));
            let f = self.collect_from.take();
            self.want_h = false;
            if r.is_err() {
                break;
            }
            if let Some(f) = f {
                for (i, row) in self.collected.chunks(hw).enumerate() {
                    rows[at + f + i] = row.to_vec();
                }
            }
            if !last {
                r = self.snap_between(pos0 + end, pos0 + (end + self.pb).min(total));
                if r.is_err() {
                    break;
                }
            }
            at = end;
        }
        // No short call follows a prompt that ended early, so the lent VRAM goes back here.
        if lent && at < total {
            self.unlend(false)?;
        }
        r.map(|()| (at, rows))
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb_base
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.delta = delta;
        self.cpu.set_delta(delta);
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.forward_image_batch(&[embd], &[deepstack.to_vec()], pos, &[rope], page_table, out)
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        let img = ImageRows { embds, deepstack, rope };
        self.check_image(embds, deepstack, rope)?;
        let mut at = 0;
        while at < embds.len() {
            let end = (at + self.pb).min(embds.len());
            self.run_image(&img, at..end, None, pos0, page_table, out)?;
            at = end;
        }
        Ok(())
    }

    /// Whole-sequence state for prefix reuse: token history, PLE conv history, DeltaNet conv/SSM states, and the raw
    /// indexer keys of the unfinished block.
    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let (toks, _) = self.cpu.cpu_snapshot();
        let mut hist = vec![0f32; self.linear_state_sizes().0];
        if !hist.is_empty() {
            self.ctx
                .download(&self.b.ple_hist, 0, bytemuck::cast_slice_mut(&mut hist))
                .map_err(be)?;
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&toks));
        out.extend_from_slice(&(hist.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&hist));
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let at = out.len();
                    out.resize(at + st.size() as usize, 0u8);
                    self.ctx.download(st, 0, &mut out[at..]).map_err(be)?;
                }
            }
        }
        for (raw, from, n) in self.raw_blocks(toks.len()) {
            let at = out.len();
            out.resize(at + n, 0u8);
            self.ctx.download(raw, from, &mut out[at..]).map_err(be)?;
        }
        Ok(Some(out))
    }

    fn keep_linear_state(&mut self, at: Option<usize>) -> Option<(usize, Vec<u8>)> {
        self.keep_at = at;
        self.kept.take()
    }

    fn plan_linear_snaps(&mut self, plan: Option<crate::linear_snaps::SnapPlan>) {
        self.snaps.clear();
        self.snap_plan = plan;
    }

    fn take_linear_snaps(&mut self) -> Vec<(usize, bool, Vec<u8>)> {
        self.snap_plan = None;
        std::mem::take(&mut self.snaps)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.pending_mtp_warm.clear();
        // Check the sizes before touching anything.
        let (hist, device) = self.linear_state_sizes();
        let Some((toks, hist, states)) = split_linear_state(data, hist, device) else {
            return Ok(false);
        };
        let mut at = 0;
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let sz = st.size() as usize;
                    self.ctx.upload(st, 0, &states[at..at + sz]).map_err(be)?;
                    at += sz;
                }
            }
        }
        for (raw, from, n) in self.raw_blocks(toks.len()) {
            self.ctx.upload(raw, from, &states[at..at + n]).map_err(be)?;
            at += n;
        }
        if !hist.is_empty() {
            self.ctx.upload(&self.b.ple_hist, 0, bytemuck::cast_slice(&hist)).map_err(be)?;
        }
        let n_toks = toks.len();
        self.cpu.cpu_restore(toks, &[]);
        if n_toks < self.seq_written_pos {
            let p_lo = (n_toks >> 4) as u32;
            self.seq_written_pos = n_toks;
            if self.rba_active() {
                self.mark_rba_inval(p_lo);
                self.rba_last_pos = n_toks;
                if let Some(store) = self.rba_nvme.as_mut() {
                    store.rollback_to(n_toks)?;
                }
                self.rba_nvme_dense_synced.fill(0);
            }
        }
        Ok(true)
    }

    fn linear_state_fits(&self, data: &[u8], len: usize) -> bool {
        let (hist, device) = self.linear_state_sizes();
        split_linear_state(data, hist, device).is_some_and(|(toks, ..)| toks.len() == len)
    }

    fn logits(&self) -> &[f32] {
        &self.logits[..self.n_vocab]
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

/// One card's part of a model split over several (`split::SplitExec`).
impl Part for Qwen4VkExec {
    fn run_verify(
        &mut self,
        tokens: &[u32],
        rows: Option<&[f32]>,
        pos0: usize,
        _page_table: &[u32],
        greedy: bool,
    ) -> Result<Option<Verified>, EngineError> {
        if !self.verify_from(tokens, rows, pos0, !greedy)? {
            return Ok(None);
        }
        if !self.is_last {
            return Ok(Some(Verified::default()));
        }
        let (logits, hiddens) = self.verify_rows();
        Ok(Some(Verified {
            best: self.vout.1.clone(),
            logits,
            hiddens,
        }))
    }

    fn can_verify(&mut self, n: usize) -> bool {
        (2..=self.ver_cap + 1).contains(&n) && self.ensure_ver(self.ver_cap).is_ok()
    }

    fn check_image(&self, embds: &[&[f32]], _deepstack: &[Vec<&[f32]>], rope: &[[i32; 3]]) -> Result<(), EngineError> {
        if embds.len() != rope.len() || embds.is_empty() {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        Ok(())
    }

    fn image_rows(&self, _n: usize) -> Result<usize, EngineError> {
        Ok(self.pb)
    }

    fn linear_images(&self) -> bool {
        true // a batch of one row is fine
    }

    fn run_image(
        &mut self,
        img: &ImageRows<'_>,
        part: Range<usize>,
        rows: Option<&[f32]>,
        pos0: usize,
        _page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        let hist_tok = self.cpu.image_token();
        let mut inputs = Vec::with_capacity(part.len());
        for (i, k) in part.clone().enumerate() {
            inputs.push(Inp {
                emb: match rows {
                    Some(r) => self.handed_row(r, i)?,
                    None => img.embds[k].to_vec(),
                },
                hist_tok,
                rope: img.rope[k],
            });
        }
        self.run_inputs(&inputs, pos0 + part.start, part.end == img.embds.len() && out.logits)
    }

    fn takes_slots(&self, slots: &[SlotStep<'_>]) -> bool {
        slots.iter().all(|s| matches!(self.slots.get(s.rec_slot), Some(Some(_))))
    }

    fn run_slots(&mut self, steps: &[SlotStep<'_>], rows: Option<&[f32]>) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if steps.is_empty() || !self.takes_slots(steps) {
            return Ok(None);
        }
        for s in steps {
            self.ensure_slot_cap(s.rec_slot, s.pos + 8)?;
        }
        self.ensure_row_scratch()?;
        let nv = self.n_vocab;
        let mut out = Vec::with_capacity(steps.len());
        // The VRAM expert caches of host-resident layers serve up to `MAX_IDS_LIMIT` routed ids per step, limited by
        // the smallest cache's slot count: a group wider than that would read those layers' experts over PCIe
        // (8 rows uncached: ~170 ms per step instead of ~2 x 22 ms). Without any cache, keep the 32-id grouping.
        let n_used = self.cpu.n_expert_used().1.max(1);
        let cache_slots = self
            .layers
            .iter()
            .filter_map(|l| l.exp.as_ref()?.cache.as_ref())
            .map(|c| c.slots as usize)
            .min()
            .unwrap_or(crate::expert_cache::MAX_IDS);
        let max_ids = crate::expert_cache::MAX_IDS_LIMIT.min(cache_slots);
        let group_rows = (max_ids / n_used).clamp(1, MAX_ROWS.min(self.pb));
        let mut handed = Vec::new();
        for (g, group) in steps.chunks(group_rows).enumerate() {
            self.rows = group
                .iter()
                .map(|s| RowSeq {
                    slot: s.rec_slot,
                    pos: s.pos,
                    rope: (s.pos as i64 + s.rope_delta) as i32,
                })
                .collect();
            let mut inputs = Vec::with_capacity(group.len());
            for (i, (s, r)) in group.iter().zip(&self.rows).enumerate() {
                inputs.push(Inp {
                    emb: match rows {
                        Some(rows) => self.handed_row(rows, g * group_rows + i)?,
                        None => self.cpu.embed_row(s.token),
                    },
                    hist_tok: s.token,
                    rope: [r.rope; 3],
                });
            }
            let r = self.run_inputs(&inputs, 0, true);
            self.rows.clear();
            r?;
            if !self.is_last {
                handed.extend_from_slice(&self.handed);
                continue;
            }
            out.extend(self.row_logits.chunks_exact(nv).take(group.len()).map(<[f32]>::to_vec));
        }
        if !self.is_last {
            self.handed = handed;
        }
        Ok(Some(out))
    }

    fn run_part(
        &mut self,
        tokens: &[u32],
        rows: Option<&[f32]>,
        pos: usize,
        _page_table: &[u32],
        out: Out,
        _argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        self.want_h = out.hidden && out.logits;
        let r = self.run_from(tokens, rows, pos, out.logits);
        self.want_h = false;
        r.map(|()| None)
    }

    fn has_argmax(&self) -> bool {
        false
    }

    fn run_last(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos: usize,
        page_table: &[u32],
        out: Out,
        collect: Option<&mut Vec<Vec<f32>>>,
        tail: usize,
    ) -> Result<(), EngineError> {
        let from = tokens.len() - tail.min(tokens.len());
        self.collect_from = collect.is_some().then_some(from);
        let r = self.run_part(tokens, Some(rows), pos, page_table, out, false);
        self.collect_from = None;
        r?;
        if let Some(all) = collect {
            let (n, streams, _, _, _, _) = self.cpu.dims();
            all.resize_with(all.len() + from, Vec::new);
            all.extend(self.collected.chunks(n * streams).map(<[f32]>::to_vec));
        }
        Ok(())
    }

    fn part_logits(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos: usize,
        _page_table: &[u32],
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        for (i, &t) in tokens.iter().enumerate() {
            let row = self.handed_row(rows, i)?;
            self.run_from(&[t], Some(&row), pos + i, true)?;
            f(pos + i, self.logits());
        }
        Ok(())
    }

    fn hand_over(&mut self) -> &mut Vec<f32> {
        &mut self.handed
    }

    fn batch_rows(&self, _pos: usize) -> usize {
        self.pb
    }

    fn device_name(&self) -> String {
        self.ctx.device_name().to_string()
    }

    fn begin_prompt(&mut self, tokens: usize) -> Result<(), EngineError> {
        self.lend_for(tokens).map(|_| ())
    }

    fn prompt_failed(&mut self) {
        if self.lent > 0 {
            if let Err(e) = self.unlend(false) {
                eprintln!("ocak: qwen4exp: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::{Executor, Out};

    #[test]
    fn idle_grace_defaults_and_zero_override() {
        assert_eq!(idle_grace_ms(None), 30_000);
        assert_eq!(idle_grace_ms(Some("invalid")), 30_000);
        assert_eq!(idle_grace_ms(Some(" 0 ")), 0);
        assert_eq!(idle_grace_ms(Some("1500")), 1500);
    }

    fn model() -> Option<Arc<GgufFile>> {
        let p = std::env::var("OCAK_QWEN4_TEST_MODEL").ok()?;
        Some(Arc::new(GgufFile::open(p).ok()?))
    }

    fn argmax(l: &[f32]) -> usize {
        (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
    }

    /// Largest difference over the 16 highest logits of `b` (the full-vocabulary maximum is dominated by noise on
    /// tokens that never matter).
    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        let mut idx: Vec<usize> = (0..b.len()).collect();
        idx.sort_by(|&x, &y| b[y].total_cmp(&b[x]));
        idx[..16].iter().map(|&i| (a[i] - b[i]).abs()).fold(0.0, f32::max)
    }

    /// Verify chunks reproduce sequential single-token decoding, and restoring to a rollback point leaves the state a
    /// sequential run would have (needs OCAK_QWEN4_TEST_MODEL, a GPU and several GiB).
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn verify_matches_sequential_and_rolls_back() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 2048).unwrap();
        let prompt: Vec<u32> = vec![
            760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
        ];
        let chunk: [u32; 3] = [9564, 13, 561];
        let alt: u32 = 11751;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let n = prompt.len();
        let pt: Vec<u32> = Vec::new();

        // Reference: sequential.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let mut seq = Vec::new();
        for (i, &t) in chunk.iter().enumerate() {
            ex.forward(t, n + i, &pt, out).unwrap();
            seq.push(ex.logits().to_vec());
        }
        // Reference for the rollback case: after chunk[0], chunk[1], then `alt`.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        ex.forward_batch(&chunk[..2], n, &pt, out).unwrap();
        ex.forward(alt, n + 2, &pt, out).unwrap();
        let seq_alt = ex.logits().to_vec();

        // Plain batched forward of the same chunk (the prefill path): the noise floor of batching.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        ex.forward_batch(&chunk, n, &pt, out).unwrap();
        eprintln!("plain batch vs sequential, last row: {:.4}", maxdiff(ex.logits(), &seq[2]));
        let ex_batch_last = ex.logits().to_vec();

        // Verify chunk.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let (ls, _hs) = ex.forward_verify_logits(&chunk, n, &pt).unwrap().expect("verify supported");
        // The last row is exactly the plain batched forward; earlier rows differ from it only by batch-width noise.
        for i in 0..3 {
            let d = maxdiff(&ls[i], &seq[i]);
            eprintln!("row {i}: max |diff| {d:.4}, argmax {} vs {}", argmax(&ls[i]), argmax(&seq[i]));
        }
        for i in 0..3 {
            assert_eq!(ex.vout.1[i] as usize, argmax(&ls[i]), "device argmax of row {i}");
        }
        assert!(
            maxdiff(&ls[2], ex_batch_last.as_slice()) < 1e-3,
            "verify differs from the plain batch"
        );
        // Roll back to the state after chunk[1], then continue with `alt`.
        ex.restore_recurrent_to(1).unwrap();
        ex.forward(alt, n + 2, &pt, out).unwrap();
        let d = maxdiff(ex.logits(), &seq_alt);
        eprintln!("after rollback: max |diff| {d:.4}");
        assert!(d < 0.5, "rollback state diverges: {d}");
    }

    /// A state taken inside an indexer block, then more tokens than the ring of raw keys holds: the block comes out the same
    /// when the sequence goes on from that state.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn resumed_state_completes_its_indexer_block() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 16384).unwrap();
        let (_, dim, _, kpool) = ex.cpu.idx_params();
        let p = 5 * kpool + kpool / 2 + 3;
        let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7919 + seed * 104729) % 60000).collect() };
        let (start, other, next) = (toks(p, 1), toks(ex.raw_ring_toks() + 2 * kpool, 2), toks(3 * kpool, 3));
        let out = Out {
            logits: true,
            hidden: false,
        };
        let bytes = dim * ex.pooled_elem_bytes();
        let block = |ex: &Qwen4VkExec| -> Vec<Vec<u8>> {
            let full = ex.layers.iter().filter_map(|l| match &l.mixer {
                GMixer::Full { idx: Some(ix), .. } => Some(&ix.pooled),
                _ => None,
            });
            full.map(|b| {
                let mut row = vec![0u8; bytes];
                ex.ctx.download(b, (p / kpool * bytes) as u64, &mut row).unwrap();
                row
            })
            .collect()
        };
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&start, 0, &[], out).unwrap();
        let state = ex.export_linear_state().unwrap().unwrap();
        ex.forward_batch(&next, p, &[], out).unwrap();
        let (want, logits) = (block(&ex), ex.logits().to_vec());
        ex.forward_batch(&other, p + next.len(), &[], out).unwrap();
        assert!(ex.import_linear_state(&state).unwrap());
        ex.forward_batch(&next, p, &[], out).unwrap();
        assert!(
            !want.is_empty() && want == block(&ex),
            "the block was pooled from other tokens' keys"
        );
        assert!(maxdiff(ex.logits(), &logits) < 1e-3);
    }

    /// Multi-slot handover and concurrent decode when the NVMe RBA tier is enabled:
    /// 1) A live sparse sequence prefilled + decoded on the solo NVMe tier hands over cleanly into a slot
    ///    by materializing its KV pages into real buffers and disabling NVMe while slots are active;
    /// 2) Four concurrent sequences (including one growing past its initial 2048-token slot capacity and
    ///    one sparse 2300-token sequence) reproduce solo NVMe logits across batched and single-slot steps;
    /// 3) Once all slots close, `reserve_context` cleanly re-engages the NVMe tier for subsequent solo runs.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn nvme_multi_slot_handover_matches_solo() {
        let Some(g) = model() else { return };
        let rba_cfg = crate::rba_kv::RbaConfig {
            mode: crate::rba_kv::RbaMode::Force,
            cold_mode: crate::rba_nvme::RbaColdMode::Nvme,
            pages: crate::rba_kv::RBA_DEFAULT_PAGES,
            prefill_slice: crate::rba_kv::RBA_DEFAULT_PREFILL_SLICE,
            prof: false,
            vram: 0,
        };
        let mut ex = Qwen4VkExec::new_with_rba(g, 4096, rba_cfg).unwrap();
        assert_eq!(ex.rba_tier, crate::rba_kv::RbaTier::Nvme);
        assert!(ex.rba_nvme.is_some());
        ex.pb_lend = 0;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let mk = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7919 + seed * 104729) % 60000).collect() };
        let prompts = [mk(40, 1), mk(2300, 2), mk(17, 3), mk(2036, 4)];
        let steps = 8;
        let teach = |p: usize, t: usize| 3000 + (p as u32 * 977 + t as u32 * 131) % 30000;

        // Solo reference on the NVMe tier.
        let mut solo: Vec<Vec<Vec<f32>>> = Vec::new();
        for (pi, p) in prompts.iter().enumerate() {
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let mut ls = vec![ex.logits().to_vec()];
            for t in 0..steps {
                ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                ls.push(ex.logits().to_vec());
            }
            solo.push(ls);
        }

        // Hand over a live sparse solo NVMe sequence (prompts[1], 2300 + 1 tokens) directly into slot 1.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompts[1], 0, &pt, out).unwrap();
        assert!(maxdiff(ex.logits(), &solo[1][0]) < 1e-3, "live solo NVMe prefill differs");
        ex.forward(teach(1, 0), prompts[1].len(), &pt, out).unwrap();
        assert!(maxdiff(ex.logits(), &solo[1][1]) < 1e-3, "live solo NVMe t=0 differs");
        assert!(ex.rba_nvme.is_some());
        assert!(ex.slot_state_alloc(1).unwrap());
        assert_eq!(ex.rba_tier, crate::rba_kv::RbaTier::Off);
        assert!(ex.rba_nvme.is_none());
        ex.slot_state_save(1).unwrap();

        // Prefill + step t=0 for the other three slots while NVMe remains off.
        for pi in [0usize, 2, 3] {
            assert!(ex.slot_state_alloc(pi).unwrap());
            assert_eq!(ex.rba_tier, crate::rba_kv::RbaTier::Off);
            assert!(ex.rba_nvme.is_none());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(&prompts[pi], 0, &pt, out).unwrap();
            assert!(maxdiff(ex.logits(), &solo[pi][0]) < 1e-3, "slot {pi} prefill differs");
            ex.forward(teach(pi, 0), prompts[pi].len(), &pt, out).unwrap();
            assert!(maxdiff(ex.logits(), &solo[pi][1]) < 1e-3, "slot {pi} t=0 differs");
            ex.slot_state_save(pi).unwrap();
        }

        // Step all 4 slots concurrently (t=1..steps), mixing batched multi-slot and single-slot steps.
        let mut worst = 0f32;
        for t in 1..steps {
            assert_eq!(ex.rba_tier, crate::rba_kv::RbaTier::Off);
            assert!(ex.rba_nvme.is_none());
            if t == 3 {
                for (pi, p) in prompts.iter().enumerate() {
                    ex.slot_state_load(pi).unwrap();
                    ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                    ex.slot_state_save(pi).unwrap();
                    let d = maxdiff(ex.logits(), &solo[pi][t + 1]);
                    assert!(d < 1e-3, "t={t} slot {pi} (single) differs: {d}");
                }
                continue;
            }
            let st: Vec<SlotStep<'_>> = prompts
                .iter()
                .enumerate()
                .map(|(pi, p)| SlotStep {
                    token: teach(pi, t),
                    pos: p.len() + t,
                    page_table: &pt,
                    rec_slot: pi,
                    rope_delta: 0,
                    swa_lease: 0,
                })
                .collect();
            let ls = ex.forward_multi_slot(&st).unwrap().expect("multi-slot supported");
            for (pi, l) in ls.iter().enumerate() {
                let d = maxdiff(l, &solo[pi][t + 1]);
                worst = worst.max(d);
                eprintln!(
                    "t={t} slot {pi}: max |diff| {d:.4}, argmax {} vs {}",
                    argmax(l),
                    argmax(&solo[pi][t + 1])
                );
                assert_eq!(argmax(l), argmax(&solo[pi][t + 1]), "argmax differs at t={t} slot {pi}");
            }
        }
        assert!(worst < 0.5, "NVMe multi-slot logits diverge: {worst}");

        // Drain all slots and confirm the solo path re-enables the NVMe tier cleanly.
        for pi in 0..prompts.len() {
            ex.slot_state_free(pi);
        }
        ex.reserve_context(256, true).unwrap();
        assert_eq!(ex.rba_tier, crate::rba_kv::RbaTier::Nvme);
        assert!(ex.rba_nvme.is_some());
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompts[0], 0, &pt, out).unwrap();
        ex.forward(teach(0, 0), prompts[0].len(), &pt, out).unwrap();
        assert!(maxdiff(ex.logits(), &solo[0][1]) < 1e-3, "post-slot solo NVMe differs");
    }

    /// Multi-slot decode reproduces solo decode: four sequences prefilled into slots, then stepped together with
    /// teacher-forced tokens, plus single-slot load/forward/save steps. Bit-identical while every routed-expert layer
    /// runs on the GPU (CPU-placed layers batch the rows and differ by rounding).
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn multi_slot_matches_solo() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 4096).unwrap();
        // Keep chunk sizes identical between solo and slot prefills (slot_mode disables pb_lend).
        ex.pb_lend = 0;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let mk = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7919 + seed * 104729) % 60000).collect() };
        // The 2036-token one crosses its slot's first capacity (2048) while decoding; the 2300-token one decodes with
        // sparse attention.
        let prompts = [mk(40, 1), mk(2300, 2), mk(17, 3), mk(2036, 4)];
        let steps = 8;
        let teach = |p: usize, t: usize| 3000 + (p as u32 * 977 + t as u32 * 131) % 30000;
        // Solo reference.
        let mut solo: Vec<Vec<Vec<f32>>> = Vec::new();
        for (pi, p) in prompts.iter().enumerate() {
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let mut ls = vec![ex.logits().to_vec()];
            for t in 0..steps {
                ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                ls.push(ex.logits().to_vec());
            }
            solo.push(ls);
        }
        // Slots: prefill each through the working state, as the engine does.
        for (pi, p) in prompts.iter().enumerate() {
            assert!(ex.slot_state_alloc(pi).unwrap());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let d = maxdiff(ex.logits(), &solo[pi][0]);
            eprintln!("slot {pi} prefill: max |diff| {d:.4}");
            assert!(d < 1e-3, "prefill differs");
            ex.slot_state_save(pi).unwrap();
        }
        let mut worst = 0f32;
        for t in 0..steps {
            if t == 3 {
                // One single-slot step per sequence through load / forward / save.
                for (pi, p) in prompts.iter().enumerate() {
                    ex.slot_state_load(pi).unwrap();
                    ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                    ex.slot_state_save(pi).unwrap();
                    let d = maxdiff(ex.logits(), &solo[pi][t + 1]);
                    eprintln!("t={t} slot {pi} (single): max |diff| {d:.4}");
                    assert!(d < 1e-3, "single-slot step differs");
                }
                continue;
            }
            let st: Vec<SlotStep<'_>> = prompts
                .iter()
                .enumerate()
                .map(|(pi, p)| SlotStep {
                    token: teach(pi, t),
                    pos: p.len() + t,
                    page_table: &pt,
                    rec_slot: pi,
                    rope_delta: 0,
                    swa_lease: 0,
                })
                .collect();
            let ls = ex.forward_multi_slot(&st).unwrap().expect("multi-slot supported");
            for (pi, l) in ls.iter().enumerate() {
                let d = maxdiff(l, &solo[pi][t + 1]);
                worst = worst.max(d);
                eprintln!(
                    "t={t} slot {pi}: max |diff| {d:.4}, argmax {} vs {}",
                    argmax(l),
                    argmax(&solo[pi][t + 1])
                );
                assert_eq!(argmax(l), argmax(&solo[pi][t + 1]), "argmax differs at t={t} slot {pi}");
            }
        }
        assert!(worst < 0.5, "multi-slot logits diverge: {worst}");
    }

    /// Decode throughput of 1, 2, 4 and 8 sequences stepped together through `forward_multi_slot`.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn multi_slot_throughput() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 4096).unwrap();
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let n0 = 300;
        for id in 0..8 {
            let p: Vec<u32> = (0..n0 as u32).map(|i| 1000 + (i * 7919 + id * 104729) % 60000).collect();
            assert!(ex.slot_state_alloc(id as usize).unwrap());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(&p, 0, &pt, out).unwrap();
            ex.slot_state_save(id as usize).unwrap();
        }
        let set = ex.slots[1].as_ref().unwrap();
        let bytes: u64 = set
            .full
            .iter()
            .map(|(kv, ix)| kv.size() + ix.as_ref().map_or(0, |(r, p)| r.size() + p.size()))
            .sum::<u64>()
            + set.lin.iter().map(|(c, s)| c.size() + s.size()).sum::<u64>()
            + set.pos3_all.size()
            + set.ple_hist.size();
        eprintln!("slot state at {} tokens: {} MiB", set.cap, bytes >> 20);
        // Every step rewrites position `n0` (the timing only needs the work, not a coherent sequence).
        for n in [1usize, 2, 4, 8, 1, 2, 4, 8] {
            let reps = 30;
            let t0 = std::time::Instant::now();
            for r in 0..reps {
                let st: Vec<SlotStep<'_>> = (0..n)
                    .map(|i| SlotStep {
                        token: 2000 + (r as u32 * 31 + i as u32 * 977) % 40000,
                        pos: n0,
                        page_table: &pt,
                        rec_slot: i,
                        rope_delta: 0,
                        swa_lease: 0,
                    })
                    .collect();
                ex.forward_multi_slot(&st).unwrap().unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("slots={n}: {ms:.2} ms/step, {:.1} tok/s aggregate", n as f64 * 1e3 / ms);
        }
    }

    /// Acceptance of the MTP head on plain prose (needs OCAK_QWEN4_TEST_MODEL with a sibling mtp-*.gguf).
    #[test]
    #[ignore = "needs a Qwen4 GGUF and its MTP file"]
    fn mtp_draft_acceptance() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 2048).unwrap();
        assert!(ex.native_mtp(), "no MTP head attached");
        let prompt: Vec<u32> = vec![
            623, 279, 3988, 6353, 279, 2235, 7397, 4600, 14428, 1441, 310, 279, 54517, 11, 1332, 780, 2526, 14882, 28260, 364, 1384, 13,
            1216, 12689, 1086, 279, 61789, 11, 14943, 974, 494, 279, 26655, 11, 321, 14936, 279, 6797, 9704, 888, 279, 11012, 2919, 1345,
            500, 346, 68042, 4086, 806, 3294, 13,
        ];
        let n = prompt.len();
        let pt: Vec<u32> = Vec::new();
        ex.reset_recurrent().unwrap();
        let rows = ex.forward_batch_collect_hiddens_tail(&prompt, 0, &pt, 256).unwrap();
        assert_eq!(rows.len(), n);
        assert_eq!(ex.mtp_warm(&rows[..n - 1], &prompt[1..], 0).unwrap(), n - 1);
        let mut h = ex.mtp_hidden().to_vec();
        assert_eq!(h.len(), rows[n - 1].len());
        let mut tok = argmax(ex.logits()) as u32;
        let (mut hit, mut total) = (0, 0);
        let mut text = vec![tok];
        for step in 0..60 {
            let pos = n + step; // position of `tok`
            let d = ex.mtp_draft(Some(&h), tok, pos - 1).unwrap();
            ex.forward(
                tok,
                pos,
                &pt,
                Out {
                    logits: true,
                    hidden: true,
                },
            )
            .unwrap();
            let next = argmax(ex.logits()) as u32;
            h = ex.mtp_hidden().to_vec();
            total += 1;
            hit += usize::from(d == next);
            tok = next;
            text.push(tok);
        }
        eprintln!("MTP draft acceptance: {hit}/{total}; tokens {text:?}");
        assert!(hit * 10 >= total * 3, "acceptance {hit}/{total} is implausibly low");
    }

    #[test]
    fn plan_picks_disk_cached_on_8gb_vram_16gb_ram() {
        // Simulated Qwen4 GSQ-RCO-IQ3_S: 40 layers x 312 MiB = 12.19 GiB experts, 256 experts/layer.
        let lbytes = vec![312u64 << 20; 40];
        let vram_budget = 3622u64 << 20;
        let gtt_budget = 3500u64 << 20;
        let pi = PlanInputs::new_with_mode(lbytes.clone(), 256, gtt_budget, DiskCacheMode::Auto, false);
        let (place, slots) = pi.plan(vram_budget);
        let slots = slots.expect("DiskCached should pick slots");
        assert!((70..=80).contains(&slots), "unexpected slots {slots}");
        assert!(place.iter().all(|&p| p == Place::DiskCached(slots)));

        // Explicit Off preserves legacy Resident + Host(0) + Cpu behavior.
        let pi_off = PlanInputs::new_with_mode(lbytes, 256, gtt_budget, DiskCacheMode::Off, false);
        let (place_off, slots_off) = pi_off.plan(vram_budget);
        assert!(slots_off.is_none());
        assert!(place_off.contains(&Place::Cpu));
    }

    /// Whatever the layer sizes, the budget and the size of the loan, dropping whole caches leaves no more VRAM in use than
    /// shrinking all of them did, with no layer dropped for nothing.
    #[test]
    fn lending_drops_the_fewest_whole_caches() {
        assert_eq!(caches_to_empty(&[10, 30, 0, 30, 20], 90), [0usize; 0]);
        assert_eq!(caches_to_empty(&[10, 30, 0, 30, 20], 89), [1]);
        assert_eq!(caches_to_empty(&[10, 30, 0, 30, 20], 59), [1, 3]);
        assert_eq!(caches_to_empty(&[10, 30, 0, 30, 20], 0), [1, 3, 4, 0]);

        let mib = 1u64 << 20;
        let same = vec![336 * mib; 40];
        let mixed: Vec<u64> = (0..40).map(|il| (280 + il * 37 % 136) * mib).collect();
        let mut lends = 0;
        for lbytes in [same, mixed] {
            for gtt in [14_000, 10_800, 6_000] {
                let pi = PlanInputs::new_with_mode(lbytes.clone(), 256, gtt * mib, DiskCacheMode::Off, false);
                let caches = |place: &[Place]| -> Vec<u64> {
                    let bytes = |(p, lb): (&Place, &u64)| if let Place::Host(s) = *p { s as u64 * lb / 256 } else { 0 };
                    place.iter().zip(&lbytes).map(bytes).collect()
                };
                for (budget, extra) in (600..12_000).step_by(100).flat_map(|b| [104, 416, 832, 1248].map(|e| (b, e))) {
                    let (now, slots) = pi.plan(budget * mib);
                    let (target, fewer) = pi.plan(budget.saturating_sub(extra) * mib);
                    if slots.is_none() || fewer.is_none() {
                        continue; // `lend_for` lends only from caches that all stay
                    }
                    let (held, left) = (caches(&now), caches(&target).iter().sum::<u64>());
                    let empty = caches_to_empty(&held, left);
                    let kept = held.iter().sum::<u64>() - empty.iter().map(|&il| held[il]).sum::<u64>();
                    assert!(kept <= left, "budget {budget}, loan {extra}: {kept} bytes kept, {left} before");
                    assert!(
                        empty.last().is_none_or(|&il| kept + held[il] > left),
                        "budget {budget}, loan {extra}: a layer too many"
                    );
                    assert!(empty.iter().all(|&il| held[il] > 0));
                    lends += usize::from(!empty.is_empty());
                }
            }
        }
        assert!(lends > 100, "only {lends} loans tried");
    }

    #[test]
    fn vram_adapt_respects_reserve_hysteresis_and_plan_cap() {
        let mib = 1u64 << 20;
        let reserve = 512 * mib;
        let plan_cap = 3200 * mib;
        let min_vram = 600 * mib;

        // Equilibrium (free = 650 MiB, inside [512, 896] deadband) -> no replan.
        assert_eq!(vram_adapt_decision(650 * mib, 3200 * mib, plan_cap, min_vram, reserve, true), None);

        // External GPU app takes 400 MiB (free drops to 250 MiB < 512 reserve) -> shrink to restore ~576 MiB free.
        let shrink_to =
            vram_adapt_decision(250 * mib, 3200 * mib, plan_cap, min_vram, reserve, false).expect("should shrink under VRAM pressure");
        assert_eq!(shrink_to, (3200 + 250 - 512 - 64) * mib);

        // App closes while held=2874 MiB (free jumps to 1040 MiB >= 896 threshold) -> regrow when allow_grow=true.
        assert_eq!(
            vram_adapt_decision(1040 * mib, 2874 * mib, plan_cap, min_vram, reserve, false),
            None
        );
        let grow_to =
            vram_adapt_decision(1040 * mib, 2874 * mib, plan_cap, min_vram, reserve, true).expect("should regrow once VRAM is free");
        assert_eq!(grow_to, ((2874 + 1040 - 512 - 192) * mib).min(plan_cap));
        assert!(grow_to <= plan_cap);

        // Never shrink below `min_vram` (keeps DiskCached alive instead of spilling to GTT/CPU).
        let floor = vram_adapt_decision(100 * mib, 900 * mib, plan_cap, min_vram, reserve, false).expect("should shrink down to min_vram");
        assert_eq!(floor, min_vram);
    }

    #[test]
    fn vram_adapt_deadband_boundaries_and_tight_128k_plan() {
        let mib = 1u64 << 20;
        let reserve = 512 * mib;
        let plan_cap = 3200 * mib;
        let min_vram = 600 * mib;

        // Exact lower deadband boundary (`free == reserve`) -> no shrink.
        assert_eq!(vram_adapt_decision(512 * mib, 2800 * mib, plan_cap, min_vram, reserve, true), None);
        // Just below upper deadband boundary (`free == reserve + 384 - 1`) -> no regrow.
        assert_eq!(vram_adapt_decision(895 * mib, 2400 * mib, plan_cap, min_vram, reserve, true), None);
        // Gain smaller than `VRAM_ADAPT_MIN_GAIN` (192 MiB) -> ignored to prevent churn.
        assert_eq!(vram_adapt_decision(900 * mib, 3100 * mib, plan_cap, min_vram, reserve, true), None);
        // Already at `min_vram` under severe pressure -> no further shrink.
        assert_eq!(vram_adapt_decision(50 * mib, min_vram, plan_cap, min_vram, reserve, false), None);

        // Tight 64K & 128K VRAM budgets on 8 GB GPU: DiskCached stays active down to `min_slots = 12` (~586 MiB).
        let lbytes = vec![312u64 << 20; 40];
        let pi = PlanInputs::new_with_mode(lbytes, 256, 3500 * mib, DiskCacheMode::Auto, false);
        let (p64, s64) = pi.plan(1800 * mib);
        assert!(s64.unwrap() >= 30);
        assert!(p64.iter().all(|p| matches!(p, Place::DiskCached(_))));

        let (p128, s128) = pi.plan(650 * mib);
        assert!(s128.unwrap() >= 12);
        assert!(p128.iter().all(|p| matches!(p, Place::DiskCached(_))));

        // Below `min_slots = 12` (~585 MiB), planner exits DiskCached cleanly without panicking.
        let (_p_tiny, s_tiny) = pi.plan(400 * mib);
        assert!(s_tiny.is_none());
    }

    #[test]
    fn expert_prune_allowed_matches_allowlist() {
        assert!(expert_prune_allowed(None, "Agent Venus 35BA3B", "Agent-Venus.gguf"));
        assert!(expert_prune_allowed(Some("  "), "Agent Venus 35BA3B", "Agent-Venus.gguf"));
        assert!(expert_prune_allowed(
            Some("Qwen4"),
            "Qwen4-35B-A3B",
            "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        ));
        assert!(!expert_prune_allowed(
            Some("Qwen4"),
            "Agent Venus 35BA3B",
            "Agent-Venus-35BA3B-IQ4_XS.gguf"
        ));
        assert!(expert_prune_allowed(Some("foo, qwen4"), "unknown", "Qwen4-35B-A3B-UD-IQ4_XS.gguf"));
    }
}
