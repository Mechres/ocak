//! Native AMD HIP executor (`HipExec`) for dense & hybrid transformer models
//! (`llama`, `qwen2`, `qwen3`, `gemma3`, `qwen3vl`, `lfm2`, `lfm3`, `qwen35`).
//! Runs a 3-stream HIP Graph DAG for single-token decode (fused Q8 norms/swiglu/rope+kv/attn-merge,
//! GQA-grouped Split-K decode attention, 4-byte GPU argmax) and batched prefill (256-token chunks,
//! paged flash attention, Split-K `qmm`).
use crate::config::{LayerKind, ModelConfig, PrismHadamardConfig};
use crate::exec::{EngineError, Executor, HipMtpShared, Out, SlotStep};
use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use ocak_hip::{
    HipBuffer, HipContext, HipDenseOps, HipEvent, HipGraphExec, HipHybridOps, HipIqKernels, HipKernels, HipMoeOps, HipStream, HipWType,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Prefill chunk (tokens per forward). 512 is 3-6% faster than 256 but doubles the prefill scratch, so
/// it is used only for models small enough to leave plenty of VRAM (see `prefill_batch_for`).
const PREFILL_BATCH_SMALL_MODEL: usize = 512;
const PREFILL_BATCH_DEFAULT: usize = 256;
const SMALL_MODEL_BYTES: u64 = 6 << 30;
const MAX_VERIFY: usize = 4;
/// Split-K parts for decode attention. 32 beats 8 by 25-45% at 4k context and is neutral at 128 (empty splits exit early).
/// Most decode slots whose attention runs in one batched launch (`attention_decode_split_slots`); more fall back to one
/// launch pair per slot. Sizes the per-slot partial-result buffers.
const MAX_SLOT_ATTN: usize = 16;
const DECODE_ATTN_SPLITS: u32 = 32;
/// Split-K parts for the 512-wide attention layers (Gemma 4): few KV heads, so more parts keep the GPU busy.
const WIDE_ATTN_SPLITS: u32 = 32;

#[derive(Clone)]
struct HipWeight {
    buf: Arc<HipBuffer>,
    ty: HipWType,
    k: u32,
    m: u32,
    hadamard: bool,
    gdn_v_perm: bool,
}

enum HipMixer {
    FullAttn {
        wq: HipWeight,
        wk: HipWeight,
        wv: HipWeight,
        wo: HipWeight,
        bq: Option<HipBuffer>,
        bk: Option<HipBuffer>,
        bv: Option<HipBuffer>,
        bo: Option<HipBuffer>,
        attn_sinks: Option<HipBuffer>,
        q_norm: Option<HipBuffer>,
        k_norm: Option<HipBuffer>,
        gated_q: bool,
        n_head_kv: u32,
        /// Per-layer attention geometry (Gemma 4: 256- and 512-wide heads) and whether the layer writes its own KV.
        head_dim: u32,
        n_head: u32,
        n_rot: u32,
        writes_kv: bool,
        kv_layer_idx: usize,
        sliding_window: u32,
        rope_base: f32,
        use_rope_factors: bool,
        head_gate_w: Option<HipWeight>,
        attn_gate_w: Option<HipWeight>,
    },
    ShortConv {
        in_proj: HipWeight,
        out_proj: HipWeight,
        conv_w: HipBuffer,
        state: HipBuffer,
        l_cache: u32,
    },
    DeltaNet {
        wqkv: HipWeight,
        wgate: HipWeight,
        walpha: HipWeight,
        wbeta: HipWeight,
        wout: HipWeight,
        conv_w: HipBuffer,
        dt_bias: HipBuffer,
        ssm_a: HipBuffer,
        ssm_norm: HipBuffer,
        conv_state: HipBuffer,
        ssm_state: HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        state_dim: u32,
        k_conv: u32,
        conv_ch: u32,
    },
}

/// Executor state of the SWA ring pool: the plan, the lease single-sequence forwards use, and the SWA page
/// table (same layout as `pt_buf`, so a slot's table offset is the same in both).
struct HipSwa {
    plan: crate::swa_pool::SwaPlan,
    lease: usize,
    pt: HipBuffer,
    last: Vec<u32>,
}

/// Gemma 4 routed-expert branch on HIP: dense MLP (`gate`/`up`/`down` on `HipLayer`) + routed fused experts.
struct HipG4Moe {
    exp_gu: HipWeight,
    exp_down: HipWeight,
    gu_slice: u64,
    d_slice: u64,
    escale: HipBuffer,
    router_w: HipBuffer,
    pre2: HipBuffer,
    post1: HipBuffer,
    post2: HipBuffer,
}

struct HipMoe {
    g4: Option<HipG4Moe>,
    router: HipWeight,
    b_router: Option<HipBuffer>,
    bg: Option<HipBuffer>,
    bu: Option<HipBuffer>,
    bd: Option<HipBuffer>,
    exp_probs_b: Option<HipBuffer>,
    shexp: Option<[HipWeight; 3]>,
    shexp_gate_inp: Option<HipWeight>,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    in_gtt: bool,
    cache: Option<crate::expert_cache::HipExpertCache>,
}

struct HipLayer {
    attn_norm: Option<HipBuffer>,
    ffn_norm: Option<HipBuffer>,
    post_attn_norm: Option<HipBuffer>,
    post_ffw_norm: Option<HipBuffer>,
    mixer: HipMixer,
    gate: HipWeight,
    up: HipWeight,
    down: HipWeight,
    moe: Option<HipMoe>,
    /// Gemma 4 per-layer embedding branch and the layer output multiplier (1.0 elsewhere).
    ple: Option<HipPle>,
    out_scale: f32,
}

/// Gemma 4 per-layer input branch: `x += post_norm(proj(gelu(inp_gate(x)) * ple))`.
struct HipPle {
    inp_gate: HipWeight,
    proj: HipWeight,
    post_norm: HipBuffer,
}

/// One row of a batched forward holding a decode step of one of several sequences: its KV position, RoPE
/// position, and its page table's slice (`pt_off`, `pt_len` entries) in the packed tables.
#[derive(Clone, Copy)]
struct SlotRow {
    pos: u32,
    rope_pos: u32,
    pt_off: usize,
    pt_len: usize,
}

pub struct HipExec {
    ctx: Arc<HipContext>,
    stream: HipStream,
    stream_b: HipStream,
    stream_c: HipStream,
    ev_fork: HipEvent,
    ev_join_b: HipEvent,
    ev_join_c: HipEvent,
    kernels: Arc<HipKernels>,
    iq_kernels: Option<Arc<HipIqKernels>>,
    iq_tbl: Option<Arc<HipBuffer>>,
    ops: Arc<HipDenseOps>,
    /// Kernel bundle for head widths up to 512 (Gemma 4 global layers); None for other models.
    ops_wide: Option<Arc<HipDenseOps>>,
    hops: Arc<HipHybridOps>,
    moe_ops: Option<Arc<HipMoeOps>>,
    router_logits: HipBuffer,
    top_ids: HipBuffer,
    top_w: HipBuffer,
    moe_list: HipBuffer,
    moe_tmp: HipBuffer,
    cache_slot_ids: HipBuffer,
    cache_misses: HipBuffer,
    shexp_gate: HipBuffer,
    shexp_up: HipBuffer,
    /// Gemma 4 per-layer embeddings: token table, per-layer slices of the model projection, its norm, scratch
    /// (`raw` `[tok][n_layer * d]`, `tmp` / `buf` `[layer][PREFILL_BATCH][d]`), and an all-ones weight for the
    /// unweighted V norm; dummies otherwise.
    ple_tok: Option<HipWeight>,
    ple_proj: Vec<HipWeight>,
    ple_proj_norm: Option<HipBuffer>,
    ple_raw: HipBuffer,
    ple_tmp: HipBuffer,
    ple_buf: HipBuffer,
    ones: HipBuffer,
    cfg: ModelConfig,
    layers: Vec<HipLayer>,
    embd: HipWeight,
    out_norm: HipBuffer,
    rope_factors: HipBuffer,
    output: Option<HipWeight>,
    kv: HipBuffer,
    /// Byte offset of each KV layer's region (layers differ in geometry on Gemma 4).
    kv_layer_off: Vec<usize>,
    /// Opt-in packed Q8 KV cache for the main model (MTP keeps its own FP16 KV).
    kv_mode: u32,
    kv_hadamard_k: bool,
    kv_hadamard_v: bool,
    pt_buf: HipBuffer,
    /// SWA ring pool (sliding-window layers use `swa.pt` instead of `pt_buf`).
    swa: Option<HipSwa>,
    /// Tokens per prefill chunk (see `PREFILL_BATCH_SMALL_MODEL`).
    prefill_batch: usize,
    pt_last: Vec<u32>,
    max_pages: usize,
    // Scratch buffers sized for PREFILL_BATCH (mixer & FFN groups aliased in one arena)
    toks_buf: HipBuffer,
    x: HipBuffer,
    xn: HipBuffer,
    qg: HipBuffer,
    q: HipBuffer,
    q_gate: HipBuffer,
    head_gate_buf: HipBuffer,
    k: HipBuffer,
    v: HipBuffer,
    attn: HipBuffer,
    o: HipBuffer,
    bcx: HipBuffer,
    sc_out: HipBuffer,
    qkv_raw: HipBuffer,
    qkv_conv: HipBuffer,
    z_buf: HipBuffer,
    alpha_buf: HipBuffer,
    beta_buf: HipBuffer,
    dn_out: HipBuffer,
    dn_norm: HipBuffer,
    gate: HipBuffer,
    up: HipBuffer,
    act: HipBuffer,
    // Quantized activation scratch
    xq: HipBuffer,
    xsc: HipBuffer,
    // Optional PrismML online Walsh-Hadamard transform state
    hdmd_block_size: u32,
    hdmd_signs: HashMap<u32, Arc<HipBuffer>>,
    embd_inv_hadamard: bool,
    // Split-K prefill scratch & decode split-K attention scratch
    split_buf: HipBuffer,
    attn_part_out: HipBuffer,
    attn_part_ml: HipBuffer,
    /// The same per slot (`MAX_SLOT_ATTN` of them) for the batched multi-slot attention.
    slots_part_out: HipBuffer,
    slots_part_ml: HipBuffer,
    // Device-resident [token, pos] metadata for static HIP Graph decode & verify
    step_meta: HipBuffer,
    /// Pinned host staging for `step_meta` (async H2D copy instead of a blocking hipMemcpy).
    meta_pinned: ocak_hip::HipPinnedBuffer,
    slot_meta: HipBuffer,
    /// KV slot -> RoPE position offset for every following token (M-RoPE models after an image).
    rope_delta: i32,
    /// Per-slot RoPE offsets of the multi-slot decode (`[PREFILL_BATCH]` i32, zero for text slots).
    slot_delta: HipBuffer,
    /// DeepStack feature rows per tapped decoder layer (`[PREFILL_BATCH][n_embd]` each); empty for text models.
    ds_bufs: Vec<HipBuffer>,
    /// `[PREFILL_BATCH][3]` (t, h, w) ids of the image patches in flight.
    img_pos_buf: HipBuffer,
    /// Set while an image batch runs: number of DeepStack layers to add.
    image_n_ds: Option<usize>,
    /// End position of a bidirectional image block being prefilled (see `ModelConfig::image_bidirectional`); 0 otherwise.
    image_vis_end: u32,
    /// The image batches being prefilled are audio (causal; see `Executor::set_media_audio`).
    media_audio: bool,
    /// Set while several sequences' decode steps run as one batch (Gemma 4 slots): row `b` takes the position and
    /// page-table slice of `slot_rows[b]` (empty: rows are consecutive tokens of one sequence).
    slot_rows: Vec<SlotRow>,
    graph_argmax: Option<HipGraphExec>,
    graph_logits: Option<HipGraphExec>,
    graph_embd: Option<HipGraphExec>,
    graph_verify_argmax: [Option<HipGraphExec>; 3],
    // Output buffers
    hidden_buf: HipBuffer,
    logits_buf: HipBuffer,
    multi_logits: Option<(usize, HipBuffer)>,
    argmax_pv: HipBuffer,
    argmax_pi: HipBuffer,
    argmax_out: HipBuffer,
    // Speculative verify scratch & recurrent state rollback snapshots (allocated lazily on first verify)
    rec_snaps: Option<Vec<(HipBuffer, Option<HipBuffer>)>>,
    /// Per-sequence recurrent states for hybrid multi-slot decoding, indexed by slot id.
    slot_states: Vec<Option<Vec<(HipBuffer, Option<HipBuffer>)>>>,
    rec_snap_slots: usize,
    verify_logits: Option<HipBuffer>,
    verify_argmax: Option<HipBuffer>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

pub(crate) fn hip_wtype(ty: GgmlType) -> Result<HipWType, EngineError> {
    match ty {
        GgmlType::F32 => Ok(HipWType::F32),
        GgmlType::F16 => Ok(HipWType::F16),
        GgmlType::BF16 => Ok(HipWType::BF16),
        GgmlType::NVFP4 => Ok(HipWType::NVFP4),
        GgmlType::Q4_0 => Ok(HipWType::Q4_0),
        GgmlType::Q4_1 => Ok(HipWType::Q4_1),
        GgmlType::Q5_0 => Ok(HipWType::Q5_0),
        GgmlType::Q5_1 => Ok(HipWType::Q5_1),
        GgmlType::Q8_0 => Ok(HipWType::Q8_0),
        GgmlType::Q4K => Ok(HipWType::Q4K),
        GgmlType::Q5K => Ok(HipWType::Q5K),
        GgmlType::Q6K => Ok(HipWType::Q6K),
        GgmlType::Q2K => Ok(HipWType::Q2K),
        GgmlType::Q3K => Ok(HipWType::Q3K),
        GgmlType::IQ1S => Ok(HipWType::IQ1S),
        GgmlType::IQ1M => Ok(HipWType::IQ1M),
        GgmlType::IQ2XXS => Ok(HipWType::IQ2XXS),
        GgmlType::IQ2XS => Ok(HipWType::IQ2XS),
        GgmlType::IQ2S => Ok(HipWType::IQ2S),
        GgmlType::IQ3XXS => Ok(HipWType::IQ3XXS),
        GgmlType::IQ3S => Ok(HipWType::IQ3S),
        GgmlType::IQ4NL => Ok(HipWType::IQ4NL),
        GgmlType::IQ4XS => Ok(HipWType::IQ4XS),
        GgmlType::PTQ1_0 => Ok(HipWType::PTQ1_0),
        GgmlType::MXFP4 => Ok(HipWType::MXFP4),
        other => Err(EngineError::Unsupported(format!(
            "HIP backend does not yet support weight format {other:?}"
        ))),
    }
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn default_mtp_drafts() -> usize {
    std::env::var("OCAK_MTP_DRAFTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, MAX_VERIFY - 1)
}

/// Bump-allocates all model weights and 1D f32 tensors inside one contiguous `HipBuffer` slab
/// to eliminate ROCm per-allocation padding/fragmentation across hundreds of tensors.
struct WeightSlab {
    ctx: Arc<HipContext>,
    slab: HipBuffer,
    off: usize,
}

impl WeightSlab {
    fn new(ctx: &Arc<HipContext>, total_bytes: usize) -> Result<Self, EngineError> {
        let slab = ctx
            .alloc_buffer(total_bytes.max(256))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            slab,
            off: 0,
        })
    }

    fn alloc_and_upload(&mut self, bytes: &[u8]) -> Result<HipBuffer, EngineError> {
        let off = align256(self.off);
        let end = off + bytes.len();
        if end <= self.slab.size() {
            let sub = self
                .slab
                .sub_buffer(off, bytes.len())
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            if !bytes.is_empty() {
                sub.upload(bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
            }
            self.off = end;
            Ok(sub)
        } else {
            self.ctx.buffer_from_slice(bytes).map_err(|e| EngineError::Backend(e.to_string()))
        }
    }
}

fn upload_f32(slab: &mut WeightSlab, g: &GgufFile, name: &str) -> Result<HipBuffer, EngineError> {
    let ti = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
    let data = g.tensor_to_f32(ti);
    slab.alloc_and_upload(bytemuck::cast_slice(&data))
}

fn upload_weight(
    slab: &mut WeightSlab,
    g: &GgufFile,
    ti: &TensorInfo,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<HipWeight, EngineError> {
    let ty = hip_wtype(ti.ty)?;
    let raw = g.tensor_data(ti);
    let buf = Arc::new(slab.alloc_and_upload(raw)?);
    let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
    let gdn_v_perm = hadamard && hdmd.is_some_and(|h| h.gdn_v_grouped && ti.name.contains(".ssm_out."));
    Ok(HipWeight {
        buf,
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
        hadamard,
        gdn_v_perm,
    })
}

/// Uploads a fused `[k, 2 * n_ff]` gate|up tensor (`glm4`, `phi3`) as two separate `[k, n_ff]` weights.
fn upload_weight_split_gate_up(
    slab: &mut WeightSlab,
    g: &GgufFile,
    ti: &TensorInfo,
    n_ff: usize,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<(HipWeight, HipWeight), EngineError> {
    if ti.n_rows() != 2 * n_ff {
        return Err(EngineError::Unsupported(format!(
            "fused {} has {} rows (expected {})",
            ti.name,
            ti.n_rows(),
            2 * n_ff
        )));
    }
    let ty = hip_wtype(ti.ty)?;
    let raw = g.tensor_data(ti);
    let half = raw.len() / 2;
    let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
    let mk_part = |slab: &mut WeightSlab, bytes: &[u8]| -> Result<HipWeight, EngineError> {
        let buf = Arc::new(slab.alloc_and_upload(bytes)?);
        Ok(HipWeight {
            buf,
            ty,
            k: ti.n_cols() as u32,
            m: n_ff as u32,
            hadamard,
            gdn_v_perm: false,
        })
    };
    let gw = mk_part(slab, &raw[..half])?;
    let uw = mk_part(slab, &raw[half..])?;
    Ok((gw, uw))
}

/// An untied `token_embd.weight` is only gathered (one row per token), never multiplied, so a large one
/// lives in host-mapped GTT instead of taking 400-550 MiB of VRAM.
fn embd_in_gtt(g: &GgufFile, cfg: &ModelConfig) -> bool {
    const MIN_BYTES: usize = 64 << 20;
    !cfg.tied_output
        && std::env::var("OCAK_EMBD_VRAM").is_err()
        && g.tensor("token_embd.weight").is_some_and(|ti| g.tensor_data(ti).len() >= MIN_BYTES)
}

/// Gemma 4 layers that read another layer's KV never project K / V (every Gemma 4 step runs the batched layer loop,
/// which checks `writes_kv`), so those weights are not uploaded.
fn skips_kv_proj(cfg: &ModelConfig, writes_kv: bool) -> bool {
    cfg.spec().batched_decode && !writes_kv
}

/// (n_heads, head_dim) a QK-norm dispatch runs over: per head normally, or across the whole projection for OLMo 2.
fn qk_norm_dims(c: &ModelConfig, n_heads: u32, head_dim: u32) -> (u32, u32) {
    if c.spec().qk_norm_full_proj {
        (1, n_heads * head_dim)
    } else {
        (n_heads, head_dim)
    }
}

/// Stand-in for a weight that is never read: zero rows, so a stray matvec would be an empty launch.
fn unused_weight(ctx: &Arc<HipContext>) -> Result<HipWeight, EngineError> {
    Ok(HipWeight {
        buf: Arc::new(ctx.alloc_buffer(256).map_err(|e| EngineError::Backend(e.to_string()))?),
        ty: HipWType::F32,
        k: 0,
        m: 0,
        hadamard: false,
        gdn_v_perm: false,
    })
}

fn req_tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))
}

fn estimate_weight_slab_bytes(g: &GgufFile, cfg: &ModelConfig) -> usize {
    let raw_sz = |name: &str| -> usize { g.tensor(name).map_or(0, |ti| align256(g.tensor_data(ti).len())) };
    let f32_sz = |name: &str| -> usize { g.tensor(name).map_or(0, |ti| align256(ti.n_elems() as usize * 4)) };
    let mut total = 0usize;
    for (i, &kind) in cfg.layer_kinds.iter().take(cfg.n_layer_phys).enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        match kind {
            LayerKind::FullAttn {
                qk_norm,
                head_gate,
                attn_gate,
                writes_kv,
                ..
            } => {
                for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                    if !(s != "attn_q.weight" && s != "attn_output.weight" && skips_kv_proj(cfg, writes_kv)) {
                        total += raw_sz(&p(s));
                    }
                }
                if head_gate || attn_gate {
                    total += raw_sz(&p("attn_gate.weight"));
                }
                if cfg.qkv_bias {
                    for s in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                        total += f32_sz(&p(s));
                    }
                }
                if qk_norm {
                    total += f32_sz(&p("attn_q_norm.weight"));
                    total += f32_sz(&p("attn_k_norm.weight"));
                }
            }
            LayerKind::ShortConv { .. } => {
                total += raw_sz(&p("shortconv.in_proj.weight"));
                total += raw_sz(&p("shortconv.out_proj.weight"));
                total += f32_sz(&p("shortconv.conv.weight"));
            }
            LayerKind::DeltaNet { .. } => {
                for s in [
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_alpha.weight",
                    "ssm_beta.weight",
                    "ssm_out.weight",
                ] {
                    total += raw_sz(&p(s));
                }
                for s in ["ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight"] {
                    total += f32_sz(&p(s));
                }
            }
        }
        if cfg.pre_norms {
            total += f32_sz(&p("attn_norm.weight"));
            total += f32_sz(&p(&cfg.ffn_norm_suffix));
        }
        if cfg.has_post_norms {
            total += f32_sz(&p("post_attention_norm.weight"));
            total += f32_sz(&p("post_ffw_norm.weight"));
        }
        if let Some(m) = cfg.moe.filter(|m| i >= m.leading_dense) {
            total += raw_sz(&p("ffn_gate_inp.weight"));
            if m.gemma4 {
                for s in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    total += raw_sz(&p(s));
                }
                for s in [
                    "ffn_down_exps.scale",
                    "ffn_gate_inp.scale",
                    "pre_ffw_norm_2.weight",
                    "post_ffw_norm_1.weight",
                    "post_ffw_norm_2.weight",
                ] {
                    total += f32_sz(&p(s));
                }
            }
            if m.sigmoid {
                total += f32_sz(&p("exp_probs_b.bias"));
            }
            if m.n_ff_shexp > 0 {
                for s in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                    "ffn_gate_inp_shexp.weight",
                ] {
                    total += raw_sz(&p(s));
                }
            }
        } else {
            for s in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                total += raw_sz(&p(s));
            }
        }
    }
    if !embd_in_gtt(g, cfg) {
        total += raw_sz("token_embd.weight");
    }
    total += f32_sz(&cfg.output_norm_name);
    total += f32_sz("rope_freqs.weight") + 1024; // + synthesized YaRN factors / trailing magnitude-scale element
    if cfg.rope_linear_factor != 1.0 {
        total += align256(cfg.n_rot * 2);
    }
    if !cfg.tied_output {
        total += raw_sz("output.weight");
    }
    total
}

impl HipExec {
    /// `kv_mode` selects the KV layout: 0 packed FP16, 1 Q8 (the layout shared with `ocak-vk`), 2 K8+V4, 3 Q4.
    pub fn new(
        g: Arc<GgufFile>,
        cfg: ModelConfig,
        n_pages: usize,
        kv_mode: u32,
        swa_plan: Option<crate::swa_pool::SwaPlan>,
        moe_gtt_layers: usize,
    ) -> Result<Self, EngineError> {
        let max_hd = cfg.spec().max_head_dim;
        if cfg.head_dim > max_hd {
            return Err(EngineError::Unsupported(format!(
                "HIP attention supports head_dim <= {max_hd} (got {})",
                cfg.head_dim
            )));
        }

        g.prefetch_background();
        let ctx = HipContext::new_default().map_err(|e| EngineError::Backend(e.to_string()))?;
        let stream = ctx.create_stream().map_err(|e| EngineError::Backend(e.to_string()))?;
        let stream_b = ctx.create_stream().map_err(|e| EngineError::Backend(e.to_string()))?;
        let stream_c = ctx.create_stream().map_err(|e| EngineError::Backend(e.to_string()))?;
        let ev_fork = ctx.create_event(false).map_err(|e| EngineError::Backend(e.to_string()))?;
        let ev_join_b = ctx.create_event(false).map_err(|e| EngineError::Backend(e.to_string()))?;
        let ev_join_c = ctx.create_event(false).map_err(|e| EngineError::Backend(e.to_string()))?;
        let kernels = Arc::new(HipKernels::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?);
        let ops = Arc::new(HipDenseOps::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?);
        let ops_wide = if cfg.head_dim > 256 {
            Some(Arc::new(
                HipDenseOps::compile_wide(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?,
            ))
        } else {
            None
        };
        let hops = Arc::new(HipHybridOps::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?);
        let moe_ops = if cfg.moe.is_some() {
            Some(Arc::new(HipMoeOps::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?))
        } else {
            None
        };
        let (resident_layers, cache_slots) = match &cfg.moe {
            Some(m) if moe_gtt_layers > 0 => crate::expert_cache::plan(
                true,
                crate::expert_cache::TARGET_QWEN3_GEMMA4,
                cfg.n_layer,
                cfg.n_layer.saturating_sub(moe_gtt_layers),
                m.n_expert,
                m.n_used,
                None,
            ),
            _ => (cfg.n_layer.saturating_sub(moe_gtt_layers), 0),
        };
        if cache_slots > 0 {
            eprintln!(
                "ocak: HIP expert cache: {} layers with {cache_slots} of {} experts in VRAM, {resident_layers} layers fully resident",
                cfg.n_layer - resident_layers,
                cfg.moe.as_ref().map_or(0, |m| m.n_expert)
            );
        }

        let mk_f32 = |elems: usize| -> Result<HipBuffer, EngineError> {
            ctx.alloc_buffer(elems.max(4) * 4).map_err(|e| EngineError::Backend(e.to_string()))
        };

        let mut slab = WeightSlab::new(&ctx, estimate_weight_slab_bytes(&g, &cfg))?;
        let hdmd = cfg.hadamard.as_ref();
        let hdmd_block_size = hdmd.map_or(0, |h| h.block_size as u32);
        let mut hdmd_signs: HashMap<u32, Arc<HipBuffer>> = HashMap::new();
        if let Some(h) = hdmd {
            for (&width, vals) in &h.signs {
                let buf = ctx.buffer_from_slice(vals).map_err(|e| EngineError::Backend(e.to_string()))?;
                hdmd_signs.insert(width as u32, Arc::new(buf));
            }
        }
        let embd_inv_hadamard = hdmd.is_some_and(|h| h.needs_inverse("token_embd.weight"));

        let mut max_conv_ch = 4usize;
        let mut max_v_dim = 4usize;
        let mut max_v_heads = 4usize;
        let mut has_gated_q = false;
        let mut has_attn_gate = false;
        let mut has_shortconv = false;

        let mut layers: Vec<HipLayer> = Vec::with_capacity(cfg.n_layer);
        for (i, &kind) in cfg.layer_kinds.iter().enumerate() {
            if i >= cfg.n_layer_phys {
                let phys = &layers[i % cfg.n_layer_phys];
                let view = |b: &HipBuffer| b.sub_buffer(0, b.size()).map_err(|e| EngineError::Backend(e.to_string()));
                let opt_view = |o: &Option<HipBuffer>| o.as_ref().map(view).transpose();
                let LayerKind::FullAttn { kv_layer_idx, .. } = kind else {
                    return Err(EngineError::Unsupported("looped non-attention layer".into()));
                };
                let HipMixer::FullAttn {
                    wq,
                    wk,
                    wv,
                    wo,
                    bq,
                    bk,
                    bv,
                    bo,
                    attn_sinks,
                    q_norm,
                    k_norm,
                    gated_q,
                    n_head_kv,
                    head_dim,
                    n_head,
                    n_rot,
                    writes_kv,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    ..
                } = &phys.mixer
                else {
                    return Err(EngineError::Unsupported("looped non-attention mixer".into()));
                };
                layers.push(HipLayer {
                    attn_norm: opt_view(&phys.attn_norm)?,
                    ffn_norm: opt_view(&phys.ffn_norm)?,
                    post_attn_norm: opt_view(&phys.post_attn_norm)?,
                    post_ffw_norm: opt_view(&phys.post_ffw_norm)?,
                    mixer: HipMixer::FullAttn {
                        wq: wq.clone(),
                        wk: wk.clone(),
                        wv: wv.clone(),
                        wo: wo.clone(),
                        bq: opt_view(bq)?,
                        bk: opt_view(bk)?,
                        bv: opt_view(bv)?,
                        bo: opt_view(bo)?,
                        attn_sinks: opt_view(attn_sinks)?,
                        q_norm: opt_view(q_norm)?,
                        k_norm: opt_view(k_norm)?,
                        gated_q: *gated_q,
                        n_head_kv: *n_head_kv,
                        head_dim: *head_dim,
                        n_head: *n_head,
                        n_rot: *n_rot,
                        writes_kv: *writes_kv,
                        kv_layer_idx,
                        sliding_window: *sliding_window,
                        rope_base: *rope_base,
                        use_rope_factors: *use_rope_factors,
                        head_gate_w: head_gate_w.clone(),
                        attn_gate_w: None,
                    },
                    gate: phys.gate.clone(),
                    up: phys.up.clone(),
                    down: phys.down.clone(),
                    moe: None,
                    ple: None,
                    out_scale: cfg.layer_out_scale.get(i).copied().unwrap_or(1.0),
                });
                continue;
            }
            let p = |s: &str| format!("blk.{i}.{s}");
            let mixer = match kind {
                LayerKind::FullAttn {
                    n_head_kv,
                    head_dim: layer_hd,
                    n_head: layer_nh,
                    n_rot: layer_nr,
                    writes_kv,
                    gated_q,
                    qk_norm,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate,
                    attn_gate,
                } => {
                    if gated_q {
                        has_gated_q = true;
                    }
                    if attn_gate {
                        has_attn_gate = true;
                    }
                    let bq = if cfg.qkv_bias && g.tensor(&p("attn_q.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("attn_q.bias"))?)
                    } else {
                        None
                    };
                    let bk = if cfg.qkv_bias && g.tensor(&p("attn_k.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("attn_k.bias"))?)
                    } else {
                        None
                    };
                    let bv = if cfg.qkv_bias && g.tensor(&p("attn_v.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("attn_v.bias"))?)
                    } else {
                        None
                    };
                    let bo = if g.tensor(&p("attn_output.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("attn_output.bias"))?)
                    } else {
                        None
                    };
                    let attn_sinks = if g.tensor(&p("attn_sinks.weight")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("attn_sinks.weight"))?)
                    } else {
                        None
                    };
                    HipMixer::FullAttn {
                        wq: upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        // Layers that read another layer's KV may omit K/V projections; Gemma 4 layers without a V
                        // projection use K as V (the same weights run twice).
                        wk: match g.tensor(&p("attn_k.weight")) {
                            _ if skips_kv_proj(&cfg, writes_kv) => unused_weight(&ctx)?,
                            Some(ti) => upload_weight(&mut slab, &g, ti, hdmd)?,
                            None => upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        },
                        wv: match g.tensor(&p("attn_v.weight")).or_else(|| g.tensor(&p("attn_k.weight"))) {
                            _ if skips_kv_proj(&cfg, writes_kv) => unused_weight(&ctx)?,
                            Some(ti) => upload_weight(&mut slab, &g, ti, hdmd)?,
                            None => upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        },
                        wo: upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_output.weight"))?, hdmd)?,
                        bq,
                        bk,
                        bv,
                        bo,
                        attn_sinks,
                        q_norm: if qk_norm {
                            // A non-default attention scale is folded into the query norm (see `ModelConfig::attn_scale`).
                            let mult = cfg.attn_scale.map_or(1.0, |sc| sc * (layer_hd as f32).sqrt());
                            if mult == 1.0 {
                                Some(upload_f32(&mut slab, &g, &p("attn_q_norm.weight"))?)
                            } else {
                                let mut w = g.tensor_to_f32(req_tensor(&g, &p("attn_q_norm.weight"))?);
                                w.iter_mut().for_each(|v| *v *= mult);
                                Some(slab.alloc_and_upload(bytemuck::cast_slice(&w))?)
                            }
                        } else {
                            None
                        },
                        k_norm: if qk_norm {
                            Some(upload_f32(&mut slab, &g, &p("attn_k_norm.weight"))?)
                        } else {
                            None
                        },
                        gated_q,
                        n_head_kv: n_head_kv as u32,
                        head_dim: layer_hd as u32,
                        n_head: layer_nh as u32,
                        n_rot: layer_nr as u32,
                        writes_kv,
                        kv_layer_idx,
                        sliding_window: sliding_window as u32,
                        rope_base,
                        use_rope_factors,
                        head_gate_w: if head_gate {
                            Some(upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?)
                        } else {
                            None
                        },
                        attn_gate_w: if attn_gate {
                            Some(upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?)
                        } else {
                            None
                        },
                    }
                }
                LayerKind::ShortConv { l_cache } => {
                    has_shortconv = true;
                    let state = mk_f32(cfg.n_embd * (l_cache - 1))?;
                    state.zero().map_err(|e| EngineError::Backend(e.to_string()))?;
                    HipMixer::ShortConv {
                        in_proj: upload_weight(&mut slab, &g, req_tensor(&g, &p("shortconv.in_proj.weight"))?, hdmd)?,
                        out_proj: upload_weight(&mut slab, &g, req_tensor(&g, &p("shortconv.out_proj.weight"))?, hdmd)?,
                        conv_w: upload_f32(&mut slab, &g, &p("shortconv.conv.weight"))?,
                        state,
                        l_cache: l_cache as u32,
                    }
                }
                LayerKind::DeltaNet {
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                } => {
                    if state_dim > 128 || !state_dim.is_multiple_of(32) {
                        return Err(EngineError::Unsupported(format!(
                            "HIP DeltaNet requires state_dim <= 128 and multiple of 32 (got {state_dim})"
                        )));
                    }
                    let conv_ch = (2 * n_k_heads + n_v_heads) * state_dim;
                    let v_dim = n_v_heads * state_dim;
                    max_conv_ch = max_conv_ch.max(conv_ch);
                    max_v_dim = max_v_dim.max(v_dim);
                    max_v_heads = max_v_heads.max(n_v_heads);
                    let conv_state = mk_f32(conv_ch * (k_conv - 1))?;
                    let ssm_state = mk_f32(n_v_heads * state_dim * state_dim)?;
                    conv_state.zero().map_err(|e| EngineError::Backend(e.to_string()))?;
                    ssm_state.zero().map_err(|e| EngineError::Backend(e.to_string()))?;
                    HipMixer::DeltaNet {
                        wqkv: upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_qkv.weight"))?, hdmd)?,
                        wgate: upload_weight(&mut slab, &g, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?,
                        walpha: upload_weight(&mut slab, &g, req_tensor(&g, &p("ssm_alpha.weight"))?, hdmd)?,
                        wbeta: upload_weight(&mut slab, &g, req_tensor(&g, &p("ssm_beta.weight"))?, hdmd)?,
                        wout: upload_weight(&mut slab, &g, req_tensor(&g, &p("ssm_out.weight"))?, hdmd)?,
                        conv_w: upload_f32(&mut slab, &g, &p("ssm_conv1d.weight"))?,
                        dt_bias: upload_f32(&mut slab, &g, &p("ssm_dt.bias"))?,
                        ssm_a: upload_f32(&mut slab, &g, &p("ssm_a"))?,
                        ssm_norm: upload_f32(&mut slab, &g, &p("ssm_norm.weight"))?,
                        conv_state,
                        ssm_state,
                        n_k_heads: n_k_heads as u32,
                        n_v_heads: n_v_heads as u32,
                        state_dim: state_dim as u32,
                        k_conv: k_conv as u32,
                        conv_ch: conv_ch as u32,
                    }
                }
            };

            let (gate, up, down, moe) = if let Some(m) = cfg.moe.filter(|m| i >= m.leading_dense) {
                let gtt = i >= resident_layers;
                let up_exp = |ti: &TensorInfo| -> Result<(HipWeight, u64), EngineError> {
                    let ty = hip_wtype(ti.ty)?;
                    let slice = (ti.row_bytes() * ti.ne[1] as usize) as u64;
                    let raw = g.tensor_data(ti);
                    let buf = if gtt {
                        ctx.host_mapped_buffer_from_slice(raw)
                    } else {
                        ctx.buffer_from_slice(raw)
                    }
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                    Ok((
                        HipWeight {
                            buf: Arc::new(buf),
                            ty,
                            k: ti.ne[0] as u32,
                            m: ti.ne[1] as u32,
                            hadamard: false,
                            gdn_v_perm: false,
                        },
                        slice,
                    ))
                };
                if m.gemma4 {
                    let (exp_gu, gu_slice) = up_exp(req_tensor(&g, &p("ffn_gate_up_exps.weight"))?)?;
                    let (exp_down, d_slice) = up_exp(req_tensor(&g, &p("ffn_down_exps.weight"))?)?;
                    let rs = g.tensor_to_f32(req_tensor(&g, &p("ffn_gate_inp.scale"))?);
                    let inv = 1.0 / (cfg.n_embd as f32).sqrt();
                    let router_scaled: Vec<f32> = rs.iter().map(|v| v * inv).collect();
                    let router_w = slab.alloc_and_upload(bytemuck::cast_slice(&router_scaled))?;
                    let escale = upload_f32(&mut slab, &g, &p("ffn_down_exps.scale"))?;
                    let pre2 = upload_f32(&mut slab, &g, &p("pre_ffw_norm_2.weight"))?;
                    let post1 = upload_f32(&mut slab, &g, &p("post_ffw_norm_1.weight"))?;
                    let post2 = upload_f32(&mut slab, &g, &p("post_ffw_norm_2.weight"))?;
                    let router = upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_gate_inp.weight"))?, hdmd)?;
                    (
                        upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_gate.weight"))?, hdmd)?,
                        upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_up.weight"))?, hdmd)?,
                        upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                        Some(HipMoe {
                            g4: Some(HipG4Moe {
                                exp_gu,
                                exp_down,
                                gu_slice,
                                d_slice,
                                escale,
                                router_w,
                                pre2,
                                post1,
                                post2,
                            }),
                            router,
                            b_router: None,
                            bg: None,
                            bu: None,
                            bd: None,
                            exp_probs_b: None,
                            shexp: None,
                            shexp_gate_inp: None,
                            g_slice: 0,
                            u_slice: 0,
                            d_slice: 0,
                            in_gtt: gtt,
                            cache: if gtt && cache_slots > 0 {
                                crate::expert_cache::HipExpertCache::new(&ctx, &[gu_slice, d_slice], m.n_expert, cache_slots)
                            } else {
                                None
                            },
                        }),
                    )
                } else {
                    let (gate, g_slice) = up_exp(req_tensor(&g, &p("ffn_gate_exps.weight"))?)?;
                    let (up, u_slice) = up_exp(req_tensor(&g, &p("ffn_up_exps.weight"))?)?;
                    let (down, d_slice) = up_exp(req_tensor(&g, &p("ffn_down_exps.weight"))?)?;
                    let router = upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_gate_inp.weight"))?, hdmd)?;
                    let b_router = if g.tensor(&p("ffn_gate_inp.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("ffn_gate_inp.bias"))?)
                    } else {
                        None
                    };
                    let bg = if g.tensor(&p("ffn_gate_exps.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("ffn_gate_exps.bias"))?)
                    } else {
                        None
                    };
                    let bu = if g.tensor(&p("ffn_up_exps.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("ffn_up_exps.bias"))?)
                    } else {
                        None
                    };
                    let bd = if g.tensor(&p("ffn_down_exps.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("ffn_down_exps.bias"))?)
                    } else {
                        None
                    };
                    let exp_probs_b = if m.sigmoid && g.tensor(&p("exp_probs_b.bias")).is_some() {
                        Some(upload_f32(&mut slab, &g, &p("exp_probs_b.bias"))?)
                    } else {
                        None
                    };
                    let shexp = if m.n_ff_shexp > 0 {
                        Some([
                            upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_gate_shexp.weight"))?, hdmd)?,
                            upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_up_shexp.weight"))?, hdmd)?,
                            upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_down_shexp.weight"))?, hdmd)?,
                        ])
                    } else {
                        None
                    };
                    let shexp_gate_inp = if shexp.is_some() {
                        g.tensor(&p("ffn_gate_inp_shexp.weight"))
                            .map(|ti| upload_weight(&mut slab, &g, ti, hdmd))
                            .transpose()?
                    } else {
                        None
                    };
                    (
                        gate,
                        up,
                        down,
                        Some(HipMoe {
                            g4: None,
                            router,
                            b_router,
                            bg,
                            bu,
                            bd,
                            exp_probs_b,
                            shexp,
                            shexp_gate_inp,
                            g_slice,
                            u_slice,
                            d_slice,
                            in_gtt: gtt,
                            cache: if gtt && cache_slots > 0 {
                                crate::expert_cache::HipExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], m.n_expert, cache_slots)
                            } else {
                                None
                            },
                        }),
                    )
                }
            } else if let Some(gt) = g.tensor(&p("ffn_gate.weight")) {
                (
                    upload_weight(&mut slab, &g, gt, hdmd)?,
                    upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_up.weight"))?, hdmd)?,
                    upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    None,
                )
            } else {
                let (gw, uw) = upload_weight_split_gate_up(&mut slab, &g, req_tensor(&g, &p("ffn_up.weight"))?, cfg.n_ff, hdmd)?;
                (
                    gw,
                    uw,
                    upload_weight(&mut slab, &g, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    None,
                )
            };
            layers.push(HipLayer {
                attn_norm: if cfg.pre_norms {
                    Some(upload_f32(&mut slab, &g, &p("attn_norm.weight"))?)
                } else {
                    None
                },
                ffn_norm: if cfg.pre_norms {
                    Some(upload_f32(&mut slab, &g, &p(&cfg.ffn_norm_suffix))?)
                } else {
                    None
                },
                post_attn_norm: if cfg.has_post_norms {
                    Some(upload_f32(&mut slab, &g, &p("post_attention_norm.weight"))?)
                } else {
                    None
                },
                post_ffw_norm: if cfg.has_post_norms {
                    Some(upload_f32(&mut slab, &g, &p("post_ffw_norm.weight"))?)
                } else {
                    None
                },
                mixer,
                gate,
                up,
                down,
                moe,
                ple: if cfg.per_layer_dim > 0 {
                    Some(HipPle {
                        inp_gate: upload_weight(&mut slab, &g, req_tensor(&g, &p("inp_gate.weight"))?, hdmd)?,
                        proj: upload_weight(&mut slab, &g, req_tensor(&g, &p("proj.weight"))?, hdmd)?,
                        post_norm: upload_f32(&mut slab, &g, &p("post_norm.weight"))?,
                    })
                } else {
                    None
                },
                out_scale: cfg.layer_out_scale.get(i).copied().unwrap_or(1.0),
            });
        }

        let embd = if embd_in_gtt(&g, &cfg) {
            let ti = req_tensor(&g, "token_embd.weight")?;
            let ty = hip_wtype(ti.ty)?;
            let buf = Arc::new(
                ctx.host_mapped_buffer_from_slice(g.tensor_data(ti))
                    .map_err(|e| EngineError::Backend(e.to_string()))?,
            );
            let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
            HipWeight {
                buf,
                ty,
                k: ti.n_cols() as u32,
                m: ti.n_rows() as u32,
                hadamard,
                gdn_v_perm: false,
            }
        } else {
            upload_weight(&mut slab, &g, req_tensor(&g, "token_embd.weight")?, hdmd)?
        };
        let out_norm = upload_f32(&mut slab, &g, &cfg.output_norm_name)?;
        let rope_factors = if let Some(f) = cfg.rope_factor_table(&g) {
            slab.alloc_and_upload(bytemuck::cast_slice(&f))?
        } else {
            mk_f32(cfg.head_dim / 2)?
        };
        let output = if cfg.tied_output {
            None
        } else {
            Some(upload_weight(&mut slab, &g, req_tensor(&g, "output.weight")?, hdmd)?)
        };
        // Gemma 4 per-layer embeddings: the model projection is split per layer (256 rows each) so every layer's
        // `[tok][256]` slice comes out of its own matmul.
        let ple_total = cfg.per_layer_dim * cfg.n_layer;
        let (ple_tok, ple_proj, ple_proj_norm) = if cfg.per_layer_dim > 0 {
            let d = cfg.per_layer_dim;
            // Only gathered (~7 KB per token) but 1.5-1.8 GiB on E2B / E4B: host-mapped like an untied token_embd
            // (`OCAK_EMBD_VRAM=1` keeps it in VRAM).
            let ti = req_tensor(&g, "per_layer_token_embd.weight")?;
            let tok = if std::env::var("OCAK_EMBD_VRAM").is_err() && ti.n_bytes >= (64 << 20) {
                HipWeight {
                    buf: Arc::new(
                        ctx.host_mapped_buffer_from_slice(g.tensor_data(ti))
                            .map_err(|e| EngineError::Backend(e.to_string()))?,
                    ),
                    ty: hip_wtype(ti.ty)?,
                    k: ti.n_cols() as u32,
                    m: ti.n_rows() as u32,
                    hadamard: false,
                    gdn_v_perm: false,
                }
            } else {
                upload_weight(&mut slab, &g, ti, None)?
            };
            let mp = req_tensor(&g, "per_layer_model_proj.weight")?;
            let whole = upload_weight(&mut slab, &g, mp, None)?;
            let rb = mp.row_bytes();
            let mut per_layer = Vec::with_capacity(cfg.n_layer);
            for l in 0..cfg.n_layer {
                per_layer.push(HipWeight {
                    buf: Arc::new(
                        whole
                            .buf
                            .sub_buffer(l * d * rb, d * rb)
                            .map_err(|e| EngineError::Backend(e.to_string()))?,
                    ),
                    ty: whole.ty,
                    k: whole.k,
                    m: d as u32,
                    hadamard: false,
                    gdn_v_perm: false,
                });
            }
            (Some(tok), per_layer, Some(upload_f32(&mut slab, &g, "per_layer_proj_norm.weight")?))
        } else {
            (None, Vec::new(), None)
        };
        let ones = {
            let b = mk_f32(512)?;
            b.upload_at(0, bytemuck::cast_slice(&vec![1.0f32; 512]))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            b
        };

        let has_iq = embd.ty.is_iq()
            || output.as_ref().is_some_and(|w| w.ty.is_iq())
            || layers.iter().any(|l| {
                l.gate.ty.is_iq()
                    || l.up.ty.is_iq()
                    || l.down.ty.is_iq()
                    || match &l.mixer {
                        HipMixer::FullAttn {
                            wq,
                            wk,
                            wv,
                            wo,
                            head_gate_w,
                            ..
                        } => {
                            wq.ty.is_iq()
                                || wk.ty.is_iq()
                                || wv.ty.is_iq()
                                || wo.ty.is_iq()
                                || head_gate_w.as_ref().is_some_and(|w| w.ty.is_iq())
                        }
                        HipMixer::ShortConv { in_proj, out_proj, .. } => in_proj.ty.is_iq() || out_proj.ty.is_iq(),
                        HipMixer::DeltaNet {
                            wqkv,
                            wgate,
                            walpha,
                            wbeta,
                            wout,
                            ..
                        } => wqkv.ty.is_iq() || wgate.ty.is_iq() || walpha.ty.is_iq() || wbeta.ty.is_iq() || wout.ty.is_iq(),
                    }
            });
        let (iq_kernels, iq_tbl) = if has_iq || cfg.moe.is_some() {
            let tbl_data = ocak_gguf::iq_tables::packed_gpu_table();
            let tbl = Arc::new(ctx.buffer_from_slice(&tbl_data).map_err(|e| EngineError::Backend(e.to_string()))?);
            let iqk = if has_iq {
                Some(Arc::new(
                    HipIqKernels::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?,
                ))
            } else {
                None
            };
            (iqk, Some(tbl))
        } else {
            (None, None)
        };

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.kv_dim();
        // Per-layer regions: 32 KV values are 9 words at 8 bits (8 int8 words + the f32 scale) or 5 at 4 bits, K and V planes.
        let mut kv_layer_off = Vec::with_capacity(cfg.n_kv_layers + 1);
        let mut kv_total = 0usize;
        for (li, (nkv, hd)) in cfg.kv_layer_dims().into_iter().enumerate() {
            kv_layer_off.push(kv_total);
            let dim = nkv * hd;
            let pages = match &swa_plan {
                Some(p) if p.layer_swa.get(li).copied().unwrap_or(false) => p.pool_pages(),
                _ => n_pages,
            };
            // Words of one K block plus one V block per 32 values: 18 (Q8), 14 (K8+V4 / HK8V4), 10 (Q4 / HQ4), 8 (HK4V2).
            let pair_words = match kv_mode {
                1 => 18,
                2 | 4 => 14,
                3 | 5 => 10,
                6 => 8,
                _ => 0,
            };
            kv_total += if kv_mode != 0 {
                pages * 16 * dim.div_ceil(32) * pair_words * 4
            } else {
                pages * 2 * 16 * dim * 2
            };
        }
        let kv = ctx
            .alloc_buffer(kv_total.max(16))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let pt_buf = ctx
            .alloc_buffer((n_pages * 8).max(16) * 4)
            .map_err(|e| EngineError::Backend(e.to_string()))?;

        let scratch_ff = cfg.moe.map_or(cfg.n_ff, |m| m.scratch_ff(cfg.n_ff));
        let max_k = cfg.n_embd.max(scratch_ff).max(q_dim).max(max_v_dim);
        let pb = if g.file_len() <= SMALL_MODEL_BYTES {
            PREFILL_BATCH_SMALL_MODEL
        } else {
            PREFILL_BATCH_DEFAULT
        };
        let max_q_elems = max_k * pb;
        let xq = ctx.alloc_buffer(max_q_elems).map_err(|e| EngineError::Backend(e.to_string()))?;
        let xsc = ctx
            .alloc_buffer((max_q_elems / 32).max(1) * 16)
            .map_err(|e| EngineError::Backend(e.to_string()))?;

        // Alias disjoint mixer (FullAttn / ShortConv / DeltaNet) and FFN scratch buffers into one arena.
        let f32_b = |elems: usize| align256(elems.max(4) * 4);
        let qg_b = f32_b(if has_gated_q { 2 * q_dim * pb } else { 4 });
        let q_b = f32_b(q_dim * pb);
        let q_gate_b = f32_b(if has_gated_q || has_attn_gate { q_dim * pb } else { 4 });
        let hg_b = f32_b(cfg.n_head * pb);
        let kv_b = f32_b(kv_dim * pb);
        let g_attn = qg_b + q_b + q_gate_b + hg_b + kv_b * 2 + q_b;

        let bcx_b = f32_b(if has_shortconv { 3 * cfg.n_embd * pb } else { 4 });
        let sc_out_b = f32_b(if has_shortconv { cfg.n_embd * pb } else { 4 });
        let g_sc = bcx_b + sc_out_b;

        let conv_b = f32_b(max_conv_ch * pb);
        let vdim_b = f32_b(max_v_dim * pb);
        let vhd_b = f32_b(max_v_heads * pb);
        let g_dn = conv_b * 2 + vdim_b * 3 + vhd_b * 2;

        let ff_b = f32_b(scratch_ff * pb);
        // swiglu is elementwise (act[i] = silu(gate[i]) * up[i]), so act aliases gate in-place.
        let g_ffn = ff_b * 2;

        let arena = ctx
            .alloc_buffer(g_attn.max(g_sc).max(g_dn).max(g_ffn))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let slice = |off: &mut usize, bytes: usize| -> Result<HipBuffer, EngineError> {
            let b = arena.sub_buffer(*off, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
            *off += bytes;
            Ok(b)
        };
        let mut a = 0usize;
        let qg = slice(&mut a, qg_b)?;
        let q = slice(&mut a, q_b)?;
        let q_gate = slice(&mut a, q_gate_b)?;
        let head_gate_buf = slice(&mut a, hg_b)?;
        let k = slice(&mut a, kv_b)?;
        let v = slice(&mut a, kv_b)?;
        let attn = slice(&mut a, q_b)?;

        let mut a = 0usize;
        let bcx = slice(&mut a, bcx_b)?;
        let sc_out = slice(&mut a, sc_out_b)?;

        let mut a = 0usize;
        let qkv_raw = slice(&mut a, conv_b)?;
        let qkv_conv = slice(&mut a, conv_b)?;
        let z_buf = slice(&mut a, vdim_b)?;
        let alpha_buf = slice(&mut a, vhd_b)?;
        let beta_buf = slice(&mut a, vhd_b)?;
        let dn_out = slice(&mut a, vdim_b)?;
        let dn_norm = slice(&mut a, vdim_b)?;

        let mut a = 0usize;
        let gate = slice(&mut a, ff_b)?;
        let up = slice(&mut a, ff_b)?;
        let act = gate.clone();

        Ok(Self {
            prefill_batch: pb,
            ctx: Arc::clone(&ctx),
            stream,
            stream_b,
            stream_c,
            ev_fork,
            ev_join_b,
            ev_join_c,
            kernels,
            iq_kernels,
            iq_tbl,
            ops,
            ops_wide,
            ple_tok,
            ple_proj,
            ple_proj_norm,
            ple_raw: mk_f32(pb * ple_total)?,
            ple_tmp: mk_f32(pb * ple_total)?,
            ple_buf: mk_f32(pb * ple_total)?,
            ones,
            hops,
            moe_ops,
            router_logits: mk_f32(cfg.moe.map_or(4, |m| pb * m.n_expert))?,
            top_ids: mk_f32(cfg.moe.map_or(4, |m| pb * m.n_used))?,
            top_w: mk_f32(cfg.moe.map_or(4, |m| pb * m.n_used))?,
            moe_list: mk_f32(cfg.moe.map_or(4, |m| m.n_expert * (pb * m.n_used + 1)))?,
            moe_tmp: mk_f32(cfg.moe.map_or(4, |m| pb * m.n_used * cfg.n_embd))?,
            cache_slot_ids: mk_f32(32 * crate::expert_cache::MAX_IDS)?,
            cache_misses: mk_f32(1 + 2 * crate::expert_cache::MAX_IDS)?,
            shexp_gate: mk_f32(cfg.moe.map_or(4, |m| m.n_ff_shexp))?,
            shexp_up: mk_f32(cfg.moe.map_or(4, |m| m.n_ff_shexp))?,
            layers,
            embd,
            out_norm,
            rope_factors,
            output,
            kv,
            kv_layer_off,
            kv_mode: match kv_mode {
                4 => 2,
                5 => 3,
                6 => 4,
                m => m,
            },
            kv_hadamard_k: matches!(kv_mode, 5 | 6),
            kv_hadamard_v: matches!(kv_mode, 4..=6),
            pt_buf,
            swa: match swa_plan {
                Some(plan) => Some(HipSwa {
                    plan,
                    lease: 0,
                    pt: ctx
                        .alloc_buffer((n_pages * 8).max(16) * 4)
                        .map_err(|e| EngineError::Backend(e.to_string()))?,
                    last: Vec::new(),
                }),
                None => None,
            },
            pt_last: Vec::new(),
            // Slots sharing a prefix repeat its pages, so packed tables can exceed n_pages.
            max_pages: n_pages * 8,
            toks_buf: ctx.alloc_buffer(pb * 4).map_err(|e| EngineError::Backend(e.to_string()))?,
            x: mk_f32(cfg.n_embd * pb)?,
            xn: mk_f32(cfg.n_embd * pb)?,
            qg,
            q,
            q_gate,
            head_gate_buf,
            k,
            v,
            attn,
            o: mk_f32(cfg.n_embd * pb)?,
            bcx,
            sc_out,
            qkv_raw,
            qkv_conv,
            z_buf,
            alpha_buf,
            beta_buf,
            dn_out,
            dn_norm,
            gate,
            up,
            act,
            xq,
            xsc,
            hdmd_block_size,
            hdmd_signs,
            embd_inv_hadamard,
            // Split-K only activates for small-m projections (gx * gy < 40); 8 MiB suffices and
            // qmm_with_split clamps n_splits to the buffer size.
            split_buf: mk_f32(2 * 1024 * 1024)?,
            attn_part_out: mk_f32(cfg.n_head * WIDE_ATTN_SPLITS as usize * cfg.head_dim)?,
            attn_part_ml: mk_f32(cfg.n_head * WIDE_ATTN_SPLITS as usize * 2)?,
            slots_part_out: mk_f32(MAX_SLOT_ATTN * cfg.n_head * WIDE_ATTN_SPLITS as usize * cfg.head_dim)?,
            slots_part_ml: mk_f32(MAX_SLOT_ATTN * cfg.n_head * WIDE_ATTN_SPLITS as usize * 2)?,
            step_meta: ctx.alloc_buffer(16).map_err(|e| EngineError::Backend(e.to_string()))?,
            meta_pinned: ctx.alloc_pinned(16).map_err(|e| EngineError::Backend(e.to_string()))?,
            slot_meta: ctx.alloc_buffer(pb * 8).map_err(|e| EngineError::Backend(e.to_string()))?,
            rope_delta: 0,
            slot_delta: ctx.alloc_buffer(pb * 4).map_err(|e| EngineError::Backend(e.to_string()))?,
            ds_bufs: if cfg.rope_sections.is_some() {
                (0..cfg.n_deepstack)
                    .map(|_| mk_f32(cfg.n_embd * pb))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            },
            img_pos_buf: ctx.alloc_buffer(pb * 12).map_err(|e| EngineError::Backend(e.to_string()))?,
            image_n_ds: None,
            image_vis_end: 0,
            media_audio: false,
            slot_rows: Vec::new(),
            graph_argmax: None,
            graph_logits: None,
            graph_embd: None,
            graph_verify_argmax: [None, None, None],
            hidden_buf: mk_f32(cfg.n_embd)?,
            logits_buf: mk_f32(cfg.n_vocab)?,
            multi_logits: None,
            argmax_pv: mk_f32(256)?,
            argmax_pi: mk_f32(256)?,
            argmax_out: mk_f32(1)?,
            rec_snaps: None,
            slot_states: Vec::new(),
            rec_snap_slots: 0,
            verify_logits: None,
            verify_argmax: None,
            logits: vec![0f32; cfg.n_vocab],
            hidden: vec![0f32; cfg.n_embd],
            cfg,
        })
    }

    /// Stage `[token, pos]` for the decode/verify graphs: write the pinned buffer and enqueue
    /// an async copy on `self.stream` ahead of the graph launch. Every caller synchronizes the
    /// stream before returning, so the pinned bytes are never rewritten while a copy is pending.
    fn set_step_meta(&mut self, meta: [u32; 2]) -> Result<(), ocak_hip::HipError> {
        let full = [meta[0], meta[1], self.rope_delta as u32];
        self.meta_pinned.as_mut_slice()[..12].copy_from_slice(bytemuck::cast_slice(&full));
        // SAFETY: meta_pinned and step_meta live as long as self; the stream is synchronized
        // (by the caller) before meta_pinned is written again.
        unsafe { self.step_meta.upload_pinned_async(0, &self.meta_pinned, 12, &self.stream) }
    }

    /// The page table for a layer with sliding window `window` (0 = global attention).
    fn pt_for(&self, window: u32) -> &HipBuffer {
        match &self.swa {
            Some(s) if window > 0 => &s.pt,
            _ => &self.pt_buf,
        }
    }

    /// Uploads the SWA page table unless `swa.pt` already holds exactly these entries.
    fn upload_swa_pt(&mut self, want: &[u32]) -> Result<(), EngineError> {
        let Some(swa) = &mut self.swa else { return Ok(()) };
        if swa.last.len() >= want.len() && swa.last[..want.len()] == *want {
            return Ok(());
        }
        swa.pt
            .upload(bytemuck::cast_slice(want))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if swa.last.len() < want.len() {
            swa.last.resize(want.len(), 0);
        }
        swa.last[..want.len()].copy_from_slice(want);
        Ok(())
    }

    fn sync_page_table(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if page_table.len() > self.max_pages {
            return Err(EngineError::KvExhausted);
        }
        if let Some(swa) = &self.swa {
            let mut want = Vec::new();
            swa.plan.fill_table(swa.lease, page_table.len(), &mut want);
            self.upload_swa_pt(&want)?;
        }
        if self.pt_last.as_slice() != page_table {
            self.pt_buf
                .upload(bytemuck::cast_slice(page_table))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.pt_last.clear();
            self.pt_last.extend_from_slice(page_table);
        }
        Ok(())
    }

    fn qmv(&self, w: &HipWeight, s: &HipStream, x_f32: &HipBuffer, y: &HipBuffer) -> Result<(), ocak_hip::HipError> {
        if w.ty.is_iq() {
            self.iq_kernels
                .as_ref()
                .unwrap()
                .qmv(w.ty, s, &w.buf, &self.xq, &self.xsc, y, self.iq_tbl.as_ref().unwrap(), w.k, w.m, 1)
        } else {
            self.kernels.qmv(w.ty, s, &w.buf, x_f32, &self.xq, &self.xsc, y, w.k, w.m, 1)
        }
    }

    fn qmm(&self, w: &HipWeight, s: &HipStream, x_f32: &HipBuffer, y: &HipBuffer, batch: u32) -> Result<(), ocak_hip::HipError> {
        if w.ty.is_iq() {
            self.iq_kernels.as_ref().unwrap().qmm_with_split(
                w.ty,
                s,
                &w.buf,
                &self.xq,
                &self.xsc,
                y,
                self.iq_tbl.as_ref().unwrap(),
                Some(&self.split_buf),
                w.k,
                w.m,
                batch,
            )
        } else {
            self.kernels.qmm_with_split(
                w.ty,
                s,
                &w.buf,
                x_f32,
                &self.xq,
                &self.xsc,
                y,
                Some(&self.split_buf),
                w.k,
                w.m,
                batch,
            )
        }
    }

    fn hadamard_q8(
        &self,
        s: &HipStream,
        src: &HipBuffer,
        k: u32,
        batch: u32,
        gdn_perm: Option<(u32, u32, u32)>,
    ) -> Result<(), ocak_hip::HipError> {
        let signs = self.hdmd_signs.get(&k).map(|b| b.as_ref());
        self.ops
            .hadamard_q8(s, src, signs, None, &self.xq, &self.xsc, k, self.hdmd_block_size, batch, gdn_perm)
    }

    /// Gated FFN activation `act = f(gate) * up` (SwiGLU, or gated GELU for Gemma).
    fn act_gate(&self, s: &HipStream, n: u32) -> Result<(), ocak_hip::HipError> {
        if self.cfg.act_gelu {
            self.ops.geglu(s, &self.gate, &self.up, &self.act, n)
        } else {
            self.ops.swiglu(s, &self.gate, &self.up, &self.act, n)
        }
    }

    /// Applies the input-embedding scale (Gemma) and the inverse Hadamard (Prism) after an embedding lookup.
    fn kv_hadamard_bs(hd: u32) -> Option<u32> {
        if hd.is_power_of_two() && (32..=1024).contains(&hd) {
            Some(hd)
        } else if hd.is_multiple_of(32) {
            Some(32)
        } else {
            None
        }
    }

    fn maybe_inv_hadamard_embd(&self, s: &HipStream, batch: u32) -> Result<(), ocak_hip::HipError> {
        self.embd_post(s, batch, true)
    }

    /// `maybe_inv_hadamard_embd`; `scale`: false for image embeddings, which the model takes unscaled.
    fn embd_post(&self, s: &HipStream, batch: u32, scale: bool) -> Result<(), ocak_hip::HipError> {
        if scale && self.cfg.embd_scale != 1.0 {
            self.ops.scale(s, &self.x, self.cfg.embd_scale, batch * self.cfg.n_embd as u32)?;
        }
        if self.embd_inv_hadamard {
            let ne = self.cfg.n_embd as u32;
            let signs = self.hdmd_signs.get(&ne).map(|b| b.as_ref());
            self.ops
                .hadamard(s, &self.x, signs, &self.x, ne, self.hdmd_block_size, batch, true, None)?;
        }
        Ok(())
    }

    fn pre_norm(&self, s: &HipStream, norm: Option<&HipBuffer>, ne: u32, batch: u32, with_q8: bool) -> Result<(), ocak_hip::HipError> {
        match norm {
            Some(w) if with_q8 => self.ops.rms_norm_q8(s, &self.x, w, &self.xn, &self.xq, &self.xsc, ne, self.cfg.eps),
            Some(w) => self.kernels.rms_norm(s, &self.x, w, &self.xn, ne, batch, self.cfg.eps),
            None => {
                self.xn.copy_from_at_async(0, &self.x, 0, (ne * batch) as usize * 4, s)?;
                if with_q8 {
                    self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, ne * batch / 32)?;
                }
                Ok(())
            }
        }
    }

    fn add_post_and_next_norm_q8(
        &self,
        s: &HipStream,
        post_norm: Option<&HipBuffer>,
        next_norm: Option<&HipBuffer>,
        ne: u32,
        eps: f32,
    ) -> Result<(), ocak_hip::HipError> {
        match (post_norm, next_norm) {
            (Some(pn), Some(nn)) => self
                .hops
                .post_rms_add_rms_norm_q8(s, &self.x, &self.o, pn, nn, &self.xn, &self.xq, &self.xsc, ne, eps),
            (None, Some(nn)) => self
                .ops
                .add_rms_norm_q8(s, &self.x, &self.o, nn, &self.xn, &self.xq, &self.xsc, ne, eps),
            (Some(pn), None) => {
                self.kernels.rms_norm(s, &self.o, pn, &self.o, ne, 1, eps)?;
                self.ops.add(s, &self.x, &self.o, &self.x, ne)?;
                self.pre_norm(s, None, ne, 1, true)
            }
            (None, None) => {
                self.ops.add(s, &self.x, &self.o, &self.x, ne)?;
                self.pre_norm(s, None, ne, 1, true)
            }
        }
    }

    fn add_next_norm_batch(&self, s: &HipStream, next_norm: Option<&HipBuffer>, ne: u32, batch: u32) -> Result<(), ocak_hip::HipError> {
        match next_norm {
            Some(nn) => self.ops.add_rms_norm(s, &self.x, &self.o, nn, &self.xn, ne, batch, self.cfg.eps),
            None => {
                self.ops.add(s, &self.x, &self.o, &self.x, ne * batch)?;
                self.pre_norm(s, None, ne, batch, false)
            }
        }
    }

    /// Records the 1-token decode pass onto `s` using fused Q8 norms/swiglu/rope+kv/attn-merge
    /// and a 3-stream HIP Graph DAG (`wq/wk/wv`, `DeltaNet` projections, and `gate/up` concurrent).
    fn record_decode_step(&self, s: &HipStream, with_argmax: bool) -> Result<(), ocak_hip::HipError> {
        self.record_decode_step_inner(s, true, with_argmax)
    }

    fn record_decode_step_inner(&self, s: &HipStream, with_embed: bool, with_argmax: bool) -> Result<(), ocak_hip::HipError> {
        let ne = self.cfg.n_embd as u32;
        let nh = self.cfg.n_head as u32;
        let hd = self.cfg.head_dim as u32;
        let nr = self.cfg.n_rot as u32;
        let eps = self.cfg.eps;
        let mode = self.cfg.rope_mode;
        let sb = &self.stream_b;
        let sc = &self.stream_c;

        if with_embed {
            self.ops.embed_token_meta(
                s,
                &self.embd.buf,
                self.embd.ty,
                self.iq_tbl.as_deref(),
                &self.step_meta,
                &self.x,
                ne,
            )?;
            self.maybe_inv_hadamard_embd(s, 1)?;
        }
        self.pre_norm(s, self.layers[0].attn_norm.as_ref(), ne, 1, true)?;

        let trace = std::env::var_os("OCAK_HIP_TRACE_LAYERS").is_some();
        for (li, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                HipMixer::FullAttn {
                    wq,
                    wk,
                    wv,
                    wo,
                    bq,
                    bk,
                    bv,
                    bo,
                    attn_sinks,
                    q_norm,
                    k_norm,
                    gated_q,
                    n_head_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                    ..
                } => {
                    if wq.hadamard || wk.hadamard || wv.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                    }
                    self.ev_fork.record(s)?;
                    sb.wait_event(&self.ev_fork)?;
                    sc.wait_event(&self.ev_fork)?;

                    let q_dst = if *gated_q { &self.qg } else { &self.q };
                    self.qmv(wq, s, &self.xn, q_dst)?;
                    self.qmv(wk, sb, &self.xn, &self.k)?;
                    self.qmv(wv, sc, &self.xn, &self.v)?;
                    if let Some(hgw) = head_gate_w {
                        self.qmv(hgw, sc, &self.xn, &self.head_gate_buf)?;
                    }
                    if let Some(agw) = attn_gate_w {
                        self.qmv(agw, sb, &self.xn, &self.q_gate)?;
                    }

                    if *gated_q {
                        self.hops.split_qg(s, &self.qg, &self.q, &self.q_gate, nh, hd, 1)?;
                    }
                    if let Some(bq) = bq {
                        self.ops.add_bias(s, &self.q, bq, nh * hd, 1)?;
                    }
                    if let Some(bk) = bk {
                        self.ops.add_bias(sb, &self.k, bk, *n_head_kv * hd, 1)?;
                    }
                    if let Some(bv) = bv {
                        self.ops.add_bias(sc, &self.v, bv, *n_head_kv * hd, 1)?;
                    }
                    if let Some(qn) = q_norm {
                        let (qh, qhd) = qk_norm_dims(&self.cfg, nh, hd);
                        self.ops.rms_norm_heads(s, &self.q, qn, qhd, qh, eps)?;
                    }
                    if let Some(kn) = k_norm {
                        let (kh, khd) = qk_norm_dims(&self.cfg, *n_head_kv, hd);
                        self.ops.rms_norm_heads(sb, &self.k, kn, khd, kh, eps)?;
                    }

                    self.ev_join_b.record(sb)?;
                    self.ev_join_c.record(sc)?;
                    s.wait_event(&self.ev_join_b)?;
                    s.wait_event(&self.ev_join_c)?;

                    let kv_off = self.kv_layer_off[*kv_layer_idx];
                    let kv_hbs = (self.kv_hadamard_k || self.kv_hadamard_v)
                        .then(|| Self::kv_hadamard_bs(hd))
                        .flatten();
                    if let Some(bs) = kv_hbs {
                        if *use_rope_factors {
                            self.hops.rope_ext_or_meta(
                                s,
                                &self.q,
                                &self.k,
                                &self.rope_factors,
                                nh,
                                *n_head_kv,
                                hd,
                                nr,
                                0,
                                Some(&self.step_meta),
                                mode,
                                *rope_base,
                                true,
                                1,
                            )?;
                        } else {
                            self.ops
                                .rope_or_meta(s, &self.q, nh, hd, nr, 0, Some(&self.step_meta), *rope_base, mode, 1)?;
                            self.ops
                                .rope_or_meta(s, &self.k, *n_head_kv, hd, nr, 0, Some(&self.step_meta), *rope_base, mode, 1)?;
                        }
                        if self.kv_hadamard_k {
                            self.ops.hadamard(s, &self.q, None, &self.q, nh * hd, bs, 1, false, None)?;
                            self.ops.hadamard(s, &self.k, None, &self.k, *n_head_kv * hd, bs, 1, false, None)?;
                        }
                        if self.kv_hadamard_v {
                            self.ops.hadamard(s, &self.v, None, &self.v, *n_head_kv * hd, bs, 1, false, None)?;
                        }
                        self.ops.kv_write_or_meta(
                            s,
                            &self.k,
                            &self.v,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            0,
                            Some(&self.step_meta),
                            *n_head_kv * hd,
                            1,
                            self.kv_mode,
                        )?;
                    } else if *use_rope_factors {
                        self.hops.rope_ext_kv_write_meta(
                            s,
                            &self.q,
                            &self.k,
                            &self.v,
                            &self.rope_factors,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            nh,
                            *n_head_kv,
                            hd,
                            nr,
                            *rope_base,
                            mode,
                            true,
                            self.kv_mode,
                        )?;
                    } else {
                        self.ops.rope_qk_kv_write_meta(
                            s,
                            &self.q,
                            &self.k,
                            &self.v,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            nh,
                            *n_head_kv,
                            hd,
                            nr,
                            *rope_base,
                            mode,
                            self.kv_mode,
                        )?;
                    }

                    let elem_gate = *gated_q || attn_gate_w.is_some();
                    let unrot_v = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten();
                    self.ops.set_attn_sinks(attn_sinks.as_ref());
                    if wo.hadamard {
                        self.ops.attention_decode_split_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                        if let Some(bs) = unrot_v {
                            self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, 1, true, None)?;
                        }
                        if elem_gate {
                            self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, nh * hd)?;
                        }
                        if head_gate_w.is_some() {
                            self.hops.mul_head_sigmoid(s, &self.attn, &self.head_gate_buf, nh, hd, 1)?;
                        }
                        self.hadamard_q8(s, &self.attn, wo.k, 1, None)?;
                    } else if elem_gate || head_gate_w.is_some() {
                        self.ops.attention_decode_split_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                        if let Some(bs) = unrot_v {
                            self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, 1, true, None)?;
                        }
                        if elem_gate && head_gate_w.is_none() {
                            self.hops
                                .mul_sigmoid_q8(s, &self.attn, &self.q_gate, &self.xq, &self.xsc, nh * hd)?;
                        } else if !elem_gate && head_gate_w.is_some() {
                            self.hops
                                .mul_head_sigmoid_q8(s, &self.attn, &self.head_gate_buf, &self.xq, &self.xsc, nh, hd)?;
                        } else {
                            self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, nh * hd)?;
                            self.hops
                                .mul_head_sigmoid_q8(s, &self.attn, &self.head_gate_buf, &self.xq, &self.xsc, nh, hd)?;
                        }
                    } else if !hd.is_multiple_of(32) || unrot_v.is_some() {
                        self.ops.attention_decode_split_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                        if let Some(bs) = unrot_v {
                            self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, 1, true, None)?;
                        }
                        if wo.ty.uses_q8_act() {
                            self.kernels.quant_q8(s, &self.attn, &self.xq, &self.xsc, wo.k / 32)?;
                        }
                    } else {
                        self.ops.attention_decode_split_q8_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            &self.xq,
                            &self.xsc,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                    }
                    self.ops.set_attn_sinks(None);
                    self.qmv(wo, s, &self.attn, &self.o)?;
                    if let Some(bo) = bo {
                        self.ops.add_bias(s, &self.o, bo, ne, 1)?;
                    }
                }
                HipMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    if in_proj.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                    }
                    self.qmv(in_proj, s, &self.xn, &self.bcx)?;
                    if out_proj.hadamard {
                        self.hops
                            .shortconv_step(s, &self.bcx, conv_w, state, &self.sc_out, ne, *l_cache, 1)?;
                        self.hadamard_q8(s, &self.sc_out, out_proj.k, 1, None)?;
                    } else {
                        self.hops
                            .shortconv_step_q8(s, &self.bcx, conv_w, state, &self.sc_out, &self.xq, &self.xsc, ne, *l_cache)?;
                    }
                    self.qmv(out_proj, s, &self.sc_out, &self.o)?;
                }
                HipMixer::DeltaNet {
                    wqkv,
                    wgate,
                    walpha,
                    wbeta,
                    wout,
                    conv_w,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    conv_state,
                    ssm_state,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                } => {
                    if wqkv.hadamard || wgate.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                    }
                    self.ev_fork.record(s)?;
                    sb.wait_event(&self.ev_fork)?;
                    sc.wait_event(&self.ev_fork)?;

                    self.qmv(wqkv, s, &self.xn, &self.qkv_raw)?;
                    self.qmv(wgate, sb, &self.xn, &self.z_buf)?;
                    self.qmv(walpha, sc, &self.xn, &self.alpha_buf)?;
                    self.qmv(wbeta, sc, &self.xn, &self.beta_buf)?;

                    self.hops
                        .ssm_conv_silu(s, &self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv, 1)?;

                    self.ev_join_b.record(sb)?;
                    self.ev_join_c.record(sc)?;
                    s.wait_event(&self.ev_join_c)?;
                    self.hops.deltanet_step(
                        s,
                        &self.qkv_conv,
                        &self.alpha_buf,
                        &self.beta_buf,
                        dt_bias,
                        ssm_a,
                        ssm_state,
                        &self.dn_out,
                        *n_k_heads,
                        *n_v_heads,
                        *state_dim,
                        eps,
                        1,
                    )?;
                    s.wait_event(&self.ev_join_b)?;
                    if wout.hadamard {
                        self.hops.gated_rms_norm(
                            s,
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            1,
                        )?;
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        self.hadamard_q8(s, &self.dn_norm, wout.k, 1, perm)?;
                    } else {
                        self.hops.gated_rms_norm_q8(
                            s,
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            &self.xq,
                            &self.xsc,
                            *n_v_heads,
                            *state_dim,
                            eps,
                        )?;
                    }
                    self.qmv(wout, s, &self.dn_norm, &self.o)?;
                }
            }

            self.add_post_and_next_norm_q8(s, l.post_attn_norm.as_ref(), l.ffn_norm.as_ref(), ne, eps)?;

            if let Some(moe) = &l.moe {
                self.record_moe_decode(s, sb, sc, l, moe)?;
            } else {
                if l.gate.hadamard || l.up.hadamard {
                    self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                }
                self.ev_fork.record(s)?;
                sb.wait_event(&self.ev_fork)?;
                self.qmv(&l.gate, s, &self.xn, &self.gate)?;
                self.qmv(&l.up, sb, &self.xn, &self.up)?;
                self.ev_join_b.record(sb)?;
                s.wait_event(&self.ev_join_b)?;

                if l.down.hadamard {
                    self.act_gate(s, self.cfg.n_ff as u32)?;
                    self.hadamard_q8(s, &self.act, l.down.k, 1, None)?;
                } else if self.cfg.act_gelu {
                    self.ops
                        .geglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, self.cfg.n_ff as u32)?;
                } else {
                    self.ops
                        .swiglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, self.cfg.n_ff as u32)?;
                }
                self.qmv(&l.down, s, &self.act, &self.o)?;
            }

            let next_norm = if li + 1 < self.layers.len() {
                self.layers[li + 1].attn_norm.as_ref()
            } else {
                Some(&self.out_norm)
            };
            if self.cfg.loop_norm_after(li) {
                if let Some(pfn) = &l.post_ffw_norm {
                    self.kernels.rms_norm(s, &self.o, pfn, &self.o, ne, 1, eps)?;
                }
                self.ops.add(s, &self.x, &self.o, &self.x, ne)?;
                self.kernels.rms_norm(s, &self.x, &self.out_norm, &self.x, ne, 1, eps)?;
                self.pre_norm(s, next_norm, ne, 1, true)?;
            } else {
                self.add_post_and_next_norm_q8(s, l.post_ffw_norm.as_ref(), next_norm, ne, eps)?;
            }
            if trace {
                s.synchronize()?;
                let mut v = vec![0f32; self.cfg.n_embd];
                self.xn.download_at(0, bytemuck::cast_slice_mut(&mut v))?;
                let sum: f64 = v.iter().map(|&x| x as f64).sum();
                let hash: u64 = v
                    .iter()
                    .fold(0u64, |acc, &x| acc.wrapping_mul(1315423911).wrapping_add(x.to_bits() as u64));
                eprintln!("[trace decode] L{li:02} sum={sum:.6} hash={hash:016x} first4={:?}", &v[..4]);
            }
        }

        let head = self.output.as_ref().unwrap_or(&self.embd);
        if head.hadamard {
            self.hadamard_q8(s, &self.xn, ne, 1, None)?;
        }
        self.qmv(head, s, &self.xn, &self.logits_buf)?;
        if self.cfg.logit_softcap > 0.0 {
            self.ops
                .softcap(s, &self.logits_buf, self.cfg.logit_softcap, self.cfg.n_vocab as u32)?;
        }
        if with_argmax {
            self.ops.argmax(
                s,
                &self.logits_buf,
                &self.argmax_pv,
                &self.argmax_pi,
                &self.argmax_out,
                self.cfg.n_vocab as u32,
            )?;
        }
        Ok(())
    }

    fn ensure_rec_snaps(&mut self, min_slots: usize) -> Result<(), EngineError> {
        let want = min_slots.max(default_mtp_drafts()).clamp(1, MAX_VERIFY - 1);
        if self.rec_snaps.is_some() && self.rec_snap_slots >= want {
            return Ok(());
        }
        // Reallocating snapshot buffers invalidates any captured verify graphs.
        self.graph_verify_argmax = [None, None, None];
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut snaps = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    snaps.push((self.ctx.alloc_buffer(state.size()).map_err(map_e)?, None));
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    let cs = self.ctx.alloc_buffer(conv_state.size() * want).map_err(map_e)?;
                    let ss = self.ctx.alloc_buffer(ssm_state.size() * want).map_err(map_e)?;
                    snaps.push((cs, Some(ss)));
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.rec_snaps = Some(snaps);
        self.rec_snap_slots = want;
        Ok(())
    }

    fn ensure_verify_bufs(&mut self) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        if self.verify_logits.is_none() {
            self.verify_logits = Some(self.ctx.alloc_buffer(MAX_VERIFY * self.cfg.n_vocab * 4).map_err(map_e)?);
        }
        if self.verify_argmax.is_none() {
            self.verify_argmax = Some(self.ctx.alloc_buffer(MAX_VERIFY * 4).map_err(map_e)?);
        }
        Ok(())
    }

    /// Runs all transformer layers for a prefill/verify batch (`2..=PREFILL_BATCH`) starting at `pos0`.
    /// When `use_meta` is true, reads `pos0` from `self.step_meta[1]` so the pass can be captured in a HIP Graph.
    /// When `snap_after` is true (speculative verify, `batch <= MAX_VERIFY`), saves post-token
    /// recurrent state snapshots for tokens `0..batch - 1` into `self.rec_snaps`.
    fn run_layers_prefill(
        &self,
        s: &HipStream,
        pos0: usize,
        use_meta: bool,
        batch: usize,
        snap_after: bool,
    ) -> Result<(), ocak_hip::HipError> {
        let b = batch as u32;
        let ne = self.cfg.n_embd as u32;
        let eps = self.cfg.eps;
        let mode = self.cfg.rope_mode;
        let meta = if use_meta { Some(&self.step_meta) } else { None };
        // RoPE position of the first token (the meta kernels add `step_meta[2]` themselves).
        let rpos0 = (pos0 as i64 + self.rope_delta as i64) as u32;
        let mut rec_snap_idx = 0usize;

        if let Some(ple_tok) = &self.ple_tok {
            // Gemma 4 per-layer inputs for every layer at once (see `ple_combine_f32`); `toks_buf` holds the tokens.
            let d = self.cfg.per_layer_dim;
            let total = (d * self.cfg.n_layer) as u32;
            self.ops.embed_tokens_batch(
                s,
                &ple_tok.buf,
                ple_tok.ty,
                self.iq_tbl.as_deref(),
                &self.toks_buf,
                &self.ple_raw,
                total,
                b,
            )?;
            if self.ple_proj.first().is_some_and(|w| w.ty.uses_q8_act()) {
                self.kernels
                    .quant_q8(s, &self.x, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
            }
            for (l, w) in self.ple_proj.iter().enumerate() {
                let dst = self.ple_tmp.sub_buffer(l * self.prefill_batch * d * 4, batch * d * 4)?;
                self.qmm(w, s, &self.x, &dst, b)?;
            }
            self.ops.ple_combine(
                s,
                &self.ple_tmp,
                &self.ple_raw,
                self.ple_proj_norm.as_ref().expect("ple norm"),
                &self.ple_buf,
                d as u32,
                self.cfg.n_layer as u32,
                self.prefill_batch as u32,
                b,
                eps,
                1.0 / (self.cfg.n_embd as f32).sqrt(),
            )?;
        }
        if let Some(first) = self.layers.first() {
            self.pre_norm(s, first.attn_norm.as_ref(), ne, b, false)?;
        }

        let trace = std::env::var_os("OCAK_HIP_TRACE_LAYERS").is_some();
        for (li, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                HipMixer::FullAttn {
                    wq,
                    wk,
                    wv,
                    wo,
                    bq,
                    bk,
                    bv,
                    bo,
                    attn_sinks,
                    q_norm,
                    k_norm,
                    gated_q,
                    n_head_kv,
                    head_dim: layer_hd,
                    n_head: layer_nh,
                    n_rot: layer_nr,
                    writes_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                } => {
                    // Per-layer geometry (equals the model-wide values except for Gemma 4) and the kernel bundle
                    // that handles this head width.
                    let (hd, nh, nr) = (*layer_hd, *layer_nh, *layer_nr);
                    let ops: &HipDenseOps = if hd > 256 {
                        self.ops_wide.as_deref().expect("wide ops")
                    } else {
                        &self.ops
                    };
                    ops.set_attn_sinks(attn_sinks.as_ref());
                    if wq.hadamard || wk.hadamard || wv.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None)?;
                    } else if wq.ty.uses_q8_act()
                        || wk.ty.uses_q8_act()
                        || wv.ty.uses_q8_act()
                        || head_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act())
                        || attn_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act())
                    {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    let q_dst = if *gated_q { &self.qg } else { &self.q };
                    if use_meta {
                        let sb = &self.stream_b;
                        let sc = &self.stream_c;
                        self.ev_fork.record(s)?;
                        sb.wait_event(&self.ev_fork)?;
                        sc.wait_event(&self.ev_fork)?;
                        self.qmm(wq, s, &self.xn, q_dst, b)?;
                        self.qmm(wk, sb, &self.xn, &self.k, b)?;
                        self.qmm(wv, sc, &self.xn, &self.v, b)?;
                        if let Some(hgw) = head_gate_w {
                            self.qmm(hgw, sc, &self.xn, &self.head_gate_buf, b)?;
                        }
                        if let Some(agw) = attn_gate_w {
                            self.qmm(agw, sb, &self.xn, &self.q_gate, b)?;
                        }
                        self.ev_join_b.record(sb)?;
                        self.ev_join_c.record(sc)?;
                        s.wait_event(&self.ev_join_b)?;
                        s.wait_event(&self.ev_join_c)?;
                    } else {
                        self.qmm(wq, s, &self.xn, q_dst, b)?;
                        if *writes_kv {
                            self.qmm(wk, s, &self.xn, &self.k, b)?;
                            self.qmm(wv, s, &self.xn, &self.v, b)?;
                        }
                        if let Some(hgw) = head_gate_w {
                            self.qmm(hgw, s, &self.xn, &self.head_gate_buf, b)?;
                        }
                        if let Some(agw) = attn_gate_w {
                            self.qmm(agw, s, &self.xn, &self.q_gate, b)?;
                        }
                    }

                    if *gated_q {
                        self.hops.split_qg(s, &self.qg, &self.q, &self.q_gate, nh, hd, b)?;
                    }
                    if let Some(bq) = bq {
                        self.ops.add_bias(s, &self.q, bq, nh * hd, b)?;
                    }
                    if let Some(bk) = bk {
                        self.ops.add_bias(s, &self.k, bk, *n_head_kv * hd, b)?;
                    }
                    if let Some(bv) = bv {
                        self.ops.add_bias(s, &self.v, bv, *n_head_kv * hd, b)?;
                    }
                    if let Some(qn) = q_norm {
                        let (qh, qhd) = qk_norm_dims(&self.cfg, nh, hd);
                        self.ops.rms_norm_heads(s, &self.q, qn, qhd, qh * b, eps)?;
                    }
                    if *writes_kv {
                        if let Some(kn) = k_norm {
                            let (kh, khd) = qk_norm_dims(&self.cfg, *n_head_kv, hd);
                            self.ops.rms_norm_heads(s, &self.k, kn, khd, kh * b, eps)?;
                        }
                        if self.cfg.spec().v_norm_unweighted {
                            // Unweighted per-head V normalization (e.g. Gemma 4).
                            self.ops.rms_norm_heads(s, &self.v, &self.ones, hd, *n_head_kv * b, eps)?;
                        }
                    }

                    if !self.slot_rows.is_empty() {
                        // One decode step per sequence: each row has its own position and page table (device-side in
                        // `slot_meta`, rope offsets in `slot_delta`), so RoPE, the KV write and the attention each
                        // take one launch for all rows, not one per row.
                        let (q_row, k_row) = ((nh * hd) as usize * 4, (*n_head_kv * hd) as usize * 4);
                        let kv_off = self.kv_layer_off[*kv_layer_idx];
                        let pt = self.pt_for(*sliding_window);
                        let n_rows = self.slot_rows.len() as u32;
                        if *use_rope_factors {
                            for (bi, r) in self.slot_rows.iter().enumerate() {
                                let q_b = self.q.sub_buffer(bi * q_row, q_row)?;
                                let k_b = self.k.sub_buffer(bi * k_row, k_row)?;
                                let nkv = if *writes_kv { *n_head_kv } else { 0 };
                                self.hops.rope_ext_or_meta(
                                    s,
                                    &q_b,
                                    &k_b,
                                    &self.rope_factors,
                                    nh,
                                    nkv,
                                    hd,
                                    nr,
                                    r.rope_pos,
                                    None,
                                    mode,
                                    *rope_base,
                                    true,
                                    1,
                                )?;
                            }
                        } else {
                            ops.rope_slots(s, &self.q, &self.slot_meta, &self.slot_delta, nh, hd, nr, *rope_base, mode, n_rows)?;
                            if *writes_kv {
                                ops.rope_slots(
                                    s,
                                    &self.k,
                                    &self.slot_meta,
                                    &self.slot_delta,
                                    *n_head_kv,
                                    hd,
                                    nr,
                                    *rope_base,
                                    mode,
                                    n_rows,
                                )?;
                            }
                        }
                        if let Some(bs) = self.kv_hadamard_k.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                            self.ops.hadamard(s, &self.q, None, &self.q, nh * hd, bs, n_rows, false, None)?;
                            if *writes_kv {
                                self.ops
                                    .hadamard(s, &self.k, None, &self.k, *n_head_kv * hd, bs, n_rows, false, None)?;
                            }
                        }
                        if *writes_kv {
                            if let Some(bs) = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                                self.ops
                                    .hadamard(s, &self.v, None, &self.v, *n_head_kv * hd, bs, n_rows, false, None)?;
                            }
                            ops.kv_write_slots(
                                s,
                                &self.k,
                                &self.v,
                                &self.kv,
                                kv_off,
                                pt,
                                &self.slot_meta,
                                *n_head_kv * hd,
                                n_rows,
                                self.kv_mode,
                            )?;
                        }
                        self.ops.set_attn_sinks(attn_sinks.as_ref());
                        let splits = if hd > 256 { WIDE_ATTN_SPLITS } else { DECODE_ATTN_SPLITS };
                        if self.slot_rows.len() <= MAX_SLOT_ATTN {
                            ops.attention_decode_split_slots(
                                s,
                                &self.q,
                                &self.kv,
                                kv_off,
                                pt,
                                &self.slot_meta,
                                &self.slots_part_out,
                                &self.slots_part_ml,
                                &self.attn,
                                nh,
                                *n_head_kv,
                                hd,
                                *sliding_window,
                                splits,
                                self.kv_mode,
                                n_rows,
                                self.cfg.attn_softcap,
                            )?;
                        } else {
                            for (bi, r) in self.slot_rows.iter().enumerate() {
                                let q_b = self.q.sub_buffer(bi * q_row, q_row)?;
                                let out_b = self.attn.sub_buffer(bi * q_row, q_row)?;
                                let pt_b = pt.sub_buffer(r.pt_off * 4, r.pt_len.max(1) * 4)?;
                                ops.attention_decode_split_or_meta(
                                    s,
                                    &q_b,
                                    &self.kv,
                                    kv_off,
                                    &pt_b,
                                    r.pos,
                                    None,
                                    &self.attn_part_out,
                                    &self.attn_part_ml,
                                    &out_b,
                                    nh,
                                    *n_head_kv,
                                    hd,
                                    *sliding_window,
                                    splits,
                                    self.kv_mode,
                                    self.cfg.attn_softcap,
                                )?;
                            }
                        }
                    } else {
                        if let (Some(_), Some(sec)) = (self.image_n_ds, self.cfg.rope_sections) {
                            self.ops.rope_imrope_batch(
                                s,
                                &self.q,
                                &self.k,
                                &self.img_pos_buf,
                                nh,
                                *n_head_kv,
                                hd,
                                nr,
                                *rope_base,
                                [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
                                b,
                            )?;
                        } else if *use_rope_factors {
                            self.hops.rope_ext_or_meta(
                                s,
                                &self.q,
                                &self.k,
                                &self.rope_factors,
                                nh,
                                if *writes_kv { *n_head_kv } else { 0 },
                                hd,
                                nr,
                                pos0 as u32,
                                meta,
                                mode,
                                *rope_base,
                                true,
                                b,
                            )?;
                        } else {
                            ops.rope_or_meta(s, &self.q, nh, hd, nr, rpos0, meta, *rope_base, mode, b)?;
                            if *writes_kv {
                                ops.rope_or_meta(s, &self.k, *n_head_kv, hd, nr, rpos0, meta, *rope_base, mode, b)?;
                            }
                        }

                        let kv_off = self.kv_layer_off[*kv_layer_idx];
                        let kv_dim = *n_head_kv * hd;
                        if let Some(bs) = self.kv_hadamard_k.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                            self.ops.hadamard(s, &self.q, None, &self.q, nh * hd, bs, b, false, None)?;
                            if *writes_kv {
                                self.ops.hadamard(s, &self.k, None, &self.k, kv_dim, bs, b, false, None)?;
                            }
                        }
                        if *writes_kv {
                            if let Some(bs) = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                                self.ops.hadamard(s, &self.v, None, &self.v, kv_dim, bs, b, false, None)?;
                            }
                            ops.kv_write_or_meta(
                                s,
                                &self.k,
                                &self.v,
                                &self.kv,
                                kv_off,
                                self.pt_for(*sliding_window),
                                pos0 as u32,
                                meta,
                                kv_dim,
                                b,
                                self.kv_mode,
                            )?;
                        }
                        if (snap_after || self.cfg.spec().batched_decode) && batch <= MAX_VERIFY && self.image_vis_end == 0 {
                            // Use the exact same 8-way split-K attention + merge as 1-token decode
                            // so MTP verify is bitwise-identical to single-token decode.
                            let row_bytes = (nh as usize) * (hd as usize) * 4;
                            for t in 0..batch {
                                let q_t = self.q.sub_buffer(t * row_bytes, row_bytes)?;
                                let out_t = self.attn.sub_buffer(t * row_bytes, row_bytes)?;
                                let p_arg = if use_meta { t as u32 } else { (pos0 + t) as u32 };
                                ops.attention_decode_split_or_meta(
                                    s,
                                    &q_t,
                                    &self.kv,
                                    kv_off,
                                    self.pt_for(*sliding_window),
                                    p_arg,
                                    meta,
                                    &self.attn_part_out,
                                    &self.attn_part_ml,
                                    &out_t,
                                    nh,
                                    *n_head_kv,
                                    hd,
                                    *sliding_window,
                                    if hd > 256 { WIDE_ATTN_SPLITS } else { DECODE_ATTN_SPLITS },
                                    self.kv_mode,
                                    self.cfg.attn_softcap,
                                )?;
                            }
                        } else {
                            ops.attention_prefill_vis(
                                s,
                                &self.q,
                                &self.kv,
                                kv_off,
                                self.pt_for(*sliding_window),
                                &self.attn,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                meta,
                                *sliding_window,
                                b,
                                self.kv_mode,
                                self.image_vis_end,
                                self.cfg.attn_softcap,
                            )?;
                        }
                    }
                    ops.set_attn_sinks(None);
                    if let Some(bs) = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                        self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, b, true, None)?;
                    }
                    self.ops.set_attn_sinks(None);
                    if *gated_q || attn_gate_w.is_some() {
                        self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, b * nh * hd)?;
                    }
                    if head_gate_w.is_some() {
                        self.hops.mul_head_sigmoid(s, &self.attn, &self.head_gate_buf, nh, hd, b)?;
                    }
                    self.record_wo_batch(s, wo, b)?;
                    if let Some(bo) = bo {
                        self.ops.add_bias(s, &self.o, bo, ne, b)?;
                    }
                }
                HipMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    if in_proj.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None)?;
                    } else if in_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    self.qmm(in_proj, s, &self.xn, &self.bcx, b)?;
                    self.hops
                        .shortconv_step(s, &self.bcx, conv_w, state, &self.sc_out, ne, *l_cache, b)?;
                    rec_snap_idx += 1;
                    if out_proj.hadamard {
                        self.hadamard_q8(s, &self.sc_out, out_proj.k, b, None)?;
                    } else if out_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.sc_out, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    self.qmm(out_proj, s, &self.sc_out, &self.o, b)?;
                }
                HipMixer::DeltaNet {
                    wqkv,
                    wgate,
                    walpha,
                    wbeta,
                    wout,
                    conv_w,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    conv_state,
                    ssm_state,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                } => {
                    if wqkv.hadamard || wgate.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None)?;
                    } else if wqkv.ty.uses_q8_act() || wgate.ty.uses_q8_act() || walpha.ty.uses_q8_act() || wbeta.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    if use_meta {
                        let sb = &self.stream_b;
                        let sc = &self.stream_c;
                        self.ev_fork.record(s)?;
                        sb.wait_event(&self.ev_fork)?;
                        sc.wait_event(&self.ev_fork)?;
                        self.qmm(wqkv, s, &self.xn, &self.qkv_raw, b)?;
                        self.qmm(wgate, sb, &self.xn, &self.z_buf, b)?;
                        self.qmm(walpha, sc, &self.xn, &self.alpha_buf, b)?;
                        self.qmm(wbeta, sc, &self.xn, &self.beta_buf, b)?;
                        self.ev_join_b.record(sb)?;
                        self.ev_join_c.record(sc)?;
                        s.wait_event(&self.ev_join_b)?;
                        s.wait_event(&self.ev_join_c)?;
                    } else {
                        self.qmm(wqkv, s, &self.xn, &self.qkv_raw, b)?;
                        self.qmm(wgate, s, &self.xn, &self.z_buf, b)?;
                        self.qmm(walpha, s, &self.xn, &self.alpha_buf, b)?;
                        self.qmm(wbeta, s, &self.xn, &self.beta_buf, b)?;
                    }

                    if snap_after && (2..=MAX_VERIFY as u32).contains(&b) {
                        let snaps = self.rec_snaps.as_ref().unwrap();
                        let n_snaps = b - 1;
                        self.hops.ssm_conv_silu_snap(
                            s,
                            &self.qkv_raw,
                            conv_w,
                            conv_state,
                            &self.qkv_conv,
                            &snaps[rec_snap_idx].0,
                            *conv_ch,
                            *k_conv,
                            b,
                            n_snaps,
                        )?;
                        self.hops.deltanet_step_snap(
                            s,
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            snaps[rec_snap_idx].1.as_ref().unwrap(),
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            b,
                            n_snaps,
                        )?;
                    } else {
                        self.hops
                            .ssm_conv_silu(s, &self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv, b)?;
                        self.hops.deltanet_step(
                            s,
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            b,
                        )?;
                    }
                    rec_snap_idx += 1;
                    self.hops.gated_rms_norm(
                        s,
                        &self.dn_out,
                        ssm_norm,
                        &self.z_buf,
                        &self.dn_norm,
                        *n_v_heads,
                        *state_dim,
                        eps,
                        b,
                    )?;
                    if wout.hadamard {
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        self.hadamard_q8(s, &self.dn_norm, wout.k, b, perm)?;
                    } else if wout.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.dn_norm, &self.xq, &self.xsc, (batch * wout.k as usize / 32) as u32)?;
                    }
                    self.qmm(wout, s, &self.dn_norm, &self.o, b)?;
                }
            }

            if let Some(pan) = &l.post_attn_norm {
                self.kernels.rms_norm(s, &self.o, pan, &self.o, ne, b, eps)?;
            }
            self.add_next_norm_batch(s, l.ffn_norm.as_ref(), ne, b)?;

            self.record_ffn_batch(s, l, b, use_meta)?;

            if let Some(pfn) = &l.post_ffw_norm {
                self.kernels.rms_norm(s, &self.o, pfn, &self.o, ne, b, eps)?;
            }
            if let Some(n_ds) = self.image_n_ds {
                if li < n_ds {
                    self.ops
                        .add(s, &self.o, &self.ds_bufs[li], &self.o, (batch * self.cfg.n_embd) as u32)?;
                }
            }
            let next_norm = if li + 1 < self.layers.len() {
                self.layers[li + 1].attn_norm.as_ref()
            } else {
                Some(&self.out_norm)
            };
            if l.ple.is_some() || l.out_scale != 1.0 {
                // Per-layer embedding branch / layer output scale epilogue.
                let n = (batch * self.cfg.n_embd) as u32;
                self.ops.add(s, &self.x, &self.o, &self.x, n)?;
                if let Some(ple) = &l.ple {
                    let d = self.cfg.per_layer_dim;
                    if ple.inp_gate.ty.uses_q8_act() {
                        self.kernels.quant_q8(s, &self.x, &self.xq, &self.xsc, n / 32)?;
                    }
                    self.qmm(&ple.inp_gate, s, &self.x, &self.o, b)?;
                    // gelu(gate) * per-layer input of this layer ([layer][PREFILL_BATCH][d] slice)
                    let layer_in = self.ple_buf.sub_buffer(li * self.prefill_batch * d * 4, batch * d * 4)?;
                    self.ops.geglu(s, &self.o, &layer_in, &self.gate, (batch * d) as u32)?;
                    if ple.proj.ty.uses_q8_act() {
                        self.kernels.quant_q8(s, &self.gate, &self.xq, &self.xsc, (batch * d / 32) as u32)?;
                    }
                    self.qmm(&ple.proj, s, &self.gate, &self.o, b)?;
                    self.kernels.rms_norm(s, &self.o, &ple.post_norm, &self.o, ne, b, eps)?;
                    self.ops.add(s, &self.x, &self.o, &self.x, n)?;
                }
                if l.out_scale != 1.0 {
                    self.ops.scale(s, &self.x, l.out_scale, n)?;
                }
                self.pre_norm(s, next_norm, ne, b, false)?;
            } else if self.cfg.loop_norm_after(li) {
                let n = (batch * self.cfg.n_embd) as u32;
                self.ops.add(s, &self.x, &self.o, &self.x, n)?;
                self.kernels.rms_norm(s, &self.x, &self.out_norm, &self.x, ne, b, eps)?;
                self.pre_norm(s, next_norm, ne, b, false)?;
            } else {
                self.add_next_norm_batch(s, next_norm, ne, b)?;
            }
            if trace && !use_meta {
                s.synchronize()?;
                let mut v = vec![0f32; self.cfg.n_embd];
                self.xn.download_at(0, bytemuck::cast_slice_mut(&mut v))?;
                let sum: f64 = v.iter().map(|&x| x as f64).sum();
                let hash: u64 = v
                    .iter()
                    .fold(0u64, |acc, &x| acc.wrapping_mul(1315423911).wrapping_add(x.to_bits() as u64));
                eprintln!("[trace batch={b}] L{li:02} tok0 sum={sum:.6} hash={hash:016x} first4={:?}", &v[..4]);
            }
        }
        Ok(())
    }

    /// Prepares the activation operand of `w` for `rows` rows of `src` (row length `k`): the Hadamard
    /// rotation + Q8 quantization, or plain Q8 quantization for quantized weight types, or nothing.
    fn prep_act(&self, s: &HipStream, w: &HipWeight, src: &HipBuffer, k: u32, rows: u32) -> Result<(), ocak_hip::HipError> {
        if w.hadamard {
            self.hadamard_q8(s, src, k, rows, None)
        } else if w.ty.uses_q8_act() {
            self.kernels.quant_q8(s, src, &self.xq, &self.xsc, rows * k / 32)
        } else {
            Ok(())
        }
    }

    /// MoE router projection: uses wide 256-thread/row F32 matvec for long-K few-row routers (`<= 4` tokens).
    fn router_proj(
        &self,
        s: &HipStream,
        moe_ops: &ocak_hip::HipMoeOps,
        router: &HipWeight,
        src: &HipBuffer,
        rows: u32,
    ) -> Result<(), ocak_hip::HipError> {
        if rows <= 4 && router.ty == HipWType::F32 && router.k >= 2048 && router.k.is_multiple_of(4) && router.m <= 512 {
            moe_ops.qmv_f32_wg(s, &router.buf, src, &self.router_logits, router.k, router.m, rows)
        } else {
            self.qmm(router, s, src, &self.router_logits, rows)
        }
    }

    /// Attention output projection (`wo`) of `rows` rows of `self.attn` into `self.o`.
    fn record_wo_batch(&self, s: &HipStream, wo: &HipWeight, rows: u32) -> Result<(), ocak_hip::HipError> {
        self.prep_act(s, wo, &self.attn, wo.k, rows)?;
        self.qmm(wo, s, &self.attn, &self.o, rows)
    }

    /// Single-token MoE FFN (`minicpm5_moe`, `qwen3moe`): router + top-k + `sdot4` indexed expert matvecs + optional shared expert.
    /// Expects `self.xn` and its Q8 quantization (`self.xq`/`self.xsc`) to hold the FFN-normed hidden state; writes `self.o`.
    fn record_moe_decode(
        &self,
        s: &HipStream,
        sb: &HipStream,
        sc: &HipStream,
        l: &HipLayer,
        moe: &HipMoe,
    ) -> Result<(), ocak_hip::HipError> {
        let m = self.cfg.moe.as_ref().expect("moe config");
        let moe_ops = self.moe_ops.as_ref().expect("moe_ops");
        let tbl = self.iq_tbl.as_ref().expect("iq_tbl");
        let (ne, n_exp, n_used, n_ffe) = (self.cfg.n_embd as u32, m.n_expert as u32, m.n_used as u32, m.n_ff_exp as u32);

        // Overlap shared-expert gate/up on stream_c while router + routed experts run on s/sb (all read self.xq/xsc).
        if let Some([sg, su, _]) = &moe.shexp {
            self.ev_fork.record(s)?;
            sc.wait_event(&self.ev_fork)?;
            self.qmv(sg, sc, &self.xn, &self.shexp_gate)?;
            self.qmv(su, sc, &self.xn, &self.shexp_up)?;
            self.ev_join_c.record(sc)?;
        }

        self.router_proj(s, moe_ops, &moe.router, &self.xn, 1)?;
        if let Some(br) = &moe.b_router {
            self.ops.add_bias(s, &self.router_logits, br, n_exp, 1)?;
        }
        if m.sigmoid {
            let (bias, has_bias) = match &moe.exp_probs_b {
                Some(b) => (b, true),
                None => (&self.router_logits, false),
            };
            moe_ops.moe_topk(
                s,
                &self.router_logits,
                bias,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                has_bias,
                m.norm_weights,
                m.scale,
                1,
            )?;
        } else {
            moe_ops.moe_topk_softmax(s, &self.router_logits, &self.top_ids, &self.top_w, n_exp, n_used, m.scale, None, 1)?;
        }

        let cached = moe
            .cache
            .as_ref()
            .filter(|c| n_used <= c.slots && (n_used as usize) <= crate::expert_cache::MAX_IDS);
        if let Some(cache) = cached {
            cache.record(
                s,
                moe_ops,
                &self.top_ids,
                &self.cache_slot_ids,
                &self.cache_misses,
                n_used,
                n_exp,
                &[&l.gate.buf, &l.up.buf, &l.down.buf],
                &[moe.g_slice, moe.u_slice, moe.d_slice],
            )?;
        }
        let (ids_buf, g_buf, u_buf, d_buf) = match cached {
            Some(c) => (&self.cache_slot_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2]),
            None => (&self.top_ids, &*l.gate.buf, &*l.up.buf, &*l.down.buf),
        };

        self.ev_fork.record(s)?;
        sb.wait_event(&self.ev_fork)?;
        if !moe_ops.qmv_id_q8_batch(
            s,
            l.gate.ty,
            g_buf,
            &self.xq,
            &self.xsc,
            tbl,
            ids_buf,
            0,
            n_used,
            &self.gate,
            0,
            l.gate.k,
            l.gate.m,
            moe.g_slice,
            0,
        )? {
            moe_ops.qmv_id_batch(
                s,
                l.gate.ty,
                g_buf,
                tbl,
                ids_buf,
                0,
                n_used,
                &self.xn,
                0,
                0,
                &self.gate,
                0,
                l.gate.k,
                l.gate.m,
                moe.g_slice,
            )?;
        }
        if !moe_ops.qmv_id_q8_batch(
            sb,
            l.up.ty,
            u_buf,
            &self.xq,
            &self.xsc,
            tbl,
            ids_buf,
            0,
            n_used,
            &self.up,
            0,
            l.up.k,
            l.up.m,
            moe.u_slice,
            0,
        )? {
            moe_ops.qmv_id_batch(
                sb,
                l.up.ty,
                u_buf,
                tbl,
                ids_buf,
                0,
                n_used,
                &self.xn,
                0,
                0,
                &self.up,
                0,
                l.up.k,
                l.up.m,
                moe.u_slice,
            )?;
        }
        self.ev_join_b.record(sb)?;
        s.wait_event(&self.ev_join_b)?;

        if moe.shexp.is_some() {
            // Ensure stream_c finished reading self.xq/self.xsc before swiglu_q8 overwrites them.
            s.wait_event(&self.ev_join_c)?;
        }

        if let Some(bg) = &moe.bg {
            moe_ops.add_bias_id(s, &self.gate, bg, &self.top_ids, 0, 0, n_ffe, n_used)?;
        }
        if let Some(bu) = &moe.bu {
            moe_ops.add_bias_id(s, &self.up, bu, &self.top_ids, 0, 0, n_ffe, n_used)?;
        }
        if self.cfg.spec().swiglu_oai {
            self.ops
                .swiglu_oai_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, n_used * n_ffe, 1.702, 7.0)?;
        } else {
            self.ops
                .swiglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, n_used * n_ffe)?;
        }
        if !moe_ops.qmv_id_q8_batch(
            s,
            l.down.ty,
            d_buf,
            &self.xq,
            &self.xsc,
            tbl,
            ids_buf,
            0,
            n_used,
            &self.moe_tmp,
            0,
            l.down.k,
            l.down.m,
            moe.d_slice,
            n_ffe / 32,
        )? {
            moe_ops.qmv_id_batch(
                s,
                l.down.ty,
                d_buf,
                tbl,
                ids_buf,
                0,
                n_used,
                &self.act,
                0,
                n_ffe,
                &self.moe_tmp,
                0,
                l.down.k,
                l.down.m,
                moe.d_slice,
            )?;
        }
        if let Some(bd) = &moe.bd {
            moe_ops.add_bias_id(s, &self.moe_tmp, bd, &self.top_ids, 0, 0, ne, n_used)?;
        }
        moe_ops.add_scaled_id(s, &self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, 1)?;

        if let Some([sg, _, sd]) = &moe.shexp {
            self.ops
                .swiglu_q8(s, &self.shexp_gate, &self.shexp_up, &self.act, &self.xq, &self.xsc, sg.m)?;
            self.qmv(sd, s, &self.act, &self.moe_tmp)?;
            if let Some(gi) = &moe.shexp_gate_inp {
                if gi.ty.uses_q8_act() {
                    self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, ne / 32)?;
                }
                self.qmv(gi, s, &self.xn, &self.router_logits)?;
                self.hops.mul_head_sigmoid(s, &self.moe_tmp, &self.router_logits, 1, ne, 1)?;
            }
            self.ops.add(s, &self.o, &self.moe_tmp, &self.o, ne)?;
        }
        Ok(())
    }

    /// Batched MoE FFN (`minicpm5_moe`, `qwen3moe`, `gemma4`) over `rows` rows of `self.xn`, result in `self.o`.
    fn record_moe_batch(&self, s: &HipStream, l: &HipLayer, moe: &HipMoe, rows: u32) -> Result<(), ocak_hip::HipError> {
        if let Some(g4) = &moe.g4 {
            return self.record_gemma4_moe_batch(s, l, moe, g4, rows);
        }
        let m = self.cfg.moe.as_ref().expect("moe config");
        let moe_ops = self.moe_ops.as_ref().expect("moe_ops");
        let tbl = self.iq_tbl.as_ref().expect("iq_tbl");
        let (ne, n_exp, n_used, n_ffe) = (self.cfg.n_embd as u32, m.n_expert as u32, m.n_used as u32, m.n_ff_exp as u32);

        if moe.router.ty.uses_q8_act() || l.gate.ty.uses_q8_act() || l.up.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
        }
        self.router_proj(s, moe_ops, &moe.router, &self.xn, rows)?;
        if let Some(br) = &moe.b_router {
            self.ops.add_bias(s, &self.router_logits, br, n_exp, rows)?;
        }
        if m.sigmoid {
            let (bias, has_bias) = match &moe.exp_probs_b {
                Some(b) => (b, true),
                None => (&self.router_logits, false),
            };
            moe_ops.moe_topk(
                s,
                &self.router_logits,
                bias,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                has_bias,
                m.norm_weights,
                m.scale,
                rows,
            )?;
        } else {
            moe_ops.moe_topk_softmax(
                s,
                &self.router_logits,
                &self.top_ids,
                &self.top_w,
                n_exp,
                n_used,
                m.scale,
                None,
                rows,
            )?;
        }

        if rows >= 8 {
            moe_ops.moe_group(s, &self.top_ids, &self.moe_list, rows * n_used, n_exp, rows)?;
            if !moe_ops.qmm_grouped_q8(
                s,
                l.gate.ty,
                &l.gate.buf,
                &self.xq,
                &self.xsc,
                tbl,
                moe.g_slice,
                n_used,
                &self.gate,
                0,
                l.gate.k,
                l.gate.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    l.gate.ty,
                    &l.gate.buf,
                    tbl,
                    moe.g_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    &self.gate,
                    0,
                    l.gate.k,
                    l.gate.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
            if !moe_ops.qmm_grouped_q8(
                s,
                l.up.ty,
                &l.up.buf,
                &self.xq,
                &self.xsc,
                tbl,
                moe.u_slice,
                n_used,
                &self.up,
                0,
                l.up.k,
                l.up.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    l.up.ty,
                    &l.up.buf,
                    tbl,
                    moe.u_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    &self.up,
                    0,
                    l.up.k,
                    l.up.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
            if let Some(bg) = &moe.bg {
                moe_ops.add_bias_id(s, &self.gate, bg, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if let Some(bu) = &moe.bu {
                moe_ops.add_bias_id(s, &self.up, bu, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if self.cfg.spec().swiglu_oai {
                self.ops
                    .swiglu_oai(s, &self.gate, &self.up, &self.act, rows * n_used * n_ffe, 1.702, 7.0)?;
            } else {
                self.ops.swiglu(s, &self.gate, &self.up, &self.act, rows * n_used * n_ffe)?;
            }
            self.kernels
                .quant_q8(s, &self.act, &self.xq, &self.xsc, rows * n_used * n_ffe / 32)?;
            if !moe_ops.qmm_grouped_q8(
                s,
                l.down.ty,
                &l.down.buf,
                &self.xq,
                &self.xsc,
                tbl,
                moe.d_slice,
                1,
                &self.moe_tmp,
                0,
                l.down.k,
                l.down.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    l.down.ty,
                    &l.down.buf,
                    tbl,
                    moe.d_slice,
                    &self.act,
                    0,
                    n_ffe,
                    1,
                    &self.moe_tmp,
                    0,
                    l.down.k,
                    l.down.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
        } else {
            let xq_row_bytes = ne as usize;
            let xsc_row_bytes = (ne as usize / 32) * 16;
            for t in 0..rows {
                let slot_base = t * n_used;
                let y_off = t * n_used * n_ffe;
                let xq_t = self.xq.sub_buffer(t as usize * xq_row_bytes, xq_row_bytes)?;
                let xsc_t = self.xsc.sub_buffer(t as usize * xsc_row_bytes, xsc_row_bytes)?;
                if !moe_ops.qmv_id_q8_batch(
                    s,
                    l.gate.ty,
                    &l.gate.buf,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    &self.top_ids,
                    slot_base,
                    n_used,
                    &self.gate,
                    y_off,
                    l.gate.k,
                    l.gate.m,
                    moe.g_slice,
                    0,
                )? {
                    moe_ops.qmv_id_batch(
                        s,
                        l.gate.ty,
                        &l.gate.buf,
                        tbl,
                        &self.top_ids,
                        slot_base,
                        n_used,
                        &self.xn,
                        t * ne,
                        0,
                        &self.gate,
                        y_off,
                        l.gate.k,
                        l.gate.m,
                        moe.g_slice,
                    )?;
                }
                if !moe_ops.qmv_id_q8_batch(
                    s,
                    l.up.ty,
                    &l.up.buf,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    &self.top_ids,
                    slot_base,
                    n_used,
                    &self.up,
                    y_off,
                    l.up.k,
                    l.up.m,
                    moe.u_slice,
                    0,
                )? {
                    moe_ops.qmv_id_batch(
                        s,
                        l.up.ty,
                        &l.up.buf,
                        tbl,
                        &self.top_ids,
                        slot_base,
                        n_used,
                        &self.xn,
                        t * ne,
                        0,
                        &self.up,
                        y_off,
                        l.up.k,
                        l.up.m,
                        moe.u_slice,
                    )?;
                }
            }
            if let Some(bg) = &moe.bg {
                moe_ops.add_bias_id(s, &self.gate, bg, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if let Some(bu) = &moe.bu {
                moe_ops.add_bias_id(s, &self.up, bu, &self.top_ids, 0, 0, n_ffe, rows * n_used)?;
            }
            if self.cfg.spec().swiglu_oai {
                self.ops.swiglu_oai_q8(
                    s,
                    &self.gate,
                    &self.up,
                    &self.act,
                    &self.xq,
                    &self.xsc,
                    rows * n_used * n_ffe,
                    1.702,
                    7.0,
                )?;
            } else {
                self.ops
                    .swiglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, rows * n_used * n_ffe)?;
            }
            if !moe_ops.qmv_id_q8_batch(
                s,
                l.down.ty,
                &l.down.buf,
                &self.xq,
                &self.xsc,
                tbl,
                &self.top_ids,
                0,
                rows * n_used,
                &self.moe_tmp,
                0,
                l.down.k,
                l.down.m,
                moe.d_slice,
                n_ffe / 32,
            )? {
                for t in 0..rows {
                    let slot_base = t * n_used;
                    let a_off = t * n_used * n_ffe;
                    let tmp_off = t * n_used * ne;
                    moe_ops.qmv_id_batch(
                        s,
                        l.down.ty,
                        &l.down.buf,
                        tbl,
                        &self.top_ids,
                        slot_base,
                        n_used,
                        &self.act,
                        a_off,
                        n_ffe,
                        &self.moe_tmp,
                        tmp_off,
                        l.down.k,
                        l.down.m,
                        moe.d_slice,
                    )?;
                }
            }
        }
        if let Some(bd) = &moe.bd {
            moe_ops.add_bias_id(s, &self.moe_tmp, bd, &self.top_ids, 0, 0, ne, rows * n_used)?;
        }
        moe_ops.add_scaled_id(s, &self.o, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, rows)?;

        if let Some([sg, su, sd]) = &moe.shexp {
            if sg.ty.uses_q8_act() || su.ty.uses_q8_act() || moe.shexp_gate_inp.as_ref().is_some_and(|gi| gi.ty.uses_q8_act()) {
                self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
            }
            self.qmm(sg, s, &self.xn, &self.gate, rows)?;
            self.qmm(su, s, &self.xn, &self.up, rows)?;
            if let Some(gi) = &moe.shexp_gate_inp {
                self.qmm(gi, s, &self.xn, &self.router_logits, rows)?;
            }
            self.ops.swiglu(s, &self.gate, &self.up, &self.act, rows * sg.m)?;
            if sd.ty.uses_q8_act() {
                self.kernels.quant_q8(s, &self.act, &self.xq, &self.xsc, rows * sd.k / 32)?;
            }
            self.qmm(sd, s, &self.act, &self.moe_tmp, rows)?;
            if moe.shexp_gate_inp.is_some() {
                self.hops.mul_head_sigmoid(s, &self.moe_tmp, &self.router_logits, 1, ne, rows)?;
            }
            self.ops.add(s, &self.o, &self.moe_tmp, &self.o, rows * ne)?;
        }
        Ok(())
    }

    /// Executes Gemma 4 routed experts (`exp_gu` -> `geglu_split` -> `exp_down`) over token range `t0..t1`.
    /// Note arena aliasing: `self.act` aliases `self.gate` in-place, so `geglu_split` writes `&self.up`.
    #[allow(clippy::too_many_arguments)]
    fn run_g4_expert_range(
        &self,
        s: &HipStream,
        moe_ops: &ocak_hip::HipMoeOps,
        tbl: &HipBuffer,
        g4: &HipG4Moe,
        w_gu: &HipBuffer,
        w_d: &HipBuffer,
        ids_buf: &HipBuffer,
        t0: u32,
        t1: u32,
        ne: u32,
        n_used: u32,
        n_ffe: u32,
    ) -> Result<(), ocak_hip::HipError> {
        let gt_toks = t1 - t0;
        let gt_exps = gt_toks * n_used;
        let vgu = &g4.exp_gu;
        let vd = &g4.exp_down;

        if vgu.ty.uses_q8_act() {
            let xn_g = self.xn.sub_buffer((t0 * ne) as usize * 4, (gt_toks * ne) as usize * 4)?;
            self.kernels.quant_q8(s, &xn_g, &self.xq, &self.xsc, gt_toks * ne / 32)?;
        }
        for t in t0..t1 {
            let y_off = t * n_used * 2 * n_ffe;
            let dispatched = if vgu.ty.uses_q8_act() {
                let lt = t - t0;
                let xq_t = self.xq.sub_buffer((lt * ne) as usize, ne as usize)?;
                let xsc_t = self.xsc.sub_buffer((lt * ne / 32) as usize * 16, (ne / 32) as usize * 16)?;
                moe_ops.qmv_id_q8_batch(
                    s,
                    vgu.ty,
                    w_gu,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.gate,
                    y_off,
                    vgu.k,
                    vgu.m,
                    g4.gu_slice,
                    0,
                )?
            } else {
                false
            };
            if !dispatched {
                moe_ops.qmv_id_batch(
                    s,
                    vgu.ty,
                    w_gu,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.xn,
                    t * ne,
                    0,
                    &self.gate,
                    y_off,
                    vgu.k,
                    vgu.m,
                    g4.gu_slice,
                )?;
            }
        }
        let gate_g = self
            .gate
            .sub_buffer((t0 * n_used * 2 * n_ffe) as usize * 4, (gt_exps * 2 * n_ffe) as usize * 4)?;
        let up_g = self
            .up
            .sub_buffer((t0 * n_used * n_ffe) as usize * 4, (gt_exps * n_ffe) as usize * 4)?;
        moe_ops.geglu_split(s, &gate_g, &up_g, gt_exps, n_ffe)?;

        if vd.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &up_g, &self.xq, &self.xsc, gt_exps * n_ffe / 32)?;
        }
        let xq_row = (n_used * n_ffe) as usize;
        let xsc_row = (n_used * n_ffe / 32) as usize * 16;
        for t in t0..t1 {
            let tmp_off = t * n_used * ne;
            let dispatched = if vd.ty.uses_q8_act() {
                let lt = t - t0;
                let xq_t = self.xq.sub_buffer(lt as usize * xq_row, xq_row)?;
                let xsc_t = self.xsc.sub_buffer(lt as usize * xsc_row, xsc_row)?;
                moe_ops.qmv_id_q8_batch(
                    s,
                    vd.ty,
                    w_d,
                    &xq_t,
                    &xsc_t,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.moe_tmp,
                    tmp_off,
                    vd.k,
                    vd.m,
                    g4.d_slice,
                    n_ffe / 32,
                )?
            } else {
                false
            };
            if !dispatched {
                moe_ops.qmv_id_batch(
                    s,
                    vd.ty,
                    w_d,
                    tbl,
                    ids_buf,
                    t * n_used,
                    n_used,
                    &self.up,
                    t * n_used * n_ffe,
                    n_ffe,
                    &self.moe_tmp,
                    tmp_off,
                    vd.k,
                    vd.m,
                    g4.d_slice,
                )?;
            }
        }
        Ok(())
    }

    /// Gemma 4 routed layer on HIP: `o = post1(dense_mlp(xn)) + post2(sum_i w_i * down_i(geglu(gate_up_i(pre2(x)))))`.
    /// Reads `&self.x` and `&self.xn` (`ffn_norm(x)`), writes `&self.o`. Respects arena aliasing (`self.attn`
    /// overlaps `self.gate`/`up`, so router norm uses `&self.moe_tmp`; `self.act` aliases `self.gate`).
    fn record_gemma4_moe_batch(
        &self,
        s: &HipStream,
        l: &HipLayer,
        moe: &HipMoe,
        g4: &HipG4Moe,
        rows: u32,
    ) -> Result<(), ocak_hip::HipError> {
        let m = self.cfg.moe.as_ref().expect("moe config");
        let moe_ops = self.moe_ops.as_ref().expect("moe_ops");
        let tbl = self.iq_tbl.as_ref().expect("iq_tbl");
        let eps = self.cfg.eps;
        let (ne, n_exp, n_used, n_ffe) = (self.cfg.n_embd as u32, m.n_expert as u32, m.n_used as u32, m.n_ff_exp as u32);

        // 1) Dense MLP branch -> self.o (via self.gate/up/act).
        if l.gate.hadamard || l.up.hadamard {
            self.hadamard_q8(s, &self.xn, ne, rows, None)?;
        } else if l.gate.ty.uses_q8_act() || l.up.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
        }
        self.qmm(&l.gate, s, &self.xn, &self.gate, rows)?;
        self.qmm(&l.up, s, &self.xn, &self.up, rows)?;
        self.ops.geglu(s, &self.gate, &self.up, &self.act, rows * l.gate.m)?;
        self.prep_act(s, &l.down, &self.act, l.down.k, rows)?;
        self.qmm(&l.down, s, &self.act, &self.o, rows)?;
        self.kernels.rms_norm(s, &self.o, &g4.post1, &self.o, ne, rows, eps)?;

        // 2) Router input (-> self.moe_tmp) and expert input (-> self.xn), both from self.x.
        self.kernels.rms_norm(s, &self.x, &g4.router_w, &self.moe_tmp, ne, rows, eps)?;
        self.kernels.rms_norm(s, &self.x, &g4.pre2, &self.xn, ne, rows, eps)?;
        self.prep_act(s, &moe.router, &self.moe_tmp, ne, rows)?;
        self.router_proj(s, moe_ops, &moe.router, &self.moe_tmp, rows)?;
        moe_ops.moe_topk_softmax(
            s,
            &self.router_logits,
            &self.top_ids,
            &self.top_w,
            n_exp,
            n_used,
            m.scale,
            Some(&g4.escale),
            rows,
        )?;

        // 3) Routed experts -> self.moe_tmp (per-expert uncombined outputs).
        let (vgu, vd) = (&g4.exp_gu, &g4.exp_down);
        let grouped = rows >= if moe.in_gtt { 32 } else { 8 };
        let cached = moe
            .cache
            .as_ref()
            .filter(|c| !grouped && rows <= 32 && (n_used as usize) <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
        if let Some(cache) = cached.filter(|c| rows > c.group_tokens(n_used)) {
            let gt = cache.group_tokens(n_used);
            for t0 in (0..rows).step_by(gt as usize) {
                let t1 = (t0 + gt).min(rows);
                cache.record_at(
                    s,
                    moe_ops,
                    &self.top_ids,
                    t0 * n_used,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    (t1 - t0) * n_used,
                    n_exp,
                    &[&vgu.buf, &vd.buf],
                    &[g4.gu_slice, g4.d_slice],
                )?;
                self.run_g4_expert_range(
                    s,
                    moe_ops,
                    tbl,
                    g4,
                    &cache.bufs[0],
                    &cache.bufs[1],
                    &self.cache_slot_ids,
                    t0,
                    t1,
                    ne,
                    n_used,
                    n_ffe,
                )?;
            }
        } else if grouped {
            moe_ops.moe_group(s, &self.top_ids, &self.moe_list, rows * n_used, n_exp, rows)?;
            if vgu.ty.uses_q8_act() {
                self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
            }
            if !moe_ops.qmm_grouped_q8(
                s,
                vgu.ty,
                &vgu.buf,
                &self.xq,
                &self.xsc,
                tbl,
                g4.gu_slice,
                n_used,
                &self.gate,
                0,
                vgu.k,
                vgu.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    vgu.ty,
                    &vgu.buf,
                    tbl,
                    g4.gu_slice,
                    &self.xn,
                    0,
                    ne,
                    n_used,
                    &self.gate,
                    0,
                    vgu.k,
                    vgu.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
            moe_ops.geglu_split(s, &self.gate, &self.up, rows * n_used, n_ffe)?;
            if vd.ty.uses_q8_act() {
                self.kernels
                    .quant_q8(s, &self.up, &self.xq, &self.xsc, rows * n_used * n_ffe / 32)?;
            }
            if !moe_ops.qmm_grouped_q8(
                s,
                vd.ty,
                &vd.buf,
                &self.xq,
                &self.xsc,
                tbl,
                g4.d_slice,
                1,
                &self.moe_tmp,
                0,
                vd.k,
                vd.m,
                n_exp,
                Some(&self.moe_list),
                rows,
            )? {
                moe_ops.qmm_grouped(
                    s,
                    vd.ty,
                    &vd.buf,
                    tbl,
                    g4.d_slice,
                    &self.up,
                    0,
                    n_ffe,
                    1,
                    &self.moe_tmp,
                    0,
                    vd.k,
                    vd.m,
                    n_exp,
                    Some(&self.moe_list),
                    rows,
                )?;
            }
        } else {
            if let Some(cache) = cached {
                cache.record(
                    s,
                    moe_ops,
                    &self.top_ids,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    rows * n_used,
                    n_exp,
                    &[&vgu.buf, &vd.buf],
                    &[g4.gu_slice, g4.d_slice],
                )?;
            }
            let (wgu, wd, ids_buf) = match cached {
                Some(c) => (&c.bufs[0], &c.bufs[1], &self.cache_slot_ids),
                None => (&*vgu.buf, &*vd.buf, &self.top_ids),
            };
            self.run_g4_expert_range(s, moe_ops, tbl, g4, wgu, wd, ids_buf, 0, rows, ne, n_used, n_ffe)?;
        }

        // 4) Combine routed outputs (self.xn is free now), apply post2, and add to dense branch in self.o.
        moe_ops.add_scaled_id(s, &self.xn, 0, &self.moe_tmp, 0, &self.top_w, ne, 0, n_used, true, rows)?;
        self.kernels.rms_norm(s, &self.xn, &g4.post2, &self.xn, ne, rows, eps)?;
        self.ops.add(s, &self.o, &self.xn, &self.o, rows * ne)
    }

    /// Dense or MoE FFN of layer `l` over `rows` rows of `self.xn`, result in `self.o`. `forked` runs the gate
    /// and up projections on two streams (graph-captured verify paths).
    fn record_ffn_batch(&self, s: &HipStream, l: &HipLayer, rows: u32, forked: bool) -> Result<(), ocak_hip::HipError> {
        if let Some(moe) = &l.moe {
            return self.record_moe_batch(s, l, moe, rows);
        }
        let ne = self.cfg.n_embd as u32;
        if l.gate.hadamard || l.up.hadamard {
            self.hadamard_q8(s, &self.xn, ne, rows, None)?;
        } else if l.gate.ty.uses_q8_act() || l.up.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
        }
        if forked {
            let sb = &self.stream_b;
            self.ev_fork.record(s)?;
            sb.wait_event(&self.ev_fork)?;
            self.qmm(&l.gate, s, &self.xn, &self.gate, rows)?;
            self.qmm(&l.up, sb, &self.xn, &self.up, rows)?;
            self.ev_join_b.record(sb)?;
            s.wait_event(&self.ev_join_b)?;
        } else {
            self.qmm(&l.gate, s, &self.xn, &self.gate, rows)?;
            self.qmm(&l.up, s, &self.xn, &self.up, rows)?;
        }
        self.act_gate(s, rows * l.gate.m)?;
        self.prep_act(s, &l.down, &self.act, l.down.k, rows)?;
        self.qmm(&l.down, s, &self.act, &self.o, rows)
    }

    /// Output projection of `rows` rows of `src` into `out` (`rows * n_vocab` logits), with Gemma 2
    /// soft-capping when `softcap` and the model has it.
    fn run_lm_head_batch(
        &self,
        s: &HipStream,
        src: &HipBuffer,
        out: &HipBuffer,
        rows: u32,
        softcap: bool,
    ) -> Result<(), ocak_hip::HipError> {
        let head = self.output.as_ref().unwrap_or(&self.embd);
        self.prep_act(s, head, src, self.cfg.n_embd as u32, rows)?;
        self.qmm(head, s, src, out, rows)?;
        if softcap && self.cfg.logit_softcap > 0.0 {
            self.ops.softcap(s, out, self.cfg.logit_softcap, rows * self.cfg.n_vocab as u32)?;
        }
        Ok(())
    }

    fn run_lm_head(&self, hidden_src: &HipBuffer) -> Result<(), EngineError> {
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        if head.hadamard {
            self.hadamard_q8(&self.stream, hidden_src, self.cfg.n_embd as u32, 1, None)
                .map_err(map_e)?;
        } else if head.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, hidden_src, &self.xq, &self.xsc, (self.cfg.n_embd / 32) as u32)
                .map_err(map_e)?;
        }
        self.qmv(head, &self.stream, hidden_src, &self.logits_buf).map_err(map_e)?;
        // Gemma 2 final logit soft-capping: every single-row LM-head path goes through here.
        if self.cfg.logit_softcap > 0.0 {
            self.ops
                .softcap(&self.stream, &self.logits_buf, self.cfg.logit_softcap, self.cfg.n_vocab as u32)
                .map_err(map_e)?;
        }
        Ok(())
    }

    fn forward_batch_collect_hiddens_inner(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
        tail: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            self.forward(
                tokens[0],
                pos0,
                page_table,
                Out {
                    logits: out.logits,
                    hidden: true,
                },
            )?;
            return Ok(vec![self.hidden.clone()]);
        }
        for &tok in tokens {
            if tok as usize >= self.cfg.n_vocab {
                return Err(EngineError::Context(format!(
                    "token id {tok} out of range (n_vocab={})",
                    self.cfg.n_vocab
                )));
            }
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let ne = self.cfg.n_embd;
        let mut hiddens = Vec::with_capacity(tokens.len());

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.prefill_batch).min(tokens.len())];
            let chunk_end = offset + chunk.len();
            let is_last = chunk_end == tokens.len();
            self.toks_buf.upload_at(0, bytemuck::cast_slice(chunk)).map_err(map_e)?;
            self.ops
                .embed_tokens_batch(
                    &self.stream,
                    &self.embd.buf,
                    self.embd.ty,
                    self.iq_tbl.as_deref(),
                    &self.toks_buf,
                    &self.x,
                    ne as u32,
                    chunk.len() as u32,
                )
                .map_err(map_e)?;
            self.maybe_inv_hadamard_embd(&self.stream, chunk.len() as u32).map_err(map_e)?;
            self.run_layers_prefill(&self.stream, pos0 + offset, false, chunk.len(), false)
                .map_err(map_e)?;

            if is_last && out.logits {
                let last_off = (chunk.len() - 1) * ne * 4;
                self.hidden_buf
                    .copy_from_at_async(0, &self.xn, last_off, ne * 4, &self.stream)
                    .map_err(map_e)?;
                self.run_lm_head(&self.hidden_buf)?;
            }
            self.stream.synchronize().map_err(map_e)?;

            if let Some((first, rows)) = tail_chunk_window(tokens.len(), offset, chunk.len(), tail) {
                if first > 0 {
                    hiddens.resize_with(hiddens.len() + first, Vec::new);
                }
                let mut h_chunk = vec![0f32; rows * ne];
                self.xn
                    .download_at(first * ne * 4, bytemuck::cast_slice_mut(&mut h_chunk))
                    .map_err(map_e)?;
                for h in h_chunk.chunks_exact(ne) {
                    hiddens.push(h.to_vec());
                }
            } else {
                // Earlier chunk completely outside the requested tail: skip GPU->host download and row allocations.
                hiddens.resize_with(hiddens.len() + chunk.len(), Vec::new);
            }
            if is_last {
                self.hidden.copy_from_slice(hiddens.last().unwrap());
                if out.logits {
                    self.logits_buf
                        .download(bytemuck::cast_slice_mut(&mut self.logits))
                        .map_err(map_e)?;
                }
            }
            offset = chunk_end;
        }
        Ok(hiddens)
    }
}

/// Computes `(first_row_in_chunk, row_count)` to download for a prefill chunk `[offset .. offset + chunk_len]`
/// of a `total`-token batch when only the final `tail` rows are needed (`None` = all rows).
/// Returns `None` when the entire chunk lies before the requested tail.
fn tail_chunk_window(total: usize, offset: usize, chunk_len: usize, tail: Option<usize>) -> Option<(usize, usize)> {
    let keep_from = match tail {
        Some(t) => total.saturating_sub(t.max(1)),
        None => 0,
    };
    let chunk_end = offset + chunk_len;
    if chunk_end <= keep_from {
        return None;
    }
    let first = keep_from.saturating_sub(offset);
    Some((first, chunk_len - first))
}

impl Executor for HipExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let n = self.cfg.moe.as_ref()?.n_expert;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for ca in self.layers.iter().filter_map(|l| l.moe.as_ref().and_then(|m| m.cache.as_ref())) {
            ca.add_to(&mut t, n);
            any = true;
        }
        any.then_some(t)
    }

    fn swa_plan(&self) -> Option<&crate::swa_pool::SwaPlan> {
        self.swa.as_ref().map(|s| &s.plan)
    }

    fn set_swa_lease(&mut self, lease: usize) {
        if let Some(s) = &mut self.swa {
            s.lease = lease;
        }
    }

    fn name(&self) -> String {
        format!("HIP ({}, {})", self.ctx.info.name, self.ctx.info.gfx_arch)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    state.zero_async(&self.stream).map_err(map_e)?;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    conv_state.zero_async(&self.stream).map_err(map_e)?;
                    ssm_state.zero_async(&self.stream).map_err(map_e)?;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if self.cfg.spec().batched_decode {
            // Steps run through the batched layer loop (batch of one), not the decode graph.
            return self.forward_batch(&[token], pos, page_table, out);
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::Context(format!(
                "token id {token} out of range (n_vocab={})",
                self.cfg.n_vocab
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let meta = [token, pos as u32];
        self.set_step_meta(meta).map_err(map_e)?;
        // The kernel profiler synchronizes after every launch, which cannot be captured into a graph.
        if std::env::var_os("OCAK_HIP_TRACE_LAYERS").is_some() || std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            self.record_decode_step(&self.stream, false).map_err(map_e)?;
        } else {
            if self.graph_logits.is_none() {
                let g = self.stream.capture_graph(|s| self.record_decode_step(s, false)).map_err(map_e)?;
                self.graph_logits = Some(g);
            }
            self.graph_logits.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
        }
        self.stream.synchronize().map_err(map_e)?;
        if out.hidden {
            self.xn.download_at(0, bytemuck::cast_slice_mut(&mut self.hidden)).map_err(map_e)?;
        }
        if out.logits {
            self.logits_buf
                .download(bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(map_e)?;
        }
        Ok(())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        if self.cfg.spec().batched_decode {
            self.forward_batch(
                &[token],
                pos,
                page_table,
                Out {
                    logits: true,
                    hidden: false,
                },
            )?;
            return Ok(self
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32));
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::Context(format!(
                "token id {token} out of range (n_vocab={})",
                self.cfg.n_vocab
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let meta = [token, pos as u32];
        self.set_step_meta(meta).map_err(map_e)?;
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            self.record_decode_step(&self.stream, true).map_err(map_e)?;
        } else {
            if self.graph_argmax.is_none() {
                let g = self.stream.capture_graph(|s| self.record_decode_step(s, true)).map_err(map_e)?;
                self.graph_argmax = Some(g);
            }
            self.graph_argmax.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
        }
        self.stream.synchronize().map_err(map_e)?;
        let mut idx = [0u32; 1];
        self.argmax_out.download(bytemuck::cast_slice_mut(&mut idx)).map_err(map_e)?;
        Ok(Some(idx[0]))
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 && !self.cfg.spec().batched_decode {
            return self.forward(tokens[0], pos0, page_table, out);
        }
        for &tok in tokens {
            if tok as usize >= self.cfg.n_vocab {
                return Err(EngineError::Context(format!(
                    "token id {tok} out of range (n_vocab={})",
                    self.cfg.n_vocab
                )));
            }
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.prefill_batch).min(tokens.len())];
            let is_last = offset + chunk.len() == tokens.len();
            self.toks_buf.upload_at(0, bytemuck::cast_slice(chunk)).map_err(map_e)?;
            self.ops
                .embed_tokens_batch(
                    &self.stream,
                    &self.embd.buf,
                    self.embd.ty,
                    self.iq_tbl.as_deref(),
                    &self.toks_buf,
                    &self.x,
                    self.cfg.n_embd as u32,
                    chunk.len() as u32,
                )
                .map_err(map_e)?;
            self.maybe_inv_hadamard_embd(&self.stream, chunk.len() as u32).map_err(map_e)?;
            self.run_layers_prefill(&self.stream, pos0 + offset, false, chunk.len(), false)
                .map_err(map_e)?;

            if is_last && (out.logits || out.hidden) {
                let last_off = (chunk.len() - 1) * self.cfg.n_embd * 4;
                self.hidden_buf
                    .copy_from_at_async(0, &self.xn, last_off, self.cfg.n_embd * 4, &self.stream)
                    .map_err(map_e)?;
                if out.logits {
                    self.run_lm_head(&self.hidden_buf)?;
                }
            }
            self.stream.synchronize().map_err(map_e)?;

            if is_last && out.hidden {
                self.hidden_buf
                    .download(bytemuck::cast_slice_mut(&mut self.hidden))
                    .map_err(map_e)?;
            }
            if is_last && out.logits {
                self.logits_buf
                    .download(bytemuck::cast_slice_mut(&mut self.logits))
                    .map_err(map_e)?;
            }
            offset += chunk.len();
        }
        Ok(())
    }

    fn forward_batch_collect_hiddens(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.forward_batch_collect_hiddens_inner(tokens, pos0, page_table, out, None)
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.forward_batch_collect_hiddens_inner(
            tokens,
            pos0,
            page_table,
            Out {
                logits: true,
                hidden: true,
            },
            Some(tail.max(1)),
        )
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        let Some((mut ls, mut hs)) = self.forward_verify_logits(&tokens, pos0, page_table)? else {
            return Ok(None);
        };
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
        page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        let Some((idx, mut hs)) = self.forward_verify_argmax(&tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([idx[0], idx[1]], [h0, h1])))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        // The kernel profiler cannot run under graph capture: decline speculative verify so decode is plain.
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            return Ok(None);
        }
        let n = tokens.len();
        if !(2..=MAX_VERIFY).contains(&n) {
            return Ok(None);
        }
        self.ensure_rec_snaps(n - 1)?;
        self.ensure_verify_bufs()?;
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let ne = self.cfg.n_embd;
        let nv = self.cfg.n_vocab;

        self.toks_buf.upload_at(0, bytemuck::cast_slice(tokens)).map_err(map_e)?;
        self.ops
            .embed_tokens_batch(
                &self.stream,
                &self.embd.buf,
                self.embd.ty,
                self.iq_tbl.as_deref(),
                &self.toks_buf,
                &self.x,
                ne as u32,
                n as u32,
            )
            .map_err(map_e)?;
        self.maybe_inv_hadamard_embd(&self.stream, n as u32).map_err(map_e)?;
        self.run_layers_prefill(&self.stream, pos0, false, n, true).map_err(map_e)?;

        let v_logits = self.verify_logits.as_ref().unwrap();
        self.run_lm_head_batch(&self.stream, &self.xn, v_logits, n as u32, true)
            .map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)?;

        let mut l_all = vec![0f32; n * nv];
        let mut h_all = vec![0f32; n * ne];
        v_logits.download_at(0, bytemuck::cast_slice_mut(&mut l_all)).map_err(map_e)?;
        self.xn.download_at(0, bytemuck::cast_slice_mut(&mut h_all)).map_err(map_e)?;
        let ls: Vec<Vec<f32>> = l_all.chunks_exact(nv).map(|c| c.to_vec()).collect();
        let hs: Vec<Vec<f32>> = h_all.chunks_exact(ne).map(|c| c.to_vec()).collect();
        self.hidden.copy_from_slice(&hs[n - 1]);
        self.logits.copy_from_slice(&ls[n - 1]);
        Ok(Some((ls, hs)))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        // The kernel profiler cannot run under graph capture: decline speculative verify so decode is plain.
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            return Ok(None);
        }
        let n = tokens.len();
        if !(2..=MAX_VERIFY).contains(&n) {
            return Ok(None);
        }
        self.ensure_rec_snaps(n - 1)?;
        self.ensure_verify_bufs()?;
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let ne = self.cfg.n_embd;
        let nv = self.cfg.n_vocab;

        self.toks_buf.upload_at(0, bytemuck::cast_slice(tokens)).map_err(map_e)?;
        let meta = [0u32, pos0 as u32];
        self.set_step_meta(meta).map_err(map_e)?;

        if self.graph_verify_argmax[n - 2].is_none() {
            let g = self
                .stream
                .capture_graph(|s| {
                    self.ops.embed_tokens_batch(
                        s,
                        &self.embd.buf,
                        self.embd.ty,
                        self.iq_tbl.as_deref(),
                        &self.toks_buf,
                        &self.x,
                        ne as u32,
                        n as u32,
                    )?;
                    self.maybe_inv_hadamard_embd(s, n as u32)?;
                    self.run_layers_prefill(s, 0, true, n, true)?;
                    let head = self.output.as_ref().unwrap_or(&self.embd);
                    if head.hadamard {
                        self.hadamard_q8(s, &self.xn, ne as u32, n as u32, None)?;
                    } else if head.ty.uses_q8_act() {
                        self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, (n * ne / 32) as u32)?;
                    }
                    let v_logits = self.verify_logits.as_ref().unwrap();
                    let v_argmax = self.verify_argmax.as_ref().unwrap();
                    self.qmm(head, s, &self.xn, v_logits, n as u32)?;
                    for t in 0..n {
                        self.ops.argmax_at(
                            s,
                            v_logits,
                            t * nv * 4,
                            &self.argmax_pv,
                            &self.argmax_pi,
                            v_argmax,
                            t * 4,
                            nv as u32,
                        )?;
                    }
                    Ok(())
                })
                .map_err(map_e)?;
            self.graph_verify_argmax[n - 2] = Some(g);
        }
        self.graph_verify_argmax[n - 2]
            .as_ref()
            .unwrap()
            .launch(&self.stream)
            .map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)?;

        let v_argmax = self.verify_argmax.as_ref().unwrap();
        let mut idx = vec![0u32; n];
        let mut h_all = vec![0f32; n * ne];
        v_argmax.download_at(0, bytemuck::cast_slice_mut(&mut idx)).map_err(map_e)?;
        self.xn.download_at(0, bytemuck::cast_slice_mut(&mut h_all)).map_err(map_e)?;
        let hs: Vec<Vec<f32>> = h_all.chunks_exact(ne).map(|c| c.to_vec()).collect();
        self.hidden.copy_from_slice(&hs[n - 1]);
        Ok(Some((idx, hs)))
    }

    fn snapshot_recurrent(&mut self) -> Result<(), EngineError> {
        self.ensure_rec_snaps(1)?;
        let snaps = self.rec_snaps.as_ref().unwrap();
        if snaps.is_empty() {
            return Ok(());
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    snaps[idx]
                        .0
                        .copy_from_at_async(0, state, 0, state.size(), &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    snaps[idx]
                        .0
                        .copy_from_at_async(0, conv_state, 0, conv_state.size(), &self.stream)
                        .map_err(map_e)?;
                    snaps[idx]
                        .1
                        .as_ref()
                        .unwrap()
                        .copy_from_at_async(0, ssm_state, 0, ssm_state.size(), &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }

    fn max_verify_drafts(&self) -> usize {
        // ShortConv layers keep a single rollback snapshot, and only the Vulkan 2-token verify takes it.
        // Models with post-norms (Gemma, LFM3) decode through a fused post-norm + residual + norm + Q8 kernel
        // that the batched verify pass does not reproduce bit for bit, so drafts would not be lossless.
        // OCAK_HIP_FAST_MATH builds the verify path's activation quantizer with fast math while decode keeps the strict
        // fused kernels, so decode and verify can round differently (the engine turns MTP off for the same reason).
        if ocak_hip::fast_math_enabled()
            || self.cfg.has_post_norms
            || self
                .cfg
                .layer_kinds
                .iter()
                .any(|k| matches!(k, crate::config::LayerKind::ShortConv { .. }))
        {
            0
        } else {
            3
        }
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.prefill_batch
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if !self.cfg.is_hybrid {
            return Ok(false);
        }
        if self.slot_states.len() <= id {
            self.slot_states.resize_with(id + 1, || None);
        }
        if self.slot_states[id].is_some() {
            return Ok(true);
        }
        let mut v = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => match self.ctx.alloc_buffer(state.size()) {
                    Ok(b) => v.push((b, None)),
                    Err(_) => return Ok(false),
                },
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    match (self.ctx.alloc_buffer(conv_state.size()), self.ctx.alloc_buffer(ssm_state.size())) {
                        (Ok(a), Ok(b)) => v.push((a, Some(b))),
                        _ => return Ok(false),
                    }
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.slot_states[id] = Some(v);
        Ok(true)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.copy_slot_state(id, true)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.copy_slot_state(id, false)
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(s) = self.slot_states.get_mut(id) {
            *s = None;
        }
    }

    fn supports_hybrid_slots(&self) -> bool {
        self.cfg.is_hybrid
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        let mut d = want_drafts.min(self.max_verify_drafts());
        while d >= 1 {
            if self.ensure_rec_snaps(d).is_ok() && self.ensure_verify_bufs().is_ok() {
                return d;
            }
            d -= 1;
        }
        0
    }

    fn supports_recurrent_export(&self) -> bool {
        true
    }

    fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.stream.synchronize().map_err(map_e)?;
        let mut out = Vec::new();
        for l in &self.layers {
            let mut grab = |b: &HipBuffer| -> Result<(), EngineError> {
                let at = out.len();
                out.resize(at + b.size(), 0u8);
                b.download(&mut out[at..]).map_err(map_e)
            };
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => grab(state)?,
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    grab(conv_state)?;
                    grab(ssm_state)?;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        Ok(Some(out))
    }

    fn import_recurrent(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut total = 0usize;
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => total += state.size(),
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => total += conv_state.size() + ssm_state.size(),
                HipMixer::FullAttn { .. } => {}
            }
        }
        if total != data.len() {
            return Ok(false);
        }
        self.stream.synchronize().map_err(map_e)?;
        let mut at = 0usize;
        for l in &self.layers {
            let mut put = |b: &HipBuffer| -> Result<(), EngineError> {
                let n = b.size();
                b.upload(&data[at..at + n]).map_err(map_e)?;
                at += n;
                Ok(())
            };
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => put(state)?,
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    put(conv_state)?;
                    put(ssm_state)?;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        Ok(true)
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let Some(snaps) = self.rec_snaps.as_ref() else {
            return Ok(());
        };
        if snaps.is_empty() {
            return Ok(());
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    if k != 0 {
                        return Err(EngineError::Unsupported("short-conv rollback beyond token 0".into()));
                    }
                    state
                        .copy_from_at_async(0, &snaps[idx].0, 0, state.size(), &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    let (cs, ss) = (conv_state.size(), ssm_state.size());
                    conv_state
                        .copy_from_at_async(0, &snaps[idx].0, k * cs, cs, &self.stream)
                        .map_err(map_e)?;
                    ssm_state
                        .copy_from_at_async(0, snaps[idx].1.as_ref().unwrap(), k * ss, ss, &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }

    fn mtp_hip_verify_bytes(&self) -> u64 {
        // Mirrors ensure_rec_snaps + ensure_verify_bufs.
        let n_slots = default_mtp_drafts();
        let snaps: usize = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                HipMixer::ShortConv { state, .. } => state.size(),
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => (conv_state.size() + ssm_state.size()) * n_slots,
                HipMixer::FullAttn { .. } => 0,
            })
            .sum();
        (snaps + MAX_VERIFY * self.cfg.n_vocab * 4 + MAX_VERIFY * 4) as u64
    }

    fn mtp_hip_shared(&self) -> Option<HipMtpShared> {
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let head_hadamard = if head.hadamard {
            let signs = self.hdmd_signs.get(&head.k).map(Arc::clone);
            Some((signs, self.hdmd_block_size))
        } else {
            None
        };
        Some(HipMtpShared {
            ctx: Arc::clone(&self.ctx),
            kernels: Arc::clone(&self.kernels),
            iq_kernels: self.iq_kernels.as_ref().map(Arc::clone),
            iq_tbl: self.iq_tbl.as_ref().map(Arc::clone),
            ops: Arc::clone(&self.ops),
            hops: Arc::clone(&self.hops),
            head_buf: Arc::clone(&head.buf),
            head_ty: head.ty,
            head_k: head.k,
            head_m: head.m,
            head_hadamard,
        })
    }

    fn forward_embd(&mut self, embd: &[f32], pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if self.cfg.spec().batched_decode {
            return Err(EngineError::Unsupported(format!("{}: embedding input", self.cfg.arch)));
        }
        if embd.len() != self.cfg.n_embd {
            return Err(EngineError::Context(format!(
                "embedding length {} != n_embd {}",
                embd.len(),
                self.cfg.n_embd
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.x.upload_at(0, bytemuck::cast_slice(embd)).map_err(map_e)?;
        let meta = [0u32, pos as u32];
        self.set_step_meta(meta).map_err(map_e)?;
        // OCAK_HIP_PROFILE synchronizes after every launch, which a stream capture does not allow: run eagerly then.
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            self.record_decode_step_inner(&self.stream, false, false).map_err(map_e)?;
        } else {
            if self.graph_embd.is_none() {
                let g = self
                    .stream
                    .capture_graph(|s| self.record_decode_step_inner(s, false, false))
                    .map_err(map_e)?;
                self.graph_embd = Some(g);
            }
            self.graph_embd.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
        }
        self.stream.synchronize().map_err(map_e)?;
        if out.hidden {
            self.xn.download_at(0, bytemuck::cast_slice_mut(&mut self.hidden)).map_err(map_e)?;
        }
        if out.logits {
            self.logits_buf
                .download(bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(map_e)?;
        }
        Ok(())
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        if delta != 0 {
            let factors = self.layers.iter().any(|l| {
                matches!(
                    &l.mixer,
                    HipMixer::FullAttn {
                        use_rope_factors: true,
                        ..
                    }
                )
            });
            if factors || self.cfg.is_hybrid {
                return Err(EngineError::Unsupported(
                    "rope position offset not implemented for this model on HIP".into(),
                ));
            }
        }
        self.rope_delta = delta as i32;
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

    fn set_media_audio(&mut self, audio: bool) {
        self.media_audio = audio;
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
        let ne = self.cfg.n_embd;
        let n_ds = self.cfg.n_deepstack;
        let linear = self.cfg.image_linear_positions();
        if (self.cfg.rope_sections.is_none() && !linear)
            || self.cfg.is_hybrid
            || self.ds_bufs.len() != n_ds
            || embds.len() != rope.len()
            || embds.len() != deepstack.len()
            || embds.iter().any(|e| e.len() != ne)
            || deepstack.iter().any(|d| d.len() != n_ds || d.iter().any(|v| v.len() != ne))
        {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        let n = embds.len();
        // A bidirectional image block must be one batch: every token attends to keys written by the same pass.
        let bidir = self.cfg.image_bidirectional() && !self.media_audio;
        if bidir && n > self.prefill_batch {
            return Err(EngineError::Context(format!(
                "image of {n} tokens exceeds this model's image limit of {} tokens",
                self.prefill_batch
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut offset = 0usize;
        while offset < n {
            let end = (offset + self.prefill_batch).min(n);
            let cnt = end - offset;
            let is_last = end == n;
            let mut flat: Vec<f32> = Vec::with_capacity(cnt * ne);
            for e in &embds[offset..end] {
                flat.extend_from_slice(e);
            }
            self.x.upload_at(0, bytemuck::cast_slice(&flat)).map_err(map_e)?;
            for k in 0..n_ds {
                flat.clear();
                for d in &deepstack[offset..end] {
                    flat.extend_from_slice(d[k]);
                }
                self.ds_bufs[k].upload_at(0, bytemuck::cast_slice(&flat)).map_err(map_e)?;
            }
            self.img_pos_buf
                .upload_at(0, bytemuck::cast_slice(&rope[offset..end]))
                .map_err(map_e)?;
            self.embd_post(&self.stream, cnt as u32, false).map_err(map_e)?;
            if self.ple_tok.is_some() {
                // Gemma 4: image rows take the per-layer token row of token 0, as llama.cpp does.
                self.toks_buf.upload_at(0, bytemuck::cast_slice(&vec![0u32; cnt])).map_err(map_e)?;
            }
            self.image_n_ds = Some(n_ds);
            if bidir {
                self.image_vis_end = (pos0 + end) as u32;
            }
            let r = self.run_layers_prefill(&self.stream, pos0 + offset, false, cnt, false);
            self.image_n_ds = None;
            self.image_vis_end = 0;
            r.map_err(map_e)?;
            if is_last && (out.logits || out.hidden) {
                let last_off = (cnt - 1) * ne * 4;
                self.hidden_buf
                    .copy_from_at_async(0, &self.xn, last_off, ne * 4, &self.stream)
                    .map_err(map_e)?;
                if out.logits {
                    self.run_lm_head(&self.hidden_buf)?;
                }
            }
            self.stream.synchronize().map_err(map_e)?;
            if is_last && out.hidden {
                self.hidden_buf
                    .download(bytemuck::cast_slice_mut(&mut self.hidden))
                    .map_err(map_e)?;
            }
            if is_last && out.logits {
                self.logits_buf
                    .download(bytemuck::cast_slice_mut(&mut self.logits))
                    .map_err(map_e)?;
            }
            offset = end;
        }
        Ok(())
    }

    fn forward_multi_slot(&mut self, slots: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if slots.is_empty() || slots.len() > self.prefill_batch {
            return Ok(None);
        }
        if self.cfg.is_hybrid && !slots.iter().all(|s| matches!(self.slot_states.get(s.rec_slot), Some(Some(_)))) {
            return Ok(None);
        }
        for s in slots {
            if s.token as usize >= self.cfg.n_vocab {
                return Err(EngineError::Context(format!(
                    "token id {} out of range (n_vocab={})",
                    s.token, self.cfg.n_vocab
                )));
            }
        }
        let mut pt_packed = Vec::new();
        let mut slot_meta_host = Vec::with_capacity(slots.len() * 2);
        for s in slots {
            slot_meta_host.push(s.pos as u32);
            slot_meta_host.push(pt_packed.len() as u32);
            pt_packed.extend_from_slice(s.page_table);
        }
        if pt_packed.len() > self.max_pages {
            return Err(EngineError::Context("multi-slot page tables exceed GPU capacity".into()));
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.pt_buf.upload_at(0, bytemuck::cast_slice(&pt_packed)).map_err(map_e)?;
        if let Some(swa) = &self.swa {
            let mut want = Vec::with_capacity(pt_packed.len());
            for s in slots {
                want.extend((0..s.page_table.len()).map(|p| swa.plan.page(s.swa_lease, p)));
            }
            self.upload_swa_pt(&want)?;
        }
        self.slot_meta.upload_at(0, bytemuck::cast_slice(&slot_meta_host)).map_err(map_e)?;
        let deltas: Vec<i32> = slots.iter().map(|s| s.rope_delta as i32).collect();
        self.slot_delta.upload_at(0, bytemuck::cast_slice(&deltas)).map_err(map_e)?;
        self.pt_last.clear();

        if slots.len() > 1 {
            let need_alloc = self.multi_logits.as_ref().is_none_or(|(cap, _)| *cap < slots.len());
            if need_alloc {
                let cap = slots.len().max(8);
                let buf = self.ctx.alloc_buffer(cap * self.cfg.n_vocab * 4).map_err(map_e)?;
                self.multi_logits = Some((cap, buf));
            }
        }

        let batch = slots.len();
        let b = batch as u32;
        let ne = self.cfg.n_embd as u32;
        let nh = self.cfg.n_head as u32;
        let hd = self.cfg.head_dim as u32;
        let qd = nh * hd;
        let nr = self.cfg.n_rot as u32;
        let eps = self.cfg.eps;
        let mode = self.cfg.rope_mode;

        let toks: Vec<u32> = slots.iter().map(|s| s.token).collect();
        self.toks_buf.upload_at(0, bytemuck::cast_slice(&toks)).map_err(map_e)?;
        if self.cfg.spec().batched_decode {
            // Batched-decode architectures decode through the batched layer loop: one row per slot.
            self.slot_rows = slots
                .iter()
                .enumerate()
                .map(|(bi, sl)| SlotRow {
                    pos: sl.pos as u32,
                    rope_pos: (sl.pos as i64 + sl.rope_delta) as u32,
                    pt_off: slot_meta_host[bi * 2 + 1] as usize,
                    pt_len: sl.page_table.len(),
                })
                .collect();
            let r = self.run_slot_rows(b);
            self.slot_rows.clear();
            r.map_err(map_e)?;
            let lbuf = if batch > 1 {
                &self.multi_logits.as_ref().unwrap().1
            } else {
                &self.logits_buf
            };
            let mut all = vec![0f32; batch * self.cfg.n_vocab];
            lbuf.download_at(0, bytemuck::cast_slice_mut(&mut all)).map_err(map_e)?;
            return Ok(Some(all.chunks_exact(self.cfg.n_vocab).map(|ch| ch.to_vec()).collect()));
        }

        let s = &self.stream;
        self.ops
            .embed_tokens_batch(
                s,
                &self.embd.buf,
                self.embd.ty,
                self.iq_tbl.as_deref(),
                &self.toks_buf,
                &self.x,
                ne,
                b,
            )
            .map_err(map_e)?;
        self.maybe_inv_hadamard_embd(s, b).map_err(map_e)?;
        if let Some(first) = self.layers.first() {
            self.pre_norm(s, first.attn_norm.as_ref(), ne, b, false).map_err(map_e)?;
        }

        let mut rec_idx = 0usize;
        for (li, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                HipMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    l_cache,
                    ..
                } => {
                    if in_proj.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None).map_err(map_e)?;
                    } else if in_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(in_proj, s, &self.xn, &self.bcx, b).map_err(map_e)?;
                    // Each slot's conv state is its own: one single-token step per slot on row views.
                    let (bcx_row, out_row) = (3 * self.cfg.n_embd * 4, self.cfg.n_embd * 4);
                    for (bi, sl) in slots.iter().enumerate() {
                        let st = &self.slot_states[sl.rec_slot].as_ref().unwrap()[rec_idx].0;
                        let bv = self.bcx.sub_buffer(bi * bcx_row, bcx_row).map_err(map_e)?;
                        let ov = self.sc_out.sub_buffer(bi * out_row, out_row).map_err(map_e)?;
                        self.hops.shortconv_step(s, &bv, conv_w, st, &ov, ne, *l_cache, 1).map_err(map_e)?;
                    }
                    if out_proj.hadamard {
                        self.hadamard_q8(s, &self.sc_out, out_proj.k, b, None).map_err(map_e)?;
                    } else if out_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.sc_out, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(out_proj, s, &self.sc_out, &self.o, b).map_err(map_e)?;
                    rec_idx += 1;
                }
                HipMixer::DeltaNet {
                    wqkv,
                    wgate,
                    walpha,
                    wbeta,
                    wout,
                    conv_w,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                    ..
                } => {
                    if wqkv.hadamard || wgate.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None).map_err(map_e)?;
                    } else if wqkv.ty.uses_q8_act() || wgate.ty.uses_q8_act() || walpha.ty.uses_q8_act() || wbeta.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(wqkv, s, &self.xn, &self.qkv_raw, b).map_err(map_e)?;
                    self.qmm(wgate, s, &self.xn, &self.z_buf, b).map_err(map_e)?;
                    self.qmm(walpha, s, &self.xn, &self.alpha_buf, b).map_err(map_e)?;
                    self.qmm(wbeta, s, &self.xn, &self.beta_buf, b).map_err(map_e)?;
                    let (r_qkv, r_al, r_be) = (wqkv.m as usize * 4, walpha.m as usize * 4, wbeta.m as usize * 4);
                    let (r_conv, r_dn) = (*conv_ch as usize * 4, (*n_v_heads * *state_dim) as usize * 4);
                    for (bi, sl) in slots.iter().enumerate() {
                        let (cs, ss) = {
                            let p = &self.slot_states[sl.rec_slot].as_ref().unwrap()[rec_idx];
                            (&p.0, p.1.as_ref().unwrap())
                        };
                        let qkv_v = self.qkv_raw.sub_buffer(bi * r_qkv, r_qkv).map_err(map_e)?;
                        let al_v = self.alpha_buf.sub_buffer(bi * r_al, r_al).map_err(map_e)?;
                        let be_v = self.beta_buf.sub_buffer(bi * r_be, r_be).map_err(map_e)?;
                        let conv_v = self.qkv_conv.sub_buffer(bi * r_conv, r_conv).map_err(map_e)?;
                        let dn_v = self.dn_out.sub_buffer(bi * r_dn, r_dn).map_err(map_e)?;
                        self.hops
                            .ssm_conv_silu(s, &qkv_v, conv_w, cs, &conv_v, *conv_ch, *k_conv, 1)
                            .map_err(map_e)?;
                        self.hops
                            .deltanet_step(
                                s, &conv_v, &al_v, &be_v, dt_bias, ssm_a, ss, &dn_v, *n_k_heads, *n_v_heads, *state_dim, eps, 1,
                            )
                            .map_err(map_e)?;
                    }
                    self.hops
                        .gated_rms_norm(
                            s,
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            b,
                        )
                        .map_err(map_e)?;
                    if wout.hadamard {
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        self.hadamard_q8(s, &self.dn_norm, wout.k, b, perm).map_err(map_e)?;
                    } else if wout.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.dn_norm, &self.xq, &self.xsc, (batch * wout.k as usize / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(wout, s, &self.dn_norm, &self.o, b).map_err(map_e)?;
                    rec_idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
            if let HipMixer::FullAttn {
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                bo,
                attn_sinks,
                q_norm,
                k_norm,
                gated_q,
                n_head_kv,
                kv_layer_idx,
                sliding_window,
                rope_base,
                use_rope_factors,
                head_gate_w,
                attn_gate_w,
                ..
            } = &l.mixer
            {
                let kv_dim = (*n_head_kv * hd) as usize;
                let need_q8 = wq.ty.uses_q8_act()
                    || wk.ty.uses_q8_act()
                    || wv.ty.uses_q8_act()
                    || head_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act())
                    || attn_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act());
                if wq.hadamard || wk.hadamard || wv.hadamard {
                    self.hadamard_q8(s, &self.xn, ne, b, None).map_err(map_e)?;
                } else if need_q8 {
                    self.kernels
                        .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                        .map_err(map_e)?;
                }
                let q_dst = if *gated_q { &self.qg } else { &self.q };
                self.qmm(wq, s, &self.xn, q_dst, b).map_err(map_e)?;
                self.qmm(wk, s, &self.xn, &self.k, b).map_err(map_e)?;
                self.qmm(wv, s, &self.xn, &self.v, b).map_err(map_e)?;
                if let Some(hgw) = head_gate_w {
                    self.qmm(hgw, s, &self.xn, &self.head_gate_buf, b).map_err(map_e)?;
                }
                if let Some(agw) = attn_gate_w {
                    self.qmm(agw, s, &self.xn, &self.q_gate, b).map_err(map_e)?;
                }
                if *gated_q {
                    self.hops.split_qg(s, &self.qg, &self.q, &self.q_gate, nh, hd, b).map_err(map_e)?;
                }
                if let Some(bq) = bq {
                    self.ops.add_bias(s, &self.q, bq, qd, b).map_err(map_e)?;
                }
                if let Some(bk) = bk {
                    self.ops.add_bias(s, &self.k, bk, *n_head_kv * hd, b).map_err(map_e)?;
                }
                if let Some(bv) = bv {
                    self.ops.add_bias(s, &self.v, bv, *n_head_kv * hd, b).map_err(map_e)?;
                }
                if let Some(qn) = q_norm {
                    let (qh, qhd) = qk_norm_dims(&self.cfg, nh, hd);
                    self.ops.rms_norm_heads(s, &self.q, qn, qhd, b * qh, eps).map_err(map_e)?;
                }
                if let Some(kn) = k_norm {
                    let (kh, khd) = qk_norm_dims(&self.cfg, *n_head_kv, hd);
                    self.ops.rms_norm_heads(s, &self.k, kn, khd, b * kh, eps).map_err(map_e)?;
                }

                let kv_off = self.kv_layer_off[*kv_layer_idx];
                if *use_rope_factors {
                    let q_stride_bytes = qd as usize * 4;
                    let kv_stride_bytes = kv_dim * 4;
                    for (bi, slot) in slots.iter().enumerate() {
                        let q_b = self.q.sub_buffer(bi * q_stride_bytes, q_stride_bytes).map_err(map_e)?;
                        let k_b = self.k.sub_buffer(bi * kv_stride_bytes, kv_stride_bytes).map_err(map_e)?;
                        self.hops
                            .rope_ext_or_meta(
                                s,
                                &q_b,
                                &k_b,
                                &self.rope_factors,
                                nh,
                                *n_head_kv,
                                hd,
                                nr,
                                // M-RoPE models shift the text positions after an image: same as the other paths.
                                (slot.pos as i64 + slot.rope_delta) as u32,
                                None,
                                mode,
                                *rope_base,
                                true,
                                1,
                            )
                            .map_err(map_e)?;
                    }
                } else {
                    self.ops
                        .rope_slots(s, &self.q, &self.slot_meta, &self.slot_delta, nh, hd, nr, *rope_base, mode, b)
                        .map_err(map_e)?;
                    self.ops
                        .rope_slots(
                            s,
                            &self.k,
                            &self.slot_meta,
                            &self.slot_delta,
                            *n_head_kv,
                            hd,
                            nr,
                            *rope_base,
                            mode,
                            b,
                        )
                        .map_err(map_e)?;
                }
                self.ops
                    .kv_write_slots(
                        s,
                        &self.k,
                        &self.v,
                        &self.kv,
                        kv_off,
                        self.pt_for(*sliding_window),
                        &self.slot_meta,
                        *n_head_kv * hd,
                        b,
                        self.kv_mode,
                    )
                    .map_err(map_e)?;
                // Every slot runs the single-sequence decode attention (GQA-grouped, 32-way split-K) on its own query
                // row, page-table slice and position, all slots in one launch pair (grid z = slot). The one-wave-per-
                // (head, slot) `attention_slots` kernel walked the whole context serially: two requests at 7k tokens
                // decoded at 2-3 tok/s. Past `MAX_SLOT_ATTN` slots, one launch pair per slot.
                self.ops.set_attn_sinks(attn_sinks.as_ref());
                let splits = if hd > 256 { WIDE_ATTN_SPLITS } else { DECODE_ATTN_SPLITS };
                if slots.len() <= MAX_SLOT_ATTN {
                    self.ops
                        .attention_decode_split_slots(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.slot_meta,
                            &self.slots_part_out,
                            &self.slots_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            splits,
                            self.kv_mode,
                            b,
                            self.cfg.attn_softcap,
                        )
                        .map_err(map_e)?;
                } else {
                    let row_bytes = qd as usize * 4;
                    for (bi, slot) in slots.iter().enumerate() {
                        let q_b = self.q.sub_buffer(bi * row_bytes, row_bytes).map_err(map_e)?;
                        let out_b = self.attn.sub_buffer(bi * row_bytes, row_bytes).map_err(map_e)?;
                        let pt_off = slot_meta_host[bi * 2 + 1] as usize;
                        let pt_b = self
                            .pt_for(*sliding_window)
                            .sub_buffer(pt_off * 4, slot.page_table.len().max(1) * 4)
                            .map_err(map_e)?;
                        self.ops
                            .attention_decode_split_or_meta(
                                s,
                                &q_b,
                                &self.kv,
                                kv_off,
                                &pt_b,
                                slot.pos as u32,
                                None,
                                &self.attn_part_out,
                                &self.attn_part_ml,
                                &out_b,
                                nh,
                                *n_head_kv,
                                hd,
                                *sliding_window,
                                splits,
                                self.kv_mode,
                                self.cfg.attn_softcap,
                            )
                            .map_err(map_e)?;
                    }
                }

                self.ops.set_attn_sinks(None);
                if *gated_q || attn_gate_w.is_some() {
                    self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, b * qd).map_err(map_e)?;
                }
                if head_gate_w.is_some() {
                    self.hops
                        .mul_head_sigmoid(s, &self.attn, &self.head_gate_buf, nh, hd, b)
                        .map_err(map_e)?;
                }
                self.record_wo_batch(s, wo, b).map_err(map_e)?;
                if let Some(bo) = bo {
                    self.ops.add_bias(s, &self.o, bo, ne, b).map_err(map_e)?;
                }
            }

            if let Some(pan) = &l.post_attn_norm {
                self.kernels.rms_norm(s, &self.o, pan, &self.o, ne, b, eps).map_err(map_e)?;
            }
            self.add_next_norm_batch(s, l.ffn_norm.as_ref(), ne, b).map_err(map_e)?;

            self.record_ffn_batch(s, l, b, false).map_err(map_e)?;

            if let Some(pfn) = &l.post_ffw_norm {
                self.kernels.rms_norm(s, &self.o, pfn, &self.o, ne, b, eps).map_err(map_e)?;
            }
            let next_norm = if li + 1 < self.layers.len() {
                self.layers[li + 1].attn_norm.as_ref()
            } else {
                Some(&self.out_norm)
            };
            if self.cfg.loop_norm_after(li) {
                self.ops.add(s, &self.x, &self.o, &self.x, ne * b).map_err(map_e)?;
                self.kernels
                    .rms_norm(s, &self.x, &self.out_norm, &self.x, ne, b, eps)
                    .map_err(map_e)?;
                self.pre_norm(s, next_norm, ne, b, false).map_err(map_e)?;
            } else {
                self.add_next_norm_batch(s, next_norm, ne, b).map_err(map_e)?;
            }
        }

        let lbuf = if batch > 1 {
            &self.multi_logits.as_ref().unwrap().1
        } else {
            &self.logits_buf
        };
        self.run_lm_head_batch(s, &self.xn, lbuf, b, true).map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)?;

        let mut all = vec![0f32; batch * self.cfg.n_vocab];
        lbuf.download_at(0, bytemuck::cast_slice_mut(&mut all)).map_err(map_e)?;
        let out: Vec<Vec<f32>> = all.chunks_exact(self.cfg.n_vocab).map(|ch| ch.to_vec()).collect();
        Ok(Some(out))
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

impl HipExec {
    /// The layers and LM head for `b` slot rows (`slot_rows` set, tokens in `toks_buf`), logits to the multi-slot buffer.
    fn run_slot_rows(&self, b: u32) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        self.ops.embed_tokens_batch(
            s,
            &self.embd.buf,
            self.embd.ty,
            self.iq_tbl.as_deref(),
            &self.toks_buf,
            &self.x,
            self.cfg.n_embd as u32,
            b,
        )?;
        self.maybe_inv_hadamard_embd(s, b)?;
        self.run_layers_prefill(s, 0, false, b as usize, false)?;
        let lbuf = if b > 1 {
            &self.multi_logits.as_ref().expect("multi-slot logits").1
        } else {
            &self.logits_buf
        };
        self.run_lm_head_batch(s, &self.xn, lbuf, b, true)?;
        s.synchronize()
    }

    /// Copies the working recurrent state to (`to_slot`) or from slot `id`'s state buffers.
    fn copy_slot_state(&self, id: usize, to_slot: bool) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let Some(Some(slot)) = self.slot_states.get(id) else {
            return Err(EngineError::Backend(format!("recurrent slot {id} not allocated")));
        };
        let mut idx = 0usize;
        for l in &self.layers {
            let cp = |work: &HipBuffer, held: &HipBuffer| -> Result<(), EngineError> {
                if to_slot {
                    held.copy_from_at_async(0, work, 0, work.size(), &self.stream).map_err(map_e)
                } else {
                    work.copy_from_at_async(0, held, 0, work.size(), &self.stream).map_err(map_e)
                }
            };
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    cp(state, &slot[idx].0)?;
                    idx += 1;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    cp(conv_state, &slot[idx].0)?;
                    cp(ssm_state, slot[idx].1.as_ref().unwrap())?;
                    idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use ocak_gguf::GgufFile;
    use std::path::PathBuf;

    fn find_test_model() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("OCAK_HIP_TEST_MODEL") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let dir = std::env::var("OCAK_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models"));
        for name in [
            "Qwen3.5-4B-Q4_K_M.gguf",
            "RVN-IQ2_S-mtp.gguf",
            "minicpm5-2b-abliterated-Q4_K_M.gguf",
        ] {
            let p = dir.join(name);
            if p.exists() {
                return Some(p);
            }
        }
        None
    }

    #[test]
    fn tail_chunk_window_slices_only_needed_rows() {
        // 1024-token prompt in two 512-token chunks, tail = 256 -> chunk 0 skipped, chunk 1 downloads rows 256..512.
        assert_eq!(tail_chunk_window(1024, 0, 512, Some(256)), None);
        assert_eq!(tail_chunk_window(1024, 512, 512, Some(256)), Some((256, 256)));
        // 600-token prompt in 512 + 88 chunks, tail = 256 -> keep_from = 344 -> chunk 0: 344..512 (168), chunk 1: 0..88.
        assert_eq!(tail_chunk_window(600, 0, 512, Some(256)), Some((344, 168)));
        assert_eq!(tail_chunk_window(600, 512, 88, Some(256)), Some((0, 88)));
        // tail = None downloads every chunk in full.
        assert_eq!(tail_chunk_window(1024, 0, 512, None), Some((0, 512)));
        // tail = 0 clamps to 1 so the final row (self.hidden) is always downloaded.
        assert_eq!(tail_chunk_window(512, 0, 512, Some(0)), Some((511, 1)));
    }

    #[test]
    fn hip_decode_matches_verify_bitwise() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(model_path) = find_test_model() else {
            eprintln!("skipping hip_decode_matches_verify_bitwise: no test model found");
            return;
        };
        let g = Arc::new(GgufFile::open(&model_path).unwrap());
        let cfg = ModelConfig::from_gguf(&g).unwrap();
        let mut exec = match HipExec::new(Arc::clone(&g), cfg.clone(), 16, 0, None, 0) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping hip_decode_matches_verify_bitwise: {e}");
                return;
            }
        };

        let pt: Vec<u32> = (0..16).collect();
        let prompt = [1u32, 42, 100, 200, 300, 400];
        let test_toks = [500u32, 600, 700, 800];

        for n in 2..=4 {
            let toks = &test_toks[..n];
            // Path A: single-token decode (n calls)
            exec.reset_recurrent().unwrap();
            exec.forward_batch(
                &prompt,
                0,
                &pt,
                Out {
                    logits: false,
                    hidden: false,
                },
            )
            .unwrap();
            let mut dec_logits = Vec::with_capacity(n);
            let mut dec_hiddens = Vec::with_capacity(n);
            for (i, &tok) in toks.iter().enumerate() {
                exec.forward(
                    tok,
                    prompt.len() + i,
                    &pt,
                    Out {
                        logits: true,
                        hidden: true,
                    },
                )
                .unwrap();
                dec_logits.push(exec.logits().to_vec());
                dec_hiddens.push(exec.hidden().to_vec());
            }

            // Path B: batched verify_logits (1 call of n tokens)
            exec.reset_recurrent().unwrap();
            exec.forward_batch(
                &prompt,
                0,
                &pt,
                Out {
                    logits: false,
                    hidden: false,
                },
            )
            .unwrap();
            let (ver_logits, ver_hiddens) = exec
                .forward_verify_logits(toks, prompt.len(), &pt)
                .unwrap()
                .expect("verify_logits returned None");

            // Also check verify_argmax matches decode argmax
            exec.reset_recurrent().unwrap();
            exec.forward_batch(
                &prompt,
                0,
                &pt,
                Out {
                    logits: false,
                    hidden: false,
                },
            )
            .unwrap();
            let (ver_argmax, _) = exec
                .forward_verify_argmax(toks, prompt.len(), &pt)
                .unwrap()
                .expect("verify_argmax returned None");

            for i in 0..n {
                let mut h_diffs = 0usize;
                let mut h_max_abs = 0.0f32;
                let mut h_max_ulp = 0u32;
                for (&a, &b) in dec_hiddens[i].iter().zip(&ver_hiddens[i]) {
                    if a.to_bits() != b.to_bits() {
                        h_diffs += 1;
                        h_max_abs = h_max_abs.max((a - b).abs());
                        h_max_ulp = h_max_ulp.max(a.to_bits().abs_diff(b.to_bits()));
                    }
                }
                let mut l_diffs = 0usize;
                let mut l_max_abs = 0.0f32;
                let mut l_max_ulp = 0u32;
                for (&a, &b) in dec_logits[i].iter().zip(&ver_logits[i]) {
                    if a.to_bits() != b.to_bits() {
                        l_diffs += 1;
                        l_max_abs = l_max_abs.max((a - b).abs());
                        l_max_ulp = l_max_ulp.max(a.to_bits().abs_diff(b.to_bits()));
                    }
                }
                let dec_top = dec_logits[i]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx as u32)
                    .unwrap();
                assert_eq!(
                    h_diffs,
                    0,
                    "n={n} tok[{i}] hidden mismatch ({} diffs, max_abs={h_max_abs:.3e}, max_ulp={h_max_ulp}) on {}",
                    h_diffs,
                    model_path.display()
                );
                assert_eq!(
                    l_diffs,
                    0,
                    "n={n} tok[{i}] logits mismatch ({} diffs, max_abs={l_max_abs:.3e}, max_ulp={l_max_ulp}) on {}",
                    l_diffs,
                    model_path.display()
                );
                assert_eq!(dec_top, ver_argmax[i], "n={n} tok[{i}] argmax mismatch");
            }
        }
    }
}
