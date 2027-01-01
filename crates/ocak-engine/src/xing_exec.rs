//! Native hybrid GPU (Vulkan 1.4) + CPU (AVX2) executor for `xing4_0` (29B-A4B MoE):
//! - 4-stream Sinkhorn Hyper-Connections
//! - Multi-head Latent Attention (MLA) with YaRN RoPE & absorbed wk_b/wv_b (576-float KV/token)
//! - 64-expert / 4-active MoE + shared expert with configurable `n_cpu_moe` offload for 12 GiB VRAM
use crate::exec::{EngineError, Executor, Out};
#[cfg(feature = "vulkan")]
use crate::expert_disk::DiskIo;
use ocak_cpu::{gemv, ops};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
#[cfg(feature = "vulkan")]
use ocak_vk::{Buffer, VkContext, WType};
use rayon::prelude::*;
use std::sync::Arc;

#[cfg(feature = "vulkan")]
const XING_PREFILL_BATCH: usize = 1024;
/// A layer's routed expert tensors, in the order of its `ExpertCache` buffers.
#[cfg(feature = "vulkan")]
const EXPERT_TENSORS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
/// Most drafted tokens checked in one pass.
const XING_MAX_DRAFTS: usize = 12;
/// Most layers per queue submit in batched prefill; `SubmitPacer` lowers it as the context grows.
#[cfg(feature = "vulkan")]
const XING_LAYERS_PER_SUBMIT: usize = 8;
/// Smallest prefill chunk that runs unabsorbed attention: decompressing a key costs about as much as this many rows of
/// absorbed attention over it (measured at 12K tokens of context on Xing and GLM-4.7-Flash, whose values are wider).
#[cfg(feature = "vulkan")]
fn mla_unabs_min_rows(value_dim: usize) -> usize {
    if value_dim == 256 {
        32
    } else {
        80
    }
}

#[derive(Debug, Clone, Copy)]
pub struct XingConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff_dense: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_head: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub n_rot: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub exp_weights_scale: f32,
    pub exp_weights_norm: bool,
    pub sigmoid_router: bool,
    pub has_hc: bool,
    pub hc_count: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_factor: f32,
    pub rope_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_log_mul: f32,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
}

/// YaRN RoPE constants derived from the config (computed once per forward, shared by the CPU and
/// GPU paths so all of them use bit-identical values).
#[derive(Debug, Clone, Copy)]
pub(crate) struct YarnConsts {
    pub low: f32,
    pub high: f32,
    /// cos/sin scale applied inside RoPE.
    pub rope_mscale: f32,
    /// Attention softmax scale (YaRN mscale^2 / sqrt(key_dim)).
    pub kq_scale: f32,
}

impl XingConfig {
    pub(crate) fn yarn(&self) -> YarnConsts {
        yarn_consts(
            (self.n_rot, self.key_dim),
            self.rope_base,
            (self.rope_factor, self.rope_orig_ctx as f32),
            self.yarn_log_mul,
            (self.yarn_beta_fast, self.yarn_beta_slow),
        )
    }
}

/// `scaling` is the factor (1: no YaRN) and the original context length, `betas` the fast and slow ones, `log_mul` the
/// multiplier of the attention scale's `0.1 ln(factor)`.
pub(crate) fn yarn_consts(
    (n_rot, key_dim): (usize, usize),
    base: f32,
    (factor, orig_ctx): (f32, f32),
    log_mul: f32,
    betas: (f32, f32),
) -> YarnConsts {
    let yarn = factor > 1.0;
    let mscale = if yarn { 1.0 + 0.1 * log_mul * factor.ln() } else { 1.0 };
    let kq_scale = mscale * mscale / (key_dim as f32).sqrt();
    let corr_dim = |n_r: f32| -> f32 { (n_rot as f32 * (orig_ctx / (n_r * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln()) };
    let low = corr_dim(betas.0).floor().max(0.0);
    let high = corr_dim(betas.1).ceil().min((n_rot - 1) as f32);
    let attn_factor = if yarn { 1.0 / (1.0 + 0.1 * factor.ln()) } else { 1.0 };
    let rope_mscale = if yarn { (1.0 + 0.1 * factor.ln()) * attn_factor } else { 1.0 };
    YarnConsts {
        low,
        high,
        rope_mscale,
        kq_scale,
    }
}

impl XingConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let arch = g.architecture().unwrap_or("");
        if arch != "xing4_0" && arch != "deepseek2" {
            return Err(EngineError::Unsupported(format!("expected xing4_0 or deepseek2, got {arch}")));
        }
        let has_hc = arch == "xing4_0";
        let u = |k: &str, d: u64| g.arch_u64(k).unwrap_or(d) as usize;
        let f = |k: &str, d: f64| g.arch_f64(k).unwrap_or(d) as f32;
        let block_count = u("block_count", 40);
        let nextn_meta = u("nextn_predict_layers", 0);
        // Some GGUFs strip the NextN/MTP block but keep `nextn_predict_layers`; only treat the
        // trailing blocks as MTP if they actually carry `nextn.*` tensors.
        let nextn = (0..nextn_meta.min(block_count))
            .take_while(|i| g.tensor(&format!("blk.{}.nextn.eh_proj.weight", block_count - 1 - i)).is_some())
            .count();
        let embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("missing token_embd".into()))?;
        let n_layer = block_count.saturating_sub(nextn);
        let n_vocab = embd.n_rows();
        let n_ff_exp = u("expert_feed_forward_length", 1024);
        let n_expert_shared = u("expert_shared_count", 1);
        let gating_func = u("expert_gating_func", 0);
        let sigmoid_router = if has_hc {
            true
        } else {
            match gating_func {
                1 => false,
                2 => true,
                _ => (n_layer == 47 || n_layer == 48) && n_vocab == 154880,
            }
        };
        Ok(Self {
            n_layer,
            n_embd: u("embedding_length", 3584),
            n_ff_dense: u("feed_forward_length", 9216),
            n_ff_exp,
            n_ff_shexp: n_ff_exp * n_expert_shared.max(1),
            n_head: u("attention.head_count", 32),
            q_rank: u("attention.q_lora_rank", if has_hc { 768 } else { 0 }),
            kv_rank: u("attention.kv_lora_rank", 512),
            key_dim: u("attention.key_length_mla", 192),
            value_dim: u("attention.value_length_mla", 128),
            n_rot: u("rope.dimension_count", 64),
            n_expert: u("expert_count", 64),
            n_used: u("expert_used_count", 4),
            exp_weights_scale: f("expert_weights_scale", if has_hc { 2.0 } else { 1.0 }),
            exp_weights_norm: g.get_bool(&format!("{arch}.expert_weights_norm")).unwrap_or(has_hc),
            sigmoid_router,
            has_hc,
            hc_count: if has_hc { u("hyper_connection.count", 4) } else { 0 },
            hc_iters: u("hyper_connection.sinkhorn_iterations", 20),
            hc_eps: f("hyper_connection.epsilon", 1e-6),
            eps: f("attention.layer_norm_rms_epsilon", 1e-6),
            rope_base: f("rope.freq_base", 10000.0),
            rope_factor: f("rope.scaling.factor", if has_hc { 64.0 } else { 1.0 }),
            rope_orig_ctx: u("rope.scaling.original_context_length", 4096),
            yarn_beta_fast: f("rope.scaling.yarn_beta_fast", 32.0),
            yarn_beta_slow: f("rope.scaling.yarn_beta_slow", 1.0),
            // The HF->GGUF converter stores yarn_log_multiplier pre-multiplied by 0.1; cancel it
            // (matches llama.cpp TAG_DEEPSEEK2_YARN_LOG_MUL_FIX), otherwise kq_scale is ~1.85x too small.
            yarn_log_mul: f("rope.scaling.yarn_log_multiplier", 0.1) / 0.1,
            n_vocab: embd.n_rows(),
            n_ctx_train: u("context_length", 262144),
        })
    }
}

fn req(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))
}

fn f32v(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    Ok(g.tensor_to_f32(&req(g, name)?))
}

#[cfg(feature = "vulkan")]
pub(crate) struct VkMat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    slice_bytes: u64,
    /// Lives in host-visible system memory (GTT) because VRAM ran out.
    in_gtt: bool,
    /// Experts read from the model file (`XingExec::disk`): `buf` is an empty stand-in.
    on_disk: bool,
}

#[cfg(feature = "vulkan")]
impl VkMat {
    pub(crate) fn into_weight(self) -> crate::nemochonk_vk::WeightBuf {
        crate::nemochonk_vk::WeightBuf {
            buf: self.buf,
            ty: self.ty,
            k: self.k,
            m: self.m,
        }
    }
}

#[cfg(feature = "vulkan")]
fn try_upload_mat(ctx: &Arc<VkContext>, g: &GgufFile, ti: &TensorInfo) -> Option<VkMat> {
    let ty = WType::from_ggml(ti.ty).ok()?;
    let raw = g.tensor_data(ti);
    let buf = ctx.create_device_buffer(raw.len() as u64).ok()?;
    ctx.upload(&buf, 0, raw).ok()?;
    let k = ti.ne[0] as u32;
    let m = ti.ne[1] as u32;
    let slice_bytes = (ti.row_bytes() * m as usize) as u64;
    Some(VkMat {
        buf,
        ty,
        k,
        m,
        slice_bytes,
        in_gtt: false,
        on_disk: false,
    })
}

#[cfg(feature = "vulkan")]
fn try_upload_mat_gtt(ctx: &Arc<VkContext>, g: &GgufFile, ti: &TensorInfo) -> Option<VkMat> {
    let ty = WType::from_ggml(ti.ty).ok()?;
    let raw = g.tensor_data(ti);
    let buf = ctx.create_gtt_buffer_from_slice(raw).ok()?;
    let k = ti.ne[0] as u32;
    let m = ti.ne[1] as u32;
    let slice_bytes = (ti.row_bytes() * m as usize) as u64;
    Some(VkMat {
        buf,
        ty,
        k,
        m,
        slice_bytes,
        in_gtt: true,
        on_disk: false,
    })
}

/// Stands for experts that stay in the model file.
#[cfg(feature = "vulkan")]
fn disk_mat(ctx: &Arc<VkContext>, ti: &TensorInfo) -> Option<VkMat> {
    Some(VkMat {
        buf: ctx.create_device_buffer(64).ok()?,
        ty: WType::from_ggml(ti.ty).ok()?,
        k: ti.ne[0] as u32,
        m: ti.ne[1] as u32,
        slice_bytes: ti.row_bytes() as u64 * ti.ne[1],
        in_gtt: false,
        on_disk: true,
    })
}

/// `OCAK_XING_MLA_UNABS`: 0 keeps Xing's prefill attention absorbed at every length.
#[cfg(feature = "vulkan")]
fn mla_unabs_enabled() -> bool {
    std::env::var("OCAK_XING_MLA_UNABS").map(|v| v != "0").unwrap_or(true)
}

/// Keys per unabsorbed attention range: as many decompressed rows (n_head x max(nope, value_dim) floats) as `q_lat` holds.
#[cfg(feature = "vulkan")]
fn mla_unabs_range(max_dim: usize) -> usize {
    XING_PREFILL_BATCH * 512 / max_dim
}

/// wk_b ([nh][512 latent rows][128]) transposed per head into a Q8_0 [nh * 128][512] matrix: K nope = this x latent.
/// Q8_0 rather than f16: half the VRAM (2.1 vs 4 MiB a layer), the int8 matmul is a little faster, and logits are
/// as close to the fp32 CPU path (KL 0.004-0.008 vs 0.003-0.016 at 256-1024 tokens).
#[cfg(feature = "vulkan")]
pub(crate) fn upload_wk_t(ctx: &Arc<VkContext>, g: &GgufFile, ti: &TensorInfo) -> Option<VkMat> {
    let (cols, lat, nh) = (ti.ne[0] as usize, ti.ne[1] as usize, ti.ne[2].max(1) as usize);
    let raw = g.tensor_data(ti);
    let rb = ti.row_bytes();
    let heads: Vec<Vec<u8>> = (0..nh)
        .into_par_iter()
        .map(|h| {
            let mut row = vec![0f32; cols];
            let mut t = vec![0f32; cols * lat];
            for l in 0..lat {
                let r = h * lat + l;
                dequantize_row(ti.ty, &raw[r * rb..(r + 1) * rb], &mut row, cols);
                for (d, v) in row.iter().enumerate() {
                    t[d * lat + l] = *v;
                }
            }
            let mut q = Vec::with_capacity(cols * lat * 34 / 32);
            for r in t.chunks_exact(lat) {
                ocak_gguf::quant::quantize_q8_0(r, &mut q);
            }
            q
        })
        .collect();
    let bytes = heads.concat();
    let (buf, in_gtt) = match ctx.create_device_buffer(bytes.len() as u64) {
        Ok(b) => {
            ctx.upload(&b, 0, &bytes).ok()?;
            (b, false)
        }
        Err(_) => (ctx.create_gtt_buffer_from_slice(&bytes).ok()?, true),
    };
    Some(VkMat {
        buf,
        ty: WType::Q8_0,
        k: lat as u32,
        m: (nh * cols) as u32,
        slice_bytes: (bytes.len() / nh) as u64,
        in_gtt,
        on_disk: false,
    })
}

#[cfg(feature = "vulkan")]
fn upload_f32_buf(ctx: &Arc<VkContext>, data: &[f32]) -> Option<Buffer> {
    let bytes = bytemuck::cast_slice(data);
    let buf = ctx.create_device_buffer(bytes.len() as u64).ok()?;
    ctx.upload(&buf, 0, bytes).ok()?;
    Some(buf)
}

#[cfg(feature = "vulkan")]
struct XingGpuLayer {
    hc_attn_fn: Option<VkMat>,
    hc_attn_params: Option<Buffer>,
    hc_ffn_fn: Option<VkMat>,
    hc_ffn_params: Option<Buffer>,
    attn_norm: Buffer,
    ffn_norm: Buffer,
    q_a_norm: Option<Buffer>,
    kv_a_norm: Buffer,
    gate_inp: Option<VkMat>,
    exp_probs_b: Option<Buffer>,
}

#[cfg(feature = "vulkan")]
struct XingGpuState {
    layers: Vec<XingGpuLayer>,
    ones: Buffer,
    streams_a: Buffer,
    streams_b: Buffer,
    streams_norm: Buffer,
    hc_mixes: Buffer,
    hc_out: Buffer,
    inp: Buffer,
    normed: Buffer,
    block_out: Buffer,
    q_a: Buffer,
    q_an: Buffer,
    kv_raw: Buffer,
    q_full: Buffer,
    q_lat: Buffer,
    attn_lat: Buffer,
    val_all: Buffer,
    kv_cache: Buffer,
    router_logits: Buffer,
    top_ids: Buffer,
    /// Identity ids 0..n_head: the per-head absorbed projections (wk_b / wv_b) run as one indexed
    /// matvec over the head slices instead of n_head dispatches each.
    head_ids: Buffer,
    top_w: Buffer,
    dummy_bias: Buffer,
    out_norm: Buffer,
    hidden_buf: Buffer,
    logits_buf: Buffer,
    /// Device-side greedy pick (`forward_argmax`).
    argmax_buf: Buffer,
    moe_tmp: Buffer,
    /// Per-expert entry lists for the grouped MoE matmul (moe_group.comp layout).
    moe_list: Buffer,
    /// Unabsorbed prefill attention scratch: latent rows of a key range as f32 (`mla_unabs_range` x 512) and the
    /// online-softmax state carried between key ranges (prefill batch x n_head x 2). The decompressed K / V of a
    /// range go to `q_lat` / `attn_lat`, which that path does not use.
    mla_lat: Option<Buffer>,
    mla_ml: Option<Buffer>,
}

struct HcWeights {
    fn_w: TensorInfo,
    scale: Vec<f32>,
    base: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
enum XingFfn {
    Dense {
        gate: TensorInfo,
        up: TensorInfo,
        down: TensorInfo,
        #[cfg(feature = "vulkan")]
        vk_gate: Option<VkMat>,
        #[cfg(feature = "vulkan")]
        vk_up: Option<VkMat>,
        #[cfg(feature = "vulkan")]
        vk_down: Option<VkMat>,
    },
    Moe {
        gate_inp: TensorInfo,
        exp_probs_b: Option<Vec<f32>>,
        gate_exps: TensorInfo,
        up_exps: TensorInfo,
        down_exps: TensorInfo,
        #[cfg(feature = "vulkan")]
        vk_gate_exps: Option<VkMat>,
        #[cfg(feature = "vulkan")]
        vk_up_exps: Option<VkMat>,
        #[cfg(feature = "vulkan")]
        vk_down_exps: Option<VkMat>,
        /// VRAM LRU cache of this layer's experts (gate, up, down) for decoding when they live in host memory.
        #[cfg(feature = "vulkan")]
        vk_cache: Option<crate::expert_cache::ExpertCache>,
        gate_shexp: TensorInfo,
        up_shexp: TensorInfo,
        down_shexp: TensorInfo,
        #[cfg(feature = "vulkan")]
        vk_gate_sh: Option<VkMat>,
        #[cfg(feature = "vulkan")]
        vk_up_sh: Option<VkMat>,
        #[cfg(feature = "vulkan")]
        vk_down_sh: Option<VkMat>,
    },
}

struct XingLayer {
    hc_attn: Option<HcWeights>,
    hc_ffn: Option<HcWeights>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq_a: Option<TensorInfo>,
    q_a_norm: Option<Vec<f32>>,
    wq_b: TensorInfo,
    wkv_a: TensorInfo,
    kv_a_norm: Vec<f32>,
    wk_b: TensorInfo,
    wv_b: TensorInfo,
    wo: TensorInfo,
    #[cfg(feature = "vulkan")]
    vk_wq_a: Option<VkMat>,
    #[cfg(feature = "vulkan")]
    vk_wkv_a: Option<VkMat>,
    #[cfg(feature = "vulkan")]
    vk_wq_b: Option<VkMat>,
    #[cfg(feature = "vulkan")]
    vk_wk_b: Option<VkMat>,
    #[cfg(feature = "vulkan")]
    vk_wv_b: Option<VkMat>,
    /// wk_b transposed per head (rows h * 128 + d over the 512 latent dims, Q8_0): decompresses the nope keys for the
    /// unabsorbed long-prompt prefill attention. None when that path is off.
    #[cfg(feature = "vulkan")]
    vk_wk_t: Option<VkMat>,
    #[cfg(feature = "vulkan")]
    vk_wo: Option<VkMat>,
    ffn: XingFfn,
}

/// Routing trace sink (diagnostic, see `XingExec::expert_trace`).
#[cfg(feature = "vulkan")]
struct ExpertTrace {
    buf: Buffer,
    file: std::io::BufWriter<std::fs::File>,
    /// MoE layer index -> slot in the trace buffer.
    slot: Vec<Option<usize>>,
    announced: bool,
}

#[cfg(feature = "vulkan")]
impl ExpertTrace {
    fn from_env(vk: &Option<Arc<VkContext>>, cfg: &XingConfig) -> Option<Self> {
        let path = std::env::var("OCAK_EXPERT_TRACE").ok().filter(|p| !p.is_empty())?;
        let ctx = vk.as_ref()?;
        let file = std::fs::File::create(&path).ok()?;
        let buf = ctx.create_device_buffer((cfg.n_layer * cfg.n_used * 4) as u64).ok()?;
        eprintln!("ocak: tracing routed experts of decoded tokens to {path}");
        Some(Self {
            buf,
            file: std::io::BufWriter::new(file),
            slot: vec![None; cfg.n_layer],
            announced: false,
        })
    }

    fn write(&mut self, ids: &[u32], n_used: usize, n_expert: usize) {
        use std::io::Write;
        let n = self.slot.iter().flatten().count() * n_used;
        if !self.announced {
            self.announced = true;
            eprintln!(
                "ocak: expert trace: {} MoE layers, {n_used} used of {n_expert} experts, 1 byte per id",
                n / n_used
            );
        }
        let bytes: Vec<u8> = ids[..n].iter().map(|&i| i as u8).collect();
        let _ = self.file.write_all(&bytes).and_then(|_| self.file.flush());
    }
}

pub struct XingExec {
    g: Arc<GgufFile>,
    pub cfg: XingConfig,
    layers: Vec<XingLayer>,
    embd: TensorInfo,
    out_norm: Vec<f32>,
    output: TensorInfo,
    #[cfg(feature = "vulkan")]
    vk: Option<Arc<VkContext>>,
    #[cfg(feature = "vulkan")]
    vk_x: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    vk_y: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    vk_g: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    vk_u: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    vk_a: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    vk_acc: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    vk_output: Option<VkMat>,
    #[cfg(feature = "vulkan")]
    gpu_pipe: Option<XingGpuState>,
    #[cfg(feature = "vulkan")]
    pacer: crate::submit_pace::SubmitPacer,
    /// VRAM staging buffers (gate, up, down) for one layer's routed experts. When the model does
    /// not fit in VRAM some expert tensors live in GTT; batched prefill DMA-copies them here once
    /// per layer instead of having every matmul tile read host memory over PCIe.
    #[cfg(feature = "vulkan")]
    moe_stage: Option<[Buffer; 3]>,
    /// Experts read from the model file (`OCAK_EXPERT_DISK_CACHE`).
    #[cfg(feature = "vulkan")]
    disk: Option<DiskIo>,
    /// `OCAK_EXPERT_TRACE=<file>`: appends the routed expert ids of every decoded token (one byte each,
    /// layer-major over the MoE layers) to the file, for measuring routing skew.
    #[cfg(feature = "vulkan")]
    expert_trace: Option<ExpertTrace>,
    /// Expert-cache scratch: slot per routed id, and the (expert, slot) list of misses.
    #[cfg(feature = "vulkan")]
    cache_slot_ids: Option<Buffer>,
    #[cfg(feature = "vulkan")]
    cache_misses: Option<Buffer>,
    /// Compact MLA latent KV cache: [n_layer][max_ctx][kv_rank + n_rot]
    kv_cache: Vec<f32>,
    max_ctx: usize,
    gpu_moe_layers: usize,
    cpu_moe_layers: usize,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

impl XingExec {
    pub fn new(g: Arc<GgufFile>, use_vulkan: bool, max_ctx: usize, n_cpu_moe: usize) -> Result<Self, EngineError> {
        let cfg = XingConfig::from_gguf(&g)?;
        #[cfg(feature = "vulkan")]
        let vk = if use_vulkan { VkContext::new().ok() } else { None };
        #[cfg(not(feature = "vulkan"))]
        let _ = (use_vulkan, n_cpu_moe);

        // Count MoE layers so we place the first (total_moe - n_cpu_moe) MoE layers on GPU VRAM
        // and keep the last `n_cpu_moe` MoE layers zero-copy mmap'd in system RAM for Ryzen AVX2.
        let mut moe_indices = Vec::new();
        for i in 0..cfg.n_layer {
            if g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() {
                moe_indices.push(i);
            }
        }
        // Host-resident layers get a VRAM expert cache; fewer layers stay fully resident (same total VRAM).
        #[cfg(feature = "vulkan")]
        let (gpu_moe_target, cache_slots) = crate::expert_cache::plan(
            vk.is_some(),
            crate::expert_cache::TARGET_XING,
            moe_indices.len(),
            moe_indices.len().saturating_sub(n_cpu_moe),
            cfg.n_expert,
            cfg.n_used,
            None,
        );
        #[cfg(feature = "vulkan")]
        if cache_slots > 0 {
            eprintln!(
                "ocak: xing expert cache: {} layers with {cache_slots} of {} experts in VRAM, {gpu_moe_target} layers fully resident",
                moe_indices.len() - gpu_moe_target,
                cfg.n_expert
            );
        }
        #[cfg_attr(not(feature = "vulkan"), allow(unused_mut))]
        let mut gpu_moe_placed = 0usize;
        let mut cpu_moe_placed = 0usize;
        #[cfg_attr(not(feature = "vulkan"), allow(unused_mut))]
        let mut moe_in_gtt = 0usize;
        // Reserve the expert staging buffers up front, while VRAM is still free, if the model is
        // unlikely to fit entirely (weights + ~1.5 GiB for KV cache and activations).
        #[cfg(feature = "vulkan")]
        let expert_trace = ExpertTrace::from_env(&vk, &cfg);
        #[cfg(feature = "vulkan")]
        let (cache_slot_ids, cache_misses) = match (&vk, cache_slots > 0) {
            (Some(c), true) => (
                // A verify looks its tokens up in groups, but numbers the slots of all of them.
                c.create_device_buffer((crate::expert_cache::MAX_IDS.max((XING_MAX_DRAFTS + 1) * cfg.n_used) * 4) as u64)
                    .ok(),
                c.create_device_buffer(((1 + 2 * crate::expert_cache::MAX_IDS) * 4) as u64).ok(),
            ),
            _ => (None, None),
        };
        #[cfg(feature = "vulkan")]
        let moe_stage: Option<[Buffer; 3]> = match &vk {
            Some(c) if g.file_len() + (3u64 << 29) > c.vram_bytes() && !moe_indices.is_empty() => {
                let max_bytes = |name: &str| {
                    moe_indices
                        .iter()
                        .filter_map(|i| g.tensor(&format!("blk.{i}.{name}")))
                        .map(|t| t.n_bytes)
                        .max()
                        .unwrap_or(0)
                };
                let mk = |name: &str| c.create_device_buffer(max_bytes(name).max(4)).ok();
                match (mk("ffn_gate_exps.weight"), mk("ffn_up_exps.weight"), mk("ffn_down_exps.weight")) {
                    (Some(a), Some(b), Some(d)) => Some([a, b, d]),
                    _ => None,
                }
            }
            _ => None,
        };

        #[cfg(feature = "vulkan")]
        let disk = match &vk {
            Some(c) => {
                let sizes = (cfg.n_layer, cfg.n_used, cfg.n_expert);
                let name = |i: usize, s: &str| format!("blk.{i}.{s}");
                let can = moe_stage.is_some() && cache_slots >= cfg.n_used && cfg.n_expert <= 256;
                DiskIo::open(c, &g, sizes, &name, &EXPERT_TENSORS, &moe_indices[gpu_moe_target..], can)?
            }
            None => None,
        };

        // Unabsorbed long-prompt prefill attention: Xing (192/128) and DeepSeek2/GLM-4.7-Flash (256/256) MLA shapes.
        #[cfg(feature = "vulkan")]
        let unabs_ok = vk.as_ref().is_some_and(|c| c.has_mla_mha_prefill())
            && mla_unabs_enabled()
            && cfg.kv_rank == 512
            && cfg.n_rot == 64
            && ((cfg.key_dim == 192 && cfg.value_dim == 128) || (cfg.key_dim == 256 && cfg.value_dim == 256));
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let hc_attn = if cfg.has_hc {
                Some(HcWeights {
                    fn_w: req(&g, &p("hc_attn_fn.weight"))?,
                    scale: f32v(&g, &p("hc_attn_scale.weight"))?,
                    base: f32v(&g, &p("hc_attn_base.weight"))?,
                })
            } else {
                None
            };
            let hc_ffn = if cfg.has_hc {
                Some(HcWeights {
                    fn_w: req(&g, &p("hc_ffn_fn.weight"))?,
                    scale: f32v(&g, &p("hc_ffn_scale.weight"))?,
                    base: f32v(&g, &p("hc_ffn_base.weight"))?,
                })
            } else {
                None
            };
            let wq_a = if cfg.q_rank > 0 {
                Some(req(&g, &p("attn_q_a.weight"))?)
            } else {
                None
            };
            let wkv_a = req(&g, &p("attn_kv_a_mqa.weight"))?;
            let wq_b = if cfg.q_rank > 0 {
                req(&g, &p("attn_q_b.weight"))?
            } else {
                req(&g, &p("attn_q.weight"))?
            };
            let wk_b = req(&g, &p("attn_k_b.weight"))?;
            let wv_b = req(&g, &p("attn_v_b.weight"))?;
            let wo = req(&g, &p("attn_output.weight"))?;
            #[cfg(feature = "vulkan")]
            let (vk_wq_a, vk_wkv_a, vk_wq_b, vk_wk_b, vk_wv_b, vk_wo) = match &vk {
                Some(c) => (
                    wq_a.as_ref()
                        .and_then(|t| try_upload_mat(c, &g, t).or_else(|| try_upload_mat_gtt(c, &g, t))),
                    try_upload_mat(c, &g, &wkv_a).or_else(|| try_upload_mat_gtt(c, &g, &wkv_a)),
                    try_upload_mat(c, &g, &wq_b).or_else(|| try_upload_mat_gtt(c, &g, &wq_b)),
                    try_upload_mat(c, &g, &wk_b).or_else(|| try_upload_mat_gtt(c, &g, &wk_b)),
                    try_upload_mat(c, &g, &wv_b).or_else(|| try_upload_mat_gtt(c, &g, &wv_b)),
                    try_upload_mat(c, &g, &wo).or_else(|| try_upload_mat_gtt(c, &g, &wo)),
                ),
                None => (None, None, None, None, None, None),
            };
            #[cfg(feature = "vulkan")]
            let vk_wk_t = match &vk {
                Some(c) if unabs_ok => upload_wk_t(c, &g, &wk_b),
                _ => None,
            };

            let ffn = if let Some(gate) = g.tensor(&p("ffn_gate.weight")).cloned() {
                let up = req(&g, &p("ffn_up.weight"))?;
                let down = req(&g, &p("ffn_down.weight"))?;
                #[cfg(feature = "vulkan")]
                let (vk_gate, vk_up, vk_down) = match &vk {
                    Some(c) => (
                        try_upload_mat(c, &g, &gate),
                        try_upload_mat(c, &g, &up),
                        try_upload_mat(c, &g, &down),
                    ),
                    None => (None, None, None),
                };
                XingFfn::Dense {
                    gate,
                    up,
                    down,
                    #[cfg(feature = "vulkan")]
                    vk_gate,
                    #[cfg(feature = "vulkan")]
                    vk_up,
                    #[cfg(feature = "vulkan")]
                    vk_down,
                }
            } else {
                let gate_inp = req(&g, &p("ffn_gate_inp.weight"))?;
                let exp_probs_b = g.tensor(&p("exp_probs_b.bias")).map(|ti| g.tensor_to_f32(ti));
                let gate_exps = req(&g, &p("ffn_gate_exps.weight"))?;
                let up_exps = req(&g, &p("ffn_up_exps.weight"))?;
                let down_exps = req(&g, &p("ffn_down_exps.weight"))?;
                let gate_shexp = req(&g, &p("ffn_gate_shexp.weight"))?;
                let up_shexp = req(&g, &p("ffn_up_shexp.weight"))?;
                let down_shexp = req(&g, &p("ffn_down_shexp.weight"))?;
                #[cfg(feature = "vulkan")]
                let place_on_gpu = gpu_moe_placed < gpu_moe_target;
                #[cfg(feature = "vulkan")]
                let (vk_gate_exps, vk_up_exps, vk_down_exps, vk_gate_sh, vk_up_sh, vk_down_sh) = match &vk {
                    Some(c) => {
                        let sh = (
                            try_upload_mat(c, &g, &gate_shexp),
                            try_upload_mat(c, &g, &up_shexp),
                            try_upload_mat(c, &g, &down_shexp),
                        );
                        let ex = if place_on_gpu {
                            let v = (
                                try_upload_mat(c, &g, &gate_exps),
                                try_upload_mat(c, &g, &up_exps),
                                try_upload_mat(c, &g, &down_exps),
                            );
                            if v.0.is_some() && v.1.is_some() && v.2.is_some() {
                                v
                            } else {
                                moe_in_gtt += 1;
                                (
                                    try_upload_mat_gtt(c, &g, &gate_exps),
                                    try_upload_mat_gtt(c, &g, &up_exps),
                                    try_upload_mat_gtt(c, &g, &down_exps),
                                )
                            }
                        } else if disk.is_some() {
                            (disk_mat(c, &gate_exps), disk_mat(c, &up_exps), disk_mat(c, &down_exps))
                        } else {
                            moe_in_gtt += 1;
                            (
                                try_upload_mat_gtt(c, &g, &gate_exps),
                                try_upload_mat_gtt(c, &g, &up_exps),
                                try_upload_mat_gtt(c, &g, &down_exps),
                            )
                        };
                        if ex.0.is_some() && ex.1.is_some() && ex.2.is_some() {
                            gpu_moe_placed += 1;
                            (ex.0, ex.1, ex.2, sh.0, sh.1, sh.2)
                        } else {
                            cpu_moe_placed += 1;
                            (None, None, None, sh.0, sh.1, sh.2)
                        }
                    }
                    None => {
                        cpu_moe_placed += 1;
                        (None, None, None, None, None, None)
                    }
                };
                #[cfg(not(feature = "vulkan"))]
                {
                    cpu_moe_placed += 1;
                }
                #[cfg(feature = "vulkan")]
                let vk_cache = match (&vk, &vk_gate_exps, &vk_up_exps, &vk_down_exps) {
                    (Some(c), Some(a), Some(b), Some(d)) if cache_slots > 0 && [a, b, d].iter().all(|w| w.in_gtt || w.on_disk) => {
                        crate::expert_cache::ExpertCache::new(c, &[a.slice_bytes, b.slice_bytes, d.slice_bytes], cfg.n_expert, cache_slots)
                    }
                    _ => None,
                };
                #[cfg(feature = "vulkan")]
                if vk_cache.is_none() && vk_gate_exps.as_ref().is_some_and(|w| w.on_disk) {
                    return Err(EngineError::Backend("expert disk mode: no VRAM left for the expert caches".into()));
                }
                XingFfn::Moe {
                    gate_inp,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    #[cfg(feature = "vulkan")]
                    vk_gate_exps,
                    #[cfg(feature = "vulkan")]
                    vk_up_exps,
                    #[cfg(feature = "vulkan")]
                    vk_down_exps,
                    #[cfg(feature = "vulkan")]
                    vk_cache,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    #[cfg(feature = "vulkan")]
                    vk_gate_sh,
                    #[cfg(feature = "vulkan")]
                    vk_up_sh,
                    #[cfg(feature = "vulkan")]
                    vk_down_sh,
                }
            };

            layers.push(XingLayer {
                hc_attn,
                hc_ffn,
                attn_norm: f32v(&g, &p("attn_norm.weight"))?,
                ffn_norm: f32v(&g, &p("ffn_norm.weight"))?,
                wq_a,
                q_a_norm: if cfg.q_rank > 0 {
                    Some(f32v(&g, &p("attn_q_a_norm.weight"))?)
                } else {
                    None
                },
                wq_b,
                wkv_a,
                kv_a_norm: f32v(&g, &p("attn_kv_a_norm.weight"))?,
                wk_b,
                wv_b,
                wo,
                #[cfg(feature = "vulkan")]
                vk_wq_a,
                #[cfg(feature = "vulkan")]
                vk_wkv_a,
                #[cfg(feature = "vulkan")]
                vk_wq_b,
                #[cfg(feature = "vulkan")]
                vk_wk_b,
                #[cfg(feature = "vulkan")]
                vk_wv_b,
                #[cfg(feature = "vulkan")]
                vk_wk_t,
                #[cfg(feature = "vulkan")]
                vk_wo,
                ffn,
            });
        }

        #[cfg(feature = "vulkan")]
        let on_disk = if disk.is_some() { moe_indices.len() - gpu_moe_target } else { 0 };
        #[cfg(not(feature = "vulkan"))]
        let on_disk = 0;
        if moe_in_gtt + cpu_moe_placed + on_disk > 0 {
            eprintln!(
                "ocak: xing MoE expert layers: {} in VRAM, {moe_in_gtt} in host memory (GTT), {on_disk} on disk, {cpu_moe_placed} on CPU",
                gpu_moe_placed - (moe_in_gtt + on_disk).min(gpu_moe_placed)
            );
        }
        let embd = req(&g, "token_embd.weight")?;
        let out_norm = f32v(&g, "output_norm.weight")?;
        let output = g.tensor("output.weight").cloned().unwrap_or_else(|| embd.clone());
        #[cfg(feature = "vulkan")]
        let (vk_x, vk_y, vk_g, vk_u, vk_a, vk_acc, vk_output) = match &vk {
            Some(c) => {
                let x_cap = cfg.n_ff_dense.max(cfg.n_embd).max(cfg.n_head * cfg.kv_rank);
                let x = c.create_device_buffer((x_cap * 4) as u64).ok();
                let y = c
                    .create_device_buffer((cfg.n_vocab.max(cfg.n_ff_dense).max(cfg.n_head * (cfg.key_dim + cfg.kv_rank)) * 4) as u64)
                    .ok();
                let ffn_cap = cfg.n_ff_dense.max(cfg.n_used * cfg.n_ff_exp + cfg.n_ff_shexp);
                let fg = c.create_device_buffer((XING_PREFILL_BATCH * ffn_cap * 4) as u64).ok();
                let fu = c.create_device_buffer((XING_PREFILL_BATCH * ffn_cap * 4) as u64).ok();
                let fa = c.create_device_buffer((XING_PREFILL_BATCH * ffn_cap * 4) as u64).ok();
                let acc = c.create_device_buffer((cfg.n_embd * 4) as u64).ok();
                let vo = try_upload_mat(c, &g, &output);
                (x, y, fg, fu, fa, acc, vo)
            }
            None => (None, None, None, None, None, None, None),
        };

        let hd = cfg.kv_rank + cfg.n_rot;
        #[cfg(feature = "vulkan")]
        let gpu_pipe = if cpu_moe_placed == 0 && vk_output.is_some() {
            if let Some(c) = &vk {
                let mut g_layers = Vec::with_capacity(cfg.n_layer);
                let mut ok = true;
                for l in &layers {
                    let (gate_inp, exp_probs_b) = match &l.ffn {
                        XingFfn::Moe { gate_inp, exp_probs_b, .. } => (
                            try_upload_mat(c, &g, gate_inp).or_else(|| try_upload_mat_gtt(c, &g, gate_inp)),
                            exp_probs_b.as_ref().and_then(|b| upload_f32_buf(c, b)),
                        ),
                        XingFfn::Dense { .. } => (None, None),
                    };
                    let hc_pair = |hc: &Option<HcWeights>| -> Option<(Option<VkMat>, Option<Buffer>)> {
                        match hc {
                            None => Some((None, None)),
                            Some(h) => {
                                let mut params = Vec::with_capacity(27);
                                params.extend_from_slice(&h.scale);
                                params.extend_from_slice(&h.base);
                                let fm = try_upload_mat(c, &g, &h.fn_w).or_else(|| try_upload_mat_gtt(c, &g, &h.fn_w))?;
                                let pb = upload_f32_buf(c, &params)?;
                                Some((Some(fm), Some(pb)))
                            }
                        }
                    };
                    let qan_opt = match &l.q_a_norm {
                        Some(v) => Some(upload_f32_buf(c, v)),
                        None => Some(None),
                    };
                    if let (Some((haf, hap)), Some((hff, hfp)), Some(an), Some(fn_), Some(qan), Some(kvan)) = (
                        hc_pair(&l.hc_attn),
                        hc_pair(&l.hc_ffn),
                        upload_f32_buf(c, &l.attn_norm),
                        upload_f32_buf(c, &l.ffn_norm),
                        qan_opt.and_then(|o| if l.q_a_norm.is_some() { o.map(Some) } else { Some(None) }),
                        upload_f32_buf(c, &l.kv_a_norm),
                    ) {
                        g_layers.push(XingGpuLayer {
                            hc_attn_fn: haf,
                            hc_attn_params: hap,
                            hc_ffn_fn: hff,
                            hc_ffn_params: hfp,
                            attn_norm: an,
                            ffn_norm: fn_,
                            q_a_norm: qan,
                            kv_a_norm: kvan,
                            gate_inp,
                            exp_probs_b,
                        });
                    } else {
                        ok = false;
                        break;
                    }
                }
                let mk = |n: usize| c.create_device_buffer((n.max(1) * 4) as u64).ok();
                let pb = XING_PREFILL_BATCH;
                let sm = if cfg.has_hc { 4 } else { 1 };
                let ones_v = vec![1.0f32; sm * cfg.n_embd];
                let zero_b = vec![0.0f32; cfg.n_expert.max(1)];
                let head_ids_v: Vec<f32> = (0..cfg.n_head as u32).map(f32::from_bits).collect();
                if ok {
                    match (
                        upload_f32_buf(c, &ones_v),
                        mk(pb * sm * cfg.n_embd),
                        mk(pb * sm * cfg.n_embd),
                        mk(pb * sm * cfg.n_embd),
                        mk(if cfg.has_hc { pb * 24 } else { 1 }),
                        mk(if cfg.has_hc { pb * 24 } else { 1 }),
                        mk(pb * cfg.n_embd),
                        mk(pb * cfg.n_embd),
                        mk(pb * cfg.n_embd),
                        mk(pb * cfg.q_rank),
                        mk(pb * cfg.q_rank),
                        mk(pb * hd),
                        mk(pb * cfg.n_head * cfg.key_dim),
                        mk(pb * cfg.n_head * cfg.kv_rank),
                        mk(pb * cfg.n_head * cfg.kv_rank),
                        mk(pb * cfg.n_head * cfg.value_dim),
                        mk(cfg.n_layer * max_ctx * (hd / 2)),
                        mk(pb * cfg.n_expert),
                        mk(pb * cfg.n_used),
                        mk(pb * cfg.n_used),
                        upload_f32_buf(c, &zero_b),
                        upload_f32_buf(c, &out_norm),
                        mk(cfg.n_embd),
                        mk(cfg.n_vocab),
                        mk(pb * cfg.n_used * cfg.n_embd),
                        mk(cfg.n_expert.max(1) * (pb + 1)),
                        upload_f32_buf(c, &head_ids_v),
                        mk(32),
                    ) {
                        (
                            Some(ones),
                            Some(streams_a),
                            Some(streams_b),
                            Some(streams_norm),
                            Some(hc_mixes),
                            Some(hc_out),
                            Some(inp),
                            Some(normed),
                            Some(block_out),
                            Some(q_a),
                            Some(q_an),
                            Some(kv_raw),
                            Some(q_full),
                            Some(q_lat),
                            Some(attn_lat),
                            Some(val_all),
                            Some(kv_cache),
                            Some(router_logits),
                            Some(top_ids),
                            Some(top_w),
                            Some(dummy_bias),
                            Some(out_norm_b),
                            Some(hidden_buf),
                            Some(logits_buf),
                            Some(moe_tmp),
                            Some(moe_list),
                            Some(head_ids),
                            Some(argmax_buf),
                        ) => Some(XingGpuState {
                            layers: g_layers,
                            ones,
                            streams_a,
                            streams_b,
                            streams_norm,
                            hc_mixes,
                            hc_out,
                            inp,
                            normed,
                            block_out,
                            q_a,
                            q_an,
                            kv_raw,
                            q_full,
                            q_lat,
                            attn_lat,
                            val_all,
                            kv_cache,
                            router_logits,
                            top_ids,
                            top_w,
                            dummy_bias,
                            out_norm: out_norm_b,
                            hidden_buf,
                            logits_buf,
                            argmax_buf,
                            moe_tmp,
                            moe_list,
                            head_ids,
                            mla_lat: if unabs_ok {
                                mk(mla_unabs_range(cfg.value_dim.max(cfg.key_dim - cfg.n_rot)) * cfg.kv_rank)
                            } else {
                                None
                            },
                            mla_ml: if unabs_ok { mk(pb * cfg.n_head * 2) } else { None },
                        }),
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Host-side MLA KV cache is only used by the hybrid CPU/GPU path; the full-GPU pipeline
        // keeps its cache in VRAM (skipping this saves n_layer * max_ctx * 576 * 4 bytes of RAM).
        #[cfg(feature = "vulkan")]
        let need_host_kv = gpu_pipe.is_none();
        #[cfg(not(feature = "vulkan"))]
        let need_host_kv = true;
        #[cfg(feature = "vulkan")]
        let apu = vk.as_ref().is_some_and(|c| c.is_amd_apu());
        Ok(Self {
            kv_cache: if need_host_kv {
                vec![0f32; cfg.n_layer * max_ctx * hd]
            } else {
                Vec::new()
            },
            max_ctx,
            gpu_moe_layers: gpu_moe_placed,
            cpu_moe_layers: cpu_moe_placed,
            logits: vec![0f32; cfg.n_vocab],
            hidden: vec![0f32; cfg.n_embd],
            layers,
            embd,
            out_norm,
            output,
            #[cfg(feature = "vulkan")]
            vk,
            #[cfg(feature = "vulkan")]
            vk_x,
            #[cfg(feature = "vulkan")]
            vk_y,
            #[cfg(feature = "vulkan")]
            vk_g,
            #[cfg(feature = "vulkan")]
            vk_u,
            #[cfg(feature = "vulkan")]
            vk_a,
            #[cfg(feature = "vulkan")]
            vk_acc,
            #[cfg(feature = "vulkan")]
            vk_output,
            #[cfg(feature = "vulkan")]
            gpu_pipe,
            #[cfg(feature = "vulkan")]
            pacer: crate::submit_pace::SubmitPacer::for_device(XING_LAYERS_PER_SUBMIT, apu),
            #[cfg(feature = "vulkan")]
            moe_stage,
            #[cfg(feature = "vulkan")]
            disk,
            #[cfg(feature = "vulkan")]
            expert_trace,
            #[cfg(feature = "vulkan")]
            cache_slot_ids,
            #[cfg(feature = "vulkan")]
            cache_misses,
            cfg,
            g,
        })
    }

    fn mv_cpu(&self, ti: &TensorInfo, slice_idx: usize, x: &[f32], y: &mut [f32]) {
        let k = ti.ne[0] as usize;
        let m = ti.ne[1] as usize;
        let slice_bytes = ti.row_bytes() * m;
        let raw = &self.g.tensor_data(ti)[slice_idx * slice_bytes..(slice_idx + 1) * slice_bytes];
        gemv(ti.ty, raw, x, y, k, m);
    }

    #[cfg(feature = "vulkan")]
    fn mv_hybrid(&self, ti: &TensorInfo, vk_mat: Option<&VkMat>, slice_idx: usize, x: &[f32], y: &mut [f32]) {
        if let (Some(ctx), Some(m), Some(bx), Some(by)) = (&self.vk, vk_mat, &self.vk_x, &self.vk_y) {
            if ctx.upload(bx, 0, bytemuck::cast_slice(x)).is_ok() {
                // try_begin: on device loss fall through to the CPU path instead of panicking.
                if let Ok(mut rec) = ctx.try_begin() {
                    rec.qmv(m.ty, &m.buf, slice_idx as u64 * m.slice_bytes, bx, 0, by, 0, m.k, m.m);
                    if rec.finish_and_wait().is_ok() && ctx.download(by, 0, bytemuck::cast_slice_mut(&mut y[..m.m as usize])).is_ok() {
                        return;
                    }
                }
            }
        }
        self.mv_cpu(ti, slice_idx, x, y);
    }

    fn hc_pre(&self, streams: &[f32], w: &HcWeights) -> (Vec<f32>, [f32; 4], [[f32; 4]; 4]) {
        let ne = self.cfg.n_embd;
        let hc = 4usize;
        // RMSNorm over flattened [4 * ne]
        let ss: f32 = streams.iter().map(|v| v * v).sum::<f32>() / (hc * ne) as f32;
        let inv = 1.0 / (ss + self.cfg.eps).sqrt();
        let normed: Vec<f32> = streams.iter().map(|v| v * inv).collect();
        let mut mixes = vec![0f32; 24];
        self.mv_cpu(&w.fn_w, 0, &normed, &mut mixes);

        let mut pre = [0f32; 4];
        let mut post = [0f32; 4];
        for h in 0..4 {
            pre[h] = 1.0 / (1.0 + (-(mixes[h] * w.scale[0] + w.base[h])).exp());
            post[h] = 2.0 / (1.0 + (-(mixes[4 + h] * w.scale[1] + w.base[4 + h])).exp());
        }
        let mut c = [[0f32; 4]; 4]; // [src][dst]
        for k in 0..16 {
            c[k % 4][k / 4] = (mixes[8 + k] * w.scale[2] + w.base[8 + k]).clamp(-30.0, 30.0);
        }
        for d in 0..4 {
            let peak = (0..4).map(|s| c[s][d]).fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in 0..4 {
                c[s][d] = (c[s][d] - peak).exp();
                sum += c[s][d];
            }
            for s in 0..4 {
                c[s][d] /= sum;
            }
        }
        let norm_dst = |c: &mut [[f32; 4]; 4], eps: f32| {
            for s in 0..4 {
                let sum: f32 = eps + (0..4).map(|d| c[s][d]).sum::<f32>();
                for d in 0..4 {
                    c[s][d] /= sum;
                }
            }
        };
        norm_dst(&mut c, self.cfg.hc_eps);
        for _ in 1..self.cfg.hc_iters {
            for d in 0..4 {
                let sum: f32 = self.cfg.hc_eps + (0..4).map(|s| c[s][d]).sum::<f32>();
                for s in 0..4 {
                    c[s][d] /= sum;
                }
            }
            norm_dst(&mut c, self.cfg.hc_eps);
        }
        let mut inp = vec![0f32; ne];
        for h in 0..4 {
            let p = pre[h];
            let sl = &streams[h * ne..(h + 1) * ne];
            for e in 0..ne {
                inp[e] += p * sl[e];
            }
        }
        (inp, post, c)
    }

    fn hc_post(streams: &mut [f32], block_out: &[f32], post: &[f32; 4], comb: &[[f32; 4]; 4], ne: usize) {
        let mut next = vec![0f32; 4 * ne];
        for d in 0..4 {
            let pd = post[d];
            let dst = &mut next[d * ne..(d + 1) * ne];
            for e in 0..ne {
                dst[e] = pd * block_out[e];
            }
            for s in 0..4 {
                let cs = comb[s][d];
                let src = &streams[s * ne..(s + 1) * ne];
                for e in 0..ne {
                    dst[e] += cs * src[e];
                }
            }
        }
        streams.copy_from_slice(&next);
    }

    fn rope_yarn_normal(&self, v: &mut [f32], n_heads: usize, stride: usize, offset_in_head: usize, pos: usize) {
        let n_rot = self.cfg.n_rot;
        let factor = self.cfg.rope_factor;
        let yarn = factor > 1.0;
        let YarnConsts {
            low,
            high,
            rope_mscale: mscale,
            ..
        } = self.cfg.yarn();

        for i in 0..n_rot / 2 {
            let freq_base_inv = self.cfg.rope_base.powf(-2.0 * i as f32 / n_rot as f32);
            let freq = if yarn {
                let ramp = if (high - low).abs() < 1e-6 {
                    if (i as f32) < low {
                        0.0
                    } else {
                        1.0
                    }
                } else {
                    ((i as f32 - low) / (high - low)).clamp(0.0, 1.0)
                };
                freq_base_inv * ((1.0 - ramp) + ramp / factor)
            } else {
                freq_base_inv
            };
            let (s, c) = (pos as f32 * freq).sin_cos();
            let (sc, ss) = (c * mscale, s * mscale);
            for h in 0..n_heads {
                let base = h * stride + offset_in_head;
                let (x0, x1) = (v[base + 2 * i], v[base + 2 * i + 1]);
                v[base + 2 * i] = x0 * sc - x1 * ss;
                v[base + 2 * i + 1] = x0 * ss + x1 * sc;
            }
        }
    }
}

impl Executor for XingExec {
    #[cfg(feature = "vulkan")]
    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        if let Some(io) = &mut self.disk {
            io.adapt_memory();
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let c = self.vk.as_ref()?;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for l in &self.layers {
            if let XingFfn::Moe { vk_cache: Some(ca), .. } = &l.ffn {
                ca.add_to(&mut t, c, self.cfg.n_expert);
                any = true;
            }
        }
        any.then_some(t)
    }

    fn name(&self) -> String {
        format!("xing4-hybrid (gpu_moe={}, cpu_moe={})", self.gpu_moe_layers, self.cpu_moe_layers)
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_inner(token, pos, out, false).map(|_| ())
    }

    /// Greedy decode with the argmax on the device (only the index crosses PCIe). `None` (caller
    /// falls back to `forward`) unless the whole forward runs on the GPU pipeline.
    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        #[cfg(feature = "vulkan")]
        {
            if self.vk.is_some()
                && self.gpu_pipe.is_some()
                && self.vk_g.is_some()
                && self.vk_u.is_some()
                && self.vk_a.is_some()
                && self.vk_output.is_some()
            {
                if pos >= self.max_ctx {
                    return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
                }
                return self.forward_inner(
                    token,
                    pos,
                    Out {
                        logits: true,
                        hidden: false,
                    },
                    true,
                );
            }
        }
        let _ = (token, pos);
        Ok(None)
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    fn max_verify_drafts(&self) -> usize {
        #[cfg(feature = "vulkan")]
        if self.gpu_pipe.is_some() && self.vk.is_some() && self.vk_output.is_some() {
            // Reuses `gp.q_lat` (XING_PREFILL_BATCH * n_head * kv_rank floats) for the batched verify logits.
            let cap = (XING_PREFILL_BATCH * self.cfg.n_head * self.cfg.kv_rank) / self.cfg.n_vocab.max(1);
            return cap.saturating_sub(1).min(XING_MAX_DRAFTS);
        }
        0
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    fn restore_recurrent_to(&mut self, _k: usize) -> Result<(), EngineError> {
        Ok(())
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        #[cfg(feature = "vulkan")]
        if !tokens.is_empty()
            && tokens.len() <= self.max_verify_drafts() + 1
            && self.gpu_pipe.is_some()
            && self.vk.is_some()
            && self.vk_output.is_some()
        {
            if pos0 + tokens.len() > self.max_ctx {
                return Err(EngineError::Context(format!(
                    "pos {} >= max_ctx {}",
                    pos0 + tokens.len() - 1,
                    self.max_ctx
                )));
            }
            let ids = self.forward_verify_gpu_argmax(tokens, pos0)?;
            let hidden = vec![Vec::new(); tokens.len()];
            return Ok(Some((ids, hidden)));
        }
        let _ = (tokens, pos0);
        Ok(None)
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        #[cfg(feature = "vulkan")]
        if !tokens.is_empty()
            && tokens.len() <= self.max_verify_drafts() + 1
            && self.gpu_pipe.is_some()
            && self.vk.is_some()
            && self.vk_output.is_some()
        {
            if pos0 + tokens.len() > self.max_ctx {
                return Err(EngineError::Context(format!(
                    "pos {} >= max_ctx {}",
                    pos0 + tokens.len() - 1,
                    self.max_ctx
                )));
            }
            let logits = self.forward_verify_gpu_logits(tokens, pos0)?;
            let hidden = vec![Vec::new(); tokens.len()];
            return Ok(Some((logits, hidden)));
        }
        let _ = (tokens, pos0);
        Ok(None)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.len() <= 1 {
            if let Some(&tok) = tokens.first() {
                return self.forward(tok, pos0, page_table, out);
            }
            return Ok(());
        }
        #[cfg(feature = "vulkan")]
        if self.gpu_pipe.is_some() && self.vk.is_some() && self.vk_output.is_some() {
            if pos0 + tokens.len() > self.max_ctx {
                return Err(EngineError::Context(format!(
                    "pos {} >= max_ctx {}",
                    pos0 + tokens.len() - 1,
                    self.max_ctx
                )));
            }
            let mut off = 0usize;
            while off < tokens.len() {
                let rows = self.pacer.rows(XING_PREFILL_BATCH, pos0 + off);
                let chunk = &tokens[off..(off + rows).min(tokens.len())];
                let is_last = off + chunk.len() == tokens.len();
                self.forward_batch_gpu_chunk(
                    chunk,
                    pos0 + off,
                    Out {
                        logits: is_last && out.logits,
                        hidden: is_last && out.hidden,
                    },
                )?;
                off += chunk.len();
            }
            return Ok(());
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            self.forward(
                tok,
                pos0 + i,
                page_table,
                Out {
                    logits: is_last && out.logits,
                    hidden: is_last && out.hidden,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(feature = "vulkan")]
fn qmmt_ok(ty: ocak_vk::WType) -> bool {
    ocak_vk::has_tiled_qmm(ty)
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum XingVerifyOut {
    None,
    Argmax,
    Logits,
}

#[cfg(feature = "vulkan")]
impl XingExec {
    fn forward_batch_gpu_chunk(&mut self, chunk: &[u32], pos0: usize, out: Out) -> Result<(), EngineError> {
        self.forward_batch_gpu_inner(chunk, pos0, out, XingVerifyOut::None).map(|_| ())
    }

    fn forward_verify_gpu_argmax(&mut self, chunk: &[u32], pos0: usize) -> Result<Vec<u32>, EngineError> {
        let out = Out {
            logits: false,
            hidden: false,
        };
        let (ids, _) = self.forward_batch_gpu_inner(chunk, pos0, out, XingVerifyOut::Argmax)?;
        Ok(ids)
    }

    fn forward_verify_gpu_logits(&mut self, chunk: &[u32], pos0: usize) -> Result<Vec<Vec<f32>>, EngineError> {
        let out = Out {
            logits: false,
            hidden: false,
        };
        let (_, logits) = self.forward_batch_gpu_inner(chunk, pos0, out, XingVerifyOut::Logits)?;
        Ok(logits)
    }

    fn forward_batch_gpu_inner(
        &mut self,
        chunk: &[u32],
        pos0: usize,
        out: Out,
        verify: XingVerifyOut,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), EngineError> {
        let c = self.cfg;
        let (ne, nh, latent, n_rot, nope, vdim) = (c.n_embd, c.n_head, c.kv_rank, c.n_rot, c.key_dim - c.n_rot, c.value_dim);
        let hd = latent + n_rot;
        let bs = chunk.len();
        // Checking drafts: every row must round as its own single step does, or drafts change the text. So these rows run
        // the kernels of `forward_inner`, not the prefill ones.
        let exact = verify != XingVerifyOut::None;
        let batch = bs as u32;
        let yc = c.yarn();
        let kq_scale = yc.kq_scale;

        let rb = self.embd.row_bytes();
        let emb_raw = self.g.tensor_data(&self.embd);
        let sm = if c.has_hc { 4 } else { 1 };
        let mut streams = vec![0f32; bs * sm * ne];
        let mut emb = vec![0f32; ne];
        for (t, &tok) in chunk.iter().enumerate() {
            let r = tok as usize;
            dequantize_row(self.embd.ty, &emb_raw[r * rb..(r + 1) * rb], &mut emb, ne);
            for h in 0..sm {
                let dst = (t * sm + h) * ne;
                streams[dst..dst + ne].copy_from_slice(&emb);
            }
        }

        let (Some(c_vk), Some(gp), Some(bg), Some(bu), Some(ba), Some(vout)) =
            (&self.vk, &self.gpu_pipe, &self.vk_g, &self.vk_u, &self.vk_a, &self.vk_output)
        else {
            return Err(EngineError::Backend("xing gpu_pipe unavailable".into()));
        };

        c_vk.upload(&gp.streams_a, 0, bytemuck::cast_slice(&streams))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let YarnConsts {
            low, high, rope_mscale, ..
        } = yc;

        let mut rec = c_vk.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);
        let mut cur_a = true;
        let mut submitted = 0usize;
        // What the batch costs in rows of unabsorbed attention (see `mla_unabs_min_rows`).
        let cost_rows = if gp.mla_ml.is_some() && bs >= mla_unabs_min_rows(vdim) {
            bs + 384
        } else {
            (bs * 16).max(256)
        };
        for li in 0..c.n_layer {
            if li - submitted >= self.pacer.layers(cost_rows, pos0 + bs) {
                let t0 = std::time::Instant::now();
                rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                self.pacer.record(li - submitted, cost_rows, pos0 + bs, t0.elapsed());
                submitted = li;
                rec = c_vk.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.set_defer_barriers(true);
            }
            let l = &self.layers[li];
            let gl = &gp.layers[li];
            let (st_cur, st_nxt) = if cur_a {
                (&gp.streams_a, &gp.streams_b)
            } else {
                (&gp.streams_b, &gp.streams_a)
            };

            // 1. HC pre (attn) or plain pre-norm
            if c.has_hc {
                let haf = gl.hc_attn_fn.as_ref().unwrap();
                let hap = gl.hc_attn_params.as_ref().unwrap();
                rec.rms_norm_batch(st_cur, 0, &gp.ones, 0, &gp.streams_norm, 0, (4 * ne) as u32, c.eps, batch);
                rec.barrier();
                rec.qmm(haf.ty, &haf.buf, 0, &gp.streams_norm, 0, &gp.hc_mixes, 0, haf.k, haf.m, batch);
                rec.barrier();
                rec.hc_sinkhorn_batch(&gp.hc_mixes, hap, &gp.hc_out, c.hc_iters as u32, c.hc_eps, batch);
                rec.barrier();
                rec.hc_mix_batch(st_cur, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 0, batch);
                rec.barrier();
                rec.rms_norm_batch(&gp.inp, 0, &gl.attn_norm, 0, &gp.normed, 0, ne as u32, c.eps, batch);
            } else {
                rec.rms_norm_batch(st_cur, 0, &gl.attn_norm, 0, &gp.normed, 0, ne as u32, c.eps, batch);
            }
            rec.barrier();

            // 2. MLA Attention (batched projections + causal batched attention)
            let vkva = l.vk_wkv_a.as_ref().unwrap();
            let vqb = l.vk_wq_b.as_ref().unwrap();
            let vkb = l.vk_wk_b.as_ref().unwrap();
            let vvb = l.vk_wv_b.as_ref().unwrap();
            let vwo = l.vk_wo.as_ref().unwrap();
            if c.q_rank > 0 {
                let va = l.vk_wq_a.as_ref().unwrap();
                rec.qmm(va.ty, &va.buf, 0, &gp.normed, 0, &gp.q_a, 0, va.k, va.m, batch);
                rec.qmm(vkva.ty, &vkva.buf, 0, &gp.normed, 0, &gp.kv_raw, 0, vkva.k, vkva.m, batch);
                rec.barrier();
                rec.rms_norm_batch(
                    &gp.q_a,
                    0,
                    gl.q_a_norm.as_ref().unwrap(),
                    0,
                    &gp.q_an,
                    0,
                    c.q_rank as u32,
                    c.eps,
                    batch,
                );
                rec.rms_norm_batch_strided(
                    &gp.kv_raw,
                    0,
                    &gl.kv_a_norm,
                    0,
                    &gp.kv_raw,
                    0,
                    latent as u32,
                    hd as u32,
                    c.eps,
                    batch,
                );
                rec.barrier();
                rec.qmm(vqb.ty, &vqb.buf, 0, &gp.q_an, 0, &gp.q_full, 0, vqb.k, vqb.m, batch);
            } else {
                rec.qmm(vqb.ty, &vqb.buf, 0, &gp.normed, 0, &gp.q_full, 0, vqb.k, vqb.m, batch);
                rec.qmm(vkva.ty, &vkva.buf, 0, &gp.normed, 0, &gp.kv_raw, 0, vkva.k, vkva.m, batch);
                rec.barrier();
                rec.rms_norm_batch_strided(
                    &gp.kv_raw,
                    0,
                    &gl.kv_a_norm,
                    0,
                    &gp.kv_raw,
                    0,
                    latent as u32,
                    hd as u32,
                    c.eps,
                    batch,
                );
            }
            rec.barrier();
            let kv_layer_off = (li * self.max_ctx * (hd / 2)) as u32;
            rec.rope_yarn_mla_batch(
                &gp.q_full,
                &gp.kv_raw,
                &gp.kv_cache,
                nh as u32,
                c.key_dim as u32,
                nope as u32,
                n_rot as u32,
                latent as u32,
                pos0 as u32,
                kv_layer_off,
                c.rope_base,
                c.rope_factor,
                low,
                high,
                rope_mscale,
                batch,
            );
            rec.barrier();
            // Unabsorbed attention: each key range's latent rows are decompressed into per-head K nope (wk_b^T) and V
            // (wv_b) rows, and a plain multi-head kernel reads 192 + 128 dims per key and head instead of 576 + 512.
            // Small chunks stay absorbed (see `mla_unabs_min_rows`).
            let unabs = match (l.vk_wk_t.as_ref(), &gp.mla_lat, &gp.mla_ml) {
                (Some(wt), Some(lat), Some(ml)) if bs >= mla_unabs_min_rows(vdim) => Some((wt, lat, ml)),
                _ => None,
            };
            if let Some((wt, lat, ml)) = unabs {
                let n_keys = pos0 + bs;
                let range = mla_unabs_range(vdim.max(nope));
                let mut k_lo = 0usize;
                while k_lo < n_keys {
                    let n = range.min(n_keys - k_lo);
                    rec.mla_unpack_latent(&gp.kv_cache, kv_layer_off, k_lo as u32, n as u32, lat);
                    rec.barrier();
                    rec.qmm(wt.ty, &wt.buf, 0, lat, 0, &gp.q_lat, 0, wt.k, wt.m, n as u32);
                    rec.qmm(vvb.ty, &vvb.buf, 0, lat, 0, &gp.attn_lat, 0, vvb.k, vvb.m * nh as u32, n as u32);
                    rec.barrier();
                    if vdim == 256 {
                        rec.mla_mha_prefill_256(
                            &gp.q_full,
                            &gp.kv_cache,
                            &gp.q_lat,
                            &gp.attn_lat,
                            &gp.val_all,
                            ml,
                            nh as u32,
                            kv_layer_off,
                            pos0 as u32,
                            batch,
                            k_lo as u32,
                            n as u32,
                            k_lo == 0,
                            k_lo + n >= n_keys,
                            kq_scale,
                        );
                    } else {
                        rec.mla_mha_prefill(
                            &gp.q_full,
                            &gp.kv_cache,
                            &gp.q_lat,
                            &gp.attn_lat,
                            &gp.val_all,
                            ml,
                            nh as u32,
                            kv_layer_off,
                            pos0 as u32,
                            batch,
                            k_lo as u32,
                            n as u32,
                            k_lo == 0,
                            k_lo + n >= n_keys,
                            kq_scale,
                        );
                    }
                    k_lo += n;
                    if k_lo < n_keys {
                        rec.barrier();
                    }
                }
            } else {
                // Per-head absorbed K projection: one grouped matmul (group = head, entry = t*nh + h).
                if exact {
                    for t in 0..bs {
                        rec.qmv_id_batch(
                            vkb.ty,
                            &vkb.buf,
                            &gp.head_ids,
                            0,
                            nh as u32,
                            &gp.q_full,
                            (t * nh * c.key_dim) as u64,
                            c.key_dim as u32,
                            &gp.q_lat,
                            (t * nh * latent) as u64,
                            vkb.k,
                            vkb.m,
                            vkb.slice_bytes,
                        );
                    }
                } else if !rec.qmm_grouped(
                    vkb.ty,
                    &vkb.buf,
                    0,
                    vkb.slice_bytes,
                    &gp.q_full,
                    0,
                    c.key_dim as u32,
                    1,
                    batch * nh as u32,
                    &gp.q_lat,
                    0,
                    vkb.k,
                    vkb.m,
                    nh as u32,
                    None,
                    batch,
                ) {
                    for t in 0..bs {
                        for h in 0..nh {
                            rec.qmv(
                                vkb.ty,
                                &vkb.buf,
                                h as u64 * vkb.slice_bytes,
                                &gp.q_full,
                                ((t * nh + h) * c.key_dim) as u64,
                                &gp.q_lat,
                                ((t * nh + h) * latent) as u64,
                                vkb.k,
                                vkb.m,
                            );
                        }
                    }
                }
                rec.barrier();
                if exact {
                    rec.mla_attn_rows(
                        &gp.q_lat,
                        &gp.q_full,
                        &gp.kv_cache,
                        &gp.attn_lat,
                        nh as u32,
                        c.key_dim as u32,
                        nope as u32,
                        n_rot as u32,
                        latent as u32,
                        pos0 as u32,
                        kv_layer_off,
                        kq_scale,
                        batch,
                    );
                } else {
                    rec.mla_attn_batch(
                        &gp.q_lat,
                        &gp.q_full,
                        &gp.kv_cache,
                        &gp.attn_lat,
                        nh as u32,
                        c.key_dim as u32,
                        nope as u32,
                        n_rot as u32,
                        latent as u32,
                        pos0 as u32,
                        kv_layer_off,
                        kq_scale,
                        batch,
                    );
                }
                rec.barrier();
                if exact {
                    for t in 0..bs {
                        rec.qmv_id_batch(
                            vvb.ty,
                            &vvb.buf,
                            &gp.head_ids,
                            0,
                            nh as u32,
                            &gp.attn_lat,
                            (t * nh * latent) as u64,
                            latent as u32,
                            &gp.val_all,
                            (t * nh * vdim) as u64,
                            vvb.k,
                            vvb.m,
                            vvb.slice_bytes,
                        );
                    }
                } else if !rec.qmm_grouped(
                    vvb.ty,
                    &vvb.buf,
                    0,
                    vvb.slice_bytes,
                    &gp.attn_lat,
                    0,
                    latent as u32,
                    1,
                    batch * nh as u32,
                    &gp.val_all,
                    0,
                    vvb.k,
                    vvb.m,
                    nh as u32,
                    None,
                    batch,
                ) {
                    for t in 0..bs {
                        for h in 0..nh {
                            rec.qmv(
                                vvb.ty,
                                &vvb.buf,
                                h as u64 * vvb.slice_bytes,
                                &gp.attn_lat,
                                ((t * nh + h) * latent) as u64,
                                &gp.val_all,
                                ((t * nh + h) * vdim) as u64,
                                vvb.k,
                                vvb.m,
                            );
                        }
                    }
                }
            }
            rec.barrier();
            rec.qmm(vwo.ty, &vwo.buf, 0, &gp.val_all, 0, &gp.block_out, 0, vwo.k, vwo.m, batch);
            rec.barrier();
            if c.has_hc {
                rec.hc_mix_batch(st_cur, &gp.block_out, &gp.hc_out, st_nxt, ne as u32, 1, batch);
                rec.barrier();
                cur_a = !cur_a;
            } else {
                rec.add(st_cur, 0, &gp.block_out, 0, batch * ne as u32);
                rec.barrier();
            }

            // 3. HC pre (FFN) or plain pre-norm
            let (st_cur, st_nxt) = if cur_a {
                (&gp.streams_a, &gp.streams_b)
            } else {
                (&gp.streams_b, &gp.streams_a)
            };
            if c.has_hc {
                let hff = gl.hc_ffn_fn.as_ref().unwrap();
                let hfp = gl.hc_ffn_params.as_ref().unwrap();
                rec.rms_norm_batch(st_cur, 0, &gp.ones, 0, &gp.streams_norm, 0, (4 * ne) as u32, c.eps, batch);
                rec.barrier();
                rec.qmm(hff.ty, &hff.buf, 0, &gp.streams_norm, 0, &gp.hc_mixes, 0, hff.k, hff.m, batch);
                rec.barrier();
                rec.hc_sinkhorn_batch(&gp.hc_mixes, hfp, &gp.hc_out, c.hc_iters as u32, c.hc_eps, batch);
                rec.barrier();
                rec.hc_mix_batch(st_cur, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 0, batch);
                rec.barrier();
                rec.rms_norm_batch(&gp.inp, 0, &gl.ffn_norm, 0, &gp.normed, 0, ne as u32, c.eps, batch);
            } else {
                rec.rms_norm_batch(st_cur, 0, &gl.ffn_norm, 0, &gp.normed, 0, ne as u32, c.eps, batch);
            }
            rec.barrier();

            // 4. Dense or MoE FFN
            match &l.ffn {
                XingFfn::Dense {
                    vk_gate, vk_up, vk_down, ..
                } => {
                    let (vg, vu, vd) = (vk_gate.as_ref().unwrap(), vk_up.as_ref().unwrap(), vk_down.as_ref().unwrap());
                    rec.qmm(vg.ty, &vg.buf, 0, &gp.normed, 0, bg, 0, vg.k, vg.m, batch);
                    rec.qmm(vu.ty, &vu.buf, 0, &gp.normed, 0, bu, 0, vu.k, vu.m, batch);
                    rec.barrier();
                    rec.swiglu(bg, 0, bu, 0, ba, 0, batch * c.n_ff_dense as u32);
                    rec.barrier();
                    rec.qmm(vd.ty, &vd.buf, 0, ba, 0, &gp.block_out, 0, vd.k, vd.m, batch);
                    rec.barrier();
                }
                XingFfn::Moe {
                    vk_gate_exps,
                    vk_up_exps,
                    vk_down_exps,
                    vk_cache,
                    vk_gate_sh,
                    vk_up_sh,
                    vk_down_sh,
                    ..
                } => {
                    let vgi = gl.gate_inp.as_ref().unwrap();
                    let (vgs, vus, vds) = (
                        vk_gate_sh.as_ref().unwrap(),
                        vk_up_sh.as_ref().unwrap(),
                        vk_down_sh.as_ref().unwrap(),
                    );
                    let sh_off = (bs * c.n_used * c.n_ff_exp) as u64;
                    rec.qmm(vgi.ty, &vgi.buf, 0, &gp.normed, 0, &gp.router_logits, 0, vgi.k, vgi.m, batch);
                    rec.qmm(vgs.ty, &vgs.buf, 0, &gp.normed, 0, bg, sh_off, vgs.k, vgs.m, batch);
                    rec.qmm(vus.ty, &vus.buf, 0, &gp.normed, 0, bu, sh_off, vus.k, vus.m, batch);
                    rec.barrier();
                    let (bias_buf, has_bias) = match &gl.exp_probs_b {
                        Some(b) => (b, true),
                        None => (&gp.dummy_bias, false),
                    };
                    let n_used = c.n_used as u32;
                    if c.sigmoid_router {
                        rec.moe_topk_batch(
                            &gp.router_logits,
                            bias_buf,
                            &gp.top_ids,
                            &gp.top_w,
                            c.n_expert as u32,
                            n_used,
                            has_bias,
                            c.exp_weights_norm,
                            c.exp_weights_scale,
                            batch,
                        );
                    } else {
                        rec.moe_topk_softmax_batch(
                            &gp.router_logits,
                            &gp.top_ids,
                            &gp.top_w,
                            c.n_expert as u32,
                            n_used,
                            c.exp_weights_scale,
                            None,
                            batch,
                        );
                    }
                    rec.swiglu(bg, sh_off, bu, sh_off, ba, sh_off, batch * vgs.m);
                    rec.barrier();
                    let (vg, vu, vd) = (
                        vk_gate_exps.as_ref().unwrap(),
                        vk_up_exps.as_ref().unwrap(),
                        vk_down_exps.as_ref().unwrap(),
                    );
                    // Shared down (batched qmm) + all B tokens' routed gate/up in parallel!
                    rec.qmm(vds.ty, &vds.buf, 0, ba, sh_off, &gp.block_out, 0, vds.k, vds.m, batch);
                    if exact {
                        let cached = vk_cache.as_ref().zip(self.cache_slot_ids.as_ref()).zip(self.cache_misses.as_ref());
                        let step = cached.map_or(batch, |((cache, _), _)| cache.group_tokens(n_used).max(1));
                        // One group of tokens at a time: the next lookup may evict this one's experts.
                        for t0 in (0..batch).step_by(step as usize) {
                            let n = step.min(batch - t0);
                            if let (Some(((cache, slot_ids), misses)), Some(io), true) = (cached, &mut self.disk, vg.on_disk) {
                                let (ids, n_exp) = ((&gp.top_ids, t0 * n_used, n * n_used), c.n_expert as u32);
                                let slices = [vg.slice_bytes, vu.slice_bytes, vd.slice_bytes];
                                io.lookup(&mut rec, li, cache, ids, slot_ids, misses, n_exp, &slices)?;
                            } else if let Some(((cache, slot_ids), misses)) = cached {
                                cache.record_at(
                                    &mut rec,
                                    &gp.top_ids,
                                    t0 * n_used,
                                    slot_ids,
                                    misses,
                                    n * n_used,
                                    c.n_expert as u32,
                                    &[&vg.buf, &vu.buf, &vd.buf],
                                    &[vg.slice_bytes, vu.slice_bytes, vd.slice_bytes],
                                );
                            }
                            let (ids, wg, wu, wd) = match cached {
                                Some(((cache, slot_ids), _)) => (slot_ids, &cache.bufs[0], &cache.bufs[1], &cache.bufs[2]),
                                None => (&gp.top_ids, &vg.buf, &vu.buf, &vd.buf),
                            };
                            let ffn = (c.n_used * c.n_ff_exp) as u64;
                            for t in t0..t0 + n {
                                let (x, y) = (t as u64 * ne as u64, t as u64 * ffn);
                                let slot = t * n_used;
                                rec.qmv_id_batch(vg.ty, wg, ids, slot, n_used, &gp.normed, x, 0, bg, y, vg.k, vg.m, vg.slice_bytes);
                                rec.qmv_id_batch(vu.ty, wu, ids, slot, n_used, &gp.normed, x, 0, bu, y, vu.k, vu.m, vu.slice_bytes);
                            }
                            rec.barrier();
                            let off = t0 as u64 * ffn;
                            rec.swiglu(bg, off, bu, off, ba, off, n * ffn as u32);
                            rec.barrier();
                            for t in t0..t0 + n {
                                rec.qmv_id_batch(
                                    vd.ty,
                                    wd,
                                    ids,
                                    t * n_used,
                                    n_used,
                                    ba,
                                    t as u64 * ffn,
                                    c.n_ff_exp as u32,
                                    &gp.moe_tmp,
                                    t as u64 * (c.n_used * ne) as u64,
                                    vd.k,
                                    vd.m,
                                    vd.slice_bytes,
                                );
                            }
                            rec.barrier();
                        }
                    }
                    if !exact {
                        // Routed experts: bucket the bs*n_used (token, slot) entries by expert, then one
                        // grouped tiled matmul per projection (each expert's weights read once per tile).
                        let grouped = qmmt_ok(vg.ty) && qmmt_ok(vu.ty) && qmmt_ok(vd.ty) && c.n_expert <= 256;
                        let n_exp = c.n_expert as u32;
                        // GTT-resident experts: one DMA copy per tensor into VRAM staging (only worthwhile when
                        // enough tokens activate most experts; small verify/prefill batches read only active experts).
                        let staged: Option<[&Buffer; 3]> = match &self.moe_stage {
                            Some(st)
                                if grouped
                                    && vg.in_gtt
                                    && bs >= 16
                                    && crate::expert_cache::copy_experts_first(c_vk, batch, 96, &[vg.ty, vu.ty, vd.ty]) =>
                            {
                                for (src, dst) in [(vg, &st[0]), (vu, &st[1]), (vd, &st[2])] {
                                    rec.copy_buf_bytes(&src.buf, dst, src.slice_bytes * c.n_expert as u64);
                                }
                                Some([&st[0], &st[1], &st[2]])
                            }
                            _ => None,
                        };
                        if grouped {
                            rec.barrier();
                            rec.moe_group(&gp.top_ids, &gp.moe_list, batch * n_used, n_exp, batch);
                            rec.barrier();
                        }
                        let staged = match (&mut self.disk, &self.moe_stage) {
                            (Some(io), Some([a, b, d])) if vg.on_disk => {
                                let slices = [vg.slice_bytes, vu.slice_bytes, vd.slice_bytes];
                                let counts = (&gp.moe_list, c.n_expert);
                                io.stage(c_vk, &mut rec, li, &mut (li + 1..c.n_layer), batch, counts, &[a, b, d], &slices)?;
                                // That waited for everything before it.
                                submitted = li;
                                Some([a, b, d])
                            }
                            _ => staged,
                        };
                        let (wg_buf, wu_buf, wd_buf) = match staged {
                            Some([a, b, d]) => (a, b, d),
                            None => (&vg.buf, &vu.buf, &vd.buf),
                        };
                        if grouped {
                            rec.qmm_grouped(
                                vg.ty,
                                wg_buf,
                                0,
                                vg.slice_bytes,
                                &gp.normed,
                                0,
                                ne as u32,
                                n_used,
                                batch,
                                bg,
                                0,
                                vg.k,
                                vg.m,
                                n_exp,
                                Some(&gp.moe_list),
                                batch,
                            );
                            rec.qmm_grouped(
                                vu.ty,
                                wu_buf,
                                0,
                                vu.slice_bytes,
                                &gp.normed,
                                0,
                                ne as u32,
                                n_used,
                                batch,
                                bu,
                                0,
                                vu.k,
                                vu.m,
                                n_exp,
                                Some(&gp.moe_list),
                                batch,
                            );
                        } else {
                            for t in 0..bs {
                                let slot_base = (t * c.n_used) as u32;
                                let y_off = (t * c.n_used * c.n_ff_exp) as u64;
                                rec.qmv_id_batch(
                                    vg.ty,
                                    &vg.buf,
                                    &gp.top_ids,
                                    slot_base,
                                    n_used,
                                    &gp.normed,
                                    (t * ne) as u64,
                                    0,
                                    bg,
                                    y_off,
                                    vg.k,
                                    vg.m,
                                    vg.slice_bytes,
                                );
                                rec.qmv_id_batch(
                                    vu.ty,
                                    &vu.buf,
                                    &gp.top_ids,
                                    slot_base,
                                    n_used,
                                    &gp.normed,
                                    (t * ne) as u64,
                                    0,
                                    bu,
                                    y_off,
                                    vu.k,
                                    vu.m,
                                    vu.slice_bytes,
                                );
                            }
                        }
                        rec.barrier();
                        rec.swiglu(bg, 0, bu, 0, ba, 0, batch * n_used * c.n_ff_exp as u32);
                        rec.barrier();
                        if grouped {
                            rec.qmm_grouped(
                                vd.ty,
                                wd_buf,
                                0,
                                vd.slice_bytes,
                                ba,
                                0,
                                c.n_ff_exp as u32,
                                1,
                                batch * n_used,
                                &gp.moe_tmp,
                                0,
                                vd.k,
                                vd.m,
                                n_exp,
                                Some(&gp.moe_list),
                                batch,
                            );
                        } else {
                            for t in 0..bs {
                                let slot_base = (t * c.n_used) as u32;
                                let a_off = (t * c.n_used * c.n_ff_exp) as u64;
                                let tmp_off = (t * c.n_used * ne) as u64;
                                rec.qmv_id_batch(
                                    vd.ty,
                                    &vd.buf,
                                    &gp.top_ids,
                                    slot_base,
                                    n_used,
                                    ba,
                                    a_off,
                                    c.n_ff_exp as u32,
                                    &gp.moe_tmp,
                                    tmp_off,
                                    vd.k,
                                    vd.m,
                                    vd.slice_bytes,
                                );
                            }
                        }
                        rec.barrier();
                    }
                    rec.add_scaled_id_tokens(&gp.block_out, 0, &gp.moe_tmp, 0, &gp.top_w, ne as u32, 0, n_used, false, batch);
                    rec.barrier();
                }
            }
            if c.has_hc {
                rec.hc_mix_batch(st_cur, &gp.block_out, &gp.hc_out, st_nxt, ne as u32, 1, batch);
                rec.barrier();
                cur_a = !cur_a;
            } else {
                rec.add(st_cur, 0, &gp.block_out, 0, batch * ne as u32);
                rec.barrier();
            }
        }

        let st_final = if cur_a { &gp.streams_a } else { &gp.streams_b };
        if verify != XingVerifyOut::None {
            let final_src = if c.has_hc {
                rec.hc_mix_batch(st_final, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 2, batch);
                rec.barrier();
                &gp.inp
            } else {
                st_final
            };
            rec.rms_norm_batch(final_src, 0, &gp.out_norm, 0, &gp.normed, 0, ne as u32, c.eps, batch);
            rec.barrier();
            rec.qmm(vout.ty, &vout.buf, 0, &gp.normed, 0, &gp.q_lat, 0, vout.k, vout.m, batch);
            rec.barrier();
            if verify == XingVerifyOut::Argmax {
                for t in 0..bs {
                    rec.argmax_at(&gp.q_lat, (t * c.n_vocab) as u64, &gp.argmax_buf, t as u32, vout.m);
                }
                rec.barrier();
            }
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            if verify == XingVerifyOut::Argmax {
                let mut ids = vec![0u32; bs];
                c_vk.download(&gp.argmax_buf, 0, bytemuck::cast_slice_mut(&mut ids))
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                return Ok((ids, Vec::new()));
            } else {
                let mut flat = vec![0f32; bs * c.n_vocab];
                c_vk.download(&gp.q_lat, 0, bytemuck::cast_slice_mut(&mut flat))
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                let rows = flat.chunks_exact(c.n_vocab).map(|s| s.to_vec()).collect();
                return Ok((Vec::new(), rows));
            }
        }
        if out.logits || out.hidden {
            let last_off = ((bs - 1) * ne) as u64;
            if c.has_hc {
                rec.hc_mix_batch(st_final, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 2, batch);
                rec.barrier();
                rec.rms_norm(&gp.inp, last_off, &gp.out_norm, 0, &gp.hidden_buf, 0, ne as u32, c.eps);
            } else {
                rec.rms_norm(st_final, last_off, &gp.out_norm, 0, &gp.hidden_buf, 0, ne as u32, c.eps);
            }
            rec.barrier();
        }
        if out.logits {
            rec.qmv(vout.ty, &vout.buf, 0, &gp.hidden_buf, 0, &gp.logits_buf, 0, vout.k, vout.m);
            rec.barrier();
        }
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
        if out.hidden {
            c_vk.download(&gp.hidden_buf, 0, bytemuck::cast_slice_mut(&mut self.hidden))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        if out.logits {
            c_vk.download(&gp.logits_buf, 0, bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok((Vec::new(), Vec::new()))
    }
}

impl XingExec {
    /// Single-token forward; with `argmax` (GPU pipeline only) returns the greedy token instead
    /// of reading back logits.
    fn forward_inner(&mut self, token: u32, pos: usize, out: Out, argmax: bool) -> Result<Option<u32>, EngineError> {
        let _ = argmax;
        if pos >= self.max_ctx {
            return Err(EngineError::Context(format!("pos {pos} >= max_ctx {}", self.max_ctx)));
        }
        let c = self.cfg;
        let (ne, nh, latent, n_rot, nope, vdim) = (c.n_embd, c.n_head, c.kv_rank, c.n_rot, c.key_dim - c.n_rot, c.value_dim);
        let hd = latent + n_rot;
        let yc = c.yarn();
        let kq_scale = yc.kq_scale;

        // Embed token & repeat across 4 hyper-connection streams
        let mut emb = vec![0f32; ne];
        let rb = self.embd.row_bytes();
        let r = token as usize;
        dequantize_row(self.embd.ty, &self.g.tensor_data(&self.embd)[r * rb..(r + 1) * rb], &mut emb, ne);
        let sm = if c.has_hc { 4 } else { 1 };
        let mut streams = vec![0f32; sm * ne];
        for h in 0..sm {
            streams[h * ne..(h + 1) * ne].copy_from_slice(&emb);
        }

        // Fast path: ENTIRE 40-layer forward pass in ONE SINGLE Vulkan vkQueueSubmit!
        #[cfg(feature = "vulkan")]
        if let (Some(c_vk), Some(gp), Some(bg), Some(bu), Some(ba), Some(vout)) =
            (&self.vk, &self.gpu_pipe, &self.vk_g, &self.vk_u, &self.vk_a, &self.vk_output)
        {
            c_vk.upload(&gp.streams_a, 0, bytemuck::cast_slice(&streams))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            let YarnConsts {
                low, high, rope_mscale, ..
            } = yc;

            let mut rec = c_vk.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_defer_barriers(true);
            let mut cur_a = true; // true -> streams_a is active, false -> streams_b is active
            for li in 0..c.n_layer {
                let l = &self.layers[li];
                let gl = &gp.layers[li];
                let (st_cur, st_nxt) = if cur_a {
                    (&gp.streams_a, &gp.streams_b)
                } else {
                    (&gp.streams_b, &gp.streams_a)
                };

                // 1. HC pre (attn) or plain pre-norm
                if c.has_hc {
                    let haf = gl.hc_attn_fn.as_ref().unwrap();
                    let hap = gl.hc_attn_params.as_ref().unwrap();
                    rec.rms_norm(st_cur, 0, &gp.ones, 0, &gp.streams_norm, 0, (4 * ne) as u32, c.eps);
                    rec.barrier();
                    rec.qmv(haf.ty, &haf.buf, 0, &gp.streams_norm, 0, &gp.hc_mixes, 0, haf.k, haf.m);
                    rec.barrier();
                    rec.hc_sinkhorn(&gp.hc_mixes, hap, &gp.hc_out, c.hc_iters as u32, c.hc_eps);
                    rec.barrier();
                    rec.hc_mix(st_cur, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 0);
                    rec.barrier();
                    rec.rms_norm(&gp.inp, 0, &gl.attn_norm, 0, &gp.normed, 0, ne as u32, c.eps);
                } else {
                    rec.rms_norm(st_cur, 0, &gl.attn_norm, 0, &gp.normed, 0, ne as u32, c.eps);
                }
                rec.barrier();

                // 2. MLA Attention (100% GPU with parallel head projections!)
                let vkva = l.vk_wkv_a.as_ref().unwrap();
                let vqb = l.vk_wq_b.as_ref().unwrap();
                let vkb = l.vk_wk_b.as_ref().unwrap();
                let vvb = l.vk_wv_b.as_ref().unwrap();
                let vwo = l.vk_wo.as_ref().unwrap();
                let kv_layer_off = (li * self.max_ctx * (hd / 2)) as u32;
                if c.q_rank > 0 {
                    let va = l.vk_wq_a.as_ref().unwrap();
                    rec.qmv(va.ty, &va.buf, 0, &gp.normed, 0, &gp.q_a, 0, va.k, va.m);
                    rec.qmv(vkva.ty, &vkva.buf, 0, &gp.normed, 0, &gp.kv_raw, 0, vkva.k, vkva.m);
                    rec.barrier();
                    rec.rms_norm(&gp.q_a, 0, gl.q_a_norm.as_ref().unwrap(), 0, &gp.q_an, 0, c.q_rank as u32, c.eps);
                    rec.rms_norm(&gp.kv_raw, 0, &gl.kv_a_norm, 0, &gp.kv_raw, 0, latent as u32, c.eps);
                    rec.barrier();
                    rec.qmv(vqb.ty, &vqb.buf, 0, &gp.q_an, 0, &gp.q_full, 0, vqb.k, vqb.m);
                } else {
                    rec.qmv(vqb.ty, &vqb.buf, 0, &gp.normed, 0, &gp.q_full, 0, vqb.k, vqb.m);
                    rec.qmv(vkva.ty, &vkva.buf, 0, &gp.normed, 0, &gp.kv_raw, 0, vkva.k, vkva.m);
                    rec.barrier();
                    rec.rms_norm(&gp.kv_raw, 0, &gl.kv_a_norm, 0, &gp.kv_raw, 0, latent as u32, c.eps);
                }
                rec.barrier();
                rec.rope_yarn_mla(
                    &gp.q_full,
                    &gp.kv_raw,
                    &gp.kv_cache,
                    nh as u32,
                    c.key_dim as u32,
                    nope as u32,
                    n_rot as u32,
                    latent as u32,
                    pos as u32,
                    kv_layer_off,
                    c.rope_base,
                    c.rope_factor,
                    low,
                    high,
                    rope_mscale,
                );
                rec.barrier();
                // All heads in one indexed matvec (slice h * slice_bytes, input stride key_dim).
                rec.qmv_id_batch(
                    vkb.ty,
                    &vkb.buf,
                    &gp.head_ids,
                    0,
                    nh as u32,
                    &gp.q_full,
                    0,
                    c.key_dim as u32,
                    &gp.q_lat,
                    0,
                    vkb.k,
                    vkb.m,
                    vkb.slice_bytes,
                );
                rec.barrier();
                rec.mla_attn(
                    &gp.q_lat,
                    &gp.q_full,
                    &gp.kv_cache,
                    &gp.attn_lat,
                    nh as u32,
                    c.key_dim as u32,
                    nope as u32,
                    n_rot as u32,
                    latent as u32,
                    pos as u32,
                    kv_layer_off,
                    kq_scale,
                );
                rec.barrier();
                rec.qmv_id_batch(
                    vvb.ty,
                    &vvb.buf,
                    &gp.head_ids,
                    0,
                    nh as u32,
                    &gp.attn_lat,
                    0,
                    latent as u32,
                    &gp.val_all,
                    0,
                    vvb.k,
                    vvb.m,
                    vvb.slice_bytes,
                );
                rec.barrier();
                rec.qmv(vwo.ty, &vwo.buf, 0, &gp.val_all, 0, &gp.block_out, 0, vwo.k, vwo.m);
                rec.barrier();
                if c.has_hc {
                    rec.hc_mix(st_cur, &gp.block_out, &gp.hc_out, st_nxt, ne as u32, 1);
                    rec.barrier();
                    cur_a = !cur_a;
                } else {
                    rec.add(st_cur, 0, &gp.block_out, 0, ne as u32);
                    rec.barrier();
                }

                // 3. HC pre (FFN) or plain pre-norm
                let (st_cur, st_nxt) = if cur_a {
                    (&gp.streams_a, &gp.streams_b)
                } else {
                    (&gp.streams_b, &gp.streams_a)
                };
                if c.has_hc {
                    let hff = gl.hc_ffn_fn.as_ref().unwrap();
                    let hfp = gl.hc_ffn_params.as_ref().unwrap();
                    rec.rms_norm(st_cur, 0, &gp.ones, 0, &gp.streams_norm, 0, (4 * ne) as u32, c.eps);
                    rec.barrier();
                    rec.qmv(hff.ty, &hff.buf, 0, &gp.streams_norm, 0, &gp.hc_mixes, 0, hff.k, hff.m);
                    rec.barrier();
                    rec.hc_sinkhorn(&gp.hc_mixes, hfp, &gp.hc_out, c.hc_iters as u32, c.hc_eps);
                    rec.barrier();
                    rec.hc_mix(st_cur, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 0);
                    rec.barrier();
                    rec.rms_norm(&gp.inp, 0, &gl.ffn_norm, 0, &gp.normed, 0, ne as u32, c.eps);
                } else {
                    rec.rms_norm(st_cur, 0, &gl.ffn_norm, 0, &gp.normed, 0, ne as u32, c.eps);
                }
                rec.barrier();

                // 4. Dense or Batched 2D MoE FFN (routed + shared in parallel!)
                match &l.ffn {
                    XingFfn::Dense {
                        vk_gate, vk_up, vk_down, ..
                    } => {
                        let (vg, vu, vd) = (vk_gate.as_ref().unwrap(), vk_up.as_ref().unwrap(), vk_down.as_ref().unwrap());
                        rec.qmv(vg.ty, &vg.buf, 0, &gp.normed, 0, bg, 0, vg.k, vg.m);
                        rec.qmv(vu.ty, &vu.buf, 0, &gp.normed, 0, bu, 0, vu.k, vu.m);
                        rec.barrier();
                        rec.swiglu(bg, 0, bu, 0, ba, 0, c.n_ff_dense as u32);
                        rec.barrier();
                        rec.qmv(vd.ty, &vd.buf, 0, ba, 0, &gp.block_out, 0, vd.k, vd.m);
                        rec.barrier();
                    }
                    XingFfn::Moe {
                        vk_gate_exps,
                        vk_up_exps,
                        vk_down_exps,
                        vk_cache,
                        vk_gate_sh,
                        vk_up_sh,
                        vk_down_sh,
                        ..
                    } => {
                        let vgi = gl.gate_inp.as_ref().unwrap();
                        let (vgs, vus, vds) = (
                            vk_gate_sh.as_ref().unwrap(),
                            vk_up_sh.as_ref().unwrap(),
                            vk_down_sh.as_ref().unwrap(),
                        );
                        let sh_off = (c.n_used * c.n_ff_exp) as u64;
                        // Router + shared gate/up in parallel!
                        rec.qmv(vgi.ty, &vgi.buf, 0, &gp.normed, 0, &gp.router_logits, 0, vgi.k, vgi.m);
                        rec.qmv(vgs.ty, &vgs.buf, 0, &gp.normed, 0, bg, sh_off, vgs.k, vgs.m);
                        rec.qmv(vus.ty, &vus.buf, 0, &gp.normed, 0, bu, sh_off, vus.k, vus.m);
                        rec.barrier();
                        let (bias_buf, has_bias) = match &gl.exp_probs_b {
                            Some(b) => (b, true),
                            None => (&gp.dummy_bias, false),
                        };
                        let n_used = c.n_used as u32;
                        if c.sigmoid_router {
                            rec.moe_topk(
                                &gp.router_logits,
                                bias_buf,
                                &gp.top_ids,
                                &gp.top_w,
                                c.n_expert as u32,
                                n_used,
                                has_bias,
                                c.exp_weights_norm,
                                c.exp_weights_scale,
                            );
                        } else {
                            rec.moe_topk_softmax_batch(
                                &gp.router_logits,
                                &gp.top_ids,
                                &gp.top_w,
                                c.n_expert as u32,
                                n_used,
                                c.exp_weights_scale,
                                None,
                                1,
                            );
                        }
                        if let Some(tr) = self.expert_trace.as_mut() {
                            let n = tr.slot.iter().flatten().count();
                            let slot = *tr.slot[li].get_or_insert(n);
                            rec.copy_buf_region(&gp.top_ids, 0, &tr.buf, (slot * c.n_used * 4) as u64, (c.n_used * 4) as u64);
                        }
                        rec.swiglu(bg, sh_off, bu, sh_off, ba, sh_off, vgs.m);
                        rec.barrier();
                        let (vg, vu, vd) = (
                            vk_gate_exps.as_ref().unwrap(),
                            vk_up_exps.as_ref().unwrap(),
                            vk_down_exps.as_ref().unwrap(),
                        );
                        // Host-resident experts decode through the VRAM cache.
                        let cached = vk_cache.as_ref().zip(self.cache_slot_ids.as_ref()).zip(self.cache_misses.as_ref());
                        if let (Some(((cache, slot_ids), misses)), Some(io), true) = (cached, &mut self.disk, vg.on_disk) {
                            let (ids, n_exp) = ((&gp.top_ids, 0, n_used), c.n_expert as u32);
                            let slices = [vg.slice_bytes, vu.slice_bytes, vd.slice_bytes];
                            io.lookup(&mut rec, li, cache, ids, slot_ids, misses, n_exp, &slices)?;
                        } else if let Some(((cache, slot_ids), misses)) = cached {
                            cache.record(
                                &mut rec,
                                &gp.top_ids,
                                slot_ids,
                                misses,
                                n_used,
                                c.n_expert as u32,
                                &[&vg.buf, &vu.buf, &vd.buf],
                                &[vg.slice_bytes, vu.slice_bytes, vd.slice_bytes],
                            );
                        }
                        let (ids, wg, wu, wd) = match cached {
                            Some(((cache, slot_ids), _)) => (slot_ids, &cache.bufs[0], &cache.bufs[1], &cache.bufs[2]),
                            None => (&gp.top_ids, &vg.buf, &vu.buf, &vd.buf),
                        };
                        // Batched 2D routed gate/up + shared down in parallel!
                        rec.qmv_id_batch(vg.ty, wg, ids, 0, n_used, &gp.normed, 0, 0, bg, 0, vg.k, vg.m, vg.slice_bytes);
                        rec.qmv_id_batch(vu.ty, wu, ids, 0, n_used, &gp.normed, 0, 0, bu, 0, vu.k, vu.m, vu.slice_bytes);
                        rec.qmv(vds.ty, &vds.buf, 0, ba, sh_off, &gp.block_out, 0, vds.k, vds.m);
                        rec.barrier();
                        rec.swiglu(bg, 0, bu, 0, ba, 0, (c.n_used * c.n_ff_exp) as u32);
                        rec.barrier();
                        rec.qmv_id_batch(
                            vd.ty,
                            wd,
                            ids,
                            0,
                            n_used,
                            ba,
                            0,
                            c.n_ff_exp as u32,
                            &gp.moe_tmp,
                            0,
                            vd.k,
                            vd.m,
                            vd.slice_bytes,
                        );
                        rec.barrier();
                        // Accumulate all 4 weighted routed experts onto shared block_out in 1 dispatch!
                        rec.add_scaled_id_batch(&gp.block_out, 0, &gp.moe_tmp, 0, &gp.top_w, ne as u32, 0, n_used, false);
                        rec.barrier();
                    }
                }
                if c.has_hc {
                    rec.hc_mix(st_cur, &gp.block_out, &gp.hc_out, st_nxt, ne as u32, 1);
                    rec.barrier();
                    cur_a = !cur_a;
                } else {
                    rec.add(st_cur, 0, &gp.block_out, 0, ne as u32);
                    rec.barrier();
                }
            }

            // Final collapse + output_norm + lm_head
            let st_final = if cur_a { &gp.streams_a } else { &gp.streams_b };
            if out.logits || out.hidden {
                if c.has_hc {
                    rec.hc_mix(st_final, &gp.block_out, &gp.hc_out, &gp.inp, ne as u32, 2);
                    rec.barrier();
                    rec.rms_norm(&gp.inp, 0, &gp.out_norm, 0, &gp.hidden_buf, 0, ne as u32, c.eps);
                } else {
                    rec.rms_norm(st_final, 0, &gp.out_norm, 0, &gp.hidden_buf, 0, ne as u32, c.eps);
                }
                rec.barrier();
            }
            if out.logits {
                rec.qmv(vout.ty, &vout.buf, 0, &gp.hidden_buf, 0, &gp.logits_buf, 0, vout.k, vout.m);
                rec.barrier();
            }
            if argmax {
                rec.argmax(&gp.logits_buf, 0, &gp.argmax_buf, c.n_vocab as u32);
                rec.barrier();
                let mut idx = [0u32; 1];
                let mut ids = vec![0u32; self.expert_trace.as_ref().map_or(0, |_| c.n_layer * c.n_used)];
                if let Some(tr) = &self.expert_trace {
                    rec.finish_and_read(&mut [
                        (&gp.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx)),
                        (&tr.buf, 0, bytemuck::cast_slice_mut(&mut ids)),
                    ])
                } else {
                    rec.finish_and_read(&mut [(&gp.argmax_buf, 0, bytemuck::cast_slice_mut(&mut idx))])
                }
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                if let Some(tr) = self.expert_trace.as_mut() {
                    tr.write(&ids, c.n_used, c.n_expert);
                }
                return Ok(Some(idx[0]));
            }
            // Read back inside the same submit (no separate download submits).
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(2);
            if out.hidden {
                reads.push((&gp.hidden_buf, 0, bytemuck::cast_slice_mut(&mut self.hidden)));
            }
            if out.logits {
                reads.push((&gp.logits_buf, 0, bytemuck::cast_slice_mut(&mut self.logits)));
            }
            let mut ids = vec![0u32; self.expert_trace.as_ref().map_or(0, |_| c.n_layer * c.n_used)];
            if let Some(tr) = &self.expert_trace {
                reads.push((&tr.buf, 0, bytemuck::cast_slice_mut(&mut ids)));
            }
            rec.finish_and_read(&mut reads).map_err(|e| EngineError::Backend(e.to_string()))?;
            if let Some(tr) = self.expert_trace.as_mut() {
                tr.write(&ids, c.n_used, c.n_expert);
            }
            return Ok(None);
        }

        let mut normed = vec![0f32; ne];
        let mut q_a = vec![0f32; c.q_rank];
        let mut q_an = vec![0f32; c.q_rank];
        let mut q_full = vec![0f32; nh * c.key_dim];
        let mut kv_raw = vec![0f32; hd];
        #[cfg_attr(not(feature = "vulkan"), allow(unused_mut))]
        let mut q_lat = vec![0f32; nh * latent];
        let mut attn_lat = vec![0f32; nh * latent];
        let mut val_all = vec![0f32; nh * vdim];
        let mut block_out = vec![0f32; ne];

        for li in 0..c.n_layer {
            // 1. Hyper-Connection pre + MLA attention
            let hc_attn_state = self.layers[li].hc_attn.as_ref().map(|w| self.hc_pre(&streams, w));
            let inp_attn: &[f32] = match &hc_attn_state {
                Some((inp, _, _)) => inp,
                None => &streams,
            };
            ops::rms_norm(inp_attn, &self.layers[li].attn_norm, &mut normed, c.eps);

            // Fused GPU Submit 1: wq_a + wkv_a from `normed`
            if c.q_rank > 0 {
                #[cfg(feature = "vulkan")]
                let did_gpu_a = if let (Some(c_vk), Some(bx), Some(by), Some(va), Some(vkva)) = (
                    &self.vk,
                    &self.vk_x,
                    &self.vk_y,
                    &self.layers[li].vk_wq_a,
                    &self.layers[li].vk_wkv_a,
                ) {
                    let _ = c_vk.upload(bx, 0, bytemuck::cast_slice(&normed));
                    let mut rec = c_vk.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                    rec.qmv(va.ty, &va.buf, 0, bx, 0, by, 0, va.k, va.m);
                    rec.qmv(vkva.ty, &vkva.buf, 0, bx, 0, by, c.q_rank as u64, vkva.k, vkva.m);
                    if rec.finish_and_wait().is_ok() {
                        let mut pack = vec![0f32; c.q_rank + hd];
                        let _ = c_vk.download(by, 0, bytemuck::cast_slice_mut(&mut pack));
                        q_a.copy_from_slice(&pack[..c.q_rank]);
                        kv_raw.copy_from_slice(&pack[c.q_rank..c.q_rank + hd]);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(feature = "vulkan"))]
                let did_gpu_a = false;
                if !did_gpu_a {
                    self.mv_cpu(self.layers[li].wq_a.as_ref().unwrap(), 0, &normed, &mut q_a);
                    self.mv_cpu(&self.layers[li].wkv_a, 0, &normed, &mut kv_raw);
                }
                ops::rms_norm(&q_a, self.layers[li].q_a_norm.as_ref().unwrap(), &mut q_an, c.eps);
            } else {
                self.mv_cpu(&self.layers[li].wkv_a, 0, &normed, &mut kv_raw);
            }
            let q_in: &[f32] = if c.q_rank > 0 { &q_an } else { &normed };

            // Fused GPU Submit 2: wq_b -> wk_b (absorption) in ONE command buffer!
            #[cfg(feature = "vulkan")]
            let did_gpu_qk = if let (Some(c_vk), Some(bx), Some(by), Some(vqb), Some(vkb)) =
                (&self.vk, &self.vk_x, &self.vk_y, &self.layers[li].vk_wq_b, &self.layers[li].vk_wk_b)
            {
                let _ = c_vk.upload(bx, 0, bytemuck::cast_slice(q_in));
                let mut rec = c_vk.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.qmv(vqb.ty, &vqb.buf, 0, bx, 0, by, 0, vqb.k, vqb.m);
                let q_lat_off = (nh * c.key_dim) as u64;
                for h in 0..nh {
                    rec.qmv(
                        vkb.ty,
                        &vkb.buf,
                        h as u64 * vkb.slice_bytes,
                        by,
                        (h * c.key_dim) as u64,
                        by,
                        q_lat_off + (h * latent) as u64,
                        vkb.k,
                        vkb.m,
                    );
                }
                if rec.finish_and_wait().is_ok() {
                    let mut pack = vec![0f32; nh * c.key_dim + nh * latent];
                    let _ = c_vk.download(by, 0, bytemuck::cast_slice_mut(&mut pack));
                    q_full.copy_from_slice(&pack[..nh * c.key_dim]);
                    q_lat.copy_from_slice(&pack[nh * c.key_dim..]);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            #[cfg(not(feature = "vulkan"))]
            let did_gpu_qk = false;
            if !did_gpu_qk {
                #[cfg(feature = "vulkan")]
                self.mv_hybrid(&self.layers[li].wq_b, self.layers[li].vk_wq_b.as_ref(), 0, q_in, &mut q_full);
                #[cfg(not(feature = "vulkan"))]
                self.mv_cpu(&self.layers[li].wq_b, 0, q_in, &mut q_full);
            }

            self.rope_yarn_normal(&mut q_full, nh, c.key_dim, nope, pos);
            self.rope_yarn_normal(&mut kv_raw, 1, hd, latent, pos);

            // Normalize kv_latent (first 512 floats) & store in MLA KV cache
            let mut kvl_norm = vec![0f32; latent];
            ops::rms_norm(&kv_raw[..latent], &self.layers[li].kv_a_norm, &mut kvl_norm, c.eps);
            kv_raw[..latent].copy_from_slice(&kvl_norm);

            let kv_layer_base = li * self.max_ctx * hd;
            self.kv_cache[kv_layer_base + pos * hd..kv_layer_base + (pos + 1) * hd].copy_from_slice(&kv_raw);

            // Parallel 32-head latent attention
            let kv_slice = &self.kv_cache[kv_layer_base..kv_layer_base + (pos + 1) * hd];
            if did_gpu_qk {
                attn_lat.par_chunks_mut(latent).enumerate().for_each(|(h, ah)| {
                    let ql = &q_lat[h * latent..(h + 1) * latent];
                    let qp = &q_full[h * c.key_dim + nope..h * c.key_dim + c.key_dim];
                    let mut scores = vec![0f32; pos + 1];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let kc = &kv_slice[t * hd..(t + 1) * hd];
                        let dot = ops::dot_f32(ql, &kc[..latent]) + ops::dot_f32(qp, &kc[latent..latent + n_rot]);
                        let s = dot * kq_scale;
                        scores[t] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    ah.fill(0.0);
                    for t in 0..=pos {
                        let w = scores[t] * inv;
                        let vc = &kv_slice[t * hd..t * hd + latent];
                        ops::axpy_f32(ah, vc, w);
                    }
                });
                // Fused GPU Submit 3: 32x wv_b -> wo in ONE command buffer!
                #[cfg(feature = "vulkan")]
                let did_gpu_vo = if let (Some(c_vk), Some(bx), Some(by), Some(bacc), Some(vvb), Some(vwo)) = (
                    &self.vk,
                    &self.vk_x,
                    &self.vk_y,
                    &self.vk_acc,
                    &self.layers[li].vk_wv_b,
                    &self.layers[li].vk_wo,
                ) {
                    let _ = c_vk.upload(bx, 0, bytemuck::cast_slice(&attn_lat));
                    let mut rec = c_vk.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                    for h in 0..nh {
                        rec.qmv(
                            vvb.ty,
                            &vvb.buf,
                            h as u64 * vvb.slice_bytes,
                            bx,
                            (h * latent) as u64,
                            by,
                            (h * vdim) as u64,
                            vvb.k,
                            vvb.m,
                        );
                    }
                    rec.qmv(vwo.ty, &vwo.buf, 0, by, 0, bacc, 0, vwo.k, vwo.m);
                    if rec.finish_and_wait().is_ok() {
                        let _ = c_vk.download(bacc, 0, bytemuck::cast_slice_mut(&mut block_out));
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(feature = "vulkan"))]
                let did_gpu_vo = false;
                if !did_gpu_vo {
                    let wv_b_ti = &self.layers[li].wv_b;
                    let wv_b_raw = self.g.tensor_data(wv_b_ti);
                    let wv_b_stride = wv_b_ti.row_bytes() * wv_b_ti.ne[1] as usize;
                    val_all.par_chunks_mut(vdim).enumerate().for_each(|(h, val_h)| {
                        let ah = &attn_lat[h * latent..(h + 1) * latent];
                        let wvb_h = &wv_b_raw[h * wv_b_stride..(h + 1) * wv_b_stride];
                        ocak_cpu::gemv::gemv_serial(wv_b_ti.ty, wvb_h, ah, val_h, latent, vdim);
                    });
                    #[cfg(feature = "vulkan")]
                    self.mv_hybrid(&self.layers[li].wo, self.layers[li].vk_wo.as_ref(), 0, &val_all, &mut block_out);
                    #[cfg(not(feature = "vulkan"))]
                    self.mv_cpu(&self.layers[li].wo, 0, &val_all, &mut block_out);
                }
            } else {
                let wk_b_ti = &self.layers[li].wk_b;
                let wv_b_ti = &self.layers[li].wv_b;
                let wk_b_raw = self.g.tensor_data(wk_b_ti);
                let wv_b_raw = self.g.tensor_data(wv_b_ti);
                let wk_b_stride = wk_b_ti.row_bytes() * wk_b_ti.ne[1] as usize;
                let wv_b_stride = wv_b_ti.row_bytes() * wv_b_ti.ne[1] as usize;
                val_all.par_chunks_mut(vdim).enumerate().for_each(|(h, val_h)| {
                    let qn = &q_full[h * c.key_dim..h * c.key_dim + nope];
                    let qp = &q_full[h * c.key_dim + nope..h * c.key_dim + c.key_dim];
                    let mut ql = vec![0f32; latent];
                    let wkb_h = &wk_b_raw[h * wk_b_stride..(h + 1) * wk_b_stride];
                    ocak_cpu::gemv::gemv_serial(wk_b_ti.ty, wkb_h, qn, &mut ql, nope, latent);
                    let mut scores = vec![0f32; pos + 1];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let kc = &kv_slice[t * hd..(t + 1) * hd];
                        let dot = ops::dot_f32(&ql, &kc[..latent]) + ops::dot_f32(qp, &kc[latent..latent + n_rot]);
                        let s = dot * kq_scale;
                        scores[t] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let mut ah = vec![0f32; latent];
                    for t in 0..=pos {
                        let w = scores[t] * inv;
                        let vc = &kv_slice[t * hd..t * hd + latent];
                        ops::axpy_f32(&mut ah, vc, w);
                    }
                    let wvb_h = &wv_b_raw[h * wv_b_stride..(h + 1) * wv_b_stride];
                    ocak_cpu::gemv::gemv_serial(wv_b_ti.ty, wvb_h, &ah, val_h, latent, vdim);
                });
                #[cfg(feature = "vulkan")]
                self.mv_hybrid(&self.layers[li].wo, self.layers[li].vk_wo.as_ref(), 0, &val_all, &mut block_out);
                #[cfg(not(feature = "vulkan"))]
                self.mv_cpu(&self.layers[li].wo, 0, &val_all, &mut block_out);
            }
            if let Some((_, post, comb)) = hc_attn_state {
                Self::hc_post(&mut streams, &block_out, &post, &comb, ne);
            } else {
                ops::add(&mut streams, &block_out);
            }

            // 2. Hyper-Connection pre + Dense or MoE FFN
            let hc_ffn_state = self.layers[li].hc_ffn.as_ref().map(|w| self.hc_pre(&streams, w));
            let inp_ffn: &[f32] = match &hc_ffn_state {
                Some((inp, _, _)) => inp,
                None => &streams,
            };
            ops::rms_norm(inp_ffn, &self.layers[li].ffn_norm, &mut normed, c.eps);

            match &self.layers[li].ffn {
                XingFfn::Dense {
                    gate,
                    up,
                    down,
                    #[cfg(feature = "vulkan")]
                    vk_gate,
                    #[cfg(feature = "vulkan")]
                    vk_up,
                    #[cfg(feature = "vulkan")]
                    vk_down,
                } => {
                    let mut g_buf = vec![0f32; c.n_ff_dense];
                    let mut u_buf = vec![0f32; c.n_ff_dense];
                    let mut a_buf = vec![0f32; c.n_ff_dense];
                    #[cfg(feature = "vulkan")]
                    {
                        self.mv_hybrid(gate, vk_gate.as_ref(), 0, &normed, &mut g_buf);
                        self.mv_hybrid(up, vk_up.as_ref(), 0, &normed, &mut u_buf);
                        ops::swiglu(&g_buf, &u_buf, &mut a_buf);
                        self.mv_hybrid(down, vk_down.as_ref(), 0, &a_buf, &mut block_out);
                    }
                    #[cfg(not(feature = "vulkan"))]
                    {
                        self.mv_cpu(gate, 0, &normed, &mut g_buf);
                        self.mv_cpu(up, 0, &normed, &mut u_buf);
                        ops::swiglu(&g_buf, &u_buf, &mut a_buf);
                        self.mv_cpu(down, 0, &a_buf, &mut block_out);
                    }
                }
                XingFfn::Moe {
                    gate_inp,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    #[cfg(feature = "vulkan")]
                    vk_gate_exps,
                    #[cfg(feature = "vulkan")]
                    vk_up_exps,
                    #[cfg(feature = "vulkan")]
                    vk_down_exps,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    #[cfg(feature = "vulkan")]
                    vk_gate_sh,
                    #[cfg(feature = "vulkan")]
                    vk_up_sh,
                    #[cfg(feature = "vulkan")]
                    vk_down_sh,
                    ..
                } => {
                    let mut r_logits = vec![0f32; c.n_expert];
                    self.mv_cpu(gate_inp, 0, &normed, &mut r_logits);
                    let (sel, wts): (Vec<(usize, f32)>, Vec<f32>) = if c.sigmoid_router {
                        let probs: Vec<f32> = r_logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                        let mut sel: Vec<(usize, f32)> = probs
                            .iter()
                            .enumerate()
                            .map(|(idx, &p)| (idx, p + exp_probs_b.as_ref().map(|b| b[idx]).unwrap_or(0.0)))
                            .collect();
                        sel.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                        sel.truncate(c.n_used);
                        let mut wts: Vec<f32> = sel.iter().map(|&(idx, _)| probs[idx]).collect();
                        if c.exp_weights_norm {
                            let sum = wts.iter().sum::<f32>().max(6.103_515_6e-5);
                            for w in &mut wts {
                                *w /= sum;
                            }
                        }
                        if c.exp_weights_scale != 1.0 && c.exp_weights_scale != 0.0 {
                            for w in &mut wts {
                                *w *= c.exp_weights_scale;
                            }
                        }
                        (sel, wts)
                    } else {
                        let mut sel: Vec<(usize, f32)> = r_logits.iter().copied().enumerate().collect();
                        sel.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                        sel.truncate(c.n_used);
                        let mx = sel[0].1;
                        let mut wts: Vec<f32> = sel.iter().map(|&(_, v)| (v - mx).exp()).collect();
                        let sum: f32 = wts.iter().sum();
                        let sc = if c.exp_weights_scale != 0.0 { c.exp_weights_scale } else { 1.0 };
                        for w in &mut wts {
                            *w = *w / sum * sc;
                        }
                        (sel, wts)
                    };

                    #[cfg(feature = "vulkan")]
                    let did_fused_gpu = if let (
                        Some(ctx),
                        Some(bx),
                        Some(by),
                        Some(bg),
                        Some(bu),
                        Some(ba),
                        Some(bacc),
                        Some(vg),
                        Some(vu),
                        Some(vd),
                        Some(vgs),
                        Some(vus),
                        Some(vds),
                    ) = (
                        &self.vk,
                        &self.vk_x,
                        &self.vk_y,
                        &self.vk_g,
                        &self.vk_u,
                        &self.vk_a,
                        &self.vk_acc,
                        vk_gate_exps.as_ref(),
                        vk_up_exps.as_ref(),
                        vk_down_exps.as_ref(),
                        vk_gate_sh.as_ref(),
                        vk_up_sh.as_ref(),
                        vk_down_sh.as_ref(),
                    ) {
                        if ctx.upload(bx, 0, bytemuck::cast_slice(&normed)).is_ok() {
                            let mut rec = ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                            rec.zero_buf(bacc);
                            for (k_i, &(exp_id, _)) in sel.iter().enumerate() {
                                rec.qmv(vg.ty, &vg.buf, exp_id as u64 * vg.slice_bytes, bx, 0, bg, 0, vg.k, vg.m);
                                rec.qmv(vu.ty, &vu.buf, exp_id as u64 * vu.slice_bytes, bx, 0, bu, 0, vu.k, vu.m);
                                rec.swiglu(bg, 0, bu, 0, ba, 0, c.n_ff_exp as u32);
                                rec.qmv(vd.ty, &vd.buf, exp_id as u64 * vd.slice_bytes, ba, 0, by, 0, vd.k, vd.m);
                                rec.add_scaled(bacc, 0, by, 0, ne as u32, wts[k_i]);
                            }
                            rec.qmv(vgs.ty, &vgs.buf, 0, bx, 0, bg, 0, vgs.k, vgs.m);
                            rec.qmv(vus.ty, &vus.buf, 0, bx, 0, bu, 0, vus.k, vus.m);
                            rec.swiglu(bg, 0, bu, 0, ba, 0, vgs.m);
                            rec.qmv(vds.ty, &vds.buf, 0, ba, 0, by, 0, vds.k, vds.m);
                            rec.add(bacc, 0, by, 0, ne as u32);
                            rec.finish_and_wait().is_ok() && ctx.download(bacc, 0, bytemuck::cast_slice_mut(&mut block_out)).is_ok()
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    #[cfg(not(feature = "vulkan"))]
                    let did_fused_gpu = false;

                    if !did_fused_gpu {
                        block_out.fill(0.0);
                        let mut g_e = vec![0f32; c.n_ff_exp];
                        let mut u_e = vec![0f32; c.n_ff_exp];
                        let mut a_e = vec![0f32; c.n_ff_exp];
                        let mut d_e = vec![0f32; ne];
                        for (k_i, &(exp_id, _)) in sel.iter().enumerate() {
                            self.mv_cpu(gate_exps, exp_id, &normed, &mut g_e);
                            self.mv_cpu(up_exps, exp_id, &normed, &mut u_e);
                            ops::swiglu(&g_e, &u_e, &mut a_e);
                            self.mv_cpu(down_exps, exp_id, &a_e, &mut d_e);
                            let w = wts[k_i];
                            for e in 0..ne {
                                block_out[e] += w * d_e[e];
                            }
                        }
                        let mut g_sh = vec![0f32; gate_shexp.n_rows()];
                        let mut u_sh = vec![0f32; up_shexp.n_rows()];
                        let mut a_sh = vec![0f32; gate_shexp.n_rows()];
                        self.mv_cpu(gate_shexp, 0, &normed, &mut g_sh);
                        self.mv_cpu(up_shexp, 0, &normed, &mut u_sh);
                        ops::swiglu(&g_sh, &u_sh, &mut a_sh);
                        self.mv_cpu(down_shexp, 0, &a_sh, &mut d_e);
                        ops::add(&mut block_out, &d_e);
                    }
                }
            }
            if let Some((_, post, comb)) = hc_ffn_state {
                Self::hc_post(&mut streams, &block_out, &post, &comb, ne);
            } else {
                ops::add(&mut streams, &block_out);
            }
        }

        if out.logits || out.hidden {
            if c.has_hc {
                let mut mean = vec![0f32; ne];
                for h in 0..4 {
                    let sl = &streams[h * ne..(h + 1) * ne];
                    for e in 0..ne {
                        mean[e] += 0.25 * sl[e];
                    }
                }
                ops::rms_norm(&mean, &self.out_norm, &mut self.hidden, c.eps);
            } else {
                ops::rms_norm(&streams, &self.out_norm, &mut self.hidden, c.eps);
            }
        }
        if out.logits {
            let h = self.hidden.clone();
            let mut lg = std::mem::take(&mut self.logits);
            #[cfg(feature = "vulkan")]
            self.mv_hybrid(&self.output, self.vk_output.as_ref(), 0, &h, &mut lg);
            #[cfg(not(feature = "vulkan"))]
            self.mv_cpu(&self.output, 0, &h, &mut lg);
            self.logits = lg;
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checking drafts gives the logits of single steps, bit for bit: `OCAK_VERIFY_MODEL=file.gguf cargo test --release
    /// -p ocak-engine xing_verify -- --ignored --nocapture`. A 12 GB GPU keeps part of the experts in host memory.
    #[test]
    #[ignore = "needs a Vulkan GPU and a GLM / Xing / DeepSeek2 model"]
    fn xing_verify_matches_single_steps_bitwise() {
        let Ok(p) = std::env::var("OCAK_VERIFY_MODEL") else {
            return;
        };
        let g = Arc::new(GgufFile::open(&p).unwrap());
        let mut e = XingExec::new(g, true, 2048, 0).unwrap();
        let toks: Vec<u32> = (0..1100u32).map(|i| 1000 + (i * 7919) % 20000).collect();
        let out = Out {
            logits: true,
            hidden: false,
        };
        let mut done = 0;
        // Across 16 and 1024 keys, where the attention splits the context differently.
        for (at, n) in [(3usize, 2usize), (12, 8), (300, 4), (1019, 8)] {
            e.forward_batch(&toks[done..at], done, &[], out).unwrap();
            let single: Vec<Vec<f32>> = (at..at + n)
                .map(|i| {
                    e.forward(toks[i], i, &[], out).unwrap();
                    e.logits().to_vec()
                })
                .collect();
            let (rows, _) = e.forward_verify_logits(&toks[at..at + n], at, &[]).unwrap().unwrap();
            for (i, (a, b)) in single.iter().zip(&rows).enumerate() {
                let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                assert!(a == b, "token {} of {n} at {at}: logits differ by up to {d}", i + 1);
            }
            done = at + n;
        }
        eprintln!("{p}: bit-identical");
    }

    #[test]
    #[ignore]
    fn xing_vk_vs_cpu_parity() {
        let home = std::env::var("HOME").unwrap_or_default();
        let p = std::path::PathBuf::from(home).join("models/Xing4.0-29B-A4B-IQ3_XXS.gguf");
        if !p.exists() {
            return;
        }
        let g = Arc::new(GgufFile::open(&p).unwrap());
        let mut vk = XingExec::new(Arc::clone(&g), true, 64, 0).unwrap();
        let mut cpu = XingExec::new(Arc::clone(&g), false, 64, 40).unwrap();
        let toks = [1u32, 100, 200];
        for (pos, &tok) in toks.iter().enumerate() {
            let out = Out {
                logits: true,
                hidden: false,
            };
            vk.forward(tok, pos, &[], out).unwrap();
            cpu.forward(tok, pos, &[], out).unwrap();
            let lv = vk.logits();
            let lc = cpu.logits();
            let mut dot = 0.0f64;
            let mut nv = 0.0f64;
            let mut nc = 0.0f64;
            let mut max_d = 0.0f32;
            for (&a, &b) in lv.iter().zip(lc.iter()) {
                dot += a as f64 * b as f64;
                nv += a as f64 * a as f64;
                nc += b as f64 * b as f64;
                max_d = max_d.max((a - b).abs());
            }
            let cos = dot / (nv.sqrt() * nc.sqrt());
            let top_v = lv.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            let top_c = lc.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            println!(
                "pos={pos} cos_sim={cos:.6} max_diff={max_d:.4} top_vk=({}, {:.3}) top_cpu=({}, {:.3})",
                top_v.0, top_v.1, top_c.0, top_c.1
            );
            assert!(cos > 0.999, "Xing VK vs CPU mismatch at pos={pos}: cos_sim={cos}");
        }
    }
}
