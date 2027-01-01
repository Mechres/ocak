//! Native Qwen3.5 / RVN NextN Multi-Token Prediction (MTP) self-speculative draft head (`blk.{n_layer}.*`).
use crate::config::ModelConfig;
#[cfg(feature = "vulkan")]
use crate::config::MoeConfig;
use crate::exec::EngineError;
#[cfg(feature = "hip")]
use crate::exec::HipMtpShared;
#[cfg(feature = "vulkan")]
use crate::expert_cache::ExpertCache;
use ocak_cpu::{gemv, ops};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
#[cfg(feature = "hip")]
use ocak_hip::{HipBuffer, HipGraphExec, HipIqKernels, HipStream, HipWType};
#[cfg(feature = "vulkan")]
use ocak_vk::{Buffer, Recorder, VkContext, WType};
use std::sync::Arc;

#[cfg(feature = "vulkan")]
struct MtpGpuMat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
}

/// Rows per batched warmup pass.
#[cfg(feature = "vulkan")]
const WARM_ROWS: usize = 128;

#[cfg(feature = "vulkan")]
struct WarmBufs {
    tok_e: Buffer,
    h: Buffer,
    concat: Buffer,
    x: Buffer,
    xn: Buffer,
    k: Buffer,
    v: Buffer,
}

/// Experts of the head kept in VRAM when the rest are in host memory.
#[cfg(feature = "vulkan")]
const HEAD_CACHE_SLOTS: usize = 64;

/// Routed-experts FFN of a head whose model is a mixture of experts (Qwen3.5-35B-A3B). `ffn_gate`, `ffn_up` and `ffn_down`
/// of `MtpGpu` are then the stacked experts.
#[cfg(feature = "vulkan")]
struct MtpGpuMoe {
    cfg: MoeConfig,
    router: MtpGpuMat,
    shexp: [MtpGpuMat; 3],
    shexp_gate: MtpGpuMat,
    /// Bytes of one expert in `ffn_gate`, `ffn_up` and `ffn_down`.
    slices: [u64; 3],
    cache: Option<ExpertCache>,
    router_logits: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    slot_ids: Buffer,
    misses: Buffer,
    /// Output of each routed expert.
    outs: Buffer,
}

#[cfg(feature = "vulkan")]
struct MtpGpu {
    ctx: Arc<VkContext>,
    head_buf: Arc<Buffer>,
    head_ty: WType,
    head_k: u32,
    head_m: u32,
    eh_proj: MtpGpuMat,
    wq: MtpGpuMat,
    wk: MtpGpuMat,
    wv: MtpGpuMat,
    wo: MtpGpuMat,
    ffn_gate: MtpGpuMat,
    ffn_up: MtpGpuMat,
    ffn_down: MtpGpuMat,
    enorm: Buffer,
    hnorm: Buffer,
    attn_norm: Buffer,
    post_attn_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    head_norm: Buffer,
    // Scratch & KV buffers
    kv: Buffer,
    pt_buf: Buffer,
    tok_e: Buffer,
    h_in: Buffer,
    concat: Buffer,
    x: Buffer,
    xn: Buffer,
    qg: Buffer,
    q: Buffer,
    q_gate: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    o: Buffer,
    gf: Buffer,
    uf: Buffer,
    af: Buffer,
    h_out: Buffer,
    logits: Buffer,
    argmax_out: Buffer,
    moe: Option<MtpGpuMoe>,
    /// Optional PrismML forward Hadamard `(signs_buf, scratch_buf, block_size)` before `head_buf`.
    head_hadamard: Option<(Option<Buffer>, Buffer, u32)>,
    /// Batched prompt-warmup scratch (allocated on first use).
    warm: Option<WarmBufs>,
    /// KV caches of the slots that draft, by slot; while one is in use it is swapped with `kv`.
    seqs: std::collections::HashMap<usize, Buffer>,
}

#[cfg(feature = "vulkan")]
impl MtpGpu {
    fn qmv(rec: &mut Recorder<'_>, w: &MtpGpuMat, x: &Buffer, y: &Buffer) {
        rec.qmv(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m);
    }

    /// `o = ffn(xn)`, ending in a barrier.
    fn record_ffn(&self, rec: &mut Recorder<'_>) {
        if let Some(m) = &self.moe {
            return self.record_moe(rec, m);
        }
        Self::qmv(rec, &self.ffn_gate, &self.xn, &self.gf);
        Self::qmv(rec, &self.ffn_up, &self.xn, &self.uf);
        rec.barrier();
        rec.swiglu(&self.gf, 0, &self.uf, 0, &self.af, 0, self.ffn_gate.m);
        rec.barrier();
        Self::qmv(rec, &self.ffn_down, &self.af, &self.o);
        rec.barrier();
    }

    /// The routed experts and the gated shared one, as `VkExec::record_moe_ffn` runs them for one token.
    fn record_moe(&self, rec: &mut Recorder<'_>, m: &MtpGpuMoe) {
        let (n_exp, n_used, n_ff) = (m.cfg.n_expert as u32, m.cfg.n_used as u32, m.cfg.n_ff_exp as u32);
        let ne = m.router.k;
        let w = [&self.ffn_gate, &self.ffn_up, &self.ffn_down];
        Self::qmv(rec, &m.router, &self.xn, &m.router_logits);
        rec.barrier();
        rec.moe_topk_softmax_batch(&m.router_logits, &m.top_ids, &m.top_w, n_exp, n_used, m.cfg.scale, None, 1);
        rec.barrier();
        let (ids, bufs) = match &m.cache {
            Some(c) => {
                let srcs = w.map(|w| &w.buf);
                c.record(rec, &m.top_ids, &m.slot_ids, &m.misses, n_used, n_exp, &srcs, &m.slices);
                (&m.slot_ids, [&c.bufs[0], &c.bufs[1], &c.bufs[2]])
            }
            None => (&m.top_ids, w.map(|w| &w.buf)),
        };
        let run = |rec: &mut Recorder<'_>, i: usize, x: &Buffer, stride: u32, y: &Buffer| {
            rec.qmv_id_batch(w[i].ty, bufs[i], ids, 0, n_used, x, 0, stride, y, 0, w[i].k, w[i].m, m.slices[i]);
        };
        run(rec, 0, &self.xn, 0, &self.gf);
        run(rec, 1, &self.xn, 0, &self.uf);
        rec.barrier();
        rec.swiglu(&self.gf, 0, &self.uf, 0, &self.af, 0, n_used * n_ff);
        rec.barrier();
        run(rec, 2, &self.af, n_ff, &m.outs);
        rec.barrier();
        rec.add_scaled_id_tokens(&self.o, 0, &m.outs, 0, &m.top_w, ne, 0, n_used, true, 1);
        rec.barrier();
        let [gate, up, down] = &m.shexp;
        Self::qmv(rec, gate, &self.xn, &self.gf);
        Self::qmv(rec, up, &self.xn, &self.uf);
        Self::qmv(rec, &m.shexp_gate, &self.xn, &m.router_logits);
        rec.barrier();
        rec.swiglu(&self.gf, 0, &self.uf, 0, &self.af, 0, gate.m);
        rec.barrier();
        Self::qmv(rec, down, &self.af, &m.outs);
        rec.barrier();
        rec.mul_head_sigmoid_batch(&m.outs, &m.router_logits, 1, ne, 1);
        rec.barrier();
        rec.add(&self.o, 0, &m.outs, 0, ne);
        rec.barrier();
    }
}

#[cfg(feature = "hip")]
struct MtpHipMat {
    buf: HipBuffer,
    ty: HipWType,
    k: u32,
    m: u32,
}

#[cfg(feature = "hip")]
struct MtpHip {
    shared: HipMtpShared,
    stream: HipStream,
    eh_proj: MtpHipMat,
    wq: MtpHipMat,
    wk: MtpHipMat,
    wv: MtpHipMat,
    wo: MtpHipMat,
    ffn_gate: MtpHipMat,
    ffn_up: MtpHipMat,
    ffn_down: MtpHipMat,
    enorm: HipBuffer,
    hnorm: HipBuffer,
    attn_norm: HipBuffer,
    post_attn_norm: HipBuffer,
    q_norm: HipBuffer,
    k_norm: HipBuffer,
    head_norm: HipBuffer,
    kv: HipBuffer,
    pt_buf: HipBuffer,
    tok_e: HipBuffer,
    h_in: HipBuffer,
    concat: HipBuffer,
    x: HipBuffer,
    xn: HipBuffer,
    qg: HipBuffer,
    q: HipBuffer,
    q_gate: HipBuffer,
    k: HipBuffer,
    v: HipBuffer,
    attn: HipBuffer,
    o: HipBuffer,
    gf: HipBuffer,
    uf: HipBuffer,
    af: HipBuffer,
    h_out: HipBuffer,
    logits: HipBuffer,
    argmax_pv: HipBuffer,
    argmax_pi: HipBuffer,
    argmax_out: HipBuffer,
    xq: HipBuffer,
    xsc: HipBuffer,
    step_meta: HipBuffer,
    graph_draft: Option<HipGraphExec>,
    graph_draft_chain: Option<HipGraphExec>,
}

#[cfg(feature = "hip")]
impl MtpHip {
    fn qmv_buf(
        &self,
        buf: &HipBuffer,
        ty: HipWType,
        k: u32,
        m: u32,
        x_f32: &HipBuffer,
        y: &HipBuffer,
        quantize: bool,
    ) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        if quantize && ty.uses_q8_act() {
            self.shared
                .kernels
                .quant_q8(&self.stream, x_f32, &self.xq, &self.xsc, k / 32)
                .map_err(map_e)?;
        }
        if ty.is_iq() {
            self.shared
                .iq_kernels
                .as_ref()
                .unwrap()
                .qmv(
                    ty,
                    &self.stream,
                    buf,
                    &self.xq,
                    &self.xsc,
                    y,
                    self.shared.iq_tbl.as_ref().unwrap(),
                    k,
                    m,
                    1,
                )
                .map_err(map_e)
        } else {
            self.shared
                .kernels
                .qmv(ty, &self.stream, buf, x_f32, &self.xq, &self.xsc, y, k, m, 1)
                .map_err(map_e)
        }
    }

    fn qmv(&self, mat: &MtpHipMat, x_f32: &HipBuffer, y: &HipBuffer, quantize: bool) -> Result<(), EngineError> {
        self.qmv_buf(&mat.buf, mat.ty, mat.k, mat.m, x_f32, y, quantize)
    }
}

/// Drafts of a head with experts are kept while the head gives all of a step together at least this probability
/// (`OCAK_MTP_MIN_PROB`): every verified row reads experts of its own, so a wrong draft costs half a decode step.
const MOE_MIN_PROB: f32 = 0.6;

/// Tensors of a mixture-of-experts head besides the experts themselves.
struct HeadMoe {
    router: TensorInfo,
    shexp: [TensorInfo; 3],
    shexp_gate: TensorInfo,
}

pub struct MtpDrafter {
    g: Arc<GgufFile>,
    cfg: ModelConfig,
    embd: TensorInfo,
    eh_proj: TensorInfo,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    wq: TensorInfo,
    wk: TensorInfo,
    wv: TensorInfo,
    wo: TensorInfo,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_gate: TensorInfo,
    ffn_up: TensorInfo,
    ffn_down: TensorInfo,
    moe: Option<HeadMoe>,
    /// Drafts less likely than this are not verified (0: all are).
    min_prob: f32,
    /// Probability of the last draft, where `min_prob` needs it.
    prob: f32,
    head_norm: Vec<f32>,
    head_w: TensorInfo,
    kv: Vec<f32>,
    tok_e_scratch: Vec<f32>,
    max_ctx: usize,
    #[cfg(feature = "vulkan")]
    gpu: Option<MtpGpu>,
    /// The part of the vocabulary the drafts on Vulkan look at.
    #[cfg(feature = "vulkan")]
    window: crate::draft_window::DraftWindow,
    #[cfg(feature = "hip")]
    hip: Option<MtpHip>,
}

fn req(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("MTP missing {name}")))
}

fn f32v(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    Ok(g.tensor_to_f32(&req(g, name)?))
}

impl MtpDrafter {
    pub fn try_load(g: Arc<GgufFile>, cfg: ModelConfig, max_ctx: usize) -> Result<Option<Self>, EngineError> {
        let nextn = g.arch_u64("nextn_predict_layers").unwrap_or(0);
        if nextn == 0 || !cfg.spec().supports_mtp_drafter {
            return Ok(None);
        }
        let il = cfg.n_layer;
        let p = |s: &str| format!("blk.{il}.{s}");
        if g.tensor(&p("nextn.eh_proj.weight")).is_none() {
            return Ok(None);
        }
        let embd = g
            .tensor(&p("nextn.embed_tokens.weight"))
            .or_else(|| g.tensor("token_embd.weight"))
            .cloned()
            .ok_or_else(|| EngineError::Unsupported("MTP missing embed_tokens".into()))?;
        let head_norm = if g.tensor(&p("nextn.shared_head_norm.weight")).is_some() {
            f32v(&g, &p("nextn.shared_head_norm.weight"))?
        } else {
            f32v(&g, &cfg.output_norm_name)?
        };
        let head_w = g
            .tensor(&p("nextn.shared_head_head.weight"))
            .or_else(|| g.tensor("output.weight"))
            .cloned()
            .unwrap_or_else(|| embd.clone());

        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        Self::check_shapes(&g, &cfg)?;
        let moe = if cfg.moe.is_some() {
            Some(HeadMoe {
                router: req(&g, &p("ffn_gate_inp.weight"))?,
                shexp: [
                    req(&g, &p("ffn_gate_shexp.weight"))?,
                    req(&g, &p("ffn_up_shexp.weight"))?,
                    req(&g, &p("ffn_down_shexp.weight"))?,
                ],
                shexp_gate: req(&g, &p("ffn_gate_inp_shexp.weight"))?,
            })
        } else {
            None
        };
        let ffn = |s: &str| req(&g, &p(&format!("ffn_{s}{}.weight", if moe.is_some() { "_exps" } else { "" })));
        let min_prob = match &moe {
            Some(_) => std::env::var("OCAK_MTP_MIN_PROB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(MOE_MIN_PROB),
            None => 0.0,
        };
        Ok(Some(Self {
            eh_proj: req(&g, &p("nextn.eh_proj.weight"))?,
            enorm: f32v(&g, &p("nextn.enorm.weight"))?,
            hnorm: f32v(&g, &p("nextn.hnorm.weight"))?,
            attn_norm: f32v(&g, &p("attn_norm.weight"))?,
            post_attn_norm: f32v(&g, &p("post_attention_norm.weight"))?,
            wq: req(&g, &p("attn_q.weight"))?,
            wk: req(&g, &p("attn_k.weight"))?,
            wv: req(&g, &p("attn_v.weight"))?,
            wo: req(&g, &p("attn_output.weight"))?,
            q_norm: f32v(&g, &p("attn_q_norm.weight"))?,
            k_norm: f32v(&g, &p("attn_k_norm.weight"))?,
            ffn_gate: ffn("gate")?,
            ffn_up: ffn("up")?,
            ffn_down: ffn("down")?,
            moe,
            min_prob,
            prob: 1.0,
            head_norm,
            head_w,
            embd,
            kv: vec![0f32; 2 * max_ctx * kv_dim],
            tok_e_scratch: vec![0f32; cfg.n_embd],
            max_ctx,
            cfg,
            g,
            #[cfg(feature = "vulkan")]
            gpu: None,
            #[cfg(feature = "vulkan")]
            window: Default::default(),
            #[cfg(feature = "hip")]
            hip: None,
        }))
    }

    /// The kernels trust these sizes.
    fn check_shapes(g: &GgufFile, c: &ModelConfig) -> Result<(), EngineError> {
        let (ne, qd, kv_dim) = (c.n_embd, c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let mut want = vec![
            ("nextn.eh_proj", vec![2 * ne, ne]),
            ("nextn.enorm", vec![ne]),
            ("nextn.hnorm", vec![ne]),
            ("attn_norm", vec![ne]),
            ("post_attention_norm", vec![ne]),
            ("attn_q", vec![ne, 2 * qd]),
            ("attn_k", vec![ne, kv_dim]),
            ("attn_v", vec![ne, kv_dim]),
            ("attn_output", vec![qd, ne]),
            ("attn_q_norm", vec![c.head_dim]),
            ("attn_k_norm", vec![c.head_dim]),
        ];
        match c.moe {
            Some(m) => want.extend([
                ("ffn_gate_inp", vec![ne, m.n_expert]),
                ("ffn_gate_exps", vec![ne, m.n_ff_exp, m.n_expert]),
                ("ffn_up_exps", vec![ne, m.n_ff_exp, m.n_expert]),
                ("ffn_down_exps", vec![m.n_ff_exp, ne, m.n_expert]),
                ("ffn_gate_shexp", vec![ne, m.n_ff_shexp]),
                ("ffn_up_shexp", vec![ne, m.n_ff_shexp]),
                ("ffn_down_shexp", vec![m.n_ff_shexp, ne]),
                ("ffn_gate_inp_shexp", vec![ne]),
            ]),
            None => want.extend([
                ("ffn_gate", vec![ne, c.n_ff]),
                ("ffn_up", vec![ne, c.n_ff]),
                ("ffn_down", vec![c.n_ff, ne]),
            ]),
        }
        for (name, dims) in want {
            let ti = req(g, &format!("blk.{}.{name}.weight", c.n_layer))?;
            let same = (0..ti.ne.len()).all(|i| ti.ne[i].max(1) == dims.get(i).map_or(1, |&d| d as u64));
            if !same {
                return Err(EngineError::Unsupported(format!("{} is {:?}, not {dims:?}", ti.name, ti.ne)));
            }
        }
        Ok(())
    }

    /// Whether the head is a mixture of experts (Vulkan only).
    pub fn is_moe(&self) -> bool {
        self.moe.is_some()
    }

    /// Whether a step's drafts, likely enough up to `so_far`, still are with the last one; updates `so_far`.
    pub fn sure(&self, so_far: &mut f32) -> bool {
        *so_far *= self.prob;
        self.min_prob <= 0.0 || *so_far >= self.min_prob
    }

    /// Attaches a shared Vulkan context + `lm_head` weight so MTP drafting runs in 1 GPU submit (~3-5 ms).
    /// `host_experts`: the model keeps experts in host memory, so a mixture-of-experts head does too.
    #[cfg(feature = "vulkan")]
    pub fn attach_gpu(
        &mut self,
        ctx: Arc<VkContext>,
        head_buf: Arc<Buffer>,
        head_ty: WType,
        head_k: u32,
        head_m: u32,
        host_experts: bool,
    ) -> Result<(), EngineError> {
        let up_mat = |ti: &TensorInfo| -> Result<MtpGpuMat, EngineError> {
            let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Backend(e.to_string()))?;
            let raw = self.g.tensor_data(ti);
            let buf = if let Ok(b) = ctx.create_device_buffer(raw.len() as u64) {
                ctx.upload(&b, 0, raw).map_err(|e| EngineError::Backend(e.to_string()))?;
                b
            } else {
                ctx.create_gtt_buffer_from_slice(raw)
                    .map_err(|e| EngineError::Backend(e.to_string()))?
            };
            Ok(MtpGpuMat {
                buf,
                ty,
                k: ti.n_cols() as u32,
                m: ti.n_rows() as u32,
            })
        };
        let up_f32 = |v: &[f32]| -> Result<Buffer, EngineError> {
            let bytes = bytemuck::cast_slice(v);
            let b = ctx
                .create_device_buffer(bytes.len() as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            ctx.upload(&b, 0, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
            Ok(b)
        };
        let mk = |elems: usize| -> Result<Buffer, EngineError> {
            ctx.create_device_buffer((elems.max(4) * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        let c = &self.cfg;
        let qd = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        let n_pages = self.max_ctx.div_ceil(16) + 1;
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let pt_buf = ctx
            .create_device_buffer((pt.len() * 4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        // Vulkan MTP shares the Q8 kv_write / attention pipelines with VkExec.
        let kv = mk(n_pages * ocak_vk::kv_page_words(c.n_head_kv, c.head_dim))?;
        let head_hadamard = if let Some(h) = &c.hadamard {
            if h.needs_forward(&self.head_w.name) {
                let signs = match h.signs.get(&(head_k as usize)) {
                    Some(v) => Some(up_f32(v)?),
                    None => None,
                };
                Some((signs, mk(head_k as usize)?, h.block_size as u32))
            } else {
                None
            }
        } else {
            None
        };

        let n_ff = c.moe.map_or(c.n_ff, |m| m.scratch_ff(c.n_ff));
        let (ffn, moe) = match (&self.moe, c.moe) {
            (Some(h), Some(m)) => {
                let tis = [&self.ffn_gate, &self.ffn_up, &self.ffn_down];
                let bytes: u64 = tis.iter().map(|t| t.n_bytes).sum();
                let gtt = host_experts || !crate::qwen4_vk::vram_fits(&ctx, bytes);
                if gtt && crate::gpu_mem::free_host_visible(&ctx) < bytes + crate::expert_cache::HEAD_HOST_MARGIN {
                    return Err(EngineError::Backend("not enough host memory".into()));
                }
                let mut slices = [0u64; 3];
                let mut mats = Vec::with_capacity(3);
                for (ti, slice) in tis.into_iter().zip(&mut slices) {
                    let raw = self.g.tensor_data(ti);
                    *slice = raw.len() as u64 / ti.ne[2].max(1);
                    let buf = if gtt {
                        ctx.create_gtt_buffer_from_slice(raw)
                    } else {
                        ctx.create_device_buffer_from_slice(raw)
                    };
                    mats.push(MtpGpuMat {
                        buf: buf.map_err(|e| EngineError::Backend(e.to_string()))?,
                        ty: WType::from_ggml(ti.ty).map_err(|e| EngineError::Backend(e.to_string()))?,
                        k: ti.ne[0] as u32,
                        m: ti.ne[1] as u32,
                    });
                }
                let slots = HEAD_CACHE_SLOTS.min(m.n_expert);
                let cached = gtt
                    && !crate::gpu_mem::is_uma(&ctx)
                    && m.n_used <= crate::expert_cache::MAX_IDS.min(slots)
                    && crate::qwen4_vk::vram_fits(&ctx, slices.iter().sum::<u64>() * slots as u64);
                let moe = MtpGpuMoe {
                    cfg: m,
                    router: up_mat(&h.router)?,
                    shexp: [up_mat(&h.shexp[0])?, up_mat(&h.shexp[1])?, up_mat(&h.shexp[2])?],
                    shexp_gate: up_mat(&h.shexp_gate)?,
                    slices,
                    cache: if cached {
                        ExpertCache::new(&ctx, &slices, m.n_expert, slots)
                    } else {
                        None
                    },
                    router_logits: mk(m.n_expert)?,
                    top_ids: mk(m.n_used)?,
                    top_w: mk(m.n_used)?,
                    slot_ids: mk(crate::expert_cache::MAX_IDS)?,
                    misses: mk(1 + 2 * crate::expert_cache::MAX_IDS)?,
                    outs: mk(m.n_used * c.n_embd)?,
                };
                (mats, Some(moe))
            }
            _ => (vec![up_mat(&self.ffn_gate)?, up_mat(&self.ffn_up)?, up_mat(&self.ffn_down)?], None),
        };
        let Ok([ffn_gate, ffn_up, ffn_down]) = <[MtpGpuMat; 3]>::try_from(ffn) else {
            return Err(EngineError::Backend("MTP FFN".into()));
        };

        self.gpu = Some(MtpGpu {
            eh_proj: up_mat(&self.eh_proj)?,
            wq: up_mat(&self.wq)?,
            wk: up_mat(&self.wk)?,
            wv: up_mat(&self.wv)?,
            wo: up_mat(&self.wo)?,
            ffn_gate,
            ffn_up,
            ffn_down,
            enorm: up_f32(&self.enorm)?,
            hnorm: up_f32(&self.hnorm)?,
            attn_norm: up_f32(&self.attn_norm)?,
            post_attn_norm: up_f32(&self.post_attn_norm)?,
            q_norm: up_f32(&self.q_norm)?,
            k_norm: up_f32(&self.k_norm)?,
            head_norm: up_f32(&self.head_norm)?,
            kv,
            pt_buf,
            tok_e: mk(c.n_embd)?,
            h_in: mk(c.n_embd)?,
            concat: mk(2 * c.n_embd)?,
            x: mk(c.n_embd)?,
            xn: mk(c.n_embd)?,
            qg: mk(2 * qd)?,
            q: mk(qd)?,
            q_gate: mk(qd)?,
            k: mk(kv_dim)?,
            v: mk(kv_dim)?,
            attn: mk(qd)?,
            o: mk(c.n_embd)?,
            gf: mk(n_ff)?,
            uf: mk(n_ff)?,
            af: mk(n_ff)?,
            h_out: mk(c.n_embd)?,
            logits: mk(c.n_vocab)?,
            argmax_out: mk(4)?,
            moe,
            head_hadamard,
            warm: None,
            seqs: Default::default(),
            ctx,
            head_buf,
            head_ty,
            head_k,
            head_m,
        });
        // The second part of the window starts inside the matrix: the fast kernels want a multiple of 4 bytes.
        if head_ty.row_bytes(head_k).is_multiple_of(4) {
            self.window = crate::draft_window::DraftWindow::new(self.g.strings("tokenizer.ggml.tokens"));
        }
        // The drafter now runs on the GPU with its own KV cache: drop the host one (2 * max_ctx
        // rows, ~512 MB at long context) so it is neither kept nor zeroed on every reset().
        self.kv = Vec::new();
        Ok(())
    }

    /// Device bytes `attach_hip` allocates (weights, KV, scratch), used to check it fits in VRAM.
    #[cfg(feature = "hip")]
    pub fn hip_bytes(&self) -> u64 {
        let w: usize = [
            &self.eh_proj,
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
        .iter()
        .map(|t| self.g.tensor_data(t).len())
        .sum();
        let c = &self.cfg;
        let kv = (self.max_ctx.div_ceil(16) + 1) * 2 * 16 * c.n_head_kv * c.head_dim * 2;
        // Activation scratch, logits, norms, and argmax buffers are ~3-6 MiB total.
        (w + kv) as u64 + 8 * 1024 * 1024
    }

    /// Attaches a shared HIP context + compiled kernels + `lm_head` weight so MTP drafting runs on HIP.
    #[cfg(feature = "hip")]
    pub fn attach_hip(&mut self, mut shared: HipMtpShared) -> Result<(), EngineError> {
        if self.is_moe() {
            return Err(EngineError::Unsupported("a mixture-of-experts head needs Vulkan".into()));
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let up_mat = |ti: &TensorInfo| -> Result<MtpHipMat, EngineError> {
            let ty = crate::hip_exec::hip_wtype(ti.ty)?;
            let buf = shared.ctx.buffer_from_slice(self.g.tensor_data(ti)).map_err(map_e)?;
            Ok(MtpHipMat {
                buf,
                ty,
                k: ti.n_cols() as u32,
                m: ti.n_rows() as u32,
            })
        };
        let up_f32 = |v: &[f32]| -> Result<HipBuffer, EngineError> { shared.ctx.buffer_from_slice(v).map_err(map_e) };
        let mk = |elems: usize| -> Result<HipBuffer, EngineError> { shared.ctx.alloc_buffer(elems.max(4) * 4).map_err(map_e) };
        let eh_proj = up_mat(&self.eh_proj)?;
        let wq = up_mat(&self.wq)?;
        let wk = up_mat(&self.wk)?;
        let wv = up_mat(&self.wv)?;
        let wo = up_mat(&self.wo)?;
        let ffn_gate = up_mat(&self.ffn_gate)?;
        let ffn_up = up_mat(&self.ffn_up)?;
        let ffn_down = up_mat(&self.ffn_down)?;
        let need_iq = eh_proj.ty.is_iq()
            || wq.ty.is_iq()
            || wk.ty.is_iq()
            || wv.ty.is_iq()
            || wo.ty.is_iq()
            || ffn_gate.ty.is_iq()
            || ffn_up.ty.is_iq()
            || ffn_down.ty.is_iq()
            || shared.head_ty.is_iq();
        if need_iq && shared.iq_kernels.is_none() {
            let tbl = Arc::new(
                shared
                    .ctx
                    .buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table())
                    .map_err(map_e)?,
            );
            let iqk = Arc::new(HipIqKernels::compile(&shared.ctx).map_err(map_e)?);
            shared.iq_tbl = Some(tbl);
            shared.iq_kernels = Some(iqk);
        }

        let c = &self.cfg;
        let qd = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        let n_pages = self.max_ctx.div_ceil(16) + 1;
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let pt_buf = shared.ctx.buffer_from_slice(&pt).map_err(map_e)?;
        let kv = shared.ctx.alloc_buffer(n_pages * 2 * 16 * kv_dim * 2).map_err(map_e)?;
        let max_k = (2 * c.n_embd).max(c.n_ff).max(qd);
        let xq = shared.ctx.alloc_buffer(max_k).map_err(map_e)?;
        let xsc = shared.ctx.alloc_buffer((max_k / 32).max(1) * 16).map_err(map_e)?;
        let stream = shared.ctx.create_stream().map_err(map_e)?;

        self.hip = Some(MtpHip {
            enorm: up_f32(&self.enorm)?,
            hnorm: up_f32(&self.hnorm)?,
            attn_norm: up_f32(&self.attn_norm)?,
            post_attn_norm: up_f32(&self.post_attn_norm)?,
            q_norm: up_f32(&self.q_norm)?,
            k_norm: up_f32(&self.k_norm)?,
            head_norm: up_f32(&self.head_norm)?,
            eh_proj,
            wq,
            wk,
            wv,
            wo,
            ffn_gate,
            ffn_up,
            ffn_down,
            kv,
            pt_buf,
            tok_e: mk(c.n_embd)?,
            h_in: mk(c.n_embd)?,
            concat: mk(2 * c.n_embd)?,
            x: mk(c.n_embd)?,
            xn: mk(c.n_embd)?,
            qg: mk(2 * qd)?,
            q: mk(qd)?,
            q_gate: mk(qd)?,
            k: mk(kv_dim)?,
            v: mk(kv_dim)?,
            attn: mk(qd)?,
            o: mk(c.n_embd)?,
            gf: mk(c.n_ff)?,
            uf: mk(c.n_ff)?,
            af: mk(c.n_ff)?,
            h_out: mk(c.n_embd)?,
            logits: mk(c.n_vocab)?,
            argmax_pv: mk(256)?,
            argmax_pi: mk(256)?,
            argmax_out: mk(1)?,
            xq,
            xsc,
            step_meta: shared.ctx.alloc_buffer(12).map_err(map_e)?,
            graph_draft: None,
            graph_draft_chain: None,
            stream,
            shared,
        });
        self.kv = Vec::new();
        Ok(())
    }

    pub fn has_gpu(&self) -> bool {
        #[cfg(feature = "vulkan")]
        if self.gpu.is_some() {
            return true;
        }
        #[cfg(feature = "hip")]
        if self.hip.is_some() {
            return true;
        }
        false
    }

    /// Whether slots can draft, each with a cache of its own (`open_seq`): on Vulkan only.
    pub fn has_seqs(&self) -> bool {
        #[cfg(feature = "vulkan")]
        return self.gpu.is_some();
        #[cfg(not(feature = "vulkan"))]
        false
    }

    /// Positions of a slot's own cache. A longer reply starts over at 0, without its earlier rows.
    pub fn seq_len(&self) -> usize {
        self.max_ctx.min(4096)
    }

    /// Gives slot `id` a cache of its own, with the first `n` rows of the single-request one. False without a GPU cache or
    /// memory for it.
    #[cfg(feature = "vulkan")]
    pub fn open_seq(&mut self, id: usize, n: usize) -> bool {
        let page = ocak_vk::kv_page_words(self.cfg.n_head_kv, self.cfg.head_dim) as u64 * 4;
        let pages = self.seq_len().div_ceil(16) as u64 + 1;
        let Some(gp) = self.gpu.as_mut() else { return false };
        if !gp.seqs.contains_key(&id) {
            if !crate::qwen4_vk::vram_fits(&gp.ctx, pages * page) {
                return false;
            }
            let Ok(b) = gp.ctx.create_device_buffer(pages * page) else {
                return false;
            };
            gp.seqs.insert(id, b);
        }
        let bytes = (n.div_ceil(16) as u64).min(pages) * page;
        let Ok(mut rec) = gp.ctx.try_begin() else { return false };
        rec.copy_buf_region(&gp.kv, 0, &gp.seqs[&id], 0, bytes);
        rec.finish_and_wait().is_ok()
    }

    /// Exchanges the cache in use with that of slot `id`; a second call undoes it.
    #[cfg(feature = "vulkan")]
    pub fn swap_seq(&mut self, id: usize) {
        if let Some(gp) = self.gpu.as_mut() {
            if let Some(b) = gp.seqs.get_mut(&id) {
                std::mem::swap(b, &mut gp.kv);
            }
        }
    }

    /// Ends slot `id`; with `keep`, its first rows become those of the single-request cache.
    #[cfg(feature = "vulkan")]
    pub fn close_seq(&mut self, id: usize, keep: Option<usize>) {
        let page = ocak_vk::kv_page_words(self.cfg.n_head_kv, self.cfg.head_dim) as u64 * 4;
        let Some(gp) = self.gpu.as_mut() else { return };
        let Some(b) = gp.seqs.remove(&id) else { return };
        if let (Some(n), Ok(mut rec)) = (keep, gp.ctx.try_begin()) {
            rec.copy_buf_region(&b, 0, &gp.kv, 0, (n.div_ceil(16) as u64 * page).min(b.size()));
            let _ = rec.finish_and_wait();
        }
    }

    pub fn reset(&mut self) {
        self.kv.fill(0.0);
        #[cfg(feature = "vulkan")]
        self.window.reset();
        #[cfg(feature = "vulkan")]
        if let Some(gp) = &self.gpu {
            let _ = gp.ctx.zero_buffer(&gp.kv);
        }
        #[cfg(feature = "hip")]
        if let Some(hp) = &self.hip {
            let _ = hp.kv.zero();
        }
    }

    fn mv(&self, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
        gemv(ti.ty, self.g.tensor_data(ti), x, y, ti.n_cols(), ti.n_rows());
    }

    /// `o += w * down(swiglu(gate(x), up(x)))` with matrix `e` of each stacked tensor.
    fn add_glu(&self, [gate, up, down]: [&TensorInfo; 3], e: usize, w: f32, x: &[f32], o: &mut [f32]) {
        let n_ff = gate.ne[1] as usize;
        let mv = |t: &TensorInfo, x: &[f32], y: &mut [f32]| {
            let bytes = t.row_bytes() * y.len();
            gemv(t.ty, &self.g.tensor_data(t)[e * bytes..(e + 1) * bytes], x, y, x.len(), y.len());
        };
        let (mut g, mut u, mut a, mut y) = (vec![0f32; n_ff], vec![0f32; n_ff], vec![0f32; n_ff], vec![0f32; o.len()]);
        mv(gate, x, &mut g);
        mv(up, x, &mut u);
        ops::swiglu(&g, &u, &mut a);
        mv(down, &a, &mut y);
        o.iter_mut().zip(&y).for_each(|(o, y)| *o += w * y);
    }

    fn lookup_embd_into(&self, token: u32, dst: &mut [f32]) {
        let ne = self.cfg.n_embd;
        let rb = self.embd.row_bytes();
        let r = token as usize;
        if r >= self.embd.n_rows() {
            dst.fill(0.0); // out-of-vocabulary id: a neutral embedding rather than a slice panic
            return;
        }
        dequantize_row(self.embd.ty, &self.g.tensor_data(&self.embd)[r * rb..(r + 1) * rb], dst, ne);
        if let Some(h) = &self.cfg.hadamard {
            if h.needs_inverse(&self.embd.name) {
                let signs = h.signs.get(&ne).map(|v| v.as_slice());
                ops::hadamard_inverse(dst, signs, h.block_size);
            }
        }
    }

    fn lookup_embd_scratch(&mut self, token: u32) {
        let ne = self.cfg.n_embd;
        let rb = self.embd.row_bytes();
        let r = token as usize;
        if r >= self.embd.n_rows() {
            self.tok_e_scratch.fill(0.0);
            return;
        }
        dequantize_row(
            self.embd.ty,
            &self.g.tensor_data(&self.embd)[r * rb..(r + 1) * rb],
            &mut self.tok_e_scratch,
            ne,
        );
        if let Some(h) = &self.cfg.hadamard {
            if h.needs_inverse(&self.embd.name) {
                let signs = h.signs.get(&ne).map(|v| v.as_slice());
                ops::hadamard_inverse(&mut self.tok_e_scratch, signs, h.block_size);
            }
        }
    }

    /// Populates the MTP drafter's KV cache at `pos` from `(h_main, token)` during prompt warmup.
    /// Skips attention, FFN, and lm_head (only computes `eh_proj -> wk/wv -> k_norm -> rope -> kv_write`).
    pub fn warmup_kv(&mut self, h_main: &[f32], token: u32, pos: usize) -> Result<(), EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Context("MTP pos >= max_ctx".into()));
        }
        self.lookup_embd_scratch(token);
        let c = &self.cfg;
        let (ne, nh, nkv, hd) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim);
        #[cfg(not(feature = "vulkan"))]
        let _ = nh; // only the Vulkan path ropes q
        let kv_dim = nkv * hd;
        let tok_e = &self.tok_e_scratch;

        #[cfg(feature = "vulkan")]
        if let Some(gp) = &self.gpu {
            let mut rec = gp.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_defer_barriers(true);
            rec.update(&gp.tok_e, 0, bytemuck::cast_slice(tok_e));
            rec.update(&gp.h_in, 0, bytemuck::cast_slice(h_main));
            rec.rms_norm(&gp.tok_e, 0, &gp.enorm, 0, &gp.concat, 0, ne as u32, c.eps);
            rec.rms_norm(&gp.h_in, 0, &gp.hnorm, 0, &gp.concat, ne as u64, ne as u32, c.eps);
            rec.barrier();
            rec.qmv(
                gp.eh_proj.ty,
                &gp.eh_proj.buf,
                0,
                &gp.concat,
                0,
                &gp.x,
                0,
                gp.eh_proj.k,
                gp.eh_proj.m,
            );
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.attn_norm, 0, &gp.xn, 0, ne as u32, c.eps);
            rec.barrier();
            rec.qmv(gp.wk.ty, &gp.wk.buf, 0, &gp.xn, 0, &gp.k, 0, gp.wk.k, gp.wk.m);
            rec.qmv(gp.wv.ty, &gp.wv.buf, 0, &gp.xn, 0, &gp.v, 0, gp.wv.k, gp.wv.m);
            rec.barrier();
            rec.rms_norm_heads(&gp.k, 0, &gp.k_norm, nkv as u32, hd as u32, c.eps);
            rec.barrier();
            rec.rope(
                &gp.q,
                0,
                &gp.k,
                0,
                nh as u32,
                nkv as u32,
                hd as u32,
                c.n_rot as u32,
                pos as u32,
                c.rope_base,
                1,
            );
            rec.barrier();
            rec.kv_write(
                &gp.k,
                0,
                &gp.v,
                0,
                &gp.kv,
                0,
                &gp.pt_buf,
                0,
                pos as u32,
                kv_dim as u32,
                c.head_dim as u32,
            );
            rec.barrier();
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            return Ok(());
        }

        #[cfg(feature = "hip")]
        if let Some(hp) = &self.hip {
            let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
            let s = &hp.stream;
            hp.tok_e.upload(bytemuck::cast_slice(tok_e)).map_err(map_e)?;
            hp.h_in.upload(bytemuck::cast_slice(h_main)).map_err(map_e)?;
            hp.shared
                .kernels
                .rms_norm_at(s, &hp.tok_e, 0, &hp.enorm, &hp.concat, 0, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            hp.shared
                .kernels
                .rms_norm_at(s, &hp.h_in, 0, &hp.hnorm, &hp.concat, ne * 4, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            hp.qmv(&hp.eh_proj, &hp.concat, &hp.x, true)?;
            hp.shared
                .kernels
                .rms_norm(s, &hp.x, &hp.attn_norm, &hp.xn, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            hp.qmv(&hp.wk, &hp.xn, &hp.k, true)?;
            hp.qmv(&hp.wv, &hp.xn, &hp.v, false)?;
            hp.shared
                .ops
                .rms_norm_heads(s, &hp.k, &hp.k_norm, hd as u32, nkv as u32, c.eps)
                .map_err(map_e)?;
            hp.shared
                .ops
                .rope(s, &hp.k, nkv as u32, hd as u32, c.n_rot as u32, pos as u32, c.rope_base, 1, 1)
                .map_err(map_e)?;
            hp.shared
                .ops
                .kv_write(s, &hp.k, &hp.v, &hp.kv, 0, &hp.pt_buf, pos as u32, kv_dim as u32, 1, 0)
                .map_err(map_e)?;
            s.synchronize().map_err(map_e)?;
            return Ok(());
        }

        let mut e_norm = vec![0f32; ne];
        let mut h_norm = vec![0f32; ne];
        ops::rms_norm(tok_e, &self.enorm, &mut e_norm, c.eps);
        ops::rms_norm(h_main, &self.hnorm, &mut h_norm, c.eps);
        let mut concat = Vec::with_capacity(2 * ne);
        concat.extend_from_slice(&e_norm);
        concat.extend_from_slice(&h_norm);
        let mut x = vec![0f32; ne];
        self.mv(&self.eh_proj, &concat, &mut x);
        let mut xn = vec![0f32; ne];
        ops::rms_norm(&x, &self.attn_norm, &mut xn, c.eps);
        let mut k = vec![0f32; kv_dim];
        let mut v = vec![0f32; kv_dim];
        self.mv(&self.wk, &xn, &mut k);
        self.mv(&self.wv, &xn, &mut v);
        ops::rms_norm_heads(&mut k, &self.k_norm, nkv, hd, c.eps);
        ops::rope(&mut k, nkv, hd, c.n_rot, pos, c.rope_base, 1);
        let k_base = pos * kv_dim;
        let v_base = self.max_ctx * kv_dim + pos * kv_dim;
        self.kv[k_base..k_base + kv_dim].copy_from_slice(&k);
        self.kv[v_base..v_base + kv_dim].copy_from_slice(&v);
        Ok(())
    }

    /// Batched `warmup_kv` for consecutive positions pos0.. (one upload pair and one submit per
    /// WARM_ROWS rows instead of two uploads and a submit per token). Values can differ from
    /// the single-token path in the last bits (batched kernels); they only steer drafts, which
    /// verification checks, so output is unaffected. Returns the number of rows written.
    pub fn warmup_kv_batch(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let n_all = hs.len().min(tokens.len()).min(self.max_ctx.saturating_sub(pos0));
        #[cfg(feature = "vulkan")]
        if self.gpu.is_some() {
            let c = self.cfg.clone();
            let (ne, nkv, hd) = (c.n_embd, c.n_head_kv, c.head_dim);
            let kv_dim = nkv * hd;
            let mut done = 0usize;
            while done < n_all {
                let n = (n_all - done).min(WARM_ROWS);
                let mut tok_e = vec![0f32; n * ne];
                let mut hcat = vec![0f32; n * ne];
                for r in 0..n {
                    self.lookup_embd_into(tokens[done + r], &mut tok_e[r * ne..(r + 1) * ne]);
                    hcat[r * ne..(r + 1) * ne].copy_from_slice(&hs[done + r]);
                }
                let Some(gp) = self.gpu.as_mut() else { break };
                if gp.warm.is_none() {
                    let mk = |elems: usize| {
                        gp.ctx
                            .create_device_buffer((elems * 4) as u64)
                            .map_err(|e| EngineError::Backend(e.to_string()))
                    };
                    gp.warm = Some(WarmBufs {
                        tok_e: mk(WARM_ROWS * ne)?,
                        h: mk(WARM_ROWS * ne)?,
                        concat: mk(WARM_ROWS * 2 * ne)?,
                        x: mk(WARM_ROWS * ne)?,
                        xn: mk(WARM_ROWS * ne)?,
                        k: mk(WARM_ROWS * kv_dim)?,
                        v: mk(WARM_ROWS * kv_dim)?,
                    });
                }
                let Some(gp) = self.gpu.as_ref() else { break };
                let Some(wb) = gp.warm.as_ref() else { break };
                gp.ctx
                    .upload(&wb.tok_e, 0, bytemuck::cast_slice(&tok_e))
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                gp.ctx
                    .upload(&wb.h, 0, bytemuck::cast_slice(&hcat))
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                let (ne32, nb) = (ne as u32, n as u32);
                let pos = (pos0 + done) as u32;
                let mut rec = gp.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.set_defer_barriers(true);
                rec.rms_norm_batch_io(&wb.tok_e, 0, ne32, &gp.enorm, 0, &wb.concat, 0, 2 * ne32, ne32, c.eps, nb);
                rec.rms_norm_batch_io(&wb.h, 0, ne32, &gp.hnorm, 0, &wb.concat, ne as u64, 2 * ne32, ne32, c.eps, nb);
                rec.barrier();
                rec.qmm(
                    gp.eh_proj.ty,
                    &gp.eh_proj.buf,
                    0,
                    &wb.concat,
                    0,
                    &wb.x,
                    0,
                    gp.eh_proj.k,
                    gp.eh_proj.m,
                    nb,
                );
                rec.barrier();
                rec.rms_norm_batch(&wb.x, 0, &gp.attn_norm, 0, &wb.xn, 0, ne32, c.eps, nb);
                rec.barrier();
                rec.qmm(gp.wk.ty, &gp.wk.buf, 0, &wb.xn, 0, &wb.k, 0, gp.wk.k, gp.wk.m, nb);
                rec.qmm(gp.wv.ty, &gp.wv.buf, 0, &wb.xn, 0, &wb.v, 0, gp.wv.k, gp.wv.m, nb);
                rec.barrier();
                rec.rms_norm_heads_batch(&wb.k, 0, &gp.k_norm, nkv as u32, hd as u32, c.eps, nb);
                rec.barrier();
                // K only (no query heads): the q binding is unused.
                rec.rope_ext_batch(
                    &wb.k,
                    0,
                    &wb.k,
                    0,
                    &wb.k,
                    false,
                    0,
                    nkv as u32,
                    hd as u32,
                    c.n_rot as u32,
                    pos,
                    c.rope_base,
                    1,
                    nb,
                );
                rec.barrier();
                rec.kv_write_batch(
                    &wb.k,
                    0,
                    &wb.v,
                    0,
                    &gp.kv,
                    0,
                    &gp.pt_buf,
                    0,
                    pos,
                    kv_dim as u32,
                    c.head_dim as u32,
                    nb,
                );
                rec.barrier();
                rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
                done += n;
            }
            return Ok(n_all);
        }
        #[cfg(feature = "hip")]
        if let Some(hp) = self.hip.as_ref().filter(|_| n_all > 1) {
            const HIP_WARM_ROWS: usize = 64;
            let c = self.cfg.clone();
            let (ne, nkv, hd) = (c.n_embd, c.n_head_kv, c.head_dim);
            let kv_dim = nkv * hd;
            let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
            let max_n = n_all.min(HIP_WARM_ROWS);
            let mk = |elems: usize| hp.shared.ctx.alloc_buffer(elems * 4).map_err(map_e);
            let w_tok = mk(max_n * ne)?;
            let w_h = mk(max_n * ne)?;
            let w_cat = mk(max_n * 2 * ne)?;
            let w_x = mk(max_n * ne)?;
            let w_xn = mk(max_n * ne)?;
            let w_k = mk(max_n * kv_dim)?;
            let w_v = mk(max_n * kv_dim)?;
            let max_k = (2 * ne).max(kv_dim);
            let w_xq = hp.shared.ctx.alloc_buffer(max_n * max_k).map_err(map_e)?;
            let w_xsc = hp.shared.ctx.alloc_buffer((max_n * max_k / 32) * 16).map_err(map_e)?;
            let s = &hp.stream;

            let qmm_mat = |mat: &MtpHipMat, x_f32: &HipBuffer, y: &HipBuffer, batch: u32, quantize: bool| -> Result<(), EngineError> {
                if quantize && mat.ty.uses_q8_act() {
                    hp.shared
                        .kernels
                        .quant_q8(s, x_f32, &w_xq, &w_xsc, (batch * mat.k) / 32)
                        .map_err(map_e)?;
                }
                if mat.ty.is_iq() {
                    hp.shared
                        .iq_kernels
                        .as_ref()
                        .unwrap()
                        .qmm_with_split(
                            mat.ty,
                            s,
                            &mat.buf,
                            &w_xq,
                            &w_xsc,
                            y,
                            hp.shared.iq_tbl.as_ref().unwrap(),
                            None,
                            mat.k,
                            mat.m,
                            batch,
                        )
                        .map_err(map_e)
                } else {
                    hp.shared
                        .kernels
                        .qmm(mat.ty, s, &mat.buf, x_f32, &w_xq, &w_xsc, y, mat.k, mat.m, batch)
                        .map_err(map_e)
                }
            };

            let mut done = 0usize;
            while done < n_all {
                let n = (n_all - done).min(HIP_WARM_ROWS);
                let mut tok_e = vec![0f32; n * ne];
                let mut hcat = vec![0f32; n * ne];
                for r in 0..n {
                    self.lookup_embd_into(tokens[done + r], &mut tok_e[r * ne..(r + 1) * ne]);
                    hcat[r * ne..(r + 1) * ne].copy_from_slice(&hs[done + r]);
                }
                w_tok.upload_at(0, bytemuck::cast_slice(&tok_e)).map_err(map_e)?;
                w_h.upload_at(0, bytemuck::cast_slice(&hcat)).map_err(map_e)?;
                let (ne32, nb) = (ne as u32, n as u32);
                let pos = (pos0 + done) as u32;
                for r in 0..n {
                    hp.shared
                        .kernels
                        .rms_norm_at(s, &w_tok, r * ne * 4, &hp.enorm, &w_cat, r * 2 * ne * 4, ne32, 1, c.eps)
                        .map_err(map_e)?;
                    hp.shared
                        .kernels
                        .rms_norm_at(s, &w_h, r * ne * 4, &hp.hnorm, &w_cat, (r * 2 + 1) * ne * 4, ne32, 1, c.eps)
                        .map_err(map_e)?;
                }
                qmm_mat(&hp.eh_proj, &w_cat, &w_x, nb, true)?;
                hp.shared
                    .kernels
                    .rms_norm(s, &w_x, &hp.attn_norm, &w_xn, ne32, nb, c.eps)
                    .map_err(map_e)?;
                if hp.wk.ty.uses_q8_act() || hp.wv.ty.uses_q8_act() {
                    hp.shared
                        .kernels
                        .quant_q8(s, &w_xn, &w_xq, &w_xsc, (nb * ne32) / 32)
                        .map_err(map_e)?;
                }
                qmm_mat(&hp.wk, &w_xn, &w_k, nb, false)?;
                qmm_mat(&hp.wv, &w_xn, &w_v, nb, false)?;
                hp.shared
                    .ops
                    .rms_norm_heads(s, &w_k, &hp.k_norm, hd as u32, nb * nkv as u32, c.eps)
                    .map_err(map_e)?;
                hp.shared
                    .ops
                    .rope(s, &w_k, nkv as u32, hd as u32, c.n_rot as u32, pos, c.rope_base, 1, nb)
                    .map_err(map_e)?;
                hp.shared
                    .ops
                    .kv_write(s, &w_k, &w_v, &hp.kv, 0, &hp.pt_buf, pos, kv_dim as u32, nb, 0)
                    .map_err(map_e)?;
                s.synchronize().map_err(map_e)?;
                done += n;
            }
            return Ok(n_all);
        }
        for i in 0..n_all {
            self.warmup_kv(&hs[i], tokens[i], pos0 + i)?;
        }
        Ok(n_all)
    }

    /// Fast greedy draft token using on-device GPU argmax (downloads 4 bytes instead of full vocab logits).
    pub fn draft_token(&mut self, h_main: &[f32], token: u32, pos: usize) -> Result<u32, EngineError> {
        self.draft_token_impl(Some(h_main), token, pos)
    }

    /// Chained draft: like `draft_token`, but the hidden input is the drafter's own output from
    /// the previous draft (kept on the GPU), predicting one more token ahead.
    pub fn draft_token_chain(&mut self, token: u32, pos: usize) -> Result<u32, EngineError> {
        self.draft_token_impl(None, token, pos)
    }

    fn draft_token_impl(&mut self, h_main: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        #[cfg(feature = "vulkan")]
        if self.gpu.is_some() {
            if pos >= self.max_ctx {
                return Err(EngineError::Context("MTP pos >= max_ctx".into()));
            }
            self.lookup_embd_scratch(token);
            let gp = self.gpu.as_ref().unwrap();
            let c = &self.cfg;
            let (ne, nh, nkv, hd) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim);
            let kv_dim = nkv * hd;
            // Inputs written inside the same submit (no separate upload round trips).
            let mut rec = gp.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_defer_barriers(true);
            rec.update(&gp.tok_e, 0, bytemuck::cast_slice(&self.tok_e_scratch));
            if let Some(h) = h_main {
                rec.update(&gp.h_in, 0, bytemuck::cast_slice(h));
            }
            if h_main.is_none() {
                rec.copy(&gp.h_out, 0, &gp.h_in, 0, ne as u32);
                rec.barrier();
            }
            rec.rms_norm(&gp.tok_e, 0, &gp.enorm, 0, &gp.concat, 0, ne as u32, c.eps);
            rec.rms_norm(&gp.h_in, 0, &gp.hnorm, 0, &gp.concat, ne as u64, ne as u32, c.eps);
            rec.barrier();
            rec.qmv(
                gp.eh_proj.ty,
                &gp.eh_proj.buf,
                0,
                &gp.concat,
                0,
                &gp.x,
                0,
                gp.eh_proj.k,
                gp.eh_proj.m,
            );
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.attn_norm, 0, &gp.xn, 0, ne as u32, c.eps);
            rec.barrier();
            rec.qmv(gp.wq.ty, &gp.wq.buf, 0, &gp.xn, 0, &gp.qg, 0, gp.wq.k, gp.wq.m);
            rec.qmv(gp.wk.ty, &gp.wk.buf, 0, &gp.xn, 0, &gp.k, 0, gp.wk.k, gp.wk.m);
            rec.qmv(gp.wv.ty, &gp.wv.buf, 0, &gp.xn, 0, &gp.v, 0, gp.wv.k, gp.wv.m);
            rec.barrier();
            rec.split_qg(&gp.qg, &gp.q, &gp.q_gate, nh as u32, hd as u32);
            rec.barrier();
            rec.rms_norm_heads(&gp.q, 0, &gp.q_norm, nh as u32, hd as u32, c.eps);
            rec.rms_norm_heads(&gp.k, 0, &gp.k_norm, nkv as u32, hd as u32, c.eps);
            rec.barrier();
            rec.rope(
                &gp.q,
                0,
                &gp.k,
                0,
                nh as u32,
                nkv as u32,
                hd as u32,
                c.n_rot as u32,
                pos as u32,
                c.rope_base,
                1,
            );
            rec.barrier();
            rec.kv_write(
                &gp.k,
                0,
                &gp.v,
                0,
                &gp.kv,
                0,
                &gp.pt_buf,
                0,
                pos as u32,
                kv_dim as u32,
                c.head_dim as u32,
            );
            rec.barrier();
            rec.attention_swa(
                &gp.q, 0, &gp.kv, 0, &gp.pt_buf, 0, &gp.attn, 0, nh as u32, nkv as u32, hd as u32, pos as u32, 0,
            );
            rec.barrier();
            rec.mul_sigmoid(&gp.attn, &gp.q_gate, (nh * hd) as u32);
            rec.barrier();
            rec.qmv(gp.wo.ty, &gp.wo.buf, 0, &gp.attn, 0, &gp.o, 0, gp.wo.k, gp.wo.m);
            rec.barrier();
            rec.add(&gp.x, 0, &gp.o, 0, ne as u32);
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.post_attn_norm, 0, &gp.xn, 0, ne as u32, c.eps);
            rec.barrier();
            gp.record_ffn(&mut rec);
            rec.add(&gp.x, 0, &gp.o, 0, ne as u32);
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.head_norm, 0, &gp.h_out, 0, ne as u32, c.eps);
            rec.barrier();
            let head_in = if let Some((signs, hbuf, bs)) = &gp.head_hadamard {
                rec.hadamard(&gp.h_out, 0, signs.as_ref(), hbuf, 0, gp.head_k, *bs, 1, false, None);
                rec.barrier();
                hbuf
            } else {
                &gp.h_out
            };
            let look = self.window.pick(token, h_main.is_some(), gp.head_m);
            for (at, rows, out) in look.pieces() {
                let at = at as u64 * gp.head_ty.row_bytes(gp.head_k) as u64;
                rec.qmv(gp.head_ty, &gp.head_buf, at, head_in, 0, &gp.logits, out as u64, gp.head_k, rows);
            }
            rec.barrier();
            rec.argmax(&gp.logits, 0, &gp.argmax_out, look.rows());
            rec.barrier();
            let mut best = [0u32, 1f32.to_bits()];
            let n = if self.min_prob > 0.0 {
                // Without the words outside the window it comes out a little higher.
                rec.token_prob(&gp.logits, &gp.argmax_out, 0, 1, look.rows(), 0.0);
                rec.barrier();
                2
            } else {
                1
            };
            rec.finish_and_read(&mut [(&gp.argmax_out, 0, bytemuck::cast_slice_mut(&mut best[..n]))])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.prob = f32::from_bits(best[1]);
            return Ok(look.token(best[0]));
        }
        #[cfg(feature = "hip")]
        if self.hip.is_some() {
            if pos >= self.max_ctx {
                return Err(EngineError::Context("MTP pos >= max_ctx".into()));
            }
            self.lookup_embd_scratch(token);
            let hp = self.hip.as_mut().unwrap();
            let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
            let c = &self.cfg;
            let (ne, nh, nkv, hd) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim);
            let kv_dim = nkv * hd;
            hp.tok_e.upload(bytemuck::cast_slice(&self.tok_e_scratch)).map_err(map_e)?;
            if let Some(h) = h_main {
                hp.h_in.upload(bytemuck::cast_slice(h)).map_err(map_e)?;
            }
            // Token, position and the offset that the RoPE kernel adds to it.
            let meta = [0u32, pos as u32, 0];
            hp.step_meta.upload(bytemuck::cast_slice(&meta)).map_err(map_e)?;

            let is_chain = h_main.is_none();
            let need_capture = if is_chain {
                hp.graph_draft_chain.is_none()
            } else {
                hp.graph_draft.is_none()
            };
            // OCAK_HIP_PROFILE synchronizes after every launch, which a stream capture does not allow: run eagerly then.
            let profiling = std::env::var_os("OCAK_HIP_PROFILE").is_some();
            if need_capture || profiling {
                let record = |s: &ocak_hip::HipStream| -> Result<(), ocak_hip::HipError> {
                    let qmv_s = |buf: &HipBuffer, ty: HipWType, k: u32, m: u32, x_f32: &HipBuffer, y: &HipBuffer, quantize: bool| {
                        if quantize && ty.uses_q8_act() {
                            hp.shared.kernels.quant_q8(s, x_f32, &hp.xq, &hp.xsc, k / 32)?;
                        }
                        if ty.is_iq() {
                            hp.shared.iq_kernels.as_ref().unwrap().qmv(
                                ty,
                                s,
                                buf,
                                &hp.xq,
                                &hp.xsc,
                                y,
                                hp.shared.iq_tbl.as_ref().unwrap(),
                                k,
                                m,
                                1,
                            )
                        } else {
                            hp.shared.kernels.qmv(ty, s, buf, x_f32, &hp.xq, &hp.xsc, y, k, m, 1)
                        }
                    };
                    if is_chain {
                        hp.h_in.copy_from_at_async(0, &hp.h_out, 0, ne * 4, s)?;
                    }
                    hp.shared
                        .kernels
                        .rms_norm_at(s, &hp.tok_e, 0, &hp.enorm, &hp.concat, 0, ne as u32, 1, c.eps)?;
                    hp.shared
                        .kernels
                        .rms_norm_at(s, &hp.h_in, 0, &hp.hnorm, &hp.concat, ne * 4, ne as u32, 1, c.eps)?;
                    qmv_s(&hp.eh_proj.buf, hp.eh_proj.ty, hp.eh_proj.k, hp.eh_proj.m, &hp.concat, &hp.x, true)?;
                    hp.shared.kernels.rms_norm(s, &hp.x, &hp.attn_norm, &hp.xn, ne as u32, 1, c.eps)?;
                    if hp.wq.ty.uses_q8_act() || hp.wk.ty.uses_q8_act() || hp.wv.ty.uses_q8_act() {
                        hp.shared.kernels.quant_q8(s, &hp.xn, &hp.xq, &hp.xsc, (ne / 32) as u32)?;
                    }
                    qmv_s(&hp.wq.buf, hp.wq.ty, hp.wq.k, hp.wq.m, &hp.xn, &hp.qg, false)?;
                    qmv_s(&hp.wk.buf, hp.wk.ty, hp.wk.k, hp.wk.m, &hp.xn, &hp.k, false)?;
                    qmv_s(&hp.wv.buf, hp.wv.ty, hp.wv.k, hp.wv.m, &hp.xn, &hp.v, false)?;
                    hp.shared.hops.split_qg(s, &hp.qg, &hp.q, &hp.q_gate, nh as u32, hd as u32, 1)?;
                    hp.shared.ops.rms_norm_heads(s, &hp.q, &hp.q_norm, hd as u32, nh as u32, c.eps)?;
                    hp.shared.ops.rms_norm_heads(s, &hp.k, &hp.k_norm, hd as u32, nkv as u32, c.eps)?;
                    hp.shared.ops.rope_or_meta(
                        s,
                        &hp.q,
                        nh as u32,
                        hd as u32,
                        c.n_rot as u32,
                        0,
                        Some(&hp.step_meta),
                        c.rope_base,
                        1,
                        1,
                    )?;
                    hp.shared.ops.rope_or_meta(
                        s,
                        &hp.k,
                        nkv as u32,
                        hd as u32,
                        c.n_rot as u32,
                        0,
                        Some(&hp.step_meta),
                        c.rope_base,
                        1,
                        1,
                    )?;
                    hp.shared
                        .ops
                        .kv_write_or_meta(s, &hp.k, &hp.v, &hp.kv, 0, &hp.pt_buf, 0, Some(&hp.step_meta), kv_dim as u32, 1, 0)?;
                    hp.shared.ops.attention_prefill_or_meta(
                        s,
                        &hp.q,
                        &hp.kv,
                        0,
                        &hp.pt_buf,
                        &hp.attn,
                        nh as u32,
                        nkv as u32,
                        hd as u32,
                        0,
                        Some(&hp.step_meta),
                        0,
                        1,
                        0,
                        0.0,
                    )?;
                    hp.shared.hops.mul_sigmoid(s, &hp.attn, &hp.q_gate, (nh * hd) as u32)?;
                    qmv_s(&hp.wo.buf, hp.wo.ty, hp.wo.k, hp.wo.m, &hp.attn, &hp.o, true)?;
                    hp.shared
                        .ops
                        .add_rms_norm(s, &hp.x, &hp.o, &hp.post_attn_norm, &hp.xn, ne as u32, 1, c.eps)?;
                    if hp.ffn_gate.ty.uses_q8_act() || hp.ffn_up.ty.uses_q8_act() {
                        hp.shared.kernels.quant_q8(s, &hp.xn, &hp.xq, &hp.xsc, (ne / 32) as u32)?;
                    }
                    qmv_s(
                        &hp.ffn_gate.buf,
                        hp.ffn_gate.ty,
                        hp.ffn_gate.k,
                        hp.ffn_gate.m,
                        &hp.xn,
                        &hp.gf,
                        false,
                    )?;
                    qmv_s(&hp.ffn_up.buf, hp.ffn_up.ty, hp.ffn_up.k, hp.ffn_up.m, &hp.xn, &hp.uf, false)?;
                    hp.shared.ops.swiglu(s, &hp.gf, &hp.uf, &hp.af, c.n_ff as u32)?;
                    qmv_s(&hp.ffn_down.buf, hp.ffn_down.ty, hp.ffn_down.k, hp.ffn_down.m, &hp.af, &hp.o, true)?;
                    hp.shared
                        .ops
                        .add_rms_norm(s, &hp.x, &hp.o, &hp.head_norm, &hp.h_out, ne as u32, 1, c.eps)?;
                    if let Some((signs, bs)) = &hp.shared.head_hadamard {
                        hp.shared.ops.hadamard_q8(
                            s,
                            &hp.h_out,
                            signs.as_deref(),
                            None,
                            &hp.xq,
                            &hp.xsc,
                            hp.shared.head_k,
                            *bs,
                            1,
                            None,
                        )?;
                        qmv_s(
                            &hp.shared.head_buf,
                            hp.shared.head_ty,
                            hp.shared.head_k,
                            hp.shared.head_m,
                            &hp.h_out,
                            &hp.logits,
                            false,
                        )?;
                    } else {
                        qmv_s(
                            &hp.shared.head_buf,
                            hp.shared.head_ty,
                            hp.shared.head_k,
                            hp.shared.head_m,
                            &hp.h_out,
                            &hp.logits,
                            true,
                        )?;
                    }
                    hp.shared
                        .ops
                        .argmax(s, &hp.logits, &hp.argmax_pv, &hp.argmax_pi, &hp.argmax_out, c.n_vocab as u32)?;
                    Ok(())
                };
                if profiling {
                    record(&hp.stream).map_err(map_e)?;
                } else {
                    let g = hp.stream.capture_graph(record).map_err(map_e)?;
                    if is_chain {
                        hp.graph_draft_chain = Some(g);
                    } else {
                        hp.graph_draft = Some(g);
                    }
                }
            }
            if !profiling {
                let graph = if is_chain {
                    hp.graph_draft_chain.as_ref().unwrap()
                } else {
                    hp.graph_draft.as_ref().unwrap()
                };
                graph.launch(&hp.stream).map_err(map_e)?;
            }
            hp.stream.synchronize().map_err(map_e)?;
            let mut best = [0u32; 1];
            hp.argmax_out.download(bytemuck::cast_slice_mut(&mut best)).map_err(map_e)?;
            return Ok(best[0]);
        }
        let Some(h_main) = h_main else {
            return Err(EngineError::Unsupported("chained MTP drafts need the GPU drafter".into()));
        };
        let dl = self.draft_logits(h_main, token, pos)?;
        Ok(dl
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0))
    }

    /// Predicts draft logits for the token AFTER `token`, given the main trunk's post-norm hidden `h_main`.
    pub fn draft_logits(&mut self, h_main: &[f32], token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Context("MTP pos >= max_ctx".into()));
        }
        self.lookup_embd_scratch(token);
        let c = &self.cfg;
        let (ne, nh, nkv, hd) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim);
        let kv_dim = nkv * hd;
        let tok_e = &self.tok_e_scratch;

        #[cfg(feature = "vulkan")]
        if let Some(gp) = &self.gpu {
            let mut rec = gp.ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
            rec.set_defer_barriers(true);
            rec.update(&gp.tok_e, 0, bytemuck::cast_slice(tok_e));
            rec.update(&gp.h_in, 0, bytemuck::cast_slice(h_main));
            rec.rms_norm(&gp.tok_e, 0, &gp.enorm, 0, &gp.concat, 0, ne as u32, c.eps);
            rec.rms_norm(&gp.h_in, 0, &gp.hnorm, 0, &gp.concat, ne as u64, ne as u32, c.eps);
            rec.barrier();
            rec.qmv(
                gp.eh_proj.ty,
                &gp.eh_proj.buf,
                0,
                &gp.concat,
                0,
                &gp.x,
                0,
                gp.eh_proj.k,
                gp.eh_proj.m,
            );
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.attn_norm, 0, &gp.xn, 0, ne as u32, c.eps);
            rec.barrier();
            rec.qmv(gp.wq.ty, &gp.wq.buf, 0, &gp.xn, 0, &gp.qg, 0, gp.wq.k, gp.wq.m);
            rec.qmv(gp.wk.ty, &gp.wk.buf, 0, &gp.xn, 0, &gp.k, 0, gp.wk.k, gp.wk.m);
            rec.qmv(gp.wv.ty, &gp.wv.buf, 0, &gp.xn, 0, &gp.v, 0, gp.wv.k, gp.wv.m);
            rec.barrier();
            rec.split_qg(&gp.qg, &gp.q, &gp.q_gate, nh as u32, hd as u32);
            rec.barrier();
            rec.rms_norm_heads(&gp.q, 0, &gp.q_norm, nh as u32, hd as u32, c.eps);
            rec.rms_norm_heads(&gp.k, 0, &gp.k_norm, nkv as u32, hd as u32, c.eps);
            rec.barrier();
            rec.rope(
                &gp.q,
                0,
                &gp.k,
                0,
                nh as u32,
                nkv as u32,
                hd as u32,
                c.n_rot as u32,
                pos as u32,
                c.rope_base,
                1,
            );
            rec.barrier();
            rec.kv_write(
                &gp.k,
                0,
                &gp.v,
                0,
                &gp.kv,
                0,
                &gp.pt_buf,
                0,
                pos as u32,
                kv_dim as u32,
                c.head_dim as u32,
            );
            rec.barrier();
            rec.attention_swa(
                &gp.q, 0, &gp.kv, 0, &gp.pt_buf, 0, &gp.attn, 0, nh as u32, nkv as u32, hd as u32, pos as u32, 0,
            );
            rec.barrier();
            rec.mul_sigmoid(&gp.attn, &gp.q_gate, (nh * hd) as u32);
            rec.barrier();
            rec.qmv(gp.wo.ty, &gp.wo.buf, 0, &gp.attn, 0, &gp.o, 0, gp.wo.k, gp.wo.m);
            rec.barrier();
            rec.add(&gp.x, 0, &gp.o, 0, ne as u32);
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.post_attn_norm, 0, &gp.xn, 0, ne as u32, c.eps);
            rec.barrier();
            gp.record_ffn(&mut rec);
            rec.add(&gp.x, 0, &gp.o, 0, ne as u32);
            rec.barrier();
            rec.rms_norm(&gp.x, 0, &gp.head_norm, 0, &gp.h_out, 0, ne as u32, c.eps);
            rec.barrier();
            let head_in = if let Some((signs, hbuf, bs)) = &gp.head_hadamard {
                rec.hadamard(&gp.h_out, 0, signs.as_ref(), hbuf, 0, gp.head_k, *bs, 1, false, None);
                rec.barrier();
                hbuf
            } else {
                &gp.h_out
            };
            rec.qmv(gp.head_ty, &gp.head_buf, 0, head_in, 0, &gp.logits, 0, gp.head_k, gp.head_m);
            rec.barrier();
            rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
            let mut logits = vec![0f32; c.n_vocab];
            gp.ctx
                .download(&gp.logits, 0, bytemuck::cast_slice_mut(&mut logits))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            return Ok(logits);
        }

        #[cfg(feature = "hip")]
        if let Some(hp) = &self.hip {
            let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
            let s = &hp.stream;
            hp.tok_e.upload(bytemuck::cast_slice(tok_e)).map_err(map_e)?;
            hp.h_in.upload(bytemuck::cast_slice(h_main)).map_err(map_e)?;
            hp.shared
                .kernels
                .rms_norm_at(s, &hp.tok_e, 0, &hp.enorm, &hp.concat, 0, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            hp.shared
                .kernels
                .rms_norm_at(s, &hp.h_in, 0, &hp.hnorm, &hp.concat, ne * 4, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            hp.qmv(&hp.eh_proj, &hp.concat, &hp.x, true)?;
            hp.shared
                .kernels
                .rms_norm(s, &hp.x, &hp.attn_norm, &hp.xn, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            if hp.wq.ty.uses_q8_act() || hp.wk.ty.uses_q8_act() || hp.wv.ty.uses_q8_act() {
                hp.shared
                    .kernels
                    .quant_q8(s, &hp.xn, &hp.xq, &hp.xsc, (ne / 32) as u32)
                    .map_err(map_e)?;
            }
            hp.qmv(&hp.wq, &hp.xn, &hp.qg, false)?;
            hp.qmv(&hp.wk, &hp.xn, &hp.k, false)?;
            hp.qmv(&hp.wv, &hp.xn, &hp.v, false)?;
            hp.shared
                .hops
                .split_qg(s, &hp.qg, &hp.q, &hp.q_gate, nh as u32, hd as u32, 1)
                .map_err(map_e)?;
            hp.shared
                .ops
                .rms_norm_heads(s, &hp.q, &hp.q_norm, hd as u32, nh as u32, c.eps)
                .map_err(map_e)?;
            hp.shared
                .ops
                .rms_norm_heads(s, &hp.k, &hp.k_norm, hd as u32, nkv as u32, c.eps)
                .map_err(map_e)?;
            hp.shared
                .ops
                .rope(s, &hp.q, nh as u32, hd as u32, c.n_rot as u32, pos as u32, c.rope_base, 1, 1)
                .map_err(map_e)?;
            hp.shared
                .ops
                .rope(s, &hp.k, nkv as u32, hd as u32, c.n_rot as u32, pos as u32, c.rope_base, 1, 1)
                .map_err(map_e)?;
            hp.shared
                .ops
                .kv_write(s, &hp.k, &hp.v, &hp.kv, 0, &hp.pt_buf, pos as u32, kv_dim as u32, 1, 0)
                .map_err(map_e)?;
            hp.shared
                .ops
                .attention_prefill(
                    s, &hp.q, &hp.kv, 0, &hp.pt_buf, &hp.attn, nh as u32, nkv as u32, hd as u32, pos as u32, 0, 1, 0, 0.0,
                )
                .map_err(map_e)?;
            hp.shared
                .hops
                .mul_sigmoid(s, &hp.attn, &hp.q_gate, (nh * hd) as u32)
                .map_err(map_e)?;
            hp.qmv(&hp.wo, &hp.attn, &hp.o, true)?;
            hp.shared
                .ops
                .add_rms_norm(s, &hp.x, &hp.o, &hp.post_attn_norm, &hp.xn, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            if hp.ffn_gate.ty.uses_q8_act() || hp.ffn_up.ty.uses_q8_act() {
                hp.shared
                    .kernels
                    .quant_q8(s, &hp.xn, &hp.xq, &hp.xsc, (ne / 32) as u32)
                    .map_err(map_e)?;
            }
            hp.qmv(&hp.ffn_gate, &hp.xn, &hp.gf, false)?;
            hp.qmv(&hp.ffn_up, &hp.xn, &hp.uf, false)?;
            hp.shared.ops.swiglu(s, &hp.gf, &hp.uf, &hp.af, c.n_ff as u32).map_err(map_e)?;
            hp.qmv(&hp.ffn_down, &hp.af, &hp.o, true)?;
            hp.shared
                .ops
                .add_rms_norm(s, &hp.x, &hp.o, &hp.head_norm, &hp.h_out, ne as u32, 1, c.eps)
                .map_err(map_e)?;
            if let Some((signs, bs)) = &hp.shared.head_hadamard {
                hp.shared
                    .ops
                    .hadamard_q8(
                        s,
                        &hp.h_out,
                        signs.as_deref(),
                        None,
                        &hp.xq,
                        &hp.xsc,
                        hp.shared.head_k,
                        *bs,
                        1,
                        None,
                    )
                    .map_err(map_e)?;
                hp.qmv_buf(
                    &hp.shared.head_buf,
                    hp.shared.head_ty,
                    hp.shared.head_k,
                    hp.shared.head_m,
                    &hp.h_out,
                    &hp.logits,
                    false,
                )?;
            } else {
                hp.qmv_buf(
                    &hp.shared.head_buf,
                    hp.shared.head_ty,
                    hp.shared.head_k,
                    hp.shared.head_m,
                    &hp.h_out,
                    &hp.logits,
                    true,
                )?;
            }
            s.synchronize().map_err(map_e)?;
            let mut logits = vec![0f32; c.n_vocab];
            hp.logits.download(bytemuck::cast_slice_mut(&mut logits)).map_err(map_e)?;
            return Ok(logits);
        }

        let mut e_norm = vec![0f32; ne];
        let mut h_norm = vec![0f32; ne];
        ops::rms_norm(tok_e, &self.enorm, &mut e_norm, c.eps);
        ops::rms_norm(h_main, &self.hnorm, &mut h_norm, c.eps);

        let mut concat = Vec::with_capacity(2 * ne);
        concat.extend_from_slice(&e_norm);
        concat.extend_from_slice(&h_norm);
        let mut x = vec![0f32; ne];
        self.mv(&self.eh_proj, &concat, &mut x);

        let mut xn = vec![0f32; ne];
        ops::rms_norm(&x, &self.attn_norm, &mut xn, c.eps);

        let mut qg = vec![0f32; 2 * nh * hd];
        self.mv(&self.wq, &xn, &mut qg);
        let mut q = vec![0f32; nh * hd];
        let mut q_gate = vec![0f32; nh * hd];
        for h in 0..nh {
            q[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
            q_gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[(h * 2 + 1) * hd..(h * 2 + 2) * hd]);
        }
        let mut k = vec![0f32; kv_dim];
        let mut v = vec![0f32; kv_dim];
        self.mv(&self.wk, &xn, &mut k);
        self.mv(&self.wv, &xn, &mut v);
        ops::rms_norm_heads(&mut q, &self.q_norm, nh, hd, c.eps);
        ops::rms_norm_heads(&mut k, &self.k_norm, nkv, hd, c.eps);
        ops::rope(&mut q, nh, hd, c.n_rot, pos, c.rope_base, 1);
        ops::rope(&mut k, nkv, hd, c.n_rot, pos, c.rope_base, 1);

        // Store K, V in contiguous MTP KV buffer
        let k_base = pos * kv_dim;
        let v_base = self.max_ctx * kv_dim + pos * kv_dim;
        self.kv[k_base..k_base + kv_dim].copy_from_slice(&k);
        self.kv[v_base..v_base + kv_dim].copy_from_slice(&v);

        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0f32; nh * hd];
        let mut scores = vec![0f32; pos + 1];
        for h in 0..nh {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..=pos {
                let kk = &self.kv[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                let s: f32 = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores[t] = s;
                mx = mx.max(s);
            }
            let mut sum = 0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let oh = &mut attn[h * hd..(h + 1) * hd];
            for t in 0..=pos {
                let w = scores[t] / sum;
                let vv = &self.kv[self.max_ctx * kv_dim + t * kv_dim + kvh * hd..self.max_ctx * kv_dim + t * kv_dim + (kvh + 1) * hd];
                for d in 0..hd {
                    oh[d] += w * vv[d];
                }
            }
        }
        ops::mul_sigmoid_inplace(&mut attn, &q_gate);
        let mut o = vec![0f32; ne];
        self.mv(&self.wo, &attn, &mut o);
        ops::add(&mut x, &o);

        ops::rms_norm(&x, &self.post_attn_norm, &mut xn, c.eps);
        let dense = [&self.ffn_gate, &self.ffn_up, &self.ffn_down];
        o.fill(0.0);
        if let (Some(h), Some(m)) = (&self.moe, c.moe) {
            let mut router = vec![0f32; m.n_expert];
            self.mv(&h.router, &xn, &mut router);
            let mut top: Vec<usize> = (0..m.n_expert).collect();
            top.sort_by(|&a, &b| router[b].total_cmp(&router[a]));
            top.truncate(m.n_used);
            let p: Vec<f32> = top.iter().map(|&e| (router[e] - router[top[0]]).exp()).collect();
            let sum: f32 = p.iter().sum();
            for (&e, p) in top.iter().zip(&p) {
                self.add_glu(dense, e, p / sum * m.scale, &xn, &mut o);
            }
            let mut gate = [0f32];
            self.mv(&h.shexp_gate, &xn, &mut gate);
            self.add_glu(h.shexp.each_ref(), 0, 1.0 / (1.0 + (-gate[0]).exp()), &xn, &mut o);
        } else {
            self.add_glu(dense, 0, 1.0, &xn, &mut o);
        }
        ops::add(&mut x, &o);

        let mut h_out = vec![0f32; ne];
        ops::rms_norm(&x, &self.head_norm, &mut h_out, c.eps);
        if let Some(h) = &self.cfg.hadamard {
            if h.needs_forward(&self.head_w.name) {
                let signs = h.signs.get(&ne).map(|v| v.as_slice());
                ops::hadamard_forward(&mut h_out, signs, h.block_size);
            }
        }
        let mut logits = vec![0f32; c.n_vocab];
        self.mv(&self.head_w, &h_out, &mut logits);
        Ok(logits)
    }
}
