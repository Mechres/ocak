//! Native AMD HIP executor (`XingHipExec`) for `xing4_0` (29B-A4B MoE + MLA + 4-stream
//! Sinkhorn Hyper-Connections). Places hot MoE expert layers in VRAM and overflows remaining
//! layers to page-locked GTT (`hipHostMallocMapped`) with per-layer DMA staging during prefill.
use crate::exec::{EngineError, Executor, Out};
use crate::hip_exec::hip_wtype;
use crate::xing_exec::XingConfig;
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use ocak_hip::{HipBuffer, HipContext, HipDenseOps, HipGraphExec, HipIqKernels, HipKernels, HipMoeOps, HipStream, HipWType};
use std::sync::Arc;

const XING_HIP_PREFILL_BATCH: usize = 256;

struct HipMat {
    buf: HipBuffer,
    ty: HipWType,
    k: u32,
    m: u32,
    slice_bytes: u64,
    in_gtt: bool,
}

#[allow(clippy::large_enum_variant)]
enum XingHipFfn {
    Dense {
        gate: HipMat,
        up: HipMat,
        down: HipMat,
    },
    Moe {
        gate_inp: HipMat,
        exp_probs_b: Option<HipBuffer>,
        gate_exps: HipMat,
        up_exps: HipMat,
        down_exps: HipMat,
        gate_sh: HipMat,
        up_sh: HipMat,
        down_sh: HipMat,
        /// VRAM LRU cache of this layer's experts (gate, up, down) for decoding when they live in host memory.
        cache: Option<crate::expert_cache::HipExpertCache>,
    },
}

struct XingHipLayer {
    hc_attn_fn: HipMat,
    hc_attn_params: HipBuffer,
    hc_ffn_fn: HipMat,
    hc_ffn_params: HipBuffer,
    attn_norm: HipBuffer,
    ffn_norm: HipBuffer,
    q_a_norm: HipBuffer,
    kv_a_norm: HipBuffer,
    wq_a: HipMat,
    wkv_a: HipMat,
    wq_b: HipMat,
    wk_b: HipMat,
    wv_b: HipMat,
    wo: HipMat,
    ffn: XingHipFfn,
}

pub struct XingHipExec {
    g: Arc<GgufFile>,
    pub cfg: XingConfig,
    ctx: Arc<HipContext>,
    stream: HipStream,
    kernels: HipKernels,
    iq_kernels: HipIqKernels,
    iq_tbl: HipBuffer,
    ops: HipDenseOps,
    moe: HipMoeOps,
    embd: TensorInfo,
    layers: Vec<XingHipLayer>,
    out_norm: HipBuffer,
    output: HipMat,
    // Pre-allocated scratch buffers (sized for XING_HIP_PREFILL_BATCH)
    ones: HipBuffer,
    streams_a: HipBuffer,
    streams_b: HipBuffer,
    streams_norm: HipBuffer,
    hc_mixes: HipBuffer,
    hc_out: HipBuffer,
    inp: HipBuffer,
    normed: HipBuffer,
    block_out: HipBuffer,
    q_a: HipBuffer,
    q_an: HipBuffer,
    kv_raw: HipBuffer,
    q_full: HipBuffer,
    q_lat: HipBuffer,
    attn_lat: HipBuffer,
    val_all: HipBuffer,
    kv_cache: HipBuffer,
    router_logits: HipBuffer,
    top_ids: HipBuffer,
    top_w: HipBuffer,
    dummy_bias: HipBuffer,
    head_ids: HipBuffer,
    ffn_g: HipBuffer,
    ffn_u: HipBuffer,
    ffn_a: HipBuffer,
    moe_tmp: HipBuffer,
    moe_list: HipBuffer,
    moe_stage: Option<[HipBuffer; 3]>,
    /// Expert-cache scratch: slot per routed id, and the (expert, slot) list of misses.
    cache_slot_ids: HipBuffer,
    cache_misses: HipBuffer,
    xq: HipBuffer,
    xsc: HipBuffer,
    split_buf: HipBuffer,
    hidden_buf: HipBuffer,
    logits_buf: HipBuffer,
    argmax_pv: HipBuffer,
    argmax_pi: HipBuffer,
    argmax_out: HipBuffer,
    step_meta: HipBuffer,
    graph_argmax: Option<HipGraphExec>,
    graph_logits: Option<HipGraphExec>,
    max_ctx: usize,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

fn req(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("missing xing tensor {name}")))
}

fn upload_mat_vram_or_gtt(ctx: &Arc<HipContext>, g: &GgufFile, ti: &TensorInfo, prefer_vram: bool) -> Result<HipMat, EngineError> {
    let ty = hip_wtype(ti.ty)?;
    let k = ti.ne[0] as u32;
    let m = ti.ne[1].max(1) as u32;
    let slice_bytes = (ti.row_bytes() * m as usize) as u64;
    let data = g.tensor_data(ti);
    let (buf, in_gtt) = if prefer_vram {
        match ctx.buffer_from_slice(data) {
            Ok(b) => (b, false),
            Err(_) => (
                ctx.host_mapped_buffer_from_slice(data)
                    .map_err(|e| EngineError::Backend(e.to_string()))?,
                true,
            ),
        }
    } else {
        (
            ctx.host_mapped_buffer_from_slice(data)
                .map_err(|e| EngineError::Backend(e.to_string()))?,
            true,
        )
    };
    Ok(HipMat {
        buf,
        ty,
        k,
        m,
        slice_bytes,
        in_gtt,
    })
}

impl XingHipExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize, n_cpu_moe: usize) -> Result<Self, EngineError> {
        let cfg = XingConfig::from_gguf(&g)?;
        let ctx = HipContext::new_default().map_err(|e| EngineError::Backend(e.to_string()))?;
        let stream = ctx.create_stream().map_err(|e| EngineError::Backend(e.to_string()))?;
        let kernels = HipKernels::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?;
        let iq_kernels = HipIqKernels::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?;
        let iq_tbl = ctx
            .buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table())
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let ops = HipDenseOps::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?;
        let moe = HipMoeOps::compile(&ctx).map_err(|e| EngineError::Backend(e.to_string()))?;

        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mk_f32 = |n: usize| ctx.alloc_buffer(n * 4).map_err(map_e);
        let up_f32 = |v: &[f32]| ctx.buffer_from_slice(v).map_err(map_e);

        let mut moe_indices = Vec::new();
        for i in 0..cfg.n_layer {
            if g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() {
                moe_indices.push(i);
            }
        }
        // Host-resident layers get a VRAM expert cache; fewer layers stay fully resident (same total VRAM).
        let (gpu_moe_target, cache_slots) = crate::expert_cache::plan(
            true,
            crate::expert_cache::TARGET_XING,
            moe_indices.len(),
            moe_indices.len().saturating_sub(n_cpu_moe),
            cfg.n_expert,
            cfg.n_used,
            None,
        );
        if cache_slots > 0 {
            eprintln!(
                "ocak: xing HIP expert cache: {} layers with {cache_slots} of {} experts in VRAM, {gpu_moe_target} layers fully resident",
                moe_indices.len() - gpu_moe_target,
                cfg.n_expert
            );
        }
        let cache_slot_ids = ctx.alloc_buffer(crate::expert_cache::MAX_IDS * 4).map_err(map_e)?;
        let cache_misses = ctx.alloc_buffer((1 + 2 * crate::expert_cache::MAX_IDS) * 4).map_err(map_e)?;

        // Reserve 3 VRAM staging buffers up front when the model overflows VRAM.
        let moe_stage = if g.file_len() + (3u64 << 29) > ctx.info.total_vram_bytes as u64 && !moe_indices.is_empty() {
            let max_bytes = |name: &str| {
                moe_indices
                    .iter()
                    .filter_map(|i| g.tensor(&format!("blk.{i}.{name}")))
                    .map(|t| t.n_bytes as usize)
                    .max()
                    .unwrap_or(4)
            };
            match (
                ctx.alloc_buffer(max_bytes("ffn_gate_exps.weight")),
                ctx.alloc_buffer(max_bytes("ffn_up_exps.weight")),
                ctx.alloc_buffer(max_bytes("ffn_down_exps.weight")),
            ) {
                (Ok(a), Ok(b), Ok(d)) => Some([a, b, d]),
                _ => None,
            }
        } else {
            None
        };

        let mut vram_moe = 0usize;
        let mut gtt_moe = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let mut p_attn = Vec::with_capacity(27);
            p_attn.extend_from_slice(&g.tensor_to_f32(&req(&g, &p("hc_attn_scale.weight"))?));
            p_attn.extend_from_slice(&g.tensor_to_f32(&req(&g, &p("hc_attn_base.weight"))?));
            let mut p_ffn = Vec::with_capacity(27);
            p_ffn.extend_from_slice(&g.tensor_to_f32(&req(&g, &p("hc_ffn_scale.weight"))?));
            p_ffn.extend_from_slice(&g.tensor_to_f32(&req(&g, &p("hc_ffn_base.weight"))?));

            let hc_attn_fn = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("hc_attn_fn.weight"))?, true)?;
            let hc_ffn_fn = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("hc_ffn_fn.weight"))?, true)?;
            let wq_a = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("attn_q_a.weight"))?, true)?;
            let wkv_a = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("attn_kv_a_mqa.weight"))?, true)?;
            let wq_b = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("attn_q_b.weight"))?, true)?;
            let wk_b = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("attn_k_b.weight"))?, true)?;
            let wv_b = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("attn_v_b.weight"))?, true)?;
            let wo = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("attn_output.weight"))?, true)?;

            let ffn = if let Some(gate) = g.tensor(&p("ffn_gate.weight")).cloned() {
                let up = req(&g, &p("ffn_up.weight"))?;
                let down = req(&g, &p("ffn_down.weight"))?;
                XingHipFfn::Dense {
                    gate: upload_mat_vram_or_gtt(&ctx, &g, &gate, true)?,
                    up: upload_mat_vram_or_gtt(&ctx, &g, &up, true)?,
                    down: upload_mat_vram_or_gtt(&ctx, &g, &down, true)?,
                }
            } else {
                let gate_inp = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_gate_inp.weight"))?, true)?;
                let exp_probs_b = match g.tensor(&p("exp_probs_b.bias")) {
                    Some(ti) => Some(up_f32(&g.tensor_to_f32(ti))?),
                    None => None,
                };
                let gate_sh = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_gate_shexp.weight"))?, true)?;
                let up_sh = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_up_shexp.weight"))?, true)?;
                let down_sh = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_down_shexp.weight"))?, true)?;
                let prefer = vram_moe < gpu_moe_target;
                let gate_exps = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_gate_exps.weight"))?, prefer)?;
                let up_exps = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_up_exps.weight"))?, prefer && !gate_exps.in_gtt)?;
                let down_exps = upload_mat_vram_or_gtt(&ctx, &g, &req(&g, &p("ffn_down_exps.weight"))?, prefer && !up_exps.in_gtt)?;
                if gate_exps.in_gtt || up_exps.in_gtt || down_exps.in_gtt {
                    gtt_moe += 1;
                } else {
                    vram_moe += 1;
                }
                let cache = if cache_slots > 0 && gate_exps.in_gtt && up_exps.in_gtt && down_exps.in_gtt {
                    crate::expert_cache::HipExpertCache::new(
                        &ctx,
                        &[gate_exps.slice_bytes, up_exps.slice_bytes, down_exps.slice_bytes],
                        cfg.n_expert,
                        cache_slots,
                    )
                } else {
                    None
                };
                XingHipFfn::Moe {
                    gate_inp,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    gate_sh,
                    up_sh,
                    down_sh,
                    cache,
                }
            };

            layers.push(XingHipLayer {
                hc_attn_fn,
                hc_attn_params: up_f32(&p_attn)?,
                hc_ffn_fn,
                hc_ffn_params: up_f32(&p_ffn)?,
                attn_norm: up_f32(&g.tensor_to_f32(&req(&g, &p("attn_norm.weight"))?))?,
                ffn_norm: up_f32(&g.tensor_to_f32(&req(&g, &p("ffn_norm.weight"))?))?,
                q_a_norm: up_f32(&g.tensor_to_f32(&req(&g, &p("attn_q_a_norm.weight"))?))?,
                kv_a_norm: up_f32(&g.tensor_to_f32(&req(&g, &p("attn_kv_a_norm.weight"))?))?,
                wq_a,
                wkv_a,
                wq_b,
                wk_b,
                wv_b,
                wo,
                ffn,
            });
        }

        if gtt_moe > 0 {
            eprintln!("ocak: xing HIP MoE expert layers: {vram_moe} in VRAM, {gtt_moe} in host memory (GTT)");
        }

        let embd = req(&g, "token_embd.weight")?;
        let out_norm = up_f32(&g.tensor_to_f32(&req(&g, "output_norm.weight")?))?;
        let out_ti = g.tensor("output.weight").cloned().unwrap_or_else(|| embd.clone());
        let output = upload_mat_vram_or_gtt(&ctx, &g, &out_ti, true)?;

        let pb = XING_HIP_PREFILL_BATCH;
        let hd = cfg.kv_rank + cfg.n_rot;
        let ffn_cap = cfg.n_ff_dense.max((cfg.n_used + 1) * cfg.n_ff_exp);
        let max_k = (4 * cfg.n_embd)
            .max(cfg.n_ff_dense)
            .max(cfg.n_head * cfg.value_dim)
            .max(cfg.n_head * cfg.kv_rank)
            .max(cfg.n_used * cfg.n_ff_exp)
            .max(cfg.q_rank);
        let head_ids_u32: Vec<u32> = (0..cfg.n_head as u32).collect();

        Ok(Self {
            g,
            logits: vec![0f32; cfg.n_vocab],
            hidden: vec![0f32; cfg.n_embd],
            ones: up_f32(&vec![1.0f32; 4 * cfg.n_embd])?,
            streams_a: mk_f32(pb * 4 * cfg.n_embd)?,
            streams_b: mk_f32(pb * 4 * cfg.n_embd)?,
            streams_norm: mk_f32(pb * 4 * cfg.n_embd)?,
            hc_mixes: mk_f32(pb * 24)?,
            hc_out: mk_f32(pb * 24)?,
            inp: mk_f32(pb * cfg.n_embd)?,
            normed: mk_f32(pb * cfg.n_embd)?,
            block_out: mk_f32(pb * cfg.n_embd)?,
            q_a: mk_f32(pb * cfg.q_rank)?,
            q_an: mk_f32(pb * cfg.q_rank)?,
            kv_raw: mk_f32(pb * hd)?,
            q_full: mk_f32(pb * cfg.n_head * cfg.key_dim)?,
            q_lat: mk_f32(pb * cfg.n_head * cfg.kv_rank)?,
            attn_lat: mk_f32(pb * cfg.n_head * cfg.kv_rank)?,
            val_all: mk_f32(pb * cfg.n_head * cfg.value_dim)?,
            kv_cache: mk_f32(cfg.n_layer * max_ctx * (hd / 2))?,
            router_logits: mk_f32(pb * cfg.n_expert)?,
            top_ids: mk_f32(pb * cfg.n_used)?,
            top_w: mk_f32(pb * cfg.n_used)?,
            dummy_bias: up_f32(&vec![0.0f32; cfg.n_expert.max(1)])?,
            head_ids: ctx.buffer_from_slice(&head_ids_u32).map_err(map_e)?,
            ffn_g: mk_f32(pb * ffn_cap)?,
            ffn_u: mk_f32(pb * ffn_cap)?,
            ffn_a: mk_f32(pb * ffn_cap)?,
            moe_tmp: mk_f32(pb * cfg.n_used * cfg.n_embd)?,
            moe_list: mk_f32(cfg.n_expert.max(1) * (pb * cfg.n_used + 1))?,
            moe_stage,
            cache_slot_ids,
            cache_misses,
            xq: ctx.alloc_buffer(pb * max_k).map_err(map_e)?,
            xsc: ctx.alloc_buffer((pb * max_k / 32) * 16).map_err(map_e)?,
            split_buf: mk_f32(2 * 1024 * 1024)?,
            hidden_buf: mk_f32(cfg.n_embd)?,
            logits_buf: mk_f32(cfg.n_vocab)?,
            argmax_pv: mk_f32(256)?,
            argmax_pi: mk_f32(256)?,
            argmax_out: mk_f32(1)?,
            step_meta: mk_f32(1)?,
            graph_argmax: None,
            graph_logits: None,
            max_ctx,
            cfg,
            ctx,
            stream,
            kernels,
            iq_kernels,
            iq_tbl,
            ops,
            moe,
            embd,
            layers,
            out_norm,
            output,
        })
    }

    /// RMSNorm (`x` -> `y`) that also leaves the Q8 activation quantization in `xq`/`xsc` when `quantize` is set:
    /// one fused kernel for a single token, otherwise the norm followed by `quant_q8`.
    fn norm_q8(
        &self,
        x: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        n: u32,
        batch: u32,
        eps: f32,
        quantize: bool,
    ) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        if quantize && batch == 1 && n.is_multiple_of(32) {
            return self.ops.rms_norm_q8(s, x, w, y, &self.xq, &self.xsc, n, eps);
        }
        self.kernels.rms_norm(s, x, w, y, n, batch, eps)?;
        if quantize {
            self.kernels.quant_q8(s, y, &self.xq, &self.xsc, (batch * n) / 32)?;
        }
        Ok(())
    }

    /// SwiGLU (`gate`,`up` -> `out`) that also quantizes `out` into `xq`/`xsc` when `quantize` is set.
    fn swiglu_maybe_q8(&self, gate: &HipBuffer, up: &HipBuffer, out: &HipBuffer, n: u32, quantize: bool) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        if quantize && n.is_multiple_of(32) {
            return self.ops.swiglu_q8(s, gate, up, out, &self.xq, &self.xsc, n);
        }
        self.ops.swiglu(s, gate, up, out, n)?;
        if quantize {
            self.kernels.quant_q8(s, out, &self.xq, &self.xsc, n / 32)?;
        }
        Ok(())
    }

    fn qmm_mat(&self, w: &HipMat, x_f32: &HipBuffer, y: &HipBuffer, batch: u32, quantize: bool) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        if w.ty == HipWType::F16 && batch <= 4 && w.k >= 2048 && w.k.is_multiple_of(8) && w.m <= 512 {
            return self.moe.qmv_f16_wg(s, &w.buf, x_f32, y, w.k, w.m, batch);
        }
        if quantize && w.ty.uses_q8_act() {
            self.kernels.quant_q8(s, x_f32, &self.xq, &self.xsc, (batch * w.k) / 32)?;
        }
        if w.ty.is_iq() {
            self.iq_kernels.qmm_with_split(
                w.ty,
                s,
                &w.buf,
                &self.xq,
                &self.xsc,
                y,
                &self.iq_tbl,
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

    fn record_chunk(&self, bs: usize, pos0: usize, out: Out, argmax: bool, use_meta: bool) -> Result<(), ocak_hip::HipError> {
        let c = &self.cfg;
        let (ne, nh, latent, n_rot, nope) = (c.n_embd, c.n_head, c.kv_rank, c.n_rot, c.key_dim - c.n_rot);
        let hd = latent + n_rot;
        let batch = bs as u32;
        let yarn = c.rope_factor > 1.0;
        let mscale = if yarn {
            1.0 + 0.1 * c.yarn_log_mul * c.rope_factor.ln()
        } else {
            1.0
        };
        let kq_scale = mscale * mscale / (c.key_dim as f32).sqrt();
        let corr_dim = |n_r: f32| -> f32 {
            (n_rot as f32 * (c.rope_orig_ctx as f32 / (n_r * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * c.rope_base.ln())
        };
        let low = corr_dim(c.yarn_beta_fast).floor().max(0.0);
        let high = corr_dim(c.yarn_beta_slow).ceil().min((n_rot - 1) as f32);
        let attn_factor = if yarn { 1.0 / (1.0 + 0.1 * c.rope_factor.ln()) } else { 1.0 };
        let rope_mscale = if yarn {
            (1.0 + 0.1 * c.rope_factor.ln()) * attn_factor
        } else {
            1.0
        };
        let meta = if use_meta { Some(&self.step_meta) } else { None };

        let s = &self.stream;
        let mut cur_a = true;
        for li in 0..c.n_layer {
            let l = &self.layers[li];
            let (st_cur, st_nxt) = if cur_a {
                (&self.streams_a, &self.streams_b)
            } else {
                (&self.streams_b, &self.streams_a)
            };

            // 1. HC pre (attn)
            self.moe
                .rms_norm_long(s, st_cur, &self.ones, &self.streams_norm, (4 * ne) as u32, batch, c.eps)?;
            self.qmm_mat(&l.hc_attn_fn, &self.streams_norm, &self.hc_mixes, batch, true)?;
            self.moe.hc_sinkhorn(
                s,
                &self.hc_mixes,
                &l.hc_attn_params,
                &self.hc_out,
                c.hc_iters as u32,
                c.hc_eps,
                batch,
            )?;
            self.moe
                .hc_mix(s, st_cur, &self.block_out, &self.hc_out, &self.inp, ne as u32, 0, batch)?;

            // 2. MLA Attention
            self.norm_q8(
                &self.inp,
                &l.attn_norm,
                &self.normed,
                ne as u32,
                batch,
                c.eps,
                l.wq_a.ty.uses_q8_act() || l.wkv_a.ty.uses_q8_act(),
            )?;
            self.qmm_mat(&l.wq_a, &self.normed, &self.q_a, batch, false)?;
            self.qmm_mat(&l.wkv_a, &self.normed, &self.kv_raw, batch, false)?;
            self.norm_q8(
                &self.q_a,
                &l.q_a_norm,
                &self.q_an,
                c.q_rank as u32,
                batch,
                c.eps,
                l.wq_b.ty.uses_q8_act(),
            )?;
            self.moe.rms_norm_strided(
                s,
                &self.kv_raw,
                0,
                hd as u32,
                &l.kv_a_norm,
                &self.kv_raw,
                0,
                hd as u32,
                latent as u32,
                batch,
                c.eps,
            )?;
            self.qmm_mat(&l.wq_b, &self.q_an, &self.q_full, batch, false)?;

            let kv_layer_off = (li * self.max_ctx * (hd / 2)) as u32;
            self.moe.rope_yarn_mla(
                s,
                &self.q_full,
                &self.kv_raw,
                &self.kv_cache,
                meta,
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
            )?;

            if bs == 1 {
                self.moe.qmv_id_batch(
                    s,
                    l.wk_b.ty,
                    &l.wk_b.buf,
                    &self.iq_tbl,
                    &self.head_ids,
                    0,
                    nh as u32,
                    &self.q_full,
                    0,
                    c.key_dim as u32,
                    &self.q_lat,
                    0,
                    l.wk_b.k,
                    l.wk_b.m,
                    l.wk_b.slice_bytes,
                )?;
            } else {
                self.moe.qmm_grouped(
                    s,
                    l.wk_b.ty,
                    &l.wk_b.buf,
                    &self.iq_tbl,
                    l.wk_b.slice_bytes,
                    &self.q_full,
                    0,
                    c.key_dim as u32,
                    1,
                    &self.q_lat,
                    0,
                    l.wk_b.k,
                    l.wk_b.m,
                    nh as u32,
                    None,
                    batch,
                )?;
            }

            self.moe.mla_attn(
                s,
                &self.q_lat,
                &self.q_full,
                &self.kv_cache,
                &self.attn_lat,
                &self.split_buf,
                meta,
                nh as u32,
                c.key_dim as u32,
                nope as u32,
                n_rot as u32,
                latent as u32,
                pos0 as u32,
                kv_layer_off,
                kq_scale,
                batch,
            )?;

            if bs == 1 {
                self.kernels
                    .quant_q8(s, &self.attn_lat, &self.xq, &self.xsc, (nh as u32 * latent as u32) / 32)?;
                if !self.moe.qmv_id_q8_batch(
                    s,
                    l.wv_b.ty,
                    &l.wv_b.buf,
                    &self.xq,
                    &self.xsc,
                    &self.iq_tbl,
                    &self.head_ids,
                    0,
                    nh as u32,
                    &self.val_all,
                    0,
                    l.wv_b.k,
                    l.wv_b.m,
                    l.wv_b.slice_bytes,
                    (latent / 32) as u32,
                )? {
                    self.moe.qmv_id_batch(
                        s,
                        l.wv_b.ty,
                        &l.wv_b.buf,
                        &self.iq_tbl,
                        &self.head_ids,
                        0,
                        nh as u32,
                        &self.attn_lat,
                        0,
                        latent as u32,
                        &self.val_all,
                        0,
                        l.wv_b.k,
                        l.wv_b.m,
                        l.wv_b.slice_bytes,
                    )?;
                }
            } else {
                self.kernels
                    .quant_q8(s, &self.attn_lat, &self.xq, &self.xsc, (batch * nh as u32 * latent as u32) / 32)?;
                if !self.moe.qmm_grouped_q8(
                    s,
                    l.wv_b.ty,
                    &l.wv_b.buf,
                    &self.xq,
                    &self.xsc,
                    &self.iq_tbl,
                    l.wv_b.slice_bytes,
                    1,
                    &self.val_all,
                    0,
                    l.wv_b.k,
                    l.wv_b.m,
                    nh as u32,
                    None,
                    batch,
                )? {
                    self.moe.qmm_grouped(
                        s,
                        l.wv_b.ty,
                        &l.wv_b.buf,
                        &self.iq_tbl,
                        l.wv_b.slice_bytes,
                        &self.attn_lat,
                        0,
                        latent as u32,
                        1,
                        &self.val_all,
                        0,
                        l.wv_b.k,
                        l.wv_b.m,
                        nh as u32,
                        None,
                        batch,
                    )?;
                }
            }

            self.qmm_mat(&l.wo, &self.val_all, &self.block_out, batch, true)?;
            self.moe
                .hc_mix(s, st_cur, &self.block_out, &self.hc_out, st_nxt, ne as u32, 1, batch)?;
            cur_a = !cur_a;

            // 3. HC pre (FFN)
            let (st_cur, st_nxt) = if cur_a {
                (&self.streams_a, &self.streams_b)
            } else {
                (&self.streams_b, &self.streams_a)
            };
            self.moe
                .rms_norm_long(s, st_cur, &self.ones, &self.streams_norm, (4 * ne) as u32, batch, c.eps)?;
            self.qmm_mat(&l.hc_ffn_fn, &self.streams_norm, &self.hc_mixes, batch, true)?;
            self.moe.hc_sinkhorn(
                s,
                &self.hc_mixes,
                &l.hc_ffn_params,
                &self.hc_out,
                c.hc_iters as u32,
                c.hc_eps,
                batch,
            )?;
            self.moe
                .hc_mix(s, st_cur, &self.block_out, &self.hc_out, &self.inp, ne as u32, 0, batch)?;
            let ffn_need_q8 = match &l.ffn {
                XingHipFfn::Dense { gate, up, .. } => gate.ty.uses_q8_act() || up.ty.uses_q8_act(),
                XingHipFfn::Moe {
                    gate_inp, gate_sh, up_sh, ..
                } => gate_inp.ty.uses_q8_act() || gate_sh.ty.uses_q8_act() || up_sh.ty.uses_q8_act(),
            };
            self.norm_q8(&self.inp, &l.ffn_norm, &self.normed, ne as u32, batch, c.eps, ffn_need_q8)?;

            // 4. Dense or MoE FFN
            match &l.ffn {
                XingHipFfn::Dense { gate, up, down } => {
                    self.qmm_mat(gate, &self.normed, &self.ffn_g, batch, false)?;
                    self.qmm_mat(up, &self.normed, &self.ffn_u, batch, false)?;
                    self.swiglu_maybe_q8(
                        &self.ffn_g,
                        &self.ffn_u,
                        &self.ffn_a,
                        batch * c.n_ff_dense as u32,
                        down.ty.uses_q8_act(),
                    )?;
                    self.qmm_mat(down, &self.ffn_a, &self.block_out, batch, false)?;
                }
                XingHipFfn::Moe {
                    gate_inp,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    gate_sh,
                    up_sh,
                    down_sh,
                    cache,
                } => {
                    let sh_off = bs * c.n_used * c.n_ff_exp;
                    let sh_bytes = sh_off * 4;
                    let sh_len = bs * c.n_ff_exp * 4;
                    let bg_sh = self.ffn_g.sub_buffer(sh_bytes, sh_len)?;
                    let bu_sh = self.ffn_u.sub_buffer(sh_bytes, sh_len)?;
                    let ba_sh = self.ffn_a.sub_buffer(sh_bytes, sh_len)?;

                    self.qmm_mat(gate_inp, &self.normed, &self.router_logits, batch, false)?;
                    self.qmm_mat(gate_sh, &self.normed, &bg_sh, batch, false)?;
                    self.qmm_mat(up_sh, &self.normed, &bu_sh, batch, false)?;

                    let (bias_buf, has_bias) = match exp_probs_b {
                        Some(b) => (b, true),
                        None => (&self.dummy_bias, false),
                    };
                    let n_used = c.n_used as u32;
                    self.moe.moe_topk(
                        s,
                        &self.router_logits,
                        bias_buf,
                        &self.top_ids,
                        &self.top_w,
                        c.n_expert as u32,
                        n_used,
                        has_bias,
                        c.exp_weights_norm,
                        c.exp_weights_scale,
                        batch,
                    )?;
                    self.swiglu_maybe_q8(&bg_sh, &bu_sh, &ba_sh, batch * c.n_ff_exp as u32, down_sh.ty.uses_q8_act())?;
                    self.qmm_mat(down_sh, &ba_sh, &self.block_out, batch, false)?;

                    if bs == 1 {
                        // Host-resident experts decode through the VRAM cache.
                        let cached = cache.as_ref().filter(|ca| n_used <= ca.slots);
                        if let Some(ca) = cached {
                            ca.record(
                                s,
                                &self.moe,
                                &self.top_ids,
                                &self.cache_slot_ids,
                                &self.cache_misses,
                                n_used,
                                c.n_expert as u32,
                                &[&gate_exps.buf, &up_exps.buf, &down_exps.buf],
                                &[gate_exps.slice_bytes, up_exps.slice_bytes, down_exps.slice_bytes],
                            )?;
                        }
                        let (ids, gbuf, ubuf, dbuf) = match cached {
                            Some(ca) => (&self.cache_slot_ids, &ca.bufs[0], &ca.bufs[1], &ca.bufs[2]),
                            None => (&self.top_ids, &gate_exps.buf, &up_exps.buf, &down_exps.buf),
                        };
                        self.kernels.quant_q8(s, &self.normed, &self.xq, &self.xsc, (ne / 32) as u32)?;
                        if !self.moe.qmv_id_q8_batch(
                            s,
                            gate_exps.ty,
                            gbuf,
                            &self.xq,
                            &self.xsc,
                            &self.iq_tbl,
                            ids,
                            0,
                            n_used,
                            &self.ffn_g,
                            0,
                            gate_exps.k,
                            gate_exps.m,
                            gate_exps.slice_bytes,
                            0,
                        )? {
                            self.moe.qmv_id_batch(
                                s,
                                gate_exps.ty,
                                gbuf,
                                &self.iq_tbl,
                                ids,
                                0,
                                n_used,
                                &self.normed,
                                0,
                                0,
                                &self.ffn_g,
                                0,
                                gate_exps.k,
                                gate_exps.m,
                                gate_exps.slice_bytes,
                            )?;
                        }
                        if !self.moe.qmv_id_q8_batch(
                            s,
                            up_exps.ty,
                            ubuf,
                            &self.xq,
                            &self.xsc,
                            &self.iq_tbl,
                            ids,
                            0,
                            n_used,
                            &self.ffn_u,
                            0,
                            up_exps.k,
                            up_exps.m,
                            up_exps.slice_bytes,
                            0,
                        )? {
                            self.moe.qmv_id_batch(
                                s,
                                up_exps.ty,
                                ubuf,
                                &self.iq_tbl,
                                ids,
                                0,
                                n_used,
                                &self.normed,
                                0,
                                0,
                                &self.ffn_u,
                                0,
                                up_exps.k,
                                up_exps.m,
                                up_exps.slice_bytes,
                            )?;
                        }
                        self.swiglu_maybe_q8(&self.ffn_g, &self.ffn_u, &self.ffn_a, n_used * c.n_ff_exp as u32, true)?;
                        if !self.moe.qmv_id_q8_batch(
                            s,
                            down_exps.ty,
                            dbuf,
                            &self.xq,
                            &self.xsc,
                            &self.iq_tbl,
                            ids,
                            0,
                            n_used,
                            &self.moe_tmp,
                            0,
                            down_exps.k,
                            down_exps.m,
                            down_exps.slice_bytes,
                            (c.n_ff_exp / 32) as u32,
                        )? {
                            self.moe.qmv_id_batch(
                                s,
                                down_exps.ty,
                                dbuf,
                                &self.iq_tbl,
                                ids,
                                0,
                                n_used,
                                &self.ffn_a,
                                0,
                                c.n_ff_exp as u32,
                                &self.moe_tmp,
                                0,
                                down_exps.k,
                                down_exps.m,
                                down_exps.slice_bytes,
                            )?;
                        }
                    } else {
                        let n_entries = batch * n_used;
                        let n_exp = c.n_expert as u32;
                        let (wg_buf, wu_buf, wd_buf) = match &self.moe_stage {
                            Some(st) if gate_exps.in_gtt && bs >= 32 => {
                                st[0].copy_from_at_async(0, &gate_exps.buf, 0, gate_exps.slice_bytes as usize * c.n_expert, s)?;
                                st[1].copy_from_at_async(0, &up_exps.buf, 0, up_exps.slice_bytes as usize * c.n_expert, s)?;
                                st[2].copy_from_at_async(0, &down_exps.buf, 0, down_exps.slice_bytes as usize * c.n_expert, s)?;
                                (&st[0], &st[1], &st[2])
                            }
                            _ => (&gate_exps.buf, &up_exps.buf, &down_exps.buf),
                        };
                        self.moe.moe_group(s, &self.top_ids, &self.moe_list, n_entries, n_exp, batch)?;
                        self.kernels
                            .quant_q8(s, &self.normed, &self.xq, &self.xsc, (batch * ne as u32) / 32)?;
                        if !self.moe.qmm_grouped_q8(
                            s,
                            gate_exps.ty,
                            wg_buf,
                            &self.xq,
                            &self.xsc,
                            &self.iq_tbl,
                            gate_exps.slice_bytes,
                            n_used,
                            &self.ffn_g,
                            0,
                            gate_exps.k,
                            gate_exps.m,
                            n_exp,
                            Some(&self.moe_list),
                            batch,
                        )? {
                            self.moe.qmm_grouped(
                                s,
                                gate_exps.ty,
                                wg_buf,
                                &self.iq_tbl,
                                gate_exps.slice_bytes,
                                &self.normed,
                                0,
                                ne as u32,
                                n_used,
                                &self.ffn_g,
                                0,
                                gate_exps.k,
                                gate_exps.m,
                                n_exp,
                                Some(&self.moe_list),
                                batch,
                            )?;
                        }
                        if !self.moe.qmm_grouped_q8(
                            s,
                            up_exps.ty,
                            wu_buf,
                            &self.xq,
                            &self.xsc,
                            &self.iq_tbl,
                            up_exps.slice_bytes,
                            n_used,
                            &self.ffn_u,
                            0,
                            up_exps.k,
                            up_exps.m,
                            n_exp,
                            Some(&self.moe_list),
                            batch,
                        )? {
                            self.moe.qmm_grouped(
                                s,
                                up_exps.ty,
                                wu_buf,
                                &self.iq_tbl,
                                up_exps.slice_bytes,
                                &self.normed,
                                0,
                                ne as u32,
                                n_used,
                                &self.ffn_u,
                                0,
                                up_exps.k,
                                up_exps.m,
                                n_exp,
                                Some(&self.moe_list),
                                batch,
                            )?;
                        }
                        self.ops
                            .swiglu(s, &self.ffn_g, &self.ffn_u, &self.ffn_a, n_entries * c.n_ff_exp as u32)?;
                        self.kernels
                            .quant_q8(s, &self.ffn_a, &self.xq, &self.xsc, (n_entries * c.n_ff_exp as u32) / 32)?;
                        if !self.moe.qmm_grouped_q8(
                            s,
                            down_exps.ty,
                            wd_buf,
                            &self.xq,
                            &self.xsc,
                            &self.iq_tbl,
                            down_exps.slice_bytes,
                            1,
                            &self.moe_tmp,
                            0,
                            down_exps.k,
                            down_exps.m,
                            n_exp,
                            Some(&self.moe_list),
                            batch,
                        )? {
                            self.moe.qmm_grouped(
                                s,
                                down_exps.ty,
                                wd_buf,
                                &self.iq_tbl,
                                down_exps.slice_bytes,
                                &self.ffn_a,
                                0,
                                c.n_ff_exp as u32,
                                1,
                                &self.moe_tmp,
                                0,
                                down_exps.k,
                                down_exps.m,
                                n_exp,
                                Some(&self.moe_list),
                                batch,
                            )?;
                        }
                    }
                    self.moe.add_scaled_id(
                        s,
                        &self.block_out,
                        0,
                        &self.moe_tmp,
                        0,
                        &self.top_w,
                        ne as u32,
                        0,
                        n_used,
                        false,
                        batch,
                    )?;
                }
            }
            self.moe
                .hc_mix(s, st_cur, &self.block_out, &self.hc_out, st_nxt, ne as u32, 1, batch)?;
            cur_a = !cur_a;
        }

        let st_final = if cur_a { &self.streams_a } else { &self.streams_b };
        if out.logits || out.hidden || argmax {
            let last_st = st_final.sub_buffer((bs - 1) * 4 * ne * 4, 4 * ne * 4)?;
            self.moe
                .hc_mix(s, &last_st, &self.block_out, &self.hc_out, &self.inp, ne as u32, 2, 1)?;
            self.kernels
                .rms_norm(s, &self.inp, &self.out_norm, &self.hidden_buf, ne as u32, 1, c.eps)?;
        }
        if out.logits || argmax {
            self.qmm_mat(&self.output, &self.hidden_buf, &self.logits_buf, 1, true)?;
        }
        if argmax {
            self.ops.argmax_at(
                s,
                &self.logits_buf,
                0,
                &self.argmax_pv,
                &self.argmax_pi,
                &self.argmax_out,
                0,
                c.n_vocab as u32,
            )?;
        }
        Ok(())
    }

    fn run_chunk(&mut self, chunk: &[u32], pos0: usize, out: Out, argmax: bool) -> Result<Option<u32>, EngineError> {
        let bs = chunk.len();
        if pos0 + bs > self.max_ctx {
            return Err(EngineError::Context(format!("pos {} >= max_ctx {}", pos0 + bs - 1, self.max_ctx)));
        }
        let ne = self.cfg.n_embd;
        let rb = self.embd.row_bytes();
        let emb_raw = self.g.tensor_data(&self.embd);
        let mut streams = vec![0f32; bs * 4 * ne];
        let mut emb = vec![0f32; ne];
        for (t, &tok) in chunk.iter().enumerate() {
            let r = tok as usize;
            dequantize_row(self.embd.ty, &emb_raw[r * rb..(r + 1) * rb], &mut emb, ne);
            for h in 0..4 {
                let dst = (t * 4 + h) * ne;
                streams[dst..dst + ne].copy_from_slice(&emb);
            }
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.streams_a.upload_at(0, bytemuck::cast_slice(&streams)).map_err(map_e)?;

        // The kernel profiler synchronizes after every launch, which cannot be captured into a graph.
        let use_graph = std::env::var_os("OCAK_HIP_PROFILE").is_none();
        if bs == 1 && argmax {
            let meta = [pos0 as u32];
            self.step_meta.upload_at(0, bytemuck::cast_slice(&meta)).map_err(map_e)?;
            if !use_graph {
                // Profiling: run the graph path's kernels (step-meta variants) directly, without capture.
                self.record_chunk(
                    1,
                    0,
                    Out {
                        logits: false,
                        hidden: false,
                    },
                    true,
                    true,
                )
                .map_err(map_e)?;
            } else if self.graph_argmax.is_none() {
                let g = self
                    .stream
                    .capture_graph(|_| {
                        self.record_chunk(
                            1,
                            0,
                            Out {
                                logits: false,
                                hidden: false,
                            },
                            true,
                            true,
                        )
                    })
                    .map_err(map_e)?;
                self.graph_argmax = Some(g);
            }
            if use_graph {
                self.graph_argmax.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
            }
        } else if bs == 1 && out.logits && !out.hidden {
            let meta = [pos0 as u32];
            self.step_meta.upload_at(0, bytemuck::cast_slice(&meta)).map_err(map_e)?;
            if !use_graph {
                self.record_chunk(
                    1,
                    0,
                    Out {
                        logits: true,
                        hidden: false,
                    },
                    false,
                    true,
                )
                .map_err(map_e)?;
            } else if self.graph_logits.is_none() {
                let g = self
                    .stream
                    .capture_graph(|_| {
                        self.record_chunk(
                            1,
                            0,
                            Out {
                                logits: true,
                                hidden: false,
                            },
                            false,
                            true,
                        )
                    })
                    .map_err(map_e)?;
                self.graph_logits = Some(g);
            }
            if use_graph {
                self.graph_logits.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
            }
        } else {
            self.record_chunk(bs, pos0, out, argmax, false).map_err(map_e)?;
        }

        if argmax {
            self.stream.synchronize().map_err(map_e)?;
            let mut idx = [0u32; 1];
            self.argmax_out.download(bytemuck::cast_slice_mut(&mut idx)).map_err(map_e)?;
            return Ok(Some(idx[0]));
        }
        self.stream.synchronize().map_err(map_e)?;
        if out.hidden {
            self.hidden_buf
                .download(bytemuck::cast_slice_mut(&mut self.hidden))
                .map_err(map_e)?;
        }
        if out.logits {
            self.logits_buf
                .download(bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(map_e)?;
        }
        Ok(None)
    }
}

impl Executor for XingHipExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for l in &self.layers {
            if let XingHipFfn::Moe { cache: Some(ca), .. } = &l.ffn {
                ca.add_to(&mut t, self.cfg.n_expert);
                any = true;
            }
        }
        any.then_some(t)
    }

    fn name(&self) -> String {
        format!("HIP ({}, {}, xing4_0)", self.ctx.info.name, self.ctx.info.gfx_arch)
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.run_chunk(&[token], pos, out, false).map(|_| ())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        self.run_chunk(
            &[token],
            pos,
            Out {
                logits: false,
                hidden: false,
            },
            true,
        )
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + XING_HIP_PREFILL_BATCH).min(tokens.len());
            let is_last = end == tokens.len();
            self.run_chunk(
                &tokens[offset..end],
                pos0 + offset,
                if is_last {
                    out
                } else {
                    Out {
                        logits: false,
                        hidden: false,
                    }
                },
                false,
            )?;
            offset = end;
        }
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}
