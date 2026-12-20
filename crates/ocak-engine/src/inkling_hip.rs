//! Native AMD HIP executor (`InklingHipExec`) for `inkling2_loop` (`Inkling-2-Mini`, 26.4B
//! looped MoE): 24 physical layers with middle 12 looped 3x (48 logical visits), depth-wise
//! attention residuals (`inkling_mix`), cross-pass loop controllers (`inkling_ctrl`), causal
//! ShortConv (`inkling_conv`), relative-position clipped attention (`inkling_attn`), and
//! 128-expert / 8-active NVFP4 MoE (`situ_id`, `qmv_id_batch`, `qmm_grouped`).
use crate::exec::{EngineError, Executor, Out};
use crate::hip_exec::hip_wtype;
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use ocak_hip::{HipBuffer, HipContext, HipDenseOps, HipGraphExec, HipIqKernels, HipKernels, HipMoeOps, HipStream, HipWType};
use std::sync::Arc;

/// Prefill chunk (tokens per batched forward). Every chunk re-stages each host-resident expert layer
/// over PCIe, so larger chunks prefill faster (512: +43% on a 3.2k prompt; 1024 is slower again) but
/// cost scratch VRAM and ring slots. `OCAK_HIP_INK_PB` overrides the default; when the scratch does not
/// fit, loading falls back to `INK_HIP_PB_MIN`.
const INK_HIP_PB_DEFAULT: usize = 512;
const INK_HIP_PB_MIN: usize = 256;
static INK_HIP_PB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(INK_HIP_PB_MIN);

fn ink_hip_pb() -> usize {
    INK_HIP_PB.load(std::sync::atomic::Ordering::Relaxed)
}

struct HipMat {
    buf: HipBuffer,
    ty: HipWType,
    k: u32,
    m: u32,
    slice_bytes: u64,
    in_gtt: bool,
}

struct InkHipLoop {
    msg_query: HipBuffer,
    ctrl_down: [HipMat; 4],
    ctrl_gain: [HipMat; 4],
    ctrl_forget: [HipMat; 4],
}

struct InkHipPhys {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    n_extent: usize,
    wq: HipMat,
    wk: HipMat,
    wv: HipMat,
    wo: HipMat,
    wqkv_gate: HipMat,
    attn_q_clip: HipBuffer,
    attn_sink_proj: HipMat,
    attn_rel: HipMat,
    attn_rel_bias: HipBuffer,
    attn_rel_clip: HipBuffer,
    attn_k_conv: HipBuffer,
    attn_v_conv: HipBuffer,
    attn_post_conv: HipBuffer,
    ffn_post_conv: HipBuffer,
    attn_norm: Option<HipBuffer>,
    attn_q_inp_norm: Option<HipBuffer>,
    attn_k_inp_norm: Option<HipBuffer>,
    attn_v_inp_norm: Option<HipBuffer>,
    attn_k_conv_proj: Option<HipMat>,
    attn_v_conv_proj: Option<HipMat>,
    attn_res_query: Option<HipBuffer>,
    ffn_res_query: HipBuffer,
    ffn_norm: HipBuffer,
    ffn_gate_inp: HipMat,
    exp_probs_b: Option<HipBuffer>,
    gu_exps: HipMat,
    dn_exps: HipMat,
    /// VRAM LRU cache of this layer's experts (gate-up, down) for decoding when they live in host memory.
    cache: Option<crate::expert_cache::HipExpertCache>,
    gu_scale: HipBuffer,
    dn_scale: HipBuffer,
}

pub struct InklingHipExec {
    gguf: Arc<GgufFile>,
    ctx: Arc<HipContext>,
    stream: HipStream,
    kernels: HipKernels,
    iq_kernels: HipIqKernels,
    iq_tbl: HipBuffer,
    ops: HipDenseOps,
    moe: HipMoeOps,
    n_phys: usize,
    core_start: usize,
    core_end: usize,
    n_passes: usize,
    n_embd: usize,
    n_ff_exp: usize,
    head_dim: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_rel: usize,
    n_swa: usize,
    n_conv: usize,
    block_size: usize,
    n_vocab_unpadded: usize,
    eps: f32,
    qk_clip: f32,
    rel_clip: f32,
    log_scale_floor: f32,
    log_scale_alpha: f32,
    exp_w_scale: f32,
    situ_beta: f32,
    situ_lin_beta: f32,
    softcap: f32,
    max_ctx: usize,
    kv_dim: usize,
    ctrl_rank: u32,
    tok_embd: TensorInfo,
    tok_embd_ty: GgmlType,
    tok_norm: HipBuffer,
    output_norm: HipBuffer,
    output_res_query: HipBuffer,
    output_w: HipMat,
    phys: Vec<InkHipPhys>,
    loops: Vec<InkHipLoop>,
    // Recurrent KV & conv history
    slot_caps: Vec<u32>,
    slot_kv_offsets: Vec<u32>,
    k_cache: HipBuffer,
    v_cache: HipBuffer,
    k_hist: HipBuffer,
    v_hist: HipBuffer,
    attn_post_hist: HipBuffer,
    ffn_post_hist: HipBuffer,
    // Scratch buffers (sized for INK_HIP_PB)
    ones: HipBuffer,
    dummy_dyn: HipBuffer,
    dummy_bias: HipBuffer,
    cur: HipBuffer,
    inp_sa: HipBuffer,
    prelude_cur: HipBuffer,
    bank_out: HipBuffer,
    ffn_inp: HipBuffer,
    blocks_norm: HipBuffer,
    bank_norm: HipBuffer,
    inputs_buf: HipBuffer,
    in_norm_buf: HipBuffer,
    msgs_buf: HipBuffer,
    ctrl_cat: HipBuffer,
    ctrl_gate: HipBuffer,
    ctrl_gf: HipBuffer,
    proj_buf: HipBuffer,
    k_conv_buf: HipBuffer,
    v_conv_buf: HipBuffer,
    attn_cat: HipBuffer,
    o_proj: HipBuffer,
    x_moe: HipBuffer,
    router_logits: HipBuffer,
    top_ids: HipBuffer,
    top_w: HipBuffer,
    moe_list: HipBuffer,
    moe_gu: HipBuffer,
    moe_mid: HipBuffer,
    moe_tmp: HipBuffer,
    moe_out: HipBuffer,
    moe_stage: Option<(HipBuffer, HipBuffer)>,
    /// Expert-cache scratch: slot per routed id, and the (expert, slot) list of misses.
    cache_slot_ids: HipBuffer,
    cache_misses: HipBuffer,
    xq: HipBuffer,
    xsc: HipBuffer,
    /// True when `xq`/`xsc` hold the Q8 form of the current `qmm_mat` input (a float weight skips quantizing).
    xq_valid: std::sync::atomic::AtomicBool,
    split_buf: HipBuffer,
    hidden_buf: HipBuffer,
    logits_buf: HipBuffer,
    argmax_pv: HipBuffer,
    argmax_pi: HipBuffer,
    argmax_out: HipBuffer,
    step_meta: HipBuffer,
    /// Split-K decode attention partials (m, l, acc[128]) per split and head.
    attn_part: HipBuffer,
    graph_argmax: Option<HipGraphExec>,
    graph_logits: Option<HipGraphExec>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

fn req(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("missing inkling tensor {name}")))
}

fn upload_mat(ctx: &Arc<HipContext>, g: &GgufFile, name: &str, prefer_vram: bool) -> Result<HipMat, EngineError> {
    let ti = req(g, name)?;
    let ty = hip_wtype(ti.ty)?;
    let k = ti.ne[0] as u32;
    let m = ti.ne[1].max(1) as u32;
    let slice_bytes = (ti.row_bytes() * m as usize) as u64;
    let data = g.tensor_data(&ti);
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

fn proj_total(p: &InkHipPhys) -> usize {
    p.wq.m as usize
        + p.wk.m as usize
        + p.wv.m as usize
        + p.attn_rel.m as usize
        + p.attn_sink_proj.m as usize
        + p.wqkv_gate.m as usize
        + p.attn_k_conv_proj.as_ref().map_or(0, |w| w.m as usize)
        + p.attn_v_conv_proj.as_ref().map_or(0, |w| w.m as usize)
}

impl InklingHipExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize, n_cpu_moe: usize) -> Result<Self, EngineError> {
        use std::sync::atomic::Ordering::Relaxed;
        let want = std::env::var("OCAK_HIP_INK_PB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(INK_HIP_PB_DEFAULT, |v| v.clamp(64, 2048) / 64 * 64);
        INK_HIP_PB.store(want, Relaxed);
        match Self::new_impl(Arc::clone(&g), max_ctx, n_cpu_moe) {
            Err(e) if want > INK_HIP_PB_MIN => {
                eprintln!("ocak: inkling HIP: {want}-token prefill chunks do not fit ({e}); using {INK_HIP_PB_MIN}");
                INK_HIP_PB.store(INK_HIP_PB_MIN, Relaxed);
                Self::new_impl(g, max_ctx, n_cpu_moe)
            }
            r => r,
        }
    }

    fn new_impl(g: Arc<GgufFile>, max_ctx: usize, n_cpu_moe: usize) -> Result<Self, EngineError> {
        let req_u = |s: &str| {
            g.arch_u64(s)
                .ok_or_else(|| EngineError::Unsupported(format!("missing inkling2_loop.{s}")))
        };
        let n_phys = req_u("block_count")? as usize;
        let core_start = req_u("loop.start")? as usize;
        let core_end = req_u("loop.end")? as usize;
        let n_passes = req_u("loop.count")? as usize;
        let n_slot = n_phys + (n_passes - 1) * (core_end - core_start);
        let n_embd = req_u("embedding_length")? as usize;
        let n_ff_exp = g
            .arch_u64("expert_feed_forward_length")
            .or_else(|| g.arch_u64("feed_forward_length"))
            .unwrap_or(1152) as usize;
        let head_dim = g.arch_u64("attention.key_length").unwrap_or(128) as usize;
        let n_expert = req_u("expert_count")? as usize;
        let n_expert_used = req_u("expert_used_count")? as usize;
        let n_rel = g.arch_u64("attention.relative_length").unwrap_or(16) as usize;
        if head_dim != 128 || n_rel > 32 || n_embd > 4096 {
            return Err(EngineError::Unsupported(format!(
                "inkling HIP requires head_dim==128, n_rel<=32, n_embd<=4096 (got {head_dim}, {n_rel}, {n_embd})"
            )));
        }
        let n_rel_ext = g.arch_u64("attention.relative_extent").unwrap_or(1024) as usize;
        let n_swa = g.arch_u64("attention.sliding_window").unwrap_or(1024) as usize;
        let n_conv = g.arch_u64("shortconv.l_cache").unwrap_or(4) as usize;
        let block_size = g.arch_u64("attn_res.block_size").unwrap_or(6) as usize;
        let n_vocab_padded = g.arch_u64("vocab_size").unwrap_or(201024) as usize;
        let n_vocab_unpadded = g.arch_u64("vocab_size_unpadded").unwrap_or(n_vocab_padded as u64) as usize;
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let qk_clip = g.arch_f64("attention.qk_clip").unwrap_or(22.627417) as f32;
        let rel_clip = g.arch_f64("attention.relative_clip").unwrap_or(8.0) as f32;
        let log_scale_floor = g.arch_u64("attention.log_scale_floor").unwrap_or(8192) as f32;
        let log_scale_alpha = g.arch_f64("attention.log_scale_alpha").unwrap_or(0.1) as f32;
        let exp_w_scale = g.arch_f64("expert_weights_scale").unwrap_or(8.0) as f32;
        let situ_beta = g.arch_f64("activation.situ_beta").unwrap_or(4.0) as f32;
        let situ_lin_beta = g.arch_f64("activation.situ_linear_beta").unwrap_or(25.0) as f32;
        let softcap = g.arch_f64("final_logit_softcapping").unwrap_or(30.0) as f32;

        let head_arr = g
            .ints("inkling2_loop.attention.head_count")
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![24; n_phys]);
        let kv_arr = g
            .ints("inkling2_loop.attention.head_count_kv")
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![8; n_phys]);
        let swa_arr = g
            .ints("inkling2_loop.attention.sliding_window_pattern")
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![1; n_phys]);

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
        let mk_f32 = |n: usize| ctx.alloc_buffer(n.max(1) * 4).map_err(map_e);
        let up_f32 = |v: &[f32]| ctx.buffer_from_slice(v).map_err(map_e);
        let up_t_f32 = |name: &str| -> Result<HipBuffer, EngineError> {
            let ti = req(&g, name)?;
            up_f32(&g.tensor_to_f32(&ti))
        };

        let tok_embd = req(&g, "token_embd.weight")?;
        let tok_embd_ty = tok_embd.ty;
        let tok_norm = up_t_f32("token_embd_norm.weight")?;
        let output_norm = up_t_f32("output_norm.weight")?;
        let output_res_query = up_t_f32("output_res_query.weight")?;
        let output_w = upload_mat(&ctx, &g, "output.weight", true)?;

        // Upload loop controller layers (small, keep in VRAM)
        let mut loops = Vec::with_capacity(core_end - core_start);
        for ip in core_start..core_end {
            let msg_query = up_t_f32(&format!("blk.{ip}.loop_msg_query.weight"))?;
            let names = ["q", "k", "v", "ffn"];
            let mut down = Vec::with_capacity(4);
            let mut gain = Vec::with_capacity(4);
            let mut forget = Vec::with_capacity(4);
            for nm in names {
                down.push(upload_mat(&ctx, &g, &format!("blk.{ip}.loop_{nm}_ctrl_down.weight"), true)?);
                gain.push(upload_mat(&ctx, &g, &format!("blk.{ip}.loop_{nm}_ctrl_gain.weight"), true)?);
                forget.push(upload_mat(&ctx, &g, &format!("blk.{ip}.loop_{nm}_ctrl_forget.weight"), true)?);
            }
            loops.push(InkHipLoop {
                msg_query,
                ctrl_down: down.try_into().ok().unwrap(),
                ctrl_gain: gain.try_into().ok().unwrap(),
                ctrl_forget: forget.try_into().ok().unwrap(),
            });
        }
        let ctrl_rank = loops.first().map_or(128, |l| l.ctrl_down[0].m);

        // Priority order for MoE VRAM placement: 3x-looped core FIRST, then prelude/postlude.
        // Host-resident layers get a VRAM expert cache; fewer layers stay fully resident (same total VRAM).
        let (vram_moe_limit, cache_slots) = crate::expert_cache::plan(
            true,
            crate::expert_cache::TARGET_INKLING,
            n_phys,
            n_phys.saturating_sub(n_cpu_moe),
            n_expert,
            n_expert_used,
            None,
        );
        if cache_slots > 0 {
            eprintln!(
                "ocak: inkling HIP expert cache: {} layers with {cache_slots} of {n_expert} experts in VRAM, {vram_moe_limit} layers fully resident",
                n_phys - vram_moe_limit
            );
        }
        let cache_slot_ids = ctx
            .alloc_buffer(crate::expert_cache::MAX_IDS * 4)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let cache_misses = ctx
            .alloc_buffer((1 + 2 * crate::expert_cache::MAX_IDS) * 4)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let mut in_vram_plan = vec![false; n_phys];
        let mut planned = 0usize;
        for i in (core_start..core_end).chain(0..core_start).chain(core_end..n_phys) {
            if planned < vram_moe_limit {
                in_vram_plan[i] = true;
                planned += 1;
            }
        }

        // Reserve 2 VRAM staging buffers for GTT experts during prefill.
        let max_gu_bytes = (0..n_phys)
            .filter_map(|i| g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")))
            .map(|t| t.n_bytes as usize)
            .max()
            .unwrap_or(4);
        let max_dn_bytes = (0..n_phys)
            .filter_map(|i| g.tensor(&format!("blk.{i}.ffn_down_exps.weight")))
            .map(|t| t.n_bytes as usize)
            .max()
            .unwrap_or(4);
        let moe_stage = if n_cpu_moe > 0 {
            match (ctx.alloc_buffer(max_gu_bytes), ctx.alloc_buffer(max_dn_bytes)) {
                (Ok(a), Ok(b)) => Some((a, b)),
                _ => None,
            }
        } else {
            None
        };

        let mut vram_moe = 0usize;
        let mut gtt_moe = 0usize;
        let mut phys = Vec::with_capacity(n_phys);
        for i in 0..n_phys {
            let is_swa = swa_arr.get(i).copied().unwrap_or(1) != 0;
            let n_head = head_arr.get(i).copied().unwrap_or(24) as usize;
            let n_head_kv = kv_arr.get(i).copied().unwrap_or(8) as usize;
            let n_extent = if is_swa { n_swa } else { n_rel_ext };

            let wq = upload_mat(&ctx, &g, &format!("blk.{i}.attn_q.weight"), true)?;
            let wk = upload_mat(&ctx, &g, &format!("blk.{i}.attn_k.weight"), true)?;
            let wv = upload_mat(&ctx, &g, &format!("blk.{i}.attn_v.weight"), true)?;
            let wo = upload_mat(&ctx, &g, &format!("blk.{i}.attn_output.weight"), true)?;
            let wqkv_gate = upload_mat(&ctx, &g, &format!("blk.{i}.attn_gate.weight"), true)?;
            let attn_q_clip = up_t_f32(&format!("blk.{i}.attn_q_clip.weight"))?;
            let attn_sink_proj = upload_mat(&ctx, &g, &format!("blk.{i}.attn_sink_proj.weight"), true)?;
            let attn_rel = upload_mat(&ctx, &g, &format!("blk.{i}.attn_rel.weight"), true)?;
            let attn_rel_bias = up_t_f32(&format!("blk.{i}.attn_rel_bias.weight"))?;
            let attn_rel_clip = up_t_f32(&format!("blk.{i}.attn_rel_clip.weight"))?;
            let attn_k_conv = up_t_f32(&format!("blk.{i}.attn_k_conv.weight"))?;
            let attn_v_conv = up_t_f32(&format!("blk.{i}.attn_v_conv.weight"))?;
            let attn_post_conv = up_t_f32(&format!("blk.{i}.attn_post_conv.weight"))?;
            let ffn_post_conv = up_t_f32(&format!("blk.{i}.ffn_post_conv.weight"))?;

            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm, attn_k_conv_proj, attn_v_conv_proj) = if is_swa {
                (Some(up_t_f32(&format!("blk.{i}.attn_norm.weight"))?), None, None, None, None, None)
            } else {
                (
                    None,
                    Some(up_t_f32(&format!("blk.{i}.attn_q_inp_norm.weight"))?),
                    Some(up_t_f32(&format!("blk.{i}.attn_k_inp_norm.weight"))?),
                    Some(up_t_f32(&format!("blk.{i}.attn_v_inp_norm.weight"))?),
                    Some(upload_mat(&ctx, &g, &format!("blk.{i}.attn_k_conv_proj.weight"), true)?),
                    Some(upload_mat(&ctx, &g, &format!("blk.{i}.attn_v_conv_proj.weight"), true)?),
                )
            };

            let attn_res_query = if i > 0 {
                Some(up_t_f32(&format!("blk.{i}.attn_res_query.weight"))?)
            } else {
                None
            };
            let ffn_res_query = up_t_f32(&format!("blk.{i}.ffn_res_query.weight"))?;
            let ffn_norm = up_t_f32(&format!("blk.{i}.ffn_norm.weight"))?;
            let ffn_gate_inp = upload_mat(&ctx, &g, &format!("blk.{i}.ffn_gate_inp.weight"), true)?;
            let exp_probs_b = g
                .tensor(&format!("blk.{i}.exp_probs_b.bias"))
                .map(|ti| up_f32(&g.tensor_to_f32(ti)))
                .transpose()?;
            let gu_scale_v = g
                .tensor(&format!("blk.{i}.ffn_gate_up_exps.scale"))
                .map(|ti| g.tensor_to_f32(ti))
                .unwrap_or_else(|| vec![1.0; n_expert]);
            let dn_scale_v = g
                .tensor(&format!("blk.{i}.ffn_down_exps.scale"))
                .map(|ti| g.tensor_to_f32(ti))
                .unwrap_or_else(|| vec![1.0; n_expert]);

            let prefer = in_vram_plan[i];
            let gu_exps = upload_mat(&ctx, &g, &format!("blk.{i}.ffn_gate_up_exps.weight"), prefer)?;
            let dn_exps = upload_mat(&ctx, &g, &format!("blk.{i}.ffn_down_exps.weight"), prefer && !gu_exps.in_gtt)?;
            if gu_exps.in_gtt || dn_exps.in_gtt {
                gtt_moe += 1;
            } else {
                vram_moe += 1;
            }

            let cache = if cache_slots > 0 && gu_exps.in_gtt && dn_exps.in_gtt {
                crate::expert_cache::HipExpertCache::new(&ctx, &[gu_exps.slice_bytes, dn_exps.slice_bytes], n_expert, cache_slots)
            } else {
                None
            };
            phys.push(InkHipPhys {
                is_swa,
                n_head,
                n_head_kv,
                n_extent,
                wq,
                wk,
                wv,
                wo,
                wqkv_gate,
                attn_q_clip,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip,
                attn_k_conv,
                attn_v_conv,
                attn_post_conv,
                ffn_post_conv,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_res_query,
                ffn_res_query,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                gu_exps,
                dn_exps,
                cache,
                gu_scale: up_f32(&gu_scale_v)?,
                dn_scale: up_f32(&dn_scale_v)?,
            });
        }
        eprintln!("ocak: inkling HIP MoE expert layers: {vram_moe} in VRAM, {gtt_moe} in host memory (GTT)");

        let kv_dim = phys[0].n_head_kv * head_dim;
        let half_kv = kv_dim / 2;
        let mut slot_caps = Vec::with_capacity(n_slot);
        let mut slot_kv_offsets = Vec::with_capacity(n_slot);
        let mut total_kv_u32 = 0usize;
        for il in 0..n_slot {
            let ip = if il < n_phys {
                il
            } else {
                core_start + (il - n_phys) % (core_end - core_start)
            };
            // A prefill chunk writes INK_HIP_PB keys before attending, so the ring must hold
            // the window plus a full chunk (same as inkling_exec.rs).
            let cap = if phys[ip].is_swa {
                max_ctx.min(n_swa + 16 + ink_hip_pb())
            } else {
                max_ctx
            };
            slot_kv_offsets.push(total_kv_u32 as u32);
            slot_caps.push(cap as u32);
            total_kv_u32 += cap * half_kv;
        }
        let k_cache = mk_f32(total_kv_u32)?;
        let v_cache = mk_f32(total_kv_u32)?;
        let nh_hist = n_conv - 1;
        let k_hist = mk_f32(n_slot * kv_dim * nh_hist)?;
        let v_hist = mk_f32(n_slot * kv_dim * nh_hist)?;
        let attn_post_hist = mk_f32(n_slot * n_embd * nh_hist)?;
        let ffn_post_hist = mk_f32(n_slot * n_embd * nh_hist)?;
        k_hist.zero().map_err(map_e)?;
        v_hist.zero().map_err(map_e)?;
        attn_post_hist.zero().map_err(map_e)?;
        ffn_post_hist.zero().map_err(map_e)?;

        let pb = ink_hip_pb();
        let max_blk = (n_phys.div_ceil(block_size.max(1)) + (core_end - core_start).div_ceil(block_size.max(1)) + 1).max(1);
        let n_head_max = phys.iter().map(|p| p.n_head).max().unwrap_or(24);
        let proj_max = phys.iter().map(proj_total).max().unwrap_or(1);
        let max_k = (2 * n_embd).max(n_head_max * head_dim).max(n_expert_used * n_ff_exp).max(n_ff_exp);

        Ok(Self {
            gguf: g,
            logits: vec![0f32; n_vocab_padded],
            hidden: vec![0f32; n_embd],
            ones: up_f32(&vec![1.0f32; n_embd])?,
            dummy_dyn: mk_f32(64)?,
            dummy_bias: up_f32(&vec![0.0f32; n_expert.max(1)])?,
            cur: mk_f32(pb * n_embd)?,
            inp_sa: mk_f32(pb * n_embd)?,
            prelude_cur: mk_f32(pb * n_embd)?,
            bank_out: mk_f32(pb * n_embd)?,
            ffn_inp: mk_f32(pb * n_embd)?,
            blocks_norm: mk_f32(max_blk * pb * n_embd)?,
            bank_norm: mk_f32(max_blk * pb * n_embd)?,
            inputs_buf: mk_f32(3 * pb * n_embd)?,
            in_norm_buf: mk_f32(3 * pb * n_embd)?,
            msgs_buf: mk_f32(4 * pb * n_embd)?,
            ctrl_cat: mk_f32(3 * pb * 2 * n_embd)?,
            ctrl_gate: mk_f32(3 * pb * ctrl_rank as usize)?,
            ctrl_gf: mk_f32(3 * 2 * pb * n_embd)?,
            proj_buf: mk_f32(pb * proj_max)?,
            k_conv_buf: mk_f32(pb * kv_dim)?,
            v_conv_buf: mk_f32(pb * kv_dim)?,
            attn_cat: mk_f32(pb * n_head_max * head_dim)?,
            o_proj: mk_f32(pb * n_embd)?,
            x_moe: mk_f32(pb * n_embd)?,
            router_logits: mk_f32(pb * n_expert)?,
            top_ids: mk_f32(pb * n_expert_used)?,
            top_w: mk_f32(pb * n_expert_used)?,
            moe_list: mk_f32(n_expert.max(1) * (pb * n_expert_used + 1))?,
            moe_gu: mk_f32(pb * n_expert_used * 2 * n_ff_exp)?,
            moe_mid: mk_f32(pb * n_expert_used * n_ff_exp)?,
            moe_tmp: mk_f32(pb * n_expert_used * n_embd)?,
            moe_out: mk_f32(pb * n_embd)?,
            moe_stage,
            cache_slot_ids,
            cache_misses,
            xq: ctx.alloc_buffer(pb * max_k).map_err(map_e)?,
            xsc: ctx.alloc_buffer((pb * max_k / 32) * 16).map_err(map_e)?,
            xq_valid: std::sync::atomic::AtomicBool::new(false),
            split_buf: mk_f32(2 * 1024 * 1024)?,
            hidden_buf: mk_f32(n_embd)?,
            logits_buf: mk_f32(n_vocab_padded)?,
            argmax_pv: mk_f32(256)?,
            argmax_pi: mk_f32(256)?,
            argmax_out: mk_f32(1)?,
            step_meta: mk_f32(2)?,
            attn_part: mk_f32(phys.iter().map(|p| p.n_head).max().unwrap_or(1) * ocak_hip::INK_ATTN_PART_FLOATS_PER_HEAD)?,
            graph_argmax: None,
            graph_logits: None,
            ctx,
            stream,
            kernels,
            iq_kernels,
            iq_tbl,
            ops,
            moe,
            n_phys,
            core_start,
            core_end,
            n_passes,
            n_embd,
            n_ff_exp,
            head_dim,
            n_expert,
            n_expert_used,
            n_rel,
            n_swa,
            n_conv,
            block_size,
            n_vocab_unpadded,
            eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            exp_w_scale,
            situ_beta,
            situ_lin_beta,
            softcap,
            max_ctx,
            kv_dim,
            ctrl_rank,
            tok_embd,
            tok_embd_ty,
            tok_norm,
            output_norm,
            output_res_query,
            output_w,
            phys,
            loops,
            slot_caps,
            slot_kv_offsets,
            k_cache,
            v_cache,
            k_hist,
            v_hist,
            attn_post_hist,
            ffn_post_hist,
        })
    }

    fn qmm_mat(&self, w: &HipMat, x_f32: &HipBuffer, y: &HipBuffer, batch: u32, quantize: bool) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        // `quantize: false` reuses the Q8 input of the preceding `quantize: true` call, which is
        // only populated when that weight was quantized; otherwise quantize here.
        use std::sync::atomic::Ordering::Relaxed;
        if quantize {
            self.xq_valid.store(w.ty.uses_q8_act(), Relaxed);
        }
        if w.ty.uses_q8_act() && (quantize || !self.xq_valid.load(Relaxed)) {
            self.kernels.quant_q8(s, x_f32, &self.xq, &self.xsc, (batch * w.k) / 32)?;
            self.xq_valid.store(true, Relaxed);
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

    fn run_layer(
        &self,
        il: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        bs: usize,
        blk_count: &mut u32,
        loop_idx: Option<usize>,
        use_meta: bool,
    ) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        let p = &self.phys[ip];
        let ne = self.n_embd as u32;
        let hd = self.head_dim as u32;
        let kv_dim = self.kv_dim as u32;
        let nh_hist = (self.n_conv - 1) as u32;
        let b = bs as u32;
        let part_bytes = bs * self.n_embd * 4;
        let part_elems = (bs * self.n_embd) as u32;

        // Save inp_sa + 1. Attention residual mix -> inputs_buf[3][bs][ne]
        self.inp_sa.copy_from_at_async(0, &self.cur, 0, part_bytes, s)?;
        if let Some(ref rq) = p.attn_res_query {
            let n_q = if p.is_swa { 1u32 } else { 3u32 };
            self.moe.inkling_mix(
                s,
                &self.blocks_norm,
                &self.cur,
                rq,
                &self.inputs_buf,
                ne,
                0,
                *blk_count,
                n_q,
                part_elems,
                ne,
                part_elems,
                b,
            )?;
            if p.is_swa {
                self.inputs_buf.copy_from_at_async(part_bytes, &self.inputs_buf, 0, part_bytes, s)?;
                self.inputs_buf
                    .copy_from_at_async(2 * part_bytes, &self.inputs_buf, 0, part_bytes, s)?;
            }
        } else {
            for j in 0..3 {
                self.inputs_buf.copy_from_at_async(j * part_bytes, &self.cur, 0, part_bytes, s)?;
            }
        }

        // 2. Cross-pass loop controllers for Q, K, V
        if let Some(li) = loop_idx {
            let gl = &self.loops[li];
            let rk = self.ctrl_rank as usize;
            for j in 0..3 {
                let in_j = self.inputs_buf.sub_buffer(j * part_bytes, part_bytes)?;
                let msg_j = self.msgs_buf.sub_buffer(j * part_bytes, part_bytes)?;
                let cat_j = self.ctrl_cat.sub_buffer(j * bs * 2 * self.n_embd * 4, bs * 2 * self.n_embd * 4)?;
                let gate_j = self.ctrl_gate.sub_buffer(j * bs * rk * 4, bs * rk * 4)?;
                let gf_g = self.ctrl_gf.sub_buffer((j * 2) * part_bytes, part_bytes)?;
                let gf_f = self.ctrl_gf.sub_buffer((j * 2 + 1) * part_bytes, part_bytes)?;
                self.moe
                    .rms_norm_strided(s, &in_j, 0, ne, &self.ones, &cat_j, 0, 2 * ne, ne, b, 1e-6)?;
                self.moe
                    .rms_norm_strided(s, &msg_j, 0, ne, &self.ones, &cat_j, ne, 2 * ne, ne, b, 1e-6)?;
                self.qmm_mat(&gl.ctrl_down[j], &cat_j, &gate_j, b, true)?;
                self.qmm_mat(&gl.ctrl_gain[j], &gate_j, &gf_g, b, true)?;
                self.qmm_mat(&gl.ctrl_forget[j], &gate_j, &gf_f, b, false)?;
                if bs == 1 {
                    let g_off = (j * 2 * bs * self.n_embd) as u32;
                    self.moe.inkling_ctrl(
                        s,
                        &self.inputs_buf,
                        (j * self.n_embd) as u32,
                        &self.msgs_buf,
                        (j * self.n_embd) as u32,
                        &self.ctrl_gf,
                        g_off,
                        ne,
                    )?;
                } else {
                    // All tokens in one launch: gain / forget rows are read in place (no per-token copies).
                    self.moe.inkling_ctrl_batch(
                        s,
                        &self.inputs_buf,
                        (j * bs * self.n_embd) as u32,
                        &self.msgs_buf,
                        (j * bs * self.n_embd) as u32,
                        &gf_g,
                        &gf_f,
                        ne,
                        b,
                    )?;
                }
            }
        }

        // 3. Input RMSNorm -> in_norm_buf[3][bs][ne]
        for j in 0..3 {
            let src = self.inputs_buf.sub_buffer(j * part_bytes, part_bytes)?;
            let dst = self.in_norm_buf.sub_buffer(j * part_bytes, part_bytes)?;
            let nw = if p.is_swa {
                p.attn_norm.as_ref().unwrap()
            } else {
                match j {
                    0 => p.attn_q_inp_norm.as_ref().unwrap(),
                    1 => p.attn_k_inp_norm.as_ref().unwrap(),
                    _ => p.attn_v_inp_norm.as_ref().unwrap(),
                }
            };
            self.kernels.rms_norm(s, &src, nw, &dst, ne, b, self.eps)?;
        }

        // 4. Q, K, V, R, Sink, Gate (+ k_dyn, v_dyn) -> proj_buf regions
        let in_q = self.in_norm_buf.sub_buffer(0, part_bytes)?;
        let in_k = self.in_norm_buf.sub_buffer(part_bytes, part_bytes)?;
        let in_v = self.in_norm_buf.sub_buffer(2 * part_bytes, part_bytes)?;

        let mut off_e = 0usize;
        let mut next_reg = |m: u32| -> Result<(u32, HipBuffer), ocak_hip::HipError> {
            let start = off_e;
            let len = bs * m as usize;
            off_e += len;
            Ok((start as u32, self.proj_buf.sub_buffer(start * 4, len * 4)?))
        };
        let (o_q, reg_q) = next_reg(p.wq.m)?;
        let (o_k, reg_k) = next_reg(p.wk.m)?;
        let (o_v, reg_v) = next_reg(p.wv.m)?;
        let (o_r, reg_r) = next_reg(p.attn_rel.m)?;
        let (o_s, reg_s) = next_reg(p.attn_sink_proj.m)?;
        let (o_g, reg_g) = next_reg(p.wqkv_gate.m)?;

        self.qmm_mat(&p.wq, &in_q, &reg_q, b, true)?;
        self.qmm_mat(&p.attn_rel, &in_q, &reg_r, b, false)?;
        self.qmm_mat(&p.attn_sink_proj, &in_q, &reg_s, b, false)?;
        self.qmm_mat(&p.wqkv_gate, &in_q, &reg_g, b, false)?;
        self.qmm_mat(&p.wk, &in_k, &reg_k, b, true)?;
        self.qmm_mat(&p.wv, &in_v, &reg_v, b, true)?;

        let mut has_dyn = false;
        let mut o_kd = 0u32;
        let mut o_vd = 0u32;
        let mut kd_m = 0u32;
        let mut vd_m = 0u32;
        if let (Some(kp), Some(vp)) = (&p.attn_k_conv_proj, &p.attn_v_conv_proj) {
            let (okd, reg_kd) = next_reg(kp.m)?;
            let (ovd, reg_vd) = next_reg(vp.m)?;
            o_kd = okd;
            o_vd = ovd;
            kd_m = kp.m;
            vd_m = vp.m;
            self.qmm_mat(kp, &in_k, &reg_kd, b, true)?;
            self.qmm_mat(vp, &in_v, &reg_vd, b, true)?;
            has_dyn = true;
        }

        // 5. ShortConv on K and V
        let kv_hist_off = il as u32 * kv_dim * nh_hist;
        let (dy_buf, kd_off, vd_off) = if has_dyn {
            (&self.proj_buf, o_kd, o_vd)
        } else {
            (&self.dummy_dyn, 0, 0)
        };
        self.moe.inkling_conv(
            s,
            &self.proj_buf,
            &p.attn_k_conv,
            dy_buf,
            &self.k_hist,
            &self.k_conv_buf,
            o_k,
            kd_off,
            kv_hist_off,
            0,
            kv_dim,
            self.n_conv as u32,
            has_dyn,
            hd,
            b,
            kv_dim,
            kd_m,
            kv_dim,
        )?;
        self.moe.inkling_conv(
            s,
            &self.proj_buf,
            &p.attn_v_conv,
            dy_buf,
            &self.v_hist,
            &self.v_conv_buf,
            o_v,
            vd_off,
            kv_hist_off,
            0,
            kv_dim,
            self.n_conv as u32,
            has_dyn,
            hd,
            b,
            kv_dim,
            vd_m,
            kv_dim,
        )?;

        // 6. Attention
        if bs == 1 {
            let meta = if use_meta { Some(&self.step_meta) } else { None };
            self.moe.inkling_attn(
                s,
                &self.proj_buf,
                &self.k_conv_buf,
                &self.v_conv_buf,
                &self.proj_buf,
                &self.proj_buf,
                &self.proj_buf,
                &p.attn_q_clip,
                &p.attn_rel_clip,
                &p.attn_rel_bias,
                &self.k_cache,
                &self.v_cache,
                &self.attn_cat,
                Some(&self.attn_part),
                meta,
                o_q,
                o_r,
                o_s,
                o_g,
                p.n_head as u32,
                p.n_head_kv as u32,
                hd,
                self.n_rel as u32,
                p.n_extent as u32,
                self.n_swa as u32,
                p.is_swa,
                self.slot_caps[il],
                pos as u32,
                self.slot_kv_offsets[il],
                self.qk_clip,
                self.rel_clip,
                tau,
                self.eps,
            )?;
        } else {
            self.moe.inkling_kv_store(
                s,
                &self.k_conv_buf,
                &self.v_conv_buf,
                &self.k_cache,
                &self.v_cache,
                0,
                0,
                kv_dim,
                p.n_head_kv as u32,
                hd,
                p.is_swa,
                self.slot_caps[il],
                pos as u32,
                self.slot_kv_offsets[il],
                self.qk_clip,
                self.eps,
                b,
            )?;
            self.moe.inkling_attn_batch(
                s,
                &self.proj_buf,
                &self.proj_buf,
                &self.proj_buf,
                &self.proj_buf,
                &p.attn_q_clip,
                &p.attn_rel_clip,
                &p.attn_rel_bias,
                &self.k_cache,
                &self.v_cache,
                &self.attn_cat,
                o_q,
                p.wq.m,
                o_r,
                p.attn_rel.m,
                o_s,
                p.attn_sink_proj.m,
                o_g,
                p.wqkv_gate.m,
                p.n_head as u32,
                p.n_head_kv as u32,
                hd,
                self.n_rel as u32,
                p.n_extent as u32,
                self.n_swa as u32,
                p.is_swa,
                self.slot_caps[il],
                pos as u32,
                self.slot_kv_offsets[il],
                self.qk_clip,
                self.rel_clip,
                self.log_scale_alpha,
                self.log_scale_floor,
                b,
            )?;
        }

        // 7. wo + attn_post_conv -> cur
        self.qmm_mat(&p.wo, &self.attn_cat, &self.o_proj, b, true)?;
        let post_hist_off = il as u32 * ne * nh_hist;
        self.moe.inkling_conv(
            s,
            &self.o_proj,
            &p.attn_post_conv,
            &self.dummy_dyn,
            &self.attn_post_hist,
            &self.cur,
            0,
            0,
            post_hist_off,
            0,
            ne,
            self.n_conv as u32,
            false,
            1,
            b,
            ne,
            0,
            ne,
        )?;

        // 8. Block boundary vs residual add
        if ip.is_multiple_of(self.block_size) {
            let dst_blk = self.blocks_norm.sub_buffer(*blk_count as usize * part_bytes, part_bytes)?;
            self.kernels.rms_norm(s, &self.inp_sa, &self.ones, &dst_blk, ne, b, 1e-6)?;
            *blk_count += 1;
        } else {
            self.ops.add(s, &self.cur, &self.inp_sa, &self.cur, b * ne)?;
        }

        // 9. Save ffn_inp + FFN mix -> o_proj + loop controller 3 + ffn_norm -> x_moe
        self.ffn_inp.copy_from_at_async(0, &self.cur, 0, part_bytes, s)?;
        self.moe.inkling_mix(
            s,
            &self.blocks_norm,
            &self.cur,
            &p.ffn_res_query,
            &self.o_proj,
            ne,
            0,
            *blk_count,
            1,
            part_elems,
            ne,
            part_elems,
            b,
        )?;
        if let Some(li) = loop_idx {
            let gl = &self.loops[li];
            let rk = self.ctrl_rank as usize;
            let msg3 = self.msgs_buf.sub_buffer(3 * part_bytes, part_bytes)?;
            let cat0 = self.ctrl_cat.sub_buffer(0, bs * 2 * self.n_embd * 4)?;
            let gate0 = self.ctrl_gate.sub_buffer(0, bs * rk * 4)?;
            let gf_g = self.ctrl_gf.sub_buffer(0, part_bytes)?;
            let gf_f = self.ctrl_gf.sub_buffer(part_bytes, part_bytes)?;
            self.moe
                .rms_norm_strided(s, &self.o_proj, 0, ne, &self.ones, &cat0, 0, 2 * ne, ne, b, 1e-6)?;
            self.moe
                .rms_norm_strided(s, &msg3, 0, ne, &self.ones, &cat0, ne, 2 * ne, ne, b, 1e-6)?;
            self.qmm_mat(&gl.ctrl_down[3], &cat0, &gate0, b, true)?;
            self.qmm_mat(&gl.ctrl_gain[3], &gate0, &gf_g, b, true)?;
            self.qmm_mat(&gl.ctrl_forget[3], &gate0, &gf_f, b, false)?;
            if bs == 1 {
                self.moe
                    .inkling_ctrl(s, &self.o_proj, 0, &self.msgs_buf, 3 * ne, &self.ctrl_gf, 0, ne)?;
            } else {
                self.moe.inkling_ctrl_batch(
                    s,
                    &self.o_proj,
                    0,
                    &self.msgs_buf,
                    (3 * bs * self.n_embd) as u32,
                    &gf_g,
                    &gf_f,
                    ne,
                    b,
                )?;
            }
        }
        // Single token: the norm also leaves the Q8 quantization of `x_moe` in xq/xsc (one fused kernel); it serves the
        // router matvec and the expert matvecs below (nothing overwrites xq in between).
        let fused_q8 = bs == 1 && ne.is_multiple_of(32);
        if fused_q8 {
            self.ops
                .rms_norm_q8(s, &self.o_proj, &p.ffn_norm, &self.x_moe, &self.xq, &self.xsc, ne, self.eps)?;
        } else {
            self.kernels.rms_norm(s, &self.o_proj, &p.ffn_norm, &self.x_moe, ne, b, self.eps)?;
        }

        // 10. 128-expert / 8-active MoE
        self.qmm_mat(&p.ffn_gate_inp, &self.x_moe, &self.router_logits, b, !fused_q8)?;
        let (bias_b, has_b) = match &p.exp_probs_b {
            Some(bb) => (bb, true),
            None => (&self.dummy_bias, false),
        };
        let n_used = self.n_expert_used as u32;
        self.moe.moe_topk(
            s,
            &self.router_logits,
            bias_b,
            &self.top_ids,
            &self.top_w,
            self.n_expert as u32,
            n_used,
            has_b,
            true,
            self.exp_w_scale,
            b,
        )?;
        if bs == 1 {
            // Host-resident experts decode through the VRAM cache.
            let cached = p.cache.as_ref().filter(|ca| n_used <= ca.slots);
            if let Some(ca) = cached {
                ca.record(
                    s,
                    &self.moe,
                    &self.top_ids,
                    &self.cache_slot_ids,
                    &self.cache_misses,
                    n_used,
                    self.n_expert as u32,
                    &[&p.gu_exps.buf, &p.dn_exps.buf],
                    &[p.gu_exps.slice_bytes, p.dn_exps.slice_bytes],
                )?;
            }
            let (ids, gu_w, dn_w) = match cached {
                Some(ca) => (&self.cache_slot_ids, &ca.bufs[0], &ca.bufs[1]),
                None => (&self.top_ids, &p.gu_exps.buf, &p.dn_exps.buf),
            };
            if !fused_q8 {
                self.kernels.quant_q8(s, &self.x_moe, &self.xq, &self.xsc, ne / 32)?;
            }
            if !self.moe.qmv_id_q8_batch(
                s,
                p.gu_exps.ty,
                gu_w,
                &self.xq,
                &self.xsc,
                &self.iq_tbl,
                ids,
                0,
                n_used,
                &self.moe_gu,
                0,
                ne,
                (2 * self.n_ff_exp) as u32,
                p.gu_exps.slice_bytes,
                0,
            )? {
                self.moe.qmv_id_batch(
                    s,
                    p.gu_exps.ty,
                    gu_w,
                    &self.iq_tbl,
                    ids,
                    0,
                    n_used,
                    &self.x_moe,
                    0,
                    0,
                    &self.moe_gu,
                    0,
                    ne,
                    (2 * self.n_ff_exp) as u32,
                    p.gu_exps.slice_bytes,
                )?;
            }
            self.moe.situ_id(
                s,
                &self.moe_gu,
                &self.moe_mid,
                &self.top_ids,
                &p.gu_scale,
                self.n_ff_exp as u32,
                0,
                n_used,
                self.situ_beta,
                self.situ_lin_beta,
            )?;
            self.kernels
                .quant_q8(s, &self.moe_mid, &self.xq, &self.xsc, (n_used * self.n_ff_exp as u32) / 32)?;
            if !self.moe.qmv_id_q8_batch(
                s,
                p.dn_exps.ty,
                dn_w,
                &self.xq,
                &self.xsc,
                &self.iq_tbl,
                ids,
                0,
                n_used,
                &self.moe_tmp,
                0,
                self.n_ff_exp as u32,
                ne,
                p.dn_exps.slice_bytes,
                (self.n_ff_exp / 32) as u32,
            )? {
                self.moe.qmv_id_batch(
                    s,
                    p.dn_exps.ty,
                    dn_w,
                    &self.iq_tbl,
                    ids,
                    0,
                    n_used,
                    &self.moe_mid,
                    0,
                    self.n_ff_exp as u32,
                    &self.moe_tmp,
                    0,
                    self.n_ff_exp as u32,
                    ne,
                    p.dn_exps.slice_bytes,
                )?;
            }
        } else {
            let n_entries = b * n_used;
            let n_exp = self.n_expert as u32;
            let (gu_buf, dn_buf) = match &self.moe_stage {
                Some((s_gu, s_dn)) if p.gu_exps.in_gtt && bs >= 32 => {
                    s_gu.copy_from_at_async(0, &p.gu_exps.buf, 0, p.gu_exps.slice_bytes as usize * self.n_expert, s)?;
                    s_dn.copy_from_at_async(0, &p.dn_exps.buf, 0, p.dn_exps.slice_bytes as usize * self.n_expert, s)?;
                    (s_gu, s_dn)
                }
                _ => (&p.gu_exps.buf, &p.dn_exps.buf),
            };
            self.moe.moe_group(s, &self.top_ids, &self.moe_list, n_entries, n_exp, b)?;
            self.kernels.quant_q8(s, &self.x_moe, &self.xq, &self.xsc, (b * ne) / 32)?;
            if !self.moe.qmm_grouped_q8(
                s,
                p.gu_exps.ty,
                gu_buf,
                &self.xq,
                &self.xsc,
                &self.iq_tbl,
                p.gu_exps.slice_bytes,
                n_used,
                &self.moe_gu,
                0,
                ne,
                (2 * self.n_ff_exp) as u32,
                n_exp,
                Some(&self.moe_list),
                b,
            )? {
                self.moe.qmm_grouped(
                    s,
                    p.gu_exps.ty,
                    gu_buf,
                    &self.iq_tbl,
                    p.gu_exps.slice_bytes,
                    &self.x_moe,
                    0,
                    ne,
                    n_used,
                    &self.moe_gu,
                    0,
                    ne,
                    (2 * self.n_ff_exp) as u32,
                    n_exp,
                    Some(&self.moe_list),
                    b,
                )?;
            }
            self.moe.situ_id(
                s,
                &self.moe_gu,
                &self.moe_mid,
                &self.top_ids,
                &p.gu_scale,
                self.n_ff_exp as u32,
                0,
                n_entries,
                self.situ_beta,
                self.situ_lin_beta,
            )?;
            self.kernels
                .quant_q8(s, &self.moe_mid, &self.xq, &self.xsc, (n_entries * self.n_ff_exp as u32) / 32)?;
            if !self.moe.qmm_grouped_q8(
                s,
                p.dn_exps.ty,
                dn_buf,
                &self.xq,
                &self.xsc,
                &self.iq_tbl,
                p.dn_exps.slice_bytes,
                1,
                &self.moe_tmp,
                0,
                self.n_ff_exp as u32,
                ne,
                n_exp,
                Some(&self.moe_list),
                b,
            )? {
                self.moe.qmm_grouped(
                    s,
                    p.dn_exps.ty,
                    dn_buf,
                    &self.iq_tbl,
                    p.dn_exps.slice_bytes,
                    &self.moe_mid,
                    0,
                    self.n_ff_exp as u32,
                    1,
                    &self.moe_tmp,
                    0,
                    self.n_ff_exp as u32,
                    ne,
                    n_exp,
                    Some(&self.moe_list),
                    b,
                )?;
            }
        }
        self.moe.add_scaled_exp_id(
            s,
            &self.moe_out,
            &self.moe_tmp,
            &self.top_w,
            &self.top_ids,
            &p.dn_scale,
            ne,
            0,
            n_used,
            true,
            b,
        )?;

        // 11. FFN post ShortConv + residual add -> cur
        self.moe.inkling_conv(
            s,
            &self.moe_out,
            &p.ffn_post_conv,
            &self.dummy_dyn,
            &self.ffn_post_hist,
            &self.cur,
            0,
            0,
            post_hist_off,
            0,
            ne,
            self.n_conv as u32,
            false,
            1,
            b,
            ne,
            0,
            ne,
        )?;
        self.ops.add(s, &self.cur, &self.ffn_inp, &self.cur, b * ne)?;
        Ok(())
    }

    fn record_chunk(&self, bs: usize, pos0: usize, tau: f32, out: Out, argmax: bool, use_meta: bool) -> Result<(), ocak_hip::HipError> {
        let ne = self.n_embd as u32;
        let b = bs as u32;
        let part_bytes = bs * self.n_embd * 4;
        let part_elems = (bs * self.n_embd) as u32;
        let s = &self.stream;
        self.kernels.rms_norm(s, &self.cur, &self.tok_norm, &self.cur, ne, b, self.eps)?;
        let mut blk_count = 0u32;

        // Prelude: 0..core_start
        for il in 0..self.core_start {
            self.run_layer(il, il, pos0, tau, bs, &mut blk_count, None, use_meta)?;
        }
        self.prelude_cur.copy_from_at_async(0, &self.cur, 0, part_bytes, s)?;
        let prelude_blk_count = blk_count;

        // Looped core: n_passes over core_start..core_end
        for pass in 0..self.n_passes {
            let mut bank_count = 0u32;
            if pass > 0 {
                let bank_start = prelude_blk_count + 1;
                bank_count = blk_count.saturating_sub(bank_start);
                if bank_count > 0 {
                    self.bank_norm.copy_from_at_async(
                        0,
                        &self.blocks_norm,
                        bank_start as usize * part_bytes,
                        bank_count as usize * part_bytes,
                        s,
                    )?;
                }
                self.bank_out.copy_from_at_async(0, &self.cur, 0, part_bytes, s)?;
                self.cur.copy_from_at_async(0, &self.prelude_cur, 0, part_bytes, s)?;
                blk_count = prelude_blk_count;
            }
            for ip in self.core_start..self.core_end {
                let il = if pass == 0 {
                    ip
                } else {
                    self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start)
                };
                if pass == 0 {
                    self.run_layer(il, ip, pos0, tau, bs, &mut blk_count, None, use_meta)?;
                } else {
                    let li = ip - self.core_start;
                    self.moe.inkling_mix(
                        s,
                        &self.bank_norm,
                        &self.bank_out,
                        &self.loops[li].msg_query,
                        &self.msgs_buf,
                        ne,
                        0,
                        bank_count,
                        4,
                        part_elems,
                        ne,
                        part_elems,
                        b,
                    )?;
                    self.run_layer(il, ip, pos0, tau, bs, &mut blk_count, Some(li), use_meta)?;
                }
            }
        }

        // Postlude: core_end..n_phys
        for il in self.core_end..self.n_phys {
            self.run_layer(il, il, pos0, tau, bs, &mut blk_count, None, use_meta)?;
        }

        if out.logits || out.hidden || argmax {
            self.moe.inkling_mix(
                s,
                &self.blocks_norm,
                &self.cur,
                &self.output_res_query,
                &self.o_proj,
                ne,
                0,
                blk_count,
                1,
                part_elems,
                ne,
                part_elems,
                b,
            )?;
            let last_o = self.o_proj.sub_buffer((bs - 1) * self.n_embd * 4, self.n_embd * 4)?;
            self.kernels
                .rms_norm(s, &last_o, &self.output_norm, &self.hidden_buf, ne, 1, self.eps)?;
        }
        if out.logits || argmax {
            self.qmm_mat(&self.output_w, &self.hidden_buf, &self.logits_buf, 1, true)?;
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
                self.n_vocab_unpadded as u32,
            )?;
        }
        Ok(())
    }

    fn run_chunk(&mut self, chunk: &[u32], pos0: usize, out: Out, argmax: bool) -> Result<Option<u32>, EngineError> {
        let bs = chunk.len();
        if pos0 + bs > self.max_ctx {
            return Err(EngineError::Context(format!("pos {} >= max_ctx {}", pos0 + bs - 1, self.max_ctx)));
        }
        let tau = 1.0 + self.log_scale_alpha * (((pos0 as f32 + 1.0) / self.log_scale_floor).max(1.0)).ln();

        let rb = self.tok_embd_ty.row_bytes(self.n_embd).unwrap();
        let emb_raw = self.gguf.tensor_data(&self.tok_embd);
        let mut emb = vec![0f32; bs * self.n_embd];
        for (t, &tok) in chunk.iter().enumerate() {
            let r = tok as usize;
            dequantize_row(
                self.tok_embd_ty,
                &emb_raw[r * rb..(r + 1) * rb],
                &mut emb[t * self.n_embd..(t + 1) * self.n_embd],
                self.n_embd,
            );
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.cur.upload_at(0, bytemuck::cast_slice(&emb)).map_err(map_e)?;

        // The kernel profiler synchronizes after every launch, which cannot be captured into a graph.
        let use_graph = std::env::var_os("OCAK_HIP_PROFILE").is_none();
        if bs == 1 && argmax {
            let meta = [pos0 as u32, tau.to_bits()];
            self.step_meta.upload_at(0, bytemuck::cast_slice(&meta)).map_err(map_e)?;
            if !use_graph {
                // Profiling: run the graph path's kernels (step-meta variants) directly, without capture.
                self.record_chunk(
                    1,
                    0,
                    1.0,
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
                            1.0,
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
            let meta = [pos0 as u32, tau.to_bits()];
            self.step_meta.upload_at(0, bytemuck::cast_slice(&meta)).map_err(map_e)?;
            if !use_graph {
                self.record_chunk(
                    1,
                    0,
                    1.0,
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
                            1.0,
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
            self.record_chunk(bs, pos0, tau, out, argmax, false).map_err(map_e)?;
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
                .download_at(0, bytemuck::cast_slice_mut(&mut self.logits[..self.n_vocab_unpadded]))
                .map_err(map_e)?;
            if self.softcap > 0.0 {
                let sc = self.softcap;
                for v in &mut self.logits[..self.n_vocab_unpadded] {
                    *v = sc * (*v / sc).tanh();
                }
            }
        }
        Ok(None)
    }
}

impl Executor for InklingHipExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for ca in self.phys.iter().filter_map(|p| p.cache.as_ref()) {
            ca.add_to(&mut t, self.n_expert);
            any = true;
        }
        any.then_some(t)
    }

    fn name(&self) -> String {
        format!("HIP ({}, {}, inkling2_loop)", self.ctx.info.name, self.ctx.info.gfx_arch)
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.stream.synchronize().map_err(map_e)?;
        let mut out = Vec::new();
        for b in [&self.k_hist, &self.v_hist, &self.attn_post_hist, &self.ffn_post_hist] {
            let at = out.len();
            out.resize(at + b.size(), 0u8);
            b.download(&mut out[at..]).map_err(map_e)?;
        }
        Ok(Some(out))
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let bufs = [&self.k_hist, &self.v_hist, &self.attn_post_hist, &self.ffn_post_hist];
        if data.len() != bufs.iter().map(|b| b.size()).sum::<usize>() {
            return Ok(false);
        }
        self.stream.synchronize().map_err(map_e)?;
        let mut at = 0usize;
        for b in bufs {
            b.upload(&data[at..at + b.size()]).map_err(map_e)?;
            at += b.size();
        }
        Ok(true)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.k_hist.zero_async(&self.stream).map_err(map_e)?;
        self.v_hist.zero_async(&self.stream).map_err(map_e)?;
        self.attn_post_hist.zero_async(&self.stream).map_err(map_e)?;
        self.ffn_post_hist.zero_async(&self.stream).map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)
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
            let end = (offset + ink_hip_pb()).min(tokens.len());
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
