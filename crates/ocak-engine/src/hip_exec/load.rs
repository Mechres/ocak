//! Loading: weights to the GPU.

use super::*;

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
        GgmlType::Q2_0 => Ok(HipWType::Q2_0),
        other => Err(EngineError::Unsupported(format!(
            "HIP backend does not yet support weight format {other:?}"
        ))),
    }
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

pub(super) fn default_mtp_drafts() -> usize {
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
pub(super) fn qk_norm_dims(c: &ModelConfig, n_heads: u32, head_dim: u32) -> (u32, u32) {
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
                total += f32_sz(&p("exp_probs_b.bias")).max(f32_sz(&p("exp_probs_b")));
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
                    let exp_probs_b = if let Some(name) = crate::config::router_bias_name(&g, i).filter(|_| m.sigmoid) {
                        Some(upload_f32(&mut slab, &g, &name)?)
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
        let out_norm = if cfg.logit_scale != 1.0 {
            // The head is linear: the multiplier goes into the final norm.
            let mut w = g.tensor_to_f32(req_tensor(&g, &cfg.output_norm_name)?);
            w.iter_mut().for_each(|v| *v *= cfg.logit_scale);
            slab.alloc_and_upload(bytemuck::cast_slice(&w))?
        } else {
            upload_f32(&mut slab, &g, &cfg.output_norm_name)?
        };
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
            // Per-head norms (<= 512) and the embedding norm (Muse Glimmer).
            let n = if cfg.embd_norm { cfg.n_embd.max(512) } else { 512 };
            let b = mk_f32(n)?;
            b.upload_at(0, bytemuck::cast_slice(&vec![1.0f32; n]))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            b
        };

        let has_iq = embd.ty.is_iq()
            || output.as_ref().is_some_and(|w| w.ty.is_iq())
            || ple_proj.iter().any(|w| w.ty.is_iq())
            || layers.iter().any(|l| {
                l.gate.ty.is_iq()
                    || l.up.ty.is_iq()
                    || l.down.ty.is_iq()
                    || l.ple.as_ref().is_some_and(|p| p.inp_gate.ty.is_iq() || p.proj.ty.is_iq())
                    || l.moe.as_ref().is_some_and(|m| {
                        let small = [Some(&m.router), m.shexp_gate_inp.as_ref()];
                        let mut all = small.into_iter().flatten().chain(m.shexp.iter().flatten());
                        all.any(|w| w.ty.is_iq())
                    })
                    || match &l.mixer {
                        HipMixer::FullAttn {
                            wq,
                            wk,
                            wv,
                            wo,
                            head_gate_w,
                            attn_gate_w,
                            ..
                        } => {
                            wq.ty.is_iq()
                                || wk.ty.is_iq()
                                || wv.ty.is_iq()
                                || wo.ty.is_iq()
                                || head_gate_w.as_ref().is_some_and(|w| w.ty.is_iq())
                                || attn_gate_w.as_ref().is_some_and(|w| w.ty.is_iq())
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
        let (iq_kernels, iq_tbl) = if has_iq || cfg.moe.is_some() || ple_tok.as_ref().is_some_and(|w| w.ty.is_iq()) {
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
            graph_query_scale: 1.0,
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
}
