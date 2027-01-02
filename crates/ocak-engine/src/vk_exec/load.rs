//! Loading: weights to the GPU, and the choices made for the device.

use super::*;
use crate::expert_disk::{self, DiskIo, DiskMode};

/// Prefill batch, at most `most`, of a model whose batch buffers take `row_bytes` per token, with `free` bytes of VRAM left.
/// `ring_chunk`: sliding-window layers keep a ring of pages, which has room for the window and this many tokens; a larger
/// batch would overwrite keys that its first rows still attend to.
pub(super) fn fit_prefill_batch(most: usize, free: u64, row_bytes: u64, ring_chunk: Option<usize>) -> usize {
    let mut pb = ring_chunk.map_or(most, |c| c.min(most));
    while pb > PREFILL_BATCH_TIGHT && pb as u64 * row_bytes + PREFILL_BATCH_MARGIN > free {
        pb /= 2;
    }
    pb
}

/// What the batch buffers hold per token, in floats. `conv_ch`, `v_dim` and `v_heads`: the largest of any layer.
fn batch_row_floats(cfg: &ModelConfig, conv_ch: usize, v_dim: usize, v_heads: usize) -> usize {
    let scratch_ff = cfg.moe.map_or(cfg.n_ff, |m| m.scratch_ff(cfg.n_ff));
    let (n_expert, n_used, moe_embd) = cfg.moe.map_or((0, 0, 0), |m| (m.n_expert, m.n_used, cfg.n_embd));
    (7 + cfg.n_deepstack.max(1)) * cfg.n_embd
        + 5 * cfg.n_head * cfg.head_dim
        + 2 * cfg.kv_dim()
        + 3 * scratch_ff
        + n_used * moe_embd
        + 2 * (n_expert + n_used)
        + 3 * cfg.per_layer_dim * cfg.n_layer
        + 2 * conv_ch
        + 3 * v_dim
        + 2 * v_heads
}

/// Times both ways of computing with weights in host memory on this machine (about 0.1 s), with the model's own FFN
/// matrices. Also returns the threads the CPU was fastest with: one per core usually, as memory is the limit.
fn measure_rates(ctx: &Arc<VkContext>, g: &GgufFile) -> Option<(Rates, rayon::ThreadPool)> {
    // More than any L3 cache holds.
    const CPU_BYTES: usize = 256 << 20;
    const COPY_BYTES: u64 = 64 << 20;
    let mut mats = Vec::new();
    let mut total = 0;
    for t in g.tensors.iter().filter(|t| t.name.ends_with(".ffn_up.weight")) {
        if total >= CPU_BYTES {
            break;
        }
        let raw = g.tensor_data(t);
        // The memory the CPU will read from in earnest; an error here also means the split cannot work.
        let mut sh = ctx.create_shared_buffer(raw.len() as u64).ok()?;
        sh.bytes_mut()[..raw.len()].copy_from_slice(raw);
        total += raw.len();
        mats.push((t, sh));
    }
    let k = mats.iter().map(|(t, _)| t.n_cols()).max()?;
    let m = mats.iter().map(|(t, _)| t.n_rows()).max()?;
    let x: Vec<f32> = (0..k).map(|i| (i % 101) as f32 * 0.01 - 0.5).collect();
    let mut y = vec![0f32; m];
    let threads = match std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n > 0 => vec![n],
        _ => {
            let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
            let mut v = vec![ocak_sysfs::physical_cores().unwrap_or(logical / 2).clamp(1, logical), logical];
            v.dedup();
            v
        }
    };
    let mut best: Option<(f64, rayon::ThreadPool)> = None;
    for n in threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("ocak-ffn-{i}"))
            .build()
            .ok()?;
        // Best of several: the model file may still be on its way into the page cache.
        let secs = (0..6)
            .map(|_| {
                let t0 = std::time::Instant::now();
                pool.install(|| {
                    for (t, sh) in &mats {
                        ocak_cpu::gemv::gemv(t.ty, sh.bytes(), &x[..t.n_cols()], &mut y[..t.n_rows()], t.n_cols(), t.n_rows());
                    }
                });
                t0.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        let rate = total as f64 / secs;
        // Threads beyond the cores take time from everything else: only for a real gain.
        if best.as_ref().is_none_or(|(r, _)| rate > r * 1.05) {
            best = Some((rate, pool));
        }
    }
    let (cpu, pool) = best?;
    let src = &mats[0].1;
    let n = src.buf.size().min(COPY_BYTES) & !3;
    let dst = ctx.create_device_buffer(n).ok()?;
    let mut secs = f64::MAX;
    for _ in 0..4 {
        let mut rec = ctx.try_begin().ok()?;
        rec.copy_buf_region(&src.buf, 0, &dst, 0, n);
        let t0 = std::time::Instant::now();
        rec.finish_and_wait().ok()?;
        secs = secs.min(t0.elapsed().as_secs_f64());
    }
    Some((
        Rates {
            cpu,
            pcie: n as f64 / secs,
        },
        pool,
    ))
}

fn upload_neuron_split(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    ti: &TensorInfo,
    sp: CpuSplit,
    by_cols: bool,
) -> Result<NeuronSplit, EngineError> {
    let (pcie, cpu) = (sp.pcie, sp.host - sp.pcie);
    let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let (k, m, rb) = (ti.n_cols(), ti.n_rows(), ti.row_bytes());
    let n_ff = if by_cols { k } else { m };
    let part = |r: std::ops::Range<usize>| -> std::borrow::Cow<[u8]> {
        if by_cols {
            let at = |n: usize| ti.ty.row_bytes(n).unwrap_or(0);
            let mut v = Vec::with_capacity((at(r.end) - at(r.start)) * m);
            for row in raw.chunks_exact(rb) {
                v.extend_from_slice(&row[at(r.start)..at(r.end)]);
            }
            v.into()
        } else {
            raw[r.start * rb..r.end * rb].into()
        }
    };
    let wb = |buf: Arc<Buffer>, n: usize| WeightBuf {
        buf,
        ty,
        k: if by_cols { n } else { k } as u32,
        m: if by_cols { m } else { n } as u32,
        hadamard: false,
        gdn_v_perm: false,
    };
    let host = |r: std::ops::Range<usize>| -> Result<ocak_vk::SharedBuffer, EngineError> {
        let b = part(r);
        let mut sh = ctx.create_shared_buffer(b.len() as u64).map_err(be)?;
        sh.bytes_mut()[..b.len()].copy_from_slice(&b);
        Ok(sh)
    };
    let (n0, n1) = (n_ff - cpu - pcie, n_ff - cpu);
    let b = part(0..n0);
    let dev = ctx.create_device_buffer(b.len() as u64).map_err(be)?;
    ctx.upload_async(&dev, 0, &b).map_err(be)?;
    let cpu_mem = host(n1..n_ff)?;
    Ok(NeuronSplit {
        vram: wb(Arc::new(dev), n0),
        pcie: if pcie > 0 { Some(wb(host(n0..n1)?.buf, pcie)) } else { None },
        cpu: wb(Arc::clone(&cpu_mem.buf), cpu),
        cpu_mem,
    })
}

pub(super) fn upload_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Buffer, EngineError> {
    let ti = g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))?;
    let data = g.tensor_to_f32(ti);
    let buf = ctx
        .create_device_buffer((data.len() * 4) as u64)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(&data))
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(buf)
}

/// Whether the input of `ti` is rotated, and whether the value heads of a DeltaNet layer are regrouped before it.
fn rotation(ti: &TensorInfo, hdmd: Option<&PrismHadamardConfig>) -> (bool, bool) {
    let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
    (
        hadamard,
        hadamard && hdmd.is_some_and(|h| h.gdn_v_grouped) && ti.name.contains(".ssm_out."),
    )
}

pub(super) fn upload_weight(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    ti: &TensorInfo,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<WeightBuf, EngineError> {
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let buf = ctx
        .create_device_buffer_from_slice(raw)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let (hadamard, gdn_v_perm) = rotation(ti, hdmd);
    Ok(WeightBuf {
        buf: Arc::new(buf),
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
        hadamard,
        gdn_v_perm,
    })
}

/// Stand-in for a weight that is never read: zero rows, so a stray matvec would be an empty dispatch.
fn unused_weight(ctx: &Arc<VkContext>) -> Result<WeightBuf, EngineError> {
    Ok(WeightBuf {
        buf: Arc::new(ctx.create_device_buffer(256).map_err(|e| EngineError::Backend(e.to_string()))?),
        ty: WType::F32,
        k: 0,
        m: 0,
        hadamard: false,
        gdn_v_perm: false,
    })
}

/// Stand-in for a layer that another card computes.
fn elsewhere(ctx: &Arc<VkContext>) -> Result<VkLayer, EngineError> {
    let mk = || ctx.create_device_buffer(16).map_err(|e| EngineError::Backend(e.to_string()));
    let w = unused_weight(ctx)?;
    Ok(VkLayer {
        cpu_ffn: None,
        attn_norm: mk()?,
        ffn_norm: mk()?,
        post_attn_norm: None,
        post_ffw_norm: None,
        routers: None,
        mixer: VkMixer::FullAttn {
            wq: w.clone(),
            wk: w.clone(),
            wv: w.clone(),
            wo: w.clone(),
            bq: None,
            bk: None,
            bv: None,
            bo: None,
            attn_sinks: None,
            q_norm: None,
            k_norm: None,
            gated_q: false,
            n_head_kv: 0,
            head_dim: 0,
            n_head: 0,
            n_rot: 0,
            writes_kv: false,
            kv_layer_idx: 0,
            sliding_window: 0,
            rope_base: 0.0,
            use_rope_factors: false,
            head_gate_w: None,
            attn_gate_w: None,
        },
        gate: w.clone(),
        up: w.clone(),
        down: w,
        moe: None,
        ple: None,
        out_scale: 1.0,
    })
}

/// Like `upload_weight`, but into host-visible memory (read by the GPU over PCIe) when `gtt` is set or the device
/// allocation fails.
fn upload_weight_p(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    gtt: bool,
    ti: &TensorInfo,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<WeightBuf, EngineError> {
    if !gtt {
        return upload_weight(ctx, g, ti, hdmd);
    }
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let buf = ctx
        .create_gtt_buffer_from_slice(g.tensor_data(ti))
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let (hadamard, gdn_v_perm) = rotation(ti, hdmd);
    Ok(WeightBuf {
        buf: Arc::new(buf),
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
        hadamard,
        gdn_v_perm,
    })
}

/// Uploads a fused `[k, 2 * n_ff]` gate|up tensor (`glm4`, `phi3`) as two separate `[k, n_ff]` weights.
fn upload_weight_split_gate_up(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    gtt: bool,
    ti: &TensorInfo,
    n_ff: usize,
    hdmd: Option<&PrismHadamardConfig>,
) -> Result<(WeightBuf, WeightBuf), EngineError> {
    if ti.n_rows() != 2 * n_ff {
        return Err(EngineError::Unsupported(format!(
            "fused {} has {} rows (expected {})",
            ti.name,
            ti.n_rows(),
            2 * n_ff
        )));
    }
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let half = raw.len() / 2;
    let hadamard = hdmd.is_some_and(|h| h.needs_forward(&ti.name));
    let mk_part = |bytes: &[u8]| -> Result<WeightBuf, EngineError> {
        let buf = if gtt {
            ctx.create_gtt_buffer_from_slice(bytes)
                .map_err(|e| EngineError::Backend(e.to_string()))?
        } else {
            ctx.create_device_buffer_from_slice(bytes)
                .map_err(|e| EngineError::Backend(e.to_string()))?
        };
        Ok(WeightBuf {
            buf: Arc::new(buf),
            ty,
            k: ti.n_cols() as u32,
            m: n_ff as u32,
            hadamard,
            gdn_v_perm: false,
        })
    };
    Ok((mk_part(&raw[..half])?, mk_part(&raw[half..])?))
}

/// Where a layer's experts are.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Vram,
    Host,
    /// Only in the model file (`disk`).
    File,
}

impl Place {
    fn memory(gtt: bool) -> Self {
        if gtt {
            Self::Host
        } else {
            Self::Vram
        }
    }
}

/// Metadata of a stacked expert tensor, whether resident inside `GgufFile` or stripped into `.ocak-exp`.
struct ExpertMeta {
    ty: ocak_gguf::GgmlType,
    ne: [u64; 4],
    n_bytes: u64,
    row_bytes: usize,
}

fn expert_meta(g: &GgufFile, split: Option<&crate::disk_expert_store::StrippedExpertManifest>, name: &str) -> Option<ExpertMeta> {
    if let Some(ti) = g.tensor(name) {
        return Some(ExpertMeta {
            ty: ti.ty,
            ne: ti.ne,
            n_bytes: ti.n_bytes,
            row_bytes: ti.row_bytes(),
        });
    }
    split.and_then(|m| m.tensor(name)).map(|tm| ExpertMeta {
        ty: tm.ty,
        ne: tm.ne,
        n_bytes: tm.n_bytes,
        row_bytes: tm.row_bytes(),
    })
}

fn req_expert_meta(
    g: &GgufFile,
    split: Option<&crate::disk_expert_store::StrippedExpertManifest>,
    name: &str,
) -> Result<ExpertMeta, EngineError> {
    expert_meta(g, split, name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))
}

/// Uploads a stacked expert tensor (`[k, m, n_expert]`): `m` is the per-expert row count. In host-visible
/// memory when `place` says so, or when the device allocation fails; an empty stand-in for `Place::File`.
/// `sidecar_bytes` supplies the raw bytes when loading VRAM/GTT-resident layers of a split backbone.
fn upload_experts(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    meta: &ExpertMeta,
    name: &str,
    sidecar_bytes: Option<&[u8]>,
    place: Place,
) -> Result<(WeightBuf, u64, bool), EngineError> {
    let ty = WType::from_ggml(meta.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw_bytes = || -> Result<&[u8], EngineError> {
        if let Some(b) = sidecar_bytes {
            return Ok(b);
        }
        Ok(g.tensor_data(req_tensor(g, name)?))
    };
    let (buf, in_gtt) = match place {
        Place::File => (ctx.create_device_buffer(16), true),
        Place::Host => (ctx.create_gtt_buffer_from_slice(raw_bytes()?), true),
        Place::Vram => {
            let data = raw_bytes()?;
            match ctx.create_device_buffer_from_slice(data) {
                Ok(b) => (Ok(b), false),
                Err(_) => (ctx.create_gtt_buffer_from_slice(data), true),
            }
        }
    };
    let buf = buf.map_err(|e| EngineError::Backend(e.to_string()))?;
    let m = meta.ne[1] as u32;
    Ok((
        WeightBuf {
            buf: Arc::new(buf),
            ty,
            k: meta.ne[0] as u32,
            m,
            hadamard: false,
            gdn_v_perm: false,
        },
        (meta.row_bytes * m as usize) as u64,
        in_gtt,
    ))
}

fn req_tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name).ok_or_else(|| EngineError::Unsupported(format!("missing {name}")))
}

/// (n_heads, head_dim) a QK-norm dispatch runs over: per head normally; OLMo 2 normalises the whole projection, which
/// is one "head" as wide as all heads together (its norm weights are `n_head * head_dim` long).
pub(super) fn qk_norm_dims(c: &ModelConfig, n_heads: u32, head_dim: u32) -> (u32, u32) {
    if c.spec().qk_norm_full_proj {
        (1, n_heads * head_dim)
    } else {
        (n_heads, head_dim)
    }
}

impl VkExec {
    pub fn new(
        g: Arc<GgufFile>,
        cfg: ModelConfig,
        n_pages: usize,
        moe_gtt_layers: usize,
        swa_plan: Option<crate::swa_pool::SwaPlan>,
    ) -> Result<Self, EngineError> {
        let span = 0..cfg.n_layer;
        Self::new_part(None, g, cfg, n_pages, moe_gtt_layers, swa_plan, span)
    }

    /// The layers `span` of a model that is split over several cards (`split::SplitExec`), on `ctx`. Layers keep the
    /// model's numbers; the others are empty stand-ins. The last `moe_gtt_layers` of `span` keep their experts in host
    /// memory.
    pub(crate) fn new_part(
        ctx: Option<Arc<VkContext>>,
        g: Arc<GgufFile>,
        cfg: ModelConfig,
        n_pages: usize,
        moe_gtt_layers: usize,
        swa_plan: Option<crate::swa_pool::SwaPlan>,
        span: Range<usize>,
    ) -> Result<Self, EngineError> {
        // Heads above 256 go through `attention_wide` (up to `max_head_dim`).
        let max_hd = cfg.spec().max_head_dim;
        if cfg.head_dim > max_hd {
            return Err(EngineError::Unsupported(format!(
                "attention.comp shader supports head_dim <= {max_hd} (got {})",
                cfg.head_dim
            )));
        }
        let ctx = match ctx {
            Some(c) => c,
            None => VkContext::new().map_err(|e| EngineError::Backend(e.to_string()))?,
        };
        let (first, last) = (span.start == 0, span.end == cfg.n_layer);
        let whole = first && last;
        let split_manifest = crate::disk_expert_store::StrippedExpertManifest::from_gguf(&g);
        let split_ref = split_manifest.as_ref();
        // The bytes of the file that this card holds.
        let own_bytes = if whole {
            crate::engine::model_weight_file_bytes(&g)
        } else {
            let dense_own: u64 = g
                .tensors
                .iter()
                .filter(|t| match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                    Some((i, _)) => i.parse().is_ok_and(|i| span.contains(&i)),
                    None => crate::fit::table_on_card(&cfg, &t.name, &span),
                })
                .map(|t| t.n_bytes)
                .sum();
            let split_own: u64 = split_ref
                .map(|m| m.entries.iter().filter(|e| span.contains(&e.layer)).map(|e| e.n_bytes).sum())
                .unwrap_or(0);
            dense_own + split_own
        };
        let moe_fits_512 = cfg.moe.is_some() && moe_gtt_layers == 0 && own_bytes.saturating_add(2048 << 20) <= ctx.vram_bytes();
        let mk = |elems: usize| -> Result<Buffer, EngineError> {
            ctx.create_device_buffer((elems.max(4) * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        // Expert staging buffers for the grouped prefill matmuls are reserved first, while VRAM is still free.
        let g4_moe = cfg.moe.is_some_and(|m| m.gemma4);
        let stage_names: [&str; 3] = if g4_moe {
            ["ffn_gate_up_exps.weight", "ffn_down_exps.weight", ""]
        } else {
            ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
        };
        let uma = crate::gpu_mem::is_uma(&ctx);
        // Qwen3-MoE / Gemma 4 MoE with host-resident experts: keep fewer layers fully resident and give the others a VRAM expert
        // cache (same total VRAM), see `expert_cache`. On UMA (APU / integrated GPU), VRAM and GTT are the same
        // physical system RAM, so caching or staging GTT experts into "VRAM" only wastes RAM and bandwidth.
        let mut on_disk = false;
        let (resident_layers, cache_slots) = match (&cfg.moe, g4_moe) {
            // A canvas is too many tokens for the cache.
            (Some(m), _) if moe_gtt_layers > 0 && cfg.canvas.is_none() => {
                let bytes = |i: usize, n: &str| {
                    if n.is_empty() {
                        0
                    } else {
                        expert_meta(&g, split_ref, &format!("blk.{i}.{n}")).map_or(0, |t| t.n_bytes)
                    }
                };
                let layer_bytes: Vec<u64> = span.clone().map(|i| stage_names.iter().map(|n| bytes(i, n)).sum()).collect();
                let in_vram = span.len().saturating_sub(moe_gtt_layers);
                let mode = DiskMode::from_env();
                let grouped = |n: &&str| {
                    let t = expert_meta(&g, split_ref, &format!("blk.{}.{n}", cfg.n_layer - 1));
                    t.is_some_and(|t| t.ne[0].is_multiple_of(32) && (t.n_bytes / m.n_expert as u64).is_multiple_of(16))
                };
                let can =
                    whole && stage_names.iter().filter(|n| !n.is_empty()).all(grouped) && ctx.try_begin().is_ok_and(|r| r.can_split());
                if uma {
                    // On UMA, `moe_gtt_layers > 0` means experts exceed available unified RAM.
                    // Stream them from NVMe into a zero-copy host-mapped UMA `ExpertCache` (keeping ~2 layers of
                    // unified RAM headroom for staging and prefill prefetch).
                    let wanted = mode != DiskMode::Off;
                    let plan = wanted
                        .then(|| {
                            let uma_in_vram = in_vram.saturating_sub(2);
                            expert_disk::plan(span.len(), uma_in_vram, m.n_expert, m.n_used, 0)
                        })
                        .flatten();
                    match plan.filter(|_| can) {
                        Some((resident, slots)) => {
                            on_disk = true;
                            (span.start + resident, slots)
                        }
                        None => {
                            if wanted {
                                eprintln!(
                                    "ocak: UMA expert disk mode is not possible here (too little free RAM or incompatible tensor shapes)"
                                );
                            }
                            (span.start + in_vram, 0)
                        }
                    }
                } else {
                    // The draft head's block follows the last layer.
                    let head = whole && cfg.spec().supports_mtp_drafter && std::env::var_os("OCAK_DISABLE_MTP").is_none();
                    let head_bytes = if head {
                        stage_names.iter().map(|n| bytes(cfg.n_layer, n)).sum()
                    } else {
                        0
                    };
                    let free_host = crate::gpu_mem::free_host_visible(&ctx);
                    let (resident, slots) = crate::expert_cache::plan_for_host(in_vram, m, &layer_bytes, head_bytes, free_host);
                    let in_host = layer_bytes[resident..].iter().sum::<u64>();
                    let free = free_host.saturating_sub(crate::gpu_mem::host_reserve(1536));
                    let wanted = mode.wants(in_host, free, ocak_sysfs::amdgpu::host_memory().total_bytes);
                    if !wanted && in_host > free {
                        eprintln!(
                            "ocak: {} MiB of experts go to host memory, which has {} MiB free: OCAK_EXPERT_DISK_CACHE=auto reads them from the model file instead",
                            in_host >> 20,
                            free_host >> 20
                        );
                    }
                    let plan = wanted
                        .then(|| {
                            let batch = ((PREFILL_BATCH_DISK - PREFILL_BATCH) * batch_row_floats(&cfg, 0, 0, 0) * 4) as u64;
                            let expert = layer_bytes.iter().max().map_or(1, |b| b / m.n_expert as u64).max(1);
                            expert_disk::plan(span.len(), in_vram, m.n_expert, m.n_used, batch.div_ceil(expert) as usize)
                        })
                        .flatten();
                    match plan.filter(|_| can) {
                        Some((resident, slots)) => {
                            on_disk = true;
                            (span.start + resident, slots)
                        }
                        None => {
                            if wanted {
                                eprintln!(
                                    "ocak: expert disk mode is not possible here (too little free VRAM, several GPUs, or the driver)"
                                );
                            }
                            (span.start + resident, slots)
                        }
                    }
                }
            }
            _ => (span.start + span.len().saturating_sub(moe_gtt_layers), 0),
        };
        if cache_slots > 0 {
            eprintln!(
                "ocak: expert cache: {} layers with {cache_slots} of {} experts in VRAM, {} layers fully resident",
                span.end - resident_layers,
                cfg.moe.as_ref().map_or(0, |m| m.n_expert),
                resident_layers - span.start
            );
        }
        let moe_gtt_layers = span.end - resident_layers;
        let moe_stage: Option<[Buffer; 3]> = if moe_gtt_layers > 0 && cfg.moe.is_some() && (!uma || on_disk) {
            let mx = |name: &str| {
                if name.is_empty() {
                    return 4;
                }
                span.clone()
                    .filter_map(|i| expert_meta(&g, split_ref, &format!("blk.{i}.{name}")))
                    .map(|t| t.n_bytes)
                    .max()
                    .unwrap_or(0)
                    .max(4)
            };
            let mkb = |n: u64| ctx.create_device_buffer(n).ok();
            match (mkb(mx(stage_names[0])), mkb(mx(stage_names[1])), mkb(mx(stage_names[2]))) {
                (Some(a), Some(b), Some(d)) => Some([a, b, d]),
                _ => None,
            }
        } else {
            None
        };
        let disk_io = if on_disk {
            if moe_stage.is_none() {
                return Err(EngineError::Backend(
                    "expert disk mode: no VRAM left for one layer's experts".into(),
                ));
            }
            let names: Vec<&str> = stage_names.into_iter().filter(|n| !n.is_empty()).collect();
            let m = cfg.moe.as_ref().expect("disk mode without MoE");
            Some(DiskIo::new(
                &ctx,
                &g,
                (cfg.n_layer, m.n_used, m.n_expert),
                &|i, n| format!("blk.{i}.{n}"),
                &names,
                &(resident_layers..span.end).collect::<Vec<_>>(),
                span.clone(),
                split_ref,
            )?)
        } else {
            g.prefetch_background();
            None
        };
        // Load-only sidecar handle when a split backbone runs without disk mode (all layers loaded into VRAM/GTT).
        let split_loader = if disk_io.is_none() {
            if let Some(manifest) = split_ref {
                let mut active = vec![false; cfg.n_layer];
                let first_name = stage_names[0];
                for i in span.clone() {
                    if manifest.tensor(&format!("blk.{i}.{first_name}")).is_some() {
                        active[i] = true;
                    }
                }
                let no_disk = vec![false; cfg.n_layer];
                Some(crate::disk_expert_store::DiskExpertStore::from_split_sidecar(
                    manifest,
                    &active,
                    &no_disk,
                    crate::disk_expert_store::RamBudgetPolicy::fixed(0),
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let mut layers: Vec<VkLayer> = Vec::with_capacity(cfg.n_layer);
        let mut max_conv_ch = 4usize;
        let mut max_v_dim = 4usize;
        let mut max_v_heads = 4usize;
        let hdmd = cfg.hadamard.as_ref();
        let hdmd_block_size = hdmd.map_or(0, |h| h.block_size as u32);
        let mut hdmd_signs: HashMap<u32, Arc<Buffer>> = HashMap::new();
        if let Some(h) = hdmd {
            for (&width, vals) in &h.signs {
                let bytes = bytemuck::cast_slice(vals);
                let buf = ctx
                    .create_device_buffer(bytes.len() as u64)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                ctx.upload(&buf, 0, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
                hdmd_signs.insert(width as u32, Arc::new(buf));
            }
        }
        let embd_inv_hadamard = hdmd.is_some_and(|h| h.needs_inverse("token_embd.weight"));

        // Weights that do not fit in free VRAM (minus room for KV cache, activations and the tables below) stay in
        // host-visible memory from some layer on: slower (read over PCIe every token) but it runs.
        // An untied token_embd is only gathered (one row per token), so a large one stays in host-visible
        // memory instead of taking 400-550 MiB of VRAM; so does Gemma 4's per-layer token table (1.5-1.8 GiB on
        // E2B / E4B, ~7 KB read per token). `OCAK_EMBD_VRAM=1` keeps both on the device.
        let embd_ti = req_tensor(&g, "token_embd.weight")?;
        let embd_gtt = crate::fit::table_in_host(&cfg, embd_ti, &span);
        let ple_gtt = g
            .tensor("per_layer_token_embd.weight")
            .is_some_and(|t| crate::fit::table_in_host(&cfg, t, &span));
        let mut cpu_split = None;
        let mut cpu_pool = None;
        let first_gtt_layer = if cfg.moe.is_some() {
            cfg.n_layer
        } else {
            let need = crate::fit::DenseLayout::of_layers(&g, &cfg, swa_plan.as_ref(), n_pages, span.clone());
            let discrete_reserve = need.reserve(Some(ctx.vram_bytes()), !ctx.is_integrated());
            // On an APU / integrated GPU, weights and KV share system RAM: reserve the KV cache + 512 MiB (at least
            // 768 MiB) so weights do not crowd out the KV cache or the desktop compositor.
            let uma_reserve = if std::env::var("OCAK_VRAM_RESERVE_MB").is_ok_and(|v| v.parse::<u64>().is_ok()) {
                discrete_reserve
            } else {
                need.reserve(None, false).max(768u64 << 20)
            };
            let (free, reserve) = match crate::gpu_mem::amd_telemetry(&ctx) {
                // On an APU, RADV splits unified memory into a DEVICE_LOCAL heap (ctx.vram_bytes()) and a smaller
                // non-device-local heap. Cap device-local weight placement by both the Vulkan DEVICE_LOCAL heap
                // (minus already-used carve-out) and effective free RAM.
                Some(t) if t.is_apu() => (
                    ctx.vram_bytes().saturating_sub(t.vram_used_bytes).min(t.effective_free_bytes()),
                    uma_reserve,
                ),
                Some(t) => (t.vram_total_bytes.saturating_sub(t.vram_used_bytes), discrete_reserve),
                // Other GPUs: the driver's memory budget (system RAM on an integrated GPU).
                None => match crate::gpu_mem::free_vram(&ctx) {
                    Some(f) if ctx.is_integrated() => (f, uma_reserve),
                    Some(f) => (f, discrete_reserve),
                    None => (u64::MAX, discrete_reserve),
                },
            };
            let mut first = need.first_host_layer(free, reserve);
            // Rather than leaving whole layers in host memory, let the CPU compute a part of every FFN when that is faster.
            // `OCAK_CPU_FFN=0` never does, `1` does whenever it is possible.
            let choice = std::env::var("OCAK_CPU_FFN").ok();
            let force = choice.as_deref().is_some_and(|v| v != "0");
            let may = choice.as_deref() != Some("0") && !crate::gpu_mem::is_uma(&ctx) && crate::fit::cpu_split_ok(&g, &cfg);
            #[cfg(test)]
            let given = TEST_CPU_SPLIT.get();
            #[cfg(not(test))]
            let given: Option<CpuSplit> = None;
            if given.is_some() || (first < cfg.n_layer && may) {
                if let Some((rates, pool)) = measure_rates(&ctx, &g) {
                    if let Some(sp) = given.or_else(|| need.cpu_split(free, reserve, cfg.n_ff, rates, force)) {
                        eprintln!(
                            "ocak: weights exceed free VRAM: the CPU helps with every layer ({} of {} FFN neurons, {} more over PCIe; \
                             CPU {:.0} GB/s, PCIe {:.0} GB/s)",
                            sp.host - sp.pcie,
                            cfg.n_ff,
                            sp.pcie,
                            rates.cpu / 1e9,
                            rates.pcie / 1e9
                        );
                        first = cfg.n_layer;
                        cpu_split = Some(sp);
                        cpu_pool = Some(pool);
                    }
                }
            }
            let hint = first < cfg.n_layer || cpu_split.is_some();
            if first < cfg.n_layer {
                eprintln!(
                    "ocak: weights exceed free VRAM: layers {first}.. ({} of {}) stay in host memory (slower)",
                    if whole { cfg.n_layer_phys - first } else { span.end - first },
                    cfg.n_layer_phys
                );
            }
            if hint {
                if let Some(s) = ocak_gguf::shrink::shrunk_header(&g) {
                    let small = crate::fit::DenseLayout::of_layers(&s, &cfg, swa_plan.as_ref(), n_pages, span.clone());
                    if small.first_host_layer(free, reserve) == cfg.n_layer {
                        eprintln!(
                            "ocak: a 3-bit copy would fit in VRAM, for some loss of quality: ocak shrink {}",
                            g.path.display()
                        );
                    }
                }
            }
            first
        };
        for (i, &kind) in cfg.layer_kinds.iter().enumerate() {
            if !span.contains(&i) {
                layers.push(elsewhere(&ctx)?);
                continue;
            }
            let src = cfg.layer_src[i];
            let routers = if cfg.two_streams(i).is_some() {
                let r = |s: &str| -> Result<_, EngineError> {
                    let (w, b) = (format!("blk.{src}.{s}.weight"), format!("blk.{src}.{s}.bias"));
                    let rows = if cfg.mhc.as_ref().is_some_and(|m| m.fixed_identity) { 4 } else { 8 };
                    if req_tensor(&g, &w)?.n_elems() != (rows * 2 * cfg.n_embd) as u64 || req_tensor(&g, &b)?.n_elems() != rows as u64 {
                        return Err(EngineError::Unsupported(format!("{w} has the wrong size")));
                    }
                    Ok((upload_f32(&ctx, &g, &w)?, upload_f32(&ctx, &g, &b)?))
                };
                Some([r("hc_attn_fn")?, r("hc_ffn_fn")?])
            } else {
                None
            };
            if src != i {
                // A later visit of a looped layer: the same weights, its own KV cache or recurrent state.
                let phys: &VkLayer = &layers[src];
                let p = |s: &str| format!("blk.{src}.{s}");
                let mixer = match (kind, &phys.mixer) {
                    (
                        LayerKind::FullAttn { kv_layer_idx, .. },
                        VkMixer::FullAttn {
                            wq,
                            wk,
                            wv,
                            wo,
                            bq,
                            bk,
                            bv,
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
                            attn_gate_w,
                            ..
                        },
                    ) => VkMixer::FullAttn {
                        wq: wq.clone(),
                        wk: wk.clone(),
                        wv: wv.clone(),
                        wo: wo.clone(),
                        bq: if bq.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_q.bias"))?)
                        } else {
                            None
                        },
                        bk: if bk.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_k.bias"))?)
                        } else {
                            None
                        },
                        bv: if bv.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_v.bias"))?)
                        } else {
                            None
                        },
                        bo: None,
                        attn_sinks: None,
                        q_norm: if q_norm.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_q_norm.weight"))?)
                        } else {
                            None
                        },
                        k_norm: if k_norm.is_some() {
                            Some(upload_f32(&ctx, &g, &p("attn_k_norm.weight"))?)
                        } else {
                            None
                        },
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
                        attn_gate_w: attn_gate_w.clone(),
                    },
                    (
                        LayerKind::DeltaNet { .. },
                        VkMixer::DeltaNet {
                            wqkv,
                            wgate,
                            walpha,
                            wbeta,
                            wout,
                            conv_state,
                            ssm_state,
                            n_k_heads,
                            n_v_heads,
                            state_dim,
                            k_conv,
                            conv_ch,
                            ..
                        },
                    ) => {
                        let state = |like: &Buffer| -> Result<Buffer, EngineError> {
                            let b = ctx
                                .create_device_buffer(like.size())
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            ctx.zero_buffer(&b).map_err(|e| EngineError::Backend(e.to_string()))?;
                            Ok(b)
                        };
                        VkMixer::DeltaNet {
                            wqkv: wqkv.clone(),
                            wgate: wgate.clone(),
                            walpha: walpha.clone(),
                            wbeta: wbeta.clone(),
                            wout: wout.clone(),
                            conv_w: upload_f32(&ctx, &g, &p("ssm_conv1d.weight"))?,
                            dt_bias: upload_f32(&ctx, &g, &p("ssm_dt.bias"))?,
                            ssm_a: upload_f32(&ctx, &g, &p("ssm_a"))?,
                            ssm_norm: upload_f32(&ctx, &g, &p("ssm_norm.weight"))?,
                            conv_state: state(conv_state)?,
                            ssm_state: state(ssm_state)?,
                            n_k_heads: *n_k_heads,
                            n_v_heads: *n_v_heads,
                            state_dim: *state_dim,
                            k_conv: *k_conv,
                            conv_ch: *conv_ch,
                        }
                    }
                    _ => return Err(EngineError::Unsupported("looped layer kind".into())),
                };
                layers.push(VkLayer {
                    cpu_ffn: None,
                    attn_norm: if cfg.pre_norms {
                        upload_f32(&ctx, &g, &p("attn_norm.weight"))?
                    } else {
                        mk(1)?
                    },
                    ffn_norm: if cfg.pre_norms {
                        upload_f32(&ctx, &g, &p(&cfg.ffn_norm_suffix))?
                    } else {
                        mk(1)?
                    },
                    post_attn_norm: if cfg.has_post_norms {
                        Some(upload_f32(&ctx, &g, &p("post_attention_norm.weight"))?)
                    } else {
                        None
                    },
                    post_ffw_norm: if cfg.has_post_norms {
                        Some(upload_f32(&ctx, &g, &p("post_ffw_norm.weight"))?)
                    } else {
                        None
                    },
                    routers,
                    mixer,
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
            let layer_gtt = i >= first_gtt_layer;
            let mut cpu_ffn = None;
            let mixer = match kind {
                LayerKind::FullAttn {
                    n_head_kv,
                    head_dim,
                    n_head,
                    n_rot,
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
                    let b = |s: &str| -> Result<Option<Buffer>, EngineError> {
                        if cfg.qkv_bias {
                            Ok(Some(upload_f32(&ctx, &g, &p(s))?))
                        } else {
                            Ok(None)
                        }
                    };
                    VkMixer::FullAttn {
                        wq: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        // Layers that read another layer's KV may omit K/V projections; Gemma 4 layers without a V
                        // projection use K as V (the same weights run twice).
                        // Gemma 4 layers that read another layer's KV never project K / V (every Gemma 4 step runs the
                        // batched layer loop, which checks `writes_kv`): a zero-row stand-in instead of the weights.
                        wk: match g.tensor(&p("attn_k.weight")) {
                            _ if cfg.spec().batched_decode && !writes_kv => unused_weight(&ctx)?,
                            Some(ti) => upload_weight_p(&ctx, &g, layer_gtt, ti, hdmd)?,
                            None => upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        },
                        wv: match g.tensor(&p("attn_v.weight")).or_else(|| g.tensor(&p("attn_k.weight"))) {
                            _ if cfg.spec().batched_decode && !writes_kv => unused_weight(&ctx)?,
                            Some(ti) => upload_weight_p(&ctx, &g, layer_gtt, ti, hdmd)?,
                            None => upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_q.weight"))?, hdmd)?,
                        },
                        wo: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_output.weight"))?, hdmd)?,
                        bq: b("attn_q.bias")?,
                        bk: b("attn_k.bias")?,
                        bv: b("attn_v.bias")?,
                        // gpt-oss has one, Qwen2 only biases on Q, K and V.
                        bo: g
                            .tensor(&p("attn_output.bias"))
                            .map(|_| upload_f32(&ctx, &g, &p("attn_output.bias")))
                            .transpose()?,
                        attn_sinks: g
                            .tensor(&p("attn_sinks.weight"))
                            .map(|_| upload_f32(&ctx, &g, &p("attn_sinks.weight")))
                            .transpose()?,
                        q_norm: if qk_norm {
                            // A non-default attention scale is folded into the query norm (see `ModelConfig::attn_scale`).
                            let mult = cfg.attn_scale.map_or(1.0, |sc| sc * (head_dim as f32).sqrt());
                            let mut w = g.tensor_to_f32(req_tensor(&g, &p("attn_q_norm.weight"))?);
                            w.iter_mut().for_each(|v| *v *= mult);
                            let buf = ctx
                                .create_device_buffer((w.len() * 4) as u64)
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            ctx.upload(&buf, 0, bytemuck::cast_slice(&w))
                                .map_err(|e| EngineError::Backend(e.to_string()))?;
                            Some(buf)
                        } else {
                            None
                        },
                        k_norm: if qk_norm {
                            Some(upload_f32(&ctx, &g, &p("attn_k_norm.weight"))?)
                        } else {
                            None
                        },
                        gated_q,
                        n_head_kv: n_head_kv as u32,
                        head_dim: head_dim as u32,
                        n_head: n_head as u32,
                        n_rot: n_rot as u32,
                        writes_kv,
                        kv_layer_idx,
                        sliding_window: sliding_window as u32,
                        rope_base,
                        use_rope_factors,
                        head_gate_w: if head_gate {
                            Some(upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?)
                        } else {
                            None
                        },
                        attn_gate_w: if attn_gate {
                            Some(upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?)
                        } else {
                            None
                        },
                    }
                }
                LayerKind::ShortConv { l_cache } => {
                    let state = mk(cfg.n_embd * (l_cache - 1))?;
                    ctx.zero_buffer(&state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    VkMixer::ShortConv {
                        in_proj: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("shortconv.in_proj.weight"))?, hdmd)?,
                        out_proj: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("shortconv.out_proj.weight"))?, hdmd)?,
                        conv_w: upload_f32(&ctx, &g, &p("shortconv.conv.weight"))?,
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
                    let conv_ch = (2 * n_k_heads + n_v_heads) * state_dim;
                    let v_dim = n_v_heads * state_dim;
                    max_conv_ch = max_conv_ch.max(conv_ch);
                    max_v_dim = max_v_dim.max(v_dim);
                    max_v_heads = max_v_heads.max(n_v_heads);
                    let conv_state = mk(conv_ch * (k_conv - 1))?;
                    let ssm_state = mk(n_v_heads * state_dim * state_dim)?;
                    ctx.zero_buffer(&conv_state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    ctx.zero_buffer(&ssm_state).map_err(|e| EngineError::Backend(e.to_string()))?;
                    VkMixer::DeltaNet {
                        wqkv: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_qkv.weight"))?, hdmd)?,
                        wgate: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("attn_gate.weight"))?, hdmd)?,
                        walpha: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ssm_alpha.weight"))?, hdmd)?,
                        wbeta: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ssm_beta.weight"))?, hdmd)?,
                        wout: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ssm_out.weight"))?, hdmd)?,
                        conv_w: upload_f32(&ctx, &g, &p("ssm_conv1d.weight"))?,
                        dt_bias: upload_f32(&ctx, &g, &p("ssm_dt.bias"))?,
                        ssm_a: upload_f32(&ctx, &g, &p("ssm_a"))?,
                        ssm_norm: upload_f32(&ctx, &g, &p("ssm_norm.weight"))?,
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
            let (gate, up, down, moe) = if g4_moe {
                // Gemma 4 MoE: dense MLP weights as usual, experts (fused gate|up, down) possibly in host memory.
                let gtt = i >= resident_layers;
                let place = if gtt && on_disk { Place::File } else { Place::memory(gtt) };
                let sc_layer = if split_ref.is_some() && place != Place::File {
                    if let Some(io) = disk_io.as_ref() {
                        Some(io.read_sidecar_layer_tensors(i)?)
                    } else if let Some(loader) = split_loader.as_ref() {
                        Some(loader.read_sidecar_layer_tensors(i)?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let gu_name = p("ffn_gate_up_exps.weight");
                let dn_name = p("ffn_down_exps.weight");
                let (exp_gu, gu_slice, gu_gtt) = upload_experts(
                    &ctx,
                    &g,
                    &req_expert_meta(&g, split_ref, &gu_name)?,
                    &gu_name,
                    sc_layer.as_deref().and_then(|v| v.first()).map(Vec::as_slice),
                    place,
                )?;
                let (exp_down, d_slice, d_gtt) = upload_experts(
                    &ctx,
                    &g,
                    &req_expert_meta(&g, split_ref, &dn_name)?,
                    &dn_name,
                    sc_layer.as_deref().and_then(|v| v.get(1)).map(Vec::as_slice),
                    place,
                )?;
                let rs = g.tensor_to_f32(req_tensor(&g, &p("ffn_gate_inp.scale"))?);
                let inv = 1.0 / (cfg.n_embd as f32).sqrt();
                let router_w: Vec<f32> = rs.iter().map(|v| v * inv).collect();
                let host_buf = |data: &[f32]| -> Result<Buffer, EngineError> {
                    let b = ctx
                        .create_device_buffer((data.len() * 4) as u64)
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    ctx.upload(&b, 0, bytemuck::cast_slice(data))
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    Ok(b)
                };
                (
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate.weight"))?, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up.weight"))?, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    Some(VkMoe {
                        g4: Some(VkG4Moe {
                            exp_gu,
                            exp_down,
                            gu_slice,
                            d_slice,
                            escale: upload_f32(&ctx, &g, &p("ffn_down_exps.scale"))?,
                            router_w: host_buf(&router_w)?,
                            pre2: upload_f32(&ctx, &g, &p("pre_ffw_norm_2.weight"))?,
                            post1: upload_f32(&ctx, &g, &p("post_ffw_norm_1.weight"))?,
                            post2: upload_f32(&ctx, &g, &p("post_ffw_norm_2.weight"))?,
                        }),
                        router: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate_inp.weight"))?, hdmd)?,
                        gate_inp_b: None,
                        gate_exps_b: None,
                        up_exps_b: None,
                        down_exps_b: None,
                        exp_probs_b: None,
                        shexp: None,
                        shexp_gate_inp: None,
                        g_slice: 0,
                        u_slice: 0,
                        d_slice: 0,
                        in_gtt: gu_gtt || d_gtt,
                        on_disk: place == Place::File,
                        cache: if gtt && cache_slots > 0 && gu_gtt && d_gtt {
                            let n = cfg.moe.as_ref().map_or(0, |m| m.n_expert);
                            if uma && place == Place::File {
                                crate::expert_cache::ExpertCache::new_uma_mapped(&ctx, &[gu_slice, d_slice], n, cache_slots)
                            } else {
                                crate::expert_cache::ExpertCache::new(&ctx, &[gu_slice, d_slice], n, cache_slots)
                            }
                        } else {
                            None
                        },
                    }),
                )
            } else if let Some(m) = cfg.moe.filter(|m| i >= m.leading_dense) {
                // The last `moe_gtt_layers` layers keep their experts in host-visible memory.
                let gtt = i >= resident_layers;
                let place = if gtt && on_disk { Place::File } else { Place::memory(gtt) };
                let sc_layer = if split_ref.is_some() && place != Place::File {
                    if let Some(io) = disk_io.as_ref() {
                        Some(io.read_sidecar_layer_tensors(i)?)
                    } else if let Some(loader) = split_loader.as_ref() {
                        Some(loader.read_sidecar_layer_tensors(i)?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let g_name = p("ffn_gate_exps.weight");
                let u_name = p("ffn_up_exps.weight");
                let d_name = p("ffn_down_exps.weight");
                let (gate, g_slice, g_gtt) = upload_experts(
                    &ctx,
                    &g,
                    &req_expert_meta(&g, split_ref, &g_name)?,
                    &g_name,
                    sc_layer.as_deref().and_then(|v| v.first()).map(Vec::as_slice),
                    place,
                )?;
                let (up, u_slice, u_gtt) = upload_experts(
                    &ctx,
                    &g,
                    &req_expert_meta(&g, split_ref, &u_name)?,
                    &u_name,
                    sc_layer.as_deref().and_then(|v| v.get(1)).map(Vec::as_slice),
                    place,
                )?;
                let (down, d_slice, d_gtt) = upload_experts(
                    &ctx,
                    &g,
                    &req_expert_meta(&g, split_ref, &d_name)?,
                    &d_name,
                    sc_layer.as_deref().and_then(|v| v.get(2)).map(Vec::as_slice),
                    place,
                )?;
                let router = upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate_inp.weight"))?, hdmd)?;
                let exp_probs_b = if let Some(name) = crate::config::router_bias_name(&g, i).filter(|_| m.sigmoid) {
                    Some(upload_f32(&ctx, &g, &name)?)
                } else {
                    None
                };
                let shexp = if m.n_ff_shexp > 0 {
                    Some([
                        upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_gate_shexp.weight"))?, hdmd)?,
                        upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up_shexp.weight"))?, hdmd)?,
                        upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down_shexp.weight"))?, hdmd)?,
                    ])
                } else {
                    None
                };
                let shexp_gate_inp = if shexp.is_some() {
                    g.tensor(&p("ffn_gate_inp_shexp.weight"))
                        .map(|ti| upload_weight_p(&ctx, &g, layer_gtt, ti, hdmd))
                        .transpose()?
                } else {
                    None
                };
                let gate_inp_b = g
                    .tensor(&p("ffn_gate_inp.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_gate_inp.bias")))
                    .transpose()?;
                let gate_exps_b = g
                    .tensor(&p("ffn_gate_exps.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_gate_exps.bias")))
                    .transpose()?;
                let up_exps_b = g
                    .tensor(&p("ffn_up_exps.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_up_exps.bias")))
                    .transpose()?;
                let down_exps_b = g
                    .tensor(&p("ffn_down_exps.bias"))
                    .map(|_| upload_f32(&ctx, &g, &p("ffn_down_exps.bias")))
                    .transpose()?;
                (
                    gate,
                    up,
                    down,
                    Some(VkMoe {
                        g4: None,
                        router,
                        gate_inp_b,
                        gate_exps_b,
                        up_exps_b,
                        down_exps_b,
                        exp_probs_b,
                        shexp,
                        shexp_gate_inp,
                        g_slice,
                        u_slice,
                        d_slice,
                        in_gtt: g_gtt || u_gtt || d_gtt,
                        on_disk: place == Place::File,
                        cache: if gtt && cache_slots > 0 && g_gtt && u_gtt && d_gtt {
                            if uma && place == Place::File {
                                crate::expert_cache::ExpertCache::new_uma_mapped(
                                    &ctx,
                                    &[g_slice, u_slice, d_slice],
                                    m.n_expert,
                                    cache_slots,
                                )
                            } else {
                                crate::expert_cache::ExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], m.n_expert, cache_slots)
                            }
                        } else {
                            None
                        },
                    }),
                )
            } else if let Some(sp) = cpu_split {
                let part = |n: &str, by_cols: bool| -> Result<_, EngineError> {
                    let ti = req_tensor(&g, &p(n))?;
                    Ok((upload_neuron_split(&ctx, &g, ti, sp, by_cols)?, ti.ty))
                };
                let (gs, gt) = part("ffn_gate.weight", false)?;
                let (us, ut) = part("ffn_up.weight", false)?;
                let (ds, dt) = part("ffn_down.weight", true)?;
                cpu_ffn = Some(CpuFfn {
                    neurons: sp.host - sp.pcie,
                    w: [gs.cpu_mem, us.cpu_mem, ds.cpu_mem],
                    ty: [gt, ut, dt],
                    gpu: [gs.cpu, us.cpu, ds.cpu],
                    pcie: match (gs.pcie, us.pcie, ds.pcie) {
                        (Some(a), Some(b), Some(c)) => Some([a, b, c]),
                        _ => None,
                    },
                });
                (gs.vram, us.vram, ds.vram, None)
            } else if let Some(gt) = g.tensor(&p("ffn_gate.weight")) {
                (
                    upload_weight_p(&ctx, &g, layer_gtt, gt, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up.weight"))?, hdmd)?,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    None,
                )
            } else {
                let (gw, uw) = upload_weight_split_gate_up(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_up.weight"))?, cfg.n_ff, hdmd)?;
                (
                    gw,
                    uw,
                    upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("ffn_down.weight"))?, hdmd)?,
                    None,
                )
            };
            if moe.as_ref().is_some_and(|m| m.on_disk && m.cache.is_none()) {
                return Err(EngineError::Backend(
                    "expert disk mode: the expert caches do not fit in VRAM".into(),
                ));
            }
            layers.push(VkLayer {
                routers,
                cpu_ffn,
                // OLMo 2 has no pre-norms: placeholder buffers keep the layer struct uniform.
                attn_norm: if cfg.pre_norms {
                    upload_f32(&ctx, &g, &p("attn_norm.weight"))?
                } else {
                    mk(1)?
                },
                ffn_norm: if cfg.pre_norms {
                    upload_f32(&ctx, &g, &p(&cfg.ffn_norm_suffix))?
                } else {
                    mk(1)?
                },
                post_attn_norm: if cfg.has_post_norms {
                    Some(upload_f32(&ctx, &g, &p("post_attention_norm.weight"))?)
                } else {
                    None
                },
                post_ffw_norm: if cfg.has_post_norms {
                    Some(upload_f32(&ctx, &g, &p("post_ffw_norm.weight"))?)
                } else {
                    None
                },
                mixer,
                gate,
                up,
                down,
                moe,
                ple: if cfg.per_layer_dim > 0 {
                    Some(VkPle {
                        inp_gate: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("inp_gate.weight"))?, hdmd)?,
                        proj: upload_weight_p(&ctx, &g, layer_gtt, req_tensor(&g, &p("proj.weight"))?, hdmd)?,
                        post_norm: upload_f32(&ctx, &g, &p("post_norm.weight"))?,
                    })
                } else {
                    None
                },
                out_scale: cfg.layer_out_scale.get(i).copied().unwrap_or(1.0),
            });
        }
        let embd = if crate::fit::table_on_card(&cfg, "token_embd.weight", &span) {
            upload_weight_p(&ctx, &g, embd_gtt, embd_ti, hdmd)?
        } else {
            unused_weight(&ctx)?
        };
        let out_norm = if cfg.logit_scale != 1.0 {
            // Logit multiplier (Muse Glimmer) folded into the final norm: the head is linear.
            let ti = g
                .tensor(&cfg.output_norm_name)
                .ok_or_else(|| EngineError::Unsupported(format!("missing {}", cfg.output_norm_name)))?;
            let data: Vec<f32> = g.tensor_to_f32(ti).iter().map(|v| v * cfg.logit_scale).collect();
            let buf = ctx
                .create_device_buffer((data.len() * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            ctx.upload(&buf, 0, bytemuck::cast_slice(&data))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            buf
        } else {
            upload_f32(&ctx, &g, &cfg.output_norm_name)?
        };
        let rope_factors = if let Some(f) = cfg.rope_factor_table(&g) {
            let buf = ctx
                .create_device_buffer((f.len() * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            ctx.upload(&buf, 0, bytemuck::cast_slice(&f))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            buf
        } else {
            mk(cfg.head_dim / 2)?
        };
        let output = if cfg.tied_output || !last {
            None
        } else {
            Some(upload_weight(&ctx, &g, req_tensor(&g, "output.weight")?, hdmd)?)
        };

        // Per-layer paged KV cache: one buffer per KV layer (`kv_off = 0`).
        // On UMA (APU / integrated GPU), start with a 256-page (4096-token) pool and grow on demand
        // (unless `OCAK_KV_GROW=0`) so normal chats don't reserve 1.4-2.6 GiB upfront.
        let kv_gtt = std::env::var("OCAK_KV_GTT").is_ok();
        let kv_grow = match std::env::var("OCAK_KV_GROW").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => uma,
        };
        let kv_cap_pages = if kv_grow { n_pages.min(256).max(64.min(n_pages)) } else { n_pages };
        let mut kv: Vec<Buffer> = Vec::with_capacity(cfg.n_kv_layers);
        let mut kv_page_words: Vec<usize> = Vec::with_capacity(cfg.n_kv_layers);
        let mut kv_is_swa: Vec<bool> = Vec::with_capacity(cfg.n_kv_layers);
        let mut init_kv_bytes = 0u64;
        let writers = cfg.kv_writers();
        for (i, (nkv, hd)) in cfg.kv_layer_dims().into_iter().enumerate() {
            // The KV cache of another card's layer takes no room here.
            let here = whole || span.contains(&writers[i]);
            let pw = if here { ocak_vk::kv_page_words(nkv, hd) } else { 0 };
            let is_swa = swa_plan.as_ref().is_some_and(|p| p.layer_swa.get(i).copied().unwrap_or(false));
            let pages = if is_swa {
                swa_plan.as_ref().map_or(kv_cap_pages, |p| p.pool_pages())
            } else {
                kv_cap_pages
            };
            let bytes = ((pages * pw) as u64 * 4).max(16);
            let buf = if kv_gtt {
                ctx.create_gtt_buffer(bytes).map_err(|e| EngineError::Backend(e.to_string()))?
            } else {
                ctx.create_device_buffer(bytes).map_err(|e| EngineError::Backend(e.to_string()))?
            };
            init_kv_bytes += bytes;
            kv.push(buf);
            kv_page_words.push(pw);
            kv_is_swa.push(is_swa);
        }
        if kv_grow && kv_cap_pages < n_pages {
            eprintln!(
                "ocak: growable KV pool: {} tokens ({} MiB) initially, grows up to {} tokens",
                kv_cap_pages * 16,
                init_kv_bytes >> 20,
                n_pages * 16
            );
        }
        let qd = cfg.n_head * cfg.head_dim;
        let max_hdmd_k = cfg.n_embd.max(cfg.n_ff).max(qd).max(max_v_dim);
        // (experts, experts used per token, n_embd) of the MoE scratch buffers; zero for dense models.
        let moe_dims = cfg.moe.map_or((0, 0, 0), |m| (m.n_expert, m.n_used, cfg.n_embd));
        let scratch_ff = cfg.moe.map_or(cfg.n_ff, |m| m.scratch_ff(cfg.n_ff));
        let canvas = match &cfg.canvas {
            Some(c) => Some(Canvas::load(&ctx, &g, &cfg, c.len, scratch_ff)?),
            None => None,
        };
        // Everything large is allocated by now, so the free VRAM is what the batch buffers below can use.
        let pb = match crate::gpu_mem::free_vram(&ctx) {
            Some(free) if cfg.moe.is_some() || cfg.both_ways != BothWays::No => {
                let row_floats = batch_row_floats(&cfg, max_conv_ch, max_v_dim, max_v_heads);
                let most = if on_disk {
                    PREFILL_BATCH_DISK
                } else if cfg.both_ways == BothWays::No {
                    PREFILL_BATCH_MOE
                } else {
                    PREFILL_BATCH_BOTH_WAYS
                        .min((n_pages * crate::seq_store::PAGE_TOKENS).next_power_of_two())
                        .max(PREFILL_BATCH_TIGHT)
                };
                let pb = fit_prefill_batch(most, free, row_floats as u64 * 4, swa_plan.as_ref().map(|p| p.chunk));
                // An integrated GPU copies no experts, and is slow enough for one layer over 2048 rows to take seconds.
                if crate::gpu_mem::is_uma(&ctx) && cfg.moe.is_some() {
                    pb.min(PREFILL_BATCH)
                } else {
                    pb
                }
            }
            _ if own_bytes <= ctx.vram_bytes() / 2 || moe_fits_512 => PREFILL_BATCH,
            _ => PREFILL_BATCH_TIGHT,
        };
        let head_gate_buf = mk(pb * cfg.n_head)?;
        let hdmd_buf = if hdmd.is_some() { mk(pb * max_hdmd_k)? } else { mk(4)? };
        // Gemma 4 per-layer embeddings: the model projection is split per layer (256 rows each) so every layer's
        // `[tok][256]` slice comes out of its own matmul.
        let (ple_tok, ple_proj, ple_proj_norm) = if cfg.per_layer_dim > 0 {
            let d = cfg.per_layer_dim;
            let tok = upload_weight_p(&ctx, &g, ple_gtt, req_tensor(&g, "per_layer_token_embd.weight")?, None)?;
            let mp = req_tensor(&g, "per_layer_model_proj.weight")?;
            let ty = WType::from_ggml(mp.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
            let rb = mp.row_bytes();
            let raw = g.tensor_data(mp);
            let mut per_layer = Vec::with_capacity(cfg.n_layer);
            for l in 0..cfg.n_layer {
                let slice = &raw[l * d * rb..(l + 1) * d * rb];
                let buf = ctx
                    .create_device_buffer(slice.len() as u64)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                ctx.upload_async(&buf, 0, slice).map_err(|e| EngineError::Backend(e.to_string()))?;
                per_layer.push(WeightBuf {
                    buf: Arc::new(buf),
                    ty,
                    k: mp.ne[0] as u32,
                    m: d as u32,
                    hadamard: false,
                    gdn_v_perm: false,
                });
            }
            (Some(tok), per_layer, Some(upload_f32(&ctx, &g, "per_layer_proj_norm.weight")?))
        } else {
            (None, Vec::new(), None)
        };
        let ple_total = cfg.per_layer_dim * cfg.n_layer;
        let ones = {
            // Unit norm weights: per-head norms (<= 512) and the embedding norm (Muse Glimmer).
            let n1 = cfg.n_embd.max(512);
            let b = mk(n1)?;
            ctx.upload(&b, 0, bytemuck::cast_slice(&vec![1.0f32; n1]))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            b
        };
        let all_tiled = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("blk.") && t.n_dims >= 2)
            .all(|t| WType::from_ggml(t.ty).map(ocak_vk::has_tiled_qmm).unwrap_or(false));
        let prefill_chunk = if all_tiled { pb } else { SLOW_PREFILL_CHUNK };
        let expert_trace = ExpertTrace::from_env(&ctx, &cfg).filter(|_| whole);
        // Slot ids of a whole cached batch (fewer than 32 tokens, see `record_moe_ffn`), looked up in groups.
        let cache_slot_ids = ctx
            .create_device_buffer((32 * crate::expert_cache::MAX_IDS * 4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let cache_misses = ctx
            .create_device_buffer(((1 + 2 * crate::expert_cache::MAX_IDS) * 4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let stats_every = std::env::var("OCAK_EXPERT_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let cpu_ffn_io = std::sync::Mutex::new(if let (Some(sp), Some(pool)) = (cpu_split, cpu_pool) {
            let mk = |n: usize| ctx.create_shared_buffer(n as u64).map_err(|e| EngineError::Backend(e.to_string()));
            let mut xn = mk(cfg.n_embd * 4 + 4)?;
            xn.bytes_mut().fill(0);
            Some(CpuFfnIo {
                xn,
                o: mk(cfg.n_embd * 4)?,
                seq: 0,
                due: None,
                gate: vec![0.0; sp.host - sp.pcie],
                up: vec![0.0; sp.host - sp.pcie],
                act: vec![0.0; sp.host - sp.pcie],
                pool,
            })
        } else {
            None
        });
        // Result of the host-memory neurons when the GPU computes them (prompts).
        let o_host = cpu_split
            .is_some()
            .then(|| ctx.create_device_buffer((pb * cfg.n_embd * 4) as u64))
            .transpose()
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if uma {
            ctx.upload_flush();
            g.unmap_pages();
        }
        let mask_lora = (whole && mask_drafts(&cfg) > 0).then(|| MaskLora::load(&ctx, &g, &cfg)).flatten();
        Ok(Self {
            span,
            hand_over: Vec::new(),
            stats_every,
            stats_tokens: 0,
            expert_trace,
            cache_slot_ids,
            cache_misses,
            prefill_chunk,
            pacer: crate::submit_pace::SubmitPacer::for_device(LAYERS_PER_SUBMIT, ctx.is_amd_apu()).whole_batches(on_disk),
            prefill_max: pb,
            hidden_tail: None,
            tap_layers: Vec::new(),
            tap_buf: None,
            tap_accum: Vec::new(),
            tap_steps: false,
            cpu_ffn_io,
            disk: std::sync::Mutex::new(disk_io),
            o_host,
            tap_max_rows: 0,
            kv,
            kv_page_words,
            kv_is_swa,
            kv_cap_pages,
            kv_max_pages: n_pages,
            kv_gtt,
            swa: match swa_plan {
                Some(plan) => Some(VkSwa {
                    plan,
                    lease: 0,
                    pt: mk((n_pages * 8).max(64))?,
                    last: Vec::new(),
                }),
                None => None,
            },
            pt_buf: mk((n_pages * 8).max(64))?,
            pt_last: Vec::new(),
            max_pages: (n_pages * 8).max(64),
            x: mk(pb * cfg.n_embd)?,
            xn: mk(pb * cfg.n_embd)?,
            streams: mk(if cfg.mhc.is_some() { pb * 2 * cfg.n_embd } else { 1 })?,
            stream_coef: mk(if cfg.mhc.is_some() { pb * 8 } else { 1 })?,
            qg: mk(pb * 2 * qd)?,
            q: mk(pb * qd)?,
            q_gate: mk(pb * qd)?,
            k: mk(pb * cfg.kv_dim())?,
            v: mk(pb * cfg.kv_dim())?,
            attn: mk(pb * qd)?,
            o: mk(pb * cfg.n_embd)?,
            bcx: mk(pb * 3 * cfg.n_embd)?,
            qkv_raw: mk(pb * max_conv_ch)?,
            qkv_conv: mk(pb * max_conv_ch)?,
            z_buf: mk(pb * max_v_dim)?,
            alpha_buf: mk(pb * max_v_heads)?,
            beta_buf: mk(pb * max_v_heads)?,
            dn_out: mk(pb * max_v_dim)?,
            dn_norm: mk(pb * max_v_dim)?,
            gate: mk(pb * scratch_ff)?,
            up: mk(pb * scratch_ff)?,
            act: mk(pb * scratch_ff)?,
            ple_tok,
            ple_proj,
            ple_proj_norm,
            ple_raw: mk(pb * ple_total)?,
            ple_tmp: mk(pb * ple_total)?,
            ple_buf: mk(pb * ple_total)?,
            ones,
            router_logits: mk(pb * moe_dims.0)?,
            top_ids: mk(pb * moe_dims.1)?,
            top_w: mk(pb * moe_dims.1)?,
            moe_tmp: mk(pb * moe_dims.1 * moe_dims.2)?,
            moe_list: mk(moe_dims.0 * (pb + 1))?,
            moe_stage,
            hidden_buf: mk(cfg.n_embd)?,
            logits_buf: mk(cfg.n_vocab)?,
            hidden_buf2: mk(max_verify() * cfg.n_embd)?,
            logits_buf2: mk(max_verify() * cfg.n_vocab)?,
            multi_logits_buf: None,
            batch_logits_buf: None,
            argmax_buf: mk(max_verify())?,
            hdmd_block_size,
            hdmd_signs,
            embd_inv_hadamard,
            hdmd_buf,
            rec_snaps: None,
            slot_states: Vec::new(),
            slot_scratch: None,
            logits: vec![0.0; cfg.n_vocab],
            hidden: vec![0.0; cfg.n_embd],
            layers,
            embd,
            out_norm,
            rope_factors,
            ds_buf: mk(cfg.n_deepstack.max(1) * cfg.n_embd)?,
            ds_batch_buf: mk(cfg.n_deepstack.max(1) * pb * cfg.n_embd)?,
            img_pos_buf: mk(pb * 3)?,
            image_batch: None,
            slot_rows: Vec::new(),
            slot_hiddens: None,
            image_vis_end: 0,
            canvas,
            denoising: false,
            mask_lora,
            drafting: false,
            draft_len: Default::default(),
            media_audio: false,
            rope_delta: 0,
            pending_image: None,
            step_last: None,
            step_ahead: None,
            head_gate_buf,
            output,
            cfg,
            ctx,
        })
    }
}
