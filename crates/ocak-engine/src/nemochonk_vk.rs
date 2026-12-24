//! Vulkan executor for Mistral 5 (`nemochonk`, e.g. NemoChonk-Nano-95B-A7B-Preview).
//!
//! Shares `NemoChonkCfg` with `nemochonk_exec.rs` (CPU reference) and reuses `ocak-vk`'s
//! int8 matmul/matvec, `ssm_conv_silu`, `gdp_step`, `hc3_read`/`hc3_write`, `relu2_clamp`,
//! `moe_topk` (up to 512 experts), `moe_group`, `qmm_grouped`/`qmv_id_batch`, and `ExpertCache`
//! for automatic VRAM + host-memory MoE splitting on consumer GPUs (e.g. 12 GB RX 6700 XT).

use std::sync::Arc;

use ocak_cpu::gemv::gemm_serial;
use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use ocak_vk::{Buffer, VkContext, WType};
use rayon::prelude::*;

use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::{copy_experts_first, ExpertCache};
use crate::nemochonk_exec::{relu2_clamp_scalar, NemoChonkCfg};
use crate::seq_store::{RowSeq, SeqShape, SeqStore, PAGE_TOKENS};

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
    let buf = ctx
        .create_device_buffer(bytes.len().max(4) as u64)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    ctx.upload(&buf, 0, bytes).map_err(|e| EngineError::Backend(e.to_string()))?;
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

pub(crate) fn upload_experts(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    ti: &TensorInfo,
    gtt: bool,
) -> Result<(WeightBuf, u64, bool), EngineError> {
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let n_exp = ti.ne[2].max(1);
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
            ty,
            k: ti.ne[0] as u32,
            m: ti.ne[1] as u32,
        },
        slice_bytes,
        in_gtt,
    ))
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
    },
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
    /// Logits of the rows of a multi-slot step.
    row_logits: Vec<Vec<f32>>,
    /// `OCAK_NEMOCHONK_PROF=1`: per-token decode phase times, printed every 32 tokens.
    prof: Option<[f64; 5]>,
    /// VRAM buffer that CPU-tier expert tensors stream through, a range of experts at a time, so a prefill chunk of
    /// at least `STREAM_MIN_BT` tokens runs those layers' routed experts on the GPU (grouped matmul) instead of the CPU.
    stream: Option<Buffer>,
    /// The `moe_list` counts and entries of one streamed range of experts.
    moe_list_chunk: Buffer,
}

/// Smallest prefill chunk whose CPU-tier experts stream through VRAM: moving a layer's experts (~0.9 GiB) costs about
/// as much as ~60 tokens of CPU expert work, and nearly every expert is in use from a few dozen tokens on.
const STREAM_MIN_BT: u32 = 64;

impl NemoChonkVkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemoChonkCfg::from_gguf(&g)?;
        let ctx = VkContext::new().map_err(|e| EngineError::Backend(e.to_string()))?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        // Prefill chunk: every chunk re-reads the GTT experts over PCIe (~12.5 GiB on a 12 GB card) and streams the
        // CPU-tier ones through VRAM, a fixed cost per chunk, so a large chunk amortizes it (IQ2_S, 1024-token prompt:
        // 256 -> 117, 512 -> 148, 1024 -> 169 tok/s; decode unchanged).
        let pb = std::env::var("OCAK_NEMOCHONK_PB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1024)
            .clamp(32, 1024);

        // Large untied embedding table goes to GTT (only row-gathered, never multiplied).
        let embd_ti = req_t(&g, "token_embd.weight")?;
        let tok_embd = upload_weight(&ctx, &g, embd_ti, embd_ti.n_bytes > (64 << 20))?;
        let output_norm = upload_f32(&ctx, &req_f32_vec(&g, "output_norm.weight")?)?;
        let hc_head_read = req_arr3(&g, "hc_head_read.weight")?;
        let output = upload_weight(&ctx, &g, req_t(&g, "output.weight")?, false)?;

        // Allocate KV caches (8 MQA layers x 1 KV head x 256 dim -> very small) and GDP states first.
        let n_pages = max_ctx.div_ceil(PAGE_TOKENS);
        let conv_ch = cfg.gdp_conv_channels();
        let shape = SeqShape {
            n_rec: cfg.n_gdp_layers(),
            conv_bytes: ((cfg.ssm_d_conv - 1) * conv_ch * 4) as u64,
            state_bytes: (cfg.ssm_n_group * cfg.ssm_v_dim * cfg.ssm_d_state * 4) as u64,
            kv_page_bytes: vec![ocak_vk::kv_page_words(1, cfg.head_dim) as u64 * 4; cfg.n_mqa_layers()],
            max_ctx,
        };
        let seq = SeqStore::new(Arc::clone(&ctx), shape)?;

        // Scratch buffers
        let mk = |n_f32: usize| -> Result<Buffer, EngineError> {
            ctx.create_device_buffer((n_f32.max(1) * 4) as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        let ne = cfg.n_embd;
        let hd_tot = cfg.ssm_n_group * cfg.ssm_d_state;
        let hv_tot = cfg.ssm_d_inner;
        let max_ff = cfg.n_ff.iter().copied().max().unwrap_or(0).max(1);
        let max_ff_exp = cfg.n_ff_exp.iter().copied().max().unwrap_or(0).max(1);
        let q_max = (cfg.n_head * cfg.head_dim).max(hd_tot);
        let k_max = cfg.head_dim.max(hd_tot * cfg.ssm_r);
        let v_max = cfg.head_dim.max(hv_tot * cfg.ssm_r);

        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let pt_bytes: &[u8] = bytemuck::cast_slice(&pt_vec);
        let pt = ctx
            .create_device_buffer(pt_bytes.len().max(4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        ctx.upload(&pt, 0, pt_bytes).map_err(|e| EngineError::Backend(e.to_string()))?;

        let b = VkScratch {
            streams: mk(pb * 3 * ne)?,
            tmp: mk(pb * ne)?,
            cur: mk(pb * ne)?,
            shortcut: mk(pb * ne)?,
            upd: mk(pb * ne)?,
            q: mk(pb * q_max)?,
            k: mk(pb * k_max)?,
            v: mk(pb * v_max)?,
            qkv_raw: mk(pb * conv_ch)?,
            qkv_conv: mk(pb * conv_ch)?,
            alpha: mk(pb * cfg.ssm_n_group)?,
            beta: mk(pb * cfg.ssm_n_group * cfg.ssm_r)?,
            gdp_out: mk(pb * hv_tot)?,
            gdp_gate: mk(pb * hv_tot)?,
            attn_out: mk(pb * cfg.n_head * cfg.head_dim)?,
            ffn_mid: mk(pb * max_ff)?,
            r_logits: mk(pb * cfg.n_expert)?,
            top_ids: mk(pb * cfg.n_used)?,
            top_w: mk(pb * cfg.n_used)?,
            moe_list: mk(cfg.n_expert + cfg.n_expert * pb)?,
            cache_ids: mk(pb * cfg.n_used)?,
            cache_misses: mk(pb * cfg.n_used * 2)?,
            lat_in: mk(pb * cfg.moe_latent)?,
            lat_out: mk(pb * cfg.moe_latent)?,
            e_up: mk(pb * cfg.n_used * max_ff_exp)?,
            e_tmp: mk(pb * cfg.n_used * cfg.moe_latent)?,
            sh_mid: mk(pb * max_ff_exp)?,
            sh_out: mk(pb * ne)?,
            logits: mk(SLOT_ROWS * cfg.n_vocab)?,
            argmax_out: mk(4)?,
            pt,
        };

        // Upload non-expert layer weights first so we know exact remaining VRAM for MoE experts & caches.
        let mut moe_layer_indices = Vec::new();
        for i in 0..cfg.n_layer {
            if cfg.n_ff_exp[i] > 0 {
                moe_layer_indices.push(i);
            }
        }
        // Real per-layer expert bytes: quant mixes differ between layers (e.g. a few IQ3_S `down` layers among IQ2_XS
        // ones, 1.10 vs 0.89 GiB), so sizing every layer like the first one under-fills VRAM and GTT.
        let moe_layer_bytes: Vec<u64> = moe_layer_indices
            .iter()
            .map(|&i| {
                let u = g.tensor(&format!("blk.{i}.ffn_up_exps.weight")).map_or(0, |t| t.n_bytes);
                let d = g.tensor(&format!("blk.{i}.ffn_down_exps.weight")).map_or(0, |t| t.n_bytes);
                u + d
            })
            .collect();

        // amdgpu's figures on an AMD GPU, else the driver's memory budget (the heap size when it has none).
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let free_vram = match &tel {
            Some(t) => t.vram_total_bytes.saturating_sub(t.vram_used_bytes),
            None => crate::gpu_mem::free_vram(&ctx).unwrap_or(ctx.vram_bytes()),
        };
        let free_gtt = match &tel {
            Some(t) if t.gtt_total_bytes > 0 => t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes),
            // Host-visible memory elsewhere is system RAM: what is available, at most 16 GiB.
            _ => crate::gpu_mem::clamp_to_host(16u64 << 30),
        };
        // KV caches, recurrent states, scratch buffers and output.weight are already allocated above, so 512 MiB
        // (matching Qwen4) leaves comfortable driver headroom while fitting an extra MoE layer in VRAM on 12 GB cards.
        let reserve: u64 = std::env::var("OCAK_VRAM_RESERVE_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(512)
            << 20;
        let gtt_reserve: u64 = std::env::var("OCAK_GTT_RESERVE_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(768)
            << 20; // keep GTT headroom for command submission & staging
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
        }
        let exp_budget = free_vram.saturating_sub(reserve).saturating_sub(trunk_non_exp);
        let gtt_budget = free_gtt.saturating_sub(gtt_reserve);
        let n_moe = moe_layer_indices.len();
        // First-fit placement with each layer's real size: VRAM first, then GTT, the rest from the mmap'd file on the CPU.
        // 0 = VRAM, 1 = GTT, 2 = CPU.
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
        let count = |t: u8| tier.iter().filter(|&&x| x == t).count();
        let (resident_moe, gtt_moe, cpu_moe) = (count(0), count(1), count(2));
        // Leftover VRAM goes first to the prefill stream buffer when some layers run on the CPU: up to the largest
        // CPU-tier expert tensor, in whole experts of the largest slice, and only if it holds a useful range (32).
        let stream_bytes: u64 = if cpu_moe > 0 && std::env::var("OCAK_NEMOCHONK_STREAM").map_or(true, |v| v != "0") {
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
                Some(n) if n >= 32 => n * slice_max,
                _ => 0,
            }
        } else {
            0
        };
        vram_left -= stream_bytes;
        // Spend leftover VRAM budget on per-layer ExpertCache LRU slots for GTT MoE layers (only when every routed
        // expert of a token fits: ExpertCache needs at least n_used slots).
        let per_exp_bytes = (0..n_moe)
            .filter(|&j| tier[j] == 1)
            .map(|j| moe_layer_bytes[j] / cfg.n_expert.max(1) as u64)
            .max()
            .unwrap_or(0);
        let cache_slots: usize = if gtt_moe > 0 && per_exp_bytes > 0 {
            ((vram_left / gtt_moe as u64 / per_exp_bytes) as usize).min(cfg.n_expert)
        } else {
            0
        };
        // Only enable the LRU cache when enough slots fit to get real hits (>= 1/8 of experts, e.g. 64 of 512).
        // A tiny cache (e.g. 16/512 slots) thrashes every token and wastes GPU time in moe_cache_fill.
        let min_useful_slots = (cfg.n_expert / 8).max(cfg.n_used);
        let cache_slots = if cache_slots >= min_useful_slots { cache_slots } else { 0 };
        eprintln!(
            "ocak: nemochonk vk: {} layers ({} GDP, {} MQA, {} MoE: {} VRAM + {} GTT [{} LRU slots/layer] + {} CPU-mmap{}), max_ctx={}, pb={}",
            cfg.n_layer,
            cfg.n_gdp_layers(),
            cfg.n_mqa_layers(),
            n_moe,
            resident_moe,
            gtt_moe,
            cache_slots,
            cpu_moe,
            if stream_bytes > 0 {
                format!(", {} MiB prefill stream", stream_bytes >> 20)
            } else {
                String::new()
            },
            max_ctx,
            pb
        );

        let mut layers = Vec::with_capacity(cfg.n_layer);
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
                let storage = if tier[idx_moe] == 2 {
                    MoeStorage::Cpu {
                        up_ti: req_t(&g, &p("ffn_up_exps.weight"))?.clone(),
                        down_ti: req_t(&g, &p("ffn_down_exps.weight"))?.clone(),
                    }
                } else {
                    let gtt = tier[idx_moe] == 1;
                    let (up_exps, u_slice, u_gtt) = upload_experts(&ctx, &g, req_t(&g, &p("ffn_up_exps.weight"))?, gtt)?;
                    let (down_exps, d_slice, d_gtt) = upload_experts(&ctx, &g, req_t(&g, &p("ffn_down_exps.weight"))?, gtt)?;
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

        let stream = if stream_bytes > 0 {
            Some(
                ctx.create_device_buffer(stream_bytes)
                    .map_err(|e| EngineError::Backend(e.to_string()))?,
            )
        } else {
            None
        };
        let moe_list_chunk = ctx
            .create_device_buffer(((cfg.n_expert + cfg.n_expert * pb) * 4) as u64)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let mut exec = Self {
            g,
            ctx,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            row_logits: Vec::new(),
            prof: std::env::var("OCAK_NEMOCHONK_PROF").is_ok_and(|v| v != "0").then_some([0.0; 5]),
            stream,
            moe_list_chunk,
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
            let g_warm = Arc::clone(&exec.g);
            std::thread::spawn(move || {
                for ti in &cpu_tis {
                    let raw = g_warm.tensor_data(ti);
                    if !raw.is_empty() {
                        unsafe {
                            libc::madvise(raw.as_ptr() as *mut libc::c_void, raw.len(), libc::MADV_WILLNEED);
                        }
                    }
                }
            });
        }
        Ok(exec)
    }

    fn record_proj(rec: &mut ocak_vk::Recorder<'_>, w: &WeightBuf, x: &Buffer, y: &Buffer, y_off: u64, bt: u32) {
        if bt == 1 {
            rec.qmv(w.ty, &w.buf, 0, x, 0, y, y_off, w.k, w.m);
        } else {
            rec.qmm(w.ty, &w.buf, 0, x, 0, y, y_off, w.k, w.m, bt);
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
        let mut rec = self.ctx.begin();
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

        for li in 0..self.cfg.n_layer {
            let l = &self.layers[li];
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
                VkMixer::Mqa { wq, wk, wv, wo, mqa_idx } => {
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
                    rec.barrier();
                    if bt >= 16 {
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
                    } else {
                        let qd = (nh * hd) as u64;
                        for t in 0..bt as u64 {
                            let (kv, pos) = seqs
                                .get(t as usize)
                                .map_or((kv, pos0 as u32 + t as u32), |(s, p)| (&s.kv[*mqa_idx], *p));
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
                    Self::record_proj(&mut rec, up, &self.b.cur, &self.b.ffn_mid, 0, bt);
                    rec.barrier();
                    rec.relu2_clamp(&self.b.ffn_mid, 0, &self.b.ffn_mid, 0, bt * up.m, self.cfg.relu_clamp);
                    rec.barrier();
                    Self::record_proj(&mut rec, down, &self.b.ffn_mid, &self.b.upd, 0, bt);
                    rec.barrier();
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
                                rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
                                rec.barrier();
                                let stage_gtt = *in_gtt
                                    && bt >= STREAM_MIN_BT
                                    && copy_experts_first(&self.ctx, bt, 256, &[up_exps.ty, down_exps.ty])
                                    && self.stream.is_some()
                                    && std::env::var("OCAK_NEMOCHONK_GTT_STAGE").map_or(true, |v| v != "0");
                                if stage_gtt {
                                    let stream = self.stream.as_ref().expect("checked above");
                                    for (pass, (wb, slice)) in [(up_exps, *u_slice), (down_exps, *d_slice)].into_iter().enumerate() {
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
                                            let n = e1 - e0;
                                            rec.copy_buf_region(&wb.buf, e0 as u64 * slice, stream, 0, n as u64 * slice);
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
                                                wb.ty,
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
                                                wb.k,
                                                wb.m,
                                                n,
                                                Some(list),
                                                bt,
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
                                        0,
                                        ld,
                                        n_used,
                                        bt,
                                        &self.b.e_up,
                                        0,
                                        up_exps.k,
                                        up_exps.m,
                                        n_exp,
                                        list,
                                        bt,
                                    );
                                    rec.barrier();
                                    rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * *n_ff_exp, self.cfg.relu_clamp);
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
                                        bt * n_used,
                                        &self.b.e_tmp,
                                        0,
                                        down_exps.k,
                                        down_exps.m,
                                        n_exp,
                                        list,
                                        bt,
                                    );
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
                            }
                            rec.barrier();
                            rec.add_scaled_id_tokens(&self.b.lat_out, 0, &self.b.e_tmp, 0, &self.b.top_w, ld, 0, n_used, true, bt);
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
                                    rec = self.ctx.begin();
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
                            rec = self.ctx.begin();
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
                }
            }
        }

        if !seqs.is_empty() {
            // The logits of every row, read by `forward_multi_slot`.
            rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, self.hc_head_read);
            rec.barrier();
            rec.rms_norm_batch(&self.b.tmp, 0, &self.output_norm, 0, &self.b.cur, 0, ne, eps, bt);
            rec.barrier();
            Self::record_proj(&mut rec, &self.output, &self.b.cur, &self.b.logits, 0, bt);
            rec.barrier();
            let mut out = vec![0.0f32; tokens.len() * self.cfg.n_vocab];
            rec.finish_and_read(&mut [(&self.b.logits, 0, bytemuck::cast_slice_mut(&mut out))])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.row_logits.extend(out.chunks(self.cfg.n_vocab).map(<[f32]>::to_vec));
            return Ok(None);
        }

        // Final readout for the last token in the chunk.
        let last_off = ((bt - 1) * ne) as u64;
        if want_logits || want_hidden || argmax {
            rec.hc3_read(&self.b.streams, &self.b.tmp, ne, bt, self.hc_head_read);
            rec.barrier();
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
        rec.finish_and_wait().map_err(|e| EngineError::Backend(e.to_string()))?;
        if let Some(p) = self.prof.as_mut().filter(|_| bt == 1) {
            p[2] += tf.elapsed().as_secs_f64();
            p[3] += t_start.elapsed().as_secs_f64();
            p[4] += 1.0;
            if (p[4] as u32).is_multiple_of(32) {
                let n = p[4] * 1e-3;
                eprintln!(
                    "nemochonk decode ms/token: cpu-layer gpu wait + readback {:.2}, cpu experts {:.2}, final gpu wait {:.2}, total {:.2}",
                    p[0] / n,
                    p[1] / n,
                    p[2] / n,
                    p[3] / n
                );
                *p = [0.0; 5];
                let (mut h, mut m) = (0u64, 0u64);
                for l in &self.layers {
                    if let VkFfn::Moe {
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
                        "nemochonk expert cache: {:.1}% hits ({h} / {})",
                        h as f64 * 100.0 / (h + m) as f64,
                        h + m
                    );
                }
            }
        }

        if want_hidden {
            self.ctx
                .download(&self.b.cur, 0, bytemuck::cast_slice_mut(&mut self.last_hidden))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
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
        for l in &self.layers {
            if let VkFfn::Moe {
                storage: MoeStorage::Gpu { cache: Some(c), .. },
                ..
            } = &l.ffn
            {
                c.add_to(&mut t, &self.ctx, self.cfg.n_expert);
                any = true;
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
                    storage: MoeStorage::Gpu { cache: Some(c), .. },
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
        self.seq.reset()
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
}
