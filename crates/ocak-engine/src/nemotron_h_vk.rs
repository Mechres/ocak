//! Vulkan executor for NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`, e.g. Nemotron 3 Nano 30B-A3B).
//!
//! Shares `NemotronHCfg` with `nemotron_h_exec.rs` (CPU reference). Mamba2 layers use the `mamba2_conv` and
//! `mamba2_scan` kernels (the scan carries the `D` skip and the `silu(z)` gate), attention layers the paged GQA
//! kernels without RoPE, and MoE layers the squared-ReLU expert path of `nemochonk_vk.rs`: routed experts in VRAM,
//! in host memory (GTT, with an `ExpertCache` of VRAM slots) or, past the GTT cap, on the CPU from the mmap'd file.

use std::sync::Arc;

use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{Buffer, VkContext};

use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::ExpertCache;
use crate::nemochonk_vk::{cpu_latent_experts, upload_experts, upload_f32, upload_weight, WeightBuf};
use crate::nemotron_h_exec::{weight_scales, NemotronHCfg, NhKind};

const PAGE_TOKENS: usize = 16;

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn req_t<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name)
        .ok_or_else(|| EngineError::Unsupported(format!("nemotron_h: missing tensor {name}")))
}

fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    Ok(g.tensor_to_f32(req_t(g, name)?))
}

/// A projection weight with its per-tensor output scale (`X.scale`, 1.0 when absent).
struct Wt {
    w: WeightBuf,
    s: f32,
}

impl std::ops::Deref for Wt {
    type Target = WeightBuf;
    fn deref(&self) -> &WeightBuf {
        &self.w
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
    /// Layers past VRAM + the GTT cap run their routed experts on the CPU from the mmap'd GGUF.
    Cpu { up_ti: TensorInfo, down_ti: TensorInfo },
}

#[allow(clippy::large_enum_variant)]
enum VkOp {
    Mamba {
        ssm_in: Wt,
        conv_w: Buffer,
        conv_b: Buffer,
        dt_b: Buffer,
        a: Buffer,
        d: Buffer,
        norm: Buffer,
        ssm_out: Wt,
        idx: usize,
    },
    Attn {
        wq: Wt,
        wk: Wt,
        wv: Wt,
        wo: Wt,
        n_kv: u32,
        idx: usize,
    },
    Dense {
        up: Wt,
        down: Wt,
    },
    Moe {
        gate_inp: Wt,
        exp_probs_b: Option<Buffer>,
        latent_down: Option<Wt>,
        latent_up: Option<Wt>,
        n_exp: u32,
        storage: MoeStorage,
        up_shexp: Option<Wt>,
        down_shexp: Option<Wt>,
    },
}

struct VkLayer {
    norm: Buffer,
    op: VkOp,
}

struct VkScratch {
    x: Buffer,
    cur: Buffer,
    upd: Buffer,
    zxd: Buffer,
    xbc: Buffer,
    y: Buffer,
    yn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    ffn_mid: Buffer,
    r_logits: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    moe_list: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    e_up: Buffer,
    e_tmp: Buffer,
    lat_in: Buffer,
    lat_out: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    no_bias: Buffer,
    logits: Buffer,
    argmax_out: Buffer,
    pt: Buffer,
}

/// One sequence's KV caches (room for `cap` tokens) and Mamba states; without buffers for a slot that has none yet.
#[derive(Default)]
struct SeqSet {
    conv: Vec<Buffer>,
    ssm: Vec<Buffer>,
    kv: Vec<Buffer>,
    cap: usize,
}

/// A sequence in host memory: its Mamba states and the KV pages of its first `len` tokens, back to back.
struct Parked {
    data: Vec<u8>,
    len: usize,
}

/// One row of a multi-sequence step.
struct RowSeq {
    slot: usize,
    pos: usize,
}

pub struct NemotronHVkExec {
    g: Arc<GgufFile>,
    ctx: Arc<VkContext>,
    cfg: NemotronHCfg,
    max_ctx: usize,
    pb: usize,
    /// Layers per prefill submission: a long chunk in one submit can pass amdgpu's 2 s hang timeout.
    split_layers: usize,
    pacer: crate::submit_pace::SubmitPacer,
    attn_pacer: crate::submit_pace::SubmitPacer,
    /// Early submission layer for decode (`bt == 1`, 0 = off): lets the GPU start while the CPU records the rest.
    decode_split: usize,
    tok_embd: WeightBuf,
    output_norm: Buffer,
    output: Wt,
    layers: Vec<VkLayer>,
    conv_states: Vec<Buffer>,
    ssm_states: Vec<Buffer>,
    /// Tokens the working KV caches hold room for: `max_ctx`, or less while slots are in use (0: no working buffers,
    /// a slot took them).
    cap: usize,
    /// Sequences of the multi-slot decode; `slot_state_save` / `load` swap one with the working caches and states.
    slots: Vec<Option<SeqSet>>,
    /// Buffers of a finished slot, larger than the working ones: the next sequence takes them.
    spare: Option<SeqSet>,
    /// Sequences of the running multi-slot step (empty: all rows belong to the working sequence).
    rows: Vec<RowSeq>,
    parked: Vec<Option<Parked>>,
    /// Memory of a dropped parked sequence, for the next one (touching new pages takes about as long as the copy).
    park_buf: Vec<u8>,
    /// Lazy per-Mamba-layer rollback snapshots for multi-token speculative verification (prompt lookup / draft model).
    rec_snaps: Option<Vec<(Buffer, Buffer)>>,
    kv_caches: Vec<Buffer>,
    b: VkScratch,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

const VERIFY_MAX: usize = 4;

/// First KV capacity of a slot; it doubles as needed.
const SLOT_CAP0: usize = 4096;

impl NemotronHVkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemotronHCfg::from_gguf(&g)?;
        let ctx = VkContext::new().map_err(be)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let env_usize = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok());
        // 1024 against 512 on an RX 6700 XT: Cascade-3 1141 / 852 tok/s, Bolt 524 / 441 (8K-token prompts). 2048 gives
        // Cascade-3 another 10% (1256) but Bolt only 453, and its scratch costs a resident layer.
        let pb = env_usize("OCAK_NEMOTRON_PB").unwrap_or(1024).clamp(16, 2048).min(max_ctx.max(16));
        let split_layers = env_usize("OCAK_NEMOTRON_PREFILL_SPLIT").unwrap_or(8).max(1);
        let decode_split = env_usize("OCAK_NEMOTRON_SPLIT").unwrap_or(6);
        let hd_ssm = cfg.ssm_head_dim();
        if hd_ssm > 64 || cfg.ssm_d_state > 128 || !cfg.ssm_d_state.is_multiple_of(4) || cfg.ssm_d_conv > 9 {
            return Err(EngineError::Unsupported(format!(
                "{}: Mamba2 head_dim {hd_ssm} / d_state {} / d_conv {} beyond the Vulkan kernels",
                cfg.arch, cfg.ssm_d_state, cfg.ssm_d_conv
            )));
        }

        let embd_ti = req_t(&g, "token_embd.weight")?;
        let tok_embd = upload_weight(&ctx, &g, embd_ti, embd_ti.n_bytes > (64 << 20))?;
        let output_norm = upload_f32(&ctx, &req_f32(&g, "output_norm.weight")?)?;
        let scales = weight_scales(&g)?;
        let out_ti = g.tensor("output.weight").unwrap_or(embd_ti);
        let output = Wt {
            w: upload_weight(&ctx, &g, out_ti, false)?,
            s: scales.get(&out_ti.name).copied().unwrap_or(1.0),
        };

        // Recurrent state and KV caches.
        let ch = cfg.conv_channels();
        let mk_dev = |bytes: u64| ctx.create_device_buffer(bytes.max(64)).map_err(be);
        let mut conv_states = Vec::new();
        let mut ssm_states = Vec::new();
        for _ in 0..cfg.n_mamba_layers() {
            conv_states.push(mk_dev(((cfg.ssm_d_conv - 1) * ch * 4) as u64)?);
            ssm_states.push(mk_dev((cfg.ssm_d_inner * cfg.ssm_d_state * 4) as u64)?);
        }
        let n_pages = max_ctx.div_ceil(PAGE_TOKENS);
        let mut kv_caches = Vec::new();
        let mut kvd_max = 0usize;
        for i in 0..cfg.n_layer {
            if cfg.kinds[i] == NhKind::Attn {
                let kvd = cfg.head_count_kv[i] * cfg.head_dim;
                kvd_max = kvd_max.max(kvd);
                let words = n_pages * ocak_vk::kv_page_words(cfg.head_count_kv[i], cfg.head_dim);
                kv_caches.push(mk_dev(words as u64 * 4)?);
            }
        }

        // Scratch.
        let mk = |n_f32: usize| mk_dev((n_f32.max(1) * 4) as u64);
        let ne = cfg.n_embd;
        let di = cfg.ssm_d_inner;
        let qd = cfg.n_head * cfg.head_dim;
        let n_exp = cfg.n_expert.max(1);
        let n_used = cfg.n_used.max(1);
        let max_ff = cfg
            .kinds
            .iter()
            .zip(&cfg.n_ff)
            .filter(|(k, _)| **k == NhKind::Ffn)
            .map(|(_, &f)| f)
            .max()
            .unwrap_or(1);
        // Routed-expert widths from the tensors: per-layer FFN width, and the latent width of a latent MoE (Bolt).
        let (mut max_ffe, mut max_eout, mut max_lat) = (1usize, 1usize, 1usize);
        for i in 0..cfg.n_layer {
            if let (Some(u), Some(d)) = (
                g.tensor(&format!("blk.{i}.ffn_up_exps.weight")),
                g.tensor(&format!("blk.{i}.ffn_down_exps.weight")),
            ) {
                max_ffe = max_ffe.max(u.ne[1] as usize);
                max_eout = max_eout.max(d.ne[1] as usize);
            }
            if let Some(l) = g.tensor(&format!("blk.{i}.ffn_latent_down.weight")) {
                max_lat = max_lat.max(l.n_rows());
            }
        }
        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let pt = mk(pt_vec.len())?;
        ctx.upload(&pt, 0, bytemuck::cast_slice(&pt_vec)).map_err(be)?;
        let no_bias = mk(n_exp)?;
        ctx.zero_buffer(&no_bias).map_err(be)?;
        let b = VkScratch {
            x: mk(pb * ne)?,
            cur: mk(pb * ne)?,
            upd: mk(pb * ne)?,
            zxd: mk(pb * cfg.in_proj_width())?,
            xbc: mk(pb * ch)?,
            y: mk(pb * di)?,
            yn: mk(pb * di)?,
            q: mk(pb * qd)?,
            k: mk(pb * kvd_max)?,
            v: mk(pb * kvd_max)?,
            attn_out: mk(pb * qd)?,
            ffn_mid: mk(pb * max_ff.max(cfg.n_ff_shexp))?,
            r_logits: mk(pb * n_exp)?,
            top_ids: mk(pb * n_used)?,
            top_w: mk(pb * n_used)?,
            moe_list: mk(n_exp + n_exp * pb)?,
            cache_ids: mk(pb * n_used)?,
            cache_misses: mk(pb * n_used * 2)?,
            e_up: mk(pb * n_used * max_ffe)?,
            e_tmp: mk(pb * n_used * max_eout)?,
            lat_in: mk(pb * max_lat)?,
            lat_out: mk(pb * max_lat)?,
            sh_mid: mk(pb * cfg.n_ff_shexp.max(1))?,
            sh_out: mk(pb * ne)?,
            no_bias,
            logits: mk(VERIFY_MAX * cfg.n_vocab)?,
            argmax_out: mk(VERIFY_MAX)?,
            pt,
        };

        // Expert placement: VRAM first (first fit with each layer's real size), then GTT, the rest on the CPU.
        let moe_layers: Vec<usize> = (0..cfg.n_layer)
            .filter(|&i| g.tensor(&format!("blk.{i}.ffn_up_exps.weight")).is_some())
            .collect();
        let exp_bytes = |i: usize| -> u64 {
            ["ffn_up_exps.weight", "ffn_down_exps.weight"]
                .iter()
                .map(|s| g.tensor(&format!("blk.{i}.{s}")).map_or(0, |t| t.n_bytes))
                .sum()
        };
        let moe_bytes: Vec<u64> = moe_layers.iter().map(|&i| exp_bytes(i)).collect();
        // Experts per layer (Nemotron 3.5 Bolt varies them; `expert_count` is the maximum).
        let moe_nexp: Vec<u64> = moe_layers
            .iter()
            .map(|&i| g.tensor(&format!("blk.{i}.ffn_up_exps.weight")).map_or(1, |t| t.ne[2].max(1)))
            .collect();
        let trunk: u64 = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("blk.") && !t.name.contains("_exps."))
            .map(|t| t.n_bytes)
            .sum();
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
        let reserve = (env_usize("OCAK_VRAM_RESERVE_MB").unwrap_or(1024) as u64) << 20;
        let mut vram_left = free_vram.saturating_sub(reserve).saturating_sub(trunk);
        let mut gtt_left = free_gtt.saturating_sub(1536 << 20);
        let mut tier = vec![2u8; moe_layers.len()];
        for (j, &bytes) in moe_bytes.iter().enumerate() {
            if bytes <= vram_left {
                tier[j] = 0;
                vram_left -= bytes;
            }
        }
        for (j, &bytes) in moe_bytes.iter().enumerate() {
            if tier[j] == 2 && bytes <= gtt_left {
                tier[j] = 1;
                gtt_left -= bytes;
            }
        }
        let slots_for = |tier: &[u8], vram_left: u64| -> usize {
            let gtt = tier.iter().filter(|&&x| x == 1).count() as u64;
            let per_exp = (0..tier.len())
                .filter(|&j| tier[j] == 1)
                .map(|j| moe_bytes[j] / moe_nexp[j])
                .max()
                .unwrap_or(0);
            if gtt == 0 || per_exp == 0 {
                0
            } else {
                let fewest = (0..tier.len()).filter(|&j| tier[j] == 1).map(|j| moe_nexp[j]).min().unwrap_or(1);
                ((vram_left / gtt / per_exp) as usize).min(fewest as usize)
            }
        };
        // Demote VRAM layers to GTT (last first) until the GTT layers get `OCAK_NEMOTRON_CACHE_SLOTS` (24) LRU slots
        // each: the routed experts of a token repeat a lot, so slots beat resident layers for decode (Nemotron 3 Nano
        // Q4_K_M, 12 GB: 10 VRAM + 13 GTT with 7 slots 42 tok/s, 7 + 16 with 30 slots 51 tok/s on the same text,
        // `ocak bench` 39 -> 62-66) at about 10% of prefill (741 -> 664 tok/s at 512 tokens).
        let slot_target = env_usize("OCAK_NEMOTRON_CACHE_SLOTS").unwrap_or(24).min(n_exp);
        while tier.contains(&1) && slots_for(&tier, vram_left) < slot_target {
            let Some(j) = tier.iter().rposition(|&t| t == 0) else { break };
            if moe_bytes[j] > gtt_left {
                break;
            }
            tier[j] = 1;
            vram_left += moe_bytes[j];
            gtt_left -= moe_bytes[j];
        }
        let count = |t: u8| tier.iter().filter(|&&x| x == t).count();
        let gtt_moe = count(1);
        let cache_slots = slots_for(&tier, vram_left);
        let cache_slots = if cache_slots >= n_used { cache_slots } else { 0 };
        eprintln!(
            "ocak: {} vk: {} layers ({} Mamba2, {} attention, {} MoE: {} VRAM + {} GTT [{} LRU slots/layer] + {} CPU), max_ctx={}, pb={}",
            cfg.arch,
            cfg.n_layer,
            cfg.n_mamba_layers(),
            cfg.n_attn_layers(),
            moe_layers.len(),
            count(0),
            gtt_moe,
            cache_slots,
            count(2),
            max_ctx,
            pb
        );

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let (mut n_mamba, mut n_attn, mut n_moe) = (0usize, 0usize, 0usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let w = |s: &str| -> Result<Wt, EngineError> {
                let t = req_t(&g, &p(s))?;
                Ok(Wt {
                    w: upload_weight(&ctx, &g, t, false)?,
                    s: scales.get(&t.name).copied().unwrap_or(1.0),
                })
            };
            let f = |s: &str| upload_f32(&ctx, &req_f32(&g, &p(s))?);
            let op = match cfg.kinds[i] {
                NhKind::Mamba => {
                    let conv_b = match g.tensor(&p("ssm_conv1d.bias")) {
                        Some(t) => upload_f32(&ctx, &g.tensor_to_f32(t))?,
                        None => upload_f32(&ctx, &vec![0.0; ch])?,
                    };
                    n_mamba += 1;
                    VkOp::Mamba {
                        ssm_in: w("ssm_in.weight")?,
                        conv_w: f("ssm_conv1d.weight")?,
                        conv_b,
                        dt_b: f("ssm_dt.bias")?,
                        a: f("ssm_a")?,
                        d: f("ssm_d")?,
                        norm: f("ssm_norm.weight")?,
                        ssm_out: w("ssm_out.weight")?,
                        idx: n_mamba - 1,
                    }
                }
                NhKind::Attn => {
                    n_attn += 1;
                    VkOp::Attn {
                        wq: w("attn_q.weight")?,
                        wk: w("attn_k.weight")?,
                        wv: w("attn_v.weight")?,
                        wo: w("attn_output.weight")?,
                        n_kv: cfg.head_count_kv[i] as u32,
                        idx: n_attn - 1,
                    }
                }
                NhKind::Ffn if g.tensor(&p("ffn_gate_inp.weight")).is_some() => {
                    let j = n_moe;
                    n_moe += 1;
                    let (up_ti, down_ti) = (req_t(&g, &p("ffn_up_exps.weight"))?, req_t(&g, &p("ffn_down_exps.weight"))?);
                    let storage = if tier[j] == 2 {
                        MoeStorage::Cpu {
                            up_ti: up_ti.clone(),
                            down_ti: down_ti.clone(),
                        }
                    } else {
                        let gtt = tier[j] == 1;
                        let (up_exps, u_slice, u_gtt) = upload_experts(&ctx, &g, up_ti, gtt)?;
                        let (down_exps, d_slice, d_gtt) = upload_experts(&ctx, &g, down_ti, gtt)?;
                        let in_gtt = u_gtt || d_gtt;
                        let cache = if in_gtt && cache_slots > 0 {
                            ExpertCache::new(&ctx, &[u_slice, d_slice], up_ti.ne[2] as usize, cache_slots)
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
                    let opt_w = |s: &str| -> Result<Option<Wt>, EngineError> {
                        if g.tensor(&p(s)).is_some() {
                            w(s).map(Some)
                        } else {
                            Ok(None)
                        }
                    };
                    let n_exp_l = up_ti.ne[2] as u32;
                    VkOp::Moe {
                        gate_inp: w("ffn_gate_inp.weight")?,
                        latent_down: opt_w("ffn_latent_down.weight")?,
                        latent_up: opt_w("ffn_latent_up.weight")?,
                        n_exp: n_exp_l,
                        exp_probs_b: g
                            .tensor(&p("exp_probs_b.bias"))
                            .map(|t| upload_f32(&ctx, &g.tensor_to_f32(t)))
                            .transpose()?,
                        storage,
                        up_shexp: opt_w("ffn_up_shexp.weight")?,
                        down_shexp: opt_w("ffn_down_shexp.weight")?,
                    }
                }
                NhKind::Ffn => VkOp::Dense {
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                },
            };
            layers.push(VkLayer {
                norm: f("attn_norm.weight")?,
                op,
            });
        }

        let apu = ctx.is_amd_apu();
        let mut exec = Self {
            g,
            ctx,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            cfg,
            max_ctx,
            pb,
            split_layers,
            pacer: crate::submit_pace::SubmitPacer::for_device(split_layers, apu),
            attn_pacer: crate::submit_pace::SubmitPacer::for_device(1, apu),
            decode_split,
            tok_embd,
            output_norm,
            output,
            layers,
            conv_states,
            ssm_states,
            cap: max_ctx,
            slots: Vec::new(),
            spare: None,
            rows: Vec::new(),
            parked: Vec::new(),
            park_buf: Vec::new(),
            rec_snaps: None,
            kv_caches,
            b,
        };
        exec.reset_recurrent()?;
        Ok(exec)
    }

    fn proj(rec: &mut ocak_vk::Recorder<'_>, w: &Wt, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m);
        } else {
            rec.qmm(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m, bt);
        }
        if w.s != 1.0 {
            rec.barrier();
            rec.scale(y, 0, bt * w.m, w.s);
        }
    }

    fn ensure_rec_snaps(&mut self) -> Result<(), EngineError> {
        if self.rec_snaps.is_some() {
            return Ok(());
        }
        let n_slots = (VERIFY_MAX - 1) as u64;
        let mut snaps = Vec::with_capacity(self.conv_states.len());
        for (cs, ss) in self.conv_states.iter().zip(&self.ssm_states) {
            let cbuf = self.ctx.create_device_buffer(n_slots * cs.size()).map_err(be)?;
            let sbuf = self.ctx.create_device_buffer(n_slots * ss.size()).map_err(be)?;
            snaps.push((cbuf, sbuf));
        }
        self.rec_snaps = Some(snaps);
        Ok(())
    }

    /// Buffers for one more sequence with KV for `cap` tokens. The states are read and written by every token and must
    /// fit in VRAM; the KV may go to host memory.
    fn new_seq(&self, cap: usize) -> Result<SeqSet, EngineError> {
        let c = &self.cfg;
        let conv = ((c.ssm_d_conv - 1) * c.conv_channels() * 4).max(64) as u64;
        let ssm = (c.ssm_d_inner * c.ssm_d_state * 4).max(64) as u64;
        let n = c.n_mamba_layers();
        if !crate::qwen4_vk::vram_fits(&self.ctx, (conv + ssm) * n as u64) {
            return Err(EngineError::SlotsBusy);
        }
        let mk =
            |bytes: u64| -> Result<Vec<Buffer>, EngineError> { (0..n).map(|_| self.ctx.create_device_buffer(bytes).map_err(be)).collect() };
        Ok(SeqSet {
            conv: mk(conv)?,
            ssm: mk(ssm)?,
            kv: self.new_kv(cap)?,
            cap,
        })
    }

    /// The working buffers a parked sequence of `len` tokens consists of, with the bytes of each.
    fn park_parts(&self, len: usize) -> Vec<(&Buffer, u64)> {
        let c = &self.cfg;
        let kv = (0..c.n_layer)
            .filter(|&i| c.kinds[i] == NhKind::Attn)
            .map(|i| (len.div_ceil(PAGE_TOKENS) * ocak_vk::kv_page_words(c.head_count_kv[i], c.head_dim)) as u64 * 4);
        let states = self.conv_states.iter().chain(&self.ssm_states).map(|b| (b, b.size()));
        states.chain(self.kv_caches.iter().zip(kv)).collect()
    }

    /// Reads the parts of `park_parts` into `out`, many per submission.
    fn read_parts(&self, len: usize, out: &mut [u8]) -> Result<(), EngineError> {
        const BATCH: usize = 32 << 20;
        let mut rest = out;
        let (mut reads, mut bytes): (Vec<(&Buffer, u64, &mut [u8])>, usize) = (Vec::new(), 0);
        for (b, n) in self.park_parts(len) {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(n as usize);
            rest = tail;
            if !reads.is_empty() && bytes + part.len() > BATCH {
                self.ctx.try_begin().map_err(be)?.finish_and_read(&mut reads).map_err(be)?;
                reads.clear();
                bytes = 0;
            }
            bytes += part.len();
            reads.push((b, 0, part));
        }
        self.ctx.try_begin().map_err(be)?.finish_and_read(&mut reads).map_err(be)
    }

    fn keep_park_buf(&mut self, data: Vec<u8>) {
        if self.park_buf.capacity() < data.capacity() {
            self.park_buf = data;
        }
    }

    /// Working buffers for a new sequence: a finished slot's when they are larger, new ones when a slot took them.
    fn ensure_working(&mut self) -> Result<(), EngineError> {
        if let Some(mut s) = self.spare.take_if(|s| s.cap > self.cap) {
            self.swap_seq(&mut s);
        }
        if self.cap == 0 {
            let mut s = self.new_seq(SLOT_CAP0.min(self.max_ctx))?;
            self.swap_seq(&mut s);
        }
        Ok(())
    }

    fn new_kv(&self, cap: usize) -> Result<Vec<Buffer>, EngineError> {
        let c = &self.cfg;
        let sizes: Vec<u64> = (0..c.n_layer)
            .filter(|&i| c.kinds[i] == NhKind::Attn)
            .map(|i| (cap.div_ceil(PAGE_TOKENS) * ocak_vk::kv_page_words(c.head_count_kv[i], c.head_dim)) as u64 * 4)
            .collect();
        let vram = crate::qwen4_vk::vram_fits(&self.ctx, sizes.iter().sum());
        if !vram {
            eprintln!("ocak: VRAM full: a {cap}-token KV cache goes to host memory");
        }
        sizes
            .iter()
            .map(|&n| {
                let n = n.max(64);
                if vram {
                    self.ctx.create_device_buffer(n).or_else(|_| self.ctx.create_gtt_buffer(n))
                } else {
                    self.ctx.create_gtt_buffer(n)
                }
                .map_err(be)
            })
            .collect()
    }

    /// `kv` with room for `cap` tokens and the same contents (pages lie in position order).
    fn grown_kv(&self, kv: &[Buffer], cap: usize) -> Result<Vec<Buffer>, EngineError> {
        let new = self.new_kv(cap)?;
        let mut rec = self.ctx.try_begin().map_err(be)?;
        for (a, b) in kv.iter().zip(&new) {
            rec.copy_buf_region(a, 0, b, 0, a.size().min(b.size()));
        }
        rec.finish_and_wait().map_err(be)?;
        Ok(new)
    }

    fn cap_for(&self, need: usize) -> usize {
        need.next_power_of_two().max(SLOT_CAP0).min(self.max_ctx)
    }

    /// Room for `need` tokens in the working caches.
    fn ensure_cap(&mut self, need: usize) -> Result<(), EngineError> {
        if need > self.cap && self.cap < self.max_ctx {
            let cap = self.cap_for(need);
            self.kv_caches = self.grown_kv(&self.kv_caches, cap)?;
            self.cap = cap;
        }
        Ok(())
    }

    fn swap_seq(&mut self, s: &mut SeqSet) {
        std::mem::swap(&mut self.conv_states, &mut s.conv);
        std::mem::swap(&mut self.ssm_states, &mut s.ssm);
        std::mem::swap(&mut self.kv_caches, &mut s.kv);
        std::mem::swap(&mut self.cap, &mut s.cap);
    }

    fn run_chunk_inner(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        want_hidden: bool,
        argmax: bool,
        verify_all: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>), EngineError> {
        let bt = tokens.len() as u32;
        if bt == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        if pos0 + tokens.len() > self.max_ctx {
            return Err(EngineError::Context(format!(
                "pos {} >= max_ctx {}",
                pos0 + tokens.len() - 1,
                self.max_ctx
            )));
        }
        if self.rows.is_empty() {
            self.ensure_cap(pos0 + tokens.len())?;
        }
        let c = &self.cfg;
        let ne = c.n_embd as u32;
        let eps = c.eps;
        let di = c.ssm_d_inner as u32;
        let ch = c.conv_channels() as u32;
        let in_w = c.in_proj_width() as u32;
        let ng = c.ssm_n_group as u32;
        let n_used = c.n_used as u32;
        let hd = c.head_dim as u32;
        let nh = c.n_head as u32;
        // Mamba states and KV caches of every row's own sequence; everything else runs on all rows at once.
        let seqs: Vec<(&SeqSet, u32)> = self
            .rows
            .iter()
            .filter_map(|r| Some((self.slots.get(r.slot)?.as_ref()?, r.pos as u32)))
            .collect();
        let snap_n = if verify_all && seqs.is_empty() { bt.saturating_sub(1) } else { 0 };
        let need_last_ffn = want_logits || want_hidden || argmax || verify_all;

        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        rec.embed_batch(self.tok_embd.ty, &self.tok_embd.buf, tokens, &self.b.x, 0, ne);
        rec.barrier();

        let mut pending_add = false;
        let mut paced_layers = 0usize;
        for li in 0..c.n_layer {
            let l = &self.layers[li];
            if li + 1 == c.n_layer && !need_last_ffn && matches!(l.op, VkOp::Moe { .. } | VkOp::Dense { .. }) {
                break;
            }
            if pending_add {
                rec.add_rms_norm_batch(&self.b.x, 0, &self.b.upd, 0, &l.norm, 0, &self.b.cur, 0, ne, eps, bt);
            } else {
                rec.rms_norm_batch(&self.b.x, 0, &l.norm, 0, &self.b.cur, 0, ne, eps, bt);
            }
            rec.barrier();
            match &l.op {
                VkOp::Mamba {
                    ssm_in,
                    conv_w,
                    conv_b,
                    dt_b,
                    a,
                    d,
                    norm,
                    ssm_out,
                    idx,
                } => {
                    Self::proj(&mut rec, ssm_in, &self.b.cur, &self.b.zxd, bt);
                    rec.barrier();
                    let (csnap, ssnap) = match (snap_n > 0, self.rec_snaps.as_ref()) {
                        (true, Some(snaps)) => (Some((&snaps[*idx].0, snap_n)), Some((&snaps[*idx].1, snap_n))),
                        _ => (None, None),
                    };
                    for (t, (s, _)) in seqs.iter().enumerate() {
                        rec.mamba2_conv_snap(
                            &self.b.zxd,
                            di,
                            in_w,
                            conv_w,
                            conv_b,
                            &s.conv[*idx],
                            &self.b.xbc,
                            ch,
                            c.ssm_d_conv as u32,
                            1,
                            None,
                            t as u32,
                        );
                    }
                    if !seqs.is_empty() {
                        rec.barrier();
                    }
                    for (t, (s, _)) in seqs.iter().enumerate() {
                        rec.mamba2_scan_snap(
                            &self.b.xbc,
                            &self.b.zxd,
                            dt_b,
                            a,
                            d,
                            &s.ssm[*idx],
                            &self.b.y,
                            di,
                            ch,
                            in_w,
                            c.ssm_n_head as u32,
                            ng,
                            c.ssm_d_state as u32,
                            1,
                            None,
                            t as u32,
                        );
                    }
                    if seqs.is_empty() {
                        rec.mamba2_conv_snap(
                            &self.b.zxd,
                            di,
                            in_w,
                            conv_w,
                            conv_b,
                            &self.conv_states[*idx],
                            &self.b.xbc,
                            ch,
                            c.ssm_d_conv as u32,
                            bt,
                            csnap,
                            0,
                        );
                        rec.barrier();
                        rec.mamba2_scan_snap(
                            &self.b.xbc,
                            &self.b.zxd,
                            dt_b,
                            a,
                            d,
                            &self.ssm_states[*idx],
                            &self.b.y,
                            di,
                            ch,
                            in_w,
                            c.ssm_n_head as u32,
                            ng,
                            c.ssm_d_state as u32,
                            bt,
                            ssnap,
                            0,
                        );
                    }
                    rec.barrier();
                    rec.rms_norm_groups_io(&self.b.y, 0, di, norm, 0, &self.b.yn, 0, di, di / ng, eps, bt, ng);
                    rec.barrier();
                    Self::proj(&mut rec, ssm_out, &self.b.yn, &self.b.upd, bt);
                }
                VkOp::Attn { wq, wk, wv, wo, n_kv, idx } => {
                    Self::proj(&mut rec, wq, &self.b.cur, &self.b.q, bt);
                    Self::proj(&mut rec, wk, &self.b.cur, &self.b.k, bt);
                    Self::proj(&mut rec, wv, &self.b.cur, &self.b.v, bt);
                    rec.barrier();
                    let kv = seqs.first().map_or_else(|| &self.kv_caches[*idx], |(s, _)| &s.kv[*idx]);
                    let kvd = n_kv * hd;
                    if seqs.is_empty() {
                        rec.kv_write_batch(&self.b.k, 0, &self.b.v, 0, kv, 0, &self.b.pt, 0, pos0 as u32, kvd, hd, bt);
                    }
                    for (t, (s, pos)) in seqs.iter().enumerate() {
                        let off = t as u64 * kvd as u64;
                        rec.kv_write_batch(&self.b.k, off, &self.b.v, off, &s.kv[*idx], 0, &self.b.pt, 0, *pos, kvd, hd, 1);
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
                            *n_kv,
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
                                .map_or((kv, pos0 as u32 + t as u32), |(s, p)| (&s.kv[*idx], *p));
                            rec.attention_swa(
                                &self.b.q,
                                t * qd,
                                kv,
                                0,
                                &self.b.pt,
                                0,
                                &self.b.attn_out,
                                t * qd,
                                nh,
                                *n_kv,
                                hd,
                                pos,
                                0,
                            );
                        }
                    }
                    rec.barrier();
                    Self::proj(&mut rec, wo, &self.b.attn_out, &self.b.upd, bt);
                }
                VkOp::Dense { up, down } => {
                    Self::proj(&mut rec, up, &self.b.cur, &self.b.ffn_mid, bt);
                    rec.barrier();
                    rec.relu2_clamp(&self.b.ffn_mid, 0, &self.b.ffn_mid, 0, bt * up.m, 0.0);
                    rec.barrier();
                    Self::proj(&mut rec, down, &self.b.ffn_mid, &self.b.upd, bt);
                }
                VkOp::Moe {
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    n_exp,
                    storage,
                    up_shexp,
                    down_shexp,
                } => {
                    let n_exp = *n_exp;
                    Self::proj(&mut rec, gate_inp, &self.b.cur, &self.b.r_logits, bt);
                    // Latent MoE (Bolt): routed experts read `latent_down(cur)` and write a latent sum for `latent_up`.
                    if let Some(ld) = latent_down {
                        Self::proj(&mut rec, ld, &self.b.cur, &self.b.lat_in, bt);
                    }
                    let (x_e, routed) = if latent_down.is_some() {
                        (&self.b.lat_in, &self.b.lat_out)
                    } else {
                        (&self.b.cur, &self.b.upd)
                    };
                    if let Some(u) = up_shexp {
                        Self::proj(&mut rec, u, &self.b.cur, &self.b.sh_mid, bt);
                    }
                    rec.barrier();
                    let (bias, bias_mode) = match exp_probs_b {
                        Some(b) => (b, 1u32),
                        None => (&self.b.no_bias, 0u32),
                    };
                    rec.moe_topk_batch_mode(
                        &self.b.r_logits,
                        bias,
                        &self.b.top_ids,
                        &self.b.top_w,
                        n_exp,
                        n_used,
                        bias_mode,
                        c.exp_norm,
                        c.exp_scale,
                        bt,
                    );
                    let shared = up_shexp.as_ref().zip(down_shexp.as_ref());
                    if let Some((u, _)) = shared {
                        rec.relu2_clamp(&self.b.sh_mid, 0, &self.b.sh_mid, 0, bt * u.m, 0.0);
                    }
                    rec.barrier();
                    let is_gpu_cached = matches!(storage, MoeStorage::Gpu { in_gtt: true, cache: Some(cc), .. } if bt < 8 && bt * n_used <= cc.slots.min(32));
                    if !is_gpu_cached {
                        if let Some((_, dn)) = shared {
                            Self::proj(&mut rec, dn, &self.b.sh_mid, &self.b.sh_out, bt);
                        }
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
                            let (din, ffe, dout) = (up_exps.k, up_exps.m, down_exps.m);
                            if bt >= 8 {
                                rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
                                rec.barrier();
                                let list = Some(&self.b.moe_list);
                                rec.qmm_grouped(
                                    up_exps.ty,
                                    &up_exps.buf,
                                    0,
                                    *u_slice,
                                    x_e,
                                    0,
                                    din,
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
                                rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * ffe, 0.0);
                                rec.barrier();
                                rec.qmm_grouped(
                                    down_exps.ty,
                                    &down_exps.buf,
                                    0,
                                    *d_slice,
                                    &self.b.e_up,
                                    0,
                                    ffe,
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
                            } else {
                                // One resolve maps every routed entry of the chunk to a distinct slot (at most 32 per call).
                                let cached = cache.as_ref().filter(|cc| *in_gtt && bt * n_used <= cc.slots.min(32));
                                if let Some(cc) = cached {
                                    let srcs = [&up_exps.buf, &down_exps.buf];
                                    let sizes = [*u_slice, *d_slice];
                                    let up_k_ok = if matches!(up_exps.ty, ocak_vk::WType::Q8_0 | ocak_vk::WType::IQ4NL) {
                                        din.is_multiple_of(32)
                                    } else {
                                        din.is_multiple_of(256)
                                    };
                                    let up_uses_q8 = bt <= 4
                                        && up_k_ok
                                        && u_slice.is_multiple_of(4)
                                        && matches!(
                                            up_exps.ty,
                                            ocak_vk::WType::Q4K
                                                | ocak_vk::WType::Q5K
                                                | ocak_vk::WType::Q6K
                                                | ocak_vk::WType::Q8_0
                                                | ocak_vk::WType::Q2K
                                                | ocak_vk::WType::Q3K
                                                | ocak_vk::WType::IQ4XS
                                                | ocak_vk::WType::IQ3S
                                                | ocak_vk::WType::IQ3XXS
                                                | ocak_vk::WType::IQ2XS
                                                | ocak_vk::WType::IQ2XXS
                                                | ocak_vk::WType::IQ2S
                                                | ocak_vk::WType::IQ1S
                                                | ocak_vk::WType::IQ1M
                                                | ocak_vk::WType::IQ4NL
                                        );
                                    // Overlap down_shexp + x_e Q8 quantization with fill(up), and fill(down) with up_exps.
                                    cc.record_head(
                                        &mut rec,
                                        &self.b.top_ids,
                                        &self.b.cache_ids,
                                        &self.b.cache_misses,
                                        bt * n_used,
                                        n_exp,
                                        &srcs,
                                        &sizes,
                                        1,
                                        |rec| {
                                            if let Some((_, dn)) = shared {
                                                if bt == 1 {
                                                    rec.qmv(dn.ty, &dn.buf, 0, &self.b.sh_mid, 0, &self.b.sh_out, 0, dn.k, dn.m);
                                                } else {
                                                    rec.qmm(dn.ty, &dn.buf, 0, &self.b.sh_mid, 0, &self.b.sh_out, 0, dn.k, dn.m, bt);
                                                }
                                            }
                                            if up_uses_q8 {
                                                for t in 0..bt {
                                                    rec.prequantize_q8_deferred(x_e, (t * din) as u64, din, 1);
                                                }
                                            }
                                        },
                                    );
                                    cc.fill_from(&mut rec, &self.b.cache_misses, bt * n_used, &srcs, &sizes, 1);
                                    for t in 0..bt {
                                        rec.qmv_id_batch(
                                            up_exps.ty,
                                            &cc.bufs[0],
                                            &self.b.cache_ids,
                                            t * n_used,
                                            n_used,
                                            x_e,
                                            (t * din) as u64,
                                            0,
                                            &self.b.e_up,
                                            (t * n_used * ffe) as u64,
                                            up_exps.k,
                                            up_exps.m,
                                            *u_slice,
                                        );
                                    }
                                    if let Some((_, dn)) = shared {
                                        if dn.s != 1.0 {
                                            rec.scale(&self.b.sh_out, 0, bt * dn.m, dn.s);
                                        }
                                    }
                                    rec.barrier();
                                    rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * ffe, 0.0);
                                    rec.barrier();
                                    for t in 0..bt {
                                        rec.qmv_id_batch(
                                            down_exps.ty,
                                            &cc.bufs[1],
                                            &self.b.cache_ids,
                                            t * n_used,
                                            n_used,
                                            &self.b.e_up,
                                            (t * n_used * ffe) as u64,
                                            ffe,
                                            &self.b.e_tmp,
                                            (t * n_used * dout) as u64,
                                            down_exps.k,
                                            down_exps.m,
                                            *d_slice,
                                        );
                                    }
                                } else {
                                    for t in 0..bt {
                                        rec.qmv_id_batch(
                                            up_exps.ty,
                                            &up_exps.buf,
                                            &self.b.top_ids,
                                            t * n_used,
                                            n_used,
                                            x_e,
                                            (t * din) as u64,
                                            0,
                                            &self.b.e_up,
                                            (t * n_used * ffe) as u64,
                                            up_exps.k,
                                            up_exps.m,
                                            *u_slice,
                                        );
                                    }
                                    rec.barrier();
                                    rec.relu2_clamp(&self.b.e_up, 0, &self.b.e_up, 0, bt * n_used * ffe, 0.0);
                                    rec.barrier();
                                    for t in 0..bt {
                                        rec.qmv_id_batch(
                                            down_exps.ty,
                                            &down_exps.buf,
                                            &self.b.top_ids,
                                            t * n_used,
                                            n_used,
                                            &self.b.e_up,
                                            (t * n_used * ffe) as u64,
                                            ffe,
                                            &self.b.e_tmp,
                                            (t * n_used * dout) as u64,
                                            down_exps.k,
                                            down_exps.m,
                                            *d_slice,
                                        );
                                    }
                                }
                            }
                            rec.barrier();
                            rec.add_scaled_id_tokens(routed, 0, &self.b.e_tmp, 0, &self.b.top_w, dout, 0, n_used, true, bt);
                        }
                        MoeStorage::Cpu { up_ti, down_ti } => {
                            // Routed experts on the CPU: read back routing + input, compute, upload the sum.
                            rec.barrier();
                            let n_tok = bt as usize;
                            let nu = n_used as usize;
                            let mut ids = vec![0u32; n_tok * nu];
                            let mut ws = vec![0.0f32; n_tok * nu];
                            let (din, ffe) = (up_ti.ne[0] as usize, up_ti.ne[1] as usize);
                            let mut xin = vec![0.0f32; n_tok * din];
                            {
                                let mut reads: [(&Buffer, u64, &mut [u8]); 3] = [
                                    (&self.b.top_ids, 0, bytemuck::cast_slice_mut(&mut ids)),
                                    (&self.b.top_w, 0, bytemuck::cast_slice_mut(&mut ws)),
                                    (x_e, 0, bytemuck::cast_slice_mut(&mut xin)),
                                ];
                                rec.finish_and_read(&mut reads).map_err(be)?;
                            }
                            let out =
                                cpu_latent_experts(&self.g, up_ti, down_ti, n_exp as usize, &ids, &ws, &xin, n_tok, nu, din, ffe, 0.0);
                            let bytes: &[u8] = bytemuck::cast_slice(&out);
                            if bytes.len() > 65536 {
                                self.ctx.upload(routed, 0, bytes).map_err(be)?;
                            }
                            rec = self.ctx.try_begin().map_err(be)?;
                            rec.set_defer_barriers(true);
                            if bytes.len() <= 65536 {
                                rec.update(routed, 0, bytes);
                            }
                        }
                    }
                    if let Some(lu) = latent_up {
                        rec.barrier();
                        Self::proj(&mut rec, lu, &self.b.lat_out, &self.b.upd, bt);
                    }
                    if shared.is_some() {
                        rec.barrier();
                        rec.add(&self.b.upd, 0, &self.b.sh_out, 0, bt * ne);
                    }
                }
            }
            rec.barrier();
            pending_add = true;
            if bt as usize >= crate::submit_pace::MIN_ROWS {
                // Only the attention layers get slower with depth, so each is a submission of its own with its own pacer.
                let is_attn = |i: usize| matches!(self.layers[i].op, VkOp::Attn { .. });
                paced_layers += 1;
                let rows = bt as usize;
                let (pacer, keys) = if is_attn(li) {
                    (&self.attn_pacer, pos0 + rows)
                } else {
                    (&self.pacer, 0)
                };
                if li + 1 < c.n_layer && (is_attn(li) || is_attn(li + 1) || paced_layers >= pacer.layers(rows, keys)) {
                    let t0 = std::time::Instant::now();
                    rec.finish_and_wait().map_err(be)?;
                    pacer.record(paced_layers, rows, keys, t0.elapsed());
                    paced_layers = 0;
                    rec = self.ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(true);
                }
                continue;
            }
            let do_split = if bt == 1 {
                self.decode_split > 0 && li + 1 == self.decode_split
            } else {
                (li + 1) % self.split_layers == 0
            };
            if do_split && li + 1 < c.n_layer {
                rec.split().map_err(be)?;
            }
        }

        if verify_all {
            let n = bt as usize;
            let nv = c.n_vocab as u32;
            if pending_add {
                rec.add_rms_norm_batch(&self.b.x, 0, &self.b.upd, 0, &self.output_norm, 0, &self.b.cur, 0, ne, eps, bt);
            } else {
                rec.rms_norm_batch(&self.b.x, 0, &self.output_norm, 0, &self.b.cur, 0, ne, eps, bt);
            }
            rec.barrier();
            Self::proj(&mut rec, &self.output, &self.b.cur, &self.b.logits, bt);
            rec.barrier();
            if argmax {
                for t in 0..bt {
                    rec.argmax_at(&self.b.logits, t as u64 * nv as u64, &self.b.argmax_out, t, nv);
                }
                rec.barrier();
                let mut ids = vec![0u32; n];
                let mut h_all = vec![0.0f32; n * c.n_embd];
                rec.finish_and_read(&mut [
                    (&self.b.argmax_out, 0, bytemuck::cast_slice_mut(&mut ids)),
                    (&self.b.cur, 0, bytemuck::cast_slice_mut(&mut h_all)),
                ])
                .map_err(be)?;
                let hs: Vec<Vec<f32>> = h_all.chunks(c.n_embd).map(|h| h.to_vec()).collect();
                self.last_hidden.copy_from_slice(&hs[n - 1]);
                return Ok((ids, Vec::new(), hs));
            } else {
                let mut l_all = vec![0.0f32; n * c.n_vocab];
                let mut h_all = vec![0.0f32; n * c.n_embd];
                rec.finish_and_read(&mut [
                    (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut l_all)),
                    (&self.b.cur, 0, bytemuck::cast_slice_mut(&mut h_all)),
                ])
                .map_err(be)?;
                let ls: Vec<Vec<f32>> = l_all.chunks(c.n_vocab).map(|l| l.to_vec()).collect();
                let hs: Vec<Vec<f32>> = h_all.chunks(c.n_embd).map(|h| h.to_vec()).collect();
                self.last_logits.copy_from_slice(&ls[n - 1]);
                self.last_hidden.copy_from_slice(&hs[n - 1]);
                return Ok((Vec::new(), ls, hs));
            }
        }

        let last_off = ((bt - 1) * ne) as u64;
        if want_logits || want_hidden || argmax {
            if pending_add {
                rec.add_rms_norm_batch(
                    &self.b.x,
                    last_off,
                    &self.b.upd,
                    last_off,
                    &self.output_norm,
                    0,
                    &self.b.cur,
                    0,
                    ne,
                    eps,
                    1,
                );
            } else {
                rec.rms_norm(&self.b.x, last_off, &self.output_norm, 0, &self.b.cur, 0, ne, eps);
            }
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
                    c.n_vocab as u32,
                );
                if self.output.s != 1.0 {
                    rec.barrier();
                    rec.scale(&self.b.logits, 0, c.n_vocab as u32, self.output.s);
                }
                rec.barrier();
            }
            if argmax {
                rec.argmax(&self.b.logits, 0, &self.b.argmax_out, c.n_vocab as u32);
                rec.barrier();
            }
        }
        let mut id = [0u32; 1];
        let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(3);
        if want_hidden {
            reads.push((&self.b.cur, 0, bytemuck::cast_slice_mut(&mut self.last_hidden)));
        }
        if want_logits {
            reads.push((&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.last_logits)));
        }
        if argmax {
            reads.push((&self.b.argmax_out, 0, bytemuck::cast_slice_mut(&mut id)));
        }
        if reads.is_empty() {
            rec.finish_and_wait().map_err(be)?;
        } else {
            rec.finish_and_read(&mut reads).map_err(be)?;
        }
        if argmax {
            return Ok((vec![id[0]], Vec::new(), Vec::new()));
        }
        Ok((Vec::new(), Vec::new(), Vec::new()))
    }

    fn run_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        want_hidden: bool,
        argmax: bool,
    ) -> Result<Option<u32>, EngineError> {
        let (ids, _, _) = self.run_chunk_inner(tokens, pos0, want_logits, want_hidden, argmax, false)?;
        Ok(ids.first().copied())
    }
}

/// Copies whole state buffers (Mamba conv / SSM states) to one host blob, in order. The KV caches of these executors
/// are indexed by position, so the recurrent states are all a later prompt needs to resume at the same position.
pub(crate) fn export_state_bufs<'a>(ctx: &VkContext, bufs: impl Iterator<Item = &'a Buffer>) -> Result<Vec<u8>, EngineError> {
    let mut out = Vec::new();
    for b in bufs {
        let at = out.len();
        out.resize(at + b.size() as usize, 0u8);
        ctx.download(b, 0, &mut out[at..]).map_err(be)?;
    }
    Ok(out)
}

/// Loads a blob from `export_state_bufs` back into the same buffers; false (nothing changed) when the sizes differ.
pub(crate) fn import_state_bufs<'a>(
    ctx: &VkContext,
    bufs: impl Iterator<Item = &'a Buffer> + Clone,
    data: &[u8],
) -> Result<bool, EngineError> {
    if bufs.clone().map(|b| b.size() as usize).sum::<usize>() != data.len() {
        return Ok(false);
    }
    let mut at = 0usize;
    for b in bufs {
        let n = b.size() as usize;
        ctx.upload(b, 0, &data[at..at + n]).map_err(be)?;
        at += n;
    }
    Ok(true)
}

impl Executor for NemotronHVkExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for l in &self.layers {
            if let VkOp::Moe {
                n_exp,
                storage: MoeStorage::Gpu { cache: Some(c), .. },
                ..
            } = &l.op
            {
                c.add_to(&mut t, &self.ctx, *n_exp as usize);
                any = true;
            }
        }
        any.then_some(t)
    }

    fn name(&self) -> String {
        format!("vulkan ({}, {})", self.cfg.arch, self.ctx.device_name())
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, || None);
        }
        if self.slots[id].is_none() {
            // The slot gets the working buffers after its prompt; that prompt needs some.
            if self.cap == 0 {
                match self.ensure_working() {
                    Ok(()) => {}
                    Err(EngineError::SlotsBusy) => return Ok(false),
                    Err(e) => {
                        eprintln!("ocak: nemotron slot {id} state not allocated: {e}");
                        return Ok(false);
                    }
                }
            }
            self.slots[id] = Some(SeqSet::default());
        }
        Ok(true)
    }

    // Both exchange handles: `save` after a slot's prefill gives it the working buffers and leaves none, `load` / `save`
    // around a single step swap its set in and out.
    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        let mut set = self
            .slots
            .get_mut(id)
            .and_then(Option::take)
            .ok_or_else(|| EngineError::Backend(format!("nemotron slot {id} not allocated")))?;
        self.swap_seq(&mut set);
        self.slots[id] = Some(set);
        Ok(())
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.slot_state_save(id)
    }

    fn slot_state_free(&mut self, id: usize) {
        let Some(mut s) = self.slots.get_mut(id).and_then(Option::take) else {
            return;
        };
        if self.cap == 0 {
            self.swap_seq(&mut s);
        } else if s.cap > self.cap.max(self.spare.as_ref().map_or(0, |s| s.cap)) {
            self.spare = Some(s);
        }
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        for s in steps {
            let need = s.pos + 1;
            if need > self.max_ctx {
                return Err(EngineError::Context(format!("pos {} >= max_ctx {}", s.pos, self.max_ctx)));
            }
            let Some(set) = self.slots.get(s.rec_slot).and_then(Option::as_ref).filter(|s| s.cap > 0) else {
                return Ok(None);
            };
            if need > set.cap {
                let cap = self.cap_for(need);
                let kv = self.grown_kv(&set.kv, cap)?;
                if let Some(set) = self.slots[s.rec_slot].as_mut() {
                    (set.kv, set.cap) = (kv, cap);
                }
            }
        }
        // Rows whose routed experts would not all fit in the smallest expert cache read them over PCIe: fewer at once.
        let ids = self
            .layers
            .iter()
            .filter_map(|l| match &l.op {
                VkOp::Moe {
                    storage: MoeStorage::Gpu { cache: Some(c), .. },
                    ..
                } => Some(c.slots.min(crate::expert_cache::MAX_IDS as u32) as usize),
                _ => None,
            })
            .min()
            .unwrap_or(usize::MAX);
        let group = (ids / self.cfg.n_used.max(1)).clamp(1, VERIFY_MAX);
        let mut out = Vec::with_capacity(steps.len());
        for g in steps.chunks(group) {
            self.rows = g
                .iter()
                .map(|s| RowSeq {
                    slot: s.rec_slot,
                    pos: s.pos,
                })
                .collect();
            let tokens: Vec<u32> = g.iter().map(|s| s.token).collect();
            let r = self.run_chunk_inner(&tokens, 0, false, false, false, true);
            self.rows.clear();
            out.extend(r?.1);
        }
        Ok(Some(out))
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        if len == 0 || len > self.cap {
            return Ok(false);
        }
        let need = self.park_parts(len).iter().map(|p| p.1).sum::<u64>();
        let mut data = std::mem::take(&mut self.park_buf);
        if (data.capacity() as u64) < need {
            let ram = need + (2 << 30);
            if crate::gpu_mem::clamp_to_host(ram) < ram {
                return Ok(false); // 2 GiB of RAM stay free
            }
            data = Vec::new();
        }
        data.resize(need as usize, 0);
        self.read_parts(len, &mut data)?;
        if self.parked.len() <= id {
            self.parked.resize_with(id + 1, || None);
        }
        self.parked[id] = Some(Parked { data, len });
        Ok(true)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        let Some(p) = self.parked.get_mut(id).and_then(Option::take) else {
            return Ok(false);
        };
        self.ensure_working()?;
        self.ensure_cap(p.len)?;
        let mut at = 0;
        for (b, n) in self.park_parts(p.len) {
            self.ctx.upload(b, 0, &p.data[at..at + n as usize]).map_err(be)?;
            at += n as usize;
        }
        self.keep_park_buf(p.data);
        Ok(true)
    }

    fn drop_parked(&mut self, id: usize) {
        if let Some(p) = self.parked.get_mut(id).and_then(Option::take) {
            self.keep_park_buf(p.data);
        }
    }

    fn parked_bytes(&self) -> u64 {
        self.parked.iter().flatten().map(|p| p.data.len() as u64).sum()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.ensure_working()?;
        for b in self.conv_states.iter().chain(&self.ssm_states) {
            self.ctx.zero_buffer(b).map_err(be)?;
        }
        Ok(())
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
            let end = (off + self.attn_pacer.rows(self.pb, pos0 + off)).min(tokens.len());
            let last = end == tokens.len();
            self.run_chunk(&tokens[off..end], pos0 + off, last && out.logits, last && out.hidden, false)?;
            off = end;
        }
        Ok(())
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        if !(2..=VERIFY_MAX).contains(&tokens.len()) {
            return Ok(None);
        }
        self.ensure_rec_snaps()?;
        let (ids, _, hs) = self.run_chunk_inner(tokens, pos0, false, false, true, true)?;
        Ok(Some((ids, hs)))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        if !(2..=VERIFY_MAX).contains(&tokens.len()) {
            return Ok(None);
        }
        self.ensure_rec_snaps()?;
        let (_, ls, hs) = self.run_chunk_inner(tokens, pos0, false, false, false, true)?;
        Ok(Some((ls, hs)))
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
        if k >= VERIFY_MAX - 1 {
            return Err(EngineError::Unsupported(format!("Mamba2 rollback slot {k} out of range")));
        }
        let mut rec = self.ctx.try_begin().map_err(be)?;
        for ((cs_snap, ss_snap), (cs, ss)) in snaps.iter().zip(self.conv_states.iter().zip(&self.ssm_states)) {
            rec.copy_buf_region(cs_snap, k as u64 * cs.size(), cs, 0, cs.size());
            rec.copy_buf_region(ss_snap, k as u64 * ss.size(), ss, 0, ss.size());
        }
        rec.finish_and_wait().map_err(be)?;
        Ok(())
    }

    fn max_verify_drafts(&self) -> usize {
        VERIFY_MAX - 1
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        let cap = want_drafts.min(self.max_verify_drafts());
        if cap == 0 || self.ensure_rec_snaps().is_err() {
            return 0;
        }
        cap
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        export_state_bufs(&self.ctx, self.conv_states.iter().chain(&self.ssm_states)).map(Some)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        import_state_bufs(&self.ctx, self.conv_states.iter().chain(&self.ssm_states), data)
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
    #[ignore = "benchmark: OCAK_NEMOTRON_TEST_MODEL"]
    fn step_rows_throughput() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(m) = std::env::var("OCAK_NEMOTRON_TEST_MODEL") else { return };
        let g = Arc::new(GgufFile::open(&m).unwrap());
        let tok = ocak_tok::Tokenizer::from_gguf(&g).unwrap();
        let mut ex = NemotronHVkExec::new(g, 16384).unwrap();
        let kv: u64 = ex.kv_caches.iter().map(|b| b.size()).sum();
        let st: u64 = ex.conv_states.iter().chain(&ex.ssm_states).map(|b| b.size()).sum();
        eprintln!(
            "KV of 16384 tokens {} MiB ({} layers), recurrent state {} MiB",
            kv >> 20,
            ex.kv_caches.len(),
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
                        ex.forward_verify_argmax(&row, pos, &[]).unwrap().unwrap();
                    }
                    pos += n;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                eprintln!("round {round} rows {n}: {ms:.2} ms/step, {:.1} tok/s", n as f64 * 1e3 / ms);
            }
        }
    }
}
