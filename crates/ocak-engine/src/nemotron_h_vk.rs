//! Vulkan executor for NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`, e.g. Nemotron 3 Nano 30B-A3B).
//!
//! Shares `NemotronHCfg` with `nemotron_h_exec.rs` (CPU reference). Mamba2 layers use the `mamba2_conv` and
//! `mamba2_scan` kernels (the scan carries the `D` skip and the `silu(z)` gate), attention layers the paged GQA
//! kernels without RoPE, and MoE layers the squared-ReLU expert path of `nemochonk_vk.rs`: routed experts in VRAM,
//! in host memory (GTT, with an `ExpertCache` of VRAM slots) or, past the GTT cap, on the CPU from the mmap'd file. With
//! experts larger than the RAM (`OCAK_EXPERT_DISK_CACHE`) the cache is filled from the model file instead (`expert_disk`).

use std::sync::Arc;

use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{Buffer, VkContext};

use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::{ExpertCache, MAX_IDS, MAX_SLOTS};
use crate::expert_disk::{DiskIo, DiskMode};
use crate::nemochonk_vk::{cpu_latent_experts, upload_experts, upload_f32, upload_weight, WeightBuf};
use crate::nemotron_h_exec::{routed_experts, NemotronHCfg, NhKind};
use crate::seq_store::{RowSeq, SeqShape, SeqStore, PAGE_TOKENS, SLOT_CAP0};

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
        /// Granite: the SiLU gate, shaped like `up_exps`.
        gate_exps: Option<(WeightBuf, u64)>,
        up_exps: WeightBuf,
        down_exps: WeightBuf,
        u_slice: u64,
        d_slice: u64,
        in_gtt: bool,
        /// Read from the model file (`NemotronHVkExec::disk`): the expert buffers above are empty stand-ins.
        on_disk: bool,
        cache: Option<ExpertCache>,
    },
    /// Layers past VRAM + the GTT cap run their routed experts on the CPU from the mmap'd GGUF.
    Cpu {
        gate_ti: Option<TensorInfo>,
        up_ti: TensorInfo,
        down_ti: TensorInfo,
    },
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
        gate: Option<Wt>,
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
        gate_shexp: Option<Wt>,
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
    ffn_gate: Buffer,
    ffn_mid: Buffer,
    r_logits: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    moe_list: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    e_gate: Buffer,
    e_up: Buffer,
    e_tmp: Buffer,
    lat_in: Buffer,
    lat_out: Buffer,
    sh_gate: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    no_bias: Buffer,
    logits: Buffer,
    argmax_out: Buffer,
    pt: Buffer,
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
    seq: SeqStore,
    /// Sequences of the running multi-slot step (empty: all rows belong to the working sequence).
    rows: Vec<RowSeq>,
    /// Lazy per-Mamba-layer rollback snapshots for multi-token speculative verification (prompt lookup / draft model).
    rec_snaps: Option<Vec<(Buffer, Buffer)>>,
    b: VkScratch,
    /// Experts read from the model file, and the VRAM buffers in which a prompt batch finds a whole layer of them.
    disk: Option<(DiskIo, Vec<Buffer>)>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

const VERIFY_MAX: usize = 4;

/// A layer's expert tensors, in the order of its `ExpertCache` buffers (the gate only for Granite).
const EXPERT_TENSORS: [&str; 3] = ["ffn_up_exps.weight", "ffn_gate_exps.weight", "ffn_down_exps.weight"];

/// Which MoE layers stay in VRAM (true) when the others are read from the file, and how many experts (at most `target`) each
/// of those caches there. `bytes`, `n_exp`: of each layer. None if the caches could not hold the experts of one token.
fn disk_plan(bytes: &[u64], n_exp: &[u64], n_used: usize, room: u64, target: usize) -> Option<(Vec<bool>, usize)> {
    let per_exp = bytes.iter().zip(n_exp).map(|(b, n)| b / n).max().filter(|&b| b > 0)?;
    let fewest = n_exp.iter().min().map_or(0, |&n| n as usize);
    let most = target.min(fewest).min(MAX_SLOTS).max(n_used);
    let mut left = room;
    let mut in_vram: Vec<bool> = bytes
        .iter()
        .map(|&b| {
            let fits = b <= left;
            left -= if fits { b } else { 0 };
            fits
        })
        .collect();
    loop {
        let on_disk = in_vram.iter().filter(|&&v| !v).count() as u64;
        let slots = (left / per_exp).checked_div(on_disk).unwrap_or(0) as usize;
        match in_vram.iter().rposition(|&v| v) {
            Some(j) if slots < most => {
                in_vram[j] = false;
                left += bytes[j];
            }
            _ => return (slots >= n_used && n_used <= MAX_IDS).then_some((in_vram, slots.min(most))),
        }
    }
}

impl NemotronHVkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemotronHCfg::from_gguf(&g)?;
        let ctx = VkContext::new().map_err(be)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let env_usize = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok());
        // 1024 against 512 on an RX 6700 XT: Cascade-3 1141 / 852 tok/s, Bolt 524 / 441 (8K-token prompts). 2048 gives
        // Cascade-3 another 10% (1256) but Bolt only 453, and its scratch costs a resident layer.
        // Experts read from the file are read once per batch, so there the largest is best.
        let all_experts: u64 = g.tensors.iter().filter(|t| t.name.contains("_exps.")).map(|t| t.n_bytes).sum();
        let disk_mode = if ctx.is_integrated() { DiskMode::Off } else { DiskMode::from_env() };
        let wants_disk = |in_host: u64| {
            let free = crate::gpu_mem::free_host_visible(&ctx).saturating_sub(crate::gpu_mem::host_reserve(1536));
            in_host > 0 && disk_mode.wants(in_host, free, ocak_sysfs::amdgpu::host_memory().total_bytes)
        };
        let disk_likely = wants_disk(all_experts.saturating_sub(crate::gpu_mem::free_vram(&ctx).unwrap_or(ctx.vram_bytes())));
        let pb = env_usize("OCAK_NEMOTRON_PB").unwrap_or(if disk_likely { 2048 } else { 1024 });
        let pb = pb.clamp(16, 2048).min(max_ctx.max(16));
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
        let output_norm = upload_f32(&ctx, &cfg.output_norm(&g)?)?;
        let scales = cfg.weight_scales(&g)?;
        let out_ti = g.tensor("output.weight").unwrap_or(embd_ti);
        let output = Wt {
            w: upload_weight(&ctx, &g, out_ti, false)?,
            s: scales.get(&out_ti.name).copied().unwrap_or(1.0),
        };

        // Recurrent state and KV caches.
        let ch = cfg.conv_channels();
        let mk_dev = |bytes: u64| ctx.create_device_buffer(bytes.max(64)).map_err(be);
        let n_pages = max_ctx.div_ceil(PAGE_TOKENS);
        let mut kv_page_bytes = Vec::new();
        let mut kvd_max = 0usize;
        for i in 0..cfg.n_layer {
            if cfg.kinds[i] == NhKind::Attn {
                kvd_max = kvd_max.max(cfg.head_count_kv[i] * cfg.head_dim);
                kv_page_bytes.push(ocak_vk::kv_page_words(cfg.head_count_kv[i], cfg.head_dim) as u64 * 4);
            }
        }
        let shape = SeqShape {
            n_rec: cfg.n_mamba_layers(),
            conv_bytes: ((cfg.ssm_d_conv - 1) * ch * 4) as u64,
            state_bytes: (cfg.ssm_d_inner * cfg.ssm_d_state * 4) as u64,
            kv_page_bytes,
            kv_rings: Vec::new(),
            first_cap: SLOT_CAP0,
            max_ctx,
        };
        let seq = SeqStore::new(Arc::clone(&ctx), shape)?;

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
        let op_t = |i: usize, s: &str| g.tensor(&cfg.tensor_name(i, s));
        for i in 0..cfg.n_layer {
            if let (Some(u), Some(d)) = (op_t(i, "ffn_up_exps.weight"), op_t(i, "ffn_down_exps.weight")) {
                max_ffe = max_ffe.max(u.ne[1] as usize);
                max_eout = max_eout.max(d.ne[1] as usize);
            }
            if let Some(l) = op_t(i, "ffn_latent_down.weight") {
                max_lat = max_lat.max(l.n_rows());
            }
        }
        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let pt = mk(pt_vec.len())?;
        ctx.upload(&pt, 0, bytemuck::cast_slice(&pt_vec)).map_err(be)?;
        let no_bias = mk(n_exp)?;
        ctx.zero_buffer(&no_bias).map_err(be)?;
        // Buffers for the gates' outputs, which only Granite has.
        let gate = |n: usize| mk(if cfg.granite { n } else { 1 });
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
            ffn_gate: gate(pb * max_ff)?,
            ffn_mid: mk(pb * max_ff.max(cfg.n_ff_shexp))?,
            r_logits: mk(pb * n_exp)?,
            top_ids: mk(pb * n_used)?,
            top_w: mk(pb * n_used)?,
            moe_list: mk(n_exp + n_exp * pb)?,
            cache_ids: mk(pb * n_used)?,
            cache_misses: mk(pb * n_used * 2)?,
            e_gate: gate(pb * n_used * max_ffe)?,
            e_up: mk(pb * n_used * max_ffe)?,
            e_tmp: mk(pb * n_used * max_eout)?,
            lat_in: mk(pb * max_lat)?,
            lat_out: mk(pb * max_lat)?,
            sh_gate: gate(pb * cfg.n_ff_shexp.max(1))?,
            sh_mid: mk(pb * cfg.n_ff_shexp.max(1))?,
            sh_out: mk(pb * ne)?,
            no_bias,
            logits: mk(VERIFY_MAX * cfg.n_vocab)?,
            argmax_out: mk(VERIFY_MAX)?,
            pt,
        };

        // Expert placement: VRAM first (first fit with each layer's real size), then GTT, the rest on the CPU.
        let moe_layers: Vec<usize> = (0..cfg.n_layer)
            .filter(|&i| cfg.kinds[i] == NhKind::Ffn && op_t(i, "ffn_up_exps.weight").is_some())
            .collect();
        let exp_bytes = |i: usize| -> u64 {
            ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                .iter()
                .map(|s| op_t(i, s).map_or(0, |t| t.n_bytes))
                .sum()
        };
        let moe_bytes: Vec<u64> = moe_layers.iter().map(|&i| exp_bytes(i)).collect();
        // Experts per layer (Nemotron 3.5 Bolt varies them; `expert_count` is the maximum).
        let moe_nexp: Vec<u64> = moe_layers
            .iter()
            .map(|&i| op_t(i, "ffn_up_exps.weight").map_or(1, |t| t.ne[2].max(1)))
            .collect();
        let trunk: u64 = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("blk.") && !t.name.contains("_exps."))
            .map(|t| t.n_bytes)
            .sum();
        // amdgpu's figures on an AMD GPU, else the driver's memory budget (the heap size when it has none).
        // On UMA (APU / integrated GPU), VRAM and GTT are the same physical RAM: budget once from effective free RAM
        // and leave gtt_left = 0 so unified memory is never double-counted or copied into a RAM->RAM ExpertCache.
        let uma = crate::gpu_mem::is_uma(&ctx);
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let free_vram = match &tel {
            Some(t) if t.is_apu() => t.effective_free_bytes(),
            Some(t) => t.vram_total_bytes.saturating_sub(t.vram_used_bytes),
            None => crate::gpu_mem::free_vram(&ctx).unwrap_or(ctx.vram_bytes()),
        };
        let free_gtt = if uma { 0 } else { crate::gpu_mem::free_gtt(&ctx) };
        let reserve = (env_usize("OCAK_VRAM_RESERVE_MB").unwrap_or(1024) as u64) << 20;
        let mut vram_left = free_vram.saturating_sub(reserve).saturating_sub(trunk);
        let mut gtt_left = free_gtt.saturating_sub(crate::gpu_mem::host_reserve(1536));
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
        let cache_slots = slots_for(&tier, vram_left);
        let mut cache_slots = if cache_slots >= n_used { cache_slots } else { 0 };
        let in_host = tier.iter().zip(&moe_bytes).filter(|t| *t.0 != 0).map(|t| t.1).sum();
        let mut stage_bytes = Vec::new();
        if wants_disk(in_host) {
            let tensors = |s: &str| moe_layers.iter().filter_map(|&i| op_t(i, s)).collect::<Vec<_>>();
            stage_bytes = EXPERT_TENSORS
                .iter()
                .filter_map(|s| tensors(s).iter().map(|t| t.n_bytes).max())
                .collect();
            let shapes_ok = EXPERT_TENSORS
                .iter()
                .flat_map(|s| tensors(s))
                .all(|t| t.ne[0].is_multiple_of(32) && (t.n_bytes / t.ne[2].max(1)).is_multiple_of(16));
            let room = free_vram.saturating_sub(reserve + trunk + stage_bytes.iter().sum::<u64>());
            let can = shapes_ok && ctx.try_begin().is_ok_and(|r| r.can_split());
            match disk_plan(&moe_bytes, &moe_nexp, n_used, room, slot_target).filter(|_| can) {
                Some((in_vram, slots)) => {
                    tier = in_vram.iter().map(|&v| if v { 0 } else { 3 }).collect();
                    cache_slots = slots;
                }
                None => eprintln!("ocak: expert disk mode is not possible here (too little free VRAM, or the driver)"),
            }
        }
        let count = |t: u8| tier.iter().filter(|&&x| x == t).count();
        let gtt_moe = count(1);
        let disk = if count(3) > 0 {
            let on_disk: Vec<usize> = moe_layers.iter().zip(&tier).filter(|t| *t.1 == 3).map(|t| *t.0).collect();
            let names: Vec<&str> = EXPERT_TENSORS.into_iter().filter(|s| op_t(on_disk[0], s).is_some()).collect();
            let name = |i: usize, s: &str| cfg.tensor_name(i, s);
            let io = DiskIo::new(&ctx, &g, (cfg.n_layer, n_used, n_exp), &name, &names, &on_disk, 0..0, None)?;
            let stage = stage_bytes.iter().map(|&b| mk_dev(b)).collect::<Result<Vec<_>, _>>()?;
            Some((io, stage))
        } else {
            None
        };
        eprintln!(
            "ocak: {} vk: {} layers ({} Mamba2, {} attention, {} MoE: {} VRAM + {} GTT [{} LRU slots/layer] + {} CPU + {} disk), max_ctx={}, pb={}",
            cfg.arch,
            cfg.n_layer,
            cfg.n_mamba_layers(),
            cfg.n_attn_layers(),
            moe_layers.len(),
            count(0),
            gtt_moe,
            cache_slots,
            count(2),
            count(3),
            max_ctx,
            pb
        );

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let (mut n_mamba, mut n_attn, mut n_moe) = (0usize, 0usize, 0usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| cfg.tensor_name(i, s);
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
                NhKind::Ffn if cfg.is_moe(&g, i) => {
                    let j = n_moe;
                    n_moe += 1;
                    let (up_ti, down_ti) = (req_t(&g, &p("ffn_up_exps.weight"))?, req_t(&g, &p("ffn_down_exps.weight"))?);
                    let gate_ti = cfg.granite.then(|| req_t(&g, &p("ffn_gate_exps.weight"))).transpose()?;
                    if gate_ti.is_some_and(|t| t.ne != up_ti.ne) {
                        return Err(EngineError::Unsupported(format!(
                            "{}: gate and up experts differ in shape",
                            cfg.arch
                        )));
                    }
                    let storage = if tier[j] == 2 {
                        MoeStorage::Cpu {
                            gate_ti: gate_ti.cloned(),
                            up_ti: up_ti.clone(),
                            down_ti: down_ti.clone(),
                        }
                    } else if tier[j] == 3 {
                        let stand_in = |t: &TensorInfo| -> Result<(WeightBuf, u64), EngineError> {
                            let w = WeightBuf {
                                buf: mk_dev(0)?,
                                ty: ocak_vk::WType::from_ggml(t.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?,
                                k: t.ne[0] as u32,
                                m: t.ne[1] as u32,
                            };
                            Ok((w, t.n_bytes / t.ne[2].max(1)))
                        };
                        let gate_exps = gate_ti.map(stand_in).transpose()?;
                        let ((up_exps, u_slice), (down_exps, d_slice)) = (stand_in(up_ti)?, stand_in(down_ti)?);
                        let slices: Vec<u64> = [Some(u_slice), gate_exps.as_ref().map(|t| t.1), Some(d_slice)]
                            .into_iter()
                            .flatten()
                            .collect();
                        let cache = ExpertCache::new(&ctx, &slices, up_ti.ne[2] as usize, cache_slots)
                            .ok_or_else(|| EngineError::Backend("expert disk mode: no VRAM left for the expert caches".into()))?;
                        MoeStorage::Gpu {
                            gate_exps,
                            up_exps,
                            down_exps,
                            u_slice,
                            d_slice,
                            in_gtt: false,
                            on_disk: true,
                            cache: Some(cache),
                        }
                    } else {
                        let gtt = tier[j] == 1;
                        let (up_exps, u_slice, u_gtt) = upload_experts(&ctx, &g, up_ti, gtt)?;
                        let (down_exps, d_slice, d_gtt) = upload_experts(&ctx, &g, down_ti, gtt)?;
                        let gate = gate_ti.map(|t| upload_experts(&ctx, &g, t, gtt)).transpose()?;
                        let in_gtt = u_gtt || d_gtt || gate.as_ref().is_some_and(|t| t.2);
                        let gate_exps = gate.map(|(w, slice, _)| (w, slice));
                        let cache = if in_gtt && cache_slots > 0 {
                            let slices: Vec<u64> = [Some(u_slice), gate_exps.as_ref().map(|t| t.1), Some(d_slice)]
                                .into_iter()
                                .flatten()
                                .collect();
                            ExpertCache::new(&ctx, &slices, up_ti.ne[2] as usize, cache_slots)
                        } else {
                            None
                        };
                        MoeStorage::Gpu {
                            gate_exps,
                            up_exps,
                            down_exps,
                            u_slice,
                            d_slice,
                            in_gtt,
                            on_disk: false,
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
                        gate_shexp: if cfg.granite { opt_w("ffn_gate_shexp.weight")? } else { None },
                        up_shexp: opt_w("ffn_up_shexp.weight")?,
                        down_shexp: opt_w("ffn_down_shexp.weight")?,
                    }
                }
                NhKind::Ffn => VkOp::Dense {
                    gate: cfg.granite.then(|| w("ffn_gate.weight")).transpose()?,
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                },
            };
            layers.push(VkLayer {
                norm: upload_f32(&ctx, &req_f32(&g, &cfg.norm_name(i))?)?,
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
            seq,
            rows: Vec::new(),
            rec_snaps: None,
            b,
            disk,
        };
        exec.reset_recurrent()?;
        // The CPU layers' experts are read from the mapped file: fetch them now, not during the first answer.
        let on_cpu = moe_layers.iter().zip(&tier).filter(|&(_, &t)| t == 2);
        let experts = on_cpu
            .flat_map(|(&i, _)| ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].map(|s| exec.cfg.tensor_name(i, s)));
        exec.g.will_need(experts.filter_map(|n| exec.g.tensor(&n).cloned()).collect());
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

    /// The FFN's hidden values in `x`: `silu(gate) * x` with a gate, else `relu(x)^2`.
    fn act(rec: &mut ocak_vk::Recorder<'_>, gate: Option<&Buffer>, x: &Buffer, n: u32) {
        Self::act_at(rec, gate, x, 0, n);
    }

    /// `act` for the `n` values from `off` on.
    fn act_at(rec: &mut ocak_vk::Recorder<'_>, gate: Option<&Buffer>, x: &Buffer, off: u64, n: u32) {
        match gate {
            Some(g) => rec.swiglu(g, off, x, off, x, off, n),
            None => rec.relu2_clamp(x, off, x, off, n, 0.0),
        }
    }

    fn ensure_rec_snaps(&mut self) -> Result<(), EngineError> {
        if self.rec_snaps.is_some() {
            return Ok(());
        }
        let n_slots = (VERIFY_MAX - 1) as u64;
        let mut snaps = Vec::with_capacity(self.seq.work.conv.len());
        for (cs, ss) in self.seq.work.conv.iter().zip(&self.seq.work.state) {
            let cbuf = self.ctx.create_device_buffer(n_slots * cs.size()).map_err(be)?;
            let sbuf = self.ctx.create_device_buffer(n_slots * ss.size()).map_err(be)?;
            snaps.push((cbuf, sbuf));
        }
        self.rec_snaps = Some(snaps);
        Ok(())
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
            self.seq.ensure_cap(pos0 + tokens.len())?;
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
        let seqs = self.seq.of_rows(&self.rows);
        let snap_n = if verify_all && seqs.is_empty() { bt.saturating_sub(1) } else { 0 };
        let need_last_ffn = want_logits || want_hidden || argmax || verify_all;

        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        rec.embed_batch(self.tok_embd.ty, &self.tok_embd.buf, tokens, &self.b.x, 0, ne);
        rec.barrier();
        if c.embd_scale != 1.0 {
            rec.scale(&self.b.x, 0, bt * ne, c.embd_scale);
            rec.barrier();
        }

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
                            &s.state[*idx],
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
                            &self.seq.work.conv[*idx],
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
                            &self.seq.work.state[*idx],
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
                    rec.rms_norm_groups_io(&self.b.y, 0, di, norm, 0, &self.b.yn, 0, di, di / ng, c.ssm_eps, bt, ng);
                    rec.barrier();
                    Self::proj(&mut rec, ssm_out, &self.b.yn, &self.b.upd, bt);
                }
                VkOp::Attn { wq, wk, wv, wo, n_kv, idx } => {
                    Self::proj(&mut rec, wq, &self.b.cur, &self.b.q, bt);
                    Self::proj(&mut rec, wk, &self.b.cur, &self.b.k, bt);
                    Self::proj(&mut rec, wv, &self.b.cur, &self.b.v, bt);
                    rec.barrier();
                    let kv = seqs.first().map_or_else(|| &self.seq.work.kv[*idx], |(s, _)| &s.kv[*idx]);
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
                    } else if seqs.is_empty() {
                        let (q, o) = (&self.b.q, &self.b.attn_out);
                        rec.attention_tokens(q, 0, kv, 0, &self.b.pt, 0, o, 0, nh, *n_kv, hd, pos0 as u32, 0, bt);
                    } else {
                        let qd = (nh * hd) as u64;
                        for (t, (s, pos)) in seqs.iter().enumerate() {
                            let (t, kv, pos) = (t as u64, &s.kv[*idx], *pos);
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
                VkOp::Dense { gate, up, down } => {
                    Self::proj(&mut rec, up, &self.b.cur, &self.b.ffn_mid, bt);
                    if let Some(gate) = gate {
                        Self::proj(&mut rec, gate, &self.b.cur, &self.b.ffn_gate, bt);
                    }
                    rec.barrier();
                    Self::act(&mut rec, gate.as_ref().map(|_| &self.b.ffn_gate), &self.b.ffn_mid, bt * up.m);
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
                    gate_shexp,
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
                    if let Some(g) = gate_shexp {
                        Self::proj(&mut rec, g, &self.b.cur, &self.b.sh_gate, bt);
                    }
                    rec.barrier();
                    let (bias, bias_mode) = match exp_probs_b {
                        Some(b) => (b, 1u32),
                        None => (&self.b.no_bias, 0u32),
                    };
                    let (r, ids, ws) = (&self.b.r_logits, &self.b.top_ids, &self.b.top_w);
                    if c.granite {
                        rec.moe_topk_softmax_batch(r, ids, ws, n_exp, n_used, c.exp_scale, None, bt);
                    } else {
                        rec.moe_topk_batch_mode(r, bias, ids, ws, n_exp, n_used, bias_mode, c.exp_norm, c.exp_scale, bt);
                    }
                    let shared = up_shexp.as_ref().zip(down_shexp.as_ref());
                    if let Some((u, _)) = shared {
                        Self::act(&mut rec, gate_shexp.as_ref().map(|_| &self.b.sh_gate), &self.b.sh_mid, bt * u.m);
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
                            gate_exps,
                            up_exps,
                            down_exps,
                            u_slice,
                            d_slice,
                            in_gtt,
                            on_disk,
                            cache,
                        } => {
                            let (din, ffe, dout) = (up_exps.k, up_exps.m, down_exps.m);
                            let e_gate = gate_exps.as_ref().map(|_| &self.b.e_gate);
                            if bt >= 8 {
                                rec.moe_group(&self.b.top_ids, &self.b.moe_list, bt * n_used, n_exp, bt);
                                rec.barrier();
                                let list = Some(&self.b.moe_list);
                                let mut bufs = (&up_exps.buf, gate_exps.as_ref().map(|t| &t.0.buf), &down_exps.buf);
                                if let Some((io, stage)) = self.disk.as_mut().filter(|_| *on_disk) {
                                    let dst: Vec<&Buffer> = stage.iter().collect();
                                    let slices = [Some(*u_slice), gate_exps.as_ref().map(|t| t.1), Some(*d_slice)];
                                    let slices: Vec<u64> = slices.into_iter().flatten().collect();
                                    let last = c.n_layer - usize::from(!need_last_ffn);
                                    let counts = (&self.b.moe_list, n_exp as usize);
                                    io.stage(&self.ctx, &mut rec, li, &mut (li + 1..last), bt, counts, &dst, &slices)?;
                                    bufs = (dst[0], gate_exps.as_ref().map(|_| dst[1]), dst[dst.len() - 1]);
                                    // That waited for everything before it.
                                    paced_layers = 0;
                                }
                                let up = (up_exps, bufs.0, *u_slice, &self.b.e_up);
                                let gate = gate_exps.as_ref().zip(bufs.1).map(|((w, slice), b)| (w, b, *slice, &self.b.e_gate));
                                for (w, buf, slice, y) in [Some(up), gate].into_iter().flatten() {
                                    rec.qmm_grouped(w.ty, buf, 0, slice, x_e, 0, din, n_used, bt, y, 0, w.k, w.m, n_exp, list, bt);
                                }
                                rec.barrier();
                                Self::act(&mut rec, e_gate, &self.b.e_up, bt * n_used * ffe);
                                rec.barrier();
                                rec.qmm_grouped(
                                    down_exps.ty,
                                    bufs.2,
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
                            } else if let (true, Some((io, _)), Some(cc)) = (*on_disk, self.disk.as_mut(), cache) {
                                let (ids, slots, misses) = (&self.b.top_ids, &self.b.cache_ids, &self.b.cache_misses);
                                let slices = [Some(*u_slice), gate_exps.as_ref().map(|t| t.1), Some(*d_slice)];
                                let slices: Vec<u64> = slices.into_iter().flatten().collect();
                                let down_i = slices.len() - 1;
                                // The experts of a group of tokens are used before the next lookup may evict them.
                                let group = cc.group_tokens(n_used);
                                for t0 in (0..bt).step_by(group as usize) {
                                    let t1 = (t0 + group).min(bt);
                                    let count = (t1 - t0) * n_used;
                                    io.lookup(&mut rec, li, cc, (ids, t0 * n_used, count), slots, misses, n_exp, &slices)?;
                                    let up = (up_exps, *u_slice, &cc.bufs[0], &self.b.e_up);
                                    let gate = gate_exps.as_ref().map(|(w, slice)| (w, *slice, &cc.bufs[1], &self.b.e_gate));
                                    for (w, slice, src, y) in [Some(up), gate].into_iter().flatten() {
                                        for t in t0..t1 {
                                            let (x_off, y_off) = ((t * din) as u64, (t * n_used * ffe) as u64);
                                            rec.qmv_id_batch(
                                                w.ty,
                                                src,
                                                slots,
                                                t * n_used,
                                                n_used,
                                                x_e,
                                                x_off,
                                                0,
                                                y,
                                                y_off,
                                                w.k,
                                                w.m,
                                                slice,
                                            );
                                        }
                                    }
                                    rec.barrier();
                                    Self::act_at(&mut rec, e_gate, &self.b.e_up, (t0 * n_used * ffe) as u64, count * ffe);
                                    rec.barrier();
                                    for t in t0..t1 {
                                        rec.qmv_id_batch(
                                            down_exps.ty,
                                            &cc.bufs[down_i],
                                            slots,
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
                                    rec.barrier();
                                }
                            } else {
                                // One resolve maps every routed entry of the chunk to a distinct slot (at most 32 per call).
                                let cached = cache.as_ref().filter(|cc| *in_gtt && bt * n_used <= cc.slots.min(32));
                                if let Some(cc) = cached {
                                    let gate = gate_exps.as_ref();
                                    let srcs = [Some(&up_exps.buf), gate.map(|t| &t.0.buf), Some(&down_exps.buf)];
                                    let srcs: Vec<&Buffer> = srcs.into_iter().flatten().collect();
                                    let sizes = [Some(*u_slice), gate.map(|t| t.1), Some(*d_slice)];
                                    let sizes: Vec<u64> = sizes.into_iter().flatten().collect();
                                    let down_i = srcs.len() - 1;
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
                                        down_i,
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
                                    cc.fill_from(&mut rec, &self.b.cache_misses, bt * n_used, &srcs, &sizes, down_i);
                                    let up = (up_exps, *u_slice, &cc.bufs[0], &self.b.e_up);
                                    let gate = gate.map(|(w, slice)| (w, *slice, &cc.bufs[1], &self.b.e_gate));
                                    for (w, slice, src, y) in [Some(up), gate].into_iter().flatten() {
                                        for t in 0..bt {
                                            let (ids, x_off, y_off) = (&self.b.cache_ids, (t * din) as u64, (t * n_used * ffe) as u64);
                                            rec.qmv_id_batch(w.ty, src, ids, t * n_used, n_used, x_e, x_off, 0, y, y_off, w.k, w.m, slice);
                                        }
                                    }
                                    if let Some((_, dn)) = shared {
                                        if dn.s != 1.0 {
                                            rec.scale(&self.b.sh_out, 0, bt * dn.m, dn.s);
                                        }
                                    }
                                    rec.barrier();
                                    Self::act(&mut rec, e_gate, &self.b.e_up, bt * n_used * ffe);
                                    rec.barrier();
                                    for t in 0..bt {
                                        rec.qmv_id_batch(
                                            down_exps.ty,
                                            &cc.bufs[down_i],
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
                                    let up = (up_exps, *u_slice, &self.b.e_up);
                                    let gate = gate_exps.as_ref().map(|(w, slice)| (w, *slice, &self.b.e_gate));
                                    for (w, slice, y) in [Some(up), gate].into_iter().flatten() {
                                        for t in 0..bt {
                                            let (ids, x_off, y_off) = (&self.b.top_ids, (t * din) as u64, (t * n_used * ffe) as u64);
                                            rec.qmv_id_batch(
                                                w.ty,
                                                &w.buf,
                                                ids,
                                                t * n_used,
                                                n_used,
                                                x_e,
                                                x_off,
                                                0,
                                                y,
                                                y_off,
                                                w.k,
                                                w.m,
                                                slice,
                                            );
                                        }
                                    }
                                    rec.barrier();
                                    Self::act(&mut rec, e_gate, &self.b.e_up, bt * n_used * ffe);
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
                        MoeStorage::Cpu { gate_ti, up_ti, down_ti } => {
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
                            let out = match gate_ti {
                                Some(_) => routed_experts(&self.g, gate_ti.as_ref(), [up_ti, down_ti], &ids, &ws, &xin, nu),
                                None => {
                                    cpu_latent_experts(&self.g, up_ti, down_ti, n_exp as usize, &ids, &ws, &xin, n_tok, nu, din, ffe, 0.0)
                                }
                            };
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

impl Executor for NemotronHVkExec {
    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        if let Some((io, _)) = &mut self.disk {
            io.adapt_memory();
        }
        Ok(())
    }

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
            self.rows = g.iter().map(RowSeq::of).collect();
            let tokens: Vec<u32> = g.iter().map(|s| s.token).collect();
            let r = self.run_chunk_inner(&tokens, 0, false, false, false, true);
            self.rows.clear();
            out.extend(r?.1);
        }
        Ok(Some(out))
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
        for ((cs_snap, ss_snap), (cs, ss)) in snaps.iter().zip(self.seq.work.conv.iter().zip(&self.seq.work.state)) {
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

    #[test]
    fn disk_plan_fills_the_caches_first() {
        // Bolt: layers with different numbers of experts. Two of them make room for the caches of the others.
        let (bytes, n_exp) = ([800u64, 400, 800, 800], [128u64, 64, 128, 128]);
        let (in_vram, slots) = disk_plan(&bytes, &n_exp, 4, 2000, 24).unwrap();
        assert_eq!((in_vram, slots), (vec![true, true, false, false], 24));
        // Little room: every layer has a cache, and none if it cannot hold one token's experts.
        let (in_vram, slots) = disk_plan(&bytes, &n_exp, 4, 240, 24).unwrap();
        assert!(in_vram.iter().all(|v| !v) && slots == 10, "{in_vram:?} {slots}");
        assert!(disk_plan(&bytes, &n_exp, 12, 240, 24).is_none());
        assert!(disk_plan(&[], &[], 4, 240, 24).is_none());
    }

    /// Time of a step with 1..4 rows (rows from different texts), an estimate for batched slots.
    #[test]
    #[ignore = "benchmark: OCAK_NEMOTRON_TEST_MODEL"]
    fn step_rows_throughput() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(m) = std::env::var("OCAK_NEMOTRON_TEST_MODEL") else { return };
        let g = Arc::new(GgufFile::open(&m).unwrap());
        let tok = ocak_tok::Tokenizer::from_gguf(&g).unwrap();
        let mut ex = NemotronHVkExec::new(g, 16384).unwrap();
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
