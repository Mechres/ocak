//! Vulkan executor for GigaChat 4, Raon-1 mini and Ling 3.0; see `delta_mla_exec.rs` for the architectures and the shared
//! configuration. The delta layers use NemoChonk's kernel, the MLA layers those of GLM-4.7-Flash (`xing_exec.rs`): one
//! f16 latent row per token, absorbed attention for small batches, per-head keys and values rebuilt for prompt batches.
//! The routed experts of a layer are in VRAM, in host memory behind a VRAM cache, or, when that is full too, in the
//! mapped file.

use std::sync::Arc;

use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{Buffer, Recorder, VkContext, WType};

use crate::delta_mla_exec::{cpu_experts, Delta, DeltaMlaCfg, Ffn, Layer, Mixer, Mla, Norm};
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::expert_cache::{copy_experts_first, CacheTotals, ExpertCache, MAX_IDS, MAX_SLOTS};
use crate::nemochonk_vk::{upload_experts, upload_f32, upload_weight, WeightBuf};
use crate::seq_store::{RowSeq, SeqSet, SeqShape, SeqStore, PAGE_TOKENS, SLOT_CAP0};
use crate::submit_pace::{SubmitPacer, MIN_ROWS};
use crate::xing_exec::upload_wk_t;

mod mtp;
use mtp::MtpHead;

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// Rows of one multi-slot step, or of one verify.
const SLOT_ROWS: usize = 4;
/// Rows from which the MLA layers rebuild per-head keys and values (see `mla_unabs_min_rows`).
const UNABSORBED_ROWS: u32 = 80;
/// Keys per pass of that path.
const KEY_RANGE: usize = 1024;
/// Rows from which experts are copied to VRAM for a batch.
const STAGE_ROWS: u32 = 64;
/// Rows from which the matrix kernels beat one dispatch per row.
const GROUPED_ROWS: u32 = 8;

// What `Recorder::helmert_streams` does.
const MERGE: u32 = 1;
const START: u32 = 2;
const ROUTE: u32 = 4;
const MEAN: u32 = 8;

struct VkNorm {
    w: Buffer,
    gate: Option<(Buffer, Buffer)>,
}

impl VkNorm {
    fn load(ctx: &Arc<VkContext>, n: &Norm) -> Result<Self, EngineError> {
        Ok(Self {
            w: upload_f32(ctx, &n.w)?,
            gate: match &n.gate {
                Some((up, down)) => Some((upload_f32(ctx, up)?, upload_f32(ctx, down)?)),
                None => None,
            },
        })
    }
}

fn load_glu(ctx: &Arc<VkContext>, g: &GgufFile, t: &[TensorInfo; 3]) -> Result<[WeightBuf; 3], EngineError> {
    let w = |i: usize| upload_weight(ctx, g, &t[i], false);
    Ok([w(0)?, w(1)?, w(2)?])
}

struct VkDelta {
    qkv: Vec<WeightBuf>,
    conv: Buffer,
    alpha: Vec<WeightBuf>,
    beta: WeightBuf,
    rda: Option<WeightBuf>,
    a: Buffer,
    dt: Buffer,
    gate: WeightBuf,
    /// The norm's weight times `delta_scale`.
    norm: Buffer,
    out: WeightBuf,
}

struct VkMla {
    q_a: WeightBuf,
    q_norm: VkNorm,
    q_b: WeightBuf,
    kv_a: WeightBuf,
    kv_norm: VkNorm,
    /// Matrices per head.
    k_b: WeightBuf,
    v_b: WeightBuf,
    /// `k_b` transposed, for the unabsorbed path.
    k_t: Option<WeightBuf>,
    gate: WeightBuf,
    out: WeightBuf,
}

impl VkMla {
    /// `unabsorbed`: also what rebuilding per-head keys and values needs.
    fn load(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mla, unabsorbed: bool) -> Result<Self, EngineError> {
        let weight = |t: &TensorInfo| upload_weight(ctx, g, t, false);
        Ok(Self {
            q_a: weight(&m.q_a)?,
            q_norm: VkNorm::load(ctx, &m.q_norm)?,
            q_b: weight(&m.q_b)?,
            kv_a: weight(&m.kv_a)?,
            kv_norm: VkNorm::load(ctx, &m.kv_norm)?,
            k_b: weight(&m.k_b)?,
            v_b: weight(&m.v_b)?,
            k_t: if unabsorbed {
                upload_wk_t(ctx, g, &m.k_b).map(|m| m.into_weight())
            } else {
                None
            },
            gate: weight(&m.gate)?,
            out: weight(&m.out)?,
        })
    }
}

enum VkMixer {
    /// With the index of the layer's recurrent state or KV.
    Delta(Box<VkDelta>, usize),
    Mla(Box<VkMla>, usize),
}

enum Experts {
    Gpu {
        /// Gate, up, down, stacked by expert.
        w: [WeightBuf; 3],
        slices: [u64; 3],
        in_host: bool,
        cache: Option<ExpertCache>,
    },
    File([TensorInfo; 3]),
}

/// Where a prompt batch takes the three expert tensors from: buffers, buffers or the file by way of a VRAM buffer.
#[derive(Clone, Copy)]
enum Source<'a> {
    InPlace([&'a Buffer; 3]),
    Copied([&'a Buffer; 3], &'a Buffer),
    File(&'a [TensorInfo; 3], &'a Buffer),
}

struct VkMoe {
    router: WeightBuf,
    bias: Buffer,
    experts: Experts,
    shared: Option<[WeightBuf; 3]>,
}

enum VkFfn {
    Dense([WeightBuf; 3]),
    Moe(Box<VkMoe>),
}

struct VkLayer {
    norms: [VkNorm; 2],
    post: [Option<VkNorm>; 2],
    routers: Option<[(Buffer, Buffer); 2]>,
    mixer: VkMixer,
    ffn: VkFfn,
}

/// MLA scratch of one row of a multi-slot step.
struct RowScratch {
    q: Buffer,
    kv: Buffer,
    q_lat: Buffer,
    lat: Buffer,
}

struct Scratch {
    /// The residual, or the input of a block when there are streams.
    x: Buffer,
    cur: Buffer,
    upd: Buffer,
    streams: Option<(Buffer, Buffer)>,
    raw: [Buffer; 3],
    qkv: Buffer,
    low: Buffer,
    alpha: Buffer,
    beta: Buffer,
    rda: Buffer,
    y: Buffer,
    gate: Buffer,
    q_a: Buffer,
    q_full: Buffer,
    kv_raw: Buffer,
    /// Latent queries, or per-head keys of a key range.
    q_lat: Buffer,
    /// Latent results, or per-head values.
    lat: Buffer,
    keys: Buffer,
    ml: Buffer,
    val: Buffer,
    rows: Vec<RowScratch>,
    head_ids: Buffer,
    g: Buffer,
    u: Buffer,
    sg: Buffer,
    su: Buffer,
    router: Buffer,
    ids: Buffer,
    ws: Buffer,
    list: Buffer,
    slot_ids: Buffer,
    misses: Buffer,
    e_out: Buffer,
    logits: Buffer,
    argmax: Buffer,
}

pub struct DeltaMlaVkExec {
    g: Arc<GgufFile>,
    ctx: Arc<VkContext>,
    cfg: DeltaMlaCfg,
    max_ctx: usize,
    pb: usize,
    pacer: SubmitPacer,
    attn_pacer: SubmitPacer,
    decode_split: usize,
    embd: WeightBuf,
    output: Option<WeightBuf>,
    output_norm: VkNorm,
    layers: Vec<VkLayer>,
    seq: SeqStore,
    /// Sequences of the running multi-slot step (empty: all rows belong to the working sequence).
    rows: Vec<RowSeq>,
    b: Scratch,
    /// VRAM for one expert tensor of a layer outside VRAM.
    stage: Option<Buffer>,
    /// The model's draft head (GigaChat 4), with what rolls a verify back.
    mtp: Option<MtpHead>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

/// What a chunk is run for, besides the states and caches it leaves behind.
#[derive(Clone, Copy, Default)]
struct Want {
    logits: bool,
    hidden: bool,
    argmax: bool,
    /// Logits or best tokens of every row (at most `SLOT_ROWS`), not just the last. Rows of the working sequence are then
    /// a verify: the states between them are kept for a rollback.
    all_rows: bool,
    /// The draft head may continue from here.
    draft: bool,
}

const NOTHING: Want = Want {
    logits: false,
    hidden: false,
    argmax: false,
    all_rows: false,
    draft: false,
};
const ARGMAX: Want = Want { argmax: true, ..NOTHING };
const ALL_LOGITS: Want = Want {
    logits: true,
    all_rows: true,
    ..NOTHING
};

impl From<Out> for Want {
    fn from(o: Out) -> Self {
        Self {
            logits: o.logits,
            hidden: o.hidden,
            ..NOTHING
        }
    }
}

/// Per verified token: its result, and an (unused, empty) hidden row.
type Verified<T> = (Vec<T>, Vec<Vec<f32>>);

/// Best tokens, and the logits of every row with `Want::all_rows`.
type Results = (Vec<u32>, Vec<Vec<f32>>);

fn kv_page(c: &DeltaMlaCfg) -> u64 {
    (PAGE_TOKENS * (c.latent + c.n_rot) * 2) as u64
}

/// KV bytes per page of a sequence, and of its largest buffer.
pub(crate) fn kv_page_bytes(g: &GgufFile) -> Result<(u64, u64), EngineError> {
    let c = DeltaMlaCfg::from_gguf(g)?;
    Ok((c.n_mla() as u64 * kv_page(&c), kv_page(&c)))
}

/// Where a layer's experts are.
#[derive(Clone, Copy, PartialEq)]
enum Tier {
    Vram,
    Host,
    File,
}

struct Placement {
    tiers: Vec<Tier>,
    slots: usize,
    stage: u64,
}

/// VRAM first, then host memory, the rest stays in the file; `stage` is the largest expert tensor. The host layers get
/// at least `slot_target` cached experts each, which decoding profits from more than from another layer in VRAM.
fn place(bytes: &[u64], n_expert: usize, n_used: usize, stage: u64, mut vram: u64, mut host: u64, slot_target: usize) -> Placement {
    let mut tiers = vec![Tier::File; bytes.len()];
    if bytes.iter().sum::<u64>() > vram {
        vram = vram.saturating_sub(stage);
    }
    for (tier, room) in [(Tier::Vram, &mut vram), (Tier::Host, &mut host)] {
        for (t, b) in tiers.iter_mut().zip(bytes) {
            if *t == Tier::File && b <= room {
                *t = tier;
                *room -= b;
            }
        }
    }
    let per_expert = bytes.iter().max().copied().unwrap_or(0) / n_expert.max(1) as u64;
    let slots = |tiers: &[Tier], vram: u64| {
        let n = tiers.iter().filter(|t| **t == Tier::Host).count() as u64;
        vram.checked_div(n * per_expert)
            .map_or(0, |s| s.min(n_expert.min(MAX_SLOTS) as u64) as usize)
    };
    while tiers.contains(&Tier::Host) && slots(&tiers, vram) < slot_target {
        let Some(i) = tiers.iter().rposition(|t| *t == Tier::Vram).filter(|i| bytes[*i] <= host) else {
            break;
        };
        tiers[i] = Tier::Host;
        vram += bytes[i];
        host -= bytes[i];
    }
    let n = slots(&tiers, vram);
    Placement {
        stage: if tiers.iter().all(|t| *t == Tier::Vram) { 0 } else { stage },
        slots: if n >= n_used { n } else { 0 },
        tiers,
    }
}

impl DeltaMlaVkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = DeltaMlaCfg::from_gguf(&g)?;
        let c = &cfg;
        if (c.latent, c.n_rot, c.nope(), c.value_dim) != (512, 64, 128, 128)
            || c.d_state != 128
            || !c.v_dim.is_multiple_of(32)
            || c.d_conv > 9
            || c.n_expert > 512
            || c.n_used > MAX_IDS
        {
            return Err(EngineError::Unsupported(format!(
                "{}: layer sizes beyond the Vulkan kernels (latent {}+{}, keys {}, values {}, state {}x{}, {} experts)",
                c.arch, c.latent, c.n_rot, c.key_dim, c.value_dim, c.v_dim, c.d_state, c.n_expert
            )));
        }
        let ctx = VkContext::new().map_err(be)?;
        let max_ctx = max_ctx.min(c.n_ctx).max(1);
        let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok());
        let pb = env("OCAK_DELTA_MLA_PB").unwrap_or(1024).clamp(16, 2048).min(max_ctx.max(16));
        let decode_split = env("OCAK_DELTA_MLA_SPLIT").unwrap_or(4);
        let ne = c.n_embd;

        let weight = |t: &TensorInfo| upload_weight(&ctx, &g, t, false);
        let floats = |v: &[f32]| upload_f32(&ctx, v);
        let mk = |n: usize| ctx.create_device_buffer((n.max(16) * 4) as u64).map_err(be);
        let norm = |n: &Norm| VkNorm::load(&ctx, n);
        let glu = |t: &[TensorInfo; 3]| load_glu(&ctx, &g, t);

        // The table is only read a row at a time.
        let embd_t = c.mat(&g, "token_embd.weight", ne, c.n_vocab)?;
        let output = g
            .tensor("output.weight")
            .is_some()
            .then(|| weight(&c.mat(&g, "output.weight", ne, c.n_vocab)?))
            .transpose()?;
        let embd = upload_weight(&ctx, &g, &embd_t, output.is_some() && embd_t.n_bytes > 64 << 20)?;
        let output_norm = norm(&c.norm(&g, "output_norm", ne)?)?;

        let n_mla = c.n_mla();
        let seq = SeqStore::new(
            Arc::clone(&ctx),
            SeqShape {
                n_rec: c.n_layer() - n_mla,
                conv_bytes: ((c.d_conv - 1) * c.conv_channels() * 4) as u64,
                state_bytes: (c.state_len() * 4) as u64,
                kv_page_bytes: vec![kv_page(c); n_mla],
                kv_rings: Vec::new(),
                first_cap: SLOT_CAP0,
                max_ctx,
            },
        )?;

        let row = |n: usize| mk(pb * n);
        let (nh, kd, vd) = (c.n_head, c.kd(), c.vd());
        let od = nh * c.value_dim;
        let (ff, used) = (c.n_ff_exp, c.n_used);
        let absorbed = pb.min(UNABSORBED_ROWS as usize) * nh * c.latent;
        let unabsorbed = ctx.has_mla_mha_prefill() && pb >= UNABSORBED_ROWS as usize;
        let per_head = if unabsorbed { KEY_RANGE * od } else { 0 };
        // Without the unabsorbed kernels every batch is absorbed.
        let lat_len = if unabsorbed { absorbed.max(per_head) } else { pb * nh * c.latent };
        let head_ids = mk(nh)?;
        ctx.upload(&head_ids, 0, bytemuck::cast_slice(&(0..nh as u32).collect::<Vec<_>>()))
            .map_err(be)?;
        let fused = c.vector_decay.is_none();
        let b = Scratch {
            x: row(ne)?,
            cur: row(ne)?,
            upd: row(ne)?,
            streams: match c.streams {
                Some(_) => Some((row(4 * ne)?, row(20)?)),
                None => None,
            },
            raw: if fused {
                [row(c.conv_channels())?, mk(1)?, mk(1)?]
            } else {
                [row(kd)?, row(kd)?, row(vd)?]
            },
            qkv: row(c.conv_channels())?,
            low: row(c.vector_decay.and_then(|v| v.rank).unwrap_or(1))?,
            alpha: row(if fused { c.hv } else { kd })?,
            beta: row(c.hv)?,
            rda: row(c.hv)?,
            y: row(vd)?,
            gate: row(vd.max(od))?,
            q_a: row(c.q_rank)?,
            q_full: row(nh * c.key_dim)?,
            kv_raw: row(c.latent + c.n_rot)?,
            q_lat: mk(lat_len)?,
            lat: mk(lat_len)?,
            keys: mk(if unabsorbed { KEY_RANGE * c.latent } else { 1 })?,
            ml: row(2 * nh)?,
            val: row(od)?,
            rows: (0..SLOT_ROWS)
                .map(|_| {
                    Ok(RowScratch {
                        q: mk(nh * c.key_dim)?,
                        kv: mk(c.latent + c.n_rot)?,
                        q_lat: mk(nh * c.latent)?,
                        lat: mk(nh * c.latent)?,
                    })
                })
                .collect::<Result<_, EngineError>>()?,
            head_ids,
            g: row((used * ff).max(c.n_ff))?,
            u: row((used * ff).max(c.n_ff))?,
            sg: row(c.n_ff_shexp)?,
            su: row(c.n_ff_shexp)?,
            router: row(c.n_expert)?,
            ids: row(used)?,
            ws: row(used)?,
            list: mk(c.n_expert * (pb + 1))?,
            slot_ids: row(used)?,
            misses: mk(1 + 2 * MAX_IDS)?,
            e_out: row(used * ne)?,
            logits: mk(SLOT_ROWS * c.n_vocab)?,
            argmax: mk(16)?,
        };

        // Layers without a write gate write everything (a gate of zero).
        ctx.upload(&b.rda, 0, &vec![0u8; pb * c.hv * 4]).map_err(be)?;

        // Everything but the experts, then their placement in what is left.
        let mut mtp = MtpHead::load(&ctx, &g, c, &seq.work);
        let (mut layers, mut experts) = (Vec::new(), Vec::new());
        let (mut n_delta, mut n_mla) = (0, 0);
        for il in 0..c.n_layer() {
            let l: Layer = c.layer(&g, il)?;
            let post = |n: &Option<Norm>| n.as_ref().map(&norm).transpose();
            let mixer = match &l.mixer {
                Mixer::Delta(d) => {
                    n_delta += 1;
                    VkMixer::Delta(Box::new(Self::load_delta(&ctx, &g, d, c.delta_scale)?), n_delta - 1)
                }
                Mixer::Mla(m) => {
                    n_mla += 1;
                    VkMixer::Mla(Box::new(VkMla::load(&ctx, &g, m, unabsorbed)?), n_mla - 1)
                }
            };
            let routers = match &l.routers {
                Some([a, f]) => Some([(floats(&a.0)?, floats(&a.1)?), (floats(&f.0)?, floats(&f.1)?)]),
                None => None,
            };
            let ffn = match &l.ffn {
                Ffn::Dense(t) => VkFfn::Dense(glu(t)?),
                Ffn::Moe(m) => {
                    experts.push((il, m.experts.clone()));
                    VkFfn::Moe(Box::new(VkMoe {
                        router: weight(&m.router)?,
                        bias: floats(&m.bias)?,
                        experts: Experts::File(m.experts.clone()),
                        shared: m.shared.as_ref().map(&glu).transpose()?,
                    }))
                }
            };
            layers.push(VkLayer {
                norms: [norm(&l.norms[0])?, norm(&l.norms[1])?],
                post: [post(&l.post[0])?, post(&l.post[1])?],
                routers,
                mixer,
                ffn,
            });
        }

        // amdgpu's figures on an AMD GPU, else the driver's memory budget (the heap size when it has none).
        // On UMA (APU / integrated GPU), budget unified RAM once as `free_vram` and set `free_host = 0` so experts
        // aren't double-counted or cached RAM->RAM.
        let uma = crate::gpu_mem::is_uma(&ctx);
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let free_vram = match &tel {
            Some(t) if t.is_apu() => t.effective_free_bytes(),
            Some(t) => t.vram_total_bytes.saturating_sub(t.vram_used_bytes),
            None => crate::gpu_mem::free_vram(&ctx).unwrap_or(ctx.vram_bytes()),
        };
        let free_host = if uma { 0 } else { crate::gpu_mem::free_host_visible(&ctx) };
        let reserve = (env("OCAK_VRAM_RESERVE_MB").unwrap_or(768) as u64) << 20;
        let bytes: Vec<u64> = experts.iter().map(|(_, t)| t.iter().map(|t| t.n_bytes).sum()).collect();
        let largest = experts.iter().flat_map(|(_, t)| t.iter().map(|t| t.n_bytes)).max().unwrap_or(0);
        let raon = c.streams.is_some();
        let p = place(
            &bytes,
            c.n_expert,
            used,
            largest,
            free_vram.saturating_sub(reserve),
            free_host.saturating_sub(crate::gpu_mem::host_reserve(1536)),
            // GigaChat on an RX 6700 XT, against 24: decoding 5-8 % faster (a verify looks up 24 experts at once), long prompts
            // 3-4 % slower. Raon was not measured.
            env("OCAK_DELTA_MLA_CACHE_SLOTS")
                .unwrap_or(if raon { 24 } else { 48 })
                .min(c.n_expert)
                .min(MAX_SLOTS),
        );
        let stage = if p.stage > 0 {
            ctx.create_device_buffer(p.stage).ok()
        } else {
            None
        };
        for ((il, t), tier) in experts.iter().zip(&p.tiers) {
            if *tier == Tier::File {
                continue;
            }
            let host = *tier == Tier::Host;
            let mut in_host = false;
            let mut slices = [0u64; 3];
            let mut load = |i: usize| -> Result<WeightBuf, EngineError> {
                let (w, slice, h) = upload_experts(&ctx, &g, &t[i], host)?;
                slices[i] = slice;
                in_host |= h;
                Ok(w)
            };
            let w = [load(0)?, load(1)?, load(2)?];
            let cache = if in_host && p.slots > 0 {
                ExpertCache::new(&ctx, &slices, c.n_expert, p.slots)
            } else {
                None
            };
            if let VkFfn::Moe(m) = &mut layers[*il].ffn {
                m.experts = Experts::Gpu { w, slices, in_host, cache };
            }
        }
        // Where the routed experts of all verified rows would not fit in the cache, they are read over PCIe: fewer drafts.
        let cached = if p.tiers.contains(&Tier::Host) && p.slots > 0 {
            p.slots
        } else {
            usize::MAX
        };
        if mtp.as_mut().is_some_and(|m| m.limit_rows(cached.min(MAX_IDS) / used) == 0) {
            mtp = None;
        }
        let count = |t: Tier| p.tiers.iter().filter(|x| **x == t).count();
        eprintln!(
            "ocak: {} vk: {} layers ({n_delta} delta, {n_mla} MLA; experts: {} VRAM + {} host [{} cached per layer] + {} file), max_ctx={max_ctx}, pb={pb}",
            c.arch,
            c.n_layer(),
            count(Tier::Vram),
            count(Tier::Host),
            p.slots,
            count(Tier::File),
        );
        let apu = ctx.is_amd_apu();
        let mut exec = Self {
            last_logits: vec![0.0; c.n_vocab],
            last_hidden: vec![0.0; ne],
            pacer: SubmitPacer::for_device(8, apu),
            attn_pacer: SubmitPacer::for_device(1, apu),
            g,
            ctx: Arc::clone(&ctx),
            cfg,
            max_ctx,
            pb,
            decode_split,
            embd,
            output,
            output_norm,
            layers,
            seq,
            rows: Vec::new(),
            b,
            stage,
            mtp,
        };
        exec.reset_recurrent()?;
        Ok(exec)
    }

    fn load_delta(ctx: &Arc<VkContext>, g: &GgufFile, d: &Delta, scale: f32) -> Result<VkDelta, EngineError> {
        let weight = |t: &TensorInfo| upload_weight(ctx, g, t, false);
        let norm: Vec<f32> = d.norm.iter().map(|w| w * scale).collect();
        Ok(VkDelta {
            qkv: d.qkv.iter().map(weight).collect::<Result<_, _>>()?,
            conv: upload_f32(ctx, &d.conv)?,
            alpha: d.alpha.iter().map(weight).collect::<Result<_, _>>()?,
            beta: weight(&d.beta)?,
            rda: d.rda.as_ref().map(weight).transpose()?,
            a: upload_f32(ctx, &d.a)?,
            dt: upload_f32(ctx, &d.dt)?,
            gate: weight(&d.gate)?,
            norm: upload_f32(ctx, &norm)?,
            out: weight(&d.out)?,
        })
    }

    fn begin(&self) -> Result<Recorder<'_>, EngineError> {
        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        Ok(rec)
    }

    fn proj(rec: &mut Recorder<'_>, w: &WeightBuf, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m);
        } else {
            rec.qmm(w.ty, &w.buf, 0, x, 0, y, 0, w.k, w.m, bt);
        }
    }

    /// `out = act(gate, up)`, `n` values.
    fn act(&self, rec: &mut Recorder<'_>, g: &Buffer, u: &Buffer, out: &Buffer, n: u32) {
        let (a, lin) = self.cfg.act.bounds();
        rec.glu_limited(g, u, out, n, a, lin);
    }

    /// Rows `row0 ..` of `x` normed into `out`, or added to it.
    fn norm(&self, rec: &mut Recorder<'_>, n: &VkNorm, x: &Buffer, out: &Buffer, row0: u32, bt: u32, add: bool) {
        let (ne, eps) = (self.cfg.n_embd as u32, self.cfg.eps);
        match &n.gate {
            Some((up, down)) => rec.gated_norm(x, [&n.w, up, down], out, (ne, ne, ne), row0, add, eps, 1.0, bt),
            None => {
                debug_assert!(!add);
                rec.rms_norm_batch(x, row0 as u64 * ne as u64, &n.w, 0, out, 0, ne, eps, bt);
            }
        }
    }

    /// The first `n` of `stride` values per row of an MLA latent, normed in place or into `out`.
    fn latent_norm(&self, rec: &mut Recorder<'_>, w: &VkNorm, x: &Buffer, (n, stride): (usize, usize), mul: f32, bt: u32) {
        let (n, stride, eps) = (n as u32, stride as u32, self.cfg.latent_eps);
        match &w.gate {
            Some((up, down)) => rec.gated_norm(x, [&w.w, up, down], x, (n, stride, stride), 0, false, eps, mul, bt),
            None => {
                debug_assert_eq!(mul, 1.0);
                rec.rms_norm_batch_strided(x, 0, &w.w, 0, x, 0, n, stride, eps, bt);
            }
        }
    }

    /// `snaps`: keeps the state after every row but the last there.
    fn record_delta(&self, rec: &mut Recorder<'_>, w: &VkDelta, idx: usize, seqs: &[(&SeqSet, u32)], snaps: Option<&[SeqSet]>, bt: u32) {
        let (c, b) = (&self.cfg, &self.b);
        for (w, y) in w.qkv.iter().zip(&b.raw) {
            Self::proj(rec, w, &b.cur, y, bt);
        }
        Self::proj(rec, &w.alpha[0], &b.cur, if w.alpha.len() > 1 { &b.low } else { &b.alpha }, bt);
        Self::proj(rec, &w.beta, &b.cur, &b.beta, bt);
        Self::proj(rec, &w.gate, &b.cur, &b.gate, bt);
        if let Some(r) = &w.rda {
            Self::proj(rec, r, &b.cur, &b.rda, bt);
        }
        rec.barrier();
        if let Some(w) = w.alpha.get(1) {
            Self::proj(rec, w, &b.low, &b.alpha, bt);
        }
        // (sequence, first row, rows)
        let parts: Vec<_> = if snaps.is_some() {
            (0..bt).map(|t| (&self.seq.work, t, 1)).collect()
        } else if seqs.is_empty() {
            vec![(&self.seq.work, 0, bt)]
        } else {
            seqs.iter().enumerate().map(|(t, (s, _))| (*s, t as u32, 1)).collect()
        };
        // The rows of a verify share a sequence: one after the other, with a copy of the state in between.
        let keep = |rec: &mut Recorder<'_>, row: u32, of: &dyn Fn(&SeqSet) -> &Buffer| {
            if let Some(to) = snaps.and_then(|s| s.get(row as usize)).filter(|_| row + 1 < bt) {
                rec.barrier();
                rec.copy_buf_region(of(&self.seq.work), 0, of(to), 0, of(to).size());
            }
            if snaps.is_some() {
                rec.barrier();
            }
        };
        let all = c.conv_channels() as u32;
        for &(s, row0, n) in &parts {
            let mut ch0 = 0;
            for (w1, x) in w.qkv.iter().zip(&b.raw) {
                let sec = (ch0, w1.m, all);
                rec.ssm_conv_silu_section(x, &w.conv, &s.conv[idx], &b.qkv, sec, c.d_conv as u32, row0, n);
                ch0 += w1.m;
            }
            keep(rec, row0, &|s| &s.conv[idx]);
        }
        rec.barrier();
        let (hv, d, v_dim) = (c.hv as u32, c.d_state as u32, c.v_dim as u32);
        for &(s, row0, n) in &parts {
            let bufs = [&b.qkv, &b.alpha, &b.beta, &w.dt, &w.a, &s.state[idx], &b.y];
            match c.vector_decay {
                Some(v) => {
                    let [q, a, be, dt, sa, st, y] = bufs;
                    rec.gdp_step_vector_decay([q, a, be, dt, sa, st, y, &b.rda], [hv, d, v_dim], 1e-6, v.lower, row0, n);
                }
                None => rec.gdp_step_shared_keys(bufs, [hv, c.hk as u32, d, v_dim, 1], 1e-6, row0, n),
            }
            keep(rec, row0, &|s| &s.state[idx]);
        }
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.y, &w.norm, &b.gate, &b.y, hv, v_dim, c.eps, bt);
        rec.barrier();
        Self::proj(rec, &w.out, &b.y, &b.upd, bt);
    }

    /// A matrix per head: rows `[bt][heads][stride]`, of which the first `w.k` are read, to `[bt][heads][m]`.
    fn per_head(&self, rec: &mut Recorder<'_>, w: &WeightBuf, m: usize, (x, stride): (&Buffer, usize), y: &Buffer, bt: u32) {
        let nh = self.cfg.n_head as u32;
        let (k, m, slice, stride) = (w.k, m as u32, w.buf.size() / nh as u64, stride as u32);
        let grouped = bt >= GROUPED_ROWS && rec.qmm_grouped(w.ty, &w.buf, 0, slice, x, 0, stride, 1, bt * nh, y, 0, k, m, nh, None, bt);
        if !grouped {
            for t in 0..bt as u64 {
                self.per_head_row(rec, w, m, (x, t * (nh * stride) as u64, stride), (y, t * (nh * m) as u64));
            }
        }
    }

    fn per_head_row(
        &self,
        rec: &mut Recorder<'_>,
        w: &WeightBuf,
        m: u32,
        (x, x_off, stride): (&Buffer, u64, u32),
        (y, y_off): (&Buffer, u64),
    ) {
        let nh = self.cfg.n_head as u32;
        let slice = w.buf.size() / nh as u64;
        // The integer kernel takes at most 32 matrices at once.
        for h in (0..nh).step_by(32) {
            let n = (nh - h).min(32);
            let (xo, yo) = (x_off + (h * stride) as u64, y_off + (h * m) as u64);
            rec.qmv_id_batch(w.ty, &w.buf, &self.b.head_ids, h, n, x, xo, stride, y, yo, w.k, m, slice);
        }
    }

    /// Rotates `n` rows of queries and stores their latents and rotary keys, for the positions from `pos`.
    fn rope(&self, rec: &mut Recorder<'_>, q: &Buffer, kv_raw: &Buffer, kv: &Buffer, pos: u32, n: u32) {
        let (c, y) = (&self.cfg, &self.cfg.yarn);
        let (nh, key, nope, rot, lat) = (c.n_head as u32, c.key_dim as u32, c.nope() as u32, c.n_rot as u32, c.latent as u32);
        let scale = (c.rope_base, c.kernel_rope_factor());
        rec.rope_yarn_mla_batch(
            q,
            kv_raw,
            kv,
            nh,
            key,
            nope,
            rot,
            lat,
            pos,
            0,
            scale.0,
            scale.1,
            y.low,
            y.high,
            y.rope_mscale,
            n,
        );
    }

    /// Rows of `seqs`, or else `bt` rows of `work` from `pos0`.
    #[allow(clippy::too_many_arguments)]
    fn record_mla(&self, rec: &mut Recorder<'_>, w: &VkMla, idx: usize, seqs: &[(&SeqSet, u32)], work: &SeqSet, pos0: u32, bt: u32) {
        let (c, b) = (&self.cfg, &self.b);
        let (nh, key, nope, rot, lat) = (c.n_head as u32, c.key_dim as u32, c.nope() as u32, c.n_rot as u32, c.latent as u32);
        let kq = c.yarn.kq_scale;
        let width = c.latent + c.n_rot;
        // The attention kernel splits the keys by the number of rows, which changes the rounding. The rows of a verify must
        // come out as they would one at a time.
        let each: Vec<_>;
        let seqs = if seqs.is_empty() && (2..=SLOT_ROWS as u32).contains(&bt) {
            each = (0..bt).map(|t| (work, pos0 + t)).collect();
            &each[..]
        } else {
            seqs
        };
        Self::proj(rec, &w.q_a, &b.cur, &b.q_a, bt);
        Self::proj(rec, &w.kv_a, &b.cur, &b.kv_raw, bt);
        Self::proj(rec, &w.gate, &b.cur, &b.gate, bt);
        rec.barrier();
        self.latent_norm(rec, &w.q_norm, &b.q_a, (c.q_rank, c.q_rank), c.latent_scale.0, bt);
        self.latent_norm(rec, &w.kv_norm, &b.kv_raw, (c.latent, width), c.latent_scale.1, bt);
        rec.barrier();
        Self::proj(rec, &w.q_b, &b.q_a, &b.q_full, bt);
        rec.barrier();
        let attend = |rec: &mut Recorder<'_>, q_lat: &Buffer, q: &Buffer, kv: &Buffer, out: &Buffer, pos: u32, n: u32| {
            rec.mla_attn_batch(q_lat, q, kv, out, nh, key, nope, rot, lat, pos, 0, kq, n);
        };
        if seqs.is_empty() {
            let kv = &work.kv[idx];
            self.rope(rec, &b.q_full, &b.kv_raw, kv, pos0, bt);
            rec.barrier();
            match &w.k_t {
                Some(k_t) if bt >= UNABSORBED_ROWS => {
                    let n_keys = pos0 + bt;
                    let mut lo = 0;
                    while lo < n_keys {
                        let n = (KEY_RANGE as u32).min(n_keys - lo);
                        rec.mla_unpack_latent(kv, 0, lo, n, &b.keys);
                        rec.barrier();
                        Self::proj(rec, k_t, &b.keys, &b.q_lat, n);
                        Self::proj(rec, &w.v_b, &b.keys, &b.lat, n);
                        rec.barrier();
                        let (first, last) = (lo == 0, lo + n >= n_keys);
                        rec.mla_mha_prefill(
                            &b.q_full, kv, &b.q_lat, &b.lat, &b.val, &b.ml, nh, 0, pos0, bt, lo, n, first, last, kq,
                        );
                        rec.barrier();
                        lo += n;
                    }
                }
                _ => {
                    self.per_head(rec, &w.k_b, c.latent, (&b.q_full, c.key_dim), &b.q_lat, bt);
                    rec.barrier();
                    attend(rec, &b.q_lat, &b.q_full, kv, &b.lat, pos0, bt);
                    rec.barrier();
                    self.per_head(rec, &w.v_b, c.value_dim, (&b.lat, c.latent), &b.val, bt);
                    rec.barrier();
                }
            }
        } else {
            // Every row has a cache and a position of its own.
            let rows = || seqs.iter().zip(&b.rows).enumerate();
            for (t, (_, r)) in rows() {
                let t = t as u64;
                rec.copy_buf_region(&b.q_full, t * r.q.size(), &r.q, 0, r.q.size());
                rec.copy_buf_region(&b.kv_raw, t * width as u64 * 4, &r.kv, 0, width as u64 * 4);
            }
            rec.barrier();
            for (_, ((s, pos), r)) in rows() {
                self.rope(rec, &r.q, &r.kv, &s.kv[idx], *pos, 1);
            }
            rec.barrier();
            for (_, (_, r)) in rows() {
                self.per_head_row(rec, &w.k_b, lat, (&r.q, 0, key), (&r.q_lat, 0));
            }
            rec.barrier();
            for (_, ((s, pos), r)) in rows() {
                attend(rec, &r.q_lat, &r.q, &s.kv[idx], &r.lat, *pos, 1);
            }
            rec.barrier();
            let vd = c.value_dim as u32;
            for (t, (_, r)) in rows() {
                self.per_head_row(rec, &w.v_b, vd, (&r.lat, 0, lat), (&b.val, t as u64 * (nh * vd) as u64));
            }
            rec.barrier();
        }
        if c.head_gate {
            rec.mul_head_sigmoid_batch(&b.val, &b.gate, nh, c.value_dim as u32, bt);
        } else {
            rec.mul_sigmoid(&b.val, &b.gate, bt * w.gate.m);
        }
        rec.barrier();
        Self::proj(rec, &w.out, &b.val, &b.upd, bt);
    }

    fn record_dense(&self, rec: &mut Recorder<'_>, [g, u, d]: &[WeightBuf; 3], bt: u32) {
        let b = &self.b;
        Self::proj(rec, g, &b.cur, &b.g, bt);
        Self::proj(rec, u, &b.cur, &b.u, bt);
        rec.barrier();
        self.act(rec, &b.g, &b.u, &b.g, bt * g.m);
        rec.barrier();
        Self::proj(rec, d, &b.g, &b.upd, bt);
    }

    /// The routed experts of `b.ids` on `b.cur`, one result per row and expert in `b.e_out`.
    fn record_grouped<'a>(
        &'a self,
        mut rec: Recorder<'a>,
        shapes: [(WType, u32, u32, u64); 3],
        src: Source<'_>,
        bt: u32,
    ) -> Result<Recorder<'a>, EngineError> {
        let (c, b) = (&self.cfg, &self.b);
        let (n_exp, used, ne) = (c.n_expert as u32, c.n_used as u32, c.n_embd as u32);
        rec.moe_group(&b.ids, &b.list, bt * used, n_exp, bt);
        rec.barrier();
        for (i, (ty, k, m, slice)) in shapes.into_iter().enumerate() {
            if i == 2 {
                rec.barrier();
                self.act(&mut rec, &b.g, &b.u, &b.g, bt * used * k);
                rec.barrier();
            }
            let w = match src {
                Source::InPlace(bufs) => bufs[i],
                Source::Copied(bufs, stage) => {
                    rec.barrier();
                    rec.copy_buf_region(bufs[i], 0, stage, 0, slice * n_exp as u64);
                    rec.barrier();
                    stage
                }
                Source::File(files, stage) => {
                    // The GPU must be done with the previous tensor.
                    rec.finish_and_wait().map_err(be)?;
                    self.ctx.upload_async(stage, 0, self.g.tensor_data(&files[i])).map_err(be)?;
                    rec = self.begin()?;
                    stage
                }
            };
            let (x, x_div, x_rows, y) = match i {
                0 => (&b.cur, used, bt, &b.g),
                1 => (&b.cur, used, bt, &b.u),
                _ => (&b.g, 1, bt * used, &b.e_out),
            };
            debug_assert_eq!(k, if i == 2 { c.n_ff_exp as u32 } else { ne });
            let list = Some(&b.list);
            if !rec.qmm_grouped(ty, w, 0, slice, x, 0, k, x_div, x_rows, y, 0, k, m, n_exp, list, bt) {
                return Err(EngineError::Unsupported(format!("{}: experts of width {k}", c.arch)));
            }
        }
        Ok(rec)
    }

    fn record_moe<'a>(&'a self, mut rec: Recorder<'a>, l: &'a VkMoe, bt: u32) -> Result<Recorder<'a>, EngineError> {
        let (c, b) = (&self.cfg, &self.b);
        let (n_exp, used, ne, ff) = (c.n_expert as u32, c.n_used as u32, c.n_embd as u32, c.n_ff_exp as u32);
        Self::proj(&mut rec, &l.router, &b.cur, &b.router, bt);
        if let Some([g, u, _]) = &l.shared {
            Self::proj(&mut rec, g, &b.cur, &b.sg, bt);
            Self::proj(&mut rec, u, &b.cur, &b.su, bt);
        }
        rec.barrier();
        match c.groups {
            Some((n, g_used)) => {
                let groups = (n as u32, g_used as u32);
                rec.moe_topk_groups_batch(&b.router, &l.bias, &b.ids, &b.ws, n_exp, used, groups, c.exp_scale, bt);
            }
            None => rec.moe_topk_batch_mode(&b.router, &l.bias, &b.ids, &b.ws, n_exp, used, 1, true, c.exp_scale, bt),
        }
        if let Some([g, ..]) = &l.shared {
            self.act(&mut rec, &b.sg, &b.su, &b.sg, bt * g.m);
        }
        rec.barrier();
        let shared = |rec: &mut Recorder<'_>| {
            if let Some([_, _, d]) = &l.shared {
                Self::proj(rec, d, &b.sg, &b.upd, bt);
            }
        };
        match &l.experts {
            Experts::Gpu { w, slices, in_host, cache } => {
                let shapes = [0, 1, 2].map(|i| (w[i].ty, w[i].k, w[i].m, slices[i]));
                let bufs = [&w[0].buf, &w[1].buf, &w[2].buf];
                if bt >= GROUPED_ROWS {
                    shared(&mut rec);
                    let copy = *in_host && bt >= STAGE_ROWS && copy_experts_first(&self.ctx, bt, 160, &shapes.map(|s| s.0));
                    let src = match self.stage.as_ref().filter(|_| copy) {
                        Some(stage) => Source::Copied(bufs, stage),
                        None => Source::InPlace(bufs),
                    };
                    rec = self.record_grouped(rec, shapes, src, bt)?;
                } else {
                    let ids_per_lookup = cache.as_ref().map_or(0, |c| c.slots.min(MAX_IDS as u32));
                    let (ids, src) = match cache {
                        Some(cc) if bt * used <= ids_per_lookup => {
                            cc.record_with(&mut rec, &b.ids, &b.slot_ids, &b.misses, bt * used, n_exp, &bufs, slices, shared);
                            (&b.slot_ids, [&cc.bufs[0], &cc.bufs[1], &cc.bufs[2]])
                        }
                        _ => {
                            shared(&mut rec);
                            (&b.ids, bufs)
                        }
                    };
                    let run = |rec: &mut Recorder<'_>, i: usize, x: &Buffer, (row, stride): (u32, u32), y: &Buffer| {
                        let (ty, k, m, slice) = shapes[i];
                        for t in 0..bt {
                            let (xo, yo) = ((t * row) as u64, (t * used * m) as u64);
                            rec.qmv_id_batch(ty, src[i], ids, t * used, used, x, xo, stride, y, yo, k, m, slice);
                        }
                    };
                    run(&mut rec, 0, &b.cur, (ne, 0), &b.g);
                    run(&mut rec, 1, &b.cur, (ne, 0), &b.u);
                    rec.barrier();
                    self.act(&mut rec, &b.g, &b.u, &b.g, bt * used * ff);
                    rec.barrier();
                    run(&mut rec, 2, &b.g, (used * ff, ff), &b.e_out);
                }
            }
            Experts::File(t) => {
                shared(&mut rec);
                match &self.stage {
                    Some(stage) if bt >= STAGE_ROWS => {
                        let mut shapes = [(WType::F32, 0, 0, 0); 3];
                        for (s, t) in shapes.iter_mut().zip(t) {
                            let ty = WType::from_ggml(t.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
                            *s = (ty, t.ne[0] as u32, t.ne[1] as u32, t.n_bytes / n_exp as u64);
                        }
                        rec = self.record_grouped(rec, shapes, Source::File(t, stage), bt)?;
                    }
                    _ => {
                        rec.barrier();
                        let n = (bt * used) as usize;
                        let (mut ids, mut ws, mut x) = (vec![0u32; n], vec![0f32; n], vec![0f32; (bt * ne) as usize]);
                        rec.finish_and_read(&mut [
                            (&b.ids, 0, bytemuck::cast_slice_mut(&mut ids)),
                            (&b.ws, 0, bytemuck::cast_slice_mut(&mut ws)),
                            (&b.cur, 0, bytemuck::cast_slice_mut(&mut x)),
                        ])
                        .map_err(be)?;
                        let y = cpu_experts(&self.g, t, c.act, &ids, &ws, &x, bt as usize);
                        self.ctx.upload(&b.e_out, 0, bytemuck::cast_slice(&y)).map_err(be)?;
                        rec = self.begin()?;
                        if l.shared.is_some() {
                            rec.add(&b.upd, 0, &b.e_out, 0, bt * ne);
                        } else {
                            rec.copy(&b.e_out, 0, &b.upd, 0, bt * ne);
                        }
                        return Ok(rec);
                    }
                }
            }
        }
        rec.barrier();
        rec.add_scaled_id_tokens(&b.upd, 0, &b.e_out, 0, &b.ws, ne, 0, used, l.shared.is_none(), bt);
        Ok(rec)
    }

    /// Runs `tokens`; what is wanted of the last row only goes to `last_logits` and `last_hidden`.
    fn run_chunk(&mut self, tokens: &[u32], pos0: usize, want: Want) -> Result<Results, EngineError> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut keep = 0;
        if self.rows.is_empty() {
            let end = pos0 + tokens.len();
            if end > self.max_ctx {
                return Err(EngineError::Context(format!("pos {} >= max_ctx {}", end - 1, self.max_ctx)));
            }
            self.seq.ensure_cap(end)?;
            if self.mtp.is_some() && (want.logits || want.hidden || want.argmax || want.draft) {
                keep = tokens.len().min(mtp::KEPT_ROWS);
            }
        }
        let mut last = (std::mem::take(&mut self.last_logits), std::mem::take(&mut self.last_hidden));
        let r = self.run_rows(tokens, pos0, want, keep, (&mut last.0, &mut last.1));
        (self.last_logits, self.last_hidden) = last;
        if let Some(m) = self.mtp.as_mut().filter(|_| self.rows.is_empty()) {
            let skip = tokens.len() - keep;
            match &r {
                Ok(_) => m.trail.record(pos0 + skip, &tokens[skip..]),
                Err(_) => m.trail.clear(),
            }
        }
        r
    }

    /// `keep`: how many of the last rows the draft head may need.
    fn run_rows(
        &self,
        tokens: &[u32],
        pos0: usize,
        want: Want,
        keep: usize,
        (last_logits, last_hidden): (&mut [f32], &mut [f32]),
    ) -> Result<Results, EngineError> {
        let bt = tokens.len() as u32;
        let (c, b) = (&self.cfg, &self.b);
        let ne = c.n_embd as u32;
        let rows = tokens.len();
        let seqs = self.seq.of_rows(&self.rows);
        let want_out = want.logits || want.hidden || want.argmax || keep > 0;
        let snaps = self.mtp.as_ref().filter(|_| want.all_rows && seqs.is_empty()).map(|m| &m.snaps[..]);
        let mut rec = self.begin()?;
        rec.embed_batch(self.embd.ty, &self.embd.buf, tokens, &b.x, 0, ne);
        rec.barrier();
        let n_layer = self.layers.len();
        let mut paced = 0usize;
        let mut started = false;
        for (il, l) in self.layers.iter().enumerate() {
            for part in 0..2 {
                if part == 1 && il + 1 == n_layer && !want_out {
                    break;
                }
                if let (Some((s, coef)), Some(r), Some((eps, magnitude))) = (&b.streams, &l.routers, c.streams) {
                    let flags = ROUTE | if started { MERGE } else { START };
                    let router = Some((&r[part].0, &r[part].1));
                    rec.helmert_streams(s, &b.x, &b.upd, coef, router, ne, flags, eps, magnitude, bt);
                    rec.barrier();
                    started = true;
                }
                self.norm(&mut rec, &l.norms[part], &b.x, &b.cur, 0, bt, false);
                rec.barrier();
                match (&l.mixer, &l.ffn) {
                    (VkMixer::Delta(w, idx), _) if part == 0 => self.record_delta(&mut rec, w, *idx, &seqs, snaps, bt),
                    (VkMixer::Mla(w, idx), _) if part == 0 => {
                        self.record_mla(&mut rec, w, *idx, &seqs, &self.seq.work, pos0 as u32, bt);
                    }
                    (_, VkFfn::Dense(w)) => self.record_dense(&mut rec, w, bt),
                    (_, VkFfn::Moe(m)) => rec = self.record_moe(rec, m, bt)?,
                }
                rec.barrier();
                if b.streams.is_none() {
                    match &l.post[part] {
                        Some(n) => self.norm(&mut rec, n, &b.upd, &b.x, 0, bt, true),
                        None => rec.add(&b.x, 0, &b.upd, 0, bt * ne),
                    }
                    rec.barrier();
                }
            }
            if il + 1 == n_layer {
                break;
            }
            if rows >= MIN_ROWS {
                // Only the MLA layers get slower with depth: each is a submission of its own, with its own pacer.
                let is_attn = |i: usize| !c.delta[i];
                paced += 1;
                let (pacer, keys) = if is_attn(il) {
                    (&self.attn_pacer, pos0 + rows)
                } else {
                    (&self.pacer, 0)
                };
                if is_attn(il) || is_attn(il + 1) || paced >= pacer.layers(rows, keys) {
                    let t0 = std::time::Instant::now();
                    rec.finish_and_wait().map_err(be)?;
                    pacer.record(paced, rows, keys, t0.elapsed());
                    paced = 0;
                    rec = self.begin()?;
                }
            } else if self.decode_split > 0 && (il + 1).is_multiple_of(self.decode_split) && (il + 1 == self.decode_split || bt > 1) {
                rec.split().map_err(be)?;
            }
        }

        let (row0, n_out) = if want.all_rows { (0, bt) } else { (bt - 1, 1) };
        let n_vocab = c.n_vocab as u32;
        if want_out {
            if let (Some((s, coef)), Some((eps, magnitude))) = (&b.streams, c.streams) {
                rec.helmert_streams(s, &b.x, &b.upd, coef, None, ne, MERGE | MEAN, eps, magnitude, bt);
                rec.barrier();
            }
            self.norm(&mut rec, &self.output_norm, &b.x, &b.cur, row0, n_out, false);
            rec.barrier();
            if let Some(m) = self.mtp.as_ref().filter(|_| keep > 0) {
                let n = keep as u32;
                let mut hidden = &b.cur;
                if n != n_out {
                    self.norm(&mut rec, &self.output_norm, &b.x, &b.upd, bt - n, n, false);
                    rec.barrier();
                    hidden = &b.upd;
                }
                self.norm(&mut rec, &m.hnorm, hidden, &b.upd, 0, n, false);
                rec.barrier();
                m.store_hidden(&mut rec, &b.upd, pos0 + rows - keep, keep);
            }
            if want.logits || want.argmax {
                Self::proj(&mut rec, self.output.as_ref().unwrap_or(&self.embd), &b.cur, &b.logits, n_out);
                rec.barrier();
                if c.logit_cap > 0.0 {
                    rec.softcap(&b.logits, 0, n_out * n_vocab, c.logit_cap);
                    rec.barrier();
                }
            }
            if want.argmax {
                for t in 0..n_out {
                    rec.argmax_at(&b.logits, (t * n_vocab) as u64, &b.argmax, t, n_vocab);
                }
                rec.barrier();
            }
        }
        let mut ids = vec![0u32; if want.argmax { n_out as usize } else { 0 }];
        let mut all = vec![0.0f32; if want.all_rows && want.logits { rows * c.n_vocab } else { 0 }];
        let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::new();
        if want.hidden {
            reads.push((&b.cur, 0, bytemuck::cast_slice_mut(last_hidden)));
        }
        if !all.is_empty() {
            reads.push((&b.logits, 0, bytemuck::cast_slice_mut(&mut all)));
        } else if want.logits {
            reads.push((&b.logits, 0, bytemuck::cast_slice_mut(last_logits)));
        }
        if want.argmax {
            reads.push((&b.argmax, 0, bytemuck::cast_slice_mut(&mut ids)));
        }
        if reads.is_empty() {
            rec.finish_and_wait().map_err(be)?;
        } else {
            rec.finish_and_read(&mut reads).map_err(be)?;
        }
        Ok((ids, all.chunks(c.n_vocab).map(<[f32]>::to_vec).collect()))
    }

    /// The working sequence is another one from now on.
    fn sequence_changed(&mut self) {
        if let Some(m) = &mut self.mtp {
            m.trail.clear();
        }
    }

    fn caches(&self) -> impl Iterator<Item = &ExpertCache> {
        self.layers.iter().filter_map(|l| match &l.ffn {
            VkFfn::Moe(m) => match &m.experts {
                Experts::Gpu { cache, .. } => cache.as_ref(),
                Experts::File(_) => None,
            },
            VkFfn::Dense(_) => None,
        })
    }
}

impl Executor for DeltaMlaVkExec {
    fn name(&self) -> String {
        format!("vulkan ({}, {})", self.cfg.arch, self.ctx.device_name())
    }

    fn expert_cache_totals(&self) -> Option<CacheTotals> {
        let mut t = CacheTotals::default();
        let mut any = false;
        for c in self.caches() {
            c.add_to(&mut t, &self.ctx, self.cfg.n_expert);
            any = true;
        }
        any.then_some(t)
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        self.seq.slot_alloc(id)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.sequence_changed();
        self.seq.slot_swap(id)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.sequence_changed();
        self.seq.slot_swap(id)
    }

    fn slot_state_free(&mut self, id: usize) {
        self.sequence_changed();
        self.seq.slot_free(id);
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if !self.seq.grow_slots(steps)? {
            return Ok(None);
        }
        // Rows whose routed experts would not all fit in the cache read them over PCIe: fewer at once.
        let ids = self
            .caches()
            .map(|c| c.slots.min(MAX_IDS as u32) as usize)
            .min()
            .unwrap_or(usize::MAX);
        let group = (ids / self.cfg.n_used).clamp(1, SLOT_ROWS);
        let mut out = Vec::with_capacity(steps.len());
        for g in steps.chunks(group) {
            self.rows = g.iter().map(RowSeq::of).collect();
            let tokens: Vec<u32> = g.iter().map(|s| s.token).collect();
            let r = self.run_chunk(&tokens, 0, ALL_LOGITS);
            self.rows.clear();
            out.extend(r?.1);
        }
        Ok(Some(out))
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        self.seq.park(id, len)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        self.sequence_changed();
        self.seq.unpark(id)
    }

    fn drop_parked(&mut self, id: usize) {
        self.seq.drop_parked(id);
    }

    fn parked_bytes(&self) -> u64 {
        self.seq.parked_bytes()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.sequence_changed();
        self.seq.reset()
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.run_chunk(&[token], pos, out.into()).map(drop)
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        Ok(self.run_chunk(&[token], pos, ARGMAX)?.0.pop())
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let mut off = 0;
        while off < tokens.len() {
            let end = (off + self.attn_pacer.rows(self.pb, pos0 + off)).min(tokens.len());
            let last = Want { draft: true, ..out.into() };
            self.run_chunk(&tokens[off..end], pos0 + off, if end == tokens.len() { last } else { NOTHING })?;
            off = end;
        }
        Ok(())
    }

    fn self_drafts(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.drafts())
    }

    fn self_draft(&mut self, token: u32, pos: usize, n: usize, _page_table: &[u32]) -> Result<Vec<u32>, EngineError> {
        self.draft(token, pos, n)
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        // Allocated with the head. Without one nothing is rolled back, and the first verify turns drafting off.
        self.mtp
            .as_ref()
            .map_or(want_drafts.min(self.max_verify_drafts()), |m| want_drafts.min(m.drafts()))
    }

    fn forward_verify_argmax(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Option<Verified<u32>>, EngineError> {
        let r = self.verify(tokens, pos0, Want { all_rows: true, ..ARGMAX })?;
        Ok(r.map(|(ids, _)| (ids, vec![Vec::new(); tokens.len()])))
    }

    fn forward_verify_logits(&mut self, tokens: &[u32], pos0: usize, _pt: &[u32]) -> Result<Option<Verified<Vec<f32>>>, EngineError> {
        let r = self.verify(tokens, pos0, ALL_LOGITS)?;
        Ok(r.map(|(_, logits)| (logits, vec![Vec::new(); tokens.len()])))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        self.restore(k)
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.seq.export().map(Some)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.sequence_changed();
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

    #[test]
    fn placement_fills_vram_then_host_then_file() {
        let gb = 1u64 << 30;
        let tiers = |vram: u64, host: u64, slots: usize| {
            let p = place(&[gb; 10], 128, 8, gb / 2, vram, host, slots);
            let n = |t: Tier| p.tiers.iter().filter(|x| **x == t).count();
            (n(Tier::Vram), n(Tier::Host), n(Tier::File), p.slots, p.stage)
        };
        assert_eq!(tiers(20 * gb, 20 * gb, 24), (10, 0, 0, 0, 0));
        // 5.5 GB after the stage: 5 layers, and slots for the other 5 only after giving one up.
        assert_eq!(tiers(6 * gb, 20 * gb, 8), (5, 5, 0, 12, gb / 2));
        assert_eq!(tiers(6 * gb, 20 * gb, 24), (4, 6, 0, 32, gb / 2));
        assert_eq!(tiers(6 * gb, 2 * gb, 0), (5, 2, 3, 32, gb / 2));
        assert_eq!(tiers(0, 0, 24), (0, 0, 10, 0, gb / 2));
        // More experts than the lookup takes are never cached.
        assert_eq!(place(&[gb; 10], 192, 8, gb / 2, 9 * gb, 20 * gb, 192).slots, MAX_SLOTS);
    }
}
