//! Vulkan executor for `qwen4exp`: hyper-connection mixers, gated DeltaNet / gated attention, router, shared
//! expert, routed experts and the output head all run on the GPU in one submit per token (two when the PLE layer
//! is reached). The routed experts live in VRAM for as many layers as fit, the rest in host-visible GTT memory that
//! the GPU reads over PCIe; layers that fit in neither fall back to the CPU (`Qwen4Exec`, which is also the
//! numerical reference and does the PLE n-gram gather).
use crate::exec::{EngineError, Executor, Out};
use crate::qwen4_exec::{Hc, Mat, Mixer, Qwen4Exec};
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, VkContext, WType};
use std::sync::Arc;

/// Tokens per prefill chunk (batch size of the batched kernels).
const PB: usize = 1024;
const _: () = assert!(PB == 1024, "keep crate::qwen4_vk_batch() in step with PB");

fn be(e: ocak_vk::VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

struct GMat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    row_bytes: u64,
}

impl GMat {
    fn rows_off(&self, rows: u32) -> u64 {
        rows as u64 * self.row_bytes
    }
}

struct GHc {
    norm: Buffer,
    down: GMat,
    up: GMat,
    /// Whether `down` also produces the `hc` inject values (4 extra rows).
    inject: bool,
}

/// Sparse-attention indexer of a full layer on the device, with its caches of raw and pooled keys.
struct GIdx {
    q_proj: GMat,
    k_proj: GMat,
    q_norm: Buffer,
    k_norm: Buffer,
    raw: Buffer,
    pooled: Buffer,
}

enum GMixer {
    Linear {
        qkvz: GMat,
        ba: GMat,
        out: GMat,
        conv_w: Buffer,
        dt_bias: Buffer,
        a: Buffer,
        norm: Buffer,
        conv_state: Buffer,
        ssm_state: Buffer,
    },
    Full {
        q: GMat,
        k: GMat,
        v: GMat,
        o: GMat,
        q_norm: Buffer,
        k_norm: Buffer,
        kv_off: u64,
        idx: Option<GIdx>,
    },
}

/// Routed experts of one layer on the device: stacked `[n_expert]` tensors in VRAM or host-visible GTT.
struct GExp {
    gate: GMat,
    up: GMat,
    down: GMat,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    in_gtt: bool,
    /// VRAM LRU cache of this host-resident layer's experts (decode and short batches).
    cache: Option<crate::expert_cache::ExpertCache>,
}

/// Per-token embedding (PLE) layer on the device: low-rank key/value projections of the n-gram embedding gate the
/// residual streams, plus a dilated depthwise conv over the history of earlier normalized vectors.
struct GPle {
    key: GMat,
    value: GMat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv: Buffer,
}

struct GLayer {
    ple: Option<GPle>,
    exp: Option<GExp>,
    hc_attn: GHc,
    hc_ffn: GHc,
    mixer: GMixer,
    router: GMat,
    gate_sh: GMat,
    up_sh: GMat,
    down_sh: GMat,
    sg: GMat,
}

struct Bufs {
    ple_e: Buffer,
    ple_key: Buffer,
    ple_keyn: Buffer,
    ple_qn: Buffer,
    ple_val: Buffer,
    ple_g: Buffer,
    ple_nrm: Buffer,
    /// The last `(kern - 1) * dil` normalized PLE vectors before the current chunk, oldest first (zero when missing).
    ple_hist: Buffer,
    ple_tmp: Buffer,
    res: Buffer,
    xn: Buffer,
    li: Buffer,
    lo: Buffer,
    inj_a: Buffer,
    inj_f: Buffer,
    gate: Buffer,
    mixed: Buffer,
    block: Buffer,
    moe_up: Buffer,
    qkv_raw: Buffer,
    z: Buffer,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Buffer,
    dn_out: Buffer,
    dn_norm: Buffer,
    q_full: Buffer,
    q: Buffer,
    g: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    router: Buffer,
    sh_g: Buffer,
    sh_u: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    moe_list: Buffer,
    factors: Buffer,
    /// (t, h, w) RoPE triple of each token of the chunk, and of every cache position (for the indexer's block keys).
    rope_pos: Buffer,
    pos3_all: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    idx_k: Buffer,
    idx_q: Buffer,
    idx_score: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    e_gate: Buffer,
    e_up: Buffer,
    e_act: Buffer,
    e_tmp: Buffer,
    logits: Buffer,
    pt: Buffer,
    kv: Buffer,
}

pub struct Qwen4VkExec {
    cpu: Qwen4Exec,
    ctx: Arc<VkContext>,
    layers: Vec<GLayer>,
    head: GHc,
    output: GMat,
    b: Bufs,
    /// VRAM copies of one layer's experts (gate, up, down) for the grouped matmuls over host-resident layers.
    stage: Option<[Buffer; 3]>,
    max_ctx: usize,
    /// Text RoPE offset (positions after images) and, for the chunk being recorded, whether it needs the multimodal
    /// rotary kernel (and otherwise at which position its rotation starts).
    delta: i64,
    /// OCAK_QWEN4_PROF: wall-clock seconds per phase of single-token steps, summed (see `run_inputs`).
    prof: Option<([f64; 8], usize)>,
    /// OCAK_QWEN4_TRACE=file: the routed expert ids of every layer for every decoded token (cache studies).
    trace: Option<(Buffer, std::io::BufWriter<std::fs::File>)>,
    chunk_mrope: bool,
    chunk_rope0: i64,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    ple_layer: Option<usize>,
    /// PLE conv kernel and dilation (1, 1 without PLE).
    ple_conv: (u32, u32),
    n_vocab: usize,
}

/// One input position: its embedding (token or image), the token the PLE hash sees, and its RoPE triple.
struct Inp {
    emb: Vec<f32>,
    hist_tok: u32,
    rope: [i32; 3],
}

fn upload_mat(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    let raw = g.tensor_data(&m.info);
    let buf = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
    ctx.upload(&buf, 0, raw).map_err(be)?;
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

/// Uploads a stacked expert tensor to VRAM (`gtt == false`) or into host-visible GTT memory.
fn upload_experts(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat, gtt: bool) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    let raw = g.tensor_data(&m.info);
    let buf = if gtt {
        ctx.create_gtt_buffer_from_slice(raw).map_err(be)?
    } else {
        let b = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
        ctx.upload(&b, 0, raw).map_err(be)?;
        b
    };
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

fn upload_f32(ctx: &Arc<VkContext>, data: &[f32]) -> Result<Buffer, EngineError> {
    let buf = ctx.create_device_buffer((data.len() * 4).max(16) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(data)).map_err(be)?;
    Ok(buf)
}

fn zeros(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    upload_f32(ctx, &vec![0f32; n.max(4)])
}

fn upload_hc(ctx: &Arc<VkContext>, g: &GgufFile, hc: &Hc) -> Result<GHc, EngineError> {
    let (down, inject) = match (&hc.down_inject, &hc.down) {
        (Some(d), _) => (upload_mat(ctx, g, d)?, true),
        (None, Some(d)) => (upload_mat(ctx, g, d)?, false),
        _ => unreachable!(),
    };
    Ok(GHc {
        norm: upload_f32(ctx, &hc.norm)?,
        down,
        up: upload_mat(ctx, g, &hc.up)?,
        inject,
    })
}

impl Qwen4VkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let ctx = VkContext::new().map_err(be)?;
        let cpu = Qwen4Exec::new(Arc::clone(&g), max_ctx)?;
        let (n, hc, n_head, n_kv, hd, _n_rot) = cpu.dims();
        let (kh, vh, sd, k_conv) = cpu.ssm_dims();
        let (idx_heads, idx_dim, idx_top_k, idx_kpool) = cpu.idx_params();
        let _ = (idx_heads, idx_top_k);
        let (layers_w, output_w, head_w) = cpu.weights();
        let n_pages = max_ctx.div_ceil(16) + 1;
        let row_words = ocak_vk::q8_kv_row_words(n_kv, hd);
        let mut kv_words = 0u64;
        let mut layers = Vec::with_capacity(layers_w.len());
        let mut ple_layer = None;
        // Expert placement: VRAM first (OCAK_QWEN4_VRAM_EXPERTS_MB, default 6500), then host-visible GTT; layers
        // that fit in neither keep their routed experts on the CPU.
        let plan = crate::qwen4_exec::Qwen4Mem::from_gguf(&g, PB);
        let tel = ocak_sysfs::amdgpu::discover_amd_gpu()
            .map(|d| d.telemetry())
            .filter(|t| t.vram_total_bytes > 0);
        let env_mb = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(|v| v << 20);
        let vram_budget = env_mb("OCAK_QWEN4_VRAM_EXPERTS_MB").unwrap_or_else(|| match (&plan, &tel) {
            // Free VRAM minus the dense weights, scratch, one staging layer, the KV/indexer caches for `max_ctx` and a margin.
            (Some(p), Some(t)) => {
                let free = t.vram_total_bytes.saturating_sub(t.vram_used_bytes);
                let ctx = (max_ctx as u64 / 16 + 1) * p.page_bytes;
                free.saturating_sub((768 << 20) + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + ctx)
            }
            _ => 6500 << 20,
        });
        let gtt_budget = env_mb("OCAK_QWEN4_GTT_EXPERTS_MB").unwrap_or_else(|| match &tel {
            Some(t) if t.gtt_total_bytes > 0 => t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes).saturating_sub(512 << 20),
            _ => 14500 << 20,
        });
        // Where each layer's routed experts live. Preferred plan: as many layers as host memory can hold keep their experts
        // there with a VRAM LRU cache each (routing is skewed: a 32-slot cache hit 78% and a 96-slot one 95% on a 300-token
        // story), the rest stay fully resident; the VRAM budget is split between the two. OCAK_EXPERT_CACHE=0 (or too little
        // VRAM for a useful cache) gives the older plan: resident layers first, then uncached host layers, then CPU.
        #[derive(Clone, Copy, PartialEq)]
        enum Place {
            Resident,
            Host(usize),
            Cpu,
        }
        let n_exp_total = cpu.n_expert_used().0;
        let n_l = layers_w.len();
        let lbytes: Vec<u64> = layers_w
            .iter()
            .map(|l| l.ffn.gate_exps.info.n_bytes + l.ffn.up_exps.info.n_bytes + l.ffn.down_exps.info.n_bytes)
            .collect();
        let cache_off = std::env::var("OCAK_EXPERT_CACHE").is_ok_and(|v| v == "0");
        // Host-resident layers: the largest ones that fit the host-visible budget (the smaller rest stays in VRAM).
        let mut by_size: Vec<usize> = (0..n_l).collect();
        by_size.sort_by_key(|&i| std::cmp::Reverse(lbytes[i]));
        let (mut host_set, mut h) = (vec![false; n_l], 0u64);
        for &i in &by_size {
            if h + lbytes[i] <= gtt_budget {
                h += lbytes[i];
                host_set[i] = true;
            }
        }
        let resident_bytes: u64 = (0..n_l).filter(|&i| !host_set[i]).map(|i| lbytes[i]).sum();
        let n_host = host_set.iter().filter(|&&x| x).count();
        let max_expert_bytes = (0..n_l)
            .filter(|&i| host_set[i])
            .map(|i| lbytes[i] / n_exp_total.max(1) as u64)
            .max()
            .unwrap_or(1);
        let cached_plan = {
            let left = vram_budget.saturating_sub(resident_bytes);
            let slots = if n_host > 0 {
                (left / (n_host as u64 * max_expert_bytes.max(1))) as usize
            } else {
                0
            };
            (!cache_off && vram_budget < lbytes.iter().sum::<u64>() && resident_bytes <= vram_budget && slots >= 24).then(|| slots.min(128))
        };
        eprintln!(
            "ocak: qwen4exp expert budgets: VRAM {} MiB, host-visible {} MiB; {n_host} of {n_l} layers fit host memory",
            vram_budget >> 20,
            gtt_budget >> 20
        );
        let mut place = vec![Place::Cpu; n_l];
        match cached_plan {
            Some(slots) => {
                for il in 0..n_l {
                    place[il] = if host_set[il] { Place::Host(slots) } else { Place::Resident };
                }
            }
            None => {
                let (mut v, mut h) = (0u64, 0u64);
                for il in 0..n_l {
                    place[il] = if v + lbytes[il] <= vram_budget {
                        v += lbytes[il];
                        Place::Resident
                    } else if h + lbytes[il] <= gtt_budget {
                        h += lbytes[il];
                        Place::Host(0)
                    } else {
                        Place::Cpu
                    };
                }
            }
        }
        let (mut vram_used, mut gtt_used) = (0u64, 0u64);
        let (mut n_vram, mut n_gtt, mut n_cpu, mut n_cached) = (0usize, 0usize, 0usize, 0usize);
        for (il, l) in layers_w.iter().enumerate() {
            if l.ple.is_some() {
                ple_layer = Some(il);
            }
            let mixer = match &l.mixer {
                Mixer::Linear {
                    qkvz,
                    conv1d,
                    dt_bias,
                    a,
                    beta_alpha,
                    norm,
                    out,
                } => {
                    let conv_ch = 2 * kh * sd + vh * sd;
                    GMixer::Linear {
                        qkvz: upload_mat(&ctx, &g, qkvz)?,
                        ba: upload_mat(&ctx, &g, beta_alpha)?,
                        out: upload_mat(&ctx, &g, out)?,
                        conv_w: upload_f32(&ctx, conv1d)?,
                        dt_bias: upload_f32(&ctx, dt_bias)?,
                        a: upload_f32(&ctx, a)?,
                        norm: upload_f32(&ctx, norm)?,
                        conv_state: zeros(&ctx, conv_ch * (k_conv - 1))?,
                        ssm_state: zeros(&ctx, vh * sd * sd)?,
                    }
                }
                Mixer::Full {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    o,
                    idx,
                } => {
                    let off = kv_words;
                    kv_words += (n_pages * 2 * 16 * row_words) as u64;
                    GMixer::Full {
                        q: upload_mat(&ctx, &g, q)?,
                        k: upload_mat(&ctx, &g, k)?,
                        v: upload_mat(&ctx, &g, v)?,
                        o: upload_mat(&ctx, &g, o)?,
                        q_norm: upload_f32(&ctx, q_norm)?,
                        k_norm: upload_f32(&ctx, k_norm)?,
                        kv_off: off,
                        idx: match idx {
                            Some(w) => Some(GIdx {
                                q_proj: upload_mat(&ctx, &g, &w.q_proj)?,
                                k_proj: upload_mat(&ctx, &g, &w.k_proj)?,
                                q_norm: upload_f32(&ctx, &w.q_norm)?,
                                k_norm: upload_f32(&ctx, &w.k_norm)?,
                                raw: zeros(&ctx, (max_ctx + PB) * idx_dim)?,
                                pooled: zeros(&ctx, (max_ctx / idx_kpool.max(1) + 8) * idx_dim)?,
                            }),
                            None => None,
                        },
                    }
                }
            };
            let f = &l.ffn;
            let sg = {
                let buf = upload_f32(&ctx, &f.gate_sh_inp)?;
                GMat {
                    buf,
                    ty: WType::F32,
                    k: f.gate_sh_inp.len() as u32,
                    m: 1,
                    row_bytes: f.gate_sh_inp.len() as u64 * 4,
                }
            };
            let bytes = f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes;
            let exp = match place[il] {
                Place::Cpu => {
                    n_cpu += 1;
                    None
                }
                pl => {
                    let gtt = pl != Place::Resident;
                    if gtt {
                        gtt_used += bytes;
                        n_gtt += 1;
                    } else {
                        vram_used += bytes;
                        n_vram += 1;
                    }
                    let gate = upload_experts(&ctx, &g, &f.gate_exps, gtt)?;
                    let up = upload_experts(&ctx, &g, &f.up_exps, gtt)?;
                    let down = upload_experts(&ctx, &g, &f.down_exps, gtt)?;
                    let (g_slice, u_slice, d_slice) = (
                        gate.m as u64 * gate.row_bytes,
                        up.m as u64 * up.row_bytes,
                        down.m as u64 * down.row_bytes,
                    );
                    let cache = match pl {
                        Place::Host(slots) if slots > 0 => {
                            let c = crate::expert_cache::ExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots);
                            n_cached += usize::from(c.is_some());
                            c
                        }
                        _ => None,
                    };
                    Some(GExp {
                        g_slice,
                        u_slice,
                        d_slice,
                        gate,
                        up,
                        down,
                        in_gtt: gtt,
                        cache,
                    })
                }
            };
            let ple = match &l.ple {
                Some(p) => Some(GPle {
                    key: upload_mat(&ctx, &g, &p.key)?,
                    value: upload_mat(&ctx, &g, &p.value)?,
                    norm_key: upload_f32(&ctx, &p.norm_key)?,
                    norm_query: upload_f32(&ctx, &p.norm_query)?,
                    norm_conv: upload_f32(&ctx, &p.norm_conv)?,
                    conv: upload_f32(&ctx, &p.conv)?,
                }),
                None => None,
            };
            layers.push(GLayer {
                ple,
                exp,
                hc_attn: upload_hc(&ctx, &g, &l.hc_attn)?,
                hc_ffn: upload_hc(&ctx, &g, &l.hc_ffn)?,
                mixer,
                router: upload_mat(&ctx, &g, &f.router)?,
                gate_sh: upload_mat(&ctx, &g, &f.gate_sh)?,
                up_sh: upload_mat(&ctx, &g, &f.up_sh)?,
                down_sh: upload_mat(&ctx, &g, &f.down_sh)?,
                sg,
            });
        }
        eprintln!(
            "ocak: qwen4exp experts: {n_vram} layers in VRAM ({} MiB), {n_gtt} in host memory ({} MiB, {n_cached} with a VRAM cache of {} experts), {n_cpu} on the CPU",
            vram_used >> 20,
            gtt_used >> 20,
            cached_plan.unwrap_or(0)
        );
        let head = upload_hc(&ctx, &g, head_w)?;
        let output = upload_mat(&ctx, &g, output_w)?;
        let n_vocab = output.m as usize;
        let z = |n: usize| zeros(&ctx, n);
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((n_pages * 4).max(16) as u64).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        let kv = ctx.create_device_buffer((kv_words * 4).max(16)).map_err(be)?;
        let q_dim = n_head * hd;
        let conv_ch = 2 * kh * sd + vh * sd;
        let (n_exp, n_used) = cpu.n_expert_used();
        let p = PB;
        let (ple_kern, ple_dil, ple_dim) = cpu.ple_params().unwrap_or((1, 1, 0));
        let ple_hist_rows = (ple_kern - 1) * ple_dil;
        let b = Bufs {
            res: z(p * hc * n)?,
            xn: z(p * hc * n)?,
            li: z(p * (hc * n).min(512))?,
            ple_e: z(p * ple_dim)?,
            ple_key: z(p * hc * n)?,
            ple_keyn: z(p * hc * n)?,
            ple_qn: z(p * hc * n)?,
            ple_val: z(p * n)?,
            ple_g: z(p * hc * n)?,
            ple_nrm: z(p * hc * n)?,
            ple_hist: z(ple_hist_rows * hc * n)?,
            ple_tmp: z(ple_hist_rows * hc * n)?,
            lo: z(p * 256)?,
            inj_a: z(p * 4)?,
            inj_f: z(p * 4)?,
            gate: z(p * hc * n)?,
            mixed: z(p * n)?,
            block: z(p * n)?,
            moe_up: z(p * n)?,
            qkv_raw: z(p * conv_ch)?,
            z: z(p * vh * sd)?,
            alpha: z(p * vh)?,
            beta: z(p * vh)?,
            qkv_conv: z(p * conv_ch)?,
            dn_out: z(p * vh * sd)?,
            dn_norm: z(p * vh * sd)?,
            q_full: z(p * 2 * q_dim)?,
            q: z(p * q_dim)?,
            g: z(p * q_dim)?,
            k: z(p * n_kv * hd)?,
            v: z(p * n_kv * hd)?,
            attn: z(p * q_dim)?,
            router: z(p * n_exp)?,
            sh_g: z(p * 512)?,
            sh_u: z(p * 512)?,
            sh_mid: z(p * 512)?,
            sh_out: z(p * n)?,
            sg: z(p * 4)?,
            moe_list: z(n_exp * (p + 1))?,
            factors: z(16)?,
            rope_pos: z(p * 3)?,
            pos3_all: z((max_ctx + p) * 3)?,
            cache_ids: z(32)?,
            cache_misses: z(1 + 2 * 32)?,
            idx_k: z(p * idx_dim.max(1))?,
            idx_q: z(p * idx_heads.max(1) * idx_dim.max(1))?,
            idx_score: z(p * (max_ctx / idx_kpool.max(1) + 8))?,
            idx_ids: z(p * (idx_top_k / idx_kpool.max(1)).max(1))?,
            idx_cnt: z(p)?,
            top_ids: z(p * n_used)?,
            top_w: z(p * n_used)?,
            e_gate: z(p * n_used * 512)?,
            e_up: z(p * n_used * 512)?,
            e_act: z(p * n_used * 512)?,
            e_tmp: z(p * n_used * n)?,
            logits: z(n_vocab)?,
            pt: pt_buf,
            kv,
        };
        let stage = if n_gtt > 0 {
            let (e0, mk) = (&layers_w[0].ffn, |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be));
            Some([
                mk(e0.gate_exps.info.n_bytes)?,
                mk(e0.up_exps.info.n_bytes)?,
                mk(e0.down_exps.info.n_bytes)?,
            ])
        } else {
            None
        };
        let trace = match std::env::var("OCAK_QWEN4_TRACE") {
            Ok(path) => Some((
                zeros(&ctx, 64 * 8)?,
                std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| EngineError::Backend(e.to_string()))?),
            )),
            Err(_) => None,
        };
        Ok(Self {
            cpu,
            ctx,
            layers,
            head,
            output,
            b,
            stage,
            max_ctx,
            delta: 0,
            prof: std::env::var_os("OCAK_QWEN4_PROF").map(|_| ([0.0; 8], 0)),
            trace,
            chunk_mrope: false,
            chunk_rope0: 0,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n],
            ple_layer,
            ple_conv: (ple_kern as u32, ple_dil as u32),
            n_vocab,
        })
    }

    /// Matmul of `bt` token rows: matvec for a single token (bit-identical to the decode path), tiled matmul otherwise.
    #[allow(clippy::too_many_arguments)]
    fn mm(rec: &mut ocak_vk::Recorder<'_>, m: &GMat, w_off: u64, rows: u32, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows);
        } else {
            rec.qmm(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows, bt);
        }
    }

    /// Hyper-connection mixer on the GPU for `bt` tokens: `res` -> `mixed` (and the inject values into `inj`).
    fn rec_hc_mix(&self, rec: &mut ocak_vk::Recorder<'_>, hc: &GHc, inj: &Buffer, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        rec.rms_norm_groups_io(&b.res, 0, st * nn, &hc.norm, 0, &b.xn, 0, st * nn, nn, eps, bt, st);
        rec.barrier();
        Self::mm(rec, &hc.down, 0, hc.down.m, &b.xn, &b.li, bt);
        rec.barrier();
        let n_inj = if hc.inject { st } else { 0 };
        rec.hc_lo_batch(&b.li, &b.lo, inj, hc.down.m - n_inj, n_inj, 1.0 / streams as f32, bt);
        rec.barrier();
        Self::mm(rec, &hc.up, 0, hc.up.m, &b.lo, &b.gate, bt);
        rec.barrier();
        rec.hc_gate_mix_batch(&b.xn, &b.gate, &b.mixed, nn, st, bt);
        rec.barrier();
    }

    /// PLE layer on the GPU for `bt` tokens (their embeddings are in `b.ple_e`): updates `res` and the conv history.
    fn rec_ple(&self, rec: &mut ocak_vk::Recorder<'_>, p: &GPle, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_conv(&b.ple_hist, &b.ple_nrm, &p.conv, &b.ple_g, &b.res, ch, kern, dil, bt);
        rec.barrier();
        // New history = last `hl` rows of [history; chunk].
        let rb = ch as u64 * 4;
        if bt >= hl {
            rec.copy_buf_region(&b.ple_nrm, (bt - hl) as u64 * rb, &b.ple_hist, 0, hl as u64 * rb);
        } else {
            let keep = (hl - bt) as u64 * rb;
            rec.copy_buf_region(&b.ple_hist, bt as u64 * rb, &b.ple_tmp, 0, keep);
            rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
            rec.copy_buf_region(&b.ple_nrm, 0, &b.ple_hist, keep, bt as u64 * rb);
        }
        rec.barrier();
    }

    fn rec_linear(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            conv_state,
            ssm_state,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let b = &self.b;
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        Self::mm(rec, ba, 0, vh as u32, &b.mixed, &b.beta, bt);
        Self::mm(rec, ba, ba.rows_off(vh as u32), vh as u32, &b.mixed, &b.alpha, bt);
        rec.barrier();
        rec.ssm_conv_silu_batch(&b.qkv_raw, conv_w, conv_state, &b.qkv_conv, conv_ch, k_conv as u32, bt);
        rec.barrier();
        rec.deltanet_step_batch(
            &b.qkv_conv,
            &b.alpha,
            &b.beta,
            dt_bias,
            a,
            ssm_state,
            &b.dn_out,
            kh as u32,
            vh as u32,
            sd as u32,
            eps,
            bt,
        );
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vh as u32, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    fn rec_full(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, pos0: usize, bt: u32) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            kv_off,
            idx,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        let secs = self.cpu.rope_sections().map(|v| v as u32);
        let rope0 = self.chunk_rope0 as u32;
        if self.chunk_mrope {
            rec.rope_imrope_batch(&b.q, 0, &b.k, 0, &b.rope_pos, nh, nkv, hdu, n_rot as u32, secs, base, bt);
        } else if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, nh, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, nh, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, &b.kv, *kv_off, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, &b.kv, *kv_off, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        rec.barrier();
        // Indexer: keep the raw/pooled key caches current; past ~2050 tokens also pick the blocks to attend.
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let top_pool = (itop / kpool.max(1)) as u32;
        let sparse =
            idx.is_some() && pos0 + bt as usize > top_pool as usize * kpool + kpool - 1 && std::env::var("OCAK_QWEN4_DENSE").is_err();
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            rec.copy(&b.idx_k, 0, &ix.raw, (pos0 * idim) as u64, bt * idu);
            if sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            if sparse {
                // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                if self.chunk_mrope {
                    rec.rope_imrope_batch(&b.idx_q, 0, &b.idx_k, 0, &b.rope_pos, ihu, 1, idu, n_rot as u32, secs, base, bt);
                } else if bt == 1 {
                    rec.rope(&b.idx_q, 0, &b.idx_k, 0, ihu, 1, idu, n_rot as u32, rope0, base, 1);
                } else {
                    rec.rope_ext_batch(
                        &b.idx_q,
                        0,
                        &b.idx_k,
                        0,
                        &b.factors,
                        false,
                        ihu,
                        1,
                        idu,
                        n_rot as u32,
                        rope0,
                        base,
                        1,
                        bt,
                    );
                }
            }
            let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
            if b_hi > b_lo {
                rec.idx_pool(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    b_lo as u32,
                    (b_hi - b_lo) as u32,
                    kp,
                    idu,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                );
            }
            rec.barrier();
            if sparse {
                let stride = (self.max_ctx / kpool + 8) as u32;
                let wscale = 1.0 / (idim as f32).sqrt();
                rec.idx_topk(
                    &b.idx_q,
                    &ix.pooled,
                    &b.idx_score,
                    &b.idx_ids,
                    &b.idx_cnt,
                    pos0 as u32,
                    kp,
                    top_pool,
                    ihu,
                    idu,
                    stride,
                    wscale,
                    bt,
                );
                rec.barrier();
            }
        }
        if sparse {
            let scale = 1.0 / (hd as f32).sqrt();
            rec.attn_sparse(
                &b.q,
                &b.kv,
                *kv_off,
                &b.pt,
                &b.idx_ids,
                &b.idx_cnt,
                &b.attn,
                nh,
                nkv,
                hdu,
                pos0 as u32,
                kpool as u32,
                top_pool,
                scale,
                bt,
            );
        } else if bt == 1 {
            rec.attention_swa(&b.q, 0, &b.kv, *kv_off, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0);
        } else {
            rec.attention_prefill(&b.q, 0, &b.kv, *kv_off, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
        }
        rec.barrier();
        rec.mul_sigmoid(&b.attn, &b.g, bt * nh * hdu);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    /// Router logits and the shared expert (gated) for the FFN input in `mixed`.
    /// Router and shared-expert input projections (one phase).
    fn rec_ffn_in(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        Self::mm(rec, &l.router, 0, l.router.m, &b.mixed, &b.router, bt);
        Self::mm(rec, &l.gate_sh, 0, l.gate_sh.m, &b.mixed, &b.sh_g, bt);
        Self::mm(rec, &l.up_sh, 0, l.up_sh.m, &b.mixed, &b.sh_u, bt);
        Self::mm(rec, &l.sg, 0, l.sg.m, &b.mixed, &b.sg, bt);
        rec.barrier();
    }

    fn rec_ffn_dense(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        self.rec_ffn_in(rec, l, bt);
        rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        rec.barrier();
        Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
        rec.barrier();
        rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
        rec.barrier();
    }

    /// Routed experts on the GPU: router top-k, gate/up/down, weighted sum into `moe_up`. Prefill-sized batches use
    /// the expert-grouped matmuls (host-resident layers are first copied wholesale into the VRAM staging buffers).
    /// With `sh` (decode only, after `rec_ffn_in`) the shared expert's remaining steps are recorded inside the routed
    /// experts' barrier phases instead of before them, so they overlap the router, lookup and PCIe copies.
    fn rec_routed(&self, rec: &mut ocak_vk::Recorder<'_>, e: &GExp, bt: u32, il: usize, sh: Option<&GLayer>) {
        let b = &self.b;
        debug_assert!(sh.is_none() || bt == 1);
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let (n, _, _, _, _, _) = self.cpu.dims();
        let (n_exp, n_used, ne) = (n_exp as u32, n_used as u32, n as u32);
        let n_ffe = e.gate.m;
        if let Some(l) = sh {
            rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, l.gate_sh.m);
        }
        rec.moe_topk_softmax_batch(&b.router, &b.top_ids, &b.top_w, n_exp, n_used, 1.0, None, bt);
        rec.barrier();
        if let (Some((buf, _)), 1) = (&self.trace, bt) {
            rec.copy_buf_region(&b.top_ids, 0, buf, (il * 32) as u64, 32);
        }
        let grouped = bt >= if e.in_gtt { 32 } else { 8 }
            && ocak_vk::has_tiled_qmm(e.gate.ty)
            && ocak_vk::has_tiled_qmm(e.up.ty)
            && ocak_vk::has_tiled_qmm(e.down.ty)
            && e.gate.k.is_multiple_of(32)
            && e.down.k.is_multiple_of(32);
        if grouped {
            let (wg, wu, wd) = match (&self.stage, e.in_gtt) {
                (Some(st), true) => {
                    rec.copy_buf_bytes(&e.gate.buf, &st[0], e.g_slice * n_exp as u64);
                    rec.copy_buf_bytes(&e.up.buf, &st[1], e.u_slice * n_exp as u64);
                    rec.copy_buf_bytes(&e.down.buf, &st[2], e.d_slice * n_exp as u64);
                    (&st[0], &st[1], &st[2])
                }
                _ => (&e.gate.buf, &e.up.buf, &e.down.buf),
            };
            rec.moe_group(&b.top_ids, &b.moe_list, bt * n_used, n_exp, bt);
            rec.barrier();
            let list = Some(&b.moe_list);
            rec.qmm_grouped(
                e.gate.ty, wg, 0, e.g_slice, &b.mixed, 0, ne, n_used, bt, &b.e_gate, 0, e.gate.k, e.gate.m, n_exp, list, bt,
            );
            rec.qmm_grouped(
                e.up.ty, wu, 0, e.u_slice, &b.mixed, 0, ne, n_used, bt, &b.e_up, 0, e.up.k, e.up.m, n_exp, list, bt,
            );
            rec.barrier();
            rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
            rec.barrier();
            rec.qmm_grouped(
                e.down.ty,
                wd,
                0,
                e.d_slice,
                &b.e_act,
                0,
                n_ffe,
                1,
                bt * n_used,
                &b.e_tmp,
                0,
                e.down.k,
                e.down.m,
                n_exp,
                list,
                bt,
            );
        } else {
            // Host-resident layers with a cache serve short batches (up to 32 routed ids) from VRAM slots.
            let cached = e
                .cache
                .as_ref()
                .filter(|c| (bt * n_used) as usize <= crate::expert_cache::MAX_IDS.min(c.slots as usize));
            if let Some(l) = sh {
                Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, 1);
            }
            let mut sh_done = false;
            if let Some(c) = cached {
                c.record_with(
                    rec,
                    &b.top_ids,
                    &b.cache_ids,
                    &b.cache_misses,
                    bt * n_used,
                    n_exp,
                    &[&e.gate.buf, &e.up.buf, &e.down.buf],
                    &[e.g_slice, e.u_slice, e.d_slice],
                    |rec| {
                        if let Some(l) = sh {
                            rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, 1);
                        }
                    },
                );
                sh_done = true;
            }
            let (ids, wg, wu, wd) = match cached {
                Some(c) => (&b.cache_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2]),
                None => (&b.top_ids, &e.gate.buf, &e.up.buf, &e.down.buf),
            };
            for t in 0..bt {
                let y_off = (t * n_used * n_ffe) as u64;
                let x_off = (t * ne) as u64;
                rec.qmv_id_batch(
                    e.gate.ty,
                    wg,
                    ids,
                    t * n_used,
                    n_used,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_gate,
                    y_off,
                    e.gate.k,
                    e.gate.m,
                    e.g_slice,
                );
                rec.qmv_id_batch(
                    e.up.ty,
                    wu,
                    ids,
                    t * n_used,
                    n_used,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_up,
                    y_off,
                    e.up.k,
                    e.up.m,
                    e.u_slice,
                );
            }
            rec.barrier();
            if let (Some(l), false) = (sh, sh_done) {
                // Uncached layer: the shared expert's down projection ran with the gate/up matvecs.
                rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, 1);
            }
            rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
            rec.barrier();
            for t in 0..bt {
                let a_off = (t * n_used * n_ffe) as u64;
                rec.qmv_id_batch(
                    e.down.ty,
                    wd,
                    ids,
                    t * n_used,
                    n_used,
                    &b.e_act,
                    a_off,
                    n_ffe,
                    &b.e_tmp,
                    (t * n_used * ne) as u64,
                    e.down.k,
                    e.down.m,
                    e.d_slice,
                );
            }
        }
        rec.barrier();
        rec.add_scaled_id_tokens(&b.moe_up, 0, &b.e_tmp, 0, &b.top_w, ne, 0, n_used, true, bt);
        rec.barrier();
    }

    /// Runs `tokens` (at most `PB`) starting at position `pos0` through all layers; the logits and the final hidden
    /// state of the last token are produced when `want_logits`.
    fn run(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        let inputs: Vec<Inp> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| Inp {
                emb: self.cpu.embed_row(t),
                hist_tok: t,
                rope: [(pos0 as i64 + i as i64 + self.delta) as i32; 3],
            })
            .collect();
        self.run_inputs(&inputs, pos0, want_logits)
    }

    /// Runs up to `PB` inputs (token embeddings or image embeddings) starting at cache position `pos0` through all
    /// layers; the logits and final hidden state of the last one are produced when `want_logits`.
    fn run_inputs(&mut self, inputs: &[Inp], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        let tokens = inputs;
        let bt = tokens.len() as u32;
        debug_assert!(!tokens.is_empty() && tokens.len() <= PB);
        let t_start = std::time::Instant::now();
        let mut laps = [0f64; 8];
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let ctx = Arc::clone(&self.ctx);
        let mut res = Vec::with_capacity(tokens.len() * streams * n);
        let mut ple_embs = Vec::with_capacity(tokens.len());
        for (i, inp) in tokens.iter().enumerate() {
            ple_embs.push(self.cpu.begin_input(inp.hist_tok, pos0 + i, inp.rope)?);
            if inp.emb.len() != n {
                return Err(EngineError::Unsupported("input embedding width does not match the model".into()));
            }
            for _ in 0..streams {
                res.extend_from_slice(&inp.emb);
            }
        }
        // RoPE positions of the chunk: plain split-half rotation while they are one consecutive run of equal
        // triples (all text), the multimodal kernel otherwise.
        let first = tokens[0].rope[0] as i64;
        self.chunk_rope0 = first;
        self.chunk_mrope = tokens.iter().enumerate().any(|(i, t)| t.rope != [(first + i as i64) as i32; 3]);
        let triples: Vec<i32> = tokens.iter().flat_map(|t| t.rope).collect();
        laps[0] = t_start.elapsed().as_secs_f64(); // CPU: PLE gather, embeddings
        ctx.upload(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples)).map_err(be)?;
        ctx.upload(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples))
            .map_err(be)?;
        ctx.upload(&self.b.res, 0, bytemuck::cast_slice(&res)).map_err(be)?;
        if self.ple_layer.is_some() {
            let mut pe = Vec::with_capacity(tokens.len() * ple_embs.first().and_then(|e| e.as_ref()).map_or(0, |e| e.len()));
            for e in &ple_embs {
                pe.extend_from_slice(e.as_deref().unwrap_or(&[]));
            }
            ctx.upload(&self.b.ple_e, 0, bytemuck::cast_slice(&pe)).map_err(be)?;
        }
        let lim = std::env::var("OCAK_QWEN4_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        let n_layers = self.layers.len().min(lim);
        let n_exp = self.cpu.n_expert_used().0;
        let mut ffn_in = vec![0f32; tokens.len() * n];
        let mut router = vec![0f32; tokens.len() * n_exp];
        laps[1] = t_start.elapsed().as_secs_f64(); // uploads done
        let mut rec = ctx.try_begin().map_err(be)?;
        // True while the previous layer's routed experts came from the CPU and still have to be folded in.
        let mut pending_cpu = false;
        let (nn, st) = (n as u32, streams as u32);
        for il in 0..n_layers {
            let l = &self.layers[il];
            if pending_cpu {
                rec.add(&self.b.sh_out, 0, &self.b.moe_up, 0, bt * nn);
                rec.barrier();
                rec.hc_combine_batch(&self.b.res, &self.b.sh_out, &self.b.inj_f, nn, st, bt);
                rec.barrier();
                pending_cpu = false;
            }
            if let Some(p) = &l.ple {
                self.rec_ple(&mut rec, p, bt);
            }
            self.rec_hc_mix(&mut rec, &l.hc_attn, &self.b.inj_a, bt);
            match &l.mixer {
                GMixer::Linear { .. } => self.rec_linear(&mut rec, l, bt),
                GMixer::Full { .. } => self.rec_full(&mut rec, l, pos0, bt),
            }
            rec.hc_combine_batch(&self.b.res, &self.b.block, &self.b.inj_a, nn, st, bt);
            rec.barrier();
            if il + 1 == n_layers && !want_logits {
                break; // nothing after the last mixer feeds the state
            }
            self.rec_hc_mix(&mut rec, &l.hc_ffn, &self.b.inj_f, bt);
            let fused = bt == 1 && l.exp.is_some();
            if fused {
                self.rec_ffn_in(&mut rec, l, bt);
            } else {
                self.rec_ffn_dense(&mut rec, l, bt);
            }
            match &l.exp {
                Some(e) => {
                    self.rec_routed(&mut rec, e, bt, il, fused.then_some(l));
                    rec.add(&self.b.sh_out, 0, &self.b.moe_up, 0, bt * nn);
                    rec.barrier();
                    rec.hc_combine_batch(&self.b.res, &self.b.sh_out, &self.b.inj_f, nn, st, bt);
                    rec.barrier();
                }
                None => {
                    rec.finish_and_read(&mut [
                        (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut ffn_in)),
                        (&self.b.router, 0, bytemuck::cast_slice_mut(&mut router)),
                    ])
                    .map_err(be)?;
                    let mut moe = Vec::with_capacity(tokens.len() * n);
                    for t in 0..tokens.len() {
                        moe.extend(
                            self.cpu
                                .ffn_routed(il, &ffn_in[t * n..(t + 1) * n], &router[t * n_exp..(t + 1) * n_exp]),
                        );
                    }
                    ctx.upload(&self.b.moe_up, 0, bytemuck::cast_slice(&moe)).map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    pending_cpu = true;
                }
            }
        }
        if pending_cpu {
            rec.add(&self.b.sh_out, 0, &self.b.moe_up, 0, bt * nn);
            rec.barrier();
            rec.hc_combine_batch(&self.b.res, &self.b.sh_out, &self.b.inj_f, nn, st, bt);
            rec.barrier();
        }
        if want_logits {
            // Only the last token needs the head: move its residual into slot 0 and mix that single row.
            if bt > 1 {
                rec.copy(&self.b.res, ((bt - 1) * st * nn) as u64, &self.b.res, 0, st * nn);
                rec.barrier();
            }
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, 1);
            let o = &self.output;
            rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
            rec.barrier();
            laps[6] = t_start.elapsed().as_secs_f64(); // everything recorded
            let mut tr_ids = [0u32; 64 * 8];
            match (&self.trace, bt) {
                (Some((buf, _)), 1) => rec.finish_and_read(&mut [
                    (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut self.hidden)),
                    (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.logits)),
                    (buf, 0, bytemuck::cast_slice_mut(&mut tr_ids)),
                ]),
                _ => rec.finish_and_read(&mut [
                    (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut self.hidden)),
                    (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.logits)),
                ]),
            }
            .map_err(be)?;
            if let (Some((_, f)), 1) = (&mut self.trace, bt) {
                use std::io::Write;
                for il in 0..n_layers {
                    let ids = &tr_ids[il * 8..il * 8 + 8];
                    let _ = writeln!(f, "{} {}", il, ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
                }
                let _ = f.flush();
            }
            laps[7] = t_start.elapsed().as_secs_f64(); // GPU ran the rest, logits read back
            if let (Some((acc, cnt)), 1) = (&mut self.prof, bt) {
                for i in 0..8 {
                    acc[i] += laps[i];
                }
                *cnt += 1;
                if *cnt % 32 == 0 {
                    let n_exp_cfg = self.cpu.n_expert_used().0;
                    let (mut hits, mut misses) = (0u64, 0u64);
                    for l in &self.layers {
                        if let Some(c) = l.exp.as_ref().and_then(|e| e.cache.as_ref()) {
                            let (h, m) = c.stats(&self.ctx, n_exp_cfg);
                            hits += h;
                            misses += m;
                        }
                    }
                    if hits + misses > 0 {
                        eprintln!(
                            "expert cache: {:.1}% hits ({hits} hits, {misses} misses)",
                            hits as f64 * 100.0 / (hits + misses) as f64
                        );
                    }
                    let a = |i: usize| acc[i] / *cnt as f64 * 1e3;
                    let (d, bar) = (
                        ocak_vk::DISPATCHES.swap(0, std::sync::atomic::Ordering::Relaxed),
                        ocak_vk::BARRIERS.swap(0, std::sync::atomic::Ordering::Relaxed),
                    );
                    eprintln!("dispatches/token {:.0}, barriers/token {:.0}", d as f64 / 32.0, bar as f64 / 32.0);
                    eprintln!(
                        "prof/token ms: cpu-embed {:.2} | upload {:.2} | record {:.2} | gpu+readback {:.2} | total {:.2}",
                        a(0),
                        a(1) - a(0),
                        a(6) - a(1),
                        a(7) - a(6),
                        a(7)
                    );
                }
            }
            if std::env::var("OCAK_QWEN4_TOP").is_ok() {
                let l = &self.logits;
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + l.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top: Vec<String> = idx[..6].iter().map(|&i| format!("{i}:{:.3}", l[i] - lse)).collect();
                eprintln!("TOP pos={} {}", pos0 + tokens.len() - 1, top.join(" "));
                let h = &self.hidden;
                eprintln!("HID l2={:.4} {:?}", h.iter().map(|v| v * v).sum::<f32>().sqrt(), &h[..6]);
            }
        } else {
            rec.finish_and_wait().map_err(be)?;
        }
        Ok(())
    }
}

impl Executor for Qwen4VkExec {
    fn name(&self) -> String {
        "Vulkan (qwen4exp)".into()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.cpu.reset_state();
        self.ctx
            .upload(&self.b.ple_hist, 0, &vec![0u8; self.b.ple_hist.size() as usize])
            .map_err(be)?;
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let z = vec![0u8; st.size() as usize];
                    self.ctx.upload(st, 0, &z).map_err(be)?;
                }
            }
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.run(&[token], pos, out.logits)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if std::env::var("OCAK_QWEN4_NOBATCH").is_ok() {
            for (i, &t) in tokens.iter().enumerate() {
                self.run(&[t], pos0 + i, out.logits && i + 1 == tokens.len())?;
            }
            return Ok(());
        }
        let mut at = 0;
        while at < tokens.len() {
            let end = (at + PB).min(tokens.len());
            let last = end == tokens.len();
            self.run(&tokens[at..end], pos0 + at, last && out.logits)?;
            at = end;
        }
        Ok(())
    }

    fn prefill_chunk_tokens(&self) -> usize {
        PB
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.delta = delta;
        self.cpu.set_delta(delta);
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.forward_image_batch(&[embd], &[deepstack.to_vec()], pos, &[rope], page_table, out)
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        _deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        _page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        if embds.len() != rope.len() || embds.is_empty() {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        let hist = self.cpu.image_token();
        let mut at = 0;
        while at < embds.len() {
            let end = (at + PB).min(embds.len());
            let inputs: Vec<Inp> = (at..end)
                .map(|i| Inp {
                    emb: embds[i].to_vec(),
                    hist_tok: hist,
                    rope: rope[i],
                })
                .collect();
            self.run_inputs(&inputs, pos0 + at, end == embds.len() && out.logits)?;
            at = end;
        }
        Ok(())
    }

    /// Whole-sequence state for prefix reuse: token history, PLE conv history, DeltaNet conv/SSM states.
    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let (toks, _) = self.cpu.cpu_snapshot();
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let mut hist = vec![0f32; if self.ple_layer.is_some() { hl * streams * n } else { 0 }];
        if !hist.is_empty() {
            self.ctx
                .download(&self.b.ple_hist, 0, bytemuck::cast_slice_mut(&mut hist))
                .map_err(be)?;
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&toks));
        out.extend_from_slice(&(hist.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&hist));
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let at = out.len();
                    out.resize(at + st.size() as usize, 0u8);
                    self.ctx.download(st, 0, &mut out[at..]).map_err(be)?;
                }
            }
        }
        Ok(Some(out))
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let rd = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap()) as usize;
        if data.len() < 16 {
            return Ok(false);
        }
        let n_toks = rd(0);
        let mut at = 8;
        if data.len() < at + n_toks * 4 + 8 {
            return Ok(false);
        }
        let toks: Vec<u32> = data[at..at + n_toks * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += n_toks * 4;
        let n_hist = rd(at);
        at += 8;
        if data.len() < at + n_hist * 4 {
            return Ok(false);
        }
        let hist: Vec<f32> = data[at..at + n_hist * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += n_hist * 4;
        // Check the device-state size before touching anything.
        let need: usize = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Linear { conv_state, ssm_state, .. } => (conv_state.size() + ssm_state.size()) as usize,
                _ => 0,
            })
            .sum();
        if data.len() != at + need {
            return Ok(false);
        }
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let sz = st.size() as usize;
                    self.ctx.upload(st, 0, &data[at..at + sz]).map_err(be)?;
                    at += sz;
                }
            }
        }
        if !hist.is_empty() {
            self.ctx.upload(&self.b.ple_hist, 0, bytemuck::cast_slice(&hist)).map_err(be)?;
        }
        self.cpu.cpu_restore(toks, &[]);
        Ok(true)
    }

    fn logits(&self) -> &[f32] {
        &self.logits[..self.n_vocab]
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}
