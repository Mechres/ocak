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
}

struct GLayer {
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
    logits: Vec<f32>,
    hidden: Vec<f32>,
    ple_layer: Option<usize>,
    n_vocab: usize,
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
        let (layers_w, output_w, head_w) = cpu.weights();
        let n_pages = max_ctx.div_ceil(16) + 1;
        let row_words = ocak_vk::q8_kv_row_words(n_kv, hd);
        let mut kv_words = 0u64;
        let mut layers = Vec::with_capacity(layers_w.len());
        let mut ple_layer = None;
        // Expert placement: VRAM first (OCAK_QWEN4_VRAM_EXPERTS_MB, default 6500), then host-visible GTT; layers
        // that fit in neither keep their routed experts on the CPU.
        let vram_budget = std::env::var("OCAK_QWEN4_VRAM_EXPERTS_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(6500)
            << 20;
        let gtt_budget = std::env::var("OCAK_QWEN4_GTT_EXPERTS_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(14500)
            << 20;
        let (mut vram_used, mut gtt_used) = (0u64, 0u64);
        let (mut n_vram, mut n_gtt, mut n_cpu) = (0usize, 0usize, 0usize);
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
            let exp = if vram_used + bytes <= vram_budget {
                vram_used += bytes;
                n_vram += 1;
                Some(false)
            } else if gtt_used + bytes <= gtt_budget {
                gtt_used += bytes;
                n_gtt += 1;
                Some(true)
            } else {
                n_cpu += 1;
                None
            };
            let exp = match exp {
                Some(gtt) => {
                    let gate = upload_experts(&ctx, &g, &f.gate_exps, gtt)?;
                    let up = upload_experts(&ctx, &g, &f.up_exps, gtt)?;
                    let down = upload_experts(&ctx, &g, &f.down_exps, gtt)?;
                    Some(GExp {
                        g_slice: gate.m as u64 * gate.row_bytes,
                        u_slice: up.m as u64 * up.row_bytes,
                        d_slice: down.m as u64 * down.row_bytes,
                        gate,
                        up,
                        down,
                    })
                }
                None => None,
            };
            layers.push(GLayer {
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
            "ocak: qwen4exp experts: {n_vram} layers in VRAM ({} MiB), {n_gtt} in host memory ({} MiB), {n_cpu} on the CPU",
            vram_used >> 20,
            gtt_used >> 20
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
        let (n_expert, _) = cpu.n_expert_used();
        let b = Bufs {
            res: z(hc * n)?,
            xn: z(hc * n)?,
            li: z(hc * n)?,
            lo: z(1024)?,
            inj_a: z(16)?,
            inj_f: z(16)?,
            gate: z(hc * n)?,
            mixed: z(n)?,
            block: z(n)?,
            moe_up: z(n)?,
            qkv_raw: z(conv_ch)?,
            z: z(vh * sd)?,
            alpha: z(vh)?,
            beta: z(vh)?,
            qkv_conv: z(conv_ch)?,
            dn_out: z(vh * sd)?,
            dn_norm: z(vh * sd)?,
            q_full: z(2 * q_dim)?,
            q: z(q_dim)?,
            g: z(q_dim)?,
            k: z(n_kv * hd)?,
            v: z(n_kv * hd)?,
            attn: z(q_dim)?,
            router: z(n_expert)?,
            sh_g: z(2048)?,
            sh_u: z(2048)?,
            sh_mid: z(2048)?,
            sh_out: z(n)?,
            sg: z(4)?,
            top_ids: z(16)?,
            top_w: z(16)?,
            e_gate: z(8 * 512)?,
            e_up: z(8 * 512)?,
            e_act: z(8 * 512)?,
            e_tmp: z(8 * n)?,
            logits: z(n_vocab)?,
            pt: pt_buf,
            kv,
        };
        Ok(Self {
            cpu,
            ctx,
            layers,
            head,
            output,
            b,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n],
            ple_layer,
            n_vocab,
        })
    }

    /// Hyper-connection mixer on the GPU: `res` -> `mixed` (and the inject values into `inj`).
    fn rec_hc_mix(&self, rec: &mut ocak_vk::Recorder<'_>, hc: &GHc, inj: &Buffer) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        for s in 0..streams {
            let off = (s * n) as u64;
            rec.rms_norm(&b.res, off, &hc.norm, off, &b.xn, off, n as u32, eps);
        }
        rec.barrier();
        rec.qmv(hc.down.ty, &hc.down.buf, 0, &b.xn, 0, &b.li, 0, hc.down.k, hc.down.m);
        rec.barrier();
        let n_inj = if hc.inject { streams as u32 } else { 0 };
        rec.hc_lo(&b.li, &b.lo, inj, hc.down.m - n_inj, n_inj, 1.0 / streams as f32);
        rec.barrier();
        rec.qmv(hc.up.ty, &hc.up.buf, 0, &b.lo, 0, &b.gate, 0, hc.up.k, hc.up.m);
        rec.barrier();
        rec.hc_gate_mix(&b.xn, &b.gate, &b.mixed, n as u32, streams as u32);
        rec.barrier();
    }

    fn rec_linear(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer) {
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
        let qkv_rows = conv_ch;
        rec.qmv(qkvz.ty, &qkvz.buf, 0, &b.mixed, 0, &b.qkv_raw, 0, qkvz.k, qkv_rows);
        rec.qmv(
            qkvz.ty,
            &qkvz.buf,
            qkvz.rows_off(qkv_rows),
            &b.mixed,
            0,
            &b.z,
            0,
            qkvz.k,
            qkvz.m - qkv_rows,
        );
        rec.qmv(ba.ty, &ba.buf, 0, &b.mixed, 0, &b.beta, 0, ba.k, vh as u32);
        rec.qmv(ba.ty, &ba.buf, ba.rows_off(vh as u32), &b.mixed, 0, &b.alpha, 0, ba.k, vh as u32);
        rec.barrier();
        rec.ssm_conv_silu(&b.qkv_raw, conv_w, conv_state, &b.qkv_conv, conv_ch, k_conv as u32);
        rec.barrier();
        rec.deltanet_step(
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
        );
        rec.barrier();
        rec.gated_rms_norm_sigmoid(&b.dn_out, norm, &b.z, &b.dn_norm, vh as u32, sd as u32, eps);
        rec.barrier();
        rec.qmv(out.ty, &out.buf, 0, &b.dn_norm, 0, &b.block, 0, out.k, out.m);
        rec.barrier();
    }

    fn rec_full(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, pos: usize) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            kv_off,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        rec.qmv(q.ty, &q.buf, 0, &b.mixed, 0, &b.q_full, 0, q.k, q.m);
        rec.qmv(k.ty, &k.buf, 0, &b.mixed, 0, &b.k, 0, k.k, k.m);
        rec.qmv(v.ty, &v.buf, 0, &b.mixed, 0, &b.v, 0, v.k, v.m);
        rec.barrier();
        rec.split_qg(&b.q_full, &b.q, &b.g, n_head as u32, hd as u32);
        rec.barrier();
        rec.rms_norm_heads(&b.q, 0, q_norm, n_head as u32, hd as u32, eps);
        rec.rms_norm_heads(&b.k, 0, k_norm, n_kv as u32, hd as u32, eps);
        rec.barrier();
        rec.rope(
            &b.q,
            0,
            &b.k,
            0,
            n_head as u32,
            n_kv as u32,
            hd as u32,
            n_rot as u32,
            pos as u32,
            base,
            1,
        );
        rec.barrier();
        rec.kv_write(
            &b.k,
            0,
            &b.v,
            0,
            &b.kv,
            *kv_off,
            &b.pt,
            0,
            pos as u32,
            (n_kv * hd) as u32,
            hd as u32,
        );
        rec.barrier();
        rec.attention_swa(
            &b.q,
            0,
            &b.kv,
            *kv_off,
            &b.pt,
            0,
            &b.attn,
            0,
            n_head as u32,
            n_kv as u32,
            hd as u32,
            pos as u32,
            0,
        );
        rec.barrier();
        rec.mul_sigmoid(&b.attn, &b.g, (n_head * hd) as u32);
        rec.barrier();
        rec.qmv(o.ty, &o.buf, 0, &b.attn, 0, &b.block, 0, o.k, o.m);
        rec.barrier();
    }

    /// Router logits and the shared expert (gated) for the FFN input in `mixed`.
    fn rec_ffn_dense(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer) {
        let b = &self.b;
        rec.qmv(l.router.ty, &l.router.buf, 0, &b.mixed, 0, &b.router, 0, l.router.k, l.router.m);
        rec.qmv(l.gate_sh.ty, &l.gate_sh.buf, 0, &b.mixed, 0, &b.sh_g, 0, l.gate_sh.k, l.gate_sh.m);
        rec.qmv(l.up_sh.ty, &l.up_sh.buf, 0, &b.mixed, 0, &b.sh_u, 0, l.up_sh.k, l.up_sh.m);
        rec.qmv(l.sg.ty, &l.sg.buf, 0, &b.mixed, 0, &b.sg, 0, l.sg.k, l.sg.m);
        rec.barrier();
        rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, l.gate_sh.m);
        rec.barrier();
        rec.qmv(
            l.down_sh.ty,
            &l.down_sh.buf,
            0,
            &b.sh_mid,
            0,
            &b.sh_out,
            0,
            l.down_sh.k,
            l.down_sh.m,
        );
        rec.barrier();
        rec.mul_head_sigmoid(&b.sh_out, &b.sg, 1, l.down_sh.m);
        rec.barrier();
    }

    /// Routed experts on the GPU: router top-k, gate/up/down through the indexed matvecs, weighted sum into `moe_up`.
    fn rec_routed(&self, rec: &mut ocak_vk::Recorder<'_>, e: &GExp) {
        let b = &self.b;
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let (n, _, _, _, _, _) = self.cpu.dims();
        let (n_exp, n_used) = (n_exp as u32, n_used as u32);
        let n_ffe = e.gate.m;
        rec.moe_topk_softmax_batch(&b.router, &b.top_ids, &b.top_w, n_exp, n_used, 1.0, None, 1);
        rec.barrier();
        rec.qmv_id_batch(
            e.gate.ty,
            &e.gate.buf,
            &b.top_ids,
            0,
            n_used,
            &b.mixed,
            0,
            0,
            &b.e_gate,
            0,
            e.gate.k,
            e.gate.m,
            e.g_slice,
        );
        rec.qmv_id_batch(
            e.up.ty, &e.up.buf, &b.top_ids, 0, n_used, &b.mixed, 0, 0, &b.e_up, 0, e.up.k, e.up.m, e.u_slice,
        );
        rec.barrier();
        rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, n_used * n_ffe);
        rec.barrier();
        rec.qmv_id_batch(
            e.down.ty,
            &e.down.buf,
            &b.top_ids,
            0,
            n_used,
            &b.e_act,
            0,
            n_ffe,
            &b.e_tmp,
            0,
            e.down.k,
            e.down.m,
            e.d_slice,
        );
        rec.barrier();
        rec.add_scaled_id_tokens(&b.moe_up, 0, &b.e_tmp, 0, &b.top_w, n as u32, 0, n_used, true, 1);
        rec.barrier();
    }

    fn step(&mut self, token: u32, pos: usize, want_logits: bool) -> Result<(), EngineError> {
        let ple_emb = self.cpu.begin_token(token, pos)?;
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let ctx = Arc::clone(&self.ctx);
        let emb = self.cpu.embed_row(token);
        let mut res = Vec::with_capacity(streams * n);
        for _ in 0..streams {
            res.extend_from_slice(&emb);
        }
        ctx.upload(&self.b.res, 0, bytemuck::cast_slice(&res)).map_err(be)?;
        let n_layers = self.layers.len();
        let n_exp = self.cpu.n_expert_used().0;
        let mut ffn_in = vec![0f32; n];
        let mut router = vec![0f32; n_exp];
        let t_start = std::time::Instant::now();
        let mut rec = ctx.try_begin().map_err(be)?;
        // True while the previous layer's routed experts came from the CPU and still have to be folded in.
        let mut pending_cpu = false;
        for il in 0..n_layers {
            let l = &self.layers[il];
            if pending_cpu {
                rec.add(&self.b.sh_out, 0, &self.b.moe_up, 0, n as u32);
                rec.barrier();
                rec.hc_combine(&self.b.res, &self.b.sh_out, &self.b.inj_f, n as u32, streams as u32);
                rec.barrier();
                pending_cpu = false;
            }
            if self.ple_layer == Some(il) {
                let mut host = vec![0f32; streams * n];
                rec.finish_and_read(&mut [(&self.b.res, 0, bytemuck::cast_slice_mut(&mut host))])
                    .map_err(be)?;
                if let Some(pe) = &ple_emb {
                    self.cpu.ple_apply_at(il, &mut host, pe);
                }
                ctx.upload(&self.b.res, 0, bytemuck::cast_slice(&host)).map_err(be)?;
                rec = ctx.try_begin().map_err(be)?;
            }
            self.rec_hc_mix(&mut rec, &l.hc_attn, &self.b.inj_a);
            match &l.mixer {
                GMixer::Linear { .. } => self.rec_linear(&mut rec, l),
                GMixer::Full { .. } => self.rec_full(&mut rec, l, pos),
            }
            rec.hc_combine(&self.b.res, &self.b.block, &self.b.inj_a, n as u32, streams as u32);
            rec.barrier();
            self.rec_hc_mix(&mut rec, &l.hc_ffn, &self.b.inj_f);
            self.rec_ffn_dense(&mut rec, l);
            match &l.exp {
                Some(e) => {
                    self.rec_routed(&mut rec, e);
                    rec.add(&self.b.sh_out, 0, &self.b.moe_up, 0, n as u32);
                    rec.barrier();
                    rec.hc_combine(&self.b.res, &self.b.sh_out, &self.b.inj_f, n as u32, streams as u32);
                    rec.barrier();
                }
                None => {
                    rec.finish_and_read(&mut [
                        (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut ffn_in)),
                        (&self.b.router, 0, bytemuck::cast_slice_mut(&mut router)),
                    ])
                    .map_err(be)?;
                    let moe = self.cpu.ffn_routed(il, &ffn_in, &router);
                    ctx.upload(&self.b.moe_up, 0, bytemuck::cast_slice(&moe)).map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    pending_cpu = true;
                }
            }
        }
        let _ = t_start;
        if pending_cpu {
            rec.add(&self.b.sh_out, 0, &self.b.moe_up, 0, n as u32);
            rec.barrier();
            rec.hc_combine(&self.b.res, &self.b.sh_out, &self.b.inj_f, n as u32, streams as u32);
            rec.barrier();
        }
        self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a);
        if want_logits {
            let o = &self.output;
            rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
            rec.barrier();
            rec.finish_and_read(&mut [
                (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut self.hidden)),
                (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.logits)),
            ])
            .map_err(be)?;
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
        self.step(token, pos, out.logits)
    }

    fn logits(&self) -> &[f32] {
        &self.logits[..self.n_vocab]
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}
