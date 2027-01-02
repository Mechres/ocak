//! GPU kernel tests (each compares a Vulkan kernel against a CPU / reference result).
use crate::*;
use half::f16;
use ocak_gguf::quant::dequantize_row;
use std::sync::Arc;
use std::sync::OnceLock;

static CTX: OnceLock<Arc<VkContext>> = OnceLock::new();
fn ctx() -> Arc<VkContext> {
    Arc::clone(CTX.get_or_init(|| VkContext::new().expect("vulkan init")))
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
    }
}

fn rand_weights(ty: WType, k: usize, m: usize, rng: &mut Lcg) -> Vec<u8> {
    let g = ty.ggml();
    let (be, bb) = g.block().unwrap();
    let mut v: Vec<u8> = (0..(k / be * m * bb)).map(|_| rng.next() as u8).collect();
    match ty {
        WType::F32 => {
            for c in v.chunks_exact_mut(4) {
                c.copy_from_slice(&rng.f().to_le_bytes());
            }
        }
        WType::F16 => {
            for c in v.chunks_exact_mut(2) {
                c.copy_from_slice(&f16::from_f32(rng.f()).to_le_bytes());
            }
        }
        WType::BF16 => {
            for c in v.chunks_exact_mut(2) {
                c.copy_from_slice(&half::bf16::from_f32(rng.f()).to_le_bytes());
            }
        }
        WType::Q4_0 | WType::Q5_0 | WType::Q8_0 => {
            for blk in v.chunks_exact_mut(bb) {
                blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
            }
        }
        WType::Q5_1 | WType::Q4K | WType::Q5K => {
            for blk in v.chunks_exact_mut(bb) {
                blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                blk[2..4].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
            }
        }
        WType::Q2K => {
            for blk in v.chunks_exact_mut(bb) {
                blk[80..82].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                blk[82..84].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
            }
        }
        WType::Q3K => {
            for blk in v.chunks_exact_mut(bb) {
                blk[108..110].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
            }
        }
        WType::IQ2XXS
        | WType::IQ2XS
        | WType::IQ2S
        | WType::IQ3XXS
        | WType::IQ3S
        | WType::IQ1S
        | WType::IQ4NL
        | WType::IQ4XS
        | WType::Q2_0 => {
            for blk in v.chunks_exact_mut(bb) {
                blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
            }
        }
        WType::IQ1M => {
            for blk in v.chunks_exact_mut(bb) {
                let d = f16::from_f32(rng.f() * 0.05).to_bits();
                for s in 0..4 {
                    let lo = (rng.next() as u16) & 0x0FFF;
                    let hi = ((d >> (4 * s)) & 0xF) << 12;
                    blk[48 + 2 * s..50 + 2 * s].copy_from_slice(&(lo | hi).to_le_bytes());
                }
            }
        }
        WType::MXFP4 => {
            for blk in v.chunks_exact_mut(bb) {
                blk[0] = 120 + ((rng.next() as u8) & 15);
            }
        }
        WType::NVFP4 => {
            for blk in v.chunks_exact_mut(bb) {
                for s in 0..4 {
                    blk[s] = (rng.next() as u8) & 0x7E;
                }
            }
        }
        WType::PTQ1_0 => {
            for blk in v.chunks_exact_mut(bb) {
                blk[26..28].copy_from_slice(&f16::from_f32(rng.f() * 0.2).to_le_bytes());
            }
        }
        WType::Q6K => {
            for blk in v.chunks_exact_mut(bb) {
                blk[208..210].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
            }
        }
    }
    v
}

/// Reads the source: `Pipelines::destroy` lists its fields by hand, and one left out is never freed.
#[test]
fn every_pipeline_field_is_destroyed() {
    let src = include_str!("pipelines.rs");
    let (_, src) = src.split_once("pub(crate) struct Pipelines {").unwrap();
    let (fields, src) = src.split_once("impl Pipelines {").unwrap();
    let (_, src) = src.split_once("fn destroy").unwrap();
    let (list, _) = src.split_once("dev.destroy_pipeline(").unwrap();
    let listed: Vec<&str> = list
        .split("self.")
        .skip(1)
        .map(|s| s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next().unwrap())
        .collect();
    let fields: Vec<&str> = fields
        .lines()
        .filter_map(|l| l.trim().strip_prefix("pub(crate) ")?.split_once(':'))
        .filter_map(|(name, ty)| ty.contains("PipelineBundle").then_some(name))
        .collect();
    assert!(fields.len() > 100, "found only {} fields", fields.len());
    let missing: Vec<&&str> = fields.iter().filter(|f| !listed.contains(f)).collect();
    assert!(missing.is_empty(), "never destroyed: {missing:?}");
}

#[test]
fn vk_qmv_all_types_match_cpu() {
    let c = ctx();
    let mut rng = Lcg(1337);
    for ty in [
        WType::F32,
        WType::F16,
        WType::BF16,
        WType::Q8_0,
        WType::Q4_0,
        WType::Q5_0,
        WType::Q5_1,
        WType::Q2K,
        WType::Q3K,
        WType::Q4K,
        WType::Q5K,
        WType::Q6K,
        WType::IQ2XXS,
        WType::IQ2XS,
        WType::IQ2S,
        WType::IQ3XXS,
        WType::IQ3S,
        WType::IQ1S,
        WType::IQ1M,
        WType::IQ4NL,
        WType::IQ4XS,
        WType::MXFP4,
        WType::NVFP4,
        WType::PTQ1_0,
        WType::Q2_0,
    ] {
        // K = 192 (6 blocks of 32, not a whole 256 superblock) is Bienenelfe's expert down projection.
        let ks: &[usize] = if ty.ggml().block().is_none_or(|(b, _)| b == 32) {
            &[512, 192]
        } else {
            &[512]
        };
        for &k in ks {
            let m = 37usize;
            let w = rand_weights(ty, k, m, &mut rng);
            let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
            let mut y_cpu = vec![0f32; m];
            ocak_cpu::gemv_f32(ty.ggml(), &w, &x, &mut y_cpu, k, m);

            let bw = c.create_device_buffer(w.len() as u64).unwrap();
            let bx = c.create_device_buffer((k * 4) as u64).unwrap();
            let by = c.create_device_buffer((m * 4) as u64).unwrap();
            c.upload(&bw, 0, &w).unwrap();
            c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
            let mut rec = c.begin();
            rec.set_mmq(false);
            rec.qmv(ty, &bw, 0, &bx, 0, &by, 0, k as u32, m as u32);
            rec.finish_and_wait().unwrap();
            let mut y_gpu = vec![0f32; m];
            c.download(&by, 0, bytemuck::cast_slice_mut(&mut y_gpu)).unwrap();
            for r in 0..m {
                let err = (y_cpu[r] - y_gpu[r]).abs();
                let tol = 2e-3 * (1.0 + y_cpu[r].abs());
                assert!(err < tol, "{ty:?} k {k} row {r}: cpu={} gpu={} err={err}", y_cpu[r], y_gpu[r]);
            }
        }
    }
}

#[test]
fn vk_elementwise_rope_embed_and_paged_attention() {
    let c = ctx();
    let mut rng = Lcg(999);
    // rms_norm in-place
    let n = 512usize;
    let x: Vec<f32> = (0..n).map(|_| rng.f()).collect();
    let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
    let mut out_cpu = vec![0f32; n];
    ocak_cpu::ops::rms_norm(&x, &w, &mut out_cpu, 1e-5);
    let bx = c.create_device_buffer((n * 4) as u64).unwrap();
    let bw = c.create_device_buffer((n * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    c.upload(&bw, 0, bytemuck::cast_slice(&w)).unwrap();
    let mut rec = c.begin();
    rec.rms_norm(&bx, 0, &bw, 0, &bx, 0, n as u32, 1e-5);
    rec.finish_and_wait().unwrap();
    let mut out_gpu = vec![0f32; n];
    c.download(&bx, 0, bytemuck::cast_slice_mut(&mut out_gpu)).unwrap();
    for i in 0..n {
        assert!((out_cpu[i] - out_gpu[i]).abs() < 1e-4);
    }

    // paged attention with non-identity page table [5, 2, 9] across 38 tokens (pos=37)
    // head_dim 80 checks the per-head padded Q8 layout (heads that are not whole 32-value blocks).
    for &(nh, nkv, hd) in &[(32usize, 4usize, 64usize), (8, 2, 80)] {
        let pos = 37usize;
        let kv_dim = nkv * hd;
        let n_pages = 12usize;
        let pt = vec![5u32, 2, 9];
        let mut kv_cpu = vec![0f32; n_pages * 2 * 16 * kv_dim];
        let bkv = c.create_device_buffer((kv_cpu.len() * 4) as u64).unwrap();
        let bpt = c.create_device_buffer((pt.len() * 4) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&pt)).unwrap();
        let bk = c.create_device_buffer((kv_dim * 4) as u64).unwrap();
        let bv = c.create_device_buffer((kv_dim * 4) as u64).unwrap();
        for t in 0..=pos {
            let k: Vec<f32> = (0..kv_dim).map(|_| rng.f()).collect();
            let v: Vec<f32> = (0..kv_dim).map(|_| rng.f()).collect();
            // The CPU reference attends over the values the GPU cache stores (rounded to the active KV layout), so the
            // comparison measures kernel error only, whichever layout is on.
            let (kr, vr) = (
                kv_rounded(
                    &k,
                    hd,
                    if matches!(kv_mode(), KvMode::Q4 | KvMode::HQ4 | KvMode::HK4V2) {
                        4
                    } else {
                        8
                    },
                    kv_hadamard_k_bs(hd as u32),
                ),
                kv_rounded(
                    &v,
                    hd,
                    match kv_mode() {
                        KvMode::Q8 => 8,
                        KvMode::HK4V2 => 2,
                        _ => 4,
                    },
                    kv_hadamard_v_bs(hd as u32),
                ),
            );
            ocak_cpu::ops::kv_write(&kr, &vr, &mut kv_cpu, 0, &pt, t, kv_dim);
            c.upload(&bk, 0, bytemuck::cast_slice(&k)).unwrap();
            c.upload(&bv, 0, bytemuck::cast_slice(&v)).unwrap();
            let mut rec = c.begin();
            rec.kv_write(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, t as u32, kv_dim as u32, hd as u32);
            rec.finish_and_wait().unwrap();
        }
        let q: Vec<f32> = (0..nh * hd).map(|_| rng.f()).collect();
        let mut a_cpu = vec![0f32; nh * hd];
        ocak_cpu::ops::attention(&q, &kv_cpu, 0, &pt, &mut a_cpu, nh, nkv, hd, pos);
        let bq = c.create_device_buffer((q.len() * 4) as u64).unwrap();
        let bo = c.create_device_buffer((a_cpu.len() * 4) as u64).unwrap();
        c.upload(&bq, 0, bytemuck::cast_slice(&q)).unwrap();
        let mut rec = c.begin();
        rec.attention(&bq, 0, &bkv, 0, &bpt, 0, &bo, 0, nh as u32, nkv as u32, hd as u32, pos as u32);
        rec.finish_and_wait().unwrap();
        let mut a_gpu = vec![0f32; nh * hd];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!((a_cpu[i] - a_gpu[i]).abs() < 2e-3, "attn[{i}]: cpu={} gpu={}", a_cpu[i], a_gpu[i]);
        }
    }

    // embed check across all quantized / float formats
    for wt in [
        WType::F32,
        WType::F16,
        WType::BF16,
        WType::Q8_0,
        WType::Q4_0,
        WType::Q5_0,
        WType::Q5_1,
        WType::Q2K,
        WType::Q3K,
        WType::Q4K,
        WType::Q5K,
        WType::Q6K,
        WType::IQ2XXS,
        WType::IQ2XS,
        WType::IQ2S,
        WType::IQ3XXS,
        WType::IQ3S,
        WType::IQ1S,
        WType::IQ1M,
        WType::IQ4NL,
        WType::IQ4XS,
        WType::MXFP4,
        WType::NVFP4,
        WType::PTQ1_0,
        WType::Q2_0,
    ] {
        let w = rand_weights(wt, 512, 5, &mut rng);
        let bw = c.create_device_buffer(w.len() as u64).unwrap();
        let bo = c.create_device_buffer(512 * 4).unwrap();
        c.upload(&bw, 0, &w).unwrap();
        let mut rec = c.begin();
        rec.embed(wt, &bw, 3, &bo, 0, 512);
        rec.finish_and_wait().unwrap();
        let mut e_gpu = vec![0f32; 512];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut e_gpu)).unwrap();
        let rb = wt.row_bytes(512) as usize;
        let mut e_cpu = vec![0f32; 512];
        dequantize_row(wt.ggml(), &w[3 * rb..4 * rb], &mut e_cpu, 512);
        for i in 0..512 {
            assert!(
                (e_cpu[i] - e_gpu[i]).abs() < 1e-4,
                "embed {wt:?}[{i}]: cpu={} gpu={}",
                e_cpu[i],
                e_gpu[i]
            );
        }
    }
}

#[test]
fn vk_m4_hybrid_shortconv_and_deltanet_match_cpu() {
    let c = ctx();
    let mut rng = Lcg(4242);
    // 1. ShortConv (LFM2)
    let (ne, lc) = (256usize, 3usize);
    let bcx: Vec<f32> = (0..3 * ne).map(|_| rng.f()).collect();
    let cw: Vec<f32> = (0..ne * lc).map(|_| rng.f()).collect();
    let mut st_cpu = vec![0f32; ne * (lc - 1)];
    let mut o_cpu = vec![0f32; ne];
    let b_bcx = c.create_device_buffer((bcx.len() * 4) as u64).unwrap();
    let b_cw = c.create_device_buffer((cw.len() * 4) as u64).unwrap();
    let b_st = c.create_device_buffer((st_cpu.len() * 4) as u64).unwrap();
    let b_o = c.create_device_buffer((o_cpu.len() * 4) as u64).unwrap();
    c.upload(&b_bcx, 0, bytemuck::cast_slice(&bcx)).unwrap();
    c.upload(&b_cw, 0, bytemuck::cast_slice(&cw)).unwrap();
    c.zero_buffer(&b_st).unwrap();
    for _ in 0..4 {
        ocak_cpu::ops::shortconv_step(&bcx, &cw, &mut st_cpu, &mut o_cpu, ne, lc);
        let mut rec = c.begin();
        rec.shortconv_step(&b_bcx, &b_cw, &b_st, &b_o, ne as u32, lc as u32);
        rec.finish_and_wait().unwrap();
    }
    let mut o_gpu = vec![0f32; ne];
    c.download(&b_o, 0, bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
    for i in 0..ne {
        assert!((o_cpu[i] - o_gpu[i]).abs() < 1e-4, "shortconv[{i}]");
    }

    // 2. Gated DeltaNet (Qwen3.5)
    let (nkh, nvh, hd) = (4usize, 8usize, 128usize);
    let qkv: Vec<f32> = (0..(2 * nkh + nvh) * hd).map(|_| rng.f()).collect();
    let alpha: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
    let beta: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
    let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
    let ssm_a: Vec<f32> = (0..nvh).map(|_| -rng.f().abs()).collect();
    let mut st_cpu = vec![0f32; nvh * hd * hd];
    let mut o_cpu = vec![0f32; nvh * hd];
    let b_qkv = c.create_device_buffer((qkv.len() * 4) as u64).unwrap();
    let b_al = c.create_device_buffer((alpha.len() * 4) as u64).unwrap();
    let b_bt = c.create_device_buffer((beta.len() * 4) as u64).unwrap();
    let b_dt = c.create_device_buffer((dt_bias.len() * 4) as u64).unwrap();
    let b_sa = c.create_device_buffer((ssm_a.len() * 4) as u64).unwrap();
    let b_st = c.create_device_buffer((st_cpu.len() * 4) as u64).unwrap();
    let b_o = c.create_device_buffer((o_cpu.len() * 4) as u64).unwrap();
    c.upload(&b_qkv, 0, bytemuck::cast_slice(&qkv)).unwrap();
    c.upload(&b_al, 0, bytemuck::cast_slice(&alpha)).unwrap();
    c.upload(&b_bt, 0, bytemuck::cast_slice(&beta)).unwrap();
    c.upload(&b_dt, 0, bytemuck::cast_slice(&dt_bias)).unwrap();
    c.upload(&b_sa, 0, bytemuck::cast_slice(&ssm_a)).unwrap();
    c.zero_buffer(&b_st).unwrap();
    for _ in 0..3 {
        ocak_cpu::ops::deltanet_step(&qkv, &alpha, &beta, &dt_bias, &ssm_a, &mut st_cpu, &mut o_cpu, nkh, nvh, hd, 1e-6);
        let mut rec = c.begin();
        rec.deltanet_step(
            &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st, &b_o, nkh as u32, nvh as u32, hd as u32, 1e-6,
        );
        rec.finish_and_wait().unwrap();
    }
    let mut o_gpu = vec![0f32; nvh * hd];
    c.download(&b_o, 0, bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
    for i in 0..o_cpu.len() {
        assert!(
            (o_cpu[i] - o_gpu[i]).abs() < 1e-3,
            "deltanet[{i}]: cpu={} gpu={}",
            o_cpu[i],
            o_gpu[i]
        );
    }
}

#[test]
fn vk_recurrent_batch_matches_cpu() {
    // Multi-token (prefill) paths of the short convs and DeltaNet vs the CPU per-token ops,
    // with a chunk length that is not a multiple of the kernels' 16-token staging.
    let c = ctx();
    let mut rng = Lcg(9191);
    let nt = 37usize;
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    // ShortConv
    let (ne, lc) = (300usize, 3usize);
    let bcx: Vec<f32> = (0..nt * 3 * ne).map(|_| rng.f()).collect();
    let cw: Vec<f32> = (0..ne * lc).map(|_| rng.f()).collect();
    let st0: Vec<f32> = (0..ne * (lc - 1)).map(|_| rng.f()).collect();
    let mut st = st0.clone();
    let mut o_cpu = vec![0f32; nt * ne];
    let mut snaps_cpu = Vec::new();
    for t in 0..nt {
        if t > 0 {
            snaps_cpu.extend_from_slice(&st);
        }
        ocak_cpu::ops::shortconv_step(
            &bcx[t * 3 * ne..(t + 1) * 3 * ne],
            &cw,
            &mut st,
            &mut o_cpu[t * ne..(t + 1) * ne],
            ne,
            lc,
        );
    }
    let (b_bcx, b_cw, b_st) = (up(&bcx), up(&cw), up(&st0));
    let b_o = c.create_device_buffer((nt * ne * 4) as u64).unwrap();
    let mut rec = c.begin();
    rec.shortconv_step_batch(&b_bcx, &b_cw, &b_st, &b_o, ne as u32, lc as u32, nt as u32);
    rec.finish_and_wait().unwrap();
    let mut o_gpu = vec![0f32; nt * ne];
    c.download(&b_o, 0, bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
    for i in 0..o_cpu.len() {
        assert!((o_cpu[i] - o_gpu[i]).abs() < 1e-4, "shortconv batch[{i}]");
    }
    let mut st_gpu = vec![0f32; st.len()];
    c.download(&b_st, 0, bytemuck::cast_slice_mut(&mut st_gpu)).unwrap();
    assert_eq!(st, st_gpu, "shortconv state");
    // The variant with rollback points: same output and end state, and the state after every token but the last.
    let (b_st, b_snap) = (up(&st0), c.create_device_buffer((snaps_cpu.len() * 4) as u64).unwrap());
    let mut rec = c.begin();
    rec.shortconv_step_batch_snap(&b_bcx, &b_cw, &b_st, &b_o, ne as u32, lc as u32, nt as u32, &b_snap);
    rec.finish_and_wait().unwrap();
    let mut o_snap = vec![0f32; nt * ne];
    c.download(&b_o, 0, bytemuck::cast_slice_mut(&mut o_snap)).unwrap();
    assert_eq!(o_gpu, o_snap, "shortconv snap output");
    c.download(&b_st, 0, bytemuck::cast_slice_mut(&mut st_gpu)).unwrap();
    assert_eq!(st, st_gpu, "shortconv snap state");
    let mut snaps_gpu = vec![0f32; snaps_cpu.len()];
    c.download(&b_snap, 0, bytemuck::cast_slice_mut(&mut snaps_gpu)).unwrap();
    assert_eq!(snaps_cpu, snaps_gpu, "shortconv rollback points");

    // Depthwise conv + SiLU
    let (ch, kc) = (300usize, 4usize);
    let x: Vec<f32> = (0..nt * ch).map(|_| rng.f()).collect();
    let cw: Vec<f32> = (0..ch * kc).map(|_| rng.f()).collect();
    let st0: Vec<f32> = (0..ch * (kc - 1)).map(|_| rng.f()).collect();
    let mut st = st0.clone();
    let mut o_cpu = vec![0f32; nt * ch];
    for t in 0..nt {
        ocak_cpu::ops::ssm_conv_silu(&x[t * ch..(t + 1) * ch], &cw, &mut st, &mut o_cpu[t * ch..(t + 1) * ch], ch, kc);
    }
    let (b_x, b_cw, b_st) = (up(&x), up(&cw), up(&st0));
    let b_o = c.create_device_buffer((nt * ch * 4) as u64).unwrap();
    let mut rec = c.begin();
    rec.ssm_conv_silu_batch(&b_x, &b_cw, &b_st, &b_o, ch as u32, kc as u32, nt as u32);
    rec.finish_and_wait().unwrap();
    let mut o_gpu = vec![0f32; nt * ch];
    c.download(&b_o, 0, bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
    for i in 0..o_cpu.len() {
        assert!((o_cpu[i] - o_gpu[i]).abs() < 1e-4, "ssm_conv batch[{i}]");
    }

    // Gated DeltaNet
    let (nkh, nvh, hd) = (2usize, 4usize, 128usize);
    let cc = (2 * nkh + nvh) * hd;
    let qkv: Vec<f32> = (0..nt * cc).map(|_| rng.f()).collect();
    let alpha: Vec<f32> = (0..nt * nvh).map(|_| rng.f()).collect();
    let beta: Vec<f32> = (0..nt * nvh).map(|_| rng.f()).collect();
    let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
    let ssm_a: Vec<f32> = (0..nvh).map(|_| -rng.f().abs()).collect();
    let st0: Vec<f32> = (0..nvh * hd * hd).map(|_| rng.f() * 0.1).collect();
    let mut st = st0.clone();
    let mut o_cpu = vec![0f32; nt * nvh * hd];
    for t in 0..nt {
        ocak_cpu::ops::deltanet_step(
            &qkv[t * cc..(t + 1) * cc],
            &alpha[t * nvh..(t + 1) * nvh],
            &beta[t * nvh..(t + 1) * nvh],
            &dt_bias,
            &ssm_a,
            &mut st,
            &mut o_cpu[t * nvh * hd..(t + 1) * nvh * hd],
            nkh,
            nvh,
            hd,
            1e-6,
        );
    }
    let (b_qkv, b_al, b_bt, b_dt, b_sa, b_st) = (up(&qkv), up(&alpha), up(&beta), up(&dt_bias), up(&ssm_a), up(&st0));
    let b_o = c.create_device_buffer((nt * nvh * hd * 4) as u64).unwrap();
    let mut rec = c.begin();
    rec.deltanet_step_batch(
        &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st, &b_o, nkh as u32, nvh as u32, hd as u32, 1e-6, nt as u32,
    );
    rec.finish_and_wait().unwrap();
    let mut o_gpu = vec![0f32; o_cpu.len()];
    c.download(&b_o, 0, bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
    for i in 0..o_cpu.len() {
        assert!(
            (o_cpu[i] - o_gpu[i]).abs() < 1e-3,
            "deltanet batch[{i}]: cpu={} gpu={}",
            o_cpu[i],
            o_gpu[i]
        );
    }
    let mut st_gpu = vec![0f32; st.len()];
    c.download(&b_st, 0, bytemuck::cast_slice_mut(&mut st_gpu)).unwrap();
    for i in 0..st.len() {
        assert!((st[i] - st_gpu[i]).abs() < 1e-3, "deltanet state[{i}]");
    }

    // Chunkwise path (batch >= 256): same CPU reference, nt crosses several CH chunks plus a tail.
    let nt2 = 300usize;
    let cc2 = (2 * nkh + nvh) * hd;
    let qkv2: Vec<f32> = (0..nt2 * cc2).map(|_| rng.f()).collect();
    let mut alpha2: Vec<f32> = (0..nt2 * nvh).map(|_| rng.f()).collect();
    // One token forgets everything: its gate, exp(-120), is 0 in f32.
    for h in 0..nvh {
        alpha2[40 * nvh + h] = -120.0 / ssm_a[h];
    }
    let beta2: Vec<f32> = (0..nt2 * nvh).map(|_| rng.f()).collect();
    let st0b: Vec<f32> = (0..nvh * hd * hd).map(|_| rng.f() * 0.1).collect();
    let mut st2 = st0b.clone();
    let mut o_cpu2 = vec![0f32; nt2 * nvh * hd];
    for t in 0..nt2 {
        ocak_cpu::ops::deltanet_step(
            &qkv2[t * cc2..(t + 1) * cc2],
            &alpha2[t * nvh..(t + 1) * nvh],
            &beta2[t * nvh..(t + 1) * nvh],
            &dt_bias,
            &ssm_a,
            &mut st2,
            &mut o_cpu2[t * nvh * hd..(t + 1) * nvh * hd],
            nkh,
            nvh,
            hd,
            1e-6,
        );
    }
    let (b2_qkv, b2_al, b2_bt, b2_st) = (up(&qkv2), up(&alpha2), up(&beta2), up(&st0b));
    let b2_o = c.create_device_buffer((nt2 * nvh * hd * 4) as u64).unwrap();
    let mut rec = c.begin();
    rec.deltanet_step_batch(
        &b2_qkv, &b2_al, &b2_bt, &b_dt, &b_sa, &b2_st, &b2_o, nkh as u32, nvh as u32, hd as u32, 1e-6, nt2 as u32,
    );
    rec.finish_and_wait().unwrap();
    let mut o_gpu2 = vec![0f32; o_cpu2.len()];
    c.download(&b2_o, 0, bytemuck::cast_slice_mut(&mut o_gpu2)).unwrap();
    let mut maxd = 0f32;
    for i in 0..o_cpu2.len() {
        maxd = maxd.max((o_cpu2[i] - o_gpu2[i]).abs());
        assert!(
            (o_cpu2[i] - o_gpu2[i]).abs() < 1e-3,
            "deltanet chunk[{i}]: cpu={} gpu={}",
            o_cpu2[i],
            o_gpu2[i]
        );
    }
    eprintln!("deltanet chunk nt=300 max out diff {maxd:.2e}");
    let mut st_gpu2 = vec![0f32; st2.len()];
    c.download(&b2_st, 0, bytemuck::cast_slice_mut(&mut st_gpu2)).unwrap();
    for i in 0..st2.len() {
        assert!((st2[i] - st_gpu2[i]).abs() < 1e-3, "deltanet chunk state[{i}]");
    }
}

/// Chunkwise DeltaNet with keys that are alike, so that the matrix it inverts is far from the identity: a wrong read
/// there then shows. Repeated, since such an error may depend on timing.
#[test]
fn vk_deltanet_chunk_matches_cpu_when_keys_are_alike() {
    const REPEATS: usize = 20;
    // Of the largest value. Rounding gives about 5e-7, one wrong read most often about 1e-2.
    const TOLERANCE: f32 = 1e-4;
    let c = ctx();
    let mut rng = Lcg(4242);
    let (nkh, nvh, hd) = (16usize, 32usize, 128usize);
    let (k_total, v_total) = (nkh * hd, nvh * hd);
    let cc = 2 * k_total + v_total;
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let max_abs = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let diff = |want: &[f32], got: &[f32]| {
        let d = want.iter().zip(got).map(|(a, b)| (a - b).abs());
        d.fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) }) / max_abs(want)
    };
    let common: Vec<f32> = (0..k_total).map(|_| rng.f()).collect();
    let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f() * 0.1).collect();
    let ssm_a: Vec<f32> = (0..nvh).map(|_| -0.05 - 0.1 * rng.f().abs()).collect();
    let st0: Vec<f32> = (0..nvh * hd * hd).map(|_| rng.f() * 0.1).collect();
    let (b_dt, b_sa) = (up(&dt_bias), up(&ssm_a));
    let mut wrong = Vec::new();
    for nt in [256usize, 300, 512] {
        let mut qkv = Vec::with_capacity(nt * cc);
        for _ in 0..nt {
            for _ in 0..2 {
                qkv.extend(common.iter().map(|x| x + 0.5 * rng.f()));
            }
            qkv.extend((0..v_total).map(|_| rng.f()));
        }
        let alpha: Vec<f32> = (0..nt * nvh).map(|_| rng.f()).collect();
        let beta: Vec<f32> = (0..nt * nvh).map(|_| 1.0 + rng.f()).collect();
        let mut st = st0.clone();
        let mut out = vec![0f32; nt * v_total];
        for t in 0..nt {
            ocak_cpu::ops::deltanet_step(
                &qkv[t * cc..(t + 1) * cc],
                &alpha[t * nvh..(t + 1) * nvh],
                &beta[t * nvh..(t + 1) * nvh],
                &dt_bias,
                &ssm_a,
                &mut st,
                &mut out[t * v_total..(t + 1) * v_total],
                nkh,
                nvh,
                hd,
                1e-6,
            );
        }
        let (b_qkv, b_al, b_bt) = (up(&qkv), up(&alpha), up(&beta));
        let b_o = c.create_device_buffer((out.len() * 4) as u64).unwrap();
        let (mut bad, mut worst) = (0, 0f32);
        for _ in 0..REPEATS {
            let b_st = up(&st0);
            let mut rec = c.begin();
            rec.deltanet_step_batch(
                &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st, &b_o, nkh as u32, nvh as u32, hd as u32, 1e-6, nt as u32,
            );
            let mut o_gpu = vec![0f32; out.len()];
            let mut st_gpu = vec![0f32; st.len()];
            rec.finish_and_read(&mut [
                (&b_o, 0, bytemuck::cast_slice_mut(&mut o_gpu)),
                (&b_st, 0, bytemuck::cast_slice_mut(&mut st_gpu)),
            ])
            .unwrap();
            let d = diff(&out, &o_gpu).max(diff(&st, &st_gpu));
            bad += usize::from(d > TOLERANCE);
            worst = worst.max(d);
        }
        let line = format!("batch {nt}: {bad} of {REPEATS} runs, largest difference {worst:.1e}");
        eprintln!("deltanet chunk {line}");
        if bad > 0 {
            wrong.push(line);
        }
    }
    assert!(wrong.is_empty(), "differs from the CPU: {}", wrong.join(", "));
}

#[test]
fn vk_argmax_first_max() {
    let c = ctx();
    let mut rng = Lcg(2024);
    for &n in &[7usize, 4096, 201_024, 248_320] {
        let mut x: Vec<f32> = (0..n).map(|_| rng.f() * 10.0).collect();
        // Tie: the same maximum at two indices -> the lower one wins.
        let (a, b) = (n / 3, (2 * n) / 3 + 1);
        x[a] = 50.0;
        x[b.min(n - 1)] = 50.0;
        let bx = c.create_device_buffer((n * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        let bo = c.create_device_buffer(16).unwrap();
        let mut rec = c.begin();
        rec.argmax(&bx, 0, &bo, n as u32);
        rec.finish_and_wait().unwrap();
        let mut out = [0u32; 1];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        assert_eq!(out[0] as usize, a.min(b.min(n - 1)), "argmax n={n}");
        c.upload(&bx, 0, bytemuck::cast_slice(&vec![f32::NAN; n])).unwrap();
        let mut rec = c.begin();
        rec.argmax(&bx, 0, &bo, n as u32);
        rec.finish_and_wait().unwrap();
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        assert_eq!(out[0], u32::MAX, "argmax of NaN n={n}");
    }
}

#[test]
fn vk_top_prob_matches_softmax() {
    let c = ctx();
    let mut rng = Lcg(2025);
    for n in [7usize, 300, 32_826] {
        let mut x: Vec<f32> = (0..n + 3).map(|_| rng.f() * 4.0).collect();
        x[3 + n / 2] = 9.0;
        x[0] = 90.0; // before the offset
        let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        let bo = c.create_device_buffer(16).unwrap();
        let mut rec = c.begin();
        rec.top_prob(&bx, 3, &bo, 1, n as u32);
        rec.finish_and_wait().unwrap();
        let mut out = [0f32; 2];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        let want = 1.0 / x[3..].iter().map(|&v| (v - 9.0).exp()).sum::<f32>();
        assert!((out[1] - want).abs() < 1e-3 * want, "n={n}: {} != {want}", out[1]);
    }
}

#[test]
fn vk_add_scaled_rows_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(77);
    let (m, rows) = (40usize, 23usize);
    let mut v = |n: usize| (0..n).map(|_| rng.f() * 2.0 - 1.0).collect::<Vec<f32>>();
    // Three rows past the end stay as they are.
    let (a, b, s) = (v(m * (rows + 3)), v(m * (rows + 3)), v(m));
    let bufs = [&a, &b, &s].map(|x| {
        let buf = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&buf, 0, bytemuck::cast_slice(x)).unwrap();
        buf
    });
    let mut rec = c.begin();
    rec.add_scaled_rows(&bufs[0], &bufs[1], &bufs[2], m as u32, rows as u32);
    rec.finish_and_wait().unwrap();
    let mut out = vec![0f32; a.len()];
    c.download(&bufs[0], 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
    for (i, &got) in out.iter().enumerate() {
        let want = if i < m * rows { a[i] + b[i] * s[i % m] } else { a[i] };
        assert!((got - want).abs() < 1e-6, "{i}: {got} != {want}");
    }
}

#[test]
fn vk_row_tiled_matvec_matches_single_bitwise() {
    // The kernel that takes 4 rows per subgroup (qmv_q8r.comp) against the one-token matvec, with a last group of 1 row.
    let c = ctx();
    let (k, m, most) = (1280usize, 41usize, 16usize);
    let mut rng = Lcg(78);
    let x: Vec<f32> = (0..most * k).map(|_| rng.f()).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let ya = c.create_device_buffer((most * m * 4) as u64).unwrap();
    let yb = c.create_device_buffer((most * m * 4) as u64).unwrap();
    for wt in [
        WType::Q4K,
        WType::Q5K,
        WType::Q6K,
        WType::Q8_0,
        WType::Q2K,
        WType::Q3K,
        WType::NVFP4,
        WType::Q5_0,
        WType::Q4_0,
        WType::Q5_1,
        WType::MXFP4,
    ] {
        let raw: Vec<u8> = (0..m * wt.row_bytes(k as u32) as usize)
            .map(|_| (rng.next() & 0x3F) as u8)
            .collect();
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        for nb in [2usize, 3, 4, 5, 8, 9, 16] {
            let mut rec = c.begin();
            rec.row_tiles = true;
            assert!(rec.qmv_int8_dispatch(wt, &bw, 0, &bx, 0, &ya, 0, k as u32, m as u32, nb as u32));
            rec.finish_and_wait().unwrap();
            for t in 0..nb {
                let mut rec = c.begin();
                assert!(rec.qmv_int8_dispatch(wt, &bw, 0, &bx, (t * k) as u64, &yb, (t * m) as u64, k as u32, m as u32, 1));
                rec.finish_and_wait().unwrap();
            }
            let (mut a, mut b) = (vec![0f32; nb * m], vec![0f32; nb * m]);
            c.download(&ya, 0, bytemuck::cast_slice_mut(&mut a)).unwrap();
            c.download(&yb, 0, bytemuck::cast_slice_mut(&mut b)).unwrap();
            assert!(a.iter().any(|v| *v != 0.0), "{wt:?}");
            for i in 0..nb * m {
                assert_eq!(
                    a[i].to_bits(),
                    b[i].to_bits(),
                    "{wt:?} {nb} tokens, value {i}: {} vs {}",
                    a[i],
                    b[i]
                );
            }
        }
    }
}

#[test]
fn vk_matvec_batch_matches_single_bitwise() {
    // Speculative decoding (MTP) verifies drafts with a multi-token matvec; it must reproduce
    // single-token decode exactly or greedy output changes when MTP is on. 3 and 8 tokens cover
    // the 2..=8-token matvec path (batches >= `qmmt_min` = 9 take tiled qmm_q8).
    let c = ctx();
    let (k, m) = (2048usize, 600usize);
    let mut rng = Lcg(77);
    let x: Vec<f32> = (0..8 * k).map(|_| rng.f()).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let ya = c.create_device_buffer((8 * m * 4) as u64).unwrap();
    let yb = c.create_device_buffer((8 * m * 4) as u64).unwrap();
    for (wt, nb) in [
        WType::Q4K,
        WType::Q6K,
        WType::Q8_0,
        WType::IQ2S,
        WType::Q2K,
        WType::PTQ1_0,
        WType::Q2_0,
        WType::BF16,
        WType::F16,
        WType::F32,
    ]
    .into_iter()
    .flat_map(|wt| [(wt, 3usize), (wt, 8)])
    {
        let raw: Vec<u8> = if wt == WType::F32 {
            rand_weights(wt, k, m, &mut rng)
        } else {
            (0..m * wt.row_bytes(k as u32) as usize)
                .map(|_| (rng.next() & 0x3F) as u8)
                .collect()
        };
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        let mut rec = c.begin();
        rec.qmm(wt, &bw, 0, &bx, 0, &ya, 0, k as u32, m as u32, nb as u32);
        rec.finish_and_wait().unwrap();
        for t in 0..nb {
            let mut rec = c.begin();
            rec.qmv(wt, &bw, 0, &bx, (t * k) as u64, &yb, (t * m) as u64, k as u32, m as u32);
            rec.finish_and_wait().unwrap();
        }
        let mut a = vec![0f32; nb * m];
        let mut b = vec![0f32; nb * m];
        c.download(&ya, 0, bytemuck::cast_slice_mut(&mut a)).unwrap();
        c.download(&yb, 0, bytemuck::cast_slice_mut(&mut b)).unwrap();
        for i in 0..nb * m {
            assert!(
                a[i].to_bits() == b[i].to_bits(),
                "{wt:?} batch {nb} idx {i}: batch {} vs single {}",
                a[i],
                b[i]
            );
        }
    }

    // Wide float matrices with few rows (m <= 512, k >= 2048) use 1-WG-per-row kernels in chunks of 4;
    // verify 6-slot decode matches 6x single-token decode bit for bit (Gemma 4 multi-slot parity).
    let (wk, wm, wnb) = (2048usize, 256usize, 6usize);
    let ya_w = c.create_device_buffer((wnb * wm * 4) as u64).unwrap();
    let yb_w = c.create_device_buffer((wnb * wm * 4) as u64).unwrap();
    for wt in [WType::F32, WType::F16, WType::BF16] {
        let raw = rand_weights(wt, wk, wm, &mut rng);
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        let mut rec = c.begin();
        rec.qmm(wt, &bw, 0, &bx, 0, &ya_w, 0, wk as u32, wm as u32, wnb as u32);
        rec.finish_and_wait().unwrap();
        for t in 0..wnb {
            let mut rec = c.begin();
            rec.qmv(wt, &bw, 0, &bx, (t * wk) as u64, &yb_w, (t * wm) as u64, wk as u32, wm as u32);
            rec.finish_and_wait().unwrap();
        }
        let mut a = vec![0f32; wnb * wm];
        let mut b = vec![0f32; wnb * wm];
        c.download(&ya_w, 0, bytemuck::cast_slice_mut(&mut a)).unwrap();
        c.download(&yb_w, 0, bytemuck::cast_slice_mut(&mut b)).unwrap();
        for i in 0..wnb * wm {
            assert!(
                a[i].to_bits() == b[i].to_bits(),
                "wide {wt:?} batch {wnb} idx {i}: batch {} vs single {}",
                a[i],
                b[i]
            );
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_context_init_bench() {
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let c = VkContext::new().expect("vulkan init");
        eprintln!("VkContext::new: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        drop(c);
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_download_bench() {
    let c = ctx();
    let n = 248_320usize;
    let b = c.create_device_buffer((n * 4) as u64).unwrap();
    let mut out = vec![0f32; n];
    c.download(&b, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
    let t = std::time::Instant::now();
    for _ in 0..20 {
        c.download(&b, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
    }
    eprintln!("download {} KiB: {:.3} ms", n * 4 / 1024, t.elapsed().as_secs_f64() * 1e3 / 20.0);
}

#[test]
fn vk_context_create_drop_twice() {
    for _ in 0..2 {
        let tmp = VkContext::new().unwrap();
        assert!(!tmp.device_name().is_empty());
        drop(tmp);
    }
}

#[test]
fn vk_inkling_attn_prefill_matches_batch() {
    let c = ctx();
    let mut rng = Lcg(4242);
    let (nh, nkv, hd, nrel) = (24usize, 8usize, 128usize, 16usize);
    let (pos, n_tok) = (70usize, 50usize);
    for (is_swa, n_extent, n_swa, cap) in [(false, 40usize, 64usize, 0usize), (true, 64, 64, 64 + 16 + 64)] {
        let slots = if is_swa { cap } else { pos + n_tok };
        let mut f = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| rng.f() * s).collect() };
        let q = f(n_tok * nh * hd, 2.5);
        let r = f(n_tok * nh * nrel, 3.0);
        let sk = f(n_tok * nh, 1.0);
        let g = f(n_tok * nh * hd, 2.0);
        let qclip: Vec<f32> = f(nh * hd, 0.5).iter().map(|v| 1.0 + v).collect();
        let rclip: Vec<f32> = f(nh * nrel, 0.5).iter().map(|v| 1.0 + v).collect();
        let rbias = f(n_extent * nrel, 1.0);
        let kv_words = slots * nkv * hd / 2;
        let mk = |rng: &mut Lcg| -> Vec<u32> {
            (0..kv_words)
                .map(|_| {
                    let a = f16::from_f32(rng.f()).to_bits() as u32;
                    let b = f16::from_f32(rng.f()).to_bits() as u32;
                    a | (b << 16)
                })
                .collect()
        };
        let kc = mk(&mut rng);
        let vc = mk(&mut rng);
        let up = |v: &[f32]| {
            let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
            c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
            b
        };
        let (bq, br, bs, bg) = (up(&q), up(&r), up(&sk), up(&g));
        let (bqc, brc, brb) = (up(&qclip), up(&rclip), up(&rbias));
        let bk = c.create_device_buffer((kv_words * 4) as u64).unwrap();
        c.upload(&bk, 0, bytemuck::cast_slice(&kc)).unwrap();
        let bv = c.create_device_buffer((kv_words * 4) as u64).unwrap();
        c.upload(&bv, 0, bytemuck::cast_slice(&vc)).unwrap();
        let n_out = n_tok * nh * hd;
        let bo_a = c.create_device_buffer((n_out * 4) as u64).unwrap();
        let bo_b = c.create_device_buffer((n_out * 4) as u64).unwrap();
        for (flash, bo) in [(true, &bo_a), (false, &bo_b)] {
            let mut rec = c.begin();
            rec.flash_attn = flash;
            rec.inkling_attn_batch(
                &bq,
                &br,
                &bs,
                &bg,
                &bqc,
                &brc,
                &brb,
                &bk,
                &bv,
                bo,
                (0, (nh * hd) as u32),
                (0, (nh * nrel) as u32),
                (0, nh as u32),
                (0, (nh * hd) as u32),
                nh as u32,
                nkv as u32,
                hd as u32,
                nrel as u32,
                n_extent as u32,
                n_swa as u32,
                is_swa,
                cap as u32,
                pos as u32,
                0,
                22.627417,
                8.0,
                0.1,
                8.0,
                n_tok as u32,
            );
            rec.finish_and_wait().unwrap();
        }
        let mut oa = vec![0f32; n_out];
        let mut ob = vec![0f32; n_out];
        c.download(&bo_a, 0, bytemuck::cast_slice_mut(&mut oa)).unwrap();
        c.download(&bo_b, 0, bytemuck::cast_slice_mut(&mut ob)).unwrap();
        let scale = ob.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
        for i in 0..n_out {
            assert!(
                (oa[i] - ob[i]).abs() <= 5e-3 * scale,
                "inkling flash swa={is_swa} idx={i}: {} vs {}",
                oa[i],
                ob[i]
            );
        }
    }
}

#[test]
fn vk_mla_attn_prefill_matches_split() {
    let c = ctx();
    let mut rng = Lcg(31337);
    let (nh, latent, n_rot, nope) = (32usize, 512usize, 64usize, 128usize);
    let key_dim = nope + n_rot;
    let half_hd = (latent + n_rot) / 2;
    for (pos, batch) in [(0usize, 40usize), (300, 24)] {
        let n_keys = pos + batch;
        let ql: Vec<f32> = (0..batch * nh * latent).map(|_| rng.f() * 2.0).collect();
        let qf: Vec<f32> = (0..batch * nh * key_dim).map(|_| rng.f() * 2.0).collect();
        let kv: Vec<u32> = (0..n_keys * half_hd)
            .map(|_| (f16::from_f32(rng.f()).to_bits() as u32) | ((f16::from_f32(rng.f()).to_bits() as u32) << 16))
            .collect();
        let up = |v: &[f32]| {
            let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
            c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
            b
        };
        let (bql, bqf) = (up(&ql), up(&qf));
        let bkv = c.create_device_buffer((kv.len() * 4) as u64).unwrap();
        c.upload(&bkv, 0, bytemuck::cast_slice(&kv)).unwrap();
        let n_out = batch * nh * latent;
        let bo_a = c.create_device_buffer((n_out * 4) as u64).unwrap();
        let bo_b = c.create_device_buffer((n_out * 4) as u64).unwrap();
        for (flash, bo) in [(true, &bo_a), (false, &bo_b)] {
            let mut rec = c.begin();
            rec.flash_attn = flash;
            rec.mla_attn_batch(
                &bql,
                &bqf,
                &bkv,
                bo,
                nh as u32,
                key_dim as u32,
                nope as u32,
                n_rot as u32,
                latent as u32,
                pos as u32,
                0,
                0.07,
                batch as u32,
            );
            rec.finish_and_wait().unwrap();
        }
        let mut oa = vec![0f32; n_out];
        let mut ob = vec![0f32; n_out];
        c.download(&bo_a, 0, bytemuck::cast_slice_mut(&mut oa)).unwrap();
        c.download(&bo_b, 0, bytemuck::cast_slice_mut(&mut ob)).unwrap();
        let scale = ob.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
        for i in 0..n_out {
            assert!(
                (oa[i] - ob[i]).abs() <= 1e-3 * scale,
                "mla flash pos={pos} idx={i}: {} vs {}",
                oa[i],
                ob[i]
            );
        }
    }
}

/// Checking drafts: every row of `mla_attn_rows` is the same bits as that token's own step, also where the split of the
/// context changes from one row to the next (16, 1024 keys) and where the scratch has to be reused.
#[test]
fn vk_mla_attention_rows_match_single_bitwise() {
    let c = ctx();
    let mut rng = Lcg(91);
    let (nh, key_dim, nope, n_rot, latent, rows) = (20usize, 256usize, 192usize, 64usize, 512usize, 8usize);
    let n_keys = 3000usize;
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let ql: Vec<f32> = (0..rows * nh * latent).map(|_| rng.f() * 2.0).collect();
    let qf: Vec<f32> = (0..rows * nh * key_dim).map(|_| rng.f() * 2.0).collect();
    let kv: Vec<u32> = (0..n_keys * (latent + n_rot) / 2)
        .map(|_| (f16::from_f32(rng.f()).to_bits() as u32) | ((f16::from_f32(rng.f()).to_bits() as u32) << 16))
        .collect();
    let bkv = c.create_device_buffer((kv.len() * 4) as u64).unwrap();
    c.upload(&bkv, 0, bytemuck::cast_slice(&kv)).unwrap();
    let (bql, bqf) = (up(&ql), up(&qf));
    let shape = (nh as u32, key_dim as u32, nope as u32, n_rot as u32, latent as u32);
    let (h, kd, np, rot, lat) = shape;
    for pos in [0usize, 5, 13, 200, 1020, 2100, n_keys - rows] {
        let bo = c.create_device_buffer((ql.len() * 4) as u64).unwrap();
        let mut rec = c.begin();
        rec.mla_attn_rows(&bql, &bqf, &bkv, &bo, h, kd, np, rot, lat, pos as u32, 0, 0.07, rows as u32);
        rec.finish_and_wait().unwrap();
        let mut all = vec![0f32; ql.len()];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut all)).unwrap();
        for r in 0..rows {
            let (q1, q2) = (
                up(&ql[r * nh * latent..][..nh * latent]),
                up(&qf[r * nh * key_dim..][..nh * key_dim]),
            );
            let mut rec = c.begin();
            rec.mla_attn(&q1, &q2, &bkv, &bo, h, kd, np, rot, lat, (pos + r) as u32, 0, 0.07);
            rec.finish_and_wait().unwrap();
            let mut one = vec![0f32; nh * latent];
            c.download(&bo, 0, bytemuck::cast_slice_mut(&mut one)).unwrap();
            assert!(one.iter().any(|&v| v != 0.0));
            assert!(one == all[r * nh * latent..][..nh * latent], "pos {pos}, row {r}");
        }
    }
}

/// Unabsorbed MLA prefill (decompressed per-head K nope / V + the cache's rope keys) against a CPU reference, in one
/// key range and in several (state carried between ranges), with a query block crossing the 64-row boundary.
#[test]
fn vk_mla_mha_prefill_matches_reference() {
    let c = ctx();
    if !c.begin().has_mla_mha_prefill() {
        eprintln!("skipping: no mixed-float dot");
        return;
    }
    // Xing's shape (nope and value 128) and GLM-4.7-Flash's (192 and 256).
    mla_mha_prefill_case(&c, 8, 128, 128);
    mla_mha_prefill_case(&c, 20, 192, 256);
}

fn mla_mha_prefill_case(c: &Arc<VkContext>, nh: usize, nope: usize, vdim: usize) {
    let kdim = nope + 64;
    let mut rng = Lcg(4242);
    let (pos, batch) = (300usize, 70usize);
    let n_keys = pos + batch;
    let kq_scale = 0.09f32;
    // Cache rows: 512 latent + 64 rope, f16.
    let cache: Vec<f32> = (0..n_keys * 576).map(|_| f16::from_f32(rng.f()).to_f32()).collect();
    let kv: Vec<u32> = cache
        .chunks(2)
        .map(|p| (f16::from_f32(p[0]).to_bits() as u32) | ((f16::from_f32(p[1]).to_bits() as u32) << 16))
        .collect();
    let kd: Vec<f32> = (0..n_keys * nh * nope).map(|_| rng.f()).collect();
    let vd: Vec<f32> = (0..n_keys * nh * vdim).map(|_| rng.f()).collect();
    let qf: Vec<f32> = (0..batch * nh * kdim).map(|_| rng.f() * 2.0).collect();
    let rf = |v: f32| f16::from_f32(v).to_f32();
    let mut want = vec![0f32; batch * nh * vdim];
    for t in 0..batch {
        for h in 0..nh {
            let q = &qf[(t * nh + h) * kdim..][..kdim];
            let scores: Vec<f64> = (0..=pos + t)
                .map(|k| {
                    let kn = &kd[(k * nh + h) * nope..][..nope];
                    let kr = &cache[k * 576 + 512..][..64];
                    let mut s = 0f64;
                    for d in 0..nope {
                        s += (rf(q[d] * kq_scale) * rf(kn[d])) as f64;
                    }
                    for d in 0..64 {
                        s += (rf(q[nope + d] * kq_scale) * kr[d]) as f64;
                    }
                    s
                })
                .collect();
            let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f64 = w.iter().sum();
            for d in 0..vdim {
                let v: f64 = w.iter().enumerate().map(|(k, p)| p * rf(vd[(k * nh + h) * vdim + d]) as f64).sum();
                want[(t * nh + h) * vdim + d] = (v / sum) as f32;
            }
        }
    }
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let bqf = up(&qf);
    let bkv = c.create_device_buffer((kv.len() * 4) as u64).unwrap();
    c.upload(&bkv, 0, bytemuck::cast_slice(&kv)).unwrap();
    let bo = c.create_device_buffer((batch * nh * vdim * 4) as u64).unwrap();
    let bml = c.create_device_buffer((batch * nh * 2 * 4) as u64).unwrap();
    for range in [n_keys.next_multiple_of(16), 128, 48] {
        // Each range's decompressed rows, as the engine's matmuls leave them (from the range's first key).
        let parts: Vec<(usize, usize, Buffer, Buffer)> = (0..n_keys)
            .step_by(range)
            .map(|k_lo| {
                let n = range.min(n_keys - k_lo);
                (
                    k_lo,
                    n,
                    up(&kd[k_lo * nh * nope..(k_lo + n) * nh * nope]),
                    up(&vd[k_lo * nh * vdim..(k_lo + n) * nh * vdim]),
                )
            })
            .collect();
        let mut rec = c.begin();
        for (k_lo, n, bk, bv) in &parts {
            let (k_lo, n) = (*k_lo, *n);
            if vdim == 256 {
                rec.mla_mha_prefill_256(
                    &bqf,
                    &bkv,
                    bk,
                    bv,
                    &bo,
                    &bml,
                    nh as u32,
                    0,
                    pos as u32,
                    batch as u32,
                    k_lo as u32,
                    n as u32,
                    k_lo == 0,
                    k_lo + n >= n_keys,
                    kq_scale,
                );
            } else {
                rec.mla_mha_prefill(
                    &bqf,
                    &bkv,
                    bk,
                    bv,
                    &bo,
                    &bml,
                    nh as u32,
                    0,
                    pos as u32,
                    batch as u32,
                    k_lo as u32,
                    n as u32,
                    k_lo == 0,
                    k_lo + n >= n_keys,
                    kq_scale,
                );
            }
            rec.barrier();
        }
        rec.finish_and_wait().unwrap();
        let mut got = vec![0f32; want.len()];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
        for i in 0..want.len() {
            assert!(
                (got[i] - want[i]).abs() <= 4e-3 * scale,
                "mla mha nope={nope} range={range} idx={i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_mla_attn_prefill_bench() {
    let c = ctx();
    let mut rng = Lcg(31337);
    let (nh, latent, n_rot, nope) = (32usize, 512usize, 64usize, 128usize);
    let key_dim = nope + n_rot;
    let half_hd = (latent + n_rot) / 2;
    let (pos, batch) = (4096usize, 512usize);
    let n_keys = pos + batch;
    let ql: Vec<f32> = (0..batch * nh * latent).map(|_| rng.f() * 2.0).collect();
    let qf: Vec<f32> = (0..batch * nh * key_dim).map(|_| rng.f() * 2.0).collect();
    let kv: Vec<u32> = (0..n_keys * half_hd)
        .map(|_| (f16::from_f32(rng.f()).to_bits() as u32) | ((f16::from_f32(rng.f()).to_bits() as u32) << 16))
        .collect();
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let (bql, bqf) = (up(&ql), up(&qf));
    let bkv = c.create_device_buffer((kv.len() * 4) as u64).unwrap();
    c.upload(&bkv, 0, bytemuck::cast_slice(&kv)).unwrap();
    let bo = c.create_device_buffer((batch * nh * latent * 4) as u64).unwrap();

    let run = |iters: usize| {
        let mut rec = c.begin();
        for _ in 0..iters {
            rec.mla_attn_batch(
                &bql,
                &bqf,
                &bkv,
                &bo,
                nh as u32,
                key_dim as u32,
                nope as u32,
                n_rot as u32,
                latent as u32,
                pos as u32,
                0,
                0.07,
                batch as u32,
            );
        }
        rec.finish_and_wait().unwrap();
    };
    run(2); // warmup
    let iters = 20;
    let t0 = std::time::Instant::now();
    run(iters);
    let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!("mla_attn_prefill (pos={pos}, batch={batch}, nh={nh}): {ms:.3} ms/call");
}

/// The unabsorbed kernel at vk_mla_attn_prefill_bench's shape, in 4096-key ranges (the engine's scratch size).
#[test]
#[ignore = "benchmark"]
fn vk_mla_mha_prefill_bench() {
    let c = ctx();
    if !c.begin().has_mla_mha_prefill() {
        return;
    }
    mla_mha_prefill_bench_case(&c, 32, 128, 128);
    mla_mha_prefill_bench_case(&c, 20, 192, 256);
}

fn mla_mha_prefill_bench_case(c: &Arc<VkContext>, nh: usize, nope: usize, vdim: usize) {
    let mut rng = Lcg(31337);
    let (pos, batch, range) = (4096usize, 512usize, 4096usize);
    let n_keys = pos + batch;
    let kv: Vec<u32> = (0..n_keys * 288)
        .map(|_| (f16::from_f32(rng.f()).to_bits() as u32) | ((f16::from_f32(rng.f()).to_bits() as u32) << 16))
        .collect();
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let bkv = c.create_device_buffer((kv.len() * 4) as u64).unwrap();
    c.upload(&bkv, 0, bytemuck::cast_slice(&kv)).unwrap();
    let bqf = up(&(0..batch * nh * (nope + 64)).map(|_| rng.f() * 2.0).collect::<Vec<_>>());
    let bk = up(&(0..range * nh * nope).map(|_| rng.f()).collect::<Vec<_>>());
    let bv = up(&(0..range * nh * vdim).map(|_| rng.f()).collect::<Vec<_>>());
    let bo = c.create_device_buffer((batch * nh * vdim * 4) as u64).unwrap();
    let bml = c.create_device_buffer((batch * nh * 2 * 4) as u64).unwrap();
    let run = |iters: usize| {
        let mut rec = c.begin();
        for _ in 0..iters {
            let mut k_lo = 0;
            while k_lo < n_keys {
                let n = range.min(n_keys - k_lo);
                let run = if vdim == 256 {
                    crate::Recorder::mla_mha_prefill_256
                } else {
                    crate::Recorder::mla_mha_prefill
                };
                run(
                    &mut rec,
                    &bqf,
                    &bkv,
                    &bk,
                    &bv,
                    &bo,
                    &bml,
                    nh as u32,
                    0,
                    pos as u32,
                    batch as u32,
                    k_lo as u32,
                    n as u32,
                    k_lo == 0,
                    k_lo + n >= n_keys,
                    0.07,
                );
                rec.barrier();
                k_lo += n;
            }
        }
        rec.finish_and_wait().unwrap();
    };
    run(2);
    let iters = 20;
    let t0 = std::time::Instant::now();
    run(iters);
    let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!("mla_mha_prefill {nope}/{vdim} (pos={pos}, batch={batch}, nh={nh}, ranges of {range}): {ms:.3} ms/call");
}

/// Softmax router with renormalized top-k weights (Qwen3-MoE), batch of 3 tokens, against a CPU reference.
#[test]
fn vk_moe_topk_softmax_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(31337);
    let (nexp, nused, batch) = (128usize, 8usize, 3usize);
    let logits: Vec<f32> = (0..nexp * batch).map(|_| rng.f() * 4.0).collect();
    let b_lg = c.create_device_buffer((logits.len() * 4) as u64).unwrap();
    let b_ids = c.create_device_buffer((nused * batch * 4) as u64).unwrap();
    let b_wts = c.create_device_buffer((nused * batch * 4) as u64).unwrap();
    c.upload(&b_lg, 0, bytemuck::cast_slice(&logits)).unwrap();
    let mut rec = c.begin();
    rec.moe_topk_softmax_batch(&b_lg, &b_ids, &b_wts, nexp as u32, nused as u32, 1.0, None, batch as u32);
    rec.finish_and_wait().unwrap();
    let mut ids = vec![0u32; nused * batch];
    let mut wts = vec![0f32; nused * batch];
    c.download(&b_ids, 0, bytemuck::cast_slice_mut(&mut ids)).unwrap();
    c.download(&b_wts, 0, bytemuck::cast_slice_mut(&mut wts)).unwrap();
    for t in 0..batch {
        let l = &logits[t * nexp..(t + 1) * nexp];
        let mx = l.iter().cloned().fold(f32::MIN, f32::max);
        let z: f32 = l.iter().map(|&v| (v - mx).exp()).sum();
        let mut idx: Vec<usize> = (0..nexp).collect();
        idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        idx.truncate(nused);
        let wsum: f32 = idx.iter().map(|&e| (l[e] - mx).exp() / z).sum();
        for k in 0..nused {
            assert_eq!(ids[t * nused + k], idx[k] as u32, "token {t} id[{k}]");
            let want = (l[idx[k]] - mx).exp() / z / wsum;
            assert!(
                (wts[t * nused + k] - want).abs() < 1e-5,
                "token {t} w[{k}]: {} vs {want}",
                wts[t * nused + k]
            );
        }
    }
}

/// Qwen4 indexer: block pooling (mean, RMS norm, partial rotary) and per-token top-k block selection against CPU.
#[test]
fn vk_qwen4_indexer_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(2024);
    let (dim, nih, kpool, top, n_rot) = (128usize, 4usize, 4usize, 16usize, 64usize);
    let (pos0, batch) = (200usize, 5usize);
    let n_pos = pos0 + batch;
    let (base, eps) = (1.0e7f32, 1e-6f32);
    let raw: Vec<f32> = (0..n_pos * dim).map(|_| rng.f()).collect();
    let w: Vec<f32> = (0..dim).map(|_| 0.5 + rng.f().abs()).collect();
    let n_blocks = n_pos / kpool;
    let b_raw = c.create_device_buffer((raw.len() * 4) as u64).unwrap();
    let b_w = c.create_device_buffer((dim * 4) as u64).unwrap();
    let b_pool = c.create_device_buffer((n_blocks * dim * 4) as u64).unwrap();
    c.upload(&b_raw, 0, bytemuck::cast_slice(&raw)).unwrap();
    c.upload(&b_w, 0, bytemuck::cast_slice(&w)).unwrap();
    let pos3: Vec<i32> = (0..n_pos as i32).flat_map(|p| [p, p, p]).collect();
    let b_pos3 = c.create_device_buffer((pos3.len() * 4) as u64).unwrap();
    c.upload(&b_pos3, 0, bytemuck::cast_slice(&pos3)).unwrap();
    let mut rec = c.begin();
    rec.idx_pool(
        &b_raw,
        &b_w,
        &b_pool,
        &b_pos3,
        0,
        n_blocks as u32,
        kpool as u32,
        dim as u32,
        n_rot as u32,
        base,
        eps,
        [11, 11, 10],
    );
    rec.finish_and_wait().unwrap();
    let mut pooled = vec![0f32; n_blocks * dim];
    c.download(&b_pool, 0, bytemuck::cast_slice_mut(&mut pooled)).unwrap();
    for b in 0..n_blocks {
        let mut mean = vec![0f32; dim];
        for m in 0..kpool {
            for d in 0..dim {
                mean[d] += raw[(b * kpool + m) * dim + d] / kpool as f32;
            }
        }
        let ss: f32 = mean.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let sc = 1.0 / (ss + eps).sqrt();
        let mut v: Vec<f32> = (0..dim).map(|d| mean[d] * sc * w[d]).collect();
        let half = n_rot / 2;
        for i in 0..half {
            let theta = (b * kpool) as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
            let (s, co) = theta.sin_cos();
            let (x0, x1) = (v[i], v[i + half]);
            v[i] = x0 * co - x1 * s;
            v[i + half] = x0 * s + x1 * co;
        }
        for d in 0..dim {
            assert!(
                (pooled[b * dim + d] - v[d]).abs() < 2e-3,
                "block {b} dim {d}: {} vs {}",
                pooled[b * dim + d],
                v[d]
            );
        }
    }

    // Multimodal rotation: a different (t, h, w) triple per position; each rotation pair picks its component.
    let pos3m: Vec<i32> = (0..n_pos as i32).flat_map(|p| [p, p + 7, p + 13]).collect();
    c.upload(&b_pos3, 0, bytemuck::cast_slice(&pos3m)).unwrap();
    let mut rec = c.begin();
    rec.idx_pool(
        &b_raw,
        &b_w,
        &b_pool,
        &b_pos3,
        0,
        n_blocks as u32,
        kpool as u32,
        dim as u32,
        n_rot as u32,
        base,
        eps,
        [11, 11, 10],
    );
    rec.finish_and_wait().unwrap();
    let mut pooled_m = vec![0f32; n_blocks * dim];
    c.download(&b_pool, 0, bytemuck::cast_slice_mut(&mut pooled_m)).unwrap();
    for b in [0usize, 5, 17, n_blocks - 1] {
        let mut mean = vec![0f32; dim];
        for m in 0..kpool {
            for d in 0..dim {
                mean[d] += raw[(b * kpool + m) * dim + d] / kpool as f32;
            }
        }
        let ss: f32 = mean.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let sc = 1.0 / (ss + eps).sqrt();
        let mut v: Vec<f32> = (0..dim).map(|d| mean[d] * sc * w[d]).collect();
        let half = n_rot / 2;
        let p0 = (b * kpool) as i32;
        for i in 0..half {
            let comp = if i % 3 == 1 && i < 33 {
                Some(p0 + 7)
            } else if i % 3 == 2 && i < 30 {
                Some(p0 + 13)
            } else if i % 3 == 0 && i < 33 {
                Some(p0)
            } else {
                None
            };
            let theta = comp.unwrap_or(0) as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
            let (s, co) = theta.sin_cos();
            let (x0, x1) = (v[i], v[i + half]);
            v[i] = x0 * co - x1 * s;
            v[i + half] = x0 * s + x1 * co;
        }
        for d in 0..dim {
            assert!(
                (pooled_m[b * dim + d] - v[d]).abs() < 3e-3,
                "mrope block {b} dim {d}: {} vs {}",
                pooled_m[b * dim + d],
                v[d]
            );
        }
    }

    // Selection: duplicate some pooled rows so equal scores are chosen by lowest block index.
    let mut pooled2 = pooled.clone();
    for (dst, src) in [(40usize, 3usize), (41, 3), (42, 7)] {
        let row: Vec<f32> = pooled2[src * dim..(src + 1) * dim].to_vec();
        pooled2[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
    }
    let q: Vec<f32> = (0..batch * nih * dim).map(|_| rng.f()).collect();
    let stride = n_blocks + 8;
    let b_p2 = c.create_device_buffer((pooled2.len() * 4) as u64).unwrap();
    let b_q = c.create_device_buffer((q.len() * 4) as u64).unwrap();
    let b_score = c.create_device_buffer((batch * stride * 4) as u64).unwrap();
    let b_ids = c.create_device_buffer((batch * top * 4) as u64).unwrap();
    let b_cnt = c.create_device_buffer((batch * 4) as u64).unwrap();
    c.upload(&b_p2, 0, bytemuck::cast_slice(&pooled2)).unwrap();
    c.upload(&b_q, 0, bytemuck::cast_slice(&q)).unwrap();
    let wscale = 1.0 / (dim as f32).sqrt();
    let mut rec = c.begin();
    rec.idx_topk(
        &b_q,
        &b_p2,
        &b_score,
        &b_ids,
        &b_cnt,
        pos0 as u32,
        kpool as u32,
        top as u32,
        nih as u32,
        dim as u32,
        stride as u32,
        wscale,
        batch as u32,
    );
    rec.finish_and_wait().unwrap();
    let mut ids = vec![0u32; batch * top];
    let mut cnt = vec![0u32; batch];
    c.download(&b_ids, 0, bytemuck::cast_slice_mut(&mut ids)).unwrap();
    c.download(&b_cnt, 0, bytemuck::cast_slice_mut(&mut cnt)).unwrap();
    for t in 0..batch {
        let nv = (pos0 + t + 1) / kpool;
        let mut score: Vec<(f32, usize)> = (0..nv)
            .map(|b| {
                let mut s = 0f32;
                for h in 0..nih {
                    let d: f32 = (0..dim).map(|k| q[(t * nih + h) * dim + k] * pooled2[b * dim + k]).sum();
                    s += d.max(0.0) * wscale;
                }
                (s, b)
            })
            .collect();
        score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        score.truncate(top);
        let mut want: Vec<u32> = score.iter().map(|&(_, b)| b as u32).collect();
        want.sort_unstable();
        let n = cnt[t] as usize;
        let mut got: Vec<u32> = ids[t * top..t * top + n].to_vec();
        got.sort_unstable();
        assert_eq!(got, want, "token {t} selection");
    }
}

/// The selection `idx_topk` makes, in its order: the blocks above the `top`-th largest score by index, then the lowest
/// blocks at that score.
fn idx_topk_cpu(score: &[f32], top: usize) -> Vec<u32> {
    if score.len() <= top {
        return (0..score.len() as u32).collect();
    }
    let mut sorted = score.to_vec();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let key = sorted[top - 1];
    let (mut ids, mut ties) = (Vec::new(), Vec::new());
    for (b, s) in score.iter().enumerate() {
        match s.total_cmp(&key) {
            std::cmp::Ordering::Greater => ids.push(b as u32),
            std::cmp::Ordering::Equal => ties.push(b as u32),
            std::cmp::Ordering::Less => {}
        }
    }
    ids.extend(ties);
    ids.truncate(top);
    ids
}

/// `idx_topk` and `idx_topk_signed` on prepared scores, from 1 to 131072 blocks: the ids of the CPU selection in the same
/// order, the same counts, and nothing written outside the token's rows.
#[test]
fn vk_idx_topk_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(1919);
    // Token t sees nv0 + t blocks (one position per block); its output is row tok_off + t.
    let (rows, tok_off) = (3usize, 2usize);
    let out_rows = tok_off + rows + 1;
    let mk = |n: usize| c.create_device_buffer((n * 4) as u64).unwrap();
    for nv0 in [1usize, 255, 256, 257, 511, 512, 513, 2049, 28_906, 131_070] {
        let stride = nv0 + rows;
        let b_score = mk(rows * stride);
        for pattern in 0..9 {
            let score: Vec<f32> = (0..rows * stride)
                .map(|i| match pattern {
                    0 => rng.f().abs() * 3.0,
                    // As the indexer's sums of clipped products: many zeros.
                    1 => rng.f().max(0.0),
                    2 => 0.0,
                    3 => 1.5,
                    // Ties across the threshold.
                    4 => (rng.next() % 8) as f32 * 0.25,
                    // Fewer positive scores than blocks to keep.
                    5 => ((i % stride) % 97 == 5) as u32 as f32,
                    6 => (i % stride) as f32,
                    // Neighbouring floats, which only the last radix passes tell apart.
                    7 => f32::from_bits(1.0f32.to_bits() + rng.next() % 700),
                    // Any finite positive float: all buckets of every pass.
                    _ => f32::from_bits(rng.next() % 0x7f80_0000),
                })
                .collect();
            // The same scores, some of them negative, and their keys as `idx_score_signed` writes them.
            let mixed: Vec<f32> = score
                .iter()
                .enumerate()
                .map(|(i, &s)| if pattern == 3 || i % 5 < 3 { -s } else { s })
                .collect();
            let keys = mixed.iter().map(|s| s.to_bits());
            let keys: Vec<u32> = keys.map(|u| if u >> 31 != 0 { !u } else { u | 0x8000_0000 }).collect();
            let plain: Vec<u32> = score.iter().map(|s| s.to_bits()).collect();
            let p = &c.pipelines;
            for (pipe, score, bits, large_top) in [(&p.idx_topk, &score, &plain, 512usize), (&p.idx_topk_signed, &mixed, &keys, 2048)] {
                c.upload(&b_score, 0, bytemuck::cast_slice(bits)).unwrap();
                let (small, large) = ([2048usize, 512, 16, 1], [large_top]);
                let tops: &[usize] = if nv0 <= 2049 { &small } else { &large };
                for &top in tops {
                    let (b_ids, b_cnt) = (mk(out_rows * top), mk(out_rows));
                    let mut ids = vec![u32::MAX; out_rows * top];
                    let mut cnt = vec![u32::MAX; out_rows];
                    c.upload(&b_ids, 0, bytemuck::cast_slice(&ids)).unwrap();
                    c.upload(&b_cnt, 0, bytemuck::cast_slice(&cnt)).unwrap();
                    let (mut want_ids, mut want_cnt) = (ids.clone(), cnt.clone());
                    for t in 0..rows {
                        let sel = idx_topk_cpu(&score[t * stride..t * stride + nv0 + t], top);
                        want_cnt[tok_off + t] = sel.len() as u32;
                        want_ids[(tok_off + t) * top..][..sel.len()].copy_from_slice(&sel);
                    }
                    let pc = [nv0 as u32 - 1, 1, top as u32, 4, 128, stride as u32, 0, tok_off as u32];
                    let mut rec = c.begin();
                    rec.dispatch_raw(
                        pipe,
                        &[b_score.buf, b_score.buf, b_score.buf, b_ids.buf, b_cnt.buf],
                        bytemuck::cast_slice(&pc),
                        rows as u32,
                        1,
                        1,
                    );
                    rec.finish_and_wait().unwrap();
                    c.download(&b_ids, 0, bytemuck::cast_slice_mut(&mut ids)).unwrap();
                    c.download(&b_cnt, 0, bytemuck::cast_slice_mut(&mut cnt)).unwrap();
                    let what = format!("{}, {nv0} blocks, pattern {pattern}, top {top}", pipe.name);
                    assert_eq!(cnt, want_cnt, "{what}: counts");
                    assert!(ids == want_ids, "{what}: ids");
                }
            }
        }
    }
}

/// Qwen4 sparse attention with every block selected equals dense attention over the same Q8 KV cache.
#[test]
fn vk_qwen4_attn_sparse_all_blocks_equals_dense() {
    let c = ctx();
    if !c.has_fp16() {
        return;
    }
    let mut rng = Lcg(77);
    let (nh, nkv, hd, kpool) = (16usize, 2usize, 256usize, 4usize);
    let (pos0, batch) = (61usize, 6usize);
    let n_pos = pos0 + batch;
    let n_pages = n_pos.div_ceil(16) + 1;
    let kv_dim = nkv * hd;
    let page_words = kv_page_words(nkv, hd);
    let k: Vec<f32> = (0..n_pos * kv_dim).map(|_| rng.f()).collect();
    let v: Vec<f32> = (0..n_pos * kv_dim).map(|_| rng.f()).collect();
    let q: Vec<f32> = (0..batch * nh * hd).map(|_| rng.f()).collect();
    let pt: Vec<u32> = (0..n_pages as u32).collect();
    let mk = |n: usize| c.create_device_buffer((n * 4) as u64).unwrap();
    let (b_k, b_v, b_q, b_pt) = (mk(k.len()), mk(v.len()), mk(q.len()), mk(pt.len()));
    // Attention rotates its queries in place under the Hadamard layouts, so each call gets its own.
    let b_q2 = mk(q.len());
    c.upload(&b_q2, 0, bytemuck::cast_slice(&q)).unwrap();
    let b_kv = mk(n_pages * page_words);
    let (b_dense, b_sparse) = (mk(batch * nh * hd), mk(batch * nh * hd));
    let top = 64usize;
    let b_ids = mk(batch * top);
    let b_cnt = mk(batch);
    c.upload(&b_k, 0, bytemuck::cast_slice(&k)).unwrap();
    c.upload(&b_v, 0, bytemuck::cast_slice(&v)).unwrap();
    c.upload(&b_q, 0, bytemuck::cast_slice(&q)).unwrap();
    c.upload(&b_pt, 0, bytemuck::cast_slice(&pt)).unwrap();
    let mut ids = vec![0u32; batch * top];
    let mut cnt = vec![0u32; batch];
    for t in 0..batch {
        let nv = (pos0 + t + 1) / kpool;
        cnt[t] = nv as u32;
        for b in 0..nv {
            ids[t * top + b] = (nv - 1 - b) as u32; // order must not matter
        }
    }
    c.upload(&b_ids, 0, bytemuck::cast_slice(&ids)).unwrap();
    c.upload(&b_cnt, 0, bytemuck::cast_slice(&cnt)).unwrap();
    let mut rec = c.begin();
    rec.kv_write_batch(&b_k, 0, &b_v, 0, &b_kv, 0, &b_pt, 0, 0, kv_dim as u32, hd as u32, n_pos as u32);
    rec.barrier();
    rec.attention_batch(
        &b_q,
        0,
        &b_kv,
        0,
        &b_pt,
        0,
        &b_dense,
        0,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos0 as u32,
        0,
        batch as u32,
    );
    rec.attn_sparse(
        &b_q2,
        &b_kv,
        0,
        &b_pt,
        &b_ids,
        &b_cnt,
        &b_sparse,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos0 as u32,
        kpool as u32,
        top as u32,
        1.0 / (hd as f32).sqrt(),
        batch as u32,
    );
    rec.finish_and_wait().unwrap();
    let mut dense = vec![0f32; batch * nh * hd];
    let mut sparse = vec![0f32; batch * nh * hd];
    c.download(&b_dense, 0, bytemuck::cast_slice_mut(&mut dense)).unwrap();
    c.download(&b_sparse, 0, bytemuck::cast_slice_mut(&mut sparse)).unwrap();
    let err = dense.iter().zip(&sparse).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err < 2e-3, "max abs difference {err}");
}

/// RBA GPU bank (`rba_resolve` + `rba_admit`) feeding `attn_sparse` is bit-identical to reading
/// `kv_cold` directly, even under forced eviction, dirty-page updates, and rollback invalidation.
#[test]
fn vk_rba_bank_matches_direct_attn_sparse_bit_exact() {
    let c = ctx();
    if !c.has_fp16() {
        return;
    }
    let mut rng = Lcg(91);
    let (nh, nkv, hd, kpool) = (16usize, 2usize, 256usize, 4usize);
    let n_pos = 400usize; // 25 pages; bank holds only 12 pages -> forces heavy eviction!
    let n_pages = n_pos.div_ceil(16) + 1;
    let n_slots = 12usize;
    let kv_dim = nkv * hd;
    let page_words = kv_page_words(nkv, hd);
    let page_vec4 = (page_words / 4) as u32;
    let k: Vec<f32> = (0..n_pos * kv_dim).map(|_| rng.f()).collect();
    let v: Vec<f32> = (0..n_pos * kv_dim).map(|_| rng.f()).collect();
    let q: Vec<f32> = (0..2 * nh * hd).map(|_| rng.f()).collect();
    let pt_id: Vec<u32> = (0..n_pages as u32).collect();

    let mk = |n: usize| c.create_device_buffer((n * 4) as u64).unwrap();
    let b_kv_cold = c.create_gtt_buffer((n_pages * page_words * 4) as u64).unwrap();
    let b_kv_bank = mk(n_slots * page_words);
    let b_pt_id = mk(n_pages);
    let b_pt_vram = mk(n_pages);
    let b_state = mk(4 + 2 * n_slots);
    let b_misses = mk(1 + 2 * n_slots);
    let b_k = mk(k.len());
    let b_v = mk(v.len());
    let b_q = mk(q.len());
    let b_out_ref = mk(2 * nh * hd);
    let b_out_rba = mk(2 * nh * hd);
    let top = 16usize;
    let b_ids = mk(2 * top);
    let b_cnt = mk(2);

    c.upload(&b_k, 0, bytemuck::cast_slice(&k)).unwrap();
    c.upload(&b_v, 0, bytemuck::cast_slice(&v)).unwrap();
    c.upload(&b_q, 0, bytemuck::cast_slice(&q)).unwrap();
    c.upload(&b_pt_id, 0, bytemuck::cast_slice(&pt_id)).unwrap();
    c.upload(&b_pt_vram, 0, bytemuck::cast_slice(&vec![u32::MAX; n_pages])).unwrap();
    c.upload(&b_state, 0, bytemuck::cast_slice(&vec![0u32; 4 + 2 * n_slots])).unwrap();

    // Populate first 380 tokens in kv_cold.
    let mut rec = c.begin();
    rec.kv_write_batch(&b_k, 0, &b_v, 0, &b_kv_cold, 0, &b_pt_id, 0, 0, kv_dim as u32, hd as u32, 380);
    rec.finish_and_wait().unwrap();

    let scale = 1.0 / (hd as f32).sqrt();
    // Run 5 decode steps across disjoint and overlapping page sets to exercise cold misses,
    // full cache hits, dirty-page in-place refreshes, and heavy LRU evictions (n_slots = 12).
    let steps: &[(usize, &[u32])] = &[
        (380, &[0, 1, 4, 8, 12, 16, 20, 24]),             // 7 unique cold pages + dirty page 23
        (381, &[0, 1, 4, 8, 12, 16, 20, 24]),             // 100% hit + dirty refresh of page 23!
        (382, &[40, 44, 48, 52, 56, 60, 64, 68, 72, 76]), // 10 new pages -> forces eviction
        (383, &[0, 4, 40, 44, 80, 84, 88, 92]),           // mixed hits + misses, n_tail == 0 on page 23
        (384, &[0, 4, 40, 44, 80, 84, 88, 92, 95]),       // reads block 95 (page 23) written on previous step!
    ];
    for &(pos, blks) in steps {
        let mut ids = vec![0u32; 2 * top];
        ids[..blks.len()].copy_from_slice(blks);
        c.upload(&b_ids, 0, bytemuck::cast_slice(&ids)).unwrap();
        c.upload(&b_cnt, 0, bytemuck::cast_slice(&[blks.len() as u32, 0u32])).unwrap();

        let dirty = (pos >> 4) as u32;
        let mut rec = c.begin();
        rec.kv_write(
            &b_k,
            (pos * kv_dim) as u64,
            &b_v,
            (pos * kv_dim) as u64,
            &b_kv_cold,
            0,
            &b_pt_id,
            0,
            pos as u32,
            kv_dim as u32,
            hd as u32,
        );
        rec.barrier();
        rec.rba_resolve(
            &b_ids,
            &b_cnt,
            &b_pt_vram,
            &b_state,
            &b_misses,
            pos as u32,
            1,
            kpool as u32,
            top as u32,
            n_slots as u32,
            n_pages as u32,
            dirty,
            dirty,
        );
        rec.barrier();
        rec.rba_admit(&b_misses, &b_kv_cold, &b_kv_bank, page_vec4, n_slots as u32);
        rec.barrier();
        rec.attn_sparse(
            &b_q,
            &b_kv_cold,
            0,
            &b_pt_id,
            &b_ids,
            &b_cnt,
            &b_out_ref,
            nh as u32,
            nkv as u32,
            hd as u32,
            pos as u32,
            kpool as u32,
            top as u32,
            scale,
            1,
        );
        rec.attn_sparse(
            &b_q,
            &b_kv_bank,
            0,
            &b_pt_vram,
            &b_ids,
            &b_cnt,
            &b_out_rba,
            nh as u32,
            nkv as u32,
            hd as u32,
            pos as u32,
            kpool as u32,
            top as u32,
            scale,
            1,
        );
        rec.finish_and_wait().unwrap();

        let mut o_ref = vec![0f32; nh * hd];
        let mut o_rba = vec![0f32; nh * hd];
        c.download(&b_out_ref, 0, bytemuck::cast_slice_mut(&mut o_ref)).unwrap();
        c.download(&b_out_rba, 0, bytemuck::cast_slice_mut(&mut o_rba)).unwrap();
        assert_eq!(o_ref, o_rba, "RBA bank output diverged from direct kv_cold at pos {pos}");
    }

    // Verify rollback invalidation clears pages >= 15 and keeps pages < 15 mapped.
    let mut rec = c.begin();
    rec.rba_invalidate(&b_pt_vram, &b_state, 15, n_slots as u32, n_pages as u32);
    rec.finish_and_wait().unwrap();
    let mut pt_after = vec![0u32; n_pages];
    c.download(&b_pt_vram, 0, bytemuck::cast_slice_mut(&mut pt_after)).unwrap();
    for (pg, &slot) in pt_after.iter().enumerate().skip(15) {
        assert_eq!(slot, u32::MAX, "page {pg} should be invalidated");
    }
    assert!(pt_after[..15].iter().any(|&s| s != u32::MAX), "lower pages should remain warm");

    // Verify sub-sliced prefill RBA (`rba_resolve_at` + `attn_sparse_rba_from`) under heavy bank
    // overflow: 4 bank slots over 16 distinct pages across 8 tokens (2 slices of 4) must be bit-exact!
    let tiny_slots = 4usize;
    let b_tiny_bank = mk(tiny_slots * page_words);
    let b_tiny_pt = mk(n_pages);
    let b_tiny_state = mk(4 + 2 * tiny_slots);
    let b_tiny_misses = mk(1 + 2 * tiny_slots);
    c.upload(&b_tiny_pt, 0, bytemuck::cast_slice(&vec![u32::MAX; n_pages])).unwrap();
    c.upload(&b_tiny_state, 0, bytemuck::cast_slice(&vec![0u32; 4 + 2 * tiny_slots]))
        .unwrap();

    let batch8 = 8usize;
    let pos8 = 360usize;
    let q8: Vec<f32> = (0..batch8 * nh * hd).map(|_| rng.f()).collect();
    let b_q8 = mk(q8.len());
    let b_o8_ref = mk(q8.len());
    let b_o8_rba = mk(q8.len());
    let top64 = 64usize; // 64 * 4 = 256 bytes per row -> aligned for dispatch_at!
    let b_ids8 = mk(batch8 * top64);
    let b_cnt8 = mk(batch8);
    let mut ids8 = vec![0u32; batch8 * top64];
    let mut cnt8 = vec![0u32; batch8];
    for t in 0..batch8 {
        cnt8[t] = 16;
        for j in 0..16 {
            ids8[t * top64 + j] = ((j * 4) + (t % 4)) as u32; // 16 distinct pages > 4 slots!
        }
    }
    c.upload(&b_q8, 0, bytemuck::cast_slice(&q8)).unwrap();
    c.upload(&b_ids8, 0, bytemuck::cast_slice(&ids8)).unwrap();
    c.upload(&b_cnt8, 0, bytemuck::cast_slice(&cnt8)).unwrap();

    let mut rec = c.begin();
    rec.attn_sparse(
        &b_q8,
        &b_kv_cold,
        0,
        &b_pt_id,
        &b_ids8,
        &b_cnt8,
        &b_o8_ref,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos8 as u32,
        kpool as u32,
        top64 as u32,
        scale,
        batch8 as u32,
    );
    for sub in (0..batch8 as u32).step_by(4) {
        rec.rba_resolve_at(
            &b_ids8,
            &b_cnt8,
            &b_tiny_pt,
            &b_tiny_state,
            &b_tiny_misses,
            pos8 as u32 + sub,
            sub,
            4,
            kpool as u32,
            top64 as u32,
            tiny_slots as u32,
            n_pages as u32,
            1,
            0,
        );
        rec.barrier();
        rec.rba_admit(&b_tiny_misses, &b_kv_cold, &b_tiny_bank, page_vec4, tiny_slots as u32);
        rec.barrier();
        rec.attn_sparse_rba_from(
            &b_q8,
            &b_tiny_bank,
            &b_kv_cold,
            0,
            &b_tiny_pt,
            &b_ids8,
            &b_cnt8,
            &b_o8_rba,
            sub,
            nh as u32,
            nkv as u32,
            hd as u32,
            pos8 as u32 + sub,
            kpool as u32,
            top64 as u32,
            scale,
            4,
            false,
        );
        rec.barrier();
    }
    rec.finish_and_wait().unwrap();
    let mut o8_ref = vec![0f32; batch8 * nh * hd];
    let mut o8_rba = vec![0f32; batch8 * nh * hd];
    c.download(&b_o8_ref, 0, bytemuck::cast_slice_mut(&mut o8_ref)).unwrap();
    c.download(&b_o8_rba, 0, bytemuck::cast_slice_mut(&mut o8_rba)).unwrap();
    assert_eq!(o8_ref, o8_rba, "sub-sliced RBA prefill with bank overflow must be bit-exact");

    // Verify `bt = 4` speculative verify (`allow_split = true`, `n_splits = 16`) with bank overflow
    // matches direct `attn_sparse(batch = 4)` bit-for-bit as well.
    let mut rec = c.begin();
    rec.attn_sparse(
        &b_q8,
        &b_kv_cold,
        0,
        &b_pt_id,
        &b_ids8,
        &b_cnt8,
        &b_o8_ref,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos8 as u32,
        kpool as u32,
        top64 as u32,
        scale,
        4,
    );
    rec.rba_resolve_at(
        &b_ids8,
        &b_cnt8,
        &b_tiny_pt,
        &b_tiny_state,
        &b_tiny_misses,
        pos8 as u32,
        0,
        4,
        kpool as u32,
        top64 as u32,
        tiny_slots as u32,
        n_pages as u32,
        1,
        0,
    );
    rec.barrier();
    rec.rba_admit(&b_tiny_misses, &b_kv_cold, &b_tiny_bank, page_vec4, tiny_slots as u32);
    rec.barrier();
    rec.attn_sparse_rba_from(
        &b_q8,
        &b_tiny_bank,
        &b_kv_cold,
        0,
        &b_tiny_pt,
        &b_ids8,
        &b_cnt8,
        &b_o8_rba,
        0,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos8 as u32,
        kpool as u32,
        top64 as u32,
        scale,
        4,
        true,
    );
    rec.finish_and_wait().unwrap();
    let mut o4_ref = vec![0f32; 4 * nh * hd];
    let mut o4_rba = vec![0f32; 4 * nh * hd];
    c.download(&b_o8_ref, 0, bytemuck::cast_slice_mut(&mut o4_ref)).unwrap();
    c.download(&b_o8_rba, 0, bytemuck::cast_slice_mut(&mut o4_rba)).unwrap();
    assert_eq!(o4_ref, o4_rba, "split-K RBA verify (bt=4) with bank overflow must be bit-exact");
}

/// Phase 2 NVMe primitives: `rba_resolve_checked(..., abort_on_overflow = true)` must return
/// `u32::MAX` with zero mutation to `pt_vram` or `state` when a slice exceeds bank capacity,
/// and after splitting the slice, `rba_admit_staged` with 4K-aligned source stride + `attn_sparse_slice`
/// must match direct `attn_sparse` bit-for-bit.
#[test]
fn vk_rba_abort_on_overflow_and_staged_admit_bit_exact() {
    let c = ctx();
    if !c.has_fp16() {
        return;
    }
    let (nh, nkv, hd, kpool) = (16usize, 2usize, 256usize, 4usize);
    let n_pages = 32usize;
    let n_slots = 6usize;
    let page_words = kv_page_words(nkv, hd);
    let page_bytes = page_words * 4;
    let disk_stride_bytes = page_bytes.next_multiple_of(4096);
    assert!(disk_stride_bytes > page_bytes || disk_stride_bytes.is_multiple_of(4096));
    let page_vec4 = (page_words / 4) as u32;
    let stride_vec4 = (disk_stride_bytes / 16) as u32;

    let mut rng = Lcg(0x0BAD_C0DE_5678_9ABC);
    let n_tok = 360usize;
    let k_all: Vec<f32> = (0..n_tok * nkv * hd).map(|_| rng.f()).collect();
    let v_all: Vec<f32> = (0..n_tok * nkv * hd).map(|_| rng.f()).collect();
    let mk = |words: usize| c.create_device_buffer((words * 4).max(16) as u64).unwrap();
    let b_k = mk(k_all.len());
    let b_v = mk(v_all.len());
    let b_kv_cold = mk(n_pages * page_words);
    let b_pt_id = mk(n_pages);
    c.upload(&b_k, 0, bytemuck::cast_slice(&k_all)).unwrap();
    c.upload(&b_v, 0, bytemuck::cast_slice(&v_all)).unwrap();
    let pt_id: Vec<u32> = (0..n_pages as u32).collect();
    c.upload(&b_pt_id, 0, bytemuck::cast_slice(&pt_id)).unwrap();
    let mut rec = c.begin();
    rec.kv_write_batch(
        &b_k,
        0,
        &b_v,
        0,
        &b_kv_cold,
        0,
        &b_pt_id,
        0,
        0,
        (nkv * hd) as u32,
        hd as u32,
        n_tok as u32,
    );
    rec.finish_and_wait().unwrap();
    let mut kv_cold_host = vec![0u8; n_pages * page_bytes];
    c.download(&b_kv_cold, 0, &mut kv_cold_host).unwrap();

    // Bank with 6 slots; 2 tokens needing 4 unique pages each (8 total > 6 slots).
    let b_bank = mk(n_slots * page_words);
    let b_pt = mk(n_pages);
    let b_state = mk(4 + 2 * n_slots);
    let misses_sb = c.create_shared_buffer(((1 + 2 * n_slots) * 4) as u64).unwrap();
    let mut stage_sb = c.create_shared_buffer((n_slots * disk_stride_bytes) as u64).unwrap();
    c.upload(&b_pt, 0, bytemuck::cast_slice(&vec![u32::MAX; n_pages])).unwrap();
    c.upload(&b_state, 0, bytemuck::cast_slice(&vec![0u32; 4 + 2 * n_slots])).unwrap();

    let top64 = 64usize;
    let q2: Vec<f32> = (0..2 * nh * hd).map(|_| rng.f()).collect();
    let b_q2 = mk(q2.len());
    let b_o_ref = mk(q2.len());
    let b_o_nvme = mk(q2.len());
    let b_ids = mk(2 * top64);
    let b_cnt = mk(2);
    let mut ids = vec![0u32; 2 * top64];
    let cnt = [4u32, 4u32];
    // Token 0 picks pages 1, 2, 3, 4; token 1 picks pages 5, 6, 7, 8 -> 8 distinct pages > 6 slots!
    for j in 0..4 {
        ids[j] = ((j + 1) * 4) as u32;
        ids[top64 + j] = ((j + 5) * 4) as u32;
    }
    c.upload(&b_q2, 0, bytemuck::cast_slice(&q2)).unwrap();
    c.upload(&b_ids, 0, bytemuck::cast_slice(&ids)).unwrap();
    c.upload(&b_cnt, 0, bytemuck::cast_slice(&cnt)).unwrap();

    let pos0 = 352u32; // multiple of 16 -> tail block at pos0=352 (n_tail=1) -> page 22 too!
    let scale = 1.0 / (hd as f32).sqrt();

    // 1) Attempting both tokens at once with overflow_mode=1 MUST abort with u32::MAX and 0 mutations!
    let mut rec = c.begin();
    rec.rba_resolve_checked(
        &b_ids,
        &b_cnt,
        &b_pt,
        &b_state,
        &misses_sb.buf,
        pos0,
        0,
        2,
        kpool as u32,
        top64 as u32,
        n_slots as u32,
        n_pages as u32,
        1,
        0,
        1,
    );
    rec.finish_and_wait().unwrap();
    assert_eq!(misses_sb.word(0), u32::MAX, "overflow must signal u32::MAX");
    let mut pt_check = vec![0u32; n_pages];
    let mut st_check = vec![0u32; 4 + 2 * n_slots];
    c.download(&b_pt, 0, bytemuck::cast_slice_mut(&mut pt_check)).unwrap();
    c.download(&b_state, 0, bytemuck::cast_slice_mut(&mut st_check)).unwrap();
    assert!(pt_check.iter().all(|&v| v == u32::MAX), "pt_vram must be untouched on abort");
    assert!(st_check.iter().all(|&v| v == 0), "state must be untouched on abort");

    // 2) Reference direct attn_sparse (batch=2, split-K allowed) vs split-on-overflow 1+1 with rba_admit_staged!
    let mut rec = c.begin();
    rec.attn_sparse(
        &b_q2,
        &b_kv_cold,
        0,
        &b_pt_id,
        &b_ids,
        &b_cnt,
        &b_o_ref,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos0,
        kpool as u32,
        top64 as u32,
        scale,
        2,
    );
    rec.finish_and_wait().unwrap();

    for sub in 0u32..2 {
        let mut rec = c.begin();
        rec.rba_resolve_checked(
            &b_ids,
            &b_cnt,
            &b_pt,
            &b_state,
            &misses_sb.buf,
            pos0 + sub,
            sub,
            1,
            kpool as u32,
            top64 as u32,
            n_slots as u32,
            n_pages as u32,
            1,
            0,
            1,
        );
        rec.finish_and_wait().unwrap();
        let nm = misses_sb.word(0);
        assert_ne!(nm, u32::MAX, "single token (5 pages <= 6 slots) must fit");
        let nm = nm as usize;
        // Stage missed pages at 4K-aligned stride (mimicking direct-IO NVMe fetch).
        {
            let dst = stage_sb.bytes_mut();
            for j in 0..nm {
                let pg = misses_sb.word((1 + 2 * j) * 4) as usize;
                dst[j * disk_stride_bytes..j * disk_stride_bytes + page_bytes]
                    .copy_from_slice(&kv_cold_host[pg * page_bytes..(pg + 1) * page_bytes]);
            }
        }
        let mut rec = c.begin();
        // Test chunked base_j > 0 admission (chunks of 2 pages) to verify offset math too!
        let mut off = 0u32;
        while (off as usize) < nm {
            let chunk = ((nm - off as usize).min(2)) as u32;
            // Re-stage chunk at start of stage_sb when off > 0
            if off > 0 {
                let dst = stage_sb.bytes_mut();
                for k in 0..chunk as usize {
                    let pg = misses_sb.word((1 + 2 * (off as usize + k)) * 4) as usize;
                    dst[k * disk_stride_bytes..k * disk_stride_bytes + page_bytes]
                        .copy_from_slice(&kv_cold_host[pg * page_bytes..(pg + 1) * page_bytes]);
                }
            }
            rec.rba_admit_staged(&misses_sb.buf, &stage_sb.buf, &b_bank, page_vec4, stride_vec4, off, chunk);
            rec.finish_and_wait().unwrap();
            rec = c.begin();
            off += chunk;
        }
        rec.attn_sparse_slice(
            &b_q2,
            &b_bank,
            0,
            &b_pt,
            &b_ids,
            &b_cnt,
            &b_o_nvme,
            sub,
            nh as u32,
            nkv as u32,
            hd as u32,
            pos0 + sub,
            kpool as u32,
            top64 as u32,
            scale,
            1,
            true,
        );
        rec.finish_and_wait().unwrap();
    }
    let mut o_ref = vec![0f32; 2 * nh * hd];
    let mut o_nvme = vec![0f32; 2 * nh * hd];
    c.download(&b_o_ref, 0, bytemuck::cast_slice_mut(&mut o_ref)).unwrap();
    c.download(&b_o_nvme, 0, bytemuck::cast_slice_mut(&mut o_nvme)).unwrap();
    assert_eq!(o_ref, o_nvme, "Phase 2 staged RBA admit with 4K stride must be bit-exact");

    // 3) Phase 2B staged-overflow mode (`overflow_mode = 2`): resolve ALL 9 unique pages into a 6-slot bank
    //    (6 VRAM admits + 3 tagged `0x80000000 | k` overflow pages in `ov_sb`) in a SINGLE slice, verify
    //    bit-exact `attn_sparse_rba_from` output vs direct `attn_sparse`, and verify `rba_clear_overflow`
    //    restores all 3 tagged entries back to `u32::MAX` without touching the 6 resident VRAM slots!
    c.upload(&b_pt, 0, bytemuck::cast_slice(&vec![u32::MAX; n_pages])).unwrap();
    c.upload(&b_state, 0, bytemuck::cast_slice(&vec![0u32; 4 + 2 * n_slots])).unwrap();
    let misses_ov = c.create_shared_buffer(((1 + 2 * 32) * 4) as u64).unwrap();
    let mut ov_sb = c.create_shared_buffer((16 * page_bytes) as u64).unwrap();
    let b_o_staged = mk(q2.len());

    let mut rec = c.begin();
    rec.rba_resolve_checked(
        &b_ids,
        &b_cnt,
        &b_pt,
        &b_state,
        &misses_ov.buf,
        pos0,
        0,
        2,
        kpool as u32,
        top64 as u32,
        n_slots as u32,
        n_pages as u32,
        1,
        0,
        2,
    );
    rec.finish_and_wait().unwrap();
    let total = misses_ov.word(0) as usize;
    assert_eq!(total, 9, "expected 6 VRAM admits + 3 tagged overflow pages = 9 total");
    let mut n_admit = 0usize;
    let mut n_ov = 0usize;
    {
        let st_dst = stage_sb.bytes_mut();
        let ov_dst = ov_sb.bytes_mut();
        for j in 0..total {
            let pg = misses_ov.word((1 + 2 * j) * 4) as usize;
            let slot = misses_ov.word((2 + 2 * j) * 4);
            if slot < 0x8000_0000 {
                assert_eq!(n_ov, 0, "VRAM admits must precede tagged overflow entries");
                st_dst[n_admit * disk_stride_bytes..n_admit * disk_stride_bytes + page_bytes]
                    .copy_from_slice(&kv_cold_host[pg * page_bytes..(pg + 1) * page_bytes]);
                n_admit += 1;
            } else {
                let k = (slot & 0x7FFF_FFFF) as usize;
                assert_eq!(k, n_ov, "overflow stage indices must be dense 0..n_ov");
                ov_dst[k * page_bytes..(k + 1) * page_bytes].copy_from_slice(&kv_cold_host[pg * page_bytes..(pg + 1) * page_bytes]);
                n_ov += 1;
            }
        }
    }
    assert_eq!((n_admit, n_ov), (6, 3));

    let mut rec = c.begin();
    rec.rba_admit_staged(&misses_ov.buf, &stage_sb.buf, &b_bank, page_vec4, stride_vec4, 0, n_admit as u32);
    rec.barrier();
    rec.attn_sparse_rba_from(
        &b_q2,
        &b_bank,
        &ov_sb.buf,
        0,
        &b_pt,
        &b_ids,
        &b_cnt,
        &b_o_staged,
        0,
        nh as u32,
        nkv as u32,
        hd as u32,
        pos0,
        kpool as u32,
        top64 as u32,
        scale,
        2,
        true,
    );
    rec.barrier();
    rec.rba_clear_overflow(&b_pt, &misses_ov.buf, n_admit as u32, n_ov as u32, n_pages as u32);
    rec.finish_and_wait().unwrap();

    let mut o_staged = vec![0f32; 2 * nh * hd];
    c.download(&b_o_staged, 0, bytemuck::cast_slice_mut(&mut o_staged)).unwrap();
    assert_eq!(
        o_ref, o_staged,
        "Phase 2B staged-overflow (VRAM + tagged GTT stage) must be bit-exact"
    );

    c.download(&b_pt, 0, bytemuck::cast_slice_mut(&mut pt_check)).unwrap();
    let resident_cnt = pt_check.iter().filter(|&&v| v < 0x8000_0000).count();
    let tagged_cnt = pt_check.iter().filter(|&&v| v >= 0x8000_0000 && v != u32::MAX).count();
    assert_eq!(
        resident_cnt, 6,
        "all 6 admitted VRAM slots must remain mapped after rba_clear_overflow"
    );
    assert_eq!(
        tagged_cnt, 0,
        "zero tagged overflow entries may remain in pt_vram after rba_clear_overflow"
    );
}

/// `idx_pool_ext` with ring-buffer wrap-around matches linear `idx_pool` bit-for-bit, and the
/// packed FP16 variant (`idx_pool_f16` + `idx_score_f16`) matches FP32 within FP16 tolerance.
#[test]
fn vk_idx_pool_ring_and_f16_matches_linear_f32() {
    let c = ctx();
    let mut rng = Lcg(92);
    let (kpool, dim, n_rot, ih, top) = (4usize, 128usize, 64usize, 4usize, 8usize);
    let n_blocks = 20usize; // 80 tokens; ring of 32 tokens wraps 2.5 times!
    let n_tok = n_blocks * kpool;
    let ring_toks = 32usize;
    let raw_full: Vec<f32> = (0..n_tok * dim).map(|_| rng.f()).collect();
    let w: Vec<f32> = (0..dim).map(|_| 0.5 + rng.f().abs()).collect();
    let pos3: Vec<i32> = (0..n_tok as i32).flat_map(|p| [p, p, p]).collect();
    let q: Vec<f32> = (0..ih * dim).map(|_| rng.f()).collect();

    let mk = |n: usize| c.create_device_buffer((n * 4) as u64).unwrap();
    let b_raw_lin = mk(raw_full.len());
    let b_raw_ring = mk(ring_toks * dim);
    let b_w = mk(dim);
    let b_p3 = mk(pos3.len());
    let b_pool_lin = mk(n_blocks * dim);
    let b_pool_ring = mk(n_blocks * dim);
    let b_pool_f16 = mk(n_blocks * (dim / 2));
    let b_q = mk(q.len());
    let b_score_f32 = mk(n_blocks + 8);
    let b_score_f16 = mk(n_blocks + 8);
    let b_ids_f32 = mk(top);
    let b_ids_f16 = mk(top);
    let b_cnt = mk(1);

    c.upload(&b_raw_lin, 0, bytemuck::cast_slice(&raw_full)).unwrap();
    c.upload(&b_w, 0, bytemuck::cast_slice(&w)).unwrap();
    c.upload(&b_p3, 0, bytemuck::cast_slice(&pos3)).unwrap();
    c.upload(&b_q, 0, bytemuck::cast_slice(&q)).unwrap();

    // Linear reference over all 20 blocks.
    let mut rec = c.begin();
    rec.idx_pool(
        &b_raw_lin,
        &b_w,
        &b_pool_lin,
        &b_p3,
        0,
        n_blocks as u32,
        kpool as u32,
        dim as u32,
        n_rot as u32,
        1e7,
        1e-6,
        [11, 11, 10],
    );
    rec.finish_and_wait().unwrap();

    // Stream chunks of 12 tokens into the 32-token ring buffer (wrapping multiple times) and pool
    // both FP32 and packed FP16 outputs.
    for start in (0..n_tok).step_by(12) {
        let len = 12.min(n_tok - start);
        let r0 = start % ring_toks;
        let first = len.min(ring_toks - r0);
        c.upload(
            &b_raw_ring,
            (r0 * dim * 4) as u64,
            bytemuck::cast_slice(&raw_full[start * dim..(start + first) * dim]),
        )
        .unwrap();
        if len > first {
            c.upload(
                &b_raw_ring,
                0,
                bytemuck::cast_slice(&raw_full[(start + first) * dim..(start + len) * dim]),
            )
            .unwrap();
        }
        let (b_lo, b_hi) = (start / kpool, (start + len) / kpool);
        let mut rec = c.begin();
        rec.idx_pool_ext(
            &b_raw_ring,
            &b_w,
            &b_pool_ring,
            &b_p3,
            b_lo as u32,
            (b_hi - b_lo) as u32,
            kpool as u32,
            dim as u32,
            n_rot as u32,
            1e7,
            1e-6,
            [11, 11, 10],
            ring_toks as u32,
            false,
        );
        rec.idx_pool_ext(
            &b_raw_ring,
            &b_w,
            &b_pool_f16,
            &b_p3,
            b_lo as u32,
            (b_hi - b_lo) as u32,
            kpool as u32,
            dim as u32,
            n_rot as u32,
            1e7,
            1e-6,
            [11, 11, 10],
            ring_toks as u32,
            true,
        );
        rec.finish_and_wait().unwrap();
    }

    let mut p_lin = vec![0f32; n_blocks * dim];
    let mut p_ring = vec![0f32; n_blocks * dim];
    c.download(&b_pool_lin, 0, bytemuck::cast_slice_mut(&mut p_lin)).unwrap();
    c.download(&b_pool_ring, 0, bytemuck::cast_slice_mut(&mut p_ring)).unwrap();
    assert_eq!(p_lin, p_ring, "ring-buffered idx_pool must be bit-identical to linear idx_pool");

    // Score and select top-8 blocks with FP32 vs FP16 pooled keys.
    let stride = (n_blocks + 8) as u32;
    let wscale = 1.0 / (dim as f32).sqrt();
    let mut rec = c.begin();
    rec.idx_topk_ext(
        &b_q,
        &b_pool_lin,
        &b_score_f32,
        &b_ids_f32,
        &b_cnt,
        (n_tok - 1) as u32,
        kpool as u32,
        top as u32,
        ih as u32,
        dim as u32,
        stride,
        wscale,
        1,
        false,
    );
    rec.idx_topk_ext(
        &b_q,
        &b_pool_f16,
        &b_score_f16,
        &b_ids_f16,
        &b_cnt,
        (n_tok - 1) as u32,
        kpool as u32,
        top as u32,
        ih as u32,
        dim as u32,
        stride,
        wscale,
        1,
        true,
    );
    rec.finish_and_wait().unwrap();

    let mut s32 = vec![0f32; n_blocks];
    let mut s16 = vec![0f32; n_blocks];
    c.download(&b_score_f32, 0, bytemuck::cast_slice_mut(&mut s32)).unwrap();
    c.download(&b_score_f16, 0, bytemuck::cast_slice_mut(&mut s16)).unwrap();
    let max_err = s32.iter().zip(&s16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_err < 1e-2, "FP16 pooled indexer score max diff {max_err} too large");
}

/// Qwen4's sparse attention at depth: 2048 selected keys per token out of 12K.
#[test]
#[ignore = "benchmark"]
fn vk_qwen4_attn_sparse_bench() {
    let c = ctx();
    let mut rng = Lcg(78);
    let (nh, nkv, hd, kpool, top) = (16usize, 2usize, 256usize, 4usize, 512usize);
    let (pos0, batch) = (12_288usize, 2048usize);
    let kv_dim = nkv * hd;
    let n_pages = (pos0 + batch).div_ceil(16);
    let mk = |n: usize| c.create_device_buffer((n * 4) as u64).unwrap();
    let up = |v: &[u32]| {
        let b = mk(v.len());
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let row: Vec<f32> = (0..1024 * kv_dim).map(|_| rng.f()).collect();
    let b_row = mk(row.len());
    c.upload(&b_row, 0, bytemuck::cast_slice(&row)).unwrap();
    let q: Vec<f32> = (0..batch * nh * hd).map(|_| rng.f()).collect();
    let (b_q, b_o) = (mk(q.len()), mk(q.len()));
    c.upload(&b_q, 0, bytemuck::cast_slice(&q)).unwrap();
    let b_pt = up(&(0..n_pages as u32).collect::<Vec<_>>());
    let b_kv = mk(n_pages * kv_page_words(nkv, hd));
    // Neighbouring tokens pick mostly the same blocks, spread over the whole context.
    let ids: Vec<u32> = (0..batch)
        .flat_map(|t| (0..top).map(move |b| ((b * (pos0 / kpool) / top) + (t / 64 + b) % 3) as u32))
        .collect();
    let (b_ids, b_cnt) = (up(&ids), up(&vec![top as u32; batch]));
    let mut rec = c.begin();
    for p in (0..pos0 + batch).step_by(1024) {
        rec.kv_write_batch(&b_row, 0, &b_row, 0, &b_kv, 0, &b_pt, 0, p as u32, kv_dim as u32, hd as u32, 1024);
    }
    rec.finish_and_wait().unwrap();
    for round in 0..3 {
        let t0 = std::time::Instant::now();
        let mut rec = c.begin();
        for _ in 0..10 {
            rec.attn_sparse(
                &b_q,
                &b_kv,
                0,
                &b_pt,
                &b_ids,
                &b_cnt,
                &b_o,
                nh as u32,
                nkv as u32,
                hd as u32,
                pos0 as u32,
                kpool as u32,
                top as u32,
                1.0 / (hd as f32).sqrt(),
                batch as u32,
            );
            rec.barrier();
        }
        rec.finish_and_wait().unwrap();
        println!("attn_sparse round {round}: {:.2} ms/call", t0.elapsed().as_secs_f64() * 100.0);
    }
}

#[test]
fn vk_inkling_shaders_match_cpu() {
    let c = ctx();
    let mut rng = Lcg(7777);
    // 1. moe_topk + qmv_nvfp4_id + situ_id + add_scaled_exp_id
    let (ne, nff, nexp, nused) = (256usize, 128usize, 16usize, 4usize);
    let logits: Vec<f32> = (0..nexp).map(|_| rng.f() * 3.0).collect();
    let bias: Vec<f32> = (0..nexp).map(|_| rng.f() * 0.5).collect();
    let b_lg = c.create_device_buffer((nexp * 4) as u64).unwrap();
    let b_bi = c.create_device_buffer((nexp * 4) as u64).unwrap();
    let b_ids = c.create_device_buffer((nused * 4) as u64).unwrap();
    let b_wts = c.create_device_buffer((nused * 4) as u64).unwrap();
    c.upload(&b_lg, 0, bytemuck::cast_slice(&logits)).unwrap();
    c.upload(&b_bi, 0, bytemuck::cast_slice(&bias)).unwrap();
    let mut rec = c.begin();
    rec.moe_topk(&b_lg, &b_bi, &b_ids, &b_wts, nexp as u32, nused as u32, true, true, 8.0);
    rec.finish_and_wait().unwrap();
    let mut ids_gpu = vec![0u32; nused];
    let mut wts_gpu = vec![0f32; nused];
    c.download(&b_ids, 0, bytemuck::cast_slice_mut(&mut ids_gpu)).unwrap();
    c.download(&b_wts, 0, bytemuck::cast_slice_mut(&mut wts_gpu)).unwrap();
    // CPU ref
    let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let biased: Vec<f32> = probs.iter().zip(&bias).map(|(p, b)| p + b).collect();
    let mut idx: Vec<usize> = (0..nexp).collect();
    idx.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]));
    idx.truncate(nused);
    let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
    for k in 0..nused {
        assert_eq!(ids_gpu[k], idx[k] as u32, "moe_topk id[{k}]");
        assert!((wts_gpu[k] - probs[idx[k]] / wsum * 8.0).abs() < 1e-4, "moe_topk w[{k}]");
    }

    // 2. inkling_conv (dynamic + static)
    let (nch, nconv, nh_d) = (64usize, 4usize, 2usize);
    let inp: Vec<f32> = (0..nch).map(|_| rng.f()).collect();
    let wt: Vec<f32> = (0..nch * nconv).map(|_| rng.f()).collect();
    let dy: Vec<f32> = (0..nh_d * nconv).map(|_| rng.f()).collect();
    let mut hist_cpu = vec![0f32; nch * (nconv - 1)];
    let b_in = c.create_device_buffer((nch * 4) as u64).unwrap();
    let b_wt = c.create_device_buffer((wt.len() * 4) as u64).unwrap();
    let b_dy = c.create_device_buffer((dy.len() * 4) as u64).unwrap();
    let b_hi = c.create_device_buffer((hist_cpu.len() * 4) as u64).unwrap();
    let b_ou = c.create_device_buffer((nch * 4) as u64).unwrap();
    c.upload(&b_in, 0, bytemuck::cast_slice(&inp)).unwrap();
    c.upload(&b_wt, 0, bytemuck::cast_slice(&wt)).unwrap();
    c.upload(&b_dy, 0, bytemuck::cast_slice(&dy)).unwrap();
    c.zero_buffer(&b_hi).unwrap();
    let mut out_cpu = vec![0f32; nch];
    for _ in 0..3 {
        let nh = nconv - 1;
        let scale = 1.0 / ((2 * nconv + 1) as f32).sqrt();
        for ch in 0..nch {
            let ho = ch * nh;
            let wo = ch * nconv;
            let mut acc = 0f32;
            for k in 0..nh {
                acc += hist_cpu[ho + k] * wt[wo + k];
            }
            acc += inp[ch] * wt[wo + nh];
            let h = ch / (nch / nh_d);
            acc += inp[ch] * dy[h * nconv];
            for lag in 1..nconv {
                acc += hist_cpu[ho + nh - lag] * dy[h * nconv + lag];
            }
            for k in 0..nh - 1 {
                hist_cpu[ho + k] = hist_cpu[ho + k + 1];
            }
            hist_cpu[ho + nh - 1] = inp[ch];
            out_cpu[ch] = (inp[ch] + acc) * scale;
        }
        let mut rec = c.begin();
        rec.inkling_conv(
            &b_in,
            0,
            &b_wt,
            &b_dy,
            0,
            &b_hi,
            0,
            &b_ou,
            0,
            nch as u32,
            nconv as u32,
            true,
            (nch / nh_d) as u32,
        );
        rec.finish_and_wait().unwrap();
    }
    let mut out_gpu = vec![0f32; nch];
    c.download(&b_ou, 0, bytemuck::cast_slice_mut(&mut out_gpu)).unwrap();
    for i in 0..nch {
        assert!(
            (out_cpu[i] - out_gpu[i]).abs() < 1e-4,
            "conv[{i}]: cpu={} gpu={}",
            out_cpu[i],
            out_gpu[i]
        );
    }
    let _ = (ne, nff);
}

#[test]
#[ignore = "benchmark"]
fn vk_qmm_tiled_bench() {
    let c = VkContext::new().expect("vulkan init");
    // OCAK_BENCH_SHAPE="k,m,batch" overrides the default shape, OCAK_BENCH_TYPES="Q4K,Q6K" the formats.
    let (k, m, batch) = std::env::var("OCAK_BENCH_SHAPE")
        .ok()
        .and_then(|v| {
            let p: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (p.len() == 3).then(|| (p[0], p[1], p[2]))
        })
        .unwrap_or((5120, 17408, 256));
    let only = std::env::var("OCAK_BENCH_TYPES").ok();
    let x: Vec<f32> = (0..batch * k).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by = c.create_device_buffer((batch * m * 4) as u64).unwrap();
    for wt in [
        WType::F32,
        WType::F16,
        WType::Q8_0,
        WType::Q4K,
        WType::Q6K,
        WType::Q2K,
        WType::Q3K,
        WType::IQ3S,
        WType::IQ3XXS,
        WType::IQ2XS,
        WType::IQ2XXS,
        WType::IQ2S,
        WType::IQ1S,
        WType::Q5K,
        WType::IQ4XS,
        WType::IQ4NL,
        WType::NVFP4,
        WType::Q5_1,
        WType::MXFP4,
    ] {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|t| t == format!("{wt:?}"))) {
            continue;
        }
        let rb = wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = (0..m * rb).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F).collect();
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        let iters = 20;
        let run = |n: usize| {
            let mut rec = c.begin();
            for _ in 0..n {
                rec.qmm(wt, &bw, 0, &bx, 0, &by, 0, k as u32, m as u32, batch as u32);
            }
            rec.finish_and_wait().unwrap();
        };
        run(2);
        let t = std::time::Instant::now();
        run(iters);
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        let tflops = 2.0 * (k * m * batch) as f64 / dt / 1e12;
        eprintln!("{wt:?}: {:.3} ms  {:.2} TFLOPS", dt * 1e3, tflops);
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_qmm_grouped_bench() {
    let c = VkContext::new().expect("vulkan init");
    let (n_exp, n_used, batch) = std::env::var("OCAK_BENCH_GSHAPE")
        .ok()
        .and_then(|v| {
            let p: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (p.len() == 3).then(|| (p[0], p[1], p[2]))
        })
        .unwrap_or((64, 4, 256));
    let mut s = 0x2545_F491u64;
    let mut next = || -> u32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut ids = Vec::new();
    for _ in 0..batch {
        let mut picked: Vec<u32> = Vec::new();
        while picked.len() < n_used {
            let e = next() % n_exp as u32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        ids.extend(picked);
    }
    let bids = c.create_device_buffer((ids.len() * 4) as u64).unwrap();
    c.upload(&bids, 0, bytemuck::cast_slice(&ids)).unwrap();
    let blist = c.create_device_buffer((n_exp * (batch + 1) * 4) as u64).unwrap();
    let pairs: Vec<(usize, usize)> = std::env::var("OCAK_BENCH_GKM")
        .ok()
        .and_then(|v| {
            let p: Vec<(usize, usize)> = v
                .split(';')
                .filter_map(|s| {
                    let mut it = s.split(',').filter_map(|x| x.trim().parse::<usize>().ok());
                    Some((it.next()?, it.next()?))
                })
                .collect();
            (!p.is_empty()).then_some(p)
        })
        .unwrap_or_else(|| vec![(3584, 1024), (1024, 3584)]);
    for (k, m) in pairs {
        let x: Vec<f32> = (0..batch * n_used * k).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
        let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        let by = c.create_device_buffer((batch * n_used * m * 4) as u64).unwrap();
        for wt in [
            WType::IQ3XXS,
            WType::IQ3S,
            WType::Q4K,
            WType::Q6K,
            WType::Q8_0,
            WType::IQ2S,
            WType::IQ4XS,
            WType::NVFP4,
            WType::IQ2XS,
            WType::IQ2XXS,
            WType::IQ1S,
            WType::IQ1M,
        ] {
            let slice = m * wt.row_bytes(k as u32) as usize;
            let raw: Vec<u8> = (0..n_exp * slice).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F).collect();
            let bw = c.create_device_buffer(raw.len() as u64).unwrap();
            c.upload(&bw, 0, &raw).unwrap();
            let run = |n: usize| {
                let mut rec = c.begin();
                rec.moe_group(&bids, &blist, (batch * n_used) as u32, n_exp as u32, batch as u32);
                rec.barrier();
                for _ in 0..n {
                    rec.qmm_grouped(
                        wt,
                        &bw,
                        0,
                        slice as u64,
                        &bx,
                        0,
                        k as u32,
                        if k > m { n_used as u32 } else { 1 },
                        if k > m { batch as u32 } else { (batch * n_used) as u32 },
                        &by,
                        0,
                        k as u32,
                        m as u32,
                        n_exp as u32,
                        Some(&blist),
                        batch as u32,
                    );
                }
                rec.finish_and_wait().unwrap();
            };
            run(2);
            let t = std::time::Instant::now();
            run(20);
            let dt = t.elapsed().as_secs_f64() / 20.0;
            eprintln!(
                "{wt:?} k={k} m={m}: {:.3} ms  {:.2} TFLOPS",
                dt * 1e3,
                2.0 * (k * m * batch * n_used) as f64 / dt / 1e12
            );
        }
    }
}

#[test]
fn vk_attention_prefill_matches_batch() {
    let c = VkContext::new().expect("vulkan init");
    let mut s = 0x51ED_2701u64;
    let mut rnd = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    // (n_heads, n_kv_heads, head_dim, pos0, n_tok, sliding_window, softcap, vis_end)
    let shapes = [
        (16u32, 4u32, 128u32, 37u32, 75u32, 0u32, 0.0f32, 0u32),
        (8, 8, 64, 0, 40, 0, 0.0, 0),
        (16, 2, 256, 300, 50, 0, 0.0, 0),
        (12, 4, 128, 500, 70, 64, 0.0, 0),
        (24, 4, 256, 100, 70, 0, 0.0, 0),
        // Gemma 2 soft-capped attention (hd 256 global & local sliding-window, plus hd 128)
        (8, 4, 256, 120, 65, 0, 50.0, 0),
        (16, 8, 256, 500, 70, 128, 50.0, 0),
        (16, 4, 128, 37, 75, 0, 50.0, 0),
        // Image tokens attending each other in both directions (Gemma 3 / 4: keys below vis_end visible to all)
        (8, 4, 256, 0, 70, 0, 0.0, 40),
        (16, 8, 256, 20, 70, 128, 0.0, 60),
        // Gemma 4 global layers: head_dim 512, group 4 (E4B) and 16 (12B), with image tokens
        (8, 2, 512, 300, 70, 0, 0.0, 0),
        (16, 1, 512, 100, 50, 0, 0.0, 0),
        (8, 2, 512, 0, 70, 0, 0.0, 40),
        // One token; 1, 3, 8 and 24 heads per KV head; a window that starts inside a tile
        (8, 8, 128, 0, 1, 0, 0.0, 0),
        (24, 8, 128, 1000, 300, 0, 0.0, 0),
        (32, 2, 128, 90, 200, 0, 0.0, 0),
        (24, 1, 128, 90, 33, 0, 0.0, 0),
        (32, 1, 128, 90, 33, 0, 0.0, 0),
        (64, 8, 64, 700, 100, 0, 0.0, 0),
        (64, 8, 64, 700, 100, 333, 0.0, 0),
        (12, 4, 256, 1000, 90, 201, 0.0, 0),
    ];
    // Values as large as Qwen3-1.7B's too: with their scale they have to stay within fp16.
    let cases = shapes.iter().flat_map(|&s| [(s, 1.0f32), (s, 2000.0)]);
    for ((nh, nkv, hd, pos0, ntok, sw, softcap, vis), large) in cases {
        let sinks = hd == 64 && pos0 == 700; // gpt-oss
        let n_ctx = (pos0 + ntok) as usize;
        let n_pages = n_ctx.div_ceil(16);
        // Paged KV cache (whichever layout is active) with a shuffled page table, filled through kv_write.
        let kv_dim = (nkv * hd) as usize;
        let pt: Vec<u32> = (0..n_pages as u32).rev().collect();
        let kf: Vec<f32> = (0..n_ctx * kv_dim).map(|_| rnd()).collect();
        let vf: Vec<f32> = (0..n_ctx * kv_dim).map(|_| rnd() * large).collect();
        let bk = c.create_device_buffer((kf.len() * 4) as u64).unwrap();
        let bv = c.create_device_buffer((vf.len() * 4) as u64).unwrap();
        c.upload(&bk, 0, bytemuck::cast_slice(&kf)).unwrap();
        c.upload(&bv, 0, bytemuck::cast_slice(&vf)).unwrap();
        let qv: Vec<f32> = (0..(ntok * nh * hd) as usize).map(|_| rnd() * 2.0).collect();
        let bkv = c
            .create_device_buffer((n_pages * kv_page_words(nkv as usize, hd as usize) * 4) as u64)
            .unwrap();
        let bpt = c.create_device_buffer((pt.len() * 4).max(16) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&pt)).unwrap();
        let bq = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        c.upload(&bq, 0, bytemuck::cast_slice(&qv)).unwrap();
        // The Hadamard KV layouts rotate the queries in place: each kernel gets its own copy.
        let bq2 = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        c.upload(&bq2, 0, bytemuck::cast_slice(&qv)).unwrap();
        // Rows after the output must stay as they are.
        let guard = vec![7.0f32; 64 * hd as usize];
        let bo1 = c.create_device_buffer(((qv.len() + guard.len()) * 4) as u64).unwrap();
        c.upload(&bo1, (qv.len() * 4) as u64, bytemuck::cast_slice(&guard)).unwrap();
        let bo2 = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        let sv: Vec<f32> = (0..nh).map(|_| rnd() * 8.0).collect();
        let bs = c.create_device_buffer((sv.len() * 4) as u64).unwrap();
        c.upload(&bs, 0, bytemuck::cast_slice(&sv)).unwrap();
        let mut rec = c.begin();
        rec.set_attn_softcap(softcap);
        rec.set_attn_vis_end(vis);
        rec.set_attn_sinks(sinks.then_some(&bs));
        rec.kv_write_batch(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, 0, kv_dim as u32, hd, n_ctx as u32);
        rec.barrier();
        rec.attention_prefill(&bq, 0, &bkv, 0, &bpt, 0, &bo1, 0, nh, nkv, hd, pos0, sw, ntok);
        rec.attention_batch(&bq2, 0, &bkv, 0, &bpt, 0, &bo2, 0, nh, nkv, hd, pos0, sw, ntok);
        rec.finish_and_wait().unwrap();
        let mut o1 = vec![0f32; qv.len() + guard.len()];
        let mut o2 = vec![0f32; qv.len()];
        c.download(&bo1, 0, bytemuck::cast_slice_mut(&mut o1)).unwrap();
        c.download(&bo2, 0, bytemuck::cast_slice_mut(&mut o2)).unwrap();
        assert!(
            o1[qv.len()..] == guard[..],
            "attention_prefill wrote past its output: nh={nh} hd={hd} ntok={ntok}"
        );
        let maxerr = o1.iter().zip(&o2).fold(0f32, |a, (x, y)| a.max((x - y).abs())) / large;
        assert!(
            maxerr < 2e-3 && o1.iter().all(|v| v.is_finite()),
            "attention_prefill mismatch V up to {large} nh={nh} nkv={nkv} hd={hd} pos0={pos0} ntok={ntok} sw={sw} softcap={softcap}: max err {maxerr}"
        );
    }
}

/// Needs `OCAK_QMM_COOPMAT=1 OCAK_ATTN_COOPMAT=1` on RDNA4, passes without checking anything elsewhere.
#[test]
fn vk_attention_prefill_coopmat_matches_batch() {
    let c = VkContext::new().expect("vulkan init");
    if c.pipelines.attention_prefill_cm.is_none() {
        eprintln!("skipped: no prefill attention on the matrix units");
        return;
    }
    let mut s = 0x51ED_2701u64;
    let mut rnd = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    // (n_heads, n_kv_heads, head_dim, pos0, n_tok, sliding_window, softcap, vis_end, query range)
    for &(nh, nkv, hd, pos0, ntok, sw, softcap, vis, qr) in &[
        (16u32, 4u32, 128u32, 37u32, 75u32, 0u32, 0.0f32, 0u32, 2.0f32),
        // One token, one head per KV head, a partial tile of keys
        (8, 8, 128, 0, 1, 0, 0.0, 0, 2.0),
        (8, 8, 128, 0, 70, 0, 0.0, 0, 2.0),
        // Heads per KV head that do not divide the 64 rows
        (12, 4, 128, 500, 70, 0, 0.0, 0, 2.0),
        (32, 8, 128, 1000, 512, 0, 0.0, 0, 2.0),
        // Large queries: one key takes nearly all the weight
        (16, 4, 128, 1000, 75, 0, 0.0, 0, 60.0),
        (16, 4, 128, 37, 75, 0, 50.0, 0, 2.0),
        (8, 4, 128, 0, 70, 0, 0.0, 40, 2.0),
    ] {
        let n_ctx = (pos0 + ntok) as usize;
        let n_pages = n_ctx.div_ceil(16);
        // Paged KV cache (whichever layout is active) with a shuffled page table, filled through kv_write.
        let kv_dim = (nkv * hd) as usize;
        let pt: Vec<u32> = (0..n_pages as u32).rev().collect();
        let kf: Vec<f32> = (0..n_ctx * kv_dim).map(|_| rnd()).collect();
        let vf: Vec<f32> = (0..n_ctx * kv_dim).map(|_| rnd()).collect();
        let bk = c.create_device_buffer((kf.len() * 4) as u64).unwrap();
        let bv = c.create_device_buffer((vf.len() * 4) as u64).unwrap();
        c.upload(&bk, 0, bytemuck::cast_slice(&kf)).unwrap();
        c.upload(&bv, 0, bytemuck::cast_slice(&vf)).unwrap();
        let qv: Vec<f32> = (0..(ntok * nh * hd) as usize).map(|_| rnd() * qr).collect();
        let bkv = c
            .create_device_buffer((n_pages * kv_page_words(nkv as usize, hd as usize) * 4) as u64)
            .unwrap();
        let bpt = c.create_device_buffer((pt.len() * 4).max(16) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&pt)).unwrap();
        let bq = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        c.upload(&bq, 0, bytemuck::cast_slice(&qv)).unwrap();
        // The Hadamard KV layouts rotate the queries in place: each kernel gets its own copy.
        let bq2 = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        c.upload(&bq2, 0, bytemuck::cast_slice(&qv)).unwrap();
        // Rows after the output must stay as they are.
        let guard = vec![7.0f32; 64 * hd as usize];
        let bo1 = c.create_device_buffer(((qv.len() + guard.len()) * 4) as u64).unwrap();
        c.upload(&bo1, (qv.len() * 4) as u64, bytemuck::cast_slice(&guard)).unwrap();
        let bo2 = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        let mut rec = c.begin();
        rec.set_attn_softcap(softcap);
        rec.set_attn_vis_end(vis);
        rec.kv_write_batch(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, 0, kv_dim as u32, hd, n_ctx as u32);
        rec.barrier();
        rec.attention_prefill(&bq, 0, &bkv, 0, &bpt, 0, &bo1, 0, nh, nkv, hd, pos0, sw, ntok);
        rec.attention_batch(&bq2, 0, &bkv, 0, &bpt, 0, &bo2, 0, nh, nkv, hd, pos0, sw, ntok);
        rec.finish_and_wait().unwrap();
        let mut o1 = vec![0f32; qv.len() + guard.len()];
        let mut o2 = vec![0f32; qv.len()];
        c.download(&bo1, 0, bytemuck::cast_slice_mut(&mut o1)).unwrap();
        c.download(&bo2, 0, bytemuck::cast_slice_mut(&mut o2)).unwrap();
        assert!(
            o1[qv.len()..] == guard[..],
            "attention_prefill_cm wrote past its output: ntok={ntok}"
        );
        let maxerr = o1.iter().zip(&o2).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("nh={nh} nkv={nkv} pos0={pos0} ntok={ntok} softcap={softcap} vis={vis} qr={qr}: max err {maxerr:.2e}");
        assert!(
            maxerr < 2e-3,
            "attention_prefill_cm mismatch nh={nh} nkv={nkv} hd={hd} pos0={pos0} ntok={ntok} sw={sw} softcap={softcap}: max err {maxerr}"
        );
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_attention_prefill_bench() {
    // Qwen3-4B-shaped prefill attention (32 heads, 8 KV heads, head_dim 128) for a 512-token chunk at
    // the start and at 12k of context; also the max error against the plain batch kernel.
    let c = VkContext::new().expect("vulkan init");
    let mut s = 0x51ED_2701u64;
    let mut rnd = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    for &(nh, nkv, hd, pos0, ntok) in &[
        (32u32, 8u32, 128u32, 0u32, 512u32),
        (32, 8, 128, 12000, 512),
        (32, 8, 128, 24000, 512),
        // MiniCPM5-15B (32 heads, 2 KV heads).
        (32, 2, 128, 12000, 512),
        // gpt-oss (64 heads, 8 KV heads).
        (64, 8, 64, 12000, 512),
        (64, 8, 64, 0, 512),
        // Qwen3.5 / Qwen4 full-attention layers (16 heads, 4 KV heads, head_dim 256).
        (16, 4, 256, 12000, 512),
        (16, 4, 256, 0, 512),
        // Gemma 4 global layers (E4B).
        (8, 2, 512, 12000, 512),
    ] {
        // OCAK_BENCH_HD=256: only this head size.
        if std::env::var("OCAK_BENCH_HD").is_ok_and(|v| v != hd.to_string()) {
            continue;
        }
        // OCAK_BENCH_NTOK=4: this many tokens at once, as when drafts are checked.
        let ntok = std::env::var("OCAK_BENCH_NTOK").map_or(ntok, |v| v.parse().unwrap());
        let n_ctx = (pos0 + ntok) as usize;
        let n_pages = n_ctx.div_ceil(16);
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let qv: Vec<f32> = (0..(ntok * nh * hd) as usize).map(|_| rnd() * 4.0).collect();
        let bkv = c
            .create_device_buffer((n_pages * kv_page_words(nkv as usize, hd as usize) * 4) as u64)
            .unwrap();
        let bpt = c.create_device_buffer((pt.len() * 4).max(16) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&pt)).unwrap();
        // Random keys and values, written in whichever KV layout is active.
        let kv_dim = (nkv * hd) as usize;
        let chunk = 512usize;
        let bf = c.create_device_buffer((chunk * kv_dim * 4) as u64).unwrap();
        for at in (0..n_ctx).step_by(chunk) {
            let n = chunk.min(n_ctx - at);
            let f: Vec<f32> = (0..n * kv_dim).map(|_| rnd()).collect();
            c.upload(&bf, 0, bytemuck::cast_slice(&f)).unwrap();
            let mut rec = c.begin();
            rec.kv_write_batch(&bf, 0, &bf, 0, &bkv, 0, &bpt, 0, at as u32, kv_dim as u32, hd, n as u32);
            rec.finish_and_wait().unwrap();
        }
        let bq = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        c.upload(&bq, 0, bytemuck::cast_slice(&qv)).unwrap();
        let bo1 = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        let bo2 = c.create_device_buffer((qv.len() * 4) as u64).unwrap();
        let run = |n: usize| {
            let mut rec = c.begin();
            for _ in 0..n {
                rec.attention_prefill(&bq, 0, &bkv, 0, &bpt, 0, &bo1, 0, nh, nkv, hd, pos0, 0, ntok);
                rec.barrier();
            }
            rec.finish_and_wait().unwrap();
        };
        run(2);
        let t = std::time::Instant::now();
        run(10);
        let dt = t.elapsed().as_secs_f64() / 10.0;
        // Causal work: each query attends to its prefix; QK^T and PV are 2 flops per MAC each.
        let keys_avg = pos0 as f64 + ntok as f64 / 2.0;
        let flops = 4.0 * ntok as f64 * nh as f64 * hd as f64 * keys_avg;
        let mut rec = c.begin();
        rec.attention_prefill(&bq, 0, &bkv, 0, &bpt, 0, &bo1, 0, nh, nkv, hd, pos0, 0, ntok);
        rec.attention_batch(&bq, 0, &bkv, 0, &bpt, 0, &bo2, 0, nh, nkv, hd, pos0, 0, ntok);
        rec.finish_and_wait().unwrap();
        let mut o1 = vec![0f32; qv.len()];
        let mut o2 = vec![0f32; qv.len()];
        c.download(&bo1, 0, bytemuck::cast_slice_mut(&mut o1)).unwrap();
        c.download(&bo2, 0, bytemuck::cast_slice_mut(&mut o2)).unwrap();
        let maxerr = o1.iter().zip(&o2).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        let meanerr = o1.iter().zip(&o2).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / o1.len() as f64;
        eprintln!(
            "prefill attention hd={hd} pos0={pos0} ntok={ntok}: {:.3} ms  {:.2} TFLOPS  max err {maxerr:.2e} mean err {meanerr:.2e}",
            dt * 1e3,
            flops / dt / 1e12
        );
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_draft_attention_bench() {
    // Attention of 1..8 tokens at a long context, as in decoding and checking drafts: the decode kernels (pairs where they
    // pay) with OCAK_ATTN_ROWS=0, `attention_parts` without. OCAK_BENCH_HD / OCAK_BENCH_CTX pick a shape.
    let c = VkContext::new().expect("vulkan init");
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok());
    for &(nh, nkv, hd) in &[
        (20, 2, 128),
        (24u32, 8u32, 128u32),
        (32, 8, 128),
        (32, 2, 128),
        (16, 16, 128),
        (16, 8, 128),
        (64, 8, 64),
        (32, 32, 64),
        (16, 4, 256),
        (8, 8, 256),
        (8, 2, 512),
    ] {
        if env("OCAK_BENCH_HD").is_some_and(|v| v != hd) {
            continue;
        }
        for ctx in [60u32, 300, 1000, 4000, 12000, 33000] {
            if env("OCAK_BENCH_CTX").is_some_and(|v| v != ctx) {
                continue;
            }
            let n_pages = (ctx + 16).div_ceil(16) as usize;
            let bytes = (n_pages * kv_page_words(nkv as usize, hd as usize) * 4) as u64;
            // Several caches, as many layers have: more than the last-level cache holds.
            let n_kv = (300_000_000 / bytes).clamp(2, 32) as usize;
            let kvs: Vec<_> = (0..n_kv).map(|_| c.create_device_buffer(bytes).unwrap()).collect();
            let pt: Vec<u32> = (0..n_pages as u32).collect();
            let bpt = c.create_device_buffer((pt.len() * 4) as u64).unwrap();
            c.upload(&bpt, 0, bytemuck::cast_slice(&pt)).unwrap();
            let row = (nh * hd) as u64;
            let bq = c.create_device_buffer(16 * row * 4).unwrap();
            let bo = c.create_device_buffer(16 * row * 4).unwrap();
            let mut line = format!("hd={hd} nh={nh} nkv={nkv} ctx={ctx}, us for");
            for n in [1u32, 2, 4, 8, 12] {
                let run = |k: usize| {
                    let mut rec = c.begin();
                    for i in 0..k {
                        rec.attention_tokens(&bq, 0, &kvs[i % n_kv], 0, &bpt, 0, &bo, 0, nh, nkv, hd, ctx, 0, n);
                        rec.barrier();
                    }
                    rec.finish_and_wait().unwrap();
                };
                run(20);
                let us = (0..5)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        run(32);
                        t.elapsed().as_secs_f64() / 32.0 * 1e6
                    })
                    .fold(f64::MAX, f64::min);
                line += &format!(" {n}: {us:.0}");
            }
            eprintln!("{line}");
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_row_tiles_bench() {
    // Matvecs for 2 to 8 tokens (drafts, several chats) in the shapes of small and large models. The weight copies are
    // larger than the Infinity Cache together.
    let c = VkContext::new().expect("vulkan init");
    for (k, m) in [(1536usize, 6144usize), (2560, 10240), (4096, 4096), (5120, 17408), (2048, 151936)] {
        let x: Vec<f32> = (0..8 * k).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
        let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        let by = c.create_device_buffer((8 * m * 4) as u64).unwrap();
        for wt in [WType::Q4K, WType::Q5K, WType::Q6K, WType::Q8_0] {
            let raw: Vec<u8> = (0..m * wt.row_bytes(k as u32) as usize)
                .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F)
                .collect();
            let copies = (300_000_000 / raw.len()).clamp(2, 40);
            let bws: Vec<_> = (0..copies)
                .map(|_| {
                    let b = c.create_device_buffer(raw.len() as u64).unwrap();
                    c.upload(&b, 0, &raw).unwrap();
                    b
                })
                .collect();
            let mut line = String::new();
            for batch in 1u32..=6 {
                let run = |n: usize| {
                    let mut rec = c.begin();
                    for i in 0..n {
                        rec.qmv_int8_dispatch(wt, &bws[i % copies], 0, &bx, 0, &by, 0, k as u32, m as u32, batch);
                        rec.barrier();
                    }
                    rec.finish_and_wait().unwrap();
                };
                run(copies);
                let mut dt = f64::MAX;
                for _ in 0..8 {
                    let t = std::time::Instant::now();
                    run(2 * copies);
                    dt = dt.min(t.elapsed().as_secs_f64() / (2 * copies) as f64);
                }
                line += &format!(" {:.1}", dt * 1e6);
            }
            eprintln!("{wt:?} {k}x{m}, us for 1..6 tokens:{line}");
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_small_batch_bench() {
    // Decode-shaped matvecs (Qwen3.8 FFN: k=5120, m=17408). Six weight copies are rotated so
    // the weights come from VRAM rather than the 96 MB Infinity Cache.
    let c = VkContext::new().expect("vulkan init");
    let (k, m) = (5120usize, 17408usize);
    let x: Vec<f32> = (0..32 * k).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by = c.create_device_buffer((32 * m * 4) as u64).unwrap();
    for wt in [
        WType::IQ2XXS,
        WType::IQ2S,
        WType::IQ2XS,
        WType::IQ3XXS,
        WType::IQ3S,
        WType::IQ1S,
        WType::Q2K,
        WType::Q3K,
        WType::Q4K,
        WType::Q6K,
        WType::Q8_0,
        WType::IQ4NL,
        WType::NVFP4,
        WType::PTQ1_0,
        WType::Q2_0,
    ] {
        let rb = wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = (0..m * rb).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F).collect();
        let bws: Vec<_> = (0..6)
            .map(|_| {
                let b = c.create_device_buffer(raw.len() as u64).unwrap();
                c.upload(&b, 0, &raw).unwrap();
                b
            })
            .collect();
        for batch in [1u32, 2, 4, 8, 10, 12, 16, 24, 32] {
            let run = |n: usize| {
                let mut rec = c.begin();
                for i in 0..n {
                    rec.qmm(wt, &bws[i % 6], 0, &bx, 0, &by, 0, k as u32, m as u32, batch);
                }
                rec.finish_and_wait().unwrap();
            };
            run(30);
            let mut dt = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                run(60);
                dt = dt.min(t.elapsed().as_secs_f64() / 60.0);
            }
            eprintln!(
                "{wt:?} batch={batch}: {:.1} us  ({:.0} GB/s weights)",
                dt * 1e6,
                raw.len() as f64 / dt / 1e9
            );
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_decode_shapes_bench() {
    // Decode matvecs at NemoChonk (Mistral 5) shapes: dense IQ2_XS / IQ3_S / Q5_K with small k, and 10-of-512
    // routed IQ2_XS experts (latent 768). Weights rotate over copies larger than the 96 MB Infinity Cache.
    let c = VkContext::new().expect("vulkan init");
    let kmax = 4096usize;
    let x: Vec<f32> = (0..kmax).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by = c.create_device_buffer((262144 * 4) as u64).unwrap();
    let mk = |wt: WType, k: usize, m: usize, copies: usize| {
        let rb = wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = (0..m * rb).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F).collect();
        let bufs: Vec<_> = (0..copies)
            .map(|_| {
                let b = c.create_device_buffer(raw.len() as u64).unwrap();
                c.upload(&b, 0, &raw).unwrap();
                b
            })
            .collect();
        (bufs, raw.len())
    };
    let time = |f: &dyn Fn(&mut crate::Recorder<'_>, usize), n: usize| {
        let run = |n: usize| {
            let mut rec = c.begin();
            for i in 0..n {
                f(&mut rec, i);
            }
            rec.finish_and_wait().unwrap();
        };
        run(n / 2);
        let mut dt = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            run(n);
            dt = dt.min(t.elapsed().as_secs_f64() / n as f64);
        }
        dt
    };
    for (wt, k, m) in [
        (WType::IQ2XS, 3072usize, 9216usize),
        (WType::IQ2XS, 3072, 3072),
        (WType::IQ2XS, 3072, 4096),
        (WType::IQ2XS, 3072, 768),
        (WType::IQ3S, 1536, 3072),
        (WType::IQ3S, 4096, 3072),
        (WType::Q4K, 3072, 4608),
        (WType::Q5K, 3072, 262144),
    ] {
        let copies = (200usize << 20).div_ceil(wt.row_bytes(k as u32) as usize * m).max(2);
        let (bufs, bytes) = mk(wt, k, m, copies);
        let dt = time(&|rec, i| rec.qmv(wt, &bufs[i % copies], 0, &bx, 0, &by, 0, k as u32, m as u32), 60);
        eprintln!("dense {wt:?} k={k} m={m}: {:.1} us ({:.0} GB/s)", dt * 1e6, bytes as f64 / dt / 1e9);
    }
    // Routed experts: 512 stacked experts, 10 used per call with rotating ids (NemoChonk IQ2_XS), then
    // Qwen4-35B-A3B gate/up and down shapes in Q8_0 (`OCAK_QMV_INT8=0` for the float kernel).
    for (wt, k, m, per_slot, n_exp, n_used) in [
        (WType::IQ2XS, 768usize, 4096usize, false, 512usize, 10u32),
        (WType::IQ2XS, 4096, 768, true, 512, 10),
        (WType::Q8_0, 2048, 512, false, 256, 8),
        (WType::Q8_0, 512, 2048, true, 256, 8),
        (WType::Q5K, 2048, 512, false, 256, 8),
        (WType::Q5K, 512, 2048, true, 256, 8),
        (WType::Q2K, 2048, 512, false, 256, 8),
        (WType::Q2K, 512, 2048, true, 256, 8),
        (WType::Q3K, 2048, 512, false, 256, 8),
        (WType::Q3K, 512, 2048, true, 256, 8),
        (WType::IQ2XXS, 2048, 512, false, 256, 8),
        (WType::IQ2XXS, 512, 2048, true, 256, 8),
        (WType::IQ2S, 2048, 512, false, 256, 8),
        (WType::IQ2S, 512, 2048, true, 256, 8),
        (WType::IQ1M, 2048, 512, false, 256, 8),
        (WType::IQ4NL, 2048, 512, false, 256, 8),
    ] {
        let ids: Vec<u32> = (0..64 * n_used as usize).map(|i| ((i * 97 + 13) % n_exp) as u32).collect();
        let bids = c.create_device_buffer((ids.len() * 4) as u64).unwrap();
        c.upload(&bids, 0, bytemuck::cast_slice(&ids)).unwrap();
        let be = c.create_device_buffer((n_used as usize * kmax * 4) as u64).unwrap();
        c.upload(&be, 0, bytemuck::cast_slice(&vec![0.01f32; n_used as usize * kmax]))
            .unwrap();
        let (bufs, bytes) = mk(wt, k, m * n_exp, 1);
        let slice = (bytes / n_exp) as u64;
        let (xb, stride) = if per_slot { (&be, k as u32) } else { (&bx, 0) };
        let dt = time(
            &|rec, i| {
                rec.qmv_id_batch(
                    wt,
                    &bufs[0],
                    &bids,
                    (i % 64) as u32 * n_used,
                    n_used,
                    xb,
                    0,
                    stride,
                    &by,
                    0,
                    k as u32,
                    m as u32,
                    slice,
                )
            },
            60,
        );
        let moved = slice as f64 * n_used as f64;
        eprintln!(
            "experts {wt:?} k={k} m={m} x{n_used}: {:.1} us ({:.0} GB/s)",
            dt * 1e6,
            moved / dt / 1e9
        );
    }
}

#[test]
fn vk_qmm_grouped_matches_qmv() {
    // The matrix units, when on, take over above 128 tokens.
    for batch in [45, 150] {
        qmm_grouped_matches_qmv(batch);
    }
}

fn qmm_grouped_matches_qmv(batch: usize) {
    let c = VkContext::new().expect("vulkan init");
    if !c.has_fp16() {
        return;
    }
    eprintln!("{}, matrix units: {:?}", c.device_name(), c.coopmat);
    let (k, m, n_exp, n_used) = (512usize, 70usize, 6usize, 2usize);
    let mut s = 0x9E37_79B9u64;
    let mut next = || -> u32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    // Routing: n_used distinct experts per token, skewed so some experts exceed one 32-column tile.
    let mut ids = Vec::new();
    for _ in 0..batch {
        let a = if next() % 3 == 0 { (next() % n_exp as u32) as usize } else { 0 };
        let mut b = (next() % n_exp as u32) as usize;
        if b == a {
            b = (a + 1) % n_exp;
        }
        ids.push(a as u32);
        ids.push(b as u32);
    }
    let x: Vec<f32> = (0..batch * k).map(|i| ((i % 37) as f32 - 18.0) * 0.03).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let bids = c.create_device_buffer((ids.len() * 4) as u64).unwrap();
    c.upload(&bids, 0, bytemuck::cast_slice(&ids)).unwrap();
    let blist = c.create_device_buffer((n_exp * (batch + 1) * 4) as u64).unwrap();
    let n_ent = batch * n_used;
    let by_g = c.create_device_buffer((n_ent * m * 4) as u64).unwrap();
    let by_r = c.create_device_buffer((n_ent * m * 4) as u64).unwrap();
    for (wt, mmq) in [
        WType::IQ3S,
        WType::Q4K,
        WType::IQ4NL,
        WType::Q8_0,
        WType::NVFP4,
        WType::PTQ1_0,
        WType::Q2_0,
        WType::Q6K,
        WType::IQ2S,
        WType::IQ2XXS,
        WType::IQ2XS,
        WType::IQ3XXS,
        WType::IQ1S,
        WType::IQ1M,
        WType::Q5_0,
        WType::Q4_0,
        WType::Q5K,
        WType::Q2K,
        WType::Q3K,
        WType::IQ4XS,
        WType::Q5_1,
        WType::MXFP4,
    ]
    .into_iter()
    .flat_map(|wt| [(wt, false), (wt, true)])
    {
        let rb = wt.row_bytes(k as u32) as usize;
        let slice = m * rb;
        let mut raw: Vec<u8> = (0..n_exp * slice).map(|_| (next() & 0x3F) as u8).collect();
        fix_mxfp4_exponents(wt, &mut raw);
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        // Expert mode: entry e = t * n_used + slot reads X row t.
        let mut rec = c.begin();
        rec.set_mmq(mmq);
        rec.moe_group(&bids, &blist, n_ent as u32, n_exp as u32, batch as u32);
        rec.barrier();
        assert!(rec.qmm_grouped(
            wt,
            &bw,
            0,
            slice as u64,
            &bx,
            0,
            k as u32,
            n_used as u32,
            batch as u32,
            &by_g,
            0,
            k as u32,
            m as u32,
            n_exp as u32,
            Some(&blist),
            batch as u32
        ));
        for (e, &ex) in ids.iter().enumerate() {
            rec.qmv_classic(
                wt,
                &bw,
                ex as u64 * slice as u64,
                &bx,
                ((e / n_used) * k) as u64,
                &by_r,
                (e * m) as u64,
                k as u32,
                m as u32,
            );
        }
        rec.finish_and_wait().unwrap();
        let mut yg = vec![0f32; n_ent * m];
        let mut yr = vec![0f32; n_ent * m];
        c.download(&by_g, 0, bytemuck::cast_slice_mut(&mut yg)).unwrap();
        c.download(&by_r, 0, bytemuck::cast_slice_mut(&mut yr)).unwrap();
        let scale = yr.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
        assert!(scale > 1e-3, "{wt:?}: values too small to compare");
        // fp16 tiles: ~5e-4 of scale; int8 activations: ~2e-4 mean, up to ~1e-2 per element.
        let tol = if mmq && qmmq_index(wt).is_some() { 2e-2 } else { 3e-3 };
        for i in 0..n_ent * m {
            assert!(
                (yg[i] - yr[i]).abs() <= tol * scale,
                "grouped(list) {wt:?} mmq={mmq} idx={i}: {} vs {}",
                yg[i],
                yr[i]
            );
        }
        // Head mode: group g = head, entry = t * n_groups + g, X rows strided.
        let (nh, stride) = (3usize, k + 64);
        let cols = 15usize;
        let xh: Vec<f32> = (0..cols * nh * stride).map(|i| ((i % 41) as f32 - 20.0) * 0.02).collect();
        let bxh = c.create_device_buffer((xh.len() * 4) as u64).unwrap();
        c.upload(&bxh, 0, bytemuck::cast_slice(&xh)).unwrap();
        let mut rec = c.begin();
        assert!(rec.qmm_grouped(
            wt,
            &bw,
            0,
            slice as u64,
            &bxh,
            0,
            stride as u32,
            1,
            (cols * nh) as u32,
            &by_g,
            0,
            k as u32,
            m as u32,
            nh as u32,
            None,
            cols as u32
        ));
        for t in 0..cols {
            for h in 0..nh {
                let e = t * nh + h;
                rec.qmv_classic(
                    wt,
                    &bw,
                    (h * slice) as u64,
                    &bxh,
                    (e * stride) as u64,
                    &by_r,
                    (e * m) as u64,
                    k as u32,
                    m as u32,
                );
            }
        }
        rec.finish_and_wait().unwrap();
        let n = cols * nh * m;
        c.download(&by_g, 0, bytemuck::cast_slice_mut(&mut yg[..n])).unwrap();
        c.download(&by_r, 0, bytemuck::cast_slice_mut(&mut yr[..n])).unwrap();
        let scale = yr[..n].iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
        for i in 0..n {
            assert!(
                (yg[i] - yr[i]).abs() <= 3e-3 * scale,
                "grouped(heads) {wt:?} idx={i}: {} vs {}",
                yg[i],
                yr[i]
            );
        }
    }
}

#[test]
fn vk_qmv_multi_matches_classic() {
    let c = VkContext::new().expect("vulkan init");
    let (k, m) = (512usize, 37usize);
    let mut s = 0xBADC_0FFEu64;
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u8
    };
    let x: Vec<f32> = (0..8 * k).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by_a = c.create_device_buffer((8 * m * 4) as u64).unwrap();
    let by_b = c.create_device_buffer((8 * m * 4) as u64).unwrap();
    for wt in [
        WType::Q4K,
        WType::Q5K,
        WType::Q6K,
        WType::Q2K,
        WType::Q3K,
        WType::Q8_0,
        WType::Q4_0,
        WType::Q5_0,
        WType::Q5_1,
        WType::F16,
        WType::F32,
        WType::BF16,
        WType::IQ3S,
        WType::IQ3XXS,
        WType::IQ2XS,
        WType::IQ2S,
        WType::IQ2XXS,
        WType::IQ1S,
        WType::IQ1M,
        WType::IQ4XS,
        WType::IQ4NL,
        WType::NVFP4,
    ] {
        let rb = wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = if wt == WType::F32 {
            let f: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
            bytemuck::cast_slice(&f).to_vec()
        } else {
            (0..m * rb).map(|_| next_u8() & 0x3F).collect()
        };
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        for batch in 1..=8u32 {
            let mut rec = c.begin();
            rec.set_mmq(false);
            rec.qmm(wt, &bw, 0, &bx, 0, &by_a, 0, k as u32, m as u32, batch);
            for b in 0..batch as usize {
                rec.qmv_classic(wt, &bw, 0, &bx, (b * k) as u64, &by_b, (b * m) as u64, k as u32, m as u32);
            }
            rec.finish_and_wait().unwrap();
            let n = batch as usize * m;
            let mut ya = vec![0f32; n];
            let mut yb = vec![0f32; n];
            c.download(&by_a, 0, bytemuck::cast_slice_mut(&mut ya)).unwrap();
            c.download(&by_b, 0, bytemuck::cast_slice_mut(&mut yb)).unwrap();
            for i in 0..n {
                let tol = 1e-3 + 1e-4 * yb[i].abs();
                assert!(
                    (ya[i] - yb[i]).abs() <= tol,
                    "qmv_multi {wt:?} batch={batch} idx={i}: {} vs {}",
                    ya[i],
                    yb[i]
                );
            }
        }
    }
}

#[test]
fn vk_qmv_id_matches_classic() {
    let c = VkContext::new().expect("vulkan init");
    let (k, m, n_exp, count) = (512usize, 33usize, 5usize, 3usize);
    let mut s = 0x00DD_BA11_u64;
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u8
    };
    let ids: Vec<u32> = vec![9, 9, 4, 0, 2]; // slots 2..5 used (slot_base = 2)
    let bids = c.create_device_buffer((ids.len() * 4) as u64).unwrap();
    c.upload(&bids, 0, bytemuck::cast_slice(&ids)).unwrap();
    let x: Vec<f32> = (0..count * k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by_a = c.create_device_buffer((count * m * 4) as u64).unwrap();
    let by_b = c.create_device_buffer((count * m * 4) as u64).unwrap();
    for wt in [
        WType::IQ3S,
        WType::Q8_0,
        WType::Q4K,
        WType::Q5K,
        WType::Q6K,
        WType::IQ2XS,
        WType::NVFP4,
        WType::Q2K,
        WType::IQ1S,
        WType::IQ2XXS,
        WType::IQ2S,
        WType::IQ1M,
        WType::Q3K,
        WType::IQ4NL,
        WType::PTQ1_0,
        WType::Q2_0,
    ] {
        let slice = m * wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = (0..n_exp * slice).map(|_| next_u8() & 0x3F).collect();
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        let mut rec = c.begin();
        rec.qmv_id_batch(
            wt,
            &bw,
            &bids,
            2,
            count as u32,
            &bx,
            0,
            k as u32,
            &by_a,
            0,
            k as u32,
            m as u32,
            slice as u64,
        );
        let int8 = matches!(
            wt,
            WType::Q4K
                | WType::Q5K
                | WType::Q6K
                | WType::IQ4XS
                | WType::IQ3S
                | WType::IQ3XXS
                | WType::IQ2XS
                | WType::Q8_0
                | WType::Q2K
                | WType::IQ2XXS
                | WType::IQ2S
                | WType::IQ1S
                | WType::IQ1M
                | WType::Q3K
                | WType::IQ4NL
                | WType::Q2_0
        );
        for sl in 0..count {
            let e = ids[2 + sl] as u64;
            if int8 {
                // The integer-dot id kernel must equal the dense integer-dot matvec on the same slice and input row.
                assert!(rec.qmv_int8_dispatch(
                    wt,
                    &bw,
                    e * slice as u64,
                    &bx,
                    (sl * k) as u64,
                    &by_b,
                    (sl * m) as u64,
                    k as u32,
                    m as u32,
                    1
                ));
                rec.barrier();
                continue;
            }
            rec.qmv_classic(
                wt,
                &bw,
                e * slice as u64,
                &bx,
                (sl * k) as u64,
                &by_b,
                (sl * m) as u64,
                k as u32,
                m as u32,
            );
        }
        rec.finish_and_wait().unwrap();
        let mut ya = vec![0f32; count * m];
        let mut yb = vec![0f32; count * m];
        c.download(&by_a, 0, bytemuck::cast_slice_mut(&mut ya)).unwrap();
        c.download(&by_b, 0, bytemuck::cast_slice_mut(&mut yb)).unwrap();
        let (abs, rel) = match wt {
            WType::Q2_0 => (1e-3, 1e-4),
            _ if int8 => (1.0, 5e-3),
            _ => (1e-3, 1e-4),
        };
        for i in 0..count * m {
            assert!(
                (ya[i] - yb[i]).abs() <= abs + rel * yb[i].abs(),
                "qmv_id {wt:?} idx={i}: {} vs {}",
                ya[i],
                yb[i]
            );
        }
    }
}

#[test]
fn vk_qmm_tiled_matches_qmv() {
    let c = VkContext::new().expect("vulkan init");
    // m and batch deliberately not multiples of the 64x128 tile; the second shape (small m,
    // large k) takes the split-K path.
    for (k, m, batch) in [(512usize, 70usize, 75usize), (4608, 24, 200)] {
        let mut s = 0x1234_5678u64;
        let mut next_u8 = || -> u8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u8
        };
        let x: Vec<f32> = (0..batch * k).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        let by_qmm = c.create_device_buffer((batch * m * 4) as u64).unwrap();
        let by_qmv = c.create_device_buffer((batch * m * 4) as u64).unwrap();
        for wt in [
            WType::Q4K,
            WType::Q5K,
            WType::Q6K,
            WType::Q2K,
            WType::Q3K,
            WType::Q8_0,
            WType::Q4_0,
            WType::Q5_0,
            WType::Q5_1,
            WType::F16,
            WType::F32,
            WType::IQ3S,
            WType::IQ3XXS,
            WType::IQ2XS,
            WType::IQ2S,
            WType::IQ2XXS,
            WType::IQ1S,
            WType::IQ1M,
            WType::IQ4XS,
            WType::IQ4NL,
            WType::BF16,
            WType::NVFP4,
        ] {
            let rb = wt.row_bytes(k as u32) as usize;
            let raw: Vec<u8> = if wt == WType::F32 {
                let f: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
                bytemuck::cast_slice(&f).to_vec()
            } else {
                (0..m * rb).map(|_| next_u8() & 0x3F).collect()
            };
            let bw = c.create_device_buffer(raw.len() as u64).unwrap();
            c.upload(&bw, 0, &raw).unwrap();
            let mut rec = c.begin();
            rec.set_mmq(false);
            rec.qmm(wt, &bw, 0, &bx, 0, &by_qmm, 0, k as u32, m as u32, batch as u32);
            for b in 0..batch {
                rec.qmv_classic(wt, &bw, 0, &bx, (b * k) as u64, &by_qmv, (b * m) as u64, k as u32, m as u32);
            }
            rec.finish_and_wait().unwrap();
            let mut y_qmm = vec![0f32; batch * m];
            let mut y_qmv = vec![0f32; batch * m];
            c.download(&by_qmm, 0, bytemuck::cast_slice_mut(&mut y_qmm)).unwrap();
            c.download(&by_qmv, 0, bytemuck::cast_slice_mut(&mut y_qmv)).unwrap();
            // The tiled kernel stages weights and activations as fp16 in shared memory (like
            // llama.cpp's mul_mm), so allow fp16-level error relative to the output scale. Indexing
            // bugs produce errors on the order of the scale itself.
            let scale = y_qmv.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
            for i in 0..batch * m {
                let tol = 3e-3 * scale; // observed max ~5e-4
                assert!(
                    (y_qmm[i] - y_qmv[i]).abs() <= tol,
                    "tiled qmm vs qmv mismatch for {wt:?} k={k} m={m} idx={i}: qmm={} qmv={}",
                    y_qmm[i],
                    y_qmv[i]
                );
            }
        }
    }
}

/// Gives random MXFP4 blocks (an exponent byte, then 16 bytes of values) the exponents of real weights. With random ones all
/// products are far below the tolerance, and a kernel that returns zeros passes.
fn fix_mxfp4_exponents(wt: WType, raw: &mut [u8]) {
    if wt == WType::MXFP4 {
        for b in raw.chunks_exact_mut(17) {
            b[0] = 112 + (b[0] & 0x0F);
        }
    }
}

#[test]
fn vk_qmm_int8_matches_qmv() {
    let c = VkContext::new().expect("vulkan init");
    eprintln!("{}, matrix units: {:?}", c.device_name(), c.coopmat);
    // m and batch not multiples of the 64x128 tile; k spans two 256-blocks. The second shape
    // (small m, large k) takes the split-K path; the third and fourth are short prompts (one narrow tile).
    for (k, m, batch) in [
        (512usize, 70usize, 150usize),
        (4608, 48, 200),
        (512, 70, 75),
        (4608, 48, 128),
        (512, 64, 512),
        (2560, 129, 257),
    ] {
        let mut s = 0x0BAD_F00Du64;
        let mut next_u8 = || -> u8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u8
        };
        // Activations with varying magnitude per 32-block, including all-zero blocks.
        let x: Vec<f32> = (0..batch * k)
            .map(|i| {
                if (i / 32) % 17 == 5 {
                    0.0
                } else {
                    ((i * 7 % 31) as f32 - 15.0) * 0.05 * (1.0 + (i / 32 % 5) as f32)
                }
            })
            .collect();
        let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        // Filled with a marker, plus a margin: rows the kernel skips and writes past the end both show.
        const UNWRITTEN: f32 = -777.0;
        const MARGIN: usize = 1024;
        let marks = vec![UNWRITTEN; batch * m + MARGIN];
        let by_a = c.create_device_buffer((marks.len() * 4) as u64).unwrap();
        let by_b = c.create_device_buffer((batch * m * 4) as u64).unwrap();
        let by_ref = c.create_device_buffer((batch * m * 4) as u64).unwrap();
        for wt in [
            WType::Q4K,
            WType::Q5K,
            WType::Q6K,
            WType::Q8_0,
            WType::Q2K,
            WType::Q3K,
            WType::IQ4NL,
            WType::IQ4XS,
            WType::IQ3S,
            WType::IQ3XXS,
            WType::IQ2XS,
            WType::IQ2S,
            WType::IQ2XXS,
            WType::IQ1S,
            WType::IQ1M,
            WType::NVFP4,
            WType::PTQ1_0,
            WType::Q2_0,
            WType::Q5_0,
            WType::Q4_0,
            WType::Q5_1,
            WType::MXFP4,
        ] {
            let rb = wt.row_bytes(k as u32) as usize;
            let mut raw: Vec<u8> = (0..m * rb).map(|_| next_u8() & 0x3F).collect();
            fix_mxfp4_exponents(wt, &mut raw);
            let bw = c.create_device_buffer(raw.len() as u64).unwrap();
            c.upload(&bw, 0, &raw).unwrap();
            c.upload(&by_a, 0, bytemuck::cast_slice(&marks)).unwrap();
            let mut rec = c.begin();
            rec.set_defer_barriers(true);
            assert!(rec.qmm_int8(wt, &bw, 0, &bx, 0, &by_a, 0, k as u32, m as u32, batch as u32));
            // A second matmul on the same X reuses the quantized activations.
            assert!(!rec.q8_cache.is_empty());
            assert!(rec.qmm_int8(wt, &bw, 0, &bx, 0, &by_b, 0, k as u32, m as u32, batch as u32));
            rec.barrier();
            for b in 0..batch {
                rec.qmv_classic(wt, &bw, 0, &bx, (b * k) as u64, &by_ref, (b * m) as u64, k as u32, m as u32);
            }
            rec.barrier();
            rec.finish_and_wait().unwrap();
            let mut ya = vec![0f32; marks.len()];
            let mut yb = vec![0f32; batch * m];
            let mut yr = vec![0f32; batch * m];
            c.download(&by_a, 0, bytemuck::cast_slice_mut(&mut ya)).unwrap();
            c.download(&by_b, 0, bytemuck::cast_slice_mut(&mut yb)).unwrap();
            c.download(&by_ref, 0, bytemuck::cast_slice_mut(&mut yr)).unwrap();
            let past = ya.split_off(batch * m);
            assert!(
                past.iter().all(|&v| v == UNWRITTEN),
                "{wt:?} k={k} m={m} batch={batch}: wrote past the output"
            );
            let skipped = ya.iter().filter(|&&v| v == UNWRITTEN).count();
            assert_eq!(skipped, 0, "{wt:?} k={k} m={m} batch={batch}: values never written");
            assert_eq!(ya, yb, "{wt:?}: reused quantization differs");
            // int8 activations (like llama.cpp's q8_1 MMQ): error ~ amax/254 per element.
            let scale = yr.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
            assert!(scale > 1e-3, "{wt:?}: values too small to compare");
            let mut sum_err = 0f64;
            for i in 0..batch * m {
                let e = (ya[i] - yr[i]).abs();
                sum_err += e as f64;
                assert!(
                    e <= 2e-2 * scale,
                    "int8 qmm vs qmv mismatch for {wt:?} idx={i}: {} vs {}",
                    ya[i],
                    yr[i]
                );
            }
            let mean = sum_err / (batch * m) as f64;
            eprintln!("{wt:?}: int8 max-scale {scale} mean err {mean:.3e}");
            assert!(mean <= 3e-3 * scale as f64, "{wt:?}: mean error {mean} too high (scale {scale})");
        }
    }
}

/// Whether a SPIR-V module contains the instruction `op`.
fn has_spirv_op(spv: &[u8], op: u32) -> bool {
    let w: Vec<u32> = spv.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let mut i = 5;
    while i < w.len() {
        if w[i] & 0xffff == op {
            return true;
        }
        i += ((w[i] >> 16) as usize).max(1);
    }
    false
}

/// The builds of the dense int8 prefill matmuls behind `OCAK_QMM_ACC` give the bits of the plain ones.
///
/// The setting is read when the context is created, so each value takes a run of its own, of the same test program:
/// first without it, which writes the reference outputs to a folder in the temporary directory, then with auto.
/// `OCAK_QMM_ACC_TEST` says which run is meant, and `OCAK_GPU_PROFILE=1` records which build each matmul used:
///   OCAK_GPU_PROFILE=1 OCAK_QMM_ACC_TEST=ref                    (test program) --exact --ignored ...
///   OCAK_GPU_PROFILE=1 OCAK_QMM_ACC_TEST=auto OCAK_QMM_ACC=auto (test program) --exact --ignored ...
/// A run fails without them, without the reference, or where auto has nothing to choose (unknown compute units).
#[test]
#[ignore = "two runs: without OCAK_QMM_ACC, which writes the reference, then with auto"]
fn vk_qmm_acc_builds_match_plain_bitwise() {
    use crate::select::QmmBuild;
    use std::hash::Hasher;
    const OP_SDOT_ACC_SAT: u32 = 4453;
    macro_rules! formats {
        ($($ty:ident $fmt:literal)*) => {
            [$((WType::$ty, $fmt, [
                &include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_", $fmt, ".spv"))[..],
                &include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_acc_", $fmt, ".spv"))[..],
            ])),*]
        };
    }
    let formats = formats!(Q6K "q6_k" Q8_0 "q8_0" IQ4XS "iq4_xs" IQ3S "iq3_s" IQ3XXS "iq3_xxs" IQ2XS "iq2_xs" IQ2S "iq2_s"
        IQ2XXS "iq2_xxs");
    for (_, fmt, [plain, acc]) in &formats {
        assert!(!has_spirv_op(plain, OP_SDOT_ACC_SAT), "{fmt}: the plain build accumulates");
        assert!(has_spirv_op(acc, OP_SDOT_ACC_SAT), "{fmt}: no accumulation");
    }
    let one_group = &include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_acc1_q8_0.spv"))[..];
    assert!(has_spirv_op(one_group, OP_SDOT_ACC_SAT), "q8_0, one workgroup: no accumulation");

    let run = std::env::var("OCAK_QMM_ACC_TEST").expect("OCAK_QMM_ACC_TEST=ref or auto must say which run this is");
    let auto = match run.as_str() {
        "ref" => false,
        "auto" => true,
        _ => panic!("OCAK_QMM_ACC_TEST={run}: ref or auto"),
    };
    assert_eq!(
        std::env::var("OCAK_QMM_ACC").ok().as_deref(),
        auto.then_some("auto"),
        "OCAK_QMM_ACC is not the one of run {run}"
    );
    assert!(crate::profile::gpu_profile(), "needs OCAK_GPU_PROFILE=1");
    assert!(std::env::var_os("OCAK_QMM_SPLITK").is_none() && !crate::select::prefill_q256());
    let c = VkContext::new().expect("vulkan init");
    assert!(!c.use_tn16 && !c.coopmat, "these matmuls run other shaders here");
    assert_eq!(c.pipelines.qmmq_acc.is_empty(), !auto, "auto is the plain build on this GPU");

    // The reference is good for this very program on this GPU only. Its `id` file is written last.
    let mut hash = std::hash::DefaultHasher::new();
    hash.write(&std::fs::read(std::env::current_exe().unwrap()).unwrap());
    let id = format!("{:016x} {}", hash.finish(), c.device_name());
    let dir = std::env::temp_dir().join("ocak-qmm-acc-ref");
    if !auto {
        std::fs::create_dir_all(&dir).unwrap();
        let _ = std::fs::remove_file(dir.join("id"));
    } else {
        let found = std::fs::read_to_string(dir.join("id")).unwrap_or_else(|e| panic!("no reference in {dir:?} ({e}): run ref first"));
        assert_eq!(found, id, "the reference is another program's or another GPU's: run ref again");
    }

    // The shapes of `vk_qmm_int8_matches_qmv` in the formats auto may change, then the ones of the models: (k, m, rows,
    // formats, what auto takes on 80 compute units).
    let all: Vec<WType> = formats.iter().map(|f| f.0).collect();
    let q8 = || vec![WType::Q8_0];
    let mut shapes: Vec<(usize, usize, usize, Vec<WType>, Option<QmmBuild>)> = [
        (512usize, 70usize, 150usize),
        (4608, 48, 200),
        (512, 70, 75),
        (4608, 48, 128),
        (512, 64, 512),
        (2560, 129, 257),
    ]
    .map(|(k, m, batch)| (k, m, batch, all.clone(), None))
    .into();
    shapes.extend([
        // Qwen4: hc_down (K cut in 3), then the shared expert's up, ssm_out and the shared expert's down.
        (8192, 260, 3072, q8(), Some(QmmBuild::Plain)),
        (2048, 512, 3072, q8(), Some(QmmBuild::AccOneGroup)),
        (4096, 2048, 3072, q8(), Some(QmmBuild::AccOneGroup)),
        (512, 2048, 3072, q8(), Some(QmmBuild::Acc)),
        // Muse: attn_q (K cut in 3), then ffn_down.
        (6656, 4096, 256, vec![WType::IQ3XXS, WType::IQ3S], Some(QmmBuild::Acc)),
        (19968, 6656, 256, vec![WType::IQ3S], Some(QmmBuild::Plain)),
    ]);
    // Marks what is not written: a NaN no matmul gives.
    const UNWRITTEN: u32 = 0x7fc0_dead;
    const MARGIN: usize = 1024;
    let (mut used, mut failed, mut witness) = ([0u32; 3], Vec::new(), false);
    for (k, m, batch, types, on_80) in shapes {
        for extreme in [false, true] {
            let types: Vec<WType> = types.iter().copied().filter(|&t| !extreme || t == WType::Q8_0).collect();
            if types.is_empty() {
                continue;
            }
            let x: Vec<f32> = (0..batch * k)
                .map(|i| match (extreme, i / k % 5) {
                    (false, _) if (i / 32) % 17 == 5 => 0.0,
                    (false, _) => ((i * 7 % 31) as f32 - 15.0) * 0.05 * (1.0 + (i / 32 % 5) as f32),
                    // Rows of one sign give the largest sums with weights of one sign; alternating ones cancel out.
                    (_, 0) => 1000.0,
                    (_, 1) => -1000.0,
                    (_, 2) => [1000.0, -1000.0][i % 2],
                    (_, 3) => [1000.0, -1000.0][i / 4 % 2],
                    _ => 0.0,
                })
                .collect();
            let bx = c.create_device_buffer_from_slice(bytemuck::cast_slice(&x)).unwrap();
            // The outputs of one matmul as bits, and the build it used.
            let matmul = |wt: WType, fmt: &str, raw: &[u8]| {
                let what = format!("{fmt} k={k} m={m} batch={batch}");
                let bw = c.create_device_buffer_from_slice(raw).unwrap();
                let by = c
                    .create_device_buffer_from_slice(bytemuck::cast_slice(&vec![UNWRITTEN; batch * m + MARGIN]))
                    .unwrap();
                let mut rec = c.begin();
                rec.set_defer_barriers(true);
                assert!(rec.qmm_int8(wt, &bw, 0, &bx, 0, &by, 0, k as u32, m as u32, batch as u32));
                rec.barrier();
                let names: Vec<&str> = rec.exec.q_names.iter().copied().filter(|n| n.starts_with("qmmq_")).collect();
                assert_eq!(names.len(), 1, "{what}: {names:?}");
                let name = names[0].split(' ').next().unwrap();
                let build = [QmmBuild::Plain, QmmBuild::Acc, QmmBuild::AccOneGroup]
                    .into_iter()
                    .zip(["qmmq_", "qmmq_acc_", "qmmq_acc1_"])
                    .find(|(_, p)| name.strip_prefix(p) == Some(fmt));
                let build = build.unwrap_or_else(|| panic!("{what}: ran {name}")).0;
                rec.finish_and_wait().unwrap();
                let mut y = vec![0u32; batch * m + MARGIN];
                c.download(&by, 0, bytemuck::cast_slice_mut(&mut y)).unwrap();
                let past = y.split_off(batch * m);
                assert!(past.iter().all(|&v| v == UNWRITTEN), "{what}: wrote past the output");
                assert!(
                    y.iter().all(|&v| f32::from_bits(v).is_finite()),
                    "{what}: values never written, or not finite"
                );
                (y, build)
            };
            let mut rng = Lcg(0x0BAD_F00D);
            for wt in types {
                let fmt = formats.iter().find(|f| f.0 == wt).unwrap().1;
                let mut raw: Vec<u8> = (0..m * wt.row_bytes(k as u32) as usize).map(|_| rng.next() as u8).collect();
                if extreme {
                    // Q8_0 blocks: an fp16 scale, then 32 weights from -128 to 127. Row 0 is all -128, row 1 all 127.
                    for (i, blk) in raw.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                        blk[0..2].copy_from_slice(&f16::from_f32(0.03 + rng.f() * 0.02).to_le_bytes());
                        match i / (k / 32) {
                            0 => blk[2..].fill(0x80),
                            1 => blk[2..].fill(0x7f),
                            _ => {}
                        }
                    }
                } else {
                    raw.iter_mut().for_each(|b| *b &= 0x3f);
                    fix_mxfp4_exponents(wt, &mut raw);
                }
                let what = format!("{fmt}-{k}x{m}x{batch}{}", if extreme { "-extreme" } else { "" });
                let (y, build) = matmul(wt, fmt, &raw);
                used[build as usize] += 1;
                assert!(auto || build == QmmBuild::Plain, "{what}: ran {build:?}");
                if let (Some(want), 80) = (on_80, c.qmm_cus) {
                    assert_eq!(build, want, "{what}");
                }
                let nonzero = y.iter().filter(|&&v| f32::from_bits(v) != 0.0).count();
                assert!(nonzero > y.len() / 2, "{what}: only {nonzero} of {} values are not zero", y.len());
                let file = dir.join(format!("{what}.bin"));
                let reference: Vec<u32> = if !auto {
                    std::fs::write(&file, bytemuck::cast_slice(&y)).unwrap();
                    y
                } else {
                    let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("no reference for {what}: {e}"));
                    let reference: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
                    assert_eq!(reference.len(), y.len(), "{what}: reference of another size");
                    let differ: Vec<usize> = (0..y.len()).filter(|&i| y[i] != reference[i]).collect();
                    if let Some(&i) = differ.first() {
                        let (a, b) = (f32::from_bits(reference[i]), f32::from_bits(y[i]));
                        let (n, t, row) = (differ.len(), i / m, i % m);
                        failed.push(format!(
                            "{what} ({build:?}): {n} values differ, first at token {t} row {row}: {a:e} plain, {b:e}"
                        ));
                    }
                    reference
                };
                // The comparison sees one weight that is off by one, in the row where it is and nowhere else.
                if extreme && !witness {
                    let last = 2 * wt.row_bytes(k as u32) as usize - 1;
                    assert_eq!(raw[last], 0x7f);
                    raw[last] = 0x7e;
                    let (z, _) = matmul(wt, fmt, &raw);
                    let differ: Vec<usize> = (0..z.len()).filter(|&i| z[i] != reference[i]).collect();
                    assert!(differ.iter().any(|i| i % m == 1), "{what}: a changed weight went unseen");
                    if failed.is_empty() {
                        assert!(differ.iter().all(|i| i % m == 1), "{what}: a changed weight changed other rows");
                    }
                    witness = true;
                }
            }
        }
    }
    let [plain, acc, one] = used;
    println!(
        "run {run}, {id}: {plain} plain, {acc} Acc, {one} AccOneGroup matmuls (by pipeline name), {} differ",
        failed.len()
    );
    assert!(witness, "the witness did not run");
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
    assert!(c.qmm_cus != 80 || used.iter().all(|&n| n > 0), "auto left a build out: {used:?}");
    if !auto {
        std::fs::write(dir.join("id"), id).unwrap();
    }
}

#[test]
fn vk_qmv_int8_matches_classic() {
    let c = VkContext::new().expect("vulkan init");
    let (k, m) = (1024usize, 37usize);
    let mut s = 0x5EED_1234u64;
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u8
    };
    let x: Vec<f32> = (0..8 * k)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.07 * (1.0 + (i / 32 % 3) as f32))
        .collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by_a = c.create_device_buffer((8 * m * 4) as u64).unwrap();
    let by_b = c.create_device_buffer((8 * m * 4) as u64).unwrap();
    for wt in [
        WType::Q4K,
        WType::Q5K,
        WType::Q6K,
        WType::Q8_0,
        WType::Q2K,
        WType::Q3K,
        WType::IQ4NL,
        WType::IQ4XS,
        WType::IQ3S,
        WType::IQ3XXS,
        WType::IQ2XS,
        WType::IQ2S,
        WType::IQ2XXS,
        WType::IQ1S,
        WType::IQ1M,
        WType::NVFP4,
        WType::PTQ1_0,
        WType::Q2_0,
        WType::Q5_0,
        WType::Q4_0,
        WType::Q5_1,
    ] {
        let rb = wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = if wt == WType::PTQ1_0 {
            (0..m * rb)
                .map(|i| {
                    let v = next_u8();
                    if (i % rb) % 28 < 26 {
                        v
                    } else {
                        v & 0x3F
                    }
                })
                .collect()
        } else {
            (0..m * rb).map(|_| next_u8() & 0x3F).collect()
        };
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        for batch in [1usize, 3, 8] {
            let mut rec = c.begin();
            assert!(rec.qmv_int8_dispatch(wt, &bw, 0, &bx, 0, &by_a, 0, k as u32, m as u32, batch as u32));
            for b in 0..batch {
                rec.qmv_classic(wt, &bw, 0, &bx, (b * k) as u64, &by_b, (b * m) as u64, k as u32, m as u32);
            }
            rec.finish_and_wait().unwrap();
            let mut ya = vec![0f32; batch * m];
            let mut yb = vec![0f32; batch * m];
            c.download(&by_a, 0, bytemuck::cast_slice_mut(&mut ya)).unwrap();
            c.download(&by_b, 0, bytemuck::cast_slice_mut(&mut yb)).unwrap();
            let scale = yb.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
            let mut sum = 0f64;
            for i in 0..batch * m {
                let e = (ya[i] - yb[i]).abs();
                sum += e as f64;
                assert!(e <= 2e-2 * scale, "int8 qmv {wt:?} batch={batch} idx={i}: {} vs {}", ya[i], yb[i]);
            }
            assert!(
                sum / ((batch * m) as f64) <= 3e-3 * scale as f64,
                "int8 qmv {wt:?} batch={batch}: mean error too high"
            );
        }
    }
}

#[test]
fn vk_qmm_matches_qmv() {
    let c = VkContext::new().expect("vulkan init");
    let (k, m, batch) = (512usize, 13usize, 11usize);
    let mut s = 0xCAFE_BABEu64;
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u8
    };
    let x: Vec<f32> = (0..batch * k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by_qmm = c.create_device_buffer((batch * m * 4) as u64).unwrap();
    let by_qmv = c.create_device_buffer((batch * m * 4) as u64).unwrap();

    // batch 11 on a 13-row matrix with mmq=false: at or above `qmmt_min` (9), so this
    // covers the fp16-tiled qmmt path for every format (with fp16 tolerance).
    for wt in [
        WType::Q4K,
        WType::Q6K,
        WType::Q5K,
        WType::Q4_0,
        WType::Q5_0,
        WType::Q5_1,
        WType::Q8_0,
        WType::F16,
        WType::F32,
        WType::BF16,
        WType::Q2K,
        WType::Q3K,
        WType::IQ2S,
        WType::IQ2XS,
        WType::IQ2XXS,
        WType::IQ3S,
        WType::IQ3XXS,
        WType::IQ1S,
        WType::IQ1M,
        WType::IQ4NL,
        WType::IQ4XS,
        WType::MXFP4,
        WType::NVFP4,
    ] {
        let rb = wt.row_bytes(k as u32) as usize;
        let raw: Vec<u8> = if wt == WType::F32 {
            let f: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
            bytemuck::cast_slice(&f).to_vec()
        } else {
            // Keep f16 scales finite (avoid NaN/Inf exponents 0x7C..0x7F in low/high bytes)
            (0..m * rb).map(|_| next_u8() & 0x3F).collect()
        };
        let bw = c.create_device_buffer(raw.len() as u64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        let mut rec = c.begin();
        rec.set_mmq(false);
        rec.qmm(wt, &bw, 0, &bx, 0, &by_qmm, 0, k as u32, m as u32, batch as u32);
        for b in 0..batch {
            rec.qmv_classic(wt, &bw, 0, &bx, (b * k) as u64, &by_qmv, (b * m) as u64, k as u32, m as u32);
        }
        rec.finish_and_wait().unwrap();
        let mut y_qmm = vec![0f32; batch * m];
        let mut y_qmv = vec![0f32; batch * m];
        c.download(&by_qmm, 0, bytemuck::cast_slice_mut(&mut y_qmm)).unwrap();
        c.download(&by_qmv, 0, bytemuck::cast_slice_mut(&mut y_qmv)).unwrap();
        let max_abs = y_qmv.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = 1e-2 + 2e-3 * max_abs;
        for i in 0..batch * m {
            assert!(
                (y_qmm[i] - y_qmv[i]).abs() <= tol,
                "qmm vs qmv mismatch for {wt:?} idx={i}: qmm={} qmv={}",
                y_qmm[i],
                y_qmv[i]
            );
        }
        // Also verify batch=2 (small-batch matvec path)
        let mut rec2 = c.begin();
        rec2.set_mmq(false);
        rec2.qmm(wt, &bw, 0, &bx, 0, &by_qmm, 0, k as u32, m as u32, 2);
        rec2.finish_and_wait().unwrap();
        let mut y_qmm2 = vec![0f32; 2 * m];
        c.download(&by_qmm, 0, bytemuck::cast_slice_mut(&mut y_qmm2)).unwrap();
        for i in 0..2 * m {
            let tol = 1e-3 + 1e-4 * y_qmv[i].abs();
            assert!(
                (y_qmm2[i] - y_qmv[i]).abs() <= tol,
                "qmm2 vs qmv mismatch for {wt:?} idx={i}: qmm2={} qmv={}",
                y_qmm2[i],
                y_qmv[i]
            );
        }
    }
}

/// Split-K decode attention (per-head and GQA kernels) vs the CPU reference over long, paged
/// contexts: group sizes 8, 4, 6 (GQA8 with an idle lane) and 1, head_dim 64/128/256.
#[test]
fn vk_split_decode_attention_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(4242);
    for &(nh, nkv, hd, pos) in &[
        (16usize, 2usize, 128usize, 700usize),
        (16, 4, 256, 900),
        (24, 4, 256, 300),
        (32, 8, 64, 200),
        (8, 8, 128, 400),
    ] {
        let kv_dim = nkv * hd;
        let n_tok = pos + 1;
        let n_pages = n_tok.div_ceil(16) + 3;
        // Shuffled page table.
        let mut pt: Vec<u32> = (0..n_pages as u32).collect();
        for i in (1..pt.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            pt.swap(i, j);
        }
        let k: Vec<f32> = (0..n_tok * kv_dim).map(|_| rng.f()).collect();
        let v: Vec<f32> = (0..n_tok * kv_dim).map(|_| rng.f()).collect();
        let mut kv_cpu = vec![0f32; n_pages * 2 * 16 * kv_dim];
        // The CPU reference attends over the values the GPU cache stores (rounded to the active KV layout).
        let (kr, vr) = (
            kv_rounded(
                &k,
                hd,
                if matches!(kv_mode(), KvMode::Q4 | KvMode::HQ4 | KvMode::HK4V2) {
                    4
                } else {
                    8
                },
                kv_hadamard_k_bs(hd as u32),
            ),
            kv_rounded(
                &v,
                hd,
                match kv_mode() {
                    KvMode::Q8 => 8,
                    KvMode::HK4V2 => 2,
                    _ => 4,
                },
                kv_hadamard_v_bs(hd as u32),
            ),
        );
        for t in 0..n_tok {
            ocak_cpu::ops::kv_write(
                &kr[t * kv_dim..(t + 1) * kv_dim],
                &vr[t * kv_dim..(t + 1) * kv_dim],
                &mut kv_cpu,
                0,
                &pt,
                t,
                kv_dim,
            );
        }
        let bkv = c.create_device_buffer((n_pages * kv_page_words(nkv, hd) * 4) as u64).unwrap();
        let bpt = c.create_device_buffer((pt.len() * 4) as u64).unwrap();
        let bk = c.create_device_buffer((k.len() * 4) as u64).unwrap();
        let bv = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&pt)).unwrap();
        c.upload(&bk, 0, bytemuck::cast_slice(&k)).unwrap();
        c.upload(&bv, 0, bytemuck::cast_slice(&v)).unwrap();
        let q: Vec<f32> = (0..nh * hd).map(|_| rng.f()).collect();
        let bq = c.create_device_buffer((q.len() * 4) as u64).unwrap();
        let bo = c.create_device_buffer((q.len() * 4) as u64).unwrap();
        c.upload(&bq, 0, bytemuck::cast_slice(&q)).unwrap();
        let mut rec = c.begin();
        rec.kv_write_batch(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, 0, kv_dim as u32, hd as u32, n_tok as u32);
        rec.barrier();
        rec.attention(&bq, 0, &bkv, 0, &bpt, 0, &bo, 0, nh as u32, nkv as u32, hd as u32, pos as u32);
        rec.finish_and_wait().unwrap();
        let mut a_gpu = vec![0f32; nh * hd];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        let mut a_cpu = vec![0f32; nh * hd];
        ocak_cpu::ops::attention(&q, &kv_cpu, 0, &pt, &mut a_cpu, nh, nkv, hd, pos);
        let err = a_cpu.iter().zip(&a_gpu).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(err < 2e-3, "(nh {nh}, nkv {nkv}, hd {hd}, pos {pos}): max err {err}");
    }
}

/// Merges put off until every row's split pass has run (drafts, several requests) against each right after its own. The
/// rows need more scratch than there is, so it is reused while merges wait.
#[test]
fn vk_held_attention_merges_match_bitwise() {
    let c = ctx();
    let mut rng = Lcg(77);
    let (nh, nkv, hd, n_tok) = (16usize, 4usize, 128usize, 900usize);
    let kv_dim = nkv * hd;
    let n_pages = n_tok.div_ceil(16);
    let up = |v: &[f32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let mut rand = |n: usize| (0..n).map(|_| rng.f()).collect::<Vec<f32>>();
    let (bk, bv) = (up(&rand(n_tok * kv_dim)), up(&rand(n_tok * kv_dim)));
    let bpt = c.create_device_buffer((n_pages * 4) as u64).unwrap();
    c.upload(&bpt, 0, bytemuck::cast_slice(&(0..n_pages as u32).collect::<Vec<_>>()))
        .unwrap();
    let bkv = c.create_device_buffer((n_pages * kv_page_words(nkv, hd) * 4) as u64).unwrap();
    let mut rec = c.begin();
    rec.kv_write_batch(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, 0, kv_dim as u32, hd as u32, n_tok as u32);
    rec.finish_and_wait().unwrap();
    // How many rows fill the scratch.
    let one = up(&rand(nh * hd));
    let mut rec = c.begin();
    rec.attention(&one, 0, &bkv, 0, &bpt, 0, &one, 0, nh as u32, nkv as u32, hd as u32, 700);
    let rows = (c.attn_scratch_bytes / rec.scratch_cursor) as usize + 3;
    rec.finish_and_wait().unwrap();
    let q = rand(rows * nh * hd);
    let run = |hold: bool| {
        let (bq, bo) = (up(&q), c.create_device_buffer((q.len() * 4) as u64).unwrap());
        let mut rec = c.begin();
        rec.set_defer_barriers(true);
        if hold {
            rec.hold_attn_merges();
        }
        for r in 0..rows {
            let off = (r * nh * hd) as u64;
            rec.attention(
                &bq,
                off,
                &bkv,
                0,
                &bpt,
                0,
                &bo,
                off,
                nh as u32,
                nkv as u32,
                hd as u32,
                (700 + r % 200) as u32,
            );
        }
        if hold {
            rec.finish_attn_merges();
        }
        rec.finish_and_wait().unwrap();
        let mut o = vec![0f32; q.len()];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut o)).unwrap();
        o
    };
    assert_eq!(run(false), run(true), "{rows} rows");
}

/// Tokens checked together (`attention_tokens`) get the bits they get alone, whatever parts the KV cache is split into, and
/// the values of the plain kernel.
#[test]
fn vk_attention_tokens_match_single_bitwise() {
    let c = ctx();
    let mut rng = Lcg(79);
    let n_tok = 3100usize;
    let mut checked = 0;
    for (nh, nkv, hd, window, sinks) in [
        (24usize, 8usize, 128usize, 0u32, false),
        (32, 2, 128, 0, false),
        (20, 2, 128, 513, false),
        (16, 16, 128, 700, false),
        (64, 8, 64, 0, true),
        (32, 32, 64, 1000, true),
        (16, 4, 256, 0, false),
        (8, 4, 256, 512, false),
        (8, 2, 512, 0, false),
        (16, 1, 512, 0, false),
    ] {
        let kv_dim = nkv * hd;
        let n_pages = n_tok.div_ceil(16);
        let up = |v: &[f32]| {
            let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
            c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
            b
        };
        let mut rand = |n: usize| (0..n).map(|_| rng.f()).collect::<Vec<f32>>();
        let (bk, bv) = (up(&rand(n_tok * kv_dim)), up(&rand(n_tok * kv_dim)));
        let bpt = c.create_device_buffer((n_pages * 4) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&(0..n_pages as u32).rev().collect::<Vec<_>>()))
            .unwrap();
        let bkv = c.create_device_buffer((n_pages * kv_page_words(nkv, hd) * 4) as u64).unwrap();
        let mut rec = c.begin();
        rec.kv_write_batch(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, 0, kv_dim as u32, hd as u32, n_tok as u32);
        rec.finish_and_wait().unwrap();
        let bs = up(&rand(nh));
        let (h, k, d) = (nh as u32, nkv as u32, hd as u32);
        // Near the ends of parts and where their size changes.
        for (pos, n) in [
            (30u32, 5u32),
            (60, 8),
            (395, 15),
            (1023, 2),
            (1240, 7),
            (1495, 12),
            (2996, 9),
            (3085, 15),
        ] {
            let q = rand(n as usize * nh * hd);
            let run = |how: u32| {
                let (bq, bo) = (up(&q), c.create_device_buffer((q.len() * 4) as u64).unwrap());
                let mut rec = c.begin();
                rec.set_defer_barriers(true);
                rec.set_attn_sinks(sinks.then_some(&bs));
                match how {
                    0 => (0..n).for_each(|t| {
                        let off = (t * h * d) as u64;
                        rec.attention_swa(&bq, off, &bkv, 0, &bpt, 0, &bo, off, h, k, d, pos + t, window);
                    }),
                    1 => rec.attention_tokens(&bq, 0, &bkv, 0, &bpt, 0, &bo, 0, h, k, d, pos, window, n),
                    _ => rec.attention_batch(&bq, 0, &bkv, 0, &bpt, 0, &bo, 0, h, k, d, pos, window, n),
                }
                rec.finish_and_wait().unwrap();
                let mut o = vec![0f32; q.len()];
                c.download(&bo, 0, bytemuck::cast_slice_mut(&mut o)).unwrap();
                o
            };
            let (single, together, plain) = (run(0), run(1), run(2));
            let at = format!("nh {nh}, nkv {nkv}, hd {hd}, window {window}, pos {pos}, {n} tokens");
            assert_eq!(single, together, "{at}");
            let err = single.iter().zip(&plain).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(err < 2e-3, "{at}: max err {err}");
            checked += 1;
        }
    }
    assert_eq!(checked, 80);
}

/// Two tokens per split pass against one at a time: head sizes of both builds, groups of 2, 4, 6 (idle rows) and 8, and
/// key counts around the edges of a split and of a page. The later token's key must not reach the earlier one.
#[test]
fn vk_paired_attention_matches_single_bitwise() {
    let c = ctx();
    let mut rng = Lcg(78);
    let n_tok = 1500usize;
    for (nh, nkv, hd) in [(8usize, 4usize, 128usize), (16, 4, 64), (12, 2, 128), (16, 2, 256), (16, 4, 256)] {
        let kv_dim = nkv * hd;
        let n_pages = n_tok.div_ceil(16);
        let up = |v: &[f32]| {
            let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
            c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
            b
        };
        let mut rand = |n: usize| (0..n).map(|_| rng.f()).collect::<Vec<f32>>();
        let (bk, bv) = (up(&rand(n_tok * kv_dim)), up(&rand(n_tok * kv_dim)));
        let bpt = c.create_device_buffer((n_pages * 4) as u64).unwrap();
        c.upload(&bpt, 0, bytemuck::cast_slice(&(0..n_pages as u32).rev().collect::<Vec<_>>()))
            .unwrap();
        let bkv = c.create_device_buffer((n_pages * kv_page_words(nkv, hd) * 4) as u64).unwrap();
        let mut rec = c.begin();
        rec.kv_write_batch(&bk, 0, &bv, 0, &bkv, 0, &bpt, 0, 0, kv_dim as u32, hd as u32, n_tok as u32);
        rec.finish_and_wait().unwrap();
        let q = rand(2 * nh * hd);
        let (h, k, d) = (nh as u32, nkv as u32, hd as u32);
        let mut n_paired = 0;
        for pos in [40u32, 62, 63, 64, 700, 701, 702, 703, 1278, 1279, 1280, 1497] {
            let run = |pair: bool| {
                let (bq, bo) = (up(&q), c.create_device_buffer((q.len() * 4) as u64).unwrap());
                let mut rec = c.begin();
                rec.no_parts = true;
                rec.hold_attn_merges();
                let paired = pair && rec.attention_pair(&bq, 0, &bkv, 0, &bpt, 0, &bo, 0, h, k, d, pos);
                if !paired {
                    for t in 0..2u32 {
                        let off = (t * h * d) as u64;
                        rec.attention(&bq, off, &bkv, 0, &bpt, 0, &bo, off, h, k, d, pos + t);
                    }
                }
                rec.finish_attn_merges();
                rec.finish_and_wait().unwrap();
                let mut o = vec![0f32; q.len()];
                c.download(&bo, 0, bytemuck::cast_slice_mut(&mut o)).unwrap();
                (o, paired)
            };
            let (single, (both, paired)) = (run(false).0, run(true));
            assert_eq!(single, both, "nh {nh}, nkv {nkv}, hd {hd}, pos {pos}");
            n_paired += paired as usize;
        }
        // Skipped only where the second token would be split differently, or with the grouped kernel off.
        assert!(
            n_paired >= 6 || !attn_gqa_enabled() || kv_hadamard_v_bs(d).is_some(),
            "nh {nh}, nkv {nkv}, hd {hd}: {n_paired} pairs"
        );
    }
}

/// The expert cache (moe_cache_resolve + moe_cache_fill) against a CPU model of the same LRU policy: slot
/// assignment must match and every id's slot must hold exactly that expert's data afterwards.
#[test]
fn moe_expert_cache_matches_lru_model() {
    expert_cache_case(40, 8, 12, false);
    // Several tokens per call (speculative verify): up to 32 ids with repeats.
    expert_cache_case(40, 16, 20, true);
    expert_cache_case(40, 32, 34, true);
    expert_cache_case(128, 24, 32, true);
    // Batched multi-slot decode: up to 128 ids in one lookup (8 rows x 8 used experts or more).
    expert_cache_case(128, 128, 128, true);
}

fn expert_cache_case(n_exp: usize, n_used: usize, n_slots: usize, dups: bool) {
    let c = ctx();
    let (gu_v4, dn_v4) = (96usize, 40usize);
    let gu_words = gu_v4 * 4;
    let dn_words = dn_v4 * 4;
    let src_gu_data: Vec<u32> = (0..n_exp * gu_words).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
    let src_dn_data: Vec<u32> = (0..n_exp * dn_words).map(|i| (i as u32).wrapping_mul(40503) ^ 0xABCD).collect();
    let src_gu = c.create_gtt_buffer_from_slice(bytemuck::cast_slice(&src_gu_data)).unwrap();
    let src_dn = c.create_gtt_buffer_from_slice(bytemuck::cast_slice(&src_dn_data)).unwrap();
    let dst_gu = c.create_device_buffer((n_slots * gu_words * 4) as u64).unwrap();
    let dst_dn = c.create_device_buffer((n_slots * dn_words * 4) as u64).unwrap();
    let state_words = 1 + n_exp + 2 * n_slots;
    let state = c.create_device_buffer((state_words * 4) as u64).unwrap();
    c.upload(&state, 0, bytemuck::cast_slice(&vec![0u32; state_words])).unwrap();
    let bids = c.create_device_buffer((n_used * 4) as u64).unwrap();
    let bslots = c.create_device_buffer((n_used * 4) as u64).unwrap();
    let bmiss = c.create_device_buffer(((1 + 2 * n_used) * 4) as u64).unwrap();

    // CPU model.
    let (mut table, mut owner, mut stamp, mut clock) =
        (vec![None::<usize>; n_exp], vec![None::<usize>; n_slots], vec![0u32; n_slots], 0u32);
    let mut seed = 12345u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize
    };
    let mut total_miss = 0;
    for step in 0..300 {
        // Skewed routing so there are plenty of hits and misses.
        let mut ids: Vec<usize> = Vec::new();
        while ids.len() < n_used {
            let e = if next() % 3 == 0 { next() % n_exp } else { next() % 14 };
            if dups || !ids.contains(&e) {
                ids.push(e);
            }
        }
        clock += 1;
        let mut want = vec![0usize; n_used];
        let mut touched = vec![false; n_slots];
        let mut pending = Vec::new();
        for (i, &e) in ids.iter().enumerate() {
            match table[e] {
                Some(s) => {
                    touched[s] = true;
                    want[i] = s;
                }
                None => pending.push(i),
            }
        }
        for s in 0..n_slots {
            if touched[s] {
                stamp[s] = (stamp[s].max(clock) + 4).min(clock + 16);
            }
        }
        for &i in &pending {
            if let Some(s) = table[ids[i]] {
                want[i] = s;
                continue;
            }
            let v = (0..n_slots).filter(|&s| !touched[s]).min_by_key(|&s| (stamp[s], s)).unwrap();
            if let Some(old) = owner[v] {
                table[old] = None;
            }
            table[ids[i]] = Some(v);
            owner[v] = Some(ids[i]);
            stamp[v] = clock;
            touched[v] = true;
            want[i] = v;
            total_miss += 1;
        }
        let ids32: Vec<u32> = ids.iter().map(|&e| e as u32).collect();
        c.upload(&bids, 0, bytemuck::cast_slice(&ids32)).unwrap();
        let mut rec = c.begin();
        rec.moe_cache_resolve(&bids, &state, &bslots, &bmiss, n_used as u32, n_exp as u32, n_slots as u32);
        rec.barrier();
        rec.moe_cache_fill(
            &bmiss,
            &src_gu,
            &dst_gu,
            &src_dn,
            &dst_dn,
            gu_v4 as u32,
            dn_v4 as u32,
            n_used as u32,
        );
        rec.finish_and_wait().unwrap();
        let mut got = vec![0u32; n_used];
        c.download(&bslots, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut gu = vec![0u32; n_slots * gu_words];
        let mut dn = vec![0u32; n_slots * dn_words];
        c.download(&dst_gu, 0, bytemuck::cast_slice_mut(&mut gu)).unwrap();
        c.download(&dst_dn, 0, bytemuck::cast_slice_mut(&mut dn)).unwrap();
        for (i, &e) in ids.iter().enumerate() {
            assert_eq!(got[i] as usize, want[i], "step {step} id {i}: slot");
            let s = got[i] as usize;
            assert_eq!(
                &gu[s * gu_words..(s + 1) * gu_words],
                &src_gu_data[e * gu_words..(e + 1) * gu_words],
                "step {step} gu {e}"
            );
            assert_eq!(
                &dn[s * dn_words..(s + 1) * dn_words],
                &src_dn_data[e * dn_words..(e + 1) * dn_words],
                "step {step} dn {e}"
            );
        }
    }
    assert!(total_miss > 50, "test must exercise eviction ({total_miss} misses)");
}

/// Cost of a GPU -> CPU round trip per layer (what running cache misses on the CPU would need): tiny submits
/// with a small read-back, one after another.
#[test]
#[ignore]
fn submit_roundtrip_latency() {
    let c = ctx();
    let a = c.create_device_buffer(4096).unwrap();
    let mut out = [0u32; 8];
    for round in 0..3 {
        let t = std::time::Instant::now();
        let n = 200;
        for _ in 0..n {
            let mut rec = c.begin();
            rec.scale(&a, 0, 64, 1.0);
            rec.finish_and_read(&mut [(&a, 0, bytemuck::cast_slice_mut(&mut out))]).unwrap();
        }
        eprintln!(
            "round {round}: {:.1} us per submit+read-back",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}

/// Every operation of the vision encoder at patch counts around where the encoder started to fail (2816 ok, 2880 bad),
/// each against a CPU reference on sampled rows. Prints the worst error per op and size.
#[test]
#[ignore = "diagnostic: run with --ignored --nocapture"]
fn vk_vision_encoder_ops_at_large_n() {
    let c = ctx();
    let mut rng = Lcg(99);
    let (d, nh, hd, ffn) = (1152usize, 16usize, 72usize, 4304usize);
    let pad = 256 * 4096;
    let mk = |elems: usize| c.create_device_buffer(((elems + pad) * 4) as u64).unwrap();
    let get = |b: &Buffer, n: usize| {
        let mut v = vec![0f32; n];
        c.download(b, 0, bytemuck::cast_slice_mut(&mut v)).unwrap();
        v
    };
    let w_bf16 = |rng: &mut Lcg, k: usize, m: usize| -> (Vec<u8>, Vec<f32>) {
        let vals: Vec<f32> = (0..k * m).map(|_| rng.f() * 0.05).collect();
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut deq = Vec::with_capacity(vals.len());
        for v in &vals {
            let bits = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&bits.to_le_bytes());
            deq.push(f32::from_bits((bits as u32) << 16));
        }
        (raw, deq)
    };
    let (raw_w, deq_w) = w_bf16(&mut rng, d, 3 * d);
    let b_w = c.create_device_buffer(raw_w.len() as u64 + 64).unwrap();
    c.upload(&b_w, 0, &raw_w).unwrap();
    let ln_w: Vec<f32> = (0..d).map(|_| 0.5 + rng.f().abs()).collect();
    let ln_b: Vec<f32> = (0..d).map(|_| rng.f() * 0.1).collect();
    let (b_lw, b_lb) = (mk(d), mk(d));
    c.upload(&b_lw, 0, bytemuck::cast_slice(&ln_w)).unwrap();
    c.upload(&b_lb, 0, bytemuck::cast_slice(&ln_b)).unwrap();
    let bias: Vec<f32> = (0..ffn).map(|_| rng.f() * 0.2).collect();
    let b_bias = mk(ffn);
    c.upload(&b_bias, 0, bytemuck::cast_slice(&bias)).unwrap();

    for n in [2048usize, 2816, 2880, 3072, 4096] {
        let samples = [0usize, 1, 17, 63, 64, n / 2, n - 65, n - 17, n - 1];
        let x: Vec<f32> = (0..n * d).map(|_| rng.f()).collect();
        let b_x = mk(n * d);
        c.upload(&b_x, 0, bytemuck::cast_slice(&x)).unwrap();
        // layernorm
        let b_ln = mk(n * d);
        let mut rec = c.begin();
        rec.layernorm_rows(&b_x, 0, &b_lw, &b_lb, &b_ln, 0, d as u32, n as u32, 1e-6);
        rec.finish_and_wait().unwrap();
        let ln = get(&b_ln, n * d);
        let mut e_ln = 0f32;
        for &r in &samples {
            let row = &x[r * d..(r + 1) * d];
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            for j in 0..d {
                let want = (row[j] - mean) / (var + 1e-6).sqrt() * ln_w[j] + ln_b[j];
                e_ln = e_ln.max((ln[r * d + j] - want).abs());
            }
        }
        // batched BF16 matmul d -> 3d
        let b_qkv = mk(n * 3 * d);
        let mut rec = c.begin();
        rec.qmm(WType::BF16, &b_w, 0, &b_x, 0, &b_qkv, 0, d as u32, (3 * d) as u32, n as u32);
        rec.finish_and_wait().unwrap();
        let qkv = get(&b_qkv, n * 3 * d);
        let mut e_mm = 0f32;
        for &r in &samples {
            for j in (0..3 * d).step_by(37) {
                let want: f32 = (0..d).map(|k| deq_w[j * d + k] * x[r * d + k]).sum();
                e_mm = e_mm.max((qkv[r * 3 * d + j] - want).abs());
            }
        }
        // bias + GELU over n * ffn elements
        let big: Vec<f32> = (0..n * ffn).map(|_| rng.f()).collect();
        let b_big = mk(n * ffn);
        c.upload(&b_big, 0, bytemuck::cast_slice(&big)).unwrap();
        let mut rec = c.begin();
        rec.bias_act(&b_big, 0, &b_bias, (n * ffn) as u32, ffn as u32, true);
        rec.finish_and_wait().unwrap();
        let act = get(&b_big, n * ffn);
        let mut e_ba = 0f32;
        for &r in &samples {
            for j in (0..ffn).step_by(41) {
                let v = big[r * ffn + j] + bias[j];
                let want = 0.5 * v * (1.0 + (0.797_884_6 * v * (1.0 + 0.044715 * v * v)).tanh());
                e_ba = e_ba.max((act[r * ffn + j] - want).abs());
            }
        }
        // attention over fused qkv rows (random, scaled down), against a CPU softmax on sampled queries
        let qkv_in: Vec<f32> = (0..n * 3 * d).map(|_| rng.f() * 0.5).collect();
        let b_qi = mk(n * 3 * d);
        let b_ao = mk(n * d);
        c.upload(&b_qi, 0, bytemuck::cast_slice(&qkv_in)).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = c.begin();
        rec.attention_bidir(&b_qi, &b_ao, n as u32, nh as u32, hd as u32, d as u32, scale);
        rec.finish_and_wait().unwrap();
        let ao = get(&b_ao, n * d);
        let mut e_at = 0f32;
        for &r in &[0usize, 5, n / 2, n - 1] {
            for h in [0usize, 7, 15] {
                let q = &qkv_in[r * 3 * d + h * hd..][..hd];
                let mut sc: Vec<f32> = (0..n)
                    .map(|t| {
                        let k = &qkv_in[t * 3 * d + d + h * hd..][..hd];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                let z: f32 = sc
                    .iter_mut()
                    .map(|s| {
                        *s = (*s - mx).exp();
                        *s
                    })
                    .sum();
                for j in (0..hd).step_by(9) {
                    let want: f32 = (0..n).map(|t| sc[t] * qkv_in[t * 3 * d + 2 * d + h * hd + j]).sum::<f32>() / z;
                    e_at = e_at.max((ao[r * d + h * hd + j] - want).abs());
                }
            }
        }
        eprintln!("n={n}: layernorm {e_ln:.2e}  qmm {e_mm:.2e}  bias_gelu {e_ba:.2e}  attention {e_at:.2e}");
    }
}

/// Each vision-encoder op run many times on identical inputs must give bit-identical outputs (a race or a read of
/// uninitialised memory shows up as a run that differs from the first).
#[test]
#[ignore = "diagnostic: run with --ignored --nocapture"]
fn vk_vision_encoder_ops_are_deterministic() {
    let c = ctx();
    let mut rng = Lcg(4242);
    let (d, nh, hd, ffn) = (1152usize, 16usize, 72usize, 4304usize);
    let n = 2880usize;
    let pad = 256 * 4096;
    let mk = |elems: usize| c.create_device_buffer(((elems + pad) * 4) as u64).unwrap();
    let get = |b: &Buffer, len: usize| {
        let mut v = vec![0u8; len * 4];
        c.download(b, 0, &mut v).unwrap();
        v
    };
    let bf16 = |rng: &mut Lcg, count: usize| -> Vec<u8> {
        let mut raw = Vec::with_capacity(count * 2);
        for _ in 0..count {
            raw.extend_from_slice(&((rng.f() * 0.05).to_bits() >> 16).to_le_bytes()[..2]);
        }
        raw
    };
    let reps = 25;
    let report = |name: &str, outs: Vec<Vec<u8>>| {
        let bad = outs.iter().filter(|o| **o != outs[0]).count();
        eprintln!("{name}: {bad} of {reps} runs differ from the first");
    };
    let x: Vec<f32> = (0..n * d).map(|_| rng.f()).collect();
    let b_x = mk(n * d);
    c.upload(&b_x, 0, bytemuck::cast_slice(&x)).unwrap();
    let ones: Vec<f32> = (0..ffn.max(d)).map(|_| 1.0 + rng.f() * 0.1).collect();
    let (b_w, b_b) = (mk(ffn), mk(ffn));
    c.upload(&b_w, 0, bytemuck::cast_slice(&ones)).unwrap();
    c.upload(&b_b, 0, bytemuck::cast_slice(&ones)).unwrap();

    // layernorm
    let b_o = mk(n * d);
    let mut outs = Vec::new();
    for _ in 0..reps {
        let mut rec = c.begin();
        rec.layernorm_rows(&b_x, 0, &b_w, &b_b, &b_o, 0, d as u32, n as u32, 1e-6);
        rec.finish_and_wait().unwrap();
        outs.push(get(&b_o, n * d));
    }
    report("layernorm_rows", outs);

    // matmuls: (k, m) pairs of the encoder
    for (name, k, m) in [
        ("qmm qkv 1152->3456", d, 3 * d),
        ("qmm out 1152->1152", d, d),
        ("qmm up 1152->4304", d, ffn),
        ("qmm down 4304->1152", ffn, d),
    ] {
        let raw = bf16(&mut rng, k * m);
        let bw = c.create_device_buffer(raw.len() as u64 + 64).unwrap();
        c.upload(&bw, 0, &raw).unwrap();
        let xin: Vec<f32> = (0..n * k).map(|_| rng.f()).collect();
        let bx = mk(n * k);
        c.upload(&bx, 0, bytemuck::cast_slice(&xin)).unwrap();
        let by = mk(n * m);
        let mut outs = Vec::new();
        for _ in 0..reps {
            let mut rec = c.begin();
            rec.set_defer_barriers(true);
            rec.qmm(WType::BF16, &bw, 0, &bx, 0, &by, 0, k as u32, m as u32, n as u32);
            rec.finish_and_wait().unwrap();
            outs.push(get(&by, n * m));
        }
        report(name, outs);
    }

    // bias + GELU
    let big: Vec<f32> = (0..n * ffn).map(|_| rng.f()).collect();
    let b_big = mk(n * ffn);
    let b_src = mk(n * ffn);
    c.upload(&b_src, 0, bytemuck::cast_slice(&big)).unwrap();
    let mut outs = Vec::new();
    for _ in 0..reps {
        let mut rec = c.begin();
        rec.set_defer_barriers(true);
        rec.copy(&b_src, 0, &b_big, 0, (n * ffn) as u32);
        rec.barrier();
        rec.bias_act(&b_big, 0, &b_b, (n * ffn) as u32, ffn as u32, true);
        rec.finish_and_wait().unwrap();
        outs.push(get(&b_big, n * ffn));
    }
    report("copy + bias_act(gelu)", outs);

    // vision rope + attention on fused qkv rows
    let qkv: Vec<f32> = (0..n * 3 * d).map(|_| rng.f() * 0.5).collect();
    let b_qkv = mk(n * 3 * d);
    let b_qsrc = mk(n * 3 * d);
    c.upload(&b_qsrc, 0, bytemuck::cast_slice(&qkv)).unwrap();
    let pos: Vec<u32> = (0..n as u32).flat_map(|t| [t / 60, t % 60]).collect();
    let b_pos = mk(2 * n);
    c.upload(&b_pos, 0, bytemuck::cast_slice(&pos)).unwrap();
    let b_att = mk(n * d);
    let mut outs_rope = Vec::new();
    let mut outs_att = Vec::new();
    for _ in 0..reps {
        let mut rec = c.begin();
        rec.set_defer_barriers(true);
        rec.copy(&b_qsrc, 0, &b_qkv, 0, (n * 3 * d) as u32);
        rec.barrier();
        rec.rope_vision(&b_qkv, &b_pos, n as u32, nh as u32, hd as u32, d as u32, 10000.0);
        rec.barrier();
        rec.attention_bidir(&b_qkv, &b_att, n as u32, nh as u32, hd as u32, d as u32, 1.0 / (hd as f32).sqrt());
        rec.finish_and_wait().unwrap();
        outs_rope.push(get(&b_qkv, n * 3 * d));
        outs_att.push(get(&b_att, n * d));
    }
    report("rope_vision", outs_rope);
    report("attention_bidir (after rope)", outs_att);
}

/// The vision encoder's last-block FFN down projection (BF16, 4304 -> 1152, 2880 rows) at growing activation
/// magnitudes: one magnitude per process (a hang loses the device), selected with OCAK_MAG.
#[test]
#[ignore = "diagnostic: OCAK_MAG=1000 cargo test ... -- --ignored --nocapture"]
fn vk_vision_down_matmul_large_activations() {
    let mag: f32 = std::env::var("OCAK_MAG").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let c = ctx();
    let mut rng = Lcg(77);
    let (k, m, n) = (4304usize, 1152usize, 2880usize);
    let pad = 256 * 4096;
    let mk = |elems: usize| c.create_device_buffer(((elems + pad) * 4) as u64).unwrap();
    let mut raw = Vec::with_capacity(k * m * 2);
    for _ in 0..k * m {
        raw.extend_from_slice(&((rng.f() * 0.05).to_bits() >> 16).to_le_bytes()[..2]);
    }
    let bw = c.create_device_buffer(raw.len() as u64 + 64).unwrap();
    c.upload(&bw, 0, &raw).unwrap();
    let xin: Vec<f32> = (0..n * k).map(|_| rng.f() * mag).collect();
    let bx = mk(n * k);
    c.upload(&bx, 0, bytemuck::cast_slice(&xin)).unwrap();
    let by = mk(n * m);
    let t = std::time::Instant::now();
    for _ in 0..5 {
        let mut rec = c.begin();
        rec.set_defer_barriers(true);
        rec.qmm(WType::BF16, &bw, 0, &bx, 0, &by, 0, k as u32, m as u32, n as u32);
        rec.finish_and_wait().unwrap();
    }
    eprintln!("magnitude {mag}: 5 runs ok in {:.2} s", t.elapsed().as_secs_f64());
}

fn wht_inplace(x: &mut [f32]) {
    let n = x.len();
    let mut len = 1usize;
    while len < n {
        let mut i = 0;
        while i < n {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += len * 2;
        }
        len *= 2;
    }
    let s = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Round `v` the way the KV cache stores it: blocks of 32 values of a head, scale = absmax / 127 for an 8-bit plane; a
/// 4-bit one puts the largest value at -7 or -8 and fits the scale (see kv_write.comp).
fn kv_rounded(v: &[f32], head_dim: usize, bits: u8, hbs: Option<u32>) -> Vec<f32> {
    let hbs = hbs.map(|b| b as usize);
    let mut out = v.to_vec();
    for head in out.chunks_mut(head_dim) {
        if let Some(bs) = hbs {
            for chunk in head.chunks_mut(bs) {
                wht_inplace(chunk);
            }
        }
        for blk in head.chunks_mut(32) {
            if bits == 2 {
                let ss: f32 = blk.iter().map(|x| x * x).sum();
                let rms = (ss / blk.len().max(1) as f32).sqrt();
                let d = (rms * 0.9957).max(1e-20);
                for x in blk.iter_mut() {
                    let q = (*x / d + 2.0).floor().clamp(0.0, 3.0);
                    *x = (q - 1.5) * d;
                }
            } else if bits == 4 {
                let m = blk.iter().fold(0f32, |m, x| if x.abs() > m.abs() { *x } else { m });
                let (mut best, mut d, mut ic) = (0f32, 0f32, 0f32);
                for top in [7f32, 8.0] {
                    let (mut xq, mut qq) = (0f32, 0f32);
                    for x in blk.iter() {
                        let q = (x * (-top / m)).round().clamp(-8.0, 7.0);
                        xq += x * q;
                        qq += q * q;
                    }
                    if qq > 0.0 && xq * xq > best * qq {
                        (best, d, ic) = (xq * xq / qq, xq / qq, -top / m);
                    }
                }
                for x in blk.iter_mut() {
                    *x = (*x * ic).round().clamp(-8.0, 7.0) * d;
                }
            } else {
                let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
                let d = (amax / 127.0).max(1e-20);
                for x in blk.iter_mut() {
                    *x = (*x / d).round().clamp(-127.0, 127.0) * d;
                }
            }
        }
        if let Some(bs) = hbs {
            for chunk in head.chunks_mut(bs) {
                wht_inplace(chunk);
            }
        }
    }
    out
}

/// kv_write + decode / split-K / prefill attention against an f32 reference over the stored (rounded) values. Runs on
/// whichever KV layout is active: `OCAK_KV_QUANT=q4` / `k8v4` with `cargo test -p ocak-vk vk_kv_layout_attention` covers the 4-bit ones.
#[test]
fn vk_kv_layout_attention_matches_rounded_reference() {
    let c = ctx();
    for &(nh, nkv, hd) in &[(8usize, 2usize, 128usize), (6, 2, 80), (4, 1, 64), (16, 2, 256)] {
        let mut rng = Lcg(4242 + hd as u64);
        let kv_dim = nkv * hd;
        // (first query position, tokens in the call): single-token decode, a long one that takes the split-K path, and a prefill batch.
        for &(pos0, batch) in &[(37usize, 1usize), (777, 1), (50, 9)] {
            let n_pos = pos0 + batch;
            let n_pages = n_pos.div_ceil(16) + 1;
            let page_words = kv_page_words(nkv, hd);
            let k: Vec<f32> = (0..n_pos * kv_dim).map(|_| rng.f() * 2.0).collect();
            let v: Vec<f32> = (0..n_pos * kv_dim).map(|_| rng.f() * 2.0).collect();
            let q: Vec<f32> = (0..batch * nh * hd).map(|_| rng.f()).collect();
            // A shuffled page table: the pages of a sequence need not be contiguous.
            let mut pt: Vec<u32> = (0..n_pages as u32).collect();
            pt.reverse();
            let mk = |n: usize| c.create_device_buffer((n * 4) as u64).unwrap();
            let (b_k, b_v, b_q, b_pt) = (mk(k.len()), mk(v.len()), mk(q.len()), mk(pt.len()));
            let b_kv = mk(n_pages * page_words);
            let b_out = mk(batch * nh * hd);
            c.upload(&b_k, 0, bytemuck::cast_slice(&k)).unwrap();
            c.upload(&b_v, 0, bytemuck::cast_slice(&v)).unwrap();
            c.upload(&b_q, 0, bytemuck::cast_slice(&q)).unwrap();
            c.upload(&b_pt, 0, bytemuck::cast_slice(&pt)).unwrap();
            let mut rec = c.begin();
            rec.kv_write_batch(&b_k, 0, &b_v, 0, &b_kv, 0, &b_pt, 0, 0, kv_dim as u32, hd as u32, n_pos as u32);
            rec.barrier();
            rec.attention_batch(
                &b_q,
                0,
                &b_kv,
                0,
                &b_pt,
                0,
                &b_out,
                0,
                nh as u32,
                nkv as u32,
                hd as u32,
                pos0 as u32,
                0,
                batch as u32,
            );
            rec.finish_and_wait().unwrap();
            let mut got = vec![0f32; batch * nh * hd];
            c.download(&b_out, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
            let (kr, vr) = (
                kv_rounded(
                    &k,
                    hd,
                    if matches!(kv_mode(), KvMode::Q4 | KvMode::HQ4 | KvMode::HK4V2) {
                        4
                    } else {
                        8
                    },
                    kv_hadamard_k_bs(hd as u32),
                ),
                kv_rounded(
                    &v,
                    hd,
                    match kv_mode() {
                        KvMode::Q8 => 8,
                        KvMode::HK4V2 => 2,
                        _ => 4,
                    },
                    kv_hadamard_v_bs(hd as u32),
                ),
            );
            let group = nh / nkv;
            let mut worst = 0f32;
            for t in 0..batch {
                for h in 0..nh {
                    let kvh = h / group;
                    let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    let last = pos0 + t;
                    let scores: Vec<f32> = (0..=last)
                        .map(|p| {
                            let kk = &kr[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                            qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                        })
                        .collect();
                    let m = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let w: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                    let z: f32 = w.iter().sum();
                    for d in 0..hd {
                        let r: f32 = (0..=last).map(|p| w[p] * vr[p * kv_dim + kvh * hd + d]).sum::<f32>() / z;
                        worst = worst.max((r - got[(t * nh + h) * hd + d]).abs());
                    }
                }
            }
            assert!(
                worst < 3e-3,
                "nh {nh} nkv {nkv} hd {hd} pos0 {pos0} batch {batch}: max abs error {worst} (layout {:?})",
                kv_mode()
            );
        }
    }
}

#[test]
fn vk_rms_norm_quant_matches_plain() {
    let c = VkContext::new().expect("vulkan init");
    for (n, groups, batch) in [
        (2048u32, 2u32, 40u32),
        (512u32, 1u32, 40u32),
        (2048u32, 4u32, 40u32),
        (2048u32, 4u32, 33u32),
        (2048u32, 4u32, 32u32),
        (2048u32, 4u32, 34u32),
    ] {
        let stride = n * groups;
        let mut s = 0x1234_5678u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223845093).wrapping_add(1442695040888963407);
            (((s >> 33) as u32) as f32) / 4294967295.0 * 4.0 - 2.0
        };
        let x: Vec<f32> = (0..batch * stride).map(|i| if i % 97 == 0 { 0.0 } else { next() }).collect();
        let w: Vec<f32> = (0..groups * n).map(|_| next() * 0.5 + 0.5).collect();
        let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
        let bw = c.create_device_buffer((w.len() * 4) as u64).unwrap();
        c.upload(&bw, 0, bytemuck::cast_slice(&w)).unwrap();
        let bo1 = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        let bo2 = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        // Non-owning view of the ctx q8 scratch for downloads (ManuallyDrop: never freed).
        let q8wrap = std::mem::ManuallyDrop::new(crate::buffer::Buffer {
            ctx: c.clone(),
            buf: c.q8_scratch,
            mem: ash::vk::DeviceMemory::null(),
            size: c.q8_scratch_bytes,
        });
        let total = (batch * stride) as u64;
        let qbytes = (total + total / 2).next_multiple_of(256);
        let (mono, o1, q1, s1) = {
            let mut rec = c.begin();
            rec.set_defer_barriers(true);
            rec.rms_norm_groups_io(&bx, 0, stride, &bw, 0, &bo1, 0, stride, n, 1e-5, batch, groups);
            rec.barrier(); // quantize reads xn: serialize after rms (deferred mode has no auto-barrier)
            let q = rec.quantize_q8_mode(&bo1, 0, stride, batch, false).expect("quantize plain");
            rec.barrier();
            rec.finish_and_wait().unwrap();
            let mut o1 = vec![0f32; x.len()];
            c.download(&bo1, 0, bytemuck::cast_slice_mut(&mut o1)).unwrap();
            let mut q1 = vec![0u8; qbytes as usize];
            c.download(&q8wrap, q, &mut q1).unwrap();
            let nblocks = (total / 32) as usize;
            let mut s1 = vec![0f32; nblocks * 4];
            c.download(&q8wrap, q + total, bytemuck::cast_slice_mut(&mut s1)).unwrap();
            (q, o1, q1, s1)
        };
        let mut rec = c.begin();
        rec.set_defer_barriers(true);
        rec.rms_norm_groups_quant_io(&bx, 0, stride, &bw, 0, &bo2, 0, stride, n, 1e-5, batch, groups);
        rec.barrier();
        rec.finish_and_wait().unwrap();
        assert_eq!(mono, 0, "plain q_off should be 0 for a fresh recorder");
        let mut o2 = vec![0f32; x.len()];
        c.download(&bo2, 0, bytemuck::cast_slice_mut(&mut o2)).unwrap();
        let mut q2 = vec![0u8; qbytes as usize];
        c.download(&q8wrap, 0, &mut q2).unwrap();
        let nblocks = (total / 32) as usize;
        let mut s2 = vec![0f32; nblocks * 4];
        c.download(&q8wrap, total, bytemuck::cast_slice_mut(&mut s2)).unwrap();
        for (i, (a, b)) in o1.iter().zip(&o2).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "float out differs at {i} (row {}, col {}): plain={a} fused={b}",
                i as u32 / stride,
                i as u32 % stride
            );
        }
        for (i, (a, b)) in q1.iter().zip(&q2).enumerate() {
            assert_eq!(
                a,
                b,
                "quant byte differs at {i} (row {}, col {}): plain={a} fused={b}",
                (i as u64) / stride as u64,
                (i as u64) % stride as u64
            );
        }
        for (i, (a, b)) in s1.iter().zip(&s2).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "scale differs at vec4 {} comp {}: plain={a} fused={b}",
                i / 4,
                i % 4
            );
        }
    }
}

#[test]
fn vk_add_rms_norm_quant_matches_plain() {
    let c = VkContext::new().expect("vulkan init");
    for (n, batch) in [(512u32, 32u32), (2048u32, 35u32), (2048u32, 40u32)] {
        let mut s = 0x55AA_1234u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223845093).wrapping_add(1442695040888963407);
            (((s >> 33) as u32) as f32) / 4294967295.0 * 4.0 - 2.0
        };
        let x: Vec<f32> = (0..batch * n).map(|i| if i % 89 == 0 { 0.0 } else { next() }).collect();
        let r: Vec<f32> = (0..batch * n).map(|_| next() * 0.5).collect();
        let w: Vec<f32> = (0..n).map(|_| next() * 0.5 + 0.5).collect();

        let bx1 = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        let bx2 = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        c.upload(&bx1, 0, bytemuck::cast_slice(&x)).unwrap();
        c.upload(&bx2, 0, bytemuck::cast_slice(&x)).unwrap();
        let br = c.create_device_buffer((r.len() * 4) as u64).unwrap();
        c.upload(&br, 0, bytemuck::cast_slice(&r)).unwrap();
        let bw = c.create_device_buffer((w.len() * 4) as u64).unwrap();
        c.upload(&bw, 0, bytemuck::cast_slice(&w)).unwrap();
        let bo1 = c.create_device_buffer((x.len() * 4) as u64).unwrap();
        let bo2 = c.create_device_buffer((x.len() * 4) as u64).unwrap();

        let q8wrap = std::mem::ManuallyDrop::new(crate::buffer::Buffer {
            ctx: c.clone(),
            buf: c.q8_scratch,
            mem: ash::vk::DeviceMemory::null(),
            size: c.q8_scratch_bytes,
        });
        let total = (batch * n) as u64;
        let qbytes = (total + total / 2).next_multiple_of(256);

        // Unfused reference: row-by-row add_rms_norm (batch=1) + quantize_q8_mode.
        let (x1, o1, q1, s1) = {
            let mut rec = c.begin();
            rec.set_defer_barriers(true);
            for b in 0..batch {
                let off = (b * n) as u64;
                rec.add_rms_norm(&bx1, off, &br, off, &bw, 0, &bo1, off, n, 1e-5);
            }
            rec.barrier();
            let q = rec.quantize_q8_mode(&bo1, 0, n, batch, false).expect("quantize plain");
            rec.barrier();
            rec.finish_and_wait().unwrap();
            let mut x1 = vec![0f32; x.len()];
            let mut o1 = vec![0f32; x.len()];
            c.download(&bx1, 0, bytemuck::cast_slice_mut(&mut x1)).unwrap();
            c.download(&bo1, 0, bytemuck::cast_slice_mut(&mut o1)).unwrap();
            let mut q1 = vec![0u8; qbytes as usize];
            c.download(&q8wrap, q, &mut q1).unwrap();
            let nblocks = (total / 32) as usize;
            let mut s1 = vec![0f32; nblocks * 4];
            c.download(&q8wrap, q + total, bytemuck::cast_slice_mut(&mut s1)).unwrap();
            (x1, o1, q1, s1)
        };

        // Fused path: add_rms_norm_batch (batch >= 32 -> add_rms_norm_quant + q8_cache_put).
        let mut rec = c.begin();
        rec.set_mmq(true);
        rec.set_defer_barriers(true);
        rec.add_rms_norm_batch(&bx2, 0, &br, 0, &bw, 0, &bo2, 0, n, 1e-5, batch);
        rec.barrier();
        assert_eq!(rec.q8_cache_get((bo2.buf, 0, n, batch)), Some(0));
        rec.finish_and_wait().unwrap();

        let mut x2 = vec![0f32; x.len()];
        let mut o2 = vec![0f32; x.len()];
        c.download(&bx2, 0, bytemuck::cast_slice_mut(&mut x2)).unwrap();
        c.download(&bo2, 0, bytemuck::cast_slice_mut(&mut o2)).unwrap();
        let mut q2 = vec![0u8; qbytes as usize];
        c.download(&q8wrap, 0, &mut q2).unwrap();
        let nblocks = (total / 32) as usize;
        let mut s2 = vec![0f32; nblocks * 4];
        c.download(&q8wrap, total, bytemuck::cast_slice_mut(&mut s2)).unwrap();

        for (i, (a, b)) in x1.iter().zip(&x2).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "x residual differs at {i}: plain={a} fused={b}");
        }
        for (i, (a, b)) in o1.iter().zip(&o2).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "float out differs at {i}: plain={a} fused={b}");
        }
        for (i, (a, b)) in q1.iter().zip(&q2).enumerate() {
            assert_eq!(a, b, "quant byte differs at {i}: plain={a} fused={b}");
        }
        for (i, (a, b)) in s1.iter().zip(&s2).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "scale differs at {i}: plain={a} fused={b}");
        }
    }
}

#[test]
fn vk_dflash_topk16_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(6101);
    let (n_rows, n_vocab, top_k) = (4usize, 4097usize, 16usize);
    let logits: Vec<f32> = (0..n_rows * n_vocab).map(|_| rng.f() * 10.0).collect();
    let bl = c.create_device_buffer((logits.len() * 4) as u64).unwrap();
    let bi = c.create_device_buffer((n_rows * top_k * 4) as u64).unwrap();
    let bv = c.create_device_buffer((n_rows * top_k * 4) as u64).unwrap();
    c.upload(&bl, 0, bytemuck::cast_slice(&logits)).unwrap();
    let mut rec = c.begin();
    rec.dflash_topk(&bl, &bi, &bv, n_rows as u32, n_vocab as u32, top_k as u32);
    rec.finish_and_wait().unwrap();
    let mut g_ids = vec![0u32; n_rows * top_k];
    let mut g_vals = vec![0f32; n_rows * top_k];
    c.download(&bi, 0, bytemuck::cast_slice_mut(&mut g_ids)).unwrap();
    c.download(&bv, 0, bytemuck::cast_slice_mut(&mut g_vals)).unwrap();
    for r in 0..n_rows {
        let mut cpu: Vec<(u32, f32)> = logits[r * n_vocab..(r + 1) * n_vocab]
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        cpu.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for j in 0..top_k {
            assert_eq!(g_ids[r * top_k + j], cpu[j].0, "row {r} rank {j} id");
            assert_eq!(g_vals[r * top_k + j], cpu[j].1, "row {r} rank {j} val");
        }
    }
}

#[test]
fn vk_attention_one_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(77);
    for (n, heads, hd) in [(1usize, 6usize, 64usize), (3, 6, 64), (447, 2, 32), (1500, 20, 64), (2048, 1, 64)] {
        let d = heads * hd;
        let mut rand = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f()).collect() };
        let (q, k, v) = (rand(d), rand(n * d), rand(n * d));
        let up = |x: &[f32]| c.create_device_buffer_from_slice(bytemuck::cast_slice(x)).unwrap();
        let (bq, bk, bv, bo) = (up(&q), up(&k), up(&v), up(&q));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = c.begin();
        rec.attention_one(&bq, &bk, &bv, &bo, n as u32, d as u32, hd as u32, scale);
        let mut got = vec![0f32; d];
        rec.finish_and_read(&mut [(&bo, 0, bytemuck::cast_slice_mut(&mut got))]).unwrap();
        for h in 0..heads {
            let r = h * hd..(h + 1) * hd;
            let w: Vec<f32> = (0..n)
                .map(|s| (q[r.clone()].iter().zip(&k[s * d..][r.clone()]).map(|(a, b)| a * b).sum::<f32>() * scale).exp())
                .collect();
            let l: f32 = w.iter().sum();
            for i in r {
                let want = (0..n).map(|s| w[s] * v[s * d + i]).sum::<f32>() / l;
                assert!((got[i] - want).abs() < 2e-4, "n {n} channel {i}: {} vs {want}", got[i]);
            }
        }
    }
}

/// Heads of 128 channels, with two query heads per key head.
#[test]
fn vk_attention_one_wide_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(79);
    for (n, heads, kv, hd) in [(1usize, 8usize, 4usize, 128usize), (437, 8, 8, 128), (300, 4, 2, 96)] {
        let (d, kd) = (heads * hd, kv * hd);
        let mut rand = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f()).collect() };
        let (q, k, v) = (rand(d), rand(n * kd), rand(n * kd));
        let up = |x: &[f32]| c.create_device_buffer_from_slice(bytemuck::cast_slice(x)).unwrap();
        let (bq, bk, bv, bo) = (up(&q), up(&k), up(&v), up(&q));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = c.begin();
        rec.attention_one_wide(&bq, &bk, &bv, &bo, n as u32, d as u32, kd as u32, hd as u32, scale);
        let mut got = vec![0f32; d];
        rec.finish_and_read(&mut [(&bo, 0, bytemuck::cast_slice_mut(&mut got))]).unwrap();
        for h in 0..heads {
            let g = h * kv / heads * hd;
            let w: Vec<f32> = (0..n)
                .map(|s| ((0..hd).map(|i| q[h * hd + i] * k[s * kd + g + i]).sum::<f32>() * scale).exp())
                .collect();
            let l: f32 = w.iter().sum();
            for i in 0..hd {
                let want = (0..n).map(|s| w[s] * v[s * kd + g + i]).sum::<f32>() / l;
                let x = got[h * hd + i];
                assert!((x - want).abs() < 2e-4, "n {n} head {h} channel {i}: {x} vs {want}");
            }
        }
    }
}

/// Wide bidirectional heads, with and without relative positions.
#[test]
fn vk_attention_wide_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(78);
    for (n, heads, hd, rel) in [
        (1usize, 2usize, 128usize, true),
        (17, 2, 128, true),
        (130, 3, 128, true),
        (70, 2, 128, false),
        (65, 2, 160, false),
    ] {
        let d = heads * hd;
        let mut rand = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f()).collect() };
        let (qkv, p, uv) = (rand(3 * n * d), rand((2 * n - 1) * d), rand(2 * d));
        let up = |x: &[f32]| c.create_device_buffer_from_slice(bytemuck::cast_slice(x)).unwrap();
        let (bq, bp, bu, bo) = (up(&qkv), up(&p), up(&uv), up(&vec![0f32; n * d]));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = c.begin();
        if rel {
            rec.attention_rel(&bq, &bp, &bu, &bo, n as u32, heads as u32, hd as u32, scale);
        } else {
            rec.attention_bidir_wide(&bq, &bo, n as u32, heads as u32, hd as u32, scale);
        }
        let mut got = vec![0f32; n * d];
        rec.finish_and_read(&mut [(&bo, 0, bytemuck::cast_slice_mut(&mut got))]).unwrap();
        for t in 0..n {
            for h in 0..heads {
                let w: Vec<f32> = (0..n)
                    .map(|s| {
                        let mut x = 0f32;
                        for i in h * hd..(h + 1) * hd {
                            let q = qkv[t * 3 * d + i];
                            let k = qkv[s * 3 * d + d + i];
                            x += if rel {
                                (q + uv[i]) * k + (q + uv[d + i]) * p[(n - 1 - t + s) * d + i]
                            } else {
                                q * k
                            };
                        }
                        (x * scale).exp()
                    })
                    .collect();
                let l: f32 = w.iter().sum();
                for i in h * hd..(h + 1) * hd {
                    let want = (0..n).map(|s| w[s] * qkv[s * 3 * d + 2 * d + i]).sum::<f32>() / l;
                    let g = got[t * d + i];
                    assert!((g - want).abs() < 2e-4, "n {n} row {t} channel {i} rel {rel}: {g} vs {want}");
                }
            }
        }
    }
}

#[test]
fn vk_dflash_attn_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(6505);
    let (q_len, ctx_len, ring_cap, slot0) = (4usize, 10usize, 12usize, 7usize);
    let (n_head, n_kv, hd) = (8usize, 2usize, 128usize);
    let kv_dim = n_kv * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let q: Vec<f32> = (0..q_len * n_head * hd).map(|_| rng.f() * 0.5).collect();
    let k_ctx: Vec<f32> = (0..ctx_len * kv_dim).map(|_| rng.f() * 0.5).collect();
    let v_ctx: Vec<f32> = (0..ctx_len * kv_dim).map(|_| rng.f() * 0.5).collect();
    let k_blk: Vec<f32> = (0..q_len * kv_dim).map(|_| rng.f() * 0.5).collect();
    let v_blk: Vec<f32> = (0..q_len * kv_dim).map(|_| rng.f() * 0.5).collect();

    let mut k_ring = vec![0f32; ring_cap * kv_dim];
    let mut v_ring = vec![0f32; ring_cap * kv_dim];
    for j in 0..ctx_len {
        let s = (slot0 + j) % ring_cap;
        k_ring[s * kv_dim..(s + 1) * kv_dim].copy_from_slice(&k_ctx[j * kv_dim..(j + 1) * kv_dim]);
        v_ring[s * kv_dim..(s + 1) * kv_dim].copy_from_slice(&v_ctx[j * kv_dim..(j + 1) * kv_dim]);
    }

    let bq = c.create_device_buffer((q.len() * 4) as u64).unwrap();
    let bkc = c.create_device_buffer((k_ring.len() * 4) as u64).unwrap();
    let bvc = c.create_device_buffer((v_ring.len() * 4) as u64).unwrap();
    let bkb = c.create_device_buffer((k_blk.len() * 4) as u64).unwrap();
    let bvb = c.create_device_buffer((v_blk.len() * 4) as u64).unwrap();
    let bout = c.create_device_buffer((q.len() * 4) as u64).unwrap();

    c.upload(&bq, 0, bytemuck::cast_slice(&q)).unwrap();
    c.upload(&bkc, 0, bytemuck::cast_slice(&k_ring)).unwrap();
    c.upload(&bvc, 0, bytemuck::cast_slice(&v_ring)).unwrap();
    c.upload(&bkb, 0, bytemuck::cast_slice(&k_blk)).unwrap();
    c.upload(&bvb, 0, bytemuck::cast_slice(&v_blk)).unwrap();

    let mut rec = c.begin();
    rec.dflash_attn(
        &bq,
        &bkc,
        &bvc,
        &bkb,
        &bvb,
        &bout,
        q_len as u32,
        slot0 as u32,
        ctx_len as u32,
        ring_cap as u32,
        n_head as u32,
        n_kv as u32,
        hd as u32,
        scale,
    );
    rec.finish_and_wait().unwrap();

    let mut gpu = vec![0f32; q.len()];
    c.download(&bout, 0, bytemuck::cast_slice_mut(&mut gpu)).unwrap();

    let mut max_err = 0f32;
    for qi in 0..q_len {
        for h in 0..n_head {
            let kvh = h / (n_head / n_kv);
            let qrow = &q[(qi * n_head + h) * hd..(qi * n_head + h + 1) * hd];
            let mut scores = Vec::with_capacity(ctx_len + q_len);
            for j in 0..ctx_len + q_len {
                let krow = if j < ctx_len {
                    &k_ctx[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd]
                } else {
                    let b = j - ctx_len;
                    &k_blk[b * kv_dim + kvh * hd..b * kv_dim + (kvh + 1) * hd]
                };
                let dot: f32 = qrow.iter().zip(krow).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0f32;
                for (j, &e) in exps.iter().enumerate() {
                    let v = if j < ctx_len {
                        v_ctx[j * kv_dim + kvh * hd + d]
                    } else {
                        v_blk[(j - ctx_len) * kv_dim + kvh * hd + d]
                    };
                    acc += (e / sum) * v;
                }
                let err = (gpu[(qi * n_head + h) * hd + d] - acc).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
    }
    assert!(max_err < 1e-5, "max_err={max_err}");
}

#[test]
fn vk_embed_batch_matches_single() {
    let c = VkContext::new().expect("vulkan init");
    let vocab = 64u32;
    let k = 512u32;
    let table: Vec<f32> = (0..vocab * k).map(|i| ((i.wrapping_mul(2654435761) >> 16) as f32) * 1e-4).collect();
    let btab = c.create_device_buffer((table.len() * 4) as u64).unwrap();
    c.upload(&btab, 0, bytemuck::cast_slice(&table)).unwrap();
    let tokens: Vec<u32> = vec![0, 17, 63, 5, 42, 17, 1, 31, 62, 0, 12, 9];
    let bo_single = c.create_device_buffer((tokens.len() * k as usize * 4) as u64).unwrap();
    let bo_batch = c.create_device_buffer((tokens.len() * k as usize * 4) as u64).unwrap();

    let mut rec = c.begin();
    for (b, &tok) in tokens.iter().enumerate() {
        rec.embed(WType::F32, &btab, tok, &bo_single, (b as u64) * k as u64, k);
    }
    rec.embed_batch(WType::F32, &btab, &tokens, &bo_batch, 0, k);
    rec.finish_and_wait().unwrap();

    let mut out_s = vec![0f32; tokens.len() * k as usize];
    let mut out_b = vec![0f32; tokens.len() * k as usize];
    c.download(&bo_single, 0, bytemuck::cast_slice_mut(&mut out_s)).unwrap();
    c.download(&bo_batch, 0, bytemuck::cast_slice_mut(&mut out_b)).unwrap();
    assert_eq!(out_s, out_b);
}

#[test]
fn vk_mamba2_conv_scan_match_cpu() {
    // Nemotron-H Mamba2 mixer core (conv + bias + SiLU, selective scan, D skip, silu(z) gate) vs a scalar reference:
    // covers small-batch `mamba2_scan_tok`, non-multiple-of-16 head_dim, and prefill `mamba2_scan` (TC=16 + tail + handoff).
    let c = ctx();
    let mut rng = Lcg(5150);
    for (nh, hd, ng, ds, kc, chunks) in [
        (8usize, 64usize, 2usize, 128usize, 4usize, vec![(0usize, 3usize), (3, 2)]),
        (4, 12, 2, 20, 4, vec![(0, 17), (17, 1)]),
        (8, 64, 2, 128, 4, vec![(0, 35), (35, 1)]),
    ] {
        let di = nh * hd;
        let ch = di + 2 * ng * ds;
        let in_w = di + ch + nh;
        let nt: usize = chunks.iter().map(|&(_, n)| n).sum();
        let zxd: Vec<f32> = (0..nt * in_w).map(|_| rng.f()).collect();
        let cw: Vec<f32> = (0..ch * kc).map(|_| rng.f() * 0.5).collect();
        let cb: Vec<f32> = (0..ch).map(|_| rng.f() * 0.1).collect();
        let dt_b: Vec<f32> = (0..nh).map(|_| rng.f()).collect();
        let a: Vec<f32> = (0..nh).map(|_| -rng.f().abs() * 4.0).collect();
        let d: Vec<f32> = (0..nh).map(|_| rng.f()).collect();

        // CPU reference.
        let mut hist = vec![0f32; ch * (kc - 1)]; // [ch][tap]
        let mut st = vec![0f32; di * ds];
        let mut y_ref = vec![0f32; nt * di];
        for t in 0..nt {
            let row = &zxd[t * in_w..(t + 1) * in_w];
            let mut xbc = vec![0f32; ch];
            for ci in 0..ch {
                let xv = row[di + ci];
                let mut acc = cb[ci] + xv * cw[ci * kc + kc - 1];
                for tap in 0..kc - 1 {
                    acc += hist[ci * (kc - 1) + tap] * cw[ci * kc + tap];
                }
                hist.copy_within(ci * (kc - 1) + 1..(ci + 1) * (kc - 1), ci * (kc - 1));
                hist[(ci + 1) * (kc - 1) - 1] = xv;
                xbc[ci] = acc / (1.0 + (-acc).exp());
            }
            for h in 0..nh {
                let dtv = row[di + ch + h] + dt_b[h];
                let dts = if dtv > 20.0 { dtv } else { dtv.exp().ln_1p() };
                let da = (dts * a[h]).exp();
                let g = h / (nh / ng);
                for p in 0..hd {
                    let r = h * hd + p;
                    let xv = xbc[r];
                    let mut acc = 0f32;
                    for n in 0..ds {
                        let v = st[r * ds + n] * da + xbc[di + g * ds + n] * xv * dts;
                        st[r * ds + n] = v;
                        acc += v * xbc[di + (ng + g) * ds + n];
                    }
                    let z = row[r];
                    y_ref[t * di + r] = (acc + d[h] * xv) * (z / (1.0 + (-z).exp()));
                }
            }
        }

        let up = |v: &[f32]| {
            let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
            c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
            b
        };
        let (b_cw, b_cb, b_dtb, b_a, b_d) = (up(&cw), up(&cb), up(&dt_b), up(&a), up(&d));
        let b_hist = up(&vec![0f32; ch * (kc - 1)]);
        let b_st = up(&vec![0f32; di * ds]);
        let b_xbc = c.create_device_buffer((nt * ch * 4) as u64).unwrap();
        let b_y = c.create_device_buffer((nt * di * 4) as u64).unwrap();
        let mut y_gpu = vec![0f32; nt * di];
        for (t0, n) in chunks {
            let b_in = up(&zxd[t0 * in_w..(t0 + n) * in_w]);
            let mut rec = c.begin();
            rec.mamba2_conv(
                &b_in,
                di as u32,
                in_w as u32,
                &b_cw,
                &b_cb,
                &b_hist,
                &b_xbc,
                ch as u32,
                kc as u32,
                n as u32,
            );
            rec.barrier();
            rec.mamba2_scan(
                &b_xbc,
                &b_in,
                &b_dtb,
                &b_a,
                &b_d,
                &b_st,
                &b_y,
                di as u32,
                ch as u32,
                in_w as u32,
                nh as u32,
                ng as u32,
                ds as u32,
                n as u32,
            );
            rec.finish_and_wait().unwrap();
            c.download(&b_y, 0, bytemuck::cast_slice_mut(&mut y_gpu[t0 * di..(t0 + n) * di]))
                .unwrap();
        }
        for i in 0..y_ref.len() {
            let tol = 1e-3 * (1.0 + y_ref[i].abs());
            assert!(
                (y_ref[i] - y_gpu[i]).abs() < tol,
                "mamba2 nh={nh} hd={hd} ds={ds} [{i}]: cpu={} gpu={}",
                y_ref[i],
                y_gpu[i]
            );
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn vk_mamba2_scan_bench() {
    let c = VkContext::new().expect("vulkan init");
    let mut rng = Lcg(9001);
    for (name, nh, ng, hd, ds) in [("nano", 64usize, 8usize, 64usize, 128usize), ("bolt", 128, 8, 64, 128)] {
        let di = nh * hd;
        let ch = di + 2 * ng * ds;
        let in_w = di + ch + nh;
        let up = |v: &[f32]| {
            let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
            c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
            b
        };
        let b_dtb = up(&(0..nh).map(|_| rng.f() * 0.1).collect::<Vec<_>>());
        let b_a = up(&(0..nh).map(|_| -rng.f().abs()).collect::<Vec<_>>());
        let b_d = up(&(0..nh).map(|_| rng.f()).collect::<Vec<_>>());
        let b_st = up(&vec![0f32; di * ds]);
        for batch in [1usize, 512] {
            let b_xbc = up(&(0..batch * ch).map(|_| rng.f() * 0.1).collect::<Vec<_>>());
            let b_zxd = up(&(0..batch * in_w).map(|_| rng.f() * 0.1).collect::<Vec<_>>());
            let b_y = c.create_device_buffer((batch * di * 4) as u64).unwrap();
            let iters = if batch == 1 { 200 } else { 20 };
            let run = |n: usize| {
                let mut rec = c.begin();
                for _ in 0..n {
                    rec.mamba2_scan(
                        &b_xbc,
                        &b_zxd,
                        &b_dtb,
                        &b_a,
                        &b_d,
                        &b_st,
                        &b_y,
                        di as u32,
                        ch as u32,
                        in_w as u32,
                        nh as u32,
                        ng as u32,
                        ds as u32,
                        batch as u32,
                    );
                    rec.barrier();
                }
                rec.finish_and_wait().unwrap();
            };
            run(5);
            let t = std::time::Instant::now();
            run(iters);
            eprintln!(
                "mamba2_scan {name} b={batch}: {:.1} us/call",
                t.elapsed().as_secs_f64() / iters as f64 * 1e6
            );
        }
    }
}

#[test]
#[ignore]
fn vk_copy_queue_bench() {
    // Throughput of `copy_async` (host-visible -> VRAM, 416 MiB like one Qwen4 expert layer) for the shader copy's
    // workgroup count, set through OCAK_COPYQ_GROUPS (read once per process: run once per value).
    let c = VkContext::new().expect("vulkan init");
    if !c.has_copy_queue() {
        eprintln!("no copy queue");
        return;
    }
    let bytes = 416u64 << 20;
    let src = c.create_gtt_buffer(bytes).unwrap();
    let dst = c.create_device_buffer(bytes).unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = std::time::Instant::now();
        let v = c.copy_async(&[(&src, &dst, bytes)], 0).unwrap();
        c.wait_copy(v).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    eprintln!("copy queue: {:.1} GB/s", bytes as f64 / best / 1e9);
}

/// Bidirectional vision attention of every head width against a CPU softmax. Run it with OCAK_VK_SHARED_MAX=32768 too
/// (head_dim 96 has a smaller build there).
#[test]
fn vk_attention_bidir_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg(77);
    for hd in [64usize, 72, 96] {
        let (n, nh) = (150usize, 4usize);
        let d = nh * hd;
        let qkv: Vec<f32> = (0..n * 3 * d).map(|_| rng.f()).collect();
        let bi = c.create_device_buffer((qkv.len() * 4) as u64).unwrap();
        let bo = c.create_device_buffer((n * d * 4) as u64).unwrap();
        c.upload(&bi, 0, bytemuck::cast_slice(&qkv)).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = c.begin();
        rec.attention_bidir(&bi, &bo, n as u32, nh as u32, hd as u32, d as u32, scale);
        rec.finish_and_wait().unwrap();
        let mut got = vec![0f32; n * d];
        c.download(&bo, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
        for r in 0..n {
            for h in 0..nh {
                let q = &qkv[r * 3 * d + h * hd..][..hd];
                let p: Vec<f32> = (0..n)
                    .map(|t| {
                        let k = &qkv[t * 3 * d + d + h * hd..][..hd];
                        (q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale).exp()
                    })
                    .collect();
                let z: f32 = p.iter().sum();
                for j in 0..hd {
                    let want = (0..n).map(|t| p[t] * qkv[t * 3 * d + 2 * d + h * hd + j]).sum::<f32>() / z;
                    let err = (got[r * d + h * hd + j] - want).abs();
                    assert!(err < 1e-4, "hd={hd} row={r} head={h} dim={j}: err {err}");
                }
            }
        }
    }
}

/// Every row sees the rows up to the end of its own chunk: the values equal plain attention over just those rows.
#[test]
fn vk_attention_chunked_matches_plain_attention_per_chunk() {
    let c = ctx();
    let mut rng = Lcg(78);
    let (nh, hd, chunk) = (3usize, 64usize, Recorder::ATTENTION_CHUNK);
    let d = nh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    for n in [7usize, 50, 233] {
        let qkv: Vec<f32> = (0..n * 3 * d).map(|_| 3.0 * rng.f()).collect();
        let bi = c.create_device_buffer((qkv.len() * 4) as u64).unwrap();
        c.upload(&bi, 0, bytemuck::cast_slice(&qkv)).unwrap();
        let run = |rows: usize, chunked: bool| -> Vec<f32> {
            let bo = c.create_device_buffer((n * d * 4) as u64).unwrap();
            let mut rec = c.begin();
            if chunked {
                rec.attention_chunked(&bi, &bo, rows as u32, nh as u32, d as u32, scale);
            } else {
                rec.attention_bidir(&bi, &bo, rows as u32, nh as u32, hd as u32, d as u32, scale);
            }
            rec.finish_and_wait().unwrap();
            let mut got = vec![0f32; rows * d];
            c.download(&bo, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
            got
        };
        let got = run(n, true);
        for from in (0..n).step_by(chunk) {
            let end = (from + chunk).min(n);
            let want = run(end, false);
            for i in from * d..end * d {
                assert!((got[i] - want[i]).abs() < 1e-5, "n={n} row={}: {} {}", i / d, got[i], want[i]);
            }
        }
    }
}

/// A driver may compute tanh from exp(x), which overflows past 88 and gives NaN (AMD on Windows). Activations reach that, so
/// their shaders clamp the argument. Attention scores and the gates listed here stay far below it.
#[test]
fn activation_tanh_arguments_are_clamped() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");
    for f in std::fs::read_dir(dir).unwrap().flatten() {
        let name = f.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".comp") || name.contains("att") || name == "inkling_ctrl.comp" {
            continue;
        }
        let src = std::fs::read_to_string(f.path()).unwrap();
        for line in src.lines().map(|l| l.split("//").next().unwrap_or("")) {
            assert_eq!(line.matches("tanh(").count(), line.matches("tanh(clamp(").count(), "{name}: {line}");
        }
    }
}

/// `Sg32Policy::AllButMatmuls` runs these at any subgroup width.
#[test]
fn tiled_matmuls_have_no_subgroup_operations() {
    for f in ["qmm_q8.comp", "qmm_tiled.comp", "dequant_i8.glsl", "dequant8.glsl"] {
        let src = std::fs::read_to_string(format!("{}/shaders/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        assert!(!src.contains("subgroup") && !src.contains("gl_Subgroup"), "{f}");
    }
}

#[test]
fn vk_canvas_sample_and_soft_embedding() {
    let c = ctx();
    let mut rng = Lcg(77);
    let (nv, k, rows, row0) = (9001usize, 512usize, 5usize, 3usize);
    let (temp, seed) = (0.6f32, 1234u32);
    let logits: Vec<f32> = (0..rows * nv)
        .map(|i| rng.f().powi(9) * [30.0, 8.0, 3.0, 0.0, 15.0][i / nv])
        .collect();
    let table = rand_weights(WType::Q6K, k, nv, &mut rng);
    let mk = |n: usize| c.create_device_buffer(n as u64 * 4).unwrap();
    let list_len = 2 * CANVAS_LIST as usize;
    let (bx, bres, blist, bout) = (mk(rows * nv), mk((row0 + rows) * 4), mk(rows * list_len), mk((row0 + rows) * k));
    let btab = c.create_device_buffer(table.len() as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&logits)).unwrap();
    c.upload(&btab, 0, &table).unwrap();
    let mut rec = c.begin();
    rec.canvas_sample([&bx, &bres, &blist], nv as u32, temp, seed, row0 as u32, rows as u32);
    rec.barrier();
    rec.embed_soft(WType::Q6K, [&btab, &blist, &bres, &bout], k as u32, 2.0, row0 as u32, rows as u32);
    rec.finish_and_wait().unwrap();
    let (mut res, mut out) = (vec![0u32; (row0 + rows) * 4], vec![0f32; (row0 + rows) * k]);
    c.download(&bres, 0, bytemuck::cast_slice_mut(&mut res)).unwrap();
    c.download(&bout, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
    let hash = |x: u32| {
        let s = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
        (w >> 22) ^ w
    };
    let first_max = |y: &[f32]| (0..nv).fold(0, |b, v| if y[v] > y[b] { v } else { b });
    let rb = table.len() / nv;
    for (r, x) in logits.chunks_exact(nv).enumerate() {
        let (best, key) = (first_max(x), hash(seed + (row0 + r) as u32));
        let d: Vec<f32> = x.iter().map(|v| (v - x[best]) / temp).collect();
        let z: f64 = d.iter().map(|&d| d.exp() as f64).sum();
        let p: Vec<f32> = d.iter().map(|&d| (d.exp() as f64 / z) as f32).collect();
        let entropy = z.ln() - p.iter().zip(&d).map(|(p, d)| (p * d) as f64).sum::<f64>();
        let noisy: Vec<f32> = d
            .iter()
            .enumerate()
            .map(|(v, d)| {
                let u = ((hash(key ^ v as u32) >> 9) as f32 + 0.5) / 8_388_608.0;
                d - (-u.ln()).ln()
            })
            .collect();
        let likely: Vec<usize> = (0..nv).filter(|&v| p[v] >= 1.0 / CANVAS_LIST as f32).collect();
        let mut soft = vec![0f32; k];
        let mut row = vec![0f32; k];
        for &v in &likely {
            dequantize_row(WType::Q6K.ggml(), &table[v * rb..(v + 1) * rb], &mut row, k);
            soft.iter_mut().zip(&row).for_each(|(s, w)| *s += 2.0 * p[v] * w);
        }
        let (res, out) = (&res[(row0 + r) * 4..][..4], &out[(row0 + r) * k..][..k]);
        assert_eq!(res[..2], [best as u32, first_max(&noisy) as u32], "row {r}");
        let h = f32::from_bits(res[2]) as f64;
        assert!((h - entropy).abs() < 1e-3 * (1.0 + entropy), "row {r}: {h} {entropy}");
        assert_eq!(res[3] as usize, likely.len(), "row {r}");
        let top = soft.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (a, b) in out.iter().zip(&soft) {
            assert!((a - b).abs() < 1e-3 * top, "row {r}: {a} {b}");
        }
    }
}

/// Neutrino-2's packed matrices against the CPU kernels (`ocak_cpu::packed`), one vector at a time and in batches.
#[test]
fn packed_matrices_match_cpu() {
    use ocak_cpu::packed;
    let c = ctx();
    c.prepare_packed().unwrap();
    let mut s = 7u32;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let up = |v: &[u32]| {
        let b = c.create_device_buffer((v.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let check = |name: &str, got: &Buffer, want: &[f32]| {
        let mut g = vec![0f32; want.len()];
        c.download(got, 0, bytemuck::cast_slice_mut(&mut g)).unwrap();
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = g.iter().zip(want).fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        assert!(
            worst < 2e-2 * top && g.iter().all(|v| v.is_finite()),
            "{name}: off by {worst} of {top}"
        );
    };
    // Householder matrices are orthogonal.
    let order = |n: usize| -> Vec<f32> { (0..n * n).map(|i| f32::from(u8::from(i % n == i / n)) - 2.0 / n as f32).collect() };
    let codebook: Vec<u32> = (0..1024)
        .map(|_| u32::from_le_bytes(std::array::from_fn(|_| ((r() % 201) as i32 - 100) as i8 as u8)))
        .collect();
    let states = packed::expand_codebook(&codebook);
    let b_codebook = up(&codebook);

    // Trellis: 6 matrices of all rates; tokens with 2 experts each, most of them the first.
    let (n_exp, n_used, m) = (6usize, 2usize, 96usize);
    for (k, x_div, batch) in [(2304usize, n_used, 40usize), (1152, 1, 40), (2304, n_used, 7), (1152, 1, 4)] {
        let tiles = k / packed::TILE;
        let input = PackedInput::pick(k, 9, true).unwrap();
        let (mut words, mut index) = (Vec::new(), Vec::new());
        for e in 0..n_exp {
            let rate = 4 + e % 5;
            index.extend([words.len() as u32, rate as u32]);
            words.extend((0..m * tiles * packed::tile_words(rate)).map(|_| r()));
        }
        let scale: Vec<f32> = (0..n_exp * m).map(|_| 0.01 + (r() % 100) as f32 * 1e-4).collect();
        let sign: Vec<f32> = (0..k).map(|_| if r() % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let q = order(9);
        let ids: Vec<u32> = (0..batch).flat_map(|t| [0, 1 + (t % (n_exp - 1)) as u32]).collect();
        let n = batch * n_used;
        let x: Vec<f32> = (0..n / x_div * k).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut want = vec![0f32; n * m];
        for (e, out) in want.chunks_mut(m).enumerate() {
            let v = e / x_div;
            let mut y = vec![0f32; k];
            packed::rotate(&x[v * k..(v + 1) * k], &sign, &q, 9, &mut y);
            let y = packed::quantize(&y, packed::TILE);
            let a = ids[e] as usize;
            let (first, rate) = (index[2 * a] as usize, index[2 * a + 1] as usize);
            for (b, out) in out.chunks_mut(packed::LANES).enumerate() {
                packed::trellis_rows(&states, &words[first..], rate, &y, &scale[a * m..], b * packed::LANES, out);
            }
        }
        let w = TrellisBuffers {
            words: &up(&words),
            index: &up(&index),
            scale: &up(&bits(&scale)),
            codebook: &b_codebook,
        };
        let (bx, bs, bq, bids) = (up(&bits(&x)), up(&bits(&sign)), up(&bits(&q)), up(&ids));
        let by = up(&vec![0; n / x_div * input.words() as usize]);
        let blist = up(&vec![0; n_exp * (batch + 1)]);
        let work = Recorder::max_moe_tiles(batch as u32, n as u32, n_exp as u32);
        let btiles = up(&vec![0; work as usize]);
        let (one, many) = (up(&vec![0; n * m]), up(&vec![0; n * m]));
        let mut rec = c.try_begin().unwrap();
        rec.packed_rot(input, &bx, 0, &bs, &bq, &by, 0, (n / x_div) as u32);
        rec.moe_group(&bids, &blist, n as u32, n_exp as u32, batch as u32);
        rec.barrier();
        rec.moe_tiles(&blist, n_exp as u32, batch as u32, n as u32, &btiles);
        rec.barrier();
        rec.trellis_mv(&w, &bids, n as u32, &by, 0, x_div as u32, &one, 0, m as u32, tiles as u32);
        rec.trellis_mm(
            &w,
            &blist,
            n_exp as u32,
            batch as u32,
            (&btiles, work),
            &by,
            0,
            x_div as u32,
            &many,
            0,
            m as u32,
            tiles as u32,
        );
        rec.finish_and_wait().unwrap();
        check("trellis_mv", &one, &want);
        check("trellis_mm", &many, &want);
    }

    // Codes of 3 to 5 bits.
    let mut table = Vec::new();
    for b in 3..=5u32 {
        let value = |c: u32| (c as i32 * 7 - (1 << (b - 1)) * 7) as i8 as u8 as u32;
        table.extend((0..1u32 << (2 * b)).map(|p| value(p & ((1 << b) - 1)) | value(p >> b) << 8));
    }
    table.extend(bits(&[1.0, 0.5, 0.25]));
    let b_table = up(&table);
    for (nb, group, k, nq) in [(3, 128, 2304, 9), (4, 128, 2304, 9), (5, 64, 2304, 9), (4, 128, 3072, 3)] {
        let input = PackedInput::pick(k, nq, false).unwrap();
        let groups = k / group;
        let nw = packed::nf_words(nb, group);
        let mut words: Vec<u32> = (0..m / packed::LANES * groups * nw).map(|_| r()).collect();
        for g in words.chunks_mut(nw) {
            let mut f = || half::f16::from_f32(0.1 + (r() % 100) as f32 * 0.01).to_bits() as u32;
            g[..16].iter_mut().for_each(|w| *w = f() | f() << 16);
        }
        let sign: Vec<f32> = (0..k).map(|_| if r() % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let q = order(nq);
        for n in [1usize, 3, 8, 37] {
            let x: Vec<f32> = (0..n * k).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut want = vec![0f32; n * m];
            for (x, out) in x.chunks(k).zip(want.chunks_mut(m)) {
                let mut y = vec![0f32; k];
                packed::rotate(x, &sign, &q, nq, &mut y);
                let y = packed::quantize(&y, packed::NF_BLOCK);
                for (b, out) in out.chunks_mut(packed::LANES).enumerate() {
                    packed::nf_rows(&table, &words, nb, group, &y, b * packed::LANES, out);
                }
            }
            let (bx, bs, bq, bw) = (up(&bits(&x)), up(&bits(&sign)), up(&bits(&q)), up(&words));
            let by = up(&vec![0; n * input.words() as usize]);
            let out = up(&vec![0; n * m]);
            let mut rec = c.try_begin().unwrap();
            rec.packed_rot(input, &bx, 0, &bs, &bq, &by, 0, n as u32);
            rec.barrier();
            rec.nf_mm(nb as u32, &bw, &b_table, &by, 0, n as u32, &out, 0, m as u32, groups as u32);
            rec.finish_and_wait().unwrap();
            check(&format!("nf {nb} bits, {k} columns, {n} vectors"), &out, &want);
        }
    }
}

/// A logged convolution can go back to the state after any of its tokens, and gives the same results.
#[test]
fn logged_convolution_goes_back() {
    let c = ctx();
    let mut rng = Lcg(5);
    let (n_ch, n_conv, n_tok) = (70u32, 4u32, CONV_LOG);
    let nh = n_conv - 1;
    let mut up = |n: u32| {
        let v: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let b = c.create_device_buffer(4 * n as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(&v)).unwrap();
        (b, v)
    };
    let ((inp, _), (wt, _), (hist, start)) = (up(n_ch * n_tok), up(n_ch * n_conv), up(n_ch * nh));
    let (log, out) = (up(n_ch * (nh + CONV_LOG)).0, up(n_ch * n_tok).0);
    let read = |b: &Buffer| {
        let mut v = vec![0f32; (b.size() / 4) as usize];
        c.download(b, 0, bytemuck::cast_slice_mut(&mut v)).unwrap();
        v
    };
    let run = |n: u32, log: Option<(&Buffer, u64)>| {
        c.upload(&hist, 0, bytemuck::cast_slice(&start)).unwrap();
        let mut rec = c.begin();
        rec.inkling_conv_batch(
            &inp, 0, n_ch, &wt, &inp, 0, 0, &hist, 0, &out, 0, n_ch, n_ch, n_conv, false, 1, n, log,
        );
        rec.finish_and_wait().unwrap();
        (read(&hist), read(&out))
    };
    let plain: Vec<_> = (1..=n_tok).map(|n| run(n, None)).collect();
    assert_eq!(run(n_tok, Some((&log, 0))), plain[n_tok as usize - 1]);
    for keep in 1..=n_tok {
        let mut rec = c.begin();
        rec.hist_back(&log, &hist, n_ch, nh, keep);
        rec.finish_and_wait().unwrap();
        assert_eq!(read(&hist), plain[keep as usize - 1].0, "after {keep} tokens");
    }
}

/// A few activation channels can be larger than FP16 can hold.
#[test]
fn tiled_float_matmul_takes_large_activations() {
    let c = ctx();
    let mut rng = Lcg(77);
    let (k, m, nb) = (256usize, 96usize, 64usize);
    let mut x: Vec<f32> = (0..nb * k).map(|_| rng.f()).collect();
    (0..nb).for_each(|t| x[t * k + 7] = 100_000.0);
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    let by = c.create_device_buffer((nb * m * 4) as u64).unwrap();
    for ty in [WType::BF16, WType::F16, WType::F32] {
        let w = rand_weights(ty, k, m, &mut rng);
        let bw = c.create_device_buffer(w.len() as u64).unwrap();
        c.upload(&bw, 0, &w).unwrap();
        let mut rec = c.begin();
        rec.qmm(ty, &bw, 0, &bx, 0, &by, 0, k as u32, m as u32, nb as u32);
        rec.finish_and_wait().unwrap();
        let (mut got, mut want) = (vec![0f32; nb * m], vec![0f32; m]);
        c.download(&by, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
        for t in 0..nb {
            ocak_cpu::gemv_f32(ty.ggml(), &w, &x[t * k..(t + 1) * k], &mut want, k, m);
            for (g, w) in got[t * m..].iter().zip(&want) {
                assert!((g - w).abs() < 1e-3 * w.abs() + 0.1, "{ty:?} token {t}: {g} vs {w}");
            }
        }
    }
}

#[test]
fn vk_prepared_step_runs_and_goes_stale() {
    // Its own context: other tests free buffers of the shared one.
    let ctx = VkContext::new().unwrap();
    let f = |v: &[f32]| ctx.create_device_buffer_from_slice(bytemuck::cast_slice(v)).unwrap();
    let (x, one, ten) = (f(&[0.0; 64]), f(&[1.0; 64]), f(&[10.0; 64]));
    let reads: [(&Buffer, u64, u64); 1] = [(&x, 0, 256)];
    let mut out = [0f32; 64];
    let mut rec = ctx.try_begin().unwrap();
    if !rec.can_split() {
        return;
    }
    // x += 1 now, x += 10 prepared.
    rec.add(&x, 0, &one, 0, 64);
    rec.record_reads(&reads);
    rec.submit(None).unwrap();
    rec.begin_ahead().unwrap();
    rec.add(&x, 0, &ten, 0, 64);
    rec.record_reads(&reads);
    let a = rec.end_ahead().unwrap();
    rec.wait_and_read(&mut [bytemuck::cast_slice_mut(&mut out)]).unwrap();
    assert_eq!(out, [1.0; 64]);
    // x += 1, then the prepared part in the same submission; another one is prepared meanwhile.
    let mut rec = ctx.try_begin().unwrap();
    assert!(rec.ahead_valid(a));
    rec.add(&x, 0, &one, 0, 64);
    rec.barrier();
    rec.submit(Some(a)).unwrap();
    assert!(!rec.ahead_valid(a), "submitted twice");
    rec.begin_ahead().unwrap();
    rec.add(&x, 0, &ten, 0, 64);
    rec.record_reads(&reads);
    let b = rec.end_ahead().unwrap();
    rec.wait_and_read(&mut [bytemuck::cast_slice_mut(&mut out)]).unwrap();
    assert_eq!(out, [12.0; 64]);
    // Freeing a buffer makes it stale.
    drop(one);
    let mut rec = ctx.try_begin().unwrap();
    assert!(!rec.ahead_valid(b));
    // A recording given up half-way leaves the context usable.
    rec.add(&x, 0, &ten, 0, 64);
    rec.submit(None).unwrap();
    rec.begin_ahead().unwrap();
    rec.add(&x, 0, &ten, 0, 64);
    drop(rec);
    let mut rec = ctx.try_begin().unwrap();
    rec.add(&x, 0, &ten, 0, 64);
    rec.finish_and_read(&mut [(&x, 0, bytemuck::cast_slice_mut(&mut out))]).unwrap();
    assert_eq!(out, [32.0; 64]);
}

#[test]
fn vk_qmv_q8_dedup_64bit_mask_matches_naive() {
    // Regression test for `1u << j` UB when `bt * n_run > 32` (`5 * 8 = 40`).
    let c = VkContext::new().expect("vulkan init");
    let (k, m, n_exp, bt, n_run, id_stride) = (256usize, 33usize, 10usize, 5usize, 8usize, 8usize);
    assert!(bt * n_run > 32 && bt * n_run <= 64);
    let rb = WType::Q4K.row_bytes(k as u32) as usize;
    let slice_bytes = (m * rb) as u64;
    let mut s = 0xDE00_6464u64;
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u8
    };
    let raw: Vec<u8> = (0..n_exp * slice_bytes as usize).map(|_| next_u8() & 0x3F).collect();
    let x: Vec<f32> = (0..bt * k).map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.05).collect();
    // Distinct top-k ids per token (matching the shader contract), with heavy overlap across slots >= 32 and < 32.
    let mut ids = vec![0u32; bt * id_stride];
    for t in 0..bt {
        for r in 0..n_run {
            ids[t * id_stride + r] = ((t + r) % n_exp) as u32;
        }
    }
    let bw = c.create_device_buffer(raw.len() as u64).unwrap();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    let bi = c.create_device_buffer((ids.len() * 4) as u64).unwrap();
    let by_dedup = c.create_device_buffer((bt * n_run * m * 4) as u64).unwrap();
    let by_ref = c.create_device_buffer((bt * n_run * m * 4) as u64).unwrap();
    c.upload(&bw, 0, &raw).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    c.upload(&bi, 0, bytemuck::cast_slice(&ids)).unwrap();

    // Direct dispatch of `qmvqid[0]` (Q4_K dedup kernel with 64-bit mask_lo/mask_hi).
    let mut rec = c.begin();
    let q_off = rec.quantize_q8(&bx, 0, k as u32, bt as u32).expect("quantize");
    let n = bt as u64 * k as u64;
    let pc = [
        0u32,
        off_u32(q_off / 8),
        off_u32((q_off + n) / 16),
        0u32,
        k as u32,
        m as u32,
        rb as u32,
        bt as u32,
        0u32,
        off_u32(slice_bytes),
        0u32,
        n_run as u32,
        id_stride as u32,
    ];
    rec.dispatch_raw(
        &c.pipelines.qmvqid[0],
        &[bw.buf, c.q8_scratch, c.q8_scratch, by_dedup.buf, c.iq_buf, bi.buf],
        bytemuck::cast_slice(&pc),
        (m as u32).div_ceil(4),
        (bt * n_run) as u32,
        1,
    );
    let mut out_dedup = vec![0f32; bt * n_run * m];
    rec.finish_and_read(&mut [(&by_dedup, 0, bytemuck::cast_slice_mut(&mut out_dedup))])
        .unwrap();

    let mut rec2 = c.begin();
    for t in 0..bt {
        for r in 0..n_run {
            let ex_id = ids[t * id_stride + r] as u64;
            let ok = rec2.qmv_int8_dispatch(
                WType::Q4K,
                &bw,
                ex_id * slice_bytes,
                &bx,
                (t * k) as u64,
                &by_ref,
                ((t * n_run + r) * m) as u64,
                k as u32,
                m as u32,
                1,
            );
            assert!(ok);
        }
    }
    let mut out_ref = vec![0f32; bt * n_run * m];
    rec2.finish_and_read(&mut [(&by_ref, 0, bytemuck::cast_slice_mut(&mut out_ref))])
        .unwrap();
    let max_err = out_ref.iter().zip(&out_dedup).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_mag = out_ref.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    assert!(
        max_err <= 1e-3 * max_mag,
        "qmv_q8_dedup 64-bit mask mismatch: max_err={max_err} max_mag={max_mag}"
    );
}

#[test]
fn vk_qmv_bf16_v2_matches_qmvm() {
    let c = VkContext::new().expect("vulkan init");
    if c.pipelines.qmv_bf16_v2.is_none() {
        return;
    }
    let (k, m) = (1024usize, 37usize);
    let mut s = 0xBF16_BEEFu64;
    let mut next_u16 = || -> u16 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // Keep finite small BF16 values (~[-1, 1]) by masking exponent.
        let raw = (s >> 48) as u16;
        let sign = raw & 0x8000;
        let exp = (raw & 0x0380).wrapping_add(0x3C00); // 2^-7 .. 2^0
        let mant = raw & 0x007F;
        sign | exp | mant
    };
    let w_u16: Vec<u16> = (0..m * k).map(|_| next_u16()).collect();
    let x: Vec<f32> = (0..5 * k).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
    let bw = c.create_device_buffer((w_u16.len() * 2) as u64).unwrap();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    let by_ref = c.create_device_buffer((5 * m * 4) as u64).unwrap();
    let by_v2 = c.create_device_buffer((5 * m * 4) as u64).unwrap();
    c.upload(&bw, 0, bytemuck::cast_slice(&w_u16)).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    for batch in [1u32, 3, 5] {
        let pc = [0u32, 0, 0, k as u32, m as u32, WType::BF16.row_bytes(k as u32), batch];
        let mut rec = c.begin();
        rec.dispatch_raw(
            &c.pipelines.qmvm[qmmt_index(WType::BF16)],
            &[bw.buf, bx.buf, by_ref.buf, c.iq_buf],
            bytemuck::cast_slice(&pc),
            (m as u32).div_ceil(4),
            1,
            1,
        );
        rec.dispatch_raw(
            c.pipelines.qmv_bf16_v2.as_ref().unwrap(),
            &[bw.buf, bx.buf, by_v2.buf, c.iq_buf],
            bytemuck::cast_slice(&pc),
            (m as u32).div_ceil(8),
            1,
            1,
        );
        let mut out_ref = vec![0f32; batch as usize * m];
        let mut out_v2 = vec![0f32; batch as usize * m];
        rec.finish_and_read(&mut [
            (&by_ref, 0, bytemuck::cast_slice_mut(&mut out_ref)),
            (&by_v2, 0, bytemuck::cast_slice_mut(&mut out_v2)),
        ])
        .unwrap();
        let max_err = out_ref.iter().zip(&out_v2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "BF16 v2 batch={batch} max_err={max_err}");
    }
}

#[test]
fn vk_qmv_id_down_sum_q4k_matches_separate() {
    let c = VkContext::new().expect("vulkan init");
    if c.pipelines.qmv_id_down_sum_q4_k.is_none() {
        return;
    }
    let (k, m, n_exp, bt, n_run, id_stride) = (512usize, 35usize, 6usize, 5usize, 4usize, 8usize);
    let rb = WType::Q4K.row_bytes(k as u32) as usize;
    let slice_bytes = (m * rb) as u64;
    let mut s = 0xD045_5A11u64;
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u8
    };
    let raw: Vec<u8> = (0..n_exp * slice_bytes as usize).map(|_| next_u8() & 0x3F).collect();
    let x: Vec<f32> = (0..bt * id_stride * k).map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.04).collect();
    let mut ids = vec![0u32; bt * id_stride];
    let mut wts = vec![0f32; bt * id_stride];
    for t in 0..bt {
        for r in 0..id_stride {
            ids[t * id_stride + r] = ((t * 3 + r) % n_exp) as u32;
            wts[t * id_stride + r] = if r < n_run { 0.1 + 0.05 * r as f32 } else { 0.0 };
        }
    }
    let bw = c.create_device_buffer(raw.len() as u64).unwrap();
    let bx = c.create_device_buffer((x.len() * 4) as u64).unwrap();
    let bi = c.create_device_buffer((ids.len() * 4) as u64).unwrap();
    let bwts = c.create_device_buffer((wts.len() * 4) as u64).unwrap();
    let btmp = c.create_device_buffer((bt * n_run * m * 4) as u64).unwrap();
    let by_ref = c.create_device_buffer((bt * m * 4) as u64).unwrap();
    let by_ds = c.create_device_buffer((bt * m * 4) as u64).unwrap();
    c.upload(&bw, 0, &raw).unwrap();
    c.upload(&bx, 0, bytemuck::cast_slice(&x)).unwrap();
    c.upload(&bi, 0, bytemuck::cast_slice(&ids)).unwrap();
    c.upload(&bwts, 0, bytemuck::cast_slice(&wts)).unwrap();

    // Reference: per-slot qmvqid[0] + CPU weighted sum.
    let mut rec = c.begin();
    let rows = (bt * id_stride) as u32;
    let q_off = rec.quantize_q8(&bx, 0, k as u32, rows).expect("quantize");
    let n = rows as u64 * k as u64;
    let pc_ds = [
        0u32,
        off_u32(q_off / 8),
        off_u32((q_off + n) / 16),
        0u32,
        k as u32,
        m as u32,
        rb as u32,
        off_u32(slice_bytes),
        0u32,
        n_run as u32,
        id_stride as u32,
    ];
    rec.dispatch_raw(
        c.pipelines.qmv_id_down_sum_q4_k.as_ref().unwrap(),
        &[bw.buf, c.q8_scratch, c.q8_scratch, by_ds.buf, c.iq_buf, bi.buf, bwts.buf],
        bytemuck::cast_slice(&pc_ds),
        (m as u32).div_ceil(4),
        bt as u32,
        1,
    );
    let mut out_ds = vec![0f32; bt * m];
    rec.finish_and_read(&mut [(&by_ds, 0, bytemuck::cast_slice_mut(&mut out_ds))])
        .unwrap();

    // Separate reference pass via `qmvqid[0]` per (t, r) row.
    let mut rec2 = c.begin();
    for t in 0..bt {
        for r in 0..n_run {
            let ex_id = ids[t * id_stride + r] as u64;
            let x_row_off = ((t * id_stride + r) * k) as u64;
            let y_row_off = ((t * n_run + r) * m) as u64;
            let ok = rec2.qmv_int8_dispatch(
                WType::Q4K,
                &bw,
                ex_id * slice_bytes,
                &bx,
                x_row_off,
                &btmp,
                y_row_off,
                k as u32,
                m as u32,
                1,
            );
            assert!(ok);
        }
    }
    rec2.barrier();
    let mut tmp_out = vec![0f32; bt * n_run * m];
    rec2.finish_and_read(&mut [(&btmp, 0, bytemuck::cast_slice_mut(&mut tmp_out))])
        .unwrap();
    let mut ref_out = vec![0f32; bt * m];
    for t in 0..bt {
        for r in 0..n_run {
            let w = wts[t * id_stride + r];
            for j in 0..m {
                ref_out[t * m + j] += w * tmp_out[(t * n_run + r) * m + j];
            }
        }
    }
    let _ = by_ref;
    let max_err = ref_out.iter().zip(&out_ds).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_mag = ref_out.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    assert!(max_err <= 1e-3 * max_mag, "down_sum max_err={max_err} max_mag={max_mag}");
}

#[test]
fn vk_deltanet_dblbuf_and_merged_ba_match_snap() {
    let c = ctx();
    let mut rng = Lcg(0xdead_beef_1234_5678);
    let (nkh, nvh, hd, bt) = (16u32, 32u32, 128u32, 4u32);
    let conv_ch = (2 * nkh + nvh) * hd;
    let qkv: Vec<f32> = (0..(bt * conv_ch) as usize).map(|_| rng.f() * 0.2).collect();
    let alpha: Vec<f32> = (0..(bt * nvh) as usize).map(|_| rng.f() * 0.2).collect();
    let beta: Vec<f32> = (0..(bt * nvh) as usize).map(|_| rng.f() * 0.2).collect();
    let mut ba = Vec::with_capacity((bt * 2 * nvh) as usize);
    for t in 0..bt as usize {
        ba.extend_from_slice(&beta[t * nvh as usize..(t + 1) * nvh as usize]);
        ba.extend_from_slice(&alpha[t * nvh as usize..(t + 1) * nvh as usize]);
    }
    let dt_bias: Vec<f32> = (0..nvh as usize).map(|_| rng.f() * 0.1).collect();
    let ssm_a: Vec<f32> = (0..nvh as usize).map(|_| -0.1 - rng.f().abs() * 0.5).collect();
    let st0: Vec<f32> = (0..(nvh * hd * hd) as usize).map(|_| rng.f() * 0.05).collect();

    let mk = |data: &[f32]| {
        let b = c.create_device_buffer((data.len() * 4) as u64).unwrap();
        c.upload(&b, 0, bytemuck::cast_slice(data)).unwrap();
        b
    };
    let b_qkv = mk(&qkv);
    let b_a = mk(&alpha);
    let b_b = mk(&beta);
    let b_ba = mk(&ba);
    let b_dt = mk(&dt_bias);
    let b_sa = mk(&ssm_a);
    let b_st_ref = mk(&st0);
    let b_st_src = mk(&st0);
    let b_st_dst = c.create_device_buffer((st0.len() * 4) as u64).unwrap();
    let b_st_replay = c.create_device_buffer((st0.len() * 4) as u64).unwrap();
    let b_snap = c.create_device_buffer(((bt - 1) as usize * st0.len() * 4) as u64).unwrap();
    let b_out_ref = c.create_device_buffer((bt * nvh * hd * 4) as u64).unwrap();
    let b_out_new = c.create_device_buffer((bt * nvh * hd * 4) as u64).unwrap();

    let mut rec = c.begin();
    rec.deltanet_step_batch_snap(
        &b_qkv,
        &b_a,
        &b_b,
        &b_dt,
        &b_sa,
        &b_st_ref,
        &b_out_ref,
        nkh,
        nvh,
        hd,
        1e-6,
        bt,
        Some((&b_snap, bt - 1)),
    );
    rec.deltanet_step_batch_ext(
        &b_qkv,
        &b_ba,
        &b_ba,
        &b_dt,
        &b_sa,
        &b_st_src,
        &b_out_new,
        nkh,
        nvh,
        hd,
        1e-6,
        bt,
        Some((&b_st_dst, u32::MAX)),
        2 * nvh,
    );
    rec.deltanet_step_batch_ext(
        &b_qkv,
        &b_ba,
        &b_ba,
        &b_dt,
        &b_sa,
        &b_st_src,
        &b_out_new,
        nkh,
        nvh,
        hd,
        1e-6,
        2,
        Some((&b_st_replay, u32::MAX)),
        2 * nvh,
    );
    let mut o_ref = vec![0f32; (bt * nvh * hd) as usize];
    let mut o_new = vec![0f32; (bt * nvh * hd) as usize];
    let mut s_ref = vec![0f32; st0.len()];
    let mut s_dst = vec![0f32; st0.len()];
    let mut s_src = vec![0f32; st0.len()];
    let mut s_snap1 = vec![0f32; st0.len()];
    let mut s_replay = vec![0f32; st0.len()];
    rec.finish_and_read(&mut [
        (&b_out_ref, 0, bytemuck::cast_slice_mut(&mut o_ref)),
        (&b_out_new, 0, bytemuck::cast_slice_mut(&mut o_new)),
        (&b_st_ref, 0, bytemuck::cast_slice_mut(&mut s_ref)),
        (&b_st_dst, 0, bytemuck::cast_slice_mut(&mut s_dst)),
        (&b_st_src, 0, bytemuck::cast_slice_mut(&mut s_src)),
        (&b_snap, (st0.len() * 4) as u64, bytemuck::cast_slice_mut(&mut s_snap1)),
        (&b_st_replay, 0, bytemuck::cast_slice_mut(&mut s_replay)),
    ])
    .unwrap();
    assert_eq!(
        o_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        o_new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "outputs differ"
    );
    assert_eq!(
        s_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_dst.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "final state differs"
    );
    assert_eq!(
        st0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_src.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "src state was mutated!"
    );
    assert_eq!(
        s_snap1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_replay.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "replay state differs from snap[1]!"
    );
}

/// Calls with more values than one row of 65535 workgroups covers (long batches of models with wide feed-forward layers).
#[test]
fn vk_elementwise_past_the_workgroup_limit() {
    let c = ctx();
    let (ff, rows) = (4096usize, 4097usize);
    let n = ff * rows;
    assert!(n > 65535 * 256);
    let f = |i: usize| ((i * 7919) % 1013) as f32 / 300.0 - 1.5;
    let xs: Vec<f32> = (0..2 * n).map(f).collect();
    let src = c.create_device_buffer_from_slice(bytemuck::cast_slice(&xs)).unwrap();
    let out = c.create_device_buffer(n as u64 * 4).unwrap();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let gelu = |v: f32| 0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044715 * v * v * v)).tanh());
    let (gate, up) = (|i: usize| f(i), |i: usize| f(n + i));
    let mut got = vec![0f32; n];
    let mut check = |what: &str, run: &dyn Fn(&mut Recorder), want: &dyn Fn(usize) -> f32| {
        let mut rec = c.begin();
        run(&mut rec);
        rec.finish_and_wait().unwrap();
        c.download(&out, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let bad = (0..n).find(|&i| (got[i] - want(i)).abs() > 1e-4);
        assert!(bad.is_none(), "{what} at {bad:?} of {n}");
    };
    let (un, off) = (n as u32, n as u64);
    check("copy", &|r| r.copy(&src, off, &out, 0, un), &up);
    check("swiglu", &|r| r.swiglu(&src, 0, &src, off, &out, 0, un), &|i| silu(gate(i)) * up(i));
    check("geglu", &|r| r.geglu(&src, 0, &src, off, &out, 0, un, false), &|i| {
        gelu(gate(i)) * up(i)
    });
    check("swiglu_oai", &|r| r.swiglu_oai(&src, 0, &src, off, &out, 0, un, 1.0, 9.0), &|i| {
        silu(gate(i)) * (up(i) + 1.0)
    });
    check("relu2_clamp", &|r| r.relu2_clamp(&src, 0, &out, 0, un, 0.0), &|i| {
        gate(i).max(0.0).powi(2)
    });
    check("geglu_split", &|r| r.geglu_split(&src, &out, rows as u32, ff as u32), &|i| {
        let g = (i / ff) * 2 * ff + i % ff;
        gelu(f(g)) * f(g + ff)
    });
    let in_place = |r: &mut Recorder, op: &dyn Fn(&mut Recorder)| {
        r.copy(&src, 0, &out, 0, un);
        r.barrier();
        op(r);
    };
    check("scale", &|r| in_place(r, &|r| r.scale(&out, 0, un, 3.0)), &|i| gate(i) * 3.0);
    check("softcap", &|r| in_place(r, &|r| r.softcap(&out, 0, un, 2.0)), &|i| {
        (gate(i) / 2.0).tanh() * 2.0
    });
}
