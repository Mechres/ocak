//! Temporary isolation check for deltanet_chunk_f32 determinism.
use ocak_hip::{HipContext, HipHybridOps};

struct Lcg(u64);
impl Lcg {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32 - 1.0
    }
}

fn main() {
    let ctx = HipContext::new(0).expect("hip context");
    let hops = HipHybridOps::compile(&ctx).unwrap();
    let stream = ctx.create_stream().unwrap();
    let mut rng = Lcg(777);
    let nkh: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(4);
    let nvh: usize = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(8);
    let (nkh, nvh, hd, batch) = (nkh, nvh, 128usize, 256usize);
    let conv_ch = 2 * nkh * hd + nvh * hd;
    let qkv: Vec<f32> = (0..batch * conv_ch).map(|_| rng.f()).collect();
    let alpha: Vec<f32> = (0..batch * nvh).map(|_| rng.f()).collect();
    let beta: Vec<f32> = (0..batch * nvh).map(|_| rng.f()).collect();
    let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
    let ssm_a: Vec<f32> = (0..nvh).map(|_| -rng.f().abs()).collect();
    let st0: Vec<f32> = (0..nvh * hd * hd).map(|_| rng.f() * 0.1).collect();
    let b_qkv = ctx.buffer_from_slice(&qkv).unwrap();
    let b_al = ctx.buffer_from_slice(&alpha).unwrap();
    let b_bt = ctx.buffer_from_slice(&beta).unwrap();
    let b_dt = ctx.buffer_from_slice(&dt_bias).unwrap();
    let b_sa = ctx.buffer_from_slice(&ssm_a).unwrap();
    // Step path determinism control
    let mut souts = Vec::new();
    for _ in 0..2 {
        let b_st = ctx.buffer_from_slice(&st0).unwrap();
        let b_o = ctx.alloc_buffer(batch * nvh * hd * 4).unwrap();
        hops.deltanet_step_ab(&stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st, &b_o,
            nkh as u32, nvh as u32, hd as u32, 1e-6, batch as u32, nvh as u32).unwrap();
        souts.push((b_o, b_st));
    }
    stream.synchronize().unwrap();
    {
        let mut a = vec![0f32; batch * nvh * hd];
        let mut b = vec![0f32; batch * nvh * hd];
        souts[0].0.download(bytemuck::cast_slice_mut(&mut a)).unwrap();
        souts[1].0.download(bytemuck::cast_slice_mut(&mut b)).unwrap();
        println!("step o_diff={}", a.iter().zip(&b).filter(|(x,y)| x.to_bits()!=y.to_bits()).count());
    }
    let mut outs = Vec::new();
    let mut sts = Vec::new();
    for _ in 0..3 {
        let b_st = ctx.buffer_from_slice(&st0).unwrap();
        let b_o = ctx.alloc_buffer(batch * nvh * hd * 4).unwrap();
        hops.deltanet_chunk(&stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st, &b_o,
            nkh as u32, nvh as u32, hd as u32, 1e-6, batch as u32, nvh as u32).unwrap();
        outs.push(b_o);
        sts.push(b_st);
    }
    stream.synchronize().unwrap();
    let mut o0 = vec![0f32; batch * nvh * hd];
    let mut s0 = vec![0f32; nvh * hd * hd];
    outs[0].download(bytemuck::cast_slice_mut(&mut o0)).unwrap();
    sts[0].download(bytemuck::cast_slice_mut(&mut s0)).unwrap();
    for k in 1..outs.len() {
        let mut ok = vec![0f32; batch * nvh * hd];
        let mut sk = vec![0f32; nvh * hd * hd];
        outs[k].download(bytemuck::cast_slice_mut(&mut ok)).unwrap();
        sts[k].download(bytemuck::cast_slice_mut(&mut sk)).unwrap();
        let od = o0.iter().zip(&ok).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let sd = s0.iter().zip(&sk).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("run {k}: o_diff={od}/{} s_diff={sd}/{}", o0.len(), s0.len());
        let mut shown = 0;
        for (i, (a, b)) in o0.iter().zip(&ok).enumerate() {
            if a.to_bits() != b.to_bits() && shown < 8 {
                println!("  o[{i}] (t={} h={} j={}) a={a:?} b={b:?}", i / (nvh * hd), (i / hd) % nvh, i % hd);
                shown += 1;
            }
        }
        for (i, (a, b)) in s0.iter().zip(&sk).enumerate() {
            if a.to_bits() != b.to_bits() {
                println!("  s[{i}] a={a:?} b={b:?}");
                break;
            }
        }
    }
}
