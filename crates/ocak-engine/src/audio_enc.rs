//! The transformer encoder that Whisper and Qwen3-ASR share: pre-LN blocks with bidirectional attention and an erf GELU
//! FFN, no positions inside the blocks. A CPU version and a Vulkan one that is checked against it.

use crate::asr::{gelu_erf, layer_norm};
use crate::exec::EngineError;
use crate::vision_gemma::{Lin, LinW};
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::sync::Arc;

pub(crate) struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Norm {
    pub fn load(g: &GgufFile, base: &str, d: usize) -> Result<Self, EngineError> {
        let get = |s: &str| -> Result<Vec<f32>, EngineError> {
            let name = format!("{base}.{s}");
            let t = g
                .tensor(&name)
                .ok_or_else(|| EngineError::Unsupported(format!("audio model: missing {name}")))?;
            let v = g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))?;
            if v.len() != d {
                return Err(EngineError::Unsupported(format!(
                    "audio model: {name} has {} values, expected {d}",
                    v.len()
                )));
            }
            Ok(v)
        };
        Ok(Self {
            w: get("weight")?,
            b: get("bias")?,
        })
    }

    /// Normalizes every row of `x` (`[n][d]`).
    pub fn rows(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let d = self.w.len();
        let mut y = vec![0f32; x.len()];
        y.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .for_each(|(o, r)| o.copy_from_slice(&layer_norm(r, &self.w, &self.b, eps)));
        y
    }
}

/// Loads a linear layer and checks its shape (`k` inputs, `m` outputs).
pub(crate) fn lin(g: &GgufFile, base: &str, k: usize, m: usize) -> Result<Lin, EngineError> {
    let l = Lin::load(g, base, false)?;
    check_lin(g, &l, base, k, m)?;
    Ok(l)
}

pub(crate) fn check_lin(g: &GgufFile, l: &Lin, base: &str, k: usize, m: usize) -> Result<(), EngineError> {
    l.check(base, k, Some(m))?;
    if let LinW::Gguf(t) = &l.w {
        if t.row_bytes() * m > g.tensor_data(t).len() || !ocak_cpu::gemv::supported(t.ty) {
            return Err(EngineError::Unsupported(format!(
                "audio model: {base}.weight is truncated or has an unsupported type"
            )));
        }
    }
    Ok(())
}

/// `Lin::apply` with the CPU's integer kernels: several times faster on quantized weights, at 8-bit activations.
pub(crate) fn apply(l: &Lin, g: &GgufFile, x: &[f32], n: usize) -> Vec<f32> {
    let LinW::Gguf(t) = &l.w else {
        return l.apply(g, x, n);
    };
    let (k, m) = (t.n_cols(), t.n_rows());
    let mut y = vec![0f32; n * m];
    ocak_cpu::gemv::gemm(t.ty, g.tensor_data(t), x, &mut y, k, m, n);
    if let Some(b) = &l.b {
        y.par_chunks_mut(m).for_each(|r| add(r, b));
    }
    y
}

pub(crate) struct Block {
    pub ln1: Norm,
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    pub ln2: Norm,
    pub up: Lin,
    pub down: Lin,
}

pub(crate) struct AudioEncoder {
    pub g: Arc<GgufFile>,
    pub d: usize,
    pub n_head: usize,
    pub eps: f32,
    pub blocks: Vec<Block>,
}

/// Tensor names of one block, in the order ln1, q, k, v, out, ln2, up, down.
pub(crate) type BlockNames = [&'static str; 8];

impl AudioEncoder {
    pub fn load(
        g: Arc<GgufFile>,
        prefix: &str,
        names: BlockNames,
        n_blocks: usize,
        d: usize,
        d_ff: usize,
        n_head: usize,
        eps: f32,
    ) -> Result<Self, EngineError> {
        if n_head == 0 || d == 0 || !d.is_multiple_of(n_head) || d / n_head > W || n_blocks > 256 {
            return Err(EngineError::Unsupported(format!(
                "audio encoder: {n_blocks} blocks of width {d} with {n_head} heads"
            )));
        }
        let blocks = (0..n_blocks)
            .map(|i| {
                let p = |j: usize| format!("{prefix}.{i}.{}", names[j]);
                Ok(Block {
                    ln1: Norm::load(&g, &p(0), d)?,
                    q: lin(&g, &p(1), d, d)?,
                    k: lin(&g, &p(2), d, d)?,
                    v: lin(&g, &p(3), d, d)?,
                    o: lin(&g, &p(4), d, d)?,
                    ln2: Norm::load(&g, &p(5), d)?,
                    up: lin(&g, &p(6), d, d_ff)?,
                    down: lin(&g, &p(7), d_ff, d)?,
                })
            })
            .collect::<Result<_, EngineError>>()?;
        Ok(Self { g, d, n_head, eps, blocks })
    }

    /// Runs all blocks over `n` rows (`hid`: `[n][d]`).
    pub fn run(&self, mut hid: Vec<f32>, n: usize) -> Vec<f32> {
        for b in &self.blocks {
            let xn = b.ln1.rows(&hid, self.eps);
            let (q, k, v) = (
                apply(&b.q, &self.g, &xn, n),
                apply(&b.k, &self.g, &xn, n),
                apply(&b.v, &self.g, &xn, n),
            );
            let o = apply(&b.o, &self.g, &attention(&q, &k, &v, n, self.d, self.n_head), n);
            add(&mut hid, &o);
            let mut up = apply(&b.up, &self.g, &b.ln2.rows(&hid, self.eps), n);
            up.par_iter_mut().for_each(|x| *x = gelu_erf(*x));
            add(&mut hid, &apply(&b.down, &self.g, &up, n));
        }
        hid
    }
}

pub(crate) fn add(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Row width of the attention kernels: keys are scored in panels of this many.
const W: usize = 64;

/// `out += sum_i ws[i] * rows[i]` for rows of `W` values.
#[inline(always)]
fn combine_impl(ws: &[f32], rows: &[f32], out: &mut [f32; W]) {
    let mut acc = *out;
    for (w, r) in ws.iter().zip(rows.chunks_exact(W)) {
        for (a, x) in acc.iter_mut().zip(r) {
            *a += w * x;
        }
    }
    *out = acc;
}

/// `x = exp((x - max) * scale)`; returns the sum. Relative error below 1e-5.
#[inline(always)]
fn exp_scaled_impl(x: &mut [f32], scale: f32) -> f32 {
    let mut m = [f32::MIN; 8];
    let mut c = x.chunks_exact(8);
    for r in &mut c {
        for (a, v) in m.iter_mut().zip(r) {
            *a = if *v > *a { *v } else { *a };
        }
    }
    let m = m.iter().chain(c.remainder()).fold(f32::MIN, |a, b| a.max(*b));
    for v in x.iter_mut() {
        let z = ((*v - m) * scale).max(-80.0);
        let n = (z * std::f32::consts::LOG2_E - 0.5) as i32 as f32;
        let r = (z - n * 0.693_359_4) + n * 2.121_944_4e-4;
        let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_55 + r * (0.041_665_795 + r * (0.008_333_36 + r * 0.001_398_2)))));
        *v = p * f32::from_bits(((n as i32 + 127) << 23) as u32);
    }
    x.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn combine_avx2(ws: &[f32], rows: &[f32], out: &mut [f32; W]) {
    use std::arch::x86_64::*;
    debug_assert!(rows.len() >= ws.len() * W);
    let mut a: [__m256; 8] = std::array::from_fn(|j| _mm256_loadu_ps(out.as_ptr().add(8 * j)));
    for (i, w) in ws.iter().enumerate() {
        let w = _mm256_set1_ps(*w);
        for (j, x) in a.iter_mut().enumerate() {
            *x = _mm256_fmadd_ps(w, _mm256_loadu_ps(rows.as_ptr().add(i * W + 8 * j)), *x);
        }
    }
    for (j, x) in a.iter().enumerate() {
        _mm256_storeu_ps(out.as_mut_ptr().add(8 * j), *x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_scaled_avx2(x: &mut [f32], scale: f32) -> f32 {
    exp_scaled_impl(x, scale)
}

pub(crate) fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn combine(avx2: bool, ws: &[f32], rows: &[f32], out: &mut [f32; W]) {
    assert!(rows.len() >= ws.len() * W);
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // Safety: checked by the caller through `has_avx2`, and the length above.
        return unsafe { combine_avx2(ws, rows, out) };
    }
    let _ = avx2;
    combine_impl(ws, rows, out)
}

pub(crate) fn exp_scaled(avx2: bool, x: &mut [f32], scale: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // Safety: as above.
        return unsafe { exp_scaled_avx2(x, scale) };
    }
    let _ = avx2;
    exp_scaled_impl(x, scale)
}

/// Bidirectional multi-head attention over `n` rows, heads of up to 64 channels.
fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, d: usize, n_head: usize) -> Vec<f32> {
    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    let avx2 = has_avx2();
    let np = n.div_ceil(W);
    let mut out = vec![0f32; n * d];
    // Per head: keys as `[panel][channel][W keys]`, values as `[row][W channels]` (zeros past the last channel).
    let packed: Vec<(Vec<f32>, Vec<f32>)> = (0..n_head)
        .into_par_iter()
        .map(|h| {
            let mut kp = vec![0f32; np * hd * W];
            let mut vp = vec![0f32; n * W];
            for s in 0..n {
                let r = s * d + h * hd..s * d + (h + 1) * hd;
                for (i, x) in k[r.clone()].iter().enumerate() {
                    kp[((s / W) * hd + i) * W + s % W] = *x;
                }
                vp[s * W..s * W + hd].copy_from_slice(&v[r]);
            }
            (kp, vp)
        })
        .collect();
    out.par_chunks_mut(d).enumerate().for_each_init(
        || vec![0f32; np * W],
        |sc, (t, row)| {
            for (h, (kp, vp)) in packed.iter().enumerate() {
                let qh = &q[t * d + h * hd..t * d + (h + 1) * hd];
                for (p, o) in sc.chunks_exact_mut(W).enumerate() {
                    let o: &mut [f32; W] = o.try_into().unwrap();
                    *o = [0.0; W];
                    combine(avx2, qh, &kp[p * hd * W..(p + 1) * hd * W], o);
                }
                let l = exp_scaled(avx2, &mut sc[..n], scale);
                let mut o = [0f32; W];
                combine(avx2, &sc[..n], vp, &mut o);
                for (x, y) in row[h * hd..(h + 1) * hd].iter_mut().zip(&o) {
                    *x = y / l;
                }
            }
        },
    );
    out
}

/// `softmax(x * scale)` in place.
pub(crate) fn softmax(x: &mut [f32], scale: f32) {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    let mut l = 0f32;
    for v in x.iter_mut() {
        *v = ((*v - m) * scale).exp();
        l += *v;
    }
    for v in x.iter_mut() {
        *v /= l;
    }
}

#[cfg(feature = "vulkan")]
pub(crate) mod vk {
    use super::*;
    use crate::vision_gemma_vk::{be, up_lin, up_vec, GemmaVkEncoder, VLin};
    use ocak_vk::{Buffer, Recorder, VkContext};

    /// The tiled matmul kernels read and write whole tiles, so buffers are padded past their last row.
    pub(crate) const PAD_ELEMS: usize = 256 * 4096;

    pub(crate) struct VNorm {
        w: Buffer,
        b: Buffer,
    }

    impl VNorm {
        pub fn new(ctx: &Arc<VkContext>, n: &Norm) -> Result<Self, EngineError> {
            Ok(Self {
                w: up_vec(ctx, &n.w)?,
                b: up_vec(ctx, &n.b)?,
            })
        }
        pub fn run(&self, rec: &mut Recorder<'_>, x: &Buffer, out: &Buffer, d: u32, n: u32, eps: f32) {
            rec.layernorm_rows(x, 0, &self.w, &self.b, out, 0, d, n, eps);
            rec.barrier();
        }
    }

    /// `out[out_off..] = l(x)` for `n` rows, plus the erf GELU when `gelu`.
    pub(crate) fn lin(rec: &mut Recorder<'_>, l: &VLin, x: &Buffer, out: &Buffer, out_off: u64, n: u32, gelu: bool) {
        match (&l.b, gelu) {
            (Some(b), true) => {
                rec.qmm(l.ty, &l.w, 0, x, 0, out, out_off, l.k, l.m, n);
                rec.barrier();
                rec.bias_act_mode(out, out_off, b, n * l.m, l.m, 2);
                rec.barrier();
            }
            _ => GemmaVkEncoder::lin(rec, l, x, 0, x, out, out_off, n),
        }
    }

    /// `gelu(u * w + b)` for `u` = `[rows][k]` and a float matrix `w` = `[m][k]`: a convolution over unfolded inputs.
    pub(crate) fn unfolded_conv(
        ctx: &Arc<VkContext>,
        w: &Buffer,
        b: &Buffer,
        u: &[f32],
        k: usize,
        m: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let rows = u.len() / k;
        let mk = |n: usize| ctx.create_device_buffer(((n + PAD_ELEMS) * 4) as u64).map_err(be);
        let (bx, by) = (mk(u.len())?, mk(rows * m)?);
        ctx.upload(&bx, 0, bytemuck::cast_slice(u)).map_err(be)?;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.qmm(ocak_vk::WType::F32, w, 0, &bx, 0, &by, 0, k as u32, m as u32, rows as u32);
        rec.barrier();
        rec.bias_act_mode(&by, 0, b, (rows * m) as u32, m as u32, 2);
        let mut y = vec![0f32; rows * m];
        rec.finish_and_read(&mut [(&by, 0, bytemuck::cast_slice_mut(&mut y))]).map_err(be)?;
        Ok(y)
    }

    struct VBlock {
        ln1: VNorm,
        qkv: VLin,
        o: VLin,
        ln2: VNorm,
        up: VLin,
        down: VLin,
    }

    pub(crate) struct AudioEncoderVk {
        ctx: Arc<VkContext>,
        d: usize,
        n_head: usize,
        eps: f32,
        blocks: Vec<VBlock>,
    }

    impl AudioEncoderVk {
        pub fn new(ctx: &Arc<VkContext>, e: &AudioEncoder) -> Result<Self, EngineError> {
            let hd = e.d / e.n_head;
            if !matches!(hd, 64 | 72 | 96) {
                return Err(EngineError::Unsupported(format!("GPU audio encoder: head width {hd}")));
            }
            let blocks = e
                .blocks
                .iter()
                .map(|b| {
                    if b.up.b.is_none() {
                        return Err(EngineError::Unsupported("GPU audio encoder: FFN without a bias".into()));
                    }
                    Ok(VBlock {
                        ln1: VNorm::new(ctx, &b.ln1)?,
                        qkv: up_lin(ctx, &e.g, &[&b.q, &b.k, &b.v], false, false)?,
                        o: up_lin(ctx, &e.g, &[&b.o], false, false)?,
                        ln2: VNorm::new(ctx, &b.ln2)?,
                        up: up_lin(ctx, &e.g, &[&b.up], false, false)?,
                        down: up_lin(ctx, &e.g, &[&b.down], false, false)?,
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok(Self {
                ctx: Arc::clone(ctx),
                d: e.d,
                n_head: e.n_head,
                eps: e.eps,
                blocks,
            })
        }

        /// Same contract as `AudioEncoder::run`.
        pub fn run(&self, hid0: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
            let (ctx, d) = (&self.ctx, self.d);
            let hd = d / self.n_head;
            let ffn = self.blocks.first().map_or(1, |b| b.up.m as usize);
            let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
            let (hid, xn, o, attn) = (mk(n * d)?, mk(n * d)?, mk(n * d)?, mk(n * d)?);
            let (qkv, up) = (mk(n * 3 * d)?, mk(n * ffn)?);
            ctx.upload(&hid, 0, bytemuck::cast_slice(hid0)).map_err(be)?;
            let (nn, dd) = (n as u32, d as u32);
            // One submit for all blocks of a 30 s window can run past the driver's job timeout on a slow GPU.
            let per_submit = if n > 512 { 2 } else { 8 };
            let mut out = vec![0f32; n * d];
            let last = self.blocks.len().div_ceil(per_submit).max(1) - 1;
            for (i, chunk) in self.blocks.chunks(per_submit).enumerate() {
                let mut rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(true);
                for b in chunk {
                    b.ln1.run(&mut rec, &hid, &xn, dd, nn, self.eps);
                    lin(&mut rec, &b.qkv, &xn, &qkv, 0, nn, false);
                    rec.attention_bidir(&qkv, &attn, nn, self.n_head as u32, hd as u32, dd, 1.0 / (hd as f32).sqrt());
                    rec.barrier();
                    lin(&mut rec, &b.o, &attn, &o, 0, nn, false);
                    rec.add(&hid, 0, &o, 0, nn * dd);
                    rec.barrier();
                    b.ln2.run(&mut rec, &hid, &xn, dd, nn, self.eps);
                    lin(&mut rec, &b.up, &xn, &up, 0, nn, true);
                    lin(&mut rec, &b.down, &up, &o, 0, nn, false);
                    rec.add(&hid, 0, &o, 0, nn * dd);
                    rec.barrier();
                }
                if i == last {
                    rec.finish_and_read(&mut [(&hid, 0, bytemuck::cast_slice_mut(&mut out))])
                        .map_err(be)?;
                } else {
                    rec.finish_and_wait().map_err(be)?;
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_matches_the_plain_formula() {
        let mut r = 7u32;
        let mut rand = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (r >> 8) as f32 / (1 << 23) as f32 - 1.0
                })
                .collect()
        };
        for (n, heads, hd) in [(1usize, 2usize, 64usize), (65, 3, 64), (130, 2, 40)] {
            let d = heads * hd;
            let (q, k, v) = (rand(n * d), rand(n * d), rand(n * d));
            let got = attention(&q, &k, &v, n, d, heads);
            for t in 0..n {
                for h in 0..heads {
                    let c = h * hd..(h + 1) * hd;
                    let mut w: Vec<f32> = (0..n)
                        .map(|s| q[t * d..][c.clone()].iter().zip(&k[s * d..][c.clone()]).map(|(a, b)| a * b).sum())
                        .collect();
                    softmax(&mut w, 1.0 / (hd as f32).sqrt());
                    for i in c {
                        let want: f32 = (0..n).map(|s| w[s] * v[s * d + i]).sum();
                        assert!((got[t * d + i] - want).abs() < 1e-4, "{n} {t} {i}: {} {want}", got[t * d + i]);
                    }
                }
            }
        }
        // Scores far apart.
        let mut x = vec![0.0, -100.0, 50.0, 49.0];
        let l = exp_scaled(has_avx2(), &mut x, 1.0);
        assert!((l - (1.0 + (-1f32).exp())).abs() < 1e-5 && x[1] < 1e-30, "{x:?}");
    }
}
