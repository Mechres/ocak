//! Vulkan version of the Muse Glimmer vision encoder (`vision_muse.rs`). The patch embedding and the pixel shuffle
//! run on the CPU; the 50 transformer blocks and the adapter run on the GPU. The tokens are reordered window by
//! window first (every op but attention works token by token), so a sparse block's attention is one dispatch per
//! window over a contiguous row range.

use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma::{Lin, LinW};
use crate::vision_gemma_vk::{be, up_lin_in, up_vec, GemmaVkEncoder, VLin};
use crate::vision_muse::MuseVisionEncoder;
use ocak_vk::{Buffer, VkContext};
use std::path::Path;
use std::sync::Arc;

/// GELU (erf form) in `bias_act_mode`.
const ACT_GELU_ERF: u32 = 2;

struct VBlock {
    ln1: (Buffer, Buffer),
    ln2: (Buffer, Buffer),
    q: VLin,
    k: VLin,
    v: VLin,
    o: VLin,
    up: VLin,
    down: VLin,
}

pub struct MuseVkEncoder {
    cpu: MuseVisionEncoder,
    ctx: Arc<VkContext>,
    /// The weights live in host memory the GPU reads over the bus (VRAM was taken by the decoder).
    host: bool,
    pre_ln: (Buffer, Buffer),
    post_ln: (Buffer, Buffer),
    blocks: Vec<VBlock>,
    mm: [VLin; 3],
    zeros: Buffer,
}

impl MuseVkEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let cpu = MuseVisionEncoder::load(mmproj_path)?;
        let hd = cpu.n_embd / cpu.n_head;
        if !matches!(hd, 64 | 72 | 96) {
            return Err(EngineError::Unsupported(format!(
                "GPU encoder supports head_dim 64, 72 and 96, got {hd}"
            )));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(&cpu.g);
        // The encoder usually loads after its decoder, which may have taken nearly all VRAM: oversubscribing it makes
        // a submit fail (device lost) instead of an allocation. Keep the weights in host memory then.
        let lin_bytes = |l: &Lin| match &l.w {
            // Q4_1 is uploaded as Q5_1 (24-byte blocks for 20).
            LinW::Gguf(t) if t.ty == ocak_gguf::GgmlType::Q4_1 => (t.n_rows() * t.row_bytes()) as u64 / 20 * 24,
            LinW::Gguf(t) => (t.n_rows() * t.row_bytes()) as u64,
            LinW::Dense { w, .. } => (w.len() * 4) as u64,
        };
        let weight_bytes: u64 = cpu
            .blocks
            .iter()
            .flat_map(|b| [&b.q, &b.k, &b.v, &b.o, &b.up, &b.down])
            .chain(cpu.mm.iter())
            .map(lin_bytes)
            .sum();
        let host = match std::env::var("OCAK_MUSE_VISION_HOST").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => ctx.vram_free().is_some_and(|free| free < weight_bytes + (1 << 30)),
        };
        let up_lin =
            |ctx: &Arc<VkContext>, g: &ocak_gguf::GgufFile, parts: &[&Lin], pr: bool, pc: bool| up_lin_in(ctx, g, parts, pr, pc, host);
        let ln = |(w, b): &(Vec<f32>, Vec<f32>)| -> Result<(Buffer, Buffer), EngineError> { Ok((up_vec(&ctx, w)?, up_vec(&ctx, b)?)) };
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for b in &cpu.blocks {
            blocks.push(VBlock {
                ln1: ln(&b.ln1)?,
                ln2: ln(&b.ln2)?,
                q: up_lin(&ctx, &g, &[&b.q], false, false)?,
                k: up_lin(&ctx, &g, &[&b.k], false, false)?,
                v: up_lin(&ctx, &g, &[&b.v], false, false)?,
                o: up_lin(&ctx, &g, &[&b.o], false, false)?,
                up: up_lin(&ctx, &g, &[&b.up], true, false)?,
                down: up_lin(&ctx, &g, &[&b.down], false, true)?,
            });
        }
        if blocks.iter().any(|b| b.up.m != b.down.k) {
            return Err(EngineError::Unsupported("vision FFN widths do not line up after padding".into()));
        }
        let mm = [
            up_lin(&ctx, &g, &[&cpu.mm[0]], true, true)?,
            up_lin(&ctx, &g, &[&cpu.mm[1]], true, true)?,
            up_lin(&ctx, &g, &[&cpu.mm[2]], true, true)?,
        ];
        if mm[0].m != mm[1].k || mm[1].m != mm[2].k || mm[2].m as usize != cpu.n_out() {
            return Err(EngineError::Unsupported(
                "vision adapter widths do not line up after padding".into(),
            ));
        }
        let widest = blocks.iter().map(|b| b.up.m).chain(mm.iter().map(|l| l.m)).max().unwrap_or(1) as usize;
        let zeros = up_vec(&ctx, &vec![0f32; widest])?;
        Ok(Self {
            pre_ln: ln(&cpu.pre_ln)?,
            post_ln: ln(&cpu.post_ln)?,
            cpu,
            ctx,
            host,
            blocks,
            mm,
            zeros,
        })
    }

    pub fn cpu(&self) -> &MuseVisionEncoder {
        &self.cpu
    }

    /// Same contract as `MuseVisionEncoder::encode`.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let cpu = &self.cpu;
        let (gh, gw) = cpu.grid(chw, h, w)?;
        let n = gh * gw;
        let d = cpu.n_embd;
        let raster = cpu.embed(chw, h, w, gh, gw);
        // Window order: sparse attention covers contiguous rows.
        let windows = cpu.windows(gh, gw);
        let order: Vec<usize> = windows.concat();
        let mut ranges = Vec::with_capacity(windows.len());
        let mut base = 0u32;
        for win in &windows {
            ranges.push((base, win.len() as u32));
            base += win.len() as u32;
        }
        let mut hid0 = vec![0f32; n * d];
        for (i, &t) in order.iter().enumerate() {
            hid0[i * d..(i + 1) * d].copy_from_slice(&raster[t * d..(t + 1) * d]);
        }
        // (row, column), 1-based, per reordered token.
        let pos: Vec<u32> = order.iter().flat_map(|&t| [(t / gw + 1) as u32, (t % gw + 1) as u32]).collect();
        let out = self.run_blocks(&hid0, &pos, &ranges)?;
        let mut hid = vec![0f32; n * d];
        for (i, &t) in order.iter().enumerate() {
            hid[t * d..(t + 1) * d].copy_from_slice(&out[i * d..(i + 1) * d]);
        }
        let x = cpu.shuffle(&hid, gh, gw);
        let (oh, ow) = (gh / cpu.merge, gw / cpu.merge);
        let y = self.adapter(&x, oh * ow)?;
        let e = cpu.n_out();
        Ok(VisionEmbeds::new((oh, ow), y.chunks(e).map(|c| c.to_vec()).collect(), Vec::new()))
    }

    /// Allocator for one encode's scratch buffers (`total` bytes in all): VRAM when it has room, else host memory.
    /// Every buffer is padded past its last row (the tiled matmul kernels read whole tiles).
    fn scratch_alloc(&self, total: u64) -> impl Fn(usize) -> Result<Buffer, EngineError> + '_ {
        const PAD_ELEMS: usize = 256 * 4096;
        let in_host = self.host && self.ctx.vram_free().is_some_and(|free| free < total + (512 << 20));
        move |elems: usize| {
            let bytes = ((elems + PAD_ELEMS) * 4) as u64;
            if in_host {
                self.ctx.create_gtt_buffer(bytes).map_err(be)
            } else {
                self.ctx.create_device_buffer(bytes).map_err(be)
            }
        }
    }

    fn run_blocks(&self, hid0: &[f32], pos: &[u32], windows: &[(u32, u32)]) -> Result<Vec<f32>, EngineError> {
        let cpu = &self.cpu;
        let d = cpu.n_embd;
        let n = hid0.len() / d;
        let nh = cpu.n_head;
        let hd = d / nh;
        let eps = cpu.eps;
        let ffn = self.blocks.first().map_or(4, |b| b.up.m as usize);
        let ctx = &self.ctx;
        let mk = self.scratch_alloc((8 * n * d + 2 * n * ffn.max(d) + 2 * n) as u64 * 4);
        let hid = mk(n * d)?;
        let xn = mk(n * d)?;
        let qkv = mk(3 * n * d)?;
        let attn = mk(n * d)?;
        let o = mk(n * d)?;
        let act = mk(n * ffn)?;
        let tmp = mk(n * ffn.max(d))?;
        let pos_buf = mk(2 * n)?;
        ctx.upload(&hid, 0, bytemuck::cast_slice(hid0)).map_err(be)?;
        ctx.upload(&pos_buf, 0, bytemuck::cast_slice(pos)).map_err(be)?;
        let (nn, dd) = (n as u32, d as u32);
        let nd = (n * d) as u64;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        // No int8 activations: the last block's FFN has outliers in the thousands, and a per-32 int8 scale built
        // around one leaves the other values of its block a few levels (cosine to the f32 encoder 0.968 vs 0.993).
        rec.set_mmq(false);
        rec.layernorm_rows(&hid, 0, &self.pre_ln.0, &self.pre_ln.1, &hid, 0, dd, nn, eps);
        rec.barrier();
        let n_blocks = self.blocks.len();
        for (bi, b) in self.blocks.iter().enumerate() {
            rec.layernorm_rows(&hid, 0, &b.ln1.0, &b.ln1.1, &xn, 0, dd, nn, eps);
            rec.barrier();
            for (i, l) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
                GemmaVkEncoder::lin(&mut rec, l, &xn, 0, &tmp, &qkv, i as u64 * nd, nn);
            }
            rec.rope_vision_2d(&qkv, &pos_buf, nn, nh as u32, hd as u32, dd, 10000.0, nd as u32, true);
            rec.barrier();
            if cpu.is_global(bi) {
                rec.attention_bidir_rows(&qkv, &attn, nn, nh as u32, hd as u32, dd, scale, dd, nd as u32, 2 * nd as u32, 0);
            } else {
                for &(base, len) in windows {
                    rec.attention_bidir_rows(
                        &qkv,
                        &attn,
                        len,
                        nh as u32,
                        hd as u32,
                        dd,
                        scale,
                        dd,
                        nd as u32,
                        2 * nd as u32,
                        base,
                    );
                }
            }
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.o, &attn, 0, &tmp, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            rec.layernorm_rows(&hid, 0, &b.ln2.0, &b.ln2.1, &xn, 0, dd, nn, eps);
            rec.barrier();
            let f = b.up.m;
            rec.qmm(b.up.ty, &b.up.w, 0, &xn, 0, &act, 0, b.up.k, f, nn);
            rec.barrier();
            bias_gelu(&mut rec, &act, b.up.b.as_ref().unwrap_or(&self.zeros), n * f as usize, f);
            GemmaVkEncoder::lin(&mut rec, &b.down, &act, 0, &tmp, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            // One submit per block: 50 blocks of a 2048-patch image in one submit outlast the driver's job timeout
            // when the weights are read from host memory (device lost); a submit costs about a millisecond.
            if bi + 1 < n_blocks {
                rec.finish_and_wait().map_err(be)?;
                rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(true);
                rec.set_mmq(false);
            }
        }
        rec.layernorm_rows(&hid, 0, &self.post_ln.0, &self.post_ln.1, &xn, 0, dd, nn, eps);
        rec.barrier();
        let mut out = vec![0f32; n * d];
        rec.finish_and_read(&mut [(&xn, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(out)
    }

    /// `mm.0` -> GELU -> `mm.1` -> GELU -> `mm.2` on `n` shuffled rows.
    fn adapter(&self, x: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
        let ctx = &self.ctx;
        let widest = self.mm.iter().map(|l| l.m.max(l.k) as usize).max().unwrap_or(1);
        let mk = self.scratch_alloc((2 * n * widest) as u64 * 4);
        let a = mk(n * widest)?;
        let b = mk(n * widest)?;
        ctx.upload(&a, 0, bytemuck::cast_slice(x)).map_err(be)?;
        let nn = n as u32;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        let [m0, m1, m2] = &self.mm;
        rec.qmm(m0.ty, &m0.w, 0, &a, 0, &b, 0, m0.k, m0.m, nn);
        rec.barrier();
        bias_gelu(&mut rec, &b, m0.b.as_ref().unwrap_or(&self.zeros), n * m0.m as usize, m0.m);
        rec.qmm(m1.ty, &m1.w, 0, &b, 0, &a, 0, m1.k, m1.m, nn);
        rec.barrier();
        bias_gelu(&mut rec, &a, m1.b.as_ref().unwrap_or(&self.zeros), n * m1.m as usize, m1.m);
        rec.qmm(m2.ty, &m2.w, 0, &a, 0, &b, 0, m2.k, m2.m, nn);
        rec.barrier();
        if let Some(bias) = &m2.b {
            rec.bias_act_mode(&b, 0, bias, nn * m2.m, m2.m, 0);
            rec.barrier();
        }
        let mut out = vec![0f32; n * m2.m as usize];
        rec.finish_and_read(&mut [(&b, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(out)
    }
}

/// `y = gelu_erf(y + bias)` over `total` elements of rows `m` wide.
fn bias_gelu(rec: &mut ocak_vk::Recorder<'_>, y: &Buffer, bias: &Buffer, total: usize, m: u32) {
    rec.bias_act_mode(y, 0, bias, total as u32, m, ACT_GELU_ERF);
    rec.barrier();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cos(x: &[Vec<f32>], y: &[Vec<f32>]) -> f64 {
        let (mut dot, mut nx, mut ny) = (0f64, 0f64, 0f64);
        for (r, s) in x.iter().flatten().zip(y.iter().flatten()) {
            dot += (*r as f64) * (*s as f64);
            nx += (*r as f64).powi(2);
            ny += (*s as f64).powi(2);
        }
        dot / (nx.sqrt() * ny.sqrt())
    }

    /// The GPU encoder reproduces the CPU encoder (which matches llama.cpp) on a wide image with several attention
    /// windows. `OCAK_MUSE_MMPROJ` = the projector (skipped without it); `OCAK_MUSE_SIZES` = "448x896,..." (h x w).
    #[test]
    #[ignore = "needs the Muse Glimmer mmproj (OCAK_MUSE_MMPROJ) and a GPU"]
    fn gpu_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(path) = std::env::var("OCAK_MUSE_MMPROJ") else {
            return;
        };
        let gpu = MuseVkEncoder::load(&path).unwrap();
        let sizes: Vec<(usize, usize)> = match std::env::var("OCAK_MUSE_SIZES") {
            Ok(v) => v
                .split(',')
                .map(|s| {
                    let (h, w) = s.split_once('x').unwrap();
                    (h.parse().unwrap(), w.parse().unwrap())
                })
                .collect(),
            Err(_) => vec![(252, 952), (56, 56)],
        };
        for (h, w) in sizes {
            let mut chw = vec![0f32; 3 * h * w];
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        chw[(c * h + y) * w + x] = ((x * 7 + y * 3 + c * 50) % 255) as f32 / 127.5 - 1.0;
                    }
                }
            }
            let t0 = std::time::Instant::now();
            let a = gpu.cpu().encode(&chw, h, w).unwrap();
            let t_cpu = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            let b = gpu.encode(&chw, h, w).unwrap();
            let c = cos(&a.main, &b.main);
            eprintln!(
                "{w}x{h}: {} tokens, cosine {c:.6}, CPU {t_cpu:.2} s, GPU {:.2} s",
                b.main.len(),
                t0.elapsed().as_secs_f64()
            );
            assert_eq!(a.grid, b.grid);
            // Measured: 0.993 on the 952x252 pattern (0.99993 at 896x448). The drift sits in a few tokens whose last
            // block carries FFN outliers in the thousands, which then dominate the final LayerNorm; the other rows
            // agree to ~1e-4. Greedy answers about a busy picture diverge from the CPU encoder's after ~20 tokens,
            // as the CPU encoder's diverge from llama.cpp's (which quantizes activations to 8 bits).
            assert!(c > 0.99, "{h}x{w}: cosine {c}");
        }
    }
}
