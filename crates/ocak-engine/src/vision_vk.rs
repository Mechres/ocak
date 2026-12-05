//! Vulkan version of the Qwen3-VL vision encoder: the patch embedding stays on the CPU (a 0.6 GFLOP
//! matmul), the 24 transformer blocks, the DeepStack taps and the patch merger run on the GPU.
//! Numerically the same pipeline as `Qwen3VlEncoder` (checked against it in the tests).

use crate::exec::EngineError;
use crate::vision::{Qwen3VlEncoder, VisionEmbeds};
use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{Buffer, VkContext, WType};
use std::path::Path;
use std::sync::Arc;

/// Longest patch sequence the GPU encoder accepts (the attention streams keys, so this only bounds memory).
pub const MAX_PATCHES: usize = 16384;
/// Above this many patches each transformer block is its own GPU submit.
const SPLIT_PATCHES: usize = 2048;

fn be(e: impl ToString) -> EngineError {
    EngineError::Backend(e.to_string())
}

struct GLin {
    w: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    b: Buffer,
}

struct GBlock {
    ln1_w: Buffer,
    ln1_b: Buffer,
    ln2_w: Buffer,
    ln2_b: Buffer,
    qkv: GLin,
    out: GLin,
    up: GLin,
    down: GLin,
}

struct GDeep {
    block: usize,
    norm_w: Buffer,
    norm_b: Buffer,
    fc1: GLin,
    fc2: GLin,
}

pub struct Qwen3VlVkEncoder {
    cpu: Qwen3VlEncoder,
    ctx: Arc<VkContext>,
    blocks: Vec<GBlock>,
    deep: Vec<GDeep>,
    post_w: Buffer,
    post_b: Buffer,
    mm0: GLin,
    mm2: GLin,
}

fn up_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Buffer, EngineError> {
    let ti = g
        .tensor(name)
        .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {name}")))?;
    let data = g.tensor_to_f32(ti);
    let buf = ctx.create_device_buffer((data.len().max(1) * 4) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(&data)).map_err(be)?;
    Ok(buf)
}

/// Uploads a linear layer. Float weights whose input width is not a multiple of 32 (the 8B FFN is 4304 wide) cannot use
/// the batched matmul and would fall back to one matrix-vector dispatch per token (tens of thousands of dispatches in
/// one command buffer, which hangs the GPU for large images), so they are zero-padded: `pad_cols` pads every row to the
/// next multiple of 32 (the producer of the input must write the same padded width), `pad_rows` appends zero rows (and
/// zero bias entries) so a layer feeding a column-padded one produces the padded width.
fn up_lin(ctx: &Arc<VkContext>, g: &GgufFile, base: &str, pad_rows: bool, pad_cols: bool) -> Result<GLin, EngineError> {
    let ti: &TensorInfo = g
        .tensor(&format!("{base}.weight"))
        .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {base}.weight")))?;
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let (k, m) = (ti.n_cols(), ti.n_rows());
    let elem = match ty {
        WType::F32 => 4,
        WType::F16 | WType::BF16 => 2,
        _ => 0,
    };
    let (k_pad, m_pad) = if elem > 0 {
        (
            if pad_cols { k.next_multiple_of(32) } else { k },
            if pad_rows { m.next_multiple_of(32) } else { m },
        )
    } else {
        (k, m)
    };
    let mut bias = g.tensor_to_f32(
        g.tensor(&format!("{base}.bias"))
            .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {base}.bias")))?,
    );
    bias.resize(m_pad, 0.0);
    let padded;
    let bytes: &[u8] = if (k_pad, m_pad) == (k, m) {
        raw
    } else {
        if raw.len() < m * k * elem {
            return Err(EngineError::Unsupported(format!("qwen3vl vision: {base}.weight is truncated")));
        }
        let mut v = vec![0u8; k_pad * m_pad * elem];
        for r in 0..m {
            v[r * k_pad * elem..r * k_pad * elem + k * elem].copy_from_slice(&raw[r * k * elem..(r + 1) * k * elem]);
        }
        padded = v;
        &padded
    };
    let w = ctx.create_device_buffer(bytes.len() as u64).map_err(be)?;
    ctx.upload(&w, 0, bytes).map_err(be)?;
    let bb = ctx.create_device_buffer((bias.len().max(1) * 4) as u64).map_err(be)?;
    ctx.upload(&bb, 0, bytemuck::cast_slice(&bias)).map_err(be)?;
    Ok(GLin {
        w,
        ty,
        k: k_pad as u32,
        m: m_pad as u32,
        b: bb,
    })
}

impl Qwen3VlVkEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let cpu = Qwen3VlEncoder::load(mmproj_path)?;
        let (d, n_head, _) = cpu.dims();
        let hd = d / n_head;
        if hd != 64 && hd != 72 {
            // The attention kernel is built for these widths (2B/4B and 8B/32B); the caller falls back to the CPU encoder.
            return Err(EngineError::Unsupported(format!(
                "GPU encoder supports head_dim 64 and 72, got {hd}"
            )));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(cpu.gguf());
        let mut blocks = Vec::new();
        for i in 0..cpu.n_blocks() {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            blocks.push(GBlock {
                ln1_w: up_f32(&ctx, &g, &p("ln1.weight"))?,
                ln1_b: up_f32(&ctx, &g, &p("ln1.bias"))?,
                ln2_w: up_f32(&ctx, &g, &p("ln2.weight"))?,
                ln2_b: up_f32(&ctx, &g, &p("ln2.bias"))?,
                qkv: up_lin(&ctx, &g, &p("attn_qkv"), false, false)?,
                out: up_lin(&ctx, &g, &p("attn_out"), false, false)?,
                up: up_lin(&ctx, &g, &p("ffn_up"), true, false)?,
                down: up_lin(&ctx, &g, &p("ffn_down"), false, true)?,
            });
        }
        if blocks.iter().any(|b| b.up.m != b.down.k) {
            return Err(EngineError::Unsupported("vision FFN widths do not line up after padding".into()));
        }
        let mut deep = Vec::new();
        for block in cpu.tap_blocks() {
            let p = format!("v.deepstack.{block}");
            deep.push(GDeep {
                block,
                norm_w: up_f32(&ctx, &g, &format!("{p}.norm.weight"))?,
                norm_b: up_f32(&ctx, &g, &format!("{p}.norm.bias"))?,
                fc1: up_lin(&ctx, &g, &format!("{p}.fc1"), false, false)?,
                fc2: up_lin(&ctx, &g, &format!("{p}.fc2"), false, false)?,
            });
        }
        Ok(Self {
            post_w: up_f32(&ctx, &g, "v.post_ln.weight")?,
            post_b: up_f32(&ctx, &g, "v.post_ln.bias")?,
            mm0: up_lin(&ctx, &g, "mm.0", false, false)?,
            mm2: up_lin(&ctx, &g, "mm.2", false, false)?,
            blocks,
            deep,
            cpu,
            ctx,
        })
    }

    pub fn n_deepstack(&self) -> usize {
        self.deep.len()
    }

    pub fn n_out(&self) -> usize {
        self.cpu.n_out()
    }

    /// Same contract as `Qwen3VlEncoder::encode`; `Unsupported` when the image has more than `MAX_PATCHES` patches.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let p = self.cpu.embed_patches(chw, h, w)?;
        let n = p.ph * p.pw;
        if n > MAX_PATCHES {
            return Err(EngineError::Unsupported(format!(
                "{n} patches exceed the GPU encoder limit {MAX_PATCHES}"
            )));
        }
        let (d, n_head, eps) = self.cpu.dims();
        let hd = d / n_head;
        let nm = n / 4;
        let ffn = self.blocks[0].up.m as usize;
        let d_out = self.cpu.n_out();
        let ctx = &self.ctx;
        // The tiled matmul kernels read whole tiles, so every buffer is padded past its last row.
        const PAD_ELEMS: usize = 256 * 4096;
        let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);

        let hid = mk(n * d)?;
        let xn = mk(n * d)?;
        let qkv = mk(n * 3 * d)?;
        let attn = mk(n * d)?;
        let o = mk(n * d)?;
        let up = mk(n * ffn)?;
        let merged = mk(nm * 4 * d)?;
        let fbuf_w = self
            .deep
            .iter()
            .map(|x| x.fc1.m as usize)
            .chain([self.mm0.m as usize, 4])
            .max()
            .unwrap_or(4);
        let fbuf = mk(nm * fbuf_w)?;
        let pos = mk(2 * n)?;
        let taps: Vec<Buffer> = self.deep.iter().map(|_| mk(nm * d_out)).collect::<Result<_, _>>()?;
        let main = mk(nm * d_out)?;
        ctx.upload(&hid, 0, bytemuck::cast_slice(&p.hid)).map_err(be)?;
        let pos_data: Vec<u32> = p.order.iter().flat_map(|&(r, c)| [r as u32, c as u32]).collect();
        ctx.upload(&pos, 0, bytemuck::cast_slice(&pos_data)).map_err(be)?;

        let (nn, dd) = (n as u32, d as u32);
        let mut rec = ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);
        // Diagnostic: OCAK_ENC_BLOCKS=k returns the hidden state after k blocks instead of the embeddings.
        let stop_after: Option<usize> = std::env::var("OCAK_ENC_BLOCKS").ok().and_then(|v| v.parse().ok());
        let n_blocks = self.blocks.len();
        for (bi, b) in self.blocks.iter().enumerate() {
            rec.layernorm_rows(&hid, 0, &b.ln1_w, &b.ln1_b, &xn, 0, dd, nn, eps);
            rec.barrier();
            rec.qmm(b.qkv.ty, &b.qkv.w, 0, &xn, 0, &qkv, 0, b.qkv.k, b.qkv.m, nn);
            rec.barrier();
            rec.bias_act(&qkv, 0, &b.qkv.b, nn * 3 * dd, 3 * dd, false);
            rec.barrier();
            rec.rope_vision(&qkv, &pos, nn, n_head as u32, hd as u32, dd, 10000.0);
            rec.barrier();
            rec.attention_bidir(&qkv, &attn, nn, n_head as u32, hd as u32, dd, 1.0 / (hd as f32).sqrt());
            rec.barrier();
            rec.qmm(b.out.ty, &b.out.w, 0, &attn, 0, &o, 0, b.out.k, b.out.m, nn);
            rec.barrier();
            rec.bias_act(&o, 0, &b.out.b, nn * dd, dd, false);
            rec.barrier();
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            rec.layernorm_rows(&hid, 0, &b.ln2_w, &b.ln2_b, &xn, 0, dd, nn, eps);
            rec.barrier();
            rec.qmm(b.up.ty, &b.up.w, 0, &xn, 0, &up, 0, b.up.k, b.up.m, nn);
            rec.barrier();
            rec.bias_act(&up, 0, &b.up.b, nn * b.up.m, b.up.m, true);
            rec.barrier();
            rec.qmm(b.down.ty, &b.down.w, 0, &up, 0, &o, 0, b.down.k, b.down.m, nn);
            rec.barrier();
            rec.bias_act(&o, 0, &b.down.b, nn * dd, dd, false);
            rec.barrier();
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            // Attention cost grows with the square of the patch count; one submit for all blocks of a big image runs past
            // the driver's job timeout and the GPU is reset mid-flight, so large images submit block by block.
            if n > SPLIT_PATCHES && bi + 1 < n_blocks {
                rec.finish_and_wait().map_err(be)?;
                rec = ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.set_defer_barriers(true);
            }
            if stop_after == Some(bi + 1) {
                let mut flat = vec![0f32; n * d];
                rec.finish_and_read(&mut [(&hid, 0, bytemuck::cast_slice_mut(&mut flat))])
                    .map_err(be)?;
                return Ok(VisionEmbeds::new(
                    (p.ph, p.pw),
                    flat.chunks(d).map(|c| c.to_vec()).collect(),
                    Vec::new(),
                ));
            }
            if let Some(ti) = self.deep.iter().position(|x| x.block == bi) {
                // Four consecutive tokens (one 2x2 group) form one 4d-wide row of `hid`.
                let ds = &self.deep[ti];
                rec.layernorm_rows(&hid, 0, &ds.norm_w, &ds.norm_b, &merged, 0, 4 * dd, nm as u32, eps);
                rec.barrier();
                rec.qmm(ds.fc1.ty, &ds.fc1.w, 0, &merged, 0, &fbuf, 0, ds.fc1.k, ds.fc1.m, nm as u32);
                rec.barrier();
                rec.bias_act(&fbuf, 0, &ds.fc1.b, nm as u32 * ds.fc1.m, ds.fc1.m, true);
                rec.barrier();
                rec.qmm(ds.fc2.ty, &ds.fc2.w, 0, &fbuf, 0, &taps[ti], 0, ds.fc2.k, ds.fc2.m, nm as u32);
                rec.barrier();
                rec.bias_act(&taps[ti], 0, &ds.fc2.b, (nm * d_out) as u32, d_out as u32, false);
                rec.barrier();
            }
        }
        rec.layernorm_rows(&hid, 0, &self.post_w, &self.post_b, &xn, 0, dd, nn, eps);
        rec.barrier();
        rec.qmm(self.mm0.ty, &self.mm0.w, 0, &xn, 0, &fbuf, 0, self.mm0.k, self.mm0.m, nm as u32);
        rec.barrier();
        rec.bias_act(&fbuf, 0, &self.mm0.b, nm as u32 * self.mm0.m, self.mm0.m, true);
        rec.barrier();
        rec.qmm(self.mm2.ty, &self.mm2.w, 0, &fbuf, 0, &main, 0, self.mm2.k, self.mm2.m, nm as u32);
        rec.barrier();
        rec.bias_act(&main, 0, &self.mm2.b, (nm * d_out) as u32, d_out as u32, false);
        rec.barrier();

        let mut main_out = vec![0f32; nm * d_out];
        let mut tap_out: Vec<Vec<f32>> = self.deep.iter().map(|_| vec![0f32; nm * d_out]).collect();
        {
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(1 + taps.len());
            reads.push((&main, 0, bytemuck::cast_slice_mut(&mut main_out)));
            for (t, out) in taps.iter().zip(tap_out.iter_mut()) {
                reads.push((t, 0, bytemuck::cast_slice_mut(out)));
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
        }
        let rows = |flat: Vec<f32>| -> Vec<Vec<f32>> { flat.chunks(d_out).map(|c| c.to_vec()).collect() };
        Ok(VisionEmbeds::new(
            (p.ph / 2, p.pw / 2),
            rows(main_out),
            tap_out.into_iter().map(rows).collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU encoder reproduces the CPU encoder (which matches llama.cpp) on a structured image.
    #[test]
    fn gpu_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let home = std::env::var("HOME").unwrap_or_default();
        // 2B/4B have 64-wide vision heads, 8B has 72-wide heads and a 4304-wide FFN.
        for rel in [
            "models/qwen3-vl-2b/mmproj-Qwen3VL-2B-Instruct-F16.gguf",
            "models/qwen3-vl-8b/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        ] {
            let p = std::path::PathBuf::from(&home).join(rel);
            if p.exists() {
                check_gpu_matches_cpu(&p);
            }
        }
    }

    fn check_gpu_matches_cpu(p: &std::path::Path) {
        let cpu = Qwen3VlEncoder::load(p).unwrap();
        let gpu = Qwen3VlVkEncoder::load(p).unwrap();
        let cos = |x: &[Vec<f32>], y: &[Vec<f32>]| -> f64 {
            let (mut dot, mut nx, mut ny) = (0f64, 0f64, 0f64);
            for (r, s) in x.iter().flatten().zip(y.iter().flatten()) {
                dot += (*r as f64) * (*s as f64);
                nx += (*r as f64).powi(2);
                ny += (*s as f64).powi(2);
            }
            dot / (nx.sqrt() * ny.sqrt())
        };
        // 96x160 is below one 16-query attention tile row count; 320x256 runs several key tiles and a ragged last one.
        for (h, w) in [(96usize, 160usize), (320usize, 256usize)] {
            let mut chw = vec![0f32; 3 * h * w];
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        chw[(c * h + y) * w + x] = ((x * 7 + y * 3 + c * 50) % 255) as f32 / 127.5 - 1.0;
                    }
                }
            }
            let a = cpu.encode(&chw, h, w).unwrap();
            let b = gpu.encode(&chw, h, w).unwrap();
            assert_eq!(a.grid, b.grid);
            assert!(cos(&a.main, &b.main) > 0.9995, "{p:?} {h}x{w} main {}", cos(&a.main, &b.main));
            for (i, (x, y)) in a.deepstack.iter().zip(&b.deepstack).enumerate() {
                assert!(cos(x, y) > 0.9995, "{p:?} {h}x{w} deepstack {i}: {}", cos(x, y));
            }
        }
    }
}
