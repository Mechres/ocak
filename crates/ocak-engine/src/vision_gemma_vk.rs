//! Vulkan version of the Gemma vision encoders (`gemma4v` and `gemma3`; the `gemma4uv` embedder has no
//! transformer and stays on the CPU). The patch embedding, the final pooling and the projection run on the CPU
//! (a few GFLOP at most); the transformer blocks run on the GPU. Numerically the same pipeline as
//! `GemmaVisionEncoder` (checked against it in the tests).

use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma::{GemmaVisionEncoder, GemmaVisionKind, Lin, LinW};
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, VkContext, WType};
use std::path::Path;
use std::sync::Arc;

/// Longest patch sequence the GPU encoder accepts (the attention streams keys, so this only bounds memory).
pub const MAX_PATCHES: usize = 16384;
/// Above this many patches each transformer block is its own GPU submit (the driver's job timeout).
const SPLIT_PATCHES: usize = 2048;
/// Elementwise kernels with a 1-D grid cover at most 65535 workgroups of 256.
pub(crate) const MAX_1D: usize = 65535 * 256;

pub(crate) fn be(e: impl ToString) -> EngineError {
    EngineError::Backend(e.to_string())
}

pub(crate) fn up_vec(ctx: &Arc<VkContext>, data: &[f32]) -> Result<Buffer, EngineError> {
    let buf = ctx.create_device_buffer((data.len().max(1) * 4) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(data)).map_err(be)?;
    Ok(buf)
}

pub(crate) struct VLin {
    pub(crate) w: Buffer,
    pub(crate) ty: WType,
    pub(crate) k: u32,
    pub(crate) m: u32,
    pub(crate) b: Option<Buffer>,
    /// (input min, input max, output min, output max)
    clamp: Option<[f32; 4]>,
}

/// Uploads the raw rows of one or more GGUF matrices stacked (same type and width). Float weights are zero-padded
/// to a multiple of 32 columns (`pad_cols`) / rows (`pad_rows`) so the batched matmul can tile them.
pub(crate) fn up_lin(ctx: &Arc<VkContext>, g: &GgufFile, parts: &[&Lin], pad_rows: bool, pad_cols: bool) -> Result<VLin, EngineError> {
    up_lin_in(ctx, g, parts, pad_rows, pad_cols, false)
}

/// `up_lin`; `host`: the weights stay in GPU-readable host memory (GTT) instead of VRAM.
pub(crate) fn up_lin_in(
    ctx: &Arc<VkContext>,
    g: &GgufFile,
    parts: &[&Lin],
    pad_rows: bool,
    pad_cols: bool,
    host: bool,
) -> Result<VLin, EngineError> {
    let infos: Vec<_> = parts
        .iter()
        .map(|l| match &l.w {
            LinW::Gguf(t) => Ok(t.clone()),
            LinW::Dense { .. } => Err(EngineError::Unsupported("gemma vision: dense weights stay on the CPU".into())),
        })
        .collect::<Result<_, _>>()?;
    // Q4_1 has no GPU kernels: it is Q5_1 with the fifth bits zero (same scale, minimum and nibble order).
    let q4_1 = infos[0].ty == ocak_gguf::GgmlType::Q4_1;
    let ty = if q4_1 {
        WType::Q5_1
    } else {
        WType::from_ggml(infos[0].ty).map_err(|e| EngineError::Unsupported(e.to_string()))?
    };
    let k = infos[0].n_cols();
    if infos.iter().any(|t| t.ty != infos[0].ty || t.n_cols() != k) {
        return Err(EngineError::Unsupported(
            "gemma vision: stacked weights differ in type or width".into(),
        ));
    }
    let m: usize = infos.iter().map(|t| t.n_rows()).sum();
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
    let mut bytes: Vec<u8> = Vec::new();
    if q4_1 {
        // 20-byte blocks (d, m, 16 nibble bytes) -> 24-byte Q5_1 blocks (d, m, qh = 0, the same nibbles).
        for t in &infos {
            let raw = &g.tensor_data(t)[..t.n_rows() * t.row_bytes()];
            bytes.reserve(raw.len() / 20 * 24);
            for blk in raw.chunks_exact(20) {
                bytes.extend_from_slice(&blk[..4]);
                bytes.extend_from_slice(&[0u8; 4]);
                bytes.extend_from_slice(&blk[4..]);
            }
        }
    } else if (k_pad, m_pad) == (k, m) {
        for t in &infos {
            bytes.extend_from_slice(&g.tensor_data(t)[..t.n_rows() * t.row_bytes()]);
        }
    } else {
        bytes.resize(k_pad * m_pad * elem, 0);
        let mut r0 = 0;
        for t in &infos {
            let raw = g.tensor_data(t);
            for r in 0..t.n_rows() {
                let dst = (r0 + r) * k_pad * elem;
                bytes[dst..dst + k * elem].copy_from_slice(&raw[r * k * elem..(r + 1) * k * elem]);
            }
            r0 += t.n_rows();
        }
    }
    let w = if host {
        ctx.create_gtt_buffer_from_slice(&bytes).map_err(be)?
    } else {
        let w = ctx.create_device_buffer(bytes.len() as u64).map_err(be)?;
        ctx.upload(&w, 0, &bytes).map_err(be)?;
        w
    };
    let b = if parts.iter().any(|l| l.b.is_some()) {
        let mut bias = Vec::with_capacity(m_pad);
        for (l, t) in parts.iter().zip(&infos) {
            match &l.b {
                Some(b) => bias.extend_from_slice(b),
                None => bias.extend(std::iter::repeat_n(0.0, t.n_rows())),
            }
        }
        bias.resize(m_pad, 0.0);
        Some(up_vec(ctx, &bias)?)
    } else {
        None
    };
    // Stacked parts share one clamp only when they agree (the fused Gemma 3 QKV has none).
    let clamp = parts[0].clamp;
    if parts.iter().any(|l| l.clamp != clamp) {
        return Err(EngineError::Unsupported(
            "gemma vision: stacked weights with different clamps".into(),
        ));
    }
    Ok(VLin {
        w,
        ty,
        k: k_pad as u32,
        m: m_pad as u32,
        b,
        clamp,
    })
}

struct VBlock {
    ln1_w: Buffer,
    ln1_b: Option<Buffer>,
    ln2_w: Buffer,
    ln2_b: Option<Buffer>,
    /// Gemma 3: fused [q | k | v] rows.
    qkv: Option<VLin>,
    /// Gemma 4: separate projections (each has its own clamps).
    qkv_sep: Option<[VLin; 3]>,
    o: VLin,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    attn_post: Option<Buffer>,
    up: VLin,
    gate: Option<VLin>,
    down: VLin,
    ffn_post: Option<Buffer>,
}

pub struct GemmaVkEncoder {
    cpu: GemmaVisionEncoder,
    ctx: Arc<VkContext>,
    blocks: Vec<VBlock>,
    ones: Buffer,
    /// Zero bias for a plain-GELU FFN whose `ffn_up` has none: uploading inside a recording would re-lock the
    /// context's exec mutex the recorder already holds, so it is made once at load.
    zeros: Buffer,
}

impl GemmaVkEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let cpu = GemmaVisionEncoder::load(mmproj_path)?;
        if cpu.kind == GemmaVisionKind::G4Unified {
            return Err(EngineError::Unsupported("the gemma4uv embedder runs on the CPU".into()));
        }
        let hd = cpu.n_embd / cpu.n_head;
        if hd != 64 && hd != 72 {
            return Err(EngineError::Unsupported(format!(
                "GPU encoder supports head_dim 64 and 72, got {hd}"
            )));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(&cpu.g);
        let opt = |v: &Option<Vec<f32>>| v.as_ref().map(|v| up_vec(&ctx, v)).transpose();
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for b in &cpu.blocks {
            let g3 = cpu.kind == GemmaVisionKind::G3;
            blocks.push(VBlock {
                ln1_w: up_vec(&ctx, &b.ln1_w)?,
                ln1_b: opt(&b.ln1_b)?,
                ln2_w: up_vec(&ctx, &b.ln2_w)?,
                ln2_b: opt(&b.ln2_b)?,
                qkv: if g3 {
                    Some(up_lin(&ctx, &g, &[&b.q, &b.k, &b.v], false, false)?)
                } else {
                    None
                },
                qkv_sep: if g3 {
                    None
                } else {
                    Some([
                        up_lin(&ctx, &g, &[&b.q], false, false)?,
                        up_lin(&ctx, &g, &[&b.k], false, false)?,
                        up_lin(&ctx, &g, &[&b.v], false, false)?,
                    ])
                },
                o: up_lin(&ctx, &g, &[&b.o], false, false)?,
                q_norm: opt(&b.q_norm)?,
                k_norm: opt(&b.k_norm)?,
                attn_post: opt(&b.attn_post)?,
                up: up_lin(&ctx, &g, &[&b.up], true, false)?,
                gate: b.gate.as_ref().map(|l| up_lin(&ctx, &g, &[l], true, false)).transpose()?,
                down: up_lin(&ctx, &g, &[&b.down], false, true)?,
                ffn_post: opt(&b.ffn_post)?,
            });
        }
        if blocks
            .iter()
            .any(|b| b.up.m != b.down.k || b.gate.as_ref().is_some_and(|gt| gt.m != b.up.m))
        {
            return Err(EngineError::Unsupported("vision FFN widths do not line up after padding".into()));
        }
        let ones = up_vec(&ctx, &vec![1.0f32; hd.max(cpu.n_embd)])?;
        let max_f = blocks.iter().map(|b| b.up.m as usize).max().unwrap_or(1);
        let zeros = up_vec(&ctx, &vec![0f32; max_f])?;
        Ok(Self {
            cpu,
            ctx,
            blocks,
            ones,
            zeros,
        })
    }

    pub fn cpu(&self) -> &GemmaVisionEncoder {
        &self.cpu
    }

    /// Same contract as `GemmaVisionEncoder::encode`.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let a = self.cpu.align();
        if h == 0 || w == 0 || !h.is_multiple_of(a) || !w.is_multiple_of(a) || chw.len() != 3 * h * w {
            return Err(EngineError::Unsupported(format!("image {w}x{h}: sides must be multiples of {a}")));
        }
        if self.cpu.kind == GemmaVisionKind::G3 && (h != self.cpu.image_size || w != self.cpu.image_size) {
            return Err(EngineError::Unsupported(format!(
                "gemma3 vision takes {0}x{0} images",
                self.cpu.image_size
            )));
        }
        let p = self.cpu.patch;
        let (ph, pw) = (h / p, w / p);
        let n = ph * pw;
        if n > MAX_PATCHES {
            return Err(EngineError::Unsupported(format!(
                "{n} patches exceed the GPU encoder limit {MAX_PATCHES}"
            )));
        }
        if self.cpu.kind != GemmaVisionKind::G3 && (ph > self.cpu.n_pos || pw > self.cpu.n_pos) {
            return Err(EngineError::Unsupported(format!("image {w}x{h} exceeds the position table")));
        }
        let hid0 = self.cpu.embed_patches(chw, h, w);
        let hid = self.run_blocks(&hid0, ph, pw)?;
        Ok(self.cpu.finish(self.cpu.post_blocks(hid), ph, pw))
    }

    /// Linear layer on the GPU with optional bias and clamps (`tmp` holds the clamped input).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lin(rec: &mut ocak_vk::Recorder<'_>, l: &VLin, x: &Buffer, x_off: u64, tmp: &Buffer, out: &Buffer, out_off: u64, n: u32) {
        let (src, soff) = match l.clamp {
            Some([lo, hi, _, _]) if lo > f32::MIN || hi < f32::MAX => {
                let total = n as usize * l.k as usize;
                let mut i = 0;
                while i < total {
                    let len = (total - i).min(MAX_1D);
                    rec.copy(x, x_off + i as u64, tmp, i as u64, len as u32);
                    i += len;
                }
                rec.barrier();
                rec.clamp(tmp, 0, total as u32, lo, hi);
                rec.barrier();
                (tmp, 0)
            }
            _ => (x, x_off),
        };
        rec.qmm(l.ty, &l.w, 0, src, soff, out, out_off, l.k, l.m, n);
        rec.barrier();
        if let Some(b) = &l.b {
            rec.bias_act(out, out_off, b, n * l.m, l.m, false);
            rec.barrier();
        }
        if let Some([_, _, lo, hi]) = l.clamp {
            if lo > f32::MIN || hi < f32::MAX {
                rec.clamp(out, out_off, n * l.m, lo, hi);
                rec.barrier();
            }
        }
    }

    fn run_blocks(&self, hid0: &[f32], ph: usize, pw: usize) -> Result<Vec<f32>, EngineError> {
        let cpu = &self.cpu;
        let n = ph * pw;
        let d = cpu.n_embd;
        let nh = cpu.n_head;
        let hd = d / nh;
        let eps = cpu.eps;
        let g4 = cpu.kind == GemmaVisionKind::G4;
        let ffn = self.blocks.first().map_or(4, |b| b.up.m as usize);
        let ctx = &self.ctx;
        // The tiled matmul kernels read whole tiles, so every buffer is padded past its last row.
        const PAD_ELEMS: usize = 256 * 4096;
        let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
        let hid = mk(n * d)?;
        let xn = mk(n * d)?;
        let qkv = mk(3 * n * d)?;
        let attn = mk(n * d)?;
        let o = mk(n * d)?;
        let gbuf = mk(n * ffn)?;
        let ubuf = mk(n * ffn)?;
        let act = mk(n * ffn)?;
        let tmp = mk(n * ffn.max(d))?;
        let pos = mk(2 * n)?;
        ctx.upload(&hid, 0, bytemuck::cast_slice(hid0)).map_err(be)?;
        let pos_data: Vec<u32> = (0..n).flat_map(|t| [(t / pw) as u32, (t % pw) as u32]).collect();
        ctx.upload(&pos, 0, bytemuck::cast_slice(&pos_data)).map_err(be)?;

        let (nn, dd) = (n as u32, d as u32);
        let nd = (n * d) as u64;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        let n_blocks = self.blocks.len();
        for (bi, b) in self.blocks.iter().enumerate() {
            // attention
            if g4 {
                rec.rms_norm_batch(&hid, 0, &b.ln1_w, 0, &xn, 0, dd, eps, nn);
            } else {
                rec.layernorm_rows(&hid, 0, &b.ln1_w, b.ln1_b.as_ref().expect("ln1 bias"), &xn, 0, dd, nn, eps);
            }
            rec.barrier();
            if let Some(sep) = &b.qkv_sep {
                for (i, l) in sep.iter().enumerate() {
                    Self::lin(&mut rec, l, &xn, 0, &tmp, &qkv, i as u64 * nd, nn);
                }
                if let Some(w) = &b.q_norm {
                    rec.rms_norm_heads_batch(&qkv, 0, w, nh as u32, hd as u32, eps, nn);
                }
                if let Some(w) = &b.k_norm {
                    rec.rms_norm_heads_batch(&qkv, nd, w, nh as u32, hd as u32, eps, nn);
                }
                rec.barrier();
                rec.rope_vision_g4(&qkv, &pos, nn, nh as u32, hd as u32, dd, 100.0, nd as u32);
                rec.rms_norm_heads_batch(&qkv, 2 * nd, &self.ones, nh as u32, hd as u32, eps, nn);
                rec.barrier();
                rec.attention_bidir_strided(&qkv, &attn, nn, nh as u32, hd as u32, dd, 1.0, dd, nd as u32, 2 * nd as u32);
            } else {
                let l = b.qkv.as_ref().expect("fused qkv");
                Self::lin(&mut rec, l, &xn, 0, &tmp, &qkv, 0, nn);
                rec.attention_bidir(&qkv, &attn, nn, nh as u32, hd as u32, dd, 1.0 / (hd as f32).sqrt());
            }
            rec.barrier();
            Self::lin(&mut rec, &b.o, &attn, 0, &tmp, &o, 0, nn);
            if let Some(w) = &b.attn_post {
                rec.rms_norm_batch(&o, 0, w, 0, &o, 0, dd, eps, nn);
                rec.barrier();
            }
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            // FFN
            if g4 {
                rec.rms_norm_batch(&hid, 0, &b.ln2_w, 0, &xn, 0, dd, eps, nn);
            } else {
                rec.layernorm_rows(&hid, 0, &b.ln2_w, b.ln2_b.as_ref().expect("ln2 bias"), &xn, 0, dd, nn, eps);
            }
            rec.barrier();
            let f = b.up.m as usize;
            if let Some(gate) = &b.gate {
                Self::lin(&mut rec, gate, &xn, 0, &tmp, &gbuf, 0, nn);
                Self::lin(&mut rec, &b.up, &xn, 0, &tmp, &ubuf, 0, nn);
                let total = n * f;
                let mut i = 0;
                while i < total {
                    let len = (total - i).min(MAX_1D);
                    rec.geglu(&gbuf, i as u64, &ubuf, i as u64, &act, i as u64, len as u32, false);
                    i += len;
                }
                rec.barrier();
            } else {
                // Plain GELU MLP (Gemma 3, no clamps): the bias and the activation in one pass.
                rec.qmm(b.up.ty, &b.up.w, 0, &xn, 0, &act, 0, b.up.k, b.up.m, nn);
                rec.barrier();
                let bias = b.up.b.as_ref().unwrap_or(&self.zeros);
                rec.bias_act(&act, 0, bias, (n * f) as u32, f as u32, true);
                rec.barrier();
            }
            Self::lin(&mut rec, &b.down, &act, 0, &tmp, &o, 0, nn);
            if let Some(w) = &b.ffn_post {
                rec.rms_norm_batch(&o, 0, w, 0, &o, 0, dd, eps, nn);
                rec.barrier();
            }
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            // Attention cost grows with the square of the patch count: big images submit block by block.
            if n > SPLIT_PATCHES && bi + 1 < n_blocks {
                rec.finish_and_wait().map_err(be)?;
                rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(true);
            }
        }
        let mut out = vec![0f32; n * d];
        rec.finish_and_read(&mut [(&hid, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(out)
    }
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

    /// The GPU encoder reproduces the CPU encoder (which matches llama.cpp) on a structured image, for every Gemma
    /// projector found in `~/models/gemma-mmproj`.
    #[test]
    fn gpu_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let home = std::env::var("HOME").unwrap_or_default();
        for (rel, sizes) in [
            (
                "models/gemma-mmproj/mmproj-gemma-4-E4B-F16.gguf",
                vec![(96usize, 144usize), (336, 288)],
            ),
            // 26B-A4B / 31B: the same ViT with 72-wide heads, 27 blocks.
            ("models/gemma-mmproj/mmproj-gemma-4-26B-A4B-F16.gguf", vec![(144usize, 96usize)]),
            ("models/gemma-mmproj/mmproj-gemma-3-4b-F16.gguf", vec![(896, 896)]),
        ] {
            let p = std::path::PathBuf::from(&home).join(rel);
            if !p.exists() {
                continue;
            }
            let gpu = match GemmaVkEncoder::load(&p) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("no Vulkan encoder ({e}); skipping");
                    return;
                }
            };
            for (h, w) in sizes {
                let mut chw = vec![0f32; 3 * h * w];
                for c in 0..3 {
                    for y in 0..h {
                        for x in 0..w {
                            chw[(c * h + y) * w + x] = ((x * 7 + y * 3 + c * 50) % 255) as f32 / 255.0;
                        }
                    }
                }
                let a = gpu.cpu().encode(&chw, h, w).unwrap();
                let t0 = std::time::Instant::now();
                let b = gpu.encode(&chw, h, w).unwrap();
                let c = cos(&a.main, &b.main);
                eprintln!(
                    "{rel} {w}x{h}: {} tokens, cosine {c:.6}, GPU {:.2} s",
                    b.main.len(),
                    t0.elapsed().as_secs_f64()
                );
                assert_eq!(a.grid, b.grid);
                assert!(c > 0.9995, "{rel} {h}x{w}: cosine {c}");
            }
        }
    }
}
