//! Vulkan version of the Gemma 4 audio conformer (`gemma4a`, E2B / E4B). The log-mel front end, the two subsampling
//! convolutions and the output projections run on the CPU (well under a GFLOP per 30 s segment); the conformer blocks run
//! on the GPU. Numerically the same pipeline as `GemmaAudioEncoder` (checked against it in the tests).

use crate::audio::gemma::{rel_pos_table, GemmaAudioEncoder, GemmaAudioKind, EPS, MAX_PAST, SEGMENT_SAMPLES, SOFTCAP};
use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma_vk::{be, up_lin, up_vec, GemmaVkEncoder, VLin};
use ocak_vk::{Buffer, VkContext};
use std::path::Path;
use std::sync::Arc;

struct AVBlock {
    ffn_norm: Buffer,
    ffn_up: VLin,
    ffn_down: VLin,
    ffn_post: Buffer,
    attn_pre: Buffer,
    q: VLin,
    k: VLin,
    v: VLin,
    o: VLin,
    per_dim_scale: Buffer,
    /// `[MAX_PAST + 1][d]`: the relative-position table through `k_rel` (weights only, computed at load).
    rel: Buffer,
    attn_post: Buffer,
    conv_pre: Buffer,
    pw1: VLin,
    dw: Buffer,
    taps: u32,
    conv_post: Buffer,
    pw2: VLin,
    ffn_norm1: Buffer,
    ffn_up1: VLin,
    ffn_down1: VLin,
    ffn_post1: Buffer,
    out_norm: Buffer,
}

pub struct GemmaAudioVk {
    cpu: GemmaAudioEncoder,
    ctx: Arc<VkContext>,
    blocks: Vec<AVBlock>,
}

impl GemmaAudioVk {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        Self::from_cpu(GemmaAudioEncoder::load(mmproj_path)?)
    }

    pub fn from_cpu(cpu: GemmaAudioEncoder) -> Result<Self, EngineError> {
        if cpu.kind != GemmaAudioKind::Conformer {
            return Err(EngineError::Unsupported("the gemma4ua embedder runs on the CPU".into()));
        }
        let hd = cpu.n_embd / cpu.n_head;
        if hd > 128 {
            return Err(EngineError::Unsupported(format!("GPU audio encoder: head width {hd} > 128")));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(&cpu.g);
        let rel = rel_pos_table(cpu.n_embd);
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for b in &cpu.blocks {
            let lin = |l| up_lin(&ctx, &g, &[l], false, false);
            let rel_p = b.k_rel.apply(&g, &rel, MAX_PAST + 1);
            blocks.push(AVBlock {
                ffn_norm: up_vec(&ctx, &b.ffn_norm)?,
                ffn_up: lin(&b.ffn_up)?,
                ffn_down: lin(&b.ffn_down)?,
                ffn_post: up_vec(&ctx, &b.ffn_post)?,
                attn_pre: up_vec(&ctx, &b.attn_pre)?,
                q: lin(&b.q)?,
                k: lin(&b.k)?,
                v: lin(&b.v)?,
                o: lin(&b.o)?,
                per_dim_scale: up_vec(&ctx, &b.per_dim_scale)?,
                rel: up_vec(&ctx, &rel_p)?,
                attn_post: up_vec(&ctx, &b.attn_post)?,
                conv_pre: up_vec(&ctx, &b.conv_pre)?,
                pw1: lin(&b.pw1)?,
                dw: up_vec(&ctx, &b.dw)?,
                taps: b.dw_taps as u32,
                conv_post: up_vec(&ctx, &b.conv_post)?,
                pw2: lin(&b.pw2)?,
                ffn_norm1: up_vec(&ctx, &b.ffn_norm1)?,
                ffn_up1: lin(&b.ffn_up1)?,
                ffn_down1: lin(&b.ffn_down1)?,
                ffn_post1: up_vec(&ctx, &b.ffn_post1)?,
                out_norm: up_vec(&ctx, &b.out_norm)?,
            });
        }
        if blocks
            .iter()
            .any(|b| b.pw1.m as usize != 2 * cpu.n_embd || b.ffn_up.m != b.ffn_up1.m)
        {
            return Err(EngineError::Unsupported("gemma4a: unexpected conv / FFN widths".into()));
        }
        Ok(Self { cpu, ctx, blocks })
    }

    pub fn cpu(&self) -> &GemmaAudioEncoder {
        &self.cpu
    }

    /// Same contract as `GemmaAudioEncoder::encode`.
    pub fn encode(&self, samples: &[f32]) -> Result<VisionEmbeds, EngineError> {
        if samples.is_empty() {
            return Err(EngineError::Context("empty audio".into()));
        }
        let mut rows = Vec::new();
        for seg in samples.chunks(SEGMENT_SAMPLES) {
            let (mel, frames) = self.cpu.log_mel(seg);
            let (hid, n) = self.cpu.subsample(&mel, frames);
            let hid = self.run_blocks(&hid, n)?;
            rows.extend(self.cpu.finish(hid, n));
        }
        let m = self.cpu.n_out();
        Ok(VisionEmbeds::new_audio(rows.chunks_exact(m).map(|r| r.to_vec()).collect()))
    }

    fn run_blocks(&self, hid0: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
        let d = self.cpu.n_embd;
        let hd = d / self.cpu.n_head;
        let ffn = self.blocks.first().map_or(4, |b| b.ffn_up.m as usize);
        let ctx = &self.ctx;
        // The tiled matmul kernels read whole tiles, so every buffer is padded past its last row.
        const PAD_ELEMS: usize = 256 * 4096;
        let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
        let hid = mk(n * d)?;
        let xn = mk(n * d)?;
        let (q, k, v) = (mk(n * d)?, mk(n * d)?, mk(n * d)?);
        let attn = mk(n * d)?;
        let o = mk(n * d)?;
        let up = mk(n * ffn)?;
        let gl = mk(n * 2 * d)?;
        let cv = mk(n * d)?;
        let tmp = mk(n * ffn.max(2 * d))?;
        ctx.upload(&hid, 0, bytemuck::cast_slice(hid0)).map_err(be)?;
        let (nn, dd) = (n as u32, d as u32);
        let q_scale = (1.0 / (hd as f32).sqrt()) / std::f32::consts::LN_2;
        let k_scale = (1.0 + 1f32.exp()).ln() / std::f32::consts::LN_2;
        let lin = GemmaVkEncoder::lin;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        // Half-step FFN: hid += 0.5 * post(down(silu(up(norm(hid))))).
        let half_ffn = |rec: &mut ocak_vk::Recorder<'_>, norm: &Buffer, upl: &VLin, down: &VLin, post: &Buffer| {
            rec.rms_norm_batch(&hid, 0, norm, 0, &xn, 0, dd, EPS, nn);
            rec.barrier();
            lin(rec, upl, &xn, 0, &tmp, &up, 0, nn);
            rec.mul_cols_act(&up, 0, None, nn * upl.m, upl.m, 1.0, true);
            rec.barrier();
            lin(rec, down, &up, 0, &tmp, &o, 0, nn);
            rec.rms_norm_batch(&o, 0, post, 0, &o, 0, dd, EPS, nn);
            rec.barrier();
            rec.scale(&o, 0, nn * dd, 0.5);
            rec.barrier();
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
        };
        for b in &self.blocks {
            half_ffn(&mut rec, &b.ffn_norm, &b.ffn_up, &b.ffn_down, &b.ffn_post);
            // Chunked local self-attention with relative positions.
            rec.rms_norm_batch(&hid, 0, &b.attn_pre, 0, &xn, 0, dd, EPS, nn);
            rec.barrier();
            lin(&mut rec, &b.q, &xn, 0, &tmp, &q, 0, nn);
            lin(&mut rec, &b.k, &xn, 0, &tmp, &k, 0, nn);
            lin(&mut rec, &b.v, &xn, 0, &tmp, &v, 0, nn);
            rec.mul_cols_act(&q, 0, Some(&b.per_dim_scale), nn * dd, hd as u32, q_scale, false);
            rec.scale(&k, 0, nn * dd, k_scale);
            rec.barrier();
            rec.audio_local_attn(&q, &k, &v, &b.rel, &attn, nn, dd, hd as u32, MAX_PAST as u32, SOFTCAP);
            rec.barrier();
            lin(&mut rec, &b.o, &attn, 0, &tmp, &o, 0, nn);
            rec.rms_norm_batch(&o, 0, &b.attn_post, 0, &o, 0, dd, EPS, nn);
            rec.barrier();
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            // Convolution module.
            rec.rms_norm_batch(&hid, 0, &b.conv_pre, 0, &xn, 0, dd, EPS, nn);
            rec.barrier();
            lin(&mut rec, &b.pw1, &xn, 0, &tmp, &gl, 0, nn);
            rec.glu_dwconv(&gl, &b.dw, &cv, nn, dd, b.taps);
            rec.barrier();
            rec.rms_norm_batch(&cv, 0, &b.conv_post, 0, &cv, 0, dd, EPS, nn);
            rec.barrier();
            rec.mul_cols_act(&cv, 0, None, nn * dd, dd, 1.0, true);
            rec.barrier();
            lin(&mut rec, &b.pw2, &cv, 0, &tmp, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            half_ffn(&mut rec, &b.ffn_norm1, &b.ffn_up1, &b.ffn_down1, &b.ffn_post1);
            rec.rms_norm_batch(&hid, 0, &b.out_norm, 0, &hid, 0, dd, EPS, nn);
            rec.barrier();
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

    /// The GPU conformer reproduces the CPU one (which matches llama.cpp) on speech-like noise, including a clip
    /// past the 30 s segment boundary, for the E2B / E4B projectors in `~/models/gemma-mmproj`.
    #[test]
    fn gpu_audio_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let home = std::env::var("HOME").unwrap_or_default();
        for rel in [
            "models/gemma-mmproj/mmproj-gemma-4-E4B-F16.gguf",
            "models/gemma-mmproj/mmproj-gemma-4-E2B-F16.gguf",
        ] {
            let p = std::path::PathBuf::from(&home).join(rel);
            if !p.exists() {
                continue;
            }
            let gpu = match GemmaAudioVk::load(&p) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("no Vulkan audio encoder ({e}); skipping");
                    return;
                }
            };
            for secs in [3usize, 33] {
                // Amplitude-modulated tones plus a little deterministic noise.
                let mut state = 12345u32;
                let pcm: Vec<f32> = (0..secs * 16000)
                    .map(|i| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let t = i as f32 / 16000.0;
                        let env = 0.5 + 0.5 * (t * 3.0).sin();
                        env * 0.3 * ((t * 220.0 * std::f32::consts::TAU).sin() + 0.5 * (t * 1330.0 * std::f32::consts::TAU).sin())
                            + (state >> 9) as f32 / (1u32 << 23) as f32 * 0.01
                    })
                    .collect();
                let t0 = std::time::Instant::now();
                let a = gpu.cpu().encode(&pcm).unwrap();
                let cpu_s = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                let b = gpu.encode(&pcm).unwrap();
                let gpu_s = t1.elapsed().as_secs_f64();
                assert_eq!(a.main.len(), b.main.len());
                let mut worst = 1f64;
                for (x, y) in a.main.iter().zip(&b.main) {
                    let (mut d, mut nx, mut ny) = (0f64, 0f64, 0f64);
                    for (r, s) in x.iter().zip(y) {
                        d += (*r as f64) * (*s as f64);
                        nx += (*r as f64).powi(2);
                        ny += (*s as f64).powi(2);
                    }
                    worst = worst.min(d / (nx.sqrt() * ny.sqrt()));
                }
                eprintln!(
                    "{rel} {secs} s: {} tokens, worst token cosine {worst:.6}, CPU {cpu_s:.2} s, GPU {gpu_s:.2} s",
                    b.main.len()
                );
                assert!(worst > 0.999, "{rel} {secs} s: worst token cosine {worst}");
            }
        }
    }
}
