//! Audio input of MiniCPM-o 5.5 (OpenBMB's `MiniCPM-o-5_5-audio-*.gguf`): Whisper's log-mel frames and encoder, where every
//! position sees only up to the end of its own second, then a two-layer projector and the mean of every five rows: ten
//! embeddings per second. Clips longer than 30 s are encoded in independent pieces of 30 s, as the reference does.

use super::super::encoder::{add, apply, lin, AudioEncoder, Norm};
use super::super::mel::log_mel_frames;
use super::super::whisper::{f32s, Conv};
use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma::Lin;
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const EPS: f32 = 1e-5;
const RATE: usize = 16000;
/// Samples per mel frame, and per piece that is encoded on its own.
const HOP: usize = 160;
const SEGMENT: usize = 30 * RATE;
/// Encoder rows per second, the chunk of the attention.
const CHUNK: usize = 50;
/// Mel frames per encoder row.
const STRIDE: usize = 2;

pub struct MiniCpmAudio {
    g: Arc<GgufFile>,
    n_mel: usize,
    pool: usize,
    /// Rows of the position table (1500).
    n_ctx: usize,
    conv: [Conv; 2],
    pos: Vec<f32>,
    enc: AudioEncoder,
    post: Norm,
    mm: [Lin; 2],
    #[cfg(feature = "vulkan")]
    gpu: Option<Gpu>,
}

#[cfg(feature = "vulkan")]
struct Gpu {
    ctx: Arc<ocak_vk::VkContext>,
    conv: [[ocak_vk::Buffer; 2]; 2],
    enc: super::super::encoder::vk::AudioEncoderVk,
}

/// Convolution `i` over `n` rows, and the transformer blocks over `n` rows.
type ConvFn<'a> = dyn Fn(usize, &[f32], usize) -> Result<Vec<f32>, EngineError> + 'a;
type BlocksFn<'a> = dyn Fn(Vec<f32>, usize) -> Result<Vec<f32>, EngineError> + 'a;

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("MiniCPM-o audio input: {}", m.into()))
}

impl MiniCpmAudio {
    /// Whether `g` is such a file. It has Whisper's architecture name, but no decoder.
    pub fn is_file(g: &GgufFile) -> bool {
        ocak_gguf::catalog::is_audio_projector(g)
    }

    /// Width of the embeddings, which is the decoder's.
    pub fn file_width(g: &GgufFile) -> Option<usize> {
        g.tensor("audio_projector.linear2.weight").map(|t| t.n_rows())
    }

    /// Loads the encoder for the CPU.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if !Self::is_file(&g) {
            return Err(bad("not such a file"));
        }
        let num = |k: &str| {
            g.get_u64(k)
                .map(|v| v as usize)
                .filter(|v| (1..1 << 16).contains(v))
                .ok_or_else(|| bad(format!("missing or odd {k}")))
        };
        let (d, n_mel, pool) = (num("d_model")?, num("n_mel")?, num("audio_pool_step")?);
        if n_mel > 256 || pool > CHUNK {
            return Err(bad(format!("{n_mel} mel bands, pooling of {pool}")));
        }
        let names = [
            "attn_ln",
            "attn.query",
            "attn.key",
            "attn.value",
            "attn.out",
            "mlp_ln",
            "mlp.0",
            "mlp.2",
        ];
        let mut enc = AudioEncoder::load(
            Arc::clone(&g),
            "encoder.blocks",
            names,
            num("encoder_layers")?,
            d,
            num("encoder_ffn_dim")?,
            num("encoder_attention_heads")?,
            EPS,
        )?;
        enc.chunk = CHUNK;
        let n_ctx = SEGMENT / HOP / STRIDE;
        let width = Self::file_width(&g).ok_or_else(|| bad("no projector"))?;
        let hidden = g
            .tensor("audio_projector.linear1.weight")
            .map(|t| t.n_rows())
            .ok_or_else(|| bad("no projector"))?;
        Ok(Self {
            conv: [
                Conv::load(&g, "encoder.conv1", n_mel, d, 1)?,
                Conv::load(&g, "encoder.conv2", d, d, STRIDE)?,
            ],
            pos: f32s(&g, "encoder.positional_embedding", n_ctx * d)?,
            post: Norm::load(&g, "encoder.ln_post", d)?,
            mm: [
                lin(&g, "audio_projector.linear1", d, hidden)?,
                lin(&g, "audio_projector.linear2", hidden, width)?,
            ],
            n_mel,
            pool,
            n_ctx,
            enc,
            g,
            #[cfg(feature = "vulkan")]
            gpu: None,
        })
    }

    /// Moves the convolutions and the transformer to the GPU.
    #[cfg(feature = "vulkan")]
    pub fn use_gpu(&mut self) -> Result<(), EngineError> {
        use crate::vision_gemma_vk::{be, up_vec};
        let ctx = ocak_vk::VkContext::new_light().map_err(be)?;
        let conv = |c: &Conv| Ok::<_, EngineError>([up_vec(&ctx, &c.w)?, up_vec(&ctx, &c.b)?]);
        self.gpu = Some(Gpu {
            conv: [conv(&self.conv[0])?, conv(&self.conv[1])?],
            enc: super::super::encoder::vk::AudioEncoderVk::new(&ctx, &self.enc)?,
            ctx,
        });
        Ok(())
    }

    pub fn on_gpu(&self) -> bool {
        #[cfg(feature = "vulkan")]
        return self.gpu.is_some();
        #[cfg(not(feature = "vulkan"))]
        false
    }

    /// Width of the embeddings.
    pub fn width(&self) -> usize {
        self.mm[1].out_width()
    }

    /// Log-mel frames of a piece of at most 30 s: `[frames][n_mel]`. The reference pads the piece to 30 s with silence and
    /// then keeps the frames that start inside it.
    fn mel(&self, x: &[f32]) -> (Vec<f32>, usize) {
        let mut x = x.to_vec();
        let n = x.len().div_ceil(HOP);
        // Only the last frames reach into the silence.
        x.resize((x.len() + 3 * HOP).min(SEGMENT), 0.0);
        let mut frames = log_mel_frames(&x, self.n_mel);
        frames.truncate(n);
        let top = frames.iter().flatten().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        let m: Vec<f32> = frames.iter().flatten().map(|v| (v.max(top - 8.0) + 4.0) / 4.0).collect();
        let n = m.len() / self.n_mel;
        (m, n)
    }

    fn piece(&self, samples: &[f32], conv: &ConvFn, blocks: &BlocksFn, out: &mut Vec<Vec<f32>>) -> Result<(), EngineError> {
        let (mel, n) = self.mel(samples);
        let h = conv(0, &mel, n)?;
        let mut h = conv(1, &h, n)?;
        let n = n.div_ceil(STRIDE);
        debug_assert!(n <= self.n_ctx);
        add(&mut h, &self.pos);
        let h = blocks(h, n)?;
        let mut h = apply(&self.mm[0], &self.g, &self.post.rows(&h, EPS), n);
        h.par_iter_mut().for_each(|v| *v = v.max(0.0));
        let h = apply(&self.mm[1], &self.g, &h, n);
        let w = self.width();
        // Rows left over at the end are dropped.
        out.extend(h.chunks_exact(w * self.pool).map(|rows| {
            let mut m = vec![0f32; w];
            rows.chunks_exact(w).for_each(|r| add(&mut m, r));
            m.iter_mut().for_each(|v| *v /= self.pool as f32);
            m
        }));
        Ok(())
    }

    /// Encodes 16 kHz mono samples, on the GPU after `use_gpu`.
    pub fn encode(&self, samples: &[f32]) -> Result<VisionEmbeds, EngineError> {
        #[cfg(feature = "vulkan")]
        if let Some(g) = &self.gpu {
            let conv = |i: usize, x: &[f32], n: usize| {
                let (c, [w, b]) = (&self.conv[i], &g.conv[i]);
                super::super::encoder::vk::unfolded_conv(&g.ctx, w, b, &c.unfold(x, n), c.k, c.m)
            };
            return self.encode_with(samples, &conv, &|h, n| g.enc.run(&h, n));
        }
        self.encode_on_cpu(samples)
    }

    /// `encode` on the CPU, also after `use_gpu`.
    pub fn encode_on_cpu(&self, samples: &[f32]) -> Result<VisionEmbeds, EngineError> {
        self.encode_with(samples, &|i, x, n| Ok(self.conv[i].run(x, n)), &|h, n| Ok(self.enc.run(h, n)))
    }

    fn encode_with(&self, samples: &[f32], conv: &ConvFn, blocks: &BlocksFn) -> Result<VisionEmbeds, EngineError> {
        if samples.is_empty() {
            return Err(EngineError::Context("empty audio".into()));
        }
        // The least that gives one embedding.
        let least = self.pool * STRIDE * HOP;
        let mut out = Vec::new();
        for x in samples.chunks(SEGMENT) {
            if x.len() >= least {
                self.piece(x, conv, blocks, &mut out)?;
            } else if out.is_empty() {
                let mut x = x.to_vec();
                x.resize(least, 0.0);
                self.piece(&x, conv, blocks, &mut out)?;
            }
        }
        Ok(VisionEmbeds::new_audio(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file() -> Option<std::path::PathBuf> {
        let p = std::env::var_os("OCAK_TEST_MINICPMO_AUDIO")?;
        Some(p.into())
    }

    fn clip(n: usize) -> Vec<f32> {
        let mut state = 12345u32;
        (0..n)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let t = i as f32 / RATE as f32;
                let env = 0.5 + 0.5 * (t * 3.0).sin();
                env * 0.3 * ((t * 220.0 * std::f32::consts::TAU).sin() + 0.5 * (t * 1330.0 * std::f32::consts::TAU).sin())
                    + (state >> 9) as f32 / (1u32 << 23) as f32 * 0.01
            })
            .collect()
    }

    /// Largest difference between two sets of rows, relative to the size of the first.
    fn off(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut e, mut s) = (0f64, 0f64);
        for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
            e += (*x as f64 - *y as f64).powi(2);
            s += (*x as f64).powi(2);
        }
        (e / s).sqrt()
    }

    #[test]
    fn a_clip_gives_ten_embeddings_per_second() {
        let Some(p) = file() else { return };
        let m = MiniCpmAudio::load(p).unwrap();
        for (n, rows) in [
            (1, 1),
            (1599, 1),
            (1600, 1),
            (16000, 10),
            (16001, 10),
            (40000, 25),
            (SEGMENT + 10, 300),
            (SEGMENT + 16000, 310),
        ] {
            assert_eq!(m.encode(&clip(n)).unwrap().main.len(), rows, "{n} samples");
        }
        assert!(m.encode(&[]).is_err());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn the_gpu_encoder_matches_the_cpu_encoder() {
        let Some(p) = file() else { return };
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cpu = MiniCpmAudio::load(&p).unwrap();
        let mut gpu = MiniCpmAudio::load(&p).unwrap();
        gpu.use_gpu().unwrap();
        for n in [2000, 3 * RATE + 77, 33 * RATE] {
            let x = clip(n);
            let t = std::time::Instant::now();
            let a = cpu.encode(&x).unwrap();
            let (cpu_s, t) = (t.elapsed().as_secs_f64(), std::time::Instant::now());
            let b = gpu.encode(&x).unwrap();
            let e = off(&a.main, &b.main);
            eprintln!(
                "{:.1} s of audio: difference {e:.1e}, CPU {cpu_s:.2} s, GPU {:.2} s",
                n as f32 / RATE as f32,
                t.elapsed().as_secs_f64()
            );
            assert!(e < 5e-3, "{n} samples: {e}");
            assert!(
                gpu.encode_on_cpu(&x).unwrap().main == a.main,
                "{n} samples: the CPU gives something else after `use_gpu`"
            );
        }
    }

    /// Against `scripts/minicpmo_audio_reference.py`: `OCAK_TEST_MINICPMO_AUDIO_REF` is its output folder.
    #[test]
    fn embeddings_match_the_reference() {
        let (Some(p), Some(dir)) = (file(), std::env::var_os("OCAK_TEST_MINICPMO_AUDIO_REF")) else {
            return;
        };
        let read = |f: &str| -> Vec<f32> {
            let b = std::fs::read(Path::new(&dir).join(f)).unwrap();
            b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
        };
        let m = MiniCpmAudio::load(p).unwrap();
        let mut seen = 0;
        while Path::new(&dir).join(format!("{seen}.pcm")).exists() {
            let got = m.encode(&read(&format!("{seen}.pcm"))).unwrap().main;
            let want: Vec<Vec<f32>> = read(&format!("{seen}.emb")).chunks_exact(m.width()).map(<[f32]>::to_vec).collect();
            let e = off(&want, &got);
            eprintln!("clip {seen}: {} embeddings, difference {e:.1e}", got.len());
            assert!(e < 5e-3, "clip {seen}: {e}");
            seen += 1;
        }
        assert!(seen > 0);
    }

    #[test]
    fn damaged_files_are_errors() {
        let Some(p) = file() else { return };
        let whole = std::fs::read(p).unwrap();
        let tmp = std::env::temp_dir().join(format!("ocak-mcpo-audio-{}.gguf", std::process::id()));
        for cut in [100, 20_000, 200_000, whole.len() / 2, whole.len() - 100] {
            std::fs::write(&tmp, &whole[..cut]).unwrap();
            let r = std::panic::catch_unwind(|| MiniCpmAudio::load(&tmp).is_err());
            assert!(r.is_ok_and(|e| e), "cut at {cut}");
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
