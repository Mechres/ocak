//! Qwen3-ASR (`qwen3a` mmproj and a `qwen3vl` decoder): Whisper's log-mel frames, three strided 3x3 convolutions, positions
//! per chunk, a pre-LN transformer encoder and a two-layer projector. The projected rows go into `NativeEngine` as
//! embeddings, and the decoder writes the transcript.

use super::decode::{decode_audio_mono_16k_hinted, parse_wav_mono_16k};
use super::mel::compute_qwen3a_mel_windows;
use crate::audio::encoder::{add, lin, AudioEncoder, Norm};
use crate::engine::{BackendKind, EngineOptions, NativeEngine};
use crate::exec::EngineError;
use crate::nn::gelu_erf;
use crate::vision_gemma::Lin;
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// A 3x3 convolution with stride 2 and padding 1 as a matrix over unfolded inputs: row = `[ic][ky][kx]`, padded to a
/// multiple of 32.
struct Conv2 {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    k: usize,
}

impl Conv2 {
    fn load(g: &GgufFile, base: &str, c_in: usize, c_out: usize) -> Result<Self, EngineError> {
        let get = |n: String, len: usize| -> Result<Vec<f32>, EngineError> {
            let t = g
                .tensor(&n)
                .ok_or_else(|| EngineError::Unsupported(format!("qwen3a missing {n}")))?;
            let v = g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))?;
            if v.len() != len {
                return Err(EngineError::Unsupported(format!(
                    "qwen3a: {n} has {} values, expected {len}",
                    v.len()
                )));
            }
            Ok(v)
        };
        // ggml [3, 3, c_in, c_out]: already one row per output channel.
        let w = get(format!("{base}.weight"), 9 * c_in * c_out)?;
        let k = (9 * c_in).next_multiple_of(32);
        let mut p = vec![0f32; k * c_out];
        for (d, r) in p.chunks_exact_mut(k).zip(w.chunks_exact(9 * c_in)) {
            d[..9 * c_in].copy_from_slice(r);
        }
        Ok(Self {
            w: p,
            b: get(format!("{base}.bias"), c_out)?,
            c_in,
            k,
        })
    }

    /// Unfolds `x` (`[h * w][c_in]`) into one row per output position.
    fn unfold(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let (c, wo) = (self.c_in, w.div_ceil(2));
        let mut y = vec![0f32; h.div_ceil(2) * wo * self.k];
        y.par_chunks_mut(self.k).enumerate().for_each(|(i, row)| {
            for ky in 0..3 {
                for kx in 0..3 {
                    let at = |o: usize, k: usize, n: usize| (2 * o + k).checked_sub(1).filter(|v| *v < n);
                    if let (Some(iy), Some(ix)) = (at(i / wo, ky, h), at(i % wo, kx, w)) {
                        for (ic, v) in x[(iy * w + ix) * c..][..c].iter().enumerate() {
                            row[ic * 9 + ky * 3 + kx] = *v;
                        }
                    }
                }
            }
        });
        y
    }

    fn run_cpu(&self, u: &[f32]) -> Vec<f32> {
        let (rows, m) = (u.len() / self.k, self.b.len());
        let mut y = vec![0f32; rows * m];
        ocak_cpu::gemv::gemm(ocak_gguf::GgmlType::F32, bytemuck::cast_slice(&self.w), u, &mut y, self.k, m, rows);
        y.par_chunks_mut(m).for_each(|r| {
            for (v, b) in r.iter_mut().zip(&self.b) {
                *v = gelu_erf(*v + b);
            }
        });
        y
    }
}

#[cfg(feature = "vulkan")]
struct Qwen3AGpu {
    ctx: Arc<ocak_vk::VkContext>,
    convs: Vec<[ocak_vk::Buffer; 2]>,
    enc: crate::audio::encoder::vk::AudioEncoderVk,
}

/// Mel bands of the front end, and the channels of its convolutions.
const Q3A_MEL: usize = 128;
const Q3A_CH: usize = 480;

pub struct Qwen3AEncoder {
    convs: [Conv2; 3],
    conv_out: Lin,
    pos_embd: Vec<f32>,
    enc: AudioEncoder,
    post: Norm,
    mm: [Lin; 2],
    #[cfg(feature = "vulkan")]
    gpu: Option<Qwen3AGpu>,
}

impl Qwen3AEncoder {
    /// Loads the encoder for the CPU.
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(mmproj_path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let num = |k: &str, d: u64| g.get_u64(&format!("clip.audio.{k}")).unwrap_or(d) as usize;
        let d = num("embedding_length", 1024);
        let d_ff = num("feed_forward_length", 4096);
        let d_proj = num("projection_dim", 2048);
        let eps = g.get_f64("clip.audio.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let names = ["ln1", "attn_q", "attn_k", "attn_v", "attn_out", "ln2", "ffn_up", "ffn_down"];
        let enc = AudioEncoder::load(
            Arc::clone(&g),
            "a.blk",
            names,
            num("block_count", 24),
            d,
            d_ff,
            num("attention.head_count", 16),
            eps,
        )?;
        let pos = g
            .tensor("a.position_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("qwen3a missing a.position_embd.weight".into()))?;
        let pos_embd = g.try_tensor_to_f32(pos).map_err(|e| EngineError::Gguf(e.to_string()))?;
        // One second of audio (100 frames) leaves 13 columns after the three convolutions.
        if pos_embd.len() < 13 * d {
            return Err(EngineError::Unsupported("qwen3a: position table is too short".into()));
        }
        Ok(Self {
            convs: [
                Conv2::load(&g, "a.conv2d.1", 1, Q3A_CH)?,
                Conv2::load(&g, "a.conv2d.2", Q3A_CH, Q3A_CH)?,
                Conv2::load(&g, "a.conv2d.3", Q3A_CH, Q3A_CH)?,
            ],
            conv_out: lin(&g, "a.conv_out", Q3A_CH * Q3A_MEL / 8, d)?,
            pos_embd,
            enc,
            post: Norm::load(&g, "a.post_ln", d)?,
            mm: [lin(&g, "mm.a.mlp.1", d, d)?, lin(&g, "mm.a.mlp.2", d, d_proj)?],
            #[cfg(feature = "vulkan")]
            gpu: None,
        })
    }

    /// Moves the convolutions and the transformer to the GPU.
    #[cfg(feature = "vulkan")]
    pub fn use_gpu(&mut self) -> Result<(), EngineError> {
        use crate::vision_gemma_vk::{be, up_vec};
        let ctx = ocak_vk::VkContext::new_light().map_err(be)?;
        let convs = self
            .convs
            .iter()
            .map(|c| Ok([up_vec(&ctx, &c.w)?, up_vec(&ctx, &c.b)?]))
            .collect::<Result<_, EngineError>>()?;
        self.gpu = Some(Qwen3AGpu {
            enc: crate::audio::encoder::vk::AudioEncoderVk::new(&ctx, &self.enc)?,
            convs,
            ctx,
        });
        Ok(())
    }

    fn conv(&self, i: usize, x: &[f32], h: usize, w: usize) -> Result<Vec<f32>, EngineError> {
        let c = &self.convs[i];
        let u = c.unfold(x, h, w);
        #[cfg(feature = "vulkan")]
        if let Some(g) = &self.gpu {
            return crate::audio::encoder::vk::unfolded_conv(&g.ctx, &g.convs[i][0], &g.convs[i][1], &u, c.k, c.b.len());
        }
        Ok(c.run_cpu(&u))
    }

    /// Encodes 16 kHz mono samples into projected `[N_tokens][2048]` embeddings for the Qwen3-ASR decoder.
    pub fn encode_samples(&self, samples: &[f32]) -> Result<Vec<Vec<f32>>, EngineError> {
        let d = self.enc.d;
        let g = &self.enc.g;
        let mut all_out = Vec::new();
        for (mel, n_frames) in compute_qwen3a_mel_windows(samples) {
            let mut hid: Vec<f32> = Vec::new();
            for ch in 0..n_frames / 100 {
                // One second: [128 bands][100 frames].
                let mut x = Vec::with_capacity(Q3A_MEL * 100);
                for m in 0..Q3A_MEL {
                    x.extend_from_slice(&mel[m * n_frames + ch * 100..][..100]);
                }
                let (mut h, mut w) = (Q3A_MEL, 100);
                for i in 0..3 {
                    x = self.conv(i, &x, h, w)?;
                    (h, w) = (h.div_ceil(2), w.div_ceil(2));
                }
                // One token per column, its features ordered [channel][band].
                let mut feat = vec![0f32; w * Q3A_CH * h];
                for (p, r) in x.chunks_exact(Q3A_CH).enumerate() {
                    let (oy, ox) = (p / w, p % w);
                    for (c, v) in r.iter().enumerate() {
                        feat[(ox * Q3A_CH + c) * h + oy] = *v;
                    }
                }
                let mut t = self.conv_out.apply(g, &feat, w);
                add(&mut t, &self.pos_embd);
                hid.extend(t);
            }
            let n = hid.len() / d;
            #[cfg(feature = "vulkan")]
            let hid = match &self.gpu {
                Some(v) => v.enc.run(&hid, n)?,
                None => self.enc.run(hid, n),
            };
            #[cfg(not(feature = "vulkan"))]
            let hid = self.enc.run(hid, n);
            let mut y = self.mm[0].apply(g, &self.post.rows(&hid, self.enc.eps), n);
            y.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
            let y = self.mm[1].apply(g, &y, n);
            all_out.extend(y.chunks_exact(self.mm[1].out_width()).map(|r| r.to_vec()));
        }
        Ok(all_out)
    }
}

pub struct Qwen3AsrEngine {
    pub encoder: Qwen3AEncoder,
    pub decoder: NativeEngine,
}

impl Qwen3AsrEngine {
    pub fn load(model_path: impl AsRef<Path>, mmproj_path: impl AsRef<Path>, use_vulkan: bool) -> Result<Self, EngineError> {
        let backend = if use_vulkan { BackendKind::Vulkan } else { BackendKind::CpuAvx2 };
        Self::load_with_backend(model_path, mmproj_path, backend)
    }

    pub fn load_with_backend(
        model_path: impl AsRef<Path>,
        mmproj_path: impl AsRef<Path>,
        backend: BackendKind,
    ) -> Result<Self, EngineError> {
        #[allow(unused_mut)]
        let mut encoder = Qwen3AEncoder::load(mmproj_path)?;
        #[cfg(feature = "vulkan")]
        if backend != BackendKind::CpuAvx2 {
            if let Err(e) = encoder.use_gpu() {
                eprintln!("[asr] audio encoder on the CPU: {e}");
            }
        }
        let decoder = NativeEngine::load(
            model_path,
            EngineOptions {
                backend,
                max_ctx: 4096,
                kv_pages: 256,
            },
        )?;
        Ok(Self { encoder, decoder })
    }

    pub fn transcribe_wav(&mut self, wav_bytes: &[u8], max_tokens: usize) -> Result<String, EngineError> {
        let samples = parse_wav_mono_16k(wav_bytes)?;
        self.transcribe_samples(&samples, max_tokens)
    }

    /// Transcribes an audio file of any format `decode_audio_mono_16k` reads (`ext_hint`: the file extension, if known).
    pub fn transcribe_audio(&mut self, data: &[u8], ext_hint: Option<&str>, max_tokens: usize) -> Result<String, EngineError> {
        let samples = decode_audio_mono_16k_hinted(data, ext_hint)?;
        self.transcribe_samples(&samples, max_tokens)
    }

    /// Transcribes 16 kHz mono samples in [-1, 1].
    pub fn transcribe_samples(&mut self, samples: &[f32], max_tokens: usize) -> Result<String, EngineError> {
        let audio_embds = self.encoder.encode_samples(samples)?;
        let prefix = self.decoder.tokenizer.encode("<|im_start|>user\n<|audio_start|>", false, true);
        let suffix = self
            .decoder
            .tokenizer
            .encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n", false, true);
        self.decoder.generate_multimodal_greedy(&prefix, &audio_embds, &suffix, max_tokens)
    }
}
