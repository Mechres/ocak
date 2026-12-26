//! Gemma 4 audio frontends (`clip` mmproj, audio half), CPU reference versions, mirroring llama.cpp
//! `tools/mtmd/models/{gemma4a,gemma4ua}.cpp` and `mtmd_audio_preprocessor_gemma4a` (cold start, no stream state):
//!
//! - `gemma4a` (Gemma 4 E2B / E4B): a 128-bin HTK log-mel spectrogram of 16 kHz audio (20 ms Hann window zero-padded
//!   to a 512-point FFT, 10 ms hop, magnitude, floor 0.001, natural log, semicausal 10 ms left pad), two 3x3 stride-2
//!   convolutions (LayerNorm over channels, ReLU), a projection, then conformer blocks: a half-step SiLU FFN,
//!   chunked local self-attention (blocks of 12 queries, each query sees itself and the 11 keys before it) with
//!   sinusoidal relative positions and a tanh soft cap of 50, a depthwise causal convolution module with a GLU, a
//!   second half-step FFN and an output RMS norm. Every linear is a clamped `Gemma4ClippableLinear`. After the
//!   blocks: an output projection, a weightless RMS norm and the projection into the text model.
//!   One token per 40 ms; audio longer than 30 s is encoded in independent 30 s segments.
//! - `gemma4ua` (Gemma 4 12B): no encoder. Raw 640-sample frames (40 ms) are RMS-normalised and projected.

use crate::exec::EngineError;
use crate::vision::{dot, VisionEmbeds};
use crate::vision_gemma::{opt_f32, req_f32, Lin};
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

pub const SAMPLE_RATE: usize = 16000;
/// Samples per segment encoded on its own (llama.cpp `mtmd_audio_preprocessor_gemma4a::segment_seconds`).
pub(crate) const SEGMENT_SAMPLES: usize = 30 * SAMPLE_RATE;
const N_FFT: usize = 512;
const WINDOW: usize = 320;
const HOP: usize = 160;
pub(crate) const EPS: f32 = 1e-6;
/// Chunked local attention: a query sees itself and the `MAX_PAST - 1` keys before it (llama.cpp `max_past`; its
/// 12-query blocks are only a batching layout).
pub(crate) const MAX_PAST: usize = 12;
pub(crate) const SOFTCAP: f32 = 50.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaAudioKind {
    /// Gemma 4 E2B / E4B conformer.
    Conformer,
    /// Gemma 4 12B raw-frame embedder.
    Raw,
}

pub(crate) struct ABlock {
    pub ffn_norm: Vec<f32>,
    pub ffn_up: Lin,
    pub ffn_down: Lin,
    pub ffn_post: Vec<f32>,
    pub attn_pre: Vec<f32>,
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    /// `[n_embd]`: per-dimension query scale (one head's worth, shared by all heads).
    pub per_dim_scale: Vec<f32>,
    pub k_rel: Lin,
    pub attn_post: Vec<f32>,
    /// RMS norm before the convolution module (GGUF `conv_norm`; the two conv norms are swapped in the file).
    pub conv_pre: Vec<f32>,
    pub pw1: Lin,
    /// Depthwise kernel `[channel][taps]`.
    pub dw: Vec<f32>,
    pub dw_taps: usize,
    /// RMS norm after the depthwise convolution (GGUF `norm_conv`).
    pub conv_post: Vec<f32>,
    pub pw2: Lin,
    pub ffn_norm1: Vec<f32>,
    pub ffn_up1: Lin,
    pub ffn_down1: Lin,
    pub ffn_post1: Vec<f32>,
    pub out_norm: Vec<f32>,
}

pub struct GemmaAudioEncoder {
    pub(crate) g: Arc<GgufFile>,
    pub kind: GemmaAudioKind,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) n_mel: usize,
    /// Subsampling convolutions: `[c_out][3][3][c_in]` kernels (time, frequency, input channel; the file's
    /// `[c_out][c_in][3][3]` reordered at load so the inner loop is contiguous) and the channel LayerNorm weights.
    pub(crate) conv_w: [Vec<f32>; 2],
    pub(crate) conv_ch: [usize; 2],
    pub(crate) conv_norm: [Vec<f32>; 2],
    pub(crate) in_proj: Option<Lin>,
    pub(crate) blocks: Vec<ABlock>,
    pub(crate) out_proj: Option<Lin>,
    pub(crate) soft_emb_norm: Option<Vec<f32>>,
    pub(crate) proj: Lin,
    /// Mel filterbank `[n_mel][N_FFT / 2 + 1]`, per-bin non-zero spans `[lo, hi)`, Hann window `[N_FFT]` and FFT tables `[N_FFT]`.
    mel_filters: Vec<f32>,
    mel_spans: Vec<(usize, usize)>,
    window: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl GemmaAudioEncoder {
    /// The audio projector type of a Gemma 4 mmproj, or None.
    pub fn kind_of(g: &GgufFile) -> Option<GemmaAudioKind> {
        match g.get_str("clip.audio.projector_type")? {
            "gemma4a" => Some(GemmaAudioKind::Conformer),
            "gemma4ua" => Some(GemmaAudioKind::Raw),
            _ => None,
        }
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        Self::from_gguf(g)
    }

    pub fn from_gguf(g: Arc<GgufFile>) -> Result<Self, EngineError> {
        let kind = Self::kind_of(&g).ok_or_else(|| EngineError::Unsupported("mmproj has no Gemma 4 audio encoder".into()))?;
        let proj = Lin::load(&g, "mm.a.input_projection", true)?;
        if kind == GemmaAudioKind::Raw {
            // One embedding per 640-sample frame.
            proj.check("the audio input projection", 640, None)?;
            return Ok(Self {
                g,
                kind,
                n_embd: 0,
                n_head: 0,
                n_mel: 640,
                conv_w: [Vec::new(), Vec::new()],
                conv_ch: [0, 0],
                conv_norm: [Vec::new(), Vec::new()],
                in_proj: None,
                blocks: Vec::new(),
                out_proj: None,
                soft_emb_norm: None,
                proj,
                mel_filters: Vec::new(),
                mel_spans: Vec::new(),
                window: Vec::new(),
                cos: Vec::new(),
                sin: Vec::new(),
            });
        }
        let n_embd = g.get_u64("clip.audio.embedding_length").unwrap_or(0) as usize;
        let n_head = g.get_u64("clip.audio.attention.head_count").unwrap_or(1).max(1) as usize;
        let n_blk = g.get_u64("clip.audio.block_count").unwrap_or(0) as usize;
        let n_mel = g.get_u64("clip.audio.num_mel_bins").unwrap_or(128) as usize;
        if n_embd == 0 || !n_embd.is_multiple_of(n_head) || n_mel == 0 {
            return Err(EngineError::Unsupported(format!(
                "gemma4a: width {n_embd}, heads {n_head}, mel bins {n_mel}"
            )));
        }
        let mut conv_w = [Vec::new(), Vec::new()];
        let mut conv_ch = [0usize; 2];
        let mut conv_norm = [Vec::new(), Vec::new()];
        let mut c_in = 1usize;
        for i in 0..2 {
            let w = req_f32(&g, &format!("a.conv1d.{i}.weight"))?;
            if w.is_empty() || !w.len().is_multiple_of(9 * c_in) {
                return Err(EngineError::Unsupported(format!("gemma4a: conv {i} shape")));
            }
            conv_ch[i] = w.len() / (9 * c_in);
            let w = {
                let co_n = conv_ch[i];
                let mut r = vec![0f32; w.len()];
                for co in 0..co_n {
                    for ci in 0..c_in {
                        for tap in 0..9 {
                            r[(co * 9 + tap) * c_in + ci] = w[(co * c_in + ci) * 9 + tap];
                        }
                    }
                }
                r
            };
            conv_norm[i] = req_f32(&g, &format!("a.conv1d.{i}.norm.weight"))?;
            if conv_norm[i].len() != conv_ch[i] || g.tensor(&format!("a.conv1d.{i}.bias")).is_some() {
                return Err(EngineError::Unsupported(format!("gemma4a: conv {i} norm / bias")));
            }
            conv_w[i] = w;
            c_in = conv_ch[i];
        }
        let in_proj = Lin::load(&g, "a.input_projection", true)?;
        // The two stride-2 convolutions leave `f_len` mel positions of `conv_ch[1]` channels per frame.
        let f_len = (((n_mel - 1) / 2 + 1) - 1) / 2 + 1;
        in_proj.check("the input projection", conv_ch[1] * f_len, Some(n_embd))?;
        let hd = n_embd / n_head;
        let mut blocks = Vec::with_capacity(n_blk);
        for i in 0..n_blk {
            let p = |s: &str| format!("a.blk.{i}.{s}");
            let dw = req_f32(&g, &p("conv_dw.weight"))?;
            if dw.is_empty() || !dw.len().is_multiple_of(n_embd) {
                return Err(EngineError::Unsupported("gemma4a: depthwise kernel shape".into()));
            }
            let per_dim_scale = req_f32(&g, &p("per_dim_scale.weight"))?;
            if per_dim_scale.len() != hd {
                return Err(EngineError::Unsupported("gemma4a: per_dim_scale width".into()));
            }
            if g.tensor(&p("per_dim_k_scale.weight")).is_some() || g.tensor(&p("conv_dw.bias")).is_some() {
                return Err(EngineError::Unsupported(
                    "gemma4a: unexpected per_dim_k_scale / conv_dw bias".into(),
                ));
            }
            blocks.push(ABlock {
                ffn_norm: req_f32(&g, &p("ffn_norm.weight"))?,
                ffn_up: Lin::load(&g, &p("ffn_up"), true)?,
                ffn_down: Lin::load(&g, &p("ffn_down"), true)?,
                ffn_post: req_f32(&g, &p("ffn_post_norm.weight"))?,
                attn_pre: req_f32(&g, &p("attn_pre_norm.weight"))?,
                q: Lin::load(&g, &p("attn_q"), true)?,
                k: Lin::load(&g, &p("attn_k"), true)?,
                v: Lin::load(&g, &p("attn_v"), true)?,
                o: Lin::load(&g, &p("attn_out"), true)?,
                per_dim_scale,
                k_rel: Lin::load(&g, &p("attn_k_rel"), true)?,
                attn_post: req_f32(&g, &p("attn_post_norm.weight"))?,
                conv_pre: req_f32(&g, &p("conv_norm.weight"))?,
                pw1: Lin::load(&g, &p("conv_pw1"), true)?,
                dw_taps: dw.len() / n_embd,
                dw,
                conv_post: req_f32(&g, &p("norm_conv.weight"))?,
                pw2: Lin::load(&g, &p("conv_pw2"), true)?,
                ffn_norm1: req_f32(&g, &p("ffn_norm_1.weight"))?,
                ffn_up1: Lin::load(&g, &p("ffn_up_1"), true)?,
                ffn_down1: Lin::load(&g, &p("ffn_down_1"), true)?,
                ffn_post1: req_f32(&g, &p("ffn_post_norm_1.weight"))?,
                out_norm: req_f32(&g, &p("ln2.weight"))?,
            });
        }
        let out_proj = if g.tensor("a.pre_encode.out.weight").is_some() {
            Some(Lin::load(&g, "a.pre_encode.out", true)?)
        } else {
            None
        };
        let soft_emb_norm = opt_f32(&g, "mm.a.soft_emb_norm.weight")?;
        // Every tensor must have the width the metadata promises: a mismatched or damaged projector would otherwise
        // slice out of bounds (CPU) or read past a buffer (GPU) when it encodes.
        let d = n_embd;
        let want = |what: &str, v: &[f32], n: usize| -> Result<(), EngineError> {
            if v.len() == n {
                Ok(())
            } else {
                Err(EngineError::Unsupported(format!(
                    "gemma4a: {what} has {} values, expected {n}",
                    v.len()
                )))
            }
        };
        for (i, b) in blocks.iter().enumerate() {
            for (what, v) in [
                ("ffn_norm", &b.ffn_norm),
                ("ffn_post_norm", &b.ffn_post),
                ("attn_pre_norm", &b.attn_pre),
                ("attn_post_norm", &b.attn_post),
                ("conv_norm", &b.conv_pre),
                ("norm_conv", &b.conv_post),
                ("ffn_norm_1", &b.ffn_norm1),
                ("ffn_post_norm_1", &b.ffn_post1),
                ("ln2", &b.out_norm),
            ] {
                want(&format!("block {i} {what}"), v, d)?;
            }
            for (what, l) in [
                ("attn_q", &b.q),
                ("attn_k", &b.k),
                ("attn_v", &b.v),
                ("attn_out", &b.o),
                ("attn_k_rel", &b.k_rel),
                ("conv_pw2", &b.pw2),
            ] {
                l.check(&format!("block {i} {what}"), d, Some(d))?;
            }
            b.pw1.check(&format!("block {i} conv_pw1"), d, Some(2 * d))?;
            let f = b.ffn_up.check(&format!("block {i} ffn_up"), d, None)?;
            b.ffn_down.check(&format!("block {i} ffn_down"), f, Some(d))?;
            let f1 = b.ffn_up1.check(&format!("block {i} ffn_up_1"), d, None)?;
            b.ffn_down1.check(&format!("block {i} ffn_down_1"), f1, Some(d))?;
        }
        let out_w = match &out_proj {
            Some(l) => l.check("the output projection", d, None)?,
            None => d,
        };
        if let Some(v) = &soft_emb_norm {
            want("soft_emb_norm", v, out_w)?;
        }
        proj.check("the audio input projection", out_w, None)?;
        let (mel_filters, mel_spans, window, cos, sin) = mel_tables(n_mel);
        Ok(Self {
            g,
            kind,
            n_embd,
            n_head,
            n_mel,
            conv_w,
            conv_ch,
            conv_norm,
            in_proj: Some(in_proj),
            blocks,
            out_proj,
            soft_emb_norm,
            proj,
            mel_filters,
            mel_spans,
            window,
            cos,
            sin,
        })
    }

    /// Width of the embeddings fed to the text model.
    pub fn n_out(&self) -> usize {
        self.proj.out_width()
    }

    /// Number of embeddings for `n_samples` samples of 16 kHz audio.
    pub fn n_tokens(&self, n_samples: usize) -> usize {
        match self.kind {
            GemmaAudioKind::Raw => n_samples.div_ceil(640),
            GemmaAudioKind::Conformer => (0..n_samples)
                .step_by(SEGMENT_SAMPLES)
                .map(|off| {
                    let frames = mel_frames((n_samples - off).min(SEGMENT_SAMPLES));
                    ((frames.max(1) - 1) / 2) / 2 + 1
                })
                .sum(),
        }
    }

    /// Encodes 16 kHz mono samples into one embedding per 40 ms.
    pub fn encode(&self, samples: &[f32]) -> Result<VisionEmbeds, EngineError> {
        if samples.is_empty() {
            return Err(EngineError::Context("empty audio".into()));
        }
        let rows = match self.kind {
            GemmaAudioKind::Raw => {
                let n = samples.len().div_ceil(640);
                let mut x = vec![0f32; n * 640];
                x[..samples.len()].copy_from_slice(samples);
                x.par_chunks_mut(640).for_each(|r| rms_norm(r, None));
                self.proj.apply(&self.g, &x, n)
            }
            GemmaAudioKind::Conformer => {
                let mut out = Vec::new();
                for seg in samples.chunks(SEGMENT_SAMPLES) {
                    let (mel, frames) = self.log_mel(seg);
                    let (hid, n) = self.subsample(&mel, frames);
                    let hid = self.run_blocks(hid, n);
                    out.extend(self.finish(hid, n));
                }
                out
            }
        };
        let m = self.n_out();
        let main: Vec<Vec<f32>> = rows.chunks_exact(m).map(|r| r.to_vec()).collect();
        Ok(VisionEmbeds::new_audio(main))
    }

    /// Log-mel spectrogram of one segment, `[frame][n_mel]`.
    pub(crate) fn log_mel(&self, seg: &[f32]) -> (Vec<f32>, usize) {
        let n_frames = mel_frames(seg.len());
        // Semicausal: half a window of zeros in front; zeros behind as far as the last frame reads.
        let need = (n_frames - 1) * HOP + N_FFT;
        let mut padded = vec![0f32; need.max(seg.len() + WINDOW / 2)];
        padded[WINDOW / 2..WINDOW / 2 + seg.len()].copy_from_slice(seg);
        let n_bins = N_FFT / 2 + 1;
        let n_mel = self.n_mel;
        let mut mel = vec![0f32; n_frames * n_mel];
        mel.par_chunks_mut(n_mel).enumerate().for_each(|(t, out)| {
            let mut mag = [0f32; N_FFT / 2 + 1];
            fft_mag_512(&padded[t * HOP..t * HOP + WINDOW], &self.window, &self.cos, &self.sin, &mut mag);
            for (i, o) in out.iter_mut().enumerate() {
                let (lo, hi) = self.mel_spans[i];
                let row = &self.mel_filters[i * n_bins + lo..i * n_bins + hi];
                let s = if hi - lo >= 8 {
                    dot(row, &mag[lo..hi])
                } else {
                    let mut acc = 0f32;
                    for (w, m) in row.iter().zip(&mag[lo..hi]) {
                        acc += *w * *m;
                    }
                    acc
                };
                *o = s.max(1e-3).ln();
            }
        });
        (mel, n_frames)
    }

    /// The two stride-2 convolutions and the input projection: `[n][n_embd]`.
    pub(crate) fn subsample(&self, mel: &[f32], frames: usize) -> (Vec<f32>, usize) {
        // Activations as [time][freq][channel].
        let mut x = mel.to_vec();
        let (mut t_len, mut f_len, mut c_in) = (frames, self.n_mel, 1usize);
        for i in 0..2 {
            let c_out = self.conv_ch[i];
            let (t_out, f_out) = ((t_len - 1) / 2 + 1, (f_len - 1) / 2 + 1);
            let w = &self.conv_w[i];
            let norm = &self.conv_norm[i];
            let mut y = vec![0f32; t_out * f_out * c_out];
            y.par_chunks_mut(f_out * c_out).enumerate().for_each(|(to, row)| {
                for fo in 0..f_out {
                    let cell = &mut row[fo * c_out..(fo + 1) * c_out];
                    for (co, v) in cell.iter_mut().enumerate() {
                        let mut s = 0f32;
                        for kt in 0..3 {
                            let ti = (2 * to + kt) as isize - 1;
                            if ti < 0 || ti >= t_len as isize {
                                continue;
                            }
                            for kf in 0..3 {
                                let fi = (2 * fo + kf) as isize - 1;
                                if fi < 0 || fi >= f_len as isize {
                                    continue;
                                }
                                let src = &x[(ti as usize * f_len + fi as usize) * c_in..][..c_in];
                                s += dot(src, &w[((co * 3 + kt) * 3 + kf) * c_in..][..c_in]);
                            }
                        }
                        *v = s;
                    }
                    // LayerNorm over channels (no bias), then ReLU.
                    let mean = cell.iter().sum::<f32>() / c_out as f32;
                    let var = cell.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c_out as f32;
                    let inv = 1.0 / (var + EPS).sqrt();
                    for (c, v) in cell.iter_mut().enumerate() {
                        *v = ((*v - mean) * inv * norm[c]).max(0.0);
                    }
                }
            });
            x = y;
            (t_len, f_len, c_in) = (t_out, f_out, c_out);
        }
        // Flatten each time step to [freq][channel] (channel fastest), as llama.cpp does.
        let in_proj = self.in_proj.as_ref().expect("conformer input projection");
        (in_proj.apply(&self.g, &x, t_len), t_len)
    }

    /// The conformer blocks (llama.cpp `mtmd_graph_gemma4a`).
    pub(crate) fn run_blocks(&self, mut x: Vec<f32>, n: usize) -> Vec<f32> {
        let d = self.n_embd;
        let (nh, hd) = (self.n_head, self.n_embd / self.n_head);
        let q_scale = (1.0 / (hd as f32).sqrt()) / std::f32::consts::LN_2;
        let k_scale = (1.0 + 1f32.exp()).ln() / std::f32::consts::LN_2;
        // Sinusoidal relative positions: row r is distance r (0..MAX_PAST used).
        let rel = rel_pos_table(d);
        for b in &self.blocks {
            // FFN 1 (half step).
            let h = self.half_ffn(&x, n, &b.ffn_norm, &b.ffn_up, &b.ffn_down, &b.ffn_post);
            add_scaled(&mut x, &h, 0.5);
            // Chunked local self-attention with relative positions.
            let xn = norm_rows(&x, d, Some(&b.attn_pre));
            let mut q = b.q.apply(&self.g, &xn, n);
            let mut k = b.k.apply(&self.g, &xn, n);
            let v = b.v.apply(&self.g, &xn, n);
            q.par_chunks_mut(hd).for_each(|h| {
                for (i, e) in h.iter_mut().enumerate() {
                    *e *= q_scale * b.per_dim_scale[i];
                }
            });
            k.par_iter_mut().for_each(|e| *e *= k_scale);
            let p = b.k_rel.apply(&self.g, &rel, MAX_PAST + 1);
            let mut attn = vec![0f32; n * d];
            attn.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
                // Keys t - MAX_PAST + 1 ..= t (within the segment).
                let k0 = (t + 1).saturating_sub(MAX_PAST);
                for h in 0..nh {
                    let qh = &q[t * d + h * hd..][..hd];
                    let mut s: Vec<f32> = (k0..=t)
                        .map(|j| {
                            let ac = dot(qh, &k[j * d + h * hd..][..hd]);
                            let bd = dot(qh, &p[(t - j) * d + h * hd..][..hd]);
                            (ac + bd) / SOFTCAP
                        })
                        .map(|z| z.tanh() * SOFTCAP)
                        .collect();
                    let mx = s.iter().cloned().fold(f32::MIN, f32::max);
                    let mut sum = 0f32;
                    for e in s.iter_mut() {
                        *e = (*e - mx).exp();
                        sum += *e;
                    }
                    let o = &mut out[h * hd..(h + 1) * hd];
                    for (jj, &w) in s.iter().enumerate() {
                        let vv = &v[(k0 + jj) * d + h * hd..][..hd];
                        for (oe, &ve) in o.iter_mut().zip(vv) {
                            *oe += w / sum * ve;
                        }
                    }
                }
            });
            let mut y = b.o.apply(&self.g, &attn, n);
            y.par_chunks_mut(d).for_each(|r| rms_norm(r, Some(&b.attn_post)));
            add_scaled(&mut x, &y, 1.0);
            // Convolution module: RMS norm, pointwise GLU, causal depthwise conv, RMS norm, SiLU, pointwise.
            let xn = norm_rows(&x, d, Some(&b.conv_pre));
            let gl = b.pw1.apply(&self.g, &xn, n);
            let mut u = vec![0f32; n * d];
            u.par_chunks_mut(d).enumerate().for_each(|(t, r)| {
                let src = &gl[t * 2 * d..(t + 1) * 2 * d];
                for (c, e) in r.iter_mut().enumerate() {
                    *e = src[c] * sigmoid(src[d + c]);
                }
            });
            let taps = b.dw_taps;
            let mut cv = vec![0f32; n * d];
            cv.par_chunks_mut(d).enumerate().for_each(|(t, r)| {
                for (c, e) in r.iter_mut().enumerate() {
                    let mut s = 0f32;
                    for j in 0..taps {
                        // Tap j reads time t + j - (taps - 1).
                        let ti = t as isize + j as isize - (taps as isize - 1);
                        if ti >= 0 {
                            s += u[ti as usize * d + c] * b.dw[c * taps + j];
                        }
                    }
                    *e = s;
                }
                rms_norm(r, Some(&b.conv_post));
                for e in r.iter_mut() {
                    *e *= sigmoid(*e);
                }
            });
            let y = b.pw2.apply(&self.g, &cv, n);
            add_scaled(&mut x, &y, 1.0);
            // FFN 2 (half step).
            let h = self.half_ffn(&x, n, &b.ffn_norm1, &b.ffn_up1, &b.ffn_down1, &b.ffn_post1);
            add_scaled(&mut x, &h, 0.5);
            x.par_chunks_mut(d).for_each(|r| rms_norm(r, Some(&b.out_norm)));
        }
        x
    }

    fn half_ffn(&self, x: &[f32], n: usize, norm: &[f32], up: &Lin, down: &Lin, post: &[f32]) -> Vec<f32> {
        let xn = norm_rows(x, self.n_embd, Some(norm));
        let mut h = up.apply(&self.g, &xn, n);
        h.par_iter_mut().for_each(|e| *e *= sigmoid(*e));
        let mut y = down.apply(&self.g, &h, n);
        y.par_chunks_mut(self.n_embd).for_each(|r| rms_norm(r, Some(post)));
        y
    }

    /// Output projection, weightless RMS norm (times `soft_emb_norm`) and the projection into the text model.
    pub(crate) fn finish(&self, x: Vec<f32>, n: usize) -> Vec<f32> {
        let mut h = match &self.out_proj {
            Some(l) => l.apply(&self.g, &x, n),
            None => x,
        };
        let w = h.len() / n;
        h.par_chunks_mut(w).for_each(|r| rms_norm(r, self.soft_emb_norm.as_deref()));
        self.proj.apply(&self.g, &h, n)
    }
}

/// The audio encoder of a Gemma 4 mmproj: the Vulkan conformer when asked for and available (E2B / E4B), else the CPU
/// reference (the 12B raw-frame embedder always runs on the CPU, in well under 0.1 s).
pub enum AudioEncoder {
    Cpu(GemmaAudioEncoder),
    #[cfg(feature = "vulkan")]
    Vk(crate::audio::gemma_vk::GemmaAudioVk),
}

impl AudioEncoder {
    /// None when the mmproj has no Gemma 4 audio encoder.
    pub fn load(path: impl AsRef<Path>, gpu: bool) -> Result<Option<Self>, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let Some(kind) = GemmaAudioEncoder::kind_of(&g) else {
            return Ok(None);
        };
        let cpu = GemmaAudioEncoder::from_gguf(Arc::clone(&g))?;
        #[cfg(feature = "vulkan")]
        if gpu && kind == GemmaAudioKind::Conformer {
            match crate::audio::gemma_vk::GemmaAudioVk::from_cpu(cpu) {
                Ok(v) => return Ok(Some(Self::Vk(v))),
                Err(e) => {
                    eprintln!("ocak: Vulkan audio encoder unavailable ({e}); using the CPU encoder");
                    return Ok(Some(Self::Cpu(GemmaAudioEncoder::from_gguf(g)?)));
                }
            }
        }
        let _ = (gpu, kind);
        Ok(Some(Self::Cpu(cpu)))
    }

    pub fn encode(&self, samples: &[f32]) -> Result<VisionEmbeds, EngineError> {
        match self {
            Self::Cpu(e) => e.encode(samples),
            #[cfg(feature = "vulkan")]
            Self::Vk(e) => e.encode(samples),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Cpu(_) => "cpu",
            #[cfg(feature = "vulkan")]
            Self::Vk(_) => "vulkan",
        }
    }
}

/// Mel frames of a segment of `n` samples (PyTorch `unfold(size=321, step=160)` over the left-padded waveform).
fn mel_frames(n: usize) -> usize {
    let with_left = (n + WINDOW / 2) as i64;
    (((with_left - (WINDOW as i64 + 1)) / HOP as i64) + 1).max(1) as usize
}

/// HTK mel filterbank (no area normalisation) over 0..8 kHz, per-bin non-zero spans, the periodic 320-sample
/// Hann window zero-padded to 512, and cos / sin tables of the 512-point FFT.
fn mel_tables(n_mel: usize) -> (Vec<f32>, Vec<(usize, usize)>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_bins = N_FFT / 2 + 1;
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE as f64 / 2.0));
    let hz: Vec<f64> = (0..n_mel + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mel + 1) as f64))
        .collect();
    let step = SAMPLE_RATE as f64 / N_FFT as f64;
    let mut filt = vec![0f32; n_mel * n_bins];
    let mut spans = Vec::with_capacity(n_mel);
    for m in 0..n_mel {
        let (l, c, r) = (hz[m], hz[m + 1], hz[m + 2]);
        let (mut first, mut last) = (n_bins, 0usize);
        for k in 0..n_bins {
            let f = k as f64 * step;
            let w = if f >= l && f <= c {
                (f - l) / (c - l).max(1e-30)
            } else if f > c && f <= r {
                (r - f) / (r - c).max(1e-30)
            } else {
                0.0
            };
            let wf = w as f32;
            filt[m * n_bins + k] = wf;
            if wf != 0.0 {
                first = first.min(k);
                last = last.max(k + 1);
            }
        }
        spans.push(if first < last { (first, last) } else { (0, 0) });
    }
    let mut window = vec![0f32; N_FFT];
    for (i, w) in window.iter_mut().enumerate().take(WINDOW) {
        *w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / WINDOW as f32).cos();
    }
    let cos = (0..N_FFT)
        .map(|q| (2.0 * std::f64::consts::PI * q as f64 / N_FFT as f64).cos() as f32)
        .collect();
    let sin = (0..N_FFT)
        .map(|q| (2.0 * std::f64::consts::PI * q as f64 / N_FFT as f64).sin() as f32)
        .collect();
    (filt, spans, window, cos, sin)
}

/// Iterative 512-point radix-2 Cooley-Tukey FFT magnitude for a real `WINDOW`-sample frame
/// zero-padded to `N_FFT = 512`, using the precomputed `cos`/`sin` tables on stack buffers.
fn fft_mag_512(seg: &[f32], window: &[f32], cos: &[f32], sin: &[f32], mag: &mut [f32; N_FFT / 2 + 1]) {
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    const SHIFT: u32 = usize::BITS - N_FFT.trailing_zeros();
    for j in 0..WINDOW {
        re[j.reverse_bits() >> SHIFT] = seg[j] * window[j];
    }
    let mut half = 1usize;
    while half < N_FFT {
        let len = half << 1;
        let step = N_FFT / len;
        let mut base = 0usize;
        while base < N_FFT {
            for k in 0..half {
                let q = k * step;
                let wr = cos[q];
                let wi = sin[q];
                let i = base + k;
                let j = i + half;
                let tr = wr * re[j] - wi * im[j];
                let ti = wr * im[j] + wi * re[j];
                re[j] = re[i] - tr;
                im[j] = im[i] - ti;
                re[i] += tr;
                im[i] += ti;
            }
            base += len;
        }
        half = len;
    }
    for (k, m) in mag.iter_mut().enumerate() {
        *m = (re[k] * re[k] + im[k] * im[k]).sqrt();
    }
}

/// `[MAX_PAST + 1][d]` sinusoidal table: row r encodes relative distance r (sin half, then cos half).
pub(crate) fn rel_pos_table(d: usize) -> Vec<f32> {
    let half = d / 2;
    let inc = (10000f32).ln() / (half.max(2) - 1) as f32;
    let mut t = vec![0f32; (MAX_PAST + 1) * d];
    for r in 0..=MAX_PAST {
        for i in 0..half {
            let a = r as f32 * (-(i as f32) * inc).exp();
            t[r * d + i] = a.sin();
            t[r * d + half + i] = a.cos();
        }
    }
    t
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm(r: &mut [f32], w: Option<&[f32]>) {
    let ms = r.iter().map(|v| v * v).sum::<f32>() / r.len() as f32;
    let inv = 1.0 / (ms + EPS).sqrt();
    match w {
        Some(w) => r.iter_mut().zip(w).for_each(|(v, &g)| *v *= inv * g),
        None => r.iter_mut().for_each(|v| *v *= inv),
    }
}

fn norm_rows(x: &[f32], d: usize, w: Option<&[f32]>) -> Vec<f32> {
    let mut y = x.to_vec();
    y.par_chunks_mut(d).for_each(|r| rms_norm(r, w));
    y
}

fn add_scaled(x: &mut [f32], y: &[f32], s: f32) {
    x.par_iter_mut().zip(y).for_each(|(a, &b)| *a += s * b);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            ab += x as f64 * y as f64;
            aa += x as f64 * x as f64;
            bb += y as f64 * y as f64;
        }
        ab / (aa.sqrt() * bb.sqrt())
    }

    /// End to end: a Gemma 4 model transcribes a WAV file (`OCAK_GEMMA_AUDIO=model,mmproj,wav[,expected words]`,
    /// `OCAK_GEMMA_BACKEND=hip|vulkan|cpu`); the slot path (the server's) must give the same greedy text.
    #[test]
    #[ignore = "needs OCAK_GEMMA_AUDIO and a GPU"]
    fn gemma_transcribes_audio() {
        use crate::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
        let Ok(spec) = std::env::var("OCAK_GEMMA_AUDIO") else { return };
        let parts: Vec<&str> = spec.split(',').collect();
        let backend = match std::env::var("OCAK_GEMMA_BACKEND").as_deref() {
            Ok("hip") => BackendKind::Hip,
            Ok("cpu") => BackendKind::CpuAvx2,
            _ => BackendKind::Vulkan,
        };
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let enc = GemmaAudioEncoder::load(parts[1]).unwrap();
        let pcm = crate::audio::decode::parse_wav_mono_16k(&std::fs::read(parts[2]).unwrap()).unwrap();
        let t0 = std::time::Instant::now();
        let clip = Arc::new(enc.encode(&pcm).unwrap());
        let enc_s = t0.elapsed().as_secs_f64();
        let mut eng = NativeEngine::load(
            parts[0],
            EngineOptions {
                backend,
                max_ctx: 4096,
                kv_pages: 512,
            },
        )
        .unwrap();
        let req = GenRequest {
            prompt: "<|turn>user\n<|audio><|audio|><audio|>Transcribe this audio.<turn|>\n<|turn>model\n"
                .to_string()
                .into(),
            parse_special: true,
            max_tokens: 64,
            sampler: SamplerParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: vec![clip.clone()],
        };
        let res = eng.generate(&req, |_, _| true).unwrap();
        eprintln!(
            "{} on {}: {} audio tokens, prompt {} tokens, encode {enc_s:.2} s: {:?}",
            eng.cfg.arch,
            eng.backend_name(),
            clip.main.len(),
            res.timings.prompt_n,
            res.text
        );
        if eng.supports_multi_slot() {
            eng.clear_kv();
            let mut slots = vec![eng.open_slot(req.clone()).unwrap()];
            while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
            let slot_text = eng.close_slot(slots.pop().unwrap()).text;
            assert_eq!(res.text, slot_text, "slot path differs");
        }
        let text = res.text.to_lowercase();
        for w in parts.get(3).map_or(&[][..], |w| std::slice::from_ref(w)) {
            for word in w.split_whitespace() {
                assert!(text.contains(word), "{word:?} missing from {text:?}");
            }
        }
    }

    /// Embeddings of a WAV file against a llama.cpp dump (`OCAK_AUDIO_REF=mmproj,wav,ref.f32`, f32 `[n][n_out]`,
    /// written by libmtmd `mtmd_encode_chunk`).
    #[test]
    #[ignore = "needs OCAK_AUDIO_REF"]
    fn gemma_audio_matches_llama_cpp() {
        let Ok(spec) = std::env::var("OCAK_AUDIO_REF") else { return };
        let parts: Vec<&str> = spec.split(',').collect();
        let enc = GemmaAudioEncoder::load(parts[0]).unwrap();
        let wav = std::fs::read(parts[1]).unwrap();
        let pcm = crate::audio::decode::parse_wav_mono_16k(&wav).unwrap();
        let t = std::time::Instant::now();
        let out = enc.encode(&pcm).unwrap();
        eprintln!("{:?}: {} tokens in {:.2}s", enc.kind, out.main.len(), t.elapsed().as_secs_f64());
        let bytes = std::fs::read(parts[2]).unwrap();
        let reference: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let ours: Vec<f32> = out.main.concat();
        assert_eq!(ours.len(), reference.len(), "token count x width");
        let m = enc.n_out();
        let mut worst = 1f64;
        let mut low = Vec::new();
        for (i, (a, b)) in ours.chunks(m).zip(reference.chunks(m)).enumerate() {
            let c = cosine(a, b);
            if c < 0.99 {
                low.push(i);
            }
            if c < worst {
                worst = c;
                eprintln!("token {i}: cosine {c:.6}");
            }
        }
        eprintln!("{} tokens below cosine 0.99: {low:?}", low.len());
        let (sa, sb): (f64, f64) = (ours.iter().map(|&v| v as f64).sum(), reference.iter().map(|&v| v as f64).sum());
        eprintln!(
            "sum ours {sa:.4} ref {sb:.4}, worst token cosine {worst:.6}, overall {:.6}",
            cosine(&ours, &reference)
        );
        assert!(worst > 0.999, "worst token cosine {worst}");
    }

    #[test]
    fn fft_mag_512_matches_dft() {
        let (_, _, window, cos, sin) = mel_tables(128);
        let seg: Vec<f32> = (0..WINDOW)
            .map(|j| ((j as f32) * 0.19).sin() + 0.3 * ((j as f32) * 0.73).cos())
            .collect();
        let mut fast = [0.0f32; N_FFT / 2 + 1];
        fft_mag_512(&seg, &window, &cos, &sin, &mut fast);
        let mut max_err = 0.0f32;
        for (k, &f) in fast.iter().enumerate() {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for j in 0..WINDOW {
                let x = seg[j] * window[j];
                let q = (j * k) % N_FFT;
                re += x * cos[q];
                im += x * sin[q];
            }
            let r = (re * re + im * im).sqrt();
            max_err = max_err.max((f - r).abs());
        }
        assert!(max_err < 1e-4, "fft_mag_512 max_err={max_err}");
    }

    #[test]
    #[ignore = "benchmark"]
    fn fft_mag_512_bench() {
        let (_, _, window, cos, sin) = mel_tables(128);
        let seg: Vec<f32> = (0..WINDOW).map(|j| ((j as f32) * 0.19).sin()).collect();
        let frames = 3000usize; // 30s audio segment
        let mut mag = [0.0f32; N_FFT / 2 + 1];

        let t0 = std::time::Instant::now();
        for _ in 0..frames {
            fft_mag_512(&seg, &window, &cos, &sin, &mut mag);
            std::hint::black_box(&mag);
        }
        let dt_fft = t0.elapsed();

        let t1 = std::time::Instant::now();
        for _ in 0..frames {
            for (k, m) in mag.iter_mut().enumerate() {
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for j in 0..WINDOW {
                    let x = seg[j] * window[j];
                    let q = (j * k) % N_FFT;
                    re += x * cos[q];
                    im += x * sin[q];
                }
                *m = (re * re + im * im).sqrt();
            }
            std::hint::black_box(&mag);
        }
        let dt_dft = t1.elapsed();
        println!(
            "audio_gemma 30s (3000 frames) STFT: dft={:.2} ms, radix2_fft={:.2} ms ({:.1}x)",
            dt_dft.as_secs_f64() * 1e3,
            dt_fft.as_secs_f64() * 1e3,
            dt_dft.as_secs_f64() / dt_fft.as_secs_f64()
        );
    }

    #[test]
    fn mel_sparse_matches_dense() {
        let n_mel = 128usize;
        let n_bins = N_FFT / 2 + 1;
        let (filt, spans, _, _, _) = mel_tables(n_mel);
        let mag: Vec<f32> = (0..n_bins).map(|k| ((k as f32) * 0.23).sin().abs() + 0.05).collect();
        for i in 0..n_mel {
            let dense = dot(&filt[i * n_bins..(i + 1) * n_bins], &mag);
            let (lo, hi) = spans[i];
            let row = &filt[i * n_bins + lo..i * n_bins + hi];
            let sparse = if hi - lo >= 8 {
                dot(row, &mag[lo..hi])
            } else {
                row.iter().zip(&mag[lo..hi]).map(|(w, m)| *w * *m).sum()
            };
            assert!((dense - sparse).abs() < 1e-6, "bin {i}: dense={dense} sparse={sparse}");
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn mel_filterbank_bench() {
        let n_mel = 128usize;
        let n_bins = N_FFT / 2 + 1;
        let (filt, spans, _, _, _) = mel_tables(n_mel);
        let mag: Vec<f32> = (0..n_bins).map(|k| ((k as f32) * 0.23).sin().abs() + 0.05).collect();
        let frames = 3000usize;
        let mut out = [0f32; 128];

        let t0 = std::time::Instant::now();
        for _ in 0..frames {
            for (i, o) in out.iter_mut().enumerate() {
                *o = dot(&filt[i * n_bins..(i + 1) * n_bins], &mag).max(1e-3).ln();
            }
            std::hint::black_box(&out);
        }
        let dt_dense = t0.elapsed();

        let t1 = std::time::Instant::now();
        for _ in 0..frames {
            for (i, o) in out.iter_mut().enumerate() {
                let (lo, hi) = spans[i];
                let row = &filt[i * n_bins + lo..i * n_bins + hi];
                let s = if hi - lo >= 8 {
                    dot(row, &mag[lo..hi])
                } else {
                    row.iter().zip(&mag[lo..hi]).map(|(w, m)| *w * *m).sum()
                };
                *o = s.max(1e-3).ln();
            }
            std::hint::black_box(&out);
        }
        let dt_sparse = t1.elapsed();
        println!(
            "audio_gemma 30s (3000 frames) mel filterbank: dense={:.2} ms, sparse={:.2} ms ({:.1}x)",
            dt_dense.as_secs_f64() * 1e3,
            dt_sparse.as_secs_f64() * 1e3,
            dt_dense.as_secs_f64() / dt_sparse.as_secs_f64()
        );
    }
}
