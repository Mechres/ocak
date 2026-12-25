//! Whisper speech to text (GGUF architecture `whisper`, all sizes): 30 s windows, a transformer encoder and a decoder with
//! cross attention that writes text and timestamp tokens. The windows, the timestamp rules and the fallback to higher
//! temperatures follow OpenAI's reference. A CPU decoder and a Vulkan one behind the same small interface.

use crate::asr::{gelu_erf, log_mel_frames};
use crate::audio_enc::{add, apply, lin, softmax, AudioEncoder, Norm};
use crate::exec::EngineError;
use crate::vision_gemma::{Lin, LinW};
use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const EPS: f32 = 1e-5;
/// Mel frames of one window (30 s); the encoder halves them.
const FRAMES: usize = 3000;
/// Seconds per timestamp step.
const TS_STEP: f32 = 0.02;

/// A stretch of speech with its place in the recording, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrSegment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    /// ISO 639-1 code, when the model tells.
    pub language: Option<String>,
    pub segments: Vec<AsrSegment>,
    /// Length of the recording in seconds.
    pub duration: f32,
}

struct DecBlock {
    ln_self: Norm,
    sa: [Lin; 4],
    ln_cross: Norm,
    ca: [Lin; 4],
    ln_ffn: Norm,
    up: Lin,
    down: Lin,
}

/// A 1-D convolution of width 3 as a matrix over unfolded inputs: row = `[kx][c_in]`, padded to a multiple of 32.
struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    k: usize,
    m: usize,
    stride: usize,
}

impl Conv {
    fn load(g: &GgufFile, base: &str, c_in: usize, m: usize, stride: usize) -> Result<Self, EngineError> {
        let w = f32s(g, &format!("{base}.weight"), 3 * c_in * m)?;
        let b = f32s(g, &format!("{base}.bias"), m)?;
        let k = (3 * c_in).next_multiple_of(32);
        let mut p = vec![0f32; k * m];
        for oc in 0..m {
            for ic in 0..c_in {
                for kx in 0..3 {
                    p[oc * k + kx * c_in + ic] = w[(oc * c_in + ic) * 3 + kx];
                }
            }
        }
        Ok(Self {
            w: p,
            b,
            c_in,
            k,
            m,
            stride,
        })
    }

    /// Unfolds `x` (`[n][c_in]`, one row of zeros assumed on each side) into `[n / stride][k]`.
    fn unfold(&self, x: &[f32], n: usize) -> Vec<f32> {
        let c = self.c_in;
        let mut y = vec![0f32; n.div_ceil(self.stride) * self.k];
        y.par_chunks_mut(self.k).enumerate().for_each(|(i, row)| {
            for kx in 0..3 {
                if let Some(t) = (i * self.stride + kx).checked_sub(1).filter(|t| *t < n) {
                    row[kx * c..(kx + 1) * c].copy_from_slice(&x[t * c..(t + 1) * c]);
                }
            }
        });
        y
    }

    /// Convolution, bias and GELU on the CPU.
    fn run(&self, x: &[f32], n: usize) -> Vec<f32> {
        let u = self.unfold(x, n);
        let rows = n.div_ceil(self.stride);
        let mut y = vec![0f32; rows * self.m];
        ocak_cpu::gemv::gemm(GgmlType::F32, bytemuck::cast_slice(&self.w), &u, &mut y, self.k, self.m, rows);
        y.par_chunks_mut(self.m).for_each(|r| {
            for (v, b) in r.iter_mut().zip(&self.b) {
                *v = gelu_erf(*v + b);
            }
        });
        y
    }
}

/// The weights and settings; everything the CPU path needs.
pub struct WhisperModel {
    g: Arc<GgufFile>,
    n_mel: usize,
    /// Encoder positions of one window (1500).
    n_ctx: usize,
    /// Decoder positions (448).
    n_text: usize,
    n_vocab: usize,
    d: usize,
    n_head: usize,
    conv0: Conv,
    conv1: Conv,
    enc_pos: Vec<f32>,
    enc: AudioEncoder,
    enc_norm: Norm,
    embd: TensorInfo,
    dec_pos: Vec<f32>,
    dec: Vec<DecBlock>,
    dec_norm: Norm,
    tok: ocak_tok::Tokenizer,
    sot: u32,
    eot: u32,
    transcribe: u32,
    no_ts: u32,
    /// Language codes in token order, from `sot + 1` on; empty for the English-only models.
    langs: Vec<String>,
    suppress: Vec<u32>,
    suppress_begin: Vec<u32>,
}

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("whisper: {}", m.into()))
}

fn f32s(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing {name}")))?;
    let v = g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))?;
    if v.len() != len {
        return Err(bad(format!("{name} has {} values, expected {len}", v.len())));
    }
    Ok(v)
}

impl WhisperModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if g.architecture() != Some("whisper") {
            return Err(bad("not a Whisper model"));
        }
        let num = |k: &str| {
            g.get_u64(&format!("stt.whisper.{k}"))
                .map(|v| v as usize)
                .filter(|v| (1..1 << 20).contains(v))
                .ok_or_else(|| bad(format!("missing or odd stt.whisper.{k}")))
        };
        let (d, n_head, d_ff) = (num("encoder.d_model")?, num("encoder.n_heads")?, num("encoder.ffn_dim")?);
        let (n_mel, n_ctx) = (num("encoder.num_mel_bins")?, num("encoder.max_source_positions")?);
        let (n_text, n_vocab) = (num("decoder.max_target_positions")?, num("decoder.vocab_size")?);
        if num("decoder.d_model")? != d || num("decoder.n_heads")? != n_head || 2 * n_ctx != FRAMES || !(16..=2048).contains(&n_text) {
            return Err(bad("unexpected encoder / decoder sizes"));
        }
        let names = [
            "norm_attn",
            "attn.q",
            "attn.k",
            "attn.v",
            "attn.out",
            "norm_ffn",
            "ffn.fc1",
            "ffn.fc2",
        ];
        let enc = AudioEncoder::load(Arc::clone(&g), "enc.blocks", names, num("encoder.n_layers")?, d, d_ff, n_head, EPS)?;
        let dec_ff = num("decoder.ffn_dim")?;
        let n_dec = num("decoder.n_layers")?;
        if n_dec > 256 {
            return Err(bad("too many decoder layers"));
        }
        let dec = (0..n_dec)
            .map(|i| {
                let p = |s: &str| format!("dec.blocks.{i}.{s}");
                let attn = |a: &str| -> Result<[Lin; 4], EngineError> {
                    let l = |s: &str| lin(&g, &p(&format!("{a}.{s}")), d, d);
                    Ok([l("q")?, l("k")?, l("v")?, l("out")?])
                };
                Ok(DecBlock {
                    ln_self: Norm::load(&g, &p("norm_self"), d)?,
                    sa: attn("self_attn")?,
                    ln_cross: Norm::load(&g, &p("norm_cross"), d)?,
                    ca: attn("cross_attn")?,
                    ln_ffn: Norm::load(&g, &p("norm_ffn"), d)?,
                    up: lin(&g, &p("ffn.fc1"), d, dec_ff)?,
                    down: lin(&g, &p("ffn.fc2"), dec_ff, d)?,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let head = lin(&g, "dec.token_embd", d, n_vocab)?;
        let LinW::Gguf(embd) = head.w else {
            return Err(bad("token embedding"));
        };
        let tok = ocak_tok::Tokenizer::from_gguf(&g).map_err(|e| bad(e.to_string()))?;
        let id = |k: &str| -> Result<u32, EngineError> {
            g.get_u64(k)
                .filter(|v| (*v as usize) < n_vocab)
                .map(|v| v as u32)
                .ok_or_else(|| bad(format!("missing {k}")))
        };
        let sot = id("stt.whisper.sot_token_id")?;
        let translate = id("stt.whisper.translate_token_id")?;
        let no_ts = id("stt.whisper.no_timestamps_token_id")?;
        // The multilingual models have 51865 tokens or more. Their languages sit between `sot` and the task tokens.
        let langs = if n_vocab >= 51865 && translate > sot {
            (sot + 1..translate)
                .map(|t| tok.token_text(t).unwrap_or("").trim_matches(['<', '|', '>']).to_string())
                .collect()
        } else {
            Vec::new()
        };
        let list = |k: &str| -> Vec<u32> {
            g.ints(k)
                .map(|v| v.iter().filter(|t| (0..n_vocab as i64).contains(t)).map(|t| *t as u32).collect())
                .unwrap_or_default()
        };
        if no_ts as usize + 2 > n_vocab || no_ts <= sot {
            return Err(bad("no timestamp tokens"));
        }
        Ok(Self {
            conv0: Conv::load(&g, "enc.conv.0", n_mel, d, 1)?,
            conv1: Conv::load(&g, "enc.conv.1", d, d, 2).or_else(|_| Conv::load(&g, "enc.conv.2", d, d, 2))?,
            enc_pos: f32s(&g, "enc.pos_emb.weight", n_ctx * d)?,
            enc_norm: Norm::load(&g, "enc.final_norm", d)?,
            dec_pos: f32s(&g, "dec.pos_emb.weight", n_text * d)?,
            dec_norm: Norm::load(&g, "dec.final_norm", d)?,
            eot: id("tokenizer.ggml.eos_token_id")?,
            transcribe: id("stt.whisper.transcribe_token_id")?,
            suppress: list("stt.whisper.suppress_tokens"),
            suppress_begin: list("stt.whisper.begin_suppress_tokens"),
            n_mel,
            n_ctx,
            n_text,
            n_vocab,
            d,
            n_head,
            enc,
            embd,
            dec,
            tok,
            sot,
            no_ts,
            langs,
            g,
        })
    }

    /// Languages the model transcribes (ISO 639-1 codes); empty for the English-only models.
    pub fn languages(&self) -> &[String] {
        &self.langs
    }

    /// Token embedding plus position.
    fn embed(&self, token: u32, pos: usize) -> Vec<f32> {
        let rb = self.embd.row_bytes();
        let raw = &self.g.tensor_data(&self.embd)[token as usize * rb..][..rb];
        let mut x = vec![0f32; self.d];
        ocak_gguf::quant::dequantize_row(self.embd.ty, raw, &mut x, self.d);
        add(&mut x, &self.dec_pos[pos * self.d..(pos + 1) * self.d]);
        x
    }
}

/// One 30 s window at a time: `encode` it, then feed tokens and get the logits after each.
trait Runner {
    fn encode(&mut self, m: &WhisperModel, mel: &[f32]) -> Result<(), EngineError>;
    /// `pos` 0 starts a new text for the encoded window.
    fn step(&mut self, m: &WhisperModel, token: u32, pos: usize) -> Result<Vec<f32>, EngineError>;
}

#[derive(Default)]
struct CpuRunner {
    /// Per layer: keys and values of the encoder output and of the tokens so far.
    cross: Vec<[Vec<f32>; 2]>,
    own: Vec<[Vec<f32>; 2]>,
}

fn attend(q: &[f32], k: &[f32], v: &[f32], n_head: usize) -> Vec<f32> {
    let d = q.len();
    let (n, hd) = (k.len() / d, d / n_head);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; d];
    out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
        let r = h * hd..(h + 1) * hd;
        let mut s: Vec<f32> = (0..n)
            .map(|t| q[r.clone()].iter().zip(&k[t * d..][r.clone()]).map(|(a, b)| a * b).sum())
            .collect();
        softmax(&mut s, scale);
        for (t, w) in s.iter().enumerate() {
            for (x, y) in o.iter_mut().zip(&v[t * d..][r.clone()]) {
                *x += w * y;
            }
        }
    });
    out
}

impl Runner for CpuRunner {
    fn encode(&mut self, m: &WhisperModel, mel: &[f32]) -> Result<(), EngineError> {
        let h = m.conv0.run(mel, FRAMES);
        let mut h = m.conv1.run(&h, FRAMES);
        add(&mut h, &m.enc_pos);
        let h = m.enc_norm.rows(&m.enc.run(h, m.n_ctx), EPS);
        self.cross = m
            .dec
            .iter()
            .map(|b| [apply(&b.ca[1], &m.g, &h, m.n_ctx), apply(&b.ca[2], &m.g, &h, m.n_ctx)])
            .collect();
        Ok(())
    }

    fn step(&mut self, m: &WhisperModel, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        if pos == 0 {
            self.own = vec![Default::default(); m.dec.len()];
        }
        let mut x = m.embed(token, pos);
        for (i, b) in m.dec.iter().enumerate() {
            let h = b.ln_self.rows(&x, EPS);
            let own = &mut self.own[i];
            own[0].extend(apply(&b.sa[1], &m.g, &h, 1));
            own[1].extend(apply(&b.sa[2], &m.g, &h, 1));
            let a = attend(&apply(&b.sa[0], &m.g, &h, 1), &own[0], &own[1], m.n_head);
            add(&mut x, &apply(&b.sa[3], &m.g, &a, 1));
            let h = b.ln_cross.rows(&x, EPS);
            let a = attend(&apply(&b.ca[0], &m.g, &h, 1), &self.cross[i][0], &self.cross[i][1], m.n_head);
            add(&mut x, &apply(&b.ca[3], &m.g, &a, 1));
            let mut u = apply(&b.up, &m.g, &b.ln_ffn.rows(&x, EPS), 1);
            u.iter_mut().for_each(|v| *v = gelu_erf(*v));
            add(&mut x, &apply(&b.down, &m.g, &u, 1));
        }
        let x = m.dec_norm.rows(&x, EPS);
        let mut y = vec![0f32; m.n_vocab];
        ocak_cpu::gemv::gemv(m.embd.ty, m.g.tensor_data(&m.embd), &x, &mut y, m.d, m.n_vocab);
        Ok(y)
    }
}

#[cfg(feature = "vulkan")]
mod vk {
    use super::*;
    use crate::audio_enc::vk::{lin, unfolded_conv, AudioEncoderVk, VNorm, PAD_ELEMS};
    use crate::vision_gemma_vk::{be, up_lin, up_vec, VLin};
    use ocak_vk::{Buffer, Recorder, VkContext};

    struct VConv {
        w: Buffer,
        b: Buffer,
    }

    struct VDec {
        ln_self: VNorm,
        sa: [VLin; 4],
        ln_cross: VNorm,
        ca: [VLin; 4],
        ln_ffn: VNorm,
        up: VLin,
        down: VLin,
        /// Keys and values of the tokens so far, then of the encoder output.
        kv: [Buffer; 4],
    }

    /// Working buffers of one decoder step.
    struct Work {
        x: Buffer,
        xn: Buffer,
        q: Buffer,
        attn: Buffer,
        o: Buffer,
        up: Buffer,
        logits: Buffer,
    }

    pub(super) struct VkRunner {
        ctx: Arc<VkContext>,
        convs: [VConv; 2],
        enc: AudioEncoderVk,
        enc_norm: VNorm,
        dec: Vec<VDec>,
        dec_norm: VNorm,
        head: VLin,
        w: Work,
    }

    impl VkRunner {
        pub fn new(m: &WhisperModel) -> Result<Self, EngineError> {
            if m.d / m.n_head > 64 || m.n_ctx > 2048 {
                return Err(bad("sizes that the GPU decoder does not take"));
            }
            let ctx = VkContext::new_light().map_err(be)?;
            let conv = |c: &Conv| -> Result<VConv, EngineError> {
                Ok(VConv {
                    w: up_vec(&ctx, &c.w)?,
                    b: up_vec(&ctx, &c.b)?,
                })
            };
            let mk = |n: usize| ctx.create_device_buffer((n.max(1) * 4) as u64).map_err(be);
            let four = |l: &[Lin; 4]| -> Result<[VLin; 4], EngineError> {
                let u = |i: usize| up_lin(&ctx, &m.g, &[&l[i]], false, false);
                Ok([u(0)?, u(1)?, u(2)?, u(3)?])
            };
            let mut dec = Vec::with_capacity(m.dec.len());
            for b in &m.dec {
                if b.up.b.is_none() {
                    return Err(bad("FFN without a bias"));
                }
                let (t, c) = (m.n_text * m.d, m.n_ctx * m.d + PAD_ELEMS);
                dec.push(VDec {
                    ln_self: VNorm::new(&ctx, &b.ln_self)?,
                    sa: four(&b.sa)?,
                    ln_cross: VNorm::new(&ctx, &b.ln_cross)?,
                    ca: four(&b.ca)?,
                    ln_ffn: VNorm::new(&ctx, &b.ln_ffn)?,
                    up: up_lin(&ctx, &m.g, &[&b.up], false, false)?,
                    down: up_lin(&ctx, &m.g, &[&b.down], false, false)?,
                    kv: [mk(t)?, mk(t)?, mk(c)?, mk(c)?],
                });
            }
            let ffn = dec.first().map_or(1, |b| b.up.m as usize);
            let head = Lin {
                w: LinW::Gguf(m.embd.clone()),
                b: None,
                clamp: None,
            };
            Ok(Self {
                convs: [conv(&m.conv0)?, conv(&m.conv1)?],
                enc: AudioEncoderVk::new(&ctx, &m.enc)?,
                enc_norm: VNorm::new(&ctx, &m.enc_norm)?,
                dec,
                dec_norm: VNorm::new(&ctx, &m.dec_norm)?,
                head: up_lin(&ctx, &m.g, &[&head], false, false)?,
                w: Work {
                    x: mk(m.d)?,
                    xn: mk(m.d)?,
                    q: mk(m.d)?,
                    attn: mk(m.d)?,
                    o: mk(m.d)?,
                    up: mk(ffn)?,
                    logits: mk(m.n_vocab + 256)?,
                },
                ctx,
            })
        }

        fn conv(&self, c: &Conv, v: &VConv, x: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
            unfolded_conv(&self.ctx, &v.w, &v.b, &c.unfold(x, n), c.k, c.m)
        }
    }

    impl Runner for VkRunner {
        fn encode(&mut self, m: &WhisperModel, mel: &[f32]) -> Result<(), EngineError> {
            let h = self.conv(&m.conv0, &self.convs[0], mel, FRAMES)?;
            let mut h = self.conv(&m.conv1, &self.convs[1], &h, FRAMES)?;
            add(&mut h, &m.enc_pos);
            let h = self.enc.run(&h, m.n_ctx)?;
            let mk = || self.ctx.create_device_buffer(((m.n_ctx * m.d + PAD_ELEMS) * 4) as u64).map_err(be);
            let (x, xn) = (mk()?, mk()?);
            self.ctx.upload(&x, 0, bytemuck::cast_slice(&h)).map_err(be)?;
            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            self.enc_norm.run(&mut rec, &x, &xn, m.d as u32, m.n_ctx as u32, EPS);
            for b in &self.dec {
                for i in 0..2 {
                    lin(&mut rec, &b.ca[1 + i], &xn, &b.kv[2 + i], 0, m.n_ctx as u32, false);
                }
            }
            rec.finish_and_wait().map_err(be)
        }

        fn step(&mut self, m: &WhisperModel, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
            let (d, hd, w) = (m.d as u32, (m.d / m.n_head) as u32, &self.w);
            let scale = 1.0 / (hd as f32).sqrt();
            self.ctx.upload(&w.x, 0, bytemuck::cast_slice(&m.embed(token, pos))).map_err(be)?;
            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            let attend = |rec: &mut Recorder<'_>, k: &Buffer, v: &Buffer, n: u32, out: &VLin| {
                rec.attention_one(&w.q, k, v, &w.attn, n, d, hd, scale);
                rec.barrier();
                lin(rec, out, &w.attn, &w.o, 0, 1, false);
                rec.add(&w.x, 0, &w.o, 0, d);
                rec.barrier();
            };
            for b in &self.dec {
                b.ln_self.run(&mut rec, &w.x, &w.xn, d, 1, EPS);
                let at = (pos * m.d) as u64;
                lin(&mut rec, &b.sa[0], &w.xn, &w.q, 0, 1, false);
                lin(&mut rec, &b.sa[1], &w.xn, &b.kv[0], at, 1, false);
                lin(&mut rec, &b.sa[2], &w.xn, &b.kv[1], at, 1, false);
                attend(&mut rec, &b.kv[0], &b.kv[1], pos as u32 + 1, &b.sa[3]);
                b.ln_cross.run(&mut rec, &w.x, &w.xn, d, 1, EPS);
                lin(&mut rec, &b.ca[0], &w.xn, &w.q, 0, 1, false);
                attend(&mut rec, &b.kv[2], &b.kv[3], m.n_ctx as u32, &b.ca[3]);
                b.ln_ffn.run(&mut rec, &w.x, &w.xn, d, 1, EPS);
                lin(&mut rec, &b.up, &w.xn, &w.up, 0, 1, true);
                lin(&mut rec, &b.down, &w.up, &w.o, 0, 1, false);
                rec.add(&w.x, 0, &w.o, 0, d);
                rec.barrier();
            }
            self.dec_norm.run(&mut rec, &w.x, &w.xn, d, 1, EPS);
            lin(&mut rec, &self.head, &w.xn, &w.logits, 0, 1, false);
            let mut y = vec![0f32; m.n_vocab];
            rec.finish_and_read(&mut [(&w.logits, 0, bytemuck::cast_slice_mut(&mut y))])
                .map_err(be)?;
            Ok(y)
        }
    }
}

pub struct WhisperEngine {
    pub model: WhisperModel,
    run: Box<dyn Runner + Send>,
    backend: &'static str,
}

/// What came out of one window.
struct Window {
    tokens: Vec<u32>,
    avg_logprob: f32,
    no_speech: f32,
    looping: bool,
}

/// Whether a text repeats itself: Whisper's usual failure on music, noise and silence. OpenAI looks at how well the text
/// compresses; the share of different token triples says the same.
fn is_looping(t: &[u32]) -> bool {
    if t.len() < 32 {
        return false;
    }
    let all = t.len() - 2;
    let distinct: std::collections::HashSet<&[u32]> = t.windows(3).collect();
    (distinct.len() as f32) < 0.4 * all as f32
}

/// Nothing louder than -66 dB: speech models write "Thank you." for that.
pub(crate) fn is_silent(x: &[f32]) -> bool {
    x.iter().all(|v| v.abs() < 5e-4)
}

/// `log(sum(exp(x)))` over finite values.
fn log_sum_exp(x: &[f32]) -> f32 {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    if m == f32::NEG_INFINITY {
        return m;
    }
    m + x.iter().map(|v| (v - m).exp()).sum::<f32>().ln()
}

/// Splits the tokens of a window into segments. Returns them with times relative to the window and how many seconds of
/// the window are done: the next one starts after the last complete segment.
fn split_segments(tokens: &[u32], ts0: u32, window: f32) -> (Vec<(f32, f32, Vec<u32>)>, f32) {
    let time = |t: u32| (t - ts0) as f32 * TS_STEP;
    let (mut out, mut text, mut start) = (Vec::new(), Vec::new(), 0f32);
    let mut last_end = None;
    let mut closed = true;
    for &t in tokens {
        if t < ts0 {
            text.push(t);
            closed = false;
        } else if text.is_empty() {
            start = time(t);
        } else {
            out.push((start, time(t), std::mem::take(&mut text)));
            last_end = Some(time(t));
            start = time(t);
            closed = true;
        }
    }
    if !closed {
        // The text goes on past the last timestamp. After a complete segment, the next window starts there and hears the
        // rest again; without one, the text is all there is.
        match last_end {
            Some(e) if e > 0.0 => return (out, e),
            _ => out.push((start, window, text)),
        }
        return (out, window);
    }
    // Two timestamps at the end: speech goes on, and the next window starts there. A single one: nothing follows it.
    let n = tokens.len();
    let pair = n >= 2 && tokens[n - 1] >= ts0 && tokens[n - 2] >= ts0;
    match last_end {
        Some(e) if pair && e > 0.0 => (out, e.min(window)),
        _ => (out, window),
    }
}

impl WhisperEngine {
    /// Loads a model for `vulkan` or the CPU. Without a usable GPU it runs on the CPU.
    pub fn load(path: impl AsRef<Path>, vulkan: bool) -> Result<Self, EngineError> {
        let model = WhisperModel::load(path)?;
        #[cfg(feature = "vulkan")]
        if vulkan {
            match vk::VkRunner::new(&model) {
                Ok(r) => {
                    return Ok(Self {
                        model,
                        run: Box::new(r),
                        backend: "vulkan",
                    })
                }
                Err(e) => eprintln!("[whisper] no GPU ({e}), running on the CPU"),
            }
        }
        let _ = vulkan;
        Ok(Self {
            model,
            run: Box::new(CpuRunner::default()),
            backend: "cpu",
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend
    }

    /// Transcribes 16 kHz mono samples. `language`: an ISO 639-1 code, or None to detect it.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<Transcript, EngineError> {
        let duration = samples.len() as f32 / 16000.0;
        let mut out = Transcript {
            duration,
            ..Default::default()
        };
        let mut lang = match language.map(|l| l.trim().to_ascii_lowercase()).filter(|l| !l.is_empty()) {
            Some(l) if self.model.langs.is_empty() && l == "en" => None,
            Some(l) => match self.model.langs.iter().position(|x| *x == l) {
                Some(i) => Some(self.model.sot + 1 + i as u32),
                None => return Err(EngineError::Context(format!("this model does not know the language `{l}`"))),
            },
            None => None,
        };
        let n_frames = samples.len() / 160;
        if n_frames == 0 {
            return Ok(out);
        }
        let mel = self.log_mel(samples);
        let nm = self.model.n_mel;
        let mut seek = 0usize;
        // The last bit of a long recording (under a second) is silence to the model, which then makes things up.
        while seek < n_frames && (seek == 0 || seek + 100 <= n_frames) {
            let len = (n_frames - seek).min(FRAMES);
            if is_silent(&samples[seek * 160..((seek + len) * 160).min(samples.len())]) {
                seek += len;
                continue;
            }
            let mut win = mel[seek * nm..(seek + FRAMES).min(mel.len() / nm) * nm].to_vec();
            win.resize(FRAMES * nm, *mel.last().unwrap_or(&0.0));
            self.run.encode(&self.model, &win)?;
            if lang.is_none() && !self.model.langs.is_empty() {
                let l = self.run.step(&self.model, self.model.sot, 0)?;
                let first = self.model.sot as usize + 1;
                let best = argmax(&l[first..first + self.model.langs.len()]);
                lang = Some((first + best) as u32);
            }
            let w = self.window(lang, len as f32 / 100.0, seek as u64)?;
            let off = seek as f32 / 100.0;
            let window_s = len as f32 / 100.0;
            // Neither speech nor a text the model believes in.
            if w.looping || (w.no_speech > 0.6 && w.avg_logprob < -1.0) {
                seek += len;
                continue;
            }
            let (segs, done) = split_segments(&w.tokens, self.model.no_ts + 1, window_s);
            for (a, b, t) in segs {
                let text = self.model.tok.decode(&t);
                if !text.trim().is_empty() {
                    out.text.push_str(&text);
                    out.segments.push(AsrSegment {
                        start: (off + a).min(duration),
                        end: (off + b).min(duration),
                        text: text.trim().to_string(),
                    });
                }
            }
            seek += ((done * 100.0).round() as usize).clamp(1, len);
        }
        out.text = out.text.trim().to_string();
        out.language = match lang {
            Some(l) => self.model.langs.get((l - self.model.sot - 1) as usize).cloned(),
            None => Some("en".into()),
        };
        Ok(out)
    }

    /// `[frames][n_mel]`, 30 s longer than the recording, scaled the way Whisper was trained.
    fn log_mel(&self, samples: &[f32]) -> Vec<f32> {
        let mut x = samples.to_vec();
        x.resize(samples.len() + FRAMES * 160, 0.0);
        let frames = log_mel_frames(&x, self.model.n_mel);
        let max = frames
            .par_iter()
            .map(|f| f.iter().fold(f32::MIN, |a, b| a.max(*b)))
            .reduce(|| f32::MIN, f32::max);
        let n = x.len() / 160;
        frames
            .into_iter()
            .take(n)
            .flat_map(|f| f.into_iter().map(move |v| (v.max(max - 8.0) + 4.0) / 4.0))
            .collect()
    }

    /// Writes the text of the encoded window, again with a higher temperature when it repeats itself or is unlikely.
    fn window(&mut self, lang: Option<u32>, seconds: f32, seed: u64) -> Result<Window, EngineError> {
        let mut best: Option<Window> = None;
        for t in [0.0f32, 0.2, 0.4, 0.6, 0.8, 1.0] {
            let w = self.decode(lang, seconds, t, seed)?;
            let silent = w.no_speech > 0.6 && w.avg_logprob < -1.0;
            let good = (!w.looping && w.avg_logprob >= -1.0) || silent;
            if good {
                return Ok(w);
            }
            if best
                .as_ref()
                .is_none_or(|b| (b.looping, -b.avg_logprob) > (w.looping, -w.avg_logprob))
            {
                best = Some(w);
            }
        }
        Ok(best.expect("at least one try"))
    }

    fn decode(&mut self, lang: Option<u32>, seconds: f32, temperature: f32, seed: u64) -> Result<Window, EngineError> {
        let m = &self.model;
        let ts0 = m.no_ts + 1;
        let mut prompt = vec![m.sot];
        if let Some(l) = lang {
            prompt.extend([l, m.transcribe]);
        }
        let mut no_speech = 0.0;
        let mut logits = Vec::new();
        for (i, t) in prompt.iter().enumerate() {
            logits = self.run.step(m, *t, i)?;
            if i == 0 {
                no_speech = (logits[m.no_ts as usize - 1] - log_sum_exp(&logits)).exp();
            }
        }
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ temperature.to_bits() as u64 | 1;
        let mut out: Vec<u32> = Vec::new();
        let (mut sum, mut looping) = (0f32, false);
        let last_ts = ts0 + (seconds / TS_STEP).ceil() as u32;
        // As in OpenAI's code, the text gets half of the decoder's positions.
        let limit = m.n_text / 2;
        loop {
            self.rules(&mut logits, &out, ts0, last_ts);
            let m = &self.model;
            let z = log_sum_exp(&logits);
            let next = if temperature == 0.0 {
                argmax(&logits)
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = (rng >> 40) as f32 / (1u64 << 24) as f32;
                sample(&logits, temperature, u)
            };
            sum += logits[next] - z;
            if next as u32 == m.eot {
                break;
            }
            out.push(next as u32);
            if out.len() >= limit {
                looping = is_looping(&out);
                break;
            }
            logits = self.run.step(m, next as u32, prompt.len() + out.len() - 1)?;
        }
        let text: Vec<u32> = out.iter().copied().filter(|t| *t < ts0).collect();
        Ok(Window {
            avg_logprob: sum / (out.len() + 1) as f32,
            looping: looping || is_looping(&text),
            tokens: out,
            no_speech,
        })
    }

    /// Masks the tokens that may not come next: special ones, and timestamps that are out of order (`ApplyTimestampRules`).
    fn rules(&self, l: &mut [f32], out: &[u32], ts0: u32, last_ts: u32) {
        const NO: f32 = f32::NEG_INFINITY;
        let m = &self.model;
        for t in &m.suppress {
            l[*t as usize] = NO;
        }
        l[m.sot as usize..ts0 as usize].fill(NO);
        if out.is_empty() {
            for t in &m.suppress_begin {
                l[*t as usize] = NO;
            }
            // The text starts with a timestamp within the first second.
            l[..ts0 as usize].fill(NO);
            let end = (ts0 as usize + 51).min(l.len());
            l[end..].fill(NO);
            return;
        }
        let is_ts = |i: usize| out.len().checked_sub(i).is_some_and(|j| out[j] >= ts0);
        if is_ts(1) {
            if out.len() < 2 || is_ts(2) {
                l[ts0 as usize..].fill(NO);
            } else {
                l[..m.eot as usize].fill(NO);
            }
        }
        if let Some(t) = out.iter().rev().find(|t| **t >= ts0) {
            // Never back in time; the end of a segment lies after its start.
            let low = if is_ts(1) && !is_ts(2) { *t } else { *t + 1 };
            l[ts0 as usize..(low as usize).min(m.n_vocab)].fill(NO);
        }
        let end = (last_ts as usize + 1).clamp(ts0 as usize, l.len());
        l[end..].fill(NO);
        // A timestamp comes next when all of them together are more likely than any single text token.
        let best = l[..ts0 as usize].iter().fold(NO, |a, b| a.max(*b));
        if log_sum_exp(&l[ts0 as usize..]) > best {
            l[..ts0 as usize].fill(NO);
        }
    }
}

fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[b] {
            b = i;
        }
    }
    b
}

fn sample(l: &[f32], temperature: f32, u: f32) -> usize {
    let scaled: Vec<f32> = l.iter().map(|v| v / temperature).collect();
    let z = log_sum_exp(&scaled);
    let mut c = 0f32;
    for (i, v) in scaled.iter().enumerate() {
        c += (v - z).exp();
        if c > u {
            return i;
        }
    }
    argmax(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_and_where_the_next_window_starts() {
        let ts = |s: f32| 1000 + (s / TS_STEP).round() as u32;
        // Two complete segments, speech goes on: the next window starts at the last timestamp.
        let (s, done) = split_segments(&[ts(0.0), 1, 2, ts(4.0), ts(4.0), 3, ts(9.0), ts(9.0)], 1000, 30.0);
        assert_eq!(s, vec![(0.0, 4.0, vec![1, 2]), (4.0, 9.0, vec![3])]);
        assert_eq!(done, 9.0);
        // One timestamp at the end: the rest of the window is silent.
        let (s, done) = split_segments(&[ts(0.0), 1, ts(4.0)], 1000, 30.0);
        assert_eq!((s.len(), done), (1, 30.0));
        // An unfinished segment is heard again.
        let (s, done) = split_segments(&[ts(0.0), 1, ts(4.0), ts(4.0), 2, 3], 1000, 30.0);
        assert_eq!((s.len(), done), (1, 4.0));
        // Text without an end, and nothing at all.
        assert_eq!(split_segments(&[ts(1.0), 7], 1000, 12.0), (vec![(1.0, 12.0, vec![7])], 12.0));
        assert_eq!(split_segments(&[], 1000, 12.0), (vec![], 12.0));
    }

    #[test]
    fn repetition_is_noticed() {
        let normal: Vec<u32> = (0..100).map(|i| i * 7 % 83).collect();
        assert!(!is_looping(&normal));
        let looped: Vec<u32> = (0..100).map(|i| i % 5).collect();
        assert!(is_looping(&looped) && !is_looping(&looped[..20]));
    }
    /// The GPU encoder and decoder give the CPU's numbers (a model in `OCAK_TEST_WHISPER_MODEL`).
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "needs a Whisper model"]
    fn gpu_matches_cpu() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let m = WhisperModel::load(std::env::var("OCAK_TEST_WHISPER_MODEL").unwrap()).unwrap();
        // Three seconds of moving tones, then silence.
        let mel: Vec<f32> = (0..FRAMES * m.n_mel)
            .map(|i| {
                let (t, b) = (i / m.n_mel, i % m.n_mel);
                if t < 300 && (b + t / 10) % 23 < 4 {
                    1.0
                } else {
                    -0.6
                }
            })
            .collect();
        let mut gpu = vk::VkRunner::new(&m).unwrap();
        let mut cpu = CpuRunner::default();
        let t = std::time::Instant::now();
        gpu.encode(&m, &mel).unwrap();
        let tg = t.elapsed();
        cpu.encode(&m, &mel).unwrap();
        eprintln!("encode: GPU {tg:?}, CPU {:?}", t.elapsed() - tg);
        for (i, tok) in [m.sot, m.sot + 1, m.transcribe, m.no_ts + 1, 440, 1000, 5000]
            .into_iter()
            .enumerate()
        {
            let t = std::time::Instant::now();
            let a = gpu.step(&m, tok, i).unwrap();
            let tg = t.elapsed();
            let b = cpu.step(&m, tok, i).unwrap();
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (x, y) in a.iter().zip(&b) {
                ab += (*x * *y) as f64;
                aa += (*x * *x) as f64;
                bb += (*y * *y) as f64;
            }
            let cos = ab / (aa.sqrt() * bb.sqrt());
            eprintln!(
                "step {i}: cosine {cos:.6}, top {} / {}, GPU {tg:?}, CPU {:?}",
                argmax(&a),
                argmax(&b),
                t.elapsed() - tg
            );
            // Both sides quantize activations to 8 bits in their own way, which costs a few digits.
            assert!(cos > 0.99, "step {i}: {cos}");
        }
    }
}
