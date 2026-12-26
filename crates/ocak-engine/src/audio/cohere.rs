//! Cohere Transcribe 2.0 speech to text (GGUF architecture `cohere_v2`, also the nano): a conformer encoder and a small
//! decoder with cross attention that writes plain text. Sentence times come from aligning that text with the encoder's
//! CTC head. A CPU decoder and a Vulkan one behind the same small interface.

use super::asr::{is_looping, is_silent, piece_bytes, sentences, split_at_pauses, AsrSegment, Transcript};
use super::conformer::{f32s, norm_rope, silu, Conformer, Norm, Settings, FRAME_S};
use super::encoder::{add, apply, lin, softmax};
use crate::exec::EngineError;
use crate::vision_gemma::{Lin, LinW};
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// Longest piece of a recording that is transcribed at once; the model was trained on up to 35 s.
const MAX_PIECE_S: usize = 30;
const MAX_POSITIONS: usize = MAX_PIECE_S * 25 / 2 + 2;

struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    qn: Vec<f32>,
    kn: Vec<f32>,
}

struct Block {
    n_self: Norm,
    own: Attn,
    n_cross: Norm,
    cross: Attn,
    n_ff: Norm,
    gate: Lin,
    up: Lin,
    down: Lin,
}

/// The weights and settings; everything the CPU path needs.
struct Model {
    g: Arc<GgufFile>,
    enc: Conformer,
    enc_d: usize,
    enc_norm: Norm,
    bridge: Lin,
    d: usize,
    head_dim: usize,
    /// Width of the keys and values of the self attention (fewer heads than queries).
    kd: usize,
    eps: f32,
    theta: f32,
    blocks: Vec<Block>,
    norm: Norm,
    embd: TensorInfo,
    n_vocab: usize,
    n_text: usize,
    eos: u32,
    prefix: Vec<u32>,
    style: u32,
    auto_language: u32,
    languages: Vec<(String, u32)>,
    /// Bytes of every token; empty for control tokens.
    pieces: Vec<Vec<u8>>,
    /// CTC class of every token (negative: none), the blank class, and the head.
    labels: Vec<i64>,
    blank: usize,
    ctc: (Vec<f32>, Vec<f32>),
}

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("cohere transcribe: {}", m.into()))
}

impl Model {
    fn load(path: &Path) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let num = |k: &str| {
            g.get_u64(&format!("stt.cohere_v2.{k}"))
                .map(|v| v as usize)
                .filter(|v| (1..1 << 20).contains(v))
                .ok_or_else(|| bad(format!("missing or odd stt.cohere_v2.{k}")))
        };
        let float = |k: &str, or: f32| g.get_f64(&format!("stt.cohere_v2.{k}")).map_or(or, |v| v as f32);
        if num("encoder.subsampling_factor")? != 8 || g.get_u64("stt.frontend.n_fft") != Some(512) {
            return Err(bad("unexpected input settings"));
        }
        let eps = 2.441_406_2e-10;
        let (enc_d, enc_layers) = (num("encoder.d_model")?, num("encoder.n_layers")?);
        let tap = num("ts.ctc.layer")?;
        if tap >= enc_layers {
            return Err(bad("the CTC head reads a layer that is not there"));
        }
        let enc = Conformer::load(
            Arc::clone(&g),
            Settings {
                n_layers: enc_layers,
                d: enc_d,
                n_head: num("encoder.n_heads")?,
                d_ff: num("encoder.d_ff")?,
                taps: num("encoder.conv_kernel")?,
                channels: num("encoder.subsampling_channels")?,
                n_mel: num("encoder.num_mel_bins")?,
                eps: float("encoder.rms_norm_eps", eps),
                sub_silu: true,
                rope_theta: Some(float("encoder.rope_theta", 10000.0)),
                tap: Some(tap),
            },
        )?;
        let (d, d_ff, n_vocab) = (num("decoder.d_model")?, num("decoder.d_ff")?, num("decoder.vocab_size")?);
        let (heads, kv_heads, head_dim) = (num("decoder.n_heads")?, num("decoder.n_kv_heads")?, num("decoder.head_dim")?);
        let (n_layers, n_text) = (num("decoder.n_layers")?, num("generation.max_length")?);
        if heads.checked_mul(head_dim) != Some(d)
            || !heads.is_multiple_of(kv_heads)
            || num("decoder.cross_n_heads")? != heads
            || !head_dim.is_multiple_of(4)
            || head_dim > 128
            || n_layers > 128
            || !(16..=2048).contains(&n_text)
        {
            return Err(bad("unexpected decoder sizes"));
        }
        let kd = kv_heads * head_dim;
        let blocks = (0..n_layers)
            .map(|i| {
                let p = |s: &str| format!("dec.blocks.{i}.{s}");
                let attn = |a: &str, kd: usize| -> Result<Attn, EngineError> {
                    let l = |s: &str, m: usize| lin(&g, &p(&format!("{a}.{s}")), d, m);
                    Ok(Attn {
                        q: l("q", d)?,
                        k: l("k", kd)?,
                        v: l("v", kd)?,
                        o: l("out", d)?,
                        qn: f32s(&g, &p(&format!("{a}.q_norm.weight")), head_dim)?,
                        kn: f32s(&g, &p(&format!("{a}.k_norm.weight")), head_dim)?,
                    })
                };
                Ok(Block {
                    n_self: Norm::load(&g, &p("norm_self"), d)?,
                    own: attn("self_attn", kd)?,
                    n_cross: Norm::load(&g, &p("norm_cross"), d)?,
                    cross: attn("cross_attn", d)?,
                    n_ff: Norm::load(&g, &p("norm_ff"), d)?,
                    gate: lin(&g, &p("ffn.gate_proj"), d, d_ff)?,
                    up: lin(&g, &p("ffn.up_proj"), d, d_ff)?,
                    down: lin(&g, &p("ffn.down_proj"), d_ff, d)?,
                })
            })
            .collect::<Result<_, EngineError>>()?;
        let LinW::Gguf(embd) = lin(&g, "dec.embed.token", d, n_vocab)?.w else {
            return Err(bad("token embedding"));
        };
        let tokens = g.strings("tokenizer.ggml.tokens").ok_or_else(|| bad("no tokenizer"))?;
        let types = g.ints("tokenizer.ggml.token_type").ok_or_else(|| bad("no token types"))?;
        let labels = g
            .ints("stt.cohere_v2.ctc.token_to_label")
            .ok_or_else(|| bad("no CTC labels"))?
            .clone();
        let (classes, blank) = (num("ts.ctc.n_classes")?, num("ctc.blank_id")?);
        if tokens.len() != n_vocab
            || types.len() != n_vocab
            || labels.len() != n_vocab
            || blank >= classes
            || labels.iter().any(|l| *l >= classes as i64)
        {
            return Err(bad("the vocabulary does not fit the model"));
        }
        let pieces = tokens
            .iter()
            .zip(types)
            .map(|(t, ty)| if matches!(ty, 2 | 3) { Vec::new() } else { piece_bytes(t) })
            .collect();
        let id = |v: Option<u64>, what: &str| -> Result<u32, EngineError> {
            v.filter(|v| (*v as usize) < n_vocab)
                .map(|v| v as u32)
                .ok_or_else(|| bad(format!("no {what} token")))
        };
        let ids = |k: &str| -> Result<Vec<u32>, EngineError> {
            let v = g
                .ints(&format!("stt.cohere_v2.prompt.{k}"))
                .ok_or_else(|| bad(format!("missing {k}")))?;
            v.iter().map(|t| id(u64::try_from(*t).ok(), k)).collect()
        };
        let names = g.strings("stt.cohere_v2.prompt.languages").ok_or_else(|| bad("no languages"))?;
        let prefix = ids("prefix_token_ids")?;
        if prefix.is_empty() || prefix.len() > 8 {
            return Err(bad("unexpected prompt"));
        }
        Ok(Self {
            enc_norm: Norm::load(&g, "enc.final_norm", enc_d)?,
            bridge: lin(&g, "enc_dec_proj", enc_d, d)?,
            norm: Norm::load(&g, "dec.final_norm", d)?,
            eps: float("decoder.rms_norm_eps", eps),
            theta: float("decoder.rope_theta", 10000.0),
            eos: id(g.get_u64("tokenizer.ggml.eos_token_id"), "end")?,
            // The first style is "verbatim", the reference's default.
            style: *ids("transcript_style_token_ids")?
                .first()
                .ok_or_else(|| bad("no transcript style"))?,
            auto_language: id(g.get_u64("stt.cohere_v2.prompt.auto_language_token_id"), "language")?,
            languages: names.iter().cloned().zip(ids("language_token_ids")?).collect(),
            ctc: (f32s(&g, "ts.ctc.weight", enc_d * classes)?, f32s(&g, "ts.ctc.bias", classes)?),
            enc,
            enc_d,
            d,
            head_dim,
            kd,
            blocks,
            embd,
            n_vocab,
            n_text,
            prefix,
            pieces,
            labels,
            blank,
            g,
        })
    }

    fn embed(&self, token: u32) -> Vec<f32> {
        let rb = self.embd.row_bytes();
        let raw = &self.g.tensor_data(&self.embd)[token as usize * rb..][..rb];
        let mut x = vec![0f32; self.d];
        ocak_gguf::quant::dequantize_row(self.embd.ty, raw, &mut x, self.d);
        x
    }

    /// First and last position (exclusive) of every token that the CTC head knows, from a forced alignment over the `n`
    /// rows of `hid`. None when the text does not fit.
    fn align(&self, hid: &[f32], n: usize, tokens: &[u32]) -> Option<Vec<Option<(usize, usize)>>> {
        let known: Vec<(usize, usize)> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| !self.pieces[**t as usize].is_empty())
            .filter_map(|(i, t)| usize::try_from(self.labels[*t as usize]).ok().map(|l| (i, l)))
            // Class 0 is the unknown word.
            .filter(|(_, l)| *l != 0 && *l != self.blank)
            .collect();
        let targets: Vec<usize> = known.iter().map(|(_, l)| *l).collect();
        let d = self.enc_d;
        // The softmax over all classes would add the same number to every path, so the logits do.
        let score = |c: usize| -> Vec<f32> {
            let w = &self.ctc.0[c * d..(c + 1) * d];
            hid.chunks_exact(d)
                .map(|r| r.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + self.ctc.1[c])
                .collect()
        };
        let scores: Vec<Vec<f32>> = targets.par_iter().map(|c| score(*c)).collect();
        let spans = ctc_align(&targets, &scores, &score(self.blank), n)?;
        let mut out = vec![None; tokens.len()];
        for ((i, _), s) in known.iter().zip(spans) {
            out[*i] = Some(s);
        }
        Some(out)
    }
}

/// The best CTC path through `n` frames that writes `targets`: where each starts and ends (exclusive). `scores[i]` holds
/// the per-frame scores of target `i`.
fn ctc_align(targets: &[usize], scores: &[Vec<f32>], blank: &[f32], n: usize) -> Option<Vec<(usize, usize)>> {
    // States: blank, target 0, blank, target 1, ..., blank.
    let m = 2 * targets.len() + 1;
    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if targets.is_empty() || targets.len() + repeats > n {
        return None;
    }
    let at = |s: usize, t: usize| if s.is_multiple_of(2) { blank[t] } else { scores[s / 2][t] };
    let mut back = vec![0u8; n * m];
    let mut a = vec![f32::NEG_INFINITY; m];
    (a[0], a[1]) = (at(0, 0), at(1, 0));
    for t in 1..n {
        let prev = a.clone();
        for s in 0..m {
            let mut best = (prev[s], 0u8);
            if s >= 1 && prev[s - 1] > best.0 {
                best = (prev[s - 1], 1);
            }
            if s >= 3 && s % 2 == 1 && targets[s / 2] != targets[s / 2 - 1] && prev[s - 2] > best.0 {
                best = (prev[s - 2], 2);
            }
            a[s] = best.0 + at(s, t);
            back[t * m + s] = best.1;
        }
    }
    let mut s = if a[m - 1] > a[m - 2] { m - 1 } else { m - 2 };
    if !a[s].is_finite() {
        return None;
    }
    let mut out = vec![(n, 0); targets.len()];
    for t in (0..n).rev() {
        if s % 2 == 1 {
            let o: &mut (usize, usize) = &mut out[s / 2];
            *o = (t, o.1.max(t + 1));
        }
        s -= back[t * m + s] as usize;
    }
    Some(out)
}

/// One piece at a time: `start` with its encoder output, then feed tokens and get the logits after each.
trait Runner {
    fn start(&mut self, m: &Model, enc: &[f32], n: usize) -> Result<(), EngineError>;
    fn step(&mut self, m: &Model, token: u32, pos: usize) -> Result<Vec<f32>, EngineError>;
}

#[derive(Default)]
struct CpuRunner {
    /// Per layer: keys and values of the encoder output and of the tokens so far.
    cross: Vec<[Vec<f32>; 2]>,
    own: Vec<[Vec<f32>; 2]>,
}

/// One query row over rows of `kd` keys and values, whose heads may serve several query heads.
fn attend(q: &[f32], k: &[f32], v: &[f32], kd: usize, hd: usize) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    let share = q.len() / kd;
    let mut out = vec![0f32; q.len()];
    out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
        let (q, r) = (&q[h * hd..(h + 1) * hd], h / share * hd..(h / share + 1) * hd);
        let mut s: Vec<f32> = k
            .chunks_exact(kd)
            .map(|k| q.iter().zip(&k[r.clone()]).map(|(a, b)| a * b).sum())
            .collect();
        softmax(&mut s, scale);
        for (v, w) in v.chunks_exact(kd).zip(&s) {
            for (x, y) in o.iter_mut().zip(&v[r.clone()]) {
                *x += w * y;
            }
        }
    });
    out
}

impl Runner for CpuRunner {
    fn start(&mut self, m: &Model, enc: &[f32], n: usize) -> Result<(), EngineError> {
        let h = apply(&m.bridge, &m.g, &m.enc_norm.rows(enc, m.eps), n);
        self.own = vec![Default::default(); m.blocks.len()];
        self.cross = m
            .blocks
            .iter()
            .map(|b| {
                let mut k = apply(&b.cross.k, &m.g, &h, n);
                norm_rope(&mut k, &b.cross.kn, m.d, 0.0, m.eps, 0);
                [k, apply(&b.cross.v, &m.g, &h, n)]
            })
            .collect();
        Ok(())
    }

    fn step(&mut self, m: &Model, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        let (g, eps, hd) = (&m.g, m.eps, m.head_dim);
        let mut x = m.embed(token);
        for (i, b) in m.blocks.iter().enumerate() {
            let h = b.n_self.rows(&x, eps);
            let (mut q, mut k) = (apply(&b.own.q, g, &h, 1), apply(&b.own.k, g, &h, 1));
            norm_rope(&mut q, &b.own.qn, m.d, m.theta, eps, pos);
            norm_rope(&mut k, &b.own.kn, m.kd, m.theta, eps, pos);
            let own = &mut self.own[i];
            own[0].extend(k);
            own[1].extend(apply(&b.own.v, g, &h, 1));
            add(&mut x, &apply(&b.own.o, g, &attend(&q, &own[0], &own[1], m.kd, hd), 1));

            let mut q = apply(&b.cross.q, g, &b.n_cross.rows(&x, eps), 1);
            norm_rope(&mut q, &b.cross.qn, m.d, 0.0, eps, 0);
            let [k, v] = &self.cross[i];
            add(&mut x, &apply(&b.cross.o, g, &attend(&q, k, v, m.d, hd), 1));

            let h = b.n_ff.rows(&x, eps);
            let mut u = apply(&b.up, g, &h, 1);
            for (u, g) in u.iter_mut().zip(apply(&b.gate, g, &h, 1)) {
                *u *= silu(g);
            }
            add(&mut x, &apply(&b.down, g, &u, 1));
        }
        let x = m.norm.rows(&x, eps);
        let mut y = vec![0f32; m.n_vocab];
        ocak_cpu::gemv::gemv(m.embd.ty, g.tensor_data(&m.embd), &x, &mut y, m.d, m.n_vocab);
        Ok(y)
    }
}

#[cfg(feature = "vulkan")]
mod vk {
    use super::super::conformer::vk::VNorm;
    use super::super::encoder::vk::{lin, PAD_ELEMS};
    use super::*;
    use crate::vision_gemma_vk::{be, up_lin, up_vec, VLin};
    use ocak_vk::{Buffer, Recorder, VkContext};

    struct VAttn {
        q: VLin,
        k: VLin,
        v: VLin,
        o: VLin,
        qn: Buffer,
        kn: Buffer,
        /// Keys and values: of the tokens so far, or of the encoder output.
        kv: [Buffer; 2],
    }

    struct VBlock {
        n_self: VNorm,
        own: VAttn,
        n_cross: VNorm,
        cross: VAttn,
        n_ff: VNorm,
        gate: VLin,
        up: VLin,
        down: VLin,
    }

    pub(super) struct VkRunner {
        ctx: Arc<VkContext>,
        enc_norm: VNorm,
        bridge: VLin,
        blocks: Vec<VBlock>,
        norm: VNorm,
        head: VLin,
        x: Buffer,
        xn: Buffer,
        q: Buffer,
        attn: Buffer,
        o: Buffer,
        up: Buffer,
        gate: Buffer,
        logits: Buffer,
        /// Positions of the current piece.
        n: u32,
    }

    impl VkRunner {
        pub fn new(ctx: &Arc<VkContext>, m: &Model) -> Result<Self, EngineError> {
            let mk = |n: usize| ctx.create_device_buffer((n.max(1) * 4) as u64).map_err(be);
            let one = |l: &Lin| up_lin(ctx, &m.g, &[l], false, false);
            let attn = |a: &Attn, elems: usize| -> Result<VAttn, EngineError> {
                Ok(VAttn {
                    q: one(&a.q)?,
                    k: one(&a.k)?,
                    v: one(&a.v)?,
                    o: one(&a.o)?,
                    qn: up_vec(ctx, &a.qn)?,
                    kn: up_vec(ctx, &a.kn)?,
                    kv: [mk(elems)?, mk(elems)?],
                })
            };
            let blocks = m
                .blocks
                .iter()
                .map(|b| {
                    Ok(VBlock {
                        n_self: VNorm::new(ctx, &b.n_self)?,
                        own: attn(&b.own, m.n_text * m.kd)?,
                        n_cross: VNorm::new(ctx, &b.n_cross)?,
                        cross: attn(&b.cross, MAX_POSITIONS * m.d + PAD_ELEMS)?,
                        n_ff: VNorm::new(ctx, &b.n_ff)?,
                        gate: one(&b.gate)?,
                        up: one(&b.up)?,
                        down: one(&b.down)?,
                    })
                })
                .collect::<Result<Vec<_>, EngineError>>()?;
            let ff = blocks.iter().map(|b| b.up.m as usize).max().unwrap_or(1);
            let head = Lin {
                w: LinW::Gguf(m.embd.clone()),
                b: None,
                clamp: None,
            };
            Ok(Self {
                ctx: Arc::clone(ctx),
                enc_norm: VNorm::new(ctx, &m.enc_norm)?,
                bridge: one(&m.bridge)?,
                blocks,
                norm: VNorm::new(ctx, &m.norm)?,
                head: one(&head)?,
                x: mk(m.d)?,
                xn: mk(m.d)?,
                q: mk(m.d)?,
                attn: mk(m.d)?,
                o: mk(m.d)?,
                up: mk(ff)?,
                gate: mk(ff)?,
                logits: mk(m.n_vocab + 256)?,
                n: 0,
            })
        }
    }

    impl Runner for VkRunner {
        fn start(&mut self, m: &Model, enc: &[f32], n: usize) -> Result<(), EngineError> {
            assert!(n <= MAX_POSITIONS);
            let (nn, hd) = (n as u32, m.head_dim as u32);
            self.n = nn;
            let mk = |w: usize| self.ctx.create_device_buffer(((n * w + PAD_ELEMS) * 4) as u64).map_err(be);
            let (x, xn, h) = (mk(m.enc_d)?, mk(m.enc_d)?, mk(m.d)?);
            self.ctx.upload(&x, 0, bytemuck::cast_slice(enc)).map_err(be)?;
            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            self.enc_norm.run(&mut rec, &x, &xn, m.enc_d as u32, nn, m.eps);
            lin(&mut rec, &self.bridge, &xn, &h, 0, nn, false);
            for b in &self.blocks {
                let c = &b.cross;
                lin(&mut rec, &c.k, &h, &c.kv[0], 0, nn, false);
                lin(&mut rec, &c.v, &h, &c.kv[1], 0, nn, false);
                rec.head_norm_rope(&c.kv[0], 0, m.d as u32, nn, m.d as u32 / hd, hd, &c.kn, 0, m.eps, 0.0, 0);
                rec.barrier();
            }
            rec.finish_and_wait().map_err(be)
        }

        fn step(&mut self, m: &Model, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
            assert!(pos < m.n_text);
            let (d, kd, hd, eps) = (m.d as u32, m.kd as u32, m.head_dim as u32, m.eps);
            self.ctx.upload(&self.x, 0, bytemuck::cast_slice(&m.embed(token))).map_err(be)?;
            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            let attend = |rec: &mut Recorder<'_>, a: &VAttn, n: u32, kd: u32| {
                rec.attention_one_wide(&self.q, &a.kv[0], &a.kv[1], &self.attn, n, d, kd, hd, 1.0 / (hd as f32).sqrt());
                rec.barrier();
                lin(rec, &a.o, &self.attn, &self.o, 0, 1, false);
                rec.add(&self.x, 0, &self.o, 0, d);
                rec.barrier();
            };
            for b in &self.blocks {
                let (a, p) = (&b.own, pos as u32);
                b.n_self.run(&mut rec, &self.x, &self.xn, d, 1, eps);
                lin(&mut rec, &a.q, &self.xn, &self.q, 0, 1, false);
                lin(&mut rec, &a.k, &self.xn, &a.kv[0], (pos * m.kd) as u64, 1, false);
                lin(&mut rec, &a.v, &self.xn, &a.kv[1], (pos * m.kd) as u64, 1, false);
                rec.head_norm_rope(&self.q, 0, d, 1, d / hd, hd, &a.qn, 0, eps, m.theta, p);
                rec.head_norm_rope(&a.kv[0], (pos * m.kd) as u64, kd, 1, kd / hd, hd, &a.kn, 0, eps, m.theta, p);
                rec.barrier();
                attend(&mut rec, a, p + 1, kd);

                b.n_cross.run(&mut rec, &self.x, &self.xn, d, 1, eps);
                lin(&mut rec, &b.cross.q, &self.xn, &self.q, 0, 1, false);
                rec.head_norm_rope(&self.q, 0, d, 1, d / hd, hd, &b.cross.qn, 0, eps, 0.0, 0);
                rec.barrier();
                attend(&mut rec, &b.cross, self.n, d);

                b.n_ff.run(&mut rec, &self.x, &self.xn, d, 1, eps);
                lin(&mut rec, &b.gate, &self.xn, &self.gate, 0, 1, false);
                lin(&mut rec, &b.up, &self.xn, &self.up, 0, 1, false);
                rec.swiglu(&self.gate, 0, &self.up, 0, &self.up, 0, b.up.m);
                rec.barrier();
                lin(&mut rec, &b.down, &self.up, &self.o, 0, 1, false);
                rec.add(&self.x, 0, &self.o, 0, d);
                rec.barrier();
            }
            self.norm.run(&mut rec, &self.x, &self.xn, d, 1, eps);
            lin(&mut rec, &self.head, &self.xn, &self.logits, 0, 1, false);
            let mut y = vec![0f32; m.n_vocab];
            rec.finish_and_read(&mut [(&self.logits, 0, bytemuck::cast_slice_mut(&mut y))])
                .map_err(be)?;
            Ok(y)
        }
    }
}

pub struct CohereEngine {
    model: Model,
    run: Box<dyn Runner + Send>,
    backend: &'static str,
}

impl CohereEngine {
    pub fn load(path: impl AsRef<Path>, vulkan: bool) -> Result<Self, EngineError> {
        #[allow(unused_mut)]
        let mut model = Model::load(path.as_ref())?;
        #[cfg(feature = "vulkan")]
        if vulkan {
            let r = ocak_vk::VkContext::new_light()
                .map_err(|e| EngineError::Unsupported(e.to_string()))
                .and_then(|c| {
                    let run = vk::VkRunner::new(&c, &model)?;
                    model.enc.use_gpu(&c)?;
                    Ok(run)
                });
            match r {
                Ok(run) => {
                    return Ok(Self {
                        model,
                        run: Box::new(run),
                        backend: "vulkan",
                    })
                }
                Err(e) => eprintln!("[cohere transcribe] running on the CPU: {e}"),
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

    /// Languages the model was trained on (ISO 639-1 codes).
    pub fn languages(&self) -> impl Iterator<Item = &str> {
        self.model.languages.iter().map(|(l, _)| l.as_str())
    }

    /// Greedy decoding of one piece.
    fn write(&mut self, language: u32, max: usize) -> Result<Vec<u32>, EngineError> {
        let m = &self.model;
        let prompt: Vec<u32> = m.prefix.iter().copied().chain([m.style, language]).collect();
        let mut out = Vec::new();
        for pos in 0..m.n_text {
            let token = match prompt.get(pos) {
                Some(t) => *t,
                None => *out.last().expect("a token after the prompt"),
            };
            let y = self.run.step(m, token, pos)?;
            if pos + 1 < prompt.len() {
                continue;
            }
            let best = y
                .iter()
                .enumerate()
                .fold((0, f32::MIN), |a, (i, v)| if *v > a.1 { (i, *v) } else { a })
                .0 as u32;
            if best == m.eos || out.len() >= max {
                break;
            }
            out.push(best);
            // Music and noise can send the model into a loop.
            if out.len() % 32 == 0 && is_looping(&out) {
                out.clear();
                break;
            }
        }
        Ok(out)
    }

    /// Transcribes 16 kHz mono samples. `language`: a code from `languages`, or None to let the model hear it (it does not
    /// tell which).
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<Transcript, EngineError> {
        let language = language.map(|l| l.trim().to_ascii_lowercase()).filter(|l| !l.is_empty());
        let lang_token = match &language {
            Some(l) => match self.model.languages.iter().find(|(n, _)| n == l) {
                Some((_, t)) => *t,
                None => return Err(EngineError::Input(format!("this model does not know the language `{l}`"))),
            },
            None => self.model.auto_language,
        };
        let mut out = Transcript {
            duration: samples.len() as f32 / 16000.0,
            ..Default::default()
        };
        let mut at = 0usize;
        for part in split_at_pauses(samples, MAX_PIECE_S * 16000) {
            let start = at as f32 / 16000.0;
            at += part.len();
            if is_silent(part) {
                continue;
            }
            let e = self.model.enc.encode(part)?;
            if e.n == 0 {
                continue;
            }
            self.run.start(&self.model, &e.x, e.n)?;
            let toks = self.write(lang_token, 32 + 16 * part.len().div_ceil(16000))?;
            let m = &self.model;
            let end = e.n as f32 * FRAME_S;
            let piece = |t: &u32| &m.pieces[*t as usize][..];
            let segs = match m.align(&e.tap, e.n, &toks) {
                Some(spans) => {
                    // Tokens without a time (punctuation) sit at the end of the one before.
                    let mut last = spans.iter().flatten().next().map_or(0.0, |s| s.0 as f32 * FRAME_S);
                    let times: Vec<(f32, f32)> = spans
                        .iter()
                        .map(|s| {
                            let (a, b) = s.map_or((last, last), |(a, b)| (a as f32 * FRAME_S, b as f32 * FRAME_S));
                            last = b;
                            (a, b)
                        })
                        .collect();
                    sentences(toks.iter().zip(times).map(|(t, (a, b))| (a, b, piece(t))))
                }
                None => {
                    let text = String::from_utf8_lossy(&toks.iter().flat_map(piece).copied().collect::<Vec<u8>>())
                        .trim()
                        .to_string();
                    if text.is_empty() {
                        vec![]
                    } else {
                        vec![(0.0, end, text)]
                    }
                }
            };
            for (a, b, text) in segs {
                // Chinese and Japanese have no spaces between sentences.
                let wide =
                    |c: Option<char>| c.is_some_and(|c| ('\u{3000}'..'\u{a000}').contains(&c) || ('\u{ff00}'..'\u{fff0}').contains(&c));
                if !out.text.is_empty() && !(wide(out.text.chars().next_back()) || wide(text.chars().next())) {
                    out.text.push(' ');
                }
                out.text.push_str(&text);
                out.segments.push(AsrSegment {
                    start: start + a,
                    end: (start + b).min(out.duration),
                    text,
                });
            }
        }
        out.language = language;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_alignment_finds_the_tokens() {
        // Frames: blank, 5, 5, blank, 5, 7, blank.
        let path = [0usize, 5, 5, 0, 5, 7, 0];
        let score = |c: usize| -> Vec<f32> { path.iter().map(|p| if *p == c { 1.0 } else { -1.0 }).collect() };
        let t = [5usize, 5, 7];
        let s: Vec<Vec<f32>> = t.iter().map(|c| score(*c)).collect();
        assert_eq!(ctc_align(&t, &s, &score(0), 7).unwrap(), [(1, 3), (4, 5), (5, 6)]);
        // Too few frames: two equal labels need a blank between them.
        assert!(ctc_align(&t, &s, &score(0), 3).is_none());
        assert!(ctc_align(&[], &[], &score(0), 7).is_none());
    }

    /// `OCAK_TEST_COHERE_MODEL`: encoder and decoder give the same on both backends.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "needs OCAK_TEST_COHERE_MODEL"]
    fn gpu_matches_cpu() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(path) = std::env::var("OCAK_TEST_COHERE_MODEL") else {
            return;
        };
        let (mut gpu, mut cpu) = (CohereEngine::load(&path, true).unwrap(), CohereEngine::load(&path, false).unwrap());
        assert_eq!(gpu.backend, "vulkan");
        let cos = |a: &[f32], b: &[f32]| {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
        };
        for n in [160usize, 1000, 60_000] {
            let x: Vec<f32> = (0..n)
                .map(|i| (i as f32 * 0.05 * (1.0 + (i as f32 * 1e-4).sin())).sin() * 0.3 * (i as f32 * 7e-4).cos())
                .collect();
            let (a, b) = (gpu.model.enc.encode(&x).unwrap(), cpu.model.enc.encode(&x).unwrap());
            assert_eq!(a.n, b.n);
            let (c1, c2) = (cos(&a.x, &b.x), cos(&a.tap, &b.tap));
            // The decoders on the same encoder output.
            gpu.run.start(&gpu.model, &b.x, b.n).unwrap();
            cpu.run.start(&cpu.model, &b.x, b.n).unwrap();
            let mut worst = 1f32;
            for (pos, t) in [13764u32, 7, 4, 5, 221, 62, 300, 4000].into_iter().enumerate() {
                let (p, q) = (gpu.run.step(&gpu.model, t, pos).unwrap(), cpu.run.step(&cpu.model, t, pos).unwrap());
                worst = worst.min(cos(&p, &q));
            }
            eprintln!(
                "{n} samples, {} positions: encoder {c1}, block for the times {c2}, decoder {worst}",
                a.n
            );
            assert!(c1 > 0.98 && c2 > 0.98 && worst > 0.99);
        }
    }
}
