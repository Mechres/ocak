//! NVIDIA Parakeet TDT speech to text (GGUF architecture `parakeet`): a conformer encoder, and a small transducer that
//! walks over its output (80 ms per position) and writes a token or skips ahead at each step. The encoder runs on Vulkan
//! or the CPU, the transducer always on the CPU.

use super::asr::{is_silent, AsrSegment, Transcript};
use crate::audio::asr::split_at_pauses;
use crate::audio::conformer::{f32s, Conformer, Settings, FRAME_S};
use crate::audio::encoder::{add, apply, check_lin, lin};
use crate::exec::EngineError;
use crate::vision_gemma::{req_t, Lin, LinW};
use ocak_gguf::GgufFile;
use std::path::Path;
use std::sync::Arc;

/// Longest piece of a recording that is encoded at once: longer ones are slower, and past a minute the
/// model starts to skip words.
const MAX_PIECE_S: usize = 30;
/// Seconds of silence that start a new segment.
const GAP_S: f32 = 2.0;

struct Lstm {
    wx: Lin,
    wh: Lin,
    b: Vec<f32>,
}

pub struct ParakeetEngine {
    g: Arc<GgufFile>,
    enc: Conformer,
    d: usize,
    embd: Lin,
    hidden: usize,
    lstm: Vec<Lstm>,
    joint_enc: Lin,
    joint_pred: Lin,
    joint_out: Lin,
    /// Text of every token; empty for control tokens.
    pieces: Vec<String>,
    blank: usize,
    durations: Vec<usize>,
    max_symbols: usize,
    gpu: bool,
}

/// A written token: its piece, and the positions where it starts and ends.
#[derive(Clone, Copy)]
struct Tok {
    id: usize,
    start: usize,
    end: usize,
}

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("parakeet: {}", m.into()))
}

impl ParakeetEngine {
    pub fn load(path: impl AsRef<Path>, vulkan: bool) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let num = |k: &str| {
            g.get_u64(&format!("stt.parakeet.{k}"))
                .map(|v| v as usize)
                .filter(|v| (1..1 << 20).contains(v))
                .ok_or_else(|| bad(format!("missing or odd stt.parakeet.{k}")))
        };
        let kind = g.get_str("stt.parakeet.head_kind").unwrap_or("?");
        if kind != "tdt" {
            return Err(bad(format!("`{kind}` models are not supported, only TDT")));
        }
        if num("encoder.subsampling_factor")? != 8 || g.get_u64("stt.frontend.n_fft") != Some(512) {
            return Err(bad("unexpected input settings"));
        }
        if g.get_bool("stt.parakeet.encoder.xscaling") == Some(true)
            || g.get_str("stt.parakeet.joint.activation").is_some_and(|a| a != "relu")
        {
            return Err(bad("a variant that is not supported"));
        }
        let d = num("encoder.d_model")?;
        let n_mel = g.get_u64("stt.frontend.num_mels").unwrap_or(128) as usize;
        let enc = Conformer::load(
            Arc::clone(&g),
            Settings {
                n_layers: num("encoder.n_layers")?,
                d,
                n_head: num("encoder.n_heads")?,
                d_ff: num("encoder.d_ff")?,
                taps: num("encoder.conv_kernel")?,
                channels: num("encoder.subsampling_channels")?,
                n_mel,
                eps: 1e-5,
                sub_silu: false,
                rope_theta: None,
            },
        )?;
        let (hidden, vocab, jh) = (num("predictor.hidden")?, num("predictor.vocab")?, num("joint.hidden")?);
        let durations: Vec<usize> = g
            .ints("stt.parakeet.tdt.durations")
            .into_iter()
            .flatten()
            .map(|v| (*v).clamp(0, 64) as usize)
            .collect();
        let tokens = g.strings("tokenizer.ggml.tokens").ok_or_else(|| bad("no tokenizer"))?;
        let blank = g.get_u64("tokenizer.ggml.blank_token_id").unwrap_or(vocab as u64 - 1) as usize;
        let n_layers = num("predictor.n_layers")?;
        if durations.is_empty() || tokens.len() != vocab || blank + 1 != vocab || n_layers > 16 {
            return Err(bad("the vocabulary does not fit the model"));
        }
        let pieces = tokens
            .iter()
            .map(|t| {
                let control = t.len() > 2 && t.starts_with('<') && t.ends_with('>');
                if control {
                    String::new()
                } else {
                    t.replace('▁', " ")
                }
            })
            .collect();
        // These matrices have no `.weight` in their names.
        let gates = |i: usize, x: &str| -> Result<Lin, EngineError> {
            let name = format!("pred.lstm.{i}.{x}");
            let l = Lin {
                w: LinW::Gguf(req_t(&g, &name)?),
                b: None,
                clamp: None,
            };
            check_lin(&g, &l, &name, hidden, 4 * hidden)?;
            Ok(l)
        };
        let lstm = (0..n_layers)
            .map(|i| {
                Ok(Lstm {
                    wx: gates(i, "Wx")?,
                    wh: gates(i, "Wh")?,
                    b: f32s(&g, &format!("pred.lstm.{i}.bias"), 4 * hidden)?,
                })
            })
            .collect::<Result<_, EngineError>>()?;
        #[allow(unused_mut)]
        let mut e = Self {
            enc,
            d,
            embd: lin(&g, "pred.embed", hidden, vocab)?,
            hidden,
            lstm,
            joint_enc: lin(&g, "joint.enc", d, jh)?,
            joint_pred: lin(&g, "joint.pred", hidden, jh)?,
            joint_out: lin(&g, "joint.out", jh, vocab + durations.len())?,
            pieces,
            blank,
            durations,
            max_symbols: num("tdt.max_symbols").unwrap_or(10),
            gpu: false,
            g,
        };
        #[cfg(feature = "vulkan")]
        if vulkan {
            let r = ocak_vk::VkContext::new_light()
                .map_err(|e| EngineError::Unsupported(e.to_string()))
                .and_then(|c| e.enc.use_gpu(&c));
            match r {
                Ok(()) => e.gpu = true,
                Err(err) => eprintln!("[parakeet] encoder on the CPU: {err}"),
            }
        }
        let _ = vulkan;
        Ok(e)
    }

    pub fn backend_name(&self) -> &'static str {
        if self.gpu {
            "vulkan"
        } else {
            "cpu"
        }
    }

    /// Feeds one token to the prediction network; returns its part of the joint network's input.
    fn predict(&self, token: usize, state: &mut [(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
        let mut x = vec![0f32; self.hidden];
        if let LinW::Gguf(t) = &self.embd.w {
            let rb = t.row_bytes();
            ocak_gguf::quant::dequantize_row(t.ty, &self.g.tensor_data(t)[token * rb..][..rb], &mut x, self.hidden);
        }
        let h = self.hidden;
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        for (l, (hs, cs)) in self.lstm.iter().zip(state) {
            // Gates in PyTorch's order: input, forget, cell, output.
            let mut z = apply(&l.wx, &self.g, &x, 1);
            add(&mut z, &apply(&l.wh, &self.g, hs, 1));
            add(&mut z, &l.b);
            for i in 0..h {
                cs[i] = sig(z[h + i]) * cs[i] + sig(z[i]) * z[2 * h + i].tanh();
                hs[i] = sig(z[3 * h + i]) * cs[i].tanh();
            }
            x.copy_from_slice(hs);
        }
        apply(&self.joint_pred, &self.g, &x, 1)
    }

    /// Greedy TDT decoding of `n` encoder positions.
    fn decode(&self, enc: &[f32], n: usize) -> Vec<Tok> {
        if n == 0 {
            return Vec::new();
        }
        let enc = apply(&self.joint_enc, &self.g, enc, n);
        let jh = enc.len() / n;
        let argmax = |x: &[f32]| {
            x.iter()
                .enumerate()
                .fold((0, f32::MIN), |a, (i, v)| if *v > a.1 { (i, *v) } else { a })
                .0
        };
        let mut state = vec![(vec![0f32; self.hidden], vec![0f32; self.hidden]); self.lstm.len()];
        let mut pred = self.predict(self.blank, &mut state);
        let mut out = Vec::new();
        let (mut t, mut here) = (0, 0);
        while t < n {
            let x: Vec<f32> = enc[t * jh..(t + 1) * jh].iter().zip(&pred).map(|(a, b)| (a + b).max(0.0)).collect();
            let y = apply(&self.joint_out, &self.g, &x, 1);
            let (tok, dur) = y.split_at(self.blank + 1);
            let (id, mut skip) = (argmax(tok), self.durations[argmax(dur)]);
            if id == self.blank {
                skip = skip.max(1);
            } else {
                out.push(Tok {
                    id,
                    start: t,
                    end: (t + skip.max(1)).min(n),
                });
                pred = self.predict(id, &mut state);
                here += 1;
                if skip == 0 && here >= self.max_symbols {
                    skip = 1;
                }
            }
            if skip > 0 {
                t += skip;
                here = 0;
            }
        }
        out
    }

    /// Transcribes 16 kHz mono samples; the model finds the language itself and does not tell which.
    pub fn transcribe(&mut self, samples: &[f32]) -> Result<Transcript, EngineError> {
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
            let (x, n) = self.enc.encode(part)?;
            debug_assert_eq!(x.len(), n * self.d);
            for (a, b, text) in segments(&self.decode(&x, n), &self.pieces) {
                if !out.text.is_empty() {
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
        Ok(out)
    }
}

/// Joins tokens into sentences, cut after `.`, `?` or `!` and at long pauses: (start, end, text) in seconds.
fn segments(toks: &[Tok], pieces: &[String]) -> Vec<(f32, f32, String)> {
    let mut out: Vec<(f32, f32, String)> = Vec::new();
    let mut open = false;
    for t in toks {
        let p = &pieces[t.id];
        if p.is_empty() {
            continue;
        }
        let (a, b) = (t.start as f32 * FRAME_S, t.end as f32 * FRAME_S);
        let word = p.starts_with(' ');
        if let Some(s) = out
            .last_mut()
            .filter(|s| open && !(word && (a - s.1 > GAP_S || s.2.ends_with(['.', '?', '!', '…']))))
        {
            s.2.push_str(p);
            // Punctuation comes late, often after the pause: it does not move the end.
            if p.chars().any(char::is_alphanumeric) {
                s.1 = b;
            }
        } else {
            out.push((a, b, p.clone()));
            open = true;
        }
    }
    for s in &mut out {
        s.2 = s.2.trim().to_string();
    }
    out.retain(|s| !s.2.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_become_sentences() {
        let pieces: Vec<String> = [" Hel", "lo", ".", " You", "?", ""].map(String::from).to_vec();
        let t = |id, start, end| Tok { id, start, end };
        let s = segments(
            &[
                t(0, 0, 1),
                t(1, 1, 5),
                t(2, 9, 10),
                t(5, 10, 11),
                t(3, 20, 25),
                t(4, 25, 26),
                t(3, 100, 101),
            ],
            &pieces,
        );
        let texts: Vec<&str> = s.iter().map(|s| s.2.as_str()).collect();
        assert_eq!(texts, ["Hello.", "You?", "You"]);
        assert!((s[0].1 - 0.4).abs() < 1e-6 && (s[1].0 - 1.6).abs() < 1e-6);
        // A long pause also starts a new segment.
        assert_eq!(segments(&[t(3, 0, 1), t(3, 2, 3), t(3, 60, 61)], &pieces).len(), 2);
    }

    /// `OCAK_TEST_PARAKEET_MODEL`: the GPU encoder gives what the CPU one gives.
    #[test]
    #[ignore = "needs OCAK_TEST_PARAKEET_MODEL"]
    fn gpu_matches_cpu() {
        let Ok(path) = std::env::var("OCAK_TEST_PARAKEET_MODEL") else {
            return;
        };
        let (gpu, cpu) = (
            ParakeetEngine::load(&path, true).unwrap(),
            ParakeetEngine::load(&path, false).unwrap(),
        );
        assert!(gpu.gpu);
        for n in [160usize, 1000, 16000, 100_000] {
            let x: Vec<f32> = (0..n)
                .map(|i| (i as f32 * 0.05 * (1.0 + (i as f32 * 1e-4).sin())).sin() * 0.3 * (i as f32 * 7e-4).cos())
                .collect();
            let ((a, na), (b, nb)) = (gpu.enc.encode(&x).unwrap(), cpu.enc.encode(&x).unwrap());
            assert_eq!(na, nb);
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let cos = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
            eprintln!("{n} samples, {na} positions: cosine {cos}");
            assert!(cos > 0.99, "{n}: {cos}");
        }
    }
}
