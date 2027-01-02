//! Text to speech codes: a small Llama that reads each text token together with the main model's hidden state behind it, and
//! then writes speech codes until it says that this piece of text is spoken.

use super::{bad, CODES};
use crate::audio::conformer::f32s;
use crate::audio::kokoro::Noise;
use crate::config::{LayerKind, ModelConfig};
use crate::cpu_exec::CpuExec;
use crate::exec::{EngineError, Executor, Out};
use ocak_cpu::{gemv, ops::PAGE};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use std::path::Path;
use std::sync::Arc;

/// Text tokens that the main model does not say: the end of the text, and the start of the speech.
const TEXT_END: u32 = 248101;
const SPEECH: u32 = 248100;
/// The code that ends the speech of a piece of text.
const END: u32 = CODES;
/// Longest context that a file may ask for.
const MAX_CTX: usize = 1 << 15;
/// Codes for one piece of text: 30 per token, within these limits. Speech needs about 16 at most; without a limit the model
/// can miss the end and go on with nonsense.
const PER_TOKEN: usize = 30;
const LEAST: usize = 75;
const MOST: usize = 500;
/// Vectors that the model reads together.
const BATCH: usize = 64;

/// How codes are drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// Divides the scores of the last 16 codes, once for each time they occur.
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.85,
            top_k: 25,
            repetition_penalty: 1.05,
            seed: 0,
        }
    }
}

const RECENT: usize = 16;
/// Codes that `top_p` and `top_k` always leave.
const KEEP: usize = 3;

impl Sampling {
    fn check(&self) -> Result<(), EngineError> {
        let good = |v: f32| v.is_finite() && v > 0.0;
        if good(self.temperature) && good(self.repetition_penalty) && good(self.top_p) {
            Ok(())
        } else {
            Err(bad("temperature, top_p and repetition_penalty have to be above 0"))
        }
    }

    /// The candidates with their probabilities, the likeliest first. The very first code of a speech comes from all codes.
    fn candidates(&self, scores: &[f32], codes: &[u32]) -> Vec<(u32, f32)> {
        let mut c: Vec<(u32, f32)> = (0u32..).zip(scores.iter().map(|s| s / self.temperature)).collect();
        for code in &codes[codes.len().saturating_sub(RECENT)..] {
            let s = &mut c[*code as usize].1;
            *s = if *s < 0.0 {
                *s * self.repetition_penalty
            } else {
                *s / self.repetition_penalty
            };
        }
        c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let softmax = |c: &mut [(u32, f32)]| {
            let most = c[0].1;
            c.iter_mut().for_each(|v| v.1 = (v.1 - most).exp());
            let sum: f32 = c.iter().map(|v| v.1).sum();
            c.iter_mut().for_each(|v| v.1 /= sum);
        };
        if !codes.is_empty() {
            let mut p = c.clone();
            softmax(&mut p);
            // From the least likely on, as many go as have at most `1 - top_p` together.
            let mut rest = 0.0;
            let gone = p.iter().rev().take_while(|v| {
                rest += v.1;
                rest <= 1.0 - self.top_p
            });
            let left = p.len() - gone.count();
            c.truncate(left.max(KEEP).min(self.top_k.max(KEEP)));
        }
        softmax(&mut c);
        c
    }
}

/// The model's files. Every speech has its own `Talk`.
pub struct Tts {
    g: Arc<GgufFile>,
    cfg: ModelConfig,
    text: TensorInfo,
    codes: TensorInfo,
    head: TensorInfo,
    /// From the main model's hidden states: a matrix, the positive part, and another matrix.
    p1: (TensorInfo, Vec<f32>),
    p2: (TensorInfo, Vec<f32>),
    /// One thread per core, where the CPU has more threads than cores: one code at a time mostly waits for the memory, and
    /// more threads only get in each other's way.
    cores: Option<rayon::ThreadPool>,
}

/// A matrix from `inp` to `out` values of a type that can be computed with.
fn matrix(g: &GgufFile, name: &str, inp: usize, out: usize) -> Result<TensorInfo, EngineError> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing {name}")))?;
    let size: u64 = t.ne.iter().product();
    if t.ne[0] != inp as u64 || t.ne[1] != out as u64 || size != (inp * out) as u64 {
        return Err(bad(format!("{name} is {:?}, expected {inp} x {out}", t.ne)));
    }
    if !gemv::supported(t.ty) || !t.ty.dequant_supported() {
        return Err(bad(format!("{name} has the unsupported type {}", t.ty.name())));
    }
    Ok(t.clone())
}

impl Tts {
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let g = GgufFile::open(path).map_err(|e| EngineError::Gguf(format!("{}: {e}", path.display())))?;
        if g.architecture() != Some("llama") || g.tensor("head_code.0.weight").is_none() {
            return Err(bad("this is not the file of the model that writes speech codes"));
        }
        let cfg = ModelConfig::from_gguf(&g)?;
        let d = cfg.n_embd;
        let plain = cfg.moe.is_none()
            && cfg.mhc.is_none()
            && cfg.hadamard.is_none()
            && cfg.rope_yarn_factors.is_none()
            && cfg.attn_temp.is_none()
            && cfg.layer_out_scale.is_empty()
            && cfg.n_layer == cfg.n_layer_phys
            && !cfg.qkv_bias
            && g.tensor("rope_freqs.weight").is_none();
        if !plain || cfg.n_layer == 0 || !(PAGE..=MAX_CTX).contains(&cfg.n_ctx_train) || cfg.n_ff == 0 {
            return Err(bad("the file's settings are not those of a plain Llama"));
        }
        // The executor trusts the sizes of the tensors.
        for (i, kind) in cfg.layer_kinds.iter().enumerate() {
            let LayerKind::FullAttn {
                n_head_kv,
                head_dim,
                n_head,
                n_rot,
                qk_norm: false,
                gated_q: false,
                head_gate: false,
                attn_gate: false,
                ..
            } = *kind
            else {
                return Err(bad("the file's layers are not those of a plain Llama"));
            };
            if n_head_kv == 0 || head_dim == 0 || head_dim % 2 != 0 || n_head % n_head_kv != 0 || n_rot != head_dim {
                return Err(bad("odd attention heads"));
            }
            let m = |s: &str, inp, out| matrix(&g, &format!("blk.{i}.{s}.weight"), inp, out);
            m("attn_q", d, n_head * head_dim)?;
            m("attn_k", d, n_head_kv * head_dim)?;
            m("attn_v", d, n_head_kv * head_dim)?;
            m("attn_output", n_head * head_dim, d)?;
            m("ffn_gate", d, cfg.n_ff)?;
            m("ffn_up", d, cfg.n_ff)?;
            m("ffn_down", cfg.n_ff, d)?;
            f32s(&g, &format!("blk.{i}.attn_norm.weight"), d)?;
            f32s(&g, &format!("blk.{i}.ffn_norm.weight"), d)?;
            for s in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                if g.tensor(&format!("blk.{i}.{s}.bias")).is_some() {
                    return Err(bad(format!("unexpected bias of {s}")));
                }
            }
        }
        f32s(&g, "output_norm.weight", d)?;
        matrix(&g, "token_embd.weight", d, cfg.n_vocab)?;
        let words = g.tensor("emb_text.weight").map_or(0, |t| t.ne[1] as usize);
        if words <= TEXT_END as usize {
            return Err(bad("emb_text.weight has too few tokens"));
        }
        let from = g.tensor("projector_semantic.linear1.weight").map_or(0, |t| t.ne[0] as usize);
        if from == 0 {
            return Err(bad("projector_semantic.linear1.weight is empty"));
        }
        let projector = |n: usize, inp: usize| {
            let name = format!("projector_semantic.linear{n}");
            Ok::<_, EngineError>((
                matrix(&g, &format!("{name}.weight"), inp, d)?,
                f32s(&g, &format!("{name}.bias"), d)?,
            ))
        };
        Ok(Self {
            text: matrix(&g, "emb_text.weight", d, words)?,
            codes: matrix(&g, "emb_code.0.weight", d, CODES as usize + 1)?,
            head: matrix(&g, "head_code.0.weight", d, CODES as usize + 1)?,
            p1: projector(1, from)?,
            p2: projector(2, d)?,
            cores: ocak_sysfs::physical_cores()
                .filter(|n| *n < rayon::current_num_threads())
                .and_then(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()),
            cfg,
            g: Arc::new(g),
        })
    }

    fn on_cores<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.cores {
            Some(p) => ocak_cpu::pool::install(p, f),
            None => f(),
        }
    }

    /// Values of a hidden state of the main model.
    pub fn hidden_size(&self) -> usize {
        self.p1.0.n_cols()
    }

    /// Text tokens have to be smaller than this.
    pub fn n_text(&self) -> usize {
        self.text.n_rows()
    }

    fn row(&self, t: &TensorInfo, i: u32) -> Vec<f32> {
        let (rb, d) = (t.row_bytes(), self.cfg.n_embd);
        let mut x = vec![0f32; d];
        dequantize_row(t.ty, &self.g.tensor_data(t)[i as usize * rb..][..rb], &mut x, d);
        x
    }

    fn times(&self, t: &TensorInfo, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; t.n_rows()];
        gemv::gemv(t.ty, self.g.tensor_data(t), x, &mut y, t.n_cols(), t.n_rows());
        y
    }

    /// What the model reads for a text token with its hidden state.
    fn condition(&self, token: u32, hidden: &[f32]) -> Vec<f32> {
        let project =
            |(w, b): &(TensorInfo, Vec<f32>), x: &[f32]| -> Vec<f32> { self.times(w, x).iter().zip(b).map(|(y, b)| y + b).collect() };
        let mut h = project(&self.p1, hidden);
        h.iter_mut().for_each(|v| *v = v.max(0.0));
        let h = project(&self.p2, &h);
        let size = h.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        self.row(&self.text, token).iter().zip(&h).map(|(e, h)| e + h / size).collect()
    }
}

/// One speech in the making: text goes in with `text`, codes come out of `next_code`.
pub struct Talk {
    model: Arc<Tts>,
    exec: CpuExec,
    pages: Vec<u32>,
    sampling: Sampling,
    random: Noise,
    /// Vectors that the model has not read yet.
    unread: Vec<Vec<f32>>,
    pos: usize,
    /// Codes that may still come for the text so far.
    left: usize,
    /// Codes that have to come before the model may stop.
    least: usize,
    codes: Vec<u32>,
}

impl Talk {
    pub fn new(model: Arc<Tts>, sampling: Sampling) -> Result<Self, EngineError> {
        sampling.check()?;
        let n = model.cfg.n_ctx_train / PAGE;
        Ok(Self {
            exec: CpuExec::new(Arc::clone(&model.g), model.cfg.clone(), n)?,
            pages: (0..n as u32).collect(),
            random: Noise::new(sampling.seed),
            sampling,
            unread: Vec::new(),
            pos: 0,
            left: 0,
            least: 0,
            codes: Vec::new(),
            model,
        })
    }

    /// The next piece of text, with the hidden states after the main model's last norm, one after another. `last`: the text
    /// ends here. The codes of the piece before have to be fetched first.
    pub fn text(&mut self, tokens: &[u32], hidden: &[f32], last: bool) -> Result<(), EngineError> {
        self.text_with(tokens, hidden, last, 0, (tokens.len() * PER_TOKEN).clamp(LEAST, MOST))
    }

    /// `text` for at least `least` and at most `left` codes. What the codes did not get to say comes with the next piece.
    pub(super) fn text_with(&mut self, tokens: &[u32], hidden: &[f32], last: bool, least: usize, left: usize) -> Result<(), EngineError> {
        if self.left > 0 {
            return Err(bad("the text before is not spoken yet"));
        }
        let d = self.model.hidden_size();
        if tokens.len().checked_mul(d) != Some(hidden.len()) {
            return Err(bad(format!("{} tokens need as many hidden states of {d} values", tokens.len())));
        }
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err(bad("the hidden states have values that are not numbers"));
        }
        if let Some(t) = tokens.iter().find(|t| **t as usize >= self.model.n_text()) {
            return Err(bad(format!("there is no text token {t}")));
        }
        let room = self.pages.len() * PAGE;
        let need = self.unread.len() + tokens.len() + 2 + left;
        if need > room {
            return Err(bad(format!("{} tokens are too many for one piece of text", tokens.len())));
        }
        if self.pos + need > room {
            // A long speech goes on without what was said before.
            self.unread.clear();
            self.pos = 0;
        }
        for (t, h) in tokens.iter().zip(hidden.chunks_exact(d)) {
            self.unread.push(self.model.condition(*t, h));
        }
        if last {
            self.unread.push(self.model.row(&self.model.text, TEXT_END));
        }
        self.unread.push(self.model.row(&self.model.text, SPEECH));
        (self.left, self.least) = (left, least);
        Ok(())
    }

    /// Codes so far.
    pub fn n_codes(&self) -> usize {
        self.codes.len()
    }

    /// Reads what is there and scores the code that follows.
    fn scores(&mut self) -> Result<Vec<f32>, EngineError> {
        let model = Arc::clone(&self.model);
        let y = model.on_cores(|| {
            for some in std::mem::take(&mut self.unread).chunks(BATCH) {
                let out = Out {
                    logits: false,
                    hidden: true,
                };
                self.exec.forward_embds(&some.concat(), self.pos, &self.pages, out)?;
                self.pos += some.len();
            }
            Ok::<_, EngineError>(model.times(&model.head, self.exec.hidden()))
        })?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(bad("the model's scores are not numbers"));
        }
        Ok(y)
    }

    fn take(&mut self, code: u32) -> Option<u32> {
        if code == END {
            self.left = 0;
            return None;
        }
        self.left -= 1;
        self.least = self.least.saturating_sub(1);
        self.codes.push(code);
        self.unread.push(self.model.row(&self.model.codes, code));
        Some(code)
    }

    /// The next speech code, or `None` when the text so far is spoken.
    pub fn next_code(&mut self) -> Result<Option<u32>, EngineError> {
        if self.left == 0 {
            return Ok(None);
        }
        let mut scores = self.scores()?;
        if self.least > 0 {
            scores[END as usize] = f32::NEG_INFINITY;
        }
        let c = self.sampling.candidates(&scores, &self.codes);
        let mut u = self.random.unit();
        let drawn = c.iter().find(|(_, p)| {
            u -= p;
            u <= 0.0
        });
        let code = drawn.unwrap_or(&c[0]).0;
        Ok(self.take(code))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn candidates_follow_the_rules() {
        let s = Sampling {
            temperature: 0.5,
            top_p: 0.8,
            top_k: 4,
            repetition_penalty: 2.0,
            seed: 0,
        };
        let scores = [1.0f32, -1.0, 0.9, 0.8, 0.7, -3.0];
        // The first code: only the temperature counts.
        let c = s.candidates(&scores, &[]);
        assert_eq!(c.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 2, 3, 4, 1, 5]);
        assert!((c[0].1 / c[1].1 - 0.2f32.exp()).abs() < 1e-5);
        // Twice in a row: a fourth of the score; negative scores grow.
        let c = s.candidates(&scores, &[0, 0, 1]);
        assert_eq!(c.iter().map(|c| c.0).collect::<Vec<_>>(), [2, 3, 4]);
        assert!((c.iter().map(|c| c.1).sum::<f32>() - 1.0).abs() < 1e-6);
        // One likely code alone would reach `top_p`: three stay.
        assert_eq!(s.candidates(&[50.0, 1.0, 2.0, 3.0, 4.0], &[1]).len(), 3);
        // More than 16 codes ago does not count.
        let mut long = vec![0];
        long.extend([5; 16]);
        assert_eq!(s.candidates(&scores, &long)[0].0, 0);
        assert!(Sampling { temperature: 0.0, ..s }.check().is_err());
    }

    fn file() -> Option<std::path::PathBuf> {
        let dir = std::env::var("OCAK_TEST_MINICPMO_SPEECH")
            .unwrap_or_else(|_| format!("{}/models/minicpmo-speech/gguf", std::env::var("HOME").unwrap_or_default()));
        let p = Path::new(&dir).join("tts/MiniCPM-o-5_5-tts-F16.gguf");
        p.exists().then_some(p)
    }

    /// Damaged copies of the file, and input that does not fit, give errors.
    #[cfg(unix)]
    #[test]
    fn broken_files_and_input_give_errors() {
        assert!(Tts::load(Path::new("/nonexistent")).is_err());
        let Some(path) = file() else {
            eprintln!("skipped: no model");
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let mut head = Vec::new();
        std::io::Read::read_to_end(&mut std::io::Read::take(std::fs::File::open(&path).unwrap(), 2_000_000), &mut head).unwrap();
        let tmp = std::env::temp_dir().join(format!("ocak-minicpmo-tts-{}.gguf", std::process::id()));
        let size = std::fs::metadata(&path).unwrap().len();
        let load = |b: &[u8], size: u64| {
            std::fs::write(&tmp, b).unwrap();
            // The rest reads as zeros and takes no room.
            std::fs::OpenOptions::new().write(true).open(&tmp).unwrap().set_len(size).unwrap();
            Tts::load(&tmp)
        };
        let find = |s: &str| {
            head.windows(s.len())
                .position(|w| w == s.as_bytes())
                .unwrap_or_else(|| panic!("{s}"))
        };
        // The data itself is not looked at.
        assert!(load(&head, size).is_ok());
        assert!(load(&head, size / 2).is_err() && load(b"GGUF", 4).is_err());
        let skip = ["token_embd", "projector_spk", "projector_semantic_norm"];
        for t in g.tensors.iter().filter(|t| !skip.iter().any(|s| t.name.starts_with(s))) {
            // Only some of the layers: they are all alike.
            if t.name.starts_with("blk.") && !t.name.starts_with("blk.0.") && !t.name.starts_with("blk.19.") {
                continue;
            }
            let at = find(&t.name);
            let mut b = head.clone();
            b[at..at + t.name.len()].fill(b'x');
            assert!(load(&b, size).is_err(), "without {}", t.name);
            for wrong in [0u64, 1, 7, 32, 1 << 20, 1 << 61, u64::MAX] {
                let mut b = head.clone();
                b[at + t.name.len() + 4..][..8].copy_from_slice(&wrong.to_le_bytes());
                // The width of the main model is free.
                let fine = t.name == "projector_semantic.linear1.weight" && matches!(wrong, 1 | 7 | 32);
                assert_eq!(load(&b, size).is_ok(), fine, "{} with {wrong}", t.name);
            }
        }
        for key in [
            "llama.block_count",
            "llama.context_length",
            "llama.embedding_length",
            "llama.feed_forward_length",
            "llama.attention.head_count",
            "llama.attention.head_count_kv",
            "llama.attention.key_length",
            "llama.rope.dimension_count",
        ] {
            for wrong in [0u32, 1, 3, 5000, u32::MAX] {
                let mut b = head.clone();
                b[find(key) + key.len() + 4..][..4].copy_from_slice(&wrong.to_le_bytes());
                // A shorter model or context is a model too, and the engine corrects a rotation wider than the head.
                let fine = match key {
                    "llama.block_count" => matches!(wrong, 1 | 3),
                    "llama.context_length" => wrong == 5000,
                    "llama.rope.dimension_count" => wrong >= 5000,
                    _ => false,
                };
                assert_eq!(load(&b, size).is_ok(), fine, "{key} = {wrong}");
            }
        }
        std::fs::remove_file(&tmp).unwrap();

        let m = Arc::new(Tts::load(&path).unwrap());
        let d = m.hidden_size();
        let mut t = Talk::new(Arc::clone(&m), Sampling::default()).unwrap();
        assert!(t.next_code().unwrap().is_none());
        assert!(t.text(&[1, 2], &vec![0.0; d], false).is_err());
        assert!(t.text(&[m.n_text() as u32], &vec![0.0; d], false).is_err());
        assert!(t.text(&[1], &vec![f32::NAN; d], false).is_err());
        assert!(t.text(&vec![1; 5000], &vec![0.0; 5000 * d], false).is_err());
        t.text(&[1], &vec![0.0; d], true).unwrap();
        assert!(t.text(&[1], &vec![0.0; d], true).is_err());
        assert!(t.next_code().is_ok());

        // A full context: the next text starts a new one, with the codes that a fresh speech gives.
        let speak = |pos: usize| {
            let mut t = Talk::new(Arc::clone(&m), Sampling::default()).unwrap();
            t.pos = pos;
            t.text(&[1, 2, 3], &vec![0.0; 3 * d], true).unwrap();
            let codes: Vec<u32> = std::iter::from_fn(|| t.next_code().unwrap()).collect();
            (codes, t.pos)
        };
        let room = m.cfg.n_ctx_train / PAGE * PAGE;
        assert_eq!(speak(room - 20), speak(0));
        assert!(speak(room - 5 - 90).1 <= room);
    }

    /// Conditions, hidden states, scores and probabilities against numbers of the PyTorch code
    /// (scripts/minicpmo_tts_reference.py), whose codes are read back so that every step has the same past:
    /// `OCAK_TEST_MINICPMO_SPEECH=<folder of the GGUF files> OCAK_TEST_MINICPMO_TTS=<fixture.gguf>`.
    #[test]
    #[ignore]
    fn matches_the_reference() {
        let f = GgufFile::open(std::env::var("OCAK_TEST_MINICPMO_TTS").expect("set OCAK_TEST_MINICPMO_TTS")).unwrap();
        let get = |n: &str| f.try_tensor_to_f32(f.tensor(n).unwrap()).unwrap();
        let ints = |n: &str| -> Vec<u32> {
            let b = f.tensor_data(f.tensor(n).unwrap());
            b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let rel = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
            (d / b.iter().map(|b| b * b).sum::<f32>()).sqrt()
        };
        let t = Instant::now();
        let other = std::env::var_os("OCAK_TEST_MINICPMO_TTS_FILE").map(std::path::PathBuf::from);
        let quantized = other.is_some();
        let m = Arc::new(Tts::load(&other.or_else(file).expect("no model")).unwrap());
        let loaded = t.elapsed();
        let mut talk = Talk::new(Arc::clone(&m), Sampling::default()).unwrap();
        println!("loaded in {loaded:.2?}, a new speech in {:.2?}", t.elapsed() - loaded);
        let (steps, codes) = (ints("steps"), ints("codes"));
        let (hidden, scores, probabilities) = (get("hidden"), get("logits"), get("probabilities"));
        let (mut at, mut worst) = (0, [0f32; 4]);
        let (mut best, mut took, mut apart) = (0, 0.0, 0.0);
        for (i, n) in steps.iter().enumerate() {
            let last = i + 1 == steps.len();
            let before = talk.unread.len();
            talk.text(&ints(&format!("{i}.tokens")), &get(&format!("{i}.hidden")), last)
                .unwrap();
            worst[0] = worst[0].max(rel(&talk.unread[before..].concat(), &get(&format!("{i}.condition"))));
            for _ in 0..*n {
                let t = Instant::now();
                let s = talk.scores().unwrap();
                took += t.elapsed().as_secs_f64();
                let of = |x: &[f32], n: usize| x[at * n..][..n].to_vec();
                worst[1] = worst[1].max(rel(talk.exec.hidden(), &of(&hidden, m.cfg.n_embd)));
                worst[2] = worst[2].max(rel(&s, &of(&scores, s.len())));
                let mut p = vec![0f32; s.len()];
                let c = Sampling::default().candidates(&s, &talk.codes);
                c.iter().for_each(|(c, v)| p[*c as usize] = *v);
                let want = of(&probabilities, s.len());
                worst[3] = p.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(worst[3], f32::max);
                apart += p.iter().zip(&want).map(|(a, b)| (a - b).abs()).sum::<f32>() / 2.0;
                best += (want[c[0].0 as usize] >= want.iter().fold(0.0, |a, b| f32::max(a, *b))) as usize;
                talk.take(codes[at]);
                at += 1;
            }
            assert_eq!(talk.left, 0);
        }
        println!(
            "largest differences: condition {:.1e}, hidden {:.1e}, scores {:.1e} (relative), probability {:.1e}; same best code {best} of {at}",
            worst[0], worst[1], worst[2], worst[3]
        );
        println!(
            "on average, {:.2}% of the codes would be drawn differently",
            apart / at as f32 * 100.0
        );
        println!(
            "{:.1} codes/s with reading the text: {:.2} s of speech per second of computing",
            at as f64 / took,
            at as f64 / took / 25.0
        );
        let limits = if quantized {
            [0.05, 0.2, 0.2, 0.2]
        } else {
            [1e-5, 0.02, 0.02, 0.02]
        };
        assert!(worst.iter().zip(limits).all(|(w, l)| *w < l));
    }
}
