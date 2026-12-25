//! Block diffusion (DiffusionGemma): instead of one token after another the model writes a canvas of tokens at once.
//!
//! A canvas starts as random tokens. Every step runs it through the model, where its tokens see the text before it and
//! each other, and gives each position a distribution. The surest positions keep a token drawn from theirs, the others
//! get a new random one, and the next step also sees what this one expected (self-conditioning). Once the best tokens
//! stop changing and the model is sure of them they are the text, which is then evaluated like a prompt for the next
//! canvas.

use ocak_gguf::{GgufFile, TensorInfo};

use crate::exec::EngineError;
use crate::sampler::splitmix64;

/// Tokens below this probability are left out of the expected embedding that self-conditioning reads, so at most
/// `1 / SOFT_MIN` count per position.
pub(crate) const SOFT_MIN: f32 = 1.0 / 2048.0;

#[derive(Debug, Clone)]
pub struct CanvasConfig {
    /// Tokens of a canvas.
    pub len: usize,
    pub max_steps: usize,
    /// The temperature falls from the second to the first over `max_steps`.
    pub t_min: f32,
    pub t_max: f32,
    /// Positions are kept, surest first, until their entropies add up to this.
    pub entropy_bound: f32,
    /// A canvas is done when its best tokens did not change for this many steps ...
    pub stability: usize,
    /// ... and the mean entropy is below this.
    pub confidence: f32,
    /// Output multiplier of each layer for the tokens of a canvas (`ModelConfig::layer_out_scale` is for the text).
    pub out_scale: Vec<f32>,
}

impl CanvasConfig {
    pub(crate) fn from_gguf(g: &GgufFile, n_layer: usize) -> Result<Self, EngineError> {
        let int = |k: &str, d: usize| g.get_u64(&format!("diffusion.{k}")).map_or(d, |v| v as usize);
        let real = |k: &str, d: f32| g.get_f64(&format!("diffusion.{k}")).map_or(d, |v| v as f32);
        let c = Self {
            len: int("canvas_length", 0),
            max_steps: int("eb_max_steps", 48),
            t_min: real("eb_t_min", 0.4),
            t_max: real("eb_t_max", 0.8),
            entropy_bound: real("eb_entropy_bound", 0.1),
            stability: int("eb_stability_threshold", 1),
            confidence: real("eb_confidence_threshold", 0.005),
            out_scale: (0..n_layer)
                .map(|i| scalar(g, &format!("blk.{i}.layer_output_scale.weight")))
                .collect(),
        };
        // Batches of 16 rows and more share the attention kernel that lets the tokens of a block see each other.
        let ok = (16..=256).contains(&c.len)
            && (1..=1024).contains(&c.max_steps)
            && c.t_min.is_finite()
            && c.t_max.is_finite()
            && c.t_min >= 0.05
            && c.t_max >= c.t_min
            && c.entropy_bound.is_finite()
            && c.confidence.is_finite();
        if ok {
            Ok(c)
        } else {
            Err(EngineError::Unsupported(format!(
                "canvas of {} tokens in {} steps at temperature {}..{}",
                c.len, c.max_steps, c.t_min, c.t_max
            )))
        }
    }
}

/// The FFN that self-conditioning reads the expected embeddings through: norm, gate, up, down.
pub(crate) fn self_conditioning(g: &GgufFile, n_embd: usize) -> Result<[&TensorInfo; 4], EngineError> {
    let names = ["pre_norm", "gate", "up", "down"];
    let [norm, gate, up, down] = names.map(|n| g.tensor(&format!("self_cond_{n}.weight")));
    let (Some(norm), Some(gate), Some(up), Some(down)) = (norm, gate, up, down) else {
        return Err(EngineError::Unsupported("canvas model without self_cond tensors".into()));
    };
    let ff = gate.n_rows();
    let shape = |t: &TensorInfo, k: usize, m: usize| t.n_cols() == k && t.n_rows() == m && ocak_cpu::gemv::supported(t.ty);
    let ok = norm.n_elems() == n_embd as u64
        && (1..=1 << 20).contains(&ff)
        && shape(gate, n_embd, ff)
        && shape(up, n_embd, ff)
        && shape(down, ff, n_embd);
    if ok {
        Ok([norm, gate, up, down])
    } else {
        Err(EngineError::Unsupported("self_cond tensors of unexpected shape or type".into()))
    }
}

/// A tensor of one value, 1 when the model has none.
pub(crate) fn scalar(g: &GgufFile, name: &str) -> f32 {
    g.tensor(name)
        .and_then(|t| g.try_tensor_to_f32(t).ok()?.first().copied())
        .unwrap_or(1.0)
}

/// One pass over a canvas (`Executor::denoise`).
pub struct CanvasStep<'a> {
    pub tokens: &'a [u32],
    /// Position of the first one, everything before it being evaluated.
    pub pos: usize,
    pub temp: f32,
    /// The first step of a canvas has no earlier one to condition on.
    pub first: bool,
    pub seed: u32,
}

/// What a step says about each position.
#[derive(Debug, Clone, Default)]
pub struct CanvasGuess {
    pub best: Vec<u32>,
    /// Drawn at the temperature of the step.
    pub drawn: Vec<u32>,
    pub entropy: Vec<f32>,
}

/// The tokens of a canvas from its first random ones to the text.
pub(crate) struct Denoiser<'a> {
    c: &'a CanvasConfig,
    n_vocab: u32,
    rng: &'a mut u64,
    tokens: Vec<u32>,
    best: Vec<u32>,
    held: usize,
    pub steps: usize,
    seed: u32,
}

fn next_u32(state: &mut u64) -> u32 {
    (splitmix64(state) >> 32) as u32
}

impl<'a> Denoiser<'a> {
    pub fn new(c: &'a CanvasConfig, n_vocab: usize, rng: &'a mut u64) -> Self {
        let mut d = Self {
            c,
            n_vocab: n_vocab as u32,
            rng,
            tokens: Vec::new(),
            best: Vec::new(),
            held: 0,
            steps: 0,
            seed: 0,
        };
        d.tokens = (0..c.len).map(|_| d.any_token()).collect();
        d.seed = next_u32(d.rng);
        d
    }

    fn any_token(&mut self) -> u32 {
        ((next_u32(self.rng) as u64 * self.n_vocab as u64) >> 32) as u32
    }

    pub fn step(&self, pos: usize) -> CanvasStep<'_> {
        let left = (self.c.max_steps - self.steps) as f32 / self.c.max_steps as f32;
        CanvasStep {
            tokens: &self.tokens,
            pos,
            temp: self.c.t_min + (self.c.t_max - self.c.t_min) * left,
            first: self.steps == 0,
            seed: self.seed,
        }
    }

    /// Takes the result of `step`; the text once it is there.
    pub fn update(&mut self, g: CanvasGuess) -> Option<Vec<u32>> {
        let n = self.c.len;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| g.entropy[a].total_cmp(&g.entropy[b]));
        let mut keep = vec![false; n];
        let mut sum = 0f64;
        for i in order {
            if sum > self.c.entropy_bound as f64 {
                break;
            }
            keep[i] = true;
            sum += g.entropy[i] as f64;
        }
        for i in 0..n {
            let other = self.any_token();
            self.tokens[i] = if keep[i] { g.drawn[i] } else { other };
        }
        self.seed = next_u32(self.rng);
        self.steps += 1;
        self.held = if self.best == g.best { self.held + 1 } else { 0 };
        self.best = g.best;
        let mean = g.entropy.iter().sum::<f32>() / n as f32;
        let sure = self.held >= self.c.stability && mean < self.c.confidence;
        (sure || self.steps == self.c.max_steps).then(|| std::mem::take(&mut self.best))
    }
}

fn hash(x: u32) -> u32 {
    let s = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

/// Gumbel noise of token `v` in the row whose key is `hash(seed + row)`; canvas_sample.comp computes the same.
fn gumbel(key: u32, v: u32) -> f32 {
    let u = ((hash(key ^ v) >> 9) as f32 + 0.5) / (1u32 << 23) as f32;
    -(-u.ln()).ln()
}

/// The largest value `gumbel` gives.
const GUMBEL_MAX: f32 = 16.7;

/// Best token, drawn token and entropy of one position, which leaves its probabilities in `logits`.
pub(crate) fn sample_row(logits: &mut [f32], step: &CanvasStep, row: usize) -> (u32, u32, f32) {
    let inv = 1.0 / step.temp;
    let (mut top, mut best) = (f32::NEG_INFINITY, 0);
    for (v, x) in logits.iter_mut().enumerate() {
        *x *= inv;
        if *x > top {
            (top, best) = (*x, v);
        }
    }
    let key = hash(step.seed.wrapping_add(row as u32));
    let (mut z, mut s) = (0f64, 0f64);
    let (mut drawn, mut high) = (best, f32::NEG_INFINITY);
    for (v, x) in logits.iter_mut().enumerate() {
        let d = *x - top;
        if d + GUMBEL_MAX >= high {
            let y = d + gumbel(key, v as u32);
            if y > high {
                (high, drawn) = (y, v);
            }
        }
        *x = d.exp();
        z += *x as f64;
        s += (*x * d) as f64;
    }
    let inv = (1.0 / z) as f32;
    logits.iter_mut().for_each(|x| *x *= inv);
    (best as u32, drawn as u32, (z.ln() - s / z).max(0.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> CanvasConfig {
        CanvasConfig {
            len: 16,
            max_steps: 8,
            t_min: 0.4,
            t_max: 0.8,
            entropy_bound: 0.1,
            stability: 1,
            confidence: 0.005,
            out_scale: Vec::new(),
        }
    }

    #[test]
    fn sure_canvas_stops_and_unsure_positions_get_new_tokens() {
        let c = config();
        let mut rng = 1;
        let mut d = Denoiser::new(&c, 1000, &mut rng);
        assert_eq!(d.step(5).temp, 0.8);
        let guess = |entropy: f32| CanvasGuess {
            best: vec![7; 16],
            drawn: vec![8; 16],
            entropy: (0..16).map(|i| if i < 4 { 0.0 } else { entropy }).collect(),
        };
        assert!(d.update(guess(3.0)).is_none());
        // Four free ones and the one that crosses the bound.
        assert_eq!(d.step(5).tokens.iter().filter(|&&t| t == 8).count(), 5);
        assert!(!d.step(5).first);
        assert!(d.update(guess(3.0)).is_none(), "stable but unsure");
        assert_eq!(d.update(guess(0.0)), Some(vec![7; 16]));
        assert_eq!(d.steps, 3);
    }

    #[test]
    fn unsure_canvas_ends_after_the_last_step() {
        let c = config();
        let mut rng = 1;
        let mut d = Denoiser::new(&c, 1000, &mut rng);
        let guess = CanvasGuess {
            best: vec![7; 16],
            drawn: vec![8; 16],
            entropy: vec![2.0; 16],
        };
        let n = (1..20).find(|_| d.update(guess.clone()).is_some());
        assert_eq!(n, Some(8));
    }

    #[test]
    fn drawn_tokens_follow_the_distribution() {
        let step = CanvasStep {
            tokens: &[],
            pos: 0,
            temp: 0.5,
            first: true,
            seed: 9,
        };
        let (mut hits, n) = ([0usize; 3], 20_000);
        for row in 0..n {
            // At temperature 0.5: 0.6, 0.3, 0.1.
            let mut l = [0.6f32, 0.3, 0.1].map(|p| p.ln() * 0.5);
            let (best, drawn, h) = sample_row(&mut l, &step, row);
            assert_eq!(best, 0);
            assert!((h - 0.8979).abs() < 1e-3 && (l[1] - 0.3).abs() < 1e-5);
            hits[drawn as usize] += 1;
        }
        for (h, p) in hits.iter().zip([0.6, 0.3, 0.1]) {
            assert!((*h as f64 / n as f64 - p).abs() < 0.015, "{hits:?}");
        }
    }
}
