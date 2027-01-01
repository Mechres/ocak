use crate::exec::NO_TOKEN;

#[derive(Debug, Clone)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    /// Added to the logits of these tokens (OpenAI `logit_bias`).
    pub logit_bias: std::sync::Arc<[(u32, f32)]>,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            seed: 0,
            logit_bias: Default::default(),
        }
    }
}

impl SamplerParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Default::default()
        }
    }

    /// Whether the token is the one with the largest logit: nothing changes the logits, and nothing is drawn.
    pub fn is_plain_greedy(&self) -> bool {
        self.temperature <= 0.0
            && (self.repeat_penalty - 1.0).abs() < 1e-6
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.logit_bias.is_empty()
    }

    /// How many of the best tokens `Sampler` looks at, if it is a few. The others need not be right then.
    pub(crate) fn looks_at(&self) -> Option<usize> {
        let as_is =
            self.repeat_penalty == 1.0 && self.presence_penalty == 0.0 && self.frequency_penalty == 0.0 && self.logit_bias.is_empty();
        match self.top_k {
            _ if !as_is => None,
            _ if self.temperature <= 0.0 => Some(1),
            k => Some(k).filter(|k| (1..=64).contains(k)),
        }
    }

    fn add_bias(&self, logits: &mut [f32]) {
        for &(t, b) in self.logit_bias.iter() {
            if let Some(l) = logits.get_mut(t as usize).filter(|l| l.is_finite() && b.is_finite()) {
                *l += b;
            }
        }
    }
}

pub struct Sampler {
    p: SamplerParams,
    state: u64,
    recent: Vec<u32>,
    cand_buf: Vec<(u32, f32)>,
    w_buf: Vec<f32>,
    penalty_buf: Vec<u32>,
}

pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl Sampler {
    pub fn new(p: SamplerParams) -> Self {
        // seed 0 = random, unless OCAK_SEED fixes it (reproducible sampled runs for testing).
        let env_seed = std::env::var("OCAK_SEED")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v != 0);
        let seed = if let (0, Some(es)) = (p.seed, env_seed) {
            es
        } else if p.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1)
        } else {
            p.seed
        };
        Self {
            p,
            state: seed,
            recent: Vec::new(),
            cand_buf: Vec::new(),
            w_buf: Vec::new(),
            penalty_buf: Vec::new(),
        }
    }

    pub fn params(&self) -> &SamplerParams {
        &self.p
    }

    /// The state of the random numbers to come.
    pub(crate) fn state(&self) -> u64 {
        self.state
    }

    fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn accept(&mut self, tok: u32) {
        self.recent.push(tok);
        if self.recent.len() > self.p.repeat_last_n.max(1) * 4 {
            let drop = self.recent.len() - self.p.repeat_last_n.max(1);
            self.recent.drain(..drop);
        }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if all_nan(logits) {
            return NO_TOKEN;
        }
        let mut p = self.p.clone();
        if !p.repeat_penalty.is_finite() || p.repeat_penalty <= 0.0 {
            p.repeat_penalty = 1.0;
        }
        if !p.frequency_penalty.is_finite() {
            p.frequency_penalty = 0.0;
        }
        if !p.presence_penalty.is_finite() {
            p.presence_penalty = 0.0;
        }
        if !p.temperature.is_finite() {
            p.temperature = 0.0;
        }
        if !p.top_p.is_finite() || p.top_p <= 0.0 {
            p.top_p = 1.0;
        }
        if !p.min_p.is_finite() || p.min_p < 0.0 {
            p.min_p = 0.0;
        }
        p.add_bias(logits);
        if p.repeat_last_n > 0 && (p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
            let start = self.recent.len().saturating_sub(p.repeat_last_n);
            let slice = &self.recent[start..];
            if !slice.is_empty() {
                self.penalty_buf.clear();
                self.penalty_buf.extend_from_slice(slice);
                self.penalty_buf.sort_unstable();
                let mut i = 0usize;
                while i < self.penalty_buf.len() {
                    let t = self.penalty_buf[i];
                    let mut c = 1u32;
                    while i + (c as usize) < self.penalty_buf.len() && self.penalty_buf[i + (c as usize)] == t {
                        c += 1;
                    }
                    i += c as usize;
                    let Some(l) = logits.get_mut(t as usize) else { continue };
                    if l.is_finite() {
                        if *l > 0.0 {
                            *l /= p.repeat_penalty
                        } else {
                            *l *= p.repeat_penalty
                        }
                        *l -= c as f32 * p.frequency_penalty + p.presence_penalty;
                    }
                }
            }
        }
        if p.temperature <= 0.0 {
            return argmax_f32(logits);
        }
        let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
        if p.top_k > 0 && p.top_k <= 1024 {
            // Small top-k: one streaming pass keeping the k largest (no copy of the whole
            // vocabulary, no full partition), reusing `self.cand_buf`.
            let mut cand = std::mem::take(&mut self.cand_buf);
            top_k_scan_into(logits, p.top_k, &mut cand);
            if cand.is_empty() {
                self.cand_buf = cand;
                return 0;
            }
            cand.sort_by(cmp);
            let picked = self.sample_sorted(&cand, &p);
            self.cand_buf = cand;
            return picked;
        }
        if p.top_k == 0 && p.top_p >= 1.0 && p.min_p > 0.0 && p.min_p <= 1.0 {
            // min-p only (the common OpenAI-client default): a token survives iff exp((v - mx) / T) >= min_p,
            // i.e. v >= mx + T * ln(min_p). Find the maximum, then collect only the survivors (a handful of
            // tokens) instead of building a candidate for every vocabulary entry; the survivors are
            // renormalized among themselves, so the full-vocabulary softmax sum is not needed.
            let mx = max_finite_f32(logits);
            if !mx.is_finite() {
                return 0;
            }
            let thr = mx + p.temperature.max(1e-6) * p.min_p.ln();
            let mut cand = std::mem::take(&mut self.cand_buf);
            collect_ge_finite(logits, thr, &mut cand);
            cand.sort_by(cmp);
            let q = SamplerParams { min_p: 0.0, ..p.clone() };
            let picked = self.sample_sorted(&cand, &q);
            self.cand_buf = cand;
            return picked;
        }
        let mut cand = std::mem::take(&mut self.cand_buf);
        // Without top-k, tokens more than 30 temperatures below the best weigh less than e^-30 each (all of them
        // together < 1e-8 of the total): leave them out of the candidates instead of exponentiating and sorting
        // the whole vocabulary (1.2-1.4 ms per token at 248k entries).
        if p.top_k == 0 {
            let mx = max_finite_f32(logits);
            if !mx.is_finite() {
                self.cand_buf = cand;
                return 0;
            }
            let floor = mx - 30.0 * p.temperature.max(1e-6);
            collect_ge_finite(logits, floor, &mut cand);
        } else {
            cand.clear();
            cand.extend(
                logits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(i, &v)| (i as u32, v)),
            );
        }
        if cand.is_empty() {
            self.cand_buf = cand;
            return 0;
        }
        if p.top_k == 0 || p.top_k >= cand.len() {
            // No top-k truncation: avoid sorting the whole vocabulary (8 ms for 248k tokens).
            let mx = cand.iter().fold(f32::NEG_INFINITY, |a, c| a.max(c.1));
            let inv_t = 1.0 / p.temperature.max(1e-6);
            if p.top_p >= 1.0 && p.min_p <= 0.0 {
                // Plain temperature sampling: no ordering needed; reuse scratch weight buffer.
                let mut w = std::mem::take(&mut self.w_buf);
                w.clear();
                w.extend(cand.iter().map(|c| ((c.1 - mx) * inv_t).exp()));
                let sum_all: f32 = w.iter().sum();
                let mut r = self.next_f32() * sum_all;
                let mut picked = cand[cand.len() - 1].0;
                for (c, &wi) in cand.iter().zip(&w) {
                    r -= wi;
                    if r <= 0.0 {
                        picked = c.0;
                        break;
                    }
                }
                self.w_buf = w;
                self.cand_buf = cand;
                return picked;
            }
            let sum_all: f32 = cand.iter().map(|c| ((c.1 - mx) * inv_t).exp()).sum();
            // Nucleus / min-p: sort only a top-M prefix, growing M until it covers the cut. The
            // cut is decided here with full-vocabulary probabilities; `keep` is the kept prefix.
            let mut m = 256usize.min(cand.len());
            let keep;
            loop {
                if m < cand.len() {
                    cand.select_nth_unstable_by(m - 1, cmp);
                }
                cand[..m].sort_by(cmp);
                let w0 = 1.0f32; // exp(0): the top candidate
                let thr = w0 * p.min_p;
                let mut cum = 0.0f32;
                let mut cut = None;
                for (i, c) in cand[..m].iter().enumerate() {
                    let w = ((c.1 - mx) * inv_t).exp();
                    if p.min_p > 0.0 && w < thr {
                        cut = Some(i);
                        break;
                    }
                    cum += w / sum_all;
                    if p.top_p < 1.0 && cum >= p.top_p {
                        cut = Some(i + 1);
                        break;
                    }
                }
                if let Some(k) = cut {
                    keep = k;
                    break;
                }
                if m == cand.len() {
                    keep = m;
                    break;
                }
                m = (m * 4).min(cand.len());
            }
            cand.truncate(keep.max(1));
            // top_p / min_p are already applied: renormalizing over the prefix and cutting again
            // would shrink the nucleus.
            let q = SamplerParams {
                top_p: 1.0,
                min_p: 0.0,
                ..p.clone()
            };
            let picked = self.sample_sorted(&cand, &q);
            self.cand_buf = cand;
            return picked;
        } else {
            cand.select_nth_unstable_by(p.top_k - 1, cmp);
            cand.truncate(p.top_k);
            cand.sort_by(cmp);
        }
        let picked = self.sample_sorted(&cand, &p);
        self.cand_buf = cand;
        picked
    }

    /// Speculative rejection sampling (Leviathan et al.): verify `draft_tok` proposed with distribution
    /// `draft_dist` (`[(token_id, q_prob)]`) against the target `logits`. Returns `(token, accepted)`:
    /// when `accepted` is true `token == draft_tok`; when false `token` is drawn from the exact residual
    /// `norm(max(0, P - Q))` so the marginal output distribution is identical to `sample(logits)`.
    pub fn verify_draft(&mut self, logits: &mut [f32], draft_tok: u32, draft_dist: &[(u32, f32)]) -> (u32, bool) {
        if all_nan(logits) {
            return (NO_TOKEN, false);
        }
        if !self.p.temperature.is_finite() || self.p.temperature <= 0.0 || draft_dist.is_empty() {
            let tok = self.sample(logits);
            return (tok, tok == draft_tok);
        }
        let mut p = self.p.clone();
        if !p.repeat_penalty.is_finite() || p.repeat_penalty <= 0.0 {
            p.repeat_penalty = 1.0;
        }
        if !p.frequency_penalty.is_finite() {
            p.frequency_penalty = 0.0;
        }
        if !p.presence_penalty.is_finite() {
            p.presence_penalty = 0.0;
        }
        if !p.top_p.is_finite() || p.top_p <= 0.0 {
            p.top_p = 1.0;
        }
        if !p.min_p.is_finite() || p.min_p < 0.0 {
            p.min_p = 0.0;
        }
        p.add_bias(logits);
        if p.repeat_last_n > 0 && (p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
            let start = self.recent.len().saturating_sub(p.repeat_last_n);
            let slice = &self.recent[start..];
            if !slice.is_empty() {
                self.penalty_buf.clear();
                self.penalty_buf.extend_from_slice(slice);
                self.penalty_buf.sort_unstable();
                let mut i = 0;
                while i < self.penalty_buf.len() {
                    let t = self.penalty_buf[i];
                    let mut count = 1u32;
                    while i + (count as usize) < self.penalty_buf.len() && self.penalty_buf[i + (count as usize)] == t {
                        count += 1;
                    }
                    if let Some(l) = logits.get_mut(t as usize) {
                        if p.repeat_penalty != 1.0 {
                            if *l > 0.0 {
                                *l /= p.repeat_penalty;
                            } else {
                                *l *= p.repeat_penalty;
                            }
                        }
                        *l -= p.frequency_penalty * (count as f32) + p.presence_penalty;
                    }
                    i += count as usize;
                }
            }
        }
        let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
        let mx = max_finite_f32(logits);
        if !mx.is_finite() {
            return (0, draft_tok == 0);
        }
        let mut cand = std::mem::take(&mut self.cand_buf);
        let floor = mx - 30.0 * p.temperature.max(1e-6);
        if p.top_k > 0 && p.top_k <= 1024 {
            // As in `sample`: at a high temperature the floor alone keeps most of the vocabulary.
            top_k_scan_into(logits, p.top_k, &mut cand);
            cand.retain(|c| c.1 >= floor);
        } else {
            collect_ge_finite(logits, floor, &mut cand);
        }
        if cand.is_empty() {
            self.cand_buf = cand;
            return (0, draft_tok == 0);
        }
        if p.top_k > 0 && p.top_k < cand.len() {
            cand.select_nth_unstable_by(p.top_k - 1, cmp);
            cand.truncate(p.top_k);
        }
        cand.sort_by(cmp);
        let inv_t = 1.0 / p.temperature.max(1e-6);
        let mut probs = std::mem::take(&mut self.w_buf);
        probs.clear();
        probs.extend(cand.iter().map(|c| ((c.1 - mx) * inv_t).exp()));
        let sum: f32 = probs.iter().sum();
        let inv_sum = 1.0 / sum.max(1e-30);
        probs.iter_mut().for_each(|v| *v *= inv_sum);
        let mut keep = probs.len();
        if p.min_p > 0.0 {
            let thr = probs[0] * p.min_p;
            keep = probs.iter().position(|&v| v < thr).unwrap_or(keep).max(1);
        }
        if p.top_p < 1.0 {
            let mut cum = 0.0;
            let mut n = 0;
            for &v in &probs[..keep] {
                cum += v;
                n += 1;
                if cum >= p.top_p {
                    break;
                }
            }
            keep = n.max(1);
        }
        let norm: f32 = probs[..keep].iter().sum();
        let inv_norm = 1.0 / norm.max(1e-30);
        for v in &mut probs[..keep] {
            *v *= inv_norm;
        }
        let p_d = cand[..keep]
            .iter()
            .zip(&probs[..keep])
            .find(|(c, _)| c.0 == draft_tok)
            .map_or(0.0, |(_, &pr)| pr);
        let q_d = draft_dist.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0, |&(_, q)| q);
        if q_d > 0.0 && self.next_f32() * q_d < p_d {
            self.w_buf = probs;
            self.cand_buf = cand;
            return (draft_tok, true);
        }
        // Residual distribution: max(0, P(x) - Q(x)) over kept target candidates.
        let mut res_sum = 0.0f32;
        for i in 0..keep {
            let id = cand[i].0;
            let q_i = draft_dist.iter().find(|&&(tid, _)| tid == id).map_or(0.0, |&(_, q)| q);
            let r = (probs[i] - q_i).max(0.0);
            probs[i] = r;
            res_sum += r;
        }
        let picked = if res_sum > 0.0 {
            let mut u = self.next_f32() * res_sum;
            let mut out = cand[keep - 1].0;
            for i in 0..keep {
                u -= probs[i];
                if u <= 0.0 {
                    out = cand[i].0;
                    break;
                }
            }
            out
        } else {
            cand[0].0
        };
        self.w_buf = probs;
        self.cand_buf = cand;
        (picked, false)
    }

    /// Draw from candidates sorted by descending logit, applying temperature, min_p and top_p.
    fn sample_sorted(&mut self, cand: &[(u32, f32)], p: &SamplerParams) -> u32 {
        let mx = cand[0].1;
        let inv_t = 1.0 / p.temperature.max(1e-6);
        let mut probs = std::mem::take(&mut self.w_buf);
        probs.clear();
        probs.extend(cand.iter().map(|c| ((c.1 - mx) * inv_t).exp()));
        let sum: f32 = probs.iter().sum();
        let inv_sum = 1.0 / sum;
        probs.iter_mut().for_each(|v| *v *= inv_sum);
        let mut keep = probs.len();
        if p.min_p > 0.0 {
            let thr = probs[0] * p.min_p;
            keep = probs.iter().position(|&v| v < thr).unwrap_or(keep).max(1);
        }
        if p.top_p < 1.0 {
            let mut cum = 0.0;
            let mut n = 0;
            for &v in &probs[..keep] {
                cum += v;
                n += 1;
                if cum >= p.top_p {
                    break;
                }
            }
            keep = n.max(1);
        }
        let total: f32 = probs[..keep].iter().sum();
        let mut r = self.next_f32() * total;
        let mut picked = cand[keep - 1].0;
        for i in 0..keep {
            r -= probs[i];
            if r <= 0.0 {
                picked = cand[i].0;
                break;
            }
        }
        self.w_buf = probs;
        picked
    }
}

/// Whether NaN is why no logit is usable (a grammar mask adds `-inf` only).
pub(crate) fn all_nan(logits: &[f32]) -> bool {
    !logits.iter().any(|v| v.is_finite()) && logits.iter().any(|v| v.is_nan())
}

/// Maximum finite value in `logits` (or `-inf` when none is finite). Uses AVX2 when available.
fn max_finite_f32(logits: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let mx = unsafe { max_raw_avx2(logits) };
        if mx.is_finite() {
            return mx;
        }
        return logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    }
    let mut mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !mx.is_finite() {
        mx = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    }
    mx
}

/// First index attaining the maximum non-NaN value (or 0 when all values are `-inf`/NaN).
pub(crate) fn argmax_f32(logits: &[f32]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && logits.len() >= 32 {
        let mx = unsafe { max_raw_avx2(logits) };
        if mx > f32::NEG_INFINITY {
            return unsafe { first_eq_avx2(logits, mx) };
        }
        return 0;
    }
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
        .0 as u32
}

/// Collects `(idx, val)` for all finite elements `>= thr` into `out` (reusing its allocation).
fn collect_ge_finite(logits: &[f32], thr: f32, out: &mut Vec<(u32, f32)>) {
    out.clear();
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe { collect_ge_finite_avx2(logits, thr, out) };
        return;
    }
    out.extend(
        logits
            .iter()
            .enumerate()
            .filter(|(_, v)| **v >= thr && v.is_finite())
            .map(|(i, &v)| (i as u32, v)),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_raw_avx2(logits: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = logits.len();
    let p = logits.as_ptr();
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let (mut m0, mut m1, mut m2, mut m3) = (neg_inf, neg_inf, neg_inf, neg_inf);
    let mut i = 0usize;
    // `_mm256_max_ps(v, acc)` returns `acc` when `v` is NaN (x86 MAXPS keeps second operand on NaN).
    while i + 32 <= n {
        m0 = _mm256_max_ps(_mm256_loadu_ps(p.add(i)), m0);
        m1 = _mm256_max_ps(_mm256_loadu_ps(p.add(i + 8)), m1);
        m2 = _mm256_max_ps(_mm256_loadu_ps(p.add(i + 16)), m2);
        m3 = _mm256_max_ps(_mm256_loadu_ps(p.add(i + 24)), m3);
        i += 32;
    }
    let m01 = _mm256_max_ps(m0, m1);
    let m23 = _mm256_max_ps(m2, m3);
    let mut m = _mm256_max_ps(m01, m23);
    while i + 8 <= n {
        m = _mm256_max_ps(_mm256_loadu_ps(p.add(i)), m);
        i += 8;
    }
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let mut mx = _mm_cvtss_f32(_mm_max_ss(m128, _mm_shuffle_ps::<1>(m128, m128)));
    while i < n {
        let v = *p.add(i);
        if v > mx {
            mx = v;
        }
        i += 1;
    }
    mx
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_eq_avx2(logits: &[f32], target: f32) -> u32 {
    use std::arch::x86_64::*;
    let n = logits.len();
    let p = logits.as_ptr();
    let vt = _mm256_set1_ps(target);
    let mut i = 0usize;
    while i + 8 <= n {
        let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(p.add(i)), vt));
        if mask != 0 {
            return (i + mask.trailing_zeros() as usize) as u32;
        }
        i += 8;
    }
    while i < n {
        if *p.add(i) == target {
            return i as u32;
        }
        i += 1;
    }
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collect_ge_finite_avx2(logits: &[f32], thr: f32, out: &mut Vec<(u32, f32)>) {
    use std::arch::x86_64::*;
    let n = logits.len();
    let p = logits.as_ptr();
    let vthr = _mm256_set1_ps(thr);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(p.add(i));
        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(v, vthr)) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let idx = i + bit;
            let val = *p.add(idx);
            if val.is_finite() {
                out.push((idx as u32, val));
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < n {
        let val = *p.add(i);
        if val >= thr && val.is_finite() {
            out.push((i as u32, val));
        }
        i += 1;
    }
}

/// The k largest finite logits as (id, logit), unordered, in one pass over the vocabulary,
/// reusing `out` to avoid per-token heap allocations.
pub(crate) fn top_k_scan_into(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    out.clear();
    if k > 64 {
        top_k_heap_into(logits, k, out);
        return;
    }
    out.reserve(k);
    let mut idx = 0usize;
    // Phase 1: fill the first k finite logits.
    while idx < logits.len() && out.len() < k {
        let v = logits[idx];
        if v.is_finite() {
            out.push((idx as u32, v));
        }
        idx += 1;
    }
    if out.len() < k || idx >= logits.len() {
        return;
    }
    // Phase 2: hot scan over the remaining vocabulary.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe { top_k_rest_avx2(logits, idx, out) };
        return;
    }
    top_k_rest(logits, idx, out);
}

/// Position and value of the smallest candidate (the first one on ties).
fn min_cand(top: &[(u32, f32)]) -> (usize, f32) {
    top.iter()
        .enumerate()
        .fold((0usize, f32::INFINITY), |b, (i, c)| if c.1 < b.1 { (i, c.1) } else { b })
}

/// Goes on with `top_k_scan_into` from `idx`, `out` holding k finite candidates.
fn top_k_rest(logits: &[f32], idx: usize, out: &mut [(u32, f32)]) {
    let (mut min_i, mut min_v) = min_cand(out);
    // Because `min_v` is finite, `v > min_v` is false for all NaN and -inf values, so `v.is_finite()`
    // only runs on the rare elements that beat the current k-th threshold.
    for (offset, &v) in logits[idx..].iter().enumerate() {
        if v > min_v && v.is_finite() {
            out[min_i] = ((idx + offset) as u32, v);
            (min_i, min_v) = min_cand(out);
        }
    }
}

/// `top_k_rest` that skips blocks of 32 without a larger value: same replacements in the same order, so the
/// candidates come out in the same places (the later stable sort keeps that order on ties).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn top_k_rest_avx2(logits: &[f32], mut idx: usize, out: &mut [(u32, f32)]) {
    use std::arch::x86_64::*;
    let n = logits.len();
    let p = logits.as_ptr();
    let (mut min_i, mut min_v) = min_cand(out);
    while idx + 32 <= n {
        let m = _mm256_set1_ps(min_v);
        let g0 = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_loadu_ps(p.add(idx)), m);
        let g1 = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_loadu_ps(p.add(idx + 8)), m);
        let g2 = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_loadu_ps(p.add(idx + 16)), m);
        let g3 = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_loadu_ps(p.add(idx + 24)), m);
        if _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(g0, g1), _mm256_or_ps(g2, g3))) != 0 {
            for i in idx..idx + 32 {
                let v = *p.add(i);
                if v > min_v && v.is_finite() {
                    out[min_i] = (i as u32, v);
                    (min_i, min_v) = min_cand(out);
                }
            }
        }
        idx += 32;
    }
    top_k_rest(logits, idx, out);
}

/// `top_k_scan` for larger k: a min-heap of the k best, O(n log k) instead of an O(k) minimum search per
/// replacement, with the current minimum threshold cached in a register so the hot scan skips heap peeks.
fn top_k_heap_into(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    use std::cmp::{Ordering, Reverse};
    use std::collections::BinaryHeap;
    #[derive(PartialEq)]
    struct Item(f32, u32);
    impl Eq for Item {}
    impl PartialOrd for Item {
        fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Item {
        fn cmp(&self, o: &Self) -> Ordering {
            // Ties: the lower id ranks higher, so it is kept (as the linear scan's first-come order does).
            self.0.total_cmp(&o.0).then(o.1.cmp(&self.1))
        }
    }
    let mut heap: BinaryHeap<Reverse<Item>> = BinaryHeap::with_capacity(k + 1);
    let mut idx = 0usize;
    while idx < logits.len() && heap.len() < k {
        let v = logits[idx];
        if v.is_finite() {
            heap.push(Reverse(Item(v, idx as u32)));
        }
        idx += 1;
    }
    if heap.len() == k && idx < logits.len() {
        let mut min_v = heap.peek().unwrap().0 .0;
        for (offset, &v) in logits[idx..].iter().enumerate() {
            if v > min_v && v.is_finite() {
                heap.pop();
                heap.push(Reverse(Item(v, (idx + offset) as u32)));
                min_v = heap.peek().unwrap().0 .0;
            }
        }
    }
    out.clear();
    out.extend(heap.into_iter().map(|Reverse(Item(v, i))| (i, v)));
}

#[cfg(test)]
fn top_k_heap(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut out = Vec::with_capacity(k);
    top_k_heap_into(logits, k, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn min_p_only_matches_filtered_softmax() {
        // top_k = 0, top_p = 1, min_p > 0: frequencies follow the softmax over exactly the tokens whose
        // probability is at least min_p times the top token's.
        let logits = [2.0f32, 1.5, 1.0, 0.0, -1.0, -3.0];
        let (t, min_p) = (0.9f32, 0.2f32);
        let w: Vec<f64> = logits.iter().map(|&l| ((l - 2.0) / t).exp() as f64).collect();
        let kept: Vec<bool> = w.iter().map(|&x| x >= min_p as f64).collect();
        let z: f64 = w.iter().zip(&kept).filter(|(_, &k)| k).map(|(x, _)| x).sum();
        let mut sm = Sampler::new(SamplerParams {
            temperature: t,
            top_k: 0,
            top_p: 1.0,
            min_p,
            seed: 7,
            ..Default::default()
        });
        let mut cnt = [0usize; 6];
        let n = 200_000;
        for _ in 0..n {
            let mut l = logits;
            cnt[sm.sample(&mut l) as usize] += 1;
        }
        for i in 0..6 {
            let want = if kept[i] { w[i] / z } else { 0.0 };
            let got = cnt[i] as f64 / n as f64;
            assert!((got - want).abs() < 0.01, "token {i}: got {got}, want {want}");
        }
    }

    #[test]
    #[ignore = "timing probe"]
    fn min_p_only_timing_248k_vocab() {
        let mut rng = 12345u64;
        let base: Vec<f32> = (0..248_000)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                // Peaked like real LM logits: only a few hundred tokens are near the top.
                ((rng >> 40) as f32 / (1u64 << 24) as f32).powi(40) * 12.0
            })
            .collect();
        let mut sm = Sampler::new(SamplerParams {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.05,
            seed: 1,
            ..Default::default()
        });
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            let mut l = base.clone();
            sm.sample(&mut l);
        }
        println!("min_p-only sample incl. 1 MB clone: {:?} per token", t0.elapsed() / 200);
    }

    #[test]
    fn untruncated_sampling_matches_softmax() {
        // top_k = 0 paths (no full sort): frequencies follow the temperature softmax, and top_p
        // keeps exactly the smallest prefix reaching top_p.
        let logits = [2.0f32, 1.0, 0.5, 0.0, -1.0, -3.0];
        let t = 0.8f32;
        let w: Vec<f64> = logits.iter().map(|&l| ((l - 2.0) / t).exp() as f64).collect();
        let z: f64 = w.iter().sum();
        for top_p in [1.0f32, 0.8] {
            let mut sm = Sampler::new(SamplerParams {
                temperature: t,
                top_k: 0,
                top_p,
                seed: 42,
                ..Default::default()
            });
            let mut cnt = [0usize; 6];
            let n = 200_000;
            for _ in 0..n {
                let mut l = logits;
                cnt[sm.sample(&mut l) as usize] += 1;
            }
            // expected distribution after the nucleus cut
            let mut keep = 6;
            if top_p < 1.0 {
                let mut cum = 0.0;
                for (i, wi) in w.iter().enumerate() {
                    cum += wi / z;
                    if cum >= top_p as f64 {
                        keep = i + 1;
                        break;
                    }
                }
            }
            let zk: f64 = w[..keep].iter().sum();
            for i in 0..6 {
                let exp = if i < keep { w[i] / zk } else { 0.0 };
                let got = cnt[i] as f64 / n as f64;
                assert!((got - exp).abs() < 0.01, "top_p={top_p} token {i}: got {got:.4} expected {exp:.4}");
            }
        }
    }

    #[test]
    fn top_k_heap_keeps_the_same_set_as_the_scan() {
        let mut s = 7u64;
        let logits: Vec<f32> = (0..20_000)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 40) % 1000) as f32 / 10.0 // many ties
            })
            .collect();
        for k in [65usize, 200, 1000] {
            let mut a: Vec<(u32, f32)> = top_k_heap(&logits, k);
            let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
            idx.sort_by(|&x, &y| logits[y as usize].total_cmp(&logits[x as usize]).then(x.cmp(&y)));
            let mut b: Vec<(u32, f32)> = idx[..k].iter().map(|&i| (i, logits[i as usize])).collect();
            a.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            b.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            assert_eq!(a, b, "k={k}");
        }
    }

    /// The AVX2 scan gives the scalar scan's candidates, bit for bit and in the same places, and the same token.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_top_k_matches_the_scalar_scan() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = 2026u64;
        let mut u = move || (splitmix64(&mut rng) >> 40) as f32 / (1u64 << 24) as f32;
        let bits = |c: &[(u32, f32)]| c.iter().map(|c| (c.0, c.1.to_bits())).collect::<Vec<_>>();
        for case in 0..3000usize {
            let n = if case % 100 == 0 { 248_320 } else { 1 + (u() * 700.0) as usize };
            // Rounding makes ties; the last kind rises, so that nearly every value replaces a candidate.
            let step = [0.0f32, 0.0, 0.25, 2.0][case % 4];
            let rising = if case % 5 == 4 { 30.0 / n as f32 } else { 0.0 };
            let mut l: Vec<f32> = (0..n)
                .map(|i| {
                    let v = u() * 20.0 - 10.0 + if u() < 0.01 { 15.0 } else { 0.0 } + rising * i as f32;
                    if step > 0.0 {
                        (v / step).round() * step
                    } else {
                        v
                    }
                })
                .collect();
            if case % 3 == 0 {
                for v in l.iter_mut() {
                    match (u() * 40.0) as u32 {
                        0 => *v = f32::NAN,
                        1 => *v = f32::INFINITY,
                        2 => *v = f32::NEG_INFINITY,
                        3 => *v = -0.0,
                        _ => {}
                    }
                }
            }
            for top_k in [0usize, 1, 20, 40, 64] {
                let penalty = case % 2 == 1;
                let p = SamplerParams {
                    temperature: [0.7f32, 0.2, 1.5][case % 3],
                    top_k,
                    top_p: [0.95f32, 1.0, 0.5][case / 3 % 3],
                    min_p: [0.0f32, 0.05][case / 9 % 2],
                    repeat_penalty: if penalty { 1.3 } else { 1.0 },
                    presence_penalty: if penalty { 0.5 } else { 0.0 },
                    frequency_penalty: if penalty { 0.25 } else { 0.0 },
                    seed: case as u64 + 1,
                    ..Default::default()
                };
                let mut new = Sampler::new(p.clone());
                (0..80).for_each(|_| new.accept((u() * n as f32) as u32));
                let mut row = l.clone();
                let tok = new.sample(&mut row);
                if top_k == 0 || tok == NO_TOKEN {
                    continue; // no top-k scan on this path
                }
                // `row` has the penalties now. The scan as it was: fill, then the scalar rest.
                let mut old: Vec<(u32, f32)> = Vec::new();
                let mut idx = 0;
                while idx < n && old.len() < top_k {
                    if row[idx].is_finite() {
                        old.push((idx as u32, row[idx]));
                    }
                    idx += 1;
                }
                if old.len() == top_k {
                    top_k_rest(&row, idx, &mut old);
                }
                let mut got = Vec::new();
                top_k_scan_into(&row, top_k, &mut got);
                assert_eq!(bits(&got), bits(&old), "case {case}, top_k {top_k}");
                if old.is_empty() {
                    continue;
                }
                old.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut twin = Sampler::new(p.clone());
                assert_eq!(tok, twin.sample_sorted(&old, &p), "case {case}, top_k {top_k}");
                assert_eq!(new.state(), twin.state());
            }
        }
    }

    #[test]
    fn greedy_picks_max() {
        let mut s = Sampler::new(SamplerParams::greedy());
        assert_eq!(s.sample(&mut [0.1, 3.0, -1.0, f32::NEG_INFINITY]), 1);
    }
    #[test]
    fn top_k_one_is_greedy_and_seed_reproducible() {
        let p = SamplerParams {
            top_k: 1,
            temperature: 1.0,
            seed: 7,
            ..Default::default()
        };
        let mut s = Sampler::new(p);
        assert_eq!(s.sample(&mut [0.1, 3.0, 2.9]), 1);
        let p = SamplerParams {
            seed: 99,
            ..Default::default()
        };
        let (mut a, mut b) = (Sampler::new(p.clone()), Sampler::new(p));
        let l: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        for _ in 0..20 {
            assert_eq!(a.sample(&mut l.clone()), b.sample(&mut l.clone()));
        }
    }
    #[test]
    fn logit_bias_bans_and_forces_tokens() {
        let pick = |temperature, bias: &[(u32, f32)]| {
            let p = SamplerParams {
                temperature,
                seed: 3,
                logit_bias: bias.into(),
                ..Default::default()
            };
            assert!(!p.is_plain_greedy() && p.looks_at().is_none());
            let mut l = [1.0, 9.0, 2.0, f32::NEG_INFINITY];
            let mut s = Sampler::new(p);
            let (token, _) = s.verify_draft(&mut l.clone(), 1, &[(1, 1.0)]);
            (s.sample(&mut l), token)
        };
        for t in [0.0, 0.7] {
            assert_eq!(pick(t, &[(0, 100.0)]), (0, 0));
            assert_eq!(pick(t, &[(0, 50.0), (1, -100.0)]), (0, 0));
            // A token that the grammar forbids stays forbidden, and one that does not exist does no harm.
            assert_eq!(pick(t, &[(3, 100.0), (1, 50.0), (99, 5.0)]), (1, 1));
        }
    }

    #[test]
    fn repeat_penalty_demotes_seen_token() {
        let mut s = Sampler::new(SamplerParams {
            repeat_penalty: 10.0,
            ..SamplerParams::greedy()
        });
        s.accept(1);
        assert_eq!(s.sample(&mut [1.0, 2.0, 1.5]), 2);
    }

    #[test]
    fn degenerate_and_nan_params_do_not_panic() {
        let p = SamplerParams {
            temperature: f32::NAN,
            top_p: f32::NAN,
            min_p: f32::NAN,
            repeat_penalty: 0.0,
            frequency_penalty: f32::NAN,
            presence_penalty: f32::NAN,
            ..Default::default()
        };
        let mut s = Sampler::new(p);
        s.accept(0);
        assert_eq!(s.sample(&mut [1.0, 5.0, f32::NAN]), 1);
    }

    #[test]
    fn nan_logits_give_no_token() {
        let (nan, masked) = (f32::NAN, f32::NEG_INFINITY);
        for temperature in [0.0, 0.8] {
            let mut s = Sampler::new(SamplerParams {
                temperature,
                ..Default::default()
            });
            assert_eq!(s.sample(&mut [nan; 40]), NO_TOKEN);
            assert_eq!(s.sample(&mut [masked, nan, masked]), NO_TOKEN);
            assert_eq!(s.sample(&mut [masked; 3]), 0, "a mask that allows nothing is no NaN");
            assert_eq!(s.verify_draft(&mut [nan; 3], 0, &[(0, 1.0)]), (NO_TOKEN, false));
        }
    }
}

#[cfg(test)]
mod speed {
    use super::*;
    #[test]
    #[ignore = "benchmark"]
    fn sampler_speed() {
        let n = 248_320usize;
        let mut s = 12345u64;
        let base: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 40) as f32 / 16777216.0) * 20.0 - 10.0
            })
            .collect();
        // A model-like distribution: most logits far below a few dozen plausible tokens.
        let peaked: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 5000 == 0 { 12.0 + v / 4.0 } else { v - 8.0 })
            .collect();
        // Typical LLM logits: a handful of candidates some 20-30 above a bulk spread around zero.
        let model: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 5000 == 0 { 24.0 + v / 4.0 } else { v / 3.0 })
            .collect();
        for (name, logits) in [("uniform", &base), ("peaked", &peaked), ("model-like", &model)] {
            for (k, p) in [(40usize, 0.95f32), (200, 0.95), (1000, 0.95), (0, 0.95), (0, 1.0)] {
                let mut sm = Sampler::new(SamplerParams {
                    temperature: 0.7,
                    top_k: k,
                    top_p: p,
                    ..Default::default()
                });
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    let mut l = logits.clone();
                    std::hint::black_box(sm.sample(&mut l));
                }
                eprintln!("{name} top_k={k} top_p={p}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / 20.0);
            }
        }
    }
}

#[cfg(test)]
mod tiny_temperature_tests {
    use super::*;

    #[test]
    fn a_tiny_temperature_takes_the_best_token() {
        let p = SamplerParams {
            temperature: 1e-39,
            ..Default::default()
        };
        let best = Sampler::new(p.clone()).sample_sorted(&[(7, 3.0), (8, 2.0), (9, 1.0)], &p);
        assert_eq!(best, 7);
    }
}
