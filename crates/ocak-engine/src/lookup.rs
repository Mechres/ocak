//! Prompt-lookup drafts: the tokens that followed an earlier occurrence of the latest ones, and when they are worth a try.

/// The longest match that is told apart; a copied passage reaches it soon.
const MAX_MATCH: usize = 32;

/// Finds the most recent earlier occurrence of the longest suffix n-gram (6-gram, then 4-gram for precision on repetitive
/// code/JSON, falling back to 3-gram; shorter matches are too noisy) of `tokens`. Returns up to `k` tokens that followed it
/// and how many tokens before them match, at most `MAX_MATCH`.
pub(crate) fn lookup_draft(tokens: &[u32], k: usize) -> (Vec<u32>, usize) {
    const WINDOW: usize = 32 * 1024;
    let len = tokens.len();
    if k == 0 || len < 4 {
        return (Vec::new(), 0);
    }
    let lo = len.saturating_sub(WINDOW);
    for n in [6usize, 4usize, 3usize] {
        if len < n + 1 {
            continue;
        }
        let suffix = &tokens[len - n..];
        let s0 = suffix[0];
        let s_last = suffix[n - 1];
        // Candidate start `i` has tokens[i..i+n] == suffix and at least one token after it.
        let mut i = len - n - 1;
        loop {
            if tokens[i] == s0 && tokens[i + n - 1] == s_last && tokens[i..i + n] == *suffix {
                let from = i + n;
                let take = k.min(len - from);
                if take > 0 {
                    let same = tokens[..i].iter().rev().zip(tokens[..len - n].iter().rev());
                    let more = same.take(MAX_MATCH - n).take_while(|(a, b)| a == b).count();
                    return (tokens[from..from + take].to_vec(), n + more);
                }
            }
            if i == lo {
                break;
            }
            i -= 1;
        }
    }
    (Vec::new(), 0)
}

/// Decides which matches are worth verifying. A verify costs little more than a plain step on a dense model in VRAM, but
/// about three of them on a MoE model with experts in host memory (Cascade-3 on 12 GB), where most short matches lose time.
/// So steps are timed, and the more time drafts have lost, the longer a match has to be. A copied passage has long matches
/// after a few tokens and wins the time back.
#[derive(Debug)]
pub(crate) struct LookupGate {
    /// Seconds of a plain step, 0 until one was timed.
    plain: f64,
    /// What a verify costs, in plain steps.
    cost: f64,
    /// Plain steps lost to drafts lately, negative when they saved time.
    owed: f64,
}

impl Default for LookupGate {
    fn default() -> Self {
        Self {
            plain: 0.0,
            cost: 1.0,
            owed: 0.0,
        }
    }
}

impl LookupGate {
    /// A verify up to this many plain steps long may go wrong now and then.
    const CHEAP: f64 = 1.25;
    /// The most plain steps that good drafts are remembered for.
    const CREDIT: f64 = 3.0;

    /// A new answer starts without debts, but knows what a verify costs.
    pub fn new_turn(&mut self) {
        self.owed = self.floor();
    }

    fn floor(&self) -> f64 {
        2.0 * (self.cost - Self::CHEAP).max(0.0)
    }

    /// Whether to verify the draft of a match of `len` tokens.
    pub fn worth(&self, len: usize) -> bool {
        let need = 3.0 + 4.0 * (self.owed - 1.0).max(0.0);
        self.plain > 0.0 && len as f64 >= need.min(MAX_MATCH as f64)
    }

    /// A step without a draft.
    pub fn plain_step(&mut self, secs: f64) {
        self.plain = if self.plain > 0.0 {
            // A single slow step (another program, a page fault) should not count for much.
            0.9 * self.plain + 0.1 * secs.min(4.0 * self.plain)
        } else {
            secs
        };
        // Debts fade, so that shorter matches get another chance, and so does credit.
        let floor = self.floor();
        self.owed = floor + 0.985 * (self.owed - floor);
    }

    /// A verified draft that produced `tokens` (at least one).
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        if self.plain == 0.0 {
            return;
        }
        let cost = (secs / self.plain).min(10.0);
        self.cost = 0.5 * self.cost + 0.5 * cost;
        self.owed = (self.owed + cost - tokens as f64).clamp(-Self::CREDIT, 10.0);
    }
}

#[cfg(test)]
mod tests {
    use super::{lookup_draft, LookupGate};

    #[test]
    fn finds_latest_repeat() {
        let draft = |t: &[u32], k| lookup_draft(t, k).0;
        // ... 1 2 3 4 5 ... 1 2 3 | -> 4 5
        assert_eq!(draft(&[9, 1, 2, 3, 4, 5, 8, 1, 2, 3], 3), vec![4, 5, 8]);
        // most recent earlier occurrence wins
        assert_eq!(draft(&[1, 2, 3, 7, 7, 1, 2, 3, 6, 6, 1, 2, 3], 2), vec![6, 6]);
        // a 2-token match alone is not enough
        assert!(draft(&[5, 6, 7, 8, 0, 6, 7], 2).is_empty());
        // never reads past the end; no match -> empty
        assert!(draft(&[1, 2, 3, 4, 5, 6], 3).is_empty());
        assert!(draft(&[1, 2, 3], 3).is_empty());
        // a 4-gram match wins over a closer spurious 3-gram match
        assert_eq!(draft(&[10, 1, 2, 3, 99, 98, 20, 1, 2, 3, 77, 76, 10, 1, 2, 3], 2), vec![99, 98]);
    }

    #[test]
    fn counts_the_whole_match() {
        let len = |t: &[u32]| lookup_draft(t, 2).1;
        assert_eq!(len(&[9, 1, 2, 3, 4, 5, 8, 1, 2, 3]), 3);
        // The whole text before the repeat matches.
        let twice: Vec<u32> = (0..10).chain(0..9).collect();
        assert_eq!(len(&twice), 9);
        let long: Vec<u32> = (0..100).chain(0..99).collect();
        assert_eq!(len(&long), super::MAX_MATCH);
    }

    /// Plain steps' worth of time for `n` tokens whose match length and accepted drafts are `text(token index)`, with a
    /// verify that takes `cost` plain steps.
    fn run(g: &mut LookupGate, n: usize, cost: f64, text: impl Fn(usize) -> (usize, usize)) -> f64 {
        let (mut done, mut t) = (0, 0.0);
        g.new_turn();
        while done < n {
            let (len, accepted) = text(done);
            let (steps, k) = if len > 0 && g.worth(len) { (cost, 1 + accepted) } else { (1.0, 1) };
            if len > 0 && g.worth(len) {
                g.drafted_step(steps * 0.01, k);
            } else {
                g.plain_step(steps * 0.01);
            }
            done += k;
            t += steps;
        }
        t
    }

    #[test]
    fn short_wrong_matches_stop_costing() {
        // Every fourth token has a chance match that is wrong.
        let noise = |i: usize| if i.is_multiple_of(4) { (4, 0) } else { (0, 0) };
        let mut g = LookupGate::default();
        assert!(run(&mut g, 400, 3.0, noise) < 1.03 * 400.0);
        // Later answers know the price.
        assert!(run(&mut g, 400, 3.0, noise) < 1.02 * 400.0);
    }

    #[test]
    fn copied_text_is_drafted() {
        // A verify of 3 plain steps that gives 4 tokens, from 200 tokens of copied text on.
        let copy = |i: usize| if i < 200 { (0, 0) } else { ((i - 199).min(32), 3) };
        let mut g = LookupGate::default();
        for _ in 0..2 {
            assert!(run(&mut g, 600, 3.0, copy) < 200.0 + 0.82 * 400.0);
        }
        // Cheap verifies: drafts from the first short match on, also when half of them fail.
        let mut g = LookupGate::default();
        let mixed = |i: usize| if i.is_multiple_of(2) { (3, 2) } else { (3, 0) };
        assert!(run(&mut g, 400, 1.15, mixed) < 0.75 * 400.0);
    }
}
