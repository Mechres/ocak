//! Prompt-lookup drafts: the tokens that followed an earlier occurrence of the latest ones, and when they are worth a try.
//!
//! `Runs` keeps every run of three tokens in a hash table with a chain of earlier occurrences, so a lookup walks at most
//! 24 candidates instead of scanning the whole window. `Lookup` keeps the conversation (`said`) and the numbered-line
//! sources prepared from the prompt (`ready`, see `source.rs`) apart, learns how often guesses of each match length
//! and source come true, and only proposes as many tokens as that rate pays for.

use ocak_tok::Tokenizer;
use std::collections::HashMap;

use crate::source::Sources;

/// The longest match that is told apart; a copied passage reaches it soon.
const MAX_MATCH: usize = 40;
/// How many earlier occurrences of a trigram are compared.
const CANDIDATES: usize = 24;
/// At least this many tokens are guessed for a good match; longer guesses need a matching acceptance rate.
const MIN_GUESS: usize = 3;
/// Token between prepared source texts (never a real token id).
const SEP: u32 = u32::MAX;

/// Text, and where every run of three tokens in it occurred last.
#[derive(Default)]
struct Runs {
    text: Vec<u32>,
    head: HashMap<[u32; 3], u32>,
    /// End of the previous occurrence of the three tokens that end at each position.
    prev: Vec<u32>,
}

impl Runs {
    fn push(&mut self, t: u32) {
        self.text.push(t);
        let n = self.text.len();
        let link = if n >= 3 {
            self.head.insert([self.text[n - 3], self.text[n - 2], t], n as u32).unwrap_or(0)
        } else {
            0
        };
        self.prev.push(link);
    }

    /// (end of the place that matches the end of `h` best, its length): the longest, then the latest.
    fn best(&self, mut at: usize, h: &[u32]) -> Option<(usize, usize)> {
        let mut best = None;
        for _ in 0..CANDIDATES {
            if at == 0 {
                break;
            }
            let len = (0..at.min(MAX_MATCH).min(h.len()))
                .take_while(|&i| self.text[at - 1 - i] == h[h.len() - 1 - i])
                .count();
            // Only a place with something after it to copy.
            let follows = self.text.get(at).is_some_and(|&t| t != SEP);
            if follows && best.is_none_or(|b: (usize, usize)| len > b.1) {
                best = Some((at, len));
            }
            at = self.prev[at - 1] as usize;
        }
        best
    }
}

/// Finds where the last few tokens occurred before and proposes what followed. Free to ask, often right in code, quotes,
/// edits and tables. Keeps track of how often guesses come true, by length of the match, and only proposes those that pay.
/// `said` is the chat, `ready` its files the way the model would write them (`source.rs`); each has four rates of its own.
pub(crate) struct Lookup {
    said: Runs,
    ready: Runs,
    sources: Sources,
    rate: [f32; 8],
    class: usize,
}

impl Default for Lookup {
    fn default() -> Self {
        Self {
            said: Runs::default(),
            ready: Runs::default(),
            sources: Sources::default(),
            // Long matches are nearly always right: the first answer should not have to find that out in small steps.
            rate: [0.35, 0.5, 0.9, 0.95, 0.35, 0.5, 0.9, 0.95],
            class: 0,
        }
    }
}

impl Lookup {
    /// A new answer starts with its prompt in the conversation index and the prompt's prepared sources ready.
    pub(crate) fn start_prompt(&mut self, tk: &Tokenizer, tokens: &[u32]) {
        self.set_sources(tk, tokens);
        self.resync_said(tokens);
    }

    /// Replaces the numbered-line sources with what is prepared from `tokens` (cached by prompt parts).
    fn set_sources(&mut self, tk: &Tokenizer, tokens: &[u32]) {
        let all: Vec<u32> = self
            .sources
            .of(tk, tokens)
            .into_iter()
            .flat_map(|s| s.into_iter().chain([SEP]))
            .collect();
        if !all.starts_with(&self.ready.text) {
            self.ready = Runs::default();
        }
        for &t in &all[self.ready.text.len()..] {
            self.ready.push(t);
        }
    }

    /// Brings `said` in line with a whole token sequence (keeps the common prefix across turns).
    fn resync_said(&mut self, tokens: &[u32]) {
        let mut same = self.said.text.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        if same < self.said.text.len() {
            // The index cannot drop its end alone: it starts anew, with the common prefix too.
            self.said = Runs::default();
            same = 0;
        }
        for &t in &tokens[same..] {
            self.said.push(t);
        }
    }

    /// Appends one accepted/generated token to the conversation index.
    pub(crate) fn push(&mut self, t: u32) {
        self.said.push(t);
    }

    /// The length of the best earlier match of the current conversation suffix (0 when there is none).
    pub(crate) fn match_len(&self) -> usize {
        self.find().map_or(0, |x| x.2)
    }

    /// (whether the match is in the prepared sources, end of the best earlier match, its length).
    fn find(&self) -> Option<(bool, usize, usize)> {
        let h = &self.said.text;
        let a = self.said.best(*self.said.prev.last()? as usize, h);
        let n = h.len();
        let b = if n >= 3 {
            self.ready.head.get(&h[n - 3..]).and_then(|&at| self.ready.best(at as usize, h))
        } else {
            None
        };
        match (a, b) {
            (Some(a), Some(b)) if a.1 >= b.1 => Some((false, a.0, a.1)),
            (_, Some(b)) => Some((true, b.0, b.1)),
            (a, None) => a.map(|a| (false, a.0, a.1)),
        }
    }

    fn class_of(ready: bool, len: usize) -> usize {
        ready as usize * 4
            + match len {
                0..=4 => 0,
                5..=8 => 1,
                9..=20 => 2,
                _ => 3,
            }
    }

    /// Up to `most` tokens that followed the best earlier match, and the match length. `class` remembers which rate
    /// applies to the next `learn`.
    pub(crate) fn guess(&mut self, most: usize) -> (Vec<u32>, usize) {
        let Some((ready, at, len)) = self.find() else {
            return (Vec::new(), 0);
        };
        self.class = Self::class_of(ready, len);
        // Each further token only as long as the chance that all before it are right pays for its work.
        let (mut n, mut all) = (0usize, self.rate[self.class]);
        while n < most && (n < MIN_GUESS || all > 0.35) {
            n += 1;
            all *= self.rate[self.class];
        }
        let from = if ready { &self.ready.text } else { &self.said.text };
        let tokens = from[at..(at + n).min(from.len())]
            .iter()
            .copied()
            .take_while(|&t| t != SEP)
            .collect();
        (tokens, len)
    }

    /// `news`: the tokens that really came next.
    pub(crate) fn learn(&mut self, guess: &[u32], news: &[u32]) {
        let r = &mut self.rate[self.class];
        for (g, t) in guess.iter().zip(news) {
            *r += 0.06 * ((g == t) as u32 as f32 - *r);
            if g != t {
                break;
            }
        }
    }
}

/// Old stateless helper, kept for simple tests: build a conversation index from `tokens` and guess up to `k` tokens.
#[cfg(test)]
fn lookup_draft(tokens: &[u32], k: usize) -> (Vec<u32>, usize) {
    if k == 0 || tokens.len() < 4 {
        return (Vec::new(), 0);
    }
    let mut l = Lookup::default();
    l.resync_said(tokens);
    l.guess(k)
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

    /// A step with the drafts of an MTP head that produced `tokens` (at least one): next to one, copies have to beat these.
    pub fn head_step(&mut self, secs: f64, tokens: usize) {
        for _ in 0..tokens {
            self.plain_step(secs / tokens as f64);
        }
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
    use super::{lookup_draft, Lookup, LookupGate};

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

    #[test]
    fn copies_from_prepared_text() {
        let mut l = Lookup::default();
        let all: Vec<u32> = vec![5, 6, 7, 8, 9, 10, super::SEP, 20, 21, 22, 23, super::SEP];
        for t in all {
            l.ready.push(t);
        }
        l.resync_said(&[1, 2, 5, 6, 7]);
        let (g, len) = l.guess(3);
        assert_eq!(g, vec![8, 9, 10]);
        assert_eq!(len, 3);
        assert_eq!(l.class, 4);
        l.push(8);
        l.push(9);
        let (g, _) = l.guess(3);
        assert_eq!(g, vec![10]); // not into the next text

        // A match at the very end of a prepared text has nothing to copy: the chat's shorter one is used.
        l.resync_said(&[8, 9, 10, 99, 7, 8, 9, 10]);
        assert_eq!(l.guess(1), (vec![99], 3));
        l.ready = Default::default();
        l.resync_said(&[1, 2, 5, 6, 7]);
        assert!(l.guess(3).0.is_empty());
        // The chat itself wins if it matches as well.
        l.resync_said(&[5, 6, 7, 40, 41, 42, 5, 6, 7]);
        let (g, _) = l.guess(1);
        assert_eq!(g, vec![40]);
        // Learning raises a rate when guesses come true and lowers it when they fail.
        l.rate[0] = 0.35;
        l.class = 0;
        l.learn(&[1, 2, 3], &[1, 2, 3]);
        assert!(l.rate[0] > 0.35);
        let before = l.rate[0];
        l.learn(&[2], &[9]);
        assert!(l.rate[0] < before);
    }

    #[test]
    fn a_changed_end_keeps_the_start() {
        // Every turn has the same start and another end, as when a reply comes back without its reasoning.
        let start: Vec<u32> = (100..160).collect();
        let turn = |end: &[u32]| [&start[..], end].concat();
        let mut l = Lookup::default();
        l.resync_said(&turn(&[1, 2, 3]));
        l.push(4);
        l.push(5);
        // The new end repeats a passage of the start.
        l.resync_said(&turn(&[6, 7, 120, 121, 122]));
        assert_eq!(l.guess(2), (vec![123, 124], 3));
        // After any change the index is the one built from the whole text.
        for end in [
            &[8, 9, 130, 131, 132][..],
            &[8, 9, 130],
            &[],
            &[1, 140, 141, 142],
            &[1, 140, 141, 142, 143],
        ] {
            l.resync_said(&turn(end));
            let mut fresh = Lookup::default();
            fresh.resync_said(&turn(end));
            assert_eq!(l.said.text, fresh.said.text);
            assert_eq!(l.said.prev, fresh.said.prev);
            assert_eq!(l.said.head, fresh.said.head);
            assert_eq!(l.guess(2), fresh.guess(2));
        }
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
