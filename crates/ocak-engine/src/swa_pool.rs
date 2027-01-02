//! Sliding-window (SWA) KV pool: SWA layers keep a small per-sequence ring of pages instead of one page per
//! logical page, so their KV memory no longer grows with the context. See docs/DESIGN-swa-kv-pool.md.
//!
//! A sequence owns one *lease* (a block of `ring_pages` pages in every SWA layer's pool). Its SWA page table
//! maps logical page `p` to `lease * ring_pages + p % ring_pages`, so ordinary paged attention / KV-write
//! kernels read and write a ring. A finished sequence's lease can be retained: a later request that continues
//! it adopts the lease and finds its window tail still in the ring. Without an adoptable lease there is no prefix
//! reuse: re-prefilling only the window tail would not reproduce the original keys exactly (each sliding-window
//! layer's keys depend on earlier positions through the layers below), so such a request prefills from scratch.

use crate::config::{LayerKind, ModelConfig};
use ocak_kv::PAGE_TOKENS;
use std::collections::VecDeque;

/// Largest prefill chunk the ring must absorb (a chunk writes its keys before attending).
pub const SWA_CHUNK: usize = 512;
/// MoE models with a window of at most this many tokens get rings for the backend's largest batches, which their prefill
/// gains from (gpt-oss, window 128, batches of 2048: about 100 MiB more for five leases). Gemma 4 MoE's 1024-token window
/// would take over 1 GiB more.
const SMALL_WINDOW: usize = 512;
/// Default number of leases (active sequences + retained ones), fewer when VRAM is tight (`fit_leases`);
/// `OCAK_SWA_LEASES` sets a fixed number.
pub const DEFAULT_LEASES: usize = 5;
/// One active sequence and one retained (or a second active one; further requests wait for a lease).
pub const MIN_LEASES: usize = 2;

fn leases_from_env() -> Option<usize> {
    std::env::var("OCAK_SWA_LEASES").ok()?.parse().ok()
}

#[derive(Clone, Debug)]
pub struct SwaPlan {
    pub window: usize,
    /// Largest prefill chunk the ring absorbs.
    pub chunk: usize,
    pub ring_pages: usize,
    pub n_leases: usize,
    /// Per KV layer: whether it is a sliding-window layer (uses the ring pool).
    pub layer_swa: Vec<bool>,
}

impl SwaPlan {
    /// The plan for `cfg` at context `max_ctx`, or `None` when the model has no SWA layers, the pool would not
    /// save memory, or it is disabled with `OCAK_SWA_POOL=0`. `moe_batch`: the largest batch in which the backend
    /// prefills MoE models, if that is more than `SWA_CHUNK`.
    pub fn for_model(cfg: &ModelConfig, max_ctx: usize, moe_batch: Option<usize>) -> Option<Self> {
        if std::env::var("OCAK_SWA_POOL").is_ok_and(|v| v == "0") || cfg.is_hybrid {
            return None;
        }
        let mut layer_swa = vec![false; cfg.n_kv_layers];
        let mut window = 0usize;
        for k in &cfg.layer_kinds {
            if let LayerKind::FullAttn {
                writes_kv: true,
                kv_layer_idx,
                sliding_window,
                ..
            } = *k
            {
                if sliding_window > 0 {
                    if let Some(s) = layer_swa.get_mut(kv_layer_idx) {
                        *s = true;
                    }
                    window = window.max(sliding_window);
                }
            }
        }
        if window == 0 {
            return None;
        }
        // A canvas model answers one request at a time.
        let usual = if cfg.canvas.is_some() { MIN_LEASES } else { DEFAULT_LEASES };
        let n_leases = leases_from_env().unwrap_or(usual).max(MIN_LEASES);
        let large = moe_batch.filter(|_| cfg.moe.is_some() && window <= SMALL_WINDOW);
        let chunk = large.unwrap_or(SWA_CHUNK);
        let plan = Self {
            window,
            chunk,
            ring_pages: (window + chunk).div_ceil(PAGE_TOKENS) + 2,
            n_leases,
            layer_swa,
        };
        // Only worth it when the ring pool is clearly smaller than the pages a full context needs. The larger rings pay
        // off as soon as they are smaller at all: without a ring the whole context is kept, which allows any batch too.
        let full = max_ctx.div_ceil(PAGE_TOKENS) + 16;
        (plan.pool_pages() * if large.is_some() { 1 } else { 2 } < full).then_some(plan)
    }

    /// Drops leases, down to `MIN_LEASES`, until the pool (`lease_bytes` each) fits in `room`: spare leases must not
    /// cost context or push weights to host memory. An explicit `OCAK_SWA_LEASES` is kept.
    pub fn fit_leases(&mut self, lease_bytes: u64, room: u64) {
        if leases_from_env().is_none() {
            let fit = room.checked_div(lease_bytes).map_or(self.n_leases, |n| n as usize);
            self.n_leases = self.n_leases.min(fit.max(MIN_LEASES));
        }
    }

    /// Pages in each SWA layer's pool.
    pub fn pool_pages(&self) -> usize {
        self.ring_pages * self.n_leases
    }

    /// Pages a continuation may start past the end of a retained lease and still find its window in the ring.
    pub fn slack_pages(&self) -> usize {
        self.ring_pages.saturating_sub(self.window.div_ceil(PAGE_TOKENS) + 1)
    }

    /// Physical SWA page of logical page `p` for `lease`.
    pub fn page(&self, lease: usize, p: usize) -> u32 {
        (lease * self.ring_pages + p % self.ring_pages) as u32
    }

    /// Fills `out` with the SWA page table of `n` logical pages for `lease`.
    pub fn fill_table(&self, lease: usize, n: usize, out: &mut Vec<u32>) {
        out.clear();
        out.extend((0..n).map(|p| self.page(lease, p)));
    }

    /// Physical pages that hold a sequence in KV layer `layer`, as runs `(first, count)`: the whole ring of `lease` in a
    /// sliding-window layer, else `pages` in their order.
    pub fn page_runs(&self, layer: usize, lease: usize, pages: &[u32]) -> Vec<(u32, usize)> {
        if self.layer_swa.get(layer) == Some(&true) {
            return vec![(self.page(lease, 0), self.ring_pages)];
        }
        let mut runs: Vec<(u32, usize)> = Vec::new();
        for &p in pages {
            match runs.last_mut() {
                Some((first, n)) if *first as usize + *n == p as usize => *n += 1,
                _ => runs.push((p, 1)),
            }
        }
        runs
    }
}

#[derive(Debug)]
struct Retained {
    lease: usize,
    /// The tokens whose KV the ring holds (positions `0..tokens.len()`).
    tokens: Vec<u32>,
}

/// Lease bookkeeping: free leases, plus finished sequences' leases kept for adoption.
#[derive(Debug)]
pub struct SwaLeases {
    free: Vec<usize>,
    retained: VecDeque<Retained>,
    /// Per lease, one past the last position written to its ring since a sequence started it. Past the retained tokens
    /// when a speculative verify wrote drafts that were rejected, or when the ring was adopted from a longer sequence:
    /// their keys overwrote ring slots all the same.
    written: Vec<usize>,
    /// Per lease, whether `ring_for_prompt` was done for the sequence that has it.
    prompt_kept: Vec<bool>,
    /// The lease `ring_for_prompt` gave last, until another sequence takes it.
    prompt_ring: Option<usize>,
}

impl SwaLeases {
    pub fn new(n_leases: usize) -> Self {
        Self {
            free: (0..n_leases).rev().collect(),
            retained: VecDeque::new(),
            written: vec![0; n_leases],
            prompt_kept: vec![false; n_leases],
            prompt_ring: None,
        }
    }

    /// A lease for a new sequence: a free one, else the oldest retained one. `None` when all are in use.
    pub fn acquire(&mut self) -> Option<usize> {
        let lease = self.free.pop().or_else(|| self.retained.pop_front().map(|r| r.lease))?;
        self.start(lease);
        Some(lease)
    }

    /// `lease` goes to another sequence.
    fn start(&mut self, lease: usize) {
        self.written[lease] = 0;
        self.prompt_kept[lease] = false;
        self.prompt_ring = self.prompt_ring.filter(|&l| l != lease);
    }

    /// A lease to copy the ring of `lease` to, once per sequence, before its answer overwrites the window before the end of
    /// `prompt`: without it the same prompt, or one with another question at its end, would start from scratch. `written`:
    /// one past the last position in the ring. Answers that take less than a quarter of the ring's spare room need no copy,
    /// and the other three quarters are how far before its end the prompt may change. A prompt of up to `SWA_CHUNK` tokens
    /// gets none. There is one copy at a time. It takes one lease, so one older sequence fewer is kept (none fewer when
    /// there are only `MIN_LEASES`).
    pub fn ring_for_prompt(&mut self, plan: &SwaPlan, lease: usize, prompt: &[u32], written: usize) -> Option<usize> {
        let spare = (plan.ring_pages * PAGE_TOKENS).saturating_sub(plan.window);
        let k = prompt.len().saturating_sub(1) / PAGE_TOKENS * PAGE_TOKENS;
        if self.prompt_kept[lease] || k < SWA_CHUNK || written < prompt.len() + spare / 4 {
            return None;
        }
        self.prompt_kept[lease] = true;
        // An adopted ring may have been written further than this sequence goes.
        let written = written.max(self.written[lease]);
        if !ring_holds_window(plan, written, k) {
            return None;
        }
        let to = match self.retained.iter().position(|r| Some(r.lease) == self.prompt_ring) {
            Some(i) => self.retained.remove(i)?.lease,
            None if plan.n_leases > MIN_LEASES => self.acquire()?,
            None => self.free.pop()?,
        };
        self.start(to);
        self.written[to] = written;
        self.prompt_ring = Some(to);
        Some(to)
    }

    pub fn release(&mut self, lease: usize) {
        self.free.push(lease);
    }

    /// Keeps a finished sequence's lease for adoption (`tokens` are the positions its ring holds).
    pub fn retain(&mut self, lease: usize, tokens: Vec<u32>) {
        let written = tokens.len();
        self.retain_written(lease, tokens, written);
    }

    /// `retain` for a ring written up to position `written` (at least `tokens.len()`).
    pub fn retain_written(&mut self, lease: usize, tokens: Vec<u32>, written: usize) {
        self.written[lease] = self.written[lease].max(written).max(tokens.len());
        // No cap: `acquire` takes the oldest retained lease whenever no free one is left.
        self.retained.push_back(Retained { lease, tokens });
    }

    /// Finds a retained lease whose ring still holds the window before the longest usable common prefix with
    /// `tokens`. `matched_pages` is how many leading pages of `tokens` the radix tree holds; the resume point is a
    /// page multiple no longer than that. Returns (lease, resume position) and removes the entry.
    pub fn adopt(&mut self, plan: &SwaPlan, tokens: &[u32], matched_pages: usize) -> Option<(usize, usize)> {
        self.adopt_keeping(plan, tokens, matched_pages).map(|(l, k, _)| (l, k))
    }

    /// `adopt`, also returning the tokens the ring holds, so a caller that fails before writing to it can `retain` it
    /// again unchanged.
    pub fn adopt_keeping(&mut self, plan: &SwaPlan, tokens: &[u32], matched_pages: usize) -> Option<(usize, usize, Vec<u32>)> {
        let (i, k) = self.best(plan, tokens, matched_pages, true)?;
        if Some(self.retained[i].lease) == self.prompt_ring {
            // Without the copy, `tokens` may have taken over another ring, which would be gone now: it is the first to make
            // room, so that in the long run the copies do not cost more than the lease they take.
            let other = self.best(plan, tokens, matched_pages, false);
            let copy = self.retained.remove(i)?;
            if let Some(o) = other.and_then(|(j, _)| self.retained.remove(if j > i { j - 1 } else { j })) {
                self.retained.push_front(o);
            }
            self.prompt_ring = None;
            self.prompt_kept[copy.lease] = false;
            return Some((copy.lease, k, copy.tokens));
        }
        let r = self.retained.remove(i)?;
        self.prompt_kept[r.lease] = false;
        Some((r.lease, k, r.tokens))
    }

    /// Where `adopt` would resume.
    pub fn resume(&self, plan: &SwaPlan, tokens: &[u32], matched_pages: usize) -> Option<usize> {
        self.best(plan, tokens, matched_pages, true).map(|(_, k)| k)
    }

    /// The retained ring (its index) that `tokens` can go on from the furthest, and where; the copy of a prompt only with
    /// `copy_too`.
    fn best(&self, plan: &SwaPlan, tokens: &[u32], matched_pages: usize, copy_too: bool) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize, bool)> = None;
        for (i, r) in self.retained.iter().enumerate() {
            let Some(k) = resume_at(plan, &r.tokens, self.written[r.lease], tokens, matched_pages) else {
                continue;
            };
            let copy = Some(r.lease) == self.prompt_ring;
            // The copy of a prompt is not given up for a shorter part of it than what is then lost, nor when a sequence's
            // own ring does as well.
            if copy && (!copy_too || 2 * k < r.tokens.len()) {
                continue;
            }
            if best.is_none_or(|(_, bk, bcopy)| k > bk || (k == bk && bcopy && !copy)) {
                best = Some((i, k, copy));
            }
        }
        best.map(|(i, k, _)| (i, k))
    }

    pub fn n_retained(&self) -> usize {
        self.retained.len()
    }

    /// The retained rings, the last finished sequence first: lease, tokens, one past the last position written.
    pub fn retained(&self) -> impl Iterator<Item = (usize, &[u32], usize)> {
        self.retained
            .iter()
            .rev()
            .map(|r| (r.lease, r.tokens.as_slice(), self.written[r.lease]))
    }
}

/// Where `prompt` can resume in a ring that holds `held` and was written up to `written`: their common prefix in whole
/// pages, at most `matched_pages` and short of the prompt's last token, if the ring still holds the window before it.
pub fn resume_at(plan: &SwaPlan, held: &[u32], written: usize, prompt: &[u32], matched_pages: usize) -> Option<usize> {
    let limit = prompt.len().saturating_sub(1);
    let lcp = held.iter().zip(prompt).take(limit).take_while(|(a, b)| a == b).count();
    let k = (lcp / PAGE_TOKENS).min(matched_pages) * PAGE_TOKENS;
    ring_holds_window(plan, written, k).then_some(k)
}

/// Whether a ring written for positions `0..end` still holds every key of the window before position `k`
/// (`k <= end`): logical pages `(k - window) / 16 ..= (k - 1) / 16` must not have been overwritten, i.e. lie in
/// the last `ring_pages` pages written.
pub fn ring_holds_window(plan: &SwaPlan, end: usize, k: usize) -> bool {
    if k == 0 || k > end {
        return false;
    }
    let first_needed = k.saturating_sub(plan.window) / PAGE_TOKENS;
    let last_written = (end - 1) / PAGE_TOKENS;
    last_written < plan.ring_pages || first_needed + plan.ring_pages > last_written
}

/// How many of a prompt's last positions each sliding-window layer above the last global one has to compute: the keys its
/// ring still holds at the end, and the keys the layer above reads for those. Batches before all of them can end early
/// (arXiv 2612.50232, here by whole batches).
#[derive(Debug, PartialEq, Eq)]
pub struct PrefillRows {
    /// The layer after the last global one.
    first: usize,
    /// For it and each layer above, the positions from the prompt's end.
    keys: Vec<usize>,
}

/// The attention shaders take up to 256 rows and 32 keys at a time, and multiply the values of keys that a row must not see
/// by 0: those keys have to be written too, since memory nobody wrote may hold a NaN.
const SHADER_GROUPS: usize = 256 + 32;

impl PrefillRows {
    /// `None` when the last layer is global (every key of it is kept) or a layer is not plain attention.
    pub fn new(plan: &SwaPlan, kinds: &[LayerKind]) -> Option<Self> {
        let window = |k: &LayerKind| match *k {
            LayerKind::FullAttn {
                writes_kv: true,
                sliding_window,
                ..
            } => Some(sliding_window),
            _ => None,
        };
        let windows = kinds.iter().map(window).collect::<Option<Vec<usize>>>()?;
        let first = windows.iter().rposition(|&w| w == 0)? + 1;
        let mut rows = 1;
        let mut keys = Vec::new();
        for w in windows[first..].iter().rev() {
            rows = (plan.ring_pages * PAGE_TOKENS).max(rows + w - 1 + SHADER_GROUPS);
            keys.insert(0, rows);
        }
        (!keys.is_empty()).then_some(Self { first, keys })
    }

    /// Where a batch that ends `after` positions before the prompt's end can stop: the number of layers that run, the last
    /// of them for its keys only. `None`: all of them.
    pub fn stop(&self, after: usize) -> Option<usize> {
        let needed = self.keys.iter().take_while(|&&k| after < k).count();
        (needed < self.keys.len()).then_some(self.first + needed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(windows: &[usize]) -> Vec<LayerKind> {
        let layer = |(i, &w): (usize, &usize)| LayerKind::FullAttn {
            n_head_kv: 1,
            head_dim: 32,
            n_head: 1,
            n_rot: 32,
            writes_kv: true,
            gated_q: false,
            qk_norm: false,
            kv_layer_idx: i,
            sliding_window: w,
            rope_base: 1e4,
            use_rope_factors: false,
            head_gate: false,
            attn_gate: false,
        };
        windows.iter().enumerate().map(layer).collect()
    }

    #[test]
    fn batches_before_what_the_end_of_the_prompt_reads_stop_early() {
        let p = plan();
        let (w, ring) = (p.window, p.ring_pages * PAGE_TOKENS);
        let rows = PrefillRows::new(&p, &kinds(&[w, 0, w, 0, w, w, w])).unwrap();
        let before = w - 1 + SHADER_GROUPS;
        let keys = [ring + 2 * before, ring + before, ring];
        assert_eq!((rows.first, &rows.keys[..]), (4, &keys[..]));
        // A layer runs for every key a resume can still read from its ring, or the layer above reads for one.
        for after in 0..keys[0] + 100 {
            let n = rows.stop(after).unwrap_or(7);
            for (i, &k) in keys.iter().enumerate() {
                assert_eq!(after < k, n > 4 + i, "layer {} at {after}", 4 + i);
            }
        }
        assert_eq!((rows.stop(0), rows.stop(ring), rows.stop(1 << 20)), (None, Some(6), Some(4)));
        // Nothing to save when the last layer keeps all its keys.
        assert_eq!(PrefillRows::new(&p, &kinds(&[w, w, 0])), None);
        let mut conv = kinds(&[w, 0, w]);
        conv[0] = LayerKind::ShortConv { l_cache: 3 };
        assert_eq!(PrefillRows::new(&p, &conv), None);
    }

    fn plan() -> SwaPlan {
        SwaPlan {
            window: 1024,
            chunk: SWA_CHUNK,
            ring_pages: (1024 + SWA_CHUNK).div_ceil(PAGE_TOKENS) + 2,
            n_leases: 4,
            layer_swa: vec![true, false],
        }
    }

    #[test]
    fn leases_shrink_to_the_room_but_not_below_two() {
        let plan = |room| {
            let mut p = SwaPlan {
                window: 1024,
                chunk: SWA_CHUNK,
                ring_pages: 98,
                n_leases: 5,
                layer_swa: vec![true],
            };
            p.fit_leases(100, room);
            p.n_leases
        };
        assert_eq!((plan(10_000), plan(500), plan(499), plan(300)), (5, 5, 4, 3));
        assert_eq!((plan(199), plan(0)), (2, 2));
    }

    #[test]
    fn ring_table_wraps() {
        let p = plan();
        assert_eq!(p.page(1, 0), p.ring_pages as u32);
        assert_eq!(p.page(1, p.ring_pages), p.ring_pages as u32);
        assert_eq!(p.page(0, p.ring_pages + 3), 3);
    }

    #[test]
    fn page_runs_join_neighbours_and_take_the_whole_ring() {
        let p = plan();
        assert_eq!(p.page_runs(0, 2, &[7, 8]), [(2 * p.ring_pages as u32, p.ring_pages)]);
        assert_eq!(p.page_runs(1, 2, &[4, 5, 6, 9, 3, 2]), [(4, 3), (9, 1), (3, 1), (2, 1)]);
        assert!(p.page_runs(1, 2, &[]).is_empty());
    }

    #[test]
    fn a_long_answer_leaves_the_end_of_the_prompt_in_a_ring_of_its_own() {
        let p = plan();
        let mut l = SwaLeases::new(p.n_leases);
        let seq: Vec<u32> = (0..9000).collect();
        let (prompt, k) = (&seq[..5000], 4992);
        // The answers of a sequence in lease `a`, a token at a time; returns the copies and how long the answer was then.
        let answer = |l: &mut SwaLeases, a: usize, end: usize| {
            let mut copies = Vec::new();
            for n in prompt.len()..end {
                if let Some(to) = l.ring_for_prompt(&p, a, prompt, n + 16) {
                    l.retain_written(to, prompt.to_vec(), n + 16);
                    copies.push((to, n - prompt.len()));
                }
            }
            copies
        };
        // Another question at the end of the same text.
        let other: Vec<u32> = (0..4700).chain(20_000..20_300).collect();

        let a = l.acquire().unwrap();
        assert_eq!(answer(&mut l, a, 5100), []);
        l.retain(a, seq[..5100].to_vec());
        let (a, at) = l.adopt(&p, prompt, 312).unwrap();
        assert_eq!(at, k);
        let copies = answer(&mut l, a, 7000);
        let (to, after) = copies[0];
        assert!(copies.len() == 1 && to != a && after == 120, "{copies:?}");
        l.retain(a, seq[..7000].to_vec());
        // The same prompt again finds the copy, and so does the other question; a prompt that goes on from the answer
        // finds the sequence itself.
        let (t, at, held) = l.adopt_keeping(&p, &other, 312).unwrap();
        assert_eq!((t, at), (to, 4688));
        l.retain(t, held);
        let (t, at) = l.adopt(&p, prompt, 312).unwrap();
        assert_eq!((t, at), (to, k));
        assert_eq!(l.adopt(&p, &seq[..8000], 437).unwrap(), (a, 6992));
        // The ring of `t` was written up to 5136: its next copy may not promise more than it holds.
        assert_eq!(l.written[t], 5136);
        let held = l.ring_for_prompt(&p, t, &seq[..4993], 5130).unwrap();
        assert_eq!(l.written[held], 5136);
    }

    #[test]
    fn a_prompt_copy_is_not_given_up_for_a_short_common_start() {
        let p = plan();
        let mut l = SwaLeases::new(p.n_leases);
        // Two answers at the same time, to prompts with the same first 144 tokens: the copy is the one of the second.
        let seq = |c: u32| -> Vec<u32> { (0..144).chain((0..3000).map(|t| t + c * 10_000)).collect() };
        let (one, two) = (seq(1), seq(2));
        let (a, b) = (l.acquire().unwrap(), l.acquire().unwrap());
        for (lease, s) in [(a, &one), (b, &two)] {
            let to = l.ring_for_prompt(&p, lease, &s[..1776], 1950).unwrap();
            l.retain_written(to, s[..1776].to_vec(), 1950);
        }
        l.retain(a, one.clone());
        l.retain(b, two.clone());
        assert_eq!(l.adopt(&p, &one[..1776], 110), None);
        assert_eq!(l.adopt(&p, &two[..1776], 110).unwrap().1, 1760);
    }

    #[test]
    fn one_chat_with_prompt_copies_keeps_at_most_one_older_sequence_fewer() {
        // Four older sequences, then turns of one chat; returns how many of the four are left and where each turn resumed.
        let run = |p: &SwaPlan, copies: bool, answer: usize, sent_back: Option<usize>| {
            let mut next = 0u32;
            let mut text = |n: usize| -> Vec<u32> {
                next += n as u32;
                (next - n as u32..next).collect()
            };
            let mut l = SwaLeases::new(p.n_leases);
            for _ in 0..4 {
                let (a, t) = (l.acquire().unwrap(), text(3000));
                l.retain(a, t);
            }
            let old = 4 * 3000;
            let mut prompt = text(3000);
            let mut turns = Vec::new();
            for _ in 0..8 {
                let (a, k) = l.adopt(p, &prompt, usize::MAX).unwrap_or_else(|| (l.acquire().unwrap(), 0));
                let reply = text(answer);
                for n in 0..answer {
                    let written = prompt.len() + n + 16;
                    if let Some(to) = copies.then(|| l.ring_for_prompt(p, a, &prompt, written)).flatten() {
                        l.retain_written(to, prompt.clone(), written);
                    }
                }
                l.retain(a, prompt.iter().chain(&reply).copied().collect());
                assert_eq!(l.free.len() + l.n_retained(), p.n_leases);
                turns.push((l.retained().filter(|r| r.1[0] < old).count(), k));
                if let Some(n) = sent_back {
                    // A chat: the end of the reply (without its reasoning) and the next question.
                    prompt.extend(&reply[answer - n.min(answer)..]);
                    prompt.extend(text(40));
                }
            }
            turns
        };
        let small = SwaPlan {
            window: 128,
            chunk: 2048,
            ring_pages: (128usize + 2048).div_ceil(PAGE_TOKENS) + 2,
            n_leases: 5,
            layer_swa: vec![true, false],
        };
        for p in [&SwaPlan { n_leases: 5, ..plan() }, &small] {
            for answer in [100, 300, 700, 1500, 3000] {
                for sent_back in [None, Some(60), Some(usize::MAX)] {
                    let (with, without) = (run(p, true, answer, sent_back), run(p, false, answer, sent_back));
                    for (t, (w, o)) in with.iter().zip(&without).enumerate() {
                        let case = format!(
                            "window {}, answer {answer}, sent back {sent_back:?}, turn {t}: {w:?} {o:?}",
                            p.window
                        );
                        assert!(w.0 + 1 >= o.0 && w.1 >= o.1, "{case}");
                    }
                }
            }
        }
    }

    #[test]
    fn several_chats_with_prompt_copies_resume_further_more_often_than_less_far() {
        // The same requests with and without copies: new chats on one of three texts, next turns with or without the
        // reasoning, and "Regenerate", in a random order. One sequence at most is missing here; rarer orders can miss two.
        struct Run {
            l: SwaLeases,
            copies: bool,
        }
        impl Run {
            fn ask(&mut self, p: &SwaPlan, prompt: &[u32], seq: &[u32]) -> usize {
                let (a, k) = self
                    .l
                    .adopt(p, prompt, usize::MAX)
                    .unwrap_or_else(|| (self.l.acquire().unwrap(), 0));
                for n in prompt.len()..if self.copies { seq.len() } else { 0 } {
                    if let Some(to) = self.l.ring_for_prompt(p, a, prompt, n + 16) {
                        self.l.retain_written(to, prompt.to_vec(), n + 16);
                    }
                }
                self.l.retain(a, seq.to_vec());
                assert_eq!(self.l.free.len() + self.l.n_retained(), p.n_leases);
                k
            }
            fn whole(&self) -> Vec<&[u32]> {
                self.l.retained().filter(|r| Some(r.0) != self.l.prompt_ring).map(|r| r.1).collect()
            }
        }
        let mut seed = 1u32;
        let mut random = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % n
        };
        let mut next = 100_000u32;
        let mut text = |n: u32| -> Vec<u32> {
            next += n;
            (next - n..next).collect()
        };
        let (mut further, mut less_far, mut missing) = (0, 0, 0);
        for n_leases in [2, 3, 5] {
            let p = SwaPlan { n_leases, ..plan() };
            for _ in 0..40 {
                let [mut with, mut without] = [true, false].map(|copies| Run {
                    l: SwaLeases::new(n_leases),
                    copies,
                });
                // Per chat, its last prompt and where the answer without its reasoning starts, and the whole sequence.
                let mut chats: Vec<(Vec<u32>, usize, Vec<u32>)> = Vec::new();
                for _ in 0..25 {
                    let c = random(chats.len().min(4) as u32 + 1) as usize;
                    let (at, prompt) = match chats.len().checked_sub(c + 1).map(|i| (i, random(3), &chats[i])) {
                        Some((i, 0, (prompt, ..))) => (Some(i), prompt.clone()),
                        Some((i, turn, (prompt, said, seq))) => {
                            let from = if turn == 1 { *said } else { prompt.len() };
                            (Some(i), [prompt, &seq[from..], &text(40)].concat())
                        }
                        None => {
                            let doc = random(3) * 10_000;
                            (None, (doc..doc + 2000 + 500 * random(4)).chain(text(30)).collect())
                        }
                    };
                    let answer = [60, 300, 700, 2500][random(4) as usize];
                    let seq = [&prompt[..], &text(answer)].concat();
                    let (k, o) = (with.ask(&p, &prompt, &seq), without.ask(&p, &prompt, &seq));
                    further += (k > o) as usize;
                    less_far += (k < o) as usize;
                    let lost = without.whole().iter().filter(|t| !with.whole().contains(t)).count();
                    missing = missing.max(lost);
                    assert!(
                        lost <= 1 && (n_leases > MIN_LEASES || lost == 0),
                        "{n_leases} leases: {lost} sequences missing"
                    );
                    let chat = (prompt, seq.len() - 50, seq);
                    match at {
                        Some(i) => chats[i] = chat,
                        None => chats.push(chat),
                    }
                }
            }
        }
        eprintln!("{further} of 3000 requests resume further, {less_far} less far");
        assert!(further > 2 * less_far && missing == 1, "{further} {less_far} {missing}");
    }

    #[test]
    fn a_short_prompt_gets_no_copy() {
        let p = plan();
        let mut l = SwaLeases::new(p.n_leases);
        let a = l.acquire().unwrap();
        let prompt: Vec<u32> = (0..SWA_CHUNK as u32).collect();
        assert_eq!(l.ring_for_prompt(&p, a, &prompt, 1000), None);
        let prompt: Vec<u32> = (0..SWA_CHUNK as u32 + 1).collect();
        assert!(l.ring_for_prompt(&p, a, &prompt, 1000).is_some());
    }

    #[test]
    fn prompt_copies_cost_one_older_sequence_at_most() {
        // One conversation after another with long answers: how many of them are still there.
        let kept = |n_leases: usize| {
            let p = SwaPlan { n_leases, ..plan() };
            let mut l = SwaLeases::new(n_leases);
            for c in 0..9u32 {
                let seq: Vec<u32> = (0..7000).map(|t| t + c * 10_000).collect();
                let a = l.acquire().unwrap();
                if let Some(to) = l.ring_for_prompt(&p, a, &seq[..5000], 5400) {
                    assert_ne!(to, a);
                    l.retain_written(to, seq[..5000].to_vec(), 5400);
                }
                l.retain(a, seq);
            }
            assert!(l.free.is_empty() && l.retained().all(|(lease, ..)| lease < n_leases));
            let (whole, copies): (Vec<_>, Vec<_>) = l.retained().map(|(_, t, _)| (t[0] / 10_000, t.len())).partition(|r| r.1 == 7000);
            (
                whole.iter().map(|r| r.0).collect::<Vec<_>>(),
                copies.iter().map(|r| r.0).collect::<Vec<_>>(),
            )
        };
        assert_eq!(kept(5), (vec![8, 7, 6, 5], vec![8]));
        assert_eq!(kept(3), (vec![8, 7], vec![8]));
        // With two leases a copy never takes the place of another conversation.
        assert_eq!(kept(2), (vec![8, 7], vec![]));
    }

    #[test]
    fn window_validity() {
        let p = plan();
        // Short sequence: the ring never wrapped.
        assert!(ring_holds_window(&p, 500, 500));
        // Long sequence continued at its end: the last window is resident.
        assert!(ring_holds_window(&p, 20_000, 20_000));
        // Resuming much earlier than the end needs pages the ring has overwritten.
        assert!(!ring_holds_window(&p, 20_000, 10_000));
        // Within the slack it still works.
        let slack = p.slack_pages() * PAGE_TOKENS;
        assert!(ring_holds_window(&p, 20_000, 20_000 - slack));
        assert!(!ring_holds_window(&p, 20_000, 20_000 - slack - 2 * PAGE_TOKENS));
    }

    #[test]
    fn adopt_requires_prefix_and_window() {
        let p = plan();
        let mut l = SwaLeases::new(2);
        let a = l.acquire().unwrap();
        let seq: Vec<u32> = (0..3000).collect();
        l.retain(a, seq.clone());
        // A continuation of the whole sequence adopts the lease at the last full page.
        let mut next = seq.clone();
        next.extend(5000..5100);
        assert_eq!(l.adopt(&p, &next, 3000 / PAGE_TOKENS), Some((a, 2992)));
        // Gone now.
        assert_eq!(l.adopt(&p, &next, 3000 / PAGE_TOKENS), None);
        // A diverging prompt (shared prefix 100 tokens) finds nothing usable far from the end.
        let b = l.acquire().unwrap();
        l.retain(b, seq.clone());
        let mut other: Vec<u32> = (0..100).collect();
        other.extend(9000..9500);
        assert_eq!(l.adopt(&p, &other, 100 / PAGE_TOKENS), None);
    }

    /// Rejected draft positions written past the kept tokens count when checking whether the window is intact.
    #[test]
    fn adopt_accounts_for_positions_written_past_the_kept_tokens() {
        let p = plan();
        // A continuation that diverges at `k` (a page multiple), with the ring at the edge of its slack.
        let (end, k) = (2000..6000)
            .flat_map(|e| (1..e / PAGE_TOKENS).map(move |pg| (e, pg * PAGE_TOKENS)))
            .find(|&(e, k)| ring_holds_window(&p, e, k) && !ring_holds_window(&p, e + 4, k))
            .expect("a case where 4 extra written positions overwrite the window");
        let seq: Vec<u32> = (0..end as u32).collect();
        let mut next = seq[..k].to_vec();
        next.extend(90_000..90_050);
        let mut l = SwaLeases::new(2);
        let a = l.acquire().unwrap();
        l.retain(a, seq.clone());
        assert_eq!(l.adopt(&p, &next, k / PAGE_TOKENS), Some((a, k)));
        let b = l.acquire().unwrap();
        l.retain_written(b, seq, end + 4);
        assert_eq!(l.adopt(&p, &next, k / PAGE_TOKENS), None);
    }

    /// A long sequence overwrites the first pages of its ring. They stay lost after a shorter one continues in it.
    #[test]
    fn adopt_accounts_for_pages_overwritten_before_a_shorter_continuation() {
        let p = plan();
        let mut l = SwaLeases::new(1);
        let a = l.acquire().unwrap();
        let long: Vec<u32> = (0..1800).collect();
        l.retain(a, long.clone());
        let mut shorter = long[..1280].to_vec();
        shorter.extend(5000..5010);
        assert_eq!(l.adopt(&p, &shorter, 1280 / PAGE_TOKENS), Some((a, 1280)));
        l.retain(a, shorter);
        let mut other = long[..192].to_vec();
        other.extend(9000..9050);
        assert_eq!(l.adopt(&p, &other, 192 / PAGE_TOKENS), None);
        // A new sequence writes the ring from the start.
        assert_eq!(l.acquire(), Some(a));
        l.retain(a, long[..500].to_vec());
        assert_eq!(l.adopt(&p, &other, 192 / PAGE_TOKENS), Some((a, 192)));
    }

    #[test]
    fn acquire_evicts_retained_when_free_is_empty() {
        let mut l = SwaLeases::new(2);
        let a = l.acquire().unwrap();
        let b = l.acquire().unwrap();
        assert!(l.acquire().is_none());
        l.retain(a, vec![1, 2, 3]);
        assert_eq!(l.acquire(), Some(a));
        l.release(b);
        assert_eq!(l.acquire(), Some(b));
    }
}
