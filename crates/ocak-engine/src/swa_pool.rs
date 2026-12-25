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
/// The same for Vulkan MoE models with a window of at most `SMALL_WINDOW` tokens, whose prefill gains from larger batches
/// (gpt-oss, window 128: about 100 MiB more for five leases). Gemma 4 MoE's 1024-token window would take over 1 GiB more.
pub const SWA_CHUNK_MOE: usize = 2048;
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
    /// save memory, or it is disabled with `OCAK_SWA_POOL=0`. `moe_batches`: the backend prefills MoE models in batches
    /// of up to `SWA_CHUNK_MOE` tokens.
    pub fn for_model(cfg: &ModelConfig, max_ctx: usize, moe_batches: bool) -> Option<Self> {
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
        let large = moe_batches && cfg.moe.is_some() && window <= SMALL_WINDOW;
        let chunk = if large { SWA_CHUNK_MOE } else { SWA_CHUNK };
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
        (plan.pool_pages() * if large { 1 } else { 2 } < full).then_some(plan)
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
}

impl SwaLeases {
    pub fn new(n_leases: usize) -> Self {
        Self {
            free: (0..n_leases).rev().collect(),
            retained: VecDeque::new(),
            written: vec![0; n_leases],
        }
    }

    /// A lease for a new sequence: a free one, else the oldest retained one. `None` when all are in use.
    pub fn acquire(&mut self) -> Option<usize> {
        let lease = self.free.pop().or_else(|| self.retained.pop_front().map(|r| r.lease))?;
        self.written[lease] = 0;
        Some(lease)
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
        let limit = tokens.len().saturating_sub(1);
        let mut best: Option<(usize, usize)> = None; // (index, resume)
        for (i, r) in self.retained.iter().enumerate() {
            let lcp = r.tokens.iter().zip(tokens).take(limit).take_while(|(a, b)| a == b).count();
            let k = (lcp / PAGE_TOKENS).min(matched_pages) * PAGE_TOKENS;
            if k == 0 || !ring_holds_window(plan, self.written[r.lease], k) {
                continue;
            }
            if best.is_none_or(|(_, bk)| k > bk) {
                best = Some((i, k));
            }
        }
        let (i, k) = best?;
        let r = self.retained.remove(i)?;
        Some((r.lease, k, r.tokens))
    }

    pub fn n_retained(&self) -> usize {
        self.retained.len()
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
