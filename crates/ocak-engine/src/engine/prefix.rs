//! Prefix reuse of models with recurrent state or sliding-window rings: snapshots, parked sequences and leases.

use super::*;

// ---------------------------------------------------------------------------------------------
// Recurrent-state prefix reuse (hybrid models)
//
// DeltaNet / ShortConv layers carry a state that summarises the whole prefix, so a cached KV
// prefix is only usable together with the recurrent state at the same position. During prefill the
// engine captures that state at page-aligned positions and keeps it (host memory, LRU, byte budget)
// keyed by a hash of the token prefix. A later prompt resumes from the longest snapshot that is
// still covered by KV pages in the radix tree.
// ---------------------------------------------------------------------------------------------

type SnapKey = (u64, u64);

/// A sequence parked in host memory (`NativeEngine::park_live`): its id in the executor, its valid length, the tokens
/// its live state holds (in-place resume) and its turn-start snapshot.
pub(super) struct ParkedSeq {
    pub(super) id: usize,
    pub(super) len: usize,
    pub(super) tokens: Vec<u32>,
    pub(super) snap: Option<(Vec<u32>, Vec<u8>)>,
    pub(super) used: u64,
    /// A finished slot's full sequence (token history + recurrent state), not the solo working state.
    pub(super) slot: bool,
}

/// Most sequences kept in host memory (`OCAK_PARK_SEQS`, default 4; 0 turns parking off).
pub(super) fn park_max() -> usize {
    std::env::var("OCAK_PARK_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

/// Shortest sequence worth parking (`OCAK_PARK_MIN`, default 256 tokens, Nemotron-H 1024): a shorter one costs little to
/// evaluate again. Nemotron-H's Mamba states make even a short sequence 50-170 MiB.
fn park_min(arch: &str) -> usize {
    let default = if arch.starts_with("nemotron_h") { 1024 } else { 256 };
    std::env::var("OCAK_PARK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Reuse a finished slot's full sequence when a later concurrent request extends the same token history.
/// Opt-in: keeping these host/GTT snapshots has a cost even when the prefix is never reused.
pub(super) fn slot_prefix_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QWEN4_SLOT_PREFIX").is_ok_and(|v| v == "1"))
}

/// A stop, cancellation or length limit can leave a sampled token that never went through forward.
/// Never truncate to the working set's capacity: it can differ from the slot's, and recurrent state cannot rewind.
pub(super) fn evaluated_history(tokens: &[u32], eval_len: usize, min: usize) -> Option<&[u32]> {
    tokens.get(..eval_len).filter(|t| !t.is_empty() && t.len() >= min)
}

/// Qwen4 load/save swap handles. Restore the working set even on allocation refusal or copy failure.
pub(super) fn copy_slot_to_host(exec: &mut dyn Executor, slot: usize, id: usize, len: usize) -> Result<bool, EngineError> {
    exec.slot_state_load(slot)?;
    let result = exec.park_sequence(id, len);
    exec.slot_state_save(slot)?;
    result
}

/// Longest parked slot whose exact token history is a prefix of `tokens`. Matching the whole history (not a
/// hash) keeps a mid-conversation edit from silently reusing a state that describes different tokens.
pub(super) fn slot_park_match(parked: &[ParkedSeq], tokens: &[u32]) -> Option<(usize, usize)> {
    let limit = tokens.len().saturating_sub(1);
    parked
        .iter()
        .enumerate()
        .filter(|(_, p)| p.slot)
        .filter_map(|(i, p)| {
            let n = p.tokens.len();
            (n > 0 && n <= limit && tokens[..n] == p.tokens[..]).then_some((n, i))
        })
        .max_by_key(|&(n, _)| n)
}

/// At slot close no solo swap is in progress, so all occupied indices are visible in the LRU.
pub(super) fn vacant_park_id(parked: &[ParkedSeq]) -> usize {
    (0..parked.len())
        .find(|&id| parked.iter().all(|p| p.id != id))
        .unwrap_or(parked.len())
}

/// Least recently used parked entry, shared by solo and slot snapshots under `OCAK_PARK_SEQS`.
pub(super) fn parked_lru_index(parked: &[ParkedSeq]) -> Option<usize> {
    parked.iter().enumerate().min_by_key(|(_, p)| p.used).map(|(i, _)| i)
}

/// Tokens of `prompt` a sequence can resume from: its whole live sequence when the prompt extends it, else its turn-start
/// snapshot when the prompt extends that (both at most `limit`, so one token is left to evaluate).
fn resume_len(live: &[u32], snap: Option<&(Vec<u32>, Vec<u8>)>, prompt: &[u32], limit: usize) -> usize {
    let extends = |t: &[u32]| !t.is_empty() && t.len() <= limit && prompt[..t.len()] == *t;
    if extends(live) {
        live.len()
    } else {
        snap.map_or(0, |(t, _)| if extends(t) { t.len() } else { 0 })
    }
}

/// Shortest prefix (tokens before the final turn) worth a turn-start snapshot (`linear_snap_point`).
fn linear_snap_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_LINEAR_SNAP_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256)
            .max(16)
    })
}

/// Linear-state executors that keep the state taken at the start of the prompt's final turn (`linear_snap_point`,
/// `turn_marker`): the next chat turn re-renders the generation header, not the text before.
pub(super) fn turn_snap_arch(arch: &str) -> bool {
    arch == "qwen4exp" || arch.starts_with("nemotron_h") || matches!(arch, "dory2" | "zaya1") || crate::delta_mla_exec::is_delta_mla(arch)
}

/// The token that ends the part of a prompt its next turn repeats.
fn turn_marker(arch: &str) -> &'static str {
    if arch == "gigachat4" {
        "<|message_sep|>"
    } else {
        "<|im_start|>"
    }
}

/// Models whose slots keep their sequence for the next turn as the single-request path does (parked in host memory with
/// its turn-start or end-of-prompt snapshot). Qwen4 does so only for a request that came from there: see `slot_prefix_enabled`.
pub(super) fn slot_turn_snap(arch: &str) -> bool {
    arch.starts_with("nemotron_h") || matches!(arch, "nemochonk" | "dory2" | "zaya1") || crate::delta_mla_exec::is_delta_mla(arch)
}

/// Linear-state executors that keep the state at the end of the prompt: Inkling, and NemoChonk, whose `[INST] .. [/INST]`
/// prompt is a prefix of the next turn's.
pub(super) fn end_snap_arch(arch: &str) -> bool {
    arch == "inkling2_loop" || arch == "nemochonk"
}

pub(super) fn rec_budget_bytes() -> usize {
    let mb = std::env::var("OCAK_REC_SNAP_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1536);
    mb * 1024 * 1024
}

/// Prompts shorter than this are not snapshotted: splitting the prefill to capture a state costs an
/// extra pass over the weights (~0.2-0.4 s on a 27B), more than re-prefilling a short prompt saves.
pub(super) fn rec_min_tokens() -> usize {
    std::env::var("OCAK_REC_SNAP_MIN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024)
}

pub(super) fn rec_every_tokens() -> usize {
    let n = std::env::var("OCAK_REC_SNAP_EVERY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2048);
    (n.max(PAGE_TOKENS) / PAGE_TOKENS) * PAGE_TOKENS
}

/// Hash of every page-aligned token prefix: `out[j]` covers `tokens[..16 * (j + 1)]`.
fn prefix_page_keys(tokens: &[u32]) -> Vec<SnapKey> {
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut b: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(tokens.len() / PAGE_TOKENS);
    for (i, &t) in tokens.iter().enumerate() {
        a = (a ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3);
        b = (b.rotate_left(5) ^ (t as u64).wrapping_add(0x1234_5678)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        if (i + 1) % PAGE_TOKENS == 0 {
            out.push((a, b ^ (i as u64 + 1)));
        }
    }
    out
}

struct RecSnap {
    state: std::sync::Arc<Vec<u8>>,
    last_use: u64,
}

pub(crate) struct RecSnapCache {
    map: std::collections::HashMap<SnapKey, RecSnap>,
    bytes: usize,
    budget: usize,
    clock: u64,
}

impl RecSnapCache {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            map: Default::default(),
            bytes: 0,
            budget,
            clock: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.map.clear();
        self.bytes = 0;
    }

    fn contains(&self, key: &SnapKey) -> bool {
        self.map.contains_key(key)
    }

    /// Longest snapshot among the first `max_pages` page prefixes: `(tokens, state)`.
    fn lookup(&mut self, keys: &[SnapKey], max_pages: usize) -> Option<(usize, std::sync::Arc<Vec<u8>>)> {
        for j in (0..max_pages.min(keys.len())).rev() {
            if let Some(snap) = self.map.get_mut(&keys[j]) {
                self.clock += 1;
                snap.last_use = self.clock;
                return Some(((j + 1) * PAGE_TOKENS, std::sync::Arc::clone(&snap.state)));
            }
        }
        None
    }

    fn insert(&mut self, key: SnapKey, state: Vec<u8>) {
        if state.len() > self.budget {
            return;
        }
        self.clock += 1;
        if let Some(old) = self.map.remove(&key) {
            self.bytes -= old.state.len();
        }
        while self.bytes + state.len() > self.budget {
            let Some(victim) = self.map.iter().min_by_key(|(_, v)| v.last_use).map(|(k, _)| *k) else {
                break;
            };
            let v = self.map.remove(&victim).unwrap();
            self.bytes -= v.state.len();
        }
        self.bytes += state.len();
        self.map.insert(
            key,
            RecSnap {
                state: std::sync::Arc::new(state),
                last_use: self.clock,
            },
        );
    }
}

impl NativeEngine {
    /// Keeps the prompt's pages for later requests, unless its logits are NaN: such pages would break those too.
    pub(super) fn cache_prompt(&mut self, keys: &[u32], pages: &[u32]) {
        if !crate::sampler::all_nan(self.exec.logits()) {
            self.pager.insert_prefix(keys, pages);
        }
    }

    /// Picks the SWA ring lease for a sequence over `tokens` that matched `cache_n` tokens (`pages`) in the radix
    /// tree, returning (lease, resume position). A retained lease whose ring still holds the window before the
    /// match is adopted (resuming at its end); otherwise the match is dropped and the sequence prefills from
    /// scratch with a fresh lease (see `swa_pool`). `Err(SlotsBusy)` when every lease is in use; `pages` is then
    /// already released. A no-op without an SWA pool.
    pub(super) fn swa_begin(
        &mut self,
        tokens: &[u32],
        has_images: bool,
        cache_n: usize,
        pages: &mut Vec<u32>,
    ) -> Result<(Option<usize>, usize), EngineError> {
        self.swa_begin_keeping(tokens, has_images, cache_n, pages).map(|(l, k, _)| (l, k))
    }

    /// `swa_begin`, also returning the tokens of an adopted ring (see `SwaLeases::adopt_keeping`).
    pub(super) fn swa_begin_keeping(
        &mut self,
        tokens: &[u32],
        has_images: bool,
        cache_n: usize,
        pages: &mut Vec<u32>,
    ) -> Result<(Option<usize>, usize, Option<Vec<u32>>), EngineError> {
        let Some((plan, leases)) = &mut self.swa else {
            return Ok((None, cache_n, None));
        };
        if cache_n > 0 && !has_images {
            if let Some((lease, k, held)) = leases.adopt_keeping(plan, tokens, cache_n / PAGE_TOKENS) {
                let keep = k / PAGE_TOKENS;
                if keep < pages.len() {
                    self.pager.release(&pages[keep..]);
                    pages.truncate(keep);
                }
                return Ok((Some(lease), k, Some(held)));
            }
        }
        if cache_n > 0 {
            self.pager.release(pages);
            pages.clear();
        }
        match leases.acquire() {
            Some(l) => Ok((Some(l), 0, None)),
            None => Err(EngineError::SlotsBusy),
        }
    }

    /// After a generation stops right after a verify, rolls the recurrent state back to the last kept row `k` (the
    /// tokens after it were verified but are not part of the sequence). Returns false when the rollback failed; the
    /// reply is already out, so the caller only stops offering the end state for reuse.
    pub(super) fn rollback_verify(&mut self, k: usize) -> bool {
        match self.exec.restore_recurrent_to(k) {
            Ok(()) => {
                self.verify_stop_rollbacks += 1;
                true
            }
            Err(e) => {
                eprintln!("ocak: rollback after a verified stop failed: {e}");
                false
            }
        }
    }

    /// Ends a sequence's SWA lease: kept for adoption when `retain` holds the tokens its ring covers, else freed.
    pub(super) fn swa_end(&mut self, lease: Option<usize>, retain: Option<Vec<u32>>) {
        if let (Some(l), Some((_, leases))) = (lease, &mut self.swa) {
            match retain {
                Some(t) => leases.retain(l, t),
                None => leases.release(l),
            }
        }
    }

    /// Hybrid executors without paged recurrent snapshots that keep their live state (and one snapshot) for the next
    /// request to resume from. Nemotron-H and NemoChonk only on executors that export their state (the Vulkan ones).
    pub(super) fn linear_reuse(&self) -> bool {
        match self.cfg.arch.as_str() {
            "xing4_0" | "deepseek2" | "inkling2_loop" | "qwen4exp" => true,
            a => (turn_snap_arch(a) || end_snap_arch(a)) && self.linear_export,
        }
    }

    /// Position at which a Qwen4 / Nemotron-H request snapshots its linear state: the start of the last
    /// `<|im_start|>` turn (the generation prompt), if it lies inside the part still to be evaluated.
    pub(super) fn linear_snap_point(&self, tokens: &[u32], cache_n: usize, has_images: bool) -> Option<usize> {
        if has_images
            || self.rec_ok
            || !self.linear_export
            || !turn_snap_arch(&self.cfg.arch)
            || std::env::var("OCAK_NO_LINEAR_SNAP").is_ok()
        {
            return None;
        }
        let marker = self.tokenizer.token_id(turn_marker(&self.cfg.arch))?;
        let k = tokens.iter().rposition(|&t| t == marker)?;
        // Taking the state there splits the prefill, an extra pass over the weights (~0.15-0.2 s on a 12 GB card
        // with host-resident experts), which only a later turn with a longer shared prefix pays back.
        (k >= linear_snap_min() && k > cache_n && k + 1 < tokens.len()).then_some(k)
    }

    /// Parks the live sequence (if it is worth keeping) and brings back a parked one that `tokens` extend further than
    /// the live one, so `match_prefix_for_prompt` then resumes from it as from the live state.
    fn swap_in_parked(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        if park_max() == 0 || !self.exec.supports_hybrid_slots() {
            return Ok(());
        }
        let limit = tokens.len().saturating_sub(1);
        let live_n = resume_len(&self.linear_cached, self.linear_snap.as_ref(), tokens, limit);
        let best = self
            .parked
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.slot)
            .map(|(i, p)| (resume_len(&p.tokens, p.snap.as_ref(), tokens, limit), i))
            .max()
            .filter(|&(n, _)| n > live_n);
        if best.is_none() && live_n > 0 {
            return Ok(());
        }
        // The prompt does not continue the live sequence: it is about to be overwritten. The parked one to resume
        // leaves the list first, so parking the live one cannot evict it.
        let resume = best.map(|(_, i)| self.parked.remove(i));
        self.park_live()?;
        if let Some(p) = resume {
            if self.exec.unpark_sequence(p.id)? {
                eprintln!("ocak: resumed a parked {}-token sequence from host memory", p.len);
                self.linear_cached = p.tokens;
                self.linear_snap = p.snap;
            } else {
                self.linear_cached.clear();
                self.linear_snap = None;
            }
        }
        Ok(())
    }

    /// Copies the live sequence into host memory (dropping the least recently used parked one past `OCAK_PARK_SEQS`).
    pub(super) fn park_live(&mut self) -> Result<(), EngineError> {
        let len = self.linear_cached.len().max(self.linear_snap.as_ref().map_or(0, |(t, _)| t.len()));
        if park_max() == 0 || !self.exec.supports_hybrid_slots() || len < park_min(&self.cfg.arch) {
            return Ok(());
        }
        let tokens = std::mem::take(&mut self.linear_cached);
        let snap = self.linear_snap.take();
        self.park_clock += 1;
        if let Some(p) = self
            .parked
            .iter_mut()
            .find(|p| !p.slot && p.tokens == tokens && p.snap.as_ref().map(|s| &s.0) == snap.as_ref().map(|s| &s.0))
        {
            p.used = self.park_clock;
            return Ok(());
        }
        self.evict_parked();
        let id = self.park_next;
        self.park_next += 1;
        if self.exec.park_sequence(id, len)? {
            self.parked.push(ParkedSeq {
                id,
                len,
                tokens,
                snap,
                used: self.park_clock,
                slot: false,
            });
            eprintln!(
                "ocak: parked a {len}-token sequence in host memory ({} parked, {} MiB)",
                self.parked.len(),
                self.exec.parked_bytes() >> 20
            );
        }
        Ok(())
    }

    /// Gives parked conversations up, least recently used first, while the computer is short of RAM.
    fn trim_parked(&mut self) {
        #[cfg(feature = "vulkan")]
        while !crate::gpu_mem::host_has_room(0) {
            let Some(i) = parked_lru_index(&self.parked) else { break };
            let old = self.parked.remove(i);
            self.exec.drop_parked(old.id);
            eprintln!("ocak: dropped a parked {}-token sequence: little free RAM", old.len);
        }
    }

    /// Drops the least recently used parked snapshot. Solo and slot snapshots share one budget.
    fn evict_parked(&mut self) {
        while self.parked.len() >= park_max() {
            let Some(i) = parked_lru_index(&self.parked) else { break };
            let old = self.parked.remove(i);
            self.exec.drop_parked(old.id);
        }
    }

    pub(super) fn slot_parking_enabled(&self) -> bool {
        slot_prefix_enabled() && self.cfg.arch == "qwen4exp" && self.exec.supports_hybrid_slots() && park_max() > 0
    }

    /// Brings the longest parked slot sequence whose token history `tokens` extends back into the
    /// working state. `finish_slot_open` then swaps that state into the newly acquired slot.
    fn swap_in_slot_parked(&mut self, tokens: &[u32]) -> Result<Option<usize>, EngineError> {
        if !self.slot_parking_enabled() {
            return Ok(None);
        }
        let Some((n, i)) = slot_park_match(&self.parked, tokens) else {
            return Ok(None);
        };
        // Protect the hit from eviction while preserving a live solo conversation before overwriting it.
        let p = self.parked.remove(i);
        if let Err(e) = self.park_live() {
            self.parked.push(p);
            return Err(e);
        }
        if self.exec.unpark_sequence(p.id)? {
            eprintln!("ocak: reused a parked {n}-token slot sequence");
            Ok(Some(n))
        } else {
            Ok(None)
        }
    }

    /// Slot-path prefix lookup: exact token history first, then the ordinary solo/radix path.
    pub(super) fn match_prefix_for_slot(&mut self, tokens: &[u32]) -> Result<(usize, Vec<u32>), EngineError> {
        if let Some(n) = self.swap_in_slot_parked(tokens)? {
            return Ok((n, Vec::new()));
        }
        self.match_prefix_for_prompt(tokens)
    }

    /// Saves a finished slot's evaluated sequence into the shared host/GTT parked LRU: for the slot path, or with `solo`
    /// (see `ActiveSlot::park_snap`) for the single-request one.
    pub(super) fn park_slot_state(
        &mut self,
        id: usize,
        tokens: &[u32],
        eval_len: usize,
        solo: Option<Option<(Vec<u32>, Vec<u8>)>>,
    ) -> Result<(), EngineError> {
        let slot = solo.is_none();
        let snap = solo.flatten();
        let Some(tokens) = evaluated_history(tokens, eval_len, park_min(&self.cfg.arch)) else {
            return Ok(());
        };
        let len = tokens.len();
        self.park_clock = self.park_clock.wrapping_add(1);
        if let Some(p) = self.parked.iter_mut().find(|p| p.slot == slot && p.tokens == tokens) {
            p.used = self.park_clock;
            p.snap = snap.or(p.snap.take());
            return Ok(());
        }
        // Recycle vacant executor indices rather than growing its sparse vector on every slot close.
        let park_id = vacant_park_id(&self.parked);
        self.park_next = self.park_next.max(park_id + 1);
        if copy_slot_to_host(self.exec.as_mut(), id, park_id, len)? {
            self.evict_parked();
            self.parked.push(ParkedSeq {
                id: park_id,
                len,
                tokens: tokens.to_vec(),
                snap,
                used: self.park_clock,
                slot,
            });
            eprintln!("ocak: parked a {len}-token slot sequence for prefix reuse");
        }
        Ok(())
    }

    pub(super) fn match_prefix_for_prompt(&mut self, tokens: &[u32]) -> Result<(usize, Vec<u32>), EngineError> {
        let hybrid = self.cfg.is_hybrid;
        if hybrid && !self.rec_ok {
            self.swap_in_parked(tokens)?;
            self.trim_parked();
            let cached = std::mem::take(&mut self.linear_cached);
            let snap = self.linear_snap.take();
            let limit = tokens.len().saturating_sub(1);
            let lcp = cached.iter().zip(tokens).take(limit).take_while(|(a, b)| a == b).count();
            if (end_snap_arch(&self.cfg.arch) || turn_snap_arch(&self.cfg.arch)) && !(lcp > 0 && lcp == cached.len()) {
                // The next chat turn re-renders the previous reply, so it rarely extends the whole previous
                // sequence; it does extend the previous prompt, whose end-of-prefill state was kept.
                if let Some((st, blob)) = &snap {
                    let n = st.iter().zip(tokens).take(limit).take_while(|(a, b)| a == b).count();
                    if n > 0 && n == st.len() && self.exec.import_linear_state(blob)? {
                        if turn_snap_arch(&self.cfg.arch) {
                            self.linear_snap = snap;
                        }
                        return Ok((n, Vec::new()));
                    }
                }
            }
            // A turn-start snapshot stays valid while this request's tokens start with its own: the position-indexed
            // KV below it is rewritten with the same tokens (offered again at the end of `generate`). Anything else
            // overwrites that KV, also when the request fails halfway.
            if turn_snap_arch(&self.cfg.arch) {
                self.linear_snap = snap.filter(|(st, _)| tokens.len() >= st.len() && tokens[..st.len()] == st[..]);
            }
            // Xing's cache is pure per-position KV, so any common prefix resumes. Inkling also carries conv
            // histories and a sliding-window ring that only match the end of the previous sequence.
            let usable = match self.cfg.arch.as_str() {
                "xing4_0" | "deepseek2" => lcp,
                a if lcp == cached.len() && (end_snap_arch(a) || turn_snap_arch(a)) && self.linear_reuse() => lcp,
                _ => 0,
            };
            if usable > 0 {
                return Ok((usable, Vec::new()));
            }
            self.exec.reset_recurrent()?;
            return Ok((0, Vec::new()));
        }
        let match_slice = if tokens.len() > 1 { &tokens[..tokens.len() - 1] } else { &[] };
        let pm = self.pager.match_prefix(match_slice);
        if !hybrid {
            return Ok((pm.matched_tokens, pm.pages));
        }
        let mut pages = pm.pages;
        if !pages.is_empty() {
            let keys = prefix_page_keys(&tokens[..pm.matched_tokens]);
            if let Some((len, state)) = self.rec.lookup(&keys, pm.matched_tokens / PAGE_TOKENS) {
                if self.exec.import_recurrent(&state)? {
                    let keep = len / PAGE_TOKENS;
                    self.pager.release(&pages[keep..]);
                    pages.truncate(keep);
                    return Ok((len, pages));
                }
            }
        }
        self.pager.release(&pages);
        self.exec.reset_recurrent()?;
        Ok((0, Vec::new()))
    }

    /// Page-aligned positions in `(cache_n, prompt_len - 1]` where the recurrent state should be
    /// captured during prefill: periodic ones plus one a little before the end of the prompt, which
    /// is where the next turn of a chat diverges (the generation header differs).
    pub(super) fn plan_snap_points(&self, tokens: &[u32], cache_n: usize) -> Vec<usize> {
        if !self.rec_ok || tokens.len() < self.rec_min {
            return Vec::new();
        }
        let prompt_len = tokens.len();
        let last = prompt_len.saturating_sub(1) / PAGE_TOKENS * PAGE_TOKENS;
        let mut pts: Vec<usize> = (1..)
            .map(|i| i * self.rec_every)
            .take_while(|&p| p <= last)
            .filter(|&p| p > cache_n)
            .collect();
        if last > PAGE_TOKENS && last - PAGE_TOKENS > cache_n {
            pts.push(last - PAGE_TOKENS);
        }
        pts.sort_unstable();
        pts.dedup();
        let keys = prefix_page_keys(&tokens[..last]);
        pts.retain(|&p| !self.rec.contains(&keys[p / PAGE_TOKENS - 1]));
        pts
    }

    /// Captures the executor's recurrent state, which must be positioned after `tokens[..len]`.
    pub(super) fn store_snapshot(&mut self, tokens: &[u32], len: usize) {
        if len == 0 || !len.is_multiple_of(PAGE_TOKENS) {
            return; // snapshots are keyed by the page that ends at `len`
        }
        let keys = prefix_page_keys(&tokens[..len]);
        match self.exec.export_recurrent() {
            Ok(Some(state)) => self.rec.insert(keys[len / PAGE_TOKENS - 1], state),
            Ok(None) => self.rec_ok = false,
            Err(e) => eprintln!("ocak: recurrent snapshot failed: {e}"),
        }
    }
}
