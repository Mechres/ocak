//! Several requests at once: each one has a slot, and a step advances all of them.

use super::generate::constrain;
use super::*;

/// A request prepared for evaluation: prompt tokens, matched prefix pages and allocated KV pages.
struct PreparedSlot {
    tokens: Vec<u32>,
    spans: Vec<ImageSpan>,
    has_images: bool,
    cache_keys: Vec<u32>,
    slot_delta: i64,
    rec_slot: Option<usize>,
    swa_lease: Option<usize>,
    cache_n: usize,
    pages: Vec<u32>,
    prompt_len: usize,
    /// Residual hidden rows of the evaluated prompt tail (last <= 256 tokens) for the slot's MTP warm-up.
    mtp_rows: Vec<Vec<f32>>,
    /// Nemotron-H: where to take the turn-start snapshot, and the one that `close_slot` parks with the sequence.
    snap_at: Option<usize>,
    turn_snap: Option<(Vec<u32>, Vec<u8>)>,
}

/// A slot whose prompt is being evaluated chunk by chunk (see `Engine::begin_slot_chunked`).
pub struct PendingSlot {
    prep: PreparedSlot,
    req: GenRequest,
    next: usize,
    /// Positions where the evaluation must stop to capture a recurrent-state snapshot, then the prompt end.
    bounds: Vec<usize>,
    bound_idx: usize,
    prefill_ms: f64,
    /// Rolling tail (last <= 256) of the evaluated prompt tokens' residual hidden rows for MTP warm-up.
    mtp_tail: Vec<Vec<f32>>,
}

impl PendingSlot {
    /// Prompt tokens still to evaluate.
    pub fn remaining(&self) -> usize {
        self.prep.prompt_len.saturating_sub(self.next)
    }
}

// A plain interleaved forward does not advance the drafter's hidden row or KV position.
pub(super) fn invalidate_interleaved(slots: &mut [ActiveSlot], rows: &[usize], pending: bool) {
    if rows.len() > 1 || pending {
        for &idx in rows {
            slots[idx].pause_drafter();
        }
    }
}

pub(crate) fn slot_mtp_enabled() -> bool {
    std::env::var_os("OCAK_DISABLE_MTP").is_none() && std::env::var("OCAK_SLOTS_MTP").map_or(true, |v| v != "0")
}

/// Drafting with several slots in one step.
#[derive(Default)]
pub(super) struct SlotGate {
    /// Slots of the last step; with another number of them drafting is timed anew.
    n: usize,
    gate: crate::draft_gate::DraftGate,
    /// Drafted steps. With more slots than drafts fit in a step, the slots take turns.
    steps: usize,
}

pub struct ActiveSlot {
    pub(super) max_tokens: usize,
    pub(super) stopf: StopFilter,
    pub(super) tokens: Vec<u32>,
    pub(super) eval_len: usize,
    pub(super) pages: Vec<u32>,
    pub(super) pager_epoch: u64,
    pub(super) logits: Vec<f32>,
    pub(super) sampler: Sampler,
    pub(super) detok: IncrementalDetokenizer,
    pub(super) json_g: Option<Gate>,
    pub(super) think_gov: Option<ThinkingGovernor>,
    pub(super) gen_tokens: Vec<u32>,
    pub(super) full_text: String,
    pub(super) finish: FinishReason,
    pub(super) prompt_len: usize,
    pub(super) cache_n: usize,
    pub(super) prefill_eval_n: usize,
    pub(super) prompt_ms: f64,
    pub(super) t_dec: Instant,
    pub(super) done: bool,
    /// Recurrent-state slot (hybrid models).
    pub(super) rec_slot: Option<usize>,
    /// SWA ring lease (models with an SWA KV pool).
    pub(super) swa_lease: Option<usize>,
    /// Ring positions written so far when that may be past `tokens` (rejected drafts before a hand-over), else 0.
    pub(super) swa_written: usize,
    /// On an executor that keeps whole sequences (Qwen4): the end of the slot parks it for the next turn, with this
    /// turn-start snapshot.
    pub(super) park_snap: Option<Option<(Vec<u32>, Vec<u8>)>>,
    /// A Qwen4 request that began in a slot, maybe a title or a summary beside a chat: parking it does not evict a longer
    /// sequence (the place it takes can still make a later parking evict one).
    pub(super) park_yields: bool,
    /// With `park_snap`: the sequence's states from further back (`NativeEngine::linear_snaps`).
    pub(super) marks: LinearSnaps,
    pub(super) lp_k: Option<usize>,
    pub(super) logprobs: Vec<TokenLogprob>,
    /// RoPE position minus KV slot of this sequence (images shift the text that follows them).
    pub(super) rope_delta: i64,
    /// Radix keys of the prompt when it holds images (pad tokens replaced by content-derived ids); empty otherwise.
    pub(super) cache_keys: Vec<u32>,
    /// Multi-slot native MTP state: the slot's drafter is warmed on the prompt tail and drafts 1..3 tokens per step.
    pub(super) mtp_ok: bool,
    /// See `pause_drafter`.
    pub(super) mtp_paused: bool,
    /// Next position of the single-request path's drafter when this slot came from there (`resume_solo`).
    pub(super) solo_mtp_pos: Option<usize>,
    /// The slot's MTP drafter KV/indexer caches live in its own `SeqSet` (`slot_state_load`/`slot_state_save`).
    pub(super) mtp_h: Vec<f32>,
    pub(super) mtp_pos: usize,
    pub(super) mtp_ema: f32,
    pub(super) mtp_step: usize,
    /// Already selected by greedy or sampled verification; do not sample it twice.
    pub(super) forced_tok: Option<u32>,
    pub(super) mtp_drafted: usize,
    pub(super) mtp_accepted: usize,
    /// Whether the slot got a drafter cache of its own (`step_slots_drafted`), once it asked for one.
    pub(super) mtp_seq: Option<bool>,
}

impl ActiveSlot {
    /// Stops drafting while the slot is stepped together with others. Its drafter caches stay: once it runs alone again,
    /// drafts go on from them, with the tokens in between missing from the drafter's context (they are only drafts).
    fn pause_drafter(&mut self) {
        if !self.mtp_ok {
            return;
        }
        self.mtp_paused = true;
        self.mtp_ok = false;
        self.mtp_h = Vec::new();
    }

    pub(super) fn disable_drafter(&mut self) {
        self.mtp_paused = false;
        self.mtp_ok = false;
        self.mtp_h = Vec::new();
        self.mtp_pos = 0;
    }

    pub(super) fn finish_eog(&mut self, i: usize, emit: &mut impl FnMut(usize, u32, &str) -> bool) {
        self.end(FinishReason::Stop, i, emit);
    }

    /// Ends the reply, with the text held back so far.
    fn end(&mut self, why: FinishReason, i: usize, emit: &mut impl FnMut(usize, u32, &str) -> bool) {
        self.finish = why;
        self.done = true;
        let tail = self.drain_tail();
        if !tail.is_empty() {
            emit(i, 0, &tail);
        }
    }

    /// Log-probabilities recorded so far (empty unless the request set `GenRequest::logprobs`).
    pub fn logprobs(&self) -> &[TokenLogprob] {
        &self.logprobs
    }
}

impl ActiveSlot {
    /// Releases text held by the detokenizer / stop filter at the end of generation (nothing
    /// after a stop sequence), appends it to `full_text` and returns it for streaming.
    pub(super) fn drain_tail(&mut self) -> String {
        if self.stopf.stopped() {
            return String::new();
        }
        let (mut tail, _) = self.stopf.push(&self.detok.flush());
        tail.push_str(&self.stopf.flush());
        self.full_text.push_str(&tail);
        tail
    }
}

impl NativeEngine {
    /// Opens a continuous-batching decode slot: matches Radix KV prefix, prefills uncached prompt tokens,
    /// and returns an `ActiveSlot` ready for interleaved multi-slot `step_slots` calls.
    /// Everything `open_slot` does before the prompt is evaluated: tokenizing, trimming, prefix-cache match and
    /// page allocation. On error nothing stays allocated.
    fn prepare_slot(&mut self, req: &GenRequest) -> Result<PreparedSlot, EngineError> {
        let _ = self.exec.set_rope_delta(0);
        if self.needs_solo(req) {
            return Err(EngineError::Unsupported("image requests on hybrid models".into()));
        }
        let mut tokens = self.tokenizer.encode(&req.prompt, true, req.parse_special);
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_writes()?;
        self.check_tokens(&tokens)?;
        // As in `generate_impl_inner`: image markers expand to their patch tokens, so trim against what is left after them.
        let image_extra: usize = req.images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
        let trim_ctx = self.max_ctx.saturating_sub(image_extra).max(1);
        let (mut tokens, dropped) = self.fit_prompt_tokens_smart(&tokens, trim_reserve(req.max_tokens, self.max_ctx), trim_ctx);
        let spans = if req.images.is_empty() {
            Vec::new()
        } else {
            self.expand_image_tokens(&mut tokens, &req.images)?
        };
        let has_images = !spans.is_empty();
        let cache_keys: Vec<u32> = if has_images {
            self.image_cache_keys(&tokens, &spans, &req.images)
        } else {
            Vec::new()
        };
        // Qwen-VL: the RoPE position falls behind the KV slot after every image; Gemma image tokens keep plain positions.
        let slot_delta: i64 = if self.cfg.image_linear_positions() {
            0
        } else {
            spans
                .iter()
                .map(|sp| {
                    let img = &req.images[sp.image];
                    img.advance() - img.main.len() as i64
                })
                .sum()
        };
        if dropped > 0 {
            eprintln!(
                "ocak: slot prompt trimmed from {} to {} tokens (max_ctx {})",
                dropped + tokens.len(),
                tokens.len(),
                self.max_ctx
            );
        }
        // An image prompt cannot adopt a sliding-window ring.
        if let Some(path) = self.kv_cache_path.clone().filter(|_| !has_images || self.swa.is_none()) {
            match self.load_kv_cache(&path, &tokens) {
                Ok(n) if n > 0 => eprintln!("ocak: restored {n} cached KV pages from {}", path.display()),
                Ok(_) => {}
                Err(e) => eprintln!("ocak: could not restore KV cache: {e}"),
            }
        }
        let rec_slot = if self.cfg.is_hybrid {
            match self.acquire_rec_slot()? {
                Some(id) => Some(id),
                None => return Err(EngineError::SlotsBusy),
            }
        } else {
            None
        };
        let matched = if has_images && self.cfg.is_hybrid {
            self.match_prefix_for_prompt(&cache_keys)
        } else if has_images {
            let pm = self.pager.match_prefix(&cache_keys[..cache_keys.len().saturating_sub(1)]);
            Ok((pm.matched_tokens, pm.pages))
        } else {
            self.match_prefix_for_slot(&tokens)
        };
        // The slot takes the working state with it after the prefill (`slot_state_save` exchanges handles) and leaves a
        // fresh one: no in-place or turn-start resume point describes the working state after that.
        let mut turn_snap = None;
        if self.cfg.is_hybrid && !self.rec_ok {
            self.linear_cached.clear();
            self.linear_snaps.clear();
            turn_snap = self.linear_snap.take().filter(|_| slot_turn_snap(&self.cfg.arch));
        }
        let (cache_n, mut pages) = match matched {
            Ok(v) => v,
            Err(e) => {
                if let Some(id) = rec_slot {
                    self.release_rec_slot(id);
                }
                return Err(e);
            }
        };
        let (swa_lease, cache_n, swa_held) = match self.swa_begin_keeping(&tokens, has_images, cache_n, &mut pages) {
            Ok(v) => v,
            Err(e) => {
                if let Some(id) = rec_slot {
                    self.release_rec_slot(id);
                }
                return Err(e);
            }
        };

        let prompt_len = tokens.len();
        let need_pages = (prompt_len - 1) / PAGE_TOKENS + 1;
        while pages.len() < need_pages {
            match self.pager.alloc_page() {
                Some(p) => pages.push(p),
                None => {
                    self.pager.release(&pages);
                    if let Some(id) = rec_slot {
                        self.release_rec_slot(id);
                    }
                    // Nothing was written to an adopted ring yet: keep it for the retry (the request is requeued).
                    self.swa_end(swa_lease, swa_held);
                    return Err(EngineError::KvExhausted);
                }
            }
        }
        let snap_at = self
            .linear_snap_point(&tokens, cache_n, has_images)
            .filter(|_| slot_turn_snap(&self.cfg.arch));
        Ok(PreparedSlot {
            snap_at,
            turn_snap,
            tokens,
            spans,
            has_images,
            cache_keys,
            slot_delta,
            rec_slot,
            swa_lease,
            cache_n,
            pages,
            prompt_len,
            mtp_rows: Vec::new(),
        })
    }

    pub fn open_slot(&mut self, req: GenRequest) -> Result<ActiveSlot, EngineError> {
        let want_mtp = self.slot_mtp_ok(&req);
        let mut prep = self.prepare_slot(&req)?;
        let (rec_slot, swa_lease, cache_n, prompt_len) = (prep.rec_slot, prep.swa_lease, prep.cache_n, prep.prompt_len);
        let mut mtp_rows: Vec<Vec<f32>> = Vec::new();
        if let Some(l) = swa_lease {
            self.exec.set_swa_lease(l);
        }
        let t_prefill = Instant::now();
        if prep.has_images {
            if let Err(e) = self.prefill_with_images(&prep.tokens, &prep.spans, &req.images, &prep.pages, cache_n, false, None) {
                self.pager.release(&prep.pages);
                if let Some(id) = rec_slot {
                    self.release_rec_slot(id);
                }
                self.swa_end(swa_lease, None);
                let _ = self.exec.set_rope_delta(0);
                return Err(e);
            }
        } else if cache_n < prompt_len {
            let bounds = self.slot_bounds(&prep);
            let win_start = prompt_len.saturating_sub(256);
            let mut seg_start = cache_n;
            for &seg_end in &bounds {
                let is_last = seg_end == prompt_len;
                let mut r = if seg_end > win_start && want_mtp {
                    // Collect the last 256 residual hidden rows of the prompt for the slot's MTP drafter warm-up.
                    let need = seg_end - seg_start.max(win_start);
                    match self
                        .exec
                        .forward_batch_collect_hiddens_tail(&prep.tokens[seg_start..seg_end], seg_start, &prep.pages, need)
                    {
                        Ok(rows) => {
                            mtp_rows.extend(rows.into_iter().skip(seg_end - seg_start - need));
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let out = Out {
                        logits: is_last,
                        hidden: false,
                    };
                    self.exec
                        .forward_batch(&prep.tokens[seg_start..seg_end], seg_start, &prep.pages, out)
                };
                if r.is_ok() && !is_last {
                    r = self.slot_snapshot(&mut prep, seg_end);
                }
                if let Err(e) = r {
                    self.pager.release(&prep.pages);
                    if let Some(id) = rec_slot {
                        self.release_rec_slot(id);
                    }
                    self.swa_end(swa_lease, None);
                    return Err(e);
                }
                seg_start = seg_end;
            }
        }
        prep.mtp_rows = mtp_rows;
        self.finish_slot_open(&req, prep, t_prefill.elapsed().as_secs_f64() * 1000.0)
    }

    /// Prompt positions where a slot's evaluation stops for a snapshot, then the prompt end.
    fn slot_bounds(&self, p: &PreparedSlot) -> Vec<usize> {
        let mut bounds = self.plan_snap_points(&p.tokens, p.cache_n);
        bounds.extend(p.snap_at);
        bounds.sort_unstable();
        bounds.dedup();
        bounds.push(p.prompt_len);
        bounds
    }

    /// The state at position `at` of a slot's prompt, just evaluated: stores the snapshots due there.
    fn slot_snapshot(&mut self, p: &mut PreparedSlot, at: usize) -> Result<(), EngineError> {
        self.store_snapshot(&p.tokens, at);
        if p.snap_at == Some(at) {
            p.turn_snap = self.exec.export_linear_state()?.map(|b| (p.tokens[..at].to_vec(), b));
        }
        Ok(())
    }

    /// Whether `req` has to run on the single-request path (`generate`): requests for hidden states, and image requests on
    /// hybrid models, except those that continue such chats as text (`linear_image_reuse`).
    pub fn needs_solo(&self, req: &GenRequest) -> bool {
        req.hiddens.is_some() || (!req.images.is_empty() && !self.slots_take_images())
    }

    /// Whether requests with images can run beside others.
    pub fn slots_take_images(&self) -> bool {
        !self.cfg.is_hybrid || self.linear_image_reuse()
    }

    /// Whether `begin_slot_chunked` can interleave this request's prompt evaluation with other slots' decode
    /// steps: text-only requests (image rope offsets are shared executor state) on models with multi-slot decode.
    /// A non-hybrid half-evaluated prompt lives only in its own KV pages. A hybrid one also owns the executor's
    /// working recurrent state (multi-slot decode uses the per-slot state buffers instead), so at most one may be
    /// pending at a time: see `chunked_prefill_exclusive`.
    pub fn can_chunk_prefill(&self, req: &GenRequest) -> bool {
        req.images.is_empty() && self.supports_multi_slot() && !self.hybrid_pending
    }

    /// Prompt tokens to evaluate per `advance_prefill` call: the executor's own prefill chunk, so a chunked prompt is
    /// computed exactly as an unchunked one would be (same chunk boundaries, bit-identical results).
    pub fn prefill_chunk_hint(&self) -> usize {
        self.exec.prefill_chunk_tokens()
    }

    /// True when only one chunked prompt may be pending at a time (hybrid models).
    pub fn chunked_prefill_exclusive(&self) -> bool {
        self.cfg.is_hybrid
    }

    /// Starts a slot whose prompt is evaluated in chunks by `advance_prefill`. Only valid when
    /// `can_chunk_prefill` is true.
    pub fn begin_slot_chunked(&mut self, req: GenRequest) -> Result<PendingSlot, EngineError> {
        debug_assert!(self.can_chunk_prefill(&req));
        let _ = self.exec.set_rope_delta(0);
        let prep = self.prepare_slot(&req)?;
        // Chunks stop at the recurrent-state snapshot points so the prefix cache keeps getting its snapshots.
        let bounds = self.slot_bounds(&prep);
        if self.cfg.is_hybrid {
            self.hybrid_pending = true;
        }
        Ok(PendingSlot {
            next: prep.cache_n,
            bounds,
            bound_idx: 0,
            prep,
            req,
            prefill_ms: 0.0,
            mtp_tail: Vec::new(),
        })
    }

    /// Evaluates up to `max_tokens` more prompt tokens. Returns `true` when the prompt is complete and the
    /// slot can be finished with `finish_slot`; this must happen before the executor runs anything else, as
    /// the last chunk's logits are still in it.
    pub fn advance_prefill(&mut self, p: &mut PendingSlot, max_tokens: usize) -> Result<bool, EngineError> {
        let prompt_len = p.prep.prompt_len;
        if p.next >= prompt_len {
            return Ok(true);
        }
        // A vision slot stepped between chunks may have left a non-zero rope delta.
        let _ = self.exec.set_rope_delta(0);
        while p.bounds.get(p.bound_idx).is_some_and(|&b| b <= p.next) {
            p.bound_idx += 1;
        }
        let limit = p.bounds.get(p.bound_idx).copied().unwrap_or(prompt_len);
        let end = (p.next + max_tokens.max(1)).min(limit);
        let is_last = end == prompt_len;
        let t0 = Instant::now();
        if let Some(l) = p.prep.swa_lease {
            self.exec.set_swa_lease(l);
        }
        let want_mtp = self.slot_mtp_ok(&p.req);
        let win_start = prompt_len.saturating_sub(256);
        let need_rows = if want_mtp && end > win_start {
            end - p.next.max(win_start)
        } else {
            0
        };
        let chunk_len = end - p.next;
        let r: Result<(), EngineError> = if need_rows > 0 {
            match self
                .exec
                .forward_batch_collect_hiddens_tail(&p.prep.tokens[p.next..end], p.next, &p.prep.pages, need_rows)
            {
                Ok(rows) => {
                    let filled: Vec<Vec<f32>> = rows.into_iter().skip(chunk_len - need_rows).collect();
                    p.mtp_tail.extend(filled);
                    if p.mtp_tail.len() > 256 {
                        let cut = p.mtp_tail.len() - 256;
                        p.mtp_tail.drain(..cut);
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else {
            let out = Out {
                logits: is_last,
                hidden: false,
            };
            self.exec.forward_batch(&p.prep.tokens[p.next..end], p.next, &p.prep.pages, out)
        };
        p.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
        r?;
        p.next = end;
        if !is_last && p.bounds.get(p.bound_idx) == Some(&end) {
            self.slot_snapshot(&mut p.prep, end)?;
            p.bound_idx += 1;
        }
        Ok(is_last)
    }

    /// Completes a pending slot whose prompt has been fully evaluated.
    pub fn finish_slot(&mut self, mut p: PendingSlot) -> Result<ActiveSlot, EngineError> {
        debug_assert!(p.next >= p.prep.prompt_len);
        self.hybrid_pending = false;
        p.prep.mtp_rows = std::mem::take(&mut p.mtp_tail);
        self.finish_slot_open(&p.req, p.prep, p.prefill_ms)
    }

    /// Drops a pending slot (client went away or an error elsewhere), freeing its KV pages.
    pub fn abort_pending(&mut self, p: PendingSlot) {
        self.hybrid_pending = false;
        self.pager.release(&p.prep.pages);
        if let Some(id) = p.prep.rec_slot {
            self.release_rec_slot(id);
        }
        self.swa_end(p.prep.swa_lease, None);
    }

    /// Completes `open_slot` after the prompt has been evaluated: saves recurrent state, publishes the
    /// prefix to the radix cache and builds the slot's sampler / detokenizer state.
    fn finish_slot_open(&mut self, req: &GenRequest, prep: PreparedSlot, prompt_ms: f64) -> Result<ActiveSlot, EngineError> {
        let PreparedSlot {
            tokens,
            has_images,
            cache_keys,
            slot_delta,
            rec_slot,
            swa_lease,
            cache_n,
            pages,
            prompt_len,
            mtp_rows,
            mut turn_snap,
            ..
        } = prep;
        // Native MTP state for multi-slot decode: the prefill collected the prompt tail's residual hidden rows
        // when this request is eligible. Warm the slot's drafter KV on up to 256 prompt pairs while the working
        // state still holds this sequence's prefill result (the slot's own drafter caches travel with `slot_state_save`).
        let prefill_h = if rec_slot.is_some() && !has_images && self.slot_mtp_ok(req) {
            self.exec.mtp_hidden().to_vec()
        } else {
            Vec::new()
        };
        let mtp_ok = !prefill_h.is_empty();
        let mut mtp_pos = 0usize;
        if mtp_ok && std::env::var("OCAK_SLOTS_MTP_WARM").map_or(true, |v| v != "0") && rec_slot.is_some() {
            // Prefix hits and snapshot boundaries may leave less than a full window.
            let pairs = mtp_rows.len().min(prompt_len).saturating_sub(1);
            if pairs > 0 {
                match self.exec.mtp_warm(&mtp_rows[..pairs], &tokens[prompt_len - pairs..prompt_len], 0) {
                    Ok(n) => mtp_pos = n,
                    Err(e) => eprintln!("ocak: qwen4exp slot MTP prompt warm failed: {e}"),
                }
            }
        }
        if let Some(id) = rec_slot {
            let mut r = Ok(());
            if slot_turn_snap(&self.cfg.arch) && end_snap_arch(&self.cfg.arch) && park_max() > 0 {
                let keys = if has_images { &cache_keys } else { &tokens };
                r = self
                    .exec
                    .export_linear_state()
                    .map(|b| turn_snap = b.map(|b| (keys[..prompt_len].to_vec(), b)));
            }
            if let Err(e) = r.and_then(|()| self.exec.slot_state_save(id)) {
                self.pager.release(&pages);
                self.release_rec_slot(id);
                self.swa_end(swa_lease, None);
                return Err(e);
            }
        }
        let prefill_eval_n = prompt_len - cache_n;
        if !self.cfg.is_hybrid || self.rec_ok {
            self.cache_prompt(if has_images { &cache_keys } else { &tokens }, &pages);
        }

        let mut sampler = Sampler::new(req.sampler.clone());
        for &t in &tokens {
            sampler.accept(t);
        }
        let in_think = self.prompt_in_think(&tokens);
        let json_g = self.reply_gate(req, &tokens, in_think);
        let think_gov = req.thinking.as_ref().and_then(|tc| self.think_governor(tc, in_think));
        Ok(ActiveSlot {
            max_tokens: req.max_tokens,
            stopf: StopFilter::new(&req.stop),
            tokens,
            eval_len: prompt_len,
            pages,
            pager_epoch: self.pager_epoch,
            logits: self.exec.logits().to_vec(),
            sampler,
            detok: IncrementalDetokenizer::marking(req.call_tokens),
            json_g,
            think_gov,
            gen_tokens: Vec::new(),
            full_text: String::new(),
            finish: FinishReason::Length,
            prompt_len,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            t_dec: Instant::now(),
            done: false,
            rec_slot,
            swa_lease,
            swa_written: 0,
            park_snap: (rec_slot.is_some() && slot_turn_snap(&self.cfg.arch)).then_some(turn_snap),
            park_yields: self.cfg.arch == "qwen4exp" && !slot_prefix_enabled(),
            marks: LinearSnaps::new(0),
            lp_k: req.logprobs,
            logprobs: Vec::new(),
            rope_delta: slot_delta,
            cache_keys,
            mtp_ok,
            mtp_paused: false,
            solo_mtp_pos: None,
            mtp_h: prefill_h,
            mtp_pos,
            mtp_ema: 0.80,
            mtp_step: 0,
            forced_tok: None,
            mtp_drafted: 0,
            mtp_accepted: 0,
            mtp_seq: None,
        })
    }

    /// Row-batch concurrent slots. A lone eligible slot may emit additional verified tokens.
    /// Returns `done[i]` for each slot.
    pub fn step_slots<F>(&mut self, slots: &mut [ActiveSlot], mut on_token: F) -> Result<Vec<bool>, EngineError>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        let n_slots = slots.iter().filter(|s| !s.done).count();
        let mut need_fwd: Vec<usize> = Vec::with_capacity(slots.len());
        for (i, s) in slots.iter_mut().enumerate() {
            if s.done {
                continue;
            }
            if s.pager_epoch != self.pager_epoch {
                return Err(EngineError::Context("active slot invalidated by clear_kv".into()));
            }
            if s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx {
                s.done = true;
                let tail = s.drain_tail();
                if !tail.is_empty() {
                    let _ = on_token(i, 0, &tail);
                }
                continue;
            }
            let raw_logits = s.lp_k.map(|_| s.logits.clone());
            // The reasoning limit goes first, as in `decode_solo`, from where a waiting token may come.
            let next_tok = if let Some(forced) = s.think_gov.as_mut().and_then(|g| g.forced_next()) {
                s.forced_tok = None;
                forced
            } else if let Some(ft) = s.forced_tok.take() {
                ft
            } else {
                if let Some(jg) = &mut s.json_g {
                    jg.mask_logits(&self.tokenizer, &mut s.logits, s.sampler.params());
                }
                s.sampler.sample(&mut s.logits)
            };
            if next_tok == NO_TOKEN {
                s.eval_len = 0; // keeps it out of the prefix cache
                if n_slots < 2 {
                    return Err(EngineError::Nan);
                }
                // As without KV pages below: the other sequences go on.
                eprintln!("ocak: {}: one of {n_slots} replies ends early", EngineError::Nan);
                s.end(FinishReason::Length, i, &mut on_token);
                continue;
            }
            if let (Some(k), Some(raw)) = (s.lp_k, &raw_logits) {
                s.logprobs.push(token_logprob(&self.tokenizer, raw, next_tok, k));
            }
            if self.tokenizer.is_eog(next_tok) {
                s.finish_eog(i, &mut on_token);
                continue;
            }
            s.sampler.accept(next_tok);
            if let Some(tg) = &mut s.think_gov {
                tg.observe(next_tok);
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            if let Some(jg) = &mut s.json_g {
                jg.observe(next_tok, bytes);
            }
            let piece = s.detok.push_token(next_tok, bytes);
            s.gen_tokens.push(next_tok);
            s.tokens.push(next_tok);
            let (emit, stopped) = s.stopf.push(&piece);
            s.full_text.push_str(&emit);
            if stopped {
                s.finish = FinishReason::Stop;
                s.done = true;
                let _ = on_token(i, next_tok, &emit);
                continue;
            }
            if !on_token(i, next_tok, &emit) {
                s.finish = FinishReason::Cancelled;
                s.done = true;
                continue;
            }
            if s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx {
                s.done = true;
                let tail = s.drain_tail();
                if !tail.is_empty() {
                    let _ = on_token(i, 0, &tail);
                }
                continue;
            }
            let pos = s.tokens.len() - 1;
            let need = pos / PAGE_TOKENS + 1;
            let mut exhausted = false;
            while s.pages.len() < need {
                match self.pager.alloc_page() {
                    Some(pg) => s.pages.push(pg),
                    None => {
                        exhausted = true;
                        break;
                    }
                }
            }
            if exhausted {
                // Out of KV pages: with other sequences in flight, end this one at its current length
                // (its pages return to the pool when it closes) instead of failing the whole batch.
                if n_slots < 2 {
                    return Err(EngineError::KvExhausted);
                }
                s.end(FinishReason::Length, i, &mut on_token);
                continue;
            }
            if s.cache_keys.is_empty() {
                self.keep_prompt_ring(s.swa_lease, &s.tokens, s.prompt_len);
            }
            need_fwd.push(i);
        }

        invalidate_interleaved(slots, &need_fwd, self.hybrid_pending);
        #[cfg(feature = "vulkan")]
        let drafts = need_fwd.len() >= 2 && self.slots_draft();
        #[cfg(feature = "vulkan")]
        if drafts && self.step_slots_drafted(slots, &need_fwd, &mut on_token)? {
            return Ok(slots.iter().map(|s| s.done).collect());
        }
        // The hidden state of an earlier token is no use for the next draft.
        for &idx in &need_fwd {
            if !slots[idx].mtp_ok {
                slots[idx].mtp_h.clear();
            }
        }
        if need_fwd.len() >= 2 {
            #[cfg(feature = "vulkan")]
            let t0 = Instant::now();
            let steps: Vec<SlotStep<'_>> = need_fwd
                .iter()
                .map(|&idx| {
                    let s = &slots[idx];
                    SlotStep {
                        token: *s.tokens.last().unwrap(),
                        pos: s.tokens.len() - 1,
                        page_table: &s.pages,
                        rec_slot: s.rec_slot.unwrap_or(usize::MAX),
                        rope_delta: s.rope_delta,
                        swa_lease: s.swa_lease.unwrap_or(0),
                    }
                })
                .collect();
            if let Some(all_logits) = self.exec.forward_multi_slot(&steps)? {
                for (&idx, l) in need_fwd.iter().zip(all_logits) {
                    slots[idx].logits = l;
                    slots[idx].eval_len = slots[idx].tokens.len();
                }
                #[cfg(feature = "vulkan")]
                if drafts {
                    self.slot_gate.gate.plain_step(t0.elapsed().as_secs_f64(), need_fwd.len());
                }
            } else {
                for &idx in &need_fwd {
                    self.forward_one_slot(&mut slots[idx])?;
                }
            }
        } else if let Some(&idx) = need_fwd.first() {
            if slots[idx].mtp_paused && !self.hybrid_pending {
                // Alone again: this step runs without a draft and gives the hidden row for the next one.
                slots[idx].mtp_paused = false;
                slots[idx].mtp_ok = true;
            }
            if slots[idx].mtp_ok && slots[idx].rec_slot.is_some() {
                self.step_slot_mtp(&mut slots[idx], idx, &mut on_token)?;
            } else {
                // While a hybrid prompt is chunk-prefilling, forward_one_slot parks and restores the whole
                // working recurrent state (~600 MiB of copies per token on 27B). The multi-slot path runs
                // on the slot's own state in place, so use it for a single step too.
                let mut done = false;
                if self.hybrid_pending && slots[idx].rec_slot.is_some() {
                    let s = &slots[idx];
                    let step = SlotStep {
                        token: *s.tokens.last().unwrap(),
                        pos: s.tokens.len() - 1,
                        page_table: &s.pages,
                        rec_slot: s.rec_slot.unwrap_or(usize::MAX),
                        rope_delta: s.rope_delta,
                        swa_lease: s.swa_lease.unwrap_or(0),
                    };
                    if let Some(mut l) = self.exec.forward_multi_slot(&[step])? {
                        slots[idx].logits = l.swap_remove(0);
                        slots[idx].eval_len = slots[idx].tokens.len();
                        done = true;
                    }
                }
                if !done {
                    self.forward_one_slot(&mut slots[idx])?;
                }
            }
        }

        Ok(slots.iter().map(|s| s.done).collect())
    }

    /// Finalizes an `ActiveSlot`, registering its evaluated pages in the Radix KV tree and releasing active refs.
    pub fn close_slot(&mut self, mut slot: ActiveSlot) -> GenResult {
        slot.drain_tail();
        // What the prefix caches know the sequence by.
        let mut keys = std::mem::take(&mut slot.cache_keys);
        let has_images = !keys.is_empty();
        if has_images {
            keys.extend_from_slice(&slot.tokens[slot.prompt_len.min(slot.tokens.len())..]);
        } else {
            keys.clone_from(&slot.tokens);
        }
        if let Some(id) = slot.rec_slot.take() {
            // Error cleanup can close unfinished slots with partially updated recurrent state.
            let mut solo = slot.park_snap.take();
            if let Some(snap) = &mut solo {
                snap.take_if(|(st, _)| !end_snap_holds(&self.cfg.arch, slot.eval_len.saturating_sub(st.len())));
            }
            let park = if solo.is_some() {
                park_max() > 0
            } else {
                self.slot_parking_enabled()
            };
            if slot.pager_epoch == self.pager_epoch && slot.done && park {
                if let Err(e) = self.park_slot_state(id, &keys, slot.eval_len, solo, slot.marks.take(), slot.park_yields) {
                    eprintln!("ocak: could not park slot sequence for prefix reuse: {e}");
                }
            }
            self.release_rec_slot(id);
        }
        // Keep the ring lease for adoption by a continuation (not for image prompts or after a cache clear).
        let keep =
            (!has_images && slot.pager_epoch == self.pager_epoch).then(|| slot.tokens[..slot.eval_len.min(slot.tokens.len())].to_vec());
        match (slot.swa_lease.take(), keep, &mut self.swa) {
            (Some(l), Some(t), Some((_, leases))) => leases.retain_written(l, t, slot.swa_written),
            (l, _, _) => self.swa_end(l, None),
        }
        if slot.pager_epoch == self.pager_epoch {
            let upto = slot.eval_len.min(slot.tokens.len());
            if !self.cfg.is_hybrid && (!has_images || upto > slot.prompt_len) {
                self.pager.insert_prefix(&keys[..upto], &slot.pages);
            }
            self.pager.release(&slot.pages);
        }
        let dec_ms = slot.t_dec.elapsed().as_secs_f64() * 1000.0;
        let timings = Timings {
            prompt_n: slot.prompt_len,
            cache_n: slot.cache_n,
            prompt_ms: slot.prompt_ms,
            prompt_per_second: if slot.prompt_ms > 0.0 {
                slot.prefill_eval_n as f64 / (slot.prompt_ms / 1000.0)
            } else {
                0.0
            },
            predicted_n: slot.gen_tokens.len(),
            predicted_ms: dec_ms,
            predicted_per_second: if dec_ms > 0.0 {
                slot.gen_tokens.len() as f64 / (dec_ms / 1000.0)
            } else {
                0.0
            },
            mtp_drafted: slot.mtp_drafted,
            mtp_accepted: slot.mtp_accepted,
        };
        GenResult {
            stop_sequence: slot.stopf.matched().map(str::to_string),
            text: slot.full_text,
            tokens: slot.gen_tokens,
            logprobs: slot.logprobs,
            finish_reason: slot.finish,
            timings,
        }
    }
    /// Reserves a recurrent-state slot (device memory) for a new hybrid sequence; `None` when the
    /// executor has no memory for another one.
    pub(super) fn acquire_rec_slot(&mut self) -> Result<Option<usize>, EngineError> {
        let id = self.rec_slot_free.pop().unwrap_or(self.rec_slot_next);
        if !self.exec.slot_state_alloc(id)? {
            return Ok(None);
        }
        if id == self.rec_slot_next {
            self.rec_slot_next += 1;
        }
        Ok(Some(id))
    }

    pub(super) fn release_rec_slot(&mut self, id: usize) {
        #[cfg(feature = "vulkan")]
        if let Some(m) = self.mtp.as_mut() {
            m.close_seq(id, None);
        }
        self.exec.slot_state_free(id);
        self.rec_slot_free.push(id);
    }

    /// Only Qwen4 text slots can use the native drafter.
    pub(super) fn slot_mtp_ok(&self, req: &GenRequest) -> bool {
        self.native_mtp && self.verify_cap >= 1 && self.cfg.arch == "qwen4exp" && req.images.is_empty() && slot_mtp_enabled()
    }

    /// One multi-slot decode step with native MTP (Qwen4): the slot drafts 1..3 tokens through the shared MTP
    /// head (its own per-slot drafter KV/indexer caches and hidden state), verifies them in one batched pass on
    /// the slot's own recurrent state, accepts the greedy/sampled prefix and rolls the recurrent state back.
    fn step_slot_mtp<F>(&mut self, s: &mut ActiveSlot, i: usize, on_token: &mut F) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        let Some(id) = s.rec_slot else {
            return self.forward_one_slot(s);
        };
        let pos = s.tokens.len() - 1;
        if !s.mtp_ok || s.mtp_h.is_empty() {
            return self.forward_one_slot(s);
        }
        let want_nd = mtp_drafts(3).min(self.verify_cap);
        let probe = s.mtp_step.is_multiple_of(16);
        s.mtp_step += 1;
        // Skip drafting while recent accept-per-draft is too low to pay for the verify batch
        // (a 2-token verify costs ~1.8x a single token); probe every 16 tokens to notice recovery.
        if !probe && s.mtp_ema < 0.55 {
            return self.forward_one_slot(s);
        }
        let mut nd = if s.mtp_ema >= 0.80 { want_nd } else { 1 };
        let room = s
            .max_tokens
            .saturating_sub(s.gen_tokens.len() + 1)
            .min(self.max_ctx.saturating_sub(s.tokens.len() + 1));
        nd = nd.min(room);
        while nd > 0 && s.pages.len() < (pos + nd) / PAGE_TOKENS + 1 {
            match self.pager.alloc_page() {
                Some(pg) => s.pages.push(pg),
                None => nd -= 1,
            }
        }
        if nd == 0 {
            return self.forward_one_slot(s);
        }
        self.exec.slot_state_load(id)?;
        let outcome = (|| -> Result<(), EngineError> {
            self.exec.set_rope_delta(s.rope_delta)?;
            if let Some(l) = s.swa_lease {
                self.exec.set_swa_lease(l);
            }
            let next_tok = *s.tokens.last().unwrap();
            let p0 = s.mtp_pos;
            let mut drafts: Vec<u32> = Vec::with_capacity(nd);
            if let Some(d) = self.dr_draft(&s.mtp_h, next_tok, p0) {
                drafts.push(d);
                while drafts.len() < nd {
                    let at = p0 + drafts.len();
                    match self.dr_chain(*drafts.last().unwrap(), at) {
                        Some(d2) => drafts.push(d2),
                        None => break,
                    }
                }
            }
            let mut verified = false;
            if !drafts.is_empty() {
                let vtoks: Vec<u32> = std::iter::once(next_tok).chain(drafts.iter().copied()).collect();
                let greedy = s.sampler.params().is_plain_greedy() && s.json_g.is_none() && s.lp_k.is_none();
                let mut vrows: Option<Vec<u32>> = None;
                let mut lsrows: Option<Vec<Vec<f32>>> = None;
                let mut hs: Vec<Vec<f32>> = Vec::new();
                let mut ok = false;
                if greedy {
                    if let Some((v, h)) = self.exec.forward_verify_argmax(&vtoks, pos, &s.pages)? {
                        vrows = Some(v);
                        hs = h;
                        ok = true;
                    }
                } else if let Some((ls, h)) = self.exec.forward_verify_logits(&vtoks, pos, &s.pages)? {
                    lsrows = Some(ls);
                    hs = h;
                    ok = true;
                }
                if ok {
                    verified = true;
                    if let Some(k) = self.take_drafts(s, i, &drafts, vrows, lsrows, &hs, on_token) {
                        self.exec.restore_recurrent_to(k)?;
                    }
                }
            }
            if !verified {
                // Unsupported verification cannot keep a coherent draft history.
                s.disable_drafter();
                self.forward_loaded_slot(s)?;
                s.forced_tok = None;
            }
            Ok(())
        })();
        let r = outcome.and(self.exec.slot_state_save(id));
        if r.is_err() {
            s.eval_len = 0; // the state may be past the kept tokens: `close_slot` must not park it
        }
        r
    }

    /// Emits the drafts of a slot that its verified rows confirm and leaves the slot ready for its next token. `hs`: the
    /// hidden state of each row, and `vrows` (greedy) or `lsrows` what follows it. Returns `k` if the recurrent state has to
    /// go back to where it was after row `k`.
    #[allow(clippy::too_many_arguments)]
    fn take_drafts<F>(
        &mut self,
        s: &mut ActiveSlot,
        i: usize,
        drafts: &[u32],
        vrows: Option<Vec<u32>>,
        mut lsrows: Option<Vec<Vec<f32>>>,
        hs: &[Vec<f32>],
        on_token: &mut F,
    ) -> Option<usize>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        let nd = drafts.len();
        s.mtp_drafted += nd;
        // The token after row `k`: forced by the reasoning limit, or chosen from the (JSON-masked) row.
        let mut choose = |tok: &Tokenizer, s: &mut ActiveSlot, k: usize| {
            let mut row = lsrows.as_mut().map(|l| &mut l[k]);
            if let (Some(_), Some(l)) = (s.lp_k, &row) {
                // Raw logits of the token that comes next, kept for the next step if it is not a draft.
                s.logits.copy_from_slice(l);
            }
            let forced = constrain(tok, &mut s.think_gov, &mut s.json_g, row.as_deref_mut(), &s.sampler);
            forced.unwrap_or_else(|| match (&vrows, row) {
                (Some(v), _) => v[k],
                (None, Some(l)) => s.sampler.sample(l),
                (None, None) => NO_TOKEN,
            })
        };
        let mut chosen = choose(&self.tokenizer, s, 0);
        let mut acc = 0usize;
        let mut next_pos = s.mtp_pos + 1;
        while acc < nd && chosen == drafts[acc] {
            let dt = drafts[acc];
            if let Some(k) = s.lp_k {
                s.logprobs.push(token_logprob(&self.tokenizer, &s.logits, dt, k));
            }
            if self.tokenizer.is_eog(dt) {
                s.finish_eog(i, on_token);
                s.eval_len = s.tokens.len();
                return Some(acc);
            }
            s.mtp_accepted += 1;
            s.sampler.accept(dt);
            let b2 = self.tokenizer.token_bytes_ref(dt);
            if let Some(tg) = &mut s.think_gov {
                tg.observe(dt);
            }
            if let Some(jg) = &mut s.json_g {
                jg.observe(dt, b2);
            }
            let p2 = s.detok.push_token(dt, b2);
            s.gen_tokens.push(dt);
            s.tokens.push(dt);
            let (emit, stopped) = s.stopf.push(&p2);
            s.full_text.push_str(&emit);
            let go_on = on_token(i, dt, &emit);
            let full = s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx;
            if stopped || !go_on || full {
                s.done = true;
                s.eval_len = s.tokens.len();
                if stopped {
                    s.finish = FinishReason::Stop;
                } else if !go_on {
                    s.finish = FinishReason::Cancelled;
                } else {
                    let tail = s.drain_tail();
                    if !tail.is_empty() {
                        let _ = on_token(i, 0, &tail);
                    }
                }
                return (acc + 1 < nd).then_some(acc + 1);
            }
            if self.dr_warm(&hs[acc], dt, next_pos) {
                next_pos += 1;
            }
            acc += 1;
            if acc < nd {
                chosen = choose(&self.tokenizer, s, acc);
            }
        }
        s.mtp_ema = 0.8 * s.mtp_ema + 0.2 * (acc as f32 / nd as f32);
        s.eval_len = s.tokens.len();
        s.mtp_h.clone_from(&hs[acc]);
        s.mtp_pos = next_pos;
        s.forced_tok = if acc < nd {
            Some(chosen)
        } else if let Some(v) = &vrows {
            Some(v[nd])
        } else {
            if let Some(l) = &lsrows {
                s.logits.copy_from_slice(&l[nd]);
            }
            None
        };
        (acc < nd).then_some(acc)
    }

    /// Whether slots draft with the model's own MTP head while several run in one step. Not with experts in its layers:
    /// a drafted row reads experts of its own, as slow as another chat.
    fn slots_draft(&self) -> bool {
        self.cfg.is_hybrid
            && self.cfg.moe.is_none()
            && self.verify_cap >= 1
            && slot_mtp_enabled()
            && self.mtp.as_ref().is_some_and(|m| m.has_seqs())
    }

    /// A step of the slots `need` together in which each may bring a draft of its own along. False when nothing was done.
    #[cfg(feature = "vulkan")]
    fn step_slots_drafted<F>(&mut self, slots: &mut [ActiveSlot], need: &[usize], on_token: &mut F) -> Result<bool, EngineError>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        if self.slot_gate.n != need.len() {
            self.slot_gate = SlotGate::default();
            self.slot_gate.n = need.len();
            self.slot_gate.gate.new_turn();
        }
        let t0 = Instant::now();
        if !self.slot_gate.gate.draft_now() {
            return Ok(false);
        }
        let Some(cap) = self.mtp.as_ref().map(|m| m.seq_len()) else {
            return Ok(false);
        };
        // From the 9th row on the matmuls use other kernels, slower for few rows and with other rounding.
        let mut left = self.exec.max_verify_drafts().min(8usize.saturating_sub(need.len()));
        if left == 0 {
            return Ok(false);
        }
        let mut drafts: Vec<Option<u32>> = vec![None; need.len()];
        let first = if need.len() > left { self.slot_gate.steps / 32 } else { 0 };
        for turn in 0..need.len() {
            let at = (first + turn) % need.len();
            let (d, s) = (&mut drafts[at], &mut slots[need[at]]);
            let (Some(id), true) = (s.rec_slot, s.cache_keys.is_empty()) else {
                continue;
            };
            if left == 0 {
                break;
            }
            if s.mtp_seq.is_none() {
                // A slot from the single-request path brings its drafter's rows along.
                let n = s.solo_mtp_pos.take().filter(|&n| n + 1 < cap).unwrap_or(0);
                let open = self.mtp.as_mut().is_some_and(|m| m.open_seq(id, n));
                s.mtp_seq = Some(open);
                s.mtp_pos = n;
            }
            let pos = s.tokens.len() - 1;
            let room = s.gen_tokens.len() + 1 < s.max_tokens && s.tokens.len() + 1 < self.max_ctx;
            if s.mtp_seq != Some(true) || s.mtp_h.is_empty() || !room {
                continue;
            }
            if s.pages.len() <= (pos + 1) / PAGE_TOKENS {
                match self.pager.alloc_page() {
                    Some(p) => s.pages.push(p),
                    None => continue,
                }
            }
            if s.mtp_pos + 2 >= cap {
                s.mtp_pos = 0;
            }
            let (h, tok) = (std::mem::take(&mut s.mtp_h), s.tokens[pos]);
            self.swap_drafter(id);
            *d = self.dr_draft(&h, tok, s.mtp_pos);
            self.swap_drafter(id);
            left -= d.is_some() as usize;
        }
        let mut rows = Vec::with_capacity(2 * need.len());
        for (d, &idx) in drafts.iter().zip(need) {
            let s = &slots[idx];
            let row = SlotStep {
                token: s.tokens[s.tokens.len() - 1],
                pos: s.tokens.len() - 1,
                page_table: &s.pages,
                rec_slot: s.rec_slot.unwrap_or(usize::MAX),
                rope_delta: s.rope_delta,
                swa_lease: s.swa_lease.unwrap_or(0),
            };
            rows.push(row);
            rows.extend(d.map(|token| SlotStep {
                token,
                pos: row.pos + 1,
                ..row
            }));
        }
        let Some(out) = self.exec.forward_multi_verify(&rows)? else {
            return Ok(false);
        };
        let (mut logits, mut hiddens) = (out.logits.into_iter(), out.hiddens.into_iter());
        let (mut back, mut drafted, mut n_tok) = (Vec::new(), 0, 0);
        for (d, &idx) in drafts.iter().zip(need) {
            let n = 1 + d.is_some() as usize;
            let ls: Vec<_> = logits.by_ref().take(n).collect();
            let hs: Vec<_> = hiddens.by_ref().take(n).collect();
            let s = &mut slots[idx];
            let before = s.tokens.len();
            match (d, s.rec_slot) {
                (Some(d), Some(id)) => {
                    self.swap_drafter(id);
                    let to = self.take_drafts(s, idx, &[*d], None, Some(ls), &hs, on_token);
                    self.swap_drafter(id);
                    back.extend(to.map(|k| (id, drafted + k)));
                    drafted += 1;
                }
                _ => {
                    for (l, h) in ls.into_iter().zip(hs) {
                        (s.logits, s.mtp_h) = (l, h);
                    }
                    s.eval_len = before;
                }
            }
            n_tok += 1 + s.tokens.len() - before;
        }
        self.exec.restore_slot_rows(&back)?;
        if drafted > 0 {
            self.slot_gate.steps += 1;
            self.slot_gate.gate.drafted_step(t0.elapsed().as_secs_f64(), n_tok);
        }
        Ok(true)
    }

    #[cfg(feature = "vulkan")]
    fn swap_drafter(&mut self, id: usize) {
        if let Some(m) = self.mtp.as_mut() {
            m.swap_seq(id);
        }
    }

    /// One decode step for a single slot through the working state (hybrid: slot state in/out).
    fn forward_one_slot(&mut self, s: &mut ActiveSlot) -> Result<(), EngineError> {
        // A chunked hybrid prompt in progress owns the working recurrent state: park it while this slot uses it.
        let parked = if self.hybrid_pending { self.exec.export_recurrent()? } else { None };
        if self.hybrid_pending && parked.is_none() {
            return Err(EngineError::Backend("cannot park the recurrent state of a pending prompt".into()));
        }
        let result = (|| {
            if let Some(id) = s.rec_slot {
                self.exec.slot_state_load(id)?;
            }
            let forward = self.forward_loaded_slot(s);
            let save = s.rec_slot.map(|id| self.exec.slot_state_save(id)).transpose();
            forward.and(save.map(|_| ()))
        })();
        let restored = parked.map(|state| self.exec.import_recurrent(&state)).transpose();
        result.and(restored.map(|_| ()))
    }

    fn forward_loaded_slot(&mut self, s: &mut ActiveSlot) -> Result<(), EngineError> {
        self.exec.set_rope_delta(s.rope_delta)?;
        if let Some(l) = s.swa_lease {
            self.exec.set_swa_lease(l);
        }
        self.exec.forward(
            *s.tokens.last().unwrap(),
            s.tokens.len() - 1,
            &s.pages,
            Out {
                logits: true,
                hidden: s.mtp_ok,
            },
        )?;
        s.logits.copy_from_slice(self.exec.logits());
        if s.mtp_ok {
            s.mtp_h.clear();
            s.mtp_h.extend_from_slice(self.exec.mtp_hidden());
        }
        s.eval_len = s.tokens.len();
        Ok(())
    }
}
