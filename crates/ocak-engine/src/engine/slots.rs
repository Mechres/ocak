//! Several requests at once: each one has a slot, and a step advances all of them.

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
    pub(super) json_g: Option<JsonGate>,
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
    /// Handed over from the single-request path of an executor that keeps whole sequences (Qwen4): the end of the slot
    /// parks it for that path's next turn, with this turn-start snapshot.
    pub(super) park_snap: Option<Option<(Vec<u32>, Vec<u8>)>>,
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
}

impl ActiveSlot {
    /// Stops drafting while the slot is stepped together with others. Its drafter caches stay: once it runs alone again,
    /// drafts go on from them, with the tokens in between missing from the drafter's context (they are only drafts).
    fn pause_drafter(&mut self) {
        self.mtp_paused |= self.mtp_ok;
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
        if !req.images.is_empty() && self.cfg.is_hybrid {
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
                    img.grid.0.max(img.grid.1) as i64 - img.main.len() as i64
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
        if let Some(path) = self.kv_cache_path.clone() {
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
        let matched = if has_images {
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
            if let Err(e) = self.prefill_with_images(&prep.tokens, &prep.spans, &req.images, &prep.pages, cache_n, false) {
                self.pager.release(&prep.pages);
                self.swa_end(swa_lease, None);
                let _ = self.exec.set_rope_delta(0);
                return Err(e);
            }
        } else if cache_n < prompt_len {
            let bounds = self.slot_bounds(&prep);
            let mut seg_start = cache_n;
            for &seg_end in &bounds {
                let is_last = seg_end == prompt_len;
                let mut r = if is_last && want_mtp {
                    // Collect the last 256 residual hidden rows for the slot's MTP drafter warm-up.
                    match self
                        .exec
                        .forward_batch_collect_hiddens_tail(&prep.tokens[seg_start..seg_end], seg_start, &prep.pages, 256)
                    {
                        Ok(rows) => {
                            let len = rows.len();
                            let keep = len.min(256);
                            mtp_rows = rows.into_iter().skip(len - keep).collect();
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

    /// Whether `begin_slot_chunked` can interleave this request's prompt evaluation with other slots' decode
    /// steps: text-only requests (image rope offsets are shared executor state) on models with multi-slot decode.
    /// A non-hybrid half-evaluated prompt lives only in its own KV pages. A hybrid one also owns the executor's
    /// working recurrent state (multi-slot decode uses the per-slot state buffers instead), so at most one may be
    /// pending at a time: see `chunked_prefill_exclusive`.
    /// Whether `req` has to run on the single-request path (`generate`): image requests on hybrid models, whose slot
    /// path is text-only.
    pub fn needs_solo(&self, req: &GenRequest) -> bool {
        self.cfg.is_hybrid && !req.images.is_empty()
    }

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
            if slot_turn_snap(&self.cfg.arch) && end_snap_arch(&self.cfg.arch) && !has_images && park_max() > 0 {
                r = self
                    .exec
                    .export_linear_state()
                    .map(|b| turn_snap = b.map(|b| (tokens[..prompt_len].to_vec(), b)));
            }
            if let Err(e) = r.and_then(|()| self.exec.slot_state_save(id)) {
                self.pager.release(&pages);
                self.release_rec_slot(id);
                self.swa_end(swa_lease, None);
                return Err(e);
            }
        }
        let prefill_eval_n = prompt_len - cache_n;
        if has_images {
            self.cache_prompt(&cache_keys, &pages);
        } else if !self.cfg.is_hybrid || self.rec_ok {
            self.cache_prompt(&tokens, &pages);
        }

        let mut sampler = Sampler::new(req.sampler.clone());
        for &t in &tokens {
            sampler.accept(t);
        }
        let in_think = self.prompt_in_think(&tokens);
        let json_g = req
            .json_mode
            .then(|| JsonGate::new(in_think, self.tokenizer.token_id("</think>"), req.json_schema.as_deref()));
        let think_gov = req.thinking.as_ref().and_then(|tc| {
            let open = self.tokenizer.token_id("<think>")?;
            let close = self.tokenizer.token_id("</think>")?;
            Some(ThinkingGovernor::new(open, close, tc.max_tokens).starting_in_thinking(in_think))
        });
        Ok(ActiveSlot {
            max_tokens: req.max_tokens,
            stopf: StopFilter::new(&req.stop),
            tokens,
            eval_len: prompt_len,
            pages,
            pager_epoch: self.pager_epoch,
            logits: self.exec.logits().to_vec(),
            sampler,
            detok: IncrementalDetokenizer::new(),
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
            let next_tok = if let Some(ft) = s.forced_tok.take() {
                ft
            } else if let Some(forced) = s.think_gov.as_mut().and_then(|g| g.forced_next()) {
                forced
            } else {
                if let Some(jg) = &s.json_g {
                    jg.mask_logits(&self.tokenizer, &mut s.logits);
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
            let piece = s.detok.push(bytes);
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
            need_fwd.push(i);
        }

        invalidate_interleaved(slots, &need_fwd, self.hybrid_pending);
        if need_fwd.len() >= 2 {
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
        if let Some(id) = slot.rec_slot.take() {
            // Error cleanup can close unfinished slots with partially updated recurrent state.
            let solo = slot.park_snap.take();
            let park = if solo.is_some() {
                park_max() > 0
            } else {
                self.slot_parking_enabled()
            };
            if slot.pager_epoch == self.pager_epoch && slot.done && park {
                if let Err(e) = self.park_slot_state(id, &slot.tokens, slot.eval_len, solo) {
                    eprintln!("ocak: could not park slot sequence for prefix reuse: {e}");
                }
            }
            self.release_rec_slot(id);
        }
        // Keep the ring lease for adoption by a continuation (not for image prompts or after a cache clear).
        let keep = (slot.cache_keys.is_empty() && slot.pager_epoch == self.pager_epoch)
            .then(|| slot.tokens[..slot.eval_len.min(slot.tokens.len())].to_vec());
        match (slot.swa_lease.take(), keep, &mut self.swa) {
            (Some(l), Some(t), Some((_, leases))) => leases.retain_written(l, t, slot.swa_written),
            (l, _, _) => self.swa_end(l, None),
        }
        if slot.pager_epoch == self.pager_epoch {
            let upto = slot.eval_len.min(slot.tokens.len());
            if !slot.cache_keys.is_empty() {
                if upto > slot.prompt_len {
                    let mut keys = slot.cache_keys.clone();
                    keys.extend_from_slice(&slot.tokens[slot.prompt_len..upto]);
                    self.pager.insert_prefix(&keys, &slot.pages);
                }
            } else if !self.cfg.is_hybrid {
                self.pager.insert_prefix(&slot.tokens[..upto], &slot.pages);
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
        self.exec.slot_state_free(id);
        self.rec_slot_free.push(id);
    }

    /// Only Qwen4 text slots with unconstrained output can use the native drafter.
    pub(super) fn slot_mtp_ok(&self, req: &GenRequest) -> bool {
        self.native_mtp
            && self.verify_cap >= 1
            && self.cfg.arch == "qwen4exp"
            && req.images.is_empty()
            && slot_mtp_enabled()
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
    }

    /// One multi-slot decode step with native MTP (Qwen4): the slot drafts 1..3 tokens through the shared MTP
    /// head (its own per-slot drafter KV/indexer caches and hidden state), verifies them in one batched pass on
    /// the slot's own recurrent state, accepts the greedy/sampled prefix and rolls the recurrent state back.
    /// On any non-eligible step (grammar, thinking, logprobs) it falls back to a plain single-token step.
    fn step_slot_mtp<F>(&mut self, s: &mut ActiveSlot, i: usize, on_token: &mut F) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32, &str) -> bool,
    {
        let Some(id) = s.rec_slot else {
            return self.forward_one_slot(s);
        };
        let pos = s.tokens.len() - 1;
        let mtp_ready = s.mtp_ok && s.lp_k.is_none() && s.json_g.is_none() && s.think_gov.is_none();
        if !mtp_ready || s.mtp_h.is_empty() {
            return self.forward_one_slot(s);
        }
        let want_nd = self.verify_cap.min(3);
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
                let greedy = {
                    let p = s.sampler.params();
                    p.temperature <= 0.0 && (p.repeat_penalty - 1.0).abs() < 1e-6 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0
                };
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
                    let nd = drafts.len();
                    s.mtp_drafted += nd;
                    let mut chosen = if greedy {
                        vrows.as_ref().unwrap()[0]
                    } else {
                        s.sampler.sample(&mut lsrows.as_mut().unwrap()[0])
                    };
                    let mut acc = 0usize;
                    let mut next_pos = p0 + 1;
                    let mut early = false;
                    while acc < nd && chosen == drafts[acc] {
                        let dt = drafts[acc];
                        if self.tokenizer.is_eog(dt) {
                            self.exec.restore_recurrent_to(acc)?;
                            s.finish_eog(i, on_token);
                            s.eval_len = s.tokens.len();
                            early = true;
                            break;
                        }
                        s.mtp_accepted += 1;
                        s.sampler.accept(dt);
                        let b2 = self.tokenizer.token_bytes_ref(dt);
                        let p2 = s.detok.push(b2);
                        s.gen_tokens.push(dt);
                        s.tokens.push(dt);
                        let (emit, stopped) = s.stopf.push(&p2);
                        s.full_text.push_str(&emit);
                        if stopped {
                            let _ = on_token(i, dt, &emit);
                            s.finish = FinishReason::Stop;
                            s.done = true;
                            if acc + 1 < nd {
                                self.exec.restore_recurrent_to(acc + 1)?;
                            }
                            s.eval_len = s.tokens.len();
                            early = true;
                            break;
                        }
                        if !on_token(i, dt, &emit) {
                            s.finish = FinishReason::Cancelled;
                            s.done = true;
                            if acc + 1 < nd {
                                self.exec.restore_recurrent_to(acc + 1)?;
                            }
                            s.eval_len = s.tokens.len();
                            early = true;
                            break;
                        }
                        if s.gen_tokens.len() >= s.max_tokens || s.tokens.len() >= self.max_ctx {
                            s.done = true;
                            if acc + 1 < nd {
                                self.exec.restore_recurrent_to(acc + 1)?;
                            }
                            s.eval_len = s.tokens.len();
                            let tail = s.drain_tail();
                            if !tail.is_empty() {
                                let _ = on_token(i, 0, &tail);
                            }
                            early = true;
                            break;
                        }
                        if self.dr_warm(&hs[acc], dt, next_pos) {
                            next_pos += 1;
                        }
                        acc += 1;
                        if acc < nd {
                            chosen = if greedy {
                                vrows.as_ref().unwrap()[acc]
                            } else {
                                s.sampler.sample(&mut lsrows.as_mut().unwrap()[acc])
                            };
                        }
                    }
                    if !early {
                        s.mtp_ema = 0.8 * s.mtp_ema + 0.2 * (acc as f32 / nd as f32);
                        if acc < nd {
                            self.exec.restore_recurrent_to(acc)?;
                            s.forced_tok = Some(chosen);
                            s.eval_len = s.tokens.len();
                            s.mtp_h = hs[acc].clone();
                            s.mtp_pos = next_pos;
                        } else {
                            if greedy {
                                s.forced_tok = Some(vrows.as_ref().unwrap()[nd]);
                                s.mtp_h = hs[nd].clone();
                            } else {
                                s.logits.copy_from_slice(&lsrows.as_ref().unwrap()[nd]);
                                s.mtp_h = hs[nd].clone();
                                s.forced_tok = None;
                            }
                            s.eval_len = s.tokens.len();
                            s.mtp_pos = next_pos;
                        }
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
        let save = self.exec.slot_state_save(id);
        outcome.and(save)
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
