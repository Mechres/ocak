//! One request at a time: prompt evaluation and the decode loop with drafts.

use super::*;

/// A single-request generation between two tokens: what `decode_solo` starts from, after a prompt or from a slot.
pub(super) struct SoloState {
    pub(super) tokens: Vec<u32>,
    pub(super) eval_len: usize,
    pub(super) pages: Vec<u32>,
    has_images: bool,
    cache_keys: Vec<u32>,
    pub(super) prompt_len: usize,
    pub(super) cache_n: usize,
    pub(super) prefill_eval_n: usize,
    pub(super) prompt_ms: f64,
    pub(super) t_dec: Instant,
    pub(super) sampler: Sampler,
    pub(super) detok: IncrementalDetokenizer,
    json_g: Option<Gate>,
    think_gov: Option<ThinkingGovernor>,
    pub(super) stopf: StopFilter,
    pub(super) gen_tokens: Vec<u32>,
    pub(super) full_text: String,
    logits: Vec<f32>,
    lp_out: Vec<TokenLogprob>,
    forced_tok: Option<u32>,
    use_mtp: bool,
    mtp_pos: usize,
    /// `None`: no hidden row to draft from yet, the first step runs without a draft.
    hidden: Option<Vec<f32>>,
    mtp_drafted: usize,
    mtp_accepted: usize,
    use_dflash: bool,
    /// Turn-start or end-of-prompt snapshot for the next turn.
    pending_snap: Option<(Vec<u32>, Vec<u8>)>,
}

/// Free VRAM (bytes) left for the KV cache after loading `weight_bytes` of weights, from the
/// amdgpu sysfs counters. Keeps a margin for activations, staging, scratch and other apps.
/// Returns None when no AMD GPU telemetry is available (no clamping is applied then).
/// MTP drafter from another GGUF (`OCAK_MTP_FROM`): same architecture, width, layer count and
/// vocabulary as the loaded model, with a NextN layer.
/// Log-softmax data for `tok` and the `k` most likely tokens of `raw` logits.
pub(super) fn token_logprob(tokenizer: &Tokenizer, raw: &[f32], tok: u32, k: usize) -> TokenLogprob {
    let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = raw.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    let lp = |i: usize| (raw[i] as f64 - lse) as f32;
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    if k > 0 {
        for (i, &x) in raw.iter().enumerate() {
            if top.len() == k && x <= top[k - 1].1 {
                continue;
            }
            let pos = top.iter().position(|&(_, v)| x > v).unwrap_or(top.len());
            top.insert(pos, (i, x));
            top.truncate(k);
        }
    }
    TokenLogprob {
        token: tok,
        bytes: tokenizer.token_bytes(tok),
        logprob: raw.get(tok as usize).map_or(f32::NEG_INFINITY, |_| lp(tok as usize)),
        top: top
            .into_iter()
            .map(|(i, _)| (i as u32, tokenizer.token_bytes(i as u32), lp(i)))
            .collect(),
    }
}

/// For a drafted position: the token that must come next because the reasoning limit is reached. Without one, `logits`
/// keep only what the JSON grammar allows. Plain greedy has no `logits` here, and nothing to constrain.
pub(super) fn constrain(
    tok: &Tokenizer,
    gov: &mut Option<ThinkingGovernor>,
    json: &mut Option<Gate>,
    logits: Option<&mut Vec<f32>>,
    sampler: &Sampler,
) -> Option<u32> {
    let forced = gov.as_mut().and_then(|g| g.forced_next());
    if let (None, Some(jg), Some(l)) = (forced, json, logits) {
        jg.mask_logits(tok, l, sampler.params());
    }
    forced
}

/// Tokens per DFlash draft on a model that runs on the GPU alone. A verify of up to 8 rows reads each weight once and costs
/// about two plain steps, one of 16 rows six (Muse Glimmer 30B IQ3_XXS: 31, 65 and 190 ms), so short drafts win over the
/// drafter's full block of 15. With a part on the CPU (96 and 290 ms on Q4_K) the full block is better.
pub(super) const SHORT_DFLASH_DRAFTS: usize = 7;

/// From this many matching tokens on, prompt lookup drafts instead of the DFlash drafter.
const COPY_MATCH: usize = 5;

/// The same next to an MTP head in host memory, whose own drafts are good too.
const MTP_COPY_MATCH: usize = 8;

/// Rows of a copied passage kept for the MTP head's context.
const MTP_DUE_ROWS: usize = 256;

/// Default drafted tokens per prompt-lookup step (and starting length for adaptive lookup).
pub(super) const LOOKUP_MAX_DRAFTS: usize = 3;
/// Peak drafted tokens per adaptive prompt-lookup step on pure-attention Vulkan models
/// (`1 + 7 = 8` fits in a single `qmv_q8` / `qmvm` `MAXB = 8` pass with 0 recurrent snapshot VRAM).
pub(super) const LOOKUP_MAX_DRAFTS_ADAPTIVE: usize = 7;

/// Most positions a speculative verify writes past the tokens it keeps (1 + up to 15 drafts, with DFlash).
pub(super) const MAX_VERIFY_SPAN: usize = 16;

impl NativeEngine {
    /// Generates completion tokens with Radix KV prefix reuse and calls `on_chunk` for each decoded UTF-8 piece.
    /// Returning `false` from `on_chunk` cancels generation cleanly.
    pub(super) fn live_stats_enabled() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("OCAK_LIVE_STATS").map_or(true, |v| v != "0"))
    }

    pub fn generate<F>(&mut self, req: &GenRequest, mut on_chunk: F) -> Result<GenResult, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.generate_to_end(req, |t, p, _| on_chunk(t, p))
    }

    fn generate_to_end<F>(&mut self, req: &GenRequest, on_chunk: F) -> Result<GenResult, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        // Slots opened earlier may have left a RoPE offset behind.
        let _ = self.exec.set_rope_delta(0);
        let res = self.generate_impl(req, None, on_chunk, None).map(|g| self.finished(g));
        if !req.images.is_empty() {
            // The RoPE position offset of an image request must not leak into the next request.
            let _ = self.exec.set_rope_delta(0);
        }
        res
    }

    /// `generate` that moves to a slot as soon as `yield_now` returns true (asked between tokens), so that a request
    /// arriving during a long answer does not wait for its end. Nothing is evaluated again and the output does not
    /// change. Only for models where `can_hand_over` is true; others, and requests with images
    /// where slots do not take them (`needs_solo`), run to the end.
    /// `on_chunk` also gets the log-probabilities recorded so far. While a long prompt is read it may be called with an empty
    /// piece, between two chunks: returning `false` ends the request there, and the part read so far stays reusable.
    pub fn generate_yielding<F>(&mut self, req: &GenRequest, on_chunk: F, yield_now: &dyn Fn() -> bool) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        if !self.can_hand_over() || req.hiddens.is_some() || (!req.images.is_empty() && !self.linear_image_reuse()) {
            return self.generate_to_end(req, on_chunk).map(Generated::Done);
        }
        // Slots opened earlier may have left a RoPE offset behind.
        let _ = self.exec.set_rope_delta(0);
        self.generate_impl(req, None, on_chunk, Some(yield_now))
    }

    /// Whether a running single-request generation can continue in a slot. A hybrid model's recurrent state moves along
    /// (Qwen4: with its drafter's caches); without device memory for a second one the run goes on to its end.
    pub fn can_hand_over(&self) -> bool {
        self.supports_multi_slot()
    }

    /// Whether a lone request may start on the single-request path right after requests overlapped: it can move to a slot
    /// again, and finds its earlier turns there. Not with `OCAK_QWEN4_SLOT_PREFIX=1`, which keeps them for slots.
    pub fn solo_after_overlap(&self) -> bool {
        self.can_hand_over() && !(self.cfg.arch == "qwen4exp" && slot_prefix_enabled())
    }

    /// Whether the single-request path drafts with the model's MTP head.
    fn solo_mtp_ok(&self) -> bool {
        self.has_mtp()
            // Sampled decoding is lossless too: the next token is sampled from the target model's
            // own logits and the draft is accepted only if it equals that sample.
            && std::env::var("OCAK_DISABLE_MTP").is_err()
    }

    /// Whether a slot that runs alone again is better off on the single-request path: where drafts (an MTP head of its
    /// own file, a draft model, prompt lookup) exist only there. Qwen4 slots draft themselves; DFlash needs every row.
    pub fn can_resume_solo(&self, slot: &ActiveSlot, req: &GenRequest) -> bool {
        self.slots_only_when_concurrent(req)
            && self.can_hand_over()
            && !self.native_mtp
            && !self.hybrid_pending
            && (self.cfg.is_hybrid || !self.has_dflash())
            && (self.solo_mtp_ok() || self.draft.is_some() || self.prompt_lookup || self.exec.self_drafts() > 0)
            && self.verify_cap > 0
            && !slot.done
            && slot.pager_epoch == self.pager_epoch
            && slot.cache_keys.is_empty()
            && req.images.is_empty()
    }

    /// The way back from `generate_yielding`: continues a slot, opened for `req`, on the single-request path.
    pub fn resume_solo<F>(
        &mut self,
        mut slot: ActiveSlot,
        req: &GenRequest,
        on_chunk: F,
        yield_now: &dyn Fn() -> bool,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        let _ = self.exec.set_rope_delta(0);
        if let Some(id) = slot.rec_slot.take() {
            #[cfg(feature = "vulkan")]
            if let Some(m) = self.mtp.as_mut().filter(|_| slot.mtp_seq == Some(true)) {
                m.close_seq(id, Some(slot.mtp_pos));
                slot.solo_mtp_pos = Some(slot.mtp_pos);
            }
            self.linear_snaps.clear();
            let r = self.exec.slot_state_load(id);
            self.release_rec_slot(id);
            if let Err(e) = r {
                self.pager.release(&slot.pages);
                self.swa_end(slot.swa_lease.take(), None);
                return Err(e);
            }
        }
        if let Some(l) = slot.swa_lease.take() {
            self.swa_solo = Some(l);
            self.exec.set_swa_lease(l);
        }
        let use_mtp = self.solo_mtp_ok();
        // The drafter still holds the rows from before the hand-over; the tokens since then are missing in its context.
        let mtp_pos = slot.solo_mtp_pos.unwrap_or_else(|| {
            if let Some(m) = &mut self.mtp {
                m.reset();
            }
            0
        });
        let st = SoloState {
            tokens: slot.tokens,
            eval_len: slot.eval_len,
            pages: slot.pages,
            has_images: false,
            cache_keys: Vec::new(),
            prompt_len: slot.prompt_len,
            cache_n: slot.cache_n,
            prefill_eval_n: slot.prefill_eval_n,
            prompt_ms: slot.prompt_ms,
            t_dec: slot.t_dec,
            sampler: slot.sampler,
            detok: slot.detok,
            json_g: slot.json_g,
            think_gov: slot.think_gov,
            stopf: slot.stopf,
            gen_tokens: slot.gen_tokens,
            full_text: slot.full_text,
            logits: slot.logits,
            lp_out: slot.logprobs,
            forced_tok: slot.forced_tok,
            use_mtp,
            mtp_pos,
            hidden: None,
            mtp_drafted: slot.mtp_drafted,
            mtp_accepted: slot.mtp_accepted,
            use_dflash: false,
            pending_snap: slot.park_snap.take().flatten(),
        };
        let r = self.decode_solo(req, st, on_chunk, Some(yield_now));
        self.end_solo_lease();
        r
    }

    /// A lease still held after a run belongs to one that did not finish normally: free it.
    fn end_solo_lease(&mut self) {
        if let Some(l) = self.swa_solo.take() {
            self.swa_end(Some(l), None);
        }
    }

    pub(super) fn finished(&mut self, g: Generated) -> GenResult {
        match g {
            Generated::Done(r) => r,
            Generated::Slot(s) => self.close_slot(*s),
        }
    }

    /// Refuses a prompt with a token the model has no embedding for: a tuned model whose tokenizer gained tokens without
    /// the embedding table being resized. Only prompts that use such a token are affected.
    /// A model that reads its prompt both ways has not learned to write.
    pub(super) fn check_writes(&self) -> Result<(), EngineError> {
        if self.cfg.both_ways == BothWays::No {
            return Ok(());
        }
        Err(EngineError::Unsupported(
            "this model only makes decisions; use /v1/systemone".into(),
        ))
    }

    pub(super) fn check_tokens(&self, tokens: &[u32]) -> Result<(), EngineError> {
        match tokens.iter().find(|&&t| t as usize >= self.cfg.n_vocab) {
            Some(&t) => Err(EngineError::Unsupported(format!(
                "the prompt uses token {t} ({:?}), but the model has embeddings for {} tokens only",
                self.tokenizer.token_text(t).unwrap_or("?"),
                self.cfg.n_vocab
            ))),
            None => Ok(()),
        }
    }

    /// `prompt_tokens`: a pre-tokenized prompt used instead of `req.prompt` (no BOS is added).
    pub(super) fn generate_impl<F>(
        &mut self,
        req: &GenRequest,
        prompt_tokens: Option<&[u32]>,
        on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        let r = self.generate_impl_inner(req, prompt_tokens, on_chunk, yield_now);
        self.end_solo_lease();
        r
    }

    fn generate_impl_inner<F>(
        &mut self,
        req: &GenRequest,
        prompt_tokens: Option<&[u32]>,
        mut on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        let mut tokens = match prompt_tokens {
            Some(t) => t.to_vec(),
            None => self.tokenizer.encode(&req.prompt, true, req.parse_special),
        };
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_writes()?;
        self.check_tokens(&tokens)?;
        if self.cfg.canvas.is_some() {
            Self::check_canvas_request(req)?;
        }
        // Each image marker later expands to its patch tokens, so trim against the context left after them (the
        // markers of dropped turns are not kept, but the expansion check below rejects a prompt that lost one).
        let image_extra: usize = req.images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
        let trim_ctx = self.max_ctx.saturating_sub(image_extra).max(1);
        // A canvas needs its whole length, however few tokens are wanted.
        let reserve = trim_reserve(req.max_tokens, self.max_ctx).max(self.cfg.canvas.as_ref().map_or(0, |c| c.len));
        let (mut tokens, dropped) = self.fit_prompt_tokens_smart(&tokens, reserve, trim_ctx);
        if dropped > 0 {
            eprintln!(
                "ocak: prompt trimmed from {} to {} tokens (max_ctx {})",
                dropped + tokens.len(),
                tokens.len(),
                trim_ctx
            );
        }
        let spans = if req.images.is_empty() {
            Vec::new()
        } else {
            self.expand_image_tokens(&mut tokens, &req.images)?
        };
        let has_images = !spans.is_empty();
        // Radix-cache keys: the pad tokens of an image are replaced by ids derived from the image content (above
        // the vocabulary), so two prompts share KV pages only when their pictures are the same.
        let cache_keys: Vec<u32> = if has_images {
            self.image_cache_keys(&tokens, &spans, &req.images)
        } else {
            Vec::new()
        };
        // An image prompt of a hybrid or sliding-window model (Inkling aside) does not look at the file.
        let from_disk = !has_images || !(self.cfg.is_hybrid || self.swa.is_some()) || self.linear_image_reuse();
        if let Some(path) = self.kv_cache_path.clone().filter(|_| from_disk) {
            let keys = if has_images { &cache_keys } else { &tokens };
            match self.load_kv_cache(&path, keys) {
                Ok(n) if n > 0 => eprintln!("ocak: restored {n} cached KV pages from {}", path.display()),
                Ok(_) => {}
                Err(e) => eprintln!("ocak: could not restore KV cache: {e}"),
            }
        }

        // Prefix match via RadixPager: never match the very last token so we always get fresh logits for it.
        // Hybrid models can only resume at a page boundary where a recurrent-state snapshot exists.
        let image_reuse = has_images && self.linear_image_reuse();
        // Qwen4 resumes before or after any image, a new one included, but not inside one.
        let resumes = image_reuse || (has_images && self.resumes_with_images(&cache_keys, &spans, &req.images));
        let (cache_n, mut pages) = if resumes {
            self.match_prefix_for_prompt(&cache_keys)?
        } else if has_images && self.cfg.is_hybrid {
            // Hybrid executors keep one sequence's state, and this prompt does not continue it: start from scratch (the
            // live one is parked first where the executor can).
            if !self.rec_ok {
                self.park_live()?;
                self.linear_snaps.clear();
            }
            (0, Vec::new())
        } else if has_images {
            let pm = self.pager.match_prefix(&cache_keys[..cache_keys.len().saturating_sub(1)]);
            (pm.matched_tokens, pm.pages)
        } else {
            self.match_prefix_for_prompt(&tokens)?
        };
        let (swa_lease, cache_n) = self.swa_begin(&tokens, has_images, cache_n, &mut pages)?;
        if let Some(l) = swa_lease {
            self.swa_solo = Some(l);
            self.exec.set_swa_lease(l);
        }

        // Qwen4 on Vulkan sizes its caches to the context in use: grow for this prompt, or shrink back after a long one.
        if let Err(e) = self.exec.reserve_context(tokens.len() + req.max_tokens.min(256), cache_n == 0) {
            self.pager.release(&pages);
            return Err(e);
        }

        let use_mtp = self.solo_mtp_ok() && req.hiddens.is_none();
        if let Some(m) = &mut self.mtp {
            m.reset();
        }
        let _ = self.exec.take_layer_taps();
        let t_prefill = Instant::now();
        let prompt_len = tokens.len();
        if prompt_len > 0 {
            if let Err(e) = ensure_page(&mut self.pager, &mut pages, prompt_len - 1) {
                self.pager.release(&pages);
                return Err(e);
            }
        }
        let mut mid_snap: Option<(Vec<u32>, Vec<u8>)> = None;
        if has_images && self.cfg.is_hybrid && !resumes {
            // A hybrid executor holds one sequence's state: an image prompt that does not resume starts from scratch,
            // and whatever state the cached prefix described is gone afterwards.
            if let Err(e) = self.exec.reset_recurrent() {
                self.pager.release(&pages);
                return Err(e);
            }
            self.linear_cached.clear();
            self.linear_snap = None;
        }
        let mut mtp_pos = 0usize;
        if has_images {
            // The drafter is warmed from the text after the last image (the image rows have no token ids to pair
            // with), so a question about the picture, the usual shape of such a prompt, still drafts from context.
            let after = cache_n.max(images_end(&spans, &req.images));
            let turn = self.linear_snap_point(&tokens, after, !self.image_tail_reuse());
            // A full read keeps its batches, and so its rounding: its snapshot is taken between two of them, before the turn.
            let (snap_at, keep_at) = if cache_n > 0 { (turn, None) } else { (None, turn) };
            self.exec.keep_linear_state(keep_at);
            let done = self.prefill_with_images(&tokens, &spans, &req.images, &pages, cache_n, use_mtp, snap_at);
            let kept = self.exec.keep_linear_state(None);
            match done {
                Ok(done) => {
                    mid_snap = snap_at.zip(done.snap).or(kept).map(|(k, b)| (cache_keys[..k].to_vec(), b));
                    let whole = |(start, rows): &(usize, Vec<Vec<f32>>)| rows.len() == prompt_len - start && rows.len() >= 2;
                    if let Some((seg_start, rows)) = done.tail.filter(whole) {
                        let win_start = prompt_len.saturating_sub(256).max(seg_start);
                        let tail_rows = &rows[win_start - seg_start..];
                        let n_rows = prompt_len - 1 - win_start;
                        mtp_pos += self.warm_mtp(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos);
                    }
                }
                Err(e) => {
                    self.pager.release(&pages);
                    return Err(e);
                }
            }
        } else if cache_n < prompt_len {
            let snap_points = self.plan_snap_points(&tokens, cache_n);
            // Warm the drafter on the evaluated suffix only: a prefix-cache hit has no hidden rows for the
            // cached part, but the drafter's window is the last 256 tokens anyway.
            let collect_mtp = use_mtp && prompt_len >= 2 && prompt_len - cache_n >= 2;
            let win_start = prompt_len.saturating_sub(256).max(cache_n);
            let mut tail_rows: Vec<Vec<f32>> = Vec::new();
            let mut rows_ok = collect_mtp;
            let mut seg_start = cache_n;
            let mut bounds = snap_points.clone();
            // Linear-state models without recurrent snapshots (Qwen4) keep one state per request, taken just before
            // the final assistant turn: the next chat turn re-renders that turn, but not the text before it.
            let linear_snap_at = self.linear_snap_point(&tokens, cache_n, has_images);
            if let Some(k) = linear_snap_at {
                bounds.push(k);
                bounds.sort_unstable();
                bounds.dedup();
            }
            bounds.push(prompt_len);
            let snap_plan = self.linear_snaps_plan(&tokens, cache_n);
            self.exec.plan_linear_snaps(snap_plan);
            // Only the server's callback takes empty pieces, and only a linear state can end anywhere in the prompt.
            let may_stop = yield_now.is_some() && self.cfg.is_hybrid && !self.rec_ok && self.linear_reuse();
            let mut stop = || may_stop && !on_chunk(0, "", &[]);
            let mut read = prompt_len;
            for &seg_end in &bounds {
                let is_last = seg_end == prompt_len;
                let seg = &tokens[seg_start..seg_end];
                let res: Result<usize, EngineError> = if collect_mtp && seg_end > win_start {
                    let out = Out {
                        logits: true,
                        hidden: true,
                    };
                    match self.exec.forward_batch_until(seg, seg_start, &pages, out, Some(256), &mut stop) {
                        Ok((n, h)) => {
                            if h.len() == seg.len() {
                                let skip = win_start.saturating_sub(seg_start);
                                tail_rows.extend(h.into_iter().skip(skip));
                            } else {
                                rows_ok = false;
                            }
                            Ok(n)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let out = if is_last {
                        Out {
                            logits: true,
                            hidden: use_mtp,
                        }
                    } else {
                        Out {
                            logits: false,
                            hidden: false,
                        }
                    };
                    // One token goes through the decode step, which records the drafter's rows only when asked to.
                    #[cfg(feature = "vulkan")]
                    self.exec.set_tap_steps(self.dflash.is_some());
                    let r = self.exec.forward_batch_until(seg, seg_start, &pages, out, None, &mut stop);
                    self.exec.set_tap_steps(false);
                    r.map(|(n, _)| n)
                };
                let n = match res {
                    Ok(n) => n,
                    Err(e) => {
                        self.exec.take_linear_snaps();
                        self.pager.release(&pages);
                        return Err(e);
                    }
                };
                if n < seg.len() {
                    read = seg_start + n;
                    break;
                }
                if !is_last {
                    // Recurrent snapshots are keyed by page; the Qwen4 linear-state point need not be page-aligned.
                    if snap_points.contains(&seg_end) {
                        self.store_snapshot(&tokens, seg_end);
                    }
                    if linear_snap_at == Some(seg_end) {
                        match self.exec.export_linear_state() {
                            Ok(b) => mid_snap = b.map(|b| (tokens[..seg_end].to_vec(), b)),
                            Err(e) => {
                                self.exec.take_linear_snaps();
                                self.pager.release(&pages);
                                return Err(e);
                            }
                        }
                    }
                }
                seg_start = seg_end;
            }
            for (at, pinned, state) in self.exec.take_linear_snaps() {
                self.linear_snaps.add(&tokens, at, pinned, state);
            }
            if read < prompt_len {
                // Cancelled on the way: the executor holds exactly the part that was read, which becomes the live sequence.
                eprintln!("ocak: request cancelled after {read} of {prompt_len} prompt tokens");
                self.pager.release(&pages);
                tokens.truncate(read);
                let keep = self.linear_snap.take().filter(|(st, _)| tokens.starts_with(st));
                self.linear_snap = mid_snap.or(keep);
                self.linear_cached = tokens;
                return Ok(Generated::Done(GenResult {
                    text: String::new(),
                    tokens: Vec::new(),
                    logprobs: Vec::new(),
                    finish_reason: FinishReason::Cancelled,
                    stop_sequence: None,
                    timings: Timings {
                        prompt_n: read,
                        cache_n,
                        prompt_ms: t_prefill.elapsed().as_secs_f64() * 1000.0,
                        ..Timings::default()
                    },
                }));
            }
            if collect_mtp && rows_ok && tail_rows.len() == prompt_len - win_start {
                let n_rows = prompt_len - 1 - win_start;
                mtp_pos += self.warm_mtp(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos);
            }
        }
        let pending_snap = if (!has_images || image_reuse) && !self.rec_ok && end_snap_arch(&self.cfg.arch) && prompt_len > 1 {
            let keys = if has_images { &cache_keys } else { &tokens };
            match self.exec.export_linear_state() {
                Ok(b) => b.map(|b| (keys[..prompt_len].to_vec(), b)),
                Err(e) => {
                    self.pager.release(&pages);
                    return Err(e);
                }
            }
        } else {
            mid_snap
        };
        #[cfg(feature = "vulkan")]
        let use_dflash = if let Some(df) = self.dflash.as_mut() {
            let taps = self.exec.take_layer_taps();
            let feat_dim = df.target_layers().len() * self.cfg.n_embd;
            let n_tapped = taps.len().checked_div(feat_dim).unwrap_or(0);
            df.resume(&tokens[..cache_n]);
            if !has_images && self.verify_cap > 0 && n_tapped > 0 && req.hiddens.is_none() {
                let pos0 = prompt_len.saturating_sub(n_tapped);
                match df.inject(&taps, &tokens[..pos0], &tokens[pos0..pos0 + n_tapped]) {
                    Ok(()) => true,
                    Err(e) => {
                        eprintln!("ocak: dflash inject failed ({e}); disabling for this turn");
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(feature = "vulkan"))]
        let use_dflash = false;
        if let Some(kept) = &mut self.kept_logits {
            kept.extend_from_slice(self.exec.logits());
        }
        let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefill_eval_n = prompt_len - cache_n;
        if Self::live_stats_enabled() {
            let secs = prompt_ms / 1000.0;
            eprintln!(
                "[speed] prefill: {} tok in {:.2}s = {:.1} tok/s{}",
                prefill_eval_n,
                secs,
                if secs > 0.0 { prefill_eval_n as f64 / secs } else { 0.0 },
                if cache_n > 0 {
                    format!(" (cache {} tok)", cache_n)
                } else {
                    String::new()
                }
            );
        }

        // Register full prompt pages in Radix tree right away. Hybrid models without recurrent-state
        // snapshots never reuse a prefix, so registering would only pin pages until evicted.
        if has_images {
            if !self.cfg.is_hybrid {
                self.cache_prompt(&cache_keys, &pages);
            }
        } else if !self.cfg.is_hybrid || self.rec_ok {
            self.cache_prompt(&tokens, &pages);
        }

        let mut sampler = Sampler::new(req.sampler.clone());
        for &t in &tokens {
            sampler.accept(t);
        }
        let in_think = self.prompt_in_think(&tokens);
        let json_g = self.reply_gate(req, &tokens, in_think);
        let think_gov = req.thinking.as_ref().and_then(|tc| self.think_governor(tc, in_think));

        let hidden = if use_mtp { self.exec.mtp_hidden().to_vec() } else { Vec::new() };
        let st = SoloState {
            tokens,
            eval_len: prompt_len,
            pages,
            has_images,
            cache_keys,
            prompt_len,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            t_dec: Instant::now(),
            sampler,
            detok: IncrementalDetokenizer::marking(req.call_tokens),
            json_g,
            think_gov,
            stopf: StopFilter::new(&req.stop),
            gen_tokens: Vec::new(),
            full_text: String::new(),
            logits: self.exec.logits().to_vec(),
            lp_out: Vec::new(),
            forced_tok: None,
            use_mtp,
            mtp_pos,
            hidden: Some(hidden),
            mtp_drafted: 0,
            mtp_accepted: 0,
            use_dflash,
            pending_snap,
        };
        if self.cfg.canvas.is_some() {
            return self.decode_canvas(req, st, on_chunk).map(Generated::Done);
        }
        self.decode_solo(req, st, on_chunk, yield_now)
    }

    /// The decode loop of the single-request path, with the end of the generation.
    fn decode_solo<F>(
        &mut self,
        req: &GenRequest,
        st: SoloState,
        mut on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        let SoloState {
            mut tokens,
            mut eval_len,
            mut pages,
            has_images,
            cache_keys,
            prompt_len,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            t_dec,
            mut sampler,
            mut detok,
            mut json_g,
            mut think_gov,
            mut stopf,
            mut gen_tokens,
            mut full_text,
            logits: mut logits_buf,
            mut lp_out,
            mut forced_tok,
            use_mtp,
            mut mtp_pos,
            hidden,
            mut mtp_drafted,
            mut mtp_accepted,
            mut use_dflash,
            pending_snap,
        } = st;
        self.lookup.start_prompt(&self.tokenizer, &tokens);
        // Cleared once a step has given the hidden row that MTP drafts start from.
        let mut no_hidden = hidden.is_none();
        let mut hidden_buf = hidden.unwrap_or_default();
        self.exec.set_tap_steps(use_dflash);
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
            df.gate.new_turn();
        }
        let live_stats = Self::live_stats_enabled();
        let mut stat_t0 = Instant::now();
        let mut stat_n = 0usize;
        let mut stat_total = 0usize;
        let mut stat_drafted0 = mtp_drafted;
        let mut stat_accepted0 = mtp_accepted;
        let mut stat_lookup_d0 = 0usize;
        let mut stat_lookup_a0 = 0usize;
        let mut finish = FinishReason::Length;
        // Set when the recurrent state ran past the kept tokens and could not be rolled back (an early exit right
        // after a verify): the end state then must not be offered for in-place reuse.
        let mut linear_dirty = false;
        // Layer rows that a verify left past the kept tokens when the reply ended at one of its drafts.
        #[cfg(feature = "vulkan")]
        let mut unkept_rows = 0usize;
        let pure_greedy = req.sampler.is_plain_greedy() && json_g.is_none() && req.logprobs.is_none() && req.hiddens.is_none() && !use_mtp;
        let prof_mtp = std::env::var("OCAK_MTP_PROFILE").is_ok();
        let mtp_fill_gaps = std::env::var("OCAK_MTP_NOFILL").is_err();
        // Greedy MTP drafts per step (chained through the drafter's own hidden state).
        let (mut chain_ema, mut mtp_step) = (0.6f32, 0usize);
        // Outputs and tokens of a copied passage that the head has not seen yet.
        let mut mtp_due: Vec<(Vec<f32>, u32)> = Vec::new();
        let mtp_copies = use_mtp
            && self.prompt_lookup
            && match &self.mtp {
                Some(m) => m.is_moe(),
                None => self.exec.copies_beside_self_drafts(),
            };
        let n_drafts = if self.native_mtp || self.mtp.as_ref().is_some_and(|m| m.has_gpu()) {
            let max_d = if self.native_mtp { 4 } else { 3 };
            std::env::var("OCAK_MTP_DRAFTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, max_d)
                .min(self.verify_cap.max(1))
        } else {
            1
        };
        // MTP verification may use device-side argmax when sampling is plain greedy. Log-probabilities need the logits.
        let verify_greedy = req.sampler.is_plain_greedy() && json_g.is_none() && req.logprobs.is_none();
        let (mut ms_draft, mut ms_v2, mut ms_rej) = (0.0f64, 0.0f64, 0.0f64);
        // Prompt-lookup drafting for models without an MTP drafter: propose the tokens that
        // followed the most recent earlier occurrence of the current n-gram, verified by the same
        // batched pass as MTP drafts (lossless). Backs off while proposals keep being rejected.
        let use_draft = self.draft.is_some();
        let mut use_lookup = self.mtp.is_none()
            && !self.native_mtp
            && (self.prompt_lookup || use_draft || use_dflash || self.exec.self_drafts() > 0)
            && self.verify_cap > 0
            && req.hiddens.is_none();
        let mut use_self = self.exec.self_drafts() > 0 && req.hiddens.is_none();
        // Drafts also where plain steps are faster (to compare the two).
        let self_always = ["OCAK_SELF_DRAFT", "OCAK_ZAYA_DRAFT"]
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| v == "always"));
        let lookup_cap = self.draft_cap.min(self.verify_cap);
        let (mut lk_miss, mut lk_cool) = (0u32, 0u32);
        // Verify passes that return full logits cost more, which should not hold back drafts of other requests.
        let lg = usize::from(req.logprobs.is_some());
        self.lookup_gates[lg].new_turn();
        self.self_gate.new_turn();
        let mut lk_k = LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1);
        let (mut lk_total_drafted, mut lk_total_accepted) = (0usize, 0usize);

        // Set when the run moves to a slot, with the recurrent-state slot of a hybrid model.
        let mut handed_over: Option<Option<usize>> = None;
        let mut yield_now = yield_now;

        'gen: while gen_tokens.len() < req.max_tokens && tokens.len() < self.max_ctx {
            // Not before the first token: the request that waits would only delay it.
            if !gen_tokens.is_empty() && yield_now.is_some_and(|y| y()) {
                if !self.cfg.is_hybrid {
                    handed_over = Some(None);
                    break;
                }
                let moved = match self.acquire_rec_slot() {
                    Ok(Some(id)) => self
                        .exec
                        .slot_state_save(id)
                        .map(|()| Some(id))
                        .inspect_err(|_| self.release_rec_slot(id)),
                    other => other,
                };
                match moved {
                    Ok(Some(id)) => {
                        handed_over = Some(Some(id));
                        break;
                    }
                    // No memory for another sequence: the waiting request gets its turn after this one.
                    Ok(None) => yield_now = None,
                    Err(e) => {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                }
            }
            if !has_images {
                self.keep_prompt_ring(self.swa_solo, &tokens, prompt_len);
            }
            // Raw model logits for the log-probabilities, taken before grammar masks and sampling.
            let raw_logits = req.logprobs.map(|_| logits_buf.clone());
            // The reasoning limit goes first: a token that is waiting was chosen without looking at it.
            let next_tok = if let Some(forced) = think_gov.as_mut().and_then(|g| g.forced_next()) {
                forced_tok = None;
                forced
            } else if let Some(ft) = forced_tok.take() {
                ft
            } else {
                if let Some(jg) = &mut json_g {
                    jg.mask_logits(&self.tokenizer, &mut logits_buf, sampler.params());
                }
                sampler.sample(&mut logits_buf)
            };
            if next_tok == NO_TOKEN {
                self.pager.release(&pages);
                return Err(EngineError::Nan);
            }
            if let (Some(k), Some(raw)) = (req.logprobs, &raw_logits) {
                lp_out.push(token_logprob(&self.tokenizer, raw, next_tok, k));
            }

            if self.tokenizer.is_eog(next_tok) {
                finish = FinishReason::Stop;
                break;
            }
            sampler.accept(next_tok);
            if let Some(tg) = &mut think_gov {
                tg.observe(next_tok);
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            if let Some(jg) = &mut json_g {
                jg.observe(next_tok, bytes);
            }
            let piece = detok.push_token(next_tok, bytes);
            gen_tokens.push(next_tok);
            stat_n += 1;
            stat_total += 1;
            if live_stats && stat_n >= 32 {
                let el = stat_t0.elapsed().as_secs_f64();
                let dd = mtp_drafted.saturating_sub(stat_drafted0);
                let da = mtp_accepted.saturating_sub(stat_accepted0);
                stat_drafted0 = mtp_drafted;
                stat_accepted0 = mtp_accepted;
                let mut suf = String::new();
                if dd > 0 {
                    suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                }
                let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                stat_lookup_d0 = lk_total_drafted;
                stat_lookup_a0 = lk_total_accepted;
                if ld > 0 {
                    suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                }
                eprintln!(
                    "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                    stat_n as f64 / el,
                    stat_n,
                    stat_total,
                    suf
                );
                stat_t0 = Instant::now();
                stat_n = 0;
            }
            tokens.push(next_tok);
            self.lookup.push(next_tok);
            let (emit, stopped) = stopf.push(&piece);
            full_text.push_str(&emit);
            if stopped {
                let _ = on_chunk(next_tok, &emit, &lp_out);
                finish = FinishReason::Stop;
                break;
            }
            if !on_chunk(next_tok, &emit, &lp_out) {
                finish = FinishReason::Cancelled;
                break;
            }
            if gen_tokens.len() >= req.max_tokens {
                break;
            }
            if tokens.len() >= self.max_ctx {
                let shift_on = std::env::var("OCAK_CONTEXT_SHIFT").map(|v| v != "0").unwrap_or(true);
                // A server reply ends where a slot would end it, except with a drafter of its own.
                let as_slot = yield_now.is_some() && self.draft.is_none() && !self.has_dflash();
                if !shift_on || as_slot || self.cfg.is_hybrid || has_images || self.max_ctx < 64 {
                    break;
                }
                // Context shifting: keep the head (system prompt / BOS) plus the most recent ~3/4 of
                // the window, drop ~1/4 of the oldest middle tokens, reset KV pages, and re-prefill so
                // long chats and agent loops continue seamlessly instead of truncating at `max_ctx`.
                let keep_head = (self.max_ctx / 8).clamp(4, 256);
                let drop_n = (self.max_ctx / 4).max(16);
                let tail_start = (keep_head + drop_n).min(tokens.len().saturating_sub(1));
                let mut shifted = Vec::with_capacity(self.max_ctx);
                shifted.extend_from_slice(&tokens[..keep_head]);
                shifted.extend_from_slice(&tokens[tail_start..]);
                let dropped = tokens.len() - shifted.len();
                eprintln!(
                    "ocak: context shift at {} tokens (dropped {dropped}, kept head={keep_head} + tail={})",
                    tokens.len(),
                    shifted.len() - keep_head
                );
                self.pager.release(&pages);
                pages.clear();
                for p in 0..shifted.len() {
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, p) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                }
                if let Err(e) = self.exec.forward_batch(
                    &shifted,
                    0,
                    &pages,
                    Out {
                        logits: true,
                        hidden: false,
                    },
                ) {
                    self.pager.release(&pages);
                    return Err(e);
                }
                logits_buf.copy_from_slice(self.exec.logits());
                eval_len = shifted.len();
                tokens = shifted;
                self.lookup.start_prompt(&self.tokenizer, &tokens);
                continue 'gen;
            }

            let pos = tokens.len() - 1;
            // Multi-draft greedy MTP: draft n tokens (chained), verify all in one batch, accept the
            // longest prefix the target model agrees with, roll recurrent state back to it.
            // Adaptive: a chained draft costs a drafter pass plus a verify row, so it is only used
            // while later drafts are being accepted often enough (EMA of P(draft k+1 | draft k)),
            // with a periodic probe to notice when acceptance recovers.
            mtp_step += 1;
            let ema_thresh = std::env::var("OCAK_MTP_EMA_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(if self.native_mtp { 0.65 } else { 0.5 });
            let want = if chain_ema >= ema_thresh || mtp_step % 16 == 0 {
                n_drafts
            } else {
                1
            };
            let nd = want
                .min(req.max_tokens.saturating_sub(gen_tokens.len() + 1))
                .min(self.max_ctx.saturating_sub(tokens.len() + 1));
            // A first draft already written to the drafter KV by the multi-draft path when that path
            // falls through (chain or verify unavailable): the 2-token path reuses it instead of
            // drafting the same pair again at the next slot.
            let mut pre_draft: Option<u32> = None;
            // The head finds its first draft unlikely: a plain step.
            let mut unsure = false;
            let mut t_step = Instant::now();
            let mut lookup_guess: Vec<u32> = Vec::new();
            // Drafting with DFlash only while it is faster than going without (`DraftGate`).
            #[cfg(feature = "vulkan")]
            let dflash_wants = use_dflash && self.dflash.as_ref().is_some_and(|d| d.gate.draft_now());
            #[cfg(not(feature = "vulkan"))]
            let dflash_wants = false;
            // A copied passage: drafts from prompt lookup cost nothing and are nearly always right.
            let copies = use_dflash || (use_self && self.exec.copies_beside_self_drafts());
            let copying = copies && use_lookup && self.prompt_lookup && lk_cool == 0 && {
                let len = self.lookup.match_len();
                len >= COPY_MATCH && self.lookup_gates[lg].worth(len)
            };
            let dflash_now = dflash_wants && !copying;
            let self_now = use_self && !copying && (self_always || self.self_gate.draft_now());
            let drafter_now = dflash_now || self_now;
            let lookup_now = use_lookup && !use_mtp && (self.prompt_lookup || use_draft || drafter_now) && {
                if drafter_now {
                    true
                } else if lk_cool > 0 {
                    lk_cool -= 1;
                    false
                } else {
                    true
                }
            };
            let mtp_now = use_mtp && !std::mem::take(&mut no_hidden);
            // A copied passage next to an MTP head: these drafts save the head's passes.
            let mut copied = Vec::new();
            if mtp_now && mtp_copies {
                if lk_cool > 0 {
                    lk_cool -= 1;
                } else {
                    let k = lookup_cap
                        .min(req.max_tokens.saturating_sub(gen_tokens.len() + 1))
                        .min(self.max_ctx.saturating_sub(tokens.len() + 1));
                    let (d, len) = self.lookup.guess(k);
                    // Qwen4's head may be right more often than a copy, in lists and numbered code.
                    let worth = self.mtp.is_some() || self.lookup_gates[lg].worth(len);
                    if len >= MTP_COPY_MATCH && d.len() >= 2 && worth {
                        mtp_due.push((hidden_buf.clone(), next_tok));
                        lookup_guess = d.clone();
                        copied = d;
                    }
                }
            }
            let copy_now = !copied.is_empty();
            if (mtp_now && nd >= 2) || lookup_now || copy_now {
                let t0 = Instant::now();
                let mut drafts: Vec<u32> = Vec::with_capacity(nd);
                let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
                if lookup_now {
                    let eff_cap = if !drafter_now && !use_draft { lk_k } else { lookup_cap };
                    let k = eff_cap
                        .min(req.max_tokens.saturating_sub(gen_tokens.len() + 1))
                        .min(self.max_ctx.saturating_sub(tokens.len() + 1));
                    #[cfg(feature = "vulkan")]
                    if dflash_now {
                        if let Some(df) = self.dflash.as_mut() {
                            // Steps without drafts since the last one: the drafter catches up.
                            let taps = self.exec.take_layer_taps();
                            let n = (taps.len() / (df.target_layers().len() * self.cfg.n_embd)).min(pos);
                            if let Err(e) = df.inject(&taps, &tokens[..pos - n], &tokens[pos - n..pos]) {
                                eprintln!("ocak: dflash inject failed ({e}); disabling for this turn");
                                use_dflash = false;
                            }
                            let dtemp = if verify_greedy { 0.0 } else { req.sampler.temperature };
                            match df.draft_sampled(next_tok, pos, k, dtemp) {
                                Ok((d, dists)) => {
                                    drafts = d;
                                    draft_dists = dists;
                                }
                                Err(e) => {
                                    eprintln!("ocak: dflash draft failed ({e}); disabling for this turn");
                                    use_dflash = false;
                                }
                            }
                        }
                    }
                    if self_now {
                        // Near a full KV cache the drafting pass makes do with the pages there are.
                        let reach = (pos + self.exec.self_draft_reach()).min(self.max_ctx - 1);
                        let _ = ensure_page(&mut self.pager, &mut pages, reach);
                        match self.exec.self_draft(next_tok, pos, k, &pages) {
                            Ok(d) => drafts = d.into_iter().take_while(|&t| t != NO_TOKEN).collect(),
                            Err(e) => {
                                eprintln!("ocak: drafting failed ({e}); disabling for this turn");
                                use_self = false;
                            }
                        }
                    }
                    if !drafter_now {
                        drafts = match self.draft.as_mut() {
                            Some(d) => d.draft_tokens(&tokens, k),
                            None => {
                                let (d, len) = self.lookup.guess(k);
                                if self.lookup_gates[lg].worth(len) {
                                    lookup_guess = d.clone();
                                    d
                                } else {
                                    Vec::new()
                                }
                            }
                        };
                    }
                } else if copy_now {
                    drafts = copied;
                } else if let Some(d) = {
                    mtp_pos = self.dr_catch_up(&mut mtp_due, mtp_pos);
                    self.dr_draft(&hidden_buf, next_tok, mtp_pos)
                } {
                    mtp_pos += 1;
                    let mut likely = 1.0;
                    unsure = !self.dr_sure(&mut likely);
                    drafts.push(d);
                    while !unsure && drafts.len() < nd {
                        // Speculative drafter KV slot (overwritten by the true pair if accepted).
                        match self.dr_chain(*drafts.last().unwrap(), mtp_pos + drafts.len() - 1) {
                            Some(d) if self.dr_sure(&mut likely) => drafts.push(d),
                            Some(_) => {
                                chain_ema *= 0.9;
                                break;
                            }
                            None => break,
                        }
                    }
                }
                ms_draft += t0.elapsed().as_secs_f64() * 1000.0;
                if !unsure && drafts.len() >= if lookup_now { 1 } else { 2 } {
                    let nd = drafts.len();
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos + nd) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                    let mut vtoks = Vec::with_capacity(nd + 1);
                    vtoks.push(next_tok);
                    vtoks.extend_from_slice(&drafts);
                    let t2 = Instant::now();
                    // Greedy: device argmax per position. Sampled: full logits per position; each
                    // position's token is sampled from the target model's own logits (one draw per
                    // token, as without MTP) and the draft is kept while it equals that sample.
                    let res = if verify_greedy {
                        self.exec
                            .forward_verify_argmax(&vtoks, pos, &pages)
                            .map(|o| o.map(|(v, hs)| (v, Vec::new(), hs)))
                    } else {
                        self.exec
                            .forward_verify_logits(&vtoks, pos, &pages)
                            .map(|o| o.map(|(ls, hs)| (Vec::new(), ls, hs)))
                    };
                    match res {
                        Ok(Some((v, mut ls, hs))) => {
                            ms_v2 += t2.elapsed().as_secs_f64() * 1000.0;
                            mtp_drafted += nd;
                            if lookup_now || copy_now {
                                lk_total_drafted += nd;
                            }
                            let mut acc = 0usize;
                            // Token chosen at position acc (argmax, rejection-sampled against DFlash Q, or target sample).
                            let pick = |ls: &mut Vec<Vec<f32>>, i: usize, sampler: &mut Sampler, forced: Option<u32>| -> (u32, bool) {
                                if let Some(f) = forced {
                                    (f, f == drafts[i])
                                } else if verify_greedy {
                                    (v[i], v[i] == drafts[i])
                                } else if i < draft_dists.len() {
                                    sampler.verify_draft(&mut ls[i], drafts[i], &draft_dists[i])
                                } else {
                                    let tok = sampler.sample(&mut ls[i]);
                                    (tok, tok == drafts[i])
                                }
                            };
                            if req.logprobs.is_some() {
                                // Raw logits of the token that comes next, kept for the main loop if it is not a draft.
                                logits_buf.copy_from_slice(&ls[0]);
                            }
                            let forced = constrain(&self.tokenizer, &mut think_gov, &mut json_g, ls.first_mut(), &sampler);
                            let (mut chosen, mut accepted) = pick(&mut ls, 0, &mut sampler, forced);
                            while acc < nd && accepted {
                                if acc >= 1 && !copy_now {
                                    chain_ema = 0.9 * chain_ema + 0.1;
                                }
                                let dt = drafts[acc];
                                mtp_accepted += 1;
                                eval_len = pos + 2 + acc;
                                if let Some(k) = req.logprobs {
                                    let t = Instant::now();
                                    lp_out.push(token_logprob(&self.tokenizer, &logits_buf, dt, k));
                                    // Plain steps are timed without this work too, or the gates would find drafts too slow.
                                    t_step += t.elapsed();
                                }
                                if self.tokenizer.is_eog(dt) {
                                    // The verify ran the EOG (row acc + 1) but it is not kept: back to row acc.
                                    #[cfg(feature = "vulkan")]
                                    {
                                        unkept_rows = nd - acc;
                                    }
                                    linear_dirty |= !self.rollback_verify(acc);
                                    finish = FinishReason::Stop;
                                    break 'gen;
                                }
                                sampler.accept(dt);
                                let b2 = self.tokenizer.token_bytes_ref(dt);
                                if let Some(tg) = &mut think_gov {
                                    tg.observe(dt);
                                }
                                if let Some(jg) = &mut json_g {
                                    jg.observe(dt, b2);
                                }
                                let p2 = detok.push_token(dt, b2);
                                gen_tokens.push(dt);
                                stat_n += 1;
                                stat_total += 1;
                                if live_stats && stat_n >= 32 {
                                    let el = stat_t0.elapsed().as_secs_f64();
                                    let dd = mtp_drafted.saturating_sub(stat_drafted0);
                                    let da = mtp_accepted.saturating_sub(stat_accepted0);
                                    stat_drafted0 = mtp_drafted;
                                    stat_accepted0 = mtp_accepted;
                                    let mut suf = String::new();
                                    if dd > 0 {
                                        suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                                    }
                                    let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                                    let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                                    stat_lookup_d0 = lk_total_drafted;
                                    stat_lookup_a0 = lk_total_accepted;
                                    if ld > 0 {
                                        suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                                    }
                                    eprintln!(
                                        "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                                        stat_n as f64 / el,
                                        stat_n,
                                        stat_total,
                                        suf
                                    );
                                    stat_t0 = Instant::now();
                                    stat_n = 0;
                                }
                                tokens.push(dt);
                                self.lookup.push(dt);
                                let (emit, stopped) = stopf.push(&p2);
                                full_text.push_str(&emit);
                                let early = if stopped {
                                    let _ = on_chunk(dt, &emit, &lp_out);
                                    Some(FinishReason::Stop)
                                } else if !on_chunk(dt, &emit, &lp_out) {
                                    Some(FinishReason::Cancelled)
                                } else {
                                    None
                                };
                                if let Some(f) = early {
                                    // Rows after this draft (acc + 1) were verified but are not kept.
                                    #[cfg(feature = "vulkan")]
                                    {
                                        unkept_rows = nd - acc - 1;
                                    }
                                    if acc + 1 < nd {
                                        linear_dirty |= !self.rollback_verify(acc + 1);
                                    }
                                    finish = f;
                                    break 'gen;
                                }
                                if copy_now {
                                    mtp_due.push((hs[acc].clone(), dt));
                                } else if mtp_fill_gaps && self.dr_warm(&hs[acc], dt, mtp_pos) {
                                    mtp_pos += 1;
                                }
                                acc += 1;
                                if acc < nd {
                                    if req.logprobs.is_some() {
                                        logits_buf.copy_from_slice(&ls[acc]);
                                    }
                                    let forced = constrain(&self.tokenizer, &mut think_gov, &mut json_g, ls.get_mut(acc), &sampler);
                                    (chosen, accepted) = pick(&mut ls, acc, &mut sampler, forced);
                                }
                            }
                            if copy_now {
                                lk_total_accepted += acc;
                                mtp_due.drain(..mtp_due.len().saturating_sub(MTP_DUE_ROWS));
                                lk_miss = if acc == 0 { lk_miss + 1 } else { 0 };
                                lk_cool = if acc == 0 { 2u32 << lk_miss.min(4) } else { 0 };
                            }
                            if lookup_now {
                                lk_total_accepted += acc;
                                if !drafter_now {
                                    if acc == 0 {
                                        // A rejected proposal turned a fast decode step into a verify
                                        // step: back off exponentially (4..32 steps) while they keep missing.
                                        lk_miss += 1;
                                        lk_cool = 2u32 << lk_miss.min(4);
                                        lk_k = LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1);
                                    } else {
                                        lk_miss = 0;
                                        lk_cool = 0;
                                        if !use_draft {
                                            if acc == nd {
                                                lk_k = (lk_k + 2).min(lookup_cap);
                                            } else {
                                                lk_k = (acc + 1).clamp(LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1), lookup_cap);
                                            }
                                        }
                                    }
                                }
                            }
                            if !lookup_guess.is_empty() {
                                let n = acc.min(lookup_guess.len());
                                let mut news = lookup_guess[..n].to_vec();
                                if acc < lookup_guess.len() {
                                    news.push(chosen);
                                }
                                self.lookup.learn(&lookup_guess[..news.len()], &news);
                                lookup_guess.clear();
                            }
                            #[cfg(feature = "vulkan")]
                            if use_dflash {
                                if let Some(df) = self.dflash.as_mut() {
                                    let taps = self.exec.take_layer_taps();
                                    let feat_dim = df.target_layers().len() * self.cfg.n_embd;
                                    // Rows of earlier steps without drafts, then the verified ones, of which the first
                                    // `acc + 1` stay.
                                    let rows = taps.len() / feat_dim;
                                    if let Some(before) = rows.checked_sub(vtoks.len()).map(|n| n.min(pos)) {
                                        let n = before + acc + 1;
                                        let mut toks = tokens[pos - before..pos].to_vec();
                                        toks.extend_from_slice(&vtoks[..acc + 1]);
                                        if let Err(e) = df.inject(&taps[..n * feat_dim], &tokens[..pos - before], &toks) {
                                            eprintln!("ocak: dflash inject failed ({e}); disabling");
                                            use_dflash = false;
                                        }
                                    }
                                    let secs = t_step.elapsed().as_secs_f64();
                                    if dflash_now {
                                        df.gate.drafted_step(secs, acc + 1);
                                    } else if !copying {
                                        // Copying is as fast with the drafter as without, it says nothing about it.
                                        df.gate.plain_step(secs, acc + 1);
                                    }
                                }
                            }
                            if use_self {
                                let secs = t_step.elapsed().as_secs_f64();
                                if self_now {
                                    self.self_gate.drafted_step(secs, acc + 1);
                                } else if !copying {
                                    self.self_gate.plain_step(secs, acc + 1);
                                }
                            }
                            if acc >= 1 && acc < nd && !copy_now {
                                chain_ema *= 0.9; // a chained draft after an accepted one was rejected
                            }
                            if acc < nd {
                                eval_len = pos + 1 + acc;
                                let t3 = Instant::now();
                                if let Err(e) = self.exec.restore_recurrent_to(acc) {
                                    self.pager.release(&pages);
                                    return Err(e);
                                }
                                ms_rej += t3.elapsed().as_secs_f64() * 1000.0;
                            }
                            if acc < nd || verify_greedy {
                                // Rejected draft (its position's token was already chosen), or
                                // greedy with all drafts accepted (argmax of the last row).
                                forced_tok = Some(if acc < nd { chosen } else { v[nd] });
                            } else {
                                // Sampled, all drafts accepted: sample the last row next iteration.
                                logits_buf.copy_from_slice(&ls[nd]);
                            }
                            self.exec.recycle_logits(ls);
                            hidden_buf = hs[acc].clone();
                            if (lookup_now && !drafter_now && !use_draft) || copy_now {
                                self.lookup_gates[lg].drafted_step(t_step.elapsed().as_secs_f64(), acc + 1);
                            } else if mtp_now {
                                self.lookup_gates[lg].head_step(t_step.elapsed().as_secs_f64(), acc + 1);
                            }
                            continue;
                        }
                        Ok(None) => {
                            use_lookup = false;
                        }
                        Err(e) => {
                            self.pager.release(&pages);
                            return Err(e);
                        }
                    }
                }
                if lookup_now || copy_now {
                    pre_draft = None;
                } else {
                    pre_draft = drafts.first().copied();
                }
            }
            // Real 2-token batched speculative MTP verify when greedy + MTP drafter available
            if mtp_now && !unsure && gen_tokens.len() + 1 < req.max_tokens && tokens.len() + 1 < self.max_ctx {
                let t0 = Instant::now();
                let draft_tok = pre_draft.or_else(|| {
                    mtp_pos = self.dr_catch_up(&mut mtp_due, mtp_pos);
                    let dt = self.dr_draft(&hidden_buf, next_tok, mtp_pos)?;
                    mtp_pos += 1;
                    self.dr_sure(&mut 1.0).then_some(dt)
                });
                ms_draft += t0.elapsed().as_secs_f64() * 1000.0;
                if let Some(dt) = draft_tok {
                    mtp_drafted += 1;
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos + 1) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                    let t2 = Instant::now();
                    // Plain greedy: argmax on the device, no logits download / CPU sampling.
                    if verify_greedy {
                        match self.exec.forward_verify2_argmax([next_tok, dt], pos, &pages) {
                            Ok(Some(([v1, v2], [h0, h1]))) => {
                                ms_v2 += t2.elapsed().as_secs_f64() * 1000.0;
                                let v1 = constrain(&self.tokenizer, &mut think_gov, &mut json_g, None, &sampler).unwrap_or(v1);
                                if v1 == dt {
                                    mtp_accepted += 1;
                                    eval_len = pos + 2;
                                    if self.tokenizer.is_eog(dt) {
                                        // The verify ran the EOG but it is not kept: back to the state after next_tok.
                                        linear_dirty |= !self.rollback_verify(0);
                                        finish = FinishReason::Stop;
                                        break;
                                    }
                                    sampler.accept(dt);
                                    let b2 = self.tokenizer.token_bytes_ref(dt);
                                    if let Some(tg) = &mut think_gov {
                                        tg.observe(dt);
                                    }
                                    if let Some(jg) = &mut json_g {
                                        jg.observe(dt, b2);
                                    }
                                    let p2 = detok.push_token(dt, b2);
                                    gen_tokens.push(dt);
                                    stat_n += 1;
                                    stat_total += 1;
                                    if live_stats && stat_n >= 32 {
                                        let el = stat_t0.elapsed().as_secs_f64();
                                        let dd = mtp_drafted.saturating_sub(stat_drafted0);
                                        let da = mtp_accepted.saturating_sub(stat_accepted0);
                                        stat_drafted0 = mtp_drafted;
                                        stat_accepted0 = mtp_accepted;
                                        let mut suf = String::new();
                                        if dd > 0 {
                                            suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                                        }
                                        let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                                        let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                                        stat_lookup_d0 = lk_total_drafted;
                                        stat_lookup_a0 = lk_total_accepted;
                                        if ld > 0 {
                                            suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                                        }
                                        eprintln!(
                                            "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                                            stat_n as f64 / el,
                                            stat_n,
                                            stat_total,
                                            suf
                                        );
                                        stat_t0 = Instant::now();
                                        stat_n = 0;
                                    }
                                    tokens.push(dt);
                                    self.lookup.push(dt);
                                    let (emit, stopped) = stopf.push(&p2);
                                    full_text.push_str(&emit);
                                    if stopped {
                                        let _ = on_chunk(dt, &emit, &lp_out);
                                        finish = FinishReason::Stop;
                                        break;
                                    }
                                    if !on_chunk(dt, &emit, &lp_out) {
                                        finish = FinishReason::Cancelled;
                                        break;
                                    }
                                    forced_tok = Some(v2);
                                    // Feed the accepted pair (hidden after next_tok, draft) to the
                                    // drafter's KV so its context has no gap.
                                    if mtp_fill_gaps && self.dr_warm(&h0, dt, mtp_pos) {
                                        mtp_pos += 1;
                                    }
                                    hidden_buf = h1;
                                } else {
                                    eval_len = pos + 1;
                                    let t3 = Instant::now();
                                    if let Err(e) = self.exec.restore_recurrent() {
                                        self.pager.release(&pages);
                                        return Err(e);
                                    }
                                    ms_rej += t3.elapsed().as_secs_f64() * 1000.0;
                                    forced_tok = Some(v1);
                                    hidden_buf = h0;
                                }
                                let n = if v1 == dt { 2 } else { 1 };
                                self.lookup_gates[lg].head_step(t_step.elapsed().as_secs_f64(), n);
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                self.pager.release(&pages);
                                return Err(e);
                            }
                        }
                    }
                    match self.exec.forward_verify2([next_tok, dt], pos, &pages) {
                        Ok(Some(([mut l0, l1], [h0, h1]))) => {
                            ms_v2 += t2.elapsed().as_secs_f64() * 1000.0;
                            if req.logprobs.is_some() {
                                logits_buf.copy_from_slice(&l0);
                            }
                            let forced = constrain(&self.tokenizer, &mut think_gov, &mut json_g, Some(&mut l0), &sampler);
                            let v1 = forced.unwrap_or_else(|| sampler.sample(&mut l0));
                            if v1 == dt {
                                // ACCEPTED! Emit draft token immediately and carry forward (l1, h1)!
                                mtp_accepted += 1;
                                eval_len = pos + 2;
                                if let Some(k) = req.logprobs {
                                    lp_out.push(token_logprob(&self.tokenizer, &logits_buf, dt, k));
                                }
                                if self.tokenizer.is_eog(dt) {
                                    linear_dirty |= !self.rollback_verify(0);
                                    finish = FinishReason::Stop;
                                    break;
                                }
                                sampler.accept(dt);
                                let b2 = self.tokenizer.token_bytes_ref(dt);
                                if let Some(tg) = &mut think_gov {
                                    tg.observe(dt);
                                }
                                if let Some(jg) = &mut json_g {
                                    jg.observe(dt, b2);
                                }
                                let p2 = detok.push_token(dt, b2);
                                gen_tokens.push(dt);
                                stat_n += 1;
                                stat_total += 1;
                                if live_stats && stat_n >= 32 {
                                    let el = stat_t0.elapsed().as_secs_f64();
                                    let dd = mtp_drafted.saturating_sub(stat_drafted0);
                                    let da = mtp_accepted.saturating_sub(stat_accepted0);
                                    stat_drafted0 = mtp_drafted;
                                    stat_accepted0 = mtp_accepted;
                                    let mut suf = String::new();
                                    if dd > 0 {
                                        suf += &format!(" draft {}/{} ({:.0}%)", da, dd, 100.0 * da as f64 / dd as f64);
                                    }
                                    let ld = lk_total_drafted.saturating_sub(stat_lookup_d0);
                                    let la = lk_total_accepted.saturating_sub(stat_lookup_a0);
                                    stat_lookup_d0 = lk_total_drafted;
                                    stat_lookup_a0 = lk_total_accepted;
                                    if ld > 0 {
                                        suf += &format!(" lookup {}/{} ({:.0}%)", la, ld, 100.0 * la as f64 / ld as f64);
                                    }
                                    eprintln!(
                                        "[speed] decode: {:.1} tok/s (avg over last {} tok, {} total){}",
                                        stat_n as f64 / el,
                                        stat_n,
                                        stat_total,
                                        suf
                                    );
                                    stat_t0 = Instant::now();
                                    stat_n = 0;
                                }
                                tokens.push(dt);
                                self.lookup.push(dt);
                                let (emit, stopped) = stopf.push(&p2);
                                full_text.push_str(&emit);
                                if stopped {
                                    let _ = on_chunk(dt, &emit, &lp_out);
                                    finish = FinishReason::Stop;
                                    break;
                                }
                                if !on_chunk(dt, &emit, &lp_out) {
                                    finish = FinishReason::Cancelled;
                                    break;
                                }
                                self.exec.recycle_logits(vec![l0, std::mem::replace(&mut logits_buf, l1)]);
                                if mtp_fill_gaps && self.dr_warm(&h0, dt, mtp_pos) {
                                    mtp_pos += 1;
                                }
                                hidden_buf = h1;
                                self.lookup_gates[lg].head_step(t_step.elapsed().as_secs_f64(), 2);
                                continue;
                            } else {
                                // REJECTED: restore exact post-next_tok recurrent state (zero re-forward!)
                                eval_len = pos + 1;
                                let t3 = Instant::now();
                                if let Err(e) = self.exec.restore_recurrent() {
                                    self.pager.release(&pages);
                                    return Err(e);
                                }
                                ms_rej += t3.elapsed().as_secs_f64() * 1000.0;
                                forced_tok = Some(v1);
                                hidden_buf = h0;
                                self.exec.recycle_logits(vec![l0, l1]);
                                self.lookup_gates[lg].head_step(t_step.elapsed().as_secs_f64(), 1);
                                continue;
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            self.pager.release(&pages);
                            return Err(e);
                        }
                    }
                }
            }

            if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos) {
                self.pager.release(&pages);
                return Err(e);
            }
            if pure_greedy {
                if let Some(tok) = self.exec.forward_argmax(next_tok, pos, &pages).inspect_err(|_e| {
                    self.pager.release(&pages);
                })? {
                    eval_len = pos + 1;
                    forced_tok = Some(tok);
                    self.lookup_gates[lg].plain_step(t_step.elapsed().as_secs_f64());
                    if self_now {
                        // The model was not sure of any draft.
                        self.self_gate.drafted_step(t_step.elapsed().as_secs_f64(), 1);
                    } else {
                        self.self_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    }
                    #[cfg(feature = "vulkan")]
                    if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                        df.gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    }
                    continue;
                }
            }
            if let Err(e) = self.exec.forward(
                next_tok,
                pos,
                &pages,
                Out {
                    logits: true,
                    hidden: use_mtp || req.hiddens.is_some(),
                },
            ) {
                self.pager.release(&pages);
                return Err(e);
            }
            if let Some(tx) = &req.hiddens {
                // Whoever wanted them may have gone: the text goes on.
                let _ = tx.send((next_tok, self.exec.hidden().to_vec()));
            }
            eval_len = pos + 1;
            logits_buf.copy_from_slice(self.exec.logits());
            self.lookup_gates[lg].plain_step(t_step.elapsed().as_secs_f64());
            if self_now {
                // The model was not sure of any draft.
                self.self_gate.drafted_step(t_step.elapsed().as_secs_f64(), 1);
            } else {
                self.self_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            }
            #[cfg(feature = "vulkan")]
            if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                df.gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            }
            if use_mtp {
                hidden_buf.clear();
                hidden_buf.extend_from_slice(self.exec.mtp_hidden());
            }
        }

        // The last steps went without drafts, or the reply ended at a draft: the drafter gets their rows now, or it could
        // not reuse this prefix next turn.
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
            let taps = self.exec.take_layer_taps();
            let rows = taps.len() / (df.target_layers().len() * self.cfg.n_embd);
            // `tokens` lacks an accepted end-of-turn token that `eval_len` counts.
            let new = crate::dflash::kept_rows(rows, eval_len.min(tokens.len()), unkept_rows);
            if let Err(e) = df.inject(&taps, &tokens[..new.start], &tokens[new]) {
                eprintln!("ocak: dflash inject failed ({e})");
            }
        }
        self.exec.set_tap_steps(false);

        if let Some(rec_slot) = handed_over {
            debug_assert_eq!(eval_len, tokens.len());
            let mut park_snap = None;
            let mut marks = LinearSnaps::new(0);
            if rec_slot.is_some() && !self.rec_ok {
                // As in `prepare_slot`: the working state no longer belongs to this sequence. `close_slot` parks it, with
                // the turn-start snapshot that the end of this function would keep, so the next turn still resumes.
                self.linear_cached.clear();
                let keep = self
                    .linear_snap
                    .take()
                    .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && tokens.starts_with(st));
                if pending_snap.is_some() {
                    self.keep_turn_snap(&tokens, keep);
                    park_snap = Some(pending_snap);
                } else {
                    park_snap = Some(keep);
                }
                marks = self.linear_snaps.take();
            }
            let mtp_ok = rec_slot.is_some() && use_mtp && !hidden_buf.is_empty() && self.slot_mtp_ok(req);
            return Ok(Generated::Slot(Box::new(ActiveSlot {
                max_tokens: req.max_tokens,
                stopf,
                eval_len,
                pages,
                pager_epoch: self.pager_epoch,
                logits: logits_buf,
                sampler,
                detok,
                json_g,
                think_gov,
                gen_tokens,
                full_text,
                finish,
                prompt_len,
                cache_n,
                prefill_eval_n,
                prompt_ms,
                t_dec,
                done: false,
                rec_slot,
                swa_lease: self.swa_solo.take(),
                swa_written: if mtp_drafted > 0 { tokens.len() + MAX_VERIFY_SPAN } else { 0 },
                tokens,
                lp_k: req.logprobs,
                logprobs: lp_out,
                rope_delta: 0,
                cache_keys,
                mtp_ok,
                mtp_paused: false,
                solo_mtp_pos: use_mtp.then_some(mtp_pos),
                mtp_h: if mtp_ok { hidden_buf } else { Vec::new() },
                mtp_pos: if mtp_ok { mtp_pos } else { 0 },
                mtp_ema: 0.80,
                mtp_step: 0,
                forced_tok,
                mtp_drafted,
                mtp_accepted,
                mtp_seq: None,
                park_snap,
                park_yields: false,
                marks,
            })));
        }

        // Text still held by the detokenizer (incomplete UTF-8) or the stop filter (a possible
        // stop-sequence start) is released unless a stop sequence ended the generation.
        if !stopf.stopped() {
            let (mut tail, _) = stopf.push(&detok.flush());
            tail.push_str(&stopf.flush());
            if !tail.is_empty() {
                full_text.push_str(&tail);
                let _ = on_chunk(0, &tail, &lp_out);
            }
        }

        // Only cache tokens whose forward pass actually populated the KV cache!
        if has_images {
            let upto = eval_len.min(tokens.len());
            let mut keys = cache_keys;
            keys.extend_from_slice(&tokens[prompt_len.min(upto)..upto]);
            if upto > prompt_len && !self.cfg.is_hybrid {
                self.pager.insert_prefix(&keys, &pages);
            } else if self.linear_image_reuse() || self.image_tail_reuse() {
                // As for text below.
                let keep = self
                    .linear_snap
                    .take()
                    .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && keys.starts_with(st));
                if upto >= prompt_len && !linear_dirty {
                    self.linear_cached = keys;
                }
                if end_snap_holds(&self.cfg.arch, eval_len.saturating_sub(prompt_len)) {
                    self.linear_snap = pending_snap.or(keep);
                }
            }
        } else if !self.cfg.is_hybrid {
            self.pager.insert_prefix(&tokens[..eval_len.min(tokens.len())], &pages);
        } else if !self.rec_ok && self.linear_reuse() {
            // A failed rollback leaves the live state past the kept tokens: offer only the prompt snapshot.
            if !linear_dirty {
                self.linear_cached = tokens[..eval_len.min(tokens.len())].to_vec();
            }
            // A request that resumed at (or rewrote) the previous turn-start snapshot's prefix, but took no snapshot
            // of its own, keeps that one: the position-indexed KV below it holds the same tokens again. Regenerating
            // a reply sends the same prompt, which resumes at the snapshot and so has no later point to take.
            let keep = self
                .linear_snap
                .take()
                .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && tokens.len() >= st.len() && tokens[..st.len()] == st[..]);
            if end_snap_holds(&self.cfg.arch, eval_len.saturating_sub(prompt_len)) {
                if pending_snap.is_some() {
                    self.keep_turn_snap(&tokens, keep);
                    self.linear_snap = pending_snap;
                } else {
                    self.linear_snap = keep;
                }
            }
        }
        self.pager.release(&pages);
        // Keep the ring lease so a continuation of this sequence can adopt it (image prompts cannot). A verify may
        // have written up to `MAX_VERIFY_SPAN` rejected positions past the kept tokens.
        if let Some(l) = self.swa_solo.take() {
            match (&mut self.swa, has_images) {
                (Some((_, leases)), false) => {
                    let keep = tokens[..eval_len.min(tokens.len())].to_vec();
                    let written = keep.len() + if mtp_drafted > 0 { MAX_VERIFY_SPAN } else { 0 };
                    leases.retain_written(l, keep, written);
                }
                _ => self.swa_end(Some(l), None),
            }
        }

        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        if prof_mtp {
            let gpu_ok = self.native_mtp || self.mtp.as_ref().map(|m| m.has_gpu()).unwrap_or(false);
            eprintln!(
                "[mtp-profile] lookup_drafted={lk_total_drafted} lookup_accepted={lk_total_accepted} gpu={gpu_ok} drafted={mtp_drafted} accepted={mtp_accepted} draft={ms_draft:.1}ms v2={ms_v2:.1}ms rej={ms_rej:.1}ms total={dec_ms:.1}ms"
            );
        }
        let timings = Timings {
            prompt_n: prompt_len,
            cache_n,
            prompt_ms,
            prompt_per_second: if prompt_ms > 0.0 {
                prefill_eval_n as f64 / (prompt_ms / 1000.0)
            } else {
                0.0
            },
            predicted_n: gen_tokens.len(),
            predicted_ms: dec_ms,
            predicted_per_second: if dec_ms > 0.0 {
                gen_tokens.len() as f64 / (dec_ms / 1000.0)
            } else {
                0.0
            },
            mtp_drafted,
            mtp_accepted,
        };

        Ok(Generated::Done(GenResult {
            text: full_text,
            tokens: gen_tokens,
            logprobs: lp_out,
            finish_reason: finish,
            stop_sequence: stopf.matched().map(str::to_string),
            timings,
        }))
    }
}
