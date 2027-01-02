use crate::canvas::{CanvasGuess, CanvasStep};

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("gguf: {0}")]
    Gguf(String),
    #[error("backend: {0}")]
    Backend(String),
    #[error("context overflow: {0}")]
    Context(String),
    /// A request the model cannot take, such as an unknown language.
    #[error("{0}")]
    Input(String),
    #[error("KV cache exhausted")]
    KvExhausted,
    /// No device memory for another hybrid sequence slot right now; retry once one finishes.
    #[error("all recurrent-state slots are in use")]
    SlotsBusy,
    /// No logit is a number: the model's state is broken, and every further token would be token 0.
    #[error("the model's output is not a number (NaN)")]
    Nan,
}

/// What the sampler and the GPU argmax give instead of a token when no logit is a number.
pub const NO_TOKEN: u32 = u32::MAX;

impl EngineError {
    /// True when the GPU device (or the driver context) is gone: after a driver reset every further
    /// call on the same device fails, so the engine must be dropped and reloaded.
    pub fn is_device_lost(&self) -> bool {
        const MARKERS: [&str; 8] = [
            "ERROR_DEVICE_LOST",
            "ERROR_INITIALIZATION_FAILED",
            "unspecified launch failure",
            "illegal memory access",
            "hipErrorLaunchFailure",
            "hipErrorIllegalAddress",
            "hipErrorNoDevice",
            "device lost",
        ];
        matches!(self, EngineError::Backend(m) if MARKERS.iter().any(|k| m.contains(k)))
    }

    /// True when Vulkan had no GPU memory left for the call. The device itself still works.
    pub fn is_out_of_device_memory(&self) -> bool {
        matches!(self, EngineError::Backend(m) if m.contains("ERROR_OUT_OF_DEVICE_MEMORY"))
    }
}

/// `r`, or what `cpu` returns when the GPU ran out of memory: the chat model may have taken nearly all of it. The next
/// clip or picture (`what`: audio, vision) tries the GPU again.
pub(crate) fn or_on_cpu<T>(what: &str, r: Result<T, EngineError>, cpu: impl FnOnce() -> Result<T, EngineError>) -> Result<T, EngineError> {
    match r {
        Err(e) if e.is_out_of_device_memory() => {
            eprintln!("ocak: Vulkan {what} encoder unavailable ({e}); using the CPU encoder");
            cpu()
        }
        r => r,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Out {
    pub logits: bool,
    pub hidden: bool,
}

/// One active sequence's decode step for continuous multi-slot batching.
#[derive(Clone, Copy, Debug)]
pub struct SlotStep<'a> {
    pub token: u32,
    pub pos: usize,
    pub page_table: &'a [u32],
    /// Recurrent-state slot of this sequence (hybrid models; see `Executor::slot_state_alloc`).
    pub rec_slot: usize,
    /// RoPE position minus KV slot (M-RoPE models after an image; 0 otherwise).
    pub rope_delta: i64,
    /// SWA ring lease of this sequence (executors with an SWA pool; 0 otherwise).
    pub swa_lease: usize,
}

impl SlotStep<'_> {
    /// Whether this row is the token after `prev` in the same sequence.
    pub fn follows(&self, prev: &SlotStep<'_>) -> bool {
        std::ptr::eq(self.page_table, prev.page_table) && self.rec_slot == prev.rec_slot && self.pos == prev.pos + 1
    }
}

/// Logits and hidden states of the rows of `Executor::forward_multi_verify`.
pub struct SlotRows {
    pub logits: Vec<Vec<f32>>,
    pub hiddens: Vec<Vec<f32>>,
}

#[cfg(feature = "hip")]
pub struct HipMtpShared {
    pub ctx: std::sync::Arc<ocak_hip::HipContext>,
    pub kernels: std::sync::Arc<ocak_hip::HipKernels>,
    pub iq_kernels: Option<std::sync::Arc<ocak_hip::HipIqKernels>>,
    pub iq_tbl: Option<std::sync::Arc<ocak_hip::HipBuffer>>,
    pub ops: std::sync::Arc<ocak_hip::HipDenseOps>,
    pub hops: std::sync::Arc<ocak_hip::HipHybridOps>,
    pub head_buf: std::sync::Arc<ocak_hip::HipBuffer>,
    pub head_ty: ocak_hip::HipWType,
    pub head_k: u32,
    pub head_m: u32,
    /// Optional PrismML forward Hadamard `(signs_buf, block_size)` required before `head_buf`.
    pub head_hadamard: Option<(Option<std::sync::Arc<ocak_hip::HipBuffer>>, u32)>,
}

/// One-token-at-a-time transformer/hybrid forward pass with paged KV + recurrent states.
pub trait Executor: Send {
    fn name(&self) -> String;
    /// Running totals of the routed-expert VRAM caches (None without one); reads a few words of GPU state per layer.
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        None
    }
    /// Tokens the executor's KV caches are allocated for right now, when that is less than the context limit (they grow on demand).
    fn kv_capacity(&self) -> Option<usize> {
        None
    }
    /// A request is about to run `tokens` positions (prompt plus a first stretch of output): grow the caches to fit, and
    /// when `fresh` (nothing cached is reused) shrink them back if they are larger than that needs. Default: no-op.
    fn reserve_context(&mut self, _tokens: usize, _fresh: bool) -> Result<(), EngineError> {
        Ok(())
    }
    /// When no request or slot is active, the capacity to return to and how long to keep the reusable
    /// prefix state warm first (ms). The engine drops every reusable KV pointer and slot state before
    /// calling `reserve_context` to shrink. `None` (default) leaves the grown tier alone.
    fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        None
    }
    /// Checks live host RAM and GPU VRAM pressure and adapts elastic expert caches (L2 RAM / L1 VRAM)
    /// while preserving safety margins. Safe to call at request boundaries or when idle. Default: no-op.
    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// The hidden state the MTP drafter conditions on, from the last forward with `Out::hidden` (default: `hidden()`).
    fn mtp_hidden(&self) -> &[f32] {
        self.hidden()
    }
    /// True when the executor carries its own MTP drafter (see `mtp_draft` / `mtp_warm`).
    fn native_mtp(&self) -> bool {
        false
    }
    /// Greedy MTP draft for the pair (`h`, `token`) at drafter slot `pos`; `h` None continues from the previous draft.
    fn mtp_draft(&mut self, _h: Option<&[f32]>, _token: u32, _pos: usize) -> Result<u32, EngineError> {
        Err(EngineError::Unsupported("no native MTP".into()))
    }
    /// Feeds pairs (`hs[i]`, `tokens[i]`) to the drafter at slots `pos0 + i`; returns how many were taken.
    fn mtp_warm(&mut self, _hs: &[Vec<f32>], _tokens: &[u32], _pos0: usize) -> Result<usize, EngineError> {
        Err(EngineError::Unsupported("no native MTP".into()))
    }
    /// Resets any recurrent (ShortConv / DeltaNet) layer states before a fresh sequence.
    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// Processes `token` at position `pos`; `page_table[p]` maps logical page p to a physical page.
    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError>;
    /// Fast greedy forward pass that computes argmax on-device and downloads only 4 bytes instead of full logits.
    fn forward_argmax(&mut self, _token: u32, _pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        Ok(None)
    }
    /// Processes a contiguous batch of `tokens` starting at `pos0`, returning `out` for the final token.
    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            self.forward(
                tok,
                pos0 + i,
                page_table,
                Out {
                    logits: is_last && out.logits,
                    hidden: is_last && out.hidden,
                },
            )?;
        }
        Ok(())
    }
    /// Processes `tokens` from `pos0` on and calls `f(pos, logits)` for every one of them, in order. The default runs them
    /// one at a time; `VkExec` runs them at prefill speed.
    fn forward_batch_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        let out = Out {
            logits: true,
            hidden: false,
        };
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward(tok, pos0 + i, page_table, out)?;
            f(pos0 + i, self.logits());
        }
        Ok(())
    }
    /// Whether `forward_batch_collect_hiddens` returns every row (the default implementation returns none).
    fn collects_hiddens(&self) -> bool {
        false
    }
    /// Like `forward_batch`, optionally returning the final-norm hidden state for every token in the batch
    /// (used to warm up MTP self-speculative drafters with prompt context).
    fn forward_batch_collect_hiddens(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.forward_batch(tokens, pos0, page_table, out)?;
        Ok(Vec::new())
    }
    /// Like `forward_batch_collect_hiddens`, but only the final `tail` rows need to be real.
    /// Earlier rows may be zero-filled. Used to avoid downloading the whole prompt's hidden
    /// states when only the last 256 rows are needed for MTP warmup.
    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        _tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.forward_batch_collect_hiddens(
            tokens,
            pos0,
            page_table,
            Out {
                logits: true,
                hidden: true,
            },
        )
    }
    /// `forward_batch`, or with `tail` `forward_batch_collect_hiddens_tail`, that asks `stop` between two internal chunks
    /// and ends there when it returns true. Returns how many tokens it evaluated, with the hidden rows of a full run. After
    /// a stop the caches and recurrent state must be those of a sequence that ends at the last evaluated token. An executor
    /// that cannot promise this keeps the default, which never asks.
    fn forward_batch_until(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
        tail: Option<usize>,
        _stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, Vec<Vec<f32>>), EngineError> {
        let rows = match tail {
            Some(tail) => self.forward_batch_collect_hiddens_tail(tokens, pos0, page_table, tail)?,
            None => {
                self.forward_batch(tokens, pos0, page_table, out)?;
                Vec::new()
            }
        };
        Ok((tokens.len(), rows))
    }

    /// Runs a 2-token speculative verify batch `[t0, t1]` at `pos0, pos0 + 1`, returning
    /// `Some(([logits0, logits1], [hidden0, hidden1]))` when supported.
    fn forward_verify2(
        &mut self,
        _tokens: [u32; 2],
        _pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        Ok(None)
    }
    /// Greedy variant of `forward_verify2`: returns the argmax token of each position (computed
    /// on the device) instead of full logits, plus the hidden states. None if unsupported.
    fn forward_verify2_argmax(
        &mut self,
        _tokens: [u32; 2],
        _pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        Ok(None)
    }
    /// Greedy verification of 2..=4 tokens (current token + up to 3 drafts): argmax and hidden
    /// state after each position; recurrent-state rollback points are kept after every token
    /// but the last (see `restore_recurrent_to`). None if unsupported.
    fn forward_verify_argmax(
        &mut self,
        _tokens: &[u32],
        _pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(None)
    }
    /// Like `forward_verify_argmax` but returns the full logits of every position (for sampled
    /// decoding). None if unsupported.
    fn forward_verify_logits(
        &mut self,
        _tokens: &[u32],
        _pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(None)
    }
    /// Takes back logits rows of `forward_verify_logits` / `forward_verify2` that are no longer needed, for the next
    /// verify to write into (each is ~1 MB with a 248k vocabulary). Optional: other rows are simply dropped.
    fn recycle_logits(&mut self, _rows: Vec<Vec<f32>>) {}
    /// Restore the recurrent state saved after token `k` of the last verification.
    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        if k == 0 {
            self.restore_recurrent()
        } else {
            Err(EngineError::Unsupported("multi-token rollback".into()))
        }
    }
    /// Most tokens the model drafts for itself per step (`self_draft`); 0 for models that do not.
    fn self_drafts(&self) -> usize {
        0
    }
    /// Whether copied passages go faster with drafts from the text so far than with the model's own.
    fn copies_beside_self_drafts(&self) -> bool {
        false
    }
    /// Positions after `pos` that `self_draft` writes to in the KV cache; the caller provides their pages.
    fn self_draft_reach(&self) -> usize {
        0
    }
    /// Up to `n` tokens the model expects after `token` at `pos`, everything before `pos` being evaluated. The next
    /// `forward_verify_*` also prepares the drafts of the step after it.
    fn self_draft(&mut self, _token: u32, _pos: usize, _n: usize, _page_table: &[u32]) -> Result<Vec<u32>, EngineError> {
        Ok(Vec::new())
    }
    /// Runs a canvas (`ModelConfig::canvas`) through the model and keeps what the next step conditions on. The caller
    /// provides the pages; the text takes the place of what this writes to the KV cache.
    fn denoise(&mut self, _step: &CanvasStep, _page_table: &[u32]) -> Result<CanvasGuess, EngineError> {
        Err(EngineError::Unsupported(
            "canvas models are not implemented for this executor".into(),
        ))
    }
    /// Runs a continuous multi-slot decode batch across independent sequences (each with its own `pos` and `page_table`),
    /// returning one logits vector per slot when supported.
    fn forward_multi_slot(&mut self, _slots: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        Ok(None)
    }
    /// `forward_multi_slot` with drafts: rows that follow each other in one sequence (`SlotStep::follows`) are its next token
    /// and drafts after it. Returns the logits and the normalized hidden state of every row; the recurrent state before each
    /// drafted row is kept for `restore_slot_rows`. At most `max_verify_drafts` drafted rows in all.
    fn forward_multi_verify(&mut self, _rows: &[SlotStep<'_>]) -> Result<Option<SlotRows>, EngineError> {
        Ok(None)
    }
    /// After `forward_multi_verify`: puts slot `id` back to its state before the `k`-th drafted row of that step, for each
    /// `(id, k)`.
    fn restore_slot_rows(&mut self, _back: &[(usize, usize)]) -> Result<(), EngineError> {
        Ok(())
    }
    /// Hybrid models: reserves device memory for sequence-slot `id`'s own recurrent state so several
    /// sequences can be decoded together. False when unsupported or the memory is not available.
    /// Tokens per internal prefill chunk of `forward_batch`. Chunking a prompt into pieces of this size (aligned to
    /// the same start position) reproduces exactly what one `forward_batch` call over the whole prompt computes.
    fn prefill_chunk_tokens(&self) -> usize {
        256
    }
    fn slot_state_alloc(&mut self, _id: usize) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Copies the working recurrent state into slot `id`'s state.
    fn slot_state_save(&mut self, _id: usize) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("slot states".into()))
    }
    /// Copies slot `id`'s state into the working recurrent state (for single-sequence forwards).
    fn slot_state_load(&mut self, _id: usize) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("slot states".into()))
    }
    /// Releases slot `id`'s recurrent state.
    fn slot_state_free(&mut self, _id: usize) {}
    /// Copies the working sequence's first `len` positions (caches and recurrent state) into host memory under `id`, so
    /// another request can use the working state and this one resume later; false when unsupported or out of memory.
    fn park_sequence(&mut self, _id: usize, _len: usize) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Copies parked sequence `id` back into the working state and frees it; false when there is none.
    fn unpark_sequence(&mut self, _id: usize) -> Result<bool, EngineError> {
        Ok(false)
    }
    fn drop_parked(&mut self, _id: usize) {}
    /// Host memory the parked sequences take.
    fn parked_bytes(&self) -> u64 {
        0
    }
    /// Writes the first `len` positions (caches, recurrent state, host-side history) of the working sequence, or of the
    /// parked one with that id, to `out`, in pieces; false (nothing written) when unsupported. With `len` 0 it writes
    /// nothing and only tells whether it is supported.
    fn save_sequence(&self, _parked: Option<usize>, _len: usize, _out: &mut dyn std::io::Write) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Positions the working sequence has, or the parked one with that id; `None` when unknown.
    fn sequence_len(&self, _parked: Option<usize>) -> Option<usize> {
        None
    }
    /// Reads what `save_sequence` wrote for `len` positions back into the working state; false (nothing changed) when it
    /// does not fit. After an error the working state is undefined until `reset_recurrent`.
    fn load_sequence(&mut self, _len: usize, _from: &mut dyn std::io::Read) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Writes a sequence of a sliding-window model to `out`, in pieces: its global KV `pages` and the whole ring of `lease`;
    /// false (nothing written) when unsupported. Without `pages` it writes nothing and only tells whether it is supported.
    fn save_ring_sequence(&self, _pages: &[u32], _lease: usize, _out: &mut dyn std::io::Write) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Reads what `save_ring_sequence` wrote for as many pages into `pages` and the ring of `lease`; false when
    /// unsupported. After an error these hold damaged data.
    fn load_ring_sequence(&mut self, _pages: &[u32], _lease: usize, _from: &mut dyn std::io::Read) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Whether `forward_multi_slot` can decode hybrid models (needs `slot_state_*`).
    fn supports_hybrid_slots(&self) -> bool {
        false
    }
    /// Snapshots recurrent (DeltaNet / ShortConv) states for speculative rollback.
    fn snapshot_recurrent(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// Restores previously snapshotted recurrent states after a speculative rejection.
    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// Most drafted tokens a speculative verify can roll back exactly on this executor
    /// (0 = no rollback for this model, so speculation must not be used without an MTP head).
    fn max_verify_drafts(&self) -> usize {
        3
    }
    /// Allocates the speculative-verify state (recurrent rollback snapshots, verify logits) now
    /// instead of at the first verify, so running out of VRAM disables speculation at load time
    /// instead of failing a request. Returns how many drafted tokens per verify are available
    /// (at most `want_drafts`; 0 = none). Executors that never fail here need no override.
    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        want_drafts.min(self.max_verify_drafts())
    }
    /// True when `export_recurrent` / `import_recurrent` are implemented (enables recurrent-state prefix reuse).
    fn supports_recurrent_export(&self) -> bool {
        false
    }
    /// Copies every recurrent (DeltaNet / ShortConv) layer state to host memory, in layer order.
    /// `None` when the executor cannot export its state (then hybrid prompts are always prefilled in full).
    fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        Ok(None)
    }
    /// Loads a blob produced by `export_recurrent` back into the recurrent layer states.
    /// Returns false when the blob does not match this executor's layout (nothing was changed).
    fn import_recurrent(&mut self, _data: &[u8]) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// The SWA ring pool this executor was built with, if any (see `swa_pool`).
    fn swa_plan(&self) -> Option<&crate::swa_pool::SwaPlan> {
        None
    }
    /// Selects the ring lease the following single-sequence forwards (`forward*`) use.
    fn set_swa_lease(&mut self, _lease: usize) {}
    /// Whether `copy_swa_ring` works.
    fn can_copy_swa_ring(&self) -> bool {
        false
    }
    /// Copies the ring of lease `from` to that of lease `to`.
    fn copy_swa_ring(&mut self, _from: usize, _to: usize) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("copying a sliding-window ring".into()))
    }
    /// Copies the small conv-history state of a linear-KV executor (Inkling) to host memory, so a later
    /// prompt that extends this one can resume from here. `None` when the executor has no such state.
    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        Ok(None)
    }
    /// Loads a blob produced by `export_linear_state`; false (nothing changed) when it does not fit.
    fn import_linear_state(&mut self, _data: &[u8]) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Has the next text prefill export the linear state on its way, at the last start of one of its own batches that is
    /// not past `at`: the batches stay as they are. Returns the position and state kept since the call before, if any; an
    /// executor that cannot do this keeps none.
    fn keep_linear_state(&mut self, _at: Option<usize>) -> Option<(usize, Vec<u8>)> {
        None
    }
    /// Copies the linear state between chunks of the next `forward_batch*` calls where `plan` asks for it (nothing without
    /// one), until `take_linear_snaps`. An executor without such chunks keeps none.
    fn plan_linear_snaps(&mut self, _plan: Option<crate::linear_snaps::SnapPlan>) {}
    /// Ends the plan and returns the copies it took: position, whether it is the one of the instructions, and the state.
    fn take_linear_snaps(&mut self) -> Vec<(usize, bool, Vec<u8>)> {
        Vec::new()
    }
    /// Whether `data`, from a file, is a whole state of `export_linear_state` for this model, after `len` tokens. Asked only of
    /// executors with `load_sequence`.
    fn linear_state_fits(&self, _data: &[u8], _len: usize) -> bool {
        true
    }
    /// Optional shared Vulkan context + lm_head weight for GPU-accelerated MTP drafting.
    #[cfg(feature = "vulkan")]
    fn mtp_gpu_shared(
        &self,
    ) -> Option<(
        std::sync::Arc<ocak_vk::VkContext>,
        std::sync::Arc<ocak_vk::Buffer>,
        ocak_vk::WType,
        u32,
        u32,
    )> {
        None
    }
    /// Also collect layer taps (`take_layer_taps`) in single-token `forward` steps, so a drafter can follow steps it does
    /// not draft for.
    fn set_tap_steps(&mut self, _on: bool) {}
    /// Optional shared Vulkan context + token_embd + lm_head weights for DFlash speculative drafting.
    #[cfg(feature = "vulkan")]
    fn dflash_gpu_shared(
        &self,
    ) -> Option<(
        std::sync::Arc<ocak_vk::VkContext>,
        std::sync::Arc<ocak_vk::Buffer>,
        ocak_vk::WType,
        u32,
        u32,
        std::sync::Arc<ocak_vk::Buffer>,
        ocak_vk::WType,
        u32,
        u32,
    )> {
        None
    }
    /// Whether the CPU computes a part of every step (neurons that did not fit into VRAM).
    fn cpu_share(&self) -> bool {
        false
    }
    /// Configure target layer indices whose residual-stream inputs (`inpL`) are captured during forward passes
    /// (for DFlash feature fusion). Pass an empty slice to disable.
    fn set_layer_taps(&mut self, _layers: &[usize], _max_rows: usize) {}
    /// Drain the captured layer-input features since the last call, laid out as `[n_tokens, n_taps, n_embd]`.
    fn take_layer_taps(&mut self) -> Vec<f32> {
        Vec::new()
    }
    /// Optional shared HIP context, compiled kernels, and lm_head weight for HIP-accelerated MTP drafting.
    #[cfg(feature = "hip")]
    fn mtp_hip_shared(&self) -> Option<HipMtpShared> {
        None
    }
    /// VRAM the executor allocates lazily on the first MTP verify (state snapshots, logits).
    #[cfg(feature = "hip")]
    fn mtp_hip_verify_bytes(&self) -> u64 {
        0
    }
    /// Exports one 16-token KV page of a KV layer as f32 in `[K slots][V slots]` order.
    /// Used for disk-backed prefix-cache persistence. `out` must hold `2 * 16 * kv_dim` floats.
    fn export_kv_page(&self, _layer: usize, _page: u32, _kv_dim: usize, _out: &mut [f32]) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("KV page export not implemented for this executor".into()))
    }
    /// Imports a page previously produced by `export_kv_page`.
    fn import_kv_page(&mut self, _layer: usize, _page: u32, _kv_dim: usize, _data: &[f32]) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("KV page import not implemented for this executor".into()))
    }
    /// Processes a precomputed input embedding vector (`[n_embd]`) at position `pos` (for multimodal audio/vision).
    fn forward_embd(&mut self, _embd: &[f32], _pos: usize, _page_table: &[u32], _out: Out) -> Result<(), EngineError> {
        Err(EngineError::Unsupported("forward_embd not implemented for this executor".into()))
    }
    /// Offset between KV slot and RoPE position for every following `forward` (M-RoPE models after an image:
    /// the text continues at `start + max(grid_h, grid_w)` while the image used `n_patches` KV slots).
    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        if delta == 0 {
            Ok(())
        } else {
            Err(EngineError::Unsupported(
                "rope position offset not implemented for this executor".into(),
            ))
        }
    }
    /// One image-patch embedding at KV slot `pos`: `rope` is its (t, h, w) position id (the fourth id is 0) and
    /// `deepstack[k]` is added to the hidden state after decoder layer `k`.
    fn forward_image_embd(
        &mut self,
        _embd: &[f32],
        _deepstack: &[&[f32]],
        _pos: usize,
        _rope: [i32; 3],
        _page_table: &[u32],
        _out: Out,
    ) -> Result<(), EngineError> {
        Err(EngineError::Unsupported(
            "image embeddings are not implemented for this executor".into(),
        ))
    }
    /// Whether the next `forward_image_batch` calls carry audio embeddings: they attend causally even on models
    /// whose image tokens see each other in both directions (`ModelConfig::image_bidirectional`).
    fn set_media_audio(&mut self, _audio: bool) {}
    /// A run of consecutive image patches (KV slots `pos0..`): `embds[i]`, its DeepStack features
    /// `deepstack[i][k]` and RoPE ids `rope[i]`. The default feeds them one by one.
    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        for i in 0..embds.len() {
            let last = i + 1 == embds.len();
            self.forward_image_embd(
                embds[i],
                &deepstack[i],
                pos0 + i,
                rope[i],
                page_table,
                Out {
                    logits: last && out.logits,
                    hidden: last && out.hidden,
                },
            )?;
        }
        Ok(())
    }
    /// Reads a whole prompt with the attention of `ModelConfig::both_ways`, in one batch of at most `both_ways_max`.
    fn forward_both_ways(&mut self, _tokens: &[u32], _page_table: &[u32], _out: Out) -> Result<(), EngineError> {
        Err(EngineError::Unsupported(
            "this backend cannot read a prompt both ways; use Vulkan or the CPU".into(),
        ))
    }
    fn both_ways_max(&self) -> usize {
        usize::MAX
    }
    fn logits(&self) -> &[f32];
    /// Final-norm hidden state of the last forward (when requested).
    fn hidden(&self) -> &[f32];
}

/// Largest speculative-verify batch (drafted tokens + 1) the executors size their buffers for;
/// `None` = the built-in 4. Raised (before the executor is created) only when a draft model is attached.
static MAX_VERIFY_OVERRIDE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn set_max_verify(n: usize) {
    MAX_VERIFY_OVERRIDE.store(n, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn max_verify_override() -> Option<usize> {
    match MAX_VERIFY_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

#[cfg(test)]
mod tests {
    use super::{or_on_cpu, EngineError};

    #[test]
    fn device_loss_is_recognised() {
        assert!(EngineError::Backend("vulkan error: ERROR_DEVICE_LOST".into()).is_device_lost());
        assert!(EngineError::Backend("hipError_t(719): unspecified launch failure".into()).is_device_lost());
        assert!(!EngineError::Backend("vulkan error: ERROR_OUT_OF_DEVICE_MEMORY".into()).is_device_lost());
        assert!(!EngineError::KvExhausted.is_device_lost());
    }

    #[test]
    fn only_a_full_gpu_moves_the_encoder_to_the_cpu() {
        let gpu = |m: &str| Err(EngineError::Backend(format!("vulkan error: {m}")));
        assert_eq!(or_on_cpu("audio", gpu("ERROR_OUT_OF_DEVICE_MEMORY"), || Ok(1)).unwrap(), 1);
        // An error of the CPU encoder is not hidden.
        let r = or_on_cpu::<i32>("audio", gpu("ERROR_OUT_OF_DEVICE_MEMORY"), || {
            Err(EngineError::Context("empty audio".into()))
        });
        assert!(matches!(r, Err(EngineError::Context(_))));
        for m in ["ERROR_DEVICE_LOST", "ERROR_OUT_OF_HOST_MEMORY"] {
            let e = or_on_cpu::<i32>("audio", gpu(m), || panic!("{m} went to the CPU")).unwrap_err();
            assert!(e.to_string().contains(m), "{e}");
        }
        assert_eq!(or_on_cpu("audio", Ok(2), || panic!("a good result went to the CPU")).unwrap(), 2);
    }
}
