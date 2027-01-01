//! Drafting: a draft model, the DFlash and MTP heads, and how many tokens they propose.

use super::*;

/// Drafted tokens per verify step with a draft model (`OCAK_DRAFT_TOKENS`, default 5, 1..=12; longer verify passes stop being free).
pub(super) fn draft_tokens_per_step() -> usize {
    std::env::var("OCAK_DRAFT_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5)
        .clamp(1, 12)
}

/// Tokens an MTP head drafts per step (`OCAK_MTP_DRAFTS`, default 2), at most `most`. The verify may hold more, for copies.
pub(super) fn mtp_drafts(most: usize) -> usize {
    std::env::var("OCAK_MTP_DRAFTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, most)
}

/// Loads the model named by `OCAK_DRAFT_MODEL` as a speculative-decoding draft for a target with
/// `target_tok`. `None` (with a message) when it is unset, cannot be loaded, or its vocabulary differs.
pub(super) fn load_draft_model(choice: &DraftChoice, target_tok: &Tokenizer, opts: &EngineOptions) -> Option<Box<NativeEngine>> {
    let (path, from) = match choice {
        DraftChoice::Model { path, .. } => (path.clone(), "draft-model"),
        DraftChoice::FromEnv => (
            PathBuf::from(std::env::var("OCAK_DRAFT_MODEL").ok().filter(|s| !s.is_empty())?),
            "OCAK_DRAFT_MODEL",
        ),
        DraftChoice::Off => return None,
    };
    match build_draft_model(&path, target_tok, opts) {
        Ok(d) => {
            eprintln!("ocak: draft model {} attached", path.display());
            Some(d)
        }
        Err(e) => {
            eprintln!("ocak: {from}={} ignored: {e}", path.display());
            None
        }
    }
}

/// Loads `path` as a draft for a target with `target_tok`; fails when its vocabulary is not a prefix
/// of the target's (its token ids must mean the same to the target).
fn build_draft_model(path: &Path, target_tok: &Tokenizer, opts: &EngineOptions) -> Result<Box<NativeEngine>, EngineError> {
    let d_opts = EngineOptions {
        backend: opts.backend,
        max_ctx: opts.max_ctx,
        kv_pages: opts.kv_pages,
    };
    let mut d = NativeEngine::load_with(path, d_opts, DraftChoice::Off, true)?;
    if !target_tok.accepts_draft_vocab(&d.tokenizer) {
        return Err(EngineError::Unsupported(
            "the draft model's vocabulary is not a prefix of the target model's".into(),
        ));
    }
    // The draft only proposes tokens: no speculation of its own.
    d.mtp = None;
    d.prompt_lookup = false;
    d.draft = None;
    Ok(Box::new(d))
}

pub(super) fn load_foreign_mtp(path: &str, cfg: &ModelConfig, max_ctx: usize) -> Result<crate::mtp::MtpDrafter, EngineError> {
    let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
    let other = ModelConfig::from_gguf(&g)?;
    if other.arch != cfg.arch || other.n_embd != cfg.n_embd || other.n_layer != cfg.n_layer || other.n_vocab != cfg.n_vocab {
        return Err(EngineError::Unsupported(format!(
            "model mismatch (arch {} / {}, n_embd {} / {}, n_layer {} / {}, n_vocab {} / {})",
            other.arch, cfg.arch, other.n_embd, cfg.n_embd, other.n_layer, cfg.n_layer, other.n_vocab, cfg.n_vocab
        )));
    }
    crate::mtp::MtpDrafter::try_load(g, cfg.clone(), max_ctx)?
        .ok_or_else(|| EngineError::Unsupported("no NextN MTP layer in that file".into()))
}

impl NativeEngine {
    /// Greedy continuation of `ctx` (already tokenized, special tokens included) by up to `k` tokens, for
    /// use as speculative drafts. The draft model's prefix cache keeps the KV of everything it has seen, so
    /// repeated calls over a growing context only evaluate the new tokens. Empty on any error.
    pub(super) fn draft_tokens(&mut self, ctx: &[u32], k: usize) -> Vec<u32> {
        let req = GenRequest {
            prompt: "".into(),
            parse_special: false,
            max_tokens: k,
            sampler: SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
        };
        let _ = self.exec.set_rope_delta(0);
        self.generate_impl(&req, Some(ctx), |_, _, _| true, None)
            .map(|g| self.finished(g))
            .map(|r| r.tokens)
            .unwrap_or_default()
    }

    /// Attaches `path` as a draft model after loading (same effect as `OCAK_DRAFT_MODEL` at load, but
    /// the verify capacity is whatever the executor already has, and the draft loads after the target
    /// has taken its VRAM). Not supported on hybrid models or when the vocabularies are incompatible.
    pub fn attach_draft_model(&mut self, path: impl AsRef<Path>, opts: EngineOptions) -> Result<(), EngineError> {
        if self.cfg.is_hybrid {
            return Err(EngineError::Unsupported("draft models on hybrid (recurrent) models".into()));
        }
        if self.verify_cap == 0 {
            return Err(EngineError::Unsupported("this model has no speculative-verify capacity".into()));
        }
        let d = build_draft_model(path.as_ref(), &self.tokenizer, &opts)?;
        self.draft_cap = LOOKUP_MAX_DRAFTS.max(draft_tokens_per_step()).min(self.verify_cap);
        self.draft = Some(d);
        Ok(())
    }

    /// Detaches the draft model (if any).
    pub fn detach_draft_model(&mut self) {
        self.draft = None;
    }
    /// Feeds several pairs to the MTP drafter from slot `pos` on; returns how many it took.
    pub(super) fn warm_mtp(&mut self, hs: &[Vec<f32>], toks: &[u32], pos: usize) -> usize {
        let taken = match self.mtp.as_mut() {
            Some(m) => m.warmup_kv_batch(hs, toks, pos),
            None if self.native_mtp => self.exec.mtp_warm(hs, toks, pos),
            None => Ok(0),
        };
        taken.unwrap_or(0)
    }

    /// Draft for the pair (`h`, `tok`) at drafter slot `pos` (the drafter's own or the executor's).
    pub(super) fn dr_draft(&mut self, h: &[f32], tok: u32, pos: usize) -> Option<u32> {
        if let Some(m) = self.mtp.as_mut() {
            m.draft_token(h, tok, pos).ok().filter(|&t| t != NO_TOKEN)
        } else if self.native_mtp {
            self.exec.mtp_draft(Some(h), tok, pos).ok().filter(|&t| t != NO_TOKEN)
        } else {
            None
        }
    }

    /// Next chained draft from the previous draft's own state.
    pub(super) fn dr_chain(&mut self, tok: u32, pos: usize) -> Option<u32> {
        if let Some(m) = self.mtp.as_mut() {
            m.draft_token_chain(tok, pos).ok().filter(|&t| t != NO_TOKEN)
        } else if self.native_mtp {
            self.exec.mtp_draft(None, tok, pos).ok().filter(|&t| t != NO_TOKEN)
        } else {
            None
        }
    }

    /// Feeds the pairs of a copied passage to the drafter from slot `pos` on; returns the next free slot.
    pub(super) fn dr_catch_up(&mut self, due: &mut Vec<(Vec<f32>, u32)>, pos: usize) -> usize {
        let (hs, toks): (Vec<_>, Vec<_>) = due.drain(..).unzip();
        if toks.is_empty() {
            return pos;
        }
        pos + self.warm_mtp(&hs, &toks, pos)
    }

    /// Whether the last draft is likely enough to verify; `so_far` is the probability of the step's drafts together.
    pub(super) fn dr_sure(&self, so_far: &mut f32) -> bool {
        self.mtp.as_ref().is_none_or(|m| m.sure(so_far))
    }

    /// Feeds one accepted pair to the drafter's KV; true when it was taken.
    pub(super) fn dr_warm(&mut self, h: &[f32], tok: u32, pos: usize) -> bool {
        if let Some(m) = self.mtp.as_mut() {
            m.warmup_kv(h, tok, pos).is_ok()
        } else if self.native_mtp {
            self.exec.mtp_warm(&[h.to_vec()], &[tok], pos).is_ok_and(|n| n == 1)
        } else {
            false
        }
    }
}
