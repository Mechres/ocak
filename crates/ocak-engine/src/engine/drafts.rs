//! Drafting: a draft model, the DFlash and MTP heads, and how many tokens they propose.

use super::*;

/// Exact-token stateful drafting session kept inside a draft `NativeEngine` so consecutive
/// speculative steps reuse exact KV positions (without re-evaluating 1..15 tail tokens in an
/// incomplete 16-token radix page) and exact recurrent snapshots for hybrid draft models.
#[derive(Default)]
pub(super) struct DraftSession {
    tokens: Vec<u32>,
    pages: Vec<u32>,
    rec_snaps: Vec<(usize, Vec<u8>)>,
}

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

/// Backend for the draft model (`OCAK_DRAFT_BACKEND=cpu|vulkan|hip|auto`). Unset / `auto` keeps the
/// target model's backend. Running a small draft model on `cpu` leaves GPU VRAM free for the target
/// model and lets CPU drafting pair with GPU verification on low-VRAM / APU hosts.
fn draft_backend(target: BackendKind) -> BackendKind {
    match std::env::var("OCAK_DRAFT_BACKEND")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("cpu") => BackendKind::CpuAvx2,
        Some("vulkan" | "vk") => BackendKind::Vulkan,
        #[cfg(feature = "hip")]
        Some("hip" | "rocm") => BackendKind::Hip,
        _ => target,
    }
}

/// Optional CPU thread cap for a CPU draft model (`OCAK_DRAFT_CPU_THREADS=N`), useful on 15W-class
/// laptops so CPU drafting does not steal STAPM thermal budget from the integrated GPU.
fn build_draft_cpu_pool(backend: BackendKind) -> Option<rayon::ThreadPool> {
    if backend != BackendKind::CpuAvx2 {
        return None;
    }
    let n = std::env::var("OCAK_DRAFT_CPU_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)?;
    rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()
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
            eprintln!("ocak: draft model {} attached ({})", path.display(), d.backend_name);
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
    let backend = draft_backend(opts.backend);
    let d_opts = EngineOptions {
        backend,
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
    d.draft_cpu_pool = build_draft_cpu_pool(backend);
    Ok(Box::new(d))
}

fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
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
    fn forward_one_argmax(&mut self, tok: u32, pos: usize, pages: &[u32]) -> Result<u32, EngineError> {
        if let Some(id) = self.exec.forward_argmax(tok, pos, pages)? {
            return Ok(id);
        }
        self.exec.forward(
            tok,
            pos,
            pages,
            Out {
                logits: true,
                hidden: false,
            },
        )?;
        Ok(argmax_logits(self.exec.logits()))
    }

    fn draft_tokens_fast(&mut self, ctx: &[u32], k: usize) -> Result<Vec<u32>, EngineError> {
        if ctx.is_empty() || k == 0 || ctx.len() >= self.max_ctx {
            return Ok(Vec::new());
        }
        let _ = self.exec.set_rope_delta(0);
        let mut sess = self.draft_session.take().unwrap_or_default();
        let lcp = sess.tokens.iter().zip(ctx.iter()).take_while(|(a, b)| a == b).count();
        let max_resume = lcp.min(ctx.len() - 1);
        let resume_pos = if self.cfg.is_hybrid {
            if let Some(idx) = sess.rec_snaps.iter().rposition(|(p, _)| *p <= max_resume) {
                let (pos, bytes) = &sess.rec_snaps[idx];
                if self.exec.import_recurrent(bytes)? {
                    *pos
                } else {
                    self.exec.reset_recurrent()?;
                    0
                }
            } else {
                self.exec.reset_recurrent()?;
                0
            }
        } else {
            max_resume
        };
        if resume_pos == 0 {
            self.pager.release(&sess.pages);
            sess.pages.clear();
            sess.tokens.clear();
            sess.rec_snaps.clear();
        } else {
            sess.tokens.truncate(resume_pos);
            sess.rec_snaps.retain(|(p, _)| *p <= resume_pos);
        }
        let end_pos = (ctx.len() + k - 1).min(self.max_ctx - 1);
        if let Err(e) = ensure_page(&mut self.pager, &mut sess.pages, end_pos) {
            self.pager.release(&sess.pages);
            return Err(e);
        }
        let tail = &ctx[resume_pos..];
        if tail.len() > 1 {
            let chunk = self.exec.prefill_chunk_tokens().max(1);
            let prefill = &tail[..tail.len() - 1];
            let mut off = 0usize;
            while off < prefill.len() {
                let n = (prefill.len() - off).min(chunk);
                if let Err(e) = self.exec.forward_batch(
                    &prefill[off..off + n],
                    resume_pos + off,
                    &sess.pages,
                    Out {
                        logits: false,
                        hidden: false,
                    },
                ) {
                    self.pager.release(&sess.pages);
                    return Err(e);
                }
                off += n;
            }
        }
        let last_pos = ctx.len() - 1;
        let first = match self.forward_one_argmax(ctx[last_pos], last_pos, &sess.pages) {
            Ok(id) => id,
            Err(e) => {
                self.pager.release(&sess.pages);
                return Err(e);
            }
        };
        sess.tokens.extend_from_slice(tail);
        if self.cfg.is_hybrid {
            if let Ok(Some(bytes)) = self.exec.export_recurrent() {
                sess.rec_snaps.push((ctx.len(), bytes));
            }
        }
        let mut out = Vec::with_capacity(k);
        out.push(first);
        let mut cur = first;
        for step in 1..k {
            let pos = ctx.len() + step - 1;
            if pos >= self.max_ctx {
                break;
            }
            let next = match self.forward_one_argmax(cur, pos, &sess.pages) {
                Ok(id) => id,
                Err(e) => {
                    self.pager.release(&sess.pages);
                    return Err(e);
                }
            };
            sess.tokens.push(cur);
            if self.cfg.is_hybrid {
                if let Ok(Some(bytes)) = self.exec.export_recurrent() {
                    sess.rec_snaps.push((pos + 1, bytes));
                }
            }
            out.push(next);
            cur = next;
        }
        let keep = k + 4;
        if sess.rec_snaps.len() > keep {
            let drop_n = sess.rec_snaps.len() - keep;
            sess.rec_snaps.drain(..drop_n);
        }
        self.draft_session = Some(sess);
        Ok(out)
    }

    /// Greedy continuation of `ctx` (already tokenized, special tokens included) by up to `k` tokens, for
    /// use as speculative drafts. Uses exact-token stateful KV/recurrent caching whenever possible so
    /// consecutive verify steps only evaluate newly committed tokens; falls back to `generate_impl`.
    pub(super) fn draft_tokens(&mut self, ctx: &[u32], k: usize) -> Vec<u32> {
        let fast_ok = self.swa.is_none() && !self.cfg.spec().custom_exec && (!self.cfg.is_hybrid || self.exec.supports_recurrent_export());
        let pool = self.draft_cpu_pool.take();
        let res = if let Some(ref p) = pool {
            ocak_cpu::pool::install(p, || self.draft_tokens_inner(ctx, k, fast_ok))
        } else {
            self.draft_tokens_inner(ctx, k, fast_ok)
        };
        self.draft_cpu_pool = pool;
        res
    }

    fn draft_tokens_inner(&mut self, ctx: &[u32], k: usize, fast_ok: bool) -> Vec<u32> {
        if fast_ok {
            if let Ok(v) = self.draft_tokens_fast(ctx, k) {
                return v;
            }
        }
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
    /// has taken its VRAM). Fails when the executor has no verify capacity or vocabularies differ.
    pub fn attach_draft_model(&mut self, path: impl AsRef<Path>, opts: EngineOptions) -> Result<(), EngineError> {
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
