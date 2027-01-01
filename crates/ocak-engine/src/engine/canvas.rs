//! The generation loop of models that write a canvas of tokens at once (`crate::canvas`).

use super::*;
use crate::canvas::Denoiser;

impl NativeEngine {
    /// What a canvas cannot do, because its tokens are not chosen one after another.
    pub(super) fn check_canvas_request(req: &GenRequest) -> Result<(), EngineError> {
        let what = if req.json_mode {
            "JSON output"
        } else if req.logprobs.is_some() {
            "log-probabilities"
        } else if !req.images.is_empty() {
            "images"
        } else if req.hiddens.is_some() {
            "speech"
        } else {
            return Ok(());
        };
        Err(EngineError::Input(format!(
            "this model writes blocks of text by diffusion, without {what}"
        )))
    }

    /// `decode_solo` for a canvas model.
    pub(super) fn decode_canvas<F>(&mut self, req: &GenRequest, st: SoloState, on_chunk: F) -> Result<GenResult, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        let mut pages = st.pages.clone();
        let r = self.write_canvases(req, st, &mut pages, on_chunk);
        self.pager.release(&pages);
        r
    }

    fn write_canvases<F>(
        &mut self,
        req: &GenRequest,
        st: SoloState,
        pages: &mut Vec<u32>,
        mut on_chunk: F,
    ) -> Result<GenResult, EngineError>
    where
        F: FnMut(u32, &str, &[TokenLogprob]) -> bool,
    {
        let SoloState {
            mut tokens,
            mut eval_len,
            mut detok,
            mut stopf,
            mut gen_tokens,
            mut full_text,
            t_dec,
            ..
        } = st;
        let Some(c) = self.cfg.canvas.clone() else {
            return Err(EngineError::Unsupported("the model has no canvas".into()));
        };
        // The temperatures of the steps belong to the model; a request for temperature 0 gets the same answer every time.
        let mut rng = if req.sampler.temperature > 0.0 { st.sampler.state() } else { 0 };
        let mut finish = FinishReason::Length;
        // One past the last position written to the KV cache.
        let mut written = eval_len;
        'gen: while gen_tokens.len() < req.max_tokens && tokens.len() + c.len <= self.max_ctx {
            let pos = tokens.len();
            ensure_page(&mut self.pager, pages, pos + c.len - 1)?;
            if eval_len < pos {
                let none = Out {
                    logits: false,
                    hidden: false,
                };
                self.exec.forward_batch(&tokens[eval_len..], eval_len, pages, none)?;
                eval_len = pos;
            }
            written = pos + c.len;
            let t0 = Instant::now();
            let mut d = Denoiser::new(&c, self.cfg.n_vocab, &mut rng);
            let text = loop {
                let guess = self.exec.denoise(&d.step(pos), pages)?;
                if let Some(text) = d.update(guess) {
                    break text;
                }
                // A canvas can take many seconds.
                if !on_chunk(0, "", &[]) {
                    break 'gen;
                }
            };
            if Self::live_stats_enabled() {
                let n = text.iter().take_while(|&&t| !self.tokenizer.is_eog(t)).count();
                let s = t0.elapsed().as_secs_f64();
                eprintln!("[speed] canvas: {n} tok in {} steps, {s:.2}s = {:.1} tok/s", d.steps, n as f64 / s);
            }
            for tok in text {
                if self.tokenizer.is_eog(tok) {
                    finish = FinishReason::Stop;
                    break 'gen;
                }
                tokens.push(tok);
                gen_tokens.push(tok);
                let (out, stop) = stopf.push(&detok.push_token(tok, self.tokenizer.token_bytes_ref(tok)));
                full_text.push_str(&out);
                if stop {
                    finish = FinishReason::Stop;
                }
                if (!out.is_empty() && !on_chunk(tok, &out, &[])) || stop || gen_tokens.len() >= req.max_tokens {
                    break 'gen;
                }
            }
        }
        if !stopf.stopped() {
            let (mut tail, _) = stopf.push(&detok.flush());
            tail.push_str(&stopf.flush());
            if !tail.is_empty() {
                full_text.push_str(&tail);
                let _ = on_chunk(0, &tail, &[]);
            }
        }
        let kept = &tokens[..eval_len];
        self.pager.insert_prefix(kept, pages);
        if let (Some(l), Some((_, leases))) = (self.swa_solo.take(), &mut self.swa) {
            leases.retain_written(l, kept.to_vec(), written);
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let rate = |n: usize, ms: f64| if ms > 0.0 { n as f64 / (ms / 1000.0) } else { 0.0 };
        Ok(GenResult {
            timings: Timings {
                prompt_n: st.prompt_len,
                cache_n: st.cache_n,
                prompt_ms: st.prompt_ms,
                prompt_per_second: rate(st.prefill_eval_n, st.prompt_ms),
                predicted_n: gen_tokens.len(),
                predicted_ms: dec_ms,
                predicted_per_second: rate(gen_tokens.len(), dec_ms),
                mtp_drafted: 0,
                mtp_accepted: 0,
            },
            text: full_text,
            tokens: gen_tokens,
            logprobs: Vec::new(),
            finish_reason: finish,
            stop_sequence: stopf.matched().map(str::to_string),
        })
    }
}
