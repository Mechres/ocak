//! Prompts with images or audio.

use super::*;

/// Where an image's patch tokens start in the expanded prompt, and which request image it is.
pub(super) struct ImageSpan {
    pub(super) start: usize,
    pub(super) image: usize,
}

/// What `prefill_with_images` leaves besides the executor's state.
#[derive(Default)]
pub(super) struct ImagePrefill {
    /// Start of the last text run and its hidden rows (the last 256; empty ones before), when asked for.
    pub(super) tail: Option<(usize, Vec<Vec<f32>>)>,
    /// The linear state at `snap_at`.
    pub(super) snap: Option<Vec<u8>>,
}

/// Where the last image of an expanded prompt ends (0 without images).
pub(super) fn images_end(spans: &[ImageSpan], images: &[std::sync::Arc<crate::vision::VisionEmbeds>]) -> usize {
    spans.last().map_or(0, |sp| sp.start + images[sp.image].main.len())
}

/// Whether position `p` lies inside an image: past its first patch and before its end.
pub(super) fn inside_image(spans: &[ImageSpan], images: &[std::sync::Arc<crate::vision::VisionEmbeds>], p: usize) -> bool {
    spans.iter().any(|sp| sp.start < p && p < sp.start + images[sp.image].main.len())
}

/// The token that stands for one image in a prompt (expanded to one token per image embedding): Gemma 4
/// `<|image|>` (between `<|image>` and `<image|>`), Gemma 3 `<unused0>` (between `<start_of_image>` and
/// `<end_of_image>`), Qwen-VL `<|image_pad|>` (between `<|vision_start|>` and `<|vision_end|>`),
/// Inkling-2 `<|unused_200054|>` (a message of its own, `<|content_image|>`).
/// The audio placeholder token (expanded to one token per 40 ms of audio): Gemma 4 `<|audio|>` (between `<|audio>`
/// and `<audio|>`), MiniCPM-o `<|audio_pad|>` (one token per 0.1 s). None for models without audio input.
pub fn audio_pad_token(arch: &str) -> Option<&'static str> {
    crate::arch::arch_spec(arch).and_then(|s| s.audio_pad_token)
}

pub fn image_pad_token(arch: &str) -> &'static str {
    crate::arch::arch_spec(arch).map_or("<|image_pad|>", |s| s.image_pad_token)
}

impl NativeEngine {
    /// Greedy decode of `prefix_tokens`, one image (vision-encoder output), `suffix_tokens` (Qwen3-VL).
    /// Image patches take consecutive KV slots; their RoPE ids are (t, h, w) = (p, p + row, p + col) for
    /// start position `p`, and the text after the image continues at `p + max(rows, cols)`.
    pub fn generate_image_greedy(
        &mut self,
        prefix_tokens: &[u32],
        image: &crate::vision::VisionEmbeds,
        suffix_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<String, EngineError> {
        self.exec.reset_recurrent()?;
        let n_img = image.main.len();
        let total_in = prefix_tokens.len() + n_img + suffix_tokens.len();
        if total_in >= self.max_ctx {
            return Err(EngineError::Context(format!(
                "multimodal prompt {total_in} >= max_ctx {}",
                self.max_ctx
            )));
        }
        if image.deepstack.len() != self.cfg.n_deepstack {
            return Err(EngineError::Unsupported(format!(
                "vision encoder gives {} DeepStack taps, decoder expects {}",
                image.deepstack.len(),
                self.cfg.n_deepstack
            )));
        }
        let mut pages = Vec::new();
        let res = self.multimodal_greedy_inner(&mut pages, prefix_tokens, &[], Some(image), suffix_tokens, max_tokens);
        let _ = self.exec.set_rope_delta(0);
        self.pager.release(&pages);
        res
    }

    /// Runs multimodal greedy decode: `prefix_tokens` -> `embds` (audio/vision) -> `suffix_tokens` -> greedy decode.
    pub fn generate_multimodal_greedy(
        &mut self,
        prefix_tokens: &[u32],
        embds: &[Vec<f32>],
        suffix_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<String, EngineError> {
        self.exec.reset_recurrent()?;
        let total_in = prefix_tokens.len() + embds.len() + suffix_tokens.len();
        if total_in >= self.max_ctx {
            return Err(EngineError::Context(format!(
                "multimodal prompt {total_in} >= max_ctx {}",
                self.max_ctx
            )));
        }
        let mut pages = Vec::new();
        let res = self.multimodal_greedy_inner(&mut pages, prefix_tokens, embds, None, suffix_tokens, max_tokens);
        self.pager.release(&pages);
        res
    }

    fn multimodal_greedy_inner(
        &mut self,
        pages: &mut Vec<u32>,
        prefix_tokens: &[u32],
        embds: &[Vec<f32>],
        image: Option<&crate::vision::VisionEmbeds>,
        suffix_tokens: &[u32],
        max_tokens: usize,
    ) -> Result<String, EngineError> {
        let mut pos = 0usize;
        for &tok in prefix_tokens {
            ensure_page(&mut self.pager, pages, pos)?;
            self.exec.forward(
                tok,
                pos,
                pages,
                Out {
                    logits: false,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        // Audio rows are causal with plain positions: one batch, or one by one on executors without batches.
        let zeros = vec![0f32; self.cfg.n_embd];
        let ds = vec![vec![zeros.as_slice(); self.cfg.n_deepstack]; embds.len()];
        let rows: Vec<&[f32]> = embds.iter().map(|e| e.as_slice()).collect();
        let rope: Vec<[i32; 3]> = (pos..pos + embds.len()).map(|p| [p as i32; 3]).collect();
        for p in pos..pos + embds.len() {
            ensure_page(&mut self.pager, pages, p)?;
        }
        let out = Out {
            logits: false,
            hidden: false,
        };
        self.exec.set_media_audio(true);
        let batch = match embds.is_empty() {
            true => Ok(()),
            false => self.exec.forward_image_batch(&rows, &ds, pos, &rope, pages, out),
        };
        self.exec.set_media_audio(false);
        let one_by_one = match batch {
            Ok(()) => {
                pos += embds.len();
                &[]
            }
            Err(EngineError::Unsupported(_)) => embds,
            Err(e) => return Err(e),
        };
        for emb in one_by_one {
            ensure_page(&mut self.pager, pages, pos)?;
            self.exec.forward_embd(
                emb,
                pos,
                pages,
                Out {
                    logits: false,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        if let Some(img) = image {
            let start = pos as i64;
            for (i, emb) in img.main.iter().enumerate() {
                ensure_page(&mut self.pager, pages, pos)?;
                let ds: Vec<&[f32]> = img.deepstack.iter().map(|t| t[i].as_slice()).collect();
                let rope = img.rope_at(start, i);
                self.exec.forward_image_embd(
                    emb,
                    &ds,
                    pos,
                    rope,
                    pages,
                    Out {
                        logits: false,
                        hidden: false,
                    },
                )?;
                pos += 1;
            }
            self.exec.set_rope_delta(img.advance() - img.main.len() as i64)?;
        }
        for (i, &tok) in suffix_tokens.iter().enumerate() {
            ensure_page(&mut self.pager, pages, pos)?;
            let is_last = i + 1 == suffix_tokens.len();
            self.exec.forward(
                tok,
                pos,
                pages,
                Out {
                    logits: is_last,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        let mut detok = IncrementalDetokenizer::new();
        let mut text = String::new();
        for step in 0..max_tokens {
            let next_tok = self
                .exec
                .logits()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            if self.tokenizer.is_eog(next_tok) {
                break;
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            text.push_str(&detok.push(bytes));
            if step + 1 == max_tokens || pos >= self.max_ctx {
                break;
            }
            ensure_page(&mut self.pager, pages, pos)?;
            self.exec.forward(
                next_tok,
                pos,
                pages,
                Out {
                    logits: true,
                    hidden: false,
                },
            )?;
            pos += 1;
        }
        text.push_str(&detok.flush());
        Ok(text)
    }
    /// Finds the reusable cached prefix for `tokens`: returns `(cached_tokens, pages)` with the
    /// executor's recurrent state already positioned after `cached_tokens` tokens.
    /// Replaces every `<|image_pad|>` marker by one token per image patch and returns where each image sits.
    pub(super) fn expand_image_tokens(
        &self,
        tokens: &mut Vec<u32>,
        images: &[std::sync::Arc<crate::vision::VisionEmbeds>],
    ) -> Result<Vec<ImageSpan>, EngineError> {
        // Models with an executor of their own cannot take images, except these.
        let linear = self.cfg.image_linear_positions();
        if (self.cfg.rope_sections.is_none() && !linear)
            || (self.cfg.is_hybrid && !matches!(self.cfg.arch.as_str(), "qwen4exp" | "qwen35" | "qwen35moe" | "inkling2_loop"))
        {
            return Err(EngineError::Unsupported("this model does not take image input".into()));
        }
        // MiniCPM's pictures (same architectures as Qwen3.5) stand for their own first token.
        let pad_name = match images.iter().any(|i| i.canvas.is_some()) {
            true => crate::vision_minicpm::IMAGE_TOKEN,
            false => image_pad_token(&self.cfg.arch),
        };
        let pad = self
            .tokenizer
            .token_id(pad_name)
            .ok_or_else(|| EngineError::Unsupported(format!("model has no {pad_name} token")))?;
        // Audio clips stand for the audio placeholder (Gemma 4), in prompt order with the images.
        let audio_pad = audio_pad_token(&self.cfg.arch).and_then(|n| self.tokenizer.token_id(n));
        if images.iter().any(|i| i.audio) && audio_pad.is_none() {
            return Err(EngineError::Unsupported("this model does not take audio input".into()));
        }
        let is_marker = |t: u32| t == pad || Some(t) == audio_pad;
        let n_markers = tokens.iter().filter(|&&t| is_marker(t)).count();
        if n_markers != images.len() {
            return Err(EngineError::Context(format!(
                "{n_markers} media markers in the prompt for {} images / audio clips",
                images.len()
            )));
        }
        if let Some(bad) = images.iter().find(|i| i.deepstack.len() != self.cfg.n_deepstack) {
            return Err(EngineError::Unsupported(format!(
                "vision encoder gives {} DeepStack taps, decoder expects {}",
                bad.deepstack.len(),
                self.cfg.n_deepstack
            )));
        }
        let mut out = Vec::with_capacity(tokens.len() + images.iter().map(|i| i.main.len()).sum::<usize>());
        let mut spans = Vec::new();
        let mut k = 0;
        for &t in tokens.iter() {
            if is_marker(t) {
                if images[k].audio != (t != pad) {
                    return Err(EngineError::Context("images and audio clips are not in prompt order".into()));
                }
                spans.push(ImageSpan {
                    start: out.len(),
                    image: k,
                });
                out.extend(std::iter::repeat_n(t, images[k].main.len()));
                k += 1;
            } else {
                out.push(t);
            }
        }
        if out.len() >= self.max_ctx {
            return Err(EngineError::Context(format!(
                "prompt with images is {} tokens, the context window is {}",
                out.len(),
                self.max_ctx
            )));
        }
        *tokens = out;
        Ok(spans)
    }

    /// Cache keys of an expanded image prompt (see `generate_impl`).
    pub(super) fn image_cache_keys(
        &self,
        tokens: &[u32],
        spans: &[ImageSpan],
        images: &[std::sync::Arc<crate::vision::VisionEmbeds>],
    ) -> Vec<u32> {
        let mut keys = tokens.to_vec();
        let base = self.cfg.n_vocab as u32 + 1;
        for sp in spans {
            let img = &images[sp.image];
            for i in 0..img.main.len() {
                // splitmix64 of (image hash, patch index) folded into 31 bits above the vocabulary
                let mut z = img.key ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                keys[sp.start + i] = base + (z as u32 & 0x3fff_ffff);
            }
        }
        keys
    }

    /// Prefill from position `from` (earlier positions come from the prefix cache) for a prompt with images:
    /// text runs go through `forward_batch`, image patches one by one with their (t, h, w) RoPE ids and DeepStack
    /// features. After an image the RoPE position falls behind the KV slot by `patches - max(rows, cols)`; the
    /// total offset stays in the executor for the decode steps. `snap_at`, a position inside the last text run, splits
    /// that run to export the linear state there.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        spans: &[ImageSpan],
        images: &[std::sync::Arc<crate::vision::VisionEmbeds>],
        pages: &[u32],
        from: usize,
        want_hidden: bool,
        snap_at: Option<usize>,
    ) -> Result<ImagePrefill, EngineError> {
        let n = tokens.len();
        let mut done = ImagePrefill::default();
        let len_of = |sp: &ImageSpan| images[sp.image].main.len();
        // Gemma: every image token takes its own plain RoPE position, so there is no offset.
        let linear = self.cfg.image_linear_positions();
        // RoPE offset in effect at a position: images that end at or before it.
        let delta_at = |p: usize| -> i64 {
            if linear {
                return 0;
            }
            spans
                .iter()
                .filter(|sp| sp.start + len_of(sp) <= p)
                .map(|sp| images[sp.image].advance() - len_of(sp) as i64)
                .sum()
        };
        let mut pos = from;
        while pos < n {
            if let Some(sp) = spans.iter().find(|sp| sp.start <= pos && pos < sp.start + len_of(sp)) {
                let img = &images[sp.image];
                let start = sp.start as i64 + delta_at(sp.start);
                let range = (pos - sp.start)..img.main.len();
                // Muse Glimmer RMS-normalises every input row, image embeddings included (the executors apply the
                // norm only after a token lookup).
                let normed: Vec<Vec<f32>> = if self.cfg.embd_norm {
                    let eps = self.cfg.eps;
                    range
                        .clone()
                        .map(|i| {
                            let r = &img.main[i];
                            let ms = r.iter().map(|v| v * v).sum::<f32>() / r.len().max(1) as f32;
                            let inv = 1.0 / (ms + eps).sqrt();
                            r.iter().map(|v| v * inv).collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let embds: Vec<&[f32]> = if self.cfg.embd_norm {
                    normed.iter().map(|v| v.as_slice()).collect()
                } else {
                    range.clone().map(|i| img.main[i].as_slice()).collect()
                };
                let ds: Vec<Vec<&[f32]>> = range
                    .clone()
                    .map(|i| img.deepstack.iter().map(|t| t[i].as_slice()).collect())
                    .collect();
                let rope: Vec<[i32; 3]> = range
                    .map(|i| {
                        if linear {
                            let p = (sp.start + i) as i32;
                            [p, p, p]
                        } else {
                            img.rope_at(start, i)
                        }
                    })
                    .collect();
                let last = sp.start + img.main.len() == n;
                self.exec.set_media_audio(img.audio);
                let r = self.exec.forward_image_batch(
                    &embds,
                    &ds,
                    pos,
                    &rope,
                    pages,
                    Out {
                        logits: last,
                        hidden: last && want_hidden,
                    },
                );
                self.exec.set_media_audio(false);
                r?;
                pos = sp.start + img.main.len();
            } else {
                let end = spans.iter().map(|sp| sp.start).find(|&s| s > pos).unwrap_or(n);
                self.exec.set_rope_delta(delta_at(pos))?;
                let stop = snap_at.filter(|&k| end == n && pos < k && k < end).unwrap_or(end);
                if want_hidden && end == n && end - pos >= 2 {
                    // The last text run: its hidden states warm the MTP drafter (and the last one is the drafter's input).
                    let rows = self.exec.forward_batch_collect_hiddens_tail(&tokens[pos..stop], pos, pages, 256)?;
                    done.tail.get_or_insert((pos, Vec::new())).1.extend(rows);
                } else {
                    self.exec.forward_batch(
                        &tokens[pos..stop],
                        pos,
                        pages,
                        Out {
                            logits: stop == n,
                            hidden: want_hidden && stop == n,
                        },
                    )?;
                }
                if stop < end {
                    done.snap = self.exec.export_linear_state()?;
                }
                pos = stop;
            }
        }
        self.exec.set_rope_delta(delta_at(n))?;
        Ok(done)
    }
}
