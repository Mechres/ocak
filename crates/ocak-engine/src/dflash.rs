//! DFlash / DFlash-2 speculative block-diffusion drafter on Vulkan.
//!
//! Shares the target model's `VkContext`, `token_embd`, and `output` (LM head) weights so no large
//! embedding or vocabulary tables are duplicated. When free VRAM is tight (e.g. a 14.6 GiB target on a
//! 12 GB card), DFlash weights are placed in host-visible GTT so zero target layers are evicted from VRAM.
//!
//! References: `llama.cpp/src/models/dflash.cpp` and `dflash2.cpp`.

use std::path::Path;
use std::sync::Arc;

use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};
use ocak_vk::{Buffer, VkContext, WType};
use rayon::prelude::*;

use crate::exec::EngineError;

const INJECT_CHUNK: usize = 64;

struct Wt {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
}

struct DFlashLayer {
    attn_norm: Buffer,
    attn_conv_base: Option<Buffer>,
    attn_conv_proj: Option<Wt>,
    wq: Wt,
    wk: Wt,
    wv: Wt,
    wo: Wt,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    ffn_norm: Buffer,
    ffn_conv_base: Option<Buffer>,
    ffn_conv_proj: Option<Wt>,
    w_gate: Wt,
    w_up: Wt,
    w_down: Wt,
    k_cache: Buffer,
    v_cache: Buffer,
}

struct DFlash2Selector {
    hidden: Wt,
    prev_ti: TensorInfo,
    next_ti: TensorInfo,
    rank: usize,
    top_k: usize,
}

pub struct DFlashDrafter {
    /// Decides step by step whether drafting pays; keeps what it learned from one turn to the next.
    pub(crate) gate: DraftGate,
    g: Arc<GgufFile>,
    ctx: Arc<VkContext>,
    /// Target model's shared token embedding and LM head weights.
    tok_embd: (Arc<Buffer>, WType, u32, u32),
    lm_head: (Arc<Buffer>, WType, u32, u32),

    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    rope_base: f32,
    eps: f32,
    block_size: usize,
    conv_kernel: usize,
    conv_group: usize,
    mask_token_id: u32,
    target_layers: Vec<usize>,
    sliding_window: usize,
    ring_cap: usize,

    fc: Wt,
    enc_norm: Buffer,
    output_norm: Buffer,
    dummy_factors: Buffer,
    layers: Vec<DFlashLayer>,
    selector: Option<DFlash2Selector>,

    // Scratch buffers (sized for max(block_size, INJECT_CHUNK))
    feat_buf: Buffer,
    x: Buffer,
    xn: Buffer,
    conv_dyn: Buffer,
    conv_out: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    proj_out: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    act_buf: Buffer,
    sel_gate_buf: Option<Buffer>,
    logits_buf: Buffer,
    topk_ids_buf: Buffer,
    topk_vals_buf: Buffer,

    /// Next KV position expected by the ring cache (0 after reset).
    ctx_pos: usize,
    /// Drafts end before a token that the drafter gives less than this chance of being reached and kept (0 = never).
    min_likely: f32,
    /// Most tokens per draft.
    draft_cap: usize,
    /// Number of valid cached context positions (capped at `sliding_window`).
    ctx_len: usize,
    /// Exact token sequence whose features are stored in the ring cache (for multi-turn prefix reuse).
    cached_tokens: Vec<u32>,
    /// RNG state for probabilistic DFlash-2 drafting (`temp > 0`).
    rng_state: u64,
}

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn req_t<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name)
        .ok_or_else(|| EngineError::Unsupported(format!("dflash: missing tensor {name}")))
}

fn upload_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Buffer, EngineError> {
    let ti = req_t(g, name)?;
    let v = g.tensor_to_f32(ti);
    let bytes: &[u8] = bytemuck::cast_slice(&v);
    let buf = ctx.create_device_buffer(bytes.len().max(4) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytes).map_err(be)?;
    Ok(buf)
}

fn upload_opt_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Option<Buffer>, EngineError> {
    match g.tensor(name) {
        Some(_) => Ok(Some(upload_f32(ctx, g, name)?)),
        None => Ok(None),
    }
}

fn upload_wt(ctx: &Arc<VkContext>, g: &GgufFile, name: &str, gtt: bool) -> Result<Wt, EngineError> {
    let ti = req_t(g, name)?;
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let buf = if gtt {
        ctx.create_gtt_buffer_from_slice(raw)
    } else {
        match ctx.create_device_buffer(raw.len().max(4) as u64) {
            Ok(b) => {
                ctx.upload(&b, 0, raw).map_err(be)?;
                Ok(b)
            }
            Err(_) => ctx.create_gtt_buffer_from_slice(raw),
        }
    }
    .map_err(be)?;
    Ok(Wt {
        buf,
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
    })
}

fn upload_opt_wt(ctx: &Arc<VkContext>, g: &GgufFile, name: &str, gtt: bool) -> Result<Option<Wt>, EngineError> {
    match g.tensor(name) {
        Some(_) => Ok(Some(upload_wt(ctx, g, name, gtt)?)),
        None => Ok(None),
    }
}

impl DFlashDrafter {
    /// Try to discover a `dflash-*.gguf` sibling next to `model_path` (or via `OCAK_DFLASH_MODEL`),
    /// and load it if it matches the target model's embedding dimension and vocabulary.
    pub fn try_load(
        model_path: &Path,
        target_n_embd: usize,
        target_n_vocab: usize,
        target_n_layer: usize,
        shared: (Arc<VkContext>, Arc<Buffer>, WType, u32, u32, Arc<Buffer>, WType, u32, u32),
    ) -> Option<Self> {
        if std::env::var("OCAK_DFLASH").is_ok_and(|v| v == "0") {
            return None;
        }
        let dflash_path = if let Ok(p) = std::env::var("OCAK_DFLASH_MODEL") {
            let pb = std::path::PathBuf::from(p);
            if pb.exists() {
                pb
            } else {
                return None;
            }
        } else {
            find_dflash_sibling(model_path)?
        };
        let g = match GgufFile::open(&dflash_path) {
            Ok(g) => Arc::new(g),
            Err(e) => {
                eprintln!("ocak: failed to open DFlash drafter {}: {e}", dflash_path.display());
                return None;
            }
        };
        if g.architecture() != Some("dflash") {
            return None;
        }
        match Self::from_gguf(g, target_n_embd, target_n_vocab, target_n_layer, shared) {
            Ok(d) => {
                eprintln!(
                    "ocak: DFlash{} drafter attached ({}, {} layers, block={}, taps={:?})",
                    if d.selector.is_some() { "-2" } else { "" },
                    dflash_path.file_name().and_then(|s| s.to_str()).unwrap_or("dflash"),
                    d.n_layer,
                    d.block_size,
                    d.target_layers,
                );
                Some(d)
            }
            Err(e) => {
                eprintln!("ocak: DFlash drafter {} skipped ({e})", dflash_path.display());
                None
            }
        }
    }

    fn from_gguf(
        g: Arc<GgufFile>,
        target_n_embd: usize,
        target_n_vocab: usize,
        target_n_layer: usize,
        shared: (Arc<VkContext>, Arc<Buffer>, WType, u32, u32, Arc<Buffer>, WType, u32, u32),
    ) -> Result<Self, EngineError> {
        let (ctx, eb, ety, ek, em, ob, oty, ok, om) = shared;
        let req_u = |k: &str| {
            g.arch_u64(k)
                .ok_or_else(|| EngineError::Unsupported(format!("dflash: missing dflash.{k}")))
        };
        let n_layer = req_u("block_count")? as usize;
        let n_embd = req_u("embedding_length")? as usize;
        let n_ff = req_u("feed_forward_length")? as usize;
        let n_head = req_u("attention.head_count")? as usize;
        let n_kv = req_u("attention.head_count_kv")? as usize;
        let head_dim = g
            .arch_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        if n_embd != target_n_embd {
            return Err(EngineError::Unsupported(format!(
                "dflash embedding_length {n_embd} != target {target_n_embd}"
            )));
        }
        if head_dim > 128 {
            return Err(EngineError::Unsupported(format!("dflash head_dim {head_dim} > 128")));
        }
        let rope_base = g.arch_f64("rope.freq_base").unwrap_or(500_000.0) as f32;
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let block_size = g.arch_u64("block_size").unwrap_or(16) as usize;
        let conv_kernel = g.arch_u64("conv_kernel_size").unwrap_or(0) as usize;
        let conv_group = g.arch_u64("conv_group_size").unwrap_or(16) as usize;
        let sliding_window = g.arch_u64("attention.sliding_window").unwrap_or(2048) as usize;
        let ring_cap = sliding_window + 32;
        let mask_token_id =
            g.get_u64("tokenizer.ggml.mask_token_id")
                .ok_or_else(|| EngineError::Unsupported("dflash: missing tokenizer.ggml.mask_token_id".into()))? as u32;
        let target_layers: Vec<usize> = g
            .ints("dflash.target_layers")
            .ok_or_else(|| EngineError::Unsupported("dflash: missing dflash.target_layers".into()))?
            .iter()
            .map(|&v| v as usize)
            .collect();
        if target_layers.is_empty() || target_layers.iter().any(|&l| l >= target_n_layer) {
            return Err(EngineError::Unsupported("dflash: invalid target_layers".into()));
        }

        // Decide VRAM vs GTT placement for DFlash weights: put in VRAM only if there is ample free VRAM
        // after the target model is already loaded; otherwise place in GTT so target layers stay resident.
        let wt_bytes: u64 = g
            .tensors
            .iter()
            .filter(|t| !t.name.starts_with("selector_predecessor") && !t.name.starts_with("selector_successor"))
            .map(|t| t.n_bytes)
            .sum();
        let force_gtt = std::env::var("OCAK_DFLASH_GTT").is_ok_and(|v| v != "0");
        let free_vram = crate::gpu_mem::amd_telemetry(&ctx)
            .map(|t| t.vram_total_bytes.saturating_sub(t.vram_used_bytes))
            .or_else(|| crate::gpu_mem::free_vram(&ctx))
            .unwrap_or(0);
        let use_gtt = force_gtt || free_vram < wt_bytes + (768u64 << 20);
        eprintln!(
            "ocak: dflash weights ({:.2} GiB) -> {} (free VRAM {:.2} GiB)",
            wt_bytes as f64 / (1u64 << 30) as f64,
            if use_gtt { "host memory (GTT)" } else { "VRAM" },
            free_vram as f64 / (1u64 << 30) as f64,
        );

        let fc = upload_wt(&ctx, &g, "fc.weight", use_gtt)?;
        let enc_norm = upload_f32(&ctx, &g, "enc.output_norm.weight")?;
        let output_norm = upload_f32(&ctx, &g, "output_norm.weight")?;
        let dummy_factors = ctx.create_device_buffer(4).map_err(be)?;

        let kv_buf_bytes = (ring_cap * n_kv * head_dim * 4) as u64;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(DFlashLayer {
                attn_norm: upload_f32(&ctx, &g, &p("attn_norm.weight"))?,
                attn_conv_base: upload_opt_f32(&ctx, &g, &p("attn_conv_base"))?,
                attn_conv_proj: upload_opt_wt(&ctx, &g, &p("attn_conv_proj.weight"), use_gtt)?,
                wq: upload_wt(&ctx, &g, &p("attn_q.weight"), use_gtt)?,
                wk: upload_wt(&ctx, &g, &p("attn_k.weight"), use_gtt)?,
                wv: upload_wt(&ctx, &g, &p("attn_v.weight"), use_gtt)?,
                wo: upload_wt(&ctx, &g, &p("attn_output.weight"), use_gtt)?,
                q_norm: upload_opt_f32(&ctx, &g, &p("attn_q_norm.weight"))?,
                k_norm: upload_opt_f32(&ctx, &g, &p("attn_k_norm.weight"))?,
                ffn_norm: upload_f32(&ctx, &g, &p("ffn_norm.weight"))?,
                ffn_conv_base: upload_opt_f32(&ctx, &g, &p("ffn_conv_base"))?,
                ffn_conv_proj: upload_opt_wt(&ctx, &g, &p("ffn_conv_proj.weight"), use_gtt)?,
                w_gate: upload_wt(&ctx, &g, &p("ffn_gate.weight"), use_gtt)?,
                w_up: upload_wt(&ctx, &g, &p("ffn_up.weight"), use_gtt)?,
                w_down: upload_wt(&ctx, &g, &p("ffn_down.weight"), use_gtt)?,
                k_cache: ctx.create_device_buffer(kv_buf_bytes).map_err(be)?,
                v_cache: ctx.create_device_buffer(kv_buf_bytes).map_err(be)?,
            });
        }

        let selector = if g.tensor("selector_hidden.weight").is_some() {
            let rank = g.arch_u64("selector_rank").unwrap_or(256) as usize;
            let top_k = g.arch_u64("selector_top_k").unwrap_or(16) as usize;
            Some(DFlash2Selector {
                hidden: upload_wt(&ctx, &g, "selector_hidden.weight", use_gtt)?,
                prev_ti: req_t(&g, "selector_predecessor.weight")?.clone(),
                next_ti: req_t(&g, "selector_successor.weight")?.clone(),
                rank,
                top_k,
            })
        } else {
            None
        };

        let max_b = block_size.max(INJECT_CHUNK);
        let mk = |n_f32: usize| ctx.create_device_buffer((n_f32.max(1) * 4) as u64).map_err(be);
        let conv_proj_dim = if conv_kernel > 0 {
            2 * conv_kernel * (n_embd / conv_group.max(1))
        } else {
            1
        };
        let sel_gate_buf = selector.as_ref().map(|s| mk(block_size * s.rank)).transpose()?;
        let feat_buf = mk(INJECT_CHUNK * fc.k as usize)?;
        let x = mk(max_b * n_embd)?;
        let xn = mk(max_b * n_embd)?;
        let conv_dyn = mk(block_size * conv_proj_dim)?;
        let conv_out = mk(block_size * n_embd)?;
        let q = mk(block_size * n_head * head_dim)?;
        let k = mk(max_b * n_kv * head_dim)?;
        let v = mk(max_b * n_kv * head_dim)?;
        let attn_out = mk(block_size * n_head * head_dim)?;
        let proj_out = mk(block_size * n_embd)?;
        let gate_buf = mk(block_size * n_ff)?;
        let up_buf = mk(block_size * n_ff)?;
        let act_buf = mk(block_size * n_ff)?;
        let logits_buf = mk(block_size * target_n_vocab)?;
        let topk_cap = selector.as_ref().map_or(1, |s| s.top_k).clamp(1, 32);
        let topk_ids_buf = mk(block_size * topk_cap)?;
        let topk_vals_buf = mk(block_size * topk_cap)?;

        Ok(Self {
            g,
            ctx,
            tok_embd: (eb, ety, ek, em),
            lm_head: (ob, oty, ok, om),
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            rope_base,
            eps,
            block_size,
            conv_kernel,
            conv_group,
            mask_token_id,
            target_layers,
            sliding_window,
            ring_cap,
            min_likely: 0.0,
            draft_cap: block_size.saturating_sub(1),
            fc,
            enc_norm,
            output_norm,
            dummy_factors,
            layers,
            selector,
            feat_buf,
            x,
            xn,
            conv_dyn,
            conv_out,
            q,
            k,
            v,
            attn_out,
            proj_out,
            gate_buf,
            up_buf,
            act_buf,
            sel_gate_buf,
            logits_buf,
            topk_ids_buf,
            topk_vals_buf,
            ctx_pos: 0,
            ctx_len: 0,
            gate: DraftGate::default(),
            cached_tokens: Vec::new(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
        })
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    pub fn sliding_window(&self) -> usize {
        self.sliding_window
    }

    pub fn max_drafts(&self) -> usize {
        self.draft_cap
    }

    /// For a target whose plain steps are fast: drafts of at most `cap` tokens, which end where the drafter is unsure.
    pub fn short_drafts(&mut self, cap: usize) {
        self.draft_cap = cap.min(self.block_size.saturating_sub(1));
        self.min_likely = 0.25;
    }

    pub fn reset(&mut self) {
        self.ctx_pos = 0;
        self.ctx_len = 0;
        self.cached_tokens.clear();
    }

    /// Rewinds the ring KV cache to a prefix-cached turn `prefix` (`0..cache_n`). True if the ring still holds at least half
    /// a window of it (or all of a shorter prefix): the drafter then starts with the positions that are left.
    pub fn try_reuse_prefix(&mut self, prefix: &[u32]) -> bool {
        if prefix.is_empty() {
            self.reset();
            return true;
        }
        let n = prefix.len();
        if n > self.ctx_pos || n > self.cached_tokens.len() || self.cached_tokens[..n] != *prefix {
            return false;
        }
        let left = window_left(n, self.ctx_pos, self.ring_cap, self.sliding_window);
        if left < n.min(self.sliding_window / 2) {
            return false;
        }
        self.ctx_pos = n;
        self.ctx_len = left;
        self.cached_tokens.truncate(n);
        true
    }

    /// Project and inject `n_tokens` of target layer features (`[n_tokens, n_taps * n_embd]`) into the
    /// DFlash KV ring cache starting at sequence position `pos0`.
    pub fn inject(&mut self, features: &[f32], toks: &[u32], pos0: usize, n_tokens: usize) -> Result<(), EngineError> {
        if n_tokens == 0 {
            return Ok(());
        }
        let feat_dim = self.fc.k as usize;
        debug_assert!(features.len() >= n_tokens * feat_dim);
        // Only the last `sliding_window` tokens matter for the ring buffer.
        let skip = n_tokens.saturating_sub(self.sliding_window);
        let kv_row_floats = self.n_kv * self.head_dim;
        let kv_row_bytes = (kv_row_floats * 4) as u64;
        let ne = self.n_embd as u32;
        let nkv = self.n_kv as u32;
        let hd = self.head_dim as u32;

        let mut off = skip;
        while off < n_tokens {
            let chunk = (n_tokens - off).min(INJECT_CHUNK);
            let p0 = pos0 + off;
            let slice = &features[off * feat_dim..(off + chunk) * feat_dim];
            self.ctx.upload(&self.feat_buf, 0, bytemuck::cast_slice(slice)).map_err(be)?;

            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            let bt = chunk as u32;
            // enc = rms_norm(fc @ features, enc_norm)
            rec.qmm(self.fc.ty, &self.fc.buf, 0, &self.feat_buf, 0, &self.x, 0, self.fc.k, self.fc.m, bt);
            rec.barrier();
            rec.rms_norm_batch(&self.x, 0, &self.enc_norm, 0, &self.xn, 0, ne, self.eps, bt);
            rec.barrier();

            let slot0 = p0 % self.ring_cap;
            let first_run = chunk.min(self.ring_cap - slot0);
            let second_run = chunk - first_run;

            for l in &self.layers {
                rec.qmm(l.wk.ty, &l.wk.buf, 0, &self.xn, 0, &self.k, 0, l.wk.k, l.wk.m, bt);
                rec.qmm(l.wv.ty, &l.wv.buf, 0, &self.xn, 0, &self.v, 0, l.wv.k, l.wv.m, bt);
                rec.barrier();
                if let Some(kn) = &l.k_norm {
                    rec.rms_norm_heads_batch(&self.k, 0, kn, nkv, hd, self.eps, bt);
                    rec.barrier();
                }
                rec.rope_ext_batch(
                    &self.k,
                    0,
                    &self.k,
                    0,
                    &self.dummy_factors,
                    false,
                    0,
                    nkv,
                    hd,
                    hd,
                    p0 as u32,
                    self.rope_base,
                    1, // NEOX
                    bt,
                );
                rec.barrier();
                rec.copy_buf_region(&self.k, 0, &l.k_cache, slot0 as u64 * kv_row_bytes, first_run as u64 * kv_row_bytes);
                rec.copy_buf_region(&self.v, 0, &l.v_cache, slot0 as u64 * kv_row_bytes, first_run as u64 * kv_row_bytes);
                if second_run > 0 {
                    rec.copy_buf_region(
                        &self.k,
                        first_run as u64 * kv_row_bytes,
                        &l.k_cache,
                        0,
                        second_run as u64 * kv_row_bytes,
                    );
                    rec.copy_buf_region(
                        &self.v,
                        first_run as u64 * kv_row_bytes,
                        &l.v_cache,
                        0,
                        second_run as u64 * kv_row_bytes,
                    );
                }
            }
            rec.finish_and_wait().map_err(be)?;
            off += chunk;
        }

        let new_end = pos0 + n_tokens;
        if pos0 == 0 || new_end < self.ctx_pos {
            self.ctx_len = n_tokens.min(self.sliding_window);
            self.cached_tokens.clear();
        } else {
            self.ctx_len = (self.ctx_len + (new_end - self.ctx_pos)).min(self.sliding_window);
        }
        if self.cached_tokens.len() > pos0 {
            self.cached_tokens.truncate(pos0);
        }
        if self.cached_tokens.len() == pos0 && toks.len() == n_tokens {
            self.cached_tokens.extend_from_slice(toks);
        } else {
            self.cached_tokens.clear();
        }
        self.ctx_pos = new_end;
        Ok(())
    }

    /// Generate up to `want` (<= `block_size - 1`) speculative draft tokens starting after `anchor_tok` at `pos0`.
    /// When `temp > 0.0` (DFlash-2), samples each step from `softmax(scores / temp)` and also returns the
    /// per-step top-k draft distributions for exact speculative rejection sampling.
    pub fn draft(&mut self, anchor_tok: u32, pos0: usize, want: usize) -> Result<Vec<u32>, EngineError> {
        Ok(self.draft_sampled(anchor_tok, pos0, want, 0.0)?.0)
    }

    pub fn draft_sampled(
        &mut self,
        anchor_tok: u32,
        pos0: usize,
        want: usize,
        temp: f32,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), EngineError> {
        let n_draft = want.min(self.max_drafts());
        if n_draft == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let b_len = n_draft + 1;
        let bt = b_len as u32;
        let mut blk_toks = vec![self.mask_token_id; b_len];
        blk_toks[0] = anchor_tok;

        let ne = self.n_embd as u32;
        let nh = self.n_head as u32;
        let nkv = self.n_kv as u32;
        let hd = self.head_dim as u32;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let ctx_len = self.ctx_len.min(pos0).min(self.sliding_window);
        let ctx_start = (pos0 - ctx_len) % self.ring_cap;

        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);

        // Embed [anchor_tok, MASK, ..., MASK] using the target model's token embedding table.
        rec.embed_batch(self.tok_embd.1, &self.tok_embd.0, &blk_toks, &self.x, 0, ne);
        rec.barrier();

        for l in &self.layers {
            rec.rms_norm_batch(&self.x, 0, &l.attn_norm, 0, &self.xn, 0, ne, self.eps, bt);
            rec.barrier();

            let has_attn_conv = l.attn_conv_proj.is_some() && l.attn_conv_base.is_some();
            if let (Some(cp), Some(cb)) = (&l.attn_conv_proj, &l.attn_conv_base) {
                rec.qmm(cp.ty, &cp.buf, 0, &self.xn, 0, &self.conv_dyn, 0, cp.k, cp.m, bt);
                rec.barrier();
                rec.dflash2_conv(
                    &self.xn,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    0,
                );
                rec.barrier();
            }
            let attn_in = if has_attn_conv { &self.conv_out } else { &self.xn };

            rec.qmm(l.wq.ty, &l.wq.buf, 0, attn_in, 0, &self.q, 0, l.wq.k, l.wq.m, bt);
            rec.qmm(l.wk.ty, &l.wk.buf, 0, attn_in, 0, &self.k, 0, l.wk.k, l.wk.m, bt);
            rec.qmm(l.wv.ty, &l.wv.buf, 0, attn_in, 0, &self.v, 0, l.wv.k, l.wv.m, bt);
            rec.barrier();

            if let Some(qn) = &l.q_norm {
                rec.rms_norm_heads_batch(&self.q, 0, qn, nh, hd, self.eps, bt);
            }
            if let Some(kn) = &l.k_norm {
                rec.rms_norm_heads_batch(&self.k, 0, kn, nkv, hd, self.eps, bt);
            }
            if l.q_norm.is_some() || l.k_norm.is_some() {
                rec.barrier();
            }

            rec.rope_ext_batch(
                &self.q,
                0,
                &self.k,
                0,
                &self.dummy_factors,
                false,
                nh,
                nkv,
                hd,
                hd,
                pos0 as u32,
                self.rope_base,
                1, // NEOX
                bt,
            );
            rec.barrier();

            rec.dflash_attn(
                &self.q,
                &l.k_cache,
                &l.v_cache,
                &self.k,
                &self.v,
                &self.attn_out,
                bt,
                ctx_start as u32,
                ctx_len as u32,
                self.ring_cap as u32,
                nh,
                nkv,
                hd,
                scale,
            );
            rec.barrier();

            rec.qmm(l.wo.ty, &l.wo.buf, 0, &self.attn_out, 0, &self.proj_out, 0, l.wo.k, l.wo.m, bt);
            rec.barrier();

            if let Some(cb) = &l.attn_conv_base {
                rec.dflash2_conv(
                    &self.proj_out,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    1,
                );
                rec.barrier();
                rec.add(&self.x, 0, &self.conv_out, 0, bt * ne);
            } else {
                rec.add(&self.x, 0, &self.proj_out, 0, bt * ne);
            }
            rec.barrier();

            // FFN (SwiGLU)
            rec.rms_norm_batch(&self.x, 0, &l.ffn_norm, 0, &self.xn, 0, ne, self.eps, bt);
            rec.barrier();

            let has_ffn_conv = l.ffn_conv_proj.is_some() && l.ffn_conv_base.is_some();
            if let (Some(cp), Some(cb)) = (&l.ffn_conv_proj, &l.ffn_conv_base) {
                rec.qmm(cp.ty, &cp.buf, 0, &self.xn, 0, &self.conv_dyn, 0, cp.k, cp.m, bt);
                rec.barrier();
                rec.dflash2_conv(
                    &self.xn,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    0,
                );
                rec.barrier();
            }
            let ffn_in = if has_ffn_conv { &self.conv_out } else { &self.xn };

            rec.qmm(
                l.w_gate.ty,
                &l.w_gate.buf,
                0,
                ffn_in,
                0,
                &self.gate_buf,
                0,
                l.w_gate.k,
                l.w_gate.m,
                bt,
            );
            rec.qmm(l.w_up.ty, &l.w_up.buf, 0, ffn_in, 0, &self.up_buf, 0, l.w_up.k, l.w_up.m, bt);
            rec.barrier();
            rec.swiglu(&self.gate_buf, 0, &self.up_buf, 0, &self.act_buf, 0, bt * self.n_ff as u32);
            rec.barrier();
            rec.qmm(
                l.w_down.ty,
                &l.w_down.buf,
                0,
                &self.act_buf,
                0,
                &self.proj_out,
                0,
                l.w_down.k,
                l.w_down.m,
                bt,
            );
            rec.barrier();

            if let Some(cb) = &l.ffn_conv_base {
                rec.dflash2_conv(
                    &self.proj_out,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    1,
                );
                rec.barrier();
                rec.add(&self.x, 0, &self.conv_out, 0, bt * ne);
            } else {
                rec.add(&self.x, 0, &self.proj_out, 0, bt * ne);
            }
            rec.barrier();
        }

        // Final norm -> LM head on rows 1..b_len (n_draft rows)
        rec.rms_norm_batch(&self.x, 0, &self.output_norm, 0, &self.xn, 0, ne, self.eps, bt);
        rec.barrier();
        let n_vocab = self.lm_head.3 as usize;
        rec.qmm(
            self.lm_head.1,
            &self.lm_head.0,
            0,
            &self.xn,
            ne as u64, // skip row 0 (anchor)
            &self.logits_buf,
            0,
            self.lm_head.2,
            self.lm_head.3,
            n_draft as u32,
        );
        if let (Some(sel), Some(sg)) = (&self.selector, &self.sel_gate_buf) {
            rec.qmm(
                sel.hidden.ty,
                &sel.hidden.buf,
                0,
                &self.xn,
                ne as u64, // rows 1..b_len
                sg,
                0,
                sel.hidden.k,
                sel.hidden.m,
                n_draft as u32,
            );
        }
        rec.barrier();

        if let (Some(sel), Some(sg)) = (&self.selector, &self.sel_gate_buf) {
            let mut gates = vec![0f32; n_draft * sel.rank];
            if sel.top_k <= 32 {
                let k = sel.top_k;
                rec.dflash_topk(
                    &self.logits_buf,
                    &self.topk_ids_buf,
                    &self.topk_vals_buf,
                    n_draft as u32,
                    n_vocab as u32,
                    k as u32,
                );
                rec.barrier();
                let mut ids = vec![0u32; n_draft * k];
                let mut vals = vec![0f32; n_draft * k];
                rec.finish_and_read(&mut [
                    (&self.topk_ids_buf, 0, bytemuck::cast_slice_mut(&mut ids)),
                    (&self.topk_vals_buf, 0, bytemuck::cast_slice_mut(&mut vals)),
                    (sg, 0, bytemuck::cast_slice_mut(&mut gates)),
                ])
                .map_err(be)?;
                let top_per_pos: Vec<Vec<(u32, f32)>> = (0..n_draft)
                    .map(|p| (0..k).map(|j| (ids[p * k + j], vals[p * k + j])).collect())
                    .collect();
                Ok(self.selector_walk_topk(&top_per_pos, &gates, anchor_tok, n_draft, temp))
            } else {
                let mut logits = vec![0f32; n_draft * n_vocab];
                rec.finish_and_read(&mut [
                    (&self.logits_buf, 0, bytemuck::cast_slice_mut(&mut logits)),
                    (sg, 0, bytemuck::cast_slice_mut(&mut gates)),
                ])
                .map_err(be)?;
                Ok(self.selector_walk(&logits, &gates, anchor_tok, n_draft, n_vocab, temp))
            }
        } else {
            rec.dflash_topk(
                &self.logits_buf,
                &self.topk_ids_buf,
                &self.topk_vals_buf,
                n_draft as u32,
                n_vocab as u32,
                1,
            );
            rec.barrier();
            let mut ids = vec![0u32; n_draft];
            rec.finish_and_read(&mut [(&self.topk_ids_buf, 0, bytemuck::cast_slice_mut(&mut ids))])
                .map_err(be)?;
            Ok((ids, Vec::new()))
        }
    }

    fn splitmix_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// DFlash-2 selector walk across `n_draft` positions (top-k candidates + pairwise bigram transition).
    /// Greedy when `temp <= 0.0`; probabilistic (`softmax(scores / temp)`) when `temp > 0.0`.
    fn selector_walk(
        &mut self,
        logits: &[f32],
        gates: &[f32],
        anchor_tok: u32,
        n_draft: usize,
        n_vocab: usize,
        temp: f32,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let sel = self.selector.as_ref().expect("selector_walk called without selector");
        let top_k = sel.top_k;

        // Top-k candidates per draft position in parallel on CPU.
        let top_per_pos: Vec<Vec<(u32, f32)>> = logits
            .par_chunks_exact(n_vocab)
            .map(|row| {
                let mut best: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
                let mut min_val = f32::NEG_INFINITY;
                for (id, &v) in row.iter().enumerate() {
                    if best.len() < top_k {
                        best.push((id as u32, v));
                        if best.len() == top_k {
                            best.sort_by(|a, b| b.1.total_cmp(&a.1));
                            min_val = best[top_k - 1].1;
                        }
                    } else if v > min_val {
                        best[top_k - 1] = (id as u32, v);
                        best.sort_by(|a, b| b.1.total_cmp(&a.1));
                        min_val = best[top_k - 1].1;
                    }
                }
                best.sort_by(|a, b| b.1.total_cmp(&a.1));
                best
            })
            .collect();

        self.selector_walk_topk(&top_per_pos, gates, anchor_tok, n_draft, temp)
    }

    fn selector_walk_topk(
        &mut self,
        top_per_pos: &[Vec<(u32, f32)>],
        gates: &[f32],
        anchor_tok: u32,
        n_draft: usize,
        temp: f32,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let sel = self.selector.as_ref().expect("selector_walk called without selector");
        let top_k = sel.top_k;
        let rank = sel.rank;

        let prev_data = self.g.tensor_data(&sel.prev_ti);
        let next_data = self.g.tensor_data(&sel.next_ti);
        let prev_rb = sel.prev_ti.row_bytes();
        let next_rb = sel.next_ti.row_bytes();
        let prev_ty = sel.prev_ti.ty;
        let next_ty = sel.next_ti.ty;
        let mut prev_vec = vec![0f32; rank];
        let mut next_vec = vec![0f32; rank];
        let mut cond = vec![0f32; rank];
        let mut scores = vec![0f32; top_k];

        let mut rng = self.rng_state;
        let sampled = temp.is_finite() && temp > 0.0;
        let inv_t = if sampled { 1.0 / temp.max(1e-6) } else { 1.0 };
        let mut out = Vec::with_capacity(n_draft);
        let mut dists = if sampled { Vec::with_capacity(n_draft) } else { Vec::new() };
        let mut prev_tok = anchor_tok as usize;
        let mut likely = 1.0f32;
        for pos in 0..n_draft {
            let p_off = prev_tok * prev_rb;
            if p_off + prev_rb <= prev_data.len() {
                dequantize_row(prev_ty, &prev_data[p_off..p_off + prev_rb], &mut prev_vec, rank);
            } else {
                prev_vec.fill(0.0);
            }
            let g_row = &gates[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                cond[r] = prev_vec[r] * g_row[r];
            }
            let cands = &top_per_pos[pos];
            let mut best_idx = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (ci, &(cand_id, unary)) in cands.iter().enumerate() {
                let n_off = cand_id as usize * next_rb;
                let trans = if n_off + next_rb <= next_data.len() {
                    dequantize_row(next_ty, &next_data[n_off..n_off + next_rb], &mut next_vec, rank);
                    let mut s = 0f32;
                    for r in 0..rank {
                        s += next_vec[r] * cond[r];
                    }
                    s
                } else {
                    0.0
                };
                let sc = unary + trans;
                scores[ci] = sc;
                if sc > best_score {
                    best_score = sc;
                    best_idx = ci;
                }
            }
            if self.min_likely > 0.0 {
                // Decided before the token is drawn: a cut that depended on it would skew sampled text.
                let sum: f32 = scores[..cands.len()].iter().map(|s| ((s - best_score) * inv_t).exp()).sum();
                likely /= sum.max(1.0);
                if pos > 0 && likely < self.min_likely {
                    break;
                }
            }
            let chosen_id = if sampled {
                let mut sum = 0.0f32;
                let mut dist = Vec::with_capacity(cands.len());
                for (ci, &(cand_id, _)) in cands.iter().enumerate() {
                    let w = ((scores[ci] - best_score) * inv_t).exp();
                    sum += w;
                    dist.push((cand_id, w));
                }
                let inv_sum = 1.0 / sum.max(1e-30);
                for (_, w) in &mut dist {
                    *w *= inv_sum;
                }
                let mut u = Self::splitmix_f32(&mut rng);
                let mut pick = dist[dist.len() - 1].0;
                for &(cand_id, p) in &dist {
                    u -= p;
                    if u <= 0.0 {
                        pick = cand_id;
                        break;
                    }
                }
                dists.push(dist);
                pick
            } else {
                cands[best_idx].0
            };
            out.push(chosen_id);
            prev_tok = chosen_id as usize;
        }
        self.rng_state = rng;
        (out, dists)
    }
}

/// Whether to draft the next step. Drafting costs a drafter pass and a verify of many rows, which is slow when either runs
/// from host memory: on Muse Glimmer 30B at 12 GB code goes at 27 tok/s with drafts and 11.5 without, prose at 7 and 12.
/// So both ways are timed, and the slower one is only tried again now and then, ever more rarely while it stays slower.
#[derive(Debug, Default)]
pub(crate) struct DraftGate {
    /// Without the drafter (plain steps and prompt lookup).
    plain: Pace,
    /// With it, since drafting resumed.
    drafted: Pace,
    /// Drafted steps since drafting resumed.
    steps: u32,
    /// Tokens to do without the drafter before trying it again.
    plain_left: u32,
    /// `plain_left` for the next time drafting turns out slower.
    pause: u32,
}

/// Seconds and tokens of recent steps, older ones counting less.
#[derive(Debug, Default)]
struct Pace {
    secs: f64,
    tokens: f64,
}

impl Pace {
    fn add(&mut self, secs: f64, tokens: usize, keep: f64) {
        self.secs = keep * self.secs + secs;
        self.tokens = keep * self.tokens + tokens as f64;
    }

    fn per_token(&self) -> f64 {
        self.secs / self.tokens
    }
}

impl DraftGate {
    const MIN_PAUSE: u32 = 12;
    const MAX_PAUSE: u32 = 96;

    pub fn draft_now(&self) -> bool {
        self.plain_left == 0
    }

    /// A new answer: drafting gets a fresh chance, after a few plain steps if those were never timed.
    pub fn new_turn(&mut self) {
        self.plain_left = if self.plain.tokens == 0.0 { 3 } else { 0 };
        self.pause = Self::MIN_PAUSE;
        self.resume();
    }

    fn resume(&mut self) {
        (self.drafted, self.steps) = (Pace::default(), 0);
    }

    /// A step without the drafter that produced `tokens`.
    pub fn plain_step(&mut self, mut secs: f64, tokens: usize) {
        if self.plain.tokens > 0.0 {
            // A single slow step (another program, a page fault) should not count for much.
            secs = secs.min(4.0 * self.plain.per_token() * tokens as f64);
        }
        self.plain.add(secs, tokens, 0.9);
        if self.plain_left > 0 {
            self.plain_left = self.plain_left.saturating_sub(tokens as u32);
            if self.plain_left == 0 {
                self.resume();
            }
        }
    }

    /// A drafted step that produced `tokens` (at least one).
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        self.drafted.add(secs, tokens, 0.8);
        self.steps += 1;
        if self.plain.tokens == 0.0 {
            return;
        }
        let ratio = self.drafted.per_token() / self.plain.per_token();
        // Two steps show a clear loss, more are needed for a close one.
        if (self.steps >= 2 && ratio > 2.0) || (self.steps >= 3 && ratio > 1.3) || (self.steps >= 8 && ratio > 1.1) {
            // Where one try costs as much as many plain steps (fast plain steps, a long context), tries are rarer, from
            // the first one on.
            let lost = (self.drafted.secs / self.plain.per_token() - self.drafted.tokens).max(0.0);
            self.pause = self.pause.max((8.0 * (lost - 4.0)) as u32);
            self.plain_left = self.pause;
            self.pause = (self.pause * 2).min(Self::MAX_PAUSE.max((16.0 * lost) as u32));
        } else if self.steps >= 12 {
            self.pause = Self::MIN_PAUSE;
        }
    }
}

/// True if a matching `dflash-*.gguf` sibling (or `OCAK_DFLASH_MODEL`) is available and DFlash is not disabled.
pub fn has_dflash_for(model_path: &Path) -> bool {
    if std::env::var("OCAK_DFLASH").is_ok_and(|v| v == "0") {
        return false;
    }
    if let Ok(p) = std::env::var("OCAK_DFLASH_MODEL") {
        return std::path::Path::new(&p).exists();
    }
    find_dflash_sibling(model_path).is_some()
}

/// How many positions right before `n` a ring of `cap` that was written up to `end` still holds, at most `window`.
fn window_left(n: usize, end: usize, cap: usize, window: usize) -> usize {
    n.saturating_sub(end.saturating_sub(cap)).min(window)
}

/// Whether a file name is a DFlash drafter's: `dflash-<model>-<quant>.gguf` or `<model>-DFlash2-<quant>.gguf`.
fn is_drafter_name(lower: &str) -> bool {
    lower.starts_with("dflash-") || lower.contains("-dflash")
}

/// Whether the drafter file `drafter` belongs to the model file stem `model` (both lower case). `<model>-dflash2-*` names
/// the model it was made for, which the stem must start with; `dflash-*` has to contain the stem's first three parts
/// (`Muse-Glimmer-1.5-30B-INT4-Q4_K` -> `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`).
fn drafter_fits(drafter: &str, model: &str) -> bool {
    let name = drafter.strip_prefix("dflash-").unwrap_or(drafter);
    if let Some((base, _)) = name.split_once("-dflash") {
        return !base.is_empty()
            && model
                .strip_prefix(base)
                .is_some_and(|r| r.is_empty() || r.starts_with(['-', '.', '_']));
    }
    let prefix = model.split('-').take(3).collect::<Vec<_>>().join("-");
    drafter.starts_with("dflash-") && !prefix.is_empty() && name.contains(&prefix)
}

/// The drafter next to `model_path` that belongs to it, the smallest (fastest) file if there are several.
fn find_dflash_sibling(model_path: &Path) -> Option<std::path::PathBuf> {
    let dir = model_path.parent()?;
    let stem = model_path.file_stem()?.to_str()?.to_ascii_lowercase();
    if is_drafter_name(&stem) {
        return None;
    }
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            name.ends_with(".gguf") && drafter_fits(&name, &stem)
        })
        .min_by_key(|p| (std::fs::metadata(p).map_or(u64::MAX, |m| m.len()), p.clone()))
}

#[cfg(test)]
mod name_tests {
    use super::{drafter_fits, window_left};

    #[test]
    fn rewound_ring_keeps_what_was_not_overwritten() {
        // Short text: everything is there. Long text rewound by 500: the ring lost the oldest 468 of the window.
        assert_eq!(window_left(300, 400, 2080, 2048), 300);
        assert_eq!(window_left(5000, 5000, 2080, 2048), 2048);
        assert_eq!(window_left(4500, 5000, 2080, 2048), 1580);
        assert_eq!(window_left(1000, 5000, 2080, 2048), 0);
    }

    #[test]
    fn drafters_go_with_their_model() {
        let muse = "dflash-muse-glimmer-1.5-30b-q4_k_m.gguf";
        assert!(drafter_fits(muse, "muse-glimmer-1.5-30b-int4-q4_k"));
        assert!(!drafter_fits(muse, "lfm3-1.7b-q4_k_m"));
        for d in ["lfm3-1.7b-dflash2-q8_0.gguf", "dflash-lfm3-1.7b-dflash2-q8_0.gguf"] {
            assert!(drafter_fits(d, "lfm3-1.7b-q4_k_m"));
            assert!(drafter_fits(d, "lfm3-1.7b-ad-q6_k"));
            assert!(drafter_fits(d, "lfm3-1.7b"));
            assert!(!drafter_fits(d, "lfm3-vl-2b-q4_k_m"));
            assert!(!drafter_fits(d, "lfm3-1.7bx-q4_k_m"));
        }
        assert!(!drafter_fits("lfm3-1.7b-q8_0.gguf", "lfm3-1.7b-q4_k_m"));
    }
}

#[cfg(test)]
mod gate_tests {
    use super::DraftGate;

    /// Seconds for `n` tokens of text whose drafted steps give `per_step(token index)` tokens, with the step times of Muse
    /// Glimmer 30B on a 12 GB card (plain 85 ms, drafted 220 ms).
    fn run(g: &mut DraftGate, n: usize, per_step: impl Fn(usize) -> usize) -> f64 {
        let (mut done, mut t) = (0, 0.0);
        g.new_turn();
        while done < n {
            let (secs, k) = if g.draft_now() { (0.220, per_step(done)) } else { (0.085, 1) };
            if g.draft_now() {
                g.drafted_step(secs, k);
            } else {
                g.plain_step(secs, k);
            }
            done += k;
            t += secs;
        }
        t
    }

    #[test]
    fn picks_the_faster_way() {
        let mut g = DraftGate::default();
        let (plain, code) = (400.0 * 0.085, 400.0 / 7.0 * 0.220);
        // Code from the start, and prose from the start: close to the better way in both.
        assert!(run(&mut g, 400, |_| 7) < 1.08 * code);
        assert!(run(&mut g, 400, |_| 1) < 1.15 * plain);
        // Prose that turns into code, and back.
        let mixed = 200.0 * 0.085 + 200.0 / 7.0 * 0.220;
        assert!(run(&mut g, 400, |i| if i < 200 { 1 } else { 7 }) < 1.4 * mixed);
        assert!(run(&mut g, 400, |i| if i < 200 { 7 } else { 1 }) < 1.2 * mixed);
    }

    #[test]
    fn expensive_tries_are_rare() {
        // A 58K-token context on an RX 6900 XT: plain 32 ms, drafted 550 ms with little accepted.
        let mut g = DraftGate::default();
        g.new_turn();
        let (mut done, mut t) = (0, 0.0);
        while done < 600 {
            let (secs, k) = if g.draft_now() { (0.550, 2) } else { (0.032, 1) };
            if g.draft_now() {
                g.drafted_step(secs, k);
            } else {
                g.plain_step(secs, k);
            }
            done += k;
            t += secs;
        }
        assert!(t < 1.2 * 600.0 * 0.032, "{t}");
    }
}
