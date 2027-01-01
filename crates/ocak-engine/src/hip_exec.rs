//! Native AMD HIP executor (`HipExec`) for dense & hybrid transformer models
//! (`llama`, `qwen2`, `qwen3`, `gemma3`, `qwen3vl`, `lfm2`, `lfm3`, `qwen35`).
//! Runs a 3-stream HIP Graph DAG for single-token decode (fused Q8 norms/swiglu/rope+kv/attn-merge,
//! GQA-grouped Split-K decode attention, 4-byte GPU argmax) and batched prefill (256-token chunks,
//! paged flash attention, Split-K `qmm`).
use crate::config::{LayerKind, ModelConfig, PrismHadamardConfig};
use crate::exec::{EngineError, Executor, HipMtpShared, Out, SlotStep};
use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use ocak_hip::{
    HipBuffer, HipContext, HipDenseOps, HipEvent, HipGraphExec, HipHybridOps, HipIqKernels, HipKernels, HipMoeOps, HipStream, HipWType,
};
use std::collections::HashMap;
use std::sync::Arc;

mod check;
mod decode;
mod load;
mod moe;
mod ops;
mod prefill;

pub(crate) use load::hip_wtype;
use load::{default_mtp_drafts, qk_norm_dims};
#[cfg(test)]
use prefill::tail_chunk_window;

/// Prefill chunk (tokens per forward). 512 is 3-6% faster than 256 but doubles the prefill scratch, so
/// it is used only for models small enough to leave plenty of VRAM (see `prefill_batch_for`).
const PREFILL_BATCH_SMALL_MODEL: usize = 512;
const PREFILL_BATCH_DEFAULT: usize = 256;
const SMALL_MODEL_BYTES: u64 = 6 << 30;
const MAX_VERIFY: usize = 4;
/// Split-K parts for decode attention. 32 beats 8 by 25-45% at 4k context and is neutral at 128 (empty splits exit early).
/// Most decode slots whose attention runs in one batched launch (`attention_decode_split_slots`); more fall back to one
/// launch pair per slot. Sizes the per-slot partial-result buffers.
const MAX_SLOT_ATTN: usize = 16;
const DECODE_ATTN_SPLITS: u32 = 32;
/// Split-K parts for the 512-wide attention layers (Gemma 4): few KV heads, so more parts keep the GPU busy.
const WIDE_ATTN_SPLITS: u32 = 32;

#[derive(Clone)]
struct HipWeight {
    buf: Arc<HipBuffer>,
    ty: HipWType,
    k: u32,
    m: u32,
    hadamard: bool,
    gdn_v_perm: bool,
}

enum HipMixer {
    FullAttn {
        wq: HipWeight,
        wk: HipWeight,
        wv: HipWeight,
        wo: HipWeight,
        bq: Option<HipBuffer>,
        bk: Option<HipBuffer>,
        bv: Option<HipBuffer>,
        bo: Option<HipBuffer>,
        attn_sinks: Option<HipBuffer>,
        q_norm: Option<HipBuffer>,
        k_norm: Option<HipBuffer>,
        gated_q: bool,
        n_head_kv: u32,
        /// Per-layer attention geometry (Gemma 4: 256- and 512-wide heads) and whether the layer writes its own KV.
        head_dim: u32,
        n_head: u32,
        n_rot: u32,
        writes_kv: bool,
        kv_layer_idx: usize,
        sliding_window: u32,
        rope_base: f32,
        use_rope_factors: bool,
        head_gate_w: Option<HipWeight>,
        attn_gate_w: Option<HipWeight>,
    },
    ShortConv {
        in_proj: HipWeight,
        out_proj: HipWeight,
        conv_w: HipBuffer,
        state: HipBuffer,
        l_cache: u32,
    },
    DeltaNet {
        wqkv: HipWeight,
        wgate: HipWeight,
        walpha: HipWeight,
        wbeta: HipWeight,
        wout: HipWeight,
        conv_w: HipBuffer,
        dt_bias: HipBuffer,
        ssm_a: HipBuffer,
        ssm_norm: HipBuffer,
        conv_state: HipBuffer,
        ssm_state: HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        state_dim: u32,
        k_conv: u32,
        conv_ch: u32,
    },
}

/// Executor state of the SWA ring pool: the plan, the lease single-sequence forwards use, and the SWA page
/// table (same layout as `pt_buf`, so a slot's table offset is the same in both).
struct HipSwa {
    plan: crate::swa_pool::SwaPlan,
    lease: usize,
    pt: HipBuffer,
    last: Vec<u32>,
}

/// Gemma 4 routed-expert branch on HIP: dense MLP (`gate`/`up`/`down` on `HipLayer`) + routed fused experts.
struct HipG4Moe {
    exp_gu: HipWeight,
    exp_down: HipWeight,
    gu_slice: u64,
    d_slice: u64,
    escale: HipBuffer,
    router_w: HipBuffer,
    pre2: HipBuffer,
    post1: HipBuffer,
    post2: HipBuffer,
}

struct HipMoe {
    g4: Option<HipG4Moe>,
    router: HipWeight,
    b_router: Option<HipBuffer>,
    bg: Option<HipBuffer>,
    bu: Option<HipBuffer>,
    bd: Option<HipBuffer>,
    exp_probs_b: Option<HipBuffer>,
    shexp: Option<[HipWeight; 3]>,
    shexp_gate_inp: Option<HipWeight>,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    in_gtt: bool,
    cache: Option<crate::expert_cache::HipExpertCache>,
}

struct HipLayer {
    attn_norm: Option<HipBuffer>,
    ffn_norm: Option<HipBuffer>,
    post_attn_norm: Option<HipBuffer>,
    post_ffw_norm: Option<HipBuffer>,
    mixer: HipMixer,
    gate: HipWeight,
    up: HipWeight,
    down: HipWeight,
    moe: Option<HipMoe>,
    /// Gemma 4 per-layer embedding branch and the layer output multiplier (1.0 elsewhere).
    ple: Option<HipPle>,
    out_scale: f32,
}

/// Gemma 4 per-layer input branch: `x += post_norm(proj(gelu(inp_gate(x)) * ple))`.
struct HipPle {
    inp_gate: HipWeight,
    proj: HipWeight,
    post_norm: HipBuffer,
}

/// One row of a batched forward holding a decode step of one of several sequences: its KV position, RoPE
/// position, and its page table's slice (`pt_off`, `pt_len` entries) in the packed tables.
#[derive(Clone, Copy)]
struct SlotRow {
    pos: u32,
    rope_pos: u32,
    pt_off: usize,
    pt_len: usize,
}

pub struct HipExec {
    ctx: Arc<HipContext>,
    stream: HipStream,
    stream_b: HipStream,
    stream_c: HipStream,
    ev_fork: HipEvent,
    ev_join_b: HipEvent,
    ev_join_c: HipEvent,
    kernels: Arc<HipKernels>,
    iq_kernels: Option<Arc<HipIqKernels>>,
    iq_tbl: Option<Arc<HipBuffer>>,
    ops: Arc<HipDenseOps>,
    /// Kernel bundle for head widths up to 512 (Gemma 4 global layers); None for other models.
    ops_wide: Option<Arc<HipDenseOps>>,
    hops: Arc<HipHybridOps>,
    moe_ops: Option<Arc<HipMoeOps>>,
    router_logits: HipBuffer,
    top_ids: HipBuffer,
    top_w: HipBuffer,
    moe_list: HipBuffer,
    moe_tmp: HipBuffer,
    cache_slot_ids: HipBuffer,
    cache_misses: HipBuffer,
    shexp_gate: HipBuffer,
    shexp_up: HipBuffer,
    /// Gemma 4 per-layer embeddings: token table, per-layer slices of the model projection, its norm, scratch
    /// (`raw` `[tok][n_layer * d]`, `tmp` / `buf` `[layer][PREFILL_BATCH][d]`), and an all-ones weight for the
    /// unweighted V norm; dummies otherwise.
    ple_tok: Option<HipWeight>,
    ple_proj: Vec<HipWeight>,
    ple_proj_norm: Option<HipBuffer>,
    ple_raw: HipBuffer,
    ple_tmp: HipBuffer,
    ple_buf: HipBuffer,
    ones: HipBuffer,
    cfg: ModelConfig,
    layers: Vec<HipLayer>,
    embd: HipWeight,
    out_norm: HipBuffer,
    rope_factors: HipBuffer,
    output: Option<HipWeight>,
    kv: HipBuffer,
    /// Byte offset of each KV layer's region (layers differ in geometry on Gemma 4).
    kv_layer_off: Vec<usize>,
    /// Opt-in packed Q8 KV cache for the main model (MTP keeps its own FP16 KV).
    kv_mode: u32,
    kv_hadamard_k: bool,
    kv_hadamard_v: bool,
    pt_buf: HipBuffer,
    /// SWA ring pool (sliding-window layers use `swa.pt` instead of `pt_buf`).
    swa: Option<HipSwa>,
    /// Tokens per prefill chunk (see `PREFILL_BATCH_SMALL_MODEL`).
    prefill_batch: usize,
    pt_last: Vec<u32>,
    max_pages: usize,
    // Scratch buffers sized for PREFILL_BATCH (mixer & FFN groups aliased in one arena)
    toks_buf: HipBuffer,
    x: HipBuffer,
    xn: HipBuffer,
    qg: HipBuffer,
    q: HipBuffer,
    q_gate: HipBuffer,
    head_gate_buf: HipBuffer,
    k: HipBuffer,
    v: HipBuffer,
    attn: HipBuffer,
    o: HipBuffer,
    bcx: HipBuffer,
    sc_out: HipBuffer,
    qkv_raw: HipBuffer,
    qkv_conv: HipBuffer,
    z_buf: HipBuffer,
    alpha_buf: HipBuffer,
    beta_buf: HipBuffer,
    dn_out: HipBuffer,
    dn_norm: HipBuffer,
    gate: HipBuffer,
    up: HipBuffer,
    act: HipBuffer,
    // Quantized activation scratch
    xq: HipBuffer,
    xsc: HipBuffer,
    // Optional PrismML online Walsh-Hadamard transform state
    hdmd_block_size: u32,
    hdmd_signs: HashMap<u32, Arc<HipBuffer>>,
    embd_inv_hadamard: bool,
    // Split-K prefill scratch & decode split-K attention scratch
    split_buf: HipBuffer,
    attn_part_out: HipBuffer,
    attn_part_ml: HipBuffer,
    /// The same per slot (`MAX_SLOT_ATTN` of them) for the batched multi-slot attention.
    slots_part_out: HipBuffer,
    slots_part_ml: HipBuffer,
    // Device-resident [token, pos] metadata for static HIP Graph decode & verify
    step_meta: HipBuffer,
    /// Pinned host staging for `step_meta` (async H2D copy instead of a blocking hipMemcpy).
    meta_pinned: ocak_hip::HipPinnedBuffer,
    slot_meta: HipBuffer,
    /// KV slot -> RoPE position offset for every following token (M-RoPE models after an image).
    rope_delta: i32,
    /// Per-slot RoPE offsets of the multi-slot decode (`[PREFILL_BATCH]` i32, zero for text slots).
    slot_delta: HipBuffer,
    /// DeepStack feature rows per tapped decoder layer (`[PREFILL_BATCH][n_embd]` each); empty for text models.
    ds_bufs: Vec<HipBuffer>,
    /// `[PREFILL_BATCH][3]` (t, h, w) ids of the image patches in flight.
    img_pos_buf: HipBuffer,
    /// Set while an image batch runs: number of DeepStack layers to add.
    image_n_ds: Option<usize>,
    /// End position of a bidirectional image block being prefilled (see `ModelConfig::image_bidirectional`); 0 otherwise.
    image_vis_end: u32,
    /// The image batches being prefilled are audio (causal; see `Executor::set_media_audio`).
    media_audio: bool,
    /// Set while several sequences' decode steps run as one batch (Gemma 4 slots): row `b` takes the position and
    /// page-table slice of `slot_rows[b]` (empty: rows are consecutive tokens of one sequence).
    slot_rows: Vec<SlotRow>,
    graph_argmax: Option<HipGraphExec>,
    graph_logits: Option<HipGraphExec>,
    graph_embd: Option<HipGraphExec>,
    graph_verify_argmax: [Option<HipGraphExec>; 3],
    /// What the captured passes above multiply the queries by (`ModelConfig::query_scale`).
    graph_query_scale: f32,
    // Output buffers
    hidden_buf: HipBuffer,
    logits_buf: HipBuffer,
    multi_logits: Option<(usize, HipBuffer)>,
    argmax_pv: HipBuffer,
    argmax_pi: HipBuffer,
    argmax_out: HipBuffer,
    // Speculative verify scratch & recurrent state rollback snapshots (allocated lazily on first verify)
    rec_snaps: Option<Vec<(HipBuffer, Option<HipBuffer>)>>,
    /// Per-sequence recurrent states for hybrid multi-slot decoding, indexed by slot id.
    slot_states: Vec<Option<Vec<(HipBuffer, Option<HipBuffer>)>>>,
    rec_snap_slots: usize,
    verify_logits: Option<HipBuffer>,
    verify_argmax: Option<HipBuffer>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

impl HipExec {
    /// Stage `[token, pos]` for the decode/verify graphs: write the pinned buffer and enqueue
    /// an async copy on `self.stream` ahead of the graph launch. Every caller synchronizes the
    /// stream before returning, so the pinned bytes are never rewritten while a copy is pending.
    fn set_step_meta(&mut self, meta: [u32; 2]) -> Result<(), ocak_hip::HipError> {
        let full = [meta[0], meta[1], self.rope_delta as u32];
        self.meta_pinned.as_mut_slice()[..12].copy_from_slice(bytemuck::cast_slice(&full));
        // SAFETY: meta_pinned and step_meta live as long as self; the stream is synchronized
        // (by the caller) before meta_pinned is written again.
        unsafe { self.step_meta.upload_pinned_async(0, &self.meta_pinned, 12, &self.stream) }
    }

    /// The page table for a layer with sliding window `window` (0 = global attention).
    fn pt_for(&self, window: u32) -> &HipBuffer {
        match &self.swa {
            Some(s) if window > 0 => &s.pt,
            _ => &self.pt_buf,
        }
    }

    /// Uploads the SWA page table unless `swa.pt` already holds exactly these entries.
    fn upload_swa_pt(&mut self, want: &[u32]) -> Result<(), EngineError> {
        let Some(swa) = &mut self.swa else { return Ok(()) };
        if swa.last.len() >= want.len() && swa.last[..want.len()] == *want {
            return Ok(());
        }
        swa.pt
            .upload(bytemuck::cast_slice(want))
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        if swa.last.len() < want.len() {
            swa.last.resize(want.len(), 0);
        }
        swa.last[..want.len()].copy_from_slice(want);
        Ok(())
    }

    fn sync_page_table(&mut self, page_table: &[u32]) -> Result<(), EngineError> {
        if page_table.len() > self.max_pages {
            return Err(EngineError::KvExhausted);
        }
        if let Some(swa) = &self.swa {
            let mut want = Vec::new();
            swa.plan.fill_table(swa.lease, page_table.len(), &mut want);
            self.upload_swa_pt(&want)?;
        }
        if self.pt_last.as_slice() != page_table {
            self.pt_buf
                .upload(bytemuck::cast_slice(page_table))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.pt_last.clear();
            self.pt_last.extend_from_slice(page_table);
        }
        Ok(())
    }

    /// Gets the captured passes ready for `n` tokens from `pos` on, whose queries may need another scale than before (once in
    /// thousands of tokens). False when the tokens need different scales.
    fn sync_graph_scale(&mut self, pos: usize, n: usize) -> bool {
        if self.cfg.attn_temp.is_none() {
            return true;
        }
        let at = |i: usize| self.cfg.query_scale((pos as i64 + self.rope_delta as i64) as usize + i);
        let scale = at(0);
        if (1..n).any(|i| at(i) != scale) {
            return false;
        }
        if scale != self.graph_query_scale {
            self.graph_query_scale = scale;
            (self.graph_argmax, self.graph_logits, self.graph_embd) = (None, None, None);
            self.graph_verify_argmax = [None, None, None];
        }
        true
    }

    fn ensure_rec_snaps(&mut self, min_slots: usize) -> Result<(), EngineError> {
        let want = min_slots.max(default_mtp_drafts()).clamp(1, MAX_VERIFY - 1);
        if self.rec_snaps.is_some() && self.rec_snap_slots >= want {
            return Ok(());
        }
        // Reallocating snapshot buffers invalidates any captured verify graphs.
        self.graph_verify_argmax = [None, None, None];
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut snaps = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    snaps.push((self.ctx.alloc_buffer(state.size()).map_err(map_e)?, None));
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    let cs = self.ctx.alloc_buffer(conv_state.size() * want).map_err(map_e)?;
                    let ss = self.ctx.alloc_buffer(ssm_state.size() * want).map_err(map_e)?;
                    snaps.push((cs, Some(ss)));
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.rec_snaps = Some(snaps);
        self.rec_snap_slots = want;
        Ok(())
    }

    fn ensure_verify_bufs(&mut self) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        if self.verify_logits.is_none() {
            self.verify_logits = Some(self.ctx.alloc_buffer(MAX_VERIFY * self.cfg.n_vocab * 4).map_err(map_e)?);
        }
        if self.verify_argmax.is_none() {
            self.verify_argmax = Some(self.ctx.alloc_buffer(MAX_VERIFY * 4).map_err(map_e)?);
        }
        Ok(())
    }

    fn run_lm_head(&self, hidden_src: &HipBuffer) -> Result<(), EngineError> {
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        if head.hadamard {
            self.hadamard_q8(&self.stream, hidden_src, self.cfg.n_embd as u32, 1, None)
                .map_err(map_e)?;
        } else if head.ty.uses_q8_act() {
            self.kernels
                .quant_q8(&self.stream, hidden_src, &self.xq, &self.xsc, (self.cfg.n_embd / 32) as u32)
                .map_err(map_e)?;
        }
        self.qmv(head, &self.stream, hidden_src, &self.logits_buf).map_err(map_e)?;
        // Gemma 2 final logit soft-capping: every single-row LM-head path goes through here.
        if self.cfg.logit_softcap > 0.0 {
            self.ops
                .softcap(&self.stream, &self.logits_buf, self.cfg.logit_softcap, self.cfg.n_vocab as u32)
                .map_err(map_e)?;
        }
        Ok(())
    }
}

impl Executor for HipExec {
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let n = self.cfg.moe.as_ref()?.n_expert;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for ca in self.layers.iter().filter_map(|l| l.moe.as_ref().and_then(|m| m.cache.as_ref())) {
            ca.add_to(&mut t, n);
            any = true;
        }
        any.then_some(t)
    }

    fn swa_plan(&self) -> Option<&crate::swa_pool::SwaPlan> {
        self.swa.as_ref().map(|s| &s.plan)
    }

    fn set_swa_lease(&mut self, lease: usize) {
        if let Some(s) = &mut self.swa {
            s.lease = lease;
        }
    }

    fn name(&self) -> String {
        format!("HIP ({}, {})", self.ctx.info.name, self.ctx.info.gfx_arch)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    state.zero_async(&self.stream).map_err(map_e)?;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    conv_state.zero_async(&self.stream).map_err(map_e)?;
                    ssm_state.zero_async(&self.stream).map_err(map_e)?;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if self.cfg.spec().batched_decode {
            // Steps run through the batched layer loop (batch of one), not the decode graph.
            return self.forward_batch(&[token], pos, page_table, out);
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::Context(format!(
                "token id {token} out of range (n_vocab={})",
                self.cfg.n_vocab
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let meta = [token, pos as u32];
        self.set_step_meta(meta).map_err(map_e)?;
        self.sync_graph_scale(pos, 1);
        // The kernel profiler synchronizes after every launch, which cannot be captured into a graph.
        if std::env::var_os("OCAK_HIP_TRACE_LAYERS").is_some() || std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            self.record_decode_step(&self.stream, false).map_err(map_e)?;
        } else {
            if self.graph_logits.is_none() {
                let g = self.stream.capture_graph(|s| self.record_decode_step(s, false)).map_err(map_e)?;
                self.graph_logits = Some(g);
            }
            self.graph_logits.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
        }
        self.stream.synchronize().map_err(map_e)?;
        if out.hidden {
            self.xn.download_at(0, bytemuck::cast_slice_mut(&mut self.hidden)).map_err(map_e)?;
        }
        if out.logits {
            self.logits_buf
                .download(bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(map_e)?;
        }
        Ok(())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        if self.cfg.spec().batched_decode {
            self.forward_batch(
                &[token],
                pos,
                page_table,
                Out {
                    logits: true,
                    hidden: false,
                },
            )?;
            return Ok(self
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32));
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::Context(format!(
                "token id {token} out of range (n_vocab={})",
                self.cfg.n_vocab
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let meta = [token, pos as u32];
        self.set_step_meta(meta).map_err(map_e)?;
        self.sync_graph_scale(pos, 1);
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            self.record_decode_step(&self.stream, true).map_err(map_e)?;
        } else {
            if self.graph_argmax.is_none() {
                let g = self.stream.capture_graph(|s| self.record_decode_step(s, true)).map_err(map_e)?;
                self.graph_argmax = Some(g);
            }
            self.graph_argmax.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
        }
        self.stream.synchronize().map_err(map_e)?;
        let mut idx = [0u32; 1];
        self.argmax_out.download(bytemuck::cast_slice_mut(&mut idx)).map_err(map_e)?;
        Ok(Some(idx[0]))
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 && !self.cfg.spec().batched_decode {
            return self.forward(tokens[0], pos0, page_table, out);
        }
        for &tok in tokens {
            if tok as usize >= self.cfg.n_vocab {
                return Err(EngineError::Context(format!(
                    "token id {tok} out of range (n_vocab={})",
                    self.cfg.n_vocab
                )));
            }
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.prefill_batch).min(tokens.len())];
            let is_last = offset + chunk.len() == tokens.len();
            self.toks_buf.upload_at(0, bytemuck::cast_slice(chunk)).map_err(map_e)?;
            self.ops
                .embed_tokens_batch(
                    &self.stream,
                    &self.embd.buf,
                    self.embd.ty,
                    self.iq_tbl.as_deref(),
                    &self.toks_buf,
                    &self.x,
                    self.cfg.n_embd as u32,
                    chunk.len() as u32,
                )
                .map_err(map_e)?;
            self.maybe_inv_hadamard_embd(&self.stream, chunk.len() as u32).map_err(map_e)?;
            let read = is_last && (out.logits || out.hidden);
            let row = self.run_prompt_chunk(pos0 + offset, chunk.len(), read).map_err(map_e)?;

            if read {
                let last_off = row * self.cfg.n_embd * 4;
                self.hidden_buf
                    .copy_from_at_async(0, &self.xn, last_off, self.cfg.n_embd * 4, &self.stream)
                    .map_err(map_e)?;
                if out.logits {
                    self.run_lm_head(&self.hidden_buf)?;
                }
            }
            self.stream.synchronize().map_err(map_e)?;

            if is_last && out.hidden {
                self.hidden_buf
                    .download(bytemuck::cast_slice_mut(&mut self.hidden))
                    .map_err(map_e)?;
            }
            if is_last && out.logits {
                self.logits_buf
                    .download(bytemuck::cast_slice_mut(&mut self.logits))
                    .map_err(map_e)?;
                self.check_logits(pos0 + offset, chunk.len(), row).map_err(map_e)?;
            }
            offset += chunk.len();
        }
        Ok(())
    }

    fn collects_hiddens(&self) -> bool {
        true
    }

    fn forward_batch_collect_hiddens(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.forward_batch_collect_hiddens_inner(tokens, pos0, page_table, out, None)
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.forward_batch_collect_hiddens_inner(
            tokens,
            pos0,
            page_table,
            Out {
                logits: true,
                hidden: true,
            },
            Some(tail.max(1)),
        )
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        let Some((mut ls, mut hs)) = self.forward_verify_logits(&tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let l1 = ls.pop().unwrap();
        let l0 = ls.pop().unwrap();
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([l0, l1], [h0, h1])))
    }

    fn forward_verify2_argmax(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        let Some((idx, mut hs)) = self.forward_verify_argmax(&tokens, pos0, page_table)? else {
            return Ok(None);
        };
        let h1 = hs.pop().unwrap();
        let h0 = hs.pop().unwrap();
        Ok(Some(([idx[0], idx[1]], [h0, h1])))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        // The kernel profiler cannot run under graph capture: decline speculative verify so decode is plain.
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            return Ok(None);
        }
        let n = tokens.len();
        if !(2..=MAX_VERIFY).contains(&n) {
            return Ok(None);
        }
        self.ensure_rec_snaps(n - 1)?;
        self.ensure_verify_bufs()?;
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let ne = self.cfg.n_embd;
        let nv = self.cfg.n_vocab;

        self.toks_buf.upload_at(0, bytemuck::cast_slice(tokens)).map_err(map_e)?;
        self.ops
            .embed_tokens_batch(
                &self.stream,
                &self.embd.buf,
                self.embd.ty,
                self.iq_tbl.as_deref(),
                &self.toks_buf,
                &self.x,
                ne as u32,
                n as u32,
            )
            .map_err(map_e)?;
        self.maybe_inv_hadamard_embd(&self.stream, n as u32).map_err(map_e)?;
        self.run_layers_prefill(&self.stream, pos0, false, n, true).map_err(map_e)?;

        let v_logits = self.verify_logits.as_ref().unwrap();
        self.run_lm_head_batch(&self.stream, &self.xn, v_logits, n as u32, true)
            .map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)?;

        let mut l_all = vec![0f32; n * nv];
        let mut h_all = vec![0f32; n * ne];
        v_logits.download_at(0, bytemuck::cast_slice_mut(&mut l_all)).map_err(map_e)?;
        self.xn.download_at(0, bytemuck::cast_slice_mut(&mut h_all)).map_err(map_e)?;
        let ls: Vec<Vec<f32>> = l_all.chunks_exact(nv).map(|c| c.to_vec()).collect();
        let hs: Vec<Vec<f32>> = h_all.chunks_exact(ne).map(|c| c.to_vec()).collect();
        self.hidden.copy_from_slice(&hs[n - 1]);
        self.logits.copy_from_slice(&ls[n - 1]);
        Ok(Some((ls, hs)))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        // The kernel profiler cannot run under graph capture: decline speculative verify so decode is plain.
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            return Ok(None);
        }
        let n = tokens.len();
        if !(2..=MAX_VERIFY).contains(&n) {
            return Ok(None);
        }
        if !self.sync_graph_scale(pos0, n) {
            return Ok(None);
        }
        self.ensure_rec_snaps(n - 1)?;
        self.ensure_verify_bufs()?;
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let ne = self.cfg.n_embd;
        let nv = self.cfg.n_vocab;

        self.toks_buf.upload_at(0, bytemuck::cast_slice(tokens)).map_err(map_e)?;
        let meta = [0u32, pos0 as u32];
        self.set_step_meta(meta).map_err(map_e)?;

        if self.graph_verify_argmax[n - 2].is_none() {
            let g = self
                .stream
                .capture_graph(|s| {
                    self.ops.embed_tokens_batch(
                        s,
                        &self.embd.buf,
                        self.embd.ty,
                        self.iq_tbl.as_deref(),
                        &self.toks_buf,
                        &self.x,
                        ne as u32,
                        n as u32,
                    )?;
                    self.maybe_inv_hadamard_embd(s, n as u32)?;
                    self.run_layers_prefill(s, 0, true, n, true)?;
                    let head = self.output.as_ref().unwrap_or(&self.embd);
                    if head.hadamard {
                        self.hadamard_q8(s, &self.xn, ne as u32, n as u32, None)?;
                    } else if head.ty.uses_q8_act() {
                        self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, (n * ne / 32) as u32)?;
                    }
                    let v_logits = self.verify_logits.as_ref().unwrap();
                    let v_argmax = self.verify_argmax.as_ref().unwrap();
                    self.qmm(head, s, &self.xn, v_logits, n as u32)?;
                    for t in 0..n {
                        self.ops.argmax_at(
                            s,
                            v_logits,
                            t * nv * 4,
                            &self.argmax_pv,
                            &self.argmax_pi,
                            v_argmax,
                            t * 4,
                            nv as u32,
                        )?;
                    }
                    Ok(())
                })
                .map_err(map_e)?;
            self.graph_verify_argmax[n - 2] = Some(g);
        }
        self.graph_verify_argmax[n - 2]
            .as_ref()
            .unwrap()
            .launch(&self.stream)
            .map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)?;

        let v_argmax = self.verify_argmax.as_ref().unwrap();
        let mut idx = vec![0u32; n];
        let mut h_all = vec![0f32; n * ne];
        v_argmax.download_at(0, bytemuck::cast_slice_mut(&mut idx)).map_err(map_e)?;
        self.xn.download_at(0, bytemuck::cast_slice_mut(&mut h_all)).map_err(map_e)?;
        let hs: Vec<Vec<f32>> = h_all.chunks_exact(ne).map(|c| c.to_vec()).collect();
        self.hidden.copy_from_slice(&hs[n - 1]);
        Ok(Some((idx, hs)))
    }

    fn snapshot_recurrent(&mut self) -> Result<(), EngineError> {
        self.ensure_rec_snaps(1)?;
        let snaps = self.rec_snaps.as_ref().unwrap();
        if snaps.is_empty() {
            return Ok(());
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    snaps[idx]
                        .0
                        .copy_from_at_async(0, state, 0, state.size(), &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    snaps[idx]
                        .0
                        .copy_from_at_async(0, conv_state, 0, conv_state.size(), &self.stream)
                        .map_err(map_e)?;
                    snaps[idx]
                        .1
                        .as_ref()
                        .unwrap()
                        .copy_from_at_async(0, ssm_state, 0, ssm_state.size(), &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }

    fn max_verify_drafts(&self) -> usize {
        // ShortConv layers keep a single rollback snapshot, and only the Vulkan 2-token verify takes it.
        // Models with post-norms (Gemma, LFM3) decode through a fused post-norm + residual + norm + Q8 kernel
        // that the batched verify pass does not reproduce bit for bit, so drafts would not be lossless.
        // OCAK_HIP_FAST_MATH builds the verify path's activation quantizer with fast math while decode keeps the strict
        // fused kernels, so decode and verify can round differently (the engine turns MTP off for the same reason).
        if ocak_hip::fast_math_enabled()
            || self.cfg.has_post_norms
            || self
                .cfg
                .layer_kinds
                .iter()
                .any(|k| matches!(k, crate::config::LayerKind::ShortConv { .. }))
        {
            0
        } else {
            3
        }
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.prefill_batch
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if !self.cfg.is_hybrid {
            return Ok(false);
        }
        if self.slot_states.len() <= id {
            self.slot_states.resize_with(id + 1, || None);
        }
        if self.slot_states[id].is_some() {
            return Ok(true);
        }
        let mut v = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => match self.ctx.alloc_buffer(state.size()) {
                    Ok(b) => v.push((b, None)),
                    Err(_) => return Ok(false),
                },
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    match (self.ctx.alloc_buffer(conv_state.size()), self.ctx.alloc_buffer(ssm_state.size())) {
                        (Ok(a), Ok(b)) => v.push((a, Some(b))),
                        _ => return Ok(false),
                    }
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.slot_states[id] = Some(v);
        Ok(true)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.copy_slot_state(id, true)
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.copy_slot_state(id, false)
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(s) = self.slot_states.get_mut(id) {
            *s = None;
        }
    }

    fn supports_hybrid_slots(&self) -> bool {
        self.cfg.is_hybrid
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        let mut d = want_drafts.min(self.max_verify_drafts());
        while d >= 1 {
            if self.ensure_rec_snaps(d).is_ok() && self.ensure_verify_bufs().is_ok() {
                return d;
            }
            d -= 1;
        }
        0
    }

    fn supports_recurrent_export(&self) -> bool {
        true
    }

    fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.stream.synchronize().map_err(map_e)?;
        let mut out = Vec::new();
        for l in &self.layers {
            let mut grab = |b: &HipBuffer| -> Result<(), EngineError> {
                let at = out.len();
                out.resize(at + b.size(), 0u8);
                b.download(&mut out[at..]).map_err(map_e)
            };
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => grab(state)?,
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    grab(conv_state)?;
                    grab(ssm_state)?;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        Ok(Some(out))
    }

    fn import_recurrent(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut total = 0usize;
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => total += state.size(),
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => total += conv_state.size() + ssm_state.size(),
                HipMixer::FullAttn { .. } => {}
            }
        }
        if total != data.len() {
            return Ok(false);
        }
        self.stream.synchronize().map_err(map_e)?;
        let mut at = 0usize;
        for l in &self.layers {
            let mut put = |b: &HipBuffer| -> Result<(), EngineError> {
                let n = b.size();
                b.upload(&data[at..at + n]).map_err(map_e)?;
                at += n;
                Ok(())
            };
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => put(state)?,
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    put(conv_state)?;
                    put(ssm_state)?;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        Ok(true)
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let Some(snaps) = self.rec_snaps.as_ref() else {
            return Ok(());
        };
        if snaps.is_empty() {
            return Ok(());
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut idx = 0usize;
        for l in &self.layers {
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    if k != 0 {
                        return Err(EngineError::Unsupported("short-conv rollback beyond token 0".into()));
                    }
                    state
                        .copy_from_at_async(0, &snaps[idx].0, 0, state.size(), &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    let (cs, ss) = (conv_state.size(), ssm_state.size());
                    conv_state
                        .copy_from_at_async(0, &snaps[idx].0, k * cs, cs, &self.stream)
                        .map_err(map_e)?;
                    ssm_state
                        .copy_from_at_async(0, snaps[idx].1.as_ref().unwrap(), k * ss, ss, &self.stream)
                        .map_err(map_e)?;
                    idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }

    fn mtp_hip_verify_bytes(&self) -> u64 {
        // Mirrors ensure_rec_snaps + ensure_verify_bufs.
        let n_slots = default_mtp_drafts();
        let snaps: usize = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                HipMixer::ShortConv { state, .. } => state.size(),
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => (conv_state.size() + ssm_state.size()) * n_slots,
                HipMixer::FullAttn { .. } => 0,
            })
            .sum();
        (snaps + MAX_VERIFY * self.cfg.n_vocab * 4 + MAX_VERIFY * 4) as u64
    }

    fn mtp_hip_shared(&self) -> Option<HipMtpShared> {
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let head_hadamard = if head.hadamard {
            let signs = self.hdmd_signs.get(&head.k).map(Arc::clone);
            Some((signs, self.hdmd_block_size))
        } else {
            None
        };
        Some(HipMtpShared {
            ctx: Arc::clone(&self.ctx),
            kernels: Arc::clone(&self.kernels),
            iq_kernels: self.iq_kernels.as_ref().map(Arc::clone),
            iq_tbl: self.iq_tbl.as_ref().map(Arc::clone),
            ops: Arc::clone(&self.ops),
            hops: Arc::clone(&self.hops),
            head_buf: Arc::clone(&head.buf),
            head_ty: head.ty,
            head_k: head.k,
            head_m: head.m,
            head_hadamard,
        })
    }

    fn forward_embd(&mut self, embd: &[f32], pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if self.cfg.spec().batched_decode {
            return Err(EngineError::Unsupported(format!("{}: embedding input", self.cfg.arch)));
        }
        if embd.len() != self.cfg.n_embd {
            return Err(EngineError::Context(format!(
                "embedding length {} != n_embd {}",
                embd.len(),
                self.cfg.n_embd
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.x.upload_at(0, bytemuck::cast_slice(embd)).map_err(map_e)?;
        let meta = [0u32, pos as u32];
        self.set_step_meta(meta).map_err(map_e)?;
        self.sync_graph_scale(pos, 1);
        // OCAK_HIP_PROFILE synchronizes after every launch, which a stream capture does not allow: run eagerly then.
        if std::env::var_os("OCAK_HIP_PROFILE").is_some() {
            self.record_decode_step_inner(&self.stream, false, false).map_err(map_e)?;
        } else {
            if self.graph_embd.is_none() {
                let g = self
                    .stream
                    .capture_graph(|s| self.record_decode_step_inner(s, false, false))
                    .map_err(map_e)?;
                self.graph_embd = Some(g);
            }
            self.graph_embd.as_ref().unwrap().launch(&self.stream).map_err(map_e)?;
        }
        self.stream.synchronize().map_err(map_e)?;
        if out.hidden {
            self.xn.download_at(0, bytemuck::cast_slice_mut(&mut self.hidden)).map_err(map_e)?;
        }
        if out.logits {
            self.logits_buf
                .download(bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(map_e)?;
        }
        Ok(())
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        if delta != 0 {
            let factors = self.layers.iter().any(|l| {
                matches!(
                    &l.mixer,
                    HipMixer::FullAttn {
                        use_rope_factors: true,
                        ..
                    }
                )
            });
            if factors || self.cfg.is_hybrid {
                return Err(EngineError::Unsupported(
                    "rope position offset not implemented for this model on HIP".into(),
                ));
            }
        }
        self.rope_delta = delta as i32;
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.forward_image_batch(&[embd], &[deepstack.to_vec()], pos, &[rope], page_table, out)
    }

    fn set_media_audio(&mut self, audio: bool) {
        self.media_audio = audio;
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        let ne = self.cfg.n_embd;
        let n_ds = self.cfg.n_deepstack;
        let linear = self.cfg.image_linear_positions();
        if (self.cfg.rope_sections.is_none() && !linear)
            || self.cfg.is_hybrid
            || self.ds_bufs.len() != n_ds
            || embds.len() != rope.len()
            || embds.len() != deepstack.len()
            || embds.iter().any(|e| e.len() != ne)
            || deepstack.iter().any(|d| d.len() != n_ds || d.iter().any(|v| v.len() != ne))
        {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        let n = embds.len();
        // A bidirectional image block must be one batch: every token attends to keys written by the same pass.
        let bidir = self.cfg.image_bidirectional() && !self.media_audio;
        if bidir && n > self.prefill_batch {
            return Err(EngineError::Context(format!(
                "image of {n} tokens exceeds this model's image limit of {} tokens",
                self.prefill_batch
            )));
        }
        self.sync_page_table(page_table)?;
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let mut offset = 0usize;
        while offset < n {
            let end = (offset + self.prefill_batch).min(n);
            let cnt = end - offset;
            let is_last = end == n;
            let mut flat: Vec<f32> = Vec::with_capacity(cnt * ne);
            for e in &embds[offset..end] {
                flat.extend_from_slice(e);
            }
            self.x.upload_at(0, bytemuck::cast_slice(&flat)).map_err(map_e)?;
            for k in 0..n_ds {
                flat.clear();
                for d in &deepstack[offset..end] {
                    flat.extend_from_slice(d[k]);
                }
                self.ds_bufs[k].upload_at(0, bytemuck::cast_slice(&flat)).map_err(map_e)?;
            }
            self.img_pos_buf
                .upload_at(0, bytemuck::cast_slice(&rope[offset..end]))
                .map_err(map_e)?;
            self.embd_post(&self.stream, cnt as u32, false).map_err(map_e)?;
            if self.ple_tok.is_some() {
                // Gemma 4: image rows take the per-layer token row of token 0, as llama.cpp does.
                self.toks_buf.upload_at(0, bytemuck::cast_slice(&vec![0u32; cnt])).map_err(map_e)?;
            }
            self.image_n_ds = Some(n_ds);
            if bidir {
                self.image_vis_end = (pos0 + end) as u32;
            }
            let r = self.run_layers_prefill(&self.stream, pos0 + offset, false, cnt, false);
            self.image_n_ds = None;
            self.image_vis_end = 0;
            r.map_err(map_e)?;
            if is_last && (out.logits || out.hidden) {
                let last_off = (cnt - 1) * ne * 4;
                self.hidden_buf
                    .copy_from_at_async(0, &self.xn, last_off, ne * 4, &self.stream)
                    .map_err(map_e)?;
                if out.logits {
                    self.run_lm_head(&self.hidden_buf)?;
                }
            }
            self.stream.synchronize().map_err(map_e)?;
            if is_last && out.hidden {
                self.hidden_buf
                    .download(bytemuck::cast_slice_mut(&mut self.hidden))
                    .map_err(map_e)?;
            }
            if is_last && out.logits {
                self.logits_buf
                    .download(bytemuck::cast_slice_mut(&mut self.logits))
                    .map_err(map_e)?;
            }
            offset = end;
        }
        Ok(())
    }

    fn forward_multi_slot(&mut self, slots: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if slots.is_empty() || slots.len() > self.prefill_batch {
            return Ok(None);
        }
        if self.cfg.is_hybrid && !slots.iter().all(|s| matches!(self.slot_states.get(s.rec_slot), Some(Some(_)))) {
            return Ok(None);
        }
        for s in slots {
            if s.token as usize >= self.cfg.n_vocab {
                return Err(EngineError::Context(format!(
                    "token id {} out of range (n_vocab={})",
                    s.token, self.cfg.n_vocab
                )));
            }
        }
        let mut pt_packed = Vec::new();
        let mut slot_meta_host = Vec::with_capacity(slots.len() * 2);
        for s in slots {
            slot_meta_host.push(s.pos as u32);
            slot_meta_host.push(pt_packed.len() as u32);
            pt_packed.extend_from_slice(s.page_table);
        }
        if pt_packed.len() > self.max_pages {
            return Err(EngineError::Context("multi-slot page tables exceed GPU capacity".into()));
        }
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        self.pt_buf.upload_at(0, bytemuck::cast_slice(&pt_packed)).map_err(map_e)?;
        if let Some(swa) = &self.swa {
            let mut want = Vec::with_capacity(pt_packed.len());
            for s in slots {
                want.extend((0..s.page_table.len()).map(|p| swa.plan.page(s.swa_lease, p)));
            }
            self.upload_swa_pt(&want)?;
        }
        self.slot_meta.upload_at(0, bytemuck::cast_slice(&slot_meta_host)).map_err(map_e)?;
        let deltas: Vec<i32> = slots.iter().map(|s| s.rope_delta as i32).collect();
        self.slot_delta.upload_at(0, bytemuck::cast_slice(&deltas)).map_err(map_e)?;
        self.pt_last.clear();

        if slots.len() > 1 {
            let need_alloc = self.multi_logits.as_ref().is_none_or(|(cap, _)| *cap < slots.len());
            if need_alloc {
                let cap = slots.len().max(8);
                let buf = self.ctx.alloc_buffer(cap * self.cfg.n_vocab * 4).map_err(map_e)?;
                self.multi_logits = Some((cap, buf));
            }
        }

        let batch = slots.len();
        let b = batch as u32;
        let ne = self.cfg.n_embd as u32;
        let nh = self.cfg.n_head as u32;
        let hd = self.cfg.head_dim as u32;
        let qd = nh * hd;
        let eps = self.cfg.eps;
        let mode = self.cfg.rope_mode;

        let toks: Vec<u32> = slots.iter().map(|s| s.token).collect();
        self.toks_buf.upload_at(0, bytemuck::cast_slice(&toks)).map_err(map_e)?;
        if self.cfg.spec().batched_decode {
            // Batched-decode architectures decode through the batched layer loop: one row per slot.
            self.slot_rows = slots
                .iter()
                .enumerate()
                .map(|(bi, sl)| SlotRow {
                    pos: sl.pos as u32,
                    rope_pos: (sl.pos as i64 + sl.rope_delta) as u32,
                    pt_off: slot_meta_host[bi * 2 + 1] as usize,
                    pt_len: sl.page_table.len(),
                })
                .collect();
            let r = self.run_slot_rows(b);
            self.slot_rows.clear();
            r.map_err(map_e)?;
            let lbuf = if batch > 1 {
                &self.multi_logits.as_ref().unwrap().1
            } else {
                &self.logits_buf
            };
            let mut all = vec![0f32; batch * self.cfg.n_vocab];
            lbuf.download_at(0, bytemuck::cast_slice_mut(&mut all)).map_err(map_e)?;
            return Ok(Some(all.chunks_exact(self.cfg.n_vocab).map(|ch| ch.to_vec()).collect()));
        }

        let s = &self.stream;
        self.ops
            .embed_tokens_batch(
                s,
                &self.embd.buf,
                self.embd.ty,
                self.iq_tbl.as_deref(),
                &self.toks_buf,
                &self.x,
                ne,
                b,
            )
            .map_err(map_e)?;
        self.maybe_inv_hadamard_embd(s, b).map_err(map_e)?;
        if let Some(first) = self.layers.first() {
            self.pre_norm(s, first.attn_norm.as_ref(), ne, b, false).map_err(map_e)?;
        }

        let mut rec_idx = 0usize;
        for (li, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                HipMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    l_cache,
                    ..
                } => {
                    if in_proj.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None).map_err(map_e)?;
                    } else if in_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(in_proj, s, &self.xn, &self.bcx, b).map_err(map_e)?;
                    // Each slot's conv state is its own: one single-token step per slot on row views.
                    let (bcx_row, out_row) = (3 * self.cfg.n_embd * 4, self.cfg.n_embd * 4);
                    for (bi, sl) in slots.iter().enumerate() {
                        let st = &self.slot_states[sl.rec_slot].as_ref().unwrap()[rec_idx].0;
                        let bv = self.bcx.sub_buffer(bi * bcx_row, bcx_row).map_err(map_e)?;
                        let ov = self.sc_out.sub_buffer(bi * out_row, out_row).map_err(map_e)?;
                        self.hops.shortconv_step(s, &bv, conv_w, st, &ov, ne, *l_cache, 1).map_err(map_e)?;
                    }
                    if out_proj.hadamard {
                        self.hadamard_q8(s, &self.sc_out, out_proj.k, b, None).map_err(map_e)?;
                    } else if out_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.sc_out, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(out_proj, s, &self.sc_out, &self.o, b).map_err(map_e)?;
                    rec_idx += 1;
                }
                HipMixer::DeltaNet {
                    wqkv,
                    wgate,
                    walpha,
                    wbeta,
                    wout,
                    conv_w,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                    ..
                } => {
                    if wqkv.hadamard || wgate.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None).map_err(map_e)?;
                    } else if wqkv.ty.uses_q8_act() || wgate.ty.uses_q8_act() || walpha.ty.uses_q8_act() || wbeta.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(wqkv, s, &self.xn, &self.qkv_raw, b).map_err(map_e)?;
                    self.qmm(wgate, s, &self.xn, &self.z_buf, b).map_err(map_e)?;
                    self.qmm(walpha, s, &self.xn, &self.alpha_buf, b).map_err(map_e)?;
                    self.qmm(wbeta, s, &self.xn, &self.beta_buf, b).map_err(map_e)?;
                    let (r_qkv, r_al, r_be) = (wqkv.m as usize * 4, walpha.m as usize * 4, wbeta.m as usize * 4);
                    let (r_conv, r_dn) = (*conv_ch as usize * 4, (*n_v_heads * *state_dim) as usize * 4);
                    for (bi, sl) in slots.iter().enumerate() {
                        let (cs, ss) = {
                            let p = &self.slot_states[sl.rec_slot].as_ref().unwrap()[rec_idx];
                            (&p.0, p.1.as_ref().unwrap())
                        };
                        let qkv_v = self.qkv_raw.sub_buffer(bi * r_qkv, r_qkv).map_err(map_e)?;
                        let al_v = self.alpha_buf.sub_buffer(bi * r_al, r_al).map_err(map_e)?;
                        let be_v = self.beta_buf.sub_buffer(bi * r_be, r_be).map_err(map_e)?;
                        let conv_v = self.qkv_conv.sub_buffer(bi * r_conv, r_conv).map_err(map_e)?;
                        let dn_v = self.dn_out.sub_buffer(bi * r_dn, r_dn).map_err(map_e)?;
                        self.hops
                            .ssm_conv_silu(s, &qkv_v, conv_w, cs, &conv_v, *conv_ch, *k_conv, 1)
                            .map_err(map_e)?;
                        self.hops
                            .deltanet_step(
                                s, &conv_v, &al_v, &be_v, dt_bias, ssm_a, ss, &dn_v, *n_k_heads, *n_v_heads, *state_dim, eps, 1,
                            )
                            .map_err(map_e)?;
                    }
                    self.hops
                        .gated_rms_norm(
                            s,
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            b,
                        )
                        .map_err(map_e)?;
                    if wout.hadamard {
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        self.hadamard_q8(s, &self.dn_norm, wout.k, b, perm).map_err(map_e)?;
                    } else if wout.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.dn_norm, &self.xq, &self.xsc, (batch * wout.k as usize / 32) as u32)
                            .map_err(map_e)?;
                    }
                    self.qmm(wout, s, &self.dn_norm, &self.o, b).map_err(map_e)?;
                    rec_idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
            if let HipMixer::FullAttn {
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                bo,
                attn_sinks,
                q_norm,
                k_norm,
                gated_q,
                n_head_kv,
                n_rot: nr,
                kv_layer_idx,
                sliding_window,
                rope_base,
                use_rope_factors,
                head_gate_w,
                attn_gate_w,
                ..
            } = &l.mixer
            {
                let kv_dim = (*n_head_kv * hd) as usize;
                let need_q8 = wq.ty.uses_q8_act()
                    || wk.ty.uses_q8_act()
                    || wv.ty.uses_q8_act()
                    || head_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act())
                    || attn_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act());
                if wq.hadamard || wk.hadamard || wv.hadamard {
                    self.hadamard_q8(s, &self.xn, ne, b, None).map_err(map_e)?;
                } else if need_q8 {
                    self.kernels
                        .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)
                        .map_err(map_e)?;
                }
                let q_dst = if *gated_q { &self.qg } else { &self.q };
                self.qmm(wq, s, &self.xn, q_dst, b).map_err(map_e)?;
                self.qmm(wk, s, &self.xn, &self.k, b).map_err(map_e)?;
                self.qmm(wv, s, &self.xn, &self.v, b).map_err(map_e)?;
                if let Some(hgw) = head_gate_w {
                    self.qmm(hgw, s, &self.xn, &self.head_gate_buf, b).map_err(map_e)?;
                }
                if let Some(agw) = attn_gate_w {
                    self.qmm(agw, s, &self.xn, &self.q_gate, b).map_err(map_e)?;
                }
                if *gated_q {
                    self.hops.split_qg(s, &self.qg, &self.q, &self.q_gate, nh, hd, b).map_err(map_e)?;
                }
                if let Some(bq) = bq {
                    self.ops.add_bias(s, &self.q, bq, qd, b).map_err(map_e)?;
                }
                if let Some(bk) = bk {
                    self.ops.add_bias(s, &self.k, bk, *n_head_kv * hd, b).map_err(map_e)?;
                }
                if let Some(bv) = bv {
                    self.ops.add_bias(s, &self.v, bv, *n_head_kv * hd, b).map_err(map_e)?;
                }
                if let Some(qn) = q_norm {
                    let (qh, qhd) = qk_norm_dims(&self.cfg, nh, hd);
                    self.ops.rms_norm_heads(s, &self.q, qn, qhd, b * qh, eps).map_err(map_e)?;
                }
                if let Some(kn) = k_norm {
                    let (kh, khd) = qk_norm_dims(&self.cfg, *n_head_kv, hd);
                    self.ops.rms_norm_heads(s, &self.k, kn, khd, b * kh, eps).map_err(map_e)?;
                }
                let rope_pos = slots.iter().map(|sl| (sl.pos as i64 + sl.rope_delta) as usize);
                self.grow_queries(s, qd, rope_pos).map_err(map_e)?;

                let kv_off = self.kv_layer_off[*kv_layer_idx];
                if *use_rope_factors {
                    let q_stride_bytes = qd as usize * 4;
                    let kv_stride_bytes = kv_dim * 4;
                    for (bi, slot) in slots.iter().enumerate() {
                        let q_b = self.q.sub_buffer(bi * q_stride_bytes, q_stride_bytes).map_err(map_e)?;
                        let k_b = self.k.sub_buffer(bi * kv_stride_bytes, kv_stride_bytes).map_err(map_e)?;
                        self.hops
                            .rope_ext_or_meta(
                                s,
                                &q_b,
                                &k_b,
                                &self.rope_factors,
                                nh,
                                *n_head_kv,
                                hd,
                                *nr,
                                // M-RoPE models shift the text positions after an image: same as the other paths.
                                (slot.pos as i64 + slot.rope_delta) as u32,
                                None,
                                mode,
                                *rope_base,
                                true,
                                1,
                            )
                            .map_err(map_e)?;
                    }
                } else {
                    self.ops
                        .rope_slots(s, &self.q, &self.slot_meta, &self.slot_delta, nh, hd, *nr, *rope_base, mode, b)
                        .map_err(map_e)?;
                    self.ops
                        .rope_slots(
                            s,
                            &self.k,
                            &self.slot_meta,
                            &self.slot_delta,
                            *n_head_kv,
                            hd,
                            *nr,
                            *rope_base,
                            mode,
                            b,
                        )
                        .map_err(map_e)?;
                }
                // The KV layouts with rotated keys / values (`OCAK_KV_QUANT=hk8v4` and the like).
                let rot = Self::kv_hadamard_bs(hd);
                let (rot_k, rot_v) = (rot.filter(|_| self.kv_hadamard_k), rot.filter(|_| self.kv_hadamard_v));
                if let Some(bs) = rot_k {
                    for (x, dim) in [(&self.q, qd), (&self.k, *n_head_kv * hd)] {
                        self.ops.hadamard(s, x, None, x, dim, bs, b, false, None).map_err(map_e)?;
                    }
                }
                if let Some(bs) = rot_v {
                    self.ops
                        .hadamard(s, &self.v, None, &self.v, *n_head_kv * hd, bs, b, false, None)
                        .map_err(map_e)?;
                }
                self.ops
                    .kv_write_slots(
                        s,
                        &self.k,
                        &self.v,
                        &self.kv,
                        kv_off,
                        self.pt_for(*sliding_window),
                        &self.slot_meta,
                        *n_head_kv * hd,
                        b,
                        self.kv_mode,
                    )
                    .map_err(map_e)?;
                // Every slot runs the single-sequence decode attention (GQA-grouped, 32-way split-K) on its own query
                // row, page-table slice and position, all slots in one launch pair (grid z = slot). The one-wave-per-
                // (head, slot) `attention_slots` kernel walked the whole context serially: two requests at 7k tokens
                // decoded at 2-3 tok/s. Past `MAX_SLOT_ATTN` slots, one launch pair per slot.
                self.ops.set_attn_sinks(attn_sinks.as_ref());
                let splits = if hd > 256 { WIDE_ATTN_SPLITS } else { DECODE_ATTN_SPLITS };
                if slots.len() <= MAX_SLOT_ATTN {
                    self.ops
                        .attention_decode_split_slots(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.slot_meta,
                            &self.slots_part_out,
                            &self.slots_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            splits,
                            self.kv_mode,
                            b,
                            self.cfg.attn_softcap,
                        )
                        .map_err(map_e)?;
                } else {
                    let row_bytes = qd as usize * 4;
                    for (bi, slot) in slots.iter().enumerate() {
                        let q_b = self.q.sub_buffer(bi * row_bytes, row_bytes).map_err(map_e)?;
                        let out_b = self.attn.sub_buffer(bi * row_bytes, row_bytes).map_err(map_e)?;
                        let pt_off = slot_meta_host[bi * 2 + 1] as usize;
                        let pt_b = self
                            .pt_for(*sliding_window)
                            .sub_buffer(pt_off * 4, slot.page_table.len().max(1) * 4)
                            .map_err(map_e)?;
                        self.ops
                            .attention_decode_split_or_meta(
                                s,
                                &q_b,
                                &self.kv,
                                kv_off,
                                &pt_b,
                                slot.pos as u32,
                                None,
                                &self.attn_part_out,
                                &self.attn_part_ml,
                                &out_b,
                                nh,
                                *n_head_kv,
                                hd,
                                *sliding_window,
                                splits,
                                self.kv_mode,
                                self.cfg.attn_softcap,
                            )
                            .map_err(map_e)?;
                    }
                }

                self.ops.set_attn_sinks(None);
                if let Some(bs) = rot_v {
                    self.ops
                        .hadamard(s, &self.attn, None, &self.attn, qd, bs, b, true, None)
                        .map_err(map_e)?;
                }
                if *gated_q || attn_gate_w.is_some() {
                    self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, b * qd).map_err(map_e)?;
                }
                if head_gate_w.is_some() {
                    self.hops
                        .mul_head_sigmoid(s, &self.attn, &self.head_gate_buf, nh, hd, b)
                        .map_err(map_e)?;
                }
                self.record_wo_batch(s, wo, b).map_err(map_e)?;
                if let Some(bo) = bo {
                    self.ops.add_bias(s, &self.o, bo, ne, b).map_err(map_e)?;
                }
            }

            if let Some(pan) = &l.post_attn_norm {
                self.kernels
                    .rms_norm(s, &self.o, pan, &self.o, ne, b, self.cfg.post_eps)
                    .map_err(map_e)?;
            }
            self.add_next_norm_batch(s, l.ffn_norm.as_ref(), ne, b).map_err(map_e)?;

            self.record_ffn_batch(s, l, b, false).map_err(map_e)?;

            if let Some(pfn) = &l.post_ffw_norm {
                self.kernels
                    .rms_norm(s, &self.o, pfn, &self.o, ne, b, self.cfg.post_eps)
                    .map_err(map_e)?;
            }
            let next_norm = if li + 1 < self.layers.len() {
                self.layers[li + 1].attn_norm.as_ref()
            } else {
                Some(&self.out_norm)
            };
            if self.cfg.loop_norm_after(li) {
                self.ops.add(s, &self.x, &self.o, &self.x, ne * b).map_err(map_e)?;
                self.kernels
                    .rms_norm(s, &self.x, &self.out_norm, &self.x, ne, b, eps)
                    .map_err(map_e)?;
                self.pre_norm(s, next_norm, ne, b, false).map_err(map_e)?;
            } else {
                self.add_next_norm_batch(s, next_norm, ne, b).map_err(map_e)?;
            }
        }

        let lbuf = if batch > 1 {
            &self.multi_logits.as_ref().unwrap().1
        } else {
            &self.logits_buf
        };
        self.run_lm_head_batch(s, &self.xn, lbuf, b, true).map_err(map_e)?;
        self.stream.synchronize().map_err(map_e)?;

        let mut all = vec![0f32; batch * self.cfg.n_vocab];
        lbuf.download_at(0, bytemuck::cast_slice_mut(&mut all)).map_err(map_e)?;
        let out: Vec<Vec<f32>> = all.chunks_exact(self.cfg.n_vocab).map(|ch| ch.to_vec()).collect();
        Ok(Some(out))
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

impl HipExec {
    /// The layers and LM head for `b` slot rows (`slot_rows` set, tokens in `toks_buf`), logits to the multi-slot buffer.
    fn run_slot_rows(&self, b: u32) -> Result<(), ocak_hip::HipError> {
        let s = &self.stream;
        self.ops.embed_tokens_batch(
            s,
            &self.embd.buf,
            self.embd.ty,
            self.iq_tbl.as_deref(),
            &self.toks_buf,
            &self.x,
            self.cfg.n_embd as u32,
            b,
        )?;
        self.maybe_inv_hadamard_embd(s, b)?;
        self.run_layers_prefill(s, 0, false, b as usize, false)?;
        let lbuf = if b > 1 {
            &self.multi_logits.as_ref().expect("multi-slot logits").1
        } else {
            &self.logits_buf
        };
        self.run_lm_head_batch(s, &self.xn, lbuf, b, true)?;
        s.synchronize()
    }

    /// Copies the working recurrent state to (`to_slot`) or from slot `id`'s state buffers.
    fn copy_slot_state(&self, id: usize, to_slot: bool) -> Result<(), EngineError> {
        let map_e = |e: ocak_hip::HipError| EngineError::Backend(e.to_string());
        let Some(Some(slot)) = self.slot_states.get(id) else {
            return Err(EngineError::Backend(format!("recurrent slot {id} not allocated")));
        };
        let mut idx = 0usize;
        for l in &self.layers {
            let cp = |work: &HipBuffer, held: &HipBuffer| -> Result<(), EngineError> {
                if to_slot {
                    held.copy_from_at_async(0, work, 0, work.size(), &self.stream).map_err(map_e)
                } else {
                    work.copy_from_at_async(0, held, 0, work.size(), &self.stream).map_err(map_e)
                }
            };
            match &l.mixer {
                HipMixer::ShortConv { state, .. } => {
                    cp(state, &slot[idx].0)?;
                    idx += 1;
                }
                HipMixer::DeltaNet { conv_state, ssm_state, .. } => {
                    cp(conv_state, &slot[idx].0)?;
                    cp(ssm_state, slot[idx].1.as_ref().unwrap())?;
                    idx += 1;
                }
                HipMixer::FullAttn { .. } => {}
            }
        }
        self.stream.synchronize().map_err(map_e)
    }
}

#[cfg(test)]
mod tests;
