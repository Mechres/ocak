//! Prompt batches and verification.

use super::*;

/// Computes `(first_row_in_chunk, row_count)` to download for a prefill chunk `[offset .. offset + chunk_len]`
/// of a `total`-token batch when only the final `tail` rows are needed (`None` = all rows).
/// Returns `None` when the entire chunk lies before the requested tail.
pub(super) fn tail_chunk_window(total: usize, offset: usize, chunk_len: usize, tail: Option<usize>) -> Option<(usize, usize)> {
    let keep_from = match tail {
        Some(t) => total.saturating_sub(t.max(1)),
        None => 0,
    };
    let chunk_end = offset + chunk_len;
    if chunk_end <= keep_from {
        return None;
    }
    let first = keep_from.saturating_sub(offset);
    Some((first, chunk_len - first))
}

impl HipExec {
    /// Runs all transformer layers for a prefill/verify batch (`2..=PREFILL_BATCH`) starting at `pos0`.
    /// When `use_meta` is true, reads `pos0` from `self.step_meta[1]` so the pass can be captured in a HIP Graph.
    /// When `snap_after` is true (speculative verify, `batch <= MAX_VERIFY`), saves post-token
    /// recurrent state snapshots for tokens `0..batch - 1` into `self.rec_snaps`.
    pub(super) fn run_layers_prefill(
        &self,
        s: &HipStream,
        pos0: usize,
        use_meta: bool,
        batch: usize,
        snap_after: bool,
    ) -> Result<(), ocak_hip::HipError> {
        self.run_layer_range(s, pos0, use_meta, batch, snap_after, 0..self.layers.len())
    }

    /// Runs a prompt chunk of `batch` tokens and returns the row of `self.xn` that holds the last token's output (nothing
    /// useful when `read` is false). Gemma 4 E2B / E4B: the last layers only read the KV cache of earlier ones, so they run
    /// for the last token alone, and not at all when nothing reads the output.
    pub(super) fn run_prompt_chunk(&self, pos0: usize, batch: usize, read: bool) -> Result<usize, ocak_hip::HipError> {
        let (s, n_layer, readers) = (&self.stream, self.layers.len(), self.cfg.first_kv_reader());
        if batch < 2 || readers == n_layer {
            self.run_layers_prefill(s, pos0, false, batch, false)?;
            return Ok(batch - 1);
        }
        self.run_layer_range(s, pos0, false, batch, false, 0..readers)?;
        if read {
            let last = batch - 1;
            let (row, d) = (self.cfg.n_embd * 4, self.cfg.per_layer_dim * 4);
            self.x.copy_from_at_async(0, &self.x, last * row, row, s)?;
            if self.ple_tok.is_some() {
                for l in readers..n_layer {
                    let at = l * self.prefill_batch * d;
                    self.ple_buf.copy_from_at_async(at, &self.ple_buf, at + last * d, d, s)?;
                }
            }
            self.run_layer_range(s, pos0 + last, false, 1, false, readers..n_layer)?;
        }
        Ok(0)
    }

    /// `run_layers_prefill` for some of the layers; a range that does not start at layer 0 goes on from `self.x`.
    fn run_layer_range(
        &self,
        s: &HipStream,
        pos0: usize,
        use_meta: bool,
        batch: usize,
        snap_after: bool,
        layers: std::ops::Range<usize>,
    ) -> Result<(), ocak_hip::HipError> {
        let b = batch as u32;
        let ne = self.cfg.n_embd as u32;
        let eps = self.cfg.eps;
        let mode = self.cfg.rope_mode;
        let meta = if use_meta { Some(&self.step_meta) } else { None };
        // RoPE position of the first token (the meta kernels add `step_meta[2]` themselves).
        let rpos0 = (pos0 as i64 + self.rope_delta as i64) as u32;
        let mut rec_snap_idx = 0usize;

        if let Some(ple_tok) = self.ple_tok.as_ref().filter(|_| layers.start == 0) {
            // Gemma 4 per-layer inputs for every layer at once (see `ple_combine_f32`); `toks_buf` holds the tokens.
            let d = self.cfg.per_layer_dim;
            let total = (d * self.cfg.n_layer) as u32;
            self.ops.embed_tokens_batch(
                s,
                &ple_tok.buf,
                ple_tok.ty,
                self.iq_tbl.as_deref(),
                &self.toks_buf,
                &self.ple_raw,
                total,
                b,
            )?;
            if self.ple_proj.first().is_some_and(|w| w.ty.uses_q8_act()) {
                self.kernels
                    .quant_q8(s, &self.x, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
            }
            for (l, w) in self.ple_proj.iter().enumerate() {
                let dst = self.ple_tmp.sub_buffer(l * self.prefill_batch * d * 4, batch * d * 4)?;
                self.qmm(w, s, &self.x, &dst, b)?;
            }
            self.ops.ple_combine(
                s,
                &self.ple_tmp,
                &self.ple_raw,
                self.ple_proj_norm.as_ref().expect("ple norm"),
                &self.ple_buf,
                d as u32,
                self.cfg.n_layer as u32,
                self.prefill_batch as u32,
                b,
                eps,
                1.0 / (self.cfg.n_embd as f32).sqrt(),
            )?;
        }
        if let Some(first) = self.layers.get(layers.start) {
            self.pre_norm(s, first.attn_norm.as_ref(), ne, b, false)?;
        }

        let trace = std::env::var_os("OCAK_HIP_TRACE_LAYERS").is_some();
        for (li, l) in self.layers.iter().enumerate().take(layers.end).skip(layers.start) {
            match &l.mixer {
                HipMixer::FullAttn {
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
                    head_dim: layer_hd,
                    n_head: layer_nh,
                    n_rot: layer_nr,
                    writes_kv,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                } => {
                    // Per-layer geometry (equals the model-wide values except for Gemma 4) and the kernel bundle
                    // that handles this head width.
                    let (hd, nh, nr) = (*layer_hd, *layer_nh, *layer_nr);
                    let ops: &HipDenseOps = if hd > 256 {
                        self.ops_wide.as_deref().expect("wide ops")
                    } else {
                        &self.ops
                    };
                    ops.set_attn_sinks(attn_sinks.as_ref());
                    if wq.hadamard || wk.hadamard || wv.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None)?;
                    } else if wq.ty.uses_q8_act()
                        || wk.ty.uses_q8_act()
                        || wv.ty.uses_q8_act()
                        || head_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act())
                        || attn_gate_w.as_ref().is_some_and(|w| w.ty.uses_q8_act())
                    {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    let q_dst = if *gated_q { &self.qg } else { &self.q };
                    if use_meta {
                        let sb = &self.stream_b;
                        let sc = &self.stream_c;
                        self.ev_fork.record(s)?;
                        sb.wait_event(&self.ev_fork)?;
                        sc.wait_event(&self.ev_fork)?;
                        self.qmm(wq, s, &self.xn, q_dst, b)?;
                        self.qmm(wk, sb, &self.xn, &self.k, b)?;
                        self.qmm(wv, sc, &self.xn, &self.v, b)?;
                        if let Some(hgw) = head_gate_w {
                            self.qmm(hgw, sc, &self.xn, &self.head_gate_buf, b)?;
                        }
                        if let Some(agw) = attn_gate_w {
                            self.qmm(agw, sb, &self.xn, &self.q_gate, b)?;
                        }
                        self.ev_join_b.record(sb)?;
                        self.ev_join_c.record(sc)?;
                        s.wait_event(&self.ev_join_b)?;
                        s.wait_event(&self.ev_join_c)?;
                    } else {
                        self.qmm(wq, s, &self.xn, q_dst, b)?;
                        if *writes_kv {
                            self.qmm(wk, s, &self.xn, &self.k, b)?;
                            self.qmm(wv, s, &self.xn, &self.v, b)?;
                        }
                        if let Some(hgw) = head_gate_w {
                            self.qmm(hgw, s, &self.xn, &self.head_gate_buf, b)?;
                        }
                        if let Some(agw) = attn_gate_w {
                            self.qmm(agw, s, &self.xn, &self.q_gate, b)?;
                        }
                    }

                    if *gated_q {
                        self.hops.split_qg(s, &self.qg, &self.q, &self.q_gate, nh, hd, b)?;
                    }
                    if let Some(bq) = bq {
                        self.ops.add_bias(s, &self.q, bq, nh * hd, b)?;
                    }
                    if let Some(bk) = bk {
                        self.ops.add_bias(s, &self.k, bk, *n_head_kv * hd, b)?;
                    }
                    if let Some(bv) = bv {
                        self.ops.add_bias(s, &self.v, bv, *n_head_kv * hd, b)?;
                    }
                    if let Some(qn) = q_norm {
                        let (qh, qhd) = qk_norm_dims(&self.cfg, nh, hd);
                        self.ops.rms_norm_heads(s, &self.q, qn, qhd, qh * b, eps)?;
                    }
                    if use_meta {
                        if self.graph_query_scale != 1.0 {
                            self.ops.scale(s, &self.q, self.graph_query_scale, nh * hd * b)?;
                        }
                    } else if self.slot_rows.is_empty() {
                        self.grow_queries(s, nh * hd, (rpos0 as usize..).take(batch))?;
                    } else {
                        self.grow_queries(s, nh * hd, self.slot_rows.iter().map(|r| r.rope_pos as usize))?;
                    }
                    if *writes_kv {
                        if let Some(kn) = k_norm {
                            let (kh, khd) = qk_norm_dims(&self.cfg, *n_head_kv, hd);
                            self.ops.rms_norm_heads(s, &self.k, kn, khd, kh * b, eps)?;
                        }
                        if self.cfg.spec().v_norm_unweighted {
                            // Unweighted per-head V normalization (e.g. Gemma 4).
                            self.ops.rms_norm_heads(s, &self.v, &self.ones, hd, *n_head_kv * b, eps)?;
                        }
                    }

                    if !self.slot_rows.is_empty() {
                        // One decode step per sequence: each row has its own position and page table (device-side in
                        // `slot_meta`, rope offsets in `slot_delta`), so RoPE, the KV write and the attention each
                        // take one launch for all rows, not one per row.
                        let (q_row, k_row) = ((nh * hd) as usize * 4, (*n_head_kv * hd) as usize * 4);
                        let kv_off = self.kv_layer_off[*kv_layer_idx];
                        let pt = self.pt_for(*sliding_window);
                        let n_rows = self.slot_rows.len() as u32;
                        if *use_rope_factors {
                            for (bi, r) in self.slot_rows.iter().enumerate() {
                                let q_b = self.q.sub_buffer(bi * q_row, q_row)?;
                                let k_b = self.k.sub_buffer(bi * k_row, k_row)?;
                                let nkv = if *writes_kv { *n_head_kv } else { 0 };
                                self.hops.rope_ext_or_meta(
                                    s,
                                    &q_b,
                                    &k_b,
                                    &self.rope_factors,
                                    nh,
                                    nkv,
                                    hd,
                                    nr,
                                    r.rope_pos,
                                    None,
                                    mode,
                                    *rope_base,
                                    true,
                                    1,
                                )?;
                            }
                        } else {
                            ops.rope_slots(s, &self.q, &self.slot_meta, &self.slot_delta, nh, hd, nr, *rope_base, mode, n_rows)?;
                            if *writes_kv {
                                ops.rope_slots(
                                    s,
                                    &self.k,
                                    &self.slot_meta,
                                    &self.slot_delta,
                                    *n_head_kv,
                                    hd,
                                    nr,
                                    *rope_base,
                                    mode,
                                    n_rows,
                                )?;
                            }
                        }
                        if let Some(bs) = self.kv_hadamard_k.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                            self.ops.hadamard(s, &self.q, None, &self.q, nh * hd, bs, n_rows, false, None)?;
                            if *writes_kv {
                                self.ops
                                    .hadamard(s, &self.k, None, &self.k, *n_head_kv * hd, bs, n_rows, false, None)?;
                            }
                        }
                        if *writes_kv {
                            if let Some(bs) = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                                self.ops
                                    .hadamard(s, &self.v, None, &self.v, *n_head_kv * hd, bs, n_rows, false, None)?;
                            }
                            ops.kv_write_slots(
                                s,
                                &self.k,
                                &self.v,
                                &self.kv,
                                kv_off,
                                pt,
                                &self.slot_meta,
                                *n_head_kv * hd,
                                n_rows,
                                self.kv_mode,
                            )?;
                        }
                        self.ops.set_attn_sinks(attn_sinks.as_ref());
                        let splits = if hd > 256 { WIDE_ATTN_SPLITS } else { DECODE_ATTN_SPLITS };
                        if self.slot_rows.len() <= MAX_SLOT_ATTN {
                            ops.attention_decode_split_slots(
                                s,
                                &self.q,
                                &self.kv,
                                kv_off,
                                pt,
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
                                n_rows,
                                self.cfg.attn_softcap,
                            )?;
                        } else {
                            for (bi, r) in self.slot_rows.iter().enumerate() {
                                let q_b = self.q.sub_buffer(bi * q_row, q_row)?;
                                let out_b = self.attn.sub_buffer(bi * q_row, q_row)?;
                                let pt_b = pt.sub_buffer(r.pt_off * 4, r.pt_len.max(1) * 4)?;
                                ops.attention_decode_split_or_meta(
                                    s,
                                    &q_b,
                                    &self.kv,
                                    kv_off,
                                    &pt_b,
                                    r.pos,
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
                                )?;
                            }
                        }
                    } else {
                        if let (Some(_), Some(sec)) = (self.image_n_ds, self.cfg.rope_sections) {
                            self.ops.rope_imrope_batch(
                                s,
                                &self.q,
                                &self.k,
                                &self.img_pos_buf,
                                nh,
                                *n_head_kv,
                                hd,
                                nr,
                                *rope_base,
                                [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
                                b,
                            )?;
                        } else if *use_rope_factors {
                            self.hops.rope_ext_or_meta(
                                s,
                                &self.q,
                                &self.k,
                                &self.rope_factors,
                                nh,
                                if *writes_kv { *n_head_kv } else { 0 },
                                hd,
                                nr,
                                pos0 as u32,
                                meta,
                                mode,
                                *rope_base,
                                true,
                                b,
                            )?;
                        } else {
                            ops.rope_or_meta(s, &self.q, nh, hd, nr, rpos0, meta, *rope_base, mode, b)?;
                            if *writes_kv {
                                ops.rope_or_meta(s, &self.k, *n_head_kv, hd, nr, rpos0, meta, *rope_base, mode, b)?;
                            }
                        }

                        let kv_off = self.kv_layer_off[*kv_layer_idx];
                        let kv_dim = *n_head_kv * hd;
                        if let Some(bs) = self.kv_hadamard_k.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                            self.ops.hadamard(s, &self.q, None, &self.q, nh * hd, bs, b, false, None)?;
                            if *writes_kv {
                                self.ops.hadamard(s, &self.k, None, &self.k, kv_dim, bs, b, false, None)?;
                            }
                        }
                        if *writes_kv {
                            if let Some(bs) = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                                self.ops.hadamard(s, &self.v, None, &self.v, kv_dim, bs, b, false, None)?;
                            }
                            ops.kv_write_or_meta(
                                s,
                                &self.k,
                                &self.v,
                                &self.kv,
                                kv_off,
                                self.pt_for(*sliding_window),
                                pos0 as u32,
                                meta,
                                kv_dim,
                                b,
                                self.kv_mode,
                            )?;
                        }
                        if (snap_after || self.cfg.spec().batched_decode) && batch <= MAX_VERIFY && self.image_vis_end == 0 {
                            // Use the exact same 8-way split-K attention + merge as 1-token decode
                            // so MTP verify is bitwise-identical to single-token decode.
                            let row_bytes = (nh as usize) * (hd as usize) * 4;
                            for t in 0..batch {
                                let q_t = self.q.sub_buffer(t * row_bytes, row_bytes)?;
                                let out_t = self.attn.sub_buffer(t * row_bytes, row_bytes)?;
                                let p_arg = if use_meta { t as u32 } else { (pos0 + t) as u32 };
                                ops.attention_decode_split_or_meta(
                                    s,
                                    &q_t,
                                    &self.kv,
                                    kv_off,
                                    self.pt_for(*sliding_window),
                                    p_arg,
                                    meta,
                                    &self.attn_part_out,
                                    &self.attn_part_ml,
                                    &out_t,
                                    nh,
                                    *n_head_kv,
                                    hd,
                                    *sliding_window,
                                    if hd > 256 { WIDE_ATTN_SPLITS } else { DECODE_ATTN_SPLITS },
                                    self.kv_mode,
                                    self.cfg.attn_softcap,
                                )?;
                            }
                        } else {
                            ops.attention_prefill_vis(
                                s,
                                &self.q,
                                &self.kv,
                                kv_off,
                                self.pt_for(*sliding_window),
                                &self.attn,
                                nh,
                                *n_head_kv,
                                hd,
                                pos0 as u32,
                                meta,
                                *sliding_window,
                                b,
                                self.kv_mode,
                                self.image_vis_end,
                                self.cfg.attn_softcap,
                            )?;
                        }
                    }
                    ops.set_attn_sinks(None);
                    if let Some(bs) = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten() {
                        self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, b, true, None)?;
                    }
                    self.ops.set_attn_sinks(None);
                    if *gated_q || attn_gate_w.is_some() {
                        self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, b * nh * hd)?;
                    }
                    if head_gate_w.is_some() {
                        self.hops.mul_head_sigmoid(s, &self.attn, &self.head_gate_buf, nh, hd, b)?;
                    }
                    self.record_wo_batch(s, wo, b)?;
                    if let Some(bo) = bo {
                        self.ops.add_bias(s, &self.o, bo, ne, b)?;
                    }
                }
                HipMixer::ShortConv {
                    in_proj,
                    out_proj,
                    conv_w,
                    state,
                    l_cache,
                } => {
                    if in_proj.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None)?;
                    } else if in_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    self.qmm(in_proj, s, &self.xn, &self.bcx, b)?;
                    self.hops
                        .shortconv_step(s, &self.bcx, conv_w, state, &self.sc_out, ne, *l_cache, b)?;
                    rec_snap_idx += 1;
                    if out_proj.hadamard {
                        self.hadamard_q8(s, &self.sc_out, out_proj.k, b, None)?;
                    } else if out_proj.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.sc_out, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    self.qmm(out_proj, s, &self.sc_out, &self.o, b)?;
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
                    conv_state,
                    ssm_state,
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                    conv_ch,
                } => {
                    if wqkv.hadamard || wgate.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, b, None)?;
                    } else if wqkv.ty.uses_q8_act() || wgate.ty.uses_q8_act() || walpha.ty.uses_q8_act() || wbeta.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.xn, &self.xq, &self.xsc, (batch * self.cfg.n_embd / 32) as u32)?;
                    }
                    if use_meta {
                        let sb = &self.stream_b;
                        let sc = &self.stream_c;
                        self.ev_fork.record(s)?;
                        sb.wait_event(&self.ev_fork)?;
                        sc.wait_event(&self.ev_fork)?;
                        self.qmm(wqkv, s, &self.xn, &self.qkv_raw, b)?;
                        self.qmm(wgate, sb, &self.xn, &self.z_buf, b)?;
                        self.qmm(walpha, sc, &self.xn, &self.alpha_buf, b)?;
                        self.qmm(wbeta, sc, &self.xn, &self.beta_buf, b)?;
                        self.ev_join_b.record(sb)?;
                        self.ev_join_c.record(sc)?;
                        s.wait_event(&self.ev_join_b)?;
                        s.wait_event(&self.ev_join_c)?;
                    } else {
                        self.qmm(wqkv, s, &self.xn, &self.qkv_raw, b)?;
                        self.qmm(wgate, s, &self.xn, &self.z_buf, b)?;
                        self.qmm(walpha, s, &self.xn, &self.alpha_buf, b)?;
                        self.qmm(wbeta, s, &self.xn, &self.beta_buf, b)?;
                    }

                    if snap_after && (2..=MAX_VERIFY as u32).contains(&b) {
                        let snaps = self.rec_snaps.as_ref().unwrap();
                        let n_snaps = b - 1;
                        self.hops.ssm_conv_silu_snap(
                            s,
                            &self.qkv_raw,
                            conv_w,
                            conv_state,
                            &self.qkv_conv,
                            &snaps[rec_snap_idx].0,
                            *conv_ch,
                            *k_conv,
                            b,
                            n_snaps,
                        )?;
                        self.hops.deltanet_step_snap(
                            s,
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            snaps[rec_snap_idx].1.as_ref().unwrap(),
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            b,
                            n_snaps,
                        )?;
                    } else {
                        self.hops
                            .ssm_conv_silu(s, &self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv, b)?;
                        self.hops.deltanet_step(
                            s,
                            &self.qkv_conv,
                            &self.alpha_buf,
                            &self.beta_buf,
                            dt_bias,
                            ssm_a,
                            ssm_state,
                            &self.dn_out,
                            *n_k_heads,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            b,
                        )?;
                    }
                    rec_snap_idx += 1;
                    self.hops.gated_rms_norm(
                        s,
                        &self.dn_out,
                        ssm_norm,
                        &self.z_buf,
                        &self.dn_norm,
                        *n_v_heads,
                        *state_dim,
                        eps,
                        b,
                    )?;
                    if wout.hadamard {
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        self.hadamard_q8(s, &self.dn_norm, wout.k, b, perm)?;
                    } else if wout.ty.uses_q8_act() {
                        self.kernels
                            .quant_q8(s, &self.dn_norm, &self.xq, &self.xsc, (batch * wout.k as usize / 32) as u32)?;
                    }
                    self.qmm(wout, s, &self.dn_norm, &self.o, b)?;
                }
            }

            if let Some(pan) = &l.post_attn_norm {
                self.kernels.rms_norm(s, &self.o, pan, &self.o, ne, b, self.cfg.post_eps)?;
            }
            self.add_next_norm_batch(s, l.ffn_norm.as_ref(), ne, b)?;

            self.record_ffn_batch(s, l, b, use_meta)?;

            if let Some(pfn) = &l.post_ffw_norm {
                self.kernels.rms_norm(s, &self.o, pfn, &self.o, ne, b, self.cfg.post_eps)?;
            }
            if let Some(n_ds) = self.image_n_ds {
                if li < n_ds {
                    self.ops
                        .add(s, &self.o, &self.ds_bufs[li], &self.o, (batch * self.cfg.n_embd) as u32)?;
                }
            }
            let next_norm = if li + 1 < self.layers.len() {
                self.layers[li + 1].attn_norm.as_ref()
            } else {
                Some(&self.out_norm)
            };
            if l.ple.is_some() || l.out_scale != 1.0 {
                // Per-layer embedding branch / layer output scale epilogue.
                let n = (batch * self.cfg.n_embd) as u32;
                self.ops.add(s, &self.x, &self.o, &self.x, n)?;
                if let Some(ple) = &l.ple {
                    let d = self.cfg.per_layer_dim;
                    if ple.inp_gate.ty.uses_q8_act() {
                        self.kernels.quant_q8(s, &self.x, &self.xq, &self.xsc, n / 32)?;
                    }
                    self.qmm(&ple.inp_gate, s, &self.x, &self.o, b)?;
                    // gelu(gate) * per-layer input of this layer ([layer][PREFILL_BATCH][d] slice)
                    let layer_in = self.ple_buf.sub_buffer(li * self.prefill_batch * d * 4, batch * d * 4)?;
                    self.ops.geglu(s, &self.o, &layer_in, &self.gate, (batch * d) as u32)?;
                    if ple.proj.ty.uses_q8_act() {
                        self.kernels.quant_q8(s, &self.gate, &self.xq, &self.xsc, (batch * d / 32) as u32)?;
                    }
                    self.qmm(&ple.proj, s, &self.gate, &self.o, b)?;
                    self.kernels.rms_norm(s, &self.o, &ple.post_norm, &self.o, ne, b, eps)?;
                    self.ops.add(s, &self.x, &self.o, &self.x, n)?;
                }
                if l.out_scale != 1.0 {
                    self.ops.scale(s, &self.x, l.out_scale, n)?;
                }
                self.pre_norm(s, next_norm, ne, b, false)?;
            } else if self.cfg.loop_norm_after(li) {
                let n = (batch * self.cfg.n_embd) as u32;
                self.ops.add(s, &self.x, &self.o, &self.x, n)?;
                self.kernels.rms_norm(s, &self.x, &self.out_norm, &self.x, ne, b, eps)?;
                self.pre_norm(s, next_norm, ne, b, false)?;
            } else {
                self.add_next_norm_batch(s, next_norm, ne, b)?;
            }
            if trace && !use_meta {
                s.synchronize()?;
                let mut v = vec![0f32; self.cfg.n_embd];
                self.xn.download_at(0, bytemuck::cast_slice_mut(&mut v))?;
                let sum: f64 = v.iter().map(|&x| x as f64).sum();
                let hash: u64 = v
                    .iter()
                    .fold(0u64, |acc, &x| acc.wrapping_mul(1315423911).wrapping_add(x.to_bits() as u64));
                eprintln!("[trace batch={b}] L{li:02} tok0 sum={sum:.6} hash={hash:016x} first4={:?}", &v[..4]);
            }
        }
        Ok(())
    }

    /// Dense or MoE FFN of layer `l` over `rows` rows of `self.xn`, result in `self.o`. `forked` runs the gate
    /// and up projections on two streams (graph-captured verify paths).
    pub(super) fn record_ffn_batch(&self, s: &HipStream, l: &HipLayer, rows: u32, forked: bool) -> Result<(), ocak_hip::HipError> {
        if let Some(moe) = &l.moe {
            return self.record_moe_batch(s, l, moe, rows);
        }
        let ne = self.cfg.n_embd as u32;
        if l.gate.hadamard || l.up.hadamard {
            self.hadamard_q8(s, &self.xn, ne, rows, None)?;
        } else if l.gate.ty.uses_q8_act() || l.up.ty.uses_q8_act() {
            self.kernels.quant_q8(s, &self.xn, &self.xq, &self.xsc, rows * ne / 32)?;
        }
        if forked {
            let sb = &self.stream_b;
            self.ev_fork.record(s)?;
            sb.wait_event(&self.ev_fork)?;
            self.qmm(&l.gate, s, &self.xn, &self.gate, rows)?;
            self.qmm(&l.up, sb, &self.xn, &self.up, rows)?;
            self.ev_join_b.record(sb)?;
            s.wait_event(&self.ev_join_b)?;
        } else {
            self.qmm(&l.gate, s, &self.xn, &self.gate, rows)?;
            self.qmm(&l.up, s, &self.xn, &self.up, rows)?;
        }
        self.act_gate(s, rows * l.gate.m)?;
        self.prep_act(s, &l.down, &self.act, l.down.k, rows)?;
        self.qmm(&l.down, s, &self.act, &self.o, rows)
    }

    /// Output projection of `rows` rows of `src` into `out` (`rows * n_vocab` logits), with Gemma 2
    /// soft-capping when `softcap` and the model has it.
    pub(super) fn run_lm_head_batch(
        &self,
        s: &HipStream,
        src: &HipBuffer,
        out: &HipBuffer,
        rows: u32,
        softcap: bool,
    ) -> Result<(), ocak_hip::HipError> {
        let head = self.output.as_ref().unwrap_or(&self.embd);
        self.prep_act(s, head, src, self.cfg.n_embd as u32, rows)?;
        self.qmm(head, s, src, out, rows)?;
        if softcap && self.cfg.logit_softcap > 0.0 {
            self.ops.softcap(s, out, self.cfg.logit_softcap, rows * self.cfg.n_vocab as u32)?;
        }
        Ok(())
    }

    pub(super) fn forward_batch_collect_hiddens_inner(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
        tail: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            self.forward(
                tokens[0],
                pos0,
                page_table,
                Out {
                    logits: out.logits,
                    hidden: true,
                },
            )?;
            return Ok(vec![self.hidden.clone()]);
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
        let ne = self.cfg.n_embd;
        let mut hiddens = Vec::with_capacity(tokens.len());

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.prefill_batch).min(tokens.len())];
            let chunk_end = offset + chunk.len();
            let is_last = chunk_end == tokens.len();
            self.toks_buf.upload_at(0, bytemuck::cast_slice(chunk)).map_err(map_e)?;
            self.ops
                .embed_tokens_batch(
                    &self.stream,
                    &self.embd.buf,
                    self.embd.ty,
                    self.iq_tbl.as_deref(),
                    &self.toks_buf,
                    &self.x,
                    ne as u32,
                    chunk.len() as u32,
                )
                .map_err(map_e)?;
            self.maybe_inv_hadamard_embd(&self.stream, chunk.len() as u32).map_err(map_e)?;
            self.run_layers_prefill(&self.stream, pos0 + offset, false, chunk.len(), false)
                .map_err(map_e)?;

            if is_last && out.logits {
                let last_off = (chunk.len() - 1) * ne * 4;
                self.hidden_buf
                    .copy_from_at_async(0, &self.xn, last_off, ne * 4, &self.stream)
                    .map_err(map_e)?;
                self.run_lm_head(&self.hidden_buf)?;
            }
            self.stream.synchronize().map_err(map_e)?;

            if let Some((first, rows)) = tail_chunk_window(tokens.len(), offset, chunk.len(), tail) {
                if first > 0 {
                    hiddens.resize_with(hiddens.len() + first, Vec::new);
                }
                let mut h_chunk = vec![0f32; rows * ne];
                self.xn
                    .download_at(first * ne * 4, bytemuck::cast_slice_mut(&mut h_chunk))
                    .map_err(map_e)?;
                for h in h_chunk.chunks_exact(ne) {
                    hiddens.push(h.to_vec());
                }
            } else {
                // Earlier chunk completely outside the requested tail: skip GPU->host download and row allocations.
                hiddens.resize_with(hiddens.len() + chunk.len(), Vec::new);
            }
            if is_last {
                self.hidden.copy_from_slice(hiddens.last().unwrap());
                if out.logits {
                    self.logits_buf
                        .download(bytemuck::cast_slice_mut(&mut self.logits))
                        .map_err(map_e)?;
                }
            }
            offset = chunk_end;
        }
        Ok(hiddens)
    }
}
