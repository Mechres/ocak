//! Recording of one decode step.

use super::*;

impl HipExec {
    /// Records the 1-token decode pass onto `s` using fused Q8 norms/swiglu/rope+kv/attn-merge
    /// and a 3-stream HIP Graph DAG (`wq/wk/wv`, `DeltaNet` projections, and `gate/up` concurrent).
    pub(super) fn record_decode_step(&self, s: &HipStream, with_argmax: bool) -> Result<(), ocak_hip::HipError> {
        self.record_decode_step_inner(s, true, with_argmax)
    }

    pub(super) fn record_decode_step_inner(&self, s: &HipStream, with_embed: bool, with_argmax: bool) -> Result<(), ocak_hip::HipError> {
        let ne = self.cfg.n_embd as u32;
        let nh = self.cfg.n_head as u32;
        let hd = self.cfg.head_dim as u32;
        let eps = self.cfg.eps;
        let mode = self.cfg.rope_mode;
        let sb = &self.stream_b;
        let sc = &self.stream_c;

        if with_embed {
            self.ops.embed_token_meta(
                s,
                &self.embd.buf,
                self.embd.ty,
                self.iq_tbl.as_deref(),
                &self.step_meta,
                &self.x,
                ne,
            )?;
            self.maybe_inv_hadamard_embd(s, 1)?;
        }
        self.pre_norm(s, self.layers[0].attn_norm.as_ref(), ne, 1, true)?;

        let trace = std::env::var_os("OCAK_HIP_TRACE_LAYERS").is_some();
        for (li, l) in self.layers.iter().enumerate() {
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
                    n_rot: nr,
                    kv_layer_idx,
                    sliding_window,
                    rope_base,
                    use_rope_factors,
                    head_gate_w,
                    attn_gate_w,
                    ..
                } => {
                    if wq.hadamard || wk.hadamard || wv.hadamard {
                        self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                    }
                    self.ev_fork.record(s)?;
                    sb.wait_event(&self.ev_fork)?;
                    sc.wait_event(&self.ev_fork)?;

                    let q_dst = if *gated_q { &self.qg } else { &self.q };
                    self.qmv(wq, s, &self.xn, q_dst)?;
                    self.qmv(wk, sb, &self.xn, &self.k)?;
                    self.qmv(wv, sc, &self.xn, &self.v)?;
                    if let Some(hgw) = head_gate_w {
                        self.qmv(hgw, sc, &self.xn, &self.head_gate_buf)?;
                    }
                    if let Some(agw) = attn_gate_w {
                        self.qmv(agw, sb, &self.xn, &self.q_gate)?;
                    }

                    if *gated_q {
                        self.hops.split_qg(s, &self.qg, &self.q, &self.q_gate, nh, hd, 1)?;
                    }
                    if let Some(bq) = bq {
                        self.ops.add_bias(s, &self.q, bq, nh * hd, 1)?;
                    }
                    if let Some(bk) = bk {
                        self.ops.add_bias(sb, &self.k, bk, *n_head_kv * hd, 1)?;
                    }
                    if let Some(bv) = bv {
                        self.ops.add_bias(sc, &self.v, bv, *n_head_kv * hd, 1)?;
                    }
                    if let Some(qn) = q_norm {
                        let (qh, qhd) = qk_norm_dims(&self.cfg, nh, hd);
                        self.ops.rms_norm_heads(s, &self.q, qn, qhd, qh, eps)?;
                    }
                    if self.graph_query_scale != 1.0 {
                        self.ops.scale(s, &self.q, self.graph_query_scale, nh * hd)?;
                    }
                    if let Some(kn) = k_norm {
                        let (kh, khd) = qk_norm_dims(&self.cfg, *n_head_kv, hd);
                        self.ops.rms_norm_heads(sb, &self.k, kn, khd, kh, eps)?;
                    }

                    self.ev_join_b.record(sb)?;
                    self.ev_join_c.record(sc)?;
                    s.wait_event(&self.ev_join_b)?;
                    s.wait_event(&self.ev_join_c)?;

                    let kv_off = self.kv_layer_off[*kv_layer_idx];
                    let kv_hbs = (self.kv_hadamard_k || self.kv_hadamard_v)
                        .then(|| Self::kv_hadamard_bs(hd))
                        .flatten();
                    if let Some(bs) = kv_hbs {
                        if *use_rope_factors {
                            self.hops.rope_ext_or_meta(
                                s,
                                &self.q,
                                &self.k,
                                &self.rope_factors,
                                nh,
                                *n_head_kv,
                                hd,
                                *nr,
                                0,
                                Some(&self.step_meta),
                                mode,
                                *rope_base,
                                true,
                                1,
                            )?;
                        } else {
                            self.ops
                                .rope_or_meta(s, &self.q, nh, hd, *nr, 0, Some(&self.step_meta), *rope_base, mode, 1)?;
                            self.ops
                                .rope_or_meta(s, &self.k, *n_head_kv, hd, *nr, 0, Some(&self.step_meta), *rope_base, mode, 1)?;
                        }
                        if self.kv_hadamard_k {
                            self.ops.hadamard(s, &self.q, None, &self.q, nh * hd, bs, 1, false, None)?;
                            self.ops.hadamard(s, &self.k, None, &self.k, *n_head_kv * hd, bs, 1, false, None)?;
                        }
                        if self.kv_hadamard_v {
                            self.ops.hadamard(s, &self.v, None, &self.v, *n_head_kv * hd, bs, 1, false, None)?;
                        }
                        self.ops.kv_write_or_meta(
                            s,
                            &self.k,
                            &self.v,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            0,
                            Some(&self.step_meta),
                            *n_head_kv * hd,
                            1,
                            self.kv_mode,
                        )?;
                    } else if *use_rope_factors {
                        self.hops.rope_ext_kv_write_meta(
                            s,
                            &self.q,
                            &self.k,
                            &self.v,
                            &self.rope_factors,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            nh,
                            *n_head_kv,
                            hd,
                            *nr,
                            *rope_base,
                            mode,
                            true,
                            self.kv_mode,
                        )?;
                    } else {
                        self.ops.rope_qk_kv_write_meta(
                            s,
                            &self.q,
                            &self.k,
                            &self.v,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            nh,
                            *n_head_kv,
                            hd,
                            *nr,
                            *rope_base,
                            mode,
                            self.kv_mode,
                        )?;
                    }

                    let elem_gate = *gated_q || attn_gate_w.is_some();
                    let unrot_v = self.kv_hadamard_v.then(|| Self::kv_hadamard_bs(hd)).flatten();
                    self.ops.set_attn_sinks(attn_sinks.as_ref());
                    if wo.hadamard {
                        self.ops.attention_decode_split_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                        if let Some(bs) = unrot_v {
                            self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, 1, true, None)?;
                        }
                        if elem_gate {
                            self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, nh * hd)?;
                        }
                        if head_gate_w.is_some() {
                            self.hops.mul_head_sigmoid(s, &self.attn, &self.head_gate_buf, nh, hd, 1)?;
                        }
                        self.hadamard_q8(s, &self.attn, wo.k, 1, None)?;
                    } else if elem_gate || head_gate_w.is_some() {
                        self.ops.attention_decode_split_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                        if let Some(bs) = unrot_v {
                            self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, 1, true, None)?;
                        }
                        if elem_gate && head_gate_w.is_none() {
                            self.hops
                                .mul_sigmoid_q8(s, &self.attn, &self.q_gate, &self.xq, &self.xsc, nh * hd)?;
                        } else if !elem_gate && head_gate_w.is_some() {
                            self.hops
                                .mul_head_sigmoid_q8(s, &self.attn, &self.head_gate_buf, &self.xq, &self.xsc, nh, hd)?;
                        } else {
                            self.hops.mul_sigmoid(s, &self.attn, &self.q_gate, nh * hd)?;
                            self.hops
                                .mul_head_sigmoid_q8(s, &self.attn, &self.head_gate_buf, &self.xq, &self.xsc, nh, hd)?;
                        }
                    } else if !hd.is_multiple_of(32) || unrot_v.is_some() {
                        self.ops.attention_decode_split_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                        if let Some(bs) = unrot_v {
                            self.ops.hadamard(s, &self.attn, None, &self.attn, nh * hd, bs, 1, true, None)?;
                        }
                        if wo.ty.uses_q8_act() {
                            self.kernels.quant_q8(s, &self.attn, &self.xq, &self.xsc, wo.k / 32)?;
                        }
                    } else {
                        self.ops.attention_decode_split_q8_meta(
                            s,
                            &self.q,
                            &self.kv,
                            kv_off,
                            self.pt_for(*sliding_window),
                            &self.step_meta,
                            &self.attn_part_out,
                            &self.attn_part_ml,
                            &self.attn,
                            &self.xq,
                            &self.xsc,
                            nh,
                            *n_head_kv,
                            hd,
                            *sliding_window,
                            DECODE_ATTN_SPLITS,
                            self.kv_mode,
                            self.cfg.attn_softcap,
                        )?;
                    }
                    self.ops.set_attn_sinks(None);
                    self.qmv(wo, s, &self.attn, &self.o)?;
                    if let Some(bo) = bo {
                        self.ops.add_bias(s, &self.o, bo, ne, 1)?;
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
                        self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                    }
                    self.qmv(in_proj, s, &self.xn, &self.bcx)?;
                    if out_proj.hadamard {
                        self.hops
                            .shortconv_step(s, &self.bcx, conv_w, state, &self.sc_out, ne, *l_cache, 1)?;
                        self.hadamard_q8(s, &self.sc_out, out_proj.k, 1, None)?;
                    } else {
                        self.hops
                            .shortconv_step_q8(s, &self.bcx, conv_w, state, &self.sc_out, &self.xq, &self.xsc, ne, *l_cache)?;
                    }
                    self.qmv(out_proj, s, &self.sc_out, &self.o)?;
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
                        self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                    }
                    self.ev_fork.record(s)?;
                    sb.wait_event(&self.ev_fork)?;
                    sc.wait_event(&self.ev_fork)?;

                    self.qmv(wqkv, s, &self.xn, &self.qkv_raw)?;
                    self.qmv(wgate, sb, &self.xn, &self.z_buf)?;
                    self.qmv(walpha, sc, &self.xn, &self.alpha_buf)?;
                    self.qmv(wbeta, sc, &self.xn, &self.beta_buf)?;

                    self.hops
                        .ssm_conv_silu(s, &self.qkv_raw, conv_w, conv_state, &self.qkv_conv, *conv_ch, *k_conv, 1)?;

                    self.ev_join_b.record(sb)?;
                    self.ev_join_c.record(sc)?;
                    s.wait_event(&self.ev_join_c)?;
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
                        1,
                    )?;
                    s.wait_event(&self.ev_join_b)?;
                    if wout.hadamard {
                        self.hops.gated_rms_norm(
                            s,
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            *n_v_heads,
                            *state_dim,
                            eps,
                            1,
                        )?;
                        let perm = wout.gdn_v_perm.then_some((*n_k_heads, *n_v_heads / *n_k_heads, *state_dim));
                        self.hadamard_q8(s, &self.dn_norm, wout.k, 1, perm)?;
                    } else {
                        self.hops.gated_rms_norm_q8(
                            s,
                            &self.dn_out,
                            ssm_norm,
                            &self.z_buf,
                            &self.dn_norm,
                            &self.xq,
                            &self.xsc,
                            *n_v_heads,
                            *state_dim,
                            eps,
                        )?;
                    }
                    self.qmv(wout, s, &self.dn_norm, &self.o)?;
                }
            }

            self.add_post_and_next_norm_q8(s, l.post_attn_norm.as_ref(), l.ffn_norm.as_ref(), ne, eps)?;

            if let Some(moe) = &l.moe {
                self.record_moe_decode(s, sb, sc, l, moe)?;
            } else {
                if l.gate.hadamard || l.up.hadamard {
                    self.hadamard_q8(s, &self.xn, ne, 1, None)?;
                }
                self.ev_fork.record(s)?;
                sb.wait_event(&self.ev_fork)?;
                self.qmv(&l.gate, s, &self.xn, &self.gate)?;
                self.qmv(&l.up, sb, &self.xn, &self.up)?;
                self.ev_join_b.record(sb)?;
                s.wait_event(&self.ev_join_b)?;

                if l.down.hadamard {
                    self.act_gate(s, self.cfg.n_ff as u32)?;
                    self.hadamard_q8(s, &self.act, l.down.k, 1, None)?;
                } else if self.cfg.act_gelu {
                    self.ops
                        .geglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, self.cfg.n_ff as u32)?;
                } else {
                    self.ops
                        .swiglu_q8(s, &self.gate, &self.up, &self.act, &self.xq, &self.xsc, self.cfg.n_ff as u32)?;
                }
                self.qmv(&l.down, s, &self.act, &self.o)?;
            }

            let next_norm = if li + 1 < self.layers.len() {
                self.layers[li + 1].attn_norm.as_ref()
            } else {
                Some(&self.out_norm)
            };
            if self.cfg.loop_norm_after(li) {
                if let Some(pfn) = &l.post_ffw_norm {
                    self.kernels.rms_norm(s, &self.o, pfn, &self.o, ne, 1, self.cfg.post_eps)?;
                }
                self.ops.add(s, &self.x, &self.o, &self.x, ne)?;
                self.kernels.rms_norm(s, &self.x, &self.out_norm, &self.x, ne, 1, eps)?;
                self.pre_norm(s, next_norm, ne, 1, true)?;
            } else {
                self.add_post_and_next_norm_q8(s, l.post_ffw_norm.as_ref(), next_norm, ne, eps)?;
            }
            if trace {
                s.synchronize()?;
                let mut v = vec![0f32; self.cfg.n_embd];
                self.xn.download_at(0, bytemuck::cast_slice_mut(&mut v))?;
                let sum: f64 = v.iter().map(|&x| x as f64).sum();
                let hash: u64 = v
                    .iter()
                    .fold(0u64, |acc, &x| acc.wrapping_mul(1315423911).wrapping_add(x.to_bits() as u64));
                eprintln!("[trace decode] L{li:02} sum={sum:.6} hash={hash:016x} first4={:?}", &v[..4]);
            }
        }

        let head = self.output.as_ref().unwrap_or(&self.embd);
        if head.hadamard {
            self.hadamard_q8(s, &self.xn, ne, 1, None)?;
        }
        self.qmv(head, s, &self.xn, &self.logits_buf)?;
        if self.cfg.logit_softcap > 0.0 {
            self.ops
                .softcap(s, &self.logits_buf, self.cfg.logit_softcap, self.cfg.n_vocab as u32)?;
        }
        if with_argmax {
            self.ops.argmax(
                s,
                &self.logits_buf,
                &self.argmax_pv,
                &self.argmax_pi,
                &self.argmax_out,
                self.cfg.n_vocab as u32,
            )?;
        }
        Ok(())
    }
}
