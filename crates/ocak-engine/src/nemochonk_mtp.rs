//! Hybrid CPU + shared-GPU Multi-Token Prediction (MTP) drafter for Mistral 5 (`nemochonk`, `blk.40.*`).
//!
//! `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` contains a single MQA + Latent MoE transformer layer
//! (`blk.{n_layer}.*`, 512 experts / 10 active, ~84 MiB dense + ~1.6 GiB MXFP4 experts) plus duplicate copies
//! of `token_embd.weight` (816 MiB) and `output.weight` (816 MiB).
//!
//! To keep VRAM usage on an 8 GiB dGPU at **0 MiB** and host RAM minimal on 16 GiB laptops:
//! - `token_embd.weight` is row-gathered on the CPU from the main model's `GgufFile` (zero duplication).
//! - `blk.{n_layer}.*` (dense + 10 active latent experts + MQA KV cache) runs on the CPU via `rayon` (~4-8 ms/draft).
//! - `output.weight` (`[3072, 262144]`) is NOT loaded from the MTP file; the caller (`NemoChonkVkExec`) projects
//!   the resulting `head_h` (`12 KiB`) through its already-resident VRAM `output.weight` + GPU `argmax` (~0.8 ms).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ocak_cpu::gemv::gemm_serial;
use ocak_cpu::{gemv, ops};
use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::disk_expert_store::{DiskExpertStore, RamBudgetPolicy};
use crate::exec::EngineError;
use crate::nemochonk_exec::{relu2_clamp_scalar, NemoChonkCfg};
use crate::nemochonk_vk::cpu_latent_experts;

fn layer_norm_cpu(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn req_t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("nemochonk mtp: missing tensor {name}")))
}

fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let t = req_t(g, name)?;
    Ok(g.tensor_to_f32(&t))
}

/// Discovers a sibling `mtp-*nemochonk*.gguf` file next to `model_path` (or uses `OCAK_MTP_MODEL`).
pub fn find_mtp_file(model_path: &Path) -> Option<PathBuf> {
    if std::env::var("OCAK_DISABLE_MTP").is_ok_and(|v| v != "0") {
        return None;
    }
    if matches!(std::env::var("OCAK_NEMOCHONK_MTP").as_deref(), Ok("0") | Ok("off") | Ok("false")) {
        return None;
    }
    if let Ok(p) = std::env::var("OCAK_MTP_MODEL") {
        if !p.is_empty() {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                return false;
            };
            let lower = name.to_ascii_lowercase();
            p.is_file() && lower.ends_with(".gguf") && lower.starts_with("mtp-") && lower.contains("nemochonk")
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

/// Returns whether native MTP should be enabled given `DiskCached` L1+L2 coverage vs total disk-backed expert bytes.
/// On severely NVMe-L3-bound setups (`L1+L2 < 50%` of disk experts), rejected drafts waste scarce SSD read bandwidth
/// and hurt net tok/s despite 60-69% acceptance, so `auto` skips MTP unless forced via `OCAK_NEMOCHONK_MTP=1` or
/// `OCAK_MTP_MODEL`.
pub fn should_enable_mtp(disk_expert_bytes: u64, l1_plus_l2_bytes: u64) -> bool {
    if std::env::var("OCAK_DISABLE_MTP").is_ok_and(|v| v != "0") {
        return false;
    }
    if std::env::var("OCAK_MTP_MODEL").is_ok_and(|v| !v.is_empty()) {
        return true;
    }
    match std::env::var("OCAK_NEMOCHONK_MTP").as_deref() {
        Ok("1") | Ok("on") | Ok("true") | Ok("force") => true,
        Ok("0") | Ok("off") | Ok("false") => false,
        _ => disk_expert_bytes == 0 || l1_plus_l2_bytes.saturating_mul(2) >= disk_expert_bytes,
    }
}

pub struct NemoChonkMtp {
    g: Arc<GgufFile>,
    cfg: NemoChonkCfg,
    max_ctx: usize,
    tok_embd: TensorInfo,
    // NextN projection & head norms
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: TensorInfo,
    shared_head_norm: Vec<f32>,
    // MQA layer weights
    attn_norm: Vec<f32>,
    wq: TensorInfo,
    wk: TensorInfo,
    wv: TensorInfo,
    wo: TensorInfo,
    // Lightning sparse indexer (active when pos + 1 > idx_top_k)
    idx_q_norm: Vec<f32>,
    idx_q_norm_b: Vec<f32>,
    idx_k_norm: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
    idx_q_b: TensorInfo,
    idx_k: TensorInfo,
    idx_proj: TensorInfo,
    // FFN + Latent MoE weights
    ffn_norm: Vec<f32>,
    pre_exp_norm: Vec<f32>,
    gate_inp: TensorInfo,
    exp_probs_b: Vec<f32>,
    latent_down: TensorInfo,
    latent_up: TensorInfo,
    routed_norm: Vec<f32>,
    up_exps: TensorInfo,
    down_exps: TensorInfo,
    /// Optional Direct-I/O bounded L2 store for `blk.40` MXFP4 experts (prevents 1.6 GiB OS `mmap` page-cache
    /// bloat from starving the main 95B model's elastic L2 RAM cache on 16 GiB laptops).
    exp_store: Option<DiskExpertStore>,
    exp_stride: usize,
    exp_u_slice: usize,
    exp_d_slice: usize,
    exp_buf: Vec<u8>,
    up_shexp: TensorInfo,
    down_shexp: TensorInfo,
    n_ff_exp: usize,
    // Dynamic CPU MQA KV + indexer cache (grows on demand)
    kv_cap: usize,
    kv_k: Vec<f32>,
    kv_v: Vec<f32>,
    idx_k_cache: Vec<f32>,
    // Last pre-shared_head_norm output (fed into chained draft_token(None, ...))
    last_h: Vec<f32>,
    head_h: Vec<f32>,
    // Reusable scratch vectors
    emb_buf: Vec<f32>,
    concat_buf: Vec<f32>,
    x_buf: Vec<f32>,
    cur_buf: Vec<f32>,
    shortcut_buf: Vec<f32>,
    pre_attn_shortcut: bool,
    post_output_norm_h: bool,
}

impl NemoChonkMtp {
    /// Tries to load a standalone NemoChonk MTP GGUF next to the main model (or from `OCAK_MTP_MODEL`).
    pub fn try_load(main_g: &GgufFile, cfg: &NemoChonkCfg, max_ctx: usize) -> Option<Self> {
        let tok_embd = main_g.tensor("token_embd.weight")?.clone();
        let (main_path, _) = main_g.tensor_file_location(&tok_embd)?;
        let mtp_path = find_mtp_file(main_path)?;
        match Self::load_from(&mtp_path, tok_embd, cfg, max_ctx) {
            Ok(m) => {
                eprintln!(
                    "ocak: nemochonk MTP loaded from {} (hybrid CPU blk.{} + shared GPU output.weight, 0 MiB VRAM weights)",
                    mtp_path.display(),
                    cfg.n_layer
                );
                Some(m)
            }
            Err(e) => {
                eprintln!("ocak: nemochonk MTP skipped ({}): {e}", mtp_path.display());
                None
            }
        }
    }

    fn load_from(path: &Path, tok_embd: TensorInfo, cfg: &NemoChonkCfg, max_ctx: usize) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let blk = cfg.n_layer;
        let p = |s: &str| format!("blk.{blk}.{s}");

        let eh_proj = req_t(&g, &p("nextn.eh_proj.weight"))?;
        let enorm = req_f32(&g, &p("nextn.enorm.weight"))?;
        let hnorm = req_f32(&g, &p("nextn.hnorm.weight"))?;
        let shared_head_norm = req_f32(&g, &p("nextn.shared_head_norm.weight"))?;

        let attn_norm = req_f32(&g, &p("attn_norm.weight"))?;
        let wq = req_t(&g, &p("attn_q.weight"))?;
        let wk = req_t(&g, &p("attn_k.weight"))?;
        let wv = req_t(&g, &p("attn_v.weight"))?;
        let wo = req_t(&g, &p("attn_output.weight"))?;

        let idx_q_norm = req_f32(&g, &p("indexer.q_norm.weight"))?;
        let idx_q_norm_b = req_f32(&g, &p("indexer.q_norm.bias"))?;
        let idx_k_norm = req_f32(&g, &p("indexer.k_norm.weight"))?;
        let idx_k_norm_b = req_f32(&g, &p("indexer.k_norm.bias"))?;
        let idx_q_b = req_t(&g, &p("indexer.attn_q_b.weight"))?;
        let idx_k = req_t(&g, &p("indexer.attn_k.weight"))?;
        let idx_proj = req_t(&g, &p("indexer.proj.weight"))?;

        let ffn_norm = req_f32(&g, &p("ffn_norm.weight"))?;
        let pre_exp_norm = req_f32(&g, &p("ffn_pre_exp_norm.weight"))?;
        let gate_inp = req_t(&g, &p("ffn_gate_inp.weight"))?;
        let exp_probs_b = req_f32(&g, &p("exp_probs_b.bias"))?;
        let latent_down = req_t(&g, &p("ffn_latent_down.weight"))?;
        let latent_up = req_t(&g, &p("ffn_latent_up.weight"))?;
        let routed_norm = req_f32(&g, &p("ffn_routed_norm.weight"))?;
        let up_exps = req_t(&g, &p("ffn_up_exps.weight"))?;
        let down_exps = req_t(&g, &p("ffn_down_exps.weight"))?;
        let up_shexp = req_t(&g, &p("ffn_up_shexp.weight"))?;
        let down_shexp = req_t(&g, &p("ffn_down_shexp.weight"))?;
        let n_ff_exp = up_exps.ne[1] as usize;

        let init_cap = max_ctx.clamp(64, 1024);
        let ne = cfg.n_embd;
        let pre_attn_shortcut = std::env::var("OCAK_NEMOCHONK_MTP_PRE_ATTN").is_ok_and(|v| v == "1");
        let post_output_norm_h = std::env::var("OCAK_NEMOCHONK_MTP_POST_NORM").map_or(true, |v| v != "0");

        let avail_ram = ocak_sysfs::amdgpu::host_memory().available_bytes;
        let use_direct_store = match std::env::var("OCAK_MTP_DIRECT_IO").as_deref() {
            Ok("1") | Ok("on") | Ok("true") => true,
            Ok("0") | Ok("off") | Ok("false") => false,
            _ => avail_ram > 0 && avail_ram < (10u64 << 30),
        };
        let exp_u_slice = (up_exps.n_bytes / cfg.n_expert.max(1) as u64) as usize;
        let exp_d_slice = (down_exps.n_bytes / cfg.n_expert.max(1) as u64) as usize;
        let exp_stride = (exp_u_slice + exp_d_slice).next_multiple_of(256);
        let (exp_store, exp_buf) = if use_direct_store {
            let cap_mb = std::env::var("OCAK_MTP_L2_MB")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(128);
            let policy = RamBudgetPolicy {
                dynamic: true,
                min_bytes: cap_mb << 20,
                max_bytes: cap_mb << 20,
                reserve_bytes: 64u64 << 30, // force Direct I/O in `resolve_direct_io` (0 OS page-cache bloat)
                hysteresis_bytes: 0,
            };
            match DiskExpertStore::from_gguf_pairs_with_policy(&g, &[Some([&up_exps, &down_exps])], policy) {
                Ok(ds) => {
                    eprintln!(
                        "ocak: nemochonk MTP expert store: L2={} MiB, direct_io={} (zero OS page-cache bloat)",
                        ds.l2_capacity_bytes() >> 20,
                        ds.is_direct_io()
                    );
                    (Some(ds), vec![0u8; cfg.n_used.max(1) * exp_stride])
                }
                Err(e) => {
                    eprintln!("ocak: nemochonk MTP direct store fallback to mmap ({e})");
                    (None, Vec::new())
                }
            }
        } else {
            (None, Vec::new())
        };

        Ok(Self {
            g,
            cfg: cfg.clone(),
            max_ctx,
            tok_embd,
            enorm,
            hnorm,
            eh_proj,
            shared_head_norm,
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            idx_q_norm,
            idx_q_norm_b,
            idx_k_norm,
            idx_k_norm_b,
            idx_q_b,
            idx_k,
            idx_proj,
            ffn_norm,
            pre_exp_norm,
            gate_inp,
            exp_probs_b,
            latent_down,
            latent_up,
            routed_norm,
            up_exps,
            down_exps,
            exp_store,
            exp_stride,
            exp_u_slice,
            exp_d_slice,
            exp_buf,
            up_shexp,
            down_shexp,
            n_ff_exp,
            kv_cap: init_cap,
            kv_k: vec![0.0; init_cap * cfg.head_dim],
            kv_v: vec![0.0; init_cap * cfg.head_dim],
            idx_k_cache: vec![0.0; init_cap * cfg.idx_head_dim],
            last_h: vec![0.0; ne],
            head_h: vec![0.0; ne],
            emb_buf: vec![0.0; ne],
            concat_buf: vec![0.0; 2 * ne],
            x_buf: vec![0.0; ne],
            cur_buf: vec![0.0; ne],
            shortcut_buf: vec![0.0; ne],
            pre_attn_shortcut,
            post_output_norm_h,
        })
    }

    pub fn wants_post_norm_hidden(&self) -> bool {
        self.post_output_norm_h
    }

    pub fn reset(&mut self) {
        self.last_h.fill(0.0);
    }

    fn ensure_cap(&mut self, need: usize) -> Result<(), EngineError> {
        if need > self.max_ctx {
            return Err(EngineError::Context(format!(
                "nemochonk mtp pos {} >= max_ctx {}",
                need - 1,
                self.max_ctx
            )));
        }
        if need <= self.kv_cap {
            return Ok(());
        }
        let next = need.next_power_of_two().min(self.max_ctx);
        self.kv_k.resize(next * self.cfg.head_dim, 0.0);
        self.kv_v.resize(next * self.cfg.head_dim, 0.0);
        self.idx_k_cache.resize(next * self.cfg.idx_head_dim, 0.0);
        self.kv_cap = next;
        Ok(())
    }

    #[inline]
    fn mv(&self, ti: &TensorInfo, x: &[f32], y: &mut [f32]) {
        gemv(ti.ty, self.g.tensor_data(ti), x, y, ti.n_cols(), ti.n_rows());
    }

    /// Runs one MTP step at `pos`:
    /// - When `kv_only == true` (prompt warmup / gap fill), only updates the MQA KV + indexer cache and returns `Ok(None)`.
    /// - When `kv_only == false` (draft step), runs full MQA + Shared + Latent MoE and returns `Ok(Some(&self.head_h))`
    ///   ready for the caller's GPU `output.weight` projection + `argmax`.
    pub fn step(
        &mut self,
        main_g: &GgufFile,
        h_in: Option<&[f32]>,
        token: u32,
        pos: usize,
        kv_only: bool,
    ) -> Result<Option<&[f32]>, EngineError> {
        self.ensure_cap(pos + 1)?;
        let ne = self.cfg.n_embd;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_head;
        let idim = self.cfg.idx_head_dim;
        let inh = self.cfg.idx_n_head;
        let eps = self.cfg.eps;

        // 1. Gather token embedding from main model GGUF + RMSNorm(enorm) and RMSNorm(hnorm) -> eh_proj
        let embd_data = main_g.tensor_data(&self.tok_embd);
        let rb = self.tok_embd.ty.row_bytes(ne).unwrap_or(0);
        let r = token as usize;
        dequantize_row(self.tok_embd.ty, &embd_data[r * rb..(r + 1) * rb], &mut self.emb_buf, ne);
        let h_src: &[f32] = match h_in {
            Some(h) if h.len() == ne => h,
            _ => &self.last_h,
        };
        ops::rms_norm(&self.emb_buf, &self.enorm, &mut self.concat_buf[..ne], eps);
        ops::rms_norm(h_src, &self.hnorm, &mut self.concat_buf[ne..2 * ne], eps);
        gemv(
            self.eh_proj.ty,
            self.g.tensor_data(&self.eh_proj),
            &self.concat_buf,
            &mut self.x_buf,
            self.eh_proj.n_cols(),
            self.eh_proj.n_rows(),
        );

        // Pre-attention shortcut (matches NemoChonk's parallel router architecture)
        if !kv_only && self.pre_attn_shortcut {
            ops::rms_norm(&self.x_buf, &self.pre_exp_norm, &mut self.shortcut_buf, eps);
        }

        // 2. MQA KV + Indexer K update
        ops::rms_norm(&self.x_buf, &self.attn_norm, &mut self.cur_buf, eps);
        let mut k = vec![0.0f32; hd];
        let mut v = vec![0.0f32; hd];
        self.mv(&self.wk, &self.cur_buf, &mut k);
        self.mv(&self.wv, &self.cur_buf, &mut v);
        self.kv_k[pos * hd..(pos + 1) * hd].copy_from_slice(&k);
        self.kv_v[pos * hd..(pos + 1) * hd].copy_from_slice(&v);

        let mut ik_raw = vec![0.0f32; idim];
        let mut ik = vec![0.0f32; idim];
        self.mv(&self.idx_k, &self.cur_buf, &mut ik_raw);
        layer_norm_cpu(&ik_raw, &self.idx_k_norm, &self.idx_k_norm_b, self.cfg.ln_eps, &mut ik);
        self.idx_k_cache[pos * idim..(pos + 1) * idim].copy_from_slice(&ik);

        if kv_only {
            return Ok(None);
        }

        // 3. MQA causal attention (with Lightning sparse indexer when n_kv > idx_top_k)
        let mut q = vec![0.0f32; nh * hd];
        self.mv(&self.wq, &self.cur_buf, &mut q);
        let n_kv = pos + 1;
        let selected: Vec<usize> = if n_kv <= self.cfg.idx_top_k {
            (0..n_kv).collect()
        } else {
            let mut qn = vec![0.0f32; ne];
            layer_norm_cpu(&self.cur_buf, &self.idx_q_norm, &self.idx_q_norm_b, self.cfg.ln_eps, &mut qn);
            let mut iq = vec![0.0f32; inh * idim];
            let mut iw = vec![0.0f32; inh];
            self.mv(&self.idx_q_b, &qn, &mut iq);
            self.mv(&self.idx_proj, &self.cur_buf, &mut iw);
            let wscale = 1.0 / ((idim * inh) as f32).sqrt();
            for w in &mut iw {
                *w *= wscale;
            }
            let mut scores: Vec<(usize, f32)> = (0..n_kv)
                .map(|p| {
                    let kp = &self.idx_k_cache[p * idim..(p + 1) * idim];
                    let mut s = 0.0f32;
                    for h in 0..inh {
                        let qh = &iq[h * idim..(h + 1) * idim];
                        let d: f32 = qh.iter().zip(kp).map(|(a, b)| a * b).sum();
                        s += iw[h] * d.max(0.0);
                    }
                    (p, s)
                })
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scores.truncate(self.cfg.idx_top_k);
            scores.into_iter().map(|(p, _)| p).collect()
        };

        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn_out = vec![0.0f32; nh * hd];
        let mut logits_a = vec![0.0f32; selected.len()];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for (si, &p) in selected.iter().enumerate() {
                let kp = &self.kv_k[p * hd..(p + 1) * hd];
                let dot: f32 = qh.iter().zip(kp).map(|(a, b)| a * b).sum();
                let v_s = dot * scale;
                logits_a[si] = v_s;
                if v_s > mx {
                    mx = v_s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut logits_a {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let oh = &mut attn_out[h * hd..(h + 1) * hd];
            for (si, &p) in selected.iter().enumerate() {
                let w = logits_a[si] * inv;
                let vp = &self.kv_v[p * hd..(p + 1) * hd];
                for i in 0..hd {
                    oh[i] += w * vp[i];
                }
            }
        }
        let mut upd = vec![0.0f32; ne];
        self.mv(&self.wo, &attn_out, &mut upd);
        for i in 0..ne {
            self.x_buf[i] += upd[i];
        }
        if !self.pre_attn_shortcut {
            ops::rms_norm(&self.x_buf, &self.pre_exp_norm, &mut self.shortcut_buf, eps);
        }

        // 4. Shared expert + Latent MoE (512 experts, 10 active in MXFP4 on CPU)
        ops::rms_norm(&self.x_buf, &self.ffn_norm, &mut self.cur_buf, eps);
        let mut sh_mid = vec![0.0f32; self.up_shexp.n_rows()];
        self.mv(&self.up_shexp, &self.cur_buf, &mut sh_mid);
        for v in &mut sh_mid {
            *v = relu2_clamp_scalar(*v, self.cfg.relu_clamp);
        }
        let mut sh_out = vec![0.0f32; ne];
        self.mv(&self.down_shexp, &sh_mid, &mut sh_out);

        let n_exp = self.cfg.n_expert;
        let nu = self.cfg.n_used;
        let mut r_logits = vec![0.0f32; n_exp];
        self.mv(&self.gate_inp, &self.shortcut_buf, &mut r_logits);
        let probs: Vec<f32> = r_logits.iter().map(|&lv| 1.0 / (1.0 + (-lv).exp())).collect();
        let mut scored: Vec<(usize, f32)> = (0..n_exp)
            .map(|e| {
                let base = if self.cfg.router_bias_on_logits { r_logits[e] } else { probs[e] };
                (e, base + self.exp_probs_b[e])
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(nu);
        let wsum: f32 = scored.iter().map(|&(e, _)| probs[e]).sum();
        let mult = if self.cfg.exp_norm {
            self.cfg.exp_scale / (wsum + 1e-20)
        } else {
            self.cfg.exp_scale
        };
        let ids: Vec<u32> = scored.iter().map(|&(e, _)| e as u32).collect();
        let ws: Vec<f32> = scored.iter().map(|&(e, _)| probs[e] * mult).collect();

        let ld = self.cfg.moe_latent;
        let mut lat_in = vec![0.0f32; ld];
        self.mv(&self.latent_down, &self.shortcut_buf, &mut lat_in);
        let lat_out = if let Some(ds) = self.exp_store.as_mut() {
            let eids: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
            ds.fetch_experts_batch(0, &eids, &mut self.exp_buf, self.exp_stride)?;
            cpu_latent_experts_packed(
                self.up_exps.ty,
                self.down_exps.ty,
                &self.exp_buf,
                self.exp_stride,
                self.exp_u_slice,
                self.exp_d_slice,
                &ws,
                &lat_in,
                ld,
                self.n_ff_exp,
                self.cfg.relu_clamp,
            )
        } else {
            cpu_latent_experts(
                &self.g,
                &self.up_exps,
                &self.down_exps,
                n_exp,
                &ids,
                &ws,
                &lat_in,
                1,
                nu,
                ld,
                self.n_ff_exp,
                self.cfg.relu_clamp,
            )
        };
        let mut lat_norm = vec![0.0f32; ld];
        ops::rms_norm(&lat_out, &self.routed_norm, &mut lat_norm, eps);
        let mut routed = vec![0.0f32; ne];
        self.mv(&self.latent_up, &lat_norm, &mut routed);

        for i in 0..ne {
            self.last_h[i] = self.x_buf[i] + sh_out[i] + routed[i];
        }
        ops::rms_norm(&self.last_h, &self.shared_head_norm, &mut self.head_h, eps);
        Ok(Some(&self.head_h))
    }

    pub fn warm(&mut self, main_g: &GgufFile, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let n = hs.len().min(tokens.len());
        for i in 0..n {
            self.step(main_g, Some(&hs[i]), tokens[i], pos0 + i, true)?;
        }
        Ok(n)
    }
}

/// Runs `n_act = ws.len()` single-token latent experts directly from a contiguous packed buffer
/// (`[up_bytes | down_bytes]` per expert, spaced by `stride`), avoiding OS `mmap` page-cache bloat.
#[allow(clippy::too_many_arguments)]
fn cpu_latent_experts_packed(
    up_ty: ocak_gguf::GgmlType,
    down_ty: ocak_gguf::GgmlType,
    packed: &[u8],
    stride: usize,
    u_slice: usize,
    d_slice: usize,
    ws: &[f32],
    lat_in: &[f32],
    ld: usize,
    ffe: usize,
    relu_clamp: f32,
) -> Vec<f32> {
    let n_act = ws.len();
    let u_rb = u_slice / ffe;
    let d_rb = d_slice / ld;
    let up_chunk = 256usize.min(ffe);
    let dn_chunk = 128usize.min(ld);

    let mut eu = vec![0.0f32; n_act * ffe];
    let up_q8k = ocak_cpu::q8::enabled() && ocak_cpu::q8::q8k_supported(up_ty) && ld.is_multiple_of(256);
    if up_q8k {
        let mut a = ocak_cpu::q8::Q8KAct::default();
        a.quantize(&lat_in[..ld]);
        eu.par_chunks_mut(up_chunk).enumerate().for_each(|(ci, dst)| {
            let cpe = ffe.div_ceil(up_chunk);
            let ai = ci / cpe;
            let r0 = (ci % cpe) * up_chunk;
            let rows = dst.len();
            let base = ai * stride;
            let wr = &packed[base + r0 * u_rb..base + (r0 + rows) * u_rb];
            ocak_cpu::q8::rows_dot_q8k(up_ty, wr, u_rb, &a, dst);
            for v in dst.iter_mut() {
                *v = relu2_clamp_scalar(*v, relu_clamp);
            }
        });
    } else if ocak_cpu::q8::enabled() && ocak_cpu::q8::supported(up_ty) && ld.is_multiple_of(32) {
        let mut a = ocak_cpu::q8::Q8Act::default();
        a.quantize(&lat_in[..ld]);
        eu.par_chunks_mut(up_chunk).enumerate().for_each(|(ci, dst)| {
            let cpe = ffe.div_ceil(up_chunk);
            let ai = ci / cpe;
            let r0 = (ci % cpe) * up_chunk;
            let rows = dst.len();
            let base = ai * stride;
            let wr = &packed[base + r0 * u_rb..base + (r0 + rows) * u_rb];
            ocak_cpu::q8::rows_dot_q8(up_ty, wr, u_rb, &a, dst);
            for v in dst.iter_mut() {
                *v = relu2_clamp_scalar(*v, relu_clamp);
            }
        });
    } else {
        eu.par_chunks_mut(up_chunk).enumerate().for_each(|(ci, dst)| {
            let cpe = ffe.div_ceil(up_chunk);
            let ai = ci / cpe;
            let r0 = (ci % cpe) * up_chunk;
            let rows = dst.len();
            let base = ai * stride;
            let wr = &packed[base + r0 * u_rb..base + (r0 + rows) * u_rb];
            gemm_serial(up_ty, wr, &lat_in[..ld], dst, ld, rows, 1);
            for v in dst.iter_mut() {
                *v = relu2_clamp_scalar(*v, relu_clamp);
            }
        });
    }

    let mut ed = vec![0.0f32; n_act * ld];
    let dn_q8k = ocak_cpu::q8::enabled() && ocak_cpu::q8::q8k_supported(down_ty) && ffe.is_multiple_of(256);
    if dn_q8k {
        let acts: Vec<ocak_cpu::q8::Q8KAct> = eu
            .par_chunks_exact(ffe)
            .map(|row| {
                let mut a = ocak_cpu::q8::Q8KAct::default();
                a.quantize(row);
                a
            })
            .collect();
        ed.par_chunks_mut(dn_chunk).enumerate().for_each(|(ci, dst)| {
            let cpe = ld.div_ceil(dn_chunk);
            let ai = ci / cpe;
            let r0 = (ci % cpe) * dn_chunk;
            let rows = dst.len();
            let base = ai * stride + u_slice;
            let wr = &packed[base + r0 * d_rb..base + (r0 + rows) * d_rb];
            ocak_cpu::q8::rows_dot_q8k(down_ty, wr, d_rb, &acts[ai], dst);
        });
    } else if ocak_cpu::q8::enabled() && ocak_cpu::q8::supported(down_ty) && ffe.is_multiple_of(32) {
        let acts: Vec<ocak_cpu::q8::Q8Act> = eu
            .par_chunks_exact(ffe)
            .map(|row| {
                let mut a = ocak_cpu::q8::Q8Act::default();
                a.quantize(row);
                a
            })
            .collect();
        ed.par_chunks_mut(dn_chunk).enumerate().for_each(|(ci, dst)| {
            let cpe = ld.div_ceil(dn_chunk);
            let ai = ci / cpe;
            let r0 = (ci % cpe) * dn_chunk;
            let rows = dst.len();
            let base = ai * stride + u_slice;
            let wr = &packed[base + r0 * d_rb..base + (r0 + rows) * d_rb];
            ocak_cpu::q8::rows_dot_q8(down_ty, wr, d_rb, &acts[ai], dst);
        });
    } else {
        ed.par_chunks_mut(dn_chunk).enumerate().for_each(|(ci, dst)| {
            let cpe = ld.div_ceil(dn_chunk);
            let ai = ci / cpe;
            let r0 = (ci % cpe) * dn_chunk;
            let rows = dst.len();
            let base = ai * stride + u_slice;
            let wr = &packed[base + r0 * d_rb..base + (r0 + rows) * d_rb];
            gemm_serial(down_ty, wr, &eu[ai * ffe..(ai + 1) * ffe], dst, ffe, rows, 1);
        });
    }

    let mut lat_out = vec![0.0f32; ld];
    for ai in 0..n_act {
        let w = ws[ai];
        let e_out = &ed[ai * ld..(ai + 1) * ld];
        for d in 0..ld {
            lat_out[d] += w * e_out[d];
        }
    }
    lat_out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_auto_gate_skips_nvme_bound_and_enables_vram_or_high_ram() {
        // Only run default-auto assertions when user hasn't exported overrides in the test shell.
        if std::env::var_os("OCAK_DISABLE_MTP").is_some()
            || std::env::var_os("OCAK_MTP_MODEL").is_some()
            || std::env::var_os("OCAK_NEMOCHONK_MTP").is_some()
        {
            return;
        }
        // VRAM/GTT/RAM-resident (0 disk experts) -> enabled automatically.
        assert!(should_enable_mtp(0, 0));
        // High-RAM workstation: L1 (6 GiB) + L2 (16 GiB) = 22 GiB >= 50% of 27 GiB disk experts -> enabled.
        assert!(should_enable_mtp(27u64 << 30, 22u64 << 30));
        // Zephyrus 8 GiB VRAM + 16 GiB RAM: L1 (2.2 GiB) + L2 (4 GiB) = 6.2 GiB < 50% of 27 GiB -> auto-skipped.
        assert!(!should_enable_mtp(27u64 << 30, 6u64 << 30));
    }
}
