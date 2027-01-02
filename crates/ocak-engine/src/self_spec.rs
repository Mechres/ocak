//! Experimental zero-extra-RAM lossless self-speculative decoding (`OCAK_SELF_SPEC`).
//!
//! All modes are opt-in via environment variables (off by default, zero overhead when unset) and
//! verified by the exact full target model (`forward_verify_argmax` / `forward_verify_logits`),
//! so output is 100% lossless / bit-identical to plain greedy decoding.
//!
//! Modes (`OCAK_SELF_SPEC`):
//! - `skip_layer`    : SWIFT-style layer skipping (skips `OCAK_SELF_SKIP_PCT`% of middle layers)
//! - `skip_ffn`      : Skips `OCAK_SELF_SKIP_PCT`% of middle FFN blocks while keeping 100% of attention/KV
//! - `sparse_kv`     : TriForce-style local sliding-window KV drafting (`OCAK_SELF_KV_WINDOW`, default 256)
//! - `sparse_kv_ffn` : Combines local sliding-window KV drafting with middle FFN skipping
//! - `teal`          : (CPU) TEAL/CATS dynamic FFN neuron-skipping on `W_up` (`|silu(gate[i])| < alpha * mean_abs`)

use crate::config::{LayerKind, ModelConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelfSpecKind {
    SkipLayer,
    SkipFfn,
    SparseKv,
    SparseKvFfn,
    Teal,
}

#[derive(Clone, Debug)]
pub(crate) struct SelfSpec {
    pub kind: SelfSpecKind,
    pub n_drafts: usize,
    pub skip_layer: Vec<bool>,
    pub skip_ffn: Vec<bool>,
    pub kv_window: usize,
    /// TEAL dynamic sparsity multiplier (`|silu(gate[i])| < teal_alpha * mean_abs` -> skip `up` row).
    pub teal_alpha: f32,
}

fn parse_kind() -> Option<SelfSpecKind> {
    match std::env::var("OCAK_SELF_SPEC").ok()?.to_ascii_lowercase().as_str() {
        "skip_layer" | "skip" | "swift" => Some(SelfSpecKind::SkipLayer),
        "skip_ffn" | "ffn" => Some(SelfSpecKind::SkipFfn),
        "sparse_kv" | "triforce" => Some(SelfSpecKind::SparseKv),
        "sparse_kv_ffn" | "triforce_ffn" => Some(SelfSpecKind::SparseKvFfn),
        "teal" | "cats" => Some(SelfSpecKind::Teal),
        _ => None,
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Evenly selects `pct`% of `[keep_first .. n_layer - keep_last]` to skip using Bresenham spacing.
fn build_skip_mask(n_layer: usize, keep_first: usize, keep_last: usize, pct: usize) -> Vec<bool> {
    let mut mask = vec![false; n_layer];
    let lo = keep_first.min(n_layer);
    let hi = n_layer.saturating_sub(keep_last).max(lo);
    let mid = hi - lo;
    let n_skip = (mid * pct.min(90) + 50) / 100;
    if n_skip == 0 || mid == 0 {
        return mask;
    }
    for k in 0..n_skip {
        let idx = lo + (k * mid + mid / 2) / n_skip;
        if idx < hi {
            mask[idx] = true;
        }
    }
    mask
}

/// Number of self-speculative drafts requested by `OCAK_SELF_SPEC` for `cfg`, or 0 when disabled/unsupported.
pub(crate) fn draft_count(cfg: &ModelConfig, is_cpu: bool) -> usize {
    let Some(kind) = parse_kind() else {
        return 0;
    };
    if !is_cpu && kind == SelfSpecKind::Teal {
        return 0;
    }
    if !supported_model(cfg) {
        return 0;
    }
    env_usize("OCAK_SELF_DRAFTS", 4).clamp(1, 8)
}

fn supported_model(cfg: &ModelConfig) -> bool {
    !cfg.is_hybrid
        && cfg.mhc.is_none()
        && cfg.canvas.is_none()
        && cfg.mask_drafts.is_none()
        && cfg.n_layer >= 8
        && !cfg.spec().batched_decode
        && cfg.layer_kinds.iter().all(|k| matches!(k, LayerKind::FullAttn { .. }))
}

impl SelfSpec {
    pub(crate) fn from_env(cfg: &ModelConfig, is_cpu: bool) -> Option<Self> {
        let kind = parse_kind()?;
        if !is_cpu && kind == SelfSpecKind::Teal {
            return None;
        }
        if !supported_model(cfg) {
            return None;
        }
        let n_drafts = env_usize("OCAK_SELF_DRAFTS", 4).clamp(1, 8);
        let pct = env_usize("OCAK_SELF_SKIP_PCT", 50).clamp(1, 90);
        let keep_first = env_usize("OCAK_SELF_KEEP_FIRST", 2);
        let keep_last = env_usize("OCAK_SELF_KEEP_LAST", 2);
        let kv_window = env_usize("OCAK_SELF_KV_WINDOW", 256).max(32);
        let teal_alpha = env_f32("OCAK_SELF_TEAL_ALPHA", 1.0).max(0.0);

        let skip_layer = match kind {
            SelfSpecKind::SkipLayer => build_skip_mask(cfg.n_layer, keep_first, keep_last, pct),
            _ => vec![false; cfg.n_layer],
        };
        let skip_ffn = match kind {
            SelfSpecKind::SkipFfn | SelfSpecKind::SparseKvFfn => build_skip_mask(cfg.n_layer, keep_first, keep_last, pct),
            _ => vec![false; cfg.n_layer],
        };

        let n_sl = skip_layer.iter().filter(|&&b| b).count();
        let n_sf = skip_ffn.iter().filter(|&&b| b).count();
        eprintln!(
            "ocak: self-speculative decode ({kind:?}): drafts={n_drafts}, skip_layers={n_sl}/{}, skip_ffn={n_sf}/{}, kv_window={kv_window}, teal_alpha={teal_alpha:.2}",
            cfg.n_layer, cfg.n_layer
        );
        Some(Self {
            kind,
            n_drafts,
            skip_layer,
            skip_ffn,
            kv_window,
            teal_alpha,
        })
    }

    #[inline]
    pub(crate) fn should_skip_layer(&self, li: usize) -> bool {
        self.skip_layer.get(li).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn should_skip_ffn(&self, li: usize) -> bool {
        self.skip_ffn.get(li).copied().unwrap_or(false)
    }

    /// Next active (non-skipped) layer strictly after `li` within `..end`.
    #[inline]
    pub(crate) fn next_active_layer(&self, li: usize, end: usize) -> Option<usize> {
        ((li + 1)..end).find(|&j| !self.should_skip_layer(j))
    }

    /// Effective sliding window during drafting for a layer with native window `native_sw`.
    #[inline]
    pub(crate) fn draft_sliding_window(&self, native_sw: usize, pos: usize) -> usize {
        if matches!(self.kind, SelfSpecKind::SparseKv | SelfSpecKind::SparseKvFfn) && pos >= self.kv_window * 2 {
            if native_sw == 0 {
                self.kv_window
            } else {
                native_sw.min(self.kv_window)
            }
        } else {
            native_sw
        }
    }

    /// Whether sparse-KV drafting actually saves work at `pos` (only when context exceeds 2x window).
    #[inline]
    pub(crate) fn active_at(&self, pos: usize) -> bool {
        match self.kind {
            SelfSpecKind::SparseKv => pos >= self.kv_window * 2,
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_mask_preserves_edges_and_spaces_evenly() {
        let m = build_skip_mask(36, 2, 2, 50);
        assert!(!m[0] && !m[1] && !m[34] && !m[35]);
        assert_eq!(m.iter().filter(|&&b| b).count(), 16);
    }
}
