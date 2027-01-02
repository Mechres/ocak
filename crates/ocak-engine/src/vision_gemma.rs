//! Gemma vision frontends (`clip` mmproj), CPU reference versions. Three projector types, mirroring llama.cpp
//! `tools/mtmd/models/{gemma4v,gemma4uv,siglip}.cpp`:
//!
//! - `gemma4v` (Gemma 4 E2B / E4B): 16x16 patches (pixels scaled to [-1, 1]) without bias, learned x and y
//!   position tables, pre-norm RMS blocks with per-head Q/K norms, a weightless V norm, 2D rotary positions
//!   (first half of each head rotates NeoX-style with the patch column, second half with the row, theta 100),
//!   attention scale 1, post-attention / post-FFN norms, a GELU-gated FFN and clamped linears
//!   (`Gemma4ClippableLinear`); then a 3x3 average pool, scale sqrt(width), a weightless RMS norm and the projection.
//! - `gemma4uv` (Gemma 4 12B and larger): no transformer at all. 48x48 patches are LayerNorm'd, projected,
//!   LayerNorm'd, get the x / y position rows, LayerNorm'd again, RMS-normalised and projected.
//! - `gemma3` (Gemma 3 4B and larger): SigLIP at a fixed 896x896 (14x14 patches with bias, learned position table,
//!   27 LayerNorm blocks, GELU MLP, `post_ln`), a 4x4 average pool to 256 tokens, RMS norm times
//!   `soft_emb_norm` and the input projection.

use crate::exec::EngineError;
use crate::nn::layer_norm;
use crate::vision::{dot, gelu_tanh, linear_rows, VisionEmbeds};
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaVisionKind {
    /// Gemma 4 E2B / E4B ViT.
    G4,
    /// Gemma 4 12B / 26B / 31B patch embedder.
    G4Unified,
    /// Gemma 3 SigLIP.
    G3,
}

fn missing(name: &str) -> EngineError {
    EngineError::Unsupported(format!("gemma vision: missing {name}"))
}
pub(crate) fn req_t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name).cloned().ok_or_else(|| missing(name))
}
pub(crate) fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    g.try_tensor_to_f32(&req_t(g, name)?).map_err(|e| EngineError::Gguf(e.to_string()))
}
pub(crate) fn opt_f32(g: &GgufFile, name: &str) -> Result<Option<Vec<f32>>, EngineError> {
    g.tensor(name)
        .map(|t| g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string())))
        .transpose()
}
fn scalar(g: &GgufFile, name: &str, default: f32) -> Result<f32, EngineError> {
    Ok(match opt_f32(g, name)? {
        Some(v) if v.len() == 1 => v[0],
        Some(_) => return Err(EngineError::Unsupported(format!("gemma vision: {name} is not a scalar"))),
        None => default,
    })
}

/// A linear layer: a GGUF weight (`m` rows of `k`), or a dense f32 matrix when the file stores it transposed.
pub(crate) enum LinW {
    Gguf(TensorInfo),
    Dense { w: Vec<f32>, k: usize, m: usize },
}

pub(crate) struct Lin {
    pub w: LinW,
    pub b: Option<Vec<f32>>,
    /// `Gemma4ClippableLinear`: (input min, input max, output min, output max).
    pub clamp: Option<[f32; 4]>,
}

impl Lin {
    pub(crate) fn load(g: &GgufFile, base: &str, clamped: bool) -> Result<Self, EngineError> {
        let clamp = if clamped {
            let c = [
                scalar(g, &format!("{base}.input_min"), f32::MIN)?,
                scalar(g, &format!("{base}.input_max"), f32::MAX)?,
                scalar(g, &format!("{base}.output_min"), f32::MIN)?,
                scalar(g, &format!("{base}.output_max"), f32::MAX)?,
            ];
            (c != [f32::MIN, f32::MAX, f32::MIN, f32::MAX]).then_some(c)
        } else {
            None
        };
        Ok(Self {
            w: LinW::Gguf(req_t(g, &format!("{base}.weight"))?),
            b: opt_f32(g, &format!("{base}.bias"))?,
            clamp,
        })
    }

    /// (input width, output width).
    pub(crate) fn dims(&self) -> (usize, usize) {
        match &self.w {
            LinW::Gguf(t) => (t.n_cols(), t.n_rows()),
            LinW::Dense { k, m, .. } => (*k, *m),
        }
    }

    /// Checks the input width (and the output width when given) and the bias length; returns the output width. A
    /// projector file whose tensors do not match its metadata would otherwise slice out of bounds while encoding.
    pub(crate) fn check(&self, what: &str, k: usize, m: Option<usize>) -> Result<usize, EngineError> {
        let (ck, cm) = self.dims();
        if ck != k || cm == 0 || m.is_some_and(|m| m != cm) || self.b.as_ref().is_some_and(|b| b.len() != cm) {
            return Err(EngineError::Unsupported(format!(
                "gemma projector: {what} is {ck}x{cm}, expected {k}x{}",
                m.map_or("?".to_string(), |m| m.to_string())
            )));
        }
        Ok(cm)
    }

    pub fn out_width(&self) -> usize {
        match &self.w {
            LinW::Gguf(t) => t.n_rows(),
            LinW::Dense { m, .. } => *m,
        }
    }

    pub(crate) fn apply(&self, g: &GgufFile, x: &[f32], n: usize) -> Vec<f32> {
        let clamped;
        let x = match self.clamp {
            Some([lo, hi, _, _]) => {
                clamped = x.par_iter().map(|v| v.clamp(lo, hi)).collect::<Vec<f32>>();
                &clamped[..]
            }
            None => x,
        };
        let mut y = match &self.w {
            LinW::Gguf(t) => linear_rows(g, t, self.b.as_deref(), x, n),
            LinW::Dense { w, k, m } => {
                let (k, m) = (*k, *m);
                let mut y = vec![0f32; n * m];
                y.par_chunks_mut(m).enumerate().for_each(|(t, row)| {
                    let xt = &x[t * k..(t + 1) * k];
                    for (r, v) in row.iter_mut().enumerate() {
                        *v = dot(&w[r * k..(r + 1) * k], xt) + self.b.as_ref().map_or(0.0, |b| b[r]);
                    }
                });
                y
            }
        };
        if let Some([_, _, lo, hi]) = self.clamp {
            y.par_iter_mut().for_each(|v| *v = v.clamp(lo, hi));
        }
        y
    }
}

/// The two FFN matrices in the order they run. Some Gemma 3 files (ggml-org's) have their names the other way round.
fn ffn_in_order(up: Lin, down: Lin, n_embd: usize) -> (Lin, Lin) {
    let (k, m) = up.dims();
    if k != n_embd && m == n_embd && down.dims() == (n_embd, k) {
        (down, up)
    } else {
        (up, down)
    }
}

pub(crate) struct GBlock {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Option<Vec<f32>>,
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub attn_post: Option<Vec<f32>>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Option<Vec<f32>>,
    pub up: Lin,
    pub gate: Option<Lin>,
    pub down: Lin,
    pub ffn_post: Option<Vec<f32>>,
}

pub struct GemmaVisionEncoder {
    pub(crate) g: Arc<GgufFile>,
    pub kind: GemmaVisionKind,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) eps: f32,
    /// Pixels per patch side.
    pub(crate) patch: usize,
    /// Average-pool kernel (G4: 3, G3: 4; the unified embedder pools inside its patches).
    pub(crate) pool: usize,
    /// G4 / G3: `[n_embd][3 * patch * patch]` conv kernel; G4Unified uses `patch_lin` instead.
    pub(crate) patch_w: Vec<f32>,
    pub(crate) patch_b: Option<Vec<f32>>,
    pub(crate) patch_lin: Option<Lin>,
    /// G4 / G4Unified: `[2][n_pos][n_embd]` (x table, then y table); G3: `[n_patches][n_embd]`.
    pub(crate) pos: Vec<f32>,
    pub(crate) n_pos: usize,
    pub(crate) blocks: Vec<GBlock>,
    pub(crate) post_ln: Option<(Vec<f32>, Vec<f32>)>,
    /// G4Unified: LayerNorms before / after the patch projection and after the positions.
    pub(crate) patch_norms: Vec<(Vec<f32>, Vec<f32>)>,
    pub(crate) soft_emb_norm: Option<Vec<f32>>,
    pub(crate) std_bias: Option<Vec<f32>>,
    pub(crate) std_scale: Option<Vec<f32>>,
    pub(crate) proj: Lin,
    /// G3: fixed square input side.
    pub(crate) image_size: usize,
}

impl GemmaVisionEncoder {
    /// The projector type of a Gemma mmproj, or None for any other file.
    pub fn kind_of(g: &GgufFile) -> Option<GemmaVisionKind> {
        let ty = g
            .get_str("clip.vision.projector_type")
            .or_else(|| g.get_str("clip.projector_type"))?;
        match ty {
            "gemma4v" => Some(GemmaVisionKind::G4),
            "gemma4uv" => Some(GemmaVisionKind::G4Unified),
            "gemma3" => Some(GemmaVisionKind::G3),
            _ => None,
        }
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let kind = Self::kind_of(&g).ok_or_else(|| EngineError::Unsupported("mmproj is not a Gemma vision projector".into()))?;
        let n_embd = g.get_u64("clip.vision.embedding_length").unwrap_or(0) as usize;
        let n_head = g.get_u64("clip.vision.attention.head_count").unwrap_or(1).max(1) as usize;
        let n_blk = g.get_u64("clip.vision.block_count").unwrap_or(0) as usize;
        let patch = g.get_u64("clip.vision.patch_size").unwrap_or(16) as usize;
        let eps = g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        let image_size = g.get_u64("clip.vision.image_size").unwrap_or(896) as usize;
        if n_embd == 0 || !n_embd.is_multiple_of(n_head) {
            return Err(EngineError::Unsupported(format!("gemma vision: width {n_embd}, heads {n_head}")));
        }
        let hd = n_embd / n_head;
        if kind == GemmaVisionKind::G4 && !hd.is_multiple_of(4) {
            return Err(EngineError::Unsupported(format!("gemma4v head width {hd}")));
        }
        let clamped = kind == GemmaVisionKind::G4;
        let (patch, pool) = match kind {
            GemmaVisionKind::G4 => (patch, g.get_u64("clip.vision.projector.scale_factor").unwrap_or(3) as usize),
            GemmaVisionKind::G4Unified => (patch * g.get_u64("clip.vision.projector.scale_factor").unwrap_or(3) as usize, 1),
            GemmaVisionKind::G3 => (patch, g.get_u64("clip.vision.projector.scale_factor").unwrap_or(4) as usize),
        };
        let taps = 3 * patch * patch;
        let (patch_w, patch_lin) = if kind == GemmaVisionKind::G4Unified {
            let l = Lin::load(&g, "v.patch_embd", false)?;
            match &l.w {
                LinW::Gguf(t) if t.n_cols() == taps && t.n_rows() == n_embd => {}
                _ => return Err(EngineError::Unsupported("gemma4uv: unexpected patch embedding shape".into())),
            }
            (Vec::new(), Some(l))
        } else {
            let w = req_f32(&g, "v.patch_embd.weight")?;
            if w.len() != n_embd * taps {
                return Err(EngineError::Unsupported("gemma vision: unexpected patch embedding shape".into()));
            }
            (w, None)
        };
        let patch_b = if kind == GemmaVisionKind::G4Unified {
            None
        } else {
            opt_f32(&g, "v.patch_embd.bias")?
        };
        let pos = req_f32(&g, "v.position_embd.weight")?;
        let n_pos = match kind {
            GemmaVisionKind::G3 => pos.len() / n_embd,
            _ => pos.len() / (2 * n_embd),
        };
        if kind == GemmaVisionKind::G3 && n_pos != (image_size / patch).pow(2) {
            return Err(EngineError::Unsupported(
                "gemma3 vision: position table does not match the image size".into(),
            ));
        }
        let mut blocks = Vec::with_capacity(n_blk);
        for i in 0..n_blk {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            let (up, down) = ffn_in_order(
                Lin::load(&g, &p("ffn_up"), clamped)?,
                Lin::load(&g, &p("ffn_down"), clamped)?,
                n_embd,
            );
            blocks.push(GBlock {
                ln1_w: req_f32(&g, &p("ln1.weight"))?,
                ln1_b: opt_f32(&g, &p("ln1.bias"))?,
                q: Lin::load(&g, &p("attn_q"), clamped)?,
                k: Lin::load(&g, &p("attn_k"), clamped)?,
                v: Lin::load(&g, &p("attn_v"), clamped)?,
                o: Lin::load(&g, &p("attn_out"), clamped)?,
                q_norm: opt_f32(&g, &p("attn_q_norm.weight"))?,
                k_norm: opt_f32(&g, &p("attn_k_norm.weight"))?,
                attn_post: opt_f32(&g, &p("attn_post_norm.weight"))?,
                ln2_w: req_f32(&g, &p("ln2.weight"))?,
                ln2_b: opt_f32(&g, &p("ln2.bias"))?,
                up,
                gate: if g.tensor(&p("ffn_gate.weight")).is_some() {
                    Some(Lin::load(&g, &p("ffn_gate"), clamped)?)
                } else {
                    None
                },
                down,
                ffn_post: opt_f32(&g, &p("ffn_post_norm.weight"))?,
            });
        }
        if blocks
            .iter()
            .any(|b| b.q_norm.as_ref().is_some_and(|w| w.len() != hd) || b.k_norm.as_ref().is_some_and(|w| w.len() != hd))
        {
            return Err(EngineError::Unsupported("gemma vision: Q/K norms are not per head".into()));
        }
        // Every tensor must have the width the metadata promises: a mismatched or damaged projector would otherwise
        // slice out of bounds (CPU) or read past a buffer (GPU) when it encodes.
        let want = |what: String, v: &[f32], n: usize| -> Result<(), EngineError> {
            if v.len() == n {
                Ok(())
            } else {
                Err(EngineError::Unsupported(format!(
                    "gemma vision: {what} has {} values, expected {n}",
                    v.len()
                )))
            }
        };
        let per_pos = if kind == GemmaVisionKind::G3 { n_embd } else { 2 * n_embd };
        if n_pos == 0 || pos.len() != n_pos * per_pos {
            return Err(EngineError::Unsupported(
                "gemma vision: position table does not match the width".into(),
            ));
        }
        if let Some(b) = &patch_b {
            want("patch bias".into(), b, n_embd)?;
        }
        let mut ffn = None;
        for (i, b) in blocks.iter().enumerate() {
            want(format!("block {i} ln1"), &b.ln1_w, n_embd)?;
            want(format!("block {i} ln2"), &b.ln2_w, n_embd)?;
            for (what, v) in [
                ("ln1 bias", &b.ln1_b),
                ("ln2 bias", &b.ln2_b),
                ("attn post norm", &b.attn_post),
                ("ffn post norm", &b.ffn_post),
            ] {
                if let Some(v) = v {
                    want(format!("block {i} {what}"), v, n_embd)?;
                }
            }
            for (what, l) in [("attn_q", &b.q), ("attn_k", &b.k), ("attn_v", &b.v), ("attn_out", &b.o)] {
                l.check(&format!("block {i} {what}"), n_embd, Some(n_embd))?;
            }
            let f = b.up.check(&format!("block {i} ffn_up"), n_embd, None)?;
            if let Some(gate) = &b.gate {
                gate.check(&format!("block {i} ffn_gate"), n_embd, Some(f))?;
            }
            b.down.check(&format!("block {i} ffn_down"), f, Some(n_embd))?;
            // The GPU encoder sizes its FFN buffers from one block.
            if *ffn.get_or_insert(f) != f {
                return Err(EngineError::Unsupported("gemma vision: blocks have different FFN widths".into()));
            }
        }
        let post_ln = match (opt_f32(&g, "v.post_ln.weight")?, opt_f32(&g, "v.post_ln.bias")?) {
            (Some(w), Some(b)) => Some((w, b)),
            _ => None,
        };
        let mut patch_norms = Vec::new();
        if kind == GemmaVisionKind::G4Unified {
            for i in 1..=3 {
                patch_norms.push((
                    req_f32(&g, &format!("v.patch_norm.{i}.weight"))?,
                    req_f32(&g, &format!("v.patch_norm.{i}.bias"))?,
                ));
            }
        }
        let proj = if kind == GemmaVisionKind::G3 {
            // Stored as [n_embd rows][n_out]: transpose into n_out rows of n_embd.
            let t = req_t(&g, "mm.input_projection.weight")?;
            let raw = g.try_tensor_to_f32(&t).map_err(|e| EngineError::Gguf(e.to_string()))?;
            let (m, k) = (t.n_cols(), t.n_rows());
            if k != n_embd {
                return Err(EngineError::Unsupported("gemma3 vision: unexpected projection shape".into()));
            }
            let mut w = vec![0f32; m * k];
            for r in 0..k {
                for c in 0..m {
                    w[c * k + r] = raw[r * m + c];
                }
            }
            Lin {
                w: LinW::Dense { w, k, m },
                b: None,
                clamp: None,
            }
        } else {
            Lin::load(&g, "mm.input_projection", clamped)?
        };
        if let Some((w, b)) = &post_ln {
            want("post_ln weight".into(), w, n_embd)?;
            want("post_ln bias".into(), b, n_embd)?;
        }
        // The first norm runs over the raw patch pixels, the other two over the embedding.
        for (i, (w, b)) in patch_norms.iter().enumerate() {
            let n = if i == 0 { taps } else { n_embd };
            want(format!("patch norm {i} weight"), w, n)?;
            want(format!("patch norm {i} bias"), b, n)?;
        }
        let (soft_emb_norm, std_bias, std_scale) = (
            opt_f32(&g, "mm.soft_emb_norm.weight")?,
            opt_f32(&g, "v.std_bias")?,
            opt_f32(&g, "v.std_scale")?,
        );
        for (what, v) in [
            ("soft_emb_norm", &soft_emb_norm),
            ("std_bias", &std_bias),
            ("std_scale", &std_scale),
        ] {
            if let Some(v) = v {
                want(what.into(), v, n_embd)?;
            }
        }
        proj.check("the input projection", n_embd, None)?;
        Ok(Self {
            kind,
            n_embd,
            n_head,
            eps,
            patch,
            pool,
            patch_w,
            patch_b,
            patch_lin,
            pos,
            n_pos,
            blocks,
            post_ln,
            patch_norms,
            soft_emb_norm,
            std_bias,
            std_scale,
            proj,
            image_size,
            g,
        })
    }

    /// Decoder width of the produced embeddings.
    pub fn n_out(&self) -> usize {
        self.proj.out_width()
    }

    /// Pixel alignment of the input image sides.
    pub fn align(&self) -> usize {
        self.patch * self.pool
    }

    /// Most embeddings one image may produce for its decoder. The tokens of one image attend to each other in both
    /// directions on Gemma 3 and on Gemma 4 except E2B / E4B (decoder widths 1536 / 2560), so the whole image has
    /// to be one prefill batch: 256 tokens, the smallest batch any executor uses. Otherwise Gemma 4's 1120.
    pub fn max_image_tokens(&self) -> usize {
        let bidirectional = self.kind == GemmaVisionKind::G3 || !matches!(self.n_out(), 1536 | 2560);
        if bidirectional {
            256
        } else {
            1120
        }
    }

    /// Planar `[3][h][w]` input. G4: pixels in [0, 1] (the encoder maps them to [-1, 1]); G4Unified: [0, 1];
    /// G3: `(x - 0.5) / 0.5`, `h = w = image_size`. Sides must be multiples of `align()`.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let a = self.align();
        if h == 0 || w == 0 || !h.is_multiple_of(a) || !w.is_multiple_of(a) || chw.len() != 3 * h * w {
            return Err(EngineError::Unsupported(format!("image {w}x{h}: sides must be multiples of {a}")));
        }
        if self.kind == GemmaVisionKind::G3 && (h != self.image_size || w != self.image_size) {
            return Err(EngineError::Unsupported(format!(
                "gemma3 vision takes {0}x{0} images",
                self.image_size
            )));
        }
        let (ph, pw) = (h / self.patch, w / self.patch);
        if self.kind != GemmaVisionKind::G3 && (ph > self.n_pos || pw > self.n_pos) {
            return Err(EngineError::Unsupported(format!("image {w}x{h} exceeds the position table")));
        }
        let hid = self.embed_patches(chw, h, w);
        let hid = self.run_blocks(hid, ph, pw, None);
        Ok(self.finish(self.post_blocks(hid), ph, pw))
    }

    /// Patch embeddings (+ positions; G4Unified: the whole embedder up to the final norm) in row-major patch order.
    pub(crate) fn embed_patches(&self, chw: &[f32], h: usize, w: usize) -> Vec<f32> {
        let p = self.patch;
        let (ph, pw) = (h / p, w / p);
        let n = ph * pw;
        let d = self.n_embd;
        let taps = 3 * p * p;
        let scale_px = self.kind == GemmaVisionKind::G4;
        let patch_vec = |t: usize, out: &mut [f32]| {
            let (py, px) = (t / pw, t % pw);
            for c in 0..3 {
                for ky in 0..p {
                    let row = &chw[(c * h + py * p + ky) * w + px * p..][..p];
                    let o = &mut out[(c * p + ky) * p..][..p];
                    if scale_px {
                        for (dst, &v) in o.iter_mut().zip(row) {
                            *dst = 2.0 * v - 1.0;
                        }
                    } else {
                        o.copy_from_slice(row);
                    }
                }
            }
        };
        if let Some(lin) = &self.patch_lin {
            let (n1w, n1b) = &self.patch_norms[0];
            let mut x = vec![0f32; n * taps];
            x.par_chunks_mut(taps).enumerate().for_each(|(t, o)| {
                patch_vec(t, o);
                let normed = layer_norm(o, n1w, n1b, 1e-5);
                o.copy_from_slice(&normed);
            });
            let mut hid = lin.apply(&self.g, &x, n);
            let (n2w, n2b) = &self.patch_norms[1];
            let (n3w, n3b) = &self.patch_norms[2];
            hid.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
                let normed = layer_norm(row, n2w, n2b, 1e-5);
                let (py, px) = (t / pw, t % pw);
                let (tx, ty) = (&self.pos[px * d..][..d], &self.pos[(self.n_pos + py) * d..][..d]);
                let added: Vec<f32> = (0..d).map(|i| normed[i] + tx[i] + ty[i]).collect();
                row.copy_from_slice(&layer_norm(&added, n3w, n3b, 1e-5));
            });
            return hid;
        }
        let mut hid = vec![0f32; n * d];
        hid.par_chunks_mut(d).enumerate().for_each(|(t, h_t)| {
            let mut pv = vec![0f32; taps];
            patch_vec(t, &mut pv);
            for (o, v) in h_t.iter_mut().enumerate() {
                *v = dot(&self.patch_w[o * taps..(o + 1) * taps], &pv) + self.patch_b.as_ref().map_or(0.0, |b| b[o]);
            }
            let (py, px) = (t / pw, t % pw);
            if self.kind == GemmaVisionKind::G3 {
                let pe = &self.pos[t * d..][..d];
                h_t.iter_mut().zip(pe).for_each(|(a, b)| *a += b);
            } else {
                let (tx, ty) = (&self.pos[px * d..][..d], &self.pos[(self.n_pos + py) * d..][..d]);
                for i in 0..d {
                    h_t[i] += tx[i] + ty[i];
                }
            }
        });
        hid
    }

    fn norm(&self, x: &[f32], width: usize, w: Option<&[f32]>, b: Option<&[f32]>) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        let rms = self.kind != GemmaVisionKind::G3;
        out.par_chunks_mut(width).zip(x.par_chunks(width)).for_each(|(o, r)| {
            if rms {
                let ms = r.iter().map(|v| v * v).sum::<f32>() / width as f32;
                let inv = 1.0 / (ms + self.eps).sqrt();
                for i in 0..width {
                    o[i] = r[i] * inv * w.map_or(1.0, |w| w[i]);
                }
            } else {
                let zeros;
                let b = match b {
                    Some(b) => b,
                    None => {
                        zeros = vec![0f32; width];
                        &zeros
                    }
                };
                o.copy_from_slice(&layer_norm(r, w.expect("layer norm weight"), b, self.eps));
            }
        });
        out
    }

    /// The transformer blocks (none for G4Unified), without the final norm (`post_blocks`). `stop_after`: return
    /// after that many blocks (diagnostics).
    pub(crate) fn run_blocks(&self, mut hid: Vec<f32>, ph: usize, pw: usize, stop_after: Option<usize>) -> Vec<f32> {
        let n = ph * pw;
        let d = self.n_embd;
        let nh = self.n_head;
        let hd = d / nh;
        let g4 = self.kind == GemmaVisionKind::G4;
        // G4 rotary tables: per token, `hd / 4` (cos, sin) pairs for each half (column, then row).
        let q4 = hd / 4;
        let rot: Vec<(Vec<f32>, Vec<f32>)> = if g4 {
            (0..n)
                .map(|t| {
                    let (py, px) = (t / pw, t % pw);
                    let mut c = vec![0f32; 2 * q4];
                    let mut s = vec![0f32; 2 * q4];
                    for (half, pos) in [(0usize, px), (1, py)] {
                        for i in 0..q4 {
                            let th = pos as f32 * 100f32.powf(-(i as f32) / q4 as f32);
                            c[half * q4 + i] = th.cos();
                            s[half * q4 + i] = th.sin();
                        }
                    }
                    (c, s)
                })
                .collect()
        } else {
            Vec::new()
        };
        let scale = if g4 { 1.0 } else { 1.0 / (hd as f32).sqrt() };
        let per_head_rms = |x: &mut [f32], w: Option<&[f32]>| {
            x.par_chunks_mut(hd).for_each(|hv| {
                let ms = hv.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                let inv = 1.0 / (ms + self.eps).sqrt();
                for i in 0..hd {
                    hv[i] *= inv * w.map_or(1.0, |w| w[i]);
                }
            })
        };
        for (bi, b) in self.blocks.iter().enumerate() {
            if stop_after == Some(bi) {
                return hid;
            }
            let xn = self.norm(&hid, d, Some(&b.ln1_w), b.ln1_b.as_deref());
            let mut q = b.q.apply(&self.g, &xn, n);
            let mut k = b.k.apply(&self.g, &xn, n);
            let mut v = b.v.apply(&self.g, &xn, n);
            if let Some(w) = &b.q_norm {
                per_head_rms(&mut q, Some(w));
            }
            if let Some(w) = &b.k_norm {
                per_head_rms(&mut k, Some(w));
            }
            if g4 {
                for buf in [&mut q, &mut k] {
                    buf.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
                        let (c, s) = &rot[t];
                        for hv in row.chunks_mut(hd) {
                            for half in 0..2 {
                                let base = half * hd / 2;
                                for i in 0..q4 {
                                    let (x0, x1) = (hv[base + i], hv[base + i + q4]);
                                    let (cc, ss) = (c[half * q4 + i], s[half * q4 + i]);
                                    hv[base + i] = x0 * cc - x1 * ss;
                                    hv[base + i + q4] = x0 * ss + x1 * cc;
                                }
                            }
                        }
                    });
                }
                per_head_rms(&mut v, None);
            }
            let attn = attention_bidir(&q, &k, &v, n, nh, hd, scale);
            let mut o = b.o.apply(&self.g, &attn, n);
            if let Some(w) = &b.attn_post {
                o = self.norm(&o, d, Some(w), None);
            }
            hid.par_iter_mut().zip(o.par_iter()).for_each(|(a, b)| *a += b);
            let xn = self.norm(&hid, d, Some(&b.ln2_w), b.ln2_b.as_deref());
            let mut up = b.up.apply(&self.g, &xn, n);
            if let Some(gate) = &b.gate {
                let gt = gate.apply(&self.g, &xn, n);
                up.par_iter_mut().zip(gt.par_iter()).for_each(|(u, g)| *u *= gelu_tanh(*g));
            } else {
                up.par_iter_mut().for_each(|u| *u = gelu_tanh(*u));
            }
            let mut dn = b.down.apply(&self.g, &up, n);
            if let Some(w) = &b.ffn_post {
                dn = self.norm(&dn, d, Some(w), None);
            }
            hid.par_iter_mut().zip(dn.par_iter()).for_each(|(a, b)| *a += b);
        }
        hid
    }

    /// The norm after the last block (Gemma 3 `post_ln`; Gemma 4 has none).
    pub(crate) fn post_blocks(&self, hid: Vec<f32>) -> Vec<f32> {
        match &self.post_ln {
            Some((w, b)) => self.norm(&hid, self.n_embd, Some(w), Some(b)),
            None => hid,
        }
    }

    /// Pooling and projection of the encoder output.
    pub(crate) fn finish(&self, hid: Vec<f32>, ph: usize, pw: usize) -> VisionEmbeds {
        let d = self.n_embd;
        let k = self.pool;
        let (oh, ow) = (ph / k, pw / k);
        let mut pooled = if k == 1 {
            hid
        } else {
            let mut out = vec![0f32; oh * ow * d];
            out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
                let (oy, ox) = (t / ow, t % ow);
                for dy in 0..k {
                    for dx in 0..k {
                        let src = &hid[((oy * k + dy) * pw + ox * k + dx) * d..][..d];
                        o.iter_mut().zip(src).for_each(|(a, b)| *a += b);
                    }
                }
                let inv = 1.0 / (k * k) as f32;
                o.iter_mut().for_each(|v| *v *= inv);
            });
            out
        };
        if self.kind == GemmaVisionKind::G4 {
            let s = (d as f32).sqrt();
            pooled.par_iter_mut().for_each(|v| *v *= s);
        }
        if let (Some(b), Some(sc)) = (&self.std_bias, &self.std_scale) {
            pooled.par_chunks_mut(d).for_each(|r| {
                for i in 0..d {
                    r[i] = (r[i] - b[i]) * sc[i];
                }
            });
        }
        // RMS norm (G3: times soft_emb_norm) before the projection.
        let n = oh * ow;
        let w = self.soft_emb_norm.as_deref();
        pooled.par_chunks_mut(d).for_each(|r| {
            let ms = r.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + self.eps).sqrt();
            for i in 0..d {
                r[i] *= inv * w.map_or(1.0, |w| w[i]);
            }
        });
        let out = self.proj.apply(&self.g, &pooled, n);
        let m = self.n_out();
        VisionEmbeds::new((oh, ow), out.chunks(m).map(|c| c.to_vec()).collect(), Vec::new())
    }
}

/// Full bidirectional attention: `q`, `k`, `v` are `[n][n_head * hd]`, the result has the same layout.
pub(crate) fn attention_bidir(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, hd: usize, scale: f32) -> Vec<f32> {
    let d = n_head * hd;
    let mut out = vec![0f32; n * d];
    out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
        let mut sc = vec![0f32; n];
        for head in 0..n_head {
            let qh = &q[t * d + head * hd..][..hd];
            let mut mx = f32::NEG_INFINITY;
            for (s, sv) in sc.iter_mut().enumerate() {
                *sv = dot(qh, &k[s * d + head * hd..][..hd]) * scale;
                mx = mx.max(*sv);
            }
            let mut den = 0f32;
            for x in sc.iter_mut() {
                *x = (*x - mx).exp();
                den += *x;
            }
            let oh = &mut o[head * hd..(head + 1) * hd];
            for (s, &p) in sc.iter().enumerate() {
                let wgt = p / den;
                let vh = &v[s * d + head * hd..][..hd];
                for i in 0..hd {
                    oh[i] += wgt * vh[i];
                }
            }
        }
    });
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resize_vert_accum_avx2(acc: &mut [i32], srow: &[u8], wv: i32) {
    use std::arch::x86_64::*;
    let n = acc.len().min(srow.len());
    let vw = _mm256_set1_epi32(wv);
    let mut i = 0usize;
    let ap = acc.as_mut_ptr();
    let sp = srow.as_ptr();
    while i + 16 <= n {
        let s0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(i) as *const __m128i));
        let s1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(i + 8) as *const __m128i));
        let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let a1 = _mm256_loadu_si256(ap.add(i + 8) as *const __m256i);
        _mm256_storeu_si256(ap.add(i) as *mut __m256i, _mm256_add_epi32(a0, _mm256_mullo_epi32(s0, vw)));
        _mm256_storeu_si256(ap.add(i + 8) as *mut __m256i, _mm256_add_epi32(a1, _mm256_mullo_epi32(s1, vw)));
        i += 16;
    }
    while i + 8 <= n {
        let s0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(i) as *const __m128i));
        let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        _mm256_storeu_si256(ap.add(i) as *mut __m256i, _mm256_add_epi32(a0, _mm256_mullo_epi32(s0, vw)));
        i += 8;
    }
    while i < n {
        *ap.add(i) += *sp.add(i) as i32 * wv;
        i += 1;
    }
}

/// Pillow resampling filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resample {
    Bilinear,
    /// a = -0.5.
    Bicubic,
    /// sinc(x) sinc(x / 3), support 3.
    Lanczos,
}

/// Pillow-compatible separable resampling of interleaved RGB bytes (llama.cpp `img_tool::resize_pillow`):
/// fixed-point weights with 22 fractional bits, bilinear (support 1) or bicubic (a = -0.5, support 2).
pub fn resize_pillow(src: &[u8], w: usize, h: usize, tw: usize, th: usize, bicubic: bool) -> Vec<u8> {
    resize_pillow_with(src, w, h, tw, th, if bicubic { Resample::Bicubic } else { Resample::Bilinear })
}

/// `resize_pillow` with any of the Pillow filters.
pub fn resize_pillow_with(src: &[u8], w: usize, h: usize, tw: usize, th: usize, filt: Resample) -> Vec<u8> {
    const PREC: u32 = 22;
    let support_base = match filt {
        Resample::Bilinear => 1.0,
        Resample::Bicubic => 2.0,
        Resample::Lanczos => 3.0,
    };
    let filter = |x: f64| -> f64 {
        if filt == Resample::Lanczos {
            if !(-3.0..3.0).contains(&x) {
                return 0.0;
            }
            let sinc = |v: f64| {
                if v == 0.0 {
                    1.0
                } else {
                    let pv = v * std::f64::consts::PI;
                    pv.sin() / pv
                }
            };
            return sinc(x) * sinc(x / 3.0);
        }
        let x = x.abs();
        if filt == Resample::Bilinear {
            return if x < 1.0 { 1.0 - x } else { 0.0 };
        }
        let a = -0.5;
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    // (bounds: (first input index, count), weights: [out][ksize])
    let weights = |in_size: usize, out_size: usize| -> (Vec<(usize, usize)>, Vec<i32>, usize) {
        let scale = in_size as f64 / out_size as f64;
        let fscale = scale.max(1.0);
        let support = support_base * fscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(out_size);
        let mut kk = vec![0i32; out_size * ksize];
        let mut pre = vec![0f64; ksize];
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            let ss = 1.0 / fscale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let cnt = xmax.saturating_sub(xmin);
            let mut ww = 0.0;
            for x in 0..cnt {
                let wv = filter((x as f64 + xmin as f64 - center + 0.5) * ss);
                pre[x] = wv;
                ww += wv;
            }
            for (x, p) in pre.iter().enumerate().take(cnt) {
                let v = if ww != 0.0 { p / ww } else { *p };
                let fx = v * (1u64 << PREC) as f64 + if v < 0.0 { -0.5 } else { 0.5 };
                kk[xx * ksize + x] = fx as i32;
            }
            bounds.push((xmin, cnt));
        }
        (bounds, kk, ksize)
    };
    let clip8 = |v: i32| -> u8 { (v >> PREC).clamp(0, 255) as u8 };
    if tw == w && th == h {
        return src.to_vec();
    }
    let horiz_buf: Vec<u8>;
    let (cur, cw): (&[u8], usize) = if tw != w {
        let (b, k, ks) = weights(w, tw);
        let mut out = vec![0u8; tw * h * 3];
        out.par_chunks_mut(tw * 3).enumerate().for_each(|(y, row)| {
            let srow = &src[y * w * 3..(y + 1) * w * 3];
            for (xx, dst_px) in row.chunks_exact_mut(3).enumerate() {
                let (xmin, cnt) = b[xx];
                let mut r = 1i32 << (PREC - 1);
                let mut g = 1i32 << (PREC - 1);
                let mut bl = 1i32 << (PREC - 1);
                let wslice = &k[xx * ks..xx * ks + cnt];
                let sslice = &srow[xmin * 3..(xmin + cnt) * 3];
                for (&wv, px) in wslice.iter().zip(sslice.chunks_exact(3)) {
                    r += px[0] as i32 * wv;
                    g += px[1] as i32 * wv;
                    bl += px[2] as i32 * wv;
                }
                dst_px[0] = clip8(r);
                dst_px[1] = clip8(g);
                dst_px[2] = clip8(bl);
            }
        });
        horiz_buf = out;
        (&horiz_buf, tw)
    } else {
        (src, w)
    };
    if th != h {
        let (b, k, ks) = weights(h, th);
        let re = cw * 3;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        let mut out = vec![0u8; th * re];
        out.par_chunks_mut(re).enumerate().for_each_init(
            || vec![0i32; re],
            |acc, (yy, row)| {
                let (ymin, cnt) = b[yy];
                acc.fill(1i32 << (PREC - 1));
                for y in 0..cnt {
                    let wv = k[yy * ks + y];
                    let srow = &cur[(ymin + y) * re..][..re];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: feature-detected avx2.
                        unsafe { resize_vert_accum_avx2(acc, srow, wv) };
                        continue;
                    }
                    let _ = use_avx2;
                    for i in 0..re {
                        acc[i] += srow[i] as i32 * wv;
                    }
                }
                for (dst, &v) in row.iter_mut().zip(acc.iter()) {
                    *dst = clip8(v);
                }
            },
        );
        out
    } else {
        cur.to_vec()
    }
}

/// `rgb` (w x h) scaled by `min(side / w, side / h)` (sides rounded up, bilinear) and centred on a black `side` x
/// `side` canvas (offsets rounded down), llama.cpp's `img_tool::resize` with `PAD_CEIL` and a black pad colour.
fn pad_to_square(rgb: &[u8], w: usize, h: usize, side: usize) -> Vec<u8> {
    let scale = (side as f32 / w as f32).min(side as f32 / h as f32);
    let nw = ((w as f32 * scale).ceil() as usize).clamp(1, side);
    let nh = ((h as f32 * scale).ceil() as usize).clamp(1, side);
    let inner = if (nw, nh) == (w, h) {
        rgb.to_vec()
    } else {
        resize_pillow(rgb, w, h, nw, nh, false)
    };
    let (ox, oy) = ((side - nw) / 2, (side - nh) / 2);
    let mut out = vec![0u8; side * side * 3];
    for y in 0..nh {
        let dst = ((oy + y) * side + ox) * 3;
        out[dst..dst + nw * 3].copy_from_slice(&inner[y * nw * 3..(y + 1) * nw * 3]);
    }
    out
}

/// Preprocessing of llama.cpp / transformers for the Gemma projectors. Gemma 4: the size keeps the aspect ratio,
/// rounded to multiples of `align` (48) within [70, `max_tokens`] output tokens (capped by `max_image_tokens`),
/// bicubic resize, pixels in [0, 1]. Gemma 3: scaled to fit the `image_size` square keeping the aspect ratio (sides
/// rounded up) and centred on a black canvas, as llama.cpp does (`PAD_CEIL`; the transformers processor stretches
/// instead), bilinear, `(x - 0.5) / 0.5`. Returns planar `[3][h'][w']` floats and `(h', w')`.
pub fn preprocess_gemma(
    enc: &GemmaVisionEncoder,
    rgb: &[u8],
    w: usize,
    h: usize,
    max_tokens: usize,
) -> Result<(Vec<f32>, usize, usize), EngineError> {
    if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err(EngineError::Unsupported("empty or malformed image".into()));
    }
    // The resize's horizontal pass holds target_width x source_height x 3 bytes (and a filter table of
    // target x kernel size): bound the source so one request cannot ask for gigabytes.
    if w.max(h) > 32768 || w as u64 * h as u64 > (256 << 20) {
        return Err(EngineError::Unsupported(format!("image of {w}x{h} pixels is too large")));
    }
    let (w2, h2, bicubic, centered) = if enc.kind == GemmaVisionKind::G3 {
        (enc.image_size, enc.image_size, false, true)
    } else {
        let a = enc.align();
        let area = (a * a) as f32;
        let max_tok = max_tokens.min(enc.max_image_tokens()).max(70);
        let (min_px, max_px) = (70.0 * area, max_tok as f32 * area);
        let round_f = |x: f32| ((x / a as f32).round() as usize * a).max(a);
        let ceil_f = |x: f32| (((x / a as f32).ceil() as usize) * a).max(a);
        let floor_f = |x: f32| (((x / a as f32).floor() as usize) * a).max(a);
        let (mut w2, mut h2) = (round_f(w as f32), round_f(h as f32));
        if (h2 * w2) as f32 > max_px {
            let beta = ((h * w) as f32 / max_px).sqrt();
            h2 = floor_f(h as f32 / beta);
            w2 = floor_f(w as f32 / beta);
        } else if ((h2 * w2) as f32) < min_px {
            let beta = (min_px / (h * w) as f32).sqrt();
            h2 = ceil_f(h as f32 * beta);
            w2 = ceil_f(w as f32 * beta);
        }
        // Very thin images: the floor of one aligned block on the short side can push the long side past the cap.
        while (h2 * w2) as f32 > max_px {
            if h2 >= w2 {
                h2 -= a;
            } else {
                w2 -= a;
            }
        }
        // The position tables bound each side.
        let lim = enc.n_pos * enc.patch / a * a;
        if lim == 0 {
            return Err(EngineError::Unsupported(
                "gemma vision: the position table is smaller than one pooled patch".into(),
            ));
        }
        (w2.min(lim), h2.min(lim), true, false)
    };
    let resized = if (w2, h2) == (w, h) {
        rgb.to_vec()
    } else if enc.kind == GemmaVisionKind::G3 {
        pad_to_square(rgb, w, h, w2)
    } else {
        resize_pillow(rgb, w, h, w2, h2, bicubic)
    };
    let mut chw = vec![0f32; 3 * h2 * w2];
    for y in 0..h2 {
        for x in 0..w2 {
            for c in 0..3 {
                let v = resized[(y * w2 + x) * 3 + c] as f32 / 255.0;
                chw[(c * h2 + y) * w2 + x] = if centered { (v - 0.5) / 0.5 } else { v };
            }
        }
    }
    Ok((chw, h2, w2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(n: usize, f: &dyn Fn(usize, usize, usize) -> f32) -> Vec<f32> {
        let mut v = vec![0f32; 3 * n * n];
        for c in 0..3 {
            for y in 0..n {
                for x in 0..n {
                    v[(c * n + y) * n + x] = f(c, x, y);
                }
            }
        }
        v
    }

    fn total(e: &VisionEmbeds) -> f64 {
        e.main.iter().flatten().map(|&x| x as f64).sum()
    }

    /// Gemma 3 keeps the aspect ratio: a wide image is centred between black bars, a square one is just resized.
    #[test]
    fn gemma3_pads_instead_of_stretching() {
        // 40 x 20 white: scale 896/40 for a side of 896 -> 896 x 448, bars of 224 rows above and below.
        let wide = vec![255u8; 40 * 20 * 3];
        let out = pad_to_square(&wide, 40, 20, 896);
        let px = |x: usize, y: usize| out[(y * 896 + x) * 3];
        assert_eq!(
            (px(0, 0), px(450, 223), px(0, 224), px(895, 671), px(450, 672), px(0, 895)),
            (0, 0, 255, 255, 0, 0)
        );
        // Odd leftovers: 7 x 3 into 10: scale 10/7, 10 x ceil(4.29) = 5 rows; (10 - 5) / 2 = 2 rows of bar above.
        let small = vec![200u8; 7 * 3 * 3];
        let out = pad_to_square(&small, 7, 3, 10);
        let rows: Vec<u8> = (0..10).map(|y| out[(y * 10 + 5) * 3]).collect();
        assert_eq!(rows.iter().filter(|&&v| v == 0).count(), 5, "{rows:?}");
        assert_eq!((rows[1], rows[2], rows[6], rows[7]), (0, 200, 200, 0), "{rows:?}");
        // A square image of the target size passes through unchanged.
        let sq = (0..16 * 16 * 3).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        assert_eq!(pad_to_square(&sq, 16, 16, 16), sq);
    }

    #[test]
    fn ffn_matrices_with_swapped_names_are_put_in_order() {
        let lin = |k: usize, m: usize| Lin {
            w: LinW::Dense { w: vec![0.0; k * m], k, m },
            b: None,
            clamp: None,
        };
        let dims = |(up, down): (Lin, Lin)| (up.dims(), down.dims());
        assert_eq!(dims(ffn_in_order(lin(3, 5), lin(5, 3), 3)), ((3, 5), (5, 3)));
        assert_eq!(dims(ffn_in_order(lin(5, 3), lin(3, 5), 3)), ((3, 5), (5, 3)));
        // Matrices that fit neither way stay as they are, for the shape check to refuse.
        assert_eq!(dims(ffn_in_order(lin(5, 3), lin(3, 4), 3)), ((5, 3), (3, 4)));
    }

    /// Every real projector passes the load-time shape checks (skips without the files), and a mismatched layer is
    /// refused by name.
    #[test]
    fn projectors_pass_shape_validation_and_mismatches_are_refused() {
        let l = Lin {
            w: LinW::Dense {
                w: vec![0.0; 6],
                k: 3,
                m: 2,
            },
            b: Some(vec![0.0; 2]),
            clamp: None,
        };
        assert_eq!(l.check("x", 3, None).unwrap(), 2);
        assert_eq!(l.check("x", 3, Some(2)).unwrap(), 2);
        assert!(l.check("x", 4, None).unwrap_err().to_string().contains("expected 4x?"));
        assert!(l.check("x", 3, Some(5)).is_err());
        let bad_bias = Lin {
            b: Some(vec![0.0; 3]),
            ..l
        };
        assert!(bad_bias.check("x", 3, Some(2)).is_err());

        let home = std::env::var("HOME").unwrap_or_default();
        let dir = std::path::PathBuf::from(home).join("models/gemma-mmproj");
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut seen = 0;
        for e in rd.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "gguf")) {
            let g = Arc::new(GgufFile::open(e.path()).unwrap());
            if GemmaVisionEncoder::kind_of(&g).is_some() {
                GemmaVisionEncoder::load(e.path()).unwrap_or_else(|er| panic!("{}: {er}", e.path().display()));
                seen += 1;
            }
            if crate::audio::gemma::GemmaAudioEncoder::kind_of(&g).is_some() {
                crate::audio::gemma::GemmaAudioEncoder::from_gguf(Arc::clone(&g))
                    .unwrap_or_else(|er| panic!("{}: {er}", e.path().display()));
                seen += 1;
            }
        }
        eprintln!("validated {seen} projector encoders");
    }

    /// Gemma 4 sizes keep the aspect ratio within [70, cap] tokens of 48x48 pixels; the Pillow resize keeps a
    /// flat colour flat. Uses the 12B projector only for its geometry (skips without it).
    #[test]
    fn gemma4_preprocess_bounds() {
        let home = std::env::var("HOME").unwrap_or_default();
        let p = std::path::PathBuf::from(home).join("models/gemma-mmproj/mmproj-gemma-4-12b-F16.gguf");
        if !p.exists() {
            return;
        }
        let enc = GemmaVisionEncoder::load(&p).unwrap();
        assert_eq!(enc.align(), 48);
        assert_eq!(enc.max_image_tokens(), 256, "the 12B decoder takes images bidirectionally");
        for (w, h) in [(224usize, 192usize), (4000, 3000), (1, 3000), (5000, 7)] {
            let rgb = vec![77u8; w * h * 3];
            let (chw, h2, w2) = preprocess_gemma(&enc, &rgb, w, h, 1120).unwrap();
            let tokens = (h2 / 48) * (w2 / 48);
            assert!(h2 % 48 == 0 && w2 % 48 == 0 && (70..=256).contains(&tokens), "{w}x{h} -> {w2}x{h2}");
            assert!(chw.iter().all(|&v| (v - 77.0 / 255.0).abs() < 1e-6), "{w}x{h}: flat colour changed");
        }
        assert_eq!(resize_pillow(&[10, 20, 30], 1, 1, 3, 2, true), [10, 20, 30].repeat(6));
    }

    /// Synthetic test picture: a red disc or a blue square on a light background.
    pub(crate) fn shape_image(red: bool) -> (Vec<u8>, usize, usize) {
        let (w, h) = (224usize, 192usize);
        let mut rgb = vec![240u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as i32 - 100, y as i32 - 90);
                let inside = if red {
                    dx * dx + dy * dy < 60 * 60
                } else {
                    (60..160).contains(&x) && (40..140).contains(&y)
                };
                if inside {
                    let c: [u8; 3] = if red { [220, 30, 30] } else { [20, 60, 200] };
                    rgb[(y * w + x) * 3..][..3].copy_from_slice(&c);
                }
            }
        }
        (rgb, w, h)
    }

    /// Greedy answers about the two test pictures name their colours (Gemma models next to their mmproj).
    /// OCAK_GEMMA_VL=<model.gguf>,<mmproj.gguf> picks the pair; OCAK_GEMMA_BACKEND=hip|vulkan|cpu.
    #[test]
    #[ignore = "needs a Gemma model with its mmproj (OCAK_GEMMA_VL) and a GPU"]
    fn gemma_describes_test_pictures() {
        use crate::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
        let Ok(pair) = std::env::var("OCAK_GEMMA_VL") else { return };
        let (model, mmproj) = pair.split_once(',').expect("model,mmproj");
        let backend = match std::env::var("OCAK_GEMMA_BACKEND").as_deref() {
            Ok("hip") => BackendKind::Hip,
            Ok("cpu") => BackendKind::CpuAvx2,
            _ => BackendKind::Vulkan,
        };
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let enc = crate::vision::VisionEncoder::load(mmproj, true).unwrap();
        let ctx: usize = std::env::var("OCAK_GEMMA_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let mut eng = NativeEngine::load(
            model,
            EngineOptions {
                backend,
                max_ctx: ctx,
                kv_pages: ctx / 8,
            },
        )
        .unwrap();
        let arch = format!("{} on {}", eng.cfg.arch, eng.backend_name());
        let (open, close) = match eng.cfg.arch.as_str() {
            "gemma4" => ("<|turn>user\n<|image><|image|><image|>", "<turn|>\n<|turn>model\n"),
            _ => (
                "<start_of_turn>user\n<start_of_image><unused0><end_of_image>",
                "<end_of_turn>\n<start_of_turn>model\n",
            ),
        };
        let mut answers = Vec::new();
        for red in [true, false] {
            let (rgb, w, h) = shape_image(red);
            let (chw, ph, pw) = enc.preprocess(&rgb, w, h, 280).unwrap();
            let t0 = std::time::Instant::now();
            let img = std::sync::Arc::new(enc.encode(&chw, ph, pw).unwrap());
            let enc_s = t0.elapsed().as_secs_f64();
            let req = GenRequest {
                prompt: format!("{open}What shape and colour is in this picture? Answer in one short sentence.{close}").into(),
                parse_special: true,
                max_tokens: 24,
                sampler: SamplerParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                stop: Vec::new(),
                json_mode: false,
                json_schema: None,
                forced_call: None,
                logprobs: None,
                thinking: None,
                images: vec![img.clone()],
                hiddens: None,
                call_tokens: None,
            };
            let t1 = std::time::Instant::now();
            let res = eng.generate(&req, |_, _| true).unwrap();
            let text = res.text;
            eprintln!(
                "{arch} {pw}x{ph} -> {} image tokens, prompt {} tokens, encode {enc_s:.2} s, generate {:.2} s: {text:?}",
                img.main.len(),
                res.timings.prompt_n,
                t1.elapsed().as_secs_f64()
            );
            // The continuous-batching slot path (the server's) must give the same greedy text.
            if eng.supports_multi_slot() {
                eng.clear_kv();
                let mut slots = vec![eng.open_slot(req.clone()).unwrap()];
                while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
                let slot_text = eng.close_slot(slots.pop().unwrap()).text;
                eprintln!("{arch} slot path: {slot_text:?}");
                assert_eq!(text, slot_text, "{arch}: slot path differs");
            }
            answers.push(text.to_lowercase());
        }
        assert!(answers[0].contains("red") && answers[1].contains("blue"), "{answers:?}");
    }

    /// Diagnostic: prints embedding checksums for synthetic images, to compare with
    /// `llama-mtmd-debug -p encode --image <gray|cb> -n <edge>` (OCAK_MMPROJ, OCAK_EDGE).
    #[test]
    #[ignore = "needs a local Gemma mmproj (OCAK_MMPROJ)"]
    fn print_checksums() {
        let Ok(path) = std::env::var("OCAK_MMPROJ") else { return };
        let enc = GemmaVisionEncoder::load(&path).unwrap();
        let n: usize = std::env::var("OCAK_EDGE").ok().and_then(|v| v.parse().ok()).unwrap_or(96);
        for (name, img) in [
            ("gray", square(n, &|_, _, _| 0.5)),
            ("cb", square(n, &|_, x, y| if (x + y) % 2 == 1 { 0.0 } else { 1.0 })),
        ] {
            let t0 = std::time::Instant::now();
            let e = enc.encode(&img, n, n).unwrap();
            eprintln!(
                "{name} {n}px: grid {:?}, {} tokens x {}, sum {:.6}, first {:?} ({:.2} s)",
                e.grid,
                e.main.len(),
                e.main[0].len(),
                total(&e),
                &e.main[0][..4],
                t0.elapsed().as_secs_f64()
            );
        }
    }
}
