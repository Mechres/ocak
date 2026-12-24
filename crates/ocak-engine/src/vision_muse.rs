//! Meta Muse Glimmer vision encoder (`clip` mmproj, projector types `muse-glimmer` and `muse-glimmer-1.5`), CPU
//! reference version of llama.cpp `tools/mtmd/models/muse-glimmer.cpp`:
//!
//! - 14x14 patches (pixels `(x - 0.5) / 0.5`, no bias). A still image is both frames of the temporal Conv3d, so the
//!   two kernel slices (`v.patch_embd.weight`, `.weight.1`) are summed; files without the second slice already hold
//!   the folded kernel.
//! - A learned 32x32 position table, bilinearly resized (half-pixel centres, edge clamp) to the patch grid; the 1.0
//!   projector resizes it with width and height swapped.
//! - `pre_ln`, then 50 LayerNorm blocks: separate Q / K / V / O with biases, 2D RoPE (base 10000, adjacent pairs; the
//!   first half of each head rotates with the 1-based patch column, the second half with the row), and an erf-GELU
//!   MLP. Every fourth block and the last attend over the whole image; the others only within 32x32-patch windows
//!   of the patch grid. Then `post_ln`.
//! - A 2x2 pixel shuffle (channel-major: feature `c * 4 + ry * 2 + rx`), and the adapter
//!   `mm.0` -> GELU -> `mm.1` -> GELU -> `mm.2` into the decoder width.
//!
//! Image tokens are causal in the decoder and take plain sequential positions.

use crate::asr::{gelu_erf, layer_norm};
use crate::exec::EngineError;
use crate::vision::{dot, VisionEmbeds};
use crate::vision_gemma::{req_f32, Lin};
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

pub(crate) struct Block {
    pub(crate) ln1: (Vec<f32>, Vec<f32>),
    pub(crate) q: Lin,
    pub(crate) k: Lin,
    pub(crate) v: Lin,
    pub(crate) o: Lin,
    pub(crate) ln2: (Vec<f32>, Vec<f32>),
    pub(crate) up: Lin,
    pub(crate) down: Lin,
}

pub struct MuseVisionEncoder {
    pub(crate) g: Arc<GgufFile>,
    /// Projector `muse-glimmer` (1.0): the position table is resized with width and height swapped.
    pub(crate) legacy: bool,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) eps: f32,
    pub(crate) patch: usize,
    pub(crate) merge: usize,
    /// `[n_embd][3 * patch * patch]`, both temporal slices summed.
    pub(crate) patch_w: Vec<f32>,
    /// `[side * side][n_embd]`, row = y * side + x.
    pub(crate) pos: Vec<f32>,
    pub(crate) pos_side: usize,
    pub(crate) pre_ln: (Vec<f32>, Vec<f32>),
    pub(crate) post_ln: (Vec<f32>, Vec<f32>),
    pub(crate) blocks: Vec<Block>,
    pub(crate) mm: [Lin; 3],
}

const ROPE_BASE: f32 = 10000.0;
/// Every `SPARSE_FACTOR`-th block (and the last) attends globally.
const SPARSE_FACTOR: usize = 4;
/// Most patches one image may have (llama.cpp's model limit: 4096 merged tokens).
const MAX_MERGED_TOKENS: usize = 4096;

fn lnorm(g: &GgufFile, base: &str) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    Ok((req_f32(g, &format!("{base}.weight"))?, req_f32(g, &format!("{base}.bias"))?))
}

impl MuseVisionEncoder {
    /// True for a Muse Glimmer vision projector.
    pub fn is_muse(g: &GgufFile) -> bool {
        matches!(
            g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")),
            Some("muse-glimmer" | "muse-glimmer-1.5")
        )
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if !Self::is_muse(&g) {
            return Err(EngineError::Unsupported("mmproj is not a Muse Glimmer vision projector".into()));
        }
        let legacy = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")) == Some("muse-glimmer");
        let n_embd = g.get_u64("clip.vision.embedding_length").unwrap_or(0) as usize;
        let n_head = g.get_u64("clip.vision.attention.head_count").unwrap_or(0) as usize;
        let n_layer = g.get_u64("clip.vision.block_count").unwrap_or(0) as usize;
        let patch = g.get_u64("clip.vision.patch_size").unwrap_or(14) as usize;
        let merge = g.get_u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let eps = g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let bad = |m: String| EngineError::Unsupported(format!("muse vision: {m}"));
        if n_embd == 0
            || n_head == 0
            || !n_embd.is_multiple_of(n_head)
            || !(n_embd / n_head).is_multiple_of(4)
            || n_layer == 0
            || patch == 0
            || merge == 0
        {
            return Err(bad(format!(
                "unsupported geometry (width {n_embd}, {n_head} heads, {n_layer} blocks)"
            )));
        }
        let taps = 3 * patch * patch;
        let mut patch_w = req_f32(&g, "v.patch_embd.weight")?;
        if let Some(t1) = g.tensor("v.patch_embd.weight.1") {
            let w1 = g.try_tensor_to_f32(t1).map_err(|e| EngineError::Gguf(e.to_string()))?;
            if w1.len() != patch_w.len() {
                return Err(bad("patch kernel slices differ in size".into()));
            }
            patch_w.iter_mut().zip(&w1).for_each(|(a, b)| *a += b);
        }
        if patch_w.len() != n_embd * taps {
            return Err(bad(format!(
                "patch kernel has {} values, expected {}",
                patch_w.len(),
                n_embd * taps
            )));
        }
        let pos = req_f32(&g, "v.position_embd.weight")?;
        let pos_side = ((pos.len() / n_embd) as f64).sqrt() as usize;
        if pos_side == 0 || pos_side * pos_side * n_embd != pos.len() {
            return Err(bad("position table is not square".into()));
        }
        let pre_ln = lnorm(&g, "v.pre_ln")?;
        let post_ln = lnorm(&g, "v.post_ln")?;
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = format!("v.blk.{il}");
            let b = Block {
                ln1: lnorm(&g, &format!("{p}.ln1"))?,
                q: Lin::load(&g, &format!("{p}.attn_q"), false)?,
                k: Lin::load(&g, &format!("{p}.attn_k"), false)?,
                v: Lin::load(&g, &format!("{p}.attn_v"), false)?,
                o: Lin::load(&g, &format!("{p}.attn_out"), false)?,
                ln2: lnorm(&g, &format!("{p}.ln2"))?,
                up: Lin::load(&g, &format!("{p}.ffn_up"), false)?,
                down: Lin::load(&g, &format!("{p}.ffn_down"), false)?,
            };
            for l in [&b.q, &b.k, &b.v, &b.o] {
                l.check("attention", n_embd, Some(n_embd))?;
            }
            let ff = b.up.check("ffn_up", n_embd, None)?;
            b.down.check("ffn_down", ff, Some(n_embd))?;
            for (w, bb) in [&b.ln1, &b.ln2] {
                if w.len() != n_embd || bb.len() != n_embd {
                    return Err(bad(format!("block {il} norm width")));
                }
            }
            blocks.push(b);
        }
        let mm = [
            Lin::load(&g, "mm.0", false)?,
            Lin::load(&g, "mm.1", false)?,
            Lin::load(&g, "mm.2", false)?,
        ];
        let h0 = mm[0].check("mm.0", n_embd * merge * merge, None)?;
        let h1 = mm[1].check("mm.1", h0, None)?;
        mm[2].check("mm.2", h1, None)?;
        Ok(Self {
            g,
            legacy,
            n_embd,
            n_head,
            eps,
            patch,
            merge,
            patch_w,
            pos,
            pos_side,
            pre_ln,
            post_ln,
            blocks,
            mm,
        })
    }

    /// Decoder width of the produced embeddings.
    pub fn n_out(&self) -> usize {
        self.mm[2].out_width()
    }

    /// Pixel alignment of the input image sides (patch x merge).
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    /// Learned positions resized to a `gw` x `gh` patch grid, `[gh * gw][n_embd]` in raster order
    /// (`ggml_interpolate` bilinear: half-pixel centres, clamped at the edges).
    fn resized_pos(&self, gh: usize, gw: usize) -> Vec<f32> {
        let d = self.n_embd;
        let s = self.pos_side;
        // The 1.0 projector resizes to (width gh, height gw) and reads the result back in raster order.
        let (ow, oh) = if self.legacy { (gh, gw) } else { (gw, gh) };
        let (sf0, sf1) = (ow as f32 / s as f32, oh as f32 / s as f32);
        let axis = |i: usize, sf: f32| -> (usize, usize, f32) {
            let x = (i as f32 + 0.5) / sf - 0.5;
            let x0 = x.floor() as i64;
            let a = x0.clamp(0, s as i64 - 1) as usize;
            let b = (x0 + 1).clamp(0, s as i64 - 1) as usize;
            (a, b, (x - a as f32).clamp(0.0, 1.0))
        };
        let mut out = vec![0f32; gh * gw * d];
        out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
            let (xx, yy) = (t % ow, t / ow);
            let (x0, x1, dx) = axis(xx, sf0);
            let (y0, y1, dy) = axis(yy, sf1);
            let row = |x: usize, y: usize| &self.pos[(y * s + x) * d..][..d];
            let (a, b, c, e) = (row(x0, y0), row(x1, y0), row(x0, y1), row(x1, y1));
            for i in 0..d {
                o[i] = a[i] * (1.0 - dx) * (1.0 - dy) + b[i] * dx * (1.0 - dy) + c[i] * (1.0 - dx) * dy + e[i] * dx * dy;
            }
        });
        out
    }

    /// The patch grid `(rows, cols)` of a `w` x `h` input, or an error for sizes the encoder does not take.
    pub(crate) fn grid(&self, chw: &[f32], h: usize, w: usize) -> Result<(usize, usize), EngineError> {
        let a = self.align();
        if h == 0 || w == 0 || !h.is_multiple_of(a) || !w.is_multiple_of(a) || chw.len() != 3 * h * w {
            return Err(EngineError::Unsupported(format!("image {w}x{h}: sides must be multiples of {a}")));
        }
        let (gh, gw) = (h / self.patch, w / self.patch);
        if gh * gw / (self.merge * self.merge) > MAX_MERGED_TOKENS {
            return Err(EngineError::Unsupported(format!(
                "image {w}x{h} is too large for the vision encoder"
            )));
        }
        Ok((gh, gw))
    }

    /// Patch embeddings plus positions, `[gh * gw][n_embd]` in raster order (before `pre_ln`).
    pub(crate) fn embed(&self, chw: &[f32], h: usize, w: usize, gh: usize, gw: usize) -> Vec<f32> {
        let p = self.patch;
        let d = self.n_embd;
        let taps = 3 * p * p;
        let pos = self.resized_pos(gh, gw);
        let mut hid = vec![0f32; gh * gw * d];
        hid.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
            let (py, px) = (t / gw, t % gw);
            let mut pv = vec![0f32; taps];
            for c in 0..3 {
                for ky in 0..p {
                    pv[(c * p + ky) * p..][..p].copy_from_slice(&chw[(c * h + py * p + ky) * w + px * p..][..p]);
                }
            }
            let pe = &pos[t * d..][..d];
            for (i, v) in o.iter_mut().enumerate() {
                *v = dot(&self.patch_w[i * taps..(i + 1) * taps], &pv) + pe[i];
            }
        });
        hid
    }

    /// The attention windows of the sparse blocks (`pos_side` x `pos_side` patches), each a list of raster indices.
    pub(crate) fn windows(&self, gh: usize, gw: usize) -> Vec<Vec<usize>> {
        let win = self.pos_side;
        let nwin_w = gw.div_ceil(win);
        let mut windows: Vec<Vec<usize>> = vec![Vec::new(); gh.div_ceil(win) * nwin_w];
        for t in 0..gh * gw {
            windows[(t / gw / win) * nwin_w + (t % gw) / win].push(t);
        }
        windows.retain(|w| !w.is_empty());
        windows
    }

    /// Whether block `il` attends over the whole image (every `SPARSE_FACTOR`-th block and the last).
    pub(crate) fn is_global(&self, il: usize) -> bool {
        il + 1 == self.blocks.len() || (il + 1).is_multiple_of(SPARSE_FACTOR)
    }

    /// 2x2 pixel shuffle of the encoder output (raster order), channel-major: `[n_out][n_embd * 4]`.
    pub(crate) fn shuffle(&self, hid: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let d = self.n_embd;
        let m = self.merge;
        let ow = gw / m;
        let wide = d * m * m;
        let mut x = vec![0f32; (gh / m) * ow * wide];
        x.par_chunks_mut(wide).enumerate().for_each(|(o, row)| {
            let (oy, ox) = (o / ow, o % ow);
            for ry in 0..m {
                for rx in 0..m {
                    let s = ry * m + rx;
                    let src = &hid[((oy * m + ry) * gw + ox * m + rx) * d..][..d];
                    for (c, &v) in src.iter().enumerate() {
                        row[c * m * m + s] = v;
                    }
                }
            }
        });
        x
    }

    /// Planar `[3][h][w]` input normalised to `(x - 0.5) / 0.5`; sides must be multiples of `align()`.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let (gh, gw) = self.grid(chw, h, w)?;
        let n = gh * gw;
        let d = self.n_embd;
        let mut hid = self.norm(&self.embed(chw, h, w, gh, gw), &self.pre_ln);
        let windows = self.windows(gh, gw);
        let all: Vec<Vec<usize>> = vec![(0..n).collect()];
        let rope = self.rope_tables(gh, gw);
        for (il, b) in self.blocks.iter().enumerate() {
            let xn = self.norm(&hid, &b.ln1);
            let mut q = b.q.apply(&self.g, &xn, n);
            let mut k = b.k.apply(&self.g, &xn, n);
            let v = b.v.apply(&self.g, &xn, n);
            self.rope(&mut q, &rope);
            self.rope(&mut k, &rope);
            let groups = if self.is_global(il) { &all } else { &windows };
            let att = attention_groups(&q, &k, &v, n, self.n_head, d / self.n_head, groups);
            let o = b.o.apply(&self.g, &att, n);
            hid.par_iter_mut().zip(o.par_iter()).for_each(|(x, y)| *x += y);
            let xn = self.norm(&hid, &b.ln2);
            let mut up = b.up.apply(&self.g, &xn, n);
            up.par_iter_mut().for_each(|u| *u = gelu_erf(*u));
            let dn = b.down.apply(&self.g, &up, n);
            hid.par_iter_mut().zip(dn.par_iter()).for_each(|(x, y)| *x += y);
        }
        let hid = self.norm(&hid, &self.post_ln);
        Ok(self.project(&self.shuffle(&hid, gh, gw), gh, gw))
    }

    /// The adapter on the shuffled encoder output.
    pub(crate) fn project(&self, x: &[f32], gh: usize, gw: usize) -> VisionEmbeds {
        let (oh, ow) = (gh / self.merge, gw / self.merge);
        let n_out = oh * ow;
        let mut x = self.mm[0].apply(&self.g, x, n_out);
        x.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        let mut x = self.mm[1].apply(&self.g, &x, n_out);
        x.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        let x = self.mm[2].apply(&self.g, &x, n_out);
        let e = self.n_out();
        VisionEmbeds::new((oh, ow), x.chunks(e).map(|c| c.to_vec()).collect(), Vec::new())
    }

    fn norm(&self, x: &[f32], (w, b): &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let d = self.n_embd;
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .for_each(|(o, r)| o.copy_from_slice(&layer_norm(r, w, b, self.eps)));
        out
    }

    /// Per token, `head_dim / 2` (cos, sin) pairs: the column half, then the row half (1-based positions).
    fn rope_tables(&self, gh: usize, gw: usize) -> Vec<(f32, f32)> {
        let hd = self.n_embd / self.n_head;
        let half = hd / 2;
        let pairs = half / 2;
        let mut out = Vec::with_capacity(gh * gw * 2 * pairs);
        for t in 0..gh * gw {
            let (y, x) = (t / gw, t % gw);
            for p in [x + 1, y + 1] {
                for i in 0..pairs {
                    let th = p as f32 * ROPE_BASE.powf(-2.0 * i as f32 / half as f32);
                    out.push((th.cos(), th.sin()));
                }
            }
        }
        out
    }

    fn rope(&self, x: &mut [f32], tab: &[(f32, f32)]) {
        let d = self.n_embd;
        let hd = d / self.n_head;
        let per_tok = hd / 2;
        x.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
            let cs = &tab[t * per_tok..(t + 1) * per_tok];
            for hv in row.chunks_mut(hd) {
                for (j, &(c, s)) in cs.iter().enumerate() {
                    let (x0, x1) = (hv[2 * j], hv[2 * j + 1]);
                    hv[2 * j] = x0 * c - x1 * s;
                    hv[2 * j + 1] = x0 * s + x1 * c;
                }
            }
        });
    }
}

/// Attention restricted to groups of tokens (each token attends to the members of its own group), scale
/// `1 / sqrt(hd)`. `q`, `k`, `v` are `[n][n_head * hd]`; the result has the same layout.
fn attention_groups(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, hd: usize, groups: &[Vec<usize>]) -> Vec<f32> {
    let d = n_head * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut group_of = vec![0usize; n];
    for (gi, g) in groups.iter().enumerate() {
        for &t in g {
            group_of[t] = gi;
        }
    }
    let mut out = vec![0f32; n * d];
    out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
        let members = &groups[group_of[t]];
        let mut sc = vec![0f32; members.len()];
        for head in 0..n_head {
            let qh = &q[t * d + head * hd..][..hd];
            let mut mx = f32::NEG_INFINITY;
            for (sv, &s) in sc.iter_mut().zip(members) {
                *sv = dot(qh, &k[s * d + head * hd..][..hd]) * scale;
                mx = mx.max(*sv);
            }
            let mut den = 0f32;
            for x in sc.iter_mut() {
                *x = (*x - mx).exp();
                den += *x;
            }
            let oh = &mut o[head * hd..(head + 1) * hd];
            for (&pw, &s) in sc.iter().zip(members) {
                let wgt = pw / den;
                let vh = &v[s * d + head * hd..][..hd];
                for i in 0..hd {
                    oh[i] += wgt * vh[i];
                }
            }
        }
    });
    out
}

/// llama.cpp `muse_glimmer_grid_size` (transformers' `get_aspect_ratio_preserving_size`): the merged-token grid
/// `(rows, cols)` closest to the image's aspect ratio within `max_tokens`.
pub fn grid_size(img_w: usize, img_h: usize, cell: usize, max_tokens: usize) -> (usize, usize) {
    let mut i_nph = img_h as f64 / cell as f64;
    let mut i_npw = img_w as f64 / cell as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as i64, i_nph.ceil() as i64];
    let ws = [i_npw.floor() as i64, i_npw.ceil() as i64];
    let target_ar = img_h as f64 / img_w as f64;
    let (mut best_h, mut best_w, mut best_d) = (-1i64, -1i64, 0f64);
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph * npw > max_tokens as i64 {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            if best_h < 0 || d < best_d || (d == best_d && nph * npw > best_h * best_w) {
                (best_h, best_w, best_d) = (nph, npw, d);
            }
        }
    }
    if best_h < 0 {
        best_h = (i_nph.round() as i64).max(1);
        best_w = (i_npw.round() as i64).max(1);
        // A very thin image rounds its short side up to one cell: shorten the long side until the budget holds
        // (llama.cpp would exceed it).
        while best_h * best_w > max_tokens.max(1) as i64 {
            if best_h >= best_w {
                best_h -= 1;
            } else {
                best_w -= 1;
            }
        }
    }
    (best_h as usize, best_w as usize)
}

/// llama.cpp's Muse Glimmer preprocessing: a stretch (no padding) to the `grid_size` grid of `align`-pixel cells
/// with at most `max_tokens` merged tokens, Lanczos resampling, `(x / 255 - 0.5) / 0.5`. Returns planar
/// `[3][h'][w']` floats and `(h', w')`.
pub fn preprocess_muse(
    enc: &MuseVisionEncoder,
    rgb: &[u8],
    w: usize,
    h: usize,
    max_tokens: usize,
) -> Result<(Vec<f32>, usize, usize), EngineError> {
    if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err(EngineError::Unsupported("empty or malformed image".into()));
    }
    if w.max(h) > 32768 || w as u64 * h as u64 > (256 << 20) {
        return Err(EngineError::Unsupported(format!("image of {w}x{h} pixels is too large")));
    }
    let a = enc.align();
    let (gh, gw) = grid_size(w, h, a, max_tokens.clamp(1, MAX_MERGED_TOKENS));
    let (w2, h2) = (gw * a, gh * a);
    let resized = if (w2, h2) == (w, h) {
        rgb.to_vec()
    } else {
        crate::vision_gemma::resize_pillow_with(rgb, w, h, w2, h2, crate::vision_gemma::Resample::Lanczos)
    };
    let mut chw = vec![0f32; 3 * h2 * w2];
    for y in 0..h2 {
        for x in 0..w2 {
            for c in 0..3 {
                chw[(c * h2 + y) * w2 + x] = (resized[(y * w2 + x) * 3 + c] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
    }
    Ok((chw, h2, w2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_size_matches_reference_rule() {
        // Small images keep their (rounded) size.
        assert_eq!(grid_size(280, 140, 28, 1024), (5, 10));
        // Large ones are scaled into the budget keeping the aspect ratio.
        let (gh, gw) = grid_size(4000, 3000, 28, 1024);
        assert!(gh * gw <= 1024 && gw > gh, "{gh}x{gw}");
        // Extreme aspect ratios stay at least one cell per side.
        let (gh, gw) = grid_size(1, 40_000, 28, 1024);
        assert!(gh >= 1 && gw >= 1 && gh * gw <= 1024);
    }

    /// Prints the embedding sum for llama.cpp `llama-mtmd-debug -p encode --image <kind> -n <side>` comparisons
    /// (the "projected" tensor). `OCAK_MUSE_MMPROJ` = projector, `OCAK_MUSE_TEST` = "gray:504,rainbow:504".
    #[test]
    #[ignore]
    fn print_checksums() {
        let Ok(path) = std::env::var("OCAK_MUSE_MMPROJ") else {
            return;
        };
        let enc = MuseVisionEncoder::load(path).unwrap();
        let spec = std::env::var("OCAK_MUSE_TEST").unwrap_or_else(|_| "gray:504".into());
        for item in spec.split(',') {
            let (kind, n) = item.split_once(':').unwrap();
            let n: usize = n.parse().unwrap();
            let chw = synthetic(kind, n);
            let t0 = std::time::Instant::now();
            let e = enc.encode(&chw, n, n).unwrap();
            let sum: f64 = e.main.iter().flatten().map(|&x| x as f64).sum();
            eprintln!(
                "{kind} {n}: {} tokens, sum {sum:.4} ({:.1} s)",
                e.main.len(),
                t0.elapsed().as_secs_f32()
            );
            for r in [0, 1, 2, e.main.len() - 3, e.main.len() - 2, e.main.len() - 1] {
                let row = &e.main[r];
                let l = row.len();
                eprintln!(
                    "  [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}]",
                    row[0],
                    row[1],
                    row[2],
                    row[l - 3],
                    row[l - 2],
                    row[l - 1]
                );
            }
        }
    }

    /// mtmd-debug's raw (not normalised) test images, planar.
    fn synthetic(kind: &str, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; 3 * n * n];
        for y in 0..n {
            for x in 0..n {
                let rgb = match kind {
                    "gray" => [0.5; 3],
                    "cb" => {
                        let c = if (x + y) % 2 == 0 { 1.0 } else { 0.0 };
                        [c; 3]
                    }
                    "rainbow" => {
                        let (cx, cy) = (n as f32 / 2.0, n as f32 / 2.0);
                        let max_dist = (cx * cx + cy * cy).sqrt();
                        let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                        let mut hue = dy.atan2(dx) / std::f32::consts::TAU;
                        if hue < 0.0 {
                            hue += 1.0;
                        }
                        let sat = ((dx * dx + dy * dy).sqrt() / max_dist).min(1.0);
                        let h6 = hue * 6.0;
                        let i6 = h6 as i32;
                        let f = h6 - i6 as f32;
                        let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
                        match i6 % 6 {
                            0 => [1.0, t, p],
                            1 => [q, 1.0, p],
                            2 => [p, 1.0, t],
                            3 => [p, q, 1.0],
                            4 => [t, p, 1.0],
                            _ => [1.0, p, q],
                        }
                    }
                    _ => panic!("unknown test image {kind}"),
                };
                for c in 0..3 {
                    v[(c * n + y) * n + x] = rgb[c];
                }
            }
        }
        v
    }
}
