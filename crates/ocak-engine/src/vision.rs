//! Native `Qwen3-VL` vision frontend (`clip` mmproj, projector `qwen3vl_merger`), CPU reference version.
//!
//! Pipeline (mirrors llama.cpp `tools/mtmd/models/qwen3vl.cpp`):
//! - 16x16 patch embedding (the two temporal conv kernels summed: a still image repeats its frame) in
//!   2x2-merge-window order, + patch bias + learned 48x48 position table, bilinearly resized
//!   (align-corners) to the patch grid
//! - 24 pre-LN blocks: fused QKV, 2D "vision" M-RoPE (first half of each head rotates with the patch row,
//!   second half with the patch column), full bidirectional attention, GELU (tanh) MLP
//! - DeepStack taps (`v.deepstack.N`) after the configured blocks: 4 neighbouring tokens are concatenated,
//!   LayerNorm'd and projected to the decoder width
//! - `v.post_ln`, then the patch merger (`mm.0`, GELU, `mm.2`) giving one decoder-width embedding per 2x2 patches.

use crate::asr::layer_norm;
use crate::exec::EngineError;
use ocak_cpu::gemv;
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const PATCH_TAPS: usize = 3 * 16 * 16;

fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * x * (1.0 + 0.044_715 * x * x)).tanh())
}

fn req_t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {name}")))
}
fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    Ok(g.tensor_to_f32(&req_t(g, name)?))
}

struct Linear {
    w: TensorInfo,
    b: Vec<f32>,
}

struct Block {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv: Linear,
    out: Linear,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    up: Linear,
    down: Linear,
}

struct DeepStack {
    /// Index of the ViT block after which the features are tapped.
    block: usize,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
}

/// Encoder output: one `[n_embd]` embedding per 2x2 patch group (`main`), and for every DeepStack tap the
/// matching per-token features to add to the decoder hidden state after its first layers.
#[derive(Debug)]
pub struct VisionEmbeds {
    /// Patch grid after merging (rows, columns).
    pub grid: (usize, usize),
    pub main: Vec<Vec<f32>>,
    pub deepstack: Vec<Vec<Vec<f32>>>,
}

pub struct Qwen3VlEncoder {
    g: Arc<GgufFile>,
    n_embd: usize,
    n_head: usize,
    eps: f32,
    merge: usize,
    pos_per_side: usize,
    patch_w: Vec<f32>, // [n_embd][3*16*16], the two temporal kernels summed
    patch_b: Vec<f32>,
    pos_embd: Vec<f32>, // [pos_per_side^2][n_embd]
    blocks: Vec<Block>,
    deepstack: Vec<DeepStack>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0: Linear,
    mm2: Linear,
}

fn lin(g: &GgufFile, base: &str) -> Result<Linear, EngineError> {
    Ok(Linear {
        w: req_t(g, &format!("{base}.weight"))?,
        b: req_f32(g, &format!("{base}.bias"))?,
    })
}

impl Qwen3VlEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(mmproj_path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if g.get_str("clip.projector_type") != Some("qwen3vl_merger") {
            return Err(EngineError::Unsupported("mmproj is not a qwen3vl_merger vision projector".into()));
        }
        let n_embd = g.get_u64("clip.vision.embedding_length").unwrap_or(1024) as usize;
        let n_head = g.get_u64("clip.vision.attention.head_count").unwrap_or(16) as usize;
        let n_blk = g.get_u64("clip.vision.block_count").unwrap_or(24) as usize;
        let patch = g.get_u64("clip.vision.patch_size").unwrap_or(16) as usize;
        if patch != 16 || !n_embd.is_multiple_of(n_head) || !(n_embd / n_head).is_multiple_of(4) {
            return Err(EngineError::Unsupported(format!(
                "qwen3vl vision: patch {patch}, width {n_embd}, heads {n_head}"
            )));
        }
        let eps = g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        let merge = g.get_u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        if merge != 2 {
            return Err(EngineError::Unsupported(format!("spatial_merge_size {merge}")));
        }

        let w0 = req_f32(&g, "v.patch_embd.weight")?;
        let w1 = req_f32(&g, "v.patch_embd.weight.1")?;
        if w0.len() != n_embd * PATCH_TAPS || w1.len() != w0.len() {
            return Err(EngineError::Unsupported("unexpected patch embedding shape".into()));
        }
        let patch_w: Vec<f32> = w0.iter().zip(&w1).map(|(a, b)| a + b).collect();
        let pos_t = req_t(&g, "v.position_embd.weight")?;
        let pos_embd = g.tensor_to_f32(&pos_t);
        let pos_per_side = ((pos_embd.len() / n_embd) as f64).sqrt().round() as usize;
        if pos_per_side * pos_per_side * n_embd != pos_embd.len() {
            return Err(EngineError::Unsupported("position table is not square".into()));
        }

        let mut blocks = Vec::with_capacity(n_blk);
        for i in 0..n_blk {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            blocks.push(Block {
                ln1_w: req_f32(&g, &p("ln1.weight"))?,
                ln1_b: req_f32(&g, &p("ln1.bias"))?,
                qkv: lin(&g, &p("attn_qkv"))?,
                out: lin(&g, &p("attn_out"))?,
                ln2_w: req_f32(&g, &p("ln2.weight"))?,
                ln2_b: req_f32(&g, &p("ln2.bias"))?,
                up: lin(&g, &p("ffn_up"))?,
                down: lin(&g, &p("ffn_down"))?,
            });
        }
        let mut deepstack = Vec::new();
        for i in 0..n_blk {
            if g.tensor(&format!("v.deepstack.{i}.fc1.weight")).is_some() {
                deepstack.push(DeepStack {
                    block: i,
                    norm_w: req_f32(&g, &format!("v.deepstack.{i}.norm.weight"))?,
                    norm_b: req_f32(&g, &format!("v.deepstack.{i}.norm.bias"))?,
                    fc1: lin(&g, &format!("v.deepstack.{i}.fc1"))?,
                    fc2: lin(&g, &format!("v.deepstack.{i}.fc2"))?,
                });
            }
        }
        Ok(Self {
            n_embd,
            n_head,
            eps,
            merge,
            pos_per_side,
            patch_w,
            patch_b: req_f32(&g, "v.patch_embd.bias")?,
            pos_embd,
            blocks,
            deepstack,
            post_ln_w: req_f32(&g, "v.post_ln.weight")?,
            post_ln_b: req_f32(&g, "v.post_ln.bias")?,
            mm0: lin(&g, "mm.0")?,
            mm2: lin(&g, "mm.2")?,
            g,
        })
    }

    /// Number of DeepStack taps (the decoder's `n_deepstack_layers` must match).
    pub fn n_deepstack(&self) -> usize {
        self.deepstack.len()
    }

    /// Decoder width of the produced embeddings.
    pub fn n_out(&self) -> usize {
        self.mm2.b.len()
    }

    fn apply(&self, l: &Linear, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; l.b.len()];
        gemv(l.w.ty, self.g.tensor_data(&l.w), x, &mut y, l.w.n_cols(), l.w.n_rows());
        for (v, b) in y.iter_mut().zip(&l.b) {
            *v += b;
        }
        y
    }

    /// Bilinear resize (align-corners) of the learned `[side][side]` position table to `[h][w]`.
    fn resized_pos(&self, h: usize, w: usize) -> Vec<f32> {
        let s = self.pos_per_side;
        let d = self.n_embd;
        if h == s && w == s {
            return self.pos_embd.clone();
        }
        let src = |y: usize, x: usize| &self.pos_embd[(y * s + x) * d..(y * s + x + 1) * d];
        let sf = |n_dst: usize| {
            if n_dst > 1 && s > 1 {
                (s - 1) as f32 / (n_dst - 1) as f32
            } else {
                1.0
            }
        };
        let (sfy, sfx) = (sf(h), sf(w));
        let mut out = vec![0f32; h * w * d];
        for y in 0..h {
            let fy = y as f32 * sfy;
            let y0 = (fy.floor() as usize).min(s - 1);
            let y1 = (y0 + 1).min(s - 1);
            let dy = fy - y0 as f32;
            for x in 0..w {
                let fx = x as f32 * sfx;
                let x0 = (fx.floor() as usize).min(s - 1);
                let x1 = (x0 + 1).min(s - 1);
                let dx = fx - x0 as f32;
                let o = &mut out[(y * w + x) * d..(y * w + x + 1) * d];
                for i in 0..d {
                    let top = src(y0, x0)[i] * (1.0 - dx) + src(y0, x1)[i] * dx;
                    let bot = src(y1, x0)[i] * (1.0 - dx) + src(y1, x1)[i] * dx;
                    o[i] = top * (1.0 - dy) + bot * dy;
                }
            }
        }
        out
    }

    /// Encodes a planar `[3][h][w]` image (already normalised: `(x - mean) / std`). `h` and `w` must be
    /// multiples of 32 (patch 16 x merge 2).
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        if h == 0 || w == 0 || !h.is_multiple_of(32) || !w.is_multiple_of(32) || chw.len() != 3 * h * w {
            return Err(EngineError::Unsupported(format!("image {w}x{h}: sides must be multiples of 32")));
        }
        let (ph, pw) = (h / 16, w / 16);
        let n = ph * pw;
        let d = self.n_embd;
        let pos = self.resized_pos(ph, pw);

        // Patches in 2x2 merge-window order; (row, col) of every token for the rotary positions.
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(n);
        for by in (0..ph).step_by(2) {
            for bx in (0..pw).step_by(2) {
                for dy in 0..2 {
                    for dx in 0..2 {
                        order.push((by + dy, bx + dx));
                    }
                }
            }
        }
        let mut hid: Vec<Vec<f32>> = order
            .par_iter()
            .map(|&(py, px)| {
                let mut patch = [0f32; PATCH_TAPS];
                for c in 0..3 {
                    for ky in 0..16 {
                        let row = &chw[(c * h + py * 16 + ky) * w + px * 16..][..16];
                        patch[(c * 16 + ky) * 16..][..16].copy_from_slice(row);
                    }
                }
                let p = &pos[(py * pw + px) * d..][..d];
                (0..d)
                    .map(|o| {
                        let wr = &self.patch_w[o * PATCH_TAPS..(o + 1) * PATCH_TAPS];
                        wr.iter().zip(&patch).map(|(a, b)| a * b).sum::<f32>() + self.patch_b[o] + p[o]
                    })
                    .collect()
            })
            .collect();

        let hd = d / self.n_head;
        let half = hd / 2; // rotation pairs (i, i + half)
        let quarter = hd / 4; // pairs per axis
        let inv_freq: Vec<f32> = (0..quarter).map(|j| 10000f32.powf(-(j as f32) / quarter as f32)).collect();
        let rot: Vec<(Vec<f32>, Vec<f32>)> = order
            .iter()
            .map(|&(py, px)| {
                let mut c = vec![0f32; half];
                let mut s = vec![0f32; half];
                for p in 0..half {
                    let (pp, j) = if p < quarter { (py, p) } else { (px, p - quarter) };
                    let th = pp as f32 * inv_freq[j];
                    c[p] = th.cos();
                    s[p] = th.sin();
                }
                (c, s)
            })
            .collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut taps: Vec<Vec<Vec<f32>>> = Vec::new();

        for (bi, b) in self.blocks.iter().enumerate() {
            // attention
            let qkv: Vec<Vec<f32>> = hid
                .iter()
                .map(|t| self.apply(&b.qkv, &layer_norm(t, &b.ln1_w, &b.ln1_b, self.eps)))
                .collect();
            let mut q = vec![vec![0f32; d]; n];
            let mut k = vec![vec![0f32; d]; n];
            for t in 0..n {
                q[t].copy_from_slice(&qkv[t][..d]);
                k[t].copy_from_slice(&qkv[t][d..2 * d]);
                let (c, s) = &rot[t];
                for head in 0..self.n_head {
                    for v in [&mut q[t], &mut k[t]] {
                        let hv = &mut v[head * hd..(head + 1) * hd];
                        for p in 0..half {
                            let (x0, x1) = (hv[p], hv[p + half]);
                            hv[p] = x0 * c[p] - x1 * s[p];
                            hv[p + half] = x0 * s[p] + x1 * c[p];
                        }
                    }
                }
            }
            let attn: Vec<Vec<f32>> = (0..n)
                .into_par_iter()
                .map(|t| {
                    let mut out = vec![0f32; d];
                    let mut sc = vec![0f32; n];
                    for head in 0..self.n_head {
                        let qh = &q[t][head * hd..(head + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for s in 0..n {
                            let kh = &k[s][head * hd..(head + 1) * hd];
                            let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                            sc[s] = dot;
                            mx = mx.max(dot);
                        }
                        let mut den = 0f32;
                        for v in sc.iter_mut() {
                            *v = (*v - mx).exp();
                            den += *v;
                        }
                        for s in 0..n {
                            let wgt = sc[s] / den;
                            let vh = &qkv[s][2 * d + head * hd..2 * d + (head + 1) * hd];
                            for i in 0..hd {
                                out[head * hd + i] += wgt * vh[i];
                            }
                        }
                    }
                    out
                })
                .collect();
            for t in 0..n {
                let o = self.apply(&b.out, &attn[t]);
                for i in 0..d {
                    hid[t][i] += o[i];
                }
                // MLP
                let n2 = layer_norm(&hid[t], &b.ln2_w, &b.ln2_b, self.eps);
                let mut up = self.apply(&b.up, &n2);
                for v in up.iter_mut() {
                    *v = gelu_tanh(*v);
                }
                let dn = self.apply(&b.down, &up);
                for i in 0..d {
                    hid[t][i] += dn[i];
                }
            }
            if let Some(ds) = self.deepstack.iter().find(|ds| ds.block == bi) {
                taps.push(self.merge_tokens(&hid, |x| {
                    let mut f = self.apply(&ds.fc1, &layer_norm(x, &ds.norm_w, &ds.norm_b, self.eps));
                    for v in f.iter_mut() {
                        *v = gelu_tanh(*v);
                    }
                    self.apply(&ds.fc2, &f)
                }));
            }
        }

        let normed: Vec<Vec<f32>> = hid
            .iter()
            .map(|t| layer_norm(t, &self.post_ln_w, &self.post_ln_b, self.eps))
            .collect();
        let main = self.merge_tokens(&normed, |x| {
            let mut f = self.apply(&self.mm0, x);
            for v in f.iter_mut() {
                *v = gelu_tanh(*v);
            }
            self.apply(&self.mm2, &f)
        });
        Ok(VisionEmbeds {
            grid: (ph / self.merge, pw / self.merge),
            main,
            deepstack: taps,
        })
    }

    /// Concatenates every 2x2 group of consecutive tokens (`merge^2 * n_embd` wide) and maps it with `f`.
    fn merge_tokens(&self, toks: &[Vec<f32>], f: impl Fn(&[f32]) -> Vec<f32> + Sync) -> Vec<Vec<f32>> {
        let g = self.merge * self.merge;
        toks.chunks(g).map(|c| f(&c.concat())).collect()
    }
}

/// Image preprocessing identical to llama.cpp's Qwen-VL path: the size is rounded to multiples of 32
/// (patch 16 x merge 2) keeping the aspect ratio, scaled down to at most `max_tokens` merged tokens (and up to
/// at least 8), resized bilinearly (align-corners, truncating to 8 bit) and normalised with mean = std = 0.5.
/// `rgb` is `h * w * 3` interleaved bytes; returns the planar `[3][h'][w']` floats and `(h', w')`.
pub fn preprocess(rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return Err(EngineError::Unsupported("empty or malformed image".into()));
    }
    const ALIGN: usize = 32;
    let area = (ALIGN * ALIGN) as f32;
    let (min_px, max_px) = (8.0 * area, max_tokens.max(8) as f32 * area);
    let round_f = |x: f32| ((x / ALIGN as f32).round() as usize * ALIGN).max(ALIGN);
    let ceil_f = |x: f32| (((x / ALIGN as f32).ceil() as usize) * ALIGN).max(ALIGN);
    let floor_f = |x: f32| (((x / ALIGN as f32).floor() as usize) * ALIGN).max(ALIGN);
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
    let xr = if w2 > 1 { (w - 1) as f32 / (w2 - 1) as f32 } else { 0.0 };
    let yr = if h2 > 1 { (h - 1) as f32 / (h2 - 1) as f32 } else { 0.0 };
    let mut chw = vec![0f32; 3 * h2 * w2];
    let px = |x: usize, y: usize, c: usize| rgb[(y * w + x) * 3 + c] as f32;
    for y in 0..h2 {
        let py = y as f32 * yr;
        let (y0, yf) = ((py as usize).min(h - 1), py - (py as usize).min(h - 1) as f32);
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..w2 {
            let pxf = x as f32 * xr;
            let (x0, xf) = ((pxf as usize).min(w - 1), pxf - (pxf as usize).min(w - 1) as f32);
            let x1 = (x0 + 1).min(w - 1);
            for c in 0..3 {
                let top = px(x0, y0, c) + (px(x1, y0, c) - px(x0, y0, c)) * xf;
                let bot = px(x0, y1, c) + (px(x1, y1, c) - px(x0, y1, c)) * xf;
                let v = (top + (bot - top) * yf) as u8 as f32; // truncation, as llama.cpp
                chw[(c * h2 + y) * w2 + x] = (v / 255.0 - 0.5) / 0.5;
            }
        }
    }
    Ok((chw, h2, w2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checksums (sum of the main embeddings and the three DeepStack taps) taken from
    /// `llama-mtmd-debug -p encode` (llama.cpp mtmd, F16 mmproj) on the same synthetic images.
    /// Skips when the model is absent.
    #[test]
    fn matches_llamacpp_checksums() {
        let home = std::env::var("HOME").unwrap_or_default();
        let p = std::path::PathBuf::from(home).join("models/qwen3-vl-2b/mmproj-Qwen3VL-2B-Instruct-F16.gguf");
        if !p.exists() {
            return;
        }
        let enc = Qwen3VlEncoder::load(&p).unwrap();
        assert_eq!(enc.n_deepstack(), 3);
        assert_eq!(enc.n_out(), 2048);
        let n = 64;
        let img = |f: &dyn Fn(usize, usize) -> f32| {
            let mut v = vec![0f32; 3 * n * n];
            for c in 0..3 {
                for y in 0..n {
                    for x in 0..n {
                        v[(c * n + y) * n + x] = f(x, y);
                    }
                }
            }
            v
        };
        let total = |e: &VisionEmbeds| -> f64 {
            std::iter::once(&e.main)
                .chain(e.deepstack.iter())
                .flat_map(|t| t.iter().flatten())
                .map(|&x| x as f64)
                .sum()
        };
        let gray = enc.encode(&img(&|_, _| 0.5), n, n).unwrap();
        assert_eq!(gray.grid, (2, 2));
        assert!((total(&gray) - 476.0609).abs() < 0.5, "gray {}", total(&gray));
        let cb = enc.encode(&img(&|x, y| if (x + y) % 2 == 1 { 0.0 } else { 1.0 }), n, n).unwrap();
        assert!((total(&cb) + 117.9262).abs() < 0.5, "checkerboard {}", total(&cb));
        assert!(
            enc.encode(&vec![0.0; 3 * 40 * 40], 40, 40).is_err(),
            "sides must be multiples of 32"
        );
    }
}
