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

#[cfg(feature = "vulkan")]
use crate::exec::or_on_cpu;
use crate::exec::EngineError;
use crate::nn::layer_norm;
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const PATCH_TAPS: usize = 3 * 16 * 16;

pub(crate) fn gelu_tanh(x: f32) -> f32 {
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
/// Output of the patch embedding stage.
pub(crate) struct Patches {
    pub ph: usize,
    pub pw: usize,
    pub hid: Vec<f32>,
    pub order: Vec<(usize, usize)>,
}

/// RoPE positions of a picture whose rows are not one grid (MiniCPM: overview, slices and separators).
#[derive(Debug)]
pub struct Canvas {
    /// (t, h, w) of every row, from the group's start position. t stays 0 inside one picture and grows over a video.
    pub at: Vec<[i32; 3]>,
    /// How far the picture moves the position of the text after it.
    pub advance: i64,
}

#[derive(Debug)]
pub struct VisionEmbeds {
    /// Patch grid after merging (rows, columns).
    pub grid: (usize, usize),
    pub main: Vec<Vec<f32>>,
    pub deepstack: Vec<Vec<Vec<f32>>>,
    /// Hash of the embeddings (and grid): identifies the image content in the KV prefix cache.
    pub key: u64,
    /// Audio clip: stands for the model's audio placeholder token, attends causally.
    pub audio: bool,
    pub canvas: Option<Canvas>,
}

impl VisionEmbeds {
    pub fn new(grid: (usize, usize), main: Vec<Vec<f32>>, deepstack: Vec<Vec<Vec<f32>>>) -> Self {
        // FNV-1a over the bit patterns: the same picture through the same encoder always hashes the same.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        feed(grid.0 as u64);
        feed(grid.1 as u64);
        for x in main.iter().flatten() {
            feed(x.to_bits() as u64);
        }
        Self {
            grid,
            main,
            deepstack,
            key: h,
            audio: false,
            canvas: None,
        }
    }

    /// Embeddings of a picture with its own positions (`grid`: rows and columns of the canvas).
    pub fn new_canvas(grid: (usize, usize), main: Vec<Vec<f32>>, canvas: Canvas) -> Self {
        let mut e = Self::new(grid, main, Vec::new());
        for v in canvas.at.iter().flatten() {
            e.key = (e.key ^ *v as u32 as u64).wrapping_mul(0x0100_0000_01b3);
        }
        e.canvas = Some(canvas);
        e
    }

    /// How far the picture moves the RoPE position (M-RoPE models): its longer side.
    pub fn advance(&self) -> i64 {
        self.canvas.as_ref().map_or(self.grid.0.max(self.grid.1) as i64, |c| c.advance)
    }

    /// (t, h, w) of row `i` in a picture that starts at position `start`.
    pub fn rope_at(&self, start: i64, i: usize) -> [i32; 3] {
        let s = start as i32;
        if self.audio {
            // Like text: one position per row.
            return [s + i as i32; 3];
        }
        let at = match &self.canvas {
            Some(c) => c.at[i],
            None => [0, (i / self.grid.1) as i32, (i % self.grid.1) as i32],
        };
        at.map(|p| (s + p).max(0))
    }

    /// Embeddings of an audio clip: rows in time order, no grid.
    pub fn new_audio(main: Vec<Vec<f32>>) -> Self {
        let mut e = Self::new((1, main.len()), main, Vec::new());
        e.key = !e.key;
        e.audio = true;
        e
    }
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
        if patch != 16 || n_embd == 0 || !n_embd.is_multiple_of(n_head) || !(n_embd / n_head).is_multiple_of(4) {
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

    pub(crate) fn gguf(&self) -> &Arc<GgufFile> {
        &self.g
    }
    pub(crate) fn dims(&self) -> (usize, usize, f32) {
        (self.n_embd, self.n_head, self.eps)
    }
    pub(crate) fn tap_blocks(&self) -> Vec<usize> {
        self.deepstack.iter().map(|d| d.block).collect()
    }
    pub(crate) fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of DeepStack taps (the decoder's `n_deepstack_layers` must match).
    pub fn n_deepstack(&self) -> usize {
        self.deepstack.len()
    }

    /// Decoder width of the produced embeddings.
    pub fn n_out(&self) -> usize {
        self.mm2.b.len()
    }

    /// `y = x W^T + b` for `n` rows of `x` (`[n][k]` flat) -> `[n][m]` flat. Every weight row is dequantised once
    /// and used for all `n` inputs, so the weights are read from memory once per call instead of once per token.
    fn linear(&self, l: &Linear, x: &[f32], n: usize) -> Vec<f32> {
        linear_rows(&self.g, &l.w, Some(&l.b), x, n)
    }

    fn norm_rows(&self, x: &[f32], width: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(width)
            .zip(x.par_chunks(width))
            .for_each(|(o, r)| o.copy_from_slice(&layer_norm(r, w, b, self.eps)));
        out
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
    /// Patch embeddings (+ learned positions) in 2x2-merge-window order, with each token's (row, column).
    pub(crate) fn embed_patches(&self, chw: &[f32], h: usize, w: usize) -> Result<Patches, EngineError> {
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
        let mut hid: Vec<f32> = vec![0f32; n * d];
        hid.par_chunks_mut(d).zip(order.par_iter()).for_each(|(h_t, &(py, px))| {
            let mut patch = [0f32; PATCH_TAPS];
            for c in 0..3 {
                for ky in 0..16 {
                    let row = &chw[(c * h + py * 16 + ky) * w + px * 16..][..16];
                    patch[(c * 16 + ky) * 16..][..16].copy_from_slice(row);
                }
            }
            let p = &pos[(py * pw + px) * d..][..d];
            for o in 0..d {
                h_t[o] = dot(&self.patch_w[o * PATCH_TAPS..(o + 1) * PATCH_TAPS], &patch) + self.patch_b[o] + p[o];
            }
        });
        Ok(Patches { ph, pw, hid, order })
    }

    /// Encodes a planar `[3][h][w]` image (already normalised: `(x - mean) / std`). `h` and `w` must be
    /// multiples of 32 (patch 16 x merge 2).
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let Patches { ph, pw, mut hid, order } = self.embed_patches(chw, h, w)?;
        let n = ph * pw;
        let d = self.n_embd;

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
        let merge_w = self.merge * self.merge * d;
        let mut taps: Vec<Vec<f32>> = Vec::new();

        // Diagnostic: OCAK_ENC_BLOCKS=k returns the hidden state after k blocks instead of the embeddings.
        let stop_after: Option<usize> = std::env::var("OCAK_ENC_BLOCKS").ok().and_then(|v| v.parse().ok());
        for (bi, b) in self.blocks.iter().enumerate() {
            // attention: qkv rows are [q | k | v], each `d` wide with `n_head` heads of `hd`
            let mut qkv = self.linear(&b.qkv, &self.norm_rows(&hid, d, &b.ln1_w, &b.ln1_b), n);
            qkv.par_chunks_mut(3 * d).enumerate().for_each(|(t, row)| {
                let (c, s) = &rot[t];
                for head in 0..self.n_head {
                    for off in [0, d] {
                        let hv = &mut row[off + head * hd..off + (head + 1) * hd];
                        for p in 0..half {
                            let (x0, x1) = (hv[p], hv[p + half]);
                            hv[p] = x0 * c[p] - x1 * s[p];
                            hv[p + half] = x0 * s[p] + x1 * c[p];
                        }
                    }
                }
            });
            let mut attn = vec![0f32; n * d];
            attn.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
                let mut sc = vec![0f32; n];
                for head in 0..self.n_head {
                    let qh = &qkv[t * 3 * d + head * hd..][..hd];
                    let mut mx = f32::NEG_INFINITY;
                    for (s, sv) in sc.iter_mut().enumerate() {
                        *sv = dot(qh, &qkv[s * 3 * d + d + head * hd..][..hd]) * scale;
                        mx = mx.max(*sv);
                    }
                    let mut den = 0f32;
                    for v in sc.iter_mut() {
                        *v = (*v - mx).exp();
                        den += *v;
                    }
                    let oh = &mut out[head * hd..(head + 1) * hd];
                    for (s, &p) in sc.iter().enumerate() {
                        let wgt = p / den;
                        let vh = &qkv[s * 3 * d + 2 * d + head * hd..][..hd];
                        for i in 0..hd {
                            oh[i] += wgt * vh[i];
                        }
                    }
                }
            });
            let o = self.linear(&b.out, &attn, n);
            hid.par_iter_mut().zip(o.par_iter()).for_each(|(a, b)| *a += b);
            // MLP
            let mut up = self.linear(&b.up, &self.norm_rows(&hid, d, &b.ln2_w, &b.ln2_b), n);
            up.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
            let dn = self.linear(&b.down, &up, n);
            hid.par_iter_mut().zip(dn.par_iter()).for_each(|(a, b)| *a += b);
            if stop_after == Some(bi + 1) {
                return Ok(VisionEmbeds::new((ph, pw), hid.chunks(d).map(|c| c.to_vec()).collect(), Vec::new()));
            }
            if let Some(ds) = self.deepstack.iter().find(|ds| ds.block == bi) {
                // 2x2 groups are consecutive tokens, so a group is one `merge_w`-wide row of `hid`.
                let nm = n / (self.merge * self.merge);
                let mut f = self.linear(&ds.fc1, &self.norm_rows(&hid, merge_w, &ds.norm_w, &ds.norm_b), nm);
                f.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
                taps.push(self.linear(&ds.fc2, &f, nm));
            }
        }

        let nm = n / (self.merge * self.merge);
        let normed = self.norm_rows(&hid, d, &self.post_ln_w, &self.post_ln_b);
        let mut f = self.linear(&self.mm0, &normed, nm);
        f.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let main = self.linear(&self.mm2, &f, nm);
        let rows = |flat: Vec<f32>| -> Vec<Vec<f32>> { flat.chunks(self.n_out()).map(|c| c.to_vec()).collect() };
        Ok(VisionEmbeds::new(
            (ph / self.merge, pw / self.merge),
            rows(main),
            taps.into_iter().map(rows).collect(),
        ))
    }
}

/// `y = x W^T (+ b)` for `n` rows of `x` (`[n][k]` flat) -> `[n][m]` flat, `W` a GGUF tensor of `m` rows of `k`.
/// Every weight row is dequantised once and used for all `n` inputs, so the weights are read from memory once
/// per call instead of once per token.
pub(crate) fn linear_rows(g: &GgufFile, w: &TensorInfo, b: Option<&[f32]>, x: &[f32], n: usize) -> Vec<f32> {
    let (k, m) = (w.n_cols(), w.n_rows());
    debug_assert_eq!(x.len(), n * k);
    let data = g.tensor_data(w);
    let rb = w.row_bytes();
    const RB: usize = 4; // weight rows per task
    let mut out_t = vec![0f32; m * n]; // [m][n], transposed afterwards
    out_t.par_chunks_mut(RB * n).enumerate().for_each(|(ci, chunk)| {
        let r0 = ci * RB;
        let rows = chunk.len() / n;
        let mut buf = vec![0f32; rows * k];
        for j in 0..rows {
            dequantize_row(w.ty, &data[(r0 + j) * rb..(r0 + j + 1) * rb], &mut buf[j * k..(j + 1) * k], k);
        }
        for t in 0..n {
            let xt = &x[t * k..(t + 1) * k];
            for j in 0..rows {
                chunk[j * n + t] = dot(&buf[j * k..(j + 1) * k], xt);
            }
        }
    });
    let mut y = vec![0f32; n * m];
    y.par_chunks_mut(m).enumerate().for_each(|(t, row)| {
        for (r, v) in row.iter_mut().enumerate() {
            *v = out_t[r * n + t] + b.map_or(0.0, |b| b[r]);
        }
    });
    y
}

/// Dot product, AVX2 + FMA when the CPU has them.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the features were just detected.
            return unsafe { dot_avx2(a, b) };
        }
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i + 16 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8)), s1);
        i += 16;
    }
    let s = _mm256_add_ps(s0, s1);
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), s);
    let mut sum: f32 = lanes.iter().sum();
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// The vision encoder on whichever device is available: Vulkan when asked for and loadable, else the CPU.
pub enum VisionEncoder {
    Cpu(Box<Qwen3VlEncoder>),
    #[cfg(feature = "vulkan")]
    Vk(Box<crate::vision_vk::Qwen3VlVkEncoder>),
    GemmaCpu(Box<crate::vision_gemma::GemmaVisionEncoder>),
    #[cfg(feature = "vulkan")]
    GemmaVk(Box<crate::vision_gemma_vk::GemmaVkEncoder>),
    MuseCpu(Box<crate::vision_muse::MuseVisionEncoder>),
    #[cfg(feature = "vulkan")]
    MuseVk(Box<crate::vision_muse_vk::MuseVkEncoder>),
    MiniCpmCpu(Box<crate::vision_minicpm::MiniCpmVisionEncoder>),
    #[cfg(feature = "vulkan")]
    MiniCpmVk(Box<crate::vision_minicpm_vk::MiniCpmVkEncoder>),
    Qwen25Cpu(Box<crate::vision_qwen25::Qwen25VisionEncoder>),
    #[cfg(feature = "vulkan")]
    Qwen25Vk(Box<crate::vision_qwen25_vk::Qwen25VkEncoder>),
}

/// A picture ready for `VisionEncoder::encode_picture`.
pub enum Picture {
    /// Planar floats, height, width.
    One(Vec<f32>, usize, usize),
    Tiles(crate::vision_minicpm::Tiles),
}

impl VisionEncoder {
    /// Whether some encoder here reads this `clip` projector type.
    pub fn knows_type(ty: &str) -> bool {
        matches!(
            ty,
            "qwen3vl_merger" | "qwen2.5vl_merger" | "gemma3" | "gemma4v" | "gemma4uv" | "muse-glimmer" | "muse-glimmer-1.5" | "inkling2v"
        ) || crate::vision_minicpm::MiniCpmVisionEncoder::is_type(Some(ty))
    }

    /// `load` for pictures of the model in `decoder` (MiniCPM: the separators between slices are its tokens).
    pub fn load_for(mmproj_path: impl AsRef<Path>, decoder: impl AsRef<Path>, gpu: bool) -> Result<Self, EngineError> {
        let mut enc = Self::load(mmproj_path, gpu)?;
        let set = |e: &mut crate::vision_minicpm::MiniCpmVisionEncoder| {
            e.set_decoder(&GgufFile::open(decoder).map_err(|e| EngineError::Gguf(e.to_string()))?)
        };
        match &mut enc {
            Self::MiniCpmCpu(e) => set(e)?,
            #[cfg(feature = "vulkan")]
            Self::MiniCpmVk(e) => set(e.cpu_mut())?,
            _ => {}
        }
        Ok(enc)
    }

    /// Resizes (and slices, for MiniCPM) interleaved RGB bytes; at most `max_tokens` embeddings.
    pub fn prepare(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<Picture, EngineError> {
        let tiles = |e: &crate::vision_minicpm::MiniCpmVisionEncoder| e.tiles(rgb, w, h, max_tokens).map(Picture::Tiles);
        match self {
            Self::MiniCpmCpu(e) => tiles(e),
            #[cfg(feature = "vulkan")]
            Self::MiniCpmVk(e) => tiles(e.cpu()),
            _ => self.preprocess(rgb, w, h, max_tokens).map(|(chw, h, w)| Picture::One(chw, h, w)),
        }
    }

    /// On the CPU when the GPU has no memory left for this picture.
    pub fn encode_picture(&self, p: &Picture) -> Result<VisionEmbeds, EngineError> {
        match (self, p) {
            (Self::MiniCpmCpu(e), Picture::Tiles(t)) => e.encode(t),
            #[cfg(feature = "vulkan")]
            (Self::MiniCpmVk(e), Picture::Tiles(t)) => or_on_cpu("vision", e.encode(t), || e.cpu().encode(t)),
            (_, Picture::One(chw, h, w)) => self.encode(chw, *h, *w),
            _ => Err(EngineError::Unsupported("picture prepared for another encoder".into())),
        }
    }

    /// Whether `encode_video` works.
    pub fn takes_video(&self) -> bool {
        self.minicpm().is_some()
    }

    fn minicpm(&self) -> Option<&crate::vision_minicpm::MiniCpmVisionEncoder> {
        match self {
            Self::MiniCpmCpu(e) => Some(e),
            #[cfg(feature = "vulkan")]
            Self::MiniCpmVk(e) => Some(e.cpu()),
            _ => None,
        }
    }

    /// A video as one group: `frames` (interleaved RGB, width, height) with their times in seconds, ascending, and the
    /// whole sound track from `ChatAudioEncoder::encode`.
    pub fn encode_video(
        &self,
        frames: &[(Vec<u8>, usize, usize)],
        times: &[f64],
        sound: Option<&VisionEmbeds>,
    ) -> Result<VisionEmbeds, EngineError> {
        let e = self
            .minicpm()
            .ok_or_else(|| EngineError::Unsupported("this model takes no video".into()))?;
        // No room for slices: a frame is its overview.
        let tiles = frames
            .par_iter()
            .map(|(rgb, w, h)| e.tiles(rgb, *w, *h, 0))
            .collect::<Result<Vec<_>, _>>()?;
        let all: Vec<_> = tiles.iter().flat_map(|t| &t.tiles).collect();
        let rows = match self {
            #[cfg(feature = "vulkan")]
            Self::MiniCpmVk(v) => or_on_cpu("vision", v.encode_tiles(&all), || e.encode_tiles(&all))?,
            _ => e.encode_tiles(&all)?,
        };
        let pictures = tiles
            .iter()
            .zip(rows)
            .map(|(t, r)| e.assemble(t, vec![r]))
            .collect::<Result<Vec<_>, _>>()?;
        e.video(pictures, times, sound)
    }

    /// `gpu`: try the Vulkan encoder first (any failure to set it up falls back to the CPU one).
    pub fn load(mmproj_path: impl AsRef<Path>, gpu: bool) -> Result<Self, EngineError> {
        let probe = GgufFile::open(mmproj_path.as_ref()).ok();
        if probe.as_ref().is_some_and(crate::vision_muse::MuseVisionEncoder::is_muse) {
            drop(probe);
            #[cfg(feature = "vulkan")]
            if gpu {
                match crate::vision_muse_vk::MuseVkEncoder::load(mmproj_path.as_ref()) {
                    Ok(e) => return Ok(Self::MuseVk(Box::new(e))),
                    Err(e) => eprintln!("ocak: Vulkan vision encoder unavailable ({e}); using the CPU encoder"),
                }
            }
            return Ok(Self::MuseCpu(Box::new(crate::vision_muse::MuseVisionEncoder::load(mmproj_path)?)));
        }
        if probe.as_ref().is_some_and(crate::vision_minicpm::MiniCpmVisionEncoder::is_minicpm) {
            drop(probe);
            #[cfg(feature = "vulkan")]
            if gpu {
                match crate::vision_minicpm_vk::MiniCpmVkEncoder::load(mmproj_path.as_ref()) {
                    Ok(e) => return Ok(Self::MiniCpmVk(Box::new(e))),
                    Err(e) => eprintln!("ocak: Vulkan vision encoder unavailable ({e}); using the CPU encoder"),
                }
            }
            let e = crate::vision_minicpm::MiniCpmVisionEncoder::load(mmproj_path)?;
            return Ok(Self::MiniCpmCpu(Box::new(e)));
        }
        if probe.as_ref().is_some_and(crate::vision_qwen25::Qwen25VisionEncoder::is_qwen25) {
            drop(probe);
            #[cfg(feature = "vulkan")]
            if gpu {
                match crate::vision_qwen25_vk::Qwen25VkEncoder::load(mmproj_path.as_ref()) {
                    Ok(e) => return Ok(Self::Qwen25Vk(Box::new(e))),
                    Err(e) => eprintln!("ocak: Vulkan vision encoder unavailable ({e}); using the CPU encoder"),
                }
            }
            let e = crate::vision_qwen25::Qwen25VisionEncoder::load(mmproj_path)?;
            return Ok(Self::Qwen25Cpu(Box::new(e)));
        }
        let is_gemma = probe.is_some_and(|g| crate::vision_gemma::GemmaVisionEncoder::kind_of(&g).is_some());
        if is_gemma {
            #[cfg(feature = "vulkan")]
            if gpu {
                match crate::vision_gemma_vk::GemmaVkEncoder::load(mmproj_path.as_ref()) {
                    Ok(e) => return Ok(Self::GemmaVk(Box::new(e))),
                    // The Gemma 4 12B+ embedder has no transformer: it always runs on the CPU.
                    Err(EngineError::Unsupported(m)) if m.contains("gemma4uv") => {}
                    Err(e) => eprintln!("ocak: Vulkan vision encoder unavailable ({e}); using the CPU encoder"),
                }
            }
            let _ = gpu;
            return Ok(Self::GemmaCpu(Box::new(crate::vision_gemma::GemmaVisionEncoder::load(
                mmproj_path,
            )?)));
        }
        #[cfg(feature = "vulkan")]
        if gpu {
            match crate::vision_vk::Qwen3VlVkEncoder::load(mmproj_path.as_ref()) {
                Ok(e) => return Ok(Self::Vk(Box::new(e))),
                Err(e) => eprintln!("ocak: Vulkan vision encoder unavailable ({e}); using the CPU encoder"),
            }
        }
        let _ = gpu;
        Ok(Self::Cpu(Box::new(Qwen3VlEncoder::load(mmproj_path)?)))
    }

    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        match self {
            Self::Cpu(e) => e.encode(chw, h, w),
            #[cfg(feature = "vulkan")]
            Self::Vk(e) => or_on_cpu("vision", e.encode(chw, h, w), || e.cpu().encode(chw, h, w)),
            Self::GemmaCpu(e) => e.encode(chw, h, w),
            #[cfg(feature = "vulkan")]
            Self::GemmaVk(e) => or_on_cpu("vision", e.encode(chw, h, w), || e.cpu().encode(chw, h, w)),
            Self::MuseCpu(e) => e.encode(chw, h, w),
            #[cfg(feature = "vulkan")]
            Self::MuseVk(e) => or_on_cpu("vision", e.encode(chw, h, w), || e.cpu().encode(chw, h, w)),
            Self::MiniCpmCpu(_) => Err(EngineError::Unsupported("MiniCPM pictures go through `prepare`".into())),
            #[cfg(feature = "vulkan")]
            Self::MiniCpmVk(_) => Err(EngineError::Unsupported("MiniCPM pictures go through `prepare`".into())),
            Self::Qwen25Cpu(e) => e.encode(chw, h, w),
            #[cfg(feature = "vulkan")]
            Self::Qwen25Vk(e) => or_on_cpu("vision", e.encode(chw, h, w), || e.cpu().encode(chw, h, w)),
        }
    }

    /// Resizes and normalises interleaved RGB bytes the way this encoder's model expects (see `preprocess` and
    /// `vision_gemma::preprocess_gemma`); `max_tokens` caps the embeddings per image.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
        match self {
            Self::GemmaCpu(e) => crate::vision_gemma::preprocess_gemma(e, rgb, w, h, max_tokens),
            #[cfg(feature = "vulkan")]
            Self::GemmaVk(e) => crate::vision_gemma::preprocess_gemma(e.cpu(), rgb, w, h, max_tokens),
            Self::MuseCpu(e) => crate::vision_muse::preprocess_muse(e, rgb, w, h, max_tokens),
            #[cfg(feature = "vulkan")]
            Self::MuseVk(e) => crate::vision_muse::preprocess_muse(e.cpu(), rgb, w, h, max_tokens),
            Self::MiniCpmCpu(_) => Err(EngineError::Unsupported("MiniCPM pictures go through `prepare`".into())),
            #[cfg(feature = "vulkan")]
            Self::MiniCpmVk(_) => Err(EngineError::Unsupported("MiniCPM pictures go through `prepare`".into())),
            Self::Qwen25Cpu(e) => e.preprocess(rgb, w, h, max_tokens),
            #[cfg(feature = "vulkan")]
            Self::Qwen25Vk(e) => e.cpu().preprocess(rgb, w, h, max_tokens),
            _ => preprocess(rgb, w, h, max_tokens),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Cpu(_) | Self::GemmaCpu(_) | Self::MuseCpu(_) | Self::MiniCpmCpu(_) | Self::Qwen25Cpu(_) => "cpu",
            #[cfg(feature = "vulkan")]
            Self::Vk(_) | Self::GemmaVk(_) | Self::MuseVk(_) | Self::MiniCpmVk(_) | Self::Qwen25Vk(_) => "vulkan",
        }
    }
}

/// Image preprocessing of the Qwen-VL models as in their HF processor and llama.cpp: sides rounded to multiples of
/// `align` keeping the aspect ratio, 8 to `max_tokens` cells of that size, Pillow's bicubic resampling, then
/// `(x / 255 - mean) / std`. Returns planar `[3][h'][w']` floats and `(h', w')`.
pub(crate) fn preprocess_bicubic(
    rgb: &[u8],
    w: usize,
    h: usize,
    align: usize,
    max_tokens: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(Vec<f32>, usize, usize), EngineError> {
    if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err(EngineError::Unsupported("empty or malformed image".into()));
    }
    let (w2, h2) = smart_size(w, h, align, max_tokens);
    let resized;
    let px: &[u8] = if (w2, h2) == (w, h) {
        rgb
    } else {
        resized = crate::vision_gemma::resize_pillow(rgb, w, h, w2, h2, true);
        &resized
    };
    let mut chw = vec![0f32; 3 * h2 * w2];
    for (i, p) in px.chunks_exact(3).enumerate() {
        for c in 0..3 {
            chw[c * h2 * w2 + i] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    Ok((chw, h2, w2))
}

/// The `(width, height)` that `preprocess_bicubic` resizes to (`smart_resize` of the HF processors).
fn smart_size(w: usize, h: usize, align: usize, max_tokens: usize) -> (usize, usize) {
    let a = align as f64;
    let cell = (align * align) as f64;
    let (min_px, max_px) = (8.0 * cell, max_tokens.max(8) as f64 * cell);
    let area = w as f64 * h as f64;
    let sides = |f: &dyn Fn(f64) -> f64| ((f(w as f64) as usize).max(1) * align, (f(h as f64) as usize).max(1) * align);
    let (mut w2, mut h2) = sides(&|x| (x / a).round_ties_even());
    if (w2 * h2) as f64 > max_px {
        let beta = (area / max_px).sqrt();
        (w2, h2) = sides(&|x| (x / beta / a).floor());
    } else if ((w2 * h2) as f64) < min_px {
        let beta = (min_px / area).sqrt();
        (w2, h2) = sides(&|x| (x * beta / a).ceil());
    }
    // A very thin picture is one cell wide after rounding: shorten its long side.
    let cells = |side: usize| (max_px / (side * align) as f64) as usize * align;
    if (w2 * h2) as f64 > max_px {
        if w2 > h2 {
            w2 = cells(h2);
        } else {
            h2 = cells(w2);
        }
    }
    (w2, h2)
}

/// `preprocess_bicubic` for Qwen3-VL and the Qwen3.5 / Qwen4 family: cells of 32 pixels (patch 16 x merge 2), mean and
/// std 0.5. `rgb` is `h * w * 3` interleaved bytes.
pub fn preprocess(rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
    preprocess_bicubic(rgb, w, h, 32, max_tokens, [0.5; 3], [0.5; 3])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A very thin image stays within the token budget (the 32-pixel floor on the short side used to let the
    /// long side grow past it).
    #[test]
    fn preprocess_bounds_extreme_aspect_ratios() {
        for (w, h) in [(1usize, 40_000usize), (40_000, 1), (3, 100_000)] {
            let rgb = vec![128u8; w * h * 3];
            let (chw, h2, w2) = preprocess(&rgb, w, h, 512).unwrap();
            assert!(h2 * w2 <= 512 * 32 * 32, "{w}x{h} -> {w2}x{h2}");
            assert!(h2 % 32 == 0 && w2 % 32 == 0 && h2 >= 32 && w2 >= 32);
            assert_eq!(chw.len(), 3 * h2 * w2);
        }
        for (w, h) in [(1usize, 40_000usize), (40_000, 1), (3, 100_000), (1, 1)] {
            let (w2, h2) = smart_size(w, h, 28, 512);
            assert!(w2 * h2 <= 512 * 28 * 28 && w2 * h2 >= 8 * 28 * 28, "{w}x{h} -> {w2}x{h2}");
        }
        assert_eq!(smart_size(1000, 600, 28, 4096), (1008, 588));
        assert_eq!(smart_size(1000, 600, 28, 512), (812, 476));
        // An ordinary image keeps the size the unclamped rule gives.
        let (_, h2, w2) = preprocess(&vec![0u8; 1000 * 600 * 3], 1000, 600, 512).unwrap();
        assert_eq!((w2, h2), (928, 544));
    }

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

    /// The Vulkan encoder must reproduce the CPU one at every image size (diagnostic: set OCAK_MMPROJ to a projector).
    #[test]
    #[ignore = "needs a local mmproj (OCAK_MMPROJ) and a Vulkan GPU"]
    fn vulkan_encoder_matches_cpu_across_sizes() {
        let Ok(path) = std::env::var("OCAK_MMPROJ") else { return };
        let cpu = VisionEncoder::load(&path, false).unwrap();
        let vk = VisionEncoder::load(&path, true).unwrap();
        assert_eq!(vk.backend_name(), "vulkan");
        let sizes: Vec<(usize, usize)> = std::env::var("OCAK_SIZES")
            .map(|v| {
                v.split(',')
                    .filter_map(|p| p.split_once('x').map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap())))
                    .collect()
            })
            .unwrap_or_else(|_| vec![(320, 224), (640, 480), (960, 704), (1280, 768), (1536, 1152)]);
        for (w, h) in sizes {
            let mut chw = vec![0f32; 3 * h * w];
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                        chw[(c * h + y) * w + x] = ((fx * (3.0 + c as f32) * 6.0).sin() + (fy * (5.0 - c as f32) * 4.0).cos()) * 0.5;
                    }
                }
            }
            let a = cpu.encode(&chw, h, w).unwrap();
            let t0 = std::time::Instant::now();
            let b = vk.encode(&chw, h, w).unwrap();
            eprintln!("{w}x{h}: Vulkan encode {:.2} s", t0.elapsed().as_secs_f64());
            assert_eq!(a.main.len(), b.main.len());
            let (mut worst, mut first_bad) = (0f32, None);
            for (i, (ra, rb)) in a.main.iter().zip(&b.main).enumerate() {
                let num: f32 = ra.iter().zip(rb).map(|(x, y)| (x - y) * (x - y)).sum();
                let den: f32 = ra.iter().map(|x| x * x).sum::<f32>().max(1e-9);
                let rel = (num / den).sqrt();
                if rel > 0.05 && first_bad.is_none() {
                    first_bad = Some(i);
                }
                worst = worst.max(rel);
            }
            let mag = |e: &VisionEmbeds| e.main.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "{w}x{h}: {} tokens, worst relative error {worst:.4}, first bad token {first_bad:?}, max |cpu| {:.1}, max |vk| {:.1}",
                a.main.len(),
                mag(&a),
                mag(&b)
            );
        }
    }

    /// The Vulkan encoder must be deterministic: repeated runs after k blocks (OCAK_ENC_BLOCKS) on one image must be
    /// bit-identical. Diagnostic for an intermittent corruption (OCAK_MMPROJ, OCAK_SIZES, OCAK_REPS).
    #[test]
    #[ignore = "needs a local mmproj (OCAK_MMPROJ) and a Vulkan GPU"]
    fn vulkan_encoder_is_deterministic() {
        let Ok(path) = std::env::var("OCAK_MMPROJ") else { return };
        let vk = VisionEncoder::load(&path, true).unwrap();
        let reps: usize = std::env::var("OCAK_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
        let (w, h) = std::env::var("OCAK_SIZES")
            .ok()
            .and_then(|v| {
                v.split(',')
                    .next()
                    .and_then(|p| p.split_once('x').map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap())))
            })
            .unwrap_or((960usize, 768usize));
        let mut chw = vec![0f32; 3 * h * w];
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                    chw[(c * h + y) * w + x] = ((fx * (3.0 + c as f32) * 6.0).sin() + (fy * (5.0 - c as f32) * 4.0).cos()) * 0.5;
                }
            }
        }
        let list: Vec<usize> = std::env::var("OCAK_BLOCKS_LIST")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|_| vec![1, 2, 4, 8, 16, 27]);
        for blocks in list {
            // SAFETY: single-threaded test; the variable is read by the encoder on this thread.
            unsafe { std::env::set_var("OCAK_ENC_BLOCKS", blocks.to_string()) };
            let runs: Vec<Vec<u32>> = (0..reps)
                .map(|_| {
                    let e = vk.encode(&chw, h, w).unwrap();
                    e.main.iter().flatten().map(|v| v.to_bits()).collect()
                })
                .collect();
            let differ = runs.iter().filter(|r| **r != runs[0]).count();
            let nan = runs[0].iter().filter(|b| !f32::from_bits(**b).is_finite()).count();
            let fmax = runs[0]
                .iter()
                .map(|b| f32::from_bits(*b))
                .filter(|v| v.is_finite())
                .fold(0f32, |m, v| m.max(v.abs()));
            eprintln!("blocks={blocks}: {differ} of {reps} runs differ from the first, {nan} non-finite values in run 1, max finite |v| {fmax:.1}");
        }
    }

    /// Image requests through the continuous-batching slots (mixed with a text request) and through the
    /// single path with prompt-lookup speculation must give the same greedy text as the plain single path.
    #[test]
    fn image_slots_match_single_path() {
        let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = std::path::PathBuf::from(home).join("models/qwen3-vl-2b");
        let (model, mmproj) = (
            dir.join("Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
            dir.join("mmproj-Qwen3VL-2B-Instruct-F16.gguf"),
        );
        if !model.exists() || !mmproj.exists() {
            return;
        }
        let enc = VisionEncoder::load(&mmproj, true).unwrap();
        let mk = |red: bool| {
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
            let (chw, h, w) = preprocess(&rgb, w, h, 512).unwrap();
            std::sync::Arc::new(enc.encode(&chw, h, w).unwrap())
        };
        let (img_a, img_b) = (mk(true), mk(false));
        let req = |img: Option<&std::sync::Arc<VisionEmbeds>>, q: &str| GenRequest {
            prompt: format!(
                "<|im_start|>user\n{}{q}<|im_end|>\n<|im_start|>assistant\n",
                if img.is_some() {
                    "<|vision_start|><|image_pad|><|vision_end|>"
                } else {
                    ""
                }
            )
            .into(),
            parse_special: true,
            max_tokens: 28,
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
            images: img.into_iter().cloned().collect(),
            hiddens: None,
            call_tokens: None,
        };
        let q = "Name the shape and its color, then say the same sentence again.";
        for backend in [BackendKind::Vulkan, BackendKind::Hip] {
            let Ok(mut eng) = NativeEngine::load(
                &model,
                EngineOptions {
                    backend,
                    max_ctx: 2048,
                    kv_pages: 256,
                },
            ) else {
                continue;
            };
            if !eng.supports_multi_slot() {
                continue;
            }
            let reqs = [
                req(Some(&img_a), q),
                req(Some(&img_b), q),
                req(None, "Say hello in French."),
                req(Some(&img_a), q),
            ];
            let single: Vec<String> = reqs.iter().map(|r| eng.generate(r, |_, _| true).unwrap().text).collect();
            eng.clear_kv();
            let mut slots: Vec<_> = reqs.iter().map(|r| eng.open_slot(r.clone()).unwrap()).collect();
            while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
            let batched: Vec<String> = slots.into_iter().map(|s| eng.close_slot(s).text).collect();
            assert_eq!(single, batched, "{backend:?}: slots differ from the single path");
            eprintln!("image slots checked on {backend:?}: {single:?}");
            assert!(
                single[0].to_lowercase().contains("red") && single[1].to_lowercase().contains("blue"),
                "{single:?}"
            );
        }
    }
}
