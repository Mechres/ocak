//! The conformer speech encoder of NVIDIA Parakeet and Cohere Transcribe: log-mel frames, three strided convolutions
//! (8x fewer positions, 80 ms each) and blocks of half FFN, attention, GLU convolution, half FFN. Parakeet has LayerNorm,
//! SiLU FFNs and relative positions; Cohere has RMSNorm, SwiGLU FFNs, QK norm and rotary positions. A CPU version and a
//! Vulkan one that is checked against it.

use crate::asr::mel_filters;
use crate::audio_enc::{add, apply};
use crate::exec::EngineError;
use crate::vision_gemma::{Lin, LinW};
use ocak_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;
use std::sync::Arc;

/// Seconds per encoder position.
pub(crate) const FRAME_S: f32 = 0.08;
const HOP: usize = 160;

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("speech encoder: {}", m.into()))
}

pub(crate) fn f32s(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing {name}")))?;
    let v = g.try_tensor_to_f32(t).map_err(|e| EngineError::Gguf(e.to_string()))?;
    if v.len() != len {
        return Err(bad(format!("{name} has {} values, expected {len}", v.len())));
    }
    Ok(v)
}

fn opt(g: &GgufFile, name: &str, len: usize) -> Result<Option<Vec<f32>>, EngineError> {
    g.tensor(name).map(|_| f32s(g, name, len)).transpose()
}

/// `audio_enc::lin` that also takes a pointwise convolution (`[1, k, m]`) as a matrix.
fn lin(g: &GgufFile, base: &str, k: usize, m: usize) -> Result<Lin, EngineError> {
    let mut l = Lin::load(g, base, false)?;
    if let LinW::Gguf(t) = &mut l.w {
        if t.ne[0] == 1 {
            t.ne = [t.ne[1], t.ne[2], t.ne[3], 1];
        }
    }
    crate::audio_enc::check_lin(g, &l, base, k, m)?;
    Ok(l)
}

/// Log-mel frames as NeMo computes them (pre-emphasis, 25 ms windows every 10 ms, each band normalized over the
/// recording): `[frames][n_mel]` and the number of frames.
pub(crate) fn log_mel(samples: &[f32], n_mel: usize) -> (Vec<f32>, usize) {
    const N: usize = 512;
    const WIN: usize = 400;
    const BINS: usize = N / 2 + 1;
    let n = samples.len() / HOP;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let x: Vec<f32> = (0..samples.len())
        .map(|i| if i == 0 { samples[0] } else { samples[i] - 0.97 * samples[i - 1] })
        .collect();
    let tau = 2.0 * std::f64::consts::PI;
    let hann: Vec<f32> = (0..WIN)
        .map(|i| (0.5 - 0.5 * (tau * i as f64 / (WIN - 1) as f64).cos()) as f32)
        .collect();
    let tw: Vec<(f32, f32)> = (0..N / 2)
        .map(|i| {
            let a = -tau * i as f64 / N as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .collect();
    let fb = mel_filters(n_mel, N);
    // First and last bin of each band.
    let span: Vec<(usize, usize)> = fb
        .chunks_exact(BINS)
        .map(|r| {
            let a = r.iter().position(|v| *v > 0.0).unwrap_or(0);
            (a, r.iter().rposition(|v| *v > 0.0).map_or(a, |b| b + 1))
        })
        .collect();
    let mut mel = vec![0f32; n * n_mel];
    mel.par_chunks_mut(n_mel).enumerate().for_each(|(f, out)| {
        // The window is centred on sample `f * HOP`; outside the recording is silence.
        let mut c = [(0f32, 0f32); N];
        for (i, h) in hann.iter().enumerate() {
            if let Some(v) = (f * HOP + i).checked_sub(WIN / 2).and_then(|p| x.get(p)) {
                let at = (N - WIN) / 2 + i;
                c[(at as u32).reverse_bits() as usize >> (32 - N.trailing_zeros())].0 = v * h;
            }
        }
        let mut half = 1;
        while half < N {
            for s in (0..N).step_by(2 * half) {
                for j in 0..half {
                    let (wr, wi) = tw[j * (N / 2 / half)];
                    let (a, b) = (c[s + j], c[s + j + half]);
                    let t = (b.0 * wr - b.1 * wi, b.0 * wi + b.1 * wr);
                    c[s + j] = (a.0 + t.0, a.1 + t.1);
                    c[s + j + half] = (a.0 - t.0, a.1 - t.1);
                }
            }
            half *= 2;
        }
        for (m, o) in out.iter_mut().enumerate() {
            let (a, b) = span[m];
            let e: f32 = (a..b).map(|k| fb[m * BINS + k] * (c[k].0 * c[k].0 + c[k].1 * c[k].1)).sum();
            *o = (e + 2f32.powi(-24)).ln();
        }
    });
    for m in 0..n_mel {
        let col = || (0..n).map(|f| mel[f * n_mel + m] as f64);
        let mean = col().sum::<f64>() / n as f64;
        let var = col().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
        let s = 1.0 / (var.sqrt() + 1e-5);
        for f in 0..n {
            mel[f * n_mel + m] = ((mel[f * n_mel + m] as f64 - mean) * s) as f32;
        }
    }
    (mel, n)
}

/// LayerNorm, or RMSNorm when there is no bias.
struct Norm {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
}

impl Norm {
    fn load(g: &GgufFile, base: &str, d: usize) -> Result<Self, EngineError> {
        Ok(Self {
            w: f32s(g, &format!("{base}.weight"), d)?,
            b: opt(g, &format!("{base}.bias"), d)?,
        })
    }

    fn rows(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let d = self.w.len();
        let mut y = vec![0f32; x.len()];
        y.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| match &self.b {
            Some(b) => o.copy_from_slice(&crate::asr::layer_norm(r, &self.w, b, eps)),
            None => {
                o.copy_from_slice(r);
                rms(o, &self.w, eps);
            }
        });
        y
    }
}

fn rms(x: &mut [f32], w: &[f32], eps: f32) {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    for (v, w) in x.iter_mut().zip(w) {
        *v *= s * w;
    }
}

struct Ffn {
    /// SwiGLU when present, else SiLU.
    gate: Option<Lin>,
    up: Lin,
    down: Lin,
}

enum Pos {
    /// Transformer-XL: a projection of the sinusoids, a content bias and a position bias.
    Relative { proj: Lin, u: Vec<f32>, v: Vec<f32> },
    /// Norms of the queries and keys, then rotary positions.
    Rotary { qn: Vec<f32>, kn: Vec<f32>, theta: f32 },
}

struct Block {
    n1: Norm,
    ff1: Ffn,
    na: Norm,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    pos: Pos,
    nc: Norm,
    pw1: Lin,
    /// Depthwise kernel `[d][taps]` and bias with the batch norm folded in.
    dw: Vec<f32>,
    dw_b: Vec<f32>,
    pw2: Lin,
    n2: Norm,
    ff2: Ffn,
    out: Option<Norm>,
}

pub(crate) struct Settings {
    pub n_layers: usize,
    pub d: usize,
    pub n_head: usize,
    pub d_ff: usize,
    pub taps: usize,
    pub channels: usize,
    pub n_mel: usize,
    pub eps: f32,
    /// SiLU between the strided convolutions, else ReLU.
    pub sub_silu: bool,
    /// Rotary positions with this base; None: relative positions.
    pub rope_theta: Option<f32>,
}

pub(crate) struct Conformer {
    g: Arc<GgufFile>,
    s: Settings,
    /// The strided convolutions: 3x3 kernels (rows padded to 32 for the first) and biases, and the two pointwise ones.
    conv0: (Vec<f32>, Vec<f32>),
    conv2: (Vec<f32>, Vec<f32>),
    conv3: (Vec<f32>, Vec<f32>),
    conv5: (Vec<f32>, Vec<f32>),
    conv6: (Vec<f32>, Vec<f32>),
    sub_out: Lin,
    blocks: Vec<Block>,
    #[cfg(feature = "vulkan")]
    gpu: Option<vk::Gpu>,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

impl Conformer {
    pub fn load(g: Arc<GgufFile>, s: Settings) -> Result<Self, EngineError> {
        let (d, ch, hd) = (s.d, s.channels, s.d / s.n_head.max(1));
        let sizes = [
            (d, 8192),
            (s.n_head, 64),
            (s.n_layers, 128),
            (s.d_ff, 65536),
            (s.taps, 63),
            (ch, 4096),
            (s.n_mel, 512),
        ];
        if sizes.iter().any(|(v, max)| !(1..=*max).contains(v))
            || !d.is_multiple_of(s.n_head)
            || !hd.is_multiple_of(32)
            || hd > 160
            || s.taps.is_multiple_of(2)
            || !s.n_mel.is_multiple_of(8)
            || !ch.is_multiple_of(32)
        {
            return Err(bad(format!(
                "{} blocks of width {d} with {} heads, kernel {}, {ch} channels",
                s.n_layers, s.n_head, s.taps
            )));
        }
        let conv = |i: usize, len: usize| -> Result<(Vec<f32>, Vec<f32>), EngineError> {
            let p = format!("enc.pre_encode.conv.{i}");
            Ok((f32s(&g, &format!("{p}.weight"), len)?, f32s(&g, &format!("{p}.bias"), ch)?))
        };
        let mut conv0 = conv(0, 9 * ch)?;
        let mut w = vec![0f32; 32 * ch];
        for (d, r) in w.chunks_exact_mut(32).zip(conv0.0.chunks_exact(9)) {
            d[..9].copy_from_slice(r);
        }
        conv0.0 = w;
        let ffn = |p: &str| -> Result<Ffn, EngineError> {
            if g.tensor(&format!("{p}.gate_proj.weight")).is_some() {
                return Ok(Ffn {
                    gate: Some(lin(&g, &format!("{p}.gate_proj"), d, s.d_ff)?),
                    up: lin(&g, &format!("{p}.up_proj"), d, s.d_ff)?,
                    down: lin(&g, &format!("{p}.down_proj"), s.d_ff, d)?,
                });
            }
            Ok(Ffn {
                gate: None,
                up: lin(&g, &format!("{p}.linear1"), d, s.d_ff)?,
                down: lin(&g, &format!("{p}.linear2"), s.d_ff, d)?,
            })
        };
        let blocks = (0..s.n_layers)
            .map(|i| {
                let p = |x: &str| format!("enc.blocks.{i}.{x}");
                let pos = match s.rope_theta {
                    Some(theta) => Pos::Rotary {
                        qn: f32s(&g, &p("attn.q_norm.weight"), hd)?,
                        kn: f32s(&g, &p("attn.k_norm.weight"), hd)?,
                        theta,
                    },
                    None => Pos::Relative {
                        proj: lin(&g, &p("attn.linear_pos"), d, d)?,
                        u: f32s(&g, &p("attn.pos_bias_u"), d)?,
                        v: f32s(&g, &p("attn.pos_bias_v"), d)?,
                    },
                };
                // y = (conv(x) + b - mean) / sqrt(var + eps) * bn_w + bn_b, as one kernel and one bias.
                let mut dw = f32s(&g, &p("conv.depthwise.weight"), s.taps * d)?;
                let mut dw_b = opt(&g, &p("conv.depthwise.bias"), d)?.unwrap_or_else(|| vec![0.0; d]);
                let bn = |x: &str| f32s(&g, &p(&format!("conv.bn.{x}")), d);
                let (bw, bb, mean, var) = (bn("weight")?, bn("bias")?, bn("running_mean")?, bn("running_var")?);
                for c in 0..d {
                    let f = bw[c] / (var[c] + 1e-5).sqrt();
                    dw[c * s.taps..(c + 1) * s.taps].iter_mut().for_each(|w| *w *= f);
                    dw_b[c] = (dw_b[c] - mean[c]) * f + bb[c];
                }
                Ok(Block {
                    n1: Norm::load(&g, &p("norm_ff1"), d)?,
                    ff1: ffn(&p("ff1"))?,
                    na: Norm::load(&g, &p("norm_attn"), d)?,
                    q: lin(&g, &p("attn.linear_q"), d, d)?,
                    k: lin(&g, &p("attn.linear_k"), d, d)?,
                    v: lin(&g, &p("attn.linear_v"), d, d)?,
                    o: lin(&g, &p("attn.linear_out"), d, d)?,
                    pos,
                    nc: Norm::load(&g, &p("norm_conv"), d)?,
                    pw1: lin(&g, &p("conv.pointwise1"), d, 2 * d)?,
                    dw,
                    dw_b,
                    pw2: lin(&g, &p("conv.pointwise2"), d, d)?,
                    n2: Norm::load(&g, &p("norm_ff2"), d)?,
                    ff2: ffn(&p("ff2"))?,
                    out: match g.tensor(&p("norm_out.weight")) {
                        Some(_) => Some(Norm::load(&g, &p("norm_out"), d)?),
                        None => None,
                    },
                })
            })
            .collect::<Result<_, EngineError>>()?;
        Ok(Self {
            conv0,
            conv2: conv(2, 9 * ch)?,
            conv3: conv(3, ch * ch)?,
            conv5: conv(5, 9 * ch)?,
            conv6: conv(6, ch * ch)?,
            sub_out: lin(&g, "enc.pre_encode.out", ch * s.n_mel.div_ceil(8), d)?,
            blocks,
            g,
            s,
            #[cfg(feature = "vulkan")]
            gpu: None,
        })
    }

    #[cfg(feature = "vulkan")]
    pub fn use_gpu(&mut self, ctx: &Arc<ocak_vk::VkContext>) -> Result<(), EngineError> {
        self.gpu = Some(vk::Gpu::new(ctx, self)?);
        Ok(())
    }

    /// Encodes 16 kHz samples: `[positions][d]` and the number of positions.
    pub fn encode(&self, samples: &[f32]) -> Result<(Vec<f32>, usize), EngineError> {
        let (mel, t) = log_mel(samples, self.s.n_mel);
        if t == 0 {
            return Ok((Vec::new(), 0));
        }
        #[cfg(feature = "vulkan")]
        if let Some(g) = &self.gpu {
            return g.run(self, &mel, t);
        }
        let (x, n) = self.subsample(&mel, t);
        Ok((self.run(x, n), n))
    }

    /// Mel frames `[t][n_mel]` to block inputs `[n][d]`.
    fn subsample(&self, mel: &[f32], t: usize) -> (Vec<f32>, usize) {
        let ch = self.s.channels;
        let act = |x: &mut [f32], b: &[f32]| {
            let silu_act = self.s.sub_silu;
            x.par_chunks_mut(ch).for_each(|r| {
                for (v, b) in r.iter_mut().zip(b) {
                    let y = *v + b;
                    *v = if silu_act { silu(y) } else { y.max(0.0) };
                }
            })
        };
        let point = |w: &[f32], x: &[f32], k: usize| {
            let rows = x.len() / k;
            let mut y = vec![0f32; rows * ch];
            ocak_cpu::gemv::gemm(GgmlType::F32, bytemuck::cast_slice(w), x, &mut y, k, ch, rows);
            y
        };
        let (mut h, mut w) = (t, self.s.n_mel);
        // Input coordinate `k` of a 3-wide window at output `o` (stride 2, padding 1).
        let at = |o: usize, k: usize, n: usize| (2 * o + k).checked_sub(1).filter(|v| *v < n);
        let (h2, w2) = (h.div_ceil(2), w.div_ceil(2));
        let mut u = vec![0f32; h2 * w2 * 32];
        u.par_chunks_mut(32).enumerate().for_each(|(i, row)| {
            for ky in 0..3 {
                for kx in 0..3 {
                    if let (Some(y), Some(x)) = (at(i / w2, ky, h), at(i % w2, kx, w)) {
                        row[ky * 3 + kx] = mel[y * w + x];
                    }
                }
            }
        });
        let mut x = point(&self.conv0.0, &u, 32);
        act(&mut x, &self.conv0.1);
        (h, w) = (h2, w2);
        for ((dw, dw_b), (pw, pw_b)) in [(&self.conv2, &self.conv3), (&self.conv5, &self.conv6)] {
            let (h2, w2) = (h.div_ceil(2), w.div_ceil(2));
            // [ky][kx][channel], so that the inner loop runs over channels.
            let mut kern = vec![0f32; 9 * ch];
            for c in 0..ch {
                for j in 0..9 {
                    kern[j * ch + c] = dw[c * 9 + j];
                }
            }
            let mut y = vec![0f32; h2 * w2 * ch];
            y.par_chunks_mut(ch).enumerate().for_each(|(i, row)| {
                row.copy_from_slice(dw_b);
                for ky in 0..3 {
                    for kx in 0..3 {
                        if let (Some(iy), Some(ix)) = (at(i / w2, ky, h), at(i % w2, kx, w)) {
                            let (src, k) = (&x[(iy * w + ix) * ch..][..ch], &kern[(ky * 3 + kx) * ch..][..ch]);
                            for ((o, s), k) in row.iter_mut().zip(src).zip(k) {
                                *o += s * k;
                            }
                        }
                    }
                }
            });
            x = point(pw, &y, ch);
            act(&mut x, pw_b);
            (h, w) = (h2, w2);
        }
        // Rows of [channel][frequency].
        let mut flat = vec![0f32; x.len()];
        flat.par_chunks_mut(w * ch).zip(x.par_chunks(w * ch)).for_each(|(o, r)| {
            for f in 0..w {
                for c in 0..ch {
                    o[c * w + f] = r[f * ch + c];
                }
            }
        });
        (apply(&self.sub_out, &self.g, &flat, h), h)
    }

    /// The sinusoids of relative positions `n - 1` down to `1 - n`: `[2n - 1][d]`.
    fn sinusoids(&self, n: usize) -> Vec<f32> {
        let d = self.s.d;
        let mut p = vec![0f32; (2 * n - 1) * d];
        p.par_chunks_mut(d).enumerate().for_each(|(i, r)| {
            let pos = (n as f32 - 1.0) - i as f32;
            for (k, v) in r.chunks_exact_mut(2).enumerate() {
                let a = pos * (-(2.0 * k as f32) * 10000f32.ln() / d as f32).exp();
                (v[0], v[1]) = (a.sin(), a.cos());
            }
        });
        p
    }

    fn ffn(&self, norm: &Norm, f: &Ffn, hid: &mut [f32], n: usize) {
        let xn = norm.rows(hid, self.s.eps);
        let mut up = apply(&f.up, &self.g, &xn, n);
        match &f.gate {
            Some(g) => {
                let gate = apply(g, &self.g, &xn, n);
                up.par_iter_mut().zip(&gate).for_each(|(u, g)| *u *= silu(*g));
            }
            None => up.par_iter_mut().for_each(|v| *v = silu(*v)),
        }
        for (h, o) in hid.iter_mut().zip(&apply(&f.down, &self.g, &up, n)) {
            *h += 0.5 * o;
        }
    }

    fn run(&self, mut hid: Vec<f32>, n: usize) -> Vec<f32> {
        let (d, taps, g, eps) = (self.s.d, self.s.taps, &self.g, self.s.eps);
        let sin = self.s.rope_theta.is_none().then(|| self.sinusoids(n));
        for b in &self.blocks {
            self.ffn(&b.n1, &b.ff1, &mut hid, n);
            let xn = b.na.rows(&hid, eps);
            let (mut q, mut k, v) = (apply(&b.q, g, &xn, n), apply(&b.k, g, &xn, n), apply(&b.v, g, &xn, n));
            let rel = match &b.pos {
                Pos::Rotary { qn, kn, theta } => {
                    norm_rope(&mut q, qn, d, *theta, eps);
                    norm_rope(&mut k, kn, d, *theta, eps);
                    None
                }
                Pos::Relative { proj, u, v } => {
                    let p = apply(proj, g, sin.as_deref().unwrap_or(&[]), 2 * n - 1);
                    Some((p, u, v))
                }
            };
            let rel = rel.as_ref().map(|(p, u, v)| (&p[..], &u[..], &v[..]));
            add(&mut hid, &apply(&b.o, g, &attention(&q, &k, &v, rel, n, d, self.s.n_head), n));

            let gl = apply(&b.pw1, g, &b.nc.rows(&hid, eps), n);
            let mut glu = vec![0f32; n * d];
            glu.par_chunks_mut(d).zip(gl.par_chunks(2 * d)).for_each(|(o, r)| {
                for c in 0..d {
                    o[c] = r[c] / (1.0 + (-r[d + c]).exp());
                }
            });
            let mut y = vec![0f32; n * d];
            y.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
                row.copy_from_slice(&b.dw_b);
                for j in 0..taps {
                    if let Some(s) = (t + j).checked_sub(taps / 2).filter(|s| *s < n) {
                        for (c, o) in row.iter_mut().enumerate() {
                            *o += glu[s * d + c] * b.dw[c * taps + j];
                        }
                    }
                }
                row.iter_mut().for_each(|v| *v = silu(*v));
            });
            add(&mut hid, &apply(&b.pw2, g, &y, n));

            self.ffn(&b.n2, &b.ff2, &mut hid, n);
            if let Some(o) = &b.out {
                hid = o.rows(&hid, eps);
            }
        }
        hid
    }
}

/// RMSNorm of every head, then rotary positions over the pairs `(i, i + head_dim / 2)`.
pub(crate) fn norm_rope(x: &mut [f32], w: &[f32], d: usize, theta: f32, eps: f32) {
    let hd = w.len();
    let half = hd / 2;
    let inv: Vec<f32> = (0..half).map(|i| theta.powf(-((2 * i) as f32) / hd as f32)).collect();
    x.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
        for h in row.chunks_exact_mut(hd) {
            rms(h, w, eps);
            for i in 0..half {
                let (s, c) = (t as f32 * inv[i]).sin_cos();
                let (a, b) = (h[i], h[i + half]);
                h[i] = a * c - b * s;
                h[i + half] = a * s + b * c;
            }
        }
    });
}

#[inline(always)]
fn axpy_impl(a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(a: f32, x: &[f32], y: &mut [f32]) {
    axpy_impl(a, x, y)
}

fn axpy(avx2: bool, a: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // Safety: `avx2` comes from `has_avx2`.
        return unsafe { axpy_avx2(a, x, y) };
    }
    let _ = avx2;
    axpy_impl(a, x, y)
}

/// Bidirectional attention over `n` rows. `rel` = (projected positions `[2n - 1][d]`, content bias, position bias): the
/// score of query `t` and key `s` is `(q + u) . k[s] + (q + v) . p[n - 1 - t + s]`.
fn attention(q: &[f32], k: &[f32], v: &[f32], rel: Option<(&[f32], &[f32], &[f32])>, n: usize, d: usize, n_head: usize) -> Vec<f32> {
    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    let avx2 = crate::audio_enc::has_avx2();
    // One row per channel, so that a query scores all keys of a channel at once.
    let turn = |x: &[f32]| {
        let rows = x.len() / d;
        let mut y = vec![0f32; x.len()];
        y.par_chunks_mut(rows).enumerate().for_each(|(c, o)| {
            for (s, v) in o.iter_mut().enumerate() {
                *v = x[s * d + c];
            }
        });
        y
    };
    let kt = turn(k);
    let pt = rel.map(|(p, _, _)| turn(p));
    let mut out = vec![0f32; n * d];
    out.par_chunks_mut(d).enumerate().for_each_init(
        || vec![0f32; n],
        |sc, (t, row)| {
            for h in 0..n_head {
                sc.fill(0.0);
                for c in h * hd..(h + 1) * hd {
                    let x = q[t * d + c];
                    let u = rel.map_or(0.0, |(_, u, _)| u[c]);
                    axpy(avx2, x + u, &kt[c * n..(c + 1) * n], sc);
                    if let (Some(p), Some((_, _, v))) = (&pt, rel) {
                        axpy(avx2, x + v[c], &p[c * (2 * n - 1) + n - 1 - t..][..n], sc);
                    }
                }
                let l = 1.0 / crate::audio_enc::exp_scaled(avx2, sc, scale);
                let o = &mut row[h * hd..(h + 1) * hd];
                for (s, w) in sc.iter().enumerate() {
                    axpy(avx2, w * l, &v[s * d + h * hd..s * d + (h + 1) * hd], o);
                }
            }
        },
    );
    out
}

#[cfg(feature = "vulkan")]
mod vk {
    use super::*;
    use crate::audio_enc::vk::{lin, PAD_ELEMS};
    use crate::vision_gemma_vk::{be, up_lin, up_vec, VLin};
    use ocak_vk::{Buffer, Recorder, VkContext};

    struct VNorm {
        w: Buffer,
        b: Option<Buffer>,
    }

    struct VFfn {
        /// SwiGLU: the gate, then `up`; SiLU: only `up`.
        gate: Option<VLin>,
        up: VLin,
        down: VLin,
    }

    struct VBlock {
        n1: VNorm,
        ff1: VFfn,
        na: VNorm,
        qkv: VLin,
        o: VLin,
        /// Relative: the projection and both biases. Rotary: both norms.
        proj: Option<VLin>,
        pos: Buffer,
        nc: VNorm,
        pw1: VLin,
        dw: Buffer,
        dw_b: Buffer,
        pw2: VLin,
        n2: VNorm,
        ff2: VFfn,
        out: Option<VNorm>,
    }

    /// The strided convolutions: kernels and biases in order, and the projection.
    struct Sub {
        w: [Buffer; 5],
        b: [Buffer; 5],
        zero: Buffer,
        out: VLin,
    }

    pub(super) struct Gpu {
        ctx: Arc<VkContext>,
        sub: Sub,
        blocks: Vec<VBlock>,
    }

    /// Working buffers of one run.
    struct Work {
        hid: Buffer,
        xn: Buffer,
        o: Buffer,
        attn: Buffer,
        qkv: Buffer,
        up: Buffer,
        gate: Buffer,
        pos: Buffer,
        n: u32,
        d: u32,
        eps: f32,
    }

    impl Work {
        fn norm(&self, rec: &mut Recorder<'_>, m: &VNorm, out: &Buffer) {
            match &m.b {
                Some(b) => rec.layernorm_rows(&self.hid, 0, &m.w, b, out, 0, self.d, self.n, self.eps),
                None => rec.rms_norm_batch(&self.hid, 0, &m.w, 0, out, 0, self.d, self.eps, self.n),
            }
            rec.barrier();
        }

        fn ffn(&self, rec: &mut Recorder<'_>, norm: &VNorm, f: &VFfn) {
            self.norm(rec, norm, &self.xn);
            lin(rec, &f.up, &self.xn, &self.up, 0, self.n, false);
            let m = self.n * f.up.m;
            match &f.gate {
                Some(g) => {
                    lin(rec, g, &self.xn, &self.gate, 0, self.n, false);
                    rec.swiglu(&self.gate, 0, &self.up, 0, &self.up, 0, m);
                }
                None => rec.mul_cols_act(&self.up, 0, None, m, 1, 1.0, true),
            }
            rec.barrier();
            lin(rec, &f.down, &self.up, &self.o, 0, self.n, false);
            rec.add_scaled(&self.hid, 0, &self.o, 0, self.n * self.d, 0.5);
            rec.barrier();
        }
    }

    impl Gpu {
        pub fn new(ctx: &Arc<VkContext>, e: &Conformer) -> Result<Self, EngineError> {
            let hd = (e.s.d / e.s.n_head) as u32;
            let widths = if e.s.rope_theta.is_some() {
                &Recorder::WIDE_HEADS[..]
            } else {
                &Recorder::REL_HEADS[..]
            };
            if !widths.contains(&hd) {
                return Err(bad(format!("no GPU kernel for heads of {hd} channels")));
            }
            let norm = |n: &Norm| -> Result<VNorm, EngineError> {
                Ok(VNorm {
                    w: up_vec(ctx, &n.w)?,
                    b: n.b.as_ref().map(|b| up_vec(ctx, b)).transpose()?,
                })
            };
            let one = |l: &Lin| up_lin(ctx, &e.g, &[l], false, false);
            let ffn = |f: &Ffn| -> Result<VFfn, EngineError> {
                Ok(VFfn {
                    gate: f.gate.as_ref().map(one).transpose()?,
                    up: one(&f.up)?,
                    down: one(&f.down)?,
                })
            };
            let blocks = e
                .blocks
                .iter()
                .map(|b| {
                    let (proj, pos) = match &b.pos {
                        Pos::Relative { proj, u, v } => (Some(one(proj)?), up_vec(ctx, &[&u[..], &v[..]].concat())?),
                        Pos::Rotary { qn, kn, .. } => (None, up_vec(ctx, &[&qn[..], &kn[..]].concat())?),
                    };
                    Ok(VBlock {
                        n1: norm(&b.n1)?,
                        ff1: ffn(&b.ff1)?,
                        na: norm(&b.na)?,
                        qkv: up_lin(ctx, &e.g, &[&b.q, &b.k, &b.v], false, false)?,
                        o: one(&b.o)?,
                        proj,
                        pos,
                        nc: norm(&b.nc)?,
                        pw1: one(&b.pw1)?,
                        dw: up_vec(ctx, &b.dw)?,
                        dw_b: up_vec(ctx, &b.dw_b)?,
                        pw2: one(&b.pw2)?,
                        n2: norm(&b.n2)?,
                        ff2: ffn(&b.ff2)?,
                        out: b.out.as_ref().map(norm).transpose()?,
                    })
                })
                .collect::<Result<_, EngineError>>()?;
            // The CPU's first kernel has its rows padded to 32.
            let k0: Vec<f32> = e.conv0.0.chunks_exact(32).flat_map(|r| &r[..9]).copied().collect();
            let up = |x: &[f32]| up_vec(ctx, x);
            Ok(Self {
                ctx: Arc::clone(ctx),
                sub: Sub {
                    w: [up(&k0)?, up(&e.conv2.0)?, up(&e.conv3.0)?, up(&e.conv5.0)?, up(&e.conv6.0)?],
                    b: [up(&e.conv0.1)?, up(&e.conv2.1)?, up(&e.conv3.1)?, up(&e.conv5.1)?, up(&e.conv6.1)?],
                    zero: up(&vec![0f32; e.s.channels])?,
                    out: one(&e.sub_out)?,
                },
                blocks,
            })
        }

        /// `Conformer::subsample` into `hid`.
        fn subsample(&self, e: &Conformer, mel: &[f32], t: usize, hid: &Buffer) -> Result<(), EngineError> {
            let (ctx, s, ch) = (&self.ctx, &self.sub, e.s.channels as u32);
            let act = if e.s.sub_silu { 2 } else { 1 };
            let half = |v: u32| v.div_ceil(2);
            let (h0, w0) = (t as u32, e.s.n_mel as u32);
            let (h1, w1) = (half(h0), half(w0));
            let (h2, w2) = (half(h1), half(w1));
            let (h3, w3) = (half(h2), half(w2));
            let mk = |n: u32| {
                ctx.create_device_buffer(((n as usize * e.s.channels + PAD_ELEMS) * 4) as u64)
                    .map_err(be)
            };
            let x0 = up_vec(ctx, mel)?;
            let (big, a, b) = (mk(h1 * w1)?, mk(h2 * w2)?, mk(h2 * w2)?);
            let mut rec = ctx.try_begin().map_err(be)?;
            rec.conv2d_s2(&x0, &s.zero, &big, &s.w[0], &s.zero, h0, w0, ch, 1, 0);
            rec.barrier();
            rec.conv2d_s2(&big, &s.b[0], &a, &s.w[1], &s.b[1], h1, w1, ch, ch, act);
            rec.barrier();
            rec.qmm(ocak_vk::WType::F32, &s.w[2], 0, &a, 0, &b, 0, ch, ch, h2 * w2);
            rec.barrier();
            rec.conv2d_s2(&b, &s.b[2], &a, &s.w[3], &s.b[3], h2, w2, ch, ch, act);
            rec.barrier();
            rec.qmm(ocak_vk::WType::F32, &s.w[4], 0, &a, 0, &b, 0, ch, ch, h3 * w3);
            rec.barrier();
            rec.conv2d_flat(&b, &s.b[4], &a, h3, w3, ch, act);
            rec.barrier();
            lin(&mut rec, &s.out, &a, hid, 0, h3, false);
            rec.finish_and_wait().map_err(be)
        }

        /// Mel frames `[t][n_mel]` to the encoder's output and its number of positions.
        pub fn run(&self, e: &Conformer, mel: &[f32], t: usize) -> Result<(Vec<f32>, usize), EngineError> {
            let (ctx, d, ff) = (&self.ctx, e.s.d, e.s.d_ff);
            let n = t.div_ceil(2).div_ceil(2).div_ceil(2);
            let hd = (d / e.s.n_head) as u32;
            let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
            let gated = e.blocks.iter().any(|b| b.ff1.gate.is_some() || b.ff2.gate.is_some());
            let sin = mk(if e.s.rope_theta.is_none() { (2 * n - 1) * d } else { 0 })?;
            let w = Work {
                hid: mk(n * d)?,
                xn: mk(n * d)?,
                o: mk(n * d)?,
                attn: mk(n * d)?,
                qkv: mk(n * 3 * d)?,
                up: mk(n * ff)?,
                gate: mk(if gated { n * ff } else { 0 })?,
                pos: mk(if e.s.rope_theta.is_none() { (2 * n - 1) * d } else { 0 })?,
                n: n as u32,
                d: d as u32,
                eps: e.s.eps,
            };
            self.subsample(e, mel, t, &w.hid)?;
            if e.s.rope_theta.is_none() {
                ctx.upload(&sin, 0, bytemuck::cast_slice(&e.sinusoids(n))).map_err(be)?;
            }
            let (nn, dd, heads) = (n as u32, d as u32, e.s.n_head as u32);
            let scale = 1.0 / (hd as f32).sqrt();
            // Submits stay short for slow GPUs: the driver kills jobs that run for seconds.
            let per_submit = if n > 512 { 2 } else { 4 };
            let mut out = vec![0f32; n * d];
            let last = self.blocks.len().div_ceil(per_submit).max(1) - 1;
            for (i, chunk) in self.blocks.chunks(per_submit).enumerate() {
                let mut rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(true);
                for b in chunk {
                    w.ffn(&mut rec, &b.n1, &b.ff1);

                    w.norm(&mut rec, &b.na, &w.xn);
                    lin(&mut rec, &b.qkv, &w.xn, &w.qkv, 0, nn, false);
                    match (&b.proj, e.s.rope_theta) {
                        (Some(p), _) => {
                            lin(&mut rec, p, &sin, &w.pos, 0, 2 * nn - 1, false);
                            rec.attention_rel(&w.qkv, &w.pos, &b.pos, &w.attn, nn, heads, hd, scale);
                        }
                        (None, theta) => {
                            rec.qk_norm_rope(&w.qkv, &b.pos, nn, heads, hd, e.s.eps, theta.unwrap_or(10000.0));
                            rec.barrier();
                            rec.attention_bidir_wide(&w.qkv, &w.attn, nn, heads, hd, scale);
                        }
                    }
                    rec.barrier();
                    lin(&mut rec, &b.o, &w.attn, &w.o, 0, nn, false);
                    rec.add(&w.hid, 0, &w.o, 0, nn * dd);
                    rec.barrier();

                    w.norm(&mut rec, &b.nc, &w.xn);
                    lin(&mut rec, &b.pw1, &w.xn, &w.qkv, 0, nn, false);
                    rec.conformer_conv(&w.qkv, &b.dw, &b.dw_b, &w.xn, nn, dd, e.s.taps as u32);
                    rec.barrier();
                    lin(&mut rec, &b.pw2, &w.xn, &w.o, 0, nn, false);
                    rec.add(&w.hid, 0, &w.o, 0, nn * dd);
                    rec.barrier();

                    w.ffn(&mut rec, &b.n2, &b.ff2);
                    if let Some(o) = &b.out {
                        w.norm(&mut rec, o, &w.xn);
                        rec.copy(&w.xn, 0, &w.hid, 0, nn * dd);
                        rec.barrier();
                    }
                }
                if i == last {
                    rec.finish_and_read(&mut [(&w.hid, 0, bytemuck::cast_slice_mut(&mut out))])
                        .map_err(be)?;
                } else {
                    rec.finish_and_wait().map_err(be)?;
                }
            }
            Ok((out, n))
        }
    }
}
