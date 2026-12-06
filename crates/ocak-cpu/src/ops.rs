//! Transformer elementwise ops and paged GQA attention on the CPU.
pub const PAGE: usize = 16;

pub fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let s = 1.0 / (ss + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * s * w[i];
    }
}

pub fn add(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// In-place normalized Sylvester Walsh-Hadamard transform over contiguous `block_size` chunks
/// (where `block_size` is a power of two). Symmetric orthogonal: `H^{-1} = H`.
pub fn fwht_inplace(x: &mut [f32], block_size: usize) {
    assert!(
        block_size.is_power_of_two() && x.len().is_multiple_of(block_size),
        "fwht block_size must be a power of two dividing the length"
    );
    let scale = 1.0 / (block_size as f32).sqrt();
    for blk in x.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let step = h * 2;
            let mut i = 0;
            while i < block_size {
                for j in 0..h {
                    let a = blk[i + j];
                    let b = blk[i + j + h];
                    blk[i + j] = a + b;
                    blk[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Forward PrismML Hadamard rotation: `H * (signs * x)`.
pub fn hadamard_forward(x: &mut [f32], signs: Option<&[f32]>, block_size: usize) {
    if let Some(s) = signs {
        for (v, &sg) in x.iter_mut().zip(s) {
            *v *= sg;
        }
    }
    fwht_inplace(x, block_size);
}

/// Inverse PrismML Hadamard rotation (for `token_embd.weight`): `signs * (H * x)`.
pub fn hadamard_inverse(x: &mut [f32], signs: Option<&[f32]>, block_size: usize) {
    fwht_inplace(x, block_size);
    if let Some(s) = signs {
        for (v, &sg) in x.iter_mut().zip(s) {
            *v *= sg;
        }
    }
}

/// GDN value-head permutation for `prism.hadamard.gdn_v_grouped`:
/// tiled `[rep, n_k_heads, head_dim]` -> grouped `[n_k_heads, rep, head_dim]`.
pub fn gdn_v_tiled_to_grouped(src: &[f32], dst: &mut [f32], n_k_heads: usize, n_v_heads: usize, head_dim: usize) {
    let rep = n_v_heads / n_k_heads;
    for r in 0..rep {
        for k in 0..n_k_heads {
            let src_h = r * n_k_heads + k;
            let dst_h = k * rep + r;
            dst[dst_h * head_dim..(dst_h + 1) * head_dim].copy_from_slice(&src[src_h * head_dim..(src_h + 1) * head_dim]);
        }
    }
}

/// Gated GELU (tanh form, Gemma): `out = gelu(gate) * up`.
pub fn geglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        let t = 0.797_884_6 * (g + 0.044715 * g * g * g);
        out[i] = 0.5 * g * (1.0 + t.tanh()) * up[i];
    }
}

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        out[i] = g / (1.0 + (-g).exp()) * up[i];
    }
}

/// Rotates the first `n_rot` dims of each head. mode 0: adjacent pairs, mode 1: split halves.
pub fn rope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, freq_base: f32, mode: u32) {
    rope_ext(v, None, n_heads, head_dim, n_rot, pos, freq_base, mode);
}

pub fn rope_ext(
    v: &mut [f32],
    factors: Option<&[f32]>,
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    pos: usize,
    freq_base: f32,
    mode: u32,
) {
    // The angle depends only on (pos, i): compute sin/cos once and apply it to every head.
    let half = n_rot / 2;
    // An extra trailing factor element is the cos/sin magnitude scale (LongRoPE attention factor).
    let mscale = factors.and_then(|f| f.get(half).copied()).unwrap_or(1.0);
    let sc: Vec<(f32, f32)> = (0..half)
        .map(|i| {
            let inv_f = factors.map(|f| 1.0 / f[i]).unwrap_or(1.0);
            let theta = pos as f32 * freq_base.powf(-2.0 * i as f32 / n_rot as f32) * inv_f;
            let (s, c) = theta.sin_cos();
            (s * mscale, c * mscale)
        })
        .collect();
    for h in 0..n_heads {
        let hv = &mut v[h * head_dim..(h + 1) * head_dim];
        for (i, &(s, c)) in sc.iter().enumerate() {
            let (a, b) = if mode == 0 { (2 * i, 2 * i + 1) } else { (i, i + half) };
            let (x0, x1) = (hv[a], hv[b]);
            hv[a] = x0 * c - x1 * s;
            hv[b] = x0 * s + x1 * c;
        }
    }
}

/// Interleaved multi-section RoPE (Qwen3-VL "IMROPE"), split-halves pairing (i, i + n_rot/2).
/// `pos` holds the (t, h, w, e) position ids; rotation pair `i` takes its angle from h when `i % 3 == 1`
/// (below `3 * sections[1]`), from w when `i % 3 == 2` (below `3 * sections[2]`), from t when `i % 3 == 0`
/// (below `3 * sections[0]`) and from e otherwise. With all four equal this is plain NEOX RoPE.
pub fn rope_imrope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: [i32; 4], sections: [usize; 4], freq_base: f32) {
    let sect_dims: usize = sections.iter().sum();
    let half = n_rot / 2;
    let cs: Vec<(f32, f32)> = (0..half)
        .map(|i| {
            let sector = i % sect_dims.max(1);
            let p = if sector % 3 == 1 && sector < 3 * sections[1] {
                pos[1]
            } else if sector % 3 == 2 && sector < 3 * sections[2] {
                pos[2]
            } else if sector.is_multiple_of(3) && sector < 3 * sections[0] {
                pos[0]
            } else {
                pos[3]
            };
            let theta = p as f32 * freq_base.powf(-2.0 * i as f32 / n_rot as f32);
            let (s, c) = theta.sin_cos();
            (c, s)
        })
        .collect();
    for h in 0..n_heads {
        let hv = &mut v[h * head_dim..(h + 1) * head_dim];
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (x0, x1) = (hv[i], hv[i + half]);
            hv[i] = x0 * c - x1 * s;
            hv[i + half] = x0 * s + x1 * c;
        }
    }
}

#[inline]
pub fn kv_index(page: usize, kv: usize, slot: usize, kv_dim: usize) -> usize {
    ((page * 2 + kv) * PAGE + slot) * kv_dim
}

/// Writes one token's K and V into the paged cache slot of `pos`. `layer_off` is in f32 elements.
pub fn kv_write(k: &[f32], v: &[f32], kv: &mut [f32], layer_off: usize, page_table: &[u32], pos: usize, kv_dim: usize) {
    let page = page_table[pos / PAGE] as usize;
    let slot = pos % PAGE;
    let ko = layer_off + kv_index(page, 0, slot, kv_dim);
    let vo = layer_off + kv_index(page, 1, slot, kv_dim);
    kv[ko..ko + kv_dim].copy_from_slice(&k[..kv_dim]);
    kv[vo..vo + kv_dim].copy_from_slice(&v[..kv_dim]);
}

/// Single-token GQA attention over keys 0..=pos.
pub fn attention(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
) {
    attention_swa(q, kv, layer_off, page_table, out, n_heads, n_kv_heads, head_dim, pos, 0);
}

pub fn attention_swa(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    sliding_window: usize,
) {
    attention_swa_cap(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        sliding_window,
        0.0,
    );
}

/// `attention_swa` with Gemma 2 attention-logit soft-capping: `cap * tanh(score / cap)` before the
/// softmax (`softcap == 0` disables it).
pub fn attention_swa_cap(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    sliding_window: usize,
    softcap: f32,
) {
    attention_swa_cap_vis(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        0,
        sliding_window,
        softcap,
    );
}

/// `attention_swa_cap` for the query at `pos` when the keys up to `vis_end - 1` are visible even ahead of it (the
/// tokens of one image on Gemma 3 and Gemma 4 12B+ attend to each other in both directions); `vis_end <= pos + 1`
/// is plain causal attention.
pub fn attention_swa_cap_vis(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let t_start = if sliding_window > 0 && pos >= sliding_window {
        pos + 1 - sliding_window
    } else {
        0
    };
    // Keys ahead of the query (bidirectional image tokens) are visible below `vis_end`, whatever the window.
    let t_last = pos.max(vis_end.saturating_sub(1));
    let mut scores = vec![0f32; t_last + 1];
    for h in 0..n_heads {
        let kvh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut mx = f32::NEG_INFINITY;
        for t in t_start..=t_last {
            let page = page_table[t / PAGE] as usize;
            let o = layer_off + kv_index(page, 0, t % PAGE, kv_dim) + kvh * head_dim;
            let kk = &kv[o..o + head_dim];
            let mut s: f32 = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale;
            if softcap > 0.0 {
                s = softcap * (s / softcap).tanh();
            }
            scores[t] = s;
            mx = mx.max(s);
        }
        let mut sum = 0f32;
        for s in scores[t_start..=t_last].iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in t_start..=t_last {
            let page = page_table[t / PAGE] as usize;
            let o = layer_off + kv_index(page, 1, t % PAGE, kv_dim) + kvh * head_dim;
            let w = scores[t] / sum;
            for d in 0..head_dim {
                oh[d] += w * kv[o + d];
            }
        }
    }
}

pub fn rms_norm_heads(x: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let sl = &mut x[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = sl.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let sc = 1.0 / (ss + eps).sqrt();
        for d in 0..head_dim {
            sl[d] = sl[d] * sc * w[d];
        }
    }
}

/// LFM2 ShortConv: bcx has [B (E), C (E), X (E)]; state has [E, d_conv] where d_conv = l_cache - 1;
/// conv_w has [E, l_cache] (ne[0] = l_cache contiguous per channel).
pub fn shortconv_step(bcx: &[f32], conv_w: &[f32], state: &mut [f32], out: &mut [f32], n_embd: usize, l_cache: usize) {
    if l_cache == 0 {
        out[..n_embd].fill(0.0);
        return;
    }
    let d_conv = l_cache - 1;
    let b = &bcx[0..n_embd];
    let c = &bcx[n_embd..2 * n_embd];
    let x = &bcx[2 * n_embd..3 * n_embd];
    for e in 0..n_embd {
        let bx_cur = b[e] * x[e];
        let w = &conv_w[e * l_cache..(e + 1) * l_cache];
        let mut acc = bx_cur * w[d_conv];
        if d_conv > 0 {
            let st = &mut state[e * d_conv..(e + 1) * d_conv];
            for t in 0..d_conv {
                acc += st[t] * w[t];
            }
            for t in 0..d_conv - 1 {
                st[t] = st[t + 1];
            }
            st[d_conv - 1] = bx_cur;
        }
        out[e] = c[e] * acc;
    }
}

/// Qwen3.5 SSM causal depthwise 1D conv + SiLU over `channels` channels, kernel size `k_conv` (4).
pub fn ssm_conv_silu(x: &[f32], conv_w: &[f32], state: &mut [f32], out: &mut [f32], channels: usize, k_conv: usize) {
    assert!(k_conv >= 2, "ssm_conv_silu needs k_conv >= 2");
    let d_conv = k_conv - 1;
    for ch in 0..channels {
        let st = &mut state[ch * d_conv..(ch + 1) * d_conv];
        let w = &conv_w[ch * k_conv..(ch + 1) * k_conv];
        let mut acc = 0f32;
        for t in 0..d_conv {
            acc += st[t] * w[t];
        }
        acc += x[ch] * w[d_conv];
        for t in 0..d_conv - 1 {
            st[t] = st[t + 1];
        }
        st[d_conv - 1] = x[ch];
        out[ch] = acc / (1.0 + (-acc).exp());
    }
}

/// Qwen3.5 Gated DeltaNet autoregressive step.
/// `qkv` = [Q (n_k_heads*dk), K (n_k_heads*dk), V (n_v_heads*dv)], dk == dv == head_dim.
/// `state` = [n_v_heads, dv, dk] (row j = v_dim, col i = k_dim).
pub fn deltanet_step(
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let k_total = n_k_heads * head_dim;
    let q_all = &qkv[0..k_total];
    let k_all = &qkv[k_total..2 * k_total];
    let v_all = &qkv[2 * k_total..2 * k_total + n_v_heads * head_dim];
    let q_scale = 1.0 / (head_dim as f32).sqrt();

    let mut q_norm = vec![0f32; head_dim];
    let mut k_norm = vec![0f32; head_dim];
    for h in 0..n_v_heads {
        let kh = h % n_k_heads;
        let qh = &q_all[kh * head_dim..(kh + 1) * head_dim];
        let kh_v = &k_all[kh * head_dim..(kh + 1) * head_dim];
        let q_inv = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt() * q_scale;
        let k_inv = 1.0 / (kh_v.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
        for i in 0..head_dim {
            q_norm[i] = qh[i] * q_inv;
            k_norm[i] = kh_v[i] * k_inv;
        }
        let ab = alpha[h] + dt_bias[h];
        let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
        let g = (sp * ssm_a[h]).exp();
        let b = 1.0 / (1.0 + (-beta[h]).exp());

        let sh = &mut state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
        let vh = &v_all[h * head_dim..(h + 1) * head_dim];
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        for j in 0..head_dim {
            let row = &mut sh[j * head_dim..(j + 1) * head_dim];
            let mut sk = 0f32;
            for i in 0..head_dim {
                row[i] *= g;
                sk += row[i] * k_norm[i];
            }
            let dj = (vh[j] - sk) * b;
            let mut o_j = 0f32;
            for i in 0..head_dim {
                row[i] += k_norm[i] * dj;
                o_j += row[i] * q_norm[i];
            }
            oh[j] = o_j;
        }
    }
}

pub fn gated_rms_norm_heads(x: &[f32], w: &[f32], z: &[f32], out: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let base = h * head_dim;
        let ss: f32 = x[base..base + head_dim].iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let sc = 1.0 / (ss + eps).sqrt();
        for d in 0..head_dim {
            let zv = z[base + d];
            let silu = zv / (1.0 + (-zv).exp());
            out[base + d] = x[base + d] * sc * w[d] * silu;
        }
    }
}

pub fn mul_head_sigmoid_inplace(x: &mut [f32], gate: &[f32], n_heads: usize, head_dim: usize) {
    for h in 0..n_heads {
        let s = 1.0 / (1.0 + (-gate[h]).exp());
        for d in 0..head_dim {
            x[h * head_dim + d] *= s;
        }
    }
}

pub fn mul_sigmoid_inplace(x: &mut [f32], gate: &[f32]) {
    for (a, &g) in x.iter_mut().zip(gate) {
        *a *= 1.0 / (1.0 + (-g).exp());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn imrope_with_equal_positions_is_plain_neox_rope() {
        let (heads, hd) = (2usize, 128usize);
        let v: Vec<f32> = (0..heads * hd).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let (mut a, mut b) = (v.clone(), v.clone());
        rope_ext(&mut a, None, heads, hd, hd, 1234, 5e6, 1);
        rope_imrope(&mut b, heads, hd, hd, [1234; 4], [24, 20, 20, 0], 5e6);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6);
        }
        // An image token (e = 0) leaves the last interleaved pairs unrotated, and h/w differ from t.
        let mut c = v.clone();
        rope_imrope(&mut c, heads, hd, hd, [10, 13, 17, 0], [24, 20, 20, 0], 5e6);
        assert!(c.iter().zip(&v).any(|(x, y)| (x - y).abs() > 1e-3));
        assert_eq!(c[61], v[61]); // pair 61 uses e = 0
    }

    use super::*;
    #[test]
    fn rms_norm_unit() {
        let x = [3.0f32, 4.0];
        let mut o = [0.0; 2];
        rms_norm(&x, &[1.0, 1.0], &mut o, 0.0);
        let r = (12.5f32).sqrt();
        assert!((o[0] - 3.0 / r).abs() < 1e-6 && (o[1] - 4.0 / r).abs() < 1e-6);
    }
    #[test]
    fn rope_pos0_identity_and_norm_preserved() {
        let mut v: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.5).collect();
        let orig = v.clone();
        rope(&mut v, 2, 8, 8, 0, 10000.0, 0);
        assert_eq!(v, orig);
        rope(&mut v, 2, 8, 6, 5, 10000.0, 1);
        let n0: f32 = orig.iter().map(|a| a * a).sum();
        let n1: f32 = v.iter().map(|a| a * a).sum();
        assert!((n0 - n1).abs() < 1e-4);
        assert_eq!(v[6], orig[6]); // dims beyond n_rot untouched
    }
    #[test]
    fn attention_single_key_returns_value() {
        let (nh, nkv, hd) = (4, 2, 4);
        let kv_dim = nkv * hd;
        let mut kv = vec![0f32; 2 * 2 * PAGE * kv_dim * 3];
        let k: Vec<f32> = (0..kv_dim).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| 10.0 + i as f32).collect();
        let pt = [2u32];
        kv_write(&k, &v, &mut kv, 0, &pt, 0, kv_dim);
        let q = vec![1.0f32; nh * hd];
        let mut out = vec![0f32; nh * hd];
        attention(&q, &kv, 0, &pt, &mut out, nh, nkv, hd, 0);
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            for d in 0..hd {
                assert!((out[h * hd + d] - v[kvh * hd + d]).abs() < 1e-6);
            }
        }
    }
}
