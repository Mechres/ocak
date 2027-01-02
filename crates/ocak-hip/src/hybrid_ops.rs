//! Hybrid recurrent/gated HIP kernels for `LFM2`, `LFM3`, and `Qwen3.5`:
//! `shortconv_step`, `ssm_conv_silu`, `deltanet_step`, `gated_rms_norm`,
//! `split_qg`, `mul_sigmoid`, `mul_head_sigmoid`, and `rope_ext` (with `rope_freqs`).
#![allow(clippy::too_many_arguments)]
use crate::ffi::HipError;
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use std::ffi::c_void;
use std::sync::Arc;

pub const HYBRID_OPS_SRC: &str = r#"
// ---------------------------------------------------------------------------
// Packed Q8 KV cache helpers, identical to ocak-hip dense_ops (and ocak-vk):
// 16 pairs (32 values) per block = 8 int8 data u32 words + 1 f32 scale word.
// ---------------------------------------------------------------------------
// KV modes (the `q8` kernel argument): 0 packed FP16, 1 Q8 (9-word blocks), 2 K8+V4 (K 9 words, V 5 words),
// 3 Q4 (5 and 5). A 4-bit block is 4 data words of 8 nibbles (value i of the block in bits 4*(i%8) of word i/8, stored
// q + 8, q in [-8, 7]) plus the f32 scale (may be negative), identical to ocak-vk's layout. A page holds 16 K rows then 16 V
// rows, which differ in width when only V is 4-bit.
__device__ __forceinline__ u32 kv_k_four(u32 mode) { return (mode >= 3u) ? 1u : 0u; }
__device__ __forceinline__ u32 kv_v_four(u32 mode) { return (mode == 4u) ? 2u : ((mode >= 2u) ? 1u : 0u); }
struct KvGeo {
    u32 hwk;  // words per KV head in the K plane
    u32 hwv;  // words per KV head in the V plane
    u64 rsk;  // words per K row (all KV heads)
    u64 rsv;  // words per V row
};
__device__ __forceinline__ KvGeo kv_geo(u32 pairs, u32 nkv, u32 mode) {
    KvGeo g;
    u32 blocks = (pairs + 15u) / 16u;
    u32 vf = kv_v_four(mode);
    g.hwk = (mode == 0u) ? pairs : blocks * (kv_k_four(mode) ? 5u : 9u);
    g.hwv = (mode == 0u) ? pairs : blocks * ((vf == 2u) ? 3u : ((vf == 1u) ? 5u : 9u));
    g.rsk = (u64)nkv * g.hwk;
    g.rsv = (u64)nkv * g.hwv;
    return g;
}
__device__ __forceinline__ u64 kv_k_base(KvGeo g, u32 page, u32 slot, u32 kvh) {
    return (u64)page * 16u * (g.rsk + g.rsv) + (u64)slot * g.rsk + (u64)kvh * g.hwk;
}
__device__ __forceinline__ u64 kv_v_base(KvGeo g, u32 page, u32 slot, u32 kvh) {
    return (u64)page * 16u * (g.rsk + g.rsv) + 16u * g.rsk + (u64)slot * g.rsv + (u64)kvh * g.hwv;
}

// Returns a packed f16x2 word for one (decoded) K/V pair; `four` selects the plane's 4-bit block format.
__device__ __forceinline__ u32 kv_load_f16x2(const u32* __restrict__ kv, u64 base, u32 pair, u32 q8, u32 four) {
    if (q8 == 0u) return kv[base + pair];
    if (four == 2u) {
        u64 blk = base + (u64)(pair >> 4u) * 3u;
        u32 sub = pair & 15u;
        u32 b = (kv[blk + (sub >> 3u)] >> (4u * (sub & 7u))) & 15u;
        float d = __uint_as_float(kv[blk + 2u]);
        return pack_f16x2(((float)(b & 3u) - 1.5f) * d, ((float)(b >> 2u) - 1.5f) * d);
    }
    if (four != 0u) {
        u64 blk = base + (u64)(pair >> 4u) * 5u;
        u32 b = (kv[blk + ((pair & 15u) >> 2u)] >> (8u * (pair & 3u))) & 0xFFu;
        float d = __uint_as_float(kv[blk + 4u]);
        return pack_f16x2((float)((i32)(b & 15u) - 8) * d, (float)((i32)(b >> 4u) - 8) * d);
    }
    u64 blk = base + (u64)(pair >> 4u) * 9u;
    u32 w = kv[blk + ((pair & 15u) >> 1u)];
    float d = __uint_as_float(kv[blk + 8u]);
    float q0 = (float)(i8)(u8)(w & 0xFFu) * d;
    float q1 = (float)(i8)(u8)((w >> 8) & 0xFFu) * d;
    float q2 = (float)(i8)(u8)((w >> 16) & 0xFFu) * d;
    float q3 = (float)(i8)(u8)(w >> 24) * d;
    return ((pair & 1u) == 0u) ? pack_f16x2(q0, q1) : pack_f16x2(q2, q3);
}

__device__ __forceinline__ void kv_store_word(
    u32* __restrict__ kv, u64 base, u32 widx,
    const float* __restrict__ row, u32 nvals, u32 q8
) {
    if (q8 == 0u) {
        kv[base + widx] = pack_f16x2(row[2u * widx], row[2u * widx + 1u]);
        return;
    }
    u32 blk = widx / 9u;
    u32 wi = widx - blk * 9u;
    u32 b0 = blk * 32u;
    float amax = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 32u; j++) {
        u32 idx = b0 + j;
        float v = (idx < nvals) ? fabsf(row[idx]) : 0.0f;
        amax = fmaxf(amax, v);
    }
    float d = fmaxf(amax / 127.0f, 1e-20f);
    u64 dst = base + widx;
    if (wi == 8u) {
        kv[dst] = (u32)__float_as_int(d);
    } else {
        u32 idx = b0 + wi * 4u;
        u32 word = 0u;
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            float v = (idx + k < nvals) ? row[idx + k] : 0.0f;
            i32 q = __float2int_rn(v / d);
            q = min(127, max(-127, q));
            word |= ((u32)q & 0xFFu) << (8u * k);
        }
        kv[dst] = word;
    }
}

// One Q8 block per invocation: 32 source values -> 8 int8 data words + f32 scale.
// Same byte order / scale bits as kv_store_word and ocak-vk kv_write.comp.
__device__ __forceinline__ void kv_store_block(
    u32* __restrict__ kv, u64 base, u32 blk,
    const float* __restrict__ row, u32 nvals, u32 four
) {
    float v[32];
    #pragma unroll
    for (u32 j = 0u; j < 32u; j++) {
        u32 idx = blk * 32u + j;
        v[j] = (idx < nvals) ? row[idx] : 0.0f;
    }
    float amax = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 32u; j++) {
        amax = fmaxf(amax, fabsf(v[j]));
    }
    if (four == 2u) {
        float ss = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 32u; j++) {
            ss += v[j] * v[j];
        }
        float rms = sqrtf(ss / 32.0f);
        float d2 = fmaxf(rms * 0.9957f, 1e-20f);
        u64 dst2 = base + (u64)blk * 3u;
        kv[dst2 + 2u] = (u32)__float_as_int(d2);
        #pragma unroll
        for (u32 w = 0u; w < 2u; w++) {
            u32 word = 0u;
            #pragma unroll
            for (u32 k = 0u; k < 16u; k++) {
                float qf = floorf(v[w * 16u + k] / d2 + 2.0f);
                u32 q = (u32)fminf(3.0f, fmaxf(0.0f, qf));
                word |= (q & 3u) << (2u * k);
            }
            kv[dst2 + w] = word;
        }
        return;
    }
    if (four != 0u) {
        // The largest value sits at -7 or -8, whichever leaves the smaller error with its least-squares scale (as in
        // ocak-vk's kv_write.comp).
        float m = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 32u; j++) {
            if (fabsf(v[j]) == amax) m = v[j];
        }
        float best = 0.0f, id4 = 0.0f, d4 = 1e-20f;
        if (amax > 1e-18f) {
            for (u32 c = 0u; c < 2u; c++) {
                float ic = -(7.0f + (float)c) / m;
                float xq = 0.0f, qq = 0.0f;
                #pragma unroll
                for (u32 j = 0u; j < 32u; j++) {
                    float q = fminf(7.0f, fmaxf(-8.0f, rintf(v[j] * ic)));
                    xq += v[j] * q;
                    qq += q * q;
                }
                if (qq > 0.0f && xq * xq > best * qq) {
                    best = xq * xq / qq;
                    id4 = ic;
                    d4 = xq / qq;
                }
            }
        }
        u64 dst4 = base + (u64)blk * 5u;
        kv[dst4 + 4u] = (u32)__float_as_int(d4);
        #pragma unroll
        for (u32 w = 0u; w < 4u; w++) {
            u32 word = 0u;
            #pragma unroll
            for (u32 k = 0u; k < 8u; k++) {
                i32 q = __float2int_rn(v[w * 8u + k] * id4);
                q = min(7, max(-8, q));
                word |= (u32)(q + 8) << (4u * k);
            }
            kv[dst4 + w] = word;
        }
        return;
    }
    float d = fmaxf(amax / 127.0f, 1e-20f);
    u64 dst = base + (u64)blk * 9u;
    kv[dst + 8u] = (u32)__float_as_int(d);
    #pragma unroll
    for (u32 w = 0u; w < 8u; w++) {
        u32 word = 0u;
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            i32 q = __float2int_rn(v[w * 4u + k] / d);
            q = min(127, max(-127, q));
            word |= ((u32)q & 0xFFu) << (8u * k);
        }
        kv[dst + w] = word;
    }
}

// ---------------------------------------------------------------------------
// 1. LFM2 / LFM3 ShortConv: o = c * conv(b * x), state in registers across batch
// ---------------------------------------------------------------------------
#define MAXD 8u

extern "C" __global__ __launch_bounds__(256)
void shortconv_step_f32(
    const float* __restrict__ bcx,
    const float* __restrict__ cw,
    float* __restrict__ st,
    float* __restrict__ o,
    u32 n_embd,
    u32 l_cache,
    u32 batch
) {
    u32 e = blockIdx.x * 256u + threadIdx.x;
    if (e >= n_embd) return;
    u32 d_conv = l_cache - 1u;
    u32 sb = e * d_conv;
    u32 wb = e * l_cache;
    float h[MAXD];
    float w[MAXD + 1u];
    #pragma unroll
    for (u32 t = 0u; t < MAXD; t++) h[t] = (t < d_conv) ? st[sb + t] : 0.0f;
    #pragma unroll
    for (u32 t = 0u; t <= MAXD; t++) w[t] = (t <= d_conv) ? cw[wb + t] : 0.0f;

    for (u32 ti = 0u; ti < batch; ti++) {
        u64 bo = (u64)ti * 3u * n_embd;
        float bx = bcx[bo + e] * bcx[bo + 2u * n_embd + e];
        float c = bcx[bo + n_embd + e];
        float acc = bx * w[d_conv];
        #pragma unroll
        for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) acc = __fmaf_rn(h[t], w[t], acc);
        #pragma unroll
        for (u32 t = 0u; t + 1u < MAXD; t++) if (t + 1u < d_conv) h[t] = h[t + 1u];
        #pragma unroll
        for (u32 t = 0u; t < MAXD; t++) if (t == d_conv - 1u) h[t] = bx;
        o[(u64)ti * n_embd + e] = c * acc;
    }
    #pragma unroll
    for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) st[sb + t] = h[t];
}

// 1-token ShortConv + fused Q8 activation quantize (1 warp per 32-ch block, 8 blocks/WG).
extern "C" __global__ __launch_bounds__(256)
void shortconv_step_q8_f32(
    const float* __restrict__ bcx,
    const float* __restrict__ cw,
    float* __restrict__ st,
    float* __restrict__ o,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_embd,
    u32 l_cache
) {
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    if (blk >= ((n_embd + 31u) >> 5)) return;
    u32 e = blk * 32u + lane;
    float v = 0.0f;
    if (e < n_embd) {
        u32 d_conv = l_cache - 1u;
        u32 sb = e * d_conv;
        u32 wb = e * l_cache;
        float bx = bcx[e] * bcx[2u * n_embd + e];
        float c = bcx[n_embd + e];
        float acc = bx * cw[wb + d_conv];
        for (u32 t = 0u; t < d_conv; t++) acc = __fmaf_rn(st[sb + t], cw[wb + t], acc);
        for (u32 t = 0u; t + 1u < d_conv; t++) st[sb + t] = st[sb + t + 1u];
        st[sb + d_conv - 1u] = bx;
        v = c * acc;
        o[e] = v;
    }
    warp_quant_q8_block(v, lane, blk, xq, xsc);
}

// ---------------------------------------------------------------------------
// 2. Qwen3.5 Causal depthwise conv + SiLU
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ssm_conv_silu_f32(
    const float* __restrict__ x,
    const float* __restrict__ cw,
    float* __restrict__ st,
    float* __restrict__ o,
    u32 channels,
    u32 k_conv,
    u32 batch,
    u32 x_stride,
    u32 o_stride
) {
    u32 ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= channels) return;
    u32 d_conv = k_conv - 1u;
    u32 sb = ch * d_conv;
    u32 wb = ch * k_conv;
    float h[MAXD];
    float w[MAXD + 1u];
    #pragma unroll
    for (u32 t = 0u; t < MAXD; t++) h[t] = (t < d_conv) ? st[sb + t] : 0.0f;
    #pragma unroll
    for (u32 t = 0u; t <= MAXD; t++) w[t] = (t <= d_conv) ? cw[wb + t] : 0.0f;

    for (u32 ti = 0u; ti < batch; ti++) {
        float xv = x[(u64)ti * x_stride + ch];
        float acc = xv * w[d_conv];
        #pragma unroll
        for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) acc = __fmaf_rn(h[t], w[t], acc);
        #pragma unroll
        for (u32 t = 0u; t + 1u < MAXD; t++) if (t + 1u < d_conv) h[t] = h[t + 1u];
        #pragma unroll
        for (u32 t = 0u; t < MAXD; t++) if (t == d_conv - 1u) h[t] = xv;
        o[(u64)ti * o_stride + ch] = acc / (1.0f + __expf(-acc));
    }
    #pragma unroll
    for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) st[sb + t] = h[t];
}

// 2b. Snapshot-capable conv + SiLU for speculative verify (saves state after tokens 0..n_snaps).
extern "C" __global__ __launch_bounds__(256)
void ssm_conv_silu_snap_f32(
    const float* __restrict__ x,
    const float* __restrict__ cw,
    float* __restrict__ st,
    float* __restrict__ o,
    float* __restrict__ snap,
    u32 channels,
    u32 k_conv,
    u32 batch,
    u32 n_snaps,
    u32 x_stride,
    u32 o_stride
) {
    u32 ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= channels) return;
    u32 d_conv = k_conv - 1u;
    u32 sb = ch * d_conv;
    u32 wb = ch * k_conv;
    u64 st_elems = (u64)channels * d_conv;
    float h[MAXD];
    float w[MAXD + 1u];
    #pragma unroll
    for (u32 t = 0u; t < MAXD; t++) h[t] = (t < d_conv) ? st[sb + t] : 0.0f;
    #pragma unroll
    for (u32 t = 0u; t <= MAXD; t++) w[t] = (t <= d_conv) ? cw[wb + t] : 0.0f;

    for (u32 ti = 0u; ti < batch; ti++) {
        float xv = x[(u64)ti * x_stride + ch];
        float acc = xv * w[d_conv];
        #pragma unroll
        for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) acc = __fmaf_rn(h[t], w[t], acc);
        #pragma unroll
        for (u32 t = 0u; t + 1u < MAXD; t++) if (t + 1u < d_conv) h[t] = h[t + 1u];
        #pragma unroll
        for (u32 t = 0u; t < MAXD; t++) if (t == d_conv - 1u) h[t] = xv;
        o[(u64)ti * o_stride + ch] = acc / (1.0f + __expf(-acc));
        if (ti < n_snaps) {
            u64 snap_off = (u64)ti * st_elems + sb;
            #pragma unroll
            for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) snap[snap_off + t] = h[t];
        }
    }
    #pragma unroll
    for (u32 t = 0u; t < MAXD; t++) if (t < d_conv) st[sb + t] = h[t];
}

// ---------------------------------------------------------------------------
// 4. Qwen4 causal GQA attention over an f32 or Q8 KV cache: 8-warp Split-K Flash Decoding.
//    Grid = (n_heads, n_tokens); token t attends to positions 0..=pos0+t. Each warp
//    reduces a slice of the positions with an online softmax + DPP wave32 sums, and
//    the 8 partial (m, l, acc) states merge in LDS. The per-(token, head) math does
//    not depend on the grid, so a single-token launch and a batched one are bit-identical.
//    Q8 KV layout: each 32-value block is 8 int8 data words + 1 f32 scale word (9 words);
//    a position's row holds (n_kv * hd / 32) blocks.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q4_kv_q8_load_warp(const u32* __restrict__ kv, u64 row_base_words, u32 block, u32 lane) {
    u64 blk = row_base_words + (u64)block * 9u;
    u32 wreg = (lane < 9u) ? kv[blk + lane] : 0u;
    u32 w = __shfl(wreg, (int)(lane >> 2u));
    float scale = __uint_as_float(__shfl(wreg, 8));
    i32 q = (i32)(i8)((w >> (8u * (lane & 3u))) & 0xFFu);
    return (float)q * scale;
}

#define QA_SPLITS 8u
#define QA_MAX_BLOCK_SPLITS 16u
extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_f32(
    const float* __restrict__ q,     // [n_tokens, n_heads, hd]
    const float* __restrict__ kvk,   // [n_pos, n_kv, hd] f32, or Q8 words when kv_q8
    const float* __restrict__ kvv,   // [n_pos, n_kv, hd] f32, or Q8 words when kv_q8
    float* __restrict__ o,           // [n_tokens, n_heads, hd]
    const u32* __restrict__ pos_buf, // [1] base position of the launch (graph replay), or null
    u32 n_heads, u32 n_kv, u32 hd, u32 pos0, u32 n_tokens, float scale, u32 kv_q8,
    float* __restrict__ scratch,     // [n_tokens][n_heads][n_splits][hd + 2] partials when n_splits > 1
    u32 n_splits
) {
    __shared__ float sm_m[QA_SPLITS];
    __shared__ float sm_l[QA_SPLITS];
    __shared__ float sm_acc[QA_SPLITS][256];

    u32 h = blockIdx.x;
    u32 t = blockIdx.y;
    u32 split = blockIdx.z;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = pos_buf ? pos_buf[1] : pos0;
    u32 n_pos = base + t + 1u;
    u32 group = n_heads / n_kv;
    u32 kvh = h / group;
    const float* qp = q + ((u64)t * n_heads + h) * hd;
    float qv[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 d = lane + 32u * j;
        qv[j] = (d < hd) ? qp[d] * scale : 0.0f;
    }
    // Block-level split-K: block `split` owns positions [split_lo, split_hi), and its 8 warps
    // split that range again. With n_splits == 1 this is the original single-block kernel.
    u32 per_split = (n_pos + n_splits - 1u) / n_splits;
    u32 split_lo = split * per_split;
    u32 split_hi = min(n_pos, split_lo + per_split);
    u32 split_n = (split_hi > split_lo) ? (split_hi - split_lo) : 0u;
    u32 per = (split_n + QA_SPLITS - 1u) / QA_SPLITS;
    u32 lo = split_lo + warp * per;
    u32 hi = min(split_hi, lo + per);
    float m = -3.402823466e38f;
    float l = 0.0f;
    float acc[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) acc[j] = 0.0f;
    for (u32 p = lo; p < hi; p++) {
        u64 row_words = (u64)(n_kv * hd / 32u) * 9u;
        u64 qbase = (u64)p * row_words;
        u32 d0 = kvh * hd;
        const float* kp = kvk + ((u64)p * n_kv + kvh) * hd;
        float part = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            float kv = (d >= hd) ? 0.0f : ((kv_q8 != 0u) ? q4_kv_q8_load_warp((const u32*)kvk, qbase, (d0 >> 5u) + j, lane) : kp[d]);
            if (d < hd) part = __fmaf_rn(qv[j], kv, part);
        }
        float s = wave32_sum_f32(part);
        float m_new = fmaxf(m, s);
        float alpha = __expf(m - m_new);
        float pe = __expf(s - m_new);
        l = l * alpha + pe;
        const float* vp = kvv + ((u64)p * n_kv + kvh) * hd;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            float vv = (d >= hd) ? 0.0f : ((kv_q8 != 0u) ? q4_kv_q8_load_warp((const u32*)kvv, qbase, (d0 >> 5u) + j, lane) : vp[d]);
            if (d < hd) acc[j] = __fmaf_rn(acc[j], alpha, pe * vv);
        }
        m = m_new;
    }
    if (lane == 0u) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 d = lane + 32u * j;
        if (d < hd) sm_acc[warp][d] = acc[j];
    }
    lds_barrier();
    float gm = -3.402823466e38f;
    for (u32 w = 0u; w < QA_SPLITS; w++) gm = fmaxf(gm, sm_m[w]);
    float wk[QA_SPLITS];
    float L = 0.0f;
    for (u32 w = 0u; w < QA_SPLITS; w++) {
        wk[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - gm) : 0.0f;
        L += sm_l[w] * wk[w];
    }
    if (n_splits == 1u) {
        float* op = o + ((u64)t * n_heads + h) * hd;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < hd) {
                float sum = 0.0f;
                for (u32 w = 0u; w < QA_SPLITS; w++) sum = __fmaf_rn(sm_acc[w][d], wk[w], sum);
                op[d] = sum / L;
            }
        }
    } else {
        u64 stride = (u64)hd + 2u;
        float* dst = scratch + (((u64)t * n_heads + h) * n_splits + split) * stride;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < hd) {
                float sum = 0.0f;
                for (u32 w = 0u; w < QA_SPLITS; w++) sum = __fmaf_rn(sm_acc[w][d], wk[w], sum);
                dst[d] = sum;
            }
        }
        if (threadIdx.x == 0u) {
            dst[hd] = gm;
            dst[hd + 1u] = L;
        }
    }
}

// Dense causal GQA attention for prefill chunks: one workgroup per (kv head, token, 8-head group),
// 8 warps = 8 query heads sharing one decode of each K/V row into LDS (8x less KV work than
// `qwen4_attn_f32` on Qwen4's 8:1 GQA). Arithmetic order matches the per-head online softmax.
#define Q4_ATTN_GQA_G 8u
extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_gqa_f32(
    const float* __restrict__ q,
    const float* __restrict__ kvk,
    const float* __restrict__ kvv,
    float* __restrict__ o,
    const u32* __restrict__ pos_buf,
    u32 n_heads, u32 n_kv, u32 hd, u32 pos0, u32 n_tokens, float scale, u32 kv_q8
) {
    __shared__ float sk[2][256];
    __shared__ float sv[2][256];
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 gbase = blockIdx.z * Q4_ATTN_GQA_G;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = pos_buf ? pos_buf[1] : pos0;
    u32 n_pos = base + t + 1u;
    u32 group = n_heads / n_kv;
    u32 head_lo = kvh * group + gbase;
    u32 head_hi = min(head_lo + Q4_ATTN_GQA_G, (kvh + 1u) * group);
    u32 h = head_lo + warp;
    bool live = h < head_hi;
    float qv[8];
    if (live) {
        const float* qp = q + ((u64)t * n_heads + h) * hd;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            qv[j] = (d < hd) ? qp[d] * scale : 0.0f;
        }
    } else {
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) qv[j] = 0.0f;
    }
    float m = -3.402823466e38f;
    float l = 0.0f;
    float acc[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) acc[j] = 0.0f;
    u32 d0 = kvh * hd;
    u32 ld_d = warp * 32u + lane;
    bool ld_live = (warp < 8u) && (ld_d < hd);
    u64 row_words = (u64)(n_kv * hd / 32u);
    u32 buf = 0u;
    for (u32 p = 0u; p < n_pos; p++) {
        if (ld_live) {
            if (kv_q8 != 0u) {
                u64 qbase = (u64)p * row_words * 9u;
                sk[buf][ld_d] = q4_kv_q8_load_warp((const u32*)kvk, qbase, (d0 >> 5u) + warp, lane);
                sv[buf][ld_d] = q4_kv_q8_load_warp((const u32*)kvv, qbase, (d0 >> 5u) + warp, lane);
            } else {
                const float* kp = kvk + ((u64)p * n_kv + kvh) * hd;
                const float* vp = kvv + ((u64)p * n_kv + kvh) * hd;
                sk[buf][ld_d] = kp[ld_d];
                sv[buf][ld_d] = vp[ld_d];
            }
        }
        lds_barrier();
        if (live) {
            float part = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < hd) part = __fmaf_rn(qv[j], sk[buf][d], part);
            }
            float s = wave32_sum_f32(part);
            float m_new = fmaxf(m, s);
            float alpha = __expf(m - m_new);
            float pe = __expf(s - m_new);
            l = l * alpha + pe;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < hd) acc[j] = __fmaf_rn(acc[j], alpha, pe * sv[buf][d]);
            }
            m = m_new;
        }
        buf ^= 1u;
    }
    if (live) {
        float* op = o + ((u64)t * n_heads + h) * hd;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < hd) op[d] = acc[j] / l;
        }
    }
}

// Register-GQA dense causal attention: 64-thread blocks (2 warps), each warp owns 4 query heads
// and keeps Q/softmax state in registers; K/V rows are decoded per lane into registers (coalesced
// quad loads) with no shared memory or barriers.
extern "C" __global__ __launch_bounds__(64)
void qwen4_attn_gqa4_f32(
    const float* __restrict__ q,
    const float* __restrict__ kvk,
    const float* __restrict__ kvv,
    float* __restrict__ o,
    const u32* __restrict__ pos_buf,
    u32 n_heads, u32 n_kv, u32 hd, u32 pos0, u32 n_tokens, float scale, u32 kv_q8
) {
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 gbase = blockIdx.z * 8u;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = pos_buf ? pos_buf[1] : pos0;
    u32 n_pos = base + t + 1u;
    u32 group = n_heads / n_kv;
    u32 grp_hi = min(gbase + 8u, group);
    u32 head_lo = kvh * group + gbase + warp * 4u;
    u32 head_hi = min(head_lo + 4u, kvh * group + grp_hi);
    if (head_lo >= head_hi) return;
    float qv[4][2][4];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        u32 h = head_lo + g;
        bool live = h < head_hi;
        const float* qp = q + ((u64)t * n_heads + h) * hd;
        #pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            u32 w = lane + j * 32u;
            #pragma unroll
            for (u32 k = 0u; k < 4u; k++) {
                u32 d = 4u * w + k;
                qv[g][j][k] = (live && d < hd) ? qp[d] * scale : 0.0f;
            }
        }
    }
    float acc[4][2][4];
    float m[4], l[4];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        m[g] = -3.402823466e38f;
        l[g] = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            #pragma unroll
            for (u32 k = 0u; k < 4u; k++) acc[g][j][k] = 0.0f;
        }
    }
    u32 d0 = kvh * hd;
    u64 row_words = (u64)(n_kv * hd / 32u);
    for (u32 p = 0u; p < n_pos; p++) {
        u64 qbase = (u64)p * row_words * 9u;
        const float* kp = kvk + ((u64)p * n_kv + kvh) * hd;
        const float* vp = kvv + ((u64)p * n_kv + kvh) * hd;
        float kval[2][4];
        float vval[2][4];
        #pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            u32 w = lane + j * 32u;
            u32 d0w = 4u * w;
            if (kv_q8 != 0u) {
                if (d0w < hd) {
                    u64 b = qbase + (u64)((d0 >> 5u) + (w >> 3u)) * 9u;
                    u32 sub = w & 7u;
                    u32 wk = ((const u32*)kvk)[b + sub];
                    u32 wv = ((const u32*)kvv)[b + sub];
                    float dk = __uint_as_float(((const u32*)kvk)[b + 8u]);
                    float dv = __uint_as_float(((const u32*)kvv)[b + 8u]);
                    #pragma unroll
                    for (u32 k = 0u; k < 4u; k++) {
                        float fk = (float)(i32)(i8)((wk >> (8u * k)) & 0xFFu) * dk;
                        float fv = (float)(i32)(i8)((wv >> (8u * k)) & 0xFFu) * dv;
                        kval[j][k] = (d0w + k < hd) ? fk : 0.0f;
                        vval[j][k] = (d0w + k < hd) ? fv : 0.0f;
                    }
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 4u; k++) {
                        kval[j][k] = 0.0f;
                        vval[j][k] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 d = d0w + k;
                    kval[j][k] = (d < hd) ? kp[d] : 0.0f;
                    vval[j][k] = (d < hd) ? vp[d] : 0.0f;
                }
            }
        }
        #pragma unroll
        for (u32 g = 0u; g < 4u; g++) {
            if (head_lo + g < head_hi) {
                float part = 0.0f;
                #pragma unroll
                for (u32 j = 0u; j < 2u; j++) {
                    #pragma unroll
                    for (u32 k = 0u; k < 4u; k++) part = __fmaf_rn(qv[g][j][k], kval[j][k], part);
                }
                float s = wave32_sum_f32(part);
                float m_new = fmaxf(m[g], s);
                float alpha = __expf(m[g] - m_new);
                float pe = __expf(s - m_new);
                l[g] = l[g] * alpha + pe;
                #pragma unroll
                for (u32 j = 0u; j < 2u; j++) {
                    #pragma unroll
                    for (u32 k = 0u; k < 4u; k++) acc[g][j][k] = __fmaf_rn(acc[g][j][k], alpha, pe * vval[j][k]);
                }
                m[g] = m_new;
            }
        }
    }
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        u32 h = head_lo + g;
        if (h < head_hi) {
            float* op = o + ((u64)t * n_heads + h) * hd;
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                u32 w = lane + j * 32u;
                #pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 d = 4u * w + k;
                    if (d < hd) op[d] = acc[g][j][k] / l[g];
                }
            }
        }
    }
}

// Merges the `n_splits` partial (unnormalized numerator, max, sum) states of one (token, head).
extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_merge_f32(
    const float* __restrict__ scratch,
    float* __restrict__ o,
    u32 n_heads, u32 hd, u32 n_splits
) {
    u32 h = blockIdx.x;
    u32 t = blockIdx.y;
    u32 d = threadIdx.x;
    if (d >= hd) return;
    u64 stride = (u64)hd + 2u;
    const float* base = scratch + (((u64)t * n_heads + h) * n_splits) * stride;
    float gm = -3.402823466e38f;
    for (u32 s = 0u; s < n_splits; s++) {
        const float* p = base + (u64)s * stride;
        if (p[hd + 1u] > 0.0f) gm = fmaxf(gm, p[hd]);
    }
    float L = 0.0f;
    float wk[QA_MAX_BLOCK_SPLITS];
    for (u32 s = 0u; s < n_splits; s++) {
        const float* p = base + (u64)s * stride;
        float l = p[hd + 1u];
        float w = (l > 0.0f) ? __expf(p[hd] - gm) : 0.0f;
        wk[s] = w;
        L += l * w;
    }
    float sum = 0.0f;
    for (u32 s = 0u; s < n_splits; s++) sum = __fmaf_rn(base[(u64)s * stride + d], wk[s], sum);
    o[((u64)t * n_heads + h) * hd + d] = sum / L;
}

// KV append at a device-read position (graph replay safe): dst[pos[0]*row + i] = src[i].
extern "C" __global__ __launch_bounds__(256)
void kv_store_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const u32* __restrict__ pos_buf,
    u32 row
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= row) return;
    u32 b = blockIdx.y;
    dst[(u64)(pos_buf[1] + b) * row + i] = src[(u64)b * row + i];
}

// Store one 32-value block as 8 int8 data words + one f32 scale word (same layout as the generic
// packed Q8 KV helpers in dense_ops/hybrid_ops).
__device__ __forceinline__ void q4_kv_q8_store_block(u32* __restrict__ dst, const float* __restrict__ src) {
    float v[32];
    #pragma unroll
    for (u32 j = 0u; j < 32u; j++) v[j] = src[j];
    float amax = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 32u; j++) amax = fmaxf(amax, fabsf(v[j]));
    float d = fmaxf(amax / 127.0f, 1e-20f);
    dst[8u] = (u32)__float_as_int(d);
    #pragma unroll
    for (u32 w = 0u; w < 8u; w++) {
        u32 word = 0u;
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            i32 q = __float2int_rn(v[w * 4u + k] / d);
            q = min(127, max(-127, q));
            word |= ((u32)q & 0xFFu) << (8u * k);
        }
        dst[w] = word;
    }
}

// Q8 KV store for `batch` rows at `pos_buf[1] + t`: one thread per 32-value block.
extern "C" __global__ __launch_bounds__(256)
void kv_store_q8_f32(
    u32* __restrict__ dst,
    const float* __restrict__ src,
    const u32* __restrict__ pos_buf,
    u32 row,
    u32 batch
) {
    u32 nblk = row >> 5u;
    u32 bid = blockIdx.x * 256u + threadIdx.x;
    u32 t = bid / nblk;
    u32 blk = bid - t * nblk;
    if (t >= batch) return;
    u32 pos = pos_buf[1] + t;
    u64 row_words = (u64)nblk * 9u;
    q4_kv_q8_store_block(dst + (u64)pos * row_words + (u64)blk * 9u,
                          src + ((u64)t * row + (u64)blk * 32u));
}

// Q8 KV store for one row at a scalar position (host fallback paths).
extern "C" __global__ __launch_bounds__(256)
void kv_store_q8_pos_f32(
    u32* __restrict__ dst,
    const float* __restrict__ src,
    u32 pos,
    u32 row
) {
    u32 nblk = row >> 5u;
    u32 blk = blockIdx.x * 256u + threadIdx.x;
    if (blk >= nblk) return;
    u64 row_words = (u64)nblk * 9u;
    q4_kv_q8_store_block(dst + (u64)pos * row_words + (u64)blk * 9u,
                          src + (u64)blk * 32u);
}

// ---------------------------------------------------------------------------
// 5. Qwen3.5 Gated DeltaNet recurrence (matches ocak-vk deltanet_step.comp)
//    8-lane cluster per state row, 32 rows/WG, TC=16 tokens staged in LDS.
// ---------------------------------------------------------------------------
#define DN_RPW  32u
#define DN_CL   8u
#define DN_MAXR 16u
#define DN_TC   16u

extern "C" __global__ __launch_bounds__(256)
void deltanet_step_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ st,
    float* __restrict__ o,
    u32 n_k_heads,
    u32 n_v_heads,
    u32 head_dim,
    float eps,
    u32 batch,
    u32 ab_stride
) {
    __shared__ float sq[DN_TC * 128u];
    __shared__ float sk[DN_TC * 128u];
    __shared__ float sv[DN_TC * DN_RPW];
    __shared__ f32x4 sc[DN_TC];
    __shared__ f32x2 sgb[DN_TC];

    u32 tid = threadIdx.x;
    u32 lane = tid & 7u;
    u32 c = tid >> 3;
    u32 hd = head_dim;
    u32 row0 = blockIdx.x * DN_RPW;
    u32 h = row0 / hd;
    if (h >= n_v_heads) return;
    u32 j0 = row0 % hd;
    u32 j = j0 + c;
    u32 kh = h % n_k_heads;
    u32 k_total = n_k_heads * hd;
    u32 v_total = n_v_heads * hd;
    u32 conv_ch = 2u * k_total + v_total;

    u64 s_base = ((u64)h * hd + j) * hd;
    float s[DN_MAXR];
    #pragma unroll
    for (u32 r = 0u; r < DN_MAXR; r++) {
        u32 i = lane + DN_CL * r;
        s[r] = (i < hd) ? st[s_base + i] : 0.0f;
    }
    float dt_b = dt_bias[h];
    float sa_h = ssm_a[h];
    float inv_sqrt_hd = rsqrtf((float)hd);

    for (u32 t0 = 0u; t0 < batch; t0 += DN_TC) {
        u32 nt = min(DN_TC, batch - t0);
        for (u32 idx = tid; idx < nt * hd; idx += 256u) {
            u32 tt = idx / hd;
            u32 i = idx % hd;
            u64 qo = (u64)(t0 + tt) * conv_ch + (u64)kh * hd + i;
            sq[tt * 128u + i] = qkv[qo];
            sk[tt * 128u + i] = qkv[qo + k_total];
        }
        for (u32 idx = tid; idx < nt * DN_RPW; idx += 256u) {
            u32 tt = idx / DN_RPW;
            sv[idx] = qkv[(u64)(t0 + tt) * conv_ch + 2u * k_total + (u64)h * hd + j0 + (idx % DN_RPW)];
        }
        if (tid < nt) {
            u32 t = t0 + tid;
            float ab = alpha[(u64)t * ab_stride + h] + dt_b;
            float sp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
            sgb[tid] = { expf(sp * sa_h), 1.0f / (1.0f + expf(-beta[(u64)t * ab_stride + h])) };
        }
        lds_barrier();

        for (u32 tt = c; tt < nt; tt += DN_RPW) {
            float qq = 0.0f, kk = 0.0f, kq = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                float qv = (i < hd) ? sq[tt * 128u + i] : 0.0f;
                float kv = (i < hd) ? sk[tt * 128u + i] : 0.0f;
                qq = __fmaf_rn(qv, qv, qq);
                kk = __fmaf_rn(kv, kv, kk);
                kq = __fmaf_rn(kv, qv, kq);
            }
            qq = wave8_sum_f32(qq);
            kk = wave8_sum_f32(kk);
            kq = wave8_sum_f32(kq);
            if (lane == 0u) {
                sc[tt] = { rsqrtf(qq + eps) * inv_sqrt_hd, rsqrtf(kk + eps), kq, 0.0f };
            }
        }
        lds_barrier();

        for (u32 tt = 0u; tt < nt; tt++) {
            float k[DN_MAXR];
            float sk0 = 0.0f, sq0 = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                float qv = (i < hd) ? sq[tt * 128u + i] : 0.0f;
                k[r] = (i < hd) ? sk[tt * 128u + i] : 0.0f;
                sk0 = __fmaf_rn(s[r], k[r], sk0);
                sq0 = __fmaf_rn(s[r], qv, sq0);
            }
            sk0 = wave8_sum_f32(sk0);
            sq0 = wave8_sum_f32(sq0);
            f32x4 scl = sc[tt];
            f32x2 gb = sgb[tt];
            float g = gb.x;
            float dj = (sv[tt * DN_RPW + c] - g * sk0 * scl.y) * gb.y;
            float kd = scl.y * dj;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) s[r] = __fmaf_rn(k[r], kd, g * s[r]);
            if (lane == 0u) {
                o[(u64)(t0 + tt) * v_total + (u64)h * hd + j] = (g * sq0 + dj * scl.z * scl.y) * scl.x;
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 r = 0u; r < DN_MAXR; r++) {
        u32 i = lane + DN_CL * r;
        if (i < hd) st[s_base + i] = s[r];
    }
}

// HD128 specialization of `deltanet_step_f32`: identical arithmetic and launch geometry with the
// head_dim 128 bounds checks removed (i = lane + 8*r is always < 128), matching the Vulkan -DHD128
// build. Bitwise identical to the generic kernel.
extern "C" __global__ __launch_bounds__(256)
void deltanet_step_hd128_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ st,
    float* __restrict__ o,
    u32 n_k_heads,
    u32 n_v_heads,
    u32 head_dim,
    float eps,
    u32 batch,
    u32 ab_stride
) {
    (void)head_dim;
    __shared__ float sq[DN_TC * 128u];
    __shared__ float sk[DN_TC * 128u];
    __shared__ float sv[DN_TC * DN_RPW];
    __shared__ f32x4 sc[DN_TC];
    __shared__ f32x2 sgb[DN_TC];

    u32 tid = threadIdx.x;
    u32 lane = tid & 7u;
    u32 c = tid >> 3;
    const u32 hd = 128u;
    u32 row0 = blockIdx.x * DN_RPW;
    u32 h = row0 >> 7u;
    if (h >= n_v_heads) return;
    u32 j0 = row0 & 127u;
    u32 j = j0 + c;
    u32 kh = h % n_k_heads;
    u32 k_total = n_k_heads * 128u;
    u32 v_total = n_v_heads * 128u;
    u32 conv_ch = 2u * k_total + v_total;

    u64 s_base = ((u64)h * 128u + j) * 128u;
    float s[DN_MAXR];
    #pragma unroll
    for (u32 r = 0u; r < DN_MAXR; r++) s[r] = st[s_base + lane + DN_CL * r];
    float dt_b = dt_bias[h];
    float sa_h = ssm_a[h];
    const float inv_sqrt_hd = rsqrtf(128.0f);

    for (u32 t0 = 0u; t0 < batch; t0 += DN_TC) {
        u32 nt = min(DN_TC, batch - t0);
        for (u32 idx = tid; idx < nt * 128u; idx += 256u) {
            u32 tt = idx >> 7u;
            u32 i = idx & 127u;
            u64 qo = (u64)(t0 + tt) * conv_ch + (u64)kh * 128u + i;
            sq[tt * 128u + i] = qkv[qo];
            sk[tt * 128u + i] = qkv[qo + k_total];
        }
        for (u32 idx = tid; idx < nt * DN_RPW; idx += 256u) {
            u32 tt = idx >> 5u;
            sv[idx] = qkv[(u64)(t0 + tt) * conv_ch + 2u * k_total + (u64)h * 128u + j0 + (idx & 31u)];
        }
        if (tid < nt) {
            u32 t = t0 + tid;
            float ab = alpha[(u64)t * ab_stride + h] + dt_b;
            float sp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
            sgb[tid] = { expf(sp * sa_h), 1.0f / (1.0f + expf(-beta[(u64)t * ab_stride + h])) };
        }
        lds_barrier();

        for (u32 tt = c; tt < nt; tt += DN_RPW) {
            float qq = 0.0f, kk = 0.0f, kq = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                float qv = sq[tt * 128u + i];
                float kv = sk[tt * 128u + i];
                qq = __fmaf_rn(qv, qv, qq);
                kk = __fmaf_rn(kv, kv, kk);
                kq = __fmaf_rn(kv, qv, kq);
            }
            qq = wave8_sum_f32(qq);
            kk = wave8_sum_f32(kk);
            kq = wave8_sum_f32(kq);
            if (lane == 0u) {
                sc[tt] = { rsqrtf(qq + eps) * inv_sqrt_hd, rsqrtf(kk + eps), kq, 0.0f };
            }
        }
        lds_barrier();

        for (u32 tt = 0u; tt < nt; tt++) {
            float k[DN_MAXR];
            float sk0 = 0.0f, sq0 = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                float qv = sq[tt * 128u + i];
                k[r] = sk[tt * 128u + i];
                sk0 = __fmaf_rn(s[r], k[r], sk0);
                sq0 = __fmaf_rn(s[r], qv, sq0);
            }
            sk0 = wave8_sum_f32(sk0);
            sq0 = wave8_sum_f32(sq0);
            f32x4 scl = sc[tt];
            f32x2 gb = sgb[tt];
            float g = gb.x;
            float dj = (sv[tt * DN_RPW + c] - g * sk0 * scl.y) * gb.y;
            float kd = scl.y * dj;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) s[r] = __fmaf_rn(k[r], kd, g * s[r]);
            if (lane == 0u) {
                o[(u64)(t0 + tt) * v_total + (u64)h * 128u + j] = (g * sq0 + dj * scl.z * scl.y) * scl.x;
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 r = 0u; r < DN_MAXR; r++) st[s_base + lane + DN_CL * r] = s[r];
}

// 5b. Chunkwise Gated DeltaNet recurrence (matches ocak-vk deltanet_chunk.comp).
// 16-token chunks, WY representation, same 8-lane cluster layout as deltanet_step_f32.
#define DN_CH 16u

extern "C" __global__ __launch_bounds__(256)
void deltanet_chunk_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ st,
    float* __restrict__ o,
    u32 n_k_heads,
    u32 n_v_heads,
    u32 head_dim,
    float eps,
    u32 batch,
    u32 ab_stride
) {
    __shared__ float sq[DN_CH * 128u];
    __shared__ float sk[DN_CH * 128u];
    __shared__ float sv[DN_CH * DN_RPW];
    __shared__ f32x2 sgb[DN_CH];
    __shared__ float sgl[DN_CH];
    __shared__ float sqn_[DN_CH];
    __shared__ float sks[DN_CH];
    __shared__ float sqs[DN_CH];
    __shared__ float gKK[DN_CH * DN_CH];
    __shared__ float gKQ[DN_CH * DN_CH];
    __shared__ float sT[DN_CH * DN_CH];
    __shared__ float sTinv[DN_CH * DN_CH];
    __shared__ float sP0[DN_CH * DN_RPW];
    __shared__ float sQ0[DN_CH * DN_RPW];
    __shared__ float sU[DN_CH * DN_RPW];
    __shared__ float sgam[DN_CH];
    __shared__ float sew[DN_CH];

    u32 tid = threadIdx.x;
    u32 lane = tid & 7u;
    u32 c = tid >> 3;
    u32 hd = head_dim;
    u32 row0 = blockIdx.x * DN_RPW;
    u32 h = row0 / hd;
    if (h >= n_v_heads) return;
    u32 j0 = row0 % hd;
    u32 j = j0 + c;
    u32 kh = h % n_k_heads;
    u32 k_total = n_k_heads * hd;
    u32 v_total = n_v_heads * hd;
    u32 conv_ch = 2u * k_total + v_total;

    u64 s_base = ((u64)h * hd + j) * hd;
    float s[DN_MAXR];
    #pragma unroll
    for (u32 r = 0u; r < DN_MAXR; r++) s[r] = st[s_base + lane + DN_CL * r];
    float dt_b = dt_bias[h];
    float sa_h = ssm_a[h];
    float inv_sqrt_hd = rsqrtf((float)hd);

    for (u32 t0 = 0u; t0 < batch; t0 += DN_CH) {
        u32 nt = min(DN_CH, batch - t0);
        for (u32 idx = tid; idx < nt * 128u; idx += 256u) {
            u32 tt = idx >> 7;
            u32 i = idx & 127u;
            u64 qo = (u64)(t0 + tt) * conv_ch + (u64)kh * hd + i;
            sq[tt * 128u + i] = qkv[qo];
            sk[tt * 128u + i] = qkv[qo + k_total];
        }
        for (u32 idx = tid; idx < nt * DN_RPW; idx += 256u) {
            u32 tt = idx >> 5;
            sv[idx] = qkv[(u64)(t0 + tt) * conv_ch + 2u * k_total + (u64)h * hd + j0 + (idx & 31u)];
        }
        if (tid < nt) {
            u32 t = t0 + tid;
            float ab = alpha[(u64)t * ab_stride + h] + dt_b;
            float sp = (ab > 20.0f) ? ab : logf(1.0f + __expf(ab));
            // Keep log decay: a 16-token product of decays underflows to zero on real layers,
            // and the WY ratios must not turn into 0/0 NaNs.
            sgb[tid] = { sp * sa_h, 1.0f / (1.0f + __expf(-beta[(u64)t * ab_stride + h])) };
        }
        lds_barrier();
        if (tid == 0u) {
            float ga = 0.0f;
            for (u32 tt = 0u; tt < nt; tt++) { ga += sgb[tt].x; sgl[tt] = ga; }
        }
        // q norms: cluster c handles token c.
        if (c < nt) {
            float qq = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                float qv = sq[c * 128u + lane + DN_CL * r];
                qq = __fmaf_rn(qv, qv, qq);
            }
            qq = wave8_sum_f32(qq);
            if (lane == 0u) sqn_[c] = qq;
        }
        // Raw grams over triangular pairs (t,u), u<=t.
        u32 npairs = nt * (nt + 1u) / 2u;
        for (u32 p = c; p < npairs; p += DN_RPW) {
            u32 t = (u32)((sqrtf((float)(8u * p + 1u)) - 1.0f) * 0.5f);
            while ((t + 1u) * (t + 2u) / 2u <= p) t++;
            while (t * (t + 1u) / 2u > p) t--;
            u32 u = p - t * (t + 1u) / 2u;
            float kk = 0.0f, kq = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                float kvu = sk[u * 128u + i];
                kk = __fmaf_rn(kvu, sk[t * 128u + i], kk);
                kq = __fmaf_rn(kvu, sq[t * 128u + i], kq);
            }
            kk = wave8_sum_f32(kk);
            kq = wave8_sum_f32(kq);
            if (lane == 0u) { gKK[t * DN_CH + u] = kk; gKQ[t * DN_CH + u] = kq; }
        }
        lds_barrier();
        if (tid < nt) {
            float ks_ = rsqrtf(gKK[tid * DN_CH + tid] + eps);
            sks[tid] = ks_;
            sqs[tid] = rsqrtf(sqn_[tid] + eps) * inv_sqrt_hd;
            sgam[tid] = __expf(sgl[tid]);
            sew[tid] = __expf(sgl[nt - 1u] - sgl[tid]) * ks_;
        }
        lds_barrier();
        // B in place over gKQ; L into sT.
        if (tid < DN_CH * DN_CH) {
            u32 t = tid / DN_CH;
            u32 u = tid % DN_CH;
            if (t < nt && u < nt) {
                if (u <= t) {
                    float ratio = __expf(sgl[t] - sgl[u]);
                    gKQ[t * DN_CH + u] *= ratio * sks[u];
                    sT[t * DN_CH + u] = (u < t) ? sgb[t].y * ratio * gKK[t * DN_CH + u] * sks[t] * sks[u] : 0.0f;
                } else {
                    sT[t * DN_CH + u] = 0.0f;
                }
            }
        }
        lds_barrier();
        // Invert (I+L) row t by t, cluster c computes T[t][c]. L stays in sT while T goes to sTinv:
        // all clusters of row t read L[t][w] while others write T[t][w], so in-place would race.
        for (u32 t = 0u; t < nt; t++) {
            if (c < nt && c <= t) {
                float part = 0.0f;
                for (u32 w = c + lane; w < t; w += DN_CL) part += sT[t * DN_CH + w] * sTinv[w * DN_CH + c];
                part = wave8_sum_f32(part);
                if (lane == 0u) sTinv[t * DN_CH + c] = (c == t) ? 1.0f : -part;
            }
            lds_barrier();
        }
        // P0 = S0.k (raw), S0Q = S0.q (raw) per (t, row).
        for (u32 t = 0u; t < nt; t++) {
            float p0 = 0.0f, q0 = 0.0f;
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                p0 = __fmaf_rn(s[r], sk[t * 128u + i], p0);
                q0 = __fmaf_rn(s[r], sq[t * 128u + i], q0);
            }
            p0 = wave8_sum_f32(p0);
            q0 = wave8_sum_f32(q0);
            if (lane == 0u) { sP0[t * DN_RPW + c] = p0; sQ0[t * DN_RPW + c] = q0; }
        }
        lds_barrier();
        // deltas: U(t,c) = sum_{u<=t} T[t][u] * beta_u * (v(u,c) - Gamma_u * ks_u * P0(u,c)).
        for (u32 t = 0u; t < nt; t++) {
            float acc = 0.0f;
            for (u32 u = lane; u <= t; u += DN_CL) {
                float rhs = sgb[u].y * (sv[u * DN_RPW + c] - sgam[u] * sks[u] * sP0[u * DN_RPW + c]);
                acc += sTinv[t * DN_CH + u] * rhs;
            }
            acc = wave8_sum_f32(acc);
            if (lane == 0u) sU[t * DN_RPW + c] = acc;
        }
        lds_barrier();
        // Pre-scale U by exp(gl - sgl[u]) * ks_u once per (u, row) for the state update.
        for (u32 idx = tid; idx < nt * DN_RPW; idx += 256u) sP0[idx] = sU[idx] * sew[idx >> 5u];
        // outputs: out(t,c) = qs_t * (Gamma_t * S0Q(t,c) + sum_{u<=t} B[t][u] * U(u,c)).
        for (u32 t = 0u; t < nt; t++) {
            float acc = 0.0f;
            for (u32 u = lane; u <= t; u += DN_CL) acc += gKQ[t * DN_CH + u] * sU[u * DN_RPW + c];
            acc = wave8_sum_f32(acc);
            if (lane == 0u) o[(u64)(t0 + t) * v_total + (u64)h * hd + j] = sqs[t] * (sgam[t] * sQ0[t * DN_RPW + c] + acc);
        }
        lds_barrier();
        // state: S = Gamma_last * S0 + sum_u (Gamma_last/Gamma_u) * U(u,c) * ks_u * k_u.
        float glast = sgam[nt - 1u];
        #pragma unroll
        for (u32 r = 0u; r < DN_MAXR; r++) s[r] *= glast;
        for (u32 u = 0u; u < nt; u++) {
            float su = sP0[u * DN_RPW + c];
            #pragma unroll
            for (u32 r = 0u; r < DN_MAXR; r++) {
                u32 i = lane + DN_CL * r;
                s[r] = __fmaf_rn(su, sk[u * 128u + i], s[r]);
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 r = 0u; r < DN_MAXR; r++) st[s_base + lane + DN_CL * r] = s[r];
}

// 3b. Dedicated 1-token / small-batch DeltaNet (32 lanes/row, 0 LDS, 0 barriers).
extern "C" __global__ __launch_bounds__(256)
void deltanet_step_tok_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ st,
    float* __restrict__ o,
    u32 n_k_heads,
    u32 n_v_heads,
    u32 head_dim,
    float eps,
    u32 batch,
    u32 ab_stride
) {
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 8u + (threadIdx.x >> 5);
    u32 hd = head_dim;
    u32 h = row / hd;
    u32 j = row % hd;
    if (h >= n_v_heads) return;
    u32 kh = h % n_k_heads;
    u32 k_total = n_k_heads * hd;
    u32 v_total = n_v_heads * hd;
    u32 conv_ch = 2u * k_total + v_total;

    u64 s_base = ((u64)h * hd + j) * hd;
    float s[4];
    #pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        u32 i = lane + 32u * r;
        s[r] = (i < hd) ? st[s_base + i] : 0.0f;
    }
    float dt_b = dt_bias[h];
    float sa_h = ssm_a[h];
    float inv_sqrt_hd = rsqrtf((float)hd);

    for (u32 t = 0u; t < batch; t++) {
        u64 qo = (u64)t * conv_ch + (u64)kh * hd;
        u64 ko = qo + k_total;
        float q[4], k[4];
        float qq = 0.0f, kk = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 i = lane + 32u * r;
            q[r] = (i < hd) ? qkv[qo + i] : 0.0f;
            k[r] = (i < hd) ? qkv[ko + i] : 0.0f;
            qq = __fmaf_rn(q[r], q[r], qq);
            kk = __fmaf_rn(k[r], k[r], kk);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qq += __shfl_xor(qq, off, 32);
            kk += __shfl_xor(kk, off, 32);
        }
        float qs = rsqrtf(qq + eps) * inv_sqrt_hd;
        float ks = rsqrtf(kk + eps);

        float ab = alpha[(u64)t * ab_stride + h] + dt_b;
        float sp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
        float g = expf(sp * sa_h);
        float b = 1.0f / (1.0f + expf(-beta[(u64)t * ab_stride + h]));

        float sk = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            s[r] *= g;
            sk = __fmaf_rn(s[r], k[r], sk);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sk += __shfl_xor(sk, off, 32);
        sk *= ks;

        float vj = qkv[(u64)t * conv_ch + 2u * k_total + (u64)h * hd + j];
        float dj = (vj - sk) * b;
        float kd = ks * dj;
        float sq = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            s[r] = __fmaf_rn(k[r], kd, s[r]);
            sq = __fmaf_rn(s[r], q[r], sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (lane == 0u) o[(u64)t * v_total + (u64)h * hd + j] = sq * qs;
    }
    #pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        u32 i = lane + 32u * r;
        if (i < hd) st[s_base + i] = s[r];
    }
}

// 3c. Snapshot-capable small-batch DeltaNet for speculative verify (saves state after tokens 0..n_snaps).
extern "C" __global__ __launch_bounds__(256)
void deltanet_step_tok_snap_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ st,
    float* __restrict__ o,
    float* __restrict__ snap,
    u32 n_k_heads,
    u32 n_v_heads,
    u32 head_dim,
    float eps,
    u32 batch,
    u32 n_snaps,
    u32 ab_stride
) {
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 8u + (threadIdx.x >> 5);
    u32 hd = head_dim;
    u32 h = row / hd;
    u32 j = row % hd;
    if (h >= n_v_heads) return;
    u32 kh = h % n_k_heads;
    u32 k_total = n_k_heads * hd;
    u32 v_total = n_v_heads * hd;
    u32 conv_ch = 2u * k_total + v_total;
    u64 st_elems = (u64)n_v_heads * hd * hd;

    u64 s_base = ((u64)h * hd + j) * hd;
    float s[4];
    #pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        u32 i = lane + 32u * r;
        s[r] = (i < hd) ? st[s_base + i] : 0.0f;
    }
    float dt_b = dt_bias[h];
    float sa_h = ssm_a[h];
    float inv_sqrt_hd = rsqrtf((float)hd);

    for (u32 t = 0u; t < batch; t++) {
        u64 qo = (u64)t * conv_ch + (u64)kh * hd;
        u64 ko = qo + k_total;
        float q[4], k[4];
        float qq = 0.0f, kk = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 i = lane + 32u * r;
            q[r] = (i < hd) ? qkv[qo + i] : 0.0f;
            k[r] = (i < hd) ? qkv[ko + i] : 0.0f;
            qq = __fmaf_rn(q[r], q[r], qq);
            kk = __fmaf_rn(k[r], k[r], kk);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qq += __shfl_xor(qq, off, 32);
            kk += __shfl_xor(kk, off, 32);
        }
        float qs = rsqrtf(qq + eps) * inv_sqrt_hd;
        float ks = rsqrtf(kk + eps);

        float ab = alpha[(u64)t * ab_stride + h] + dt_b;
        float sp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
        float g = expf(sp * sa_h);
        float b = 1.0f / (1.0f + expf(-beta[(u64)t * ab_stride + h]));

        float sk = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            s[r] *= g;
            sk = __fmaf_rn(s[r], k[r], sk);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sk += __shfl_xor(sk, off, 32);
        sk *= ks;

        float vj = qkv[(u64)t * conv_ch + 2u * k_total + (u64)h * hd + j];
        float dj = (vj - sk) * b;
        float kd = ks * dj;
        float sq = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            s[r] = __fmaf_rn(k[r], kd, s[r]);
            sq = __fmaf_rn(s[r], q[r], sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (lane == 0u) o[(u64)t * v_total + (u64)h * hd + j] = sq * qs;
        if (t < n_snaps) {
            u64 snap_base = (u64)t * st_elems + s_base;
            #pragma unroll
            for (u32 r = 0u; r < 4u; r++) {
                u32 i = lane + 32u * r;
                if (i < hd) snap[snap_base + i] = s[r];
            }
        }
    }
    #pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        u32 i = lane + 32u * r;
        if (i < hd) st[s_base + i] = s[r];
    }
}

// ---------------------------------------------------------------------------
// 4. Gated RMSNorm, split_qg, mul_sigmoid, mul_head_sigmoid, rope_ext
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void gated_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ z,
    float* __restrict__ o,
    u32 n_heads,
    u32 head_dim,
    float eps
) {
    __shared__ float smem[4];
    u32 h = blockIdx.x;
    u32 b = blockIdx.y;
    if (h >= n_heads) return;
    u32 tid = threadIdx.x;
    u64 base = ((u64)b * n_heads + h) * head_dim;
    float acc = 0.0f;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float v = x[base + d];
        acc = __fmaf_rn(v, v, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if ((tid & 31u) == 0u) smem[tid >> 5] = acc;
    lds_barrier();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float sc = rsqrtf(tot / (float)head_dim + eps);
    for (u32 d = tid; d < head_dim; d += 128u) {
        float zv = z[base + d];
        float silu = zv / (1.0f + __expf(-zv));
        o[base + d] = x[base + d] * sc * w[d] * silu;
    }
}

// 1-token gated RMSNorm + fused Q8 activation quantize (head_dim % 32 == 0).
extern "C" __global__ __launch_bounds__(128)
void gated_rms_norm_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ z,
    float* __restrict__ o,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_heads,
    u32 head_dim,
    float eps
) {
    __shared__ float smem[4];
    u32 h = blockIdx.x;
    if (h >= n_heads) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u64 base = (u64)h * head_dim;
    float acc = 0.0f;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float v = x[base + d];
        acc = __fmaf_rn(v, v, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0u) smem[warp] = acc;
    lds_barrier();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float sc = rsqrtf(tot / (float)head_dim + eps);
    u32 bph = head_dim >> 5;
    for (u32 b = warp; b < bph; b += 4u) {
        u32 d = b * 32u + lane;
        float zv = z[base + d];
        float silu = zv / (1.0f + __expf(-zv));
        float v = x[base + d] * sc * w[d] * silu;
        o[base + d] = v;
        warp_quant_q8_block(v, lane, h * bph + b, xq, xsc);
    }
}

// 1-token gated RMSNorm (sigmoid gate, the Qwen4 form) + fused Q8 activation quantize.
extern "C" __global__ __launch_bounds__(128)
void gated_rms_norm_sig_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ z,
    float* __restrict__ o,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_heads,
    u32 head_dim,
    float eps,
    u32 batch,
    u32 z_stride
) {
    __shared__ float smem[4];
    u32 h = blockIdx.x;
    u32 bb = blockIdx.y;
    if (h >= n_heads || bb >= batch) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u64 base = ((u64)bb * n_heads + h) * head_dim;
    u64 zbase = (u64)bb * z_stride + (u64)h * head_dim;
    float acc = 0.0f;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float v = x[base + d];
        acc = __fmaf_rn(v, v, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0u) smem[warp] = acc;
    lds_barrier();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float sc = rsqrtf(tot / (float)head_dim + eps);
    u32 bph = head_dim >> 5;
    for (u32 b = warp; b < bph; b += 4u) {
        u32 d = b * 32u + lane;
        float zv = z[zbase + d];
        float sig = 1.0f / (1.0f + __expf(-zv));
        float v = x[base + d] * sc * w[d] * sig;
        o[base + d] = v;
        warp_quant_q8_block(v, lane, (bb * n_heads + h) * bph + b, xq, xsc);
    }
}

// 1-token mul_sigmoid + fused Q8 quantize (1 warp per 32-element block, 8 blocks/WG; tails zero-padded).
extern "C" __global__ __launch_bounds__(256)
void mul_sigmoid_q8_f32(
    float* __restrict__ x,
    const float* __restrict__ g,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n
) {
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    if (blk >= ((n + 31u) >> 5)) return;
    u32 i = blk * 32u + lane;
    float v = 0.0f;
    if (i < n) {
        v = x[i] * (1.0f / (1.0f + __expf(-g[i])));
        x[i] = v;
    }
    warp_quant_q8_block(v, lane, blk, xq, xsc);
}

// 1-token mul_head_sigmoid + fused Q8 quantize (tails zero-padded).
extern "C" __global__ __launch_bounds__(256)
void mul_head_sigmoid_q8_f32(
    float* __restrict__ x,
    const float* __restrict__ g,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_heads,
    u32 head_dim
) {
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    u32 total = n_heads * head_dim;
    u32 total_blks = (total + 31u) >> 5;
    if (blk >= total_blks) return;
    u32 i = blk * 32u + lane;
    float v = 0.0f;
    if (i < total) {
        u32 h = i / head_dim;
        v = x[i] * (1.0f / (1.0f + __expf(-g[h])));
        x[i] = v;
    }
    warp_quant_q8_block(v, lane, blk, xq, xsc);
}

// LFM3 fused post_norm(r) + x += r_norm + next_norm(x) + Q8 quantize (1-token decode).
extern "C" __global__ __launch_bounds__(256)
void post_rms_add_rms_norm_q8_f32(
    float* __restrict__ x,
    const float* __restrict__ r,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ y,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;

    // 1) RMS of r
    float sr = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = r[i];
        sr = __fmaf_rn(v, v, sr);
    }
    for (int off = 16; off > 0; off >>= 1) sr += __shfl_xor(sr, off, 32);
    if (lane == 0u) smem[warp] = sr;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float sc_post = rsqrtf(smem[0] / (float)n + eps);

    // 2) x += post_norm(r) and RMS of new x
    float sx = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = x[i] + r[i] * sc_post * w_post[i];
        x[i] = v;
        sx = __fmaf_rn(v, v, sx);
    }
    for (int off = 16; off > 0; off >>= 1) sx += __shfl_xor(sx, off, 32);
    if (lane == 0u) smem[warp] = sx;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float sc_next = rsqrtf(smem[0] / (float)n + eps);

    // 3) y = x * sc_next * w_next + fused Q8 quantize (tails zero-padded)
    u32 n_blocks = (n + 31u) >> 5;
    for (u32 blk = warp; blk < n_blocks; blk += 8u) {
        u32 idx = blk * 32u + lane;
        float v = 0.0f;
        if (idx < n) {
            v = x[idx] * sc_next * w_next[idx];
            y[idx] = v;
        }
        warp_quant_q8_block(v, lane, blk, xq, xsc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void split_qg_f32(
    const float* __restrict__ qg,
    float* __restrict__ q,
    float* __restrict__ g,
    u32 n_heads,
    u32 head_dim
) {
    u32 idx = blockIdx.x * 256u + threadIdx.x;
    u32 total = n_heads * head_dim;
    if (idx >= total) return;
    u32 b = blockIdx.y;
    u32 h = idx / head_dim;
    u32 d = idx % head_dim;
    q[(u64)b * total + idx] = qg[(u64)b * 2u * total + (u64)h * 2u * head_dim + d];
    g[(u64)b * total + idx] = qg[(u64)b * 2u * total + (u64)(h * 2u + 1u) * head_dim + d];
}

extern "C" __global__ __launch_bounds__(256)
void mul_sigmoid_f32(
    float* __restrict__ x,
    const float* __restrict__ g,
    u32 n
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + __expf(-g[i]));
}

extern "C" __global__ __launch_bounds__(256)
void silu_f32(float* __restrict__ y, const float* __restrict__ x, u32 n) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) { float v = x[i]; y[i] = v / (1.0f + __expf(-v)); }
}

extern "C" __global__ __launch_bounds__(256)
void mul_head_sigmoid_f32(
    float* __restrict__ x,
    const float* __restrict__ g,
    u32 n_heads,
    u32 head_dim
) {
    u32 idx = blockIdx.x * 256u + threadIdx.x;
    u32 total = n_heads * head_dim;
    if (idx >= total) return;
    u32 b = blockIdx.y;
    u32 h = idx / head_dim;
    x[(u64)b * total + idx] *= 1.0f / (1.0f + __expf(-g[(u64)b * n_heads + h]));
}

// Extended RoPE supporting optional `rope_freqs` factors (for LFM3), batched.
// Hoists powf/sincosf into LDS once per token.
extern "C" __global__ __launch_bounds__(256)
void rope_ext_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ factors,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 n_rot,
    u32 pos0,
    const u32* __restrict__ step_meta,
    u32 mode,
    float freq_base,
    u32 use_factors
) {
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    u32 tok = blockIdx.y;
    u32 lid = threadIdx.x;
    u32 p0 = step_meta ? step_meta[1] : pos0;
    u32 pos = p0 + tok;
    u32 half_rot = n_rot >> 1;
    if (lid < half_rot) {
        float inv_f = (use_factors != 0u) ? (1.0f / factors[lid]) : 1.0f;
        float theta = (float)pos * powf(freq_base, -2.0f * (float)lid / (float)n_rot) * inv_f;
        float c, s;
        sincosf(theta, &s, &c);
        if (use_factors != 0u) { float ms = factors[half_rot]; c *= ms; s *= ms; }  // LongRoPE attention factor
        s_cos[lid] = c;
        s_sin[lid] = s;
    }
    lds_barrier();

    u32 total_heads = n_heads + n_kv_heads;
    u32 total = total_heads * half_rot;
    for (u32 idx = lid; idx < total; idx += 256u) {
        u32 wg = idx / half_rot;
        u32 i = idx % half_rot;
        float c = s_cos[i];
        float s = s_sin[i];
        u32 a = (mode == 0u) ? (2u * i) : i;
        u32 b = (mode == 0u) ? (2u * i + 1u) : (i + half_rot);
        if (wg < n_heads) {
            float* base = q + ((u64)tok * n_heads + wg) * head_dim;
            float x0 = base[a], x1 = base[b];
            base[a] = __fmaf_rn(x0, c, -(x1 * s));
            base[b] = __fmaf_rn(x0, s, x1 * c);
        } else {
            u32 h = wg - n_heads;
            float* base = k + ((u64)tok * n_kv_heads + h) * head_dim;
            float x0 = base[a], x1 = base[b];
            base[a] = __fmaf_rn(x0, c, -(x1 * s));
            base[b] = __fmaf_rn(x0, s, x1 * c);
        }
    }
}

// Device-meta fused RoPE(Q,K with optional rope_freqs) + paged FP16/Q8 KV write for HIP Graph decode.
extern "C" __global__ __launch_bounds__(128)
void rope_ext_kv_write_meta(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ factors,
    u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    const u32* __restrict__ step_meta,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 n_rot,
    float freq_base,
    u32 mode,
    u32 use_factors,
    u32 q8
) {
    u32 bid = blockIdx.x;
    u32 lid = threadIdx.x;
    u32 pos = step_meta[1];
    u32 half_rot = n_rot >> 1;
    u32 half_hd = head_dim >> 1;

    if (bid < n_heads) {
        if (lid < half_rot) {
            float inv_f = (use_factors != 0u) ? (1.0f / factors[lid]) : 1.0f;
            float theta = (float)pos * powf(freq_base, -2.0f * (float)lid / (float)n_rot) * inv_f;
            float c, s;
            sincosf(theta, &s, &c);
            if (use_factors != 0u) { float ms = factors[half_rot]; c *= ms; s *= ms; }  // LongRoPE attention factor
            float* base = q + (u64)bid * head_dim;
            u32 i0 = (mode == 0u) ? (2u * lid) : lid;
            u32 i1 = (mode == 0u) ? (2u * lid + 1u) : (lid + half_rot);
            float x0 = base[i0], x1 = base[i1];
            base[i0] = __fmaf_rn(x0, c, -(x1 * s));
            base[i1] = __fmaf_rn(x0, s, x1 * c);
        }
    } else {
        u32 kvh = bid - n_heads;
        if (kvh >= n_kv_heads) return;
        float* kbase = k + (u64)kvh * head_dim;
        if (lid < half_rot) {
            float inv_f = (use_factors != 0u) ? (1.0f / factors[lid]) : 1.0f;
            float theta = (float)pos * powf(freq_base, -2.0f * (float)lid / (float)n_rot) * inv_f;
            float c, s;
            sincosf(theta, &s, &c);
            if (use_factors != 0u) { float ms = factors[half_rot]; c *= ms; s *= ms; }  // LongRoPE attention factor
            u32 i0 = (mode == 0u) ? (2u * lid) : lid;
            u32 i1 = (mode == 0u) ? (2u * lid + 1u) : (lid + half_rot);
            float x0 = kbase[i0], x1 = kbase[i1];
            kbase[i0] = __fmaf_rn(x0, c, -(x1 * s));
            kbase[i1] = __fmaf_rn(x0, s, x1 * c);
        }
        // Rotated K is handed to other threads (other waves) through global memory, so this needs
        // a full block barrier with a memory fence, not lds_barrier() (which only waits for LDS).
        __syncthreads();
        u32 page = page_table[pos >> 4];
        u32 slot = pos & 15u;
        KvGeo g = kv_geo(half_hd, n_kv_heads, q8);
        u64 k_off = kv_k_base(g, page, slot, kvh);
        u64 v_off = kv_v_base(g, page, slot, kvh);
        const float* vbase = v + (u64)kvh * head_dim;
        if (q8 != 0u) {
            u32 nblk = (head_dim + 31u) >> 5;
            for (u32 blk = lid; blk < nblk; blk += blockDim.x) {
                kv_store_block(kv_layer, k_off, blk, kbase, head_dim, kv_k_four(q8));
                kv_store_block(kv_layer, v_off, blk, vbase, head_dim, kv_v_four(q8));
            }
        } else if (lid < half_hd) {
            kv_store_word(kv_layer, k_off, lid, kbase, head_dim, 0u);
            kv_store_word(kv_layer, v_off, lid, vbase, head_dim, 0u);
        }
    }
}
"#;

/// Compiled hybrid op bundle (`LFM2`, `LFM3`, `Qwen3.5`) for `HipContext`.
pub struct HipHybridOps {
    _module: Arc<HipModule>,
    shortconv_step_f32: HipFunction,
    shortconv_step_q8_f32: HipFunction,
    ssm_conv_silu_f32: HipFunction,
    ssm_conv_silu_snap_f32: HipFunction,
    deltanet_step_f32: HipFunction,
    deltanet_step_hd128_f32: HipFunction,
    deltanet_step_tok_f32: HipFunction,
    deltanet_step_tok_snap_f32: HipFunction,
    deltanet_chunk_f32: HipFunction,
    qwen4_attn_f32: HipFunction,
    qwen4_attn_gqa_f32: HipFunction,
    qwen4_attn_gqa4_f32: HipFunction,
    qwen4_attn_merge_f32: HipFunction,
    kv_store_f32: HipFunction,
    kv_store_q8_f32: HipFunction,
    kv_store_q8_pos_f32: HipFunction,
    gated_rms_norm_f32: HipFunction,
    gated_rms_norm_q8_f32: HipFunction,
    gated_rms_norm_sig_q8_f32: HipFunction,
    split_qg_f32: HipFunction,
    silu_f32: HipFunction,
    mul_sigmoid_f32: HipFunction,
    mul_sigmoid_q8_f32: HipFunction,
    mul_head_sigmoid_f32: HipFunction,
    mul_head_sigmoid_q8_f32: HipFunction,
    post_rms_add_rms_norm_q8_f32: HipFunction,
    rope_ext_f32: HipFunction,
    rope_ext_kv_write_meta: HipFunction,
}

impl HipHybridOps {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        let src = crate::prelude::with_prelude(HYBRID_OPS_SRC, false);
        let module = Arc::new(ctx.compile_module(&src, "ocak_hip_hybrid_ops.hip", &[])?);
        Ok(Self {
            shortconv_step_f32: module.function("shortconv_step_f32")?,
            shortconv_step_q8_f32: module.function("shortconv_step_q8_f32")?,
            ssm_conv_silu_f32: module.function("ssm_conv_silu_f32")?,
            ssm_conv_silu_snap_f32: module.function("ssm_conv_silu_snap_f32")?,
            deltanet_step_f32: module.function("deltanet_step_f32")?,
            deltanet_step_hd128_f32: module.function("deltanet_step_hd128_f32")?,
            deltanet_step_tok_f32: module.function("deltanet_step_tok_f32")?,
            deltanet_step_tok_snap_f32: module.function("deltanet_step_tok_snap_f32")?,
            deltanet_chunk_f32: module.function("deltanet_chunk_f32")?,
            qwen4_attn_f32: module.function("qwen4_attn_f32")?,
            qwen4_attn_gqa_f32: module.function("qwen4_attn_gqa_f32")?,
            qwen4_attn_gqa4_f32: module.function("qwen4_attn_gqa4_f32")?,
            qwen4_attn_merge_f32: module.function("qwen4_attn_merge_f32")?,
            kv_store_f32: module.function("kv_store_f32")?,
            kv_store_q8_f32: module.function("kv_store_q8_f32")?,
            kv_store_q8_pos_f32: module.function("kv_store_q8_pos_f32")?,
            gated_rms_norm_f32: module.function("gated_rms_norm_f32")?,
            gated_rms_norm_q8_f32: module.function("gated_rms_norm_q8_f32")?,
            gated_rms_norm_sig_q8_f32: module.function("gated_rms_norm_sig_q8_f32")?,
            split_qg_f32: module.function("split_qg_f32")?,
            silu_f32: module.function("silu_f32")?,
            mul_sigmoid_f32: module.function("mul_sigmoid_f32")?,
            mul_sigmoid_q8_f32: module.function("mul_sigmoid_q8_f32")?,
            mul_head_sigmoid_f32: module.function("mul_head_sigmoid_f32")?,
            mul_head_sigmoid_q8_f32: module.function("mul_head_sigmoid_q8_f32")?,
            post_rms_add_rms_norm_q8_f32: module.function("post_rms_add_rms_norm_q8_f32")?,
            rope_ext_f32: module.function("rope_ext_f32")?,
            rope_ext_kv_write_meta: module.function("rope_ext_kv_write_meta")?,
            _module: module,
        })
    }

    pub fn shortconv_step_q8(
        &self,
        stream: &HipStream,
        bcx: &HipBuffer,
        cw: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_embd: u32,
        l_cache: u32,
    ) -> Result<(), HipError> {
        if !(2..=9).contains(&l_cache) {
            return Err(HipError::InvalidArg(format!("shortconv_step_q8 l_cache={l_cache} out of 2..=9")));
        }
        let n_blocks = n_embd.div_ceil(32);
        if n_blocks == 0 {
            return Ok(());
        }
        let mut bp = bcx.as_device_ptr();
        let mut wp = cw.as_device_ptr();
        let mut sp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut scp = xsc.as_device_ptr();
        let mut ne = n_embd;
        let mut lc = l_cache;
        let mut params: [*mut c_void; 8] = [
            &mut bp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut lc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.shortconv_step_q8_f32
                .launch(stream, (n_blocks.div_ceil(8), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn shortconv_step(
        &self,
        stream: &HipStream,
        bcx: &HipBuffer,
        cw: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        n_embd: u32,
        l_cache: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if !(2..=9).contains(&l_cache) {
            return Err(HipError::InvalidArg(format!("shortconv_step l_cache={l_cache} out of 2..=9")));
        }
        let mut bp = bcx.as_device_ptr();
        let mut wp = cw.as_device_ptr();
        let mut sp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut ne = n_embd;
        let mut lc = l_cache;
        let mut b = batch;
        let mut params: [*mut c_void; 7] = [
            &mut bp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut lc as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe {
            self.shortconv_step_f32
                .launch(stream, (n_embd.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn ssm_conv_silu(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        cw: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.ssm_conv_silu_rows(stream, x, cw, st, o, channels, k_conv, batch, channels, channels)
    }

    /// `ssm_conv_silu` with explicit input/output row strides (batch rows wider than `channels`).
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv_silu_rows(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        cw: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
        x_stride: u32,
        o_stride: u32,
    ) -> Result<(), HipError> {
        if !(2..=9).contains(&k_conv) {
            return Err(HipError::InvalidArg(format!("ssm_conv_silu k_conv={k_conv} out of 2..=9")));
        }
        let mut xp = x.as_device_ptr();
        let mut wp = cw.as_device_ptr();
        let mut sp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut ch = channels;
        let mut kc = k_conv;
        let mut b = batch;
        let mut xs = x_stride;
        let mut os_ = o_stride;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut os_ as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ssm_conv_silu_f32
                .launch(stream, (channels.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn ssm_conv_silu_snap(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        cw: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        snap: &HipBuffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
        n_snaps: u32,
    ) -> Result<(), HipError> {
        self.ssm_conv_silu_snap_rows(stream, x, cw, st, o, snap, channels, k_conv, batch, n_snaps, channels, channels)
    }

    /// `ssm_conv_silu_snap` with explicit input/output row strides (e.g. Qwen4's interleaved qkv|z rows).
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv_silu_snap_rows(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        cw: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        snap: &HipBuffer,
        channels: u32,
        k_conv: u32,
        batch: u32,
        n_snaps: u32,
        x_stride: u32,
        o_stride: u32,
    ) -> Result<(), HipError> {
        if !(2..=9).contains(&k_conv) {
            return Err(HipError::InvalidArg(format!("ssm_conv_silu_snap k_conv={k_conv} out of 2..=9")));
        }
        let mut xp = x.as_device_ptr();
        let mut wp = cw.as_device_ptr();
        let mut sp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut snp = snap.as_device_ptr();
        let mut ch = channels;
        let mut kc = k_conv;
        let mut b = batch;
        let mut ns = n_snaps;
        let mut xs = x_stride;
        let mut os = o_stride;
        let mut params: [*mut c_void; 11] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut snp as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ssm_conv_silu_snap_f32
                .launch(stream, (channels.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn deltanet_step_snap(
        &self,
        stream: &HipStream,
        qkv: &HipBuffer,
        alpha: &HipBuffer,
        beta: &HipBuffer,
        dt_bias: &HipBuffer,
        ssm_a: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        snap: &HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        n_snaps: u32,
    ) -> Result<(), HipError> {
        self.deltanet_step_snap_ab(
            stream, qkv, alpha, beta, dt_bias, ssm_a, st, o, snap, n_k_heads, n_v_heads, head_dim, eps, batch, n_snaps, n_v_heads,
        )
    }

    /// `deltanet_step_snap` with an explicit alpha/beta row stride (interleaved beta|alpha rows).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step_snap_ab(
        &self,
        stream: &HipStream,
        qkv: &HipBuffer,
        alpha: &HipBuffer,
        beta: &HipBuffer,
        dt_bias: &HipBuffer,
        ssm_a: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        snap: &HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        n_snaps: u32,
        ab_stride: u32,
    ) -> Result<(), HipError> {
        if head_dim == 0 || head_dim > 128 || n_k_heads == 0 || n_v_heads == 0 {
            return Err(HipError::InvalidArg(format!(
                "deltanet_step_snap invalid geometry head_dim={head_dim} (1..=128), n_k_heads={n_k_heads}, n_v_heads={n_v_heads}"
            )));
        }
        let mut qp = qkv.as_device_ptr();
        let mut ap = alpha.as_device_ptr();
        let mut bp = beta.as_device_ptr();
        let mut dp = dt_bias.as_device_ptr();
        let mut sap = ssm_a.as_device_ptr();
        let mut stp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut snp = snap.as_device_ptr();
        let mut nkh = n_k_heads;
        let mut nvh = n_v_heads;
        let mut hd = head_dim;
        let mut eps = eps;
        let mut b = batch;
        let mut ns = n_snaps;
        let mut abs = ab_stride;
        let mut params: [*mut c_void; 15] = [
            &mut qp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut sap as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut snp as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut abs as *mut _ as *mut c_void,
        ];
        let gx = (n_v_heads * head_dim).div_ceil(8);
        unsafe {
            self.deltanet_step_tok_snap_f32
                .launch(stream, (gx, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn deltanet_step(
        &self,
        stream: &HipStream,
        qkv: &HipBuffer,
        alpha: &HipBuffer,
        beta: &HipBuffer,
        dt_bias: &HipBuffer,
        ssm_a: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.deltanet_step_ab(
            stream, qkv, alpha, beta, dt_bias, ssm_a, st, o, n_k_heads, n_v_heads, head_dim, eps, batch, n_v_heads,
        )
    }

    /// `deltanet_step` with an explicit alpha/beta row stride: a batch chunk's beta|alpha rows are
    /// interleaved in the ba projection output, so consecutive tokens are `ab_stride` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step_ab(
        &self,
        stream: &HipStream,
        qkv: &HipBuffer,
        alpha: &HipBuffer,
        beta: &HipBuffer,
        dt_bias: &HipBuffer,
        ssm_a: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        ab_stride: u32,
    ) -> Result<(), HipError> {
        if head_dim == 0 || head_dim > 128 || n_k_heads == 0 || n_v_heads == 0 || (batch >= 16 && !head_dim.is_multiple_of(32)) {
            return Err(HipError::InvalidArg(format!(
                "deltanet_step invalid geometry head_dim={head_dim} (1..=128), n_k_heads={n_k_heads}, n_v_heads={n_v_heads}"
            )));
        }
        let mut qp = qkv.as_device_ptr();
        let mut ap = alpha.as_device_ptr();
        let mut bp = beta.as_device_ptr();
        let mut dp = dt_bias.as_device_ptr();
        let mut sap = ssm_a.as_device_ptr();
        let mut stp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut nkh = n_k_heads;
        let mut nvh = n_v_heads;
        let mut hd = head_dim;
        let mut eps = eps;
        let mut b = batch;
        let mut ab = ab_stride;
        let mut params: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut sap as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ab as *mut _ as *mut c_void,
        ];
        if batch < 16 {
            let gx = (n_v_heads * head_dim).div_ceil(8);
            unsafe { self.deltanet_step_tok_f32.launch(stream, (gx, 1, 1), (256, 1, 1), 0, &mut params) }
        } else {
            let gx = (n_v_heads * head_dim).div_ceil(32);
            let f = if head_dim == 128 {
                &self.deltanet_step_hd128_f32
            } else {
                &self.deltanet_step_f32
            };
            unsafe { f.launch(stream, (gx, 1, 1), (256, 1, 1), 0, &mut params) }
        }
    }

    /// Chunkwise Gated DeltaNet recurrence (WY solve, 16-token chunks). Requires head_dim == 128.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_chunk(
        &self,
        stream: &HipStream,
        qkv: &HipBuffer,
        alpha: &HipBuffer,
        beta: &HipBuffer,
        dt_bias: &HipBuffer,
        ssm_a: &HipBuffer,
        st: &HipBuffer,
        o: &HipBuffer,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        ab_stride: u32,
    ) -> Result<(), HipError> {
        if head_dim != 128 || n_k_heads == 0 || n_v_heads == 0 {
            return Err(HipError::InvalidArg(format!(
                "deltanet_chunk invalid geometry head_dim={head_dim} (must be 128), n_k_heads={n_k_heads}, n_v_heads={n_v_heads}"
            )));
        }
        let mut qp = qkv.as_device_ptr();
        let mut ap = alpha.as_device_ptr();
        let mut bp = beta.as_device_ptr();
        let mut dp = dt_bias.as_device_ptr();
        let mut sap = ssm_a.as_device_ptr();
        let mut stp = st.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut nkh = n_k_heads;
        let mut nvh = n_v_heads;
        let mut hd = head_dim;
        let mut eps = eps;
        let mut b = batch;
        let mut ab = ab_stride;
        let mut params: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut sap as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ab as *mut _ as *mut c_void,
        ];
        let gx = (n_v_heads * head_dim).div_ceil(32);
        unsafe { self.deltanet_chunk_f32.launch(stream, (gx, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Dense causal GQA attention over an f32 KV cache: `q[n_heads, hd]`, `kv{n_k,v}[n_pos, n_kv, hd]`,
    /// `o[n_heads, hd]`. One warp per query head, `scale` applied to q.
    #[allow(clippy::too_many_arguments)]
    /// Number of position splits used by decode-sized `qwen4_attn_split` launches.
    pub const QWEN4_ATTN_SPLITS: u32 = 8;
    /// Maximum `n_splits` accepted by `qwen4_attn_split` (the kernel's `QA_MAX_BLOCK_SPLITS`).
    pub const QWEN4_ATTN_MAX_SPLITS: u32 = 16;

    /// Causal GQA attention over an f32 KV cache for `n_tokens` consecutive tokens starting at `pos0`
    /// (token `t` attends to `0..=pos0+t`): 8-warp Split-K Flash Decoding per (head, token).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        o: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        scale: f32,
        kv_q8: bool,
    ) -> Result<(), HipError> {
        self.qwen4_attn_impl(
            stream, q, kvk, kvv, o, pos_buf, n_heads, n_kv, head_dim, pos0, n_tokens, scale, kv_q8, None, 1,
        )
    }

    /// Causal GQA attention with block-level Split-K: each (token, head) is split over `n_splits`
    /// workgroups (up to 16) whose partial softmax states are merged through `scratch`
    /// (`n_tokens * n_heads * n_splits * (head_dim + 2)` floats). The per-token arithmetic depends
    /// only on its position, so single-token and batched launches stay bit-identical.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn_split(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        o: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        scale: f32,
        kv_q8: bool,
        scratch: &HipBuffer,
        n_splits: u32,
    ) -> Result<(), HipError> {
        if n_splits <= 1 {
            return self.qwen4_attn(
                stream, q, kvk, kvv, o, pos_buf, n_heads, n_kv, head_dim, pos0, n_tokens, scale, kv_q8,
            );
        }
        if n_splits > Self::QWEN4_ATTN_MAX_SPLITS {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_split n_splits={n_splits} > {}",
                Self::QWEN4_ATTN_MAX_SPLITS
            )));
        }
        let need = n_tokens as usize * n_heads as usize * n_splits as usize * (head_dim as usize + 2) * 4;
        if scratch.size() < need {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_split scratch {} bytes < required {need}",
                scratch.size()
            )));
        }
        self.qwen4_attn_impl(
            stream,
            q,
            kvk,
            kvv,
            o,
            pos_buf,
            n_heads,
            n_kv,
            head_dim,
            pos0,
            n_tokens,
            scale,
            kv_q8,
            Some(scratch),
            n_splits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_attn_impl(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        o: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&HipBuffer>,
        n_splits: u32,
    ) -> Result<(), HipError> {
        if n_heads == 0 || n_kv == 0 || !n_heads.is_multiple_of(n_kv) || head_dim == 0 || head_dim > 256 {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn invalid geometry heads={n_heads}/{n_kv} head_dim={head_dim} (1..=256)"
            )));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        if n_splits == 1 && n_tokens > 5 && std::env::var("OCAK_QWEN4_DENSE_GQA").map_or(true, |v| v != "0") {
            let groups_per_kv = (n_heads / n_kv).div_ceil(8u32);
            let old_gqa = std::env::var_os("OCAK_QWEN4_DENSE_GQA_OLD").is_some();
            let mut qp = q.as_device_ptr();
            let mut kp = kvk.as_device_ptr();
            let mut vp = kvv.as_device_ptr();
            let mut op = o.as_device_ptr();
            let mut pp = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
            let mut nh = n_heads;
            let mut nk = n_kv;
            let mut hd = head_dim;
            let mut p0 = pos0;
            let mut nt = n_tokens;
            let mut sc = scale;
            let mut q8 = u32::from(kv_q8);
            let mut params: [*mut c_void; 12] = [
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nk as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut p0 as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut q8 as *mut _ as *mut c_void,
            ];
            let (func, block) = if old_gqa {
                (&self.qwen4_attn_gqa_f32, 256u32)
            } else {
                (&self.qwen4_attn_gqa4_f32, 64u32)
            };
            unsafe { func.launch(stream, (n_kv, n_tokens, groups_per_kv), (block, 1, 1), 0, &mut params)? };
            return Ok(());
        }
        let mut qp = q.as_device_ptr();
        let mut kp = kvk.as_device_ptr();
        let mut vp = kvv.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut pp = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut nh = n_heads;
        let mut nk = n_kv;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut nt = n_tokens;
        let mut sc = scale;
        let mut q8 = u32::from(kv_q8);
        let mut sp = scratch.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut ns = n_splits;
        let mut params: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qwen4_attn_f32
                .launch(stream, (n_heads, n_tokens, n_splits), (256, 1, 1), 0, &mut params)?
        };
        if n_splits > 1 {
            let sp = scratch.expect("split attention without scratch");
            self.qwen4_attn_merge(stream, sp, o, n_heads, head_dim, n_tokens, n_splits)?;
        }
        Ok(())
    }

    /// Merges `n_splits` partial softmax states in `scratch` (`[n_tokens][n_heads][n_splits][hd+2]`)
    /// into `o` (`[n_tokens][n_heads][hd]`). Shared by dense and sparse block-split attention.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn_merge(
        &self,
        stream: &HipStream,
        scratch: &HipBuffer,
        o: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        n_tokens: u32,
        n_splits: u32,
    ) -> Result<(), HipError> {
        if n_splits <= 1 || n_tokens == 0 {
            return Ok(());
        }
        if n_splits > Self::QWEN4_ATTN_MAX_SPLITS {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_merge n_splits={n_splits} > {}",
                Self::QWEN4_ATTN_MAX_SPLITS
            )));
        }
        let need = n_tokens as usize * n_heads as usize * n_splits as usize * (head_dim as usize + 2) * 4;
        if scratch.size() < need {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_merge scratch {} bytes < required {need}",
                scratch.size()
            )));
        }
        let mut sp_ptr = scratch.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut ns = n_splits;
        let mut merge_params: [*mut c_void; 5] = [
            &mut sp_ptr as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qwen4_attn_merge_f32
                .launch(stream, (n_heads, n_tokens, 1), (256, 1, 1), 0, &mut merge_params)
        }
    }

    /// Q8 KV store for `batch` rows at `pos_buf[1] + t`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_q8(
        &self,
        stream: &HipStream,
        dst: &HipBuffer,
        src: &HipBuffer,
        pos_buf: &HipBuffer,
        row: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if row == 0 || !row.is_multiple_of(32) || batch == 0 {
            return Err(HipError::InvalidArg(format!("kv_store_q8 invalid row={row} batch={batch}")));
        }
        let mut dp = dst.as_device_ptr();
        let mut sp = src.as_device_ptr();
        let mut pp = pos_buf.as_device_ptr();
        let mut r = row;
        let mut b = batch;
        let mut params: [*mut c_void; 5] = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let blocks = (batch as u64) * (row as u64 / 32u64);
        unsafe {
            self.kv_store_q8_f32
                .launch(stream, (blocks.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Q8 KV store for one row at a scalar position.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_q8_pos(&self, stream: &HipStream, dst: &HipBuffer, src: &HipBuffer, pos: u32, row: u32) -> Result<(), HipError> {
        if row == 0 || !row.is_multiple_of(32) {
            return Err(HipError::InvalidArg(format!("kv_store_q8_pos invalid row={row}")));
        }
        let mut dp = dst.as_device_ptr();
        let mut sp = src.as_device_ptr();
        let mut p = pos;
        let mut r = row;
        let mut params: [*mut c_void; 4] = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
        ];
        let blocks = row / 32;
        unsafe {
            self.kv_store_q8_pos_f32
                .launch(stream, (blocks.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// `dst[(pos+b)*row ..] = src[b*row ..]` for `batch` rows, with `pos` read from a device buffer: the
    /// append offset is not baked into the launch, so a captured graph replays at any position.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(
        &self,
        stream: &HipStream,
        dst: &HipBuffer,
        src: &HipBuffer,
        pos_buf: &HipBuffer,
        row: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut dp = dst.as_device_ptr();
        let mut sp = src.as_device_ptr();
        let mut pp = pos_buf.as_device_ptr();
        let mut r = row;
        let mut params: [*mut c_void; 4] = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_store_f32
                .launch(stream, (row.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn gated_rms_norm_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        z: &HipBuffer,
        o: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        if head_dim == 0 || !head_dim.is_multiple_of(32) {
            return Err(HipError::InvalidArg(format!(
                "gated_rms_norm_q8 head_dim={head_dim} must be non-zero multiple of 32"
            )));
        }
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut zp = z.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut eps = eps;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gated_rms_norm_q8_f32
                .launch(stream, (n_heads, 1, 1), (128, 1, 1), 0, &mut params)
        }
    }

    /// Qwen4's gated RMS norm: `o = x * rsqrt(mean(x^2)+eps) * w * sigmoid(z)`, also writing the Q8 form of `o`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_rms_norm_sig_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        z: &HipBuffer,
        o: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        self.gated_rms_norm_sig_q8_batch(stream, x, w, z, o, xq, xsc, n_heads, head_dim, eps, 1, n_heads * head_dim)
    }

    /// `gated_rms_norm_sig_q8` for `batch` tokens: `x`/`o` are contiguous per token, `z` rows are
    /// `z_stride` apart, and the Q8 blocks are written for the whole batch.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_rms_norm_sig_q8_batch(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        z: &HipBuffer,
        o: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
        z_stride: u32,
    ) -> Result<(), HipError> {
        if head_dim == 0 || !head_dim.is_multiple_of(32) {
            return Err(HipError::InvalidArg(format!(
                "gated_rms_norm_sig_q8 head_dim={head_dim} must be non-zero multiple of 32"
            )));
        }
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut zp = z.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut eps = eps;
        let mut bt = batch;
        let mut zs = z_stride;
        let mut params: [*mut c_void; 11] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut bt as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gated_rms_norm_sig_q8_f32
                .launch(stream, (n_heads, batch, 1), (128, 1, 1), 0, &mut params)
        }
    }

    pub fn mul_sigmoid_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        g: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut gp = g.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        let n_blocks = n.div_ceil(32);
        if n_blocks == 0 {
            return Ok(());
        }
        unsafe {
            self.mul_sigmoid_q8_f32
                .launch(stream, (n_blocks.div_ceil(8), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn mul_head_sigmoid_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        g: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
    ) -> Result<(), HipError> {
        if head_dim == 0 {
            return Err(HipError::InvalidArg("mul_head_sigmoid_q8 head_dim must be > 0".into()));
        }
        let mut xp = x.as_device_ptr();
        let mut gp = g.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let total_blks = (n_heads * head_dim).div_ceil(32);
        if total_blks == 0 {
            return Ok(());
        }
        unsafe {
            self.mul_head_sigmoid_q8_f32
                .launch(stream, (total_blks.div_ceil(8), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn post_rms_add_rms_norm_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        r: &HipBuffer,
        w_post: &HipBuffer,
        w_next: &HipBuffer,
        y: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut rp = r.as_device_ptr();
        let mut wpp = w_post.as_device_ptr();
        let mut wnp = w_next.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut n = n;
        let mut eps = eps;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut wpp as *mut _ as *mut c_void,
            &mut wnp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.post_rms_add_rms_norm_q8_f32
                .launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn gated_rms_norm(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        z: &HipBuffer,
        o: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut zp = z.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut eps = eps;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gated_rms_norm_f32
                .launch(stream, (n_heads, batch, 1), (128, 1, 1), 0, &mut params)
        }
    }

    pub fn split_qg(
        &self,
        stream: &HipStream,
        qg: &HipBuffer,
        q: &HipBuffer,
        g: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut qgp = qg.as_device_ptr();
        let mut qp = q.as_device_ptr();
        let mut gp = g.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut params: [*mut c_void; 5] = [
            &mut qgp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let total = n_heads * head_dim;
        unsafe {
            self.split_qg_f32
                .launch(stream, (total.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Plain SiLU (`y = silu(x)`), elementwise; `y` may alias `x`.
    pub fn silu(&self, stream: &HipStream, x: &HipBuffer, y: &HipBuffer, n: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 3] = [
            &mut yp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.silu_f32.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn mul_sigmoid(&self, stream: &HipStream, x: &HipBuffer, g: &HipBuffer, n: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut gp = g.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mul_sigmoid_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn mul_head_sigmoid(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        g: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut gp = g.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut params: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let total = n_heads * head_dim;
        unsafe {
            self.mul_head_sigmoid_f32
                .launch(stream, (total.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn rope_ext(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        k: &HipBuffer,
        factors: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mode: u32,
        freq_base: f32,
        use_factors: bool,
        batch: u32,
    ) -> Result<(), HipError> {
        self.rope_ext_or_meta(
            stream,
            q,
            k,
            factors,
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            pos0,
            None,
            mode,
            freq_base,
            use_factors,
            batch,
        )
    }

    pub fn rope_ext_or_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        k: &HipBuffer,
        factors: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        step_meta: Option<&HipBuffer>,
        mode: u32,
        freq_base: f32,
        use_factors: bool,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut qp = q.as_device_ptr();
        let mut kp = k.as_device_ptr();
        let mut fp = factors.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut p0 = pos0;
        let mut mp = step_meta.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut md = mode;
        let mut fb = freq_base;
        let mut uf = u32::from(use_factors);
        let mut params: [*mut c_void; 12] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut uf as *mut _ as *mut c_void,
        ];
        if n_rot > 512 || !n_rot.is_multiple_of(2) || n_rot > head_dim {
            return Err(HipError::InvalidArg(format!(
                "rope_ext invalid n_rot={n_rot} for head_dim={head_dim}"
            )));
        }
        if batch == 0 || n_rot == 0 {
            return Ok(());
        }
        unsafe { self.rope_ext_f32.launch(stream, (1, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn rope_ext_kv_write_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        factors: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        step_meta: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        freq_base: f32,
        mode: u32,
        use_factors: bool,
        q8: u32,
    ) -> Result<(), HipError> {
        let mut qp = q.as_device_ptr();
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut fp = factors.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut mp = step_meta.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut fb = freq_base;
        let mut md = mode;
        let mut uf = u32::from(use_factors);
        let mut qkv8 = q8;
        let mut params: [*mut c_void; 15] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut uf as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rope_ext_kv_write_meta
                .launch(stream, (n_heads + n_kv_heads, 1, 1), (128, 1, 1), 0, &mut params)
        }
    }
}
