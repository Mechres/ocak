//! Dense transformer HIP compute kernels for `HipExec`:
//! `embed`, `add`, `add_bias`, `add_rms_norm`, `rms_norm_heads`, `rope`,
//! paged FP16 `kv_write`, `attention_decode`, `attention_prefill`, `swiglu`, and 2-pass `argmax`.
#![allow(clippy::too_many_arguments)]
use crate::ffi::HipError;
use crate::kernels::HipWType;
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use std::ffi::c_void;
use std::sync::Arc;

pub const DENSE_OPS_SRC: &str = r#"
// Head-width limits of the attention kernels: 4 register pairs per lane / 128-pair LDS pages cover head_dim <= 256;
// the module compiled with -DHD_WIDE covers head_dim <= 512 (Gemma 4 global layers).
#ifdef HD_WIDE
#define HD_PAIRS 8
#define HD_HALF 256
#else
#define HD_PAIRS 4
#define HD_HALF 128
#endif
// ---------------------------------------------------------------------------
// Packed Q8 KV cache helpers (byte layout identical to ocak-vk shaders):
// a K/V row of `pairs` values is split into 16-pair blocks (32 floats):
// [8 u32 data words (4 int8 each)][1 u32 word holding the f32 scale bits].
// `q8 == 0` keeps the legacy packed FP16 layout (1 u32 = 2 f16 halves per pair).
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

// Writes one KV word. FP16: `widx` is a pair index into `row` (2 f16 halves).
// Q8: `widx` is a word index; widx%9==8 stores the block's f32 scale, the
// other 8 words store 4 int8 values each. Reads past `nvals` are clamped to 0.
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

// Writes one full Q8 block (32 source values -> 8 int8 data words + f32 scale).
// One invocation reads the block once, replacing 9 redundant `kv_store_word` calls.
// Byte order and scale bits are identical to `kv_store_word` / ocak-vk kv_write.comp.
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
// 1. Embedding lookup & dequantization (uses unified 23-format dequant_elem from prelude)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void embed_token(
    const u8* __restrict__ w,
    const u32* __restrict__ tbl,
    float* __restrict__ out,
    u32 token,
    u32 n_embd,
    u32 row_bytes,
    u32 wtype
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_embd) return;
    out[i] = dequant_elem(w + (u64)token * row_bytes, tbl, i, wtype);
}

// Device-meta variant for HIP Graph decode: reads token from step_meta[0].
extern "C" __global__ __launch_bounds__(256)
void embed_token_meta(
    const u8* __restrict__ w,
    const u32* __restrict__ tbl,
    const u32* __restrict__ step_meta,
    float* __restrict__ out,
    u32 n_embd,
    u32 row_bytes,
    u32 wtype
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_embd) return;
    u32 token = step_meta[0];
    out[i] = dequant_elem(w + (u64)token * row_bytes, tbl, i, wtype);
}

extern "C" __global__ __launch_bounds__(256)
void embed_tokens_batch(
    const u8* __restrict__ w,
    const u32* __restrict__ tbl,
    const u32* __restrict__ tokens,
    float* __restrict__ out,
    u32 n_embd,
    u32 row_bytes,
    u32 wtype,
    u32 batch
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    if (i >= n_embd || t >= batch) return;
    u32 tok = tokens[t];
    out[(u64)t * n_embd + i] = dequant_elem(w + (u64)tok * row_bytes, tbl, i, wtype);
}

// ---------------------------------------------------------------------------
// 2. Elementwise add, bias add, fused add+rms_norm, per-head rms_norm, swiglu
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ y,
    u32 n
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

extern "C" __global__ __launch_bounds__(256)
void add_bias_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    u32 dim,
    u32 batch
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    if (i < dim && t < batch) y[(u64)t * dim + i] += bias[i];
}

// Fused residual add + RMSNorm: x[row] += r[row]; y[row] = rms_norm(x[row], w, eps)
extern "C" __global__ __launch_bounds__(256)
void add_rms_norm_f32(
    float* __restrict__ x,
    const float* __restrict__ r,
    const float* __restrict__ w,
    float* __restrict__ y,
    u32 n,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 row = blockIdx.x;
    float* xr = x + (u64)row * n;
    const float* rr = r + (u64)row * n;
    float* yr = y + (u64)row * n;

    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = xr[i] + rr[i];
        xr[i] = v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float scale = rsqrtf(smem[0] / (float)n + eps);
    for (u32 i = lid; i < n; i += 256u) {
        yr[i] = xr[i] * scale * w[i];
    }
}

extern "C" __global__ __launch_bounds__(64)
void rms_norm_heads_f32(
    float* __restrict__ x,
    const float* __restrict__ w,
    u32 head_dim,
    u32 n_heads,
    float eps
) {
    __shared__ float smem[2];
    u32 lid = threadIdx.x;
    u32 h = blockIdx.x; // covers n_heads * batch
    float* xr = x + (u64)h * head_dim;

    float ss = 0.0f;
    for (u32 i = lid; i < head_dim; i += 64u) {
        float v = xr[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    lds_barrier();
    float scale = rsqrtf((smem[0] + smem[1]) / (float)head_dim + eps);
    for (u32 i = lid; i < head_dim; i += 64u) {
        xr[i] = xr[i] * scale * w[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32 n
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void swiglu_oai_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32 n,
    float alpha,
    float limit
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        float g = fminf(gate[i], limit);
        float u = fmaxf(-limit, fminf(limit, up[i]));
        out[i] = (g / (1.0f + __expf(-alpha * g))) * (u + 1.0f);
    }
}

__device__ __forceinline__ float gelu_tanh(float g) {
    float t = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    t = fminf(fmaxf(t, -20.0f), 20.0f);
    return 0.5f * g * (1.0f + tanhf(t));
}

// Gated GELU (tanh form, Gemma): out = gelu(gate) * up.
extern "C" __global__ __launch_bounds__(256)
void geglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32 n
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) out[i] = gelu_tanh(gate[i]) * up[i];
}

// In-place logit soft-capping: x = tanh(x / cap) * cap.
extern "C" __global__ __launch_bounds__(256)
void softcap_f32(
    float* __restrict__ x,
    float cap,
    u32 n
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

// Gemma 4 per-layer inputs: out[layer][tok][d] = (rms_norm(proj * proj_scale) * w + raw[tok][layer * d + :] * sqrt(d)) / sqrt(2).
// proj / out are [layer][tok_stride][d], raw is [tok][n_layer * d]. Grid: (n_layer, batch), Block: 64.
extern "C" __global__ __launch_bounds__(64)
void ple_combine_f32(
    const float* __restrict__ proj,
    const float* __restrict__ raw,
    const float* __restrict__ w,
    float* __restrict__ out,
    u32 d,
    u32 n_layer,
    u32 tok_stride,
    float eps,
    float proj_scale
) {
    __shared__ float smem[2];
    u32 layer = blockIdx.x;
    u32 tok = blockIdx.y;
    u32 lid = threadIdx.x;
    u64 base = ((u64)layer * tok_stride + tok) * d;
    float ss = 0.0f;
    for (u32 i = lid; i < d; i += 64u) {
        float v = proj[base + i] * proj_scale;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    lds_barrier();
    float sc = rsqrtf((smem[0] + smem[1]) / (float)d + eps);
    float es = sqrtf((float)d);
    for (u32 i = lid; i < d; i += 64u) {
        float e = raw[(u64)tok * n_layer * d + (u64)layer * d + i] * es;
        out[base + i] = (proj[base + i] * proj_scale * sc * w[i] + e) * 0.70710678118654752f;
    }
}

// In-place x[i] *= s.
extern "C" __global__ __launch_bounds__(256)
void scale_f32(
    float* __restrict__ x,
    float s,
    u32 n
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) x[i] *= s;
}

// Fused RMSNorm + Q8 activation quantize (single row, n % 32 == 0).
extern "C" __global__ __launch_bounds__(256)
void rms_norm_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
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
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = x[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0u) smem[warp] = ss;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float scale = rsqrtf(smem[0] / (float)n + eps);
    u32 n_blocks = (n + 31u) >> 5;
    for (u32 blk = warp; blk < n_blocks; blk += 8u) {
        u32 idx = blk * 32u + lane;
        float v = 0.0f;
        if (idx < n) {
            v = x[idx] * scale * w[idx];
            y[idx] = v;
        }
        warp_quant_q8_block(v, lane, blk, xq, xsc);
    }
}

// Fused residual add + RMSNorm + Q8 activation quantize (single row; tails zero-padded for Q8).
extern "C" __global__ __launch_bounds__(256)
void add_rms_norm_q8_f32(
    float* __restrict__ x,
    const float* __restrict__ r,
    const float* __restrict__ w,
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
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = x[i] + r[i];
        x[i] = v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0u) smem[warp] = ss;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float scale = rsqrtf(smem[0] / (float)n + eps);
    u32 n_blocks = (n + 31u) >> 5;
    for (u32 blk = warp; blk < n_blocks; blk += 8u) {
        u32 idx = blk * 32u + lane;
        float v = 0.0f;
        if (idx < n) {
            v = x[idx] * scale * w[idx];
            y[idx] = v;
        }
        warp_quant_q8_block(v, lane, blk, xq, xsc);
    }
}

// Fused SwiGLU + Q8 activation quantize (1 warp per 32-element block, 8 blocks/WG; tails zero-padded).
extern "C" __global__ __launch_bounds__(256)
void swiglu_q8_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n
) {
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    if (blk >= ((n + 31u) >> 5)) return;
    u32 idx = blk * 32u + lane;
    float v = 0.0f;
    if (idx < n) {
        float g = gate[idx];
        v = (g / (1.0f + __expf(-g))) * up[idx];
        out[idx] = v;
    }
    warp_quant_q8_block(v, lane, blk, xq, xsc);
}

// Fused clamped SwiGLU (gpt-oss) + Q8 activation quantize.
extern "C" __global__ __launch_bounds__(256)
void swiglu_oai_q8_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    float alpha,
    float limit
) {
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    if (blk >= ((n + 31u) >> 5)) return;
    u32 idx = blk * 32u + lane;
    float v = 0.0f;
    if (idx < n) {
        float g = fminf(gate[idx], limit);
        float u = fmaxf(-limit, fminf(limit, up[idx]));
        v = (g / (1.0f + __expf(-alpha * g))) * (u + 1.0f);
        out[idx] = v;
    }
    warp_quant_q8_block(v, lane, blk, xq, xsc);
}

// Fused GeGLU + Q8 activation quantize (same layout as swiglu_q8_f32).
extern "C" __global__ __launch_bounds__(256)
void geglu_q8_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n
) {
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    if (blk >= ((n + 31u) >> 5)) return;
    u32 idx = blk * 32u + lane;
    float v = 0.0f;
    if (idx < n) {
        v = gelu_tanh(gate[idx]) * up[idx];
        out[idx] = v;
    }
    warp_quant_q8_block(v, lane, blk, xq, xsc);
}

// Fused RoPE(Q) + RoPE(K) + paged FP16/Q8 KV write for 1-token decode (pos from step_meta[1]).
// Grid: (n_heads + n_kv_heads, 1, 1), Block: (128, 1, 1) (supports head_dim <= 256).
extern "C" __global__ __launch_bounds__(128)
void rope_qk_kv_write_meta(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    const u32* __restrict__ step_meta,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 n_rot,
    float rope_base,
    u32 mode,
    u32 q8
) {
    u32 bid = blockIdx.x;
    u32 lid = threadIdx.x;
    u32 pos = step_meta[1];
    u32 rpos = pos + step_meta[2];  // RoPE position (M-RoPE models after an image differ from the KV slot)
    u32 half_rot = n_rot >> 1;
    u32 half_hd = head_dim >> 1;

    if (bid < n_heads) {
        // Apply RoPE to Q head `bid`
        if (lid < half_rot) {
            float freq = powf(rope_base, -(2.0f * (float)lid) / (float)n_rot);
            float c, s;
            sincosf((float)rpos * freq, &s, &c);
            float* base = q + (u64)bid * head_dim;
            u32 i0 = (mode == 0u) ? (2u * lid) : lid;
            u32 i1 = (mode == 0u) ? (2u * lid + 1u) : (lid + half_rot);
            float x0 = base[i0], x1 = base[i1];
            base[i0] = __fmaf_rn(x0, c, -(x1 * s));
            base[i1] = __fmaf_rn(x0, s, x1 * c);
        }
    } else {
        // Apply RoPE to K head `kvh` AND immediately write K, V head `kvh` to the KV page.
        u32 kvh = bid - n_heads;
        if (kvh >= n_kv_heads) return;
        float* kbase = k + (u64)kvh * head_dim;
        if (lid < half_rot) {
            float freq = powf(rope_base, -(2.0f * (float)lid) / (float)n_rot);
            float c, s;
            sincosf((float)rpos * freq, &s, &c);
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

// ---------------------------------------------------------------------------
// 3. RoPE (single or batched, mode 0 = adjacent pairs, mode 1 = NeoX split halves)
//    Hoists powf/sincosf into LDS once per token (n_heads x fewer transcendentals).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void rope_f32(
    float* __restrict__ x,
    u32 n_heads,
    u32 head_dim,
    u32 n_rot,
    u32 pos0,
    const u32* __restrict__ step_meta,
    float rope_base,
    u32 mode,
    u32 batch
) {
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    u32 half_rot = n_rot >> 1;
    u32 lid = threadIdx.x;
    u32 t = blockIdx.y;
    if (t >= batch) return;

    u32 p0 = step_meta ? (step_meta[1] + step_meta[2]) : pos0;
    float pos = (float)(p0 + t);
    if (lid < half_rot) {
        float freq = powf(rope_base, -(2.0f * (float)lid) / (float)n_rot);
        float c, s;
        sincosf(pos * freq, &s, &c);
        s_cos[lid] = c;
        s_sin[lid] = s;
    }
    lds_barrier();

    u32 total_per_tok = n_heads * half_rot;
    for (u32 idx = blockIdx.x * 256u + lid; idx < total_per_tok; idx += gridDim.x * 256u) {
        u32 h = idx / half_rot;
        u32 j = idx % half_rot;
        float c = s_cos[j];
        float s = s_sin[j];
        float* base = x + ((u64)t * n_heads + h) * head_dim;
        u32 i0 = (mode == 0u) ? (2u * j) : j;
        u32 i1 = (mode == 0u) ? (2u * j + 1u) : (j + half_rot);
        float x0 = base[i0];
        float x1 = base[i1];
        base[i0] = __fmaf_rn(x0, c, -(x1 * s));
        base[i1] = __fmaf_rn(x0, s, x1 * c);
    }
}

extern "C" __global__ __launch_bounds__(256)
void rope_f32_meta(
    float* __restrict__ x,
    const u32* __restrict__ step_meta,
    u32 n_heads,
    u32 head_dim,
    u32 n_rot,
    float rope_base,
    u32 mode
) {
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    u32 half_rot = n_rot >> 1;
    u32 lid = threadIdx.x;
    float pos = (float)(step_meta[1] + step_meta[2]);
    if (lid < half_rot) {
        float freq = powf(rope_base, -(2.0f * (float)lid) / (float)n_rot);
        float c, s;
        sincosf(pos * freq, &s, &c);
        s_cos[lid] = c;
        s_sin[lid] = s;
    }
    lds_barrier();

    u32 total = n_heads * half_rot;
    for (u32 idx = blockIdx.x * 256u + lid; idx < total; idx += gridDim.x * 256u) {
        u32 h = idx / half_rot;
        u32 j = idx % half_rot;
        float c = s_cos[j];
        float s = s_sin[j];
        float* base = x + (u64)h * head_dim;
        u32 i0 = (mode == 0u) ? (2u * j) : j;
        u32 i1 = (mode == 0u) ? (2u * j + 1u) : (j + half_rot);
        float x0 = base[i0];
        float x1 = base[i1];
        base[i0] = __fmaf_rn(x0, c, -(x1 * s));
        base[i1] = __fmaf_rn(x0, s, x1 * c);
    }
}

// Batched interleaved multi-section RoPE (Qwen3-VL image patches, llama.cpp IMROPE): token `t` has its own
// (t, h, w) ids in pos[t*3..]; the fourth id is 0. Grid: (n_heads + n_kv_heads, batch), Block: 128.
extern "C" __global__ __launch_bounds__(128)
void rope_imrope_batch_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ pos,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 n_rot,
    float rope_base,
    u32 sec0,
    u32 sec1,
    u32 sec2,
    u32 sect_dims
) {
    u32 wg = blockIdx.x;
    u32 t = blockIdx.y;
    u32 half_rot = n_rot >> 1;
    int pt = pos[t * 3u];
    int ph = pos[t * 3u + 1u];
    int pw = pos[t * 3u + 2u];
    float* base;
    if (wg < n_heads) {
        base = q + ((u64)t * n_heads + wg) * head_dim;
    } else {
        u32 h = wg - n_heads;
        if (h >= n_kv_heads) return;
        base = k + ((u64)t * n_kv_heads + h) * head_dim;
    }
    for (u32 i = threadIdx.x; i < half_rot; i += 128u) {
        u32 sector = i % sect_dims;
        int p = 0;
        if (sector % 3u == 1u && sector < 3u * sec1) {
            p = ph;
        } else if (sector % 3u == 2u && sector < 3u * sec2) {
            p = pw;
        } else if (sector % 3u == 0u && sector < 3u * sec0) {
            p = pt;
        }
        float freq = powf(rope_base, -(2.0f * (float)i) / (float)n_rot);
        float c, s;
        sincosf((float)p * freq, &s, &c);
        float x0 = base[i];
        float x1 = base[i + half_rot];
        base[i] = x0 * c - x1 * s;
        base[i + half_rot] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------
// 4. Paged KV write (16 tokens/page). FP16: packed u16 pairs in u32; Q8: exact
//    ocak-vk kv_write.comp layout (16 pairs/block, 8 int8 words + f32 scale).
//    Layout: kv[layer_off + page * 16 * (rowk + rowv) + (is_v ? 16 * rowk : 0) + slot * (is_v ? rowv : rowk) + w]
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void kv_write_f16(
    const float* __restrict__ k,
    const float* __restrict__ v,
    u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    u32 pos0,
    const u32* __restrict__ step_meta,
    u32 kv_dim,
    u32 batch,
    u32 q8
) {
    u32 half_kv = kv_dim >> 1;
    u32 nblk = (kv_dim + 31u) >> 5;
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    // Q8: one invocation per 32-value block; FP16: one per packed pair.
    if (i >= (q8 ? nblk : half_kv) || t >= batch) return;

    u32 p0 = step_meta ? step_meta[1] : pos0;
    u32 pos = p0 + t;
    u32 page = page_table[pos >> 4];
    u32 slot = pos & 15u;
    KvGeo g = kv_geo(half_kv, 1u, q8);
    u64 k_off = kv_k_base(g, page, slot, 0u);
    u64 v_off = kv_v_base(g, page, slot, 0u);

    const float* kt = k + (u64)t * kv_dim;
    const float* vt = v + (u64)t * kv_dim;
    if (q8 != 0u) {
        kv_store_block(kv_layer, k_off, i, kt, kv_dim, kv_k_four(q8));
        kv_store_block(kv_layer, v_off, i, vt, kv_dim, kv_v_four(q8));
    } else {
        kv_store_word(kv_layer, k_off, i, kt, kv_dim, 0u);
        kv_store_word(kv_layer, v_off, i, vt, kv_dim, 0u);
    }
}

extern "C" __global__ __launch_bounds__(256)
void kv_write_f16_meta(
    const float* __restrict__ k,
    const float* __restrict__ v,
    u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    const u32* __restrict__ step_meta,
    u32 kv_dim,
    u32 q8
) {
    u32 half_kv = kv_dim >> 1;
    u32 nblk = (kv_dim + 31u) >> 5;
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= (q8 ? nblk : half_kv)) return;

    u32 pos = step_meta[1];
    u32 page = page_table[pos >> 4];
    u32 slot = pos & 15u;
    KvGeo g = kv_geo(half_kv, 1u, q8);
    u64 k_off = kv_k_base(g, page, slot, 0u);
    u64 v_off = kv_v_base(g, page, slot, 0u);

    if (q8 != 0u) {
        kv_store_block(kv_layer, k_off, i, k, kv_dim, kv_k_four(q8));
        kv_store_block(kv_layer, v_off, i, v, kv_dim, kv_v_four(q8));
    } else {
        kv_store_word(kv_layer, k_off, i, k, kv_dim, 0u);
        kv_store_word(kv_layer, v_off, i, v, kv_dim, 0u);
    }
}

// ---------------------------------------------------------------------------
// 5a. GQA-Grouped Split-K Decode Attention (all query heads of a KV head share
//     one 16-key KV page staged in LDS per workgroup -> group_size x less KV BW).
//     Reads pos from step_meta[1] (HIP Graph compatible).
//     Grid: (n_kv_heads, n_splits, 1), Block: (32, group_size, 1) (group_size <= 16).
// ---------------------------------------------------------------------------
__device__ __forceinline__
void attention_split_body(
    const float* __restrict__ q,
    const u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    u32 pos,                       // position of the query (last key index)
    float* __restrict__ part_out,  // [n_heads, n_splits, head_dim]
    float* __restrict__ part_ml,   // [n_heads, n_splits, 2] (max, sum)
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 sliding_window,
    u32 n_splits,
    u32 q8,
    float attn_softcap
) {
    // 16-key KV page staged once per workgroup (max head_dim=256 -> half_hd=128 -> 16 KB LDS).
    __shared__ u32 sk[16 * HD_HALF];
    __shared__ u32 sv[16 * HD_HALF];

    u32 kvh = blockIdx.x;
    u32 sp = blockIdx.y;
    u32 lane = threadIdx.x;
    u32 gy = threadIdx.y;
    u32 group_size = n_heads / n_kv_heads;
    u32 h = kvh * group_size + gy;
    u32 lid = gy * 32u + lane;
    u32 nthreads = blockDim.y * 32u;

    u32 k_start = (sliding_window > 0u && pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;
    u32 n_keys = pos + 1u - k_start;
    u32 chunk = (n_keys + n_splits - 1u) / n_splits;
    u32 kb = k_start + sp * chunk;
    u32 ke = min(pos + 1u, kb + chunk);

    u32 part_idx = h * n_splits + sp;
    if (kb >= ke) {
        if (lane == 0u && gy < group_size) {
            part_ml[part_idx * 2u] = -1e30f;
            part_ml[part_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    u32 half_hd = head_dim >> 1;
    KvGeo g = kv_geo(half_hd, n_kv_heads, q8);
    u32 n_pairs = (half_hd + 31u) >> 5;
    float scale = rsqrtf((float)head_dim);
    const float* qr = q + (u64)h * head_dim;

    float q0[HD_PAIRS], q1[HD_PAIRS], acc0[HD_PAIRS], acc1[HD_PAIRS];
    for (u32 p = 0; p < n_pairs; p++) {
        u32 idx = lane + p * 32u;
        if (idx < half_hd) {
            q0[p] = qr[2u * idx] * scale;
            q1[p] = qr[2u * idx + 1u] * scale;
        } else {
            q0[p] = 0.0f;
            q1[p] = 0.0f;
        }
        acc0[p] = 0.0f;
        acc1[p] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    u32 pg_beg = kb >> 4;
    u32 pg_end = ((ke - 1u) >> 4) + 1u;

    for (u32 pg_idx = pg_beg; pg_idx < pg_end; pg_idx++) {
        u32 kt0 = pg_idx << 4;
        u32 s_beg = (kt0 < kb) ? (kb - kt0) : 0u;
        u32 s_end = (kt0 + 16u <= ke) ? 16u : (ke - kt0);
        u32 n_slots = s_end - s_beg;
        // LDS always stages one packed f16x2 per pair, even when KV storage is Q8
        // (one Q8 data word holds 4 int8 values = 2 pairs).
        u32 tile_words = n_slots * half_hd;

        u32 page = page_table[pg_idx];
        u64 k_pg_base = kv_k_base(g, page, s_beg, kvh);
        u64 v_pg_base = kv_v_base(g, page, s_beg, kvh);

        for (u32 w = lid; w < tile_words; w += nthreads) {
            u32 slot = w / half_hd;
            u32 col = w - slot * half_hd;
            sk[w] = kv_load_f16x2(kv_layer, k_pg_base + (u64)slot * g.rsk, col, q8, kv_k_four(q8));
            sv[w] = kv_load_f16x2(kv_layer, v_pg_base + (u64)slot * g.rsv, col, q8, kv_v_four(q8));
        }
        lds_barrier();

        for (u32 slot = 0u; slot < n_slots; slot++) {
            u32 base = slot * half_hd;
            float dot = 0.0f;
            for (u32 p = 0; p < n_pairs; p++) {
                u32 idx = lane + p * 32u;
                if (idx < half_hd) {
                    u32 pk = sk[base + idx];
                    dot = __fmaf_rn(q0[p], f16_to_f32((u16)(pk & 0xFFFFu)), dot);
                    dot = __fmaf_rn(q1[p], f16_to_f32((u16)(pk >> 16)), dot);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            if (attn_softcap > 0.0f) dot = attn_softcap * tanhf(dot / attn_softcap);

            float m_new = fmaxf(m_val, dot);
            float alpha = __expf(m_val - m_new);
            float w_k = __expf(dot - m_new);
            l_val = l_val * alpha + w_k;
            m_val = m_new;

            for (u32 p = 0; p < n_pairs; p++) {
                u32 idx = lane + p * 32u;
                if (idx < half_hd) {
                    u32 pv = sv[base + idx];
                    acc0[p] = __fmaf_rn(w_k, f16_to_f32((u16)(pv & 0xFFFFu)), acc0[p] * alpha);
                    acc1[p] = __fmaf_rn(w_k, f16_to_f32((u16)(pv >> 16)), acc1[p] * alpha);
                }
            }
        }
        lds_barrier();
    }

    if (lane == 0u) {
        part_ml[part_idx * 2u] = m_val;
        part_ml[part_idx * 2u + 1u] = l_val;
    }
    float* pout = part_out + (u64)part_idx * head_dim;
    for (u32 p = 0; p < n_pairs; p++) {
        u32 idx = lane + p * 32u;
        if (idx < half_hd) {
            pout[2u * idx] = acc0[p];
            pout[2u * idx + 1u] = acc1[p];
        }
    }
}

extern "C" __global__ __launch_bounds__(512)
void attention_split_f16_meta(
    const float* __restrict__ q,
    const u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    u32 pos0,
    const u32* __restrict__ step_meta,
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 sliding_window,
    u32 n_splits,
    u32 q8,
    float attn_softcap
) {
    u32 pos = (step_meta != nullptr) ? (step_meta[1] + pos0) : pos0;
    attention_split_body(q, kv_layer, page_table, pos, part_out, part_ml, n_heads, n_kv_heads, head_dim,
                         sliding_window, n_splits, q8, attn_softcap);
}

// All decode slots in one launch: grid (n_kv_heads, n_splits, slots). Slot z reads its position and its page-table
// offset from slot_meta[2 * z], slot_meta[2 * z + 1]; its query row, partial results and output row sit at the
// z-th stride of the shared buffers (part buffers hold n_heads * n_splits entries per slot).
extern "C" __global__ __launch_bounds__(512)
void attention_split_f16_slots(
    const float* __restrict__ q,
    const u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    const u32* __restrict__ slot_meta,
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 sliding_window,
    u32 n_splits,
    u32 q8,
    float attn_softcap
) {
    u32 z = blockIdx.z;
    u32 pos = slot_meta[2u * z];
    const u32* pt = page_table + slot_meta[2u * z + 1u];
    u64 parts = (u64)n_heads * n_splits;
    attention_split_body(q + (u64)z * n_heads * head_dim, kv_layer, pt, pos, part_out + z * parts * head_dim,
                         part_ml + z * parts * 2u, n_heads, n_kv_heads, head_dim, sliding_window, n_splits, q8,
                         attn_softcap);
}

__device__ __forceinline__ float sink_inv_l(float m, float l, u64 sinks_ptr, u32 h) {
    if (l <= 0.0f) return 0.0f;
    if (sinks_ptr == 0ull) return 1.0f / l;
    float dm = ((const float*)sinks_ptr)[h] - m;
    if (dm > 0.0f) {
        float e = __expf(-dm);
        return e / (l * e + 1.0f);
    }
    return 1.0f / (l + __expf(dm));
}

__device__ __forceinline__
void attention_merge_body(
    const float* __restrict__ part_out,
    const float* __restrict__ part_ml,
    float* __restrict__ out,
    u32 head_dim,
    u32 n_splits,
    u64 sinks_ptr
) {
    u32 h = blockIdx.x;
    u32 lid = threadIdx.x;
    float mg = -1e30f;
    for (u32 sp = 0; sp < n_splits; sp++) {
        float m = part_ml[(h * n_splits + sp) * 2u];
        mg = fmaxf(mg, m);
    }
    float ltot = 0.0f;
    float sc[32];
    for (u32 sp = 0; sp < n_splits; sp++) {
        float l = part_ml[(h * n_splits + sp) * 2u + 1u];
        float m = part_ml[(h * n_splits + sp) * 2u];
        float w = (l > 0.0f) ? __expf(m - mg) : 0.0f;
        sc[sp] = w;
        ltot += l * w;
    }
    float inv_l = sink_inv_l(mg, ltot, sinks_ptr, h);
    float* orow = out + (u64)h * head_dim;
    for (u32 d = lid; d < head_dim; d += 64u) {
        float acc = 0.0f;
        for (u32 sp = 0; sp < n_splits; sp++) {
            if (sc[sp] > 0.0f) {
                acc = __fmaf_rn(part_out[(u64)(h * n_splits + sp) * head_dim + d], sc[sp], acc);
            }
        }
        orow[d] = acc * inv_l;
    }
}

extern "C" __global__ __launch_bounds__(64)
void attention_merge_f16(
    const float* __restrict__ part_out,
    const float* __restrict__ part_ml,
    float* __restrict__ out,
    u32 head_dim,
    u32 n_splits,
    u64 sinks_ptr
) {
    attention_merge_body(part_out, part_ml, out, head_dim, n_splits, sinks_ptr);
}

// The merge for all decode slots: grid (n_heads, slots), the layout of `attention_split_f16_slots`.
extern "C" __global__ __launch_bounds__(64)
void attention_merge_f16_slots(
    const float* __restrict__ part_out,
    const float* __restrict__ part_ml,
    float* __restrict__ out,
    u32 head_dim,
    u32 n_splits,
    u32 n_heads,
    u64 sinks_ptr
) {
    u32 z = blockIdx.y;
    u64 parts = (u64)n_heads * n_splits;
    attention_merge_body(part_out + z * parts * head_dim, part_ml + z * parts * 2u,
                         out + (u64)z * n_heads * head_dim, head_dim, n_splits, sinks_ptr);
}

// Fused Split-K attention merge + Q8 quantize (head_dim % 32 == 0, 1 WG of 64 threads = 2 warps per head).
extern "C" __global__ __launch_bounds__(64)
void attention_merge_q8_f16(
    const float* __restrict__ part_out,
    const float* __restrict__ part_ml,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 head_dim,
    u32 n_splits,
    u64 sinks_ptr
) {
    u32 h = blockIdx.x;
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;

    float mg = -1e30f;
    for (u32 sp = 0; sp < n_splits; sp++) {
        mg = fmaxf(mg, part_ml[(h * n_splits + sp) * 2u]);
    }
    float ltot = 0.0f;
    float sc[32];
    for (u32 sp = 0; sp < n_splits; sp++) {
        float l = part_ml[(h * n_splits + sp) * 2u + 1u];
        float m = part_ml[(h * n_splits + sp) * 2u];
        float w = (l > 0.0f) ? __expf(m - mg) : 0.0f;
        sc[sp] = w;
        ltot += l * w;
    }
    float inv_l = sink_inv_l(mg, ltot, sinks_ptr, h);
    float* orow = out + (u64)h * head_dim;
    u32 blocks_per_head = head_dim >> 5;
    for (u32 b = warp; b < blocks_per_head; b += 2u) {
        u32 d = b * 32u + lane;
        float acc = 0.0f;
        for (u32 sp = 0; sp < n_splits; sp++) {
            if (sc[sp] > 0.0f) {
                acc = __fmaf_rn(part_out[(u64)(h * n_splits + sp) * head_dim + d], sc[sp], acc);
            }
        }
        float v = acc * inv_l;
        orow[d] = v;
        warp_quant_q8_block(v, lane, h * blocks_per_head + b, xq, xsc);
    }
}

// ---------------------------------------------------------------------------
// 5b. Flash-Tiled Prefill Attention (8 query rows x 16-key KV page tile in LDS)
//     Grid: (n_heads, batch.div_ceil(8), 1), Block: (256, 1, 1) = 8 Wave32s (1 wave/query row).
//     Each 16-key tile is one physical KV page: staged once in LDS and reused 8x!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void attention_prefill_f16(
    const float* __restrict__ q,
    const u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    float* __restrict__ out,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 pos0,
    const u32* __restrict__ step_meta,
    u32 sliding_window,
    u32 batch,
    u32 q8,
    u32 vis_end,
    float attn_softcap,
    u64 sinks_ptr
) {
    // vis_end > 0: keys at positions < vis_end are visible to every query, also ahead of it (the tokens of one
    // image attend to each other in both directions: Gemma 3 / Gemma 4).
    // Max head_dim = 256 -> half_hd = 128 u32s -> 16 * 128 = 2048 u32s = 8 KB for K + 8 KB for V = 16 KB LDS.
    __shared__ u32 sk[16 * HD_HALF];
    __shared__ u32 sv[16 * HD_HALF];

    if (step_meta) pos0 = step_meta[1];
    u32 h = blockIdx.x;
    u32 t0 = blockIdx.y * 8u;
    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;   // 0..7 = query row within tile
    u32 lane = lid & 31u;
    u32 t = t0 + warp;
    bool live = (t < batch);

    u32 kvh = (h * n_kv_heads) / n_heads;
    u32 half_hd = head_dim >> 1;
    KvGeo g = kv_geo(half_hd, n_kv_heads, q8);
    u32 n_pairs = (half_hd + 31u) >> 5;
    float scale = rsqrtf((float)head_dim);

    u32 pos = pos0 + t;
    u32 max_pos = max(pos0 + min(t0 + 7u, batch - 1u), vis_end > 0u ? vis_end - 1u : 0u);
    u32 vis_hi = max(pos + 1u, vis_end); // exclusive end of this query's visible keys
    u32 min_k_start = (sliding_window > 0u && (pos0 + t0 + 1u) > sliding_window)
        ? (pos0 + t0 + 1u - sliding_window) : 0u;
    u32 my_k_start = (sliding_window > 0u && (pos + 1u) > sliding_window)
        ? (pos + 1u - sliding_window) : 0u;

    float q0[HD_PAIRS], q1[HD_PAIRS], acc0[HD_PAIRS], acc1[HD_PAIRS];
    const float* qr = q + ((u64)min(t, batch - 1u) * n_heads + h) * head_dim;
    for (u32 p = 0; p < n_pairs; p++) {
        u32 idx = lane + p * 32u;
        if (live && idx < half_hd) {
            q0[p] = qr[2u * idx] * scale;
            q1[p] = qr[2u * idx + 1u] * scale;
        } else {
            q0[p] = 0.0f;
            q1[p] = 0.0f;
        }
        acc0[p] = 0.0f;
        acc1[p] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    u32 pg_beg = min_k_start >> 4;
    u32 pg_end = (max_pos >> 4) + 1u;
    // LDS is packed f16x2 per pair (not per Q8 word).
    u32 tile_words = 16u * half_hd;

    for (u32 pg_idx = pg_beg; pg_idx < pg_end; pg_idx++) {
        u32 page = page_table[pg_idx];
        u64 k_pg_base = kv_k_base(g, page, 0u, kvh);
        u64 v_pg_base = kv_v_base(g, page, 0u, kvh);

        // Cooperative coalesced load of this 16-token KV page into LDS
        for (u32 w = lid; w < tile_words; w += 256u) {
            u32 slot = w / half_hd;
            u32 col = w - slot * half_hd;
            sk[w] = kv_load_f16x2(kv_layer, k_pg_base + (u64)slot * g.rsk, col, q8, kv_k_four(q8));
            sv[w] = kv_load_f16x2(kv_layer, v_pg_base + (u64)slot * g.rsv, col, q8, kv_v_four(q8));
        }
        lds_barrier();

        if (live) {
            u32 kt0 = pg_idx << 4;
            u32 s_beg = (kt0 < my_k_start) ? (my_k_start - kt0) : 0u;
            u32 s_end = (kt0 + 16u <= vis_hi) ? 16u : ((vis_hi > kt0) ? (vis_hi - kt0) : 0u);
            for (u32 slot = s_beg; slot < s_end; slot++) {
                u32 base = slot * half_hd;
                float dot = 0.0f;
                for (u32 p = 0; p < n_pairs; p++) {
                    u32 idx = lane + p * 32u;
                    if (idx < half_hd) {
                        u32 pk = sk[base + idx];
                        dot = __fmaf_rn(q0[p], f16_to_f32((u16)(pk & 0xFFFFu)), dot);
                        dot = __fmaf_rn(q1[p], f16_to_f32((u16)(pk >> 16)), dot);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                if (attn_softcap > 0.0f) dot = attn_softcap * tanhf(dot / attn_softcap);

                float m_new = fmaxf(m_val, dot);
                float alpha = __expf(m_val - m_new);
                float w_k = __expf(dot - m_new);
                l_val = l_val * alpha + w_k;
                m_val = m_new;

                for (u32 p = 0; p < n_pairs; p++) {
                    u32 idx = lane + p * 32u;
                    if (idx < half_hd) {
                        u32 pv = sv[base + idx];
                        acc0[p] = __fmaf_rn(w_k, f16_to_f32((u16)(pv & 0xFFFFu)), acc0[p] * alpha);
                        acc1[p] = __fmaf_rn(w_k, f16_to_f32((u16)(pv >> 16)), acc1[p] * alpha);
                    }
                }
            }
        }
        lds_barrier();
    }

    if (live) {
        float inv_l = sink_inv_l(m_val, l_val, sinks_ptr, h);
        float* orow = out + ((u64)t * n_heads + h) * head_dim;
        for (u32 p = 0; p < n_pairs; p++) {
            u32 idx = lane + p * 32u;
            if (idx < half_hd) {
                orow[2u * idx] = acc0[p] * inv_l;
                orow[2u * idx + 1u] = acc1[p] * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Paged FP16 GQA Attention (Decode + Causal Prefill)
//    1 workgroup (256 threads = 8 warps) per (query_token, query_head).
//    Each warp processes keys strided by 8 with online softmax, then merges across 8 warps.
//    Supports head_dim <= 256 (max 8 elems/lane in registers) and sliding_window.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void attention_f16(
    const float* __restrict__ q,
    const u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    float* __restrict__ out,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 pos0,
    u32 sliding_window,
    u32 batch,
    u32 q8,
    float attn_softcap,
    u64 sinks_ptr
) {
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8 * 256];

    u32 h = blockIdx.x;
    u32 t = blockIdx.y;
    if (h >= n_heads || t >= batch) return;

    u32 lid = threadIdx.x;
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;

    u32 pos = pos0 + t;
    u32 k_start = (sliding_window > 0u && pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;
    u32 kvh = (h * n_kv_heads) / n_heads;
    u32 half_hd = head_dim >> 1;
    KvGeo g = kv_geo(half_hd, n_kv_heads, q8);
    float scale = rsqrtf((float)head_dim);

    const float* qr = q + ((u64)t * n_heads + h) * head_dim;
    // Load Q into registers: each lane holds pairs at indices `lane, lane+32, ...` up to half_hd (<= 128 -> <= 4 pairs = 8 floats).
    float q0[HD_PAIRS], q1[HD_PAIRS];
    float acc0[HD_PAIRS], acc1[HD_PAIRS];
    u32 n_pairs = (half_hd + 31u) >> 5; // <= 4 for head_dim <= 256
    #pragma unroll
    for (u32 p = 0; p < 4u; p++) {
        u32 idx = lane + p * 32u;
        if (idx < half_hd) {
            q0[p] = qr[2u * idx] * scale;
            q1[p] = qr[2u * idx + 1u] * scale;
        } else {
            q0[p] = 0.0f;
            q1[p] = 0.0f;
        }
        acc0[p] = 0.0f;
        acc1[p] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (u32 kt = k_start + warp; kt <= pos; kt += 8u) {
        u32 page = page_table[kt >> 4];
        u32 slot = kt & 15u;
        u64 k_base = kv_k_base(g, page, slot, kvh);
        u64 v_base = kv_v_base(g, page, slot, kvh);

        float dot = 0.0f;
        #pragma unroll
        for (u32 p = 0; p < 4u; p++) {
            u32 idx = lane + p * 32u;
            if (idx < half_hd) {
                u32 pk = kv_load_f16x2(kv_layer, k_base, idx, q8, kv_k_four(q8));
                float k0 = f16_to_f32((u16)(pk & 0xFFFFu));
                float k1 = f16_to_f32((u16)(pk >> 16));
                dot = __fmaf_rn(q0[p], k0, dot);
                dot = __fmaf_rn(q1[p], k1, dot);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (attn_softcap > 0.0f) dot = attn_softcap * tanhf(dot / attn_softcap);

        float m_new = fmaxf(m_val, dot);
        float alpha = __expf(m_val - m_new);
        float w_k = __expf(dot - m_new);
        l_val = l_val * alpha + w_k;
        m_val = m_new;

        #pragma unroll
        for (u32 p = 0; p < 4u; p++) {
            u32 idx = lane + p * 32u;
            if (idx < half_hd) {
                u32 pv = kv_load_f16x2(kv_layer, v_base, idx, q8, kv_v_four(q8));
                float v0 = f16_to_f32((u16)(pv & 0xFFFFu));
                float v1 = f16_to_f32((u16)(pv >> 16));
                acc0[p] = __fmaf_rn(w_k, v0, acc0[p] * alpha);
                acc1[p] = __fmaf_rn(w_k, v1, acc1[p] * alpha);
            }
        }
    }

    if (lane == 0u) {
        s_max[warp] = m_val;
        s_sum[warp] = l_val;
    }
    #pragma unroll
    for (u32 p = 0; p < 4u; p++) {
        u32 idx = lane + p * 32u;
        if (idx < half_hd) {
            s_acc[warp * 256u + 2u * idx] = acc0[p];
            s_acc[warp * 256u + 2u * idx + 1u] = acc1[p];
        }
    }
    lds_barrier();

    // Merge across the 8 warps: each thread lid < head_dim computes one output element.
    if (lid < head_dim) {
        float mg = s_max[0];
        #pragma unroll
        for (u32 w = 1; w < 8u; w++) mg = fmaxf(mg, s_max[w]);
        float ltot = 0.0f;
        float val = 0.0f;
        #pragma unroll
        for (u32 w = 0; w < 8u; w++) {
            if (s_sum[w] > 0.0f) {
                float sc = __expf(s_max[w] - mg);
                ltot += s_sum[w] * sc;
                val += s_acc[w * 256u + lid] * sc;
            }
        }
        float* orow = out + ((u64)t * n_heads + h) * head_dim;
        orow[lid] = val * sink_inv_l(mg, ltot, sinks_ptr, h);
    }
}

// ---------------------------------------------------------------------------
// 6. Two-pass GPU argmax (4-byte greedy readback)
//    NaN policy: NaN values are never selected over finite/-inf values; if all
//    inputs are NaN, index 0 is returned; ties break to the lowest index.
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool argmax_better(float av, u32 ai, bool a_ok, float bv, u32 bi, bool b_ok) {
    if (!a_ok) return false;
    if (!b_ok) return true;
    return (av > bv) || (av == bv && ai < bi);
}

extern "C" __global__ __launch_bounds__(256)
void argmax_p1(
    const float* __restrict__ x,
    float* __restrict__ part_v,
    u32* __restrict__ part_i,
    u32 n
) {
    __shared__ float sv[8];
    __shared__ u32   si[8];
    __shared__ u32   sok[8];
    u32 lid = threadIdx.x;
    u32 bid = blockIdx.x;
    u32 stride = gridDim.x * 256u;

    float bv = __uint_as_float(0x7FC00000u); // canonical quiet NaN when !ok
    u32 bi = 0u;
    bool ok = false;
    for (u32 i = bid * 256u + lid; i < n; i += stride) {
        float v = x[i];
        bool v_ok = !is_nan_f32(v);
        if (argmax_better(v, i, v_ok, bv, bi, ok)) { bv = v; bi = i; ok = true; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        u32 oi = __shfl_xor(bi, off, 32);
        bool ook = __shfl_xor((int)ok, off, 32) != 0;
        if (argmax_better(ov, oi, ook, bv, bi, ok)) { bv = ov; bi = oi; ok = true; }
    }
    if ((lid & 31u) == 0u) {
        sv[lid >> 5] = bv;
        si[lid >> 5] = bi;
        sok[lid >> 5] = ok ? 1u : 0u;
    }
    lds_barrier();
    if (lid == 0u) {
        float mv = sv[0];
        u32 mi = si[0];
        bool mok = sok[0] != 0u;
        for (u32 w = 1; w < 8u; w++) {
            if (argmax_better(sv[w], si[w], sok[w] != 0u, mv, mi, mok)) {
                mv = sv[w]; mi = si[w]; mok = true;
            }
        }
        part_v[bid] = mv;
        part_i[bid] = mok ? mi : 0u;
    }
}

extern "C" __global__ __launch_bounds__(256)
void argmax_p2(
    const float* __restrict__ part_v,
    const u32* __restrict__ part_i,
    u32* __restrict__ out_idx,
    u32 n_parts
) {
    __shared__ float sv[8];
    __shared__ u32   si[8];
    __shared__ u32   sok[8];
    u32 lid = threadIdx.x;

    float bv = __uint_as_float(0x7FC00000u);
    u32 bi = 0u;
    bool ok = false;
    for (u32 i = lid; i < n_parts; i += 256u) {
        float v = part_v[i];
        u32 idx = part_i[i];
        bool v_ok = !is_nan_f32(v);
        if (argmax_better(v, idx, v_ok, bv, bi, ok)) { bv = v; bi = idx; ok = true; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        u32 oi = __shfl_xor(bi, off, 32);
        bool ook = __shfl_xor((int)ok, off, 32) != 0;
        if (argmax_better(ov, oi, ook, bv, bi, ok)) { bv = ov; bi = oi; ok = true; }
    }
    if ((lid & 31u) == 0u) {
        sv[lid >> 5] = bv;
        si[lid >> 5] = bi;
        sok[lid >> 5] = ok ? 1u : 0u;
    }
    lds_barrier();
    if (lid == 0u) {
        float mv = sv[0];
        u32 mi = si[0];
        bool mok = sok[0] != 0u;
        for (u32 w = 1; w < 8u; w++) {
            if (argmax_better(sv[w], si[w], sok[w] != 0u, mv, mi, mok)) {
                mv = sv[w]; mi = si[w]; mok = true;
            }
        }
        out_idx[0] = mok ? mi : 0u;
    }
}

// ---------------------------------------------------------------------------
// 7. Fused multi-slot decode kernels (continuous batching across independent sequences)
//    slot_meta[2*t] = pos_t, slot_meta[2*t + 1] = pt_offset_t
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void rope_slots_f32(
    float* __restrict__ x,
    const u32* __restrict__ slot_meta,
    const int* __restrict__ slot_delta,
    u32 n_heads,
    u32 head_dim,
    u32 n_rot,
    float rope_base,
    u32 mode,
    u32 batch
) {
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    u32 half_rot = n_rot >> 1;
    u32 lid = threadIdx.x;
    u32 t = blockIdx.y;
    if (t >= batch) return;

    float pos = (float)((int)slot_meta[2u * t] + slot_delta[t]);
    if (lid < half_rot) {
        float freq = powf(rope_base, -(2.0f * (float)lid) / (float)n_rot);
        float c, s;
        sincosf(pos * freq, &s, &c);
        s_cos[lid] = c;
        s_sin[lid] = s;
    }
    lds_barrier();

    u32 total_per_tok = n_heads * half_rot;
    for (u32 idx = blockIdx.x * 256u + lid; idx < total_per_tok; idx += gridDim.x * 256u) {
        u32 h = idx / half_rot;
        u32 j = idx % half_rot;
        float c = s_cos[j];
        float s = s_sin[j];
        float* base = x + ((u64)t * n_heads + h) * head_dim;
        u32 i0 = (mode == 0u) ? (2u * j) : j;
        u32 i1 = (mode == 0u) ? (2u * j + 1u) : (j + half_rot);
        float x0 = base[i0];
        float x1 = base[i1];
        base[i0] = __fmaf_rn(x0, c, -(x1 * s));
        base[i1] = __fmaf_rn(x0, s, x1 * c);
    }
}

extern "C" __global__ __launch_bounds__(256)
void kv_write_slots_f16(
    const float* __restrict__ k,
    const float* __restrict__ v,
    u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    const u32* __restrict__ slot_meta,
    u32 kv_dim,
    u32 batch,
    u32 q8
) {
    u32 half_kv = kv_dim >> 1;
    u32 nblk = (kv_dim + 31u) >> 5;
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    // Q8: one invocation per 32-value block; FP16: one per packed pair.
    if (i >= (q8 ? nblk : half_kv) || t >= batch) return;

    u32 pos = slot_meta[2u * t];
    u32 pt_off = slot_meta[2u * t + 1u];
    u32 page = page_table[pt_off + (pos >> 4)];
    u32 slot = pos & 15u;
    KvGeo g = kv_geo(half_kv, 1u, q8);
    u64 k_off = kv_k_base(g, page, slot, 0u);
    u64 v_off = kv_v_base(g, page, slot, 0u);
    const float* kt = k + (u64)t * kv_dim;
    const float* vt = v + (u64)t * kv_dim;
    if (q8 != 0u) {
        kv_store_block(kv_layer, k_off, i, kt, kv_dim, kv_k_four(q8));
        kv_store_block(kv_layer, v_off, i, vt, kv_dim, kv_v_four(q8));
    } else {
        kv_store_word(kv_layer, k_off, i, kt, kv_dim, 0u);
        kv_store_word(kv_layer, v_off, i, vt, kv_dim, 0u);
    }
}

extern "C" __global__ __launch_bounds__(32)
void attention_slots_f16(
    const float* __restrict__ q,
    const u32* __restrict__ kv_layer,
    const u32* __restrict__ page_table,
    const u32* __restrict__ slot_meta,
    float* __restrict__ out,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 sliding_window,
    u32 batch,
    u32 q8,
    float attn_softcap,
    u64 sinks_ptr
) {
    u32 h = blockIdx.x;
    u32 t = blockIdx.y;
    if (t >= batch) return;
    u32 lane = threadIdx.x;

    u32 pos = slot_meta[2u * t];
    const u32* pt = page_table + slot_meta[2u * t + 1u];
    u32 kvh = (h * n_kv_heads) / n_heads;
    u32 half_hd = head_dim >> 1;
    KvGeo g = kv_geo(half_hd, n_kv_heads, q8);
    u32 n_pairs = (half_hd + 31u) >> 5;
    float scale = rsqrtf((float)head_dim);

    u32 k_start = (sliding_window > 0u && (pos + 1u) > sliding_window)
        ? (pos + 1u - sliding_window) : 0u;

    float q0[HD_PAIRS], q1[HD_PAIRS], acc0[HD_PAIRS], acc1[HD_PAIRS];
    const float* qr = q + ((u64)t * n_heads + h) * head_dim;
    for (u32 p = 0; p < n_pairs; p++) {
        u32 idx = lane + p * 32u;
        if (idx < half_hd) {
            q0[p] = qr[2u * idx] * scale;
            q1[p] = qr[2u * idx + 1u] * scale;
        } else {
            q0[p] = 0.0f;
            q1[p] = 0.0f;
        }
        acc0[p] = 0.0f;
        acc1[p] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    for (u32 kp = k_start; kp <= pos; kp++) {
        u32 page = pt[kp >> 4];
        u32 slot = kp & 15u;
        u64 k_base = kv_k_base(g, page, slot, kvh);
        u64 v_base = kv_v_base(g, page, slot, kvh);

        float dot = 0.0f;
        for (u32 p = 0; p < n_pairs; p++) {
            u32 idx = lane + p * 32u;
            if (idx < half_hd) {
                u32 pk = kv_load_f16x2(kv_layer, k_base, idx, q8, kv_k_four(q8));
                dot = __fmaf_rn(q0[p], f16_to_f32((u16)(pk & 0xFFFFu)), dot);
                dot = __fmaf_rn(q1[p], f16_to_f32((u16)(pk >> 16)), dot);
            }
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (attn_softcap > 0.0f) dot = attn_softcap * tanhf(dot / attn_softcap);

        float m_new = fmaxf(m_val, dot);
        float alpha = __expf(m_val - m_new);
        float beta = __expf(dot - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        for (u32 p = 0; p < n_pairs; p++) {
            u32 idx = lane + p * 32u;
            if (idx < half_hd) {
                u32 pv = kv_load_f16x2(kv_layer, v_base, idx, q8, kv_v_four(q8));
                acc0[p] = __fmaf_rn(acc0[p], alpha, beta * f16_to_f32((u16)(pv & 0xFFFFu)));
                acc1[p] = __fmaf_rn(acc1[p], alpha, beta * f16_to_f32((u16)(pv >> 16)));
            }
        }
    }

    float inv_l = sink_inv_l(m_val, l_val, sinks_ptr, h);
    float* orow = out + ((u64)t * n_heads + h) * head_dim;
    for (u32 p = 0; p < n_pairs; p++) {
        u32 idx = lane + p * 32u;
        if (idx < half_hd) {
            orow[2u * idx]      = acc0[p] * inv_l;
            orow[2u * idx + 1u] = acc1[p] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. PrismML online normalized Sylvester Walsh-Hadamard transform (block_size <= 1024)
//    Supports forward (H * (signs * perm(x))) and inverse (signs * (H * x)),
//    plus fused Q8 activation quantization for forward matmul inputs.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hadamard_f32(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ y,
    u32 dim,
    u32 block_size,
    u32 inverse,
    u32 perm_nk,
    u32 perm_rep,
    u32 perm_hd
) {
    __shared__ float smem[1024];
    u32 lid = threadIdx.x;
    u32 blk = blockIdx.x;
    u32 tok = blockIdx.y;
    u32 base = blk * block_size;
    u64 row_off = (u64)tok * dim;

    for (u32 i = lid; i < block_size; i += 256u) {
        u32 out_idx = base + i;
        u32 src_idx = out_idx;
        if (perm_rep > 1u) {
            u32 out_h = out_idx / perm_hd;
            u32 d = out_idx - out_h * perm_hd;
            u32 k = out_h / perm_rep;
            u32 r = out_h - k * perm_rep;
            src_idx = (r * perm_nk + k) * perm_hd + d;
        }
        float v = x[row_off + src_idx];
        if (inverse == 0u && signs != nullptr) v *= signs[out_idx];
        smem[i] = v;
    }
    lds_barrier();

    u32 half_n = block_size >> 1;
    for (u32 h = 1u; h < block_size; h <<= 1u) {
        u32 mask = h - 1u;
        for (u32 p = lid; p < half_n; p += 256u) {
            u32 j = p & mask;
            u32 i0 = ((p - j) << 1) | j;
            u32 i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        lds_barrier();
    }

    float sc = rsqrtf((float)block_size);
    for (u32 i = lid; i < block_size; i += 256u) {
        u32 out_idx = base + i;
        float v = smem[i] * sc;
        if (inverse != 0u && signs != nullptr) v *= signs[out_idx];
        y[row_off + out_idx] = v;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hadamard_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ y,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 dim,
    u32 block_size,
    u32 perm_nk,
    u32 perm_rep,
    u32 perm_hd
) {
    __shared__ float smem[1024];
    u32 lid = threadIdx.x;
    u32 blk = blockIdx.x;
    u32 tok = blockIdx.y;
    u32 base = blk * block_size;
    u64 row_off = (u64)tok * dim;

    for (u32 i = lid; i < block_size; i += 256u) {
        u32 out_idx = base + i;
        u32 src_idx = out_idx;
        if (perm_rep > 1u) {
            u32 out_h = out_idx / perm_hd;
            u32 d = out_idx - out_h * perm_hd;
            u32 k = out_h / perm_rep;
            u32 r = out_h - k * perm_rep;
            src_idx = (r * perm_nk + k) * perm_hd + d;
        }
        float v = x[row_off + src_idx];
        if (signs != nullptr) v *= signs[out_idx];
        smem[i] = v;
    }
    lds_barrier();

    u32 half_n = block_size >> 1;
    for (u32 h = 1u; h < block_size; h <<= 1u) {
        u32 mask = h - 1u;
        for (u32 p = lid; p < half_n; p += 256u) {
            u32 j = p & mask;
            u32 i0 = ((p - j) << 1) | j;
            u32 i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        lds_barrier();
    }

    float sc = rsqrtf((float)block_size);
    u32 warp = lid >> 5;
    u32 lane = lid & 31u;
    u32 q_blks_per_blk = block_size >> 5;
    u32 q_blk_base = (u32)(row_off >> 5) + blk * q_blks_per_blk;
    for (u32 qb = warp; qb < q_blks_per_blk; qb += 8u) {
        u32 i = qb * 32u + lane;
        float v = smem[i] * sc;
        if (y != nullptr) y[row_off + base + i] = v;
        warp_quant_q8_block(v, lane, q_blk_base + qb, xq, xsc);
    }
}
"#;

/// Compiled dense transformer op bundle for `HipExec`.
pub struct HipDenseOps {
    /// Compiled for head widths up to 512 (otherwise 256).
    wide: bool,
    _module: Arc<HipModule>,
    embed_token: HipFunction,
    embed_token_meta: HipFunction,
    embed_tokens_batch: HipFunction,
    add_f32: HipFunction,
    add_bias_f32: HipFunction,
    add_rms_norm_f32: HipFunction,
    rms_norm_q8_f32: HipFunction,
    add_rms_norm_q8_f32: HipFunction,
    rms_norm_heads_f32: HipFunction,
    swiglu_f32: HipFunction,
    swiglu_q8_f32: HipFunction,
    swiglu_oai_f32: HipFunction,
    swiglu_oai_q8_f32: HipFunction,
    geglu_f32: HipFunction,
    geglu_q8_f32: HipFunction,
    scale_f32: HipFunction,
    softcap_f32: HipFunction,
    ple_combine_f32: HipFunction,
    rope_f32: HipFunction,
    rope_f32_meta: HipFunction,
    rope_imrope_batch_f32: HipFunction,
    rope_qk_kv_write_meta: HipFunction,
    kv_write_f16: HipFunction,
    kv_write_f16_meta: HipFunction,
    attention_f16: HipFunction,
    attention_split_f16_meta: HipFunction,
    attention_split_f16_slots: HipFunction,
    attention_merge_f16_slots: HipFunction,
    attention_merge_f16: HipFunction,
    attention_merge_q8_f16: HipFunction,
    attention_prefill_f16: HipFunction,
    rope_slots_f32: HipFunction,
    kv_write_slots_f16: HipFunction,
    attention_slots_f16: HipFunction,
    argmax_p1: HipFunction,
    argmax_p2: HipFunction,
    hadamard_f32: HipFunction,
    hadamard_q8_f32: HipFunction,
    attn_sinks: std::sync::atomic::AtomicU64,
}

impl HipDenseOps {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        Self::compile_variant(ctx, false)
    }

    /// The op bundle for head widths up to 512 (attention, RoPE and KV kernels sized for Gemma 4's global layers).
    /// Widest attention head this bundle's kernels handle.
    pub fn max_head_dim(&self) -> u32 {
        if self.wide {
            512
        } else {
            256
        }
    }

    pub fn compile_wide(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        Self::compile_variant(ctx, true)
    }

    fn compile_variant(ctx: &Arc<HipContext>, wide: bool) -> Result<Self, HipError> {
        let src = crate::prelude::with_prelude(DENSE_OPS_SRC, true);
        let (unit, opts): (&str, &[&str]) = if wide {
            ("ocak_hip_dense_ops_wide.hip", &["-DHD_WIDE=1"])
        } else {
            ("ocak_hip_dense_ops.hip", &[])
        };
        let module = Arc::new(ctx.compile_module(&src, unit, opts)?);
        Ok(Self {
            wide,
            embed_token: module.function("embed_token")?,
            embed_token_meta: module.function("embed_token_meta")?,
            embed_tokens_batch: module.function("embed_tokens_batch")?,
            add_f32: module.function("add_f32")?,
            add_bias_f32: module.function("add_bias_f32")?,
            add_rms_norm_f32: module.function("add_rms_norm_f32")?,
            rms_norm_q8_f32: module.function("rms_norm_q8_f32")?,
            add_rms_norm_q8_f32: module.function("add_rms_norm_q8_f32")?,
            rms_norm_heads_f32: module.function("rms_norm_heads_f32")?,
            swiglu_f32: module.function("swiglu_f32")?,
            swiglu_q8_f32: module.function("swiglu_q8_f32")?,
            swiglu_oai_f32: module.function("swiglu_oai_f32")?,
            swiglu_oai_q8_f32: module.function("swiglu_oai_q8_f32")?,
            geglu_f32: module.function("geglu_f32")?,
            geglu_q8_f32: module.function("geglu_q8_f32")?,
            scale_f32: module.function("scale_f32")?,
            softcap_f32: module.function("softcap_f32")?,
            ple_combine_f32: module.function("ple_combine_f32")?,
            rope_f32: module.function("rope_f32")?,
            rope_f32_meta: module.function("rope_f32_meta")?,
            rope_imrope_batch_f32: module.function("rope_imrope_batch_f32")?,
            rope_qk_kv_write_meta: module.function("rope_qk_kv_write_meta")?,
            kv_write_f16: module.function("kv_write_f16")?,
            kv_write_f16_meta: module.function("kv_write_f16_meta")?,
            attention_f16: module.function("attention_f16")?,
            attention_split_f16_meta: module.function("attention_split_f16_meta")?,
            attention_split_f16_slots: module.function("attention_split_f16_slots")?,
            attention_merge_f16_slots: module.function("attention_merge_f16_slots")?,
            attention_merge_f16: module.function("attention_merge_f16")?,
            attention_merge_q8_f16: module.function("attention_merge_q8_f16")?,
            attention_prefill_f16: module.function("attention_prefill_f16")?,
            rope_slots_f32: module.function("rope_slots_f32")?,
            kv_write_slots_f16: module.function("kv_write_slots_f16")?,
            attention_slots_f16: module.function("attention_slots_f16")?,
            argmax_p1: module.function("argmax_p1")?,
            argmax_p2: module.function("argmax_p2")?,
            hadamard_f32: module.function("hadamard_f32")?,
            hadamard_q8_f32: module.function("hadamard_q8_f32")?,
            attn_sinks: std::sync::atomic::AtomicU64::new(0),
            _module: module,
        })
    }

    pub fn embed_token_meta(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        ty: HipWType,
        iq_tbl: Option<&HipBuffer>,
        step_meta: &HipBuffer,
        out: &HipBuffer,
        n_embd: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut tblp = iq_tbl.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut mp = step_meta.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut ne = n_embd;
        let mut rb = ty.row_bytes(n_embd);
        let mut wt = ty.code();
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut tblp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
        ];
        unsafe {
            self.embed_token_meta
                .launch(stream, (n_embd.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn embed_token(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        ty: HipWType,
        iq_tbl: Option<&HipBuffer>,
        out: &HipBuffer,
        token: u32,
        n_embd: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut tblp = iq_tbl.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut op = out.as_device_ptr();
        let mut tok = token;
        let mut ne = n_embd;
        let mut rb = ty.row_bytes(n_embd);
        let mut wt = ty.code();
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut tblp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tok as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
        ];
        unsafe {
            self.embed_token
                .launch(stream, (n_embd.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn embed_tokens_batch(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        ty: HipWType,
        iq_tbl: Option<&HipBuffer>,
        tokens: &HipBuffer,
        out: &HipBuffer,
        n_embd: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut tblp = iq_tbl.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut tp = tokens.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut ne = n_embd;
        let mut rb = ty.row_bytes(n_embd);
        let mut wt = ty.code();
        let mut b = batch;
        let mut params: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut tblp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe {
            self.embed_tokens_batch
                .launch(stream, (n_embd.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn add(&self, stream: &HipStream, a: &HipBuffer, b: &HipBuffer, y: &HipBuffer, n: u32) -> Result<(), HipError> {
        let mut ap = a.as_device_ptr();
        let mut bp = b.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 4] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.add_f32.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn add_bias(&self, stream: &HipStream, y: &HipBuffer, bias: &HipBuffer, dim: u32, batch: u32) -> Result<(), HipError> {
        let mut yp = y.as_device_ptr();
        let mut bp = bias.as_device_ptr();
        let mut d = dim;
        let mut b = batch;
        let mut params: [*mut c_void; 4] = [
            &mut yp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_bias_f32
                .launch(stream, (dim.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn add_rms_norm(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        r: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut rp = r.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut n = n;
        let mut eps = eps;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.add_rms_norm_f32.launch(stream, (rows, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn rms_norm_heads(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        head_dim: u32,
        n_heads_total: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut hd = head_dim;
        let mut nh = n_heads_total;
        let mut eps = eps;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rms_norm_heads_f32
                .launch(stream, (n_heads_total, 1, 1), (64, 1, 1), 0, &mut params)
        }
    }

    pub fn swiglu(&self, stream: &HipStream, gate: &HipBuffer, up: &HipBuffer, out: &HipBuffer, n: u32) -> Result<(), HipError> {
        let mut gp = gate.as_device_ptr();
        let mut up_p = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 4] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.swiglu_f32.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn geglu(&self, stream: &HipStream, gate: &HipBuffer, up: &HipBuffer, out: &HipBuffer, n: u32) -> Result<(), HipError> {
        let mut gp = gate.as_device_ptr();
        let mut up_p = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 4] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.geglu_f32.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Sets per-head attention sink logits (`gpt-oss`: `blk.{i}.attn_sinks.weight`) for subsequent attention launches.
    pub fn set_attn_sinks(&self, sinks: Option<&HipBuffer>) {
        let ptr = sinks.map(|b| b.as_device_ptr() as u64).unwrap_or(0);
        self.attn_sinks.store(ptr, std::sync::atomic::Ordering::Relaxed);
    }

    fn sinks_ptr(&self) -> u64 {
        self.attn_sinks.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Clamped SwiGLU (`gpt-oss`): `g = min(gate, limit); u = clamp(up, -limit, limit); out = (g / (1 + exp(-alpha*g))) * (u + 1)`.
    pub fn swiglu_oai(
        &self,
        stream: &HipStream,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        n: u32,
        alpha: f32,
        limit: f32,
    ) -> Result<(), HipError> {
        let mut gp = gate.as_device_ptr();
        let mut up_p = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let (mut nn, mut a, mut l) = (n, alpha, limit);
        let mut params: [*mut c_void; 6] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut l as *mut _ as *mut c_void,
        ];
        unsafe {
            self.swiglu_oai_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Fused clamped SwiGLU (`gpt-oss`) + Q8 activation quantize.
    pub fn swiglu_oai_q8(
        &self,
        stream: &HipStream,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        alpha: f32,
        limit: f32,
    ) -> Result<(), HipError> {
        let mut gp = gate.as_device_ptr();
        let mut up_p = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut xqp = xq.as_device_ptr();
        let mut xsp = xsc.as_device_ptr();
        let (mut nn, mut a, mut l) = (n, alpha, limit);
        let mut params: [*mut c_void; 8] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut l as *mut _ as *mut c_void,
        ];
        let n_blk = n.div_ceil(32);
        unsafe {
            self.swiglu_oai_q8_f32
                .launch(stream, (n_blk.div_ceil(8), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// In-place logit soft-capping `x = tanh(x / cap) * cap` over `x[0..n]`.
    pub fn softcap(&self, stream: &HipStream, x: &HipBuffer, cap: f32, n: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut c = cap;
        let mut nn = n;
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        unsafe {
            self.softcap_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Gemma 4 per-layer inputs (see `ple_combine_f32`).
    pub fn ple_combine(
        &self,
        stream: &HipStream,
        proj: &HipBuffer,
        raw: &HipBuffer,
        w: &HipBuffer,
        out: &HipBuffer,
        d: u32,
        n_layer: u32,
        tok_stride: u32,
        batch: u32,
        eps: f32,
        proj_scale: f32,
    ) -> Result<(), HipError> {
        let mut pp = proj.as_device_ptr();
        let mut rp = raw.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut op = out.as_device_ptr();
        let (mut dd, mut nl, mut ts, mut e, mut ps) = (d, n_layer, tok_stride, eps, proj_scale);
        let mut params: [*mut c_void; 9] = [
            &mut pp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut dd as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
        ];
        unsafe { self.ple_combine_f32.launch(stream, (n_layer, batch, 1), (64, 1, 1), 0, &mut params) }
    }

    /// In-place `x[0..n] *= s`.
    pub fn scale(&self, stream: &HipStream, x: &HipBuffer, s: f32, n: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut sv = s;
        let mut n = n;
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut _ as *mut c_void,
            &mut sv as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.scale_f32.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn rope(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        rope_base: f32,
        mode: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.rope_or_meta(stream, x, n_heads, head_dim, n_rot, pos0, None, rope_base, mode, batch)
    }

    pub fn rope_or_meta(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        step_meta: Option<&HipBuffer>,
        rope_base: f32,
        mode: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut p0 = pos0;
        let mut mp = step_meta.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut rb = rope_base;
        let mut md = mode;
        let mut b = batch;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let total = n_heads * (n_rot / 2);
        if n_rot > self.max_head_dim() || !n_rot.is_multiple_of(2) || n_rot > head_dim {
            return Err(HipError::InvalidArg(format!("rope invalid n_rot={n_rot} for head_dim={head_dim}")));
        }
        if total == 0 || batch == 0 {
            return Ok(());
        }
        unsafe { self.rope_f32.launch(stream, (1, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn kv_write(
        &self,
        stream: &HipStream,
        k: &HipBuffer,
        v: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        pos0: u32,
        kv_dim: u32,
        batch: u32,
        q8: u32,
    ) -> Result<(), HipError> {
        self.kv_write_or_meta(stream, k, v, kv, kv_byte_offset, page_table, pos0, None, kv_dim, batch, q8)
    }

    pub fn kv_write_or_meta(
        &self,
        stream: &HipStream,
        k: &HipBuffer,
        v: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        pos0: u32,
        step_meta: Option<&HipBuffer>,
        kv_dim: u32,
        batch: u32,
        q8: u32,
    ) -> Result<(), HipError> {
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut p0 = pos0;
        let mut mp = step_meta.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut kd = kv_dim;
        let mut b = batch;
        let mut qkv8 = q8;
        let mut params: [*mut c_void; 9] = [
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
        ];
        let gx = if q8 != 0 {
            kv_dim.div_ceil(32).div_ceil(256)
        } else {
            (kv_dim / 2).div_ceil(256)
        };
        unsafe { self.kv_write_f16.launch(stream, (gx, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn attention(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        sliding_window: u32,
        batch: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(HipError::InvalidArg(format!("attention invalid heads {n_heads}/{n_kv_heads}")));
        }
        if head_dim == 0 || head_dim > self.max_head_dim() || !head_dim.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "attention invalid head_dim={head_dim} (must be even 2..=256)"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut sw = sliding_window;
        let mut b = batch;
        let mut qkv8 = q8;
        let mut cap = attn_softcap;
        let mut sp = self.sinks_ptr();
        let mut params: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        unsafe { self.attention_f16.launch(stream, (n_heads, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Batched interleaved multi-section RoPE for image patches: `pos` holds `[tok][3]` i32 ids (t, h, w).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_imrope_batch(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        k: &HipBuffer,
        pos: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        rope_base: f32,
        sections: [u32; 4],
        batch: u32,
    ) -> Result<(), HipError> {
        if n_rot > head_dim || !n_rot.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "rope_imrope_batch invalid n_rot={n_rot} for head_dim={head_dim}"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kp = k.as_device_ptr();
        let mut pp = pos.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut rb = rope_base;
        let mut s0 = sections[0];
        let mut s1 = sections[1];
        let mut s2 = sections[2];
        let mut sd = sections.iter().sum::<u32>().max(1);
        let mut params: [*mut c_void; 12] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut sd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rope_imrope_batch_f32
                .launch(stream, (n_heads + n_kv_heads, batch, 1), (128, 1, 1), 0, &mut params)
        }
    }

    pub fn rope_meta(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        step_meta: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        rope_base: f32,
        mode: u32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut mp = step_meta.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut rb = rope_base;
        let mut md = mode;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
        ];
        let total = n_heads * (n_rot / 2);
        if n_rot > self.max_head_dim() || !n_rot.is_multiple_of(2) || n_rot > head_dim {
            return Err(HipError::InvalidArg(format!(
                "rope_meta invalid n_rot={n_rot} for head_dim={head_dim}"
            )));
        }
        if total == 0 {
            return Ok(());
        }
        unsafe { self.rope_f32_meta.launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn kv_write_meta(
        &self,
        stream: &HipStream,
        k: &HipBuffer,
        v: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        step_meta: &HipBuffer,
        kv_dim: u32,
        q8: u32,
    ) -> Result<(), HipError> {
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut mp = step_meta.as_device_ptr();
        let mut kd = kv_dim;
        let mut qkv8 = q8;
        let mut params: [*mut c_void; 7] = [
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
        ];
        let gx = if q8 != 0 {
            kv_dim.div_ceil(32).div_ceil(256)
        } else {
            (kv_dim / 2).div_ceil(256)
        };
        unsafe { self.kv_write_f16_meta.launch(stream, (gx, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn attention_decode_split_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        step_meta: &HipBuffer,
        part_out: &HipBuffer,
        part_ml: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        n_splits: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        self.attention_decode_split_or_meta(
            stream,
            q,
            kv,
            kv_byte_offset,
            page_table,
            0,
            Some(step_meta),
            part_out,
            part_ml,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            sliding_window,
            n_splits,
            q8,
            attn_softcap,
        )
    }

    pub fn attention_decode_split_or_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        pos0: u32,
        step_meta: Option<&HipBuffer>,
        part_out: &HipBuffer,
        part_ml: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        n_splits: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        if n_splits == 0 || n_splits > 32 {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta n_splits={n_splits} out of 1..=32"
            )));
        }
        if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta invalid heads {n_heads}/{n_kv_heads}"
            )));
        }
        let group_size = n_heads / n_kv_heads;
        if group_size > 16 {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta group_size={group_size} > 16"
            )));
        }
        if head_dim == 0 || head_dim > self.max_head_dim() || !head_dim.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta invalid head_dim={head_dim} (must be even 2..=256)"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut p0 = pos0;
        let mut mp = step_meta.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut pop = part_out.as_device_ptr();
        let mut pmlp = part_ml.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut sw = sliding_window;
        let mut ns = n_splits;
        let mut qkv8 = q8;
        let mut cap = attn_softcap;
        let mut p1: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut pop as *mut _ as *mut c_void,
            &mut pmlp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attention_split_f16_meta
                .launch(stream, (n_kv_heads, n_splits, 1), (32, group_size, 1), 0, &mut p1)
        }?;

        let mut pop2 = part_out.as_device_ptr();
        let mut pmlp2 = part_ml.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut hd2 = head_dim;
        let mut ns2 = n_splits;
        let mut sp2 = self.sinks_ptr();
        let mut p2: [*mut c_void; 6] = [
            &mut pop2 as *mut _ as *mut c_void,
            &mut pmlp2 as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hd2 as *mut _ as *mut c_void,
            &mut ns2 as *mut _ as *mut c_void,
            &mut sp2 as *mut _ as *mut c_void,
        ];
        unsafe { self.attention_merge_f16.launch(stream, (n_heads, 1, 1), (64, 1, 1), 0, &mut p2) }
    }

    /// Split-K decode attention for `n_slots` sequences in two launches: slot `z` has its query row at `q[z]`, its
    /// position and page-table offset in `slot_meta[2 z .. 2 z + 2]`, and writes `out[z]`. `part_out` / `part_ml`
    /// must hold `n_slots * n_heads * n_splits` partial results (`head_dim` floats and 2 floats each).
    pub fn attention_decode_split_slots(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        slot_meta: &HipBuffer,
        part_out: &HipBuffer,
        part_ml: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        n_splits: u32,
        q8: u32,
        n_slots: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        if n_slots == 0 {
            return Ok(());
        }
        if n_splits == 0 || n_splits > 32 {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_slots n_splits={n_splits} out of 1..=32"
            )));
        }
        if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) || n_heads / n_kv_heads > 16 {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_slots invalid heads {n_heads}/{n_kv_heads}"
            )));
        }
        if head_dim == 0 || head_dim > self.max_head_dim() || !head_dim.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_slots invalid head_dim={head_dim} (must be even 2..=256)"
            )));
        }
        let group_size = n_heads / n_kv_heads;
        let mut qp = q.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut mp = slot_meta.as_device_ptr();
        let mut pop = part_out.as_device_ptr();
        let mut pmlp = part_ml.as_device_ptr();
        let (mut nh, mut nkv, mut hd, mut sw, mut ns, mut qkv8, mut cap) =
            (n_heads, n_kv_heads, head_dim, sliding_window, n_splits, q8, attn_softcap);
        let mut p1: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut pop as *mut _ as *mut c_void,
            &mut pmlp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attention_split_f16_slots
                .launch(stream, (n_kv_heads, n_splits, n_slots), (32, group_size, 1), 0, &mut p1)
        }?;
        let mut pop2 = part_out.as_device_ptr();
        let mut pmlp2 = part_ml.as_device_ptr();
        let mut op = out.as_device_ptr();
        let (mut hd2, mut ns2, mut nh2) = (head_dim, n_splits, n_heads);
        let mut sp2 = self.sinks_ptr();
        let mut p2: [*mut c_void; 7] = [
            &mut pop2 as *mut _ as *mut c_void,
            &mut pmlp2 as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hd2 as *mut _ as *mut c_void,
            &mut ns2 as *mut _ as *mut c_void,
            &mut nh2 as *mut _ as *mut c_void,
            &mut sp2 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attention_merge_f16_slots
                .launch(stream, (n_heads, n_slots, 1), (64, 1, 1), 0, &mut p2)
        }
    }

    pub fn rms_norm_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut n = n;
        let mut eps = eps;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.rms_norm_q8_f32.launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn add_rms_norm_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        r: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut rp = r.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut n = n;
        let mut eps = eps;
        let mut params: [*mut c_void; 8] = [
            &mut xp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.add_rms_norm_q8_f32.launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn swiglu_q8(
        &self,
        stream: &HipStream,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
    ) -> Result<(), HipError> {
        let mut gp = gate.as_device_ptr();
        let mut up_p = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 6] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        let n_blocks = n.div_ceil(32);
        if n_blocks == 0 {
            return Ok(());
        }
        unsafe {
            self.swiglu_q8_f32
                .launch(stream, (n_blocks.div_ceil(8), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn geglu_q8(
        &self,
        stream: &HipStream,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
    ) -> Result<(), HipError> {
        let mut gp = gate.as_device_ptr();
        let mut up_p = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut n = n;
        let mut params: [*mut c_void; 6] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        let n_blocks = n.div_ceil(32);
        if n_blocks == 0 {
            return Ok(());
        }
        unsafe {
            self.geglu_q8_f32
                .launch(stream, (n_blocks.div_ceil(8), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn rope_qk_kv_write_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        step_meta: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        rope_base: f32,
        mode: u32,
        q8: u32,
    ) -> Result<(), HipError> {
        if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!("rope_qk_kv_write_meta invalid head_dim={head_dim}")));
        }
        if n_rot > head_dim || !n_rot.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "rope_qk_kv_write_meta invalid n_rot={n_rot} for head_dim={head_dim}"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut mp = step_meta.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut rb = rope_base;
        let mut md = mode;
        let mut qkv8 = q8;
        let mut params: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rope_qk_kv_write_meta
                .launch(stream, (n_heads + n_kv_heads, 1, 1), (128, 1, 1), 0, &mut params)
        }
    }

    pub fn attention_decode_split_q8_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        step_meta: &HipBuffer,
        part_out: &HipBuffer,
        part_ml: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        n_splits: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        if n_splits == 0 || n_splits > 32 {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta n_splits={n_splits} out of 1..=32"
            )));
        }
        if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta invalid heads {n_heads}/{n_kv_heads}"
            )));
        }
        let group_size = n_heads / n_kv_heads;
        if group_size > 16 {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta group_size={group_size} > 16"
            )));
        }
        if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(32) {
            return Err(HipError::InvalidArg(format!(
                "attention_decode_split_meta invalid head_dim={head_dim} (must be a multiple of 32 up to 256)"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut p0 = 0u32;
        let mut mp = step_meta.as_device_ptr();
        let mut pop = part_out.as_device_ptr();
        let mut pmlp = part_ml.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut sw = sliding_window;
        let mut ns = n_splits;
        let mut qkv8 = q8;
        let mut cap = attn_softcap;
        let mut p1: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut pop as *mut _ as *mut c_void,
            &mut pmlp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attention_split_f16_meta
                .launch(stream, (n_kv_heads, n_splits, 1), (32, group_size, 1), 0, &mut p1)
        }?;

        let mut pop2 = part_out.as_device_ptr();
        let mut pmlp2 = part_ml.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut xqp = xq.as_device_ptr();
        let mut xscp = xsc.as_device_ptr();
        let mut hd2 = head_dim;
        let mut ns2 = n_splits;
        let mut sp2 = self.sinks_ptr();
        let mut p2: [*mut c_void; 8] = [
            &mut pop2 as *mut _ as *mut c_void,
            &mut pmlp2 as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xscp as *mut _ as *mut c_void,
            &mut hd2 as *mut _ as *mut c_void,
            &mut ns2 as *mut _ as *mut c_void,
            &mut sp2 as *mut _ as *mut c_void,
        ];
        unsafe { self.attention_merge_q8_f16.launch(stream, (n_heads, 1, 1), (64, 1, 1), 0, &mut p2) }
    }

    pub fn attention_prefill(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        sliding_window: u32,
        batch: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        self.attention_prefill_or_meta(
            stream,
            q,
            kv,
            kv_byte_offset,
            page_table,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            None,
            sliding_window,
            batch,
            q8,
            attn_softcap,
        )
    }

    pub fn attention_prefill_or_meta(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        step_meta: Option<&HipBuffer>,
        sliding_window: u32,
        batch: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        self.attention_prefill_vis(
            stream,
            q,
            kv,
            kv_byte_offset,
            page_table,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            pos0,
            step_meta,
            sliding_window,
            batch,
            q8,
            0,
            attn_softcap,
        )
    }

    /// `attention_prefill_or_meta` where keys below `vis_end` are visible to every query, also ahead of it
    /// (a bidirectional image block ending at `vis_end`; 0 = causal).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_vis(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        pos0: u32,
        step_meta: Option<&HipBuffer>,
        sliding_window: u32,
        batch: u32,
        q8: u32,
        vis_end: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(HipError::InvalidArg(format!("attention invalid heads {n_heads}/{n_kv_heads}")));
        }
        if head_dim == 0 || head_dim > self.max_head_dim() || !head_dim.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "attention invalid head_dim={head_dim} (must be even 2..=256)"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut mp = step_meta.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut sw = sliding_window;
        let mut b = batch;
        let mut qkv8 = q8;
        let mut ve = vis_end;
        let mut cap = attn_softcap;
        let mut sp = self.sinks_ptr();
        let mut params: [*mut c_void; 15] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
            &mut ve as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attention_prefill_f16
                .launch(stream, (n_heads, batch.div_ceil(8), 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn argmax(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        part_v: &HipBuffer,
        part_i: &HipBuffer,
        out_idx: &HipBuffer,
        n: u32,
    ) -> Result<(), HipError> {
        self.argmax_at(stream, x, 0, part_v, part_i, out_idx, 0, n)
    }

    pub fn argmax_at(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        x_byte_off: usize,
        part_v: &HipBuffer,
        part_i: &HipBuffer,
        out_idx: &HipBuffer,
        out_byte_off: usize,
        n: u32,
    ) -> Result<(), HipError> {
        let n_parts = n.div_ceil(1024).clamp(1, 256);
        let mut xp = x.device_ptr_at(x_byte_off)?;
        let mut pvp = part_v.as_device_ptr();
        let mut pip = part_i.as_device_ptr();
        let mut n_mut = n;
        let mut p1: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut n_mut as *mut _ as *mut c_void,
        ];
        unsafe { self.argmax_p1.launch(stream, (n_parts, 1, 1), (256, 1, 1), 0, &mut p1) }?;

        let mut pvp2 = part_v.as_device_ptr();
        let mut pip2 = part_i.as_device_ptr();
        let mut op = out_idx.device_ptr_at(out_byte_off)?;
        let mut np = n_parts;
        let mut p2: [*mut c_void; 4] = [
            &mut pvp2 as *mut _ as *mut c_void,
            &mut pip2 as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
        ];
        unsafe { self.argmax_p2.launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut p2) }
    }

    pub fn rope_slots(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        slot_meta: &HipBuffer,
        slot_delta: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        rope_base: f32,
        mode: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut mp = slot_meta.as_device_ptr();
        let mut dp = slot_delta.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut rb = rope_base;
        let mut md = mode;
        let mut b = batch;
        let total = n_heads * (n_rot / 2);
        if n_rot > self.max_head_dim() || !n_rot.is_multiple_of(2) || n_rot > head_dim {
            return Err(HipError::InvalidArg(format!(
                "rope_slots invalid n_rot={n_rot} for head_dim={head_dim}"
            )));
        }
        if total == 0 || batch == 0 {
            return Ok(());
        }
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe { self.rope_slots_f32.launch(stream, (1, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn kv_write_slots(
        &self,
        stream: &HipStream,
        k: &HipBuffer,
        v: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        slot_meta: &HipBuffer,
        kv_dim: u32,
        batch: u32,
        q8: u32,
    ) -> Result<(), HipError> {
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut mp = slot_meta.as_device_ptr();
        let mut kd = kv_dim;
        let mut b = batch;
        let mut qkv8 = q8;
        let mut params: [*mut c_void; 8] = [
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
        ];
        let gx = if q8 != 0 {
            kv_dim.div_ceil(32).div_ceil(256)
        } else {
            (kv_dim / 2).div_ceil(256)
        };
        unsafe { self.kv_write_slots_f16.launch(stream, (gx, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn attention_slots(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kv: &HipBuffer,
        kv_byte_offset: usize,
        page_table: &HipBuffer,
        slot_meta: &HipBuffer,
        out: &HipBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        batch: u32,
        q8: u32,
        attn_softcap: f32,
    ) -> Result<(), HipError> {
        if n_kv_heads == 0 || n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(HipError::InvalidArg(format!("attention invalid heads {n_heads}/{n_kv_heads}")));
        }
        if head_dim == 0 || head_dim > self.max_head_dim() || !head_dim.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!(
                "attention invalid head_dim={head_dim} (must be even 2..=256)"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kvp = kv.device_ptr_at(kv_byte_offset)?;
        let mut ptp = page_table.as_device_ptr();
        let mut mp = slot_meta.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut sw = sliding_window;
        let mut b = batch;
        let mut qkv8 = q8;
        let mut cap = attn_softcap;
        let mut sp = self.sinks_ptr();
        let mut params: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kvp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut qkv8 as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attention_slots_f16
                .launch(stream, (n_heads, batch, 1), (32, 1, 1), 0, &mut params)
        }
    }

    /// PrismML normalized Sylvester Walsh-Hadamard transform (forward or inverse) in f32.
    /// `perm = Some((n_k_heads, rep, head_dim))` applies the `gdn_v_grouped` tiled->grouped permutation.
    pub fn hadamard(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        signs: Option<&HipBuffer>,
        y: &HipBuffer,
        dim: u32,
        block_size: u32,
        batch: u32,
        inverse: bool,
        perm: Option<(u32, u32, u32)>,
    ) -> Result<(), HipError> {
        if block_size == 0 || !block_size.is_power_of_two() || block_size > 1024 {
            return Err(HipError::InvalidArg(format!("hadamard invalid block_size={block_size}")));
        }
        if dim == 0 || !dim.is_multiple_of(block_size) {
            return Err(HipError::InvalidArg(format!(
                "hadamard dim={dim} not multiple of block_size={block_size}"
            )));
        }
        if batch == 0 {
            return Ok(());
        }
        let (pnk, prep, phd) = perm.unwrap_or((1, 1, 1));
        let mut xp = x.as_device_ptr();
        let mut sp = signs.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut yp = y.as_device_ptr();
        let mut d = dim;
        let mut bs = block_size;
        let mut inv = u32::from(inverse);
        let mut nk = pnk;
        let mut rep = prep;
        let mut hd = phd;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut rep as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hadamard_f32
                .launch(stream, (dim / block_size, batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Fused forward PrismML Hadamard transform + Q8 activation quantization.
    pub fn hadamard_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        signs: Option<&HipBuffer>,
        y: Option<&HipBuffer>,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        dim: u32,
        block_size: u32,
        batch: u32,
        perm: Option<(u32, u32, u32)>,
    ) -> Result<(), HipError> {
        if block_size < 32 || !block_size.is_power_of_two() || block_size > 1024 {
            return Err(HipError::InvalidArg(format!("hadamard_q8 invalid block_size={block_size}")));
        }
        if dim == 0 || !dim.is_multiple_of(block_size) {
            return Err(HipError::InvalidArg(format!(
                "hadamard_q8 dim={dim} not multiple of block_size={block_size}"
            )));
        }
        if batch == 0 {
            return Ok(());
        }
        let (pnk, prep, phd) = perm.unwrap_or((1, 1, 1));
        let mut xp = x.as_device_ptr();
        let mut sp = signs.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut yp = y.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut xqp = xq.as_device_ptr();
        let mut xscp = xsc.as_device_ptr();
        let mut d = dim;
        let mut bs = block_size;
        let mut nk = pnk;
        let mut rep = prep;
        let mut hd = phd;
        let mut params: [*mut c_void; 10] = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xscp as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut rep as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hadamard_q8_f32
                .launch(stream, (dim / block_size, batch, 1), (256, 1, 1), 0, &mut params)
        }
    }
}
