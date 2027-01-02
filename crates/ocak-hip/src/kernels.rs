//! HIP C++ matvec/matmul/norm/quant kernels compiled at runtime via `libhiprtc`.
//! Supports `F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` for both decode (`qmv`)
//! and tiled int8-dot prefill (`qmm`).
#![allow(clippy::too_many_arguments)]
use crate::ffi::HipError;
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use std::ffi::c_void;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HipWType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Q2K,
    Q3K,
    IQ1S,
    IQ1M,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ4NL,
    IQ4XS,
    BF16,
    NVFP4,
    Q4_1,
    Q5_0,
    Q5_1,
    PTQ1_0,
    MXFP4,
    Q2_0,
}

impl HipWType {
    pub fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 3,
            Self::Q4K => 4,
            Self::Q5K => 5,
            Self::Q6K => 6,
            Self::Q2K => 7,
            Self::Q3K => 8,
            Self::IQ1S => 9,
            Self::IQ1M => 10,
            Self::IQ2XXS => 11,
            Self::IQ2XS => 12,
            Self::IQ2S => 13,
            Self::IQ3XXS => 14,
            Self::IQ3S => 15,
            Self::IQ4NL => 16,
            Self::IQ4XS => 17,
            Self::BF16 => 18,
            Self::NVFP4 => 19,
            Self::Q4_1 => 20,
            Self::Q5_0 => 21,
            Self::Q5_1 => 22,
            Self::PTQ1_0 => 23,
            Self::MXFP4 => 24,
            Self::Q2_0 => 25,
        }
    }

    pub fn row_bytes(self, k: u32) -> u32 {
        match self {
            Self::F32 => k * 4,
            Self::F16 | Self::BF16 => k * 2,
            Self::Q4_0 => (k / 32) * 18,
            Self::Q4_1 => (k / 32) * 20,
            Self::Q5_0 => (k / 32) * 22,
            Self::Q5_1 => (k / 32) * 24,
            Self::Q8_0 => (k / 32) * 34,
            Self::Q4K => (k / 256) * 144,
            Self::Q5K => (k / 256) * 176,
            Self::Q6K => (k / 256) * 210,
            Self::Q2K => (k / 256) * 84,
            Self::Q3K => (k / 256) * 110,
            Self::IQ1S => (k / 256) * 50,
            Self::IQ1M => (k / 256) * 56,
            Self::IQ2XXS => (k / 256) * 66,
            Self::IQ2XS => (k / 256) * 74,
            Self::IQ2S => (k / 256) * 82,
            Self::IQ3XXS => (k / 256) * 98,
            Self::IQ3S => (k / 256) * 110,
            Self::IQ4NL => (k / 32) * 18,
            Self::IQ4XS => (k / 256) * 136,
            Self::NVFP4 => (k / 64) * 36,
            Self::PTQ1_0 => (k / 128) * 28,
            Self::MXFP4 => (k / 32) * 17,
            Self::Q2_0 => (k / 64) * 18,
        }
    }

    pub fn block_elems(self) -> u32 {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4NL | Self::MXFP4 => 32,
            Self::NVFP4 | Self::Q2_0 => 64,
            Self::PTQ1_0 => 128,
            Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q2K
            | Self::Q3K
            | Self::IQ1S
            | Self::IQ1M
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ2S
            | Self::IQ3XXS
            | Self::IQ3S
            | Self::IQ4XS => 256,
        }
    }

    pub fn validate_k(self, k: u32) -> Result<(), HipError> {
        let be = self.block_elems();
        if k == 0 || !k.is_multiple_of(be) {
            return Err(HipError::InvalidArg(format!(
                "invalid k={k} for {self:?} (must be non-zero multiple of {be})"
            )));
        }
        Ok(())
    }

    pub fn uses_q8_act(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    pub fn is_iq(self) -> bool {
        matches!(
            self,
            Self::IQ1S | Self::IQ1M | Self::IQ2XXS | Self::IQ2XS | Self::IQ2S | Self::IQ3XXS | Self::IQ3S | Self::IQ4NL | Self::IQ4XS
        )
    }
}

pub const KERNELS_SRC: &str = r#"
// ---------------------------------------------------------------------------
// 1. RMSNorm: y[row] = rms_norm(x[row], w, eps)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    u32 n,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 row = blockIdx.x;
    const float* xr = x + (u64)row * n;
    float* yr = y + (u64)row * n;

    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = xr[i];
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

// ---------------------------------------------------------------------------
// 2. Quantize activations to int8 blocks of 32 (GROUP32 and opt-in GROUP256)
// ---------------------------------------------------------------------------
// Hyper-connection low-rank epilogue over `batch` rows: scale by 1/hc, silu the head rows into `inp`,
// and (when `inject`) move the trailing `hc` rows of each row to `inj` (not silu'd).
extern "C" __global__ __launch_bounds__(256)
void hc_lo_f32(
    const float* __restrict__ li,
    float* __restrict__ inp,
    float* __restrict__ inj,
    u32 rows,
    u32 hc,
    u32 inject,
    u32 batch
) {
    u32 head = rows - (inject ? hc : 0u);
    u32 gid = blockIdx.x * 256u + threadIdx.x;
    u32 t = gid / rows;
    u32 i = gid - t * rows;
    if (t >= batch) return;
    float inv = 1.0f / (float)hc;
    const float* l = li + (u64)t * rows;
    if (i < head) {
        float v = l[i] * inv;
        inp[(u64)t * head + i] = v / (1.0f + expf(-v));
    } else {
        inj[(u64)t * hc + (i - head)] = l[i] * inv;
    }
}

// Hyper-connection low-rank epilogue + Q8 of the head: scale by 1/hc, silu the head rows into
// `inp` and quantize them (same warp_quant_q8_block as quant_q8), move the inject tail to `inj`.
// Requires (n - hc) % 32 == 0 when inject (one batch row) so the Q8 collective is warp-uniform.
extern "C" __global__ __launch_bounds__(256)
void hc_lo_q8_f32(
    const float* __restrict__ li,
    float* __restrict__ inp,
    float* __restrict__ inj,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc,
    u32 inject
) {
    u32 head = n - (inject ? hc : 0u);
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float inv = 1.0f / (float)hc;
    float v = li[i] * inv;
    if (i < head) {
        float sv = v / (1.0f + expf(-v));
        inp[i] = sv;
        warp_quant_q8_block(sv, i & 31u, i >> 5, xq, xsc);
    } else {
        inj[i - head] = v;
    }
}

// Hyper-connection reduce: mixed[d] = (1/hc) * sum_s xn[s*n+d] * sigmoid(gate[s*n+d]).
extern "C" __global__ __launch_bounds__(256)
void hc_reduce_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    u32 n,
    u32 hc
) {
    u32 d = blockIdx.x * 256u + threadIdx.x;
    if (d >= n) return;
    float acc = 0.0f;
    for (u32 s = 0u; s < hc; s++) {
        float g = gate[s * n + d];
        acc = __fmaf_rn(xn[s * n + d], 1.0f / (1.0f + __expf(-g)), acc);
    }
    mixed[d] = acc * (1.0f / (float)hc);
}

// Hyper-connection combine: res[s*n+d] += y[d] * 2*sigmoid(inject[s]) for every stream s.
extern "C" __global__ __launch_bounds__(256)
void hc_combine_f32(
    float* __restrict__ res,
    const float* __restrict__ y,
    const float* __restrict__ inject,
    u32 n,
    u32 hc
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n * hc) return;
    u32 s = i / n;
    u32 d = i - s * n;
    res[i] = __fmaf_rn(2.0f / (1.0f + __expf(-inject[s])), y[d], res[i]);
}

// Batched hyper-connection reduce over `batch` rows: mixed[t][d] = mean_s(xn[t][s*n+d] * sigmoid(gate[t][s*n+d])).
extern "C" __global__ __launch_bounds__(256)
void hc_reduce_batch_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    u32 n,
    u32 hc,
    u32 batch
) {
    u32 d = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    if (d >= n || t >= batch) return;
    const float* xr = xn + (u64)t * hc * n;
    const float* gr = gate + (u64)t * hc * n;
    float acc = 0.0f;
    for (u32 s = 0u; s < hc; s++) {
        float g = gr[(u64)s * n + d];
        acc = __fmaf_rn(xr[(u64)s * n + d], 1.0f / (1.0f + __expf(-g)), acc);
    }
    mixed[(u64)t * n + d] = acc * (1.0f / (float)hc);
}

// Batched hyper-connection combine over `batch` rows:
// res[t][s*n+d] += y[t][d] * 2*sigmoid(inject[t][s]).
extern "C" __global__ __launch_bounds__(256)
void hc_combine_batch_f32(
    float* __restrict__ res,
    const float* __restrict__ y,
    const float* __restrict__ inject,
    u32 n,
    u32 hc,
    u32 batch
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    u32 total = n * hc;
    if (i >= total || t >= batch) return;
    u32 s = i / n;
    u32 d = i - s * n;
    u64 ro = (u64)t * hc * n;
    float w = 2.0f / (1.0f + __expf(-inject[(u64)t * hc + s]));
    res[ro + i] = __fmaf_rn(w, y[(u64)t * n + d], res[ro + i]);
}

// Batched FFN epilogue: res[t][s*n+d] += 2*sigmoid(inject[t][s]) * (routed[t][d] + sg[t]*shared[t][d]).
// Same arithmetic as routed add_scaled_id + shared add_scaled_id + hc_combine_batch in one kernel.
extern "C" __global__ __launch_bounds__(256)
void hc_combine_scaled_add_batch_f32(
    float* __restrict__ res,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inject,
    u32 n,
    u32 hc,
    u32 batch
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 t = blockIdx.y;
    u32 total = n * hc;
    if (i >= total || t >= batch) return;
    u32 s = i / n;
    u32 d = i - s * n;
    u64 ro = (u64)t * hc * n;
    u64 row = (u64)t * n + d;
    float w = 2.0f / (1.0f + __expf(-inject[(u64)t * hc + s]));
    float y = __fmaf_rn(sg[t], shared[row], routed[row]);
    res[ro + i] = __fmaf_rn(w, y, res[ro + i]);
}

// Batched sigmoid dot: out[t] = sigmoid(sum_i x[t*n+i] * w[i]) (shared-expert scalar gate).
extern "C" __global__ __launch_bounds__(256)
void dot_sig_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    u32 n,
    u32 batch
) {
    __shared__ float sm[8];
    u32 t = blockIdx.x;
    if (t >= batch) return;
    u32 lid = threadIdx.x;
    const float* xr = x + (u64)t * n;
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) ss = __fmaf_rn(xr[i], w[i], ss);
    ss = wave32_sum_f32(ss);
    if ((lid & 31u) == 0u) sm[lid >> 5] = ss;
    lds_barrier();
    if (lid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (u32 k = 0u; k < 8u; k++) tot += sm[k];
        out[t] = 1.0f / (1.0f + __expf(-tot));
    }
}

extern "C" __global__ __launch_bounds__(256)
void quant_q8(
    const f32x4* __restrict__ x4,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_blocks
) {
    u32 gid = blockIdx.x * 256u + threadIdx.x;
    u32 blk = gid >> 3;
    u32 lane = gid & 7u;
    if (blk >= n_blocks) return;

    f32x4 v = x4[gid];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 8));

    float dx = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    i32 q0 = min(127, max(-127, __float2int_rn(v.x * inv)));
    i32 q1 = min(127, max(-127, __float2int_rn(v.y * inv)));
    i32 q2 = min(127, max(-127, __float2int_rn(v.z * inv)));
    i32 q3 = min(127, max(-127, __float2int_rn(v.w * inv)));
    xq[gid] = (u32)(q0 & 0xFF) | ((u32)(q1 & 0xFF) << 8)
            | ((u32)(q2 & 0xFF) << 16) | ((u32)(q3 & 0xFF) << 24);

    i32 s = q0 + q1 + q2 + q3;
    i32 s0 = (lane < 4u) ? s : 0;
    i32 s1 = (lane < 4u) ? 0 : s;
    s0 += __shfl_xor(s0, 4, 8); s0 += __shfl_xor(s0, 2, 8); s0 += __shfl_xor(s0, 1, 8);
    s1 += __shfl_xor(s1, 4, 8); s1 += __shfl_xor(s1, 2, 8); s1 += __shfl_xor(s1, 1, 8);
    if (lane == 0u) {
        xsc[blk] = { dx, dx * (float)s0, dx * (float)s1, 0.0f };
    }
}

extern "C" __global__ __launch_bounds__(256)
void quant_q8_g256(
    const f32x4* __restrict__ x4,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_blocks
) {
    __shared__ float gmax[8];
    u32 gid = blockIdx.x * 256u + threadIdx.x;
    u32 lid = threadIdx.x;
    u32 blk = gid >> 3;
    u32 lane = gid & 7u;
    bool live = blk < n_blocks;

    f32x4 v = live ? x4[gid] : f32x4{0.0f, 0.0f, 0.0f, 0.0f};
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    if ((lid & 31u) == 0u) gmax[lid >> 5] = amax;
    lds_barrier();
    u32 grp = lid >> 6;
    amax = fmaxf(gmax[grp * 2u], gmax[grp * 2u + 1u]);
    if (!live) return;

    float dx = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    i32 q0 = min(127, max(-127, __float2int_rn(v.x * inv)));
    i32 q1 = min(127, max(-127, __float2int_rn(v.y * inv)));
    i32 q2 = min(127, max(-127, __float2int_rn(v.z * inv)));
    i32 q3 = min(127, max(-127, __float2int_rn(v.w * inv)));
    xq[gid] = (u32)(q0 & 0xFF) | ((u32)(q1 & 0xFF) << 8)
            | ((u32)(q2 & 0xFF) << 16) | ((u32)(q3 & 0xFF) << 24);

    i32 s = q0 + q1 + q2 + q3;
    s += __shfl_xor(s, 4, 8); s += __shfl_xor(s, 2, 8); s += __shfl_xor(s, 1, 8);
    if (lane == 0u) {
        xsc[blk] = { dx, __int_as_float(s), 0.0f, 0.0f };
    }
}

// ---------------------------------------------------------------------------
// 3. Block-level (32-weight) unpackers for decode qmv
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dqi32_q4_0(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 b = rb + blk * 18u;
    d = f16at(w32, b);
    u32 o = b + 2u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 v = bytes4(w32, o + i * 4u);
        q[i]     = sub_bytes(v & 0x0F0F0F0Fu, 0x08080808u);
        q[i + 4] = sub_bytes((v >> 4) & 0x0F0F0F0Fu, 0x08080808u);
    }
}

__device__ __forceinline__ void dqi32_q8_0(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 b = rb + blk * 34u;
    d = f16at(w32, b);
    u32 o = b + 2u;
    u32 a = o >> 2;
    u32 sh = (o & 2u) << 3;
    // Branchless: 34-byte blocks alternate 0/2 mod 4, so a warp always mixes both alignments.
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        q[i] = __funnelshift_r(w32[a + i], w32[a + i + 1], sh);
    }
}

__device__ __forceinline__ float e8m0_half_f32(u8 x) {
    u32 bits = (x < 2u) ? (0x00200000u << x) : ((u32)(x - 1u) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void dqi32_mxfp4(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 bo = rb + blk * 17u;
    d = e8m0_half_f32(((const u8*)w32)[bo]);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 v = bytes4(w32, bo + 1u + (u32)i * 4u);
        q[i] = pack4_fp4_u8(v & 0x0F0F0F0Fu);
        q[i + 4] = pack4_fp4_u8((v >> 4u) & 0x0F0F0F0Fu);
    }
}

__device__ __forceinline__ void dqi32_q4_k(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d, float& mn
) {
    u32 b = rb + (blk >> 3) * 144u;
    u32 j = blk & 7u;
    u32 dd = w32[b >> 2];
    float d0 = f16_bits_to_f32((u16)(dd & 0xFFFFu));
    float dm = f16_bits_to_f32((u16)(dd >> 16));
    u32 s0 = w32[(b >> 2) + 1u];
    u32 s1 = w32[(b >> 2) + 2u];
    u32 s2 = w32[(b >> 2) + 3u];
    u32 sc, m;
    if (j < 4u) {
        u32 sh = j * 8u;
        sc = (s0 >> sh) & 63u;
        m  = (s1 >> sh) & 63u;
    } else {
        u32 sh = (j - 4u) * 8u;
        u32 b2 = (s2 >> sh) & 0xFFu;
        sc = (b2 & 0xFu) | (((s0 >> (sh + 6u)) & 3u) << 4);
        m  = (b2 >> 4)   | (((s1 >> (sh + 6u)) & 3u) << 4);
    }
    d = d0 * (float)sc;
    mn = dm * (float)m;
    u32 sh = (j & 1u) * 4u;
    u32 qo = (b + 16u + (j >> 1) * 32u) >> 2;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        q[i] = (w32[qo + i] >> sh) & 0x0F0F0F0Fu;
    }
}

__device__ __forceinline__ void dqi32_q5_k(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d, float& mn
) {
    u32 b = rb + (blk >> 3) * 176u;
    u32 j = blk & 7u;
    u32 dd = w32[b >> 2];
    float d0 = f16_bits_to_f32((u16)(dd & 0xFFFFu));
    float dm = f16_bits_to_f32((u16)(dd >> 16));
    u32 s0 = w32[(b >> 2) + 1u];
    u32 s1 = w32[(b >> 2) + 2u];
    u32 s2 = w32[(b >> 2) + 3u];
    u32 sc, m;
    if (j < 4u) {
        u32 sh = j * 8u;
        sc = (s0 >> sh) & 63u;
        m  = (s1 >> sh) & 63u;
    } else {
        u32 sh = (j - 4u) * 8u;
        u32 b2 = (s2 >> sh) & 0xFFu;
        sc = (b2 & 0xFu) | (((s0 >> (sh + 6u)) & 3u) << 4);
        m  = (b2 >> 4)   | (((s1 >> (sh + 6u)) & 3u) << 4);
    }
    d = d0 * (float)sc;
    mn = dm * (float)m;
    u32 sh = (j & 1u) * 4u;
    u32 qo = (b + 48u + (j >> 1) * 32u) >> 2;
    u32 ho = (b + 16u) >> 2;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        q[i] = ((w32[qo + i] >> sh) & 0x0F0F0F0Fu) | (((w32[ho + i] >> j) & 0x01010101u) << 4);
    }
}

__device__ __forceinline__ void dqi32_q6_k(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d0_out, float& d1_out
) {
    u32 b = rb + (blk >> 3) * 210u;
    u32 j = blk & 7u;
    u32 half_ = j >> 2;
    u32 g = j & 3u;
    u32 qlo = b + half_ * 64u + (g & 1u) * 32u;
    u32 qho = b + 128u + half_ * 32u;
    u32 sl = (g >> 1) * 4u;
    u32 sh = g * 2u;
    float dbase = f16at(w32, b + 208u);
    u32 sc_off = b + 192u + half_ * 8u + 2u * g;
    u32 sc2 = (w32[sc_off >> 2] >> ((sc_off & 2u) << 3)) & 0xFFFFu;
    d0_out = dbase * (float)(i8)(sc2 & 0xFFu);
    d1_out = dbase * (float)(i8)(sc2 >> 8);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 lo = bytes4(w32, qlo + i * 4u);
        u32 hi = bytes4(w32, qho + i * 4u);
        u32 u = ((lo >> sl) & 0x0F0F0F0Fu) | (((hi >> sh) & 0x03030303u) << 4);
        q[i] = sub_bytes(u, 0x20202020u);
    }
}

__device__ __forceinline__ void dqi32_q2_k(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d_out, float& m0_out, float& m1_out
) {
    u32 b = rb + (blk >> 3) * 84u;
    u32 ib = blk & 7u;
    u32 half_ = ib >> 2;
    u32 g = ib & 3u;
    u32 s_off = b + half_ * 8u + 2u * g;
    u32 s01 = (w32[s_off >> 2] >> ((s_off & 2u) << 3)) & 0xFFFFu;
    u32 s0 = s01 & 0xFFu, s1 = s01 >> 8;
    u32 qo = (b + 16u + half_ * 32u) >> 2;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        q[i] = ((w32[qo + i] >> (2u * g)) & 0x03030303u) * ((i < 4) ? (s0 & 0xFu) : (s1 & 0xFu));
    }
    u32 dd = w32[(b + 80u) >> 2];
    d_out = f16_bits_to_f32((u16)(dd & 0xFFFFu));
    float dmin = f16_bits_to_f32((u16)(dd >> 16));
    m0_out = dmin * (float)(s0 >> 4);
    m1_out = dmin * (float)(s1 >> 4);
}

__device__ __forceinline__ void dqi32_q3_k(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d0_out, float& d1_out
) {
    u32 b = rb + (blk >> 3) * 110u;
    u32 ib = blk & 7u;
    u32 half_ = ib >> 2;
    u32 g = ib & 3u;
    u32 qo = b + 32u + half_ * 32u;
    u32 hs = half_ * 4u + g;
    u32 sh = (b & 3u) << 3;
    u32 qa = qo >> 2, ha = b >> 2;
    u32 prev = ((w32[qa] >> (2u * g)) & 0x03030303u) | (((w32[ha] >> hs) & 0x01010101u) << 2);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 next = ((w32[qa + i + 1] >> (2u * g)) & 0x03030303u) | (((w32[ha + i + 1] >> hs) & 0x01010101u) << 2);
        u32 aligned = (sh == 0u) ? prev : ((prev >> sh) | (next << (32u - sh)));
        q[i] = sub_bytes(aligned, 0x04040404u);
        prev = next;
    }
    float d = f16at(w32, b + 108u);
    u32 s01 = bytes4(w32, b + 96u + 4u * (g >> 1));
    u32 s2w = bytes4(w32, b + 104u);
    u32 is0 = half_ * 8u + 2u * g;
    u32 lo0 = (s01 >> (8u * (is0 & 3u) + 4u * half_)) & 0xFu;
    u32 hi0 = (s2w >> (8u * (is0 & 3u) + 2u * (is0 >> 2))) & 3u;
    d0_out = d * (float)((i32)(lo0 | (hi0 << 4)) - 32);
    u32 is1 = is0 + 1u;
    u32 lo1 = (s01 >> (8u * (is1 & 3u) + 4u * half_)) & 0xFu;
    u32 hi1 = (s2w >> (8u * (is1 & 3u) + 2u * (is1 >> 2))) & 3u;
    d1_out = d * (float)((i32)(lo1 | (hi1 << 4)) - 32);
}

__device__ __forceinline__ float bf16_bits_to_f32(u16 h) {
    return __uint_as_float((u32)h << 16);
}

__device__ __forceinline__ float ue4m3_to_fp32(u8 x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    i32 exp = (i32)((x >> 3) & 0xFu);
    float man = (float)(x & 7u);
    return (exp == 0) ? ldexpf(man, -10) : ldexpf(1.0f + man * 0.125f, exp - 8);
}

__device__ __forceinline__ u32 pack4_fp4(u32 nibs) {
    static const i8 LUT[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    u32 b0 = (u32)(u8)LUT[nibs & 15u];
    u32 b1 = (u32)(u8)LUT[(nibs >> 8) & 15u];
    u32 b2 = (u32)(u8)LUT[(nibs >> 16) & 15u];
    u32 b3 = (u32)(u8)LUT[(nibs >> 24) & 15u];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void dqi32_nvfp4(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d0_out, float& d1_out
) {
    u32 b = rb + (blk >> 1) * 36u;
    u32 bw = b >> 2;
    u32 half_ = blk & 1u;
    u32 scales = w32[bw];
    d0_out = ue4m3_to_fp32((u8)((scales >> (half_ * 16u)) & 0xFFu));
    d1_out = ue4m3_to_fp32((u8)((scales >> (half_ * 16u + 8u)) & 0xFFu));
    u32 s0 = half_ * 2u;
    u32 v0 = w32[bw + 1u + s0 * 2u];
    u32 v1 = w32[bw + 2u + s0 * 2u];
    q[0] = pack4_fp4(v0 & 0x0F0F0F0Fu);
    q[1] = pack4_fp4(v1 & 0x0F0F0F0Fu);
    q[2] = pack4_fp4((v0 >> 4) & 0x0F0F0F0Fu);
    q[3] = pack4_fp4((v1 >> 4) & 0x0F0F0F0Fu);
    u32 v2 = w32[bw + 3u + s0 * 2u];
    u32 v3 = w32[bw + 4u + s0 * 2u];
    q[4] = pack4_fp4(v2 & 0x0F0F0F0Fu);
    q[5] = pack4_fp4(v3 & 0x0F0F0F0Fu);
    q[6] = pack4_fp4((v2 >> 4) & 0x0F0F0F0Fu);
    q[7] = pack4_fp4((v3 >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ u32 qh4_bits(u32 qh, u32 shift) {
    u32 b = (qh >> shift) & 0xFu;
    return ((b & 1u) << 4) | ((b & 2u) << 11) | ((b & 4u) << 18) | ((b & 8u) << 25);
}

__device__ __forceinline__ void dqi32_q4_1(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d, float& mn
) {
    u32 b = rb + blk * 20u;
    d = f16at(w32, b);
    mn = -f16at(w32, b + 2u);
    u32 o = b + 4u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 v = bytes4(w32, o + i * 4u);
        q[i]     = v & 0x0F0F0F0Fu;
        q[i + 4] = (v >> 4) & 0x0F0F0F0Fu;
    }
}

__device__ __forceinline__ void dqi32_q5_0(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 b = rb + blk * 22u;
    d = f16at(w32, b);
    u32 qh = bytes4(w32, b + 2u);
    u32 o = b + 6u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 v = bytes4(w32, o + i * 4u);
        q[i]     = sub_bytes((v & 0x0F0F0F0Fu) | qh4_bits(qh, i * 4u), 0x10101010u);
        q[i + 4] = sub_bytes(((v >> 4) & 0x0F0F0F0Fu) | qh4_bits(qh, 16u + i * 4u), 0x10101010u);
    }
}

__device__ __forceinline__ void dqi32_q5_1(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d, float& mn
) {
    u32 b = rb + blk * 24u;
    d = f16at(w32, b);
    mn = -f16at(w32, b + 2u);
    u32 qh = bytes4(w32, b + 4u);
    u32 o = b + 8u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 v = bytes4(w32, o + i * 4u);
        q[i]     = (v & 0x0F0F0F0Fu) | qh4_bits(qh, i * 4u);
        q[i + 4] = ((v >> 4) & 0x0F0F0F0Fu) | qh4_bits(qh, 16u + i * 4u);
    }
}

// ---------------------------------------------------------------------------
// 4. Decode matvec (batch = 1..8): 32 lanes/row, 4 rows/workgroup
// ---------------------------------------------------------------------------
#define MAXB 8u

extern "C" __global__ __launch_bounds__(128)
void qmv_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        const float* wr = w + (u64)row * k;
        for (u32 i = tid; i < k; i += 32u) {
            float wv = wr[i];
            for (u32 t = 0; t < batch; t++) acc[t] = __fmaf_rn(wv, x[(u64)t * k + i], acc[t]);
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmv_f16(
    const u16* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        const u16* wr = w + (u64)row * k;
        for (u32 i = tid; i < k; i += 32u) {
            float wv = f16_bits_to_f32(wr[i]);
            for (u32 t = 0; t < batch; t++) acc[t] = __fmaf_rn(wv, x[(u64)t * k + i], acc[t]);
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmv_bf16(
    const u16* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        const u16* wr = w + (u64)row * k;
        for (u32 i = tid; i < k; i += 32u) {
            float wv = bf16_bits_to_f32(wr[i]);
            for (u32 t = 0; t < batch; t++) acc[t] = __fmaf_rn(wv, x[(u64)t * k + i], acc[t]);
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

#define DEFINE_QMV_FLOAT_EXACT(NAME, T, CVT, B) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const T* __restrict__ w, \
    const float* __restrict__ x, \
    float* __restrict__ y, \
    u32 k, u32 m \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0u; t < (B); t++) acc[t] = 0.0f; \
    if (row < m) { \
        const T* wr = w + (u64)row * k; \
        u32 i = tid; \
        /* 16 then 8 independent loads in flight per lane, then the FMAs in the original per-lane order (bit-exact). */ \
        for (; i + 480u < k; i += 512u) { \
            float wv[16]; \
            _Pragma("unroll") \
            for (u32 j = 0u; j < 16u; j++) wv[j] = CVT(wr[i + 32u * j]); \
            _Pragma("unroll") \
            for (u32 t = 0u; t < (B); t++) { \
                float xv[16]; \
                _Pragma("unroll") \
                for (u32 j = 0u; j < 16u; j++) xv[j] = x[(u64)t * k + i + 32u * j]; \
                _Pragma("unroll") \
                for (u32 j = 0u; j < 16u; j++) acc[t] = __fmaf_rn(wv[j], xv[j], acc[t]); \
            } \
        } \
        for (; i + 224u < k; i += 256u) { \
            float wv[8]; \
            _Pragma("unroll") \
            for (u32 j = 0u; j < 8u; j++) wv[j] = CVT(wr[i + 32u * j]); \
            _Pragma("unroll") \
            for (u32 t = 0u; t < (B); t++) { \
                float xv[8]; \
                _Pragma("unroll") \
                for (u32 j = 0u; j < 8u; j++) xv[j] = x[(u64)t * k + i + 32u * j]; \
                _Pragma("unroll") \
                for (u32 j = 0u; j < 8u; j++) acc[t] = __fmaf_rn(wv[j], xv[j], acc[t]); \
            } \
        } \
        for (; i < k; i += 32u) { \
            float wv = CVT(wr[i]); \
            _Pragma("unroll") \
            for (u32 t = 0u; t < (B); t++) acc[t] = __fmaf_rn(wv, x[(u64)t * k + i], acc[t]); \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0u; t < (B); t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

#define CVT_F32(v) (v)
DEFINE_QMV_FLOAT_EXACT(qmv1_f32, float, CVT_F32, 1u)
DEFINE_QMV_FLOAT_EXACT(qmv2_f32, float, CVT_F32, 2u)
DEFINE_QMV_FLOAT_EXACT(qmv3_f32, float, CVT_F32, 3u)
DEFINE_QMV_FLOAT_EXACT(qmv1_f16, u16, f16_bits_to_f32, 1u)
DEFINE_QMV_FLOAT_EXACT(qmv2_f16, u16, f16_bits_to_f32, 2u)
DEFINE_QMV_FLOAT_EXACT(qmv3_f16, u16, f16_bits_to_f32, 3u)
DEFINE_QMV_FLOAT_EXACT(qmv1_bf16, u16, bf16_bits_to_f32, 1u)
DEFINE_QMV_FLOAT_EXACT(qmv2_bf16, u16, bf16_bits_to_f32, 2u)
DEFINE_QMV_FLOAT_EXACT(qmv3_bf16, u16, bf16_bits_to_f32, 3u)
// 4 to 8 rows: the same per-lane FMA order as the generic qmv_* kernels (bit-identical results), eight weight loads
// in flight per lane and the batch loop unrolled (the generic kernels loop over a runtime batch one load at a time).
DEFINE_QMV_FLOAT_EXACT(qmv4_f32, float, CVT_F32, 4u)
DEFINE_QMV_FLOAT_EXACT(qmv5_f32, float, CVT_F32, 5u)
DEFINE_QMV_FLOAT_EXACT(qmv6_f32, float, CVT_F32, 6u)
DEFINE_QMV_FLOAT_EXACT(qmv7_f32, float, CVT_F32, 7u)
DEFINE_QMV_FLOAT_EXACT(qmv8_f32, float, CVT_F32, 8u)
DEFINE_QMV_FLOAT_EXACT(qmv4_f16, u16, f16_bits_to_f32, 4u)
DEFINE_QMV_FLOAT_EXACT(qmv5_f16, u16, f16_bits_to_f32, 5u)
DEFINE_QMV_FLOAT_EXACT(qmv6_f16, u16, f16_bits_to_f32, 6u)
DEFINE_QMV_FLOAT_EXACT(qmv7_f16, u16, f16_bits_to_f32, 7u)
DEFINE_QMV_FLOAT_EXACT(qmv8_f16, u16, f16_bits_to_f32, 8u)
DEFINE_QMV_FLOAT_EXACT(qmv4_bf16, u16, bf16_bits_to_f32, 4u)
DEFINE_QMV_FLOAT_EXACT(qmv5_bf16, u16, bf16_bits_to_f32, 5u)
DEFINE_QMV_FLOAT_EXACT(qmv6_bf16, u16, bf16_bits_to_f32, 6u)
DEFINE_QMV_FLOAT_EXACT(qmv7_bf16, u16, bf16_bits_to_f32, 7u)
DEFINE_QMV_FLOAT_EXACT(qmv8_bf16, u16, bf16_bits_to_f32, 8u)
#undef CVT_F32

// Wide BF16 matvec: one 256-thread workgroup per output row, 128-bit weight/activation loads,
// batch 1..4. Mirrors Vulkan's qmv_bf16_wg.comp. Not bitwise-identical to the 32-lane exact path
// (different reduction tree); selected only when OCAK_HIP_QMV_BF16_WG=1.
#define DEFINE_QMV_BF16_WG(NAME, B) \
extern "C" __global__ __launch_bounds__(256) \
void NAME( \
    const u16* __restrict__ w, \
    const float* __restrict__ x, \
    float* __restrict__ y, \
    u32 k, u32 m \
) { \
    __shared__ float sm[4][8]; \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x; \
    u32 nv = k >> 3; \
    u32 kv4 = k >> 2; \
    const u32x4* w4 = (const u32x4*)w; \
    const f32x4* x4 = (const f32x4*)x; \
    float acc[(B)]; \
    _Pragma("unroll") \
    for (u32 t = 0u; t < (B); t++) acc[t] = 0.0f; \
    if (row < m) { \
        for (u32 i = tid; i < nv; i += 256u) { \
            u32x4 wv = w4[(u64)row * nv + i]; \
            float w0 = __uint_as_float(wv.x << 16); \
            float w1 = __uint_as_float(wv.x & 0xffff0000u); \
            float w2 = __uint_as_float(wv.y << 16); \
            float w3 = __uint_as_float(wv.y & 0xffff0000u); \
            float w4f = __uint_as_float(wv.z << 16); \
            float w5 = __uint_as_float(wv.z & 0xffff0000u); \
            float w6 = __uint_as_float(wv.w << 16); \
            float w7 = __uint_as_float(wv.w & 0xffff0000u); \
            _Pragma("unroll") \
            for (u32 t = 0u; t < (B); t++) { \
                u64 xb = (u64)t * kv4 + 2u * i; \
                f32x4 xa = x4[xb]; \
                f32x4 xc = x4[xb + 1u]; \
                acc[t] = __fmaf_rn(w0, xa.x, acc[t]); \
                acc[t] = __fmaf_rn(w1, xa.y, acc[t]); \
                acc[t] = __fmaf_rn(w2, xa.z, acc[t]); \
                acc[t] = __fmaf_rn(w3, xa.w, acc[t]); \
                acc[t] = __fmaf_rn(w4f, xc.x, acc[t]); \
                acc[t] = __fmaf_rn(w5, xc.y, acc[t]); \
                acc[t] = __fmaf_rn(w6, xc.z, acc[t]); \
                acc[t] = __fmaf_rn(w7, xc.w, acc[t]); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0u; t < (B); t++) { \
        float v = wave32_sum_f32(acc[t]); \
        if ((tid & 31u) == 0u) sm[t][tid >> 5] = v; \
    } \
    lds_barrier(); \
    if (tid < (B) && row < m) { \
        float tot = 0.0f; \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 8u; j++) tot += sm[tid][j]; \
        y[(u64)tid * m + row] = tot; \
    } \
}
DEFINE_QMV_BF16_WG(qmv1_bf16_wg, 1u)
DEFINE_QMV_BF16_WG(qmv2_bf16_wg, 2u)
DEFINE_QMV_BF16_WG(qmv3_bf16_wg, 3u)
DEFINE_QMV_BF16_WG(qmv4_bf16_wg, 4u)

#define DEFINE_QMV_NOMIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes, u32 batch \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    float acc[MAXB]; \
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d; \
            UNPACK(w32, rb, blk, q, d); \
            for (u32 t = 0; t < batch; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 s = sdot4_zero(q[0], xa.x); \
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
                acc[t] = __fmaf_rn(d * xsc[xb].x, (float)s, acc[t]); \
            } \
        } \
    } \
    for (u32 t = 0; t < batch; t++) { \
        float v = acc[t]; \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

#define DEFINE_QMV_MIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes, u32 batch \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    float acc[MAXB]; \
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d, mn; \
            UNPACK(w32, rb, blk, q, d, mn); \
            for (u32 t = 0; t < batch; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 s = sdot4_zero(q[0], xa.x); \
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
                f32x4 xs = xsc[xb]; \
                acc[t] = __fmaf_rn(d * xs.x, (float)s, acc[t]); \
                acc[t] = __fmaf_rn(-mn, xs.y + xs.z, acc[t]); \
            } \
        } \
    } \
    for (u32 t = 0; t < batch; t++) { \
        float v = acc[t]; \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

DEFINE_QMV_NOMIN(qmv_q4_0, dqi32_q4_0)
DEFINE_QMV_MIN(qmv_q4_1, dqi32_q4_1)
DEFINE_QMV_NOMIN(qmv_q5_0, dqi32_q5_0)
DEFINE_QMV_MIN(qmv_q5_1, dqi32_q5_1)
DEFINE_QMV_NOMIN(qmv_q8_0, dqi32_q8_0)
DEFINE_QMV_NOMIN(qmv_mxfp4, dqi32_mxfp4)
DEFINE_QMV_MIN(qmv_q4_k, dqi32_q4_k)
DEFINE_QMV_MIN(qmv_q5_k, dqi32_q5_k)

__device__ __forceinline__ u32 ptq1_unpack4(u32 w4, u32 p3) {
    u32 r = 0u;
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 qb = (w4 >> (i * 8u)) & 0xFFu;
        u32 q = (qb * p3) & 0xFFu;
        i32 xi = (i32)((q * 3u) >> 8) - 1;
        r |= ((u32)(xi & 0xFF)) << (i * 8u);
    }
    return r;
}

__device__ __forceinline__ u32 ptq1_trit_byte(u32 qb, u32 p3) {
    u32 q = (qb * p3) & 0xFFu;
    i32 xi = (i32)((q * 3u) >> 8) - 1;
    return (u32)(xi & 0xFF);
}

// PTQ1_0: 28 bytes / 128 elems (qs[24] + qh[2] + f16 d). 4 sub-blocks of 32 elems per block.
__device__ __forceinline__ void dqi32_ptq1_0(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 b = rb + (blk >> 2) * 28u;
    u32 sub = blk & 3u;
    d = f16at(w32, b + 26u);
    if (sub == 0u) {
        u32 w0 = bytes4(w32, b), w1 = bytes4(w32, b + 4u), w2 = bytes4(w32, b + 8u), w3 = bytes4(w32, b + 12u);
        q[0] = ptq1_unpack4(w0, 1u); q[1] = ptq1_unpack4(w1, 1u);
        q[2] = ptq1_unpack4(w2, 1u); q[3] = ptq1_unpack4(w3, 1u);
        q[4] = ptq1_unpack4(w0, 3u); q[5] = ptq1_unpack4(w1, 3u);
        q[6] = ptq1_unpack4(w2, 3u); q[7] = ptq1_unpack4(w3, 3u);
    } else if (sub == 1u) {
        u32 w0 = bytes4(w32, b), w1 = bytes4(w32, b + 4u), w2 = bytes4(w32, b + 8u), w3 = bytes4(w32, b + 12u);
        q[0] = ptq1_unpack4(w0, 9u);  q[1] = ptq1_unpack4(w1, 9u);
        q[2] = ptq1_unpack4(w2, 9u);  q[3] = ptq1_unpack4(w3, 9u);
        q[4] = ptq1_unpack4(w0, 27u); q[5] = ptq1_unpack4(w1, 27u);
        q[6] = ptq1_unpack4(w2, 27u); q[7] = ptq1_unpack4(w3, 27u);
    } else if (sub == 2u) {
        u32 w0 = bytes4(w32, b), w1 = bytes4(w32, b + 4u), w2 = bytes4(w32, b + 8u), w3 = bytes4(w32, b + 12u);
        u32 w4 = bytes4(w32, b + 16u), w5 = bytes4(w32, b + 20u);
        q[0] = ptq1_unpack4(w0, 81u); q[1] = ptq1_unpack4(w1, 81u);
        q[2] = ptq1_unpack4(w2, 81u); q[3] = ptq1_unpack4(w3, 81u);
        q[4] = ptq1_unpack4(w4, 1u);  q[5] = ptq1_unpack4(w5, 1u);
        q[6] = ptq1_unpack4(w4, 3u);  q[7] = ptq1_unpack4(w5, 3u);
    } else {
        u32 w4 = bytes4(w32, b + 16u), w5 = bytes4(w32, b + 20u), w6 = bytes4(w32, b + 24u);
        q[0] = ptq1_unpack4(w4, 9u);  q[1] = ptq1_unpack4(w5, 9u);
        q[2] = ptq1_unpack4(w4, 27u); q[3] = ptq1_unpack4(w5, 27u);
        q[4] = ptq1_unpack4(w4, 81u); q[5] = ptq1_unpack4(w5, 81u);
        u32 h0 = w6 & 0xFFu;
        u32 h1 = (w6 >> 8) & 0xFFu;
        q[6] = ptq1_trit_byte(h0, 1u) | (ptq1_trit_byte(h1, 1u) << 8)
             | (ptq1_trit_byte(h0, 3u) << 16) | (ptq1_trit_byte(h1, 3u) << 24);
        q[7] = ptq1_trit_byte(h0, 9u) | (ptq1_trit_byte(h1, 9u) << 8)
             | (ptq1_trit_byte(h0, 27u) << 16) | (ptq1_trit_byte(h1, 27u) << 24);
    }
}

DEFINE_QMV_NOMIN(qmv_ptq1_0, dqi32_ptq1_0)

// Specialized batch == 1 decode matvec (scalar acc, no MAXB=8 array/loop)
#define DEFINE_QMV1_NOMIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    float acc = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d; \
            UNPACK(w32, rb, blk, q, d); \
            u32x4 xa = xq4[blk * 2u]; \
            u32x4 xc = xq4[blk * 2u + 1u]; \
            i32 s = sdot4_zero(q[0], xa.x); \
            s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
            s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
            acc = __fmaf_rn(d * xsc[blk].x, (float)s, acc); \
        } \
    } \
    acc = wave32_sum_f32_shfl_order(acc); \
    if (tid == 0u && row < m) y[row] = acc; \
}

#define DEFINE_QMV1_MIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    float acc = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d, mn; \
            UNPACK(w32, rb, blk, q, d, mn); \
            u32x4 xa = xq4[blk * 2u]; \
            u32x4 xc = xq4[blk * 2u + 1u]; \
            i32 s = sdot4_zero(q[0], xa.x); \
            s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
            s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
            f32x4 xs = xsc[blk]; \
            acc = __fmaf_rn(d * xs.x, (float)s, acc); \
            acc = __fmaf_rn(-mn, xs.y + xs.z, acc); \
        } \
    } \
    acc = wave32_sum_f32_shfl_order(acc); \
    if (tid == 0u && row < m) y[row] = acc; \
}

DEFINE_QMV1_NOMIN(qmv1_q4_0, dqi32_q4_0)
DEFINE_QMV1_MIN(qmv1_q4_1, dqi32_q4_1)
DEFINE_QMV1_NOMIN(qmv1_q5_0, dqi32_q5_0)
DEFINE_QMV1_MIN(qmv1_q5_1, dqi32_q5_1)
DEFINE_QMV1_NOMIN(qmv1_q8_0, dqi32_q8_0)
DEFINE_QMV1_NOMIN(qmv1_mxfp4, dqi32_mxfp4)
DEFINE_QMV1_MIN(qmv1_q4_k, dqi32_q4_k)
DEFINE_QMV1_MIN(qmv1_q5_k, dqi32_q5_k)
DEFINE_QMV1_NOMIN(qmv1_ptq1_0, dqi32_ptq1_0)

extern "C" __global__ __launch_bounds__(128)
void qmv1_q6_k(
    const u32* __restrict__ w32,
    const u32x4* __restrict__ xq4,
    const f32x4* __restrict__ xsc,
    float* __restrict__ y,
    u32 k, u32 m, u32 row_bytes
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        #pragma unroll 4
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d0, d1;
            dqi32_q6_k(w32, rb, blk, q, d0, d1);
            u32x4 xa = xq4[blk * 2u];
            u32x4 xc = xq4[blk * 2u + 1u];
            i32 i0 = sdot4_zero(q[0], xa.x);
            i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
            i32 i1 = sdot4_zero(q[4], xc.x);
            i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
            float dx = xsc[blk].x;
            acc = __fmaf_rn(dx, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc);
        }
    }
    acc = wave32_sum_f32_shfl_order(acc);
    if (tid == 0u && row < m) y[row] = acc;
}

extern "C" __global__ __launch_bounds__(128)
void qmv_q6_k(
    const u32* __restrict__ w32,
    const u32x4* __restrict__ xq4,
    const f32x4* __restrict__ xsc,
    float* __restrict__ y,
    u32 k, u32 m, u32 row_bytes, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8];
            float d0, d1;
            dqi32_q6_k(w32, rb, blk, q, d0, d1);
            for (u32 t = 0; t < batch; t++) {
                u32 xb = t * kblocks + blk;
                u32x4 xa = xq4[xb * 2u];
                u32x4 xc = xq4[xb * 2u + 1u];
                i32 i0 = sdot4_zero(q[0], xa.x);
                i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
                i32 i1 = sdot4_zero(q[4], xc.x);
                i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
                float dx = xsc[xb].x;
                acc[t] = __fmaf_rn(dx, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc[t]);
            }
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmv_q2_k(
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d, m0, m1;
            dqi32_q2_k(w32, rb, blk, q, d, m0, m1);
            for (u32 t = 0; t < batch; t++) {
                u32 xb = t * kblocks + blk;
                u32x4 xa = xq4[xb * 2u], xc = xq4[xb * 2u + 1u];
                i32 s = sdot4_zero(q[0], xa.x);
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s);
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s);
                f32x4 xs = xsc[xb];
                acc[t] = __fmaf_rn(d * xs.x, (float)s, acc[t]);
                acc[t] = __fmaf_rn(-m0, xs.y, __fmaf_rn(-m1, xs.z, acc[t]));
            }
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmv1_q2_k(
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d, m0, m1;
            dqi32_q2_k(w32, rb, blk, q, d, m0, m1);
            u32x4 xa = xq4[blk * 2u], xc = xq4[blk * 2u + 1u];
            i32 s = sdot4_zero(q[0], xa.x);
            s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s);
            s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s);
            f32x4 xs = xsc[blk];
            acc = __fmaf_rn(d * xs.x, (float)s, acc);
            acc = __fmaf_rn(-m0, xs.y, __fmaf_rn(-m1, xs.z, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[row] = acc;
}

extern "C" __global__ __launch_bounds__(128)
void qmv_q3_k(
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d0, d1;
            dqi32_q3_k(w32, rb, blk, q, d0, d1);
            for (u32 t = 0; t < batch; t++) {
                u32 xb = t * kblocks + blk;
                u32x4 xa = xq4[xb * 2u], xc = xq4[xb * 2u + 1u];
                i32 i0 = sdot4_zero(q[0], xa.x);
                i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
                i32 i1 = sdot4_zero(q[4], xc.x);
                i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
                acc[t] = __fmaf_rn(xsc[xb].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc[t]);
            }
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmv1_q3_k(
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d0, d1;
            dqi32_q3_k(w32, rb, blk, q, d0, d1);
            u32x4 xa = xq4[blk * 2u], xc = xq4[blk * 2u + 1u];
            i32 i0 = sdot4_zero(q[0], xa.x);
            i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
            i32 i1 = sdot4_zero(q[4], xc.x);
            i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
            acc = __fmaf_rn(xsc[blk].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[row] = acc;
}

// Specialized batch == 2 / 3 decode matvec (MTP verify path, exact-B registers, no MAXB=8 array)
#define DEFINE_QMVB_NOMIN(NAME, UNPACK, B) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d; \
            UNPACK(w32, rb, blk, q, d); \
            _Pragma("unroll") \
            for (u32 t = 0; t < B; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 s = sdot4_zero(q[0], xa.x); \
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
                acc[t] = __fmaf_rn(d * xsc[xb].x, (float)s, acc[t]); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

#define DEFINE_QMVB_MIN(NAME, UNPACK, B) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d, mn; \
            UNPACK(w32, rb, blk, q, d, mn); \
            _Pragma("unroll") \
            for (u32 t = 0; t < B; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 s = sdot4_zero(q[0], xa.x); \
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
                f32x4 xs = xsc[xb]; \
                acc[t] = __fmaf_rn(d * xs.x, (float)s, acc[t]); \
                acc[t] = __fmaf_rn(-mn, xs.y + xs.z, acc[t]); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

#define DEFINE_QMVB_S16(NAME, UNPACK, B) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * blockDim.y + threadIdx.y; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d0, d1; \
            UNPACK(w32, rb, blk, q, d0, d1); \
            _Pragma("unroll") \
            for (u32 t = 0; t < B; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 i0 = sdot4_zero(q[0], xa.x); \
                i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0); \
                i32 i1 = sdot4_zero(q[4], xc.x); \
                i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1); \
                acc[t] = __fmaf_rn(xsc[xb].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc[t]); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

// Batch-2/3 matvec with GROUP-lane subwarps for k<=512 (8 lanes at k=256, 16 at k=512):
// the full-warp kernels leave the remaining lanes idle, while this packs 32/GROUP rows per
// warp. Block order and the GROUP-wide shuffle tree match the full-warp kernel (zero lanes
// in the 32-lane tree add +0.0f), so output is bitwise identical.
#define DEFINE_QMVB_S16_SUBWARP(NAME, UNPACK, B, GROUP) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 sub = tid / (GROUP); \
    u32 slane = tid % (GROUP); \
    u32 row = (blockIdx.x * 4u + threadIdx.y) * (32u / (GROUP)) + sub; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0u; t < B; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = slane; blk < kblocks; blk += (GROUP)) { \
            u32 q[8]; float d0, d1; \
            UNPACK(w32, rb, blk, q, d0, d1); \
            _Pragma("unroll") \
            for (u32 t = 0u; t < B; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 i0 = sdot4_zero(q[0], xa.x); \
                i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0); \
                i32 i1 = sdot4_zero(q[4], xc.x); \
                i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1); \
                acc[t] = __fmaf_rn(xsc[xb].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc[t]); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0u; t < B; t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = (GROUP) / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, (GROUP)); \
        if (slane == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}
#define DEFINE_QMVB_NOMIN_SUBWARP(NAME, UNPACK, B, GROUP) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 sub = tid / (GROUP); \
    u32 slane = tid % (GROUP); \
    u32 row = (blockIdx.x * 4u + threadIdx.y) * (32u / (GROUP)) + sub; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0u; t < B; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = slane; blk < kblocks; blk += (GROUP)) { \
            u32 q[8]; float d; \
            UNPACK(w32, rb, blk, q, d); \
            _Pragma("unroll") \
            for (u32 t = 0u; t < B; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 s = sdot4_zero(q[0], xa.x); \
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
                acc[t] = __fmaf_rn(d * xsc[xb].x, (float)s, acc[t]); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0u; t < B; t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = (GROUP) / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, (GROUP)); \
        if (slane == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}
#define DEFINE_QMVB_Q2K(NAME, B) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    float acc[B]; \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) acc[t] = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = tid; blk < kblocks; blk += 32u) { \
            u32 q[8]; float d, m0, m1; \
            dqi32_q2_k(w32, rb, blk, q, d, m0, m1); \
            _Pragma("unroll") \
            for (u32 t = 0; t < B; t++) { \
                u32 xb = t * kblocks + blk; \
                u32x4 xa = xq4[xb * 2u]; \
                u32x4 xc = xq4[xb * 2u + 1u]; \
                i32 s = sdot4_zero(q[0], xa.x); \
                s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
                s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
                f32x4 xs = xsc[xb]; \
                acc[t] = __fmaf_rn(d * xs.x, (float)s, acc[t]); \
                acc[t] = __fmaf_rn(-m0, xs.y, __fmaf_rn(-m1, xs.z, acc[t])); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (u32 t = 0; t < B; t++) { \
        float v = acc[t]; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32); \
        if (tid == 0u && row < m) y[(u64)t * m + row] = v; \
    } \
}

DEFINE_QMVB_NOMIN(qmv2_q4_0, dqi32_q4_0, 2u)
DEFINE_QMVB_NOMIN(qmv2_q8_0, dqi32_q8_0, 2u)
DEFINE_QMVB_NOMIN(qmv2_mxfp4, dqi32_mxfp4, 2u)
DEFINE_QMVB_MIN(qmv2_q4_k, dqi32_q4_k, 2u)
DEFINE_QMVB_MIN(qmv2_q5_k, dqi32_q5_k, 2u)
DEFINE_QMVB_S16(qmv2_q6_k, dqi32_q6_k, 2u)
DEFINE_QMVB_Q2K(qmv2_q2_k, 2u)
DEFINE_QMVB_S16(qmv2_q3_k, dqi32_q3_k, 2u)

DEFINE_QMVB_NOMIN(qmv3_q4_0, dqi32_q4_0, 3u)
DEFINE_QMVB_NOMIN(qmv3_q8_0, dqi32_q8_0, 3u)
DEFINE_QMVB_NOMIN(qmv3_mxfp4, dqi32_mxfp4, 3u)
DEFINE_QMVB_MIN(qmv3_q4_k, dqi32_q4_k, 3u)
DEFINE_QMVB_MIN(qmv3_q5_k, dqi32_q5_k, 3u)
DEFINE_QMVB_S16(qmv3_q6_k, dqi32_q6_k, 3u)
DEFINE_QMVB_S16_SUBWARP(qmv2_q6_k_sw8, dqi32_q6_k, 2u, 8u)
DEFINE_QMVB_S16_SUBWARP(qmv2_q6_k_sw16, dqi32_q6_k, 2u, 16u)
DEFINE_QMVB_S16_SUBWARP(qmv3_q6_k_sw8, dqi32_q6_k, 3u, 8u)
DEFINE_QMVB_S16_SUBWARP(qmv3_q6_k_sw16, dqi32_q6_k, 3u, 16u)
DEFINE_QMVB_NOMIN(qmv4_q8_0, dqi32_q8_0, 4u)
DEFINE_QMVB_MIN(qmv4_q5_k, dqi32_q5_k, 4u)
DEFINE_QMVB_S16(qmv4_q6_k, dqi32_q6_k, 4u)
DEFINE_QMVB_S16_SUBWARP(qmv4_q6_k_sw8, dqi32_q6_k, 4u, 8u)
DEFINE_QMVB_S16_SUBWARP(qmv4_q6_k_sw16, dqi32_q6_k, 4u, 16u)
DEFINE_QMVB_NOMIN(qmv5_q8_0, dqi32_q8_0, 5u)
DEFINE_QMVB_MIN(qmv5_q5_k, dqi32_q5_k, 5u)
DEFINE_QMVB_S16(qmv5_q6_k, dqi32_q6_k, 5u)
DEFINE_QMVB_S16_SUBWARP(qmv5_q6_k_sw8, dqi32_q6_k, 5u, 8u)
DEFINE_QMVB_S16_SUBWARP(qmv5_q6_k_sw16, dqi32_q6_k, 5u, 16u)
DEFINE_QMVB_Q2K(qmv3_q2_k, 3u)
DEFINE_QMVB_S16(qmv3_q3_k, dqi32_q3_k, 3u)

extern "C" __global__ __launch_bounds__(128)
void qmv_nvfp4(
    const u32* __restrict__ w32, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    float acc[MAXB];
    #pragma unroll
    for (u32 t = 0; t < MAXB; t++) acc[t] = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d0, d1;
            dqi32_nvfp4(w32, rb, blk, q, d0, d1);
            for (u32 t = 0; t < batch; t++) {
                u32 xb = t * kblocks + blk;
                u32x4 xa = xq4[xb * 2u], xc = xq4[xb * 2u + 1u];
                i32 i0 = sdot4_zero(q[0], xa.x);
                i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
                i32 i1 = sdot4_zero(q[4], xc.x);
                i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
                acc[t] = __fmaf_rn(xsc[xb].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc[t]);
            }
        }
    }
    for (u32 t = 0; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid == 0u && row < m) y[(u64)t * m + row] = v;
    }
}

DEFINE_QMVB_S16(qmv1_nvfp4, dqi32_nvfp4, 1u)
DEFINE_QMVB_S16(qmv2_nvfp4, dqi32_nvfp4, 2u)
DEFINE_QMVB_S16(qmv3_nvfp4, dqi32_nvfp4, 3u)
DEFINE_QMVB_MIN(qmv2_q4_1, dqi32_q4_1, 2u)
DEFINE_QMVB_NOMIN(qmv2_q5_0, dqi32_q5_0, 2u)
DEFINE_QMVB_MIN(qmv2_q5_1, dqi32_q5_1, 2u)
DEFINE_QMVB_MIN(qmv3_q4_1, dqi32_q4_1, 3u)
DEFINE_QMVB_NOMIN(qmv3_q5_0, dqi32_q5_0, 3u)
DEFINE_QMVB_MIN(qmv3_q5_1, dqi32_q5_1, 3u)
DEFINE_QMVB_NOMIN(qmv2_ptq1_0, dqi32_ptq1_0, 2u)
DEFINE_QMVB_NOMIN(qmv3_ptq1_0, dqi32_ptq1_0, 3u)

// ---------------------------------------------------------------------------
// 5. Prefill tiled int8-dot matmul: BM=64, BN=128, BK=32, TM=4, TN=8, 256 threads
// ---------------------------------------------------------------------------
#define BM 64u
#define BN 128u
#define TM 4u
#define TN 8u

__device__ __forceinline__ void dqi8_q4_0(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 5) * 18u;
    u32 p = k0 & 31u;
    d = f16at(w32, b);
    u32 o = b + 2u + (p & 15u);
    u32 sh = (p >> 4) * 4u;
    q0 = sub_bytes((bytes4(w32, o) >> sh) & 0x0F0F0F0Fu, 0x08080808u);
    q1 = sub_bytes((bytes4(w32, o + 4u) >> sh) & 0x0F0F0F0Fu, 0x08080808u);
}

__device__ __forceinline__ void dqi8_q8_0(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 5) * 34u;
    u32 o = b + 2u + (k0 & 31u);
    d = f16at(w32, b);
    q0 = bytes4(w32, o);
    q1 = bytes4(w32, o + 4u);
}

__device__ __forceinline__ void dqi8_mxfp4(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 bo = rb + (k0 >> 5) * 17u;
    d = e8m0_half_f32(((const u8*)w32)[bo]);
    u32 l = k0 & 31u;
    u32 sh = (l >> 4u) * 4u;
    u32 o = bo + 1u + (l & 15u);
    u32 v0 = bytes4(w32, o);
    u32 v1 = bytes4(w32, o + 4u);
    q0 = pack4_fp4_u8((v0 >> sh) & 0x0F0F0F0Fu);
    q1 = pack4_fp4_u8((v1 >> sh) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ void dqi8_q4_k(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    u32 b = rb + (k0 >> 8) * 144u;
    u32 j = (k0 >> 5) & 7u;
    u32 l = k0 & 31u;
    u32 dd = w32[b >> 2];
    float d0 = f16_bits_to_f32((u16)(dd & 0xFFFFu));
    float dm = f16_bits_to_f32((u16)(dd >> 16));
    u32 s0 = w32[(b >> 2) + 1u];
    u32 s1 = w32[(b >> 2) + 2u];
    u32 s2 = w32[(b >> 2) + 3u];
    u32 sc, m;
    if (j < 4u) {
        u32 sh = j * 8u;
        sc = (s0 >> sh) & 63u;
        m  = (s1 >> sh) & 63u;
    } else {
        u32 sh = (j - 4u) * 8u;
        u32 b2 = (s2 >> sh) & 0xFFu;
        sc = (b2 & 0xFu) | (((s0 >> (sh + 6u)) & 3u) << 4);
        m  = (b2 >> 4)   | (((s1 >> (sh + 6u)) & 3u) << 4);
    }
    d = d0 * (float)sc;
    mn = dm * (float)m;
    u32 sh = (j & 1u) * 4u;
    u32 qo = (b + 16u + (j >> 1) * 32u + l) >> 2;
    q0 = (w32[qo] >> sh) & 0x0F0F0F0Fu;
    q1 = (w32[qo + 1u] >> sh) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ void dqi8_q5_k(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    u32 b = rb + (k0 >> 8) * 176u;
    u32 j = (k0 >> 5) & 7u;
    u32 l = k0 & 31u;
    u32 dd = w32[b >> 2];
    float d0 = f16_bits_to_f32((u16)(dd & 0xFFFFu));
    float dm = f16_bits_to_f32((u16)(dd >> 16));
    u32 s0 = w32[(b >> 2) + 1u];
    u32 s1 = w32[(b >> 2) + 2u];
    u32 s2 = w32[(b >> 2) + 3u];
    u32 sc, m;
    if (j < 4u) {
        u32 sh = j * 8u;
        sc = (s0 >> sh) & 63u;
        m  = (s1 >> sh) & 63u;
    } else {
        u32 sh = (j - 4u) * 8u;
        u32 b2 = (s2 >> sh) & 0xFFu;
        sc = (b2 & 0xFu) | (((s0 >> (sh + 6u)) & 3u) << 4);
        m  = (b2 >> 4)   | (((s1 >> (sh + 6u)) & 3u) << 4);
    }
    d = d0 * (float)sc;
    mn = dm * (float)m;
    u32 sh = (j & 1u) * 4u;
    u32 qo = (b + 48u + (j >> 1) * 32u + l) >> 2;
    u32 ho = (b + 16u + l) >> 2;
    q0 = ((w32[qo] >> sh) & 0x0F0F0F0Fu) | (((w32[ho] >> j) & 0x01010101u) << 4);
    q1 = ((w32[qo + 1u] >> sh) & 0x0F0F0F0Fu) | (((w32[ho + 1u] >> j) & 0x01010101u) << 4);
}

__device__ __forceinline__ void dqi8_q6_k(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 8) * 210u;
    u32 n = k0 & 255u;
    u32 half_ = n >> 7;
    u32 g = (n >> 5) & 3u;
    u32 l = n & 31u;
    u32 qlo = b + half_ * 64u + (g & 1u) * 32u + l;
    u32 qho = b + 128u + half_ * 32u + l;
    u32 sl = (g >> 1) * 4u;
    u32 sh = g * 2u;
    u32 sc_off = b + 192u + half_ * 8u + (l >> 4) + 2u * g;
    u32 sc_byte = (w32[sc_off >> 2] >> ((sc_off & 3u) << 3)) & 0xFFu;
    d = f16at(w32, b + 208u) * (float)(i8)sc_byte;
    u32 lo0 = bytes4(w32, qlo), lo1 = bytes4(w32, qlo + 4u);
    u32 hi0 = bytes4(w32, qho), hi1 = bytes4(w32, qho + 4u);
    u32 u0 = ((lo0 >> sl) & 0x0F0F0F0Fu) | (((hi0 >> sh) & 0x03030303u) << 4);
    u32 u1 = ((lo1 >> sl) & 0x0F0F0F0Fu) | (((hi1 >> sh) & 0x03030303u) << 4);
    q0 = sub_bytes(u0, 0x20202020u);
    q1 = sub_bytes(u1, 0x20202020u);
}

__device__ __forceinline__ void dqi8_q2_k(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    u32 b = rb + (k0 >> 8) * 84u;
    u32 n = k0 & 255u;
    u32 half_ = n >> 7;
    u32 g = (n >> 5) & 3u;
    u32 l = n & 31u;
    u32 sc_off = b + half_ * 8u + 2u * g + (l >> 4);
    u32 sc = (w32[sc_off >> 2] >> ((sc_off & 3u) << 3)) & 0xFFu;
    u32 dd = w32[(b + 80u) >> 2];
    d = f16_bits_to_f32((u16)(dd & 0xFFFFu));
    mn = f16_bits_to_f32((u16)(dd >> 16)) * (float)(sc >> 4);
    u32 qo = (b + 16u + half_ * 32u + l) >> 2;
    q0 = ((w32[qo] >> (2u * g)) & 0x03030303u) * (sc & 0xFu);
    q1 = ((w32[qo + 1u] >> (2u * g)) & 0x03030303u) * (sc & 0xFu);
}

__device__ __forceinline__ void dqi8_q3_k(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 8) * 110u;
    u32 n = k0 & 255u;
    u32 half_ = n >> 7;
    u32 g = (n >> 5) & 3u;
    u32 l = n & 31u;
    u32 is = half_ * 8u + 2u * g + (l >> 4);
    u32 s01 = bytes4(w32, b + 96u + 4u * (g >> 1));
    u32 s2w = bytes4(w32, b + 104u);
    u32 lo4 = (s01 >> (8u * (is & 3u) + 4u * half_)) & 0xFu;
    u32 hi2 = (s2w >> (8u * (is & 3u) + 2u * (is >> 2))) & 3u;
    d = f16at(w32, b + 108u) * (float)((i32)(lo4 | (hi2 << 4)) - 32);
    u32 qo = b + 32u + half_ * 32u + l;
    u32 hs = half_ * 4u + g;
    u32 lo0 = (bytes4(w32, qo) >> (2u * g)) & 0x03030303u;
    u32 lo1 = (bytes4(w32, qo + 4u) >> (2u * g)) & 0x03030303u;
    u32 hm0 = (bytes4(w32, b + l) >> hs) & 0x01010101u;
    u32 hm1 = (bytes4(w32, b + l + 4u) >> hs) & 0x01010101u;
    q0 = sub_bytes(lo0 | (hm0 << 2), 0x04040404u);
    q1 = sub_bytes(lo1 | (hm1 << 2), 0x04040404u);
}

#define DEFINE_QMM_NOMIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch, u32 kbchunk, u32 split_stride \
) { \
    __shared__ u32x4 ws[8u * (BM / 4u)]; \
    __shared__ u32x4 xs[8u * (BN / 4u)]; \
    __shared__ float wsd[BM]; \
    __shared__ float xsd[BN]; \
    u32 lid = threadIdx.x; u32 row0 = blockIdx.x * BM; u32 tok0 = blockIdx.y * BN; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 1; u32 x_part = lid & 1u; \
    u32 col = min(tok0 + x_col, batch - 1u); \
    u32 kblocks = k >> 5; u32 xblk0 = col * kblocks; \
    u32 kb_beg = blockIdx.z * kbchunk; \
    u32 kb_end = min(kblocks, kb_beg + kbchunk); \
    if (kb_beg >= kb_end) return; \
    float* ybase = y + (u64)blockIdx.z * split_stride; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    float acc[TN][TM]; \
    for (u32 j = 0; j < TN; j++) for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f; \
    u32 pq0, pq1; float pd; u32 pxv[4]; float pxs; \
    UNPACK(w32, rb, (kb_beg << 5) + ld_part * 8u, pq0, pq1, pd); \
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb_beg) * 8u + x_part * 4u + c]; \
    pxs = xsc[xblk0 + kb_beg].x; \
    for (u32 kb = kb_beg; kb < kb_end; kb++) { \
        u32 kw = ld_part * 2u; \
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0; \
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1; \
        if (ld_part == 0u) wsd[ld_row] = pd; \
        for (u32 c = 0; c < 4u; c++) \
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c]; \
        if (x_part == 0u) xsd[x_col] = pxs; \
        lds_barrier(); \
        if (kb + 1u < kb_end) { \
            UNPACK(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd); \
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c]; \
            pxs = xsc[xblk0 + kb + 1u].x; \
        } \
        i32 ia[TN][TM]; \
        const u32x4* wp = &ws[tx]; const u32x4* xp = &xs[ty * 2u]; \
        for (u32 kk = 0; kk < 8u; kk++) { \
            u32x4 wv = wp[kk * (BM / 4u)]; \
            u32x4 xv0 = xp[kk * (BN / 4u)]; u32x4 xv1 = xp[kk * (BN / 4u) + 1u]; \
            u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w }; \
            for (u32 j = 0; j < TN; j++) { \
                if (kk == 0u) { \
                    ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]); \
                    ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]); \
                } else { \
                    ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]); \
                    ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]); \
                } \
            } \
        } \
        float wd[4]; for (u32 i = 0; i < 4u; i++) wd[i] = wsd[tx * 4u + i]; \
        for (u32 j = 0; j < TN; j++) { \
            float dx = xsd[ty * TN + j]; \
            for (u32 i = 0; i < 4u; i++) acc[j][i] = __fmaf_rn(wd[i] * dx, (float)ia[j][i], acc[j][i]); \
        } \
        lds_barrier(); \
    } \
    for (u32 j = 0; j < TN; j++) { \
        u32 c = tok0 + ty * TN + j; \
        if (c < batch) for (u32 i = 0; i < TM; i++) { \
            u32 r = row0 + tx * 4u + i; \
            if (r < m) ybase[(u64)c * m + r] = acc[j][i]; \
        } \
    } \
}

#define DEFINE_QMM_MIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch, u32 kbchunk, u32 split_stride \
) { \
    __shared__ u32x4 ws[8u * (BM / 4u)]; \
    __shared__ u32x4 xs[8u * (BN / 4u)]; \
    __shared__ float wsd[BM]; __shared__ float wsm[BM]; \
    __shared__ float xsd[BN]; __shared__ float xsm[BN]; \
    u32 lid = threadIdx.x; u32 row0 = blockIdx.x * BM; u32 tok0 = blockIdx.y * BN; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 1; u32 x_part = lid & 1u; \
    u32 col = min(tok0 + x_col, batch - 1u); \
    u32 kblocks = k >> 5; u32 xblk0 = col * kblocks; \
    u32 kb_beg = blockIdx.z * kbchunk; \
    u32 kb_end = min(kblocks, kb_beg + kbchunk); \
    if (kb_beg >= kb_end) return; \
    float* ybase = y + (u64)blockIdx.z * split_stride; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    float acc[TN][TM]; \
    for (u32 j = 0; j < TN; j++) for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f; \
    u32 pq0, pq1; float pd, pm; u32 pxv[4]; f32x4 pxs; \
    UNPACK(w32, rb, (kb_beg << 5) + ld_part * 8u, pq0, pq1, pd, pm); \
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb_beg) * 8u + x_part * 4u + c]; \
    pxs = xsc[xblk0 + kb_beg]; \
    for (u32 kb = kb_beg; kb < kb_end; kb++) { \
        u32 kw = ld_part * 2u; \
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0; \
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1; \
        if (ld_part == 0u) { wsd[ld_row] = pd; wsm[ld_row] = pm; } \
        for (u32 c = 0; c < 4u; c++) \
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c]; \
        if (x_part == 0u) { xsd[x_col] = pxs.x; xsm[x_col] = -(pxs.y + pxs.z); } \
        lds_barrier(); \
        if (kb + 1u < kb_end) { \
            UNPACK(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd, pm); \
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c]; \
            pxs = xsc[xblk0 + kb + 1u]; \
        } \
        i32 ia[TN][TM]; \
        const u32x4* wp = &ws[tx]; const u32x4* xp = &xs[ty * 2u]; \
        for (u32 kk = 0; kk < 8u; kk++) { \
            u32x4 wv = wp[kk * (BM / 4u)]; \
            u32x4 xv0 = xp[kk * (BN / 4u)]; u32x4 xv1 = xp[kk * (BN / 4u) + 1u]; \
            u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w }; \
            for (u32 j = 0; j < TN; j++) { \
                if (kk == 0u) { \
                    ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]); \
                    ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]); \
                } else { \
                    ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]); \
                    ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]); \
                } \
            } \
        } \
        float wd[4], wm[4]; \
        for (u32 i = 0; i < 4u; i++) { wd[i] = wsd[tx * 4u + i]; wm[i] = wsm[tx * 4u + i]; } \
        for (u32 j = 0; j < TN; j++) { \
            float dx = xsd[ty * TN + j]; float sx = xsm[ty * TN + j]; \
            for (u32 i = 0; i < 4u; i++) { \
                acc[j][i] = __fmaf_rn(wd[i] * dx, (float)ia[j][i], acc[j][i]); \
                acc[j][i] = __fmaf_rn(wm[i], sx, acc[j][i]); \
            } \
        } \
        lds_barrier(); \
    } \
    for (u32 j = 0; j < TN; j++) { \
        u32 c = tok0 + ty * TN + j; \
        if (c < batch) for (u32 i = 0; i < TM; i++) { \
            u32 r = row0 + tx * 4u + i; \
            if (r < m) ybase[(u64)c * m + r] = acc[j][i]; \
        } \
    } \
}

__device__ __forceinline__ void dqi8_q4_1(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    u32 b = rb + (k0 >> 5) * 20u;
    u32 p = k0 & 31u;
    d = f16at(w32, b);
    mn = -f16at(w32, b + 2u);
    u32 o = b + 4u + (p & 15u);
    u32 sh = (p >> 4) * 4u;
    q0 = (bytes4(w32, o) >> sh) & 0x0F0F0F0Fu;
    q1 = (bytes4(w32, o + 4u) >> sh) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ void dqi8_q5_0(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 5) * 22u;
    u32 p = k0 & 31u;
    d = f16at(w32, b);
    u32 qh = bytes4(w32, b + 2u);
    u32 o = b + 6u + (p & 15u);
    u32 sh = (p >> 4) * 4u;
    q0 = sub_bytes(((bytes4(w32, o) >> sh) & 0x0F0F0F0Fu) | qh4_bits(qh, p), 0x10101010u);
    q1 = sub_bytes(((bytes4(w32, o + 4u) >> sh) & 0x0F0F0F0Fu) | qh4_bits(qh, p + 4u), 0x10101010u);
}

__device__ __forceinline__ void dqi8_q5_1(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    u32 b = rb + (k0 >> 5) * 24u;
    u32 p = k0 & 31u;
    d = f16at(w32, b);
    mn = -f16at(w32, b + 2u);
    u32 qh = bytes4(w32, b + 4u);
    u32 o = b + 8u + (p & 15u);
    u32 sh = (p >> 4) * 4u;
    q0 = ((bytes4(w32, o) >> sh) & 0x0F0F0F0Fu) | qh4_bits(qh, p);
    q1 = ((bytes4(w32, o + 4u) >> sh) & 0x0F0F0F0Fu) | qh4_bits(qh, p + 4u);
}

DEFINE_QMM_NOMIN(qmm_q4_0, dqi8_q4_0)
DEFINE_QMM_MIN(qmm_q4_1, dqi8_q4_1)
DEFINE_QMM_NOMIN(qmm_q5_0, dqi8_q5_0)
DEFINE_QMM_MIN(qmm_q5_1, dqi8_q5_1)
DEFINE_QMM_NOMIN(qmm_q8_0, dqi8_q8_0)
DEFINE_QMM_NOMIN(qmm_mxfp4, dqi8_mxfp4)
DEFINE_QMM_MIN(qmm_q4_k, dqi8_q4_k)
DEFINE_QMM_MIN(qmm_q5_k, dqi8_q5_k)

__device__ __forceinline__ void dqi8_ptq1_0(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    static const u32 POW3[5] = {1u, 3u, 9u, 27u, 81u};
    u32 b = rb + (k0 >> 7) * 28u;
    u32 l = k0 & 127u;
    d = f16at(w32, b + 26u);
    if (l < 80u) {
        u32 p3 = POW3[l >> 4];
        u32 m = l & 8u;
        q0 = ptq1_unpack4(bytes4(w32, b + m), p3);
        q1 = ptq1_unpack4(bytes4(w32, b + m + 4u), p3);
    } else if (l < 120u) {
        u32 p3 = POW3[(l - 80u) >> 3];
        q0 = ptq1_unpack4(bytes4(w32, b + 16u), p3);
        q1 = ptq1_unpack4(bytes4(w32, b + 20u), p3);
    } else {
        u32 w6 = bytes4(w32, b + 24u);
        u32 h0 = w6 & 0xFFu;
        u32 h1 = (w6 >> 8) & 0xFFu;
        q0 = ptq1_trit_byte(h0, 1u) | (ptq1_trit_byte(h1, 1u) << 8)
           | (ptq1_trit_byte(h0, 3u) << 16) | (ptq1_trit_byte(h1, 3u) << 24);
        q1 = ptq1_trit_byte(h0, 9u) | (ptq1_trit_byte(h1, 9u) << 8)
           | (ptq1_trit_byte(h0, 27u) << 16) | (ptq1_trit_byte(h1, 27u) << 24);
    }
}

DEFINE_QMM_NOMIN(qmm_ptq1_0, dqi8_ptq1_0)

// Q6_K has a per-16 scale (two halves per 32-block).
extern "C" __global__ __launch_bounds__(256, 2)
void qmm_q6_k(
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch, u32 kbchunk, u32 split_stride
) {
    __shared__ u32x4 ws[8u * (BM / 4u)];
    __shared__ u32x4 xs[8u * (BN / 4u)];
    __shared__ float wsd[2u * BM];
    __shared__ float xsd[BN];

    u32 lid = threadIdx.x;
    u32 row0 = blockIdx.x * BM;
    u32 tok0 = blockIdx.y * BN;
    u32 ld_row = lid >> 2;
    u32 ld_part = lid & 3u;
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes;
    u32 x_col = lid >> 1;
    u32 x_part = lid & 1u;
    u32 col = min(tok0 + x_col, batch - 1u);
    u32 kblocks = k >> 5;
    u32 xblk0 = col * kblocks;
    u32 kb_beg = blockIdx.z * kbchunk;
    u32 kb_end = min(kblocks, kb_beg + kbchunk);
    if (kb_beg >= kb_end) return;
    float* ybase = y + (u64)blockIdx.z * split_stride;
    u32 tx = lid & 15u;
    u32 ty = lid >> 4;
    float acc[TN][TM];
    #pragma unroll
    for (u32 j = 0; j < TN; j++)
        #pragma unroll
        for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f;

    u32 pq0, pq1; float pd; u32 pxv[4]; float pxs;
    dqi8_q6_k(w32, rb, (kb_beg << 5) + ld_part * 8u, pq0, pq1, pd);
    #pragma unroll
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb_beg) * 8u + x_part * 4u + c];
    pxs = xsc[xblk0 + kb_beg].x;

    for (u32 kb = kb_beg; kb < kb_end; kb++) {
        u32 kw = ld_part * 2u;
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0;
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1;
        if ((ld_part & 1u) == 0u) wsd[(ld_part >> 1) * BM + ld_row] = pd;
        #pragma unroll
        for (u32 c = 0; c < 4u; c++)
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c];
        if (x_part == 0u) xsd[x_col] = pxs;
        lds_barrier();

        if (kb + 1u < kb_end) {
            dqi8_q6_k(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd);
            #pragma unroll
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c];
            pxs = xsc[xblk0 + kb + 1u].x;
        }

        const u32x4* wp = &ws[tx];
        const u32x4* xp = &xs[ty * 2u];
        #pragma unroll
        for (u32 half_ = 0; half_ < 2u; half_++) {
            i32 ia[TN][TM];
            #pragma unroll
            for (u32 k2 = 0; k2 < 4u; k2++) {
                u32 kk = half_ * 4u + k2;
                u32x4 wv = wp[kk * (BM / 4u)];
                u32x4 xv0 = xp[kk * (BN / 4u)];
                u32x4 xv1 = xp[kk * (BN / 4u) + 1u];
                u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
                #pragma unroll
                for (u32 j = 0; j < TN; j++) {
                    if (k2 == 0u) {
                        ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]);
                        ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]);
                    } else {
                        ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]);
                        ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]);
                    }
                }
            }
            float wd[4];
            #pragma unroll
            for (u32 i = 0; i < 4u; i++) wd[i] = wsd[half_ * BM + tx * 4u + i];
            #pragma unroll
            for (u32 j = 0; j < TN; j++) {
                float dx = xsd[ty * TN + j];
                #pragma unroll
                for (u32 i = 0; i < 4u; i++) acc[j][i] = __fmaf_rn(wd[i] * dx, (float)ia[j][i], acc[j][i]);
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 j = 0; j < TN; j++) {
        u32 c = tok0 + ty * TN + j;
        if (c < batch)
            #pragma unroll
            for (u32 i = 0; i < TM; i++) {
                u32 r = row0 + tx * 4u + i;
                if (r < m) ybase[(u64)c * m + r] = acc[j][i];
            }
    }
}

extern "C" __global__ __launch_bounds__(256)
void sum_splits_f32(
    const float* __restrict__ partials,
    float* __restrict__ out,
    u32 n,
    u32 n_splits
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float s = partials[i];
    for (u32 sp = 1u; sp < n_splits; sp++) s += partials[(u64)sp * n + i];
    out[i] = s;
}

// Q2_K: one weight scale per 32 (sub-scales folded into int8 weights), two mins per 32 (per 16).
extern "C" __global__ __launch_bounds__(256, 2)
void qmm_q2_k(
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch, u32 kbchunk, u32 split_stride
) {
    __shared__ u32x4 ws[8u * (BM / 4u)];
    __shared__ u32x4 xs[8u * (BN / 4u)];
    __shared__ float wsd[BM];
    __shared__ float wsm[2u * BM];
    __shared__ float xsd[BN];
    __shared__ float xsm[2u * BN];
    u32 lid = threadIdx.x; u32 row0 = blockIdx.x * BM; u32 tok0 = blockIdx.y * BN;
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u;
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes;
    u32 x_col = lid >> 1; u32 x_part = lid & 1u;
    u32 col = min(tok0 + x_col, batch - 1u);
    u32 kblocks = k >> 5; u32 xblk0 = col * kblocks;
    u32 kb_beg = blockIdx.z * kbchunk;
    u32 kb_end = min(kblocks, kb_beg + kbchunk);
    if (kb_beg >= kb_end) return;
    float* ybase = y + (u64)blockIdx.z * split_stride;
    u32 tx = lid & 15u; u32 ty = lid >> 4;
    float acc[TN][TM];
    #pragma unroll
    for (u32 j = 0; j < TN; j++) for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f;
    u32 pq0, pq1; float pd, pm; u32 pxv[4]; f32x4 pxs;
    dqi8_q2_k(w32, rb, (kb_beg << 5) + ld_part * 8u, pq0, pq1, pd, pm);
    #pragma unroll
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb_beg) * 8u + x_part * 4u + c];
    pxs = xsc[xblk0 + kb_beg];
    for (u32 kb = kb_beg; kb < kb_end; kb++) {
        u32 kw = ld_part * 2u;
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0;
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1;
        if (ld_part == 0u) wsd[ld_row] = pd;
        if ((ld_part & 1u) == 0u) wsm[(ld_part >> 1) * BM + ld_row] = pm;
        #pragma unroll
        for (u32 c = 0; c < 4u; c++)
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c];
        if (x_part == 0u) { xsd[x_col] = pxs.x; xsm[x_col] = -pxs.y; xsm[BN + x_col] = -pxs.z; }
        lds_barrier();
        if (kb + 1u < kb_end) {
            dqi8_q2_k(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd, pm);
            #pragma unroll
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c];
            pxs = xsc[xblk0 + kb + 1u];
        }
        i32 ia[TN][TM];
        const u32x4* wp = &ws[tx]; const u32x4* xp = &xs[ty * 2u];
        #pragma unroll
        for (u32 kk = 0; kk < 8u; kk++) {
            u32x4 wv = wp[kk * (BM / 4u)];
            u32x4 xv0 = xp[kk * (BN / 4u)], xv1 = xp[kk * (BN / 4u) + 1u];
            u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
            #pragma unroll
            for (u32 j = 0; j < TN; j++) {
                if (kk == 0u) {
                    ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]);
                    ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]);
                } else {
                    ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]);
                    ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]);
                }
            }
        }
        float wd[4], wm0[4], wm1[4];
        #pragma unroll
        for (u32 i = 0; i < 4u; i++) {
            wd[i] = wsd[tx * 4u + i];
            wm0[i] = wsm[tx * 4u + i];
            wm1[i] = wsm[BM + tx * 4u + i];
        }
        #pragma unroll
        for (u32 j = 0; j < TN; j++) {
            float dx = xsd[ty * TN + j];
            float sx0 = xsm[ty * TN + j], sx1 = xsm[BN + ty * TN + j];
            #pragma unroll
            for (u32 i = 0; i < 4u; i++) {
                acc[j][i] = __fmaf_rn(wd[i] * dx, (float)ia[j][i], acc[j][i]);
                acc[j][i] = __fmaf_rn(wm0[i], sx0, __fmaf_rn(wm1[i], sx1, acc[j][i]));
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 j = 0; j < TN; j++) {
        u32 c = tok0 + ty * TN + j;
        if (c < batch) for (u32 i = 0; i < TM; i++) {
            u32 r = row0 + tx * 4u + i;
            if (r < m) ybase[(u64)c * m + r] = acc[j][i];
        }
    }
}

// Q3_K: per-16 scale (two halves per 32-block, no min).
extern "C" __global__ __launch_bounds__(256, 2)
void qmm_q3_k(
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch, u32 kbchunk, u32 split_stride
) {
    __shared__ u32x4 ws[8u * (BM / 4u)];
    __shared__ u32x4 xs[8u * (BN / 4u)];
    __shared__ float wsd[2u * BM];
    __shared__ float xsd[BN];
    u32 lid = threadIdx.x; u32 row0 = blockIdx.x * BM; u32 tok0 = blockIdx.y * BN;
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u;
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes;
    u32 x_col = lid >> 1; u32 x_part = lid & 1u;
    u32 col = min(tok0 + x_col, batch - 1u);
    u32 kblocks = k >> 5; u32 xblk0 = col * kblocks;
    u32 kb_beg = blockIdx.z * kbchunk;
    u32 kb_end = min(kblocks, kb_beg + kbchunk);
    if (kb_beg >= kb_end) return;
    float* ybase = y + (u64)blockIdx.z * split_stride;
    u32 tx = lid & 15u; u32 ty = lid >> 4;
    float acc[TN][TM];
    #pragma unroll
    for (u32 j = 0; j < TN; j++) for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f;
    u32 pq0, pq1; float pd; u32 pxv[4]; float pxs;
    dqi8_q3_k(w32, rb, (kb_beg << 5) + ld_part * 8u, pq0, pq1, pd);
    #pragma unroll
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb_beg) * 8u + x_part * 4u + c];
    pxs = xsc[xblk0 + kb_beg].x;
    for (u32 kb = kb_beg; kb < kb_end; kb++) {
        u32 kw = ld_part * 2u;
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0;
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1;
        if ((ld_part & 1u) == 0u) wsd[(ld_part >> 1) * BM + ld_row] = pd;
        #pragma unroll
        for (u32 c = 0; c < 4u; c++)
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c];
        if (x_part == 0u) xsd[x_col] = pxs;
        lds_barrier();
        if (kb + 1u < kb_end) {
            dqi8_q3_k(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd);
            #pragma unroll
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c];
            pxs = xsc[xblk0 + kb + 1u].x;
        }
        const u32x4* wp = &ws[tx]; const u32x4* xp = &xs[ty * 2u];
        #pragma unroll
        for (u32 half_ = 0; half_ < 2u; half_++) {
            i32 ia[TN][TM];
            #pragma unroll
            for (u32 k2 = 0; k2 < 4u; k2++) {
                u32 kk = half_ * 4u + k2;
                u32x4 wv = wp[kk * (BM / 4u)];
                u32x4 xv0 = xp[kk * (BN / 4u)], xv1 = xp[kk * (BN / 4u) + 1u];
                u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
                #pragma unroll
                for (u32 j = 0; j < TN; j++) {
                    if (k2 == 0u) {
                        ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]);
                        ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]);
                    } else {
                        ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]);
                        ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]);
                    }
                }
            }
            float wd[4];
            #pragma unroll
            for (u32 i = 0; i < 4u; i++) wd[i] = wsd[half_ * BM + tx * 4u + i];
            #pragma unroll
            for (u32 j = 0; j < TN; j++) {
                float dx = xsd[ty * TN + j];
                #pragma unroll
                for (u32 i = 0; i < 4u; i++) acc[j][i] = __fmaf_rn(wd[i] * dx, (float)ia[j][i], acc[j][i]);
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 j = 0; j < TN; j++) {
        u32 c = tok0 + ty * TN + j;
        if (c < batch) for (u32 i = 0; i < TM; i++) {
            u32 r = row0 + tx * 4u + i;
            if (r < m) ybase[(u64)c * m + r] = acc[j][i];
        }
    }
}

__device__ __forceinline__ void dqi8_nvfp4(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 6) * 36u;
    u32 bw = b >> 2;
    u32 sub = (k0 >> 4) & 3u;
    u32 hi = (k0 >> 3) & 1u;
    u32 scales = w32[bw];
    d = ue4m3_to_fp32((u8)((scales >> (sub * 8u)) & 0xFFu));
    u32 v0 = w32[bw + 1u + sub * 2u];
    u32 v1 = w32[bw + 2u + sub * 2u];
    u32 sh = hi * 4u;
    q0 = pack4_fp4((v0 >> sh) & 0x0F0F0F0Fu);
    q1 = pack4_fp4((v1 >> sh) & 0x0F0F0F0Fu);
}

extern "C" __global__ __launch_bounds__(256, 2)
void qmm_nvfp4(
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch, u32 kbchunk, u32 split_stride
) {
    __shared__ u32x4 ws[8u * (BM / 4u)];
    __shared__ u32x4 xs[8u * (BN / 4u)];
    __shared__ float wsd[2u * BM];
    __shared__ float xsd[BN];
    u32 lid = threadIdx.x; u32 row0 = blockIdx.x * BM; u32 tok0 = blockIdx.y * BN;
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u;
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes;
    u32 x_col = lid >> 1; u32 x_part = lid & 1u;
    u32 col = min(tok0 + x_col, batch - 1u);
    u32 kblocks = k >> 5; u32 xblk0 = col * kblocks;
    u32 kb_beg = blockIdx.z * kbchunk;
    u32 kb_end = min(kblocks, kb_beg + kbchunk);
    if (kb_beg >= kb_end) return;
    float* ybase = y + (u64)blockIdx.z * split_stride;
    u32 tx = lid & 15u; u32 ty = lid >> 4;
    float acc[TN][TM];
    #pragma unroll
    for (u32 j = 0; j < TN; j++) for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f;
    u32 pq0, pq1; float pd; u32 pxv[4]; float pxs;
    dqi8_nvfp4(w32, rb, (kb_beg << 5) + ld_part * 8u, pq0, pq1, pd);
    #pragma unroll
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb_beg) * 8u + x_part * 4u + c];
    pxs = xsc[xblk0 + kb_beg].x;
    for (u32 kb = kb_beg; kb < kb_end; kb++) {
        u32 kw = ld_part * 2u;
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0;
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1;
        if ((ld_part & 1u) == 0u) wsd[(ld_part >> 1) * BM + ld_row] = pd;
        #pragma unroll
        for (u32 c = 0; c < 4u; c++)
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c];
        if (x_part == 0u) xsd[x_col] = pxs;
        lds_barrier();
        if (kb + 1u < kb_end) {
            dqi8_nvfp4(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd);
            #pragma unroll
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c];
            pxs = xsc[xblk0 + kb + 1u].x;
        }
        const u32x4* wp = &ws[tx]; const u32x4* xp = &xs[ty * 2u];
        #pragma unroll
        for (u32 half_ = 0; half_ < 2u; half_++) {
            i32 ia[TN][TM];
            #pragma unroll
            for (u32 k2 = 0; k2 < 4u; k2++) {
                u32 kk = half_ * 4u + k2;
                u32x4 wv = wp[kk * (BM / 4u)];
                u32x4 xv0 = xp[kk * (BN / 4u)], xv1 = xp[kk * (BN / 4u) + 1u];
                u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
                #pragma unroll
                for (u32 j = 0; j < TN; j++) {
                    if (k2 == 0u) {
                        ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]);
                        ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]);
                    } else {
                        ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]);
                        ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]);
                    }
                }
            }
            float wd[4];
            #pragma unroll
            for (u32 i = 0; i < 4u; i++) wd[i] = wsd[half_ * BM + tx * 4u + i];
            #pragma unroll
            for (u32 j = 0; j < TN; j++) {
                float dx = xsd[ty * TN + j];
                #pragma unroll
                for (u32 i = 0; i < 4u; i++) acc[j][i] = __fmaf_rn(wd[i] * dx, (float)ia[j][i], acc[j][i]);
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 j = 0; j < TN; j++) {
        u32 c = tok0 + ty * TN + j;
        if (c < batch) for (u32 i = 0; i < TM; i++) {
            u32 r = row0 + tx * 4u + i;
            if (r < m) ybase[(u64)c * m + r] = acc[j][i];
        }
    }
}

// Opt-in GROUP256 Q4_K prefill (64x128, TM=4, TN=8): rescales acc once per 256 elements.
extern "C" __global__ __launch_bounds__(256, 2)
void qmm_q4_k_g256(
    const u32* __restrict__ w32, const u32* __restrict__ xq, const f32x4* __restrict__ xsc,
    float* __restrict__ y, u32 k, u32 m, u32 row_bytes, u32 batch
) {
    __shared__ u32x4 ws[8u * (BM / 4u)];
    __shared__ u32x4 xs[8u * (BN / 4u)];
    __shared__ float wsd[BM]; __shared__ float wsm[BM];
    __shared__ float xdx[BN]; __shared__ float xsm[BN];
    u32 lid = threadIdx.x; u32 row0 = blockIdx.x * BM; u32 tok0 = blockIdx.y * BN;
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u;
    u32 rb = min(row0 + ld_row, m - 1u) * row_bytes;
    u32 x_col = lid >> 1; u32 x_part = lid & 1u;
    u32 col = min(tok0 + x_col, batch - 1u);
    u32 kblocks = k >> 5; u32 xblk0 = col * kblocks;
    u32 tx = lid & 15u; u32 ty = lid >> 4;
    float acc[TN][TM]; float cur[TN];
    #pragma unroll
    for (u32 j = 0; j < TN; j++) {
        cur[j] = 1.0f;
        #pragma unroll
        for (u32 i = 0; i < TM; i++) acc[j][i] = 0.0f;
    }
    u32 pq0, pq1; float pd, pm; u32 pxv[4]; f32x4 pxs;
    dqi8_q4_k(w32, rb, ld_part * 8u, pq0, pq1, pd, pm);
    #pragma unroll
    for (u32 c = 0; c < 4u; c++) pxv[c] = xq[xblk0 * 8u + x_part * 4u + c];
    pxs = xsc[xblk0];
    for (u32 kb = 0; kb < kblocks; kb++) {
        u32 kw = ld_part * 2u;
        ((u32*)&ws[kw * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq0;
        ((u32*)&ws[(kw + 1u) * (BM / 4u) + (ld_row >> 2)])[ld_row & 3u] = pq1;
        if (ld_part == 0u) { wsd[ld_row] = pd; wsm[ld_row] = pm; }
        #pragma unroll
        for (u32 c = 0; c < 4u; c++)
            ((u32*)&xs[(x_part * 4u + c) * (BN / 4u) + (x_col >> 2)])[x_col & 3u] = pxv[c];
        if (x_part == 0u) {
            if ((kb & 7u) == 0u) xdx[x_col] = pxs.x;
            xsm[x_col] = -(float)__float_as_int(pxs.y);
        }
        lds_barrier();
        if ((kb & 7u) == 0u) {
            #pragma unroll
            for (u32 j = 0; j < TN; j++) {
                float ndx = xdx[ty * TN + j];
                if (ndx > 0.0f) {
                    float ratio = cur[j] / ndx;
                    #pragma unroll
                    for (u32 i = 0; i < TM; i++) acc[j][i] *= ratio;
                    cur[j] = ndx;
                }
            }
        }
        if (kb + 1u < kblocks) {
            dqi8_q4_k(w32, rb, ((kb + 1u) << 5) + ld_part * 8u, pq0, pq1, pd, pm);
            #pragma unroll
            for (u32 c = 0; c < 4u; c++) pxv[c] = xq[(xblk0 + kb + 1u) * 8u + x_part * 4u + c];
            pxs = xsc[xblk0 + kb + 1u];
        }
        i32 ia[TN][TM];
        const u32x4* wp = &ws[tx]; const u32x4* xp = &xs[ty * 2u];
        #pragma unroll
        for (u32 kk = 0; kk < 8u; kk++) {
            u32x4 wv = wp[kk * (BM / 4u)];
            u32x4 xv0 = xp[kk * (BN / 4u)]; u32x4 xv1 = xp[kk * (BN / 4u) + 1u];
            u32 xv[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
            #pragma unroll
            for (u32 j = 0; j < TN; j++) {
                if (kk == 0u) {
                    ia[j][0] = sdot4_zero(wv.x, xv[j]); ia[j][1] = sdot4_zero(wv.y, xv[j]);
                    ia[j][2] = sdot4_zero(wv.z, xv[j]); ia[j][3] = sdot4_zero(wv.w, xv[j]);
                } else {
                    ia[j][0] = sdot4(wv.x, xv[j], ia[j][0]); ia[j][1] = sdot4(wv.y, xv[j], ia[j][1]);
                    ia[j][2] = sdot4(wv.z, xv[j], ia[j][2]); ia[j][3] = sdot4(wv.w, xv[j], ia[j][3]);
                }
            }
        }
        float wd[4], wm[4];
        #pragma unroll
        for (u32 i = 0; i < 4u; i++) { wd[i] = wsd[tx * 4u + i]; wm[i] = wsm[tx * 4u + i]; }
        #pragma unroll
        for (u32 j = 0; j < TN; j++) {
            float sx = xsm[ty * TN + j];
            #pragma unroll
            for (u32 i = 0; i < 4u; i++) {
                acc[j][i] = __fmaf_rn(wd[i], (float)ia[j][i], acc[j][i]);
                acc[j][i] = __fmaf_rn(wm[i], sx, acc[j][i]);
            }
        }
        lds_barrier();
    }
    #pragma unroll
    for (u32 j = 0; j < TN; j++) {
        u32 c = tok0 + ty * TN + j;
        if (c < batch) {
            float s = cur[j];
            #pragma unroll
            for (u32 i = 0; i < TM; i++) {
                u32 r = row0 + tx * 4u + i;
                if (r < m) y[(u64)c * m + r] = acc[j][i] * s;
            }
        }
    }
}

// Simple tiled FP32 / FP16 matmul (32x32 tile, 16x16 threads) for unquantized layers / heads.
extern "C" __global__ __launch_bounds__(256)
void qmm_f32(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    __shared__ float ws[16][32];
    __shared__ float xs[16][32];
    u32 tx = threadIdx.x; u32 ty = threadIdx.y; // 16x16
    u32 row0 = blockIdx.x * 32u; u32 tok0 = blockIdx.y * 32u;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (u32 k0 = 0; k0 < k; k0 += 16u) {
        for (u32 p = 0; p < 2u; p++) {
            u32 r = row0 + ty * 2u + p;
            ws[tx][ty * 2u + p] = (r < m && k0 + tx < k) ? w[(u64)r * k + k0 + tx] : 0.0f;
            u32 c = tok0 + ty * 2u + p;
            xs[tx][ty * 2u + p] = (c < batch && k0 + tx < k) ? x[(u64)c * k + k0 + tx] : 0.0f;
        }
        lds_barrier();
        #pragma unroll
        for (u32 kk = 0; kk < 16u; kk++) {
            float w0 = ws[kk][tx * 2u], w1 = ws[kk][tx * 2u + 1u];
            float x0 = xs[kk][ty * 2u], x1 = xs[kk][ty * 2u + 1u];
            acc[0][0] = __fmaf_rn(w0, x0, acc[0][0]); acc[0][1] = __fmaf_rn(w1, x0, acc[0][1]);
            acc[1][0] = __fmaf_rn(w0, x1, acc[1][0]); acc[1][1] = __fmaf_rn(w1, x1, acc[1][1]);
        }
        lds_barrier();
    }
    for (u32 j = 0; j < 2u; j++) {
        u32 c = tok0 + ty * 2u + j;
        if (c < batch) for (u32 i = 0; i < 2u; i++) {
            u32 r = row0 + tx * 2u + i;
            if (r < m) y[(u64)c * m + r] = acc[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void qmm_f16(
    const u16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    __shared__ float ws[16][32];
    __shared__ float xs[16][32];
    u32 tx = threadIdx.x; u32 ty = threadIdx.y;
    u32 row0 = blockIdx.x * 32u; u32 tok0 = blockIdx.y * 32u;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (u32 k0 = 0; k0 < k; k0 += 16u) {
        for (u32 p = 0; p < 2u; p++) {
            u32 r = row0 + ty * 2u + p;
            ws[tx][ty * 2u + p] = (r < m && k0 + tx < k) ? f16_bits_to_f32(w[(u64)r * k + k0 + tx]) : 0.0f;
            u32 c = tok0 + ty * 2u + p;
            xs[tx][ty * 2u + p] = (c < batch && k0 + tx < k) ? x[(u64)c * k + k0 + tx] : 0.0f;
        }
        lds_barrier();
        #pragma unroll
        for (u32 kk = 0; kk < 16u; kk++) {
            float w0 = ws[kk][tx * 2u], w1 = ws[kk][tx * 2u + 1u];
            float x0 = xs[kk][ty * 2u], x1 = xs[kk][ty * 2u + 1u];
            acc[0][0] = __fmaf_rn(w0, x0, acc[0][0]); acc[0][1] = __fmaf_rn(w1, x0, acc[0][1]);
            acc[1][0] = __fmaf_rn(w0, x1, acc[1][0]); acc[1][1] = __fmaf_rn(w1, x1, acc[1][1]);
        }
        lds_barrier();
    }
    for (u32 j = 0; j < 2u; j++) {
        u32 c = tok0 + ty * 2u + j;
        if (c < batch) for (u32 i = 0; i < 2u; i++) {
            u32 r = row0 + tx * 2u + i;
            if (r < m) y[(u64)c * m + r] = acc[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void qmm_bf16(
    const u16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    __shared__ float ws[16][32];
    __shared__ float xs[16][32];
    u32 tx = threadIdx.x; u32 ty = threadIdx.y;
    u32 row0 = blockIdx.x * 32u; u32 tok0 = blockIdx.y * 32u;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (u32 k0 = 0; k0 < k; k0 += 16u) {
        for (u32 p = 0; p < 2u; p++) {
            u32 r = row0 + ty * 2u + p;
            ws[tx][ty * 2u + p] = (r < m && k0 + tx < k) ? bf16_bits_to_f32(w[(u64)r * k + k0 + tx]) : 0.0f;
            u32 c = tok0 + ty * 2u + p;
            xs[tx][ty * 2u + p] = (c < batch && k0 + tx < k) ? x[(u64)c * k + k0 + tx] : 0.0f;
        }
        lds_barrier();
        #pragma unroll
        for (u32 kk = 0; kk < 16u; kk++) {
            float w0 = ws[kk][tx * 2u], w1 = ws[kk][tx * 2u + 1u];
            float x0 = xs[kk][ty * 2u], x1 = xs[kk][ty * 2u + 1u];
            acc[0][0] = __fmaf_rn(w0, x0, acc[0][0]); acc[0][1] = __fmaf_rn(w1, x0, acc[0][1]);
            acc[1][0] = __fmaf_rn(w0, x1, acc[1][0]); acc[1][1] = __fmaf_rn(w1, x1, acc[1][1]);
        }
        lds_barrier();
    }
    for (u32 j = 0; j < 2u; j++) {
        u32 c = tok0 + ty * 2u + j;
        if (c < batch) for (u32 i = 0; i < 2u; i++) {
            u32 r = row0 + tx * 2u + i;
            if (r < m) y[(u64)c * m + r] = acc[j][i];
        }
    }
}

__device__ __forceinline__ void ld8_f32_t(const float* p, float* v) {
    f32x4 a = *(const f32x4*)p;
    f32x4 b = *(const f32x4*)(p + 4u);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void ld8_bf16_t(const u16* p, float* v) {
    u32x4 t = *(const u32x4*)p;
    v[0] = __uint_as_float(t.x << 16u); v[1] = __uint_as_float(t.x & 0xFFFF0000u);
    v[2] = __uint_as_float(t.y << 16u); v[3] = __uint_as_float(t.y & 0xFFFF0000u);
    v[4] = __uint_as_float(t.z << 16u); v[5] = __uint_as_float(t.z & 0xFFFF0000u);
    v[6] = __uint_as_float(t.w << 16u); v[7] = __uint_as_float(t.w & 0xFFFF0000u);
}

__device__ __forceinline__ void ld8_f16_t(const u16* p, float* v) {
    u32x4 t = *(const u32x4*)p;
    v[0] = f16_bits_to_f32((u16)(t.x & 0xFFFFu)); v[1] = f16_bits_to_f32((u16)(t.x >> 16u));
    v[2] = f16_bits_to_f32((u16)(t.y & 0xFFFFu)); v[3] = f16_bits_to_f32((u16)(t.y >> 16u));
    v[4] = f16_bits_to_f32((u16)(t.z & 0xFFFFu)); v[5] = f16_bits_to_f32((u16)(t.z >> 16u));
    v[6] = f16_bits_to_f32((u16)(t.w & 0xFFFFu)); v[7] = f16_bits_to_f32((u16)(t.w >> 16u));
}

// Tiled dense float matmul: BM=64 weight rows, BN=128 tokens, BK=32; 256 threads (16x16), each
// thread accumulates TM=4 rows x TN=8 tokens. Weights and activations are each read once per
// 64/128-row tile per 32-k block, and each product is an explicit __fmaf_rn in k-ascending order
// like qmm_f32/qmm_f16/qmm_bf16, so the result is bitwise identical. Requires k % 32 == 0.
#define DEFINE_QMM_FLOAT_TILED(NAME, WT, LOAD8) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const WT* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, \
    u32 k, u32 m, u32 batch \
) { \
    __shared__ __align__(16) float ws[32][68]; \
    __shared__ __align__(16) float xs[32][132]; \
    u32 lid = threadIdx.x; \
    u32 tx = lid & 15u, ty = lid >> 4; \
    u32 row0 = blockIdx.x * 64u, tok0 = blockIdx.y * 128u; \
    float acc[8][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 8u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    u32 ld_row = lid >> 2; u32 ld_seg = (lid & 3u) * 8u; \
    u32 wrow = row0 + ld_row; \
    bool w_ok = wrow < m; \
    const WT* wp = w + (u64)(w_ok ? wrow : 0u) * k; \
    u32 x_row = lid >> 1; u32 x_seg = (lid & 1u) * 16u; \
    u32 tok = tok0 + x_row; \
    bool x_ok = tok < batch; \
    const float* xp = x + (u64)(x_ok ? tok : 0u) * k; \
    for (u32 k0 = 0u; k0 < k; k0 += 32u) { \
        float wv[8]; \
        if (w_ok) { \
            LOAD8(wp + k0 + ld_seg, wv); \
        } else { \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 8u; i++) wv[i] = 0.0f; \
        } \
        _Pragma("unroll") \
        for (u32 i = 0u; i < 8u; i++) ws[ld_seg + i][ld_row] = wv[i]; \
        float xv[16]; \
        if (x_ok) { \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                f32x4 t = *(const f32x4*)(xp + k0 + x_seg + i * 4u); \
                xv[i * 4u + 0u] = t.x; xv[i * 4u + 1u] = t.y; xv[i * 4u + 2u] = t.z; xv[i * 4u + 3u] = t.w; \
            } \
        } else { \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 16u; i++) xv[i] = 0.0f; \
        } \
        _Pragma("unroll") \
        for (u32 i = 0u; i < 16u; i++) xs[x_seg + i][x_row] = xv[i]; \
        lds_barrier(); \
        _Pragma("unroll") \
        for (u32 kk = 0u; kk < 32u; kk++) { \
            f32x4 wq = *(const f32x4*)&ws[kk][tx * 4u]; \
            float wr[4] = { wq.x, wq.y, wq.z, wq.w }; \
            f32x4 xa = *(const f32x4*)&xs[kk][ty * 8u]; \
            f32x4 xb = *(const f32x4*)&xs[kk][ty * 8u + 4u]; \
            float xr[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w }; \
            _Pragma("unroll") \
            for (u32 j = 0u; j < 8u; j++) { \
                _Pragma("unroll") \
                for (u32 i = 0u; i < 4u; i++) acc[j][i] = __fmaf_rn(wr[i], xr[j], acc[j][i]); \
            } \
        } \
        lds_barrier(); \
    } \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 8u; j++) { \
        u32 c = tok0 + ty * 8u + j; \
        if (c < batch) { \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                u32 r = row0 + tx * 4u + i; \
                if (r < m) y[(u64)c * m + r] = acc[j][i]; \
            } \
        } \
    } \
}

DEFINE_QMM_FLOAT_TILED(qmm_f32_tiled, float, ld8_f32_t)
DEFINE_QMM_FLOAT_TILED(qmm_bf16_tiled, u16, ld8_bf16_t)
DEFINE_QMM_FLOAT_TILED(qmm_f16_tiled, u16, ld8_f16_t)

// Q2_0: 18 bytes / 64 (f16 d + 16 bytes of 2-bit codes, low bits first, weight = code - 1). Last in the module: the
// code layout of the other kernels stays as it was.
// Four 2-bit codes in the low byte of `b` to four signed bytes, code - 1.
__device__ __forceinline__ u32 q2_4(u32 b) {
    u32 t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return sub_bytes(t, 0x01010101u);
}

__device__ __forceinline__ void dqi32_q2_0(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 b = rb + (blk >> 1) * 18u;
    d = f16at(w32, b);
    #pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 v = bytes4(w32, b + 2u + (blk & 1u) * 8u + h * 4u);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) q[h * 4u + i] = q2_4((v >> (i * 8u)) & 0xFFu);
    }
}

__device__ __forceinline__ void dqi8_q2_0(
    const u32* __restrict__ w32, u32 rb, u32 k0, u32& q0, u32& q1, float& d
) {
    u32 b = rb + (k0 >> 6) * 18u;
    d = f16at(w32, b);
    u32 v = bytes4(w32, b + 2u + ((k0 & 63u) >> 2));
    q0 = q2_4(v & 0xFFu);
    q1 = q2_4((v >> 8) & 0xFFu);
}

DEFINE_QMV_NOMIN(qmv_q2_0, dqi32_q2_0)
DEFINE_QMV1_NOMIN(qmv1_q2_0, dqi32_q2_0)
DEFINE_QMVB_NOMIN(qmv2_q2_0, dqi32_q2_0, 2u)
DEFINE_QMVB_NOMIN(qmv3_q2_0, dqi32_q2_0, 3u)
DEFINE_QMM_NOMIN(qmm_q2_0, dqi8_q2_0)
"#;

/// Rows per workgroup for batch-2/3 qmv kernels; `OCAK_HIP_QMV_ROWS` overrides (1..=4, default 2).
fn qmv_batch_rows() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_HIP_QMV_ROWS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|v| (1..=4).contains(v))
            .unwrap_or(2)
    })
}

/// True when batch-2/3 matvecs with k<=512 use the 8/16-lane subwarp kernels
/// (`OCAK_HIP_QMV_BATCH_SW=0` restores the full-warp ones).
fn qmv_batch_subwarp_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_HIP_QMV_BATCH_SW").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// Whether the opt-in wide 256-thread/row BF16 matvec is enabled (`OCAK_HIP_QMV_BF16_WG=1`).
/// Off by default because its reduction tree is not bitwise-identical to the exact 32-lane path.
fn bf16_wg_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("OCAK_HIP_QMV_BF16_WG").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        )
    })
}

/// True when dense F32/F16/BF16 prefill uses the tiled BM=64/BN=128/BK=32 kernel (bitwise identical to
/// the legacy 32x32 tile); `OCAK_HIP_QMM_FLOAT_TILED=0` restores the old kernel.
fn qmm_float_tiled_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_HIP_QMM_FLOAT_TILED").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// Largest batch (above the 8-row matvec limit) that `qmm_with_split` runs as groups of matvecs.
/// RDNA1 never uses the tiled matmuls: on an RX 5500 XT they now and then give wrong or NaN rows, the matvecs do not
/// (issue #172, 115 clean runs). `OCAK_HIP_SMALL_BATCH` overrides it (0 disables).
pub(crate) fn small_batch_max(gfx_arch: &str) -> u32 {
    std::env::var("OCAK_HIP_SMALL_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if gfx_arch.starts_with("gfx101") { u32::MAX } else { 31 })
}

/// Compiled matvec/matmul/quant/norm kernel bundle for `HipContext`.
pub struct HipKernels {
    _module: Arc<HipModule>,
    /// See `small_batch_max`.
    small_batch: u32,
    rms_norm_f32: HipFunction,
    quant_q8: HipFunction,
    hc_lo: HipFunction,
    hc_lo_q8: HipFunction,
    hc_reduce: HipFunction,
    hc_combine: HipFunction,
    hc_reduce_batch: HipFunction,
    hc_combine_batch: HipFunction,
    hc_combine_scaled_add_batch: HipFunction,
    dot_sig: HipFunction,
    quant_q8_g256: HipFunction,
    qmv_f32: HipFunction,
    qmv_f16: HipFunction,
    qmv_bf16: HipFunction,
    qmv1_f32: HipFunction,
    qmv2_f32: HipFunction,
    qmv3_f32: HipFunction,
    qmv1_f16: HipFunction,
    qmv2_f16: HipFunction,
    qmv3_f16: HipFunction,
    qmv1_bf16: HipFunction,
    qmv2_bf16: HipFunction,
    qmv3_bf16: HipFunction,
    /// `qmvB_{f32,f16,bf16}` for B = 4..=8, indexed `type * 5 + (B - 4)` (type 0 = f32, 1 = f16, 2 = bf16).
    qmv_float_wide: Vec<HipFunction>,
    /// Wide 256-thread/row BF16 matvecs for batch 1..4 (`OCAK_HIP_QMV_BF16_WG=1`).
    qmv_bf16_wg: Vec<HipFunction>,
    qmv_q4_0: HipFunction,
    qmv_q4_1: HipFunction,
    qmv_q5_0: HipFunction,
    qmv_q5_1: HipFunction,
    qmv_q8_0: HipFunction,
    qmv_q4_k: HipFunction,
    qmv_q5_k: HipFunction,
    qmv_q6_k: HipFunction,
    qmv_q2_k: HipFunction,
    qmv_q3_k: HipFunction,
    qmv_nvfp4: HipFunction,
    qmv_ptq1_0: HipFunction,
    qmv_mxfp4: HipFunction,
    qmv_q2_0: HipFunction,
    qmv1_q4_0: HipFunction,
    qmv1_q4_1: HipFunction,
    qmv1_q5_0: HipFunction,
    qmv1_q5_1: HipFunction,
    qmv1_q8_0: HipFunction,
    qmv1_q4_k: HipFunction,
    qmv1_q5_k: HipFunction,
    qmv1_q6_k: HipFunction,
    qmv1_q2_k: HipFunction,
    qmv1_q3_k: HipFunction,
    qmv1_nvfp4: HipFunction,
    qmv1_ptq1_0: HipFunction,
    qmv1_mxfp4: HipFunction,
    qmv1_q2_0: HipFunction,
    qmv2_q4_0: HipFunction,
    qmv2_q4_1: HipFunction,
    qmv2_q5_0: HipFunction,
    qmv2_q5_1: HipFunction,
    qmv2_q8_0: HipFunction,
    qmv2_q4_k: HipFunction,
    qmv2_q5_k: HipFunction,
    qmv2_q6_k: HipFunction,
    qmv2_q6_k_sw8: HipFunction,
    qmv2_q6_k_sw16: HipFunction,
    qmv3_q6_k_sw8: HipFunction,
    qmv3_q6_k_sw16: HipFunction,
    qmv4_q8_0: HipFunction,
    qmv4_q5_k: HipFunction,
    qmv4_q6_k: HipFunction,
    qmv4_q6_k_sw8: HipFunction,
    qmv4_q6_k_sw16: HipFunction,
    qmv5_q8_0: HipFunction,
    qmv5_q5_k: HipFunction,
    qmv5_q6_k: HipFunction,
    qmv5_q6_k_sw8: HipFunction,
    qmv5_q6_k_sw16: HipFunction,
    qmv2_q2_k: HipFunction,
    qmv2_q3_k: HipFunction,
    qmv2_nvfp4: HipFunction,
    qmv2_ptq1_0: HipFunction,
    qmv2_mxfp4: HipFunction,
    qmv2_q2_0: HipFunction,
    qmv3_q4_0: HipFunction,
    qmv3_q4_1: HipFunction,
    qmv3_q5_0: HipFunction,
    qmv3_q5_1: HipFunction,
    qmv3_q8_0: HipFunction,
    qmv3_q4_k: HipFunction,
    qmv3_q5_k: HipFunction,
    qmv3_q6_k: HipFunction,
    qmv3_q2_k: HipFunction,
    qmv3_q3_k: HipFunction,
    qmv3_nvfp4: HipFunction,
    qmv3_ptq1_0: HipFunction,
    qmv3_mxfp4: HipFunction,
    qmv3_q2_0: HipFunction,
    qmm_f32: HipFunction,
    qmm_f16: HipFunction,
    qmm_bf16: HipFunction,
    qmm_f32_tiled: HipFunction,
    qmm_f16_tiled: HipFunction,
    qmm_bf16_tiled: HipFunction,
    qmm_q4_0: HipFunction,
    qmm_q4_1: HipFunction,
    qmm_q5_0: HipFunction,
    qmm_q5_1: HipFunction,
    qmm_q8_0: HipFunction,
    qmm_q4_k: HipFunction,
    qmm_q5_k: HipFunction,
    qmm_q6_k: HipFunction,
    qmm_q2_k: HipFunction,
    qmm_q3_k: HipFunction,
    qmm_nvfp4: HipFunction,
    qmm_ptq1_0: HipFunction,
    qmm_mxfp4: HipFunction,
    qmm_q2_0: HipFunction,
    qmm_q4_k_g256: HipFunction,
    sum_splits_f32: HipFunction,
}

impl HipKernels {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        let opts = crate::rtc::matmul_fast_math_opts();
        let src = crate::prelude::with_prelude(KERNELS_SRC, false);
        let module = Arc::new(ctx.compile_module(&src, "ocak_hip_kernels.hip", opts)?);
        Ok(Self {
            rms_norm_f32: module.function("rms_norm_f32")?,
            quant_q8: module.function("quant_q8")?,
            hc_lo: module.function("hc_lo_f32")?,
            hc_lo_q8: module.function("hc_lo_q8_f32")?,
            hc_reduce: module.function("hc_reduce_f32")?,
            hc_combine: module.function("hc_combine_f32")?,
            hc_reduce_batch: module.function("hc_reduce_batch_f32")?,
            hc_combine_batch: module.function("hc_combine_batch_f32")?,
            hc_combine_scaled_add_batch: module.function("hc_combine_scaled_add_batch_f32")?,
            dot_sig: module.function("dot_sig_f32")?,
            quant_q8_g256: module.function("quant_q8_g256")?,
            qmv_f32: module.function("qmv_f32")?,
            qmv_f16: module.function("qmv_f16")?,
            qmv_bf16: module.function("qmv_bf16")?,
            qmv1_f32: module.function("qmv1_f32")?,
            qmv2_f32: module.function("qmv2_f32")?,
            qmv3_f32: module.function("qmv3_f32")?,
            qmv1_f16: module.function("qmv1_f16")?,
            qmv2_f16: module.function("qmv2_f16")?,
            qmv3_f16: module.function("qmv3_f16")?,
            qmv1_bf16: module.function("qmv1_bf16")?,
            qmv2_bf16: module.function("qmv2_bf16")?,
            qmv3_bf16: module.function("qmv3_bf16")?,
            qmv_float_wide: {
                let mut v = Vec::with_capacity(15);
                for ty in ["f32", "f16", "bf16"] {
                    for b in 4..=8 {
                        v.push(module.function(&format!("qmv{b}_{ty}"))?);
                    }
                }
                v
            },
            qmv_bf16_wg: {
                let mut v = Vec::with_capacity(4);
                for b in 1..=4 {
                    v.push(module.function(&format!("qmv{b}_bf16_wg"))?);
                }
                v
            },
            qmv_q4_0: module.function("qmv_q4_0")?,
            qmv_q4_1: module.function("qmv_q4_1")?,
            qmv_q5_0: module.function("qmv_q5_0")?,
            qmv_q5_1: module.function("qmv_q5_1")?,
            qmv_q8_0: module.function("qmv_q8_0")?,
            qmv_q4_k: module.function("qmv_q4_k")?,
            qmv_q5_k: module.function("qmv_q5_k")?,
            qmv_q6_k: module.function("qmv_q6_k")?,
            qmv_q2_k: module.function("qmv_q2_k")?,
            qmv_q3_k: module.function("qmv_q3_k")?,
            qmv_nvfp4: module.function("qmv_nvfp4")?,
            qmv_ptq1_0: module.function("qmv_ptq1_0")?,
            qmv_mxfp4: module.function("qmv_mxfp4")?,
            qmv_q2_0: module.function("qmv_q2_0")?,
            qmv1_q4_0: module.function("qmv1_q4_0")?,
            qmv1_q4_1: module.function("qmv1_q4_1")?,
            qmv1_q5_0: module.function("qmv1_q5_0")?,
            qmv1_q5_1: module.function("qmv1_q5_1")?,
            qmv1_q8_0: module.function("qmv1_q8_0")?,
            qmv1_q4_k: module.function("qmv1_q4_k")?,
            qmv1_q5_k: module.function("qmv1_q5_k")?,
            qmv1_q6_k: module.function("qmv1_q6_k")?,
            qmv1_q2_k: module.function("qmv1_q2_k")?,
            qmv1_q3_k: module.function("qmv1_q3_k")?,
            qmv1_nvfp4: module.function("qmv1_nvfp4")?,
            qmv1_ptq1_0: module.function("qmv1_ptq1_0")?,
            qmv1_mxfp4: module.function("qmv1_mxfp4")?,
            qmv1_q2_0: module.function("qmv1_q2_0")?,
            qmv2_q4_0: module.function("qmv2_q4_0")?,
            qmv2_q4_1: module.function("qmv2_q4_1")?,
            qmv2_q5_0: module.function("qmv2_q5_0")?,
            qmv2_q5_1: module.function("qmv2_q5_1")?,
            qmv2_q8_0: module.function("qmv2_q8_0")?,
            qmv2_q4_k: module.function("qmv2_q4_k")?,
            qmv2_q5_k: module.function("qmv2_q5_k")?,
            qmv2_q6_k: module.function("qmv2_q6_k")?,
            qmv2_q6_k_sw8: module.function("qmv2_q6_k_sw8")?,
            qmv2_q6_k_sw16: module.function("qmv2_q6_k_sw16")?,
            qmv3_q6_k_sw8: module.function("qmv3_q6_k_sw8")?,
            qmv3_q6_k_sw16: module.function("qmv3_q6_k_sw16")?,
            qmv4_q8_0: module.function("qmv4_q8_0")?,
            qmv4_q5_k: module.function("qmv4_q5_k")?,
            qmv4_q6_k: module.function("qmv4_q6_k")?,
            qmv4_q6_k_sw8: module.function("qmv4_q6_k_sw8")?,
            qmv4_q6_k_sw16: module.function("qmv4_q6_k_sw16")?,
            qmv5_q8_0: module.function("qmv5_q8_0")?,
            qmv5_q5_k: module.function("qmv5_q5_k")?,
            qmv5_q6_k: module.function("qmv5_q6_k")?,
            qmv5_q6_k_sw8: module.function("qmv5_q6_k_sw8")?,
            qmv5_q6_k_sw16: module.function("qmv5_q6_k_sw16")?,
            qmv2_q2_k: module.function("qmv2_q2_k")?,
            qmv2_q3_k: module.function("qmv2_q3_k")?,
            qmv2_nvfp4: module.function("qmv2_nvfp4")?,
            qmv2_ptq1_0: module.function("qmv2_ptq1_0")?,
            qmv2_mxfp4: module.function("qmv2_mxfp4")?,
            qmv2_q2_0: module.function("qmv2_q2_0")?,
            qmv3_q4_0: module.function("qmv3_q4_0")?,
            qmv3_q4_1: module.function("qmv3_q4_1")?,
            qmv3_q5_0: module.function("qmv3_q5_0")?,
            qmv3_q5_1: module.function("qmv3_q5_1")?,
            qmv3_q8_0: module.function("qmv3_q8_0")?,
            qmv3_q4_k: module.function("qmv3_q4_k")?,
            qmv3_q5_k: module.function("qmv3_q5_k")?,
            qmv3_q6_k: module.function("qmv3_q6_k")?,
            qmv3_q2_k: module.function("qmv3_q2_k")?,
            qmv3_q3_k: module.function("qmv3_q3_k")?,
            qmv3_nvfp4: module.function("qmv3_nvfp4")?,
            qmv3_ptq1_0: module.function("qmv3_ptq1_0")?,
            qmv3_mxfp4: module.function("qmv3_mxfp4")?,
            qmv3_q2_0: module.function("qmv3_q2_0")?,
            qmm_f32: module.function("qmm_f32")?,
            qmm_f16: module.function("qmm_f16")?,
            qmm_bf16: module.function("qmm_bf16")?,
            qmm_f32_tiled: module.function("qmm_f32_tiled")?,
            qmm_f16_tiled: module.function("qmm_f16_tiled")?,
            qmm_bf16_tiled: module.function("qmm_bf16_tiled")?,
            qmm_q4_0: module.function("qmm_q4_0")?,
            qmm_q4_1: module.function("qmm_q4_1")?,
            qmm_q5_0: module.function("qmm_q5_0")?,
            qmm_q5_1: module.function("qmm_q5_1")?,
            qmm_q8_0: module.function("qmm_q8_0")?,
            qmm_q4_k: module.function("qmm_q4_k")?,
            qmm_q5_k: module.function("qmm_q5_k")?,
            qmm_q6_k: module.function("qmm_q6_k")?,
            qmm_q2_k: module.function("qmm_q2_k")?,
            qmm_q3_k: module.function("qmm_q3_k")?,
            qmm_nvfp4: module.function("qmm_nvfp4")?,
            qmm_ptq1_0: module.function("qmm_ptq1_0")?,
            qmm_mxfp4: module.function("qmm_mxfp4")?,
            qmm_q2_0: module.function("qmm_q2_0")?,
            qmm_q4_k_g256: module.function("qmm_q4_k_g256")?,
            sum_splits_f32: module.function("sum_splits_f32")?,
            small_batch: small_batch_max(&ctx.info.gfx_arch),
            _module: module,
        })
    }

    pub fn rms_norm(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        self.rms_norm_at(stream, x, 0, w, y, 0, n, rows, eps)
    }

    pub fn rms_norm_at(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        x_byte_off: usize,
        w: &HipBuffer,
        y: &HipBuffer,
        y_byte_off: usize,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.device_ptr_at(x_byte_off)?;
        let mut wp = w.as_device_ptr();
        let mut yp = y.device_ptr_at(y_byte_off)?;
        let mut n = n;
        let mut eps = eps;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.rms_norm_f32.launch(stream, (rows, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Hyper-connection low-rank epilogue: `inp = silu(li[..n] / hc)`; with `inject` the trailing `hc`
    /// values of `li` are copied to `inj` scaled by 1/hc (the inject tail is not silu'd).
    pub fn hc_lo(
        &self,
        stream: &HipStream,
        li: &HipBuffer,
        inp: &HipBuffer,
        inj: &HipBuffer,
        n: u32,
        hc: u32,
        inject: bool,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut lp = li.as_device_ptr();
        let mut ip = inp.as_device_ptr();
        let mut jp = inj.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut ij = inject as u32;
        let mut b = batch;
        let mut params: [*mut c_void; 7] = [
            &mut lp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut ij as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let total = batch * n;
        unsafe { self.hc_lo.launch(stream, (total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// `hc_lo` for one batch row that also writes the Q8 form of the silu head (bit-identical to a
    /// following `quant_q8`). Requires `(n - hc) % 32 == 0` when `inject`.
    pub fn hc_lo_q8(
        &self,
        stream: &HipStream,
        li: &HipBuffer,
        inp: &HipBuffer,
        inj: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
        inject: bool,
    ) -> Result<(), HipError> {
        let mut lp = li.as_device_ptr();
        let mut ip = inp.as_device_ptr();
        let mut jp = inj.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut ij = inject as u32;
        let mut params: [*mut c_void; 8] = [
            &mut lp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut ij as *mut _ as *mut c_void,
        ];
        unsafe { self.hc_lo_q8.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Hyper-connection reduce: `mixed[d] = mean_s(xn[s*n+d] * sigmoid(gate[s*n+d]))`.
    pub fn hc_reduce(
        &self,
        stream: &HipStream,
        xn: &HipBuffer,
        gate: &HipBuffer,
        mixed: &HipBuffer,
        n: u32,
        hc: u32,
    ) -> Result<(), HipError> {
        let mut xp = xn.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut mp = mixed.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        unsafe { self.hc_reduce.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Hyper-connection combine: `res[s*n+d] += y[d] * 2*sigmoid(inject[s])` for every stream.
    pub fn hc_combine(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        y: &HipBuffer,
        inject: &HipBuffer,
        n: u32,
        hc: u32,
    ) -> Result<(), HipError> {
        let mut rp = res.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut params: [*mut c_void; 5] = [
            &mut rp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        let total = n * hc;
        unsafe {
            self.hc_combine
                .launch(stream, (total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Batched hyper-connection reduce: `mixed[t][d] = mean_s(xn[t][s*n+d] * sigmoid(gate[t][s*n+d]))`.
    pub fn hc_reduce_batch(
        &self,
        stream: &HipStream,
        xn: &HipBuffer,
        gate: &HipBuffer,
        mixed: &HipBuffer,
        n: u32,
        hc: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut xp = xn.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut mp = mixed.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut b = batch;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hc_reduce_batch
                .launch(stream, (n.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Batched hyper-connection combine: `res[t][s*n+d] += y[t][d] * 2*sigmoid(inject[t][s])`.
    pub fn hc_combine_batch(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        y: &HipBuffer,
        inject: &HipBuffer,
        n: u32,
        hc: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut rp = res.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut b = batch;
        let mut params: [*mut c_void; 6] = [
            &mut rp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let total = n * hc;
        unsafe {
            self.hc_combine_batch
                .launch(stream, (total.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Batched FFN epilogue: `res[t][s*n+d] += 2*sigmoid(inject[t][s]) * (routed[t][d] + sg[t]*shared[t][d])`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_scaled_add_batch(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        routed: &HipBuffer,
        shared: &HipBuffer,
        sg: &HipBuffer,
        inject: &HipBuffer,
        n: u32,
        hc: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut rp = res.as_device_ptr();
        let mut ap = routed.as_device_ptr();
        let mut bp = shared.as_device_ptr();
        let mut gp = sg.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut b = batch;
        let mut params: [*mut c_void; 8] = [
            &mut rp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let total = n * hc;
        unsafe {
            self.hc_combine_scaled_add_batch
                .launch(stream, (total.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Shared-expert scalar gate: `out[t] = sigmoid(dot(x[t*n..], w))` for `batch` rows, one block each.
    pub fn dot_sig(&self, stream: &HipStream, x: &HipBuffer, w: &HipBuffer, out: &HipBuffer, n: u32, batch: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nn = n;
        let mut b = batch;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe { self.dot_sig.launch(stream, (batch, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn quant_q8(&self, stream: &HipStream, x: &HipBuffer, xq: &HipBuffer, xsc: &HipBuffer, n_blocks: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nb = n_blocks;
        let mut params: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        let grid_x = n_blocks.div_ceil(32);
        unsafe { self.quant_q8.launch(stream, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn quant_q8_g256(&self, stream: &HipStream, x: &HipBuffer, xq: &HipBuffer, xsc: &HipBuffer, n_blocks: u32) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nb = n_blocks;
        let mut params: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        let grid_x = n_blocks.div_ceil(32);
        unsafe { self.quant_q8_g256.launch(stream, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Unified decode matvec (1..=8 tokens). For quantized types, `xq`/`xsc` must hold `quant_q8(x)`.
    pub fn qmv(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        ty.validate_k(k)?;
        if batch == 0 || batch > 8 {
            return Err(HipError::InvalidArg(format!("qmv batch={batch} out of 1..=8")));
        }
        if ty == HipWType::BF16
            && batch <= 4
            && bf16_wg_enabled()
            && k >= 1024
            && m <= 512
            && k.is_multiple_of(8)
            && (w.as_device_ptr() as usize).is_multiple_of(16)
            && (x_f32.as_device_ptr() as usize).is_multiple_of(16)
        {
            return self.launch_qmv_bf16_wg(&self.qmv_bf16_wg[(batch - 1) as usize], stream, w, x_f32, y, k, m);
        }
        if batch == 1 || batch == 2 || batch == 3 {
            if batch >= 2 && qmv_batch_subwarp_enabled() && ty == HipWType::Q6K && matches!(k / 32, 8 | 16) {
                let group = if k / 32 == 8 { 8u32 } else { 16u32 };
                let func = match (batch, group) {
                    (2, 8) => &self.qmv2_q6_k_sw8,
                    (2, _) => &self.qmv2_q6_k_sw16,
                    (3, 8) => &self.qmv3_q6_k_sw8,
                    _ => &self.qmv3_q6_k_sw16,
                };
                return self.launch_qmv_b_sw(func, group, stream, w, xq, xsc, y, k, m, ty.row_bytes(k));
            }
            return match (batch, ty) {
                (1, HipWType::F32) => self.launch_qmv_float_exact(&self.qmv1_f32, stream, w, x_f32, y, k, m),
                (2, HipWType::F32) => self.launch_qmv_float_exact(&self.qmv2_f32, stream, w, x_f32, y, k, m),
                (3, HipWType::F32) => self.launch_qmv_float_exact(&self.qmv3_f32, stream, w, x_f32, y, k, m),
                (1, HipWType::F16) => self.launch_qmv_float_exact(&self.qmv1_f16, stream, w, x_f32, y, k, m),
                (2, HipWType::F16) => self.launch_qmv_float_exact(&self.qmv2_f16, stream, w, x_f32, y, k, m),
                (3, HipWType::F16) => self.launch_qmv_float_exact(&self.qmv3_f16, stream, w, x_f32, y, k, m),
                (1, HipWType::BF16) => self.launch_qmv_float_exact(&self.qmv1_bf16, stream, w, x_f32, y, k, m),
                (2, HipWType::BF16) => self.launch_qmv_float_exact(&self.qmv2_bf16, stream, w, x_f32, y, k, m),
                (3, HipWType::BF16) => self.launch_qmv_float_exact(&self.qmv3_bf16, stream, w, x_f32, y, k, m),
                (1, HipWType::Q4_0) => self.launch_qmv1(&self.qmv1_q4_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q4_1) => self.launch_qmv1(&self.qmv1_q4_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q5_0) => self.launch_qmv1(&self.qmv1_q5_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q5_1) => self.launch_qmv1(&self.qmv1_q5_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q8_0) => self.launch_qmv1(&self.qmv1_q8_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q4K) => self.launch_qmv1(&self.qmv1_q4_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q5K) => self.launch_qmv1(&self.qmv1_q5_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q6K) => self.launch_qmv1(&self.qmv1_q6_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q2K) => self.launch_qmv1(&self.qmv1_q2_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q3K) => self.launch_qmv1(&self.qmv1_q3_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::NVFP4) => self.launch_qmv1(&self.qmv1_nvfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::PTQ1_0) => self.launch_qmv1(&self.qmv1_ptq1_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::MXFP4) => self.launch_qmv1(&self.qmv1_mxfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (1, HipWType::Q2_0) => self.launch_qmv1(&self.qmv1_q2_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q4_0) => self.launch_qmv1(&self.qmv2_q4_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q4_1) => self.launch_qmv1(&self.qmv2_q4_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q5_0) => self.launch_qmv1(&self.qmv2_q5_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q5_1) => self.launch_qmv1(&self.qmv2_q5_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q8_0) => self.launch_qmv_batch(&self.qmv2_q8_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q4K) => self.launch_qmv1(&self.qmv2_q4_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q5K) => self.launch_qmv_batch(&self.qmv2_q5_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q6K) => self.launch_qmv_batch(&self.qmv2_q6_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q2K) => self.launch_qmv1(&self.qmv2_q2_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q3K) => self.launch_qmv1(&self.qmv2_q3_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::NVFP4) => self.launch_qmv1(&self.qmv2_nvfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::PTQ1_0) => self.launch_qmv1(&self.qmv2_ptq1_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::MXFP4) => self.launch_qmv1(&self.qmv2_mxfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (2, HipWType::Q2_0) => self.launch_qmv1(&self.qmv2_q2_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q4_0) => self.launch_qmv1(&self.qmv3_q4_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q4_1) => self.launch_qmv1(&self.qmv3_q4_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q5_0) => self.launch_qmv1(&self.qmv3_q5_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q5_1) => self.launch_qmv1(&self.qmv3_q5_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q8_0) => self.launch_qmv_batch(&self.qmv3_q8_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q4K) => self.launch_qmv1(&self.qmv3_q4_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q5K) => self.launch_qmv_batch(&self.qmv3_q5_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q6K) => self.launch_qmv_batch(&self.qmv3_q6_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q2K) => self.launch_qmv1(&self.qmv3_q2_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q3K) => self.launch_qmv1(&self.qmv3_q3_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::NVFP4) => self.launch_qmv1(&self.qmv3_nvfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::PTQ1_0) => self.launch_qmv1(&self.qmv3_ptq1_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::MXFP4) => self.launch_qmv1(&self.qmv3_mxfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (3, HipWType::Q2_0) => self.launch_qmv1(&self.qmv3_q2_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                _ => Err(HipError::InvalidArg(format!("use HipIqKernels for {ty:?}"))),
            };
        }
        if batch == 4 || batch == 5 {
            if qmv_batch_subwarp_enabled() && ty == HipWType::Q6K && matches!(k / 32, 8 | 16) {
                let group = if k / 32 == 8 { 8u32 } else { 16u32 };
                let func = if batch == 4 {
                    if group == 8 {
                        &self.qmv4_q6_k_sw8
                    } else {
                        &self.qmv4_q6_k_sw16
                    }
                } else if group == 8 {
                    &self.qmv5_q6_k_sw8
                } else {
                    &self.qmv5_q6_k_sw16
                };
                return self.launch_qmv_b_sw(func, group, stream, w, xq, xsc, y, k, m, ty.row_bytes(k));
            }
            match (batch, ty) {
                (4, HipWType::Q8_0) => return self.launch_qmv_batch(&self.qmv4_q8_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (4, HipWType::Q5K) => return self.launch_qmv_batch(&self.qmv4_q5_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (4, HipWType::Q6K) => return self.launch_qmv_batch(&self.qmv4_q6_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (5, HipWType::Q8_0) => return self.launch_qmv_batch(&self.qmv5_q8_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (5, HipWType::Q5K) => return self.launch_qmv_batch(&self.qmv5_q5_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                (5, HipWType::Q6K) => return self.launch_qmv_batch(&self.qmv5_q6_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k)),
                _ => {}
            }
        }
        match ty {
            HipWType::F32 => self.launch_qmv_float_exact(&self.qmv_float_wide[(batch - 4) as usize], stream, w, x_f32, y, k, m),
            HipWType::F16 => self.launch_qmv_float_exact(&self.qmv_float_wide[5 + (batch - 4) as usize], stream, w, x_f32, y, k, m),
            HipWType::BF16 => self.launch_qmv_float_exact(&self.qmv_float_wide[10 + (batch - 4) as usize], stream, w, x_f32, y, k, m),
            HipWType::Q4_0 => self.launch_qmv(&self.qmv_q4_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q4_1 => self.launch_qmv(&self.qmv_q4_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q5_0 => self.launch_qmv(&self.qmv_q5_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q5_1 => self.launch_qmv(&self.qmv_q5_1, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q8_0 => self.launch_qmv(&self.qmv_q8_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q4K => self.launch_qmv(&self.qmv_q4_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q5K => self.launch_qmv(&self.qmv_q5_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q6K => self.launch_qmv(&self.qmv_q6_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q2K => self.launch_qmv(&self.qmv_q2_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q3K => self.launch_qmv(&self.qmv_q3_k, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::NVFP4 => self.launch_qmv(&self.qmv_nvfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::PTQ1_0 => self.launch_qmv(&self.qmv_ptq1_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::MXFP4 => self.launch_qmv(&self.qmv_mxfp4, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            HipWType::Q2_0 => self.launch_qmv(&self.qmv_q2_0, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch),
            _ => Err(HipError::InvalidArg(format!("use HipIqKernels for {ty:?}"))),
        }
    }

    /// Unified prefill matmul (any batch). Uses `qmv` for small batches (<= 8) and tiled `qmm` above.
    pub fn qmm(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.qmm_with_split(ty, stream, w, x_f32, xq, xsc, y, None, k, m, batch)
    }

    /// Prefill matmul with optional Split-K scratch buffer for small-`m` matrices.
    pub fn qmm_with_split(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        split_buf: Option<&HipBuffer>,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.qmm_with_split_impl(ty, stream, w, x_f32, xq, xsc, y, split_buf, k, m, batch, None)
    }

    /// Prefill matmul with an optional cap on the batch-derived Split-K grid Y (used by Qwen4 to
    /// keep the 256-token arithmetic order across larger prefill chunks).
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_with_split_capped(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        split_buf: Option<&HipBuffer>,
        k: u32,
        m: u32,
        batch: u32,
        gy_cap: u32,
    ) -> Result<(), HipError> {
        self.qmm_with_split_impl(ty, stream, w, x_f32, xq, xsc, y, split_buf, k, m, batch, Some(gy_cap))
    }

    #[allow(clippy::too_many_arguments)]
    fn qmm_with_split_impl(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x_f32: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        split_buf: Option<&HipBuffer>,
        k: u32,
        m: u32,
        batch: u32,
        gy_cap: Option<u32>,
    ) -> Result<(), HipError> {
        ty.validate_k(k)?;
        if batch == 0 {
            return Err(HipError::InvalidArg("qmm batch must be > 0".into()));
        }
        if batch <= 8 {
            return self.qmv(ty, stream, w, x_f32, xq, xsc, y, k, m, batch);
        }
        if batch <= self.small_batch {
            // Short prompts: the 128-token qmm tile is mostly empty, so run the matvec kernel on groups of
            // 8 rows instead (each group re-reads the weights, still far cheaper than a padded tile).
            let (ku, mu) = (k as usize, m as usize);
            let mut done = 0u32;
            while done < batch {
                let nb = (batch - done).min(8);
                let (r, n) = (done as usize, nb as usize);
                self.qmv(
                    ty,
                    stream,
                    w,
                    &x_f32.sub_buffer(r * ku * 4, n * ku * 4)?,
                    &xq.sub_buffer(r * ku, n * ku)?,
                    &xsc.sub_buffer(r * (ku / 32) * 16, n * (ku / 32) * 16)?,
                    &y.sub_buffer(r * mu * 4, n * mu * 4)?,
                    k,
                    m,
                    nb,
                )?;
                done += nb;
            }
            return Ok(());
        }
        let tiled = qmm_float_tiled_enabled() && k.is_multiple_of(32);
        let func = match ty {
            HipWType::F32 if tiled => return self.launch_qmm_float_tiled(&self.qmm_f32_tiled, stream, w, x_f32, y, k, m, batch),
            HipWType::F32 => return self.launch_qmm_float(&self.qmm_f32, stream, w, x_f32, y, k, m, batch),
            HipWType::F16 if tiled => return self.launch_qmm_float_tiled(&self.qmm_f16_tiled, stream, w, x_f32, y, k, m, batch),
            HipWType::F16 => return self.launch_qmm_float(&self.qmm_f16, stream, w, x_f32, y, k, m, batch),
            HipWType::BF16 if tiled => return self.launch_qmm_float_tiled(&self.qmm_bf16_tiled, stream, w, x_f32, y, k, m, batch),
            HipWType::BF16 => return self.launch_qmm_float(&self.qmm_bf16, stream, w, x_f32, y, k, m, batch),
            HipWType::Q4_0 => &self.qmm_q4_0,
            HipWType::Q4_1 => &self.qmm_q4_1,
            HipWType::Q5_0 => &self.qmm_q5_0,
            HipWType::Q5_1 => &self.qmm_q5_1,
            HipWType::Q8_0 => &self.qmm_q8_0,
            HipWType::Q4K => &self.qmm_q4_k,
            HipWType::Q5K => &self.qmm_q5_k,
            HipWType::Q6K => &self.qmm_q6_k,
            HipWType::Q2K => &self.qmm_q2_k,
            HipWType::Q3K => &self.qmm_q3_k,
            HipWType::NVFP4 => &self.qmm_nvfp4,
            HipWType::PTQ1_0 => &self.qmm_ptq1_0,
            HipWType::MXFP4 => &self.qmm_mxfp4,
            HipWType::Q2_0 => &self.qmm_q2_0,
            _ => return Err(HipError::InvalidArg(format!("use HipIqKernels for {ty:?}"))),
        };
        let gx = m.div_ceil(64);
        let gy = batch.div_ceil(128);
        let kblocks = k / 32;
        let out_elems = (batch as usize) * (m as usize);
        let n_splits = match gy_cap {
            Some(cap) => crate::prelude::compute_split_k_capped(gx, gy, cap, kblocks, out_elems, split_buf),
            None => crate::prelude::compute_split_k(gx, gy, kblocks, out_elems, split_buf),
        };
        if let Some(sb) = split_buf.filter(|_| n_splits > 1) {
            self.launch_qmm_split(func, stream, w, xq, xsc, sb, k, m, ty.row_bytes(k), batch, n_splits)?;
            let mut pp = sb.as_device_ptr();
            let mut yp = y.as_device_ptr();
            let mut n = out_elems as u32;
            let mut ns = n_splits;
            let mut params: [*mut c_void; 4] = [
                &mut pp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
            ];
            unsafe {
                self.sum_splits_f32
                    .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
            }
        } else {
            self.launch_qmm_split(func, stream, w, xq, xsc, y, k, m, ty.row_bytes(k), batch, 1)
        }
    }

    pub fn qmv_q8_0(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.launch_qmv(&self.qmv_q8_0, stream, w, xq, xsc, y, k, m, HipWType::Q8_0.row_bytes(k), batch)
    }

    pub fn qmv_q4_k(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.launch_qmv(&self.qmv_q4_k, stream, w, xq, xsc, y, k, m, HipWType::Q4K.row_bytes(k), batch)
    }

    pub fn qmm_q8_0(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.launch_qmm_split(&self.qmm_q8_0, stream, w, xq, xsc, y, k, m, HipWType::Q8_0.row_bytes(k), batch, 1)
    }

    pub fn qmm_q4_k(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.launch_qmm_split(&self.qmm_q4_k, stream, w, xq, xsc, y, k, m, HipWType::Q4K.row_bytes(k), batch, 1)
    }

    pub fn qmm_q4_k_g256(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        self.launch_qmm_nosplit(&self.qmm_q4_k_g256, stream, w, xq, xsc, y, k, m, HipWType::Q4K.row_bytes(k), batch)
    }

    fn launch_qmv_float_exact(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut params: [*mut c_void; 5] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(4), 1, 1), (32, 4, 1), 0, &mut params) }
    }

    fn launch_qmv_bf16_wg(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut params: [*mut c_void; 5] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Direct exact-path BF16 launch for tests/benchmarks (ignores `OCAK_HIP_QMV_BF16_WG`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmv_bf16_exact(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        match batch {
            1 => self.launch_qmv_float_exact(&self.qmv1_bf16, stream, w, x, y, k, m),
            2 => self.launch_qmv_float_exact(&self.qmv2_bf16, stream, w, x, y, k, m),
            3 => self.launch_qmv_float_exact(&self.qmv3_bf16, stream, w, x, y, k, m),
            4..=8 => self.launch_qmv_float_exact(&self.qmv_float_wide[10 + (batch - 4) as usize], stream, w, x, y, k, m),
            _ => Err(HipError::InvalidArg(format!("qmv_bf16_exact invalid batch={batch}"))),
        }
    }

    /// Direct wide-BF16 launch for tests/benchmarks (batch 1..4, k % 8 == 0).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmv_bf16_wide(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if !(1..=4).contains(&batch) || !k.is_multiple_of(8) {
            return Err(HipError::InvalidArg(format!("qmv_bf16_wide invalid batch={batch} k={k}")));
        }
        self.launch_qmv_bf16_wg(&self.qmv_bf16_wg[(batch - 1) as usize], stream, w, x, y, k, m)
    }

    /// The generic float matvec (runtime batch loop): what `qmv` used for 4 to 8 rows before the unrolled kernels, kept
    /// as the reference those are tested against (bit-identical results).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_float_reference(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let f = match ty {
            HipWType::F32 => &self.qmv_f32,
            HipWType::F16 => &self.qmv_f16,
            HipWType::BF16 => &self.qmv_bf16,
            _ => return Err(HipError::InvalidArg(format!("{ty:?} is not a float type"))),
        };
        self.launch_qmv_float(f, stream, w, x, y, k, m, batch)
    }

    fn launch_qmv_float(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if batch == 0 || batch > 8 {
            return Err(HipError::InvalidArg(format!("qmv batch {batch} must be in 1..=8")));
        }
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut b = batch;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(4), 1, 1), (32, 4, 1), 0, &mut params) }
    }

    /// Explicit float-matmul variant pick for tests: `tiled` selects the BM=64/BN=128/BK=32 kernel
    /// (requires `k % 32 == 0`) over the legacy 32x32 tile.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmm_float_explicit(
        &self,
        ty: HipWType,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
        tiled: bool,
    ) -> Result<(), HipError> {
        match (ty, tiled) {
            (HipWType::F32, true) => self.launch_qmm_float_tiled(&self.qmm_f32_tiled, stream, w, x, y, k, m, batch),
            (HipWType::F32, false) => self.launch_qmm_float(&self.qmm_f32, stream, w, x, y, k, m, batch),
            (HipWType::F16, true) => self.launch_qmm_float_tiled(&self.qmm_f16_tiled, stream, w, x, y, k, m, batch),
            (HipWType::F16, false) => self.launch_qmm_float(&self.qmm_f16, stream, w, x, y, k, m, batch),
            (HipWType::BF16, true) => self.launch_qmm_float_tiled(&self.qmm_bf16_tiled, stream, w, x, y, k, m, batch),
            (HipWType::BF16, false) => self.launch_qmm_float(&self.qmm_bf16, stream, w, x, y, k, m, batch),
            _ => Err(HipError::InvalidArg(format!("qmm_float_explicit: unsupported {ty:?}"))),
        }
    }

    fn launch_qmm_float_tiled(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut b = batch;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(64), batch.div_ceil(128), 1), (256, 1, 1), 0, &mut params) }
    }

    fn launch_qmm_float(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut b = batch;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(32), batch.div_ceil(32), 1), (16, 16, 1), 0, &mut params) }
    }

    fn launch_qmv1(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut rb = row_bytes;
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(4), 1, 1), (32, 4, 1), 0, &mut params) }
    }

    fn launch_qmv_b_sw(
        &self,
        func: &HipFunction,
        group: u32,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut rb = row_bytes;
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
        ];
        let rows_per_block = 128 / group;
        unsafe { func.launch(stream, (m.div_ceil(rows_per_block), 1, 1), (32, 4, 1), 0, &mut params) }
    }

    fn launch_qmv_batch(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
    ) -> Result<(), HipError> {
        let rows = qmv_batch_rows();
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut rb = row_bytes;
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(rows), 1, 1), (32, rows, 1), 0, &mut params) }
    }

    fn launch_qmv(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if batch == 0 || batch > 8 {
            return Err(HipError::InvalidArg(format!("qmv batch {batch} must be in 1..=8")));
        }
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut rb = row_bytes;
        let mut b = batch;
        let mut params: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(4), 1, 1), (32, 4, 1), 0, &mut params) }
    }

    fn launch_qmm_nosplit(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut rb = row_bytes;
        let mut b = batch;
        let mut params: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let gx = m.div_ceil(64);
        let gy = batch.div_ceil(128);
        unsafe { func.launch(stream, (gx, gy, 1), (256, 1, 1), 0, &mut params) }
    }

    fn launch_qmm_split(
        &self,
        func: &HipFunction,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
        batch: u32,
        n_splits: u32,
    ) -> Result<(), HipError> {
        let kblocks = k / 32;
        let kbchunk = kblocks.div_ceil(n_splits);
        let split_stride = if n_splits > 1 { batch * m } else { 0 };
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut k = k;
        let mut m = m;
        let mut rb = row_bytes;
        let mut b = batch;
        let mut kc = kbchunk;
        let mut ss = split_stride;
        let mut params: [*mut c_void; 10] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
        ];
        let gx = m.div_ceil(64);
        let gy = batch.div_ceil(128);
        unsafe { func.launch(stream, (gx, gy, n_splits), (256, 1, 1), 0, &mut params) }
    }
}
