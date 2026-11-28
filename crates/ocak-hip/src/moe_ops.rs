//! HIP C++ kernels for MoE routing, indexed/grouped expert matmuls, `xing4_0` (MLA +
//! Hyper-Connections), and `inkling2_loop` (depth-mixing, dynamic conv, clipped attention, SiTU).
use crate::ffi::HipError;
use crate::kernels::HipWType;
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use std::ffi::c_void;
use std::sync::Arc;

const MOE_OPS_SRC: &str = r#"
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char i8;
typedef int i32;
typedef unsigned long long u64;

struct __align__(16) f32x4 { float x, y, z, w; };

__device__ __forceinline__ i32 sdot4(u32 a, u32 b, i32 acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

__device__ __forceinline__ i32 sdot4_zero(u32 a, u32 b) {
    return __builtin_amdgcn_sdot4(a, b, 0, false);
}

__device__ __forceinline__ u32 sub_bytes(u32 x, u32 sub) {
    u32 lo = (x & 0x7F7F7F7Fu) + 0x80808080u - (sub & 0x7F7F7F7Fu);
    return (lo & 0x7F7F7F7Fu) | ((lo ^ x ^ sub ^ 0x80808080u) & 0x80808080u);
}

__device__ __forceinline__ u32 apply_signs4(u32 g, u32 sg) {
    u32 b0 = g & 0xFFu;
    u32 b1 = (g >> 8) & 0xFFu;
    u32 b2 = (g >> 16) & 0xFFu;
    u32 b3 = (g >> 24) & 0xFFu;
    if (sg & 1u) b0 = (0u - b0) & 0xFFu;
    if (sg & 2u) b1 = (0u - b1) & 0xFFu;
    if (sg & 4u) b2 = (0u - b2) & 0xFFu;
    if (sg & 8u) b3 = (0u - b3) & 0xFFu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ u32 pack4_fp4_u8(u32 nibs) {
    static const i8 LUT[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    u32 b0 = (u32)(u8)LUT[nibs & 15u];
    u32 b1 = (u32)(u8)LUT[(nibs >> 8) & 15u];
    u32 b2 = (u32)(u8)LUT[(nibs >> 16) & 15u];
    u32 b3 = (u32)(u8)LUT[(nibs >> 24) & 15u];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ u32 load_u32_u8(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

__device__ __forceinline__ float f16_to_f32(u16 h) {
    u32 s = ((u32)(h & 0x8000u)) << 16;
    u32 e = (h >> 10) & 0x1Fu;
    u32 m = h & 0x03FFu;
    u32 f;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            e = 1u;
            while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(f);
}

__device__ __forceinline__ u16 f32_to_f16(float x) {
    u32 f = __float_as_uint(x);
    u32 s = (f >> 16) & 0x8000u;
    i32 e = (i32)((f >> 23) & 0xFFu) - 127 + 15;
    u32 m = f & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (u16)s;
        m |= 0x00800000u;
        u32 sh = (u32)(14 - e);
        return (u16)(s | ((m + (1u << (sh - 1u))) >> sh));
    }
    if (e >= 31) return (u16)(s | 0x7C00u);
    return (u16)(s | ((u32)e << 10) | ((m + 0x00001000u) >> 13));
}

__device__ __forceinline__ float f16at_u8(const u8* p, u32 off) {
    u16 h = (u16)p[off] | ((u16)p[off + 1u] << 8);
    return f16_to_f32(h);
}

__device__ __forceinline__ u32 pack_f16x2(float a, float b) {
    return (u32)f32_to_f16(a) | ((u32)f32_to_f16(b) << 16);
}

// Unified single-element dequantizer supporting all 23 GGUF weight formats (matches HipWType::code()).
__device__ __forceinline__ float dequant_elem_any(
    const u8* __restrict__ row,
    const u32* __restrict__ tbl,
    u32 col,
    u32 wtype
) {
    if (wtype == 0u) {
        return ((const float*)row)[col];
    } else if (wtype == 1u) {
        return f16at_u8(row, col * 2u);
    } else if (wtype == 2u) {
        // Q4_0: 18 bytes / 32
        u32 b = (col >> 5) * 18u, l = col & 31u;
        u8 q = row[b + 2u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return f16at_u8(row, b) * (float)((i32)nib - 8);
    } else if (wtype == 3u) {
        // Q8_0: 34 bytes / 32
        u32 b = (col >> 5) * 34u;
        return f16at_u8(row, b) * (float)(i8)row[b + 2u + (col & 31u)];
    } else if (wtype == 4u) {
        // Q4_K: 144 bytes / 256
        u32 b = (col >> 8) * 144u, j = (col >> 5) & 7u, l = col & 31u;
        u32 sc, m;
        if (j < 4u) { sc = row[b + 4u + j] & 63u; m = row[b + 8u + j] & 63u; }
        else {
            u32 b2 = row[b + 12u + (j - 4u)];
            sc = (b2 & 0xFu) | (((row[b + 4u + (j - 4u)] >> 6) & 3u) << 4);
            m  = (b2 >> 4)   | (((row[b + 8u + (j - 4u)] >> 6) & 3u) << 4);
        }
        u8 q = row[b + 16u + (j >> 1) * 32u + l];
        u32 nib = ((j & 1u) == 0u) ? (q & 0xFu) : (q >> 4);
        return f16at_u8(row, b) * (float)sc * (float)nib - f16at_u8(row, b + 2u) * (float)m;
    } else if (wtype == 5u) {
        // Q5_K: 176 bytes / 256
        u32 b = (col >> 8) * 176u, j = (col >> 5) & 7u, l = col & 31u;
        u32 sc, m;
        if (j < 4u) { sc = row[b + 4u + j] & 63u; m = row[b + 8u + j] & 63u; }
        else {
            u32 b2 = row[b + 12u + (j - 4u)];
            sc = (b2 & 0xFu) | (((row[b + 4u + (j - 4u)] >> 6) & 3u) << 4);
            m  = (b2 >> 4)   | (((row[b + 8u + (j - 4u)] >> 6) & 3u) << 4);
        }
        u8 q = row[b + 48u + (j >> 1) * 32u + l];
        u32 lo = ((j & 1u) == 0u) ? (q & 0xFu) : (q >> 4);
        u32 hi = ((row[b + 16u + l] >> j) & 1u) << 4;
        return f16at_u8(row, b) * (float)sc * (float)(lo | hi) - f16at_u8(row, b + 2u) * (float)m;
    } else if (wtype == 6u) {
        // Q6_K: 210 bytes / 256
        u32 b = (col >> 8) * 210u, n = col & 255u, half_ = n >> 7, g = (n >> 5) & 3u, l = n & 31u;
        u32 lo = (row[b + half_ * 64u + (g & 1u) * 32u + l] >> ((g >> 1) * 4u)) & 0xFu;
        u32 hi = (row[b + 128u + half_ * 32u + l] >> (g * 2u)) & 3u;
        i8 sc = (i8)row[b + 192u + half_ * 8u + (l >> 4) + 2u * g];
        return f16at_u8(row, b + 208u) * (float)sc * (float)((i32)(lo | (hi << 4)) - 32);
    } else if (wtype == 7u) {
        // Q2_K: 84 bytes / 256
        u32 b = (col >> 8) * 84u, n = col & 255u, half_ = n >> 7, g = (n >> 5) & 3u, l = n & 31u;
        u8 sc = row[b + half_ * 8u + 2u * g + (l >> 4)];
        u32 q = (row[b + 16u + half_ * 32u + l] >> (2u * g)) & 3u;
        return f16at_u8(row, b + 80u) * (float)(sc & 0xFu) * (float)q - f16at_u8(row, b + 82u) * (float)(sc >> 4);
    } else if (wtype == 8u) {
        // Q3_K: 110 bytes / 256
        u32 b = (col >> 8) * 110u, n = col & 255u, half_ = n >> 7, g = (n >> 5) & 3u, l = n & 31u;
        u32 is = half_ * 8u + 2u * g + (l >> 4);
        u32 lo4 = (row[b + 96u + (is & 7u)] >> (4u * (is >> 3))) & 0xFu;
        u32 hi2 = (row[b + 104u + (is & 3u)] >> (2u * (is >> 2))) & 3u;
        float d = f16at_u8(row, b + 108u) * (float)((i32)(lo4 | (hi2 << 4)) - 32);
        u32 qlo = (row[b + 32u + half_ * 32u + l] >> (2u * g)) & 3u;
        u32 qhi = (row[b + l] >> (half_ * 4u + g)) & 1u;
        return d * (float)((i32)(qlo | (qhi << 2)) - 4);
    } else if (wtype == 9u) {
        // IQ1_S: 50 bytes / 256
        u32 b = (col >> 8) * 50u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 qh = (u32)row[b + 34u + ib * 2u] | ((u32)row[b + 35u + ib * 2u] << 8);
        float dl = f16at_u8(row, b) * (float)(2u * ((qh >> 12) & 7u) + 1u);
        float delta = ((qh & 0x8000u) != 0u) ? -0.125f : 0.125f;
        u32 idx = (u32)row[b + 2u + ib * 4u + l] | (((qh >> (3u * l)) & 7u) << 8);
        u32 gword = tbl[4496u + idx * 2u + (j >> 2)];
        i8 gv = (i8)((gword >> (8u * (j & 3u))) & 0xFFu);
        return dl * ((float)gv + delta);
    } else if (wtype == 10u) {
        // IQ1_M: 56 bytes / 256
        u32 b = (col >> 8) * 56u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 sc0 = (u32)row[b + 48u] | ((u32)row[b + 49u] << 8);
        u32 sc1 = (u32)row[b + 50u] | ((u32)row[b + 51u] << 8);
        u32 sc2 = (u32)row[b + 52u] | ((u32)row[b + 53u] << 8);
        u32 sc3 = (u32)row[b + 54u] | ((u32)row[b + 55u] << 8);
        u16 dbits = (u16)(((sc0 >> 12) & 0xFu) | (((sc1 >> 12) & 0xFu) << 4) | (((sc2 >> 12) & 0xFu) << 8) | (((sc3 >> 12) & 0xFu) << 12));
        u32 sc = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
        u32 sh = (ib & 1u) * 6u + (l >> 1) * 3u;
        float dl = f16_to_f32(dbits) * (float)(2u * ((sc >> sh) & 7u) + 1u);
        u32 qhb = row[b + 32u + ib * 2u + (l >> 1)];
        u32 qh = ((l & 1u) == 0u) ? (qhb & 0xFu) : (qhb >> 4);
        float delta = ((qh & 8u) != 0u) ? -0.125f : 0.125f;
        u32 idx = (u32)row[b + ib * 4u + l] | ((qh & 7u) << 8);
        u32 gword = tbl[4496u + idx * 2u + (j >> 2)];
        i8 gv = (i8)((gword >> (8u * (j & 3u))) & 0xFFu);
        return dl * ((float)gv + delta);
    } else if (wtype == 11u) {
        // IQ2_XXS: 66 bytes / 256
        u32 b = (col >> 8) * 66u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 o = b + 2u + ib * 8u;
        u32 a1 = (u32)row[o + 4u] | ((u32)row[o + 5u] << 8) | ((u32)row[o + 6u] << 16) | ((u32)row[o + 7u] << 24);
        float dl = f16at_u8(row, b) * (0.5f + (float)(a1 >> 28)) * 0.25f;
        u32 gidx = row[o + l];
        u32 sg = tbl[1792u + ((a1 >> (7u * l)) & 127u)];
        u32 gword = tbl[1936u + gidx * 2u + (j >> 2)];
        u32 gv = (gword >> (8u * (j & 3u))) & 0xFFu;
        return dl * (float)gv * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
    } else if (wtype == 12u) {
        // IQ2_XS: 74 bytes / 256
        u32 b = (col >> 8) * 74u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 o = b + 2u + ib * 8u + l * 2u;
        u32 qq = (u32)row[o] | ((u32)row[o + 1u] << 8);
        u32 sc = row[b + 66u + ib];
        float dl = f16at_u8(row, b) * 0.25f * (0.5f + (float)((l < 2u) ? (sc & 0xFu) : (sc >> 4)));
        u32 gidx = qq & 511u;
        u32 sg = tbl[1792u + (qq >> 9)];
        u32 gword = tbl[gidx * 2u + (j >> 2)];
        u32 gv = (gword >> (8u * (j & 3u))) & 0xFFu;
        return dl * (float)gv * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
    } else if (wtype == 13u) {
        // IQ2_S: 82 bytes / 256
        u32 b = (col >> 8) * 82u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 qhb = row[b + 66u + ib];
        u32 sc = row[b + 74u + ib];
        float dl = f16at_u8(row, b) * 0.25f * (0.5f + (float)((l < 2u) ? (sc & 0xFu) : (sc >> 4)));
        u32 gidx = (u32)row[b + 2u + ib * 4u + l] | ((qhb << (8u - 2u * l)) & 0x300u);
        u32 sg = row[b + 34u + ib * 4u + l];
        u32 gword = tbl[2448u + gidx * 2u + (j >> 2)];
        u32 gv = (gword >> (8u * (j & 3u))) & 0xFFu;
        return dl * (float)gv * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
    } else if (wtype == 14u) {
        // IQ3_XXS: 98 bytes / 256
        u32 b = (col >> 8) * 98u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 ao = b + 66u + ib * 4u;
        u32 aux32 = (u32)row[ao] | ((u32)row[ao + 1u] << 8) | ((u32)row[ao + 2u] << 16) | ((u32)row[ao + 3u] << 24);
        float dl = f16at_u8(row, b) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        u32 sg = tbl[1792u + ((aux32 >> (7u * l)) & 127u)];
        u32 gidx = row[b + 2u + ib * 8u + l * 2u + (j >> 2)];
        u32 gword = tbl[1024u + gidx];
        u32 gv = (gword >> (8u * (j & 3u))) & 0xFFu;
        return dl * (float)gv * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
    } else if (wtype == 15u) {
        // IQ3_S: 110 bytes / 256
        u32 b = (col >> 8) * 110u, sub = col & 255u, ib = sub >> 5, rem = sub & 31u, l = rem >> 3, j = rem & 7u;
        u32 sc = row[b + 106u + (ib >> 1)];
        float db = f16at_u8(row, b) * (float)(1u + 2u * (((ib & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
        u32 qh = row[b + 66u + ib];
        u32 qs_off = b + 2u + ib * 8u;
        u32 sg = row[b + 74u + ib * 4u + l];
        u32 idx = (j < 4u)
            ? ((u32)row[qs_off + 2u * l] | ((qh << (8u - 2u * l)) & 256u))
            : ((u32)row[qs_off + 2u * l + 1u] | ((qh << (7u - 2u * l)) & 256u));
        u32 gv = (tbl[1280u + idx] >> (8u * (j & 3u))) & 0xFFu;
        return db * (float)gv * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
    } else if (wtype == 16u) {
        // IQ4_NL: 18 bytes / 32
        u32 b = (col >> 5) * 18u, l = col & 31u;
        u8 q = row[b + 2u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return f16at_u8(row, b) * (float)(i32)tbl[1920u + nib];
    } else if (wtype == 17u) {
        // IQ4_XS: 136 bytes / 256
        u32 b = (col >> 8) * 136u, ib = (col >> 5) & 7u, l = col & 31u;
        u32 shb = (u32)row[b + 2u] | ((u32)row[b + 3u] << 8);
        u32 sl = row[b + 4u + (ib >> 1)];
        i32 ls = (i32)((sl >> (4u * (ib & 1u))) & 0xFu) | (i32)(((shb >> (2u * ib)) & 3u) << 4);
        u8 q = row[b + 8u + ib * 16u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return f16at_u8(row, b) * (float)(ls - 32) * (float)(i32)tbl[1920u + nib];
    } else if (wtype == 18u) {
        // BF16: 2 bytes / elem
        u32 h = (u32)row[col * 2u] | ((u32)row[col * 2u + 1u] << 8);
        return __uint_as_float(h << 16);
    } else if (wtype == 19u) {
        // NVFP4: 36 bytes / 64
        static const i8 FP4_LUT[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        u32 b = (col >> 6) * 36u, sub = (col >> 4) & 3u, l = col & 15u;
        u8 sx = row[b + sub];
        float d = 0.0f;
        if (sx != 0u && sx != 0x7Fu) {
            i32 e = (i32)((sx >> 3) & 0xFu);
            float m = (float)(sx & 7u);
            d = (e == 0) ? ldexpf(m, -10) : ldexpf(1.0f + m * 0.125f, e - 8);
        }
        u8 qv = row[b + 4u + sub * 8u + (l & 7u)];
        u32 nib = (l < 8u) ? (qv & 0xFu) : (qv >> 4);
        return d * (float)FP4_LUT[nib];
    } else if (wtype == 20u) {
        // Q4_1: 20 bytes / 32
        u32 b = (col >> 5) * 20u, l = col & 31u;
        u8 q = row[b + 4u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return (float)nib * f16at_u8(row, b) + f16at_u8(row, b + 2u);
    } else if (wtype == 21u) {
        // Q5_0: 22 bytes / 32
        u32 b = (col >> 5) * 22u, l = col & 31u;
        u32 qh = (u32)row[b + 2u] | ((u32)row[b + 3u] << 8) | ((u32)row[b + 4u] << 16) | ((u32)row[b + 5u] << 24);
        u8 q = row[b + 6u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return (float)((i32)(nib | (((qh >> l) & 1u) << 4)) - 16) * f16at_u8(row, b);
    } else {
        // Q5_1: 24 bytes / 32
        u32 b = (col >> 5) * 24u, l = col & 31u;
        u32 qh = (u32)row[b + 4u] | ((u32)row[b + 5u] << 8) | ((u32)row[b + 6u] << 16) | ((u32)row[b + 7u] << 24);
        u8 q = row[b + 8u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return (float)(nib | (((qh >> l) & 1u) << 4)) * f16at_u8(row, b) + f16at_u8(row, b + 2u);
    }
}

// ---------------------------------------------------------------------------
// 1. Shared MoE kernels
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void moe_topk_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    u32* __restrict__ ids,
    float* __restrict__ weights,
    u32 n_exp,
    u32 n_used,
    u32 has_bias,
    u32 norm_w,
    float scale
) {
    __shared__ float sb[256];
    __shared__ float sel_p[256];
    u32 b = blockIdx.y;
    u32 e = threadIdx.x;
    u32 lg_off = b * n_exp;
    u32 out_off = b * n_used;
    float p = 0.0f;
    if (e < n_exp) {
        p = 1.0f / (1.0f + expf(-logits[lg_off + e]));
        sb[e] = p + ((has_bias != 0u) ? bias[e] : 0.0f);
    }
    lds_barrier();
    u32 rank = 0xFFFFFFFFu;
    if (e < n_exp) {
        float v = sb[e];
        rank = 0u;
        for (u32 o = 0u; o < n_exp; o++) {
            float u = sb[o];
            rank += (u > v || (u == v && o < e)) ? 1u : 0u;
        }
        if (rank < n_used) {
            ids[out_off + rank] = e;
            sel_p[rank] = p;
        }
    }
    lds_barrier();
    if (rank < n_used) {
        float wsum = 0.0f;
        for (u32 k = 0u; k < n_used; k++) wsum += sel_p[k];
        float mult = (norm_w != 0u) ? (scale / (wsum + 1e-20f)) : scale;
        weights[out_off + rank] = p * mult;
    }
}

extern "C" __global__ __launch_bounds__(256)
void moe_group_u32(
    const u32* __restrict__ ids,
    u32* __restrict__ list,
    u32 n_entries,
    u32 n_groups,
    u32 cap
) {
    __shared__ u32 cnt[256];
    u32 tid = threadIdx.x;
    cnt[tid] = 0u;
    lds_barrier();
    for (u32 i = tid; i < n_entries; i += 256u) {
        u32 e = min(ids[i], n_groups - 1u);
        u32 j = atomicAdd(&cnt[e], 1u);
        list[n_groups + e * cap + j] = i;
    }
    lds_barrier();
    if (tid < n_groups) list[tid] = cnt[tid];
}

extern "C" __global__ __launch_bounds__(256)
void add_scaled_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    u32 a_off,
    u32 b_off,
    u32 n,
    float scale
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) a[a_off + i] = __fmaf_rn(scale, b[b_off + i], a[a_off + i]);
}

extern "C" __global__ __launch_bounds__(256)
void add_scaled_id_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w,
    u32 a_off,
    u32 b_off,
    u32 n,
    u32 slot,
    u32 count,
    u32 overwrite
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    u32 t = blockIdx.y;
    u32 ao = a_off + t * n;
    u32 bo = b_off + t * count * n;
    u32 sl = slot + t * count;
    float acc = (overwrite != 0u) ? 0.0f : a[ao + i];
    for (u32 k = 0u; k < count; k++) {
        acc = __fmaf_rn(w[sl + k], b[bo + k * n + i], acc);
    }
    a[ao + i] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void add_scaled_exp_id_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w,
    const u32* __restrict__ ids,
    const float* __restrict__ dn_sc,
    u32 n,
    u32 slot,
    u32 count,
    u32 overwrite
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    u32 t = blockIdx.y;
    u32 ai = t * n + i;
    float acc = (overwrite != 0u) ? 0.0f : a[ai];
    for (u32 k = 0u; k < count; k++) {
        u32 s = slot + t * count + k;
        acc = __fmaf_rn(w[s] * dn_sc[ids[s]], b[(t * count + k) * n + i], acc);
    }
    a[ai] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void rms_norm_strided_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    u32 x_off,
    u32 x_stride,
    u32 y_off,
    u32 y_stride,
    u32 n,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 row = blockIdx.x;
    const float* xr = x + (u64)x_off + (u64)row * x_stride;
    float* yr = y + (u64)y_off + (u64)row * y_stride;
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = xr[i];
        ss = __fmaf_rn(v, v, ss);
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

// Indexed expert/head matvec across `count` slots (grid.x = m.div_ceil(4), grid.y = count, block = (32, 4, 1)).
extern "C" __global__ __launch_bounds__(128)
void qmv_id_any(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const u32* __restrict__ tbl,
    const u32* __restrict__ ids,
    u32 wtype,
    u32 slot_base,
    u32 x_off,
    u32 y_off,
    u32 k,
    u32 m,
    u32 row_bytes,
    u64 slice_bytes,
    u32 x_stride
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        for (u32 col = tid; col < k; col += 32u) {
            acc = __fmaf_rn(dequant_elem_any(wr, tbl, col, wtype), xr[col], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

__device__ __forceinline__ float ue4m3_f32(u8 sx) {
    if (sx == 0u || sx == 0x7Fu) return 0.0f;
    i32 e = (i32)((sx >> 3) & 0xFu);
    float m = (float)(sx & 7u);
    return (e == 0) ? ldexpf(m, -10) : ldexpf(1.0f + m * 0.125f, e - 8);
}

// Fast coalesced 8-weight/lane (256 weights/warp) indexed matvec for NVFP4 (Inkling MoE experts).
extern "C" __global__ __launch_bounds__(128)
void qmv_id_nvfp4(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    static const float FP4_F[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes);
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            u32 bw = (k0 >> 6) * 9u;
            u32 sub = (k0 >> 4) & 3u;
            u32 sh = ((k0 >> 3) & 1u) * 4u;
            u32 scales = w32[bw];
            float d = ue4m3_f32((u8)((scales >> (sub * 8u)) & 0xFFu));
            u32 v0 = (w32[bw + 1u + sub * 2u] >> sh) & 0x0F0F0F0Fu;
            u32 v1 = (w32[bw + 2u + sub * 2u] >> sh) & 0x0F0F0F0Fu;
            const float* xp = xr + k0;
            float t = FP4_F[v0 & 15u] * xp[0];
            t = __fmaf_rn(FP4_F[(v0 >> 8) & 15u], xp[1], t);
            t = __fmaf_rn(FP4_F[(v0 >> 16) & 15u], xp[2], t);
            t = __fmaf_rn(FP4_F[(v0 >> 24) & 15u], xp[3], t);
            t = __fmaf_rn(FP4_F[v1 & 15u], xp[4], t);
            t = __fmaf_rn(FP4_F[(v1 >> 8) & 15u], xp[5], t);
            t = __fmaf_rn(FP4_F[(v1 >> 16) & 15u], xp[6], t);
            t = __fmaf_rn(FP4_F[(v1 >> 24) & 15u], xp[7], t);
            acc = __fmaf_rn(d, t, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// Fast coalesced 8-weight/lane (1 super-block/warp) indexed matvec for IQ3_XXS (Xing4.0-IQ3_XXS).
extern "C" __global__ __launch_bounds__(128)
void qmv_id_iq3_xxs(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const u32* __restrict__ tbl,
    const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        u32 ib = tid >> 2;
        u32 l = tid & 3u;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 8) * 98u;
            u32 ao = 66u + ib * 4u;
            u32 aux32 = (u32)bp[ao] | ((u32)bp[ao + 1u] << 8) | ((u32)bp[ao + 2u] << 16) | ((u32)bp[ao + 3u] << 24);
            float dl = f16at_u8(bp, 0u) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            u32 sg = tbl[1792u + ((aux32 >> (7u * l)) & 127u)];
            const u8* qs = bp + 2u + ib * 8u + l * 2u;
            u32 g0 = tbl[1024u + qs[0]];
            u32 g1 = tbl[1024u + qs[1]];
            const float* xp = xr + k0;
            float t = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                float v0 = (float)((g0 >> (8u * j)) & 0xFFu) * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
                float v1 = (float)((g1 >> (8u * j)) & 0xFFu) * (((sg & (1u << (j + 4u))) != 0u) ? -1.0f : 1.0f);
                t = __fmaf_rn(v0, xp[j], __fmaf_rn(v1, xp[j + 4u], t));
            }
            acc = __fmaf_rn(dl, t, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// Fast coalesced 8-weight/lane (1 super-block/warp) indexed matvec for IQ3_S (Xing4.0-IQ3_M).
extern "C" __global__ __launch_bounds__(128)
void qmv_id_iq3_s(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const u32* __restrict__ tbl,
    const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        u32 ib = tid >> 2;
        u32 l = tid & 3u;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 8) * 110u;
            u32 sc = bp[106u + (ib >> 1)];
            float db = f16at_u8(bp, 0u) * (float)(1u + 2u * (((ib & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
            u32 qh = bp[66u + ib];
            const u8* qs = bp + 2u + ib * 8u;
            u32 sg = bp[74u + ib * 4u + l];
            u32 i0 = (u32)qs[2u * l] | ((qh << (8u - 2u * l)) & 256u);
            u32 i1 = (u32)qs[2u * l + 1u] | ((qh << (7u - 2u * l)) & 256u);
            u32 g0 = tbl[1280u + i0];
            u32 g1 = tbl[1280u + i1];
            const float* xp = xr + k0;
            float t = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                float v0 = (float)((g0 >> (8u * j)) & 0xFFu) * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
                float v1 = (float)((g1 >> (8u * j)) & 0xFFu) * (((sg & (1u << (j + 4u))) != 0u) ? -1.0f : 1.0f);
                t = __fmaf_rn(v0, xp[j], __fmaf_rn(v1, xp[j + 4u], t));
            }
            acc = __fmaf_rn(db, t, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// Fast coalesced 8-weight/lane (1 super-block/warp) indexed matvec for Q4_K / Q6_K / Q8_0.
extern "C" __global__ __launch_bounds__(128)
void qmv_id_q4_k(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        u32 j = tid >> 2;
        u32 l0 = (tid & 3u) * 8u;
        u32 sh = (j & 1u) * 4u;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 8) * 144u;
            u32 sc, mn;
            if (j < 4u) { sc = bp[4u + j] & 63u; mn = bp[8u + j] & 63u; }
            else {
                u32 b2 = bp[12u + (j - 4u)];
                sc = (b2 & 0xFu) | (((bp[4u + (j - 4u)] >> 6) & 3u) << 4);
                mn = (b2 >> 4)   | (((bp[8u + (j - 4u)] >> 6) & 3u) << 4);
            }
            float d = f16at_u8(bp, 0u) * (float)sc;
            float dm = f16at_u8(bp, 2u) * (float)mn;
            const u8* qp = bp + 16u + (j >> 1) * 32u + l0;
            const float* xp = xr + k0;
            float s_q = 0.0f, s_x = 0.0f;
            #pragma unroll
            for (u32 l = 0u; l < 8u; l++) {
                float xv = xp[l];
                s_q = __fmaf_rn((float)((qp[l] >> sh) & 0xFu), xv, s_q);
                s_x += xv;
            }
            acc = __fmaf_rn(d, s_q, __fmaf_rn(-dm, s_x, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

extern "C" __global__ __launch_bounds__(128)
void qmv_id_q8_0(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        u32 l0 = (tid & 3u) * 8u;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 5) * 34u;
            float d = f16at_u8(bp, 0u);
            const i8* qp = (const i8*)(bp + 2u + l0);
            const float* xp = xr + k0;
            float s_q = 0.0f;
            #pragma unroll
            for (u32 l = 0u; l < 8u; l++) s_q = __fmaf_rn((float)qp[l], xp[l], s_q);
            acc = __fmaf_rn(d, s_q, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

extern "C" __global__ __launch_bounds__(128)
void qmv_id_q6_k(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        u32 half_ = tid >> 4;
        u32 g = (tid >> 2) & 3u;
        u32 l0 = (tid & 3u) * 8u;
        u32 sl = (g >> 1) * 4u, sh = g * 2u;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 8) * 210u;
            float d = f16at_u8(bp, 208u) * (float)(i8)bp[192u + half_ * 8u + 2u * g + (l0 >> 4)];
            const u8* ql = bp + half_ * 64u + (g & 1u) * 32u + l0;
            const u8* qh = bp + 128u + half_ * 32u + l0;
            const float* xp = xr + k0;
            float s0 = 0.0f;
            #pragma unroll
            for (u32 l = 0u; l < 8u; l++) {
                i32 q = (i32)(((ql[l] >> sl) & 0xFu) | (((qh[l] >> sh) & 3u) << 4)) - 32;
                s0 = __fmaf_rn((float)q, xp[l], s0);
            }
            acc = __fmaf_rn(d, s0, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// Grouped tiled matmul across `n_groups` (MLA per-head when use_list == 0, MoE expert buckets when use_list == 1).
// Grid: (m.div_ceil(32), n_groups, cols.div_ceil(32)), Block: (16, 16, 1).
extern "C" __global__ __launch_bounds__(256)
void qmm_grouped_any(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const u32* __restrict__ tbl,
    const u32* __restrict__ list,
    u32 wtype,
    u32 x_off,
    u32 y_off,
    u32 k,
    u32 m,
    u32 row_bytes,
    u32 x_stride,
    u32 x_div,
    u64 slice_bytes,
    u32 n_groups,
    u32 cols,
    u32 use_list,
    u32 cap
) {
    __shared__ float ws[16][32];
    __shared__ float xs[16][32];
    u32 g = blockIdx.y;
    u32 col0 = blockIdx.z * 32u;
    u32 cnt = (use_list != 0u) ? list[g] : cols;
    if (col0 >= cnt) return;

    u32 tx = threadIdx.x;
    u32 ty = threadIdx.y;
    u32 row0 = blockIdx.x * 32u;
    const u8* wg = w + (u64)g * slice_bytes;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    for (u32 k0 = 0u; k0 < k; k0 += 16u) {
        for (u32 p = 0u; p < 2u; p++) {
            u32 r = row0 + ty * 2u + p;
            ws[tx][ty * 2u + p] = (r < m && k0 + tx < k)
                ? dequant_elem_any(wg + (u64)r * row_bytes, tbl, k0 + tx, wtype)
                : 0.0f;
            u32 c = col0 + ty * 2u + p;
            float xv = 0.0f;
            if (c < cnt && k0 + tx < k) {
                u32 entry = (use_list != 0u) ? list[n_groups + g * cap + c] : (c * n_groups + g);
                u32 xrow = entry / x_div;
                xv = x[(u64)x_off + (u64)xrow * x_stride + k0 + tx];
            }
            xs[tx][ty * 2u + p] = xv;
        }
        lds_barrier();
        #pragma unroll
        for (u32 kk = 0u; kk < 16u; kk++) {
            float w0 = ws[kk][tx * 2u], w1 = ws[kk][tx * 2u + 1u];
            float x0 = xs[kk][ty * 2u], x1 = xs[kk][ty * 2u + 1u];
            acc[0][0] = __fmaf_rn(w0, x0, acc[0][0]); acc[0][1] = __fmaf_rn(w1, x0, acc[0][1]);
            acc[1][0] = __fmaf_rn(w0, x1, acc[1][0]); acc[1][1] = __fmaf_rn(w1, x1, acc[1][1]);
        }
        lds_barrier();
    }
    for (u32 j = 0u; j < 2u; j++) {
        u32 c = col0 + ty * 2u + j;
        if (c < cnt) {
            u32 entry = (use_list != 0u) ? list[n_groups + g * cap + c] : (c * n_groups + g);
            for (u32 i = 0u; i < 2u; i++) {
                u32 r = row0 + tx * 2u + i;
                if (r < m) y[(u64)y_off + (u64)entry * m + r] = acc[j][i];
            }
        }
    }
}

// Fast int8-dot (sdot4) 8-weight unpackers for grouped prefill & indexed decode.
__device__ __forceinline__ void dqi8_moe_nvfp4(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    (void)tbl;
    const u32* w32 = (const u32*)wr;
    u32 bw = (k0 >> 6) * 9u;
    u32 sub = (k0 >> 4) & 3u;
    u32 sh = ((k0 >> 3) & 1u) * 4u;
    u32 scales = w32[bw];
    d = ue4m3_f32((u8)((scales >> (sub * 8u)) & 0xFFu));
    u32 v0 = (w32[bw + 1u + sub * 2u] >> sh) & 0x0F0F0F0Fu;
    u32 v1 = (w32[bw + 2u + sub * 2u] >> sh) & 0x0F0F0F0Fu;
    q0 = pack4_fp4_u8(v0);
    q1 = pack4_fp4_u8(v1);
}

__device__ __forceinline__ void dqi8_moe_iq3_xxs(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    const u8* bp = wr + (k0 >> 8) * 98u;
    u32 ib = (k0 >> 5) & 7u;
    u32 l = (k0 >> 3) & 3u;
    u32 aux32 = load_u32_u8(bp + 66u + ib * 4u);
    d = f16at_u8(bp, 0u) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    u32 sg = tbl[1792u + ((aux32 >> (7u * l)) & 127u)];
    const u8* qs = bp + 2u + ib * 8u + l * 2u;
    q0 = apply_signs4(tbl[1024u + qs[0]], sg);
    q1 = apply_signs4(tbl[1024u + qs[1]], sg >> 4);
}

__device__ __forceinline__ void dqi8_moe_iq3_s(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    const u8* bp = wr + (k0 >> 8) * 110u;
    u32 ib = (k0 >> 5) & 7u;
    u32 l = (k0 >> 3) & 3u;
    u32 sc = bp[106u + (ib >> 1)];
    d = f16at_u8(bp, 0u) * (float)(1u + 2u * (((ib & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
    u32 qh = bp[66u + ib];
    const u8* qs = bp + 2u + ib * 8u;
    u32 sg = bp[74u + ib * 4u + l];
    u32 i0 = (u32)qs[2u * l] | ((qh << (8u - 2u * l)) & 256u);
    u32 i1 = (u32)qs[2u * l + 1u] | ((qh << (7u - 2u * l)) & 256u);
    q0 = apply_signs4(tbl[1280u + i0], sg);
    q1 = apply_signs4(tbl[1280u + i1], sg >> 4);
}

__device__ __forceinline__ void dqi8_moe_q8_0(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    (void)tbl;
    const u8* bp = wr + (k0 >> 5) * 34u;
    u32 l = k0 & 31u;
    d = f16at_u8(bp, 0u);
    q0 = load_u32_u8(bp + 2u + l);
    q1 = load_u32_u8(bp + 6u + l);
}

__device__ __forceinline__ void dqi8_moe_q6_k(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    (void)tbl;
    const u8* bp = wr + (k0 >> 8) * 210u;
    u32 n = k0 & 255u;
    u32 half_ = n >> 7;
    u32 g = (n >> 5) & 3u;
    u32 l = n & 31u;
    d = f16at_u8(bp, 208u) * (float)(i8)bp[192u + half_ * 8u + 2u * g + (l >> 4)];
    u32 sl = (g >> 1) * 4u, sh = g * 2u;
    const u8* ql = bp + half_ * 64u + (g & 1u) * 32u + l;
    const u8* qh = bp + 128u + half_ * 32u + l;
    u32 u0 = ((load_u32_u8(ql) >> sl) & 0x0F0F0F0Fu) | (((load_u32_u8(qh) >> sh) & 0x03030303u) << 4);
    u32 u1 = ((load_u32_u8(ql + 4u) >> sl) & 0x0F0F0F0Fu) | (((load_u32_u8(qh + 4u) >> sh) & 0x03030303u) << 4);
    q0 = sub_bytes(u0, 0x20202020u);
    q1 = sub_bytes(u1, 0x20202020u);
}

__device__ __forceinline__ void dqi8_moe_q4_k(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    (void)tbl;
    const u8* bp = wr + (k0 >> 8) * 144u;
    u32 j = (k0 >> 5) & 7u;
    u32 l = k0 & 31u;
    u32 sc, m;
    if (j < 4u) { sc = bp[4u + j] & 63u; m = bp[8u + j] & 63u; }
    else {
        u32 b2 = bp[12u + (j - 4u)];
        sc = (b2 & 0xFu) | (((bp[4u + (j - 4u)] >> 6) & 3u) << 4);
        m  = (b2 >> 4)   | (((bp[8u + (j - 4u)] >> 6) & 3u) << 4);
    }
    d = f16at_u8(bp, 0u) * (float)sc;
    mn = f16at_u8(bp, 2u) * (float)m;
    u32 sh = (j & 1u) * 4u;
    const u8* qp = bp + 16u + (j >> 1) * 32u + l;
    q0 = (load_u32_u8(qp) >> sh) & 0x0F0F0F0Fu;
    q1 = (load_u32_u8(qp + 4u) >> sh) & 0x0F0F0F0Fu;
}

// Tiled sdot4 grouped prefill matmul: BM=64, BN=32, BK=32, TM=4, TN=2, 256 threads (<4 KB LDS).
// Grid: (m.div_ceil(64), n_groups, cols.div_ceil(32)), Block: (256, 1, 1).
#define DEFINE_QMMG_NOMIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap \
) { \
    __shared__ u32 ws[64 * 8]; \
    __shared__ u32 xs[32 * 8]; \
    __shared__ float wsd[64]; \
    __shared__ float xsd[32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 lid = threadIdx.x; \
    u32 row0 = blockIdx.x * 64u; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    const u8* wg = w + (u64)g * slice_bytes; \
    const u8* wr = wg + (u64)min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 3; u32 x_word = lid & 7u; \
    u32 kblocks = k >> 5; \
    u32 c_clamped = min(col0 + x_col, cnt - 1u); \
    u32 entry_ld = (use_list != 0u) ? list[n_groups + g * cap + c_clamped] : (c_clamped * n_groups + g); \
    u32 xblk0 = (entry_ld / x_div) * kblocks; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    for (u32 kb = 0u; kb < kblocks; kb++) { \
        u32 q0, q1; float pd; \
        UNPACK(wr, tbl, (kb << 5) + ld_part * 8u, q0, q1, pd); \
        ws[ld_row * 8u + ld_part * 2u] = q0; \
        ws[ld_row * 8u + ld_part * 2u + 1u] = q1; \
        if (ld_part == 0u) wsd[ld_row] = pd; \
        xs[x_col * 8u + x_word] = xq[(xblk0 + kb) * 8u + x_word]; \
        if (x_word == 0u) xsd[x_col] = xsc[xblk0 + kb].x; \
        lds_barrier(); \
        i32 ia[2][4]; \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 2u; j++) { \
            const u32* xp = &xs[(ty * 2u + j) * 8u]; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                const u32* wp = &ws[(tx * 4u + i) * 8u]; \
                i32 s = sdot4_zero(wp[0], xp[0]); \
                s = sdot4(wp[1], xp[1], s); s = sdot4(wp[2], xp[2], s); s = sdot4(wp[3], xp[3], s); \
                s = sdot4(wp[4], xp[4], s); s = sdot4(wp[5], xp[5], s); s = sdot4(wp[6], xp[6], s); \
                ia[j][i] = sdot4(wp[7], xp[7], s); \
            } \
        } \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 2u; j++) { \
            float dx = xsd[ty * 2u + j]; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) acc[j][i] = __fmaf_rn(wsd[tx * 4u + i] * dx, (float)ia[j][i], acc[j][i]); \
        } \
        lds_barrier(); \
    } \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) { \
        u32 c = col0 + ty * 2u + j; \
        if (c < cnt) { \
            u32 entry = (use_list != 0u) ? list[n_groups + g * cap + c] : (c * n_groups + g); \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                u32 r = row0 + tx * 4u + i; \
                if (r < m) y[(u64)y_off + (u64)entry * m + r] = acc[j][i]; \
            } \
        } \
    } \
}

#define DEFINE_QMMG_S16(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap \
) { \
    __shared__ u32 ws[64 * 8]; \
    __shared__ u32 xs[32 * 8]; \
    __shared__ float wsd[2 * 64]; \
    __shared__ float xsd[32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 lid = threadIdx.x; \
    u32 row0 = blockIdx.x * 64u; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    const u8* wg = w + (u64)g * slice_bytes; \
    const u8* wr = wg + (u64)min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 3; u32 x_word = lid & 7u; \
    u32 kblocks = k >> 5; \
    u32 c_clamped = min(col0 + x_col, cnt - 1u); \
    u32 entry_ld = (use_list != 0u) ? list[n_groups + g * cap + c_clamped] : (c_clamped * n_groups + g); \
    u32 xblk0 = (entry_ld / x_div) * kblocks; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    for (u32 kb = 0u; kb < kblocks; kb++) { \
        u32 q0, q1; float pd; \
        UNPACK(wr, tbl, (kb << 5) + ld_part * 8u, q0, q1, pd); \
        ws[ld_row * 8u + ld_part * 2u] = q0; \
        ws[ld_row * 8u + ld_part * 2u + 1u] = q1; \
        if ((ld_part & 1u) == 0u) wsd[(ld_part >> 1) * 64u + ld_row] = pd; \
        xs[x_col * 8u + x_word] = xq[(xblk0 + kb) * 8u + x_word]; \
        if (x_word == 0u) xsd[x_col] = xsc[xblk0 + kb].x; \
        lds_barrier(); \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 2u; j++) { \
            const u32* xp = &xs[(ty * 2u + j) * 8u]; \
            float dx = xsd[ty * 2u + j]; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                const u32* wp = &ws[(tx * 4u + i) * 8u]; \
                i32 s0 = sdot4_zero(wp[0], xp[0]); \
                s0 = sdot4(wp[1], xp[1], s0); s0 = sdot4(wp[2], xp[2], s0); s0 = sdot4(wp[3], xp[3], s0); \
                i32 s1 = sdot4_zero(wp[4], xp[4]); \
                s1 = sdot4(wp[5], xp[5], s1); s1 = sdot4(wp[6], xp[6], s1); s1 = sdot4(wp[7], xp[7], s1); \
                float d0 = wsd[tx * 4u + i], d1 = wsd[64u + tx * 4u + i]; \
                acc[j][i] = __fmaf_rn(dx, __fmaf_rn(d0, (float)s0, d1 * (float)s1), acc[j][i]); \
            } \
        } \
        lds_barrier(); \
    } \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) { \
        u32 c = col0 + ty * 2u + j; \
        if (c < cnt) { \
            u32 entry = (use_list != 0u) ? list[n_groups + g * cap + c] : (c * n_groups + g); \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                u32 r = row0 + tx * 4u + i; \
                if (r < m) y[(u64)y_off + (u64)entry * m + r] = acc[j][i]; \
            } \
        } \
    } \
}

#define DEFINE_QMMG_MIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap \
) { \
    __shared__ u32 ws[64 * 8]; \
    __shared__ u32 xs[32 * 8]; \
    __shared__ float wsd[64]; \
    __shared__ float wsm[64]; \
    __shared__ float xsd[32]; \
    __shared__ float xsm[32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 lid = threadIdx.x; \
    u32 row0 = blockIdx.x * 64u; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    const u8* wg = w + (u64)g * slice_bytes; \
    const u8* wr = wg + (u64)min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 3; u32 x_word = lid & 7u; \
    u32 kblocks = k >> 5; \
    u32 c_clamped = min(col0 + x_col, cnt - 1u); \
    u32 entry_ld = (use_list != 0u) ? list[n_groups + g * cap + c_clamped] : (c_clamped * n_groups + g); \
    u32 xblk0 = (entry_ld / x_div) * kblocks; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    for (u32 kb = 0u; kb < kblocks; kb++) { \
        u32 q0, q1; float pd, pm; \
        UNPACK(wr, tbl, (kb << 5) + ld_part * 8u, q0, q1, pd, pm); \
        ws[ld_row * 8u + ld_part * 2u] = q0; \
        ws[ld_row * 8u + ld_part * 2u + 1u] = q1; \
        if (ld_part == 0u) { wsd[ld_row] = pd; wsm[ld_row] = pm; } \
        xs[x_col * 8u + x_word] = xq[(xblk0 + kb) * 8u + x_word]; \
        if (x_word == 0u) { f32x4 sc = xsc[xblk0 + kb]; xsd[x_col] = sc.x; xsm[x_col] = -(sc.y + sc.z); } \
        lds_barrier(); \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 2u; j++) { \
            const u32* xp = &xs[(ty * 2u + j) * 8u]; \
            float dx = xsd[ty * 2u + j], sx = xsm[ty * 2u + j]; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                const u32* wp = &ws[(tx * 4u + i) * 8u]; \
                i32 s = sdot4_zero(wp[0], xp[0]); \
                s = sdot4(wp[1], xp[1], s); s = sdot4(wp[2], xp[2], s); s = sdot4(wp[3], xp[3], s); \
                s = sdot4(wp[4], xp[4], s); s = sdot4(wp[5], xp[5], s); s = sdot4(wp[6], xp[6], s); \
                s = sdot4(wp[7], xp[7], s); \
                acc[j][i] = __fmaf_rn(wsd[tx * 4u + i] * dx, (float)s, __fmaf_rn(wsm[tx * 4u + i], sx, acc[j][i])); \
            } \
        } \
        lds_barrier(); \
    } \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) { \
        u32 c = col0 + ty * 2u + j; \
        if (c < cnt) { \
            u32 entry = (use_list != 0u) ? list[n_groups + g * cap + c] : (c * n_groups + g); \
            _Pragma("unroll") \
            for (u32 i = 0u; i < 4u; i++) { \
                u32 r = row0 + tx * 4u + i; \
                if (r < m) y[(u64)y_off + (u64)entry * m + r] = acc[j][i]; \
            } \
        } \
    } \
}

DEFINE_QMMG_S16(qmmg_nvfp4, dqi8_moe_nvfp4)
DEFINE_QMMG_NOMIN(qmmg_iq3_xxs, dqi8_moe_iq3_xxs)
DEFINE_QMMG_NOMIN(qmmg_iq3_s, dqi8_moe_iq3_s)
DEFINE_QMMG_NOMIN(qmmg_q8_0, dqi8_moe_q8_0)
DEFINE_QMMG_S16(qmmg_q6_k, dqi8_moe_q6_k)
DEFINE_QMMG_MIN(qmmg_q4_k, dqi8_moe_q4_k)

// Fast sdot4 indexed expert matvec (x_stride_blk == 0 -> broadcast Q8 x; x_stride_blk == k/32 -> per-slot Q8 x).
#define DEFINE_QMVID_Q8_NOMIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids, \
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    u32 s = blockIdx.y; \
    float acc = 0.0f; \
    if (row < m) { \
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes; \
        u32 xb0 = s * x_stride_blk; \
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) { \
            u32 q0, q1; float d; \
            UNPACK(wr, tbl, k0, q0, q1, d); \
            u32 blk = k0 >> 5; u32 part = (k0 >> 3) & 3u; \
            u32 xb = xb0 + blk; \
            i32 dot = sdot4_zero(q0, xq[xb * 8u + part * 2u]); \
            dot = sdot4(q1, xq[xb * 8u + part * 2u + 1u], dot); \
            acc = __fmaf_rn(d * xsc[xb].x, (float)dot, acc); \
        } \
    } \
    _Pragma("unroll") \
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32); \
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc; \
}

#define DEFINE_QMVID_Q8_MIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids, \
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk \
) { \
    u32 tid = threadIdx.x; \
    u32 row = blockIdx.x * 4u + threadIdx.y; \
    u32 s = blockIdx.y; \
    float acc = 0.0f; \
    if (row < m) { \
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes; \
        u32 xb0 = s * x_stride_blk; \
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) { \
            u32 q0, q1; float d, mn; \
            UNPACK(wr, tbl, k0, q0, q1, d, mn); \
            u32 blk = k0 >> 5; u32 part = (k0 >> 3) & 3u; \
            u32 xb = xb0 + blk; \
            i32 dot = sdot4_zero(q0, xq[xb * 8u + part * 2u]); \
            dot = sdot4(q1, xq[xb * 8u + part * 2u + 1u], dot); \
            f32x4 sc = xsc[xb]; \
            acc = __fmaf_rn(d * sc.x, (float)dot, acc); \
            if (part == 0u) acc = __fmaf_rn(-mn, sc.y + sc.z, acc); \
        } \
    } \
    _Pragma("unroll") \
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32); \
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc; \
}

DEFINE_QMVID_Q8_NOMIN(qmvid_q8_nvfp4, dqi8_moe_nvfp4)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq3_xxs, dqi8_moe_iq3_xxs)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq3_s, dqi8_moe_iq3_s)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_q8_0, dqi8_moe_q8_0)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_q6_k, dqi8_moe_q6_k)
DEFINE_QMVID_Q8_MIN(qmvid_q8_q4_k, dqi8_moe_q4_k)

// ---------------------------------------------------------------------------
// 2. Xing4.0 (MLA + Hyper-Connections) kernels
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1)
void hc_sinkhorn_f32(
    const float* __restrict__ mixes,
    const float* __restrict__ params,
    float* __restrict__ out_hc,
    u32 iters,
    float hc_eps
) {
    u32 b = blockIdx.y;
    u32 mb = b * 24u;
    float s0 = params[0], s1 = params[1], s2 = params[2];
    for (u32 h = 0u; h < 4u; h++) {
        out_hc[mb + h] = 1.0f / (1.0f + expf(-(mixes[mb + h] * s0 + params[3u + h])));
        out_hc[mb + 4u + h] = 2.0f / (1.0f + expf(-(mixes[mb + 4u + h] * s1 + params[3u + 4u + h])));
    }
    float c[16];
    for (u32 k = 0u; k < 16u; k++) {
        u32 s = k & 3u, d = k >> 2;
        float v = mixes[mb + 8u + k] * s2 + params[3u + 8u + k];
        c[s * 4u + d] = fminf(fmaxf(v, -30.0f), 30.0f);
    }
    for (u32 d = 0u; d < 4u; d++) {
        float peak = -1e30f;
        for (u32 s = 0u; s < 4u; s++) peak = fmaxf(peak, c[s * 4u + d]);
        float sum = 0.0f;
        for (u32 s = 0u; s < 4u; s++) { c[s * 4u + d] = expf(c[s * 4u + d] - peak); sum += c[s * 4u + d]; }
        for (u32 s = 0u; s < 4u; s++) c[s * 4u + d] /= sum;
    }
    for (u32 s = 0u; s < 4u; s++) {
        float sum = hc_eps;
        for (u32 d = 0u; d < 4u; d++) sum += c[s * 4u + d];
        for (u32 d = 0u; d < 4u; d++) c[s * 4u + d] /= sum;
    }
    for (u32 it = 1u; it < iters; it++) {
        for (u32 d = 0u; d < 4u; d++) {
            float sum = hc_eps;
            for (u32 s = 0u; s < 4u; s++) sum += c[s * 4u + d];
            for (u32 s = 0u; s < 4u; s++) c[s * 4u + d] /= sum;
        }
        for (u32 s = 0u; s < 4u; s++) {
            float sum = hc_eps;
            for (u32 d = 0u; d < 4u; d++) sum += c[s * 4u + d];
            for (u32 d = 0u; d < 4u; d++) c[s * 4u + d] /= sum;
        }
    }
    for (u32 i = 0u; i < 16u; i++) out_hc[mb + 8u + i] = c[i];
}

extern "C" __global__ __launch_bounds__(256)
void hc_mix_f32(
    const float* __restrict__ st,
    const float* __restrict__ blk,
    const float* __restrict__ hc,
    float* __restrict__ o,
    u32 ne,
    u32 mode
) {
    u32 e = blockIdx.x * 256u + threadIdx.x;
    u32 b = blockIdx.y;
    if (e >= ne) return;
    u32 sb = b * 4u * ne;
    u32 bb = b * ne;
    u32 hb = b * 24u;
    if (mode == 0u) {
        float acc = 0.0f;
        for (u32 h = 0u; h < 4u; h++) acc = __fmaf_rn(hc[hb + h], st[sb + h * ne + e], acc);
        o[bb + e] = acc;
    } else if (mode == 1u) {
        float bv = blk[bb + e];
        float s0 = st[sb + e], s1 = st[sb + ne + e], s2 = st[sb + 2u * ne + e], s3 = st[sb + 3u * ne + e];
        for (u32 d = 0u; d < 4u; d++) {
            float v = hc[hb + 4u + d] * bv
                + hc[hb + 8u + d] * s0
                + hc[hb + 8u + 4u + d] * s1
                + hc[hb + 8u + 8u + d] * s2
                + hc[hb + 8u + 12u + d] * s3;
            o[sb + d * ne + e] = v;
        }
    } else {
        o[bb + e] = 0.25f * (st[sb + e] + st[sb + ne + e] + st[sb + 2u * ne + e] + st[sb + 3u * ne + e]);
    }
}

extern "C" __global__ __launch_bounds__(32)
void rope_yarn_mla_f32(
    float* __restrict__ qf,
    float* __restrict__ kvr,
    u32* __restrict__ kvc,
    const u32* __restrict__ step_meta,
    u32 nh,
    u32 key_dim,
    u32 nope,
    u32 n_rot,
    u32 latent,
    u32 pos0,
    u32 kv_layer_off,
    float rope_base,
    float factor,
    float low,
    float high,
    float mscale
) {
    u32 wg = blockIdx.x;
    u32 b = blockIdx.y;
    u32 i = threadIdx.x;
    u32 pos = ((step_meta != nullptr) ? step_meta[0] : pos0) + b;
    u32 half_r = n_rot >> 1;
    u32 half_lat = latent >> 1;
    u32 half_hd = half_lat + half_r;
    u32 kvr_base = b * (latent + n_rot);
    u32 qf_tok = b * nh * key_dim;
    if (wg == nh) {
        u32 dst_lat = kv_layer_off + pos * half_hd;
        for (u32 j = i; j < half_lat; j += 32u) {
            kvc[dst_lat + j] = pack_f16x2(kvr[kvr_base + 2u * j], kvr[kvr_base + 2u * j + 1u]);
        }
    }
    if (wg <= nh && i < half_r) {
        float freq_inv = powf(rope_base, -2.0f * (float)i / (float)n_rot);
        float freq = freq_inv;
        if (factor > 1.0f) {
            float ramp = (fabsf(high - low) < 1e-6f)
                ? (((float)i < low) ? 0.0f : 1.0f)
                : fminf(fmaxf(((float)i - low) / (high - low), 0.0f), 1.0f);
            freq = freq_inv * ((1.0f - ramp) + ramp / factor);
        }
        float ang = (float)pos * freq;
        float sc, ss;
        sincosf(ang, &ss, &sc);
        sc *= mscale;
        ss *= mscale;
        if (wg < nh) {
            u32 base = qf_tok + wg * key_dim + nope;
            float x0 = qf[base + 2u * i], x1 = qf[base + 2u * i + 1u];
            qf[base + 2u * i] = x0 * sc - x1 * ss;
            qf[base + 2u * i + 1u] = x0 * ss + x1 * sc;
        } else {
            u32 base = kvr_base + latent;
            float x0 = kvr[base + 2u * i], x1 = kvr[base + 2u * i + 1u];
            float y0 = x0 * sc - x1 * ss;
            float y1 = x0 * ss + x1 * sc;
            kvr[base + 2u * i] = y0;
            kvr[base + 2u * i + 1u] = y1;
            u32 dst = kv_layer_off + pos * half_hd + half_lat;
            kvc[dst + i] = pack_f16x2(y0, y1);
        }
    }
}

// MLA absorbed attention: HG = 8 heads per workgroup (256 threads = 8 Wave32s).
// Grid: (n_heads / 8, batch, n_splits). When n_splits == 1 writes normalized output directly;
// when n_splits > 1 writes [m, l, acc[latent]] partials to scratch for mla_attn_merge_f32.
extern "C" __global__ __launch_bounds__(256)
void mla_attn_f16(
    const float* __restrict__ ql,
    const float* __restrict__ qf,
    const u32* __restrict__ kvc,
    float* __restrict__ o,
    float* __restrict__ scratch,
    const u32* __restrict__ step_meta,
    u32 key_dim,
    u32 nope,
    u32 n_rot,
    u32 latent,
    u32 pos0,
    u32 kv_layer_off,
    float kq_scale,
    u32 chunk
) {
    u32 tid = threadIdx.x;
    u32 g = tid >> 5;
    u32 lane = tid & 31u;
    u32 nh = gridDim.x * 8u;
    u32 h = blockIdx.x * 8u + g;
    u32 b = blockIdx.y;
    u32 sp = blockIdx.z;
    u32 n_splits = gridDim.z;
    u32 half_lat = latent >> 1;
    u32 half_rot = n_rot >> 1;
    u32 half_hd = half_lat + half_rot;
    u32 eff_pos0 = (step_meta != nullptr) ? step_meta[0] : pos0;
    u32 n_t = eff_pos0 + b + 1u;
    u32 eff_chunk = (step_meta != nullptr) ? ((n_t + n_splits - 1u) / n_splits) : chunk;
    u32 qh = b * nh + h;
    u32 ql_base = qh * latent;
    u32 qp_base = qh * key_dim + nope;

    float ql0[8], ql1[8], acc0[8], acc1[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 i = lane + 32u * j;
        if (i < half_lat) {
            ql0[j] = ql[ql_base + 2u * i];
            ql1[j] = ql[ql_base + 2u * i + 1u];
        } else {
            ql0[j] = 0.0f; ql1[j] = 0.0f;
        }
        acc0[j] = 0.0f; acc1[j] = 0.0f;
    }
    float qr0[2], qr1[2];
    #pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        u32 i = lane + 32u * r;
        if (i < half_rot) {
            qr0[r] = qf[qp_base + 2u * i];
            qr1[r] = qf[qp_base + 2u * i + 1u];
        } else {
            qr0[r] = 0.0f; qr1[r] = 0.0f;
        }
    }

    float m = -1e38f;
    float l = 0.0f;
    u32 c0 = sp * eff_chunk;
    u32 c1 = min(c0 + eff_chunk, n_t);
    for (u32 t = c0; t < c1; t++) {
        u32 kb = kv_layer_off + t * half_hd;
        float k0[8], k1[8];
        float part = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 i = lane + 32u * j;
            if (i < half_lat) {
                u32 pk = kvc[kb + i];
                k0[j] = f16_to_f32((u16)(pk & 0xFFFFu));
                k1[j] = f16_to_f32((u16)(pk >> 16));
                part = __fmaf_rn(ql0[j], k0[j], __fmaf_rn(ql1[j], k1[j], part));
            } else {
                k0[j] = 0.0f; k1[j] = 0.0f;
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            u32 i = lane + 32u * r;
            if (i < half_rot) {
                u32 pk = kvc[kb + half_lat + i];
                part = __fmaf_rn(qr0[r], f16_to_f32((u16)(pk & 0xFFFFu)),
                       __fmaf_rn(qr1[r], f16_to_f32((u16)(pk >> 16)), part));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor(part, off, 32);
        float score = part * kq_scale;
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            acc0[j] = __fmaf_rn(acc0[j], alpha, p * k0[j]);
            acc1[j] = __fmaf_rn(acc1[j], alpha, p * k1[j]);
        }
        m = m_new;
    }

    if (n_splits == 1u) {
        float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        u32 out_base = qh * latent;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 i = lane + 32u * j;
            if (i < half_lat) {
                o[out_base + 2u * i] = acc0[j] * inv;
                o[out_base + 2u * i + 1u] = acc1[j] * inv;
            }
        }
    } else {
        u32 base = (qh * n_splits + sp) * (latent + 2u);
        if (lane == 0u) {
            scratch[base] = m;
            scratch[base + 1u] = l;
        }
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 i = lane + 32u * j;
            if (i < half_lat) {
                scratch[base + 2u + 2u * i] = acc0[j];
                scratch[base + 3u + 2u * i] = acc1[j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void mla_attn_merge_f32(
    const float* __restrict__ scratch,
    float* __restrict__ o,
    u32 latent,
    u32 n_splits
) {
    u32 qh = blockIdx.x;
    u32 d = threadIdx.x;
    u32 stride = latent + 2u;
    float m_max = -1e38f;
    for (u32 s = 0u; s < n_splits; s++) {
        u32 base = (qh * n_splits + s) * stride;
        if (scratch[base + 1u] > 0.0f) m_max = fmaxf(m_max, scratch[base]);
    }
    float l_sum = 0.0f;
    float w[16];
    for (u32 s = 0u; s < n_splits; s++) {
        u32 base = (qh * n_splits + s) * stride;
        float ls = scratch[base + 1u];
        float ws = (ls > 0.0f) ? __expf(scratch[base] - m_max) : 0.0f;
        w[s] = ws;
        l_sum += ls * ws;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (u32 i = d; i < latent; i += 256u) {
        float acc = 0.0f;
        for (u32 s = 0u; s < n_splits; s++) {
            if (w[s] > 0.0f) acc = __fmaf_rn(w[s], scratch[(qh * n_splits + s) * stride + 2u + i], acc);
        }
        o[qh * latent + i] = acc * inv;
    }
}

// ---------------------------------------------------------------------------
// 3. Inkling2 (looped MoE + dynamic conv + clipped attention + SiTU) kernels
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void situ_f32(
    const float* __restrict__ gu,
    float* __restrict__ o,
    u32 gu_off,
    u32 o_off,
    u32 n_ff,
    float scale,
    float beta,
    float lin_beta
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_ff) return;
    float g = gu[gu_off + i] * scale;
    float u = gu[gu_off + n_ff + i] * scale;
    float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    float lin = (lin_beta > 0.0f) ? (lin_beta * tanhf(u / lin_beta)) : u;
    o[o_off + i] = act * lin;
}

extern "C" __global__ __launch_bounds__(256)
void situ_id_f32(
    const float* __restrict__ gu,
    float* __restrict__ o,
    const u32* __restrict__ ids,
    const float* __restrict__ scales,
    u32 n_ff,
    u32 slot,
    float beta,
    float lin_beta
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_ff) return;
    u32 s_idx = blockIdx.y;
    float sc = scales[ids[slot + s_idx]];
    u32 gu_base = s_idx * (2u * n_ff);
    float g = gu[gu_base + i] * sc;
    float u = gu[gu_base + n_ff + i] * sc;
    float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    float lin = (lin_beta > 0.0f) ? (lin_beta * tanhf(u / lin_beta)) : u;
    o[s_idx * n_ff + i] = act * lin;
}

extern "C" __global__ __launch_bounds__(256)
void inkling_ctrl_f32(
    float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gf,
    u32 cur_off,
    u32 msg_off,
    u32 gf_off,
    u32 ne
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= ne) return;
    float c = cur[cur_off + i];
    float m = msg[msg_off + i];
    float g = tanhf(gf[gf_off + i]);
    float f = tanhf(gf[gf_off + ne + i]);
    cur[cur_off + i] = c - f * c + g * m;
}

extern "C" __global__ __launch_bounds__(256)
void inkling_mix_f32(
    const float* __restrict__ blk,
    const float* __restrict__ cur,
    const float* __restrict__ q,
    float* __restrict__ o,
    u32 ne,
    u32 blk_start,
    u32 n_blk,
    u32 blk_stride,
    u32 tok_stride,
    u32 out_q_stride
) {
    __shared__ float sbuf[256];
    __shared__ float cur_norm[4096];
    __shared__ float sc[32];
    u32 q_idx = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 toff = blockIdx.y * tok_stride;
    float ss = 0.0f;
    for (u32 i = tid; i < ne; i += 256u) {
        float v = cur[toff + i];
        ss = __fmaf_rn(v, v, ss);
    }
    sbuf[tid] = ss;
    lds_barrier();
    for (u32 s = 128u; s > 0u; s >>= 1u) { if (tid < s) sbuf[tid] += sbuf[tid + s]; lds_barrier(); }
    float inv_rms = rsqrtf(sbuf[0] / (float)ne + 1e-6f);
    lds_barrier();
    for (u32 i = tid; i < ne; i += 256u) cur_norm[i] = cur[toff + i] * inv_rms;
    lds_barrier();

    u32 n_st = n_blk + 1u;
    float inv_sqrt = rsqrtf((float)ne);
    u32 q_base = q_idx * ne;
    for (u32 st = 0u; st < n_st; st++) {
        float dot = 0.0f;
        if (st < n_blk) {
            u32 b_base = (blk_start + st) * blk_stride + toff;
            for (u32 i = tid; i < ne; i += 256u) dot = __fmaf_rn(blk[b_base + i], q[q_base + i], dot);
        } else {
            for (u32 i = tid; i < ne; i += 256u) dot = __fmaf_rn(cur_norm[i], q[q_base + i], dot);
        }
        sbuf[tid] = dot;
        lds_barrier();
        for (u32 s = 128u; s > 0u; s >>= 1u) { if (tid < s) sbuf[tid] += sbuf[tid + s]; lds_barrier(); }
        if (tid == 0u) sc[st] = sbuf[0] * inv_sqrt;
        lds_barrier();
    }
    if (tid == 0u) {
        float mx = -1e30f;
        for (u32 st = 0u; st < n_st; st++) mx = fmaxf(mx, sc[st]);
        float sum = 0.0f;
        for (u32 st = 0u; st < n_st; st++) { sc[st] = expf(sc[st] - mx); sum += sc[st]; }
        float inv = 1.0f / sum;
        for (u32 st = 0u; st < n_st; st++) sc[st] *= inv;
    }
    lds_barrier();
    for (u32 i = tid; i < ne; i += 256u) {
        float acc = sc[n_blk] * cur_norm[i];
        for (u32 st = 0u; st < n_blk; st++) {
            acc = __fmaf_rn(sc[st], blk[(blk_start + st) * blk_stride + toff + i], acc);
        }
        o[q_idx * out_q_stride + toff + i] = acc;
    }
}

extern "C" __global__ __launch_bounds__(256)
void inkling_conv_f32(
    const float* __restrict__ inp,
    const float* __restrict__ wt,
    const float* __restrict__ dy,
    float* __restrict__ hist,
    float* __restrict__ o,
    u32 inp_off,
    u32 dy_off,
    u32 hist_off,
    u32 out_off,
    u32 n_ch,
    u32 n_conv,
    u32 has_dyn,
    u32 head_ch,
    u32 n_tok,
    u32 inp_stride,
    u32 dy_stride,
    u32 out_stride
) {
    u32 cl = threadIdx.x & 31u;
    u32 tl = threadIdx.x >> 5;
    u32 c = blockIdx.x * 32u + cl;
    bool ch_ok = c < n_ch;
    u32 nh = n_conv - 1u;
    u32 ho = hist_off + c * nh;
    u32 wo = c * n_conv;
    float last[8];
    if (ch_ok) {
        float w[9];
        for (u32 k = 0u; k <= 8u; k++) w[k] = (k <= nh) ? wt[wo + k] : 0.0f;
        float denom = sqrtf((float)(((has_dyn != 0u) ? 2u : 1u) * n_conv + 1u));
        u32 hh = c / head_ch;
        for (u32 t = tl; t < n_tok; t += 8u) {
            float cur_v = inp[inp_off + t * inp_stride + c];
            float h[8];
            for (u32 k = 0u; k < 8u; k++) {
                i32 p = (i32)t - (i32)nh + (i32)k;
                h[k] = (k < nh) ? ((p >= 0) ? inp[inp_off + (u32)p * inp_stride + c] : hist[ho + (u32)((i32)nh + p)]) : 0.0f;
            }
            float acc = cur_v * w[nh];
            for (u32 k = 0u; k < 8u; k++) if (k < nh) acc = __fmaf_rn(h[k], w[k], acc);
            if (has_dyn != 0u) {
                u32 d_off = dy_off + t * dy_stride + hh * n_conv;
                acc = __fmaf_rn(cur_v, dy[d_off], acc);
                for (u32 lag = 1u; lag < n_conv; lag++) acc = __fmaf_rn(h[nh - lag], dy[d_off + lag], acc);
            }
            o[out_off + t * out_stride + c] = (cur_v + acc) / denom;
        }
        if (tl == 0u) {
            for (u32 k = 0u; k < 8u; k++) if (k < nh) {
                i32 p = (i32)n_tok - (i32)nh + (i32)k;
                last[k] = (p >= 0) ? inp[inp_off + (u32)p * inp_stride + c] : hist[ho + (u32)((i32)nh + p)];
            }
        }
    }
    lds_barrier();
    if (ch_ok && tl == 0u) {
        for (u32 k = 0u; k < 8u; k++) if (k < nh) hist[ho + k] = last[k];
    }
}

extern "C" __global__ __launch_bounds__(128)
void inkling_kv_store_f16(
    const float* __restrict__ kc,
    const float* __restrict__ vc,
    u32* __restrict__ kcache,
    u32* __restrict__ vcache,
    u32 k_off,
    u32 v_off,
    u32 kv_dim,
    u32 n_head_kv,
    u32 hd,
    u32 is_swa,
    u32 cap,
    u32 pos,
    u32 kv_slot_off,
    float qk_clip,
    float eps
) {
    __shared__ float sred[128];
    __shared__ float sk[128];
    __shared__ float sv[128];
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 tpos = pos + t;
    u32 slot = (is_swa != 0u) ? (tpos % cap) : tpos;
    u32 half_hd = hd >> 1;
    float kv = kc[k_off + t * kv_dim + kvh * hd + tid];
    sred[tid] = kv * kv;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sred[tid] += sred[tid + s]; lds_barrier(); }
    float knorm = sqrtf(sred[0]);
    lds_barrier();
    sk[tid] = kv * ((knorm > qk_clip) ? (qk_clip / knorm) : 1.0f);
    float vv = vc[v_off + t * kv_dim + kvh * hd + tid];
    sred[tid] = vv * vv;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sred[tid] += sred[tid + s]; lds_barrier(); }
    sv[tid] = vv * rsqrtf(sred[0] / (float)hd + eps);
    lds_barrier();
    if (tid < half_hd) {
        u32 dst = kv_slot_off + slot * (n_head_kv * half_hd) + kvh * half_hd + tid;
        kcache[dst] = pack_f16x2(sk[2u * tid], sk[2u * tid + 1u]);
        vcache[dst] = pack_f16x2(sv[2u * tid], sv[2u * tid + 1u]);
    }
}

extern "C" __global__ __launch_bounds__(128)
void inkling_attn_f16(
    const float* __restrict__ q,
    const float* __restrict__ kc,
    const float* __restrict__ vc,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ gate,
    const float* __restrict__ qclip,
    const float* __restrict__ rclip,
    const float* __restrict__ rbias,
    u32* __restrict__ kcache,
    u32* __restrict__ vcache,
    float* __restrict__ o,
    const u32* __restrict__ step_meta,
    u32 q_off, u32 r_off, u32 s_off, u32 g_off,
    u32 n_head, u32 n_head_kv, u32 hd, u32 n_rel, u32 n_extent,
    u32 n_swa, u32 is_swa, u32 cap, u32 pos, u32 kv_slot_off,
    float qk_clip, float rel_clip, float tau, float eps
) {
    if (step_meta != nullptr) {
        pos = step_meta[0];
        tau = __uint_as_float(step_meta[1]);
    }
    __shared__ float sq[128];
    __shared__ float sr[32];
    __shared__ float sk_cur[128];
    __shared__ float sk_tmp[128];
    __shared__ float smax[128];
    __shared__ float ssum[128];
    __shared__ float tile_p[128];
    u32 h = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 gqa = n_head / n_head_kv;
    u32 kvh = h / gqa;
    u32 half_hd = hd >> 1;
    u32 half_kv_dim = n_head_kv * half_hd;
    u32 slot_pos = (is_swa != 0u) ? (pos % cap) : pos;

    float k_cur_val, v_cur_val;
    {
        float kv = kc[kvh * hd + tid];
        sk_tmp[tid] = kv * kv;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sk_tmp[tid] += sk_tmp[tid + s]; lds_barrier(); }
        float knorm = sqrtf(sk_tmp[0]);
        lds_barrier();
        k_cur_val = kv * ((knorm > qk_clip) ? (qk_clip / knorm) : 1.0f);
        sk_cur[tid] = k_cur_val;

        float vv = vc[kvh * hd + tid];
        sk_tmp[tid] = vv * vv;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sk_tmp[tid] += sk_tmp[tid + s]; lds_barrier(); }
        v_cur_val = vv * rsqrtf(sk_tmp[0] / (float)hd + eps);
        lds_barrier();
        sk_tmp[tid] = v_cur_val;
        lds_barrier();
        if (h % gqa == 0u && tid < half_hd) {
            u32 dst = kv_slot_off + slot_pos * half_kv_dim + kvh * half_hd + tid;
            kcache[dst] = pack_f16x2(sk_cur[2u * tid], sk_cur[2u * tid + 1u]);
            vcache[dst] = pack_f16x2(sk_tmp[2u * tid], sk_tmp[2u * tid + 1u]);
        }
        lds_barrier();
    }

    float qv = q[q_off + h * hd + tid] * qclip[h * hd + tid];
    sq[tid] = qv * qv;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sq[tid] += sq[tid + s]; lds_barrier(); }
    float qnorm = sqrtf(sq[0]);
    lds_barrier();
    float qf = ((qnorm > qk_clip) ? (qk_clip / qnorm) : 1.0f) * ((is_swa == 0u) ? tau : 1.0f);
    sq[tid] = qv * qf;

    if (tid < n_rel) {
        float rv = r[r_off + h * n_rel + tid] * rclip[h * n_rel + tid];
        sr[tid] = rv;
        sk_tmp[tid] = rv * rv;
    } else {
        sk_tmp[tid] = 0.0f;
    }
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sk_tmp[tid] += sk_tmp[tid + s]; lds_barrier(); }
    float rnorm = sqrtf(sk_tmp[0]);
    lds_barrier();
    float rf = ((rnorm > rel_clip) ? (rel_clip / rnorm) : 1.0f) * ((is_swa == 0u) ? tau : 1.0f);
    if (tid < n_rel) sr[tid] *= rf;
    lds_barrier();

    u32 t_start = (is_swa != 0u && pos + 1u > n_swa) ? (pos + 1u - n_swa) : 0u;
    u32 t_len = pos - t_start + 1u;
    float scale = rsqrtf((float)hd);
    float sink_t = sinks[s_off + h];

    u32 d2 = tid >> 1;
    u32 lane = tid & 1u;
    float m_run = 0.0f, l_run = 1.0f, acc = 0.0f;
    for (u32 base = 0u; base < t_len; base += 128u) {
        u32 tile_len = min(128u, t_len - base);
        u32 idx = base + tid;
        float sc = -1e38f;
        if (tid < tile_len) {
            u32 t = t_start + idx;
            u32 sp = (is_swa != 0u) ? (t % cap) : t;
            float dot = 0.0f;
            if (t == pos) {
                for (u32 d = 0u; d < hd; d++) dot = __fmaf_rn(sq[d], sk_cur[d], dot);
            } else {
                u32 kb = kv_slot_off + sp * half_kv_dim + kvh * half_hd;
                for (u32 e2 = 0u; e2 < half_hd; e2++) {
                    u32 pk = kcache[kb + e2];
                    dot = __fmaf_rn(sq[2u * e2], f16_to_f32((u16)(pk & 0xFFFFu)),
                          __fmaf_rn(sq[2u * e2 + 1u], f16_to_f32((u16)(pk >> 16)), dot));
                }
            }
            u32 dist = pos - t;
            float rb = 0.0f;
            if (dist < n_extent) {
                u32 rbo = dist * n_rel;
                for (u32 j = 0u; j < n_rel; j++) rb = __fmaf_rn(rbias[rbo + j], sr[j], rb);
            }
            sc = dot * scale + rb - sink_t;
        }
        smax[tid] = sc;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]); lds_barrier(); }
        float m_new = fmaxf(m_run, smax[0]);
        float p = (tid < tile_len) ? __expf(sc - m_new) : 0.0f;
        tile_p[tid] = p;
        ssum[tid] = p;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) ssum[tid] += ssum[tid + s]; lds_barrier(); }
        float alpha = __expf(m_run - m_new);
        l_run = l_run * alpha + ssum[0];
        m_run = m_new;
        acc *= alpha;
        for (u32 j = 0u; j < tile_len; j++) {
            u32 t = t_start + base + j;
            u32 sp = (is_swa != 0u) ? (t % cap) : t;
            float vv;
            if (t == pos) vv = v_cur_val;
            else {
                u32 pv = vcache[kv_slot_off + sp * half_kv_dim + kvh * half_hd + d2];
                vv = (lane == 0u) ? f16_to_f32((u16)(pv & 0xFFFFu)) : f16_to_f32((u16)(pv >> 16));
            }
            acc = __fmaf_rn(tile_p[j], vv, acc);
        }
        lds_barrier();
    }
    acc /= l_run;
    float gv = 1.0f / (1.0f + expf(-gate[g_off + h * hd + tid]));
    o[h * hd + tid] = acc * gv;
}

extern "C" __global__ __launch_bounds__(128)
void inkling_attn_batch_f16(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ gate,
    const float* __restrict__ qclip,
    const float* __restrict__ rclip,
    const float* __restrict__ rbias,
    const u32* __restrict__ kcache,
    const u32* __restrict__ vcache,
    float* __restrict__ o,
    u32 q_off, u32 q_stride, u32 r_off, u32 r_stride,
    u32 s_off, u32 s_stride, u32 g_off, u32 g_stride,
    u32 n_head, u32 n_head_kv, u32 hd, u32 n_rel, u32 n_extent,
    u32 n_swa, u32 is_swa, u32 cap, u32 pos, u32 kv_slot_off,
    float qk_clip, float rel_clip, float log_alpha, float log_floor
) {
    __shared__ float sq[128];
    __shared__ float sr[32];
    __shared__ float sk_tmp[128];
    __shared__ float smax[128];
    __shared__ float ssum[128];
    __shared__ float tile_p[128];
    u32 h = blockIdx.x;
    u32 tk = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 tpos = pos + tk;
    float tau = 1.0f + log_alpha * logf(fmaxf(((float)tpos + 1.0f) / log_floor, 1.0f));
    u32 gqa = n_head / n_head_kv;
    u32 kvh = h / gqa;
    u32 half_hd = hd >> 1;
    u32 half_kv_dim = n_head_kv * half_hd;

    float qv = q[q_off + tk * q_stride + h * hd + tid] * qclip[h * hd + tid];
    sq[tid] = qv * qv;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sq[tid] += sq[tid + s]; lds_barrier(); }
    float qnorm = sqrtf(sq[0]);
    lds_barrier();
    float qf = ((qnorm > qk_clip) ? (qk_clip / qnorm) : 1.0f) * ((is_swa == 0u) ? tau : 1.0f);
    sq[tid] = qv * qf;

    if (tid < n_rel) {
        float rv = r[r_off + tk * r_stride + h * n_rel + tid] * rclip[h * n_rel + tid];
        sr[tid] = rv;
        sk_tmp[tid] = rv * rv;
    } else {
        sk_tmp[tid] = 0.0f;
    }
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sk_tmp[tid] += sk_tmp[tid + s]; lds_barrier(); }
    float rnorm = sqrtf(sk_tmp[0]);
    lds_barrier();
    float rf = ((rnorm > rel_clip) ? (rel_clip / rnorm) : 1.0f) * ((is_swa == 0u) ? tau : 1.0f);
    if (tid < n_rel) sr[tid] *= rf;
    lds_barrier();

    u32 t_start = (is_swa != 0u && tpos + 1u > n_swa) ? (tpos + 1u - n_swa) : 0u;
    u32 t_len = tpos - t_start + 1u;
    float scale = rsqrtf((float)hd);
    float sink_t = sinks[s_off + tk * s_stride + h];

    u32 d2 = tid >> 1;
    u32 lane = tid & 1u;
    float m_run = 0.0f, l_run = 1.0f, acc = 0.0f;
    for (u32 base = 0u; base < t_len; base += 128u) {
        u32 tile_len = min(128u, t_len - base);
        u32 idx = base + tid;
        float sc = -1e38f;
        if (tid < tile_len) {
            u32 t = t_start + idx;
            u32 sp = (is_swa != 0u) ? (t % cap) : t;
            u32 kb = kv_slot_off + sp * half_kv_dim + kvh * half_hd;
            float dot = 0.0f;
            for (u32 e2 = 0u; e2 < half_hd; e2++) {
                u32 pk = kcache[kb + e2];
                dot = __fmaf_rn(sq[2u * e2], f16_to_f32((u16)(pk & 0xFFFFu)),
                      __fmaf_rn(sq[2u * e2 + 1u], f16_to_f32((u16)(pk >> 16)), dot));
            }
            u32 dist = tpos - t;
            float rb = 0.0f;
            if (dist < n_extent) {
                u32 rbo = dist * n_rel;
                for (u32 j = 0u; j < n_rel; j++) rb = __fmaf_rn(rbias[rbo + j], sr[j], rb);
            }
            sc = dot * scale + rb - sink_t;
        }
        smax[tid] = sc;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]); lds_barrier(); }
        float m_new = fmaxf(m_run, smax[0]);
        float p = (tid < tile_len) ? __expf(sc - m_new) : 0.0f;
        tile_p[tid] = p;
        ssum[tid] = p;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) ssum[tid] += ssum[tid + s]; lds_barrier(); }
        float alpha = __expf(m_run - m_new);
        l_run = l_run * alpha + ssum[0];
        m_run = m_new;
        acc *= alpha;
        for (u32 j = 0u; j < tile_len; j++) {
            u32 t = t_start + base + j;
            u32 sp = (is_swa != 0u) ? (t % cap) : t;
            u32 pv = vcache[kv_slot_off + sp * half_kv_dim + kvh * half_hd + d2];
            float vv = (lane == 0u) ? f16_to_f32((u16)(pv & 0xFFFFu)) : f16_to_f32((u16)(pv >> 16));
            acc = __fmaf_rn(tile_p[j], vv, acc);
        }
        lds_barrier();
    }
    acc /= l_run;
    float gv = 1.0f / (1.0f + expf(-gate[g_off + tk * g_stride + h * hd + tid]));
    o[(tk * n_head + h) * hd + tid] = acc * gv;
}
"#;

/// Compiled MoE, Xing4.0 (MLA + Hyper-Connections), and Inkling2 (looped MoE) kernel bundle.
pub struct HipMoeOps {
    _module: Arc<HipModule>,
    moe_topk_f32: HipFunction,
    moe_group_u32: HipFunction,
    add_scaled_f32: HipFunction,
    add_scaled_id_f32: HipFunction,
    add_scaled_exp_id_f32: HipFunction,
    rms_norm_strided_f32: HipFunction,
    qmv_id_any: HipFunction,
    qmv_id_nvfp4: HipFunction,
    qmv_id_iq3_xxs: HipFunction,
    qmv_id_iq3_s: HipFunction,
    qmv_id_q4_k: HipFunction,
    qmv_id_q6_k: HipFunction,
    qmv_id_q8_0: HipFunction,
    qmm_grouped_any: HipFunction,
    qmmg_nvfp4: HipFunction,
    qmmg_iq3_xxs: HipFunction,
    qmmg_iq3_s: HipFunction,
    qmmg_q8_0: HipFunction,
    qmmg_q6_k: HipFunction,
    qmmg_q4_k: HipFunction,
    qmvid_q8_nvfp4: HipFunction,
    qmvid_q8_iq3_xxs: HipFunction,
    qmvid_q8_iq3_s: HipFunction,
    qmvid_q8_q8_0: HipFunction,
    qmvid_q8_q6_k: HipFunction,
    qmvid_q8_q4_k: HipFunction,
    hc_sinkhorn_f32: HipFunction,
    hc_mix_f32: HipFunction,
    rope_yarn_mla_f32: HipFunction,
    mla_attn_f16: HipFunction,
    mla_attn_merge_f32: HipFunction,
    situ_f32: HipFunction,
    situ_id_f32: HipFunction,
    inkling_ctrl_f32: HipFunction,
    inkling_mix_f32: HipFunction,
    inkling_conv_f32: HipFunction,
    inkling_kv_store_f16: HipFunction,
    inkling_attn_f16: HipFunction,
    inkling_attn_batch_f16: HipFunction,
}

impl HipMoeOps {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        let module = Arc::new(ctx.compile_module(MOE_OPS_SRC, "ocak_hip_moe_ops.hip", &[])?);
        Ok(Self {
            moe_topk_f32: module.function("moe_topk_f32")?,
            moe_group_u32: module.function("moe_group_u32")?,
            add_scaled_f32: module.function("add_scaled_f32")?,
            add_scaled_id_f32: module.function("add_scaled_id_f32")?,
            add_scaled_exp_id_f32: module.function("add_scaled_exp_id_f32")?,
            rms_norm_strided_f32: module.function("rms_norm_strided_f32")?,
            qmv_id_any: module.function("qmv_id_any")?,
            qmv_id_nvfp4: module.function("qmv_id_nvfp4")?,
            qmv_id_iq3_xxs: module.function("qmv_id_iq3_xxs")?,
            qmv_id_iq3_s: module.function("qmv_id_iq3_s")?,
            qmv_id_q4_k: module.function("qmv_id_q4_k")?,
            qmv_id_q6_k: module.function("qmv_id_q6_k")?,
            qmv_id_q8_0: module.function("qmv_id_q8_0")?,
            qmm_grouped_any: module.function("qmm_grouped_any")?,
            qmmg_nvfp4: module.function("qmmg_nvfp4")?,
            qmmg_iq3_xxs: module.function("qmmg_iq3_xxs")?,
            qmmg_iq3_s: module.function("qmmg_iq3_s")?,
            qmmg_q8_0: module.function("qmmg_q8_0")?,
            qmmg_q6_k: module.function("qmmg_q6_k")?,
            qmmg_q4_k: module.function("qmmg_q4_k")?,
            qmvid_q8_nvfp4: module.function("qmvid_q8_nvfp4")?,
            qmvid_q8_iq3_xxs: module.function("qmvid_q8_iq3_xxs")?,
            qmvid_q8_iq3_s: module.function("qmvid_q8_iq3_s")?,
            qmvid_q8_q8_0: module.function("qmvid_q8_q8_0")?,
            qmvid_q8_q6_k: module.function("qmvid_q8_q6_k")?,
            qmvid_q8_q4_k: module.function("qmvid_q8_q4_k")?,
            hc_sinkhorn_f32: module.function("hc_sinkhorn_f32")?,
            hc_mix_f32: module.function("hc_mix_f32")?,
            rope_yarn_mla_f32: module.function("rope_yarn_mla_f32")?,
            mla_attn_f16: module.function("mla_attn_f16")?,
            mla_attn_merge_f32: module.function("mla_attn_merge_f32")?,
            situ_f32: module.function("situ_f32")?,
            situ_id_f32: module.function("situ_id_f32")?,
            inkling_ctrl_f32: module.function("inkling_ctrl_f32")?,
            inkling_mix_f32: module.function("inkling_mix_f32")?,
            inkling_conv_f32: module.function("inkling_conv_f32")?,
            inkling_kv_store_f16: module.function("inkling_kv_store_f16")?,
            inkling_attn_f16: module.function("inkling_attn_f16")?,
            inkling_attn_batch_f16: module.function("inkling_attn_batch_f16")?,
            _module: module,
        })
    }

    pub fn moe_topk(
        &self,
        stream: &HipStream,
        logits: &HipBuffer,
        bias: &HipBuffer,
        ids: &HipBuffer,
        weights: &HipBuffer,
        n_exp: u32,
        n_used: u32,
        has_bias: bool,
        norm_w: bool,
        scale: f32,
        batch: u32,
    ) -> Result<(), HipError> {
        if n_exp == 0 || n_exp > 256 || n_used > n_exp {
            return Err(HipError::InvalidArg(format!("moe_topk invalid n_exp={n_exp}, n_used={n_used} (max 256)")));
        }
        let mut lp = logits.as_device_ptr();
        let mut bp = bias.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut wp = weights.as_device_ptr();
        let mut ne = n_exp;
        let mut nu = n_used;
        let mut hb = has_bias as u32;
        let mut nw = norm_w as u32;
        let mut sc = scale;
        let mut params: [*mut c_void; 9] = [
            &mut lp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut hb as *mut _ as *mut c_void,
            &mut nw as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe { self.moe_topk_f32.launch(stream, (1, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn moe_group(
        &self,
        stream: &HipStream,
        ids: &HipBuffer,
        list: &HipBuffer,
        n_entries: u32,
        n_groups: u32,
        cap: u32,
    ) -> Result<(), HipError> {
        if n_groups == 0 || n_groups > 256 {
            return Err(HipError::InvalidArg(format!("moe_group invalid n_groups={n_groups} (max 256)")));
        }
        let mut ip = ids.as_device_ptr();
        let mut lp = list.as_device_ptr();
        let mut ne = n_entries;
        let mut ng = n_groups;
        let mut cp = cap;
        let mut params: [*mut c_void; 5] = [
            &mut ip as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
        ];
        unsafe { self.moe_group_u32.launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn add_scaled(
        &self,
        stream: &HipStream,
        a: &HipBuffer,
        a_off: u32,
        b: &HipBuffer,
        b_off: u32,
        n: u32,
        scale: f32,
    ) -> Result<(), HipError> {
        let mut ap = a.as_device_ptr();
        let mut bp = b.as_device_ptr();
        let mut ao = a_off;
        let mut bo = b_off;
        let mut nm = n;
        let mut sc = scale;
        let mut params: [*mut c_void; 6] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ao as *mut _ as *mut c_void,
            &mut bo as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe { self.add_scaled_f32.launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn add_scaled_id(
        &self,
        stream: &HipStream,
        a: &HipBuffer,
        a_off: u32,
        b: &HipBuffer,
        b_off: u32,
        weights: &HipBuffer,
        n: u32,
        slot: u32,
        count: u32,
        overwrite: bool,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut ap = a.as_device_ptr();
        let mut bp = b.as_device_ptr();
        let mut wp = weights.as_device_ptr();
        let mut ao = a_off;
        let mut bo = b_off;
        let mut nm = n;
        let mut sl = slot;
        let mut ct = count;
        let mut ow = overwrite as u32;
        let mut params: [*mut c_void; 9] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ao as *mut _ as *mut c_void,
            &mut bo as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void,
            &mut ow as *mut _ as *mut c_void,
        ];
        unsafe { self.add_scaled_id_f32.launch(stream, (n.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn add_scaled_exp_id(
        &self,
        stream: &HipStream,
        a: &HipBuffer,
        b: &HipBuffer,
        weights: &HipBuffer,
        ids: &HipBuffer,
        dn_sc: &HipBuffer,
        n: u32,
        slot: u32,
        count: u32,
        overwrite: bool,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut ap = a.as_device_ptr();
        let mut bp = b.as_device_ptr();
        let mut wp = weights.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut dp = dn_sc.as_device_ptr();
        let mut nm = n;
        let mut sl = slot;
        let mut ct = count;
        let mut ow = overwrite as u32;
        let mut params: [*mut c_void; 9] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void,
            &mut ow as *mut _ as *mut c_void,
        ];
        unsafe { self.add_scaled_exp_id_f32.launch(stream, (n.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn rms_norm_strided(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        x_off: u32,
        x_stride: u32,
        w: &HipBuffer,
        y: &HipBuffer,
        y_off: u32,
        y_stride: u32,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut xo = x_off;
        let mut xs = x_stride;
        let mut yo = y_off;
        let mut ys = y_stride;
        let mut nm = n;
        let mut ep = eps;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut ys as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.rms_norm_strided_f32.launch(stream, (rows, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn qmv_id_batch(
        &self,
        stream: &HipStream,
        ty: HipWType,
        w: &HipBuffer,
        tbl: &HipBuffer,
        ids: &HipBuffer,
        slot_base: u32,
        count: u32,
        x: &HipBuffer,
        x_off: u32,
        x_stride: u32,
        y: &HipBuffer,
        y_off: u32,
        k: u32,
        m: u32,
        slice_bytes: u64,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut tp = tbl.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut sl = slot_base;
        let mut xo = x_off;
        let mut yo = y_off;
        let mut km = k;
        let mut mm = m;
        let mut rb = ty.row_bytes(k);
        let mut sb = slice_bytes;
        let mut xs = x_stride;
        match ty {
            HipWType::NVFP4 | HipWType::Q4K | HipWType::Q6K | HipWType::Q8_0 => {
                let func = match ty {
                    HipWType::NVFP4 => &self.qmv_id_nvfp4,
                    HipWType::Q4K => &self.qmv_id_q4_k,
                    HipWType::Q6K => &self.qmv_id_q6_k,
                    _ => &self.qmv_id_q8_0,
                };
                let mut params: [*mut c_void; 12] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut ip as *mut _ as *mut c_void,
                    &mut sl as *mut _ as *mut c_void,
                    &mut xo as *mut _ as *mut c_void,
                    &mut yo as *mut _ as *mut c_void,
                    &mut km as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                    &mut rb as *mut _ as *mut c_void,
                    &mut sb as *mut _ as *mut c_void,
                    &mut xs as *mut _ as *mut c_void,
                ];
                return unsafe { func.launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params) };
            }
            HipWType::IQ3XXS | HipWType::IQ3S => {
                let func = if ty == HipWType::IQ3XXS { &self.qmv_id_iq3_xxs } else { &self.qmv_id_iq3_s };
                let mut params: [*mut c_void; 13] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut tp as *mut _ as *mut c_void,
                    &mut ip as *mut _ as *mut c_void,
                    &mut sl as *mut _ as *mut c_void,
                    &mut xo as *mut _ as *mut c_void,
                    &mut yo as *mut _ as *mut c_void,
                    &mut km as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                    &mut rb as *mut _ as *mut c_void,
                    &mut sb as *mut _ as *mut c_void,
                    &mut xs as *mut _ as *mut c_void,
                ];
                return unsafe { func.launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params) };
            }
            _ => {}
        }
        let mut wt = ty.code();
        let mut params: [*mut c_void; 14] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut sb as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
        ];
        unsafe { self.qmv_id_any.launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params) }
    }

    pub fn qmm_grouped(
        &self,
        stream: &HipStream,
        ty: HipWType,
        w: &HipBuffer,
        tbl: &HipBuffer,
        slice_bytes: u64,
        x: &HipBuffer,
        x_off: u32,
        x_stride: u32,
        x_div: u32,
        y: &HipBuffer,
        y_off: u32,
        k: u32,
        m: u32,
        n_groups: u32,
        list: Option<&HipBuffer>,
        cols: u32,
    ) -> Result<(), HipError> {
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut tp = tbl.as_device_ptr();
        let mut lp = list.map(|b| b.as_device_ptr()).unwrap_or(tp);
        let mut wt = ty.code();
        let mut xo = x_off;
        let mut yo = y_off;
        let mut km = k;
        let mut mm = m;
        let mut rb = ty.row_bytes(k);
        let mut xs = x_stride;
        let mut xd = x_div;
        let mut sb = slice_bytes;
        let mut ng = n_groups;
        let mut cl = cols;
        let mut ul = list.is_some() as u32;
        let mut cp = cols;
        let mut params: [*mut c_void; 18] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut xd as *mut _ as *mut c_void,
            &mut sb as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
            &mut ul as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qmm_grouped_any.launch(
                stream,
                (m.div_ceil(32), n_groups, cols.div_ceil(32)),
                (16, 16, 1),
                0,
                &mut params,
            )
        }
    }

    /// Fast tiled int8-dot (`sdot4`) grouped matmul for quantized MoE/MLA projections when
    /// `x_stride == k` and `xq`/`xsc` are pre-quantized via `HipKernels::quant_q8`.
    /// Returns `Ok(true)` if dispatched, `Ok(false)` if format should fall back to `qmm_grouped`.
    pub fn qmm_grouped_q8(
        &self,
        stream: &HipStream,
        ty: HipWType,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        tbl: &HipBuffer,
        slice_bytes: u64,
        x_div: u32,
        y: &HipBuffer,
        y_off: u32,
        k: u32,
        m: u32,
        n_groups: u32,
        list: Option<&HipBuffer>,
        cols: u32,
    ) -> Result<bool, HipError> {
        let func = match ty {
            HipWType::NVFP4 => &self.qmmg_nvfp4,
            HipWType::IQ3XXS => &self.qmmg_iq3_xxs,
            HipWType::IQ3S => &self.qmmg_iq3_s,
            HipWType::Q8_0 => &self.qmmg_q8_0,
            HipWType::Q6K => &self.qmmg_q6_k,
            HipWType::Q4K => &self.qmmg_q4_k,
            _ => return Ok(false),
        };
        let mut wp = w.as_device_ptr();
        let mut xqp = xq.as_device_ptr();
        let mut xsp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut tp = tbl.as_device_ptr();
        let mut lp = list.map(|b| b.as_device_ptr()).unwrap_or(tp);
        let mut yo = y_off;
        let mut km = k;
        let mut mm = m;
        let mut rb = ty.row_bytes(k);
        let mut xd = x_div;
        let mut sb = slice_bytes;
        let mut ng = n_groups;
        let mut cl = cols;
        let mut ul = list.is_some() as u32;
        let mut cp = cols;
        let mut params: [*mut c_void; 16] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut xd as *mut _ as *mut c_void,
            &mut sb as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
            &mut ul as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
        ];
        unsafe {
            func.launch(
                stream,
                (m.div_ceil(64), n_groups, cols.div_ceil(32)),
                (256, 1, 1),
                0,
                &mut params,
            )
        }?;
        Ok(true)
    }

    /// Fast `sdot4` indexed expert matvec on pre-quantized Q8 activations (`x_stride_blk` is 0
    /// for broadcast input or `k / 32` for contiguous per-slot input).
    pub fn qmv_id_q8_batch(
        &self,
        stream: &HipStream,
        ty: HipWType,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        tbl: &HipBuffer,
        ids: &HipBuffer,
        slot_base: u32,
        count: u32,
        y: &HipBuffer,
        y_off: u32,
        k: u32,
        m: u32,
        slice_bytes: u64,
        x_stride_blk: u32,
    ) -> Result<bool, HipError> {
        let func = match ty {
            HipWType::NVFP4 => &self.qmvid_q8_nvfp4,
            HipWType::IQ3XXS => &self.qmvid_q8_iq3_xxs,
            HipWType::IQ3S => &self.qmvid_q8_iq3_s,
            HipWType::Q8_0 => &self.qmvid_q8_q8_0,
            HipWType::Q6K => &self.qmvid_q8_q6_k,
            HipWType::Q4K => &self.qmvid_q8_q4_k,
            _ => return Ok(false),
        };
        let mut wp = w.as_device_ptr();
        let mut xqp = xq.as_device_ptr();
        let mut xsp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut tp = tbl.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut sl = slot_base;
        let mut yo = y_off;
        let mut km = k;
        let mut mm = m;
        let mut rb = ty.row_bytes(k);
        let mut sb = slice_bytes;
        let mut xsb = x_stride_blk;
        let mut params: [*mut c_void; 13] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut sb as *mut _ as *mut c_void,
            &mut xsb as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params) }?;
        Ok(true)
    }

    pub fn hc_sinkhorn(
        &self,
        stream: &HipStream,
        mixes: &HipBuffer,
        params_buf: &HipBuffer,
        out_hc: &HipBuffer,
        iters: u32,
        hc_eps: f32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut mp = mixes.as_device_ptr();
        let mut pp = params_buf.as_device_ptr();
        let mut op = out_hc.as_device_ptr();
        let mut it = iters;
        let mut ep = hc_eps;
        let mut params: [*mut c_void; 5] = [
            &mut mp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut it as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.hc_sinkhorn_f32.launch(stream, (1, batch, 1), (1, 1, 1), 0, &mut params) }
    }

    pub fn hc_mix(
        &self,
        stream: &HipStream,
        st: &HipBuffer,
        blk: &HipBuffer,
        hc: &HipBuffer,
        out: &HipBuffer,
        ne: u32,
        mode: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut sp = st.as_device_ptr();
        let mut bp = blk.as_device_ptr();
        let mut hp = hc.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nm = ne;
        let mut md = mode;
        let mut params: [*mut c_void; 6] = [
            &mut sp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
        ];
        unsafe { self.hc_mix_f32.launch(stream, (ne.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn rope_yarn_mla(
        &self,
        stream: &HipStream,
        qf: &HipBuffer,
        kvr: &HipBuffer,
        kvc: &HipBuffer,
        step_meta: Option<&HipBuffer>,
        nh: u32,
        key_dim: u32,
        nope: u32,
        n_rot: u32,
        latent: u32,
        pos0: u32,
        kv_layer_off: u32,
        rope_base: f32,
        factor: f32,
        low: f32,
        high: f32,
        mscale: f32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut qp = qf.as_device_ptr();
        let mut krp = kvr.as_device_ptr();
        let mut kcp = kvc.as_device_ptr();
        let mut smp: *mut c_void = step_meta.map_or(std::ptr::null_mut(), |b| b.as_device_ptr());
        let mut nh_m = nh;
        let mut kd = key_dim;
        let mut np = nope;
        let mut nr = n_rot;
        let mut lt = latent;
        let mut p0 = pos0;
        let mut ko = kv_layer_off;
        let mut rb = rope_base;
        let mut fc = factor;
        let mut lw = low;
        let mut hi = high;
        let mut ms = mscale;
        let mut params: [*mut c_void; 16] = [
            &mut qp as *mut _ as *mut c_void,
            &mut krp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut smp as *mut _ as *mut c_void,
            &mut nh_m as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut lt as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut ko as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut fc as *mut _ as *mut c_void,
            &mut lw as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
        ];
        unsafe { self.rope_yarn_mla_f32.launch(stream, (nh + 1, batch, 1), (32, 1, 1), 0, &mut params) }
    }

    pub fn mla_attn(
        &self,
        stream: &HipStream,
        ql: &HipBuffer,
        qf: &HipBuffer,
        kvc: &HipBuffer,
        out: &HipBuffer,
        scratch: &HipBuffer,
        step_meta: Option<&HipBuffer>,
        nh: u32,
        key_dim: u32,
        nope: u32,
        n_rot: u32,
        latent: u32,
        pos0: u32,
        kv_layer_off: u32,
        kq_scale: f32,
        batch: u32,
    ) -> Result<(), HipError> {
        let max_by_buf = (scratch.size() / ((nh as usize) * (latent as usize + 2) * 4).max(1)) as u32;
        let n_t = pos0 + batch;
        let n_splits = if step_meta.is_some() && batch == 1 {
            8u32.min(max_by_buf).max(1)
        } else if batch == 1 && n_t >= 128 {
            (n_t / 64).clamp(1, 16).min(max_by_buf).max(1)
        } else {
            1
        };
        let chunk = n_t.div_ceil(n_splits);
        let mut qlp = ql.as_device_ptr();
        let mut qfp = qf.as_device_ptr();
        let mut kcp = kvc.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut sp = scratch.as_device_ptr();
        let mut smp: *mut c_void = step_meta.map_or(std::ptr::null_mut(), |b| b.as_device_ptr());
        let mut kd = key_dim;
        let mut np = nope;
        let mut nr = n_rot;
        let mut lt = latent;
        let mut p0 = pos0;
        let mut ko = kv_layer_off;
        let mut ks = kq_scale;
        let mut ch = chunk;
        let mut params: [*mut c_void; 14] = [
            &mut qlp as *mut _ as *mut c_void,
            &mut qfp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut smp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut lt as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut ko as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        unsafe { self.mla_attn_f16.launch(stream, (nh / 8, batch, n_splits), (256, 1, 1), 0, &mut params) }?;
        if n_splits > 1 {
            let mut sp2 = scratch.as_device_ptr();
            let mut op2 = out.as_device_ptr();
            let mut lt2 = latent;
            let mut ns = n_splits;
            let mut mp: [*mut c_void; 4] = [
                &mut sp2 as *mut _ as *mut c_void,
                &mut op2 as *mut _ as *mut c_void,
                &mut lt2 as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
            ];
            unsafe { self.mla_attn_merge_f32.launch(stream, (nh * batch, 1, 1), (256, 1, 1), 0, &mut mp) }?;
        }
        Ok(())
    }

    pub fn situ(
        &self,
        stream: &HipStream,
        gu: &HipBuffer,
        gu_off: u32,
        out: &HipBuffer,
        o_off: u32,
        n_ff: u32,
        scale: f32,
        beta: f32,
        lin_beta: f32,
    ) -> Result<(), HipError> {
        let mut gp = gu.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut go = gu_off;
        let mut oo = o_off;
        let mut nf = n_ff;
        let mut sc = scale;
        let mut bt = beta;
        let mut lb = lin_beta;
        let mut params: [*mut c_void; 8] = [
            &mut gp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut go as *mut _ as *mut c_void,
            &mut oo as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut bt as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void,
        ];
        unsafe { self.situ_f32.launch(stream, (n_ff.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn situ_id(
        &self,
        stream: &HipStream,
        gu: &HipBuffer,
        out: &HipBuffer,
        ids: &HipBuffer,
        scales: &HipBuffer,
        n_ff: u32,
        slot: u32,
        count: u32,
        beta: f32,
        lin_beta: f32,
    ) -> Result<(), HipError> {
        let mut gp = gu.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut sp = scales.as_device_ptr();
        let mut nf = n_ff;
        let mut sl = slot;
        let mut bt = beta;
        let mut lb = lin_beta;
        let mut params: [*mut c_void; 8] = [
            &mut gp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut bt as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void,
        ];
        unsafe { self.situ_id_f32.launch(stream, (n_ff.div_ceil(256), count, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn inkling_ctrl(
        &self,
        stream: &HipStream,
        cur: &HipBuffer,
        cur_off: u32,
        msg: &HipBuffer,
        msg_off: u32,
        gf: &HipBuffer,
        gf_off: u32,
        ne: u32,
    ) -> Result<(), HipError> {
        let mut cp = cur.as_device_ptr();
        let mut mp = msg.as_device_ptr();
        let mut gp = gf.as_device_ptr();
        let mut co = cur_off;
        let mut mo = msg_off;
        let mut go = gf_off;
        let mut nm = ne;
        let mut params: [*mut c_void; 7] = [
            &mut cp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut go as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
        ];
        unsafe { self.inkling_ctrl_f32.launch(stream, (ne.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn inkling_mix(
        &self,
        stream: &HipStream,
        blk: &HipBuffer,
        cur: &HipBuffer,
        q: &HipBuffer,
        out: &HipBuffer,
        ne: u32,
        blk_start: u32,
        n_blk: u32,
        n_q: u32,
        blk_stride: u32,
        tok_stride: u32,
        out_q_stride: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        let mut bp = blk.as_device_ptr();
        let mut cp = cur.as_device_ptr();
        let mut qp = q.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nm = ne;
        let mut bs = blk_start;
        let mut nb = n_blk;
        let mut bstr = blk_stride;
        let mut tstr = tok_stride;
        let mut ostr = out_q_stride;
        let mut params: [*mut c_void; 10] = [
            &mut bp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
            &mut bstr as *mut _ as *mut c_void,
            &mut tstr as *mut _ as *mut c_void,
            &mut ostr as *mut _ as *mut c_void,
        ];
        unsafe { self.inkling_mix_f32.launch(stream, (n_q, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn inkling_conv(
        &self,
        stream: &HipStream,
        inp: &HipBuffer,
        wt: &HipBuffer,
        dy: &HipBuffer,
        hist: &HipBuffer,
        out: &HipBuffer,
        inp_off: u32,
        dy_off: u32,
        hist_off: u32,
        out_off: u32,
        n_ch: u32,
        n_conv: u32,
        has_dyn: bool,
        head_ch: u32,
        n_tok: u32,
        inp_stride: u32,
        dy_stride: u32,
        out_stride: u32,
    ) -> Result<(), HipError> {
        let mut ip = inp.as_device_ptr();
        let mut wp = wt.as_device_ptr();
        let mut dp = dy.as_device_ptr();
        let mut hp = hist.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut io = inp_off;
        let mut doff = dy_off;
        let mut ho = hist_off;
        let mut oo = out_off;
        let mut nc = n_ch;
        let mut nv = n_conv;
        let mut hd = has_dyn as u32;
        let mut hc = head_ch;
        let mut nt = n_tok;
        let mut istr = inp_stride;
        let mut dstr = dy_stride;
        let mut ostr = out_stride;
        let mut params: [*mut c_void; 17] = [
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut io as *mut _ as *mut c_void,
            &mut doff as *mut _ as *mut c_void,
            &mut ho as *mut _ as *mut c_void,
            &mut oo as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut istr as *mut _ as *mut c_void,
            &mut dstr as *mut _ as *mut c_void,
            &mut ostr as *mut _ as *mut c_void,
        ];
        unsafe { self.inkling_conv_f32.launch(stream, (n_ch.div_ceil(32), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    pub fn inkling_kv_store(
        &self,
        stream: &HipStream,
        kc: &HipBuffer,
        vc: &HipBuffer,
        kcache: &HipBuffer,
        vcache: &HipBuffer,
        k_off: u32,
        v_off: u32,
        kv_dim: u32,
        n_head_kv: u32,
        hd: u32,
        is_swa: bool,
        cap: u32,
        pos: u32,
        kv_slot_off: u32,
        qk_clip: f32,
        eps: f32,
        n_tok: u32,
    ) -> Result<(), HipError> {
        let mut kp = kc.as_device_ptr();
        let mut vp = vc.as_device_ptr();
        let mut kcp = kcache.as_device_ptr();
        let mut vcp = vcache.as_device_ptr();
        let mut ko = k_off;
        let mut vo = v_off;
        let mut kd = kv_dim;
        let mut nkv = n_head_kv;
        let mut hdm = hd;
        let mut swa = is_swa as u32;
        let mut cp = cap;
        let mut ps = pos;
        let mut kso = kv_slot_off;
        let mut qc = qk_clip;
        let mut ep = eps;
        let mut params: [*mut c_void; 15] = [
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut vcp as *mut _ as *mut c_void,
            &mut ko as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hdm as *mut _ as *mut c_void,
            &mut swa as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut kso as *mut _ as *mut c_void,
            &mut qc as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.inkling_kv_store_f16.launch(stream, (n_head_kv, n_tok, 1), (128, 1, 1), 0, &mut params) }
    }

    pub fn inkling_attn(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kc: &HipBuffer,
        vc: &HipBuffer,
        r: &HipBuffer,
        sinks: &HipBuffer,
        gate: &HipBuffer,
        qclip: &HipBuffer,
        rclip: &HipBuffer,
        rbias: &HipBuffer,
        kcache: &HipBuffer,
        vcache: &HipBuffer,
        out: &HipBuffer,
        step_meta: Option<&HipBuffer>,
        q_off: u32,
        r_off: u32,
        s_off: u32,
        g_off: u32,
        n_head: u32,
        n_head_kv: u32,
        hd: u32,
        n_rel: u32,
        n_extent: u32,
        n_swa: u32,
        is_swa: bool,
        cap: u32,
        pos: u32,
        kv_slot_off: u32,
        qk_clip: f32,
        rel_clip: f32,
        tau: f32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut qp = q.as_device_ptr();
        let mut kp = kc.as_device_ptr();
        let mut vp = vc.as_device_ptr();
        let mut rp = r.as_device_ptr();
        let mut sp = sinks.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut qcp = qclip.as_device_ptr();
        let mut rcp = rclip.as_device_ptr();
        let mut rbp = rbias.as_device_ptr();
        let mut kcp = kcache.as_device_ptr();
        let mut vcp = vcache.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut smp: *mut c_void = step_meta.map_or(std::ptr::null_mut(), |b| b.as_device_ptr());
        let mut qo = q_off;
        let mut ro = r_off;
        let mut so = s_off;
        let mut go = g_off;
        let mut nh = n_head;
        let mut nkv = n_head_kv;
        let mut hdm = hd;
        let mut nr = n_rel;
        let mut nx = n_extent;
        let mut nsw = n_swa;
        let mut isw = is_swa as u32;
        let mut cp = cap;
        let mut ps = pos;
        let mut kso = kv_slot_off;
        let mut qc = qk_clip;
        let mut rc = rel_clip;
        let mut tu = tau;
        let mut ep = eps;
        let mut params: [*mut c_void; 31] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut qcp as *mut _ as *mut c_void,
            &mut rcp as *mut _ as *mut c_void,
            &mut rbp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut vcp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut smp as *mut _ as *mut c_void,
            &mut qo as *mut _ as *mut c_void,
            &mut ro as *mut _ as *mut c_void,
            &mut so as *mut _ as *mut c_void,
            &mut go as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hdm as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nx as *mut _ as *mut c_void,
            &mut nsw as *mut _ as *mut c_void,
            &mut isw as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut kso as *mut _ as *mut c_void,
            &mut qc as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut tu as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.inkling_attn_f16.launch(stream, (n_head, 1, 1), (128, 1, 1), 0, &mut params) }
    }

    pub fn inkling_attn_batch(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        r: &HipBuffer,
        sinks: &HipBuffer,
        gate: &HipBuffer,
        qclip: &HipBuffer,
        rclip: &HipBuffer,
        rbias: &HipBuffer,
        kcache: &HipBuffer,
        vcache: &HipBuffer,
        out: &HipBuffer,
        q_off: u32, q_stride: u32,
        r_off: u32, r_stride: u32,
        s_off: u32, s_stride: u32,
        g_off: u32, g_stride: u32,
        n_head: u32, n_head_kv: u32, hd: u32, n_rel: u32, n_extent: u32,
        n_swa: u32, is_swa: bool, cap: u32, pos: u32, kv_slot_off: u32,
        qk_clip: f32, rel_clip: f32, log_alpha: f32, log_floor: f32,
        n_tok: u32,
    ) -> Result<(), HipError> {
        let mut qp = q.as_device_ptr();
        let mut rp = r.as_device_ptr();
        let mut sp = sinks.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut qcp = qclip.as_device_ptr();
        let mut rcp = rclip.as_device_ptr();
        let mut rbp = rbias.as_device_ptr();
        let mut kcp = kcache.as_device_ptr();
        let mut vcp = vcache.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qo = q_off; let mut qs = q_stride;
        let mut ro = r_off; let mut rs = r_stride;
        let mut so = s_off; let mut ss = s_stride;
        let mut go = g_off; let mut gs = g_stride;
        let mut nh = n_head; let mut nkv = n_head_kv; let mut hdm = hd;
        let mut nr = n_rel; let mut nx = n_extent;
        let mut nsw = n_swa; let mut isw = is_swa as u32;
        let mut cp = cap; let mut ps = pos; let mut kso = kv_slot_off;
        let mut qc = qk_clip; let mut rc = rel_clip;
        let mut la = log_alpha; let mut lf = log_floor;
        let mut params: [*mut c_void; 32] = [
            &mut qp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut qcp as *mut _ as *mut c_void,
            &mut rcp as *mut _ as *mut c_void,
            &mut rbp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut vcp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qo as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut ro as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut so as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
            &mut go as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hdm as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nx as *mut _ as *mut c_void,
            &mut nsw as *mut _ as *mut c_void,
            &mut isw as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut kso as *mut _ as *mut c_void,
            &mut qc as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut la as *mut _ as *mut c_void,
            &mut lf as *mut _ as *mut c_void,
        ];
        unsafe { self.inkling_attn_batch_f16.launch(stream, (n_head, n_tok, 1), (128, 1, 1), 0, &mut params) }
    }
}
