//! Shared HIP C++ device prelude, unified 23-format single-element dequantizer,
//! and host-side Split-K helper shared across `ocak-hip` kernel modules.
use crate::runtime::HipBuffer;

/// Common HIP C++ typedefs, vector types, hardware FP16 conversions, `sdot4`,
/// `sub_bytes`, `lds_barrier`, FP4 LUT, and `warp_quant_q8_block`.
pub const HIP_PRELUDE: &str = r#"
typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef int                i32;
typedef signed char        i8;

struct __align__(16) u32x4 { u32 x, y, z, w; };
struct __align__(16) f32x4 { float x, y, z, w; };
struct __align__(8)  f32x2 { float x, y; };

__device__ __forceinline__ float f16_to_f32(u16 h) {
    union { u16 u; _Float16 f; } v;
    v.u = h;
    return (float)v.f;
}

__device__ __forceinline__ float f16_bits_to_f32(u16 h) {
    return f16_to_f32(h);
}

__device__ __forceinline__ u16 f32_to_f16(float x) {
    union { u16 u; _Float16 f; } v;
    v.f = (_Float16)x;
    return v.u;
}

__device__ __forceinline__ u32 pack_f16x2(float a, float b) {
    return (u32)f32_to_f16(a) | ((u32)f32_to_f16(b) << 16);
}

__device__ __forceinline__ float f16at_u8(const u8* __restrict__ w, u64 off) {
    u16 h = (u16)w[off] | ((u16)w[off + 1u] << 8);
    return f16_to_f32(h);
}

__device__ __forceinline__ float f16at(const u32* __restrict__ w32, u32 byte_off) {
    u32 word = w32[byte_off >> 2];
    u16 h = (u16)(word >> ((byte_off & 2u) << 3));
    return f16_to_f32(h);
}

// 4 bytes at any offset via two aligned 32-bit loads (buffers have 16-byte tail pad).
__device__ __forceinline__ u32 bytes4(const u32* __restrict__ w32, u32 byte_off) {
    u32 a = byte_off >> 2;
    u32 sh = (byte_off & 3u) << 3;
    return (w32[a] >> sh) | ((w32[a + 1u] << 1u) << (31u - sh));
}

// Sum across the 32 lanes of a wave, result in every lane (butterfly). On RDNA this stays in the register crossbar
// (DPP row_xmask within 16-lane rows, `permlanex16` across rows) instead of `ds_bpermute`, which goes through the
// LDS pipe: 5 of those per reduction dominated per-key attention loops. Every lane gets a bitwise-identical sum.
// DPP reduction that reproduces the legacy `__shfl_xor` butterfly order 16->8->4->2->1 exactly,
// so kernels converted from `__shfl_xor` stay bitwise-identical on gfx10/gfx11.
__device__ __forceinline__ float wave32_sum_f32_shfl_order(float v) {
#if defined(__GFX10__) || defined(__GFX11__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210u, 0xFEDCBA98u, false, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x168, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x164, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x162, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x161, 0xF, 0xF, false));
    return v;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
#endif
}

__device__ __forceinline__ float wave32_sum_f32(float v) {
#if defined(__GFX10__) || defined(__GFX11__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x161, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x162, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x164, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x168, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210u, 0xFEDCBA98u, false, false));
    return v;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
#endif
}

// Sum across the 8 lanes of a cluster (result in every lane), DPP-based on RDNA so it stays out of
// the LDS pipe like `wave32_sum_f32`; bitwise-identical to `__shfl_xor` 4->2->1.
__device__ __forceinline__ float wave8_sum_f32(float v) {
#if defined(__GFX10__) || defined(__GFX11__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x164, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x162, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x161, 0xF, 0xF, false));
    return v;
#else
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
#endif
}

// Per-byte (b - c) for packed bytes with b in [0, 127], c <= 0x7F: no cross-byte borrows.
__device__ __forceinline__ u32 sub_bytes(u32 x, u32 c) {
    return ((x | 0x80808080u) - c) ^ 0x80808080u;
}

__device__ __forceinline__ i32 sdot4(u32 a, u32 b, i32 acc) {
    return __builtin_amdgcn_sdot4((i32)a, (i32)b, acc, false);
}

// VOP3P v_dot4_i32_i8 with inline literal 0: avoids `v_mov_b32 vdst, 0` + `v_dot4c`.
// The inline-asm form below suits the dense / IQ matmuls, but it is opaque to the scheduler: in the
// grouped MoE matmuls (qmmg_*) it costs ~30% (Xing IQ3_XXS prefill 156 vs 224 tok/s), so that module
// is compiled with -DOCAK_SDOT4_ZERO_BUILTIN to use the plain builtin.
#ifdef OCAK_SDOT4_ZERO_BUILTIN
__device__ __forceinline__ i32 sdot4_zero(u32 a, u32 b) {
    return __builtin_amdgcn_sdot4((i32)a, (i32)b, 0, false);
}
#else
__device__ __forceinline__ i32 sdot4_zero(u32 a, u32 b) {
    i32 dst;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(dst) : "v"(a), "v"(b));
    return dst;
}
#endif

// Workgroup LDS-only barrier: avoids `buffer_gl0_inv` L0 cache flush from __syncthreads().
__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Bit-level NaN check (immune to -ffinite-math-only).
__device__ __forceinline__ bool is_nan_f32(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Four FP4 (E2M1, stored doubled: 0,1,2,3,4,6,8,12, sign in bit 3) values, one per byte of `nibs` (low nibble of
// each byte), to four signed bytes. The 8-entry magnitude table lives in two registers and is indexed with one
// `v_perm_b32` for all four bytes; negation is a per-byte (0 - m) with no cross-byte borrow (m <= 12 < 128).
__device__ __forceinline__ u32 pack4_fp4_u8(u32 nibs) {
    u32 mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, nibs & 0x07070707u);
    u32 neg = (0x80808080u - mag) ^ 0x80808080u;
    u32 m = ((nibs >> 3) & 0x01010101u) * 255u;
    return (mag & ~m) | (neg & m);
}

// Quantize one 32-element block held across 32 lanes (1 float per lane) into xq/xsc.
__device__ __forceinline__ void warp_quant_q8_block(
    float v, u32 lane, u32 blk, u32* __restrict__ xq, f32x4* __restrict__ xsc
) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float dx = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    i32 q = min(127, max(-127, __float2int_rn(v * inv)));

    i32 q1 = __shfl_down(q, 1, 32);
    i32 q2 = __shfl_down(q, 2, 32);
    i32 q3 = __shfl_down(q, 3, 32);
    if ((lane & 3u) == 0u) {
        xq[blk * 8u + (lane >> 2)] = (u32)(q & 0xFF)
            | ((u32)(q1 & 0xFF) << 8)
            | ((u32)(q2 & 0xFF) << 16)
            | ((u32)(q3 & 0xFF) << 24);
    }

    i32 s0 = (lane < 16u) ? q : 0;
    i32 s1 = (lane < 16u) ? 0 : q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
    }
    if (lane == 0u) {
        xsc[blk] = { dx, dx * (float)s0, dx * (float)s1, 0.0f };
    }
}
"#;

/// Unified single-element dequantizer supporting all 23 GGUF weight formats
/// (codes 0..=22 matching `HipWType::code()`). Shared by `dense_ops` and `moe_ops`.
pub const HIP_DEQUANT_ELEM: &str = r#"
__device__ __forceinline__ float dequant_elem(
    const u8* __restrict__ row,
    const u32* __restrict__ tbl,
    u32 col,
    u32 wtype
) {
    if (wtype == 0u) {
        return ((const float*)row)[col];
    } else if (wtype == 1u) {
        return f16at_u8(row, (u64)col * 2u);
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
    } else if (wtype == 22u) {
        // Q5_1: 24 bytes / 32
        u32 b = (col >> 5) * 24u, l = col & 31u;
        u32 qh = (u32)row[b + 4u] | ((u32)row[b + 5u] << 8) | ((u32)row[b + 6u] << 16) | ((u32)row[b + 7u] << 24);
        u8 q = row[b + 8u + (l & 15u)];
        u32 nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        return (float)(nib | (((qh >> l) & 1u) << 4)) * f16at_u8(row, b) + f16at_u8(row, b + 2u);
    } else if (wtype == 25u) {
        // Q2_0: 18 bytes / 64
        u32 b = (col >> 6) * 18u, l = col & 63u;
        u32 q = (row[b + 2u + (l >> 2)] >> (2u * (l & 3u))) & 3u;
        return f16at_u8(row, b) * (float)((i32)q - 1);
    } else {
        // PTQ1_0 (wtype == 23): 28 bytes / 128 (qs[24] + qh[2] + f16 d)
        static const u8 POW3[5] = {1u, 3u, 9u, 27u, 81u};
        u32 b = (col >> 7) * 28u;
        u32 l = col & 127u;
        float d = f16at_u8(row, b + 26u);
        u8 qb;
        u32 n;
        if (l < 80u) {
            n = l >> 4;
            qb = row[b + (l & 15u)];
        } else if (l < 120u) {
            u32 r = l - 80u;
            n = r >> 3;
            qb = row[b + 16u + (r & 7u)];
        } else {
            u32 r = l - 120u;
            n = r >> 1;
            qb = row[b + 24u + (r & 1u)];
        }
        u8 q = (u8)(qb * POW3[n]);
        i32 xi = (i32)(((u32)q * 3u) >> 8) - 1;
        return (float)xi * d;
    }
}

__device__ __forceinline__ float dequant_elem_any(
    const u8* __restrict__ row,
    const u32* __restrict__ tbl,
    u32 col,
    u32 wtype
) {
    return dequant_elem(row, tbl, col, wtype);
}
"#;

/// Concatenates `HIP_PRELUDE` (and optionally `HIP_DEQUANT_ELEM`) with a kernel module body.
pub fn with_prelude(body: &str, include_dequant: bool) -> String {
    let cap = HIP_PRELUDE.len() + if include_dequant { HIP_DEQUANT_ELEM.len() } else { 0 } + body.len() + 4;
    let mut s = String::with_capacity(cap);
    s.push_str(HIP_PRELUDE);
    if include_dequant {
        s.push_str(HIP_DEQUANT_ELEM);
    }
    s.push_str(body);
    s
}

/// Computes the Split-K factor for small-`m` tiled matmuls (`HipKernels` and `HipIqKernels`).
pub fn compute_split_k(gx: u32, gy: u32, kblocks: u32, out_elems: usize, split_buf: Option<&HipBuffer>) -> u32 {
    let Some(sb) = split_buf else {
        return 1;
    };
    if gx * gy == 0 {
        return 1;
    }
    if gx * gy < 40 && kblocks >= 16 {
        let target = 64u32.div_ceil(gx * gy).clamp(1, 8);
        let max_by_k = (kblocks / 8).max(1);
        let max_by_buf = (sb.size() / (out_elems * 4).max(1)) as u32;
        target.min(max_by_k).min(max_by_buf).max(1)
    } else {
        1
    }
}

/// Same as `compute_split_k` with the batch-derived grid Y capped for callers that need a fixed
/// arithmetic order independent of the launch batch (Qwen4 prefill keeps the 256-token reference).
pub fn compute_split_k_capped(gx: u32, gy: u32, gy_cap: u32, kblocks: u32, out_elems: usize, split_buf: Option<&HipBuffer>) -> u32 {
    compute_split_k(gx, gy.min(gy_cap.max(1)), kblocks, out_elems, split_buf)
}

/// True for RDNA3 / RDNA4 targets, which have neither `v_dot4_i32_i8` / `__builtin_amdgcn_sdot4` (only the mixed-sign
/// iu8 form) nor `s_waitcnt lgkmcnt` on gfx12.
pub fn needs_portable_prelude(gfx_arch: &str) -> bool {
    gfx_arch.starts_with("gfx11") || gfx_arch.starts_with("gfx12")
}

/// The body of `lds_barrier` in the prelude, as the rewrites below look for it.
const LDS_BARRIER_ASM: &str = "asm volatile(\"s_waitcnt lgkmcnt(0)\\n\\ts_barrier\" ::: \"memory\");";

/// The source to compile for `gfx_arch`. RDNA2 gets it unchanged.
pub fn source_for_arch<'a>(src: &'a str, gfx_arch: &str) -> std::borrow::Cow<'a, str> {
    if needs_portable_prelude(gfx_arch) {
        portable_for_rdna3(src).into()
    } else if gfx_arch.starts_with("gfx101") {
        // RDNA1: an RX 5500 XT (gfx1012) now and then computes NaN in the Q4_K prompt kernel (issue #172). The
        // hand-written barrier is invisible to the compiler and lets global loads stay open across it, so these
        // cards get the compiler's own barrier, which waits for them.
        src.replace(LDS_BARRIER_ASM, "__syncthreads();").into()
    } else {
        src.into()
    }
}

/// Rewrites the RDNA2-only pieces of the prelude for RDNA3 / RDNA4: `sdot4` on the iu8 dot, the plain-builtin
/// `sdot4_zero` branch (via a prepended define) and a `__syncthreads` based `lds_barrier`. It is applied to the
/// source only for those targets, because even comment-only edits to the shared prelude shift RDNA2 code
/// generation by ~1.7% on dense decode. Run on gfx1200, only compile-checked for gfx1100 and gfx1201.
pub fn portable_for_rdna3(src: &str) -> String {
    let dot = "return __builtin_amdgcn_sdot4((i32)a, (i32)b, acc, false);";
    let dot_zero = "return __builtin_amdgcn_sdot4((i32)a, (i32)b, 0, false);";
    // Both operands signed: the same integer as `sdot4`.
    let iu8_dot = "return __builtin_amdgcn_sudot4(true, (i32)a, true, (i32)b, acc, false);";
    let mut out = String::with_capacity(src.len() + 256);
    out.push_str("#define OCAK_SDOT4_ZERO_BUILTIN 1\n");
    out.push_str(
        &src.replace(dot, iu8_dot)
            .replace(dot_zero, "return sdot4(a, b, 0);")
            .replace(LDS_BARRIER_ASM, "__syncthreads();"),
    );
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn rdna3_rewrite_removes_unsupported_instructions() {
        let src = super::HIP_PRELUDE;
        let out = super::portable_for_rdna3(src);
        assert!(!out.contains("__builtin_amdgcn_sdot4((i32)a, (i32)b, acc"), "sdot4 builtin left in");
        assert!(
            !out.contains("__builtin_amdgcn_sdot4((i32)a, (i32)b, 0"),
            "sdot4_zero builtin left in"
        );
        assert_eq!(
            out.matches("__builtin_amdgcn_sudot4(true, (i32)a, true, (i32)b, acc, false)")
                .count(),
            1,
            "sdot4 must be one instruction"
        );
        assert!(!out.contains("s_waitcnt lgkmcnt"), "lgkmcnt asm left in");
        assert!(
            src.contains("s_waitcnt lgkmcnt"),
            "original barrier text changed: update the rewrite"
        );
        assert!(out.starts_with("#define OCAK_SDOT4_ZERO_BUILTIN 1"));
        assert!(super::needs_portable_prelude("gfx1100") && super::needs_portable_prelude("gfx1201"));
        assert!(!super::needs_portable_prelude("gfx1031"));
    }

    #[test]
    fn rdna1_gets_the_compiler_barrier_and_rdna2_the_same_source() {
        let src = super::HIP_PRELUDE;
        let rdna1 = super::source_for_arch(src, "gfx1012");
        assert!(!rdna1.contains("s_waitcnt"), "hand-written barrier left in");
        assert!(rdna1.contains("__builtin_amdgcn_sdot4"), "RDNA1 has no mixed-sign dot");
        assert_eq!(super::source_for_arch(src, "gfx1031"), src);
        assert!(super::source_for_arch(src, "gfx1200").contains("__builtin_amdgcn_sudot4"));
    }
}
