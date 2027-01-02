//! HIP C++ kernels for MoE routing, indexed/grouped expert matmuls, `xing4_0` (MLA +
//! Hyper-Connections), and `inkling2_loop` (depth-mixing, dynamic conv, clipped attention, SiTU).
#![allow(clippy::too_many_arguments)]
use crate::ffi::HipError;
use crate::kernels::HipWType;
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use std::ffi::c_void;
use std::sync::Arc;

const MOE_OPS_SRC: &str = r#"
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

__device__ __forceinline__ u32 load_u32_u8(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

// Four IQ4 codes (low nibble of each byte) -> four signed bytes via two `v_perm_b32` lookups
// (KVALUES_IQ4NL first/second 8 entries) and a per-byte bit-3 blend.
__device__ __forceinline__ u32 pack4_iq4(u32 nibs) {
    u32 x = nibs & 0x0F0F0F0Fu;
    u32 idx = x & 0x07070707u;
    u32 a = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, idx);
    u32 b = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, idx);
    u32 m = ((x >> 3) & 0x01010101u) * 0xFFu;
    return (a & ~m) | (b & m);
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
    __shared__ float sp[256];
    __shared__ float wv[8];
    __shared__ u32   wi[8];
    __shared__ u32   wk[8];
    __shared__ u32   best_idx;
    __shared__ float sel_p[256];
    u32 b = blockIdx.y;
    u32 e = threadIdx.x;
    u32 ws = (u32)warpSize;
    u32 warp = e / ws;
    u32 lane = e & (ws - 1u);
    u32 nwarps = 256u / ws;
    u32 lg_off = b * n_exp;
    u32 out_off = b * n_used;
    bool alive = e < n_exp;
    float v = 0.0f;
    if (alive) {
        float p = 1.0f / (1.0f + expf(-logits[lg_off + e]));
        v = p + ((has_bias != 0u) ? bias[e] : 0.0f);
        sp[e] = p;
    }

    // Iterative wave-max + __ballot selection preserving exact tie & NaN semantics:
    // finite/-inf values always beat NaN; ties and NaN-vs-NaN break to the lowest index.
    for (u32 k = 0u; k < n_used; k++) {
        unsigned long long any_alive = __ballot(alive);
        u32 widx = 0xFFFFFFFFu;
        float smax = 0.0f;
        u32 wkind = 0u;
        if (any_alive != 0ULL) {
            bool is_num = alive && !is_nan_f32(v);
            unsigned long long any_num = __ballot(is_num);
            if (any_num != 0ULL) {
                u32 first_lane = (u32)(__ffsll((unsigned long long int)any_num) - 1);
                float fallback = __shfl(v, (int)first_lane, (int)ws);
                float cur = is_num ? v : fallback;
                smax = cur;
                for (int off = (int)(ws >> 1); off > 0; off >>= 1) {
                    smax = fmaxf(smax, __shfl_xor(smax, off, (int)ws));
                }
                unsigned long long eq = __ballot(is_num && cur == smax);
                widx = warp * ws + (u32)(__ffsll((unsigned long long int)eq) - 1);
                wkind = 2u;
            } else {
                widx = warp * ws + (u32)(__ffsll((unsigned long long int)any_alive) - 1);
                wkind = 1u;
            }
        }
        if (lane == 0u) {
            wv[warp] = smax;
            wi[warp] = widx;
            wk[warp] = wkind;
        }
        lds_barrier();
        if (e == 0u) {
            float mv = 0.0f;
            u32 mi = 0xFFFFFFFFu;
            u32 mk = 0u;
            for (u32 w = 0u; w < nwarps; w++) {
                u32 ck = wk[w];
                if (ck == 0u) continue;
                u32 ci = wi[w];
                float cv = wv[w];
                bool better = (ck > mk)
                    || (ck == mk && ((ck == 2u) ? ((cv > mv) || (cv == mv && ci < mi)) : (ci < mi)));
                if (better) {
                    mk = ck;
                    mv = cv;
                    mi = ci;
                }
            }
            best_idx = mi;
            ids[out_off + k] = mi;
            sel_p[k] = sp[mi];
        }
        lds_barrier();
        if (e == best_idx) alive = false;
    }

    if (e < n_used) {
        float wsum = 0.0f;
        for (u32 k = 0u; k < n_used; k++) wsum += sel_p[k];
        float mult = (norm_w != 0u) ? (scale / (wsum + 1e-20f)) : scale;
        weights[out_off + e] = sel_p[e] * mult;
    }
}

extern "C" __global__ __launch_bounds__(256)
void moe_topk_softmax_f32(
    const float* __restrict__ logits,
    u32* __restrict__ ids,
    float* __restrict__ weights,
    u32 n_exp,
    u32 n_used,
    float scale,
    const float* __restrict__ escale,
    u32 has_escale
) {
    __shared__ float sl[256];
    __shared__ float wv[8];
    __shared__ u32   wi[8];
    __shared__ u32   wk[8];
    __shared__ u32   best_idx;
    __shared__ u32   sel_id[256];
    __shared__ float sel_lg[256];
    u32 b = blockIdx.y;
    u32 e = threadIdx.x;
    u32 ws = (u32)warpSize;
    u32 warp = e / ws;
    u32 lane = e & (ws - 1u);
    u32 nwarps = 256u / ws;
    u32 lg_off = b * n_exp;
    u32 out_off = b * n_used;
    bool alive = e < n_exp;
    float v = 0.0f;
    if (alive) {
        v = logits[lg_off + e];
        sl[e] = v;
    }

    for (u32 k = 0u; k < n_used; k++) {
        unsigned long long any_alive = __ballot(alive);
        u32 widx = 0xFFFFFFFFu;
        float smax = 0.0f;
        u32 wkind = 0u;
        if (any_alive != 0ULL) {
            bool is_num = alive && !is_nan_f32(v);
            unsigned long long any_num = __ballot(is_num);
            if (any_num != 0ULL) {
                u32 first_lane = (u32)(__ffsll((unsigned long long int)any_num) - 1);
                float fallback = __shfl(v, (int)first_lane, (int)ws);
                float cur = is_num ? v : fallback;
                smax = cur;
                for (int off = (int)(ws >> 1); off > 0; off >>= 1) {
                    smax = fmaxf(smax, __shfl_xor(smax, off, (int)ws));
                }
                unsigned long long eq = __ballot(is_num && cur == smax);
                widx = warp * ws + (u32)(__ffsll((unsigned long long int)eq) - 1);
                wkind = 2u;
            } else {
                widx = warp * ws + (u32)(__ffsll((unsigned long long int)any_alive) - 1);
                wkind = 1u;
            }
        }
        if (lane == 0u) {
            wv[warp] = smax;
            wi[warp] = widx;
            wk[warp] = wkind;
        }
        lds_barrier();
        if (e == 0u) {
            float mv = 0.0f;
            u32 mi = 0xFFFFFFFFu;
            u32 mk = 0u;
            for (u32 w = 0u; w < nwarps; w++) {
                u32 ck = wk[w];
                if (ck == 0u) continue;
                u32 ci = wi[w];
                float cv = wv[w];
                bool better = (ck > mk)
                    || (ck == mk && ((ck == 2u) ? ((cv > mv) || (cv == mv && ci < mi)) : (ci < mi)));
                if (better) {
                    mk = ck;
                    mv = cv;
                    mi = ci;
                }
            }
            best_idx = mi;
            ids[out_off + k] = mi;
            sel_id[k] = mi;
            sel_lg[k] = sl[mi];
        }
        lds_barrier();
        if (e == best_idx) alive = false;
    }

    if (e < n_used) {
        float mx = sel_lg[0];
        float wsum = 0.0f;
        for (u32 k = 0u; k < n_used; k++) wsum += expf(sel_lg[k] - mx);
        float es = (has_escale != 0u) ? escale[sel_id[e]] : 1.0f;
        weights[out_off + e] = expf(sel_lg[e] - mx) / wsum * scale * es;
    }
}

// Fused single-token MoE top-k softmax + shared-expert SwiGLU + Q8. Block 0 runs the
// `moe_topk_softmax_f32` selection (batch 1, no expert scale) while all blocks run the
// `swiglu_q8_f32` work in parallel; grid (swiglu_blocks,1,1), block (256,1,1).
extern "C" __global__ __launch_bounds__(256)
void moe_topk_swiglu_q8_f32(
    const float* __restrict__ logits,
    u32* __restrict__ ids,
    float* __restrict__ weights,
    u32 n_exp,
    u32 n_used,
    float scale,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n
) {
    u32 lid = threadIdx.x;
    u32 ws = (u32)warpSize;
    u32 warp = lid / ws;
    u32 lane = lid & (ws - 1u);
    if (blockIdx.x == 0u) {
        __shared__ float sl[256];
        __shared__ float wv[8];
        __shared__ u32   wi[8];
        __shared__ u32   wk[8];
        __shared__ u32   best_idx;
        __shared__ u32   sel_id[256];
        __shared__ float sel_lg[256];
        u32 e = lid;
        u32 nwarps = 256u / ws;
        bool alive = e < n_exp;
        float v = 0.0f;
        if (alive) {
            v = logits[e];
            sl[e] = v;
        }
        for (u32 k = 0u; k < n_used; k++) {
            unsigned long long any_alive = __ballot(alive);
            u32 widx = 0xFFFFFFFFu;
            float smax = 0.0f;
            u32 wkind = 0u;
            if (any_alive != 0ULL) {
                bool is_num = alive && !is_nan_f32(v);
                unsigned long long any_num = __ballot(is_num);
                if (any_num != 0ULL) {
                    u32 first_lane = (u32)(__ffsll((unsigned long long int)any_num) - 1);
                    float fallback = __shfl(v, (int)first_lane, (int)ws);
                    float cur = is_num ? v : fallback;
                    smax = cur;
                    for (int off = (int)(ws >> 1); off > 0; off >>= 1) {
                        smax = fmaxf(smax, __shfl_xor(smax, off, (int)ws));
                    }
                    unsigned long long eq = __ballot(is_num && cur == smax);
                    widx = warp * ws + (u32)(__ffsll((unsigned long long int)eq) - 1);
                    wkind = 2u;
                } else {
                    widx = warp * ws + (u32)(__ffsll((unsigned long long int)any_alive) - 1);
                    wkind = 1u;
                }
            }
            if (lane == 0u) {
                wv[warp] = smax;
                wi[warp] = widx;
                wk[warp] = wkind;
            }
            lds_barrier();
            if (e == 0u) {
                float mv = 0.0f;
                u32 mi = 0xFFFFFFFFu;
                u32 mk = 0u;
                for (u32 w = 0u; w < nwarps; w++) {
                    u32 ck = wk[w];
                    if (ck == 0u) continue;
                    u32 ci = wi[w];
                    float cv = wv[w];
                    bool better = (ck > mk)
                        || (ck == mk && ((ck == 2u) ? ((cv > mv) || (cv == mv && ci < mi)) : (ci < mi)));
                    if (better) {
                        mk = ck;
                        mv = cv;
                        mi = ci;
                    }
                }
                best_idx = mi;
                ids[k] = mi;
                sel_id[k] = mi;
                sel_lg[k] = sl[mi];
            }
            lds_barrier();
            if (e == best_idx) alive = false;
        }
        if (e < n_used) {
            float mx = sel_lg[0];
            float wsum = 0.0f;
            for (u32 k = 0u; k < n_used; k++) wsum += expf(sel_lg[k] - mx);
            weights[e] = expf(sel_lg[e] - mx) / wsum * scale;
        }
    }
    u32 blk = blockIdx.x * 8u + warp;
    if (blk >= ((n + 31u) >> 5)) return;
    u32 idx = blk * 32u + lane;
    float vv = 0.0f;
    if (idx < n) {
        float g = gate[idx];
        vv = (g / (1.0f + __expf(-g))) * up[idx];
        out[idx] = vv;
    }
    warp_quant_q8_block(vv, lane, blk, xq, xsc);
}

// Gated GELU over fused gate|up rows: row r holds ff gate values followed by ff up values.
extern "C" __global__ __launch_bounds__(256)
void geglu_split_f32(
    const float* __restrict__ gu,
    float* __restrict__ out,
    u32 rows,
    u32 ff
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 total = rows * ff;
    if (i >= total) return;
    u32 r = i / ff;
    u32 c = i - r * ff;
    float g = gu[(u64)r * (2u * ff) + c];
    float u = gu[(u64)r * (2u * ff) + ff + c];
    float t = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    t = fminf(fmaxf(t, -20.0f), 20.0f);
    out[i] = 0.5f * g * (1.0f + tanhf(t)) * u;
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
        if (j < cap) list[n_groups + e * cap + j] = i;
    }
    lds_barrier();
    if (tid < n_groups) list[tid] = min(cnt[tid], cap);
}


// Expert cache (see ocak-vk/shaders/moe_cache_resolve.comp): maps routed expert ids to slots of a small VRAM
// cache holding a subset of a layer's experts, LRU-evicting the rest.
//   state[0] = use counter, state[1 .. 1+E) = table (slot + 1, 0 = absent), then owner (expert + 1) and stamp per
//   slot, then running (hits, misses) totals. misses[0] = number of misses, then (expert, slot) pairs.
extern "C" __global__ __launch_bounds__(128)
void moe_cache_resolve(
    const u32* __restrict__ ids,
    u32* __restrict__ state,
    u32* __restrict__ slot_ids,
    u32* __restrict__ misses,
    u32 n_used,
    u32 n_expert,
    u32 n_slots
) {
    __shared__ u32 red[128];
    __shared__ u32 pending[128];
    u32 tid = threadIdx.x;
    u32 clk = state[0] + 1u;
    u32 tbl = 1u;
    u32 own = 1u + n_expert;
    u32 stp = own + n_slots;
    if (tid < 32u) pending[tid] = 0u;
    lds_barrier();
    if (tid < n_used) {
        u32 e = ids[tid];
        u32 t = state[tbl + e];
        if (t != 0u) {
            state[stp + t - 1u] = clk;
            slot_ids[tid] = t - 1u;
        } else {
            pending[tid] = 1u;
        }
    }
    __threadfence_block();
    lds_barrier();
    u32 nm = 0u;
    for (u32 i = 0u; i < n_used; i++) {
        if (pending[i] == 0u) continue;
        u32 again = state[tbl + ids[i]];
        if (again != 0u) {
            if (tid == 0u) slot_ids[i] = again - 1u;
            continue;
        }
        u32 st = (tid < n_slots) ? state[stp + tid] : 0xFFFFFFFFu;
        if (st == clk) st = 0xFFFFFFFFu;
        red[tid] = st;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1) {
            if (tid < s) red[tid] = min(red[tid], red[tid + s]);
            lds_barrier();
        }
        u32 mn = red[0];
        lds_barrier();
        red[tid] = (tid < n_slots && st == mn) ? tid : 0xFFFFFFFFu;
        lds_barrier();
        for (u32 s = 64u; s > 0u; s >>= 1) {
            if (tid < s) red[tid] = min(red[tid], red[tid + s]);
            lds_barrier();
        }
        if (tid == 0u) {
            u32 v = red[0];
            u32 e = ids[i];
            u32 old = state[own + v];
            if (old != 0u) state[tbl + old - 1u] = 0u;
            state[tbl + e] = v + 1u;
            state[own + v] = e + 1u;
            state[stp + v] = clk;
            slot_ids[i] = v;
            misses[1u + 2u * nm] = e;
            misses[2u + 2u * nm] = v;
        }
        nm++;
        __threadfence_block();
        lds_barrier();
    }
    if (tid == 0u) {
        misses[0] = nm;
        state[0] = clk;
        state[stp + n_slots] += n_used - nm;
        state[stp + n_slots + 1u] += nm;
    }
}

// Copies the experts moe_cache_resolve found missing from the host-resident tensors into their cache slots.
// Block (j, c) copies chunk c of miss j (two tensors, sizes in 16-byte units).
extern "C" __global__ __launch_bounds__(256)
void moe_cache_fill(
    const u32* __restrict__ misses,
    const uint4* __restrict__ src_a,
    uint4* __restrict__ dst_a,
    const uint4* __restrict__ src_b,
    uint4* __restrict__ dst_b,
    u32 a_vec4,
    u32 b_vec4,
    u32 n_chunks
) {
    u32 j = blockIdx.x;
    if (j >= misses[0]) return;
    u32 e = misses[1u + 2u * j];
    u32 slot = misses[2u + 2u * j];
    u32 stride = n_chunks * 256u;
    u32 first = blockIdx.y * 256u + threadIdx.x;
    for (u32 i = first; i < a_vec4; i += stride) dst_a[(u64)slot * a_vec4 + i] = src_a[(u64)e * a_vec4 + i];
    for (u32 i = first; i < b_vec4; i += stride) dst_b[(u64)slot * b_vec4 + i] = src_b[(u64)e * b_vec4 + i];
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
    ss = wave32_sum_f32_shfl_order(ss);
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

// Strided batched RMSNorm with a per-row weight stride, also writing the Q8 form of the output with
// the same block layout and per-block math as `quant_q8` (so it is bit-identical to norm + quant_q8).
// Requires n % 32 == 0 (each warp covers whole Q8 blocks).
extern "C" __global__ __launch_bounds__(256)
void rms_norm_strided_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 x_off,
    u32 x_stride,
    u32 w_stride,
    u32 y_off,
    u32 y_stride,
    u32 n,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 row = blockIdx.x;
    const float* xr = x + (u64)x_off + (u64)row * x_stride;
    const float* wr = w + (u64)row * w_stride;
    float* yr = y + (u64)y_off + (u64)row * y_stride;
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = xr[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = wave32_sum_f32(ss);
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
        float v = xr[i] * scale * wr[i];
        yr[i] = v;
        warp_quant_q8_block(v, lid & 31u, (y_off + row * y_stride + i) >> 5, xq, xsc);
    }
}

// Grouped per-stream RMSNorm+Q8: one block per (token, stream), preserving rms_norm_strided_q8_f32 math.
extern "C" __global__ __launch_bounds__(256)
void rms_norm_hc_batch_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n_embd,
    u32 hc,
    u32 batch,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 idx = blockIdx.x; // t*hc + s
    u32 t = idx / hc;
    u32 s = idx % hc;
    if (t >= batch) return;
    u32 ch = hc * n_embd;
    const float* xr = x + (u64)(s * n_embd) + (u64)t * ch;
    const float* wr = w + (u64)(s * n_embd);
    float* yr = y + (u64)(s * n_embd) + (u64)t * ch;
    float ss = 0.0f;
    for (u32 i = lid; i < n_embd; i += 256u) {
        float v = xr[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = wave32_sum_f32(ss);
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float scale = rsqrtf(smem[0] / (float)n_embd + eps);
    for (u32 i = lid; i < n_embd; i += 256u) {
        float v = xr[i] * scale * wr[i];
        yr[i] = v;
        u32 yoff = s * n_embd + t * ch;
        warp_quant_q8_block(v, lid & 31u, (yoff + i) >> 5, xq, xsc);
    }
}

// Batched hc_combine_f32 + rms_norm_hc_batch_q8_f32: res[t][s*n+d] += 2*sigmoid(inject[t*hc+s])*y[t*n+d],
// then per-stream RMSNorm of the updated res into out[t][s*n..] with its Q8 form. Bit-identical to
// `hc_combine_batch_f32` then `rms_norm_hc_batch_q8_f32`.
// Grid: (batch*hc, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hc_combine_norm_batch_q8_f32(
    float* __restrict__ res,
    const float* __restrict__ y,
    const float* __restrict__ inject,
    const float* __restrict__ w,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc,
    u32 batch,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 idx = blockIdx.x;
    u32 t = idx / hc;
    u32 s = idx % hc;
    if (t >= batch) return;
    u32 ch = hc * n;
    float* rr = res + (u64)t * ch + (u64)s * n;
    const float* yr = y + (u64)t * n;
    const float* wr = w + (u64)s * n;
    float* orow = out + (u64)t * ch + (u64)s * n;
    float gw = 2.0f / (1.0f + __expf(-inject[(u64)t * hc + s]));
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = __fmaf_rn(gw, yr[i], rr[i]);
        rr[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = wave32_sum_f32(ss);
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float scale = rsqrtf(smem[0] / (float)n + eps);
    u32 yoff = s * n + t * ch;
    for (u32 i = lid; i < n; i += 256u) {
        float v = rr[i] * scale * wr[i];
        orow[i] = v;
        warp_quant_q8_block(v, lid & 31u, (yoff + i) >> 5, xq, xsc);
    }
}

// Batched FFN epilogue + rms_norm_hc_batch_q8: res[t][s*n+d] += 2*sigmoid(inject[t*hc+s]) *
// (routed[t][d] + sg[t]*shared[t][d]), then per-stream RMSNorm of updated res into out (+Q8).
// Bit-identical to `hc_combine_scaled_add_batch_f32` then `rms_norm_hc_batch_q8_f32`.
// Grid: (batch*hc, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hc_ffn_combine_norm_batch_q8_f32(
    float* __restrict__ res,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inject,
    const float* __restrict__ w,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc,
    u32 batch,
    float eps
) {
    __shared__ float smem[8];
    u32 lid = threadIdx.x;
    u32 idx = blockIdx.x;
    u32 t = idx / hc;
    u32 s = idx % hc;
    if (t >= batch) return;
    u32 ch = hc * n;
    float* rr = res + (u64)t * ch + (u64)s * n;
    const float* rout = routed + (u64)t * n;
    const float* sh = shared + (u64)t * n;
    const float* wr = w + (u64)s * n;
    float* orow = out + (u64)t * ch + (u64)s * n;
    float gw = 2.0f / (1.0f + __expf(-inject[(u64)t * hc + s]));
    float sgv = sg[t];
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float val = __fmaf_rn(sgv, sh[i], rout[i]);
        float v = __fmaf_rn(gw, val, rr[i]);
        rr[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = wave32_sum_f32(ss);
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    lds_barrier();
    if (lid < 8u) {
        float v = smem[lid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[lid] = v;
    }
    lds_barrier();
    float scale = rsqrtf(smem[0] / (float)n + eps);
    u32 yoff = s * n + t * ch;
    for (u32 i = lid; i < n; i += 256u) {
        float v = rr[i] * scale * wr[i];
        orow[i] = v;
        warp_quant_q8_block(v, lid & 31u, (yoff + i) >> 5, xq, xsc);
    }
}

// Combined hc_combine_f32 + rms_norm_strided_q8_f32.
// res[s*n+d] += 2/(1+exp(-inject[s])) * y[d], then RMSNorm(res[s*n..]) * norm_w[s*n+d] with the Q8
// form written in the same launch (bit-identical to hc_combine then rms_norm_strided_q8).
// Grid: (hc,1,1), Block: (256,1,1); n must be a multiple of 32.
extern "C" __global__ __launch_bounds__(256)
void hc_combine_norm_q8_f32(
    float* __restrict__ res,
    const float* __restrict__ y,
    const float* __restrict__ inject,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc,
    float eps
) {
    __shared__ float smem[8];
    u32 s = blockIdx.x;
    u32 lid = threadIdx.x;
    if (s >= hc) return;
    float* rr = res + (u64)s * n;
    const float* wr = norm_w + (u64)s * n;
    float* yr = out + (u64)s * n;
    float gw = 2.0f / (1.0f + __expf(-inject[s]));
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float v = __fmaf_rn(gw, y[i], rr[i]);
        rr[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = wave32_sum_f32(ss);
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
        float v = rr[i] * scale * wr[i];
        yr[i] = v;
        warp_quant_q8_block(v, lid & 31u, (s * n + i) >> 5, xq, xsc);
    }
}

// Combined FFN epilogue + rms_norm_strided_q8: `hc_scaled_add_combine_f32` (routed + shared +
// scalar gate, residual update) followed by the per-stream RMSNorm + Q8 write. Bit-identical to
// `hc_scaled_add_combine_f32` then `rms_norm_strided_q8_f32`. Grid: (hc,1,1), Block: (256,1,1).
extern "C" __global__ __launch_bounds__(256)
void hc_ffn_combine_norm_q8_f32(
    float* __restrict__ res,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inject,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc,
    float eps
) {
    __shared__ float smem[8];
    u32 s = blockIdx.x;
    u32 lid = threadIdx.x;
    if (s >= hc) return;
    float* rr = res + (u64)s * n;
    const float* wr = norm_w + (u64)s * n;
    float* yr = out + (u64)s * n;
    float gw = 2.0f / (1.0f + __expf(-inject[s]));
    float sgv = sg[0];
    float ss = 0.0f;
    for (u32 i = lid; i < n; i += 256u) {
        float val = __fmaf_rn(sgv, shared[i], routed[i]);
        float v = __fmaf_rn(gw, val, rr[i]);
        rr[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = wave32_sum_f32(ss);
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
        float v = rr[i] * scale * wr[i];
        yr[i] = v;
        warp_quant_q8_block(v, lid & 31u, (s * n + i) >> 5, xq, xsc);
    }
}

// Fused add_scaled_id_f32 (count=1, overwrite=false) + hc_combine_f32:
// val[d] = fma(sg[0], shared[d], routed[d]); res[s*n+d] = fma(2/(1+exp(-inject[s])), val[d], res[s*n+d]).
// Grid: (n.div_ceil(256),1,1), Block: (256,1,1).
extern "C" __global__ __launch_bounds__(256)
void hc_scaled_add_combine_f32(
    float* __restrict__ res,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inject,
    u32 n,
    u32 hc
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float val = __fmaf_rn(sg[0], shared[i], routed[i]);
    for (u32 s = 0u; s < hc; s++) {
        u32 idx = s * n + i;
        res[idx] = __fmaf_rn(2.0f / (1.0f + __expf(-inject[s])), val, res[idx]);
    }
}

// `hc_reduce_f32` + `quant_q8` fused: mixed[d] = mean_s(xn[s*n+d] * sigmoid(gate[s*n+d]))
// and the same Q8 packed/scaled form written to xq/xsc. Bit-identical to the two separate kernels.
// Grid: (n_blocks.div_ceil(32), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hc_reduce_q8_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc
) {
    u32 gid = blockIdx.x * 256u + threadIdx.x;
    u32 blk = gid >> 3;
    u32 lane = gid & 7u;
    u32 n_blocks = n >> 5;
    if (blk >= n_blocks) return;
    u32 d0 = gid * 4u;
    float v[4];
    for (u32 q = 0u; q < 4u; q++) {
        u32 d = d0 + q;
        float acc = 0.0f;
        for (u32 s = 0u; s < hc; s++) {
            float g = gate[s * n + d];
            acc = __fmaf_rn(xn[s * n + d], 1.0f / (1.0f + __expf(-g)), acc);
        }
        v[q] = acc * (1.0f / (float)hc);
        mixed[d] = v[q];
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
    float dx = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    i32 q0 = min(127, max(-127, __float2int_rn(v[0] * inv)));
    i32 q1 = min(127, max(-127, __float2int_rn(v[1] * inv)));
    i32 q2 = min(127, max(-127, __float2int_rn(v[2] * inv)));
    i32 q3 = min(127, max(-127, __float2int_rn(v[3] * inv)));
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

// Batched `hc_reduce_f32` + `quant_q8` fused: mixed[t][d] = mean_s(xn[t][s*n+d] * sigmoid(gate[t][s*n+d]))
// and the contiguous Q8 form of mixed ([batch][n]) written to xq/xsc. Bit-identical to the two kernels.
// Grid: (n.div_ceil(1024), batch, 1), Block: (256, 1, 1); n must be a multiple of 32.
extern "C" __global__ __launch_bounds__(256)
void hc_reduce_batch_q8_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 n,
    u32 hc,
    u32 batch
) {
    u32 t = blockIdx.y;
    if (t >= batch) return;
    u32 gid = blockIdx.x * 256u + threadIdx.x;
    u32 n_threads_row = n >> 2;
    if (gid >= n_threads_row) return;
    const float* xr = xn + (u64)t * hc * n;
    const float* gr = gate + (u64)t * hc * n;
    float* mr = mixed + (u64)t * n;
    u32 d0 = gid * 4u;
    float v[4];
    for (u32 q = 0u; q < 4u; q++) {
        u32 d = d0 + q;
        float acc = 0.0f;
        for (u32 s = 0u; s < hc; s++) {
            float g = gr[s * n + d];
            acc = __fmaf_rn(xr[s * n + d], 1.0f / (1.0f + __expf(-g)), acc);
        }
        v[q] = acc * (1.0f / (float)hc);
        mr[d] = v[q];
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
    float dx = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    i32 q0 = min(127, max(-127, __float2int_rn(v[0] * inv)));
    i32 q1 = min(127, max(-127, __float2int_rn(v[1] * inv)));
    i32 q2 = min(127, max(-127, __float2int_rn(v[2] * inv)));
    i32 q3 = min(127, max(-127, __float2int_rn(v[3] * inv)));
    u32 gg = t * n_threads_row + gid;
    xq[gg] = (u32)(q0 & 0xFF) | ((u32)(q1 & 0xFF) << 8)
            | ((u32)(q2 & 0xFF) << 16) | ((u32)(q3 & 0xFF) << 24);
    i32 s = q0 + q1 + q2 + q3;
    u32 lane = gid & 7u;
    i32 s0 = (lane < 4u) ? s : 0;
    i32 s1 = (lane < 4u) ? 0 : s;
    s0 += __shfl_xor(s0, 4, 8); s0 += __shfl_xor(s0, 2, 8); s0 += __shfl_xor(s0, 1, 8);
    s1 += __shfl_xor(s1, 4, 8); s1 += __shfl_xor(s1, 2, 8); s1 += __shfl_xor(s1, 1, 8);
    if (lane == 0u) {
        xsc[gg >> 3] = { dx, dx * (float)s0, dx * (float)s1, 0.0f };
    }
}

// Batched `hc_lo_f32` + Q8 of the head: scale by 1/hc, silu the head rows into `inp` and write
// their contiguous Q8 form to xq/xsc, move the inject tail to `inj`. head = rows - (inject?hc:0)
// must be a multiple of 32. Grid: (rows.div_ceil(256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hc_lo_batch_q8_f32(
    const float* __restrict__ li,
    float* __restrict__ inp,
    float* __restrict__ inj,
    u32* __restrict__ xq,
    f32x4* __restrict__ xsc,
    u32 rows,
    u32 hc,
    u32 inject,
    u32 batch
) {
    u32 t = blockIdx.y;
    if (t >= batch) return;
    u32 head = rows - (inject ? hc : 0u);
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= rows) return;
    float inv = 1.0f / (float)hc;
    const float* l = li + (u64)t * rows;
    float v = l[i] * inv;
    if (i < head) {
        float sv = v / (1.0f + expf(-v));
        inp[(u64)t * head + i] = sv;
        u32 g = t * head + i;
        warp_quant_q8_block(sv, i & 31u, g >> 5, xq, xsc);
    } else {
        inj[(u64)t * hc + (i - head)] = v;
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
void qmv_id_iq4_nl(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    static const float K_IQ4NL[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
           1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
    };
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        u32 p = (tid & 3u) * 8u;
        u32 bo = 2u + (p & 15u);
        u32 nsh = (p >> 4) * 4u;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 5) * 18u;
            float d = f16at_u8(bp, 0u);
            const u8* qp = bp + bo;
            const float* xp = xr + k0;
            float s_q = 0.0f;
            #pragma unroll
            for (u32 l = 0u; l < 8u; l++) {
                u32 q = ((u32)qp[l] >> nsh) & 0xFu;
                s_q = __fmaf_rn(K_IQ4NL[q], xp[l], s_q);
            }
            acc = __fmaf_rn(d, s_q, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// IQ4_XS counterpart of `qmv_id_iq4_nl`: one 6-bit scale per 32-weight subblock.
extern "C" __global__ __launch_bounds__(128)
void qmv_id_iq4_xs(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const u32* __restrict__ ids,
    u32 slot_base, u32 x_off, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride
) {
    static const float K_IQ4XS[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
           1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
    };
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        const float* xr = x + (u64)x_off + (u64)s * x_stride;
        for (u32 k0 = tid * 8u; k0 < k; k0 += 256u) {
            const u8* bp = wr + (k0 >> 8) * 136u;
            u32 ib = (k0 >> 5) & 7u;
            u32 shb = (u32)bp[2u] | ((u32)bp[3u] << 8u);
            u32 sl = bp[4u + (ib >> 1)];
            i32 ls = (i32)((sl >> (4u * (ib & 1u))) & 0xFu) | (i32)(((shb >> (2u * ib)) & 3u) << 4u);
            float d = f16at_u8(bp, 0u) * (float)(ls - 32);
            u32 p = k0 & 31u;
            const u8* qp = bp + 8u + ib * 16u + (p & 15u);
            u32 nsh = (p >> 4) * 4u;
            const float* xp = xr + k0;
            float s_q = 0.0f;
            #pragma unroll
            for (u32 l = 0u; l < 8u; l++) {
                u32 q = ((u32)qp[l] >> nsh) & 0xFu;
                s_q = __fmaf_rn(K_IQ4XS[q], xp[l], s_q);
            }
            acc = __fmaf_rn(d, s_q, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// Wide F16 matvec (1..4 tokens): one 256-thread block per output row, 128-bit loads (8 f16 / 4 f32).
// For matrices with long k and few rows (e.g. Xing hc_*_fn 24 x 14336).
extern "C" __global__ __launch_bounds__(256)
void qmv_f16_wg(
    const uint4* __restrict__ w,
    const float4* __restrict__ x4,
    float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x;
    u32 nv = k >> 3;  // uint4 (8 f16) per row
    u32 kv4 = k >> 2; // float4 per token row
    const uint4* wr = w + (u64)row * nv;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (u32 i = tid; i < nv; i += 256u) {
        uint4 wv = wr[i];
        float w0 = f16_bits_to_f32((u16)(wv.x & 0xFFFFu));
        float w1 = f16_bits_to_f32((u16)(wv.x >> 16));
        float w2 = f16_bits_to_f32((u16)(wv.y & 0xFFFFu));
        float w3 = f16_bits_to_f32((u16)(wv.y >> 16));
        float w4 = f16_bits_to_f32((u16)(wv.z & 0xFFFFu));
        float w5 = f16_bits_to_f32((u16)(wv.z >> 16));
        float w6 = f16_bits_to_f32((u16)(wv.w & 0xFFFFu));
        float w7 = f16_bits_to_f32((u16)(wv.w >> 16));
        #pragma unroll
        for (u32 t = 0u; t < 4u; t++) {
            if (t < batch) {
                float4 xa = x4[(u64)t * kv4 + 2u * i];
                float4 xc = x4[(u64)t * kv4 + 2u * i + 1u];
                acc[t] = __fmaf_rn(w0, xa.x, acc[t]);
                acc[t] = __fmaf_rn(w1, xa.y, acc[t]);
                acc[t] = __fmaf_rn(w2, xa.z, acc[t]);
                acc[t] = __fmaf_rn(w3, xa.w, acc[t]);
                acc[t] = __fmaf_rn(w4, xc.x, acc[t]);
                acc[t] = __fmaf_rn(w5, xc.y, acc[t]);
                acc[t] = __fmaf_rn(w6, xc.z, acc[t]);
                acc[t] = __fmaf_rn(w7, xc.w, acc[t]);
            }
        }
    }
    __shared__ float sm[4][8];
    u32 lane = tid & 31u;
    u32 sg = tid >> 5;
    for (u32 t = 0u; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0u) sm[t][sg] = v;
    }
    lds_barrier();
    if (tid < batch) {
        float tot = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) tot += sm[tid][j];
        y[(u64)tid * m + row] = tot;
    }
}

// Wide F32 matvec (1..4 tokens): one 256-thread block per output row, 128-bit float4 loads.
// For F32 MoE router matrices with long k and few rows (e.g. 160 x 2048).
extern "C" __global__ __launch_bounds__(256)
void qmv_f32_wg(
    const float4* __restrict__ w4,
    const float4* __restrict__ x4,
    float* __restrict__ y,
    u32 k, u32 m, u32 batch
) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x;
    u32 nv = k >> 2; // float4 (4 f32) per row
    const float4* wr = w4 + (u64)row * nv;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (u32 i = tid; i < nv; i += 256u) {
        float4 wv = wr[i];
        #pragma unroll
        for (u32 t = 0u; t < 4u; t++) {
            if (t < batch) {
                float4 xv = x4[(u64)t * nv + i];
                acc[t] = __fmaf_rn(wv.x, xv.x, acc[t]);
                acc[t] = __fmaf_rn(wv.y, xv.y, acc[t]);
                acc[t] = __fmaf_rn(wv.z, xv.z, acc[t]);
                acc[t] = __fmaf_rn(wv.w, xv.w, acc[t]);
            }
        }
    }
    __shared__ float sm[4][8];
    u32 lane = tid & 31u;
    u32 sg = tid >> 5;
    for (u32 t = 0u; t < batch; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0u) sm[t][sg] = v;
    }
    lds_barrier();
    if (tid < batch) {
        float tot = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) tot += sm[tid][j];
        y[(u64)tid * m + row] = tot;
    }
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

__device__ __forceinline__ float e8m0_half_f32(u8 x) {
    u32 bits = (x < 2u) ? (0x00200000u << x) : ((u32)(x - 1u) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void dqi8_moe_mxfp4(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    (void)tbl;
    const u8* bp = wr + (k0 >> 5) * 17u;
    d = e8m0_half_f32(bp[0]);
    u32 l = k0 & 31u;
    u32 sh = (l >> 4u) * 4u;
    const u8* qp = bp + 1u + (l & 15u);
    u32 v0 = load_u32_u8(qp);
    u32 v1 = load_u32_u8(qp + 4u);
    q0 = pack4_fp4_u8((v0 >> sh) & 0x0F0F0F0Fu);
    q1 = pack4_fp4_u8((v1 >> sh) & 0x0F0F0F0Fu);
}

// Four 2-bit codes in the low byte of `b` to four signed bytes, code - 1.
__device__ __forceinline__ u32 q2_4(u32 b) {
    u32 t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return sub_bytes(t, 0x01010101u);
}

// Q2_0: 18 bytes / 64
__device__ __forceinline__ void dqi8_moe_q2_0(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    (void)tbl;
    const u8* bp = wr + (k0 >> 6) * 18u;
    d = f16at_u8(bp, 0u);
    const u8* qp = bp + 2u + ((k0 & 63u) >> 2);
    q0 = q2_4(qp[0]);
    q1 = q2_4(qp[1]);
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
    // 144-byte blocks and row_bytes are 4-byte aligned; caller's k0 is a multiple of 8, so the
    // scale words and qs words are aligned: four word loads instead of ~14 byte loads.
    const u32* bp = (const u32*)(wr + (k0 >> 8) * 144u);
    u32 j = (k0 >> 5) & 7u;
    u32 l = k0 & 31u;
    u32 sc, m;
    u32 s03 = bp[1], s47 = bp[2];
    if (j < 4u) { sc = (s03 >> (j * 8u)) & 63u; m = (s47 >> (j * 8u)) & 63u; }
    else {
        u32 jj = (j - 4u) * 8u;
        u32 b2 = bp[3];
        u32 lo = (b2 >> jj) & 0xFFu;
        sc = (lo & 0xFu) | (((s03 >> jj) >> 6) & 3u) << 4;
        m  = (lo >> 4)   | (((s47 >> jj) >> 6) & 3u) << 4;
    }
    u32 dm = bp[0];
    d = f16_to_f32((u16)dm) * (float)sc;
    mn = f16_to_f32((u16)(dm >> 16)) * (float)m;
    u32 sh = (j & 1u) * 4u;
    const u32* qp = (const u32*)((const u8*)bp + 16u + (j >> 1) * 32u + l);
    q0 = (qp[0] >> sh) & 0x0F0F0F0Fu;
    q1 = (qp[1] >> sh) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ void dqi8_moe_q5_k(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d, float& mn
) {
    (void)tbl;
    const u8* bp = wr + (k0 >> 8) * 176u;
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
    const u8* qp = bp + 48u + (j >> 1) * 32u + l;
    u32 h0 = load_u32_u8(bp + 16u + l);
    u32 h1 = load_u32_u8(bp + 20u + l);
    u32 hi0 = (((h0 >> j) & 0x01010101u) << 4);
    u32 hi1 = (((h1 >> j) & 0x01010101u) << 4);
    q0 = ((load_u32_u8(qp) >> sh) & 0x0F0F0F0Fu) | hi0;
    q1 = ((load_u32_u8(qp + 4u) >> sh) & 0x0F0F0F0Fu) | hi1;
}

// IQ4_XS 8-weight unpacker (Q8 dot4): 136-byte block / 256, one 6-bit scale per 32 weights,
// 16-value IQ4_NL codebook at tbl[1920..1936].
__device__ __forceinline__ void dqi8_moe_iq4_xs(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    // 136-byte blocks and row_bytes are 4-byte aligned; caller's k0 is a multiple of 8, so the
    // header and qs loads are aligned words (four word loads instead of ~11 byte loads).
    (void)tbl;
    const u32* bp = (const u32*)(wr + (k0 >> 8) * 136u);
    u32 ib = (k0 >> 5) & 7u;
    u32 w0 = bp[0];
    u32 w1 = bp[1];
    i32 ls = (i32)((w1 >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 0xFu) | (i32)(((w0 >> (16u + 2u * ib)) & 3u) << 4u);
    d = f16_to_f32((u16)w0) * (float)(ls - 32);
    u32 p = k0 & 31u;
    const u32* qp = (const u32*)((const u8*)bp + 8u + ib * 16u + (p & 15u));
    u32 nsh = (p >> 4) * 4u;
    q0 = pack4_iq4(qp[0] >> nsh);
    q1 = pack4_iq4(qp[1] >> nsh);
}

// Tiled sdot4 grouped prefill matmul: BM=64, BN=32, BK=32, TM=4, TN=2, 256 threads (<4 KB LDS).
// Grid: (m.div_ceil(64), n_groups, cols.div_ceil(32)), Block: (256, 1, 1).
#define DEFINE_QMMG_NOMIN(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[8 * 68]; /* [k word][row], rows skewed 4 words: 16-byte reads, conflict-free */ \
    __shared__ u32 xs[32 * 9]; \
    __shared__ float wsd[64]; \
    __shared__ float xsd[32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 ncol = min(cnt - col0, 32u); \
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
    bool active = (skip_dead == 0u) || ((ty * 2u) < ncol); \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    /* Register prefetch: block kb+1 is fetched and dequantized while block kb is multiplied, so the global */ \
    /* load latency overlaps the sdot4 work instead of stalling every k step (same summation order). */ \
    u32 q0, q1; float pd; \
    u32 xw = 0u; float xd = 0.0f; \
    UNPACK(wr, tbl, ld_part * 8u, q0, q1, pd); \
    xw = xq[xblk0 * 8u + x_word]; \
    xd = xsc[xblk0].x; \
    for (u32 kb = 0u; kb < kblocks; kb++) { \
        ws[(ld_part * 2u) * 68u + ld_row] = q0; \
        ws[(ld_part * 2u + 1u) * 68u + ld_row] = q1; \
        if (ld_part == 0u) wsd[ld_row] = pd; \
        xs[x_col * 9u + x_word] = xw; \
        if (x_word == 0u) xsd[x_col] = xd; \
        if (kb + 1u < kblocks) { \
            UNPACK(wr, tbl, ((kb + 1u) << 5) + ld_part * 8u, q0, q1, pd); \
            xw = xq[(xblk0 + kb + 1u) * 8u + x_word]; \
            xd = xsc[xblk0 + kb + 1u].x; \
        } \
        lds_barrier(); \
        if (active) { \
            i32 ia[2][4]; \
            u32 wv[4][8]; \
            _Pragma("unroll") \
            for (u32 w_ = 0u; w_ < 8u; w_++) { \
                u32x4 t_ = *(const u32x4*)&ws[w_ * 68u + tx * 4u]; \
                wv[0][w_] = t_.x; wv[1][w_] = t_.y; wv[2][w_] = t_.z; wv[3][w_] = t_.w; \
            } \
            _Pragma("unroll") \
            for (u32 j = 0u; j < 2u; j++) { \
                const u32* xp = &xs[(ty * 2u + j) * 9u]; \
                _Pragma("unroll") \
                for (u32 i = 0u; i < 4u; i++) { \
                    const u32* wp = wv[i]; \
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
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[8 * 68]; /* [k word][row], rows skewed 4 words: 16-byte reads, conflict-free */ \
    __shared__ u32 xs[32 * 9]; \
    __shared__ float wsd[2 * 64]; \
    __shared__ float xsd[32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 ncol = min(cnt - col0, 32u); \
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
    bool active = (skip_dead == 0u) || ((ty * 2u) < ncol); \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    /* Register prefetch (as DEFINE_QMMG_NOMIN): block kb+1 is fetched and dequantized while block kb is */ \
    /* multiplied; same summation order. */ \
    u32 q0, q1; float pd; \
    u32 xw = 0u; float xd = 0.0f; \
    UNPACK(wr, tbl, ld_part * 8u, q0, q1, pd); \
    xw = xq[xblk0 * 8u + x_word]; \
    xd = xsc[xblk0].x; \
    for (u32 kb = 0u; kb < kblocks; kb++) { \
        ws[(ld_part * 2u) * 68u + ld_row] = q0; \
        ws[(ld_part * 2u + 1u) * 68u + ld_row] = q1; \
        if ((ld_part & 1u) == 0u) wsd[(ld_part >> 1) * 64u + ld_row] = pd; \
        xs[x_col * 9u + x_word] = xw; \
        if (x_word == 0u) xsd[x_col] = xd; \
        if (kb + 1u < kblocks) { \
            UNPACK(wr, tbl, ((kb + 1u) << 5) + ld_part * 8u, q0, q1, pd); \
            xw = xq[(xblk0 + kb + 1u) * 8u + x_word]; \
            xd = xsc[xblk0 + kb + 1u].x; \
        } \
        lds_barrier(); \
        if (active) { \
            u32 wv[4][8]; \
            _Pragma("unroll") \
            for (u32 w_ = 0u; w_ < 8u; w_++) { \
                u32x4 t_ = *(const u32x4*)&ws[w_ * 68u + tx * 4u]; \
                wv[0][w_] = t_.x; wv[1][w_] = t_.y; wv[2][w_] = t_.z; wv[3][w_] = t_.w; \
            } \
            _Pragma("unroll") \
            for (u32 j = 0u; j < 2u; j++) { \
                const u32* xp = &xs[(ty * 2u + j) * 9u]; \
                float dx = xsd[ty * 2u + j]; \
                _Pragma("unroll") \
                for (u32 i = 0u; i < 4u; i++) { \
                    const u32* wp = wv[i]; \
                    i32 s0 = sdot4_zero(wp[0], xp[0]); \
                    s0 = sdot4(wp[1], xp[1], s0); s0 = sdot4(wp[2], xp[2], s0); s0 = sdot4(wp[3], xp[3], s0); \
                    i32 s1 = sdot4_zero(wp[4], xp[4]); \
                    s1 = sdot4(wp[5], xp[5], s1); s1 = sdot4(wp[6], xp[6], s1); s1 = sdot4(wp[7], xp[7], s1); \
                    float d0 = wsd[tx * 4u + i], d1 = wsd[64u + tx * 4u + i]; \
                    acc[j][i] = __fmaf_rn(dx, __fmaf_rn(d0, (float)s0, d1 * (float)s1), acc[j][i]); \
                } \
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


#define DEFINE_QMMG_S16X2(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[2][8 * 68]; /* [k word][row], rows skewed 4 words: 16-byte reads, conflict-free */ \
    __shared__ u32 xs[2][32 * 9]; \
    __shared__ float wsd[2][2 * 64]; \
    __shared__ float xsd[2][32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 ncol = min(cnt - col0, 32u); \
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
    bool active = (skip_dead == 0u) || ((ty * 2u) < ncol); \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    /* Two 32-element blocks per barrier pair, both prefetched into registers one iteration ahead; the */ \
    /* accumulation order (block kb, then kb+1) is unchanged. kblocks is even for this kernel. */ \
    u32 qa0, qa1, qb0, qb1; float pda, pdb; \
    u32 xwa, xwb; float xda, xdb; \
    UNPACK(wr, tbl, ld_part * 8u, qa0, qa1, pda); \
    UNPACK(wr, tbl, 32u + ld_part * 8u, qb0, qb1, pdb); \
    xwa = xq[xblk0 * 8u + x_word]; xda = xsc[xblk0].x; \
    xwb = xq[(xblk0 + 1u) * 8u + x_word]; xdb = xsc[xblk0 + 1u].x; \
    for (u32 kb = 0u; kb < kblocks; kb += 2u) { \
        ws[0][(ld_part * 2u) * 68u + ld_row] = qa0; \
        ws[0][(ld_part * 2u + 1u) * 68u + ld_row] = qa1; \
        ws[1][(ld_part * 2u) * 68u + ld_row] = qb0; \
        ws[1][(ld_part * 2u + 1u) * 68u + ld_row] = qb1; \
        if ((ld_part & 1u) == 0u) { \
            wsd[0][(ld_part >> 1) * 64u + ld_row] = pda; \
            wsd[1][(ld_part >> 1) * 64u + ld_row] = pdb; \
        } \
        xs[0][x_col * 9u + x_word] = xwa; \
        xs[1][x_col * 9u + x_word] = xwb; \
        if (x_word == 0u) { xsd[0][x_col] = xda; xsd[1][x_col] = xdb; } \
        if (kb + 2u < kblocks) { \
            UNPACK(wr, tbl, ((kb + 2u) << 5) + ld_part * 8u, qa0, qa1, pda); \
            UNPACK(wr, tbl, ((kb + 3u) << 5) + ld_part * 8u, qb0, qb1, pdb); \
            xwa = xq[(xblk0 + kb + 2u) * 8u + x_word]; xda = xsc[xblk0 + kb + 2u].x; \
            xwb = xq[(xblk0 + kb + 3u) * 8u + x_word]; xdb = xsc[xblk0 + kb + 3u].x; \
        } \
        lds_barrier(); \
        if (active) { \
            _Pragma("unroll") \
            for (u32 half_ = 0u; half_ < 2u; half_++) { \
                u32 wv[4][8]; \
                _Pragma("unroll") \
                for (u32 w_ = 0u; w_ < 8u; w_++) { \
                    u32x4 t_ = *(const u32x4*)&ws[half_][w_ * 68u + tx * 4u]; \
                    wv[0][w_] = t_.x; wv[1][w_] = t_.y; wv[2][w_] = t_.z; wv[3][w_] = t_.w; \
                } \
                _Pragma("unroll") \
                for (u32 j = 0u; j < 2u; j++) { \
                    const u32* xp = &xs[half_][(ty * 2u + j) * 9u]; \
                    float dx = xsd[half_][ty * 2u + j]; \
                    _Pragma("unroll") \
                    for (u32 i = 0u; i < 4u; i++) { \
                        const u32* wp = wv[i]; \
                        i32 s0 = sdot4_zero(wp[0], xp[0]); \
                        s0 = sdot4(wp[1], xp[1], s0); s0 = sdot4(wp[2], xp[2], s0); s0 = sdot4(wp[3], xp[3], s0); \
                        i32 s1 = sdot4_zero(wp[4], xp[4]); \
                        s1 = sdot4(wp[5], xp[5], s1); s1 = sdot4(wp[6], xp[6], s1); s1 = sdot4(wp[7], xp[7], s1); \
                        float d0 = wsd[half_][tx * 4u + i], d1 = wsd[half_][64u + tx * 4u + i]; \
                        acc[j][i] = __fmaf_rn(dx, __fmaf_rn(d0, (float)s0, d1 * (float)s1), acc[j][i]); \
                    } \
                } \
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
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[8 * 68]; /* [k word][row], rows skewed 4 words: 16-byte reads, conflict-free */ \
    __shared__ u32 xs[32 * 9]; \
    __shared__ float wsd[64]; \
    __shared__ float wsm[64]; \
    __shared__ float xsd[32]; \
    __shared__ float xsm[32]; \
    u32 g = blockIdx.y; \
    u32 col0 = blockIdx.z * 32u; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (col0 >= cnt) return; \
    u32 ncol = min(cnt - col0, 32u); \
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
    bool active = (skip_dead == 0u) || ((ty * 2u) < ncol); \
    float acc[2][4]; \
    _Pragma("unroll") \
    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
    for (u32 kb = 0u; kb < kblocks; kb++) { \
        u32 q0, q1; float pd, pm; \
        UNPACK(wr, tbl, (kb << 5) + ld_part * 8u, q0, q1, pd, pm); \
        ws[(ld_part * 2u) * 68u + ld_row] = q0; \
        ws[(ld_part * 2u + 1u) * 68u + ld_row] = q1; \
        if (ld_part == 0u) { wsd[ld_row] = pd; wsm[ld_row] = pm; } \
        xs[x_col * 9u + x_word] = xq[(xblk0 + kb) * 8u + x_word]; \
        if (x_word == 0u) { f32x4 sc = xsc[xblk0 + kb]; xsd[x_col] = sc.x; xsm[x_col] = -(sc.y + sc.z); } \
        lds_barrier(); \
        if (active) { \
            u32 wv[4][8]; \
            _Pragma("unroll") \
            for (u32 w_ = 0u; w_ < 8u; w_++) { \
                u32x4 t_ = *(const u32x4*)&ws[w_ * 68u + tx * 4u]; \
                wv[0][w_] = t_.x; wv[1][w_] = t_.y; wv[2][w_] = t_.z; wv[3][w_] = t_.w; \
            } \
            _Pragma("unroll") \
            for (u32 j = 0u; j < 2u; j++) { \
                const u32* xp = &xs[(ty * 2u + j) * 9u]; \
                float dx = xsd[ty * 2u + j], sx = xsm[ty * 2u + j]; \
                _Pragma("unroll") \
                for (u32 i = 0u; i < 4u; i++) { \
                    const u32* wp = wv[i]; \
                    i32 s = sdot4_zero(wp[0], xp[0]); \
                    s = sdot4(wp[1], xp[1], s); s = sdot4(wp[2], xp[2], s); s = sdot4(wp[3], xp[3], s); \
                    s = sdot4(wp[4], xp[4], s); s = sdot4(wp[5], xp[5], s); s = sdot4(wp[6], xp[6], s); \
                    s = sdot4(wp[7], xp[7], s); \
                    acc[j][i] = __fmaf_rn(wsd[tx * 4u + i] * dx, (float)s, __fmaf_rn(wsm[tx * 4u + i], sx, acc[j][i])); \
                } \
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

// Two 32-element blocks per barrier pair (same shape as DEFINE_QMMG_S16X2): both blocks' global
// loads are issued one iteration ahead, so the GTT load latency is amortized over two k steps.
// Per-output summation order is unchanged (kb, then kb+1). Requires an even kblock count.
// Two 32-element blocks per barrier pair (same shape as DEFINE_QMMG_S16X2): both blocks' global
// loads are issued one iteration ahead, so the GTT load latency is amortized over two k steps.
// Per-output summation order is unchanged (kb, then kb+1). Requires an even kblock count.
#define DEFINE_QMMG_NOMIN_X2(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[2][8 * 68]; \
    __shared__ u32 xs[2][32 * 9]; \
    __shared__ float wsd[2][64]; \
    __shared__ float xsd[2][32]; \
    u32 g = blockIdx.y; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (cnt == 0u) return; \
    u32 lid = threadIdx.x; \
    u32 row0 = blockIdx.x * 64u; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    const u8* wg = w + (u64)g * slice_bytes; \
    const u8* wr = wg + (u64)min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 3; u32 x_word = lid & 7u; \
    u32 kblocks = k >> 5; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    for (u32 col0 = blockIdx.z * 32u; col0 < cnt; col0 += gridDim.z * 32u) { \
        u32 ncol = min(cnt - col0, 32u); \
        u32 c_clamped = min(col0 + x_col, cnt - 1u); \
        u32 entry_ld = (use_list != 0u) ? list[n_groups + g * cap + c_clamped] : (c_clamped * n_groups + g); \
        u32 xblk0 = (entry_ld / x_div) * kblocks; \
        bool active = (skip_dead == 0u) || ((ty * 2u) < ncol); \
        float acc[2][4]; \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
        u32 qa0, qa1, qb0, qb1; float pda, pdb; \
        UNPACK(wr, tbl, ld_part * 8u, qa0, qa1, pda); \
        UNPACK(wr, tbl, 32u + ld_part * 8u, qb0, qb1, pdb); \
        for (u32 kb = 0u; kb < kblocks; kb += 2u) { \
            ws[0][(ld_part * 2u) * 68u + ld_row] = qa0; \
            ws[0][(ld_part * 2u + 1u) * 68u + ld_row] = qa1; \
            ws[1][(ld_part * 2u) * 68u + ld_row] = qb0; \
            ws[1][(ld_part * 2u + 1u) * 68u + ld_row] = qb1; \
            if (ld_part == 0u) { wsd[0][ld_row] = pda; wsd[1][ld_row] = pdb; } \
            u32 xwa = xq[(xblk0 + kb) * 8u + x_word]; \
            u32 xwb = xq[(xblk0 + kb + 1u) * 8u + x_word]; \
            f32x4 sca = xsc[xblk0 + kb]; f32x4 scb = xsc[xblk0 + kb + 1u]; \
            xs[0][x_col * 9u + x_word] = xwa; xs[1][x_col * 9u + x_word] = xwb; \
            if (x_word == 0u) { xsd[0][x_col] = sca.x; xsd[1][x_col] = scb.x; } \
            if (kb + 2u < kblocks) { \
                UNPACK(wr, tbl, ((kb + 2u) << 5) + ld_part * 8u, qa0, qa1, pda); \
                UNPACK(wr, tbl, ((kb + 3u) << 5) + ld_part * 8u, qb0, qb1, pdb); \
            } \
            lds_barrier(); \
            if (active) { \
                _Pragma("unroll") \
                for (u32 h_ = 0u; h_ < 2u; h_++) { \
                    i32 s[2][4]; \
                    _Pragma("unroll") \
                    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) s[j][i] = 0; \
                    _Pragma("unroll") \
                    for (u32 w_ = 0u; w_ < 8u; w_++) { \
                        u32x4 t_ = *(const u32x4*)&ws[h_][w_ * 68u + tx * 4u]; \
                        u32 x0_ = xs[h_][(ty * 2u) * 9u + w_]; \
                        u32 x1_ = xs[h_][(ty * 2u + 1u) * 9u + w_]; \
                        s[0][0] = sdot4(t_.x, x0_, s[0][0]); s[0][1] = sdot4(t_.y, x0_, s[0][1]); \
                        s[0][2] = sdot4(t_.z, x0_, s[0][2]); s[0][3] = sdot4(t_.w, x0_, s[0][3]); \
                        s[1][0] = sdot4(t_.x, x1_, s[1][0]); s[1][1] = sdot4(t_.y, x1_, s[1][1]); \
                        s[1][2] = sdot4(t_.z, x1_, s[1][2]); s[1][3] = sdot4(t_.w, x1_, s[1][3]); \
                    } \
                    _Pragma("unroll") \
                    for (u32 j = 0u; j < 2u; j++) { \
                        float dx = xsd[h_][ty * 2u + j]; \
                        _Pragma("unroll") \
                        for (u32 i = 0u; i < 4u; i++) { \
                            acc[j][i] = __fmaf_rn(wsd[h_][tx * 4u + i] * dx, (float)s[j][i], acc[j][i]); \
                        } \
                    } \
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
    } \
}

// Indexed matvec activation row: low 16 bits are the 32-element block stride, high 16 bits a
// token group size (slot s maps to activation row s / group; 0 = one row per slot).
__device__ __forceinline__ u32 qmvid_xb0(u32 s, u32 x_stride_blk) {
    u32 g = (x_stride_blk >> 16) & 0xFFFFu;
    if (g == 0u) g = 1u;
    return (s / g) * (x_stride_blk & 0xFFFFu);
}

// Two 32-element blocks per barrier pair with min-subtraction scales (as DEFINE_QMMG_MIN).
#define DEFINE_QMMG_MIN_X2(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[2][8 * 68]; \
    __shared__ u32 xs[2][32 * 9]; \
    __shared__ float wsd[2][64]; \
    __shared__ float wsm[2][64]; \
    __shared__ float xsd[2][32]; \
    __shared__ float xsm[2][32]; \
    u32 g = blockIdx.y; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (cnt == 0u) return; \
    u32 lid = threadIdx.x; \
    u32 row0 = blockIdx.x * 64u; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    const u8* wg = w + (u64)g * slice_bytes; \
    const u8* wr = wg + (u64)min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 3; u32 x_word = lid & 7u; \
    u32 kblocks = k >> 5; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    for (u32 col0 = blockIdx.z * 32u; col0 < cnt; col0 += gridDim.z * 32u) { \
        u32 ncol = min(cnt - col0, 32u); \
        u32 c_clamped = min(col0 + x_col, cnt - 1u); \
        u32 entry_ld = (use_list != 0u) ? list[n_groups + g * cap + c_clamped] : (c_clamped * n_groups + g); \
        u32 xblk0 = (entry_ld / x_div) * kblocks; \
        bool active = (skip_dead == 0u) || ((ty * 2u) < ncol); \
        float acc[2][4]; \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
        u32 qa0, qa1, qb0, qb1; float pda, pdb, pma, pmb; \
        u32 xwa = 0u, xwb = 0u; float xda = 0.0f, xdb = 0.0f, xsa = 0.0f, xsb = 0.0f; \
        UNPACK(wr, tbl, ld_part * 8u, qa0, qa1, pda, pma); \
        UNPACK(wr, tbl, 32u + ld_part * 8u, qb0, qb1, pdb, pmb); \
        { f32x4 sc = xsc[xblk0]; xwa = xq[xblk0 * 8u + x_word]; xda = sc.x; xsa = -(sc.y + sc.z); } \
        { f32x4 sc = xsc[xblk0 + 1u]; xwb = xq[(xblk0 + 1u) * 8u + x_word]; xdb = sc.x; xsb = -(sc.y + sc.z); } \
        for (u32 kb = 0u; kb < kblocks; kb += 2u) { \
            ws[0][(ld_part * 2u) * 68u + ld_row] = qa0; \
            ws[0][(ld_part * 2u + 1u) * 68u + ld_row] = qa1; \
            ws[1][(ld_part * 2u) * 68u + ld_row] = qb0; \
            ws[1][(ld_part * 2u + 1u) * 68u + ld_row] = qb1; \
            if (ld_part == 0u) { wsd[0][ld_row] = pda; wsm[0][ld_row] = pma; wsd[1][ld_row] = pdb; wsm[1][ld_row] = pmb; } \
            xs[0][x_col * 9u + x_word] = xwa; xs[1][x_col * 9u + x_word] = xwb; \
            if (x_word == 0u) { xsd[0][x_col] = xda; xsm[0][x_col] = xsa; xsd[1][x_col] = xdb; xsm[1][x_col] = xsb; } \
            if (kb + 2u < kblocks) { \
                UNPACK(wr, tbl, ((kb + 2u) << 5) + ld_part * 8u, qa0, qa1, pda, pma); \
                UNPACK(wr, tbl, ((kb + 3u) << 5) + ld_part * 8u, qb0, qb1, pdb, pmb); \
                { f32x4 sc = xsc[xblk0 + kb + 2u]; xwa = xq[(xblk0 + kb + 2u) * 8u + x_word]; xda = sc.x; xsa = -(sc.y + sc.z); } \
                { f32x4 sc = xsc[xblk0 + kb + 3u]; xwb = xq[(xblk0 + kb + 3u) * 8u + x_word]; xdb = sc.x; xsb = -(sc.y + sc.z); } \
            } \
            lds_barrier(); \
            if (active) { \
                _Pragma("unroll") \
                for (u32 h_ = 0u; h_ < 2u; h_++) { \
                    i32 s[2][4]; \
                    _Pragma("unroll") \
                    for (u32 j = 0u; j < 2u; j++) for (u32 i = 0u; i < 4u; i++) s[j][i] = 0; \
                    _Pragma("unroll") \
                    for (u32 w_ = 0u; w_ < 8u; w_++) { \
                        u32x4 t_ = *(const u32x4*)&ws[h_][w_ * 68u + tx * 4u]; \
                        u32 x0_ = xs[h_][(ty * 2u) * 9u + w_]; \
                        u32 x1_ = xs[h_][(ty * 2u + 1u) * 9u + w_]; \
                        s[0][0] = sdot4(t_.x, x0_, s[0][0]); s[0][1] = sdot4(t_.y, x0_, s[0][1]); \
                        s[0][2] = sdot4(t_.z, x0_, s[0][2]); s[0][3] = sdot4(t_.w, x0_, s[0][3]); \
                        s[1][0] = sdot4(t_.x, x1_, s[1][0]); s[1][1] = sdot4(t_.y, x1_, s[1][1]); \
                        s[1][2] = sdot4(t_.z, x1_, s[1][2]); s[1][3] = sdot4(t_.w, x1_, s[1][3]); \
                    } \
                    _Pragma("unroll") \
                    for (u32 j = 0u; j < 2u; j++) { \
                        float dx = xsd[h_][ty * 2u + j], sx = xsm[h_][ty * 2u + j]; \
                        _Pragma("unroll") \
                        for (u32 i = 0u; i < 4u; i++) { \
                            acc[j][i] = __fmaf_rn(wsd[h_][tx * 4u + i] * dx, (float)s[j][i], __fmaf_rn(wsm[h_][tx * 4u + i], sx, acc[j][i])); \
                        } \
                    } \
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
    } \
}

// 64-column tile variant of DEFINE_QMMG_MIN_X2 (4 columns per thread, as the Vulkan grouped
// Q4_K tile): one weight tile feeds twice as many columns, halving weight loads, unpack and
// shared stores per output. Per-output summation order is identical to DEFINE_QMMG_MIN_X2.
#define DEFINE_QMMG_MIN_X2_W64(NAME, UNPACK) \
extern "C" __global__ __launch_bounds__(256, 2) \
void NAME( \
    const u8* __restrict__ w, const u32* __restrict__ xq, const f32x4* __restrict__ xsc, \
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ list, \
    u32 y_off, u32 k, u32 m, u32 row_bytes, u32 x_div, u64 slice_bytes, \
    u32 n_groups, u32 cols, u32 use_list, u32 cap, u32 skip_dead \
) { \
    __shared__ __align__(16) u32 ws[2][8 * 68]; \
    __shared__ u32 xs[2][64 * 9]; \
    __shared__ float wsd[2][64]; \
    __shared__ float wsm[2][64]; \
    __shared__ float xsd[2][64]; \
    __shared__ float xsm[2][64]; \
    u32 g = blockIdx.y; \
    u32 cnt = (use_list != 0u) ? list[g] : cols; \
    if (cnt == 0u) return; \
    u32 lid = threadIdx.x; \
    u32 row0 = blockIdx.x * 64u; \
    u32 ld_row = lid >> 2; u32 ld_part = lid & 3u; \
    const u8* wg = w + (u64)g * slice_bytes; \
    const u8* wr = wg + (u64)min(row0 + ld_row, m - 1u) * row_bytes; \
    u32 x_col = lid >> 3; u32 x_col_b = x_col + 32u; u32 x_word = lid & 7u; \
    u32 kblocks = k >> 5; \
    u32 tx = lid & 15u; u32 ty = lid >> 4; \
    for (u32 col0 = blockIdx.z * 64u; col0 < cnt; col0 += gridDim.z * 64u) { \
        u32 ncol = min(cnt - col0, 64u); \
        u32 c_clamped_a = min(col0 + x_col, cnt - 1u); \
        u32 c_clamped_b = min(col0 + x_col_b, cnt - 1u); \
        u32 entry_a = (use_list != 0u) ? list[n_groups + g * cap + c_clamped_a] : (c_clamped_a * n_groups + g); \
        u32 entry_b = (use_list != 0u) ? list[n_groups + g * cap + c_clamped_b] : (c_clamped_b * n_groups + g); \
        u32 xblk0_a = (entry_a / x_div) * kblocks; \
        u32 xblk0_b = (entry_b / x_div) * kblocks; \
        bool active = (skip_dead == 0u) || ((ty * 4u) < ncol); \
        float acc[4][4]; \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 4u; j++) for (u32 i = 0u; i < 4u; i++) acc[j][i] = 0.0f; \
        u32 qa0, qa1, qb0, qb1; float pda, pma, pdb, pmb; \
        u32 xwa0 = 0u, xwa1 = 0u, xwb0 = 0u, xwb1 = 0u; \
        float xda0 = 0.0f, xsa0 = 0.0f, xda1 = 0.0f, xsa1 = 0.0f; \
        float xdb0 = 0.0f, xsb0 = 0.0f, xdb1 = 0.0f, xsb1 = 0.0f; \
        UNPACK(wr, tbl, ld_part * 8u, qa0, qa1, pda, pma); \
        UNPACK(wr, tbl, 32u + ld_part * 8u, qb0, qb1, pdb, pmb); \
        xwa0 = xq[xblk0_a * 8u + x_word]; xwa1 = xq[xblk0_b * 8u + x_word]; \
        xwb0 = xq[(xblk0_a + 1u) * 8u + x_word]; xwb1 = xq[(xblk0_b + 1u) * 8u + x_word]; \
        if (x_word == 0u) { \
            f32x4 sc = xsc[xblk0_a]; xda0 = sc.x; xsa0 = -(sc.y + sc.z); \
            sc = xsc[xblk0_b]; xda1 = sc.x; xsa1 = -(sc.y + sc.z); \
            sc = xsc[xblk0_a + 1u]; xdb0 = sc.x; xsb0 = -(sc.y + sc.z); \
            sc = xsc[xblk0_b + 1u]; xdb1 = sc.x; xsb1 = -(sc.y + sc.z); \
        } \
        for (u32 kb = 0u; kb < kblocks; kb += 2u) { \
            ws[0][(ld_part * 2u) * 68u + ld_row] = qa0; \
            ws[0][(ld_part * 2u + 1u) * 68u + ld_row] = qa1; \
            ws[1][(ld_part * 2u) * 68u + ld_row] = qb0; \
            ws[1][(ld_part * 2u + 1u) * 68u + ld_row] = qb1; \
            if (ld_part == 0u) { wsd[0][ld_row] = pda; wsm[0][ld_row] = pma; wsd[1][ld_row] = pdb; wsm[1][ld_row] = pmb; } \
            xs[0][x_col * 9u + x_word] = xwa0; xs[0][x_col_b * 9u + x_word] = xwa1; \
            xs[1][x_col * 9u + x_word] = xwb0; xs[1][x_col_b * 9u + x_word] = xwb1; \
            if (x_word == 0u) { \
                xsd[0][x_col] = xda0; xsm[0][x_col] = xsa0; xsd[0][x_col_b] = xda1; xsm[0][x_col_b] = xsa1; \
                xsd[1][x_col] = xdb0; xsm[1][x_col] = xsb0; xsd[1][x_col_b] = xdb1; xsm[1][x_col_b] = xsb1; \
            } \
            if (kb + 2u < kblocks) { \
                UNPACK(wr, tbl, ((kb + 2u) << 5) + ld_part * 8u, qa0, qa1, pda, pma); \
                UNPACK(wr, tbl, ((kb + 3u) << 5) + ld_part * 8u, qb0, qb1, pdb, pmb); \
                xwa0 = xq[(xblk0_a + kb + 2u) * 8u + x_word]; xwa1 = xq[(xblk0_b + kb + 2u) * 8u + x_word]; \
                xwb0 = xq[(xblk0_a + kb + 3u) * 8u + x_word]; xwb1 = xq[(xblk0_b + kb + 3u) * 8u + x_word]; \
                if (x_word == 0u) { \
                    f32x4 sc = xsc[xblk0_a + kb + 2u]; xda0 = sc.x; xsa0 = -(sc.y + sc.z); \
                    sc = xsc[xblk0_b + kb + 2u]; xda1 = sc.x; xsa1 = -(sc.y + sc.z); \
                    sc = xsc[xblk0_a + kb + 3u]; xdb0 = sc.x; xsb0 = -(sc.y + sc.z); \
                    sc = xsc[xblk0_b + kb + 3u]; xdb1 = sc.x; xsb1 = -(sc.y + sc.z); \
                } \
            } \
            lds_barrier(); \
            if (active) { \
                _Pragma("unroll") \
                for (u32 h_ = 0u; h_ < 2u; h_++) { \
                    i32 s[4][4]; \
                    _Pragma("unroll") \
                    for (u32 j = 0u; j < 4u; j++) for (u32 i = 0u; i < 4u; i++) s[j][i] = 0; \
                    _Pragma("unroll") \
                    for (u32 w_ = 0u; w_ < 8u; w_++) { \
                        u32x4 t_ = *(const u32x4*)&ws[h_][w_ * 68u + tx * 4u]; \
                        u32 x0_ = xs[h_][(ty * 4u) * 9u + w_]; \
                        u32 x1_ = xs[h_][(ty * 4u + 1u) * 9u + w_]; \
                        u32 x2_ = xs[h_][(ty * 4u + 2u) * 9u + w_]; \
                        u32 x3_ = xs[h_][(ty * 4u + 3u) * 9u + w_]; \
                        s[0][0] = sdot4(t_.x, x0_, s[0][0]); s[0][1] = sdot4(t_.y, x0_, s[0][1]); \
                        s[0][2] = sdot4(t_.z, x0_, s[0][2]); s[0][3] = sdot4(t_.w, x0_, s[0][3]); \
                        s[1][0] = sdot4(t_.x, x1_, s[1][0]); s[1][1] = sdot4(t_.y, x1_, s[1][1]); \
                        s[1][2] = sdot4(t_.z, x1_, s[1][2]); s[1][3] = sdot4(t_.w, x1_, s[1][3]); \
                        s[2][0] = sdot4(t_.x, x2_, s[2][0]); s[2][1] = sdot4(t_.y, x2_, s[2][1]); \
                        s[2][2] = sdot4(t_.z, x2_, s[2][2]); s[2][3] = sdot4(t_.w, x2_, s[2][3]); \
                        s[3][0] = sdot4(t_.x, x3_, s[3][0]); s[3][1] = sdot4(t_.y, x3_, s[3][1]); \
                        s[3][2] = sdot4(t_.z, x3_, s[3][2]); s[3][3] = sdot4(t_.w, x3_, s[3][3]); \
                    } \
                    _Pragma("unroll") \
                    for (u32 j = 0u; j < 4u; j++) { \
                        float dx = xsd[h_][ty * 4u + j], sx = xsm[h_][ty * 4u + j]; \
                        _Pragma("unroll") \
                        for (u32 i = 0u; i < 4u; i++) { \
                            acc[j][i] = __fmaf_rn(wsd[h_][tx * 4u + i] * dx, (float)s[j][i], __fmaf_rn(wsm[h_][tx * 4u + i], sx, acc[j][i])); \
                        } \
                    } \
                } \
            } \
            lds_barrier(); \
        } \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 4u; j++) { \
            u32 c = col0 + ty * 4u + j; \
            if (c < cnt) { \
                u32 entry = (use_list != 0u) ? list[n_groups + g * cap + c] : (c * n_groups + g); \
                _Pragma("unroll") \
                for (u32 i = 0u; i < 4u; i++) { \
                    u32 r = row0 + tx * 4u + i; \
                    if (r < m) y[(u64)y_off + (u64)entry * m + r] = acc[j][i]; \
                } \
            } \
        } \
    } \
}
DEFINE_QMMG_S16(qmmg_nvfp4, dqi8_moe_nvfp4)
DEFINE_QMMG_S16X2(qmmg_nvfp4_x2, dqi8_moe_nvfp4)
DEFINE_QMMG_NOMIN(qmmg_iq3_xxs, dqi8_moe_iq3_xxs)
DEFINE_QMMG_NOMIN(qmmg_iq3_s, dqi8_moe_iq3_s)
DEFINE_QMMG_NOMIN(qmmg_iq4_xs, dqi8_moe_iq4_xs)
DEFINE_QMMG_NOMIN(qmmg_q8_0, dqi8_moe_q8_0)
DEFINE_QMMG_NOMIN(qmmg_mxfp4, dqi8_moe_mxfp4)
DEFINE_QMMG_NOMIN(qmmg_q2_0, dqi8_moe_q2_0)
DEFINE_QMMG_S16(qmmg_q6_k, dqi8_moe_q6_k)
DEFINE_QMMG_MIN(qmmg_q4_k, dqi8_moe_q4_k)
DEFINE_QMMG_MIN(qmmg_q5_k, dqi8_moe_q5_k)
DEFINE_QMMG_NOMIN_X2(qmmg_iq4_xs_x2, dqi8_moe_iq4_xs)
DEFINE_QMMG_MIN_X2(qmmg_q4_k_x2, dqi8_moe_q4_k)
DEFINE_QMMG_MIN_X2_W64(qmmg_q4_k_w64, dqi8_moe_q4_k)
DEFINE_QMMG_NOMIN_X2(qmmg_iq3_s_x2, dqi8_moe_iq3_s)
DEFINE_QMMG_NOMIN_X2(qmmg_iq3_xxs_x2, dqi8_moe_iq3_xxs)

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
        u32 xb0 = qmvid_xb0(s, x_stride_blk); \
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
        acc = wave32_sum_f32_shfl_order(acc); \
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
        u32 xb0 = qmvid_xb0(s, x_stride_blk); \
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
        acc = wave32_sum_f32_shfl_order(acc); \
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc; \
}

// Indexed-expert matvec for IQ3_XXS with the dense kernels' 32-weight block decoder: one lane decodes a whole block
// (the block header is read once instead of per 8 weights) and the grid/sign table is staged in LDS.
// Grid: (m.div_ceil(16), count, 1), Block: (32, 16, 1).
__device__ __forceinline__ void dqi32_moe_iq3_xxs(
    const u32* __restrict__ w32, const u32* __restrict__ stab,
    u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 ib = blk & 7u;
    u32 b = rb + (blk >> 3) * 98u;
    u32 o = b + 2u + ib * 8u;
    u32 w0 = bytes4(w32, o), w1 = bytes4(w32, o + 4u);
    u32 aux32 = bytes4(w32, b + 66u + ib * 4u);
    d = f16at(w32, b) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    #pragma unroll
    for (u32 l = 0u; l < 4u; l++) {
        u32 ww = (l < 2u) ? w0 : w1;
        u32 sh = 16u * (l & 1u);
        u32 sg = stab[768u + ((aux32 >> (7u * l)) & 127u)];
        q[2u * l]      = apply_signs4(stab[(ww >> sh) & 0xFFu], sg);
        q[2u * l + 1u] = apply_signs4(stab[(ww >> (sh + 8u)) & 0xFFu], sg >> 4);
    }
}

extern "C" __global__ __launch_bounds__(512)
void qmvid_q8_iq3_xxs_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk, u32 legacy_rows
) {
    __shared__ u32 stab[896];
    u32 tid = threadIdx.x;
    u32 lid = threadIdx.y * 32u + tid;
    for (u32 i = lid; i < 896u; i += 512u) stab[i] = tbl[1024u + i];
    lds_barrier();
    u32 s = blockIdx.y;
    u32 kblocks = k >> 5;
    float acc = 0.0f;
    u32 row;
    if (kblocks <= 16u && legacy_rows == 0u) {
        // k <= 512: pack two rows into one 32-lane warp (16 lanes/row). The 16-lane
        // butterfly lane-0 result is bitwise-identical to the original 32-lane tree
        // with the upper half contributing zero.
        u32 half = tid >> 4;
        u32 slane = tid & 15u;
        row = (blockIdx.x * 16u + threadIdx.y) * 2u + half;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = slane; blk < kblocks; blk += 16u) {
                u32 q[8]; float d;
                dqi32_moe_iq3_xxs(w32, stab, rb, blk, q, d);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
            }
        }
        if (half == 0u) {
            if (tid < 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        } else {
            if (tid >= 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        }
        if ((tid == 0u || tid == 16u) && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    } else {
        row = blockIdx.x * 16u + threadIdx.y;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = tid; blk < kblocks; blk += 32u) {
                u32 q[8]; float d;
                dqi32_moe_iq3_xxs(w32, stab, rb, blk, q, d);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
            }
        }
        acc = wave32_sum_f32_shfl_order(acc);
        if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    }
}

// IQ3_S counterpart of `qmvid_q8_iq3_xxs_b32` (grid in LDS: global table words 1280..1791).
__device__ __forceinline__ u32 moe_byte_at(const u32* __restrict__ w32, u32 byte_off) {
    return (w32[byte_off >> 2] >> ((byte_off & 3u) << 3)) & 0xFFu;
}

__device__ __forceinline__ void dqi32_moe_iq3_s(
    const u32* __restrict__ w32, const u32* __restrict__ stab,
    u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 ib = blk & 7u;
    u32 b = rb + (blk >> 3) * 110u;
    u32 o = b + 2u + ib * 8u;
    u32 w0 = bytes4(w32, o), w1 = bytes4(w32, o + 4u);
    u32 sgw = bytes4(w32, b + 74u + ib * 4u);
    u32 qh = moe_byte_at(w32, b + 66u + ib);
    u32 sc = moe_byte_at(w32, b + 106u + (ib >> 1));
    d = f16at(w32, b) * (float)(1u + 2u * (((ib & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
    #pragma unroll
    for (u32 l = 0u; l < 4u; l++) {
        u32 ww = (l < 2u) ? w0 : w1;
        u32 sh = 16u * (l & 1u);
        u32 i1 = ((ww >> sh) & 0xFFu) | ((qh << (8u - 2u * l)) & 256u);
        u32 i2 = ((ww >> (sh + 8u)) & 0xFFu) | ((qh << (7u - 2u * l)) & 256u);
        u32 sg = (sgw >> (8u * l)) & 0xFFu;
        q[2u * l]      = apply_signs4(stab[i1], sg);
        q[2u * l + 1u] = apply_signs4(stab[i2], sg >> 4);
    }
}

extern "C" __global__ __launch_bounds__(512)
void qmvid_q8_iq3_s_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk, u32 legacy_rows
) {
    __shared__ u32 stab[512];
    u32 tid = threadIdx.x;
    u32 lid = threadIdx.y * 32u + tid;
    stab[lid] = tbl[1280u + lid];
    lds_barrier();
    u32 s = blockIdx.y;
    u32 kblocks = k >> 5;
    float acc = 0.0f;
    u32 row;
    if (kblocks <= 16u && legacy_rows == 0u) {
        u32 half = tid >> 4;
        u32 slane = tid & 15u;
        row = (blockIdx.x * 16u + threadIdx.y) * 2u + half;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = slane; blk < kblocks; blk += 16u) {
                u32 q[8]; float d;
                dqi32_moe_iq3_s(w32, stab, rb, blk, q, d);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
            }
        }
        if (half == 0u) {
            if (tid < 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        } else {
            if (tid >= 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        }
        if ((tid == 0u || tid == 16u) && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    } else {
        row = blockIdx.x * 16u + threadIdx.y;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = tid; blk < kblocks; blk += 32u) {
                u32 q[8]; float d;
                dqi32_moe_iq3_s(w32, stab, rb, blk, q, d);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
            }
        }
        acc = wave32_sum_f32_shfl_order(acc);
        if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    }
}

// IQ4_XS counterpart of `qmvid_q8_iq3_s_b32`; codebook lives in registers via `pack4_iq4`.
__device__ __forceinline__ void dqi32_moe_iq4_xs(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 ib = blk & 7u;
    u32 b = rb + (blk >> 3) * 136u;
    u32 shb = w32[b >> 2] >> 16;
    u32 sl = (w32[(b >> 2) + 1u] >> (8u * (ib >> 1))) & 0xFFu;
    i32 ls = (i32)((sl >> (4u * (ib & 1u))) & 0xFu) | (i32)(((shb >> (2u * ib)) & 3u) << 4u);
    d = f16at(w32, b) * (float)(ls - 32);
    u32 qo = (b + 8u + ib * 16u) >> 2;
    #pragma unroll
    for (u32 wv = 0u; wv < 4u; wv++) {
        u32 ww = w32[qo + wv];
        q[wv] = pack4_iq4(ww);
        q[wv + 4u] = pack4_iq4(ww >> 4);
    }
}

extern "C" __global__ __launch_bounds__(512)
void qmvid_q8_iq4_xs_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk, u32 legacy_rows
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 s = blockIdx.y;
    u32 kblocks = k >> 5;
    float acc = 0.0f;
    u32 row;
    if (kblocks <= 16u && legacy_rows == 0u) {
        u32 half = tid >> 4;
        u32 slane = tid & 15u;
        row = (blockIdx.x * blockDim.y + threadIdx.y) * 2u + half;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = slane; blk < kblocks; blk += 16u) {
                u32 q[8]; float d;
                dqi32_moe_iq4_xs(w32, rb, blk, q, d);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
            }
        }
        if (half == 0u) {
            if (tid < 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        } else {
            if (tid >= 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        }
        if ((tid == 0u || tid == 16u) && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    } else {
        row = blockIdx.x * blockDim.y + threadIdx.y;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = tid; blk < kblocks; blk += 32u) {
                u32 q[8]; float d;
                dqi32_moe_iq4_xs(w32, rb, blk, q, d);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
            }
        }
        acc = wave32_sum_f32_shfl_order(acc);
        if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    }
}

// 32-weight-per-lane indexed-expert matvecs for Q8_0 and NVFP4 (same structure as `qmvid_q8_iq3_xxs_b32`, no table).
// Grid: (m.div_ceil(4), count, 1), Block: (32, 4, 1). Requires a 4-byte aligned `slice_bytes`.
__device__ __forceinline__ void dqi32_moe_q8_0(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d
) {
    u32 b = rb + blk * 34u;
    d = f16at(w32, b);
    u32 o = b + 2u;
    u32 a = o >> 2;
    if ((o & 2u) == 0u) {
        #pragma unroll
        for (int i = 0; i < 8; i++) q[i] = w32[a + i];
    } else {
        u32 prev = w32[a];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            u32 cur = w32[a + 1 + i];
            q[i] = (prev >> 16) | (cur << 16);
            prev = cur;
        }
    }
}

// Q8_0 decode matvec for small K, packing several rows into one 32-lane warp. Every row keeps the
// exact per-lane block order and shuffle tree of qmv1_q8_0 (whose inactive lanes contribute zeros),
// so the result is bit-identical to qmv1_q8_0 with 8/16 active lanes. Grid: (m.div_ceil(128/GROUP),1,1),
// Block: (32,4,1).
#define DEFINE_QMV1_Q8_0_SUBWARP(NAME, GROUP) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 sub = tid / (GROUP); \
    u32 slane = tid % (GROUP); \
    u32 row = (blockIdx.x * 4u + threadIdx.y) * (32u / (GROUP)) + sub; \
    float acc = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = slane; blk < kblocks; blk += (GROUP)) { \
            u32 q[8]; float d; \
            dqi32_moe_q8_0(w32, rb, blk, q, d); \
            u32x4 xa = xq4[blk * 2u]; \
            u32x4 xc = xq4[blk * 2u + 1u]; \
            i32 s = sdot4_zero(q[0], xa.x); \
            s = sdot4(q[1], xa.y, s); s = sdot4(q[2], xa.z, s); s = sdot4(q[3], xa.w, s); \
            s = sdot4(q[4], xc.x, s); s = sdot4(q[5], xc.y, s); s = sdot4(q[6], xc.z, s); s = sdot4(q[7], xc.w, s); \
            acc = __fmaf_rn(d * xsc[blk].x, (float)s, acc); \
        } \
    } \
    for (int off = (GROUP) / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off, GROUP); \
    if (slane == 0u && row < m) y[row] = acc; \
}
DEFINE_QMV1_Q8_0_SUBWARP(qmv1_q8_0_sw8, 8u)
DEFINE_QMV1_Q8_0_SUBWARP(qmv1_q8_0_sw16, 16u)

// Shared-expert down projection (Q8_0, k=512) + the scalar shared-expert gate (`dot_sig_f32`),
// fused in one launch. The matvec keeps qmv1_q8_0's arithmetic bit-for-bit; the dot product on
// block 0 reproduces dot_sig_f32's 256-thread lane mapping and reduction order exactly.
// Grid: (m.div_ceil(8),1,1), Block: (32,4,1).
extern "C" __global__ __launch_bounds__(128)
void qwen4_sh_down_dotsig_f32(
    const u32* __restrict__ w32,
    const u32x4* __restrict__ xq4,
    const f32x4* __restrict__ xsc,
    float* __restrict__ y,
    u32 k, u32 m, u32 row_bytes,
    const float* __restrict__ dot_x,
    const float* __restrict__ dot_w,
    float* __restrict__ dot_out,
    u32 n_embd
) {
    __shared__ float sm[8];
    u32 tid = threadIdx.x;
    u32 sub = tid / 16u;
    u32 slane = tid % 16u;
    u32 row = (blockIdx.x * 4u + threadIdx.y) * 2u + sub;
    float acc = 0.0f;
    if (row < m) {
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = slane; blk < kblocks; blk += 16u) {
            u32 q[8]; float d;
            dqi32_moe_q8_0(w32, rb, blk, q, d);
            u32x4 xa = xq4[blk * 2u];
            u32x4 xc = xq4[blk * 2u + 1u];
            i32 sd = sdot4_zero(q[0], xa.x);
            sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
            sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
            acc = __fmaf_rn(d * xsc[blk].x, (float)sd, acc);
        }
    }
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
    if (slane == 0u && row < m) y[row] = acc;
    if (blockIdx.x == 0u) {
        u32 y0 = threadIdx.y;
        u32 lid = y0 * 32u + tid;
        float s0 = 0.0f, s1 = 0.0f;
        for (u32 i = lid; i < n_embd; i += 256u) s0 = __fmaf_rn(dot_x[i], dot_w[i], s0);
        for (u32 i = lid + 128u; i < n_embd; i += 256u) s1 = __fmaf_rn(dot_x[i], dot_w[i], s1);
        s0 = wave32_sum_f32(s0);
        s1 = wave32_sum_f32(s1);
        if (tid == 0u) {
            sm[y0] = s0;
            sm[y0 + 4u] = s1;
        }
        lds_barrier();
        if (lid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) tot += sm[j];
            dot_out[0] = 1.0f / (1.0f + __expf(-tot));
        }
    }
}

// One-launch Qwen4 FFN preamble: router (F32) + shared-expert gate + shared-expert up (Q8_0).
// Each row uses the exact arithmetic of qmv1_f32 / qmv1_q8_0. Blocks 0..blocks_router handle the
// router, then blocks_gate blocks handle gate_sh, then blocks_up blocks handle up_sh.
// Grid: (blocks_router + blocks_gate + blocks_up, 1, 1), Block: (32, 4, 1).
extern "C" __global__ __launch_bounds__(128)
void qwen4_ffn_prep_f32(
    const float* __restrict__ w_router,
    const float* __restrict__ x_f32,
    float* __restrict__ y_router,
    u32 m_router,
    const u32* __restrict__ w_gate,
    const u32* __restrict__ w_up,
    const u32x4* __restrict__ xq4,
    const f32x4* __restrict__ xsc,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    u32 k, u32 m_gate, u32 m_up, u32 q8_row_bytes, u32 blocks_router, u32 blocks_gate
) {
    u32 tid = threadIdx.x;
    u32 bid = blockIdx.x;
    float acc = 0.0f;
    if (bid < blocks_router) {
        u32 row = bid * 4u + threadIdx.y;
        if (row < m_router) {
            const float* wr = w_router + (u64)row * k;
            u32 i = tid;
            for (; i + 224u < k; i += 256u) {
                float wv[8];
                #pragma unroll
                for (u32 j = 0u; j < 8u; j++) wv[j] = wr[i + 32u * j];
                #pragma unroll
                for (u32 j = 0u; j < 8u; j++) acc = __fmaf_rn(wv[j], x_f32[i + 32u * j], acc);
            }
            for (; i < k; i += 32u) acc = __fmaf_rn(wr[i], x_f32[i], acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (tid == 0u && row < m_router) y_router[row] = acc;
        return;
    }
    u32 gb = bid - blocks_router;
    bool is_gate = gb < blocks_gate;
    const u32* wq = is_gate ? w_gate : w_up;
    u32 row = (is_gate ? gb : gb - blocks_gate) * 4u + threadIdx.y;
    u32 m = is_gate ? m_gate : m_up;
    float* yy = is_gate ? y_gate : y_up;
    if (row < m) {
        u32 rb = row * q8_row_bytes;
        u32 kblocks = k >> 5;
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d;
            dqi32_moe_q8_0(wq, rb, blk, q, d);
            u32x4 xa = xq4[blk * 2u];
            u32x4 xc = xq4[blk * 2u + 1u];
            i32 sd = sdot4_zero(q[0], xa.x);
            sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
            sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
            acc = __fmaf_rn(d * xsc[blk].x, (float)sd, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) yy[row] = acc;
}

__device__ __forceinline__ void dqi32_moe_nvfp4(
    const u32* __restrict__ w32, u32 rb, u32 blk, u32 q[8], float& d0_out, float& d1_out
) {
    u32 b = rb + (blk >> 1) * 36u;
    u32 bw = b >> 2;
    u32 half_ = blk & 1u;
    u32 scales = w32[bw];
    d0_out = ue4m3_f32((u8)((scales >> (half_ * 16u)) & 0xFFu));
    d1_out = ue4m3_f32((u8)((scales >> (half_ * 16u + 8u)) & 0xFFu));
    u32 s0 = half_ * 2u;
    u32 v0 = w32[bw + 1u + s0 * 2u];
    u32 v1 = w32[bw + 2u + s0 * 2u];
    q[0] = pack4_fp4_u8(v0 & 0x0F0F0F0Fu);
    q[1] = pack4_fp4_u8(v1 & 0x0F0F0F0Fu);
    q[2] = pack4_fp4_u8((v0 >> 4) & 0x0F0F0F0Fu);
    q[3] = pack4_fp4_u8((v1 >> 4) & 0x0F0F0F0Fu);
    u32 v2 = w32[bw + 3u + s0 * 2u];
    u32 v3 = w32[bw + 4u + s0 * 2u];
    q[4] = pack4_fp4_u8(v2 & 0x0F0F0F0Fu);
    q[5] = pack4_fp4_u8(v3 & 0x0F0F0F0Fu);
    q[6] = pack4_fp4_u8((v2 >> 4) & 0x0F0F0F0Fu);
    q[7] = pack4_fp4_u8((v3 >> 4) & 0x0F0F0F0Fu);
}

extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_q8_0_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        u32 xb0 = qmvid_xb0(s, x_stride_blk);
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d;
            dqi32_moe_q8_0(w32, rb, blk, q, d);
            u32x4 xa = xq4[(xb0 + blk) * 2u];
            u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
            i32 sd = sdot4_zero(q[0], xa.x);
            sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
            sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
            acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_mxfp4_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u8* wr = w + (u64)ids[slot_base + s] * slice_bytes + (u64)row * row_bytes;
        u32 kblocks = k >> 5;
        u32 xb0 = qmvid_xb0(s, x_stride_blk);
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            const u8* bp = wr + (u64)blk * 17u;
            float d = e8m0_half_f32(bp[0]);
            u32 q[8];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                u32 v = load_u32_u8(bp + 1u + (u32)i * 4u);
                q[i] = pack4_fp4_u8(v & 0x0F0F0F0Fu);
                q[i + 4] = pack4_fp4_u8((v >> 4u) & 0x0F0F0F0Fu);
            }
            u32x4 xa = xq4[(xb0 + blk) * 2u];
            u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
            i32 sd = sdot4_zero(q[0], xa.x);
            sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
            sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
            acc = __fmaf_rn(d * xsc[xb0 + blk].x, (float)sd, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void add_bias_id_f32(
    float* __restrict__ y, const float* __restrict__ bias, const u32* __restrict__ ids,
    u32 y_off, u32 slot_base, u32 m, u32 count
) {
    u32 col = blockIdx.x * 256u + threadIdx.x;
    u32 s = blockIdx.y;
    if (col >= m || s >= count) return;
    u32 e = ids[slot_base + s];
    y[(u64)y_off + (u64)s * m + col] += bias[(u64)e * m + col];
}

extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_nvfp4_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        u32 xb0 = qmvid_xb0(s, x_stride_blk);
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d0, d1;
            dqi32_moe_nvfp4(w32, rb, blk, q, d0, d1);
            u32x4 xa = xq4[(xb0 + blk) * 2u];
            u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
            i32 i0 = sdot4_zero(q[0], xa.x);
            i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
            i32 i1 = sdot4_zero(q[4], xc.x);
            i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
            acc = __fmaf_rn(xsc[xb0 + blk].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

__device__ __forceinline__ void dqi32_moe_q4_k(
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

__device__ __forceinline__ void dqi32_moe_q6_k(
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


// Q6_K counterpart for small K (256/512): packs 4/2 rows per warp with 8/16 active lanes per row,
// keeping the exact per-lane block order and shuffle tree of qmv1_q6_k.
#define DEFINE_QMV1_Q6_K_SUBWARP(NAME, GROUP) \
extern "C" __global__ __launch_bounds__(128) \
void NAME( \
    const u32* __restrict__ w32, \
    const u32x4* __restrict__ xq4, \
    const f32x4* __restrict__ xsc, \
    float* __restrict__ y, \
    u32 k, u32 m, u32 row_bytes \
) { \
    u32 tid = threadIdx.x; \
    u32 sub = tid / (GROUP); \
    u32 slane = tid % (GROUP); \
    u32 row = (blockIdx.x * 4u + threadIdx.y) * (32u / (GROUP)) + sub; \
    float acc = 0.0f; \
    if (row < m) { \
        u32 rb = row * row_bytes; \
        u32 kblocks = k >> 5; \
        for (u32 blk = slane; blk < kblocks; blk += (GROUP)) { \
            u32 q[8]; float d0, d1; \
            dqi32_moe_q6_k(w32, rb, blk, q, d0, d1); \
            u32x4 xa = xq4[blk * 2u]; \
            u32x4 xc = xq4[blk * 2u + 1u]; \
            i32 i0 = sdot4_zero(q[0], xa.x); \
            i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0); \
            i32 i1 = sdot4_zero(q[4], xc.x); \
            i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1); \
            acc = __fmaf_rn(xsc[blk].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc); \
        } \
    } \
    for (int off = (GROUP) / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off, GROUP); \
    if (slane == 0u && row < m) y[row] = acc; \
}
DEFINE_QMV1_Q6_K_SUBWARP(qmv1_q6_k_sw8, 8u)
DEFINE_QMV1_Q6_K_SUBWARP(qmv1_q6_k_sw16, 16u)

extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_q4_k_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        u32 xb0 = qmvid_xb0(s, x_stride_blk);
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d, mn;
            dqi32_moe_q4_k(w32, rb, blk, q, d, mn);
            u32x4 xa = xq4[(xb0 + blk) * 2u];
            u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
            i32 sd = sdot4_zero(q[0], xa.x);
            sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
            sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
            f32x4 xs = xsc[xb0 + blk];
            acc = __fmaf_rn(d * xs.x, (float)sd, acc);
            acc = __fmaf_rn(-mn, xs.y + xs.z, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// Q4_K k=512 indexed matvec with 16-lane subwarps (2 rows per warp): the full-warp kernel
// leaves lanes 16..31 idle at kblocks=16. Same per-lane block order and shuffle tree.
extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_q4_k_sw16(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 sub = tid >> 4;
    u32 slane = tid & 15u;
    u32 row = (blockIdx.x * 4u + threadIdx.y) * 2u + sub;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        u32 xb0 = qmvid_xb0(s, x_stride_blk);
        for (u32 blk = slane; blk < kblocks; blk += 16u) {
            u32 q[8]; float d, mn;
            dqi32_moe_q4_k(w32, rb, blk, q, d, mn);
            u32x4 xa = xq4[(xb0 + blk) * 2u];
            u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
            i32 sd = sdot4_zero(q[0], xa.x);
            sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
            sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
            f32x4 xs = xsc[xb0 + blk];
            acc = __fmaf_rn(d * xs.x, (float)sd, acc);
            acc = __fmaf_rn(-mn, xs.y + xs.z, acc);
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
    if (slane == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

__device__ __forceinline__ void dqi32_moe_q5_k(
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
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 qh = w32[(b >> 2) + 4u + (u32)i];
        u32 hi = (((qh >> j) & 0x01010101u) << 4);
        q[i] = ((w32[qo + i] >> sh) & 0x0F0F0F0Fu) | hi;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_q5_k_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 s = blockIdx.y;
    u32 kblocks = k >> 5;
    float acc = 0.0f;
    if (kblocks <= 16u) {
        u32 half = tid >> 4;
        u32 slane = tid & 15u;
        u32 row = (blockIdx.x * 4u + threadIdx.y) * 2u + half;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = slane; blk < kblocks; blk += 16u) {
                u32 q[8]; float d, mn;
                dqi32_moe_q5_k(w32, rb, blk, q, d, mn);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                f32x4 xs = xsc[xb0 + blk];
                acc = __fmaf_rn(d * xs.x, (float)sd, acc);
                acc = __fmaf_rn(-mn, xs.y + xs.z, acc);
            }
        }
        if (half == 0u) {
            if (tid < 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        } else {
            if (tid >= 16u) for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 16);
        }
        if ((tid == 0u || tid == 16u) && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    } else {
        u32 row = blockIdx.x * 4u + threadIdx.y;
        if (row < m) {
            const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
            u32 rb = row * row_bytes;
            u32 xb0 = qmvid_xb0(s, x_stride_blk);
            for (u32 blk = tid; blk < kblocks; blk += 32u) {
                u32 q[8]; float d, mn;
                dqi32_moe_q5_k(w32, rb, blk, q, d, mn);
                u32x4 xa = xq4[(xb0 + blk) * 2u];
                u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
                i32 sd = sdot4_zero(q[0], xa.x);
                sd = sdot4(q[1], xa.y, sd); sd = sdot4(q[2], xa.z, sd); sd = sdot4(q[3], xa.w, sd);
                sd = sdot4(q[4], xc.x, sd); sd = sdot4(q[5], xc.y, sd); sd = sdot4(q[6], xc.z, sd); sd = sdot4(q[7], xc.w, sd);
                f32x4 xs = xsc[xb0 + blk];
                acc = __fmaf_rn(d * xs.x, (float)sd, acc);
                acc = __fmaf_rn(-mn, xs.y + xs.z, acc);
            }
        }
        acc = wave32_sum_f32_shfl_order(acc);
        if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qmvid_q8_q6_k_b32(
    const u8* __restrict__ w, const u32x4* __restrict__ xq4, const f32x4* __restrict__ xsc,
    float* __restrict__ y, const u32* __restrict__ tbl, const u32* __restrict__ ids,
    u32 slot_base, u32 y_off, u32 k, u32 m, u32 row_bytes, u64 slice_bytes, u32 x_stride_blk
) {
    (void)tbl;
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 4u + threadIdx.y;
    u32 s = blockIdx.y;
    float acc = 0.0f;
    if (row < m) {
        const u32* w32 = (const u32*)(w + (u64)ids[slot_base + s] * slice_bytes);
        u32 rb = row * row_bytes;
        u32 kblocks = k >> 5;
        u32 xb0 = qmvid_xb0(s, x_stride_blk);
        for (u32 blk = tid; blk < kblocks; blk += 32u) {
            u32 q[8]; float d0, d1;
            dqi32_moe_q6_k(w32, rb, blk, q, d0, d1);
            u32x4 xa = xq4[(xb0 + blk) * 2u];
            u32x4 xc = xq4[(xb0 + blk) * 2u + 1u];
            i32 i0 = sdot4_zero(q[0], xa.x);
            i0 = sdot4(q[1], xa.y, i0); i0 = sdot4(q[2], xa.z, i0); i0 = sdot4(q[3], xa.w, i0);
            i32 i1 = sdot4_zero(q[4], xc.x);
            i1 = sdot4(q[5], xc.y, i1); i1 = sdot4(q[6], xc.z, i1); i1 = sdot4(q[7], xc.w, i1);
            acc = __fmaf_rn(xsc[xb0 + blk].x, __fmaf_rn(d0, (float)i0, d1 * (float)i1), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (tid == 0u && row < m) y[(u64)y_off + (u64)s * m + row] = acc;
}

// IQ2_XXS / IQ2_XS / IQ2_S 8-weight unpackers (Q8 dot4), ported from PolyStrata's
// engine/src/kernels/cuda/iq_kernels.cu vec_dot_iq2_*_q8_1. Grid tables come from the shared iq_tbl:
// IQ2XS at 0, IQ2XXS at 1936 (lo, hi pairs), IQ2S at 2448, KSIGNS at 1792.
__device__ __forceinline__ void dqi8_moe_iq2_xxs(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    const u8* bp = wr + (k0 >> 8) * 66u;
    u32 ib = (k0 >> 5) & 7u;
    u32 l = (k0 >> 3) & 3u;
    u32 aux32 = load_u32_u8(bp + 2u + ib * 8u + 4u);
    d = f16at_u8(bp, 0u) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    u32 sg = tbl[1792u + ((aux32 >> (7u * l)) & 127u)];
    u32 gidx = bp[2u + ib * 8u + l];
    q0 = apply_signs4(tbl[1936u + 2u * gidx], sg);
    q1 = apply_signs4(tbl[1936u + 2u * gidx + 1u], sg >> 4);
}

__device__ __forceinline__ void dqi8_moe_iq2_xs(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    const u8* bp = wr + (k0 >> 8) * 74u;
    u32 ib = (k0 >> 5) & 7u;
    u32 l = (k0 >> 3) & 3u;
    u32 o = 2u + ib * 8u + 2u * l;
    u32 qq = (u32)bp[o] | ((u32)bp[o + 1u] << 8u);
    u32 sc = bp[66u + ib];
    d = f16at_u8(bp, 0u) * 0.25f * (0.5f + (float)((l < 2u) ? (sc & 0xFu) : (sc >> 4)));
    u32 sg = tbl[1792u + (qq >> 9)];
    u32 gidx = qq & 511u;
    q0 = apply_signs4(tbl[2u * gidx], sg);
    q1 = apply_signs4(tbl[2u * gidx + 1u], sg >> 4);
}

__device__ __forceinline__ void dqi8_moe_iq2_s(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    const u8* bp = wr + (k0 >> 8) * 82u;
    u32 ib = (k0 >> 5) & 7u;
    u32 l = (k0 >> 3) & 3u;
    u32 qhb = bp[66u + ib];
    u32 sc = bp[74u + ib];
    d = f16at_u8(bp, 0u) * 0.25f * (0.5f + (float)((l < 2u) ? (sc & 0xFu) : (sc >> 4)));
    u32 gidx = (u32)bp[2u + ib * 4u + l] | ((qhb << (8u - 2u * l)) & 0x300u);
    u32 sg = bp[34u + ib * 4u + l];
    q0 = apply_signs4(tbl[2448u + 2u * gidx], sg & 0xFu);
    q1 = apply_signs4(tbl[2448u + 2u * gidx + 1u], sg >> 4);
}

// IQ1_M 8-weight unpacker (Q8 dot4), ported from iq_kernels.rs::dqi8_iq1_m. The 56-byte blocks
// keep the 4 per-16 scales in bytes 48..55 and the 8 grid/sign bytes at 32..47.
__device__ __forceinline__ void dqi8_moe_iq1_m(
    const u8* __restrict__ wr, const u32* __restrict__ tbl, u32 k0, u32& q0, u32& q1, float& d
) {
    const u8* bp = wr + (k0 >> 8) * 56u;
    u32 ib = (k0 >> 5) & 7u;
    u32 l = (k0 >> 3) & 3u;
    u32 sca = load_u32_u8(bp + 48u);
    u32 scb = load_u32_u8(bp + 52u);
    u32 sc0 = sca & 0xFFFFu, sc1 = sca >> 16;
    u32 sc2 = scb & 0xFFFFu, sc3 = scb >> 16;
    u32 dbits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    float dsup = f16_bits_to_f32((u16)dbits);
    u32 s16 = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
    u32 ssh = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
    d = dsup * (float)(2u * ((s16 >> ssh) & 7u) + 1u) * 0.125f;
    u32 qb = bp[32u + ib * 2u + (l >> 1)];
    u32 hi = ((l & 1u) == 0u) ? ((qb << 8) & 0x700u) : ((qb << 4) & 0x700u);
    u32 gidx = (u32)bp[ib * 4u + l] | hi;
    bool neg = (qb & (((l & 1u) == 0u) ? 0x08u : 0x80u)) != 0u;
    u32 c = neg ? 0x09090909u : 0x07070707u;
    q0 = sub_bytes(tbl[8592u + 2u * gidx], c);
    q1 = sub_bytes(tbl[8592u + 2u * gidx + 1u], c);
}

DEFINE_QMMG_NOMIN(qmmg_iq2_xxs, dqi8_moe_iq2_xxs)
DEFINE_QMMG_S16(qmmg_iq2_xs, dqi8_moe_iq2_xs)
DEFINE_QMMG_S16(qmmg_iq2_s, dqi8_moe_iq2_s)
DEFINE_QMMG_S16(qmmg_iq1_m, dqi8_moe_iq1_m)
DEFINE_QMMG_NOMIN_X2(qmmg_iq2_xxs_x2, dqi8_moe_iq2_xxs)
DEFINE_QMMG_S16X2(qmmg_iq2_s_x2, dqi8_moe_iq2_s)

DEFINE_QMVID_Q8_NOMIN(qmvid_q8_nvfp4, dqi8_moe_nvfp4)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq3_xxs, dqi8_moe_iq3_xxs)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq3_s, dqi8_moe_iq3_s)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq4_xs, dqi8_moe_iq4_xs)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq2_xxs, dqi8_moe_iq2_xxs)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq2_xs, dqi8_moe_iq2_xs)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq2_s, dqi8_moe_iq2_s)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_iq1_m, dqi8_moe_iq1_m)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_q8_0, dqi8_moe_q8_0)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_mxfp4, dqi8_moe_mxfp4)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_q2_0, dqi8_moe_q2_0)
DEFINE_QMVID_Q8_NOMIN(qmvid_q8_q6_k, dqi8_moe_q6_k)
DEFINE_QMVID_Q8_MIN(qmvid_q8_q4_k, dqi8_moe_q4_k)
DEFINE_QMVID_Q8_MIN(qmvid_q8_q5_k, dqi8_moe_q5_k)

// Long-row variant of `rms_norm_f32` (Xing's 4 x n_embd hyper-connection streams): four independent loads in flight
// per step, with the squares accumulated in the same per-thread order, so the result is bit-identical. Lives in the
// MoE module (Xing / Inkling only): changing the dense kernel module shifts dense decode by ~2% (code layout).
extern "C" __global__ __launch_bounds__(256)
void rms_norm_long_f32(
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
    u32 i = lid;
    for (; i + 768u < n; i += 1024u) {
        float v0 = xr[i], v1 = xr[i + 256u], v2 = xr[i + 512u], v3 = xr[i + 768u];
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        ss += v3 * v3;
    }
    for (; i < n; i += 256u) {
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
    i = lid;
    for (; i + 768u < n; i += 1024u) {
        float x0 = xr[i], x1 = xr[i + 256u], x2 = xr[i + 512u], x3 = xr[i + 768u];
        float w0 = w[i], w1 = w[i + 256u], w2 = w[i + 512u], w3 = w[i + 768u];
        yr[i] = x0 * scale * w0;
        yr[i + 256u] = x1 * scale * w1;
        yr[i + 512u] = x2 * scale * w2;
        yr[i + 768u] = x3 * scale * w3;
    }
    for (; i < n; i += 256u) {
        yr[i] = xr[i] * scale * w[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Xing4.0 (MLA + Hyper-Connections) kernels
// ---------------------------------------------------------------------------
// One wave per token. Lane i = s * 4 + d (< 16) owns matrix entry c[s][d]; the sums over a row or column are gathered
// with shuffles and added in the original sequential order (eps, then s or d = 0..3), so the result is bit-identical
// to the former single-thread version while taking a few microseconds instead of tens.
extern "C" __global__ __launch_bounds__(32)
void hc_sinkhorn_f32(
    const float* __restrict__ mixes,
    const float* __restrict__ params,
    float* __restrict__ out_hc,
    u32 iters,
    float hc_eps
) {
    u32 b = blockIdx.y;
    u32 mb = b * 24u;
    u32 lane = threadIdx.x;
    if (lane < 4u) {
        float s0 = params[0];
        out_hc[mb + lane] = 1.0f / (1.0f + expf(-(mixes[mb + lane] * s0 + params[3u + lane])));
    } else if (lane < 8u) {
        float s1 = params[1];
        u32 h = lane - 4u;
        out_hc[mb + 4u + h] = 2.0f / (1.0f + expf(-(mixes[mb + 4u + h] * s1 + params[3u + 4u + h])));
    }
    u32 i = lane & 15u;
    u32 s = i >> 2, d = i & 3u;
    float s2 = params[2];
    // Entry (s, d) came from k = d * 4 + s of the mixes.
    u32 k = d * 4u + s;
    float c = fminf(fmaxf(mixes[mb + 8u + k] * s2 + params[3u + 8u + k], -30.0f), 30.0f);
    // Softmax over s (fixed d).
    float peak = -1e30f;
    for (u32 t = 0u; t < 4u; t++) peak = fmaxf(peak, __shfl(c, t * 4u + d, 32));
    float e = expf(c - peak);
    float sum = 0.0f;
    for (u32 t = 0u; t < 4u; t++) sum += __shfl(e, t * 4u + d, 32);
    c = e / sum;
    // Row normalization (sum over d for fixed s).
    sum = hc_eps;
    for (u32 t = 0u; t < 4u; t++) sum += __shfl(c, s * 4u + t, 32);
    c /= sum;
    for (u32 it = 1u; it < iters; it++) {
        sum = hc_eps;
        for (u32 t = 0u; t < 4u; t++) sum += __shfl(c, t * 4u + d, 32);
        c /= sum;
        sum = hc_eps;
        for (u32 t = 0u; t < 4u; t++) sum += __shfl(c, s * 4u + t, 32);
        c /= sum;
    }
    if (lane < 16u) out_hc[mb + 8u + i] = c;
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

// Prefill variant of `mla_attn_f16`: each wave handles MLA_QPW consecutive query tokens of one head. They share
// every K load and run independent softmax chains the scheduler can interleave (the single-query kernel is
// latency-bound on shuffle-reduce -> exp -> update). Per query the arithmetic and key order are unchanged.
// Grid: (n_heads / 8, batch.div_ceil(MLA_QPW), 1); no split-K, no step meta.
#define MLA_QPW 2
extern "C" __global__ __launch_bounds__(256)
void mla_attn_prefill2_f16(
    const float* __restrict__ ql,
    const float* __restrict__ qf,
    const u32* __restrict__ kvc,
    float* __restrict__ o,
    u32 key_dim,
    u32 nope,
    u32 n_rot,
    u32 latent,
    u32 pos0,
    u32 kv_layer_off,
    float kq_scale,
    u32 batch
) {
    u32 tid = threadIdx.x;
    u32 g = tid >> 5;
    u32 lane = tid & 31u;
    u32 nh = gridDim.x * 8u;
    u32 h = blockIdx.x * 8u + g;
    u32 base = blockIdx.y * MLA_QPW;
    u32 half_lat = latent >> 1;
    u32 half_rot = n_rot >> 1;
    u32 half_hd = half_lat + half_rot;

    // Query i is real when base + i < batch (it then sees pos0 + base + i + 1 keys); padding queries see none.
    u32 n_t[MLA_QPW];
    u32 qh[MLA_QPW];
    u32 n_max = 0u;
    #pragma unroll
    for (u32 i = 0u; i < MLA_QPW; i++) {
        bool real = base + i < batch;
        n_t[i] = real ? pos0 + base + i + 1u : 0u;
        qh[i] = (real ? base + i : batch - 1u) * nh + h;
        n_max = max(n_max, n_t[i]);
    }

    float ql0[MLA_QPW][8], ql1[MLA_QPW][8], acc0[MLA_QPW][8], acc1[MLA_QPW][8];
    float qr0[MLA_QPW][2], qr1[MLA_QPW][2];
    #pragma unroll
    for (u32 i = 0u; i < MLA_QPW; i++) {
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < half_lat) {
                ql0[i][j] = ql[qh[i] * latent + 2u * d];
                ql1[i][j] = ql[qh[i] * latent + 2u * d + 1u];
            } else {
                ql0[i][j] = 0.0f; ql1[i][j] = 0.0f;
            }
            acc0[i][j] = 0.0f; acc1[i][j] = 0.0f;
        }
        #pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            u32 d = lane + 32u * r;
            if (d < half_rot) {
                qr0[i][r] = qf[qh[i] * key_dim + nope + 2u * d];
                qr1[i][r] = qf[qh[i] * key_dim + nope + 2u * d + 1u];
            } else {
                qr0[i][r] = 0.0f; qr1[i][r] = 0.0f;
            }
        }
    }

    float m[MLA_QPW], l[MLA_QPW];
    #pragma unroll
    for (u32 i = 0u; i < MLA_QPW; i++) { m[i] = -1e38f; l[i] = 0.0f; }
    for (u32 t = 0u; t < n_max; t++) {
        u32 kb = kv_layer_off + t * half_hd;
        float k0[8], k1[8];
        float part[MLA_QPW];
        #pragma unroll
        for (u32 i = 0u; i < MLA_QPW; i++) part[i] = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < half_lat) {
                u32 pk = kvc[kb + d];
                k0[j] = f16_to_f32((u16)(pk & 0xFFFFu));
                k1[j] = f16_to_f32((u16)(pk >> 16));
                #pragma unroll
                for (u32 i = 0u; i < MLA_QPW; i++)
                    part[i] = __fmaf_rn(ql0[i][j], k0[j], __fmaf_rn(ql1[i][j], k1[j], part[i]));
            } else {
                k0[j] = 0.0f; k1[j] = 0.0f;
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            u32 d = lane + 32u * r;
            if (d < half_rot) {
                u32 pk = kvc[kb + half_lat + d];
                float x0 = f16_to_f32((u16)(pk & 0xFFFFu));
                float x1 = f16_to_f32((u16)(pk >> 16));
                #pragma unroll
                for (u32 i = 0u; i < MLA_QPW; i++)
                    part[i] = __fmaf_rn(qr0[i][r], x0, __fmaf_rn(qr1[i][r], x1, part[i]));
            }
        }
        #pragma unroll
        for (u32 i = 0u; i < MLA_QPW; i++) part[i] = wave32_sum_f32(part[i]);
        #pragma unroll
        for (u32 i = 0u; i < MLA_QPW; i++) {
            if (t < n_t[i]) {
                float score = part[i] * kq_scale;
                float m_new = fmaxf(m[i], score);
                float p = __expf(score - m_new);
                if (m_new > m[i]) {
                    // The running max moved: rescale the accumulators (uniform across the wave).
                    float alpha = __expf(m[i] - m_new);
                    l[i] = l[i] * alpha + p;
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; j++) {
                        acc0[i][j] = __fmaf_rn(acc0[i][j], alpha, p * k0[j]);
                        acc1[i][j] = __fmaf_rn(acc1[i][j], alpha, p * k1[j]);
                    }
                    m[i] = m_new;
                } else {
                    // alpha == 1 exactly: a single fused multiply-add per element.
                    l[i] += p;
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; j++) {
                        acc0[i][j] = __fmaf_rn(p, k0[j], acc0[i][j]);
                        acc1[i][j] = __fmaf_rn(p, k1[j], acc1[i][j]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (u32 i = 0u; i < MLA_QPW; i++) {
        if (base + i < batch) {
            float inv = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < half_lat) {
                    o[qh[i] * latent + 2u * d] = acc0[i][j] * inv;
                    o[qh[i] * latent + 2u * d + 1u] = acc1[i][j] * inv;
                }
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

// Batched `inkling_ctrl_f32`: grid.y is the token. Gain and forget rows are read in place (row stride `ne`),
// so prefill needs neither per-token copies nor one launch per token.
extern "C" __global__ __launch_bounds__(256)
void inkling_ctrl_batch_f32(
    float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gain,
    const float* __restrict__ forget,
    u32 cur_off,
    u32 msg_off,
    u32 ne
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= ne) return;
    u64 t = blockIdx.y;
    u64 row = t * ne + i;
    float c = cur[cur_off + row];
    float m = msg[msg_off + row];
    float g = tanhf(gain[row]);
    float f = tanhf(forget[row]);
    cur[cur_off + row] = c - f * c + g * m;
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
    // Global-memory WAR barrier: warps tl=1..7 read `hist` above before warp tl=0 overwrites it.
    __syncthreads();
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
void inkling_kv_store1_f16(
    const float* __restrict__ kc,
    const float* __restrict__ vc,
    u32* __restrict__ kcache,
    u32* __restrict__ vcache,
    const u32* __restrict__ step_meta,
    u32 n_head_kv, u32 hd, u32 is_swa, u32 cap, u32 pos, u32 kv_slot_off,
    float qk_clip, float eps
) {
    if (step_meta != nullptr) pos = step_meta[0];
    __shared__ float sred[128];
    __shared__ float sk[128];
    __shared__ float sv[128];
    u32 kvh = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 slot = (is_swa != 0u) ? (pos % cap) : pos;
    u32 half_hd = hd >> 1;
    float kv = kc[kvh * hd + tid];
    sred[tid] = kv * kv;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) { if (tid < s) sred[tid] += sred[tid + s]; lds_barrier(); }
    float knorm = sqrtf(sred[0]);
    lds_barrier();
    sk[tid] = kv * ((knorm > qk_clip) ? (qk_clip / knorm) : 1.0f);
    float vv = vc[kvh * hd + tid];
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

// Decode attention, split-K pass (hd 128, n_rel <= 16, group = n_head / n_head_kv <= 4). Workgroup
// (kv head, split) covers keys [t_start + split * chunk, +chunk) for every query head of the group, so
// each K/V row is read once; 16 lanes per key (8 dims each, coalesced), 16 keys in flight. The sink and
// the output gate are applied by inkling_attn_merge_f16. The split count is fixed (graph capture);
// splits past the context end write an empty state.
extern "C" __global__ __launch_bounds__(256)
void inkling_attn_split_f16(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ qclip,
    const float* __restrict__ rclip,
    const float* __restrict__ rbias,
    const u32* __restrict__ kcache,
    const u32* __restrict__ vcache,
    float* __restrict__ part,
    const u32* __restrict__ step_meta,
    u32 q_off, u32 r_off, u32 s_off, u32 n_head, u32 n_head_kv, u32 n_rel, u32 n_extent,
    u32 n_swa, u32 is_swa, u32 cap, u32 pos, u32 kv_slot_off,
    float qk_clip, float rel_clip, float tau, u32 n_splits
) {
    if (step_meta != nullptr) {
        pos = step_meta[0];
        tau = __uint_as_float(step_meta[1]);
    }
    __shared__ float sm_m[16 * 4];
    __shared__ float sm_l[16 * 4];
    __shared__ float sm_acc[16 * 4 * 128];
    u32 kvh = blockIdx.x;
    u32 split = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 grp = tid >> 4;
    u32 sub = tid & 15u;
    u32 group = n_head / n_head_kv;
    u32 half_kv_dim = n_head_kv * 64u;
    float tau_e = (is_swa == 0u) ? tau : 1.0f;
    float scale = rsqrtf(128.0f);

    u32 t_start = (is_swa != 0u && pos + 1u > n_swa) ? (pos + 1u - n_swa) : 0u;
    u32 t_len = pos + 1u - t_start;
    u32 chunk = max(64u, (t_len + n_splits - 1u) / n_splits);
    u32 c0 = t_start + split * chunk;
    u32 c1 = min(c0 + chunk, pos + 1u);
    if (c0 > pos) {
        if (tid < group) part[(split * n_head + kvh * group + tid) * 130u] = -3.0e38f;
        return;
    }

    float qv[4][8];
    float rv[4];
    float sink[4];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        u32 h = kvh * group + min(g, group - 1u);
        float ss = 0.0f;
        #pragma unroll
        for (u32 d = 0u; d < 8u; d++) {
            u32 i = h * 128u + sub * 8u + d;
            float v = q[q_off + i] * qclip[i];
            qv[g][d] = v;
            ss += v * v;
        }
        ss += __shfl_xor(ss, 8, 16); ss += __shfl_xor(ss, 4, 16); ss += __shfl_xor(ss, 2, 16); ss += __shfl_xor(ss, 1, 16);
        float qn = sqrtf(ss);
        float qf = ((qn > qk_clip) ? (qk_clip / qn) : 1.0f) * tau_e * scale;
        #pragma unroll
        for (u32 d = 0u; d < 8u; d++) qv[g][d] *= qf;
        float rr = (sub < n_rel) ? r[r_off + h * n_rel + sub] * rclip[h * n_rel + sub] : 0.0f;
        float rs = rr * rr;
        rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16); rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
        float rn = sqrtf(rs);
        rv[g] = rr * ((rn > rel_clip) ? (rel_clip / rn) : 1.0f) * tau_e;
        sink[g] = sinks[s_off + h];
    }

    float m[4], l[4], acc[4][8];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        m[g] = -3.0e38f;
        l[g] = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) acc[g][j] = 0.0f;
    }

    for (u32 tb = c0; tb < c1; tb += 16u) {
        u32 t = tb + grp;
        bool live = t < c1;
        u32 tt = live ? t : c0;
        u32 sp = (is_swa != 0u) ? (tt % cap) : tt;
        u32 kb = kv_slot_off + sp * half_kv_dim + kvh * 64u + sub * 4u;
        float k8[8], v8[8];
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 pk = kcache[kb + j];
            u32 pv = vcache[kb + j];
            k8[2u * j] = f16_to_f32((u16)(pk & 0xFFFFu));
            k8[2u * j + 1u] = f16_to_f32((u16)(pk >> 16));
            v8[2u * j] = f16_to_f32((u16)(pv & 0xFFFFu));
            v8[2u * j + 1u] = f16_to_f32((u16)(pv >> 16));
        }
        u32 dist = pos - tt;
        float rb = (sub < n_rel && dist < n_extent) ? rbias[dist * n_rel + sub] : 0.0f;
        #pragma unroll
        for (u32 g = 0u; g < 4u; g++) {
            if (g >= group) break;
            float ps = rb * rv[g];
            #pragma unroll
            for (u32 d = 0u; d < 8u; d++) ps = __fmaf_rn(qv[g][d], k8[d], ps);
            ps += __shfl_xor(ps, 8, 16); ps += __shfl_xor(ps, 4, 16); ps += __shfl_xor(ps, 2, 16); ps += __shfl_xor(ps, 1, 16);
            float sc = ps - sink[g];
            if (live) {
                float mn = fmaxf(m[g], sc);
                float a = __expf(m[g] - mn);
                float p = __expf(sc - mn);
                l[g] = l[g] * a + p;
                #pragma unroll
                for (u32 d = 0u; d < 8u; d++) acc[g][d] = acc[g][d] * a + p * v8[d];
                m[g] = mn;
            }
        }
    }

    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        if (sub == 0u) {
            sm_m[grp * 4u + g] = m[g];
            sm_l[grp * 4u + g] = l[g];
        }
        #pragma unroll
        for (u32 d = 0u; d < 8u; d++) sm_acc[(grp * 4u + g) * 128u + sub * 8u + d] = acc[g][d];
    }
    lds_barrier();
    for (u32 i = tid; i < group * 128u; i += 256u) {
        u32 g = i / 128u;
        u32 d = i % 128u;
        float M = -3.0e38f;
        for (u32 q2 = 0u; q2 < 16u; q2++) M = fmaxf(M, sm_m[q2 * 4u + g]);
        float L = 0.0f, A = 0.0f;
        for (u32 q2 = 0u; q2 < 16u; q2++) {
            float mg = sm_m[q2 * 4u + g];
            float w = (mg > -1.0e38f) ? __expf(mg - M) : 0.0f;
            L += sm_l[q2 * 4u + g] * w;
            A += sm_acc[(q2 * 4u + g) * 128u + d] * w;
        }
        u32 h = kvh * group + g;
        u32 base = (split * n_head + h) * 130u;
        part[base + 2u + d] = A;
        if (d == 0u) { part[base] = M; part[base + 1u] = L; }
    }
}

extern "C" __global__ __launch_bounds__(128)
void inkling_attn_merge_f16(
    const float* __restrict__ part,
    const float* __restrict__ gate,
    float* __restrict__ o,
    u32 g_off, u32 n_head, u32 n_splits
) {
    u32 h = blockIdx.x;
    u32 d = threadIdx.x;
    float m = 0.0f, l = 1.0f, acc = 0.0f;
    for (u32 s = 0u; s < n_splits; s++) {
        u32 base = (s * n_head + h) * 130u;
        float ms = part[base];
        if (!(ms > -1.0e38f)) continue;
        float mn = fmaxf(m, ms);
        float a = __expf(m - mn);
        float b = __expf(ms - mn);
        l = l * a + part[base + 1u] * b;
        acc = acc * a + part[base + 2u + d] * b;
        m = mn;
    }
    float gv = 1.0f / (1.0f + expf(-gate[g_off + h * 128u + d]));
    o[h * 128u + d] = acc / l * gv;
}

// Prefill attention, one workgroup per (kv head, token): all `group` query heads sharing the KV head
// read each K/V row once (16 lanes per key, coalesced), online softmax over the token's whole window,
// sink and gate applied in-kernel. Same parameters as inkling_attn_batch_f16 (hd 128, n_rel <= 16,
// group <= 4).
extern "C" __global__ __launch_bounds__(256)
void inkling_attn_batch2_f16(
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
    __shared__ float sm_m[16 * 4];
    __shared__ float sm_l[16 * 4];
    __shared__ float sm_acc[16 * 4 * 128];
    u32 kvh = blockIdx.x;
    u32 tk = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 grp = tid >> 4;
    u32 sub = tid & 15u;
    u32 group = n_head / n_head_kv;
    u32 half_kv_dim = n_head_kv * 64u;
    u32 tpos = pos + tk;
    float tau = 1.0f + log_alpha * logf(fmaxf(((float)tpos + 1.0f) / log_floor, 1.0f));
    float tau_e = (is_swa == 0u) ? tau : 1.0f;
    float scale = rsqrtf(128.0f);

    float qv[4][8];
    float rv[4];
    float sink[4];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        u32 h = kvh * group + min(g, group - 1u);
        float ss = 0.0f;
        #pragma unroll
        for (u32 d = 0u; d < 8u; d++) {
            u32 i = h * 128u + sub * 8u + d;
            float v = q[q_off + tk * q_stride + i] * qclip[i];
            qv[g][d] = v;
            ss += v * v;
        }
        ss += __shfl_xor(ss, 8, 16); ss += __shfl_xor(ss, 4, 16); ss += __shfl_xor(ss, 2, 16); ss += __shfl_xor(ss, 1, 16);
        float qn = sqrtf(ss);
        float qf = ((qn > qk_clip) ? (qk_clip / qn) : 1.0f) * tau_e * scale;
        #pragma unroll
        for (u32 d = 0u; d < 8u; d++) qv[g][d] *= qf;
        float rr = (sub < n_rel) ? r[r_off + tk * r_stride + h * n_rel + sub] * rclip[h * n_rel + sub] : 0.0f;
        float rs = rr * rr;
        rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16); rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
        float rn = sqrtf(rs);
        rv[g] = rr * ((rn > rel_clip) ? (rel_clip / rn) : 1.0f) * tau_e;
        sink[g] = sinks[s_off + tk * s_stride + h];
    }

    float m[4], l[4], acc[4][8];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        m[g] = -3.0e38f;
        l[g] = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) acc[g][j] = 0.0f;
    }

    u32 c0 = (is_swa != 0u && tpos + 1u > n_swa) ? (tpos + 1u - n_swa) : 0u;
    u32 c1 = tpos + 1u;
    for (u32 tb = c0; tb < c1; tb += 16u) {
        u32 t = tb + grp;
        bool live = t < c1;
        u32 tt = live ? t : c0;
        u32 sp = (is_swa != 0u) ? (tt % cap) : tt;
        u32 kb = kv_slot_off + sp * half_kv_dim + kvh * 64u + sub * 4u;
        float k8[8], v8[8];
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 pk = kcache[kb + j];
            u32 pv = vcache[kb + j];
            k8[2u * j] = f16_to_f32((u16)(pk & 0xFFFFu));
            k8[2u * j + 1u] = f16_to_f32((u16)(pk >> 16));
            v8[2u * j] = f16_to_f32((u16)(pv & 0xFFFFu));
            v8[2u * j + 1u] = f16_to_f32((u16)(pv >> 16));
        }
        u32 dist = tpos - tt;
        float rb = (sub < n_rel && dist < n_extent) ? rbias[dist * n_rel + sub] : 0.0f;
        #pragma unroll
        for (u32 g = 0u; g < 4u; g++) {
            if (g >= group) break;
            float ps = rb * rv[g];
            #pragma unroll
            for (u32 d = 0u; d < 8u; d++) ps = __fmaf_rn(qv[g][d], k8[d], ps);
            ps += __shfl_xor(ps, 8, 16); ps += __shfl_xor(ps, 4, 16); ps += __shfl_xor(ps, 2, 16); ps += __shfl_xor(ps, 1, 16);
            float sc = ps - sink[g];
            if (live) {
                float mn = fmaxf(m[g], sc);
                float a = __expf(m[g] - mn);
                float p = __expf(sc - mn);
                l[g] = l[g] * a + p;
                #pragma unroll
                for (u32 d = 0u; d < 8u; d++) acc[g][d] = acc[g][d] * a + p * v8[d];
                m[g] = mn;
            }
        }
    }

    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        if (sub == 0u) {
            sm_m[grp * 4u + g] = m[g];
            sm_l[grp * 4u + g] = l[g];
        }
        #pragma unroll
        for (u32 d = 0u; d < 8u; d++) sm_acc[(grp * 4u + g) * 128u + sub * 8u + d] = acc[g][d];
    }
    lds_barrier();
    for (u32 i = tid; i < group * 128u; i += 256u) {
        u32 g = i / 128u;
        u32 d = i % 128u;
        float M = 0.0f;
        for (u32 q2 = 0u; q2 < 16u; q2++) M = fmaxf(M, sm_m[q2 * 4u + g]);
        // The zero-logit sink contributes exp(0 - M) to the denominator.
        float L = __expf(-M), A = 0.0f;
        for (u32 q2 = 0u; q2 < 16u; q2++) {
            float mg = sm_m[q2 * 4u + g];
            float w = (mg > -1.0e38f) ? __expf(mg - M) : 0.0f;
            L += sm_l[q2 * 4u + g] * w;
            A += sm_acc[(q2 * 4u + g) * 128u + d] * w;
        }
        u32 h = kvh * group + g;
        float gv = 1.0f / (1.0f + expf(-gate[g_off + tk * g_stride + h * 128u + d]));
        o[(tk * n_head + h) * 128u + d] = A / L * gv;
    }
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
            u32 e2 = 0u;
            if ((kb & 3u) == 0u) {
                // 16-byte loads (4 packed pairs at a time); the FMA order is unchanged.
                for (; e2 + 4u <= half_hd; e2 += 4u) {
                    u32x4 pk4 = *(const u32x4*)(kcache + kb + e2);
                    u32 pkv[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
                    #pragma unroll
                    for (u32 c = 0u; c < 4u; c++) {
                        u32 pk = pkv[c];
                        dot = __fmaf_rn(sq[2u * (e2 + c)], f16_to_f32((u16)(pk & 0xFFFFu)),
                              __fmaf_rn(sq[2u * (e2 + c) + 1u], f16_to_f32((u16)(pk >> 16)), dot));
                    }
                }
            }
            for (; e2 < half_hd; e2++) {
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
        u32 j = 0u;
        // Four V loads are issued before their FMAs (same accumulation order) so they overlap.
        for (; j + 4u <= tile_len; j += 4u) {
            u32 pv[4];
            #pragma unroll
            for (u32 c = 0u; c < 4u; c++) {
                u32 t = t_start + base + j + c;
                u32 sp = (is_swa != 0u) ? (t % cap) : t;
                pv[c] = vcache[kv_slot_off + sp * half_kv_dim + kvh * half_hd + d2];
            }
            #pragma unroll
            for (u32 c = 0u; c < 4u; c++) {
                float vv = (lane == 0u) ? f16_to_f32((u16)(pv[c] & 0xFFFFu)) : f16_to_f32((u16)(pv[c] >> 16));
                acc = __fmaf_rn(tile_p[j + c], vv, acc);
            }
        }
        for (; j < tile_len; j++) {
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

// ---------------------------------------------------------------------------
// Qwen4 sparse-attention indexer (Stage 3E)
// ---------------------------------------------------------------------------

// Graph-safe raw indexer key store: raw[(pos_buf[1] + blockIdx.y) * dim + i] = src[blockIdx.y * dim + i].
extern "C" __global__ __launch_bounds__(256)
void idx_store_raw_f32(
    float* __restrict__ raw,
    const float* __restrict__ src,
    const u32* __restrict__ pos_buf,
    u32 dim
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= dim) return;
    u32 pos = pos_buf[1] + blockIdx.y;
    raw[(u64)pos * dim + i] = src[(u64)blockIdx.y * dim + i];
}

// Pool one block of `kpool` raw indexer keys: mean -> RMSNorm with `w` -> split-halves RoPE at the
// block's first position. Text-only positions (triple equal), matching qwen4_hip's text batch path.
// If `pos_buf` is non-null, only pools the just-completed block at `pos_buf[1]` (graph-safe);
// otherwise pools blocks `b_lo + blockIdx.x` for `blockIdx.x < n_blocks`.
extern "C" __global__ __launch_bounds__(128)
void idx_pool_f32(
    const float* __restrict__ raw,
    const float* __restrict__ w,
    float* __restrict__ pooled,
    const u32* __restrict__ pos_buf,
    u32 b_lo,
    u32 kpool,
    u32 dim,
    u32 n_rot,
    float base,
    float eps
) {
    u32 tid = threadIdx.x;
    u32 b;
    if (pos_buf) {
        u32 p = pos_buf[1];
        if ((p + 1u) % kpool != 0u) return;
        b = (p + 1u) / kpool - 1u;
    } else {
        b = b_lo + blockIdx.x;
    }
    bool live = tid < dim;
    float acc = 0.0f;
    if (live) {
        for (u32 m = 0u; m < kpool; m++) acc += raw[((u64)b * kpool + m) * dim + tid];
        acc /= (float)kpool;
    }
    __shared__ float red[128];
    __shared__ float buf[128];
    red[tid] = live ? (acc * acc) : 0.0f;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] += red[tid + s];
        lds_barrier();
    }
    float v = 0.0f;
    if (live) v = acc * rsqrtf(red[0] / (float)dim + eps) * w[tid];
    buf[tid] = v;
    lds_barrier();
    if (!live) return;
    u32 half = n_rot >> 1u;
    float o = v;
    if (tid < n_rot) {
        u32 i = (tid < half) ? tid : (tid - half);
        float theta = (float)(b * kpool) * powf(base, -2.0f * (float)i / (float)n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        o = (tid < half) ? (buf[tid] * cs - buf[tid + half] * sn)
                          : (buf[tid - half] * sn + buf[tid] * cs);
    }
    pooled[(u64)b * dim + tid] = o;
}

// Graph-safe batch variant of `idx_pool_f32`: block `t` pools the block completed at
// `pos_buf[1] + t`, if `(pos_buf[1] + t + 1) % kpool == 0`. Grid: (rows,1,1), Block: (128,1,1).
extern "C" __global__ __launch_bounds__(128)
void idx_pool_posrows_f32(
    const float* __restrict__ raw,
    const float* __restrict__ w,
    float* __restrict__ pooled,
    const u32* __restrict__ pos_buf,
    u32 kpool,
    u32 dim,
    u32 n_rot,
    float base,
    float eps
) {
    u32 tid = threadIdx.x;
    u32 p = pos_buf[1] + blockIdx.x;
    if ((p + 1u) % kpool != 0u) return;
    u32 b = (p + 1u) / kpool - 1u;
    bool live = tid < dim;
    float acc = 0.0f;
    if (live) {
        for (u32 m = 0u; m < kpool; m++) acc += raw[((u64)b * kpool + m) * dim + tid];
        acc /= (float)kpool;
    }
    __shared__ float red[128];
    __shared__ float buf[128];
    red[tid] = live ? (acc * acc) : 0.0f;
    lds_barrier();
    for (u32 s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] += red[tid + s];
        lds_barrier();
    }
    float v = 0.0f;
    if (live) v = acc * rsqrtf(red[0] / (float)dim + eps) * w[tid];
    buf[tid] = v;
    lds_barrier();
    if (!live) return;
    u32 half = n_rot >> 1u;
    float o = v;
    if (tid < n_rot) {
        u32 i = (tid < half) ? tid : (tid - half);
        float theta = (float)(b * kpool) * powf(base, -2.0f * (float)i / (float)n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        o = (tid < half) ? (buf[tid] * cs - buf[tid + half] * sn)
                          : (buf[tid - half] * sn + buf[tid] * cs);
    }
    pooled[(u64)b * dim + tid] = o;
}

// score[t][b] = sum_h max(q[t,h] . pooled[b], 0) * wscale. Workgroups tile the pooled-block
// range (`blockIdx.y`, sized by the launcher for decode/verify); decode launches enough small
// workgroups to fill the GPU instead of one block per token.
// Each pooled key value is loaded once and feeds all indexer heads in the same d order; the
// per-head dot sums and the outer head accumulation keep their original order.
extern "C" __global__ __launch_bounds__(256)
void idx_score_f32(
    const float* __restrict__ idx_q,
    const float* __restrict__ pooled,
    float* __restrict__ scores,
    const u32* __restrict__ pos_buf,
    u32 pos0,
    u32 kpool,
    u32 top,
    u32 n_heads,
    u32 dim,
    u32 stride,
    float wscale,
    u32 vec4
) {
    u32 t = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 base = (pos_buf ? pos_buf[1] : pos0) + t;
    u32 nv = (base + 1u) / kpool;
    if (nv <= top) return;
    u32 b0 = blockIdx.y * blockDim.x + tid;
    u32 bstep = gridDim.y * blockDim.x;
    if (vec4 != 0u && (dim & 3u) == 0u) {
        for (u32 b = b0; b < nv; b += bstep) {
            float dots[16];
            #pragma unroll
            for (u32 h = 0u; h < 16u; h++) dots[h] = 0.0f;
            const float* kp = pooled + (u64)b * dim;
            for (u32 d = 0u; d < dim; d += 4u) {
                const float4 pv = *(const float4*)(kp + d);
                for (u32 h = 0u; h < n_heads; h++) {
                    const float* qp = idx_q + ((u64)t * n_heads + h) * dim;
                    const float4 qv = *(const float4*)(qp + d);
                    dots[h] = __fmaf_rn(qv.x, pv.x, dots[h]);
                    dots[h] = __fmaf_rn(qv.y, pv.y, dots[h]);
                    dots[h] = __fmaf_rn(qv.z, pv.z, dots[h]);
                    dots[h] = __fmaf_rn(qv.w, pv.w, dots[h]);
                }
            }
            float sc = 0.0f;
            for (u32 h = 0u; h < n_heads; h++) {
                sc += fmaxf(dots[h], 0.0f) * wscale;
            }
            scores[(u64)t * stride + b] = sc;
        }
    } else {
        for (u32 b = b0; b < nv; b += bstep) {
            float dots[16];
            #pragma unroll
            for (u32 h = 0u; h < 16u; h++) dots[h] = 0.0f;
            const float* kp = pooled + (u64)b * dim;
            for (u32 d = 0u; d < dim; d++) {
                float pv = kp[d];
                for (u32 h = 0u; h < n_heads; h++) {
                    const float* qp = idx_q + ((u64)t * n_heads + h) * dim;
                    dots[h] += qp[d] * pv;
                }
            }
            float sc = 0.0f;
            for (u32 h = 0u; h < n_heads; h++) {
                sc += fmaxf(dots[h], 0.0f) * wscale;
            }
            scores[(u64)t * stride + b] = sc;
        }
    }
}

// Deterministic top-`top` block selection per token by 8-bit radix select (ties keep lower block
// index). When nv <= top, every visible block is emitted. IDs are unordered.
extern "C" __global__ __launch_bounds__(256)
void idx_topk_f32(
    const float* __restrict__ scores,
    u32* __restrict__ ids,
    u32* __restrict__ cnt,
    const u32* __restrict__ pos_buf,
    u32 pos0,
    u32 kpool,
    u32 top,
    u32 stride
) {
    __shared__ u32 hist[256];
    __shared__ u32 scan_gt[256];
    __shared__ u32 scan_eq[256];
    __shared__ u32 s_key;
    __shared__ u32 s_ngt;
    __shared__ u32 s_need;
    __shared__ u32 s_prefix;
    u32 t = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 base = (pos_buf ? pos_buf[1] : pos0) + t;
    u32 nv = (base + 1u) / kpool;
    if (nv <= top) {
        for (u32 i = tid; i < nv; i += 256u) ids[(u64)t * top + i] = i;
        if (tid == 0u) cnt[t] = nv;
        return;
    }
    const float* sc = scores + (u64)t * stride;
    u32 need = top;
    u32 prefix = 0u;
    for (u32 pass = 0u; pass < 4u; pass++) {
        u32 shift = 24u - 8u * pass;
        hist[tid] = 0u;
        lds_barrier();
        for (u32 b = tid; b < nv; b += 256u) {
            u32 kb = __float_as_uint(sc[b]);
            if (pass == 0u || (kb >> (shift + 8u)) == prefix) atomicAdd(&hist[(kb >> shift) & 255u], 1u);
        }
        lds_barrier();
        if (tid == 0u) {
            u32 cum = 0u;
            u32 d = 255u;
            while (d > 0u && cum + hist[d] < need) {
                cum += hist[d];
                d--;
            }
            s_need = need - cum;
            s_prefix = (prefix << 8u) | d;
        }
        lds_barrier();
        need = s_need;
        prefix = s_prefix;
    }
    if (tid == 0u) s_key = prefix;
    lds_barrier();
    u32 key = s_key;
    u32 chunk = (nv + 255u) / 256u;
    u32 b0 = min(tid * chunk, nv);
    u32 b1 = min(b0 + chunk, nv);
    u32 ngt = 0u;
    u32 neq = 0u;
    for (u32 b = b0; b < b1; b++) {
        u32 kb = __float_as_uint(sc[b]);
        ngt += (kb > key) ? 1u : 0u;
        neq += (kb == key) ? 1u : 0u;
    }
    scan_gt[tid] = ngt;
    scan_eq[tid] = neq;
    lds_barrier();
    for (u32 off = 1u; off < 256u; off <<= 1u) {
        u32 a = (tid >= off) ? scan_gt[tid - off] : 0u;
        u32 e = (tid >= off) ? scan_eq[tid - off] : 0u;
        lds_barrier();
        scan_gt[tid] += a;
        scan_eq[tid] += e;
        lds_barrier();
    }
    u32 gt_before = scan_gt[tid] - ngt;
    u32 eq_before = scan_eq[tid] - neq;
    if (tid == 255u) s_ngt = scan_gt[255];
    lds_barrier();
    u32 total_gt = s_ngt;
    u32 quota = top - total_gt;
    u32 gslot = gt_before;
    u32 eslot = total_gt + eq_before;
    u32 eq_taken = eq_before;
    for (u32 b = b0; b < b1; b++) {
        u32 kb = __float_as_uint(sc[b]);
        if (kb > key) {
            ids[(u64)t * top + gslot] = b;
            gslot++;
        } else if (kb == key && eq_taken < quota) {
            ids[(u64)t * top + eslot] = b;
            eslot++;
            eq_taken++;
        }
    }
    if (tid == 0u) cnt[t] = top;
}

// Sparse variant of qwen4_attn_f32: attends to complete kpool-blocks listed in ids[t][..cnt[t]]
// plus the token's own incomplete tail block. Same math/summation order as the dense kernel.
// Q8 KV layout: 32-value blocks of 8 int8 data words + 1 f32 scale word (9 words).
__device__ __forceinline__ float moe_kv_q8_load_warp(const u32* __restrict__ kv, u64 row_base_words, u32 block, u32 lane) {
    u64 blk = row_base_words + (u64)block * 9u;
    u32 wreg = (lane < 9u) ? kv[blk + lane] : 0u;
    u32 w = __shfl(wreg, (int)(lane >> 2u));
    float scale = __uint_as_float(__shfl(wreg, 8));
    i32 q = (i32)(i8)((w >> (8u * (lane & 3u))) & 0xFFu);
    return (float)q * scale;
}

#define Q4_SPARSE_GQA_G 8u

extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_sparse_f32(
    const float* __restrict__ q,
    const float* __restrict__ kvk,
    const float* __restrict__ kvv,
    float* __restrict__ o,
    const u32* __restrict__ ids,
    const u32* __restrict__ cnt,
    const u32* __restrict__ pos_buf,
    u32 n_heads,
    u32 n_kv,
    u32 hd,
    u32 pos0,
    u32 n_tokens,
    u32 kpool,
    u32 top,
    float scale,
    u32 kv_q8
) {
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 gbase = blockIdx.z * Q4_SPARSE_GQA_G;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = (pos_buf ? pos_buf[1] : pos0) + t;
    u32 nb = cnt[t];
    u32 nsel = nb * kpool;
    u32 n_tail = (base + 1u) % kpool;
    u32 n_pos = nsel + n_tail;
    u32 group = n_heads / n_kv;
    u32 head_lo = kvh * group + gbase;
    u32 head_hi = min(head_lo + Q4_SPARSE_GQA_G, (kvh + 1u) * group);
    // Per-query-head scaled Q vectors. Inactive heads are zeroed and skipped.
    float qv[Q4_SPARSE_GQA_G][8];
    #pragma unroll
    for (u32 g = 0u; g < Q4_SPARSE_GQA_G; g++) {
        u32 h = head_lo + g;
        if (h < head_hi) {
            const float* qp = q + ((u64)t * n_heads + h) * hd;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                qv[g][j] = (d < hd) ? qp[d] * scale : 0.0f;
            }
        } else {
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) qv[g][j] = 0.0f;
        }
    }
    u32 per = (n_pos + 7u) / 8u;
    u32 lo = warp * per;
    u32 hi = min(n_pos, lo + per);
    // One independent online-softmax state per query head in this group.
    float m[Q4_SPARSE_GQA_G];
    float l[Q4_SPARSE_GQA_G];
    float acc[Q4_SPARSE_GQA_G][8];
    #pragma unroll
    for (u32 g = 0u; g < Q4_SPARSE_GQA_G; g++) {
        m[g] = -3.402823466e38f;
        l[g] = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) acc[g][j] = 0.0f;
    }
    for (u32 i = lo; i < hi; i++) {
        u32 p = (i < nsel)
            ? (ids[(u64)t * top + i / kpool] * kpool + (i % kpool))
            : (base + 1u - n_tail + (i - nsel));
        u64 qbase = (u64)p * (u64)(n_kv * hd / 32u) * 9u;
        u32 d0 = kvh * hd;
        const float* kp = kvk + ((u64)p * n_kv + kvh) * hd;
        const float* vp = kvv + ((u64)p * n_kv + kvh) * hd;
        // Load this KV row once, then apply it to every query head in the group.
        float kvals[8];
        float vvals[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (kv_q8 != 0u) {
                kvals[j] = (d < hd) ? moe_kv_q8_load_warp((const u32*)kvk, qbase, (d0 >> 5u) + j, lane) : 0.0f;
                vvals[j] = (d < hd) ? moe_kv_q8_load_warp((const u32*)kvv, qbase, (d0 >> 5u) + j, lane) : 0.0f;
            } else {
                kvals[j] = (d < hd) ? kp[d] : 0.0f;
                vvals[j] = (d < hd) ? vp[d] : 0.0f;
            }
        }
        #pragma unroll
        for (u32 g = 0u; g < Q4_SPARSE_GQA_G; g++) {
            u32 h = head_lo + g;
            if (h >= head_hi) continue;
            float part = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < hd) part = __fmaf_rn(qv[g][j], kvals[j], part);
            }
            float s = wave32_sum_f32(part);
            float m_new = fmaxf(m[g], s);
            float alpha = __expf(m[g] - m_new);
            float pe = __expf(s - m_new);
            l[g] = l[g] * alpha + pe;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < hd) acc[g][j] = __fmaf_rn(acc[g][j], alpha, pe * vvals[j]);
            }
            m[g] = m_new;
        }
    }
    // Reuse the same merge shared memory sequentially for each query head.
    #pragma unroll
    for (u32 g = 0u; g < Q4_SPARSE_GQA_G; g++) {
        u32 h = head_lo + g;
        if (h >= head_hi) continue;
        if (lane == 0u) {
            sm_m[warp] = m[g];
            sm_l[warp] = l[g];
        }
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < hd) sm_acc[warp][d] = acc[g][j];
        }
        lds_barrier();
        float gm = -3.402823466e38f;
        for (u32 w = 0u; w < 8u; w++) gm = fmaxf(gm, sm_m[w]);
        float wk[8];
        float L = 0.0f;
        for (u32 w = 0u; w < 8u; w++) {
            wk[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - gm) : 0.0f;
            L += sm_l[w] * wk[w];
        }
        float* op = o + ((u64)t * n_heads + h) * hd;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < hd) {
                float sum = 0.0f;
                for (u32 w = 0u; w < 8u; w++) sum = __fmaf_rn(sm_acc[w][d], wk[w], sum);
                op[d] = sum / L;
            }
        }
        lds_barrier();
    }
}

// Block-level Split-K of qwen4_attn_sparse_f32 with bitwise-identical arithmetic. The original
// kernel splits a token's n_pos positions over 8 warps of one workgroup and merges those 8 warp
// states in warp order 0..7. Here the 8 original warp slices become 8 workgroups (split =
// blockIdx.z & 7), and within a workgroup the 8 warps take the 8 query heads of the GQA group so
// each head keeps the exact same per-slice online-softmax sequence. The 8 split partials are
// written to `scratch` and merged by qwen4_attn_merge_f32 in the same 0..7 order, reproducing the
// single-block kernel bit for bit while giving 8x more workgroups.
extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_sparse_split_f32(
    const float* __restrict__ q,
    const float* __restrict__ kvk,
    const float* __restrict__ kvv,
    float* __restrict__ scratch,
    const u32* __restrict__ ids,
    const u32* __restrict__ cnt,
    const u32* __restrict__ pos_buf,
    u32 n_heads,
    u32 n_kv,
    u32 hd,
    u32 pos0,
    u32 n_tokens,
    u32 kpool,
    u32 top,
    float scale,
    u32 kv_q8,
    u32 token_off
) {
    __shared__ float sk[2][256];
    __shared__ float sv[2][256];
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 tg = t + token_off;
    u32 split = blockIdx.z & 7u;
    u32 gbase = (blockIdx.z >> 3u) * Q4_SPARSE_GQA_G;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = (pos_buf ? pos_buf[1] : pos0) + tg;
    u32 nb = cnt[tg];
    u32 nsel = nb * kpool;
    u32 n_tail = (base + 1u) % kpool;
    u32 n_pos = nsel + n_tail;
    u32 per = (n_pos + 7u) / 8u;
    u32 lo = split * per;
    u32 hi = min(n_pos, lo + per);
    u32 group = n_heads / n_kv;
    u32 head_lo = kvh * group + gbase;
    u32 head_hi = min(head_lo + Q4_SPARSE_GQA_G, (kvh + 1u) * group);
    u32 h = head_lo + warp;
    bool live = h < head_hi;
    float qv[8];
    if (live) {
        const float* qp = q + ((u64)tg * n_heads + h) * hd;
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
    // Warp w cooperatively decodes the w-th 32-value block of the current K/V row.
    u32 ld_d = warp * 32u + lane;
    bool ld_live = (warp < 8u) && (ld_d < hd);
    u64 row_words = (u64)(n_kv * hd / 32u);
    u32 buf = 0u;
    for (u32 i = lo; i < hi; i++) {
        u32 p = (i < nsel)
            ? (ids[(u64)tg * top + i / kpool] * kpool + (i % kpool))
            : (base + 1u - n_tail + (i - nsel));
        u64 qbase = (u64)p * row_words * 9u;
        const float* kp = kvk + ((u64)p * n_kv + kvh) * hd;
        const float* vp = kvv + ((u64)p * n_kv + kvh) * hd;
        if (ld_live) {
            if (kv_q8 != 0u) {
                sk[buf][ld_d] = moe_kv_q8_load_warp((const u32*)kvk, qbase, (d0 >> 5u) + warp, lane);
                sv[buf][ld_d] = moe_kv_q8_load_warp((const u32*)kvv, qbase, (d0 >> 5u) + warp, lane);
            } else {
                sk[buf][ld_d] = kp[ld_d];
                sv[buf][ld_d] = vp[ld_d];
            }
        }
        lds_barrier();
        float kvals[8];
        float vvals[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            kvals[j] = (d < hd) ? sk[buf][d] : 0.0f;
            vvals[j] = (d < hd) ? sv[buf][d] : 0.0f;
        }
        if (live) {
            float part = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < hd) part = __fmaf_rn(qv[j], kvals[j], part);
            }
            float s = wave32_sum_f32(part);
            float m_new = fmaxf(m, s);
            float alpha = __expf(m - m_new);
            float pe = __expf(s - m_new);
            l = l * alpha + pe;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 d = lane + 32u * j;
                if (d < hd) acc[j] = __fmaf_rn(acc[j], alpha, pe * vvals[j]);
            }
            m = m_new;
        }
        buf ^= 1u;
    }
    if (live) {
        u64 stride = (u64)hd + 2u;
        float* dst = scratch + (((u64)t * n_heads + h) * 8u + split) * stride;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 d = lane + 32u * j;
            if (d < hd) dst[d] = acc[j];
        }
        if (lane == 0u) {
            dst[hd] = m;
            dst[hd + 1u] = l;
        }
    }
}

// Register-GQA sparse split attention: 64-thread blocks (2 warps), each warp owns 4 query heads
// and walks the same per-split position slice as `qwen4_attn_sparse_split_f32`. K/V rows are
// decoded directly into registers with coalesced per-lane quad loads (no shared memory or
// barriers); writes the same unnormalized per-(head, split) partial layout for the merge kernel.
extern "C" __global__ __launch_bounds__(64)
void qwen4_attn_sparse_split_gqa4_f32(
    const float* __restrict__ q,
    const float* __restrict__ kvk,
    const float* __restrict__ kvv,
    float* __restrict__ scratch,
    const u32* __restrict__ ids,
    const u32* __restrict__ cnt,
    const u32* __restrict__ pos_buf,
    u32 n_heads,
    u32 n_kv,
    u32 hd,
    u32 pos0,
    u32 n_tokens,
    u32 kpool,
    u32 top,
    float scale,
    u32 kv_q8,
    u32 token_off
) {
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 tg = t + token_off;
    u32 split = blockIdx.z & 7u;
    u32 gbase = (blockIdx.z >> 3u) * 8u;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = (pos_buf ? pos_buf[1] : pos0) + tg;
    u32 nb = cnt[tg];
    u32 nsel = nb * kpool;
    u32 n_tail = (base + 1u) % kpool;
    u32 n_pos = nsel + n_tail;
    u32 per = (n_pos + 7u) / 8u;
    u32 lo = split * per;
    u32 hi = min(n_pos, lo + per);
    u32 group = n_heads / n_kv;
    u32 grp_hi = min(gbase + 8u, group);
    u32 head_lo = kvh * group + gbase + warp * 4u;
    u32 head_hi = min(head_lo + 4u, kvh * group + grp_hi);
    if (head_lo >= head_hi) return;
    // Lane l owns dims 4*l..4*l+3 and (128 + 4*l)..+3.
    float qv[4][2][4];
    #pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        u32 h = head_lo + g;
        bool live = h < head_hi;
        const float* qp = q + ((u64)tg * n_heads + h) * hd;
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
    for (u32 i = lo; i < hi; i++) {
        u32 p = (i < nsel)
            ? (ids[(u64)tg * top + i / kpool] * kpool + (i % kpool))
            : (base + 1u - n_tail + (i - nsel));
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
            u64 stride = (u64)hd + 2u;
            float* dst = scratch + (((u64)t * n_heads + h) * 8u + split) * stride;
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                u32 w = lane + j * 32u;
                #pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 d = 4u * w + k;
                    if (d < hd) dst[d] = acc[g][j][k];
                }
            }
            if (lane == 0u) {
                dst[hd] = m[g];
                dst[hd + 1u] = l[g];
            }
        }
    }
}

// 8-heads-per-warp variant of the register-GQA sparse split kernel: one 32-thread warp owns
// all 8 query heads of a KV group, so each K/V row is decoded once instead of once per warp.
// Writes the same unnormalized per-(head, split) partial layout for the merge kernel.
extern "C" __global__ __launch_bounds__(32)
void qwen4_attn_sparse_split_gqa8_f32(
    const float* __restrict__ q,
    const float* __restrict__ kvk,
    const float* __restrict__ kvv,
    float* __restrict__ scratch,
    const u32* __restrict__ ids,
    const u32* __restrict__ cnt,
    const u32* __restrict__ pos_buf,
    u32 n_heads,
    u32 n_kv,
    u32 hd,
    u32 pos0,
    u32 n_tokens,
    u32 kpool,
    u32 top,
    float scale,
    u32 kv_q8,
    u32 token_off
) {
    u32 kvh = blockIdx.x;
    u32 t = blockIdx.y;
    u32 tg = t + token_off;
    u32 split = blockIdx.z & 7u;
    u32 gbase = (blockIdx.z >> 3u) * 8u;
    u32 lane = threadIdx.x & 31u;
    u32 base = (pos_buf ? pos_buf[1] : pos0) + tg;
    u32 nb = cnt[tg];
    u32 nsel = nb * kpool;
    u32 n_tail = (base + 1u) % kpool;
    u32 n_pos = nsel + n_tail;
    u32 per = (n_pos + 7u) / 8u;
    u32 lo = split * per;
    u32 hi = min(n_pos, lo + per);
    u32 group = n_heads / n_kv;
    u32 grp_hi = min(gbase + 8u, group);
    u32 head_lo = kvh * group + gbase;
    u32 head_hi = kvh * group + grp_hi;
    if (head_lo >= head_hi) return;
    // Lane l owns dims 4*l..4*l+3 and (128 + 4*l)..+3.
    float qv[8][2][4];
    #pragma unroll
    for (u32 g = 0u; g < 8u; g++) {
        u32 h = head_lo + g;
        bool live = h < head_hi;
        const float* qp = q + ((u64)tg * n_heads + h) * hd;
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
    float acc[8][2][4];
    float m[8], l[8];
    #pragma unroll
    for (u32 g = 0u; g < 8u; g++) {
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
    for (u32 i = lo; i < hi; i++) {
        u32 p = (i < nsel)
            ? (ids[(u64)tg * top + i / kpool] * kpool + (i % kpool))
            : (base + 1u - n_tail + (i - nsel));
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
        for (u32 g = 0u; g < 8u; g++) {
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
    for (u32 g = 0u; g < 8u; g++) {
        u32 h = head_lo + g;
        if (h < head_hi) {
            u64 stride = (u64)hd + 2u;
            float* dst = scratch + (((u64)t * n_heads + h) * 8u + split) * stride;
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                u32 w = lane + j * 32u;
                #pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 d = 4u * w + k;
                    if (d < hd) dst[d] = acc[g][j][k];
                }
            }
            if (lane == 0u) {
                dst[hd] = m[g];
                dst[hd + 1u] = l[g];
            }
        }
    }
}
"#;

/// Query tokens per wave in the MLA prefill kernel; must equal `#define MLA_QPW` in the kernel source.
const MLA_QPW: u32 = 2;

/// Compiled MoE, Xing4.0 (MLA + Hyper-Connections), and Inkling2 (looped MoE) kernel bundle.
/// Key-range splits of the decode attention (fixed: the launch is captured into a graph).
pub const INK_ATTN_SPLITS: u32 = 32;
/// Floats of split-partial scratch the split-K decode attention needs per query head.
pub const INK_ATTN_PART_FLOATS_PER_HEAD: usize = INK_ATTN_SPLITS as usize * 130;

/// Chunks per missing expert in `moe_cache_fill` (`OCAK_HIP_CACHE_FILL_CHUNKS`, default 4,
/// clamped to 1..=256). Four chunks keep ~4 blocks per miss over the 40 CUs without extra waves.
fn cache_fill_chunks() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_HIP_CACHE_FILL_CHUNKS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|v| (1..=256).contains(v))
            .unwrap_or(4)
    })
}

/// Rows per workgroup (threadIdx.y extent) for `qmvid_q8_iq4_xs_b32`; `OCAK_HIP_QMVID_IQ4XS_ROWS`
/// overrides (1..=16, default 4: VGPR 46 allows ~20 warps/CU, reached with 4-warp blocks).
fn qmvid_iq4xs_rows() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_HIP_QMVID_IQ4XS_ROWS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|v| (1..=16).contains(v))
            .unwrap_or(4)
    })
}

/// True when the k=512 Q4_K indexed matvec uses 16-lane subwarps (`OCAK_HIP_QMVID_Q4K_SW=0`
/// restores the full-warp kernel).
fn qmvid_q4k_sw16_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_HIP_QMVID_Q4K_SW").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the double-buffered two-kblock grouped kernels are used (`OCAK_HIP_QMMG_X2=0`
/// falls back to the single-kblock ones).
fn qmmg_x2_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_HIP_QMMG_X2").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

/// True when the 64-column-tile Q4_K grouped kernel may be used for large batches (`OCAK_HIP_QMMG_Q4K_W64=0` restores
/// the 32-column `qmmg_q4_k_x2`).
fn qmmg_q4k_w64_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_HIP_QMMG_Q4K_W64").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")))
}

pub struct HipMoeOps {
    _module: Arc<HipModule>,
    moe_topk_f32: HipFunction,
    moe_topk_softmax_f32: HipFunction,
    moe_topk_swiglu_q8_f32: HipFunction,
    geglu_split_f32: HipFunction,
    moe_group_u32: HipFunction,
    moe_cache_resolve: HipFunction,
    moe_cache_fill: HipFunction,
    add_scaled_f32: HipFunction,
    hc_scaled_add_combine_f32: HipFunction,
    add_scaled_id_f32: HipFunction,
    add_scaled_exp_id_f32: HipFunction,
    rms_norm_strided_f32: HipFunction,
    hc_combine_norm_q8_f32: HipFunction,
    hc_ffn_combine_norm_q8_f32: HipFunction,
    rms_norm_strided_q8_f32: HipFunction,
    rms_norm_hc_batch_q8_f32: HipFunction,
    hc_combine_norm_batch_q8_f32: HipFunction,
    hc_ffn_combine_norm_batch_q8_f32: HipFunction,
    hc_reduce_q8_f32: HipFunction,
    hc_reduce_batch_q8_f32: HipFunction,
    hc_lo_batch_q8_f32: HipFunction,
    qmv1_q8_0_sw8: HipFunction,
    qmv1_q8_0_sw16: HipFunction,
    qmv1_q6_k_sw8: HipFunction,
    qmv1_q6_k_sw16: HipFunction,
    qwen4_ffn_prep_f32: HipFunction,
    qwen4_sh_down_dotsig_f32: HipFunction,
    idx_store_raw_f32: HipFunction,
    idx_pool_f32: HipFunction,
    idx_pool_posrows_f32: HipFunction,
    idx_score_f32: HipFunction,
    idx_topk_f32: HipFunction,
    qwen4_attn_sparse_f32: HipFunction,
    qwen4_attn_sparse_split_f32: HipFunction,
    qwen4_attn_sparse_split_gqa4_f32: HipFunction,
    qwen4_attn_sparse_split_gqa8_f32: HipFunction,
    rms_norm_long_f32: HipFunction,
    qmv_id_any: HipFunction,
    qmv_id_nvfp4: HipFunction,
    qmv_id_iq3_xxs: HipFunction,
    qmv_id_iq3_s: HipFunction,
    qmv_id_q4_k: HipFunction,
    qmv_id_q6_k: HipFunction,
    qmv_id_q8_0: HipFunction,
    qmv_id_iq4_nl: HipFunction,
    qmv_id_iq4_xs: HipFunction,
    qmv_f16_wg: HipFunction,
    qmv_f32_wg: HipFunction,
    qmm_grouped_any: HipFunction,
    qmmg_nvfp4: HipFunction,
    qmmg_nvfp4_x2: HipFunction,
    qmmg_iq3_xxs: HipFunction,
    qmmg_iq3_s: HipFunction,
    qmmg_iq4_xs: HipFunction,
    qmmg_iq4_xs_x2: HipFunction,
    qmmg_iq3_s_x2: HipFunction,
    qmmg_iq3_xxs_x2: HipFunction,
    qmmg_iq2_xxs_x2: HipFunction,
    qmmg_iq2_s_x2: HipFunction,
    qmmg_iq2_xxs: HipFunction,
    qmmg_iq2_xs: HipFunction,
    qmmg_iq2_s: HipFunction,
    qmmg_iq1_m: HipFunction,
    qmmg_q8_0: HipFunction,
    qmmg_mxfp4: HipFunction,
    qmmg_q2_0: HipFunction,
    qmmg_q6_k: HipFunction,
    qmmg_q4_k: HipFunction,
    qmmg_q4_k_x2: HipFunction,
    qmmg_q4_k_w64: HipFunction,
    qmmg_q5_k: HipFunction,
    qmvid_q8_nvfp4: HipFunction,
    qmvid_q8_nvfp4_b32: HipFunction,
    qmvid_q8_q8_0_b32: HipFunction,
    qmvid_q8_mxfp4_b32: HipFunction,
    add_bias_id_f32: HipFunction,
    qmvid_q8_iq3_xxs: HipFunction,
    qmvid_q8_iq2_xxs: HipFunction,
    qmvid_q8_iq2_xs: HipFunction,
    qmvid_q8_iq2_s: HipFunction,
    qmvid_q8_iq1_m: HipFunction,
    qmvid_q8_iq3_xxs_b32: HipFunction,
    qmvid_q8_iq3_s_b32: HipFunction,
    qmvid_q8_iq3_s: HipFunction,
    qmvid_q8_iq4_xs: HipFunction,
    qmvid_q8_iq4_xs_b32: HipFunction,
    qmvid_q8_q8_0: HipFunction,
    qmvid_q8_mxfp4: HipFunction,
    qmvid_q8_q2_0: HipFunction,
    qmvid_q8_q6_k: HipFunction,
    qmvid_q8_q6_k_b32: HipFunction,
    qmvid_q8_q4_k: HipFunction,
    qmvid_q8_q4_k_b32: HipFunction,
    qmvid_q8_q4_k_sw16: HipFunction,
    qmvid_q8_q5_k: HipFunction,
    qmvid_q8_q5_k_b32: HipFunction,
    hc_sinkhorn_f32: HipFunction,
    hc_mix_f32: HipFunction,
    rope_yarn_mla_f32: HipFunction,
    mla_attn_f16: HipFunction,
    mla_attn_prefill2_f16: HipFunction,
    mla_attn_merge_f32: HipFunction,
    situ_f32: HipFunction,
    situ_id_f32: HipFunction,
    inkling_ctrl_f32: HipFunction,
    inkling_ctrl_batch_f32: HipFunction,
    inkling_mix_f32: HipFunction,
    inkling_conv_f32: HipFunction,
    inkling_kv_store_f16: HipFunction,
    inkling_attn_f16: HipFunction,
    inkling_attn_batch_f16: HipFunction,
    inkling_kv_store1_f16: HipFunction,
    inkling_attn_split_f16: HipFunction,
    inkling_attn_merge_f16: HipFunction,
    inkling_attn_batch2_f16: HipFunction,
}

impl HipMoeOps {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        let src = crate::prelude::with_prelude(MOE_OPS_SRC, true);
        let module = Arc::new(ctx.compile_module(&src, "ocak_hip_moe_ops.hip", &["-DOCAK_SDOT4_ZERO_BUILTIN"])?);
        Ok(Self {
            moe_topk_f32: module.function("moe_topk_f32")?,
            moe_topk_softmax_f32: module.function("moe_topk_softmax_f32")?,
            moe_topk_swiglu_q8_f32: module.function("moe_topk_swiglu_q8_f32")?,
            geglu_split_f32: module.function("geglu_split_f32")?,
            moe_group_u32: module.function("moe_group_u32")?,
            moe_cache_resolve: module.function("moe_cache_resolve")?,
            moe_cache_fill: module.function("moe_cache_fill")?,
            add_scaled_f32: module.function("add_scaled_f32")?,
            hc_scaled_add_combine_f32: module.function("hc_scaled_add_combine_f32")?,
            add_scaled_id_f32: module.function("add_scaled_id_f32")?,
            add_scaled_exp_id_f32: module.function("add_scaled_exp_id_f32")?,
            rms_norm_strided_f32: module.function("rms_norm_strided_f32")?,
            hc_combine_norm_q8_f32: module.function("hc_combine_norm_q8_f32")?,
            hc_ffn_combine_norm_q8_f32: module.function("hc_ffn_combine_norm_q8_f32")?,
            rms_norm_strided_q8_f32: module.function("rms_norm_strided_q8_f32")?,
            rms_norm_hc_batch_q8_f32: module.function("rms_norm_hc_batch_q8_f32")?,
            hc_combine_norm_batch_q8_f32: module.function("hc_combine_norm_batch_q8_f32")?,
            hc_ffn_combine_norm_batch_q8_f32: module.function("hc_ffn_combine_norm_batch_q8_f32")?,
            hc_reduce_q8_f32: module.function("hc_reduce_q8_f32")?,
            hc_reduce_batch_q8_f32: module.function("hc_reduce_batch_q8_f32")?,
            hc_lo_batch_q8_f32: module.function("hc_lo_batch_q8_f32")?,
            qmv1_q8_0_sw8: module.function("qmv1_q8_0_sw8")?,
            qmv1_q8_0_sw16: module.function("qmv1_q8_0_sw16")?,
            qmv1_q6_k_sw8: module.function("qmv1_q6_k_sw8")?,
            qmv1_q6_k_sw16: module.function("qmv1_q6_k_sw16")?,
            qwen4_ffn_prep_f32: module.function("qwen4_ffn_prep_f32")?,
            qwen4_sh_down_dotsig_f32: module.function("qwen4_sh_down_dotsig_f32")?,
            idx_store_raw_f32: module.function("idx_store_raw_f32")?,
            idx_pool_f32: module.function("idx_pool_f32")?,
            idx_pool_posrows_f32: module.function("idx_pool_posrows_f32")?,
            idx_score_f32: module.function("idx_score_f32")?,
            idx_topk_f32: module.function("idx_topk_f32")?,
            qwen4_attn_sparse_f32: module.function("qwen4_attn_sparse_f32")?,
            qwen4_attn_sparse_split_f32: module.function("qwen4_attn_sparse_split_f32")?,
            qwen4_attn_sparse_split_gqa4_f32: module.function("qwen4_attn_sparse_split_gqa4_f32")?,
            qwen4_attn_sparse_split_gqa8_f32: module.function("qwen4_attn_sparse_split_gqa8_f32")?,
            rms_norm_long_f32: module.function("rms_norm_long_f32")?,
            qmv_id_any: module.function("qmv_id_any")?,
            qmv_id_nvfp4: module.function("qmv_id_nvfp4")?,
            qmv_id_iq3_xxs: module.function("qmv_id_iq3_xxs")?,
            qmv_id_iq3_s: module.function("qmv_id_iq3_s")?,
            qmv_id_q4_k: module.function("qmv_id_q4_k")?,
            qmv_id_q6_k: module.function("qmv_id_q6_k")?,
            qmv_id_q8_0: module.function("qmv_id_q8_0")?,
            qmv_id_iq4_nl: module.function("qmv_id_iq4_nl")?,
            qmv_id_iq4_xs: module.function("qmv_id_iq4_xs")?,
            qmv_f16_wg: module.function("qmv_f16_wg")?,
            qmv_f32_wg: module.function("qmv_f32_wg")?,
            qmm_grouped_any: module.function("qmm_grouped_any")?,
            qmmg_nvfp4: module.function("qmmg_nvfp4")?,
            qmmg_nvfp4_x2: module.function("qmmg_nvfp4_x2")?,
            qmmg_iq3_xxs: module.function("qmmg_iq3_xxs")?,
            qmmg_iq3_s: module.function("qmmg_iq3_s")?,
            qmmg_iq4_xs: module.function("qmmg_iq4_xs")?,
            qmmg_iq4_xs_x2: module.function("qmmg_iq4_xs_x2")?,
            qmmg_iq3_s_x2: module.function("qmmg_iq3_s_x2")?,
            qmmg_iq3_xxs_x2: module.function("qmmg_iq3_xxs_x2")?,
            qmmg_iq2_xxs_x2: module.function("qmmg_iq2_xxs_x2")?,
            qmmg_iq2_s_x2: module.function("qmmg_iq2_s_x2")?,
            qmmg_iq2_xxs: module.function("qmmg_iq2_xxs")?,
            qmmg_iq2_xs: module.function("qmmg_iq2_xs")?,
            qmmg_iq2_s: module.function("qmmg_iq2_s")?,
            qmmg_iq1_m: module.function("qmmg_iq1_m")?,
            qmmg_q8_0: module.function("qmmg_q8_0")?,
            qmmg_mxfp4: module.function("qmmg_mxfp4")?,
            qmmg_q2_0: module.function("qmmg_q2_0")?,
            qmmg_q6_k: module.function("qmmg_q6_k")?,
            qmmg_q4_k: module.function("qmmg_q4_k")?,
            qmmg_q4_k_x2: module.function("qmmg_q4_k_x2")?,
            qmmg_q4_k_w64: module.function("qmmg_q4_k_w64")?,
            qmmg_q5_k: module.function("qmmg_q5_k")?,
            qmvid_q8_nvfp4: module.function("qmvid_q8_nvfp4")?,
            qmvid_q8_nvfp4_b32: module.function("qmvid_q8_nvfp4_b32")?,
            qmvid_q8_q8_0_b32: module.function("qmvid_q8_q8_0_b32")?,
            qmvid_q8_mxfp4_b32: module.function("qmvid_q8_mxfp4_b32")?,
            add_bias_id_f32: module.function("add_bias_id_f32")?,
            qmvid_q8_iq3_xxs: module.function("qmvid_q8_iq3_xxs")?,
            qmvid_q8_iq2_xxs: module.function("qmvid_q8_iq2_xxs")?,
            qmvid_q8_iq2_xs: module.function("qmvid_q8_iq2_xs")?,
            qmvid_q8_iq2_s: module.function("qmvid_q8_iq2_s")?,
            qmvid_q8_iq1_m: module.function("qmvid_q8_iq1_m")?,
            qmvid_q8_iq3_xxs_b32: module.function("qmvid_q8_iq3_xxs_b32")?,
            qmvid_q8_iq3_s_b32: module.function("qmvid_q8_iq3_s_b32")?,
            qmvid_q8_iq3_s: module.function("qmvid_q8_iq3_s")?,
            qmvid_q8_iq4_xs: module.function("qmvid_q8_iq4_xs")?,
            qmvid_q8_iq4_xs_b32: module.function("qmvid_q8_iq4_xs_b32")?,
            qmvid_q8_q8_0: module.function("qmvid_q8_q8_0")?,
            qmvid_q8_mxfp4: module.function("qmvid_q8_mxfp4")?,
            qmvid_q8_q2_0: module.function("qmvid_q8_q2_0")?,
            qmvid_q8_q6_k: module.function("qmvid_q8_q6_k")?,
            qmvid_q8_q6_k_b32: module.function("qmvid_q8_q6_k_b32")?,
            qmvid_q8_q4_k: module.function("qmvid_q8_q4_k")?,
            qmvid_q8_q4_k_b32: module.function("qmvid_q8_q4_k_b32")?,
            qmvid_q8_q4_k_sw16: module.function("qmvid_q8_q4_k_sw16")?,
            qmvid_q8_q5_k: module.function("qmvid_q8_q5_k")?,
            qmvid_q8_q5_k_b32: module.function("qmvid_q8_q5_k_b32")?,
            hc_sinkhorn_f32: module.function("hc_sinkhorn_f32")?,
            hc_mix_f32: module.function("hc_mix_f32")?,
            rope_yarn_mla_f32: module.function("rope_yarn_mla_f32")?,
            mla_attn_f16: module.function("mla_attn_f16")?,
            mla_attn_prefill2_f16: module.function("mla_attn_prefill2_f16")?,
            mla_attn_merge_f32: module.function("mla_attn_merge_f32")?,
            situ_f32: module.function("situ_f32")?,
            situ_id_f32: module.function("situ_id_f32")?,
            inkling_ctrl_f32: module.function("inkling_ctrl_f32")?,
            inkling_ctrl_batch_f32: module.function("inkling_ctrl_batch_f32")?,
            inkling_mix_f32: module.function("inkling_mix_f32")?,
            inkling_conv_f32: module.function("inkling_conv_f32")?,
            inkling_kv_store_f16: module.function("inkling_kv_store_f16")?,
            inkling_attn_f16: module.function("inkling_attn_f16")?,
            inkling_attn_batch_f16: module.function("inkling_attn_batch_f16")?,
            inkling_kv_store1_f16: module.function("inkling_kv_store1_f16")?,
            inkling_attn_split_f16: module.function("inkling_attn_split_f16")?,
            inkling_attn_merge_f16: module.function("inkling_attn_merge_f16")?,
            inkling_attn_batch2_f16: module.function("inkling_attn_batch2_f16")?,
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
            return Err(HipError::InvalidArg(format!(
                "moe_topk invalid n_exp={n_exp}, n_used={n_used} (max 256)"
            )));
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

    pub fn moe_topk_softmax(
        &self,
        stream: &HipStream,
        logits: &HipBuffer,
        ids: &HipBuffer,
        weights: &HipBuffer,
        n_exp: u32,
        n_used: u32,
        scale: f32,
        escale: Option<&HipBuffer>,
        batch: u32,
    ) -> Result<(), HipError> {
        if n_exp == 0 || n_exp > 256 || n_used > n_exp {
            return Err(HipError::InvalidArg(format!(
                "moe_topk_softmax invalid n_exp={n_exp}, n_used={n_used} (max 256)"
            )));
        }
        let mut lp = logits.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut wp = weights.as_device_ptr();
        let mut ne = n_exp;
        let mut nu = n_used;
        let mut sc = scale;
        let mut ep = escale.map_or(logits.as_device_ptr(), HipBuffer::as_device_ptr);
        let mut he = escale.is_some() as u32;
        let mut params: [*mut c_void; 8] = [
            &mut lp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut he as *mut _ as *mut c_void,
        ];
        unsafe { self.moe_topk_softmax_f32.launch(stream, (1, batch, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Gated GELU over fused `[rows, 2 * ff]` gate|up rows into `[rows, ff]`.
    pub fn geglu_split(&self, stream: &HipStream, gu: &HipBuffer, out: &HipBuffer, rows: u32, ff: u32) -> Result<(), HipError> {
        let total = rows.saturating_mul(ff);
        if total == 0 {
            return Ok(());
        }
        let mut gp = gu.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut r = rows;
        let mut f = ff;
        let mut params: [*mut c_void; 4] = [
            &mut gp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut f as *mut _ as *mut c_void,
        ];
        unsafe {
            self.geglu_split_f32
                .launch(stream, (total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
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
        if cap == 0 {
            return Err(HipError::InvalidArg("moe_group cap must be > 0".into()));
        }
        let need_elems = (n_groups as usize)
            .checked_mul(cap as usize)
            .and_then(|v| v.checked_add(n_groups as usize))
            .ok_or_else(|| HipError::InvalidArg("moe_group list size overflow".into()))?;
        let need_bytes = need_elems
            .checked_mul(4)
            .ok_or_else(|| HipError::InvalidArg("moe_group list byte size overflow".into()))?;
        if list.size() < need_bytes {
            return Err(HipError::InvalidArg(format!(
                "moe_group list buffer {} bytes < required {need_bytes} bytes (n_groups={n_groups}, cap={cap})",
                list.size()
            )));
        }
        if ids.size() < (n_entries as usize).saturating_mul(4) {
            return Err(HipError::InvalidArg(format!(
                "moe_group ids buffer {} bytes < required {} bytes",
                ids.size(),
                (n_entries as usize).saturating_mul(4)
            )));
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

    /// Maps the routed `ids` (`n_used` of them) to slots of an expert cache; see `moe_cache_resolve` in the kernel
    /// source for the `state` layout (`1 + n_expert + 2 * n_slots + 2` u32s). `misses` needs `1 + 2 * n_used` u32s.
    pub fn moe_cache_resolve(
        &self,
        stream: &HipStream,
        ids: &HipBuffer,
        state: &HipBuffer,
        slot_ids: &HipBuffer,
        misses: &HipBuffer,
        n_used: u32,
        n_expert: u32,
        n_slots: u32,
    ) -> Result<(), HipError> {
        if n_used > 128 || n_slots < n_used || n_slots > 128 {
            return Err(HipError::InvalidArg(format!("moe_cache_resolve n_used={n_used} n_slots={n_slots}")));
        }
        let (mut ip, mut sp, mut op, mut mp) = (
            ids.as_device_ptr(),
            state.as_device_ptr(),
            slot_ids.as_device_ptr(),
            misses.as_device_ptr(),
        );
        let (mut nu, mut ne, mut ns) = (n_used, n_expert, n_slots);
        let mut params: [*mut c_void; 7] = [
            &mut ip as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        unsafe { self.moe_cache_resolve.launch(stream, (1, 1, 1), (128, 1, 1), 0, &mut params) }
    }

    /// Copies the experts listed in `misses` from the full tensors (`src_*`, stacked by expert, host-resident) into
    /// the cache buffers (`dst_*`, stacked by slot). `*_vec4` are per-expert sizes in 16-byte units (`b_vec4` may be 0).
    pub fn moe_cache_fill(
        &self,
        stream: &HipStream,
        misses: &HipBuffer,
        src_a: &HipBuffer,
        dst_a: &HipBuffer,
        src_b: &HipBuffer,
        dst_b: &HipBuffer,
        a_vec4: u32,
        b_vec4: u32,
        n_used: u32,
    ) -> Result<(), HipError> {
        let chunks = cache_fill_chunks();
        let (mut mp, mut sa, mut da, mut sb, mut db) = (
            misses.as_device_ptr(),
            src_a.as_device_ptr(),
            dst_a.as_device_ptr(),
            src_b.as_device_ptr(),
            dst_b.as_device_ptr(),
        );
        let (mut av, mut bv, mut nc) = (a_vec4, b_vec4, chunks);
        let mut params: [*mut c_void; 8] = [
            &mut mp as *mut _ as *mut c_void,
            &mut sa as *mut _ as *mut c_void,
            &mut da as *mut _ as *mut c_void,
            &mut sb as *mut _ as *mut c_void,
            &mut db as *mut _ as *mut c_void,
            &mut av as *mut _ as *mut c_void,
            &mut bv as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        unsafe { self.moe_cache_fill.launch(stream, (n_used, chunks, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Single-token MoE top-k softmax + shared-expert SwiGLU+Q8 fused into one launch. Bit-identical
    /// to `moe_topk_softmax_f32` (batch 1, no escale) followed by `swiglu_q8_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_swiglu_q8(
        &self,
        stream: &HipStream,
        logits: &HipBuffer,
        ids: &HipBuffer,
        weights: &HipBuffer,
        n_exp: u32,
        n_used: u32,
        scale: f32,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
    ) -> Result<(), HipError> {
        if n_exp == 0 || n_exp > 256 || n_used > n_exp {
            return Err(HipError::InvalidArg(format!(
                "moe_topk_swiglu_q8 invalid n_exp={n_exp}, n_used={n_used} (max 256)"
            )));
        }
        let mut lp = logits.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut wp = weights.as_device_ptr();
        let mut ne = n_exp;
        let mut nu = n_used;
        let mut sc = scale;
        let mut gp = gate.as_device_ptr();
        let mut upp = up.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nm = n;
        let mut params: [*mut c_void; 12] = [
            &mut lp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut upp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
        ];
        let blocks = ((n + 31) >> 5).div_ceil(8).max(1);
        unsafe {
            self.moe_topk_swiglu_q8_f32
                .launch(stream, (blocks, 1, 1), (256, 1, 1), 0, &mut params)
        }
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
        unsafe {
            self.add_scaled_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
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
        unsafe {
            self.add_scaled_id_f32
                .launch(stream, (n.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// `add_scaled_id_f32` (count=1, overwrite=false) + `hc_combine_f32` fused: `val = fma(sg[0], shared, routed)`
    /// then `res[s*n+d] += 2*sigmoid(inject[s])*val[d]`. Grid `(n.div_ceil(256),1,1)`, block `(256,1,1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_scaled_add_combine(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        routed: &HipBuffer,
        shared: &HipBuffer,
        sg: &HipBuffer,
        inject: &HipBuffer,
        n: u32,
        hc: u32,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Err(HipError::InvalidArg("hc_scaled_add_combine: n must be >0".into()));
        }
        if hc == 0 {
            return Err(HipError::InvalidArg("hc_scaled_add_combine: hc must be >0".into()));
        }
        let mut rp = res.as_device_ptr();
        let mut rp2 = routed.as_device_ptr();
        let mut sh = shared.as_device_ptr();
        let mut sp = sg.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut nm = n;
        let mut hcw = hc;
        let mut params: [*mut c_void; 7] = [
            &mut rp as *mut _ as *mut c_void,
            &mut rp2 as *mut _ as *mut c_void,
            &mut sh as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut hcw as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hc_scaled_add_combine_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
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
        unsafe {
            self.add_scaled_exp_id_f32
                .launch(stream, (n.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Row-wise RMSNorm for long rows (n >= 8192, e.g. Xing's 4 x n_embd hyper-connection streams); bit-identical to
    /// `HipKernels::rms_norm` with more loads in flight.
    pub fn rms_norm_long(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut n = n;
        let mut eps = eps;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.rms_norm_long_f32.launch(stream, (rows, 1, 1), (256, 1, 1), 0, &mut params) }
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

    /// `rms_norm_strided` that also writes the Q8 form of the output (bit-identical to a following
    /// `quant_q8`), one launch instead of two. `w` is indexed with `w_stride` per row.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_strided_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        x_off: u32,
        x_stride: u32,
        w: &HipBuffer,
        w_stride: u32,
        y: &HipBuffer,
        y_off: u32,
        y_stride: u32,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut xo = x_off;
        let mut xs = x_stride;
        let mut ws = w_stride;
        let mut yo = y_off;
        let mut ys = y_stride;
        let mut nm = n;
        let mut ep = eps;
        let mut params: [*mut c_void; 12] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut ys as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rms_norm_strided_q8_f32
                .launch(stream, (rows, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }
    pub fn rms_norm_hc_batch_q8(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n_embd: u32,
        hc: u32,
        batch: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        if hc == 0 || batch == 0 {
            return Ok(());
        }
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut ne = n_embd;
        let mut h = hc;
        let mut b = batch;
        let mut ep = eps;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rms_norm_hc_batch_q8_f32
                .launch(stream, (batch * hc, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Batched `hc_combine_batch` + `rms_norm_hc_batch_q8`: update `res[t][s*n+d]` with the combined
    /// sublayer output `y[t]` and write the per-stream RMSNorm + Q8 into `out`/`xq`/`xsc` in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm_batch_q8(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        y: &HipBuffer,
        inject: &HipBuffer,
        w: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
        batch: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        if hc == 0 || batch == 0 {
            return Ok(());
        }
        let mut rp = res.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut b = batch;
        let mut ep = eps;
        let mut params: [*mut c_void; 11] = [
            &mut rp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hc_combine_norm_batch_q8_f32
                .launch(stream, (batch * hc, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Batched FFN epilogue + next HC mix's `rms_norm_hc_batch_q8`: update `res[t][s*n+d]` with the
    /// routed/shared FFN output and write the per-stream RMSNorm + Q8 into `out`/`xq`/`xsc`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_ffn_combine_norm_batch_q8(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        routed: &HipBuffer,
        shared: &HipBuffer,
        sg: &HipBuffer,
        inject: &HipBuffer,
        w: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
        batch: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        if hc == 0 || batch == 0 {
            return Ok(());
        }
        let mut rp = res.as_device_ptr();
        let mut ap = routed.as_device_ptr();
        let mut bp = shared.as_device_ptr();
        let mut gp = sg.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut b = batch;
        let mut ep = eps;
        let mut params: [*mut c_void; 13] = [
            &mut rp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hc_ffn_combine_norm_batch_q8_f32
                .launch(stream, (batch * hc, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// `hc_combine_f32` + `rms_norm_strided_q8_f32` fused: `res[s*n+d] += 2*sigmoid(inject[s])*y[d]`
    /// then RMSNorm(res) * norm_w with the Q8 form written in one launch (bit-identical to the two
    /// separate kernels). Grid `(hc,1,1)`, block `(256,1,1)`; `n` must be a multiple of 32.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm_q8(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        y: &HipBuffer,
        inject: &HipBuffer,
        norm_w: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        if n == 0 || !n.is_multiple_of(32) {
            return Err(HipError::InvalidArg(format!("hc_combine_norm_q8: n={n} must be >0 and %32==0")));
        }
        if hc == 0 {
            return Err(HipError::InvalidArg("hc_combine_norm_q8: hc must be >0".into()));
        }
        let mut rp = res.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut jp = inject.as_device_ptr();
        let mut wp = norm_w.as_device_ptr();
        let mut yp2 = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nm = n;
        let mut hcw = hc;
        let mut ep = eps;
        let mut params: [*mut c_void; 10] = [
            &mut rp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut yp2 as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut hcw as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.hc_combine_norm_q8_f32.launch(stream, (hc, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// `hc_scaled_add_combine_f32` + `rms_norm_strided_q8_f32` fused: routed/shared/scalar-gate epilogue
    /// into `res`, then per-stream RMSNorm + Q8 into `out`/`xq`/`xsc`. Bit-identical to the two kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_ffn_combine_norm_q8(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        routed: &HipBuffer,
        shared: &HipBuffer,
        sg: &HipBuffer,
        inject: &HipBuffer,
        norm_w: &HipBuffer,
        out: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        if n == 0 || hc == 0 {
            return Err(HipError::InvalidArg("hc_ffn_combine_norm_q8: n and hc must be >0".into()));
        }
        let mut rp = res.as_device_ptr();
        let mut rtp = routed.as_device_ptr();
        let mut shp = shared.as_device_ptr();
        let mut sgp = sg.as_device_ptr();
        let mut ijp = inject.as_device_ptr();
        let mut nwp = norm_w.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nm = n;
        let mut hcw = hc;
        let mut ep = eps;
        let mut params: [*mut c_void; 12] = [
            &mut rp as *mut _ as *mut c_void,
            &mut rtp as *mut _ as *mut c_void,
            &mut shp as *mut _ as *mut c_void,
            &mut sgp as *mut _ as *mut c_void,
            &mut ijp as *mut _ as *mut c_void,
            &mut nwp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut hcw as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hc_ffn_combine_norm_q8_f32
                .launch(stream, (hc, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Hyper-connection reduce that also writes the Q8 form of `mixed` (bit-identical to `hc_reduce_f32`
    /// followed by `quant_q8`), so sublayer matmuls can consume it without a separate quantization launch.
    pub fn hc_reduce_q8(
        &self,
        stream: &HipStream,
        xn: &HipBuffer,
        gate: &HipBuffer,
        mixed: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
    ) -> Result<(), HipError> {
        let mut xp = xn.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut mp = mixed.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        let grid_x = (n / 32).div_ceil(32);
        unsafe { self.hc_reduce_q8_f32.launch(stream, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Batched hyper-connection reduce that also writes the contiguous Q8 form of `mixed` (bit-identical
    /// to `hc_reduce_batch_f32` followed by `quant_q8`).
    pub fn hc_reduce_batch_q8(
        &self,
        stream: &HipStream,
        xn: &HipBuffer,
        gate: &HipBuffer,
        mixed: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        n: u32,
        hc: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if n == 0 || !n.is_multiple_of(32) || hc == 0 || batch == 0 {
            return Err(HipError::InvalidArg(format!(
                "hc_reduce_batch_q8 invalid geometry n={n} hc={hc} batch={batch}"
            )));
        }
        let mut xp = xn.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut mp = mixed.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut nn = n;
        let mut h = hc;
        let mut b = batch;
        let mut params: [*mut c_void; 8] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let grid_x = (n >> 2).div_ceil(256);
        unsafe {
            self.hc_reduce_batch_q8_f32
                .launch(stream, (grid_x, batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Batched hyper-connection low-rank epilogue that also writes the Q8 form of the silu head
    /// (bit-identical to `hc_lo` followed by `quant_q8`). Requires head % 32 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_lo_batch_q8(
        &self,
        stream: &HipStream,
        li: &HipBuffer,
        inp: &HipBuffer,
        inj: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        rows: u32,
        hc: u32,
        inject: bool,
        batch: u32,
    ) -> Result<(), HipError> {
        let head = rows.saturating_sub(if inject { hc } else { 0 });
        if hc == 0 || batch == 0 || !head.is_multiple_of(32) {
            return Err(HipError::InvalidArg(format!(
                "hc_lo_batch_q8 invalid geometry rows={rows} hc={hc} inject={inject} batch={batch}"
            )));
        }
        let mut lp = li.as_device_ptr();
        let mut ip = inp.as_device_ptr();
        let mut jp = inj.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut rw = rows;
        let mut h = hc;
        let mut ij = inject as u32;
        let mut b = batch;
        let mut params: [*mut c_void; 9] = [
            &mut lp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut jp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut rw as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut ij as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        let grid_x = rows.div_ceil(256);
        unsafe {
            self.hc_lo_batch_q8_f32
                .launch(stream, (grid_x, batch, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Graph-safe raw indexer key store: `raw[pos_buf[1] * dim ..] = src[..dim]`.
    pub fn idx_store_raw(
        &self,
        stream: &HipStream,
        raw: &HipBuffer,
        src: &HipBuffer,
        pos_buf: &HipBuffer,
        dim: u32,
    ) -> Result<(), HipError> {
        self.idx_store_raw_rows(stream, raw, src, pos_buf, dim, 1)
    }

    /// Graph-safe raw indexer key store for `rows` consecutive positions:
    /// `raw[(pos_buf[1] + t) * dim ..] = src[t * dim ..]`.
    pub fn idx_store_raw_rows(
        &self,
        stream: &HipStream,
        raw: &HipBuffer,
        src: &HipBuffer,
        pos_buf: &HipBuffer,
        dim: u32,
        rows: u32,
    ) -> Result<(), HipError> {
        if dim == 0 || rows == 0 {
            return Ok(());
        }
        let mut rp = raw.as_device_ptr();
        let mut sp = src.as_device_ptr();
        let mut pb = pos_buf.as_device_ptr();
        let mut dm = dim;
        let mut params: [*mut c_void; 4] = [
            &mut rp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
        ];
        unsafe {
            self.idx_store_raw_f32
                .launch(stream, (dim.div_ceil(256), rows, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Pool `n_blocks` blocks of `kpool` raw indexer keys into normalized/roped pooled keys, or (when
    /// `pos_buf` is Some) pool just the block completed at `pos_buf[1]` for graph replay.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_pool(
        &self,
        stream: &HipStream,
        raw: &HipBuffer,
        w: &HipBuffer,
        pooled: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        b_lo: u32,
        n_blocks: u32,
        kpool: u32,
        dim: u32,
        n_rot: u32,
        base: f32,
        eps: f32,
    ) -> Result<(), HipError> {
        if dim == 0 || dim > 128 || kpool == 0 || n_rot > dim {
            return Err(HipError::InvalidArg(format!(
                "idx_pool invalid geometry dim={dim} kpool={kpool} n_rot={n_rot}"
            )));
        }
        let grid_x = if pos_buf.is_some() { 1 } else { n_blocks.max(1) };
        let mut rp = raw.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut pp = pooled.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut bl = b_lo;
        let mut kp = kpool;
        let mut dm = dim;
        let mut nr = n_rot;
        let mut bs = base;
        let mut ep = eps;
        let mut params: [*mut c_void; 10] = [
            &mut rp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut bl as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.idx_pool_f32.launch(stream, (grid_x, 1, 1), (128, 1, 1), 0, &mut params) }
    }

    /// Graph-safe batch version of `idx_pool`: pools whatever block is completed at each of the
    /// `rows` consecutive positions starting at `pos_buf[1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_pool_pos_rows(
        &self,
        stream: &HipStream,
        raw: &HipBuffer,
        w: &HipBuffer,
        pooled: &HipBuffer,
        pos_buf: &HipBuffer,
        rows: u32,
        kpool: u32,
        dim: u32,
        n_rot: u32,
        base: f32,
        eps: f32,
    ) -> Result<(), HipError> {
        if dim == 0 || dim > 128 || kpool == 0 || n_rot > dim || rows == 0 {
            return Ok(());
        }
        let mut rp = raw.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut pp = pooled.as_device_ptr();
        let mut pb = pos_buf.as_device_ptr();
        let mut kp = kpool;
        let mut dm = dim;
        let mut nr = n_rot;
        let mut bs = base;
        let mut ep = eps;
        let mut params: [*mut c_void; 9] = [
            &mut rp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.idx_pool_posrows_f32.launch(stream, (rows, 1, 1), (128, 1, 1), 0, &mut params) }
    }

    /// Score pooled indexer blocks for `n_tokens` starting at `pos0` (or `pos_buf[1]` for graph replay).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score(
        &self,
        stream: &HipStream,
        idx_q: &HipBuffer,
        pooled: &HipBuffer,
        scores: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        n_heads: u32,
        dim: u32,
        stride: u32,
        wscale: f32,
    ) -> Result<(), HipError> {
        self.idx_score_impl(
            stream, idx_q, pooled, scores, pos_buf, pos0, n_tokens, kpool, top, n_heads, dim, stride, wscale, 1,
        )
    }

    /// Scalar (pre-float4) `idx_score_f32` path, retained as the bitwise reference for tests.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score_scalar(
        &self,
        stream: &HipStream,
        idx_q: &HipBuffer,
        pooled: &HipBuffer,
        scores: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        n_heads: u32,
        dim: u32,
        stride: u32,
        wscale: f32,
    ) -> Result<(), HipError> {
        self.idx_score_impl(
            stream, idx_q, pooled, scores, pos_buf, pos0, n_tokens, kpool, top, n_heads, dim, stride, wscale, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn idx_score_impl(
        &self,
        stream: &HipStream,
        idx_q: &HipBuffer,
        pooled: &HipBuffer,
        scores: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        n_heads: u32,
        dim: u32,
        stride: u32,
        wscale: f32,
        vec4: u32,
    ) -> Result<(), HipError> {
        if kpool == 0 || n_heads == 0 || n_heads > 16 || dim == 0 || n_tokens == 0 {
            return Err(HipError::InvalidArg("idx_score invalid geometry".into()));
        }
        let mut qp = idx_q.as_device_ptr();
        let mut kp = pooled.as_device_ptr();
        let mut sp = scores.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut p0 = pos0;
        let mut kr = kpool;
        let mut tp = top;
        let mut nh = n_heads;
        let mut dm = dim;
        let mut st = stride;
        let mut ws = wscale;
        let mut v4 = vec4;
        let mut params: [*mut c_void; 12] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut v4 as *mut _ as *mut c_void,
        ];
        let (block_x, grid_y) = if n_tokens <= 5 {
            let max_blocks = stride.saturating_sub(1).max(1);
            (32u32, max_blocks.div_ceil(32).clamp(1, 256))
        } else {
            (256u32, 1u32)
        };
        unsafe {
            self.idx_score_f32
                .launch(stream, (n_tokens, grid_y, 1), (block_x, 1, 1), 0, &mut params)
        }
    }

    /// Select the top `top` pooled blocks per token (ties keep lower block index).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk(
        &self,
        stream: &HipStream,
        scores: &HipBuffer,
        ids: &HipBuffer,
        cnt: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        stride: u32,
    ) -> Result<(), HipError> {
        if kpool == 0 || top == 0 || n_tokens == 0 {
            return Err(HipError::InvalidArg("idx_topk invalid geometry".into()));
        }
        let mut sp = scores.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut cp = cnt.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut p0 = pos0;
        let mut kr = kpool;
        let mut tp = top;
        let mut st = stride;
        let mut params: [*mut c_void; 8] = [
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
        ];
        unsafe { self.idx_topk_f32.launch(stream, (n_tokens, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Fixed split count of `qwen4_attn_sparse_split`: matches the 8 warp slices of the
    /// single-block sparse kernel so the split result is bitwise identical to it.
    pub const QWEN4_SPARSE_SPLITS: u32 = 8;

    /// Sparse attention: like `HipHybridOps::qwen4_attn` but attends only the pooled blocks selected in
    /// `ids`/`cnt` plus the current token's incomplete tail block.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn_sparse(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        o: &HipBuffer,
        ids: &HipBuffer,
        cnt: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        kv_q8: bool,
    ) -> Result<(), HipError> {
        if n_heads == 0 || n_kv == 0 || !n_heads.is_multiple_of(n_kv) || head_dim == 0 || head_dim > 256 {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse invalid geometry heads={n_heads}/{n_kv} head_dim={head_dim} (1..=256)"
            )));
        }
        if kpool == 0 || top == 0 {
            return Err(HipError::InvalidArg("qwen4_attn_sparse invalid indexer geometry".into()));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        let mut qp = q.as_device_ptr();
        let mut kp = kvk.as_device_ptr();
        let mut vp = kvv.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut cp = cnt.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut nh = n_heads;
        let mut nk = n_kv;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut nt = n_tokens;
        let mut kr = kpool;
        let mut tp = top;
        let mut sc = scale;
        let mut q8 = u32::from(kv_q8);
        let mut params: [*mut c_void; 16] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
        ];
        let groups_per_kv = (n_heads / n_kv).div_ceil(8);
        unsafe {
            self.qwen4_attn_sparse_f32
                .launch(stream, (n_kv, n_tokens, groups_per_kv), (256, 1, 1), 0, &mut params)
        }
    }

    /// Sparse attention with lossless block-level Split-K (`n_splits ==
    /// Self::QWEN4_SPARSE_SPLITS`): the 8 original warp position slices run as 8 workgroups whose
    /// partial states are written to `scratch` (`n_tokens * n_heads * 8 * (head_dim + 2)` floats)
    /// and merged by `HipHybridOps::qwen4_attn_merge` in the same order as the single-block kernel,
    /// so output is bitwise identical to `qwen4_attn_sparse`. The caller must run the merge after
    /// this launch.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn_sparse_split(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        o: &HipBuffer,
        ids: &HipBuffer,
        cnt: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        kv_q8: bool,
        scratch: &HipBuffer,
        n_splits: u32,
        token_off: u32,
    ) -> Result<(), HipError> {
        if n_splits <= 1 {
            return self.qwen4_attn_sparse(
                stream, q, kvk, kvv, o, ids, cnt, pos_buf, n_heads, n_kv, head_dim, pos0, n_tokens, kpool, top, scale, kv_q8,
            );
        }
        if n_splits != Self::QWEN4_SPARSE_SPLITS {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split only supports n_splits={} (got {n_splits})",
                Self::QWEN4_SPARSE_SPLITS
            )));
        }
        if n_heads == 0 || n_kv == 0 || !n_heads.is_multiple_of(n_kv) || head_dim == 0 || head_dim > 256 {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse invalid geometry heads={n_heads}/{n_kv} head_dim={head_dim} (1..=256)"
            )));
        }
        if kpool == 0 || top == 0 {
            return Err(HipError::InvalidArg("qwen4_attn_sparse invalid indexer geometry".into()));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        let need = n_tokens as usize * n_heads as usize * n_splits as usize * (head_dim as usize + 2) * 4;
        if scratch.size() < need {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split scratch {} bytes < required {need}",
                scratch.size()
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kp = kvk.as_device_ptr();
        let mut vp = kvv.as_device_ptr();
        let mut sp = scratch.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut cp = cnt.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut nh = n_heads;
        let mut nk = n_kv;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut nt = n_tokens;
        let mut kr = kpool;
        let mut tp = top;
        let mut sc = scale;
        let mut q8 = u32::from(kv_q8);
        let mut toff = token_off;
        let mut params: [*mut c_void; 17] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
            &mut toff as *mut _ as *mut c_void,
        ];
        let groups_per_kv = (n_heads / n_kv).div_ceil(8);
        unsafe {
            self.qwen4_attn_sparse_split_f32
                .launch(stream, (n_kv, n_tokens, groups_per_kv * n_splits), (256, 1, 1), 0, &mut params)
        }
    }

    /// Register-GQA sparse split attention: 64-thread blocks (4 query heads per warp) writing the
    /// same per-(head, split) partial layout as `qwen4_attn_sparse_split` for `qwen4_attn_merge`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn_sparse_split_gqa4(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        _o: &HipBuffer,
        ids: &HipBuffer,
        cnt: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        kv_q8: bool,
        scratch: &HipBuffer,
        n_splits: u32,
        token_off: u32,
    ) -> Result<(), HipError> {
        if n_splits != Self::QWEN4_SPARSE_SPLITS {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split_gqa4 only supports n_splits={} (got {n_splits})",
                Self::QWEN4_SPARSE_SPLITS
            )));
        }
        if n_heads == 0 || n_kv == 0 || !n_heads.is_multiple_of(n_kv) || head_dim == 0 || head_dim > 256 {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split_gqa4 invalid geometry heads={n_heads}/{n_kv} head_dim={head_dim} (1..=256)"
            )));
        }
        if kpool == 0 || top == 0 {
            return Err(HipError::InvalidArg("qwen4_attn_sparse_split_gqa4 invalid indexer geometry".into()));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        let need = n_tokens as usize * n_heads as usize * n_splits as usize * (head_dim as usize + 2) * 4;
        if scratch.size() < need {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split_gqa4 scratch {} bytes < required {need}",
                scratch.size()
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kp = kvk.as_device_ptr();
        let mut vp = kvv.as_device_ptr();
        let mut sp = scratch.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut cp = cnt.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut nh = n_heads;
        let mut nk = n_kv;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut nt = n_tokens;
        let mut kr = kpool;
        let mut tp = top;
        let mut sc = scale;
        let mut q8 = u32::from(kv_q8);
        let mut toff = token_off;
        let mut params: [*mut c_void; 17] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
            &mut toff as *mut _ as *mut c_void,
        ];
        let groups_per_kv = (n_heads / n_kv).div_ceil(8);
        unsafe {
            self.qwen4_attn_sparse_split_gqa4_f32
                .launch(stream, (n_kv, n_tokens, groups_per_kv * n_splits), (64, 1, 1), 0, &mut params)
        }
    }

    /// 8-heads-per-warp sparse split attention (32-thread blocks). Same scratch layout and
    /// per-split semantics as `qwen4_attn_sparse_split_gqa4`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_attn_sparse_split_gqa8(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kvk: &HipBuffer,
        kvv: &HipBuffer,
        _o: &HipBuffer,
        ids: &HipBuffer,
        cnt: &HipBuffer,
        pos_buf: Option<&HipBuffer>,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        pos0: u32,
        n_tokens: u32,
        kpool: u32,
        top: u32,
        scale: f32,
        kv_q8: bool,
        scratch: &HipBuffer,
        n_splits: u32,
        token_off: u32,
    ) -> Result<(), HipError> {
        if n_splits != Self::QWEN4_SPARSE_SPLITS {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split_gqa8 only supports n_splits={} (got {n_splits})",
                Self::QWEN4_SPARSE_SPLITS
            )));
        }
        if n_heads == 0 || n_kv == 0 || !n_heads.is_multiple_of(n_kv) || head_dim == 0 || head_dim > 256 {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split_gqa8 invalid geometry heads={n_heads}/{n_kv} head_dim={head_dim} (1..=256)"
            )));
        }
        if kpool == 0 || top == 0 {
            return Err(HipError::InvalidArg("qwen4_attn_sparse_split_gqa8 invalid indexer geometry".into()));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        let need = n_tokens as usize * n_heads as usize * n_splits as usize * (head_dim as usize + 2) * 4;
        if scratch.size() < need {
            return Err(HipError::InvalidArg(format!(
                "qwen4_attn_sparse_split_gqa8 scratch {} bytes < required {need}",
                scratch.size()
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kp = kvk.as_device_ptr();
        let mut vp = kvv.as_device_ptr();
        let mut sp = scratch.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let mut cp = cnt.as_device_ptr();
        let mut pb = pos_buf.map_or(std::ptr::null_mut(), HipBuffer::as_device_ptr);
        let mut nh = n_heads;
        let mut nk = n_kv;
        let mut hd = head_dim;
        let mut p0 = pos0;
        let mut nt = n_tokens;
        let mut kr = kpool;
        let mut tp = top;
        let mut sc = scale;
        let mut q8 = u32::from(kv_q8);
        let mut toff = token_off;
        let mut params: [*mut c_void; 17] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
            &mut toff as *mut _ as *mut c_void,
        ];
        let groups_per_kv = (n_heads / n_kv).div_ceil(8);
        unsafe {
            self.qwen4_attn_sparse_split_gqa8_f32
                .launch(stream, (n_kv, n_tokens, groups_per_kv * n_splits), (32, 1, 1), 0, &mut params)
        }
    }

    /// Q8_0 decode matvec (1 row) for K = 256 or 512, using 8- or 16-lane subwarps to pack multiple
    /// rows per warp. Bit-identical to `HipKernels::qmv(Q8_0, batch=1)`. Returns Ok(false) when K is not
    /// one of the specialized sizes (the caller uses the generic kernel).
    pub fn qmv1_q8_0_subwarp(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
    ) -> Result<bool, HipError> {
        if !k.is_multiple_of(32) {
            return Ok(false);
        }
        let (func, group) = match k / 32 {
            8 => (&self.qmv1_q8_0_sw8, 8u32),
            16 => (&self.qmv1_q8_0_sw16, 16u32),
            _ => return Ok(false),
        };
        let rows_per_block = 128 / group;
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut kk = k;
        let mut mm = m;
        let mut rb = row_bytes;
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(rows_per_block), 1, 1), (32, 4, 1), 0, &mut params) }?;
        Ok(true)
    }

    /// Q6_K decode matvec for K = 256 or 512, packed into 8/16-lane subwarps. Bit-identical to
    /// `HipKernels::qmv(Q6K, batch=1)`; returns Ok(false) for other K.
    pub fn qmv1_q6_k_subwarp(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        row_bytes: u32,
    ) -> Result<bool, HipError> {
        let (func, group) = match k / 32 {
            8 => (&self.qmv1_q6_k_sw8, 8u32),
            16 => (&self.qmv1_q6_k_sw16, 16u32),
            _ => return Ok(false),
        };
        let rows_per_block = 128 / group;
        let mut wp = w.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut kk = k;
        let mut mm = m;
        let mut rb = row_bytes;
        let mut params: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
        ];
        unsafe { func.launch(stream, (m.div_ceil(rows_per_block), 1, 1), (32, 4, 1), 0, &mut params) }?;
        Ok(true)
    }

    /// Qwen4 FFN preamble in one launch: router F32 matvec + shared-expert gate/up Q8_0 matvecs.
    /// Bit-identical to `qmv1_f32` + `qmv1_q8_0` + `qmv1_q8_0`. Returns Ok(false) on invalid shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ffn_prep(
        &self,
        stream: &HipStream,
        w_router: &HipBuffer,
        x_f32: &HipBuffer,
        y_router: &HipBuffer,
        m_router: u32,
        w_gate: &HipBuffer,
        w_up: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y_gate: &HipBuffer,
        y_up: &HipBuffer,
        k: u32,
        m_gate: u32,
        m_up: u32,
        q8_row_bytes: u32,
    ) -> Result<bool, HipError> {
        if k == 0 || !k.is_multiple_of(32) || m_router == 0 || m_gate == 0 || m_up == 0 {
            return Ok(false);
        }
        let blocks_router = m_router.div_ceil(4);
        let blocks_gate = m_gate.div_ceil(4);
        let blocks_up = m_up.div_ceil(4);
        let mut wr = w_router.as_device_ptr();
        let mut xp = x_f32.as_device_ptr();
        let mut yr = y_router.as_device_ptr();
        let mut mrp = m_router;
        let mut wg = w_gate.as_device_ptr();
        let mut wu = w_up.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yg = y_gate.as_device_ptr();
        let mut yu = y_up.as_device_ptr();
        let mut kk = k;
        let mut mg = m_gate;
        let mut mu = m_up;
        let mut rb = q8_row_bytes;
        let mut br = blocks_router;
        let mut bg = blocks_gate;
        let mut params: [*mut c_void; 16] = [
            &mut wr as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yr as *mut _ as *mut c_void,
            &mut mrp as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yg as *mut _ as *mut c_void,
            &mut yu as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mu as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut br as *mut _ as *mut c_void,
            &mut bg as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qwen4_ffn_prep_f32
                .launch(stream, (blocks_router + blocks_gate + blocks_up, 1, 1), (32, 4, 1), 0, &mut params)
        }?;
        Ok(true)
    }

    /// Shared-expert down projection (Q8_0, k=512) + scalar shared gate in one launch.
    /// Bit-identical to `HipKernels::qmv(Q8_0, batch=1)` followed by `HipKernels::dot_sig`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_sh_down_dotsig(
        &self,
        stream: &HipStream,
        w_down: &HipBuffer,
        xq: &HipBuffer,
        xsc: &HipBuffer,
        y_down: &HipBuffer,
        k: u32,
        m: u32,
        q8_row_bytes: u32,
        dot_x: &HipBuffer,
        dot_w: &HipBuffer,
        dot_out: &HipBuffer,
        n_embd: u32,
    ) -> Result<bool, HipError> {
        if k != 512 || m == 0 || n_embd == 0 {
            return Ok(false);
        }
        let mut wp = w_down.as_device_ptr();
        let mut qp = xq.as_device_ptr();
        let mut sp = xsc.as_device_ptr();
        let mut yp = y_down.as_device_ptr();
        let mut kk = k;
        let mut mm = m;
        let mut rb = q8_row_bytes;
        let mut dx = dot_x.as_device_ptr();
        let mut dw = dot_w.as_device_ptr();
        let mut dout = dot_out.as_device_ptr();
        let mut ne = n_embd;
        let mut params: [*mut c_void; 11] = [
            &mut wp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut dx as *mut _ as *mut c_void,
            &mut dw as *mut _ as *mut c_void,
            &mut dout as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qwen4_sh_down_dotsig_f32
                .launch(stream, (m.div_ceil(8), 1, 1), (32, 4, 1), 0, &mut params)
        }?;
        Ok(true)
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
            HipWType::NVFP4 | HipWType::Q4K | HipWType::Q6K | HipWType::Q8_0 | HipWType::IQ4NL | HipWType::IQ4XS => {
                let func = match ty {
                    HipWType::NVFP4 => &self.qmv_id_nvfp4,
                    HipWType::Q4K => &self.qmv_id_q4_k,
                    HipWType::Q6K => &self.qmv_id_q6_k,
                    HipWType::IQ4NL => &self.qmv_id_iq4_nl,
                    HipWType::IQ4XS => &self.qmv_id_iq4_xs,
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
                let func = if ty == HipWType::IQ3XXS {
                    &self.qmv_id_iq3_xxs
                } else {
                    &self.qmv_id_iq3_s
                };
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
        unsafe {
            self.qmv_id_any
                .launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params)
        }
    }

    /// Wide F16 matvec (1..4 tokens): one 256-thread block per output row, 128-bit loads.
    pub fn qmv_f16_wg(
        &self,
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
        let mut km = k;
        let mut mm = m;
        let mut bt = batch;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut bt as *mut _ as *mut c_void,
        ];
        unsafe { self.qmv_f16_wg.launch(stream, (m, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Wide F32 matvec (1..4 tokens): one 256-thread block per output row, 128-bit `float4` loads.
    pub fn qmv_f32_wg(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        k: u32,
        m: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if !k.is_multiple_of(4) {
            return Err(HipError::InvalidArg(format!("qmv_f32_wg requires k % 4 == 0 (got {k})")));
        }
        if batch == 0 || batch > 4 {
            return Err(HipError::InvalidArg(format!("qmv_f32_wg batch={batch} out of 1..=4")));
        }
        let mut wp = w.as_device_ptr();
        let mut xp = x.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut km = k;
        let mut mm = m;
        let mut bt = batch;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut bt as *mut _ as *mut c_void,
        ];
        unsafe { self.qmv_f32_wg.launch(stream, (m, 1, 1), (256, 1, 1), 0, &mut params) }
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
            self.qmm_grouped_any
                .launch(stream, (m.div_ceil(32), n_groups, cols.div_ceil(32)), (16, 16, 1), 0, &mut params)
        }
    }

    /// Fast tiled int8-dot (`sdot4`) grouped matmul for quantized MoE/MLA projections when
    /// `x_stride == k` and `xq`/`xsc` are pre-quantized via `HipKernels::quant_q8`.
    /// Returns `Ok(true)` if dispatched, `Ok(false)` if format should fall back to `qmm_grouped`.
    /// Threads whose columns are all past the group's count skip the dot products; the result is
    /// bit-identical. `OCAK_HIP_QMMG_GATE=0` restores computing the full 32-column tile (A/B only).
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
        static SKIP_DEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skip = *SKIP_DEAD.get_or_init(|| !matches!(std::env::var("OCAK_HIP_QMMG_GATE").as_deref(), Ok("0" | "false")));
        self.qmm_grouped_q8_tile(
            stream,
            ty,
            w,
            xq,
            xsc,
            tbl,
            slice_bytes,
            x_div,
            y,
            y_off,
            k,
            m,
            n_groups,
            list,
            cols,
            skip,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmm_grouped_q8_tile(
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
        skip_dead: bool,
        x2_override: Option<bool>,
    ) -> Result<bool, HipError> {
        // Double-buffered two-kblock variants (deeper GTT load prefetch); `OCAK_HIP_QMMG_X2=0` disables.
        let x2 = x2_override.unwrap_or_else(qmmg_x2_enabled) && (k / 32).is_multiple_of(2);
        // With few columns per expert most of a 64-column tile is empty (LFM2.5 8B: -17% at 43 tokens, +7% at 452).
        let min_cols = if list.is_some() { 256 } else { 64 };
        let wide64 = x2 && ty == HipWType::Q4K && (x2_override.is_some() || cols >= min_cols) && qmmg_q4k_w64_enabled();
        let func = match ty {
            HipWType::NVFP4 if (k / 32).is_multiple_of(2) && std::env::var_os("OCAK_HIP_QMMG_X1").is_none() => &self.qmmg_nvfp4_x2,
            HipWType::NVFP4 => &self.qmmg_nvfp4,
            HipWType::IQ3XXS if x2 => &self.qmmg_iq3_xxs_x2,
            HipWType::IQ3XXS => &self.qmmg_iq3_xxs,
            HipWType::IQ3S if x2 => &self.qmmg_iq3_s_x2,
            HipWType::IQ3S => &self.qmmg_iq3_s,
            HipWType::IQ4XS if x2 => &self.qmmg_iq4_xs_x2,
            HipWType::IQ4XS => &self.qmmg_iq4_xs,
            HipWType::IQ2XXS if x2 => &self.qmmg_iq2_xxs_x2,
            HipWType::IQ2XXS => &self.qmmg_iq2_xxs,
            HipWType::IQ2XS => &self.qmmg_iq2_xs,
            HipWType::IQ2S if x2 => &self.qmmg_iq2_s_x2,
            HipWType::IQ2S => &self.qmmg_iq2_s,
            HipWType::IQ1M => &self.qmmg_iq1_m,
            HipWType::Q8_0 => &self.qmmg_q8_0,
            HipWType::MXFP4 => &self.qmmg_mxfp4,
            HipWType::Q2_0 => &self.qmmg_q2_0,
            HipWType::Q6K => &self.qmmg_q6_k,
            HipWType::Q4K if wide64 => &self.qmmg_q4_k_w64,
            HipWType::Q4K if x2 => &self.qmmg_q4_k_x2,
            HipWType::Q4K => &self.qmmg_q4_k,
            HipWType::Q5K => &self.qmmg_q5_k,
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
        let mut sd = skip_dead as u32;
        let mut params: [*mut c_void; 17] = [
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
            &mut sd as *mut _ as *mut c_void,
        ];
        // The X2 kernels stride over 32-column tiles inside the block (instead of launching one
        // block per z tile, mostly too short for the actual per-expert counts). Capping the
        // launched block count near 32k keeps tile-level parallelism for skewed expert counts
        // while avoiding tens of thousands of empty 256-thread blocks.
        let loop_cols = x2
            && matches!(
                ty,
                HipWType::IQ4XS | HipWType::Q4K | HipWType::IQ3S | HipWType::IQ3XXS | HipWType::IQ2XXS
            );
        let col_tile = if wide64 { 64 } else { 32 };
        let gz = if loop_cols {
            let tiles = (32768u32 / (m.div_ceil(64) * n_groups).max(1)).max(1);
            cols.div_ceil(col_tile).min(tiles).max(1)
        } else {
            cols.div_ceil(col_tile)
        };
        unsafe { func.launch(stream, (m.div_ceil(64), n_groups, gz), (256, 1, 1), 0, &mut params) }?;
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
        self.qmv_id_q8_batch_impl(
            stream,
            ty,
            w,
            xq,
            xsc,
            tbl,
            ids,
            slot_base,
            count,
            y,
            y_off,
            k,
            m,
            slice_bytes,
            x_stride_blk,
            false,
        )
    }

    /// `qmv_id_q8_batch` over several tokens at once: `count` slots are `(token, expert)` pairs in
    /// `ids`, and each group of `slot_group` slots shares one activation row in `xq`/`xsc`
    /// (`x_stride_blk` = blocks per activation row; `slot_group = 1` for one row per slot).
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_id_q8_batch_grouped(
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
        slot_group: u32,
    ) -> Result<bool, HipError> {
        if x_stride_blk >= (1 << 16) || slot_group >= (1 << 16) {
            return Err(HipError::InvalidArg(format!(
                "qmv_id_q8_batch_grouped stride={x_stride_blk} group={slot_group} out of 16-bit range"
            )));
        }
        let packed = x_stride_blk | (slot_group << 16);
        self.qmv_id_q8_batch_impl(
            stream,
            ty,
            w,
            xq,
            xsc,
            tbl,
            ids,
            slot_base,
            count,
            y,
            y_off,
            k,
            m,
            slice_bytes,
            packed,
            false,
        )
    }

    /// Test/A-B entry: `legacy_rows` forces the original 32-lane-per-row geometry for IQ3_S/IQ3_XXS
    /// even when `k <= 512` (the row-packed path is used otherwise).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmv_id_q8_batch_legacy_rows(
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
        legacy_rows: bool,
    ) -> Result<bool, HipError> {
        self.qmv_id_q8_batch_impl(
            stream,
            ty,
            w,
            xq,
            xsc,
            tbl,
            ids,
            slot_base,
            count,
            y,
            y_off,
            k,
            m,
            slice_bytes,
            x_stride_blk,
            legacy_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qmv_id_q8_batch_impl(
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
        legacy_rows: bool,
    ) -> Result<bool, HipError> {
        let func = match ty {
            HipWType::NVFP4 => &self.qmvid_q8_nvfp4,
            HipWType::IQ3XXS => &self.qmvid_q8_iq3_xxs,
            HipWType::IQ2XXS => &self.qmvid_q8_iq2_xxs,
            HipWType::IQ2XS => &self.qmvid_q8_iq2_xs,
            HipWType::IQ2S => &self.qmvid_q8_iq2_s,
            HipWType::IQ1M => &self.qmvid_q8_iq1_m,
            HipWType::IQ3S => &self.qmvid_q8_iq3_s,
            HipWType::IQ4XS => &self.qmvid_q8_iq4_xs,
            HipWType::Q8_0 => &self.qmvid_q8_q8_0,
            HipWType::MXFP4 => &self.qmvid_q8_mxfp4,
            HipWType::Q2_0 => &self.qmvid_q8_q2_0,
            HipWType::Q6K => &self.qmvid_q8_q6_k,
            HipWType::Q4K => &self.qmvid_q8_q4_k,
            HipWType::Q5K => &self.qmvid_q8_q5_k,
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
        if ty == HipWType::IQ3S && k.is_multiple_of(32) && slice_bytes.is_multiple_of(4) {
            let grid_x = if k <= 512 && !legacy_rows { m.div_ceil(32) } else { m.div_ceil(16) };
            let mut legacy = u32::from(legacy_rows);
            let mut params: [*mut c_void; 14] = [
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
                &mut legacy as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.qmvid_q8_iq3_s_b32
                    .launch(stream, (grid_x, count, 1), (32, 16, 1), 0, &mut params)
            }
            .map(|_| true);
        }
        if ty == HipWType::IQ4XS && k.is_multiple_of(256) && slice_bytes.is_multiple_of(4) {
            // 32-weight block decoder with the codebook in registers; row-packed at k <= 512.
            let br = qmvid_iq4xs_rows();
            let grid_x = if k <= 512 && !legacy_rows {
                m.div_ceil(2 * br)
            } else {
                m.div_ceil(br)
            };
            let mut legacy = u32::from(legacy_rows);
            let mut params: [*mut c_void; 14] = [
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
                &mut legacy as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.qmvid_q8_iq4_xs_b32
                    .launch(stream, (grid_x, count, 1), (32, br, 1), 0, &mut params)
            }
            .map(|_| true);
        }
        if ty == HipWType::IQ3XXS && k.is_multiple_of(32) && slice_bytes.is_multiple_of(4) {
            // 32-weight block decoder with the table in LDS (16 rows per workgroup).
            let grid_x = if k <= 512 && !legacy_rows { m.div_ceil(32) } else { m.div_ceil(16) };
            let mut legacy = u32::from(legacy_rows);
            let mut params: [*mut c_void; 14] = [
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
                &mut legacy as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.qmvid_q8_iq3_xxs_b32
                    .launch(stream, (grid_x, count, 1), (32, 16, 1), 0, &mut params)
            }
            .map(|_| true);
        }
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
        if ty == HipWType::MXFP4 && k.is_multiple_of(32) {
            return unsafe {
                self.qmvid_q8_mxfp4_b32
                    .launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params)
            }
            .map(|_| true);
        }
        if matches!(ty, HipWType::NVFP4 | HipWType::Q8_0) && k.is_multiple_of(32) && slice_bytes.is_multiple_of(4) {
            // 32-weight block decoders (the block header is read once instead of per 8 weights).
            let f = if ty == HipWType::NVFP4 {
                &self.qmvid_q8_nvfp4_b32
            } else {
                &self.qmvid_q8_q8_0_b32
            };
            return unsafe { f.launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params) }.map(|_| true);
        }
        if ty == HipWType::Q4K && k.is_multiple_of(256) && slice_bytes.is_multiple_of(4) {
            if k == 512 && !legacy_rows && qmvid_q4k_sw16_enabled() {
                return unsafe {
                    self.qmvid_q8_q4_k_sw16
                        .launch(stream, (m.div_ceil(8), count, 1), (32, 4, 1), 0, &mut params)
                }
                .map(|_| true);
            }
            return unsafe {
                self.qmvid_q8_q4_k_b32
                    .launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params)
            }
            .map(|_| true);
        }
        if ty == HipWType::Q5K && k.is_multiple_of(256) && slice_bytes.is_multiple_of(4) {
            let grid_x = if k <= 512 { m.div_ceil(8) } else { m.div_ceil(4) };
            return unsafe {
                self.qmvid_q8_q5_k_b32
                    .launch(stream, (grid_x, count, 1), (32, 4, 1), 0, &mut params)
            }
            .map(|_| true);
        }
        if ty == HipWType::Q6K && k.is_multiple_of(256) && slice_bytes.is_multiple_of(4) {
            return unsafe {
                self.qmvid_q8_q6_k_b32
                    .launch(stream, (m.div_ceil(4), count, 1), (32, 4, 1), 0, &mut params)
            }
            .map(|_| true);
        }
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
        unsafe { self.hc_sinkhorn_f32.launch(stream, (1, batch, 1), (32, 1, 1), 0, &mut params) }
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
        unsafe {
            self.hc_mix_f32
                .launch(stream, (ne.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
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
        if n_rot == 0 || n_rot > 64 || !n_rot.is_multiple_of(2) {
            return Err(HipError::InvalidArg(format!("rope_yarn_mla invalid n_rot={n_rot} (even, 2..=64)")));
        }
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
        unsafe {
            self.rope_yarn_mla_f32
                .launch(stream, (nh + 1, batch, 1), (32, 1, 1), 0, &mut params)
        }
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
        if nh == 0 || !nh.is_multiple_of(8) || latent == 0 || latent > 512 || n_rot == 0 || n_rot > 128 {
            return Err(HipError::InvalidArg(format!(
                "mla_attn invalid geometry nh={nh} latent={latent} n_rot={n_rot}"
            )));
        }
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
        let mut bt = batch;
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
        if n_splits == 1 && step_meta.is_none() && batch >= 2 {
            // Prefill: MLA_QPW query tokens per wave (shared K loads, independent softmax chains).
            let mut p2: [*mut c_void; 12] = [
                &mut qlp as *mut _ as *mut c_void,
                &mut qfp as *mut _ as *mut c_void,
                &mut kcp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut kd as *mut _ as *mut c_void,
                &mut np as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut lt as *mut _ as *mut c_void,
                &mut p0 as *mut _ as *mut c_void,
                &mut ko as *mut _ as *mut c_void,
                &mut ks as *mut _ as *mut c_void,
                &mut bt as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.mla_attn_prefill2_f16
                    .launch(stream, (nh / 8, batch.div_ceil(MLA_QPW), 1), (256, 1, 1), 0, &mut p2)
            };
        }
        unsafe {
            self.mla_attn_f16
                .launch(stream, (nh / 8, batch, n_splits), (256, 1, 1), 0, &mut params)
        }?;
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
        if !beta.is_finite() || beta == 0.0 {
            return Err(HipError::InvalidArg(format!("situ invalid beta={beta}")));
        }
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
        unsafe {
            self.situ_f32
                .launch(stream, (n_ff.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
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
        if !beta.is_finite() || beta == 0.0 {
            return Err(HipError::InvalidArg(format!("situ invalid beta={beta}")));
        }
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
        unsafe {
            self.situ_id_f32
                .launch(stream, (n_ff.div_ceil(256), count, 1), (256, 1, 1), 0, &mut params)
        }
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
        unsafe {
            self.inkling_ctrl_f32
                .launch(stream, (ne.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// `inkling_ctrl` for `batch` tokens in one launch: `cur[cur_off + t*ne ..]` is updated from
    /// `msg[msg_off + t*ne ..]` with the gain / forget rows `gain[t*ne ..]`, `forget[t*ne ..]`.
    pub fn inkling_ctrl_batch(
        &self,
        stream: &HipStream,
        cur: &HipBuffer,
        cur_off: u32,
        msg: &HipBuffer,
        msg_off: u32,
        gain: &HipBuffer,
        forget: &HipBuffer,
        ne: u32,
        batch: u32,
    ) -> Result<(), HipError> {
        if ne == 0 || batch == 0 {
            return Ok(());
        }
        let mut cp = cur.as_device_ptr();
        let mut mp = msg.as_device_ptr();
        let mut gp = gain.as_device_ptr();
        let mut fp = forget.as_device_ptr();
        let mut co = cur_off;
        let mut mo = msg_off;
        let mut nm = ne;
        let mut params: [*mut c_void; 7] = [
            &mut cp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
        ];
        unsafe {
            self.inkling_ctrl_batch_f32
                .launch(stream, (ne.div_ceil(256), batch, 1), (256, 1, 1), 0, &mut params)
        }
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
        if ne == 0 || ne > 4096 || n_blk >= 32 {
            return Err(HipError::InvalidArg(format!("inkling_mix invalid ne={ne} n_blk={n_blk}")));
        }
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
        if !(2..=9).contains(&n_conv) {
            return Err(HipError::InvalidArg(format!("inkling_conv n_conv={n_conv} out of 2..=9")));
        }
        if has_dyn && head_ch == 0 {
            return Err(HipError::InvalidArg("inkling_conv head_ch must be > 0 when has_dyn".into()));
        }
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
        unsafe {
            self.inkling_conv_f32
                .launch(stream, (n_ch.div_ceil(32), 1, 1), (256, 1, 1), 0, &mut params)
        }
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
        if hd != 128 {
            return Err(HipError::InvalidArg(format!(
                "inkling_kv_store invalid hd={hd} (kernels are sized for 128)"
            )));
        }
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
        unsafe {
            self.inkling_kv_store_f16
                .launch(stream, (n_head_kv, n_tok, 1), (128, 1, 1), 0, &mut params)
        }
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
        part: Option<&HipBuffer>,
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
        if n_rel > 32 {
            return Err(HipError::InvalidArg(format!("inkling_attn n_rel={n_rel} > 32")));
        }
        let group = n_head / n_head_kv.max(1);
        if let Some(part) = part.filter(|_| {
            hd == 128
                && n_rel <= 16
                && n_head_kv > 0
                && n_head.is_multiple_of(n_head_kv)
                && (1..=4).contains(&group)
                && std::env::var_os("OCAK_HIP_INK_ATTN_OLD").is_none()
        }) {
            if (INK_ATTN_SPLITS * n_head * 130 * 4) as usize <= part.size() {
                return self.inkling_attn_split_decode(
                    stream,
                    q,
                    kc,
                    vc,
                    r,
                    sinks,
                    gate,
                    qclip,
                    rclip,
                    rbias,
                    kcache,
                    vcache,
                    out,
                    part,
                    step_meta,
                    q_off,
                    r_off,
                    s_off,
                    g_off,
                    n_head,
                    n_head_kv,
                    n_rel,
                    n_extent,
                    n_swa,
                    is_swa,
                    cap,
                    pos,
                    kv_slot_off,
                    qk_clip,
                    rel_clip,
                    tau,
                    eps,
                );
            }
        }
        if hd != 128 {
            return Err(HipError::InvalidArg(format!(
                "inkling_attn invalid hd={hd} (kernels are sized for 128)"
            )));
        }
        if n_head_kv == 0 || n_head == 0 || !n_head.is_multiple_of(n_head_kv) {
            return Err(HipError::InvalidArg(format!("inkling_attn invalid heads {n_head}/{n_head_kv}")));
        }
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

    /// Split-K decode attention: store the token's K/V, partial attention per (kv head, key range), merge
    /// with the sink and the output gate. `INK_ATTN_SPLITS` is fixed so the launch is graph-capturable.
    #[allow(clippy::too_many_arguments)]
    fn inkling_attn_split_decode(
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
        part: &HipBuffer,
        step_meta: Option<&HipBuffer>,
        q_off: u32,
        r_off: u32,
        s_off: u32,
        g_off: u32,
        n_head: u32,
        n_head_kv: u32,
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
        let mut smp: *mut c_void = step_meta.map_or(std::ptr::null_mut(), |b| b.as_device_ptr());
        // 1. K/V of the current token into the cache.
        {
            let (mut kp, mut vp) = (kc.as_device_ptr(), vc.as_device_ptr());
            let (mut kcp, mut vcp) = (kcache.as_device_ptr(), vcache.as_device_ptr());
            let (mut nkv, mut hdm, mut swa, mut cp, mut ps, mut kso) = (n_head_kv, 128u32, is_swa as u32, cap, pos, kv_slot_off);
            let (mut qc, mut ep) = (qk_clip, eps);
            let mut params: [*mut c_void; 13] = [
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut kcp as *mut _ as *mut c_void,
                &mut vcp as *mut _ as *mut c_void,
                &mut smp as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hdm as *mut _ as *mut c_void,
                &mut swa as *mut _ as *mut c_void,
                &mut cp as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut kso as *mut _ as *mut c_void,
                &mut qc as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
            ];
            unsafe {
                self.inkling_kv_store1_f16
                    .launch(stream, (n_head_kv, 1, 1), (128, 1, 1), 0, &mut params)?
            };
        }
        // 2. Partial attention per (kv head, split).
        {
            let mut qp = q.as_device_ptr();
            let mut rp = r.as_device_ptr();
            let mut sp = sinks.as_device_ptr();
            let mut qcp = qclip.as_device_ptr();
            let mut rcp = rclip.as_device_ptr();
            let mut rbp = rbias.as_device_ptr();
            let mut kcp = kcache.as_device_ptr();
            let mut vcp = vcache.as_device_ptr();
            let mut pp = part.as_device_ptr();
            let (mut qo, mut ro, mut so, mut nh, mut nkv, mut nr, mut nx) = (q_off, r_off, s_off, n_head, n_head_kv, n_rel, n_extent);
            let (mut nsw, mut isw, mut cp, mut ps, mut kso) = (n_swa, is_swa as u32, cap, pos, kv_slot_off);
            let (mut qc, mut rc, mut tu, mut ns) = (qk_clip, rel_clip, tau, INK_ATTN_SPLITS);
            let mut params: [*mut c_void; 26] = [
                &mut qp as *mut _ as *mut c_void,
                &mut rp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut qcp as *mut _ as *mut c_void,
                &mut rcp as *mut _ as *mut c_void,
                &mut rbp as *mut _ as *mut c_void,
                &mut kcp as *mut _ as *mut c_void,
                &mut vcp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut smp as *mut _ as *mut c_void,
                &mut qo as *mut _ as *mut c_void,
                &mut ro as *mut _ as *mut c_void,
                &mut so as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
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
                &mut ns as *mut _ as *mut c_void,
            ];
            unsafe {
                self.inkling_attn_split_f16
                    .launch(stream, (n_head_kv, INK_ATTN_SPLITS, 1), (256, 1, 1), 0, &mut params)?
            };
        }
        // 3. Merge the splits, apply the sink and the sigmoid gate.
        let mut pp = part.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut op = out.as_device_ptr();
        let (mut go, mut nh, mut ns) = (g_off, n_head, INK_ATTN_SPLITS);
        let mut params: [*mut c_void; 6] = [
            &mut pp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut go as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        unsafe {
            self.inkling_attn_merge_f16
                .launch(stream, (n_head, 1, 1), (128, 1, 1), 0, &mut params)
        }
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
        q_off: u32,
        q_stride: u32,
        r_off: u32,
        r_stride: u32,
        s_off: u32,
        s_stride: u32,
        g_off: u32,
        g_stride: u32,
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
        log_alpha: f32,
        log_floor: f32,
        n_tok: u32,
    ) -> Result<(), HipError> {
        if n_rel > 32 {
            return Err(HipError::InvalidArg(format!("inkling_attn_batch n_rel={n_rel} > 32")));
        }
        if hd != 128 {
            return Err(HipError::InvalidArg(format!(
                "inkling_attn_batch invalid hd={hd} (kernels are sized for 128)"
            )));
        }
        if n_head_kv == 0 || n_head == 0 || !n_head.is_multiple_of(n_head_kv) {
            return Err(HipError::InvalidArg(format!(
                "inkling_attn_batch invalid heads {n_head}/{n_head_kv}"
            )));
        }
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
        let mut qo = q_off;
        let mut qs = q_stride;
        let mut ro = r_off;
        let mut rs = r_stride;
        let mut so = s_off;
        let mut ss = s_stride;
        let mut go = g_off;
        let mut gs = g_stride;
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
        let mut la = log_alpha;
        let mut lf = log_floor;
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
        let group = n_head / n_head_kv;
        if n_rel <= 16 && (1..=4).contains(&group) && std::env::var_os("OCAK_HIP_INK_ATTN_OLD").is_none() {
            return unsafe {
                self.inkling_attn_batch2_f16
                    .launch(stream, (n_head_kv, n_tok, 1), (256, 1, 1), 0, &mut params)
            };
        }
        unsafe {
            self.inkling_attn_batch_f16
                .launch(stream, (n_head, n_tok, 1), (128, 1, 1), 0, &mut params)
        }
    }

    /// Adds per-expert bias `bias[ids[slot_base + s] * m + col]` to `y[y_off + s * m + col]`.
    pub fn add_bias_id(
        &self,
        stream: &HipStream,
        y: &HipBuffer,
        bias: &HipBuffer,
        ids: &HipBuffer,
        y_off: u32,
        slot_base: u32,
        m: u32,
        count: u32,
    ) -> Result<(), HipError> {
        if m == 0 || count == 0 {
            return Ok(());
        }
        let mut yp = y.as_device_ptr();
        let mut bp = bias.as_device_ptr();
        let mut ip = ids.as_device_ptr();
        let (mut yo, mut sb, mut mm, mut cnt) = (y_off, slot_base, m, count);
        let mut params: [*mut c_void; 7] = [
            &mut yp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut sb as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut cnt as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_bias_id_f32
                .launch(stream, (m.div_ceil(256), count, 1), (256, 1, 1), 0, &mut params)
        }
    }
}
