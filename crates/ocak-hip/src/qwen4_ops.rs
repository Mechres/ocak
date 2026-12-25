//! Qwen4-specific HIP kernels: hyper-connection mix/combine, grouped RMSNorm and the
//! sigmoid-gated RMSNorm used by Qwen4's DeltaNet layers.
use crate::ffi::HipError;
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use std::sync::Arc;

const QWEN4_OPS_SRC: &str = r#"
// One block per stream; each stream has its own weights (hyper-connection norm).
extern "C" __global__ __launch_bounds__(256)
void rms_norm_groups_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    u32 n,
    u32 streams,
    float eps
) {
    __shared__ float ssum[8];
    u32 s = blockIdx.x;
    u32 tid = threadIdx.x;
    float sum = 0.0f;
    for (u32 d = tid; d < n; d += 256u) {
        float v = x[(u64)s * n + d];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        ssum[0] = t;
    }
    __syncthreads();
    float inv = rsqrtf(ssum[0] / (float)n + eps);
    for (u32 d = tid; d < n; d += 256u) {
        u64 off = (u64)s * n + d;
        y[off] = x[off] * inv * w[off];
    }
}

// Two grouped RMSNorms in one launch (same block arithmetic as rms_norm_groups_f32).
// Grid: (2 * streams, 1, 1): blocks 0..streams-1 normalize group 0, the rest group 1.
extern "C" __global__ __launch_bounds__(256)
void rms_norm_groups2_f32(
    const float* __restrict__ x0,
    const float* __restrict__ w0,
    float* __restrict__ y0,
    const float* __restrict__ x1,
    const float* __restrict__ w1,
    float* __restrict__ y1,
    u32 n,
    u32 streams,
    float eps
) {
    __shared__ float ssum[8];
    u32 which = blockIdx.x >= streams ? 1u : 0u;
    u32 s = which ? (blockIdx.x - streams) : blockIdx.x;
    u32 tid = threadIdx.x;
    const float* x = which ? x1 : x0;
    const float* w = which ? w1 : w0;
    float* y = which ? y1 : y0;
    float sum = 0.0f;
    for (u32 d = tid; d < n; d += 256u) {
        float v = x[(u64)s * n + d];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        ssum[0] = t;
    }
    __syncthreads();
    float inv = rsqrtf(ssum[0] / (float)n + eps);
    for (u32 d = tid; d < n; d += 256u) {
        u64 off = (u64)s * n + d;
        y[off] = x[off] * inv * w[off];
    }
}

// PLE gate followed by its grouped RMSNorm in one launch (bit-identical to ple_gate_f32 then
// rms_norm_groups_f32). Grid: (streams, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ple_gate_norm_f32(
    const float* __restrict__ keyn,
    const float* __restrict__ qn,
    const float* __restrict__ value,
    const float* __restrict__ norm_w,
    float* __restrict__ gated,
    float* __restrict__ nrm,
    u32 n,
    u32 streams,
    float eps
) {
    __shared__ float ssum[8];
    __shared__ float sgate;
    u32 s = blockIdx.x;
    u32 tid = threadIdx.x;
    float dot = 0.0f;
    for (u32 d = tid; d < n; d += 256u) {
        u64 off = (u64)s * n + d;
        dot = __fmaf_rn(keyn[off], qn[off], dot);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        float sc = t / sqrtf((float)n);
        float mag = sqrtf(fmaxf(fabsf(sc), 1.0e-6f));
        float sg = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 1.0f);
        sgate = 1.0f / (1.0f + __expf(-(sg * mag)));
    }
    __syncthreads();
    float sum = 0.0f;
    for (u32 d = tid; d < n; d += 256u) {
        u64 off = (u64)s * n + d;
        float gv = value[d] * sgate;
        gated[off] = gv;
        sum += gv * gv;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        ssum[0] = t;
    }
    __syncthreads();
    float inv = rsqrtf(ssum[0] / (float)n + eps);
    for (u32 d = tid; d < n; d += 256u) {
        u64 off = (u64)s * n + d;
        nrm[off] = gated[off] * inv * norm_w[off];
    }
}

// li -> lo = silu(li*inv) for the low-rank rows, inj = li*inv for the last `n_inj` rows.
extern "C" __global__ __launch_bounds__(256)
void hc_lo_f32(
    const float* __restrict__ li,
    float* __restrict__ lo,
    float* __restrict__ inj,
    u32 n_lo,
    u32 n_inj,
    float inv
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 total = n_lo + n_inj;
    if (i >= total) return;
    float v = li[i] * inv;
    if (i < n_lo) lo[i] = v / (1.0f + __expf(-v));
    else inj[i - n_lo] = v;
}

// mixed[d] = inv * sum_s xn[s*n+d] * sigmoid(gate[s*n+d]).
extern "C" __global__ __launch_bounds__(256)
void hc_gate_mix_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    u32 n,
    u32 streams,
    float inv
) {
    u32 d = blockIdx.x * 256u + threadIdx.x;
    if (d >= n) return;
    float acc = 0.0f;
    for (u32 s = 0; s < streams; s++) {
        u64 off = (u64)s * n + d;
        acc += xn[off] * (1.0f / (1.0f + __expf(-gate[off])));
    }
    mixed[d] = acc * inv;
}

// res[s*n+d] += block[d] * 2*sigmoid(inject[s]).
extern "C" __global__ __launch_bounds__(256)
void hc_combine_f32(
    float* __restrict__ res,
    const float* __restrict__ block,
    const float* __restrict__ inject,
    u32 streams,
    u32 n
) {
    u32 d = blockIdx.x * 256u + threadIdx.x;
    if (d >= n) return;
    float b = block[d];
    for (u32 s = 0; s < streams; s++) {
        float w = 2.0f / (1.0f + __expf(-inject[s]));
        res[(u64)s * n + d] += b * w;
    }
}

// Appends one position's K/V row to the per-layer cache (layout [pos][n_kv_heads][head_dim]).
extern "C" __global__ __launch_bounds__(256)
void qwen4_kv_write_pos_f32(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ kc,
    float* __restrict__ vc,
    u32 pos,
    u32 nkv,
    u32 hd
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 total = nkv * hd;
    if (i >= total) return;
    u64 off = (u64)pos * nkv * hd + i;
    kc[off] = k[i];
    vc[off] = v[i];
}

// Dense single-token GQA attention over the cache positions 0..=pos. One block per query head;
// threads first score a subset of positions, then each thread owns one output dimension.
extern "C" __global__ __launch_bounds__(256)
void qwen4_attention_dense_f32(
    const float* __restrict__ q,
    const float* __restrict__ kc,
    const float* __restrict__ vc,
    float* __restrict__ out,
    u32 pos,
    u32 nh,
    u32 nkv,
    u32 hd,
    float scale
) {
    extern __shared__ float sc[];
    u32 h = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 n = pos + 1u;
    u32 kvh = h / (nh / nkv);
    const float* qh = q + (u64)h * hd;
    for (u32 t = tid; t < n; t += 256u) {
        const float* k = kc + ((u64)t * nkv + kvh) * hd;
        float s = 0.0f;
        for (u32 d = 0; d < hd; d++) s = __fmaf_rn(qh[d], k[d], s);
        sc[t] = s * scale;
    }
    __syncthreads();
    if (tid == 0u) {
        float mx = -1.0e30f;
        for (u32 t = 0; t < n; t++) mx = fmaxf(mx, sc[t]);
        float sum = 0.0f;
        for (u32 t = 0; t < n; t++) {
            float e = __expf(sc[t] - mx);
            sc[t] = e;
            sum += e;
        }
        if (sum > 0.0f) {
            for (u32 t = 0; t < n; t++) sc[t] /= sum;
        }
    }
    __syncthreads();
    if (tid < hd) {
        float acc = 0.0f;
        for (u32 t = 0; t < n; t++) {
            const float* v = vc + ((u64)t * nkv + kvh) * hd;
            acc = __fmaf_rn(sc[t], v[tid], acc);
        }
        out[(u64)h * hd + tid] = acc;
    }
}

// Split-half RoPE whose position is read from a device buffer, so the graph can be captured
// once and replayed for every position.
extern "C" __global__ __launch_bounds__(32)
void qwen4_rope_pos_f32(
    float* __restrict__ x,
    const u32* __restrict__ pos_buf,
    u32 n_heads,
    u32 head_dim,
    u32 n_rot,
    float rope_base
) {
    u32 h = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 half = n_rot >> 1;
    float pos = (float)pos_buf[0];
    for (u32 j = tid; j < half; j += 32u) {
        float freq = powf(rope_base, -(2.0f * (float)j) / (float)n_rot);
        float s, c;
        sincosf(pos * freq, &s, &c);
        u64 base = (u64)h * head_dim;
        float x0 = x[base + j];
        float x1 = x[base + j + half];
        x[base + j] = x0 * c - x1 * s;
        x[base + j + half] = x0 * s + x1 * c;
    }
}

extern "C" __global__ __launch_bounds__(256)
void qwen4_kv_write_pos_buf_f32(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ kc,
    float* __restrict__ vc,
    const u32* __restrict__ pos_buf,
    u32 nkv,
    u32 hd
) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    u32 total = nkv * hd;
    if (i >= total) return;
    u32 pos = pos_buf[0];
    u64 off = (u64)pos * nkv * hd + i;
    kc[off] = k[i];
    vc[off] = v[i];
}

extern "C" __global__ __launch_bounds__(256)
void qwen4_attention_dense_pos_buf_f32(
    const float* __restrict__ q,
    const float* __restrict__ kc,
    const float* __restrict__ vc,
    float* __restrict__ out,
    const u32* __restrict__ pos_buf,
    u32 nh,
    u32 nkv,
    u32 hd,
    float scale
) {
    extern __shared__ float sc[];
    u32 h = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 n = pos_buf[0] + 1u;
    u32 kvh = h / (nh / nkv);
    const float* qh = q + (u64)h * hd;
    for (u32 t = tid; t < n; t += 256u) {
        const float* k = kc + ((u64)t * nkv + kvh) * hd;
        float s = 0.0f;
        for (u32 d = 0; d < hd; d++) s = __fmaf_rn(qh[d], k[d], s);
        sc[t] = s * scale;
    }
    __syncthreads();
    if (tid == 0u) {
        float mx = -1.0e30f;
        for (u32 t = 0; t < n; t++) mx = fmaxf(mx, sc[t]);
        float sum = 0.0f;
        for (u32 t = 0; t < n; t++) {
            float e = __expf(sc[t] - mx);
            sc[t] = e;
            sum += e;
        }
        if (sum > 0.0f) {
            for (u32 t = 0; t < n; t++) sc[t] /= sum;
        }
    }
    __syncthreads();
    if (tid < hd) {
        float acc = 0.0f;
        for (u32 t = 0; t < n; t++) {
            const float* v = vc + ((u64)t * nkv + kvh) * hd;
            acc = __fmaf_rn(sc[t], v[tid], acc);
        }
        out[(u64)h * hd + tid] = acc;
    }
}

// PLE gate: per stream, gate = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6))) with
// sc = dot(keyn_s, qn_s) / sqrt(n); output g[s*n+d] = value[d] * gate.
extern "C" __global__ __launch_bounds__(256)
void ple_gate_f32(
    const float* __restrict__ keyn,
    const float* __restrict__ qn,
    const float* __restrict__ value,
    float* __restrict__ out,
    u32 n,
    u32 streams
) {
    __shared__ float ssum[8];
    __shared__ float sgate;
    u32 s = blockIdx.x;
    u32 tid = threadIdx.x;
    float dot = 0.0f;
    for (u32 d = tid; d < n; d += 256u) {
        u64 off = (u64)s * n + d;
        dot = __fmaf_rn(keyn[off], qn[off], dot);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        float sc = t / sqrtf((float)n);
        float mag = sqrtf(fmaxf(fabsf(sc), 1.0e-6f));
        float sg = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 1.0f);
        sgate = 1.0f / (1.0f + __expf(-(sg * mag)));
    }
    __syncthreads();
    for (u32 d = tid; d < n; d += 256u) {
        out[(u64)s * n + d] = value[d] * sgate;
    }
}

// PLE dilated depthwise conv + residual add, and history shift, one thread per channel.
extern "C" __global__ __launch_bounds__(256)
void ple_conv_f32(
    float* __restrict__ hist,
    const float* __restrict__ nrm,
    const float* __restrict__ conv_w,
    const float* __restrict__ gated,
    float* __restrict__ res,
    u32 ch,
    u32 kern,
    u32 dil
) {
    u32 c = blockIdx.x * 256u + threadIdx.x;
    if (c >= ch) return;
    u32 hl = (kern - 1u) * dil;
    float conv = 0.0f;
    for (u32 k = 0; k < kern; k++) {
        u32 back = (kern - 1u - k) * dil;
        float x = (back == 0u) ? nrm[c] : hist[(u64)(hl - back) * ch + c];
        conv = __fmaf_rn(conv_w[(u64)c * kern + k], x, conv);
    }
    float out = conv / (1.0f + __expf(-conv));
    res[c] += gated[c] + out;
    for (u32 r = 0; r + 1u < hl; r++) hist[(u64)r * ch + c] = hist[(u64)(r + 1u) * ch + c];
    hist[(u64)(hl - 1u) * ch + c] = nrm[c];
}

// Dot product of two length-n float vectors, result written to out[0].
extern "C" __global__ __launch_bounds__(256)
void qwen4_dot_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    u32 n
) {
    __shared__ float ssum[8];
    u32 tid = threadIdx.x;
    float sum = 0.0f;
    for (u32 i = tid; i < n; i += 256u) sum = __fmaf_rn(a[i], b[i], sum);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        out[0] = t;
    }
}

// Qwen4's gated RMSNorm: per-head RMSNorm with a sigmoid output gate (Qwen3.5 uses silu).
extern "C" __global__ __launch_bounds__(256)
void gated_rms_norm_sigmoid_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ z,
    float* __restrict__ o,
    u32 n_heads,
    u32 head_dim,
    float eps
) {
    __shared__ float ssum[8];
    u32 h = blockIdx.x;
    u32 tid = threadIdx.x;
    float sum = 0.0f;
    for (u32 d = tid; d < head_dim; d += 256u) {
        float v = x[(u64)h * head_dim + d];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31u) == 0u) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += ssum[i];
        ssum[0] = t;
    }
    __syncthreads();
    float inv = rsqrtf(ssum[0] / (float)head_dim + eps);
    for (u32 d = tid; d < head_dim; d += 256u) {
        u64 off = (u64)h * head_dim + d;
        float s = 1.0f / (1.0f + __expf(-z[off]));
        o[off] = x[off] * inv * w[d] * s;
    }
}

"#;

pub struct HipQwen4Ops {
    _module: Arc<HipModule>,
    rms_norm_groups_f32: HipFunction,
    rms_norm_groups2_f32: HipFunction,
    ple_gate_norm_f32: HipFunction,
    hc_lo_f32: HipFunction,
    hc_gate_mix_f32: HipFunction,
    hc_combine_f32: HipFunction,
    gated_rms_norm_sigmoid_f32: HipFunction,
    qwen4_kv_write_pos_f32: HipFunction,
    qwen4_attention_dense_f32: HipFunction,
    qwen4_dot_f32: HipFunction,
    ple_gate_f32: HipFunction,
    ple_conv_f32: HipFunction,
    qwen4_rope_pos_f32: HipFunction,
    qwen4_kv_write_pos_buf_f32: HipFunction,
    qwen4_attention_dense_pos_buf_f32: HipFunction,
}

impl HipQwen4Ops {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, HipError> {
        let src = crate::prelude::with_prelude(QWEN4_OPS_SRC, false);
        let module = Arc::new(ctx.compile_module(&src, "ocak_hip_qwen4_ops.hip", &[])?);
        Ok(Self {
            rms_norm_groups_f32: module.function("rms_norm_groups_f32")?,
            rms_norm_groups2_f32: module.function("rms_norm_groups2_f32")?,
            ple_gate_norm_f32: module.function("ple_gate_norm_f32")?,
            hc_lo_f32: module.function("hc_lo_f32")?,
            hc_gate_mix_f32: module.function("hc_gate_mix_f32")?,
            hc_combine_f32: module.function("hc_combine_f32")?,
            gated_rms_norm_sigmoid_f32: module.function("gated_rms_norm_sigmoid_f32")?,
            qwen4_kv_write_pos_f32: module.function("qwen4_kv_write_pos_f32")?,
            qwen4_attention_dense_f32: module.function("qwen4_attention_dense_f32")?,
            qwen4_dot_f32: module.function("qwen4_dot_f32")?,
            ple_gate_f32: module.function("ple_gate_f32")?,
            ple_conv_f32: module.function("ple_conv_f32")?,
            qwen4_rope_pos_f32: module.function("qwen4_rope_pos_f32")?,
            qwen4_kv_write_pos_buf_f32: module.function("qwen4_kv_write_pos_buf_f32")?,
            qwen4_attention_dense_pos_buf_f32: module.function("qwen4_attention_dense_pos_buf_f32")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        y: &HipBuffer,
        n: u32,
        streams: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut yp = y.as_device_ptr();
        let mut nn = n;
        let mut ss = streams;
        let mut ee = eps;
        let mut params: [*mut std::ffi::c_void; 6] = [
            &mut xp as *mut _ as *mut _,
            &mut wp as *mut _ as *mut _,
            &mut yp as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
            &mut ss as *mut _ as *mut _,
            &mut ee as *mut _ as *mut _,
        ];
        unsafe {
            self.rms_norm_groups_f32
                .launch(stream, (streams, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// Two grouped RMSNorms in one launch (bit-identical to two `rms_norm_groups` calls).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups2(
        &self,
        stream: &HipStream,
        x0: &HipBuffer,
        w0: &HipBuffer,
        y0: &HipBuffer,
        x1: &HipBuffer,
        w1: &HipBuffer,
        y1: &HipBuffer,
        n: u32,
        streams: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut x0p = x0.as_device_ptr();
        let mut w0p = w0.as_device_ptr();
        let mut y0p = y0.as_device_ptr();
        let mut x1p = x1.as_device_ptr();
        let mut w1p = w1.as_device_ptr();
        let mut y1p = y1.as_device_ptr();
        let mut nn = n;
        let mut ss = streams;
        let mut ee = eps;
        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut x0p as *mut _ as *mut _,
            &mut w0p as *mut _ as *mut _,
            &mut y0p as *mut _ as *mut _,
            &mut x1p as *mut _ as *mut _,
            &mut w1p as *mut _ as *mut _,
            &mut y1p as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
            &mut ss as *mut _ as *mut _,
            &mut ee as *mut _ as *mut _,
        ];
        unsafe {
            self.rms_norm_groups2_f32
                .launch(stream, (2u32 * streams, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    /// PLE gate + grouped RMSNorm in one launch (bit-identical to `ple_gate` then `rms_norm_groups`).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_norm(
        &self,
        stream: &HipStream,
        keyn: &HipBuffer,
        qn: &HipBuffer,
        value: &HipBuffer,
        norm_w: &HipBuffer,
        gated: &HipBuffer,
        nrm: &HipBuffer,
        n: u32,
        streams: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut kp = keyn.as_device_ptr();
        let mut qp = qn.as_device_ptr();
        let mut vp = value.as_device_ptr();
        let mut wp = norm_w.as_device_ptr();
        let mut gp = gated.as_device_ptr();
        let mut np = nrm.as_device_ptr();
        let mut nn = n;
        let mut ss = streams;
        let mut ee = eps;
        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut kp as *mut _ as *mut _,
            &mut qp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _,
            &mut wp as *mut _ as *mut _,
            &mut gp as *mut _ as *mut _,
            &mut np as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
            &mut ss as *mut _ as *mut _,
            &mut ee as *mut _ as *mut _,
        ];
        unsafe {
            self.ple_gate_norm_f32
                .launch(stream, (streams, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_lo(
        &self,
        stream: &HipStream,
        li: &HipBuffer,
        lo: &HipBuffer,
        inj: &HipBuffer,
        n_lo: u32,
        n_inj: u32,
        inv: f32,
    ) -> Result<(), HipError> {
        let mut lip = li.as_device_ptr();
        let mut lop = lo.as_device_ptr();
        let mut ijp = inj.as_device_ptr();
        let mut nl = n_lo;
        let mut ni = n_inj;
        let mut iv = inv;
        let mut params: [*mut std::ffi::c_void; 6] = [
            &mut lip as *mut _ as *mut _,
            &mut lop as *mut _ as *mut _,
            &mut ijp as *mut _ as *mut _,
            &mut nl as *mut _ as *mut _,
            &mut ni as *mut _ as *mut _,
            &mut iv as *mut _ as *mut _,
        ];
        let total = n_lo + n_inj;
        unsafe {
            self.hc_lo_f32
                .launch(stream, (total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_gate_mix(
        &self,
        stream: &HipStream,
        xn: &HipBuffer,
        gate: &HipBuffer,
        mixed: &HipBuffer,
        n: u32,
        streams: u32,
        inv: f32,
    ) -> Result<(), HipError> {
        let mut xp = xn.as_device_ptr();
        let mut gp = gate.as_device_ptr();
        let mut mp = mixed.as_device_ptr();
        let mut nn = n;
        let mut ss = streams;
        let mut iv = inv;
        let mut params: [*mut std::ffi::c_void; 6] = [
            &mut xp as *mut _ as *mut _,
            &mut gp as *mut _ as *mut _,
            &mut mp as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
            &mut ss as *mut _ as *mut _,
            &mut iv as *mut _ as *mut _,
        ];
        unsafe {
            self.hc_gate_mix_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine(
        &self,
        stream: &HipStream,
        res: &HipBuffer,
        block: &HipBuffer,
        inject: &HipBuffer,
        streams: u32,
        n: u32,
    ) -> Result<(), HipError> {
        let mut rp = res.as_device_ptr();
        let mut bp = block.as_device_ptr();
        let mut ip = inject.as_device_ptr();
        let mut ss = streams;
        let mut nn = n;
        let mut params: [*mut std::ffi::c_void; 5] = [
            &mut rp as *mut _ as *mut _,
            &mut bp as *mut _ as *mut _,
            &mut ip as *mut _ as *mut _,
            &mut ss as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
        ];
        unsafe {
            self.hc_combine_f32
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_pos(
        &self,
        stream: &HipStream,
        k: &HipBuffer,
        v: &HipBuffer,
        kc: &HipBuffer,
        vc: &HipBuffer,
        pos: u32,
        nkv: u32,
        hd: u32,
    ) -> Result<(), HipError> {
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut kcp = kc.as_device_ptr();
        let mut vcp = vc.as_device_ptr();
        let mut p = pos;
        let mut n = nkv;
        let mut h = hd;
        let mut params: [*mut std::ffi::c_void; 7] = [
            &mut kp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _,
            &mut kcp as *mut _ as *mut _,
            &mut vcp as *mut _ as *mut _,
            &mut p as *mut _ as *mut _,
            &mut n as *mut _ as *mut _,
            &mut h as *mut _ as *mut _,
        ];
        let total = nkv * hd;
        unsafe {
            self.qwen4_kv_write_pos_f32
                .launch(stream, (total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_dense(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kc: &HipBuffer,
        vc: &HipBuffer,
        out: &HipBuffer,
        pos: u32,
        nh: u32,
        nkv: u32,
        hd: u32,
        scale: f32,
    ) -> Result<(), HipError> {
        if nh == 0 || nkv == 0 || !nh.is_multiple_of(nkv) || hd > 256 || pos > 8191 {
            return Err(HipError::InvalidArg(format!(
                "qwen4 attention invalid geometry nh={nh} nkv={nkv} hd={hd} pos={pos}"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kcp = kc.as_device_ptr();
        let mut vcp = vc.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut p = pos;
        let mut n = nh;
        let mut nk = nkv;
        let mut h = hd;
        let mut sc = scale;
        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut qp as *mut _ as *mut _,
            &mut kcp as *mut _ as *mut _,
            &mut vcp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _,
            &mut p as *mut _ as *mut _,
            &mut n as *mut _ as *mut _,
            &mut nk as *mut _ as *mut _,
            &mut h as *mut _ as *mut _,
            &mut sc as *mut _ as *mut _,
        ];
        let shared = ((pos + 1) * 4 + 15) & !15u32;
        unsafe {
            self.qwen4_attention_dense_f32
                .launch(stream, (nh, 1, 1), (256, 1, 1), shared, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate(
        &self,
        stream: &HipStream,
        keyn: &HipBuffer,
        qn: &HipBuffer,
        value: &HipBuffer,
        out: &HipBuffer,
        n: u32,
        streams: u32,
    ) -> Result<(), HipError> {
        let mut kp = keyn.as_device_ptr();
        let mut qp = qn.as_device_ptr();
        let mut vp = value.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nn = n;
        let mut ss = streams;
        let mut params: [*mut std::ffi::c_void; 6] = [
            &mut kp as *mut _ as *mut _,
            &mut qp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
            &mut ss as *mut _ as *mut _,
        ];
        unsafe { self.ple_gate_f32.launch(stream, (streams, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        stream: &HipStream,
        hist: &HipBuffer,
        nrm: &HipBuffer,
        conv_w: &HipBuffer,
        gated: &HipBuffer,
        res: &HipBuffer,
        ch: u32,
        kern: u32,
        dil: u32,
    ) -> Result<(), HipError> {
        let mut hp = hist.as_device_ptr();
        let mut np = nrm.as_device_ptr();
        let mut wp = conv_w.as_device_ptr();
        let mut gp = gated.as_device_ptr();
        let mut rp = res.as_device_ptr();
        let mut c = ch;
        let mut k = kern;
        let mut d = dil;
        let mut params: [*mut std::ffi::c_void; 8] = [
            &mut hp as *mut _ as *mut _,
            &mut np as *mut _ as *mut _,
            &mut wp as *mut _ as *mut _,
            &mut gp as *mut _ as *mut _,
            &mut rp as *mut _ as *mut _,
            &mut c as *mut _ as *mut _,
            &mut k as *mut _ as *mut _,
            &mut d as *mut _ as *mut _,
        ];
        unsafe {
            self.ple_conv_f32
                .launch(stream, (ch.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_pos(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        pos_buf: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        rope_base: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut pp = pos_buf.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut nr = n_rot;
        let mut rb = rope_base;
        let mut params: [*mut std::ffi::c_void; 6] = [
            &mut xp as *mut _ as *mut _,
            &mut pp as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _,
            &mut hd as *mut _ as *mut _,
            &mut nr as *mut _ as *mut _,
            &mut rb as *mut _ as *mut _,
        ];
        unsafe { self.qwen4_rope_pos_f32.launch(stream, (n_heads, 1, 1), (32, 1, 1), 0, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_pos_buf(
        &self,
        stream: &HipStream,
        k: &HipBuffer,
        v: &HipBuffer,
        kc: &HipBuffer,
        vc: &HipBuffer,
        pos_buf: &HipBuffer,
        nkv: u32,
        hd: u32,
    ) -> Result<(), HipError> {
        let mut kp = k.as_device_ptr();
        let mut vp = v.as_device_ptr();
        let mut kcp = kc.as_device_ptr();
        let mut vcp = vc.as_device_ptr();
        let mut pp = pos_buf.as_device_ptr();
        let mut n = nkv;
        let mut h = hd;
        let mut params: [*mut std::ffi::c_void; 7] = [
            &mut kp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _,
            &mut kcp as *mut _ as *mut _,
            &mut vcp as *mut _ as *mut _,
            &mut pp as *mut _ as *mut _,
            &mut n as *mut _ as *mut _,
            &mut h as *mut _ as *mut _,
        ];
        let total = nkv * hd;
        unsafe {
            self.qwen4_kv_write_pos_buf_f32
                .launch(stream, (total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_dense_pos_buf(
        &self,
        stream: &HipStream,
        q: &HipBuffer,
        kc: &HipBuffer,
        vc: &HipBuffer,
        out: &HipBuffer,
        pos_buf: &HipBuffer,
        max_ctx: u32,
        nh: u32,
        nkv: u32,
        hd: u32,
        scale: f32,
    ) -> Result<(), HipError> {
        if nh == 0 || nkv == 0 || !nh.is_multiple_of(nkv) || hd > 256 || max_ctx > 8192 {
            return Err(HipError::InvalidArg(format!(
                "qwen4 attention invalid geometry nh={nh} nkv={nkv} hd={hd} max_ctx={max_ctx}"
            )));
        }
        let mut qp = q.as_device_ptr();
        let mut kcp = kc.as_device_ptr();
        let mut vcp = vc.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut pp = pos_buf.as_device_ptr();
        let mut n = nh;
        let mut nk = nkv;
        let mut h = hd;
        let mut sc = scale;
        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut qp as *mut _ as *mut _,
            &mut kcp as *mut _ as *mut _,
            &mut vcp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _,
            &mut pp as *mut _ as *mut _,
            &mut n as *mut _ as *mut _,
            &mut nk as *mut _ as *mut _,
            &mut h as *mut _ as *mut _,
            &mut sc as *mut _ as *mut _,
        ];
        let shared = ((max_ctx * 4) + 15) & !15u32;
        unsafe {
            self.qwen4_attention_dense_pos_buf_f32
                .launch(stream, (nh, 1, 1), (256, 1, 1), shared, &mut params)
        }
    }

    pub fn dot_f32(&self, stream: &HipStream, a: &HipBuffer, b: &HipBuffer, out: &HipBuffer, n: u32) -> Result<(), HipError> {
        let mut ap = a.as_device_ptr();
        let mut bp = b.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nn = n;
        let mut params: [*mut std::ffi::c_void; 4] = [
            &mut ap as *mut _ as *mut _,
            &mut bp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _,
            &mut nn as *mut _ as *mut _,
        ];
        unsafe { self.qwen4_dot_f32.launch(stream, (1, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_rms_norm_sigmoid(
        &self,
        stream: &HipStream,
        x: &HipBuffer,
        w: &HipBuffer,
        z: &HipBuffer,
        o: &HipBuffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut xp = x.as_device_ptr();
        let mut wp = w.as_device_ptr();
        let mut zp = z.as_device_ptr();
        let mut op = o.as_device_ptr();
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut ee = eps;
        let mut params: [*mut std::ffi::c_void; 7] = [
            &mut xp as *mut _ as *mut _,
            &mut wp as *mut _ as *mut _,
            &mut zp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _,
            &mut hd as *mut _ as *mut _,
            &mut ee as *mut _ as *mut _,
        ];
        unsafe {
            self.gated_rms_norm_sigmoid_f32
                .launch(stream, (n_heads, 1, 1), (256, 1, 1), 0, &mut params)
        }
    }
}
