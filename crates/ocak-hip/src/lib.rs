//! Dynamic `dlopen` AMD HIP runtime (`libamdhip64.so`) + `libhiprtc.so` JIT compiler.
//! Builds cleanly with zero ROCm SDK installed; lights up automatically when ROCm is present.
pub mod audit;
pub mod dense_ops;
pub mod ffi;
pub mod hybrid_ops;
pub mod iq_kernels;
pub mod kernels;
mod libpath;
pub mod moe_ops;
pub mod prelude;
pub mod qwen4_ops;
pub mod rtc;
pub mod runtime;

pub use dense_ops::HipDenseOps;
pub use ffi::{DeviceInfo, HipError, HipStatus, MemcpyKind, HIP_MEMCPY_D2D, HIP_MEMCPY_D2H, HIP_MEMCPY_H2D, HIP_MEMCPY_H2H};
pub use hybrid_ops::HipHybridOps;
pub use iq_kernels::HipIqKernels;
pub use kernels::{HipKernels, HipWType};
pub use moe_ops::{HipMoeOps, INK_ATTN_PART_FLOATS_PER_HEAD};
pub use qwen4_ops::HipQwen4Ops;
pub use rtc::{fast_math_enabled, Hiprtc};
pub use runtime::{set_preferred_gpu, HipBuffer, HipContext, HipEvent, HipFunction, HipGraphExec, HipModule, HipPinnedBuffer, HipStream};

use std::ffi::c_int;
use std::sync::Arc;

/// Lightweight probe entry point (kept compatible with earlier `ocak-hip` API).
pub struct HipRuntime {
    api: Arc<ffi::HipApi>,
}

impl HipRuntime {
    pub fn load() -> Result<Self, HipError> {
        Ok(Self { api: ffi::HipApi::load()? })
    }

    pub fn probe() -> HipStatus {
        match Self::load() {
            Ok(rt) => HipStatus {
                available: true,
                library: Some(rt.api.library_name.clone()),
                device_count: rt.device_count().unwrap_or(0),
            },
            Err(_) => HipStatus {
                available: false,
                library: None,
                device_count: 0,
            },
        }
    }

    pub fn device_count(&self) -> Result<i32, HipError> {
        let mut n: c_int = 0;
        self.api.check(unsafe { (self.api.get_device_count)(&mut n) })?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use ocak_gguf::GgmlType;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
        }
    }

    fn rand_weights(ty: GgmlType, k: usize, m: usize, rng: &mut Lcg) -> Vec<u8> {
        let (be, bb) = ty.block().unwrap();
        let mut v: Vec<u8> = (0..(k / be * m * bb)).map(|_| rng.next() as u8).collect();
        match ty {
            GgmlType::F32 => {
                for c in v.chunks_exact_mut(4) {
                    c.copy_from_slice(&(rng.f() * 0.5).to_le_bytes());
                }
            }
            GgmlType::F16 => {
                for c in v.chunks_exact_mut(2) {
                    c.copy_from_slice(&f16::from_f32(rng.f() * 0.5).to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for c in v.chunks_exact_mut(2) {
                    let bits = (rng.f() * 0.5).to_bits();
                    c.copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
                }
            }
            GgmlType::NVFP4 => {
                for blk in v.chunks_exact_mut(bb) {
                    for b in &mut blk[..4] {
                        // Valid ue4m3 scale in [0x10..0x4F] (small positive exponents, no NaN/zero)
                        *b = 0x18 + (rng.next() % 0x28) as u8;
                    }
                }
            }
            GgmlType::PTQ1_0 => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[26..28].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::Q6K => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[208..210].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::Q2K => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[80..82].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                    blk[82..84].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::Q3K => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[108..110].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::IQ1S
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ4NL
            | GgmlType::IQ4XS => {
                for blk in v.chunks_exact_mut(bb) {
                    blk[0..2].copy_from_slice(&f16::from_f32(rng.f() * 0.05).to_le_bytes());
                }
            }
            GgmlType::IQ1M => {
                for blk in v.chunks_exact_mut(bb) {
                    let d = f16::from_f32(rng.f() * 0.05).to_bits();
                    for s in 0..4 {
                        let lo = (rng.next() as u16) & 0x0FFF;
                        let hi = ((d >> (4 * s)) & 0xF) << 12;
                        blk[48 + 2 * s..50 + 2 * s].copy_from_slice(&(lo | hi).to_le_bytes());
                    }
                }
            }
            _ => unreachable!(),
        }
        v
    }

    fn try_ctx() -> Option<((), std::sync::Arc<HipContext>)> {
        match HipContext::new(0) {
            Ok(c) => Some(((), c)),
            Err(HipError::Unavailable) => None,
            Err(e) => panic!("HIP init failed: {e}"),
        }
    }

    #[test]
    fn probe_reports_cleanly_without_rocm() {
        let st = HipRuntime::probe();
        assert!(st.device_count >= 0);
    }

    #[test]
    fn hip_device_info_and_memory_roundtrip() {
        let Some((_g, ctx)) = try_ctx() else { return };
        assert!(!ctx.info.name.is_empty());
        assert!(ctx.info.cu_count > 0);
        assert!(ctx.info.warp_size == 32 || ctx.info.warp_size == 64);
        assert!(ctx.info.total_vram_bytes > 0);

        let stream = ctx.create_stream().unwrap();
        let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25).collect();
        let buf = ctx.buffer_from_slice(&data).unwrap();
        let mut out = vec![0f32; 1024];
        buf.download(bytemuck::cast_slice_mut(&mut out)).unwrap();
        assert_eq!(data, out);

        // Pinned async roundtrip
        let mut pinned_in = ctx.alloc_pinned(data.len() * 4).unwrap();
        pinned_in.as_mut_slice().copy_from_slice(bytemuck::cast_slice(&data));
        let mut pinned_out = ctx.alloc_pinned(data.len() * 4).unwrap();
        buf.zero_async(&stream).unwrap();
        unsafe {
            buf.upload_pinned_async(0, &pinned_in, data.len() * 4, &stream).unwrap();
            buf.download_pinned_async(0, &mut pinned_out, data.len() * 4, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(pinned_out.as_slice(), bytemuck::cast_slice(&data));
    }

    #[test]
    fn wave32_sum_reduces_every_lane_identically() {
        let Some((_g, ctx)) = try_ctx() else { return };
        if ctx.info.warp_size != 32 {
            return;
        }
        let src = format!(
            "{}\nextern \"C\" __global__ void wsum(const float* x, float* y) {{ y[blockIdx.x * 32 + threadIdx.x] = wave32_sum_f32(x[blockIdx.x * 32 + threadIdx.x]); }}",
            crate::prelude::HIP_PRELUDE
        );
        let module = std::sync::Arc::new(ctx.compile_module(&src, "wsum_test", &[]).unwrap());
        let f = module.function("wsum").unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(4242);
        let waves = 64usize;
        let x: Vec<f32> = (0..waves * 32).map(|_| rng.f() * 100.0).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let by = ctx.alloc_buffer(x.len() * 4).unwrap();
        let (mut xp, mut yp) = (bx.as_device_ptr(), by.as_device_ptr());
        let mut params: [*mut std::ffi::c_void; 2] = [
            &mut xp as *mut _ as *mut std::ffi::c_void,
            &mut yp as *mut _ as *mut std::ffi::c_void,
        ];
        unsafe { f.launch(&stream, (waves as u32, 1, 1), (32, 1, 1), 0, &mut params).unwrap() };
        stream.synchronize().unwrap();
        let mut y = vec![0f32; x.len()];
        by.download(bytemuck::cast_slice_mut(&mut y)).unwrap();
        for w in 0..waves {
            let want: f64 = x[w * 32..(w + 1) * 32].iter().map(|&v| v as f64).sum();
            let lanes = &y[w * 32..(w + 1) * 32];
            for (l, &v) in lanes.iter().enumerate() {
                assert_eq!(v.to_bits(), lanes[0].to_bits(), "wave {w} lane {l} differs from lane 0");
            }
            assert!(
                (lanes[0] as f64 - want).abs() < 1e-3 * (1.0 + want.abs()),
                "wave {w}: got {} want {want}",
                lanes[0]
            );
        }
    }

    #[test]
    fn hip_rms_norm_matches_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(999);
        let n = 512usize;
        let x: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let mut y_cpu = vec![0f32; n];
        ocak_cpu::ops::rms_norm(&x, &w, &mut y_cpu, 1e-5);

        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let by = ctx.alloc_buffer(n * 4).unwrap();
        kernels.rms_norm(&stream, &bx, &bw, &by, n as u32, 1, 1e-5).unwrap();
        stream.synchronize().unwrap();

        let mut y_gpu = vec![0f32; n];
        by.download(bytemuck::cast_slice_mut(&mut y_gpu)).unwrap();
        for i in 0..n {
            assert!((y_cpu[i] - y_gpu[i]).abs() < 1e-4, "rms[{i}]: cpu={} gpu={}", y_cpu[i], y_gpu[i]);
        }
    }

    #[test]
    fn hip_qmv_and_qmm_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let kernels = HipKernels::compile(&ctx).unwrap();
        let iq_kernels = HipIqKernels::compile(&ctx).unwrap();
        let iq_tbl = ctx.buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table()).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(1337);

        for (ty, hty) in [
            (GgmlType::F32, HipWType::F32),
            (GgmlType::F16, HipWType::F16),
            (GgmlType::BF16, HipWType::BF16),
            (GgmlType::NVFP4, HipWType::NVFP4),
            (GgmlType::Q4_0, HipWType::Q4_0),
            (GgmlType::Q4_1, HipWType::Q4_1),
            (GgmlType::Q5_0, HipWType::Q5_0),
            (GgmlType::Q5_1, HipWType::Q5_1),
            (GgmlType::Q8_0, HipWType::Q8_0),
            (GgmlType::Q4K, HipWType::Q4K),
            (GgmlType::Q5K, HipWType::Q5K),
            (GgmlType::Q6K, HipWType::Q6K),
            (GgmlType::Q2K, HipWType::Q2K),
            (GgmlType::Q3K, HipWType::Q3K),
            (GgmlType::IQ1S, HipWType::IQ1S),
            (GgmlType::IQ1M, HipWType::IQ1M),
            (GgmlType::IQ2XXS, HipWType::IQ2XXS),
            (GgmlType::IQ2XS, HipWType::IQ2XS),
            (GgmlType::IQ2S, HipWType::IQ2S),
            (GgmlType::IQ3XXS, HipWType::IQ3XXS),
            (GgmlType::IQ2XXS, HipWType::IQ2XXS),
            (GgmlType::IQ2XS, HipWType::IQ2XS),
            (GgmlType::IQ2S, HipWType::IQ2S),
            (GgmlType::IQ3S, HipWType::IQ3S),
            (GgmlType::IQ4NL, HipWType::IQ4NL),
            (GgmlType::IQ4XS, HipWType::IQ4XS),
        ] {
            let (k, m, batch) = (512usize, 70usize, 37usize);
            let w = rand_weights(ty, k, m, &mut rng);
            let x: Vec<f32> = (0..batch * k).map(|_| rng.f()).collect();

            let mut y_cpu = vec![0f32; batch * m];
            let rb = ty.row_bytes(k).unwrap();
            let mut row_f32 = vec![0f32; k];
            for r in 0..m {
                ocak_gguf::quant::dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut row_f32, k);
                for b in 0..batch {
                    let xr = &x[b * k..(b + 1) * k];
                    let mut sum = 0.0f32;
                    for i in 0..k {
                        sum += row_f32[i] * xr[i];
                    }
                    y_cpu[b * m + r] = sum;
                }
            }

            let bw = ctx.buffer_from_slice(&w).unwrap();
            let bx = ctx.buffer_from_slice(&x).unwrap();
            let n_blocks = (batch * k / 32) as u32;
            let bxq = ctx.alloc_buffer(batch * k).unwrap();
            let bxsc = ctx.alloc_buffer(n_blocks as usize * 16).unwrap();
            let by = ctx.alloc_buffer(batch * m * 4).unwrap();
            let bsplit = ctx.alloc_buffer(batch * m * 4 * 4).unwrap();

            if hty.uses_q8_act() {
                kernels.quant_q8(&stream, &bx, &bxq, &bxsc, n_blocks).unwrap();
            }

            let scale = y_cpu.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);

            // 1a) Specialized batch = 1 decode qmv1
            if hty.is_iq() {
                iq_kernels
                    .qmv(hty, &stream, &bw, &bxq, &bxsc, &by, &iq_tbl, k as u32, m as u32, 1)
                    .unwrap();
            } else {
                kernels
                    .qmv(hty, &stream, &bw, &bx, &bxq, &bxsc, &by, k as u32, m as u32, 1)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut y_dec1 = vec![0f32; m];
            by.download_at(0, bytemuck::cast_slice_mut(&mut y_dec1)).unwrap();
            for i in 0..m {
                let err = (y_cpu[i] - y_dec1[i]).abs();
                assert!(
                    err <= 2e-2 * scale,
                    "qmv1 {ty:?}[{i}]: cpu={} gpu={} err={err} scale={scale}",
                    y_cpu[i],
                    y_dec1[i]
                );
            }

            // 1b) Decode qmv for batch = 3
            let b_dec = 3u32;
            if hty.is_iq() {
                iq_kernels
                    .qmv(hty, &stream, &bw, &bxq, &bxsc, &by, &iq_tbl, k as u32, m as u32, b_dec)
                    .unwrap();
            } else {
                kernels
                    .qmv(hty, &stream, &bw, &bx, &bxq, &bxsc, &by, k as u32, m as u32, b_dec)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut y_dec = vec![0f32; b_dec as usize * m];
            by.download_at(0, bytemuck::cast_slice_mut(&mut y_dec)).unwrap();
            let mut sum_err = 0f64;
            for i in 0..y_dec.len() {
                let err = (y_cpu[i] - y_dec[i]).abs();
                sum_err += err as f64;
                assert!(
                    err <= 2e-2 * scale,
                    "qmv {ty:?}[{i}]: cpu={} gpu={} err={err} scale={scale}",
                    y_cpu[i],
                    y_dec[i]
                );
            }
            let mean = sum_err / y_dec.len() as f64;
            assert!(mean <= 3e-3 * scale as f64, "qmv {ty:?}: mean err {mean} (scale {scale})");

            // 1c) Float weights, 4..=8 rows: the unrolled kernels give the generic kernel's bits.
            if matches!(hty, HipWType::F32 | HipWType::F16 | HipWType::BF16) {
                for b in 4..=8u32 {
                    let (ya, yb) = (
                        ctx.alloc_buffer(b as usize * m * 4).unwrap(),
                        ctx.alloc_buffer(b as usize * m * 4).unwrap(),
                    );
                    kernels
                        .qmv(hty, &stream, &bw, &bx, &bxq, &bxsc, &ya, k as u32, m as u32, b)
                        .unwrap();
                    kernels
                        .qmv_float_reference(hty, &stream, &bw, &bx, &yb, k as u32, m as u32, b)
                        .unwrap();
                    stream.synchronize().unwrap();
                    let (mut va, mut vb) = (vec![0f32; b as usize * m], vec![0f32; b as usize * m]);
                    ya.download_at(0, bytemuck::cast_slice_mut(&mut va)).unwrap();
                    yb.download_at(0, bytemuck::cast_slice_mut(&mut vb)).unwrap();
                    assert!(
                        va.iter().zip(&vb).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{ty:?} batch {b}: differs from the generic kernel"
                    );
                    for i in 0..va.len() {
                        assert!((y_cpu[i] - va[i]).abs() <= 2e-2 * scale, "{ty:?} batch {b}[{i}]");
                    }
                }
            }

            // 2) Prefill qmm (with Split-K) for full batch = 37
            if hty.is_iq() {
                iq_kernels
                    .qmm_with_split(
                        hty,
                        &stream,
                        &bw,
                        &bxq,
                        &bxsc,
                        &by,
                        &iq_tbl,
                        Some(&bsplit),
                        k as u32,
                        m as u32,
                        batch as u32,
                    )
                    .unwrap();
            } else {
                kernels
                    .qmm_with_split(
                        hty,
                        &stream,
                        &bw,
                        &bx,
                        &bxq,
                        &bxsc,
                        &by,
                        Some(&bsplit),
                        k as u32,
                        m as u32,
                        batch as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut y_mm = vec![0f32; batch * m];
            by.download(bytemuck::cast_slice_mut(&mut y_mm)).unwrap();
            let mut sum_err_mm = 0f64;
            for i in 0..y_mm.len() {
                let err = (y_cpu[i] - y_mm[i]).abs();
                sum_err_mm += err as f64;
                assert!(
                    err <= 2e-2 * scale,
                    "qmm {ty:?}[{i}]: cpu={} gpu={} err={err} scale={scale}",
                    y_cpu[i],
                    y_mm[i]
                );
            }
            let mean_mm = sum_err_mm / y_mm.len() as f64;
            assert!(mean_mm <= 3e-3 * scale as f64, "qmm {ty:?}: mean err {mean_mm} (scale {scale})");
            // qmv and qmm use the exact same activations -> should agree tightly on batch 0..3
            for i in 0..y_dec.len() {
                let err = (y_dec[i] - y_mm[i]).abs();
                assert!(err < 1e-4 * scale, "qmv vs qmm {ty:?}[{i}]: {} vs {}", y_dec[i], y_mm[i]);
            }
            for i in 0..m {
                let err = (y_dec1[i] - y_dec[i]).abs();
                assert!(err < 1e-5 * scale, "qmv1 vs qmv {ty:?}[{i}]: {} vs {}", y_dec1[i], y_dec[i]);
            }

            // 3) Opt-in GROUP256 Q4_K (rescale once per 256)
            if hty == HipWType::Q4K {
                kernels.quant_q8_g256(&stream, &bx, &bxq, &bxsc, n_blocks).unwrap();
                kernels
                    .qmm_q4_k_g256(&stream, &bw, &bxq, &bxsc, &by, k as u32, m as u32, batch as u32)
                    .unwrap();
                stream.synchronize().unwrap();
                let mut y_g256 = vec![0f32; batch * m];
                by.download(bytemuck::cast_slice_mut(&mut y_g256)).unwrap();
                let mut sum_err_g256 = 0f64;
                for i in 0..y_g256.len() {
                    let err = (y_cpu[i] - y_g256[i]).abs();
                    sum_err_g256 += err as f64;
                    assert!(
                        err <= 3e-2 * scale,
                        "qmm_g256 Q4K[{i}]: cpu={} gpu={} err={err} scale={scale}",
                        y_cpu[i],
                        y_g256[i]
                    );
                }
                let mean_g256 = sum_err_g256 / y_g256.len() as f64;
                assert!(
                    mean_g256 <= 4e-3 * scale as f64,
                    "qmm_g256 Q4K: mean err {mean_g256} (scale {scale})"
                );
            }
        }
    }

    #[test]
    fn hip_qmv1_q8_0_subwarp_matches_generic() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let kernels = HipKernels::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(7331);
        for (k, m) in [(256usize, 8192usize), (512, 2048)] {
            let w = rand_weights(GgmlType::Q8_0, k, m, &mut rng);
            let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
            let bw = ctx.buffer_from_slice(&w).unwrap();
            let bx = ctx.buffer_from_slice(&x).unwrap();
            let bxq = ctx.alloc_buffer(k).unwrap();
            let bxsc = ctx.alloc_buffer((k / 32) * 16).unwrap();
            let y_ref = ctx.alloc_buffer(m * 4).unwrap();
            let y_sw = ctx.alloc_buffer(m * 4).unwrap();
            kernels.quant_q8(&stream, &bx, &bxq, &bxsc, (k / 32) as u32).unwrap();
            kernels
                .qmv(HipWType::Q8_0, &stream, &bw, &bx, &bxq, &bxsc, &y_ref, k as u32, m as u32, 1)
                .unwrap();
            let handled = moe
                .qmv1_q8_0_subwarp(&stream, &bw, &bxq, &bxsc, &y_sw, k as u32, m as u32, HipWType::Q8_0.row_bytes(k as u32))
                .unwrap();
            assert!(handled, "k={k} should use the subwarp kernel");
            stream.synchronize().unwrap();
            let (mut a, mut b) = (vec![0f32; m], vec![0f32; m]);
            y_ref.download(bytemuck::cast_slice_mut(&mut a)).unwrap();
            y_sw.download(bytemuck::cast_slice_mut(&mut b)).unwrap();
            for i in 0..m {
                assert_eq!(
                    a[i].to_bits(),
                    b[i].to_bits(),
                    "k={k} m={m} row {i}: generic {} subwarp {}",
                    a[i],
                    b[i]
                );
            }
        }
    }

    #[test]
    fn hip_idx_pool_pos_rows_matches_pos_buf() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(4759);
        let (kpool, dim, n_blocks, rows, n_rot) = (4usize, 128usize, 8usize, 4usize, 64usize);
        let raw: Vec<f32> = (0..n_blocks * kpool * dim).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..dim).map(|_| 0.25 + rng.f().abs()).collect();
        let braw = ctx.buffer_from_slice(&raw).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let bnew = ctx.alloc_buffer(n_blocks * dim * 4).unwrap();
        let bref = ctx.alloc_buffer(n_blocks * dim * 4).unwrap();
        bnew.zero().unwrap();
        bref.zero().unwrap();
        let pos0 = 13u32;
        let bpos = ctx.buffer_from_slice(&[0u32, pos0, 0u32]).unwrap();
        let bpos_ref = ctx.buffer_from_slice(&[0u32, 15u32, 0u32]).unwrap();
        let (base, eps) = (1_000_000.0f32, 1e-6f32);
        moe.idx_pool_pos_rows(
            &stream,
            &braw,
            &bw,
            &bnew,
            &bpos,
            rows as u32,
            kpool as u32,
            dim as u32,
            n_rot as u32,
            base,
            eps,
        )
        .unwrap();
        moe.idx_pool(
            &stream,
            &braw,
            &bw,
            &bref,
            Some(&bpos_ref),
            0,
            1,
            kpool as u32,
            dim as u32,
            n_rot as u32,
            base,
            eps,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let (mut a, mut b) = (vec![0f32; n_blocks * dim], vec![0f32; n_blocks * dim]);
        bnew.download(bytemuck::cast_slice_mut(&mut a)).unwrap();
        bref.download(bytemuck::cast_slice_mut(&mut b)).unwrap();
        for i in 0..n_blocks * dim {
            assert_eq!(a[i].to_bits(), b[i].to_bits(), "pooled[{i}] differs");
        }
    }

    #[test]
    fn hip_qwen4_ffn_prep_matches_generic() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let kernels = HipKernels::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(8117);
        let (k, mr, mg, mu) = (2048usize, 256usize, 512usize, 512usize);
        let wr = rand_weights(GgmlType::F32, k, mr, &mut rng);
        let wg = rand_weights(GgmlType::Q8_0, k, mg, &mut rng);
        let wu = rand_weights(GgmlType::Q8_0, k, mu, &mut rng);
        let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
        let bwr = ctx.buffer_from_slice(&wr).unwrap();
        let bwg = ctx.buffer_from_slice(&wg).unwrap();
        let bwu = ctx.buffer_from_slice(&wu).unwrap();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bxq = ctx.alloc_buffer(k).unwrap();
        let bxsc = ctx.alloc_buffer((k / 32) * 16).unwrap();
        let (yr_ref, yg_ref, yu_ref) = (
            ctx.alloc_buffer(mr * 4).unwrap(),
            ctx.alloc_buffer(mg * 4).unwrap(),
            ctx.alloc_buffer(mu * 4).unwrap(),
        );
        let (yr_sw, yg_sw, yu_sw) = (
            ctx.alloc_buffer(mr * 4).unwrap(),
            ctx.alloc_buffer(mg * 4).unwrap(),
            ctx.alloc_buffer(mu * 4).unwrap(),
        );
        kernels.quant_q8(&stream, &bx, &bxq, &bxsc, (k / 32) as u32).unwrap();
        kernels
            .qmv(HipWType::F32, &stream, &bwr, &bx, &bxq, &bxsc, &yr_ref, k as u32, mr as u32, 1)
            .unwrap();
        kernels
            .qmv(HipWType::Q8_0, &stream, &bwg, &bx, &bxq, &bxsc, &yg_ref, k as u32, mg as u32, 1)
            .unwrap();
        kernels
            .qmv(HipWType::Q8_0, &stream, &bwu, &bx, &bxq, &bxsc, &yu_ref, k as u32, mu as u32, 1)
            .unwrap();
        let handled = moe
            .qwen4_ffn_prep(
                &stream,
                &bwr,
                &bx,
                &yr_sw,
                mr as u32,
                &bwg,
                &bwu,
                &bxq,
                &bxsc,
                &yg_sw,
                &yu_sw,
                k as u32,
                mg as u32,
                mu as u32,
                HipWType::Q8_0.row_bytes(k as u32),
            )
            .unwrap();
        assert!(handled);
        stream.synchronize().unwrap();
        for (label, a, b, len) in [
            ("router", &yr_ref, &yr_sw, mr),
            ("gate", &yg_ref, &yg_sw, mg),
            ("up", &yu_ref, &yu_sw, mu),
        ] {
            let (mut va, mut vb) = (vec![0f32; len], vec![0f32; len]);
            a.download(bytemuck::cast_slice_mut(&mut va)).unwrap();
            b.download(bytemuck::cast_slice_mut(&mut vb)).unwrap();
            for i in 0..len {
                assert_eq!(
                    va[i].to_bits(),
                    vb[i].to_bits(),
                    "{label}[{i}]: generic {} fused {}",
                    va[i],
                    vb[i]
                );
            }
        }
    }

    #[test]
    fn hip_qwen4_sh_down_dotsig_matches_generic() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let kernels = HipKernels::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(9257);
        let (k, m, ne) = (512usize, 2048usize, 2048usize);
        let wd = rand_weights(GgmlType::Q8_0, k, m, &mut rng);
        let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
        let dot_x: Vec<f32> = (0..ne).map(|_| rng.f()).collect();
        let dot_w: Vec<f32> = (0..ne).map(|_| rng.f()).collect();
        let bwd = ctx.buffer_from_slice(&wd).unwrap();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bxq = ctx.alloc_buffer(k).unwrap();
        let bxsc = ctx.alloc_buffer((k / 32) * 16).unwrap();
        let bdx = ctx.buffer_from_slice(&dot_x).unwrap();
        let bdw = ctx.buffer_from_slice(&dot_w).unwrap();
        let y_ref = ctx.alloc_buffer(m * 4).unwrap();
        let y_sw = ctx.alloc_buffer(m * 4).unwrap();
        let sg_ref = ctx.alloc_buffer(4).unwrap();
        let sg_sw = ctx.alloc_buffer(4).unwrap();
        kernels.quant_q8(&stream, &bx, &bxq, &bxsc, (k / 32) as u32).unwrap();
        kernels
            .qmv(HipWType::Q8_0, &stream, &bwd, &bx, &bxq, &bxsc, &y_ref, k as u32, m as u32, 1)
            .unwrap();
        kernels
            .dot_sig(&stream, &bdx, &bdw, &sg_ref, ne as u32, 1)
            .unwrap();
        let handled = moe
            .qwen4_sh_down_dotsig(
                &stream,
                &bwd,
                &bxq,
                &bxsc,
                &y_sw,
                k as u32,
                m as u32,
                HipWType::Q8_0.row_bytes(k as u32),
                &bdx,
                &bdw,
                &sg_sw,
                ne as u32,
            )
            .unwrap();
        assert!(handled);
        stream.synchronize().unwrap();
        let (mut a, mut b) = (vec![0f32; m], vec![0f32; m]);
        y_ref.download(bytemuck::cast_slice_mut(&mut a)).unwrap();
        y_sw.download(bytemuck::cast_slice_mut(&mut b)).unwrap();
        for i in 0..m {
            assert_eq!(a[i].to_bits(), b[i].to_bits(), "down[{i}]: generic {} fused {}", a[i], b[i]);
        }
        let (mut sa, mut sb) = ([0f32; 1], [0f32; 1]);
        sg_ref.download(bytemuck::cast_slice_mut(&mut sa)).unwrap();
        sg_sw.download(bytemuck::cast_slice_mut(&mut sb)).unwrap();
        assert_eq!(sa[0].to_bits(), sb[0].to_bits(), "sg: generic {} fused {}", sa[0], sb[0]);
    }

    #[test]
    fn hip_qwen4_ple_fusions_match_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let qops = HipQwen4Ops::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(27183);
        let (n, streams) = (2048usize, 4usize);
        let ch = n * streams;
        let mut mk = |len: usize| -> Vec<f32> { (0..len).map(|_| rng.f()).collect() };
        let (x0, w0, x1, w1, val, wn) = (mk(ch), mk(ch), mk(ch), mk(ch), mk(n), mk(ch));
        let (bx0, bw0, x1b, bw1, bval, bwn) = (
            ctx.buffer_from_slice(&x0).unwrap(),
            ctx.buffer_from_slice(&w0).unwrap(),
            ctx.buffer_from_slice(&x1).unwrap(),
            ctx.buffer_from_slice(&w1).unwrap(),
            ctx.buffer_from_slice(&val).unwrap(),
            ctx.buffer_from_slice(&wn).unwrap(),
        );
        let (y0r, y1r, gr, nr) = (
            ctx.alloc_buffer(ch * 4).unwrap(),
            ctx.alloc_buffer(ch * 4).unwrap(),
            ctx.alloc_buffer(ch * 4).unwrap(),
            ctx.alloc_buffer(ch * 4).unwrap(),
        );
        let (y0s, y1s, gs, ns) = (
            ctx.alloc_buffer(ch * 4).unwrap(),
            ctx.alloc_buffer(ch * 4).unwrap(),
            ctx.alloc_buffer(ch * 4).unwrap(),
            ctx.alloc_buffer(ch * 4).unwrap(),
        );
        let eps = 1e-6f32;
        qops.rms_norm_groups(&stream, &bx0, &bw0, &y0r, n as u32, streams as u32, eps).unwrap();
        qops.rms_norm_groups(&stream, &x1b, &bw1, &y1r, n as u32, streams as u32, eps).unwrap();
        qops.ple_gate(&stream, &y0r, &y1r, &bval, &gr, n as u32, streams as u32).unwrap();
        qops.rms_norm_groups(&stream, &gr, &bwn, &nr, n as u32, streams as u32, eps).unwrap();
        qops.rms_norm_groups2(&stream, &bx0, &bw0, &y0s, &x1b, &bw1, &y1s, n as u32, streams as u32, eps)
            .unwrap();
        qops.ple_gate_norm(&stream, &y0s, &y1s, &bval, &bwn, &gs, &ns, n as u32, streams as u32, eps)
            .unwrap();
        stream.synchronize().unwrap();
        for (label, a, b) in [
            ("keyn", &y0r, &y0s),
            ("qn", &y1r, &y1s),
            ("gated", &gr, &gs),
            ("nrm", &nr, &ns),
        ] {
            let (mut va, mut vb) = (vec![0f32; ch], vec![0f32; ch]);
            a.download(bytemuck::cast_slice_mut(&mut va)).unwrap();
            b.download(bytemuck::cast_slice_mut(&mut vb)).unwrap();
            for i in 0..ch {
                assert_eq!(
                    va[i].to_bits(),
                    vb[i].to_bits(),
                    "{label}[{i}]: unfused {} fused {}",
                    va[i],
                    vb[i]
                );
            }
        }
    }

    #[test]
    fn hip_idx_store_raw_pos_buf() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(6113);
        let (dim, rows) = (128usize, 64usize);
        let raw = ctx.alloc_buffer(rows * dim * 4).unwrap();
        raw.zero().unwrap();
        let src0: Vec<f32> = (0..dim).map(|_| rng.f()).collect();
        let src1: Vec<f32> = (0..dim).map(|_| rng.f()).collect();
        let bsrc0 = ctx.buffer_from_slice(&src0).unwrap();
        let bsrc1 = ctx.buffer_from_slice(&src1).unwrap();
        let pos = ctx.buffer_from_slice(&[0u32, 42u32, 0u32]).unwrap();
        moe.idx_store_raw(&stream, &raw, &bsrc0, &pos, dim as u32).unwrap();
        stream.synchronize().unwrap();
        pos.upload(bytemuck::cast_slice(&[0u32, 7u32, 0u32])).unwrap();
        moe.idx_store_raw(&stream, &raw, &bsrc1, &pos, dim as u32).unwrap();
        stream.synchronize().unwrap();
        let mut out = vec![0f32; rows * dim];
        raw.download(bytemuck::cast_slice_mut(&mut out)).unwrap();
        for i in 0..dim {
            assert_eq!(out[42 * dim + i].to_bits(), src0[i].to_bits());
            assert_eq!(out[7 * dim + i].to_bits(), src1[i].to_bits());
        }
        assert!(out.iter().enumerate().all(|(k, &v)| {
            let r = k / dim;
            r == 42 || r == 7 || v == 0.0
        }));
    }

    #[test]
    fn hip_dense_ops_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let ops = HipDenseOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(777);

        // 1) Embed Q4K + Q6K + IQ3S + IQ4NL + IQ4XS
        let iq_tbl = ctx.buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table()).unwrap();
        for (ty, hty) in [
            (GgmlType::Q4K, HipWType::Q4K),
            (GgmlType::Q6K, HipWType::Q6K),
            (GgmlType::IQ3S, HipWType::IQ3S),
            (GgmlType::IQ4NL, HipWType::IQ4NL),
            (GgmlType::IQ4XS, HipWType::IQ4XS),
        ] {
            let w = rand_weights(ty, 512, 5, &mut rng);
            let bw = ctx.buffer_from_slice(&w).unwrap();
            let bo = ctx.alloc_buffer(512 * 4).unwrap();
            ops.embed_token(&stream, &bw, hty, Some(&iq_tbl), &bo, 3, 512).unwrap();
            stream.synchronize().unwrap();
            let mut e_gpu = vec![0f32; 512];
            bo.download(bytemuck::cast_slice_mut(&mut e_gpu)).unwrap();
            let rb = hty.row_bytes(512) as usize;
            let mut e_cpu = vec![0f32; 512];
            ocak_gguf::quant::dequantize_row(ty, &w[3 * rb..4 * rb], &mut e_cpu, 512);
            for i in 0..512 {
                assert!((e_cpu[i] - e_gpu[i]).abs() < 1e-4, "embed {ty:?}[{i}]");
            }
        }

        // 2) Paged FP16 kv_write + attention (non-identity page table [5, 2, 9], pos=37)
        let (nh, nkv, hd, pos) = (16usize, 4usize, 64usize, 37usize);
        let kv_dim = nkv * hd;
        let n_pages = 12usize;
        let pt = vec![5u32, 2, 9];
        let mut kv_cpu = vec![0f32; n_pages * 2 * 16 * kv_dim];
        let bkv = ctx.alloc_buffer(n_pages * 2 * 16 * kv_dim * 2).unwrap();
        let bpt = ctx.buffer_from_slice(&pt).unwrap();
        for t in 0..=pos {
            let k: Vec<f32> = (0..kv_dim).map(|_| rng.f()).collect();
            let v: Vec<f32> = (0..kv_dim).map(|_| rng.f()).collect();
            ocak_cpu::ops::kv_write(&k, &v, &mut kv_cpu, 0, &pt, t, kv_dim);
            let bk = ctx.buffer_from_slice(&k).unwrap();
            let bv = ctx.buffer_from_slice(&v).unwrap();
            ops.kv_write(&stream, &bk, &bv, &bkv, 0, &bpt, t as u32, kv_dim as u32, 1, 0)
                .unwrap();
            stream.synchronize().unwrap();
        }
        let q: Vec<f32> = (0..nh * hd).map(|_| rng.f()).collect();
        let mut a_cpu = vec![0f32; nh * hd];
        ocak_cpu::ops::attention(&q, &kv_cpu, 0, &pt, &mut a_cpu, nh, nkv, hd, pos);
        let bq = ctx.buffer_from_slice(&q).unwrap();
        let bo = ctx.alloc_buffer(nh * hd * 4).unwrap();
        ops.attention(
            &stream, &bq, &bkv, 0, &bpt, &bo, nh as u32, nkv as u32, hd as u32, pos as u32, 0, 1, 0, 0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut a_gpu = vec![0f32; nh * hd];
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!((a_cpu[i] - a_gpu[i]).abs() < 2e-3, "attn[{i}]: cpu={} gpu={}", a_cpu[i], a_gpu[i]);
        }

        // 2b) Split-K decode attention (device-meta) vs CPU
        let meta = [0u32, pos as u32];
        let bmeta = ctx.buffer_from_slice(&meta).unwrap();
        let bpout = ctx.alloc_buffer(nh * 8 * hd * 4).unwrap();
        let bpml = ctx.alloc_buffer(nh * 8 * 2 * 4).unwrap();
        ops.attention_decode_split_meta(
            &stream, &bq, &bkv, 0, &bpt, &bmeta, &bpout, &bpml, &bo, nh as u32, nkv as u32, hd as u32, 0, 8, 0, 0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 2e-3,
                "attn_split[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }

        // 2c) Flash-tiled prefill attention (batch=12 ending at pos=37) vs CPU on final token
        let b_pf = 12usize;
        let mut q_pf: Vec<f32> = (0..(b_pf - 1) * nh * hd).map(|_| rng.f()).collect();
        q_pf.extend_from_slice(&q);
        let bq_pf = ctx.buffer_from_slice(&q_pf).unwrap();
        let bo_pf = ctx.alloc_buffer(b_pf * nh * hd * 4).unwrap();
        ops.attention_prefill(
            &stream,
            &bq_pf,
            &bkv,
            0,
            &bpt,
            &bo_pf,
            nh as u32,
            nkv as u32,
            hd as u32,
            (pos + 1 - b_pf) as u32,
            0,
            b_pf as u32,
            0,
            0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo_pf
            .download_at((b_pf - 1) * nh * hd * 4, bytemuck::cast_slice_mut(&mut a_gpu))
            .unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 2e-3,
                "attn_prefill[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }

        // 2d) Attention logit soft-capping across attention, split-K, prefill, slots
        let cap = 30.0f32;
        ocak_cpu::ops::attention_swa_cap(&q, &kv_cpu, 0, &pt, &mut a_cpu, nh, nkv, hd, pos, 0, cap);
        ops.attention(
            &stream, &bq, &bkv, 0, &bpt, &bo, nh as u32, nkv as u32, hd as u32, pos as u32, 0, 1, 0, cap,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 2e-3,
                "softcap attn[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }
        ops.attention_decode_split_meta(
            &stream, &bq, &bkv, 0, &bpt, &bmeta, &bpout, &bpml, &bo, nh as u32, nkv as u32, hd as u32, 0, 8, 0, cap,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 2e-3,
                "softcap split[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }
        ops.attention_prefill(
            &stream,
            &bq_pf,
            &bkv,
            0,
            &bpt,
            &bo_pf,
            nh as u32,
            nkv as u32,
            hd as u32,
            (pos + 1 - b_pf) as u32,
            0,
            b_pf as u32,
            0,
            cap,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo_pf
            .download_at((b_pf - 1) * nh * hd * 4, bytemuck::cast_slice_mut(&mut a_gpu))
            .unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 2e-3,
                "softcap prefill[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }
        let bslot = ctx.buffer_from_slice(&[pos as u32, 0u32]).unwrap();
        ops.attention_slots(
            &stream, &bq, &bkv, 0, &bpt, &bslot, &bo, nh as u32, nkv as u32, hd as u32, 0, 1, 0, cap,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 2e-3,
                "softcap slots[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }

        // 3) GPU argmax
        let mut logits: Vec<f32> = (0..32000).map(|_| rng.f()).collect();
        logits[17321] = 42.5;
        let bl = ctx.buffer_from_slice(&logits).unwrap();
        let bpv = ctx.alloc_buffer(256 * 4).unwrap();
        let bpi = ctx.alloc_buffer(256 * 4).unwrap();
        let bi = ctx.alloc_buffer(4).unwrap();
        ops.argmax(&stream, &bl, &bpv, &bpi, &bi, logits.len() as u32).unwrap();
        stream.synchronize().unwrap();
        let mut idx = [0u32; 1];
        bi.download(bytemuck::cast_slice_mut(&mut idx)).unwrap();
        assert_eq!(idx[0], 17321);
    }

    #[test]
    fn hip_hybrid_shortconv_and_deltanet_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(4242);

        // 1) ShortConv (LFM2/LFM3)
        let (ne, lc) = (256usize, 3usize);
        let bcx: Vec<f32> = (0..3 * ne).map(|_| rng.f()).collect();
        let cw: Vec<f32> = (0..ne * lc).map(|_| rng.f()).collect();
        let mut st_cpu = vec![0f32; ne * (lc - 1)];
        let mut o_cpu = vec![0f32; ne];
        let b_bcx = ctx.buffer_from_slice(&bcx).unwrap();
        let b_cw = ctx.buffer_from_slice(&cw).unwrap();
        let b_st = ctx.alloc_buffer(st_cpu.len() * 4).unwrap();
        let b_o = ctx.alloc_buffer(o_cpu.len() * 4).unwrap();
        b_st.zero().unwrap();
        for _ in 0..4 {
            ocak_cpu::ops::shortconv_step(&bcx, &cw, &mut st_cpu, &mut o_cpu, ne, lc);
            hops.shortconv_step(&stream, &b_bcx, &b_cw, &b_st, &b_o, ne as u32, lc as u32, 1)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut o_gpu = vec![0f32; ne];
        b_o.download(bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
        for i in 0..ne {
            assert!(
                (o_cpu[i] - o_gpu[i]).abs() < 1e-4,
                "shortconv[{i}]: cpu={} gpu={}",
                o_cpu[i],
                o_gpu[i]
            );
        }

        // 2) Gated DeltaNet (Qwen3.5)
        let (nkh, nvh, hd) = (4usize, 8usize, 128usize);
        let qkv: Vec<f32> = (0..(2 * nkh + nvh) * hd).map(|_| rng.f()).collect();
        let alpha: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
        let beta: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
        let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
        let ssm_a: Vec<f32> = (0..nvh).map(|_| -rng.f().abs()).collect();
        let mut st_cpu = vec![0f32; nvh * hd * hd];
        let mut o_cpu = vec![0f32; nvh * hd];
        let b_qkv = ctx.buffer_from_slice(&qkv).unwrap();
        let b_al = ctx.buffer_from_slice(&alpha).unwrap();
        let b_bt = ctx.buffer_from_slice(&beta).unwrap();
        let b_dt = ctx.buffer_from_slice(&dt_bias).unwrap();
        let b_sa = ctx.buffer_from_slice(&ssm_a).unwrap();
        let b_st = ctx.alloc_buffer(st_cpu.len() * 4).unwrap();
        let b_o = ctx.alloc_buffer(o_cpu.len() * 4).unwrap();
        b_st.zero().unwrap();
        for _ in 0..3 {
            ocak_cpu::ops::deltanet_step(&qkv, &alpha, &beta, &dt_bias, &ssm_a, &mut st_cpu, &mut o_cpu, nkh, nvh, hd, 1e-6);
            hops.deltanet_step(
                &stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st, &b_o, nkh as u32, nvh as u32, hd as u32, 1e-6, 1,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut o_gpu = vec![0f32; nvh * hd];
        b_o.download(bytemuck::cast_slice_mut(&mut o_gpu)).unwrap();
        for i in 0..o_cpu.len() {
            assert!(
                (o_cpu[i] - o_gpu[i]).abs() < 1e-3,
                "deltanet[{i}]: cpu={} gpu={}",
                o_cpu[i],
                o_gpu[i]
            );
        }
    }

    #[test]
    fn hip_deltanet_chunk_matches_step() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(777);
        let (nkh, nvh, hd, batch) = (4usize, 8usize, 128usize, 256usize);
        let conv_ch = 2 * nkh * hd + nvh * hd;
        let qkv: Vec<f32> = (0..batch * conv_ch).map(|_| rng.f()).collect();
        let alpha: Vec<f32> = (0..batch * nvh).map(|_| rng.f()).collect();
        let beta: Vec<f32> = (0..batch * nvh).map(|_| rng.f()).collect();
        let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
        let ssm_a: Vec<f32> = (0..nvh).map(|_| -rng.f().abs()).collect();
        let st0: Vec<f32> = (0..nvh * hd * hd).map(|_| rng.f() * 0.1).collect();
        let b_qkv = ctx.buffer_from_slice(&qkv).unwrap();
        let b_al = ctx.buffer_from_slice(&alpha).unwrap();
        let b_bt = ctx.buffer_from_slice(&beta).unwrap();
        let b_dt = ctx.buffer_from_slice(&dt_bias).unwrap();
        let b_sa = ctx.buffer_from_slice(&ssm_a).unwrap();
        let b_st_step = ctx.buffer_from_slice(&st0).unwrap();
        let b_st_chunk = ctx.buffer_from_slice(&st0).unwrap();
        let b_o_step = ctx.alloc_buffer(batch * nvh * hd * 4).unwrap();
        let b_o_chunk = ctx.alloc_buffer(batch * nvh * hd * 4).unwrap();
        hops.deltanet_step_ab(
            &stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st_step, &b_o_step,
            nkh as u32, nvh as u32, hd as u32, 1e-6, batch as u32, nvh as u32,
        )
        .unwrap();
        hops.deltanet_chunk(
            &stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st_chunk, &b_o_chunk,
            nkh as u32, nvh as u32, hd as u32, 1e-6, batch as u32, nvh as u32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut o_step = vec![0f32; batch * nvh * hd];
        let mut o_chunk = vec![0f32; batch * nvh * hd];
        b_o_step.download(bytemuck::cast_slice_mut(&mut o_step)).unwrap();
        b_o_chunk.download(bytemuck::cast_slice_mut(&mut o_chunk)).unwrap();
        let mut st_step = vec![0f32; nvh * hd * hd];
        let mut st_chunk = vec![0f32; nvh * hd * hd];
        b_st_step.download(bytemuck::cast_slice_mut(&mut st_step)).unwrap();
        b_st_chunk.download(bytemuck::cast_slice_mut(&mut st_chunk)).unwrap();
        let mut max_o = 0f32;
        let mut max_s = 0f32;
        for i in 0..o_step.len() {
            let d = (o_step[i] - o_chunk[i]).abs();
            let scale = o_step[i].abs().max(o_chunk[i].abs()).max(1e-3);
            max_o = max_o.max(d / scale);
        }
        for i in 0..st_step.len() {
            let d = (st_step[i] - st_chunk[i]).abs();
            let scale = st_step[i].abs().max(st_chunk[i].abs()).max(1e-3);
            max_s = max_s.max(d / scale);
        }
        // Random qkv/beta make (I+L) ill-conditioned, so the WY solve can differ from the
        // token-by-token recurrence by ~1e-2 relative; the model-level gate is qwen4_hip_parity.
        assert!(max_o < 1e-2, "chunk vs step output rel diff {max_o}");
        assert!(max_s < 1e-2, "chunk vs step state rel diff {max_s}");
    }

    #[test]
    fn chunk_diag_tmp() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(777);
        let (nkh, nvh, hd) = (4usize, 8usize, 128usize);
        let conv_ch = 2 * nkh * hd + nvh * hd;
        let max_batch = 256usize;
        let qkv: Vec<f32> = (0..max_batch * conv_ch).map(|_| rng.f()).collect();
        let alpha: Vec<f32> = (0..max_batch * nvh).map(|_| rng.f()).collect();
        let beta: Vec<f32> = (0..max_batch * nvh).map(|_| rng.f()).collect();
        let dt_bias: Vec<f32> = (0..nvh).map(|_| rng.f()).collect();
        let ssm_a: Vec<f32> = (0..nvh).map(|_| -rng.f().abs()).collect();
        let st0: Vec<f32> = (0..nvh * hd * hd).map(|_| rng.f() * 0.1).collect();
        let b_qkv = ctx.buffer_from_slice(&qkv).unwrap();
        let b_al = ctx.buffer_from_slice(&alpha).unwrap();
        let b_dt = ctx.buffer_from_slice(&dt_bias).unwrap();
        let b_sa = ctx.buffer_from_slice(&ssm_a).unwrap();
        for (label, batch, bshift) in [
            ("one-chunk b16 ", 16usize, 0f32),
            ("16-chunks b256", 256usize, 0f32),
            ("b256 small-delt", 256usize, -6f32),
        ] {
            let bt: Vec<f32> = beta[..batch * nvh].iter().map(|v| v + bshift).collect();
            let b_bt = ctx.buffer_from_slice(&bt).unwrap();
            let b_st1 = ctx.buffer_from_slice(&st0).unwrap();
            let b_st2 = ctx.buffer_from_slice(&st0).unwrap();
            let b_o1 = ctx.alloc_buffer(batch * nvh * hd * 4).unwrap();
            let b_o2 = ctx.alloc_buffer(batch * nvh * hd * 4).unwrap();
            hops.deltanet_step_ab(&stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st1, &b_o1, nkh as u32, nvh as u32, hd as u32, 1e-6, batch as u32, nvh as u32)
                .unwrap();
            hops.deltanet_chunk(&stream, &b_qkv, &b_al, &b_bt, &b_dt, &b_sa, &b_st2, &b_o2, nkh as u32, nvh as u32, hd as u32, 1e-6, batch as u32, nvh as u32)
                .unwrap();
            stream.synchronize().unwrap();
            let (mut o1, mut o2) = (vec![0f32; batch * nvh * hd], vec![0f32; batch * nvh * hd]);
            b_o1.download(bytemuck::cast_slice_mut(&mut o1)).unwrap();
            b_o2.download(bytemuck::cast_slice_mut(&mut o2)).unwrap();
            let (mut s1, mut s2) = (vec![0f32; nvh * hd * hd], vec![0f32; nvh * hd * hd]);
            b_st1.download(bytemuck::cast_slice_mut(&mut s1)).unwrap();
            b_st2.download(bytemuck::cast_slice_mut(&mut s2)).unwrap();
            let (mut mo, mut mi, mut ms) = (0f32, 0usize, 0f32);
            for i in 0..o1.len() {
                let d = (o1[i] - o2[i]).abs();
                let sc = o1[i].abs().max(o2[i].abs()).max(1e-3);
                if d / sc > mo {
                    mo = d / sc;
                    mi = i;
                }
            }
            for i in 0..s1.len() {
                let d = (s1[i] - s2[i]).abs();
                let sc = s1[i].abs().max(s2[i].abs()).max(1e-3);
                ms = ms.max(d / sc);
            }
            eprintln!("[chunk-diag] {label}: out rel {mo:.6} at tok {}, state rel {ms:.6}", mi / (nvh * hd));
        }
    }

    #[test]
    fn hip_qwen4_attn_matches_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(99);
        let (nh, nkv, hd, npos) = (16usize, 2usize, 256usize, 45usize);
        let ntok = 3usize;
        let pos0 = npos - ntok;
        let q: Vec<f32> = (0..ntok * nh * hd).map(|_| rng.f()).collect();
        let k: Vec<f32> = (0..npos * nkv * hd).map(|_| rng.f()).collect();
        let v: Vec<f32> = (0..npos * nkv * hd).map(|_| rng.f()).collect();
        let bq = ctx.buffer_from_slice(&q).unwrap();
        let bk = ctx.buffer_from_slice(&k).unwrap();
        let bv = ctx.buffer_from_slice(&v).unwrap();
        let bo = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        hops.qwen4_attn(&stream, &bq, &bk, &bv, &bo, None, nh as u32, nkv as u32, hd as u32, pos0 as u32, ntok as u32, scale, false)
            .unwrap();
        stream.synchronize().unwrap();
        let mut o = vec![0f32; ntok * nh * hd];
        bo.download(bytemuck::cast_slice_mut(&mut o)).unwrap();
        // The graph-replay path: base position from a device buffer must be bit-identical.
        let bpos = ctx.buffer_from_slice(&[0u32, pos0 as u32, 0u32]).unwrap();
        let bo2 = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
        hops.qwen4_attn(&stream, &bq, &bk, &bv, &bo2, Some(&bpos), nh as u32, nkv as u32, hd as u32, 0, ntok as u32, scale, false)
            .unwrap();
        stream.synchronize().unwrap();
        let mut o2 = vec![0f32; ntok * nh * hd];
        bo2.download(bytemuck::cast_slice_mut(&mut o2)).unwrap();
        assert_eq!(o, o2, "pos_buf path differs from the pos0 path");
        let group = nh / nkv;
        for t in 0..ntok {
            let n_p = pos0 + t + 1;
            for h in 0..nh {
                let kvh = h / group;
                let sc: Vec<f32> = (0..n_p)
                    .map(|p| (0..hd).map(|d| q[(t * nh + h) * hd + d] * k[(p * nkv + kvh) * hd + d]).sum::<f32>() * scale)
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for d in 0..hd {
                    let want: f32 = (0..n_p).map(|p| ex[p] / sum * v[(p * nkv + kvh) * hd + d]).sum();
                    let got = o[(t * nh + h) * hd + d];
                    assert!((got - want).abs() < 2e-3 * (1.0 + want.abs()), "t{t} h{h} d{d}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn hip_qwen4_attn_split_matches_reference() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(2718);
        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let nsplits = HipHybridOps::QWEN4_ATTN_SPLITS as usize;
        for &(npos, ntok) in &[(5usize, 3usize), (300usize, 3usize)] {
            let pos0 = npos - ntok;
            let q: Vec<f32> = (0..ntok * nh * hd).map(|_| rng.f()).collect();
            let k: Vec<f32> = (0..npos * nkv * hd).map(|_| rng.f()).collect();
            let v: Vec<f32> = (0..npos * nkv * hd).map(|_| rng.f()).collect();
            let bq = ctx.buffer_from_slice(&q).unwrap();
            let bk = ctx.buffer_from_slice(&k).unwrap();
            let bv = ctx.buffer_from_slice(&v).unwrap();
            let mut want = vec![0f32; ntok * nh * hd];
            for t in 0..ntok {
                let n_p = pos0 + t + 1;
                for h in 0..nh {
                    let kvh = h / group;
                    let sc: Vec<f32> = (0..n_p)
                        .map(|p| (0..hd).map(|d| q[(t * nh + h) * hd + d] * k[(p * nkv + kvh) * hd + d]).sum::<f32>() * scale)
                        .collect();
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    for d in 0..hd {
                        want[(t * nh + h) * hd + d] = (0..n_p).map(|p| ex[p] / sum * v[(p * nkv + kvh) * hd + d]).sum();
                    }
                }
            }
            let scratch = ctx.alloc_buffer(ntok * nh * nsplits * (hd + 2) * 4).unwrap();
            let bo = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
            hops.qwen4_attn_split(
                &stream, &bq, &bk, &bv, &bo, None, nh as u32, nkv as u32, hd as u32, pos0 as u32, ntok as u32,
                scale, false, &scratch, nsplits as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut o = vec![0f32; ntok * nh * hd];
            bo.download(bytemuck::cast_slice_mut(&mut o)).unwrap();
            for i in 0..o.len() {
                assert!(
                    (o[i] - want[i]).abs() < 2e-3 * (1.0 + want[i].abs()),
                    "npos={npos} got {} want {}",
                    o[i],
                    want[i]
                );
            }
            // A batched split launch must be bit-identical to single-token split launches.
            for t in 0..ntok {
                let bq_t = bq.sub_buffer(t * nh * hd * 4, nh * hd * 4).unwrap();
                let bpos_t = ctx.buffer_from_slice(&[0u32, (pos0 + t) as u32, 0u32]).unwrap();
                let bo_t = ctx.alloc_buffer(nh * hd * 4).unwrap();
                hops.qwen4_attn_split(
                    &stream, &bq_t, &bk, &bv, &bo_t, Some(&bpos_t), nh as u32, nkv as u32, hd as u32, 0, 1,
                    scale, false, &scratch, nsplits as u32,
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut ot = vec![0f32; nh * hd];
                bo_t.download(bytemuck::cast_slice_mut(&mut ot)).unwrap();
                for i in 0..nh * hd {
                    assert_eq!(
                        ot[i].to_bits(),
                        o[t * nh * hd + i].to_bits(),
                        "npos={npos} t={t} i={i}: single {} vs batch {}",
                        ot[i],
                        o[t * nh * hd + i]
                    );
                }
            }
            // Q8 KV split path matches the single-block Q8 kernel within reduction order.
            let row_vals = nkv * hd;
            let row_words = (row_vals / 32) * 9;
            let bkq8 = ctx.alloc_buffer(npos * row_words * 4).unwrap();
            let bvq8 = ctx.alloc_buffer(npos * row_words * 4).unwrap();
            let bpos0 = ctx.buffer_from_slice(&[0u32, 0u32, 0u32]).unwrap();
            hops.kv_store_q8(&stream, &bkq8, &bk, &bpos0, row_vals as u32, npos as u32).unwrap();
            hops.kv_store_q8(&stream, &bvq8, &bv, &bpos0, row_vals as u32, npos as u32).unwrap();
            let bo_ref = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
            hops.qwen4_attn(
                &stream, &bq, &bkq8, &bvq8, &bo_ref, None, nh as u32, nkv as u32, hd as u32, pos0 as u32,
                ntok as u32, scale, true,
            )
            .unwrap();
            let bo_q8 = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
            hops.qwen4_attn_split(
                &stream, &bq, &bkq8, &bvq8, &bo_q8, None, nh as u32, nkv as u32, hd as u32, pos0 as u32,
                ntok as u32, scale, true, &scratch, nsplits as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut o_ref = vec![0f32; ntok * nh * hd];
            let mut o_q8 = vec![0f32; ntok * nh * hd];
            bo_ref.download(bytemuck::cast_slice_mut(&mut o_ref)).unwrap();
            bo_q8.download(bytemuck::cast_slice_mut(&mut o_q8)).unwrap();
            for i in 0..o_ref.len() {
                assert!(
                    (o_q8[i] - o_ref[i]).abs() < 2e-3 * (1.0 + o_ref[i].abs()),
                    "npos={npos} q8 split {} vs single {}",
                    o_q8[i],
                    o_ref[i]
                );
            }
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn hip_qwen4_attn_bench() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        let scale = 1.0 / (hd as f32).sqrt();
        for &(npos, ntok) in &[(58usize, 1usize), (745, 1), (2048, 1), (4096, 1), (745, 3)] {
            let pos0 = npos - ntok;
            let q: Vec<f32> = (0..ntok * nh * hd).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
            let k: Vec<f32> = (0..npos * nkv * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.01).collect();
            let v: Vec<f32> = (0..npos * nkv * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
            let bq = ctx.buffer_from_slice(&q).unwrap();
            let bk = ctx.buffer_from_slice(&k).unwrap();
            let bv = ctx.buffer_from_slice(&v).unwrap();
            let bo = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
            let scratch = ctx.alloc_buffer(ntok * nh * 16 * (hd + 2) * 4).unwrap();
            for &splits in &[1u32, 4, 8, 16] {
                let run = || {
                    if splits > 1 {
                        hops.qwen4_attn_split(
                            &stream, &bq, &bk, &bv, &bo, None, nh as u32, nkv as u32, hd as u32, pos0 as u32,
                            ntok as u32, scale, false, &scratch, splits,
                        )
                        .unwrap();
                    } else {
                        hops.qwen4_attn(
                            &stream, &bq, &bk, &bv, &bo, None, nh as u32, nkv as u32, hd as u32, pos0 as u32,
                            ntok as u32, scale, false,
                        )
                        .unwrap();
                    }
                };
                run();
                stream.synchronize().unwrap();
                let n = 50usize;
                let e0 = ctx.create_event(true).unwrap();
                let e1 = ctx.create_event(true).unwrap();
                e0.record(&stream).unwrap();
                for _ in 0..n {
                    run();
                }
                e1.record(&stream).unwrap();
                e1.synchronize().unwrap();
                let ms = e1.elapsed_ms(&e0).unwrap();
                eprintln!("qwen4_attn npos={npos} ntok={ntok} splits={splits}: {:.1} us/launch", ms * 1000.0 / n as f32);
            }
        }
    }

    #[test]
    fn hip_qwen4_kv_q8_store_and_attn() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(3141);
        let (nh, nkv, hd, npos) = (16usize, 2usize, 256usize, 45usize);
        let ntok = 3usize;
        let pos0 = npos - ntok;
        let row_vals = nkv * hd;
        let row_words = (row_vals / 32) * 9;
        let q: Vec<f32> = (0..ntok * nh * hd).map(|_| rng.f()).collect();
        let k: Vec<f32> = (0..npos * row_vals).map(|_| rng.f()).collect();
        let v: Vec<f32> = (0..npos * row_vals).map(|_| rng.f()).collect();
        let bq = ctx.buffer_from_slice(&q).unwrap();
        let bk = ctx.buffer_from_slice(&k).unwrap();
        let bv = ctx.buffer_from_slice(&v).unwrap();
        let bkq8 = ctx.alloc_buffer(npos * row_words * 4).unwrap();
        let bvq8 = ctx.alloc_buffer(npos * row_words * 4).unwrap();
        let bpos0 = ctx.buffer_from_slice(&[0u32, 0u32, 0u32]).unwrap();
        hops.kv_store_q8(&stream, &bkq8, &bk, &bpos0, row_vals as u32, npos as u32).unwrap();
        hops.kv_store_q8(&stream, &bvq8, &bv, &bpos0, row_vals as u32, npos as u32).unwrap();
        stream.synchronize().unwrap();
        let mut kw = vec![0u32; npos * row_words];
        let mut vw = vec![0u32; npos * row_words];
        bkq8.download(bytemuck::cast_slice_mut(&mut kw)).unwrap();
        bvq8.download(bytemuck::cast_slice_mut(&mut vw)).unwrap();
        let deq = |words: &[u32]| -> Vec<f32> {
            let mut out = vec![0f32; npos * row_vals];
            for p in 0..npos {
                for b in 0..row_vals / 32 {
                    let base = p * row_words + b * 9;
                    let d = f32::from_bits(words[base + 8]);
                    for w in 0..8 {
                        let word = words[base + w];
                        for kk in 0..4 {
                            let qv = ((word >> (8 * kk)) & 0xFF) as u8 as i8;
                            out[p * row_vals + b * 32 + w * 4 + kk] = qv as f32 * d;
                        }
                    }
                }
            }
            out
        };
        let kdeq = deq(&kw);
        let vdeq = deq(&vw);
        for i in 0..k.len() {
            assert!((k[i] - kdeq[i]).abs() < 0.02, "k q8 err {i}: {} vs {}", k[i], kdeq[i]);
            assert!((v[i] - vdeq[i]).abs() < 0.02, "v q8 err {i}: {} vs {}", v[i], vdeq[i]);
        }
        let bo = ctx.alloc_buffer(ntok * nh * hd * 4).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        hops.qwen4_attn(&stream, &bq, &bkq8, &bvq8, &bo, None, nh as u32, nkv as u32, hd as u32, pos0 as u32, ntok as u32, scale, true)
            .unwrap();
        stream.synchronize().unwrap();
        let mut o = vec![0f32; ntok * nh * hd];
        bo.download(bytemuck::cast_slice_mut(&mut o)).unwrap();
        let group = nh / nkv;
        for t in 0..ntok {
            let n_p = pos0 + t + 1;
            for h in 0..nh {
                let kvh = h / group;
                let sc: Vec<f32> = (0..n_p)
                    .map(|p| {
                        (0..hd)
                            .map(|d| q[(t * nh + h) * hd + d] * kdeq[p * row_vals + kvh * hd + d])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for d in 0..hd {
                    let want: f32 = (0..n_p)
                        .map(|p| ex[p] / sum * vdeq[p * row_vals + kvh * hd + d])
                        .sum();
                    let got = o[(t * nh + h) * hd + d];
                    assert!((got - want).abs() < 2e-3 * (1.0 + want.abs()), "q8 attn t{t} h{h} d{d}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn hip_qwen4_indexer_and_sparse_attn_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(1234);
        let (kpool, dim, n_blocks, n_heads) = (4usize, 128usize, 8usize, 4usize);
        let w: Vec<f32> = (0..dim).map(|_| 0.25 + rng.f().abs()).collect();
        let raw: Vec<f32> = (0..n_blocks * kpool * dim).map(|_| rng.f()).collect();
        let (base, eps) = (1_000_000.0f32, 1e-6f32);
        let braw = ctx.buffer_from_slice(&raw).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let bpool = ctx.alloc_buffer(n_blocks * dim * 4).unwrap();
        moe.idx_pool(
            &stream,
            &braw,
            &bw,
            &bpool,
            None,
            0,
            n_blocks as u32,
            kpool as u32,
            dim as u32,
            64,
            base,
            eps,
        )
        .unwrap();
        // Graph-style pos_buf path: pool just the block completed at pos = 4*kpool - 1 (block 3).
        let bpos = ctx.buffer_from_slice(&[0u32, (4 * kpool - 1) as u32, 0u32]).unwrap();
        let bpool_meta = ctx.alloc_buffer(n_blocks * dim * 4).unwrap();
        moe.idx_pool(
            &stream,
            &braw,
            &bw,
            &bpool_meta,
            Some(&bpos),
            999,
            1,
            kpool as u32,
            dim as u32,
            64,
            base,
            eps,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut pooled = vec![0f32; n_blocks * dim];
        bpool.download(bytemuck::cast_slice_mut(&mut pooled)).unwrap();
        let mut pooled_meta = vec![0f32; n_blocks * dim];
        bpool_meta.download(bytemuck::cast_slice_mut(&mut pooled_meta)).unwrap();
        let mut ref_pooled = vec![0f32; n_blocks * dim];
        for b in 0..n_blocks {
            let mut mean = vec![0f32; dim];
            for m in 0..kpool {
                for d in 0..dim {
                    mean[d] += raw[(b * kpool + m) * dim + d];
                }
            }
            for v in &mut mean {
                *v /= kpool as f32;
            }
            let ss: f32 = mean.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps;
            let sc = (1.0f32 / ss.sqrt()) as f32;
            let mut v: Vec<f32> = (0..dim).map(|d| mean[d] * sc * w[d]).collect();
            let half = 32usize;
            let pos = (b * kpool) as f32;
            for i in 0..half {
                let theta = pos * base.powf(-2.0f32 * i as f32 / 64.0f32);
                let (sn, cs) = theta.sin_cos();
                let (a, c) = (v[i], v[i + half]);
                v[i] = a * cs - c * sn;
                v[i + half] = a * sn + c * cs;
            }
            ref_pooled[b * dim..(b + 1) * dim].copy_from_slice(&v);
        }
        for i in 0..n_blocks * dim {
            assert!(
                (pooled[i] - ref_pooled[i]).abs() < 2e-4 * (1.0 + ref_pooled[i].abs()),
                "idx_pool[{i}]: {} vs {}",
                pooled[i],
                ref_pooled[i]
            );
        }
        assert_eq!(
            &pooled[3 * dim..4 * dim],
            &pooled_meta[3 * dim..4 * dim],
            "idx_pool pos_buf path differs"
        );

        let n_tokens = 3usize;
        let top = 4usize;
        let pos0 = 20usize; // nv = 5 or 6 > top
        let stride = (n_blocks + 1) as u32;
        let q: Vec<f32> = (0..n_tokens * n_heads * dim).map(|_| rng.f()).collect();
        let bq = ctx.buffer_from_slice(&q).unwrap();
        let bscores = ctx.alloc_buffer(n_tokens * stride as usize * 4).unwrap();
        let bids = ctx.alloc_buffer(n_tokens * top * 4).unwrap();
        let bcnt = ctx.alloc_buffer(n_tokens * 4).unwrap();
        let wscale = 1.0f32 / (dim as f32).sqrt();
        moe.idx_score(
            &stream, &bq, &bpool, &bscores, None, pos0 as u32, n_tokens as u32, kpool as u32, top as u32,
            n_heads as u32, dim as u32, stride, wscale,
        )
        .unwrap();
        moe.idx_topk(
            &stream, &bscores, &bids, &bcnt, None, pos0 as u32, n_tokens as u32, kpool as u32, top as u32, stride,
        )
        .unwrap();
        // Single-token graph-style pos_buf.
        let bpos2 = ctx.buffer_from_slice(&[0u32, pos0 as u32, 0u32]).unwrap();
        let bq1 = bq.sub_buffer(0, n_heads * dim * 4).unwrap();
        let bscores1 = ctx.alloc_buffer(stride as usize * 4).unwrap();
        let bids1 = ctx.alloc_buffer(top * 4).unwrap();
        let bcnt1 = ctx.alloc_buffer(4).unwrap();
        moe.idx_score(
            &stream, &bq1, &bpool, &bscores1, Some(&bpos2), 0, 1, kpool as u32, top as u32,
            n_heads as u32, dim as u32, stride, wscale,
        )
        .unwrap();
        moe.idx_topk(
            &stream, &bscores1, &bids1, &bcnt1, Some(&bpos2), 0, 1, kpool as u32, top as u32, stride,
        )
        .unwrap();
        // nv <= top: all visible blocks are emitted.
        let bpos3 = ctx.buffer_from_slice(&[0u32, (top * kpool - 1) as u32, 0u32]).unwrap();
        let bids3 = ctx.alloc_buffer(top * 4).unwrap();
        let bcnt3 = ctx.alloc_buffer(4).unwrap();
        moe.idx_topk(&stream, &bscores1, &bids3, &bcnt3, Some(&bpos3), 0, 1, kpool as u32, top as u32, stride)
            .unwrap();
        stream.synchronize().unwrap();

        let mut ids = vec![0u32; n_tokens * top];
        bids.download(bytemuck::cast_slice_mut(&mut ids)).unwrap();
        let mut cnt = vec![0u32; n_tokens];
        bcnt.download(bytemuck::cast_slice_mut(&mut cnt)).unwrap();
        let mut ids1 = vec![0u32; top];
        bids1.download(bytemuck::cast_slice_mut(&mut ids1)).unwrap();
        let mut cnt1 = [0u32; 1];
        bcnt1.download(bytemuck::cast_slice_mut(&mut cnt1)).unwrap();
        let mut ids3 = vec![0u32; top];
        bids3.download(bytemuck::cast_slice_mut(&mut ids3)).unwrap();
        let mut cnt3 = [0u32; 1];
        bcnt3.download(bytemuck::cast_slice_mut(&mut cnt3)).unwrap();

        for t in 0..n_tokens {
            let nv = (pos0 + t + 1) / kpool;
            assert_eq!(cnt[t] as usize, top);
            let mut scored: Vec<(f32, usize)> = (0..nv)
                .map(|b| {
                    let mut s = 0.0f32;
                    for h in 0..n_heads {
                        let dot: f32 = (0..dim)
                            .map(|d| q[(t * n_heads + h) * dim + d] * pooled[b * dim + d])
                            .sum();
                        s += dot.max(0.0) * wscale;
                    }
                    (s, b)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut want: Vec<u32> = scored.iter().take(top).map(|&(_, b)| b as u32).collect();
            want.sort_unstable();
            let mut got: Vec<u32> = ids[t * top..(t + 1) * top].to_vec();
            got.sort_unstable();
            assert_eq!(got, want, "idx_topk token {t}");
        }
        let mut want0: Vec<u32> = {
            let nv = (pos0 + 1) / kpool;
            let mut scored: Vec<(f32, usize)> = (0..nv)
                .map(|b| {
                    let mut s = 0.0f32;
                    for h in 0..n_heads {
                        let dot: f32 = (0..dim)
                            .map(|d| q[h * dim + d] * pooled[b * dim + d])
                            .sum();
                        s += dot.max(0.0) * wscale;
                    }
                    (s, b)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            scored.iter().take(top).map(|&(_, b)| b as u32).collect()
        };
        want0.sort_unstable();
        let mut got1 = ids1.clone();
        got1.sort_unstable();
        assert_eq!(got1, want0, "idx_topk pos_buf path");
        assert_eq!(cnt1[0], top as u32);
        assert_eq!(cnt3[0], top as u32);
        assert_eq!(ids3, vec![0, 1, 2, 3], "idx_topk select-all path");

        // Sparse attention over explicit blocks + tail vs CPU.
        let (nh2, nkv2, hd2) = (4usize, 2usize, 32usize);
        let npos = 42usize;
        let ntok2 = 2usize;
        let pos0b = 40usize;
        let qa: Vec<f32> = (0..ntok2 * nh2 * hd2).map(|_| rng.f()).collect();
        let ka: Vec<f32> = (0..npos * nkv2 * hd2).map(|_| rng.f()).collect();
        let va: Vec<f32> = (0..npos * nkv2 * hd2).map(|_| rng.f()).collect();
        let sids: Vec<u32> = vec![1, 3, 5, 7, 0, 2, 4, 6];
        let scnt = [4u32, 4u32];
        let bqa = ctx.buffer_from_slice(&qa).unwrap();
        let bka = ctx.buffer_from_slice(&ka).unwrap();
        let bva = ctx.buffer_from_slice(&va).unwrap();
        let bida = ctx.buffer_from_slice(&sids).unwrap();
        let bcna = ctx.buffer_from_slice(&scnt).unwrap();
        let boa = ctx.alloc_buffer(ntok2 * nh2 * hd2 * 4).unwrap();
        let scale = 1.0f32 / (hd2 as f32).sqrt();
        let bpos_a = ctx.buffer_from_slice(&[0u32, pos0b as u32, 0u32]).unwrap();
        moe.qwen4_attn_sparse(
            &stream, &bqa, &bka, &bva, &boa, &bida, &bcna, Some(&bpos_a),
            nh2 as u32, nkv2 as u32, hd2 as u32, 0, ntok2 as u32, kpool as u32, top as u32, scale, false,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut oa = vec![0f32; ntok2 * nh2 * hd2];
        boa.download(bytemuck::cast_slice_mut(&mut oa)).unwrap();
        let group = nh2 / nkv2;
        for t in 0..ntok2 {
            let base = pos0b + t;
            let mut ts: Vec<usize> = Vec::new();
            for i in 0..scnt[t] as usize {
                let b = sids[t * 4 + i] as usize;
                ts.extend(b * kpool..(b + 1) * kpool);
            }
            let n_tail = (base + 1) % kpool;
            ts.extend(base + 1 - n_tail..=base);
            for h in 0..nh2 {
                let kvh = h / group;
                let sc: Vec<f32> = ts
                    .iter()
                    .map(|&p| {
                        (0..hd2)
                            .map(|d| qa[(t * nh2 + h) * hd2 + d] * ka[(p * nkv2 + kvh) * hd2 + d])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for d in 0..hd2 {
                    let want: f32 = ts
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| ex[i] / sum * va[(p * nkv2 + kvh) * hd2 + d])
                        .sum();
                    let got = oa[(t * nh2 + h) * hd2 + d];
                    assert!(
                        (got - want).abs() < 2e-3 * (1.0 + want.abs()),
                        "sparse attn t{t} h{h} d{d}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn hip_hc_reduce_combine_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(7);
        let (n, hc) = (2048usize, 4usize);
        let xn: Vec<f32> = (0..hc * n).map(|_| rng.f()).collect();
        let gate: Vec<f32> = (0..hc * n).map(|_| rng.f() * 3.0).collect();
        let y: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let inject: Vec<f32> = (0..hc).map(|_| rng.f()).collect();
        let res0: Vec<f32> = (0..hc * n).map(|_| rng.f()).collect();
        let bxn = ctx.buffer_from_slice(&xn).unwrap();
        let bg = ctx.buffer_from_slice(&gate).unwrap();
        let by = ctx.buffer_from_slice(&y).unwrap();
        let binj = ctx.buffer_from_slice(&inject).unwrap();
        let bres = ctx.buffer_from_slice(&res0).unwrap();
        let bmix = ctx.alloc_buffer(n * 4).unwrap();
        kernels.hc_reduce(&stream, &bxn, &bg, &bmix, n as u32, hc as u32).unwrap();
        kernels.hc_combine(&stream, &bres, &by, &binj, n as u32, hc as u32).unwrap();
        stream.synchronize().unwrap();
        let mut mixed = vec![0f32; n];
        bmix.download(bytemuck::cast_slice_mut(&mut mixed)).unwrap();
        let mut res = vec![0f32; hc * n];
        bres.download(bytemuck::cast_slice_mut(&mut res)).unwrap();
        let sig = |x: f32| 1.0f32 / (1.0 + (-x).exp());
        for d in 0..n {
            let want: f32 = (0..hc).map(|s| xn[s * n + d] * sig(gate[s * n + d])).sum::<f32>() / hc as f32;
            assert!((mixed[d] - want).abs() < 2e-4 * (1.0 + want.abs()), "reduce d{d}: {} vs {want}", mixed[d]);
        }
        for s in 0..hc {
            for d in 0..n {
                let want = res0[s * n + d] + y[d] * 2.0 * sig(inject[s]);
                let got = res[s * n + d];
                assert!((got - want).abs() < 2e-4 * (1.0 + want.abs()), "combine s{s} d{d}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn hip_hc_reduce_q8_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(41);
        let (n, hc) = (2048usize, 4usize);
        let xn: Vec<f32> = (0..hc * n).map(|_| rng.f()).collect();
        let gate: Vec<f32> = (0..hc * n).map(|_| rng.f() * 3.0).collect();
        let bxn = ctx.buffer_from_slice(&xn).unwrap();
        let bg = ctx.buffer_from_slice(&gate).unwrap();
        let bm1 = ctx.alloc_buffer(n * 4).unwrap();
        let bm2 = ctx.alloc_buffer(n * 4).unwrap();
        let bq1 = ctx.alloc_buffer(n).unwrap();
        let bq2 = ctx.alloc_buffer(n).unwrap();
        let bs1 = ctx.alloc_buffer(n / 32 * 16).unwrap();
        let bs2 = ctx.alloc_buffer(n / 32 * 16).unwrap();
        kernels.hc_reduce(&stream, &bxn, &bg, &bm1, n as u32, hc as u32).unwrap();
        kernels.quant_q8(&stream, &bm1, &bq1, &bs1, (n / 32) as u32).unwrap();
        moe.hc_reduce_q8(&stream, &bxn, &bg, &bm2, &bq2, &bs2, n as u32, hc as u32).unwrap();
        stream.synchronize().unwrap();
        let (mut m1, mut m2) = (vec![0f32; n], vec![0f32; n]);
        bm1.download(bytemuck::cast_slice_mut(&mut m1)).unwrap();
        bm2.download(bytemuck::cast_slice_mut(&mut m2)).unwrap();
        assert!(m1.iter().zip(&m2).all(|(a, b)| a.to_bits() == b.to_bits()), "reduce output differs");
        let (mut q1, mut q2) = (vec![0u8; n], vec![0u8; n]);
        bq1.download(&mut q1).unwrap();
        bq2.download(&mut q2).unwrap();
        assert_eq!(q1, q2, "q8 data differs");
        let (mut s1, mut s2) = (vec![0u8; n / 32 * 16], vec![0u8; n / 32 * 16]);
        bs1.download(&mut s1).unwrap();
        bs2.download(&mut s2).unwrap();
        assert_eq!(s1, s2, "q8 scales differ");
    }

    #[test]
    fn hip_hc_reduce_batch_q8_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(43);
        let (n, hc, batch) = (2048usize, 4usize, 3usize);
        let xn: Vec<f32> = (0..batch * hc * n).map(|_| rng.f()).collect();
        let gate: Vec<f32> = (0..batch * hc * n).map(|_| rng.f() * 3.0).collect();
        let bxn = ctx.buffer_from_slice(&xn).unwrap();
        let bg = ctx.buffer_from_slice(&gate).unwrap();
        let bm1 = ctx.alloc_buffer(batch * n * 4).unwrap();
        let bm2 = ctx.alloc_buffer(batch * n * 4).unwrap();
        let bq1 = ctx.alloc_buffer(batch * n).unwrap();
        let bq2 = ctx.alloc_buffer(batch * n).unwrap();
        let bs1 = ctx.alloc_buffer(batch * n / 32 * 16).unwrap();
        let bs2 = ctx.alloc_buffer(batch * n / 32 * 16).unwrap();
        kernels
            .hc_reduce_batch(&stream, &bxn, &bg, &bm1, n as u32, hc as u32, batch as u32)
            .unwrap();
        kernels
            .quant_q8(&stream, &bm1, &bq1, &bs1, (batch * n / 32) as u32)
            .unwrap();
        moe.hc_reduce_batch_q8(
            &stream,
            &bxn,
            &bg,
            &bm2,
            &bq2,
            &bs2,
            n as u32,
            hc as u32,
            batch as u32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let (mut m1, mut m2) = (vec![0f32; batch * n], vec![0f32; batch * n]);
        bm1.download(bytemuck::cast_slice_mut(&mut m1)).unwrap();
        bm2.download(bytemuck::cast_slice_mut(&mut m2)).unwrap();
        assert!(
            m1.iter().zip(&m2).all(|(a, b)| a.to_bits() == b.to_bits()),
            "batched reduce output differs"
        );
        let (mut q1, mut q2) = (vec![0u8; batch * n], vec![0u8; batch * n]);
        bq1.download(&mut q1).unwrap();
        bq2.download(&mut q2).unwrap();
        assert_eq!(q1, q2, "batched q8 data differs");
        let (mut s1, mut s2) = (vec![0u8; batch * n / 32 * 16], vec![0u8; batch * n / 32 * 16]);
        bs1.download(&mut s1).unwrap();
        bs2.download(&mut s2).unwrap();
        assert_eq!(s1, s2, "batched q8 scales differ");
    }

    #[test]
    fn hip_hc_lo_batch_q8_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(47);
        let (rows, hc, batch) = (260usize, 4usize, 3usize);
        let head = rows - hc;
        let li: Vec<f32> = (0..batch * rows).map(|_| rng.f()).collect();
        let bli = ctx.buffer_from_slice(&li).unwrap();
        let bi1 = ctx.alloc_buffer(batch * head * 4).unwrap();
        let bi2 = ctx.alloc_buffer(batch * head * 4).unwrap();
        let bj1 = ctx.alloc_buffer(batch * hc * 4).unwrap();
        let bj2 = ctx.alloc_buffer(batch * hc * 4).unwrap();
        let bq1 = ctx.alloc_buffer(batch * head).unwrap();
        let bq2 = ctx.alloc_buffer(batch * head).unwrap();
        let bs1 = ctx.alloc_buffer(batch * head / 32 * 16).unwrap();
        let bs2 = ctx.alloc_buffer(batch * head / 32 * 16).unwrap();
        kernels
            .hc_lo(&stream, &bli, &bi1, &bj1, rows as u32, hc as u32, true, batch as u32)
            .unwrap();
        kernels
            .quant_q8(&stream, &bi1, &bq1, &bs1, (batch * head / 32) as u32)
            .unwrap();
        moe.hc_lo_batch_q8(
            &stream,
            &bli,
            &bi2,
            &bj2,
            &bq2,
            &bs2,
            rows as u32,
            hc as u32,
            true,
            batch as u32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let (mut i1, mut i2) = (vec![0f32; batch * head], vec![0f32; batch * head]);
        bi1.download(bytemuck::cast_slice_mut(&mut i1)).unwrap();
        bi2.download(bytemuck::cast_slice_mut(&mut i2)).unwrap();
        assert!(i1.iter().zip(&i2).all(|(a, b)| a.to_bits() == b.to_bits()), "hc_lo output differs");
        let (mut j1, mut j2) = (vec![0f32; batch * hc], vec![0f32; batch * hc]);
        bj1.download(bytemuck::cast_slice_mut(&mut j1)).unwrap();
        bj2.download(bytemuck::cast_slice_mut(&mut j2)).unwrap();
        assert!(j1.iter().zip(&j2).all(|(a, b)| a.to_bits() == b.to_bits()), "hc_lo inject differs");
        let (mut q1, mut q2) = (vec![0u8; batch * head], vec![0u8; batch * head]);
        bq1.download(&mut q1).unwrap();
        bq2.download(&mut q2).unwrap();
        assert_eq!(q1, q2, "hc_lo q8 data differs");
        let (mut s1, mut s2) = (vec![0u8; batch * head / 32 * 16], vec![0u8; batch * head / 32 * 16]);
        bs1.download(&mut s1).unwrap();
        bs2.download(&mut s2).unwrap();
        assert_eq!(s1, s2, "hc_lo q8 scales differ");
    }

    #[test]
    fn hip_rms_norm_strided_matches_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(11);
        let (rows, n) = (17usize, 2048usize);
        let x: Vec<f32> = (0..rows * n).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let by = ctx.alloc_buffer(rows * n * 4).unwrap();
        let eps = 1e-6f32;
        moe.rms_norm_strided(&stream, &bx, 0, n as u32, &bw, &by, 0, n as u32, n as u32, rows as u32, eps)
            .unwrap();
        stream.synchronize().unwrap();
        let mut y = vec![0f32; rows * n];
        by.download(bytemuck::cast_slice_mut(&mut y)).unwrap();
        for r in 0..rows {
            let row = &x[r * n..(r + 1) * n];
            let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / n as f32;
            let sc = 1.0 / (ss + eps).sqrt();
            for d in 0..n {
                let want = row[d] * sc * w[d];
                assert!((y[r * n + d] - want).abs() < 1e-4 * (1.0 + want.abs()), "r{r} d{d}: {} vs {want}", y[r * n + d]);
            }
        }
    }

    #[test]
    fn hip_dot_sig_matches_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(23);
        let (n, batch) = (2048usize, 3usize);
        let x: Vec<f32> = (0..batch * n).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let bo = ctx.alloc_buffer(batch * 4).unwrap();
        kernels.dot_sig(&stream, &bx, &bw, &bo, n as u32, batch as u32).unwrap();
        stream.synchronize().unwrap();
        let mut o = vec![0f32; batch];
        bo.download(bytemuck::cast_slice_mut(&mut o)).unwrap();
        for t in 0..batch {
            let d: f32 = x[t * n..(t + 1) * n].iter().zip(&w).map(|(a, b)| a * b).sum();
            let want = 1.0 / (1.0 + (-d).exp());
            assert!((o[t] - want).abs() < 1e-5 * (1.0 + want.abs()), "t{t}: {} vs {want}", o[t]);
        }
    }

    #[test]
    fn hip_kv_store_uses_device_position() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let (row, pos) = (256usize, 5usize);
        let src: Vec<f32> = (0..row).map(|i| i as f32 + 0.5).collect();
        let bsrc = ctx.buffer_from_slice(&src).unwrap();
        let bpos = ctx.buffer_from_slice(&[0u32, pos as u32, 0u32]).unwrap();
        let dst = ctx.alloc_buffer(row * 8 * 4).unwrap();
        dst.zero().unwrap();
        hops.kv_store(&stream, &dst, &bsrc, &bpos, row as u32, 1).unwrap();
        stream.synchronize().unwrap();
        let mut out = vec![0f32; row * 8];
        dst.download(bytemuck::cast_slice_mut(&mut out)).unwrap();
        for i in 0..row * 8 {
            let want = if i / row == pos { src[i - pos * row] } else { 0.0 };
            assert_eq!(out[i], want, "i{i}");
        }
    }

    #[test]
    fn hip_rms_norm_strided_q8_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(31);
        let (rows, n) = (4usize, 2048usize);
        let x: Vec<f32> = (0..rows * n).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..rows * n).map(|_| rng.f()).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let by1 = ctx.alloc_buffer(rows * n * 4).unwrap();
        let by2 = ctx.alloc_buffer(rows * n * 4).unwrap();
        let bq1 = ctx.alloc_buffer(rows * n).unwrap();
        let bs1 = ctx.alloc_buffer(rows * n / 32 * 16).unwrap();
        let bq2 = ctx.alloc_buffer(rows * n).unwrap();
        let bs2 = ctx.alloc_buffer(rows * n / 32 * 16).unwrap();
        let eps = 1e-6f32;
        // The exact sequence hc_mix_dev used before: one strided norm per stream, then quant_q8.
        for s in 0..rows {
            let ws = bw.sub_buffer(s * n * 4, n * 4).unwrap();
            moe.rms_norm_strided(&stream, &bx, (s * n) as u32, n as u32, &ws, &by1, (s * n) as u32, n as u32, n as u32, 1, eps)
                .unwrap();
        }
        kernels.quant_q8(&stream, &by1, &bq1, &bs1, (rows * n / 32) as u32).unwrap();
        moe.rms_norm_strided_q8(&stream, &bx, 0, n as u32, &bw, n as u32, &by2, 0, n as u32, &bq2, &bs2, n as u32, rows as u32, eps)
            .unwrap();
        stream.synchronize().unwrap();
        let (mut y1, mut y2) = (vec![0f32; rows * n], vec![0f32; rows * n]);
        by1.download(bytemuck::cast_slice_mut(&mut y1)).unwrap();
        by2.download(bytemuck::cast_slice_mut(&mut y2)).unwrap();
        assert_eq!(y1, y2, "norm output differs");
        let (mut q1, mut q2) = (vec![0u8; rows * n], vec![0u8; rows * n]);
        bq1.download(&mut q1).unwrap();
        bq2.download(&mut q2).unwrap();
        assert_eq!(q1, q2, "q8 data differs");
        let (mut s1, mut s2) = (vec![0u8; rows * n / 32 * 16], vec![0u8; rows * n / 32 * 16]);
        bs1.download(&mut s1).unwrap();
        bs2.download(&mut s2).unwrap();
        assert_eq!(s1, s2, "q8 scales differ");
    }

    #[test]
    fn hip_hc_lo_q8_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(17);
        let (hc, n) = (4usize, 8196usize);
        let li: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let bli = ctx.buffer_from_slice(&li).unwrap();
        let b_inp1 = ctx.alloc_buffer(n * 4).unwrap();
        let b_inj1 = ctx.alloc_buffer(hc * 4).unwrap();
        let b_inp2 = ctx.alloc_buffer(n * 4).unwrap();
        let b_inj2 = ctx.alloc_buffer(hc * 4).unwrap();
        let bq1 = ctx.alloc_buffer(n).unwrap();
        let bs1 = ctx.alloc_buffer(n / 32 * 16).unwrap();
        let bq2 = ctx.alloc_buffer(n).unwrap();
        let bs2 = ctx.alloc_buffer(n / 32 * 16).unwrap();
        kernels.hc_lo(&stream, &bli, &b_inp1, &b_inj1, n as u32, hc as u32, true, 1).unwrap();
        kernels.quant_q8(&stream, &b_inp1, &bq1, &bs1, ((n - hc) / 32) as u32).unwrap();
        kernels.hc_lo_q8(&stream, &bli, &b_inp2, &b_inj2, &bq2, &bs2, n as u32, hc as u32, true).unwrap();
        stream.synchronize().unwrap();
        let (mut i1, mut i2) = (vec![0f32; n], vec![0f32; n]);
        b_inp1.download(bytemuck::cast_slice_mut(&mut i1)).unwrap();
        b_inp2.download(bytemuck::cast_slice_mut(&mut i2)).unwrap();
        assert_eq!(i1[..n - hc], i2[..n - hc], "f32 head differs");
        let (mut j1, mut j2) = (vec![0f32; hc], vec![0f32; hc]);
        b_inj1.download(bytemuck::cast_slice_mut(&mut j1)).unwrap();
        b_inj2.download(bytemuck::cast_slice_mut(&mut j2)).unwrap();
        assert_eq!(j1, j2, "inject differs");
        let (mut q1, mut q2) = (vec![0u8; n - hc], vec![0u8; n - hc]);
        bq1.download(&mut q1).unwrap();
        bq2.download(&mut q2).unwrap();
        assert_eq!(q1, q2, "q8 data differs");
        let (mut s1, mut s2) = (vec![0u8; (n - hc) / 32 * 16], vec![0u8; (n - hc) / 32 * 16]);
        bs1.download(&mut s1).unwrap();
        bs2.download(&mut s2).unwrap();
        assert_eq!(s1, s2, "q8 scales differ");
    }

    #[test]
    fn hip_graph_capture_and_replay() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let n = 512usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let w = vec![1.0f32; n];
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let by = ctx.alloc_buffer(n * 4).unwrap();

        let graph = stream
            .capture_graph(|s| kernels.rms_norm(s, &bx, &bw, &by, n as u32, 1, 1e-5))
            .unwrap();
        graph.launch(&stream).unwrap();
        stream.synchronize().unwrap();

        let mut y_gpu = vec![0f32; n];
        by.download(bytemuck::cast_slice_mut(&mut y_gpu)).unwrap();
        let mut y_cpu = vec![0f32; n];
        ocak_cpu::ops::rms_norm(&x, &w, &mut y_cpu, 1e-5);
        for i in 0..n {
            assert!((y_cpu[i] - y_gpu[i]).abs() < 1e-4);
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn hip_qmm_bench() {
        // Matches ocak-vk::tests::vk_qmm_tiled_bench (k=5120, m=17408, batch=256).
        let ctx = HipContext::new(0).expect("HIP init");
        eprintln!(
            "HIP device: {} ({}, {} CUs, wave={}, {:.1} GiB VRAM)",
            ctx.info.name,
            ctx.info.gcn_arch_name,
            ctx.info.cu_count,
            ctx.info.warp_size,
            ctx.info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let (k, m, batch) = (5120usize, 17408usize, 256usize);
        let x: Vec<f32> = (0..batch * k).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let n_blocks = (batch * k / 32) as u32;
        let bxq = ctx.alloc_buffer(batch * k).unwrap();
        let bxsc = ctx.alloc_buffer(n_blocks as usize * 16).unwrap();
        let by = ctx.alloc_buffer(batch * m * 4).unwrap();
        let ev0 = ctx.create_event(true).unwrap();
        let ev1 = ctx.create_event(true).unwrap();

        for (label, ty, mode) in [
            ("Q8_0", GgmlType::Q8_0, 0u8),
            ("Q4K", GgmlType::Q4K, 1u8),
            ("Q4K_g256", GgmlType::Q4K, 2u8),
        ] {
            let (be, bb) = ty.block().unwrap();
            let rb = (k / be) * bb;
            let raw: Vec<u8> = (0..m * rb).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F).collect();
            let bw = ctx.buffer_from_slice(&raw).unwrap();
            let iters = 20;
            let run_once = || match mode {
                0 => {
                    kernels.quant_q8(&stream, &bx, &bxq, &bxsc, n_blocks).unwrap();
                    kernels
                        .qmm_q8_0(&stream, &bw, &bxq, &bxsc, &by, k as u32, m as u32, batch as u32)
                        .unwrap();
                }
                1 => {
                    kernels.quant_q8(&stream, &bx, &bxq, &bxsc, n_blocks).unwrap();
                    kernels
                        .qmm_q4_k(&stream, &bw, &bxq, &bxsc, &by, k as u32, m as u32, batch as u32)
                        .unwrap();
                }
                _ => {
                    kernels.quant_q8_g256(&stream, &bx, &bxq, &bxsc, n_blocks).unwrap();
                    kernels
                        .qmm_q4_k_g256(&stream, &bw, &bxq, &bxsc, &by, k as u32, m as u32, batch as u32)
                        .unwrap();
                }
            };
            for _ in 0..2 {
                run_once();
            }
            stream.synchronize().unwrap();
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                run_once();
            }
            ev1.record(&stream).unwrap();
            ev1.synchronize().unwrap();
            let dt = (ev1.elapsed_ms(&ev0).unwrap() as f64 / 1e3) / iters as f64;
            let tflops = 2.0 * (k * m * batch) as f64 / dt / 1e12;
            eprintln!("HIP {label}: {:.3} ms  {:.2} TFLOPS", dt * 1e3, tflops);
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn hip_small_batch_bench() {
        // Matches ocak-vk::tests::vk_small_batch_bench (k=5120, m=17408, rotating 6 weight copies).
        let ctx = HipContext::new(0).expect("HIP init");
        let kernels = HipKernels::compile(&ctx).unwrap();
        let iq_kernels = HipIqKernels::compile(&ctx).unwrap();
        let iq_tbl = ctx.buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table()).unwrap();
        let stream = ctx.create_stream().unwrap();
        let (k, m) = (5120usize, 17408usize);
        let x: Vec<f32> = (0..8 * k).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bxq = ctx.alloc_buffer(8 * k).unwrap();
        let bxsc = ctx.alloc_buffer((8 * k / 32) * 16).unwrap();
        let by = ctx.alloc_buffer(8 * m * 4).unwrap();
        let ev0 = ctx.create_event(true).unwrap();
        let ev1 = ctx.create_event(true).unwrap();

        for (label, ty, hty) in [
            ("Q8_0", GgmlType::Q8_0, HipWType::Q8_0),
            ("Q4K", GgmlType::Q4K, HipWType::Q4K),
            ("Q2K", GgmlType::Q2K, HipWType::Q2K),
            ("IQ2S", GgmlType::IQ2S, HipWType::IQ2S),
            ("IQ2XS", GgmlType::IQ2XS, HipWType::IQ2XS),
            ("IQ1S", GgmlType::IQ1S, HipWType::IQ1S),
            ("IQ3S", GgmlType::IQ3S, HipWType::IQ3S),
        ] {
            let (be, bb) = ty.block().unwrap();
            let rb = (k / be) * bb;
            let raw: Vec<u8> = (0..m * rb).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 & 0x3F).collect();
            let bws: Vec<_> = (0..6).map(|_| ctx.buffer_from_slice(&raw).unwrap()).collect();

            for batch in [1u32, 2] {
                let nb = (batch as usize * k / 32) as u32;
                let run = |n: usize| {
                    for i in 0..n {
                        kernels.quant_q8(&stream, &bx, &bxq, &bxsc, nb).unwrap();
                        if hty.is_iq() {
                            iq_kernels
                                .qmv(hty, &stream, &bws[i % 6], &bxq, &bxsc, &by, &iq_tbl, k as u32, m as u32, batch)
                                .unwrap();
                        } else {
                            kernels
                                .qmv(hty, &stream, &bws[i % 6], &bx, &bxq, &bxsc, &by, k as u32, m as u32, batch)
                                .unwrap();
                        }
                    }
                };
                run(30);
                stream.synchronize().unwrap();
                let mut best_dt = f64::MAX;
                for _ in 0..5 {
                    ev0.record(&stream).unwrap();
                    run(60);
                    ev1.record(&stream).unwrap();
                    ev1.synchronize().unwrap();
                    let dt = (ev1.elapsed_ms(&ev0).unwrap() as f64 / 1e3) / 60.0;
                    best_dt = best_dt.min(dt);
                }
                eprintln!(
                    "HIP {label} batch={batch}: {:.1} us  ({:.0} GB/s weights)",
                    best_dt * 1e6,
                    raw.len() as f64 / best_dt / 1e9
                );
            }
        }
    }

    /// The HIP expert cache (moe_cache_resolve + moe_cache_fill) against a CPU model of the same LRU policy.
    #[test]
    fn hip_expert_cache_matches_lru_model() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        for (n_exp, n_used, n_slots, dups) in [(40usize, 8usize, 12usize, false), (40, 16, 20, true), (40, 32, 34, true)] {
            let (a_v4, b_v4) = (96usize, 40usize);
            let (aw, bw) = (a_v4 * 4, b_v4 * 4);
            let src_a_data: Vec<u32> = (0..n_exp * aw).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
            let src_b_data: Vec<u32> = (0..n_exp * bw).map(|i| (i as u32).wrapping_mul(40503) ^ 0xABCD).collect();
            let src_a = ctx.host_mapped_buffer_from_slice(&src_a_data).unwrap();
            let src_b = ctx.host_mapped_buffer_from_slice(&src_b_data).unwrap();
            let dst_a = ctx.alloc_buffer(n_slots * aw * 4).unwrap();
            let dst_b = ctx.alloc_buffer(n_slots * bw * 4).unwrap();
            let state = ctx.alloc_buffer((1 + n_exp + 2 * n_slots + 2) * 4).unwrap();
            state.zero().unwrap();
            let bids = ctx.alloc_buffer(n_used * 4).unwrap();
            let bslots = ctx.alloc_buffer(n_used * 4).unwrap();
            let bmiss = ctx.alloc_buffer((1 + 2 * n_used) * 4).unwrap();
            let (mut table, mut owner, mut stamp, mut clock) =
                (vec![None::<usize>; n_exp], vec![None::<usize>; n_slots], vec![0u32; n_slots], 0u32);
            let mut seed = 12345u64;
            let mut next = move || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize
            };
            let mut total_miss = 0;
            for step in 0..200 {
                let mut ids: Vec<usize> = Vec::new();
                while ids.len() < n_used {
                    let e = if next() % 3 == 0 { next() % n_exp } else { next() % 14 };
                    if dups || !ids.contains(&e) {
                        ids.push(e);
                    }
                }
                clock += 1;
                let mut want = vec![0usize; n_used];
                let mut pending = Vec::new();
                for (i, &e) in ids.iter().enumerate() {
                    match table[e] {
                        Some(s) => {
                            stamp[s] = clock;
                            want[i] = s;
                        }
                        None => pending.push(i),
                    }
                }
                for &i in &pending {
                    if let Some(s) = table[ids[i]] {
                        want[i] = s;
                        continue;
                    }
                    let v = (0..n_slots).filter(|&s| stamp[s] != clock).min_by_key(|&s| (stamp[s], s)).unwrap();
                    if let Some(old) = owner[v] {
                        table[old] = None;
                    }
                    table[ids[i]] = Some(v);
                    owner[v] = Some(ids[i]);
                    stamp[v] = clock;
                    want[i] = v;
                    total_miss += 1;
                }
                let ids32: Vec<u32> = ids.iter().map(|&e| e as u32).collect();
                bids.upload(bytemuck::cast_slice(&ids32)).unwrap();
                moe.moe_cache_resolve(&stream, &bids, &state, &bslots, &bmiss, n_used as u32, n_exp as u32, n_slots as u32)
                    .unwrap();
                moe.moe_cache_fill(
                    &stream,
                    &bmiss,
                    &src_a,
                    &dst_a,
                    &src_b,
                    &dst_b,
                    a_v4 as u32,
                    b_v4 as u32,
                    n_used as u32,
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut got = vec![0u32; n_used];
                bslots.download(bytemuck::cast_slice_mut(&mut got)).unwrap();
                let mut a = vec![0u32; n_slots * aw];
                let mut b = vec![0u32; n_slots * bw];
                dst_a.download(bytemuck::cast_slice_mut(&mut a)).unwrap();
                dst_b.download(bytemuck::cast_slice_mut(&mut b)).unwrap();
                for (i, &e) in ids.iter().enumerate() {
                    assert_eq!(got[i] as usize, want[i], "n_used {n_used} step {step} id {i}: slot");
                    let s = got[i] as usize;
                    assert_eq!(&a[s * aw..(s + 1) * aw], &src_a_data[e * aw..(e + 1) * aw], "step {step} a {e}");
                    assert_eq!(&b[s * bw..(s + 1) * bw], &src_b_data[e * bw..(e + 1) * bw], "step {step} b {e}");
                }
            }
            assert!(total_miss > 50, "test must exercise eviction ({total_miss} misses)");
        }
    }

    #[test]
    fn hip_moe_ops_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let iq_tbl = ctx.buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table()).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(4242);

        // 1. moe_topk + moe_group + moe_topk_softmax + edge cases (ties, NaN, -inf) + qmv_f32_wg
        let (n_exp, n_used, batch) = (16usize, 4usize, 6usize);
        let logits: Vec<f32> = (0..batch * n_exp).map(|_| rng.f() * 2.0).collect();
        let bias: Vec<f32> = (0..n_exp).map(|_| rng.f() * 0.2).collect();
        let blog = ctx.buffer_from_slice(&logits).unwrap();
        let bbias = ctx.buffer_from_slice(&bias).unwrap();
        let bids = ctx.alloc_buffer(batch * n_used * 4).unwrap();
        let bwts = ctx.alloc_buffer(batch * n_used * 4).unwrap();
        moe.moe_topk(
            &stream,
            &blog,
            &bbias,
            &bids,
            &bwts,
            n_exp as u32,
            n_used as u32,
            true,
            true,
            1.5,
            batch as u32,
        )
        .unwrap();
        let cap = (batch * n_used) as u32;
        let blist = ctx.alloc_buffer((n_exp * (cap as usize + 1)) * 4).unwrap();
        moe.moe_group(&stream, &bids, &blist, cap, n_exp as u32, cap).unwrap();
        stream.synchronize().unwrap();
        let mut ids = vec![0u32; batch * n_used];
        let mut wts = vec![0f32; batch * n_used];
        bids.download(bytemuck::cast_slice_mut(&mut ids)).unwrap();
        bwts.download(bytemuck::cast_slice_mut(&mut wts)).unwrap();
        for b in 0..batch {
            let sum: f32 = wts[b * n_used..(b + 1) * n_used].iter().sum();
            assert!((sum - 1.5).abs() < 1e-4, "moe_topk weight sum {sum} != 1.5");
            // Verify CPU exact top-k ids against GPU ballot topk.
            let mut scored: Vec<(usize, f32)> = (0..n_exp)
                .map(|e| {
                    let p = 1.0f32 / (1.0f32 + (-logits[b * n_exp + e]).exp());
                    (e, p + bias[e])
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let expected_ids: Vec<u32> = scored[..n_used].iter().map(|&(e, _)| e as u32).collect();
            assert_eq!(ids[b * n_used..(b + 1) * n_used], expected_ids, "moe_topk ids mismatch batch {b}");
        }

        // Edge cases for moe_topk and moe_topk_softmax: ties, NaN, -inf, > 32 experts (160).
        let (ne_edge, nu_edge) = (160usize, 16usize);
        let mut lg_edge = vec![f32::NEG_INFINITY; ne_edge];
        lg_edge[5] = f32::NAN;
        lg_edge[40] = 2.5;
        lg_edge[41] = 2.5; // tie: 40 must beat 41
        lg_edge[100] = 3.0;
        lg_edge[159] = 1.0;
        let blog_e = ctx.buffer_from_slice(&lg_edge).unwrap();
        let bbias_e = ctx.buffer_from_slice(&vec![0.0f32; ne_edge]).unwrap();
        let bids_e = ctx.alloc_buffer(nu_edge * 4).unwrap();
        let bwts_e = ctx.alloc_buffer(nu_edge * 4).unwrap();
        moe.moe_topk_softmax(&stream, &blog_e, &bids_e, &bwts_e, ne_edge as u32, nu_edge as u32, 1.0, None, 1)
            .unwrap();
        stream.synchronize().unwrap();
        let mut got_ids_e = vec![0u32; nu_edge];
        bids_e.download(bytemuck::cast_slice_mut(&mut got_ids_e)).unwrap();
        // 100 (3.0), 40 (2.5), 41 (2.5), 159 (1.0) come first; remaining -inf entries beat NaN (5), excluding 5 from top 16.
        assert_eq!(
            &got_ids_e[..4],
            &[100, 40, 41, 159],
            "softmax topk ties/order mismatch: {got_ids_e:?}"
        );
        assert!(!got_ids_e.contains(&5), "NaN expert must rank after -inf: {got_ids_e:?}");

        moe.moe_topk(
            &stream,
            &blog_e,
            &bbias_e,
            &bids_e,
            &bwts_e,
            ne_edge as u32,
            nu_edge as u32,
            true,
            true,
            1.0,
            1,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bids_e.download(bytemuck::cast_slice_mut(&mut got_ids_e)).unwrap();
        assert_eq!(
            &got_ids_e[..4],
            &[100, 40, 41, 159],
            "sigmoid topk ties/order mismatch: {got_ids_e:?}"
        );
        assert!(!got_ids_e.contains(&5), "sigmoid NaN expert must rank after -inf: {got_ids_e:?}");

        // Cross-warp NaN-vs--inf and NaN-vs-NaN tiebreak (64 experts, top 4, only expert 45 is finite/-inf).
        let mut lg_nan = vec![f32::NAN; 64];
        lg_nan[45] = f32::NEG_INFINITY;
        let blog_nan = ctx.buffer_from_slice(&lg_nan).unwrap();
        let bbias_nan = ctx.buffer_from_slice(&vec![0.0f32; 64]).unwrap();
        let bids_nan = ctx.alloc_buffer(4 * 4).unwrap();
        let bwts_nan = ctx.alloc_buffer(4 * 4).unwrap();
        moe.moe_topk_softmax(&stream, &blog_nan, &bids_nan, &bwts_nan, 64, 4, 1.0, None, 1)
            .unwrap();
        stream.synchronize().unwrap();
        let mut got_nan = [0u32; 4];
        bids_nan.download(bytemuck::cast_slice_mut(&mut got_nan)).unwrap();
        assert_eq!(got_nan, [45, 0, 1, 2], "softmax -inf must beat cross-warp NaNs: {got_nan:?}");
        moe.moe_topk(&stream, &blog_nan, &bbias_nan, &bids_nan, &bwts_nan, 64, 4, true, true, 1.0, 1)
            .unwrap();
        stream.synchronize().unwrap();
        bids_nan.download(bytemuck::cast_slice_mut(&mut got_nan)).unwrap();
        assert_eq!(got_nan, [45, 0, 1, 2], "sigmoid -inf must beat cross-warp NaNs: {got_nan:?}");

        // Softmax weight check on clean random logits (160 experts, 16 used).
        let (ne_sm, nu_sm, b_sm) = (160usize, 16usize, 4usize);
        let lg_sm: Vec<f32> = (0..b_sm * ne_sm).map(|_| rng.f() * 3.0).collect();
        let blog_sm = ctx.buffer_from_slice(&lg_sm).unwrap();
        let bids_sm = ctx.alloc_buffer(b_sm * nu_sm * 4).unwrap();
        let bwts_sm = ctx.alloc_buffer(b_sm * nu_sm * 4).unwrap();
        moe.moe_topk_softmax(
            &stream,
            &blog_sm,
            &bids_sm,
            &bwts_sm,
            ne_sm as u32,
            nu_sm as u32,
            2.0,
            None,
            b_sm as u32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut sm_ids = vec![0u32; b_sm * nu_sm];
        let mut sm_wts = vec![0f32; b_sm * nu_sm];
        bids_sm.download(bytemuck::cast_slice_mut(&mut sm_ids)).unwrap();
        bwts_sm.download(bytemuck::cast_slice_mut(&mut sm_wts)).unwrap();
        for b in 0..b_sm {
            let mut scored: Vec<(usize, f32)> = (0..ne_sm).map(|e| (e, lg_sm[b * ne_sm + e])).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let exp_ids: Vec<u32> = scored[..nu_sm].iter().map(|&(e, _)| e as u32).collect();
            assert_eq!(sm_ids[b * nu_sm..(b + 1) * nu_sm], exp_ids);
            let sum: f32 = sm_wts[b * nu_sm..(b + 1) * nu_sm].iter().sum();
            assert!((sum - 2.0).abs() < 1e-4, "moe_topk_softmax sum {sum} != 2.0");
        }

        // Softmax top-k with per-expert output scale (`escale`, Gemma 4 MoE) + `geglu_split`
        let esc: Vec<f32> = (0..ne_sm).map(|i| 0.5 + ((i * 13) % 7) as f32 * 0.1).collect();
        let besc = ctx.buffer_from_slice(&esc).unwrap();
        moe.moe_topk_softmax(
            &stream,
            &blog_sm,
            &bids_sm,
            &bwts_sm,
            ne_sm as u32,
            nu_sm as u32,
            1.5,
            Some(&besc),
            b_sm as u32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bids_sm.download(bytemuck::cast_slice_mut(&mut sm_ids)).unwrap();
        bwts_sm.download(bytemuck::cast_slice_mut(&mut sm_wts)).unwrap();
        for b in 0..b_sm {
            let mut scored: Vec<(usize, f32)> = (0..ne_sm).map(|e| (e, lg_sm[b * ne_sm + e])).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mx = scored[0].1;
            let exps: Vec<f32> = scored[..nu_sm].iter().map(|&(_, l)| (l - mx).exp()).collect();
            let wsum: f32 = exps.iter().sum();
            for k in 0..nu_sm {
                let id = scored[k].0;
                assert_eq!(sm_ids[b * nu_sm + k], id as u32);
                let want = (exps[k] / wsum) * 1.5 * esc[id];
                assert!(
                    (sm_wts[b * nu_sm + k] - want).abs() < 1e-5,
                    "escale[{b},{k}]: got={} want={want}",
                    sm_wts[b * nu_sm + k]
                );
            }
        }

        let (gs_rows, gs_ff) = (5usize, 96usize);
        let gu: Vec<f32> = (0..gs_rows * 2 * gs_ff).map(|_| rng.f() * 2.0).collect();
        let bgu = ctx.buffer_from_slice(&gu).unwrap();
        let bgo = ctx.alloc_buffer(gs_rows * gs_ff * 4).unwrap();
        moe.geglu_split(&stream, &bgu, &bgo, gs_rows as u32, gs_ff as u32).unwrap();
        stream.synchronize().unwrap();
        let mut go = vec![0f32; gs_rows * gs_ff];
        bgo.download(bytemuck::cast_slice_mut(&mut go)).unwrap();
        for r in 0..gs_rows {
            for c in 0..gs_ff {
                let g = gu[r * 2 * gs_ff + c];
                let u = gu[r * 2 * gs_ff + gs_ff + c];
                let t = (0.797_884_6_f32 * (g + 0.044715 * g * g * g)).clamp(-20.0, 20.0);
                let want = 0.5 * g * (1.0 + t.tanh()) * u;
                assert!((go[r * gs_ff + c] - want).abs() < 1e-5, "geglu_split[{r},{c}]");
            }
        }

        // qmv_f32_wg parity (batch 1 and batch 3)
        let (wk, wm) = (2048usize, 64usize);
        let rw: Vec<f32> = (0..wm * wk).map(|_| rng.f()).collect();
        let b_rw = ctx.buffer_from_slice(&rw).unwrap();
        for wbatch in [1usize, 3usize] {
            let rx: Vec<f32> = (0..wbatch * wk).map(|_| rng.f()).collect();
            let b_rx = ctx.buffer_from_slice(&rx).unwrap();
            let b_ry = ctx.alloc_buffer(wbatch * wm * 4).unwrap();
            moe.qmv_f32_wg(&stream, &b_rw, &b_rx, &b_ry, wk as u32, wm as u32, wbatch as u32)
                .unwrap();
            stream.synchronize().unwrap();
            let mut y_got = vec![0f32; wbatch * wm];
            b_ry.download(bytemuck::cast_slice_mut(&mut y_got)).unwrap();
            for t in 0..wbatch {
                for r in 0..wm {
                    let ref_v: f32 = rw[r * wk..(r + 1) * wk]
                        .iter()
                        .zip(&rx[t * wk..(t + 1) * wk])
                        .map(|(a, b)| a * b)
                        .sum();
                    assert!(
                        (y_got[t * wm + r] - ref_v).abs() < 1e-2,
                        "qmv_f32_wg batch={wbatch} t={t} r={r}: got={} ref={ref_v}",
                        y_got[t * wm + r]
                    );
                }
            }
        }

        // 2. qmv_id_batch + qmm_grouped + sdot4 q8 variants (IQ3_XXS, IQ3_S, NVFP4, Q4_K, Q6_K, Q8_0)
        let kernels = HipKernels::compile(&ctx).unwrap();
        for (ty, hty) in [
            (GgmlType::IQ3XXS, HipWType::IQ3XXS),
            (GgmlType::IQ2XXS, HipWType::IQ2XXS),
            (GgmlType::IQ2XS, HipWType::IQ2XS),
            (GgmlType::IQ2S, HipWType::IQ2S),
            (GgmlType::IQ1M, HipWType::IQ1M),
            (GgmlType::IQ3S, HipWType::IQ3S),
            (GgmlType::NVFP4, HipWType::NVFP4),
            (GgmlType::Q4K, HipWType::Q4K),
            (GgmlType::Q6K, HipWType::Q6K),
            (GgmlType::Q8_0, HipWType::Q8_0),
        ] {
            let (k, m, n_groups) = (256usize, 40usize, 4usize);
            let slice_bytes = ty.row_bytes(k).unwrap() * m;
            let mut w_all = Vec::with_capacity(slice_bytes * n_groups);
            for _ in 0..n_groups {
                w_all.extend_from_slice(&rand_weights(ty, k, m, &mut rng));
            }
            let x: Vec<f32> = (0..n_groups * k).map(|_| rng.f()).collect();
            let g_ids: Vec<u32> = (0..n_groups as u32).collect();
            let bw = ctx.host_mapped_buffer_from_slice(&w_all).unwrap(); // also tests GTT host-mapped buffer!
            let bx = ctx.buffer_from_slice(&x).unwrap();
            let bxq = ctx.alloc_buffer(n_groups * k).unwrap();
            let bxsc = ctx.alloc_buffer((n_groups * k / 32) * 16).unwrap();
            let bgids = ctx.buffer_from_slice(&g_ids).unwrap();
            let by_id = ctx.alloc_buffer(n_groups * m * 4).unwrap();
            let by_id_q8 = ctx.alloc_buffer(n_groups * m * 4).unwrap();
            let by_grp = ctx.alloc_buffer(n_groups * m * 4).unwrap();
            let by_grp_q8 = ctx.alloc_buffer(n_groups * m * 4).unwrap();

            kernels.quant_q8(&stream, &bx, &bxq, &bxsc, (n_groups * k / 32) as u32).unwrap();
            moe.qmv_id_batch(
                &stream,
                hty,
                &bw,
                &iq_tbl,
                &bgids,
                0,
                n_groups as u32,
                &bx,
                0,
                k as u32,
                &by_id,
                0,
                k as u32,
                m as u32,
                slice_bytes as u64,
            )
            .unwrap();
            assert!(moe
                .qmv_id_q8_batch(
                    &stream,
                    hty,
                    &bw,
                    &bxq,
                    &bxsc,
                    &iq_tbl,
                    &bgids,
                    0,
                    n_groups as u32,
                    &by_id_q8,
                    0,
                    k as u32,
                    m as u32,
                    slice_bytes as u64,
                    (k / 32) as u32
                )
                .unwrap());
            moe.qmm_grouped(
                &stream,
                hty,
                &bw,
                &iq_tbl,
                slice_bytes as u64,
                &bx,
                0,
                k as u32,
                1,
                &by_grp,
                0,
                k as u32,
                m as u32,
                n_groups as u32,
                None,
                1,
            )
            .unwrap();
            let grp_q8 = moe
                .qmm_grouped_q8(
                    &stream,
                    hty,
                    &bw,
                    &bxq,
                    &bxsc,
                    &iq_tbl,
                    slice_bytes as u64,
                    1,
                    &by_grp_q8,
                    0,
                    k as u32,
                    m as u32,
                    n_groups as u32,
                    None,
                    1
                )
                .unwrap();
            // Grouped Q8 kernels exist for all sdot4-specialised types here (incl. IQ1_M).
            assert!(grp_q8, "{hty:?} qmm_grouped_q8 unavailable");
            stream.synchronize().unwrap();

            let mut out_id = vec![0f32; n_groups * m];
            let mut out_id_q8 = vec![0f32; n_groups * m];
            let mut out_grp = vec![0f32; n_groups * m];
            let mut out_grp_q8 = vec![0f32; n_groups * m];
            by_id.download(bytemuck::cast_slice_mut(&mut out_id)).unwrap();
            by_id_q8.download(bytemuck::cast_slice_mut(&mut out_id_q8)).unwrap();
            by_grp.download(bytemuck::cast_slice_mut(&mut out_grp)).unwrap();
            by_grp_q8.download(bytemuck::cast_slice_mut(&mut out_grp_q8)).unwrap();
            let rb = ty.row_bytes(k).unwrap();
            let mut row_f32 = vec![0f32; k];
            let mut ref_all = vec![0f32; n_groups * m];
            for g in 0..n_groups {
                for r in 0..m {
                    let off = g * slice_bytes + r * rb;
                    ocak_gguf::quant::dequantize_row(ty, &w_all[off..off + rb], &mut row_f32, k);
                    ref_all[g * m + r] = row_f32.iter().zip(&x[g * k..(g + 1) * k]).map(|(a, b)| a * b).sum();
                }
            }
            let scale = ref_all.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
            for idx in 0..n_groups * m {
                let ref_v = ref_all[idx];
                assert!(
                    (out_id[idx] - ref_v).abs() < 1e-3,
                    "{ty:?} qmv_id mismatch: {} vs {ref_v}",
                    out_id[idx]
                );
                assert!(
                    (out_grp[idx] - ref_v).abs() < 1e-3,
                    "{ty:?} qmm_grouped mismatch: {} vs {ref_v}",
                    out_grp[idx]
                );
                assert!(
                    (out_id_q8[idx] - ref_v).abs() < 0.02 * scale,
                    "{ty:?} qmv_id_q8 mismatch: {} vs {ref_v} (scale={scale})",
                    out_id_q8[idx]
                );
                if grp_q8 {
                    assert!(
                        (out_grp_q8[idx] - ref_v).abs() < 0.02 * scale,
                        "{ty:?} qmm_grouped_q8 mismatch: {} vs {ref_v} (scale={scale})",
                        out_grp_q8[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn hip_qmmg_skips_dead_columns_bitwise() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let iq_tbl = ctx.buffer_from_slice(&ocak_gguf::iq_tables::packed_gpu_table()).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(7711);
        let (k, m, n_groups) = (512usize, 40usize, 8usize);
        // Uneven per-group counts: empty group, counts below/at/above one 32-column tile.
        let counts = [0usize, 1, 3, 7, 8, 17, 33, 11];
        let n_tokens: usize = counts.iter().sum();
        let cap = n_tokens;
        for (ty, hty) in [
            (GgmlType::IQ3S, HipWType::IQ3S),
            (GgmlType::IQ3XXS, HipWType::IQ3XXS),
            (GgmlType::IQ2XXS, HipWType::IQ2XXS),
            (GgmlType::IQ2XS, HipWType::IQ2XS),
            (GgmlType::IQ2S, HipWType::IQ2S),
            (GgmlType::IQ1M, HipWType::IQ1M),
            (GgmlType::Q8_0, HipWType::Q8_0),
            (GgmlType::Q6K, HipWType::Q6K),
            (GgmlType::Q4K, HipWType::Q4K),
            (GgmlType::NVFP4, HipWType::NVFP4),
        ] {
            let rb = ty.row_bytes(k).unwrap();
            let slice_bytes = rb * m;
            let mut w_all = Vec::with_capacity(slice_bytes * n_groups);
            for _ in 0..n_groups {
                w_all.extend_from_slice(&rand_weights(ty, k, m, &mut rng));
            }
            let bw = ctx.buffer_from_slice(&w_all).unwrap();
            let x: Vec<f32> = (0..n_tokens * k).map(|_| rng.f()).collect();
            let bx = ctx.buffer_from_slice(&x).unwrap();
            let bxq = ctx.alloc_buffer(n_tokens * k).unwrap();
            let bxsc = ctx.alloc_buffer((n_tokens * k / 32) * 16).unwrap();
            kernels.quant_q8(&stream, &bx, &bxq, &bxsc, (n_tokens * k / 32) as u32).unwrap();
            // Dequantized reference per (group, row, token).
            let mut row_f32 = vec![0f32; k];
            let mut dots = vec![0f32; n_groups * m * n_tokens];
            for g in 0..n_groups {
                for r in 0..m {
                    let off = g * slice_bytes + r * rb;
                    ocak_gguf::quant::dequantize_row(ty, &w_all[off..off + rb], &mut row_f32, k);
                    for t in 0..n_tokens {
                        dots[(g * m + r) * n_tokens + t] =
                            row_f32.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| a * b).sum();
                    }
                }
            }
            for x_div in [1usize, 2usize] {
                let mut entries: Vec<Vec<u32>> = Vec::new();
                let mut tok = 0usize;
                for &c in &counts {
                    entries.push((0..c).map(|j| ((tok + j) * x_div + (j % x_div)) as u32).collect());
                    tok += c;
                }
                let max_entry = entries.iter().flatten().copied().max().unwrap_or(0) as usize;
                let y_rows = max_entry + 1;
                let mut list = vec![0u32; n_groups + n_groups * cap];
                for (g, ents) in entries.iter().enumerate() {
                    list[g] = ents.len() as u32;
                    for (j, &e) in ents.iter().enumerate() {
                        list[n_groups + g * cap + j] = e;
                    }
                }
                let blist = ctx.buffer_from_slice(&list).unwrap();
                let prev_gate = std::env::var("OCAK_HIP_QMMG_GATE").ok();
                let mut outs = Vec::new();
                for gate in ["0", "1"] {
                    std::env::set_var("OCAK_HIP_QMMG_GATE", gate);
                    let by = ctx.alloc_buffer(y_rows * m * 4).unwrap();
                    let ok = moe
                        .qmm_grouped_q8(
                            &stream,
                            hty,
                            &bw,
                            &bxq,
                            &bxsc,
                            &iq_tbl,
                            slice_bytes as u64,
                            x_div as u32,
                            &by,
                            0,
                            k as u32,
                            m as u32,
                            n_groups as u32,
                            Some(&blist),
                            n_tokens as u32,
                        )
                        .unwrap();
                    assert!(ok, "{hty:?} qmm_grouped_q8 unavailable");
                    stream.synchronize().unwrap();
                    let mut out = vec![0f32; y_rows * m];
                    by.download(bytemuck::cast_slice_mut(&mut out)).unwrap();
                    outs.push(out);
                }
                match prev_gate {
                    Some(v) => std::env::set_var("OCAK_HIP_QMMG_GATE", v),
                    None => std::env::remove_var("OCAK_HIP_QMMG_GATE"),
                }
                for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{hty:?} x_div={x_div} gate mismatch at {i}: {a} vs {b}");
                }
                let mut scale = 0f32;
                for (g, ents) in entries.iter().enumerate() {
                    for &e in ents {
                        let t = e as usize / x_div;
                        for r in 0..m {
                            scale = scale.max(dots[(g * m + r) * n_tokens + t].abs());
                        }
                    }
                }
                let scale = scale.max(1e-3);
                for (g, ents) in entries.iter().enumerate() {
                    for &e in ents {
                        let t = e as usize / x_div;
                        for r in 0..m {
                            let got = outs[1][e as usize * m + r];
                            let ref_v = dots[(g * m + r) * n_tokens + t];
                            assert!(
                                (got - ref_v).abs() < 0.02 * scale,
                                "{hty:?} x_div={x_div} g={g} entry={e} row={r}: got={got} ref={ref_v} scale={scale}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn offline_rtc_cache_and_gfx_arch_validation() {
        // gfx_arch validation
        assert!(rtc::validate_gfx_arch("gfx1031").is_ok());
        assert!(rtc::validate_gfx_arch("gfx1100").is_ok());
        assert!(rtc::validate_gfx_arch("").is_err());
        assert!(rtc::validate_gfx_arch("gfx").is_err());
        assert!(rtc::validate_gfx_arch("sm_89").is_err());
        assert!(rtc::validate_gfx_arch("gfx1031:xnack-").is_err());

        // cache_key distinguishes version, arch, unit_name, opts, source
        let k1 = rtc::cache_key((6, 2), "", "gfx1031", "a.hip", &["-O3"], "src");
        let k2 = rtc::cache_key((6, 3), "", "gfx1031", "a.hip", &["-O3"], "src");
        let k3 = rtc::cache_key((6, 2), "", "gfx1100", "a.hip", &["-O3"], "src");
        let k4 = rtc::cache_key((6, 2), "", "gfx1031", "b.hip", &["-O3"], "src");
        let k5 = rtc::cache_key((6, 2), "", "gfx1031", "a.hip", &["-O2"], "src");
        let k6 = rtc::cache_key((6, 2), "", "gfx1031", "a.hip", &["-O3"], "src2");
        let k7 = rtc::cache_key((6, 2), "/opt/rocm/lib/libamd_comgr.so.3:1:2;", "gfx1031", "a.hip", &["-O3"], "src");
        for other in [&k2, &k3, &k4, &k5, &k6, &k7] {
            assert_ne!(&k1, other);
        }

        // cache write/read/corrupt/concurrent
        let dir = std::env::temp_dir().join(format!("ocak-hip-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("test.hsaco");
        let payload = b"fake-hsaco-payload-bytes-0123456789".to_vec();
        rtc::write_cache_file(&path, &payload).unwrap();
        assert_eq!(rtc::read_cache_file(&path).as_deref(), Some(payload.as_slice()));

        // Corrupt magic
        let mut raw = std::fs::read(&path).unwrap();
        raw[0] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();
        assert!(rtc::read_cache_file(&path).is_none());

        // Corrupt payload byte (sha256 mismatch)
        rtc::write_cache_file(&path, &payload).unwrap();
        let mut raw = std::fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        std::fs::write(&path, &raw).unwrap();
        assert!(rtc::read_cache_file(&path).is_none());

        // Truncated file
        raw.truncate(12);
        std::fs::write(&path, &raw).unwrap();
        assert!(rtc::read_cache_file(&path).is_none());

        // Concurrent writers
        let p_ref = &path;
        let pay_ref = &payload;
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(move || {
                    for _ in 0..10 {
                        rtc::write_cache_file(p_ref, pay_ref).unwrap();
                        if let Some(got) = rtc::read_cache_file(p_ref) {
                            assert_eq!(got, *pay_ref);
                        }
                    }
                });
            }
        });
        assert_eq!(rtc::read_cache_file(&path).as_deref(), Some(payload.as_slice()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Round `v` as a KV plane stores it: blocks of 32 values (8-bit, 4-bit, or RMS-calibrated 2-bit).
    fn kv_round(v: &[f32], bits: u8) -> Vec<f32> {
        let mut out = v.to_vec();
        for blk in out.chunks_mut(32) {
            if bits == 2 {
                let ss: f32 = blk.iter().map(|x| x * x).sum();
                let rms = (ss / blk.len().max(1) as f32).sqrt();
                let d = (rms * 0.9957).max(1e-20);
                for x in blk.iter_mut() {
                    let q = (*x / d + 2.0).floor().clamp(0.0, 3.0);
                    *x = (q - 1.5) * d;
                }
            } else if bits == 4 {
                let m = blk.iter().fold(0f32, |m, x| if x.abs() > m.abs() { *x } else { m });
                let (mut best, mut d, mut ic) = (0f32, 0f32, 0f32);
                for top in [7f32, 8.0] {
                    let (mut xq, mut qq) = (0f32, 0f32);
                    for x in blk.iter() {
                        let q = (x * (-top / m)).round().clamp(-8.0, 7.0);
                        xq += x * q;
                        qq += q * q;
                    }
                    if qq > 0.0 && xq * xq > best * qq {
                        (best, d, ic) = (xq * xq / qq, xq / qq, -top / m);
                    }
                }
                for x in blk.iter_mut() {
                    *x = (*x * ic).round().clamp(-8.0, 7.0) * d;
                }
            } else {
                let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
                let d = (amax / 127.0).max(1e-20);
                for x in blk.iter_mut() {
                    *x = (*x / d).round().clamp(-127.0, 127.0) * d;
                }
            }
        }
        out
    }

    /// The quantized KV layouts (`mode` 1 Q8, 2 K8+V4, 3 Q4, 4 K4+V2): kv_write bytes, then decode / split-K / prefill / slots
    /// attention against a CPU reference over the rounded values.
    fn hip_kv_layout_case(mode: u32) {
        let Some((_g, ctx)) = try_ctx() else { return };
        let ops = HipDenseOps::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(20261129);
        let (nh, nkv, hd, pos) = (8usize, 2usize, 64usize, 15usize);
        let kv_dim = nkv * hd;
        let n_pages = 4usize;
        let pt = vec![3u32, 1u32, 2u32, 0u32];
        let kbits: u8 = if mode >= 3 { 4 } else { 8 };
        let vbits: u8 = match mode {
            1 => 8,
            4 => 2,
            _ => 4,
        };
        let kw = if kbits == 4 { 5 } else { 9 };
        let vw = match vbits {
            2 => 3,
            4 => 5,
            _ => 9,
        };
        let (rowk, rowv) = (kv_dim.div_ceil(32) * kw, kv_dim.div_ceil(32) * vw);
        let page_words = 16 * (rowk + rowv);
        let bkv = ctx.alloc_buffer(n_pages * page_words * 4).unwrap();
        let bpt = ctx.buffer_from_slice(&pt).unwrap();

        let mut kvs_k = Vec::new();
        let mut kvs_v = Vec::new();
        let mut kv_cpu = vec![0f32; n_pages * 2 * 16 * kv_dim];
        for t in 0..=pos {
            let k: Vec<f32> = (0..kv_dim).map(|_| rng.f()).collect();
            let v: Vec<f32> = (0..kv_dim).map(|_| rng.f()).collect();
            let bk = ctx.buffer_from_slice(&k).unwrap();
            let bv = ctx.buffer_from_slice(&v).unwrap();
            ops.kv_write(&stream, &bk, &bv, &bkv, 0, &bpt, t as u32, kv_dim as u32, 1, mode)
                .unwrap();
            ocak_cpu::ops::kv_write(&kv_round(&k, kbits), &kv_round(&v, vbits), &mut kv_cpu, 0, &pt, t, kv_dim);
            kvs_k.push(k);
            kvs_v.push(v);
        }
        let q: Vec<f32> = (0..nh * hd).map(|_| rng.f()).collect();
        let bq = ctx.buffer_from_slice(&q).unwrap();
        let bo = ctx.alloc_buffer(nh * hd * 4).unwrap();
        ops.attention(
            &stream, &bq, &bkv, 0, &bpt, &bo, nh as u32, nkv as u32, hd as u32, pos as u32, 0, 1, mode, 0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();

        // Raw words must match ocak-vk kv_write.comp byte-for-byte.
        let mut words = vec![0u32; n_pages * page_words];
        bkv.download(bytemuck::cast_slice_mut(&mut words)).unwrap();
        for t in 0..=pos {
            let page = pt[t / 16] as usize;
            let slot = t % 16;
            for (plane, src) in [(0usize, kvs_k[t].as_slice()), (1usize, kvs_v[t].as_slice())] {
                let (bits, bw, row) = if plane == 0 { (kbits, kw, rowk) } else { (vbits, vw, rowv) };
                let head_words = (hd / 2).div_ceil(16) * bw;
                let plane_base = page * page_words + if plane == 0 { 0 } else { 16 * rowk };
                let row_base = plane_base + slot * row;
                for kvh in 0..nkv {
                    let base = row_base + kvh * head_words;
                    for blk in 0..(hd / 32) {
                        let s = kvh * hd + blk * 32;
                        if bits == 2 {
                            let ss: f32 = src[s..s + 32].iter().map(|x| x * x).sum();
                            let d = ((ss / 32.0).sqrt() * 0.9957).max(1e-20);
                            assert!(
                                (f32::from_bits(words[base + blk * bw + 2]) - d).abs() < 1e-6,
                                "mode {mode} q2 scale t={t} plane={plane} kvh={kvh} blk={blk}"
                            );
                            for wi in 0..2 {
                                let w = words[base + blk * bw + wi];
                                for j in 0..16 {
                                    let got = (w >> (2 * j)) & 3;
                                    let want = (src[s + wi * 16 + j] / d + 2.0).floor().clamp(0.0, 3.0) as u32;
                                    assert_eq!(got, want, "mode {mode} q2 t={t} plane={plane} kvh={kvh} blk={blk} wi={wi} j={j}");
                                }
                            }
                            continue;
                        }
                        if bits == 4 {
                            // No fixed scale to compare with (it is fitted): the block must be closer to the source than
                            // rounding with absmax / 7.
                            let x = &src[s..s + 32];
                            let d7 = x.iter().fold(0f32, |a, v| a.max(v.abs())) / 7.0;
                            let d = f32::from_bits(words[base + blk * bw + 4]);
                            let (mut err, mut err7) = (0f32, 0f32);
                            for (j, v) in x.iter().enumerate() {
                                let q = ((words[base + blk * bw + j / 8] >> (4 * (j % 8))) & 15) as i32 - 8;
                                err += (q as f32 * d - v).powi(2);
                                err7 += ((v / d7).round() * d7 - v).powi(2);
                            }
                            assert!(
                                err <= err7 * 1.001,
                                "mode {mode} q4 t={t} plane={plane} kvh={kvh} blk={blk}: error {err} vs {err7}"
                            );
                            continue;
                        }
                        let amax = src[s..s + 32].iter().map(|x| x.abs()).fold(0f32, f32::max);
                        let d = (amax / 127.0).max(1e-20);
                        assert_eq!(
                            f32::from_bits(words[base + blk * bw + bw - 1]),
                            d,
                            "mode {mode} scale t={t} plane={plane} kvh={kvh} blk={blk}"
                        );
                        for wi in 0..8 {
                            let w = words[base + blk * bw + wi];
                            for j in 0..4 {
                                let got = ((w >> (8 * j)) & 0xFF) as u8 as i8 as f32;
                                let want = (src[s + wi * 4 + j] / d).round().clamp(-127.0, 127.0);
                                assert_eq!(got, want, "mode {mode} byte t={t} plane={plane} kvh={kvh} blk={blk} wi={wi} j={j}");
                            }
                        }
                    }
                }
            }
        }

        let mut a_cpu = vec![0f32; nh * hd];
        ocak_cpu::ops::attention(&q, &kv_cpu, 0, &pt, &mut a_cpu, nh, nkv, hd, pos);
        let mut a_gpu = vec![0f32; nh * hd];
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 1e-2,
                "q8 attn[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }

        // The split-K, flash-prefill and multi-slot paths must read the same Q8 layout.
        let bmeta = ctx.buffer_from_slice(&[0u32, pos as u32]).unwrap();
        let bpout = ctx.alloc_buffer(nh * 8 * hd * 4).unwrap();
        let bpml = ctx.alloc_buffer(nh * 8 * 2 * 4).unwrap();
        ops.attention_decode_split_or_meta(
            &stream,
            &bq,
            &bkv,
            0,
            &bpt,
            0,
            Some(&bmeta),
            &bpout,
            &bpml,
            &bo,
            nh as u32,
            nkv as u32,
            hd as u32,
            0,
            8,
            mode,
            0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 1e-2,
                "q8 split attn[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }

        ops.attention_prefill(
            &stream, &bq, &bkv, 0, &bpt, &bo, nh as u32, nkv as u32, hd as u32, pos as u32, 0, 1, mode, 0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 1e-2,
                "q8 prefill attn[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }

        let bk_last = ctx.buffer_from_slice(&kvs_k[pos]).unwrap();
        let bv_last = ctx.buffer_from_slice(&kvs_v[pos]).unwrap();
        let bslot = ctx.buffer_from_slice(&[pos as u32, 0u32]).unwrap();
        ops.kv_write_slots(&stream, &bk_last, &bv_last, &bkv, 0, &bpt, &bslot, kv_dim as u32, 1, mode)
            .unwrap();
        ops.attention_slots(
            &stream, &bq, &bkv, 0, &bpt, &bslot, &bo, nh as u32, nkv as u32, hd as u32, 0, 1, mode, 0.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        bo.download(bytemuck::cast_slice_mut(&mut a_gpu)).unwrap();
        for i in 0..a_cpu.len() {
            assert!(
                (a_cpu[i] - a_gpu[i]).abs() < 1e-2,
                "q8 slots attn[{i}]: cpu={} gpu={}",
                a_cpu[i],
                a_gpu[i]
            );
        }
    }

    #[test]
    fn hip_kv_layout_and_attention() {
        for mode in 1u32..=4 {
            hip_kv_layout_case(mode);
        }
    }

    #[test]
    fn hip_softcap_matches_cpu_and_respects_length() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let stream = ctx.create_stream().unwrap();
        let ops = HipDenseOps::compile(&ctx).unwrap();
        let cap = 30.0f32;
        // 300 values (not a multiple of the 256-thread block), canary values behind `n`.
        let n = 300usize;
        let x: Vec<f32> = (0..n + 8).map(|i| if i >= n { 1000.0 } else { (i as f32 - 150.0) * 0.7 }).collect();
        let b = ctx.buffer_from_slice(&x).unwrap();
        ops.softcap(&stream, &b, cap, n as u32).unwrap();
        stream.synchronize().unwrap();
        let mut got = vec![0f32; n + 8];
        b.download(bytemuck::cast_slice_mut(&mut got)).unwrap();
        for i in 0..n {
            let want = (x[i] / cap).tanh() * cap;
            assert!((got[i] - want).abs() < 1e-3, "[{i}] cpu={want} gpu={}", got[i]);
        }
        assert!(got[n..].iter().all(|&v| v == 1000.0), "wrote past n");
    }

    #[test]
    fn hip_phase1_safety_canary_tails_geometry_nan() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let stream = ctx.create_stream().unwrap();
        let ops = HipDenseOps::compile(&ctx).unwrap();
        let hops = HipHybridOps::compile(&ctx).unwrap();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let kernels = HipKernels::compile(&ctx).unwrap();

        // 1. MoE group canary test: 10 entries all mapped to expert 0 with cap = 3
        let n_groups = 4u32;
        let cap = 3u32;
        let ids_host = vec![0u32; 10];
        let list_elems = (n_groups + n_groups * cap) as usize;
        let canary_elems = 16usize;
        let canary_val = 0xDEAD_BEEFu32;
        let mut init_list = vec![0u32; list_elems + canary_elems];
        for v in &mut init_list[list_elems..] {
            *v = canary_val;
        }
        let bids = ctx.buffer_from_slice(&ids_host).unwrap();
        let blist_full = ctx.buffer_from_slice(&init_list).unwrap();
        let blist = blist_full.sub_buffer(0, list_elems * 4).unwrap();
        moe.moe_group(&stream, &bids, &blist, 10, n_groups, cap).unwrap();
        stream.synchronize().unwrap();
        let mut out_list = vec![0u32; list_elems + canary_elems];
        blist_full.download(bytemuck::cast_slice_mut(&mut out_list)).unwrap();
        assert_eq!(out_list[0], cap, "count must be clamped to cap");
        assert!(out_list[list_elems..].iter().all(|&v| v == canary_val), "canary corrupted!");
        // Invalid cap / undersized list rejected
        assert!(moe.moe_group(&stream, &bids, &blist, 10, n_groups, 0).is_err());
        let small = blist_full.sub_buffer(0, 8).unwrap();
        assert!(moe.moe_group(&stream, &bids, &small, 10, n_groups, cap).is_err());

        // 2. 37-element tail test for swiglu_q8, mul_sigmoid_q8, mul_head_sigmoid_q8, shortconv_step_q8
        let n = 37usize;
        let n_blks = n.div_ceil(32);
        let mut rng = Lcg(4242);
        let gate: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let up: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let bg = ctx.buffer_from_slice(&gate).unwrap();
        let bu = ctx.buffer_from_slice(&up).unwrap();
        let bout = ctx.alloc_buffer(n * 4).unwrap();
        let bxq = ctx.alloc_buffer(n_blks * 32).unwrap();
        let bxsc = ctx.alloc_buffer(n_blks * 16).unwrap();
        ops.swiglu_q8(&stream, &bg, &bu, &bout, &bxq, &bxsc, n as u32).unwrap();
        stream.synchronize().unwrap();
        let mut swi_gpu = vec![0f32; n];
        bout.download(bytemuck::cast_slice_mut(&mut swi_gpu)).unwrap();
        for i in 0..n {
            let ref_v = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!(
                (swi_gpu[i] - ref_v).abs() < 1e-4,
                "swiglu_q8 tail[{i}]: gpu={} ref={ref_v}",
                swi_gpu[i]
            );
        }

        // mul_sigmoid_q8 on 37 elements
        let bx = ctx.buffer_from_slice(&up).unwrap();
        hops.mul_sigmoid_q8(&stream, &bx, &bg, &bxq, &bxsc, n as u32).unwrap();
        stream.synchronize().unwrap();
        let mut ms_gpu = vec![0f32; n];
        bx.download(bytemuck::cast_slice_mut(&mut ms_gpu)).unwrap();
        for i in 0..n {
            let ref_v = up[i] * (1.0 / (1.0 + (-gate[i]).exp()));
            assert!((ms_gpu[i] - ref_v).abs() < 1e-4, "mul_sigmoid_q8 tail[{i}]");
        }

        // 3. Geometry validation rejects invalid arguments
        let dummy = ctx.alloc_buffer(256).unwrap();
        assert!(ops
            .attention(&stream, &dummy, &dummy, 0, &dummy, &dummy, 8, 3, 64, 0, 0, 1, 0, 0.0)
            .is_err());
        assert!(ops
            .attention(&stream, &dummy, &dummy, 0, &dummy, &dummy, 8, 2, 512, 0, 0, 1, 0, 0.0)
            .is_err());
        assert!(hops.shortconv_step(&stream, &dummy, &dummy, &dummy, &dummy, 32, 10, 1).is_err());
        assert!(hops
            .deltanet_step(&stream, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, 2, 4, 256, 1e-5, 1)
            .is_err());
        assert!(moe.situ(&stream, &dummy, 0, &dummy, 0, 32, 1.0, 0.0, 0.0).is_err());
        assert!(kernels
            .qmv(HipWType::Q4K, &stream, &dummy, &dummy, &dummy, &dummy, &dummy, 100, 4, 1)
            .is_err());

        // 4. NaN policy for argmax: NaNs ignored, finite value wins; all-NaN returns 0
        let logits_nan = vec![f32::NAN, -1000.0f32, f32::NAN, -500.0f32, f32::NAN];
        let bl = ctx.buffer_from_slice(&logits_nan).unwrap();
        let bpv = ctx.alloc_buffer(256 * 4).unwrap();
        let bpi = ctx.alloc_buffer(256 * 4).unwrap();
        let bout_i = ctx.alloc_buffer(4).unwrap();
        ops.argmax(&stream, &bl, &bpv, &bpi, &bout_i, logits_nan.len() as u32).unwrap();
        stream.synchronize().unwrap();
        let mut idx = [99u32];
        bout_i.download(bytemuck::cast_slice_mut(&mut idx)).unwrap();
        assert_eq!(idx[0], 3, "argmax must pick finite -500.0 over NaNs");

        let all_nan = vec![f32::NAN; 16];
        let bl2 = ctx.buffer_from_slice(&all_nan).unwrap();
        ops.argmax(&stream, &bl2, &bpv, &bpi, &bout_i, all_nan.len() as u32).unwrap();
        stream.synchronize().unwrap();
        bout_i.download(bytemuck::cast_slice_mut(&mut idx)).unwrap();
        assert_eq!(idx[0], 0, "all-NaN argmax must return 0");

        // 5. Buffer bounds checks
        assert!(dummy.sub_buffer(200, 100).is_err());
        assert!(dummy.device_ptr_at(257).is_err());
    }

    #[test]
    fn hip_ptq1_0_and_hadamard_match_cpu() {
        let Some((_g, ctx)) = try_ctx() else { return };
        let stream = ctx.create_stream().unwrap();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let ops = HipDenseOps::compile(&ctx).unwrap();
        let mut rng = Lcg(7777);

        // 1. PTQ1_0 embed + qmv (batch=1,2,3,4) + qmm (batch=16) vs CPU reference
        let k = 1024usize;
        let m = 64usize;
        let w = rand_weights(GgmlType::PTQ1_0, k, m, &mut rng);
        let bw = ctx.buffer_from_slice(&w).unwrap();

        // Embed lookup (row 5)
        let bemb = ctx.alloc_buffer(k * 4).unwrap();
        ops.embed_token(&stream, &bw, HipWType::PTQ1_0, None, &bemb, 5, k as u32).unwrap();
        stream.synchronize().unwrap();
        let mut emb_gpu = vec![0f32; k];
        bemb.download(bytemuck::cast_slice_mut(&mut emb_gpu)).unwrap();
        let rb = GgmlType::PTQ1_0.row_bytes(k).unwrap();
        let mut emb_cpu = vec![0f32; k];
        ocak_gguf::quant::dequantize_row(GgmlType::PTQ1_0, &w[5 * rb..6 * rb], &mut emb_cpu, k);
        for i in 0..k {
            assert!(
                (emb_gpu[i] - emb_cpu[i]).abs() < 1e-6,
                "PTQ1_0 embed[{i}]: gpu={} cpu={}",
                emb_gpu[i],
                emb_cpu[i]
            );
        }

        // qmv (1,2,3) and qmm (16)
        for batch in [1usize, 2, 3, 16] {
            let x: Vec<f32> = (0..batch * k).map(|_| rng.f()).collect();
            let bx = ctx.buffer_from_slice(&x).unwrap();
            let bxq = ctx.alloc_buffer(batch * k).unwrap();
            let bxsc = ctx.alloc_buffer(batch * (k / 32) * 16).unwrap();
            let by = ctx.alloc_buffer(batch * m * 4).unwrap();
            kernels.quant_q8(&stream, &bx, &bxq, &bxsc, (batch * k / 32) as u32).unwrap();
            kernels
                .qmm(
                    HipWType::PTQ1_0,
                    &stream,
                    &bw,
                    &bx,
                    &bxq,
                    &bxsc,
                    &by,
                    k as u32,
                    m as u32,
                    batch as u32,
                )
                .unwrap();
            stream.synchronize().unwrap();
            let mut y_gpu = vec![0f32; batch * m];
            by.download(bytemuck::cast_slice_mut(&mut y_gpu)).unwrap();
            let mut y_cpu = vec![0f32; m];
            for b in 0..batch {
                ocak_cpu::gemv::gemv(GgmlType::PTQ1_0, &w, &x[b * k..(b + 1) * k], &mut y_cpu, k, m);
                let scale = y_cpu.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
                for r in 0..m {
                    assert!(
                        (y_gpu[b * m + r] - y_cpu[r]).abs() < 0.02 * scale,
                        "PTQ1_0 batch={batch} b={b} r={r}: gpu={} cpu={}",
                        y_gpu[b * m + r],
                        y_cpu[r]
                    );
                }
            }
        }

        // 2. Hadamard forward + inverse + gdn_v_grouped permute vs CPU
        let dim = 6144usize;
        let bs = 1024usize;
        let x: Vec<f32> = (0..dim).map(|_| rng.f()).collect();
        let signs: Vec<f32> = (0..dim).map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let bx = ctx.buffer_from_slice(&x).unwrap();
        let bsigns = ctx.buffer_from_slice(&signs).unwrap();
        let by = ctx.alloc_buffer(dim * 4).unwrap();
        let bxq = ctx.alloc_buffer(dim).unwrap();
        let bxsc = ctx.alloc_buffer((dim / 32) * 16).unwrap();

        // Forward with gdn_v_grouped (nk=16, rep=3, hd=128)
        ops.hadamard_q8(
            &stream,
            &bx,
            Some(&bsigns),
            Some(&by),
            &bxq,
            &bxsc,
            dim as u32,
            bs as u32,
            1,
            Some((16, 3, 128)),
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut y_gpu = vec![0f32; dim];
        by.download(bytemuck::cast_slice_mut(&mut y_gpu)).unwrap();
        let mut y_cpu = vec![0f32; dim];
        ocak_cpu::ops::gdn_v_tiled_to_grouped(&x, &mut y_cpu, 16, 48, 128);
        ocak_cpu::ops::hadamard_forward(&mut y_cpu, Some(&signs), bs);
        for i in 0..dim {
            assert!(
                (y_gpu[i] - y_cpu[i]).abs() < 1e-4,
                "hadamard_fwd[{i}]: gpu={} cpu={}",
                y_gpu[i],
                y_cpu[i]
            );
        }

        // Inverse roundtrip (without perm)
        let bx2 = ctx.buffer_from_slice(&x).unwrap();
        ops.hadamard(&stream, &bx2, Some(&bsigns), &by, dim as u32, bs as u32, 1, false, None)
            .unwrap();
        ops.hadamard(&stream, &by, Some(&bsigns), &bx2, dim as u32, bs as u32, 1, true, None)
            .unwrap();
        stream.synchronize().unwrap();
        let mut rt = vec![0f32; dim];
        bx2.download(bytemuck::cast_slice_mut(&mut rt)).unwrap();
        for i in 0..dim {
            assert!((rt[i] - x[i]).abs() < 1e-4, "hadamard_rt[{i}]: got={} orig={}", rt[i], x[i]);
        }
    }

    #[test]
    fn hip_hc_combine_norm_q8_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(53);
        let (n, hc) = (2048usize, 4usize);
        let res: Vec<f32> = (0..hc * n).map(|_| rng.f()).collect();
        let y: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let inj: Vec<f32> = (0..hc).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..hc * n).map(|_| rng.f()).collect();
        let bw = ctx.buffer_from_slice(&w).unwrap();
        let by = ctx.buffer_from_slice(&y).unwrap();
        let binj = ctx.buffer_from_slice(&inj).unwrap();
        let br1 = ctx.alloc_buffer(hc * n * 4).unwrap();
        br1.upload(bytemuck::cast_slice(&res)).unwrap();
        let br2 = ctx.alloc_buffer(hc * n * 4).unwrap();
        br2.upload(bytemuck::cast_slice(&res)).unwrap();
        let by1 = ctx.alloc_buffer(hc * n * 4).unwrap();
        let by2 = ctx.alloc_buffer(hc * n * 4).unwrap();
        let bq1 = ctx.alloc_buffer(hc * n).unwrap();
        let bq2 = ctx.alloc_buffer(hc * n).unwrap();
        let bs1 = ctx.alloc_buffer(hc * n / 32 * 16).unwrap();
        let bs2 = ctx.alloc_buffer(hc * n / 32 * 16).unwrap();
        let eps = 1e-6f32;
        // Unfused: hc_combine then rms_norm_strided_q8 (x_off=0,x_stride=n,w_stride=n,y_off=0,y_stride=n).
        kernels.hc_combine(&stream, &br1, &by, &binj, n as u32, hc as u32).unwrap();
        moe.rms_norm_strided_q8(&stream, &br1, 0, n as u32, &bw, n as u32, &by1, 0, n as u32, &bq1, &bs1, n as u32, hc as u32, eps)
            .unwrap();
        // Fused.
        moe.hc_combine_norm_q8(&stream, &br2, &by, &binj, &bw, &by2, &bq2, &bs2, n as u32, hc as u32, eps)
            .unwrap();
        stream.synchronize().unwrap();
        let (mut r1, mut r2) = (vec![0f32; hc * n], vec![0f32; hc * n]);
        br1.download(bytemuck::cast_slice_mut(&mut r1)).unwrap();
        br2.download(bytemuck::cast_slice_mut(&mut r2)).unwrap();
        assert_eq!(r1, r2, "res differs");
        let (mut o1, mut o2) = (vec![0f32; hc * n], vec![0f32; hc * n]);
        by1.download(bytemuck::cast_slice_mut(&mut o1)).unwrap();
        by2.download(bytemuck::cast_slice_mut(&mut o2)).unwrap();
        assert_eq!(o1, o2, "norm output differs");
        let (mut q1, mut q2) = (vec![0u8; hc * n], vec![0u8; hc * n]);
        bq1.download(&mut q1).unwrap();
        bq2.download(&mut q2).unwrap();
        assert_eq!(q1, q2, "q8 data differs");
        let (mut s1, mut s2) = (vec![0u8; hc * n / 32 * 16], vec![0u8; hc * n / 32 * 16]);
        bs1.download(&mut s1).unwrap();
        bs2.download(&mut s2).unwrap();
        assert_eq!(s1, s2, "q8 scales differ");
    }

    #[test]
    fn hip_hc_scaled_add_combine_matches_unfused() {
        let Some((_g, ctx)) = try_ctx() else { return };
        ctx.synchronize().ok();
        let moe = HipMoeOps::compile(&ctx).unwrap();
        let kernels = HipKernels::compile(&ctx).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut rng = Lcg(7);
        let (n, hc) = (2048usize, 4usize);
        let routed: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let shared: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let sg: Vec<f32> = (0..1).map(|_| rng.f()).collect();
        let inj: Vec<f32> = (0..hc).map(|_| rng.f()).collect();
        let res: Vec<f32> = (0..hc * n).map(|_| rng.f()).collect();
        let brouted = ctx.buffer_from_slice(&routed).unwrap();
        let bshared = ctx.buffer_from_slice(&shared).unwrap();
        let bsg = ctx.buffer_from_slice(&sg).unwrap();
        let binj = ctx.buffer_from_slice(&inj).unwrap();
        let br1 = ctx.alloc_buffer(hc * n * 4).unwrap();
        br1.upload(bytemuck::cast_slice(&res)).unwrap();
        let br2 = ctx.alloc_buffer(hc * n * 4).unwrap();
        br2.upload(bytemuck::cast_slice(&res)).unwrap();
        // Unfused: copy routed to out; add_scaled_id(out, 0, shared, 0, sg, n, 0, 1, false, 1);
        // then hc_combine(res_copy, out, inject, n, hc).
        let bout = ctx.alloc_buffer(n * 4).unwrap();
        bout.copy_from_at_async(0, &brouted, 0, n * 4, &stream).unwrap();
        moe.add_scaled_id(&stream, &bout, 0, &bshared, 0, &bsg, n as u32, 0, 1, false, 1).unwrap();
        kernels.hc_combine(&stream, &br1, &bout, &binj, n as u32, hc as u32).unwrap();
        // Fused.
        moe.hc_scaled_add_combine(&stream, &br2, &brouted, &bshared, &bsg, &binj, n as u32, hc as u32)
            .unwrap();
        stream.synchronize().unwrap();
        let (mut r1, mut r2) = (vec![0f32; hc * n], vec![0f32; hc * n]);
        br1.download(bytemuck::cast_slice_mut(&mut r1)).unwrap();
        br2.download(bytemuck::cast_slice_mut(&mut r2)).unwrap();
        assert_eq!(r1, r2, "res differs");
    }

}
