//! Optional in-process rocBLAS FFI for benchmarking and the opt-in Qwen4 prefill path.
//! Loaded dynamically from `librocblas.so*`; no build-time ROCm dependency.
use crate::runtime::{HipBuffer, HipContext, HipFunction, HipModule, HipStream};
use libloading::Library;
use std::ffi::c_void;
use std::sync::Arc;

pub const ROCBLAS_STATUS_SUCCESS: i32 = 0;
pub const ROCBLAS_OPERATION_NONE: i32 = 111;
pub const ROCBLAS_OPERATION_TRANSPOSE: i32 = 112;
pub const ROCBLAS_DATATYPE_F16_R: i32 = 150;
pub const ROCBLAS_DATATYPE_F32_R: i32 = 151;
pub const ROCBLAS_DATATYPE_BF16_R: i32 = 168;
pub const ROCBLAS_GEMM_ALGO_STANDARD: i32 = 0;
pub const ROCBLAS_GEMM_ALGO_SOLUTION_INDEX: i32 = 1;

type CreateHandleFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type DestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> i32;
type SetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type GetVersionStringFn = unsafe extern "C" fn(*mut std::ffi::c_char, usize) -> i32;
type GemmExFn = unsafe extern "C" fn(
    *mut c_void,   // handle
    i32,           // transA
    i32,           // transB
    i32,           // m
    i32,           // n
    i32,           // k
    *const c_void, // alpha
    *const c_void, // a
    i32,           // a_type
    i32,           // lda
    *const c_void, // b
    i32,           // b_type
    i32,           // ldb
    *const c_void, // beta
    *const c_void, // c
    i32,           // c_type
    i32,           // ldc
    *mut c_void,   // d
    i32,           // d_type
    i32,           // ldd
    i32,           // compute_type
    i32,           // algo
    i32,           // solution_index
    u32,           // flags
) -> i32;

pub struct RocBlas {
    _lib: Library,
    create_handle: CreateHandleFn,
    destroy_handle: DestroyHandleFn,
    set_stream: SetStreamFn,
    get_version_string: GetVersionStringFn,
    gemm_ex: GemmExFn,
}

impl RocBlas {
    pub fn load() -> Result<Self, String> {
        let lib = unsafe { Library::new("librocblas.so.5").or_else(|_| Library::new("librocblas.so")) }
            .map_err(|e| format!("librocblas load failed: {e}"))?;
        unsafe {
            let create_handle = *lib
                .get::<CreateHandleFn>(b"rocblas_create_handle")
                .map_err(|e| format!("rocblas_create_handle: {e}"))?;
            let destroy_handle = *lib
                .get::<DestroyHandleFn>(b"rocblas_destroy_handle")
                .map_err(|e| format!("rocblas_destroy_handle: {e}"))?;
            let set_stream = *lib
                .get::<SetStreamFn>(b"rocblas_set_stream")
                .map_err(|e| format!("rocblas_set_stream: {e}"))?;
            let get_version_string = *lib
                .get::<GetVersionStringFn>(b"rocblas_get_version_string")
                .map_err(|e| format!("rocblas_get_version_string: {e}"))?;
            let gemm_ex = *lib
                .get::<GemmExFn>(b"rocblas_gemm_ex")
                .map_err(|e| format!("rocblas_gemm_ex: {e}"))?;
            Ok(Self {
                _lib: lib,
                create_handle,
                destroy_handle,
                set_stream,
                get_version_string,
                gemm_ex,
            })
        }
    }

    pub fn version_string(&self) -> String {
        let mut buf = [0 as std::ffi::c_char; 128];
        let st = unsafe { (self.get_version_string)(buf.as_mut_ptr(), buf.len()) };
        if st != ROCBLAS_STATUS_SUCCESS {
            return String::new();
        }
        unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    }

    pub fn create_handle(&self) -> Result<*mut c_void, i32> {
        let mut h: *mut c_void = std::ptr::null_mut();
        let st = unsafe { (self.create_handle)(&mut h) };
        if st != ROCBLAS_STATUS_SUCCESS {
            Err(st)
        } else {
            Ok(h)
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn set_stream(&self, handle: *mut c_void, stream: *mut c_void) -> i32 {
        unsafe { (self.set_stream)(handle, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn gemm_ex_algo(
        &self,
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        a_type: i32,
        lda: i32,
        b: *const c_void,
        b_type: i32,
        ldb: i32,
        beta: *const c_void,
        c: *mut c_void,
        c_type: i32,
        ldc: i32,
        d: *mut c_void,
        d_type: i32,
        ldd: i32,
        compute_type: i32,
        algo: i32,
        solution_index: i32,
    ) -> i32 {
        unsafe {
            (self.gemm_ex)(
                handle,
                transa,
                transb,
                m,
                n,
                k,
                alpha,
                a,
                a_type,
                lda,
                b,
                b_type,
                ldb,
                beta,
                c,
                c_type,
                ldc,
                d,
                d_type,
                ldd,
                compute_type,
                algo,
                solution_index,
                0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn gemm_ex(
        &self,
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        a_type: i32,
        lda: i32,
        b: *const c_void,
        b_type: i32,
        ldb: i32,
        beta: *const c_void,
        c: *mut c_void,
        c_type: i32,
        ldc: i32,
        d: *mut c_void,
        d_type: i32,
        ldd: i32,
        compute_type: i32,
    ) -> i32 {
        unsafe {
            self.gemm_ex_algo(
                handle,
                transa,
                transb,
                m,
                n,
                k,
                alpha,
                a,
                a_type,
                lda,
                b,
                b_type,
                ldb,
                beta,
                c,
                c_type,
                ldc,
                d,
                d_type,
                ldd,
                compute_type,
                ROCBLAS_GEMM_ALGO_STANDARD,
                0,
            )
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn destroy_handle(&self, handle: *mut c_void) {
        unsafe {
            let _ = (self.destroy_handle)(handle);
        }
    }
}

/// A live rocBLAS handle bound to one HIP stream.
pub struct RocBlasGemm {
    api: RocBlas,
    handle: *mut c_void,
    version: String,
}

// The handle is only used through the rocBLAS C API, serialized by the owning executor's stream.
unsafe impl Send for RocBlasGemm {}

impl RocBlasGemm {
    pub fn new(stream: &HipStream) -> Result<Self, String> {
        let api = RocBlas::load()?;
        let handle = api
            .create_handle()
            .map_err(|st| format!("rocblas_create_handle failed with status {st}"))?;
        let st = unsafe { api.set_stream(handle, stream.raw) };
        if st != ROCBLAS_STATUS_SUCCESS {
            unsafe { api.destroy_handle(handle) };
            return Err(format!("rocblas_set_stream failed with status {st}"));
        }
        let version = api.version_string();
        Ok(Self { api, handle, version })
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    /// Y[m, n] = alpha * A[k, m]^T * B[k, n] + beta * Y[m, n] in column-major rocBLAS layout,
    /// i.e. for row-major Ocak buffers: y[n, m] = W[m, k] * x[n, k]^T.
    ///
    /// # Safety
    /// `a`, `b` and `c` must be valid device pointers for the sizes implied by `m`, `n`, `k` and
    /// the leading dimensions, and `c` must be writable.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32(
        &self,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        lda: i32,
        b: *const c_void,
        ldb: i32,
        c: *mut c_void,
        ldc: i32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let st = unsafe {
            self.api.gemm_ex(
                self.handle,
                transa,
                transb,
                m,
                n,
                k,
                &alpha as *const f32 as *const c_void,
                a,
                ROCBLAS_DATATYPE_F32_R,
                lda,
                b,
                ROCBLAS_DATATYPE_F32_R,
                ldb,
                &beta as *const f32 as *const c_void,
                c,
                ROCBLAS_DATATYPE_F32_R,
                ldc,
                c,
                ROCBLAS_DATATYPE_F32_R,
                ldc,
                ROCBLAS_DATATYPE_F32_R,
            )
        };
        if st == ROCBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("rocblas_gemm_ex failed with status {st}"))
        }
    }

    /// FP16-native GEMM: A/B/C/D = f16, compute_type = f32. Same layout as `gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn gemm_f16(
        &self,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        lda: i32,
        b: *const c_void,
        ldb: i32,
        c: *mut c_void,
        ldc: i32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let st = unsafe {
            self.api.gemm_ex(
                self.handle,
                transa,
                transb,
                m,
                n,
                k,
                &alpha as *const f32 as *const c_void,
                a,
                ROCBLAS_DATATYPE_F16_R,
                lda,
                b,
                ROCBLAS_DATATYPE_F16_R,
                ldb,
                &beta as *const f32 as *const c_void,
                c,
                ROCBLAS_DATATYPE_F16_R,
                ldc,
                c,
                ROCBLAS_DATATYPE_F16_R,
                ldc,
                ROCBLAS_DATATYPE_F32_R,
            )
        };
        if st == ROCBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("rocblas_gemm_ex f16 failed with status {st}"))
        }
    }

    /// FP16-native GEMM with an explicit rocBLAS solution index (`algo = solution_index`).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn gemm_f16_solution(
        &self,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        lda: i32,
        b: *const c_void,
        ldb: i32,
        c: *mut c_void,
        ldc: i32,
        solution_index: i32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let st = unsafe {
            self.api.gemm_ex_algo(
                self.handle,
                transa,
                transb,
                m,
                n,
                k,
                &alpha as *const f32 as *const c_void,
                a,
                ROCBLAS_DATATYPE_F16_R,
                lda,
                b,
                ROCBLAS_DATATYPE_F16_R,
                ldb,
                &beta as *const f32 as *const c_void,
                c,
                ROCBLAS_DATATYPE_F16_R,
                ldc,
                c,
                ROCBLAS_DATATYPE_F16_R,
                ldc,
                ROCBLAS_DATATYPE_F32_R,
                ROCBLAS_GEMM_ALGO_SOLUTION_INDEX,
                solution_index,
            )
        };
        if st == ROCBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("rocblas_gemm_ex solution {solution_index} failed with status {st}"))
        }
    }
}

impl Drop for RocBlasGemm {
    fn drop(&mut self) {
        unsafe { self.api.destroy_handle(self.handle) };
    }
}

// Tuned rocBLAS FP16 GEMM solution indices (gfx1030 / rocBLAS 5.8.0), keyed by (m, k, bucket).
// Measured with rocBLAS's own solution list on this card; default rocBLAS picks can be 1.3-7.7x slower.
const F16_SOLUTIONS: &[(u32, u32, u32, i32)] = &[
    (8192, 2048, 64, -1086328321),
    (8192, 2048, 128, -1086328243),
    (8192, 2048, 256, -1086328243),
    (8192, 2048, 512, -1086328466),
    (2048, 2048, 64, -1086328327),
    (2048, 2048, 128, -1086328276),
    (2048, 2048, 256, -1086328277),
    (2048, 2048, 512, -1086328277),
    (512, 2048, 64, -1086328332),
    (512, 2048, 128, -1086328327),
    (512, 2048, 256, -1086328332),
    (512, 2048, 512, -1086328242),
    (128, 2048, 64, -1086328408),
    (128, 2048, 128, -1086328400),
    (128, 2048, 256, -1086328332),
    (128, 2048, 512, -1086328332),
    (256, 2048, 64, -1086328337),
    (256, 2048, 128, -1086328338),
    (256, 2048, 256, -1086328338),
    (256, 2048, 512, -1086328332),
    (256, 8192, 64, -1086328328),
    (256, 8192, 128, -1086328333),
    (256, 8192, 256, -1086328334),
    (256, 8192, 512, -1086328330),
    (2048, 512, 64, -1086328258),
    (2048, 512, 128, -1086328276),
    (2048, 512, 256, -1086328243),
    (2048, 512, 512, -1086328245),
    (8192, 256, 64, -1086328258),
    (8192, 256, 128, -1086328475),
    (8192, 256, 256, -1086328275),
    (8192, 256, 512, -1086328243),
    (4096, 2048, 64, -1086328471),
    (4096, 2048, 128, -1086328466),
    (4096, 2048, 256, -1086328261),
    (4096, 2048, 512, -1086328466),
    (2048, 4096, 64, -1086328338),
    (2048, 4096, 128, -1086328296),
    (2048, 4096, 256, -1086328466),
];

pub fn tuned_f16_solution(m: u32, k: u32, bucket: u32) -> Option<i32> {
    F16_SOLUTIONS
        .iter()
        .find(|&&(mm, kk, bb, _)| mm == m && kk == k && bb == bucket)
        .map(|&(_, _, _, sol)| sol)
}
// Selected only when FP16 is slower than FP32 but FP32 still beats Ocak's exact qmm.

const BLAS_SRC: &str = r#"
// Dequantize rows of a GGUF weight matrix into a contiguous f32 scratch buffer.
extern "C" __global__ __launch_bounds__(256)
void dequant_rows_f32(
    const u8* __restrict__ w,
    const u32* __restrict__ tbl,
    float* __restrict__ out,
    u32 cols,
    u32 row_bytes,
    u32 wtype
) {
    u32 col = blockIdx.x * 256u + threadIdx.x;
    u32 row = blockIdx.y;
    if (col >= cols) return;
    out[(u64)row * cols + col] = dequant_elem(w + (u64)row * row_bytes, tbl, col, wtype);
}

// Dequantize rows of a GGUF weight matrix into a contiguous FP16 scratch buffer.
extern "C" __global__ __launch_bounds__(256)
void dequant_rows_f16(
    const u8* __restrict__ w,
    const u32* __restrict__ tbl,
    u16* __restrict__ out,
    u32 cols,
    u32 row_bytes,
    u32 wtype
) {
    u32 col = blockIdx.x * 256u + threadIdx.x;
    u32 row = blockIdx.y;
    if (col >= cols) return;
    out[(u64)row * cols + col] = f32_to_f16(dequant_elem(w + (u64)row * row_bytes, tbl, col, wtype));
}

extern "C" __global__ __launch_bounds__(256)
void f32_to_f16_rows(const float* __restrict__ in, u16* __restrict__ out, u32 n) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    out[i] = f32_to_f16(in[i]);
}

extern "C" __global__ __launch_bounds__(256)
void f16_to_f32_rows(const u16* __restrict__ in, float* __restrict__ out, u32 n) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    out[i] = f16_to_f32(in[i]);
}
"#;

/// Small kernel bundle that converts native/quantized dense weights into f32 scratch for rocBLAS.
pub struct BlasOps {
    _module: Arc<HipModule>,
    dequant_rows_f32: HipFunction,
    dequant_rows_f16: HipFunction,
    f32_to_f16_rows: HipFunction,
    f16_to_f32_rows: HipFunction,
}

impl BlasOps {
    pub fn compile(ctx: &Arc<HipContext>) -> Result<Self, crate::ffi::HipError> {
        let src = crate::prelude::with_prelude(BLAS_SRC, true);
        let module = Arc::new(ctx.compile_module(&src, "ocak_hip_blas_ops.hip", &[])?);
        Ok(Self {
            _module: module.clone(),
            dequant_rows_f32: module.function("dequant_rows_f32")?,
            dequant_rows_f16: module.function("dequant_rows_f16")?,
            f32_to_f16_rows: module.function("f32_to_f16_rows")?,
            f16_to_f32_rows: module.function("f16_to_f32_rows")?,
        })
    }

    /// Dequantizes `rows` rows of `cols` values from `w` into f32 `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_rows_f32(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        tbl: &HipBuffer,
        out: &HipBuffer,
        rows: u32,
        cols: u32,
        row_bytes: u32,
        wtype: u32,
    ) -> Result<(), crate::ffi::HipError> {
        let mut wp = w.as_device_ptr();
        let mut tp = tbl.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut cs = cols;
        let mut rb = row_bytes;
        let mut wt = wtype;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut cs as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dequant_rows_f32
                .launch(stream, (cols.div_ceil(256), rows, 1), (256, 1, 1), 0, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_rows_f16(
        &self,
        stream: &HipStream,
        w: &HipBuffer,
        tbl: &HipBuffer,
        out: &HipBuffer,
        rows: u32,
        cols: u32,
        row_bytes: u32,
        wtype: u32,
    ) -> Result<(), crate::ffi::HipError> {
        let mut wp = w.as_device_ptr();
        let mut tp = tbl.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut cs = cols;
        let mut rb = row_bytes;
        let mut wt = wtype;
        let mut params: [*mut c_void; 6] = [
            &mut wp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut cs as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dequant_rows_f16
                .launch(stream, (cols.div_ceil(256), rows, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn f32_to_f16_rows(&self, stream: &HipStream, inp: &HipBuffer, out: &HipBuffer, n: u32) -> Result<(), crate::ffi::HipError> {
        let mut ip = inp.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nn = n;
        let mut params: [*mut c_void; 3] = [
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        unsafe {
            self.f32_to_f16_rows
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }

    pub fn f16_to_f32_rows(&self, stream: &HipStream, inp: &HipBuffer, out: &HipBuffer, n: u32) -> Result<(), crate::ffi::HipError> {
        let mut ip = inp.as_device_ptr();
        let mut op = out.as_device_ptr();
        let mut nn = n;
        let mut params: [*mut c_void; 3] = [
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        unsafe {
            self.f16_to_f32_rows
                .launch(stream, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut params)
        }
    }
}
