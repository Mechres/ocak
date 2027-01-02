//! CPU kernels (AVX2/FMA auto-vectorised) for quantised GEMV and transformer ops.
pub mod gemv;
pub mod ops;
pub mod packed;
pub mod pool;
pub mod q8;
pub mod tmac;
pub use gemv::{gemm, gemm_is_exact, gemm_multi, gemv, gemv_each, gemv_f32, gemv_multi, row_dot};
