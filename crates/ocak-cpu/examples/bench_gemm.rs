//! cargo run --release -p ocak-cpu --example bench_gemm  (batched prefill matmul: GMAC/s over 32 tokens)
use ocak_cpu::gemm;
use ocak_gguf::GgmlType;
use std::time::Instant;

fn main() {
    let (k, m, n) = (4096usize, 4096usize, 32usize);
    let filter: Option<String> = std::env::args().nth(1);
    for (ty, scale_offs) in [
        (GgmlType::Q4K, vec![0usize, 2]),
        (GgmlType::Q6K, vec![208]),
        (GgmlType::Q8_0, vec![0]),
        (GgmlType::Q4_0, vec![0]),
        (GgmlType::Q5K, vec![0usize, 2]),
        (GgmlType::Q5_0, vec![0]),
        (GgmlType::Q2K, vec![80usize, 82]),
        (GgmlType::Q3K, vec![108usize]),
        (GgmlType::IQ4XS, vec![0usize]),
        (GgmlType::PTQ1_0, vec![26usize]),
    ] {
        if filter.as_deref().is_some_and(|f| f != ty.name()) {
            continue;
        }
        let (_, bb) = ty.block().unwrap();
        let rb = ty.row_bytes(k).unwrap();
        let mut s = 12345u64;
        let mut w: Vec<u8> = (0..rb * m)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 33) as u8
            })
            .collect();
        for blk in w.chunks_exact_mut(bb) {
            for &o in &scale_offs {
                blk[o..o + 2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
            }
        }
        let xs: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let mut ys = vec![0f32; n * m];
        for _ in 0..3 {
            gemm(ty, &w, &xs, &mut ys, k, m, n);
        }
        let it = 20;
        let t = Instant::now();
        for _ in 0..it {
            gemm(ty, &w, &xs, &mut ys, k, m, n);
        }
        let dt = t.elapsed().as_secs_f64() / it as f64;
        let sum: f64 = ys.iter().map(|v| *v as f64).sum();
        println!(
            "{:6} {:7.2} ms  {:6.1} GMAC/s  (checksum {sum:.3})",
            ty.name(),
            dt * 1e3,
            (k * m * n) as f64 / dt / 1e9
        );
    }
}
