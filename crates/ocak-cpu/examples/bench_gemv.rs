//! cargo run --release -p ocak-cpu --example bench_gemv  (f32-activation path vs Q8 integer path)
use ocak_cpu::{gemv, gemv_f32};
use ocak_gguf::GgmlType;
use std::time::Instant;

fn main() {
    let k = 4096usize;
    for (ty, scale_offs) in [
        (GgmlType::Q4K, vec![0usize, 2]),
        (GgmlType::Q6K, vec![208]),
        (GgmlType::Q8_0, vec![0]),
        (GgmlType::Q4_0, vec![0]),
        (GgmlType::Q5_0, vec![0]),
        (GgmlType::Q4_1, vec![0usize, 2]),
        (GgmlType::Q5_1, vec![0usize, 2]),
        (GgmlType::PTQ1_0, vec![26usize]),
        (GgmlType::IQ1S, vec![0usize]),
        (GgmlType::NVFP4, vec![]),
        (GgmlType::IQ4XS, vec![0usize]),
        (GgmlType::IQ2S, vec![0usize]),
        (GgmlType::IQ3S, vec![0usize]),
        (GgmlType::IQ3XXS, vec![0usize]),
        (GgmlType::IQ2XXS, vec![0usize]),
        (GgmlType::Q2K, vec![80usize, 82]),
        (GgmlType::Q3K, vec![108usize]),
        (GgmlType::Q5K, vec![0usize, 2]),
    ] {
        for m in [4096usize, 32768] {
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
            let x: Vec<f32> = (0..k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
            let mut y = vec![0f32; m];
            let mut run = |name: &str, f: &dyn Fn(&mut [f32])| {
                for _ in 0..5 {
                    f(&mut y);
                }
                let n = 40;
                let t = Instant::now();
                for _ in 0..n {
                    f(&mut y);
                }
                let dt = t.elapsed().as_secs_f64() / n as f64;
                println!(
                    "{:5} m={:6} {:4}: {:7.1} us  {:6.1} GB/s",
                    ty.name(),
                    m,
                    name,
                    dt * 1e6,
                    (rb * m) as f64 / dt / 1e9
                );
            };
            run("f32", &|y| gemv_f32(ty, &w, &x, y, k, m));
            run("q8", &|y| gemv(ty, &w, &x, y, k, m));
        }
    }
}
