//! cargo run --release -p ocak-cpu --example real_tensor -- model.gguf tensor_name
//! Compares the Q8 integer path against the f32 path on the first rows of a real tensor.
use ocak_cpu::{gemv, gemv_f32};
use ocak_gguf::GgufFile;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = GgufFile::open(&a[1]).unwrap();
    let t = g.tensor(&a[2]).expect("tensor");
    let (k, rows) = (t.n_cols(), t.n_rows().min(256));
    let rb = t.ty.row_bytes(k).unwrap();
    let w = &g.tensor_data(t)[..rb * rows];
    let mut s = 1u64;
    let x: Vec<f32> = (0..k)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect();
    let (mut y, mut r) = (vec![0f32; rows], vec![0f32; rows]);
    gemv(t.ty, w, &x, &mut y, k, rows);
    gemv_f32(t.ty, w, &x, &mut r, k, rows);
    let num: f32 = y.iter().zip(&r).map(|(p, q)| (p - q) * (p - q)).sum();
    let den: f32 = r.iter().map(|q| q * q).sum();
    println!(
        "{} {:?} k={k} rows={rows}: rel err {:.5}, y[0..3]={:?} ref[0..3]={:?}",
        t.name,
        t.ty,
        (num / den).sqrt(),
        &y[..3],
        &r[..3]
    );
}
