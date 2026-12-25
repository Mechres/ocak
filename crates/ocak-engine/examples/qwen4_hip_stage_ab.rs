//! Stage 2B A/B arbiter: run a fixed deterministic token batch through the HIP executor and dump the
//! final logits + hidden rows as f32 so two runs can be compared byte-for-byte.
//!
//! `cargo run --release -p ocak-engine --example qwen4_hip_stage_ab -- [model] [n] [dump.bin]`
//!
//! Run it twice with `OCAK_QWEN4_NO_STAGE=1` (direct GTT reads) and `OCAK_QWEN4_STAGE_MIN=8` (forced
//! staging) and `cmp` the dumps: staged vs direct must be bit-identical. n >= 8 routes through
//! `run_batch_dev`; the staging pipeline only engages when `batch >= stage_min`.
use std::sync::Arc;

use ocak_engine::exec::{Executor, Out};
use ocak_gguf::GgufFile;

fn model_path() -> String {
    if let Some(p) = std::env::args().nth(1) {
        return p;
    }
    if let Ok(p) = std::env::var("OCAK_QWEN4_TEST_MODEL") {
        return p;
    }
    let home = std::env::var("HOME").unwrap_or_default();
    format!("{home}/PolyStrata-data/models/qwen4-gsq-swift-IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
}

fn main() {
    let path = model_path();
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping: {path} not found");
        return;
    }
    let n: usize = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(256);
    let dump = std::env::args().nth(3);
    let max_ctx: usize = std::env::var("OCAK_QWEN4_TEST_MAX_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let g = Arc::new(GgufFile::open(&path).expect("open model"));

    // Deterministic tokens in a safe low range so embeddings/PLE stay in bounds across runs.
    let toks: Vec<u32> = (0..n).map(|i| (i as u32) % 3000 + 1).collect();

    let mut ex = ocak_engine::qwen4_hip::Qwen4HipExec::new(Arc::clone(&g), max_ctx).expect("hip executor");
    ex.forward_batch(&toks, 0, &[], Out { logits: true, hidden: true }).expect("forward_batch");
    let logits = ex.logits().to_vec();
    let hidden = ex.hidden().to_vec();

    let mut blob: Vec<u8> = Vec::with_capacity((logits.len() + hidden.len()) * 4);
    blob.extend_bytemuck_f32(&logits);
    blob.extend_bytemuck_f32(&hidden);

    let mut sum = 0f64;
    for &v in logits.iter().chain(hidden.iter()).take(64) {
        sum += v as f64;
    }
    println!("n={n} logits={} hidden={} first64sum={sum:.6} bytes={}", logits.len(), hidden.len(), blob.len());

    if let Some(d) = dump {
        std::fs::write(&d, &blob).expect("write dump");
        println!("wrote {d}");
    }
}

trait ExtendBytemuck {
    fn extend_bytemuck_f32(&mut self, v: &[f32]);
}
impl ExtendBytemuck for Vec<u8> {
    fn extend_bytemuck_f32(&mut self, v: &[f32]) {
        self.extend_from_slice(bytemuck::cast_slice(v));
    }
}