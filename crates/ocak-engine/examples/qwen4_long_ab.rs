//! Long-context Qwen4 HIP vs Vulkan logits comparison for Stage 3E.
//!
//! `AB_BACKEND=vk|hip AB_MAX_CTX=4096 [AB_DECODE=1] cargo run --release -p ocak-engine --example qwen4_long_ab -- [model] [n] [dump.bin]`
//! Runs `n` deterministic tokens through the selected backend and dumps the final logits as f32.
//! With `AB_DECODE=1`, prefills `n - 1` tokens with `forward_batch` and runs the last token through the
//! single-token decode graph instead.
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
    let n: usize = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(2100);
    let dump = std::env::args().nth(3).unwrap_or_else(|| "/tmp/opencode/qwen4_long_ab.bin".into());
    let max_ctx: usize = std::env::var("AB_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let backend = std::env::var("AB_BACKEND").unwrap_or_else(|_| "hip".into());
    let g = Arc::new(GgufFile::open(&path).expect("open model"));
    let toks: Vec<u32> = (0..n).map(|i| (i as u32) % 3000 + 1).collect();
    let mut ex: Box<dyn Executor> = if backend == "vk" {
        Box::new(ocak_engine::qwen4_vk::Qwen4VkExec::new(g, max_ctx).expect("vk executor"))
    } else {
        Box::new(ocak_engine::qwen4_hip::Qwen4HipExec::new(g, max_ctx).expect("hip executor"))
    };
    if std::env::var_os("AB_DECODE").is_some() {
        ex.forward_batch(&toks[..n - 1], 0, &[], Out { logits: false, hidden: false }).expect("forward_batch");
        ex.forward(toks[n - 1], n - 1, &[], Out { logits: true, hidden: false }).expect("forward");
    } else {
        ex.forward_batch(&toks, 0, &[], Out { logits: true, hidden: false }).expect("forward_batch");
    }
    let lg = ex.logits().to_vec();
    let mut blob = Vec::with_capacity(lg.len() * 4);
    for v in &lg {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&dump, &blob).expect("write dump");
    println!(
        "{backend} n={n} logits={} first64sum={:.6}",
        lg.len(),
        lg.iter().take(64).map(|&v| v as f64).sum::<f64>()
    );
}
