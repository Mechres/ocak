//! `cargo run --release -p ocak-engine --example qwen4_hip_logits -- [model]`
//! Runs the same token sequence through the Vulkan and HIP qwen4exp executors (sequentially, to fit one
//! GPU) and compares their logits at every position: argmax, top-20 overlap and the max |diff| over the
//! top-20 Vulkan logits. This is the numeric gate behind the text-match parity check.
use std::sync::Arc;

use ocak_engine::exec::{Executor, Out};
use ocak_engine::qwen4_exec::Qwen4Exec;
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

/// "The capital of France is" (see the HIP notes).
const TOKS: [u32; 5] = [760, 6511, 314, 9338, 369];

fn run(mut ex: Box<dyn Executor>) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for (pos, &tok) in TOKS.iter().enumerate() {
        ex.forward(tok, pos, &[], Out { logits: true, hidden: false }).expect("forward");
        rows.push(ex.logits().to_vec());
    }
    rows
}

fn compare(name: &str, a: &[Vec<f32>], b: &[Vec<f32>]) {
    for (pos, (ra, rb)) in a.iter().zip(b).enumerate() {
        let argmax = |v: &[f32]| {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &x) in v.iter().enumerate() {
                if x > bv {
                    bv = x;
                    bi = i;
                }
            }
            (bi, bv)
        };
        let (ia, va) = argmax(ra);
        let (ib, vb) = argmax(rb);
        let mut ia_sorted: Vec<usize> = (0..ra.len()).collect();
        ia_sorted.sort_unstable_by(|&x, &y| ra[y].total_cmp(&ra[x]));
        ia_sorted.truncate(20);
        let maxdiff = ia_sorted.iter().map(|&i| (ra[i] - rb[i]).abs()).fold(0f32, f32::max);
        let overlap = ia_sorted.iter().filter(|&&i| {
            let mut top: Vec<usize> = (0..rb.len()).collect();
            top.sort_unstable_by(|&x, &y| rb[y].total_cmp(&rb[x]));
            top.truncate(20);
            top.contains(&i)
        }).count();
        let sum: f32 = rb.iter().sum();
        println!(
            "{name} pos {pos}: argmax vk={ia} ({va:.5}) hip={ib} ({vb:.5}) {} | top20 overlap {overlap}/20 maxdiff {maxdiff:.6} | sum {sum:.4}",
            if ia == ib { "SAME" } else { "DIFF" }
        );
    }
}

fn main() {
    let path = model_path();
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping: {path} not found");
        return;
    }
    let g = Arc::new(GgufFile::open(&path).expect("open model"));

    // CPU reference first (no VRAM), then Vulkan, then HIP: only one GPU executor is alive at a time.
    let cpu = run(Box::new(Qwen4Exec::new(Arc::clone(&g), 512).expect("cpu executor")));
    let vk = {
        let ex = ocak_engine::qwen4_vk::Qwen4VkExec::new(Arc::clone(&g), 512).expect("vulkan executor");
        run(Box::new(ex))
    };
    compare("cpu-vs-vk ", &cpu, &vk);
    let hip = {
        let ex = ocak_engine::qwen4_hip::Qwen4HipExec::new(Arc::clone(&g), 512).expect("hip executor");
        run(Box::new(ex))
    };
    compare("cpu-vs-hip", &cpu, &hip);
    compare("vk-vs-hip ", &vk, &hip);
}
