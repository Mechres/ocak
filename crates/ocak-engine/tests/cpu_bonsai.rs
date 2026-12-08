//! Real-model check for the PrismML Hadamard rotation on the CPU executor (Ternary-Bonsai produced garbage there
//! until the rotation was implemented). Needs the model, so it is ignored by default:
//!
//!   OCAK_TEST_BONSAI_GGUF=~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
//!     cargo test --release -p ocak-engine --test cpu_bonsai -- --ignored --nocapture

use ocak_engine::cpu_exec::CpuExec;
use ocak_engine::{Executor, ModelConfig, Out};
use ocak_gguf::GgufFile;
use ocak_tok::Tokenizer;
use std::sync::Arc;

#[test]
#[ignore = "needs OCAK_TEST_BONSAI_GGUF (a Prism-rotated GGUF, about 7 GB)"]
fn bonsai_cpu_answers_sensibly() {
    let Ok(path) = std::env::var("OCAK_TEST_BONSAI_GGUF") else {
        panic!("set OCAK_TEST_BONSAI_GGUF to the model path");
    };
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.hadamard.is_some(), "not a Hadamard-rotated model");
    let mut ex = CpuExec::new(g, cfg, 4).unwrap();
    let pt: Vec<u32> = (0..4).collect();
    let prompt = tok.encode("The capital of France is", true, true);
    ex.forward_batch(
        &prompt,
        0,
        &pt,
        Out {
            logits: true,
            hidden: false,
        },
    )
    .unwrap();
    let mut out = Vec::new();
    for pos in (prompt.len()..).take(6) {
        let l = ex.logits();
        let next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        out.push(next);
        ex.forward(
            next,
            pos,
            &pt,
            Out {
                logits: true,
                hidden: false,
            },
        )
        .unwrap();
    }
    let text = tok.decode(&out);
    eprintln!("completion: {text:?}");
    assert!(text.contains("Paris"), "unexpected completion: {text:?}");
}
