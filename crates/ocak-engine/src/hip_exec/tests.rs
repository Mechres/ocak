use super::*;
use crate::config::ModelConfig;
use ocak_gguf::GgufFile;
use std::path::PathBuf;

fn find_test_model() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("OCAK_HIP_TEST_MODEL") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let dir = std::env::var("OCAK_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models"));
    for name in [
        "Qwen3.5-4B-Q4_K_M.gguf",
        "RVN-IQ2_S-mtp.gguf",
        "minicpm5-2b-abliterated-Q4_K_M.gguf",
    ] {
        let p = dir.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[test]
fn tail_chunk_window_slices_only_needed_rows() {
    // 1024-token prompt in two 512-token chunks, tail = 256 -> chunk 0 skipped, chunk 1 downloads rows 256..512.
    assert_eq!(tail_chunk_window(1024, 0, 512, Some(256)), None);
    assert_eq!(tail_chunk_window(1024, 512, 512, Some(256)), Some((256, 256)));
    // 600-token prompt in 512 + 88 chunks, tail = 256 -> keep_from = 344 -> chunk 0: 344..512 (168), chunk 1: 0..88.
    assert_eq!(tail_chunk_window(600, 0, 512, Some(256)), Some((344, 168)));
    assert_eq!(tail_chunk_window(600, 512, 88, Some(256)), Some((0, 88)));
    // tail = None downloads every chunk in full.
    assert_eq!(tail_chunk_window(1024, 0, 512, None), Some((0, 512)));
    // tail = 0 clamps to 1 so the final row (self.hidden) is always downloaded.
    assert_eq!(tail_chunk_window(512, 0, 512, Some(0)), Some((511, 1)));
}

#[test]
fn hip_decode_matches_verify_bitwise() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model_path) = find_test_model() else {
        eprintln!("skipping hip_decode_matches_verify_bitwise: no test model found");
        return;
    };
    let g = Arc::new(GgufFile::open(&model_path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let mut exec = match HipExec::new(Arc::clone(&g), cfg.clone(), 16, 0, None, 0) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skipping hip_decode_matches_verify_bitwise: {e}");
            return;
        }
    };

    let pt: Vec<u32> = (0..16).collect();
    let prompt = [1u32, 42, 100, 200, 300, 400];
    let test_toks = [500u32, 600, 700, 800];

    for n in 2..=4 {
        let toks = &test_toks[..n];
        // Path A: single-token decode (n calls)
        exec.reset_recurrent().unwrap();
        exec.forward_batch(
            &prompt,
            0,
            &pt,
            Out {
                logits: false,
                hidden: false,
            },
        )
        .unwrap();
        let mut dec_logits = Vec::with_capacity(n);
        let mut dec_hiddens = Vec::with_capacity(n);
        for (i, &tok) in toks.iter().enumerate() {
            exec.forward(
                tok,
                prompt.len() + i,
                &pt,
                Out {
                    logits: true,
                    hidden: true,
                },
            )
            .unwrap();
            dec_logits.push(exec.logits().to_vec());
            dec_hiddens.push(exec.hidden().to_vec());
        }

        // Path B: batched verify_logits (1 call of n tokens)
        exec.reset_recurrent().unwrap();
        exec.forward_batch(
            &prompt,
            0,
            &pt,
            Out {
                logits: false,
                hidden: false,
            },
        )
        .unwrap();
        let (ver_logits, ver_hiddens) = exec
            .forward_verify_logits(toks, prompt.len(), &pt)
            .unwrap()
            .expect("verify_logits returned None");

        // Also check verify_argmax matches decode argmax
        exec.reset_recurrent().unwrap();
        exec.forward_batch(
            &prompt,
            0,
            &pt,
            Out {
                logits: false,
                hidden: false,
            },
        )
        .unwrap();
        let (ver_argmax, _) = exec
            .forward_verify_argmax(toks, prompt.len(), &pt)
            .unwrap()
            .expect("verify_argmax returned None");

        for i in 0..n {
            let mut h_diffs = 0usize;
            let mut h_max_abs = 0.0f32;
            let mut h_max_ulp = 0u32;
            for (&a, &b) in dec_hiddens[i].iter().zip(&ver_hiddens[i]) {
                if a.to_bits() != b.to_bits() {
                    h_diffs += 1;
                    h_max_abs = h_max_abs.max((a - b).abs());
                    h_max_ulp = h_max_ulp.max(a.to_bits().abs_diff(b.to_bits()));
                }
            }
            let mut l_diffs = 0usize;
            let mut l_max_abs = 0.0f32;
            let mut l_max_ulp = 0u32;
            for (&a, &b) in dec_logits[i].iter().zip(&ver_logits[i]) {
                if a.to_bits() != b.to_bits() {
                    l_diffs += 1;
                    l_max_abs = l_max_abs.max((a - b).abs());
                    l_max_ulp = l_max_ulp.max(a.to_bits().abs_diff(b.to_bits()));
                }
            }
            let dec_top = dec_logits[i]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32)
                .unwrap();
            assert_eq!(
                h_diffs,
                0,
                "n={n} tok[{i}] hidden mismatch ({} diffs, max_abs={h_max_abs:.3e}, max_ulp={h_max_ulp}) on {}",
                h_diffs,
                model_path.display()
            );
            assert_eq!(
                l_diffs,
                0,
                "n={n} tok[{i}] logits mismatch ({} diffs, max_abs={l_max_abs:.3e}, max_ulp={l_max_ulp}) on {}",
                l_diffs,
                model_path.display()
            );
            assert_eq!(dec_top, ver_argmax[i], "n={n} tok[{i}] argmax mismatch");
        }
    }
}
