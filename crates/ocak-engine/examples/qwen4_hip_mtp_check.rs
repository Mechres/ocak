use ocak_engine::exec::{Executor, Out};
use ocak_engine::qwen4_hip::Qwen4HipExec;
use ocak_gguf::GgufFile;
use std::sync::Arc;

fn argmax(v: &[f32]) -> u32 {
    let mut bi = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi as u32
}
fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    let mut idx: Vec<usize> = (0..b.len()).collect();
    idx.sort_by(|&x, &y| b[y].total_cmp(&b[x]));
    idx[..16].iter().map(|&i| (a[i] - b[i]).abs()).fold(0.0, f32::max)
}
fn main() {
    let home = std::env::var("HOME").unwrap_or_default();
    let path = format!("{home}/PolyStrata-data/models/qwen4-gsq-swift-IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let out = Out {
        logits: true,
        hidden: false,
    };
    let pt: Vec<u32> = Vec::new();

    // verify + rollback
    let mut ex = Qwen4HipExec::new(Arc::clone(&g), 2048).unwrap();
    assert!(ex.native_mtp());
    let verify_cap = ex.reserve_verify_state(4);
    let prompt: Vec<u32> = vec![
        760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
    ];
    let chunk: [u32; 3] = [9564, 13, 561];
    let alt: u32 = 11751;
    let n = prompt.len();
    ex.reset_recurrent().unwrap();
    ex.forward_batch(&prompt, 0, &pt, out).unwrap();
    let mut seq = Vec::new();
    for (i, &t) in chunk.iter().enumerate() {
        ex.forward(t, n + i, &pt, out).unwrap();
        seq.push(ex.logits().to_vec());
    }
    let seqa = |ex: &mut Qwen4HipExec, k: usize| -> Vec<f32> {
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        for (i, &t) in chunk[..=k].iter().enumerate() {
            ex.forward(t, n + i, &pt, out).unwrap();
        }
        ex.forward(alt, n + k + 1, &pt, out).unwrap();
        ex.logits().to_vec()
    };
    let seq_alt1 = seqa(&mut ex, 1);
    let seq_alt0 = seqa(&mut ex, 0);
    ex.reset_recurrent().unwrap();
    ex.forward_batch(&prompt, 0, &pt, out).unwrap();
    let (ls, hs) = ex.forward_verify_logits(&chunk, n, &pt).unwrap().expect("verify");
    for i in 0..3 {
        let d = maxdiff(&ls[i], &seq[i]);
        eprintln!("verify row {i}: maxdiff {d:.4} argmax {} vs {}", argmax(&ls[i]), argmax(&seq[i]));
        assert_eq!(argmax(&ls[i]), argmax(&seq[i]));
        assert_eq!(hs[i].len(), 4 * 2048);
    }
    ex.restore_recurrent_to(1).unwrap();
    ex.forward(alt, n + 2, &pt, out).unwrap();
    let d1 = maxdiff(ex.logits(), &seq_alt1);
    eprintln!("rollback to 1 maxdiff {d1:.4}");
    assert!(d1 < 0.5);
    ex.reset_recurrent().unwrap();
    ex.forward_batch(&prompt, 0, &pt, out).unwrap();
    ex.forward_verify2_argmax([chunk[0], chunk[1]], n, &pt).unwrap().unwrap();
    ex.restore_recurrent_to(0).unwrap();
    ex.forward(alt, n + 1, &pt, out).unwrap();
    let d0 = maxdiff(ex.logits(), &seq_alt0);
    eprintln!("rollback to 0 maxdiff {d0:.4}");
    assert!(d0 < 0.5);
    if verify_cap >= 4 {
        // 4 drafts: five verify rows against five sequential decode steps.
        let chunk5: [u32; 5] = [9564, 13, 561, 6511, 314];
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let mut seq5 = Vec::new();
        for (i, &t) in chunk5.iter().enumerate() {
            ex.forward(t, n + i, &pt, out).unwrap();
            seq5.push(ex.logits().to_vec());
        }
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let (ls5, hs5) = ex.forward_verify_logits(&chunk5, n, &pt).unwrap().expect("verify 5");
        for i in 0..5 {
            let d = maxdiff(&ls5[i], &seq5[i]);
            eprintln!("verify5 row {i}: maxdiff {d:.4} argmax {} vs {}", argmax(&ls5[i]), argmax(&seq5[i]));
            assert_eq!(argmax(&ls5[i]), argmax(&seq5[i]));
            assert_eq!(hs5[i].len(), 4 * 2048);
        }
        ex.restore_recurrent_to(3).unwrap();
        ex.forward(alt, n + 4, &pt, out).unwrap();
    }

    // MTP acceptance
    ex.reset_recurrent().unwrap();
    let prompt: Vec<u32> = vec![
        623, 279, 3988, 6353, 279, 2235, 7397, 4600, 14428, 1441, 310, 279, 54517, 11, 1332, 780, 2526, 14882, 28260, 364, 1384, 13, 1216,
        12689, 1086, 279, 61789, 11, 14943, 974, 494, 279, 26655, 11, 321, 14936, 279, 6797, 9704, 888, 279, 11012, 2919, 1345, 500, 346,
        68042, 4086, 806, 3294, 13,
    ];
    let n = prompt.len();
    let rows = ex.forward_batch_collect_hiddens_tail(&prompt, 0, &pt, 256).unwrap();
    assert_eq!(rows.len(), n);
    assert_eq!(rows[0].len(), 4 * 2048);
    let t0 = std::time::Instant::now();
    assert_eq!(ex.mtp_warm(&rows[..n - 1], &prompt[1..], 0).unwrap(), n - 1);
    eprintln!("warm {} rows in {:.1} ms", n - 1, t0.elapsed().as_secs_f64() * 1e3);
    let mut h = ex.mtp_hidden().to_vec();
    assert_eq!(h.len(), rows[n - 1].len());
    let mut tok = argmax(ex.logits());
    let (mut hit, mut total) = (0, 0);
    for step in 0..60 {
        let pos = n + step;
        let t0 = std::time::Instant::now();
        let d = ex.mtp_draft(Some(&h), tok, pos - 1).unwrap();
        let dm = t0.elapsed().as_secs_f64() * 1e3;
        ex.forward(
            tok,
            pos,
            &pt,
            Out {
                logits: true,
                hidden: true,
            },
        )
        .unwrap();
        let next = argmax(ex.logits());
        let warm_h = std::mem::take(&mut h);
        assert_eq!(ex.mtp_warm(&[warm_h], &[tok], pos - 1).unwrap(), 1);
        h = ex.mtp_hidden().to_vec();
        total += 1;
        hit += usize::from(d == next);
        if step == 0 {
            eprintln!("first draft {d} next {next} ({dm:.1} ms)");
        }
        tok = next;
    }
    eprintln!("HIP MTP draft acceptance: {hit}/{total}");
    assert!(hit * 10 >= total * 3, "low acceptance {hit}/{total}");
    println!("HIP MTP CHECK OK");
}
