//! Tokenizer differential / timing tool: `tok_dump <corpus.txt> <model.gguf>...`
//! Prints, per model, an FNV hash over all token ids of the corpus (whole file, then per 4 KiB slice
//! hashes) plus load and encode times, so two builds can be diffed.
use ocak_gguf::GgufFile;
use ocak_tok::Tokenizer;
use std::time::Instant;

fn fnv(ids: &[u32]) -> u64 {
    ids.iter()
        .fold(0xcbf29ce484222325u64, |h, &i| (h ^ i as u64).wrapping_mul(0x100000001b3))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let corpus = std::fs::read_to_string(&args[0]).expect("corpus");
    for path in &args[1..] {
        let g = GgufFile::open(std::path::Path::new(path)).expect("gguf");
        let t0 = Instant::now();
        let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let ids = tok.encode(&corpus, false, false);
        let enc_ms = t1.elapsed().as_secs_f64() * 1e3;
        // Slices at char boundaries.
        let mut slice_hash = 0u64;
        let mut start = 0;
        while start < corpus.len() {
            let mut end = (start + 4096).min(corpus.len());
            while !corpus.is_char_boundary(end) {
                end += 1;
            }
            slice_hash ^= fnv(&tok.encode(&corpus[start..end], true, true)).rotate_left((start / 4096 % 63) as u32);
            start = end;
        }
        let name = std::path::Path::new(path).file_name().unwrap().to_string_lossy();
        println!(
            "{name}: n={} hash={:016x} slices={:016x} | load {load_ms:.1} ms, encode {enc_ms:.1} ms ({:.2} MB/s)",
            ids.len(),
            fnv(&ids),
            slice_hash,
            corpus.len() as f64 / 1e6 / (enc_ms / 1e3)
        );
    }
}
