//! Damaged audio uploads must end in an error (or in some sound), never in a crash, a panic or an endless loop.
use ocak_engine::audio::decode::decode_audio_mono_16k_hinted;

fn wav() -> Vec<u8> {
    let data: Vec<u8> = (0..8000i32).flat_map(|i| (((i * 37) % 2000 - 1000) as i16).to_le_bytes()).collect();
    let mut b = b"RIFF".to_vec();
    b.extend((36 + data.len() as u32).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    b.extend(44100u32.to_le_bytes());
    b.extend(176400u32.to_le_bytes());
    b.extend(4u16.to_le_bytes());
    b.extend(16u16.to_le_bytes());
    b.extend(b"data");
    b.extend((data.len() as u32).to_le_bytes());
    b.extend(data);
    b
}

#[test]
fn damaged_audio_fails_cleanly() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/audio");
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .map(|p| (p.extension().unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap()))
        .collect();
    files.sort();
    files.push(("wav".into(), wav()));
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let seed = env("OCAK_FUZZ_SEED", 0);
    for i in seed..seed + env("OCAK_FUZZ_ITERS", 400) {
        let mut s = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 8) as usize
        };
        let (ext, data) = &files[i as usize % files.len()];
        let mut b = data.clone();
        for _ in 0..1 + next() % 5 {
            // Half of the damage goes to the headers.
            let n = if next() % 2 == 0 { b.len().min(600) } else { b.len() };
            let at = next() % n;
            match next() % 4 {
                0 => b[at] ^= 1 << (next() % 8),
                1 => b[at] = [0, 0xFF, 0x7F, 0x80][next() % 4],
                2 => {
                    let k = (next() % 9).min(b.len() - at - 1);
                    b.drain(at..at + k);
                }
                _ => {
                    let end = (at + 4).min(b.len());
                    b[at..end].fill([0, 0xFF][next() % 2]);
                }
            }
        }
        if std::env::var_os("OCAK_FUZZ_VERBOSE").is_some() {
            eprintln!("seed {i} {ext}");
        }
        let t = std::time::Instant::now();
        let r = std::panic::catch_unwind(|| decode_audio_mono_16k_hinted(&b, Some(ext)).map(|v| v.len()));
        assert!(r.is_ok(), "seed {i} {ext} panicked");
        assert!(t.elapsed().as_secs() < 20, "seed {i} {ext} took {:?}", t.elapsed());
    }
}
