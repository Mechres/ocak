//! `vision_chat <decoder.gguf> <mmproj.gguf> <image.ppm> "<question>" [max_tokens]`
//! Answers a question about a binary PPM (P6) image with the CPU Qwen3-VL path (greedy). The image sides
//! must already be multiples of 32 (no resizing yet). Compare with
//! `llama-mtmd-cli -m <decoder> --mmproj <mmproj> --image <image.ppm> -p "<question>" --temp 0`.
use ocak_engine::vision::Qwen3VlEncoder;
use ocak_engine::{BackendKind, EngineOptions, NativeEngine};

fn read_ppm(path: &str) -> (usize, usize, Vec<u8>) {
    let d = std::fs::read(path).expect("read image");
    let mut i = 0;
    let mut tok = || {
        while d[i].is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while !d[i].is_ascii_whitespace() {
            i += 1;
        }
        String::from_utf8_lossy(&d[s..i]).to_string()
    };
    assert_eq!(tok(), "P6");
    let (w, h, max): (usize, usize, usize) = (tok().parse().unwrap(), tok().parse().unwrap(), tok().parse().unwrap());
    assert_eq!(max, 255);
    (w, h, d[i + 1..i + 1 + w * h * 3].to_vec())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h, rgb) = read_ppm(&a[3]);
    let mut chw = vec![0f32; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                chw[(c * h + y) * w + x] = (rgb[(y * w + x) * 3 + c] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
    }
    let t0 = std::time::Instant::now();
    let enc = Qwen3VlEncoder::load(&a[2]).expect("mmproj");
    let emb = enc.encode(&chw, h, w).expect("encode");
    eprintln!("vision: {} tokens in {:.1}s", emb.main.len(), t0.elapsed().as_secs_f32());
    let mut eng = NativeEngine::load(
        &a[1],
        EngineOptions {
            backend: BackendKind::CpuAvx2,
            max_ctx: 4096,
            kv_pages: 512,
        },
    )
    .expect("decoder");
    let prefix = eng.tokenizer.encode("<|im_start|>user\n<|vision_start|>", false, true);
    let suffix = eng
        .tokenizer
        .encode(&format!("<|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n", a[4]), false, true);
    let t1 = std::time::Instant::now();
    let max: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(64);
    let out = eng.generate_image_greedy(&prefix, &emb, &suffix, max).expect("generate");
    eprintln!("decode: {:.1}s", t1.elapsed().as_secs_f32());
    println!("{out}");
}
