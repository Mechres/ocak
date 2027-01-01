//! `vision_chat <decoder.gguf> <mmproj.gguf> <image.ppm> "<question>" [max_tokens]`
//! Answers a question about a binary PPM (P6) image (greedy; CPU, or `OCAK_BACKEND=vk|hip` for the GPU
//! executors) with any supported projector. The image may have any size (resized like llama.cpp). Compare with
//! `llama-mtmd-cli -m <decoder> --mmproj <mmproj> --image <image.ppm> -p "<question>" --temp 0`.
//! `OCAK_VISION_PROMPT=<file>`: the whole raw prompt instead of the Qwen-VL one, with `<__media__>` where the image
//! goes (e.g. mtmd-cli's `formatted_chat.prompt` from `-v`); `<question>` is then ignored.
use ocak_engine::vision::VisionEncoder;
use ocak_engine::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};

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
    let enc = VisionEncoder::load_for(&a[2], &a[1], std::env::var("OCAK_BACKEND").is_ok()).expect("mmproj");
    let max_tokens = std::env::var("OCAK_VISION_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let picture = enc.prepare(&rgb, w, h, max_tokens).expect("preprocess");
    let t0 = std::time::Instant::now();
    let emb = enc.encode_picture(&picture).expect("encode");
    let minicpm = emb.canvas.is_some();
    eprintln!("vision: {w}x{h}, {} tokens in {:.1}s", emb.main.len(), t0.elapsed().as_secs_f32());
    let mut eng = NativeEngine::load(
        &a[1],
        EngineOptions {
            backend: match std::env::var("OCAK_BACKEND").as_deref() {
                Ok("vk") => BackendKind::Vulkan,
                Ok("hip") => BackendKind::Hip,
                _ => BackendKind::CpuAvx2,
            },
            max_ctx: 4096,
            kv_pages: 512,
        },
    )
    .expect("decoder");
    let req = GenRequest {
        prompt: match std::env::var("OCAK_VISION_PROMPT") {
            Ok(file) => {
                let raw = std::fs::read_to_string(file).expect("prompt file");
                let arch = ocak_gguf::GgufFile::open(&a[1])
                    .ok()
                    .and_then(|g| g.get_str("general.architecture").map(str::to_string))
                    .unwrap_or_default();
                let marker = match arch.as_str() {
                    "gemma4" => "<|image><|image|><image|>",
                    "gemma3" => "<start_of_image><image_soft_token><end_of_image>",
                    "muse-glimmer" => "<|image_start|><|patch|><|image_end|>",
                    "inkling2_loop" => "<|unused_200054|>",
                    _ if minicpm => "<image_id>0</image_id><image>",
                    _ => "<|vision_start|><|image_pad|><|vision_end|>",
                };
                raw.replace("<__media__>", marker)
            }
            Err(_) if minicpm => format!(
                "<|im_start|>user\n<image_id>0</image_id><image>\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                a[4]
            ),
            Err(_) => format!(
                "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n",
                a[4]
            ),
        }
        .into(),
        parse_special: true,
        max_tokens: a.get(5).map(|s| s.parse().unwrap()).unwrap_or(64),
        sampler: SamplerParams {
            temperature: 0.0,
            ..Default::default()
        },
        stop: Vec::new(),
        json_mode: false,
        json_schema: None,
        forced_call: None,
        logprobs: None,
        thinking: None,
        images: vec![std::sync::Arc::new(emb)],
        hiddens: None,
        call_tokens: None,
    };
    let t1 = std::time::Instant::now();
    let mut text = String::new();
    let res = eng
        .generate(&req, |_, piece| {
            text.push_str(piece);
            true
        })
        .expect("generate");
    eprintln!("decode: {:.1}s, {} prompt tokens", t1.elapsed().as_secs_f32(), res.timings.prompt_n);
    println!("{text}");
}
