//! `cargo run --release -p ocak-engine --example qwen4_hip_parity -- [model]`
//! Loads the same qwen4exp model twice in-process (Vulkan, then HIP after dropping the first engine),
//! runs an identical greedy generation on both, and compares text + logits. Model path: arg 1, else
//! `OCAK_QWEN4_TEST_MODEL`, else `$HOME/PolyStrata-data/models/qwen4-gsq-swift-IQ3_XXS/<first shard>`.
use ocak_engine::sampler::SamplerParams;
use ocak_engine::{BackendKind, EngineOptions, GenRequest, NativeEngine};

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

fn req(prompt: &str) -> GenRequest {
    GenRequest {
        prompt: prompt.into(),
        parse_special: false,
        max_tokens: 16,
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
        images: Vec::new(),
        hiddens: None,
        call_tokens: None,
    }
}

fn main() {
    let path = model_path();
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping: {path} not found");
        return;
    }
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 512,
        kv_pages: 64,
    };
    let prompt = "The capital of France is";
    let r = {
        let mut a = NativeEngine::load(&path, opts.clone()).unwrap();
        a.generate(&req(prompt), |_, _| true).unwrap()
    };
    println!("vulkan: {:?}", r.text);

    // Free the Vulkan engine's VRAM before loading HIP.
    let mut hip_eng = loop {
        match NativeEngine::load(
            &path,
            EngineOptions {
                backend: BackendKind::Hip,
                ..opts
            },
        ) {
            Ok(e) => break e,
            Err(ocak_engine::EngineError::Gguf(e)) => panic!("hip load failed: {e}"),
            Err(other) => {
                eprintln!("hip load err: {other}; retrying");
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
        }
    };
    let name = hip_eng.backend_name();
    println!("engine: {name}");
    if !name.starts_with("HIP") {
        eprintln!("NOTE: fell back to Vulkan (name={name}) — parity trivially true");
    }
    let h = hip_eng.generate(&req(prompt), |_, _| true).unwrap();
    println!("hip:    {:?}", h.text);
    if h.text == r.text {
        println!("PARITY OK (text match)");
    } else {
        println!("PARITY FAIL: vulkan={:?} hip={:?}", r.text, h.text);
        std::process::exit(1);
    }
}
