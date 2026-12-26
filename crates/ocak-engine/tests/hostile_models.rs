//! Model files that are odd must load; files that are broken must fail with an error (or a contained panic), never take
//! the process down. A tiny llama model is built in memory, varied and corrupted.
//!
//! `cargo test --release -p ocak-engine --test hostile_models -- --ignored` corrupts it `OCAK_FUZZ_ITERS` times from
//! `OCAK_FUZZ_SEED` on; the seed is printed before each file, so the last one names a crash.
use ocak_engine::engine::{BackendKind, EngineOptions, FinishReason, GenRequest, Generated, NativeEngine, ThinkingCfg};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Clone, Debug)]
enum Kv {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    Ints(Vec<i32>),
    Floats(Vec<f32>),
}

#[derive(Clone)]
struct Tensor {
    name: String,
    ne: Vec<u64>,
    data: Vec<f32>,
}

#[derive(Clone)]
struct Model {
    kv: Vec<(String, Kv)>,
    tensors: Vec<Tensor>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const N_EMBD: u64 = 32;
const N_VOCAB: u64 = 64;

impl Model {
    fn tiny() -> Self {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let s = |v: &str| Kv::Str(v.to_string());
        let mut toks: Vec<String> = ["<unk>", "<s>", "</s>", "▁"].iter().map(|t| t.to_string()).collect();
        toks.extend((0..26u8).map(|i| ((b'a' + i) as char).to_string()));
        toks.extend((toks.len()..N_VOCAB as usize).map(|i| format!("tok{i}")));
        let types: Vec<i32> = (0..N_VOCAB as i32).map(|i| if i < 3 { 3 } else { 1 }).collect();
        let kv = vec![
            ("general.architecture", s("llama")),
            ("llama.block_count", Kv::U32(2)),
            ("llama.context_length", Kv::U32(256)),
            ("llama.embedding_length", Kv::U32(N_EMBD as u32)),
            ("llama.feed_forward_length", Kv::U32(64)),
            ("llama.attention.head_count", Kv::U32(4)),
            ("llama.attention.head_count_kv", Kv::U32(2)),
            ("llama.attention.layer_norm_rms_epsilon", Kv::F32(1e-5)),
            ("llama.rope.freq_base", Kv::F32(10000.0)),
            ("llama.rope.dimension_count", Kv::U32(8)),
            ("tokenizer.ggml.model", s("llama")),
            ("tokenizer.ggml.tokens", Kv::Strs(toks)),
            ("tokenizer.ggml.scores", Kv::Floats((0..N_VOCAB).map(|i| -(i as f32)).collect())),
            ("tokenizer.ggml.token_type", Kv::Ints(types)),
            ("tokenizer.ggml.bos_token_id", Kv::U32(1)),
            ("tokenizer.ggml.eos_token_id", Kv::U32(2)),
            ("tokenizer.ggml.add_bos_token", Kv::Bool(true)),
            ("tokenizer.chat_template", s("{% for m in messages %}{{ m.content }}{% endfor %}")),
        ];
        let mut tensors = Vec::new();
        let mut t = |name: String, ne: &[u64]| {
            let n: u64 = ne.iter().product();
            let data = (0..n).map(|_| (rng.below(2001) as f32 - 1000.0) / 5000.0).collect();
            tensors.push(Tensor {
                name,
                ne: ne.to_vec(),
                data,
            });
        };
        t("token_embd.weight".into(), &[N_EMBD, N_VOCAB]);
        t("output_norm.weight".into(), &[N_EMBD]);
        t("output.weight".into(), &[N_EMBD, N_VOCAB]);
        for i in 0..2 {
            for (n, ne) in [
                ("attn_norm", vec![N_EMBD]),
                ("attn_q", vec![N_EMBD, 32]),
                ("attn_k", vec![N_EMBD, 16]),
                ("attn_v", vec![N_EMBD, 16]),
                ("attn_output", vec![32, N_EMBD]),
                ("ffn_norm", vec![N_EMBD]),
                ("ffn_gate", vec![N_EMBD, 64]),
                ("ffn_up", vec![N_EMBD, 64]),
                ("ffn_down", vec![64, N_EMBD]),
            ] {
                t(format!("blk.{i}.{n}.weight"), &ne);
            }
        }
        Self {
            kv: kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            tensors,
        }
    }

    /// A tiny Qwen3.5 with an MTP head. Every `interval`-th layer has attention, the others are recurrent.
    fn tiny_mtp(interval: u32) -> Self {
        let mut m = Self::tiny().arch("qwen35");
        for (k, v) in [
            ("block_count", 3),
            ("nextn_predict_layers", 1),
            ("full_attention_interval", interval),
            ("ssm.group_count", 2),
            ("ssm.time_step_rank", 2),
            ("ssm.state_size", 8),
            ("ssm.conv_kernel", 4),
        ] {
            m = m.set(&format!("qwen35.{k}"), Kv::U32(v));
        }
        let attention = [
            ("attn_q.weight", vec![N_EMBD, 64]),
            ("attn_k.weight", vec![N_EMBD, 16]),
            ("attn_v.weight", vec![N_EMBD, 16]),
            ("attn_output.weight", vec![32, N_EMBD]),
            ("attn_q_norm.weight", vec![8]),
            ("attn_k_norm.weight", vec![8]),
        ];
        let recurrent = [
            ("attn_qkv.weight", vec![N_EMBD, 48]),
            ("attn_gate.weight", vec![N_EMBD, 16]),
            ("ssm_alpha.weight", vec![N_EMBD, 2]),
            ("ssm_beta.weight", vec![N_EMBD, 2]),
            ("ssm_out.weight", vec![16, N_EMBD]),
            ("ssm_conv1d.weight", vec![4, 48]),
            ("ssm_dt.bias", vec![2]),
            ("ssm_a", vec![2]),
            ("ssm_norm.weight", vec![8]),
        ];
        let both = [
            ("attn_norm.weight", vec![N_EMBD]),
            ("post_attention_norm.weight", vec![N_EMBD]),
            ("ffn_gate.weight", vec![N_EMBD, 64]),
            ("ffn_up.weight", vec![N_EMBD, 64]),
            ("ffn_down.weight", vec![64, N_EMBD]),
        ];
        let head = [
            ("nextn.eh_proj.weight", vec![2 * N_EMBD, N_EMBD]),
            ("nextn.enorm.weight", vec![N_EMBD]),
            ("nextn.hnorm.weight", vec![N_EMBD]),
        ];
        m.tensors.retain(|t| !t.name.starts_with("blk."));
        let mut rng = Rng(7);
        for i in 0..3 {
            let mixer = if i == 2 || (i + 1) % interval == 0 {
                &attention[..]
            } else {
                &recurrent[..]
            };
            for (n, ne) in both.iter().chain(mixer).chain(if i == 2 { &head[..] } else { &[] }) {
                let len: u64 = ne.iter().product();
                m.tensors.push(Tensor {
                    name: format!("blk.{i}.{n}"),
                    ne: ne.clone(),
                    data: (0..len).map(|_| (rng.below(2001) as f32 - 1000.0) / 5000.0).collect(),
                });
            }
        }
        m
    }

    fn set(mut self, key: &str, v: Kv) -> Self {
        match self.kv.iter_mut().find(|(k, _)| k == key) {
            Some(e) => e.1 = v,
            None => self.kv.push((key.to_string(), v)),
        }
        self
    }

    /// The same tensors under another architecture name (keys renamed to match). Some then lack a tensor or a key; those
    /// that have all they need take their own code paths.
    fn arch(mut self, name: &str) -> Self {
        for (k, v) in &mut self.kv {
            if k == "general.architecture" {
                *v = Kv::Str(name.into());
            } else if let Some(rest) = k.strip_prefix("llama.") {
                *k = format!("{name}.{rest}");
            }
        }
        self
    }

    fn without(mut self, key: &str) -> Self {
        self.kv.retain(|(k, _)| k != key);
        self
    }

    /// Tensor `name` with other dimensions (data cut or zero-extended to match).
    fn shape(mut self, name: &str, ne: &[u64]) -> Self {
        let t = self.tensors.iter_mut().find(|t| t.name == name).unwrap();
        t.ne = ne.to_vec();
        t.data.resize(ne.iter().product::<u64>() as usize, 0.0);
        self
    }

    fn tokens(&self) -> Vec<String> {
        match &self.kv.iter().find(|(k, _)| k == "tokenizer.ggml.tokens").unwrap().1 {
            Kv::Strs(t) => t.clone(),
            _ => unreachable!(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        fn st(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((self.tensors.len() as u64).to_le_bytes());
        b.extend((self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            st(&mut b, k);
            let arr = |b: &mut Vec<u8>, ty: u32, n: usize| {
                b.extend(9u32.to_le_bytes());
                b.extend(ty.to_le_bytes());
                b.extend((n as u64).to_le_bytes());
            };
            match v {
                Kv::U32(x) => {
                    b.extend(4u32.to_le_bytes());
                    b.extend(x.to_le_bytes());
                }
                Kv::U64(x) => {
                    b.extend(10u32.to_le_bytes());
                    b.extend(x.to_le_bytes());
                }
                Kv::F32(x) => {
                    b.extend(6u32.to_le_bytes());
                    b.extend(x.to_le_bytes());
                }
                Kv::Bool(x) => {
                    b.extend(7u32.to_le_bytes());
                    b.push(*x as u8);
                }
                Kv::Str(x) => {
                    b.extend(8u32.to_le_bytes());
                    st(&mut b, x);
                }
                Kv::Strs(x) => {
                    arr(&mut b, 8, x.len());
                    x.iter().for_each(|s| st(&mut b, s));
                }
                Kv::Ints(x) => {
                    arr(&mut b, 5, x.len());
                    x.iter().for_each(|v| b.extend(v.to_le_bytes()));
                }
                Kv::Floats(x) => {
                    arr(&mut b, 6, x.len());
                    x.iter().for_each(|v| b.extend(v.to_le_bytes()));
                }
            }
        }
        let mut off = 0u64;
        for t in &self.tensors {
            st(&mut b, &t.name);
            b.extend((t.ne.len() as u32).to_le_bytes());
            t.ne.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
            off += (t.data.len() as u64 * 4).next_multiple_of(32);
        }
        b.resize(b.len().next_multiple_of(32), 0);
        for t in &self.tensors {
            t.data.iter().for_each(|v| b.extend(v.to_le_bytes()));
            b.resize(b.len().next_multiple_of(32), 0);
        }
        b
    }
}

/// Loads the file and generates a few tokens: the reply's token count, or why not.
fn run(bytes: &[u8], prompt: &str, backend: BackendKind) -> Result<usize, String> {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("ocak-hostile-{}-{id}.gguf", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| {
        let opts = EngineOptions {
            backend,
            max_ctx: 128,
            kv_pages: 16,
        };
        let mut e = NativeEngine::load(&p, opts).map_err(|e| format!("load: {e}"))?;
        let mut n = 0;
        let req = GenRequest {
            prompt: prompt.into(),
            max_tokens: 6,
            parse_special: true,
            sampler: Default::default(),
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        e.generate(&req, |_, _| {
            n += 1;
            true
        })
        .map_err(|e| format!("generate: {e}"))?;
        Ok(n)
    }));
    std::fs::remove_file(&p).ok();
    r.unwrap_or_else(|e| {
        let m = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(format!("panic: {}", m.unwrap_or_default()))
    })
}

/// What fine-tunes, merges and unusual converters do to a file. None of it may stop a model from running.
fn tuned() -> Vec<(&'static str, Model)> {
    let m = Model::tiny;
    let mut more_tokens = m().tokens();
    more_tokens.extend(["<|tool|>".to_string(), "<|extra|>".to_string()]);
    let fewer = m().tokens()[..40].to_vec();
    let mut extra = m();
    extra.tensors.push(Tensor {
        name: "blk.0.lora_note.weight".into(),
        ne: vec![3, 5, 7],
        data: vec![0.5; 105],
    });
    extra.tensors.push(Tensor {
        name: "classifier.weight".into(),
        ne: vec![7],
        data: vec![1.0; 7],
    });
    let mut dup = m().tokens();
    dup[50] = dup[49].clone();
    let mut untied = m();
    untied.tensors.retain(|t| t.name != "output.weight");
    vec![
        ("unchanged", m()),
        (
            "unknown metadata",
            m().set("my.finetune.notes", Kv::Str("abliterated".into()))
                .set("general.size", Kv::U64(u64::MAX)),
        ),
        ("unknown tensors", extra),
        (
            "tokens added, embeddings not resized",
            m().set("tokenizer.ggml.tokens", Kv::Strs(more_tokens)),
        ),
        (
            "embeddings padded beyond the tokens",
            m().set("tokenizer.ggml.tokens", Kv::Strs(fewer)),
        ),
        (
            "BOS outside the vocabulary",
            m().set("tokenizer.ggml.bos_token_id", Kv::U32(1_000_000)),
        ),
        (
            "EOS outside the vocabulary",
            m().set("tokenizer.ggml.eos_token_id", Kv::U32(u32::MAX)),
        ),
        (
            "no BOS / EOS",
            m().without("tokenizer.ggml.bos_token_id").without("tokenizer.ggml.eos_token_id"),
        ),
        (
            "no scores or types",
            m().without("tokenizer.ggml.scores").without("tokenizer.ggml.token_type"),
        ),
        (
            "short scores and types",
            m().set("tokenizer.ggml.scores", Kv::Floats(vec![0.0; 5]))
                .set("tokenizer.ggml.token_type", Kv::Ints(vec![3; 3])),
        ),
        ("duplicate tokens", m().set("tokenizer.ggml.tokens", Kv::Strs(dup))),
        (
            "broken chat template",
            m().set("tokenizer.chat_template", Kv::Str("{% if %}{{".into())),
        ),
        ("no chat template", m().without("tokenizer.chat_template")),
        ("tied output", untied),
        ("huge context_length", m().set("llama.context_length", Kv::U32(u32::MAX))),
        (
            "wider vocabulary",
            m().shape("token_embd.weight", &[N_EMBD, 100])
                .shape("output.weight", &[N_EMBD, 100]),
        ),
    ]
}

/// gpt-oss scales the RoPE frequencies of every layer (YaRN, factor 32), over the unrounded range it was trained with.
/// Leaving them unscaled still answers short prompts, but turns long ones into garbage.
#[test]
fn gpt_oss_scales_rope_in_every_layer() {
    let k = |s: &str| format!("llama.{s}");
    let mut m = Model::tiny();
    for i in 0..2 {
        for (n, ne) in [
            ("ffn_gate_inp", vec![N_EMBD, 4]),
            ("ffn_gate_exps", vec![N_EMBD, 64, 4]),
            ("ffn_up_exps", vec![N_EMBD, 64, 4]),
            ("ffn_down_exps", vec![64, N_EMBD, 4]),
        ] {
            m.tensors.push(Tensor {
                name: format!("blk.{i}.{n}.weight"),
                data: vec![0.0; ne.iter().product::<u64>() as usize],
                ne,
            });
        }
    }
    let m = m
        .set(&k("attention.key_length"), Kv::U32(64))
        .set(&k("rope.dimension_count"), Kv::U32(64))
        .set(&k("rope.freq_base"), Kv::F32(150000.0))
        .set(&k("rope.scaling.type"), Kv::Str("yarn".into()))
        .set(&k("rope.scaling.factor"), Kv::F32(32.0))
        .set(&k("rope.scaling.original_context_length"), Kv::U32(4096))
        .set(&k("attention.sliding_window"), Kv::U32(128))
        .set(&k("expert_count"), Kv::U32(4))
        .set(&k("expert_used_count"), Kv::U32(2))
        .set(&k("expert_feed_forward_length"), Kv::U32(64))
        .arch("gpt-oss");
    let p = std::env::temp_dir().join(format!("ocak-yarn-{}.gguf", std::process::id()));
    std::fs::write(&p, m.bytes()).unwrap();
    let g = ocak_gguf::GgufFile::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    let cfg = ocak_engine::ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.layer_kinds.len(), 2);
    for l in &cfg.layer_kinds {
        assert!(matches!(
            l,
            ocak_engine::config::LayerKind::FullAttn {
                use_rope_factors: true,
                ..
            }
        ));
    }
    // Per-frequency divisors, then the magnitude scale (the values of the original implementation).
    let t = cfg.rope_factor_table(&g).unwrap();
    assert_eq!(t.len(), 33);
    let near = |a: f32, b: f64| assert!((a as f64 - b).abs() < 1e-3 * b, "{a} vs {b}");
    let corr = |rot: f64| 64.0 * (4096.0 / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * 150000f64.ln());
    let (low, high) = (corr(32.0), corr(1.0));
    for (i, &f) in t[..32].iter().enumerate() {
        let r = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        near(f, 1.0 / (r / 32.0 + 1.0 - r));
    }
    near(t[32], 1.0 + 0.1 * 32f64.ln());
}

/// The tiny model's greedy reply to "abc" with token `open` named `<|channel>` and `close` named `<channel|>`, on the
/// single-request path and in a slot.
fn channel_reply(open: usize, close: usize, json_mode: bool) -> ocak_engine::engine::GenResult {
    let mut toks = Model::tiny().tokens();
    (toks[open], toks[close]) = ("<|channel>".into(), "<channel|>".into());
    let types = (0..toks.len()).map(|i| if i == open || i == close { 4 } else { 1 }).collect();
    let m = Model::tiny()
        .set("tokenizer.ggml.tokens", Kv::Strs(toks))
        .set("tokenizer.ggml.token_type", Kv::Ints(types));
    let p = std::env::temp_dir().join(format!("ocak-channel-{}.gguf", std::process::id()));
    std::fs::write(&p, m.bytes()).unwrap();
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 128,
        kv_pages: 16,
    };
    let mut e = NativeEngine::load(&p, opts).unwrap();
    std::fs::remove_file(&p).ok();
    let req = GenRequest {
        prompt: "abc".into(),
        max_tokens: 6,
        parse_special: true,
        sampler: ocak_engine::SamplerParams {
            temperature: 0.0,
            ..Default::default()
        },
        stop: Vec::new(),
        json_mode,
        json_schema: None,
        logprobs: Some(2),
        thinking: None,
        images: Vec::new(),
    };
    let solo = e.generate(&req, |_, _| true).unwrap();
    let mut slots = vec![e.open_slot(req).unwrap()];
    while !e.step_slots(&mut slots, |_, _, _| true).unwrap()[0] {}
    assert_eq!(solo.tokens, e.close_slot(slots.remove(0)).tokens);
    solo
}

/// Gemma 4 may start with a reasoning block, also an empty one. JSON comes after it, but only if the model wants the block.
#[test]
fn json_starts_after_the_models_own_channel() {
    const SPACE: u32 = 3;
    let free = channel_reply(40, 41, false);
    let (wanted, runner_up) = (free.tokens[0], free.logprobs[0].top[1].0);
    let close = free.tokens[2];
    let json = channel_reply(wanted as usize, close as usize, true).tokens;
    assert_eq!(json[..3], free.tokens[..3]);
    assert!(json[3..].iter().all(|&t| t == SPACE), "not JSON: {json:?}");
    let json = channel_reply(runner_up as usize, close as usize, true).tokens;
    assert!(json.iter().all(|&t| t == SPACE), "not JSON: {json:?}");
}

#[test]
fn tuned_models_run() {
    for (what, m) in tuned() {
        let r = run(&m.bytes(), "abc", BackendKind::CpuAvx2);
        assert!(r.is_ok(), "{what}: {r:?}");
    }
    // Only a prompt that uses a token without an embedding is refused, and by name.
    let (_, m) = tuned().swap_remove(3);
    let mut m = m;
    if let Kv::Ints(t) = &mut m.kv.iter_mut().find(|(k, _)| k == "tokenizer.ggml.token_type").unwrap().1 {
        t.extend([4, 4]);
    }
    let e = run(&m.bytes(), "ab<|extra|>", BackendKind::CpuAvx2).unwrap_err();
    assert!(e.contains("<|extra|>") && e.starts_with("generate:"), "{e}");
}

/// A tiny model and a greedy request as `ocakd` passes one without `max_tokens`. The model never ends its reply by
/// itself: the end token's logit is always 0, below that of some other token.
fn lone_request(mut m: Model, backend: BackendKind) -> (NativeEngine, GenRequest) {
    let head = m.tensors.iter_mut().find(|t| t.name == "output.weight").unwrap();
    head.data[2 * N_EMBD as usize..3 * N_EMBD as usize].fill(0.0);
    let p = std::env::temp_dir().join(format!("ocak-lone-{}-{:?}.gguf", std::process::id(), std::thread::current().id()));
    std::fs::write(&p, m.bytes()).unwrap();
    let opts = EngineOptions {
        backend,
        max_ctx: 128,
        kv_pages: 16,
    };
    let mut e = NativeEngine::load(&p, opts).unwrap();
    std::fs::remove_file(&p).ok();
    e.set_prompt_lookup(true);
    let req = GenRequest {
        prompt: "abc".into(),
        max_tokens: usize::MAX,
        parse_special: true,
        sampler: ocak_engine::SamplerParams {
            temperature: 0.0,
            ..Default::default()
        },
        stop: Vec::new(),
        json_mode: false,
        json_schema: None,
        logprobs: None,
        thinking: None,
        images: Vec::new(),
    };
    (e, req)
}

/// Logits that are all NaN end a request with an error, not with token 0 up to the length limit. Here they begin after
/// the first token of the reply, whose embedding is broken.
fn nan_output_is_an_error(backend: BackendKind) {
    let broken = |tokens: std::ops::Range<usize>| {
        let mut m = Model::tiny();
        let embd = m.tensors.iter_mut().find(|t| t.name == "token_embd.weight").unwrap();
        embd.data[tokens.start * N_EMBD as usize..tokens.end * N_EMBD as usize].fill(f32::NAN);
        lone_request(m, backend)
    };
    let (mut e, mut greedy) = lone_request(Model::tiny(), backend);
    greedy.max_tokens = 8;
    let first = e.generate(&greedy, |_, _| true).unwrap().tokens[0];
    let (mut e, _) = broken(first as usize..first as usize + 1);
    let mut sampled = greedy.clone();
    (sampled.sampler.temperature, sampled.sampler.top_k) = (0.8, 1);
    for req in [&greedy, &sampled] {
        let mut got = Vec::new();
        let r = e.generate(req, |t, _| {
            got.push(t);
            true
        });
        assert!(
            matches!(r, Err(ocak_engine::EngineError::Nan)) && got == [first],
            "{backend:?}: {got:?}"
        );
        // One sequence fails the call, two do not fail each other.
        let mut slots = vec![e.open_slot(req.clone()).unwrap()];
        e.step_slots(&mut slots, |_, _, _| true).unwrap();
        assert!(matches!(
            e.step_slots(&mut slots, |_, _, _| true),
            Err(ocak_engine::EngineError::Nan)
        ));
        slots = (0..2).map(|_| e.open_slot(req.clone()).unwrap()).collect();
        while !e.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
        assert!(slots.into_iter().all(|s| e.close_slot(s).tokens == [first]));
    }
    // A prompt that breaks the model is not kept for the requests after it.
    let (mut e, _) = broken(0..Model::tiny().tokens().len());
    let long = GenRequest {
        prompt: "abc".repeat(12).into(),
        ..greedy
    };
    for _ in 0..2 {
        assert!(matches!(e.generate(&long, |_, _| true), Err(ocak_engine::EngineError::Nan)));
        let mut slots = vec![e.open_slot(long.clone()).unwrap()];
        assert!(e.step_slots(&mut slots, |_, _, _| true).is_err());
        e.close_slot(slots.remove(0));
    }
    assert_eq!(e.pager_stats().hits, 0, "{backend:?}");
}

#[test]
fn nan_output_is_an_error_cpu() {
    nan_output_is_an_error(BackendKind::CpuAvx2);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn nan_output_is_an_error_vulkan() {
    nan_output_is_an_error(BackendKind::Vulkan);
}

/// With context shifting, a model that repeats itself would answer such a request forever.
#[test]
fn server_reply_ends_with_the_context() {
    let (mut e, req) = lone_request(Model::tiny(), BackendKind::CpuAvx2);
    let mut n = 0;
    let on_chunk = |_: u32, _: &str| {
        n += 1;
        n < 400
    };
    let Generated::Done(r) = e.generate_yielding(&req, on_chunk, &|| false).unwrap() else {
        panic!("moved to a slot");
    };
    assert_eq!(r.finish_reason, FinishReason::Length, "{} tokens", r.tokens.len());
}

/// The limit ends a reasoning block with the model's own tag, on the single-request path and in a slot.
#[test]
fn reasoning_limit_closes_the_block() {
    const OPEN: usize = 40;
    const CLOSE: usize = 41;
    const LIMIT: usize = 3;
    for (open, close) in [("<think>", "</think>"), ("<|channel>", "<channel|>")] {
        let mut toks = Model::tiny().tokens();
        (toks[OPEN], toks[CLOSE]) = (open.into(), close.into());
        let types = (0..toks.len()).map(|i| if i == OPEN || i == CLOSE { 4 } else { 1 }).collect();
        let m = Model::tiny()
            .set("tokenizer.ggml.tokens", Kv::Strs(toks))
            .set("tokenizer.ggml.token_type", Kv::Ints(types));
        let (mut e, req) = lone_request(m, BackendKind::CpuAvx2);
        let free = GenRequest {
            prompt: format!("{open}abc").into(),
            max_tokens: 2 * LIMIT,
            ..req
        };
        let mut want = e.generate(&free, |_, _| true).unwrap().tokens;
        want.truncate(LIMIT);
        want.push(CLOSE as u32);
        // JSON starts after the block, so it changes nothing inside.
        for json_mode in [false, true] {
            let req = GenRequest {
                json_mode,
                thinking: Some(ThinkingCfg { max_tokens: LIMIT }),
                ..free.clone()
            };
            let solo = e.generate(&req, |_, _| true).unwrap();
            let mut slots = vec![e.open_slot(req).unwrap()];
            while !e.step_slots(&mut slots, |_, _, _| true).unwrap()[0] {}
            for r in [solo, e.close_slot(slots.remove(0))] {
                assert!(
                    r.tokens.starts_with(&want),
                    "{open}, JSON {json_mode}: {:?}, not {want:?}",
                    r.tokens
                );
            }
        }
    }
}

/// Prompt lookup exists only on the single-request path.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn lone_dense_request_runs_where_it_can_draft() {
    let (mut e, req) = lone_request(Model::tiny(), BackendKind::Vulkan);
    assert!(e.slots_only_when_concurrent(&req));
    let logprobs = GenRequest {
        logprobs: Some(1),
        ..req.clone()
    };
    assert!(!e.slots_only_when_concurrent(&logprobs), "log-probabilities are not drafted");
    e.set_prompt_lookup(false);
    assert!(!e.slots_only_when_concurrent(&req), "prompt lookup is off");
}

/// An MTP head drafts neither for JSON mode nor with a reasoning limit, so such a request has no reason to leave the
/// slots. `interval` 1 is a dense model, 2 one with a recurrent layer.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn mtp_models_keep_undrafted_requests_in_slots() {
    for interval in [1, 2] {
        let opts = EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 128,
            kv_pages: 16,
        };
        let p = std::env::temp_dir().join(format!("ocak-mtp-{interval}-{}.gguf", std::process::id()));
        std::fs::write(&p, Model::tiny_mtp(interval).bytes()).unwrap();
        let mut e = NativeEngine::load(&p, opts).unwrap();
        std::fs::remove_file(&p).ok();
        assert!(e.has_mtp());
        let plain = GenRequest {
            prompt: "abc".into(),
            max_tokens: 9,
            parse_special: true,
            sampler: Default::default(),
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
        };
        let json = GenRequest {
            json_mode: true,
            ..plain.clone()
        };
        let limit = GenRequest {
            thinking: Some(ocak_engine::ThinkingCfg { max_tokens: 9 }),
            ..plain.clone()
        };
        for (what, req, drafted) in [("plain", plain, true), ("JSON", json, false), ("limit", limit, false)] {
            let slot = e.open_slot(req.clone()).unwrap();
            assert_eq!(
                e.can_resume_solo(&slot, &req),
                drafted,
                "{what}, interval {interval}: back from a slot"
            );
            e.close_slot(slot);
            let hybrid = interval > 1;
            assert_eq!(
                e.slots_only_when_concurrent(&req),
                drafted || hybrid,
                "{what}, interval {interval}: start"
            );
        }
    }
}

/// Drafts save time only: with a JSON grammar or a reasoning limit the reply is the one without them.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn drafts_keep_the_grammar_and_the_reasoning_limit() {
    let mut toks = Model::tiny().tokens();
    let json = ["{", "}", "\"", ":", ",", "[", "]", "1", "2", " ", "true", "\\"];
    toks.splice(30..42, json.map(String::from));
    toks.splice(62..64, ["<think>", "</think>"].map(String::from));
    let mut m = Model::tiny().set("tokenizer.ggml.tokens", Kv::Strs(toks));
    if let Kv::Ints(t) = &mut m.kv.iter_mut().find(|(k, _)| k == "tokenizer.ggml.token_type").unwrap().1 {
        t[62..].fill(4);
    }
    let load = |m: &Model| {
        let p = std::env::temp_dir().join(format!("ocak-drafts-{}.gguf", std::process::id()));
        std::fs::write(&p, m.bytes()).unwrap();
        let opts = EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 256,
            kv_pages: 64,
        };
        let e = NativeEngine::load(&p, opts).unwrap();
        std::fs::remove_file(&p).ok();
        e
    };
    let mut e = load(&m);
    // The same model, but it drafts for itself as Nemotron-Labs-Diffusion does.
    let own = m.set("tokenizer.ggml.mask_token_id", Kv::U32(0));
    let mut own = load(&own.set("nemotron_labs.diffusion.block_length", Kv::U32(8)));
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"a": {"type": "array", "items": {"type": "integer"}, "minItems": 20, "maxItems": 40}},
        "required": ["a"],
        "additionalProperties": false
    });
    let schema = std::sync::Arc::new(schema);
    for (what, json_mode, json_schema, limit) in [
        ("JSON", true, None, None),
        ("schema", true, Some(schema.clone()), None),
        ("reasoning limit", false, None, Some(9)),
        ("JSON after limited reasoning", true, Some(schema), Some(9)),
    ] {
        let (mut drafted, mut accepted, mut own_drafted, mut cut) = (0, 0, 0, 0);
        for (seed, temperature) in (1..9).flat_map(|s| [(s, 0.0), (s, 0.9)]) {
            let req = GenRequest {
                prompt: format!(
                    "{}{}",
                    "1,1,2,1,2,".repeat(seed as usize),
                    if limit.is_some() { "<think>" } else { "" }
                )
                .into(),
                max_tokens: 80,
                parse_special: true,
                sampler: ocak_engine::SamplerParams {
                    temperature,
                    seed,
                    top_k: 6,
                    ..Default::default()
                },
                stop: Vec::new(),
                json_mode,
                json_schema: json_schema.clone(),
                logprobs: None,
                thinking: limit.map(|max_tokens| ocak_engine::ThinkingCfg { max_tokens }),
                images: Vec::new(),
            };
            let reply = |e: &mut NativeEngine, lookup| {
                e.clear_kv();
                e.set_prompt_lookup(lookup);
                e.generate(&req, |_, _| true).unwrap()
            };
            let (plain, r, o) = (reply(&mut e, false), reply(&mut e, true), reply(&mut own, false));
            assert_eq!(r.tokens, plain.tokens, "{what}, seed {seed}, temperature {temperature}");
            assert_eq!(o.tokens, plain.tokens, "own drafts: {what}, seed {seed}, temperature {temperature}");
            own_drafted += o.timings.mtp_drafted;
            drafted += r.timings.mtp_drafted;
            accepted += r.timings.mtp_accepted;
            cut += usize::from(limit.is_some_and(|n| r.tokens.get(n) == Some(&63)));
        }
        // Prompt lookup always tries a match of 32 tokens. Whether it tries a shorter one depends on how long the steps
        // take, and JSON without a schema does not repeat itself that long here.
        assert!(accepted > 0 || what == "JSON", "{what}: {accepted} of {drafted} drafts kept");
        assert!(own_drafted > 0, "{what}: no drafts of its own");
        assert!(limit.is_none() || cut > 0, "{what}: no reply reached it");
        eprintln!("{what}: {accepted} of {drafted} drafts kept, {own_drafted} own drafts, reasoning cut {cut} times");
    }
}

/// Tensors of other sizes than the metadata says must not make the GPU read past a buffer. A matrix brings its own row
/// count, so a short one only gives a wrong answer; what cannot fit is refused before it is submitted.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn wrong_tensor_sizes_do_not_lose_the_gpu() {
    for (what, m) in tuned() {
        let r = run(&m.bytes(), "abc", BackendKind::Vulkan);
        assert!(r.is_ok(), "{what}: {r:?}");
    }
    for (name, ne, refused) in [
        ("blk.0.attn_q.weight", vec![N_EMBD, 8], false),
        ("blk.1.attn_k.weight", vec![N_EMBD, 1], false),
        ("blk.1.ffn_down.weight", vec![64, 4], false),
        ("blk.0.ffn_up.weight", vec![N_EMBD, 3], false),
        ("blk.0.attn_q.weight", vec![N_EMBD, 100_000], true),
        ("blk.0.attn_q.weight", vec![100_000, N_EMBD], true),
        ("blk.0.attn_norm.weight", vec![4], true),
        ("output_norm.weight", vec![1], true),
    ] {
        let r = run(&Model::tiny().shape(name, &ne).bytes(), "abc", BackendKind::Vulkan);
        eprintln!("{name} {ne:?}: {r:?}");
        assert!(r.is_err() || !refused, "{name} {ne:?} was not refused");
        assert!(!format!("{r:?}").contains("LOST"), "{name}: {r:?}");
    }
    // The GPU still works.
    let r = run(&Model::tiny().bytes(), "abc", BackendKind::Vulkan);
    assert!(r.is_ok(), "{r:?}");
}

fn corrupt(rng: &mut Rng) -> Vec<u8> {
    let mut m = Model::tiny();
    const EDGE: [u64; 14] = [
        0,
        1,
        2,
        3,
        5,
        31,
        33,
        255,
        4096,
        65_537,
        1 << 24,
        i32::MAX as u64,
        u32::MAX as u64,
        u64::MAX,
    ];
    for _ in 0..1 + rng.below(3) {
        match rng.below(6) {
            0 | 1 => {
                let i = rng.below(m.kv.len());
                let e = EDGE[rng.below(EDGE.len())];
                m.kv[i].1 = match rng.below(8) {
                    0 => Kv::U64(e),
                    1 => Kv::F32([0.0, -1.0, 1e30, f32::NAN, f32::INFINITY][rng.below(5)]),
                    2 => Kv::Str(["", "gpt2", "qwen35", "gemma3", "lfm2", "x"][rng.below(6)].into()),
                    3 => Kv::Strs(vec!["a".into(); rng.below(80)]),
                    4 => Kv::Ints((0..rng.below(80)).map(|_| rng.next() as i32).collect()),
                    _ => Kv::U32(e as u32),
                };
            }
            2 => {
                const SUFFIX: [&str; 14] = [
                    "nextn_predict_layers",
                    "attention.key_length",
                    "attention.scale",
                    "attention.sliding_window",
                    "rope.scaling.type",
                    "rope.scaling.factor",
                    "rope.scaling.original_context_length",
                    "expert_count",
                    "expert_used_count",
                    "attn_logit_softcapping",
                    "final_logit_softcapping",
                    "full_attention_interval",
                    "ssm.state_size",
                    "shortconv.l_cache",
                ];
                let k = format!("llama.{}", SUFFIX[rng.below(SUFFIX.len())]);
                let e = EDGE[rng.below(EDGE.len())];
                let v = match rng.below(3) {
                    0 => Kv::F32(e as f32),
                    1 => Kv::Str("yarn".into()),
                    _ => Kv::U32(e as u32),
                };
                m = m.set(&k, v);
            }
            3 => {
                let i = rng.below(m.tensors.len());
                let t = &mut m.tensors[i];
                let d = rng.below(t.ne.len());
                t.ne[d] = [1, 2, 7, 16, 33, 64, 100][rng.below(7)];
                t.data.resize(t.ne.iter().product::<u64>() as usize, 0.1);
            }
            4 => {
                let i = rng.below(m.tensors.len());
                match rng.below(3) {
                    0 => drop(m.tensors.remove(i)),
                    1 => m.tensors[i].data.fill([f32::NAN, f32::INFINITY, 1e38][rng.below(3)]),
                    _ => {
                        let j = rng.below(m.tensors.len());
                        let n = m.tensors[j].name.clone();
                        m.tensors[i].name = n;
                    }
                }
            }
            _ => {
                let i = rng.below(m.kv.len());
                m.kv.remove(i);
            }
        }
        if m.kv.is_empty() || m.tensors.is_empty() {
            break;
        }
    }
    if rng.below(2) == 0 {
        const ARCHS: [&str; 27] = [
            "qwen2",
            "qwen3",
            "gemma2",
            "gemma3",
            "gemma4",
            "diffusion-gemma",
            "phi3",
            "mistral3",
            "dream",
            "olmo2",
            "lfm2",
            "lfm2moe",
            "lfm3",
            "spark2_5",
            "nanbeige",
            "qwen35",
            "qwen3moe",
            "minicpm5_moe",
            "deepseek2",
            "nemotron_h_moe",
            "dory2",
            "zaya1",
            "flint",
            "aion",
            "sensenova_loop",
            "gigachat4",
            "raon1",
        ];
        m = m.arch(ARCHS[rng.below(ARCHS.len())]);
    }
    let mut b = m.bytes();
    // A quarter of the files also get raw damage in the header.
    if rng.below(4) == 0 {
        for _ in 0..1 + rng.below(4) {
            let i = rng.below(b.len().min(3000));
            b[i] = [0, 0xFF, 0x7F, 0x80, rng.next() as u8][rng.below(5)];
        }
    }
    if rng.below(12) == 0 {
        b.truncate(rng.below(b.len()));
    }
    b
}

fn fuzz(seed: u64, iters: u64, verbose: bool) {
    let mut stats = std::collections::BTreeMap::<String, usize>::new();
    for i in seed..seed + iters {
        if verbose {
            eprintln!("seed {i}");
        }
        let mut rng = Rng((i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let b = corrupt(&mut rng);
        let t = std::time::Instant::now();
        let r = run(&b, "abc def", BackendKind::CpuAvx2);
        assert!(t.elapsed().as_secs() < 20, "seed {i} took {:?}: {r:?}", t.elapsed());
        let k = match r {
            Ok(_) => "ran".to_string(),
            Err(e) => e.chars().take(110).map(|c| if c.is_ascii_digit() { '#' } else { c }).collect(),
        };
        *stats.entry(k).or_default() += 1;
    }
    if verbose {
        for (k, n) in stats {
            eprintln!("{n:6}  {k}");
        }
    }
}

#[test]
fn broken_models_fail_cleanly() {
    fuzz(0, 150, false);
}

#[test]
#[ignore = "long: OCAK_FUZZ_SEED, OCAK_FUZZ_ITERS"]
fn fuzz_broken_models() {
    let v = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    fuzz(v("OCAK_FUZZ_SEED", 1000), v("OCAK_FUZZ_ITERS", 5000), true);
}
