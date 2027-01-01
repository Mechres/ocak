//! Model files that are odd must load; files that are broken must fail with an error (or a contained panic), never take
//! the process down. A tiny llama model is built in memory, varied and corrupted.
//!
//! `cargo test --release -p ocak-engine --test hostile_models -- --ignored` corrupts it `OCAK_FUZZ_ITERS` times from
//! `OCAK_FUZZ_SEED` on; the seed is printed before each file, so the last one names a crash.
use ocak_engine::engine::{
    BackendKind, EmbedInput, EngineOptions, FinishReason, GenRequest, GenResult, Generated, NativeEngine, ThinkingCfg,
};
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
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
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
        forced_call: None,
        logprobs: Some(2),
        thinking: None,
        images: Vec::new(),
        hiddens: None,
        call_tokens: None,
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

/// A reply held to a tool call starts with one of the openings, after the reasoning that the prompt or the model opens.
#[test]
fn a_forced_call_comes_after_the_reasoning() {
    const NAMES: [&str; 6] = ["<|call|>", "<|args|>", "<|head|>", "</think>", "<think>", "<|say|>"];
    let model = |ids: &[(usize, &str)]| {
        let mut toks = Model::tiny().tokens();
        let mut types = vec![1; toks.len()];
        for &(id, name) in ids {
            (toks[id], types[id]) = (name.into(), 4);
        }
        let m = Model::tiny()
            .set("tokenizer.ggml.tokens", Kv::Strs(toks))
            .set("tokenizer.ggml.token_type", Kv::Ints(types));
        lone_request(m, BackendKind::CpuAvx2)
    };
    let both = |e: &mut NativeEngine, req: &GenRequest| {
        let solo = e.generate(req, |_, _| true).unwrap().tokens;
        let mut slots = vec![e.open_slot(req.clone()).unwrap()];
        while !e.step_slots(&mut slots, |_, _, _| true).unwrap()[0] {}
        assert_eq!(solo, e.close_slot(slots.remove(0)).tokens);
        solo
    };
    let (mut e, req) = model(&[]);
    let req = GenRequest { max_tokens: 16, ..req };
    let free = both(&mut e, &req);
    // The model's own first and third token open and close its reasoning.
    let (open, close) = (free[0] as usize, free[2] as usize);
    let spare: Vec<usize> = (40..60).filter(|i| ![open, close].contains(i)).collect();
    let call = |reasoning| {
        let calls = ["get", "gettime"].map(|n| format!("<|call|>{n}<|args|>")).to_vec();
        Some(std::sync::Arc::new(ocak_tok::ForcedCall { calls, reasoning }))
    };
    let fits = |e: &NativeEngine, reply: &[u32], before: &str| {
        let text: String = reply.iter().map(|&t| e.tokenizer.token_text(t).unwrap()).collect();
        let ok = ["get", "gettime"]
            .iter()
            .any(|n| text.starts_with(&format!("{before}<|call|>{n}<|args|>")));
        assert!(ok, "{text}");
    };
    let tags: Vec<(usize, &str)> = spare.iter().copied().zip(NAMES).collect();

    // No reasoning.
    let (mut e, _) = model(&tags);
    let forced = GenRequest {
        forced_call: call(None),
        ..req.clone()
    };
    let r = both(&mut e, &forced);
    fits(&e, &r, "");
    // The prompt opens it, and the limit ends it.
    let limited = GenRequest {
        prompt: "<think>abc".into(),
        thinking: Some(ocak_engine::ThinkingCfg { max_tokens: 3 }),
        ..forced.clone()
    };
    let r = both(&mut e, &limited);
    let end = r.iter().position(|&t| e.tokenizer.token_text(t) == Some("</think>")).unwrap();
    let begin = r.iter().position(|&t| e.tokenizer.token_text(t) == Some("<|call|>")).unwrap();
    assert!(end < begin);
    fits(&e, &r[begin..], "");

    // The model opens it: as a block, and as a message.
    for reasoning in [None, Some(["<think>", "</think>", "<|head|>"])] {
        let ids = [&tags[..3], &[(open, "<think>"), (close, "</think>")]].concat();
        let (mut e, _) = model(&ids);
        let req = GenRequest {
            forced_call: call(reasoning),
            ..req.clone()
        };
        let r = both(&mut e, &req);
        assert_eq!(r[..3], free[..3]);
        fits(&e, &r[3..], reasoning.map_or("", |r| r[2]));
    }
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
        forced_call: None,
        logprobs: None,
        thinking: None,
        images: Vec::new(),
        hiddens: None,
        call_tokens: None,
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

#[test]
#[ignore = "needs a HIP GPU"]
fn nan_output_is_an_error_hip() {
    nan_output_is_an_error(BackendKind::Hip);
}

/// With context shifting, a model that repeats itself would answer such a request forever.
#[test]
fn server_reply_ends_with_the_context() {
    let (mut e, req) = lone_request(Model::tiny(), BackendKind::CpuAvx2);
    let mut n = 0;
    let on_chunk = |_: u32, _: &str, _: &[ocak_engine::TokenLogprob]| {
        n += 1;
        n < 400
    };
    let Generated::Done(r) = e.generate_yielding(&req, on_chunk, &|| false).unwrap() else {
        panic!("moved to a slot");
    };
    assert_eq!(r.finish_reason, FinishReason::Length, "{} tokens", r.tokens.len());
}

/// Log-probabilities reach a streaming client with their tokens, not after the last one.
#[test]
fn log_probabilities_come_with_the_tokens() {
    let (mut e, req) = lone_request(Model::tiny(), BackendKind::CpuAvx2);
    let req = GenRequest {
        max_tokens: 20,
        logprobs: Some(1),
        ..req
    };
    let mut tokens = Vec::new();
    let on_chunk = |t: u32, _: &str, lps: &[ocak_engine::TokenLogprob]| {
        tokens.push(t);
        assert_eq!(lps.iter().map(|l| l.token).collect::<Vec<_>>(), tokens);
        true
    };
    assert!(matches!(
        e.generate_yielding(&req, on_chunk, &|| false).unwrap(),
        Generated::Done(_)
    ));
    assert_eq!(tokens.len(), 20);
}

/// The limit ends a reasoning block with the model's own tag, on the single-request path and in a slot.
#[test]
fn reasoning_limit_closes_the_block() {
    const FIRST: usize = 40;
    const LIMIT: usize = 3;
    let tags: [(&[&str], &[&str]); 4] = [
        (&["<think>"], &["</think>"]),
        (&["<|channel>"], &["<channel|>"]),
        (&["[THINK]"], &["[/THINK]"]),
        (
            &["<|channel|>", "analysis", "<|message|>"],
            &["<|end|>", "<|start|>", "assistant", "<|channel|>", "final", "<|message|>"],
        ),
    ];
    for (open, close) in tags {
        let mut toks = Model::tiny().tokens();
        let mut types = vec![1; toks.len()];
        let mut names: Vec<&str> = Vec::new();
        for &t in open.iter().chain(close) {
            if !names.contains(&t) {
                (toks[FIRST + names.len()], types[FIRST + names.len()]) = (t.into(), 4);
                names.push(t);
            }
        }
        // With this one `<|end|>` ends a gpt-oss message, not the reply.
        toks[FIRST + names.len()] = "<|return|>".into();
        let close_ids = close.iter().map(|t| (FIRST + names.iter().position(|n| n == t).unwrap()) as u32);
        let open = open.concat();
        let m = Model::tiny()
            .set("tokenizer.ggml.tokens", Kv::Strs(toks))
            .set("tokenizer.ggml.token_type", Kv::Ints(types));
        let (mut e, req) = lone_request(m, BackendKind::CpuAvx2);
        let free = GenRequest {
            prompt: format!("{open}abc").into(),
            max_tokens: LIMIT + close.len() + 2,
            ..req
        };
        // `<think>` and `[THINK]` blocks end with a line break inside the limit.
        let tagged = open == "<think>" || open == "[THINK]";
        let line = if tagged {
            e.tokenizer.encode("\n", false, false)
        } else {
            Vec::new()
        };
        let mut want = e.generate(&free, |_, _| true).unwrap().tokens;
        want.truncate(LIMIT - line.len());
        want.extend(line);
        want.extend(close_ids);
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
    assert!(e.slots_only_when_concurrent(&logprobs), "log-probabilities are drafted too");
    e.set_prompt_lookup(false);
    assert!(!e.slots_only_when_concurrent(&req), "prompt lookup is off");
}

/// An MTP head also drafts for JSON mode, with a reasoning limit and with log-probabilities. `interval` 1 is a dense
/// model, 2 one with a recurrent layer.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn mtp_models_leave_the_slots_to_draft() {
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
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
        };
        let json = GenRequest {
            json_mode: true,
            ..plain.clone()
        };
        let limit = GenRequest {
            thinking: Some(ocak_engine::ThinkingCfg { max_tokens: 9 }),
            ..plain.clone()
        };
        let logprobs = GenRequest {
            logprobs: Some(1),
            ..plain.clone()
        };
        for (what, req) in [("plain", plain), ("JSON", json), ("limit", limit), ("log-probabilities", logprobs)] {
            let slot = e.open_slot(req.clone()).unwrap();
            assert!(e.can_resume_solo(&slot, &req), "{what}, interval {interval}: back from a slot");
            e.close_slot(slot);
            assert!(e.slots_only_when_concurrent(&req), "{what}, interval {interval}: start");
        }
    }
}

/// The same tokens with the same log-probabilities, up to the rounding of a batched pass.
fn same_logprobs(a: &GenResult, b: &GenResult, what: &str) {
    assert_eq!(a.tokens, b.tokens, "{what}");
    assert_eq!(a.logprobs.len(), b.logprobs.len(), "{what}");
    assert!(
        a.logprobs.len() >= a.tokens.len(),
        "{what}: {} for {} tokens",
        a.logprobs.len(),
        a.tokens.len()
    );
    for (i, (x, y)) in a.logprobs.iter().zip(&b.logprobs).enumerate() {
        assert_eq!(x.token, y.token, "{what}, token {i}");
        assert!(
            (x.logprob - y.logprob).abs() < 0.01,
            "{what}, token {i}: {} and {}",
            x.logprob,
            y.logprob
        );
        for (p, q) in x.top.iter().zip(&y.top) {
            assert!((p.2 - q.2).abs() < 0.01, "{what}, token {i}: {:?} and {:?}", x.top, y.top);
        }
    }
}

/// `m` of `Model::tiny_mtp` without its head.
fn without_head(m: Model) -> Model {
    m.set("qwen35.nextn_predict_layers", Kv::U32(0))
        .set("qwen35.block_count", Kv::U32(2))
}

/// Drafts save time only: with a JSON grammar, a reasoning limit or log-probabilities the reply is the one without them.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn drafts_keep_the_grammar_and_the_reasoning_limit() {
    let with_json = |m: Model| {
        let mut toks = m.tokens();
        let json = ["{", "}", "\"", ":", ",", "[", "]", "1", "2", " ", "true", "\\"];
        toks.splice(30..42, json.map(String::from));
        toks.splice(62..64, ["<think>", "</think>"].map(String::from));
        let mut m = m.set("tokenizer.ggml.tokens", Kv::Strs(toks));
        if let Kv::Ints(t) = &mut m.kv.iter_mut().find(|(k, _)| k == "tokenizer.ggml.token_type").unwrap().1 {
            t[62..].fill(4);
        }
        m
    };
    let m = with_json(Model::tiny());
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
    // With an MTP head: a dense model and one with a recurrent layer.
    let mut heads = [1, 2].map(|interval| {
        let m = || with_json(Model::tiny_mtp(interval));
        (load(&m()), load(&without_head(m())))
    });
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
        let (mut mtp_drafted, mut mtp_accepted, mut lp_accepted) = (0, 0, 0);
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
                forced_call: None,
                logprobs: None,
                thinking: limit.map(|max_tokens| ocak_engine::ThinkingCfg { max_tokens }),
                images: Vec::new(),
                hiddens: None,
                call_tokens: None,
            };
            let reply = |e: &mut NativeEngine, lookup| {
                e.clear_kv();
                e.set_prompt_lookup(lookup);
                e.generate(&req, |_, _| true).unwrap()
            };
            let (plain, r, o) = (reply(&mut e, false), reply(&mut e, true), reply(&mut own, false));
            assert_eq!(r.tokens, plain.tokens, "{what}, seed {seed}, temperature {temperature}");
            assert_eq!(o.tokens, plain.tokens, "own drafts: {what}, seed {seed}, temperature {temperature}");
            let with_lp = GenRequest {
                logprobs: Some(2),
                ..req.clone()
            };
            let reply_lp = |e: &mut NativeEngine, lookup| {
                e.clear_kv();
                e.set_prompt_lookup(lookup);
                e.generate(&with_lp, |_, _| true).unwrap()
            };
            let at = format!("{what}, seed {seed}, temperature {temperature}");
            let plain_lp = reply_lp(&mut e, false);
            assert_eq!(plain_lp.timings.mtp_drafted, 0);
            same_logprobs(&reply_lp(&mut e, true), &plain_lp, &format!("lookup: {at}"));
            let o_lp = reply_lp(&mut own, false);
            same_logprobs(&o_lp, &plain_lp, &format!("own drafts: {at}"));
            lp_accepted += o_lp.timings.mtp_accepted;
            for (h, headless) in &mut heads {
                let plain = reply_lp(headless, false);
                assert_eq!(plain.timings.mtp_drafted, 0);
                let r = reply(h, false);
                assert_eq!(r.tokens, plain.tokens, "MTP head: {at}");
                mtp_drafted += r.timings.mtp_drafted;
                mtp_accepted += r.timings.mtp_accepted;
                let r = reply_lp(h, false);
                same_logprobs(&r, &plain, &format!("MTP head: {at}"));
                lp_accepted += r.timings.mtp_accepted;
            }
            own_drafted += o.timings.mtp_drafted;
            drafted += r.timings.mtp_drafted;
            accepted += r.timings.mtp_accepted;
            cut += usize::from(limit.is_some_and(|n| r.tokens.get(n) == Some(&63)));
        }
        // Prompt lookup always tries a match of 32 tokens. Whether it tries a shorter one depends on how long the steps
        // take, and JSON without a schema does not repeat itself that long here.
        assert!(accepted > 0 || what == "JSON", "{what}: {accepted} of {drafted} drafts kept");
        assert!(own_drafted > 0, "{what}: no drafts of its own");
        assert!(
            mtp_accepted > 0,
            "{what}: {mtp_accepted} of {mtp_drafted} drafts of the MTP heads kept"
        );
        assert!(lp_accepted > 0, "{what}: no drafts kept with log-probabilities");
        assert!(limit.is_none() || cut > 0, "{what}: no reply reached it");
        eprintln!("{what}: {accepted} of {drafted} drafts kept, {own_drafted} own drafts, {mtp_accepted} of {mtp_drafted} MTP drafts kept, reasoning cut {cut} times");
    }
}

/// Pictures on Qwen3.5: the image rows go through the recurrent and the attention layers in one batch, with a position per
/// row and column. Same answer as on the CPU, which takes them one by one, and as without drafts.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn qwen35_reads_images() {
    for interval in [1, 2] {
        let mut toks = Model::tiny().tokens();
        toks[62] = "<|image_pad|>".into();
        let mut m = Model::tiny_mtp(interval)
            .set("tokenizer.ggml.tokens", Kv::Strs(toks))
            .set("qwen35.rope.dimension_sections", Kv::Ints(vec![2, 1, 1, 0]));
        if let Kv::Ints(t) = &mut m.kv.iter_mut().find(|(k, _)| k == "tokenizer.ggml.token_type").unwrap().1 {
            t[62] = 4;
        }
        let load = |m: &Model, backend| {
            let p = std::env::temp_dir().join(format!("ocak-vl-{interval}-{}.gguf", std::process::id()));
            std::fs::write(&p, m.bytes()).unwrap();
            let opts = EngineOptions {
                backend,
                max_ctx: 128,
                kv_pages: 16,
            };
            let e = NativeEngine::load(&p, opts).unwrap();
            std::fs::remove_file(&p).ok();
            e
        };
        let (mut gpu, mut cpu) = (load(&m, BackendKind::Vulkan), load(&m, BackendKind::CpuAvx2));
        let mut headless = load(&without_head(m), BackendKind::Vulkan);
        headless.set_prompt_lookup(false);
        let picture = |seed| {
            let mut rng = Rng(seed);
            let rows = (0..12)
                .map(|_| (0..N_EMBD).map(|_| (rng.below(2001) as f32 - 1000.0) / 1000.0).collect())
                .collect();
            std::sync::Arc::new(ocak_engine::vision::VisionEmbeds::new((3, 4), rows, Vec::new()))
        };
        let ask = |e: &mut NativeEngine, seed, logprobs| {
            let req = GenRequest {
                prompt: format!("ab<|image_pad|>{}", "1,2,".repeat(seed as usize)).into(),
                max_tokens: 24,
                parse_special: true,
                sampler: ocak_engine::SamplerParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                stop: Vec::new(),
                json_mode: false,
                json_schema: None,
                forced_call: None,
                logprobs,
                thinking: None,
                images: vec![picture(seed)],
                hiddens: None,
                call_tokens: None,
            };
            e.generate(&req, |_, _| true).unwrap()
        };
        let (mut drafted, mut first) = (0, Vec::new());
        for seed in 1..6 {
            let (plain, r, c) = (
                ask(&mut headless, seed, Some(1)),
                ask(&mut gpu, seed, None),
                ask(&mut cpu, seed, Some(1)),
            );
            assert_eq!(plain.timings.mtp_drafted, 0);
            same_logprobs(
                &ask(&mut gpu, seed, Some(1)),
                &plain,
                &format!("interval {interval}, picture {seed}"),
            );
            assert_eq!(
                r.tokens, plain.tokens,
                "interval {interval}, picture {seed}: drafts change the reply"
            );
            let (g, c) = (plain.logprobs[0].logprob, c.logprobs[0].logprob);
            assert!(
                (g - c).abs() < 0.02,
                "interval {interval}, picture {seed}: {g} on the GPU, {c} on the CPU"
            );
            drafted += r.timings.mtp_drafted;
            first.push(g.to_bits());
        }
        first.dedup();
        assert!(first.len() > 1, "interval {interval}: every picture looks the same");
        assert!(drafted > 0, "interval {interval}: no drafts");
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
        const ARCHS: [&str; 36] = [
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
            "smollm3",
            "mellum",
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
            "granite",
            "granitemoe",
            "granitehybrid",
            "hunyuan-dense",
            "hy_v3",
            "bailingmoe3",
            "qwen2vl",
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
fn models_without_layers_are_refused() {
    let run_with = |blocks, nextn| {
        let m = Model::tiny().set("llama.block_count", Kv::U32(blocks));
        let m = m.set("llama.nextn_predict_layers", Kv::U32(nextn));
        run(&m.bytes(), "abc", BackendKind::CpuAvx2)
    };
    assert!(run_with(2, 1).is_ok());
    for (blocks, nextn) in [(0, 0), (2, 2), (2, 3)] {
        let r = run_with(blocks, nextn);
        assert!(
            r.as_ref().is_err_and(|e| e.starts_with("load: ") && e.contains("block_count")),
            "{blocks} {nextn}: {r:?}"
        );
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

/// A tiny text encoder: BERT or Nomic's variant, and a reranker with `head`.
fn tiny_encoder(rotary: bool, unigram: bool, head: bool) -> Model {
    let arch = if rotary { "nomic-bert" } else { "bert" };
    let mut m = Model::tiny()
        .arch(arch)
        .set("tokenizer.ggml.model", Kv::Str(if unigram { "t5" } else { "bert" }.into()))
        .set("tokenizer.ggml.unknown_token_id", Kv::U32(0))
        .set("tokenizer.ggml.seperator_token_id", Kv::U32(2))
        .set("tokenizer.ggml.add_eos_token", Kv::Bool(true))
        .set(
            "tokenizer.ggml.precompiled_charsmap",
            Kv::Ints((0..90).map(|i| i % 7 * 9).collect()),
        )
        .without(&format!("{arch}.attention.head_count_kv"));
    m.tensors.clear();
    let mut rng = Rng(11);
    let mut t = |name: String, ne: &[u64]| {
        let n: u64 = ne.iter().product();
        m.tensors.push(Tensor {
            name,
            ne: ne.to_vec(),
            data: (0..n).map(|_| (rng.below(2001) as f32 - 1000.0) / 5000.0).collect(),
        });
    };
    t("token_embd.weight".into(), &[N_EMBD, N_VOCAB]);
    t("token_types.weight".into(), &[N_EMBD, 2]);
    let norm = |t: &mut dyn FnMut(String, &[u64]), name: String| {
        t(format!("{name}.weight"), &[N_EMBD]);
        t(format!("{name}.bias"), &[N_EMBD]);
    };
    norm(&mut t, "token_embd_norm".into());
    if !rotary {
        t("position_embd.weight".into(), &[N_EMBD, 256]);
    }
    for i in 0..2 {
        norm(&mut t, format!("blk.{i}.attn_output_norm"));
        norm(&mut t, format!("blk.{i}.layer_output_norm"));
        let qkv: &[(&str, [u64; 2])] = if rotary {
            &[("attn_qkv", [N_EMBD, 96]), ("ffn_gate", [N_EMBD, 64])]
        } else {
            &[
                ("attn_q", [N_EMBD, N_EMBD]),
                ("attn_k", [N_EMBD, N_EMBD]),
                ("attn_v", [N_EMBD, N_EMBD]),
            ]
        };
        for (n, ne) in [
            ("attn_output", [N_EMBD, N_EMBD]),
            ("ffn_up", [N_EMBD, 64]),
            ("ffn_down", [64, N_EMBD]),
        ]
        .iter()
        .chain(qkv)
        {
            t(format!("blk.{i}.{n}.weight"), ne);
        }
    }
    if head {
        t("cls.weight".into(), &[N_EMBD, N_EMBD]);
        t("cls.output.weight".into(), &[N_EMBD, 1]);
    }
    m
}

/// A tiny EmbeddingGemma, or the second one: per-layer inputs, and other sizes for the layers without a window.
fn tiny_gemma_encoder(second: bool) -> Model {
    let arch = if second { "gemma-embedding2" } else { "gemma-embedding" };
    let mut m = Model::tiny()
        .arch(arch)
        .set("tokenizer.ggml.add_eos_token", Kv::Bool(true))
        .set(&format!("{arch}.attention.sliding_window"), Kv::U32(8))
        .set(&format!("{arch}.attention.key_length"), Kv::U32(16))
        .set(&format!("{arch}.attention.head_count"), Kv::U32(4))
        .set(&format!("{arch}.attention.head_count_kv"), Kv::Ints(vec![2, 1]))
        .set(&format!("{arch}.feed_forward_length"), Kv::U32(64))
        .set(&format!("{arch}.block_count"), Kv::U32(2));
    if second {
        m = m
            .set(&format!("{arch}.attention.key_length_swa"), Kv::U32(8))
            .set(&format!("{arch}.attention.sliding_window_pattern"), Kv::Ints(vec![1, 0]))
            .set(&format!("{arch}.embedding_length_per_layer_input"), Kv::U32(24));
    }
    m.tensors.clear();
    let mut rng = Rng(12);
    let mut t = |name: String, ne: &[u64]| {
        let n: u64 = ne.iter().product();
        m.tensors.push(Tensor {
            name: format!("{name}.weight"),
            ne: ne.to_vec(),
            data: (0..n).map(|_| (rng.below(2001) as f32 - 1000.0) / 5000.0).collect(),
        });
    };
    t("token_embd".into(), &[N_EMBD, N_VOCAB]);
    t("output_norm".into(), &[N_EMBD]);
    if second {
        t("output".into(), &[N_EMBD, 40]);
        t("per_layer_model_proj".into(), &[N_EMBD, 48]);
        t("per_layer_proj_norm".into(), &[24]);
    } else {
        t("dense_2".into(), &[N_EMBD, 96]);
        t("dense_3".into(), &[96, 40]);
    }
    for i in 0..2 {
        let hd = if second && i == 0 { 8 } else { 16 };
        let kv = if i == 0 { 2 } else { 1 };
        for (n, ne) in [
            ("attn_q", [N_EMBD, 4 * hd]),
            ("attn_k", [N_EMBD, kv * hd]),
            ("attn_v", [N_EMBD, kv * hd]),
            ("attn_output", [4 * hd, N_EMBD]),
            ("ffn_up", [N_EMBD, 64]),
            ("ffn_gate", [N_EMBD, 64]),
            ("ffn_down", [64, N_EMBD]),
        ] {
            t(format!("blk.{i}.{n}"), &ne);
        }
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            t(format!("blk.{i}.{n}"), &[N_EMBD]);
        }
        t(format!("blk.{i}.attn_q_norm"), &[hd]);
        t(format!("blk.{i}.attn_k_norm"), &[hd]);
        if second {
            t(format!("blk.{i}.inp_gate"), &[N_EMBD, 24]);
            t(format!("blk.{i}.proj"), &[24, N_EMBD]);
            t(format!("blk.{i}.post_norm"), &[N_EMBD]);
            t(format!("blk.{i}.layer_output_scale"), &[1]);
        }
    }
    m
}

/// The numbers a text encoder gives for a few texts.
fn encode(bytes: &[u8]) -> Result<Vec<f32>, String> {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("ocak-hostile-enc-{}-{id}.gguf", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| {
        let e = ocak_engine::text_encoder::TextEncoder::load(&p).map_err(|e| e.to_string())?;
        let texts = ["tok40 abc zebra".to_string(), "x".into(), "long text ".repeat(100)];
        if e.is_reranker() {
            let s = e.score("which one?", &texts).map_err(|e| e.to_string())?;
            return Ok(s.into_iter().map(|s| s.0).collect());
        }
        let v = e.embed(&texts.map(EmbedInput::Text)).map_err(|e| e.to_string())?;
        Ok(v.into_iter().flat_map(|v| v.0).collect())
    }));
    std::fs::remove_file(&p).ok();
    r.unwrap_or_else(|_| Err("panic".into()))
}

#[test]
fn text_encoders_run() {
    for (rotary, unigram, head) in [(false, false, false), (false, true, true), (true, false, false)] {
        let m = tiny_encoder(rotary, unigram, head);
        let v = encode(&m.bytes()).unwrap();
        assert_eq!(v.len(), if head { 3 } else { 3 * N_EMBD as usize });
        assert!(v.iter().all(|v| v.is_finite()) && v.iter().any(|v| *v != 0.0));
    }
    for second in [false, true] {
        let v = encode(&tiny_gemma_encoder(second).bytes()).unwrap();
        assert_eq!(v.len(), 3 * 40);
        assert!(v.iter().all(|v| v.is_finite()) && v.iter().any(|v| *v != 0.0));
    }
}

/// The embedding of token ids is that of the text they came from, and too many of them are cut like a long text.
#[test]
fn token_ids_are_embedded_like_their_text() {
    let inputs = |tokens: Vec<u32>, long: Vec<u32>| {
        let long_text = EmbedInput::Text("abc ".repeat(300));
        [
            EmbedInput::Text("abc".into()),
            EmbedInput::Tokens(tokens),
            long_text,
            EmbedInput::Tokens(long),
        ]
    };
    let check = |v: Vec<(Vec<f32>, usize)>, ctx: usize| {
        assert_eq!(v[0], v[1]);
        assert_eq!(v[2], v[3]);
        assert_eq!(v[2].1, ctx);
    };
    let p = std::env::temp_dir().join(format!("ocak-embed-tokens-{}.gguf", std::process::id()));
    let tokenizer = || ocak_tok::Tokenizer::from_gguf(&ocak_gguf::GgufFile::open(&p).unwrap()).unwrap();

    std::fs::write(&p, tiny_encoder(false, false, false).bytes()).unwrap();
    let ids = |t: &str| tokenizer().encode_for_encoder(t, None, usize::MAX).0;
    let e = ocak_engine::text_encoder::TextEncoder::load(&p).unwrap();
    check(e.embed(&inputs(ids("abc"), ids(&"abc ".repeat(300)))).unwrap(), e.max_tokens());

    for add_eos in [false, true] {
        let m = Model::tiny().set("tokenizer.ggml.add_eos_token", Kv::Bool(add_eos));
        std::fs::write(&p, m.bytes()).unwrap();
        let tok = tokenizer();
        let ids = |t: &str| [tok.encode(t, true, false), tok.eos().filter(|_| add_eos).into_iter().collect()].concat();
        let opts = EngineOptions {
            backend: BackendKind::CpuAvx2,
            max_ctx: 128,
            kv_pages: 16,
        };
        let mut e = NativeEngine::load(&p, opts).unwrap();
        let v = inputs(ids("abc"), ids(&"abc ".repeat(300)));
        check(v.iter().map(|i| e.embed(i).unwrap()).collect(), 128);
        assert!(e.embed(&EmbedInput::Tokens(vec![N_VOCAB as u32])).is_err());
    }
    std::fs::remove_file(&p).ok();
}

/// Gemma's tokens for runs of spaces and newlines count in every text, control tokens only where the template puts them.
#[test]
fn white_space_tokens_match_in_literal_text() {
    let m = Model::tiny();
    let mut toks = m.tokens();
    (toks[50], toks[51], toks[52]) = ("   ".into(), "\n\n".into(), "<turn>".into());
    let types = (0..toks.len()).map(|i| {
        if i == 50 || i == 51 {
            4
        } else {
            1 + 2 * i32::from(i < 3 || i == 52)
        }
    });
    let m = m
        .set("tokenizer.ggml.token_type", Kv::Ints(types.collect()))
        .set("tokenizer.ggml.tokens", Kv::Strs(toks));
    let p = std::env::temp_dir().join(format!("ocak-blank-tokens-{}.gguf", std::process::id()));
    std::fs::write(&p, m.bytes()).unwrap();
    let tok = ocak_tok::Tokenizer::from_gguf(&ocak_gguf::GgufFile::open(&p).unwrap()).unwrap();
    std::fs::remove_file(&p).ok();
    let count = |ids: &[u32], id: u32| ids.iter().filter(|i| **i == id).count();
    let text = "a   b\n\n<turn>";
    // As the server marks message text (`LITERAL_OPEN`, `LITERAL_CLOSE`).
    let fenced = format!("\u{E000}{text}\u{E001}");
    for (ids, turns) in [
        (tok.encode(text, false, true), 1),
        (tok.encode(text, false, false), 0),
        (tok.encode(&fenced, false, true), 0),
    ] {
        assert_eq!([50, 51, 52].map(|i| count(&ids, i)), [1, 1, turns], "{ids:?}");
    }
}

#[test]
fn damaged_text_encoders_do_not_crash() {
    let mut rng = Rng(23);
    for i in 0..700 {
        let mut m = match i % 5 {
            1 | 3 => tiny_gemma_encoder(i % 5 == 1),
            _ => tiny_encoder(i % 3 == 0, i % 2 == 0, i % 4 == 1),
        };
        for _ in 0..1 + rng.below(2) {
            const EDGE: [u64; 9] = [0, 1, 3, 31, 33, 4096, 1 << 24, i32::MAX as u64, u32::MAX as u64];
            let e = EDGE[rng.below(EDGE.len())];
            if rng.below(2) == 0 {
                let k = rng.below(m.kv.len());
                m.kv[k].1 = match rng.below(4) {
                    0 => Kv::Strs(vec!["a".into(); rng.below(80)]),
                    1 => Kv::Ints((0..rng.below(80)).map(|_| rng.next() as i32).collect()),
                    2 => Kv::F32(f32::NAN),
                    _ => Kv::U32(e as u32),
                };
            } else {
                let t = rng.below(m.tensors.len());
                let ne = vec![1 + e % 40, 1 + rng.next() % 70];
                m.tensors[t].data.resize((ne[0] * ne[1]) as usize, f32::MAX);
                m.tensors[t].ne = ne;
            }
        }
        let mut b = m.bytes();
        if i % 7 == 0 {
            let at = rng.below(b.len());
            b[at] ^= 1 << rng.below(8);
        }
        assert_ne!(encode(&b).err().as_deref(), Some("panic"), "file {i}");
    }
}

fn tiny_decision(kind: &str) -> Model {
    let template = "{{ state | tojson }} {{ instructions }}{% for o in options %} {{ o.label }} {{ o.key }}{% endfor %} a";
    let mut m = Model::tiny()
        .set("llama.decision.type", Kv::Str(kind.into()))
        .set("llama.decision.temperature.choice", Kv::F32(2.0))
        .set("tokenizer.chat_template.systemone", Kv::Str(template.into()))
        .set("tokenizer.ggml.add_space_prefix", Kv::Bool(false));
    if let Kv::Strs(t) = &mut m.kv.iter_mut().find(|(k, _)| k == "tokenizer.ggml.tokens").unwrap().1 {
        for i in 0..26u8 {
            t[34 + i as usize] = ((b'A' + i) as char).to_string();
        }
    }
    m
}

fn decide(m: &Model, body: &str) -> Result<serde_json::Value, String> {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("ocak-decision-{}-{id}.gguf", std::process::id()));
    std::fs::write(&p, m.bytes()).unwrap();
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 128,
        kv_pages: 16,
    };
    let e = NativeEngine::load(&p, opts);
    std::fs::remove_file(&p).ok();
    let r = e
        .map_err(|e| e.to_string())?
        .decide(&serde_json::from_str(body).unwrap(), &|| false);
    Ok(r.map_err(|e| e.to_string())?.unwrap().0)
}

#[test]
fn decisions_are_read_from_the_labels() {
    let ask = |q: &str| format!(r#"{{ "state": "hi", "questions": {{ "q": {q} }} }}"#);
    let choice = ask(r#"{ "type": "choice", "instructions": "which", "criteria": { "zeta": null, "alpha": "x" } }"#);
    for kind in ["lev", "pplx-decider", "nimble", "lfm2-d1", "lfm3-d1"] {
        let a = decide(&tiny_decision(kind), &choice).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let p = a["q"]["probabilities"].as_object().unwrap();
        let sum: f64 = p.values().map(|v| v.as_f64().unwrap()).sum();
        assert!((sum - 1.0).abs() < 1e-9 && p.keys().eq(["zeta", "alpha"]), "{kind}: {a}");
    }
    let m = tiny_decision("pplx-decider");
    let noul = decide(&m, &ask(r#"{ "type": "noul", "instructions": "is it" }"#)).unwrap();
    assert!((0.0..=1.0).contains(&noul["q"]["noul"].as_f64().unwrap()));
    let long = "a ".repeat(200);
    for (body, says) in [
        (r#"{ "questions": {} }"#.to_string(), "`state`"),
        (r#"{ "state": "a", "questions": {} }"#.to_string(), "`questions`"),
        (ask("1"), "questions.q"),
        (ask(r#"{ "type": "choice", "instructions": "a", "criteria": {} }"#), "`criteria`"),
        (ask(r#"{ "type": "score", "instructions": "a", "criteria": ["x"] }"#), "`criteria`"),
        (ask(r#"{ "type": "box", "instructions": "a" }"#), "`type`"),
        (ask(&format!(r#"{{ "type": "noul", "instructions": "{long}" }}"#)), "tokens"),
        (
            r#"{ "state": "a", "images": ["x"], "questions": { "q": 1 } }"#.to_string(),
            "text only",
        ),
    ] {
        let e = decide(&m, &body).unwrap_err();
        assert!(e.contains(says), "{body}: {e}");
    }
    assert!(decide(&Model::tiny(), &choice).unwrap_err().contains("no decision model"));
    assert!(decide(&tiny_decision("kev"), &choice).unwrap_err().contains("kev"));
    // Labels that are no tokens, and a model that cannot end its prompt with a mask.
    assert!(decide(
        &tiny_decision("openjev").set("tokenizer.ggml.tokens", Kv::Strs(vec!["x".into(); 64])),
        &choice
    )
    .is_err());
    assert!(decide(&tiny_decision("nvidia-nemotron-decision"), &choice).is_err());
}

/// A model that reads its prompt both ways answers, but does not write.
#[test]
fn both_ways_models_only_decide() {
    let m = tiny_decision("pplx-decider").set("llama.attention.causal", Kv::Bool(false));
    let body = r#"{ "state": "hi", "questions": { "q": { "type": "noul", "instructions": "is it" } } }"#;
    assert!(decide(&m, body).is_ok());
    assert!(run(&m.bytes(), "abc", BackendKind::CpuAvx2).unwrap_err().contains("/v1/systemone"));
}
