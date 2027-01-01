use super::{
    copy_slot_to_host, evaluated_history, fit_prompt_tokens, parked_lru_index, slot_park_match, vacant_park_id, EngineError, Executor, Out,
    ParkedSeq,
};

fn draft_slot() -> super::ActiveSlot {
    super::ActiveSlot {
        max_tokens: 32,
        stopf: super::StopFilter::new(&["END".into()]),
        tokens: vec![1],
        eval_len: 1,
        pages: vec![],
        pager_epoch: 0,
        logits: vec![],
        sampler: super::Sampler::new(Default::default()),
        detok: super::IncrementalDetokenizer::new(),
        json_g: None,
        think_gov: None,
        gen_tokens: vec![],
        full_text: String::new(),
        finish: super::FinishReason::Length,
        prompt_len: 1,
        cache_n: 0,
        prefill_eval_n: 1,
        prompt_ms: 0.0,
        t_dec: std::time::Instant::now(),
        done: false,
        rec_slot: Some(0),
        swa_lease: None,
        swa_written: 0,
        park_snap: None,
        park_yields: false,
        marks: super::LinearSnaps::new(0),
        lp_k: None,
        logprobs: vec![],
        rope_delta: 0,
        cache_keys: vec![],
        mtp_ok: true,
        mtp_paused: false,
        solo_mtp_pos: None,
        mtp_h: vec![1.0],
        mtp_pos: 7,
        mtp_ema: 0.8,
        mtp_step: 0,
        forced_tok: None,
        mtp_drafted: 0,
        mtp_accepted: 0,
        mtp_seq: None,
    }
}

#[test]
fn slot_mtp_eog_flushes_partial_stop_once() {
    let mut s = draft_slot();
    let (piece, stopped) = s.stopf.push("hello EN");
    assert!(!stopped);
    s.full_text.push_str(&piece);
    let mut streamed = piece;
    s.finish_eog(2, &mut |i, t, p| {
        assert_eq!((i, t, p), (2, 0, "EN"));
        streamed.push_str(p);
        true
    });
    assert!(s.done && matches!(s.finish, super::FinishReason::Stop));
    assert_eq!(streamed, "hello EN");
    assert_eq!(streamed, s.full_text);
    assert!(s.drain_tail().is_empty());
}

#[test]
fn slot_mtp_never_flushes_matched_stop() {
    let mut s = draft_slot();
    assert_eq!(s.stopf.push("EN"), (String::new(), false));
    assert_eq!(s.stopf.push("Dhidden"), (String::new(), true));
    s.finish_eog(0, &mut |_, _, _| panic!("leaked a stop sequence"));
    assert!(s.full_text.is_empty());
}

#[test]
fn slot_mtp_interleaving_pauses_only_live_drafters() {
    let mut slots = [draft_slot(), draft_slot()];
    super::invalidate_interleaved(&mut slots, &[0], false);
    assert!(slots[0].mtp_ok);
    super::invalidate_interleaved(&mut slots, &[0], true);
    assert!(!slots[0].mtp_ok && slots[0].mtp_paused && slots[0].mtp_h.is_empty());
    assert!(slots[1].mtp_ok);
    super::invalidate_interleaved(&mut slots, &[0, 1], false);
    super::invalidate_interleaved(&mut slots, &[1], false);
    assert!(slots.iter().all(|s| !s.mtp_ok && s.mtp_paused && s.mtp_h.is_empty()));
    slots[0].disable_drafter();
    assert!(!slots[0].mtp_paused && slots[0].mtp_pos == 0);
}

#[test]
fn slot_history_never_includes_an_unevaluated_tail() {
    let tokens = [1, 2, 3, 4];
    assert_eq!(evaluated_history(&tokens, 3, 3), Some(&tokens[..3]));
    assert_eq!(evaluated_history(&tokens, 4, 3), Some(&tokens[..]));
    assert_eq!(evaluated_history(&tokens, 3, 4), None);
    assert_eq!(evaluated_history(&tokens, 0, 0), None);
    assert_eq!(evaluated_history(&tokens, 5, 0), None);
}

#[test]
fn slot_parking_restores_working_state_on_success_refusal_and_error() {
    struct Swaps {
        work: usize,
        slot: usize,
        result: Option<bool>,
    }
    impl Executor for Swaps {
        fn name(&self) -> String {
            "test".into()
        }
        fn forward(&mut self, _: u32, _: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
            unreachable!()
        }
        fn logits(&self) -> &[f32] {
            &[]
        }
        fn hidden(&self) -> &[f32] {
            &[]
        }
        fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
            assert_eq!(id, 7);
            std::mem::swap(&mut self.work, &mut self.slot);
            Ok(())
        }
        fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
            self.slot_state_load(id)
        }
        fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
            assert_eq!((id, len, self.work), (2, 4096, 4096));
            self.result.ok_or_else(|| EngineError::Backend("copy failed".into()))
        }
    }
    for result in [Some(true), Some(false), None] {
        let mut exec = Swaps {
            work: 16,
            slot: 4096,
            result,
        };
        assert_eq!(copy_slot_to_host(&mut exec, 7, 2, 4096).ok(), result);
        assert_eq!((exec.work, exec.slot), (16, 4096));
    }
}

#[test]
fn slot_parking_recycles_indices_without_overwriting_solo() {
    let mut entries = vec![parked(0, &[1], 1, false), parked(2, &[2], 2, true)];
    assert_eq!(vacant_park_id(&entries), 1);
    entries.push(parked(1, &[3], 3, true));
    assert_eq!(vacant_park_id(&entries), 3);
    assert_eq!(vacant_park_id(&[]), 0);
}

fn parked(id: usize, tokens: &[u32], used: u64, slot: bool) -> ParkedSeq {
    ParkedSeq {
        id,
        len: tokens.len(),
        tokens: tokens.to_vec(),
        snap: None,
        marks: super::LinearSnaps::new(0),
        used,
        slot,
    }
}

#[test]
fn slot_prefix_matches_longest_exact_history_only() {
    let parked = vec![
        parked(1, &[1, 2, 3], 1, true),
        parked(2, &[1, 2, 3, 4, 5], 2, true),
        parked(3, &[1, 9], 3, true),
        parked(4, &[1, 2, 3, 4, 5], 4, false),
    ];
    assert_eq!(slot_park_match(&parked, &[1, 2, 3, 4, 5, 6]), Some((5, 1)));
    assert_eq!(slot_park_match(&parked, &[1, 2, 3, 9]), Some((3, 0)));
    assert_eq!(slot_park_match(&parked, &[1, 2, 9]), None);
    assert_eq!(slot_park_match(&parked, &[9, 1, 2]), None);
    // The final input token is left to the forward pass, so an exact full-length match is not reusable.
    assert_eq!(slot_park_match(&parked, &[1, 2, 3, 4, 5]), Some((3, 0)));
}

#[test]
fn slot_prefix_ignores_solo_parked_entries() {
    let parked = vec![parked(7, &[10, 11, 12, 13], 1, false)];
    assert_eq!(slot_park_match(&parked, &[10, 11, 12, 13, 14]), None);
}

#[test]
fn parked_lru_is_shared_and_oldest_first() {
    let parked = vec![parked(1, &[1], 9, false), parked(2, &[2], 3, true), parked(3, &[3], 5, true)];
    assert_eq!(parked_lru_index(&parked), Some(1));
    assert_eq!(parked_lru_index(&parked[1..]), Some(0));
}

/// Per-layer KV sizing leaves uniform models exactly as they were and shrinks Gemma 4 (skipped without the models).
#[test]
fn per_layer_kv_page_bytes() {
    use super::kv_page_bytes;
    let home = std::env::var("HOME").unwrap_or_default();
    for (file, shrinks) in [("Qwen3-4B-Q4_K_M.gguf", false), ("gemma-4-12b-it-Q4_K_M.gguf", true)] {
        let path = std::path::PathBuf::from(&home).join("models").join(file);
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            continue;
        }
        let g = ocak_gguf::GgufFile::open(&path).unwrap();
        let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
        for q8 in [true, false] {
            let (uniform, exact) = (kv_page_bytes(&cfg, q8, 18, false), kv_page_bytes(&cfg, q8, 18, true));
            if shrinks {
                // 40 sliding-window layers of 8 x 256 and 8 global ones of 1 x 512, against 48 x (8 x 512).
                assert!(exact * 2 < uniform, "{file} q8={q8}: {exact} vs {uniform}");
            } else {
                assert_eq!(exact, uniform, "{file} q8={q8}");
            }
        }
    }
}

#[test]
fn vulkan_kv_cap_keeps_buffers_under_4_gib() {
    use super::{cap_kv_pages_for_vulkan, PAGE_TOKENS, VK_MAX_KV_BYTES};
    // Qwen3-4B Q8 KV: 1,327,104 bytes per 16-token page. A 32k context with twice-the-context pages is
    // 5 GiB and must be cut down to what fits; one full context (2048 pages) still fits.
    let pb = 1_327_104u64;
    let (pages, ctx) = cap_kv_pages_for_vulkan(4096, 32768, pb);
    assert_eq!(ctx, 32768);
    assert!(pages as u64 * pb <= VK_MAX_KV_BYTES && pages >= 32768 / PAGE_TOKENS + 16, "{pages}");
    // Below the limit nothing changes.
    assert_eq!(cap_kv_pages_for_vulkan(2048, 16384, pb), (2048, 16384));
    // A model whose pages are so large that one 32k context cannot fit gets a shorter context.
    let big = 8 * 1024 * 1024u64; // 8 MiB per page
    let (pages, ctx) = cap_kv_pages_for_vulkan(4096, 32768, big);
    assert!((2048..32768).contains(&ctx), "{ctx}");
    assert!(
        pages as u64 * big <= VK_MAX_KV_BYTES || pages <= ctx / PAGE_TOKENS + 16,
        "{pages} {ctx}"
    );
}

/// A file of which `plan_memory` reads the tensor sizes only: `moe_layers` layers with 768 MiB of experts each.
#[cfg(feature = "vulkan")]
fn sized_model(path: &std::path::Path, moe_layers: usize) -> ocak_gguf::GgufFile {
    const EXPERTS: [&str; 3] = ["gate", "up", "down"];
    const TENSOR_BYTES: u64 = 256 << 20;
    fn string(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    let n = (moe_layers * EXPERTS.len()) as u64;
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(n.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    string(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    string(&mut b, "qwen3moe");
    for i in 0..n {
        let (layer, kind) = (i as usize / EXPERTS.len(), EXPERTS[i as usize % EXPERTS.len()]);
        string(&mut b, &format!("blk.{layer}.ffn_{kind}_exps.weight"));
        b.extend(1u32.to_le_bytes());
        b.extend((TENSOR_BYTES / 4).to_le_bytes());
        b.extend(0u32.to_le_bytes()); // F32
        b.extend((i * TENSOR_BYTES).to_le_bytes());
    }
    b.resize(b.len().next_multiple_of(32), 0);
    std::fs::write(path, &b).unwrap();
    // The data is a hole: it takes no room on the disk.
    let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    f.set_len(b.len() as u64 + n * TENSOR_BYTES).unwrap();
    ocak_gguf::GgufFile::open(path).unwrap()
}

/// The KV cache of Ministral 3B: 26 layers of 8 heads with 128 values.
#[cfg(feature = "vulkan")]
fn long_kv_config(dir: &std::path::Path) -> crate::ModelConfig {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("tiny.gguf"), tiny_model(&[])).unwrap();
    let tiny = ocak_gguf::GgufFile::open(dir.join("tiny.gguf")).unwrap();
    let mut cfg = crate::ModelConfig::from_gguf(&tiny).unwrap();
    cfg.layer_kinds.clear();
    (cfg.n_kv_layers, cfg.n_head_kv, cfg.head_dim, cfg.n_ctx_train) = (26, 8, 128, 262_144);
    cfg
}

/// The plan for a discrete card with `vram_gib` free.
#[cfg(feature = "vulkan")]
fn vulkan_plan(g: &ocak_gguf::GgufFile, cfg: &crate::ModelConfig, ctx: usize, pages: usize, vram_gib: u64) -> super::MemPlan {
    let vram = vram_gib << 30;
    super::plan_memory(
        g,
        cfg,
        super::BackendKind::Vulkan,
        ctx,
        pages,
        Some(vram),
        Some((vram, true)),
        false,
    )
    .unwrap()
}

/// 15 GiB of experts on a card of 16: they move out for 4 GiB of KV, not for all the context that was asked.
#[cfg(feature = "vulkan")]
#[test]
fn experts_make_room_for_4_gib_of_kv_at_most() {
    use super::{PAGE_TOKENS, VK_MAX_KV_BYTES};
    let dir = std::env::temp_dir().join(format!("ocak-kv-experts-{}", std::process::id()));
    let mut cfg = long_kv_config(&dir);
    cfg.arch = "qwen3moe".into();
    let g = sized_model(&dir.join("moe.gguf"), 20);
    let asked = vulkan_plan(&g, &cfg, cfg.n_ctx_train, 0, 16);
    let at_limit = ((VK_MAX_KV_BYTES / asked.page_bytes) as usize - 16) * PAGE_TOKENS / 256 * 256;
    let most = vulkan_plan(&g, &cfg, at_limit, 0, 16);
    assert!(most.n_cpu_moe > 0);
    assert_eq!(asked.n_cpu_moe, most.n_cpu_moe);
    assert!(asked.max_ctx >= most.max_ctx, "{} {}", asked.max_ctx, most.max_ctx);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `VkExec` has one KV buffer per layer, so 4 GiB limits a layer and not all of them together.
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_kv_limit_counts_one_layer() {
    use super::{PAGE_TOKENS, VK_MAX_KV_BYTES};
    let dir = std::env::temp_dir().join(format!("ocak-kv-limit-{}", std::process::id()));
    let cfg = long_kv_config(&dir);
    let train = cfg.n_ctx_train;
    let g = sized_model(&dir.join("dense.gguf"), 0);
    let long = vulkan_plan(&g, &cfg, train, 0, 64);
    assert_eq!(long.max_ctx, train);
    assert!(long.kv_bytes > VK_MAX_KV_BYTES);
    // A pool for two contexts (the default of ocakd) takes no more than one when that is over 4 GiB.
    let pool = vulkan_plan(&g, &cfg, train, 2 * train / PAGE_TOKENS, 64);
    assert_eq!(pool.n_pages, train / PAGE_TOKENS + 16);
    // Where one context is less, the second has the rest of the 4 GiB, as before.
    let two = vulkan_plan(&g, &cfg, 49_152, 2 * 49_152 / PAGE_TOKENS, 64);
    assert_eq!((two.max_ctx, two.n_pages as u64), (49_152, VK_MAX_KV_BYTES / two.page_bytes));
    // One layer over 4 GiB still shortens the context.
    let mut wide = cfg.clone();
    (wide.n_kv_layers, wide.n_head_kv) = (2, 128);
    let cut = vulkan_plan(&g, &wide, train, 0, 64);
    assert!(cut.max_ctx < train && cut.kv_bytes / 2 <= VK_MAX_KV_BYTES, "{}", cut.max_ctx);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fit_prompt_keeps_head_and_tail() {
    let toks: Vec<u32> = (0..100).collect();
    let (kept, dropped) = fit_prompt_tokens(&toks, 21, 1);
    assert_eq!(dropped, 80);
    assert_eq!(kept.len(), 20);
    assert_eq!(&kept[..5], &[0, 1, 2, 3, 4]);
    assert_eq!(&kept[5..], (85..100).collect::<Vec<_>>().as_slice());
}

#[test]
fn fit_prompt_leaves_short_prompts_alone() {
    let toks: Vec<u32> = (0..10).collect();
    assert_eq!(fit_prompt_tokens(&toks, 2048, 512), (toks, 0));
}

#[test]
fn fit_prompt_reserves_output_room_when_trimming() {
    let toks: Vec<u32> = (0..100).collect();
    let (kept, dropped) = fit_prompt_tokens(&toks, 64, super::trim_reserve(usize::MAX, 64));
    assert_eq!(kept.len(), 64 - 8);
    assert_eq!(dropped, 100 - 56);
    assert_eq!(*kept.last().unwrap(), 99);
}

#[test]
#[ignore = "needs a ChatML model via OCAK_TEST_MODEL"]
fn smart_trim_keeps_system_and_last_turn() {
    use super::{BackendKind, EngineOptions, NativeEngine};
    let path = std::env::var("OCAK_TEST_MODEL").expect("set OCAK_TEST_MODEL");
    let eng = NativeEngine::load(
        &path,
        EngineOptions {
            backend: BackendKind::CpuAvx2,
            max_ctx: 64,
            kv_pages: 64,
        },
    )
    .unwrap();
    let prompt = format!(
        "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n\
         <|im_start|>assistant\nOK<|im_end|>\n<|im_start|>user\nLAST<|im_end|>\n<|im_start|>assistant\n",
        "filler ".repeat(300)
    );
    let ids = eng.tokenizer.encode(&prompt, true, true);
    let (kept, _) = eng.fit_prompt_tokens_smart(&ids, 1, eng.max_ctx);
    let text = eng.tokenizer.decode(&kept);
    assert!(kept.len() <= 63, "kept {} tokens", kept.len());
    assert!(text.contains("SYS"), "system message lost: {text}");
    assert!(text.contains("LAST"), "last user turn lost: {text}");
    assert!(!text.contains("filler"), "middle turn not dropped: {text}");
}

/// Phi-3 stores fused QKV and gate/up tensors: the loader must expose them as llama-style row views,
/// publish the short LongRoPE factors as `rope_freqs.weight` (long ones for large contexts), and the
/// config must carry the attention factor. Skips when the model is not present.
#[test]
fn phi3_fused_tensors_become_llama_views() {
    let Some(home) = std::env::var_os("HOME") else { return };
    let path = std::path::Path::new(&home).join("models-sweep/Phi-3.5-mini-instruct-Q4_K_M.gguf");
    let Ok(mut g) = ocak_gguf::GgufFile::open(&path) else { return };
    let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
    for (name, rows) in [
        ("attn_q", 3072),
        ("attn_k", 3072),
        ("attn_v", 3072),
        ("ffn_gate", 8192),
        ("ffn_up", 8192),
    ] {
        let t = g
            .tensor(&format!("blk.0.{name}.weight"))
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!((t.ne[0], t.ne[1]), (3072, rows), "{name}");
    }
    assert!(g.tensor("blk.0.attn_qkv.weight").is_none());
    assert!((cfg.rope_mscale - 1.19).abs() < 0.01, "mscale {}", cfg.rope_mscale);
    let table = cfg.rope_factor_table(&g).unwrap();
    assert_eq!(table.len(), cfg.n_rot / 2 + 1);
    assert_eq!(*table.last().unwrap(), cfg.rope_mscale);
    let short = table[0];
    g.select_longrope();
    let long = cfg.rope_factor_table(&g).unwrap()[0];
    assert_ne!(short, long, "long and short LongRoPE factors should differ");
}

/// OLMo 2 (no pre-norms, whole-vector QK-norm, post-norms) and Gemma 2 (attention/final soft-caps,
/// alternating local/global layers) configs. Skips when the models are not present.
#[test]
fn olmo2_and_gemma2_configs() {
    use crate::config::{LayerKind, ModelConfig};
    let Some(home) = std::env::var_os("HOME") else { return };
    let dir = std::path::Path::new(&home).join("models-sweep");
    if let Ok(g) = ocak_gguf::GgufFile::open(dir.join("OLMo-2-0425-1B-Instruct-Q4_K_M.gguf")) {
        let c = ModelConfig::from_gguf(&g).unwrap();
        assert!(!c.pre_norms && c.has_post_norms);
        assert!(matches!(c.layer_kinds[0], LayerKind::FullAttn { qk_norm: true, .. }));
        assert_eq!(c.attn_softcap, 0.0);
    }
    if let Ok(g) = ocak_gguf::GgufFile::open(dir.join("gemma-2-2b-it-Q4_K_M.gguf")) {
        let c = ModelConfig::from_gguf(&g).unwrap();
        assert!(c.pre_norms && c.has_post_norms && c.act_gelu);
        assert_eq!((c.attn_softcap, c.logit_softcap), (50.0, 30.0));
        let sw: Vec<usize> = c
            .layer_kinds
            .iter()
            .map(|k| match k {
                LayerKind::FullAttn { sliding_window, .. } => *sliding_window,
                _ => usize::MAX,
            })
            .collect();
        assert_eq!(&sw[..4], &[4096, 0, 4096, 0], "local layers come first");
        assert!(matches!(c.layer_kinds[0], LayerKind::FullAttn { qk_norm: false, .. }));
    }
}

/// Disk prefix cache: pages saved by `clear_kv` and restored by a fresh engine must give the
/// same result as an in-memory prefix hit. Skips when the model is not present.
#[test]
fn disk_kv_cache_restores_like_memory_hit() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_MODEL").unwrap_or_else(|_| format!("{home}/models/minicpm5-2b-abliterated-Q4_K_M.gguf"));
    if !std::path::Path::new(&model).exists() {
        eprintln!("skipping: {model} not found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("ocak-diskkv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = dir.join("kv.json");
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 1024,
        kv_pages: 128,
    };
    let req = GenRequest {
        prompt: ("The quick brown fox jumps over the lazy dog. ".repeat(12) + "Count from one to ten:").into(),
        parse_special: false,
        max_tokens: 24,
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
    };
    let (mem_text, mem_cache_n) = {
        let mut a = NativeEngine::load(&model, opts.clone()).unwrap();
        a.set_kv_cache_file(Some(cache.clone()));
        a.generate(&req, |_, _| true).unwrap();
        let r = a.generate(&req, |_, _| true).unwrap();
        assert!(r.timings.cache_n >= 64, "in-memory prefix hit expected, got {}", r.timings.cache_n);
        a.clear_kv();
        (r.text, r.timings.cache_n)
    };
    let mut b = NativeEngine::load(&model, opts).unwrap();
    b.set_kv_cache_file(Some(cache.clone()));
    let r = b.generate(&req, |_, _| true).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(r.timings.cache_n, mem_cache_n, "restored prefix length");
    assert_eq!(r.text, mem_text);
}

/// `GenRequest::hiddens` gives every token but the last with its own hidden state, on Vulkan and the CPU. Skips without
/// the model.
#[test]
fn hidden_states_belong_to_their_tokens() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
    if !std::path::Path::new(&model).exists() {
        eprintln!("skipping: {model} not found");
        return;
    }
    for backend in [BackendKind::Vulkan, BackendKind::CpuAvx2] {
        let opts = EngineOptions {
            backend,
            max_ctx: 512,
            kv_pages: 64,
        };
        let mut e = NativeEngine::load(&model, opts).unwrap();
        let mut req = GenRequest {
            prompt: "One, two, three, four, one, two, three, four, one,".into(),
            parse_special: false,
            max_tokens: 9,
            sampler: SamplerParams::greedy(),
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
        let mut plain = Vec::new();
        e.generate(&req, |t, _| {
            plain.push(t);
            true
        })
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        req.hiddens = Some(tx);
        assert!(e.needs_solo(&req));
        e.generate(&req, |_, _| true).unwrap();
        drop(req.hiddens.take());
        let got: Vec<(u32, Vec<f32>)> = rx.iter().collect();
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), plain[..plain.len() - 1]);
        let mut tokens = e.tokenizer.encode(&req.prompt, true, false);
        for (t, h) in &got {
            tokens.push(*t);
            let want = e.last_hidden(&tokens).unwrap();
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let cos = dot(h, &want) / (dot(h, h) * dot(&want, &want)).sqrt();
            assert!(cos > 0.999, "{backend:?}, token {t}: {cos}");
        }
    }
}

/// Hybrid prefix reuse: a second prompt that extends the first resumes from a recurrent-state
/// snapshot and must produce exactly the text a full prefill gives. Skips without the model.
#[test]
fn hybrid_prefix_reuse_matches_full_prefill() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
    if !std::path::Path::new(&model).exists() {
        eprintln!("skipping: {model} not found");
        return;
    }
    let opts = EngineOptions {
        backend: if std::env::var("OCAK_TEST_HIP").is_ok() {
            BackendKind::Hip
        } else {
            BackendKind::Vulkan
        },
        max_ctx: 2048,
        kv_pages: 160,
    };
    let mk = |prompt: String| GenRequest {
        prompt: prompt.into(),
        parse_special: false,
        max_tokens: 24,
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
    };
    let base = "The quick brown fox jumps over the lazy dog. ".repeat(40);
    let first = mk(base.clone() + "Count from one to ten:");
    let second = mk(base + "Count from one to ten: one two three. Now continue counting:");
    let mut a = NativeEngine::load(&model, opts.clone()).unwrap();
    a.set_rec_snap_min(0);
    assert!(a.rec_ok, "recurrent snapshots should be enabled for a hybrid model");
    a.generate(&first, |_, _| true).unwrap();
    let reused = a.generate(&second, |_, _| true).unwrap();
    assert!(
        reused.timings.cache_n >= 256,
        "expected a snapshot hit, got cache_n={}",
        reused.timings.cache_n
    );
    let mut b = NativeEngine::load(&model, opts).unwrap();
    // Same prefill segmentation as the resumed run, so both end with identical small-batch kernels.
    b.set_rec_snap_min(0);
    let full = b.generate(&second, |_, _| true).unwrap();
    assert_eq!(full.timings.cache_n, 0);
    assert_eq!(reused.text, full.text, "resumed generation differs from full prefill");
}

/// Qwen4: a follow-up turn that extends the whole previous sequence resumes the live linear state in place. Its
/// first-token log-probs must match the run without MTP and prompt lookup, also when turn 1 ended on an accepted MTP
/// draft of the end-of-turn token (the verify ran it, so the state has to be rolled back; without the rollback the
/// token is fed twice). Text equality is no oracle here: Qwen4's verify matches decoding only to ~1e-3, so greedy
/// text can flip at near-ties. An embeddings call between the turns overwrites the state and the position-indexed
/// KV, so the follow-up must not resume. Needs OCAK_QWEN4_TEST_MODEL (with its mtp-*.gguf sibling) and a GPU.
#[test]
#[ignore = "needs OCAK_QWEN4_TEST_MODEL and a GPU"]
fn qwen4_follow_up_turn_resumes_like_plain_decoding() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EmbedInput, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let Ok(model) = std::env::var("OCAK_QWEN4_TEST_MODEL") else {
        eprintln!("skipping: OCAK_QWEN4_TEST_MODEL not set");
        return;
    };
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 2048,
        kv_pages: 160,
    };
    let mk = |prompt: String, max_tokens: usize| GenRequest {
        prompt: prompt.into(),
        parse_special: true,
        max_tokens,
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
    };
    let turn = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let follow = |p1: &str, r1: &str| format!("{p1}{r1}<|im_end|>\n{}", turn("Now say that in French."));
    let questions = [
        "Reply with one word: what colour is the sky on a clear day?",
        "What is 2 + 2? Answer with the number only.",
        "Name the capital of France in one word.",
        "Say hello.",
        "What is the opposite of cold? One word.",
    ];
    // Per question: (turn 1, turn 2's cache hit, turn 2's first-token top log-probs). Turn 2 asks for log-probs,
    // which turns speculation off for it, so only turn 1's handling of the state differs between the runs.
    let run = |e: &mut NativeEngine| -> Vec<(String, usize, Vec<(u32, f32)>)> {
        let mut out = Vec::new();
        for q in &questions {
            e.clear_kv();
            let p1 = turn(q);
            let r1 = e.generate(&mk(p1.clone(), 48), |_, _| true).unwrap();
            assert_eq!(
                r1.finish_reason,
                super::FinishReason::Stop,
                "turn 1 should end on its own: {:?}",
                r1.text
            );
            let mut req = mk(follow(&p1, &r1.text), 1);
            req.logprobs = Some(8);
            let r2 = e.generate(&req, |_, _| true).unwrap();
            let top = r2.logprobs[0].top.iter().map(|(t, _, l)| (*t, *l)).collect();
            out.push((r1.text, r2.timings.cache_n, top));
        }
        out
    };
    // int8 decode activations make one-token decoding and the batched verify / prefill paths round differently,
    // and Qwen4's routing amplifies that (~0.6 nat on these prompts); with f32 activations all paths agree to
    // ~0.06 nat, so a token fed twice stands out. Override via the atomic guard rather than OCAK_QMV_INT8 so
    // earlier GPU tests in the same process do not freeze the OnceLock, and restore on drop.
    #[cfg(feature = "vulkan")]
    let _qmv_f32 = ocak_vk::override_qmv_int8(false);
    let mut e = NativeEngine::load(&model, opts).unwrap();
    assert!(e.native_mtp, "the test needs the MTP head next to the model");
    let with_mtp = run(&mut e);
    let rollbacks = e.verify_stop_rollbacks;

    // An embeddings call between the turns: the follow-up starts over instead of resuming on its state.
    e.clear_kv();
    let p1 = turn(questions[0]);
    let r1 = e.generate(&mk(p1.clone(), 48), |_, _| true).unwrap();
    e.embed(&EmbedInput::Text(
        "Completely unrelated text about mountains, rivers and the weather in spring.".into(),
    ))
    .unwrap();
    let r2 = e.generate(&mk(follow(&p1, &r1.text), 4), |_, _| true).unwrap();
    assert_eq!(r2.timings.cache_n, 0, "resumed on the state an embeddings call overwrote");

    e.native_mtp = false;
    e.prompt_lookup = false;
    let plain = run(&mut e);
    eprintln!("rollbacks after a verified stop: {rollbacks}");
    let mut worst = 0f32;
    for ((m1, mc, mt), (p1, pc, pt)) in with_mtp.iter().zip(&plain) {
        assert_eq!(m1, p1, "turn 1 differs with MTP on");
        assert!(*mc > 0 && mc == pc, "follow-up should resume in place in both runs ({mc} vs {pc})");
        // Largest log-prob gap over the plain run's two most likely tokens (a token missing from the MTP run's
        // list counts with that list's smallest log-prob). The tail of the list is noisier than the head.
        let floor = mt.last().map_or(f32::NEG_INFINITY, |x| x.1);
        let d = pt
            .iter()
            .take(2)
            .map(|(t, l)| (mt.iter().find(|x| x.0 == *t).map_or(floor, |x| x.1) - l).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{m1:?} (cache_n {mc}): max |d logprob| {d:.4}; top {:?} vs {:?}",
            &mt[..2],
            &pt[..2]
        );
        worst = worst.max(d);
    }
    eprintln!("largest first-token log-prob gap: {worst:.4}");
    assert!(worst < 0.3, "a resumed follow-up after an MTP turn is off by {worst:.3} nat");
    assert!(
        rollbacks > 0,
        "no reply ended on an accepted MTP draft: the rollback path was not exercised"
    );
}

/// Prompt-lookup speculation is lossless: greedy output equals plain decoding, and on text
/// that repeats the prompt it accepts drafts. Skips without the model.
#[test]
fn prompt_lookup_matches_plain_decoding() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_LOOKUP_MODEL").unwrap_or_else(|_| format!("{home}/models/minicpm5-2b-abliterated-Q4_K_M.gguf"));
    if !std::path::Path::new(&model).exists() {
        eprintln!("skipping: {model} not found");
        return;
    }
    let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
        BackendKind::Hip
    } else {
        BackendKind::Vulkan
    };
    let opts = EngineOptions {
        backend,
        max_ctx: 2048,
        kv_pages: 160,
    };
    let req = GenRequest {
        prompt: "Repeat this list exactly: alpha, beta, gamma, delta, epsilon, zeta, eta, theta, iota, kappa.\nalpha, beta, gamma, delta, epsilon, zeta, eta, theta, iota, kappa.\nalpha, beta, gamma, delta, epsilon, zeta, eta,".into(),
        parse_special: false,
        max_tokens: 64,
        sampler: SamplerParams { temperature: 0.0, ..Default::default() },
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
    let mut eng = NativeEngine::load(&model, opts).unwrap();
    let with = eng.generate(&req, |_, _| true).unwrap();
    eng.clear_kv();
    eng.set_prompt_lookup(false);
    let without = eng.generate(&req, |_, _| true).unwrap();
    eprintln!(
        "lookup {:.1} tok/s (drafted {}, accepted {}), plain {:.1} tok/s",
        with.timings.predicted_per_second, with.timings.mtp_drafted, with.timings.mtp_accepted, without.timings.predicted_per_second
    );
    assert_eq!(with.text, without.text, "lookup changed the output");
    if eng.exec.max_verify_drafts() > 0 {
        assert!(with.timings.mtp_drafted > 0, "no lookup drafts were verified");
        assert!(with.timings.mtp_accepted > 0, "no lookup draft was accepted on repeating text");
    } else {
        assert_eq!(with.timings.mtp_drafted, 0);
    }
    assert_eq!(without.timings.mtp_drafted, 0);
}

/// Qwen3 (dense), Gemma 3 and Gemma 4 answer a trivial question on the Vulkan, HIP and CPU executors, and Gemma
/// keeps working past its sliding window (counting prompt longer than the 1024-token window of the 4B).
/// Skips the models that are not present.
/// Draft-model speculation is lossless: greedy and seeded-sampled output equal plain decoding.
#[test]
fn draft_model_matches_plain_decoding() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let target = format!("{home}/models/Qwen3-4B-Q4_K_M.gguf");
    let draft = format!("{home}/models/Qwen3-1.7B-Q4_K_M.gguf");
    if !std::path::Path::new(&target).exists() || !std::path::Path::new(&draft).exists() {
        eprintln!("skipping: {target} or {draft} not found");
        return;
    }
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 2048,
        kv_pages: 160,
    };
    let mut eng = NativeEngine::load(&target, opts.clone()).unwrap();
    eng.set_prompt_lookup(false);
    let mk = |temp: f32| GenRequest {
        prompt: "Write a short paragraph explaining why the sky is blue.".into(),
        parse_special: false,
        max_tokens: 96,
        sampler: SamplerParams {
            temperature: temp,
            seed: 7,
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
    let plain_greedy = eng.generate(&mk(0.0), |_, _| true).unwrap();
    eng.clear_kv();
    let plain_sampled = eng.generate(&mk(0.7), |_, _| true).unwrap();
    eng.clear_kv();
    eng.attach_draft_model(&draft, opts).unwrap();
    let spec_greedy = eng.generate(&mk(0.0), |_, _| true).unwrap();
    eng.clear_kv();
    let spec_sampled = eng.generate(&mk(0.7), |_, _| true).unwrap();
    eprintln!(
        "draft greedy: drafted {} accepted {}; sampled: drafted {} accepted {}",
        spec_greedy.timings.mtp_drafted,
        spec_greedy.timings.mtp_accepted,
        spec_sampled.timings.mtp_drafted,
        spec_sampled.timings.mtp_accepted
    );
    assert_eq!(plain_greedy.tokens, spec_greedy.tokens, "draft model changed the greedy output");
    assert_eq!(
        plain_sampled.tokens, spec_sampled.tokens,
        "draft model changed the seeded sampled output"
    );
    assert!(spec_greedy.timings.mtp_drafted > 0, "no draft tokens were verified");
    assert!(spec_greedy.timings.mtp_accepted > 0, "no draft token was accepted");
}

#[test]
fn qwen3_and_gemma3_basic_generation() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let cases = [
        (
            "Qwen3-1.7B-Q4_K_M.gguf",
            "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ),
        (
            "gemma-3-4b-it-Q4_K_M.gguf",
            "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n",
        ),
        ("gemma-4-E2B-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
        ("gemma-4-E4B-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
        ("gemma-4-12b-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
        ("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
        ("gemma-4-31B-it-Q4_K_M.gguf", "<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"),
        (
            "gemma-3-27b-it-Q4_K_M.gguf",
            "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n",
        ),
        (
            "gemma-3-1b-it-Q4_K_M.gguf",
            "<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n",
        ),
    ];
    for (file, prompt) in cases {
        let path = format!("{home}/models/{file}");
        if !std::path::Path::new(&path).exists() {
            eprintln!("skipping {file}: not found");
            continue;
        }
        for backend in [BackendKind::Vulkan, BackendKind::Hip, BackendKind::CpuAvx2] {
            // The 12B on the CPU runs at ~1 token/s, and the 26B / 31B do not fit in memory next to a second copy
            // (HIP loads them on Vulkan anyway): Vulkan only.
            let big = ["12b", "26B", "27b", "31B"].iter().any(|n| file.contains(n));
            if big && backend != BackendKind::Vulkan {
                continue;
            }
            let Ok(mut eng) = NativeEngine::load(
                &path,
                EngineOptions {
                    backend,
                    max_ctx: 4096,
                    kv_pages: 320,
                },
            ) else {
                continue;
            };
            let mk = |p: String, n: usize| GenRequest {
                prompt: p.into(),
                parse_special: true,
                max_tokens: n,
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
            };
            let r = eng.generate(&mk(prompt.to_string(), 8), |_, _| true).unwrap();
            assert!(r.text.contains("Paris"), "{file} on {backend:?}: {:?}", r.text);
            if file.contains("gemma-3-4b") && backend != BackendKind::CpuAvx2 {
                let long = format!("Counting: {},", (1..=450).map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
                eng.clear_kv();
                let r = eng.generate(&mk(long, 12), |_, _| true).unwrap();
                assert!(
                    r.text.trim_start().starts_with("451, 452"),
                    "{file} on {backend:?} long: {:?}",
                    r.text
                );
            }
        }
    }
}

/// Qwen3-MoE (experts partly in host memory on a 12 GB card): batched slots and prompt-lookup drafts must give
/// the greedy text of plain single-sequence decoding. One engine only: the model is large. Skips when absent.
#[test]
fn qwen3moe_slots_and_lookup_match_plain() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_MOE_MODEL").unwrap_or_else(|_| format!("{home}/models/Qwen3-30B-A3B-Q4_K_M.gguf"));
    if !std::path::Path::new(&model).exists() {
        eprintln!("skipping: {model} not found");
        return;
    }
    let mut eng = NativeEngine::load(
        &model,
        EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 2048,
            kv_pages: 192,
        },
    )
    .unwrap();
    let mk = |p: &str| GenRequest {
        prompt: p.to_string().into(),
        parse_special: true,
        max_tokens: 24,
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
    };
    let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let prompts = [
        chat("List the first five prime numbers."),
        chat("Repeat exactly: alpha beta gamma delta alpha beta gamma delta alpha beta gamma"),
        chat("What is the capital of Italy? One word."),
    ];
    eng.set_prompt_lookup(false);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            eng.clear_kv();
            eng.generate(&mk(p), |_, _| true).unwrap().tokens
        })
        .collect();
    // Prompt lookup on (verify batches of 2-4 tokens).
    eng.set_prompt_lookup(true);
    for (p, w) in prompts.iter().zip(&want) {
        eng.clear_kv();
        let got = eng.generate(&mk(p), |_, _| true).unwrap();
        assert_eq!(&got.tokens, w, "lookup changed the output");
    }
    // Three concurrent slots.
    eng.clear_kv();
    let mut slots: Vec<_> = prompts.iter().map(|p| eng.open_slot(mk(p)).unwrap()).collect();
    while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
    for (s, w) in slots.into_iter().zip(&want) {
        assert_eq!(&eng.close_slot(s).tokens, w, "slot differs from solo decoding");
    }
}

/// A dense model with part of every FFN on the CPU (`fit::CpuSplit`) must give the text it gives from VRAM: alone,
/// with prompt-lookup drafts and in slots, where the GPU reads the host-memory part. One model per decode path (Gemma 4
/// steps through the batched one). Skips absent models.
#[test]
fn cpu_split_matches_vram() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::fit::CpuSplit;
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let mk = |p: &str| GenRequest {
        prompt: p.to_string().into(),
        parse_special: true,
        max_tokens: 20,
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
    };
    // Continuations without close calls, which the rounding of another kernel could tip over.
    let prompts = [
        "Counting: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,",
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta",
        "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, Monday, Tuesday,",
    ];
    for (name, split) in [
        ("Qwen3-1.7B-Q4_K_M.gguf", CpuSplit { host: 2560, pcie: 768 }),
        ("Qwen3-1.7B-Q4_K_M.gguf", CpuSplit { host: 256, pcie: 0 }),
        ("gemma-4-E4B-it-Q4_K_M.gguf", CpuSplit { host: 3072, pcie: 1024 }),
    ] {
        let model = format!("{home}/models/{name}");
        if !std::path::Path::new(&model).exists() {
            eprintln!("skipping: {model} not found");
            continue;
        }
        let load = |split: Option<CpuSplit>| {
            crate::vk_exec::TEST_CPU_SPLIT.set(split);
            let e = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: BackendKind::Vulkan,
                    max_ctx: 2048,
                    kv_pages: 192,
                },
            );
            crate::vk_exec::TEST_CPU_SPLIT.set(None);
            e.unwrap()
        };
        let solo = |eng: &mut NativeEngine| -> Vec<Vec<u32>> {
            prompts
                .iter()
                .map(|p| {
                    eng.clear_kv();
                    eng.generate(&mk(p), |_, _| true).unwrap().tokens
                })
                .collect()
        };
        let mut eng = load(None);
        eng.set_prompt_lookup(false);
        let want = solo(&mut eng);
        drop(eng);
        let mut eng = load(Some(split));
        for lookup in [false, true] {
            eng.set_prompt_lookup(lookup);
            assert_eq!(solo(&mut eng), want, "{name} {split:?} lookup={lookup}");
        }
        eng.clear_kv();
        let mut slots: Vec<_> = prompts.iter().map(|p| eng.open_slot(mk(p)).unwrap()).collect();
        while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
        for (s, w) in slots.into_iter().zip(&want) {
            assert_eq!(&eng.close_slot(s).tokens, w, "{name} {split:?} slot");
        }
    }
}

/// Greedy output with prompt lookup on and off must be identical on a hybrid model with a long
/// repetitive prompt (rollback of recurrent state after rejected drafts).
#[test]
fn prompt_lookup_lossless_on_hybrid_repetitive_prompt() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
    if !std::path::Path::new(&model).exists() {
        return;
    }
    let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
        BackendKind::Hip
    } else {
        BackendKind::Vulkan
    };
    let opts = EngineOptions {
        backend,
        max_ctx: 2048,
        kv_pages: 160,
    };
    let base = "The quick brown fox jumps over the lazy dog. ".repeat(40);
    let req = GenRequest {
        prompt: (base + "Count from one to ten: one two three. Now continue counting:").into(),
        parse_special: false,
        max_tokens: 24,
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
    };
    let mut eng = NativeEngine::load(&model, opts).unwrap();
    eng.set_prompt_lookup(false);
    let plain = eng.generate(&req, |_, _| true).unwrap();
    eng.clear_kv();
    eng.set_prompt_lookup(true);
    let spec = eng.generate(&req, |_, _| true).unwrap();
    eprintln!("drafted {} accepted {}", spec.timings.mtp_drafted, spec.timings.mtp_accepted);
    assert_eq!(plain.text, spec.text);
    assert_eq!(plain.tokens, spec.tokens);
}

/// Hybrid multi-slot decoding: three sequences of different lengths, the third opened while
/// the others are mid-decode, must each produce the tokens of their solo `generate` run.
#[test]
fn hybrid_multi_slot_matches_solo_generate() {
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/LFM2.5-2.6B-Q4_K_M.gguf"));
    let prompts = [
        "Write the first five prime numbers separated by commas:".to_string(),
        "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is".to_string(),
        "Once upon a time ".repeat(30) + "there was a",
    ];
    multi_slot_matches_solo(&model, &prompts, 2048, 256);
}

#[test]
#[ignore = "requires an exclusive Vulkan GPU and OCAK_QWEN4_TEST_MODEL with MTP"]
fn qwen4_slot_mtp_matches_plain_and_streams() {
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model = std::env::var("OCAK_QWEN4_TEST_MODEL").expect("set OCAK_QWEN4_TEST_MODEL");
    let mut engine = NativeEngine::load(
        &model,
        EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: 4096,
            kv_pages: 512,
        },
    )
    .unwrap();
    engine.set_prompt_lookup(false);
    assert!(engine.native_mtp && super::slot_mtp_enabled());
    for (temp, cancel) in [(0.0, false), (0.7, false), (0.0, true)] {
        let mut run = |enabled| {
            engine.clear_kv();
            engine.native_mtp = enabled;
            let req = GenRequest {
                prompt: "<|im_start|>user\nCount from 1 to 100.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".into(),
                parse_special: true,
                max_tokens: 96,
                sampler: SamplerParams {
                    temperature: temp,
                    seed: 1234,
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
            let mut slot = engine.open_slot(req).unwrap();
            let mut text = String::new();
            let mut count = 0;
            while !slot.done {
                engine
                    .step_slots(std::slice::from_mut(&mut slot), |_, _, p| {
                        text.push_str(p);
                        count += 1;
                        !cancel || count < 7
                    })
                    .unwrap();
            }
            let r = engine.close_slot(slot);
            assert_eq!(matches!(r.finish_reason, super::FinishReason::Cancelled), cancel);
            assert_eq!(r.text, text);
            assert_eq!(r.timings.mtp_drafted > 0, enabled);
            r.tokens
        };
        let reference = run(false);
        assert_eq!(run(true), reference);
    }
}

#[test]
#[ignore = "requires an exclusive Vulkan GPU and OCAK_QWEN4_TEST_MODEL"]
fn qwen4_slot_mtp_concurrency_parity() {
    let model = std::env::var("OCAK_QWEN4_TEST_MODEL").expect("set OCAK_QWEN4_TEST_MODEL");
    let prompts: Vec<_> = (1..=8)
        .map(|i| format!("<|im_start|>user\nCount from {i} to 100.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        .collect();
    for n in [2, 4, 8] {
        multi_slot_matches_solo(&model, &prompts[..n], 4096, 2048);
    }
}

/// Qwen4 (`qwen4exp`) slots through the engine (`open_slot` / `step_slots`, as the server runs concurrent requests)
/// must produce the tokens of solo runs. Needs `OCAK_QWEN4_TEST_MODEL`.
#[test]
#[ignore = "needs a Qwen4 GGUF"]
fn qwen4_multi_slot_matches_solo_generate() {
    let Ok(model) = std::env::var("OCAK_QWEN4_TEST_MODEL") else {
        return;
    };
    let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let prompts = [chat("Count to 2."), chat("Count to 3."), chat("Count to 4.")];
    multi_slot_matches_solo(&model, &prompts, 4096, 512);
}

/// Like the server with a request arriving while another streams: the second prompt is evaluated in chunks between
/// the first slot's decode steps (`begin_slot_chunked` / `advance_prefill`); both must match their solo runs.
#[test]
#[ignore = "needs a Qwen4 GGUF"]
fn qwen4_chunked_slot_matches_solo_generate() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let Ok(model) = std::env::var("OCAK_QWEN4_TEST_MODEL") else {
        return;
    };
    let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let prompts = [chat("Count to 2."), chat("Count to 4."), chat("Count to 3.")];
    let mk = |p: &str| GenRequest {
        prompt: p.to_string().into(),
        parse_special: true,
        max_tokens: 24,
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
    };
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 4096,
        kv_pages: 512,
    };
    let mut eng = NativeEngine::load(&model, opts).unwrap();
    eng.set_prompt_lookup(false);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            eng.clear_kv();
            eng.generate(&mk(p), |_, _| true).unwrap().tokens
        })
        .collect();
    eng.clear_kv();
    // Two slots decode together while the third prompt is evaluated in chunks between their steps.
    let mut live = vec![eng.open_slot(mk(&prompts[0])).unwrap(), eng.open_slot(mk(&prompts[1])).unwrap()];
    let mut ids = vec![0usize, 1];
    let mut pending = Some(eng.begin_slot_chunked(mk(&prompts[2])).unwrap());
    let mut got: Vec<Option<Vec<u32>>> = vec![None, None, None];
    while !live.is_empty() || pending.is_some() {
        if !live.is_empty() {
            let fin = eng.step_slots(&mut live, |_, _, _| true).unwrap();
            for i in (0..fin.len()).rev() {
                if fin[i] {
                    got[ids.remove(i)] = Some(eng.close_slot(live.remove(i)).tokens);
                }
            }
        }
        if let Some(mut p) = pending.take() {
            if eng.advance_prefill(&mut p, 4).unwrap() {
                live.push(eng.finish_slot(p).unwrap());
                ids.push(2);
            } else {
                pending = Some(p);
            }
        }
    }
    for (i, w) in want.iter().enumerate() {
        assert_eq!(got[i].as_ref(), Some(w), "slot {i} differs from its solo run");
    }
}

/// Gemma 4 decodes several slots as one batch through its batched layer loop: prompts past the
/// sliding window (512 on E2B/E4B) and long enough for split-K attention must still match solo runs.
#[test]
fn gemma4_multi_slot_matches_solo_generate() {
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_GEMMA4_MODEL").unwrap_or_else(|_| format!("{home}/models/gemma-4-E4B-it-Q4_K_M.gguf"));
    let facts: String = (1..=120).map(|i| format!("Item {i} costs {} coins. ", i * 7 % 50 + 3)).collect();
    // Six slots: the 26B-A4B's 8 experts per token exceed one expert-cache lookup (32 ids) past four.
    let prompts = [
        "Write the first five prime numbers separated by commas:".to_string(),
        format!("{facts}\nQuestion: how much does item 17 cost? Answer:"),
        "List three colors of the rainbow:".to_string(),
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n".to_string(),
        "The three largest planets of the solar system are".to_string(),
        "Once upon a time ".repeat(150) + "there was a",
    ];
    multi_slot_matches_solo(&model, &prompts, 4096, 1024);
}

/// A single-request run handed over to a slot after any number of tokens (drafts in flight, stop strings, a second
/// slot joining) must give the tokens and the streamed text of an uninterrupted run, and leave a reusable prefix.
/// `OCAK_TEST_HANDOVER_MODEL` picks another model, e.g. one with a DFlash drafter.
#[test]
fn hand_over_to_slot_matches_uninterrupted_run() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, Generated, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let models = match std::env::var("OCAK_TEST_HANDOVER_MODEL") {
        Ok(m) => vec![m],
        // Plain KV pages, and a sliding-window ring.
        // A hybrid model too: its recurrent state moves along.
        Err(_) => ["Qwen3-1.7B-Q4_K_M.gguf", "gemma-3-4b-it-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"]
            .iter()
            .map(|f| format!("{home}/models/{f}"))
            .collect(),
    };
    for model in models.iter().filter(|m| std::path::Path::new(m.as_str()).exists()) {
        let mut eng = NativeEngine::load(
            model,
            EngineOptions {
                backend: BackendKind::Vulkan,
                max_ctx: 4096,
                kv_pages: 256,
            },
        )
        .unwrap();
        eng.set_prompt_lookup(true);
        let mk = |p: &str, temperature: f32, stop: &[&str]| GenRequest {
            prompt: p.to_string().into(),
            parse_special: false,
            max_tokens: 64,
            sampler: SamplerParams {
                temperature,
                seed: 7,
                ..Default::default()
            },
            stop: stop.iter().map(|s| s.to_string()).collect(),
            json_mode: false,
            json_schema: None,
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
        };
        let list: String = (1..=120).map(|i| format!("Item {i} costs {} coins.\n", i * 7 % 50 + 3)).collect();
        let cases = [
            mk(&list, 0.0, &[]),
            mk(&list, 0.8, &[]),
            GenRequest {
                logprobs: Some(2),
                ..mk(&list, 0.0, &[])
            },
            mk("def fibonacci(n):\n    \"\"\"Return the n-th number.\"\"\"\n", 0.0, &["return"]),
        ];
        for (c, req) in cases.iter().enumerate() {
            eng.clear_kv();
            let want = eng.generate(req, |_, _| true).unwrap();
            for after in [1usize, 2, 5, 16, 40] {
                eng.clear_kv();
                let streamed = std::cell::RefCell::new(String::new());
                let calls = std::cell::Cell::new(0usize);
                let g = eng
                    .generate_yielding(
                        req,
                        |_, p, _| {
                            streamed.borrow_mut().push_str(p);
                            calls.set(calls.get() + 1);
                            true
                        },
                        &|| calls.get() >= after,
                    )
                    .unwrap();
                let got = match g {
                    Generated::Done(r) => r,
                    Generated::Slot(s) => {
                        let mut slots = vec![*s];
                        while !eng
                            .step_slots(&mut slots, |_, _, p| {
                                streamed.borrow_mut().push_str(p);
                                true
                            })
                            .unwrap()[0]
                        {}
                        eng.close_slot(slots.remove(0))
                    }
                };
                let at = format!("{model}, case {c}, after {after}");
                assert_eq!(got.tokens, want.tokens, "tokens: {at}");
                let ids = |r: &super::GenResult| r.logprobs.iter().map(|l| l.token).collect::<Vec<_>>();
                assert_eq!(ids(&got), ids(&want), "log-probabilities: {at}");
                assert_eq!(got.text, want.text, "text: {at}");
                assert_eq!(*streamed.borrow(), want.text, "streamed: {at}");
                assert_eq!(got.finish_reason, want.finish_reason, "finish: {at}");
                assert_eq!(got.stop_sequence, want.stop_sequence, "stop: {at}");
            }
        }
        // Back and forth: a few steps in a slot, then on the single-request path again, where the model drafts there.
        let mut back = 0;
        for req in &cases {
            eng.clear_kv();
            let want = eng.generate(req, |_, _| true).unwrap();
            eng.clear_kv();
            let streamed = std::cell::RefCell::new(String::new());
            let calls = std::cell::Cell::new(0usize);
            let mut on = |_: u32, p: &str, _: &[super::TokenLogprob]| {
                streamed.borrow_mut().push_str(p);
                calls.set(calls.get() + 1);
                true
            };
            let mut g = eng.generate_yielding(req, &mut on, &|| calls.get() >= 6).unwrap();
            let got = loop {
                let s = match g {
                    Generated::Done(r) => break r,
                    Generated::Slot(s) => *s,
                };
                let mut slots = vec![s];
                let mut done = false;
                for _ in 0..4 {
                    done = eng.step_slots(&mut slots, |_, t, p| on(t, p, &[])).unwrap()[0];
                    if done {
                        break;
                    }
                }
                let s = slots.remove(0);
                if done || !eng.can_resume_solo(&s, req) {
                    let mut slots = vec![s];
                    while !eng.step_slots(&mut slots, |_, t, p| on(t, p, &[])).unwrap()[0] {}
                    break eng.close_slot(slots.remove(0));
                }
                back += 1;
                let until = calls.get() + 9;
                g = eng.resume_solo(s, req, &mut on, &|| calls.get() >= until).unwrap();
            };
            assert_eq!(got.tokens, want.tokens, "{model}: tokens after going back and forth");
            assert_eq!(got.text, want.text, "{model}: text after going back and forth");
            assert_eq!(
                got.logprobs.len(),
                want.logprobs.len(),
                "{model}: log-probabilities after going back and forth"
            );
            assert_eq!(*streamed.borrow(), want.text, "{model}: streamed text after going back and forth");
        }
        eprintln!("{model}: {back} returns to the single-request path");
        // The next turn reuses what the handed-over sequence left behind, as after an uninterrupted run.
        eng.clear_kv();
        let next = mk(&format!("{list}{}", eng.generate(&cases[0], |_, _| true).unwrap().text), 0.0, &[]);
        let want = eng.generate(&next, |_, _| true).unwrap();
        eng.clear_kv();
        let Generated::Slot(first) = eng.generate_yielding(&cases[0], |_, _, _| true, &|| true).unwrap() else {
            panic!("did not yield");
        };
        let mut slots = vec![*first, eng.open_slot(mk("Once upon a time", 0.0, &[])).unwrap()];
        while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|&d| d) {}
        for s in slots {
            eng.close_slot(s);
        }
        let got = eng.generate(&next, |_, _| true).unwrap();
        eprintln!("{model}: next turn reuses {} tokens", got.timings.cache_n);
        assert_eq!(got.timings.cache_n, want.timings.cache_n, "{model}: prefix reuse after a hand-over");
        assert_eq!(got.tokens, want.tokens, "{model}: turn after a hand-over");
    }
}

/// Sequences of different lengths, the last opened while the others are mid-decode, stepped
/// together with `step_slots`: each must produce the tokens of its solo `generate` run.
fn multi_slot_matches_solo(model: &str, prompts: &[String], max_ctx: usize, kv_pages: usize) {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    if !std::path::Path::new(model).exists() {
        return;
    }
    let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
        BackendKind::Hip
    } else {
        BackendKind::Vulkan
    };
    let opts = EngineOptions {
        backend,
        max_ctx,
        kv_pages,
    };
    let mk = |p: &str| GenRequest {
        prompt: p.to_string().into(),
        parse_special: p.contains("<|im_start|>"),
        max_tokens: 24,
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
    };
    let mut solo = NativeEngine::load(model, opts.clone()).unwrap();
    solo.set_prompt_lookup(false);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            solo.clear_kv();
            solo.generate(&mk(p), |_, _| true).unwrap().tokens
        })
        .collect();
    let solo_backend = solo.backend_name().to_string();
    drop(solo);
    // Freed VRAM shows up late: a HIP load right after the solo engine may fall back to Vulkan, whose
    // greedy text can differ from HIP's. Reload until both runs use the same backend.
    let mut eng = NativeEngine::load(model, opts.clone()).unwrap();
    for _ in 0..5 {
        if eng.backend_name() == solo_backend {
            break;
        }
        drop(eng);
        std::thread::sleep(std::time::Duration::from_secs(2));
        eng = NativeEngine::load(model, opts.clone()).unwrap();
    }
    assert_eq!(eng.backend_name(), solo_backend, "slot engine loaded on another backend");
    assert!(eng.supports_multi_slot(), "multi-slot should be supported");
    let mut last = prompts.len() - 1;
    let mut slots = Vec::new();
    for (i, p) in prompts[..last].iter().enumerate() {
        match eng.open_slot(mk(p)) {
            Ok(s) => slots.push(s),
            // No device memory for another sequence (large models): fewer slots, the last one opened mid-decode.
            Err(super::EngineError::SlotsBusy) if i >= 2 => {
                eprintln!("{i} slots fit");
                last = i - 1;
                let s = slots.pop().unwrap();
                eng.close_slot(s);
                break;
            }
            Err(e) => panic!("slot {i}: {e}"),
        }
    }
    let mut order: Vec<usize> = (0..last).collect();
    let mut done: Vec<Option<Vec<u32>>> = vec![None; prompts.len()];
    let mut steps = 0;
    while !slots.is_empty() {
        let fin = eng.step_slots(&mut slots, |_, _, _| true).unwrap();
        steps += 1;
        if steps == 6 {
            slots.push(eng.open_slot(mk(&prompts[last])).unwrap());
            order.push(last);
            continue;
        }
        for i in (0..fin.len()).rev() {
            if fin[i] {
                let id = order.remove(i);
                let r = eng.close_slot(slots.remove(i));
                done[id] = Some(r.tokens);
            }
        }
    }
    for (i, w) in want.iter().enumerate().take(last + 1) {
        assert_eq!(done[i].as_ref().unwrap(), w, "slot {i} differs from solo generate");
    }
}

/// Aggregate decode throughput of N concurrent hybrid slots (manual benchmark).
#[test]
#[ignore = "benchmark"]
fn hybrid_multi_slot_throughput() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_HYBRID_MODEL").unwrap_or_else(|_| format!("{home}/models/Qwen3.5-4B-Q4_K_M.gguf"));
    let backend = if std::env::var("OCAK_TEST_HIP").is_ok() {
        BackendKind::Hip
    } else {
        BackendKind::Vulkan
    };
    let mut eng = NativeEngine::load(
        &model,
        EngineOptions {
            backend,
            max_ctx: 2048,
            kv_pages: 512,
        },
    )
    .unwrap();
    // OCAK_TEST_SLOTS=4 (or 1,4,8) picks the slot counts; default 1, 2, 4, 8.
    let counts: Vec<usize> = std::env::var("OCAK_TEST_SLOTS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4, 8]);
    for n in counts {
        let mut slots: Vec<_> = (0..n)
            .map(|i| {
                eng.open_slot(GenRequest {
                    prompt: format!("Story number {i}: once upon a time").into(),
                    parse_special: false,
                    max_tokens: 96,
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
                })
                .unwrap()
            })
            .collect();
        let t = std::time::Instant::now();
        let mut total = 0usize;
        while !slots.is_empty() {
            let fin = eng.step_slots(&mut slots, |_, _, _| true).unwrap();
            for i in (0..fin.len()).rev() {
                if fin[i] {
                    total += eng.close_slot(slots.remove(i)).tokens.len();
                }
            }
        }
        eprintln!("slots={n}: {:.1} tok/s aggregate", total as f64 / t.elapsed().as_secs_f64());
    }
}

/// Prints the derived expert-offload count for the local MoE models (no GPU needed).
#[test]
#[ignore = "manual: needs MoE models in ~/models"]
fn n_cpu_moe_derivation_report() {
    use super::{choose_n_cpu_moe, vram_total_free, BackendKind};
    let home = std::env::var("HOME").unwrap_or_default();
    for m in ["Xing4.0-29B-A4B-IQ3_XXS", "Xing4.0-29B-A4B-IQ3_M", "Inkling-2-Mini-UD-Q4_K_XL"] {
        let p = format!("{home}/models/{m}.gguf");
        let Ok(g) = ocak_gguf::GgufFile::open(&p) else { continue };
        let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
        let free = vram_total_free(BackendKind::Hip);
        eprintln!(
            "{m}: free {:?} MiB -> {} (default {})",
            free.map(|f| f >> 20),
            choose_n_cpu_moe(&g, &cfg.arch, BackendKind::Hip, free, false),
            choose_n_cpu_moe(&g, &cfg.arch, BackendKind::Hip, None, false)
        );
        for gib in [8u64, 10, 11, 16, 20, 24] {
            eprintln!(
                "  with {gib} GiB free -> {}",
                choose_n_cpu_moe(&g, &cfg.arch, BackendKind::Hip, Some(gib << 30), false)
            );
        }
    }
}

/// `eval_all_logits` (whole chunks at once) against the normal prefill, which runs the same kernels, and against
/// `eval_at_depths` (one token at a time), whose other kernels round differently: single logits can be a few units
/// apart there where the model is certain of the next token, so that part checks the top token and the mean NLL.
#[cfg(feature = "vulkan")]
fn all_logits_match_single_steps(model: &str) {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, NativeEngine};
    if !std::path::Path::new(model).exists() {
        eprintln!("skipping: {model} not found");
        return;
    }
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 2048,
        kv_pages: 256,
    };
    let mut eng = NativeEngine::load_with_draft(model, opts, crate::DraftChoice::Off).unwrap();
    let text = "The library opened in 1931, when the town still had two mills and a ferry. Its first keeper, a retired \
                sailor, sorted the books by the colour of their spines. Kütüphane bugün hâlâ açık; öğrenciler sınavlardan \
                önce burada çalışır. for i in range(10): print(i * i) # squares\n"
        .repeat(12);
    let tokens = eng.tokenizer.encode(&text, true, false);
    assert!(tokens.len() > 700, "{} tokens do not reach past the sliding window", tokens.len());
    let top = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    let nll = |l: &[f32], t: u32| {
        let max = l.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
        let sum: f64 = l.iter().map(|&v| (v as f64 - max).exp()).sum();
        max + sum.ln() - l[t as usize] as f64
    };
    let mut want: Vec<Vec<f32>> = Vec::new();
    let t0 = std::time::Instant::now();
    eng.eval_at_depths(&tokens, &[0], tokens.len(), &mut |_, l| want.push(l.to_vec()))
        .unwrap();
    let single = t0.elapsed();
    let n = want.len();
    assert_eq!(n, tokens.len() - 1);
    let t0 = std::time::Instant::now();
    eng.eval_all_logits(&tokens, 0, &mut |_, _| {}).unwrap();
    let batched = t0.elapsed();
    eprintln!("{} tokens: one at a time {single:.2?}, batched {batched:.2?}", tokens.len());
    // 513: a last chunk of one row.
    for len in [300, 513, 700] {
        let prefill = eng.eval_logits(&tokens[..len]).unwrap();
        let mut last = Vec::new();
        eng.eval_all_logits(&tokens[..len], 0, &mut |_, l| last = l.to_vec()).unwrap();
        let diff = prefill.iter().zip(&last).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{len} tokens: max logit diff to the prefill {diff}");
        if eng.cfg.first_kv_reader() == eng.cfg.n_layer {
            assert!(diff < 1e-2);
        } else {
            // The prefill ran the layers that only read KV for its last token alone, with the single-token kernels.
            let t = top(&prefill) as u32;
            assert_eq!(t as usize, top(&last));
            assert!((nll(&prefill, t) - nll(&last, t)).abs() < 0.05);
        }
    }
    eng.eval_all_logits(&tokens[..20], 20, &mut |_, _| panic!("nothing to score"))
        .unwrap();
    eng.eval_all_logits(&[], 0, &mut |_, _| panic!("nothing to score")).unwrap();
    // From the start, and after a prefix that ends inside a page and a chunk.
    for from in [0, 333] {
        let mut next = from;
        let (mut same_top, mut max_diff, mut worst_nll, mut a_sum, mut b_sum) = (0, 0f32, 0f64, 0f64, 0f64);
        eng.eval_all_logits(&tokens, from, &mut |pos, l| {
            assert_eq!(pos, next);
            next += 1;
            let Some(w) = want.get(pos) else { return };
            same_top += usize::from(top(w) == top(l));
            max_diff = w.iter().zip(l).fold(max_diff, |m, (a, b)| m.max((a - b).abs()));
            let (a, b) = (nll(w, tokens[pos + 1]), nll(l, tokens[pos + 1]));
            worst_nll = worst_nll.max((a - b).abs());
            (a_sum, b_sum) = (a_sum + a, b_sum + b);
        })
        .unwrap();
        assert_eq!(next, tokens.len());
        let rows = n - from;
        let mean_diff = (a_sum - b_sum).abs() / rows as f64;
        eprintln!("from {from}: top-1 {same_top}/{rows}, max logit diff {max_diff}, max NLL diff {worst_nll}, mean NLL diff {mean_diff}");
        assert!(same_top * 100 >= rows * 98);
        assert!(mean_diff < 1e-2);
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn all_logits_match_single_steps_gemma4() {
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_GEMMA4_MODEL").unwrap_or_else(|_| format!("{home}/models/gemma-4-E4B-it-Q4_K_M.gguf"));
    all_logits_match_single_steps(&model);
}

#[cfg(feature = "vulkan")]
#[test]
fn all_logits_match_single_steps_deltanet() {
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_SCORE_MODEL").unwrap_or_else(|_| format!("{home}/models/Qwen3.5-4B-Q4_K_M.gguf"));
    all_logits_match_single_steps(&model);
}

/// Two replies in one step, each with drafts of the model's own head, are the ones that come out without drafts.
#[test]
#[cfg(feature = "vulkan")]
fn drafts_of_two_slots_keep_their_replies() {
    let _gpu = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine};
    use crate::sampler::SamplerParams;
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("OCAK_TEST_SLOT_DRAFT_MODEL").unwrap_or(format!("{home}/models/RVN-IQ2_S-mtp.gguf"));
    if !std::path::Path::new(&model).exists() {
        return;
    }
    let opts = EngineOptions {
        backend: BackendKind::Vulkan,
        max_ctx: 2048,
        kv_pages: 256,
    };
    let mut eng = NativeEngine::load(&model, opts).unwrap();
    let mk = |p: &str, temperature: f32, max_tokens: usize| GenRequest {
        prompt: p.to_string().into(),
        parse_special: false,
        max_tokens,
        sampler: SamplerParams {
            temperature,
            seed: 7,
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
    let reqs = [
        mk("def fibonacci(n):\n    \"\"\"Return the n-th number.\"\"\"\n", 0.0, 80),
        mk("The history of the lighthouse began", 0.8, 61),
    ];
    let mut run = |drafts: &str| {
        std::env::set_var("OCAK_SLOTS_MTP", drafts);
        eng.clear_kv();
        let mut slots: Vec<_> = reqs.iter().map(|r| eng.open_slot(r.clone()).unwrap()).collect();
        while !eng.step_slots(&mut slots, |_, _, _| true).unwrap().iter().all(|d| *d) {}
        let out: Vec<_> = slots.into_iter().map(|s| eng.close_slot(s)).collect();
        std::env::remove_var("OCAK_SLOTS_MTP");
        out
    };
    let (plain, drafted) = (run("0"), run("1"));
    assert_eq!(plain.iter().map(|r| r.timings.mtp_drafted).sum::<usize>(), 0);
    for (p, d) in plain.iter().zip(&drafted) {
        assert_eq!(p.tokens, d.tokens);
        assert!(d.timings.mtp_accepted > 5, "{} accepted", d.timings.mtp_accepted);
    }
}

/// The words of `tiny_model`.
const TINY_WORDS: [&str; 8] = ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"];

/// A one-layer llama.
pub(super) fn tiny_model(more_words: &[&str]) -> Vec<u8> {
    fn string(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    let ints = [
        ("block_count", 1u32),
        ("context_length", 64),
        ("embedding_length", 8),
        ("feed_forward_length", 8),
        ("attention.head_count", 1),
    ];
    let words = [&TINY_WORDS, more_words].concat();
    let n = words.len() as u64;
    let tensors: [(&str, &[u64]); 12] = [
        ("token_embd.weight", &[8, n]),
        ("output_norm.weight", &[8]),
        ("output.weight", &[8, n]),
        ("blk.0.attn_norm.weight", &[8]),
        ("blk.0.attn_q.weight", &[8, 8]),
        ("blk.0.attn_k.weight", &[8, 8]),
        ("blk.0.attn_v.weight", &[8, 8]),
        ("blk.0.attn_output.weight", &[8, 8]),
        ("blk.0.ffn_norm.weight", &[8]),
        ("blk.0.ffn_gate.weight", &[8, 8]),
        ("blk.0.ffn_up.weight", &[8, 8]),
        ("blk.0.ffn_down.weight", &[8, 8]),
    ];
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((ints.len() as u64 + 5).to_le_bytes());
    for (k, v) in [("general.architecture", "llama"), ("tokenizer.ggml.model", "llama")] {
        string(&mut b, k);
        b.extend(8u32.to_le_bytes());
        string(&mut b, v);
    }
    for (k, v) in ints {
        string(&mut b, &format!("llama.{k}"));
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    string(&mut b, "llama.attention.layer_norm_rms_epsilon");
    b.extend(6u32.to_le_bytes());
    b.extend(1e-5f32.to_le_bytes());
    for (k, ty) in [("tokens", 8u32), ("scores", 6)] {
        string(&mut b, &format!("tokenizer.ggml.{k}"));
        b.extend(9u32.to_le_bytes());
        b.extend(ty.to_le_bytes());
        b.extend(n.to_le_bytes());
        for t in &words {
            match ty {
                8 => string(&mut b, t),
                _ => b.extend(0f32.to_le_bytes()),
            }
        }
    }
    let mut at = 0u64;
    for (name, ne) in tensors {
        string(&mut b, name);
        b.extend((ne.len() as u32).to_le_bytes());
        ne.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(0u32.to_le_bytes());
        b.extend(at.to_le_bytes());
        at += ne.iter().product::<u64>() * 4; // a multiple of 32
    }
    b.resize(b.len().next_multiple_of(32) + at as usize, 0);
    b
}

/// `OCAK_LINEAR_SNAPS` in the engine: a conversation changes, is parked for another one, comes back and changes again.
/// Wherever a prompt resumes, the model's state must be the one after the prompt's own tokens up to there.
#[test]
fn linear_snaps_follow_a_conversation_that_is_parked() {
    use super::{BackendKind, EngineOptions, LinearSnaps, NativeEngine};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    /// A state that tells which tokens led to it.
    fn state(tokens: &[u32]) -> Vec<u8> {
        let h = tokens.iter().fold(7u64, |h, &t| h.wrapping_mul(0x0100_0000_01b3) ^ u64::from(t));
        h.to_le_bytes().to_vec()
    }
    #[derive(Default)]
    struct States {
        live: Vec<u8>,
        parked: HashMap<usize, Vec<u8>>,
    }
    struct Fake(Arc<Mutex<States>>);
    impl Executor for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn forward(&mut self, _: u32, _: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
            unreachable!()
        }
        fn logits(&self) -> &[f32] {
            &[]
        }
        fn hidden(&self) -> &[f32] {
            &[]
        }
        fn supports_hybrid_slots(&self) -> bool {
            true
        }
        fn reset_recurrent(&mut self) -> Result<(), EngineError> {
            self.0.lock().unwrap().live = state(&[]);
            Ok(())
        }
        fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
            self.0.lock().unwrap().live = data.to_vec();
            Ok(true)
        }
        fn park_sequence(&mut self, id: usize, _: usize) -> Result<bool, EngineError> {
            let mut s = self.0.lock().unwrap();
            let live = s.live.clone();
            s.parked.insert(id, live);
            Ok(true)
        }
        fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
            let mut s = self.0.lock().unwrap();
            s.live = s.parked.remove(&id).unwrap();
            Ok(true)
        }
        fn drop_parked(&mut self, id: usize) {
            self.0.lock().unwrap().parked.remove(&id);
        }
    }
    /// Evaluates `prompt`, with a copy of the state every 1000 tokens, and returns where it resumed.
    fn turn(e: &mut NativeEngine, s: &Mutex<States>, prompt: &[u32]) -> usize {
        let (n, _) = e.match_prefix_for_prompt(prompt).unwrap();
        assert!(s.lock().unwrap().live == state(&prompt[..n]), "the state of other tokens at {n}");
        for at in (1000..prompt.len()).step_by(1000).filter(|&at| at > n) {
            e.linear_snaps.add(prompt, at, false, state(&prompt[..at]));
        }
        s.lock().unwrap().live = state(prompt);
        e.linear_cached = prompt.to_vec();
        n
    }
    let change = |c: &[u32], at: usize| {
        let mut c = c.to_vec();
        c[at] += 100_000;
        c
    };

    #[cfg(feature = "vulkan")]
    if !crate::gpu_mem::host_has_room(0) {
        return; // short of RAM, the engine drops what is parked
    }
    let path = std::env::temp_dir().join(format!("ocak-linear-snaps-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny_model(&[])).unwrap();
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 64,
        kv_pages: 8,
    };
    let mut e = NativeEngine::load(&path, opts).unwrap();
    let s = Arc::new(Mutex::new(States::default()));
    e.exec = Box::new(Fake(Arc::clone(&s)));
    e.cfg.arch = "qwen4exp".into();
    e.cfg.is_hybrid = true;
    e.rec_ok = false;
    e.linear_snaps = LinearSnaps::new(5);

    let chat: Vec<u32> = (0..6000).collect();
    let other: Vec<u32> = (50_000..55_500).collect();
    assert_eq!(turn(&mut e, &s, &chat), 0);
    let edited = change(&chat, 3500);
    assert_eq!(turn(&mut e, &s, &edited), 3000);
    assert_eq!(turn(&mut e, &s, &other), 0);
    assert_eq!(e.linear_snaps.resume_at(&edited, 5999), None, "they left with their conversation");
    // It comes back, with its states.
    let next = [&edited[..], &[7, 7, 7]].concat();
    assert_eq!(turn(&mut e, &s, &next), 6000);
    assert_eq!(turn(&mut e, &s, &change(&next, 2500)), 2000);
    // A parked conversation that changes in the middle is read from its start.
    assert_eq!(turn(&mut e, &s, &change(&other, 4200)), 0);
    drop(e);
    let _ = std::fs::remove_file(&path);
}

/// Copied passages next to an executor's own MTP head (Qwen4): prompt lookup drafts them, the reply stays the model's,
/// and the head gets the pairs of the passage, in order, before it drafts again.
#[test]
fn copied_passages_beside_a_native_mtp_head() {
    use super::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::sync::Arc;

    /// Says `reply` after any prompt. A hidden state is the position it belongs to.
    struct Fake {
        reply: Vec<u32>,
        live: usize,
        /// Where the last verify began.
        verified: usize,
        prompt: usize,
        logits: [f32; 8],
        hidden: [f32; 1],
        /// Positions of the hidden states in the head's slots.
        head: Vec<usize>,
        copies: Arc<AtomicUsize>,
    }
    impl Fake {
        fn after(&self, pos: usize) -> u32 {
            self.reply.get(pos + 1 - self.prompt).copied().unwrap_or(3)
        }
        fn pair(&mut self, h: &[f32], slot: usize) {
            self.head.truncate(slot);
            assert_eq!(self.head.len(), slot, "the head has a gap");
            let at = h[0] as usize;
            assert!(self.head.last().is_none_or(|&p| p + 1 == at), "the head missed a token before {at}");
            self.head.push(at);
        }
    }
    impl Executor for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn forward(&mut self, _: u32, pos: usize, _: &[u32], out: Out) -> Result<(), EngineError> {
            assert_eq!(pos, self.live, "evaluated on top of another state");
            self.live += 1;
            if out.logits {
                if self.prompt == 0 {
                    self.prompt = pos + 1;
                }
                self.logits = [0.0; 8];
                self.logits[self.after(pos) as usize] = 1.0;
            }
            self.hidden = [pos as f32];
            Ok(())
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
        fn hidden(&self) -> &[f32] {
            &self.hidden
        }
        fn native_mtp(&self) -> bool {
            true
        }
        fn copies_beside_self_drafts(&self) -> bool {
            true
        }
        fn mtp_draft(&mut self, h: Option<&[f32]>, _: u32, pos: usize) -> Result<u32, EngineError> {
            if let Some(h) = h {
                self.pair(h, pos);
            }
            Ok(3)
        }
        fn mtp_warm(&mut self, hs: &[Vec<f32>], _: &[u32], pos0: usize) -> Result<usize, EngineError> {
            for (i, h) in hs.iter().enumerate() {
                self.pair(h, pos0 + i);
            }
            Ok(hs.len())
        }
        fn forward_verify_argmax(
            &mut self,
            tokens: &[u32],
            pos0: usize,
            _: &[u32],
        ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
            assert_eq!(pos0, self.live, "verified on top of another state");
            (self.verified, self.live) = (pos0, pos0 + tokens.len());
            // Every verify takes as long, so copies pay.
            std::thread::sleep(std::time::Duration::from_millis(2));
            // The head drafts two tokens at most.
            self.copies.fetch_add((tokens.len() == 4) as usize, Relaxed);
            let at = pos0..self.live;
            Ok(Some((
                at.clone().map(|p| self.after(p)).collect(),
                at.map(|p| vec![p as f32]).collect(),
            )))
        }
        fn forward_verify2_argmax(
            &mut self,
            tokens: [u32; 2],
            pos0: usize,
            pt: &[u32],
        ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
            let (v, h) = self.forward_verify_argmax(&tokens, pos0, pt)?.unwrap();
            Ok(Some(([v[0], v[1]], [h[0].clone(), h[1].clone()])))
        }
        fn restore_recurrent(&mut self) -> Result<(), EngineError> {
            self.restore_recurrent_to(0)
        }
        fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
            self.live = self.verified + k + 1;
            Ok(())
        }
    }

    let words = |s: &str| -> Vec<u32> { s.bytes().map(|b| u32::from(b - b'a') + 3).collect() };
    let text = "abdcebacdaeebdcabceadbbecdaccbeadebcaadcbe";
    // Repeats the prompt's middle, goes its own way, and repeats again.
    let reply = [&text[4..30], "eeaddcaebbd", &text[10..38], "ddbba"].concat();
    let path = std::env::temp_dir().join(format!("ocak-mtp-copies-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny_model(&[])).unwrap();
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 64,
        kv_pages: 64,
    };
    let mut e = NativeEngine::load(&path, opts).unwrap();
    let copies = Arc::new(AtomicUsize::new(0));
    e.max_ctx = 1024;
    e.exec = Box::new(Fake {
        reply: words(&reply),
        live: 0,
        verified: 0,
        prompt: 0,
        logits: [0.0; 8],
        hidden: [0.0],
        head: Vec::new(),
        copies: Arc::clone(&copies),
    });
    e.native_mtp = true;
    e.prompt_lookup = true;
    e.verify_cap = 3;
    e.cfg.is_hybrid = true;
    e.rec_ok = false;
    let req = GenRequest {
        prompt: text.into(),
        parse_special: false,
        max_tokens: reply.len(),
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
    };
    let r = e.generate(&req, |_, _| true).unwrap();
    assert_eq!(r.tokens, words(&reply));
    let n = copies.load(Relaxed);
    assert!(n >= 4, "{n} copied drafts");
    drop(e);
    let _ = std::fs::remove_file(&path);
}

/// A Qwen4 turn that began in a slot is parked when it ends, and the next turn resumes from it. A shorter request beside
/// it does not take its place.
#[test]
fn qwen4_turn_that_began_in_a_slot_is_resumed() {
    use super::{park_max, ActiveSlot, BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
    use std::collections::HashMap;

    /// Its state is the list of tokens that led to it.
    #[derive(Default)]
    struct Fake {
        live: Vec<u32>,
        slots: HashMap<usize, Vec<u32>>,
        parked: HashMap<usize, Vec<u32>>,
    }
    impl Executor for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn forward(&mut self, token: u32, pos: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
            assert_eq!(pos, self.live.len(), "evaluated on top of another state");
            self.live.push(token);
            Ok(())
        }
        fn logits(&self) -> &[f32] {
            &[0.0; 8]
        }
        fn hidden(&self) -> &[f32] {
            &[]
        }
        fn supports_hybrid_slots(&self) -> bool {
            true
        }
        fn reset_recurrent(&mut self) -> Result<(), EngineError> {
            self.live.clear();
            Ok(())
        }
        fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
            self.slots.insert(id, Vec::new());
            Ok(true)
        }
        fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
            std::mem::swap(&mut self.live, self.slots.get_mut(&id).unwrap());
            Ok(())
        }
        fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
            self.slot_state_save(id)
        }
        fn slot_state_free(&mut self, id: usize) {
            self.slots.remove(&id);
        }
        fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
            assert_eq!(len, self.live.len());
            self.parked.insert(id, self.live.clone());
            Ok(true)
        }
        fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
            self.live = self.parked.remove(&id).unwrap();
            Ok(true)
        }
        fn drop_parked(&mut self, id: usize) {
            self.parked.remove(&id);
        }
    }
    fn open(e: &mut NativeEngine, prompt: &str) -> ActiveSlot {
        e.open_slot(GenRequest {
            prompt: prompt.into(),
            parse_special: false,
            max_tokens: 8,
            sampler: SamplerParams::default(),
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            forced_call: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            hiddens: None,
            call_tokens: None,
        })
        .unwrap()
    }
    fn close(e: &mut NativeEngine, mut slot: ActiveSlot) {
        slot.done = true;
        e.close_slot(slot);
    }

    #[cfg(feature = "vulkan")]
    if !crate::gpu_mem::host_has_room(0) {
        return; // short of RAM, the engine drops what is parked
    }
    let path = std::env::temp_dir().join(format!("ocak-slot-turn-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny_model(&[])).unwrap();
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 64,
        kv_pages: 1024,
    };
    let mut e = NativeEngine::load(&path, opts).unwrap();
    e.max_ctx = 4096;
    e.exec = Box::new(Fake::default());
    e.cfg.arch = "qwen4exp".into();
    e.cfg.is_hybrid = true;
    e.rec_ok = false;

    let chat = "ab".repeat(300);
    let title = "cd".repeat(200);
    let turn = open(&mut e, &chat);
    let side = open(&mut e, &title);
    let n = turn.prompt_len;
    assert_eq!((turn.cache_n, side.cache_n), (0, 0));
    close(&mut e, turn);
    close(&mut e, side);
    let next = open(&mut e, &(chat + "c"));
    assert_eq!(next.cache_n, n, "the next turn resumes from the whole previous one");
    close(&mut e, next);

    // Longer sequences in every place: a new one takes the oldest, the short request takes none.
    for i in 0..=park_max() {
        let long = open(&mut e, &("d".repeat(i + 1) + &"e".repeat(700)));
        close(&mut e, long);
    }
    let side = open(&mut e, &title);
    close(&mut e, side);
    assert_eq!(e.parked.len(), park_max());
    assert!(e.parked.iter().all(|p| p.len >= 700));
    drop(e);
    let _ = std::fs::remove_file(&path);
}
