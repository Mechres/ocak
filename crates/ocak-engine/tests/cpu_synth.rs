//! CPU executor checks on a synthetic tiny Qwen3-MoE model (F32 weights, built in memory): the batched prefill must
//! be bit-identical to the per-token path, and a PrismML-Hadamard-rotated copy of the weights (attention, router and
//! routed experts included) must give the same logits as the unrotated model.

use ocak_cpu::ops::hadamard_forward;
use ocak_engine::cpu_exec::CpuExec;
use ocak_engine::{Executor, ModelConfig, Out};
use ocak_gguf::GgufFile;
use std::sync::Arc;

const E: usize = 64; // n_embd
const HD: usize = 16;
const NH: usize = 4;
const NKV: usize = 2;
const NL: usize = 2;
const NEXP: usize = 4;
const NUSED: usize = 2;
const FF: usize = 32;
const V: usize = 40;
const BLOCK: usize = 32;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
    }
}

fn signs(width: usize) -> Vec<f32> {
    (0..width).map(|i| if (i * 7 + i / 3) % 5 < 2 { -1.0 } else { 1.0 }).collect()
}

struct T {
    name: String,
    dims: Vec<u64>, // ne[0] (input width) first
    data: Vec<f32>,
    rotate: bool, // listed in prism.hadamard.weight_names
}

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

enum Kv {
    Str(&'static str, String),
    U32(&'static str, u32),
    F32(&'static str, f32),
    Bool(&'static str, bool),
    Ints(&'static str, Vec<i32>),
    Strs(&'static str, Vec<String>),
}

fn write_gguf(path: &std::path::Path, kvs: &[Kv], tensors: &[T]) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        match kv {
            Kv::Str(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut b, v);
            }
            Kv::U32(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&4u32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::F32(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&6u32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Bool(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&7u32.to_le_bytes());
                b.push(u8::from(*v));
            }
            Kv::Ints(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&5u32.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            Kv::Strs(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&8u32.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for s in v {
                    push_str(&mut b, s);
                }
            }
        }
    }
    let mut off = 0u64;
    for t in tensors {
        push_str(&mut b, &t.name);
        b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&off.to_le_bytes());
        off += (t.data.len() as u64 * 4).div_ceil(32) * 32;
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for t in tensors {
        let start = b.len();
        for v in &t.data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        while (b.len() - start) % 32 != 0 {
            b.push(0);
        }
    }
    std::fs::write(path, b).unwrap();
}

fn tensors() -> Vec<T> {
    let mut r = Rng(0x9E3779B97F4A7C15);
    let mut mat = |name: String, dims: &[u64], rotate: bool| {
        let n: u64 = dims.iter().product();
        T {
            name,
            dims: dims.to_vec(),
            data: (0..n).map(|_| r.next()).collect(),
            rotate,
        }
    };
    let ones = |name: String, n: usize| T {
        name,
        dims: vec![n as u64],
        data: vec![1.0; n],
        rotate: false,
    };
    let (e, hd) = (E as u64, HD as u64);
    let mut v = vec![mat("token_embd.weight".into(), &[e, V as u64], false)];
    for l in 0..NL {
        let p = |s: &str| format!("blk.{l}.{s}");
        v.push(ones(p("attn_norm.weight"), E));
        v.push(mat(p("attn_q.weight"), &[e, hd * NH as u64], true));
        v.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64], true));
        v.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64], true));
        v.push(mat(p("attn_output.weight"), &[hd * NH as u64, e], true));
        v.push(ones(p("attn_q_norm.weight"), HD));
        v.push(ones(p("attn_k_norm.weight"), HD));
        v.push(ones(p("ffn_norm.weight"), E));
        v.push(mat(p("ffn_gate_inp.weight"), &[e, NEXP as u64], true));
        v.push(mat(p("ffn_gate_exps.weight"), &[e, FF as u64, NEXP as u64], true));
        v.push(mat(p("ffn_up_exps.weight"), &[e, FF as u64, NEXP as u64], true));
        v.push(mat(p("ffn_down_exps.weight"), &[FF as u64, e, NEXP as u64], true));
    }
    v.push(ones("output_norm.weight".into(), E));
    v.push(mat("output.weight".into(), &[e, V as u64], true));
    v
}

fn build(path: &std::path::Path, rotated: bool) {
    let mut ts = tensors();
    let mut kvs = vec![
        Kv::Str("general.architecture", "qwen3moe".into()),
        Kv::U32("qwen3moe.block_count", NL as u32),
        Kv::U32("qwen3moe.embedding_length", E as u32),
        Kv::U32("qwen3moe.attention.head_count", NH as u32),
        Kv::U32("qwen3moe.attention.head_count_kv", NKV as u32),
        Kv::U32("qwen3moe.attention.key_length", HD as u32),
        Kv::U32("qwen3moe.feed_forward_length", (FF * NUSED) as u32),
        Kv::U32("qwen3moe.expert_count", NEXP as u32),
        Kv::U32("qwen3moe.expert_used_count", NUSED as u32),
        Kv::U32("qwen3moe.expert_feed_forward_length", FF as u32),
        Kv::U32("qwen3moe.context_length", 256),
        Kv::F32("qwen3moe.rope.freq_base", 10000.0),
        Kv::F32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    if rotated {
        // Offline rotation of every listed matrix: W' = H(signs * W) per row, so that W' * H(signs * x) = W * x.
        let mut names = Vec::new();
        for t in ts.iter_mut().filter(|t| t.rotate) {
            let k = t.dims[0] as usize;
            let s = signs(k);
            for row in t.data.chunks_exact_mut(k) {
                hadamard_forward(row, Some(&s), BLOCK);
            }
            names.push(t.name.clone());
        }
        let widths = [E, FF];
        let values: Vec<i32> = widths.iter().flat_map(|&w| signs(w).into_iter().map(|x| x as i32)).collect();
        kvs.push(Kv::U32("prism.hadamard.version", 1));
        kvs.push(Kv::U32("prism.hadamard.block_size", BLOCK as u32));
        kvs.push(Kv::Str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard".into()));
        kvs.push(Kv::Str("prism.hadamard.axis", "input-last-dimension".into()));
        kvs.push(Kv::Str("prism.hadamard.sign_mode", "explicit".into()));
        kvs.push(Kv::Ints("prism.hadamard.sign_widths", widths.iter().map(|&w| w as i32).collect()));
        kvs.push(Kv::Ints("prism.hadamard.sign_values", values));
        kvs.push(Kv::Strs("prism.hadamard.weight_names", names));
    }
    write_gguf(path, &kvs, &ts);
}

fn exec(tag: &str, rotated: bool) -> CpuExec {
    let path = std::env::temp_dir().join(format!("ocak-cpu-synth-{tag}-{}.gguf", std::process::id()));
    build(&path, rotated);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.hadamard.is_some(), rotated);
    let ex = CpuExec::new(g, cfg, 4).unwrap();
    let _ = std::fs::remove_file(&path);
    ex
}

const PT: [u32; 4] = [0, 1, 2, 3];

fn tokens() -> Vec<u32> {
    (0..21).map(|i| (i * 11 + 3) % V as u32).collect() // crosses a KV page boundary
}

fn logits_per_token(ex: &mut CpuExec) -> Vec<f32> {
    let toks = tokens();
    for (i, &t) in toks.iter().enumerate() {
        let last = i + 1 == toks.len();
        ex.forward(
            t,
            i,
            &PT,
            Out {
                logits: last,
                hidden: false,
            },
        )
        .unwrap();
    }
    ex.logits().to_vec()
}

fn logits_batched(ex: &mut CpuExec) -> Vec<f32> {
    ex.forward_batch(
        &tokens(),
        0,
        &PT,
        Out {
            logits: true,
            hidden: false,
        },
    )
    .unwrap();
    ex.logits().to_vec()
}

#[test]
fn batched_prefill_is_bit_identical_to_per_token() {
    for rotated in [false, true] {
        let a = logits_per_token(&mut exec("pt", rotated));
        let b = logits_batched(&mut exec("bt", rotated));
        assert_eq!(a.len(), V);
        assert!(a.iter().all(|v| v.is_finite()));
        assert_eq!(a, b, "batched != per-token (rotated={rotated})");
    }
}

#[test]
fn hadamard_rotated_weights_match_the_unrotated_model() {
    let plain = logits_per_token(&mut exec("plain", false));
    let scale = plain.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3, "degenerate test model");
    for (name, rot) in [
        ("per-token", logits_per_token(&mut exec("rot-pt", true))),
        ("batched", logits_batched(&mut exec("rot-bt", true))),
    ] {
        let err = plain.iter().zip(&rot).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            err < 2e-3 * scale.max(1.0),
            "{name}: rotated model deviates by {err} (scale {scale})"
        );
    }
}

fn build_nanbeige(path: &std::path::Path, skip_loop_norm: bool) {
    let mut r = Rng(0xA1B2C3D4E5F60718);
    let mut mat = |name: String, dims: &[u64]| {
        let n: u64 = dims.iter().product();
        T {
            name,
            dims: dims.to_vec(),
            data: (0..n).map(|_| r.next()).collect(),
            rotate: false,
        }
    };
    let norm = |name: String, n: usize, bias: f32| T {
        name,
        dims: vec![n as u64],
        data: (0..n).map(|i| 1.0 + bias * ((i % 7) as f32 - 3.0) * 0.05).collect(),
        rotate: false,
    };
    let (e, hd) = (E as u64, HD as u64);
    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for l in 0..NL {
        let p = |s: &str| format!("blk.{l}.{s}");
        ts.push(norm(p("attn_norm.weight"), E, 1.0));
        ts.push(mat(p("attn_q.weight"), &[e, hd * NH as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        ts.push(norm(p("ffn_norm.weight"), E, 1.0));
        ts.push(mat(p("ffn_gate.weight"), &[e, (FF * 2) as u64]));
        ts.push(mat(p("ffn_up.weight"), &[e, (FF * 2) as u64]));
        ts.push(mat(p("ffn_down.weight"), &[(FF * 2) as u64, e]));
    }
    ts.push(norm("output_norm.weight".into(), E, 2.0));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    let kvs = vec![
        Kv::Str("general.architecture", "nanbeige".into()),
        Kv::U32("nanbeige.block_count", NL as u32),
        Kv::U32("nanbeige.num_loops", 2),
        Kv::Bool("nanbeige.skip_loop_final_norm", skip_loop_norm),
        Kv::U32("nanbeige.embedding_length", E as u32),
        Kv::U32("nanbeige.attention.head_count", NH as u32),
        Kv::U32("nanbeige.attention.head_count_kv", NKV as u32),
        Kv::U32("nanbeige.attention.key_length", HD as u32),
        Kv::U32("nanbeige.feed_forward_length", (FF * 2) as u32),
        Kv::U32("nanbeige.context_length", 256),
        Kv::F32("nanbeige.rope.freq_base", 10000.0),
        Kv::F32("nanbeige.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

fn build_minicpm5_moe(path: &std::path::Path) {
    let mut r = Rng(0x123456789ABCDEF0);
    let mut mat = |name: String, dims: &[u64]| {
        let n: u64 = dims.iter().product();
        T {
            name,
            dims: dims.to_vec(),
            data: (0..n).map(|_| r.next()).collect(),
            rotate: false,
        }
    };
    let ones = |name: String, n: usize| T {
        name,
        dims: vec![n as u64],
        data: vec![1.0; n],
        rotate: false,
    };
    let (e, hd) = (E as u64, HD as u64);
    let n_layer = 3usize;
    let n_exp = 8usize;
    let n_used = 4usize;
    let ff_dense = 64usize;
    let ff_exp = 32usize;
    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        ts.push(ones(p("attn_norm.weight"), E));
        ts.push(mat(p("attn_q.weight"), &[e, hd * NH as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_gate.weight"), &[e, hd * NH as u64]));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        ts.push(ones(p("ffn_norm.weight"), E));
        if l == 0 {
            ts.push(mat(p("ffn_gate.weight"), &[e, ff_dense as u64]));
            ts.push(mat(p("ffn_up.weight"), &[e, ff_dense as u64]));
            ts.push(mat(p("ffn_down.weight"), &[ff_dense as u64, e]));
        } else {
            ts.push(mat(p("ffn_gate_inp.weight"), &[e, n_exp as u64]));
            ts.push(mat(p("exp_probs_b.bias"), &[n_exp as u64]));
            ts.push(mat(p("ffn_gate_exps.weight"), &[e, ff_exp as u64, n_exp as u64]));
            ts.push(mat(p("ffn_up_exps.weight"), &[e, ff_exp as u64, n_exp as u64]));
            ts.push(mat(p("ffn_down_exps.weight"), &[ff_exp as u64, e, n_exp as u64]));
            ts.push(mat(p("ffn_gate_shexp.weight"), &[e, ff_exp as u64]));
            ts.push(mat(p("ffn_up_shexp.weight"), &[e, ff_exp as u64]));
            ts.push(mat(p("ffn_down_shexp.weight"), &[ff_exp as u64, e]));
        }
    }
    ts.push(ones("output_norm.weight".into(), E));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    let kvs = vec![
        Kv::Str("general.architecture", "minicpm5_moe".into()),
        Kv::U32("minicpm5_moe.block_count", n_layer as u32),
        Kv::U32("minicpm5_moe.leading_dense_block_count", 1),
        Kv::U32("minicpm5_moe.embedding_length", E as u32),
        Kv::U32("minicpm5_moe.attention.head_count", NH as u32),
        Kv::U32("minicpm5_moe.attention.head_count_kv", NKV as u32),
        Kv::U32("minicpm5_moe.attention.key_length", HD as u32),
        Kv::U32("minicpm5_moe.feed_forward_length", ff_dense as u32),
        Kv::U32("minicpm5_moe.expert_count", n_exp as u32),
        Kv::U32("minicpm5_moe.expert_used_count", n_used as u32),
        Kv::U32("minicpm5_moe.expert_feed_forward_length", ff_exp as u32),
        Kv::U32("minicpm5_moe.expert_shared_count", 1),
        Kv::F32("minicpm5_moe.expert_weights_scale", 3.66),
        Kv::Bool("minicpm5_moe.expert_weights_norm", true),
        Kv::U32("minicpm5_moe.context_length", 256),
        Kv::F32("minicpm5_moe.rope.freq_base", 10000.0),
        Kv::F32("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn nanbeige_looped_cpu_and_vk_match() {
    let mut results = Vec::new();
    for skip in [false, true] {
        let path = std::env::temp_dir().join(format!("ocak-nanbeige-synth-{skip}-{}.gguf", std::process::id()));
        build_nanbeige(&path, skip);
        let g = Arc::new(GgufFile::open(&path).unwrap());
        let cfg = ModelConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.n_layer_phys, NL);
        assert_eq!(cfg.n_layer, NL * 2);
        assert_eq!(cfg.n_kv_layers, NL * 2);
        assert_eq!(cfg.rope_mode, 0);
        assert_eq!(cfg.skip_loop_final_norm, skip);

        let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
        let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
        let a = logits_per_token(&mut cpu_pt);
        let b = logits_batched(&mut cpu_bt);
        assert!(a.iter().all(|v| v.is_finite()));
        assert_eq!(a, b, "nanbeige CPU batched != per-token (skip={skip})");

        #[cfg(feature = "vulkan")]
        if let Ok(mut vk_pt) = ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None) {
            let toks = tokens();
            for (i, &t) in toks.iter().enumerate() {
                vk_pt
                    .forward(
                        t,
                        i,
                        &PT,
                        Out {
                            logits: i + 1 == toks.len(),
                            hidden: false,
                        },
                    )
                    .unwrap();
            }
            let va = vk_pt.logits().to_vec();
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let err_pt = a.iter().zip(&va).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                err_pt < 0.05 * scale,
                "nanbeige VK per-token vs CPU err={err_pt} scale={scale} (skip={skip})"
            );

            let mut vk_bt = ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None).unwrap();
            vk_bt
                .forward_batch(
                    &toks,
                    0,
                    &PT,
                    Out {
                        logits: true,
                        hidden: false,
                    },
                )
                .unwrap();
            let vb = vk_bt.logits().to_vec();
            let err_bt = a.iter().zip(&vb).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            let err_vk = va.iter().zip(&vb).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                err_bt < 0.05 * scale,
                "nanbeige VK batched vs CPU err={err_bt} scale={scale} (skip={skip})"
            );
            assert!(err_vk < 0.01 * scale, "nanbeige VK batched != per-token err={err_vk} (skip={skip})");
            let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            assert_eq!(argmax(&a), argmax(&va), "nanbeige VK per-token argmax != CPU (skip={skip})");
            assert_eq!(argmax(&a), argmax(&vb), "nanbeige VK batched argmax != CPU (skip={skip})");
        }

        let _ = std::fs::remove_file(&path);
        results.push(a);
    }
    let diff = results[0].iter().zip(&results[1]).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    assert!(diff > 1e-3, "inter-loop norm had no effect (diff={diff})");
}

#[test]
fn minicpm5_moe_cpu_and_vk_match() {
    let path = std::env::temp_dir().join(format!("ocak-minicpm5-synth-{}.gguf", std::process::id()));
    build_minicpm5_moe(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let m = cfg.moe.unwrap();
    assert!(m.sigmoid);
    assert!(m.norm_weights);
    assert_eq!(m.leading_dense, 1);
    assert_eq!(m.n_ff_shexp, 32);
    assert!((m.scale - 3.66).abs() < 1e-5);
    assert_eq!(cfg.rope_mode, 1);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err_cpu < 1e-5, "minicpm5_moe CPU batched != per-token (err={err_cpu})");

    #[cfg(feature = "vulkan")]
    if let Ok(mut vk_pt) = ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None) {
        let toks = tokens();
        for (i, &t) in toks.iter().enumerate() {
            vk_pt
                .forward(
                    t,
                    i,
                    &PT,
                    Out {
                        logits: i + 1 == toks.len(),
                        hidden: false,
                    },
                )
                .unwrap();
        }
        let va = vk_pt.logits().to_vec();
        let scale = a.iter().fold(0f32, |mx, v| mx.max(v.abs())).max(1.0);
        let err_pt = a.iter().zip(&va).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
        assert!(err_pt < 0.05 * scale, "minicpm5_moe VK per-token vs CPU err={err_pt} scale={scale}");

        let mut vk_bt = ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None).unwrap();
        vk_bt
            .forward_batch(
                &toks,
                0,
                &PT,
                Out {
                    logits: true,
                    hidden: false,
                },
            )
            .unwrap();
        let vb = vk_bt.logits().to_vec();
        let err_bt = a.iter().zip(&vb).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
        let err_vk = va.iter().zip(&vb).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
        assert!(err_bt < 0.05 * scale, "minicpm5_moe VK batched vs CPU err={err_bt} scale={scale}");
        assert!(err_vk < 0.01 * scale, "minicpm5_moe VK batched != per-token err={err_vk}");
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
        assert_eq!(argmax(&a), argmax(&va), "minicpm5_moe VK per-token argmax != CPU");
        assert_eq!(argmax(&a), argmax(&vb), "minicpm5_moe VK batched argmax != CPU");
    }

    let _ = std::fs::remove_file(&path);
}
