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

/// The larger error. `f32::max` skips NaN, and an output of nothing else would look perfect.
fn worse(max: f32, err: f32) -> f32 {
    if err.is_nan() {
        f32::INFINITY
    } else {
        max.max(err)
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
    Floats(&'static str, Vec<f32>),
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
            Kv::Floats(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&6u32.to_le_bytes());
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

#[cfg(any(feature = "vulkan", feature = "hip"))]
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn tokens() -> Vec<u32> {
    (0..21).map(|i| (i * 11 + 3) % V as u32).collect() // crosses a KV page boundary
}

fn logits_per_token(ex: &mut dyn Executor) -> Vec<f32> {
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

fn logits_batched(ex: &mut dyn Executor) -> Vec<f32> {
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
        if let Some(mut vk_pt) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None)) {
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
            let err_pt = a.iter().zip(&va).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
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
            let err_bt = a.iter().zip(&vb).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
            let err_vk = va.iter().zip(&vb).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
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
    let diff = results[0].iter().zip(&results[1]).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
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
    if let Some(mut vk_pt) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None)) {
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

#[cfg(any(feature = "vulkan", feature = "hip"))]
fn assert_logits_match(tag: &str, cpu: &[f32], got: &[f32]) {
    assert_eq!(got.len(), cpu.len(), "{tag}: length mismatch");
    let scale = cpu.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
    let err = cpu.iter().zip(got).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 0.05 * scale, "{tag}: max err {err} >= 0.05 * {scale}");
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    assert_eq!(argmax(cpu), argmax(got), "{tag}: argmax mismatch");
}

#[cfg(any(feature = "vulkan", feature = "hip"))]
fn cpu_logits_for(g: &Arc<GgufFile>, cfg: &ModelConfig, toks: &[u32]) -> Vec<f32> {
    let pt = [0u32, 1, 2, 3];
    let mut cpu = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    cpu.forward_batch(
        toks,
        0,
        &pt,
        Out {
            logits: true,
            hidden: false,
        },
    )
    .unwrap();
    cpu.logits().to_vec()
}

#[cfg(feature = "hip")]
fn verify_hip_multi_slot(g: &Arc<GgufFile>, cfg: &ModelConfig, hip: &mut ocak_engine::hip_exec::HipExec, tag: &str) {
    let toks_a = tokens();
    let toks_b: Vec<u32> = (0..6).map(|i| (i * 7 + 5) % V as u32).collect();
    let pt_a = [0u32, 1, 2];
    let pt_b = [3u32, 4, 5];
    let want_a = cpu_logits_for(g, cfg, &toks_a[..8]);
    let want_b = cpu_logits_for(g, cfg, &toks_b);
    hip.forward_batch(
        &toks_a[..7],
        0,
        &pt_a,
        Out {
            logits: false,
            hidden: false,
        },
    )
    .unwrap();
    hip.forward_batch(
        &toks_b[..5],
        0,
        &pt_b,
        Out {
            logits: false,
            hidden: false,
        },
    )
    .unwrap();
    let res = hip
        .forward_multi_slot(&[
            ocak_engine::exec::SlotStep {
                token: toks_a[7],
                pos: 7,
                page_table: &pt_a,
                rec_slot: 0,
                rope_delta: 0,
                swa_lease: 0,
            },
            ocak_engine::exec::SlotStep {
                token: toks_b[5],
                pos: 5,
                page_table: &pt_b,
                rec_slot: 0,
                rope_delta: 0,
                swa_lease: 0,
            },
        ])
        .unwrap()
        .expect("multi_slot logits");
    assert_eq!(res.len(), 2);
    assert_logits_match(&format!("{tag} HIP multi_slot[0]"), &want_a, &res[0]);
    assert_logits_match(&format!("{tag} HIP multi_slot[1]"), &want_b, &res[1]);
}

/// A Vulkan executor, None without a GPU. With one, a model that does not load is a failure.
#[cfg(feature = "vulkan")]
fn vulkan<T>(load: impl FnOnce() -> Result<T, ocak_engine::EngineError>) -> Option<T> {
    ocak_vk::VkContext::new().ok()?;
    Some(load().unwrap())
}

#[cfg(any(feature = "vulkan", feature = "hip"))]
fn verify_vk_and_hip(tag: &str, g: &Arc<GgufFile>, cfg: &ModelConfig, cpu_ref: &[f32], #[allow(unused_variables)] moe_gtt_layers: usize) {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let toks = tokens();
    #[cfg(feature = "vulkan")]
    if let Some(mut vk_pt) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None)) {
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
        assert_logits_match(&format!("{tag} VK per-token vs CPU"), cpu_ref, vk_pt.logits());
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
        assert_logits_match(&format!("{tag} VK batched vs CPU"), cpu_ref, vk_bt.logits());
    }
    #[cfg(feature = "hip")]
    if cfg.spec().hip_supported && ocak_hip::HipContext::new(0).is_ok() {
        let mut hip_pt = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, moe_gtt_layers).unwrap();
        for (i, &t) in toks.iter().enumerate() {
            hip_pt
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
        assert_logits_match(&format!("{tag} HIP per-token vs CPU"), cpu_ref, hip_pt.logits());
        let mut hip_bt = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, moe_gtt_layers).unwrap();
        hip_bt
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
        assert_logits_match(&format!("{tag} HIP batched vs CPU"), cpu_ref, hip_bt.logits());
        let mut hip_ms = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, moe_gtt_layers).unwrap();
        // Hybrid models need their slots' states set up first.
        if !cfg.is_hybrid {
            verify_hip_multi_slot(g, cfg, &mut hip_ms, tag);
        }
    }
}

fn build_olmo2(path: &std::path::Path) {
    let mut r = Rng(0x0102030405060708);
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
        ts.push(mat(p("attn_q.weight"), &[e, hd * NH as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        // OLMo 2 applies QK RMSNorm across the full projection width (`n_heads * head_dim`).
        ts.push(norm(p("attn_q_norm.weight"), NH * HD, 1.5));
        ts.push(norm(p("attn_k_norm.weight"), NKV * HD, 1.5));
        ts.push(norm(p("post_attention_norm.weight"), E, 1.0));
        ts.push(mat(p("ffn_gate.weight"), &[e, FF as u64]));
        ts.push(mat(p("ffn_up.weight"), &[e, FF as u64]));
        ts.push(mat(p("ffn_down.weight"), &[FF as u64, e]));
        ts.push(norm(p("post_ffw_norm.weight"), E, 1.0));
    }
    ts.push(norm("output_norm.weight".into(), E, 2.0));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    let kvs = vec![
        Kv::Str("general.architecture", "olmo2".into()),
        Kv::U32("olmo2.block_count", NL as u32),
        Kv::U32("olmo2.embedding_length", E as u32),
        Kv::U32("olmo2.attention.head_count", NH as u32),
        Kv::U32("olmo2.attention.head_count_kv", NKV as u32),
        Kv::U32("olmo2.attention.key_length", HD as u32),
        Kv::U32("olmo2.feed_forward_length", FF as u32),
        Kv::U32("olmo2.context_length", 256),
        Kv::F32("olmo2.rope.freq_base", 10000.0),
        Kv::F32("olmo2.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn olmo2_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-olmo2-synth-{}.gguf", std::process::id()));
    build_olmo2(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(!cfg.pre_norms && cfg.has_post_norms && cfg.spec().qk_norm_full_proj && cfg.spec().hip_supported);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
    assert!(err_cpu < 1e-5, "olmo2 CPU batched != per-token (err={err_cpu})");

    verify_vk_and_hip("olmo2", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

/// Four layers of Mellum (three with a sliding window and plain RoPE, then a global one with YaRN; routed experts) or of
/// SmolLM3 (the fourth without RoPE).
fn build_every_fourth(path: &std::path::Path, arch: &str) {
    let moe = arch == "mellum";
    let mut r = Rng(0x5EED_4444_1234_9876);
    let mut mat = |name: String, dims: &[usize]| T {
        name,
        dims: dims.iter().map(|&d| d as u64).collect(),
        data: (0..dims.iter().product::<usize>()).map(|_| r.next()).collect(),
        rotate: false,
    };
    let norm = |name: String, n: usize| T {
        name,
        dims: vec![n as u64],
        data: (0..n).map(|i| 1.0 + ((i % 7) as f32 - 3.0) * 0.05).collect(),
        rotate: false,
    };
    let mut ts = vec![mat("token_embd.weight".into(), &[E, V])];
    for l in 0..4 {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        ts.push(norm(p("attn_norm"), E));
        ts.push(mat(p("attn_q"), &[E, HD * NH]));
        ts.push(mat(p("attn_k"), &[E, HD * NKV]));
        ts.push(mat(p("attn_v"), &[E, HD * NKV]));
        ts.push(mat(p("attn_output"), &[HD * NH, E]));
        ts.push(norm(p("ffn_norm"), E));
        if moe {
            ts.push(norm(p("attn_q_norm"), HD));
            ts.push(norm(p("attn_k_norm"), HD));
            ts.push(mat(p("ffn_gate_inp"), &[E, NEXP]));
            ts.push(mat(p("ffn_gate_exps"), &[E, FF, NEXP]));
            ts.push(mat(p("ffn_up_exps"), &[E, FF, NEXP]));
            ts.push(mat(p("ffn_down_exps"), &[FF, E, NEXP]));
        } else {
            ts.push(mat(p("ffn_gate"), &[E, FF]));
            ts.push(mat(p("ffn_up"), &[E, FF]));
            ts.push(mat(p("ffn_down"), &[FF, E]));
        }
    }
    ts.push(norm("output_norm.weight".into(), E));
    ts.push(mat("output.weight".into(), &[E, V]));
    let k = |s: &str| -> &'static str { Box::leak(format!("{arch}.{s}").into_boxed_str()) };
    let mut kvs = vec![
        Kv::Str("general.architecture", arch.into()),
        Kv::U32(k("block_count"), 4),
        Kv::U32(k("embedding_length"), E as u32),
        Kv::U32(k("attention.head_count"), NH as u32),
        Kv::U32(k("attention.head_count_kv"), NKV as u32),
        Kv::U32(k("attention.key_length"), HD as u32),
        Kv::U32(k("feed_forward_length"), FF as u32),
        Kv::U32(k("context_length"), 256),
        Kv::F32(k("rope.freq_base"), 10000.0),
        Kv::F32(k("attention.layer_norm_rms_epsilon"), 1e-6),
    ];
    if moe {
        kvs.extend([
            Kv::U32(k("expert_count"), NEXP as u32),
            Kv::U32(k("expert_used_count"), NUSED as u32),
            Kv::U32(k("expert_feed_forward_length"), FF as u32),
            Kv::U32(k("attention.sliding_window"), 4),
            Kv::Str(k("rope.scaling.type"), "yarn".into()),
            Kv::F32(k("rope.scaling.factor"), 16.0),
            Kv::U32(k("rope.scaling.original_context_length"), 64),
        ]);
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn mellum_and_smollm3_cpu_and_vk_match() {
    use ocak_engine::config::LayerKind;
    for arch in ["mellum", "smollm3"] {
        let path = std::env::temp_dir().join(format!("ocak-{arch}-synth-{}.gguf", std::process::id()));
        build_every_fourth(&path, arch);
        let g = Arc::new(GgufFile::open(&path).unwrap());
        let cfg = ModelConfig::from_gguf(&g).unwrap();
        for (i, k) in cfg.layer_kinds.iter().enumerate() {
            let LayerKind::FullAttn {
                n_rot,
                sliding_window,
                use_rope_factors,
                ..
            } = *k
            else {
                panic!("layer {i}: {k:?}")
            };
            let fourth = i == 3;
            let want = match arch {
                "mellum" => (HD, if fourth { 0 } else { 4 }, fourth),
                _ => (if fourth { 0 } else { HD }, 0, false),
            };
            assert_eq!((n_rot, sliding_window, use_rope_factors), want, "{arch} layer {i}");
        }
        let a = logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
        let b = logits_batched(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
        assert!(a.iter().all(|v| v.is_finite()));
        let err = a.iter().zip(&b).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
        assert!(err < 1e-5, "{arch} CPU batched != per-token (err={err})");
        verify_vk_and_hip(arch, &g, &cfg, &a, 0);
        let _ = std::fs::remove_file(&path);
    }
}

fn build_gemma2(path: &std::path::Path) {
    let mut r = Rng(0x2233445566778899);
    let mut mat = |name: String, dims: &[u64], scale: f32| {
        let n: u64 = dims.iter().product();
        T {
            name,
            dims: dims.to_vec(),
            data: (0..n).map(|_| r.next() * scale).collect(),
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
    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64], 1.0)];
    for l in 0..NL {
        let p = |s: &str| format!("blk.{l}.{s}");
        ts.push(norm(p("attn_norm.weight"), E, 1.0));
        // Scale Q/K so pre-softmax logits exceed the 5.0 attention softcap.
        ts.push(mat(p("attn_q.weight"), &[e, hd * NH as u64], 2.0));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64], 2.0));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64], 1.0));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e], 1.0));
        ts.push(norm(p("post_attention_norm.weight"), E, 1.0));
        ts.push(norm(p("ffn_norm.weight"), E, 1.0));
        ts.push(mat(p("ffn_gate.weight"), &[e, FF as u64], 1.0));
        ts.push(mat(p("ffn_up.weight"), &[e, FF as u64], 1.0));
        ts.push(mat(p("ffn_down.weight"), &[FF as u64, e], 1.0));
        ts.push(norm(p("post_ffw_norm.weight"), E, 1.0));
    }
    ts.push(norm("output_norm.weight".into(), E, 1.5));
    ts.push(mat("output.weight".into(), &[e, V as u64], 1.0));
    let kvs = vec![
        Kv::Str("general.architecture", "gemma2".into()),
        Kv::U32("gemma2.block_count", NL as u32),
        Kv::U32("gemma2.embedding_length", E as u32),
        Kv::U32("gemma2.attention.head_count", NH as u32),
        Kv::U32("gemma2.attention.head_count_kv", NKV as u32),
        Kv::U32("gemma2.attention.key_length", HD as u32),
        Kv::U32("gemma2.feed_forward_length", FF as u32),
        Kv::U32("gemma2.attention.sliding_window", 4),
        Kv::F32("gemma2.attn_logit_softcapping", 5.0),
        Kv::F32("gemma2.final_logit_softcapping", 30.0),
        Kv::U32("gemma2.context_length", 256),
        Kv::F32("gemma2.rope.freq_base", 10000.0),
        Kv::F32("gemma2.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn gemma2_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-gemma2-synth-{}.gguf", std::process::id()));
    build_gemma2(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.pre_norms && cfg.has_post_norms && cfg.act_gelu);
    assert_eq!((cfg.attn_softcap, cfg.logit_softcap), (5.0, 30.0));
    assert!(cfg.spec().hip_supported);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
    assert!(err_cpu < 1e-5, "gemma2 CPU batched != per-token (err={err_cpu})");

    verify_vk_and_hip("gemma2", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

const CANVAS: usize = 32;

/// With `canvas`: DiffusionGemma, the same layers with a second output scale, and self-conditioning.
fn build_gemma4_moe(path: &std::path::Path, canvas: bool) {
    let mut r = Rng(0x445566778899AABB);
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
    let n_layer = 4usize;
    let hd_swa = 16usize;
    let hd_full = 32usize;
    let n_exp = 8usize;
    let ff_exp = 32usize;
    let pat = [1i32, 0, 1, 0];
    let e = E as u64;
    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for (l, &is_swa) in pat.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        let hd = if is_swa != 0 { hd_swa } else { hd_full };
        ts.push(norm(p("attn_norm.weight"), E, 1.0));
        ts.push(mat(p("attn_q.weight"), &[e, (hd * NH) as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, (hd * NKV) as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, (hd * NKV) as u64]));
        ts.push(mat(p("attn_output.weight"), &[(hd * NH) as u64, e]));
        ts.push(norm(p("attn_q_norm.weight"), hd, 1.0));
        ts.push(norm(p("attn_k_norm.weight"), hd, 1.0));
        ts.push(norm(p("post_attention_norm.weight"), E, 1.0));
        ts.push(norm(p("ffn_norm.weight"), E, 1.0));
        ts.push(mat(p("ffn_gate.weight"), &[e, FF as u64]));
        ts.push(mat(p("ffn_up.weight"), &[e, FF as u64]));
        ts.push(mat(p("ffn_down.weight"), &[FF as u64, e]));
        let mut router_t = mat(p("ffn_gate_inp.weight"), &[e, n_exp as u64]);
        // Give expert router rows distinct amplitude so small Q8-KV rounding does not flip near-tie top-2 selection.
        for ex in 0..n_exp {
            let mult = 1.0 + ex as f32 * 0.6;
            for c in 0..E {
                router_t.data[ex * E + c] *= mult;
            }
        }
        ts.push(router_t);
        ts.push(norm(p("ffn_gate_inp.scale"), E, 1.2));
        ts.push(mat(p("ffn_gate_up_exps.weight"), &[e, (2 * ff_exp) as u64, n_exp as u64]));
        ts.push(mat(p("ffn_down_exps.weight"), &[ff_exp as u64, e, n_exp as u64]));
        ts.push(T {
            name: p("ffn_down_exps.scale"),
            dims: vec![n_exp as u64],
            data: (0..n_exp).map(|i| 0.7 + 0.1 * i as f32).collect(),
            rotate: false,
        });
        ts.push(norm(p("pre_ffw_norm_2.weight"), E, 1.0));
        ts.push(norm(p("post_ffw_norm_1.weight"), E, 1.0));
        ts.push(norm(p("post_ffw_norm_2.weight"), E, 1.0));
        ts.push(norm(p("post_ffw_norm.weight"), E, 1.0));
        ts.push(T {
            name: p("layer_output_scale.weight"),
            dims: vec![1],
            data: vec![0.85],
            rotate: false,
        });
        if canvas {
            ts.push(norm(p("enc_layer_output_scale.weight"), 1, -1.0));
        }
    }
    ts.push(norm("output_norm.weight".into(), E, 1.5));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    if canvas {
        ts.push(norm("self_cond_pre_norm.weight".into(), E, 1.0));
        ts.push(mat("self_cond_gate.weight".into(), &[e, FF as u64]));
        ts.push(mat("self_cond_up.weight".into(), &[e, FF as u64]));
        ts.push(mat("self_cond_down.weight".into(), &[FF as u64, e]));
    }
    let mut kvs = vec![
        Kv::U32("block_count", n_layer as u32),
        Kv::U32("embedding_length", E as u32),
        Kv::U32("attention.head_count", NH as u32),
        Kv::U32("attention.head_count_kv", NKV as u32),
        Kv::U32("attention.key_length", hd_full as u32),
        Kv::U32("attention.key_length_swa", hd_swa as u32),
        // 40 - 24 is a whole number of pages: a canvas starts its window at one on the GPU.
        Kv::U32("attention.sliding_window", if canvas { 24 } else { 4 }),
        Kv::Ints("attention.sliding_window_pattern", pat.to_vec()),
        Kv::U32("attention.shared_kv_layers", 0),
        Kv::U32("feed_forward_length", FF as u32),
        Kv::U32("expert_count", n_exp as u32),
        Kv::U32("expert_used_count", if canvas { 8 } else { 2 }),
        Kv::U32("expert_feed_forward_length", ff_exp as u32),
        Kv::F32("final_logit_softcapping", 30.0),
        Kv::U32("context_length", 256),
        Kv::F32("rope.freq_base", 1_000_000.0),
        Kv::F32("rope.freq_base_swa", 10_000.0),
        Kv::F32("attention.layer_norm_rms_epsilon", 1e-6),
    ];
    let arch = if canvas { "diffusion-gemma" } else { "gemma4" };
    for kv in &mut kvs {
        if let Kv::U32(k, _) | Kv::F32(k, _) | Kv::Ints(k, _) = kv {
            *k = Box::leak(format!("{arch}.{k}").into_boxed_str());
        }
    }
    kvs.push(Kv::Str("general.architecture", arch.into()));
    if canvas {
        kvs.push(Kv::U32("diffusion.canvas_length", CANVAS as u32));
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn gemma4_moe_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-gemma4-moe-synth-{}.gguf", std::process::id()));
    build_gemma4_moe(&path, false);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let m = cfg.moe.unwrap();
    assert!(m.gemma4);
    assert_eq!((m.n_expert, m.n_used, m.n_ff_exp), (8, 2, 32));
    assert!(cfg.spec().batched_decode && cfg.spec().v_norm_unweighted && cfg.spec().hip_supported);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err_cpu < 1e-5, "gemma4_moe CPU batched != per-token (err={err_cpu})");

    // Test both resident (`moe_gtt_layers = 0`) and cached host-mapped (`moe_gtt_layers = 2`) HIP paths.
    verify_vk_and_hip("gemma4_moe_resident", &g, &cfg, &a, 0);
    #[cfg(feature = "hip")]
    {
        let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if ocak_hip::HipContext::new(0).is_ok() {
            let mut hip_pt = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, 2).unwrap();
            let toks = tokens();
            for (i, &t) in toks.iter().enumerate() {
                hip_pt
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
            assert_logits_match("gemma4_moe_cached HIP per-token vs CPU", &a, hip_pt.logits());
            let mut hip_bt = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, 2).unwrap();
            hip_bt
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
            assert_logits_match("gemma4_moe_cached HIP batched vs CPU", &a, hip_bt.logits());
            let mut hip_ms = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, 2).unwrap();
            verify_hip_multi_slot(&g, &cfg, &mut hip_ms, "gemma4_moe_cached");
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// Gemma 4 E2B / E4B in small: per-layer inputs, and two last layers that read the KV cache of earlier ones.
fn build_gemma4_e(path: &std::path::Path) {
    let mut r = Rng(0x1122334455667788);
    let mut mat = |name: String, dims: &[u64]| T {
        name,
        dims: dims.to_vec(),
        data: (0..dims.iter().product()).map(|_| r.next()).collect(),
        rotate: false,
    };
    let norm = |name: String, n: usize, bias: f32| T {
        name,
        dims: vec![n as u64],
        data: (0..n).map(|i| 1.0 + bias * ((i % 7) as f32 - 3.0) * 0.05).collect(),
        rotate: false,
    };
    let (hd_swa, hd_full, d, e) = (16usize, 32usize, 32u64, E as u64);
    let pat = [1i32, 0, 1, 0, 1, 0];
    let nl = pat.len() as u64;
    let mut ts = vec![
        mat("token_embd.weight".into(), &[e, V as u64]),
        mat("per_layer_token_embd.weight".into(), &[d * nl, V as u64]),
        mat("per_layer_model_proj.weight".into(), &[e, d * nl]),
        norm("per_layer_proj_norm.weight".into(), d as usize, 1.0),
    ];
    for (l, &is_swa) in pat.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        let hd = if is_swa != 0 { hd_swa } else { hd_full };
        ts.push(norm(p("attn_norm.weight"), E, 1.0));
        ts.push(mat(p("attn_q.weight"), &[e, (hd * NH) as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, (hd * NKV) as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, (hd * NKV) as u64]));
        ts.push(mat(p("attn_output.weight"), &[(hd * NH) as u64, e]));
        // Small queries: with sharp attention the rounding of the 8-bit KV cache grows from layer to layer.
        let mut q_norm = norm(p("attn_q_norm.weight"), hd, 1.0);
        q_norm.data.iter_mut().for_each(|v| *v *= 0.1);
        ts.push(q_norm);
        ts.push(norm(p("attn_k_norm.weight"), hd, 1.0));
        ts.push(norm(p("post_attention_norm.weight"), E, 1.0));
        ts.push(norm(p("ffn_norm.weight"), E, 1.0));
        ts.push(mat(p("ffn_gate.weight"), &[e, FF as u64]));
        ts.push(mat(p("ffn_up.weight"), &[e, FF as u64]));
        ts.push(mat(p("ffn_down.weight"), &[FF as u64, e]));
        ts.push(norm(p("post_ffw_norm.weight"), E, 1.0));
        ts.push(mat(p("inp_gate.weight"), &[e, d]));
        ts.push(mat(p("proj.weight"), &[d, e]));
        ts.push(norm(p("post_norm.weight"), E, 1.0));
        ts.push(T {
            name: p("layer_output_scale.weight"),
            dims: vec![1],
            data: vec![0.5],
            rotate: false,
        });
    }
    ts.push(norm("output_norm.weight".into(), E, 1.5));
    let kvs = [
        Kv::Str("general.architecture", "gemma4".into()),
        Kv::U32("gemma4.block_count", nl as u32),
        Kv::U32("gemma4.embedding_length", E as u32),
        Kv::U32("gemma4.embedding_length_per_layer_input", d as u32),
        Kv::U32("gemma4.attention.head_count", NH as u32),
        Kv::U32("gemma4.attention.head_count_kv", NKV as u32),
        Kv::U32("gemma4.attention.key_length", hd_full as u32),
        Kv::U32("gemma4.attention.key_length_swa", hd_swa as u32),
        Kv::U32("gemma4.attention.sliding_window", 4),
        Kv::Ints("gemma4.attention.sliding_window_pattern", pat.to_vec()),
        Kv::U32("gemma4.attention.shared_kv_layers", 2),
        Kv::U32("gemma4.feed_forward_length", FF as u32),
        Kv::F32("gemma4.final_logit_softcapping", 30.0),
        Kv::U32("gemma4.context_length", 256),
        Kv::F32("gemma4.rope.freq_base", 1_000_000.0),
        Kv::F32("gemma4.rope.freq_base_swa", 10_000.0),
        Kv::F32("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

/// The layers that only read KV run for the last token of a prompt alone; the results stay those of the whole model.
#[test]
fn gemma4_e_kv_readers_run_for_the_last_token_only() {
    let path = std::env::temp_dir().join(format!("ocak-gemma4-e-synth-{}.gguf", std::process::id()));
    build_gemma4_e(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!((cfg.first_kv_reader(), cfg.n_layer, cfg.per_layer_dim), (4, 6, 32));
    let (toks, read) = (tokens(), |logits| Out { logits, hidden: false });

    // Every layer for every token, as the output of each one is read.
    let mut whole = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    for (i, &t) in toks.iter().enumerate() {
        whole.forward(t, i, &PT, read(true)).unwrap();
    }
    let want = whole.logits().to_vec();
    assert!(want.iter().all(|v| v.is_finite()));
    assert_eq!(want, logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap()));
    verify_vk_and_hip("gemma4_e", &g, &cfg, &want, 0);

    // A prompt in two calls, the first one's output unread, and a step after it.
    whole.forward(9, toks.len(), &PT, read(true)).unwrap();
    let next = whole.logits().to_vec();
    let two_calls = |ex: &mut dyn Executor, tag: &str| {
        ex.forward_batch(&toks[..9], 0, &PT, read(false)).unwrap();
        ex.forward_batch(&toks[9..], 9, &PT, read(true)).unwrap();
        assert_logits_match(tag, &want, ex.logits());
        ex.forward(9, toks.len(), &PT, read(true)).unwrap();
        assert_logits_match(tag, &next, ex.logits());
    };
    two_calls(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap(), "gemma4_e CPU in two calls");
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "vulkan")]
    if let Some(mut vk) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None)) {
        two_calls(&mut vk, "gemma4_e VK in two calls");
    }
    #[cfg(feature = "hip")]
    if ocak_hip::HipContext::new(0).is_ok() {
        let mut hip = ocak_engine::hip_exec::HipExec::new(g.clone(), cfg.clone(), 6, 0, None, 0).unwrap();
        two_calls(&mut hip, "gemma4_e HIP in two calls");
    }
    let _ = std::fs::remove_file(&path);
}

/// A prompt and three steps of a canvas after it, then the text that takes its place; the logits after that. The second
/// step is so hot that the third one is conditioned on almost the same mixture whatever the rounding.
fn run_canvas(ex: &mut dyn Executor) -> (Vec<ocak_engine::canvas::CanvasGuess>, Vec<f32>) {
    const PAGES: [u32; 5] = [2, 0, 3, 1, 4];
    let out = |logits| Out { logits, hidden: false };
    let toks = |n: usize, k: usize| -> Vec<u32> { (0..n).map(|i| ((i * k + 3) % V) as u32).collect() };
    ex.forward_batch(&toks(39, 11), 0, &PAGES, out(false)).unwrap();
    let guesses = [(7, 0.7, true), (13, 5.0, true), (17, 0.7, false)].map(|(k, temp, first)| {
        let step = ocak_engine::canvas::CanvasStep {
            tokens: &toks(CANVAS, k),
            pos: 39,
            temp,
            first,
            seed: 5,
        };
        ex.denoise(&step, &PAGES).unwrap()
    });
    ex.forward_batch(&toks(20, 3), 39, &PAGES, out(true)).unwrap();
    (guesses.to_vec(), ex.logits().to_vec())
}

#[test]
fn canvas_cpu_and_vk_match() {
    let path = std::env::temp_dir().join(format!("ocak-canvas-synth-{}.gguf", std::process::id()));
    build_gemma4_moe(&path, true);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let c = cfg.canvas.as_ref().unwrap();
    assert_eq!((c.len, c.max_steps, c.out_scale.len()), (CANVAS, 48, 4));
    assert_ne!(c.out_scale, cfg.layer_out_scale);
    let (a, logits) = run_canvas(&mut CpuExec::new(g.clone(), cfg.clone(), 5).unwrap());
    assert_eq!(a[0].best.len(), CANVAS);
    #[cfg(feature = "vulkan")]
    for host_layers in [0, 2] {
        let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut vk) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 5, host_layers, None)) else {
            break;
        };
        let (b, vk_logits) = run_canvas(&mut vk);
        // So small a random model makes much of the rounding of the KV cache, and its tokens are nearly equally likely.
        let off = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            let drawn = x.drawn.iter().zip(&y.drawn).filter(|(x, y)| x == y).count();
            let (err, change) = (off(&x.entropy, &y.entropy), off(&a[0].entropy, &a[2].entropy));
            eprintln!("canvas step {i} with {host_layers} host layers: entropy off by {err} of {change}, {drawn} drawn tokens agree");
            assert!(err < 0.12 && err < change / 3.0 && drawn >= CANVAS * 7 / 8);
        }
        assert_logits_match("text after a canvas VK vs CPU", &logits, &vk_logits);
    }
    let _ = std::fs::remove_file(&path);
}

fn build_glm4(path: &std::path::Path) {
    let mut r = Rng(0x4004_1122_3344_5566);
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
    let n_layer = 2usize;
    let ff = 64usize;
    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        ts.push(ones(p("attn_norm.weight"), E));
        ts.push(mat(p("attn_q.weight"), &[e, hd * NH as u64]));
        ts.push(mat(p("attn_q.bias"), &[hd * NH as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_k.bias"), &[hd * NKV as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_v.bias"), &[hd * NKV as u64]));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        ts.push(ones(p("post_attention_norm.weight"), E));
        ts.push(ones(p("ffn_norm.weight"), E));
        // GLM-4 packs gate|up into a single [n_embd, 2 * n_ff] ffn_up.weight tensor.
        ts.push(mat(p("ffn_up.weight"), &[e, (2 * ff) as u64]));
        ts.push(mat(p("ffn_down.weight"), &[ff as u64, e]));
        ts.push(ones(p("post_ffw_norm.weight"), E));
    }
    ts.push(ones("output_norm.weight".into(), E));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    let kvs = vec![
        Kv::Str("general.architecture", "glm4".into()),
        Kv::U32("glm4.block_count", n_layer as u32),
        Kv::U32("glm4.embedding_length", E as u32),
        Kv::U32("glm4.attention.head_count", NH as u32),
        Kv::U32("glm4.attention.head_count_kv", NKV as u32),
        Kv::U32("glm4.attention.key_length", HD as u32),
        Kv::U32("glm4.rope.dimension_count", (HD / 2) as u32),
        Kv::U32("glm4.feed_forward_length", ff as u32),
        Kv::U32("glm4.context_length", 256),
        Kv::F32("glm4.rope.freq_base", 10000.0),
        Kv::F32("glm4.attention.layer_norm_rms_epsilon", 1e-5),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn glm4_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-glm4-synth-{}.gguf", std::process::id()));
    build_glm4(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.pre_norms && cfg.has_post_norms && cfg.rope_mode == 0);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err_cpu < 1e-5, "glm4 CPU batched != per-token (err={err_cpu})");

    verify_vk_and_hip("glm4", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

fn build_glm4moe(path: &std::path::Path) {
    let mut r = Rng(0x404E_5566_7788_99AA);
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
        ts.push(mat(p("attn_q.bias"), &[hd * NH as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_k.bias"), &[hd * NKV as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_v.bias"), &[hd * NKV as u64]));
        ts.push(ones(p("attn_q_norm.weight"), HD));
        ts.push(ones(p("attn_k_norm.weight"), HD));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        // In glm4moe, post_attention_norm is the FFN pre-norm.
        ts.push(ones(p("post_attention_norm.weight"), E));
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
        Kv::Str("general.architecture", "glm4moe".into()),
        Kv::U32("glm4moe.block_count", n_layer as u32),
        Kv::U32("glm4moe.leading_dense_block_count", 1),
        Kv::U32("glm4moe.embedding_length", E as u32),
        Kv::U32("glm4moe.attention.head_count", NH as u32),
        Kv::U32("glm4moe.attention.head_count_kv", NKV as u32),
        Kv::U32("glm4moe.attention.key_length", HD as u32),
        Kv::U32("glm4moe.rope.dimension_count", (HD / 2) as u32),
        Kv::U32("glm4moe.feed_forward_length", ff_dense as u32),
        Kv::U32("glm4moe.expert_count", n_exp as u32),
        Kv::U32("glm4moe.expert_used_count", n_used as u32),
        Kv::U32("glm4moe.expert_feed_forward_length", ff_exp as u32),
        Kv::U32("glm4moe.expert_shared_count", 1),
        Kv::F32("glm4moe.expert_weights_scale", 2.5),
        Kv::Bool("glm4moe.expert_weights_norm", true),
        Kv::U32("glm4moe.context_length", 256),
        Kv::F32("glm4moe.rope.freq_base", 1000000.0),
        Kv::F32("glm4moe.attention.layer_norm_rms_epsilon", 1e-5),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn glm4moe_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-glm4moe-synth-{}.gguf", std::process::id()));
    build_glm4moe(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let m = cfg.moe.unwrap();
    assert!(m.sigmoid && m.leading_dense == 1 && m.n_ff_shexp == 32 && cfg.rope_mode == 1 && !cfg.has_post_norms);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err_cpu < 1e-5, "glm4moe CPU batched != per-token (err={err_cpu})");

    verify_vk_and_hip("glm4moe", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

/// `nld`: as Nemotron-Labs-Diffusion, with queries that grow with the position and a mask token.
fn build_mistral3(path: &std::path::Path, nld: bool) {
    let mut r = Rng(0x3333_7788_99AA_BBCC);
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
    let n_layer = 2usize;
    let ff = 64usize;
    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        ts.push(ones(p("attn_norm.weight"), E));
        ts.push(mat(p("attn_q.weight"), &[e, hd * NH as u64]));
        ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
        ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        ts.push(ones(p("ffn_norm.weight"), E));
        ts.push(mat(p("ffn_gate.weight"), &[e, ff as u64]));
        ts.push(mat(p("ffn_up.weight"), &[e, ff as u64]));
        ts.push(mat(p("ffn_down.weight"), &[ff as u64, e]));
    }
    ts.push(ones("output_norm.weight".into(), E));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    let mut kvs = vec![
        Kv::Str("general.architecture", "mistral3".into()),
        Kv::U32("mistral3.block_count", n_layer as u32),
        Kv::U32("mistral3.embedding_length", E as u32),
        Kv::U32("mistral3.attention.head_count", NH as u32),
        Kv::U32("mistral3.attention.head_count_kv", NKV as u32),
        Kv::U32("mistral3.attention.key_length", HD as u32),
        Kv::U32("mistral3.attention.sliding_window", 4),
        Kv::F32("mistral3.attention.scale", 0.2),
        Kv::U32("mistral3.feed_forward_length", ff as u32),
        Kv::U32("mistral3.context_length", 256),
        Kv::F32("mistral3.rope.freq_base", 1000000.0),
        Kv::F32("mistral3.attention.layer_norm_rms_epsilon", 1e-5),
    ];
    if nld {
        kvs.extend([
            Kv::Str("mistral3.rope.scaling.type", "yarn".into()),
            Kv::F32("mistral3.rope.scaling.factor", 16.0),
            Kv::F32("mistral3.rope.scaling.yarn_log_multiplier", 1.0),
            Kv::U32("mistral3.rope.scaling.original_context_length", 4),
            Kv::F32("mistral3.attention.temperature_scale", 0.7),
            Kv::U32("nemotron_labs.diffusion.block_length", 32),
            Kv::U32("tokenizer.ggml.mask_token_id", 7),
        ]);
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn mistral3_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-mistral3-synth-{}.gguf", std::process::id()));
    build_mistral3(&path, false);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.rope_mode == 0 && cfg.moe.is_none() && cfg.attn_scale == Some(0.2));

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err_cpu < 1e-5, "mistral3 CPU batched != per-token (err={err_cpu})");

    verify_vk_and_hip("mistral3", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

/// The diffusion variant: growing queries on every path, and drafts that leave no trace in what follows.
#[test]
fn mask_drafting_mistral3_cpu_and_vk_match() {
    let path = std::env::temp_dir().join(format!("ocak-nld-synth-{}.gguf", std::process::id()));
    build_mistral3(&path, true);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.attn_temp, Some((0.7, 4)));
    assert_eq!(cfg.mask_drafts.map(|m| (m.mask_token, m.block)), Some((7, 32)));
    assert!((cfg.query_scale(9) - (1.0 + 0.7 * 3f32.ln())).abs() < 1e-6 && cfg.query_scale(3) == 1.0);

    let want = logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    let batched = logits_batched(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    assert_logits_match("CPU batched", &want, &batched);
    let mut plain = cfg.clone();
    plain.attn_temp = None;
    let other = logits_per_token(&mut CpuExec::new(g.clone(), plain, 4).unwrap());
    assert!(
        want.iter().zip(&other).any(|(a, b)| (a - b).abs() > 1e-3),
        "the scale has no effect"
    );

    #[cfg(feature = "vulkan")]
    {
        let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut vk) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None)) {
            assert_logits_match("VK per token", &want, &logits_per_token(&mut vk));
            assert_logits_match("VK batched", &want, &logits_batched(&mut vk));
            let toks = tokens();
            let (k, n) = (6, toks.len());
            let out = |logits| Out { logits, hidden: false };
            vk.forward_batch(&toks[..k], 0, &PT, out(false)).unwrap();
            let drafts = vk.self_draft(toks[k], k, 3, &PT).unwrap();
            assert_eq!(drafts.len(), 3);
            assert_eq!(drafts, vk.self_draft(toks[k], k, 3, &PT).unwrap());
            let (rows, _) = vk.forward_verify_logits(&toks[k..k + 3], k, &PT).unwrap().unwrap();
            let mut cpu = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
            for (i, &t) in toks[..k + 3].iter().enumerate() {
                cpu.forward(t, i, &PT, out(true)).unwrap();
                if i >= k {
                    // Not the argmax: two logits of this random model are almost equal.
                    let far = |(a, b): (&f32, &f32)| (a - b).abs() > 0.02 * a.abs().max(1.0);
                    assert!(!cpu.logits().iter().zip(&rows[i - k]).any(far), "VK verify, row {}", i - k);
                }
            }
            vk.self_draft(toks[k + 3], k + 3, 3, &PT).unwrap();
            vk.forward_batch(&toks[k + 3..n], k + 3, &PT, out(true)).unwrap();
            assert_logits_match("VK after drafting", &want, vk.logits());
        }
    }
    verify_vk_and_hip("growing queries", &g, &cfg, &want, 0);
    let _ = std::fs::remove_file(&path);
}

/// `mtp`: with a multi-token-prediction head, itself a mixture of experts.
fn build_qwen35moe(path: &std::path::Path, mtp: bool) {
    let mut r = Rng(0x3535_AABB_CCDD_EEFF);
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
    let n_layer = 2usize; // layer 0 = DeltaNet, layer 1 = FullAttn (full_attention_interval = 2)
    let n_exp = 8usize;
    let n_used = 2usize;
    let ff_exp = 32usize;
    let ff_sh = 32usize;
    let ssm_k = 2usize;
    let ssm_v = 4usize;
    let ssm_d = 32usize;
    let ssm_conv = 4usize;
    let key_dim = ssm_k * ssm_d;
    let val_dim = ssm_v * ssm_d;
    let conv_dim = 2 * key_dim + val_dim;

    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for l in 0..n_layer + usize::from(mtp) {
        let p = |s: &str| format!("blk.{l}.{s}");
        if l == n_layer {
            ts.push(mat(p("nextn.eh_proj.weight"), &[2 * e, e]));
            ts.extend(["enorm", "hnorm", "shared_head_norm"].map(|n| ones(p(&format!("nextn.{n}.weight")), E)));
        }
        ts.push(ones(p("attn_norm.weight"), E));
        if l == 0 {
            // Gated DeltaNet layer
            ts.push(mat(p("attn_qkv.weight"), &[e, conv_dim as u64]));
            ts.push(mat(p("attn_gate.weight"), &[e, val_dim as u64]));
            ts.push(mat(p("ssm_conv1d.weight"), &[ssm_conv as u64, conv_dim as u64]));
            ts.push(mat(p("ssm_dt.bias"), &[ssm_v as u64]));
            ts.push(T {
                name: p("ssm_a"),
                dims: vec![ssm_v as u64],
                data: vec![-0.5; ssm_v],
                rotate: false,
            });
            ts.push(mat(p("ssm_beta.weight"), &[e, ssm_v as u64]));
            ts.push(mat(p("ssm_alpha.weight"), &[e, ssm_v as u64]));
            ts.push(ones(p("ssm_norm.weight"), ssm_d));
            ts.push(mat(p("ssm_out.weight"), &[val_dim as u64, e]));
        } else {
            // FullAttn with interleaved Q+gate
            ts.push(mat(p("attn_q.weight"), &[e, (hd * NH as u64) * 2]));
            ts.push(mat(p("attn_k.weight"), &[e, hd * NKV as u64]));
            ts.push(mat(p("attn_v.weight"), &[e, hd * NKV as u64]));
            ts.push(ones(p("attn_q_norm.weight"), HD));
            ts.push(ones(p("attn_k_norm.weight"), HD));
            ts.push(mat(p("attn_output.weight"), &[hd * NH as u64, e]));
        }
        ts.push(ones(p("post_attention_norm.weight"), E));
        // Softmax MoE + sigmoid-gated shared expert
        ts.push(mat(p("ffn_gate_inp.weight"), &[e, n_exp as u64]));
        ts.push(mat(p("ffn_gate_exps.weight"), &[e, ff_exp as u64, n_exp as u64]));
        ts.push(mat(p("ffn_up_exps.weight"), &[e, ff_exp as u64, n_exp as u64]));
        ts.push(mat(p("ffn_down_exps.weight"), &[ff_exp as u64, e, n_exp as u64]));
        ts.push(mat(p("ffn_gate_inp_shexp.weight"), &[e]));
        ts.push(mat(p("ffn_gate_shexp.weight"), &[e, ff_sh as u64]));
        ts.push(mat(p("ffn_up_shexp.weight"), &[e, ff_sh as u64]));
        ts.push(mat(p("ffn_down_shexp.weight"), &[ff_sh as u64, e]));
    }
    ts.push(ones("output_norm.weight".into(), E));
    ts.push(mat("output.weight".into(), &[e, V as u64]));
    let kvs = vec![
        Kv::Str("general.architecture", "qwen35moe".into()),
        Kv::U32("qwen35moe.block_count", n_layer as u32 + u32::from(mtp)),
        Kv::U32("qwen35moe.nextn_predict_layers", mtp.into()),
        Kv::U32("qwen35moe.embedding_length", E as u32),
        Kv::U32("qwen35moe.attention.head_count", NH as u32),
        Kv::U32("qwen35moe.attention.head_count_kv", NKV as u32),
        Kv::U32("qwen35moe.attention.key_length", HD as u32),
        Kv::U32("qwen35moe.full_attention_interval", 2),
        Kv::U32("qwen35moe.ssm.conv_kernel", ssm_conv as u32),
        Kv::U32("qwen35moe.ssm.state_size", ssm_d as u32),
        Kv::U32("qwen35moe.ssm.group_count", ssm_k as u32),
        Kv::U32("qwen35moe.ssm.time_step_rank", ssm_v as u32),
        Kv::U32("qwen35moe.ssm.inner_size", val_dim as u32),
        Kv::U32("qwen35moe.feed_forward_length", ff_exp as u32),
        Kv::U32("qwen35moe.expert_count", n_exp as u32),
        Kv::U32("qwen35moe.expert_used_count", n_used as u32),
        Kv::U32("qwen35moe.expert_feed_forward_length", ff_exp as u32),
        Kv::U32("qwen35moe.expert_shared_feed_forward_length", ff_sh as u32),
        Kv::U32("qwen35moe.context_length", 256),
        Kv::F32("qwen35moe.rope.freq_base", 10000000.0),
        Kv::F32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn qwen35moe_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-qwen35moe-synth-{}.gguf", std::process::id()));
    build_qwen35moe(&path, false);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let m = cfg.moe.unwrap();
    assert!(!m.sigmoid && m.n_ff_shexp == 32 && cfg.is_hybrid);

    let mut cpu_pt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let mut cpu_bt = CpuExec::new(g.clone(), cfg.clone(), 4).unwrap();
    let a = logits_per_token(&mut cpu_pt);
    let b = logits_batched(&mut cpu_bt);
    assert!(a.iter().all(|v| v.is_finite()));
    let err_cpu = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err_cpu < 1e-5, "qwen35moe CPU batched != per-token (err={err_cpu})");

    verify_vk_and_hip("qwen35moe", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

/// The draft head of a mixture-of-experts model gives the same logits on the GPU, from VRAM and through the expert cache.
#[test]
fn qwen35moe_draft_head_matches() {
    use ocak_engine::mtp::MtpDrafter;
    let path = std::env::temp_dir().join(format!("ocak-qwen35moe-mtp-synth-{}.gguf", std::process::id()));
    build_qwen35moe(&path, true);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layer, 2);
    let head = || MtpDrafter::try_load(g.clone(), cfg.clone(), 64).unwrap().unwrap();
    let hidden = |i: usize| -> Vec<f32> { (0..E).map(|j| ((i * 31 + j * 17) % 23) as f32 / 11.0 - 1.0).collect() };
    let run = |m: &mut MtpDrafter| -> Vec<Vec<f32>> {
        m.reset();
        let warm: Vec<_> = (0..3).map(hidden).collect();
        assert_eq!(m.warmup_kv_batch(&warm, &[1, 2, 3], 0).unwrap(), 3);
        (3..12).map(|i| m.draft_logits(&hidden(i), i as u32 + 1, i).unwrap()).collect()
    };
    let mut cpu = head();
    assert!(cpu.is_moe());
    let want = run(&mut cpu);
    assert!(want.iter().flatten().all(|v| v.is_finite()));

    #[cfg(feature = "vulkan")]
    {
        let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(vk) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, 0, None)) {
            for host_experts in [false, true] {
                let mut m = head();
                let (ctx, buf, ty, k, rows) = vk.mtp_gpu_shared().unwrap();
                m.attach_gpu(ctx, buf, ty, k, rows, host_experts).unwrap();
                for (i, (a, b)) in want.iter().zip(run(&mut m)).enumerate() {
                    assert_logits_match(&format!("draft {i}, experts in host memory: {host_experts}"), a, &b);
                    let best = (0..b.len()).max_by(|&x, &y| b[x].total_cmp(&b[y])).unwrap();
                    assert_eq!(m.draft_token(&hidden(i + 3), i as u32 + 4, i + 3).unwrap(), best as u32);
                }
            }
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// `heads` of width `hd`, attending the `top_k` positions that an indexer of `idx_h` heads of width `idx_d` picks.
fn build_nemochonk(path: &std::path::Path, (heads, hd): (usize, usize), (idx_h, idx_d): (usize, usize), top_k: u32) {
    let mut r = Rng(0x5E0C_404C_1122_3344);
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
    let zeros = |name: String, n: usize| T {
        name,
        dims: vec![n as u64],
        data: vec![0.0; n],
        rotate: false,
    };
    let hc_read_w = |name: String| T {
        name,
        dims: vec![3],
        data: vec![0.5, 0.3, 0.2],
        rotate: false,
    };
    let hc_mix_w = |name: String| T {
        name,
        dims: vec![3, 3],
        data: vec![0.8, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8],
        rotate: false,
    };

    let e = E as u64; // 64
    let (nh, hd) = (heads as u64, hd as u64);
    let n_layer = 3usize; // 0 = GDP+Dense, 1 = GDP+MoE, 2 = MQA+MoE
    let ff_dense = 64usize;
    let ff_exp = 32usize;
    let n_exp = 16usize;
    let n_used = 4usize;
    let lat = 32usize;
    let ssm_h = 2usize;
    let ssm_d = 32usize;
    let ssm_v = 32usize; // 32 so v_dim % 32 == 0 for RPW=32 in gdp_step
    let ssm_r = 3usize;
    let ssm_k = 4usize;
    let hd_tot = ssm_h * ssm_d;
    let hv_tot = ssm_h * ssm_v;
    let conv_ch = hd_tot + ssm_r * (hd_tot + hv_tot);

    let mut ts = vec![mat("token_embd.weight".into(), &[e, V as u64])];
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        ts.push(ones(p("attn_norm.weight"), E));
        ts.push(hc_read_w(p("hc_attn_read.weight")));
        ts.push(hc_read_w(p("hc_attn_write.weight")));
        ts.push(hc_mix_w(p("hc_attn_mix.weight")));

        if l < 2 {
            // GDP layer
            ts.push(mat(p("attn_q.weight"), &[e, hd_tot as u64]));
            ts.push(mat(p("attn_k.weight"), &[e, (hd_tot * ssm_r) as u64]));
            ts.push(mat(p("attn_v.weight"), &[e, (hv_tot * ssm_r) as u64]));
            ts.push(mat(p("attn_output.weight"), &[hv_tot as u64, e]));
            ts.push(mat(p("attn_gate.weight"), &[e, hv_tot as u64]));
            ts.push(mat(p("ssm_conv1d.weight"), &[ssm_k as u64, conv_ch as u64]));
            ts.push(mat(p("ssm_alpha.weight"), &[e, ssm_h as u64]));
            ts.push(mat(p("ssm_beta.weight"), &[e, (ssm_h * ssm_r) as u64]));
            ts.push(T {
                name: p("ssm_a.weight"),
                dims: vec![ssm_h as u64],
                data: vec![-0.5; ssm_h],
                rotate: false,
            });
            ts.push(zeros(p("ssm_dt.bias"), ssm_h));
            ts.push(ones(p("ssm_norm.weight"), hv_tot));
        } else {
            // MQA layer (head_count_kv = 1)
            ts.push(mat(p("attn_q.weight"), &[e, hd * nh]));
            ts.push(mat(p("attn_k.weight"), &[e, hd]));
            ts.push(mat(p("attn_v.weight"), &[e, hd]));
            ts.push(mat(p("attn_output.weight"), &[hd * nh, e]));
            ts.push(ones(p("indexer.q_norm.weight"), E));
            ts.push(zeros(p("indexer.q_norm.bias"), E));
            ts.push(ones(p("indexer.k_norm.weight"), idx_d));
            ts.push(zeros(p("indexer.k_norm.bias"), idx_d));
            ts.push(mat(p("indexer.attn_q_b.weight"), &[e, (idx_d * idx_h) as u64]));
            ts.push(mat(p("indexer.attn_k.weight"), &[e, idx_d as u64]));
            ts.push(mat(p("indexer.proj.weight"), &[e, idx_h as u64]));
        }

        ts.push(ones(p("ffn_norm.weight"), E));
        ts.push(hc_read_w(p("hc_ffn_read.weight")));
        ts.push(hc_read_w(p("hc_ffn_write.weight")));
        ts.push(hc_mix_w(p("hc_ffn_mix.weight")));
        if l == 0 {
            ts.push(mat(p("ffn_up.weight"), &[e, ff_dense as u64]));
            ts.push(mat(p("ffn_down.weight"), &[ff_dense as u64, e]));
        } else {
            ts.push(hc_read_w(p("hc_moe_read.weight")));
            ts.push(ones(p("ffn_pre_exp_norm.weight"), E));
            ts.push(mat(p("ffn_gate_inp.weight"), &[e, n_exp as u64]));
            ts.push(mat(p("exp_probs_b.bias"), &[n_exp as u64]));
            ts.push(mat(p("ffn_latent_down.weight"), &[e, lat as u64]));
            ts.push(mat(p("ffn_latent_up.weight"), &[lat as u64, e]));
            ts.push(ones(p("ffn_routed_norm.weight"), lat));
            ts.push(mat(p("ffn_up_exps.weight"), &[lat as u64, ff_exp as u64, n_exp as u64]));
            ts.push(mat(p("ffn_down_exps.weight"), &[ff_exp as u64, lat as u64, n_exp as u64]));
            ts.push(mat(p("ffn_up_shexp.weight"), &[e, ff_exp as u64]));
            ts.push(mat(p("ffn_down_shexp.weight"), &[ff_exp as u64, e]));
        }
    }
    ts.push(ones("output_norm.weight".into(), E));
    ts.push(hc_read_w("hc_head_read.weight".into()));
    ts.push(mat("output.weight".into(), &[e, V as u64]));

    let kvs = vec![
        Kv::Str("general.architecture", "nemochonk".into()),
        Kv::U32("nemochonk.block_count", n_layer as u32),
        Kv::U32("nemochonk.embedding_length", E as u32),
        Kv::U32("nemochonk.attention.head_count", nh as u32),
        Kv::Ints("nemochonk.attention.head_count_kv", vec![0, 0, 1]),
        Kv::U32("nemochonk.attention.key_length", hd as u32),
        Kv::U32("nemochonk.attention.value_length", hd as u32),
        Kv::Ints("nemochonk.feed_forward_length", vec![ff_dense as i32, 0, 0]),
        Kv::Ints("nemochonk.expert_feed_forward_length", vec![0, ff_exp as i32, ff_exp as i32]),
        Kv::U32("nemochonk.expert_count", n_exp as u32),
        Kv::U32("nemochonk.expert_used_count", n_used as u32),
        Kv::U32("nemochonk.expert_shared_count", 1),
        Kv::U32("nemochonk.moe_latent_size", lat as u32),
        Kv::F32("nemochonk.expert_weights_scale", 3.16),
        Kv::Bool("nemochonk.expert_weights_norm", true),
        Kv::U32("nemochonk.expert_gating_func", 2),
        Kv::Str("nemochonk.router_bias_space", "score".into()),
        Kv::U32("nemochonk.hyper_connection.count", 3),
        Kv::U32("nemochonk.ssm.conv_kernel", ssm_k as u32),
        Kv::U32("nemochonk.ssm.group_count", ssm_h as u32),
        Kv::U32("nemochonk.ssm.state_size", ssm_d as u32),
        Kv::U32("nemochonk.ssm.time_step_rank", ssm_h as u32),
        Kv::U32("nemochonk.ssm.inner_size", hv_tot as u32),
        Kv::U32("nemochonk.attention.indexer.head_count", idx_h as u32),
        Kv::U32("nemochonk.attention.indexer.key_length", idx_d as u32),
        Kv::U32("nemochonk.attention.indexer.top_k", top_k),
        Kv::U32("nemochonk.context_length", 256),
        Kv::F32("nemochonk.rope.freq_base", 10000.0),
        Kv::F32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5),
        Kv::F32("nemochonk.attention.layer_norm_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn nemochonk_cpu_and_vk_match() {
    let path = std::env::temp_dir().join(format!("ocak-nemochonk-synth-{}.gguf", std::process::id()));
    build_nemochonk(&path, (NH, HD), (2, 16), 2048);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let toks = tokens();

    let mut cpu = ocak_engine::nemochonk_exec::NemoChonkCpuExec::new(g.clone(), 64).unwrap();
    for (i, &t) in toks.iter().enumerate() {
        cpu.forward(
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
    let cpu_ref = cpu.logits().to_vec();
    assert!(cpu_ref.iter().all(|v| v.is_finite()));

    #[cfg(feature = "vulkan")]
    if ocak_vk::VkContext::new().is_ok() {
        let mut vk_pt = ocak_engine::nemochonk_vk::NemoChonkVkExec::new(g.clone(), 64).unwrap();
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
        assert_logits_match("nemochonk VK per-token vs CPU", &cpu_ref, vk_pt.logits());

        let mut vk_bt = ocak_engine::nemochonk_vk::NemoChonkVkExec::new(g.clone(), 64).unwrap();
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
        assert_logits_match("nemochonk VK batched vs CPU", &cpu_ref, vk_bt.logits());
    }
    let _ = std::fs::remove_file(&path);
}

/// Past `top_k` tokens every token attends only the positions its indexer picks: the same ones on the GPU as on the CPU, token by
/// token, in one batch, in batches that start before and after the limit, and in a slot step with another sequence.
#[test]
fn nemochonk_sparse_attention_matches() {
    // The shape of the released model has a score shader of its own.
    for indexer in [(2, 16), (4, 128)] {
        sparse_attention_matches(indexer);
    }
}

fn sparse_attention_matches(indexer: (usize, usize)) {
    let path = std::env::temp_dir().join(format!("ocak-nemochonk-sparse-{}-{}.gguf", indexer.0, std::process::id()));
    build_nemochonk(&path, (16, 256), indexer, 64);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let toks: Vec<u32> = (0..200usize).map(|i| ((i * i * 7 + i * 13 + 5) % V) as u32).collect();
    // The cache holds rounded keys and values, and the weights are random: near ties between tokens may fall either way, so this
    // does not compare the best token.
    let error = |a: &[f32], b: &[f32]| {
        let peak = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0f32, |m, (x, y)| worse(m, (x - y).abs())) / peak
    };
    let close = |what: &str, a: &[f32], b: &[f32]| {
        let err = error(a, b);
        assert!(err < 0.03, "{what}: max err {err}");
    };
    let out = |logits| Out { logits, hidden: false };
    let mut cpu = ocak_engine::nemochonk_exec::NemoChonkCpuExec::new(g.clone(), 256).unwrap();
    let mut want = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        cpu.forward(t, i, &PT, out(true)).unwrap();
        want.push(cpu.logits().to_vec());
    }
    #[cfg(feature = "vulkan")]
    if ocak_vk::VkContext::new().is_ok() {
        use ocak_engine::nemochonk_vk::NemoChonkVkExec;
        let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let new = || NemoChonkVkExec::new(g.clone(), 256).unwrap();
        let n = toks.len();
        let mut errors = Vec::new();
        let mut vk = new();
        for (i, &t) in toks.iter().enumerate() {
            vk.forward(t, i, &PT, out(true)).unwrap();
            errors.push(error(&want[i], vk.logits()));
        }
        // Where the last position picked and the next one score the same but for rounding, another one may be picked.
        let off = errors.iter().filter(|&&e| e > 0.03).count();
        assert!(off <= 4, "{off} of {n} tokens differ: {errors:?}");
        for split in [0, 10, 64, 65, 130, 197] {
            let mut vk = new();
            if split > 0 {
                vk.forward_batch(&toks[..split], 0, &PT, out(true)).unwrap();
                close(&format!("first {split}"), &want[split - 1], vk.logits());
            }
            vk.forward_batch(&toks[split..], split, &PT, out(true)).unwrap();
            close(&format!("after {split}"), &want[n - 1], vk.logits());
        }
        // One sequence below the limit and one above it share the steps.
        let mut vk = new();
        for (id, len) in [(0, 150), (1, 62)] {
            assert!(vk.slot_state_alloc(id).unwrap());
            vk.reset_recurrent().unwrap();
            vk.forward_batch(&toks[..len], 0, &PT, out(true)).unwrap();
            vk.slot_state_save(id).unwrap();
        }
        for k in 0..6 {
            let step = |rec_slot: usize, pos: usize| ocak_engine::exec::SlotStep {
                token: toks[pos],
                pos,
                page_table: &PT,
                rec_slot,
                rope_delta: 0,
                swa_lease: 0,
            };
            let rows = vk.forward_multi_slot(&[step(0, 150 + k), step(1, 62 + k)]).unwrap().unwrap();
            close(&format!("slot 0, step {k}"), &want[150 + k], &rows[0]);
            close(&format!("slot 1, step {k}"), &want[62 + k], &rows[1]);
        }
        // The keys travel with a parked sequence.
        vk.slot_state_load(0).unwrap();
        assert!(vk.park_sequence(0, 156).unwrap());
        vk.reset_recurrent().unwrap();
        vk.forward_batch(&toks[20..190], 0, &PT, out(false)).unwrap();
        assert!(vk.unpark_sequence(0).unwrap());
        vk.forward_batch(&toks[156..], 156, &PT, out(true)).unwrap();
        close("after parking", &want[n - 1], vk.logits());
    }
    let _ = std::fs::remove_file(&path);
}

/// The linear state NemoChonk exports for prefix reuse resumes a sequence exactly: prefill a prefix, export, run
/// unrelated tokens over the same positions, import, and the rest of the prompt gives bit-identical logits to an
/// uninterrupted run with the same split.
#[cfg(feature = "vulkan")]
#[test]
fn nemochonk_vk_linear_state_round_trip() {
    if ocak_vk::VkContext::new().is_err() {
        return;
    }
    let path = std::env::temp_dir().join(format!("ocak-nemochonk-state-{}.gguf", std::process::id()));
    build_nemochonk(&path, (NH, HD), (2, 16), 2048);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let toks = tokens();
    let k = 9;
    let (no, last) = (
        Out {
            logits: false,
            hidden: false,
        },
        Out {
            logits: true,
            hidden: false,
        },
    );

    let mut plain = ocak_engine::nemochonk_vk::NemoChonkVkExec::new(g.clone(), 64).unwrap();
    plain.forward_batch(&toks[..k], 0, &PT, no).unwrap();
    plain.forward_batch(&toks[k..], k, &PT, last).unwrap();
    let want = plain.logits().to_vec();

    let mut ex = ocak_engine::nemochonk_vk::NemoChonkVkExec::new(g.clone(), 64).unwrap();
    ex.forward_batch(&toks[..k], 0, &PT, no).unwrap();
    let blob = ex.export_linear_state().unwrap().expect("nemochonk exports its linear state");
    let other: Vec<u32> = toks.iter().rev().copied().collect();
    ex.forward_batch(&other[..k], k, &PT, last).unwrap();
    assert!(!ex.import_linear_state(&blob[1..]).unwrap(), "a blob of the wrong size is refused");
    assert!(ex.import_linear_state(&blob).unwrap());
    ex.forward_batch(&toks[k..], k, &PT, last).unwrap();
    assert_eq!(ex.logits(), &want[..], "resumed logits differ from the uninterrupted run");
    let _ = std::fs::remove_file(&path);
}

/// A small Dory 2.0: input block `M*-`, `M*-` looped 3 times, output block `-M`; 4 value heads on 2 key heads.
fn build_dory2(path: &std::path::Path, pattern: &str, k_heads: u32) {
    let mut r = Rng(0xD0A7_404C_1122_3344);
    let mut ts = Vec::new();
    let mut mat = |name: String, dims: &[usize], scale: f32| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| r.next() * scale).collect(),
            rotate: false,
        });
    };
    let [hv, hk, d, v_dim, r_steps, cond, rank, ff] = [4usize, 2, 16, 32, 3, 8, 6, 48];
    let (kd, vd, qd) = (hk * d, hv * v_dim, NH * HD);
    mat("token_embd.weight".into(), &[E, V], 1.0);
    mat("output.weight".into(), &[E, V], 1.0);
    mat("output_norm.weight".into(), &[E], 1.0);
    let mut linear = |name: String, i: usize, o: usize| {
        mat(format!("{name}.weight"), &[i, o], 0.3);
        mat(format!("{name}.bias"), &[o], 0.3);
    };
    linear("loop_cond_up".into(), 2 * cond, cond);
    linear("loop_cond_down".into(), cond, cond);
    for n in ["loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix"] {
        linear(n.into(), cond, E);
    }
    linear("state_update".into(), E, E);
    for l in 3..8 {
        for n in ["loop_gamma", "loop_beta", "loop_gate"] {
            linear(format!("blk.{l}.{n}"), cond, E);
        }
        linear(format!("blk.{l}.loop_adapter_gate"), cond, rank);
    }
    mat("loop_entry_norm.weight".into(), &[E], 1.0);
    mat("state_alpha.weight".into(), &[E], 1.0);
    for (l, kind) in "M*-M*--M".chars().enumerate() {
        let mut m = |s: &str, dims: &[usize]| mat(format!("blk.{l}.{s}"), dims, 1.0);
        m("attn_norm.weight", &[E]);
        if l >= 3 {
            m("loop_adapter_down.weight", &[E, rank]);
            m("loop_adapter_up.weight", &[rank, E]);
        }
        match kind {
            'M' => {
                m("attn_q.weight", &[E, kd]);
                m("attn_k.weight", &[E, r_steps * kd]);
                m("attn_v.weight", &[E, r_steps * vd]);
                m("attn_gate.weight", &[E, vd]);
                m("ssm_alpha.weight", &[E, hv]);
                m("ssm_beta.weight", &[E, r_steps * hv]);
                m("ssm_conv1d.weight", &[4, kd + r_steps * (kd + vd)]);
                m("ssm_a", &[hv]);
                m("ssm_dt.bias", &[hv]);
                m("ssm_norm.weight", &[vd]);
                m("ssm_out.weight", &[vd, E]);
            }
            '*' => {
                m("attn_q.weight", &[E, qd]);
                m("attn_k.weight", &[E, HD]);
                m("attn_v.weight", &[E, HD]);
                m("attn_output.weight", &[qd, E]);
            }
            _ => {
                m("ffn_up.weight", &[E, ff]);
                m("ffn_down.weight", &[ff, E]);
            }
        }
    }
    let mut kvs = vec![
        Kv::Str("general.architecture", "dory2".into()),
        Kv::Str("dory2.layer_pattern", pattern.into()),
        Kv::Str("dory2.recurrent_kv_cache_mode", "per_loop".into()),
        Kv::Bool("dory2.loop_input_mixing", true),
        Kv::F32("dory2.attention.layer_norm_rms_epsilon", 1e-5),
    ];
    for (k, v) in [
        ("dory2.block_count", 8),
        ("dory2.input_layer_count", 3),
        ("dory2.recurrent_layer_count", 3),
        ("dory2.output_layer_count", 2),
        ("dory2.num_loops", 3),
        ("dory2.loop_conditioning.max_loops", 4),
        ("dory2.loop_conditioning.hidden_size", cond as u32),
        ("dory2.loop_adapter_rank", rank as u32),
        ("dory2.context_length", 256),
        ("dory2.embedding_length", E as u32),
        ("dory2.feed_forward_length", ff as u32),
        ("dory2.attention.head_count", NH as u32),
        ("dory2.attention.head_count_kv", 1),
        ("dory2.attention.key_length", HD as u32),
        ("dory2.attention.value_length", HD as u32),
        ("dory2.ssm.conv_kernel", 4),
        ("dory2.ssm.inner_size", vd as u32),
        ("dory2.ssm.state_size", d as u32),
        ("dory2.ssm.time_step_rank", hv as u32),
        ("dory2.ssm.group_count", k_heads),
        ("dory2.ssm.householder_count", r_steps as u32),
    ] {
        kvs.push(Kv::U32(k, v));
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn dory2_cpu_and_vk_match() {
    let path = std::env::temp_dir().join(format!("ocak-dory2-synth-{}.gguf", std::process::id()));
    build_dory2(&path, "M*-M*--M", 2);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let toks = tokens();
    let out = |logits| Out { logits, hidden: false };
    let mut cpu = ocak_engine::dory2_exec::Dory2CpuExec::new(g.clone(), 64).unwrap();
    for (i, &t) in toks.iter().enumerate() {
        cpu.forward(t, i, &PT, out(true)).unwrap();
    }
    let want = cpu.logits().to_vec();
    assert!(want.iter().all(|v| v.is_finite()));

    #[cfg(feature = "vulkan")]
    if ocak_vk::VkContext::new().is_ok() {
        use ocak_engine::dory2_vk::Dory2VkExec;
        let mut vk = Dory2VkExec::new(g.clone(), 64).unwrap();
        for (i, &t) in toks.iter().enumerate() {
            vk.forward(t, i, &PT, out(true)).unwrap();
        }
        assert_logits_match("dory2 VK per token vs CPU", &want, vk.logits());
        // In two batches, with the state after the first one exported, overwritten and restored.
        vk.reset_recurrent().unwrap();
        let k = 9;
        vk.forward_batch(&toks[..k], 0, &PT, out(false)).unwrap();
        let state = vk.export_linear_state().unwrap().unwrap();
        vk.forward_batch(&toks[..4], k, &PT, out(true)).unwrap();
        assert!(!vk.import_linear_state(&state[1..]).unwrap());
        assert!(vk.import_linear_state(&state).unwrap());
        vk.forward_batch(&toks[k..], k, &PT, out(true)).unwrap();
        assert_logits_match("dory2 VK batched vs CPU", &want, vk.logits());
    }
    let _ = std::fs::remove_file(&path);
}

/// Metadata that does not fit the tensors is an error, not a panic or a read past a tensor.
#[test]
fn dory2_bad_metadata_is_refused() {
    let path = std::env::temp_dir().join(format!("ocak-dory2-bad-{}.gguf", std::process::id()));
    for (pattern, k_heads) in [
        ("M*-M*-", 2),
        ("M*-M*-xM", 2),
        ("**-M*--M", 2),
        ("M*-M*--M", 3),
        ("M*-M*--M", 0),
        ("M*-M*--M", 4),
    ] {
        build_dory2(&path, pattern, k_heads);
        let g = Arc::new(GgufFile::open(&path).unwrap());
        assert!(
            ocak_engine::dory2_exec::Dory2CpuExec::new(g.clone(), 64).is_err(),
            "{pattern} {k_heads}"
        );
        #[cfg(feature = "vulkan")]
        assert!(ocak_engine::dory2_vk::Dory2VkExec::new(g, 64).is_err(), "{pattern} {k_heads}");
    }
    let _ = std::fs::remove_file(&path);
}

/// A small ZAYA1 with draft heads: 3 layers, 4 query heads of 32, 4 experts. `conv_kernel` is the one in the metadata.
fn build_zaya(path: &std::path::Path, conv_kernel: u32) {
    let mut r = Rng(0x5A59_4131_1122_3344);
    let mut ts = Vec::new();
    let mut mat = |name: String, dims: &[usize], scale: f32| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| r.next() * scale).collect(),
            rotate: false,
        });
    };
    let [nh, hd, exps, ff, nr] = [4usize, 32, 4, 64, 32];
    let qk = (nh + 2) * hd;
    mat("token_embd.weight".into(), &[E, V], 1.0);
    for n in ["output_norm.weight", "res_scale_in.weight", "res_scale_in.bias"] {
        mat(n.into(), &[E], 1.0);
    }
    mat("tidar_output.weight".into(), &[E, V], 1.0);
    for n in ["dspark_markov_w1.weight", "dspark_markov_w2.weight"] {
        mat(n.into(), &[32, V], 0.5);
    }
    for l in 0..3 {
        let mut m = |s: &str, dims: &[usize]| mat(format!("blk.{l}.{s}"), dims, 1.0);
        for n in [
            "attn_norm",
            "ffn_norm",
            "attn_res_scale_hs",
            "attn_resid_scale",
            "ffn_res_scale_hs",
            "ffn_resid_scale",
        ] {
            m(&format!("{n}.weight"), &[E]);
        }
        m("attn_resid_scale.bias", &[E]);
        m("ffn_resid_scale.bias", &[E]);
        m("attn_q.weight", &[E, nh * hd]);
        m("attn_k.weight", &[E, 2 * hd]);
        m("attn_v.weight", &[E, 2 * hd]);
        m("attn_output.weight", &[nh * hd, E]);
        m("ssm_conv1d.weight", &[2, qk]);
        m("ssm_conv1d.bias", &[qk]);
        m("cca_conv_grp.weight", &[hd, hd, nh + 2, 2]);
        m("cca_conv_grp.bias", &[qk]);
        m("cca_temp.weight", &[2]);
        m("ffn_gate_inp.weight", &[E, nr]);
        if l > 0 {
            m("ffn_router_eda.weight", &[nr]);
        }
        m("ffn_router_norm.weight", &[nr]);
        for n in ["ffn_router_fc1", "ffn_router_fc2"] {
            m(&format!("{n}.weight"), &[nr, nr]);
            m(&format!("{n}.bias"), &[nr]);
        }
        m("ffn_gate_inp.bias", &[nr]);
        m("ffn_router_out.weight", &[nr, exps + 1]);
        m("exp_probs_b.bias", &[exps + 1]);
        m("ffn_gate_up_exps.weight", &[E, 2 * ff, exps]);
        m("ffn_down_exps.weight", &[ff, E, exps]);
    }
    let mut kvs = vec![
        Kv::Str("general.architecture", "zaya1".into()),
        Kv::F32("zaya1.attention.layer_norm_rms_epsilon", 1e-5),
        Kv::F32("zaya1.rope.freq_base", 10000.0),
    ];
    for (k, v) in [
        ("zaya1.block_count", 3),
        ("zaya1.context_length", 256),
        ("zaya1.embedding_length", E as u32),
        ("zaya1.attention.head_count", nh as u32),
        ("zaya1.attention.head_count_kv", 2),
        ("zaya1.attention.key_length", hd as u32),
        ("zaya1.attention.value_length", hd as u32),
        ("zaya1.rope.dimension_count", hd as u32 / 2),
        ("zaya1.expert_count", exps as u32),
        ("zaya1.expert_used_count", 1),
        ("zaya1.expert_feed_forward_length", ff as u32),
        ("zaya1.ssm.conv_kernel", conv_kernel),
        ("zaya1.router_hidden_size", nr as u32),
    ] {
        kvs.push(Kv::U32(k, v));
    }
    write_gguf(path, &kvs, &ts);
}

/// The Vulkan executor gives the CPU's logits and drafts: token by token, in batches, after a rejected draft, and next to
/// a canvas, which must not change the tokens around it.
#[test]
fn zaya_cpu_and_vk_match() {
    use ocak_engine::zaya_exec::ZayaCpuExec;
    let path = std::env::temp_dir().join(format!("ocak-zaya-synth-{}.gguf", std::process::id()));
    build_zaya(&path, 2);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let toks = tokens();
    let n = toks.len();
    let out = |logits| Out { logits, hidden: false };
    let mut cpu = ZayaCpuExec::with_drafts(g.clone(), 64, true).unwrap();
    for (i, &t) in toks.iter().enumerate() {
        cpu.forward(t, i, &PT, out(true)).unwrap();
    }
    let want = cpu.logits().to_vec();
    assert!(want.iter().all(|v| v.is_finite()));

    // Prefix, drafts, a verification with a canvas of which only the first two tokens stay, the rest of the prompt.
    let k = 6;
    let wrong: Vec<u32> = toks[k..k + 2].iter().copied().chain([toks[1], toks[2]]).collect();
    let run = |e: &mut dyn Executor| {
        e.reset_recurrent().unwrap();
        e.forward_batch(&toks[..k], 0, &PT, out(false)).unwrap();
        let first = e.self_draft(toks[k], k, 4, &PT).unwrap();
        let (rows, _) = e.forward_verify_logits(&wrong, k, &PT).unwrap().unwrap();
        e.restore_recurrent_to(1).unwrap();
        let next = e.self_draft(toks[k + 2], k + 2, 4, &PT).unwrap();
        e.forward_batch(&toks[k + 2..], k + 2, &PT, out(true)).unwrap();
        (first, next, rows, e.logits().to_vec())
    };
    let c = run(&mut cpu);
    assert_eq!((c.0.len(), c.1.len()), (4, 4));
    assert_logits_match("zaya CPU after a rejected draft", &want, &c.3);

    #[cfg(feature = "vulkan")]
    if ocak_vk::VkContext::new().is_ok() {
        let mut vk = ocak_engine::zaya_vk::ZayaVkExec::with_drafts(g.clone(), 64, true).unwrap();
        for (i, &t) in toks.iter().enumerate() {
            vk.forward(t, i, &PT, out(true)).unwrap();
        }
        assert_logits_match("zaya VK per token vs CPU", &want, vk.logits());
        vk.reset_recurrent().unwrap();
        vk.forward_batch(&toks, 0, &PT, out(true)).unwrap();
        assert_logits_match("zaya VK batched vs CPU", &want, vk.logits());
        let v = run(&mut vk);
        assert_eq!((&c.0, &c.1), (&v.0, &v.1), "drafts");
        for (c, v) in c.2.iter().zip(&v.2) {
            assert_logits_match("zaya VK verify vs CPU", c, v);
        }
        assert_logits_match("zaya VK after a rejected draft", &want, &v.3);
        // The state exported right after a rejected draft is the one before it.
        vk.reset_recurrent().unwrap();
        vk.forward_batch(&toks[..k], 0, &PT, out(false)).unwrap();
        vk.forward_verify_argmax(&wrong, k, &PT).unwrap().unwrap();
        vk.restore_recurrent_to(1).unwrap();
        let state = vk.export_linear_state().unwrap().unwrap();
        vk.forward_batch(&toks[..4], k + 2, &PT, out(true)).unwrap();
        assert!(!vk.import_linear_state(&state[1..]).unwrap());
        assert!(vk.import_linear_state(&state).unwrap());
        vk.forward_batch(&toks[k + 2..n], k + 2, &PT, out(true)).unwrap();
        assert_logits_match("zaya VK resumed", &want, vk.logits());
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn zaya_bad_metadata_is_refused() {
    let path = std::env::temp_dir().join(format!("ocak-zaya-bad-{}.gguf", std::process::id()));
    build_zaya(&path, 3);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    assert!(ocak_engine::zaya_exec::ZayaCpuExec::new(g, 64).is_err());
    let _ = std::fs::remove_file(&path);
}

/// GigaChat 4 (`gigachat4`), with its draft head, Raon-1 mini (`raon1`) or Ling 3.0 (`bailingmoe3`): one dense layer and two with experts, the second
/// one MLA. `heads` is the head count in the metadata.
fn build_delta_mla(path: &std::path::Path, arch: &'static str, heads: u32) {
    let (raon, giga) = (arch == "raon1", arch == "gigachat4");
    let mut r = Rng(0x6167_4C4F_1122_3344);
    let mut ts = Vec::new();
    let mut mat = |name: String, dims: &[usize]| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| r.next()).collect(),
            rotate: false,
        });
    };
    let [d, rank, q_rank, latent, exps, ff, ff_dense] = [128usize, 16, 32, 512, 8, 32, 96];
    let (hk, v_dim) = if !giga { (NH, 128) } else { (NH / 2, 32) };
    let (kd, vd) = (hk * d, NH * v_dim);
    let norm = |mat: &mut dyn FnMut(String, &[usize]), name: String, n: usize| {
        mat(format!("{name}.weight"), &[n]);
        if giga {
            mat(format!("{name}_gate_up.weight"), &[n, rank]);
            mat(format!("{name}_gate_down.weight"), &[rank, n]);
        }
    };
    mat("token_embd.weight".into(), &[E, V]);
    mat("output.weight".into(), &[E, V]);
    norm(&mut mat, "output_norm".into(), E);
    for l in 0..if !giga { 3 } else { 4 } {
        let p = |s: &str| format!("blk.{l}.{s}");
        for n in ["attn_norm", "ffn_norm"] {
            norm(&mut mat, p(n), E);
        }
        if l == 3 {
            for n in ["enorm", "hnorm", "shared_head_norm"] {
                norm(&mut mat, p(&format!("nextn.{n}")), E);
            }
            mat(p("nextn.eh_proj.weight"), &[2 * E, E]);
        }
        if raon {
            for s in ["attn", "ffn"] {
                mat(p(&format!("hc_{s}_fn.weight")), &[4 * E, 17]);
                mat(p(&format!("hc_{s}_base.weight")), &[17]);
                mat(p(&format!("hc_{s}_scale.weight")), &[4]);
            }
        } else if giga {
            for n in ["post_attention_norm", "post_ffw_norm"] {
                norm(&mut mat, p(n), E);
            }
        }
        if l == 1 || l == 3 {
            for (n, w) in [("attn_q_a_norm", q_rank), ("attn_kv_a_norm", latent)] {
                norm(&mut mat, p(n), w);
            }
            for (n, dims) in [
                ("attn_q_a", &[E, q_rank][..]),
                ("attn_q_b", &[q_rank, NH * 192]),
                ("attn_kv_a_mqa", &[E, latent + 64]),
                ("attn_k_b", &[128, latent, NH]),
                ("attn_v_b", &[latent, 128, NH]),
                ("attn_gate", &[E, if raon || giga { NH * 128 } else { NH }]),
                ("attn_output", &[NH * 128, E]),
            ] {
                mat(p(&format!("{n}.weight")), dims);
            }
        } else {
            mat(p("ssm_a"), &[NH]);
            mat(p("ssm_norm.weight"), &[v_dim]);
            mat(p("ssm_beta.weight"), &[E, NH]);
            if !giga {
                for (n, w) in [("q", kd), ("k", kd), ("v", vd)] {
                    mat(p(&format!("attn_{n}.weight")), &[E, w]);
                    mat(p(&format!("ssm_conv1d_{n}.weight")), &[4, 1, w]);
                }
                if raon {
                    mat(p("ssm_f_a.weight"), &[E, rank * 2]);
                    mat(p("ssm_f_b.weight"), &[rank * 2, kd]);
                    mat(p("ssm_rda.weight"), &[E, NH]);
                    mat(p("ssm_g.weight"), &[E, vd]);
                } else {
                    mat(p("ssm_f_a.weight"), &[E, kd]);
                    mat(p("ssm_g_a.weight"), &[E, vd]);
                }
                mat(p("ssm_dt.bias"), &[kd]);
                mat(p("attn_output.weight"), &[vd, E]);
            } else {
                mat(p("attn_qkv.weight"), &[E, 2 * kd + vd]);
                mat(p("ssm_conv1d.weight"), &[4, 2 * kd + vd]);
                mat(p("ssm_alpha.weight"), &[E, NH]);
                mat(p("ssm_dt.bias"), &[NH]);
                mat(p("attn_gate.weight"), &[E, vd]);
                mat(p("ssm_out.weight"), &[vd, E]);
            }
        }
        let mut glu = |s: &str, ff: usize, n: &[usize]| {
            mat(p(&format!("ffn_gate{s}.weight")), &[&[E, ff], n].concat());
            mat(p(&format!("ffn_up{s}.weight")), &[&[E, ff], n].concat());
            mat(p(&format!("ffn_down{s}.weight")), &[&[ff, E], n].concat());
        };
        if l == 0 || l == 3 {
            glu("", ff_dense, &[]);
        } else {
            glu("_exps", ff, &[exps]);
            glu("_shexp", ff, &[]);
            mat(p("ffn_gate_inp.weight"), &[E, exps]);
            mat(p("exp_probs_b.bias"), &[exps]);
        }
    }
    let mut kvs = if raon {
        vec![
            Kv::Str("general.architecture", "raon1".into()),
            Kv::Ints("raon1.attention.head_count_kv", vec![0, 1, 0]),
            Kv::F32("raon1.kda.gate_lower_bound", -5.0),
            Kv::F32("raon1.activation.situ_beta", 0.2),
            Kv::F32("raon1.activation.situ_linear_beta", 0.1),
        ]
    } else if !giga {
        vec![
            Kv::Str("general.architecture", "bailingmoe3".into()),
            Kv::Ints("bailingmoe3.attention.head_count_kv", vec![0, 1, 0]),
            Kv::F32("bailingmoe3.kda.gate_lower_bound", -5.0),
            Kv::U32("bailingmoe3.expert_group_count", 4),
            Kv::U32("bailingmoe3.expert_group_used_count", 2),
            Kv::F32("bailingmoe3.expert_weights_scale", 2.5),
            Kv::F32("bailingmoe3.rope.freq_base", 6e6),
        ]
    } else {
        vec![
            Kv::Str("general.architecture", "gigachat4".into()),
            Kv::Ints("gigachat4.attention.recurrent_layers", vec![1, 0, 1]),
            Kv::Floats("gigachat4.swiglu_clamp_exp", vec![0.05; 4]),
            Kv::U32("gigachat4.nextn_predict_layers", 1),
            Kv::F32("gigachat4.expert_weights_scale", 2.5),
            Kv::F32("gigachat4.rope.freq_base", 100000.0),
            Kv::F32("gigachat4.rope.scaling.factor", 32.0),
            Kv::F32("gigachat4.rope.scaling.yarn_log_multiplier", 0.1),
            Kv::F32("gigachat4.final_logit_softcapping", 0.5),
        ]
    };
    for (k, v) in [
        ("block_count", if !giga { 3 } else { 4 }),
        ("context_length", 256),
        ("embedding_length", E as u32),
        ("feed_forward_length", ff_dense as u32),
        ("attention.head_count", heads),
        ("attention.q_lora_rank", q_rank as u32),
        ("attention.kv_lora_rank", latent as u32),
        ("attention.key_length_mla", 192),
        ("attention.value_length_mla", 128),
        ("rope.dimension_count", 64),
        ("leading_dense_block_count", 1),
        ("expert_count", exps as u32),
        ("expert_used_count", 3),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", ff as u32),
        ("ssm.conv_kernel", 4),
        ("ssm.time_step_rank", if !giga { 2 * rank as u32 } else { NH as u32 }),
        ("kda.head_dim", d as u32),
        ("hyper_connection.count", 4),
        ("ssm.group_count", hk as u32),
        ("ssm.state_size", d as u32),
        ("ssm.inner_size", vd as u32),
    ] {
        let k = format!("{arch}.{k}");
        kvs.push(Kv::U32(k.leak(), v));
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn delta_mla_cpu_and_vk_match() {
    for arch in ["gigachat4", "raon1", "bailingmoe3"] {
        let path = std::env::temp_dir().join(format!("ocak-delta-mla-{arch}-{}.gguf", std::process::id()));
        build_delta_mla(&path, arch, NH as u32);
        let g = Arc::new(GgufFile::open(&path).unwrap());
        // Long enough for every kind of prompt batch.
        let toks: Vec<u32> = (0..104u32).map(|i| (i * 7 + i * i / 5) % V as u32).collect();
        let out = |logits| Out { logits, hidden: false };
        let mut cpu = ocak_engine::delta_mla_exec::DeltaMlaCpuExec::new(g.clone(), 128).unwrap();
        for (i, &t) in toks.iter().enumerate() {
            cpu.forward(t, i, &[], out(true)).unwrap();
        }
        let want = cpu.logits().to_vec();
        assert!(want.iter().all(|v| v.is_finite()));
        // These logits are small, so the tolerance follows their size.
        #[cfg(feature = "vulkan")]
        let close = |what: &str, got: &[f32]| {
            let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = want.iter().zip(got).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(err <= 0.004 * top, "{arch} {what}: {err} of {top}");
        };

        #[cfg(feature = "vulkan")]
        if ocak_vk::VkContext::new().is_ok() {
            let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut vk = ocak_engine::delta_mla_vk::DeltaMlaVkExec::new(g.clone(), 128).unwrap();
            for (i, &t) in toks.iter().enumerate() {
                vk.forward(t, i, &[], out(true)).unwrap();
            }
            close("VK per token vs CPU", vk.logits());
            // Batches of 84 (per-head keys), 16 (absorbed) and 4 rows, with the state after the first one restored.
            vk.reset_recurrent().unwrap();
            vk.forward_batch(&toks[..84], 0, &[], out(false)).unwrap();
            let state = vk.export_linear_state().unwrap().unwrap();
            vk.forward_batch(&toks[..4], 84, &[], out(true)).unwrap();
            assert!(vk.import_linear_state(&state).unwrap());
            vk.forward_batch(&toks[84..100], 84, &[], out(false)).unwrap();
            vk.forward_batch(&toks[100..], 100, &[], out(true)).unwrap();
            close("VK batched vs CPU", vk.logits());
            if arch != "gigachat4" {
                assert_eq!(vk.self_drafts(), 0);
                assert!(vk.forward_verify_argmax(&toks[..2], 104, &[]).unwrap().is_none());
            } else {
                check_draft_head(&mut vk, &toks);
            }
        }
        // Metadata that does not fit the tensors is an error.
        for heads in [0, 3, 8] {
            build_delta_mla(&path, arch, heads);
            let g = Arc::new(GgufFile::open(&path).unwrap());
            assert!(ocak_engine::delta_mla_exec::DeltaMlaCpuExec::new(g, 64).is_err(), "{arch} {heads}");
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// GigaChat's draft head: the rows of a verify equal single steps to the bit, a rollback leaves nothing behind, and the
/// drafts do not depend on how the text before them was run.
#[cfg(feature = "vulkan")]
fn check_draft_head(vk: &mut ocak_engine::delta_mla_vk::DeltaMlaVkExec, toks: &[u32]) {
    let logits = Out {
        logits: true,
        hidden: false,
    };
    let best = |l: &[f32]| (0..l.len()).rev().max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    let n = 10;
    vk.set_min_draft_prob(0.0);
    vk.reset_recurrent().unwrap();
    assert!(
        vk.self_draft(toks[0], 0, 2, &[]).unwrap().is_empty(),
        "drafts without any output to go by"
    );
    vk.forward_batch(&toks[..n], 0, &[], logits).unwrap();
    let (mut single, mut drafts) = (Vec::new(), Vec::new());
    for p in n..toks.len() {
        drafts.push(vk.self_draft(toks[p], p, 2, &[]).unwrap());
        assert_eq!(drafts[p - n].len(), 2);
        vk.forward(toks[p], p, &[], logits).unwrap();
        single.push(vk.logits().to_vec());
    }
    for kept in 1..=3 {
        vk.reset_recurrent().unwrap();
        vk.forward_batch(&toks[..n], 0, &[], logits).unwrap();
        let mut p = n;
        while p + 3 <= toks.len() {
            // The head has not seen the last few verifies when it drafts.
            if p % 5 < 2 {
                assert_eq!(
                    vk.self_draft(toks[p], p, 2, &[]).unwrap(),
                    drafts[p - n],
                    "drafts at {p}, {kept} kept"
                );
            }
            let mut rows = toks[p..p + 3].to_vec();
            for t in &mut rows[kept..] {
                *t = (*t + 1) % V as u32;
            }
            if p % 2 == 0 {
                let got = vk.forward_verify_logits(&rows, p, &[]).unwrap().unwrap().0;
                for (i, l) in got.iter().take(kept).enumerate() {
                    assert!(*l == single[p + i - n], "row {i} at {p}, {kept} kept");
                }
            } else {
                let got = vk.forward_verify_argmax(&rows, p, &[]).unwrap().unwrap().0;
                let want: Vec<u32> = (0..kept).map(|i| best(&single[p + i - n])).collect();
                assert_eq!(got[..kept], want[..], "at {p}, {kept} kept");
            }
            vk.restore_recurrent_to(kept - 1).unwrap();
            p += kept;
        }
        vk.forward(toks[p], p, &[], logits).unwrap();
        assert!(vk.logits() == &single[p - n][..], "a step after a rollback, {kept} kept");
    }
    // Another sequence of the same length: nothing of this one is used.
    vk.reset_recurrent().unwrap();
    assert!(vk.self_draft(toks[50], 50, 2, &[]).unwrap().is_empty());
}

/// LFM2 MoE: short convolutions and attention, a leading dense layer, then sigmoid-routed experts with a selection bias.
fn build_lfm2moe(path: &std::path::Path) {
    let mut r = Rng(0x1F2A_0E88_5511_2233);
    let mut ts = Vec::new();
    let mut mat = |name: String, dims: &[usize], one: bool| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| if one { 1.0 } else { r.next() }).collect(),
            rotate: false,
        });
    };
    let (kv, n_exp, ff_dense) = ([0usize, NKV, 0, NKV], 8usize, 96usize);
    mat("token_embd.weight".into(), &[E, V], false);
    mat("token_embd_norm.weight".into(), &[E], true);
    for (l, &nkv) in kv.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        mat(p("attn_norm"), &[E], true);
        mat(p("ffn_norm"), &[E], true);
        if nkv == 0 {
            mat(p("shortconv.conv"), &[3, E], false);
            mat(p("shortconv.in_proj"), &[E, 3 * E], false);
            mat(p("shortconv.out_proj"), &[E, E], false);
        } else {
            mat(p("attn_q"), &[E, HD * NH], false);
            mat(p("attn_k"), &[E, HD * nkv], false);
            mat(p("attn_v"), &[E, HD * nkv], false);
            mat(p("attn_output"), &[HD * NH, E], false);
            mat(p("attn_q_norm"), &[HD], true);
            mat(p("attn_k_norm"), &[HD], true);
        }
        if l == 0 {
            mat(p("ffn_gate"), &[E, ff_dense], false);
            mat(p("ffn_up"), &[E, ff_dense], false);
            mat(p("ffn_down"), &[ff_dense, E], false);
        } else {
            mat(p("ffn_gate_inp"), &[E, n_exp], false);
            mat(format!("blk.{l}.exp_probs_b.bias"), &[n_exp], false);
            mat(p("ffn_gate_exps"), &[E, FF, n_exp], false);
            mat(p("ffn_up_exps"), &[E, FF, n_exp], false);
            mat(p("ffn_down_exps"), &[FF, E, n_exp], false);
        }
    }
    let kvs = vec![
        Kv::Str("general.architecture", "lfm2moe".into()),
        Kv::U32("lfm2moe.block_count", kv.len() as u32),
        Kv::U32("lfm2moe.leading_dense_block_count", 1),
        Kv::U32("lfm2moe.embedding_length", E as u32),
        Kv::U32("lfm2moe.feed_forward_length", ff_dense as u32),
        Kv::U32("lfm2moe.attention.head_count", NH as u32),
        Kv::Ints("lfm2moe.attention.head_count_kv", kv.iter().map(|&k| k as i32).collect()),
        Kv::U32("lfm2moe.expert_count", n_exp as u32),
        Kv::U32("lfm2moe.expert_used_count", 4),
        Kv::U32("lfm2moe.expert_feed_forward_length", FF as u32),
        Kv::U32("lfm2moe.expert_gating_func", 2),
        Kv::U32("lfm2moe.shortconv.l_cache", 3),
        Kv::U32("lfm2moe.context_length", 256),
        Kv::F32("lfm2moe.rope.freq_base", 10000.0),
        Kv::F32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn lfm2moe_cpu_vk_and_hip_match() {
    let path = std::env::temp_dir().join(format!("ocak-lfm2moe-synth-{}.gguf", std::process::id()));
    build_lfm2moe(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let m = cfg.moe.unwrap();
    assert!(m.sigmoid && m.norm_weights && cfg.is_hybrid && cfg.tied_output);
    assert_eq!((m.leading_dense, m.n_ff_shexp, cfg.n_kv_layers, cfg.head_dim), (1, 0, 2, HD));
    let a = logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    let b = logits_batched(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    assert!(a.iter().all(|v| v.is_finite()));
    let err = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err < 1e-5, "lfm2moe CPU batched != per-token (err={err})");
    #[cfg(any(feature = "vulkan", feature = "hip"))]
    for gtt in [0, 2] {
        verify_vk_and_hip("lfm2moe", &g, &cfg, &a, gtt);
    }
    let _ = std::fs::remove_file(&path);
}

/// Spark X2.5: fused `attn_qkv`, per-head gate, sliding layers with full RoPE and global ones with a quarter, erf GELU.
fn build_spark(path: &std::path::Path) {
    let mut r = Rng(0x59A7_2C5D_0B1E_7733);
    let mut ts = Vec::new();
    let mut mat = |name: String, dims: &[usize], one: bool| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| if one { 1.0 } else { r.next() }).collect(),
            rotate: false,
        });
    };
    let (n_layer, ff) = (4usize, 96usize);
    mat("token_embd.weight".into(), &[E, V], false);
    mat("output_norm.weight".into(), &[E], true);
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        mat(p("attn_norm"), &[E], true);
        mat(p("attn_qkv"), &[E, HD * (NH + 2 * NKV)], false);
        mat(p("attn_gate"), &[E, NH], false);
        mat(p("attn_output"), &[HD * NH, E], false);
        mat(p("ffn_norm"), &[E], true);
        mat(p("ffn_gate"), &[E, ff], false);
        mat(p("ffn_up"), &[E, ff], false);
        mat(p("ffn_down"), &[ff, E], false);
    }
    let kvs = vec![
        Kv::Str("general.architecture", "spark2_5".into()),
        Kv::U32("spark2_5.block_count", n_layer as u32),
        Kv::U32("spark2_5.embedding_length", E as u32),
        Kv::U32("spark2_5.feed_forward_length", ff as u32),
        Kv::U32("spark2_5.attention.head_count", NH as u32),
        Kv::U32("spark2_5.attention.head_count_kv", NKV as u32),
        Kv::U32("spark2_5.attention.key_length", HD as u32),
        Kv::U32("spark2_5.attention.value_length", HD as u32),
        Kv::U32("spark2_5.attention.sliding_window", 8),
        Kv::Ints("spark2_5.attention.sliding_window_pattern", vec![1, 1, 0, 1]),
        Kv::U32("spark2_5.rope.dimension_count", HD as u32 / 4),
        Kv::U32("spark2_5.rope.dimension_count_swa", HD as u32),
        Kv::U32("spark2_5.context_length", 256),
        Kv::F32("spark2_5.rope.freq_base", 5000000.0),
        Kv::F32("spark2_5.rope.freq_base_swa", 10000.0),
        Kv::F32("spark2_5.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn spark_cpu_and_vk_match() {
    use ocak_engine::config::LayerKind;
    let path = std::env::temp_dir().join(format!("ocak-spark-synth-{}.gguf", std::process::id()));
    build_spark(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.act_gelu && cfg.gelu_erf && !cfg.spec().hip_supported);
    let layers: Vec<_> = cfg
        .layer_kinds
        .iter()
        .map(|k| match *k {
            LayerKind::FullAttn {
                n_rot,
                sliding_window,
                rope_base,
                head_gate,
                ..
            } => (n_rot, sliding_window, rope_base, head_gate),
            _ => panic!("not an attention layer"),
        })
        .collect();
    let (swa, global) = ((HD, 8, 10000.0, true), (HD / 4, 0, 5000000.0, true));
    assert_eq!(layers, [swa, swa, global, swa]);
    let a = logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    let b = logits_batched(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    assert!(a.iter().all(|v| v.is_finite()));
    let err = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err < 1e-5, "spark CPU batched != per-token (err={err})");
    #[cfg(any(feature = "vulkan", feature = "hip"))]
    verify_vk_and_hip("spark", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

/// Muse Glimmer: sliding-window layers with RoPE and a global one without, sandwich norms with an epsilon of their own,
/// QK-norm, elementwise output gate, normalized input embeddings, logit multiplier and soft-cap.
fn build_muse(path: &std::path::Path) {
    let mut r = Rng(0x3D5C_90B2_71E8_46AF);
    let mut ts = Vec::new();
    let mut mat = |name: String, dims: &[usize], scale: f32| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| if dims.len() == 1 { scale } else { r.next() * scale }).collect(),
            rotate: false,
        });
    };
    let n_layer = 4usize;
    mat("token_embd.weight".into(), &[E, V], 3.0);
    mat("output.weight".into(), &[E, V], 1.0);
    mat("output_norm.weight".into(), &[E], 1.0);
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        mat(p("attn_norm"), &[E], 1.0);
        mat(p("ffn_norm"), &[E], 1.0);
        mat(p("post_attention_norm"), &[E], 0.5);
        mat(p("post_ffw_norm"), &[E], 0.5);
        mat(p("attn_q_norm"), &[HD], 1.5);
        mat(p("attn_k_norm"), &[HD], 1.0);
        mat(p("attn_q"), &[E, HD * NH], 1.0);
        mat(p("attn_k"), &[E, HD * NKV], 1.0);
        mat(p("attn_v"), &[E, HD * NKV], 1.0);
        mat(p("attn_gate"), &[E, HD * NH], 1.0);
        // Small outputs, so that the epsilon of the post-norms matters.
        mat(p("attn_output"), &[HD * NH, E], 0.002);
        mat(p("ffn_gate"), &[E, FF], 1.0);
        mat(p("ffn_up"), &[E, FF], 1.0);
        mat(p("ffn_down"), &[FF, E], 0.002);
    }
    let kvs = vec![
        Kv::Str("general.architecture", "muse-glimmer".into()),
        Kv::U32("muse-glimmer.block_count", n_layer as u32),
        Kv::U32("muse-glimmer.embedding_length", E as u32),
        Kv::U32("muse-glimmer.feed_forward_length", FF as u32),
        Kv::U32("muse-glimmer.attention.head_count", NH as u32),
        Kv::U32("muse-glimmer.attention.head_count_kv", NKV as u32),
        Kv::U32("muse-glimmer.attention.key_length", HD as u32),
        Kv::U32("muse-glimmer.attention.value_length", HD as u32),
        Kv::U32("muse-glimmer.attention.sliding_window", 8),
        Kv::U32("muse-glimmer.attention.sliding_window_pattern", 4),
        Kv::U32("muse-glimmer.rope.dimension_count", HD as u32),
        Kv::U32("muse-glimmer.context_length", 256),
        Kv::F32("muse-glimmer.rope.freq_base", 10000.0),
        Kv::F32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5),
        Kv::F32("muse-glimmer.logit_scale", 0.5),
        Kv::F32("muse-glimmer.final_logit_softcapping", 20.0),
    ];
    write_gguf(path, &kvs, &ts);
}

#[test]
fn muse_glimmer_cpu_vk_and_hip_match() {
    use ocak_engine::config::LayerKind;
    let path = std::env::temp_dir().join(format!("ocak-muse-synth-{}.gguf", std::process::id()));
    build_muse(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.embd_norm && cfg.has_post_norms && cfg.post_eps < cfg.eps && cfg.logit_scale == 0.5 && cfg.logit_softcap == 20.0);
    assert!(cfg.spec().hip_supported);
    let layers: Vec<_> = cfg
        .layer_kinds
        .iter()
        .map(|k| match *k {
            LayerKind::FullAttn {
                n_rot,
                sliding_window,
                qk_norm,
                attn_gate,
                ..
            } => (n_rot, sliding_window, qk_norm, attn_gate),
            _ => panic!("not an attention layer"),
        })
        .collect();
    let (swa, global) = ((HD, 8, true, true), (0, 0, true, true));
    assert_eq!(layers, [swa, swa, swa, global]);
    let a = logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    let b = logits_batched(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    assert!(a.iter().all(|v| v.is_finite()));
    let err = a.iter().zip(&b).fold(0f32, |mx, (x, y)| mx.max((x - y).abs()));
    assert!(err < 1e-5, "muse CPU batched != per-token (err={err})");
    #[cfg(any(feature = "vulkan", feature = "hip"))]
    verify_vk_and_hip("muse", &g, &cfg, &a, 0);
    let _ = std::fs::remove_file(&path);
}

/// Granite's constants: embeddings, residuals, attention, logits.
const GRANITE: [f32; 4] = [12.0, 0.22, 0.05, 8.0];

/// IBM Granite, dense or with softmax-routed experts. `in_weights`: the constants multiplied into the weights, no metadata.
fn build_granite(path: &std::path::Path, moe: bool, in_weights: bool) {
    let mut r = Rng(0x6A41_17E0_4B8D_2C95);
    let mut ts = Vec::new();
    let [embd, residual, attention, logit] = if in_weights { GRANITE } else { [1.0; 4] };
    let q = if in_weights { attention * (HD as f32).sqrt() } else { 1.0 };
    let mut mat = |name: String, dims: &[usize], scale: f32| {
        let n: usize = dims.iter().product();
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| if dims.len() == 1 { 1.0 } else { r.next() * scale }).collect(),
            rotate: false,
        });
    };
    let (n_layer, n_exp) = (3usize, 8usize);
    mat("token_embd.weight".into(), &[E, V], embd);
    mat("output.weight".into(), &[E, V], 1.0 / logit);
    mat("output_norm.weight".into(), &[E], 1.0);
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        mat(p("attn_norm"), &[E], 1.0);
        mat(p("ffn_norm"), &[E], 1.0);
        mat(p("attn_q"), &[E, HD * NH], q);
        mat(p("attn_k"), &[E, HD * NKV], 1.0);
        mat(p("attn_v"), &[E, HD * NKV], 1.0);
        mat(p("attn_output"), &[HD * NH, E], residual);
        if moe {
            mat(p("ffn_gate_inp"), &[E, n_exp], 1.0);
            mat(p("ffn_gate_exps"), &[E, FF, n_exp], 1.0);
            mat(p("ffn_up_exps"), &[E, FF, n_exp], 1.0);
            mat(p("ffn_down_exps"), &[FF, E, n_exp], residual);
        } else {
            mat(p("ffn_gate"), &[E, FF], 1.0);
            mat(p("ffn_up"), &[E, FF], 1.0);
            mat(p("ffn_down"), &[FF, E], residual);
        }
    }
    macro_rules! key {
        ($k:literal) => {
            if moe {
                concat!("granitemoe.", $k)
            } else {
                concat!("granite.", $k)
            }
        };
    }
    let mut kvs = vec![
        Kv::Str("general.architecture", if moe { "granitemoe" } else { "granite" }.into()),
        Kv::U32(key!("block_count"), n_layer as u32),
        Kv::U32(key!("embedding_length"), E as u32),
        Kv::U32(key!("feed_forward_length"), FF as u32),
        Kv::U32(key!("attention.head_count"), NH as u32),
        Kv::Ints(key!("attention.head_count_kv"), vec![NKV as i32; n_layer]),
        Kv::U32(key!("attention.key_length"), HD as u32),
        Kv::U32(key!("attention.value_length"), HD as u32),
        Kv::U32(key!("rope.dimension_count"), HD as u32),
        Kv::U32(key!("context_length"), 256),
        Kv::F32(key!("rope.freq_base"), 10000.0),
        Kv::F32(key!("attention.layer_norm_rms_epsilon"), 1e-5),
    ];
    if moe {
        kvs.push(Kv::U32(key!("expert_count"), n_exp as u32));
        kvs.push(Kv::U32(key!("expert_used_count"), 4));
    }
    if !in_weights {
        kvs.push(Kv::F32(key!("embedding_scale"), GRANITE[0]));
        kvs.push(Kv::F32(key!("residual_scale"), GRANITE[1]));
        kvs.push(Kv::F32(key!("attention.scale"), GRANITE[2]));
        kvs.push(Kv::F32(key!("logit_scale"), GRANITE[3]));
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn granite_scales_match_scaled_weights() {
    for moe in [false, true] {
        let open = |in_weights: bool| {
            let path = std::env::temp_dir().join(format!("ocak-granite-{moe}-{in_weights}-{}.gguf", std::process::id()));
            build_granite(&path, moe, in_weights);
            let g = Arc::new(GgufFile::open(&path).unwrap());
            let cfg = ModelConfig::from_gguf(&g).unwrap();
            let _ = std::fs::remove_file(&path);
            (g, cfg)
        };
        let ((g, cfg), (gw, cw)) = (open(false), open(true));
        assert_eq!(cfg.moe.map(|m| m.n_ff_exp), moe.then_some(FF));
        assert_eq!((cw.embd_scale, cw.logit_scale, cw.rope_mscale), (1.0, 1.0, 1.0));
        let want = logits_per_token(&mut CpuExec::new(gw, cw, 4).unwrap());
        let a = logits_per_token(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = want.iter().zip(&a).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
        assert!(
            err < 1e-3 * size,
            "granite metadata != scaled weights (moe={moe}, err={err}, size={size})"
        );
        assert_logits_match(
            "granite batched",
            &a,
            &logits_batched(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap()),
        );
        #[cfg(any(feature = "vulkan", feature = "hip"))]
        verify_vk_and_hip("granite", &g, &cfg, &a, 0);
    }
}

/// IBM Granite 4.0-H: Mamba2 and attention mixers, each with a gated FFN, dense or with routed and shared experts.
fn build_granite_hybrid(path: &std::path::Path, moe: bool, in_weights: bool) {
    let mut r = Rng(0x4B1D_90A7_C3E2_581F);
    let mut ts = Vec::new();
    let [embd, residual, attention, logit] = if in_weights { GRANITE } else { [1.0; 4] };
    let q = if in_weights { attention * (HD as f32).sqrt() } else { 1.0 };
    let mut mat = |name: String, dims: &[usize], scale: f32| {
        let n: usize = dims.iter().product();
        let one = name.contains("norm") || name.contains("ssm_a");
        ts.push(T {
            name,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: (0..n).map(|_| if one { scale } else { r.next() * scale }).collect(),
            rotate: false,
        });
    };
    let (kv, n_exp, ff_sh) = ([0usize, NKV, 0], 8usize, 32usize);
    let (inner, state, heads) = (2 * E, 16usize, 8usize);
    let ch = inner + 2 * state;
    mat("token_embd.weight".into(), &[E, V], embd);
    mat("output.weight".into(), &[E, V], 1.0 / logit);
    mat("output_norm.weight".into(), &[E], 1.0);
    for (l, &nkv) in kv.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        mat(p("attn_norm.weight"), &[E], 1.0);
        mat(p("ffn_norm.weight"), &[E], 1.0);
        if nkv == 0 {
            mat(p("ssm_in.weight"), &[E, inner + ch + heads], 1.0);
            mat(p("ssm_conv1d.weight"), &[4, ch], 1.0);
            mat(p("ssm_conv1d.bias"), &[ch], 1.0);
            mat(p("ssm_dt.bias"), &[heads], 1.0);
            mat(p("ssm_a"), &[1, heads], -1.0);
            mat(p("ssm_d"), &[1, heads], 1.0);
            mat(p("ssm_norm.weight"), &[inner], 1.0);
            mat(p("ssm_out.weight"), &[inner, E], residual);
        } else {
            mat(p("attn_q.weight"), &[E, HD * NH], q);
            mat(p("attn_k.weight"), &[E, HD * nkv], 1.0);
            mat(p("attn_v.weight"), &[E, HD * nkv], 1.0);
            mat(p("attn_output.weight"), &[HD * NH, E], residual);
        }
        if moe {
            mat(p("ffn_gate_inp.weight"), &[E, n_exp], 1.0);
            mat(p("ffn_gate_exps.weight"), &[E, FF, n_exp], 1.0);
            mat(p("ffn_up_exps.weight"), &[E, FF, n_exp], 1.0);
            mat(p("ffn_down_exps.weight"), &[FF, E, n_exp], residual);
            mat(p("ffn_gate_shexp.weight"), &[E, ff_sh], 1.0);
            mat(p("ffn_up_shexp.weight"), &[E, ff_sh], 1.0);
            mat(p("ffn_down_shexp.weight"), &[ff_sh, E], residual);
        } else {
            mat(p("ffn_gate.weight"), &[E, FF], 1.0);
            mat(p("ffn_up.weight"), &[E, FF], 1.0);
            mat(p("ffn_down.weight"), &[FF, E], residual);
        }
    }
    let mut kvs = vec![
        Kv::Str("general.architecture", "granitehybrid".into()),
        Kv::U32("granitehybrid.block_count", kv.len() as u32),
        Kv::U32("granitehybrid.embedding_length", E as u32),
        Kv::U32("granitehybrid.feed_forward_length", FF as u32),
        Kv::U32("granitehybrid.expert_shared_feed_forward_length", ff_sh as u32),
        Kv::U32("granitehybrid.expert_count", if moe { n_exp as u32 } else { 0 }),
        Kv::U32("granitehybrid.expert_used_count", if moe { 3 } else { 0 }),
        Kv::U32("granitehybrid.attention.head_count", NH as u32),
        Kv::Ints("granitehybrid.attention.head_count_kv", kv.iter().map(|&k| k as i32).collect()),
        Kv::U32("granitehybrid.attention.key_length", HD as u32),
        Kv::U32("granitehybrid.ssm.conv_kernel", 4),
        Kv::U32("granitehybrid.ssm.inner_size", inner as u32),
        Kv::U32("granitehybrid.ssm.state_size", state as u32),
        Kv::U32("granitehybrid.ssm.time_step_rank", heads as u32),
        Kv::U32("granitehybrid.ssm.group_count", 1),
        Kv::Bool("granitehybrid.rope.scaling.finetuned", false),
        Kv::U32("granitehybrid.context_length", 256),
        Kv::F32("granitehybrid.attention.layer_norm_rms_epsilon", 1e-5),
    ];
    if !in_weights {
        kvs.push(Kv::F32("granitehybrid.embedding_scale", GRANITE[0]));
        kvs.push(Kv::F32("granitehybrid.residual_scale", GRANITE[1]));
        kvs.push(Kv::F32("granitehybrid.attention.scale", GRANITE[2]));
        kvs.push(Kv::F32("granitehybrid.logit_scale", GRANITE[3]));
    }
    write_gguf(path, &kvs, &ts);
}

#[test]
fn granite_hybrid_cpu_and_vk_match() {
    use ocak_engine::nemotron_h_exec::NemotronHCpuExec;
    for moe in [false, true] {
        let open = |in_weights: bool| {
            let path = std::env::temp_dir().join(format!("ocak-granite-h-{moe}-{in_weights}-{}.gguf", std::process::id()));
            build_granite_hybrid(&path, moe, in_weights);
            let g = Arc::new(GgufFile::open(&path).unwrap());
            let _ = std::fs::remove_file(&path);
            g
        };
        let g = open(false);
        let want = logits_per_token(&mut NemotronHCpuExec::new(open(true), 256).unwrap());
        let a = logits_per_token(&mut NemotronHCpuExec::new(g.clone(), 256).unwrap());
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = want.iter().zip(&a).fold(0f32, |m, (x, y)| worse(m, (x - y).abs()));
        assert!(
            err < 1e-3 * size,
            "granite hybrid metadata != scaled weights (moe={moe}, err={err}, size={size})"
        );
        assert_logits_match(
            "granite hybrid CPU batched vs per token",
            &a,
            &logits_batched(&mut NemotronHCpuExec::new(g.clone(), 256).unwrap()),
        );
        #[cfg(feature = "vulkan")]
        {
            use ocak_engine::nemotron_h_vk::NemotronHVkExec;
            let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut vk) = vulkan(|| NemotronHVkExec::new(g.clone(), 256)) {
                assert_logits_match("granite hybrid VK per-token vs CPU", &a, &logits_per_token(&mut vk));
                vk.reset_recurrent().unwrap();
                assert_logits_match("granite hybrid VK batched vs CPU", &a, &logits_batched(&mut vk));
            }
        }
    }
}

/// A decision model's prompt: the last token's logits when every token sees the whole prompt.
#[test]
fn both_ways_cpu_and_vk_match() {
    let path = std::env::temp_dir().join(format!("ocak-both-ways-synth-{}.gguf", std::process::id()));
    build_glm4(&path);
    let g = Arc::new(GgufFile::open(&path).unwrap());
    let mut cfg = ModelConfig::from_gguf(&g).unwrap();
    let causal = cpu_logits_for(&g, &cfg, &tokens());
    let read = |ex: &mut dyn Executor| {
        let out = Out {
            logits: true,
            hidden: false,
        };
        ex.forward_both_ways(&tokens(), &PT, out).unwrap();
        ex.logits().to_vec()
    };
    cfg.both_ways = ocak_engine::config::BothWays::All;
    let want = read(&mut CpuExec::new(g.clone(), cfg.clone(), 4).unwrap());
    let change = causal.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(change > 1e-3, "the tokens ahead have no effect");
    #[cfg(feature = "vulkan")]
    for host_layers in [0, 1] {
        let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut vk) = vulkan(|| ocak_engine::vk_exec::VkExec::new(g.clone(), cfg.clone(), 4, host_layers, None)) else {
            break;
        };
        assert_logits_match(&format!("both ways VK vs CPU, {host_layers} host layers"), &want, &read(&mut vk));
        // Nothing of it stays for a causal prompt.
        assert_logits_match("causal afterwards", &causal, &logits_batched(&mut vk));
    }
    let _ = std::fs::remove_file(&path);
}
