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
