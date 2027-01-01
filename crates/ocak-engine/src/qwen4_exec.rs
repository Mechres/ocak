//! CPU reference executor for `qwen4exp` (Qwen4-35B-A3B): a direct transcription of llama.cpp's
//! `qwen4exp` graph, written for correctness rather than speed.
//!
//! Per layer: hyper-connection mix (4 residual streams) -> token mixer (gated DeltaNet on 3 of 4
//! layers, gated full attention on the 4th) -> hyper-connection combine -> hyper-connection mix ->
//! MoE (256 experts, 8 routed + 1 shared) -> combine. One n-gram "PLE" module (hashed 160M-row
//! embedding table + dilated depthwise conv) runs before the layer listed in `ple.layers`.
//!
//! Attention is dense. The reference attends to the top `indexer.top_k` (2048) tokens chosen by a
//! pooled-key indexer; that only differs from dense attention beyond 2048 tokens of context, where
//! this executor logs a warning and stays dense.
use crate::exec::{EngineError, Executor, Out};
use ocak_cpu::{gemv, ops};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::sync::Arc;

/// Serial matvec (one thread): used inside already-parallel sections (per expert, per head).
/// Delegates to `ocak_cpu::gemv::gemv_serial` so quantized experts use AVX2 Q8 kernels.
fn gemv_serial(ty: ocak_gguf::quant::GgmlType, w: &[u8], x: &[f32], y: &mut [f32], k: usize, m: usize) {
    gemv::gemv_serial(ty, w, x, y, k, m);
}

fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::Unsupported(msg.into())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// A weight matrix (or a stack of them, for experts) living in the mmapped GGUF.
pub(crate) struct Mat {
    pub(crate) info: TensorInfo,
}

impl Mat {
    fn k(&self) -> usize {
        self.info.ne[0] as usize
    }
    fn rows(&self) -> usize {
        self.info.ne[1] as usize
    }
}

pub(crate) struct Hc {
    pub(crate) norm: Vec<f32>,
    pub(crate) down_inject: Option<Mat>,
    pub(crate) down: Option<Mat>,
    pub(crate) up: Mat,
}

pub(crate) struct Ple {
    pub(crate) key: Mat,
    pub(crate) value: Mat,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    /// `[channel][kernel]`.
    pub(crate) conv: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Mixer {
    Linear {
        qkvz: Mat,
        conv1d: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        beta_alpha: Mat,
        norm: Vec<f32>,
        out: Mat,
    },
    Full {
        q: Mat,
        k: Mat,
        v: Mat,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        o: Mat,
        idx: Option<IdxW>,
    },
}

/// Sparse-attention indexer of a full-attention layer (Qwen sparse attention): scores blocks of `kpool` tokens
/// by pooled indexer keys and keeps the best `top_k / kpool` of them (plus the token's own partial block).
pub(crate) struct IdxW {
    pub(crate) q_proj: Mat,
    pub(crate) k_proj: Mat,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
}

pub(crate) struct Ffn {
    pub(crate) router: Mat,
    pub(crate) gate_exps: Mat,
    pub(crate) up_exps: Mat,
    pub(crate) down_exps: Mat,
    pub(crate) gate_sh: Mat,
    pub(crate) up_sh: Mat,
    pub(crate) down_sh: Mat,
    pub(crate) gate_sh_inp: Vec<f32>,
}

pub(crate) struct Layer {
    pub(crate) hc_attn: Hc,
    pub(crate) hc_ffn: Hc,
    pub(crate) mixer: Mixer,
    pub(crate) ffn: Ffn,
    pub(crate) ple: Option<Ple>,
}

/// The MTP head of a Qwen4 model (a separate GGUF): one full-attention block fed by `eh_proj([enorm(e); hnorm(h_s)])`
/// per hyper-connection stream, and its own head mixer.
pub(crate) struct MtpW {
    pub(crate) layer: Layer,
    pub(crate) eh_proj: Mat,
    pub(crate) enorm: Vec<f32>,
    pub(crate) hnorm: Vec<f32>,
    pub(crate) head: Hc,
}

struct PleHash {
    ngram: usize,
    per_gram: usize,
    conv_kernel: usize,
    eos: u32,
    /// Token id hashed in place of an image position.
    image_token: u32,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab: Vec<u64>,
}

#[derive(Default, Clone)]
pub(crate) struct State {
    pub(crate) conv: Vec<Vec<f32>>,
    pub(crate) ssm: Vec<Vec<f32>>,
    pub(crate) kv_k: Vec<Vec<f32>>,
    pub(crate) kv_v: Vec<Vec<f32>>,
    /// Raw indexer keys per position and pooled (normed, rotated) keys per complete block, per full layer.
    pub(crate) idx_k: Vec<Vec<f32>>,
    pub(crate) idx_p: Vec<Vec<f32>>,
    pub(crate) toks: Vec<u32>,
    /// Multimodal RoPE position triple (t, h, w) of every cached position.
    pub(crate) rope_pos: Vec<[i32; 3]>,
    /// Last `(conv_kernel - 1) * ngram` normalized PLE vectors, oldest first.
    pub(crate) ple_hist: std::collections::VecDeque<Vec<f32>>,
}

pub struct Qwen4Exec {
    prof: [f64; 6],
    g: Arc<GgufFile>,
    layers: Vec<Layer>,
    tok_embd: Mat,
    output: Mat,
    ple_table: Option<Mat>,
    ple_hash: Option<PleHash>,
    head: Hc,
    st: State,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    n_embd: usize,
    hc: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    eps: f32,
    // linear attention
    ssm_k_heads: usize,
    ssm_v_heads: usize,
    ssm_dim: usize,
    ssm_conv: usize,
    // moe
    n_expert: usize,
    n_used: usize,
    n_ff_sh: usize,
    max_ctx: usize,
    idx_heads: usize,
    idx_dim: usize,
    idx_top_k: usize,
    kpool: usize,
    rope_delta: i64,
    rope_sections: [usize; 4],
    /// The layer that takes the PLE embeddings is on another card: `begin_input*` do not look them up.
    ple_elsewhere: bool,
}

impl Qwen4Exec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let req = |s: &str| g.arch_u64(s).ok_or_else(|| unsupported(format!("qwen4exp: missing {s}")));
        let n_layer = main_layers(&g).ok_or_else(|| unsupported("qwen4exp: missing block_count"))?;
        let n_embd = req("embedding_length")? as usize;
        let hc = req("hyper_connection.count")? as usize;
        let hc_rank = req("hyper_connection.low_rank")? as usize;
        let n_head = req("attention.head_count")? as usize;
        let n_head_kv = req("attention.head_count_kv")? as usize;
        let head_dim = req("attention.key_length")? as usize;
        let n_rot = req("rope.dimension_count")? as usize;
        let ssm_dim = req("ssm.state_size")? as usize;
        let ssm_k_heads = req("ssm.group_count")? as usize;
        let ssm_v_heads = req("ssm.time_step_rank")? as usize;
        let ssm_conv = req("ssm.conv_kernel")? as usize;
        let n_expert = req("expert_count")? as usize;
        let n_used = req("expert_used_count")? as usize;
        let n_ff_sh = req("expert_shared_feed_forward_length")? as usize;
        let idx_heads = g.arch_u64("attention.indexer.head_count").unwrap_or(0) as usize;
        let idx_dim = g.arch_u64("attention.indexer.key_length").unwrap_or(0) as usize;
        let idx_top_k = g.arch_u64("attention.indexer.top_k").unwrap_or(0) as usize;
        let kpool = g
            .ints("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .unwrap_or(0) as usize;
        let rope_sections = g
            .ints("qwen4exp.rope.dimension_sections")
            .filter(|v| v.len() == 4)
            .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
            .unwrap_or([0, 0, 0, 0]);
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let rope_base = g.arch_f64("rope.freq_base").unwrap_or(1e7) as f32;
        let interval = g.arch_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
        // Linear attention everywhere except every `full_attention_interval`-th layer (matches the
        // `attention.recurrent_layers` array the converter writes).
        let is_recr = |i: usize| !(i + 1).is_multiple_of(interval);

        let mat = |name: &str| -> Result<Mat, EngineError> {
            let info = g
                .tensor(name)
                .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {name}")))?
                .clone();
            if !gemv::supported(info.ty) {
                return Err(unsupported(format!("qwen4exp: tensor {name} has type {}", info.ty.name())));
            }
            Ok(Mat { info })
        };
        let vecf = |name: &str| -> Result<Vec<f32>, EngineError> {
            let t = g
                .tensor(name)
                .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {name}")))?;
            g.try_tensor_to_f32(t).map_err(|e| unsupported(format!("qwen4exp: {name}: {e}")))
        };
        let load_hc = |pfx: &str, with_inject: bool| -> Result<Hc, EngineError> {
            Ok(Hc {
                norm: vecf(&format!("{pfx}_norm.weight"))?,
                down_inject: if with_inject {
                    Some(mat(&format!("{pfx}_down_inject.weight"))?)
                } else {
                    None
                },
                down: if with_inject {
                    None
                } else {
                    Some(mat(&format!("{pfx}_down.weight"))?)
                },
                up: mat(&format!("{pfx}_up.weight"))?,
            })
        };

        let ple_layers: Vec<usize> = g
            .ints("qwen4exp.ple.layers")
            .map(|v| v.iter().map(|&x| x as usize).collect())
            .unwrap_or_default();
        let ple_hash = if ple_layers.is_empty() {
            None
        } else {
            let ngram = req("ple.ngram_size")? as usize;
            let per_gram = req("ple.heads_per_ngram")? as usize;
            let ints = |k: &str| -> Result<Vec<u64>, EngineError> {
                g.ints(&format!("qwen4exp.{k}"))
                    .map(|v| v.iter().map(|&x| x as u64).collect())
                    .ok_or_else(|| unsupported(format!("qwen4exp: missing {k}")))
            };
            let h = PleHash {
                ngram,
                per_gram,
                conv_kernel: req("ple.conv_kernel")? as usize,
                eos: req("ple.eos_token_id")? as u32,
                image_token: g
                    .arch_u64("ple.image_token_id")
                    .filter(|&v| v != 0)
                    .unwrap_or(req("ple.eos_token_id")?) as u32,
                multipliers: ints("ple.layer_multipliers")?,
                offsets: ints("ple.head_offsets")?,
                vocab: ints("ple.head_vocab_sizes")?,
            };
            let n_heads = (ngram - 1) * per_gram;
            if h.multipliers.len() < ngram || h.offsets.len() < n_heads || h.vocab.len() < n_heads {
                return Err(unsupported("qwen4exp: PLE hash arrays too short"));
            }
            Some(h)
        };

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{i}");
            let mixer = if is_recr(i) {
                Mixer::Linear {
                    qkvz: mat(&format!("{p}.attn_qkv_gate.weight"))?,
                    conv1d: vecf(&format!("{p}.ssm_conv1d.weight"))?,
                    dt_bias: vecf(&format!("{p}.ssm_dt.bias"))?,
                    a: vecf(&format!("{p}.ssm_a"))?,
                    beta_alpha: mat(&format!("{p}.ssm_beta_alpha.weight"))?,
                    norm: vecf(&format!("{p}.ssm_norm.weight"))?,
                    out: mat(&format!("{p}.ssm_out.weight"))?,
                }
            } else {
                Mixer::Full {
                    q: mat(&format!("{p}.attn_q.weight"))?,
                    k: mat(&format!("{p}.attn_k.weight"))?,
                    v: mat(&format!("{p}.attn_v.weight"))?,
                    q_norm: vecf(&format!("{p}.attn_q_norm.weight"))?,
                    k_norm: vecf(&format!("{p}.attn_k_norm.weight"))?,
                    o: mat(&format!("{p}.attn_output.weight"))?,
                    idx: if g.tensor(&format!("{p}.indexer.q_proj.weight")).is_some() && kpool > 0 {
                        Some(IdxW {
                            q_proj: mat(&format!("{p}.indexer.q_proj.weight"))?,
                            k_proj: mat(&format!("{p}.indexer.k_proj.weight"))?,
                            q_norm: vecf(&format!("{p}.indexer.q_norm.weight"))?,
                            k_norm: vecf(&format!("{p}.indexer.k_norm.weight"))?,
                        })
                    } else {
                        None
                    },
                }
            };
            let ple = if ple_layers.contains(&i) {
                Some(Ple {
                    key: mat(&format!("{p}.ple_key.weight"))?,
                    value: mat(&format!("{p}.ple_value.weight"))?,
                    norm_key: vecf(&format!("{p}.ple_norm_key.weight"))?,
                    norm_query: vecf(&format!("{p}.ple_norm_query.weight"))?,
                    norm_conv: vecf(&format!("{p}.ple_norm_conv.weight"))?,
                    conv: vecf(&format!("{p}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            layers.push(Layer {
                hc_attn: load_hc(&format!("{p}.hc_attn"), true)?,
                hc_ffn: load_hc(&format!("{p}.hc_ffn"), true)?,
                mixer,
                ffn: Ffn {
                    router: mat(&format!("{p}.ffn_gate_inp.weight"))?,
                    gate_exps: mat(&format!("{p}.ffn_gate_exps.weight"))?,
                    up_exps: mat(&format!("{p}.ffn_up_exps.weight"))?,
                    down_exps: mat(&format!("{p}.ffn_down_exps.weight"))?,
                    gate_sh: mat(&format!("{p}.ffn_gate_shexp.weight"))?,
                    up_sh: mat(&format!("{p}.ffn_up_shexp.weight"))?,
                    down_sh: mat(&format!("{p}.ffn_down_shexp.weight"))?,
                    gate_sh_inp: vecf(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
                },
                ple,
            });
        }
        let ple_table = if ple_hash.is_some() {
            Some(mat("per_layer_token_embd.weight")?)
        } else {
            None
        };
        // The n-gram table (14 GB) is read one 88-byte row at a time at random. With the default read-ahead every such
        // fault pulls in a large window of neighbours that is never used; random access mode reads just the page.
        #[cfg(unix)]
        if let Some(t) = &ple_table {
            if std::env::var_os("OCAK_PLE_READAHEAD").is_none() {
                let d = g.tensor_data(&t.info);
                let start = d.as_ptr() as usize & !4095;
                let len = d.as_ptr() as usize + d.len() - start;
                // SAFETY: the range is inside the model's read-only file mapping; MADV_RANDOM only changes read-ahead.
                unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_RANDOM) };
            }
        }
        let head = load_hc("output_hc", false)?;
        let tok_embd = mat("token_embd.weight")?;
        let output = mat("output.weight")?;
        if tok_embd.k() != n_embd || head.up.rows() != hc * n_embd || head.down.as_ref().is_some_and(|d| d.rows() != hc_rank) {
            return Err(unsupported("qwen4exp: unexpected tensor shapes"));
        }
        let n_vocab = output.rows();

        let mut st = State::default();
        for l in &layers {
            match &l.mixer {
                Mixer::Linear { .. } => {
                    let ch = 2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim;
                    st.conv.push(vec![0.0; ch * (ssm_conv - 1)]);
                    st.ssm.push(vec![0.0; ssm_v_heads * ssm_dim * ssm_dim]);
                    st.kv_k.push(Vec::new());
                    st.kv_v.push(Vec::new());
                    st.idx_k.push(Vec::new());
                    st.idx_p.push(Vec::new());
                }
                Mixer::Full { .. } => {
                    st.conv.push(Vec::new());
                    st.ssm.push(Vec::new());
                    st.kv_k.push(Vec::new());
                    st.kv_v.push(Vec::new());
                    st.idx_k.push(Vec::new());
                    st.idx_p.push(Vec::new());
                }
            }
        }
        Ok(Self {
            prof: [0.0; 6],
            g,
            layers,
            tok_embd,
            output,
            ple_table,
            ple_hash,
            head,
            st,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n_embd],
            n_embd,
            hc,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            rope_base,
            eps,
            ssm_k_heads,
            ssm_v_heads,
            ssm_dim,
            ssm_conv,
            n_expert,
            n_used,
            n_ff_sh,
            max_ctx,
            idx_heads,
            idx_dim,
            idx_top_k,
            kpool,
            rope_delta: 0,
            rope_sections,
            ple_elsewhere: false,
        })
    }

    /// Loads the MTP head from `mg` (the block after the last main layer); None when `mg` is not a matching MTP file.
    pub(crate) fn load_mtp(&self, mg: &GgufFile) -> Option<MtpW> {
        Self::load_mtp_for(mg, self.layers.len(), self.n_embd, self.kpool)
    }

    /// Same as `load_mtp` without a loaded CPU model: `n_layers`, `n_embd` and `kpool` are the main model's.
    pub(crate) fn load_mtp_for(mg: &GgufFile, n_layers: usize, n_embd: usize, kpool: usize) -> Option<MtpW> {
        let il = mg.arch_u64("block_count")? as usize - 1;
        if mg.arch_u64("nextn_predict_layers") != Some(1) || il != n_layers || mg.arch_u64("embedding_length")? as usize != n_embd {
            return None;
        }
        let p = format!("blk.{il}");
        let mat = |name: &str| -> Option<Mat> {
            let info = mg.tensor(name)?.clone();
            gemv::supported(info.ty).then_some(Mat { info })
        };
        let vecf = |name: &str| -> Option<Vec<f32>> { mg.try_tensor_to_f32(mg.tensor(name)?).ok() };
        let hc = |pfx: &str, with_inject: bool| -> Option<Hc> {
            Some(Hc {
                norm: vecf(&format!("{pfx}_norm.weight"))?,
                down_inject: if with_inject {
                    Some(mat(&format!("{pfx}_down_inject.weight"))?)
                } else {
                    None
                },
                down: if with_inject {
                    None
                } else {
                    Some(mat(&format!("{pfx}_down.weight"))?)
                },
                up: mat(&format!("{pfx}_up.weight"))?,
            })
        };
        let layer = Layer {
            hc_attn: hc(&format!("{p}.hc_attn"), true)?,
            hc_ffn: hc(&format!("{p}.hc_ffn"), true)?,
            mixer: Mixer::Full {
                q: mat(&format!("{p}.attn_q.weight"))?,
                k: mat(&format!("{p}.attn_k.weight"))?,
                v: mat(&format!("{p}.attn_v.weight"))?,
                q_norm: vecf(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: vecf(&format!("{p}.attn_k_norm.weight"))?,
                o: mat(&format!("{p}.attn_output.weight"))?,
                idx: if kpool > 0 && mg.tensor(&format!("{p}.indexer.q_proj.weight")).is_some() {
                    Some(IdxW {
                        q_proj: mat(&format!("{p}.indexer.q_proj.weight"))?,
                        k_proj: mat(&format!("{p}.indexer.k_proj.weight"))?,
                        q_norm: vecf(&format!("{p}.indexer.q_norm.weight"))?,
                        k_norm: vecf(&format!("{p}.indexer.k_norm.weight"))?,
                    })
                } else {
                    None
                },
            },
            ffn: Ffn {
                router: mat(&format!("{p}.ffn_gate_inp.weight"))?,
                gate_exps: mat(&format!("{p}.ffn_gate_exps.weight"))?,
                up_exps: mat(&format!("{p}.ffn_up_exps.weight"))?,
                down_exps: mat(&format!("{p}.ffn_down_exps.weight"))?,
                gate_sh: mat(&format!("{p}.ffn_gate_shexp.weight"))?,
                up_sh: mat(&format!("{p}.ffn_up_shexp.weight"))?,
                down_sh: mat(&format!("{p}.ffn_down_shexp.weight"))?,
                gate_sh_inp: vecf(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
            },
            ple: None,
        };
        let eh_proj = mat(&format!("{p}.nextn.eh_proj.weight"))?;
        if eh_proj.k() != 2 * n_embd || eh_proj.rows() != n_embd {
            return None;
        }
        Some(MtpW {
            layer,
            eh_proj,
            enorm: vecf(&format!("{p}.nextn.enorm.weight"))?,
            hnorm: vecf(&format!("{p}.nextn.hnorm.weight"))?,
            head: hc(&format!("{p}.nextn.hc_head"), false)?,
        })
    }

    fn data(&self, m: &Mat) -> &[u8] {
        self.g.tensor_data(&m.info)
    }

    fn mv(&self, m: &Mat, x: &[f32], y: &mut [f32]) {
        gemv::gemv(m.info.ty, self.data(m), x, y, m.k(), m.rows());
    }

    /// Hyper-connection mixer: grouped RMS norm, low-rank gate, mean over the streams.
    /// Returns `(mixed [n_embd], inject [hc])`; `inject` is empty for the head mixer.
    fn hc_mix(&self, hcw: &Hc, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (n, hc) = (self.n_embd, self.hc);
        let mut xn = vec![0f32; hc * n];
        for s in 0..hc {
            ops::rms_norm(
                &x[s * n..(s + 1) * n],
                &hcw.norm[s * n..(s + 1) * n],
                &mut xn[s * n..(s + 1) * n],
                self.eps,
            );
        }
        let inv = 1.0 / hc as f32;
        let (mut lo, inject) = match (&hcw.down_inject, &hcw.down) {
            (Some(di), _) => {
                let mut li = vec![0f32; di.rows()];
                self.mv(di, &xn, &mut li);
                for v in &mut li {
                    *v *= inv;
                }
                let n_lo = li.len() - hc;
                let inject = li[n_lo..].to_vec();
                li.truncate(n_lo);
                (li, inject)
            }
            (None, Some(d)) => {
                let mut li = vec![0f32; d.rows()];
                self.mv(d, &xn, &mut li);
                for v in &mut li {
                    *v *= inv;
                }
                (li, Vec::new())
            }
            _ => unreachable!(),
        };
        for v in &mut lo {
            *v = silu(*v);
        }
        let mut gate = vec![0f32; hc * n];
        self.mv(&hcw.up, &lo, &mut gate);
        let mut mixed = vec![0f32; n];
        for s in 0..hc {
            for d in 0..n {
                mixed[d] += xn[s * n + d] * sigmoid(gate[s * n + d]);
            }
        }
        for v in &mut mixed {
            *v *= inv;
        }
        (mixed, inject)
    }

    fn hc_combine(&self, res: &mut [f32], block: &[f32], inject: &[f32]) {
        let n = self.n_embd;
        for s in 0..self.hc {
            let w = 2.0 * sigmoid(inject[s]);
            for d in 0..n {
                res[s * n + d] += block[d] * w;
            }
        }
    }

    /// Hash the n-gram table rows for the token at `pos` in `toks`.
    fn ple_row_ids(h: &PleHash, toks: &[u32], pos: usize, ctx: &mut [u64], rows: &mut Vec<usize>) {
        ctx[0] = toks[pos] as u64;
        let mut cut = false;
        for s in 1..h.ngram {
            let t = if cut || pos < s { None } else { Some(toks[pos - s]) };
            cut = cut || t.is_none() || t == Some(h.eos);
            ctx[s] = if cut { h.eos as u64 } else { t.unwrap() as u64 };
        }
        for n in 2..=h.ngram {
            let mut mixed = ctx[0].wrapping_mul(h.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(h.multipliers[j]);
            }
            let base = (n - 2) * h.per_gram;
            for gi in 0..h.per_gram {
                let hi = base + gi;
                rows.push((mixed % h.vocab[hi] + h.offsets[hi]) as usize);
            }
        }
    }

    /// Hash rows of the n-gram table for the token at the end of `toks`.
    fn ple_embedding(&self, toks: &[u32]) -> Vec<f32> {
        let (h, table) = (self.ple_hash.as_ref().unwrap(), self.ple_table.as_ref().unwrap());
        let pos = toks.len() - 1;
        let mut ctx = vec![0u64; h.ngram];
        let dim = table.k();
        let rb = table.info.ty.row_bytes(dim).unwrap_or(0);
        let data = self.data(table);
        // The 16 table rows are independent random reads from a table far larger than RAM: fetch them in parallel so
        // the page faults overlap (sequentially they cost ~16 disk round trips per token).
        let mut rows = Vec::with_capacity((h.ngram - 1) * h.per_gram);
        Self::ple_row_ids(h, toks, pos, &mut ctx, &mut rows);
        let mut out = vec![0f32; dim * rows.len()];
        let ty = table.info.ty;
        out.par_chunks_mut(dim).zip(rows.par_iter()).for_each(|(dst, &row)| {
            dequantize_row(ty, &data[row * rb..(row + 1) * rb], dst, dim);
        });
        out
    }

    fn grouped_norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let n = self.n_embd;
        let mut out = vec![0f32; self.hc * n];
        for s in 0..self.hc {
            ops::rms_norm(
                &x[s * n..(s + 1) * n],
                &w[s * n..(s + 1) * n],
                &mut out[s * n..(s + 1) * n],
                self.eps,
            );
        }
        out
    }

    fn ple_apply(&mut self, il: usize, res: &mut [f32], emb: &[f32]) {
        let (n, hc) = (self.n_embd, self.hc);
        let hash = self.ple_hash.as_ref().unwrap();
        let (kern, dil) = (hash.conv_kernel, hash.ngram);
        let hist_len = (kern - 1) * dil;
        let (gated, normalized, conv_w);
        {
            let p = self.layers[il].ple.as_ref().unwrap();
            let mut key = vec![0f32; hc * n];
            self.mv(&p.key, emb, &mut key);
            let mut value = vec![0f32; n];
            self.mv(&p.value, emb, &mut value);
            let key = self.grouped_norm(&key, &p.norm_key);
            let query = self.grouped_norm(res, &p.norm_query);
            let mut g = vec![0f32; hc * n];
            for s in 0..hc {
                let mut dot = 0f32;
                for d in 0..n {
                    dot += key[s * n + d] * query[s * n + d];
                }
                let sc = dot / (n as f32).sqrt();
                let mag = sc.abs().max(1e-6).sqrt();
                let gate = sigmoid(sc.signum() * mag);
                for d in 0..n {
                    g[s * n + d] = value[d] * gate;
                }
            }
            normalized = self.grouped_norm(&g, &p.norm_conv);
            gated = g;
            conv_w = p.conv.clone();
        }
        // History of earlier normalized vectors, oldest first; missing entries are zero.
        let ch = hc * n;
        let mut conv_out = vec![0f32; ch];
        for k in 0..kern {
            // x[t - (kern-1-k) * dil]
            let back = (kern - 1 - k) * dil;
            if back == 0 {
                for c in 0..ch {
                    conv_out[c] += conv_w[c * kern + k] * normalized[c];
                }
            } else if back <= self.st.ple_hist.len() {
                let h = &self.st.ple_hist[self.st.ple_hist.len() - back];
                for c in 0..ch {
                    conv_out[c] += conv_w[c * kern + k] * h[c];
                }
            }
        }
        for v in &mut conv_out {
            *v = silu(*v);
        }
        self.st.ple_hist.push_back(normalized);
        while self.st.ple_hist.len() > hist_len {
            self.st.ple_hist.pop_front();
        }
        for i in 0..ch {
            res[i] += gated[i] + conv_out[i];
        }
    }

    fn linear_attn(&mut self, il: usize, x: &[f32]) -> Vec<f32> {
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let key_dim = kh * dim;
        let value_dim = vh * dim;
        let conv_ch = 2 * key_dim + value_dim;
        let (qkv_raw, z, ba) = {
            let Mixer::Linear { qkvz, beta_alpha, .. } = &self.layers[il].mixer else {
                unreachable!()
            };
            let mut qkvz_o = vec![0f32; qkvz.rows()];
            self.mv(qkvz, x, &mut qkvz_o);
            let mut ba = vec![0f32; beta_alpha.rows()];
            self.mv(beta_alpha, x, &mut ba);
            let z = qkvz_o.split_off(conv_ch);
            (qkvz_o, z, ba)
        };
        let Mixer::Linear {
            conv1d,
            dt_bias,
            a,
            norm,
            out,
            ..
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let mut qkv = vec![0f32; conv_ch];
        ops::ssm_conv_silu(&qkv_raw, conv1d, &mut self.st.conv[il], &mut qkv, conv_ch, self.ssm_conv);
        let (beta, alpha) = ba.split_at(vh);
        let mut core = vec![0f32; value_dim];
        delta_net_step(
            &qkv,
            alpha,
            beta,
            dt_bias,
            a,
            &mut self.st.ssm[il],
            &mut core,
            kh,
            vh,
            dim,
            self.eps,
        );
        // Gated RMS norm per head with a sigmoid output gate (Qwen3.5 uses silu here).
        let mut normed = vec![0f32; value_dim];
        for h in 0..vh {
            let base = h * dim;
            let ss: f32 = core[base..base + dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let sc = 1.0 / (ss + self.eps).sqrt();
            for d in 0..dim {
                normed[base + d] = core[base + d] * sc * norm[d] * sigmoid(z[base + d]);
            }
        }
        let mut o = vec![0f32; out.rows()];
        self.mv(out, &normed, &mut o);
        o
    }

    /// Rotary embedding at cache position `pos`: plain split-half rope while the (t, h, w) triple is uniform (all text),
    /// interleaved multimodal rope for image positions.
    fn rope_at(&self, v: &mut [f32], n_heads: usize, head_dim: usize, triple: [i32; 3]) {
        if triple[0] == triple[1] && triple[1] == triple[2] {
            ops::rope(v, n_heads, head_dim, self.n_rot, triple[0].max(0) as usize, self.rope_base, 1);
        } else {
            let sec = self.rope_sections;
            ops::rope_imrope(
                v,
                n_heads,
                head_dim,
                self.n_rot,
                [triple[0], triple[1], triple[2], 0],
                sec,
                self.rope_base,
            );
        }
    }

    fn full_attn(&mut self, il: usize, x: &[f32], pos: usize) -> Vec<f32> {
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        // Sparse attention: past ~2050 tokens only the blocks the indexer picks (plus the token's own block) are attended.
        let sel = self.indexer_select(il, x, pos);
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            ..
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let mut qfull = vec![0f32; q.rows()];
        self.mv(q, x, &mut qfull);
        let mut qh = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for h in 0..nh {
            qh[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        ops::rms_norm_heads(&mut qh, q_norm, nh, hd, self.eps);
        let mut kc = vec![0f32; nkv * hd];
        self.mv(k, x, &mut kc);
        let mut vc = vec![0f32; nkv * hd];
        self.mv(v, x, &mut vc);
        ops::rms_norm_heads(&mut kc, k_norm, nkv, hd, self.eps);
        let triple = self.st.rope_pos[pos];
        self.rope_at(&mut qh, nh, hd, triple);
        self.rope_at(&mut kc, nkv, hd, triple);
        self.st.kv_k[il].truncate(pos * nkv * hd);
        self.st.kv_v[il].truncate(pos * nkv * hd);
        self.st.kv_k[il].extend_from_slice(&kc);
        self.st.kv_v[il].extend_from_slice(&vc);
        let ts: Vec<usize> = sel.unwrap_or_else(|| (0..=pos).collect());
        let n_t = ts.len();
        let (ck, cv) = (&self.st.kv_k[il], &self.st.kv_v[il]);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut att = vec![0f32; nh * hd];
        let mut sc = vec![0f32; n_t];
        for h in 0..nh {
            let kvh = h / group;
            let qv = &qh[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for (i, &t) in ts.iter().enumerate() {
                let kv = &ck[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                sc[i] = s;
                mx = mx.max(s);
            }
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let out = &mut att[h * hd..(h + 1) * hd];
            for (i, &t) in ts.iter().enumerate() {
                let w = sc[i] / sum;
                let vv = &cv[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                for d in 0..hd {
                    out[d] += w * vv[d];
                }
            }
        }
        ops::mul_sigmoid_inplace(&mut att, &gate);
        let mut out = vec![0f32; o.rows()];
        self.mv(o, &att, &mut out);
        out
    }

    /// Updates the indexer caches for the token at `pos` and returns the positions to attend to, or `None` while
    /// every position is kept (at most `top_k / kpool` complete blocks, so contexts up to ~`top_k` tokens).
    fn indexer_select(&mut self, il: usize, x: &[f32], pos: usize) -> Option<Vec<usize>> {
        let Mixer::Full { idx: Some(w), .. } = &self.layers[il].mixer else {
            return None;
        };
        let (kpool, idim, nih) = (self.kpool, self.idx_dim, self.idx_heads);
        let top_pool = self.idx_top_k / kpool;
        // Raw key of this position; the pooled key of a block is built once its last member arrives.
        let mut k_raw = vec![0f32; idim];
        self.mv(&w.k_proj, x, &mut k_raw);
        self.st.idx_k[il].truncate(pos * idim);
        self.st.idx_k[il].extend_from_slice(&k_raw);
        self.st.idx_p[il].truncate((pos / kpool) * idim);
        let nv = (pos + 1) / kpool;
        if (pos + 1).is_multiple_of(kpool) {
            let b = nv - 1;
            let mut pooled = vec![0f32; idim];
            for m in 0..kpool {
                let row = &self.st.idx_k[il][(b * kpool + m) * idim..(b * kpool + m + 1) * idim];
                for d in 0..idim {
                    pooled[d] += row[d] / kpool as f32;
                }
            }
            let mut normed = vec![0f32; idim];
            ops::rms_norm(&pooled, &w.k_norm, &mut normed, self.eps);
            let first = self.st.rope_pos[b * kpool];
            self.rope_at(&mut normed, 1, idim, first);
            self.st.idx_p[il].extend_from_slice(&normed);
        }
        let mut q = vec![0f32; nih * idim];
        self.mv(&w.q_proj, x, &mut q);
        ops::rms_norm_heads(&mut q, &w.q_norm, nih, idim, self.eps);
        let own = self.st.rope_pos[pos];
        self.rope_at(&mut q, nih, idim, own);
        if nv <= top_pool {
            return None;
        }
        let wscale = 1.0 / (idim as f32).sqrt();
        let pools = &self.st.idx_p[il];
        let mut score: Vec<(f32, usize)> = (0..nv)
            .map(|b| {
                let kp = &pools[b * idim..(b + 1) * idim];
                let mut s = 0f32;
                for h in 0..nih {
                    let qh = &q[h * idim..(h + 1) * idim];
                    s += qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wscale;
                }
                (s, b)
            })
            .collect();
        score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        score.truncate(top_pool);
        let mut blocks: Vec<usize> = score.iter().map(|&(_, b)| b).collect();
        blocks.sort_unstable();
        let mut ts: Vec<usize> = blocks.iter().flat_map(|&b| b * kpool..(b + 1) * kpool).collect();
        let n_tail = (pos + 1) % kpool;
        ts.extend(pos + 1 - n_tail..=pos);
        if n_tail == 0 {
            // The token's own block is complete: it is only visible if the indexer picked it (matches the reference).
            ts.sort_unstable();
            return Some(ts);
        }
        Some(ts)
    }

    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let f = &self.layers[il].ffn;
        let mut logits = vec![0f32; self.n_expert];
        self.mv(&f.router, x, &mut logits);
        let mut out = self.routed_experts(il, x, &logits);
        let sh = self.shared_expert(il, x);
        for (o, s) in out.iter_mut().zip(&sh) {
            *o += s;
        }
        out
    }

    fn routed_experts(&self, il: usize, x: &[f32], logits: &[f32]) -> Vec<f32> {
        let f = &self.layers[il].ffn;
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        let mut idx: Vec<usize> = (0..self.n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        idx.truncate(self.n_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum();
        let n = self.n_embd;
        let mut out = vec![0f32; n];
        let (rows_gu, rows_d) = (f.gate_exps.rows(), f.down_exps.rows());
        let (rb_gu, rb_d) = (
            f.gate_exps.info.ty.row_bytes(f.gate_exps.k()).unwrap_or(0),
            f.down_exps.info.ty.row_bytes(f.down_exps.k()).unwrap_or(0),
        );
        let (gate_all, up_all, down_all) = (self.data(&f.gate_exps), self.data(&f.up_exps), self.data(&f.down_exps));
        let (ty_g, ty_u, ty_d) = (f.gate_exps.info.ty, f.up_exps.info.ty, f.down_exps.info.ty);
        let (k_gu, k_d) = (f.gate_exps.k(), f.down_exps.k());
        let use_shared_q8 =
            ocak_cpu::q8::enabled() && k_gu.is_multiple_of(32) && ocak_cpu::q8::supported(ty_g) && ocak_cpu::q8::supported(ty_u);
        let shared_act = if use_shared_q8 {
            let mut a = ocak_cpu::q8::Q8Act::default();
            a.quantize(&x[..k_gu]);
            Some(a)
        } else {
            None
        };
        let parts: Vec<Vec<f32>> = idx
            .par_iter()
            .map(|&e| {
                let mut gate = vec![0f32; rows_gu];
                let mut up = vec![0f32; rows_gu];
                let gw = &gate_all[e * rows_gu * rb_gu..(e + 1) * rows_gu * rb_gu];
                let uw = &up_all[e * rows_gu * rb_gu..(e + 1) * rows_gu * rb_gu];
                if let Some(a) = shared_act.as_ref() {
                    ocak_cpu::q8::rows_dot_q8(ty_g, gw, rb_gu, a, &mut gate);
                    ocak_cpu::q8::rows_dot_q8(ty_u, uw, rb_gu, a, &mut up);
                } else {
                    gemv_serial(ty_g, gw, x, &mut gate, k_gu, rows_gu);
                    gemv_serial(ty_u, uw, x, &mut up, k_gu, rows_gu);
                }
                let mut mid = vec![0f32; rows_gu];
                ops::swiglu(&gate, &up, &mut mid);
                let mut down = vec![0f32; rows_d];
                gemv_serial(
                    ty_d,
                    &down_all[e * rows_d * rb_d..(e + 1) * rows_d * rb_d],
                    &mid,
                    &mut down,
                    k_d,
                    rows_d,
                );
                let w = probs[e] / wsum;
                for v in &mut down {
                    *v *= w;
                }
                down
            })
            .collect();
        for part in &parts {
            for d in 0..n {
                out[d] += part[d];
            }
        }
        out
    }

    /// Routed experts for `n` tokens at once: route every token, group the (token, slot) pairs by expert and run each
    /// expert's three matrices once over its tokens (`gemm`), so the weights are read once per chunk instead of once
    /// per token. `xs` holds `n` rows of `n_embd`, `logits` `n` rows of `n_expert`; each token's output is the same
    /// rank-ordered, weight-scaled sum `routed_experts` produces.
    fn routed_experts_batch(&self, il: usize, xs: &[f32], logits: &[f32], n: usize) -> Vec<f32> {
        let f = &self.layers[il].ffn;
        let (ne, nu, e) = (self.n_expert, self.n_used, self.n_embd);
        let mut wts = vec![0f32; n * nu];
        let mut lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for t in 0..n {
            let lg = &logits[t * ne..(t + 1) * ne];
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = lg.iter().map(|l| (l - mx).exp()).collect();
            let sum: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= sum;
            }
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            idx.truncate(nu);
            let wsum: f32 = idx.iter().map(|&x| probs[x]).sum();
            for (slot, &ex) in idx.iter().enumerate() {
                wts[t * nu + slot] = probs[ex] / wsum;
                lists[ex].push((t, slot));
            }
        }
        let (rows_gu, rows_d) = (f.gate_exps.rows(), f.down_exps.rows());
        let (rb_gu, rb_d) = (
            f.gate_exps.info.ty.row_bytes(f.gate_exps.k()).unwrap_or(0),
            f.down_exps.info.ty.row_bytes(f.down_exps.k()).unwrap_or(0),
        );
        let (gate_all, up_all, down_all) = (self.data(&f.gate_exps), self.data(&f.up_exps), self.data(&f.down_exps));
        let (ty_g, ty_u, ty_d) = (f.gate_exps.info.ty, f.up_exps.info.ty, f.down_exps.info.ty);
        let (k_gu, k_d) = (f.gate_exps.k(), f.down_exps.k());
        // One expert per task: each runs its three matrices serially over its tokens, so the weights are read once.
        let done: Vec<(usize, Vec<f32>)> = lists
            .par_iter()
            .enumerate()
            .filter(|(_, list)| !list.is_empty())
            .map(|(ex, list)| {
                let cnt = list.len();
                let mut x = vec![0f32; cnt * k_gu];
                for (i, &(t, _)) in list.iter().enumerate() {
                    x[i * k_gu..(i + 1) * k_gu].copy_from_slice(&xs[t * k_gu..(t + 1) * k_gu]);
                }
                let mut g = vec![0f32; cnt * rows_gu];
                let mut u = vec![0f32; cnt * rows_gu];
                gemv::gemm_serial(
                    ty_g,
                    &gate_all[ex * rows_gu * rb_gu..(ex + 1) * rows_gu * rb_gu],
                    &x,
                    &mut g,
                    k_gu,
                    rows_gu,
                    cnt,
                );
                gemv::gemm_serial(
                    ty_u,
                    &up_all[ex * rows_gu * rb_gu..(ex + 1) * rows_gu * rb_gu],
                    &x,
                    &mut u,
                    k_gu,
                    rows_gu,
                    cnt,
                );
                let mut mid = vec![0f32; cnt * rows_gu];
                for i in 0..cnt {
                    let r = i * rows_gu..(i + 1) * rows_gu;
                    ops::swiglu(&g[r.clone()], &u[r.clone()], &mut mid[r]);
                }
                let mut d = vec![0f32; cnt * rows_d];
                gemv::gemm_serial(
                    ty_d,
                    &down_all[ex * rows_d * rb_d..(ex + 1) * rows_d * rb_d],
                    &mid,
                    &mut d,
                    k_d,
                    rows_d,
                    cnt,
                );
                (ex, d)
            })
            .collect();
        let mut slot_out = vec![0f32; n * nu * e];
        for (ex, d) in &done {
            for (i, &(t, slot)) in lists[*ex].iter().enumerate() {
                let w = wts[t * nu + slot];
                let dst = (t * nu + slot) * e;
                for (o, v) in slot_out[dst..dst + e].iter_mut().zip(&d[i * rows_d..i * rows_d + e]) {
                    *o = v * w;
                }
            }
        }
        let mut out = vec![0f32; n * e];
        for t in 0..n {
            let o = &mut out[t * e..(t + 1) * e];
            for slot in 0..nu {
                let so = &slot_out[(t * nu + slot) * e..(t * nu + slot + 1) * e];
                for (ov, v) in o.iter_mut().zip(so) {
                    *ov += v;
                }
            }
        }
        out
    }

    fn shared_expert(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let f = &self.layers[il].ffn;
        let n = self.n_embd;
        let mut gs = vec![0f32; self.n_ff_sh];
        let mut us = vec![0f32; self.n_ff_sh];
        self.mv(&f.gate_sh, x, &mut gs);
        self.mv(&f.up_sh, x, &mut us);
        let mut mids = vec![0f32; self.n_ff_sh];
        ops::swiglu(&gs, &us, &mut mids);
        let mut sh = vec![0f32; n];
        self.mv(&f.down_sh, &mids, &mut sh);
        let sg = sigmoid(x.iter().zip(&f.gate_sh_inp).map(|(a, b)| a * b).sum::<f32>());
        for d in 0..n {
            sh[d] *= sg;
        }
        sh
    }

    fn step(&mut self, token: u32, pos: usize, want_logits: bool) -> Result<(), EngineError> {
        if token as usize >= self.tok_embd.rows() {
            return Err(EngineError::Context(format!("token id {token} out of range")));
        }
        let emb = self.embed_row(token);
        let p = (pos as i64 + self.rope_delta) as i32;
        self.step_emb(emb, token, pos, [p; 3], want_logits)
    }

    /// One position from an input embedding. `hist_tok` is the token the PLE n-gram hash sees (the image stand-in token
    /// for image positions) and `rope` the multimodal RoPE position triple.
    fn step_emb(&mut self, emb: Vec<f32>, hist_tok: u32, pos: usize, rope: [i32; 3], want_logits: bool) -> Result<(), EngineError> {
        if pos > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        // A rewind is only valid for the KV cache (recurrent state cannot rewind): the engine resets first.
        self.st.toks.truncate(pos);
        self.st.toks.push(hist_tok);
        self.st.rope_pos.truncate(pos);
        self.st.rope_pos.push(rope);
        if pos >= self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        let n = self.n_embd;
        let mut res = Vec::with_capacity(self.hc * n);
        for _ in 0..self.hc {
            res.extend_from_slice(&emb);
        }
        let ple_emb = if self.ple_hash.is_some() {
            Some(self.ple_embedding(&self.st.toks))
        } else {
            None
        };
        let lim = std::env::var("OCAK_QWEN4_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        // Research hook (OCAK_QWEN4_PRED=file): how well does layer `il`'s router, run on the residual stream k layers
        // earlier (k = 0, 1, 2: the entry of layer il, il-1, il-2), predict the experts layer `il` really picks?
        let pred_path = std::env::var("OCAK_QWEN4_PRED").ok();
        let mut entries: Vec<Vec<f32>> = Vec::new();
        for il in 0..self.layers.len().min(lim) {
            if self.layers[il].ple.is_some() {
                let pe = ple_emb.as_ref().unwrap();
                self.ple_apply(il, &mut res, pe);
            }
            if pred_path.is_some() {
                entries.push(res.clone());
            }
            let t0 = std::time::Instant::now();
            let (cur, inject) = self.hc_mix(&self.layers[il].hc_attn, &res);
            let t1 = std::time::Instant::now();
            let block = match self.layers[il].mixer {
                Mixer::Linear { .. } => self.linear_attn(il, &cur),
                Mixer::Full { .. } => self.full_attn(il, &cur, pos),
            };
            let t2 = std::time::Instant::now();
            self.hc_combine(&mut res, &block, &inject);
            let (cur, inject) = self.hc_mix(&self.layers[il].hc_ffn, &res);
            let t3 = std::time::Instant::now();
            if let Some(path) = &pred_path {
                let top = |x: &[f32], n: usize| -> Vec<usize> {
                    let mut lg = vec![0f32; self.n_expert];
                    self.mv(&self.layers[il].ffn.router, x, &mut lg);
                    let mut idx: Vec<usize> = (0..lg.len()).collect();
                    idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
                    idx.truncate(n);
                    idx
                };
                let join = |v: Vec<usize>| v.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" ");
                let mut line = format!("{il} {}", join(top(&cur, 8)));
                for k in 0..3usize {
                    if il >= k {
                        let (mix, _) = self.hc_mix(&self.layers[il].hc_ffn, &entries[il - k]);
                        line.push_str(&format!(" ; {}", join(top(&mix, 24))));
                    } else {
                        line.push_str(" ;");
                    }
                }
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = writeln!(f, "{line}");
                }
            }
            let block = self.ffn(il, &cur);
            let t4 = std::time::Instant::now();
            self.prof[0] += (t1 - t0).as_secs_f64();
            self.prof[1] += (t2 - t1).as_secs_f64();
            self.prof[2] += (t3 - t2).as_secs_f64();
            self.prof[3] += (t4 - t3).as_secs_f64();
            self.hc_combine(&mut res, &block, &inject);
        }
        let (cur, _) = self.hc_mix(&self.head, &res);
        self.hidden.copy_from_slice(&cur);
        if want_logits {
            if std::env::var("OCAK_QWEN4_PROF").is_ok() {
                eprintln!(
                    "prof hc_attn {:.3} mixer {:.3} hc_ffn {:.3} ffn {:.3}",
                    self.prof[0], self.prof[1], self.prof[2], self.prof[3]
                );
                self.prof = [0.0; 6];
            }
            let out = &self.output;
            gemv::gemv(
                out.info.ty,
                self.g.tensor_data(&out.info),
                &cur,
                &mut self.logits,
                out.k(),
                out.rows(),
            );
            if std::env::var("OCAK_QWEN4_TOP").is_ok() {
                let l = &self.logits;
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + l.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top: Vec<String> = idx[..6].iter().map(|&i| format!("{i}:{:.3}", l[i] - lse)).collect();
                eprintln!("TOP pos={pos} {}", top.join(" "));
                let h = &self.hidden;
                eprintln!("HID l2={:.4} {:?}", h.iter().map(|v| v * v).sum::<f32>().sqrt(), &h[..6]);
            }
        }
        Ok(())
    }
}

/// VRAM plan of the Vulkan executor (bytes), derived from the GGUF alone.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Mem {
    /// Dense weights (attention/DeltaNet, hyper-connections, shared experts, router, indexer, output head).
    pub dense: u64,
    /// All routed-expert tensors.
    pub experts: u64,
    /// One layer's routed-expert tensors (also the size of the VRAM staging copies used for prefill).
    pub expert_layer: u64,
    /// Activation scratch of the batched kernels (includes fixed-size `ix.raw` ring buffers).
    pub scratch: u64,
    /// KV cache plus VRAM-resident indexer caches per 16 tokens of context (without RBA).
    pub page_bytes: u64,
    /// Number of full-attention layers in the planned span.
    pub n_full: u64,
    /// Full KV bytes per 16 tokens across all full-attention layers in the span.
    pub kv_page_bytes: u64,
    /// Pooled indexer key bytes per 16 tokens across all full-attention layers (`f16` when `qwen4_pooled_f16()`).
    pub pooled_page_bytes: u64,
    /// Indexer block pooling ratio (`kpool`, 0 when model has no sparse indexer).
    pub kpool: u64,
    /// Unpooled raw indexer keys per 16 tokens of context (0 with ring-buffered `ix.raw`).
    pub raw_page_bytes: u64,
    /// Bytes per 16-token page of the largest single Vulkan buffer: one attention layer's KV (every layer has its own
    /// buffer, as do its indexer caches), which is what Vulkan's 4 GiB storage-buffer limit applies to.
    pub kv_buffer_page_bytes: u64,
}

/// True when Qwen4's unpooled raw indexer keys (`ix.raw`) should live in host-visible GTT instead of VRAM.
/// With ring-buffered `ix.raw` (~10–15 MiB total), keeping them in VRAM avoids PCIe writes per token;
/// `OCAK_QWEN4_RAW_GTT=1` still allows forcing GTT if desired.
pub(crate) fn qwen4_raw_in_gtt() -> bool {
    std::env::var("OCAK_QWEN4_RAW_GTT").is_ok_and(|v| v == "1")
}

/// True when Qwen4's pooled indexer keys (`ix.pooled`) are stored packed as FP16 (`packHalf2x16`),
/// halving VRAM (1.25 GiB -> 640 MiB at 1M) and doubling `idx_score` bandwidth. Opt-in (`OCAK_QWEN4_IDX_F16=1`)
/// so default remains 100% bit-exact FP32 (FP16 rounding can occasionally flip a boundary top-512 tie-break).
pub(crate) fn qwen4_pooled_f16() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_QWEN4_IDX_F16").is_ok_and(|v| v == "1"))
}

/// True when prefill overlaps the staging copy of the next host-resident layer's experts with the current layer's
/// compute on the copy queue (a second VRAM staging set, one more layer of experts, taken from the expert budget only
/// while some experts live in host memory). `OCAK_QWEN4_STAGE_OVERLAP=0` turns it off.
pub(crate) fn qwen4_stage_overlap() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("OCAK_QWEN4_STAGE_OVERLAP").is_ok_and(|v| v == "0"))
}

/// True when the file carries its own MTP block after the main layers (the layout llama.cpp converters write:
/// `block_count` counts it and `nextn_predict_layers` is 1), not in a separate `mtp-*.gguf`.
pub(crate) fn has_embedded_mtp(g: &GgufFile) -> bool {
    let (Some(bc), Some(nextn)) = (g.arch_u64("block_count"), g.arch_u64("nextn_predict_layers")) else {
        return false;
    };
    nextn == 1 && bc > 0 && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", bc - 1)).is_some()
}

/// Number of main layers: `block_count` without an embedded MTP block.
pub(crate) fn main_layers(g: &GgufFile) -> Option<usize> {
    let bc = g.arch_u64("block_count")? as usize;
    Some(if has_embedded_mtp(g) { bc - 1 } else { bc })
}

impl Qwen4Mem {
    pub fn from_gguf(g: &GgufFile, prefill_batch: usize) -> Option<Self> {
        Self::of_layers(g, prefill_batch, 0..main_layers(g)?)
    }

    /// The same for the layers `span` alone, with what follows the last layer if that is one of them.
    pub fn of_layers(g: &GgufFile, prefill_batch: usize, span: std::ops::Range<usize>) -> Option<Self> {
        let n_layer = main_layers(g)?;
        let interval = g.arch_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
        let n_full = span.clone().filter(|i| (i + 1).is_multiple_of(interval)).count() as u64;
        let (mut dense, mut experts, mut expert_layer) = (0u64, 0u64, 0u64);
        let mtp_pfx = if has_embedded_mtp(g) {
            format!("blk.{n_layer}.")
        } else {
            String::from("\0")
        };
        let first = format!("blk.{}.", span.start);
        let elsewhere = |name: &str| match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((i, _)) => i.parse().is_ok_and(|i: usize| i < n_layer && !span.contains(&i)),
            None => span.end < n_layer,
        };
        for t in &g.tensors {
            match t.name.as_str() {
                n if elsewhere(n) => {}
                "token_embd.weight" | "per_layer_token_embd.weight" => {}
                // The MTP block a combined file carries after the main layers is sized by `mtp_memory`, not here.
                n if n.starts_with(&mtp_pfx) => {}
                n if n.ends_with("_exps.weight") => {
                    experts += t.n_bytes;
                    if n.starts_with(&first) {
                        expert_layer += t.n_bytes;
                    }
                }
                _ => dense += t.n_bytes,
            }
        }
        let n_kv = g.arch_u64("attention.head_count_kv")? as usize;
        let hd = g.arch_u64("attention.key_length")? as usize;
        let idx_dim = g.arch_u64("attention.indexer.key_length").unwrap_or(0);
        let kpool = g
            .ints("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .unwrap_or(0) as u64;
        let kv_buffer_page_bytes = crate::fit::kv_page_words(n_kv, hd) as u64 * 4;
        let kv_page_bytes = n_full * kv_buffer_page_bytes;
        let mut page = kv_page_bytes;
        let mut pooled_page_bytes = 0u64;
        let mut raw_ring_vram = 0u64;
        if let Some(blocks) = 16u64.checked_div(kpool) {
            let elem_bytes = if qwen4_pooled_f16() { 2u64 } else { 4u64 };
            pooled_page_bytes = n_full * (blocks * idx_dim * elem_bytes);
            page += pooled_page_bytes;
            // Fixed-size ring buffer per full layer (~1.5 MiB/layer instead of 5 GiB at 1M context).
            if !qwen4_raw_in_gtt() {
                let ring_toks = (prefill_batch.max(1024) as u64 + 64).next_multiple_of(kpool.max(64));
                raw_ring_vram = n_full * ring_toks * idx_dim * 4;
            }
            // The indexer's score scratch: one row of blocks per idx_score_slice() token, capped at 64 MiB
            // in `vram_for_cap` (`page_bytes` keeps a conservative per-page upper bound at short contexts).
            let slice = {
                #[cfg(feature = "vulkan")]
                {
                    ocak_vk::idx_score_slice() as usize
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    128usize
                }
            };
            page += (prefill_batch.min(slice) as u64) * blocks * 4;
        }
        Some(Self {
            dense,
            experts,
            expert_layer,
            // Activation Bufs scale with `prefill_batch`: 416 MiB at 1024, 832 MiB at 2048, 1248 MiB at 3072,
            // plus the small fixed `ix.raw` ring buffers.
            scratch: (416 << 20) * (prefill_batch as u64).div_ceil(1024).max(1) + raw_ring_vram,
            page_bytes: page,
            n_full,
            kv_page_bytes,
            pooled_page_bytes,
            kpool,
            raw_page_bytes: 0,
            kv_buffer_page_bytes,
        })
    }

    /// Fixed VRAM cost of the RBA page bank across all full-attention layers in this span.
    pub fn rba_bank_bytes(&self, rba_pages: usize) -> u64 {
        let bank = rba_pages as u64 * self.kv_buffer_page_bytes;
        let state = (4 + 2 * rba_pages as u64) * 4;
        self.n_full * (bank + state)
    }

    /// Incremental VRAM per 16 tokens when RBA keeps the full KV in cold host/GTT memory:
    /// pooled indexer keys + `pt_vram` (1 u32/page/layer) + `pos3_all` (12 B/tok).
    pub fn rba_page_bytes(&self) -> u64 {
        self.pooled_page_bytes + self.n_full * 4 + 16 * 12
    }

    /// Exact VRAM taken by sequence caches + `idx_score` scratch at context `cap`.
    /// When `rba_pages` is `Some(s)`, KV lives in cold GTT and only the fixed `s`-page VRAM bank +
    /// per-layer `pt_vram` live in VRAM.
    pub fn vram_for_cap(&self, cap: usize, rba_pages: Option<usize>, prefill_batch: usize) -> u64 {
        let pages = cap.div_ceil(16) as u64 + 1;
        let kv_vram = match rba_pages {
            Some(s) => self.rba_bank_bytes(s) + self.n_full * pages * 4,
            None => pages * self.kv_page_bytes,
        };
        let (pooled_vram, score_vram) = if let Some(b_cap) = (cap as u64).checked_div(self.kpool) {
            let blocks = b_cap + 8;
            let per_page_blocks = (16u64 / self.kpool).max(1);
            let per_block = self.pooled_page_bytes / per_page_blocks;
            let rows = {
                #[cfg(feature = "vulkan")]
                {
                    ocak_vk::idx_score_rows(cap, self.kpool as usize, prefill_batch) as u64
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let max_by_mem = ((64u64 << 20) / (blocks.max(1) * 4)).max(1);
                    128u64.min(prefill_batch.max(1) as u64).min(max_by_mem).max(1)
                }
            };
            (blocks * per_block, rows * blocks * 4)
        } else {
            (0, 0)
        };
        let pos3_vram = (cap as u64 + prefill_batch as u64) * 12;
        kv_vram + pooled_vram + score_vram + pos3_vram
    }

    /// Host GTT memory taken by the cold KV cache at capacity `cap` when RBA is active.
    pub fn cold_kv_bytes(&self, cap: usize) -> u64 {
        (cap.div_ceil(16) as u64 + 1) * self.kv_page_bytes
    }

    /// VRAM to leave free for the Vulkan vision encoder (about 0.8 GB of weights and activations that load after the
    /// model) when a projector for this model sits next to it; without room it squeezes into spill memory and produces
    /// garbage embeddings.
    pub fn vision_reserve(g: &GgufFile) -> u64 {
        let Some(dir) = g.path.parent() else { return 0 };
        let Some(width) = g.arch_u64("embedding_length") else { return 0 };
        let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
        let found = rd.flatten().any(|e| {
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with("mmproj")
                && name.ends_with(".gguf")
                && GgufFile::open(&p).ok().is_some_and(|m| {
                    m.get_str("clip.projector_type") == Some("qwen3vl_merger") && m.get_u64("clip.vision.projection_dim") == Some(width)
                })
        });
        // The encoder loads lazily on the first image request (host-resident until
        // then, CPU fallback when VRAM is full), so planning reserves only a small
        // activation margin for it; experts stay resident at every tier with the
        // projector present, and grow() steps the budget down if the fit fails.
        if found {
            256 << 20
        } else {
            0
        }
    }

    /// VRAM held regardless of where the routed experts live: dense weights, scratch and one staging layer.
    pub fn min_resident(&self) -> u64 {
        self.dense + self.scratch + self.expert_layer
    }
}

/// Position triples after going back to the first `n` tokens of the sequence: those it had, which are not plain ones from an
/// image on. Plain ones where there are none.
fn keep_positions(rope: &mut Vec<[i32; 3]>, n: usize) {
    rope.truncate(n);
    rope.extend((rope.len()..n).map(|p| [p as i32; 3]));
}

/// The parts of a linear state that `Qwen4Vk::export_linear_state` wrote: the token history, the PLE conv history (`hist`
/// values) and the states of the DeltaNet layers (`device` bytes). `None` when it does not fit; its counts may come from a
/// file and be anything.
pub(crate) fn split_linear_state(data: &[u8], hist: usize, device: usize) -> Option<(Vec<u32>, Vec<f32>, &[u8])> {
    // A count, then as many values of 4 bytes.
    fn counted(b: &[u8]) -> Option<(&[u8], &[u8])> {
        let (n, rest) = b.split_first_chunk::<8>()?;
        rest.split_at_checked(usize::try_from(u64::from_le_bytes(*n)).ok()?.checked_mul(4)?)
    }
    let (toks, rest) = counted(data)?;
    let (ple, states) = counted(rest)?;
    if ple.len() != hist * 4 || states.len() != device {
        return None;
    }
    let toks = toks.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let ple = ple.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    Some((toks, ple, states))
}

// Accessors used by the Vulkan executor (`qwen4_vk`), which keeps this one as its CPU half.
impl Qwen4Exec {
    pub(crate) fn dims(&self) -> (usize, usize, usize, usize, usize, usize) {
        (self.n_embd, self.hc, self.n_head, self.n_head_kv, self.head_dim, self.n_rot)
    }
    pub(crate) fn ssm_dims(&self) -> (usize, usize, usize, usize) {
        (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim, self.ssm_conv)
    }
    /// `(indexer heads, indexer key width, top_k tokens, block size)`; block size 0 when the model has no indexer.
    pub(crate) fn idx_params(&self) -> (usize, usize, usize, usize) {
        (self.idx_heads, self.idx_dim, self.idx_top_k, self.kpool)
    }
    pub(crate) fn eps_base(&self) -> (f32, f32) {
        (self.eps, self.rope_base)
    }
    pub(crate) fn weights(&self) -> (&[Layer], &Mat, &Hc) {
        (&self.layers, &self.output, &self.head)
    }
    /// `(conv kernel, dilation, PLE embedding width)` when the model has n-gram PLE embeddings.
    pub(crate) fn ple_params(&self) -> Option<(usize, usize, usize)> {
        let h = self.ple_hash.as_ref()?;
        let dim = self.layers.iter().find_map(|l| l.ple.as_ref()).map_or(0, |p| p.key.k());
        Some((h.conv_kernel, h.ngram, dim))
    }
    pub(crate) fn n_expert_used(&self) -> (usize, usize) {
        (self.n_expert, self.n_used)
    }

    /// Dequantised embedding row of `token`.
    pub(crate) fn embed_row(&self, token: u32) -> Vec<f32> {
        let n = self.n_embd;
        let mut emb = vec![0f32; n];
        let rb = self.tok_embd.info.ty.row_bytes(n).unwrap_or(0);
        let data = self.data(&self.tok_embd);
        dequantize_row(
            self.tok_embd.info.ty,
            &data[token as usize * rb..(token as usize + 1) * rb],
            &mut emb,
            n,
        );
        emb
    }

    /// Records `token` at `pos` in the token history; returns the PLE embedding for it, if the model has one.
    /// Records an input at `pos` in the token history: `hist_tok` is what the PLE hashes (the image stand-in token for
    /// image positions) and `rope` is the multimodal position triple; returns the PLE embedding, if the model has one.
    pub(crate) fn begin_input(&mut self, hist_tok: u32, pos: usize, rope: [i32; 3]) -> Result<Option<Vec<f32>>, EngineError> {
        let token = hist_tok;
        if token as usize >= self.tok_embd.rows() {
            return Err(EngineError::Context(format!("token id {token} out of range")));
        }
        if pos > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        if pos >= self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        self.st.toks.truncate(pos);
        self.st.toks.push(token);
        self.st.rope_pos.truncate(pos);
        self.st.rope_pos.push(rope);
        Ok(if self.ple_hash.is_some() && !self.ple_elsewhere {
            Some(self.ple_embedding(&self.st.toks))
        } else {
            None
        })
    }

    /// Batch form of `begin_input` for prefill: records every input's token/rope history first, then computes all
    /// PLE embeddings in one parallel pass so the random n-gram table reads of the whole chunk overlap. Returns the
    /// flat `[n, rows_per_token, dim]` embeddings, or None when the model has no PLE.
    pub(crate) fn begin_inputs_batch(&mut self, hist: &[(u32, [i32; 3])], pos0: usize) -> Result<Option<Vec<f32>>, EngineError> {
        let n = hist.len();
        if pos0 > self.st.toks.len() {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        if pos0 + n > self.max_ctx {
            return Err(EngineError::Context("qwen4exp: context window exceeded".into()));
        }
        for &(tok, _) in hist {
            if tok as usize >= self.tok_embd.rows() {
                return Err(EngineError::Context(format!("token id {tok} out of range")));
            }
        }
        self.st.toks.truncate(pos0);
        self.st.rope_pos.truncate(pos0);
        for &(tok, rope) in hist {
            self.st.toks.push(tok);
            self.st.rope_pos.push(rope);
        }
        let Some(h) = self.ple_hash.as_ref().filter(|_| !self.ple_elsewhere) else {
            return Ok(None);
        };
        let table = self.ple_table.as_ref().expect("PLE table without hash config");
        let dim = table.k();
        let rb = table.info.ty.row_bytes(dim).unwrap_or(0);
        let data = self.data(table);
        let rows_per_tok = (h.ngram - 1) * h.per_gram;
        let mut rows = Vec::with_capacity(n * rows_per_tok);
        let mut ctx = vec![0u64; h.ngram];
        for i in 0..n {
            Self::ple_row_ids(h, &self.st.toks, pos0 + i, &mut ctx, &mut rows);
        }
        let ty = table.info.ty;
        let mut out = vec![0f32; dim * rows.len()];
        out.par_chunks_mut(dim).zip(rows.par_iter()).for_each(|(dst, &row)| {
            dequantize_row(ty, &data[row * rb..(row + 1) * rb], dst, dim);
        });
        Ok(Some(out))
    }

    /// `ffn_routed` for a chunk of `n` tokens (rows of `x` / `logits`), batched by expert.
    pub(crate) fn ffn_routed_batch(&self, il: usize, x: &[f32], logits: &[f32], n: usize) -> Vec<f32> {
        if n == 1 {
            return self.routed_experts(il, x, logits);
        }
        self.routed_experts_batch(il, x, logits, n)
    }

    /// CPU-side sequence state: the token history (for the PLE n-gram hash) and the PLE conv history, flattened.
    pub(crate) fn cpu_snapshot(&self) -> (Vec<u32>, Vec<f32>) {
        (self.st.toks.clone(), self.st.ple_hist.iter().flatten().copied().collect())
    }

    /// Drops the last `n` positions of the CPU-side history (rejected speculative tokens).
    pub(crate) fn cpu_drop_last(&mut self, n: usize) {
        let keep = self.st.toks.len().saturating_sub(n);
        self.st.toks.truncate(keep);
        self.st.rope_pos.truncate(keep);
    }

    /// Exchanges the CPU-side sequence state with `other` (multi-slot decode keeps one per sequence).
    pub(crate) fn state_clone(&self) -> State {
        self.st.clone()
    }

    pub(crate) fn swap_state(&mut self, other: &mut State) {
        std::mem::swap(&mut self.st, other);
    }

    pub(crate) fn cpu_restore(&mut self, toks: Vec<u32>, hist: &[f32]) {
        keep_positions(&mut self.st.rope_pos, toks.len());
        self.st.toks = toks;
        self.st.ple_hist.clear();
        let row = self.hc * self.n_embd;
        for c in hist.chunks_exact(row) {
            self.st.ple_hist.push_back(c.to_vec());
        }
    }

    pub(crate) fn set_ple_elsewhere(&mut self) {
        self.ple_elsewhere = true;
    }

    pub(crate) fn image_token(&self) -> u32 {
        self.ple_hash.as_ref().map_or(0, |h| h.image_token)
    }

    pub(crate) fn rope_sections(&self) -> [usize; 4] {
        self.rope_sections
    }

    pub(crate) fn set_delta(&mut self, d: i64) {
        self.rope_delta = d;
    }

    pub(crate) fn reset_state(&mut self) {
        let _ = self.reset_recurrent();
    }
}

impl Executor for Qwen4Exec {
    fn name(&self) -> String {
        "CPU (qwen4exp reference)".into()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for c in &mut self.st.conv {
            c.fill(0.0);
        }
        for s in &mut self.st.ssm {
            s.fill(0.0);
        }
        for k in &mut self.st.kv_k {
            k.clear();
        }
        for v in &mut self.st.kv_v {
            v.clear();
        }
        for v in self.st.idx_k.iter_mut().chain(self.st.idx_p.iter_mut()) {
            v.clear();
        }
        self.st.toks.clear();
        self.st.rope_pos.clear();
        self.st.ple_hist.clear();
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.step(token, pos, out.logits)
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.rope_delta = delta;
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        _deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        _page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        if embd.len() != self.n_embd {
            return Err(EngineError::Unsupported("image embedding width does not match the model".into()));
        }
        let tok = self.image_token();
        self.step_emb(embd.to_vec(), tok, pos, rope, out.logits)
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

/// Gated DeltaNet decode step — delegates to `ops::deltanet_step` (head-parallel & AVX2/FMA).
#[allow(clippy::too_many_arguments)]
fn delta_net_step(
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_k_heads: usize,
    n_v_heads: usize,
    dim: usize,
    eps: f32,
) {
    ops::deltanet_step(qkv, alpha, beta, dt_bias, ssm_a, state, out, n_k_heads, n_v_heads, dim, eps);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts that do not match the data, among them those whose size in bytes wraps around to a small or the right one.
    #[test]
    fn a_linear_state_with_wrong_counts_is_refused() {
        let (toks, hist, device) = ([7u32, 8, 9, 10, 11], [0.5f32; 6], [3u8; 40]);
        let mut good = (toks.len() as u64).to_le_bytes().to_vec();
        good.extend_from_slice(bytemuck::cast_slice(&toks));
        good.extend((hist.len() as u64).to_le_bytes());
        good.extend_from_slice(bytemuck::cast_slice(&hist));
        good.extend(device);
        let split = |b: &[u8]| split_linear_state(b, hist.len(), device.len()).map(|(t, h, d)| (t, h, d.to_vec()));
        assert_eq!(split(&good), Some((toks.to_vec(), hist.to_vec(), device.to_vec())));
        for (at, n) in [(0, toks.len() as u64), (8 + toks.len() * 4, hist.len() as u64)] {
            let wraps = [(1 << 62) - 4, (1 << 62) - 2, 1 << 62, (1 << 62) + n, (3 << 62) + n];
            for wrong in [0, 1, n - 1, n + 1, good.len() as u64 + 1, u32::MAX as u64, u64::MAX]
                .into_iter()
                .chain(wraps)
            {
                let mut bad = good.clone();
                bad[at..at + 8].copy_from_slice(&wrong.to_le_bytes());
                assert_eq!(split(&bad), None, "{wrong} for {n}");
            }
        }
        for n in 0..good.len() {
            assert_eq!(split(&good[..n]), None, "cut at {n}");
        }
        assert_eq!(split(&[&good[..], &[0]].concat()), None);
        // Whole, but with a PLE history for buffers of another size.
        assert!(split_linear_state(&good, hist.len() - 1, device.len()).is_none());
        assert!(split_linear_state(&good, hist.len() + 1, device.len()).is_none());
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }

    #[test]
    fn parallel_delta_net_matches_reference_step() {
        let (kh, vh, dim) = (4usize, 8usize, 16usize);
        let mut seed = 7u64;
        let mut rnd = |n: usize| (0..n).map(|_| lcg(&mut seed)).collect::<Vec<f32>>();
        let qkv = rnd(2 * kh * dim + vh * dim);
        let (alpha, beta, dt) = (rnd(vh), rnd(vh), rnd(vh));
        let a: Vec<f32> = rnd(vh).iter().map(|v| -v.abs() - 0.1).collect();
        let mut s1 = rnd(vh * dim * dim);
        let mut s2 = s1.clone();
        let (mut o1, mut o2) = (vec![0f32; vh * dim], vec![0f32; vh * dim]);
        ops::deltanet_step(&qkv, &alpha, &beta, &dt, &a, &mut s1, &mut o1, kh, vh, dim, 1e-6);
        delta_net_step(&qkv, &alpha, &beta, &dt, &a, &mut s2, &mut o2, kh, vh, dim, 1e-6);
        assert_eq!(o1, o2);
        assert_eq!(s1, s2);
    }

    /// Multimodal RoPE with equal (t, h, w) components is plain split-half RoPE, so text positions are unaffected by the
    /// image-capable path, while a differing triple changes only the pairs that take the h / w component.
    #[test]
    fn imrope_with_equal_positions_is_plain_rope() {
        let (heads, hd, n_rot, base) = (3usize, 32usize, 16usize, 1.0e7f32);
        let sections = [3usize, 3, 2, 0];
        let mut seed = 5u64;
        let v0: Vec<f32> = (0..heads * hd).map(|_| lcg(&mut seed)).collect();
        for pos in [0i32, 1, 37, 4095] {
            let (mut a, mut b) = (v0.clone(), v0.clone());
            ops::rope(&mut a, heads, hd, n_rot, pos as usize, base, 1);
            ops::rope_imrope(&mut b, heads, hd, n_rot, [pos, pos, pos, 0], sections, base);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-5, "pos {pos}: {x} vs {y}");
            }
        }
        let (mut a, mut b) = (v0.clone(), v0.clone());
        ops::rope(&mut a, heads, hd, n_rot, 10, base, 1);
        ops::rope_imrope(&mut b, heads, hd, n_rot, [10, 14, 22, 0], sections, base);
        assert!(
            a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3),
            "a non-uniform triple must rotate differently"
        );
    }

    #[test]
    fn going_back_keeps_the_positions_of_an_image() {
        // Two text tokens, a 2 x 2 picture, then text two positions behind its slot.
        let mut rope = vec![[0; 3], [1; 3], [2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3], [4; 3], [5; 3]];
        let full = rope.clone();
        super::keep_positions(&mut rope, 7);
        assert_eq!(rope, full[..7]);
        super::keep_positions(&mut rope, 2);
        super::keep_positions(&mut rope, 4);
        assert_eq!(rope, [[0; 3], [1; 3], [2; 3], [3; 3]]);
    }

    #[test]
    fn serial_gemv_matches_gemv() {
        use ocak_gguf::quant::GgmlType;
        let (k, m) = (64usize, 5usize);
        let mut seed = 3u64;
        let wf: Vec<f32> = (0..k * m).map(|_| lcg(&mut seed)).collect();
        let bytes: Vec<u8> = wf.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
        let (mut y1, mut y2) = (vec![0f32; m], vec![0f32; m]);
        gemv::gemv(GgmlType::F32, &bytes, &x, &mut y1, k, m);
        gemv_serial(GgmlType::F32, &bytes, &x, &mut y2, k, m);
        assert_eq!(y1, y2);
    }
}
