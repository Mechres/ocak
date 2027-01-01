use crate::arch::{arch_spec, supported_arch_list, ArchSpec, AttnGateStyle, LayerLayout, MoeStyle};
use crate::canvas::{scalar, CanvasConfig};
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use std::collections::{HashMap, HashSet};

/// Whether `ocak` can run a model of this architecture from a split `backbone.gguf` + `.ocak-exp` sidecar.
pub(crate) fn runs_split_arch(arch: &str) -> bool {
    matches!(arch, "nemochonk" | "gpt-oss")
}

/// PrismML online blockwise Walsh-Hadamard rotation metadata (`prism.hadamard.*`).
#[derive(Debug, Clone)]
pub struct PrismHadamardConfig {
    pub block_size: usize,
    /// Input width -> explicit `+1.0 / -1.0` sign vector (empty when `sign_mode == "identity"`).
    pub signs: HashMap<usize, Vec<f32>>,
    /// Weight tensor names whose inputs must be forward-rotated: `H * (signs * x)`.
    pub weight_names: HashSet<String>,
    /// Embedding tensor names whose looked-up rows must be inverse-rotated: `signs * (H * z)`.
    pub inverse_weight_names: HashSet<String>,
    /// When true, `*.ssm_out.weight` expects value heads permuted tiled `[rep, nk, hd]` -> grouped `[nk, rep, hd]`.
    pub gdn_v_grouped: bool,
}

/// The sign vectors of `prism.hadamard.sign_values`, one after the other, by width.
fn split_signs(widths: &[i64], values: &[i64]) -> Result<HashMap<usize, Vec<f32>>, EngineError> {
    let mut rest = values;
    let mut signs = HashMap::new();
    for &w in widths {
        let (head, tail) = usize::try_from(w)
            .ok()
            .and_then(|w| rest.split_at_checked(w))
            .ok_or_else(|| EngineError::Unsupported("prism.hadamard.sign_values truncated".into()))?;
        signs.insert(head.len(), head.iter().map(|&v| if v < 0 { -1.0 } else { 1.0 }).collect());
        rest = tail;
    }
    Ok(signs)
}

impl PrismHadamardConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Option<Self>, EngineError> {
        let Some(ver) = g.get_u64("prism.hadamard.version") else {
            return Ok(None);
        };
        if ver != 1 && ver != 2 {
            return Err(EngineError::Unsupported(format!("prism.hadamard.version={ver}")));
        }
        let block_size = g.get_u64("prism.hadamard.block_size").unwrap_or(0) as usize;
        if block_size == 0 || !block_size.is_power_of_two() || block_size > 1024 {
            return Err(EngineError::Unsupported(format!("prism.hadamard.block_size={block_size}")));
        }
        let transform = g.get_str("prism.hadamard.transform").unwrap_or("");
        if transform != "normalized-sylvester-walsh-hadamard" {
            return Err(EngineError::Unsupported(format!("prism.hadamard.transform={transform}")));
        }
        let axis = g.get_str("prism.hadamard.axis").unwrap_or("");
        if axis != "input-last-dimension" {
            return Err(EngineError::Unsupported(format!("prism.hadamard.axis={axis}")));
        }
        let sign_mode = g.get_str("prism.hadamard.sign_mode").unwrap_or("identity");
        let mut signs = HashMap::new();
        if sign_mode == "explicit" {
            let widths = g
                .ints("prism.hadamard.sign_widths")
                .ok_or_else(|| EngineError::Unsupported("missing prism.hadamard.sign_widths".into()))?;
            let values = g
                .ints("prism.hadamard.sign_values")
                .ok_or_else(|| EngineError::Unsupported("missing prism.hadamard.sign_values".into()))?;
            signs = split_signs(widths, values)?;
        } else if sign_mode != "identity" {
            return Err(EngineError::Unsupported(format!("prism.hadamard.sign_mode={sign_mode}")));
        }
        let weight_names: HashSet<String> = g
            .strings("prism.hadamard.weight_names")
            .map(|v| v.iter().cloned().collect())
            .unwrap_or_default();
        let inverse_weight_names: HashSet<String> = g
            .strings("prism.hadamard.inverse_weight_names")
            .map(|v| v.iter().cloned().collect())
            .unwrap_or_default();
        let gdn_v_grouped = g.get_bool("prism.hadamard.gdn_v_grouped").unwrap_or(false);
        Ok(Some(Self {
            block_size,
            signs,
            weight_names,
            inverse_weight_names,
            gdn_v_grouped,
        }))
    }

    pub fn needs_forward(&self, tensor_name: &str) -> bool {
        self.weight_names.contains(tensor_name)
    }

    pub fn needs_inverse(&self, tensor_name: &str) -> bool {
        self.inverse_weight_names.contains(tensor_name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LayerKind {
    FullAttn {
        n_head_kv: usize,
        /// Per-layer attention geometry (Gemma 4 mixes 256- and 512-wide heads); equal to the model-wide values elsewhere.
        head_dim: usize,
        n_head: usize,
        n_rot: usize,
        /// False for layers that read the KV cache of an earlier layer (`kv_layer_idx` then names the source).
        writes_kv: bool,
        gated_q: bool,
        qk_norm: bool,
        /// Index among attention layers (for compact KV buffer allocation).
        kv_layer_idx: usize,
        sliding_window: usize,
        rope_base: f32,
        use_rope_factors: bool,
        head_gate: bool,
        /// Elementwise output gate (`blk.{i}.attn_gate.weight` of shape `[n_embd, n_head * head_dim]`, MiniCPM5 MoE).
        attn_gate: bool,
    },
    ShortConv {
        l_cache: usize,
    },
    DeltaNet {
        n_k_heads: usize,
        n_v_heads: usize,
        state_dim: usize,
        k_conv: usize,
    },
}

/// Mixture-of-experts FFN of the generic executors (Qwen3-MoE, Gemma 4 MoE, MiniCPM5 MoE).
#[derive(Debug, Clone, Copy)]
pub struct MoeConfig {
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    /// Multiplier on the (renormalized) routing weights; 1.0 for Qwen3-MoE.
    pub scale: f32,
    /// Gemma 4: a dense gated-GELU MLP runs next to the experts (its own norms), gate and up come as one fused
    /// `ffn_gate_up_exps` tensor, the router sees a scaled norm of the residual and the expert outputs carry a
    /// per-expert scale. False for Qwen3-MoE, where `ffn_gate` / `ffn_up` / `ffn_down` of a layer are the experts.
    pub gemma4: bool,
    /// Sigmoid router with optional `exp_probs_b.bias` (MiniCPM5 MoE) instead of softmax (Qwen3-MoE / Gemma 4).
    pub sigmoid: bool,
    /// Renormalize the selected experts' routing weights to sum 1 before multiplying by `scale`.
    pub norm_weights: bool,
    /// Number of leading dense FFN layers (`blk.0..leading_dense`) before routed-expert layers begin.
    pub leading_dense: usize,
    /// Width of the shared expert FFN (`ffn_{gate,up,down}_shexp.weight`); 0 when absent.
    pub n_ff_shexp: usize,
    /// Sigmoid router: the selection bias is added to the raw logit (`bienenelfe1`), not to the probability.
    pub bias_on_logit: bool,
}

impl MoeConfig {
    /// Activation width the FFN scratch buffers must hold per token.
    pub fn scratch_ff(&self, n_ff: usize) -> usize {
        n_ff.max(self.n_ff_shexp)
            .max(self.n_used * self.n_ff_exp * if self.gemma4 { 2 } else { 1 })
    }
}

/// IBM Granite's four constants, turned into what the executors have anyway. A residual scale `r` in
/// `x += r * f(norm(x))` goes away with `x / r` in place of `x`: the norms do not see the difference when their epsilon is
/// divided by `r * r`.
pub(crate) struct GraniteScales {
    pub embd: f32,
    pub eps: f32,
    pub logit: f32,
    /// On queries and keys both, against the usual `1 / sqrt(head_dim)`. The rotation carries it.
    pub query_key: f32,
}

impl GraniteScales {
    pub fn read(g: &GgufFile, eps: f32, head_dim: usize) -> Result<Self, EngineError> {
        let get = |k: &str| {
            let v = g.arch_f64(k).filter(|v| *v != 0.0).unwrap_or(1.0) as f32;
            if v > 0.0 && v.is_finite() {
                Ok(v)
            } else {
                Err(EngineError::Unsupported(format!("`{k}` is {v}")))
            }
        };
        let residual = get("residual_scale")?;
        let usual = 1.0 / (head_dim.max(1) as f32).sqrt();
        let attention = g
            .arch_f64("attention.scale")
            .map(|v| v as f32)
            .filter(|v| *v > 0.0)
            .unwrap_or(usual);
        Ok(Self {
            embd: get("embedding_scale")? / residual,
            eps: eps / (residual * residual),
            logit: 1.0 / get("logit_scale")?,
            query_key: (attention / usual).sqrt(),
        })
    }
}

/// Which attention layers of a decision model see the tokens after a position too (`attention.causal` false). Such a
/// prompt has to run as one batch, and the model cannot write text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BothWays {
    #[default]
    No,
    All,
    /// Not those with a sliding window.
    FullLayers,
}

/// How a model with masked-diffusion training drafts (`ModelConfig::mask_drafts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskDrafts {
    pub mask_token: u32,
    /// Tokens of a block it was trained on, the known first one included.
    pub block: usize,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layer: usize,
    /// Number of distinct physical layer blocks in the GGUF (equals `n_layer` except for looped transformers like `nanbeige`).
    pub n_layer_phys: usize,
    /// The `blk.N` whose tensors each layer uses: its own except for the later visits of looped layers.
    pub layer_src: Vec<usize>,
    /// SenseNova Loop's two residual streams.
    pub mhc: Option<TwoStreams>,
    /// Nanbeige looped transformer: skip the inter-loop `output_norm` between loop passes when true.
    pub skip_loop_final_norm: bool,
    pub n_kv_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    /// 0 = adjacent pairs (llama), 1 = split halves (neox, qwen2, lfm2, qwen35)
    pub rope_mode: u32,
    pub qkv_bias: bool,
    pub tied_output: bool,
    pub output_norm_name: String,
    pub ffn_norm_suffix: String,
    pub layer_kinds: Vec<LayerKind>,
    pub is_hybrid: bool,
    pub has_post_norms: bool,
    pub hadamard: Option<PrismHadamardConfig>,
    /// Qwen3-VL: number of decoder layers whose output receives a DeepStack image feature (0 otherwise).
    pub n_deepstack: usize,
    /// Qwen3-VL interleaved M-RoPE section sizes (`rope.dimension_sections`); `None` for plain RoPE models.
    pub rope_sections: Option<[usize; 4]>,
    /// Routed-experts FFN in every layer (`n_ff` is then `n_used * n_ff_exp`, the per-token activation width).
    pub moe: Option<MoeConfig>,
    /// Width of the per-layer input embeddings (Gemma 4 E-models), 0 when absent.
    pub per_layer_dim: usize,
    /// `tanh(x / c) * c` on the logits (Gemma); 0 = off.
    pub logit_softcap: f32,
    /// Attention score scale when it is not `1/sqrt(head_dim)` (Gemma 4: 1.0). Executors fold the ratio into the
    /// query-norm weights at load, so the attention kernels keep their fixed `1/sqrt(head_dim)`.
    pub attn_scale: Option<f32>,
    /// Gemma 2 attention-logit soft-cap (`cap * tanh(score / cap)`); 0 disables it.
    pub attn_softcap: f32,
    /// False for OLMo 2, whose attention and FFN read the un-normalised residual stream.
    pub pre_norms: bool,
    /// cos/sin magnitude scale of RoPE (Phi-3 LongRoPE attention factor or YaRN mscale); 1.0 elsewhere.
    pub rope_mscale: f32,
    /// Per-frequency divisors synthesized for YaRN RoPE scaling (`rope.scaling.type == "yarn"`).
    pub rope_yarn_factors: Option<Vec<f32>>,
    /// Queries grow with the position, Ministral 3: times `1 + scale * ln(1 + floor(pos / period))` as `(scale, period)`.
    pub attn_temp: Option<(f32, usize)>,
    /// Set for a causal model that can also fill in a block of mask tokens (Nemotron-Labs-Diffusion): it drafts for itself.
    pub mask_drafts: Option<MaskDrafts>,
    /// How a prompt is read that is only read (`NativeEngine::prompt_logits`).
    pub both_ways: BothWays,
    /// Set for a model that writes a block of tokens at once (DiffusionGemma).
    pub canvas: Option<CanvasConfig>,
    /// Per-layer output multiplier (`layer_output_scale`, Gemma 4); empty when absent.
    pub layer_out_scale: Vec<f32>,
    /// Gated GELU (tanh) instead of SwiGLU in the FFN (Gemma).
    pub act_gelu: bool,
    /// With `act_gelu`: the exact (erf) GELU instead of the tanh form (Spark X2.5).
    pub gelu_erf: bool,
    /// Input embeddings are multiplied by this (Gemma: sqrt(n_embd)); 1.0 elsewhere. Not applied to the tied head.
    pub embd_scale: f32,
    /// Unweighted RMS norm (eps `eps`) on the input embeddings, after `embd_scale` (Muse Glimmer).
    pub embd_norm: bool,
    /// Epsilon of the post-attention / post-FFN norms (`eps` unless the architecture says otherwise).
    pub post_eps: f32,
    /// Multiplier on the logits before the soft-cap (Muse Glimmer `logit_scale`); executors fold it into the final
    /// norm weight. 1.0 elsewhere.
    pub logit_scale: f32,
    /// Linear RoPE scaling divisor of the global-attention layers (Gemma 3 4B and up: 8); 1.0 when absent.
    /// Applied through a synthesized `rope_freqs` factor vector.
    pub rope_linear_factor: f32,
}

/// Architectures (GGUF `general.architecture`) the native engine runs; everything else goes to the bridge.
pub fn is_native_arch(arch: &str) -> bool {
    arch_spec(arch).is_some()
}

/// SenseNova Loop: in the layers `start..end` (`blk` numbers) the residual stream is two streams `a`, `b`. Before the
/// attention and before the FFN a router reads both and gives the block's input `a * i0 + b * i1`; afterwards
/// `[a, b] = mix * [a, b] + [p0, p1] * out`, where the 2x2 `mix` is made doubly stochastic by `iterations` Sinkhorn
/// steps. Both streams start as copies of the single one and end as their mean.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoStreams {
    pub start: usize,
    pub end: usize,
    pub iterations: u32,
    pub pre_scale: f32,
    pub fixed_identity: bool,
}

impl TwoStreams {
    /// The tensor block of every layer, and the stream settings.
    fn from_gguf(g: &GgufFile, arch: &str, n_layer: usize) -> Result<(Vec<usize>, Self), EngineError> {
        let req = |s: &str| {
            g.arch_u64(s)
                .map(|v| v as usize)
                .ok_or_else(|| EngineError::Unsupported(format!("missing {arch}.{s}")))
        };
        let (l0, l1, count) = (req("loop.start")?, req("loop.end")?, req("loop.count")?);
        let (start, end) = (req("hyper_connection.start")?, req("hyper_connection.end")?);
        let iterations = req("hyper_connection.sinkhorn_iterations")?;
        let pre_scale = g.arch_f64("hyper_connection.pre_scale").unwrap_or(1.0) as f32;
        let extra = l1.checked_sub(l0).and_then(|w| w.checked_mul(count.checked_sub(1)?));
        let ok = l0 < l1
            && l1 <= n_layer
            && extra.is_some_and(|e| e <= n_layer - l1)
            && l0 <= start
            && 0 < start
            && start < end
            && end <= l1
            && req("hyper_connection.count")? == 2
            && (1..=20).contains(&iterations)
            && pre_scale.is_finite()
            && pre_scale > 0.0;
        if !ok {
            return Err(EngineError::Unsupported(format!("{arch} loop or hyper-connection layout")));
        }
        let src: Vec<usize> = (0..n_layer)
            .map(|i| {
                if (l0..l0 + (l1 - l0) * count).contains(&i) {
                    l0 + (i - l0) % (l1 - l0)
                } else {
                    i
                }
            })
            .collect();
        // The mean of the streams is taken where another layer follows.
        if src.last().is_none_or(|l| (start..end).contains(l)) {
            return Err(EngineError::Unsupported(format!("{arch}: two streams in the last layer")));
        }
        let streams = Self {
            start,
            end,
            iterations: iterations as u32,
            pre_scale,
            fixed_identity: g.get_bool(&format!("{arch}.hyper_connection.fixed_identity")).unwrap_or(false),
        };
        Ok((src, streams))
    }
}

fn attn_temp(g: &GgufFile, arch: &str) -> Option<(f32, usize)> {
    let scale = match arch {
        "mistral3" => g.arch_f64("attention.temperature_scale")? as f32,
        "dream" => 0.1, // left out by the converter
        _ => return None,
    };
    let period = g.arch_u64("rope.scaling.original_context_length")? as usize;
    (scale != 0.0 && period > 0).then_some((scale, period))
}

/// Only models whose outputs name the token at their own position while masked (`shift_logits` = false).
fn mask_drafts(g: &GgufFile) -> Option<MaskDrafts> {
    let mask_token = g.get_u64("tokenizer.ggml.mask_token_id")? as u32;
    let (block, shifted) = if g.architecture() == Some("dream") {
        (32, g.get_bool("diffusion.shift_logits").unwrap_or(true))
    } else {
        let shifted = g.get_bool("nemotron_labs.diffusion.shift_logits").unwrap_or(false);
        (g.get_u64("nemotron_labs.diffusion.block_length")? as usize, shifted)
    };
    let known = g.tensor("token_embd.weight").is_some_and(|t| (mask_token as usize) < t.n_rows());
    (!shifted && known && (2..=256).contains(&block)).then_some(MaskDrafts { mask_token, block })
}

impl ModelConfig {
    /// What the query of the token at `pos` is multiplied by (`attn_temp`), 1 for almost every model and position.
    pub fn query_scale(&self, pos: usize) -> f32 {
        match self.attn_temp {
            Some((scale, period)) => 1.0 + scale * ((1 + pos / period) as f32).ln(),
            None => 1.0,
        }
    }

    /// Static architecture specification from `arch::ARCH_SPECS`.
    #[inline]
    pub fn spec(&self) -> &'static ArchSpec {
        arch_spec(&self.arch).expect("ModelConfig constructed for known native arch")
    }
    /// Whether layer `il` works on two residual streams, and whether they start there (see `TwoStreams`).
    pub fn two_streams(&self, il: usize) -> Option<(&TwoStreams, bool)> {
        let (m, src) = (self.mhc.as_ref()?, *self.layer_src.get(il)?);
        (m.start..m.end).contains(&src).then_some((m, src == m.start))
    }
    /// Whether an inter-loop RMSNorm with `output_norm` runs after logical layer `il` (`nanbeige`).
    #[inline]
    pub fn loop_norm_after(&self, il: usize) -> bool {
        self.n_layer_phys < self.n_layer
            && !self.skip_loop_final_norm
            && (il + 1).is_multiple_of(self.n_layer_phys)
            && il + 1 < self.n_layer
    }
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Image tokens of this decoder take plain RoPE positions (one per token) instead of Qwen-VL's
    /// multimodal (t, h, w) ids: the Gemma families.
    pub fn image_linear_positions(&self) -> bool {
        self.spec().image_linear_positions
    }

    /// The tokens of one image attend to each other in both directions (llama.cpp `mtmd_decode_use_non_causal`):
    /// Gemma 3, and Gemma 4 except E2B / E4B (widths 1536 / 2560), which keep causal attention.
    pub fn image_bidirectional(&self) -> bool {
        self.arch == "gemma3" || (self.arch == "gemma4" && !matches!(self.n_embd, 1536 | 2560))
    }

    /// First layer from which on every layer only reads the KV cache of earlier ones (Gemma 4 E2B / E4B), `n_layer` when
    /// there is none. While a prompt is read, these layers matter only for its last token.
    pub fn first_kv_reader(&self) -> usize {
        let reads = |l: &LayerKind| matches!(l, LayerKind::FullAttn { writes_kv: false, .. });
        self.n_layer - self.layer_kinds.iter().rev().take_while(|l| reads(l)).count()
    }

    /// The layer that writes each KV cache, indexed by `kv_layer_idx`.
    pub fn kv_writers(&self) -> Vec<usize> {
        let mut at = vec![0; self.n_kv_layers];
        for (i, k) in self.layer_kinds.iter().enumerate() {
            if let LayerKind::FullAttn {
                writes_kv: true,
                kv_layer_idx,
                ..
            } = k
            {
                if let Some(l) = at.get_mut(*kv_layer_idx) {
                    *l = i;
                }
            }
        }
        at
    }

    /// `(n_head_kv, head_dim)` of every KV-writing attention layer, indexed by `kv_layer_idx`. Gemma 4 mixes
    /// 8 x 256 sliding-window layers with 1 x 512 global ones; every other model has one geometry throughout.
    pub fn kv_layer_dims(&self) -> Vec<(usize, usize)> {
        let mut dims = vec![(self.n_head_kv, self.head_dim); self.n_kv_layers];
        for k in &self.layer_kinds {
            if let LayerKind::FullAttn {
                writes_kv: true,
                kv_layer_idx,
                n_head_kv,
                head_dim,
                ..
            } = k
            {
                if let Some(d) = dims.get_mut(*kv_layer_idx) {
                    *d = (*n_head_kv, *head_dim);
                }
            }
        }
        dims
    }

    /// RoPE factor table for executors: per-frequency divisors (`rope_freqs.weight`, YaRN synthesized
    /// factors, or a constant linear factor) followed by one extra element, the cos/sin magnitude scale.
    /// `None` when the model has none of these.
    pub fn rope_factor_table(&self, g: &GgufFile) -> Option<Vec<f32>> {
        let mut v = match (g.tensor("rope_freqs.weight"), &self.rope_yarn_factors) {
            (Some(t), Some(yf)) => {
                let mut base = g.try_tensor_to_f32(t).ok()?;
                for (a, &b) in base.iter_mut().zip(yf) {
                    *a *= b;
                }
                base
            }
            (Some(t), None) => g.try_tensor_to_f32(t).ok()?,
            (None, Some(yf)) => yf.clone(),
            (None, None) if self.rope_linear_factor != 1.0 => vec![self.rope_linear_factor; (self.n_rot / 2).max(1)],
            (None, None) if self.rope_mscale != 1.0 => vec![1.0; (self.n_rot / 2).max(1)],
            (None, None) => return None,
        };
        v.push(self.rope_mscale);
        Some(v)
    }

    pub fn supports_native_gguf(g: &GgufFile) -> bool {
        Self::from_gguf(g).is_ok()
    }

    /// Refuses sizes that no tensor of the file can back: they become buffer sizes, and an allocation of terabytes
    /// aborts the process. Deliberately loose (anything up to 2^20 passes), so that unusual but working models are never
    /// turned away; tensors that do not match the metadata are caught where they are used. A RoPE width above the head
    /// width is cut to it instead.
    fn check_sizes(&mut self, g: &GgufFile) -> Result<(), EngineError> {
        let widest = g.tensors.iter().flat_map(|t| t.ne).max().unwrap_or(0) as usize;
        let cap = widest.max(1 << 20);
        let mut sizes = vec![
            ("embedding length", Some(self.n_embd)),
            ("feed-forward length", Some(self.n_ff)),
            ("head size", self.n_head.checked_mul(self.head_dim)),
            ("KV head size", self.n_head_kv.checked_mul(self.head_dim)),
            ("per-layer embedding length", Some(self.per_layer_dim)),
            ("deepstack layer count", Some(self.n_deepstack)),
        ];
        if let Some(m) = &self.moe {
            sizes.push(("expert feed-forward length", m.n_used.checked_mul(m.n_ff_exp)));
            sizes.push(("shared expert feed-forward length", Some(m.n_ff_shexp)));
        }
        for k in &self.layer_kinds {
            match *k {
                LayerKind::FullAttn {
                    n_head_kv,
                    head_dim,
                    n_head,
                    ..
                } => sizes.push(("head size", n_head.max(n_head_kv).checked_mul(head_dim))),
                LayerKind::ShortConv { l_cache } => sizes.push(("conv length", Some(l_cache))),
                LayerKind::DeltaNet {
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                } => {
                    sizes.push(("state size", n_k_heads.max(n_v_heads).checked_mul(state_dim)));
                    sizes.push(("conv length", Some(k_conv)));
                }
            }
        }
        for (what, n) in sizes {
            if n.is_none_or(|n| n > cap) {
                return Err(EngineError::Unsupported(format!(
                    "{}: {what} {} is larger than any tensor in the file",
                    self.arch,
                    n.map_or("overflow".into(), |n| n.to_string())
                )));
            }
        }
        if self.n_rot > self.head_dim {
            eprintln!(
                "ocak: rope.dimension_count {} is above the head width, using {}",
                self.n_rot, self.head_dim
            );
            self.n_rot = self.head_dim;
        }
        for k in &mut self.layer_kinds {
            if let LayerKind::FullAttn { head_dim, n_rot, .. } = k {
                *n_rot = (*n_rot).min(*head_dim);
            }
        }
        Ok(())
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let arch = g
            .architecture()
            .ok_or_else(|| EngineError::Unsupported("no architecture".into()))?
            .to_string();
        let Some(spec) = arch_spec(&arch) else {
            return Err(EngineError::Unsupported(format!(
                "architecture '{arch}' (native engine supports {})",
                supported_arch_list()
            )));
        };
        if arch == "dream" && mask_drafts(g).is_none() {
            return Err(EngineError::Unsupported(
                "Dream models generate by diffusion only; of the files labelled so, Nemotron-Labs-Diffusion works".into(),
            ));
        }
        let req = |s: &str| g.arch_u64(s).ok_or_else(|| EngineError::Unsupported(format!("missing {arch}.{s}")));
        let canvas = (arch == "diffusion-gemma")
            .then(|| CanvasConfig::from_gguf(g, req("block_count")? as usize))
            .transpose()?;
        let block_count = req("block_count")? as usize;
        if block_count > g.tensors.len() {
            return Err(EngineError::Unsupported(format!(
                "{arch}.block_count is {block_count}, but the file has {} tensors",
                g.tensors.len()
            )));
        }
        let nextn = g.arch_u64("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer_phys = block_count.saturating_sub(nextn);
        if n_layer_phys == 0 {
            return Err(EngineError::Unsupported(format!(
                "{arch}: no layers to run (block_count {block_count}, nextn_predict_layers {nextn})"
            )));
        }
        let num_loops = if spec.looped {
            g.arch_u64("num_loops").unwrap_or(1).max(1) as usize
        } else {
            1
        };
        let n_layer = n_layer_phys.saturating_mul(num_loops);
        if n_layer > 1 << 16 {
            return Err(EngineError::Unsupported(format!("{arch}.num_loops {num_loops}")));
        }
        let (layer_src, mhc) = if arch == "sensenova_loop" {
            let (src, mhc) = TwoStreams::from_gguf(g, &arch, n_layer)?;
            (src, Some(mhc))
        } else {
            ((0..n_layer).map(|i| i % n_layer_phys.max(1)).collect(), None)
        };
        let skip_loop_final_norm = spec.looped && g.get_bool(&format!("{arch}.skip_loop_final_norm")).unwrap_or(false);
        let n_head = g
            .arch_u64("attention.head_count")
            .or_else(|| {
                g.ints(&format!("{arch}.attention.head_count"))
                    .and_then(|a| a.first().map(|&v| v as u64))
            })
            .ok_or_else(|| EngineError::Unsupported(format!("missing {arch}.attention.head_count")))? as usize;
        let n_embd = req("embedding_length")? as usize;
        if n_head == 0 || n_embd == 0 {
            return Err(EngineError::Unsupported("zero head count or embedding length".into()));
        }
        let head_dim = g.arch_u64("attention.key_length").map(|v| v as usize).unwrap_or(n_embd / n_head);
        let embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("no token_embd.weight".into()))?;

        // Per-layer head_count_kv (scalar or int array for lfm2)
        let kv_arr = g.ints(&format!("{arch}.attention.head_count_kv"));
        // Granite 4 writes the same count for every layer as an array.
        let kv_same = kv_arr.filter(|a| a.iter().all(|v| *v > 0 && *v == a[0])).and_then(|a| a.first());
        let kv_scalar = g.arch_u64("attention.head_count_kv").or(kv_same.map(|&v| v as u64));
        let kv_scalar = kv_scalar.map(|v| v as usize).unwrap_or(n_head);

        let mut layer_kinds = Vec::with_capacity(n_layer);
        let mut n_kv_layers = 0usize;
        let mut n_head_kv_max = 0usize;
        let mut is_hybrid = false;

        let rope_base_main = g.arch_f64("rope.freq_base").unwrap_or(10000.0) as f32;
        let rope_base_swa = g.arch_f64("rope.freq_base_swa").map(|v| v as f32).unwrap_or(rope_base_main);
        let swa_win = g.arch_u64("attention.sliding_window").unwrap_or(0) as usize;
        let swa_pat = g.ints(&format!("{arch}.attention.sliding_window_pattern"));
        let has_post_norms = spec.may_have_post_norms && g.tensor("blk.0.post_attention_norm.weight").is_some();
        let rope_scaling_type = g.arch_str("rope.scaling.type");
        let rope_linear_factor = if arch == "gemma3" && rope_scaling_type == Some("linear") {
            g.arch_f64("rope.scaling.factor")
                .map(|f| f as f32)
                .filter(|f| *f > 0.0)
                .unwrap_or(1.0)
        } else {
            1.0
        };
        let (rope_yarn_factors, rope_yarn_mscale) = if rope_scaling_type == Some("yarn") && !spec.allows_custom_rope_scaling {
            let factor = g.arch_f64("rope.scaling.factor").map(|v| v as f32).unwrap_or(1.0);
            if (factor - 1.0).abs() > 1e-6 && factor > 0.0 {
                let n_rot_y = g
                    .arch_u64("rope.dimension_count")
                    .map(|v| v as usize)
                    .unwrap_or(head_dim)
                    .min(head_dim)
                    .min(1 << 20);
                let n_ctx_orig = g
                    .arch_u64("rope.scaling.original_context_length")
                    .or_else(|| g.arch_u64("context_length"))
                    .unwrap_or(4096) as f32;
                let beta_fast = g.arch_f64("rope.scaling.yarn_beta_fast").unwrap_or(32.0) as f32;
                let beta_slow = g.arch_f64("rope.scaling.yarn_beta_slow").unwrap_or(1.0) as f32;
                let log_mul = g
                    .arch_f64("rope.scaling.yarn_log_multiplier")
                    .unwrap_or(if arch == "dream" { 1.0 } else { 0.0 }) as f32;
                let attn_factor = g
                    .arch_f64("rope.scaling.attn_factor")
                    .map(|v| v as f32)
                    .filter(|&v| v > 0.0)
                    .unwrap_or(1.0);
                let get_mscale = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
                let yarn_mscale = attn_factor
                    * if log_mul != 0.0 {
                        get_mscale(factor, 1.0) / get_mscale(factor, log_mul)
                    } else {
                        get_mscale(factor, 1.0)
                    };
                let corr_dim =
                    |rot: f32| (n_rot_y as f32) * (n_ctx_orig / (rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * rope_base_main.ln());
                // gpt-oss was trained with the unrounded range (`truncate: false`), which GGUF files don't record.
                let (low, high) = match arch.as_str() {
                    "gpt-oss" => (corr_dim(beta_fast), corr_dim(beta_slow)),
                    _ => (corr_dim(beta_fast).floor(), corr_dim(beta_slow).ceil()),
                };
                let (low, high) = (low.max(0.0), high.min((n_rot_y.saturating_sub(1)) as f32));
                let inv_range = 1.0 / (high - low).max(0.001);
                let freq_scale = 1.0 / factor;
                let factors: Vec<f32> = (0..(n_rot_y / 2).max(1))
                    .map(|i| {
                        let y = (i as f32 - low) * inv_range;
                        let ramp = 1.0 - y.clamp(0.0, 1.0);
                        let eff_scale = freq_scale * (1.0 - ramp) + ramp;
                        1.0 / eff_scale
                    })
                    .collect();
                (Some(factors), Some(yarn_mscale))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let has_rope_factors = g.tensor("rope_freqs.weight").is_some() || rope_yarn_factors.is_some();
        match spec.layout {
            LayerLayout::ShortConvHybrid => {
                let l_cache = g.arch_u64("shortconv.l_cache").unwrap_or(3) as usize;
                for i in 0..n_layer {
                    let hkv = kv_arr.and_then(|a| a.get(i)).map(|&v| v as usize).unwrap_or(0);
                    if hkv == 0 {
                        is_hybrid = true;
                        layer_kinds.push(LayerKind::ShortConv { l_cache });
                    } else {
                        n_head_kv_max = n_head_kv_max.max(hkv);
                        let is_swa = swa_pat.and_then(|a| a.get(i)).map(|&v| v != 0).unwrap_or(false);
                        layer_kinds.push(LayerKind::FullAttn {
                            n_head_kv: hkv,
                            head_dim,
                            n_head,
                            n_rot: g.arch_u64("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
                            writes_kv: true,
                            gated_q: false,
                            qk_norm: g.tensor(&format!("blk.{i}.attn_q_norm.weight")).is_some(),
                            kv_layer_idx: n_kv_layers,
                            sliding_window: if is_swa { swa_win } else { 0 },
                            rope_base: if is_swa { rope_base_swa } else { rope_base_main },
                            use_rope_factors: !is_swa && spec.use_rope_factors && has_rope_factors,
                            head_gate: spec.attn_gate == AttnGateStyle::HeadScalar
                                && g.tensor(&format!("blk.{i}.attn_gate.weight")).is_some(),
                            attn_gate: false,
                        });
                        n_kv_layers += 1;
                    }
                }
            }
            LayerLayout::DeltaNetHybrid => {
                let recurrent = g.ints(&format!("{arch}.attention.recurrent_layers"));
                let interval = g.arch_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
                let k_conv = g.arch_u64("ssm.conv_kernel").unwrap_or(4) as usize;
                let state_dim = g.arch_u64("ssm.state_size").unwrap_or(128) as usize;
                let n_k_heads = g.arch_u64("ssm.group_count").unwrap_or(16) as usize;
                let n_v_heads = g.arch_u64("ssm.time_step_rank").unwrap_or(32) as usize;
                for i in 0..n_layer {
                    let is_full = match recurrent.and_then(|r| r.get(i)) {
                        Some(&r) => r == 0,
                        None => (i + 1) % interval == 0,
                    };
                    if is_full {
                        n_head_kv_max = n_head_kv_max.max(kv_scalar);
                        layer_kinds.push(LayerKind::FullAttn {
                            n_head_kv: kv_scalar,
                            head_dim,
                            n_head,
                            n_rot: g.arch_u64("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
                            writes_kv: true,
                            gated_q: spec.attn_gate == AttnGateStyle::InterleavedQ,
                            qk_norm: true,
                            kv_layer_idx: n_kv_layers,
                            sliding_window: 0,
                            rope_base: rope_base_main,
                            use_rope_factors: rope_yarn_factors.is_some(),
                            head_gate: false,
                            attn_gate: false,
                        });
                        n_kv_layers += 1;
                    } else {
                        is_hybrid = true;
                        layer_kinds.push(LayerKind::DeltaNet {
                            n_k_heads,
                            n_v_heads,
                            state_dim,
                            k_conv,
                        });
                    }
                }
            }
            LayerLayout::Gemma4 => {
                // Local (sliding-window) and global layers differ in head width, rope and KV heads; the last
                // `shared_kv_layers` layers read the KV cache of the last earlier layer of the same kind.
                let pat = g
                    .ints(&format!("{arch}.attention.sliding_window_pattern"))
                    .ok_or_else(|| EngineError::Unsupported(format!("{arch} without sliding_window_pattern")))?;
                let hd_swa = req("attention.key_length_swa")? as usize;
                let n_rot_full = g.arch_u64("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim);
                let n_rot_swa = g.arch_u64("rope.dimension_count_swa").map(|v| v as usize).unwrap_or(hd_swa);
                let base_swa = g.arch_f64("rope.freq_base_swa").unwrap_or(10000.0) as f32;
                let n_shared = g.arch_u64("attention.shared_kv_layers").unwrap_or(0) as usize;
                let kv_from_start = n_layer.saturating_sub(n_shared);
                if pat.len() < n_layer || swa_win == 0 || kv_from_start < 2 || head_dim == 0 || hd_swa == 0 {
                    return Err(EngineError::Unsupported(format!("{arch} attention layout")));
                }
                let mut kv_idx_of = vec![0usize; n_layer];
                // Shared-KV layers read the last KV-writing layer of their own kind (sliding / global).
                let last_swa_src = (0..kv_from_start).rev().find(|&i| pat[i] != 0);
                let last_full_src = (0..kv_from_start).rev().find(|&i| pat[i] == 0);
                for i in 0..n_layer {
                    let is_swa = pat[i] != 0;
                    let hd = if is_swa { hd_swa } else { head_dim };
                    let writes_kv = i < kv_from_start;
                    let src = if writes_kv {
                        i
                    } else {
                        match if is_swa { last_swa_src } else { last_full_src } {
                            Some(src) => src,
                            None => return Err(EngineError::Unsupported("gemma4 shared-KV layout".into())),
                        }
                    };
                    if writes_kv {
                        kv_idx_of[i] = n_kv_layers;
                        n_kv_layers += 1;
                    } else {
                        kv_idx_of[i] = kv_idx_of[src];
                    }
                    // Head counts follow from the projection shapes (the metadata only gives model-wide values).
                    let rows = |name: &str| g.tensor(&format!("blk.{src}.{name}.weight")).map(|t| t.ne[1] as usize);
                    let wq_rows = g
                        .tensor(&format!("blk.{i}.attn_q.weight"))
                        .map(|t| t.ne[1] as usize)
                        .ok_or_else(|| EngineError::Unsupported(format!("missing blk.{i}.attn_q.weight")))?;
                    let n_head_l = wq_rows / hd;
                    let n_kv_l = rows("attn_k").map(|r| r / hd).unwrap_or(kv_scalar);
                    n_head_kv_max = n_head_kv_max.max(n_kv_l);
                    layer_kinds.push(LayerKind::FullAttn {
                        n_head_kv: n_kv_l,
                        head_dim: hd,
                        n_head: n_head_l,
                        n_rot: if is_swa { n_rot_swa } else { n_rot_full },
                        writes_kv,
                        gated_q: false,
                        qk_norm: true,
                        kv_layer_idx: kv_idx_of[i],
                        sliding_window: if is_swa { swa_win } else { 0 },
                        rope_base: if is_swa { base_swa } else { rope_base_main },
                        use_rope_factors: !is_swa && spec.use_rope_factors && has_rope_factors,
                        head_gate: false,
                        attn_gate: false,
                    });
                }
            }
            LayerLayout::PeriodicSwa => {
                // Gemma 3: 5 local (sliding-window, base 10k) layers then 1 global layer (base 1M, linear scaling).
                // Gemma 2: local and global layers alternate (local first) with the same base and no QK-norm.
                if arch == "gemma2" && n_layer == 46 {
                    return Err(EngineError::Unsupported(
                        "gemma2 27B (query_pre_attn_scalar needs a folded attention scale, not supported)".into(),
                    ));
                }
                let period = if arch == "gemma2" {
                    2
                } else if arch == "gpt-oss" {
                    g.arch_u64("attention.sliding_window_pattern").unwrap_or(2) as usize
                } else if arch == "mellum" {
                    g.arch_u64("attention.sliding_window_pattern").unwrap_or(4) as usize
                } else {
                    g.arch_u64("attention.sliding_window_pattern").unwrap_or(6) as usize
                };
                // A per-layer pattern array (`bienenelfe1`) wins over the period.
                let pat = swa_pat.filter(|a| a.len() >= n_layer);
                // Gemma GGUFs may omit the sliding layers' base (10k); elsewhere it defaults to the main base.
                let base_swa = if arch.starts_with("gemma") {
                    g.arch_f64("rope.freq_base_swa").unwrap_or(10000.0) as f32
                } else {
                    rope_base_swa
                };
                if swa_win == 0 || period == 0 {
                    return Err(EngineError::Unsupported(format!("{arch} without a sliding window")));
                }
                n_head_kv_max = kv_scalar;
                let n_rot_main = g.arch_u64("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim);
                let n_rot_swa = g.arch_u64("rope.dimension_count_swa").map(|v| v as usize).unwrap_or(n_rot_main);
                for i in 0..n_layer {
                    let is_swa = match pat {
                        Some(a) => a[i] != 0,
                        None => i % period < period - 1,
                    };
                    layer_kinds.push(LayerKind::FullAttn {
                        n_head_kv: kv_scalar,
                        head_dim,
                        n_head,
                        n_rot: if is_swa {
                            n_rot_swa
                        } else if spec.nope_global {
                            0
                        } else {
                            n_rot_main
                        },
                        writes_kv: true,
                        gated_q: false,
                        qk_norm: g.tensor(&format!("blk.{i}.attn_q_norm.weight")).is_some(),
                        kv_layer_idx: i,
                        sliding_window: if is_swa { swa_win } else { 0 },
                        rope_base: if is_swa { base_swa } else { rope_base_main },
                        // Gemma's linear scaling and Mellum's YaRN are for the global layers only; gpt-oss has YaRN in all.
                        use_rope_factors: (rope_yarn_factors.is_some() && !(is_swa && arch == "mellum"))
                            || (!is_swa && rope_linear_factor != 1.0),
                        head_gate: spec.attn_gate == AttnGateStyle::HeadScalar && g.tensor(&format!("blk.{i}.attn_gate.weight")).is_some(),
                        attn_gate: spec.attn_gate == AttnGateStyle::ElemProj && g.tensor(&format!("blk.{i}.attn_gate.weight")).is_some(),
                    });
                }
                n_kv_layers = n_layer;
            }
            LayerLayout::UniformAttn => {
                if spec.custom_exec {
                    is_hybrid = true;
                }
                n_head_kv_max = kv_scalar;
                for i in 0..n_layer {
                    let phys = i % n_layer_phys.max(1);
                    layer_kinds.push(LayerKind::FullAttn {
                        n_head_kv: kv_scalar,
                        head_dim,
                        n_head,
                        n_rot: if spec.nope_every > 0 && (phys + 1).is_multiple_of(spec.nope_every) {
                            0
                        } else {
                            g.arch_u64("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim)
                        },
                        writes_kv: true,
                        gated_q: false,
                        qk_norm: g.tensor(&format!("blk.{phys}.attn_q_norm.weight")).is_some(),
                        kv_layer_idx: i,
                        sliding_window: swa_win,
                        rope_base: rope_base_main,
                        use_rope_factors: (spec.use_rope_factors || rope_yarn_factors.is_some()) && has_rope_factors,
                        head_gate: false,
                        attn_gate: spec.attn_gate == AttnGateStyle::ElemProj && g.tensor(&format!("blk.{phys}.attn_gate.weight")).is_some(),
                    });
                }
                n_kv_layers = n_layer;
            }
        }

        let output_norm_name = if arch == "qwen4exp" {
            // No output norm: the final hyper-connection mixer (`output_hc_*`) takes its place.
            String::new()
        } else if g.tensor("output_norm.weight").is_some() {
            "output_norm.weight".to_string()
        } else if g.tensor("token_embd_norm.weight").is_some() {
            "token_embd_norm.weight".to_string()
        } else {
            return Err(EngineError::Unsupported("missing output_norm/token_embd_norm".into()));
        };
        let pre_norms = spec.pre_norms;
        let ffn_norm_suffix = spec.ffn_norm_suffix.to_string();

        let moe = match spec.moe {
            MoeStyle::Softmax | MoeStyle::SigmoidShared => true,
            MoeStyle::SoftmaxOptional | MoeStyle::Gemma4Optional => g.arch_u64("expert_count").unwrap_or(0) > 0,
            MoeStyle::None | MoeStyle::Custom => false,
        };
        let moe = if moe {
            let n_expert = req("expert_count")? as usize;
            let n_used = req("expert_used_count")? as usize;
            let n_ff_exp = g
                .arch_u64("expert_feed_forward_length")
                .or_else(|| {
                    g.ints(&format!("{arch}.expert_feed_forward_length"))
                        .and_then(|a| a.first().map(|&v| v as u64))
                })
                .map(|v| v as usize)
                .unwrap_or_else(|| {
                    // Granite gives the width of one expert, the others that of all the used ones.
                    let parts = if spec.granite_scales { 1 } else { n_used.max(1) };
                    req("feed_forward_length").map(|v| v as usize / parts).unwrap_or(0)
                });
            // The sigmoid router (`moe_topk`) takes up to 512 experts, the softmax one (`moe_topk_softmax`) 256.
            let max_expert = if spec.moe == MoeStyle::SigmoidShared { 512 } else { 256 };
            if n_expert == 0 || n_used == 0 || n_used > n_expert || n_expert > max_expert || n_ff_exp == 0 {
                return Err(EngineError::Unsupported(format!(
                    "{arch} with {n_expert} experts / {n_used} used / ffn {n_ff_exp}"
                )));
            }
            let gemma4 = spec.moe == MoeStyle::Gemma4Optional;
            let sigmoid_shared = spec.moe == MoeStyle::SigmoidShared;
            let leading_dense = if sigmoid_shared {
                // Hunyuan V3 files do not say it: the layers before the first router.
                let routed = |i: &usize| g.tensor(&format!("blk.{i}.ffn_gate_inp.weight")).is_some();
                g.arch_u64("leading_dense_block_count")
                    .map_or_else(|| (0..n_layer).find(routed).unwrap_or(0), |n| n as usize)
            } else {
                0
            };
            let n_ff_shexp = if !gemma4 {
                let raw = g
                    .arch_u64("expert_shared_feed_forward_length")
                    .map(|v| v as usize)
                    .unwrap_or_else(|| {
                        if sigmoid_shared {
                            g.arch_u64("expert_shared_count").unwrap_or(0) as usize * n_ff_exp
                        } else {
                            0
                        }
                    });
                if raw > 0 && leading_dense < n_layer && g.tensor(&format!("blk.{leading_dense}.ffn_gate_shexp.weight")).is_some() {
                    raw
                } else {
                    0
                }
            } else {
                0
            };
            let scale = if !gemma4 {
                g.arch_f64("expert_weights_scale")
                    .map(|v| v as f32)
                    .filter(|&v| v != 0.0)
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            let norm_weights = if sigmoid_shared {
                g.get_bool(&format!("{arch}.expert_weights_norm")).unwrap_or(true)
            } else {
                true
            };
            let sigmoid = if sigmoid_shared {
                // llama.cpp: 0 = NONE (defaults to SIGMOID), 1 = SOFTMAX, 2 = SIGMOID
                g.arch_u64("expert_gating_func").unwrap_or(0) != 1
            } else {
                false
            };
            let gate_name = if gemma4 {
                "ffn_gate_up_exps.weight"
            } else {
                "ffn_gate_exps.weight"
            };
            #[cfg(feature = "vulkan")]
            let split_manifest = crate::disk_expert_store::StrippedExpertManifest::from_gguf(g);
            let has_exp = |name: &str| {
                if g.tensor(name).is_some() {
                    return true;
                }
                #[cfg(feature = "vulkan")]
                if split_manifest.as_ref().is_some_and(|m| m.tensor(name).is_some()) {
                    return true;
                }
                false
            };
            if leading_dense < n_layer
                && (!has_exp(&format!("blk.{leading_dense}.{gate_name}"))
                    || g.tensor(&format!("blk.{leading_dense}.ffn_gate_inp.weight")).is_none())
            {
                return Err(EngineError::Unsupported(format!("{arch} without stacked expert tensors")));
            }
            // A dense layer among the routed ones (mlp_only_layers after leading_dense) is not handled.
            if (leading_dense..n_layer).any(|i| !has_exp(&format!("blk.{i}.{gate_name}"))) {
                return Err(EngineError::Unsupported(format!("{arch} with dense layers")));
            }
            Some(MoeConfig {
                n_expert,
                n_used,
                n_ff_exp,
                scale,
                gemma4,
                sigmoid,
                norm_weights,
                leading_dense,
                n_ff_shexp,
                bias_on_logit: sigmoid_shared && spec.router_bias_on_logit,
            })
        } else {
            None
        };
        let hadamard = PrismHadamardConfig::from_gguf(g)?;
        let mut cfg = ModelConfig {
            n_layer,
            n_layer_phys,
            layer_src,
            mhc,
            skip_loop_final_norm,
            n_kv_layers: n_kv_layers.max(1),
            n_embd,
            n_ff: match &moe {
                Some(m) if !m.gemma4 && m.leading_dense == 0 => m.n_used * m.n_ff_exp,
                _ => match req("feed_forward_length") {
                    Ok(v) => v as usize,
                    // Per-layer widths (Gemma 4 E-models, NemoChonk): the widest FFN sizes the scratch buffers.
                    Err(e) => g
                        .ints(&format!("{arch}.feed_forward_length"))
                        .and_then(|a| a.iter().copied().max())
                        .map(|v| v.max(0) as usize)
                        .or_else(|| {
                            (0..n_layer_phys)
                                .filter_map(|i| g.tensor(&format!("blk.{i}.ffn_gate.weight")))
                                .map(|t| t.ne[1] as usize)
                                .max()
                        })
                        // Only routed experts (ZAYA1).
                        .or_else(|| g.arch_u64("expert_feed_forward_length").map(|v| v as usize))
                        .ok_or(e)?,
                },
            },
            n_head,
            n_head_kv: n_head_kv_max.max(1),
            head_dim,
            n_rot: g.arch_u64("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
            rope_base: g.arch_f64("rope.freq_base").unwrap_or(10000.0) as f32,
            eps: g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            n_ctx_train: g.arch_u64("context_length").unwrap_or(2048) as usize,
            n_vocab: embd.n_rows(),
            rope_mode: spec.rope_mode,
            qkv_bias: g.tensor("blk.0.attn_q.bias").is_some(),
            tied_output: g.tensor("output.weight").is_none(),
            output_norm_name,
            ffn_norm_suffix,
            layer_kinds,
            is_hybrid,
            has_post_norms,
            hadamard,
            moe,
            per_layer_dim: if spec.layout == LayerLayout::Gemma4 && canvas.is_none() {
                g.arch_u64("embedding_length_per_layer_input").unwrap_or(0) as usize
            } else {
                0
            },
            logit_softcap: g.arch_f64("final_logit_softcapping").map(|v| v as f32).unwrap_or(0.0),
            // Gemma 3 27B (62 layers) scales scores by 1/sqrt(n_embd / n_head) instead of 1/sqrt(head_dim).
            attn_scale: if spec.layout == LayerLayout::Gemma4 {
                Some(1.0)
            } else if let Some(s) = g.arch_f64("attention.scale").map(|v| v as f32).filter(|&v| v > 0.0) {
                Some(s)
            } else if arch == "gemma3" && n_layer == 62 {
                Some(1.0 / ((n_embd / n_head) as f32).sqrt())
            } else {
                None
            },
            layer_out_scale: if spec.layout == LayerLayout::Gemma4 {
                // DiffusionGemma has a second set for the text; the usual one is for the canvas.
                let name = if canvas.is_some() {
                    "enc_layer_output_scale"
                } else {
                    "layer_output_scale"
                };
                (0..n_layer).map(|i| scalar(g, &format!("blk.{i}.{name}.weight"))).collect()
            } else {
                Vec::new()
            },
            act_gelu: spec.act_gelu,
            gelu_erf: spec.gelu_erf,
            embd_scale: if spec.scale_embd_sqrt { (n_embd as f32).sqrt() } else { 1.0 },
            embd_norm: spec.embd_rms_norm,
            post_eps: if spec.post_norm_eps > 0.0 {
                spec.post_norm_eps
            } else {
                g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32
            },
            logit_scale: if spec.logit_scale {
                g.arch_f64("logit_scale").map(|v| v as f32).filter(|v| *v > 0.0).unwrap_or(1.0)
            } else {
                1.0
            },
            rope_linear_factor,
            attn_softcap: g.arch_f64("attn_logit_softcapping").map(|v| v as f32).unwrap_or(0.0),
            pre_norms,
            rope_mscale: if let Some(ym) = rope_yarn_mscale {
                ym
            } else if spec.use_rope_mscale {
                g.arch_f64("rope.scaling.attn_factor")
                    .map(|v| v as f32)
                    .filter(|v| *v > 0.0)
                    .unwrap_or(1.0)
            } else {
                1.0
            },
            rope_yarn_factors,
            attn_temp: attn_temp(g, &arch),
            mask_drafts: mask_drafts(g),
            both_ways: match (g.arch_bool("attention.causal"), arch.as_str()) {
                _ if g.arch_str("decision.type").is_none() => BothWays::No,
                (Some(false), "lfm3") => BothWays::FullLayers,
                (Some(false), _) => BothWays::All,
                _ => BothWays::No,
            },
            canvas,
            n_deepstack: g.arch_u64("n_deepstack_layers").unwrap_or(0) as usize,
            rope_sections: g
                .ints(&format!("{arch}.rope.dimension_sections"))
                .filter(|v| spec.use_rope_sections && v.len() == 4 && v.iter().all(|&x| x >= 0))
                .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize]),
            arch,
        };

        if spec.granite_scales {
            if g.arch_bool("rope.scaling.finetuned") == Some(false) {
                return Err(EngineError::Unsupported("a Granite model without positions".into()));
            }
            let s = GraniteScales::read(g, cfg.eps, cfg.head_dim)?;
            (cfg.embd_scale, cfg.eps, cfg.post_eps, cfg.logit_scale, cfg.rope_mscale) = (s.embd, s.eps, s.eps, s.logit, s.query_key);
            // The magnitude is part of the factor table.
            for k in &mut cfg.layer_kinds {
                if let LayerKind::FullAttn { use_rope_factors, .. } = k {
                    *use_rope_factors = s.query_key != 1.0;
                }
            }
        }

        cfg.check_sizes(g)?;
        if !spec.allows_custom_rope_scaling
            && cfg.rope_linear_factor == 1.0
            && cfg.rope_yarn_factors.is_none()
            && g.arch_f64("rope.scaling.factor").is_some_and(|f| (f - 1.0).abs() > 1e-6)
        {
            return Err(EngineError::Unsupported("rope scaling".into()));
        }

        // Check all trunk 2D weight tensor types are supported by our kernels
        for t in &g.tensors {
            // Neutrino-2's packed weights: `inkling_exec` checks them itself.
            if cfg.arch == "inkling2_loop" && t.ty == ocak_gguf::GgmlType::I32 {
                continue;
            }
            if t.n_dims == 2 {
                // Skip MTP extra layers (blk.{n_layer_phys}..)
                if let Some(rest) = t.name.strip_prefix("blk.") {
                    if let Some((num, _)) = rest.split_once('.') {
                        if num.parse::<usize>().is_ok_and(|idx| idx >= n_layer_phys) {
                            continue;
                        }
                    }
                }
                if (t.name.starts_with("blk.") || t.name == "output.weight" || t.name == "token_embd.weight")
                    && !ocak_cpu::gemv::supported(t.ty)
                {
                    return Err(EngineError::Unsupported(format!("tensor {} has type {}", t.name, t.ty.name())));
                }
            } else if t.name.ends_with("_exps.weight") && !ocak_cpu::gemv::supported(t.ty) {
                return Err(EngineError::Unsupported(format!("tensor {} has type {}", t.name, t.ty.name())));
            }
        }
        Ok(cfg)
    }
}

/// Name of layer `i`'s selection bias of a sigmoid router; Hunyuan V3 files leave the `.bias` out.
pub(crate) fn router_bias_name(g: &GgufFile, i: usize) -> Option<String> {
    ["exp_probs_b.bias", "exp_probs_b"]
        .iter()
        .map(|n| format!("blk.{i}.{n}"))
        .find(|n| g.tensor(n).is_some())
}

#[cfg(test)]
mod sign_tests {
    use super::split_signs;

    #[test]
    fn sign_widths_from_the_file_are_checked() {
        let signs = split_signs(&[2, 3], &[1, -1, -1, 1, 1]).unwrap();
        assert_eq!((&signs[&2], &signs[&3]), (&vec![1.0, -1.0], &vec![-1.0, 1.0, 1.0]));
        for widths in [&[2, -1][..], &[-1], &[2, 4], &[1, i64::MIN], &[1, i64::MAX]] {
            assert!(split_signs(widths, &[1; 5]).is_err(), "{widths:?}");
        }
    }
}
