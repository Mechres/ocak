//! Declarative registry of native model architectures (`ArchSpec`).
//!
//! Adding a new model that combines existing building blocks (attention geometry, norms, activation,
//! RoPE mode, MoE router/shared-expert, looped layers, VRAM/HIP routing) only requires adding one
//! `ArchSpec` entry to `ARCH_SPECS` below.

/// How a model's layers are arranged across depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerLayout {
    /// Uniform full-attention layers across all blocks.
    UniformAttn,
    /// Per-layer `head_count_kv` (0 = ShortConv, >0 = FullAttn with optional SWA pattern): `lfm2`, `lfm3`.
    ShortConvHybrid,
    /// Periodic full attention (`full_attention_interval`) + Gated DeltaNet: `qwen35`, `qwen4exp`.
    DeltaNetHybrid,
    /// Alternating/periodic sliding-window + global full attention: `gemma2`, `gemma3`.
    PeriodicSwa,
    /// Gemma 4: mixed head widths + shared KV layers + SWA pattern.
    Gemma4,
}

/// Mixture-of-experts configuration style for an architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeStyle {
    /// Dense model (no routed experts).
    None,
    /// Softmax router with stacked `ffn_{gate,up,down}_exps.weight` (`qwen3moe`, `qwen4exp`).
    Softmax,
    /// Optional softmax router when `expert_count > 0`, otherwise dense (`mistral3`).
    SoftmaxOptional,
    /// Sigmoid router with optional `exp_probs_b.bias`, leading dense blocks, and shared experts (`minicpm5_moe`).
    SigmoidShared,
    /// Gemma 4 optional MoE (dual dense + fused `ffn_gate_up_exps.weight` when `expert_count > 0`).
    Gemma4Optional,
    /// Dedicated executor manages its own MoE layout (`xing4_0`, `inkling2_loop`).
    Custom,
}

/// Attention output gating style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnGateStyle {
    None,
    /// Interleaved query + gate inside `attn_q.weight` (`qwen35`, `qwen4exp`).
    InterleavedQ,
    /// Per-head scalar gate `blk.{i}.attn_gate.weight` (`lfm3`).
    HeadScalar,
    /// Elementwise `[n_embd, n_head * head_dim]` gate `blk.{i}.attn_gate.weight` (`minicpm5_moe`).
    ElemProj,
}

/// Static specification of one native GGUF architecture (`general.architecture`).
#[derive(Debug, Clone, Copy)]
pub struct ArchSpec {
    pub name: &'static str,
    pub layout: LayerLayout,
    pub moe: MoeStyle,
    pub attn_gate: AttnGateStyle,
    /// 0 = adjacent pairs (`LLAMA_ROPE_TYPE_NORM`), 1 = split halves (`LLAMA_ROPE_TYPE_NEOX`).
    pub rope_mode: u32,
    /// False for post-norm-only models (`olmo2`).
    pub pre_norms: bool,
    /// Probe `blk.0.post_attention_norm.weight` for post-attention / post-FFN norms.
    pub may_have_post_norms: bool,
    /// Tensor suffix of the FFN pre-norm (`"ffn_norm.weight"`, or `"post_attention_norm.weight"` for `qwen35`).
    pub ffn_norm_suffix: &'static str,
    /// Gated GELU (tanh) instead of SwiGLU.
    pub act_gelu: bool,
    /// With `act_gelu`: the exact (erf) GELU instead of the tanh form.
    pub gelu_erf: bool,
    /// Multiply token embeddings by `sqrt(n_embd)`.
    pub scale_embd_sqrt: bool,
    /// Apply `rope_freqs.weight` on full-attention layers when present.
    pub use_rope_factors: bool,
    /// Read `rope.scaling.attn_factor` as `rope_mscale`.
    pub use_rope_mscale: bool,
    /// Read 4-element `rope.dimension_sections` (M-RoPE).
    pub use_rope_sections: bool,
    /// The M-RoPE sections lie one after the other (Qwen2-VL), not interleaved (Qwen3-VL).
    pub rope_sections_in_order: bool,
    /// Looped transformer (`num_loops` / `skip_loop_final_norm`).
    pub looped: bool,
    /// Uses a dedicated executor rather than generic `VkExec`/`HipExec`/`CpuExec`.
    pub custom_exec: bool,
    /// Maximum attention `head_dim` supported by generic GPU executors.
    pub max_head_dim: usize,
    /// QK-norm normalizes across the full Q/K projection (`n_heads * head_dim`) rather than per-head.
    pub qk_norm_full_proj: bool,
    /// The Q/K norms come after RoPE, not before it (`hunyuan-dense`).
    pub qk_norm_after_rope: bool,
    /// V tensor is RMS-normalized per head with unit weights before attention.
    pub v_norm_unweighted: bool,
    /// Run single-token and multi-slot decode through the batched layer loop rather than the 1-token decode path.
    pub batched_decode: bool,
    /// Multi-token prediction (`nextn_predict_layers`) drafter supported.
    pub supports_mtp_drafter: bool,
    /// Image tokens take 1D sequential positions (rather than 2D/3D M-RoPE positions).
    pub image_linear_positions: bool,
    /// Tokenizer symbol marking each image placeholder before expansion.
    pub image_pad_token: &'static str,
    /// Tokenizer symbol marking each audio placeholder before expansion, if supported.
    pub audio_pad_token: Option<&'static str>,
    /// Supported on HIP (`false` falls back to Vulkan).
    pub hip_supported: bool,
    /// HIP executor can spill routed experts to host memory.
    pub hip_spills_experts: bool,
    /// Default number of MoE layers kept in host memory when VRAM is plentiful.
    pub default_cpu_moe: usize,
    /// VRAM reserve (MiB) used by `choose_n_cpu_moe` when sizing expert offloading (0 = N/A).
    pub moe_vram_reserve_mb: u64,
    /// Allow non-1.0 `rope.scaling.factor` without linear RoPE scaling (handled by custom executor).
    pub allows_custom_rope_scaling: bool,
    /// Global (non-sliding) attention layers use no positional encoding (NoPE): `bienenelfe1`.
    pub nope_global: bool,
    /// Every n-th layer uses no positional encoding (`smollm3`); 0 = all layers have one.
    pub nope_every: usize,
    /// The sigmoid router adds `exp_probs_b` to the raw logit for the selection (`bienenelfe1`) instead of to the
    /// sigmoid probability (MiniCPM5 / GLM-4 MoE).
    pub router_bias_on_logit: bool,
    /// Unweighted RMS norm on the input embeddings (`muse-glimmer`).
    pub embd_rms_norm: bool,
    /// Epsilon of the post-attention / post-FFN norms when it differs from the pre-norms' (`muse-glimmer`: 1e-8);
    /// 0 = the model's `layer_norm_rms_epsilon`.
    pub post_norm_eps: f32,
    /// Logits are multiplied by `{arch}.logit_scale` before the soft-cap (`muse-glimmer`; folded into the final norm).
    pub logit_scale: bool,
    /// IBM Granite's constants for embeddings, residuals, attention and logits (see `GraniteScales`).
    pub granite_scales: bool,
    /// Clamped SwiGLU MoE activation (`gpt-oss`: `alpha = 1.702`, `limit = 7.0`).
    pub swiglu_oai: bool,
}

impl ArchSpec {
    /// Standard NeoX-RoPE, pre-norm, SwiGLU, dense uniform-attention defaults.
    const fn base(name: &'static str) -> Self {
        Self {
            name,
            layout: LayerLayout::UniformAttn,
            moe: MoeStyle::None,
            attn_gate: AttnGateStyle::None,
            rope_mode: 1,
            pre_norms: true,
            may_have_post_norms: false,
            ffn_norm_suffix: "ffn_norm.weight",
            act_gelu: false,
            gelu_erf: false,
            scale_embd_sqrt: false,
            use_rope_factors: false,
            use_rope_mscale: false,
            use_rope_sections: false,
            rope_sections_in_order: false,
            looped: false,
            custom_exec: false,
            max_head_dim: 256,
            qk_norm_full_proj: false,
            qk_norm_after_rope: false,
            v_norm_unweighted: false,
            batched_decode: false,
            supports_mtp_drafter: false,
            image_linear_positions: false,
            image_pad_token: "<|image_pad|>",
            audio_pad_token: None,
            hip_supported: true,
            hip_spills_experts: false,
            default_cpu_moe: 0,
            moe_vram_reserve_mb: 0,
            allows_custom_rope_scaling: false,
            nope_global: false,
            nope_every: 0,
            router_bias_on_logit: false,
            embd_rms_norm: false,
            post_norm_eps: 0.0,
            logit_scale: false,
            granite_scales: false,
            swiglu_oai: false,
        }
    }
}

/// All natively supported GGUF architectures.
pub const ARCH_SPECS: &[ArchSpec] = &[
    ArchSpec {
        rope_mode: 0,
        ..ArchSpec::base("llama")
    },
    ArchSpec {
        use_rope_factors: true,
        use_rope_mscale: true,
        ..ArchSpec::base("phi3")
    },
    ArchSpec {
        rope_mode: 0,
        granite_scales: true,
        ..ArchSpec::base("granite")
    },
    ArchSpec {
        rope_mode: 0,
        granite_scales: true,
        moe: MoeStyle::Softmax,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 2048,
        ..ArchSpec::base("granitemoe")
    },
    ArchSpec {
        pre_norms: false,
        may_have_post_norms: true,
        qk_norm_full_proj: true,
        ..ArchSpec::base("olmo2")
    },
    ArchSpec {
        layout: LayerLayout::PeriodicSwa,
        may_have_post_norms: true,
        act_gelu: true,
        scale_embd_sqrt: true,
        ..ArchSpec::base("gemma2")
    },
    ArchSpec::base("qwen2"),
    ArchSpec {
        // Qwen2.5-VL (and the text side of Qwen2-VL).
        use_rope_sections: true,
        rope_sections_in_order: true,
        ..ArchSpec::base("qwen2vl")
    },
    ArchSpec::base("qwen3"),
    ArchSpec {
        // Tencent Hunyuan (0.5B to 7B) and the Hy-MT translation models.
        qk_norm_after_rope: true,
        hip_supported: false,
        ..ArchSpec::base("hunyuan-dense")
    },
    ArchSpec {
        moe: MoeStyle::Softmax,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 2048,
        ..ArchSpec::base("qwen3moe")
    },
    ArchSpec {
        // JetBrains Mellum 2 / 2.1 (12B, 2.5B active): Qwen3-MoE layers, three of four with a sliding window and plain
        // RoPE, the fourth global with YaRN.
        layout: LayerLayout::PeriodicSwa,
        moe: MoeStyle::Softmax,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 2048,
        ..ArchSpec::base("mellum")
    },
    ArchSpec {
        // Hugging Face SmolLM3 3B: Llama layers, every fourth one without RoPE.
        rope_mode: 0,
        nope_every: 4,
        ..ArchSpec::base("smollm3")
    },
    ArchSpec {
        layout: LayerLayout::PeriodicSwa,
        may_have_post_norms: true,
        act_gelu: true,
        scale_embd_sqrt: true,
        image_linear_positions: true,
        // Not `<image_soft_token>`: it is past the vocabulary of some files (ggml-org's). Only its place counts, the rows come
        // from the picture.
        image_pad_token: "<unused0>",
        ..ArchSpec::base("gemma3")
    },
    ArchSpec {
        layout: LayerLayout::Gemma4,
        moe: MoeStyle::Gemma4Optional,
        may_have_post_norms: true,
        act_gelu: true,
        scale_embd_sqrt: true,
        use_rope_factors: true,
        max_head_dim: 512,
        v_norm_unweighted: true,
        batched_decode: true,
        image_linear_positions: true,
        image_pad_token: "<|image|>",
        audio_pad_token: Some("<|audio|>"),
        moe_vram_reserve_mb: 2048,
        ..ArchSpec::base("gemma4")
    },
    ArchSpec {
        // Google DiffusionGemma: the Gemma 4 26B MoE writing a block of tokens at once (see `canvas`).
        layout: LayerLayout::Gemma4,
        moe: MoeStyle::Gemma4Optional,
        may_have_post_norms: true,
        act_gelu: true,
        scale_embd_sqrt: true,
        use_rope_factors: true,
        max_head_dim: 512,
        v_norm_unweighted: true,
        batched_decode: true,
        hip_supported: false,
        moe_vram_reserve_mb: 2048,
        ..ArchSpec::base("diffusion-gemma")
    },
    ArchSpec {
        use_rope_sections: true,
        ..ArchSpec::base("qwen3vl")
    },
    ArchSpec {
        layout: LayerLayout::ShortConvHybrid,
        use_rope_factors: true,
        ..ArchSpec::base("lfm2")
    },
    ArchSpec {
        // Liquid LFM2 / LFM2.5 MoE (8B-A1B, 24B-A2B): LFM2 whose layers after the leading dense ones have routed
        // experts (sigmoid router with a selection bias, no shared expert).
        layout: LayerLayout::ShortConvHybrid,
        moe: MoeStyle::SigmoidShared,
        use_rope_factors: true,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 1024,
        ..ArchSpec::base("lfm2moe")
    },
    ArchSpec {
        layout: LayerLayout::ShortConvHybrid,
        attn_gate: AttnGateStyle::HeadScalar,
        may_have_post_norms: true,
        use_rope_factors: true,
        ..ArchSpec::base("lfm3")
    },
    ArchSpec {
        // iFlytek Spark X2.5 / X2.6 (1.7B, 4B): sliding-window layers with full RoPE, global layers with RoPE on a
        // quarter of each head, per-head sigmoid output gate, gated GELU (erf), fused `attn_qkv`.
        layout: LayerLayout::PeriodicSwa,
        attn_gate: AttnGateStyle::HeadScalar,
        act_gelu: true,
        gelu_erf: true,
        hip_supported: false,
        ..ArchSpec::base("spark2_5")
    },
    ArchSpec {
        layout: LayerLayout::DeltaNetHybrid,
        attn_gate: AttnGateStyle::InterleavedQ,
        ffn_norm_suffix: "post_attention_norm.weight",
        use_rope_sections: true,
        supports_mtp_drafter: true,
        audio_pad_token: Some("<|audio_pad|>"),
        ..ArchSpec::base("qwen35")
    },
    ArchSpec {
        // SenseNova Loop: the Qwen3.5 layers with a range of them run several times and two residual streams in that
        // range (`ModelConfig::{layer_src, mhc}`).
        layout: LayerLayout::DeltaNetHybrid,
        attn_gate: AttnGateStyle::InterleavedQ,
        ffn_norm_suffix: "post_attention_norm.weight",
        supports_mtp_drafter: true,
        hip_supported: false,
        ..ArchSpec::base("sensenova_loop")
    },
    ArchSpec {
        layout: LayerLayout::DeltaNetHybrid,
        moe: MoeStyle::Softmax,
        attn_gate: AttnGateStyle::InterleavedQ,
        ffn_norm_suffix: "post_attention_norm.weight",
        use_rope_sections: true,
        supports_mtp_drafter: true,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 2048,
        audio_pad_token: Some("<|audio_pad|>"),
        ..ArchSpec::base("qwen35moe")
    },
    ArchSpec {
        layout: LayerLayout::DeltaNetHybrid,
        moe: MoeStyle::Softmax,
        attn_gate: AttnGateStyle::InterleavedQ,
        use_rope_sections: true,
        custom_exec: true,
        hip_supported: true,
        hip_spills_experts: true,
        ..ArchSpec::base("qwen4exp")
    },
    ArchSpec {
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_spills_experts: true,
        default_cpu_moe: 12,
        moe_vram_reserve_mb: 1536,
        allows_custom_rope_scaling: true,
        ..ArchSpec::base("xing4_0")
    },
    ArchSpec {
        // DeepSeek-V2 / V2-Lite / V3 / GLM-4.7-Flash / Kimi-K2: MLA attention + leading dense + MoE + shared expert.
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        default_cpu_moe: 12,
        moe_vram_reserve_mb: 1536,
        allows_custom_rope_scaling: true,
        ..ArchSpec::base("deepseek2")
    },
    ArchSpec {
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_spills_experts: true,
        default_cpu_moe: 12,
        moe_vram_reserve_mb: 2560,
        allows_custom_rope_scaling: true,
        image_linear_positions: true,
        image_pad_token: "<|unused_200054|>",
        ..ArchSpec::base("inkling2_loop")
    },
    ArchSpec {
        rope_mode: 0,
        use_rope_factors: true,
        looped: true,
        ..ArchSpec::base("nanbeige")
    },
    ArchSpec {
        moe: MoeStyle::SigmoidShared,
        attn_gate: AttnGateStyle::ElemProj,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 1024,
        ..ArchSpec::base("minicpm5_moe")
    },
    ArchSpec {
        // Tencent Hunyuan V3, among them Hy-MT2 30B-A3B.
        moe: MoeStyle::SigmoidShared,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 1024,
        ..ArchSpec::base("hy_v3")
    },
    ArchSpec {
        rope_mode: 0,
        may_have_post_norms: true,
        use_rope_sections: true,
        ..ArchSpec::base("glm4")
    },
    ArchSpec {
        moe: MoeStyle::SigmoidShared,
        ffn_norm_suffix: "post_attention_norm.weight",
        use_rope_sections: true,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 1536,
        ..ArchSpec::base("glm4moe")
    },
    ArchSpec {
        rope_mode: 0,
        moe: MoeStyle::SoftmaxOptional,
        use_rope_factors: true,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 2048,
        ..ArchSpec::base("mistral3")
    },
    ArchSpec {
        // Nemotron-Labs-Diffusion (a Ministral 3) as some converters label it. The Dream models themselves cannot decode
        // token by token; `ModelConfig` turns them away.
        use_rope_factors: true,
        ..ArchSpec::base("dream")
    },
    ArchSpec {
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        allows_custom_rope_scaling: true,
        ..ArchSpec::base("nemochonk")
    },
    ArchSpec {
        // Aleph Alpha Bienenelfe (Mini / 1.1): sliding-window layers with RoPE, NoPE global layers, sandwich norms,
        // QK-norm, 384 sigmoid-routed experts (logit bias for the selection) plus one shared expert.
        layout: LayerLayout::PeriodicSwa,
        moe: MoeStyle::SigmoidShared,
        may_have_post_norms: true,
        nope_global: true,
        router_bias_on_logit: true,
        hip_supported: false,
        moe_vram_reserve_mb: 1024,
        ..ArchSpec::base("bienenelfe1")
    },
    ArchSpec {
        // Flint 1.1 (40B, 2.5B active): 513-token sliding-window layers with RoPE, NoPE global layers, QK-norm, per-head
        // attention sinks, 256 sigmoid-routed experts plus a shared one.
        layout: LayerLayout::PeriodicSwa,
        moe: MoeStyle::SigmoidShared,
        nope_global: true,
        hip_supported: false,
        moe_vram_reserve_mb: 1024,
        ..ArchSpec::base("flint")
    },
    ArchSpec {
        // Aion 2.3B / Relic-Y2K 20B: Qwen3 with a sliding window on four of five layers, which have their own RoPE base.
        layout: LayerLayout::PeriodicSwa,
        hip_supported: false,
        ..ArchSpec::base("aion")
    },
    ArchSpec {
        // Meta Muse Glimmer (30B, 1.5): dense; 3 sliding-window layers with interleaved RoPE per NoPE global layer,
        // sandwich norms (post-norm eps 1e-8), QK-norm (query norm carries `qk_scale_factor`), elementwise sigmoid
        // output gate, RMS-normed input embeddings, logit multiplier then soft-cap.
        layout: LayerLayout::PeriodicSwa,
        attn_gate: AttnGateStyle::ElemProj,
        rope_mode: 0,
        may_have_post_norms: true,
        nope_global: true,
        embd_rms_norm: true,
        post_norm_eps: 1e-8,
        logit_scale: true,
        // Images (`vision_muse.rs`): causal, plain sequential positions, between `<|image_start|>` and `<|image_end|>`.
        image_linear_positions: true,
        image_pad_token: "<|patch|>",
        ..ArchSpec::base("muse-glimmer")
    },
    ArchSpec {
        // NVIDIA Nemotron-Labs-Dory 2.0: a block of Gated Delta Product, attention and squared-ReLU layers that runs
        // several times per token (`dory2_exec.rs`).
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("dory2")
    },
    ArchSpec {
        // Zyphra ZAYA1 / ZAYA1.5 (8B, 760M active): attention over convolved queries and keys, one expert per token,
        // and draft heads in ZAYA1.5-8B-Diffusion (`zaya_exec.rs`).
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("zaya1")
    },
    ArchSpec {
        // GigaChat 4 (37B, 4B active), Raon-1 mini (29B, 4B active) and Ling 3.0 tiny (7.9B, 1.3B active): gated delta attention, multi-head latent
        // attention and routed experts (`delta_mla_exec.rs`).
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        allows_custom_rope_scaling: true,
        ..ArchSpec::base("gigachat4")
    },
    ArchSpec {
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("raon1")
    },
    ArchSpec {
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("bailingmoe3")
    },
    ArchSpec {
        // NVIDIA Nemotron-H (dense) and Nemotron 3 (MoE): Mamba2 + GQA without positional encoding + squared-ReLU FFN
        // or routed experts, one op per block (`nemotron_h_exec.rs`).
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("nemotron_h")
    },
    ArchSpec {
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("nemotron_h_moe")
    },
    ArchSpec {
        // IBM Granite 4.0-H: the same Mamba2 and attention, FFNs with a SiLU gate, dense or with routed experts.
        moe: MoeStyle::Custom,
        custom_exec: true,
        hip_supported: false,
        ..ArchSpec::base("granitehybrid")
    },
    ArchSpec {
        // OpenAI gpt-oss (20B / 120B): alternating SWA(128) + full attention with per-head attention sinks,
        // YaRN RoPE, Q/K/V/O/router/expert biases, and MXFP4 MoE with clamped SwiGLU (alpha=1.702, limit=7.0).
        layout: LayerLayout::PeriodicSwa,
        moe: MoeStyle::Softmax,
        ffn_norm_suffix: "post_attention_norm.weight",
        swiglu_oai: true,
        hip_supported: true,
        hip_spills_experts: true,
        moe_vram_reserve_mb: 1024,
        ..ArchSpec::base("gpt-oss")
    },
];

/// Look up the static `ArchSpec` for a GGUF `general.architecture` string.
pub fn arch_spec(arch: &str) -> Option<&'static ArchSpec> {
    ARCH_SPECS.iter().find(|s| s.name == arch)
}

/// Comma-separated list of all natively supported architecture names (for error messages).
pub fn supported_arch_list() -> String {
    ARCH_SPECS.iter().map(|s| s.name).collect::<Vec<_>>().join(", ")
}
