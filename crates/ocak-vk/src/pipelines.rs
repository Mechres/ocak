//! Compute pipeline objects: creation from the build-time SPIR-V and teardown.
use crate::*;
use ash::{vk, Device};
use std::ffi::CString;

/// The SPIR-V of a module that reads or writes the paged KV cache: its `_q4` / `_v4` twin when a 4-bit KV layout is on.
macro_rules! kv_spv {
    ($n:literal) => {
        match crate::kv_mode() {
            crate::KvMode::Q8 => &include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv"))[..],
            crate::KvMode::K8V4 | crate::KvMode::HK8V4 => &include_bytes!(concat!(env!("OUT_DIR"), "/", $n, "_v4.spv"))[..],
            crate::KvMode::Q4 | crate::KvMode::HQ4 => &include_bytes!(concat!(env!("OUT_DIR"), "/", $n, "_q4.spv"))[..],
            crate::KvMode::HK4V2 => &include_bytes!(concat!(env!("OUT_DIR"), "/", $n, "_k4v2.spv"))[..],
        }
    };
}

/// Shared memory of the `attention_prefill` builds, in bytes: `4 * ((R + 2 BK) * (HDMAX / 2 + 1) + R * (BK + 1))`.
/// Running a shader above the device's `maxComputeSharedMemorySize` is undefined (NVIDIA: 48 KB, AMD: 64 KB).
const PREFILL_256_SHARED: u32 = 53_888;
const PREFILL_256_48K_SHARED: u32 = 43_584;
const PREFILL_512_SHARED: u32 = 50_496;

const BIDIR_96_SHARED: u32 = 35_136;
const INKLING_SPLIT_SHARED: u32 = 33_024;

/// The modules above 32 KB of shared memory, the least any supported device is expected to have, with their size.
/// `Pipelines::create` must replace each on devices that have less (checked by `shader_limits`).
#[cfg(test)]
pub(crate) const OVER_32K: &[(&str, u32)] = &[
    ("attention_prefill_256", PREFILL_256_SHARED),
    ("attention_prefill_256_f2", PREFILL_256_SHARED),
    ("attention_prefill_256_48k", PREFILL_256_48K_SHARED),
    ("attention_prefill_512", PREFILL_512_SHARED),
    ("attention_bidir_96", BIDIR_96_SHARED),
    ("inkling_attn_split", INKLING_SPLIT_SHARED),
    ("inkling_attn_split_rows", INKLING_SPLIT_SHARED),
];

/// Contexts up to this many tokens use `attention_prefill_short`.
pub(crate) const PREFILL_SHORT_KEYS: u32 = 1536;

/// Which `attention_prefill` builds keep the query rows in registers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttnQreg {
    Off,
    /// Few registers per lane: NVIDIA, Intel, and AMD's own drivers.
    Light,
    /// AMD with Mesa.
    Full,
}

impl AttnQreg {
    /// By driver, or `OCAK_ATTN_QREG`: `0` (shared-memory builds only), `light`, `full`. `full` is tuned on Mesa's RADV;
    /// with AMD's Windows driver its 128-wide build is up to 29% slower than the shared-memory one (RX 6900 XT, Muse).
    pub(crate) fn pick(radv: bool) -> Self {
        match std::env::var("OCAK_ATTN_QREG").as_deref() {
            Ok("0") => Self::Off,
            Ok("light") => Self::Light,
            Ok("full") => Self::Full,
            _ if radv => Self::Full,
            _ => Self::Light,
        }
    }
}

/// Prompt attention for 16-lane subgroups (`select::attn_sg16`). Intel Xe runs out of registers in it at 32 lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttnSg16 {
    Off,
    /// The builds that reduce over at most 16 lanes.
    On,
    /// The same with packed fp16 multiply-adds for head sizes 256 and 512.
    Packed,
}

pub(crate) struct PipelineBundle {
    pub(crate) name: &'static str,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) ds_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline: vk::Pipeline,
}

pub(crate) struct Pipelines {
    pub(crate) rms_norm: PipelineBundle,
    pub(crate) rms_norm_quant: PipelineBundle,
    pub(crate) add_rms_norm_quant: PipelineBundle,
    pub(crate) add_rms_norm: PipelineBundle,
    pub(crate) add: PipelineBundle,
    pub(crate) add_scaled: PipelineBundle,
    pub(crate) copy: PipelineBundle,
    pub(crate) copy_v4: PipelineBundle,
    pub(crate) swiglu: PipelineBundle,
    pub(crate) swiglu_oai: PipelineBundle,
    pub(crate) add_bias_id: PipelineBundle,
    pub(crate) geglu: PipelineBundle,
    pub(crate) geglu_erf: PipelineBundle,
    pub(crate) scale: PipelineBundle,
    pub(crate) ple_combine: PipelineBundle,
    pub(crate) softcap: PipelineBundle,
    pub(crate) geglu_split: PipelineBundle,
    pub(crate) attention_wide: PipelineBundle,
    pub(crate) attention_split_wide: PipelineBundle,
    pub(crate) situ: PipelineBundle,
    pub(crate) rope: PipelineBundle,
    pub(crate) kv_write: PipelineBundle,
    pub(crate) attention: PipelineBundle,
    pub(crate) attention_split: PipelineBundle,
    /// GQA split-K decode attention (one workgroup per KV head), for groups of <= 4 / <= 8.
    pub(crate) attention_split_gqa4: PipelineBundle,
    /// `attention_split_gqa4` for head_dim <= 128 (NJ = 1).
    pub(crate) attention_split_gqa4_n1: PipelineBundle,
    pub(crate) attention_split_gqa8: PipelineBundle,
    pub(crate) attention_split_gqa4_wide: PipelineBundle,
    /// Two query tokens per pass, head_dim <= 256 / <= 128.
    pub(crate) attention_split_gqa4_pair: PipelineBundle,
    pub(crate) attention_split_gqa4_pair_n1: PipelineBundle,
    pub(crate) attention_merge: PipelineBundle,
    pub(crate) embed: PipelineBundle,
    pub(crate) qmv_f32: PipelineBundle,
    pub(crate) qmv_f32_wg: PipelineBundle,
    pub(crate) qmv_f16: PipelineBundle,
    pub(crate) qmv_f16_wg: PipelineBundle,
    pub(crate) qmv_bf16: PipelineBundle,
    pub(crate) qmv_bf16_wg: PipelineBundle,
    pub(crate) qmv_q8_0: PipelineBundle,
    pub(crate) qmv_q4_0: PipelineBundle,
    pub(crate) qmv_q5_0: PipelineBundle,
    pub(crate) qmv_q5_1: PipelineBundle,
    pub(crate) qmv_q4_k: PipelineBundle,
    pub(crate) qmv_q5_k: PipelineBundle,
    pub(crate) qmv_q6_k: PipelineBundle,
    pub(crate) qmv_q2_k: PipelineBundle,
    pub(crate) qmv_q3_k: PipelineBundle,
    pub(crate) rms_norm_heads: PipelineBundle,
    pub(crate) shortconv_step: PipelineBundle,
    pub(crate) shortconv_step_snap: PipelineBundle,
    pub(crate) ssm_conv_silu: PipelineBundle,
    pub(crate) ssm_conv_silu_d3: PipelineBundle,
    pub(crate) mamba2_conv: PipelineBundle,
    pub(crate) mamba2_scan: PipelineBundle,
    pub(crate) mamba2_scan_tok: PipelineBundle,
    pub(crate) deltanet_step: PipelineBundle,
    pub(crate) deltanet_step_128: PipelineBundle,
    pub(crate) deltanet_chunk_128: PipelineBundle,
    pub(crate) deltanet_step_tok: PipelineBundle,
    /// State rows per `deltanet_step_tok` workgroup: 8 (32-lane clusters), 16 with `select::deltanet_sg16`.
    pub(crate) deltanet_tok_rows: u32,
    pub(crate) gdp_step: PipelineBundle,
    pub(crate) gdp_step_kh: PipelineBundle,
    pub(crate) ssm_conv_silu_sec: PipelineBundle,
    pub(crate) loop_norm: PipelineBundle,
    pub(crate) loop_entry: PipelineBundle,
    pub(crate) loop_exit: PipelineBundle,
    pub(crate) relu2_clamp: PipelineBundle,
    pub(crate) hc3_read: PipelineBundle,
    pub(crate) hc3_write: PipelineBundle,
    pub(crate) gated_rms_norm: PipelineBundle,
    pub(crate) gated_rms_norm_sig: PipelineBundle,
    pub(crate) hc_lo: PipelineBundle,
    pub(crate) hc_gate_mix: PipelineBundle,
    pub(crate) two_streams: PipelineBundle,
    pub(crate) helmert_streams: PipelineBundle,
    pub(crate) gated_norm: PipelineBundle,
    pub(crate) token_prob: PipelineBundle,
    pub(crate) glu_limited: PipelineBundle,
    pub(crate) gdp_step_vd: PipelineBundle,
    pub(crate) hc_gate_mix_quant: PipelineBundle,
    pub(crate) ple_gate: PipelineBundle,
    pub(crate) ple_conv: PipelineBundle,
    pub(crate) hc_combine: PipelineBundle,
    pub(crate) hc_combine4: PipelineBundle,
    pub(crate) hc_combine_add: PipelineBundle,
    pub(crate) hc_combine_add4: PipelineBundle,
    pub(crate) idx_pool: PipelineBundle,
    pub(crate) idx_pool_f16: PipelineBundle,
    pub(crate) idx_topk: PipelineBundle,
    pub(crate) idx_score: PipelineBundle,
    pub(crate) idx_score4: PipelineBundle,
    pub(crate) idx_score_f16: PipelineBundle,
    pub(crate) idx_score4_f16: PipelineBundle,
    pub(crate) idx_score_signed: PipelineBundle,
    pub(crate) idx_score4_signed: PipelineBundle,
    pub(crate) idx_topk_signed: PipelineBundle,
    pub(crate) rba_resolve: PipelineBundle,
    pub(crate) rba_admit: PipelineBundle,
    pub(crate) layernorm_rows_f16: PipelineBundle,
    pub(crate) attn_sparse: Option<PipelineBundle>,
    pub(crate) attn_sparse_rba: Option<PipelineBundle>,
    pub(crate) split_qg: PipelineBundle,
    pub(crate) mul_sigmoid: PipelineBundle,
    pub(crate) mul_head_sigmoid: PipelineBundle,
    pub(crate) rope_ext: PipelineBundle,
    pub(crate) rope_imrope: PipelineBundle,
    pub(crate) rope_mrope: PipelineBundle,
    pub(crate) rope_imrope_batch: PipelineBundle,
    pub(crate) rope_mrope_batch: PipelineBundle,
    pub(crate) layernorm_rows: PipelineBundle,
    pub(crate) bias_act: PipelineBundle,
    pub(crate) rope_vision: PipelineBundle,
    pub(crate) rope_vision_g4: PipelineBundle,
    pub(crate) clamp: PipelineBundle,
    pub(crate) mul_cols_act: PipelineBundle,
    pub(crate) audio_local_attn: PipelineBundle,
    pub(crate) attention_one: PipelineBundle,
    pub(crate) attention_one_wide: PipelineBundle,
    pub(crate) glu_dwconv: PipelineBundle,
    pub(crate) conv2d_s2: PipelineBundle,
    pub(crate) conv2d_flat: PipelineBundle,
    pub(crate) conformer_conv: PipelineBundle,
    pub(crate) qk_norm_rope: PipelineBundle,
    pub(crate) cca_mix: PipelineBundle,
    pub(crate) cca_state: PipelineBundle,
    pub(crate) zaya_route: PipelineBundle,
    pub(crate) canvas_sample: PipelineBundle,
    pub(crate) embed_soft: PipelineBundle,
    pub(crate) scaled_residual_norm: PipelineBundle,
    pub(crate) swiglu_split: PipelineBundle,
    pub(crate) attention_rel_128: PipelineBundle,
    pub(crate) attention_bidir_128: PipelineBundle,
    pub(crate) attention_bidir_160: PipelineBundle,
    pub(crate) attention_bidir_64: PipelineBundle,
    pub(crate) attention_chunk50_64: PipelineBundle,
    pub(crate) attention_bidir_72: PipelineBundle,
    pub(crate) attention_bidir_80: PipelineBundle,
    pub(crate) attention_bidir_96: PipelineBundle,
    pub(crate) dflash2_conv: PipelineBundle,
    pub(crate) dflash_attn: PipelineBundle,
    pub(crate) dflash_topk16: PipelineBundle,
    pub(crate) qmv_iq2_xxs: PipelineBundle,
    pub(crate) qmv_iq2_xs: PipelineBundle,
    pub(crate) qmv_iq2_s: PipelineBundle,
    pub(crate) qmv_iq3_xxs: PipelineBundle,
    pub(crate) qmv_iq3_s: PipelineBundle,
    pub(crate) qmv_iq1_s: PipelineBundle,
    pub(crate) qmv_iq1_m: PipelineBundle,
    pub(crate) qmv_iq4_nl: PipelineBundle,
    pub(crate) qmv_iq4_xs: PipelineBundle,
    pub(crate) qmv_nvfp4: PipelineBundle,
    pub(crate) qmv_ptq1_0: PipelineBundle,
    pub(crate) hadamard: PipelineBundle,
    pub(crate) hc_sinkhorn: PipelineBundle,
    pub(crate) hc_mix: PipelineBundle,
    pub(crate) rope_yarn_mla: PipelineBundle,
    pub(crate) mla_attn: PipelineBundle,
    /// mla_attn.comp -DROW: one token of a batch (`mla_attn_rows`).
    pub(crate) mla_attn_row: PipelineBundle,
    pub(crate) moe_topk: PipelineBundle,
    pub(crate) moe_topk_groups: PipelineBundle,
    pub(crate) moe_topk_softmax: PipelineBundle,
    pub(crate) qmv_nvfp4_id: PipelineBundle,
    pub(crate) qmv_q4_k_id: PipelineBundle,
    pub(crate) situ_id: PipelineBundle,
    pub(crate) add_scaled_id: PipelineBundle,
    pub(crate) add_scaled_id4: PipelineBundle,
    pub(crate) add_scaled_exp_id: PipelineBundle,
    pub(crate) inkling_mix: PipelineBundle,
    pub(crate) inkling_ctrl: PipelineBundle,
    pub(crate) inkling_conv: PipelineBundle,
    pub(crate) inkling_conv_log: PipelineBundle,
    pub(crate) hist_back: PipelineBundle,
    pub(crate) tap_mix: PipelineBundle,
    pub(crate) top_prob: PipelineBundle,
    pub(crate) add_scaled_rows: PipelineBundle,
    pub(crate) inkling_attn: PipelineBundle,
    /// Tiled prefill matmul, indexed by `qmmt_index`.
    pub(crate) qmmt: Vec<PipelineBundle>,
    /// Grouped (MoE expert / per-head) variant of `qmmt`, same indexing.
    pub(crate) qmmg: Vec<PipelineBundle>,
    /// Small-batch (2..8 token) matvec, same indexing as `qmmt`.
    pub(crate) qmvm: Vec<PipelineBundle>,
    /// MoE expert matvec for any format (qmv_id_multi.comp), same indexing as `qmmt`.
    pub(crate) qmvi: Vec<PipelineBundle>,
    pub(crate) moe_group: PipelineBundle,
    pub(crate) moe_cache_resolve: PipelineBundle,
    pub(crate) moe_cache_fill: PipelineBundle,
    pub(crate) moe_stage_listed: PipelineBundle,
    pub(crate) inkling_kv_store: PipelineBundle,
    pub(crate) inkling_attn_batch: PipelineBundle,
    pub(crate) inkling_attn_prefill: PipelineBundle,
    pub(crate) inkling_attn_prefill_f2: Option<PipelineBundle>,
    pub(crate) mla_attn_prefill: PipelineBundle,
    pub(crate) inkling_attn_split: PipelineBundle,
    pub(crate) inkling_attn_split_rows: PipelineBundle,
    pub(crate) inkling_attn_merge: PipelineBundle,
    /// mla_attn_prefill.comp -DFDOT2 (when VK_VALVE_shader_mixed_float_dot_product is present).
    pub(crate) mla_attn_prefill_f2: Option<PipelineBundle>,
    /// Unabsorbed MLA prefill attention (mla_mha_prefill.comp), with the query rows per workgroup;
    /// `None` with `OCAK_ATTN_QREG=0` and no mixed-float dot.
    pub(crate) mla_mha_prefill: Option<(PipelineBundle, u32)>,
    /// Unabsorbed MLA prefill attention for nope=192, value=256 (GLM-4.7-Flash / DeepSeek2 256/256).
    pub(crate) mla_mha_prefill_256: Option<(PipelineBundle, u32)>,
    pub(crate) mla_unpack_latent: PipelineBundle,
    pub(crate) attention_prefill_128: PipelineBundle,
    /// Shared-memory build for head_dim 129..=256, sized to the device's shared memory, and its query rows per
    /// workgroup.
    pub(crate) attention_prefill_256: PipelineBundle,
    pub(crate) attention_prefill_256_rows: u32,
    /// Shared-memory build for head_dim 257..=512; `None` when the device has too little.
    pub(crate) attention_prefill_512: Option<PipelineBundle>,
    pub(crate) attention_prefill_128_f2: Option<PipelineBundle>,
    pub(crate) attention_prefill_256_f2: Option<PipelineBundle>,
    /// Query rows, softmax and P in registers (`QREG`), for exactly this head_dim, with the query rows per workgroup.
    pub(crate) attention_prefill_q: Vec<(u32, PipelineBundle, u32)>,
    /// Without shared memory, several query rows per lane (`attention_prefill_rows.comp`): used before the builds above
    /// when the heads that share a KV head fit its rows. Empty unless `attn_rows` (see `context.rs`).
    pub(crate) attention_prefill_rows: Vec<(u32, PipelineBundle, u32)>,
    /// The same with 8 rows, for one or a few tokens (`Recorder::attention_tokens`).
    pub(crate) attention_prefill_few: Vec<(u32, PipelineBundle, u32)>,
    /// The `attention_prefill_q` build for contexts of up to `PREFILL_SHORT_KEYS` tokens.
    pub(crate) attention_prefill_short: Option<(u32, PipelineBundle, u32)>,
    /// Prefill attention on the matrix units (`coopmat_attn`), `None` unless that path is on.
    pub(crate) attention_prefill_cm: Option<PipelineBundle>,
    pub(crate) argmax: PipelineBundle,
    pub(crate) sum_splits: PipelineBundle,
    pub(crate) quant_q8: PipelineBundle,
    /// Integer-dot tiled matmuls, indexed by qmmq_index.
    pub(crate) qmmq: Vec<PipelineBundle>,
    /// The builds `select::qmm_build` picks from besides `qmmq`: with the accumulating instruction, indexed by
    /// qmmq_acc_index, and the same with one workgroup per compute unit (Q8_0 only). None unless `qmm_cus` is known.
    pub(crate) qmmq_acc: Vec<PipelineBundle>,
    pub(crate) qmmq_acc1_q8_0: Option<PipelineBundle>,
    /// The same with the smaller tile, for short prompts. Empty where `qmmq` has it already.
    pub(crate) qmmq_short: Vec<PipelineBundle>,
    /// The same on the matrix units (`coopmat`), empty unless that path is on.
    pub(crate) qmmqcm: Vec<PipelineBundle>,
    /// Grouped (MoE) ones.
    pub(crate) qmmqgcm: Vec<PipelineBundle>,
    /// qmm_q8 -DACT256 (same order as qmmq) and its 256-group quantizer (OCAK_PREFILL_Q256).
    pub(crate) qmmq256: Vec<PipelineBundle>,
    pub(crate) quant_q8_256: PipelineBundle,
    /// Activation packer for experimental `qmv_p16` (`pack_f16.comp`); built only when `OCAK_QMV_P16=1`.
    pub(crate) pack_f16: Option<PipelineBundle>,
    /// Experimental packed-fp16 small-batch matvec (`qmv_p16.comp`, 1..8 tokens); empty unless `OCAK_QMV_P16=1`.
    pub(crate) qmv_p16: Vec<PipelineBundle>,
    /// Fused swiglu+quantize for the grouped down projection (OCAK_SWIGLU_FUSE=1).
    pub(crate) quant_swiglu_q8: PipelineBundle,
    /// Integer-dot small-batch matvecs, indexed by qmmq_index.
    pub(crate) qmvq: Vec<PipelineBundle>,
    /// The same for several tokens, 4 rows per subgroup (`qmv_q8r.comp`); by `qmvqr_index`. Empty where they are not used.
    pub(crate) qmvqr: Vec<PipelineBundle>,
    /// Low-register `qmvqr` (`MAXB=5`, `RT=2`) for Q4_K/Q5_K/Q6_K/Q8_0 (indices 0..4), see `select::two_row_tiles`.
    pub(crate) qmvqr5r2c: Vec<PipelineBundle>,
    /// `qmvqr` for 9 to 16 tokens.
    pub(crate) qmvqr16: Vec<PipelineBundle>,
    /// Routed-expert integer-dot matvecs (`-DID`), in `qmv_id_batch` order.
    pub(crate) qmvqi: Vec<PipelineBundle>,
    /// Deduplicated batched routed-expert integer-dot matvecs (Q4_K, IQ4_XS, Q6_K, Q8_0).
    pub(crate) qmvqid: Vec<PipelineBundle>,
    /// Fused routed-expert down projection + routing-weight sum (`OCAK_VK_DOWN_SUM=1`).
    pub(crate) qmv_id_down_sum_q4_k: Option<PipelineBundle>,
    /// High-bandwidth Wave32 BF16 matvec (`OCAK_BF16_V2=1`).
    pub(crate) qmv_bf16_v2: Option<PipelineBundle>,
    /// Grouped (MoE) integer-dot matmuls, indexed by qmmq_index.
    pub(crate) qmmqg: Vec<PipelineBundle>,
}

impl Pipelines {
    pub(crate) unsafe fn destroy(&self, dev: &Device) {
        for p in [
            &self.rms_norm,
            &self.rms_norm_quant,
            &self.add_rms_norm_quant,
            &self.add_rms_norm,
            &self.add,
            &self.add_scaled,
            &self.copy,
            &self.copy_v4,
            &self.swiglu,
            &self.swiglu_oai,
            &self.add_bias_id,
            &self.geglu,
            &self.geglu_erf,
            &self.scale,
            &self.ple_combine,
            &self.softcap,
            &self.geglu_split,
            &self.attention_wide,
            &self.attention_split_wide,
            &self.situ,
            &self.rope,
            &self.kv_write,
            &self.attention,
            &self.attention_split,
            &self.attention_split_gqa4,
            &self.attention_split_gqa4_n1,
            &self.attention_split_gqa8,
            &self.attention_split_gqa4_wide,
            &self.attention_split_gqa4_pair,
            &self.attention_split_gqa4_pair_n1,
            &self.attention_merge,
            &self.embed,
            &self.qmv_f32,
            &self.qmv_f32_wg,
            &self.qmv_f16,
            &self.qmv_f16_wg,
            &self.qmv_bf16,
            &self.qmv_bf16_wg,
            &self.qmv_q8_0,
            &self.qmv_q4_0,
            &self.qmv_q5_0,
            &self.qmv_q5_1,
            &self.qmv_q4_k,
            &self.qmv_q5_k,
            &self.qmv_q6_k,
            &self.qmv_q2_k,
            &self.qmv_q3_k,
            &self.rms_norm_heads,
            &self.shortconv_step,
            &self.shortconv_step_snap,
            &self.ssm_conv_silu,
            &self.ssm_conv_silu_d3,
            &self.mamba2_conv,
            &self.mamba2_scan,
            &self.mamba2_scan_tok,
            &self.deltanet_step,
            &self.deltanet_step_128,
            &self.deltanet_chunk_128,
            &self.deltanet_step_tok,
            &self.gdp_step,
            &self.gdp_step_kh,
            &self.ssm_conv_silu_sec,
            &self.loop_norm,
            &self.loop_entry,
            &self.loop_exit,
            &self.relu2_clamp,
            &self.hc3_read,
            &self.hc3_write,
            &self.gated_rms_norm,
            &self.gated_rms_norm_sig,
            &self.hc_lo,
            &self.hc_gate_mix,
            &self.two_streams,
            &self.helmert_streams,
            &self.gated_norm,
            &self.token_prob,
            &self.glu_limited,
            &self.gdp_step_vd,
            &self.hc_gate_mix_quant,
            &self.ple_gate,
            &self.ple_conv,
            &self.hc_combine,
            &self.hc_combine4,
            &self.hc_combine_add,
            &self.hc_combine_add4,
            &self.idx_pool,
            &self.idx_pool_f16,
            &self.idx_topk,
            &self.idx_score,
            &self.idx_score4,
            &self.idx_score_f16,
            &self.idx_score4_f16,
            &self.idx_score_signed,
            &self.idx_score4_signed,
            &self.idx_topk_signed,
            &self.rba_resolve,
            &self.rba_admit,
            &self.layernorm_rows_f16,
            &self.split_qg,
            &self.mul_sigmoid,
            &self.mul_head_sigmoid,
            &self.rope_ext,
            &self.rope_imrope,
            &self.rope_mrope,
            &self.rope_imrope_batch,
            &self.rope_mrope_batch,
            &self.layernorm_rows,
            &self.bias_act,
            &self.rope_vision,
            &self.rope_vision_g4,
            &self.clamp,
            &self.mul_cols_act,
            &self.audio_local_attn,
            &self.attention_one,
            &self.attention_one_wide,
            &self.glu_dwconv,
            &self.conv2d_s2,
            &self.conv2d_flat,
            &self.conformer_conv,
            &self.qk_norm_rope,
            &self.cca_mix,
            &self.cca_state,
            &self.zaya_route,
            &self.canvas_sample,
            &self.embed_soft,
            &self.scaled_residual_norm,
            &self.swiglu_split,
            &self.attention_rel_128,
            &self.attention_bidir_128,
            &self.attention_bidir_160,
            &self.attention_bidir_64,
            &self.attention_chunk50_64,
            &self.attention_bidir_72,
            &self.attention_bidir_80,
            &self.attention_bidir_96,
            &self.dflash2_conv,
            &self.dflash_attn,
            &self.dflash_topk16,
            &self.qmv_iq2_xxs,
            &self.qmv_iq2_xs,
            &self.qmv_iq2_s,
            &self.qmv_iq3_xxs,
            &self.qmv_iq3_s,
            &self.qmv_iq1_s,
            &self.qmv_iq1_m,
            &self.qmv_iq4_nl,
            &self.qmv_iq4_xs,
            &self.qmv_nvfp4,
            &self.qmv_ptq1_0,
            &self.hadamard,
            &self.hc_sinkhorn,
            &self.hc_mix,
            &self.rope_yarn_mla,
            &self.mla_attn,
            &self.mla_attn_row,
            &self.mla_unpack_latent,
            &self.moe_topk,
            &self.moe_topk_groups,
            &self.moe_topk_softmax,
            &self.qmv_nvfp4_id,
            &self.qmv_q4_k_id,
            &self.situ_id,
            &self.add_scaled_id,
            &self.add_scaled_id4,
            &self.add_scaled_exp_id,
            &self.inkling_mix,
            &self.inkling_ctrl,
            &self.inkling_conv,
            &self.inkling_conv_log,
            &self.hist_back,
            &self.tap_mix,
            &self.top_prob,
            &self.add_scaled_rows,
            &self.inkling_attn,
            &self.argmax,
        ]
        .into_iter()
        .chain(self.qmmt.iter())
        .chain(self.qmmg.iter())
        .chain(self.qmvm.iter())
        .chain(self.qmvi.iter())
        .chain(self.qmmq.iter())
        .chain(self.qmmq_acc.iter())
        .chain(self.qmmq_acc1_q8_0.iter())
        .chain(self.qmmq_short.iter())
        .chain(self.qmmqcm.iter())
        .chain(self.qmmqgcm.iter())
        .chain(self.qmmq256.iter())
        .chain(self.qmvq.iter())
        .chain(self.pack_f16.iter())
        .chain(self.qmv_p16.iter())
        .chain(self.qmvqr.iter())
        .chain(self.qmvqr5r2c.iter())
        .chain(self.qmvqr16.iter())
        .chain(self.qmvqi.iter())
        .chain(self.qmvqid.iter())
        .chain(self.qmv_id_down_sum_q4_k.iter())
        .chain(self.qmv_bf16_v2.iter())
        .chain(self.attn_sparse.iter())
        .chain(self.attn_sparse_rba.iter())
        .chain(self.attention_prefill_128_f2.iter())
        .chain(self.mla_attn_prefill_f2.iter())
        .chain(self.mla_mha_prefill.iter().map(|(p, _)| p))
        .chain(self.mla_mha_prefill_256.iter().map(|(p, _)| p))
        .chain(self.inkling_attn_prefill_f2.iter())
        .chain(self.attention_prefill_256_f2.iter())
        .chain(self.attention_prefill_512.iter())
        .chain(self.attention_prefill_q.iter().map(|(_, p, _)| p))
        .chain(self.attention_prefill_rows.iter().map(|(_, p, _)| p))
        .chain(self.attention_prefill_few.iter().map(|(_, p, _)| p))
        .chain(self.attention_prefill_short.iter().map(|(_, p, _)| p))
        .chain(self.attention_prefill_cm.iter())
        .chain(self.qmmqg.iter())
        .chain(std::iter::once(&self.quant_swiglu_q8))
        .chain([
            &self.moe_group,
            &self.moe_cache_resolve,
            &self.moe_cache_fill,
            &self.moe_stage_listed,
            &self.inkling_kv_store,
            &self.inkling_attn_batch,
            &self.inkling_attn_prefill,
            &self.mla_attn_prefill,
            &self.inkling_attn_split,
            &self.inkling_attn_split_rows,
            &self.inkling_attn_merge,
            &self.attention_prefill_128,
            &self.attention_prefill_256,
            &self.quant_q8,
            &self.quant_q8_256,
            &self.sum_splits,
        ]) {
            dev.destroy_pipeline(p.pipeline, None);
            dev.destroy_pipeline_layout(p.layout, None);
            dev.destroy_descriptor_set_layout(p.ds_layout, None);
        }
    }
}

/// Which compute pipelines get `requiredSubgroupSize = 32` (see `VkContext::new`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sg32Policy {
    None,
    /// `attn_sparse`, which needs it for its once-per-wave lookups (-14%).
    SparseAttn,
    /// Also the dense int8 prefill matmuls (`select::pin_dense_matmuls`).
    DenseMatmuls,
    All,
    /// All but the tiled matmuls (`qmm*`), for which the driver picks a width.
    AllButMatmuls,
}

pub(crate) fn build_pipeline(
    dev: &Device,
    spv_bytes: &[u8],
    name: &'static str,
    n_bindings: u32,
    push_size: u32,
    use_push_desc: bool,
    required_sg: u32,
    full_sg: bool,
    cache: vk::PipelineCache,
) -> Result<PipelineBundle, VkError> {
    assert_eq!(spv_bytes.len() % 4, 0);
    let code: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    unsafe {
        let sm = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..n_bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let ds_flags = if use_push_desc {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let ds_layout = dev
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().flags(ds_flags).bindings(&bindings),
                None,
            )
            .inspect_err(|_| dev.destroy_shader_module(sm, None))?;
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_size)];
        let set_layouts = [ds_layout];
        let layout = dev
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&pc_range),
                None,
            )
            .inspect_err(|_| {
                dev.destroy_descriptor_set_layout(ds_layout, None);
                dev.destroy_shader_module(sm, None);
            })?;
        let entry = CString::new("main").unwrap();
        let mut sg_req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(required_sg);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(sm)
            .name(&entry);
        if required_sg != 0 {
            stage = stage.push_next(&mut sg_req);
        }
        if full_sg {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = dev.create_compute_pipelines(cache, &ci, None).map_err(|(_, e)| {
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_descriptor_set_layout(ds_layout, None);
            dev.destroy_shader_module(sm, None);
            VkError::Vk(e)
        })?[0];
        dev.destroy_shader_module(sm, None);
        Ok(PipelineBundle {
            name,
            layout,
            ds_layout,
            pipeline,
        })
    }
}

impl Pipelines {
    /// Builds every compute pipeline (the `_f2` variants only with the VALVE mixed-float dot).
    pub(crate) unsafe fn create(
        device: &Device,
        use_push_desc: bool,
        has_mixed_dot: bool,
        shared_max: u32,
        qreg: AttnQreg,
        sg: Sg32Policy,
        use_tn16: bool,
        qmm_acc: bool,
        pack16: bool,
        dn16: bool,
        dn16_pin: bool,
        attn16: AttnSg16,
        attn16_pin: bool,
        row_tiles: bool,
        qmv_p16: bool,
        coopmat: Option<u32>,
        coopmat_attn: bool,
        attn_rows: bool,
        has_fp16: bool,
        cache: vk::PipelineCache,
    ) -> Result<Self, VkError> {
        // The packed fp16 build of a module on AMD, where it was measured (GCN 5: up to 3.5x, RDNA2: 1.02-1.3x per prompt).
        macro_rules! pack16_spv {
            ($n:literal) => {
                if pack16 {
                    &include_bytes!(concat!(env!("OUT_DIR"), "/", $n, "_p16.spv"))[..]
                } else {
                    &include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv"))[..]
                }
            };
        }
        macro_rules! qmm_spv {
            ($tn8:literal, $tn16:literal) => {
                if use_tn16 {
                    include_bytes!(concat!(env!("OUT_DIR"), $tn16))
                } else {
                    include_bytes!(concat!(env!("OUT_DIR"), $tn8))
                }
            };
        }
        let bp_sg32 = |spv: &[u8], name: &'static str, nb: u32, pc: u32| {
            let req = if sg != Sg32Policy::None { 32 } else { 0 };
            build_pipeline(device, spv, name, nb, pc, use_push_desc, req, false, cache)
        };
        let bp = |spv: &[u8], name: &'static str, nb: u32, pc: u32| {
            let sg32 = match sg {
                Sg32Policy::All => true,
                // They have no subgroup operations, so any width gives the same result.
                Sg32Policy::AllButMatmuls => !name.starts_with("qmm"),
                // Not the grouped MoE matmuls (qmmqg_*): 1-2% slower in 32 lanes (Xing / Inkling prefill).
                Sg32Policy::DenseMatmuls => name.starts_with("attn_sparse") || (name.starts_with("qmmq") && !name.starts_with("qmmqg")),
                Sg32Policy::SparseAttn => name.starts_with("attn_sparse"),
                Sg32Policy::None => false,
            };
            build_pipeline(device, spv, name, nb, pc, use_push_desc, if sg32 { 32 } else { 0 }, false, cache)
        };
        macro_rules! qmmq_set {
            ($file:literal $name:literal: $($fmt:literal)*) => {
                vec![$(bp(include_bytes!(concat!(env!("OUT_DIR"), $file, $fmt, ".spv")), concat!($name, $fmt), 5, 40)?),*]
            };
        }
        // DeltaNet kernels with `select::deltanet_sg16`: pinned to 16-lane subgroups where the driver allows it (Intel
        // Xe runs out of registers in them at SIMD32); all their reductions are 8- or 16-lane clusters then.
        let bp_dn = |spv: &[u8], name: &'static str, nb: u32, pc: u32| {
            let req = if dn16_pin {
                16
            } else if matches!(sg, Sg32Policy::All | Sg32Policy::AllButMatmuls) {
                32
            } else {
                0
            };
            build_pipeline(device, spv, name, nb, pc, use_push_desc, req, false, cache)
        };
        // Prompt attention with `select::attn_sg16`, likewise: every build it is used for reduces over 4 to 16 lanes.
        let bp_attn = |spv: &[u8], name: &'static str, nb: u32, pc: u32| {
            if attn16_pin {
                build_pipeline(device, spv, name, nb, pc, use_push_desc, 16, false, cache)
            } else {
                bp(spv, name, nb, pc)
            }
        };
        Ok(Pipelines {
            rms_norm: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm.spv")), "rms_norm", 3, 32)?,
            rms_norm_quant: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_quant.spv")),
                "rms_norm_quant",
                5,
                40,
            )?,
            add_rms_norm: bp(include_bytes!(concat!(env!("OUT_DIR"), "/add_rms_norm.spv")), "add_rms_norm", 4, 24)?,
            add_rms_norm_quant: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/add_rms_norm_quant.spv")),
                "add_rms_norm_quant",
                6,
                32,
            )?,
            add: bp(include_bytes!(concat!(env!("OUT_DIR"), "/add.spv")), "add", 2, 12)?,
            add_scaled: bp(include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled.spv")), "add_scaled", 2, 16)?,
            copy: bp(include_bytes!(concat!(env!("OUT_DIR"), "/copy.spv")), "copy", 2, 12)?,
            copy_v4: bp(include_bytes!(concat!(env!("OUT_DIR"), "/copy_v4.spv")), "copy_v4", 2, 12)?,
            swiglu: bp(include_bytes!(concat!(env!("OUT_DIR"), "/swiglu.spv")), "swiglu", 3, 16)?,
            swiglu_oai: bp(include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_oai.spv")), "swiglu_oai", 3, 24)?,
            add_bias_id: bp(include_bytes!(concat!(env!("OUT_DIR"), "/add_bias_id.spv")), "add_bias_id", 3, 12)?,
            geglu: bp(include_bytes!(concat!(env!("OUT_DIR"), "/geglu.spv")), "geglu", 3, 16)?,
            geglu_erf: bp(include_bytes!(concat!(env!("OUT_DIR"), "/geglu_erf.spv")), "geglu_erf", 3, 16)?,
            scale: bp(include_bytes!(concat!(env!("OUT_DIR"), "/scale.spv")), "scale", 1, 12)?,
            ple_combine: bp(include_bytes!(concat!(env!("OUT_DIR"), "/ple_combine.spv")), "ple_combine", 4, 28)?,
            softcap: bp(include_bytes!(concat!(env!("OUT_DIR"), "/softcap.spv")), "softcap", 1, 12)?,
            geglu_split: bp(include_bytes!(concat!(env!("OUT_DIR"), "/geglu_split.spv")), "geglu_split", 2, 8)?,
            attention_split_wide: bp(kv_spv!("attention_split_wide"), "attention_split_wide", 4, 44)?,
            attention_wide: bp(kv_spv!("attention_wide"), "attention_wide", 5, 48)?,
            situ: bp(include_bytes!(concat!(env!("OUT_DIR"), "/situ.spv")), "situ", 2, 24)?,
            rope: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rope.spv")), "rope", 2, 36)?,
            kv_write: bp(kv_spv!("kv_write"), "kv_write", 4, 28)?,
            attention: bp(kv_spv!("attention"), "attention", 5, 48)?,
            attention_split: bp(kv_spv!("attention_split"), "attention_split", 4, 44)?,
            attention_split_gqa4: bp(kv_spv!("attention_split_gqa4"), "attention_split_gqa4", 4, 44)?,
            attention_split_gqa4_n1: bp(kv_spv!("attention_split_gqa4_n1"), "attention_split_gqa4_n1", 4, 44)?,
            attention_split_gqa8: bp(kv_spv!("attention_split_gqa8"), "attention_split_gqa8", 4, 44)?,
            attention_split_gqa4_wide: bp(kv_spv!("attention_split_gqa4_wide"), "attention_split_gqa4_wide", 4, 44)?,
            attention_split_gqa4_pair: bp(kv_spv!("attention_split_gqa4_pair"), "attention_split_gqa4_pair", 4, 44)?,
            attention_split_gqa4_pair_n1: bp(kv_spv!("attention_split_gqa4_pair_n1"), "attention_split_gqa4_pair_n1", 4, 44)?,
            attention_merge: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_merge.spv")),
                "attention_merge",
                3,
                20,
            )?,
            embed: bp(include_bytes!(concat!(env!("OUT_DIR"), "/embed.spv")), "embed", 4, 24)?,
            qmv_f32: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_f32.spv")), "qmv_f32", 3, 24)?,
            qmv_f32_wg: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_f32_wg.spv")), "qmv_f32_wg", 3, 28)?,
            qmv_f16: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_f16.spv")), "qmv_f16", 3, 24)?,
            qmv_f16_wg: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_f16_wg.spv")), "qmv_f16_wg", 3, 28)?,
            qmv_bf16: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_bf16.spv")), "qmv_bf16", 3, 24)?,
            qmv_bf16_wg: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_bf16_wg.spv")), "qmv_bf16_wg", 3, 28)?,
            qmv_q8_0: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q8_0.spv")), "qmv_q8_0", 3, 24)?,
            qmv_q4_0: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q4_0.spv")), "qmv_q4_0", 3, 24)?,
            qmv_q5_0: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q5_0.spv")), "qmv_q5_0", 3, 24)?,
            qmv_q5_1: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q5_1.spv")), "qmv_q5_1", 3, 24)?,
            qmv_q4_k: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q4_k.spv")), "qmv_q4_k", 3, 24)?,
            qmv_q5_k: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q5_k.spv")), "qmv_q5_k", 3, 24)?,
            qmv_q6_k: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q6_k.spv")), "qmv_q6_k", 3, 24)?,
            qmv_q2_k: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q2_k.spv")), "qmv_q2_k", 3, 24)?,
            qmv_q3_k: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q3_k.spv")), "qmv_q3_k", 3, 24)?,
            rms_norm_heads: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_heads.spv")),
                "rms_norm_heads",
                2,
                16,
            )?,
            shortconv_step: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/shortconv_step.spv")),
                "shortconv_step",
                4,
                12,
            )?,
            shortconv_step_snap: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/shortconv_step_snap.spv")),
                "shortconv_step_snap",
                5,
                12,
            )?,
            ssm_conv_silu: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/ssm_conv_silu.spv")),
                "ssm_conv_silu",
                5,
                20,
            )?,
            ssm_conv_silu_d3: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/ssm_conv_silu_d3.spv")),
                "ssm_conv_silu_d3",
                5,
                20,
            )?,
            mamba2_conv: bp(include_bytes!(concat!(env!("OUT_DIR"), "/mamba2_conv.spv")), "mamba2_conv", 6, 28)?,
            mamba2_scan: bp(include_bytes!(concat!(env!("OUT_DIR"), "/mamba2_scan.spv")), "mamba2_scan", 7, 32)?,
            mamba2_scan_tok: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/mamba2_scan_tok.spv")),
                "mamba2_scan_tok",
                8,
                40,
            )?,
            deltanet_step: bp_dn(
                include_bytes!(concat!(env!("OUT_DIR"), "/deltanet_step.spv")),
                "deltanet_step",
                7,
                20,
            )?,
            deltanet_step_128: bp_dn(
                include_bytes!(concat!(env!("OUT_DIR"), "/deltanet_step_128.spv")),
                "deltanet_step_128",
                7,
                20,
            )?,
            deltanet_chunk_128: bp_dn(
                include_bytes!(concat!(env!("OUT_DIR"), "/deltanet_chunk_128.spv")),
                "deltanet_chunk_128",
                7,
                20,
            )?,
            deltanet_step_tok: bp_dn(
                if dn16 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/deltanet_step_tok16.spv"))
                } else {
                    include_bytes!(concat!(env!("OUT_DIR"), "/deltanet_step_tok.spv"))
                },
                "deltanet_step_tok",
                8,
                28,
            )?,
            deltanet_tok_rows: if dn16 { 16 } else { 8 },
            gdp_step: bp(include_bytes!(concat!(env!("OUT_DIR"), "/gdp_step.spv")), "gdp_step", 7, 32)?,
            gdp_step_kh: bp(include_bytes!(concat!(env!("OUT_DIR"), "/gdp_step_kh.spv")), "gdp_step_kh", 7, 36)?,
            ssm_conv_silu_sec: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/ssm_conv_silu_sec.spv")),
                "ssm_conv_silu_sec",
                5,
                28,
            )?,
            loop_norm: bp(include_bytes!(concat!(env!("OUT_DIR"), "/loop_norm.spv")), "loop_norm", 6, 24)?,
            loop_entry: bp(include_bytes!(concat!(env!("OUT_DIR"), "/loop_entry.spv")), "loop_entry", 7, 12)?,
            loop_exit: bp(include_bytes!(concat!(env!("OUT_DIR"), "/loop_exit.spv")), "loop_exit", 7, 4)?,
            relu2_clamp: bp(include_bytes!(concat!(env!("OUT_DIR"), "/relu2_clamp.spv")), "relu2_clamp", 2, 16)?,
            hc3_read: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc3_read.spv")), "hc3_read", 2, 20)?,
            hc3_write: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc3_write.spv")), "hc3_write", 2, 56)?,
            gated_rms_norm_sig: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/gated_rms_norm_sig.spv")),
                "gated_rms_norm_sig",
                4,
                12,
            )?,
            hc_lo: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc_lo.spv")), "hc_lo", 3, 12)?,
            helmert_streams: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/helmert_streams.spv")),
                "helmert_streams",
                6,
                16,
            )?,
            gated_norm: bp(include_bytes!(concat!(env!("OUT_DIR"), "/gated_norm.spv")), "gated_norm", 5, 28)?,
            token_prob: bp(include_bytes!(concat!(env!("OUT_DIR"), "/token_prob.spv")), "token_prob", 3, 28)?,
            glu_limited: bp(include_bytes!(concat!(env!("OUT_DIR"), "/glu_limited.spv")), "glu_limited", 3, 12)?,
            gdp_step_vd: bp(include_bytes!(concat!(env!("OUT_DIR"), "/gdp_step_vd.spv")), "gdp_step_vd", 8, 32)?,
            two_streams: bp(include_bytes!(concat!(env!("OUT_DIR"), "/two_streams.spv")), "two_streams", 6, 16)?,
            hc_gate_mix: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc_gate_mix.spv")), "hc_gate_mix", 3, 8)?,
            hc_gate_mix_quant: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/hc_gate_mix_quant.spv")),
                "hc_gate_mix_quant",
                5,
                16,
            )?,
            ple_gate: bp(include_bytes!(concat!(env!("OUT_DIR"), "/ple_gate.spv")), "ple_gate", 4, 8)?,
            ple_conv: bp(include_bytes!(concat!(env!("OUT_DIR"), "/ple_conv.spv")), "ple_conv", 5, 16)?,
            hc_combine: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc_combine.spv")), "hc_combine", 3, 8)?,
            hc_combine4: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc_combine4.spv")), "hc_combine4", 3, 8)?,
            hc_combine_add: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/hc_combine_add.spv")),
                "hc_combine_add",
                4,
                8,
            )?,
            hc_combine_add4: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/hc_combine_add4.spv")),
                "hc_combine_add4",
                4,
                8,
            )?,
            idx_pool: bp(include_bytes!(concat!(env!("OUT_DIR"), "/idx_pool.spv")), "idx_pool", 4, 40)?,
            idx_pool_f16: bp(include_bytes!(concat!(env!("OUT_DIR"), "/idx_pool_f16.spv")), "idx_pool_f16", 4, 40)?,
            idx_topk: bp(include_bytes!(concat!(env!("OUT_DIR"), "/idx_topk.spv")), "idx_topk", 5, 32)?,
            idx_score: bp(include_bytes!(concat!(env!("OUT_DIR"), "/idx_score.spv")), "idx_score", 5, 32)?,
            idx_score4: bp(include_bytes!(concat!(env!("OUT_DIR"), "/idx_score4.spv")), "idx_score4", 5, 32)?,
            idx_score_f16: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/idx_score_f16.spv")),
                "idx_score_f16",
                5,
                32,
            )?,
            idx_score4_f16: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/idx_score4_f16.spv")),
                "idx_score4_f16",
                5,
                32,
            )?,
            idx_score_signed: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/idx_score_signed.spv")),
                "idx_score_signed",
                5,
                32,
            )?,
            idx_score4_signed: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/idx_score4_signed.spv")),
                "idx_score4_signed",
                5,
                32,
            )?,
            idx_topk_signed: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/idx_topk_signed.spv")),
                "idx_topk_signed",
                5,
                32,
            )?,
            rba_resolve: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rba_resolve.spv")), "rba_resolve", 5, 40)?,
            rba_admit: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rba_admit.spv")), "rba_admit", 3, 20)?,
            layernorm_rows_f16: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/layernorm_rows_f16.spv")),
                "layernorm_rows_f16",
                4,
                16,
            )?,
            attn_sparse: if !has_fp16 {
                None
            } else if has_mixed_dot {
                Some(bp(kv_spv!("attn_sparse_f2"), "attn_sparse", 7, 44)?)
            } else {
                Some(bp(kv_spv!("attn_sparse"), "attn_sparse", 7, 44)?)
            },
            attn_sparse_rba: if !has_fp16 {
                None
            } else if has_mixed_dot {
                Some(bp(kv_spv!("attn_sparse_rba_f2"), "attn_sparse_rba", 8, 44)?)
            } else {
                Some(bp(kv_spv!("attn_sparse_rba"), "attn_sparse_rba", 8, 44)?)
            },
            gated_rms_norm: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/gated_rms_norm.spv")),
                "gated_rms_norm",
                4,
                12,
            )?,
            split_qg: bp(include_bytes!(concat!(env!("OUT_DIR"), "/split_qg.spv")), "split_qg", 3, 8)?,
            mul_sigmoid: bp(include_bytes!(concat!(env!("OUT_DIR"), "/mul_sigmoid.spv")), "mul_sigmoid", 2, 4)?,
            mul_head_sigmoid: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/mul_head_sigmoid.spv")),
                "mul_head_sigmoid",
                2,
                8,
            )?,
            rope_ext: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rope_ext.spv")), "rope_ext", 3, 40)?,
            rope_imrope: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rope_imrope.spv")), "rope_imrope", 2, 60)?,
            rope_mrope: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rope_mrope.spv")), "rope_mrope", 2, 60)?,
            rope_imrope_batch: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/rope_imrope_batch.spv")),
                "rope_imrope_batch",
                3,
                44,
            )?,
            rope_mrope_batch: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/rope_mrope_batch.spv")),
                "rope_mrope_batch",
                3,
                44,
            )?,
            layernorm_rows: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/layernorm_rows.spv")),
                "layernorm_rows",
                4,
                16,
            )?,
            bias_act: bp(include_bytes!(concat!(env!("OUT_DIR"), "/bias_act.spv")), "bias_act", 2, 16)?,
            rope_vision: bp(include_bytes!(concat!(env!("OUT_DIR"), "/rope_vision.spv")), "rope_vision", 2, 16)?,
            rope_vision_g4: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/rope_vision_g4.spv")),
                "rope_vision_g4",
                2,
                24,
            )?,
            clamp: bp(include_bytes!(concat!(env!("OUT_DIR"), "/clamp.spv")), "clamp", 1, 16)?,
            mul_cols_act: bp(include_bytes!(concat!(env!("OUT_DIR"), "/mul_cols_act.spv")), "mul_cols_act", 2, 24)?,
            attention_one: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_one.spv")),
                "attention_one",
                4,
                16,
            )?,
            audio_local_attn: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/audio_local_attn.spv")),
                "audio_local_attn",
                5,
                16,
            )?,
            attention_one_wide: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_one_wide.spv")),
                "attention_one_wide",
                4,
                20,
            )?,
            glu_dwconv: bp(include_bytes!(concat!(env!("OUT_DIR"), "/glu_dwconv.spv")), "glu_dwconv", 3, 12)?,
            conformer_conv: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/conformer_conv.spv")),
                "conformer_conv",
                4,
                12,
            )?,
            cca_mix: bp(include_bytes!(concat!(env!("OUT_DIR"), "/cca_mix.spv")), "cca_mix", 4, 40)?,
            cca_state: bp(include_bytes!(concat!(env!("OUT_DIR"), "/cca_state.spv")), "cca_state", 3, 32)?,
            zaya_route: bp(include_bytes!(concat!(env!("OUT_DIR"), "/zaya_route.spv")), "zaya_route", 4, 12)?,
            canvas_sample: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/canvas_sample.spv")),
                "canvas_sample",
                3,
                16,
            )?,
            embed_soft: bp(include_bytes!(concat!(env!("OUT_DIR"), "/embed_soft.spv")), "embed_soft", 5, 20)?,
            scaled_residual_norm: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/scaled_residual_norm.spv")),
                "scaled_residual_norm",
                5,
                24,
            )?,
            swiglu_split: bp(include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_split.spv")), "swiglu_split", 2, 8)?,
            qk_norm_rope: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qk_norm_rope.spv")), "qk_norm_rope", 2, 28)?,
            attention_rel_128: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_rel_128.spv")),
                "attention_rel_128",
                4,
                12,
            )?,
            attention_bidir_128: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_128.spv")),
                "attention_bidir_128",
                2,
                12,
            )?,
            attention_bidir_160: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_160.spv")),
                "attention_bidir_160",
                2,
                12,
            )?,
            conv2d_s2: bp(include_bytes!(concat!(env!("OUT_DIR"), "/conv2d_s2.spv")), "conv2d_s2", 5, 20)?,
            conv2d_flat: bp(include_bytes!(concat!(env!("OUT_DIR"), "/conv2d_flat.spv")), "conv2d_flat", 3, 20)?,
            attention_bidir_64: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_64.spv")),
                "attention_bidir_64",
                2,
                36,
            )?,
            attention_chunk50_64: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_chunk50_64.spv")),
                "attention_chunk50_64",
                2,
                36,
            )?,
            attention_bidir_72: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_72.spv")),
                "attention_bidir_72",
                2,
                36,
            )?,
            attention_bidir_80: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_80.spv")),
                "attention_bidir_80",
                2,
                36,
            )?,
            attention_bidir_96: if shared_max >= BIDIR_96_SHARED {
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_96.spv")),
                    "attention_bidir_96",
                    2,
                    36,
                )?
            } else {
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/attention_bidir_96_32k.spv")),
                    "attention_bidir_96_32k",
                    2,
                    36,
                )?
            },
            dflash2_conv: bp(include_bytes!(concat!(env!("OUT_DIR"), "/dflash2_conv.spv")), "dflash2_conv", 4, 24)?,
            dflash_attn: bp(include_bytes!(concat!(env!("OUT_DIR"), "/dflash_attn.spv")), "dflash_attn", 6, 32)?,
            dflash_topk16: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/dflash_topk16.spv")),
                "dflash_topk16",
                3,
                12,
            )?,
            qmv_iq2_xxs: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq2_xxs.spv")), "qmv_iq2_xxs", 4, 24)?,
            qmv_iq2_xs: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq2_xs.spv")), "qmv_iq2_xs", 4, 24)?,
            qmv_iq2_s: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq2_s.spv")), "qmv_iq2_s", 4, 24)?,
            qmv_iq3_xxs: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq3_xxs.spv")), "qmv_iq3_xxs", 4, 24)?,
            qmv_iq3_s: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq3_s.spv")), "qmv_iq3_s", 4, 24)?,
            qmv_iq1_s: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq1_s.spv")), "qmv_iq1_s", 4, 24)?,
            qmv_iq1_m: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq1_m.spv")), "qmv_iq1_m", 4, 24)?,
            qmv_iq4_nl: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq4_nl.spv")), "qmv_iq4_nl", 4, 24)?,
            qmv_iq4_xs: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_iq4_xs.spv")), "qmv_iq4_xs", 4, 24)?,
            qmv_nvfp4: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_nvfp4.spv")), "qmv_nvfp4", 3, 24)?,
            qmv_ptq1_0: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_ptq1_0.spv")), "qmv_ptq1_0", 3, 24)?,
            hadamard: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hadamard.spv")), "hadamard", 3, 36)?,
            hc_sinkhorn: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc_sinkhorn.spv")), "hc_sinkhorn", 3, 8)?,
            hc_mix: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hc_mix.spv")), "hc_mix", 4, 8)?,
            rope_yarn_mla: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/rope_yarn_mla.spv")),
                "rope_yarn_mla",
                3,
                48,
            )?,
            mla_attn: bp(include_bytes!(concat!(env!("OUT_DIR"), "/mla_attn.spv")), "mla_attn", 5, 40)?,
            mla_attn_row: bp(include_bytes!(concat!(env!("OUT_DIR"), "/mla_attn_row.spv")), "mla_attn_row", 5, 44)?,
            mla_unpack_latent: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/mla_unpack_latent.spv")),
                "mla_unpack_latent",
                2,
                8,
            )?,
            moe_topk_groups: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/moe_topk_groups.spv")),
                "moe_topk_groups",
                4,
                28,
            )?,
            moe_topk: bp(include_bytes!(concat!(env!("OUT_DIR"), "/moe_topk.spv")), "moe_topk", 4, 20)?,
            moe_topk_softmax: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/moe_topk_softmax.spv")),
                "moe_topk_softmax",
                4,
                28,
            )?,
            qmv_nvfp4_id: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_nvfp4_id.spv")), "qmv_nvfp4_id", 4, 32)?,
            qmv_q4_k_id: bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_q4_k_id.spv")), "qmv_q4_k_id", 4, 32)?,
            situ_id: bp(include_bytes!(concat!(env!("OUT_DIR"), "/situ_id.spv")), "situ_id", 4, 16)?,
            add_scaled_id: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled_id.spv")),
                "add_scaled_id",
                3,
                24,
            )?,
            add_scaled_id4: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled_id4.spv")),
                "add_scaled_id4",
                3,
                24,
            )?,
            add_scaled_exp_id: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled_exp_id.spv")),
                "add_scaled_exp_id",
                5,
                16,
            )?,
            inkling_mix: bp(include_bytes!(concat!(env!("OUT_DIR"), "/inkling_mix.spv")), "inkling_mix", 4, 28)?,
            inkling_ctrl: bp(include_bytes!(concat!(env!("OUT_DIR"), "/inkling_ctrl.spv")), "inkling_ctrl", 3, 16)?,
            inkling_conv_log: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/inkling_conv_log.spv")),
                "inkling_conv_log",
                6,
                56,
            )?,
            tap_mix: bp(include_bytes!(concat!(env!("OUT_DIR"), "/tap_mix.spv")), "tap_mix", 3, 16)?,
            top_prob: bp(include_bytes!(concat!(env!("OUT_DIR"), "/top_prob.spv")), "top_prob", 2, 12)?,
            add_scaled_rows: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled_rows.spv")),
                "add_scaled_rows",
                3,
                8,
            )?,
            hist_back: bp(include_bytes!(concat!(env!("OUT_DIR"), "/hist_back.spv")), "hist_back", 2, 16)?,
            inkling_conv: bp(include_bytes!(concat!(env!("OUT_DIR"), "/inkling_conv.spv")), "inkling_conv", 5, 48)?,
            inkling_attn: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn.spv")),
                "inkling_attn",
                12,
                72,
            )?,
            qmmt: if has_fp16 {
                vec![
                    bp(pack16_spv!("qmmt_q4_k"), "qmmt_q4_k", 4, 36)?,
                    bp(pack16_spv!("qmmt_q5_k"), "qmmt_q5_k", 4, 36)?,
                    bp(pack16_spv!("qmmt_q6_k"), "qmmt_q6_k", 4, 36)?,
                    bp(pack16_spv!("qmmt_q2_k"), "qmmt_q2_k", 4, 36)?,
                    bp(pack16_spv!("qmmt_q3_k"), "qmmt_q3_k", 4, 36)?,
                    bp(pack16_spv!("qmmt_q8_0"), "qmmt_q8_0", 4, 36)?,
                    bp(pack16_spv!("qmmt_q4_0"), "qmmt_q4_0", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_f16.spv")), "qmmt_f16", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_f32.spv")), "qmmt_f32", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq3_s"), "qmmt_iq3_s", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq3_xxs"), "qmmt_iq3_xxs", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq2_xs"), "qmmt_iq2_xs", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq2_s"), "qmmt_iq2_s", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq2_xxs"), "qmmt_iq2_xxs", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq1_s"), "qmmt_iq1_s", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq1_m"), "qmmt_iq1_m", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq4_xs"), "qmmt_iq4_xs", 4, 36)?,
                    bp(pack16_spv!("qmmt_iq4_nl"), "qmmt_iq4_nl", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_bf16.spv")), "qmmt_bf16", 4, 36)?,
                    bp(pack16_spv!("qmmt_nvfp4"), "qmmt_nvfp4", 4, 36)?,
                    bp(pack16_spv!("qmmt_ptq1_0"), "qmmt_ptq1_0", 4, 36)?,
                    bp(pack16_spv!("qmmt_q5_0"), "qmmt_q5_0", 4, 36)?,
                    bp(pack16_spv!("qmmt_q5_1"), "qmmt_q5_1", 4, 36)?,
                    bp(pack16_spv!("qmmt_mxfp4"), "qmmt_mxfp4", 4, 36)?,
                    bp(pack16_spv!("qmmt_q2_0"), "qmmt_q2_0", 4, 36)?,
                ]
            } else {
                vec![
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q4_k_f32s.spv")), "qmmt_q4_k", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q5_k_f32s.spv")), "qmmt_q5_k", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q6_k_f32s.spv")), "qmmt_q6_k", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q2_k_f32s.spv")), "qmmt_q2_k", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q3_k_f32s.spv")), "qmmt_q3_k", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q8_0_f32s.spv")), "qmmt_q8_0", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q4_0_f32s.spv")), "qmmt_q4_0", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_f16_f32s.spv")), "qmmt_f16", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_f32_f32s.spv")), "qmmt_f32", 4, 36)?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq3_s_f32s.spv")),
                        "qmmt_iq3_s",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq3_xxs_f32s.spv")),
                        "qmmt_iq3_xxs",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq2_xs_f32s.spv")),
                        "qmmt_iq2_xs",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq2_s_f32s.spv")),
                        "qmmt_iq2_s",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq2_xxs_f32s.spv")),
                        "qmmt_iq2_xxs",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq1_s_f32s.spv")),
                        "qmmt_iq1_s",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq1_m_f32s.spv")),
                        "qmmt_iq1_m",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq4_xs_f32s.spv")),
                        "qmmt_iq4_xs",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_iq4_nl_f32s.spv")),
                        "qmmt_iq4_nl",
                        4,
                        36,
                    )?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_bf16_f32s.spv")), "qmmt_bf16", 4, 36)?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_nvfp4_f32s.spv")),
                        "qmmt_nvfp4",
                        4,
                        36,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_ptq1_0_f32s.spv")),
                        "qmmt_ptq1_0",
                        4,
                        36,
                    )?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q5_0_f32s.spv")), "qmmt_q5_0", 4, 36)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q5_1_f32s.spv")), "qmmt_q5_1", 4, 36)?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_mxfp4_f32s.spv")),
                        "qmmt_mxfp4",
                        4,
                        36,
                    )?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmt_q2_0_f32s.spv")), "qmmt_q2_0", 4, 36)?,
                ]
            },
            qmmg: if has_fp16 {
                vec![
                    bp(pack16_spv!("qmmg_q4_k"), "qmmg_q4_k", 5, 52)?,
                    bp(pack16_spv!("qmmg_q5_k"), "qmmg_q5_k", 5, 52)?,
                    bp(pack16_spv!("qmmg_q6_k"), "qmmg_q6_k", 5, 52)?,
                    bp(pack16_spv!("qmmg_q2_k"), "qmmg_q2_k", 5, 52)?,
                    bp(pack16_spv!("qmmg_q3_k"), "qmmg_q3_k", 5, 52)?,
                    bp(pack16_spv!("qmmg_q8_0"), "qmmg_q8_0", 5, 52)?,
                    bp(pack16_spv!("qmmg_q4_0"), "qmmg_q4_0", 5, 52)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmg_f16.spv")), "qmmg_f16", 5, 52)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmg_f32.spv")), "qmmg_f32", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq3_s"), "qmmg_iq3_s", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq3_xxs"), "qmmg_iq3_xxs", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq2_xs"), "qmmg_iq2_xs", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq2_s"), "qmmg_iq2_s", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq2_xxs"), "qmmg_iq2_xxs", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq1_s"), "qmmg_iq1_s", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq1_m"), "qmmg_iq1_m", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq4_xs"), "qmmg_iq4_xs", 5, 52)?,
                    bp(pack16_spv!("qmmg_iq4_nl"), "qmmg_iq4_nl", 5, 52)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmg_bf16.spv")), "qmmg_bf16", 5, 52)?,
                    bp(pack16_spv!("qmmg_nvfp4"), "qmmg_nvfp4", 5, 52)?,
                    bp(pack16_spv!("qmmg_ptq1_0"), "qmmg_ptq1_0", 5, 52)?,
                    bp(pack16_spv!("qmmg_q5_0"), "qmmg_q5_0", 5, 52)?,
                    bp(pack16_spv!("qmmg_q5_1"), "qmmg_q5_1", 5, 52)?,
                    bp(pack16_spv!("qmmg_mxfp4"), "qmmg_mxfp4", 5, 52)?,
                    bp(pack16_spv!("qmmg_q2_0"), "qmmg_q2_0", 5, 52)?,
                ]
            } else {
                Vec::new()
            },
            qmvi: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q4_k.spv")), "qmvi_q4_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q5_k.spv")), "qmvi_q5_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q6_k.spv")), "qmvi_q6_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q2_k.spv")), "qmvi_q2_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q3_k.spv")), "qmvi_q3_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q8_0.spv")), "qmvi_q8_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q4_0.spv")), "qmvi_q4_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_f16.spv")), "qmvi_f16", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_f32.spv")), "qmvi_f32", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq3_s.spv")), "qmvi_iq3_s", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq3_xxs.spv")), "qmvi_iq3_xxs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq2_xs.spv")), "qmvi_iq2_xs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq2_s.spv")), "qmvi_iq2_s", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq2_xxs.spv")), "qmvi_iq2_xxs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq1_s.spv")), "qmvi_iq1_s", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq1_m.spv")), "qmvi_iq1_m", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq4_xs.spv")), "qmvi_iq4_xs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_iq4_nl.spv")), "qmvi_iq4_nl", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_bf16.spv")), "qmvi_bf16", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_nvfp4.spv")), "qmvi_nvfp4", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_ptq1_0.spv")), "qmvi_ptq1_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q5_0.spv")), "qmvi_q5_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q5_1.spv")), "qmvi_q5_1", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_mxfp4.spv")), "qmvi_mxfp4", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvi_q2_0.spv")), "qmvi_q2_0", 5, 32)?,
            ],
            qmvm: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q4_k.spv")), "qmvm_q4_k", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q5_k.spv")), "qmvm_q5_k", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q6_k.spv")), "qmvm_q6_k", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q2_k.spv")), "qmvm_q2_k", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q3_k.spv")), "qmvm_q3_k", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q8_0.spv")), "qmvm_q8_0", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q4_0.spv")), "qmvm_q4_0", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_f16.spv")), "qmvm_f16", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_f32.spv")), "qmvm_f32", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq3_s.spv")), "qmvm_iq3_s", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq3_xxs.spv")), "qmvm_iq3_xxs", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq2_xs.spv")), "qmvm_iq2_xs", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq2_s.spv")), "qmvm_iq2_s", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq2_xxs.spv")), "qmvm_iq2_xxs", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq1_s.spv")), "qmvm_iq1_s", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq1_m.spv")), "qmvm_iq1_m", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq4_xs.spv")), "qmvm_iq4_xs", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_iq4_nl.spv")), "qmvm_iq4_nl", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_bf16.spv")), "qmvm_bf16", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_nvfp4.spv")), "qmvm_nvfp4", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_ptq1_0.spv")), "qmvm_ptq1_0", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q5_0.spv")), "qmvm_q5_0", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q5_1.spv")), "qmvm_q5_1", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_mxfp4.spv")), "qmvm_mxfp4", 4, 28)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvm_q2_0.spv")), "qmvm_q2_0", 4, 28)?,
            ],
            moe_group: bp(include_bytes!(concat!(env!("OUT_DIR"), "/moe_group.spv")), "moe_group", 2, 12)?,
            moe_cache_resolve: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/moe_cache_resolve.spv")),
                "moe_cache_resolve",
                4,
                16,
            )?,
            moe_stage_listed: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/moe_stage_listed.spv")),
                "moe_stage_listed",
                5,
                12,
            )?,
            moe_cache_fill: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/moe_cache_fill.spv")),
                "moe_cache_fill",
                5,
                12,
            )?,
            inkling_kv_store: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/inkling_kv_store.spv")),
                "inkling_kv_store",
                4,
                44,
            )?,
            inkling_attn_batch: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_batch.spv")),
                "inkling_attn_batch",
                10,
                88,
            )?,
            mla_attn_prefill: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/mla_attn_prefill.spv")),
                "mla_attn_prefill",
                4,
                24,
            )?,
            inkling_attn_split: if shared_max >= INKLING_SPLIT_SHARED {
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_split.spv")),
                    "inkling_attn_split",
                    9,
                    68,
                )?
            } else {
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_split_32k.spv")),
                    "inkling_attn_split_32k",
                    9,
                    68,
                )?
            },
            inkling_attn_split_rows: if shared_max >= INKLING_SPLIT_SHARED {
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_split_rows.spv")),
                    "inkling_attn_split_rows",
                    9,
                    120,
                )?
            } else {
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_split_rows_32k.spv")),
                    "inkling_attn_split_rows_32k",
                    9,
                    120,
                )?
            },
            inkling_attn_merge: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_merge.spv")),
                "inkling_attn_merge",
                3,
                20,
            )?,
            mla_mha_prefill: {
                let build = match qreg {
                    _ if has_mixed_dot => Some((
                        &include_bytes!(concat!(env!("OUT_DIR"), "/mla_mha_prefill_f2.spv"))[..],
                        "mla_mha_prefill_f2",
                        64,
                    )),
                    AttnQreg::Off => None,
                    AttnQreg::Full => Some((
                        &include_bytes!(concat!(env!("OUT_DIR"), "/mla_mha_prefill.spv"))[..],
                        "mla_mha_prefill",
                        64,
                    )),
                    AttnQreg::Light => Some((
                        &include_bytes!(concat!(env!("OUT_DIR"), "/mla_mha_prefill_l.spv"))[..],
                        "mla_mha_prefill_l",
                        32,
                    )),
                };
                match build {
                    Some((spv, name, rows)) => Some((bp_attn(spv, name, 6, 28)?, rows)),
                    None => None,
                }
            },
            mla_mha_prefill_256: {
                let build = match qreg {
                    _ if has_mixed_dot => Some((
                        &include_bytes!(concat!(env!("OUT_DIR"), "/mla_mha_prefill_256_f2.spv"))[..],
                        "mla_mha_prefill_256_f2",
                        128,
                    )),
                    AttnQreg::Off => None,
                    AttnQreg::Full => Some((
                        &include_bytes!(concat!(env!("OUT_DIR"), "/mla_mha_prefill_256.spv"))[..],
                        "mla_mha_prefill_256",
                        128,
                    )),
                    AttnQreg::Light => Some((
                        &include_bytes!(concat!(env!("OUT_DIR"), "/mla_mha_prefill_256_l.spv"))[..],
                        "mla_mha_prefill_256_l",
                        32,
                    )),
                };
                match build {
                    Some((spv, name, rows)) => Some((bp_attn(spv, name, 6, 28)?, rows)),
                    None => None,
                }
            },
            mla_attn_prefill_f2: if has_fp16 && has_mixed_dot {
                Some(bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/mla_attn_prefill_f2.spv")),
                    "mla_attn_prefill_f2",
                    4,
                    24,
                )?)
            } else {
                None
            },
            inkling_attn_prefill: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_prefill.spv")),
                "inkling_attn_prefill",
                10,
                92,
            )?,
            inkling_attn_prefill_f2: if has_fp16 && has_mixed_dot {
                Some(bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/inkling_attn_prefill_f2.spv")),
                    "inkling_attn_prefill_f2",
                    10,
                    92,
                )?)
            } else {
                None
            },
            attention_prefill_128: bp_attn(
                if pack16 {
                    kv_spv!("attention_prefill_128_p16")
                } else {
                    kv_spv!("attention_prefill_128")
                },
                "attention_prefill_128",
                5,
                52,
            )?,
            attention_prefill_128_f2: if has_fp16 && has_mixed_dot {
                Some(bp(kv_spv!("attention_prefill_128_f2"), "attention_prefill_128_f2", 5, 52)?)
            } else {
                None
            },
            attention_prefill_256_f2: if has_fp16 && has_mixed_dot && shared_max >= PREFILL_256_SHARED {
                Some(bp(kv_spv!("attention_prefill_256_f2"), "attention_prefill_256_f2", 5, 52)?)
            } else {
                None
            },
            attention_prefill_cm: if has_fp16 && coopmat_attn {
                let spv = include_bytes!(concat!(env!("OUT_DIR"), "/attention_prefill_cm_128.spv"));
                let wave = crate::coopmat_attn::WAVE;
                Some(build_pipeline(
                    device,
                    spv,
                    "attention_prefill_cm_128",
                    5,
                    52,
                    use_push_desc,
                    wave,
                    true,
                    cache,
                )?)
            } else {
                None
            },
            attention_prefill_rows: if has_fp16 && attn_rows {
                let bp_rows = |hd: u32, spv: &[u8], name: &'static str, rows: u32| {
                    build_pipeline(device, spv, name, 5, 60, use_push_desc, 32, true, cache).map(|p| (hd, p, rows))
                };
                if has_mixed_dot {
                    vec![
                        bp_rows(64, kv_spv!("attention_prefill_64r_f2"), "attention_prefill_64r_f2", 24)?,
                        bp_rows(128, kv_spv!("attention_prefill_128r_f2"), "attention_prefill_128r_f2", 24)?,
                        bp_rows(128, kv_spv!("attention_prefill_128r48_f2"), "attention_prefill_128r48_f2", 48)?,
                        bp_rows(256, kv_spv!("attention_prefill_256r_f2"), "attention_prefill_256r_f2", 16)?,
                        bp_rows(512, kv_spv!("attention_prefill_512r_f2"), "attention_prefill_512r_f2", 16)?,
                    ]
                } else if cfg!(windows) {
                    // AMD's Windows driver: the 4 rows per lane of `attention_prefill_few`, unrolled by spirv-opt (see
                    // `unroll_rows` in build.rs). With 6 rows the arrays stay in scratch memory even so (head_dim 128). ms
                    // per call at 6.6k tokens on an RX 6900 XT (head_dim 128, 32 heads, 2 KV heads): 18.2 -> 2.4,
                    // attention_prefill.comp 3.9. More than 8 heads per KV head (16 for head_dim 128) take
                    // the builds of `OCAK_ATTN_ROWS=0`.
                    vec![
                        bp_rows(64, kv_spv!("attention_prefill_64s_p16"), "attention_prefill_64s_p16", 8)?,
                        bp_rows(128, kv_spv!("attention_prefill_128s_p16"), "attention_prefill_128s_p16", 8)?,
                        bp_rows(128, kv_spv!("attention_prefill_128s16_p16"), "attention_prefill_128s16_p16", 16)?,
                        bp_rows(256, kv_spv!("attention_prefill_256s_p16"), "attention_prefill_256s_p16", 8)?,
                        bp_rows(512, kv_spv!("attention_prefill_512s_p16"), "attention_prefill_512s_p16", 8)?,
                    ]
                } else {
                    vec![
                        bp_rows(64, kv_spv!("attention_prefill_64r_p16"), "attention_prefill_64r_p16", 24)?,
                        bp_rows(128, kv_spv!("attention_prefill_128r_p16"), "attention_prefill_128r_p16", 24)?,
                        bp_rows(128, kv_spv!("attention_prefill_128r48_p16"), "attention_prefill_128r48_p16", 48)?,
                        bp_rows(256, kv_spv!("attention_prefill_256r_p16"), "attention_prefill_256r_p16", 24)?,
                        bp_rows(512, kv_spv!("attention_prefill_512r_p16"), "attention_prefill_512r_p16", 48)?,
                    ]
                }
            } else {
                vec![]
            },
            attention_prefill_few: if has_fp16 && attn_rows {
                let bp_rows = |hd: u32, spv: &[u8], name: &'static str, rows: u32| {
                    build_pipeline(device, spv, name, 5, 60, use_push_desc, 32, true, cache).map(|p| (hd, p, rows))
                };
                if has_mixed_dot {
                    vec![
                        bp_rows(64, kv_spv!("attention_prefill_64s_f2"), "attention_prefill_64s_f2", 8)?,
                        bp_rows(128, kv_spv!("attention_prefill_128s_f2"), "attention_prefill_128s_f2", 8)?,
                        bp_rows(128, kv_spv!("attention_prefill_128s16_f2"), "attention_prefill_128s16_f2", 16)?,
                        bp_rows(256, kv_spv!("attention_prefill_256s_f2"), "attention_prefill_256s_f2", 8)?,
                        bp_rows(512, kv_spv!("attention_prefill_512s_f2"), "attention_prefill_512s_f2", 8)?,
                    ]
                } else {
                    vec![
                        bp_rows(64, kv_spv!("attention_prefill_64s_p16"), "attention_prefill_64s_p16", 8)?,
                        bp_rows(128, kv_spv!("attention_prefill_128s_p16"), "attention_prefill_128s_p16", 8)?,
                        bp_rows(128, kv_spv!("attention_prefill_128s16_p16"), "attention_prefill_128s16_p16", 16)?,
                        bp_rows(256, kv_spv!("attention_prefill_256s_p16"), "attention_prefill_256s_p16", 8)?,
                        bp_rows(512, kv_spv!("attention_prefill_512s_p16"), "attention_prefill_512s_p16", 8)?,
                    ]
                }
            } else {
                vec![]
            },
            attention_prefill_short: if !has_fp16 || attn_rows {
                None
            } else {
                match qreg {
                    AttnQreg::Off => None,
                    _ if has_mixed_dot => Some((
                        128,
                        bp(kv_spv!("attention_prefill_128qs_f2"), "attention_prefill_128qs_f2", 5, 52)?,
                        64,
                    )),
                    _ => None,
                }
            },
            attention_prefill_q: match qreg {
                // Windows without the mixed-float dot keeps them for the heads that do not fit the rows (see above).
                _ if has_fp16 && attn_rows && (has_mixed_dot || !cfg!(windows)) => vec![],
                AttnQreg::Off => vec![],
                _ if has_mixed_dot => vec![
                    (
                        128,
                        bp(kv_spv!("attention_prefill_128q_f2"), "attention_prefill_128q_f2", 5, 52)?,
                        256,
                    ),
                    (
                        256,
                        bp(kv_spv!("attention_prefill_256q_f2"), "attention_prefill_256q_f2", 5, 52)?,
                        128,
                    ),
                    (
                        512,
                        bp(kv_spv!("attention_prefill_512q_f2"), "attention_prefill_512q_f2", 5, 52)?,
                        64,
                    ),
                ],
                AttnQreg::Full => vec![
                    (
                        128,
                        bp(
                            if pack16 {
                                kv_spv!("attention_prefill_128q_p16")
                            } else {
                                kv_spv!("attention_prefill_128q")
                            },
                            "attention_prefill_128q",
                            5,
                            52,
                        )?,
                        256,
                    ),
                    (
                        256,
                        bp(
                            if pack16 {
                                kv_spv!("attention_prefill_256q_p16")
                            } else {
                                kv_spv!("attention_prefill_256q")
                            },
                            "attention_prefill_256q",
                            5,
                            52,
                        )?,
                        128,
                    ),
                    (
                        512,
                        bp(
                            if pack16 {
                                kv_spv!("attention_prefill_512q_p16")
                            } else {
                                kv_spv!("attention_prefill_512q")
                            },
                            "attention_prefill_512q",
                            5,
                            52,
                        )?,
                        64,
                    ),
                ],
                AttnQreg::Light if attn16 != AttnSg16::Off => {
                    let packed = attn16 == AttnSg16::Packed && has_fp16;
                    let (b256, rows) = if packed {
                        let spv = kv_spv!("attention_prefill_256ql_p16");
                        (bp_attn(spv, "attention_prefill_256ql_p16", 5, 52)?, 64)
                    } else {
                        (bp_attn(kv_spv!("attention_prefill_256ql"), "attention_prefill_256ql", 5, 52)?, 32)
                    };
                    // Not the light 512 build: it reduces over 32 lanes.
                    let b512 = if packed {
                        bp_attn(kv_spv!("attention_prefill_512q_p16"), "attention_prefill_512q_p16", 5, 52)?
                    } else {
                        bp_attn(kv_spv!("attention_prefill_512q"), "attention_prefill_512q", 5, 52)?
                    };
                    vec![(256, b256, rows), (512, b512, 64)]
                }
                AttnQreg::Light => vec![
                    (256, bp(kv_spv!("attention_prefill_256ql"), "attention_prefill_256ql", 5, 52)?, 32),
                    (512, bp(kv_spv!("attention_prefill_512ql"), "attention_prefill_512ql", 5, 52)?, 16),
                ],
            },
            attention_prefill_256: if shared_max >= PREFILL_256_SHARED {
                bp(kv_spv!("attention_prefill_256"), "attention_prefill_256", 5, 52)?
            } else if shared_max >= PREFILL_256_48K_SHARED {
                bp(kv_spv!("attention_prefill_256_48k"), "attention_prefill_256_48k", 5, 52)?
            } else {
                bp(kv_spv!("attention_prefill_256_32k"), "attention_prefill_256_32k", 5, 52)?
            },
            attention_prefill_256_rows: if shared_max >= PREFILL_256_48K_SHARED { 64 } else { 32 },
            attention_prefill_512: if shared_max >= PREFILL_512_SHARED {
                Some(bp(kv_spv!("attention_prefill_512"), "attention_prefill_512", 5, 52)?)
            } else {
                None
            },
            argmax: bp(include_bytes!(concat!(env!("OUT_DIR"), "/argmax.spv")), "argmax", 3, 24)?,
            sum_splits: bp(include_bytes!(concat!(env!("OUT_DIR"), "/sum_splits.spv")), "sum_splits", 2, 16)?,
            quant_q8: bp(include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8.spv")), "quant_q8", 3, 16)?,
            quant_q8_256: bp(include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8_256.spv")), "quant_q8_256", 3, 16)?,
            pack_f16: if has_fp16 && qmv_p16 {
                Some(bp(include_bytes!(concat!(env!("OUT_DIR"), "/pack_f16.spv")), "pack_f16", 3, 16)?)
            } else {
                None
            },
            qmv_p16: if has_fp16 && qmv_p16 {
                vec![
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q4_k.spv")), "qmv_p16_q4_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q5_k.spv")), "qmv_p16_q5_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q6_k.spv")), "qmv_p16_q6_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q8_0.spv")), "qmv_p16_q8_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q2_k.spv")), "qmv_p16_q2_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q3_k.spv")), "qmv_p16_q3_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq4_nl.spv")), "qmv_p16_iq4_nl", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq4_xs.spv")), "qmv_p16_iq4_xs", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq3_s.spv")), "qmv_p16_iq3_s", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq3_xxs.spv")), "qmv_p16_iq3_xxs", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq2_xs.spv")), "qmv_p16_iq2_xs", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq2_s.spv")), "qmv_p16_iq2_s", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq2_xxs.spv")), "qmv_p16_iq2_xxs", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq1_s.spv")), "qmv_p16_iq1_s", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_iq1_m.spv")), "qmv_p16_iq1_m", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_nvfp4.spv")), "qmv_p16_nvfp4", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_ptq1_0.spv")), "qmv_p16_ptq1_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q5_0.spv")), "qmv_p16_q5_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q4_0.spv")), "qmv_p16_q4_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q5_1.spv")), "qmv_p16_q5_1", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_mxfp4.spv")), "qmv_p16_mxfp4", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmv_p16_q2_0.spv")), "qmv_p16_q2_0", 5, 32)?,
                ]
            } else {
                Vec::new()
            },
            quant_swiglu_q8: bp(
                include_bytes!(concat!(env!("OUT_DIR"), "/quant_swiglu_q8.spv")),
                "quant_swiglu_q8",
                4,
                20,
            )?,
            qmmq256: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq256_q4_k.spv")), "qmmq256_q4_k", 5, 40)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq256_q5_k.spv")), "qmmq256_q5_k", 5, 40)?,
                bp(qmm_spv!("/qmmq256_q6_k.spv", "/qmmq256_16_q6_k.spv"), "qmmq256_q6_k", 5, 40)?,
                bp(qmm_spv!("/qmmq256_q8_0.spv", "/qmmq256_16_q8_0.spv"), "qmmq256_q8_0", 5, 40)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq256_q2_k.spv")), "qmmq256_q2_k", 5, 40)?,
                bp(qmm_spv!("/qmmq256_q3_k.spv", "/qmmq256_16_q3_k.spv"), "qmmq256_q3_k", 5, 40)?,
                bp(qmm_spv!("/qmmq256_iq4_nl.spv", "/qmmq256_16_iq4_nl.spv"), "qmmq256_iq4_nl", 5, 40)?,
                bp(qmm_spv!("/qmmq256_iq4_xs.spv", "/qmmq256_16_iq4_xs.spv"), "qmmq256_iq4_xs", 5, 40)?,
                bp(qmm_spv!("/qmmq256_iq3_s.spv", "/qmmq256_16_iq3_s.spv"), "qmmq256_iq3_s", 5, 40)?,
                bp(
                    qmm_spv!("/qmmq256_iq3_xxs.spv", "/qmmq256_16_iq3_xxs.spv"),
                    "qmmq256_iq3_xxs",
                    5,
                    40,
                )?,
                bp(qmm_spv!("/qmmq256_iq2_xs.spv", "/qmmq256_16_iq2_xs.spv"), "qmmq256_iq2_xs", 5, 40)?,
                bp(qmm_spv!("/qmmq256_iq2_s.spv", "/qmmq256_16_iq2_s.spv"), "qmmq256_iq2_s", 5, 40)?,
                bp(
                    qmm_spv!("/qmmq256_iq2_xxs.spv", "/qmmq256_16_iq2_xxs.spv"),
                    "qmmq256_iq2_xxs",
                    5,
                    40,
                )?,
                bp(qmm_spv!("/qmmq256_iq1_s.spv", "/qmmq256_16_iq1_s.spv"), "qmmq256_iq1_s", 5, 40)?,
                bp(qmm_spv!("/qmmq256_iq1_m.spv", "/qmmq256_16_iq1_m.spv"), "qmmq256_iq1_m", 5, 40)?,
                bp(qmm_spv!("/qmmq256_nvfp4.spv", "/qmmq256_16_nvfp4.spv"), "qmmq256_nvfp4", 5, 40)?,
                bp(qmm_spv!("/qmmq256_ptq1_0.spv", "/qmmq256_16_ptq1_0.spv"), "qmmq256_ptq1_0", 5, 40)?,
                bp(qmm_spv!("/qmmq256_q5_0.spv", "/qmmq256_16_q5_0.spv"), "qmmq256_q5_0", 5, 40)?,
                bp(qmm_spv!("/qmmq256_q4_0.spv", "/qmmq256_16_q4_0.spv"), "qmmq256_q4_0", 5, 40)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq256_q5_1.spv")), "qmmq256_q5_1", 5, 40)?,
                bp(qmm_spv!("/qmmq256_mxfp4.spv", "/qmmq256_16_mxfp4.spv"), "qmmq256_mxfp4", 5, 40)?,
                bp(qmm_spv!("/qmmq256_q2_0.spv", "/qmmq256_16_q2_0.spv"), "qmmq256_q2_0", 5, 40)?,
            ],
            qmmqcm: coopmat
                .map(crate::coopmat::dense)
                .into_iter()
                .flatten()
                .map(|&(name, spv)| build_pipeline(device, spv, name, 5, 40, use_push_desc, crate::coopmat::SGS, true, cache))
                .collect::<Result<_, _>>()?,
            qmmqgcm: coopmat
                .map(crate::coopmat::grouped)
                .into_iter()
                .flatten()
                .map(|&(name, spv)| build_pipeline(device, spv, name, 6, 52, use_push_desc, crate::coopmat::SGS, true, cache))
                .collect::<Result<_, _>>()?,
            qmmq: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_q4_k.spv")), "qmmq_q4_k", 5, 40)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_q5_k.spv")), "qmmq_q5_k", 5, 40)?,
                bp(qmm_spv!("/qmmq_q6_k.spv", "/qmmq16_q6_k.spv"), "qmmq_q6_k", 5, 40)?,
                bp(qmm_spv!("/qmmq_q8_0.spv", "/qmmq16_q8_0.spv"), "qmmq_q8_0", 5, 40)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_q2_k.spv")), "qmmq_q2_k", 5, 40)?,
                bp(qmm_spv!("/qmmq_q3_k.spv", "/qmmq16_q3_k.spv"), "qmmq_q3_k", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq4_nl.spv", "/qmmq16_iq4_nl.spv"), "qmmq_iq4_nl", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq4_xs.spv", "/qmmq16_iq4_xs.spv"), "qmmq_iq4_xs", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq3_s.spv", "/qmmq16_iq3_s.spv"), "qmmq_iq3_s", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq3_xxs.spv", "/qmmq16_iq3_xxs.spv"), "qmmq_iq3_xxs", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq2_xs.spv", "/qmmq16_iq2_xs.spv"), "qmmq_iq2_xs", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq2_s.spv", "/qmmq16_iq2_s.spv"), "qmmq_iq2_s", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq2_xxs.spv", "/qmmq16_iq2_xxs.spv"), "qmmq_iq2_xxs", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq1_s.spv", "/qmmq16_iq1_s.spv"), "qmmq_iq1_s", 5, 40)?,
                bp(qmm_spv!("/qmmq_iq1_m.spv", "/qmmq16_iq1_m.spv"), "qmmq_iq1_m", 5, 40)?,
                bp(qmm_spv!("/qmmq_nvfp4.spv", "/qmmq16_nvfp4.spv"), "qmmq_nvfp4", 5, 40)?,
                bp(qmm_spv!("/qmmq_ptq1_0.spv", "/qmmq16_ptq1_0.spv"), "qmmq_ptq1_0", 5, 40)?,
                bp(qmm_spv!("/qmmq_q5_0.spv", "/qmmq16_q5_0.spv"), "qmmq_q5_0", 5, 40)?,
                bp(qmm_spv!("/qmmq_q4_0.spv", "/qmmq16_q4_0.spv"), "qmmq_q4_0", 5, 40)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_q5_1.spv")), "qmmq_q5_1", 5, 40)?,
                bp(qmm_spv!("/qmmq_mxfp4.spv", "/qmmq16_mxfp4.spv"), "qmmq_mxfp4", 5, 40)?,
                bp(qmm_spv!("/qmmq_q2_0.spv", "/qmmq16_q2_0.spv"), "qmmq_q2_0", 5, 40)?,
            ],
            qmmq_acc: if qmm_acc {
                qmmq_set!("/qmmq_acc_" "qmmq_acc_": "q6_k" "q8_0" "iq4_xs" "iq3_s" "iq3_xxs" "iq2_xs" "iq2_s" "iq2_xxs")
            } else {
                Vec::new()
            },
            qmmq_acc1_q8_0: if qmm_acc {
                Some(bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmmq_acc1_q8_0.spv")),
                    "qmmq_acc1_q8_0",
                    5,
                    40,
                )?)
            } else {
                None
            },
            qmmq_short: if use_tn16 {
                qmmq_set!("/qmmq_" "qmmq_short_": "q4_k" "q5_k" "q6_k" "q8_0" "q2_k" "q3_k" "iq4_nl" "iq4_xs" "iq3_s" "iq3_xxs"
                    "iq2_xs" "iq2_s" "iq2_xxs" "iq1_s" "iq1_m" "nvfp4" "ptq1_0" "q5_0" "q4_0" "q5_1" "mxfp4" "q2_0")
            } else {
                Vec::new()
            },
            qmvqi: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q4_k.spv")), "qmvqi_q4_k", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q6_k.spv")), "qmvqi_q6_k", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq4_xs.spv")), "qmvqi_iq4_xs", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq3_s.spv")), "qmvqi_iq3_s", 6, 44)?,
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq3_xxs.spv")),
                    "qmvqi_iq3_xxs",
                    6,
                    44,
                )?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq2_xs.spv")), "qmvqi_iq2_xs", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q8_0.spv")), "qmvqi_q8_0", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q5_k.spv")), "qmvqi_q5_k", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q2_k.spv")), "qmvqi_q2_k", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q3_k.spv")), "qmvqi_q3_k", 6, 44)?,
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq2_xxs.spv")),
                    "qmvqi_iq2_xxs",
                    6,
                    44,
                )?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq2_s.spv")), "qmvqi_iq2_s", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq1_s.spv")), "qmvqi_iq1_s", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq1_m.spv")), "qmvqi_iq1_m", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_iq4_nl.spv")), "qmvqi_iq4_nl", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_mxfp4.spv")), "qmvqi_mxfp4", 6, 44)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqi_q2_0.spv")), "qmvqi_q2_0", 6, 44)?,
            ],
            qmvqid: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqid_q4_k.spv")), "qmvqid_q4_k", 6, 52)?,
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmvqid_iq4_xs.spv")),
                    "qmvqid_iq4_xs",
                    6,
                    52,
                )?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqid_q6_k.spv")), "qmvqid_q6_k", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqid_q8_0.spv")), "qmvqid_q8_0", 6, 52)?,
            ],
            qmv_id_down_sum_q4_k: Some(bp_sg32(
                include_bytes!(concat!(env!("OUT_DIR"), "/qmv_id_down_sum_q4_k.spv")),
                "qmv_id_down_sum_q4_k",
                7,
                44,
            )?),
            qmv_bf16_v2: if sg != Sg32Policy::None {
                Some(bp_sg32(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmv_bf16_v2.spv")),
                    "qmv_bf16_v2",
                    4,
                    28,
                )?)
            } else {
                None
            },
            qmvqr: if row_tiles {
                vec![
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q4_k.spv")), "qmvqr_q4_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q5_k.spv")), "qmvqr_q5_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q6_k.spv")), "qmvqr_q6_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q8_0.spv")), "qmvqr_q8_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q2_k.spv")), "qmvqr_q2_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q3_k.spv")), "qmvqr_q3_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_nvfp4.spv")), "qmvqr_nvfp4", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q5_0.spv")), "qmvqr_q5_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q4_0.spv")), "qmvqr_q4_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q5_1.spv")), "qmvqr_q5_1", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_mxfp4.spv")), "qmvqr_mxfp4", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr_q2_0.spv")), "qmvqr_q2_0", 5, 32)?,
                ]
            } else {
                Vec::new()
            },
            qmvqr5r2c: if row_tiles {
                vec![
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr5r2c_q4_k.spv")),
                        "qmvqr5r2c_q4_k",
                        5,
                        32,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr5r2c_q5_k.spv")),
                        "qmvqr5r2c_q5_k",
                        5,
                        32,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr5r2c_q6_k.spv")),
                        "qmvqr5r2c_q6_k",
                        5,
                        32,
                    )?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr5r2c_q8_0.spv")),
                        "qmvqr5r2c_q8_0",
                        5,
                        32,
                    )?,
                ]
            } else {
                Vec::new()
            },
            qmvqr16: if row_tiles {
                vec![
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q4_k.spv")), "qmvqr16_q4_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q5_k.spv")), "qmvqr16_q5_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q6_k.spv")), "qmvqr16_q6_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q8_0.spv")), "qmvqr16_q8_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q2_k.spv")), "qmvqr16_q2_k", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q3_k.spv")), "qmvqr16_q3_k", 5, 32)?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_nvfp4.spv")),
                        "qmvqr16_nvfp4",
                        5,
                        32,
                    )?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q5_0.spv")), "qmvqr16_q5_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q4_0.spv")), "qmvqr16_q4_0", 5, 32)?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q5_1.spv")), "qmvqr16_q5_1", 5, 32)?,
                    bp(
                        include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_mxfp4.spv")),
                        "qmvqr16_mxfp4",
                        5,
                        32,
                    )?,
                    bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvqr16_q2_0.spv")), "qmvqr16_q2_0", 5, 32)?,
                ]
            } else {
                Vec::new()
            },
            qmvq: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q4_k.spv")), "qmvq_q4_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q5_k.spv")), "qmvq_q5_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q6_k.spv")), "qmvq_q6_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q8_0.spv")), "qmvq_q8_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q2_k.spv")), "qmvq_q2_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q3_k.spv")), "qmvq_q3_k", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq4_nl.spv")), "qmvq_iq4_nl", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq4_xs.spv")), "qmvq_iq4_xs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq3_s.spv")), "qmvq_iq3_s", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq3_xxs.spv")), "qmvq_iq3_xxs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq2_xs.spv")), "qmvq_iq2_xs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq2_s.spv")), "qmvq_iq2_s", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq2_xxs.spv")), "qmvq_iq2_xxs", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq1_s.spv")), "qmvq_iq1_s", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_iq1_m.spv")), "qmvq_iq1_m", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_nvfp4.spv")), "qmvq_nvfp4", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_ptq1_0.spv")), "qmvq_ptq1_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q5_0.spv")), "qmvq_q5_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q4_0.spv")), "qmvq_q4_0", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q5_1.spv")), "qmvq_q5_1", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_mxfp4.spv")), "qmvq_mxfp4", 5, 32)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmvq_q2_0.spv")), "qmvq_q2_0", 5, 32)?,
            ],
            qmmqg: vec![
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q4_k.spv")), "qmmqg_q4_k", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q5_k.spv")), "qmmqg_q5_k", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q6_k.spv")), "qmmqg_q6_k", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q8_0.spv")), "qmmqg_q8_0", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q2_k.spv")), "qmmqg_q2_k", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q3_k.spv")), "qmmqg_q3_k", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq4_nl.spv")), "qmmqg_iq4_nl", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq4_xs.spv")), "qmmqg_iq4_xs", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq3_s.spv")), "qmmqg_iq3_s", 6, 52)?,
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq3_xxs.spv")),
                    "qmmqg_iq3_xxs",
                    6,
                    52,
                )?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq2_xs.spv")), "qmmqg_iq2_xs", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq2_s.spv")), "qmmqg_iq2_s", 6, 52)?,
                bp(
                    include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq2_xxs.spv")),
                    "qmmqg_iq2_xxs",
                    6,
                    52,
                )?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq1_s.spv")), "qmmqg_iq1_s", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_iq1_m.spv")), "qmmqg_iq1_m", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_nvfp4.spv")), "qmmqg_nvfp4", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_ptq1_0.spv")), "qmmqg_ptq1_0", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q5_0.spv")), "qmmqg_q5_0", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q4_0.spv")), "qmmqg_q4_0", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q5_1.spv")), "qmmqg_q5_1", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_mxfp4.spv")), "qmmqg_mxfp4", 6, 52)?,
                bp(include_bytes!(concat!(env!("OUT_DIR"), "/qmmqg_q2_0.spv")), "qmmqg_q2_0", 6, 52)?,
            ],
        })
    }
}
