use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shaders = [
        "rms_norm",
        "add_rms_norm",
        "add",
        "add_scaled",
        "copy",
        "copy_v4",
        "swiglu",
        "swiglu_oai",
        "add_bias_id",
        "geglu",
        "geglu_erf",
        "scale",
        "ple_combine",
        "geglu_split",
        "softcap",
        "situ",
        "rope",
        "kv_write",
        "attention",
        "attention_split",
        "attention_merge",
        "embed",
        "qmv_f32",
        "qmv_f32_wg",
        "qmv_f16",
        "qmv_f16_wg",
        "qmv_bf16",
        "qmv_bf16_wg",
        "qmv_q8_0",
        "qmv_q4_0",
        "qmv_q5_0",
        "qmv_q5_1",
        "qmv_q4_k",
        "qmv_q5_k",
        "qmv_q6_k",
        "qmv_q2_k",
        "qmv_q3_k",
        "rms_norm_heads",
        "rms_norm_quant",
        "add_rms_norm_quant",
        "shortconv_step",
        "ssm_conv_silu",
        "mamba2_conv",
        "mamba2_scan",
        "mamba2_scan_tok",
        "deltanet_step",
        "deltanet_step_tok",
        "gdp_step",
        "loop_norm",
        "loop_entry",
        "loop_exit",
        "relu2_clamp",
        "hc3_read",
        "hc3_write",
        "gated_rms_norm",
        "gated_rms_norm_sig",
        "hc_lo",
        "hc_gate_mix",
        "two_streams",
        "helmert_streams",
        "gated_norm",
        "token_prob",
        "glu_limited",
        "hc_gate_mix_quant",
        "hc_combine",
        "hc_combine4",
        "hc_combine_add",
        "hc_combine_add4",
        "add_scaled_id4",
        "ple_gate",
        "ple_conv",
        "idx_pool",
        "idx_topk",
        "attn_sparse",
        "split_qg",
        "mul_sigmoid",
        "mul_head_sigmoid",
        "rope_ext",
        "rope_imrope",
        "rope_imrope_batch",
        "layernorm_rows",
        "bias_act",
        "rope_vision",
        "rope_vision_g4",
        "clamp",
        "mul_cols_act",
        "audio_local_attn",
        "attention_one",
        "glu_dwconv",
        "conformer_conv",
        "conv2d_s2",
        "qk_norm_rope",
        "cca_mix",
        "cca_state",
        "zaya_route",
        "canvas_sample",
        "scaled_residual_norm",
        "qmv_iq2_xxs",
        "qmv_iq2_xs",
        "qmv_iq2_s",
        "qmv_iq3_xxs",
        "qmv_iq3_s",
        "qmv_iq1_s",
        "qmv_iq1_m",
        "qmv_iq4_nl",
        "qmv_iq4_xs",
        "qmv_nvfp4",
        "qmv_ptq1_0",
        "hadamard",
        "hc_sinkhorn",
        "hc_mix",
        "rope_yarn_mla",
        "mla_attn",
        "mla_attn_prefill",
        "mla_unpack_latent",
        "inkling_attn_split",
        "inkling_attn_merge",
        "moe_topk",
        "moe_topk_softmax",
        "qmv_nvfp4_id",
        "qmv_q4_k_id",
        "situ_id",
        "add_scaled_id",
        "add_scaled_exp_id",
        "inkling_mix",
        "inkling_ctrl",
        "inkling_conv",
        "inkling_attn",
        "argmax",
        "sum_splits",
        "moe_group",
        "moe_cache_resolve",
        "moe_cache_fill",
        "inkling_kv_store",
        "inkling_attn_batch",
        "inkling_attn_prefill",
        "dflash2_conv",
        "dflash_attn",
        "dflash_topk16",
    ];
    let has_glslc = Command::new("glslc").arg("--version").output().is_ok();
    let has_usr_glslc = !has_glslc && Command::new("/usr/bin/glslc").arg("--version").output().is_ok();
    let has_glslang = !has_glslc && !has_usr_glslc && Command::new("glslangValidator").arg("--version").output().is_ok();
    if !has_glslc && !has_usr_glslc && !has_glslang {
        panic!("neither `glslc` (shaderc) nor `glslangValidator` (glslang-tools) found in PATH");
    }
    // All modules are collected as jobs (output name, source, defines) and compiled in parallel.
    let mut jobs: Vec<(String, String, Vec<String>)> = Vec::new();
    for name in shaders {
        let src = format!("shaders/{name}.comp");
        println!("cargo:rerun-if-changed={src}");
        jobs.push((name.to_string(), src, Vec::new()));
    }
    // Sources compiled several times with different defines: (output name, source, defines).
    println!("cargo:rerun-if-changed=shaders/dequant_i8.glsl");
    println!("cargo:rerun-if-changed=shaders/qmv_q8.comp");
    println!("cargo:rerun-if-changed=shaders/qmv_q8r.comp");
    let variants: &[(&str, &str, &[&str])] = &[
        ("attention_split_wide", "shaders/attention_split.comp", &["-DNJ=8"]),
        ("attention_wide", "shaders/attention.comp", &["-DNJ=8"]),
        ("embed_soft", "shaders/embed.comp", &["-DSOFT"]),
        ("moe_stage_listed", "shaders/moe_cache_fill.comp", &["-DLISTED"]),
        ("attention_bidir_64", "shaders/attention_bidir.comp", &["-DHD=64"]),
        ("attention_bidir_72", "shaders/attention_bidir.comp", &["-DHD=72"]),
        ("attention_bidir_96", "shaders/attention_bidir.comp", &["-DHD=96"]),
        ("attention_one_wide", "shaders/attention_one.comp", &["-DWIDE"]),
        ("swiglu_split", "shaders/geglu_split.comp", &["-DSILU"]),
        ("conv2d_flat", "shaders/conv2d_s2.comp", &["-DFLAT"]),
        ("attention_rel_128", "shaders/attention_rel.comp", &["-DHD=128", "-DREL"]),
        ("attention_bidir_128", "shaders/attention_rel.comp", &["-DHD=128"]),
        ("attention_bidir_160", "shaders/attention_rel.comp", &["-DHD=160"]),
        // Builds for devices with 32 KB of shared memory (the regular ones need 34.3 / 32.5 KB).
        ("attention_bidir_96_32k", "shaders/attention_bidir.comp", &["-DHD=96", "-DNO_QS"]),
        ("inkling_attn_split_32k", "shaders/inkling_attn_split.comp", &["-DSM32K"]),
        ("attention_split_gqa4", "shaders/attention_split_gqa.comp", &["-DGMAX=4u"]),
        // head_dim <= 128: one data word per lane, half the query / accumulator registers (more waves per SIMD).
        (
            "attention_split_gqa4_n1",
            "shaders/attention_split_gqa.comp",
            &["-DGMAX=4u", "-DNJ=1u"],
        ),
        ("attention_split_gqa8", "shaders/attention_split_gqa.comp", &["-DGMAX=8u"]),
        (
            "attention_split_gqa4_wide",
            "shaders/attention_split_gqa.comp",
            &["-DGMAX=4u", "-DNJ=4u"],
        ),
        ("attention_prefill_128", "shaders/attention_prefill.comp", &["-DHDMAX=128"]),
        ("attention_prefill_256", "shaders/attention_prefill.comp", &["-DHDMAX=256"]),
        (
            "attention_prefill_512",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=512", "-DR=32u", "-DBK=8u"],
        ),
        // The two builds above need 53.9 / 50.5 KB of shared memory: fine on AMD (64 KB), over the 48 KB of NVIDIA.
        // Smaller tiles for such devices (`Pipelines::create` picks by `maxComputeSharedMemorySize`): 43.6 KB,
        // and 25.9 KB for the 32 KB devices (12k context, RX 6700 XT: 35.7 ms per call -> 48.7 / 58.2). None for
        // head_dim 512: R = 24 or 16 runs into the GPU watchdog, `attention_batch` takes 160 ms against 116.
        (
            "attention_prefill_256_48k",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DBK=8u"],
        ),
        (
            "attention_prefill_256_32k",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DR=32u", "-DBK=8u"],
        ),
        (
            // Gemma 4 global layers: query rows in registers with 16 lanes per row pair (the per-lane registers of
            // the 256 build), 64 rows x 4 keys: 79.8 -> 14.4 ms per call at 16k tokens (E4B, RX 6700 XT). R = 32
            // 23.6 ms, BK 8 / 2 15.0 / 15.7 ms, R = 128 spills; FDOT2 alone on the shared-memory build: -2.4%.
            "attention_prefill_512q_f2",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=512", "-DFDOT2", "-DQREG", "-DLR=16u", "-DR=64u", "-DBK=4u"],
        ),
        (
            "attention_prefill_128_f2",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=128", "-DFDOT2"],
        ),
        (
            "attention_prefill_128q_f2",
            "shaders/attention_prefill.comp",
            // 4 lanes per row pair (the per-lane query / accumulator registers of the 256 build at 8 lanes), 256 rows x
            // 8 keys: 11.7 -> 9.4 ms per call at 16k tokens (Qwen3-4B). 16 lanes lose (16-18 ms), R = 512 spills.
            &["-DHDMAX=128", "-DFDOT2", "-DQREG", "-DLR=4u", "-DR=256u", "-DBK=8u"],
        ),
        (
            // The 128 register build with 64 rows x 16 keys, for contexts up to `PREFILL_SHORT_KEYS`: Qwen3-1.7B
            // prefill 4375 -> 4530 tok/s at 512 tokens, +1.8% at 1024, even at 2048. The 256 one gains nothing.
            "attention_prefill_128qs_f2",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=128", "-DFDOT2", "-DQREG"],
        ),
        (
            "attention_prefill_256_f2",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DFDOT2"],
        ),
        (
            "attention_prefill_256q_f2",
            "shaders/attention_prefill.comp",
            // 128 query rows and 4-key tiles: 17.5 -> 11.3 ms per call at 16k tokens (Qwen3.5-4B, RX 6700 XT). R = 256
            // spills; HD128's QREG build gains nothing from R = 128 (kept at 64 x 16).
            &["-DHDMAX=256", "-DFDOT2", "-DQREG", "-DR=128u", "-DBK=4u"],
        ),
        // The register builds without VK_VALVE_shader_mixed_float_dot_product. ms per call at 12k tokens on an RX 6700 XT
        // (the shared-memory builds with 48 KB / 32 KB, and the _f2 builds): head_dim 128 19.1 (21.1, 13.7), 256 22.6
        // (48.8 / 58.2, 16.0), 512 25.7 (161, 20.2). Query registers or tiles as fp32 instead of packed fp16: 5-90% slower.
        (
            "attention_prefill_128q",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=128", "-DQREG", "-DLR=4u", "-DR=256u", "-DBK=8u"],
        ),
        (
            "attention_prefill_256q",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DQREG", "-DR=128u", "-DBK=4u"],
        ),
        (
            "attention_prefill_512q",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=512", "-DQREG", "-DLR=16u", "-DR=64u", "-DBK=4u"],
        ),
        // For GPUs with fewer registers per lane: NVIDIA has 64K per SM, which must hold a whole workgroup, Intel 32-64
        // per lane at SIMD32. 256 threads instead of 512, and more lanes per row pair: 128 VGPRs instead of 256.
        // RX 6700 XT: 27.1 / 33.0 ms (32 lanes for head_dim 256: 30.4 ms, 64 VGPRs). The same for head_dim 128 (26.1 ms
        // with 16 lanes) loses to the shared-memory build.
        (
            "attention_prefill_256ql",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DQREG", "-DLR=16u", "-DR=32u", "-DBK=8u"],
        ),
        (
            "attention_prefill_512ql",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=512", "-DQREG", "-DLR=32u", "-DR=16u", "-DBK=4u"],
        ),
        // For 16-lane subgroups on Intel Xe (`OCAK_VK_ATTN_SG16=2`). Mesa's compiler for an Iris Xe: 130 spills, estimated
        // cost per query row and key 0.24 of the 256ql build at 32 lanes (1061 spills), which is 0.36 at 16 (170).
        (
            "attention_prefill_256ql_p16",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DQREG", "-DLR=16u", "-DR=64u", "-DBK=8u", "-DPACK16"],
        ),
        // AMD without the mixed-float dot: packed fp16 multiply-adds (see `pack16_spv!` in pipelines.rs).
        (
            "attention_prefill_128_p16",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=128", "-DPACK16"],
        ),
        (
            "attention_prefill_128q_p16",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=128", "-DQREG", "-DLR=4u", "-DR=256u", "-DBK=8u", "-DPACK16"],
        ),
        (
            "attention_prefill_256q_p16",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=256", "-DQREG", "-DR=128u", "-DBK=4u", "-DPACK16"],
        ),
        (
            "attention_prefill_512q_p16",
            "shaders/attention_prefill.comp",
            &["-DHDMAX=512", "-DQREG", "-DLR=16u", "-DR=64u", "-DBK=4u", "-DPACK16"],
        ),
        ("quant_q8", "shaders/quant_q8.comp", &[]),
        ("quant_swiglu_q8", "shaders/quant_swiglu_q8.comp", &[]),
        ("mla_attn_prefill_f2", "shaders/mla_attn_prefill_f2.comp", &["-DFDOT2"]),
        // Without the mixed-float dot, and with fewer registers (_l), as attention_prefill above. ms per call (4k + 512
        // tokens, RX 6700 XT) of _f2 / plain / _l: 6.2 / 7.9 / 8.3 for 128-wide values, 5.9 / 7.7 / 8.2 for 256 (the absorbed
        // kernel took GLM-4.7-Flash into the GPU watchdog at 12k tokens). One row per lane: pairs (RPL = 2) take 7.2 / 9.6.
        // Sensitive to spills: 256 with BK = 16 at LR = 4, R = 64 takes 10.0.
        ("mla_mha_prefill_f2", "shaders/mla_mha_prefill.comp", &["-DFDOT2"]),
        ("mla_mha_prefill", "shaders/mla_mha_prefill.comp", &["-DLR=8u", "-DBK=16u"]),
        (
            "mla_mha_prefill_l",
            "shaders/mla_mha_prefill.comp",
            &["-DLR=8u", "-DBK=8u", "-DR=32u"],
        ),
        (
            "mla_mha_prefill_256_f2",
            "shaders/mla_mha_prefill.comp",
            &["-DFDOT2", "-DNOPE_DIM=192u", "-DVAL_DIM=256u", "-DBK=8u", "-DLR=4u", "-DR=128u"],
        ),
        (
            "mla_mha_prefill_256",
            "shaders/mla_mha_prefill.comp",
            &["-DNOPE_DIM=192u", "-DVAL_DIM=256u", "-DLR=4u", "-DBK=8u", "-DR=128u"],
        ),
        (
            "mla_mha_prefill_256_l",
            "shaders/mla_mha_prefill.comp",
            &["-DNOPE_DIM=192u", "-DVAL_DIM=256u", "-DLR=8u", "-DBK=8u", "-DR=32u"],
        ),
        ("attn_sparse_f2", "shaders/attn_sparse.comp", &["-DFDOT2"]),
        ("inkling_attn_prefill_f2", "shaders/inkling_attn_prefill.comp", &["-DFDOT2"]),
        ("quant_q8_256", "shaders/quant_q8.comp", &["-DGROUP256"]),
        ("idx_score", "shaders/idx_topk.comp", &["-DSCORE"]),
        ("idx_score4", "shaders/idx_topk.comp", &["-DSCORE", "-DNH4"]),
        ("qmmq256_q4_k", "shaders/qmm_q8.comp", &["-DQ4_K", "-DACT256"]),
        ("qmmq256_q5_k", "shaders/qmm_q8.comp", &["-DQ5_K", "-DACT256"]),
        ("qmmq256_q6_k", "shaders/qmm_q8.comp", &["-DQ6_K", "-DACT256"]),
        ("qmmq256_q8_0", "shaders/qmm_q8.comp", &["-DQ8_0", "-DACT256"]),
        ("qmmq256_q2_k", "shaders/qmm_q8.comp", &["-DQ2_K", "-DACT256"]),
        ("qmmq256_q3_k", "shaders/qmm_q8.comp", &["-DQ3_K", "-DACT256"]),
        ("qmmq256_iq4_nl", "shaders/qmm_q8.comp", &["-DIQ4_NL", "-DACT256"]),
        ("qmmq256_iq4_xs", "shaders/qmm_q8.comp", &["-DIQ4_XS", "-DACT256"]),
        ("qmmq256_iq3_s", "shaders/qmm_q8.comp", &["-DIQ3_S", "-DACT256"]),
        ("qmmq256_iq3_xxs", "shaders/qmm_q8.comp", &["-DIQ3_XXS", "-DACT256"]),
        ("qmmq256_iq2_xs", "shaders/qmm_q8.comp", &["-DIQ2_XS", "-DACT256"]),
        ("qmmq256_iq2_s", "shaders/qmm_q8.comp", &["-DIQ2_S", "-DACT256"]),
        ("qmmq256_iq2_xxs", "shaders/qmm_q8.comp", &["-DIQ2_XXS", "-DACT256"]),
        ("qmmq256_iq1_s", "shaders/qmm_q8.comp", &["-DIQ1_S", "-DACT256"]),
        ("qmmq256_iq1_m", "shaders/qmm_q8.comp", &["-DIQ1_M", "-DACT256"]),
        ("qmmq256_nvfp4", "shaders/qmm_q8.comp", &["-DNVFP4", "-DACT256"]),
        ("qmmq256_ptq1_0", "shaders/qmm_q8.comp", &["-DPTQ1_0", "-DACT256"]),
        ("qmmq256_q5_0", "shaders/qmm_q8.comp", &["-DQ5_0", "-DACT256"]),
        ("qmmq256_q4_0", "shaders/qmm_q8.comp", &["-DQ4_0", "-DACT256"]),
        ("qmmq256_q5_1", "shaders/qmm_q8.comp", &["-DQ5_1", "-DACT256"]),
        ("qmmq256_mxfp4", "shaders/qmm_q8.comp", &["-DMXFP4", "-DACT256"]),
        ("qmmq256_q2_0", "shaders/qmm_q8.comp", &["-DQ2_0", "-DACT256"]),
        ("qmmq256_16_q6_k", "shaders/qmm_q8.comp", &["-DQ6_K", "-DACT256", "-DTN16"]),
        ("qmmq256_16_q8_0", "shaders/qmm_q8.comp", &["-DQ8_0", "-DACT256", "-DTN16"]),
        ("qmmq256_16_q3_k", "shaders/qmm_q8.comp", &["-DQ3_K", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq4_nl", "shaders/qmm_q8.comp", &["-DIQ4_NL", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq4_xs", "shaders/qmm_q8.comp", &["-DIQ4_XS", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq3_s", "shaders/qmm_q8.comp", &["-DIQ3_S", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq3_xxs", "shaders/qmm_q8.comp", &["-DIQ3_XXS", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq2_xs", "shaders/qmm_q8.comp", &["-DIQ2_XS", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq2_s", "shaders/qmm_q8.comp", &["-DIQ2_S", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq2_xxs", "shaders/qmm_q8.comp", &["-DIQ2_XXS", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq1_s", "shaders/qmm_q8.comp", &["-DIQ1_S", "-DACT256", "-DTN16"]),
        ("qmmq256_16_iq1_m", "shaders/qmm_q8.comp", &["-DIQ1_M", "-DACT256", "-DTN16"]),
        ("qmmq256_16_nvfp4", "shaders/qmm_q8.comp", &["-DNVFP4", "-DACT256", "-DTN16"]),
        ("qmmq256_16_ptq1_0", "shaders/qmm_q8.comp", &["-DPTQ1_0", "-DACT256", "-DTN16"]),
        ("qmmq256_16_q5_0", "shaders/qmm_q8.comp", &["-DQ5_0", "-DACT256", "-DTN16"]),
        ("qmmq256_16_q4_0", "shaders/qmm_q8.comp", &["-DQ4_0", "-DACT256", "-DTN16"]),
        ("qmmq256_16_mxfp4", "shaders/qmm_q8.comp", &["-DMXFP4", "-DACT256", "-DTN16"]),
        ("qmmq256_16_q2_0", "shaders/qmm_q8.comp", &["-DQ2_0", "-DACT256", "-DTN16"]),
        ("qmmq_q4_k", "shaders/qmm_q8.comp", &["-DQ4_K"]),
        ("qmmq_q5_k", "shaders/qmm_q8.comp", &["-DQ5_K"]),
        ("qmmq_q6_k", "shaders/qmm_q8.comp", &["-DQ6_K"]),
        ("qmmq_q8_0", "shaders/qmm_q8.comp", &["-DQ8_0"]),
        ("qmmq_q2_k", "shaders/qmm_q8.comp", &["-DQ2_K"]),
        ("qmmq_q3_k", "shaders/qmm_q8.comp", &["-DQ3_K"]),
        ("qmmq_iq4_nl", "shaders/qmm_q8.comp", &["-DIQ4_NL"]),
        ("qmmq_iq4_xs", "shaders/qmm_q8.comp", &["-DIQ4_XS"]),
        ("qmmq_iq3_s", "shaders/qmm_q8.comp", &["-DIQ3_S"]),
        ("qmmq_iq3_xxs", "shaders/qmm_q8.comp", &["-DIQ3_XXS"]),
        ("qmmq_iq2_xs", "shaders/qmm_q8.comp", &["-DIQ2_XS"]),
        ("qmmq_iq2_s", "shaders/qmm_q8.comp", &["-DIQ2_S"]),
        ("qmmq_iq2_xxs", "shaders/qmm_q8.comp", &["-DIQ2_XXS"]),
        ("qmmq_iq1_s", "shaders/qmm_q8.comp", &["-DIQ1_S"]),
        ("qmmq_iq1_m", "shaders/qmm_q8.comp", &["-DIQ1_M"]),
        ("qmmq_nvfp4", "shaders/qmm_q8.comp", &["-DNVFP4"]),
        ("qmmq_ptq1_0", "shaders/qmm_q8.comp", &["-DPTQ1_0"]),
        ("qmmq_q5_0", "shaders/qmm_q8.comp", &["-DQ5_0"]),
        ("qmmq_q4_0", "shaders/qmm_q8.comp", &["-DQ4_0"]),
        ("qmmq_q5_1", "shaders/qmm_q8.comp", &["-DQ5_1"]),
        ("qmmq_mxfp4", "shaders/qmm_q8.comp", &["-DMXFP4"]),
        ("qmmq_q2_0", "shaders/qmm_q8.comp", &["-DQ2_0"]),
        ("qmmq16_q6_k", "shaders/qmm_q8.comp", &["-DQ6_K", "-DTN16"]),
        ("qmmq16_q8_0", "shaders/qmm_q8.comp", &["-DQ8_0", "-DTN16"]),
        ("qmmq16_q3_k", "shaders/qmm_q8.comp", &["-DQ3_K", "-DTN16"]),
        ("qmmq16_iq4_nl", "shaders/qmm_q8.comp", &["-DIQ4_NL", "-DTN16"]),
        ("qmmq16_iq4_xs", "shaders/qmm_q8.comp", &["-DIQ4_XS", "-DTN16"]),
        ("qmmq16_iq3_s", "shaders/qmm_q8.comp", &["-DIQ3_S", "-DTN16"]),
        ("qmmq16_iq3_xxs", "shaders/qmm_q8.comp", &["-DIQ3_XXS", "-DTN16"]),
        ("qmmq16_iq2_xs", "shaders/qmm_q8.comp", &["-DIQ2_XS", "-DTN16"]),
        ("qmmq16_iq2_s", "shaders/qmm_q8.comp", &["-DIQ2_S", "-DTN16"]),
        ("qmmq16_iq2_xxs", "shaders/qmm_q8.comp", &["-DIQ2_XXS", "-DTN16"]),
        ("qmmq16_iq1_s", "shaders/qmm_q8.comp", &["-DIQ1_S", "-DTN16"]),
        ("qmmq16_iq1_m", "shaders/qmm_q8.comp", &["-DIQ1_M", "-DTN16"]),
        ("qmmq16_nvfp4", "shaders/qmm_q8.comp", &["-DNVFP4", "-DTN16"]),
        ("qmmq16_ptq1_0", "shaders/qmm_q8.comp", &["-DPTQ1_0", "-DTN16"]),
        ("qmmq16_q5_0", "shaders/qmm_q8.comp", &["-DQ5_0", "-DTN16"]),
        ("qmmq16_q4_0", "shaders/qmm_q8.comp", &["-DQ4_0", "-DTN16"]),
        ("qmmq16_mxfp4", "shaders/qmm_q8.comp", &["-DMXFP4", "-DTN16"]),
        ("qmmq16_q2_0", "shaders/qmm_q8.comp", &["-DQ2_0", "-DTN16"]),
        ("qmvqr_q4_k", "shaders/qmv_q8r.comp", &["-DQ4_K"]),
        ("qmvqr_q5_k", "shaders/qmv_q8r.comp", &["-DQ5_K"]),
        ("qmvqr_q6_k", "shaders/qmv_q8r.comp", &["-DQ6_K"]),
        ("qmvqr_q8_0", "shaders/qmv_q8r.comp", &["-DQ8_0"]),
        ("qmvqr_q2_k", "shaders/qmv_q8r.comp", &["-DQ2_K"]),
        ("qmvqr_q3_k", "shaders/qmv_q8r.comp", &["-DQ3_K"]),
        ("qmvqr_nvfp4", "shaders/qmv_q8r.comp", &["-DNVFP4"]),
        ("qmvqr_q5_0", "shaders/qmv_q8r.comp", &["-DQ5_0"]),
        ("qmvqr_q4_0", "shaders/qmv_q8r.comp", &["-DQ4_0"]),
        ("qmvqr_q5_1", "shaders/qmv_q8r.comp", &["-DQ5_1"]),
        ("qmvqr_mxfp4", "shaders/qmv_q8r.comp", &["-DMXFP4"]),
        ("qmvqr_q2_0", "shaders/qmv_q8r.comp", &["-DQ2_0"]),
        ("qmvqr16_q4_k", "shaders/qmv_q8r.comp", &["-DQ4_K", "-DMAXB=16"]),
        ("qmvqr16_q5_k", "shaders/qmv_q8r.comp", &["-DQ5_K", "-DMAXB=16"]),
        ("qmvqr16_q6_k", "shaders/qmv_q8r.comp", &["-DQ6_K", "-DMAXB=16"]),
        ("qmvqr16_q8_0", "shaders/qmv_q8r.comp", &["-DQ8_0", "-DMAXB=16"]),
        ("qmvqr16_q2_k", "shaders/qmv_q8r.comp", &["-DQ2_K", "-DMAXB=16"]),
        ("qmvqr16_q3_k", "shaders/qmv_q8r.comp", &["-DQ3_K", "-DMAXB=16"]),
        ("qmvqr16_nvfp4", "shaders/qmv_q8r.comp", &["-DNVFP4", "-DMAXB=16"]),
        ("qmvqr16_q5_0", "shaders/qmv_q8r.comp", &["-DQ5_0", "-DMAXB=16"]),
        ("qmvqr16_q4_0", "shaders/qmv_q8r.comp", &["-DQ4_0", "-DMAXB=16"]),
        ("qmvqr16_q5_1", "shaders/qmv_q8r.comp", &["-DQ5_1", "-DMAXB=16"]),
        ("qmvqr16_mxfp4", "shaders/qmv_q8r.comp", &["-DMXFP4", "-DMAXB=16"]),
        ("qmvqr16_q2_0", "shaders/qmv_q8r.comp", &["-DQ2_0", "-DMAXB=16"]),
        ("qmvq_q4_k", "shaders/qmv_q8.comp", &["-DQ4_K"]),
        ("qmvqi_q4_k", "shaders/qmv_q8.comp", &["-DQ4_K", "-DID"]),
        ("qmvqi_q6_k", "shaders/qmv_q8.comp", &["-DQ6_K", "-DID"]),
        ("qmvqi_iq4_xs", "shaders/qmv_q8.comp", &["-DIQ4_XS", "-DID"]),
        ("qmvqi_iq3_s", "shaders/qmv_q8.comp", &["-DIQ3_S", "-DID"]),
        ("qmvqi_iq3_xxs", "shaders/qmv_q8.comp", &["-DIQ3_XXS", "-DID"]),
        ("qmvqi_iq2_xs", "shaders/qmv_q8.comp", &["-DIQ2_XS", "-DID"]),
        ("qmvqi_q8_0", "shaders/qmv_q8.comp", &["-DQ8_0", "-DID"]),
        ("qmvqi_q5_k", "shaders/qmv_q8.comp", &["-DQ5_K", "-DID"]),
        ("qmvqi_q2_k", "shaders/qmv_q8.comp", &["-DQ2_K", "-DID"]),
        ("qmvqi_q3_k", "shaders/qmv_q8.comp", &["-DQ3_K", "-DID"]),
        ("qmvqi_iq2_xxs", "shaders/qmv_q8.comp", &["-DIQ2_XXS", "-DID"]),
        ("qmvqi_iq2_s", "shaders/qmv_q8.comp", &["-DIQ2_S", "-DID"]),
        ("qmvqi_iq1_s", "shaders/qmv_q8.comp", &["-DIQ1_S", "-DID"]),
        ("qmvqi_iq1_m", "shaders/qmv_q8.comp", &["-DIQ1_M", "-DID"]),
        ("qmvqi_iq4_nl", "shaders/qmv_q8.comp", &["-DIQ4_NL", "-DID"]),
        ("qmvqi_mxfp4", "shaders/qmv_q8.comp", &["-DMXFP4", "-DID"]),
        ("qmvqi_q2_0", "shaders/qmv_q8.comp", &["-DQ2_0", "-DID"]),
        ("qmvq_q5_k", "shaders/qmv_q8.comp", &["-DQ5_K"]),
        ("qmvq_q6_k", "shaders/qmv_q8.comp", &["-DQ6_K"]),
        ("qmvq_q8_0", "shaders/qmv_q8.comp", &["-DQ8_0"]),
        ("qmvq_q2_k", "shaders/qmv_q8.comp", &["-DQ2_K"]),
        ("qmvq_q3_k", "shaders/qmv_q8.comp", &["-DQ3_K"]),
        ("qmvq_iq4_nl", "shaders/qmv_q8.comp", &["-DIQ4_NL"]),
        ("qmvq_iq4_xs", "shaders/qmv_q8.comp", &["-DIQ4_XS"]),
        ("qmvq_iq3_s", "shaders/qmv_q8.comp", &["-DIQ3_S"]),
        ("qmvq_iq3_xxs", "shaders/qmv_q8.comp", &["-DIQ3_XXS"]),
        ("qmvq_iq2_xs", "shaders/qmv_q8.comp", &["-DIQ2_XS"]),
        ("qmvq_iq2_s", "shaders/qmv_q8.comp", &["-DIQ2_S"]),
        ("qmvq_iq2_xxs", "shaders/qmv_q8.comp", &["-DIQ2_XXS"]),
        ("qmvq_iq1_s", "shaders/qmv_q8.comp", &["-DIQ1_S"]),
        ("qmvq_iq1_m", "shaders/qmv_q8.comp", &["-DIQ1_M"]),
        ("qmvq_nvfp4", "shaders/qmv_q8.comp", &["-DNVFP4"]),
        ("qmvq_ptq1_0", "shaders/qmv_q8.comp", &["-DPTQ1_0"]),
        ("qmvq_q5_0", "shaders/qmv_q8.comp", &["-DQ5_0"]),
        ("qmvq_q4_0", "shaders/qmv_q8.comp", &["-DQ4_0"]),
        ("qmvq_q5_1", "shaders/qmv_q8.comp", &["-DQ5_1"]),
        ("qmvq_mxfp4", "shaders/qmv_q8.comp", &["-DMXFP4"]),
        ("qmvq_q2_0", "shaders/qmv_q8.comp", &["-DQ2_0"]),
        ("qmmqg_q4_k", "shaders/qmm_q8.comp", &["-DQ4_K", "-DGROUPED"]),
        ("qmmqg_q5_k", "shaders/qmm_q8.comp", &["-DQ5_K", "-DGROUPED"]),
        ("qmmqg_q6_k", "shaders/qmm_q8.comp", &["-DQ6_K", "-DGROUPED"]),
        ("qmmqg_q8_0", "shaders/qmm_q8.comp", &["-DQ8_0", "-DGROUPED"]),
        ("qmmqg_q2_k", "shaders/qmm_q8.comp", &["-DQ2_K", "-DGROUPED"]),
        ("qmmqg_q3_k", "shaders/qmm_q8.comp", &["-DQ3_K", "-DGROUPED"]),
        ("qmmqg_iq4_nl", "shaders/qmm_q8.comp", &["-DIQ4_NL", "-DGROUPED"]),
        ("qmmqg_iq4_xs", "shaders/qmm_q8.comp", &["-DIQ4_XS", "-DGROUPED"]),
        ("qmmqg_iq3_s", "shaders/qmm_q8.comp", &["-DIQ3_S", "-DGROUPED"]),
        ("qmmqg_iq3_xxs", "shaders/qmm_q8.comp", &["-DIQ3_XXS", "-DGROUPED"]),
        ("qmmqg_iq2_xs", "shaders/qmm_q8.comp", &["-DIQ2_XS", "-DGROUPED"]),
        ("qmmqg_iq2_s", "shaders/qmm_q8.comp", &["-DIQ2_S", "-DGROUPED"]),
        ("qmmqg_iq2_xxs", "shaders/qmm_q8.comp", &["-DIQ2_XXS", "-DGROUPED"]),
        ("qmmqg_iq1_s", "shaders/qmm_q8.comp", &["-DIQ1_S", "-DGROUPED"]),
        ("qmmqg_iq1_m", "shaders/qmm_q8.comp", &["-DIQ1_M", "-DGROUPED"]),
        ("qmmqg_nvfp4", "shaders/qmm_q8.comp", &["-DNVFP4", "-DGROUPED"]),
        ("qmmqg_ptq1_0", "shaders/qmm_q8.comp", &["-DPTQ1_0", "-DGROUPED"]),
        ("qmmqg_q5_0", "shaders/qmm_q8.comp", &["-DQ5_0", "-DGROUPED"]),
        ("qmmqg_q4_0", "shaders/qmm_q8.comp", &["-DQ4_0", "-DGROUPED"]),
        ("qmmqg_q5_1", "shaders/qmm_q8.comp", &["-DQ5_1", "-DGROUPED"]),
        ("qmmqg_mxfp4", "shaders/qmm_q8.comp", &["-DMXFP4", "-DGROUPED"]),
        ("qmmqg_q2_0", "shaders/qmm_q8.comp", &["-DQ2_0", "-DGROUPED"]),
        ("deltanet_step_128", "shaders/deltanet_step.comp", &["-DHD128"]),
        ("deltanet_chunk_128", "shaders/deltanet_chunk.comp", &["-DHD128"]),
        ("deltanet_step_tok16", "shaders/deltanet_step_tok.comp", &["-DCL=16u"]),
        ("shortconv_step_snap", "shaders/shortconv_step.comp", &["-DSNAP"]),
        ("ssm_conv_silu_d3", "shaders/ssm_conv_silu.comp", &["-DDCONV3"]),
        ("ssm_conv_silu_sec", "shaders/ssm_conv_silu.comp", &["-DSECTION"]),
        ("gdp_step_kh", "shaders/gdp_step.comp", &["-DKEY_HEADS"]),
        ("gdp_step_vd", "shaders/gdp_step.comp", &["-DVECTOR_DECAY"]),
    ];
    for (name, src, defs) in variants {
        println!("cargo:rerun-if-changed={src}");
        jobs.push((name.to_string(), src.to_string(), defs.iter().map(|d| d.to_string()).collect()));
    }
    // 4-bit KV cache (OCAK_KV_QUANT=q4 / k8v4): a `_q4` (K and V 4-bit) and a `_v4` (V only) twin of every module that reads or writes the paged KV cache; the
    // pipeline table picks one set at startup (see `kv_spv!` in pipelines.rs).
    let kv_modules = [
        "kv_write",
        "attention",
        "attention_wide",
        "attention_split",
        "attention_split_wide",
        "attention_split_gqa4",
        "attention_split_gqa4_n1",
        "attention_split_gqa8",
        "attention_split_gqa4_wide",
        "attn_sparse",
        "attn_sparse_f2",
        "attention_prefill_128",
        "attention_prefill_256",
        "attention_prefill_512",
        "attention_prefill_256_48k",
        "attention_prefill_256_32k",
        "attention_prefill_128q",
        "attention_prefill_256q",
        "attention_prefill_512q",
        "attention_prefill_256ql",
        "attention_prefill_512ql",
        "attention_prefill_256ql_p16",
        "attention_prefill_128_p16",
        "attention_prefill_128q_p16",
        "attention_prefill_256q_p16",
        "attention_prefill_512q_p16",
        "attention_prefill_512q_f2",
        "attention_prefill_128_f2",
        "attention_prefill_256_f2",
        "attention_prefill_128q_f2",
        "attention_prefill_256q_f2",
        "attention_prefill_128qs_f2",
    ];
    let twins: Vec<(String, String, Vec<String>)> = jobs
        .iter()
        .filter(|(n, _, _)| kv_modules.contains(&n.as_str()))
        .map(|(n, src, defs)| {
            let mut d = defs.clone();
            d.push("-DKV_K4".to_string());
            d.push("-DKV_V4".to_string());
            (format!("{n}_q4"), src.clone(), d)
        })
        .collect();
    assert_eq!(twins.len(), kv_modules.len(), "every KV module needs a 4-bit twin");
    // K8+V4 (OCAK_KV_QUANT=k8v4): K stays 8-bit, V is 4-bit.
    let v4_twins: Vec<(String, String, Vec<String>)> = jobs
        .iter()
        .filter(|(n, _, _)| kv_modules.contains(&n.as_str()))
        .map(|(n, src, defs)| {
            let mut d = defs.clone();
            d.push("-DKV_V4".to_string());
            (format!("{n}_v4"), src.clone(), d)
        })
        .collect();
    // K4+V2 (OCAK_KV_QUANT=hk4v2): K is 4-bit (5 words), V is 2-bit (3 words) — 2.25x smaller than Q8.
    let k4v2_twins: Vec<(String, String, Vec<String>)> = jobs
        .iter()
        .filter(|(n, _, _)| kv_modules.contains(&n.as_str()))
        .map(|(n, src, defs)| {
            let mut d = defs.clone();
            d.push("-DKV_K4".to_string());
            d.push("-DKV_V2".to_string());
            (format!("{n}_k4v2"), src.clone(), d)
        })
        .collect();
    jobs.extend(v4_twins);
    jobs.extend(twins);
    jobs.extend(k4v2_twins);
    // One tiled-prefill matmul source, specialised per weight format.
    let tiled = [
        ("q4_k", "Q4_K"),
        ("q5_k", "Q5_K"),
        ("q6_k", "Q6_K"),
        ("q2_k", "Q2_K"),
        ("q3_k", "Q3_K"),
        ("q8_0", "Q8_0"),
        ("q4_0", "Q4_0"),
        ("f16", "F16"),
        ("f32", "F32"),
        ("iq3_s", "IQ3_S"),
        ("iq3_xxs", "IQ3_XXS"),
        ("iq2_xs", "IQ2_XS"),
        ("iq2_s", "IQ2_S"),
        ("iq2_xxs", "IQ2_XXS"),
        ("iq1_s", "IQ1_S"),
        ("iq1_m", "IQ1_M"),
        ("iq4_xs", "IQ4_XS"),
        ("iq4_nl", "IQ4_NL"),
        ("bf16", "BF16"),
        ("nvfp4", "NVFP4"),
        ("ptq1_0", "PTQ1_0"),
        ("q5_0", "Q5_0"),
        ("q5_1", "Q5_1"),
        ("mxfp4", "MXFP4"),
        ("q2_0", "Q2_0"),
    ];
    let src = "shaders/qmm_tiled.comp";
    println!("cargo:rerun-if-changed={src}");
    println!("cargo:rerun-if-changed=shaders/dequant8.glsl");
    println!("cargo:rerun-if-changed=shaders/qmv_multi.comp");
    println!("cargo:rerun-if-changed=shaders/qmv_id_multi.comp");
    // kind 0 = tiled, 1 = grouped tiled, 2 = small-batch matvec, 3 = MoE id matvec
    for (name, def, kind) in tiled.iter().flat_map(|&(n, d)| [(n, d, 0), (n, d, 1), (n, d, 2), (n, d, 3)]) {
        let prefix = ["qmmt", "qmmg", "qmvm", "qmvi"][kind];
        let src = match kind {
            2 => "shaders/qmv_multi.comp",
            3 => "shaders/qmv_id_multi.comp",
            _ => src,
        };
        let gdef = if kind == 1 { "-DGROUPED" } else { "-DUNGROUPED" };
        jobs.push((
            format!("{prefix}_{name}"),
            src.to_string(),
            vec![format!("-D{def}"), gdef.to_string()],
        ));
        if kind < 2 && !matches!(name, "f16" | "f32" | "bf16") {
            jobs.push((
                format!("{prefix}_{name}_p16"),
                src.to_string(),
                vec![format!("-D{def}"), gdef.to_string(), "-DPACK16".to_string()],
            ));
        }
    }

    let compiler = if has_glslc {
        Compiler::Glslc("glslc")
    } else if has_usr_glslc {
        Compiler::Glslc("/usr/bin/glslc")
    } else {
        Compiler::Glslang
    };
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len().max(1));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((name, src, defs)) = jobs.get(i) else { break };
                compile(&compiler, name, src, defs, &out_dir.join(format!("{name}.spv")));
            });
        }
    });
}

enum Compiler {
    Glslc(&'static str),
    Glslang,
}

fn compile(c: &Compiler, name: &str, src: &str, defs: &[String], dst: &Path) {
    let status = match c {
        Compiler::Glslc(bin) => {
            let st = Command::new(bin)
                .args(["--target-env=vulkan1.3", "-O"])
                .args(defs)
                .args([src, "-o"])
                .arg(dst)
                .status()
                .expect("failed to invoke glslc");
            if st.success() {
                st
            } else {
                // Older spirv-opt builds reject newer capabilities (e.g. the VALVE mixed-float dot
                // in the *_f2 attention variants): fall back to an unoptimized module.
                println!("cargo:warning=glslc -O failed on {name}; retrying without optimization");
                Command::new(bin)
                    .args(["--target-env=vulkan1.3"])
                    .args(defs)
                    .args([src, "-o"])
                    .arg(dst)
                    .status()
                    .expect("failed to invoke glslc")
            }
        }
        Compiler::Glslang => Command::new("glslangValidator")
            .args(["-V", "--target-env", "vulkan1.3"])
            .args(defs)
            .arg("-o")
            .arg(dst)
            .arg(src)
            .status()
            .expect("failed to invoke glslangValidator"),
    };
    assert!(status.success(), "shader compilation failed on {src} ({name})");
    let _ = fs::metadata(dst).expect("spv missing");
}
