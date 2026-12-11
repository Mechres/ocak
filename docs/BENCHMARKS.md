# Benchmarks

Hardware: AMD Ryzen 5 5600, Radeon RX 6700 XT 12 GB (RDNA 2, `gfx1031`), 32 GB RAM, Linux with
Mesa RADV (Vulkan) and ROCm (HIP). Measured on 2026-11-30 at commit `e2fe91a` with

```bash
ocak bench --prompt-tokens 512 --decode-tokens 64 [--backend hip]
```

*Prefill* is a 512-token prompt; *decode* is 64 tokens generated right after it (so attention
already spans ~512 tokens; short-prompt decode is faster). *MTP* shows draft tokens accepted
when a model has a speculative-decoding head; its decode number includes the speed-up. The
desktop was in use during these runs (the GPU was 10-17% busy with other work), which lowers
prefill by up to ~10-15% compared with an idle GPU; treat differences under ~5% as noise.

## Vulkan (default backend)

| Model | Architecture | Size | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | :--- | ---: | ---: | ---: | :---: |
| LFM3-1.7B-AD Q6_K | `lfm3` | 1.48 GiB | 3785 | 181 | |
| MiniCPM5-2B Q4_K_M | `llama` | 1.45 GiB | 2780 | 160 | |
| LFM2.5-2.6B Q4_K_M | `lfm2` | 1.56 GiB | 2615 | 163 | |
| Qwen3.5-4B Q4_K_M | `qwen35` | 2.55 GiB | 2030 | 125 | 30% |
| Nanbeige4.3-3B Q4_K_M | `nanbeige` (22x2 looped) | 2.60 GiB | 1177 | 81 | |
| Qwopus3.5-9B Q4_K_M | `qwen35` | 5.24 GiB | 1033 | 60 | |
| Ornith-1.5-9B Q4_K_M | `qwen35` | 5.38 GiB | 1001 | 113 | 98% |
| Ternary-Bonsai-2.5-27B PTQ1_0 | `qwen35` | 5.80 GiB | 342 | 34 | 100% |
| Qwen3.8-27B UD-IQ2_S | `qwen35` | 7.80 GiB | 306 | 36 | |
| MiniCPM5-15B-A2.5B Q4_K_M | `minicpm5_moe` (MoE) | 8.49 GiB | 2102 | 156 | |
| RVN IQ2_S | `qwen35` | 9.14 GiB | 284 | 66 | 100% |
| Qwen3.8-27B i1-Q2_K | `qwen35` | 10.12 GiB | 321 | 56 | 100% |
| Xing4.0-29B-A4B IQ3_XXS | `xing4_0` (MoE) | 10.79 GiB | 985 | 42 | |
| Xing4.0-29B-A4B IQ3_M | `xing4_0` (MoE) | 12.92 GiB | 905 | 36 | |
| Inkling-2-Mini Q4_K_XL | `inkling2_loop` (MoE) | 16.42 GiB | 594 | 26 | |
| Qwen3-30B-A3B Q4_K_M | `qwen3moe` (MoE) | 17.28 GiB | 416 | 75 | |
| Qwen4-35B-A3B Q4_K_M | `qwen4exp` (MoE) | 33.53 GiB | 548 | 70 | 100% |

The Qwen4 row was re-measured on 2026-12-05 for v0.4.2 (median of three runs). After an 11k-token prompt Qwen4
decodes at about 58 tok/s.

Qwen3-ASR-1.7B transcribes a short clip in about 1.5 s end to end.

## HIP (`--backend hip`)

| Model | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | ---: | ---: | :---: |
| LFM3-1.7B-AD Q6_K | 3677 | 154 | |
| MiniCPM5-2B Q4_K_M | 2303 | 127 | |
| LFM2.5-2.6B Q4_K_M | 2789 | 149 | |
| Qwen3.5-4B Q4_K_M | 1797 | 87 | |
| Nanbeige4.3-3B Q4_K_M | 796 | 62 | |
| Qwopus3.5-9B Q4_K_M | 994 | 56 | |
| Ornith-1.5-9B Q4_K_M | 977 | 75 | 98% |
| Ternary-Bonsai-2.5-27B PTQ1_0 | 297 | 25 | 100% |
| Qwen3.8-27B UD-IQ2_S | 303 | 30 | |
| MiniCPM5-15B-A2.5B Q4_K_M | 1183 | 127 | |
| RVN IQ2_S | 275 | 50 | 100% |
| Qwen3.8-27B i1-Q2_K | 287 | 27 (43 with MTP) | see note |
| Xing4.0-29B-A4B IQ3_XXS | 158 | 23 | |
| Xing4.0-29B-A4B IQ3_M | 152 | 22 | |
| Inkling-2-Mini Q4_K_XL | 100 | 16 | |

Qwen3.8-27B i1-Q2_K only fits its MTP head on HIP when about 600 MiB of VRAM is free after
loading; with other programs using VRAM, MTP is turned off (decode 27 instead of ~43 tok/s).
Vulkan is faster for most models and remains the default; HIP is faster for short prompts on some
dense models.

## Compared with llama.cpp

The current, reproducible comparison (both commit ids, method, more models, speculative decoding,
longer prompts) is in [COMPARISON.md](COMPARISON.md). Below is an earlier run against llama.cpp
`d1e573195` (September), same machine and session, Vulkan backend with flash attention
(`llama-bench -ngl 99 -fa on`; prefill `-p 512`, decode `-n 64 -d 512`):

| Model | Prefill: Ocak / llama.cpp | Decode: Ocak / llama.cpp |
| :--- | ---: | ---: |
| MiniCPM5-2B Q4_K_M | 2780 / 3379 (−18%) | 160 / 168 (−5%) |
| LFM2.5-2.6B Q4_K_M | 2615 / 2932 (−11%) | 163 / 161 (+1%) |
| Qwen3.5-4B Q4_K_M | 1880 / 1660 (+13%) | 100 / 89 (+12%) |
| Qwopus3.5-9B Q4_K_M | 1033 / 944 (+9%) | 60 / 57 (+5%) |
| Qwen3.8-27B UD-IQ2_S | 306 / 243 (+26%) | 36.3 / 28.6 (+27%) |

Ocak is ahead on the Qwen3.5-family hybrid models (their recurrent layers and MTP are native),
level on small-model decode, and behind on small dense models' prefill, where llama.cpp's Q4_K
matmul is faster ([PERFORMANCE.md](PERFORMANCE.md) has the per-kernel comparison). On an idle GPU
Ocak's MiniCPM5 prefill measured 3194 tok/s (−5%). llama.cpp cannot load the Xing GGUFs used
here (they lack the MTP tensors its loader expects) and does not support Inkling.

## Reproducing

```bash
ocak bench --prompt-tokens 512 --decode-tokens 64            # all models in ~/models
ocak bench --filter Qwen3.5 --prompt-tokens 512 --decode-tokens 64
ci/gpu_check.sh --bench                                      # compare with ci/bench-baseline*.md
```

The first model of a run starts on a cold GPU clock and can read lower; benchmark one model at a
time (`--filter`) or repeat. Close other GPU users. For long contexts use
`ocak run --max-ctx 8192 --prompt "$(cat long.txt)"`, since `ocak bench` uses a 2048-token
context.
