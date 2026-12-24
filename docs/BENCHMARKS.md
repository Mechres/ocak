# Benchmarks

Hardware: AMD Ryzen 5 5600, Radeon RX 6700 XT 12 GB (RDNA 2, `gfx1031`), 32 GB RAM, Linux with
Mesa RADV (Vulkan) and ROCm (HIP). Measured on 2026-12-14 at commit `a1b0e4b` (idle GPU) with

```bash
ocak bench --prompt-tokens 512 --decode-tokens 64 [--backend hip]
```

*Prefill* is a 512-token prompt; *decode* is 64 tokens generated right after it (so attention
already spans ~512 tokens; short-prompt decode is faster). *MTP* shows draft tokens accepted
when a model has a speculative-decoding head; its decode number includes the speed-up. Treat
differences under ~5% as run-to-run clock/thermal noise.

## Vulkan (default backend)

| Model | Architecture | Size | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B UD-IQ4_XS** | `qwen4exp` (MoE) | 29.84 GiB | **582** | **79** | 100% |
| Gemma 3 1B Q4_K_M | `gemma3` | 0.75 GiB | 5374 | 261 | |
| Qwen3-ASR-1.7B Q8_0 | `qwen3vl` | 2.02 GiB | 4914 | 163 | |
| LFM3-1.7B-AD Q6_K | `lfm3` | 1.48 GiB | 4746 | 194 | |
| Qwen3-1.7B Q4_K_M | `qwen3` | 1.03 GiB | 4563 | 226 | |
| Qwen3-VL-2B Q4_K_M | `qwen3vl` | 1.03 GiB | 4547 | 227 | |
| LFM2.5-8B-A1B Q4_K_M (2026-12-24) | `lfm2moe` (MoE) | 4.80 GiB | 4125 | 263 | |
| MiniCPM5-2B Q4_K_M | `llama` | 1.45 GiB | 3273 | 182 | |
| LFM2.5-2.6B Q4_K_M | `lfm2` | 1.56 GiB | 3167 | 184 | |
| Gemma 4 E2B Q4_K_M | `gemma4` | 2.89 GiB | 2721 | 144 | |
| Gemma 3 4B Q4_K_M | `gemma3` | 2.32 GiB | 2456 | 115 | |
| Qwen3-VL-4B Q4_K_M | `qwen3vl` | 2.33 GiB | 2265 | 113 | |
| Qwen3-4B Q4_K_M | `qwen3` | 2.33 GiB | 2250 | 113 | |
| Qwen3.5-4B Q4_K_M | `qwen35` | 2.55 GiB | 2240 | 106 | |
| Sharp-Spark-X2.5-4B Q4_K_XL (2026-12-24) | `spark2_5` | 2.49 GiB | 2005 | 107 | |
| Gemma 4 E4B Q4_K_M | `gemma4` | 4.64 GiB | 1744 | 89 | |
| LFM2.5-24B-A2B Q4_K_M (2026-12-24, experts in VRAM + host; 112-142 in chat answers) | `lfm2moe` (MoE) | 13.53 GiB | 1245 | 150 | |
| Nanbeige4.3-3B Q4_K_M | `nanbeige` (22x2 looped) | 2.60 GiB | 1211 | 67 | |
| Qwopus3.5-9B Q4_K_M | `qwen35` | 5.24 GiB | 1158 | 63 | |
| Qwen3-VL-8B Q4_K_M | `qwen3vl` | 4.68 GiB | 1135 | 67 | |
| Ornith-1.5-9B Q4_K_M | `qwen35` | 5.38 GiB | 1122 | 122 | 98% |
| Xing4.0-29B-A4B IQ3_M | `xing4_0` (MoE) | 12.92 GiB | 884 | 54 | |
| Gemma 4 12B Q4_K_M | `gemma4` | 6.63 GiB | 680 | 43 | |
| MiniCPM5-15B-A2.5B Q4_K_M | `minicpm5_moe` (MoE) | 8.49 GiB | 570 | 69 | |
| Inkling-2-Mini Q4_K_XL | `inkling2_loop` (MoE) | 16.42 GiB | 477 | 44 | |
| Qwen3-30B-A3B Q4_K_M | `qwen3moe` (MoE) | 17.28 GiB | 427 | 84 | |
| Qwen3.8-27B UD-IQ2_S | `qwen35` | 7.80 GiB | 358 | 36 | |
| RVN IQ2_S | `qwen35` | 9.14 GiB | 344 | 69 | 100% |
| Ternary-Bonsai-2.5-27B PTQ1_0 | `qwen35` | 5.80 GiB | 329 | 37 | 100% |

Qwen4-35B-A3B `UD-IQ4_XS` reaches up to **531k tokens** of Q8 KV context on this 12 GB card (raw
indexer keys in GTT, `OCAK_QWEN4_RAW_GTT=1` by default); after an 11k-token prompt it decodes at
about 58 tok/s, and at 131k context (`OCAK_QWEN4_GROW=0`) at ~70 tok/s. Newer builds (v0.15+) also
improved Qwen4 prefill to **784 tok/s** and added `nemotron_h_moe` (Cascade-3 30B, Bolt 74B),
`nemochonk` (95B), `gpt-oss` (20B), `deepseek2` (GLM-4.7-Flash), and `muse-glimmer` (30B) — see
the [README performance table](../README.md#performance) for those numbers.

Qwen3-ASR-1.7B transcribes a short clip in about 1.5 s end to end.

## HIP (`--backend hip`)

| Model | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | ---: | ---: | :---: |
| Gemma 3 1B Q4_K_M | 6539 | 203 | |
| LFM3-1.7B-AD Q6_K | 3988 | 167 | |
| Qwen3-ASR-1.7B Q8_0 | 3572 | 113 | |
| Qwen3-VL-2B Q4_K_M | 3319 | 140 | |
| Qwen3-1.7B Q4_K_M | 3318 | 139 | |
| LFM2.5-2.6B Q4_K_M | 3035 | 157 | |
| MiniCPM5-2B Q4_K_M | 2513 | 139 | |
| Gemma 4 E2B Q4_K_M | 2226 | 84 | |
| Gemma 3 4B Q4_K_M | 1922 | 85 | |
| Qwen3.5-4B Q4_K_M | 1885 | 90 | |
| Qwen3-VL-4B Q4_K_M | 1428 | 85 | |
| Qwen3-4B Q4_K_M | 1428 | 85 | |
| Gemma 4 E4B Q4_K_M | 1337 | 58 | |
| MiniCPM5-15B-A2.5B Q4_K_M | 1186 | 126 | |
| Qwopus3.5-9B Q4_K_M | 1031 | 57 | |
| Qwen3-VL-8B Q4_K_M | 877 | 55 | |
| Nanbeige4.3-3B Q4_K_M | 796 | 56 | |
| Gemma 4 12B Q4_K_M | 581 | 31 | |
| Qwen3-30B-A3B Q4_K_M | 457 | 37 | |
| Inkling-2-Mini Q4_K_XL | 403 | 36 | |
| Xing4.0-29B-A4B IQ3_M | 356 | 34 | |
| Ternary-Bonsai-2.5-27B PTQ1_0 | 301 | 26 | 100% |

Note: Models whose weights exceed free VRAM on HIP (`Ornith-1.5-9B`, `Qwen3.8-27B`, `RVN-IQ2_S`)
or architectures without a HIP path yet automatically fall back to Vulkan (`qwen4exp` gained an
initial native HIP executor after this snapshot; see issue #12 for status).
Vulkan is faster for most models and remains the default; HIP is faster for short prompts on some
dense models (and for `MiniCPM5-15B-A2.5B` when Vulkan spills experts).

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
`ocak run --raw --max-ctx 8192 --prompt-file long.txt`, since `ocak bench` uses a 2048-token
context.
