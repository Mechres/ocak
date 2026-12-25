# Benchmarks

Hardware: AMD Ryzen 5 5600, Radeon RX 6700 XT 12 GB (RDNA 2, `gfx1031`), 32 GB RAM, Linux with
Mesa RADV (Vulkan) and ROCm (HIP). Measured on 2026-12-24/25 (idle GPU, one model per process, median of three runs after a
warm-up run) at commit `09c09ab` (Vulkan) and `09ed683` (HIP). Exceptions: rows marked 2026-12-14 are from commit
`a1b0e4b`, and Flint, SenseNova Loop, GigaChat 4, Raon-1, Relic-Y2K and LFM2.5-24B were measured once,
earlier on 2026-12-24, ZAYA1.5 and Nemotron-Labs-Diffusion on 2026-12-25. Command:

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
| **Qwen4-35B-A3B UD-IQ4_XS** (experts in VRAM + host) | `qwen4exp` (MoE) | 29.84 GiB | **892** | **101** | 100% |
| Bienenelfe Mini 12B Q4_K_M | `bienenelfe1` (MoE) | 7.45 GiB | 6341 | 183 | |
| ZAYA1.5-8B-Diffusion Q4_K_M | `zaya1` (MoE) | 5.23 GiB | 5570 | 183 | |
| Gemma 3 1B Q4_K_M (2026-12-14) | `gemma3` | 0.75 GiB | 5374 | 261 | |
| Qwen3-ASR-1.7B Q8_0 | `qwen3vl` | 2.02 GiB | 5058 | 166 | |
| LFM3-1.7B-AD Q6_K | `lfm3` | 1.48 GiB | 4959 | 195 | |
| Qwen3-1.7B Q4_K_M | `qwen3` | 1.03 GiB | 4777 | 233 | |
| Qwen3-VL-2B Q4_K_M | `qwen3vl` | 1.03 GiB | 4768 | 233 | |
| LFM2.5-8B-A1B Q4_K_M | `lfm2moe` (MoE) | 4.80 GiB | 4213 | 266 | |
| MiniCPM5-2B Q4_K_M | `llama` | 1.45 GiB | 3437 | 184 | |
| LFM2.5-2.6B Q4_K_M | `lfm2` | 1.56 GiB | 3348 | 184 | |
| Gemma 4 E2B Q4_K_M (2026-12-14) | `gemma4` | 2.89 GiB | 2721 | 144 | |
| Nemotron-Labs-Diffusion-3B Q4_K_M (143 without drafts) | `mistral3` | 2.21 GiB | 2567 | 320 | 95% |
| Gemma 3 4B Q4_K_M | `gemma3` | 2.32 GiB | 2520 | 116 | |
| MiniCPM5-15B-A2.5B Q4_K_M | `minicpm5_moe` (MoE) | 8.49 GiB | 2453 | 158 | |
| Qwen3.5-4B Q4_K_M | `qwen35` | 2.55 GiB | 2275 | 106 | |
| Qwen3-VL-4B Q4_K_M (2026-12-14) | `qwen3vl` | 2.33 GiB | 2265 | 113 | |
| Qwen3-4B Q4_K_M (2026-12-14) | `qwen3` | 2.33 GiB | 2250 | 113 | |
| Sharp-Spark-X2.5-4B Q4_K_XL | `spark2_5` | 2.49 GiB | 2073 | 108 | |
| Gemma 4 E4B Q4_K_M | `gemma4` | 4.64 GiB | 1893 | 90 | |
| gpt-oss-20b Q4_K_M | `gpt-oss` (MoE) | 10.83 GiB | 1683 | 109 | |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL (experts in VRAM + host) | `gemma4` (MoE) | 13.27 GiB | 1428 | 77 | |
| Nanbeige4.3-3B Q4_K_M | `nanbeige` (22x2 looped) | 2.60 GiB | 1264 | 69 | |
| LFM2.5-24B-A2B Q4_K_M (experts in VRAM + host; 112-142 in chat answers) | `lfm2moe` (MoE) | 13.53 GiB | 1245 | 150 | |
| Qwopus3.5-9B Q4_K_M | `qwen35` | 5.24 GiB | 1187 | 63 | |
| Qwen3-VL-8B Q4_K_M (2026-12-14) | `qwen3vl` | 4.68 GiB | 1135 | 67 | |
| Nemotron-Labs-Diffusion-8B Q4_K_M (67 without drafts) | `dream` | 4.84 GiB | 1114 | 169 | 95% |
| Ornith-1.5-9B Q4_K_M (2026-12-14) | `qwen35` | 5.38 GiB | 1122 | 122 | 98% |
| Xing4.0-29B-A4B IQ3_M | `xing4_0` (MoE) | 12.92 GiB | 1054 | 56 | |
| Nemotron-Labs-Cascade-3-30B-A3B IQ4_XS (experts in VRAM + host) | `nemotron_h_moe` (MoE) | 16.96 GiB | 1074 | 89 | |
| Qwen3-30B-A3B Q4_K_M (experts in VRAM + host) | `qwen3moe` (MoE) | 17.28 GiB | 977 | 91 | |
| Ornith-1.5-35B Q4_K_M (experts in VRAM + host) | `qwen35moe` (MoE) | 20.22 GiB | 914 | 69 | |
| Dory 2.0 4B Q4_K_M (4 loops) | `dory2` (looped) | 2.57 GiB | 858 | 49 | |
| GLM-4.7-Flash IQ4_XS (experts in VRAM + host) | `deepseek2` (MoE) | 15.15 GiB | 809 | 63 | |
| GigaChat4-37B-A4B Q4_K_M (experts in VRAM + host) | `gigachat4` (MoE) | 21.66 GiB | 796 | 49 | |
| Gemma 4 12B Q4_K_M | `gemma4` | 6.63 GiB | 763 | 44 | |
| Raon-1 mini Q4_K_M (experts in VRAM + host) | `raon1` (MoE) | 18.33 GiB | 746 | 70 | |
| Flint 1.1 40B Q4_K_M (experts in VRAM + host) | `flint` (MoE) | 21.78 GiB | 676 | 83 | |
| SenseNova Loop 9B Q4_K_M | `sensenova_loop` (looped) | 5.42 GiB | 623 | 81 | 100% |
| Nemotron 3.5 Bolt 74B-A9B 24GB (experts in VRAM + host) | `nemotron_h_moe` (MoE) | 20.51 GiB | 538 | 42 | |
| Inkling-2-Mini Q4_K_XL | `inkling2_loop` (MoE) | 16.42 GiB | 499 | 47 | |
| Ternary-Bonsai-2.5-27B PTQ1_0 | `qwen35` | 5.80 GiB | 368 | 57 | 100% |
| Qwen3.8-27B UD-IQ2_S (2026-12-14) | `qwen35` | 7.80 GiB | 358 | 36 | |
| RVN IQ2_S | `qwen35` | 9.14 GiB | 346 | 69 | 100% |
| Relic-Y2K 20B Q4_K_M (larger than VRAM: the CPU computes a part) | `aion` | 13.95 GiB | 334 | 11 | |
| Muse Glimmer 1.5 30B Q4_K (larger than VRAM; DFlash-2) | `muse-glimmer` | 14.61 GiB | 272 | 35 | 100% (DFlash) |
| NemoChonk-Nano-95B-A7B IQ2_S (experts in VRAM + host + CPU) | `nemochonk` (MoE) | 26.81 GiB | 165 | 40 | |

Qwen4-35B-A3B `UD-IQ4_XS` reaches up to **531k tokens** of Q8 KV context on this 12 GB card (raw
indexer keys in GTT, `OCAK_QWEN4_RAW_GTT=1` by default); after an 11k-token prompt it decodes at
about 58 tok/s, and at 131k context (`OCAK_QWEN4_GROW=0`) at ~70 tok/s. Its decode speed varies most between runs
(78-107 tok/s in the same test, every MTP draft accepted) and is lower on text that is harder to predict.

Speech to text (`ocak asr`, model already loaded, greedy, 2026-12-25; an English audiobook chapter):

| Model | 17 s clip | 5 minutes | 20 minutes |
| :--- | ---: | ---: | ---: |
| Parakeet TDT 0.6B v3 Q8_0 | 0.23 s | 1.3 s | 5.3 s (225x real time) |
| Cohere Transcribe 2.0 Q8_0 | 0.25 s | 2.9 s | 11.6 s (103x real time) |
| Cohere Transcribe 2.0 nano Q8_0 | 0.12 s | 1.3 s | 5.3 s (226x real time) |
| Whisper large-v3-turbo Q8_0 | 0.64 s | | 32.9 s (36x real time) |
| Whisper large-v3-turbo Q4_K_M | 0.64 s | 7.8 s | |
| Whisper large-v3 Q4_K_M | 1.32 s | 13.9 s | |
| Whisper small Q4_K_M | 0.44 s | 4.2 s | |
| Whisper base Q4_K_M | 0.22 s | 1.8 s | |
| Whisper tiny.en Q4_K_M | 0.16 s | 1.3 s | |
| Qwen3-ASR-1.7B Q8_0 | 0.88 s | | 41.8 s (29x real time) |

On the 20 minutes, Parakeet, both Cohere models, Whisper turbo and Qwen3-ASR all got 96% to 97% of the book's words. On the CPU (Ryzen 5 5600) Whisper turbo
needs about 10 s per 30 s window, and Parakeet 33 s and Cohere Transcribe 2.0 63 s (nano 17 s) for the 5 minutes.

DiffusionGemma 26B-A4B Q4_K_M (experts in VRAM + host) writes 256 tokens at a time, so it has no row above. Six short
prompts with two seeds each (`ocak run --no-think`, 2026-12-25): 10 tokens per step and 32 tok/s on average, 16 to 58 per
block; a step takes 290 to 340 ms, 450 ms after an 11,400-token prompt, which was read at 566 tok/s.

## HIP (`--backend hip`)

| Model | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | ---: | ---: | :---: |
| Gemma 3 1B Q4_K_M (2026-12-14) | 6539 | 203 | |
| LFM3-1.7B-AD Q6_K | 3983 | 168 | |
| Qwen3-ASR-1.7B Q8_0 (2026-12-14) | 3572 | 113 | |
| Qwen3-VL-2B Q4_K_M (2026-12-14) | 3319 | 140 | |
| Qwen3-1.7B Q4_K_M | 3309 | 141 | |
| LFM2.5-2.6B Q4_K_M | 3022 | 157 | |
| LFM2.5-8B-A1B Q4_K_M | 2622 | 211 | |
| MiniCPM5-2B Q4_K_M | 2509 | 139 | |
| Gemma 4 E2B Q4_K_M (2026-12-14) | 2226 | 84 | |
| Gemma 3 4B Q4_K_M | 1914 | 86 | |
| Qwen3.5-4B Q4_K_M | 1877 | 90 | |
| Qwen3-VL-4B Q4_K_M (2026-12-14) | 1428 | 85 | |
| Qwen3-4B Q4_K_M (2026-12-14) | 1428 | 85 | |
| Gemma 4 E4B Q4_K_M | 1331 | 58 | |
| MiniCPM5-15B-A2.5B Q4_K_M | 1189 | 127 | |
| Qwopus3.5-9B Q4_K_M | 1028 | 57 | |
| Qwen3-VL-8B Q4_K_M (2026-12-14) | 877 | 55 | |
| gpt-oss-20b Q4_K_M | 819 | 99 | |
| Nanbeige4.3-3B Q4_K_M | 792 | 55 | |
| Gemma 4 12B Q4_K_M | 580 | 31 | |
| Qwen3-30B-A3B Q4_K_M | 449 | 34 | |
| Xing4.0-29B-A4B IQ3_M | 362 | 35 | |
| Ternary-Bonsai-2.5-27B PTQ1_0 | 310 | 26 | 100% |
| RVN IQ2_S | 291 | 55 | 100% |
| Inkling-2-Mini Q4_K_XL | 275 | 36 | |

Note: Models whose weights exceed free VRAM on HIP (`Ornith-1.5-9B`, `Qwen3.8-27B`)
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
