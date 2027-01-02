# Benchmarks

Hardware: AMD Ryzen 5 5600, Radeon RX 6700 XT 12 GB (RDNA 2, `gfx1031`), 32 GB RAM, Linux with
Mesa RADV (Vulkan) and ROCm (HIP). Measured on 2026-12-29 after v0.21.0 (idle GPU, one model per process, median of three
runs after a warm-up run). Not repeated then: rows marked 2026-12-14; LFM2.5-24B, Flint, SenseNova Loop, GigaChat 4, Raon-1,
Relic-Y2K, Qwen3-VL-2B and Qwen3-ASR (2026-12-24/25); ZAYA1.5 and Nemotron-Labs-Diffusion (2026-12-25); Neutrino-2 (2026-12-27).
Command:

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
| Neutrino-2 (packed) | `inkling2_loop` (MoE) | 4.87 GiB | 1386 | 67 | |
| **Qwen4-35B-A3B UD-IQ4_XS** (experts in VRAM + host) | `qwen4exp` (MoE) | 29.84 GiB | **949** | **108** | 100% |
| Bienenelfe Mini 12B Q4_K_M | `bienenelfe1` (MoE) | 7.45 GiB | 6388 | 222 | |
| ZAYA1.5-8B-Diffusion Q4_K_M | `zaya1` (MoE) | 5.23 GiB | 5570 | 183 | |
| Gemma 3 1B Q4_K_M (2026-12-14) | `gemma3` | 0.75 GiB | 5374 | 261 | |
| Qwen3-ASR-1.7B Q8_0 | `qwen3vl` | 2.02 GiB | 5058 | 166 | |
| LFM3-1.7B-AD Q6_K | `lfm3` | 1.48 GiB | 4924 | 195 | |
| Qwen3-1.7B Q4_K_M | `qwen3` | 1.03 GiB | 4720 | 237 | |
| Ling 3.0 tiny Q4_K_M | `bailingmoe3` (MoE) | 4.49 GiB | 4695 | 257 | |
| Qwen2.5-VL-3B Q4_K_M (2026-12-29) | `qwen2vl` | 1.79 GiB | 2835 | 151 | |
| Qwen3-VL-2B Q4_K_M | `qwen3vl` | 1.03 GiB | 4768 | 233 | |
| LFM2.5-8B-A1B Q4_K_M | `lfm2moe` (MoE) | 4.80 GiB | 4198 | 266 | |
| Hy-MT2 1.8B Q4_K_M | `hunyuan-dense` | 1.06 GiB | 4173 | 238 | |
| Mellum 2.1 12B-A2.5B Thinking Q4_K_M | `mellum` (MoE) | 7.52 GiB | 3255 | 171 | |
| MiniCPM5-2B Q4_K_M | `llama` | 1.45 GiB | 3381 | 185 | |
| LFM2.5-2.6B Q4_K_M | `lfm2` | 1.56 GiB | 3290 | 184 | |
| SmolLM3 3B Q4_K_M | `smollm3` | 1.78 GiB | 2782 | 154 | |
| Gemma 4 E2B Q4_K_M (2026-12-14) | `gemma4` | 2.89 GiB | 2721 | 144 | |
| Nemotron-Labs-Diffusion-3B Q4_K_M (143 without drafts) | `mistral3` | 2.21 GiB | 2567 | 320 | 95% |
| Gemma 3 4B Q4_K_M | `gemma3` | 2.32 GiB | 2511 | 116 | |
| Phi-4-mini Q4_K_M | `phi3` | 2.32 GiB | 2436 | 120 | |
| MiniCPM5-15B-A2.5B Q4_K_M | `minicpm5_moe` (MoE) | 8.49 GiB | 2461 | 160 | |
| Qwen3.5-4B Q4_K_M | `qwen35` | 2.55 GiB | 2273 | 107 | |
| Qwen3-VL-4B Q4_K_M (2026-12-14) | `qwen3vl` | 2.33 GiB | 2265 | 113 | |
| Qwen3-4B Q4_K_M (2026-12-14) | `qwen3` | 2.33 GiB | 2250 | 113 | |
| Sharp-Spark-X2.5-4B Q4_K_XL | `spark2_5` | 2.49 GiB | 2065 | 109 | |
| Gemma 4 E4B Q4_K_M | `gemma4` | 4.64 GiB | 3138 | 90 | |
| gpt-oss-20b Q4_K_M | `gpt-oss` (MoE) | 10.83 GiB | 2213 | 127 | |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL (experts in VRAM + host) | `gemma4` (MoE) | 13.27 GiB | 1469 | 82 | |
| Nanbeige4.3-3B Q4_K_M | `nanbeige` (22x2 looped) | 2.60 GiB | 1260 | 70 | |
| LFM2.5-24B-A2B Q4_K_M (experts in VRAM + host; 112-142 in chat answers) | `lfm2moe` (MoE) | 13.53 GiB | 1245 | 150 | |
| Qwopus3.5-9B Q4_K_M | `qwen35` | 5.24 GiB | 1187 | 63 | |
| Qwen3-VL-8B Q4_K_M (2026-12-14) | `qwen3vl` | 4.68 GiB | 1135 | 67 | |
| Nemotron-Labs-Diffusion-8B Q4_K_M (67 without drafts) | `dream` | 4.84 GiB | 1114 | 169 | 95% |
| Ornith-1.5-9B Q4_K_M (2026-12-14) | `qwen35` | 5.38 GiB | 1122 | 122 | 98% |
| Xing4.0-29B-A4B IQ3_M | `xing4_0` (MoE) | 12.92 GiB | 1104 | 56 | |
| Nemotron-Labs-Cascade-3-30B-A3B IQ4_XS (experts in VRAM + host) | `nemotron_h_moe` (MoE) | 16.96 GiB | 1081 | 90 | |
| Qwen3-30B-A3B Q4_K_M (experts in VRAM + host) | `qwen3moe` (MoE) | 17.28 GiB | 1022 | 94 | |
| Ornith-1.5-35B Q4_K_M (experts in VRAM + host) | `qwen35moe` (MoE) | 20.22 GiB | 880 | 101 | 93% |
| Dory 2.0 4B Q4_K_M (4 loops) | `dory2` (looped) | 2.57 GiB | 855 | 50 | |
| Hy-MT2 7B Q4_K_M | `hunyuan-dense` | 4.31 GiB | 1171 | 71 | |
| GLM-4.7-Flash IQ4_XS (experts in VRAM + host) | `deepseek2` (MoE) | 15.15 GiB | 881 | 65 | |
| Hy-MT2 30B-A3B Q4_K_M (experts in VRAM + host) | `hy_v3` (MoE) | 16.98 GiB | 843 | 89 | |
| GigaChat4-37B-A4B Q4_K_M (experts in VRAM + host) | `gigachat4` (MoE) | 21.66 GiB | 796 | 49 | |
| Gemma 4 12B Q4_K_M | `gemma4` | 6.63 GiB | 763 | 46 | |
| Raon-1 mini Q4_K_M (experts in VRAM + host) | `raon1` (MoE) | 18.33 GiB | 746 | 70 | |
| Flint 1.1 40B Q4_K_M (experts in VRAM + host) | `flint` (MoE) | 21.78 GiB | 676 | 83 | |
| SenseNova Loop 9B Q4_K_M | `sensenova_loop` (looped) | 5.42 GiB | 623 | 81 | 100% |
| Nemotron 3.5 Bolt 74B-A9B 24GB (experts in VRAM + host) | `nemotron_h_moe` (MoE) | 20.51 GiB | 557 | 43 | |
| Inkling-2-Mini Q4_K_XL | `inkling2_loop` (MoE) | 16.42 GiB | 546 | 48 | |
| Ternary-Bonsai-2.5-27B PTQ1_0 | `qwen35` | 5.80 GiB | 368 | 57 | 100% |
| Qwen3.8-27B UD-IQ2_S (2026-12-14) | `qwen35` | 7.80 GiB | 358 | 36 | |
| RVN IQ2_S | `qwen35` | 9.14 GiB | 346 | 70 | 100% |
| Relic-Y2K 20B Q4_K_M (larger than VRAM: the CPU computes a part) | `aion` | 13.95 GiB | 334 | 11 | |
| Muse Glimmer 1.5 30B Q4_K (larger than VRAM; DFlash-2) | `muse-glimmer` | 14.61 GiB | 279 | 48 | 100% (DFlash) |
| NemoChonk-Nano-95B-A7B IQ2_S (experts in VRAM + host + CPU) | `nemochonk` (MoE) | 26.81 GiB | 249 | 42 | |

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

Text to speech (`ocak tts`, Kokoro 82M on the Ryzen 5 5600, 2026-12-27): 129 s of speech in 17.8 s (7.2x real time). llama.cpp's
`llama-tts` on the same CPU makes 32.4 s of speech in 10.1 s (3.2x), Ocak in 4.5 s (7.3x).

Embeddings on the CPU (Ryzen 5 5600, 2026-12-27, 45 texts of 3 to 760 tokens in one call): all-MiniLM-L6-v2 about 16,000 tok/s,
Nomic Embed Text v1.5 2,300, bge-m3 840. llama.cpp on the same CPU, one text per call: about as fast for all three.
One text of 1800 tokens (2026-12-29, Q8_0): EmbeddingGemma 300M 1.4 s (llama.cpp 1.1), EmbeddingGemma 2 2.0 s (1.8).

DiffusionGemma 26B-A4B Q4_K_M (experts in VRAM + host) writes 256 tokens at a time, so it has no row above. Six short
prompts with two seeds each (`ocak run --no-think`, 2026-12-25): 10 tokens per step and 32 tok/s on average, 16 to 58 per
block; a step takes 290 to 340 ms, 450 ms after an 11,400-token prompt, which was read at 566 tok/s.

## HIP (`--backend hip`)

| Model | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | ---: | ---: | :---: |
| Gemma 3 1B Q4_K_M (2026-12-14) | 6539 | 203 | |
| LFM3-1.7B-AD Q6_K | 3909 | 168 | |
| Qwen3-ASR-1.7B Q8_0 (2026-12-14) | 3572 | 113 | |
| Qwen3-VL-2B Q4_K_M (2026-12-14) | 3319 | 140 | |
| Qwen3-1.7B Q4_K_M | 3248 | 145 | |
| LFM2.5-2.6B Q4_K_M | 2988 | 157 | |
| LFM2.5-8B-A1B Q4_K_M | 2610 | 212 | |
| MiniCPM5-2B Q4_K_M | 2443 | 138 | |
| Gemma 4 E2B Q4_K_M (2026-12-14) | 2226 | 84 | |
| SmolLM3 3B Q4_K_M | 2131 | 121 | |
| Gemma 3 4B Q4_K_M | 1900 | 86 | |
| Qwen3.5-4B Q4_K_M | 1861 | 91 | |
| Qwen3-VL-4B Q4_K_M (2026-12-14) | 1428 | 85 | |
| Qwen3-4B Q4_K_M (2026-12-14) | 1428 | 85 | |
| Gemma 4 E4B Q4_K_M | 2154 | 58 | |
| MiniCPM5-15B-A2.5B Q4_K_M | 1191 | 127 | |
| Qwopus3.5-9B Q4_K_M | 1028 | 57 | |
| Qwen3-VL-8B Q4_K_M (2026-12-14) | 877 | 55 | |
| Mellum 2.1 12B-A2.5B Thinking Q4_K_M | 822 | 92 | |
| gpt-oss-20b Q4_K_M | 924 | 102 | |
| Nanbeige4.3-3B Q4_K_M | 793 | 57 | |
| Gemma 4 12B Q4_K_M | 575 | 31 | |
| Qwen3-30B-A3B Q4_K_M | 469 | 64 | |
| Xing4.0-29B-A4B IQ3_M | 380 | 35 | |
| Ternary-Bonsai-2.5-27B PTQ1_0 | 310 | 26 | 100% |
| RVN IQ2_S | 292 | 55 | 100% |
| Inkling-2-Mini Q4_K_XL | 465 | 38 | |

Note: Models whose weights exceed free VRAM on HIP (`Ornith-1.5-9B`, `Qwen3.8-27B`)
or architectures without a HIP path automatically fall back to Vulkan. Qwen4 has a HIP path
since this snapshot, with its numbers in [QWEN4-HIP.md](QWEN4-HIP.md).
Vulkan is faster for most models and remains the default; HIP is faster for short prompts on some
dense models (and for `MiniCPM5-15B-A2.5B` when Vulkan spills experts).

## RX 5500 XT 8 GB (RDNA 1, community)

Hardware: Radeon RX 5500 XT 8 GB (RDNA 1, `gfx1012`, 22 CUs, PCIe 3.0 x8), Windows 11, AMD
Adrenalin 26.7.1 (proprietary driver, Vulkan 1.4.315), ocak v0.22.1 prebuilt Windows build,
measured 2027-01-01 (idle GPU, one model per process, median of three warm runs).

```bash
ocak bench --prompt-tokens 512 --decode-tokens 64
```

| Model | Architecture | Size | Prefill (tok/s) | Decode (tok/s) | MTP |
| :--- | :--- | ---: | ---: | ---: | :---: |
| Gemma 3 1B Q4_K_M | `gemma3` | 0.75 GiB | 1999 | 93 | |
| Qwen3-1.7B Q4_K_M | `qwen3` | 1.03 GiB | 1032 | 81 | |
| Qwen3-4B Q4_K_M | `qwen3` | 2.33 GiB | 459 | 40 | |

For comparison, the same models and quantizations on the RX 6700 XT (rows above): 5374 / 261,
4720 / 237 and 2250 / 113.

`OCAK_QMM_ACC=auto` (asked for in the v0.22.1 release notes, AMD Windows driver): alternating
A/B pairs give ~+8% prefill on the two smaller models (Gemma 3 1B 1899 -> 2046, Qwen3-1.7B
1013 -> 1095) and no change on Qwen3-4B (470 -> 468); decode unchanged. Load takes longer the
first time (extra shader builds), then the pipeline cache catches up.

Correctness on this card (prebuilt v0.22.1): `ocak count-test --backend vk` passes on all three
models with every `OCAK_KV_QUANT` layout (`q8`, `k8v4`, `q4`, `hq4`, `hk8v4`, `hk4v2`);
48-token greedy `ocak run` output is bit-identical between Vulkan and the CPU backend on 5 of 8
prompts (the rest diverge at near-ties); `ocak kv-probe` Vulkan against CPU on a 106-token text:
cosine 0.9998 / 0.9998 / 0.9719 / 0.9997 over the 25/50/75/100% prefixes, top-1 the same at all
four. The experimental Windows HIP path loads on `gfx1012` too (`ocak hw` reports the ROCm DLLs
without any `OCAK_HIP_DIR` setup): Qwen3-1.7B decodes at ~39 tok/s, and greedy text matches the
CPU backend up to near-ties — but `ocak kv-probe --backend hip` intermittently returns NaN
logits on this card (reproduced twice, a different prefix each time). That is issue #172; versions after
v0.23.0 avoid the kernels behind it on RDNA 1.

## Windows 11 (community)

Vulkan backend, verified with **NVIDIA GeForce RTX 3080 Ti** (Qwen3-4B Q4_K_M decodes at 160 tok/s; server, web UI,
chat and streaming work), **AMD Radeon RX 7600 XT 16 GB** (RDNA3, including Qwen4-35B-A3B MoE
with dynamic VRAM budgeting), and community-tested **AMD Radeon RX 6900 XT 16 GB** (RDNA2,
Qwen4-35B-A3B at 1.4K tok/s prefill and 96–119 tok/s decode at 32K–60K context) and **AMD Radeon
RX 5500 XT 8 GB** (RDNA1, `gfx1012`: Vulkan 1.4, greedy output the same as the CPU reference
up to near-ties on three small models, `count-test` passes with every `OCAK_KV_QUANT` layout; the experimental
Windows HIP path loads on `gfx1012` too, see the section above).

Qwen4-35B-A3B on the RX 7600 XT 16 GB reads prompts at 880-960 tok/s.

## Compared with llama.cpp

The current, reproducible comparison (both commit ids, method, more models, speculative decoding,
longer prompts) is in [COMPARISON.md](COMPARISON.md).

## Reproducing

```bash
ocak bench --prompt-tokens 512 --decode-tokens 64            # all models in ~/models
ocak bench --filter Qwen3.5 --prompt-tokens 512 --decode-tokens 64
ci/gpu_check.sh --bench                                      # compare with ci/bench-baseline*.md
```

The first model of a run starts on a cold GPU clock and can read lower; benchmark one model at a
time (`--filter`) or repeat. Close other GPU users. For long contexts use
`ocak run --raw --max-ctx 8192 --prompt-file long.txt`, as `ocak bench` uses a synthetic
prompt.
