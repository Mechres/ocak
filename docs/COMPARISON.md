# Comparison with llama.cpp

End-to-end prefill and decode speed of ocak against llama.cpp on the same GGUF files, same GPU,
same session. Reproduce with `ci/compare_llamacpp.sh` (one model per invocation).

| | |
|---|---|
| **ocak** | commit `0f0238d` (master, 2026-11-30), `cargo build --release`, Vulkan backend (`ocak bench`) |
| **llama.cpp** | commit `5a09582d` (build 686, 2026-11-26, upstream master), `-DGGML_VULKAN=ON`, Release, `GGML_NATIVE=ON`, `llama-bench` |
| GPU / driver | AMD Radeon RX 6700 XT 12 GB (RADV NAVI22), Mesa 26.2.6, Vulkan 1.4.354 |
| Host | Linux 7.3.4 (CachyOS), 12 threads, 32 GB RAM, desktop session running (about 1 GB VRAM in use) |
| Date | 2026-11-30 |

## Method

- **llama.cpp**: `llama-bench -m <model> -ngl 99 -p 512 -n 128 -r 3` (flash attention at its default,
  `auto`); the table shows the mean of 3 repetitions.
- **ocak**: `OCAK_DISABLE_MTP=1 OCAK_PROMPT_LOOKUP=0 ocak bench --filter <model> --prompt-tokens 512
  --decode-tokens 128`, median of 3 runs. Speculative decoding is switched off so that decode speed is a
  like-for-like single-token comparison (llama.cpp ran without speculation too).
- One model per process, small models first, nothing else on the GPU. Run-to-run noise on this
  desktop machine is up to about 10% for prefill (ocak on minicpm5 ranged 2800-3100 tok/s across
  runs); decode is steadier (about 1%). Differences below roughly 5% are not meaningful.
- Speeds are tokens per second. `pp512` = prefill of a 512-token prompt, `tg128` = 128 generated tokens.

## Results (Vulkan, short context)

| Model (file) | Size | pp512 llama.cpp | pp512 ocak | tg128 llama.cpp | tg128 ocak |
|---|---:|---:|---:|---:|---:|
| minicpm5-2b-abliterated-Q4_K_M | 1.45 GiB | 3394 | 2817 (-17%) | 176 | 160 (-9%) |
| LFM3-1.7B-AD-Q6_K | 1.48 GiB | 4016 | 4590 (+14%) | 178 | 183 (+3%) |
| LFM2.5-2.6B-Q4_K_M | 1.56 GiB | 3046 | 2980 (-2%) | 166 | 169 (+2%) |
| Qwen3.5-4B-Q4_K_M | 2.55 GiB | 1845 | 2004 (+9%) | 93.1 | 104 (+12%) |
| Qwopus3.5-9B-coder-Exp-Q4_K_M | 5.24 GiB | 1016 | 1071 (+5%) | 59.0 | 61.8 (+5%) |
| Ornith-1.5-9B-Q4_K_M | 5.38 GiB | 1017 | 1070 (+5%) | 59.0 | 61.9 (+5%) |
| Qwen3.8-27B-UD-IQ2_S | 7.80 GiB | 263 | 309 (+17%) | 30.1 | 36.4 (+21%) |
| Qwen3.8-27B.i1-Q2_K | 10.12 GiB | 199 | 327 (+64%) | 27.8 | 30.0 (+8%) |
| RVN-IQ2_S-mtp | 9.14 GiB | 271 | 296 (+9%) | 28.2 | 33.9 (+20%) |

Percentages are ocak relative to llama.cpp. ocak is ahead or level on 8 of 9 models; the one loss is
minicpm5, a plain Llama-architecture model with Q4_K weights (the Q4_K prefill matmul tiling gap
described in [PERFORMANCE.md](PERFORMANCE.md)). The hybrid DeltaNet models (Qwen3.x) and the 2-bit
quantizations are where ocak is furthest ahead.

## Speculative decoding (ocak defaults)

llama.cpp was run without speculation; ocak with its default MTP drafter on models that carry a
NextN head. Same prompts as above, Vulkan, `tg128`:

| Model | llama.cpp | ocak, MTP off | ocak, MTP on | MTP acceptance |
|---|---:|---:|---:|---:|
| RVN-IQ2_S-mtp | 28.2 | 33.9 | 67.0 | 84/84 (100%) |
| Ornith-1.5-9B-Q4_K_M | 59.0 | 61.9 | 120.8 | 84/86 (98%) |
| Qwen3.8-27B.i1-Q2_K | 27.8 | 30.0 | 62.6 | 84/84 (100%) |

Speculative decoding is lossless in ocak (greedy output identical with it on or off, checked by
`ci/mtp_lossless.sh`). llama.cpp has its own speculative-decoding modes that were not used here.

## Longer prompts and flash attention (small models)

llama.cpp was also run with flash attention forced off and on (`-fa 0,1`), at 512 and 2048 prompt
tokens, and decode after a 2048-token context (`-p 0 -n 128 -d 2048`). ocak measured at the same prompt
lengths (its decode figure is taken right after the 2048-token prompt).

| Model | llama.cpp pp512 (fa off / on) | ocak pp512 | llama.cpp pp2048 (fa off / on) | ocak pp2048 | llama.cpp tg128 @ d2048 | ocak tg128 after 2048 |
|---|---:|---:|---:|---:|---:|---:|
| minicpm5 | 3355 / 3385 | 2827 | 3017 / 2967 | 2847 | 154 | 148 |
| LFM3 | 3944 / 3983 | 4353 | 3862 / 3899 | 4564 | 173 | 181 |
| Qwen3.5-4B | 1837 / 1847 | 2019 | 1813 / 1819 | 1805 | 91.1 | 103 |

Flash attention changes llama.cpp's numbers by about 1-2%, so the default (`auto`) used in the main
table is not holding it back. The minicpm5 gap narrows with prompt length (-16% at 512 tokens, about -5%
at 2048); on Qwen3.5-4B ocak's prefill lead disappears by 2048 tokens (1805 vs 1813-1819).

## Not compared

- **Xing and Inkling (MoE with experts in host memory)**: the llama.cpp build available for Xing
  (`d1e573195`, `llama-bench -ngl 99 -ncmoe N`) failed to load the Xing GGUF here (the GGUFs used lack the MTP
  tensors its loader expects, see [BENCHMARKS.md](BENCHMARKS.md)), and llama.cpp has no Inkling support. For reference, ocak alone on Xing4.0-29B-A4B-IQ3_XXS: pp512 1029 / tg64 44 on Vulkan,
  225 / 24 on HIP (see [BENCHMARKS.md](BENCHMARKS.md)).
- **HIP**: the llama.cpp trees here have no recent HIP `llama-bench` (the HIP build in
  `~/llama.cpp-xing` is from September), so ocak's HIP backend is only benchmarked against its own baseline
  (`ci/bench-baseline-hip.md`).
- **Other quantizations and sizes, long contexts beyond 2048 tokens, multiple concurrent requests,
  and sampled (non-greedy) decoding.**

## Caveats

- One machine, one GPU, one session; llama.cpp at its default settings with no tuning, ocak at its
  defaults apart from speculation. A tuned llama.cpp build or a quiet machine could move the numbers.
- `ocak bench` times its own synthetic prompt, `llama-bench` its own; both use a prompt of the requested
  length, but the token content differs.
- The ocak binary was rebuilt at `0f0238d` for the second set of runs; the first set used a binary built
  from the same code (the commits in between changed only docs and CI scripts).

## Reproduce

```bash
# build llama.cpp's benchmark tool (Vulkan)
cd ~/llama.cpp-upstream && git checkout 5a09582d
cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-vulkan --target llama-bench -j 6
# build ocak
cd ~/Projeler/ocak && git checkout 0f0238d && cargo build --release
# one model per invocation
LLAMA_BENCH=~/llama.cpp-upstream/build-vulkan/bin/llama-bench \
  ci/compare_llamacpp.sh minicpm5 minicpm5-2b-abliterated-Q4_K_M.gguf
```
