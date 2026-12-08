# Comparison with llama.cpp

End-to-end prefill and decode speed of ocak against llama.cpp on the same GGUF files, same GPU,
same session. Reproduce with `ci/compare_llamacpp.sh` (one model per invocation).

| | |
|---|---|
| **ocak** | commit `bc227e2` (v0.6.1, 2026-12-08), `cargo build --release`, Vulkan backend (`ocak bench`) |
| **llama.cpp** | commit `5a09582d` (build 686, 2026-11-26, upstream master), `-DGGML_VULKAN=ON`, Release, `GGML_NATIVE=ON`, `llama-bench` |
| GPU / driver | AMD Radeon RX 6700 XT 12 GB (RADV NAVI22), Mesa 26.3.1, Vulkan 1.4.363 |
| Host | Linux 7.3.6 (CachyOS), 12 threads, 32 GB RAM, desktop session running (about 1.3 GB VRAM in use) |
| Date | 2026-12-08 (the previous version of this page was measured at ocak `0f0238d` on 2026-11-30) |

## Method

- **llama.cpp**: `llama-bench -m <model> -ngl 99 -p 512 -n 128 -r 3` (flash attention at its default,
  `auto`); the table shows the mean of 3 repetitions.
- **ocak**: `OCAK_DISABLE_MTP=1 OCAK_PROMPT_LOOKUP=0 ocak bench --filter <model> --prompt-tokens 512
  --decode-tokens 128`, median of 3 runs. Speculative decoding is switched off so that decode speed is a
  like-for-like single-token comparison (llama.cpp ran without speculation too).
- One model per process, small models first, nothing else on the GPU. Run-to-run noise on this
  desktop machine is up to about 10% for prefill (an earlier session saw ocak on minicpm5 range
  2800-3100 tok/s; the three runs in this session agreed within 0.5%); decode is steadier (about 1%).
  Differences below roughly 5% are not meaningful.
- Speeds are tokens per second. `pp512` = prefill of a 512-token prompt, `tg128` = 128 generated tokens.

## Results (Vulkan, short context)

| Model (file) | Size | pp512 llama.cpp | pp512 ocak | tg128 llama.cpp | tg128 ocak |
|---|---:|---:|---:|---:|---:|
| minicpm5-2b-abliterated-Q4_K_M | 1.45 GiB | 3398 | 2885 (-15%) | 191 | 178 (-7%) |
| LFM3-1.7B-AD-Q6_K | 1.48 GiB | 4019 | 3886 (-3%) | 184 | 189 (+3%) |
| LFM2.5-2.6B-Q4_K_M | 1.56 GiB | 3051 | 2723 (-11%) | 177 | 178 (+1%) |
| Qwen3.5-4B-Q4_K_M | 2.55 GiB | 1843 | 1948 (+6%) | 100 | 105 (+5%) |
| Qwopus3.5-9B-coder-Exp-Q4_K_M | 5.24 GiB | 1012 | 1072 (+6%) | 60.5 | 62.1 (+3%) |
| Ornith-1.5-9B-Q4_K_M | 5.38 GiB | 1013 | 1074 (+6%) | 60.5 | 62.0 (+2%) |
| Qwen3.8-27B-UD-IQ2_S | 7.80 GiB | 261 | 309 (+18%) | 30.3 | 37.1 (+23%) |
| Qwen3.8-27B.i1-Q2_K | 10.12 GiB | 199 | 310 (+55%) | 28.8 | 11.0 (-62%) |
| RVN-IQ2_S-mtp | 9.14 GiB | 268 | 296 (+11%) | 28.3 | 34.6 (+22%) |

Percentages are ocak relative to llama.cpp. Prefill: ocak is ahead on 6 of 9 models (+6% to +55%), level
on LFM3 (-3%), and behind on the two small dense models with Q4_K weights, minicpm5 (-15%, the Q4_K prefill
matmul tiling gap described in [PERFORMANCE.md](PERFORMANCE.md)) and LFM2.5 (-11%). Decode: ahead or level
(within 5%) on 7 of 9 models; behind on minicpm5 (-7%) and, for the reason below, on Qwen3.8-27B Q2_K. The hybrid DeltaNet models (Qwen3.x) and the 2-bit
quantizations are where ocak is furthest ahead.

**The Qwen3.8-27B Q2_K decode figure (-62%) is not a kernel result.** With the desktop holding about 1.3 GB of
VRAM, this 10.1 GiB model plus the 2.5 GiB of headroom the loader reserves for the KV cache and activations
does not fit in 12 GB, so ocak keeps the last layers in host memory (`ocak: weights exceed free VRAM: layers
53.. stay in host memory`, from layer 57 in another run) and reads them over PCIe for every token. This
model cannot fit in 12 GB with that headroom even on an idle desktop. RVN (9.1 GiB) sits right at the edge:
the desktop's VRAM use varied between about 0.9 and 2.0 GB during this session, and a first RVN run (with
the desktop at about 1.3 GB, stderr not captured) decoded at 27.0 tok/s, consistent with a partial spill; the
figures here are from three consecutive runs in which it fit (34.5-34.7). The host-memory overflow was added after the 2026-11-30 measurement; the `0f0238d`
binary, run today on the same desktop, kept every layer on the GPU and decoded this model at 30.2 tok/s
(30.0 in the previous version of this page). The 2560 MiB headroom is a fixed constant; whether a smaller one
would recover the speed on this card without out-of-memory failures has not been tested.

## Speculative decoding (ocak defaults)

llama.cpp was run without speculation; ocak with its default MTP drafter on models that carry a
NextN head. Same prompts as above, Vulkan, `tg128`:

| Model | llama.cpp | ocak, MTP off | ocak, MTP on | MTP acceptance |
|---|---:|---:|---:|---:|
| RVN-IQ2_S-mtp | 28.3 | 34.6 | 67.1 | 84/84 (100%) |
| Ornith-1.5-9B-Q4_K_M | 60.5 | 62.0 | 122.1 | 84/86 (98%) |
| Qwen3.8-27B.i1-Q2_K | 28.8 | 11.0 | 36.8 | 84/84 (100%) |

Qwen3.8-27B Q2_K runs with some layers in host memory (see above), which is why its MTP-off and MTP-on speeds
are far below the 2026-11-30 figures (30.0 / 62.6). RVN fit on the card and matches the earlier ones (33.9 / 67.0).

Speculative decoding is lossless in ocak (greedy output identical with it on or off, checked by
`ci/mtp_lossless.sh`). llama.cpp has its own speculative-decoding modes that were not used here.

## Longer prompts and flash attention (small models)

llama.cpp was also run with flash attention forced off and on (`-fa 0,1`), at 512 and 2048 prompt
tokens, and decode after a 2048-token context (`-p 0 -n 128 -d 2048`). ocak measured at the same prompt
lengths (its decode figure is taken right after the 2048-token prompt).

| Model | llama.cpp pp512 (fa off / on) | ocak pp512 | llama.cpp pp2048 (fa off / on) | ocak pp2048 | llama.cpp tg128 @ d2048 | ocak tg128 after 2048 |
|---|---:|---:|---:|---:|---:|---:|
| minicpm5 | 3418 / 3441 | 2885 | 3088 / 3000 | 3018 | 170 | 167 |
| LFM3 | 4004 / 4044 | 3886 | 3914 / 3968 | 4670 | 182 | 189 |
| Qwen3.5-4B | 1859 / 1871 | 1948 | 1834 / 1841 | 1890 | 98.4 | 106 |

Flash attention changes llama.cpp's numbers by up to about 3% (minicpm5 pp2048: 3088 off, 3000 on), so the
default (`auto`) used in the main table is not holding it back. The minicpm5 gap closes with prompt length
(-15% at 512 tokens, -2% against flash attention off and level with it on at 2048). On LFM3 ocak goes from
-3% at 512 tokens to +18-19% at 2048, and on Qwen3.5-4B its lead shrinks from +6% to +3%.

## Not compared

- **Xing and Inkling (MoE with experts in host memory)**: the llama.cpp build available for Xing
  (`d1e573195`, `llama-bench -ngl 99 -ncmoe N`) failed to load the Xing GGUF here (the GGUFs used lack the MTP
  tensors its loader expects, see [BENCHMARKS.md](BENCHMARKS.md)), and llama.cpp has no Inkling support. For reference, ocak alone on Xing4.0-29B-A4B-IQ3_XXS: pp512 963 / tg64 49 on Vulkan (re-measured
  2026-12-08), 225 / 24 on HIP (an earlier measurement from [BENCHMARKS.md](BENCHMARKS.md), not repeated here).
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
- Every number on this page comes from one binary built at `bc227e2` (v0.6.1), measured in one session on
  2026-12-08; the llama.cpp numbers were re-run in the same session (they moved by up to 8% on decode since
  2026-11-30, so the old ones were not reused).

## Reproduce

```bash
# build llama.cpp's benchmark tool (Vulkan)
cd ~/llama.cpp-upstream && git checkout 5a09582d
cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-vulkan --target llama-bench -j 6
# build ocak
cd ~/Projeler/ocak && git checkout v0.6.1 && cargo build --release
# one model per invocation
LLAMA_BENCH=~/llama.cpp-upstream/build-vulkan/bin/llama-bench \
  ci/compare_llamacpp.sh minicpm5 minicpm5-2b-abliterated-Q4_K_M.gguf
```
