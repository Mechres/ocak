# Comparison with llama.cpp

End-to-end prefill and decode speed of ocak against llama.cpp on the same GGUF files, same GPU,
same session. Reproduce with `ci/compare_llamacpp.sh` (one model per invocation).

| | |
|---|---|
| **ocak** | commit `bc227e2` (v0.6.1, 2026-12-08), `cargo build --release`, Vulkan backend (`ocak bench`); the Qwen3.8-27B Q2_K and RVN rows were re-measured on 2026-12-09 at `479472c`, which only changes the VRAM headroom rule (see below) |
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
| Qwen3.8-27B.i1-Q2_K | 10.12 GiB | 199 | 331 (+67%) | 28.8 | 30.7 (+7%) |
| RVN-IQ2_S-mtp | 9.14 GiB | 272 | 298 (+10%) | 28.7 | 34.7 (+21%) |

Percentages are ocak relative to llama.cpp. Prefill: in the v0.6.1 baseline above, ocak was ahead on 6 of 9
models (+6% to +67%), level on LFM3 (-3%), and behind on the two small dense models with Q4_K weights,
minicpm5 (-15%) and LFM2.5 (-11%). Decode: ahead or level (within 5%) on 8 of 9 models; the one loss was
minicpm5 (-7%). The hybrid DeltaNet models (Qwen3.x) and the 2-bit quantizations are where ocak is furthest ahead.

> **Update (2026-12-16, post-`v0.7.5`):** Subsequent Vulkan prefill optimizations (batched `embed_batch`, fused
> `quant_swiglu_q8` and `add_rms_norm_quant`, `qmm_q8` micro-opts, and large-K split-K tuning) closed the small
> dense prefill gap on the same RX 6700 XT: `LFM3-1.7B` `pp512` rose from 3886 to **4657–4746 tok/s** (+16–18%
> vs llama.cpp's 4019, decode 194 vs 184), `LFM2.5-2.6B` from 2723 to **3126–3167 tok/s** (+2.5–3.8% vs 3051,
> decode 182–184 vs 177), `minicpm5-2b` from 2885 to **3252–3273 tok/s** (~-4% vs 3398, decode 182 vs 191), and
> `Qwen3.5-4B` from 1948 to **2130–2240 tok/s** (+16–21% vs 1843, decode 106 vs 100). See
> [BENCHMARKS.md](BENCHMARKS.md) for the full current Vulkan + HIP table.

**VRAM headroom on a 12 GB card.** In v0.6.1 the Qwen3.8-27B Q2_K row read 11.0 tok/s decode (-62%) and was
not a kernel result: the loader reserved a fixed 2.5 GiB for the KV cache and activations, which a 10.1 GiB
model cannot leave free on 12 GB, so the last layers stayed in host memory (`ocak: weights exceed free VRAM:
layers 53.. stay in host memory`) and were read over PCIe for every token; RVN (9.1 GiB) sat at the edge of
the same rule and dropped to 27 tok/s whenever the desktop took about 0.3 GB more VRAM. The 2026-11-30 version
of this page predates that overflow (30.0 tok/s for Q2_K). Commit `479472c` replaces the constant with the
size of the KV pool plus 1 GiB (`OCAK_VRAM_RESERVE_MB` overrides it): with the desktop idle (0.5 GB of VRAM
in use) the 27B Q2_K stays fully on the GPU at a peak of 11.4 GB of 12.3 GB and decodes at 30.7 tok/s, and
requests for large contexts (8k and 32k tokens) still load. Models far bigger than VRAM keep more layers
resident under the new rule (gemma-3-27b: layers up to 36 instead of 32; Gemma 4 31B up to 30 instead of 29)
with about 1 GB of VRAM still free at the peak. A desktop that holds more VRAM still pushes the largest models
over the line, so these two rows depend on how much VRAM the desktop is using.

## Speculative decoding (ocak defaults)

llama.cpp was run without speculation; ocak with its default MTP drafter on models that carry a
NextN head. Same prompts as above, Vulkan, `tg128`:

| Model | llama.cpp | ocak, MTP off | ocak, MTP on | MTP acceptance |
|---|---:|---:|---:|---:|
| RVN-IQ2_S-mtp | 28.7 | 34.7 | 67.1 | 84/84 (100%) |
| Ornith-1.5-9B-Q4_K_M | 60.5 | 62.0 | 122.1 | 84/86 (98%) |
| Qwen3.8-27B.i1-Q2_K | 28.8 | 30.7 | 62.9 | 84/84 (100%) |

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

## Qwen4-35B-A3B (MoE, experts split between VRAM and host memory)

The newest and largest model ocak supports: `Qwen4-35B-A3B-Q4_K_M.gguf` is 33.5 GiB (256 routed experts, 8 + 1
shared, gated DeltaNet + gated attention, 14 GB n-gram embedding table), so on a 12 GB card, with 31 GB of RAM,
both programs must keep most experts in host memory. Measured on 2026-12-09 at ocak `479472c`, with the
desktop idle (0.5 GB of VRAM in use), `pp512` / `tg128` as above.

**llama.cpp setup.** The pinned build (`5a09582d`) knows the `qwen4exp` architecture but rejects this GGUF
(`unknown pre-tokenizer type: 'qwen4'`), so a copy of the same commit was built with one added line that maps
`qwen4` to the `qwen35` pre-tokenizer (the same regex, see
[DESIGN-qwen4exp.md](DESIGN-qwen4exp.md)); speed does not depend on the tokenizer.

```diff
-                    tokenizer_pre == "qwen35") {
+                    tokenizer_pre == "qwen35" ||
+                    tokenizer_pre == "qwen4") {
```

It was run as `llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -ncmoe N -p 512 -n 128` (2 repetitions, default
6 threads, flash attention `auto`); `-ncmoe N` keeps the experts of the first N layers on the CPU, and N has to be
tuned for the card, so a sweep is shown:

| `-ncmoe` (of 40 layers) | pp512 | tg128 |
|---:|---:|---:|
| 40 | 222 | 17.4 |
| 32 | 312 | 19.8 |
| 28 | 348 | 21.7 |
| 24 | 333 | 23.2 |
| 20 | 423 (322 on a 3-repetition re-run) | 29.9 (26.1) |
| 19 | 129 | 25.7 |
| 18 | 297 | 15.9 |
| 17 | 137 | 24.0 |
| 16 | 134 (131) | 35.5 (33.3) |
| 13 | 122 | 26.2 |
| 11 | 137 | 24.6 |
| 9 | 128 | 24.7 |
| 7 | 149 | 16.0 |

Below about `-ncmoe 20` llama.cpp's numbers become erratic (the card is nearly full and the 36 GB file does not fit
in RAM, so the page cache is under pressure too): prefill falls to 120-150 tok/s while decode keeps its best value
at `-ncmoe 16`. Its best prefill therefore comes from one setting and its best decode from another.

| | pp512 | tg128 |
|---|---:|---:|
| llama.cpp, best prefill (`-ncmoe 20`) | 423 (322-423 over two runs) | 29.9 |
| llama.cpp, best decode (`-ncmoe 16`) | 134 | 35.5 (33.3-35.5) |
| ocak, speculation off (`OCAK_QWEN4_MTP=0`, `OCAK_PROMPT_LOOKUP=0`), median of 3 | 564 | 75.0 |
| ocak, defaults (MTP head on, accepted 63/63 on the bench prompt) | 567 | 75.8 |

ocak places 9-10 layers' experts in VRAM, the rest in host-visible memory behind per-layer VRAM caches (see
[DESIGN-qwen4exp.md](DESIGN-qwen4exp.md)), and needs no tuning. Against llama.cpp's best observed number for each
metric, ocak is at least +33% on prefill and +111% on decode, and it does both at once with a single setting.
Three runs of ocak agreed within 2% on decode (74.8-76.6) and 5% on prefill (561-587) after a warm-up run; the
warm-up matters because the model has to come from the page cache. Not compared: long contexts (see
[PERFORMANCE.md](PERFORMANCE.md) for ocak's own numbers), image input, and llama.cpp with more threads.

### Smaller quantizations of Qwen4 (ocak only)

Qwen4's expert traffic over PCIe is what limits decode, so a file with smaller experts helps twice: more cache slots
and resident layers for the same VRAM, and fewer bytes per cache miss. Unsloth publishes the model in many
quantizations (`unsloth/Qwen4-35B-A3B-GGUF`, Apache-2.0, two-part GGUFs; ocak loads them from the first part). Measured
on 2026-12-09 at ocak `v0.6.4` on the 12 GB RX 6700 XT with the desktop holding about 1.5 GB of VRAM; decode is the
average of three 100-token greedy chats (after a warm-up chat) and prefill is a 2.2k-token prompt, MTP off (`OCAK_QWEN4_MTP=0`), one session.
The `OCAK_QWEN4_VRAM_EXPERTS_MB` rows pin the VRAM given to experts to emulate a smaller card (the dense weights and
KV are not scaled down, so they are a best case for such a card).

| Experts in VRAM | Q4_K_M (33.5 GiB) | UD-IQ4_XS (29.8 GiB) | UD-IQ3_XXS (26.8 GiB) |
|---|---:|---:|---:|
| default budget (decode / prefill, tok/s) | 54 / 612 | 68 / 630 | 71 / 675 |
| pinned to 3000 MB | 26 / 499 | 47 / 641 | 61 / 703 |
| pinned to 1500 MB | 17 / 351 | 24 / 548 | 51 / 683 |

With the MTP head on, IQ4_XS decoded at 63-80 tok/s at `v0.6.4` (73-84 tok/s on story/prose/code and 109 tok/s on counting after the Dec 2026 Qwen4 Vulkan MTP, `qmvqi_iq4_xs`, and wide `qmvq_q8_0` optimizations with adaptive 1-vs-2 drafting) and IQ3_XXS at 79-86 (65-72 at the 3000 MB pin); decode drifted by
about 10% between sessions on the same configuration (IQ4_XS, MTP off: 68, later 64), so compare rows only within
one session. At the 3000 MB pin MTP made IQ4_XS slower (33-36 against 47 with MTP off). IQ3_XXS puts all 40
layers in host memory behind 103-expert caches at the default budget. Quality was only spot-checked, not
benchmarked: a 36k-token needle was found with both files, five short questions were answered correctly, and an agent
task (fix a planted bug, add a function with tests) passed with IQ3_XXS; IQ3_XXS reasons longer on some code prompts.
UD-IQ4_XS is the better default for a 12 GB card (about 25% faster than Q4_K_M at almost the same speed as IQ3_XXS),
UD-IQ3_XXS for 8 GB and below.

## Nanbeige4.3-3B and MiniCPM5-15B-A2.5B (Vulkan, Dec 2026)

Measured on 2026-12-11 against upstream llama.cpp `7bc9394` (`-DGGML_VULKAN=ON`, `GGML_NATIVE=ON`), same RX 6700 XT
and method (`pp512` / `tg128`, 3-run median, speculation off; `MiniCPM5-15B-A2.5B` re-measured after `PREFILL_BATCH = 512` for VRAM-resident MoE):

| Model (file) | Size | pp512 llama.cpp | pp512 ocak | tg128 llama.cpp | tg128 ocak |
|---|---:|---:|---:|---:|---:|
| Nanbeige4.3-3B-Q4_K_M (`nanbeige`, 22x2 looped) | 2.60 GiB | 1107 | 1179 (+6.5%) | 76.5 | 69.2 (-9.5%) |
| MiniCPM5-15B-A2.5B-Q4_K_M (`minicpm5_moe`, 160x16+1) | 8.49 GiB | 1932 | 2102 (+8.8%) | 166.7 | 156.2 (-6.3%) |

Note that `llama-bench -p 512 -n 128` times `tg128` from depth 0 (on `Nanbeige4.3-3B`, `ocak bench --prompt-tokens 1 --decode-tokens 128` measures **72.4 tok/s**), while `ocak bench` above times `tg128` right after the
512-token prompt. Raising `qmvqi` to `count <= 32` (enabling `sdot4` `qmvqi_q4_k` / `qmvqi_q6_k` for 16 active
experts) and rewriting `moe_topk.comp` with subgroup-max + ballot selection lifted MiniCPM5-15B-A2.5B decode from
133.6 to 156.2 tok/s (+16.9%, peak 156.3), and allowing `PREFILL_BATCH = 512` for VRAM-resident MoE models lifted its
`pp512` prefill from 1705 to 2101.8 tok/s (+23.3%, from −11.7% to +8.8% vs `llama.cpp`).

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
