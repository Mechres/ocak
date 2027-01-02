# APU Speed & Large-Model Optimization Plan

Status: done and merged on 2026-12-23, kept as a record. The ideas at the end are open.

Target hardware used for development & measurement:
- **AMD Ryzen 5 5500U** (6C/12T Zen 2, AVX2/FMA) + **Radeon Vega 7** (`RADV RENOIR`, 7 CUs, GCN 5, `subgroup=64`, ~38 GB/s dual-channel DDR4-3200)
- **11.0 GiB RAM**, 512 MiB BIOS UMA carveout, 8.0 GiB GTT, CachyOS / KDE Plasma Wayland

## Done (branch `feat/apu-unified-memory`, merged on 2026-12-23)
- [x] Proportional `host_kv_budget()`, KV-aware APU layer reserve, live UMA `VramGovernor`, UMA total-RAM check in `ocak assess`
- [x] Skip RAM→RAM MoE `expert_cache` & `moe_stage` on UMA; 16 MiB iGPU staging; scaled split-K targets
- [x] Shorter `SubmitPacer` targets (150 ms / 250 ms; initially 80 ms, raised in `1b8d5db`) on integrated GPUs for compositor smoothness
- [x] `hk8v4` KV default on AMD APUs with `<= 16 GiB` (was `hq4`: as fast, but Qwen3-1.7B has a KL of 0.5 against `q8` with it, 0.02 with `hk8v4`)
- [x] Unified APU memory in Web UI & `ocak top`, 30 s idle sleep on battery (APU, default timeout only)
- [x] Decoupled FP16 tiled prefill on GCN 5 / Vega APUs while keeping int8 decode (`70.9 → 109.9 tok/s` prefill, `11.0 tok/s` decode on Qwen3-4B Q4_K_M)
- [x] `madvise(MADV_DONTNEED)` after upload on UMA + direct `DEVICE_LOCAL | HOST_VISIBLE` UMA weight upload (drops duplicate OS page-cache copy; warm load `1756 → 1290 ms`)
- [x] Packed `f16vec2` (`v_pk_fma_f16`) inner loop in `qmm_tiled.comp` for quantized formats, flushed to FP32 every 8 K-steps (`vk_qmm_tiled_bench` Q4_K `0.60 → 1.37 TFLOPS`; Qwen3-4B Q4_K_M prefill `109.9 → 122.3 tok/s`)
- [x] Packed `f16vec2` (`v_pk_fma_f16`) Q·K and P·V loops in `attention_prefill.comp` (`!defined(FDOT2)` path) + single-context default `kv_pages` on `<= 16 GiB` APUs in `ocakd` (`attention_prefill_128q` `980.7 → 280.7 ms`, **3.5× faster**; Qwen3-4B Q4_K_M prefill `122.3 → 137.9 tok/s`, **+94.5% vs baseline**; decode `11.1 tok/s`)
- [x] Per-layer growable KV pool in `VkExec` (starts at 4,096 tokens / ~180 MiB on UMA, doubles on demand layer-by-layer; verified across 4,564-token prompt at `117.4 tok/s` prefill / `13.9 tok/s` decode)

---

## Against master before the merge, same laptop (2026-12-23)
`ocak run --raw`, 2.3K-token prompt, 64 tokens, no speculation, mean of two runs (tok/s, prompt / decode):

| Model | before | with the branch |
| :--- | ---: | ---: |
| Qwen3-1.7B Q4_K_M | 143 / 24.8 | 298 / 25.7 |
| Qwen3-4B Q4_K_M | 55 / 10.5 | 120 / 10.5 |
| Qwen3.5-4B Q4_K_M (one run on master) | 63 / 10.2 | 127 / 10.7 |
| gemma-3-4b Q4_K_M | 71 / 10.6 | 144 / 10.6 |

RX 6700 XT: ten models with the same text and speed as before. Other vendors run the same shaders as before.

## Remaining / Future Ideas

- **~~Zero-copy GGUF via `VK_EXT_external_memory_host`~~ (tested, blocked by `amdgpu` kernel)**
  - Live test on RADV RENOIR / Linux 7.3: anonymous host memory imports and runs at full speed (`0.69 ms` vs `1.07 ms` device), but file-backed `mmap` (both `PROT_READ` and `PROT_READ|PROT_WRITE` `MAP_PRIVATE`) returns `VK_ERROR_INVALID_EXTERNAL_HANDLE` because RADV/amdgpu sets `AMDGPU_GEM_USERPTR_ANONONLY` (`vma->vm_file != NULL` rejected). `MADV_DONTNEED` + direct `DEVICE_LOCAL | HOST_VISIBLE` UMA upload remains the optimal path on Linux `amdgpu`.
- **Fused QKV and Gate+Up decode matvecs** (modest ~5–10% decode gain; `qmvq` already sustains ~31.4 GB/s of ~35–38 GB/s DDR4-3200).
- **CPU-assisted speculative drafting**: a small draft model on the same backend works (`OCAK_DRAFT_MODEL`), one on the CPU for a model on the GPU does not yet (leverage near-free `batch=2..4` decode latency on DDR4-bound APUs).
- **Cooperative Matrix (`VK_KHR_cooperative_matrix`)** for newer RDNA3/3.5 APUs (`780M`/`890M`/Strix Halo). The kernels exist (`OCAK_QMM_COOPMAT=1`), so far for RDNA4 only.

---

## Head-to-Head vs `llama.cpp` (Vulkan, Vega 7 APU)

Measured on **2026-12-23** on AMD Ryzen 5 5500U / Radeon Vega 7 (`RADV RENOIR`, Mesa 26.3.2, 11 GiB RAM, CachyOS):
- **`ocak`**: branch `feat/apu-unified-memory` (`1b8d5db`), `OCAK_DISABLE_MTP=1 OCAK_PROMPT_LOOKUP=0 ocak bench --prompt-tokens 512 --decode-tokens 128` (auto `hq4` + growable KV + 150 ms iGPU pacing)
- **`llama.cpp`**: upstream master (`15dd768`), `-DGGML_VULKAN=ON -DGGML_NATIVE=ON`, `llama-bench -ngl 99 -p 512 -n 128 -r 3`

| Model | Arch | Size | pp512 llama.cpp | pp512 ocak (745 tok) | Δ pp | tg128 llama.cpp | tg128 ocak | Δ tg128 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B-Q4_K_M` | `qwen3` | 1.03 GiB | 398.3 | **393.7** | **-1.1%** | 22.4 | **24.4** | **+8.9%** |
| `Qwen3-4B-Q4_K_M` | `qwen3` | 2.33 GiB | 158.6 (150.6 @ 745) | **146.6** | **-2.7%** (@745) | 11.3 | **11.0–11.3** | 0% |
| `gemma-3-4b-it-Q4_K_M` | `gemma3` | 2.32 GiB | 186.0 | **167.9** | -9.7% | 11.4 | **11.0–11.4** | 0% |
| `Qwen3.5-4B-Q4_K_M` | `qwen35` | 2.55 GiB | 158.4 | **155.3** | **-1.9%** | 9.5 | **10.2** | **+7.0%** |
| `Qwen3-8B-IQ4_XS` | `qwen3` | 4.27 GiB | 86.6 | **79.7** | -8.0% | 7.0 | **6.9–7.0** | 0% |

Notes:
- **Decode (`tg128`)**: `ocak` beats or ties `llama.cpp` on **all 5 models** (+8.9% on Qwen3-1.7B, +7.0% on Qwen3.5-4B DeltaNet hybrid, dead even on Qwen3-4B, Gemma 3 4B, and Qwen3-8B IQ4_XS).
- **Prefill**: the branch more than **doubled** Vega 7 prefill (`70.9 → 146.6 tok/s`, **+107%** on Qwen3-4B Q4_K_M), closing the gap vs `llama.cpp` to **-1.1% to -2.7%** on Qwen3-1.7B / Qwen3-4B (@745) / Qwen3.5-4B and **-8% to -9.7%** on Gemma 3 4B / Qwen3-8B (even with 150 ms iGPU pacing for Wayland smoothness and 745 actual prompt tokens in `ocak bench`).
