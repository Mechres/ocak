# APU Speed & Large-Model Optimization Plan

Target hardware used for development & measurement:
- **AMD Ryzen 5 5500U** (6C/12T Zen 2, AVX2/FMA) + **Radeon Vega 7** (`RADV RENOIR`, 7 CUs, GCN 5, `subgroup=64`, ~38 GB/s dual-channel DDR4-3200)
- **11.0 GiB RAM**, 512 MiB BIOS UMA carveout, 8.0 GiB GTT, CachyOS / KDE Plasma Wayland

## Already landed on `feat/apu-unified-memory`
- [x] Proportional `host_kv_budget()`, KV-aware APU layer reserve, live UMA `VramGovernor`, UMA total-RAM check in `ocak assess`
- [x] Skip RAM→RAM MoE `expert_cache` & `moe_stage` on UMA; 16 MiB iGPU staging; scaled split-K targets
- [x] Shorter `SubmitPacer` targets (80 ms / 250 ms) on integrated GPUs for compositor smoothness
- [x] Auto `hq4` KV default on `<= 16 GiB` UMA (`2.6 → 1.4 GiB` for 32k context on Qwen3-4B)
- [x] Unified APU memory in Web UI & `ocak top`, battery-aware 30 s idle sleep
- [x] Decoupled FP16 tiled prefill on GCN 5 / Vega APUs while keeping int8 decode (`70.9 → 109.9 tok/s` prefill, `11.0 tok/s` decode on Qwen3-4B Q4_K_M)
- [x] `madvise(MADV_DONTNEED)` after upload on UMA + direct `DEVICE_LOCAL | HOST_VISIBLE` UMA weight upload (drops duplicate OS page-cache copy; warm load `1756 → 1290 ms`)
- [x] Packed `f16vec2` (`v_pk_fma_f16`) inner loop in `qmm_tiled.comp` for quantized formats, flushed to FP32 every 8 K-steps (`vk_qmm_tiled_bench` Q4_K `0.60 → 1.37 TFLOPS`; Qwen3-4B Q4_K_M prefill `109.9 → 122.3 tok/s`, **+72.5% vs baseline**)

---

## Experiments Queue

### Fitting larger models
1. **Zero-copy GGUF via `VK_EXT_external_memory_host`**
   - Verified supported on RADV RENOIR (`minImportedHostPointerAlignment = 4096`).
   - Import the `mmap`ed GGUF directly as a Vulkan storage buffer (0 ms upload, no duplicate RAM, cold MoE experts stay NVMe-backed).
2. **Growable KV pool on APUs**
   - Start with a small KV pool (e.g. 2K–4K tokens) and grow on demand so 7B–9B Q4 models fit in 11 GiB RAM for normal chats without reserving 1.4–2.6 GiB upfront.
3. **Auto-step KV to `hk4v2` when RAM is tight**
   - Step down from `hq4` to `hk4v2` (2.25× smaller than `q8`) when requested `max_ctx` would otherwise be truncated.

### Increasing speed
4. **Fused QKV and Gate+Up decode matvecs**
   - Reduce per-token dispatch count (~252 → ~150) and tail-wave overhead on 7–12 CU iGPUs to close the gap between 27.5 GB/s sustained decode and 35–41 GB/s DDR4 peak.
5. **Tiny-model / CPU-assisted speculative drafting**
   - Leverage the near-free `batch=2..4` decode latency on DDR4-bound APUs.
6. **Cooperative Matrix (`VK_KHR_cooperative_matrix`) for RDNA3/3.5 APUs (780M/890M/Strix Halo)**
   - Hardware WMMA tiles for 2–3× prefill on newer APUs.
