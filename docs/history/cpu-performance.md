# CPU Performance notes

Working log of CPU backend performance work on Ocak (`ocak-cpu` and CPU execution paths in
`ocak-engine`: `CpuExec`, plus CPU-offloaded MoE expert paths in `Qwen4Exec`, `NemoChonk`,
`Nemotron-H`, and `XingExec`). It records the test hardware, exact measurement commands,
profiling breakdowns, every optimization landed with before/after numbers, and what was tried
and **reverted** so the same dead ends are not repeated.

## Hardware & Build Environment

Measured on a single laptop APU host (`ocak hw` / `lscpu`):

- **CPU:** AMD Ryzen 5 5500U with Radeon Graphics (Zen 2 Lucienne, Family 23 Model 104),
  6 physical cores / 12 logical threads (SMT), 1400–4050 MHz boost, 15W sustained / ~22W burst
  STAPM power envelope.
- **Cache hierarchy:**
  - L1d: 192 KiB (6 × 32 KiB, 8-way)
  - L1i: 192 KiB (6 × 32 KiB)
  - L2: 3 MiB (6 × 512 KiB unified, private per core)
  - L3: 8 MiB (2 × 4 MiB shared across 2 CCXs of 3 cores each)
- **ISA extensions:** `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`, `sse4_1`, `sse4_2`, `ssse3`,
  `popcnt`, `3dnowprefetch` (no AVX-512, no AVX-VNNI).
- **RAM:** 11.02 GiB total (~7.0 GiB available during benchmarks; heavy GUI apps closed).
- **OS & Toolchain:** Linux `7.4.0-3-cachyos`, `rustc 1.101.0 (4fe83d837 2026-12-22)`,
  `cargo 1.101.0`.
- **Release profile (`Cargo.toml`):** `opt-level = 3`, `lto = "thin"`, `codegen-units = 4`,
  `debug = false` (portable default x86_64 target; AVX2/FMA/F16C kernels dispatched at runtime
  via `is_x86_feature_detected!`, keeping scalar fallbacks sound).

## How to measure

- **Always benchmark release builds:** `cargo build --release` (or `CARGO_PROFILE_RELEASE_DEBUG=true`
  when collecting `gprofng` profiles with full symbols/disassembly).
- **Thermal warmup:** On a 15W/22W laptop APU, cold runs turbo briefly at ~22W and then settle
  into the 15W sustained envelope (~2–5% drift). Always run 1 warmup pass and average 3 warm runs.
- **Never benchmark concurrently** with builds, profiling, or other CPU-heavy tasks.
- **End-to-end benchmark commands** (local models in `~/models/`):
  ```bash
  # Dense Q4_K_M + Q6_K (1.03 GiB)
  ./target/release/ocak bench --backend cpu --models-dir ~/models \
    --filter Qwen3-1.7B --prompt-tokens 128 --decode-tokens 64

  # Hybrid 24× DeltaNet + 8× Full Attention, Q4_K + Q5_K + Q6_K (2.55 GiB)
  ./target/release/ocak bench --backend cpu --models-dir ~/models \
    --filter Qwen3.5-4B --prompt-tokens 128 --decode-tokens 32

  # Dense IQ4_XS + Q5_K + Q6_K (4.27 GiB)
  ./target/release/ocak bench --backend cpu --models-dir ~/models \
    --filter Qwen3-8B --prompt-tokens 64 --decode-tokens 16
  ```
- **Micro-benchmarks:**
  ```bash
  cargo test --release -p ocak-cpu attention_cpu_bench -- --ignored --nocapture
  cargo test --release -p ocak-cpu iq_expert_gemv_bench -- --ignored --nocapture
  ```
- **Profiling (`gprofng`):** `perf` was unavailable (`perf_event_paranoid = 2`), so profiles and
  hot-loop disassemblies were captured with GNU `gprofng` into `perf_artifacts/` (gitignored):
  ```bash
  gprofng collect app -p hi -O perf_artifacts/prof.er -- \
    ./target/release/ocak bench --backend cpu --models-dir ~/models \
      --filter Qwen3-1.7B --prompt-tokens 256 --decode-tokens 64
  gprofng display text -limit 30 -functions perf_artifacts/prof.er
  gprofng display text -disasm ocak_cpu::q8::avx2::dot4_q4k perf_artifacts/prof.er
  ```
- **Correctness gate (run after every commit):**
  - `cargo test -p ocak-cpu` (includes bit-identity checks `gemm == gemv == gemm_serial`,
    AVX2 vs scalar quantization parity, multi-page GQA attention vs scalar reference, and
    `deltanet_batch` bit-identity vs sequential `deltanet_step`).
  - `cargo test -p ocak-engine --lib` (CPU/engine unit tests; note: `hip_exec` tests abort on
    this host's Renoir iGPU due to ROCm `isXnackSupported()` assertion, unrelated to CPU).
  - Greedy decode parity against baseline (`--temp 0`):
    ```bash
    ./target/release/ocak run --backend cpu --raw --temp 0 --max-tokens 64 \
      --model ~/models/Qwen3-1.7B-Q4_K_M.gguf \
      --prompt "The capital of France is"
    ```

## Summary: Baseline (`4d817ef`) vs Final (`616e347`)

All end-to-end numbers are the mean of 3 warm runs on `perf/cpu-optimizations`.

| Benchmark | Workload | Baseline (`4d817ef`) | Final (`616e347`) | Delta |
|---|---|---:|---:|---:|
| `Qwen3-1.7B-Q4_K_M` (1.03 GiB) — Prefill | 128p / 64d | 42.2 tok/s | **102.9 tok/s** (`103.1, 101.8, 103.7`) | **+143.8% (2.44×)** |
| `Qwen3-1.7B-Q4_K_M` (1.03 GiB) — Decode | 128p / 64d | 19.7 tok/s | **22.7 tok/s** (`22.8, 23.1, 22.2`) | **+15.2%** |
| `Qwen3.5-4B-Q4_K_M` (2.55 GiB) — Prefill | 128p / 32d | 13.0 tok/s | **42.7 tok/s** (`43.1, 42.2, 42.7`) | **+228.5% (3.28×)** |
| `Qwen3.5-4B-Q4_K_M` (2.55 GiB) — Decode | 128p / 32d | 6.53 tok/s | **8.77 tok/s** (`9.2, 8.6, 8.5`) | **+34.3%** |
| `Qwen3-8B-IQ4_XS` (4.27 GiB) — Prefill | 64p / 16d | 12.95 tok/s | **22.5 tok/s** (`22.7, 22.1, 22.8`) | **+73.7% (1.74×)** |
| `Qwen3-8B-IQ4_XS` (4.27 GiB) — Decode | 64p / 16d | 5.0 tok/s | **4.9 tok/s** (`4.9, 4.9, 4.9`) | -2.0% (within thermal jitter; 5.15 peak at `b57bf95`) |
| `attention_cpu_bench` (32q/8kv, hd=128, pos=1023) | Micro-bench | 4.857 ms/call | **0.635 ms/call** | **7.65× faster** |
| `iq_expert_gemv_bench` (IQ2_XS 768×4096 cold, 1T) | Micro-bench | — | `gemv_serial` 487.1 µs / `q8k` **368.9 µs** | 1.32× (`q8k` vs `q8`) |

## Profiling Breakdowns (Before vs After)

### 1. `Qwen3-1.7B-Q4_K_M` (256 prompt + 64 decode tokens)

`gprofng` Exclusive Total CPU time dropped **85.87 s → 57.12 s (-33.5%)**.

| Baseline (`4d817ef`) — 85.87 s total | Excl. CPU | Share | Final (`616e347`) — 57.12 s total | Excl. CPU | Share |
|---|---:|---:|---|---:|---:|
| `ocak_cpu::q8::avx2::dot4_q4k` | 49.46 s | 57.6% | `ocak_cpu::q8::avx2::rows_tile_dot8_q4k` | 21.79 s | 38.1% |
| `ocak_cpu::q8::avx2::dot_q4k` | 10.25 s | 11.9% | `ocak_cpu::q8::avx2::dot_q4k` | 12.76 s | 22.3% |
| `ocak_cpu::q8::avx2::dot_q6k` | 8.68 s | 10.1% | `ocak_cpu::q8::avx2::dot_q6k` | 8.30 s | 14.5% |
| `ocak_cpu::q8::avx2::dot4_q6k` | 6.12 s | 7.1% | `ocak_cpu::q8::avx2::rows_tile_dot8_q6k` | 4.42 s | 7.7% |
| `sched_yield` (Rayon spin/sleep) | 4.20 s | 4.9% | `sched_yield` | 2.63 s | 4.6% |
| `dot_f32_avx2` + `axpy_f32_avx2` | 1.93 s | 2.3% | `axpy_f32_2q_avx2` + `dot_f32_2q_avx2` | 3.57 s | 6.2% |
| `crossbeam` steal/pin + `syscall` | 2.16 s | 2.5% | `crossbeam` steal/pin + `syscall` | 1.45 s | 2.5% |

Key disassembly findings in the baseline (`perf_artifacts/disasm_dot4_q4k.txt`, `disasm_dot_q4k.txt`,
`disasm_dot_q6k.txt`, `disasm_dot4_iq4xs.txt`):
1. **`half::f16::to_f32()` emitted a runtime CPUID check + ~60-instruction software fallback**
   plus 3 GPR spills per superblock inside every `#[target_feature(enable = "avx2,fma")]` kernel
   because `f16c` was not enabled on the functions.
2. **YMM register spills in `dot4_q4k` / `dot4_q5k` / `dot4_q6k`:** Holding 4 separate 256-bit
   float accumulators (`acc0..acc3`) plus unpacked weights, scales, and per-token pointers spilled
   YMM registers to the stack inside the 256-element K loop.
3. **Bounds checks & redundant scale/min math inside the inner loop:** `get_scale_min_k4` branched
   per sub-block and `d[b] * sum[b]` was recomputed on every output row instead of once at
   activation quantization.
4. **4-token `gemm` overhead:** `gemm` quantized into separate `Vec`s per token, allocated a
   temporary `m × n` transposed buffer (`rt`), dispatched 4-row Rayon chunks (causing heavy
   work-stealing), and serially transposed `rt` back into `ys`.

### 2. `Qwen3.5-4B-Q4_K_M` (128 prompt + 32 decode tokens)

`gprofng` Exclusive Total CPU time dropped **116.72 s → 67.87 s (-41.9%)**, while wall-time
prefill throughput more than tripled (**13.0 → 42.7 tok/s**).

| Baseline (`4d817ef`) — 116.72 s total | Excl. CPU | Share | Final (`616e347`) — 67.87 s total | Excl. CPU | Share |
|---|---:|---:|---|---:|---:|
| `ocak_cpu::q8::avx2::dot4_q4k` | 49.75 s | 42.6% | `ocak_cpu::q8::avx2::rows_tile_dot8_q4k` | 22.16 s | 32.7% |
| `ocak_cpu::q8::avx2::dot4_q5k` | 17.50 s | 15.0% | `ocak_cpu::q8::avx2::dot_q4k` | 12.61 s | 18.6% |
| `ocak_cpu::q8::avx2::dot_q4k` | 16.67 s | 14.3% | `ocak_cpu::q8::avx2::dot_q6k` | 9.67 s | 14.3% |
| `ocak_cpu::q8::avx2::dot_q6k` | 12.03 s | 10.3% | `ocak_cpu::q8::avx2::rows_tile_dot8_q5k` | 7.19 s | 10.6% |
| `ocak_cpu::q8::avx2::dot_q5k` | 7.09 s | 6.1% | `ocak_cpu::q8::avx2::dot_q5k` | 4.69 s | 6.9% |
| `ocak_cpu::q8::avx2::dot4_q6k` | 5.74 s | 4.9% | `ocak_cpu::q8::avx2::rows_tile_dot8_q6k` | 4.36 s | 6.4% |
| `sched_yield` | 3.04 s | 2.6% | `sched_yield` | 2.00 s | 3.0% |
| `deltanet_step` (serial on 1T!) | 0.035 s* | 0.03%* | `deltanet_row_avx2` + `deltanet_batch` | 1.52 s | 2.2% |

*\*Why `gprofng` initially disguised DeltaNet:* In the baseline, `deltanet_step` ran serially on 1
thread while 11 Rayon worker threads sat blocked on futexes (which accumulate zero CPU samples).
Once matmul prefill became ~2× faster at commit `249b60a`, wall-clock timing immediately exposed
that 24 layers × 128 sequential scalar `deltanet_step` calls were consuming **~50% of prefill wall
time**. Vectorizing the row inner loop (`caca85d`) jumped prefill from **19.4 → 37.1 tok/s (+91.2%)**,
and turning it into a head-parallel L2-resident batch kernel (`92a65ad`) pushed it to **42.8 tok/s**.

### 3. `Qwen3-8B-IQ4_XS` (64 prompt + 16 decode tokens, baseline profile)

Baseline `gprofng` (87.18 s total): `dot4_iq4xs` 51.45 s (59.0%), `dot_iq4xs` 24.99 s (28.7%),
`dot_q6k` 3.50 s (4.0%), `sched_yield` 1.86 s (2.1%), `dot4_q5k` 1.49 s (1.7%). Optimizing IQ4_XS
scale unpacking, hoisted LUTs (`0e96d51`), and 8-token packed tiles (`5aa3c53`) lifted prefill
from **12.95 → 22.5 tok/s (+73.7%)**.

## Iteration Log (What Worked)

Every optimization was landed as one atomic commit on `perf/cpu-optimizations`, tested for
correctness, and benchmarked before moving on.

| # | Commit | Summary & Why It Worked | Measured Effect (warm avg) |
|---|---|---|---|
| 1 | `3b9ec74` | **Hardware F16C (`_mm_cvtph_ps`) for block scales** (`q8.rs`). Replaced `half::f16::to_f32()` (runtime CPUID check + ~60-inst software branch per superblock) with `f16c` helpers `h()` and `h2()` (loads adjacent `d, dmin` pair in one conversion). Runtime dispatch checks `avx2 && fma && f16c`. | 1.7B: prefill 42.2 → 43.4 (+2.8%), decode 19.7 → 20.6 (+4.6%).<br>3.5-4B: 13.0/6.53 → 13.3/6.7 (+2.3%/+2.6%).<br>8B-IQ4: 12.95/5.0 → 13.2/5.1 (+1.9%/+2.0%). |
| 2 | `2f20a23` | **Precomputed `dsum`, branchless K4 scales, zero-spill Q4_K / Q5_K** (`q8.rs`). Precomputed `dsum[b] = d[b] * sum[b]` once in `Q8Act::quantize`; branchless 3-word `unpack_scales_k4`; shift+mask `qh` high bits in `Q5_K`; unpack+add `hsum4_epi32` (avoids slower `vphaddd` on Zen 2) into a single `__m128` `acc`/`minacc`, eliminating YMM spills and bounds checks while keeping `gemm` bit-identical to `gemv`. | 1.7B: prefill 43.4 → **52.6 (+21.2%)**, decode 20.6 → 20.4.<br>3.5-4B: prefill 13.3 → **15.6 (+17.3%)**, decode 6.7 → 6.6. |
| 3 | `b073826` | **Unsigned zero-sign Q6_K using half-block `sum16`** (`q8.rs`). Added 16-element half-block sums `sum16` to `Q8Act` (reusing `s01`/`s23` already computed in `quantize_avx2`); kept 6-bit weights unsigned in `[0..63]` (`63 * 127 * 2 = 16002 <= 32767` fits signed `i16` in `vpmaddubsw`) and subtracted `32 * (s0 * a + s1 * b)` in `i32`, eliminating `sub_epi8` and all `vpsignb` instructions. | 1.7B: prefill 52.6 → 53.7 median (+2.1%), decode 20.4 → **21.1 (+3.4%)**.<br>3.5-4B: prefill 15.6 → 15.2 (-2.6% temporary `Vec` alloc overhead fixed in #5), decode 6.6 → 6.6. |
| 4 | `0e96d51` | **Optimized IQ4_XS, IQ4_NL, Q8_0, Q4_0, Q5_0 AVX2 Q8 kernels** (`q8.rs`). Hoisted 256-bit `KVALUES_IQ4NL` LUT and precomputed `\|LUT\|` (avoiding per-block `abs_epi8`); single `u32 + u16` scale unpack in `IQ4_XS`; unsigned `q` + `-8*sum`/`-16*sum` correction in `Q4_0`/`Q5_0`; `hsum4_epi32` + `__m128` accumulators. | 8B-IQ4: prefill 13.2 → **14.3 (+8.3%)**, decode 5.1 → 5.13.<br>`ocak parity-test` Vulkan vs CPU cosine = `0.999487` (> `0.999`). |
| 5 | `5aa3c53` | **Packed 8-token `Q8Batch`, `rows_tile_dot8_*` microkernels, zero-alloc `gemm`** (`q8.rs`, `gemv.rs`). Thread-local reused `Q8Batch` stores 8 tokens contiguously per block tile (quantized in parallel); `rows_tile_dot8_*` (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0, Q5_0) unpacks each weight row once per 8 tokens (2× less unpack work), loads scales/`dsum`/`sum16` with single 256-bit `vmovups` (zero gathers, zero spills), and writes 16-row strips directly into `ys` (eliminating `rt` allocation, serial transpose, and 4-row Rayon chunks). | 1.7B: prefill 53.7 → **94.8 (+76.5%; 2.25× base!)**, decode 20.1.<br>3.5-4B: prefill 15.2 → **17.4 (+14.5%)**, decode 6.6.<br>8B-IQ4: prefill 14.3 → **22.0 (+53.5%; 1.70× base!)**, decode 4.85. |
| 6 | `b57bf95` | **Prefetched `hsum4` decode kernels, tuned `gemv` chunking, multi-target APIs** (`q8.rs`, `gemv.rs`, `lib.rs`). Vectorized 4-subblock `hsum4_epi32` + `_mm_prefetch` (2 superblocks ahead) keeping 1 sequential weight stream per thread; single-dispatch `rows_dot_q8` per Rayon chunk; tuned chunk size (`32` rows, `128` for vocab `>= 32768`); exported `gemv_multi` / `gemm_multi`. | 1.7B: decode 20.1 → **20.7 (+3.0%)**, prefill 94.9.<br>8B-IQ4: decode 4.85 → **5.15 (+6.2%)**, prefill 22.0.<br>3.5-4B: prefill 17.6, decode 6.53. |
| 7 | `249b60a` | **Fused QKV / Gate+Up / DeltaNet matmuls, `chunk_len = 64`, decode scratch reuse** (`gemv.rs`, `cpu_exec.rs`). Zero-alloc stack prefix tables in `gemv_multi`/`gemm_multi`; fused QKV, Gate+Up, and 4-way DeltaNet projections in `CpuExec` (cutting Rayon barriers/layer from 7–8 to 4 and quantizing shared inputs once); raised dense prefill `chunk_len` 32 → 64; persistent `CpuScratch` in `CpuExec::run_layers`. | 1.7B: prefill 94.9 → **100.6 (+6.0%)**, decode 20.8.<br>3.5-4B: prefill 17.6 → **19.4 (+10.1%)**, decode 6.53 → **7.50 (+14.9%!)**.<br>8B-IQ4: prefill 22.0 → **22.7 (+3.2%)**, decode 4.85. |
| 8 | `caca85d` | **GQA-grouped page-walk AVX2 attention, AVX2 DeltaNet, AVX2 RMSNorm/add** (`ops.rs`). Rewrote `attention_swa_cap_vis_sinks` (KV-head outer, page-by-page walk, 2q/4q AVX2 dot & axpy sharing each K/V vector across GQA query heads, thread-local `ATTN_SCORES`, KV-head parallelism on long-context decode without nested Rayon). Added AVX2/FMA `deltanet_row_avx2` + stack `q_norm`/`k_norm`, and AVX2/FMA `rms_norm`, `rms_norm_heads`, `add`. | `attention_cpu_bench`: **4.857 → 0.635 ms/call (7.65×)**.<br>1.7B: prefill 100.6 → **102.3**, decode 20.8 → **22.5 (+8.2%)**.<br>3.5-4B: prefill 19.4 → **37.1 (+91.2%; 2.85× base!)**, decode 7.50 → **7.90 (+5.3%)**. |
| 9 | `92a65ad` | **Head-parallel L2-resident `deltanet_batch` & parallel `deltanet_step`** (`ops.rs`, `cpu_exec.rs`). Added `ops::deltanet_batch`: channel-parallel conv1d+SiLU, then head-parallel DeltaNet recurrence & gated RMSNorm with tokens as the inner loop so each head's 64 KiB `ssm_state` stays L2-resident across all 64 chunk tokens (bit-identical to sequential loop). Parallelized `deltanet_step` across value heads for decode. | 3.5-4B: prefill 37.1 → **42.8 (+15.4%; 3.30× base!)**, decode 7.90 → **8.03 (+1.6%; 8.77 on final 3-run avg)**. |
| 10 | `616e347` | **CPU-offloaded MoE expert paths & AVX2 `Q8KAct::quantize`** (`q8.rs`, `gemv.rs`, `qwen4_exec.rs`, `nemochonk_vk.rs`, `nemochonk_exec.rs`, `nemotron_h_exec.rs`, `xing_exec.rs`). Added AVX2 `quantize_q8k_avx2`; added single-thread Q8 AVX2 `gemv_serial` (and routed `gemm_serial(..., n==1)` to it); replaced slow f32 `row_dot` in `Qwen4Exec` with Q8 AVX2 + shared `Q8Act` across routed experts + delegated `delta_net_step` to `ops::deltanet_step`; parallelized routed experts with shared `Q8Act` in `NemoChonk` & `Nemotron-H`; AVX2 `dot_f32`/`axpy_f32` + Q8 `gemv_serial` in `XingExec` MLA CPU fallback. | `iq_expert_gemv_bench` (1T cold): IQ2_XS 768×4096 487.1 µs (`q8k` 368.9 µs, 1.32×); 4096×768 466.2 µs (`q8k` 352.1 µs, 1.32×); IQ3_S 4096×768 473.2 µs (`q8k` 416.1 µs, 1.14×). All 3 dense/hybrid CPU models stayed at full peak speed. |

## Round 2 (`perf/cpu-and-apu-v2`, base `2802821` → `ab410f0`)

Follow-up optimization pass branched from `master` (`2802821`, after Round 1 merged and desktop
review commit `8c57606`). Covers remaining CPU bottlenecks (register spills, last-layer prefill,
Rayon barrier overhead, F16C KV cache, low-bit 8-token prefill kernels, AVX2 `exp`/SwiGLU/softmax,
parallel `CpuExec::moe_ffn`) plus AMD Renoir APU Vulkan tuning (logged in
`docs/PERFORMANCE.md`).

### Summary: Round-1 Base (`4d817ef`) vs Round-2 Base (`2802821`) vs Final (`ab410f0`)

| Benchmark | Workload | R1 Base (`4d817ef`) | R2 Base (`2802821`) | R2 Final (`ab410f0`) | vs R2 Base | vs R1 Base |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-1.7B-Q4_K_M` — Prefill | 128p / 64d | 42.2 tok/s | 101.4 tok/s | **121.7 tok/s** (`121.7, 120.0, 123.3`) | **+20.0%** | **2.88×** |
| `Qwen3-1.7B-Q4_K_M` — Decode | 128p / 64d | 19.7 tok/s | 19.1 tok/s | **23.2 tok/s*** (idle at `f198e11`; peak `23.5`) | **+21.5%** | **+17.8%** |
| `Qwen3-1.7B-Q4_K_M` — Prefill | 1024p / 64d (1600 tok) | — | 66.25 tok/s | **93.0 tok/s** (`93.7, 91.9, 93.5`) | **+40.4%** | — |
| `Qwen3-1.7B-Q4_K_M` — Decode | 1024p / 64d (1600 tok) | — | 12.65 tok/s | **16.35 tok/s*** (`15.8` at `f198e11`) | **+29.2%** | — |
| `Qwen3.5-4B-Q4_K_M` — Prefill | 128p / 32d | 13.0 tok/s | 42.4 tok/s | **47.1 tok/s** (`46.9, 47.1, 47.4`) | **+11.1%** | **3.62×** |
| `Qwen3.5-4B-Q4_K_M` — Decode | 128p / 32d | 6.53 tok/s | 6.67 tok/s | **8.33 tok/s** (`8.87` idle at `929dde1`) | **+24.9%** | **+27.6%** |
| `Qwen3-8B-IQ4_XS` — Prefill | 64p / 16d | 12.95 tok/s | 21.05 tok/s | **24.8 tok/s** (`24.7, 24.5, 25.3`) | **+17.8%** | **1.92×** |
| `Qwen3-8B-IQ4_XS` — Decode | 64p / 16d | 5.0 tok/s | 6.15 tok/s | **6.77 tok/s** (`6.7, 6.8, 6.8`) | **+10.1%** | **+35.4%** |
| `attention_cpu_f16_bench` (32q/8kv, hd=128, pos=1023) | Micro-bench | 4.857 ms (f32) | 1.042 ms (f32) | **0.333 ms (f16)** / 0.604 ms (f32) | **3.13×** | **14.6×** |
| `gemm_lowbit_bench` (2048×2048×64) | Micro-bench | — | — | Q2K 1.67 ms / Q3K 1.71 ms / IQ2S 1.69 ms / IQ3S 1.85 ms | 256–321 GOPS/s | — |

*\*Note on decode measurements:* `ab410f0` made no code changes to CPU decode vs `f198e11` (only
rewrote `0.693_359_375_f32` to the bit-identical expression `710.0_f32 / 1024.0_f32` for
`clippy::excessive_precision`). The final `ab410f0` run overlapped active desktop/browser load
(`firefox`/`kwin_wayland`), which did not affect compute-bound prefill (`121.7` / `93.0` /
`47.1` / `24.8 tok/s`) or 8B decode (`6.77 tok/s`), but contended DDR4 bandwidth on 1.7B decode
(`17.4` / `14.2 tok/s`, identical with `OCAK_CPU_SPIN=0` and `OCAK_CPU_KV_F32=1`); clean idle
decode measurements from `f198e11` (`23.2` / `15.8–16.35 tok/s`) are shown above.

### Desktop review (Ryzen 5 5600, 12 threads, DDR4)

Checked before merging, at temperature 0 against master, prompts of 1,000 tokens:

- **Spinning worker pool: now off by default** (`OCAK_CPU_SPIN=1` turns it on). On the 5600 it gained nothing (-4 to +4%),
  and next to 4 busy threads of other programs decode fell from 27 to 6 tok/s (Qwen3 1.7B), because every step waited for
  every worker, also one that was not running. Workers now join a step only while it is open, and only those that joined
  are waited for: 13 tok/s, still half of Rayon's. A panic in a worker now reaches the caller.
- **MoE experts are split by rows** (`gemv_each`), not one thread per expert: models use 4-8 experts per token, so most
  cores were idle (LFM2.5 8B-A1B decode 32 -> 23 tok/s). Now 32 -> 34.
- Result: prompts Qwen3 1.7B 176 -> 211 tok/s, Qwen3.5-4B 84 -> 92, LFM2.5 8B-A1B 159 -> 179, MiniCPM5 15B 70 -> 80;
  decode of dense models within 5%, MiniCPM5 15B 14 -> 18. With 4 busy threads prompts are 7-20% faster and decode 2-6%.
- The `qmm_tiled` change also reaches discrete AMD cards (`PACK16`): within 2% on an RX 6700 XT.

The speeds in the table above were measured on the laptop with the pool on.

### Round-2 Iteration Log (What Worked)

| # | Commit | Summary & Why It Worked | Measured Effect (warm avg / interleaved A/B) |
|---|---|---|---|
| 11 | `8e026af` | **`permute2x128` 8-token reduction & zero-spill `dot8_q4k/q5k/q6k`** (`q8.rs`). Replaced two 128-bit `hsum4_epi32` + `vinserti128` in `dot8_u8_block`/`dot8_i8_block` with `hsum4_half_epi32` + `_mm256_permute2x128_si256` + single 256-bit `vpaddd`. Split `minacc` pass out of `rows_tile_dot8_q4k`/`q5k` (`unpack_scales_only_k4` / `unpack_mins_k4`) and reloaded L1-resident `qh`/`ql` in `q5k`/`q6k`, shrinking `rows_tile_dot8_q4k` stack frame from `0x178` → `0x48` bytes (zero YMM spills). | 8B-IQ4 prefill: 21.05 → **22.75 tok/s (+8.1%)**.<br>1.7B peak 104.2, 3.5-4B peak 42.9; bit-identical to `gemv`. |
| 12 | `98bfa08` | **Last-layer prefill skip in `CpuExec::layers_batched`** (`cpu_exec.rs`). On the final layer (non-canvas, non-looping), updates KV/recurrent state for all chunk tokens, returns early on non-final chunks, and runs Q/attention/wo/wout + FFN only for the final token on the final chunk. | 1.7B (128p): 101.5 → **105.6 (+4.0%, peak 109.5)**.<br>1.7B (1024p): 66.25 → **68.9 (+4.0%)**.<br>3.5-4B (128p): 42.4 → **44.0 (+3.8%)**. Byte-identical vs `OCAK_CPU_NO_BATCH=1`. |
| 13 | `929dde1` | **Persistent spin-then-park CPU worker pool** (`pool.rs`, `gemv.rs`, `ops.rs`, `q8.rs`, `cpu_exec.rs`). Added `ocak_cpu::pool::parallel_for` with 64-byte padded atomics, Dekker `SeqCst` park/wake (0 syscalls during active inference, Condvar park after `65_536` spins = 0% idle CPU), `OCAK_CPU_SPIN=0` and nested/concurrent Rayon fallback, panic safety. Wired into GEMV/GEMM/Q8Batch/attention/DeltaNet. | Interleaved 3-pair A/B (`SPIN=1` vs `SPIN=0`):<br>1.7B: prefill 106.9 → **111.5 (+4.3%)**, decode 21.6 → **22.7 (+5.1%, `ocak run` 24.2)**.<br>3.5-4B: prefill 43.5 → **45.0 (+3.4%)**, decode 8.07 → **8.87 (+9.9%)**. |
| 14 | `73b0e2f` | **F16 CPU KV cache with hardware F16C GQA attention** (`ops.rs`, `cpu_exec.rs`). Switched `CpuExec::kv` to `CpuKv::F16(Vec<u16>)` when AVX2+FMA+F16C is detected (`OCAK_CPU_KV_F32=1` override; transparent F16↔F32 `export/import_kv_page`), with `_mm256_cvtph_ps` 1q/2q/4q AVX2 attention kernels. Cuts KV cache RAM and bandwidth in half. | Interleaved 2-pair A/B on 1.7B (1024p/64d): prefill 69.7 → **82.6 (+18.5%)**, decode 14.55 → **16.35 (+12.4%)**.<br>`attention_cpu_f16_bench`: **1.042 → 0.487 ms/call (2.14×)**; 50% KV RAM saved. |
| 15 | `7290b42` | **Packed 8-token `rows_tile_dot8_*` for `Q2_K`, `Q3_K`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`** (`q8.rs`, `gemv.rs`). Added `dot8_grid_block` and 6 new low-bit 8-token prefill microkernels, updating `dot_q2k` (`sum16`) and `dot_q3k` for bit-identity between `gemm`, `gemm_serial`, and `gemv`. | `gemm_lowbit_bench` (2048×2048×64): Q2K 1.67 ms (320.7 GOPS/s), Q3K 1.71 ms (314.1), IQ2XS 2.08 ms (258.0), IQ2S 1.69 ms (318.0), IQ3XXS 2.09 ms (256.3), IQ3S 1.85 ms (290.2). |
| 16 | `f198e11`, `ab410f0` | **AVX2 `exp`/SwiGLU/softmax & parallel `CpuExec::moe_ffn`** (`ops.rs`, `cpu_exec.rs`). Added Cody-Waite degree-6 AVX2+FMA `exp_ps_avx2` (`< 5e-7` rel err, `710.0 / 1024.0` exact hi constant) vectorizing `ops::swiglu` and attention `softmax_row_inplace` (f32 and f16 KV). Parallelized `CpuExec::moe_ffn` routed experts via `pool::parallel_for` with shared `Q8Act` + fused `mvh_multi` on shared experts. | `attention_cpu_f16_bench`: f32 1.042 → **0.604 ms (-42%)**, f16 0.487 → **0.333 ms (-32%; 14.6× vs original 4.857 ms)**.<br>1.7B (1024p): 82.6 → **90.65 (+9.7%; 93.0 final)**.<br>1.7B (128p): 111.5 → **119.3 (+7.0%; 121.7 final)**.<br>3.5-4B (128p): 45.0 → **46.05 (+2.3%; 47.1 final)**. |
| 17 | `e68ddda` | **Lossless speculative verification & prompt lookup on `CpuExec`** (`cpu_exec.rs`, `engine.rs`). Implemented `forward_verify2`, `forward_verify2_argmax`, `forward_verify_logits`, `forward_verify_argmax`, `snapshot_recurrent`, `restore_recurrent`, `restore_recurrent_to`, and `max_verify_drafts` on `CpuExec`, and enabled adaptive prompt lookup (`LOOKUP_MAX_DRAFTS_ADAPTIVE`) for `BackendKind::CpuAvx2`. Uses bit-identical `rows_tile_dot8_*` GEMM + lazy per-token `ShortConv`/`DeltaNet` rollback snapshots, unlocking both prompt lookup and `OCAK_DRAFT_MODEL` on CPU. | Code-rewrite prompt (`OCAK_PROMPT_LOOKUP=0 → 1`, byte-identical):<br>1.7B greedy (140 tok): 23.7 → **48.0 tok/s (2.03×, peak 83.0, 92% acc)**.<br>1.7B T=0.7 (100 tok): 23.9 → **60.1 tok/s (2.51×, peak 82.6, 93% acc)**.<br>3.5-4B DeltaNet greedy (120 tok): 6.3 → **12.8 tok/s (2.03×, peak 15.1, 94% acc)**.<br>3.5-4B T=0.7 (80 tok): 6.5 → **13.7 tok/s (2.11×, peak 15.3, 96% acc)**.<br>Draft model (`1.7B → 8B`): byte-identical. Non-matching prose: `LookupGate` backs off after 1–2 probes. Models with IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S weights use no drafts on the CPU: their batched kernels round differently from single steps (`gemm_is_exact`), so drafts could change the text. |

## Tried and Rejected (Dead Ends & Negative Findings)

- **4-row simultaneous decode (`dot_4rows_q4k` / `dot_4rows_q6k`) + coarse static Rayon chunking (`chunk = m / 48`)** — *Tested between commits #5 and #6, reverted.*
  - **Hypothesis:** Processing 4 output weight rows simultaneously per thread during decode should amortize loading the quantized activation `Q8Act` 4×, and larger static chunks (`m / 48`) should cut Rayon scheduling overhead.
  - **Result:** **Regressed decode across the board:**
    - `Qwen3-1.7B-Q4_K_M`: decode `20.1 → 18.0 tok/s (-10.4%)`
    - `Qwen3.5-4B-Q4_K_M`: decode `6.6 → 6.33 tok/s (-4.1%)`
  - **Why it failed:**
    1. `Q8Act` for a single decode token is only ~2–6 KiB and already sits hot in L1d (32 KiB/core); amortizing L1 hits saved almost nothing.
    2. Meanwhile, 4 concurrent strided weight streams × 12 SMT threads = 48 concurrent streams, which overwhelmed Zen 2's hardware L1/L2 stride prefetchers and caused cache-set conflicts.
    3. Holding 4× unpacked scale arrays simultaneously spilled registers to the stack.
    4. Coarse static chunks (`m / 48`) created tail stragglers across the two 4 MiB CCXs when one SMT sibling stalled.
  - **Resolution:** Reverted immediately; replaced in `b57bf95` with single-stream prefetched 4-subblock `hsum4_epi32` decode + chunk size `32` (`128` for vocab `>= 32768`), which **gained +3.0% on 1.7B and +6.2% on 8B decode**.

- **2-row × 8-token (`M=2, N=8`) register-blocked `rows_tile_dot8_q4k` (`crates/ocak-cpu/src/q8.rs`)** — *Tested on `perf/tier1-cpu-spec-apu-zerocopy`, reverted.*
  - **Hypothesis:** Computing 2 output weight rows simultaneously against the same 8-token packed activation slice (`x0..x7`, `ad`, `dsum`) should halve L1d activation loads during CPU prefill.
  - **Result:** Bit-identical (`22/22` tests passed), but **regressed `Qwen3-1.7B` CPU prefill by ~4%** (`114.4 → 109.5 tok/s`).
  - **Why it failed:** Keeping `lo0`/`lo1` live across the second 4 tokens alongside `acc0/acc1`, `w0/w1`, `mask/ones`, and 8 partial products exceeds x86_64's 16 YMM registers (causing inner-loop spills), and 1-row `rows_tile_dot8_q4k` is already compute-port bound on `vpmaddubsw`/`vpmaddwd` rather than L1d load-port bound on Zen 2 (2×256-bit load ports/cycle).
  - **Resolution:** Reverted cleanly.

- **`MADV_HUGEPAGE` on Linux GGUF mmaps (`crates/ocak-gguf/src/gguf.rs`)** — *Tested on Round 2 (`perf/cpu-and-apu-v2`), reverted.*
  - **Hypothesis:** Advising 2 MiB transparent huge pages on the mapped GGUF weight file should reduce dTLB misses across multi-gigabyte sequential sweeps.
  - **Result:** No steady-state gain on this kernel (`transparent_hugepage/enabled = [always]`, so read-only file folios already benefit where possible), while cold page-in of `Qwen3-8B-IQ4_XS` (4.27 GiB on 11 GiB RAM) regressed badly (`4.0 tok/s` cold prefill) due to synchronous kernel folio compaction stalls under tight memory.
  - **Resolution:** Reverted cleanly.

- **Restricting Rayon thread count to physical cores (`RAYON_NUM_THREADS=6`)** — *Tested on baseline `Qwen3-1.7B-Q4_K_M` (128p / 64d), kept default 12 threads.*
  - Sweep results:
    | `RAYON_NUM_THREADS` | Prefill (tok/s) | Decode (tok/s) |
    |---:|---:|---:|
    | 4 | 34.6 | 16.1 |
    | 6 (physical cores) | 40.8 | 17.9 |
    | 8 | 41.7 | 19.2 |
    | 10 | 42.6 | 20.4 |
    | **12 (default SMT)** | **42.4** | **20.9** |
  - **Why:** On Zen 2, decode is DRAM-latency-sensitive (2-channel DDR4/LPDDR4X) and benefits from SMT hiding memory stalls across 12 hardware contexts (+16.8% decode at 12T vs 6T), while prefill peaks at 10–12T. Keeping the default Rayon pool (all 12 threads) is optimal.

## Correctness & Reference Parity

- **Unit test suite at `ab410f0`:**
  - `cargo test -p ocak-cpu`: **20 passed, 0 failed** across all 4 runtime modes (default,
    `OCAK_CPU_Q8=0`, `OCAK_CPU_SPIN=0`, and `OCAK_CPU_KV_F32=1`; spinning was the default then, now it is `OCAK_CPU_SPIN=1`), including:
    - `gemm_matches_gemv`, `gemm_four_token_kernels_are_bit_identical_to_gemv`, &
      `gemm_serial_is_bit_identical_to_gemm`: all 14 `rows_tile_dot8_*` formats (`Q4_K`, `Q5_K`,
      `Q6_K`, `Q2_K`, `Q3_K`, `IQ4_XS`, `IQ4_NL`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q8_0`,
      `Q4_0`, `Q5_0`) agree across `gemv`, `gemm`, and `gemm_serial`: bit for bit, except `IQ2_XS`,
      `IQ2_S`, `IQ3_XXS` and `IQ3_S`, which are compared within 1e-3.
    - `spin_pool_parallel_for_stress_nested_and_park_wake` & `products_inside_rayon_tasks`.
    - `q8_quantize_avx2_matches_scalar` & `q8k_quantize_avx2_matches_scalar`.
    - `attention_gqa_multipage_matches_scalar_reference` & `attention_f16_kv_matches_f32_reference`.
    - `avx2_swiglu_and_softmax_match_scalar` & `deltanet_batch_is_bit_identical_to_sequential`.
  - `cargo test -p ocak-gguf`: passed.
  - `cargo test -p ocak-vk --lib -- shader_limits vk_qmm_tiled_matches_qmv vk_qmm_matches_qmv tiled_matmuls_have_no_subgroup_operations`: **4 passed, 0 failed**.
  - `cargo test -p ocak-engine --lib` (excluding GPU/HIP integration tests): **90 passed, 0 failed**.
  - CI checks: `cargo fmt --all -- --check`, `RUSTFLAGS="-D warnings" cargo check --workspace --no-default-features`,
    `cargo check -p ocak-engine --no-default-features`, and `cargo clippy` (zero warnings in all
    touched crates).
- **End-to-end greedy decode (`--temp 0`) & Vulkan-vs-CPU parity:**
  - `Qwen3-1.7B-Q4_K_M` (64 tokens): **exact byte-for-byte match** vs Round-1 baseline (`4d817ef`),
    and `OCAK_CPU_NO_BATCH=1` matches default batched prefill to 6 decimal places (`cos = 0.998648`
    vs Renoir Vulkan, closer to Vulkan than `OCAK_CPU_KV_F32=1`'s `0.998265`).
  - `Qwen3.5-4B-Q4_K_M` (32 tokens): **exact byte-for-byte match** vs Round-1 baseline (`4d817ef`);
    `ocak parity-test` Vulkan vs CPU cosine = **`0.999285`** (> `0.999`).
  - `Qwen3-8B-IQ4_XS` (16 tokens): `ocak parity-test` Vulkan vs CPU cosine = **`0.999529`** (> `0.999`;
    `libllama.so` not built in this environment).
- **Portability & `unsafe` scope:** Every AVX2/FMA/F16C kernel lives in an `#[cfg(target_arch = "x86_64")]`
  helper marked `#[target_feature(enable = "avx2,fma,f16c")]` (or `"avx2,fma"` for pure FP32 ops),
  never combining `#[inline(always)]` with `#[target_feature]`, and is entered only after runtime
  `is_x86_feature_detected!`. Scalar fallbacks remain intact and verified by unit tests.

## Open Ideas (Not Tried Yet)

- **AVX-VNNI / AVX-512 VNNI dispatch (`vpdpbusd`):** Not present on this Zen 2 host, but adding an
  `#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]` or `avxvnni` path on Zen 4 / Intel
  Alder Lake+ would collapse `vpmaddubsw + vpmaddwd + vpaddd` into a single `vpdpbusd` per 32-element
  block.
- **ARM64 NEON `sdot` / `i8mm` Q8 kernels:** Bringing the same `rows_tile_dot8_*` packed layout
  and F16 KV attention to `aarch64` (`vdotq_s32` / `vmmlaq_s32`) for Apple Silicon and ARM servers.
- **AVX2 SiLU in `deltanet_batch` / `gated_rms_norm_heads`:** Estimated ~0.5% on `Qwen3.5-4B` CPU
  prefill; left scalar to keep `deltanet_batch` bit-identical to `deltanet_step` with minimal code.
