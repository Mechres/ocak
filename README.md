# Ocak — Qwen4 HIP

Native **HIP (ROCm)** execution path for **Qwen4-35B-A3B**, a Mixture-of-Experts LLM, in the
[Ocak](https://github.com/Mechres/ocak) inference engine.

This project lives on the `qwen4-hip` branch of the `sdav142-arch/ocak-hip` fork and is developed
for a consumer 12 GB AMD card: **Radeon RX 6700 XT** (`gfx1031`, built as `gfx1030` via
`HSA_OVERRIDE_GFX_VERSION=10.3.0`), using the `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` model. The goal is
to make Qwen4-35B-A3B prefill and decode fast and correct on native HIP while keeping the model's
VRAM footprint inside the 12 GB budget.

## Progress on this project

- `c7945a9` — **Qwen4 HIP baseline**: HIP executor with 3-tier expert placement (VRAM / pinned GTT /
  host), VRAM LRU expert cache, Split-K attention, batched GDN for chunks >= 16, device
  GDN/attention/HC/residual pipeline, hipGraph capture of layers 2..40, IQ2 Q8 MoE kernels, and
  HIP audit telemetry.
- `863cc41` — **Chunkwise GDN prefill (default)**: 16-token WY-solve chunk kernel for `n >= 256`,
  step path for `n >= 16` and per-token below that; `hip_deltanet_chunk_matches_step` unit test.
- `eac00f4` — **Merge upstream `master` (`8f2f86c`)**: keeps the local Qwen4 HIP executor while
  taking upstream HIP-to-Vulkan fallback, `HipQwen4Ops`, and Windows GPU library path handling.
- `5557a85` — **Device PLE**: PLE projections, norms, gate, conv and history run on GPU while the
  n-gram table stays host-mmap; lazy host/device history sync and verify rollback snapshots.
- `b41dff2` — **Stage 1: device-resident batched prefill**: 8..256-token text prefill runs entirely
  on the stream with batched HC kernels and on-device PLE/GDN/attention/FFN, one upload/sync and one
  download; the old host path remains the fallback via `OCAK_QWEN4_BATCH_DEV=0`; stale host indexer
  guard; missing chunk-GDN gated norm and `deltanet_chunk_f32` log-decay NaN fix.
- `712c150` — **README**: documents the `qwen4-hip` branch commits.
- `e4cb1c0` — **Stage 2A + Stage 2B + DeltaNet race fix**:
  - **Stage 2A**: grouped `sdot4` Q8 kernels for IQ2_XXS / IQ2_XS / IQ2_S in
    `crates/ocak-hip/src/moe_ops.rs` (`qmmg_iq2_xxs`, `qmmg_iq2_xs`, `qmmg_iq2_s`), replacing
    generic f32 fallback `qmm_grouped_any` for those types (IQ1_M remains on the generic fallback).
  - **Stage 2B**: double-buffered GTT-to-VRAM staging of whole routed-expert layers on a dedicated
    copy stream, using a shared 660 MiB arena (`2 x 330 MiB` sets) aliased with the decode expert
    cache; GTT layers are sorted in FFN processing order, the copy stream is synchronized at chunk
    end, and staged layers' cache state is invalidated before the next decode. The placement/budget
    keeps the default 26 VRAM / 14 GTT / 0 CPU layer split.
  - **Bug 2 fix**: `deltanet_chunk_f32` inverted `(I + L)` in place while other clusters were still
    reading `L` from the same shared-memory row, causing nondeterministic results for `n >= 256`.
    The inverse now writes to a separate `sTinv` shared array, and the delta solve reads from it.

## Current verification status

Verified sequentially on RX 6700 XT (run-to-run GPU variance applies):

- `qwen4_hip_parity`: **PARITY OK (text match)**.
- `qwen4_hip_mtp_check`: verify/rollback **maxdiff 0.0000**, **HIP MTP CHECK OK** (36/60 draft
  acceptance); also passes with `OCAK_QWEN4_STAGE_MIN=8` (forced staging).
- Staged vs direct bitwise A/B: **MATCH** for `n = 8, 17, 46, 256, 512` (AB PASS).
- Direct `n = 256` run-to-run: **bit-identical** after the DeltaNet fix.
- `cargo test --release -p ocak-hip hip_deltanet_chunk_matches_step`: **pass**.
- Isolated prefill (`--prompt-tokens 512 --decode-tokens 0`, 745 tokens, default staged path):
  **542.9 tok/s** audit (1.37 s); **610.6 tok/s** profiled (1.22 s, 1060.8 ms GPU profile total).
- Stage 2A isolated prefill: **537.0 tok/s** (baseline 409 tok/s); `qmm_grouped_any` dropped from
  132 to 6 calls (773.5 ms to 35.9 ms).
- Profiled kernel highlights after Stage 2B: `qmmg_iq3_s` **173.1 ms / 198 calls** (was 368.9 ms),
  `qmm_grouped_any` **36.6 ms / 6 calls**, `qmmg_iq2_s` **47.1 ms / 66 calls**.
- Placement: **26/40 VRAM layers (6928 MiB), 14 pinned GTT layers (4620 MiB), 0 on CPU**;
  staging `2 x 330 MiB (shared expert arena 660 MiB)`.
- Audit totals: 14,191 kernel launches; H2D 8.64 GiB, D2H 26.1 MiB, D2D 14.22 GiB; 1030 stream
  syncs waiting 1.002 s; dispatch fallback only `IQ1M: qmm_grouped_q8 unavailable -> qmm_grouped`.
- Full bench (`--prompt-tokens 512 --decode-tokens 128`): prefill **691.0 tok/s**, decode
  **33.3 tok/s**, MTP **74/74**.
