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
- `ef20db4` — **Stage 3A–3D** (plan: `ocak-qwen4-hip-stage3-plan.md`):
  - **Stage 3A**: IQ1_M grouped Q8 kernel (`dqi8_moe_iq1_m` / `qmmg_iq1_m`) and IQ1_M indexed
    decode Q8 (`qmvid_q8_iq1_m`); `ex_q8_type` now includes IQ1_M. Also corrected `qmmg_iq2_xs` and
    `qmmg_iq2_s` to use `DEFINE_QMMG_S16` (two per-16 scales) instead of `DEFINE_QMMG_NOMIN` (one
    per-32 scale), fixing grouped-Q8 errors for IQ2_XS/IQ2_S.
  - **Stage 3B**: the MTP head's 432 MiB of Q4_K routed experts are placed in pinned GTT in
    `attach_mtp`, so MTP draft/verify use the GPU expert path instead of CPU matvecs
    (`OCAK_QWEN4_MTP_EXPERTS=0` disables it).
  - **Stage 3C**: the decode graph now captures all layers, PLE (with the host-gathered embedding
    pre-uploaded), the head mixer and the output head; `OCAK_HIP_PROFILE=1` disables capture like
    the other HIP backends, and the output head no longer needs a separate upload/sync per token.
  - **Stage 3D**: new `hc_reduce_q8_f32` in `moe_ops.rs` fuses hyper-connection reduce with Q8
    quantization of the sublayer input; `ffn_dev` leaves its result in `sc.out` instead of copying
    to `y_dev`; `hip_hc_reduce_q8_matches_unfused` asserts bitwise equality.
- `4143ab8` — **Stage 3E** — device sparse indexer/attention and host indexer rebuild:
  - New HIP kernels in `moe_ops.rs`: `idx_pool_f32`, `idx_score_f32`, `idx_topk_f32` and
    `qwen4_attn_sparse_f32`, with Rust wrappers `HipMoeOps::idx_pool`, `idx_score`, `idx_topk`
    and `qwen4_attn_sparse`.
  - Per-full-layer `IdxDev` device caches (raw/pooled indexer keys + norm weights) are allocated
    when `max_ctx > indexer.top_k`; device KV capacity was raised from 2048 to `max_ctx.min(4096)`.
    Device batch and decode graph paths update the device indexer caches, run top-k selection past
    `top_k`, and use sparse attention; below the threshold select-all remains equivalent to dense.
    `OCAK_QWEN4_DENSE=1` forces the dense path.
  - `restore_host_prefix` rebuilds the host KV mirror and raw/pooled indexer caches from device
    buffers when the host path takes over past `kv_cap`, so long-context prefill/decode continues
    from a valid prefix instead of falling back with empty caches.
  - `qwen4_hip_stage_ab.rs` accepts `OCAK_QWEN4_TEST_MAX_CTX`; new `qwen4_long_ab.rs` compares
    long-context HIP and Vulkan logits.
- `7ed3245` — **Stage 3 follow-up: verify device argmax and batched verify graph**:
  - `step_emb_dev` has a device-argmax mode; `run_verify_dev` keeps logits on the device when
    `want_logits=false` and downloads a single argmax word instead of the full vocabulary vector.
  - `run_verify_argmax_graph` runs all verify tokens sequentially in one cached hipGraph (one sync
    per verify), recording per-token GDN/PLE/residual snapshots and device argmaxes. The same device
    kernel sequence as single-token decode is preserved; `qwen4_hip_mtp_check` stays
    `maxdiff 0.0000`.
  - Fallback path still uses `step_argmax` (device argmax) when the batched verify graph is not
    eligible.
- **Stage 3D follow-up (working tree)** — batch HC fusions:
  - `hc_reduce_batch_q8_f32` / `HipMoeOps::hc_reduce_batch_q8` fuses batched HC reduce with Q8
    quantization of the sublayer input; `hc_mix_batch_dev` writes Q8 of `cur_batch` for the
    following sublayer, so `gdn_batch_dev`, `attn_batch_dev` and `ffn_batch_dev` no longer launch
    their own `quant_q8`.
  - `hc_lo_batch_q8_f32` / `HipMoeOps::hc_lo_batch_q8` fuses the batched HC low-rank epilogue
    (scale, SiLU head, inject tail) with Q8 quantization of the head.
  - Unit tests `hip_hc_reduce_batch_q8_matches_unfused` and `hip_hc_lo_batch_q8_matches_unfused`
    assert bitwise equality with the unfused kernel pairs.

## Current verification status

Verified sequentially on RX 6700 XT (run-to-run GPU variance applies):

- `qwen4_hip_parity`: **PARITY OK (text match)**.
- `qwen4_hip_mtp_check`: verify/rollback **maxdiff 0.0000**, **HIP MTP CHECK OK** (41/60 draft
  acceptance); also passes with `OCAK_QWEN4_STAGE_MIN=8` (forced staging) and `OCAK_QWEN4_GPU_HEAD=0`.
- Decode audit (16/64, after the verify follow-up): 729 stream syncs (was 791), D2H 47.7 MiB
  (was 105.7 MiB); decode 44.9 tok/s, MTP 31/31.
- Full bench (`--prompt-tokens 512 --decode-tokens 128`) after the verify follow-up: prefill
  709–711 tok/s, decode **42.6–42.8 tok/s**, MTP 74/74 (two repeated runs; one earlier run was
  569.6 / 34.3, consistent with the known run-to-run variance).
- `cargo test --release -p ocak-hip hip_moe_ops_match_cpu`: **pass** (includes IQ1_M grouped and
  indexed Q8 paths).
- `cargo test --release -p ocak-hip hip_hc_reduce_q8_matches_unfused`: **pass**.
- `cargo test --release -p ocak-hip hip_hc_reduce_batch_q8_matches_unfused`: **pass**.
- `cargo test --release -p ocak-hip hip_hc_lo_batch_q8_matches_unfused`: **pass**.
- `cargo test --release -p ocak-hip hip_deltanet_chunk_matches_step`: **pass**.
- `cargo test --release -p ocak-hip hip_qwen4_indexer_and_sparse_attn_match_cpu`: **pass** (pooling
  incl. `pos_buf`, score, radix top-k, select-all, and sparse attention vs CPU).
- Staged vs direct bitwise A/B: **MATCH** for `n = 8, 17, 46, 256, 512` (AB PASS).
- Direct `n = 256` run-to-run: **bit-identical** after the DeltaNet fix.
- Isolated prefill (`--prompt-tokens 512 --decode-tokens 0`, 745 tokens, default staged path):
  **711.4 tok/s** audit (1.05 s); **626.3 tok/s** profiled (1.19 s, 1032.5 ms GPU profile total).
- Profiled prefill highlights: `qmmg_iq3_s` **172.8 ms / 198 calls** (was 368.9 ms),
  `qmm_grouped_any` **absent** (0 calls; was 773.5 ms / 132 calls), `qmmg_iq2_s` 51.3 ms / 66 calls.
  After the batch HC fusions, prefill `quant_q8` is **27.3 ms / 1916 calls** (was 35.6 ms / 2396);
  isolated prefill audit 706.8 tok/s; 512/128 full bench 704.6–705.4 tok/s prefill, 42.6 tok/s decode
  (one noisy run 33.9), MTP 74/74.
- Placement: **26/40 VRAM layers (6928 MiB), 14 pinned GTT layers (4620 MiB), 0 on CPU**;
  staging `2 x 330 MiB (shared expert arena 660 MiB)`; audit inventory `gtt-expert` 45 tensors /
  4.93 GiB and no `cpu-expert` tensors.
- Audit totals (isolated prefill): 14,191 kernel launches; H2D 8.64 GiB, D2H 26.1 MiB, D2D 14.22 GiB;
  1030 stream syncs waiting 0.971 s; no dispatch fallbacks.
- Full bench (`--prompt-tokens 512 --decode-tokens 128`): prefill **710.3 tok/s**, decode
  **42.4 tok/s**, MTP **74/74** (an immediately preceding run gave 595.8 / 32.3, showing run-to-run
  variance; the 710.3 / 42.4 run was repeated at 711.7 / 42.3).
- Long-context (max_ctx 4096/5000, HIP vs Vulkan reference):
  - `n=2100` device batch sparse: same argmax (62), top-20 overlap 19/20, top-20 maxdiff 0.203,
    full-logit maxdiff 0.464; HIP dense vs sparse at `n=2100`: same argmax, 19/20 overlap.
  - `n=2100` with 2099-token prefill + single-token decode graph (sparse): same argmax (62),
    top-20 overlap 18/20, full-logit maxdiff 0.704.
  - `n=4100` with `max_ctx=5000` (device sparse through 4095, then host cache rebuild and host
    sparse continuation): same argmax (1101), top-20 overlap 19/20, full-logit maxdiff 1.186.
  - Placement with `max_ctx=4096/5000`: still 26/40 VRAM (6928 MiB), 14 GTT (4620 MiB), 0 CPU;
    default full bench with `max_ctx=2048`: 554.5 tok/s prefill, 32.8 tok/s decode, MTP 74/74.
