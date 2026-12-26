# Ocak — Qwen4 HIP

Native **HIP (ROCm)** execution path for **Qwen4-35B-A3B**, a Mixture-of-Experts LLM, in the
[Ocak](https://github.com/Mechres/ocak) inference engine.

This project lives on the `qwen4-hip` branch of the `sdav142-arch/ocak-hip` fork and is developed
for a consumer 12 GB AMD card: **Radeon RX 6700 XT** (`gfx1031`, built as `gfx1030` via
`HSA_OVERRIDE_GFX_VERSION=10.3.0`), using the `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` model. The goal is
to make Qwen4-35B-A3B prefill and decode fast and correct on native HIP while keeping the model's
VRAM footprint inside the 12 GB budget.

Latest code milestone: `3edf493` (grouped Q8 dead-column skipping).

## Key points

- **12 GB budget, 35B MoE**: 26/40 routed-expert layers in VRAM (6928 MiB), 14 in pinned GTT
  (4620 MiB), 0 on CPU, with a 640 MiB VRAM expert cache (35 slots in each GTT layer), and
  double-buffered `2 x 330 MiB` GTT-to-VRAM prefill staging. The model directory is read-only; the
  PLE n-gram table stays host-mmap.
- **Native HIP executor**: device-resident 4-stream residual pipeline, full decode hipGraph, cached
  batched verify graph for both greedy and sampled verify, device sparse indexer/attention up to
  5120 positions, chunkwise Gated DeltaNet prefill, and a device-resident MTP draft block with its own
  KV/indexer cache and cached draft graph.
- **Lossless optimization policy**: optimizations preserve the exact arithmetic and accumulation
  order of the kernels they replace. Bitwise unit tests cover the HC combine/norm/FFN-epilogue
  fusions, Q8_0 subwarp decode kernels, FFN preamble and shared-down+gate fusion, PLE norm fusions,
  and grouped-Q8 dead-column skipping. The main gates are `qwen4_hip_parity` (`PARITY OK`),
  `qwen4_hip_mtp_check` (`maxdiff 0.0000`, `HIP MTP CHECK OK`) and `ab_fix.sh` staged-vs-direct
  (`AB PASS`).
- **Current measured snapshot** on the RX 6700 XT: full bench 512/128 at **835.8-839.3 tok/s
  prefill** (+3.4% from grouped-Q8 dead-column skipping; 807.7-812.0 tok/s with
  `OCAK_HIP_QMMG_GATE=0`), **70.7-71.1 tok/s decode**, MTP **74/74**; decode audit 16/64:
  **186 stream syncs**, **10,916 kernel launches**, **7.9 MiB D2H**; isolated 745-token prefill
  profile **822.6-823.3 ms** (866.7-867.8 ms with `OCAK_HIP_QMMG_GATE=0`); graph-off decode
  profile **2085.6 ms** (unchanged).
- **Long-context Q8 KV**: device KV and MTP KV switch to packed 9-word Q8 blocks automatically when
  `max_ctx > attention.indexer.top_k` (2048 in this model), cutting KV bytes to ~28% of f32 and
  keeping 26/40 VRAM layers in place. `OCAK_QWEN4_KV_Q8=0` forces f32; `=1` forces Q8.
- **Escape hatches**: `OCAK_QWEN4_KV_Q8=0`, `OCAK_QWEN4_MTP_DEV=0`, `OCAK_QWEN4_QMV_SW=0`,
  `OCAK_QWEN4_VERIFY_BATCH=0`, `OCAK_QWEN4_RES_DEV=0`, `OCAK_QWEN4_BATCH_DEV=0`,
  `OCAK_QWEN4_HIP_GRAPH=0`, `OCAK_QWEN4_DENSE=1`, `OCAK_QWEN4_STAGE_MIN=8`, `OCAK_QWEN4_NO_STAGE=1`,
  `OCAK_QWEN4_GPU_HEAD=0`, `OCAK_HIP_QMMG_GATE=0`, `OCAK_HIP_PROFILE=1`,
  `OCAK_HIP_PROFILE_KERNELS=1`, `HIP_AUDIT=1`.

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
- **Stage 3D follow-up (`d7714c4`)** — batch HC fusions:
  - `hc_reduce_batch_q8_f32` / `HipMoeOps::hc_reduce_batch_q8` fuses batched HC reduce with Q8
    quantization of the sublayer input; `hc_mix_batch_dev` writes Q8 of `cur_batch` for the
    following sublayer, so `gdn_batch_dev`, `attn_batch_dev` and `ffn_batch_dev` no longer launch
    their own `quant_q8`.
  - `hc_lo_batch_q8_f32` / `HipMoeOps::hc_lo_batch_q8` fuses the batched HC low-rank epilogue
    (scale, SiLU head, inject tail) with Q8 quantization of the head.
  - Unit tests `hip_hc_reduce_batch_q8_matches_unfused` and `hip_hc_lo_batch_q8_matches_unfused`
    assert bitwise equality with the unfused kernel pairs.
- `484d285` — **Stage 4A: decode HC fusions**:
  - `hc_combine_norm_q8_f32` fuses the FFN `hc_combine_f32` with the following
    `rms_norm_strided_q8_f32`; `hc_scaled_add_combine_f32` fuses the FFN `add_scaled_id_f32` with
    `hc_combine_f32`. Both live in `moe_ops.rs` and are bit-identical to the old kernel pairs.
  - `Qwen4HipExec::hc_mix_dev_after_combine` replaces the `hc_combine_dev + hc_mix_dev(hc_ffn)` pair
    in `layer_dev` and the `step_emb_dev` non-graph loop; `ffn_dev` writes the updated residual
    directly into `res_dev`.
  - Unit tests `hip_hc_combine_norm_q8_matches_unfused` and
    `hip_hc_scaled_add_combine_matches_unfused` assert bitwise equality. Decode profile total dropped
    from 2264.4 ms to 2218.5 ms; `hc_combine_f32` disappeared from the profile.
- `a9047d5` — **Stage 4B: MTP / verify device path**:
  - `run_verify_argmax_graph` now handles `want_logits=true`: each verify token's logits row is
    written into a device `verify_logits` buffer (`4 * n_vocab` f32), then one sync and one download
    return every row. Exact logits are preserved (`qwen4_hip_mtp_check` rows 0..2 `maxdiff 0.0000`).
  - The MTP draft block runs on device via `MtpHip.dev: Option<MtpDev>` with its own `AttnDev`
    KV/indexer cache and a cached draft graph (`eh_proj` -> HC -> attention -> HC -> FFN -> head ->
    `lm_head` -> `argmax`), plus a device warmup path (`mtp_kv_only_dev`).
  - Decode audit syncs dropped from 729 to **186**, D2H from 47.7 MiB to **7.9 MiB**; `OCAK_MTP_PROFILE=1`
    draft time dropped from 249.3 ms to **164.9 ms** (`total` 2980.7 -> 2892.4 ms). `OCAK_QWEN4_MTP_DEV=0`
    forces the old host draft path.
- `f58544e` — **Stage 4E: Q8_0 decode kernels and FFN launch fusion**:
  - `qmv1_q8_0_sw8` / `qmv1_q8_0_sw16` pack 4 or 2 rows per 32-lane warp for Q8_0 K=256 (HC up) and
    K=512 (shared-expert down), keeping `qmv1_q8_0`'s exact per-lane block order and shuffle tree.
    `OCAK_QWEN4_QMV_SW=0` falls back to generic `qmv1_q8_0`.
  - `qwen4_ffn_prep_f32` fuses the router F32 matvec with the shared-expert gate/up Q8_0 matvecs into
    one launch; `qwen4_sh_down_dotsig_f32` fuses shared-expert down with the scalar shared gate.
  - Unit tests `hip_qmv1_q8_0_subwarp_matches_generic`, `hip_qwen4_ffn_prep_matches_generic` and
    `hip_qwen4_sh_down_dotsig_matches_generic` assert bitwise equality. Decode audit launches dropped
    from 14,008 to **13,048**; full bench decode rose from 44.4 to **45.3-45.4 tok/s**.
- `d69682a` — **Stage 4D: prefill targets**:
  - `rms_norm_groups2_f32` fuses the two PLE grouped RMSNorms (key + query); `ple_gate_norm_f32`
    fuses the PLE gate with the following grouped RMSNorm. Both are bit-identical and cut PLE launches
    per token from 5 to 3 in both the batched prefill and decode/verify device paths.
  - A 2M-float `split_buf` enables Split-K in `gpu_mm_launch` / `gpu_mm_launch_from_x` for full
    prefill chunks (`n >= 64`); small batches and verify remain non-split. `qmm_q8_0` dropped from
    102.6 ms to **68.5 ms**; isolated 745-token prefill profile total dropped from 1037.1 ms to
    **990.7 ms**.
  - Unit test `hip_qwen4_ple_fusions_match_unfused` asserts bitwise equality.
- `11b55d6` — **Stage 4C: long-context device path beyond 4096 + Q8 KV**:
  - `DEV_KV_MAX = 5120`; `kv_cap = max_ctx.min(DEV_KV_MAX)` in `crates/ocak-engine/src/qwen4_hip.rs`
    (was 4096). Device KV/indexer allocations still precede the expert budget, so the 1536 MiB reserve
    is preserved and placement stays 26/40 VRAM (6928 MiB), 14 GTT, 0 CPU.
  - Q8 KV layout: 32 values -> 8 int8 data words + one f32 scale word (9 words), identical to the
    generic packed Q8 KV helpers in `dense_ops.rs` / `hybrid_ops.rs`. New `kv_store_q8_f32`,
    `kv_store_q8_pos_f32`, and Q8 branches in `qwen4_attn_f32` (`hybrid_ops.rs`) and
    `qwen4_attn_sparse_f32` (`moe_ops.rs`). `AttnDev.q8` selects the format for each cache.
  - Auto policy: Q8 when `max_ctx > idx_top_k` (2048 here), f32 otherwise. `OCAK_QWEN4_KV_Q8=0` forces
    f32, `=1` forces Q8. Long-context configs halve KV traffic and keep sparse attention on device.
  - New `idx_store_raw_f32` / `HipMoeOps::idx_store_raw_rows` writes raw indexer keys through `pos_meta`
    (single and batched) instead of a capture-time host offset. `full_attn_dev_parts`, `mtp_kv_only_dev`
    and the batched attention path use it, making the main decode graph, MTP draft graph and batched
    verify graph position-safe with the device indexer active.
  - New `idx_pool_posrows_f32` / `HipMoeOps::idx_pool_pos_rows` pools the block completed at each
    batched position using `pos_meta`.
  - New unit tests `hip_qwen4_kv_q8_store_and_attn`, `hip_idx_store_raw_pos_buf`, and
    `hip_idx_pool_pos_rows_matches_pos_buf`.
- `8a244f5` — **Stage 4E follow-up: batched, bitwise-exact verify**:
  - `run_verify_argmax_graph` now runs 2..4 verify tokens as one batched device graph (`verify_batch_enqueue`),
    recording per-token rollback snapshots and per-token logits rows. `OCAK_QWEN4_VERIFY_BATCH=0` restores
    the sequential per-token verify graph.
  - `attn_batch_dev` gained an exact-verify mode using the single-token `rms_norm_heads` arithmetic and
    dynamic `pos_meta` for RoPE/indexer/raw-key/pooling stores; `routed_experts_batch_gpu_launch` runs small
    preloaded batches on the device without host sync (`routed_experts_gpu_launch_at`), and `cache_slot_ids`
    is sized for a full batch.
  - Batched vs sequential verify at long context (`n=4100`, `max_ctx=5000`, device sparse indexer active)
    is bit-identical over two consecutive verify chunks (`cmp` of logits + hidden rows exits 0).
  - Decode audit launches dropped from 12,916 to **10,916**; MTP profile `v2` dropped from 2684.3 ms to
    **1776.9 ms** (`total` 2892.4 -> **1984.8 ms**); full bench decode rose from 45.2 to **64.3-64.5 tok/s**.
- `672000b` — **Stage 4F: housekeeping**:
  - `OCAK_HIP_PROFILE=1` is now capture-safe: `HipFunction::launch` skips per-launch synchronization while
    inside `capture_graph`, and `HipGraphExec::launch` times whole graph replays as `hipGraph`. Qwen4 graph
    gates only disable capture for the explicit eager per-kernel mode
    `OCAK_HIP_PROFILE=1 OCAK_HIP_PROFILE_KERNELS=1`.
  - Kept verification harnesses: `qwen4_hip_parity.rs`, `qwen4_hip_mtp_check.rs`, `qwen4_hip_logits.rs`,
    `qwen4_hip_stage_ab.rs`, `qwen4_long_ab.rs`. Removed the temporary `ocak-hip/examples/chunk_det.rs`.
  - Unchanged/verified examples: `ocak bench` default remains ~70 tok/s decode at 745 context; `OCAK_HIP_PROFILE=1`
    now measures the real graph path instead of turning the graph off.
- `ff23785` — **Prefill follow-up: batched PLE projections and MTP warmup**:
  - `ple_batch_dev` now projects all tokens' PLE key/value in two batched matmuls for full prefill chunks
    (`batch >= 64`), instead of two per-token `qmv` calls per token. Small batches keep the per-token
    path so their logits stay bit-identical to decode. The key weight is 8192 x 2048 BF16, so the old
    path re-read it for every token (`qmv1_bf16` 71.5 ms / 1,745 calls).
  - `mtp_warm_rows_dev` batches MTP warmup (`eh_proj`, HC mix, K/V + K norm/RoPE, indexer) in groups of
    up to 128 tokens; `gpu_mm_launch_exact` runs projections in <=8-row `qmv` groups to keep per-row
    arithmetic identical to the per-token warmup path. Per-token warmup remains for `< 64` rows.
  - Isolated 745-token prefill profile: **990.7 ms -> 865.3 ms** (-12.7%). Full bench prefill:
    **764.5-768.7 -> 809.3-809.5 tok/s**; MTP 74/74 restored.
- `3edf493` — **Grouped Q8 prefill: skip dead columns in `qmmg_*`**:
  - `DEFINE_QMMG_NOMIN`, `DEFINE_QMMG_S16`, `DEFINE_QMMG_S16X2` and `DEFINE_QMMG_MIN` in
    `crates/ocak-hip/src/moe_ops.rs` take a trailing `skip_dead` flag. Each computes
    `ncol = min(cnt - col0, 32u)` and `active = (skip_dead == 0u) || ((ty * 2u) < ncol)`; threads
    whose columns are all past the group's count skip the `wv` LDS loads, `sdot4` loop and
    accumulator update while still loading weights/activations and hitting both barriers. Every
    stored output uses the same arithmetic order, so results are bit-identical.
  - `HipMoeOps::qmm_grouped_q8` passes 17 parameters and reads `OCAK_HIP_QMMG_GATE` (default on;
    `=0` or `=false` restores full-tile compute for A/B). New unit test
    `hip_qmmg_skips_dead_columns_bitwise` covers uneven group counts `[0, 1, 3, 7, 8, 17, 33, 11]`,
    `m = 40`, `x_div = 1` and `2`, and all types dispatched by `qmm_grouped_q8`; it asserts gate
    on/off bitwise equality and the CPU dequant reference.
  - Measured: isolated 745-token prefill profile **867.4 -> 822.7 ms** over 3 interleaved pairs
    (`qmmg_iq3_s` 174.0 -> 150.5 ms, `qmmg_iq2_s` 51.4 -> 42.5 ms, `qmmg_iq2_xxs` 24.6 -> 20.6 ms,
    `qmmg_iq3_xxs` 23.6 -> 19.9 ms); full bench 512/128 prefill **807.7-812.0 -> 835.8-839.3 tok/s**
    (+3.4%), decode unchanged, MTP 74/74. Long-context `qwen4_long_ab` n=4100/5200 and
    `depth-probe` results are bit-identical to the previous goldens.

## Current verification status

Verified sequentially on the RX 6700 XT (run-to-run GPU variance applies; logs under
`/tmp/opencode/`):

- `qwen4_hip_parity`: **PARITY OK (text match)** (`engine: HIP (qwen4exp)`).
- `qwen4_hip_mtp_check`: verify rows 0..2 and rollback **maxdiff 0.0000**, **HIP MTP CHECK OK**
  (41/60 draft acceptance); also passes with `OCAK_QWEN4_STAGE_MIN=8`, with
  `OCAK_QWEN4_MTP_DEV=0`, and with `OCAK_QWEN4_VERIFY_BATCH=0`.
- Staged vs direct bitwise A/B (`ab_fix.sh`): **MATCH** for `n = 8, 17, 46, 256, 512`, **AB PASS**.
- Unit tests: `hip_qmmg_skips_dead_columns_bitwise`, `hip_qwen4_kv_q8_store_and_attn`,
  `hip_qwen4_attn_matches_cpu`, `hip_hc_combine_norm_q8_matches_unfused`,
  `hip_hc_scaled_add_combine_matches_unfused`, `hip_qmv1_q8_0_subwarp_matches_generic`,
  `hip_qwen4_ffn_prep_matches_generic`, `hip_qwen4_sh_down_dotsig_matches_generic`,
  `hip_qwen4_ple_fusions_match_unfused`, `hip_hc_reduce_q8_matches_unfused`,
  `hip_hc_reduce_batch_q8_matches_unfused`, `hip_hc_lo_batch_q8_matches_unfused`,
  `hip_moe_ops_match_cpu`, `hip_qwen4_indexer_and_sparse_attn_match_cpu`,
  `hip_deltanet_chunk_matches_step`: **all pass** (fusion tests and the grouped-Q8 gate test assert
  bitwise equality).
- Full bench (`--prompt-tokens 512 --decode-tokens 128`, default `max_ctx=2048`, auto f32 KV):
  **835.8 / 71.1** and **839.3 / 70.7** tok/s prefill/decode, MTP **74/74**; with
  `OCAK_HIP_QMMG_GATE=0` (old full-tile compute) the same runs gave 807.7 and 812.0 tok/s prefill,
  decode unchanged within run variance (65.1 and 71.4 tok/s). Before grouped-Q8 dead-column skipping
  the baseline was 809.3 / 70.6 and 809.5 / 70.6. The Stage 3E baseline was 709-711 / 42.6-42.8;
  before batched verify the HIP path was 747.2-749.3 / 45.2. Forced Q8 at short context
  (`OCAK_QWEN4_KV_Q8=1`) measured 745.4 / 67.8 with 33/60 `mtp_check` acceptance; the auto policy
  keeps f32 at 2048, so default short-context gates are unchanged.
- Isolated prefill profile (`--prompt-tokens 512 --decode-tokens 0`, 745 tokens, default f32 KV):
  **822.6-823.3 ms total** over 3 interleaved pairs (866.7-867.8 ms with `OCAK_HIP_QMMG_GATE=0`;
  Stage 4D baseline 990.7 ms, Stage 3 baseline 1037.1 ms); `qmmg_iq3_s` **150.2-150.6 ms / 198
  calls** (was 174.0-174.2 ms), `deltanet_chunk_f32` 71.3 ms / 60, `qmm_q8_0` 68.6 ms / 840,
  `qmm_bf16` 52.9 ms / 162, `qmm_q5_k` 53.4 ms / 111, `qmmg_iq2_s` **42.5 ms / 66** (was
  51.3-51.5), `qmmg_iq2_xxs` **20.6 ms / 33** (was 24.6), `qmmg_iq3_xxs` **19.9 ms / 30** (was
  23.6), `qwen4_attn_f32` 36.5 ms / 30, `rms_norm_strided_q8_f32` 35.2 ms / 980. `qmv1_bf16` is no
  longer in the top-14 (was 71.5 ms / 1,745 calls). With Q8 KV forced at 745 tokens the pre-Q8-batch
  profile was 996.5 ms (`qwen4_attn_f32` 77.9 ms / 30).
- Decode profile (`OCAK_HIP_PROFILE=1`, 16/64, graph-off, default f32 KV): **2085.6 ms total**
  (baseline 2264.4 ms); `qmv1_q8_0` 103.0 ms / 5,040, `qmv1_q8_0_sw8` 97.7 ms / 5,040.
- Decode audit 16/64 (`HIP_AUDIT=1`, default f32 KV): **186 stream syncs** waiting 1.072 s (baseline
  729), **10,916 kernel launches**, H2D 8.59 GiB in 1180 calls / D2H **7.9 MiB** in 162 calls / D2D
  314.1 MiB, decode 67.6 last-32 tok/s (65.0 table), MTP 31/31.
- MTP profile (`OCAK_MTP_PROFILE=1`, 512/128, default f32 KV): `draft=154.9ms`, `v2=1734.4ms`,
  `total=1928.9ms`, MTP 74/74, decode 66.4 tok/s (before batched verify, `v2` was 2684.3 ms and
  `total` 2892.4 ms).
- Capture-safe profile: `OCAK_HIP_PROFILE=1` 16/64 runs the real decode/verify/MTP graphs (`hipGraph`
  899.1 ms / 63 calls, total 1106.4 ms, decode 69.8 last-32 tok/s, MTP 31/31). The old per-kernel eager
  breakdown is `OCAK_HIP_PROFILE=1 OCAK_HIP_PROFILE_KERNELS=1` (total 2094.8 ms).
- Fresh long-context HIP vs Vulkan (`qwen4_long_ab`, same binary):
  - `n=2100`, `max_ctx=4096`: same argmax (62), top-20 overlap 17/20, top-20 maxdiff 0.3800, full-logit maxdiff 0.9048.
  - `n=4100`, `max_ctx=5000`: same argmax (1101), top-20 overlap 20/20, top-20 maxdiff 0.8183, full-logit maxdiff 1.8527.
  - Depth probe (`ocak depth-probe --backend hip/vk`, depths 1000/4000/5000, 4 steps each): KL 0.0190 / 0.0013 / 0.0088, same top-1 3/4, 4/4, 4/4; mean NLL HIP 3.022 / 0.635 / 0.500 vs VK 3.004 / 0.602 / 0.570.
- Placement: **26/40 VRAM layers (6928 MiB), 14 pinned GTT layers (4620 MiB), 0 on CPU**;
  staging `2 x 330 MiB (shared expert arena 660 MiB)`, 640 MiB expert cache with 35 slots per GTT
  layer.
- Long-context checks (auto Q8 for `max_ctx > 2048`):
  - Stage 4C `qwen4_long_ab` (`AB_MAX_CTX=5000`, `OCAK_QWEN4_NO_STAGE=1`, `n=4100`): prefill exit 0,
    `first64sum=327.531336`, argmax 1101; `AB_DECODE=1` exit 0, `first64sum=330.790979`, argmax 1101;
    placement 26/40 VRAM (6928 MiB) both runs.
  - `ocak bench --prompt-tokens 4100 --decode-tokens 16` (prompt trimmed to 4164, `max_ctx=4180`):
    exit 0, prefill 530.3 tok/s, decode 36.6 tok/s, MTP 7/7, placement 26/40 VRAM (earlier Q8 runs
    524.1 / 40.4 and 506.2 / 46.4; f32 at the same shape was 495.3 / 33.8).
  - Batched-vs-sequential verify bitwise check at `n=4100`, `max_ctx=5000`, two consecutive verify
    chunks with Q8 KV: `cmp` of all 6 logits rows + 6 hidden rows exits 0.
  - Host fallback past the device cap: `qwen4_long_ab` `n=5200`, `max_ctx=6000` exits 0 with
    `first64sum=129.539296` (device KV covers 5120 positions, then dequantized host prefix continues).
  - Stage 3E HIP-vs-Vulkan reference at `n=2100`: same argmax (62), top-20 overlap 19/20,
    full-logit maxdiff 0.464; `n=4100` with `max_ctx=5000`: same argmax (1101), top-20 overlap
    19/20.

Typical build and gate commands:

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
cargo build --release -p ocak-engine --examples
cargo build --release -p ocak-cli
./target/release/examples/qwen4_hip_parity
./target/release/examples/qwen4_hip_mtp_check
./target/release/ocak bench --models-dir <models-dir> --filter qwen4 \
  --backend hip --gpu 0 --prompt-tokens 512 --decode-tokens 128
```
