# Work log: Qwen4 on HIP

The current state and the settings are in [QWEN4-HIP.md](../QWEN4-HIP.md).

Native **HIP (ROCm)** execution path for **Qwen4-35B-A3B**, a Mixture-of-Experts LLM, in the
[Ocak](https://github.com/Mechres/ocak) inference engine.

The code is part of Ocak (`--backend hip`); it was developed on the `qwen4-hip` branch of the
`sdav142-arch/ocak-hip` fork, and this file is its work log, so older sections describe older states. It is made for a consumer 12 GB AMD card: **Radeon RX 6700 XT** (`gfx1031`, built as `gfx1030` via
`HSA_OVERRIDE_GFX_VERSION=10.3.0`), using the `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` model and the
`Qwen4-35B-A3B-UD-IQ4_XS` model. The goal is to make Qwen4-35B-A3B prefill and decode fast and
correct on native HIP while keeping the model's VRAM footprint inside the 12 GB budget.

State on 2026-12-29 (the newest results are at the end of the file): branch fast-forwarded onto the merged upstream master
(`08b4479`), then IQ4_XS/Q5_K expert kernels (`9a0ebfd`), gap fixes for staging/cache/Q5_K
(`cd4a53b`), and rocBLAS FP16 solution tuning (`3df9d61`). See "Progress on 2026-12-29" below and the
detailed sections at the end.

## Progress on 2026-12-29

- **Master merge update**: fast-forwarded local `qwen4-hip` to `08b4479` (merged master, including
  upstream fixes for the HIP path, IQ kernel reduction order, `HipBuffer::zero()` wait, and
  Qwen4-isolated changes).
- **`9a0ebfd` — IQ4_XS and Q5_K expert kernels**: added `qmmg_iq4_xs`, `qmvid_q8_iq4_xs`,
  row-packed `qmvid_q8_iq4_xs_b32`, float `qmv_id_iq4_xs`; IQ4 codebook unpacked in registers via
  two `v_perm_b32` lookups. Added `qmmg_q5_k`, `qmvid_q8_q5_k`, `qmvid_q8_q5_k_b32` for the IQ4
  model's MTP experts. IQ4 prefill/decode went from ~300/30 tok/s fallback to ~592-620/51-52 tok/s
  with `PARITY OK` vs Vulkan.
- **`cd4a53b` — gap fixes**:
  - Prefill GTT->VRAM staging was off for IQ4_XS experts unless `OCAK_QWEN4_STAGE_MIN=N` was set (direct GTT
    faster on IQ4/IQ3: IQ4 745-token prefill 590.8 vs 464.9 tok/s). Staged/direct remains bitwise
    (`STAGE_AB_MATCH`). (Revisited 2026-12-31: with the 1024-row default chunk and tiled/X2 kernels
    staging is a large IQ4 win; **staging is on by default for IQ4_XS too since 2026-12-31** — see
    the end of this file.)
  - Model-aware expert-cache default: target 35 slots per GTT layer, capped 1536 MiB, solving GTT
    layer count iteratively. IQ4: 14/40 VRAM + 26 GTT + 1479 MiB cache (35 slots/layer) on the
    test run (live free VRAM can give 13/27/1536); IQ3: 25/40 VRAM + 15 GTT + 672 MiB (34 slots).
  - Q5_K `k<=512` row-packed 16-lane decode + aligned `w32` qh loads: `k=512,m=2048` 62.2 ->
    10.9 us/call; `k=2048,m=512` 10.4 -> 8.4 us/call.
  - IQ4 warm 512/128 median **610.2 prefill / 66.7 decode tok/s** (3 runs: 610.2/66.7,
    631.5/71.4, 562.6/62.9; MTP 74/74), up from ~51-52 decode. IQ3 ~690-725 prefill / ~82 decode
    (host page-cache variance).
- **`3df9d61` — rocBLAS solution tuning**: added `RocBlasGemm::gemm_f16_solution`, 39-row
  `F16_SOLUTIONS` table for gfx1030 / rocBLAS 5.8.0 (buckets 64..512, exact `ldc=m` layout),
  version/arch guard with default fallback, and tuned `FP16_WINS` (152 entries, covers actual IQ4
  PLE/router/indexer shapes). Tuned FP16 GEMMs are 2.8-7.6x faster than default rocBLAS picks;
  still opt-in (`OCAK_HIP_PREFILL_BLAS=1`), non-bitwise, limited to F32/BF16/F16 dense layers
  (~5% of IQ4 prefill kernels); decode and quantized weights unaffected.
- **Gates**: `cargo +1.97.0 fmt --check`, clippy, no-default check clean; `ocak-hip` 54 passed /
  6 ignored; engine qwen4 12 passed / 9 ignored; IQ3/IQ4 `qwen4_hip_parity` `PARITY OK`; MTP check
  default and `STAGE_MIN=8` `maxdiff 0.0000`, `HIP MTP CHECK OK`.

## Key points

- **12 GB budget, 35B MoE**: placement depends on live free VRAM (desktop use moves it by one
  layer): IQ3 ~25-26/40 routed-expert layers in VRAM +14-15 in pinned GTT; IQ4 ~13-14/40 VRAM +
  26-27 GTT; 0 CPU when the GTT budget fits. Model-aware VRAM expert cache targets 35 slots per GTT
  layer (640..1536 MiB): IQ3 ~672 MiB, IQ4 ~1479-1536 MiB. Prefill GTT-to-VRAM staging is
  on by default for all expert formats, IQ4_XS included since 2026-12-31 (`OCAK_QWEN4_NO_STAGE=1`
  disables, `OCAK_QWEN4_STAGE_MIN=N` sets the minimum chunk). The model directory is read-only;
  the PLE n-gram table stays host-mmap.
- **Native HIP executor**: device-resident 4-stream residual pipeline, full decode hipGraph, cached
  batched verify graph for both greedy and sampled verify, a growable device sparse indexer/attention
  cache (base 5120 positions, grows on demand up to max_ctx), chunkwise Gated DeltaNet prefill, and
  a device-resident MTP draft block with its own KV/indexer cache and cached draft graph.
- **Lossless optimization policy**: optimizations preserve the exact arithmetic and accumulation
  order of the kernels they replace. Bitwise unit tests cover the HC combine/norm/FFN-epilogue
  fusions, Q8_0 subwarp decode kernels, FFN preamble and shared-down+gate fusion, PLE norm fusions,
  and grouped-Q8 dead-column skipping. The main gates are `qwen4_hip_parity` (`PARITY OK`),
  `qwen4_hip_mtp_check` (`maxdiff 0.0000`, `HIP MTP CHECK OK`) and `ab_fix.sh` staged-vs-direct
  (`AB PASS`).
- **Current measured snapshot** on the RX 6700 XT (2026-12-29, `BATCH_MAX = 512`):
  - IQ3 512/128 warm ~**690-725 prefill / 82 decode tok/s**, MTP 74/74 (same model earlier gave
    1026 / 83.8 when host page cache was clean); IQ3 placement ~25/40 VRAM + 15 GTT, 672 MiB cache.
  - IQ4_XS 512/128 warm median **610.2 prefill / 66.7 decode tok/s** (MTP 74/74); Vulkan same run
    **1036.7 / 107.1**; placement 14/40 VRAM + 26 GTT, 1479 MiB cache (or 13/27/1536).
  - Decode audit (16/64, IQ3 quick-wins baseline): 186 stream syncs, 9,746 kernel launches,
    7.9 MiB D2H / 162 calls.
  - Opt-in `OCAK_HIP_PREFILL_BLAS=1` uses tuned gfx1030/rocBLAS 5.8.0 FP16 solution indices for
    F32/BF16/F16 dense prefill (non-bitwise, off by default); only those layers benefit.
- **Long-context Q8 KV**: device KV and MTP KV switch to packed 9-word Q8 blocks automatically when
  `max_ctx > attention.indexer.top_k` (2048 in this model), cutting KV bytes to ~28% of f32 and
  keeping 26/40 VRAM layers in place. `OCAK_QWEN4_KV_Q8=0` forces f32; `=1` forces Q8.
- **Escape hatches**: `OCAK_QWEN4_KV_Q8=0`, `OCAK_QWEN4_KV_BASE=256`, `OCAK_QWEN4_KV_GROW=0`,
  `OCAK_QWEN4_SHRINK=0`, `OCAK_QWEN4_KV_RESERVE_MB=1024`, `OCAK_QWEN4_IDLE_SHRINK_MS=0`,
  `OCAK_HIP_QMV_BF16_WG=1` (opt-in wide BF16 matvec; non-bitwise),
  `OCAK_HIP_PREFILL_BLAS=1` (opt-in tuned rocBLAS dense prefill for F32/F16/BF16; non-bitwise),
  `OCAK_QWEN4_MTP_DEV=0`, `OCAK_QWEN4_QMV_SW=0`, `OCAK_QWEN4_VERIFY_BATCH=0`,
  `OCAK_QWEN4_RES_DEV=0`, `OCAK_QWEN4_BATCH_DEV=0`, `OCAK_QWEN4_HIP_GRAPH=0`,
  `OCAK_QWEN4_DENSE=1`, `OCAK_QWEN4_STAGE_MIN=N` (staging from N tokens, default 64; staging is on
  by default for all formats), `OCAK_QWEN4_NO_STAGE=1`, `OCAK_QWEN4_EXPERT_CACHE_MB=640..1536`,
  `OCAK_QWEN4_GPU_HEAD=0`, `OCAK_QWEN4_BATCH_MAX=N` (prefill chunk rows, 64..=2048, default 1024),
  `OCAK_HIP_QMMG_X2=0`, `OCAK_HIP_QMMG_GATE=0`, `OCAK_HIP_QMM_FLOAT_TILED=0`, `OCAK_QWEN4_GDN_CHUNK=1`
  (opt into the WY chunkwise GDN prefill; default is the batched step kernel), `OCAK_HIP_PROFILE=1`,
  `OCAK_HIP_PROFILE_KERNELS=1`, `OCAK_HIP_PROFILE_EVENTS=1`, `OCAK_HIP_PROFILE_BATCH=1` (keep the
  batched verify path while per-kernel profiling; without it the profile falls back to per-token
  verify), `HIP_AUDIT=1`.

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
- `6ef344c` — **Block-level Split-K decode attention**: `qwen4_attn_f32` (`crates/ocak-hip/src/hybrid_ops.rs`)
  splits decode positions across `(n_heads, n_tokens, n_splits)` blocks and `qwen4_attn_merge_f32` merges the
  partials. `n_tokens <= 4` uses splits (default 8, `OCAK_QWEN4_ATTN_SPLIT=0` off, `2..=16` override). Pure kernel
  times: 745/ntok1 60.2 -> **23.8 µs**, 2048/ntok1 181.1 -> **48.3 µs**, 4096/ntok1 349.8 -> **81.1 µs**.
  New test `hip_qwen4_attn_split_matches_reference`.
- `abc2b69`, `d77862a`, `6edfaad` — **Dynamic growable/shrinkable device KV cache**:
  - Replaces `DEV_KV_MAX = 5120` with a base capacity (`min(max_ctx, 5120)` by default) that grows in
    power-of-two tiers up to `max_ctx` and shrinks back on fresh/idle release. `Qwen4HipExec` implements
    `Executor::kv_capacity`, `reserve_context` and `idle_shrink_target`.
  - Growth resizes main KV, indexer raw/pooled buffers, `idx_scores` and MTP KV while preserving prefixes,
    updates the indexer stride everywhere, and invalidates the decode, verify and MTP graphs. It checks free
    VRAM with `OCAK_QWEN4_KV_RESERVE_MB` (default 512) and falls back to the host path without corrupting
    buffers if no tier fits.
  - Switches: `OCAK_QWEN4_KV_BASE` (default 5120), `OCAK_QWEN4_KV_GROW=0`, `OCAK_QWEN4_SHRINK=0`,
    `OCAK_QWEN4_KV_RESERVE_MB`, `OCAK_QWEN4_IDLE_SHRINK_MS` (default 30000).
  - Host fallback safety: never grow after fallback starts for a sequence; MTP host-prefix restoration
    propagates errors and reconstructs `rope_pos`; host indexer guards prevent partial-cache indexing.
  - 6.2k bench: 581.0 prefill / 44.0 decode tok/s; 11.7k: 506.8 / 39.1 (both under 400 s). Default
    512/128 bench 837.9 / 72.2, MTP 74/74; 4100 goldens unchanged; 5200 growth golden `110.995192`;
    `OCAK_QWEN4_KV_GROW=0` keeps the old host-fallback `129.539296`.
- `b709ee3` — **Shrink integration check and workspace hygiene**: `qwen4_hip_kv_grow` additionally shrinks
  from the grown tier back to the base tier via `reserve_context(0, true)` and runs a post-shrink forward;
  workspace formatting and CI clippy (Rust 1.97.0) are clean, with behavior-preserving lint fixes in
  `ocak-engine` and formatting-only changes in previously unformatted `ocak-hip`/example files.
- Phase 1 follow-ups (`9c06db6`, `e745c34`, `ea89914`, `254c533`) and Phase 2 (`1e27213`):
  - Stabilized `hip_qwen4_decode_bench` with finite weights, warmup, 3×300 launches and checksums;
    added the kernel-level bitwise test `hip_qmvid_row_packed_matches_legacy_bitwise` for the row-packed
    IQ3_S/IQ3_XXS path and a `legacy_median` comparison in the bench. Row-packed down projection
    measured ~65/62 µs vs ~78/77 µs legacy for IQ3_S/IQ3_XXS at `k=512, m=2048`.
  - Added `hip_bf16_qmv_bench` and tried a bitwise-safe 8-row BF16 variant; it was slower than the
    existing 4-row path (6.1 vs 5.8 µs at `k=2048, m=512, batch=1`) and was reverted.
  - Added the opt-in Vulkan-style wide BF16 matvec `qmv_bf16_wg` (256 threads/row, 128-bit loads,
    batch 1..4) behind `OCAK_HIP_QMV_BF16_WG=1` (default off; not bitwise-identical to the exact path).
    It is correctness-tested against the exact kernel by `hip_bf16_wg_matches_reference` (tolerance
    2e-3 relative). Measured: 5.8→4.6 µs (`k=2048,m=512,b=1`) and 13.0→6.4 µs
    (`k=8192,m=256,b=1`); one default 512/128 run gave 843.2/74.7 exact vs 834.4/76.0 wide
    (run variance dominates the end-to-end delta).
- Phase 3 (`d7ceb2a`, `225cfe8`, `48b86f6`, `dfdd2e6`, plus the final norm+RoPE commit):
  - **Item 1:** grouped per-stream RMSNorm+Q8 `rms_norm_hc_batch_q8_f32`; `hc_mix_batch_dev`
    now launches once instead of four times. `hip_rms_norm_hc_batch_q8_matches_unfused` compares
    `y`, `xq`, and `xsc` bitwise; `hc == 0` guard added.
  - **Item 2:** `attn_gate_q8_w` uses the existing `HipHybridOps::mul_sigmoid_q8` for Q8 output
    weights (`hip_mul_sigmoid_q8_matches_unfused`, bitwise).
  - **Item 3:** new fused `rms_norm_heads_rope_f32` in `dense_ops.rs` (one 256-thread block per
    token, 4-head groups of 64 threads matching `rms_norm_heads_f32`, shared RoPE cos/sin table,
    `pos_meta`/mode-0/mode-1 support). Used for Q/K, exact verify, MTP warm, and indexer Q where
    applicable. `hip_rms_norm_heads_rope_matches_unfused` compares against
    `rms_norm_heads` + `rope_or_meta` bitwise for `n_heads=16/2`, `n_rot=128/256`, batch 1..4,
    mode 0/1, and plain/`pos_meta` positions.
  - **Item 4:** new `ple_norm_fused_f32` combines `rms_norm_groups2_f32` and `ple_gate_norm_f32`
    per stream in one launch for `ple_batch_dev` and `ple_apply_dev_preuploaded`.
    `hip_ple_norm_fused_matches_unfused` compares all four outputs bitwise.
  - Measured `HIP_AUDIT=1` 16/64: **9,747 launches** (down from 10,957), 186 syncs,
    7.9 MiB D2H / 162 calls. Default 512/128 runs after Phase 3: **759.7 / 77.2** and
    **841.2 / 79.6 tok/s**, MTP 74/74 both.
- Phase 4 — **larger batched prefill (approved `BATCH_MAX` 256 -> 512)**:
  - `const BATCH_MAX: usize = 512` in `crates/ocak-engine/src/qwen4_hip.rs`. Placement still fits
    **26/40 VRAM layers (6928 MiB of 7044 MiB), 14 pinned GTT (4620 MiB), 0 CPU**; reserve
    invariants are unchanged.
  - Dense Split-K selection depended on `batch`, so a larger chunk changed the arithmetic order.
    Added `compute_split_k_capped` in `crates/ocak-hip/src/prelude.rs` and
    `qmm_with_split_capped` in `kernels.rs` / `iq_kernels.rs`; Qwen4 passes
    `PREFILL_SPLIT_GY_CAP = 2`, matching the historical 256-token chunk geometry. This keeps the
    4100/5200 goldens bit-identical: `327.531336` / `330.790979` / `110.995192` / `129.539296`.
  - Three default 512/128 runs: **749.3 / 71.7**, **995.2 / 79.3**, **994.1 / 79.0 tok/s**
    (median **994.1 / 79.0**), MTP 74/74. 6.2k: **591.6 / 36.7**; 11.7k: **546.9 / 42.4**.
  - Flash prefill attention prototype: implemented a query-tiled 32-row/workgroup kernel with
    8-key LDS tiles for f32/Q8 KV and a tolerance test; measured **41.2 ms vs 36.2 ms** for the
    existing `qwen4_attn_f32` in the 745-token profile (42.8 ms with BK=16). On this card the KV fits
    in Infinity Cache, so query tiling did not beat the existing kernel; the prototype was removed and
    the exact kernel kept. Prefill target of 1112 tok/s is approached (994 median) but not exceeded.

## Developer note on upstream files
The project-specific documentation lives here; `README.md` is intentionally left as the upstream Ocak
README. The only non-feature edits outside `crates/ocak-engine` are formatting/lint-only changes in
`crates/ocak-hip`, made so the pinned Rust 1.97.0 CI `fmt` and `clippy` gates pass.

## Current verification status

Verified sequentially on the RX 6700 XT (run-to-run GPU variance applies; logs under
`/tmp/opencode/`):

- `qwen4_hip_parity`: **PARITY OK (text match)** (`engine: HIP (qwen4exp)`).
- `qwen4_hip_mtp_check`: verify rows 0..2 and rollback **maxdiff 0.0000**, **HIP MTP CHECK OK**
  (34/60 draft acceptance); also passes with `OCAK_QWEN4_STAGE_MIN=8`, with
  `OCAK_QWEN4_MTP_DEV=0`, and with `OCAK_QWEN4_VERIFY_BATCH=0`; with
  `OCAK_QWEN4_KV_GROW=0 OCAK_QWEN4_KV_BASE=64` it exits 0 with `HIP MTP CHECK OK`.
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
- Decode audit 16/64 (`HIP_AUDIT=1`, default f32 KV): **186 stream syncs** waiting 1.060 s (baseline
  729), **10,957 kernel launches**, H2D 8.59 GiB in 1180 calls / D2H **7.9 MiB** in 162 calls / D2D
  314.1 MiB, decode 70.7 last-32 tok/s, MTP 31/31.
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
  - Dynamic device KV: base capacity 5120, grows on demand (powers of two up to max_ctx, VRAM
    permitting) with `OCAK_QWEN4_KV_BASE` / `OCAK_QWEN4_KV_GROW` / `OCAK_QWEN4_SHRINK` /
    `OCAK_QWEN4_KV_RESERVE_MB` (default 512) / `OCAK_QWEN4_IDLE_SHRINK_MS` (default 30000). All three
    captured graphs (decode, verify, MTP) are invalidated and recaptured on every capacity change.
  - Host fallback remains available past the current cap and with `OCAK_QWEN4_KV_GROW=0`:
    `qwen4_long_ab` `n=5200`, `max_ctx=6000` exits 0 with `first64sum=129.539296`.
  - Dynamic growth path: `qwen4_long_ab` `n=5200`, `max_ctx=6000` exits 0 with
    `first64sum=110.995192` and matches the preallocated reference (`OCAK_QWEN4_KV_BASE=6000`)
    byte-for-byte; `OCAK_QWEN4_KV_BASE=64` MTP check keeps 34/60 acceptance
    (growth-disabled fallback `OCAK_QWEN4_KV_GROW=0 OCAK_QWEN4_KV_BASE=64` also exits 0, maxdiff 0.0000).
  - Growth/shrink integration check: `qwen4_hip_kv_grow` (prefill+decode+verify) is bit-identical
    between `OCAK_QWEN4_KV_BASE=256` and `=6000`; the dynamic run also shrinks back to its base tier
    through `reserve_context(0, true)` and runs a post-shrink forward successfully.
  - Stage 3E HIP-vs-Vulkan reference at `n=2100`: same argmax (62), top-20 overlap 19/20,
    full-logit maxdiff 0.464; `n=4100` with `max_ctx=5000`: same argmax (1101), top-20 overlap
    19/20.

- **Dynamic device KV cache**: replaces the fixed `DEV_KV_MAX = 5120` cap with an
  on-demand growable/shrinkable device KV cache. Base capacity stays `min(max_ctx, 5120)` so default
  placement and benchmarks are unchanged; `Qwen4HipExec` now implements `Executor::kv_capacity`,
  `reserve_context` and `idle_shrink_target`. Growth covers main KV, indexer raw/pooled buffers,
  `idx_scores` and MTP KV, preserves existing prefixes, updates the indexer stride, and invalidates
  the decode, verify and MTP graphs. Host fallback is never started mid-sequence after growth; state
  resets on `reset_recurrent` and fresh requests, with MTP host-prefix restoration. New env switches:
  `OCAK_QWEN4_KV_BASE` (default 5120), `OCAK_QWEN4_KV_GROW` (default on), `OCAK_QWEN4_SHRINK`
  (default on), `OCAK_QWEN4_KV_RESERVE_MB` (default 512), `OCAK_QWEN4_IDLE_SHRINK_MS` (default 30000).
  New example `qwen4_hip_kv_grow` checks prefill+decode+verify bit-identical between a 256-token base
  and a preallocated reference. 6.2k/11.7k benches now finish on device (6200: 581.0 prefill / 44.0
  decode tok/s; 11700: 506.8 / 39.1). Default 512/128 bench 837.9 / 72.2, MTP 74/74; 4100 goldens
  unchanged (327.531336 / 330.790979); 5200 growth golden 110.995192.

## Phase 5B results (dense prefill GEMM / opt-in rocBLAS)

- Added dynamic rocBLAS FFI in `crates/ocak-hip/src/blas.rs` (`librocblas.so.5`/`.so`, no build-time
  ROCm dependency) with `RocBlasGemm`, `BlasOps::dequant_rows_f32`, and the opt-in
  `OCAK_HIP_PREFILL_BLAS=1` path in `Qwen4HipExec::try_blas_qmm` (called from `gpu_mm_launch` and
  `gpu_mm_launch_from_x` for n >= 64).
- Supported weights: F32/F16/BF16. Other dense quantized weights stay on the exact HIP `qmm`
  path; converting Q8_0/Q5_K/IQ4_XS/Q4_K/Q6_K and running rocBLAS was measured slower than `qmm`.
- Selection uses two measured tables generated from the full 288-case benchmark: 67 tuples where
  FP16 total beats both FP32 total and Ocak split (`FP16_WINS`), and 90 tuples where FP32 total
  beats Ocak split (`FP32_WINS`). Arbitrary chunk sizes use the nearest measured batch bucket
  (64/128/256/512/1024/2048). Cases where neither BLAS path wins fall back to exact `qmm`.
- The opt-in path is **non-bitwise** (different GEMM reduction order) and is **off by default**;
  the exact HIP path and all goldens remain unchanged. Unit tests `hip_blas_dense_matches_qmm` and
  `hip_blas_f16_dense_matches_qmm` check F32/BF16/F16/Q8_0/Q5_K/IQ4_XS/Q4_K/Q6_K outputs against
  `qmm` (tight for F32/BF16/F16, tolerance for Q8-activation types).
- Microbenchmark `hip_qwen4_prefill_blas_bench` now covers 6 shapes × 6 batches × 8 types
  (288 cases) with Ocak split/non-split, rocBLAS FP32/FP16 totals (including dequant and
  F32<->F16 conversions), and max-diff against Ocak qmm.
- Corrected selection measurements on the RX 6700 XT:
  - exact default 512/128 median (3 runs): **993.2 prefill / 79.4 decode**, MTP 74/74;
  - opt-in `OCAK_HIP_PREFILL_BLAS=1` median (3 runs): **1003.5 prefill / 79.3 decode**, MTP 74/74
    (runs 980.2/79.4, 1003.5/79.2, 1004.8/79.3);
  - 6.2k exact **798.4 / 49.3**, opt-in **814.3 / 50.4**.
- Measured in a back-to-back 745-token prefill test (same process):
  exact 744.1 / 746.7 ms vs opt-in BLAS 714.1 / 719.2 ms (~3–4% faster warm).
  A cold first `ocak bench` with BLAS enabled can be slower because rocBLAS kernel loading is
  paid on first use; the default exact path remains the recommended production setting.
- Register-tiled Q8 KV prefill attention (PolyStrata `hip_prefill_gemm.cuh`) was evaluated with
  a query-tiled prototype but was slower than `qwen4_attn_f32` (41.2 ms vs 36.2 ms at 745 tokens)
  and was not adopted.
- Dev-measured BLAS wins in the microbenchmark remain large on large shapes (e.g.
  k=2048,m=512,batch=64: Ocak ~135 us vs rocBLAS FP32 ~90 us); integration gain is much smaller
  because dense projections are only part of prefill and conversion/scratch costs offset gains.

## Phase 5A results (long-context attention/indexer)

- GQA head grouping in `qwen4_attn_sparse_f32`: one workgroup now handles a group of query heads
  sharing one KV head, loading/dequantizing each KV row once and reusing `sm_acc` per head.
  Grid changed from `(n_heads, n_tokens)` to `(n_kv, n_tokens, groups_per_kv)`.
- `idx_score_f32` now loads each pooled key value once and accumulates all indexer heads in the
  same `d` order.
- No changes to dense `qwen4_attn_f32` / `qwen4_attn_split` (left as-is; sparse path was the
  measured hot spot).
- New tests: `hip_qwen4_attn_sparse_gqa_posbuf_bitwise`, `hip_idx_score_matches_cpu_bitwise`
  (ocak-hip suite now 49 passed / 5 ignored).
- Correctness: parity `PARITY OK`; MTP check `HIP MTP CHECK OK` (34/60) and all KV variants;
  long-context goldens unchanged (`327.531336`, `330.790979`, `110.995192`, `129.539296`);
  KV grow/shrink `cmp` OK.
- Audit 16/64 unchanged: 9,747 launches, 186 syncs, 7.9 MiB D2H / 162 calls.
- Profile (745-token prefill): total 722.4 ms; `qwen4_attn_f32` 36.0 ms / 20 calls.
- Benches: default 512/128 three runs prefill 995.3 / 993.5 / 992.4 tok/s, decode final 82.0 / 82.1 / 82.2;
  6.2k 800.7 prefill / 49.5 decode; 11.7k 756.8 / 47.7.

## Phase 5C results (lossless sparse block Split-K)

- New kernel `qwen4_attn_sparse_split_f32` (`crates/ocak-hip/src/moe_ops.rs`) adds block-level
  Split-K to sparse indexed attention for decode/verify-sized launches (`n_tokens <= 4`).
  The original `qwen4_attn_sparse_f32` splits a token's selected positions over the 8 warps of
  one workgroup and merges those warp states in order 0..7. The split kernel turns those 8
  original warp slices into 8 workgroups (`blockIdx.z & 7`), with the 8 warps of a workgroup
  handling the 8 query heads of the GQA group and cooperatively decoding K/V rows into
  double-buffered LDS. Partial states go to the existing `attn_split` scratch layout
  (`[n_tokens][n_heads][8][head_dim+2]`) and merge through the shared
  `HipHybridOps::qwen4_attn_merge` kernel in the same order, so results are **bitwise identical**
  to the single-block kernel (lossless policy), while decode gets 16 workgroups per layer instead
  of 2 on the 40-CU GPU. Prefill batches (`n_tokens > 4`) keep `qwen4_attn_sparse_f32`.
  The split uses the same `OCAK_QWEN4_ATTN_SPLIT` on/off switch as dense attention (`0` disables;
  sparse block split is fixed at 8, matching the original warp slicing).
- Wrappers/helpers: `HipMoeOps::qwen4_attn_sparse_split` (`QWEN4_SPARSE_SPLITS = 8`),
  `HipHybridOps::qwen4_attn_merge`, and `Qwen4HipExec::qwen4_attn_sparse_dev` (shared by batched
  attention and single-token `full_attn_dev_parts`, including MTP).
- Tests: `hip_qwen4_attn_sparse_split_bitwise` covers f32 and Q8 KV, `n_tokens = 1..4`,
  `pos0` vs `pos_buf`, single-token vs batched bitwise, and split vs single-block bitwise.
  `hip_qwen4_attn_sparse_gqa_posbuf_bitwise` also checks split bitwise equality for small
  `head_dim = 32` (ocak-hip suite 52 passed / 6 ignored).
- Correctness gates all green: parity `PARITY OK`; MTP check variants `maxdiff 0.0000`,
  `HIP MTP CHECK OK` (34/60, fallback 43/60); KV grow/shrink 600 `cmp` OK; goldens unchanged
  (`4100`: `327.531336`; `4100 AB_DECODE=1`: `330.790979`; `5200` growth:
  `110.995192`, ref cmp OK; `5200 KV_GROW=0`: `129.539296`).
- Measured on the RX 6700 XT:
  - default 512/128: median **992.2 prefill / 79.2 decode**, MTP 74/74 (runs 724.6/71.4 cold,
    994.0/79.2, 992.2/79.4);
  - 6.2k prompt: **799.5 prefill / 59.2 decode** vs `OCAK_QWEN4_ATTN_SPLIT=0`
    **800.0 / 49.7** (decode +19%); after the `idx_score` float4 follow-up: warm runs
    **822.2 / 61.9** and **821.8 / 61.3**;
  - 11.7k prompt: **751.8 / 56.8** vs `ATTN_SPLIT=0` **756.9 / 46.4** (decode +22%);
    after the `idx_score` follow-up: warm run **800.6 / 60.2**;
  - audit at 2060 prompt / 32 decode (sparse active): 16,063 launches vs 16,042 (+21 merge
    launches), stream syncs 80 unchanged, H2D/D2H identical, decode 65.7 vs 54.0 tok/s;
  - 6.2k profile: `qwen4_attn_sparse_split_f32` 36.0 ms / 150 calls on the decode path.
- Follow-up (next-step item 2): `idx_score_f32` now uses `float4` loads for pooled keys and
  indexer queries (`dim % 4 == 0`) with four `__fmaf_rn` updates per head in the same `d` order;
  the scalar path remains selectable via `HipMoeOps::idx_score_scalar` as the bitwise reference.
  `hip_idx_score_matches_cpu_bitwise` compares vec4 vs scalar outputs bit for bit.
  In the 6.2k profile `idx_score_f32` drops **325.6 ms -> 89.8 ms** (240 calls, 3.6x faster) and
  total profile time drops 8570.4 -> 8331.1 ms; end-to-end warm 6.2k prefill rises ~799 -> ~822
  tok/s and decode ~59 -> ~62 tok/s. `idx_topk_f32` does not appear in the top-30 kernel profile
  and was left unchanged. `Q4_SPARSE_GQA_G` stays 8 (both prefill and split kernels rely on the
  8-query-head GQA group/8-warp layout).

## Quick lossless wins (after Phase 5D)

- **Parallel `idx_score_f32` for decode/verify**: for `n_tokens <= 4` the launcher splits pooled
  blocks across `grid.y` in 32-thread workgroups (capped at 256 groups) so decode no longer runs
  one workgroup for all ~1.5k pooled blocks; prefill keeps the 256-thread single-group launch.
  Each score is still computed by one thread in the original d-order. Tests cover multi-group
  launches (`80` blocks, positions `300+`) and bitwise vec4-vs-scalar equality.
- **Batched PLE prefill path**: new `ple_norm_batch_f32` (one workgroup per `(stream, token)`,
  dynamic shared intermediate norms) and `ple_conv_batch_f32` (channel-per-thread recurrence over
  the whole chunk) replace 2 per-token launches in `ple_batch_dev` for chunks `>= 64` tokens.
  Added `ple_g_batch`/`ple_nrm_batch` scratch (`2 x 16 MiB`); placement remains 26/40 VRAM
  (`6928 MiB of 7000 MiB`). Bitwise test `hip_ple_batch_matches_per_token` covers `n=2048,
  streams=4, batch=7`, `kern=4, dil=2` against the per-token norm+conv path.
- **Host PLE embedding batching/overlap**: `ple_embeddings_batch` gathers all n-gram rows for a
  chunk and dequantizes them in one rayon pass (replaces serial per-token `ple_embedding` calls in
  `run_batch_dev` and host batch/verify paths); decode `step_emb_dev` computes the PLE embedding
  before draining the stream so CPU table lookups can overlap prior GPU work.
- **Batched verify output head**: `verify_batch_enqueue` runs the head mixer into contiguous hidden
  rows of `y_batch` and calls one `qmv(..., batch=n)` for the Q6_K output head instead of n separate
  398 MiB weight reads; `hip_qmv_q6_k_batch_matches_single_bitwise` verifies batch 2..4 against
  per-row `qmv` bit for bit.
- Measured warm:
  - default 512/128: **1026.0 / 84.1**, **1026.1 / 83.5** (median **1026.0 / 83.8**, MTP 74/74)
    vs **992.2 / 79.2** before;
  - 6.2k: **843.2 / 65.3** vs **822 / 61.6**;
  - 11.7k: **819.4 / 63.0** vs **800.6 / 60.2**;
  - audit 16/64: 9,746 launches, 186 syncs, H2D/D2H unchanged.
- Gates: fmt/clippy/no-default check clean; engine qwen4 9 passed/9 ignored; ocak-hip 54 passed/
  6 ignored; parity OK; MTP check variants OK (34/60, fallback 43/60); all four long-context
  goldens unchanged (`327.531336`, `330.790979`, `110.995192`, `129.539296`).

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


## IQ4_XS and Q5_K expert kernels

`Qwen4-35B-A3B-UD-IQ4_XS` stores gate/up routed experts as IQ4_XS (40 layers), down experts as
Q4_K, and the MTP block's experts as Q5_K. The expert module had no IQ4_XS or Q5_K `q8` kernels,
so those weights fell back to the scalar `qmv_id_any` / `qmm_grouped_any` path (~300 tok/s prefill,
30 tok/s decode on the RX 6700 XT).

- Added `qmmg_iq4_xs` (grouped prefill), `qmvid_q8_iq4_xs` (generic indexed Q8 decode),
  `qmvid_q8_iq4_xs_b32` (32-weight block decode with row-packed 16-lane rows at `k <= 512`), and
  float fallback `qmv_id_iq4_xs` in `crates/ocak-hip/src/moe_ops.rs`. The IQ4_NL codebook is
  unpacked in registers with two `v_perm_b32` lookups and a per-byte bit-3 blend instead of table
  loads.
- Added `qmmg_q5_k`, `qmvid_q8_q5_k`, and `qmvid_q8_q5_k_b32` for the MTP experts.
- Wired `IQ4XS` and `Q5K` into `ex_q8_type` and the `qmm_grouped_q8` / `qmv_id_q8_batch` dispatch.
- Tests extended in `crates/ocak-hip/src/lib.rs`: `hip_moe_ops_match_cpu` covers IQ4_XS and Q5_K,
  `hip_qmmg_skips_dead_columns_bitwise` covers IQ4_XS and Q5_K, and
  `hip_qmvid_row_packed_matches_legacy_bitwise` covers IQ4_XS row-packed vs legacy geometry
  bitwise. The decode microbenchmark covers IQ4_XS and Q5_K (IQ4_XS `k=2048,m=512`: 9.3 us/call;
  `k=512,m=2048`: 11.8 us/call).
- Measured on `UD-IQ4_XS` (RX 6700 XT, 14/40 VRAM + 26 GTT, 1479 MiB cache, MTP 74/74; live free
  VRAM can instead yield 13/27 with 1536 MiB):
  - `qwen4_hip_parity`: `PARITY OK (text match)` against Vulkan.
  - default 512/128 warm (3 runs): prefill 610.2 / 631.5 / 562.6, decode 66.7 / 71.4 / 62.9
    (median **610.2 / 66.7**; Vulkan same run 1036.7 / 107.1). Before the cache/staging/Q5_K
    follow-up this was ~592-620 / 51-52.
  - isolated 745-token prefill profile: total ~785 ms; `qmmg_iq4_xs` 121.2 ms / 160 calls,
    `qmmg_q4_k` 98.7 ms / 80 calls, `qmm_q8_0` 90.3 ms / 604 calls.
  - 16/64 eager decode profile: total ~2384 ms; `moe_cache_fill` 397 ms, `qmv1_q8_0` 300 ms,
    `qmv1_q6_k` 214 ms, `qmv1_q5_k` 143 ms, `qmvid_q8_iq4_xs_b32` 124 ms / 5040 calls,
    `qmvid_q8_q4_k_b32` 92 ms / 2520 calls.

### Gap follow-up (staging, cache, Q5_K)

- **Staging and the expert format**: the notes below were measured with IQ4_XS. Measured again when this was merged
  (another RX 6700 XT, 2-3 runs), IQ3_XXS reads prompts faster with staging: 820 tokens 532 -> 881 tok/s, 2513 tokens
  519 -> 793, 4579 tokens 524 -> 600. So staging stays on by default there.
- **Staging was opt-in for IQ4_XS until 2026-12-31**: direct GTT reads beat the double-buffered copy
  pipeline on the then-current grouped Q8 kernels (UD-IQ4_XS 745-token prefill: direct 590.8 vs
  staged 464.9 tok/s; 2111-token: 517.5 vs 459.5). Staged vs direct is bitwise-identical
  (`qwen4_hip_stage_ab` n=64 on IQ4: `STAGE_AB_MATCH`). **Superseded 2026-12-31**: with the 1024-row
  default chunk and the tiled/X2 kernels, staging is on by default for IQ4_XS too (see the
  grouped-kernel section near the end; `OCAK_QWEN4_NO_STAGE=1` restores direct reads).
- **Model-aware expert cache default**: target ~35 slots per GTT layer (the IQ3 sweep saturated
  there), capped at 1536 MiB; GTT layer count is solved by a short fixed-point iteration. UD-IQ4_XS:
  1479 MiB, 35 slots in 26 GTT layers, 14 VRAM layers; IQ3: 672 MiB, 34 slots in 15 GTT layers,
  25 VRAM layers. Cache fill bandwidth is ~25 GiB/s (PCIe-limited); larger cache cuts missed bytes.
- **Q5_K `k=512` path**: aligned `w32` qh loads and 16-lane row-packed decode. Microbench
  `k=512,m=2048`: 62.2 -> 10.9 us/call; `k=2048,m=512`: 10.4 -> 8.4 us/call.


## rocBLAS solution-index tuning

- `RocBlasGemm::gemm_f16_solution` passes `algo = rocblas_gemm_algo_solution_index` and a tuned
  solution index. `blas::tuned_f16_solution(m, k, bucket)` holds 39 rows for gfx1030 / rocBLAS
  5.8.0 at prompt buckets 64..512, generated with a copy of PolyStrata's `tune_rocblas` using
  Ocak's exact `ldc = m` layout (the original tuner used padded `ldc = 2*ldy`; some solutions are
  rejected with the unpadded layout). The path is guarded by `gfx_arch == "gfx1030"` and the
  rocBLAS version string; if a solution call fails, it falls back to the default rocBLAS kernel.
- Tuned FP16 GEMMs are much faster than rocBLAS's default picks: e.g. m=8192,k=256,T=512
  0.898 -> 0.118 ms (7.6x), m=256,k=2048,T=512 0.178 -> 0.063 ms (2.8x), m=128,k=2048,T=512
  0.172 -> 0.034 ms (5.0x), m=8192,k=2048,T=512 0.973 -> 0.840 ms.
- `FP16_WINS` now covers 152 entries: all measured F32/BF16/F16 shapes in prompt buckets 64..512
  (104 of 108 cases beat both default-FP32 BLAS and exact qmm after tuning) plus the actual IQ4
  PLE/indexer/router shapes. `FP32_WINS` is unchanged as the fallback.
- Microbenchmark `hip_qwen4_prefill_blas_bench` applies the tuned solution when available and
  checks the output against exact qmm (`hip_blas_f16_dense_matches_qmm` also checks the solution
  path). Remains opt-in (`OCAK_HIP_PREFILL_BLAS=1`) because it is non-bitwise; only F32/BF16/F16
  dense weights use it, so end-to-end prefill gain is bounded by those layers (~5% of IQ4 kernels).
  Quantized dense/expert weights still use the exact HIP kernels; decode is unchanged.


## Decode expert-cache overlap and MTP expert cache

- **Split cache fill**: `HipExpertCache::resolve_at` / `fill_tensors` separate LRU slot resolution
  from the weight copies, so gate/up and down fills can be issued independently. A persistent
  `cache_stream` plus fork/gateup/down events (and per-token events for verify batches) let the main
  stream run the shared-expert branch while gate/up copies, then gate/up matvecs while the down copy
  finishes. Separate `sh_x`/`sh_xq`/`sh_xsc` scratch keep the shared branch from overwriting the
  routed-expert input; `mv_from_dev_q8` takes explicit activation buffers for the non-fused shared
  down path (`OCAK_QWEN4_CACHE_OVERLAP=0` disables overlap for A/B checks).
- **Short-batch verify overlap**: for `batch < 8` on a cached GTT layer, `ffn_batch_dev` resolves all
  tokens first when `slots >= batch * n_used` (later tokens only evict older slots, so earlier token
  slots remain valid), queues every token's gate/up + down copies on the cache stream under
  per-token events, and overlaps the shared branch and earlier tokens' matvecs. When the pool is
  smaller, it falls back to per-token overlap (whose down fill hides behind that token's gate/up
  matvecs). The single-token decode and MTP draft graphs use the same split-fill helper.
- **MTP expert cache**: the MTP block's routed experts get their own VRAM LRU cache (default 48
  slots, `OCAK_QWEN4_MTP_CACHE=N`, enabled for `>= 8` slots and `>= n_used`, matching Vulkan).
  `mtp_cache_reserve` estimates the cache bytes from the MTP expert tensor slices and subtracts them
  from the adaptive expert-cache/VRAM budget before placement, so planned VRAM still equals
  `free - reserve` (reserve floors unchanged). IQ3: 48 slots / 81.0 MiB; IQ4: 48 slots / 99.0 MiB.
- **Lossless**: the same cache/resolve/fill and matvec kernels run, only stream scheduling changes.
  `qwen4_long_ab` decode dumps are byte-identical with overlap on/off on both IQ3 and IQ4;
  `qwen4_hip_mtp_check` verify rows and rollback are `maxdiff 0.0000` (40/60 IQ3, 52/60 IQ4),
  including the small-cache fallback (`OCAK_QWEN4_EXPERT_CACHE_MB=300`) and no-cache path (`=60`).
- **Measured on RX 6700 XT**:
  - MTP draft latency microbench (80 decode steps): IQ3 **2.09 -> 1.70 ms**; IQ4 **2.24 -> 1.77 ms**
    with the MTP expert cache.
  - 512/128 warm decode medians (3 runs each; old = `MTP_CACHE=0 OVERLAP=0`, new = defaults):
    IQ3 **82.1 -> 90.5 tok/s** (+10.2%); IQ4 **70.0 -> 73.8 tok/s** (+5.4%). Prefill is unchanged
    within host/page-cache noise (IQ3 ~733 vs ~723; IQ4 ~556 vs ~590).
  - With `OCAK_QWEN4_VERIFY_BATCH=0` (sequential verify), overlap alone lifts IQ3 52.7 -> 60.9
    tok/s (+15.5%) and IQ4 40.9 -> 48.2 tok/s (+17.8%).
- **Gates**: fmt / CI clippy / no-default check clean; `ocak-engine` qwen4 12 passed/9 ignored;
  `ocak-hip` 54 passed/6 ignored; parity OK on IQ3 and IQ4; IQ4 `qwen4_hip_stage_ab` n=64
  `STAGE_AB_MATCH`; MTP check variants OK (default / `OVERLAP=0` / `VERIFY_BATCH=0` / `MTP_CACHE=0`).


## Dense decode qmv tuning (2026-12-30, `qwen4-hip` `a8d3d1c`)

- **Q8_0 block decoder**: replaced the per-block alignment branch (`34`-byte blocks alternate
  `0/2 mod 4`, so every warp diverged) with a branchless `__funnelshift_r` over the two aligned
  words. Bit-identical (cross-checked against the old decoder in the Q8 subwarp bitwise test).
- **Exact float matvecs**: `DEFINE_QMV_FLOAT_EXACT` now loads 16 independent values per lane
  before the 8-way tail, preserving the original per-lane FMA order exactly. Added
  `hip_qmv_float_batch1_matches_reference_bitwise` for F32/F16/BF16 across dense Qwen4 shapes.
- **Reductions and loop ILP**: `qmv1_*` (NOMIN/MIN) and `qmv1_q6_k` use the existing DPP
  `wave32_sum_f32_shfl_order` (same 16..1 tree); `qmv1_q6_k` unrolls 4 block iterations.
- **Q6_K small-K subwarp**: added `qmv1_q6_k_sw8/sw16` (K=256/512, 8/16-lane row packing) in
  `ocak-hip/src/moe_ops.rs`; `mv_from_dev_q8` selects it alongside the Q8_0 subwarp kernels
  (`OCAK_QWEN4_QMV_SW=0` still disables both). Verified bitwise against generic `qmv1_q6_k` in
  `hip_qmv1_q6_k_subwarp_matches_generic`.
- **Microbench** (`hip_dense_qmv_bench`, ignored; rotates a >L3 weight pool, median of 3):
  - Q6_K `k=256,m=8192`: 11.3 -> **8.3 us/call** with `sw8`.
  - BF16 `k=2048,m=512`: 17.5 -> **14.2 us**; `k=2048,m=8192`: 131.6 -> **110.9 us**;
    `k=8192,m=256`: 26.2 -> **24.3 us**; `k=2048,m=64`: 6.6 -> **5.5 us**.
  - Q8_0 `k=8192,m=260`: 11.0 -> **9.9 us**; `k=2048,m=512`: 6.8 -> **6.4 us**.
  - Output head Q6_K `k=2048,m=248320` remains ~1122 us / **372 GB/s** (near card peak);
    large IQ4_XS/Q5_K/Q4_K shapes are ~230-308 GB/s and were not visibly improved.
- **Kernel profile** (16/64 eager, `OCAK_HIP_PROFILE=1 OCAK_HIP_PROFILE_KERNELS=1`):
  IQ4 total **2164.5 -> 2147.4 ms** (`qmv1_q6_k` 212.7 ms / 5135 calls -> 108.0 ms / 95 calls
  for the head plus 89.8 ms / 5040 `qmv1_q6_k_sw8`; `qmv1_q8_0` 299.6 -> 294.3 ms). IQ3 total
  **2015.3 -> 2002.2 ms** (`qmv1_bf16` 91.2 -> 82.7 ms; `qmv1_q8_0` 102.6 -> 98.1 ms).
- **End-to-end 512/128** (6 runs each): IQ3 prefill 845.6-966.5 (median 923.5), decode
  78.9-91.9 (median 87.6); IQ4 prefill 609.1-611.5 excluding one cold outlier (median 610.3),
  decode 63.3-72.1 (median 66.6). These are within run-to-run noise (prior step medians
  976/89.6 and 613.3/66.4); the profile shows the ~1% total kernel saving, bench variance is
  larger than that.
- **Gates**: fmt / clippy / no-default clean; engine qwen4 12 passed / 10 ignored; `ocak-hip`
  56 passed / 7 ignored (2 new tests); IQ3+IQ4 parity `PARITY OK`; IQ3 `qwen4_hip_mtp_check`
  rows/rollback `maxdiff 0.0000`, 40/60, `HIP MTP CHECK OK`.


## Tiled sparse prefill attention (2026-12-30, `qwen4-hip` `1d8f3c6`)

- **Sparse block-split attention for prefill**: `qwen4_attn_sparse_split_f32` gained a `token_off`
  parameter (`tg = blockIdx.y + token_off`) and all call sites pass it; `qwen4_attn_sparse_dev`
  now uses the 8-split kernel for every sparse prefill, tiling tokens in blocks of
  `SPARSE_ATTN_SPLIT_TILE = 64` (bounded by the scratch capacity; `attn_split` grows from 64 to
  512 slots × `n_head * (hd + 2)` floats, +7.4 MiB) and merging each tile into its `attn_o`
  sub-buffer with the same `qwen4_attn_merge` 0..7 order. Each token keeps the exact single-block
  online-softmax arithmetic and per-split reduction order, so results are bit-identical to the
  single-block kernel.
- **Tests/microbench** (`ocak-hip/src/lib.rs`): `hip_qwen4_sparse_attn_tiled_split_bitwise`
  compares single vs split8+tile4 over 11 tokens (with `pos_buf`, Q8 KV) bit for bit;
  `hip_qwen4_sparse_attn_bench` measures single vs split8: nt=1 617→152 us (extra split work at
  1 token, but decode uses the same split as before), nt=16 652→437 us, nt=64 2590→1466 us
  (1.8x), nt=128 4644→2775 us, nt=512 17292→10641 us (1.6x).
- **End-to-end long context** (IQ3, `qwen4_long_ab`, `n=5200`, `max_ctx=6000`): prefill logits
  `first64sum=99.833727` (unchanged from baseline); split vs `OCAK_QWEN4_ATTN_SPLIT=0` dumps
  byte-identical (`cmp` OK), prefill 9.49 s → **8.68 s** (-8.6%); `AB_DECODE=1` dump also
  byte-identical to the pre-step-5 baseline (`first64sum=105.211251`). Placement counts unchanged
  (24/40 VRAM layers, 34 expert-cache slots, 48 MTP slots); `BATCH_MAX` and reserve floors untouched.
- **DeltaNet / norm kernels investigated**: a 512-thread `DN_RPW=64` DeltaNet chunk variant was
  measured slower (2318.8 → 2658.7 us in the temporary bench) and not bit-identical, so it was
  reverted; existing fused norm/Q8 kernels (`rms_norm_strided_q8`, `hc_combine_norm_q8`,
  `hc_reduce_q8`) were left unchanged because vectorizing them alters the per-lane reduction order.
- **Gates**: fmt / CI clippy / no-default check clean; `ocak-hip` 57 passed / 8 ignored (2 new
  tests: tiled bitwise + bench); engine qwen4 12 passed / 10 ignored; IQ3+IQ4 parity `PARITY OK`;
  IQ3+IQ4 `qwen4_hip_mtp_check` `HIP MTP CHECK OK` with rows/rollback `maxdiff 0.0000` (40/60).
  512/128 bench remains within noise (IQ4 603.3/63.3, 640.3/71.3, 609.5/68.7; IQ3 782-966 /
  66-89).


## Dense prefill GQA attention (2026-12-30, `qwen4-hip` `94a89ad`)

- **Non-bitwise exception approved by user** ("relax bitwise, try non-bitwise defaults"): default
  arithmetic-equivalent kernels may differ in rounding/reduction order; keep parity, tolerance tests
  and an env opt-out for exact old paths.
- **New `qwen4_attn_gqa_f32`** in `crates/ocak-hip/src/hybrid_ops.rs`: dense causal prefill
  attention grouped as `(n_kv, n_tokens, 8-head group)` workgroups with 8 warps = 8 query heads
  sharing one K/V row decode per position in LDS (f32 or Q8 KV). Used for `n_splits == 1 &&
  n_tokens > 4` in `qwen4_attn_impl`; decode/verify split path unchanged. Disable with
  `OCAK_QWEN4_DENSE_GQA=0` to restore the old 8-warp position-split kernel.
- **Correctness/accuracy**: `hip_qwen4_attn_prefill_gqa_matches_reference` checks f32 GQA prefill
  against the CPU reference (maxdiff ~1.9e-7 on 64×512), pos_buf vs pos0 bitwise, and Q8 KV vs
  f32 within 2e-2. Gates: `PARITY OK` IQ3+IQ4, `qwen4_hip_mtp_check` `maxdiff 0.0000` and
  `HIP MTP CHECK OK` (draft acceptance shifted 40/60 → 36/60 from prefill rounding sensitivity;
  end-to-end 512/128 MTP remains 74/74).
- **Measured**: kernel profile `qwen4_long_ab` n=5200 max_ctx=6000 IQ3: dense attention
  604.3 ms / 40 calls → **257.1 ms** (2.35x), total kernel profile 5884.9 → 5550.7 ms (-5.7%);
  wall-clock noisy (~7.0-7.7 s both). `hip_qwen4_attn_bench` prefill shapes: npos=4096 ntok=64
  2898 us (GQA) vs 6445 us (old split path); npos=512 ntok=512 1289 us (GQA) vs 3709 us (old
  split4). 512/128 bench remains noise-bound (IQ3 841/79, 847/82; IQ4 628/58, 636/76, MTP 74/74).
- **Tried and reverted**: sparse split tile T=4/8 online softmax and per-position QI8/sdot4 query
  quantization were both slower than the existing sparse split kernel (10.6 → 11.9/12.5 ms at
  nt=512) and were dropped.


## DeltaNet chunk fast exp / state update (2026-12-30, `qwen4-hip` `7239c04`)

- `deltanet_chunk_f32` (`crates/ocak-hip/src/hybrid_ops.rs`): hoisted per-chunk exponentials
  (`sgam[t] = exp(gamma_t)`, `sew[u] = exp(gamma_last - gamma_u) * ks_u`) into shared arrays and
  switched inner-loop `expf` to `__expf`; state update now pre-scales `U` once per `(u, row)`
  into `sP0`, scales `S` once per chunk, and runs `u` outer / `r` inner so each row's `su` load is
  shared across the 16 unrolled state elements.
- Non-bitwise (fast exp + reordered state accumulation), allowed by the relaxed policy; verified by
  `hip_deltanet_chunk_matches_step` (tolerance) and model parity/MTP.
- **Microbench** `hip_deltanet_chunk_bench` (batch=512, nkh=16, nvh=32, hd=128): **2318.8 →
  1755.5 us/call (-24.3%)**, output sum unchanged (-5.138693598).
- **Long profile** IQ3 `qwen4_long_ab` n=5200 max_ctx=6000: `deltanet_chunk_f32` 838.6 → 502.8 ms
  (per-call 2329.6 → 1675.9 us), total kernel profile 5550.7 → 5364.0 ms (-3.4%); dense GQA
  attention still 257 ms. `first64sum` moved 130.847 → 147.743 (non-bitwise, parity text OK).
- **Tried/reverted**: replacing the triangular inversion with `(I-L)(I+L^2)(I+L^4)(I+L^8)`
  matrix products was slower (1963 → 2031 us) and reverted to the row-by-row solve.
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 58 passed / 9 ignored; engine qwen4
  12 passed / 10 ignored; IQ3+IQ4 parity OK; MTP check OK `maxdiff 0.0000` (acceptance 36/60).


## Latest status (2026-12-31, `qwen4-hip`)

- **PR #147 merged** as `5a8ea5d` on `fork/master`; local `qwen4-hip` synced to `5a8ea5d`
  (includes upstream merges `d163a29`, `48c5917`, `daf2507`, `3660364`). Local `master` still
  equals `origin/master` (`7be3e93`). PR commits: `a8d3d1c` dense decode qmv, `1d8f3c6` tiled
  sparse prefill attention, `94a89ad` grouped GQA dense prefill attention, `7239c04` DeltaNet
  chunk speedups. All status numbers below were measured during PR #147 development.
- **Post-merge checks at `5a8ea5d` (2026-12-31)**: CI clippy / `check -p ocak-hip
  --no-default-features` clean; `ocak-hip` 58 passed/9 ignored; `ocak-engine qwen4` 14 passed/
  10 ignored (2 more than pre-merge); IQ3+IQ4 parity `PARITY OK (text match)`; IQ3+IQ4 MTP check
  `HIP MTP CHECK OK` (`maxdiff 0.0000`, draft acceptance 36/60); 512/128 bench (one warm run each)
  IQ3 891.8 prefill / 87.6 decode tok/s, IQ4 600.8 / 63.1, both MTP 74/74 — within prior noise.
- **Decode tiny-kernel fusion (2026-12-31, commit `9ba01ec`)**: fused adjacent decode chains:
  routed `swiglu_f32`+`quant_q8` replaced by the bit-identical `swiglu_q8` (all routed launch paths);
  FFN epilogue `hc_scaled_add_combine` + next layer `rms_norm_strided_q8` fused into
  `hc_ffn_combine_norm_q8` (also `hc_mix_dev_after_norm` tail shared with `hc_mix_dev` /
  `hc_mix_dev_after_combine`); single-token `moe_topk_softmax` + shared `swiglu_q8` fused into
  `moe_topk_swiglu_q8`. Also removed a duplicate `hc_combine_dev` on the non-graph step path (it was
  immediately followed by `hc_mix_dev_after_combine`, which combines the same `y_dev`). Kernel profile
  (16/64 eager): IQ3 1997.0 → 1887.9 ms (-109.1 ms, -5.5%); IQ4 2143.3 → 2045.6 ms (-97.7 ms,
  -4.6%). Gates: fmt/CI clippy clean; `ocak-hip` 58 passed/9 ignored; `ocak-engine qwen4` 14 passed/
  10 ignored; IQ3+IQ4 parity `PARITY OK`; IQ3+IQ4 MTP `HIP MTP CHECK OK` (36/60); 512/128 bench
  noisy on this session (IQ3 ~801-1051 prefill / 76-92 decode, IQ4 494-670 / 56-76; MTP 74/74),
  use kernel profiles for the comparison. `swiglu_q8`, `hc_ffn_combine_norm_q8` and `moe_topk_swiglu_q8`
  are pinned bit-identical to their unfused sequences by `hip_qwen4_hc_ffn_combine_norm_matches_unfused`
  and `hip_qwen4_moe_topk_swiglu_q8_matches_unfused`; `OCAK_QWEN4_DECODE_FUSE=0` restores the exact
  unfused launches (`hc_scaled_add_combine` + `rms_norm_strided_q8`, `moe_topk_softmax` + separate SwiGLU).
  Note the kernel profile is the eager path (per-kernel profiling disables graph capture). Graphed-path
  check (IQ4, `OCAK_HIP_PROFILE=1`, 512/32, `hipGraph` replay time): fuse-on 13.97 ms/call vs
  fuse-off 14.13 / 14.84 ms/call across interleaved runs — no regression, but process-to-process
  spread (14.0-15.9 ms) swamps the expected ~5% delta, so the graphed win is not resolved by wall
  clock; one run was lost to a host-side outlier (40 s graph time). MTP unchanged (74/74).
  Remaining tiny kernels: `hc_reduce_q8` 79 ms, `hc_lo_q8`
  66 ms, `qwen4_ffn_prep` 69 ms, `qwen4_sh_down_dotsig` 52 ms, `hc_combine_norm_q8` 49 ms,
  `add_scaled_id` 37 ms (IQ3 profile).
- **Prefill chunk size `OCAK_QWEN4_BATCH_MAX` (2026-12-31, approval packet in
  `~/.opencode/plan/qwen4-hip-batchmax-approval-packet.md`, uncommitted)**: `BATCH_MAX` is now a
  per-executor `batch_max` (env `OCAK_QWEN4_BATCH_MAX=N`, 64..=2048; default is now **1024**, changed
  from 512 on 2026-12-31 after the tiled/X2/HD128 kernels landed: IQ3 512/128 prefill 1158→1375 tok/s
  (+18.7%) with decode unchanged 97.6→97.4, IQ4 13/40 VRAM kept in the tested state; 4096-token
  logits bitwise identical between 512 and 1024 on both models; invalid values warn and keep the
  default). No reserve-floor, placement-algorithm or staging-policy change; batch scratch
  is still allocated before the expert budget, so placement adapts on its own and a new load line
  `ocak: qwen4exp HIP prefill batch: N rows, X MiB batch scratch` reports the size. Measured batch
  scratch: 196.4 MiB at 512, 392.9 MiB at 1024 (+196.4; `max_ctx=2048`, indexer buffers absent).
  IQ4 6.2k prompt: kernel profile total 9581.7→8763.5 ms (-8.5%), `qmmg_iq4_xs` 3258.8→2882.4 ms
  (-11.6%), `qmmg_q4_k` 1828.9→1569.8 ms (-14.2%); wall 10.2-11.6→9.0-9.2 s. Placement stays
  13/40 VRAM (budget 5791→5659 MiB). IQ3 6.2k prompt: 7.10/6.34→6.22/6.25 s (flat/noisy) but
  loses a VRAM layer (25/40→24/40, budget 6644→6465 MiB) — not worth enabling for IQ3. 512/128:
  IQ4 prefill 607/636→724/745 tok/s (745-token prompt 2 chunks→1), decode within noise
  (82.0/82.8 vs 81.8/77.4), MTP 74/74; IQ3 prefill noisy, decode unchanged. Correctness: 4096-token
  prompt final logits bitwise identical between 512 and 1024 on both IQ3 and IQ4 (maxdiff 0.0,
  0/248320 non-bitwise); parity text match both models; IQ3 MTP check 36/60. Why not more: per-call
  `qmmg` time fits fixed ~1.1 ms (weight pass) + ~3.9 µs/token (compute), so the weight pass is
  only ~36% at 512; 2048 would halve the remainder with another +196 MiB scratch and no placement
  gain. (Originally kept at 512 as opt-in; the default was later raised to 1024 — see the bullet
  above and approval packet §9.)
- **Grouped-kernel prefetch `OCAK_HIP_QMMG_X2` + IQ4 staging/chunk combo (2026-12-31, commit `87e8737`)**: 
  new `qmmg_iq4_xs_x2` / `qmmg_q4_k_x2` double the k-block prefetch depth (two 32-k blocks per
  barrier pair, same pattern as `qmmg_nvfp4_x2`); bitwise identical to the single-block kernels
  (`hip_qmmg_skips_dead_columns_bitwise` now asserts x2 vs x1 on IQ4XS/Q4K; `STAGE_AB_MATCH` and
  4096-token logits bitwise across configs). `OCAK_HIP_QMMG_X2=0` restores the old kernels.
  - **Finding: IQ4 `qmmg` is GTT-streaming bound, not compute bound.** Per call the kernel reads
    ~139 MiB (gate/up) / 144 MiB (down) of expert weights across 256 experts; the GTT share
    (27/40 layers) divided by measured per-call time is ~26-30 GB/s = PCIe 4.0 x16 ceiling. X2
    prefetch only helps when the weights are read from VRAM: with direct GTT (`BATCH_MAX=512`)
    `qmmg_iq4_xs` 3263→3216 ms (-1.5%), `qmmg_q4_k` 1885→1756 ms (-6.8%); with staging +
    `BATCH_MAX=1024` 842.5→759.2 ms (-9.9%) and 690.7→590.0 ms (-14.6%).
  - **Chunk-size curve (IQ4, 4160 tokens, profile totals, no staging)**: 128→9585 ms (14/40 VRAM,
    50 MiB scratch), 256→7755 (14/40, 100 MiB), 512→6311 (13/40, 200 MiB), 1024→5679 (13/40,
    401 MiB), 2048→5492 (12/40, 804 MiB). Per-call time grows sublinearly because skewed routing
    brings more distinct experts (and >32-token experts need a second column tile) as chunks grow.
  - **Staging + chunk for IQ4** (`OCAK_QWEN4_BATCH_MAX=1024 OCAK_QWEN4_STAGE_MIN=64`): 6.2k prompt
    wall 10.3-11.6 s (default) → 9.0-9.2 s (1024 only) → **6.5 s** (1024+staging, 962-965 tok/s),
    kernel profile total 9582→5728 ms (-40%), `qmmg_iq4_xs` 3216→759 ms, `qmmg_q4_k` 1756→590 ms;
    512/128 (745 tok) prefill 607-652→**1019 tok/s** (+56-68%), decode within noise (84 vs 84),
    MTP 74/74. Staging alone at `BATCH_MAX=512` matches the old finding (745-tok prefill ~602 vs
    652 tok/s; 6.2k 8.3-9.5 s). **Do not combine staging with 2048**: `qmm_q8_0` balloons to 5680 ms
    (looks like VRAM overcommit/migration), wall 11.4 s. IQ3 (staging already default): 1024 gives
    512/128 932→1137 tok/s (+22%), long 6.2k flat/noisy (6.22-6.25 vs 6.34-7.10 s), but placement
    drops one VRAM layer (25→24/40).
  - **Verdict**: best IQ4 opt-in combo is 1024+staging; defaults left unchanged (512, IQ4 staging off)
    pending approval, since flipping `BATCH_MAX` default or IQ4 staging default is a tuning/placement
    decision.
  - **Update 2026-12-31: `BATCH_MAX` default is now 1024 and IQ4_XS staging is on by default**
    (both approved). With chunk 1024 + staging: IQ4 6.2k prefill 671→1099-1100 tok/s (wall ~9.5-10.3→
    5.7 s), 512/128 prefill ~650→981-1122 tok/s (~Vulkan parity); measured graphed decode cost
    ~7% (last-32 84.4→78.3 tok/s). Staging allocation/placement logic is unchanged (arena 2×416 MiB
    aliases the existing 1437 MiB IQ4 cache budget, 13/40 VRAM layers kept); bitwise-identical
    (`STAGE_AB_MATCH`, 4096-token logits identical). `OCAK_QWEN4_NO_STAGE=1` disables staging,
    `OCAK_QWEN4_BATCH_MAX=512` restores the old chunk size.
  - **IQ3 extended to X2 (2026-12-31)**: `qmmg_iq3_s_x2`, `qmmg_iq3_xxs_x2`, `qmmg_iq2_xxs_x2`,
    `qmmg_iq2_s_x2` added (same `OCAK_HIP_QMMG_X2` switch, bitwise test covers all six types). IQ3
    6.2k at `BATCH_MAX=1024`: `qmmg_iq3_s` 931.5→849.0 ms (-8.9%), `qmmg_iq2_s` 275.8→269.9,
    `qmmg_iq2_xxs` 128.6→125.0, `qmmg_iq3_xxs` 126.0→121.4; kernel total 5742→5692 ms (-0.9%),
    wall 6.27→5.83 s (1000→1075 tok/s); 512/128 prefill 1094→1107 tok/s. 4096-token logits
    bitwise unchanged.
- **Dense float prefill tiled kernels (2026-12-31)**:  the legacy `qmm_f32`/`qmm_f16`/
  `qmm_bf16` were 32×32-tile 16×16-thread scalar kernels and ran 4.2× (BF16) / 2.7× (f32) slower
  than Vulkan's `qmmt_bf16`/`qmmt_f32` (IQ3 6.2k: HIP 461 / 169 ms vs VK 109 / 62 ms). Added
  `qmm_f32_tiled` / `qmm_bf16_tiled` / `qmm_f16_tiled`: BM=64 rows × BN=128 tokens × BK=32, 256
  threads, TM=4 × TN=8 per-thread register block, vectorized weight/activation loads, padded LDS
  tiles; each product is an explicit `__fmaf_rn` in k-ascending order, so bitwise identical to the
  legacy kernels (also chosen only when `k % 32 == 0`; `OCAK_HIP_QMM_FLOAT_TILED=0` restores the
  old kernel). Test `hip_qmm_float_tiled_matches_legacy` asserts bitwise equality on F32/BF16/F16
  for odd shapes; IQ3 4096-token logits bitwise unchanged. IQ3 6.2k prompt: `qmm_bf16`
  461.3→207.7 ms (-55%), `qmm_f32` 168.6→105.3 ms (-38%), kernel profile total 6535→6157 ms
  (-5.8%), wall 6.67→6.29 s (940→996 tok/s); 512/128 prefill 1058→1103 tok/s. Still ~1.9×/1.7×
  behind Vulkan because its QMM shader uses FP16 shared tiles and packed FP16 FMA (non-bitwise).
- **IQ3 vs Vulkan profile (2026-12-31)**: Vulkan runs the prompt in ~3 chunks (~2048-2100 tokens)
  where HIP chunks 512 (13 chunks), so HIP re-reads GTT expert weights ~4× more
  (`qmmg_iq3_s` 1037 vs 521 ms; `qmm_q8_0` call count 3640 vs 835). HIP `BATCH_MAX=2048` on IQ3 6.2k
  gives 1023 tok/s (6018 ms kernel) vs 1007 at 1024 (6104 ms) and 948 at 512 (6476 ms), but drops
  a second VRAM layer (23/40 vs 24/40 at 1024) for only +1.6% — 1024 is the sweet spot. Other gaps:
  sparse attention 919 vs 461 ms, DeltaNet 602 vs 195 ms, decode qmv kernels 2-3× slower across
  formats and MTP verify `qmmg_iq3_s` 1064 vs 281 µs/call. Decode profile totals: HIP eager 1904 ms
  vs VK serialized 608 ms for 16/64 (wall 85-98 vs 120-160 tok/s).
- **DeltaNet prefill default switched to the batched step kernel (2026-12-31)**: 
  `gdn_batch_dev` used the WY chunkwise kernel (`deltanet_chunk_f32`, 16-token chunks) for any
  batch >= 256, but on real long prompts the batched step kernel (`deltanet_step_f32`, TC=16 staged,
  zero barriers in the token loop) is ~2× faster. IQ3 6.2k at `BATCH_MAX=1024`: `deltanet_chunk`
  599.9 ms vs `deltanet_step` 291.1 ms (-51%), kernel total 5643→5353 ms (-5.1%), wall
  5.86→5.49 s (1069→1140 tok/s). IQ4 6.2k at default 512: 602.8→290.4 ms, kernel total
  9270→8809 ms, wall 9.99→9.50 s (627→660 tok/s). 512/128 IQ3 prefill 1094→1136 tok/s, MTP 74/74.
  Default is now the step kernel; `OCAK_QWEN4_GDN_CHUNK=1` opts back into chunkwise (env semantics
  changed: it previously defaulted on). Non-bitwise vs the old default, but the existing tolerance
  test `hip_deltanet_chunk_matches_step` passes (<1e-2 rel), parity `PARITY OK` for IQ3+IQ4, MTP
  check 36/60 unchanged; 4096-token logits: argmax unchanged, top-20 overlap 18/20, and HIP step is
  closer to Vulkan than HIP chunk was (rel maxdiff 0.049 vs 0.072).
- **DeltaNet step HD128 specialization (2026-12-31)**: new `deltanet_step_hd128_f32` (same arithmetic
  and launch geometry as `deltanet_step_f32`, head_dim fixed at 128 so the per-element `i < head_dim`
  bounds checks are gone, matching Vulkan's `-DHD128` build) is selected for `head_dim == 128` and
  is bitwise identical (4096-token logits `cmp`-identical). IQ3 6.2k bm1024: `deltanet`
  290.2→251.2 ms (-13.4%), kernel profile total 5469→5317 ms, wall 5.96→5.62 s (1051→1114 tok/s).
  Still ~1.3× behind Vulkan's 195 ms.
- **Policy**: default non-bitwise kernels allowed after user approval, with tolerance/parity
  checks and exact old paths kept behind env switches where practical (`OCAK_QWEN4_DENSE_GQA=0`);
  `BATCH_MAX` default changes (512→1024 approved 2026-12-31, `OCAK_QWEN4_BATCH_MAX=512` restores),
  VRAM reserve floors and placement changes still require explicit approval.
- **Measured snapshot** (RX 6700 XT):
  - 512/128: IQ3 ~841-847 prefill / 79-82 decode (MTP 74/74); IQ4 ~628-636 / 58-76 (74/74);
    run-to-run host noise dominates.
  - IQ3 long IQ3 n=5200 profile: total ~5364 ms; DeltaNet chunk 503 ms (was 839), dense GQA
    attention 257 ms (was 604), sparse split attention 685 ms; sparse prefill split-vs-single
    dumps byte-identical and prefill wall 9.49→8.68 s.
  - 6.2k prompt profiles (after GQA, before DeltaNet): IQ3 7223 ms / 686.5 tok/s; IQ4 10367 ms /
    584.5 tok/s with `qmmg_iq4_xs` 3279 ms + `qmmg_q4_k` 1862 ms (~50%, GTT/PCIe bound).
  - Decode 16/64 profiles (pre-fusion `5a8ea5d`; eager, graph capture off): IQ3 2011.5 ms,
    IQ4 2145.9 ms — post-fusion `9ba01ec` is 1887.9 / 2045.6 ms. qmv kernels + MoE cache fill +
    small norm/quant/swiglu/topk kernels dominate.
- **Gates at `7239c04`**: fmt/CI clippy/no-default clean; `ocak-hip` 58 passed/9 ignored; engine
  qwen4 12 passed/10 ignored; IQ3+IQ4 parity `PARITY OK`; IQ3+IQ4 MTP check `HIP MTP CHECK OK`
  (`maxdiff 0.0000`, draft acceptance 36/60; 512/128 MTP 74/74). Non-bitwise long-context logits
  shift is expected under the relaxed policy.
- **Next**: (1) comparable-width check of the decode fusions on the graphed path (512/128 median vs
  `OCAK_QWEN4_DECODE_FUSE=0`) before more tiny-kernel work; (2) IQ4 grouped expert prefill is
  PCIe-bandwidth-bound; larger prefill chunks (`BATCH_MAX>512`, runtime-configurable) is the big
  approval-gated lever; (3) remaining decode chain: HC family (`hc_reduce_q8`/`hc_lo_q8`/
  `hc_combine_norm_q8`/`add_scaled_id`, ~230 ms eager) then `qwen4_ffn_prep`/`qwen4_sh_down_dotsig`;
  (4) sparse attention prefill ~955 ms at 6.2k; (5) DeltaNet inversion barriers; then step 6
  planner/cache rebalance and step 7 final validation.

## Decode graph attribution (2026-12-31)

- **`HipGraphExec` labels**: `crates/ocak-hip/src/runtime.rs` adds `HipStream::capture_graph_labeled`
  (label stored in `HipGraphExec`, reported by `OCAK_HIP_PROFILE=1`); `capture_graph` keeps the old
  `hipGraph` label. `crates/ocak-engine/src/qwen4_hip.rs` labels the captured graphs
  `hipGraph:draft`, `hipGraph:verify_batch{n}`, `hipGraph:verify_step{n}`, `hipGraph:layers`.
  `OCAK_MTP_PROFILE=1` gives the same draft/v2 split for both HIP and Vulkan.
- **IQ3 512/128 (`OCAK_HIP_PROFILE=1`, 52 verify calls n=2/3 + 74 draft calls, 74/74 MTP)**:
  - `hipGraph:verify_batch2`: 621.1 ms / 30 calls (20.7 ms/call)
  - `hipGraph:verify_batch3`: 578.8 ms / 22 calls (26.3 ms/call)
  - `hipGraph:draft`: 117.0 ms / 74 calls (1.58 ms/call)
  - verify = 91% of graphed decode (1200 of 1317 ms); draft = 9%.
  - Verify scales as ~9.5 ms fixed per call + ~5.6 ms/token (n=2 20.7, n=3 26.3). Matches MTP-off
    single-token decode 15.4 ms/token (64.7 tok/s) and the 97.6 tok/s graphed baseline.
- **IQ4 512/128**: verify_batch2 24.2 ms/call (30), verify_batch3 28.4 ms/call (22), draft 1.60
  ms/call (74): same split (~92% verify).
- **Cross-backend (`OCAK_MTP_PROFILE=1`, 3 interleaved IQ3 512/128 runs, medians)**:
  - HIP draft 122.1 ms / verify(v2) 1370.2 ms (runs: 1727.2, 1370.2, 1241.3)
  - VK draft 92.8 ms / verify(v2) 843.4 ms (runs: 957.4, 842.4, 843.4)
  - Gap is ~89% verify (+330-530 ms) and ~11% draft (+29 ms, mostly output-head `qmv1_q6_k`).
- **Why HIP verify is slower**: Vulkan's `rec_routed` (`qwen4_vk.rs`) dedups expert ids across
  verify rows (`qmv_id_dedup_batch` for gate/up), does one cache-head/fill over `bt*n_used` ids and
  `add_scaled_id_tokens` across rows. HIP's `ffn_batch_dev` for `batch < 8` loops per token through
  `routed_experts_gpu_launch_overlap_at` (separate resolve/fill, `qmv_id_q8_batch` gate/up/down,
  swiglu and add per token) => for n=2/3 it launches 6-9 routed matvecs per layer and ~2-3x the
  cache resolve/fill kernels. This is the next decode target after the attribution.
- **Gates** after the label change: fmt/clippy/no-default clean; `ocak-hip` 61 passed/9 ignored;
  engine qwen4 15 passed/10 ignored.

## Decode verify-path batching (2026-12-31, working tree on top of `e1d8f03`)

- **FFN verify batching**: `routed_experts_batch_gpu_launch_overlap` (GTT cached layers) now resolves
  and fills all `batch * n_used <= MAX_IDS` ids at once under two cache events, runs one routed
  `swiglu_q8` over all token-expert rows and one batched routed `add_scaled_id`. New
  `routed_experts_vram_batch_preloaded` does the same for VRAM-resident layers (`f.cache.is_none()`).
  Event profile call counts (8-prompt/128-decode): `moe_cache_resolve` 2233→975, `moe_cache_fill`
  4466→1950, `swiglu_q8` 7388→4428 (same as Vulkan), `add_scaled_id` 7314→6056 before the epilogue
  fusion below.
- **Batched DeltaNet verify with snapshots**: `gdn_batch_dev` for `snap` batches 2..=4 now runs
  `ssm_conv_silu_snap_rows` (new `x_stride`/`o_stride` params) + `deltanet_step_snap_ab` (new
  `ab_stride` param for Qwen4's interleaved beta|alpha rows) + `gated_rms_norm_sig_q8_batch` once
  per layer, writing the conv/SSM rollback snapshots for tokens 0..n-2 directly from the kernels.
  `deltanet_step` calls 3810→1560, `ssm_conv_silu`/`gated_rms_norm_sig` likewise 3840→1560-1620.
- **Fused FFN epilogue**: new `hc_combine_scaled_add_batch_f32`
  (`res += 2*sigmoid(inject)*(routed + sg*shared)`) replaces shared `add_scaled_id` + `y_batch`
  D2D copy + `hc_combine_batch` in `ffn_batch_dev` for both verify and prefill batches; bitwise
  identical (test `hip_hc_combine_scaled_add_batch_matches_unfused`).
- **PLE verify projections**: `ple_batch_dev` batches the key/value projections for `snap` batches
  >=2 (per-token norms/conv and snapshot order unchanged; bitwise via MTP check).
- **Measured (IQ3 512/128, `OCAK_HIP_PROFILE=1` graph labels, 2 runs)**: verify_batch2
  621.1→581.4 ms (-6.4%), verify_batch3 578.8→529.0 ms (-8.6%), draft 117.0→117.1 ms. Clean
  `OCAK_MTP_PROFILE=1` runs: verify `v2` 1150-1152 ms (was ~1200 in graph, 1241-1727 host-noisy
  before), decode last-32 104.8-105.3 tok/s (from 97.6, +7.5%), MTP 74/74. IQ4 parity OK, MTP 74/74
  (one warm run had a host stall; verify ~1376 ms not clean).
- **Rejected/reverted**: row-tiled multi-token qmv kernels (`RT=2, MAXB=4` per warp, sharing
  activation loads) regressed `hipGraph:verify_batch2` 590→647 ms and batch3 536→562 ms (halved
  warp count / register pressure outweighed shared activation loads); VK `OCAK_MOE_DEDUP=gu` also
  slows VK verify (843→1090 ms, 135→123 tok/s), so no expert-id dedup port.
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 62 passed/9 ignored (new epilogue test);
  `ocak-engine` qwen4 15 passed/10 ignored; `qwen4_hip_mtp_check` rows/rollback maxdiff 0.0000,
  36/60; parity `PARITY OK` on IQ3 and IQ4.

## HC batch op fusion / launch reduction (2026-12-31, working tree on top of `f4baa08`)

- **`hc_combine_norm_batch_q8_f32`** (`moe_ops.rs`): batched equivalent of the existing single-token
  `hc_combine_norm_q8`; applies `res[t][s*n+d] += 2*sigmoid(inject[t*hc+s])*y[t*n+d]` and writes
  the per-stream RMSNorm + Q8 of the updated residual in one kernel. `hc_mix_batch_dev_after_combine`
  now replaces the per-layer `hc_combine_batch_dev` + `hc_mix_batch_dev(hc_ffn)` launch pair in both
  the prefill batch loop and `verify_batch_enqueue`. Bitwise test
  `hip_hc_combine_norm_batch_q8_matches_unfused`.
- **`hc_ffn_combine_norm_batch_q8_f32`** (`moe_ops.rs`): batch equivalent of single-token
  `hc_ffn_combine_norm_q8`; folds the FFN epilogue (routed + gated shared FFN) into the *next* layer's
  attn-mix RMSNorm + Q8. `ffn_batch_dev` now leaves the epilogue pending (`ffn_epilogue_batch_dev`
  flushes it at PLE boundaries and before verify snapshots); `hc_mix_batch_dev_after_ffn_epilogue`
  consumes it at the next layer's `hc_attn` mix (or the prefill head mix). Bitwise test
  `hip_hc_ffn_combine_norm_batch_q8_matches_unfused`.
- Removes one HC RMSNorm kernel + combine kernel per layer (and one FFN epilogue kernel for non-PLE
  layers), shrinking the HC chain while keeping the exact arithmetic order.
- **Measured (IQ3 512/128 graph labels)**: `hipGraph:verify_batch2` 581.4→578.0 ms,
  `verify_batch3` 529.0→526.1 ms, draft unchanged 116.8 ms; verify total ~1104 ms (from 1200 ms at
  `6ad6d0c`, -8.0%). Decode last-32 clean run **104.3 tok/s** (MTP 74/74).
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 64 passed / 9 ignored (3 new bitwise
  kernel tests); `ocak-engine` qwen4 15/10; `qwen4_hip_mtp_check` rows/rollback maxdiff 0.0000,
  36/60; parity `PARITY OK` on IQ3 and IQ4.
- **Again rejected**: row-tiled qmv kernels (`RT=2, MAXB=4`, VK `qmv_q8r` loop order included)
  still regress HIP verify (581→652 ms batch2, 528→565 ms batch3); HIP's per-row `qmv2`/`qmv3`
  kernels stay.

## Grouped multi-token routed `qmv_id` (2026-12-31, working tree on top of `d7f66c1`)

- **Kernel change**: all `qmvid_q8_*` kernels (`moe_ops.rs`, macro and `_b32` variants) now derive
  `xb0` via `qmvid_xb0(s, x_stride_blk)`: the high 16 bits of `x_stride_blk` carry a token group
  size (slot `s` reads activation row `s / group`; 0 behaves as 1). Existing single-token callers
  are unchanged (upper bits 0 ⇒ group 1).
- **API**: `HipMoeOps::qmv_id_q8_batch_grouped` packs `slot_group << 16 | x_stride_blk` and launches
  one grid with `grid.y = batch * n_used` over all verify token-expert slots.
- **Engine**: GTT-cached (`routed_experts_batch_gpu_launch_overlap`) and VRAM-resident
  (`routed_experts_vram_batch_preloaded`) short-batch FFN paths now issue one `qmv_id` launch per
  matrix per layer instead of one per token: gate/up use `slot_group = n_used` with `x_stride_blk =
  k_gu/32` over the shared per-token quantized `bxq`/`bxsc`; down uses `slot_group = 1` with
  `x_stride_blk = k_d/32` over the per-slot `qbuf`/`qsc`. Removes ~9k graph nodes per 128-token
  decode and enlarges tiny grids from `gy=8` to `gy≈20`.
- **Measured (IQ3 512/128 graph labels, 2 runs)**: `hipGraph:verify_batch2` 578.0→**566.5 ms**
  (-2.0%), `verify_batch3` 526.1→**507.6 ms** (-3.5%), draft 116.8→117.1 ms. Verify total ~**1074 ms**
  (from 1200 ms at `6ad6d0c`, -10.5%); clean `OCAK_MTP_PROFILE=1` decode last-32 **105.6-107.7
  tok/s**, MTP 74/74.
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 64/9; `ocak-engine` qwen4 15/10;
  `qwen4_hip_mtp_check` rows/rollback `maxdiff 0.0000`, 36/60; parity `PARITY OK` on IQ3 and IQ4.

## Sparse attention register-GQA rewrite (2026-12-31, working tree on top of `a14b93f`)

- **New kernel `qwen4_attn_sparse_split_gqa4_f32`** (`moe_ops.rs`): 64-thread blocks (2 warps),
  each warp owns 4 query heads of the GQA group and walks the same per-split position slice as
  `qwen4_attn_sparse_split_f32`. K/V rows are decoded directly into registers (VK-style lane layout:
  lane `l` owns dims `4l..4l+3` and `128+4l..+3`) with coalesced per-lane quad loads, no shared
  memory and no barriers; writes the same unnormalized per-(head, split) partial layout for
  `qwen4_attn_merge`. Selected by default; `OCAK_QWEN4_SPARSE_ATTN_OLD=1` restores the 8-warp shared
  kernel. Non-bitwise vs old (different lane reduction order), tolerance test
  `hip_qwen4_attn_sparse_gqa4_matches_split` (<2e-4 maxdiff, f32 and Q8 KV), parity OK on IQ3+IQ4,
  MTP check rows/rollback `maxdiff 0.0000`.
- **Measured (IQ3 6200 prompt, event kernel profile)**: sparse attention 918.9→**566.7 ms**
  (-38.3%, 690 calls); `qwen4_attn_gqa_f32` unchanged 234 ms. Prefill wall 1090-1106→
  **1181-1268 tok/s** (median 1264, +15.6%). Short decode graph unchanged (verify_batch2 ~566 ms,
  batch3 ~507 ms, decode ~105.9 tok/s). Still ~1.23× VK sparse (461 ms).
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 65 passed / 9 ignored; `ocak-engine`
  qwen4 15/10.

## DeltaNet 8-lane reduction via DPP (2026-12-31, working tree on top of `c3d9e6a`)

- Added `wave8_sum_f32` in `prelude.rs`: 8-lane cluster reduction using `__builtin_amdgcn_update_dpp`
  (`xor4/xor2/xor1` controls `0x164/0x162/0x161`), matching `wave32_sum_f32`'s register-crossbar
  approach and staying out of the LDS pipe that `__shfl_xor`/`ds_bpermute` uses on gfx10/gfx11.
  Bitwise-identical accumulation order to the old `__shfl_xor` 4→2→1 sequence.
- Replaced every 8-lane reduction in `hybrid_ops.rs` (`deltanet_step_f32`,
  `deltanet_step_hd128_f32`, `deltanet_chunk_f32`) with `wave8_sum_f32`.
- **Measured (IQ3 6200 event kernel profile)**: `deltanet_step_hd128_f32` 247.3→**205.1 ms**
  (-17.1%, 210 calls; VK reference 195 ms, now ~1.05×). Kernel profile total 4872 ms.
  `launch_bounds(256,2)` on the HD128 kernel was tried and neutral (205.4 ms), reverted.
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 65 passed / 9 ignored; `ocak-engine`
  qwen4 15/10; `qwen4_hip_mtp_check` rows/rollback `maxdiff 0.0000`, 36/60; parity OK IQ3+IQ4.

## Dense attention register-GQA rewrite (2026-12-31, working tree on top of `51e222e`)

- **New kernel `qwen4_attn_gqa4_f32`** (`hybrid_ops.rs`): 64-thread blocks (2 warps), each warp
  owns 4 query heads and keeps Q/softmax state in registers; K/V rows are decoded directly into
  registers with coalesced per-lane quad loads (same lane layout as sparse GQA4), no shared memory
  and no barriers. Default for prefill-sized dense attention (`n_tokens > 4`,
  `OCAK_QWEN4_DENSE_GQA` not 0); `OCAK_QWEN4_DENSE_GQA_OLD=1` restores the old 8-warp shared
  `qwen4_attn_gqa_f32`. Non-bitwise vs old (lane reduction order): existing reference test
  `hip_qwen4_attn_prefill_gqa_matches_reference` passes (f32 1e-3 rel, Q8 2e-2 rel, pos_buf path
  bitwise), parity OK IQ3+IQ4, `qwen4_hip_mtp_check` OK (acceptance 45/60 vs 36/60 from the
  non-bitwise trajectory shift).
- **Measured (IQ3 6200 event kernel profile)**: `qwen4_attn_gqa4_f32` **130.0 ms / 20 calls**
  (old `qwen4_attn_gqa_f32` 234.3 ms, -44.5%); kernel profile total 4774.8→ down ~98 ms from
  4872 ms. Combined attention now sparse 566.7 + dense 130.0 = ~697 ms (was 1153 ms before the two
  GQA4 rewrites).
- **Gates**: fmt / CI clippy / no-default clean; `ocak-hip` 65 passed / 9 ignored; `ocak-engine`
  qwen4 15/10.

## Session handoff (2026-12-31)

- **Branch state**: `qwen4-hip` at `fork/qwen4-hip` `51e222e` (sparse register-GQA rewrite +
  DPP DeltaNet reduction, on top of `04895dd` Mechres master merge) plus the local dense GQA4
  commit on top; see `git log -1`. Working defaults unchanged except the two new GQA4 attention
  paths (sparse + dense) and DPP DeltaNet reductions, all on by default with env fallbacks:
  `OCAK_QWEN4_SPARSE_ATTN_OLD=1`, `OCAK_QWEN4_DENSE_GQA_OLD=1`, `OCAK_QWEN4_DENSE_GQA=0`.
- **Defaults in effect**: `BATCH_MAX=1024`, prefill staging on for IQ3/IQ4, `X2` grouped kernels /
  tiled dense float / decode fuse on, DeltaNet prefill batched step + HD128 + DPP reductions,
  PLE verify projections batched, decode verify FFN/GDN batched (see sections above).
- **Verified gates (dense GQA4 tree)**: fmt / CI clippy / no-default clean; `ocak-hip` 65 passed /
  9 ignored; `ocak-engine` qwen4 15 passed / 10 ignored; parity `PARITY OK` IQ3 + IQ4;
  `qwen4_hip_mtp_check` OK (`maxdiff 0.0000` on verify rows/rollback, acceptance 45/60);
  tolerance `hip_qwen4_attn_sparse_gqa4_matches_split` (<2e-4) and
  `hip_qwen4_attn_prefill_gqa_matches_reference` (f32 1e-3 / Q8 2e-2).
- **Speed snapshot (RX 6700 XT)**:
  - IQ3 512/128: decode ~105.9 tok/s (graph verify_batch2 ~566 ms, batch3 ~507 ms, draft ~117 ms);
    MTP 74/74. Short prefill noisy.
  - IQ3 6200 prompt: ~1267 tok/s median; kernel profile 4775 ms (`qmmg_iq3_s_x2` 853, sparse GQA4
    567, `qmm_q8_0` 459, `qmm_q5_k` 401, `qmmg_iq2_s` 271, DeltaNet 205, dense GQA4 130).
  - IQ4 6200 prompt: ~1137 tok/s; kernel profile 4735 ms (`qmmg_iq4_xs_x2` 758, `qmm_q8_0` 661,
    `qmmg_q4_k_x2` 589, sparse GQA4 572, `qmm_q5_k` 516, dense GQA old 239 -> GQA4 expected ~130,
    DeltaNet 205, `qmm_q6_k` 189).
- **Next targets**:
  1. IQ4 `qmmg_q4_k_x2`: 588.6 ms vs VK `qmmqg_q4_k` 370.6 ms (~218 ms, 1.59× per token) — largest
     single-kernel IQ4 gap; compare MIN_X2 decode/scheduling against VK `qmm_q8.comp -DQ4_K`.
  2. Sparse attention remainder: 566.7 vs VK 461 ms (~105 ms); options: 8-heads-per-warp (halves
     duplicate K/V decode, higher regs) or Q8 quad load scheduling.
  3. Decode dense qmv batch matvecs: ~250 ms gap per 128-token decode vs VK; row-tile RT=2 attempts
     regressed (do not repeat without microbench-driven redesign).
  4. `hc_reduce_batch_q8`/`hc_lo_batch_q8` (~160+ ms on IQ4) and cache fill (~162 ms raw) are the
     remaining large non-matmul buckets.
  5. Final validation: clean 3-run medians IQ3 + IQ4 (long IQ4 after dense GQA4), parity/MTP,
     docs/notes sync; push local commit and open PR.
- **Do not repeat**: grouped-MoE BN=64 column tiles (neutral, compute-bound), qmv row-tile RT=2
  kernels (regressed twice), VK `OCAK_MOE_DEDUP=gu` (slows VK), sparse BT=2/4 shared/prefetch
  variants, `launch_bounds(256,2)` on DeltaNet HD128 (neutral), pre-staging `staged` changes.

### Follow-up (2026-12-31, uncommitted working tree): grouped q8 X2 scheduling + word-load unpack

- **Changes** (`crates/ocak-hip/src/moe_ops.rs` only):
  - `dqi8_moe_q4_k` / `dqi8_moe_iq4_xs`: aligned 32-bit header/scale/qs word loads instead of
    byte loads (callers always pass `k0` a multiple of 8; block and row bytes are 4-byte aligned).
    Bitwise identical.
  - `DEFINE_QMMG_MIN_X2` (`qmmg_q4_k_x2`) and `DEFINE_QMMG_NOMIN_X2` (`qmmg_iq4_xs_x2`,
    `qmmg_iq3_s_x2`, `qmmg_iq3_xxs_x2`, `qmmg_iq2_xxs_x2`): compute per 32-element block in
    `i32 s[2][4]` accumulators loaded one shared `u32x4` word at a time (replaces `wv[4][8]`;
    same integer sum, same float fixup order -> bitwise identical), and stride over 32-column
    tiles inside the block (`blockIdx.z * 32`, step `gridDim.z * 32`) instead of launching one
    block per z tile. Host launches `gz = min(cols/32, max(1, 32768 / (m/64 * n_groups)))`
    (Q4_K down m=2048 -> gz=4; gate/up m=512 -> gz=16), avoiding tens of thousands of empty
    256-thread blocks while keeping tile parallelism for skewed expert counts. X1 kernels still
    use `grid.z = cols/32`.
  - `NOMIN_X2` also loads `xq`/`xsc` per k-block just before the shared write instead of holding
    x prefetch registers across compute: `qmmg_iq4_xs_x2` VGPR 86 -> **60**. `MIN_X2` keeps its
    x prefetch (dropping it raised VGPR 80 -> 88 and regressed ~11%).
- **Measured (event kernel profile, single runs; ±5% run noise)**:
  - IQ4 6200: `qmmg_q4_k_x2` **596.1 -> 442.1 ms** (-25.8%; VK `qmmqg_q4_k` 370.4 ms, gap ~72 ms
    / 1.19x), `qmmg_iq4_xs_x2` **767.8 -> 720.6 ms** (-6.1%), kernel profile total 4610 -> 4474 ms;
    wall ~5.40-5.62 s (1115-1160 tok/s) vs 5.52 s / 1134.6 baseline.
  - IQ3 6200: `qmmg_iq3_s_x2` **852.7 -> 710.9-750.3 ms** (-12..-17%), kernel profile total
    4775 -> 4606-4648 ms; wall ~5.35-5.39 s (run noise).
  - Isolated temporary microbench (removed): Q4K k=512,m=2048 2.723 -> **1.935 ms/call** (-29%),
    IQ4_XS k=2048,m=512 1.797 -> **1.620 ms/call** (-10%).
- **Verification**: `hip_qmmg_skips_dead_columns_bitwise` passes (x1 vs x2 and dead-column gate
  bitwise, all formats incl. Q4K/IQ4XS/IQ3S/IQ3XXS/IQ2XXS); fmt / CI clippy / no-default clean;
  `ocak-hip` 65 passed / 9 ignored; `ocak-engine` qwen4 15 passed / 10 ignored; parity `PARITY OK`
  IQ3 + IQ4; `qwen4_hip_mtp_check` OK (`maxdiff 0.0000`, 45/60); 512/128 MTP 74/74 both.
- **Rejected in this pass**: `__launch_bounds__(256, 6)` / `amdgpu_waves_per_eu(6)` on NOMIN_X2
  (VGPR stayed 86 before the x-prefetch removal); grid-z budget 65536/131072 (worse than 32768);
  `grid.z = 1` (skewed expert counts serialize tiles; IQ4 XS +21%); dropping MIN_X2 x prefetch
  (VGPR 88, +11%).

## Post-merge optimizations (2027-01-01, `qwen4-hip` on `f8b7d8e`)

PR #165 merged upstream as `c660f83`; local `qwen4-hip` was fast-forwarded to `origin/master`
`f8b7d8e` and the following five commits are on top of it (not pushed at the time of writing).

### `c2b045c` Q4_K 64-column grouped tile

- New `DEFINE_QMMG_MIN_X2_W64` / `qmmg_q4_k_w64` (`crates/ocak-hip/src/moe_ops.rs`): 64-row x
  64-column tile, 4 columns per thread (the Vulkan grouped Q4_K layout); one weight tile feeds twice
  the columns, halving weight loads, unpack and shared stores per output. Keeps the X2 two-kblock
  prefetch and the same per-output summation order (bitwise vs single-block `qmmg_q4_k`).
  `OCAK_HIP_QMMG_Q4K_W64=0` restores `qmmg_q4_k_x2`; grid.z uses the 64-column tile count. Expert batches below 256
  tokens keep the 32-column tile, where the wide one was up to 17% slower (LFM2.5 8B, MiniCPM5 15B).
- **Measured (IQ4 6200 event kernel profile)**: `qmmg_q4_k_x2` 441.5 -> `qmmg_q4_k_w64`
  **397.4 ms** (-10.0%), kernel total 4349.9 -> **4300.5 ms** (-49.4 ms); gap to VK `qmmqg_q4_k`
  (370.4 ms) is now ~27 ms (1.07x). 3-run IQ4 6200 kernel total 4276.8 ms (4283.5 / 4276.8 /
  4276.8), `qmmg_q4_k_w64` 396.8 ms all three.

### `f7e1245` Sparse attention 8-heads-per-warp

- New `qwen4_attn_sparse_split_gqa8_f32` (`moe_ops.rs`): 32-thread block, one warp owns all 8 query
  heads of a KV group, so each K/V row is decoded once per KV group; writes the same per-(head,
  split) partials for `qwen4_attn_merge`. Default on; `OCAK_QWEN4_SPARSE_ATTN_GQA8=0` restores GQA4
  and `OCAK_QWEN4_SPARSE_ATTN_OLD=1` restores the old shared kernel. Bitwise identical to GQA4
  (`hip_qwen4_attn_sparse_gqa4_matches_split` asserts bit equality plus tolerance vs old, f32 + Q8).
- **Measured (kernel profile, 660 calls)**: IQ4 6200 sparse 567.6 -> **541.8 ms** (-4.5%), total
  4394.4 -> 4262.7; IQ3 6200 sparse 560.0 -> **535.6 ms**, total 4575.7 -> 4541.2. 3-run medians:
  IQ4 sparse 542.1 ms / total 4276.8; IQ3 sparse 535.6 ms / total 4545.9.
- **Wall (defaults, noisy host)**: IQ3 512/128 prefill ~1246 tok/s, decode ~88 tok/s, MTP 74/74;
  IQ3 6200 prefill 1237.7 tok/s; IQ4 6200 prefill median 1183.7 tok/s over 9 runs (range 675-1244,
  page-cache outliers); IQ4 512 short prefill noisy, MTP 74/74 every run. Direct A/B IQ4 512:
  1183.6/84.8 (GQA8 on) vs 1169.9/76.0 tok/s (GQA4) - no decode regression.
- **Parity/MTP**: IQ3 + IQ4 `qwen4_hip_parity` `PARITY OK`; IQ3 `qwen4_hip_mtp_check`
  `maxdiff 0.0000`, 45/60, `HIP MTP CHECK OK`.
- **Negative result (reverted)**: storing GQA8 query vectors in shared memory (`gqa8s`) did not cut
  VGPR - the compiler hoisted the loads back (177 VGPR unchanged), and volatile loads raised it to
  241. GQA8 177 VGPR = 1 warp/SIMD (4/CU); GQA4 108 = 2 warps/SIMD.

### `763c7db` Graphed decode event profiling

- `HipGraphExec::launch` now records start/end GPU events from the shared event pool under
  `OCAK_HIP_PROFILE_EVENTS=1` instead of host `Instant` plus a stream sync per replay. Queue stays
  full; graphed decode per-label spread drops from ~10-13% to <0.1% (IQ4 512/128: verify_batch2
  621.5-622.0 ms, verify_batch3 549.2-550.0 ms, draft 117.8-117.9 ms). Do not flush pending events
  at atexit (TLS AccessError abort); stream sync flushes them.

### `3416eac` Q6_K batch-2/3 subwarps

- `DEFINE_QMVB_S16_SUBWARP` + `qmv2/qmv3_q6_k_sw8` (k<=256) / `_sw16` (k<=512) in `kernels.rs`:
  packs 4/2 rows per warp instead of leaving 24/16 lanes idle. Same block order and shuffle tree
  (bitwise; `hip_qmv_q6_k_batch_matches_single_bitwise` extended with k=256/512 shapes);
  `OCAK_HIP_QMV_BATCH_SW=0` restores the full-warp kernels.
- **Measured (graphed IQ4 512/128 A/B)**: verify_batch2 622.1/622.3 -> **613.5/614.7 ms**;
  verify_batch3 551.4/550.9 -> **540.3/541.9 ms** (~-18 ms verify, -1.5%); draft unchanged.
- A Q8_0 batch subwarp was tried and dropped (graphed A/B neutral; eager shared-down k=512 shows
  ~74 us/call even full-warp - tiny-kernel eager timings are host/dispatch-inflated).

### `e10eca4` Indexed Q4_K k=512 subwarp

- `qmvid_q8_q4_k_sw16` in `moe_ops.rs` packs 2 rows per warp with 16-lane subwarps (the full-warp
  kernel left lanes 16..31 idle at kblocks=16); same per-lane block order and shuffle tree. Bitwise
  (`hip_qmvid_row_packed_matches_legacy_bitwise` extended with Q4K k=512/2048);
  `OCAK_HIP_QMVID_Q4K_SW=0` restores the full-warp kernel.
- **Measured (graphed IQ4 512/128 A/B)**: verify_batch2 613.3/612.4 -> **601.9/600.8 ms**
  (-11.5 ms); verify_batch3 540.1/539.7 -> **526.5/527.8 ms** (-12.7 ms); verify total ~1153 ->
  **1128.6 ms** (-24 ms, -2.1%).

### `bc70bbc` IQ4_XS indexed matvec block size

- `qmvid_q8_iq4_xs_b32` now derives rows per workgroup from `blockDim.y`; default is **4 rows**
  (128-thread block) instead of 16 (512-thread). At VGPR 46 this raises occupancy from 16 to ~20
  warps/CU. `OCAK_HIP_QMVID_IQ4XS_ROWS=1..16` overrides. Bitwise identical (rows 16/8/4 covered
  by `hip_qmvid_row_packed_matches_legacy_bitwise`).
- **Measured (graphed IQ4 512/128 A/B)**: rows 16 verify_batch2 603.4 / verify_batch3 530.0 ms ->
  rows 4 **600.0 / 524.7 ms** (-8.7 ms, -0.8%); rows 2 same as 4, rows 8 neutral.

### `024ab38` Batch qmv block rows and opt-in flag check

- Batch-2/3 `qmv2/qmv3` Q8_0 / Q5_K / Q6_K kernels now derive rows per workgroup from
  `blockDim.y`; `OCAK_HIP_QMV_ROWS=1..4` overrides, default **2** (was 4). Small-`m` matrices
  spread over more blocks without changing per-row order. Bitwise verified (new
  `hip_qmv_q8_k_batch_matches_single_bitwise` for Q8_0/Q5_K; Q6_K test covers rows 1/2/4).
- **Measured (graphed IQ4 512/128)**: rows 4 `600.4-601.6 / 524.0-524.3 ms` -> rows 2
  **600.2-602.1 / 522.2-522.5 ms** (~-2 ms verify total). Rows 1 similar for batch2, worse batch3.
- **Opt-in flags checked under event profile**: `OCAK_QWEN4_QMV_SW=0` (600.0/523.1 ms) and
  `OCAK_HIP_QMV_BF16_WG=1` (600.3/522.5 ms) vs default 600.4/522.7 ms — both neutral; keep opt-in.

### `7d1e86d` Cache-fill chunk count

- `moe_cache_fill` per-miss chunk default 32 -> **4** (`OCAK_HIP_CACHE_FILL_CHUNKS`, 1..=256):
  ~4 blocks per miss fits the 40 CUs without extra waves. `__launch_bounds__(128)` on
  `qmvid_q8_iq4_xs_b32` was tested and reverted (neutral, and breaks the rows>4 env override).
- **Measured (graphed IQ4 512/128 sweep)**: chunks 32 `~599.5-603 / 522.1-522.7 ms`; 16
  `~596-598 / 521-522`; 8 `~592-593 / 516-519`; **4 `586.1-586.8 / 509.9-510.9`**; 3
  `588.4 / 507.2`; 5 `590.6 / 516.3`; 2 `~604 / 515`; 1 `~680 / 570`. Verify total ~1123 ->
  **~1096 ms** (-27 ms, -2.4%).

### `c8fb099` PLE page prefetch during prefill chunks

- `spawn_ple_prefetch` starts a background thread before the first prefill chunk: it computes the
  PLE n-gram rows for all later chunks from the full prompt history and faults their mmap pages in
  parallel while chunk 0 runs on the GPU. Later `ple_embeddings_batch` gathers hit the page cache.
  Hooked into both `forward_batch` and `forward_batch_collect_hiddens_tail`; `OCAK_PLE_PREFETCH=0`
  disables. `PleHash` derives `Clone`; row-index logic factored into `ple_rows_for`.
- **Measured (`HIP_AUDIT=1` + `ocak bench`, 6200 prompt)**:
  - IQ4: `ple` 405.8 -> **65.6 ms**; prefill 5.10 s / 1229 tok/s -> **4.77 s / 1313 tok/s**
    (-330 ms, +6.8%).
  - IQ3: `ple` 431.3 -> **17.0 ms**; prefill 5.18 s / 1210 tok/s -> **4.72 s / 1326 tok/s**
    (-460 ms, +9.6%).
  - Both now at or above VK's 4.76 s / 1316 tok/s on the same 6200 prompt.
- Host phase breakdown before the change (IQ4 6200, `HIP_AUDIT=1`): `ple` 393.6 ms, `hc_mix`
  604.9, `attention` 885.6, `ffn` 2863.9 (nested `experts_gpu` 1009.7), total 4757 ms.

### Negative: PolyStrata split-attend tiled sparse kernel (reverted)

- Adapted `hip_split_attend.cuh` to sparse prefill (`qwen4_attn_sparse_split_gqa8t_f32`:
  256-thread block, TILE=128 sparse keys, shared Q/K/V, 4 heads/thread scores, 8 heads/thread
  values, KS=4 split, Q8-only, head_dim 256). Correct (maxdiff 8.9e-8) but slower: 992 ms initial,
  966 ms after `#pragma unroll 1` (VGPR 200 -> 121), 726 ms after precomputing per-tile key row
  bases in shared, vs GQA8 542 ms. Sparse prefill is compute-bound; register-resident GQA8 beats
  shared-tile LDS traffic. Reverted.

### `7830f4b` Native MTP with 3 drafts (not the default)

- The branch raised the native-MTP default from 2 to 3 drafts and lowered the chain threshold from 0.65 to 0.5.
  The merge kept 2 and 0.65: in the benchmark below every draft is accepted, but with real prompts (code, JSON,
  prose, Turkish) 3 drafts were not faster on Vulkan (IQ4_XS) and equal or slower on HIP (IQ3_XXS), on an
  RX 6700 XT. `OCAK_MTP_DRAFTS=3` and `OCAK_MTP_EMA_THRESH=0.5` turn them on.
- **Measured (graphed 512/128, event profile)**:
  - IQ4: total 1687-1733 -> **1525.5 ms** (31x `verify_batch4` + 1x `verify_batch3`, 95/95
    accepted); verify labels 1100 -> 916.6 ms; draft 118.7 -> 153.3 ms.
  - IQ3: total 1683.2 -> **1535.6 ms** (95/95 accepted); decode 89.7 -> 98.4 tok/s.
  - VK IQ4 check with 3 drafts: 95/95 accepted (decode column 109.4 tok/s, host-noisy).
- **Validation**: IQ3 + IQ4 `qwen4_hip_parity` `PARITY OK`; `qwen4_hip_mtp_check` rows/rollback
  `maxdiff 0.0000`, 45/60, `HIP MTP CHECK OK`; `ocak-engine --lib` 281 passed / 54 ignored.

### `aaad617` Specialized batch-4 qmv kernels

- Batch 4 previously fell through to generic `MAXB=8` qmv kernels for Q8_0 / Q5_K / Q6_K. Added
  B=4 instantiations `qmv4_q8_0`, `qmv4_q5_k`, `qmv4_q6_k` and `qmv4_q6_k_sw8/sw16` (k<=512
  subwarps) in `kernels.rs`, dispatched via `launch_qmv_batch` (rows 1..4 via `OCAK_HIP_QMV_ROWS`).
  Bitwise vs single-token path; `hip_qmv_q6_k_batch_matches_single_bitwise` and
  `hip_qmv_q8_k_batch_matches_single_bitwise` now cover batch 4.
- **Measured (graphed 512/128, event profile)**:
  - IQ4: `verify_batch4` 895.1 -> **846.6 ms** /31 calls (-48.5 ms, -5.4%); graph total 1525.5 ->
    **1477 ms** (3 runs 1477/1477/1515); verify labels ~868 ms vs VK 843 ms (~25 ms gap).
  - IQ3: `verify_batch4` 862.1 -> **828.0 ms**; graph total 1535.6 -> **1496.0 ms**.
- **Validation**: IQ4 `qwen4_hip_parity` `PARITY OK`; IQ3 `qwen4_hip_mtp_check` `maxdiff 0.0000`,
  45/60, `HIP MTP CHECK OK`.

### `4bf5e5b` Opt-in 4-draft verify batches

- Native Qwen4 HIP supports `OCAK_MTP_DRAFTS=4` (same opt-in cap as Vulkan; default stays 2
  drafts / 0.65 EMA threshold after the PR #185 merge): `max_verify_drafts` returns 4 only for
  env >= 4; verify staging/logits/hidden/argmax buffers and graph paths allow 2..=5 rows; batch-5
  `qmv5_q8_0` / `qmv5_q5_k` / `qmv5_q6_k` + `qmv5_q6_k_sw8/16` kernels in `kernels.rs`; batch-5 GDN
  snapshot path, decode attention split (`n_tokens <= 5`), indexer score split (`n_tokens <= 5`)
  and dense GQA prefill threshold (`n_tokens > 5`).
- `moe_cache_resolve` pending array grows 32 -> 128 and accepts up to 128 ids; the verify
  cache-overlap path allows up to `MAX_IDS_LIMIT` ids with a dynamic miss-buffer slice. Only when
  env >= 4, the expert cache target rises 35 -> 44 slots/layer (cap 1536 -> 2048 MiB), giving
  >= 40 slots/layer for the 5-token (40-id) batch-5 overlap path: IQ4 12/28 VRAM/GTT layers,
  45-46 slots; IQ3 23/17, 56 slots (with the slack fill below). Default keeps the 35-slot /
  1536 MiB target and placement unchanged (IQ4 13/27, 38 slots; IQ3 24/16, 43-44 slots).
- **Measured (graphed event profile, 512/128 and 6200/128; host busy, single runs)**:
  - Default 2 drafts / 0.65: 512/128 total 1626.3 ms IQ4 (30x `verify_batch2` 569.9 ms + 22x
    `verify_batch3` 478.4 ms) / 1639.7 ms IQ3 (541.9 + 475.2 ms), MTP 74/74. 6200/128 total
    5665.3 ms IQ4 (702.2 + 588.3 ms) / 5855.3 ms IQ3 (652.3 + 558.5 ms), MTP 74/74.
  - `OCAK_MTP_DRAFTS=4` (0.65 EMA): 512/128 total 1402.9 ms IQ4 (-13.7%; 19x `verify_batch5`
    489.2 ms / 16x `verify_batch2` 318.8 ms) / 1463.9 ms IQ3 (-10.7%; 528.1 + 302.1 ms), MTP
    92/92. 6200/128 total 5373.2 ms IQ4 (-5.2%; 595.3 + 387.4 ms) / 5614.3 ms IQ3 (-4.1%;
    592.7 + 356.2 ms), MTP 92/92.
  - `OCAK_MTP_DRAFTS=4` + `OCAK_MTP_EMA_THRESH=0.5`: 512/128 total **1340.9 ms** IQ4 (-17.6%;
    25x `verify_batch5` 698.8 ms, draft 159.5 ms / 101 calls) / **1395.6 ms** IQ3 (-14.9%;
    729.5 + 157.2 ms), MTP 101/101. 6200/128 total **5257.2 ms** IQ4 (-7.2%; `verify_batch5`
    832.9 ms, 33.3 ms/call) / **5518.1 ms** IQ3 (-5.8%; 811.8 + draft 166.1 ms), MTP 101/101.
- **Default stays 2 drafts / 0.65** (PR #185 merge; maintainer real-prompt tests: 3 drafts not
  faster on Vulkan and equal/slower on HIP, JSON edit 70 -> 60 tok/s). Pre-merge 3-vs-4 draft
  sky-blue test: 4 drafts 37/90 (41%) accepted, 42.6 tok/s, 1549.7 ms; 3 drafts 33/51 (65%),
  56.5 tok/s, 1168.8 ms.
- **Validation**: qmv bitwise tests extended to batch 5; `qwen4_hip_mtp_check` verifies 5 rows
  against sequential decode (`maxdiff 0.0000`) under `OCAK_MTP_DRAFTS=4`, plus rollback; IQ3 + IQ4
  parity `PARITY OK` for default and env 4; fmt / clippy-1.97 / no-default clean; `ocak-hip` 67/9;
  `ocak-engine` 287/55.

### `e377130` Reclaim leftover VRAM into expert cache

- After final layer placement, the unused `vram_budget` below the placed layer bytes (1 MiB aligned)
  is added to the expert cache budget when `OCAK_QWEN4_EXPERT_CACHE_MB` and
  `OCAK_QWEN4_VRAM_EXPERTS_MB` overrides are unset. Placement keeps the same VRAM layers and reserve.
- **Measured (graphed default 2 drafts / 0.65, event profile)**:
  - 512/128 IQ4: placement 13/27 VRAM/GTT unchanged; cache 1437 -> 1685 MiB, slots 32 -> **38**;
    `verify_batch2` 584.3 -> 569.9 ms, `verify_batch3` 508.7 -> 478.4 ms; profile total 1678.9 ->
    **1626.3 ms** (-3.1%).
  - 512/128 IQ3: placement 24/16 unchanged; cache 710 -> 919 MiB, slots 34 -> **44**;
    `verify_batch2` 554.2 -> 541.9 ms, `verify_batch3` 492.4 -> 475.2 ms; total 1664.7 ->
    **1639.7 ms** (-1.5%).
  - With `OCAK_MTP_DRAFTS=4` the same slack adds slots: IQ4 42 -> 45-46, IQ3 43 -> 56 (env 4 + EMA
    0.5 totals in the section above).
  - 6200/128 default totals: **5665.3 ms** IQ4 / **5855.3 ms** IQ3 (`verify_batch2`+`verify_batch3`;
    prefill kernels unchanged).
- **Validation**: fmt / clippy-1.97 / no-default clean; `ocak-hip` 67/9; `ocak-engine` 287/55;
  IQ3 + IQ4 parity `PARITY OK` default and env 4; `qwen4_hip_mtp_check` `maxdiff 0.0000` default and
  env 4.

### Verification and current status

- Gates at `e377130` (rebased follow-ups): fmt / `cargo +1.97.0 clippy` / no-default clean;
  `ocak-hip` 67 passed / 9 ignored; `ocak-engine` 287 passed / 55 ignored; IQ3 + IQ4 parity
  `PARITY OK`; MTP check `maxdiff 0.0000`, 45/60, `HIP MTP CHECK OK` (default and env 4). PR #185
  gates at `c38d291`: `ocak-hip` 66/9, `ocak-engine` 284/54. (Default rustc 1.101 clippy has new
  lints in unrelated crates; keep CI gates on 1.97.0.)
- **PR #185** merged as `a63d3665`; follow-ups `4bf5e5b` (opt-in 4-draft verify) and `e377130`
  (expert cache slack fill) are rebased onto it; new PR pending.
- **Prefill 6200**: IQ4 4.77 s (1313 tok/s), IQ3 4.72 s (1326 tok/s) with PLE prefetch, vs VK
  4.76 s (1316 tok/s).
- **Decode**: default 2 drafts / 0.65 at 512/128 graphed total 1626.3 ms IQ4 / 1639.7 ms IQ3;
  with `OCAK_MTP_DRAFTS=4` + `OCAK_MTP_EMA_THRESH=0.5` 1340.9 / 1395.6 ms (6200/128: 5665.3 / 5855.3
  default; 5257.2 / 5518.1 opt-in). Eager profile (IQ4, prompt 1 / decode 128; note
  sub-50 us values are host/dispatch-inflated): `moe_cache_fill` 352 ms raw on the cache stream
  (`OCAK_QWEN4_CACHE_OVERLAP=0` costs +149 ms graphed, so overlap works), `qmv2/3_q8_0` ~417 ms
  (`ssm_out` 8.9 MB near bandwidth ceiling; small matrices latency-bound), `qmvid_q8_iq4_xs_b32`
  (4-row blocks `bc70bbc`) 217 ms + `qmvid_q8_q4_k` 115 ms (~250 GB/s), `qmv2/3_q5_k` 105 ms,
  `qmv1_q6_k` output head 86 ms (bandwidth ceiling), HC ops ~170 ms (mostly tiny-op inflation),
  q6_k hc_up 157 -> 60 ms with `3416eac`. No dedup port, no row-tiled dense qmv.
- **Next targets**: push the rebased follow-ups (`4bf5e5b` opt-in 4-draft verify, `e377130` expert
  cache slack fill) as a new PR; default 2-draft decode totals 1626.3 / 1639.7 ms at 512/128 and
  5665.3 / 5855.3 ms at 6200/128 (env4 + EMA 0.5: 1340.9 / 1395.6 and 5257.2 / 5518.1 ms); sparse
  remainder 542 vs VK 461 ms (blocked on GQA8 177 VGPR; split-attend tiled variant tried and
  reverted); DeltaNet ~1.05x VK (leave); Q4_K gap ~27 ms (low upside).
