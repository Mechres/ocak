# Design: growing KV for Qwen4 (`qwen4exp`, Vulkan)

Status: implemented in `qwen4_vk.rs` (`Qwen4VkExec::grow`); see "As built" at the end. Idea taken from Strata's `--kv-grow` (KV takes VRAM only for the positions requests
reach; the expert cache gives slots back as the context grows).

## Problem

`Qwen4VkExec::new` sizes everything for `max_ctx` at load: the KV buffer, the per-layer indexer caches and the MTP head's
caches are allocated in full, and the expert placement (`vram_budget`) is whatever VRAM is left afterwards. So a large
`--max-ctx` is paid for on every request, including an 8-token chat.

Measured on the 12 GB RX 6700 XT, Qwen4-35B-A3B Q4_K_M, MTP on, 8-token prompt, 120 tokens, greedy:

| `--max-ctx` | layers resident in VRAM | VRAM expert cache per host layer | layers on the CPU | decode tok/s |
|---:|---:|---:|---:|---:|
| 16,384 | 9 | 33 | 0 | 56.4 |
| 65,536 | 10 | 0 | 0 | 34.8 |
| 131,072 | 8 | 0 | 0 | 33.6 |
| 222,720 | 4 | 0 | 4 | 17.2 |
| 336,384 | 0 | 0 | 8 | 12.8 |

(The planner needs at least 24 cache slots, so the cache drops from 33 to 0 slots between 16k and 64k: a cliff, not a slope.)

Goal: the same short-chat speed as `--max-ctx 16384` whatever `--max-ctx` is, paying VRAM only when the context is
actually used. `--max-ctx` becomes a limit, not an allocation.

## What allocates with the context today (`qwen4_vk.rs`)

| Item | Size per token | Where |
|---|---:|---|
| KV, 20 full-attention layers, Q8 / q4 | 11.5 KB / 6.4 KB | one buffer `kv`, layer `l` at `kv_off = l * n_pages * page_words` |
| Indexer `raw` keys + `pooled` keys | about 7.4 KB | two buffers per layer (`GIdx`) |
| `idx_score` scratch | `PB * (1/kpool)` floats | one buffer, row stride `max_ctx / kpool + 8` baked into the recorded dispatch |
| `pos3_all` | 12 B | one buffer |
| MTP head KV + indexer | about 2.5 KB | separate buffers, sized by `mtp_memory(max_ctx)` |
| page table `pt` | 0.25 B | identity map, one `u32` per page |

(KV figures from `Qwen4Mem::page_bytes`, 303 KB per 16-token page at Q8.)

Two properties make growth cheap here:

1. **Commands are re-recorded on every step** (`record 1.4 ms` in `OCAK_QWEN4_PROF`), and every kernel already takes
   `(kvb, kv_off, pt)` as arguments (`rec.kv_write(.., kvb, *kv_off, &b.pt, ..)`). Changing a layer's buffer or capacity
   between steps needs no pipeline or descriptor rebuild.
2. **Expert placement is already a pure function of the VRAM budget.** `host_set` (which layers live in host memory)
   depends on the GTT budget only, not on the context. Only the VRAM part changes with `max_ctx`: cache slots per host
   layer, and which of the non-host layers stay resident or fall back to the CPU.

## Design

### 1. Capacity versus limit

Introduce `cap_tokens` (what is allocated now) next to `max_ctx` (the limit). All per-token buffers above are allocated for
`cap_tokens`; `max_ctx` only bounds it. The first capacity is `min(max_ctx, 16384)` (or the prompt's length rounded up).
Capacities are powers of two times 4096 tokens, so a 300k prompt grows about five times, not 18.

### 2. One KV buffer per attention layer (prerequisite)

Replace the single shared `kv` with one buffer per full-attention layer (`kv_off` becomes 0). This:

- removes the 4 GiB single-buffer ceiling for good, instead of tuning the cap (commit 86d3374 only moved it);
- makes growth cheap in VRAM: a layer is grown by allocating its new buffer, copying, then freeing the old one, so the
  transient overhead is one layer (at most about 0.4 GB at 336k) rather than a second copy of the whole cache.

This step can ship alone and is testable by itself (greedy output must be byte-identical).
**Done** (greedy output at 16k byte-identical to before; needle at the start of a 36.6k-token prompt found; the engine's 4 GiB check now uses one layer's KV).

### 3. `grow(new_cap)` in the executor

Called at the top of `run_inputs(inputs, pos0, ..)` when `pos0 + inputs.len() > cap_tokens`, and once at request start
with `prompt_len + max_new_tokens` when the engine knows it (avoids growing mid-prefill; prefill of a 200k prompt
otherwise grows several times).

Steps, in order:

1. Compute the VRAM the new capacity needs from the same formulas as `Qwen4Mem::page_bytes` and the free VRAM from the
   amdgpu telemetry (same source as `vram_budget`). If it does not fit even with all expert caches dropped, fail the
   request with a clear error naming the limit. Never allocate past the budget: the docs record the driver losing the
   device when VRAM is overcommitted.
2. Re-plan expert placement for `new_cap` with the existing planner code (`cached_plan`, `Place`), hoisted into a function.
   Invariant: placement after growing to `T` equals what a fresh load with `--max-ctx T` would choose, so the decode speed
   at each tier is today's decode speed at that `--max-ctx` (the table above). Apply the difference:
   - rebuild each host layer's `ExpertCache` with the new slot count (cold cache; a short burst of misses afterwards);
   - drop the VRAM expert buffers of resident layers that the plan demotes to the CPU (their weights are the mmap'd GGUF
     the CPU path already reads, so nothing is copied back);
   - (as built, placement is set exactly to the plan, see "As built".)
3. Grow per-layer KV buffers (copy with `rec.copy` on the transfer queue or a one-off recorder), then `raw` / `pooled`,
   `idx_score` (new row stride, taken from `cap_tokens` where it is recorded), `pos3_all`, `pt` (re-upload the identity),
   and the MTP head's buffers the same way.
4. Free the old buffers, set `cap_tokens`.

### 4. Engine side (`engine.rs`)

- At load, for `qwen4exp` on Vulkan, stop clamping `max_ctx` by "KV for the whole context plus a cache" (the stage that
  printed `does not fit in free VRAM; using 336384`). Clamp instead by what fits with the minimum configuration: dense
  weights, scratch, the KV for the context, and zero expert cache / zero resident layers. That is the true upper bound.
- `/v1/ocak/status` and `/v1/models` report both `max_ctx` (limit) and the current capacity.
- The pager's `n_pages` stays bookkeeping, as today for this architecture.

### 5. Shrinking

Not in the first cut. After a long request, capacity stays until the model unloads (the existing idle sleep already
releases the whole GPU after 120 s). A shrink-on-idle (`OCAK_KV_SHRINK`) could re-plan back to the 16k tier when the
conversation cache is empty; it needs the same code run in reverse plus promotion of caches.

## Order of work

1. Per-layer KV buffers (section 2). Test: greedy output byte-identical at 16k and 336k, long needle past 222k.
2. Capacity versus limit for `raw`, `pooled`, `idx_score`, `pos3_all`, `pt`, MTP buffers, with `grow` implemented but
   driven by a test hook that forces a tier crossing mid-generation. Test: output identical with and without the crossing
   when expert placement is pinned (the env overrides that exist for it).
3. Placement re-plan on growth (section 3, step 2) and the engine-side clamp and status fields (section 4).
4. Benchmark: decode at `--max-ctx 336384` with a short prompt must match `--max-ctx 16384` (about 56 tok/s with MTP);
   then a 100k and a 300k needle for correctness and time per growth.

## Risks and open questions

- **Cache cliff.** The planner drops the cache entirely below 24 slots (33 slots at 16k, 0 at 64k). Growth would hit that
  cliff on the first doubling. A smaller useful cache, or preferring Q4 KV (the q4 layout halves the KV part) when the
  context is large, would move the cliff; that is a planner change independent of growth and probably worth doing first.
- **Pause at a tier crossing.** Rebuilding caches and re-uploading demoted layers takes on the order of a second plus a
  burst of misses. Acceptable for rare crossings; measure it.
- **Fragmentation.** Freeing and allocating buffers of changing sizes in VRAM may fail where the arithmetic says it fits.
  Per-layer buffers keep each allocation small, which helps; a failed grow must leave the old buffers valid.
- **Sparse buffers as an alternative.** Vulkan sparse residency would let a layer reserve the full virtual range and bind
  memory as positions are reached, with no copying and no tiers. RADV supports sparse buffers, but it is a different
  and riskier code path through `ocak-vk`; not chosen for the first version.
- **Prefill batches.** `PB = 1024` and `idx_score` scale with the capacity; confirm no kernel assumes
  `stride == max_ctx / kpool + 8` beyond what is recorded.
- **HIP.** `qwen4exp` has no HIP executor; nothing here applies to it.

## As built

- **Capacity.** `Qwen4VkExec::cap` is the allocated token capacity; `max_ctx` stays the limit. The first capacity is
  `min(max_ctx, 16384)` (`OCAK_QWEN4_CAP0` overrides it; tests use 256 to cross tiers in a short run). Tiers double
  (`ensure_cap`), clamped to `max_ctx`. `OCAK_QWEN4_GROW=0` allocates `max_ctx` up front as before; APUs do too (VRAM
  and GTT are one pool there).
- **Entry points.** `ensure_cap(pos0 + len + 8)` runs at the top of `run_inputs`, `mtp_draft_step` and `mtp_warm_rows`;
  there is no request-start reservation (a 200k prefill crosses 16k -> 32k -> 64k -> 128k -> 256k, each copy a few ms
  to a few hundred ms).
- **Planner.** `PlanInputs::plan(vram_budget)` is the old placement code, hoisted. `budget_for(cap)` is the VRAM
  budget as a function of the capacity (free VRAM at load, minus the fixed costs, the KV/indexer pages and the MTP
  caches for `cap`), so the initial placement is exactly today's placement for `--max-ctx = cap`.
- **Re-plan on growth** (`replan`). The placement is set exactly to `plan(budget_for(new_cap))`, what a fresh load with
  that context would choose; layers move in either direction (experts are not state, their weights are the mmap'd GGUF).
  Everything that changes is released before anything is allocated, and VRAM is released before any KV buffer is
  allocated. (A first version only degraded layers and never promoted them; at 131k that left 10 layers on the CPU
  instead of a fresh load's 0, and a 114k prefill took over 30 minutes.)
- **Buffers** (`grow`): per-layer KV, indexer `raw` / `pooled`, `pos3_all` are reallocated and copied one at a time;
  `idx_score` (scratch) and the identity page table are recreated; the MTP head's buffers likewise. `cap` is updated
  only after all of that succeeded, and a failed grow leaves valid buffers.
- **Physical check.** Before growing, free VRAM from the amdgpu telemetry (plus what the re-plan releases) must cover
  the added KV plus 96 MiB, otherwise the request fails with an error that names the context size instead of risking
  the driver losing the device.
- **Engine.** The load-time clamp already budgets only the dense weights and the KV for the whole context (no expert
  cache), which is the minimum-configuration bound this design asked for, so it is unchanged. It does not count the
  MTP head's KV (about 2.5 KB per token); the physical check above covers that case at growth time.
- **Request-start reservation and shrinking.** `Executor::reserve_context(prompt + min(max_tokens, 256), fresh)` is called
  by the engine once the prefix match is known. It grows to the tier the prompt needs (so a 200k prefill grows once, not
  per chunk) and, when nothing cached is reused (`cache_n == 0`), shrinks back to the smallest tier that fits: the KV and
  indexer buffers are recreated (contents are dead), and the expert placement is set to exactly what a fresh load at that
  capacity would choose (layers are promoted again; the budget is also capped by the VRAM free right now, in case another
  program took some). `OCAK_QWEN4_SHRINK=0` keeps the capacity after a long request.
- **Status.** `/v1/ocak/status` active engine has `kv_capacity` next to `max_ctx`.
- **Measured** (12 GB RX 6700 XT, `--max-ctx 336384`, server, MTP on): short chat 68-79 tok/s; 36.6k-token needle found
  (grew 16k -> 64k in 82 ms); the next short chats ran at 68-79 tok/s again after shrinking back (44 ms).
  At `--max-ctx 336384` a 114k-token needle was found (prefill 655 tok/s; growth 16k -> 131k took 6.8 s because 17 layers'
  experts are rebuilt, shrinking back 5.1 s) and short chats afterwards ran at 66-70 tok/s. A 300k prompt is slow by
  construction: at that context a fresh load keeps 16 layers on the CPU, and so does growth.
  The shrink waits up to 3 s for amdgpu telemetry to show the memory just freed (it is released lazily; without the wait the
  planner saw 1.4 GB too little and gave back a smaller expert cache, 36 tok/s instead of 66).
