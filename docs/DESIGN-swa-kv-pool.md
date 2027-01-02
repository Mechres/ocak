# SWA KV pool (Gemma 3 / Gemma 4)

Other sliding-window models (Muse Glimmer, gpt-oss, ...) use the same pool today.

Status: implemented on Vulkan and HIP (Gemma 3 4B, Gemma 4 12B verified at 31k tokens on both). Decisions: sliding-window prefix reuse via retained ring leases with a
recompute fallback; Vulkan first, default on, `OCAK_SWA_POOL=0` as the escape hatch; HIP follows with the
same plumbing.

Amendment (found while implementing): the original "recompute the window tail" fallback is not exact, see
section 4; the fallback is now a full prefill.

## Problem

Every layer indexes KV by one shared physical page id (`layer_kv_off + page * per-layer page words`), so
sliding-window (SWA) layers pay for the whole context although only the last `W` (1024) tokens are ever
read. Gemma 4 12B costs about 193 KB/token (about 184 KB of it SWA) and is capped at about 20.7k tokens on a
12 GB card; the global layers alone cost about 9 KB/token. Gemma 3 4B at 32k is 2.1 GiB, of which about
80% is SWA.

## Key observations

- The Vulkan KV-write and attention pipelines already take `pt_off` per dispatch, and the attention kernels
  already skip positions outside the window (`t_start`, `t_lo`). HIP kernels take a page-table pointer, so a
  second table is a second buffer. No shader or kernel change is needed: SWA layers simply get their own
  page table pointing into a small pool.
- A ring indexed by logical page (`ring[p mod R]`) is a valid page table: reads and writes land on the same
  slot for the same logical page.

## Design

1. **Two pools per executor.** Global layers keep `n_pages` (radix-managed). SWA layers get
   `n_leases * R` pages, `R = ceil((W + prefill_chunk) / 16) + 2` (about 98 pages for W = 1024 and 512-token
   chunks; the chunk must fit because a prefill chunk writes its keys before attending).
2. **Ring lease per sequence.** A sequence or slot owns one lease (a block of `R` SWA pages). Its SWA page
   table maps logical page `p` to `lease * R + (p mod R)`. The executor synthesizes the table from the lease
   id; the engine sets the lease through a setter (like `set_rope_delta`), and `SlotStep` carries a
   `swa_lease`.
3. **Executors.** `VkExec` / `HipExec` allocate per-layer KV with the smaller page count for SWA layers,
   upload the second table next to the first, and dispatch SWA layers with it. Gemma 4 layers that reuse
   another layer's KV use the source layer's table.
4. **Prefix reuse (exact only).**
   - *Retained leases.* A finished sequence keeps its lease (with its evaluated token list); `acquire` takes the
     oldest retained lease when no free one is left. A new request that shares a prefix `k` with a retained
     entry adopts the lease when the ring still holds `[k - W, k)` (within `R - W/16 - 1` pages, about 500
     tokens, of the entry's end): prefill continues from `k`, and the shared global pages come from the radix
     tree. This is the multi-turn chat / regenerate case, and it is exact because the ring was written during
     the original full pass.
   - *Long answers (Vulkan).* An answer that gets long overwrites the window before the end of its prompt. Just before
     that, the ring is copied once to another lease (`SwaLeases::ring_for_prompt`), so that the same prompt, or one with
     another question at its end, still resumes. There is one copy at a time. It takes one lease, so one older sequence
     fewer is kept (none fewer with two leases); prompts of up to 512 tokens get none.
   - *No adoptable lease: no reuse.* The sequence takes a fresh lease and prefills from position 0. A
     "recompute only the last window" fallback was rejected: a sliding-window layer's keys at position `t`
     depend on earlier positions through every layer below it, so a tail recomputed from a truncated start does
     not reproduce the original keys (and the project's rule is identical output with and without the cache).
     The cost is that two prompts sharing only a long system prompt (no continuation) do not reuse it.
   - The radix tree and its page lifecycle are unchanged; shared global pages are never rewritten.
5. **Disk.** The paged disk KV cache addresses pages per layer, so it does not serve SWA-pool models. On Vulkan,
   `OCAK_KV_CACHE_FILE` keeps their longest finished conversation instead (`engine/kv_file.rs`, `engine/seq_file.rs`): its
   whole global pages, the whole ring of its lease, the tokens and one past the last position written to the ring. The
   first prompt after a load that `resume_at`, the adoption rule above, allows brings it back as radix pages and a retained
   lease, which the request then adopts. HIP does not have it.

## Memory (Q8 KV, 12 GB card)

| Model | Today | With pool |
| :--- | :--- | :--- |
| Gemma 4 12B | 193 KB/token, cap about 20.7k | about 9 KB/token global (128k = 1.2 GiB) + about 0.3 GiB ring per slot |
| Gemma 3 4B at 32k | 2.1 GiB | about 0.5 GiB |

## Verification

- Needle-in-a-haystack at 32k+ against the old layout (`OCAK_SWA_POOL=0`), text identical.
- Prefix hit tests: multi-turn continuation (adopted lease), shared system prompt (fallback), partial overlap.
- Multi-slot through the server, speculative verify / rollback near the ring margin.
- Vulkan first (Gemma 3 4B, Gemma 4 12B), then HIP.

## Risks

- A lease adopted at the wrong distance would read stale window keys silently: the adoption rule must be
  exact (tokens match, distance within the ring slack) and covered by a test that compares against a fresh
  prefill.
- Chunk size changes (HIP 512, Vulkan up to 2048) change `R`; `R` must be computed from the chunk the
  executor actually uses.
