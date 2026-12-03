# SWA KV pool (Gemma 3 / Gemma 4)

Status: design, not implemented. Decisions: sliding-window prefix reuse via retained ring leases with a
recompute fallback; Vulkan first, default on, `OCAK_SWA_POOL=0` as the escape hatch; HIP follows with the
same plumbing.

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
   `n_leases * R` pages, `R = ceil((W + prefill_chunk) / 16) + 1` (about 97 pages for W = 1024 and 512-token
   chunks; the chunk must fit because a prefill chunk writes its keys before attending).
2. **Ring lease per sequence.** A sequence or slot owns one lease (a block of `R` SWA pages). Its SWA page
   table maps logical page `p` to `lease * R + (p mod R)`. The executor synthesizes the table from the lease
   id; the engine sets the lease through a setter (like `set_rope_delta`), and `SlotStep` carries a
   `swa_lease`.
3. **Executors.** `VkExec` / `HipExec` allocate per-layer KV with the smaller page count for SWA layers,
   upload the second table next to the first, and dispatch SWA layers with it. Gemma 4 layers that reuse
   another layer's KV use the source layer's table.
4. **Prefix reuse.**
   - *Retained leases.* A finished sequence keeps its lease in a small LRU (2 spare leases beyond the active
     slots) with its evaluated token list. A new request that shares a prefix `k` with a retained entry
     adopts the lease when `k` is within `R - W/16 - 1` pages (about 512 tokens) of the entry's end: the ring
     still holds `[k - W, k)`, so prefill continues from `k`. This is the multi-turn chat case.
   - *Fallback (recompute).* Otherwise take a fresh lease, resume at `max(0, k - (W + 16))` rounded to a page,
     give the sequence fresh private global pages for the re-prefilled tail, and re-prefill the window tail.
     Costs about 1k tokens of prefill per hit and gains nothing for prefixes shorter than the window.
   - The radix tree and its page lifecycle are unchanged; shared global pages are never rewritten.
5. **Out of scope first cut.** Disk KV cache for SWA-pool models (it addresses pages per layer): disabled for
   them, as it already is for mixed-geometry models.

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
