//! VRAM LRU cache of routed experts for layers whose experts live in host memory (decode only).
//!
//! The expert tensors of a host-resident layer stay in host-visible memory; a small cache of `slots` experts per
//! layer lives in VRAM. For each layer use, `moe_cache_resolve` maps the routed expert ids to cache slots
//! (evicting least recently used ones) and `moe_cache_fill` copies the missing experts in; the ordinary expert
//! matmuls then read the cache through the slot ids. Output is identical to reading the host copy.

#[cfg(feature = "vulkan")]
use ocak_vk::{Buffer, Recorder, VkContext};
#[cfg(any(feature = "vulkan", feature = "hip"))]
use std::sync::Arc;

/// Running totals of a model's expert caches since load: lookups that hit, lookups that missed, and the expert bytes
/// the misses copied in from host memory (over PCIe on a discrete GPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheTotals {
    pub hits: u64,
    pub misses: u64,
    pub fill_bytes: u64,
}

impl CacheTotals {
    /// Adds one layer's (hits, misses) for experts of `expert_bytes`.
    pub fn add(&mut self, (hits, misses): (u64, u64), expert_bytes: u64) {
        self.hits += hits;
        self.misses += misses;
        self.fill_bytes += misses * expert_bytes;
    }

    /// Both together: a model split over several cards.
    pub fn plus(&self, o: &Self) -> Self {
        Self {
            hits: self.hits + o.hits,
            misses: self.misses + o.misses,
            fill_bytes: self.fill_bytes + o.fill_bytes,
        }
    }
}

/// Word offset of the (hits, misses) counters in a cache's state buffer (after the id map and the slot lists).
pub(crate) fn counter_offset(n_expert: usize, slots: u32) -> usize {
    (1 + n_expert + 2 * slots as usize) * 4
}

/// (hits, misses) read from a Vulkan cache state buffer.
#[cfg(feature = "vulkan")]
pub fn read_counters(ctx: &VkContext, state: &Buffer, n_expert: usize, slots: u32) -> (u64, u64) {
    let mut c = [0u32; 2];
    let _ = ctx.download(state, counter_offset(n_expert, slots) as u64, bytemuck::cast_slice_mut(&mut c));
    (c[0] as u64, c[1] as u64)
}

/// Most expert ids one `resolve` call can map for the decode-sized paths (tokens x experts used per token).
pub const MAX_IDS: usize = 32;
/// Most experts one layer's cache can hold (the size of the resolve shader's workgroup).
#[cfg(feature = "vulkan")]
pub const MAX_SLOTS: usize = 128;
/// Upper bound of one `resolve` call that the resolve shader supports (batched multi-slot decode: up to 16 tokens).
pub const MAX_IDS_LIMIT: usize = 128;

/// Whether a prompt batch of `rows` tokens copies all experts of a host-memory layer to VRAM first, instead of letting
/// the grouped matmuls read the ones it needs in place: the copy is a fixed cost that a short prompt does not earn back.
/// Both read the same bytes with the same kernels, so the output is identical.
///
/// `min_rows` is a length below the model family's break-even on an RX 6700 XT (`docs/PERFORMANCE.md`). It applies to
/// discrete AMD cards and to formats that read well in place there (Q5_K taken from Q4_K and Q6_K; IQ3_S does not);
/// anything else always copies. `OCAK_MOE_STAGE_MIN` sets the length on every card (`0`: always copy).
#[cfg(feature = "vulkan")]
pub(crate) fn copy_experts_first(ctx: &ocak_vk::VkContext, rows: u32, min_rows: u32, types: &[ocak_vk::WType]) -> bool {
    use ocak_vk::WType::*;
    let min = match std::env::var("OCAK_MOE_STAGE_MIN").ok().and_then(|v| v.parse().ok()) {
        Some(n) => n,
        None if ctx.vendor_id() == 0x1002 && !ctx.is_integrated() => min_rows,
        None => 0,
    };
    let in_place = |t| matches!(t, Q4_0 | Q4K | Q5K | Q6K | IQ4XS | MXFP4 | NVFP4 | IQ2XS);
    rows >= min || !types.iter().all(|&t| in_place(t))
}

/// Default cache sizes (experts of 128 per host-resident layer), the best total time for a 2k-token prompt with a
/// 400-token reply and for an 8k prompt with a 300-token reply in a sweep on a 12 GB RX 6700 XT (see
/// docs/CONFIGURATION.md): Inkling loses prefill speed past 24 (the prefill chunk shrinks), while Qwen3-MoE and
/// Gemma 4 MoE keep gaining decode speed up to about 32 for little prefill cost.
pub const TARGET_INKLING: usize = 24;
pub const TARGET_QWEN3_GEMMA4: usize = 32;
/// The same with 256 experts per layer (Qwen3.5-35B-A3B), as far as host memory allows: Ornith 35B decodes at 68 tok/s
/// with 32, 73 with 48 and 77 with 64.
#[cfg(feature = "vulkan")]
const TARGETS_256: [usize; 5] = [64, 56, 48, 40, 36];
/// With fewer than 256 experts per layer a cache holds at least the experts of this many tokens: MiniCPM5 MoE uses 16 of
/// 160, so the 32 that suit 8 used experts are only two tokens' worth.
#[cfg(feature = "vulkan")]
const TARGET_TOKENS: usize = 3;
/// Xing has 64 experts per layer (4 used), so less to gain and a smaller cache: decode 37.6 -> 40.6 tok/s at 16.
pub const TARGET_XING: usize = 16;

/// Chooses how many layers stay fully resident and how many experts each other layer caches, keeping the total
/// expert VRAM at `gpu_moe_limit` layers' worth. Returns (resident layers, cache slots per cached layer); no
/// cache (0 slots) when everything fits, when disabled with `OCAK_EXPERT_CACHE=0`, or when the cache would be
/// too small to help. `OCAK_EXPERT_CACHE=N` overrides the target cache size `default_target` (a per-model value,
/// see the `TARGET_*` constants); explicit values are capped at 3/8 of the experts, since a cache that big
/// leaves no layer resident and no VRAM headroom (a 64-of-128 target made the driver lose the device).
#[allow(clippy::too_many_arguments)]
pub fn plan(
    vulkan: bool,
    default_target: usize,
    n_layers: usize,
    resident_now: usize,
    n_expert: usize,
    n_used: usize,
    max_total: Option<usize>,
) -> (usize, usize) {
    let target = std::env::var("OCAK_EXPERT_CACHE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default_target);
    if !vulkan || resident_now >= n_layers || target == 0 || n_expert * 3 / 8 < n_used {
        return (resident_now, 0);
    }
    let target = target.clamp(n_used, n_expert * 3 / 8);
    // Leave about half a layer of headroom: the cache buffers and their state cost a little more than the
    // resident layers they replace. When more headroom lets the batched prefill use a bigger chunk (`max_total`
    // is the most expert slots that still leave room for it), take that, unless it costs too much cache.
    let default_total = (resident_now * n_expert).saturating_sub(n_expert / 2);
    let total = match max_total {
        Some(m) if m < default_total && m * 4 >= resident_now * n_expert * 3 => m,
        _ => default_total,
    };
    // Largest R with (total - R * n_expert) / (n_layers - R) >= target.
    let r = total.saturating_sub(n_layers * target) / (n_expert - target);
    let r = r.min(resident_now);
    let slots = ((total - r * n_expert) / (n_layers - r)).min(n_expert - 1);
    if slots < n_used {
        return (resident_now, 0);
    }
    (r, slots)
}

/// Host memory that has to be left free next to the experts of a draft head.
pub const HEAD_HOST_MARGIN: u64 = 1 << 30;

/// `plan` for the generic Vulkan executor. `layer_bytes`: the experts of each layer, the last layers go to host memory;
/// `free_host`: what is left of that; `head_bytes`: the experts of a draft head, which go there later (`HEAD_HOST_MARGIN`).
#[cfg(feature = "vulkan")]
pub fn plan_for_host(
    resident_now: usize,
    m: &crate::config::MoeConfig,
    layer_bytes: &[u64],
    head_bytes: u64,
    free_host: u64,
) -> (usize, usize) {
    let with = |target| plan(true, target, layer_bytes.len(), resident_now, m.n_expert, m.n_used, None);
    let smallest = with(TARGET_QWEN3_GEMMA4);
    // A bigger cache moves more layers to host memory. Running out of it loses the device, so some is left for other
    // programs and what the driver evicts from VRAM.
    let reserve = crate::gpu_mem::host_reserve(1536);
    let fits = |&(resident, _): &(usize, usize), reserve: u64| layer_bytes[resident..].iter().sum::<u64>() + reserve <= free_host;
    // A draft head is worth more than a bigger cache, so its room comes first, unless even the smallest cache leaves none.
    // The model's other host buffers (about 250 MiB) are allocated between this plan and the head.
    let with_head = reserve.max(head_bytes + HEAD_HOST_MARGIN + (384 << 20));
    let reserve = if head_bytes > 0 && fits(&smallest, with_head) {
        with_head
    } else {
        reserve
    };
    TARGETS_256
        .into_iter()
        .filter(|_| m.n_expert >= 256)
        .chain(Some(TARGET_TOKENS * m.n_used).filter(|&t| m.n_expert < 256 && t > TARGET_QWEN3_GEMMA4))
        .map(with)
        .find(|p| fits(p, reserve))
        .unwrap_or(smallest)
}

#[cfg(feature = "vulkan")]
/// Cache state and slot storage of one layer: one buffer per expert tensor, stacked by slot.
pub struct ExpertCache {
    pub bufs: Vec<Buffer>,
    /// Persistent host-mapped pointers for `bufs` on UMA zero-copy disk caches (empty on discrete GPUs).
    mapped: Vec<*mut u8>,
    pub state: Buffer,
    pub slots: u32,
}

#[cfg(feature = "vulkan")]
// SAFETY: `mapped` pointers live for the lifetime of `bufs` (which own the Vulkan memory) and are only written
// by `DiskIo::fill` after `rec.flush()` ensures the GPU is idle on those slots.
unsafe impl Send for ExpertCache {}
#[cfg(feature = "vulkan")]
unsafe impl Sync for ExpertCache {}

#[cfg(feature = "vulkan")]
impl ExpertCache {
    /// `slice_bytes[i]` is the per-expert size of tensor `i` (a multiple of 16). At most `MAX_SLOTS` of `slots` are used.
    /// None when VRAM runs out.
    pub fn new(ctx: &Arc<VkContext>, slice_bytes: &[u64], n_expert: usize, slots: usize) -> Option<Self> {
        let slots = slots.min(MAX_SLOTS);
        if slice_bytes.iter().any(|b| b % 16 != 0) {
            return None;
        }
        let bufs = slice_bytes
            .iter()
            .map(|&b| ctx.create_device_buffer(b * slots as u64).ok())
            .collect::<Option<Vec<_>>>()?;
        let words = 1 + n_expert + 2 * slots + 2;
        let state = ctx.create_device_buffer((words * 4) as u64).ok()?;
        ctx.upload(&state, 0, &vec![0u8; words * 4]).ok()?;
        Some(Self {
            bufs,
            mapped: Vec::new(),
            state,
            slots: slots as u32,
        })
    }

    /// Like `new`, allocating host-visible cached UMA buffers mapped for direct CPU/NVMe fills without a GPU copy.
    pub fn new_uma_mapped(ctx: &Arc<VkContext>, slice_bytes: &[u64], n_expert: usize, slots: usize) -> Option<Self> {
        let slots = slots.min(MAX_SLOTS);
        if slice_bytes.iter().any(|b| b % 16 != 0) {
            return None;
        }
        let mut bufs = Vec::with_capacity(slice_bytes.len());
        let mut mapped = Vec::with_capacity(slice_bytes.len());
        for &b in slice_bytes {
            let (buf, ptr) = ctx.create_uma_mapped_buffer(b * slots as u64).ok()?;
            bufs.push(buf);
            mapped.push(ptr);
        }
        let words = 1 + n_expert + 2 * slots + 2;
        let state = ctx.create_device_buffer((words * 4) as u64).ok()?;
        ctx.upload(&state, 0, &vec![0u8; words * 4]).ok()?;
        Some(Self {
            bufs,
            mapped,
            state,
            slots: slots as u32,
        })
    }

    /// True when `bufs` are persistently host-mapped for zero-copy UMA disk fills.
    pub fn is_mapped(&self) -> bool {
        !self.mapped.is_empty() && self.mapped.len() == self.bufs.len()
    }

    /// Copies one expert's tensor slices directly from `src` (packed contiguously in `slices` order) into slot `at`
    /// of this UMA-mapped cache on the CPU, skipping any GPU transfer command.
    pub fn write_mapped_slot(&self, at: usize, src: &[u8], slices: &[u64]) {
        debug_assert!(self.is_mapped() && at < self.slots as usize && slices.len() == self.mapped.len());
        let mut off = 0usize;
        for (k, &s) in slices.iter().enumerate() {
            let len = s as usize;
            let dst_off = at * len;
            debug_assert!(off + len <= src.len() && (dst_off + len) as u64 <= self.bufs[k].size());
            // SAFETY: caller flushed GPU work before writing this slot; bounds checked above.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(off), self.mapped[k].add(dst_off), len);
            }
            off += len;
        }
    }

    /// Running (hits, misses) of this layer's lookups (diagnostics; reads the GPU state).
    pub fn stats(&self, ctx: &Arc<VkContext>, n_expert: usize) -> (u64, u64) {
        read_counters(ctx, &self.state, n_expert, self.slots)
    }

    /// Bytes of one cached expert (all its tensors).
    pub fn expert_bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.size()).sum::<u64>() / self.slots.max(1) as u64
    }

    /// Adds this layer's counters to `t`.
    pub fn add_to(&self, t: &mut CacheTotals, ctx: &Arc<VkContext>, n_expert: usize) {
        t.add(self.stats(ctx, n_expert), self.expert_bytes());
    }

    /// Records the lookup and copies for `count` routed ids (`ids`): afterwards `slot_ids` holds each id's slot and
    /// `self.bufs[i]` holds the id's slice of tensor `i`. `srcs[i]` is the full stacked tensor in host memory.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        rec: &mut Recorder<'_>,
        ids: &Buffer,
        slot_ids: &Buffer,
        misses: &Buffer,
        count: u32,
        n_expert: u32,
        srcs: &[&Buffer],
        slice_bytes: &[u64],
    ) {
        self.record_with(rec, ids, slot_ids, misses, count, n_expert, srcs, slice_bytes, |_| {});
    }

    /// `record`, calling `mid` right after the lookup's barrier so independent work can share the copies' phase.
    #[allow(clippy::too_many_arguments)]
    pub fn record_with(
        &self,
        rec: &mut Recorder<'_>,
        ids: &Buffer,
        slot_ids: &Buffer,
        misses: &Buffer,
        count: u32,
        n_expert: u32,
        srcs: &[&Buffer],
        slice_bytes: &[u64],
        mid: impl FnOnce(&mut Recorder<'_>),
    ) {
        self.record_head(rec, ids, slot_ids, misses, count, n_expert, srcs, slice_bytes, srcs.len(), mid);
        // (no tail left to overlap)
    }

    /// Like `record_with`, but only tensors `0..first` are copied before the closing barrier; the caller launches
    /// `fill_from(.., first)` for the rest in the phase of work that does not need them yet (and must put a barrier
    /// before their first use).
    #[allow(clippy::too_many_arguments)]
    pub fn record_head(
        &self,
        rec: &mut Recorder<'_>,
        ids: &Buffer,
        slot_ids: &Buffer,
        misses: &Buffer,
        count: u32,
        n_expert: u32,
        srcs: &[&Buffer],
        slice_bytes: &[u64],
        first: usize,
        mid: impl FnOnce(&mut Recorder<'_>),
    ) {
        debug_assert!(count as usize <= MAX_IDS_LIMIT && srcs.len() == self.bufs.len() && first <= srcs.len());
        rec.moe_cache_resolve(ids, &self.state, slot_ids, misses, count, n_expert, self.slots);
        rec.barrier();
        mid(rec);
        self.fill_range(rec, misses, count, srcs, slice_bytes, 0, first);
        rec.barrier();
    }

    /// `record` for the `count` ids at `ids[id_off..]`: their slots go to the same indices of `slot_ids`. Lets a
    /// batch whose ids exceed one lookup (or the cache) run in groups, each group's experts used before the next
    /// lookup may evict them.
    #[allow(clippy::too_many_arguments)]
    pub fn record_at(
        &self,
        rec: &mut Recorder<'_>,
        ids: &Buffer,
        id_off: u32,
        slot_ids: &Buffer,
        misses: &Buffer,
        count: u32,
        n_expert: u32,
        srcs: &[&Buffer],
        slice_bytes: &[u64],
    ) {
        debug_assert!(count as usize <= MAX_IDS_LIMIT && srcs.len() == self.bufs.len());
        rec.moe_cache_resolve_at(ids, id_off, &self.state, slot_ids, misses, count, n_expert, self.slots);
        rec.barrier();
        self.fill_range(rec, misses, count, srcs, slice_bytes, 0, srcs.len());
        rec.barrier();
    }

    /// Tokens per lookup group for a batch of `n_used` ids per token (at least 1: `slots >= n_used` always holds).
    pub fn group_tokens(&self, n_used: u32) -> u32 {
        (MAX_IDS as u32).min(self.slots) / n_used.max(1)
    }

    /// Copies the missing experts of tensors `from..` (no barrier).
    pub fn fill_from(&self, rec: &mut Recorder<'_>, misses: &Buffer, count: u32, srcs: &[&Buffer], slice_bytes: &[u64], from: usize) {
        self.fill_range(rec, misses, count, srcs, slice_bytes, from, srcs.len());
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_range(
        &self,
        rec: &mut Recorder<'_>,
        misses: &Buffer,
        count: u32,
        srcs: &[&Buffer],
        slice_bytes: &[u64],
        from: usize,
        to: usize,
    ) {
        // The fill shader copies two tensors per dispatch.
        for i in (from..to).step_by(2) {
            let v0 = (slice_bytes[i] / 16) as u32;
            let (s1, b1, v1) = match srcs.get(i + 1).filter(|_| i + 1 < to) {
                Some(&s1) => (s1, &self.bufs[i + 1], (slice_bytes[i + 1] / 16) as u32),
                None => (srcs[i], &self.bufs[i], 0),
            };
            rec.moe_cache_fill(misses, srcs[i], &self.bufs[i], s1, b1, v0, v1, count);
        }
    }
}

/// The same cache for the HIP executors (Xing, Inkling): buffers and LRU state on the device, lookups and copies
/// launched on the executor's stream.
#[cfg(feature = "hip")]
pub struct HipExpertCache {
    pub bufs: Vec<ocak_hip::HipBuffer>,
    pub state: ocak_hip::HipBuffer,
    pub slots: u32,
}

#[cfg(feature = "hip")]
impl HipExpertCache {
    /// Adds this layer's (hits, misses) and fill bytes to `t` (reads the GPU state).
    pub fn add_to(&self, t: &mut CacheTotals, n_expert: usize) {
        let mut c = [0u32; 2];
        if self
            .state
            .download_at(counter_offset(n_expert, self.slots), bytemuck::cast_slice_mut(&mut c))
            .is_ok()
        {
            let bytes = self.bufs.iter().map(|b| b.size() as u64).sum::<u64>() / self.slots.max(1) as u64;
            t.add((c[0] as u64, c[1] as u64), bytes);
        }
    }

    /// `slice_bytes[i]` is the per-expert size of tensor `i` (a multiple of 16). None when VRAM runs out.
    pub fn new(ctx: &Arc<ocak_hip::HipContext>, slice_bytes: &[u64], n_expert: usize, slots: usize) -> Option<Self> {
        if slice_bytes.iter().any(|b| b % 16 != 0) {
            return None;
        }
        let bufs = slice_bytes
            .iter()
            .map(|&b| ctx.alloc_buffer(b as usize * slots).ok())
            .collect::<Option<Vec<_>>>()?;
        let state = ctx.alloc_buffer((1 + n_expert + 2 * slots + 2) * 4).ok()?;
        state.zero().ok()?;
        Some(Self {
            bufs,
            state,
            slots: slots as u32,
        })
    }

    /// Like `new`, but carves the per-expert slot buffers out of a shared arena at `offset` instead of
    /// allocating them: the caller keeps the arena alive (the carved views `Arc::clone` its allocation, so
    /// they outlive the arena handle) and guarantees every carve stays inside `arena.size()`. Only the
    /// small LRU state buffer is allocated separately. Returns None when a carve would exceed the arena.
    pub fn new_in_arena(
        ctx: &Arc<ocak_hip::HipContext>,
        arena: &ocak_hip::HipBuffer,
        offset: usize,
        slice_bytes: &[u64],
        n_expert: usize,
        slots: usize,
    ) -> Option<Self> {
        if slice_bytes.iter().any(|b| b % 16 != 0) {
            return None;
        }
        let mut cur = offset;
        let mut bufs = Vec::with_capacity(slice_bytes.len());
        for &b in slice_bytes {
            let bytes = b as usize * slots;
            if cur.checked_add(bytes).is_none_or(|end| end > arena.size()) {
                return None;
            }
            bufs.push(arena.sub_buffer(cur, bytes).ok()?);
            cur += bytes;
        }
        let state = ctx.alloc_buffer((1 + n_expert + 2 * slots + 2) * 4).ok()?;
        state.zero().ok()?;
        Some(Self {
            bufs,
            state,
            slots: slots as u32,
        })
    }

    /// Records the lookup and copies for `count` routed ids (`ids`) on `stream`: afterwards `slot_ids` holds each
    /// id's slot and `self.bufs[i]` holds the id's slice of tensor `i` (`srcs[i]` is the full host-resident tensor).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        stream: &ocak_hip::HipStream,
        moe: &ocak_hip::HipMoeOps,
        ids: &ocak_hip::HipBuffer,
        slot_ids: &ocak_hip::HipBuffer,
        misses: &ocak_hip::HipBuffer,
        count: u32,
        n_expert: u32,
        srcs: &[&ocak_hip::HipBuffer],
        slice_bytes: &[u64],
    ) -> Result<(), ocak_hip::HipError> {
        moe.moe_cache_resolve(stream, ids, &self.state, slot_ids, misses, count, n_expert, self.slots)?;
        for i in (0..srcs.len()).step_by(2) {
            let v0 = (slice_bytes[i] / 16) as u32;
            let (s1, b1, v1) = match srcs.get(i + 1) {
                Some(&s1) => (s1, &self.bufs[i + 1], (slice_bytes[i + 1] / 16) as u32),
                None => (srcs[i], &self.bufs[i], 0),
            };
            moe.moe_cache_fill(stream, misses, srcs[i], &self.bufs[i], s1, b1, v0, v1, count)?;
        }
        Ok(())
    }

    /// Tokens per lookup group for a batch of `n_used` ids per token (at least 1: `slots >= n_used` always holds).
    pub fn group_tokens(&self, n_used: u32) -> u32 {
        (MAX_IDS as u32).min(self.slots) / n_used.max(1)
    }

    /// Resolves ids to cache slots without copying weights yet; pairs with `fill_tensors`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_at(
        &self,
        stream: &ocak_hip::HipStream,
        moe: &ocak_hip::HipMoeOps,
        ids: &ocak_hip::HipBuffer,
        id_off: u32,
        slot_ids: &ocak_hip::HipBuffer,
        misses: &ocak_hip::HipBuffer,
        count: u32,
        n_expert: u32,
    ) -> Result<(), ocak_hip::HipError> {
        let off_bytes = id_off as usize * 4;
        let len_bytes = count as usize * 4;
        let ids_sub = ids.sub_buffer(off_bytes, len_bytes)?;
        let slots_sub = slot_ids.sub_buffer(off_bytes, len_bytes)?;
        moe.moe_cache_resolve(stream, &ids_sub, &self.state, &slots_sub, misses, count, n_expert, self.slots)
    }

    /// Copies missing experts for tensors `from..to` (no barrier); lets callers overlap gate/up and down fills.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_tensors(
        &self,
        stream: &ocak_hip::HipStream,
        moe: &ocak_hip::HipMoeOps,
        misses: &ocak_hip::HipBuffer,
        count: u32,
        srcs: &[&ocak_hip::HipBuffer],
        slice_bytes: &[u64],
        from: usize,
        to: usize,
    ) -> Result<(), ocak_hip::HipError> {
        let to = to.min(srcs.len());
        for i in (from..to).step_by(2) {
            let v0 = (slice_bytes[i] / 16) as u32;
            let (s1, b1, v1) = match srcs.get(i + 1).filter(|_| i + 1 < to) {
                Some(&s1) => (s1, &self.bufs[i + 1], (slice_bytes[i + 1] / 16) as u32),
                None => (srcs[i], &self.bufs[i], 0),
            };
            moe.moe_cache_fill(stream, misses, srcs[i], &self.bufs[i], s1, b1, v0, v1, count)?;
        }
        Ok(())
    }

    /// Like `record`, reading/writing ids from element offset `id_off` (when a multi-token batch needs more
    /// than `MAX_IDS` slot assignments and runs in smaller token groups).
    #[allow(clippy::too_many_arguments)]
    pub fn record_at(
        &self,
        stream: &ocak_hip::HipStream,
        moe: &ocak_hip::HipMoeOps,
        ids: &ocak_hip::HipBuffer,
        id_off: u32,
        slot_ids: &ocak_hip::HipBuffer,
        misses: &ocak_hip::HipBuffer,
        count: u32,
        n_expert: u32,
        srcs: &[&ocak_hip::HipBuffer],
        slice_bytes: &[u64],
    ) -> Result<(), ocak_hip::HipError> {
        let off_bytes = id_off as usize * 4;
        let len_bytes = count as usize * 4;
        let ids_sub = ids.sub_buffer(off_bytes, len_bytes)?;
        let slots_sub = slot_ids.sub_buffer(off_bytes, len_bytes)?;
        self.record(stream, moe, &ids_sub, &slots_sub, misses, count, n_expert, srcs, slice_bytes)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn plan_keeps_total_vram() {
        // Inkling 2 Mini at 12 layers resident: the cache never grows past the VRAM those layers used.
        std::env::remove_var("OCAK_EXPERT_CACHE");
        let (r, slots) = super::plan(true, super::TARGET_INKLING, 24, 12, 128, 8, None);
        assert!(r < 12 && (8..128).contains(&slots));
        assert!(r * 128 + (24 - r) * slots <= 12 * 128);
        // Qwen3-30B-A3B at 24 of 48 layers resident.
        // An oversized explicit target is capped.
        std::env::set_var("OCAK_EXPERT_CACHE", "64");
        let (r, slots) = super::plan(true, 24, 48, 24, 128, 8, None);
        assert!(r > 0 && slots <= 48 + 8, "{r} {slots}");
        std::env::remove_var("OCAK_EXPERT_CACHE");
        let (r, slots) = super::plan(true, super::TARGET_QWEN3_GEMMA4, 48, 24, 128, 8, None);
        assert!(r < 24 && slots >= 16 && r * 128 + (48 - r) * slots <= 24 * 128);
        // 256 experts: a bigger cache while host memory lasts, else as before.
        #[cfg(feature = "vulkan")]
        {
            let mut m = crate::config::MoeConfig {
                n_expert: 256,
                n_used: 8,
                n_ff_exp: 512,
                scale: 1.0,
                gemma4: false,
                sigmoid: false,
                norm_weights: true,
                leading_dense: 0,
                n_ff_shexp: 512,
                bias_on_logit: false,
            };
            let run = |m: &_, gb: u64| super::plan_for_host(16, m, &[450 << 20; 40], 0, gb << 30);
            let (big, mid, small) = (run(&m, 32), run(&m, 16), run(&m, 8));
            assert!(big.1 >= 64 && (40..64).contains(&mid.1) && (32..40).contains(&small.1));
            assert_eq!(small, super::plan(true, super::TARGET_QWEN3_GEMMA4, 40, 16, 256, 8, None));
            // A draft head takes its room before the cache grows.
            let with_head = super::plan_for_host(16, &m, &[450 << 20; 40], 2 << 30, 16 << 30);
            assert!(with_head.0 > mid.0 && with_head.1 < mid.1);
            // Without room for it at any cache size it changes nothing.
            assert_eq!(super::plan_for_host(16, &m, &[450 << 20; 40], 8 << 30, 16 << 30), mid);
            m.n_expert = 128;
            assert_eq!(run(&m, 32), super::plan(true, super::TARGET_QWEN3_GEMMA4, 40, 16, 128, 8, None));
            // MiniCPM5 MoE uses 16 experts per token: a cache for three tokens while host memory lasts, else as before.
            (m.n_expert, m.n_used) = (160, 16);
            assert_eq!(run(&m, 32), super::plan(true, 48, 40, 16, 160, 16, None));
            assert_eq!(run(&m, 8), super::plan(true, super::TARGET_QWEN3_GEMMA4, 40, 16, 160, 16, None));
        }
        // Everything resident, or not Vulkan: no cache.
        assert_eq!(super::plan(true, 24, 24, 24, 128, 8, None), (24, 0));
        assert_eq!(super::plan(false, 24, 24, 12, 128, 8, None), (12, 0));
    }
}
