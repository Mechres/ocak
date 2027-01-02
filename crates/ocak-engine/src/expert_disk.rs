//! Experts read from the model file while the model runs (`OCAK_EXPERT_DISK_CACHE`), for MoE models larger than VRAM and RAM
//! together. The file is only read, never written.
//!
//! A layer without room in VRAM keeps no copy in host memory either: its VRAM cache (`expert_cache`) is filled from
//! `DiskExpertStore`, which keeps recently used experts in RAM and reads the others from the file. Single tokens and small
//! batches look their experts up in the cache; prompt batches put them into the staging buffers of the grouped matmuls.
//! The kernels and the bytes they read are those of experts in host memory, so the output is the same.
//!
//! The CPU has to know the routed experts before it can read them, so a disk layer cuts the recording in two
//! (`Recorder::flush`): the first part runs to the end before the second one is recorded.

use crate::disk_expert_store::{DiskExpertStore, PrefillPrefetcher, RamBudgetPolicy, StrippedExpertManifest};
use crate::exec::EngineError;
use crate::expert_cache::{ExpertCache, MAX_IDS, MAX_SLOTS};
use crate::vk_exec::{PREFILL_BATCH_DISK, PREFILL_BATCH_MOE};
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, Recorder, SharedBuffer, VkContext};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

/// Prompt batches from this size on read whole layers, one ahead of the GPU; smaller ones only the experts they use.
const WHOLE_LAYER_ROWS: u32 = 512;

/// When to read experts from the file.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum DiskMode {
    Off,
    /// Not set: only when they are larger than the whole RAM, which could not work otherwise.
    Unset,
    /// When they do not fit in the host memory that is free.
    Auto,
    Force,
}

impl DiskMode {
    pub(crate) fn from_env() -> Self {
        match std::env::var("OCAK_EXPERT_DISK_CACHE").as_deref() {
            Ok("auto") => Self::Auto,
            Ok("1" | "on" | "true" | "force") => Self::Force,
            Ok(_) => Self::Off,
            Err(_) => Self::Unset,
        }
    }

    /// `needed`: the experts for host memory, `free`: what is free there with some left for others, `ram`: all of the RAM
    /// (0 if unknown).
    pub(crate) fn wants(self, needed: u64, free: u64, ram: u64) -> bool {
        match self {
            Self::Off => false,
            Self::Unset => ram > 0 && needed > ram,
            Self::Auto => needed > free,
            Self::Force => true,
        }
    }
}

/// How many of `n_layers` layers stay in VRAM and how many experts the others cache, in the room of `resident_now` layers.
/// Reading an expert costs far more than copying it from host memory, so the caches get as much as they can use. None if
/// they could not hold the experts of one token. `batch`: the experts that make room for the largest prompt batches, each of
/// which reads the whole file once.
pub(crate) fn plan(n_layers: usize, resident_now: usize, n_expert: usize, n_used: usize, batch: usize) -> Option<(usize, usize)> {
    let most = (n_expert * 3 / 8).min(MAX_SLOTS);
    let total = (resident_now * n_expert).saturating_sub(n_expert / 2 + batch);
    let (resident, slots) = crate::expert_cache::plan(true, most, n_layers, resident_now, n_expert, n_used, Some(total));
    (slots >= n_used && n_used <= MAX_IDS).then_some((resident, slots.min(MAX_SLOTS)))
}

/// Largest prompt batch of a MoE model with `in_host` bytes of experts outside VRAM. Known before loading, for the
/// sliding-window rings, which must hold a whole batch; where disk mode then turns out impossible they are only larger.
pub(crate) fn largest_batch(in_host: u64) -> usize {
    let ram = ocak_sysfs::amdgpu::host_memory();
    let free = ram.available_bytes.saturating_sub(crate::gpu_mem::host_reserve(1536));
    if in_host > 0 && DiskMode::from_env().wants(in_host, free, ram.total_bytes) {
        PREFILL_BATCH_DISK
    } else {
        PREFILL_BATCH_MOE
    }
}

pub(crate) struct DiskIo {
    store: DiskExpertStore,
    /// The layers read from the file, in order.
    layers: Vec<usize>,
    /// Experts on their way to VRAM: `cap` records of `stride` bytes.
    stage: SharedBuffer,
    cap: usize,
    stride: usize,
    /// What the CPU reads back: the cache's misses, or the number of rows per expert.
    back: SharedBuffer,
    /// Whole layers read ahead for a prompt batch, and the layers still to come from it.
    ahead: Option<PrefillPrefetcher>,
    due: VecDeque<usize>,
    /// How many experts of each layer a prompt leaves in RAM.
    keep: usize,
}

impl DiskIo {
    /// The store for the experts of `layers`, all those outside VRAM, if they are to be read from the file. `can`: the model
    /// has room for the caches and the staging buffers. The other arguments as for `new`.
    pub(crate) fn open(
        ctx: &Arc<VkContext>,
        g: &GgufFile,
        sizes: (usize, usize, usize),
        name: &dyn Fn(usize, &str) -> String,
        tensors: &[&str],
        layers: &[usize],
        can: bool,
    ) -> Result<Option<Self>, EngineError> {
        let all = layers
            .iter()
            .flat_map(|&i| tensors.iter().filter_map(move |s| g.tensor(&name(i, s))));
        let all: Vec<&ocak_gguf::TensorInfo> = all.collect();
        let in_host: u64 = all.iter().map(|t| t.n_bytes).sum();
        let free = crate::gpu_mem::free_host_visible(ctx).saturating_sub(crate::gpu_mem::host_reserve(1536));
        let ram = ocak_sysfs::amdgpu::host_memory().total_bytes;
        let mode = DiskMode::from_env();
        let uma_wants = ctx.is_integrated() && mode != DiskMode::Off && in_host > 0;
        if in_host == 0 || (!uma_wants && (ctx.is_integrated() || !mode.wants(in_host, free, ram))) {
            return Ok(None);
        }
        let grouped = |t: &&ocak_gguf::TensorInfo| {
            ocak_vk::WType::from_ggml(t.ty).is_ok_and(ocak_vk::has_tiled_qmm)
                && t.ne[0].is_multiple_of(32)
                && (t.n_bytes / t.ne[2].max(1)).is_multiple_of(16)
        };
        if !can || !all.iter().all(grouped) || !ctx.try_begin().is_ok_and(|r| r.can_split()) {
            eprintln!("ocak: expert disk mode is not possible here (too little free VRAM, or the driver)");
            return Ok(None);
        }
        Self::new(ctx, g, sizes, name, tensors, layers, 0..0, None).map(Some)
    }

    /// `tensors`: a layer's expert tensors (two or three), which `name` turns into the names in the file; `layers`: the layers
    /// to read from the file; `n_used`, `n_expert`: experts per token and the most of any layer.
    /// When `split` is `Some`, reads experts exclusively from the verified companion `.ocak-exp` sidecar (activating
    /// all MoE layers in `all_layers` so VRAM-resident layers can also be loaded straight from the sidecar while only
    /// counting `layers` toward the direct-I/O RAM budget).
    pub(crate) fn new(
        ctx: &Arc<VkContext>,
        g: &GgufFile,
        (n_layer, n_used, n_expert): (usize, usize, usize),
        name: &dyn Fn(usize, &str) -> String,
        tensors: &[&str],
        layers: &[usize],
        all_layers: Range<usize>,
        split: Option<&StrippedExpertManifest>,
    ) -> Result<Self, EngineError> {
        let mut policy = DiskExpertStore::configured_policy();
        if ctx.is_integrated() && std::env::var_os("OCAK_EXPERT_RAM_MB").is_none() {
            // On UMA, L1 `ExpertCache` is already in system RAM; disable the redundant L2 RAM LRU copy
            // so 100% of available RAM serves zero-copy GPU-readable L1 slots without double-buffering.
            policy = RamBudgetPolicy::fixed(0);
        } else if std::env::var_os("OCAK_EXPERT_RAM_MAX_MB").is_none() {
            policy = with_free_ram(policy, ocak_sysfs::amdgpu::own_memory().available_bytes);
        }
        let mut stride = 0;
        let (store, disk_layers) = if let Some(manifest) = split {
            let mut active = vec![false; n_layer];
            let mut on_disk = vec![false; n_layer];
            let mut disk_layers = Vec::new();
            for i in all_layers {
                let first_name = name(i, tensors[0]);
                if manifest.tensor(&first_name).is_none() {
                    continue;
                }
                active[i] = true;
                if layers.contains(&i) {
                    on_disk[i] = true;
                    disk_layers.push(i);
                    let sum: usize = tensors
                        .iter()
                        .map(|n| {
                            manifest
                                .tensor(&name(i, n))
                                .ok_or_else(|| EngineError::Unsupported(format!("missing blk.{i}.{n} in split manifest")))
                                .map(|tm| tm.slice_bytes() as usize)
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .into_iter()
                        .sum();
                    stride = stride.max(sum);
                }
            }
            let store = DiskExpertStore::from_split_sidecar(manifest, &active, &on_disk, policy)?;
            (store, disk_layers)
        } else {
            let named = |i: usize, n: &str| g.tensor(&name(i, n));
            let disk_layers: Vec<usize> = layers.iter().copied().filter(|&i| named(i, tensors[0]).is_some()).collect();
            let mut threes = vec![None; n_layer];
            let mut pairs = vec![None; n_layer];
            for &i in &disk_layers {
                let ts = tensors
                    .iter()
                    .map(|n| named(i, n).ok_or_else(|| EngineError::Unsupported(format!("missing blk.{i}.{n}"))))
                    .collect::<Result<Vec<_>, _>>()?;
                stride = stride.max(ts.iter().map(|t| t.n_bytes as usize / t.ne[2].max(1) as usize).sum::<usize>());
                match ts[..] {
                    [a, b, c] => threes[i] = Some([a, b, c]),
                    [a, b] => pairs[i] = Some([a, b]),
                    _ => unreachable!("two or three expert tensors"),
                }
            }
            let store = if tensors.len() == 3 {
                DiskExpertStore::from_gguf_with_policy(g, &threes, policy)?
            } else {
                DiskExpertStore::from_gguf_pairs_with_policy(g, &pairs, policy)?
            };
            (store, disk_layers)
        };
        let raw_stride = stride;
        // Align each staging slot to 4 KiB when a 4K-aligned `.ocak-exp` sidecar is active so
        // `DiskExpertStore::fetch_experts_batch` hits the zero-copy direct-I/O DMA path even on
        // architectures whose raw expert record is not a multiple of 4 KiB (such as gpt-oss MXFP4).
        if store.has_sidecar() && stride > 0 {
            stride = stride.next_multiple_of(4096);
        }
        let cap = (2 * n_used).clamp(8, MAX_IDS);
        let shared = |bytes: usize| {
            ctx.create_shared_buffer(bytes as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        let keep = policy.max_bytes as usize / raw_stride.max(1) / disk_layers.len().max(1);
        eprintln!(
            "ocak: expert disk mode: {} layers read from {}, up to {} MiB of RAM for recently used experts ({})",
            disk_layers.len(),
            if store.is_split_backbone() {
                "the expert sidecar"
            } else {
                "the model file"
            },
            policy.max_bytes >> 20,
            if store.is_direct_io() { "direct reads" } else { "page cache" },
        );
        Ok(Self {
            store,
            layers: disk_layers,
            stage: shared(cap * stride)?,
            cap,
            stride,
            back: shared(4 * (1 + 2 * MAX_IDS).max(n_expert))?,
            ahead: None,
            due: VecDeque::new(),
            keep,
        })
    }

    pub(crate) fn read_sidecar_layer_tensors(&self, il: usize) -> Result<Vec<Vec<u8>>, EngineError> {
        self.store.read_sidecar_layer_tensors(il)
    }

    pub(crate) fn adapt_memory(&mut self) {
        self.store.adapt_memory(false);
    }

    /// Copies expert `e` from record `j` of the stage to place `at` of each of `dst`.
    fn copies<'b>(
        &'b self,
        j: usize,
        at: usize,
        dst: &[&'b Buffer],
        slices: &[u64],
        out: &mut Vec<(&'b Buffer, u64, &'b Buffer, u64, u64)>,
    ) {
        let mut off = (j * self.stride) as u64;
        for (&d, &s) in dst.iter().zip(slices) {
            out.push((&*self.stage.buf, off, d, at as u64 * s, s));
            off += s;
        }
    }

    /// Brings `experts` (id, place) of layer `li` into `dst`. Everything recorded before must have run.
    fn load(
        &mut self,
        rec: &mut Recorder<'_>,
        li: usize,
        experts: &[(usize, usize)],
        dst: &[&Buffer],
        slices: &[u64],
    ) -> Result<(), EngineError> {
        for (n, part) in experts.chunks(self.cap).enumerate() {
            if n > 0 {
                rec.flush().map_err(be)?; // the stage is free again
            }
            let ids: Vec<usize> = part.iter().map(|p| p.0).collect();
            self.store.fetch_experts_batch(li, &ids, self.stage.bytes_mut(), self.stride)?;
            let mut copies = Vec::with_capacity(part.len() * slices.len());
            for (j, &(_, at)) in part.iter().enumerate() {
                self.copies(j, at, dst, slices, &mut copies);
            }
            rec.copy_buf_regions(&copies);
        }
        rec.barrier();
        Ok(())
    }

    fn words(&self, n: usize) -> Vec<u32> {
        self.back.bytes()[..n * 4]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// Copies all experts of layer `li` to `dst`, reading the layers of `next` meanwhile. False when there is no memory to
    /// read ahead into. Everything recorded before must have run.
    fn load_layer(
        &mut self,
        ctx: &Arc<VkContext>,
        rec: &mut Recorder<'_>,
        li: usize,
        next: &mut dyn Iterator<Item = usize>,
        rows: &[u32],
        dst: &[&Buffer],
    ) -> Result<bool, EngineError> {
        if self.ahead.is_none() || self.due.front() != Some(&li) {
            self.ahead = None;
            self.due = std::iter::once(li).chain(next).filter(|i| self.layers.contains(i)).collect();
            self.ahead = self.store.start_prefill_prefetch(ctx, self.due.iter().copied().collect());
        }
        let Some(ahead) = &mut self.ahead else { return Ok(false) };
        let (sb, offs, lens, secs) = match ahead.take_layer(li) {
            Ok(x) => x,
            Err(e) => {
                self.ahead = None;
                return Err(e);
            }
        };
        self.due.pop_front();
        self.store.record_prefill_stats(lens.iter().sum(), secs);
        let copies: Vec<_> = dst.iter().enumerate().map(|(k, &d)| (&*sb.buf, offs[k], d, 0, lens[k])).collect();
        rec.copy_buf_regions(&copies);
        rec.barrier();
        rec.flush().map_err(be)?;
        let part = |k: usize| &sb.bytes()[offs[k] as usize..(offs[k] + lens[k]) as usize];
        let tensors: Vec<&[u8]> = (0..dst.len()).map(part).collect();
        self.store.prewarm_from_counts(li, rows, &tensors, self.keep);
        ahead.recycle(sb);
        if self.due.is_empty() {
            self.ahead = None;
        }
        Ok(true)
    }

    /// Fills the VRAM (or UMA-mapped) cache of layer `li` after its lookup of `count` ids has been recorded (`misses`).
    fn fill(
        &mut self,
        rec: &mut Recorder<'_>,
        li: usize,
        cache: &ExpertCache,
        misses: &Buffer,
        count: u32,
        slices: &[u64],
    ) -> Result<(), EngineError> {
        let words = 1 + 2 * count as usize;
        rec.copy_to_host(misses, 0, &self.back, 0, words as u64 * 4);
        rec.flush().map_err(be)?;
        let w = self.words(words);
        let n = (w[0] as usize).min(count as usize);
        let missing: Vec<(usize, usize)> = w[1..1 + 2 * n].chunks_exact(2).map(|p| (p[0] as usize, p[1] as usize)).collect();
        let r = if cache.is_mapped() {
            // Zero-copy UMA path: write missing experts directly into the host-mapped coherent cache slots
            // without recording any GPU staging copy or barrier.
            let mut res = Ok(());
            for part in missing.chunks(self.cap) {
                let ids: Vec<usize> = part.iter().map(|p| p.0).collect();
                if let Err(e) = self.store.fetch_experts_batch(li, &ids, self.stage.bytes_mut(), self.stride) {
                    res = Err(e);
                    break;
                }
                let stage = self.stage.bytes();
                for (j, &(_, at)) in part.iter().enumerate() {
                    let off = j * self.stride;
                    cache.write_mapped_slot(at, &stage[off..off + self.stride], slices);
                }
            }
            res
        } else {
            let dst: Vec<&Buffer> = cache.bufs.iter().collect();
            self.load(rec, li, &missing, &dst, slices)
        };
        if r.is_err() {
            // The lookup already counts the missing experts as present: forget them all.
            rec.fill_zero(&cache.state);
            let _ = rec.flush();
        }
        r
    }

    /// Looks up the `count` routed ids from `ids[id_off..]` on in the cache of layer `li` and reads the missing experts. Their
    /// slots go to the same places of `slot_ids`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup(
        &mut self,
        rec: &mut Recorder<'_>,
        li: usize,
        cache: &ExpertCache,
        (ids, id_off, count): (&Buffer, u32, u32),
        slot_ids: &Buffer,
        misses: &Buffer,
        n_expert: u32,
        slices: &[u64],
    ) -> Result<(), EngineError> {
        rec.moe_cache_resolve_at(ids, id_off, &cache.state, slot_ids, misses, count, n_expert, cache.slots);
        rec.barrier();
        self.fill(rec, li, cache, misses, count, slices)
    }

    /// Puts the experts of layer `li` that a prompt batch of `batch` rows uses into the staging buffers `dst`, each at its own
    /// place. `list`: what `moe_group` wrote for the layer's `n_expert` experts. `next`: the layers that run after it for these
    /// rows, in order, to read ahead.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage(
        &mut self,
        ctx: &Arc<VkContext>,
        rec: &mut Recorder<'_>,
        li: usize,
        next: &mut dyn Iterator<Item = usize>,
        batch: u32,
        (list, n_expert): (&Buffer, usize),
        dst: &[&Buffer],
        slices: &[u64],
    ) -> Result<(), EngineError> {
        rec.copy_to_host(list, 0, &self.back, 0, n_expert as u64 * 4);
        rec.flush().map_err(be)?;
        let rows = self.words(n_expert);
        if batch >= WHOLE_LAYER_ROWS && self.load_layer(ctx, rec, li, next, &rows, dst)? {
            return Ok(());
        }
        // The answer goes on with the experts that the prompt used most: those come first and stay in RAM.
        let mut used: Vec<(usize, u32)> = rows.into_iter().enumerate().filter(|&(_, n)| n > 0).collect();
        used.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let hot = used.iter().take(self.keep).take_while(|&&(_, n)| n > 1).count();
        self.store.keep_used(li, &used[..hot]);
        let used: Vec<(usize, usize)> = used.iter().map(|&(e, _)| (e, e)).collect();
        self.load(rec, li, &used, dst, slices)
    }
}

fn be(e: ocak_vk::VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// Without a limit from the user, recently used experts may take the RAM that is free now, less the reserve. The pool
/// gives it back when other programs need it.
fn with_free_ram(mut p: RamBudgetPolicy, free: u64) -> RamBudgetPolicy {
    if p.dynamic {
        p.max_bytes = p.max_bytes.max(free.saturating_sub(p.reserve_bytes));
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_take_the_room_of_the_layers_in_vram() {
        // gpt-oss-120b on 12 GB: room for 5 of 36 layers becomes caches for all of them.
        let (resident, slots) = plan(36, 5, 128, 4, 33).unwrap();
        assert_eq!(resident, 0);
        assert!((14..=16).contains(&slots), "{slots}");
        // Most layers fit: the others get the biggest cache.
        let (resident, slots) = plan(48, 40, 128, 8, 0).unwrap();
        assert!(resident >= 30 && slots >= 48, "{resident} {slots}");
        // Not even the experts of one token.
        assert_eq!(plan(60, 1, 128, 8, 0), None);
        assert_eq!(plan(4, 4, 128, 8, 0), None);
    }

    #[test]
    fn disk_mode_by_itself_only_for_models_larger_than_ram() {
        let gib = 1u64 << 30;
        // gpt-oss-120b, then a model that only lacks free memory.
        assert!(DiskMode::Unset.wants(56 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Unset.wants(18 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Unset.wants(18 * gib, 14 * gib, 0));
        assert!(DiskMode::Auto.wants(18 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Auto.wants(8 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Off.wants(56 * gib, 14 * gib, 32 * gib));
        assert!(DiskMode::Force.wants(0, 14 * gib, 32 * gib));
    }

    #[test]
    fn free_ram_raises_the_limit() {
        let gib = 1u64 << 30;
        let p = RamBudgetPolicy {
            dynamic: true,
            min_bytes: gib / 4,
            max_bytes: 3 * gib,
            reserve_bytes: 3 * gib,
            hysteresis_bytes: 0,
        };
        assert_eq!(with_free_ram(p, 24 * gib).max_bytes, 21 * gib);
        assert_eq!(with_free_ram(p, 4 * gib).max_bytes, 3 * gib);
        assert_eq!(with_free_ram(RamBudgetPolicy::fixed(gib), 24 * gib).max_bytes, gib);
    }
}
