//! Residency-Biased Attention (RBA) fixed-size VRAM KV-page bank backed by cold Host/GTT KV.
//!
//! For sparse-attention models (`Qwen4`, and later `NemoChonk`), each decode step only attends to
//! `top_k` (~2048) tokens out of the full context, with 85–95% temporal overlap from token to token.
//! Keeping the canonical full KV cache in cold memory (Host GTT in Phase 1) while maintaining a
//! fixed-size GPU-managed LRFU bank (`RbaGpuBank`, default 1088 16-token pages = ~191 MiB Q8 or
//! ~106 MiB Q4 across 10 layers) keeps VRAM constant at 64k–1M context without shrinking the L1
//! MoE expert cache, and runs `attn_sparse.comp` unchanged at full VRAM bandwidth with zero CPU
//! stalls and 100% lossless bit-exact outputs.

#[cfg(feature = "vulkan")]
use crate::exec::EngineError;
use crate::rba_nvme::RbaColdMode;
#[cfg(feature = "vulkan")]
use ocak_vk::{Buffer, VkContext};
#[cfg(feature = "vulkan")]
use std::sync::Arc;

/// Default bank capacity in 16-token KV pages (1088 pages = 17,408 tokens):
/// guarantees both single-token decode (`bt = 1`, <= 514 pages) and MTP verify (`bt = 2`,
/// <= 1028 pages) mathematically fit without any intra-batch eviction.
pub const RBA_DEFAULT_PAGES: usize = 1088;

/// Minimum bank capacity in 16-token pages (covers `bt = 1` worst-case 512 blocks + tail + dirty).
pub const RBA_MIN_PAGES: usize = 544;

/// Maximum bank capacity supported by `rba_resolve.comp` (`MAX_SLOTS = 2048` in shared memory).
pub const RBA_MAX_PAGES: usize = 2048;

/// Maximum unique misses per `rba_resolve.comp` dispatch (`MAX_MISSES = 1536` in shared memory).
pub const RBA_MAX_MISSES: usize = 1536;

/// Largest card (total VRAM) that gets the bank by default: 8 GiB, with room for how drivers count. With more VRAM the expert
/// cache is large enough, and the bank only makes long prompts slower (RX 6700 XT 12 GB, 69K tokens: 1300 -> 1010 tok/s).
pub const RBA_AUTO_MAX_VRAM: u64 = 17 << 29;

/// Sentinel stored in `pt_vram[page]` for pages not currently resident in `kv_bank`.
pub const RBA_UNMAPPED: u32 = u32::MAX;

/// Activation mode controlled by `OCAK_RBA_KV=auto|1|0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RbaMode {
    /// Activate on discrete GPUs up to `RBA_AUTO_MAX_VRAM` once context exceeds the bank window (`cap > pages * 16`).
    Auto,
    /// Force active at any context size (useful for parity checks and forced-eviction testing).
    Force,
    /// Disable RBA KV banking (use direct VRAM/GTT KV buffers).
    Off,
}

/// Effective RBA backing tier chosen for a given `(cap, cold_kv_bytes, free_host_ram, is_apu)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RbaTier {
    /// RBA disabled: KV lives directly in VRAM (or slot GTT).
    Off,
    /// Phase 1: fixed VRAM LRFU bank backed by Host GTT `kv_cold` (zero CPU stalls).
    Gtt,
    /// Phase 2: fixed VRAM LRFU bank backed by `RbaNvmeStore` (bounded L2 RAM + 4K NVMe files).
    Nvme,
}

/// Default prefill sub-slice (tokens) resolved into the VRAM RBA bank during sparse prefill.
/// Keeps prefill `attn_sparse` hitting VRAM (~90%+ hit rate) instead of reading `kv_cold` over PCIe.
pub const RBA_DEFAULT_PREFILL_SLICE: usize = 64;

/// Maximum `cold_kv_bytes` kept in Host GTT in `OCAK_RBA_COLD=auto` mode before switching to NVMe (2 GiB).
const AUTO_GTT_MAX_BYTES: u64 = 2 << 30;
/// Minimum `cold_kv_bytes` on a UMA APU before `OCAK_RBA_COLD=auto` activates Phase 2 NVMe (1 GiB).
const AUTO_APU_NVME_MIN_BYTES: u64 = 1 << 30;

/// Configuration for the RBA VRAM KV bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RbaConfig {
    pub mode: RbaMode,
    pub cold_mode: RbaColdMode,
    pub pages: usize,
    pub prefill_slice: usize,
    pub prof: bool,
    /// Total VRAM of the card in bytes.
    pub vram: u64,
}

impl RbaConfig {
    pub fn from_env(vram: u64) -> Self {
        let mode = match std::env::var("OCAK_RBA_KV").ok().as_deref().map(str::trim) {
            Some("0" | "off" | "OFF" | "false" | "FALSE") => RbaMode::Off,
            Some("1" | "on" | "ON" | "true" | "TRUE") => RbaMode::Force,
            _ => RbaMode::Auto,
        };
        let cold_mode = RbaColdMode::from_env();
        let pages = std::env::var("OCAK_RBA_PAGES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|v| v.clamp(RBA_MIN_PAGES, RBA_MAX_PAGES))
            .unwrap_or(RBA_DEFAULT_PAGES);
        let prefill_slice = std::env::var("OCAK_RBA_PREFILL_SLICE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|v| if v == 0 { 0 } else { v.clamp(4, 256) })
            .unwrap_or(RBA_DEFAULT_PREFILL_SLICE);
        let prof = std::env::var("OCAK_RBA_PROF").is_ok_and(|v| v.trim() != "0" && !v.trim().is_empty());
        Self {
            mode,
            cold_mode,
            pages,
            prefill_slice,
            prof,
            vram,
        }
    }

    fn gtt_fits_comfortably(cold_kv_bytes: u64, free_host_ram: u64) -> bool {
        cold_kv_bytes <= AUTO_GTT_MAX_BYTES && (free_host_ram == 0 || cold_kv_bytes <= free_host_ram / 3)
    }

    /// Selects the effective RBA tier (`Off`, `Gtt`, or `Nvme`) for context capacity `cap`.
    /// - `OCAK_RBA_COLD=auto` (default) never writes to disk: it chooses only between `Off` and
    ///   Phase 1 RAM (`Gtt`), matching master (`<= 8 GiB` discrete GPUs once `cap > pages * 16`).
    /// - `OCAK_RBA_COLD=nvme` opts into Phase 2 NVMe cold KV backing on any GPU or UMA APU once
    ///   `cap > pages * 16` (or at any context size when combined with `OCAK_RBA_KV=1`).
    pub fn tier_for(&self, cap: usize, _cold_kv_bytes: u64, _free_host_ram: u64, is_apu: bool) -> RbaTier {
        match self.mode {
            RbaMode::Off => RbaTier::Off,
            RbaMode::Force => match self.cold_mode {
                RbaColdMode::Nvme => RbaTier::Nvme,
                RbaColdMode::Auto | RbaColdMode::Gtt => RbaTier::Gtt,
            },
            RbaMode::Auto => {
                if cap <= self.pages * 16 {
                    return RbaTier::Off;
                }
                match self.cold_mode {
                    RbaColdMode::Nvme => RbaTier::Nvme,
                    RbaColdMode::Auto | RbaColdMode::Gtt => {
                        if !is_apu && self.vram <= RBA_AUTO_MAX_VRAM {
                            RbaTier::Gtt
                        } else {
                            RbaTier::Off
                        }
                    }
                }
            }
        }
    }

    /// True when `OCAK_RBA_COLD=auto` kept the NVMe tier off (opt-in) in a regime where cold KV
    /// would pressure host RAM (UMA APU or `<= 8 GiB` discrete GPU) or VRAM (`> 8 GiB` discrete GPU),
    /// so Ocak can print a one-line hint pointing to `OCAK_RBA_COLD=nvme`.
    pub fn nvme_hint_needed(&self, cap: usize, cold_kv_bytes: u64, free_host_ram: u64, is_apu: bool) -> bool {
        if self.mode == RbaMode::Off || self.cold_mode != RbaColdMode::Auto || cap <= self.pages * 16 {
            return false;
        }
        if is_apu {
            cold_kv_bytes > AUTO_APU_NVME_MIN_BYTES || (free_host_ram > 0 && cold_kv_bytes > free_host_ram / 3)
        } else if self.vram <= RBA_AUTO_MAX_VRAM {
            !Self::gtt_fits_comfortably(cold_kv_bytes, free_host_ram)
        } else {
            self.vram != u64::MAX && cold_kv_bytes > self.vram / 3
        }
    }

    /// Convenience helper: true if either Phase 1 GTT or Phase 2 NVMe RBA is active at `cap`.
    pub fn active_for(&self, cap: usize, cold_kv_bytes: u64, free_host_ram: u64, is_apu: bool) -> bool {
        self.tier_for(cap, cold_kv_bytes, free_host_ram, is_apu) != RbaTier::Off
    }

    /// Maximum decode/verify batch size `bt` that is mathematically guaranteed to fit inside
    /// `self.pages` bank slots (and `RBA_MAX_MISSES`) without intra-batch eviction.
    pub fn max_batch_for(&self, top_pool: usize) -> usize {
        if top_pool == 0 {
            return 0;
        }
        // Worst case per token: `top_pool` distinct block pages + 1 tail page, plus up to 2 dirty pages.
        self.pages.min(RBA_MAX_MISSES).saturating_sub(2) / (top_pool + 1)
    }
}

/// Cumulative residency diagnostics read from `RbaGpuBank::state[0..4]`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RbaStats {
    pub steps: u64,
    pub hits: u64,
    pub misses: u64,
    pub refreshes: u64,
}

impl RbaStats {
    pub fn add(&mut self, other: Self) {
        self.steps = self.steps.max(other.steps);
        self.hits += other.hits;
        self.misses += other.misses;
        self.refreshes += other.refreshes;
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn pcie_bytes(&self, page_bytes: u64) -> u64 {
        (self.misses + self.refreshes) * page_bytes
    }
}

/// Per-full-attention-layer GPU-only LRFU KV page bank in VRAM.
#[cfg(feature = "vulkan")]
pub struct RbaGpuBank {
    /// Fixed-size VRAM storage for `n_slots` 16-token KV pages (layout identical to `kv_cold`).
    pub bank: Buffer,
    /// Per-logical-page mapping (`cap_pages` u32s): VRAM bank slot index or `RBA_UNMAPPED`.
    pub pt_vram: Buffer,
    /// GPU LRFU state (`4 + 2 * n_slots` u32s): `[clk, hits, misses, refreshes, owner..., stamp...]`.
    pub state: Buffer,
    pub n_slots: u32,
    pub cap_pages: u32,
    pub page_vec4: u32,
}

#[cfg(feature = "vulkan")]
impl RbaGpuBank {
    pub fn new(ctx: &Arc<VkContext>, n_slots: usize, cap_pages: usize, page_words: usize) -> Result<Self, EngineError> {
        assert!(
            (RBA_MIN_PAGES..=RBA_MAX_PAGES).contains(&n_slots),
            "rba n_slots {n_slots} outside {RBA_MIN_PAGES}..={RBA_MAX_PAGES}"
        );
        assert!(
            page_words.is_multiple_of(4),
            "KV page size ({page_words} words) must be a multiple of 4 words (uvec4)"
        );
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let cap_pages = cap_pages.max(1);
        let bank_bytes = (n_slots as u64 * page_words as u64 * 4).max(16);
        let bank = ctx.create_device_buffer(bank_bytes).map_err(be)?;
        let pt_bytes = (cap_pages as u64 * 4).max(16);
        let pt_vram = ctx.create_device_buffer(pt_bytes).map_err(be)?;
        let unmapped = vec![RBA_UNMAPPED; cap_pages];
        ctx.upload(&pt_vram, 0, bytemuck::cast_slice(&unmapped)).map_err(be)?;
        let state_words = 4 + 2 * n_slots;
        let state = ctx.create_device_buffer((state_words as u64 * 4).max(16)).map_err(be)?;
        ctx.upload(&state, 0, &vec![0u8; state_words * 4]).map_err(be)?;
        Ok(Self {
            bank,
            pt_vram,
            state,
            n_slots: n_slots as u32,
            cap_pages: cap_pages as u32,
            page_vec4: (page_words / 4) as u32,
        })
    }

    /// Grows `pt_vram` to `new_cap_pages`, preserving all existing resident mappings and initializing
    /// the newly added tail pages to `RBA_UNMAPPED`.
    pub fn grow_pt(&mut self, ctx: &Arc<VkContext>, new_cap_pages: usize) -> Result<(), EngineError> {
        let new_cap = new_cap_pages.max(1) as u32;
        if new_cap <= self.cap_pages {
            return Ok(());
        }
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let new_buf = ctx.create_device_buffer((new_cap as u64 * 4).max(16)).map_err(be)?;
        let tail = vec![RBA_UNMAPPED; (new_cap - self.cap_pages) as usize];
        ctx.upload(&new_buf, self.cap_pages as u64 * 4, bytemuck::cast_slice(&tail))
            .map_err(be)?;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.copy_buf_region(&self.pt_vram, 0, &new_buf, 0, self.cap_pages as u64 * 4);
        rec.finish_and_wait().map_err(be)?;
        self.pt_vram = new_buf;
        self.cap_pages = new_cap;
        Ok(())
    }

    /// Downloads cumulative `(steps, hits, misses, refreshes)` counters from `state[0..4]`.
    pub fn read_stats(&self, ctx: &Arc<VkContext>) -> Result<RbaStats, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let mut hdr = [0u32; 4];
        ctx.download(&self.state, 0, bytemuck::cast_slice_mut(&mut hdr)).map_err(be)?;
        Ok(RbaStats {
            steps: hdr[0] as u64,
            hits: hdr[1] as u64,
            misses: hdr[2] as u64,
            refreshes: hdr[3] as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Pure-Rust mirror of `rba_resolve.comp` to verify LRFU eviction, deduplication, dirty-page
    /// refreshes, and rollback invalidation invariants independently of GPU hardware.
    struct CpuRbaMirror {
        n_slots: usize,
        pt_vram: Vec<u32>,
        owner: Vec<u32>,
        stamp: Vec<u32>,
        bank: Vec<u32>,
        clk: u32,
        hits: u64,
        misses: u64,
        refreshes: u64,
    }

    impl CpuRbaMirror {
        fn new(n_slots: usize, cap_pages: usize) -> Self {
            Self {
                n_slots,
                pt_vram: vec![RBA_UNMAPPED; cap_pages],
                owner: vec![0; n_slots],
                stamp: vec![0; n_slots],
                bank: vec![0; n_slots],
                clk: 0,
                hits: 0,
                misses: 0,
                refreshes: 0,
            }
        }

        fn invalidate_from(&mut self, from_page: u32) {
            for s in 0..self.n_slots {
                let o = self.owner[s];
                if o != 0 && (o - 1) >= from_page {
                    let pg = (o - 1) as usize;
                    if pg < self.pt_vram.len() {
                        self.pt_vram[pg] = RBA_UNMAPPED;
                    }
                    self.owner[s] = 0;
                    self.stamp[s] = 0;
                }
            }
            if from_page == 0 {
                self.clk = 0;
            }
        }

        fn resolve_and_admit(&mut self, cold: &[u32], blocks_per_tok: &[&[u32]], pos0: u32, kpool: u32, dirty_lo: u32, dirty_hi: u32) {
            let mut touched = vec![false; self.n_slots];
            let mut copies: Vec<(u32, usize)> = Vec::new();
            let mut miss_set: HashSet<u32> = HashSet::new();
            let mut miss_pages: Vec<u32> = Vec::new();

            // Step 1: refresh resident dirty pages in place.
            for pg in dirty_lo..=dirty_hi {
                let s = self.pt_vram[pg as usize];
                if s != RBA_UNMAPPED {
                    touched[s as usize] = true;
                    copies.push((pg, s as usize));
                    self.refreshes += 1;
                }
            }

            // Step 2: scan requested blocks and tail pages.
            let mut record = |pg: u32| {
                let s = self.pt_vram[pg as usize];
                if s != RBA_UNMAPPED {
                    if !touched[s as usize] {
                        touched[s as usize] = true;
                        self.hits += 1;
                    }
                } else if miss_set.insert(pg) {
                    miss_pages.push(pg);
                }
            };
            for (t, blks) in blocks_per_tok.iter().enumerate() {
                for &b in *blks {
                    record((b * kpool) >> 4);
                }
                let r = pos0 + t as u32;
                if !(r + 1).is_multiple_of(kpool) {
                    record(r >> 4);
                }
            }

            // Step 3: LRFU update & victim selection.
            self.clk += 1;
            let mut candidates: Vec<(u32, usize)> = Vec::new();
            for s in 0..self.n_slots {
                if touched[s] {
                    self.stamp[s] = (self.stamp[s].max(self.clk) + 4).min(self.clk + 16);
                } else {
                    let key = if self.owner[s] == 0 {
                        0
                    } else {
                        self.stamp[s].clamp(1, u32::MAX - 1)
                    };
                    candidates.push((key, s));
                }
            }
            candidates.sort_unstable();
            assert!(miss_pages.len() <= candidates.len());
            for (rank, &new_pg) in miss_pages.iter().enumerate() {
                let s = candidates[rank].1;
                let old = self.owner[s];
                if old != 0 {
                    self.pt_vram[(old - 1) as usize] = RBA_UNMAPPED;
                }
                self.pt_vram[new_pg as usize] = s as u32;
                self.owner[s] = new_pg + 1;
                self.stamp[s] = self.clk;
                copies.push((new_pg, s));
                self.misses += 1;
            }

            // Step 4: admit copies from cold into bank.
            for (pg, s) in copies {
                self.bank[s] = cold[pg as usize];
            }
        }
    }

    #[test]
    fn config_auto_policy_and_batch_limits() {
        let cfg = RbaConfig {
            mode: RbaMode::Auto,
            cold_mode: RbaColdMode::Auto,
            pages: RBA_DEFAULT_PAGES,
            prefill_slice: RBA_DEFAULT_PREFILL_SLICE,
            prof: false,
            vram: 8 << 30,
        };
        let ram_16g_free = 6u64 << 30;
        let ram_ally_free = 2700u64 << 20;
        // Short context (<= 17,408 tokens): inactive everywhere, no NVMe hint.
        assert_eq!(cfg.tier_for(16_384, 180 << 20, ram_16g_free, false), RbaTier::Off);
        assert!(!cfg.nvme_hint_needed(16_384, 180 << 20, ram_16g_free, false));
        // Default `OCAK_RBA_COLD=auto` never selects NVMe implicitly: chooses only Off vs GTT (RAM).
        // 8 GiB discrete GPU: Phase 1 GTT at 64K-256K, printing NVMe hint once cold KV exceeds 2 GiB / 1/3 RAM.
        assert_eq!(cfg.tier_for(65_536, 720 << 20, ram_16g_free, false), RbaTier::Gtt);
        assert!(!cfg.nvme_hint_needed(65_536, 720 << 20, ram_16g_free, false));
        assert_eq!(cfg.tier_for(131_072, 1440 << 20, ram_16g_free, false), RbaTier::Gtt);
        assert!(!cfg.nvme_hint_needed(131_072, 1440 << 20, ram_16g_free, false));
        assert_eq!(cfg.tier_for(262_144, 2880 << 20, ram_16g_free, false), RbaTier::Gtt);
        assert!(cfg.nvme_hint_needed(262_144, 2880 << 20, ram_16g_free, false));
        // 12 GiB discrete GPU: auto stays Off (as on master), printing NVMe hint at 512K-1M (> VRAM/3).
        let cfg_12g = RbaConfig { vram: 12 << 30, ..cfg };
        assert_eq!(cfg_12g.tier_for(65_536, 720 << 20, ram_16g_free, false), RbaTier::Off);
        assert!(!cfg_12g.nvme_hint_needed(262_144, 2880 << 20, ram_16g_free, false));
        assert_eq!(cfg_12g.tier_for(524_288, 5760 << 20, ram_16g_free, false), RbaTier::Off);
        assert!(cfg_12g.nvme_hint_needed(524_288, 5760 << 20, ram_16g_free, false));
        assert!(cfg_12g.nvme_hint_needed(1_048_576, 11_520 << 20, ram_16g_free, false));
        // 24 GiB discrete GPU: hint only at 1M (> 8 GiB = VRAM/3).
        let cfg_24g = RbaConfig { vram: 24 << 30, ..cfg };
        assert!(!cfg_24g.nvme_hint_needed(524_288, 5760 << 20, ram_16g_free, false));
        assert!(cfg_24g.nvme_hint_needed(1_048_576, 11_520 << 20, ram_16g_free, false));
        // UMA APU (ROG Ally X): auto stays Off (no implicit disk writes), printing NVMe hint at >= 128K.
        assert_eq!(cfg.tier_for(65_536, 720 << 20, ram_ally_free, true), RbaTier::Off);
        assert!(!cfg.nvme_hint_needed(65_536, 720 << 20, ram_ally_free, true));
        assert_eq!(cfg.tier_for(131_072, 1440 << 20, ram_ally_free, true), RbaTier::Off);
        assert!(cfg.nvme_hint_needed(131_072, 1440 << 20, ram_ally_free, true));
        assert_eq!(cfg.tier_for(262_144, 2880 << 20, ram_ally_free, true), RbaTier::Off);
        assert!(cfg.nvme_hint_needed(262_144, 2880 << 20, ram_ally_free, true));
        // Explicit `OCAK_RBA_COLD=nvme` opts into NVMe above the bank window on any card or APU.
        let opt_nvme = RbaConfig {
            cold_mode: RbaColdMode::Nvme,
            ..cfg_12g
        };
        assert_eq!(opt_nvme.tier_for(16_384, 180 << 20, ram_16g_free, false), RbaTier::Off);
        assert_eq!(opt_nvme.tier_for(32_768, 360 << 20, ram_16g_free, false), RbaTier::Nvme);
        assert_eq!(opt_nvme.tier_for(131_072, 1440 << 20, ram_ally_free, true), RbaTier::Nvme);
        assert!(!opt_nvme.nvme_hint_needed(262_144, 2880 << 20, ram_16g_free, false));
        // `OCAK_RBA_KV=1` alone (with `OCAK_RBA_COLD=auto`) still stays in RAM (GTT), never disk.
        let force_gtt = RbaConfig {
            mode: RbaMode::Force,
            ..cfg_12g
        };
        assert_eq!(force_gtt.tier_for(4096, 45 << 20, ram_16g_free, false), RbaTier::Gtt);
        // Default 1088 pages covers both decode (bt=1) and MTP verify (bt=2) for top=512.
        assert_eq!(cfg.max_batch_for(512), 2);

        let small = RbaConfig {
            mode: RbaMode::Force,
            cold_mode: RbaColdMode::Nvme,
            pages: 600,
            prefill_slice: RBA_DEFAULT_PREFILL_SLICE,
            prof: true,
            vram: 12 << 30,
        };
        assert_eq!(small.tier_for(4096, 45 << 20, ram_ally_free, true), RbaTier::Nvme);
        assert_eq!(small.max_batch_for(512), 1);
    }

    #[test]
    fn mirror_preserves_coherence_under_eviction_dirty_write_and_rollback() {
        let cap_pages = 256;
        let mut cold: Vec<u32> = (0..cap_pages as u32).map(|p| 1000 + p).collect();
        let mut rba = CpuRbaMirror::new(16, cap_pages);

        // Step 1: cold miss loads 8 distinct pages + dirty page 20.
        cold[20] = 20_001;
        let b1: Vec<u32> = (0..8).map(|p| p * 4).collect();
        rba.resolve_and_admit(&cold, &[&b1], 20 * 16 + 1, 4, 20, 20);
        for &b in &b1 {
            let pg = (b * 4) >> 4;
            let s = rba.pt_vram[pg as usize];
            assert_ne!(s, RBA_UNMAPPED);
            assert_eq!(rba.bank[s as usize], cold[pg as usize]);
        }
        assert_eq!(rba.bank[rba.pt_vram[20] as usize], 20_001);

        // Step 2: page 20 is written again (now 20_002) and NOT even selected by `ids[]` (n_tail == 0).
        // Dirty-page refresh must still update resident slot in place so it never goes stale!
        cold[20] = 20_002;
        rba.resolve_and_admit(&cold, &[&b1], 20 * 16 + 3, 4, 20, 20);
        assert_eq!(rba.bank[rba.pt_vram[20] as usize], 20_002);

        // Step 3: force heavy eviction with 12 new pages (16 slots total).
        let b2: Vec<u32> = (30..42).map(|p| p * 4).collect();
        rba.resolve_and_admit(&cold, &[&b2], 42 * 16 + 1, 4, 42, 42);
        for &b in &b2 {
            let pg = (b * 4) >> 4;
            let s = rba.pt_vram[pg as usize];
            assert_ne!(s, RBA_UNMAPPED);
            assert_eq!(rba.bank[s as usize], cold[pg as usize]);
        }
        // Check bijection invariant: every mapped pt_vram entry matches owner[slot].
        for (pg, &s) in rba.pt_vram.iter().enumerate() {
            if s != RBA_UNMAPPED {
                assert_eq!(rba.owner[s as usize], pg as u32 + 1);
                assert_eq!(rba.bank[s as usize], cold[pg]);
            }
        }

        // Step 4: MTP rollback invalidates pages >= 35 while keeping pages < 35 warm.
        rba.invalidate_from(35);
        for pg in 35..cap_pages {
            assert_eq!(rba.pt_vram[pg], RBA_UNMAPPED);
        }
        assert_ne!(rba.pt_vram[30], RBA_UNMAPPED);
    }
}
