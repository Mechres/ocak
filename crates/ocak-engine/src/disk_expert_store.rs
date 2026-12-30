//! Hierarchical L2 (elastic bounded RAM LRU) + L3 (direct disk) expert store for MoE layers whose weights
//! do not fit in VRAM + GTT.
//!
//! Each MoE layer registers the shard path and byte offsets of its three stacked expert tensors
//! (`gate`, `up`, `down`). On an L1 VRAM cache miss, the engine calls [`DiskExpertStore::fetch_expert`]
//! or [`DiskExpertStore::fetch_experts_batch`]:
//! - On an L2 hit, the expert's three slices are copied from a chunked OS-backed RAM LRU pool
//!   straight into the caller's Vulkan staging buffer.
//! - On an L2 miss, the three slices are read directly from the GGUF shard file (`seek_read` / `pread`,
//!   bypassing `mmap` and optionally bypassing the OS page cache via `FILE_FLAG_NO_BUFFERING` / `O_DIRECT`),
//!   admitted (second-chance `seen >= 2`) into the L2 LRU pool, and copied to the staging buffer.
//!
//! ## Elastic L2 RAM management
//! By default (`OCAK_EXPERT_RAM_MB=auto` or unset), the L2 pool is split into ~128 MiB OS-allocated
//! chunks (`VirtualAlloc`/`VirtualFree` on Windows, `mmap`/`munmap` on Unix) so shrinking immediately
//! returns physical RAM to the OS while relocating hot experts out of the released chunk:
//! - Starts small (`OCAK_EXPERT_RAM_MIN_MB`, default 256 MiB) and grows lazily one chunk at a time
//!   up to `OCAK_EXPERT_RAM_MAX_MB` (default 3072 MiB) only when L2 is full and host available RAM
//!   exceeds `reserve + hysteresis`.
//! - Shrinks immediately back toward `min` whenever available RAM drops below `OCAK_EXPERT_RAM_RESERVE_MB`
//!   (default 3072 MiB) or Windows signals `LowMemoryResourceNotification`.
//!
//! Setting `OCAK_EXPERT_RAM_MB=<number>` selects a fixed cap for backwards compatibility (`0` disables L2).

use crate::exec::EngineError;
use ocak_gguf::{GgufFile, TensorInfo};
use ocak_vk::{SharedBuffer, VkContext};
use rayon::prelude::*;
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const ALIGN: usize = 4096;
const SENTINEL: u32 = u32::MAX;

/// Target size of one OS-backed L2 RAM chunk (128 MiB).
const CHUNK_TARGET_BYTES: usize = 128 << 20;
/// Minimum L2 RAM pool size in dynamic auto mode (MiB).
pub const DEFAULT_EXPERT_RAM_MIN_MB: u64 = 256;
/// Maximum L2 RAM pool size in dynamic auto mode (MiB).
pub const DEFAULT_EXPERT_RAM_MAX_MB: u64 = 3072;
/// Minimum free system RAM safety margin kept for the OS and other apps (MiB).
pub const DEFAULT_EXPERT_RAM_RESERVE_MB: u64 = 3072;
/// Extra free RAM headroom above reserve required before expanding L2 (anti-oscillation hysteresis).
const DEFAULT_HYSTERESIS_BYTES: u64 = 384 << 20;
/// Minimum interval between routine host-RAM polls inside the hot fetch path.
const ADAPT_CHECK_INTERVAL: Duration = Duration::from_millis(250);
/// Minimum interval between lazy L2 chunk expansions.
const GROW_COOLDOWN: Duration = Duration::from_millis(250);

/// Backwards-compatible default constant (2048 MiB) for callers using fixed budgets.
pub const DEFAULT_EXPERT_RAM_MB: u64 = 2048;

/// Adaptive sizing policy for the L2 expert RAM pool.
#[derive(Clone, Copy, Debug)]
pub struct RamBudgetPolicy {
    pub dynamic: bool,
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub reserve_bytes: u64,
    pub hysteresis_bytes: u64,
}

impl RamBudgetPolicy {
    /// Parses `OCAK_EXPERT_RAM_MB` (`auto` or unset = dynamic elastic; integer = fixed cap in MiB),
    /// plus `OCAK_EXPERT_RAM_MIN_MB`, `OCAK_EXPERT_RAM_MAX_MB`, and `OCAK_EXPERT_RAM_RESERVE_MB`.
    pub fn from_env() -> Self {
        let raw = std::env::var("OCAK_EXPERT_RAM_MB").ok();
        if let Some(s) = raw.as_deref() {
            let trimmed = s.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
                if let Ok(mb) = trimmed.parse::<u64>() {
                    let b = mb << 20;
                    return Self::fixed(b);
                }
            }
        }
        let read_mb = |k: &str, def: u64| -> u64 { std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(def) << 20 };
        let min_bytes = read_mb("OCAK_EXPERT_RAM_MIN_MB", DEFAULT_EXPERT_RAM_MIN_MB);
        let max_bytes = read_mb("OCAK_EXPERT_RAM_MAX_MB", DEFAULT_EXPERT_RAM_MAX_MB).max(min_bytes);
        let reserve_bytes = read_mb("OCAK_EXPERT_RAM_RESERVE_MB", DEFAULT_EXPERT_RAM_RESERVE_MB);
        Self {
            dynamic: true,
            min_bytes,
            max_bytes,
            reserve_bytes,
            hysteresis_bytes: DEFAULT_HYSTERESIS_BYTES,
        }
    }

    pub fn fixed(bytes: u64) -> Self {
        Self {
            dynamic: false,
            min_bytes: bytes,
            max_bytes: bytes,
            reserve_bytes: 0,
            hysteresis_bytes: 0,
        }
    }
}

/// Running L2/L3 diagnostics for `OCAK_QWEN4_PROF=1` / `OCAK_NEMOCHONK_PROF=1`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiskStoreStats {
    pub l2_hits: u64,
    pub l3_reads: u64,
    pub l3_bytes: u64,
    pub l3_time_s: f64,
    pub prefill_bytes: u64,
    pub prefill_time_s: f64,
    pub l2_grows: u64,
    pub l2_shrinks: u64,
    pub l2_prewarms: u64,
    pub lookahead_issued: u64,
    pub lookahead_hits: u64,
    pub lookahead_bytes: u64,
    // Micro-profiling breakdown (wall-clock seconds inside `fetch_experts_batch_with_lookahead`)
    pub prof_la_wait_s: f64,
    pub prof_l2_copy_s: f64,
    pub prof_la_copy_s: f64,
    pub prof_l2_admit_s: f64,
    pub prof_l2_admit_deferred_s: f64,
    pub prof_l3_seek_ns: u64,
    pub prof_l3_bounce_ns: u64,
}

/// On-disk layout of one MoE layer's stacked expert tensors (`[gate, up, down]` for 3-tensor SwiGLU MoE,
/// or `[up, down]` for 2-tensor MoE such as NemoChonk). Entries at index `>= n_tensors` are zero.
#[derive(Clone, Copy, Debug)]
pub struct LayerDiskDesc {
    pub n_tensors: usize,
    pub shard_idx: [usize; 3],
    pub base_off: [u64; 3],
    pub slice_bytes: [u64; 3],
    pub total_bytes: [u64; 3],
    pub n_expert: usize,
}

impl LayerDiskDesc {
    pub fn expert_bytes(&self) -> usize {
        (0..self.n_tensors).map(|k| self.slice_bytes[k] as usize).sum()
    }
}

/// Page-aligned scratch buffer for `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` reads.
struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

// SAFETY: `AlignedBuf` owns its heap allocation exclusively and is never aliased across threads.
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(min_bytes: usize) -> Self {
        let cap = min_bytes.max(ALIGN).next_multiple_of(ALIGN);
        let layout = Layout::from_size_align(cap, ALIGN).expect("aligned layout");
        // SAFETY: `cap >= ALIGN > 0` and `ALIGN` is a power of two.
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null(), "out of memory allocating {cap}-byte aligned buffer");
        Self { ptr, cap }
    }

    fn ensure(&mut self, min_bytes: usize) {
        if min_bytes <= self.cap {
            return;
        }
        let next = min_bytes.next_multiple_of(ALIGN);
        *self = Self::new(next);
    }

    fn slice_mut(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.cap);
        // SAFETY: `len <= self.cap` and `self.ptr` is valid for `self.cap` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, ALIGN).expect("aligned layout");
        // SAFETY: `self.ptr` was allocated with this exact `layout`.
        unsafe { dealloc(self.ptr, layout) };
    }
}

/// OS-backed memory chunk whose physical pages and commit charge are returned immediately on `Drop`.
struct OsChunk {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `OsChunk` exclusively owns its virtual memory region; `&OsChunk` only exposes immutable slices.
unsafe impl Send for OsChunk {}
unsafe impl Sync for OsChunk {}

#[cfg(windows)]
mod win_mem {
    use std::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const LOW_MEMORY_RESOURCE_NOTIFICATION: i32 = 0;

    pub const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    pub const ERROR_IO_PENDING: u32 = 997;
    pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
    pub const INFINITE: u32 = 0xFFFF_FFFF;

    #[repr(C)]
    pub struct Overlapped {
        pub internal: usize,
        pub internal_high: usize,
        pub offset: u32,
        pub offset_high: u32,
        pub h_event: *mut c_void,
    }

    extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        pub fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        pub fn CreateMemoryResourceNotification(notification_type: i32) -> *mut c_void;
        pub fn QueryMemoryResourceNotification(handle: *mut c_void, resource_state: *mut i32) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
        pub fn CreateEventW(sec: *mut c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
        pub fn ResetEvent(handle: *mut c_void) -> i32;
        pub fn ReadFile(file: *mut c_void, buf: *mut c_void, n_bytes: u32, n_read: *mut u32, overlapped: *mut Overlapped) -> i32;
        pub fn GetOverlappedResult(file: *mut c_void, overlapped: *mut Overlapped, n_transferred: *mut u32, wait: i32) -> i32;
        pub fn WaitForMultipleObjects(count: u32, handles: *const *mut c_void, wait_all: i32, ms: u32) -> u32;
        pub fn GetLastError() -> u32;
    }
}

/// Pool of reusable Win32 manual-reset events and 4K-aligned buffers for burst `FILE_FLAG_OVERLAPPED` NVMe reads.
#[cfg(windows)]
struct OverlappedPool {
    events: Vec<*mut std::ffi::c_void>,
    bufs: Vec<AlignedBuf>,
}

#[cfg(windows)]
// SAFETY: `OverlappedPool` exclusively owns its event handles and aligned buffers and is never shared concurrently.
unsafe impl Send for OverlappedPool {}

#[cfg(windows)]
impl OverlappedPool {
    const MAX_SLOTS: usize = 32;

    fn new() -> Self {
        Self {
            events: Vec::new(),
            bufs: Vec::new(),
        }
    }

    fn ensure_slots(&mut self, n: usize, min_buf_bytes: usize) -> bool {
        let want = n.min(Self::MAX_SLOTS);
        while self.events.len() < want {
            // SAFETY: creating an unnamed manual-reset Win32 event.
            let h = unsafe { win_mem::CreateEventW(std::ptr::null_mut(), 1, 0, std::ptr::null()) };
            if h.is_null() {
                return false;
            }
            self.events.push(h);
            self.bufs.push(AlignedBuf::new(min_buf_bytes.max(ALIGN)));
        }
        for b in &mut self.bufs[..want] {
            b.ensure(min_buf_bytes);
        }
        true
    }
}

#[cfg(windows)]
impl Drop for OverlappedPool {
    fn drop(&mut self) {
        for &h in &self.events {
            if !h.is_null() {
                // SAFETY: `h` was returned by `CreateEventW`.
                unsafe {
                    win_mem::CloseHandle(h);
                }
            }
        }
    }
}

#[cfg(windows)]
fn overlapped_io_enabled() -> bool {
    // Opt-in (`OCAK_EXPERT_OVERLAPPED_IO=1`): DRAM-less OEM NVMe drives (e.g. Micron 2450) perform better
    // with 4-thread rayon reads (~1.77 GB/s) than 10+ concurrent overlapped reads (~1.54 GB/s).
    matches!(
        std::env::var("OCAK_EXPERT_OVERLAPPED_IO").as_deref(),
        Ok("1") | Ok("on") | Ok("true")
    )
}

impl OsChunk {
    fn new(len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        #[cfg(windows)]
        {
            // SAFETY: requesting anonymous RW memory of `len` bytes from the OS.
            let p = unsafe {
                win_mem::VirtualAlloc(
                    std::ptr::null_mut(),
                    len,
                    win_mem::MEM_COMMIT | win_mem::MEM_RESERVE,
                    win_mem::PAGE_READWRITE,
                )
            };
            if p.is_null() {
                return None;
            }
            Some(Self { ptr: p as *mut u8, len })
        }
        #[cfg(unix)]
        {
            // SAFETY: requesting anonymous private RW mapping of `len` bytes from the OS.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return None;
            }
            Some(Self { ptr: p as *mut u8, len })
        }
        #[cfg(not(any(windows, unix)))]
        {
            let layout = Layout::from_size_align(len, ALIGN).ok()?;
            // SAFETY: `len > 0` and `ALIGN` is a power of two.
            let p = unsafe { alloc(layout) };
            if p.is_null() {
                return None;
            }
            Some(Self { ptr: p, len })
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is exclusively owned and valid for `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for OsChunk {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        #[cfg(windows)]
        // SAFETY: `self.ptr` was returned by `VirtualAlloc` with `MEM_RESERVE`; `MEM_RELEASE` requires size = 0.
        unsafe {
            win_mem::VirtualFree(self.ptr as *mut _, 0, win_mem::MEM_RELEASE);
        }
        #[cfg(unix)]
        // SAFETY: `self.ptr` and `self.len` match the `mmap` allocation.
        unsafe {
            libc::munmap(self.ptr as *mut _, self.len);
        }
        #[cfg(not(any(windows, unix)))]
        unsafe {
            let layout = Layout::from_size_align(self.len, ALIGN).expect("aligned layout");
            dealloc(self.ptr, layout);
        }
    }
}

/// Non-blocking Windows kernel low-memory signal (`LowMemoryResourceNotification`), stubbed on other OSes.
struct LowMemWatcher {
    #[cfg(windows)]
    handle: *mut std::ffi::c_void,
}

// SAFETY: Windows kernel notification handles are safe to send across threads.
unsafe impl Send for LowMemWatcher {}

impl LowMemWatcher {
    fn new() -> Self {
        #[cfg(windows)]
        {
            // SAFETY: valid notification enum constant (0 = LowMemoryResourceNotification).
            let handle = unsafe { win_mem::CreateMemoryResourceNotification(win_mem::LOW_MEMORY_RESOURCE_NOTIFICATION) };
            Self { handle }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }

    fn is_low(&self) -> bool {
        #[cfg(windows)]
        {
            if self.handle.is_null() {
                return false;
            }
            let mut state: i32 = 0;
            // SAFETY: `self.handle` is a valid memory resource notification handle.
            let ok = unsafe { win_mem::QueryMemoryResourceNotification(self.handle, &mut state) };
            ok != 0 && state != 0
        }
        #[cfg(not(windows))]
        {
            false
        }
    }
}

impl Drop for LowMemWatcher {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `CreateMemoryResourceNotification`.
            unsafe {
                win_mem::CloseHandle(self.handle);
            }
        }
    }
}

struct ShardFile {
    file: File,
    #[cfg(windows)]
    overlapped_file: Option<File>,
    path: PathBuf,
    direct: bool,
}

/// Policy for direct I/O (`OCAK_EXPERT_DIRECT_IO` / `OCAK_EXPERT_PREFILL_DIRECT_IO`: `auto` | `1` | `0`, default `auto`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum DirectIoMode {
    /// Use buffered reads when host available RAM can comfortably hold the disk-cached expert weights plus the
    /// OS reserve and baseline L2 allocation (letting the OS page cache serve warm experts); otherwise use
    /// `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` to avoid page-cache pressure on memory-constrained machines.
    Auto,
    /// Always use `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`.
    On,
    /// Always use buffered reads.
    Off,
}

impl DirectIoMode {
    fn from_env_var(var: &str) -> Self {
        match std::env::var(var).as_deref() {
            Ok("0") | Ok("off") | Ok("false") => Self::Off,
            Ok("1") | Ok("on") | Ok("true") => Self::On,
            _ => Self::Auto,
        }
    }
}

/// Resolves whether L3 disk reads should bypass the OS page cache (`true` = direct I/O, `false` = buffered).
fn resolve_direct_io(mode: DirectIoMode, avail_bytes: u64, total_expert_bytes: u64, policy: RamBudgetPolicy) -> bool {
    match mode {
        DirectIoMode::On => true,
        DirectIoMode::Off => false,
        DirectIoMode::Auto => {
            if avail_bytes == 0 || total_expert_bytes == 0 {
                return true;
            }
            // Fixed L2 policies (`OCAK_EXPERT_RAM_MB=0` or fixed N) leave `policy.reserve_bytes == 0`, so still
            // enforce the default OS reserve when deciding whether buffered page-cache reads are safe.
            let reserve = if policy.dynamic {
                policy.reserve_bytes
            } else {
                DEFAULT_EXPERT_RAM_RESERVE_MB << 20
            };
            // Dynamic L2 starts at `min_bytes` and shrinks automatically under pressure; fixed L2 commits `max_bytes` up front.
            let l2_floor = if policy.dynamic { policy.min_bytes } else { policy.max_bytes };
            let need = total_expert_bytes.saturating_add(reserve).saturating_add(l2_floor);
            avail_bytes < need
        }
    }
}

fn prefill_async_enabled() -> bool {
    std::env::var("OCAK_EXPERT_PREFILL_ASYNC").as_deref() != Ok("0")
}

fn defer_l2_admit_enabled() -> bool {
    !matches!(std::env::var("OCAK_DEFER_L2_ADMIT").as_deref(), Ok("0") | Ok("off") | Ok("false"))
}

fn l3_max_threads() -> usize {
    std::env::var("OCAK_EXPERT_L3_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(6, |n| n.clamp(1, 16))
}

fn open_prefill_shard(path: &Path, want_direct: bool) -> Result<ShardFile, EngineError> {
    if want_direct {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
            const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
            if let Ok(file) = OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)
                .open(path)
            {
                return Ok(ShardFile {
                    file,
                    #[cfg(windows)]
                    overlapped_file: None,
                    path: path.to_path_buf(),
                    direct: true,
                });
            }
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            if let Ok(file) = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
                return Ok(ShardFile {
                    file,
                    path: path.to_path_buf(),
                    direct: true,
                });
            }
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_SEQUENTIAL_SCAN)
            .open(path)
            .map_err(|e| EngineError::Backend(format!("open {}: {e}", path.display())))?;
        Ok(ShardFile {
            file,
            overlapped_file: None,
            path: path.to_path_buf(),
            direct: false,
        })
    }
    #[cfg(not(windows))]
    {
        let file = File::open(path).map_err(|e| EngineError::Backend(format!("open {}: {e}", path.display())))?;
        Ok(ShardFile {
            file,
            path: path.to_path_buf(),
            direct: false,
        })
    }
}

fn open_shard(path: &Path, want_direct: bool) -> Result<ShardFile, EngineError> {
    if want_direct {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
            const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
            if let Ok(file) = OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
                .open(path)
            {
                let overlapped_file = if overlapped_io_enabled() {
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | win_mem::FILE_FLAG_OVERLAPPED)
                        .open(path)
                        .ok()
                } else {
                    None
                };
                return Ok(ShardFile {
                    file,
                    overlapped_file,
                    path: path.to_path_buf(),
                    direct: true,
                });
            }
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            if let Ok(file) = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
                return Ok(ShardFile {
                    file,
                    path: path.to_path_buf(),
                    direct: true,
                });
            }
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_RANDOM_ACCESS)
            .open(path)
            .map_err(|e| EngineError::Backend(format!("open {}: {e}", path.display())))?;
        Ok(ShardFile {
            file,
            overlapped_file: None,
            path: path.to_path_buf(),
            direct: false,
        })
    }
    #[cfg(not(windows))]
    {
        let file = File::open(path).map_err(|e| EngineError::Backend(format!("open {}: {e}", path.display())))?;
        Ok(ShardFile {
            file,
            path: path.to_path_buf(),
            direct: false,
        })
    }
}

fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
    while !dst.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, dst, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, dst, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading expert slice",
            ));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Reads `[offset .. offset + dst.len()]` from `shard`, aligning to `ALIGN` when `shard.direct` is set.
fn read_shard_slice(shard: &ShardFile, offset: u64, dst: &mut [u8], bounce: &mut AlignedBuf) -> Result<(), EngineError> {
    read_shard_slice_timed(shard, offset, dst, bounce, None, None)
}

fn read_shard_slice_timed(
    shard: &ShardFile,
    offset: u64,
    dst: &mut [u8],
    bounce: &mut AlignedBuf,
    seek_ns: Option<&AtomicU64>,
    copy_ns: Option<&AtomicU64>,
) -> Result<(), EngineError> {
    if dst.is_empty() {
        return Ok(());
    }
    if !shard.direct {
        let ts = seek_ns.map(|_| Instant::now());
        let r =
            read_exact_at(&shard.file, offset, dst).map_err(|e| EngineError::Backend(format!("disk expert read failed at {offset}: {e}")));
        if let (Some(a), Some(t)) = (seek_ns, ts) {
            a.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        return r;
    }
    let aligned_off = (offset / ALIGN as u64) * ALIGN as u64;
    let skip = (offset - aligned_off) as usize;
    let aligned_len = (skip + dst.len()).next_multiple_of(ALIGN);
    bounce.ensure(aligned_len);
    let buf = bounce.slice_mut(aligned_len);
    // For EOF-adjacent direct reads, the last read can return fewer than `aligned_len` bytes if the file
    // length is not a multiple of `ALIGN`, as long as it covers `skip + dst.len()`.
    let need = skip + dst.len();
    let mut got = 0usize;
    let ts = seek_ns.map(|_| Instant::now());
    while got < need {
        // A short direct read can leave `aligned_off + got` (and `&mut buf[got..]`) unaligned to `ALIGN`,
        // which `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` refuses with EINVAL; fall back to a buffered read for the rest.
        if got > 0 && !got.is_multiple_of(ALIGN) {
            let buffered = File::open(&shard.path)
                .map_err(|e| EngineError::Backend(format!("buffered fallback open {}: {e}", shard.path.display())))?;
            read_exact_at(&buffered, aligned_off + got as u64, &mut buf[got..need])
                .map_err(|e| EngineError::Backend(format!("buffered fallback read failed at {}: {e}", aligned_off + got as u64)))?;
            break;
        }
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(&shard.file, &mut buf[got..], aligned_off + got as u64);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(&shard.file, &mut buf[got..], aligned_off + got as u64);
        let n = r.map_err(|e| EngineError::Backend(format!("direct disk expert read failed at {aligned_off}: {e}")))?;
        if n == 0 {
            return Err(EngineError::Backend(format!(
                "unexpected EOF reading direct expert slice at {offset} (got {got}/{need})"
            )));
        }
        got += n;
    }
    if let (Some(a), Some(t)) = (seek_ns, ts) {
        a.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let tc = copy_ns.map(|_| Instant::now());
    dst.copy_from_slice(&buf[skip..skip + dst.len()]);
    if let (Some(a), Some(t)) = (copy_ns, tc) {
        a.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    Ok(())
}

thread_local! {
    /// Per-worker reusable page-aligned bounce buffer for parallel L3 NVMe reads (zero alloc/free per token).
    static WORKER_BOUNCE: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::new(4 << 20));
}

/// Reads a large sequential byte range while saturating NVMe bandwidth with bounded bounce memory.
/// On Unix, lock-free `pread` (`read_at`) across up to 4 contiguous bands saturates PCIe Gen4 `O_DIRECT`
/// queue depth (~4.7 GB/s on SN770); on Windows, a single sequential 16 MiB stream preserves
/// `FILE_FLAG_SEQUENTIAL_SCAN` throughput (~2.3 GB/s) without contending on the synchronous handle lock.
fn read_shard_chunked(shard: &ShardFile, offset: u64, dst: &mut [u8], bounce: &mut AlignedBuf) -> Result<(), EngineError> {
    #[cfg(unix)]
    {
        const STEP: usize = 4 << 20;
        let n_threads = l3_max_threads().min(4);
        if n_threads >= 2 && dst.len() >= 4 * STEP {
            let band_sz = dst.len().div_ceil(n_threads).next_multiple_of(ALIGN);
            return dst
                .par_chunks_mut(band_sz)
                .enumerate()
                .try_for_each(|(bi, mut band)| -> Result<(), EngineError> {
                    let mut cur_off = offset + (bi as u64) * (band_sz as u64);
                    WORKER_BOUNCE.with(|cell| {
                        let mut local_bounce = cell.borrow_mut();
                        while !band.is_empty() {
                            let take = band.len().min(STEP);
                            let (head, tail) = band.split_at_mut(take);
                            read_shard_slice(shard, cur_off, head, &mut local_bounce)?;
                            cur_off += take as u64;
                            band = tail;
                        }
                        Ok(())
                    })
                });
        }
    }
    let mut cur_off = offset;
    let mut rem = dst;
    while !rem.is_empty() {
        let take = rem.len().min(16 << 20);
        let (head, tail) = rem.split_at_mut(take);
        read_shard_slice(shard, cur_off, head, bounce)?;
        cur_off += take as u64;
        rem = tail;
    }
    Ok(())
}

/// Asynchronous NVMe -> `SharedBuffer` prefetcher overlapping layer `il + 1` disk reads with layer `il` GPU compute.
/// Ownership of each `SharedBuffer` travels through `mpsc` channels so zero data race is possible.
pub struct PrefillPrefetcher {
    work_tx: Option<mpsc::Sender<(SharedBuffer, usize)>>,
    ready_rx: mpsc::Receiver<Result<(SharedBuffer, usize, [u64; 3], [u64; 3], f64), EngineError>>,
    pending: VecDeque<usize>,
    n_bufs: usize,
    worker: Option<JoinHandle<()>>,
}

impl PrefillPrefetcher {
    pub fn is_double_buffered(&self) -> bool {
        self.n_bufs >= 2
    }

    /// Waits for the prefetched `SharedBuffer` of layer `expected_il`.
    pub fn take_layer(&mut self, expected_il: usize) -> Result<(SharedBuffer, [u64; 3], [u64; 3], f64), EngineError> {
        let res = self
            .ready_rx
            .recv()
            .map_err(|_| EngineError::Backend("prefill NVMe prefetch worker exited unexpectedly".into()))??;
        let (sb, got_il, offs, lens, read_s) = res;
        if got_il != expected_il {
            return Err(EngineError::Backend(format!(
                "prefill prefetcher layer mismatch: expected {expected_il}, got {got_il}"
            )));
        }
        Ok((sb, offs, lens, read_s))
    }

    /// Returns `sb` to the background worker to prefetch the next queued layer (or drops it immediately when done).
    pub fn recycle(&mut self, sb: SharedBuffer) {
        if let Some(next_il) = self.pending.pop_front() {
            if let Some(tx) = &self.work_tx {
                let _ = tx.send((sb, next_il));
            }
        }
    }
}

impl Drop for PrefillPrefetcher {
    fn drop(&mut self) {
        self.work_tx.take();
        while self.ready_rx.recv().is_ok() {}
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Asynchronous per-tensor NVMe -> `SharedBuffer` prefetcher: prefetches `(layer, tensor_idx)` one tensor at a time
/// (~500 MiB per buffer on NemoChonk IQ2_S instead of 1 GiB/layer), keeping double-buffering active even on 16 GiB RAM
/// and overlapping GPU compute on `up` with NVMe reads of `down` (and `down` with next layer's `up`).
pub struct TensorPrefillPrefetcher {
    work_tx: Option<mpsc::Sender<(SharedBuffer, usize, usize)>>,
    ready_rx: mpsc::Receiver<Result<(SharedBuffer, usize, usize, u64, f64), EngineError>>,
    pending: VecDeque<(usize, usize)>,
    n_bufs: usize,
    worker: Option<JoinHandle<()>>,
}

impl TensorPrefillPrefetcher {
    pub fn is_double_buffered(&self) -> bool {
        self.n_bufs >= 2
    }

    /// Waits for the prefetched `SharedBuffer` of `(expected_il, expected_k)` and returns `(sb, len_bytes, read_s)`.
    pub fn take_tensor(&mut self, expected_il: usize, expected_k: usize) -> Result<(SharedBuffer, u64, f64), EngineError> {
        let res = self
            .ready_rx
            .recv()
            .map_err(|_| EngineError::Backend("tensor prefill NVMe prefetch worker exited unexpectedly".into()))??;
        let (sb, got_il, got_k, len, read_s) = res;
        if got_il != expected_il || got_k != expected_k {
            return Err(EngineError::Backend(format!(
                "tensor prefill prefetcher mismatch: expected ({expected_il}, {expected_k}), got ({got_il}, {got_k})"
            )));
        }
        Ok((sb, len, read_s))
    }

    /// Returns `sb` to the background worker to prefetch the next queued `(layer, tensor_idx)`.
    pub fn recycle(&mut self, sb: SharedBuffer) {
        if let Some((next_il, next_k)) = self.pending.pop_front() {
            if let Some(tx) = &self.work_tx {
                let _ = tx.send((sb, next_il, next_k));
            }
        }
    }
}

impl Drop for TensorPrefillPrefetcher {
    fn drop(&mut self) {
        self.work_tx.take();
        while self.ready_rx.recv().is_ok() {}
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Result returned by [`LookaheadPrefetcher`] after reading `expert_ids` for layer `il` into `buf`.
struct LookaheadDone {
    il: usize,
    expert_ids: Vec<usize>,
    buf: Vec<u8>,
    exp_bytes: usize,
}

/// Persistent background NVMe prefetcher for single-token inter-layer lookahead (`li -> next_moe`).
/// Transfers ownership of its reusable `Vec<u8>` buffer across `mpsc` channels so zero data race is possible,
/// and never mutates L2 RAM (false positives are simply discarded).
struct LookaheadPrefetcher {
    work_tx: Option<mpsc::Sender<(usize, Vec<usize>, Vec<u8>)>>,
    ready_rx: mpsc::Receiver<Result<LookaheadDone, EngineError>>,
    buf: Option<Vec<u8>>,
    in_flight: bool,
    pending_il: usize,
    pending_eids: Vec<usize>,
    worker: Option<JoinHandle<()>>,
}

impl LookaheadPrefetcher {
    fn spawn(shards: Arc<Vec<ShardFile>>, layers: Arc<Vec<Option<LayerDiskDesc>>>) -> Self {
        let (work_tx, work_rx) = mpsc::channel::<(usize, Vec<usize>, Vec<u8>)>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<LookaheadDone, EngineError>>();
        // Private 2-thread rayon pool isolated from the global pool so background lookahead reads
        // can NEVER contend with or deadlock against foreground `fetch_experts_batch_with_lookahead`.
        let la_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(l3_max_threads().min(2))
            .thread_name(|i| format!("ocak-la-{i}"))
            .build()
            .ok();
        let worker = std::thread::spawn(move || {
            while let Ok((il, expert_ids, mut buf)) = work_rx.recv() {
                let res = (|| -> Result<LookaheadDone, EngineError> {
                    let desc = layers
                        .get(il)
                        .and_then(|d| *d)
                        .ok_or_else(|| EngineError::Backend(format!("lookahead layer {il} is not DiskCached")))?;
                    let exp_bytes = desc.expert_bytes();
                    let need = expert_ids.len() * exp_bytes;
                    if buf.len() < need {
                        buf.resize(need, 0);
                    }
                    let mut slice_tasks: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(expert_ids.len() * desc.n_tensors);
                    let mut rem = &mut buf[..need];
                    for &e_id in &expert_ids {
                        let (exp_dst, next_rem) = rem.split_at_mut(exp_bytes);
                        rem = next_rem;
                        let e = e_id as u64;
                        let mut erem = exp_dst;
                        for k in 0..desc.n_tensors {
                            let len = desc.slice_bytes[k] as usize;
                            let (dst_k, tail) = erem.split_at_mut(len);
                            erem = tail;
                            slice_tasks.push((desc.shard_idx[k], desc.base_off[k] + e * desc.slice_bytes[k], dst_k));
                        }
                    }
                    if slice_tasks.len() == 1 || la_pool.is_none() {
                        WORKER_BOUNCE.with(|cell| {
                            let mut local_bounce = cell.borrow_mut();
                            for (s_idx, off, dst_k) in slice_tasks.iter_mut() {
                                read_shard_slice(&shards[*s_idx], *off, dst_k, &mut local_bounce)?;
                            }
                            Ok::<(), EngineError>(())
                        })?;
                    } else if let Some(pool) = la_pool.as_ref() {
                        let n_threads = slice_tasks.len().min(pool.current_num_threads().max(1));
                        let chunk_sz = slice_tasks.len().div_ceil(n_threads);
                        pool.install(|| {
                            slice_tasks
                                .par_chunks_mut(chunk_sz)
                                .try_for_each(|part| -> Result<(), EngineError> {
                                    WORKER_BOUNCE.with(|cell| {
                                        let mut local_bounce = cell.borrow_mut();
                                        for (s_idx, off, dst_k) in part.iter_mut() {
                                            read_shard_slice(&shards[*s_idx], *off, dst_k, &mut local_bounce)?;
                                        }
                                        Ok(())
                                    })
                                })
                        })?;
                    }
                    Ok(LookaheadDone {
                        il,
                        expert_ids,
                        buf,
                        exp_bytes,
                    })
                })();
                if ready_tx.send(res).is_err() {
                    break;
                }
            }
        });
        Self {
            work_tx: Some(work_tx),
            ready_rx,
            buf: Some(Vec::new()),
            in_flight: false,
            pending_il: 0,
            pending_eids: Vec::new(),
            worker: Some(worker),
        }
    }

    fn submit(&mut self, il: usize, expert_ids: Vec<usize>) {
        debug_assert!(!self.in_flight);
        let buf = self.buf.take().unwrap_or_default();
        self.pending_il = il;
        self.pending_eids.clear();
        self.pending_eids.extend_from_slice(&expert_ids);
        if let Some(tx) = &self.work_tx {
            if tx.send((il, expert_ids, buf)).is_ok() {
                self.in_flight = true;
            } else {
                self.pending_eids.clear();
            }
        }
    }

    fn take(&mut self) -> Result<Option<LookaheadDone>, EngineError> {
        if !self.in_flight {
            return Ok(None);
        }
        self.in_flight = false;
        self.pending_eids.clear();
        let done = self
            .ready_rx
            .recv()
            .map_err(|_| EngineError::Backend("lookahead NVMe worker exited unexpectedly".into()))??;
        Ok(Some(done))
    }

    fn recycle(&mut self, buf: Vec<u8>) {
        self.buf = Some(buf);
    }
}

impl Drop for LookaheadPrefetcher {
    fn drop(&mut self) {
        self.work_tx.take();
        if self.in_flight {
            let _ = self.ready_rx.recv();
            self.in_flight = false;
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Chunked, OS-backed O(1) LRU RAM pool holding full `(gate, up, down)` expert records across all layers.
/// Grows by allocating independent `OsChunk`s and shrinks by evicting the globally coldest LRU entries,
/// relocating any warm entries out of the tail chunk, and immediately returning that chunk to the OS.
struct ExpertRamCache {
    chunks: Vec<OsChunk>,
    slot_stride: usize,
    slots_per_chunk: usize,
    free_slots: Vec<u32>,
    index: HashMap<(u16, u16), u32>,
    owners: Vec<Option<(u16, u16)>>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32, // MRU
    tail: u32, // LRU
}

impl ExpertRamCache {
    fn new_chunked(initial_bytes: u64, slot_stride: usize, chunk_target_bytes: usize) -> Self {
        if slot_stride == 0 {
            return Self {
                chunks: Vec::new(),
                slot_stride: 0,
                slots_per_chunk: 0,
                free_slots: Vec::new(),
                index: HashMap::new(),
                owners: Vec::new(),
                prev: Vec::new(),
                next: Vec::new(),
                head: SENTINEL,
                tail: SENTINEL,
            };
        }
        let slots_per_chunk = (chunk_target_bytes / slot_stride).max(1);
        let chunk_bytes = slots_per_chunk * slot_stride;
        let init_chunks = if initial_bytes < slot_stride as u64 {
            0
        } else {
            ((initial_bytes as usize) / chunk_bytes).max(1)
        };
        let mut cache = Self {
            chunks: Vec::with_capacity(init_chunks),
            slot_stride,
            slots_per_chunk,
            free_slots: Vec::new(),
            index: HashMap::with_capacity(init_chunks * slots_per_chunk),
            owners: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            head: SENTINEL,
            tail: SENTINEL,
        };
        for _ in 0..init_chunks {
            if !cache.grow_one_chunk() {
                break;
            }
        }
        cache
    }

    fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    fn chunk_bytes(&self) -> u64 {
        (self.slots_per_chunk * self.slot_stride) as u64
    }

    fn capacity_slots(&self) -> usize {
        self.chunks.len() * self.slots_per_chunk
    }

    fn capacity_bytes(&self) -> u64 {
        (self.capacity_slots() * self.slot_stride) as u64
    }

    fn is_full(&self) -> bool {
        self.free_slots.is_empty()
    }

    /// Allocates one new `OsChunk` and pushes its slots onto `free_slots`. Zero-copy.
    fn grow_one_chunk(&mut self) -> bool {
        if self.slot_stride == 0 || self.slots_per_chunk == 0 {
            return false;
        }
        let base = self.capacity_slots();
        let new_total = base.saturating_add(self.slots_per_chunk);
        if new_total >= SENTINEL as usize {
            return false;
        }
        let bytes = self.slots_per_chunk * self.slot_stride;
        let Some(chunk) = OsChunk::new(bytes) else {
            return false;
        };
        self.chunks.push(chunk);
        self.owners.resize(new_total, None);
        self.prev.resize(new_total, SENTINEL);
        self.next.resize(new_total, SENTINEL);
        // Push in reverse so lowest-indexed slots are consumed first (keeps lower chunks packed).
        self.free_slots.reserve(self.slots_per_chunk);
        for s in (base..new_total).rev() {
            self.free_slots.push(s as u32);
        }
        true
    }

    /// Evicts the globally coldest `slots_per_chunk` entries as needed, relocates any still-hot entries
    /// residing in the last chunk into lower chunks, and immediately returns the last chunk to the OS.
    fn shrink_one_chunk(&mut self) -> bool {
        if self.chunks.is_empty() {
            return false;
        }
        let last_idx = self.chunks.len() - 1;
        let base = last_idx * self.slots_per_chunk;
        if last_idx == 0 {
            self.index.clear();
            self.owners.clear();
            self.prev.clear();
            self.next.clear();
            self.free_slots.clear();
            self.head = SENTINEL;
            self.tail = SENTINEL;
            self.chunks.pop();
            return true;
        }

        // 1. Discard free slots belonging to the chunk being dropped.
        self.free_slots.retain(|&s| (s as usize) < base);

        // 2. Count occupied slots in the tail chunk; evict globally coldest LRU victims until
        //    enough low-chunk free slots exist to relocate every surviving hot entry.
        let mut occ_high = self.owners[base..].iter().filter(|o| o.is_some()).count();
        while self.free_slots.len() < occ_high {
            let victim = self.tail;
            if victim == SENTINEL {
                break;
            }
            if let Some(old_key) = self.owners[victim as usize].take() {
                self.index.remove(&old_key);
            }
            self.detach(victim);
            if (victim as usize) < base {
                self.free_slots.push(victim);
            } else {
                occ_high -= 1;
            }
        }

        // 3. Relocate surviving hot entries from the tail chunk into free slots in lower chunks,
        //    preserving their exact position in the LRU list.
        let spc = self.slots_per_chunk;
        let stride = self.slot_stride;
        let end = base + spc;
        for s_high in base..end {
            let Some(key) = self.owners[s_high].take() else { continue };
            let s_low = self.free_slots.pop().expect("low free slot guaranteed after eviction");
            let low_u = s_low as usize;
            debug_assert!(low_u < base);

            let dst_chunk = low_u / spc;
            let dst_off = (low_u % spc) * stride;
            let src_off = (s_high - base) * stride;
            {
                let (low_chunks, high_slice) = self.chunks.split_at_mut(last_idx);
                let src = &high_slice[0].as_slice()[src_off..src_off + stride];
                let dst = &mut low_chunks[dst_chunk].as_mut_slice()[dst_off..dst_off + stride];
                dst.copy_from_slice(src);
            }

            // Splice `s_low` into `s_high`'s exact LRU position.
            let p = self.prev[s_high];
            let n = self.next[s_high];
            self.prev[low_u] = p;
            self.next[low_u] = n;
            if p != SENTINEL {
                self.next[p as usize] = s_low;
            } else {
                self.head = s_low;
            }
            if n != SENTINEL {
                self.prev[n as usize] = s_low;
            } else {
                self.tail = s_low;
            }
            self.prev[s_high] = SENTINEL;
            self.next[s_high] = SENTINEL;
            self.owners[low_u] = Some(key);
            self.index.insert(key, s_low);
        }

        // 4. Truncate metadata and immediately release the tail `OsChunk` to the OS.
        self.owners.truncate(base);
        self.prev.truncate(base);
        self.next.truncate(base);
        self.chunks.pop();
        true
    }

    fn detach(&mut self, slot: u32) {
        let s = slot as usize;
        let p = self.prev[s];
        let n = self.next[s];
        if p != SENTINEL {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != SENTINEL {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[s] = SENTINEL;
        self.next[s] = SENTINEL;
    }

    fn push_front(&mut self, slot: u32) {
        let s = slot as usize;
        self.prev[s] = SENTINEL;
        self.next[s] = self.head;
        if self.head != SENTINEL {
            self.prev[self.head as usize] = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    fn touch(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        self.detach(slot);
        self.push_front(slot);
    }

    #[inline]
    fn slot_slice(&self, slot: u32) -> &[u8] {
        let s = slot as usize;
        let c = s / self.slots_per_chunk;
        let off = (s % self.slots_per_chunk) * self.slot_stride;
        &self.chunks[c].as_slice()[off..off + self.slot_stride]
    }

    #[inline]
    fn slot_slice_mut(&mut self, slot: u32) -> &mut [u8] {
        let s = slot as usize;
        let c = s / self.slots_per_chunk;
        let off = (s % self.slots_per_chunk) * self.slot_stride;
        &mut self.chunks[c].as_mut_slice()[off..off + self.slot_stride]
    }

    fn get(&mut self, key: (u16, u16)) -> Option<&[u8]> {
        let &slot = self.index.get(&key)?;
        self.touch(slot);
        Some(self.slot_slice(slot))
    }

    /// Touches `key` to MRU and returns its slot id without copying data (so copies can run in parallel).
    #[inline]
    fn get_slot_touch(&mut self, key: (u16, u16)) -> Option<u32> {
        let &slot = self.index.get(&key)?;
        self.touch(slot);
        Some(slot)
    }

    /// Allocates or evicts a slot id for `key` using O(1) sampled LFU-LRU eviction without writing data yet.
    fn alloc_slot_id_lfu<F>(&mut self, key: (u16, u16), mut freq_of: F) -> Option<u32>
    where
        F: FnMut(u16, u16) -> u16,
    {
        const SAMPLE_K: usize = 4;
        if self.capacity_slots() == 0 {
            return None;
        }
        let slot = if let Some(&existing) = self.index.get(&key) {
            self.touch(existing);
            existing
        } else if let Some(s) = self.free_slots.pop() {
            self.owners[s as usize] = Some(key);
            self.index.insert(key, s);
            self.push_front(s);
            s
        } else {
            let mut cur = self.tail;
            if cur == SENTINEL {
                return None;
            }
            let mut victim = cur;
            let mut best_freq = u16::MAX;
            for _ in 0..SAMPLE_K {
                if cur == SENTINEL {
                    break;
                }
                let f = self.owners[cur as usize].map_or(0, |(l, e)| freq_of(l, e));
                if f < best_freq {
                    best_freq = f;
                    victim = cur;
                    if f == 0 {
                        break;
                    }
                }
                cur = self.prev[cur as usize];
            }
            if let Some(old_key) = self.owners[victim as usize].take() {
                self.index.remove(&old_key);
            }
            self.detach(victim);
            self.owners[victim as usize] = Some(key);
            self.index.insert(key, victim);
            self.push_front(victim);
            victim
        };
        Some(slot)
    }

    /// Copies multiple `(slot_id, src)` payloads into `OsChunk` memory in parallel when all slot ids are distinct.
    fn write_slots_parallel(&mut self, writes: &[(u32, &[u8])]) {
        if writes.is_empty() {
            return;
        }
        if writes.len() == 1 {
            let (slot, src) = writes[0];
            self.slot_slice_mut(slot)[..src.len()].copy_from_slice(src);
            return;
        }
        // Check pairwise distinctness (`writes.len() <= 24` -> <300 u32 compares, ~20 ns) before parallel raw writes.
        let mut distinct = true;
        'chk: for i in 0..writes.len() {
            for j in (i + 1)..writes.len() {
                if writes[i].0 == writes[j].0 {
                    distinct = false;
                    break 'chk;
                }
            }
        }
        if !distinct {
            for &(slot, src) in writes {
                self.slot_slice_mut(slot)[..src.len()].copy_from_slice(src);
            }
            return;
        }
        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut u8);
        // SAFETY: all destination slot ranges below are non-overlapping (`distinct == true`) and within valid chunks.
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}

        let spc = self.slots_per_chunk;
        let stride = self.slot_stride;
        let tasks: Vec<(SendMutPtr, &[u8])> = writes
            .iter()
            .map(|&(slot, src)| {
                let s = slot as usize;
                let c = s / spc;
                let off = (s % spc) * stride;
                debug_assert!(src.len() <= stride && off + src.len() <= self.chunks[c].len);
                // SAFETY: `off + src.len() <= self.chunks[c].len`.
                let dst = unsafe { self.chunks[c].ptr.add(off) };
                (SendMutPtr(dst), src)
            })
            .collect();
        tasks.par_iter().for_each(|&(dst, src)| {
            // SAFETY: non-overlapping destination slot owned exclusively by `&mut self`, disjoint from `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst.0, src.len());
            }
        });
    }

    /// Allocates or evicts a slot for `key` using O(1) sampled LFU-LRU eviction (inspects up to `SAMPLE_K` oldest
    /// entries at the LRU tail and evicts the one with lowest decayed frequency) so structural hot experts survive
    /// transient bursts. Returns `None` if capacity is 0.
    fn alloc_slot_lfu<F>(&mut self, key: (u16, u16), freq_of: F) -> Option<&mut [u8]>
    where
        F: FnMut(u16, u16) -> u16,
    {
        let slot = self.alloc_slot_id_lfu(key, freq_of)?;
        Some(self.slot_slice_mut(slot))
    }

    /// Allocates or evicts an LRU slot for `key` and returns its mutable byte slice (`slot_stride` bytes).
    /// Returns `None` if capacity is 0.
    #[cfg_attr(not(test), allow(dead_code))]
    fn alloc_slot(&mut self, key: (u16, u16)) -> Option<&mut [u8]> {
        self.alloc_slot_lfu(key, |_, _| 0)
    }
}

/// Decay interval for L2 expert frequencies (~15 tokens on NemoChonk): multiplies non-zero frequencies by 255/256.
const LFU_DECAY_PERIOD: u64 = 4096;

/// Elastic L2 RAM + L3 direct-file store for `Place::DiskCached` MoE layers.
pub struct DiskExpertStore {
    shards: Arc<Vec<ShardFile>>,
    prefill_shards: Arc<Vec<ShardFile>>,
    layers: Arc<Vec<Option<LayerDiskDesc>>>,
    /// Per `(layer, expert)` decayed access frequency (`u16`): L2 admits experts once `freq >= 2` and uses sampled
    /// LFU-LRU eviction so hot structural experts survive domain shifts and transient bursts.
    freq: Vec<Vec<u16>>,
    access_ticks: u64,
    cache: ExpertRamCache,
    policy: RamBudgetPolicy,
    low_mem: LowMemWatcher,
    last_check: Instant,
    last_grow: Instant,
    bounce: AlignedBuf,
    #[cfg(windows)]
    ov_pool: OverlappedPool,
    lookahead: Option<LookaheadPrefetcher>,
    /// Deferred L2 admissions (`(il, expert_id, miss_stage_byte_off, exp_bytes, force_admit)`)
    /// queued to run concurrently with GPU DMA/compute (`rec.submit` .. `rec.wait_and_read`).
    pending_l2_admits: Vec<(usize, usize, usize, usize, bool)>,
    stats: DiskStoreStats,
    direct_io: bool,
    prefill_direct_io: bool,
}

impl DiskExpertStore {
    /// Parses the configured L2 RAM policy from environment variables.
    pub fn configured_policy() -> RamBudgetPolicy {
        RamBudgetPolicy::from_env()
    }

    /// Legacy fixed-bytes helper (returns `max_bytes` of the configured policy).
    pub fn configured_ram_bytes() -> u64 {
        Self::configured_policy().max_bytes
    }

    /// Builds a store with a fixed RAM budget (for tests / explicit fixed callers).
    pub fn from_gguf(g: &GgufFile, layer_tensors: &[Option<[&TensorInfo; 3]>], ram_budget_bytes: u64) -> Result<Self, EngineError> {
        Self::from_gguf_with_policy(g, layer_tensors, RamBudgetPolicy::fixed(ram_budget_bytes))
    }

    /// Builds a store for 3-tensor MoE layers (`[gate, up, down]`) where `layer_tensors[il]` is `Some(...)`, using `policy`.
    pub fn from_gguf_with_policy(
        g: &GgufFile,
        layer_tensors: &[Option<[&TensorInfo; 3]>],
        policy: RamBudgetPolicy,
    ) -> Result<Self, EngineError> {
        let specs: Vec<Option<(usize, [Option<&TensorInfo>; 3])>> = layer_tensors
            .iter()
            .map(|opt| opt.map(|[a, b, c]| (3, [Some(a), Some(b), Some(c)])))
            .collect();
        Self::from_gguf_specs_with_policy(g, &specs, policy)
    }

    /// Builds a store for 2-tensor MoE layers (`[up, down]`, e.g. NemoChonk) where `layer_tensors[il]` is `Some(...)`, using `policy`.
    pub fn from_gguf_pairs_with_policy(
        g: &GgufFile,
        layer_tensors: &[Option<[&TensorInfo; 2]>],
        policy: RamBudgetPolicy,
    ) -> Result<Self, EngineError> {
        let specs: Vec<Option<(usize, [Option<&TensorInfo>; 3])>> = layer_tensors
            .iter()
            .map(|opt| opt.map(|[a, b]| (2, [Some(a), Some(b), None])))
            .collect();
        Self::from_gguf_specs_with_policy(g, &specs, policy)
    }

    fn from_gguf_specs_with_policy(
        g: &GgufFile,
        layer_tensors: &[Option<(usize, [Option<&TensorInfo>; 3])>],
        policy: RamBudgetPolicy,
    ) -> Result<Self, EngineError> {
        let total_expert_bytes: u64 = layer_tensors
            .iter()
            .flatten()
            .map(|(n, ts)| (0..*n).map(|k| ts[k].expect("present tensor").n_bytes).sum::<u64>())
            .sum();
        let avail_bytes = ocak_sysfs::amdgpu::host_memory().available_bytes;
        let want_direct = resolve_direct_io(
            DirectIoMode::from_env_var("OCAK_EXPERT_DIRECT_IO"),
            avail_bytes,
            total_expert_bytes,
            policy,
        );
        let want_prefill_direct = resolve_direct_io(
            DirectIoMode::from_env_var("OCAK_EXPERT_PREFILL_DIRECT_IO"),
            avail_bytes,
            total_expert_bytes,
            policy,
        );
        let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::new();
        let mut shards: Vec<ShardFile> = Vec::new();
        let mut prefill_shards: Vec<ShardFile> = Vec::new();
        let mut layers: Vec<Option<LayerDiskDesc>> = vec![None; layer_tensors.len()];
        let mut max_expert_bytes = 0usize;
        let mut max_slice_bytes = 0usize;

        for (il, entry) in layer_tensors.iter().enumerate() {
            let Some((n_tensors, ts)) = entry else { continue };
            let n_tensors = *n_tensors;
            let mut shard_idx = [0usize; 3];
            let mut base_off = [0u64; 3];
            let mut slice_bytes = [0u64; 3];
            let mut total_bytes = [0u64; 3];
            let n_expert = ts[0].expect("first tensor").ne[2].max(1) as usize;
            for k in 0..n_tensors {
                let ti = ts[k].expect("present tensor");
                let (path, off) = g
                    .tensor_file_location(ti)
                    .ok_or_else(|| EngineError::Backend(format!("tensor {} has no local file location for DiskCached", ti.name)))?;
                let idx = if let Some(&i) = path_to_idx.get(path) {
                    i
                } else {
                    let i = shards.len();
                    shards.push(open_shard(path, want_direct)?);
                    prefill_shards.push(open_prefill_shard(path, want_prefill_direct)?);
                    path_to_idx.insert(path.to_path_buf(), i);
                    i
                };
                shard_idx[k] = idx;
                base_off[k] = off;
                total_bytes[k] = ti.n_bytes;
                slice_bytes[k] = ti.n_bytes / n_expert as u64;
                max_slice_bytes = max_slice_bytes.max(slice_bytes[k] as usize);
            }
            let desc = LayerDiskDesc {
                n_tensors,
                shard_idx,
                base_off,
                slice_bytes,
                total_bytes,
                n_expert,
            };
            max_expert_bytes = max_expert_bytes.max(desc.expert_bytes());
            layers[il] = Some(desc);
        }

        let direct_io = shards.iter().any(|s| s.direct);
        let prefill_direct_io = prefill_shards.iter().any(|s| s.direct);
        // In dynamic mode, start at `min_bytes` (e.g. 256 MiB) and grow lazily as experts are admitted;
        // in fixed mode, allocate `max_bytes` up front.
        let initial_bytes = if policy.dynamic { policy.min_bytes } else { policy.max_bytes };
        let chunk_target = if !policy.dynamic && policy.max_bytes > 0 {
            (policy.max_bytes as usize).min(CHUNK_TARGET_BYTES)
        } else if policy.min_bytes > 0 {
            (policy.min_bytes as usize).min(CHUNK_TARGET_BYTES)
        } else {
            CHUNK_TARGET_BYTES
        };
        let cache = ExpertRamCache::new_chunked(initial_bytes, max_expert_bytes, chunk_target);
        let bounce = AlignedBuf::new(max_slice_bytes.max(4 << 20) + 2 * ALIGN);
        let freq = layers.iter().map(|d| vec![0u16; d.map_or(0, |desc| desc.n_expert)]).collect();
        let now = Instant::now();
        Ok(Self {
            shards: Arc::new(shards),
            prefill_shards: Arc::new(prefill_shards),
            layers: Arc::new(layers),
            freq,
            access_ticks: 0,
            cache,
            policy,
            low_mem: LowMemWatcher::new(),
            last_check: now - ADAPT_CHECK_INTERVAL,
            last_grow: now - GROW_COOLDOWN,
            bounce,
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io,
            prefill_direct_io,
        })
    }

    pub fn policy(&self) -> RamBudgetPolicy {
        self.policy
    }

    pub fn l2_capacity_bytes(&self) -> u64 {
        self.cache.capacity_bytes()
    }

    pub fn l2_capacity_slots(&self) -> usize {
        self.cache.capacity_slots()
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    pub fn is_prefill_direct_io(&self) -> bool {
        self.prefill_direct_io
    }

    /// Read-only L2 presence check (zero mutation to LRU order or LFU frequencies).
    #[inline]
    pub fn contains_l2(&self, il: usize, expert: usize) -> bool {
        self.cache.index.contains_key(&(il as u16, expert as u16))
    }

    /// Discards any in-flight lookahead prefetch (e.g. if a layer had 0 L1 misses or at chunk end).
    pub fn discard_lookahead(&mut self) {
        if let Some(la) = self.lookahead.as_mut() {
            if let Ok(Some(done)) = la.take() {
                la.recycle(done.buf);
            }
        }
    }

    /// Launches a non-blocking L3 NVMe prefetch for up to `max_k` predicted `candidate_ids` of layer `il`
    /// that are not already resident in L2 RAM. Returns the number of experts actually queued for L3 read.
    /// Does not mutate L2 or LFU counters; false positives are discarded on harvest.
    pub fn start_lookahead(&mut self, il: usize, candidate_ids: &[usize], max_k: usize) -> usize {
        self.discard_lookahead();
        if max_k == 0 || candidate_ids.is_empty() {
            return 0;
        }
        let Some(desc) = self.layers.get(il).and_then(|d| *d) else {
            return 0;
        };
        let mut eids: Vec<usize> = Vec::with_capacity(max_k);
        for &e in candidate_ids {
            if e < desc.n_expert && !self.contains_l2(il, e) && !eids.contains(&e) {
                eids.push(e);
                if eids.len() >= max_k {
                    break;
                }
            }
        }
        if eids.is_empty() {
            return 0;
        }
        let n = eids.len();
        let shards = Arc::clone(&self.shards);
        let layers = Arc::clone(&self.layers);
        let la = self.lookahead.get_or_insert_with(|| LookaheadPrefetcher::spawn(shards, layers));
        la.submit(il, eids);
        self.stats.lookahead_issued += n as u64;
        n
    }

    pub fn record_prefill_stats(&mut self, bytes: u64, elapsed_s: f64) {
        self.stats.prefill_bytes += bytes;
        self.stats.prefill_time_s += elapsed_s;
    }

    /// Launches a background NVMe prefetch thread with 1 or 2 persistently mapped `SharedBuffer`s
    /// (depending on currently free host RAM) to overlap sequential `NO_BUFFERING` disk reads with GPU compute.
    pub fn start_prefill_prefetch(&self, ctx: &Arc<VkContext>, layers_to_fetch: Vec<usize>) -> Option<PrefillPrefetcher> {
        if !prefill_async_enabled() || layers_to_fetch.is_empty() {
            return None;
        }
        let max_packed = layers_to_fetch
            .iter()
            .filter_map(|&il| self.layers.get(il)?.as_ref())
            .map(|d| (0..d.n_tensors).map(|k| d.total_bytes[k].next_multiple_of(256)).sum::<u64>())
            .max()?;
        if max_packed == 0 {
            return None;
        }
        // Keep >= 2 GiB of free host RAM safety margin when choosing double vs single staging buffer.
        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        let safety = 2048u64 << 20;
        let want_bufs = if layers_to_fetch.len() >= 2 && (avail == 0 || avail >= 2 * max_packed + safety) {
            2usize
        } else if avail == 0 || avail >= max_packed + safety {
            1usize
        } else {
            return None;
        };
        let mut bufs = Vec::with_capacity(want_bufs);
        for _ in 0..want_bufs {
            match ctx.create_shared_buffer(max_packed) {
                Ok(sb) => bufs.push(sb),
                Err(_) => break,
            }
        }
        if bufs.is_empty() {
            return None;
        }
        let n_bufs = bufs.len();
        let (work_tx, work_rx) = mpsc::channel::<(SharedBuffer, usize)>();
        let (ready_tx, ready_rx) = mpsc::channel();
        let shards = Arc::clone(&self.prefill_shards);
        let layers = Arc::clone(&self.layers);
        let worker = std::thread::spawn(move || {
            let mut bounce = AlignedBuf::new((16 << 20) + 2 * ALIGN);
            while let Ok((mut sb, il)) = work_rx.recv() {
                let res = (|| -> Result<(SharedBuffer, usize, [u64; 3], [u64; 3], f64), EngineError> {
                    let desc = layers
                        .get(il)
                        .and_then(|d| d.as_ref())
                        .ok_or_else(|| EngineError::Backend(format!("layer {il} is not DiskCached")))?;
                    let t0 = Instant::now();
                    let lens = desc.total_bytes;
                    let mut offs = [0u64; 3];
                    let mut cur = 0u64;
                    for k in 0..desc.n_tensors {
                        offs[k] = cur;
                        cur = (cur + lens[k]).next_multiple_of(256);
                    }
                    let dst = sb.bytes_mut();
                    for k in 0..desc.n_tensors {
                        let start = offs[k] as usize;
                        let end = start + lens[k] as usize;
                        read_shard_chunked(&shards[desc.shard_idx[k]], desc.base_off[k], &mut dst[start..end], &mut bounce)?;
                    }
                    Ok((sb, il, offs, lens, t0.elapsed().as_secs_f64()))
                })();
                if ready_tx.send(res).is_err() {
                    break;
                }
            }
        });
        let mut pending: VecDeque<usize> = layers_to_fetch.into();
        for sb in bufs {
            if let Some(il) = pending.pop_front() {
                let _ = work_tx.send((sb, il));
            }
        }
        Some(PrefillPrefetcher {
            work_tx: Some(work_tx),
            ready_rx,
            pending,
            n_bufs,
            worker: Some(worker),
        })
    }

    /// Launches a per-tensor background NVMe prefetch thread (`(layer, tensor_k)` tasks) using `min_bufs..=3`
    /// persistently mapped `SharedBuffer`s sized to the largest single expert tensor (~500-620 MiB on NemoChonk).
    /// Returns `None` if fewer than `min_bufs` buffers fit within safe host RAM headroom (preventing deadlock when
    /// multi-sub-batch prefill `bt > 1024` requires holding `up` and `down` simultaneously).
    pub fn start_prefill_prefetch_tensors(
        &self,
        ctx: &Arc<VkContext>,
        layers_to_fetch: Vec<usize>,
        min_bufs: usize,
    ) -> Option<TensorPrefillPrefetcher> {
        if !prefill_async_enabled() || layers_to_fetch.is_empty() {
            return None;
        }
        let min_bufs = min_bufs.clamp(1, 3);
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        let mut max_tensor = 0u64;
        for &il in &layers_to_fetch {
            let Some(desc) = self.layers.get(il).and_then(|d| d.as_ref()) else {
                continue;
            };
            for k in 0..desc.n_tensors {
                if desc.total_bytes[k] > 0 {
                    max_tensor = max_tensor.max(desc.total_bytes[k]);
                    queue.push_back((il, k));
                }
            }
        }
        if max_tensor == 0 || queue.len() < min_bufs {
            return None;
        }
        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        // Keep safe free host RAM headroom while prefill runs (buffers are dropped immediately after prefill):
        // Windows (no zram, WDDM commit) defaults to 1024 MiB; Linux/Unix defaults to 512 MiB so both 16 GiB
        // Windows laptops with warm L2 and 7.45 GiB Linux APUs reliably activate 2-buffer single-pass prefill.
        let default_safety_mb: u64 = if cfg!(windows) { 1024 } else { 512 };
        let safety = std::env::var("OCAK_EXPERT_PREFILL_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(default_safety_mb << 20, |mb| mb << 20);
        // Allocate up to 3 buffers so multi-sub-batch prefill (`bt > 1024`), which holds both `up` and `down`
        // simultaneously, still overlaps GPU compute with the next layer's NVMe read when ample RAM is free.
        let want_bufs = if queue.len() >= 3 && (avail == 0 || avail >= 3 * max_tensor + safety) {
            3usize
        } else if queue.len() >= 2 && (avail == 0 || avail >= 2 * max_tensor + safety) {
            2usize
        } else if avail == 0 || avail >= max_tensor + safety {
            1usize
        } else {
            return None;
        };
        if want_bufs < min_bufs {
            return None;
        }
        let mut bufs = Vec::with_capacity(want_bufs);
        for _ in 0..want_bufs {
            match ctx.create_shared_buffer(max_tensor) {
                Ok(sb) => bufs.push(sb),
                Err(_) => break,
            }
        }
        if bufs.len() < min_bufs {
            return None;
        }
        let n_bufs = bufs.len();
        let (work_tx, work_rx) = mpsc::channel::<(SharedBuffer, usize, usize)>();
        let (ready_tx, ready_rx) = mpsc::channel();
        let shards = Arc::clone(&self.prefill_shards);
        let layers = Arc::clone(&self.layers);
        let worker = std::thread::spawn(move || {
            let mut bounce = AlignedBuf::new((16 << 20) + 2 * ALIGN);
            while let Ok((mut sb, il, k)) = work_rx.recv() {
                let res = (|| -> Result<(SharedBuffer, usize, usize, u64, f64), EngineError> {
                    let desc = layers
                        .get(il)
                        .and_then(|d| d.as_ref())
                        .ok_or_else(|| EngineError::Backend(format!("layer {il} is not DiskCached")))?;
                    let len = desc.total_bytes[k];
                    let t0 = Instant::now();
                    read_shard_chunked(
                        &shards[desc.shard_idx[k]],
                        desc.base_off[k],
                        &mut sb.bytes_mut()[..len as usize],
                        &mut bounce,
                    )?;
                    Ok((sb, il, k, len, t0.elapsed().as_secs_f64()))
                })();
                if ready_tx.send(res).is_err() {
                    break;
                }
            }
        });
        for sb in bufs {
            if let Some((il, k)) = queue.pop_front() {
                let _ = work_tx.send((sb, il, k));
            }
        }
        Some(TensorPrefillPrefetcher {
            work_tx: Some(work_tx),
            ready_rx,
            pending: queue,
            n_bufs,
            worker: Some(worker),
        })
    }

    pub fn stats(&self) -> DiskStoreStats {
        self.stats
    }

    pub fn layer_desc(&self, il: usize) -> Option<&LayerDiskDesc> {
        self.layers.get(il).and_then(|d| d.as_ref())
    }

    /// Pure adaptive step (separated for deterministic unit testing):
    /// - Shrinks immediately if `low_mem` or `avail_bytes < policy.reserve_bytes`.
    /// - Expands by 1 chunk if `want_grow && cache.is_full()` and `avail_bytes >= reserve + hysteresis + chunk`.
    fn adapt_step(&mut self, avail_bytes: u64, low_mem: bool, want_grow: bool) -> (u64, u64) {
        let before = self.cache.capacity_bytes();
        if !self.policy.dynamic {
            return (before, before);
        }
        let chunk_b = self.cache.chunk_bytes().max(1);
        let min_chunks = if self.policy.min_bytes == 0 {
            0
        } else {
            (self.policy.min_bytes / chunk_b).max(1) as usize
        };
        let max_chunks = if self.policy.max_bytes == 0 {
            0
        } else {
            (self.policy.max_bytes / chunk_b).max(min_chunks as u64) as usize
        };

        // 1. Defensive shrink (always takes priority over growth).
        if low_mem {
            while self.cache.num_chunks() > min_chunks {
                if !self.cache.shrink_one_chunk() {
                    break;
                }
            }
        } else if avail_bytes > 0 && avail_bytes < self.policy.reserve_bytes {
            let deficit = self.policy.reserve_bytes - avail_bytes;
            let drop_n = deficit.div_ceil(chunk_b) as usize;
            for _ in 0..drop_n {
                if self.cache.num_chunks() <= min_chunks || !self.cache.shrink_one_chunk() {
                    break;
                }
            }
        } else if want_grow && self.cache.is_full() && self.cache.num_chunks() < max_chunks {
            // 2. Lazy expansion with hysteresis: only grow when L2 is genuinely full and ample RAM is free.
            let need_free = self
                .policy
                .reserve_bytes
                .saturating_add(self.policy.hysteresis_bytes)
                .saturating_add(chunk_b);
            if avail_bytes >= need_free && self.cache.grow_one_chunk() {
                self.stats.l2_grows += 1;
            }
        }

        let after = self.cache.capacity_bytes();
        if after < before {
            self.stats.l2_shrinks += 1;
        }
        (before, after)
    }

    /// Checks live host RAM and shrinks L2 if under memory pressure (safe to call at request boundaries
    /// or from `ocakd`'s idle watchdog). When `force == false`, throttled to [`ADAPT_CHECK_INTERVAL`].
    pub fn adapt_memory(&mut self, force: bool) {
        self.maybe_adapt(force, false);
    }

    fn maybe_adapt(&mut self, force: bool, want_grow: bool) {
        if !self.policy.dynamic {
            return;
        }
        let now = Instant::now();
        let can_grow = want_grow && self.cache.is_full() && now.duration_since(self.last_grow) >= GROW_COOLDOWN;
        if !force && !can_grow && now.duration_since(self.last_check) < ADAPT_CHECK_INTERVAL {
            return;
        }
        self.last_check = now;
        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        let low = self.low_mem.is_low();
        let (before, after) = self.adapt_step(avail, low, can_grow);
        if after > before {
            self.last_grow = now;
            eprintln!(
                "ocak: L2 expert RAM cache expanded {} -> {} MiB ({} slots; avail RAM {} MiB, reserve {} MiB)",
                before >> 20,
                after >> 20,
                self.cache.capacity_slots(),
                avail >> 20,
                self.policy.reserve_bytes >> 20
            );
        } else if after < before {
            eprintln!(
                "ocak: L2 expert RAM cache shrunk {} -> {} MiB ({} slots; avail RAM {} MiB, reserve {} MiB, low_mem={})",
                before >> 20,
                after >> 20,
                self.cache.capacity_slots(),
                avail >> 20,
                self.policy.reserve_bytes >> 20,
                low
            );
        }
    }

    fn bump_freq(&mut self, il: usize, expert: usize) -> u16 {
        self.access_ticks += 1;
        if self.access_ticks.is_multiple_of(LFU_DECAY_PERIOD) {
            for layer_f in &mut self.freq {
                for f in layer_f.iter_mut() {
                    if *f > 0 {
                        *f = ((*f as u32 * 255) >> 8) as u16;
                    }
                }
            }
        }
        self.freq
            .get_mut(il)
            .and_then(|v| v.get_mut(expert))
            .map(|c| {
                *c = c.saturating_add(1);
                *c
            })
            .unwrap_or(2)
    }

    /// Seeds per-expert LFU frequency counters for layer `il` from prefill routing `counts`
    /// so L2 admission and eviction immediately recognize experts that were active in the prompt.
    pub fn seed_frequencies(&mut self, il: usize, counts: &[u32]) {
        let Some(layer_f) = self.freq.get_mut(il) else {
            return;
        };
        for (e, &c) in counts.iter().enumerate().take(layer_f.len()) {
            if c > 0 {
                layer_f[e] = layer_f[e].saturating_add(c.min(64) as u16);
            }
        }
    }

    /// Expands elastic L2 across multiple chunks when pre-warming if ample host RAM is available
    /// above `reserve + hysteresis`, bypassing the decode-path `GROW_COOLDOWN` timer.
    fn grow_for_prewarm(&mut self, want_extra_slots: usize) {
        if !self.policy.dynamic || want_extra_slots == 0 {
            return;
        }
        let chunk_b = self.cache.chunk_bytes().max(1);
        let max_chunks = if self.policy.max_bytes == 0 {
            0
        } else {
            (self.policy.max_bytes / chunk_b) as usize
        };
        if self.cache.num_chunks() >= max_chunks || self.low_mem.is_low() {
            return;
        }
        let mut avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        let mut grown_bytes = 0u64;
        while self.cache.free_slots.len() < want_extra_slots && self.cache.num_chunks() < max_chunks {
            let need_free = self
                .policy
                .reserve_bytes
                .saturating_add(self.policy.hysteresis_bytes)
                .saturating_add(chunk_b);
            if avail < need_free || !self.cache.grow_one_chunk() {
                break;
            }
            avail = avail.saturating_sub(chunk_b);
            grown_bytes += chunk_b;
            self.stats.l2_grows += 1;
        }
        if grown_bytes > 0 {
            let now = Instant::now();
            self.last_check = now;
            self.last_grow = now;
        }
    }

    /// Pre-warms the elastic L2 RAM cache from full-layer prefill buffers already in RAM (`tensor_slices[k]` holds
    /// all `n_expert` slices of tensor `k`) using an explicit sorted `hot` list of `(expert_id, count)`.
    /// Allows callers to exclude ranks already placed in L1 VRAM (exclusive L1/L2 hierarchy).
    pub fn prewarm_pairs_from_slices(&mut self, il: usize, hot: &[(usize, u32)], tensor_slices: &[&[u8]]) {
        let Some(desc) = self.layers.get(il).and_then(|d| *d) else {
            return;
        };
        if hot.is_empty() || tensor_slices.len() < desc.n_tensors {
            return;
        }
        self.grow_for_prewarm(hot.len());
        let freq_ref = &mut self.freq;
        for &(e, c) in hot {
            if e >= desc.n_expert {
                continue;
            }
            if let Some(slot_f) = freq_ref.get_mut(il).and_then(|v| v.get_mut(e)) {
                *slot_f = slot_f.saturating_add(c.min(64) as u16);
            }
            let key = (il as u16, e as u16);
            if self.cache.get(key).is_some() {
                continue;
            }
            let maybe_slot = self.cache.alloc_slot_lfu(key, |l, ex| {
                freq_ref.get(l as usize).and_then(|v| v.get(ex as usize)).copied().unwrap_or(0)
            });
            if let Some(dst) = maybe_slot {
                let mut off = 0usize;
                for k in 0..desc.n_tensors {
                    let sl = desc.slice_bytes[k] as usize;
                    let src_off = e * sl;
                    dst[off..off + sl].copy_from_slice(&tensor_slices[k][src_off..src_off + sl]);
                    off += sl;
                }
                self.stats.l2_prewarms += 1;
            }
        }
    }

    /// Pre-warms the elastic L2 RAM cache from full-layer prefill buffers already in RAM (`tensor_slices[k]` holds
    /// all `n_expert` slices of tensor `k`, e.g. `up` and `down`) using the prompt's per-expert routing `counts`.
    /// Zero extra disk I/O: injects up to `max_experts` hottest experts (`count >= 2`) for layer `il` so decode
    /// starts warm on token 1.
    pub fn prewarm_from_counts(&mut self, il: usize, counts: &[u32], tensor_slices: &[&[u8]], max_experts: usize) {
        if max_experts == 0 {
            return;
        }
        let Some(desc) = self.layers.get(il).and_then(|d| *d) else {
            return;
        };
        let mut hot: Vec<(usize, u32)> = counts
            .iter()
            .enumerate()
            .take(desc.n_expert)
            .filter_map(|(e, &c)| (c >= 2).then_some((e, c)))
            .collect();
        if hot.is_empty() {
            return;
        }
        hot.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
        hot.truncate(max_experts);
        self.prewarm_pairs_from_slices(il, &hot, tensor_slices);
    }

    /// Pre-warms 2-tensor L2 entries directly from a compact list of `(expert_id, count)` with packed `up` slices
    /// (`packed_up[idx * u_slice ..]`) and the full `down_all` tensor slice (zero 500 MiB temporary allocation).
    pub fn prewarm_compact_pairs(&mut self, il: usize, hot: &[(usize, u32)], packed_up: &[u8], down_all: &[u8]) {
        let Some(desc) = self.layers.get(il).and_then(|d| *d) else {
            return;
        };
        if hot.is_empty() || desc.n_tensors != 2 {
            return;
        }
        let us = desc.slice_bytes[0] as usize;
        let ds = desc.slice_bytes[1] as usize;
        self.grow_for_prewarm(hot.len());
        let freq_ref = &mut self.freq;
        for (idx, &(e, c)) in hot.iter().enumerate() {
            if let Some(slot_f) = freq_ref.get_mut(il).and_then(|v| v.get_mut(e)) {
                *slot_f = slot_f.saturating_add(c.min(64) as u16);
            }
            let key = (il as u16, e as u16);
            if self.cache.get(key).is_some() {
                continue;
            }
            let maybe_slot = self.cache.alloc_slot_lfu(key, |l, ex| {
                freq_ref.get(l as usize).and_then(|v| v.get(ex as usize)).copied().unwrap_or(0)
            });
            if let Some(dst) = maybe_slot {
                dst[..us].copy_from_slice(&packed_up[idx * us..(idx + 1) * us]);
                dst[us..us + ds].copy_from_slice(&down_all[e * ds..(e + 1) * ds]);
                self.stats.l2_prewarms += 1;
            }
        }
    }

    /// Submits all aligned L3 slice reads for `jobs` in one Win32 `FILE_FLAG_OVERLAPPED` burst to saturate NVMe QD.
    /// Returns `Ok(true)` if handled via overlapped I/O, or `Ok(false)` to fall back to the `rayon` path.
    #[cfg(windows)]
    fn try_fetch_overlapped(
        shards: &[ShardFile],
        ov_pool: &mut OverlappedPool,
        desc: &LayerDiskDesc,
        jobs: &mut [(usize, usize, bool, &mut [u8])],
    ) -> Result<bool, EngineError> {
        use std::os::windows::io::AsRawHandle;
        for k in 0..desc.n_tensors {
            if shards[desc.shard_idx[k]].overlapped_file.is_none() {
                return Ok(false);
            }
        }
        let max_slice = (0..desc.n_tensors).map(|k| desc.slice_bytes[k] as usize).max().unwrap_or(0);
        let max_aligned = (max_slice + 2 * ALIGN).next_multiple_of(ALIGN);
        let per_burst_jobs = (OverlappedPool::MAX_SLOTS / desc.n_tensors.max(1)).max(1);
        if !ov_pool.ensure_slots(per_burst_jobs * desc.n_tensors, max_aligned) {
            return Ok(false);
        }
        for burst in jobs.chunks_mut(per_burst_jobs) {
            let n_ops = burst.len() * desc.n_tensors;
            let mut ovs: Vec<win_mem::Overlapped> = Vec::with_capacity(n_ops);
            let mut meta: Vec<(usize, usize, usize, usize, u64, usize)> = Vec::with_capacity(n_ops);
            // (burst_job_idx, dst_off, dst_len, skip, aligned_off, shard_idx)
            let mut wait_handles: Vec<*mut std::ffi::c_void> = Vec::with_capacity(n_ops);
            let mut op_idx = 0usize;
            for (ji, (_, e_id, _, _)) in burst.iter().enumerate() {
                let e = *e_id as u64;
                let mut dst_off = 0usize;
                for k in 0..desc.n_tensors {
                    let dst_len = desc.slice_bytes[k] as usize;
                    let file_off = desc.base_off[k] + e * desc.slice_bytes[k];
                    let aligned_off = (file_off / ALIGN as u64) * ALIGN as u64;
                    let skip = (file_off - aligned_off) as usize;
                    let aligned_len = (skip + dst_len).next_multiple_of(ALIGN);
                    ov_pool.bufs[op_idx].ensure(aligned_len);
                    let ev = ov_pool.events[op_idx];
                    // SAFETY: `ev` is a valid manual-reset Win32 event from `ov_pool`.
                    unsafe {
                        win_mem::ResetEvent(ev);
                    }
                    ovs.push(win_mem::Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: aligned_off as u32,
                        offset_high: (aligned_off >> 32) as u32,
                        h_event: ev,
                    });
                    meta.push((ji, dst_off, dst_len, skip, aligned_off, desc.shard_idx[k]));
                    dst_off += dst_len;
                    op_idx += 1;
                }
            }
            // Submit all reads in one non-blocking burst.
            let mut pending_indices: Vec<usize> = Vec::with_capacity(n_ops);
            let mut sync_bytes: Vec<u32> = vec![0; n_ops];
            let mut submit_err: Option<EngineError> = None;
            for s in 0..n_ops {
                let (_, _, dst_len, skip, aligned_off, s_idx) = meta[s];
                let aligned_len = (skip + dst_len).next_multiple_of(ALIGN);
                let handle = shards[s_idx].overlapped_file.as_ref().unwrap().as_raw_handle();
                let mut n_read = 0u32;
                // SAFETY: `ovs` will not reallocate (capacity = n_ops), `ov_pool.bufs[s]` stays pinned and untouched
                // until `WaitForMultipleObjects` + `GetOverlappedResult` complete below.
                let ok = unsafe {
                    win_mem::ReadFile(
                        handle,
                        ov_pool.bufs[s].ptr as *mut std::ffi::c_void,
                        aligned_len as u32,
                        &mut n_read,
                        &mut ovs[s],
                    )
                };
                if ok != 0 {
                    sync_bytes[s] = n_read;
                } else {
                    let err = unsafe { win_mem::GetLastError() };
                    if err == win_mem::ERROR_IO_PENDING {
                        pending_indices.push(s);
                        wait_handles.push(ov_pool.events[s]);
                    } else {
                        submit_err = Some(EngineError::Backend(format!(
                            "overlapped ReadFile failed at {aligned_off}: win32 error {err}"
                        )));
                        break;
                    }
                }
            }
            // Always wait for any already-submitted pending reads before touching `ovs` or `ov_pool.bufs` (even on error!).
            if !wait_handles.is_empty() {
                // SAFETY: all handles in `wait_handles` are valid events; `wait_handles.len() <= 32 < 64`.
                let w = unsafe { win_mem::WaitForMultipleObjects(wait_handles.len() as u32, wait_handles.as_ptr(), 1, win_mem::INFINITE) };
                if w == win_mem::WAIT_FAILED && submit_err.is_none() {
                    let err = unsafe { win_mem::GetLastError() };
                    submit_err = Some(EngineError::Backend(format!("WaitForMultipleObjects failed: win32 error {err}")));
                }
            }
            if let Some(e) = submit_err {
                return Err(e);
            }
            for &s in &pending_indices {
                let s_idx = meta[s].5;
                let handle = shards[s_idx].overlapped_file.as_ref().unwrap().as_raw_handle();
                let mut got = 0u32;
                // SAFETY: event signaled above; retrieve exact byte count.
                let ok = unsafe { win_mem::GetOverlappedResult(handle, &mut ovs[s], &mut got, 1) };
                if ok == 0 {
                    let err = unsafe { win_mem::GetLastError() };
                    return Err(EngineError::Backend(format!(
                        "GetOverlappedResult failed at {}: win32 error {err}",
                        meta[s].4
                    )));
                }
                sync_bytes[s] = got;
            }
            // Copy each completed aligned slice into its destination job buffer (with buffered fallback on short EOF read).
            for s in 0..n_ops {
                let (ji, dst_off, dst_len, skip, aligned_off, s_idx) = meta[s];
                let got = sync_bytes[s] as usize;
                let need = skip + dst_len;
                if got >= need {
                    let src = &ov_pool.bufs[s].slice_mut(need)[skip..need];
                    burst[ji].3[dst_off..dst_off + dst_len].copy_from_slice(src);
                } else {
                    let buffered =
                        File::open(&shards[s_idx].path).map_err(|e| EngineError::Backend(format!("buffered fallback open: {e}")))?;
                    read_exact_at(&buffered, aligned_off + skip as u64, &mut burst[ji].3[dst_off..dst_off + dst_len])
                        .map_err(|e| EngineError::Backend(format!("buffered fallback read: {e}")))?;
                }
            }
        }
        Ok(true)
    }

    /// Fetches expert `(il, expert)`'s three slices (`gate`, `up`, `down`) into `dst_g`, `dst_u`, `dst_d`.
    /// Returns `Ok(true)` on an L2 RAM hit, `Ok(false)` on an L3 disk read.
    pub fn fetch_expert(
        &mut self,
        il: usize,
        expert: usize,
        dst_g: &mut [u8],
        dst_u: &mut [u8],
        dst_d: &mut [u8],
    ) -> Result<bool, EngineError> {
        let desc = self.layers[il].ok_or_else(|| EngineError::Backend(format!("layer {il} is not DiskCached")))?;
        let (gs, us, ds) = (
            desc.slice_bytes[0] as usize,
            desc.slice_bytes[1] as usize,
            desc.slice_bytes[2] as usize,
        );
        debug_assert_eq!(dst_g.len(), gs);
        debug_assert_eq!(dst_u.len(), us);
        debug_assert_eq!(dst_d.len(), ds);
        let key = (il as u16, expert as u16);

        let seen_cnt = self.bump_freq(il, expert);
        if let Some(rec) = self.cache.get(key) {
            dst_g.copy_from_slice(&rec[..gs]);
            dst_u.copy_from_slice(&rec[gs..gs + us]);
            dst_d.copy_from_slice(&rec[gs + us..gs + us + ds]);
            self.stats.l2_hits += 1;
            return Ok(true);
        }

        // L2 miss -> read directly from the GGUF shard file (L3 NVMe).
        let t0 = Instant::now();
        let e = expert as u64;
        let admit = seen_cnt >= 2;
        if admit {
            self.maybe_adapt(false, true);
        } else {
            self.maybe_adapt(false, false);
        }
        // Read all three slices first so a failed read never leaves a poisoned entry in L2.
        read_shard_slice(
            &self.shards[desc.shard_idx[0]],
            desc.base_off[0] + e * desc.slice_bytes[0],
            dst_g,
            &mut self.bounce,
        )?;
        read_shard_slice(
            &self.shards[desc.shard_idx[1]],
            desc.base_off[1] + e * desc.slice_bytes[1],
            dst_u,
            &mut self.bounce,
        )?;
        read_shard_slice(
            &self.shards[desc.shard_idx[2]],
            desc.base_off[2] + e * desc.slice_bytes[2],
            dst_d,
            &mut self.bounce,
        )?;
        if admit {
            let freq_ref = &self.freq;
            if let Some(slot_buf) = self.cache.alloc_slot_lfu(key, |l, ex| {
                freq_ref.get(l as usize).and_then(|v| v.get(ex as usize)).copied().unwrap_or(0)
            }) {
                slot_buf[..gs].copy_from_slice(dst_g);
                slot_buf[gs..gs + us].copy_from_slice(dst_u);
                slot_buf[gs + us..gs + us + ds].copy_from_slice(dst_d);
            }
        }
        self.stats.l3_reads += 1;
        self.stats.l3_bytes += (gs + us + ds) as u64;
        self.stats.l3_time_s += t0.elapsed().as_secs_f64();
        Ok(false)
    }

    /// Fetches a batch of missed experts for layer `il` into strided records of `dst` (`stride` bytes per expert).
    /// Supports both 2-tensor (`[up | down]`) and 3-tensor (`[gate | up | down]`) MoE layers.
    /// Serves L2 RAM hits immediately, absorbs any matching in-flight lookahead prefetch (discarding false positives
    /// without L2 pollution), reads remaining L2 misses from L3 NVMe in parallel, and admits `freq >= 2` experts
    /// into the elastic L2 LFU-LRU cache.
    pub fn fetch_experts_batch(&mut self, il: usize, expert_ids: &[usize], dst: &mut [u8], stride: usize) -> Result<(), EngineError> {
        self.fetch_experts_batch_with_lookahead(il, expert_ids, dst, stride)?;
        Ok(())
    }

    /// Returns `true` when deferred L2 admissions are queued and must be flushed before `miss_stage` is overwritten.
    #[inline]
    pub fn has_pending_l2_admits(&self) -> bool {
        !self.pending_l2_admits.is_empty()
    }

    /// Flushes deferred L2 admissions from `miss_stage_bytes` (read-only slice, safe to call while GPU DMA reads
    /// the same `miss_stage` buffer between `rec.submit` and `rec.wait_and_read`).
    pub fn flush_pending_l2_admits(&mut self, miss_stage_bytes: &[u8]) {
        if self.pending_l2_admits.is_empty() {
            return;
        }
        let ta = Instant::now();
        let pending = std::mem::take(&mut self.pending_l2_admits);
        let any_admit = pending.iter().any(|&(_, _, _, _, a)| a);
        self.maybe_adapt(false, any_admit);
        let mut admit_writes: Vec<(u32, &[u8])> = Vec::with_capacity(pending.len());
        let freq_ref = &self.freq;
        for &(il, e_id, byte_off, exp_bytes, admit) in &pending {
            if (admit || !self.cache.is_full()) && byte_off + exp_bytes <= miss_stage_bytes.len() {
                if let Some(slot_id) = self.cache.alloc_slot_id_lfu((il as u16, e_id as u16), |l, ex| {
                    freq_ref.get(l as usize).and_then(|v| v.get(ex as usize)).copied().unwrap_or(0)
                }) {
                    admit_writes.push((slot_id, &miss_stage_bytes[byte_off..byte_off + exp_bytes]));
                }
            }
        }
        self.cache.write_slots_parallel(&admit_writes);
        self.stats.prof_l2_admit_deferred_s += ta.elapsed().as_secs_f64();
    }

    /// Like [`Self::fetch_experts_batch`], additionally returning `(lookahead_hits, lookahead_issued)` for layer `il`
    /// so the caller can drive an adaptive per-transition precision gate.
    pub fn fetch_experts_batch_with_lookahead(
        &mut self,
        il: usize,
        expert_ids: &[usize],
        dst: &mut [u8],
        stride: usize,
    ) -> Result<(usize, usize), EngineError> {
        self.fetch_experts_batch_with_lookahead_mode(il, expert_ids, dst, stride, false)
    }

    /// Like [`Self::fetch_experts_batch_with_lookahead`], optionally deferring L2 RAM admission (`miss_stage -> L2`)
    /// into [`Self::flush_pending_l2_admits`] so the caller can overlap it with the GPU compute/DMA wait window.
    pub fn fetch_experts_batch_with_lookahead_deferred(
        &mut self,
        il: usize,
        expert_ids: &[usize],
        dst: &mut [u8],
        stride: usize,
        allow_defer: bool,
    ) -> Result<(usize, usize), EngineError> {
        let defer = allow_defer && defer_l2_admit_enabled();
        self.fetch_experts_batch_with_lookahead_mode(il, expert_ids, dst, stride, defer)
    }

    fn fetch_experts_batch_with_lookahead_mode(
        &mut self,
        il: usize,
        expert_ids: &[usize],
        dst: &mut [u8],
        stride: usize,
        defer_admit: bool,
    ) -> Result<(usize, usize), EngineError> {
        debug_assert!(
            self.pending_l2_admits.is_empty(),
            "flush_pending_l2_admits must be called before overwriting miss_stage"
        );
        self.pending_l2_admits.clear();
        let desc = self.layers[il].ok_or_else(|| EngineError::Backend(format!("layer {il} is not DiskCached")))?;
        let exp_bytes = desc.expert_bytes();

        if expert_ids.is_empty() {
            let t_la_w = Instant::now();
            let la_done = if let Some(la) = self.lookahead.as_mut() { la.take()? } else { None };
            if la_done.is_some() {
                self.stats.prof_la_wait_s += t_la_w.elapsed().as_secs_f64();
            }
            let la_issued = la_done.as_ref().map_or(0, |d| if d.il == il { d.expert_ids.len() } else { 0 });
            if let (Some(la), Some(done)) = (self.lookahead.as_mut(), la_done) {
                la.recycle(done.buf);
            }
            return Ok((0, la_issued));
        }

        // Phase 1 (metadata only, ~2 us): classify each missed expert into L2 hit, in-flight Lookahead hit
        // (using `pending_eids` WITHOUT blocking on `la.take()` yet!), or synchronous L3 NVMe read.
        let la_in_flight_for_il = self.lookahead.as_ref().is_some_and(|la| la.in_flight && la.pending_il == il);
        let la_issued = self.lookahead.as_ref().map_or(0, |la| {
            if la.in_flight && la.pending_il == il {
                la.pending_eids.len()
            } else {
                0
            }
        });

        let mut l2_copy_jobs: Vec<(u32, &mut [u8])> = Vec::with_capacity(expert_ids.len());
        let mut la_copy_jobs: Vec<(usize, usize, bool, usize, &mut [u8])> = Vec::new();
        let mut l3_jobs: Vec<(usize, usize, bool, &mut [u8])> = Vec::with_capacity(expert_ids.len());
        let mut rest = dst;
        for (j, &e_id) in expert_ids.iter().enumerate() {
            let take = stride.min(rest.len());
            let (rec_dst, tail) = rest.split_at_mut(take);
            rest = tail;
            let key = (il as u16, e_id as u16);
            let f = self.bump_freq(il, e_id);
            if let Some(slot_id) = self.cache.get_slot_touch(key) {
                l2_copy_jobs.push((slot_id, &mut rec_dst[..exp_bytes]));
                self.stats.l2_hits += 1;
            } else if la_in_flight_for_il {
                if let Some(la_idx) = self
                    .lookahead
                    .as_ref()
                    .and_then(|la| la.pending_eids.iter().position(|&x| x == e_id))
                {
                    la_copy_jobs.push((j, e_id, f >= 2, la_idx, &mut rec_dst[..exp_bytes]));
                } else {
                    l3_jobs.push((j, e_id, f >= 2, &mut rec_dst[..exp_bytes]));
                }
            } else {
                l3_jobs.push((j, e_id, f >= 2, &mut rec_dst[..exp_bytes]));
            }
        }
        let la_hits = la_copy_jobs.len();
        if la_hits > 0 {
            self.stats.lookahead_hits += la_hits as u64;
            self.stats.lookahead_bytes += (la_hits * exp_bytes) as u64;
            self.stats.l3_reads += la_hits as u64;
            self.stats.l3_bytes += (la_hits * exp_bytes) as u64;
        }

        // Phase 2 (overlapped via `rayon::scope`, strict DAG with zero blocking inside rayon workers):
        // - Branch A is spawned onto the global rayon pool to start L3 NVMe `seek_read`s at t=0 us.
        // - Branch B runs directly on the calling (main) thread: copies L2 RAM hits, harvests `la.take()`
        //   (whose background worker runs on its own private 2-thread pool), and copies Lookahead hits into `miss_stage`.
        let t_join = Instant::now();
        let shards = &*self.shards;
        let cache_ro = &self.cache;
        let lookahead_slot = &mut self.lookahead;
        let bounce_single = &mut self.bounce;
        #[cfg(windows)]
        let ov_pool = &mut self.ov_pool;

        let seek_ns = AtomicU64::new(0);
        let bounce_ns = AtomicU64::new(0);
        let mut l2_copy_s = 0.0f64;
        let mut la_wait_s = 0.0f64;
        let mut la_copy_s = 0.0f64;
        let had_l3 = !l3_jobs.is_empty();

        let mut l3_res: Result<(), EngineError> = Ok(());
        let mut la_res: Result<Option<LookaheadDone>, EngineError> = Ok(None);

        let mut run_branch_b =
            |l2_copy_s: &mut f64, la_wait_s: &mut f64, la_copy_s: &mut f64| -> Result<Option<LookaheadDone>, EngineError> {
                if !l2_copy_jobs.is_empty() {
                    let tc = Instant::now();
                    if l2_copy_jobs.len() == 1 {
                        let (slot_id, rec_dst) = &mut l2_copy_jobs[0];
                        rec_dst.copy_from_slice(&cache_ro.slot_slice(*slot_id)[..exp_bytes]);
                    } else {
                        l2_copy_jobs.par_iter_mut().for_each(|(slot_id, rec_dst)| {
                            rec_dst.copy_from_slice(&cache_ro.slot_slice(*slot_id)[..exp_bytes]);
                        });
                    }
                    *l2_copy_s = tc.elapsed().as_secs_f64();
                }
                let t_la_w = Instant::now();
                let la_done = if let Some(la) = lookahead_slot.as_mut() { la.take()? } else { None };
                if la_done.is_some() {
                    *la_wait_s = t_la_w.elapsed().as_secs_f64();
                }
                if let Some(done) = la_done.as_ref().filter(|d| d.il == il && d.exp_bytes == exp_bytes) {
                    if !la_copy_jobs.is_empty() {
                        let tc = Instant::now();
                        if la_copy_jobs.len() == 1 {
                            let (_, _, _, la_idx, rec_dst) = &mut la_copy_jobs[0];
                            let src = &done.buf[*la_idx * exp_bytes..(*la_idx + 1) * exp_bytes];
                            rec_dst.copy_from_slice(src);
                        } else {
                            la_copy_jobs.par_iter_mut().for_each(|(_, _, _, la_idx, rec_dst)| {
                                let src = &done.buf[*la_idx * exp_bytes..(*la_idx + 1) * exp_bytes];
                                rec_dst.copy_from_slice(src);
                            });
                        }
                        *la_copy_s = tc.elapsed().as_secs_f64();
                    }
                }
                Ok(la_done)
            };

        if had_l3 {
            rayon::scope(|s| {
                let l3_res_ref = &mut l3_res;
                let l3_jobs_ref = &mut l3_jobs;
                let seek_ns_ref = &seek_ns;
                let bounce_ns_ref = &bounce_ns;
                s.spawn(move |_| {
                    *l3_res_ref = (|| -> Result<(), EngineError> {
                        #[cfg(windows)]
                        let handled_ov = if desc.n_tensors >= 2 {
                            Self::try_fetch_overlapped(shards, ov_pool, &desc, l3_jobs_ref)?
                        } else {
                            false
                        };
                        #[cfg(not(windows))]
                        let handled_ov = false;

                        if !handled_ov {
                            let mut slice_tasks: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(l3_jobs_ref.len() * desc.n_tensors);
                            for (_, e_id, _, out) in l3_jobs_ref.iter_mut() {
                                let e = *e_id as u64;
                                let mut rem = &mut **out;
                                for k in 0..desc.n_tensors {
                                    let len = desc.slice_bytes[k] as usize;
                                    let (dst_k, tail) = rem.split_at_mut(len);
                                    rem = tail;
                                    slice_tasks.push((desc.shard_idx[k], desc.base_off[k] + e * desc.slice_bytes[k], dst_k));
                                }
                            }
                            if slice_tasks.len() == 1 {
                                let (s_idx, off, dst_k) = &mut slice_tasks[0];
                                read_shard_slice_timed(
                                    &shards[*s_idx],
                                    *off,
                                    dst_k,
                                    bounce_single,
                                    Some(seek_ns_ref),
                                    Some(bounce_ns_ref),
                                )?;
                            } else {
                                let n_threads = slice_tasks.len().min(l3_max_threads());
                                let chunk_sz = slice_tasks.len().div_ceil(n_threads);
                                slice_tasks
                                    .par_chunks_mut(chunk_sz)
                                    .try_for_each(|part| -> Result<(), EngineError> {
                                        WORKER_BOUNCE.with(|cell| {
                                            let mut local_bounce = cell.borrow_mut();
                                            for (s_idx, off, dst_k) in part.iter_mut() {
                                                read_shard_slice_timed(
                                                    &shards[*s_idx],
                                                    *off,
                                                    dst_k,
                                                    &mut local_bounce,
                                                    Some(seek_ns_ref),
                                                    Some(bounce_ns_ref),
                                                )?;
                                            }
                                            Ok(())
                                        })
                                    })?;
                            }
                        }
                        Ok(())
                    })();
                });
                la_res = run_branch_b(&mut l2_copy_s, &mut la_wait_s, &mut la_copy_s);
            });
        } else {
            la_res = run_branch_b(&mut l2_copy_s, &mut la_wait_s, &mut la_copy_s);
        }
        let join_wall_s = t_join.elapsed().as_secs_f64();
        let la_done = la_res?;
        if let Err(e) = l3_res {
            if let (Some(la), Some(done)) = (self.lookahead.as_mut(), la_done) {
                la.recycle(done.buf);
            }
            return Err(e);
        }

        // Phase 3 (L2 admission): either queue lightweight offsets for deferred flush during the GPU compute/DMA
        // wait window (`defer_admit == true`), or admit immediately in parallel into `OsChunk`s (`defer_admit == false`).
        let n_l3_reads = l3_jobs.len() as u64;
        let mut admit_s = 0.0f64;
        if !la_copy_jobs.is_empty() || !l3_jobs.is_empty() {
            if defer_admit {
                self.pending_l2_admits.reserve(la_copy_jobs.len() + l3_jobs.len());
                if la_done.as_ref().is_some_and(|d| d.il == il && d.exp_bytes == exp_bytes) {
                    for &(j, e_id, admit, _, _) in &la_copy_jobs {
                        self.pending_l2_admits.push((il, e_id, j * stride, exp_bytes, admit));
                    }
                }
                for &(j, e_id, admit, _) in &l3_jobs {
                    self.pending_l2_admits.push((il, e_id, j * stride, exp_bytes, admit));
                }
            } else {
                let any_admit = la_copy_jobs.iter().any(|&(_, _, a, _, _)| a) || l3_jobs.iter().any(|&(_, _, a, _)| a);
                let ta = Instant::now();
                self.maybe_adapt(false, any_admit);
                let mut admit_writes: Vec<(u32, &[u8])> = Vec::with_capacity(la_copy_jobs.len() + l3_jobs.len());
                if let Some(done) = la_done.as_ref().filter(|d| d.il == il && d.exp_bytes == exp_bytes) {
                    let freq_ref = &self.freq;
                    for &(_, e_id, admit, la_idx, _) in &la_copy_jobs {
                        if admit || !self.cache.is_full() {
                            if let Some(slot_id) = self.cache.alloc_slot_id_lfu((il as u16, e_id as u16), |l, ex| {
                                freq_ref.get(l as usize).and_then(|v| v.get(ex as usize)).copied().unwrap_or(0)
                            }) {
                                admit_writes.push((slot_id, &done.buf[la_idx * exp_bytes..(la_idx + 1) * exp_bytes]));
                            }
                        }
                    }
                }
                {
                    let freq_ref = &self.freq;
                    for &(_, e_id, admit, ref out) in &l3_jobs {
                        if admit || !self.cache.is_full() {
                            if let Some(slot_id) = self.cache.alloc_slot_id_lfu((il as u16, e_id as u16), |l, ex| {
                                freq_ref.get(l as usize).and_then(|v| v.get(ex as usize)).copied().unwrap_or(0)
                            }) {
                                admit_writes.push((slot_id, &out[..exp_bytes]));
                            }
                        }
                    }
                }
                self.cache.write_slots_parallel(&admit_writes);
                admit_s = ta.elapsed().as_secs_f64();
            }
        }

        if let (Some(la), Some(done)) = (self.lookahead.as_mut(), la_done) {
            la.recycle(done.buf);
        }

        // Update stats: when Branch B ran concurrently with Branch A (`had_l3`), `join_wall_s` already includes both.
        if had_l3 {
            self.stats.l3_time_s += join_wall_s;
        } else {
            self.stats.prof_l2_copy_s += l2_copy_s;
            self.stats.prof_la_wait_s += la_wait_s;
            self.stats.prof_la_copy_s += la_copy_s;
        }
        self.stats.prof_l2_admit_s += admit_s;
        self.stats.prof_l3_seek_ns += seek_ns.load(Ordering::Relaxed);
        self.stats.prof_l3_bounce_ns += bounce_ns.load(Ordering::Relaxed);
        self.stats.l3_reads += n_l3_reads;
        self.stats.l3_bytes += n_l3_reads * exp_bytes as u64;
        Ok((la_hits, la_issued))
    }

    /// Streams one full expert tensor (`which`: 0=gate, 1=up, 2=down) of layer `il` from disk in chunks
    /// of up to `chunk_bytes`, invoking `on_chunk(tensor_byte_offset, bytes)` for each chunk.
    /// Used for long prefill chunks (`bt >= 64`) without allocating GTT or faulting `mmap`.
    pub fn stream_layer_tensor(
        &mut self,
        il: usize,
        which: usize,
        chunk_bytes: usize,
        buf: &mut Vec<u8>,
        mut on_chunk: impl FnMut(u64, &[u8]) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let desc = self.layers[il].ok_or_else(|| EngineError::Backend(format!("layer {il} is not DiskCached")))?;
        debug_assert!(which < desc.n_tensors);
        let total = desc.total_bytes[which];
        let base = desc.base_off[which];
        let shard = &self.prefill_shards[desc.shard_idx[which]];
        let step = chunk_bytes.max(ALIGN).next_multiple_of(ALIGN);
        if buf.len() < step {
            buf.resize(step, 0);
        }
        let t0 = Instant::now();
        let mut off = 0u64;
        while off < total {
            let n = ((total - off) as usize).min(step);
            read_shard_chunked(shard, base + off, &mut buf[..n], &mut self.bounce)?;
            on_chunk(off, &buf[..n])?;
            off += n as u64;
        }
        self.stats.prefill_bytes += total;
        self.stats.prefill_time_s += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn l2_lru_enforces_cap_and_evicts_oldest() {
        // 1 chunk of 3 slots x 16 bytes = 48 bytes.
        let mut c = ExpertRamCache::new_chunked(48, 16, 48);
        assert_eq!(c.capacity_slots(), 3);
        c.alloc_slot((0, 1)).unwrap().fill(1);
        c.alloc_slot((0, 2)).unwrap().fill(2);
        c.alloc_slot((0, 3)).unwrap().fill(3);
        // Touch (0, 1) so (0, 2) becomes the LRU victim.
        assert_eq!(c.get((0, 1)).unwrap()[0], 1);
        c.alloc_slot((0, 4)).unwrap().fill(4);
        assert!(c.get((0, 2)).is_none());
        assert_eq!(c.get((0, 1)).unwrap()[0], 1);
        assert_eq!(c.get((0, 3)).unwrap()[0], 3);
        assert_eq!(c.get((0, 4)).unwrap()[0], 4);
    }

    #[test]
    fn l2_chunked_grow_and_shrink_preserves_hot_experts_in_tail_chunk() {
        // Chunk size = 2 slots x 16 bytes = 32 bytes. Start with 1 chunk (2 slots).
        let mut c = ExpertRamCache::new_chunked(32, 16, 32);
        assert_eq!(c.num_chunks(), 1);
        assert_eq!(c.capacity_slots(), 2);

        // Fill chunk 0 with (0, 1) and (0, 2).
        c.alloc_slot((0, 1)).unwrap().fill(11);
        c.alloc_slot((0, 2)).unwrap().fill(22);
        assert!(c.is_full());

        // Grow to chunk 1 (slots 2, 3) and fill with (0, 3) and (0, 4) — these are now MRU in the tail chunk!
        assert!(c.grow_one_chunk());
        assert_eq!(c.num_chunks(), 2);
        assert_eq!(c.capacity_slots(), 4);
        c.alloc_slot((0, 3)).unwrap().fill(33);
        c.alloc_slot((0, 4)).unwrap().fill(44);
        // LRU order (MRU -> LRU): (0,4), (0,3), (0,2), (0,1).
        // Touch (0, 1) so LRU order becomes: (0,1), (0,4), (0,3), (0,2).
        assert_eq!(c.get((0, 1)).unwrap()[0], 11);

        // Shrink chunk 1: must evict globally coldest 2 entries ((0,2) and (0,3))
        // and relocate hot (0,4) from chunk 1 into chunk 0 without losing data or corrupting LRU!
        assert!(c.shrink_one_chunk());
        assert_eq!(c.num_chunks(), 1);
        assert_eq!(c.capacity_slots(), 2);
        assert!(c.get((0, 2)).is_none(), "coldest (0,2) should be evicted");
        assert!(c.get((0, 3)).is_none(), "second coldest (0,3) should be evicted");
        assert_eq!(c.get((0, 1)).unwrap(), &[11u8; 16], "hot (0,1) must survive");
        assert_eq!(
            c.get((0, 4)).unwrap(),
            &[44u8; 16],
            "hot (0,4) relocated from dropped chunk must survive"
        );

        // Verify LRU still works cleanly after relocation: inserting (0,5) should evict (0,1) (since (0,4) was touched last).
        c.alloc_slot((0, 5)).unwrap().fill(55);
        assert!(c.get((0, 1)).is_none());
        assert_eq!(c.get((0, 4)).unwrap(), &[44u8; 16]);
        assert_eq!(c.get((0, 5)).unwrap(), &[55u8; 16]);
    }

    #[test]
    fn l2_adaptive_policy_respects_reserve_hysteresis_and_bounds() {
        // Chunk = 64 bytes (4 slots x 16 bytes). Policy: min=64, max=256, reserve=512, hysteresis=128.
        let policy = RamBudgetPolicy {
            dynamic: true,
            min_bytes: 64,
            max_bytes: 256,
            reserve_bytes: 512,
            hysteresis_bytes: 128,
        };
        let mut store = DiskExpertStore {
            shards: Arc::new(Vec::new()),
            prefill_shards: Arc::new(Vec::new()),
            layers: Arc::new(Vec::new()),
            freq: Vec::new(),
            access_ticks: 0,
            cache: ExpertRamCache::new_chunked(64, 16, 64),
            policy,
            low_mem: LowMemWatcher::new(),
            last_check: Instant::now(),
            last_grow: Instant::now(),
            bounce: AlignedBuf::new(4096),
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io: false,
            prefill_direct_io: false,
        };
        assert_eq!(store.l2_capacity_bytes(), 64);

        // Not full yet -> must NOT grow even with tons of free RAM.
        assert_eq!(store.adapt_step(4096, false, true), (64, 64));

        // Fill chunk 0 completely (4 slots).
        for e in 0..4u16 {
            store.cache.alloc_slot((0, e)).unwrap().fill(e as u8 + 1);
        }
        assert!(store.cache.is_full());

        // Inside deadband (avail = 600 < reserve 512 + hysteresis 128 + chunk 64 = 704) -> must NOT grow.
        assert_eq!(store.adapt_step(600, false, true), (64, 64));

        // Above threshold (avail = 800 >= 704) -> grows by 1 chunk (64 -> 128).
        assert_eq!(store.adapt_step(800, false, true), (64, 128));
        assert_eq!(store.stats.l2_grows, 1);

        // Fill chunk 1, then grow to 192.
        for e in 4..8u16 {
            store.cache.alloc_slot((0, e)).unwrap().fill(e as u8 + 1);
        }
        assert_eq!(store.adapt_step(1024, false, true), (128, 192));

        // External app eats RAM (avail = 400 < reserve 512, deficit = 112 -> drop 2 chunks down to min 64).
        assert_eq!(store.adapt_step(400, false, false), (192, 64));
        assert_eq!(store.stats.l2_shrinks, 1);

        // Low memory notification when already at min -> stays at min (64).
        assert_eq!(store.adapt_step(100, true, false), (64, 64));
    }

    #[test]
    fn l2_shrink_multiple_chunks_and_regrow_keeps_lru_integrity() {
        // 2 slots per chunk (32 bytes/chunk). Grow to 4 chunks (8 slots).
        let mut c = ExpertRamCache::new_chunked(32, 16, 32);
        for _ in 0..3 {
            assert!(c.grow_one_chunk());
        }
        assert_eq!(c.num_chunks(), 4);
        assert_eq!(c.capacity_slots(), 8);
        for k in 1..=8u16 {
            c.alloc_slot((0, k)).unwrap().fill(k as u8 * 10);
        }
        // Make (0, 2) and (0, 7) the two hottest (MRU) entries; (0, 7) lives in chunk 3!
        assert_eq!(c.get((0, 2)).unwrap()[0], 20);
        assert_eq!(c.get((0, 7)).unwrap()[0], 70);

        // Shrink 3 chunks in a row (4 -> 1 chunk, 8 -> 2 slots): ONLY (0, 2) and (0, 7) must survive!
        for _ in 0..3 {
            assert!(c.shrink_one_chunk());
        }
        assert_eq!(c.num_chunks(), 1);
        assert_eq!(c.capacity_slots(), 2);
        for k in [1u16, 3, 4, 5, 6, 8] {
            assert!(c.get((0, k)).is_none(), "cold key {k} should have been evicted");
        }
        assert_eq!(c.get((0, 2)).unwrap(), &[20u8; 16]);
        assert_eq!(c.get((0, 7)).unwrap(), &[70u8; 16]);

        // Regrow 1 -> 3 chunks (6 slots) and insert 4 fresh keys without evicting survivors.
        assert!(c.grow_one_chunk());
        assert!(c.grow_one_chunk());
        assert_eq!(c.capacity_slots(), 6);
        for k in 10..14u16 {
            c.alloc_slot((1, k)).unwrap().fill(k as u8);
        }
        assert_eq!(c.get((0, 2)).unwrap(), &[20u8; 16]);
        assert_eq!(c.get((0, 7)).unwrap(), &[70u8; 16]);
        for k in 10..14u16 {
            assert_eq!(c.get((1, k)).unwrap(), &[k as u8; 16]);
        }
    }

    #[test]
    fn l2_min_zero_low_mem_unknown_avail_and_fixed_mode() {
        let mk_store = |policy: RamBudgetPolicy, init_bytes: u64| DiskExpertStore {
            shards: Arc::new(Vec::new()),
            prefill_shards: Arc::new(Vec::new()),
            layers: Arc::new(Vec::new()),
            freq: Vec::new(),
            access_ticks: 0,
            cache: ExpertRamCache::new_chunked(init_bytes, 16, 64),
            policy,
            low_mem: LowMemWatcher::new(),
            last_check: Instant::now(),
            last_grow: Instant::now(),
            bounce: AlignedBuf::new(4096),
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io: false,
            prefill_direct_io: false,
        };

        // 1. Dynamic with min_bytes = 0: shrinks all the way to 0 chunks safely, then regrows cleanly.
        let p_zero = RamBudgetPolicy {
            dynamic: true,
            min_bytes: 0,
            max_bytes: 192,
            reserve_bytes: 512,
            hysteresis_bytes: 128,
        };
        let mut s = mk_store(p_zero, 128);
        assert_eq!(s.l2_capacity_bytes(), 128);
        // Unknown host RAM (avail=0) must NOT spuriously shrink!
        assert_eq!(s.adapt_step(0, false, false), (128, 128));
        // Windows low_mem signal forces immediate drop to 0 chunks.
        assert_eq!(s.adapt_step(200, true, false), (128, 0));
        assert!(s.cache.alloc_slot((0, 1)).is_none());
        // Recovery: cache is full (0 free slots) and ample RAM returns -> regrows to 64 bytes.
        assert_eq!(s.adapt_step(2048, false, true), (0, 64));
        s.cache.alloc_slot((0, 1)).unwrap().fill(99);
        assert_eq!(s.cache.get((0, 1)).unwrap(), &[99u8; 16]);

        // 2. Fixed mode (and fixed 0) never grows or shrinks regardless of avail/low_mem.
        let mut s_fix = mk_store(RamBudgetPolicy::fixed(128), 128);
        assert_eq!(s_fix.adapt_step(10, true, false), (128, 128));
        assert_eq!(s_fix.adapt_step(99999, false, true), (128, 128));
        let mut s_fix0 = mk_store(RamBudgetPolicy::fixed(0), 0);
        assert_eq!(s_fix0.l2_capacity_bytes(), 0);
        assert_eq!(s_fix0.adapt_step(99999, false, true), (0, 0));
        assert!(s_fix0.cache.alloc_slot((0, 1)).is_none());
    }

    #[test]
    fn direct_and_buffered_reads_match_exact_unaligned_slices() {
        let mut path = std::env::temp_dir();
        path.push(format!("ocak_disk_store_test_{}.bin", std::process::id()));
        // 256 KiB patterned file with non-aligned tensor offsets (e.g. 137, 8199, 65541).
        let data: Vec<u8> = (0..(256 * 1024)).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&data).unwrap();
        }
        for want_direct in [false, true] {
            let shard = open_shard(&path, want_direct).unwrap();
            let mut bounce = AlignedBuf::new(16 * 1024);
            for (off, len) in [(137u64, 5000usize), (4096, 4096), (8199, 12345), (262144 - 777, 777)] {
                let mut out = vec![0u8; len];
                read_shard_slice(&shard, off, &mut out, &mut bounce).unwrap();
                assert_eq!(
                    &out[..],
                    &data[off as usize..off as usize + len],
                    "direct={want_direct} off={off} len={len}"
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn direct_io_auto_picks_buffered_only_when_host_ram_has_headroom() {
        let gib = 1u64 << 30;
        let policy = RamBudgetPolicy {
            dynamic: true,
            min_bytes: 256 << 20,
            max_bytes: 3 * gib,
            reserve_bytes: 3 * gib,
            hysteresis_bytes: 512 << 20,
        };
        let experts_15g = 15 * gib;
        let dynamic_need = experts_15g + 3 * gib + (256 << 20); // 18.25 GiB
                                                                // Explicit overrides always win.
        assert!(resolve_direct_io(DirectIoMode::On, 64 * gib, experts_15g, policy));
        assert!(!resolve_direct_io(DirectIoMode::Off, 4 * gib, experts_15g, policy));
        // Auto: unknown available RAM (0) or tight RAM (e.g. 16 GiB laptop / small PC) keeps direct I/O.
        assert!(resolve_direct_io(DirectIoMode::Auto, 0, experts_15g, policy));
        assert!(resolve_direct_io(DirectIoMode::Auto, 8 * gib, experts_15g, policy));
        assert!(resolve_direct_io(DirectIoMode::Auto, dynamic_need - 1, experts_15g, policy));
        // Auto: ample free RAM (>= experts + reserve + dynamic min = 18.25 GiB) uses buffered reads (OS page cache).
        assert!(!resolve_direct_io(DirectIoMode::Auto, dynamic_need, experts_15g, policy));
        assert!(!resolve_direct_io(DirectIoMode::Auto, 28 * gib, experts_15g, policy));
        // Fixed L2 = 0 (`OCAK_EXPERT_RAM_MB=0`, where `policy.reserve_bytes == 0`) still keeps the default 3 GiB OS reserve.
        let no_l2 = RamBudgetPolicy::fixed(0);
        assert!(resolve_direct_io(DirectIoMode::Auto, 18 * gib - 1, experts_15g, no_l2));
        assert!(!resolve_direct_io(DirectIoMode::Auto, 18 * gib, experts_15g, no_l2));
        // Fixed L2 = 2 GiB accounts for both the upfront L2 cap and the default 3 GiB OS reserve (15 + 3 + 2 = 20 GiB).
        let fixed_2g = RamBudgetPolicy::fixed(2 * gib);
        assert!(resolve_direct_io(DirectIoMode::Auto, 20 * gib - 1, experts_15g, fixed_2g));
        assert!(!resolve_direct_io(DirectIoMode::Auto, 20 * gib, experts_15g, fixed_2g));
    }

    #[test]
    fn two_tensor_batch_fetch_and_l2_cache_roundtrip() {
        let mut path = std::env::temp_dir();
        path.push(format!("ocak_disk_store_2t_test_{}.bin", std::process::id()));
        // 4 experts x (up=512 B, down=768 B) at non-aligned file offsets.
        let n_exp = 4usize;
        let u_sl = 512usize;
        let d_sl = 768usize;
        let u_off = 137u64;
        let d_off = u_off + (n_exp * u_sl) as u64 + 77;
        let total_len = d_off as usize + n_exp * d_sl + 4096;
        let mut file_data = vec![0u8; total_len];
        for e in 0..n_exp {
            file_data[u_off as usize + e * u_sl..u_off as usize + (e + 1) * u_sl].fill((e as u8 + 1) * 11);
            file_data[d_off as usize + e * d_sl..d_off as usize + (e + 1) * d_sl].fill((e as u8 + 1) * 33);
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&file_data).unwrap();
        }
        let shard = open_shard(&path, true).unwrap();
        let prefill_shard = open_prefill_shard(&path, true).unwrap();
        let desc = LayerDiskDesc {
            n_tensors: 2,
            shard_idx: [0, 0, 0],
            base_off: [u_off, d_off, 0],
            slice_bytes: [u_sl as u64, d_sl as u64, 0],
            total_bytes: [(n_exp * u_sl) as u64, (n_exp * d_sl) as u64, 0],
            n_expert: n_exp,
        };
        assert_eq!(desc.expert_bytes(), u_sl + d_sl);
        let now = Instant::now();
        let mut store = DiskExpertStore {
            shards: Arc::new(vec![shard]),
            prefill_shards: Arc::new(vec![prefill_shard]),
            layers: Arc::new(vec![Some(desc)]),
            freq: vec![vec![0u16; n_exp]],
            access_ticks: 0,
            cache: ExpertRamCache::new_chunked(((u_sl + d_sl) * 4) as u64, u_sl + d_sl, (u_sl + d_sl) * 4),
            policy: RamBudgetPolicy::fixed(((u_sl + d_sl) * 4) as u64),
            low_mem: LowMemWatcher::new(),
            last_check: now,
            last_grow: now,
            bounce: AlignedBuf::new(16 * 1024),
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io: true,
            prefill_direct_io: true,
        };
        let stride = u_sl + d_sl;
        let mut out = vec![0u8; 2 * stride];
        // First fetch when L2 has empty slots: reads from L3 (slice-level parallel) and admits immediately into free L2 slots.
        store.fetch_experts_batch(0, &[1, 3], &mut out, stride).unwrap();
        assert_eq!(&out[..u_sl], &vec![22u8; u_sl][..]);
        assert_eq!(&out[u_sl..stride], &vec![66u8; d_sl][..]);
        assert_eq!(&out[stride..stride + u_sl], &vec![44u8; u_sl][..]);
        assert_eq!(&out[stride + u_sl..2 * stride], &vec![132u8; d_sl][..]);
        assert_eq!(store.stats().l2_hits, 0);
        assert_eq!(store.stats().l3_reads, 2);
        // Second fetch of expert 1: immediately served from L2 RAM hit (no redundant L3 read)!
        out.fill(0);
        store.fetch_experts_batch(0, &[1], &mut out[..stride], stride).unwrap();
        assert_eq!(&out[..u_sl], &vec![22u8; u_sl][..]);
        assert_eq!(&out[u_sl..stride], &vec![66u8; d_sl][..]);
        assert_eq!(store.stats().l2_hits, 1);
        assert_eq!(store.stats().l3_reads, 2);

        // Verify seed_frequencies + exclusive prewarm_from_counts populate L2 directly without L3 reads.
        store.seed_frequencies(0, &[1, 0, 5, 0]);
        let up_slice_all = &file_data[u_off as usize..u_off as usize + n_exp * u_sl];
        let dn_slice_all = &file_data[d_off as usize..d_off as usize + n_exp * d_sl];
        store.prewarm_from_counts(0, &[0, 0, 5, 0], &[up_slice_all, dn_slice_all], 2);
        assert_eq!(store.stats().l2_prewarms, 1);
        out.fill(0);
        store.fetch_experts_batch(0, &[2], &mut out[..stride], stride).unwrap();
        assert_eq!(&out[..u_sl], &vec![33u8; u_sl][..]);
        assert_eq!(&out[u_sl..stride], &vec![99u8; d_sl][..]);
        assert_eq!(store.stats().l2_hits, 2);
        assert_eq!(store.stats().l3_reads, 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn l2_lfu_eviction_protects_hot_expert_against_burst() {
        // 3 slots x 16 bytes. Insert hot key (0, 1) with freq=50, then cold (0, 2) freq=2, (0, 3) freq=3.
        let mut c = ExpertRamCache::new_chunked(48, 16, 48);
        let freqs = |l: u16, e: u16| -> u16 {
            match (l, e) {
                (0, 1) => 50,
                (0, 2) => 2,
                (0, 3) => 3,
                _ => 1,
            }
        };
        c.alloc_slot_lfu((0, 1), freqs).unwrap().fill(11);
        c.alloc_slot_lfu((0, 2), freqs).unwrap().fill(22);
        c.alloc_slot_lfu((0, 3), freqs).unwrap().fill(33);
        // LRU tail is (0, 1), which pure LRU would evict — sampled LFU-LRU must evict (0, 2) (lowest freq=2)!
        c.alloc_slot_lfu((0, 4), freqs).unwrap().fill(44);
        assert!(c.get((0, 2)).is_none(), "cold key (0,2) should have been evicted");
        assert_eq!(c.get((0, 1)).unwrap(), &[11u8; 16], "hot key (0,1) must survive burst");
        assert_eq!(c.get((0, 3)).unwrap(), &[33u8; 16]);
        assert_eq!(c.get((0, 4)).unwrap(), &[44u8; 16]);
    }

    #[test]
    fn lookahead_prefetch_serves_exact_hit_and_discards_false_positive_without_l2_pollution() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("ocak_lookahead_test_{}.bin", std::process::id()));
        let n_exp = 4usize;
        let u_sl = 4096usize;
        let d_sl = 2048usize;
        let u_off = 512u64;
        let d_off = u_off + (n_exp * u_sl) as u64;
        let mut file_data = vec![0u8; d_off as usize + n_exp * d_sl + 1024];
        for e in 0..n_exp {
            file_data[u_off as usize + e * u_sl..u_off as usize + (e + 1) * u_sl].fill((e as u8 + 1) * 17);
            file_data[d_off as usize + e * d_sl..d_off as usize + (e + 1) * d_sl].fill((e as u8 + 1) * 31);
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&file_data).unwrap();
            f.sync_all().unwrap();
        }
        let shard = open_shard(&path, true).unwrap();
        let prefill_shard = open_prefill_shard(&path, true).unwrap();
        let desc = LayerDiskDesc {
            n_tensors: 2,
            shard_idx: [0, 0, 0],
            base_off: [u_off, d_off, 0],
            slice_bytes: [u_sl as u64, d_sl as u64, 0],
            total_bytes: [(n_exp * u_sl) as u64, (n_exp * d_sl) as u64, 0],
            n_expert: n_exp,
        };
        let now = Instant::now();
        let mut store = DiskExpertStore {
            shards: Arc::new(vec![shard]),
            prefill_shards: Arc::new(vec![prefill_shard]),
            layers: Arc::new(vec![Some(desc)]),
            freq: vec![vec![0u16; n_exp]],
            access_ticks: 0,
            cache: ExpertRamCache::new_chunked(((u_sl + d_sl) * 4) as u64, u_sl + d_sl, (u_sl + d_sl) * 4),
            policy: RamBudgetPolicy::fixed(((u_sl + d_sl) * 4) as u64),
            low_mem: LowMemWatcher::new(),
            last_check: now,
            last_grow: now,
            bounce: AlignedBuf::new(16 * 1024),
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io: true,
            prefill_direct_io: true,
        };
        let stride = u_sl + d_sl;
        // Prefetch experts [1 (true hit), 2 (false positive)] asynchronously.
        let queued = store.start_lookahead(0, &[1, 2], 2);
        assert_eq!(queued, 2);
        // Actual exact routing only needs [1, 3] (expert 2 was mispredicted!).
        let mut out = vec![0u8; 2 * stride];
        let (hits, issued) = store.fetch_experts_batch_with_lookahead(0, &[1, 3], &mut out, stride).unwrap();
        assert_eq!(issued, 2);
        assert_eq!(hits, 1);
        assert_eq!(&out[..u_sl], &vec![34u8; u_sl][..]);
        assert_eq!(&out[u_sl..stride], &vec![62u8; d_sl][..]);
        assert_eq!(&out[stride..stride + u_sl], &vec![68u8; u_sl][..]);
        assert_eq!(&out[stride + u_sl..2 * stride], &vec![124u8; d_sl][..]);
        // Expert 1 & 3 admitted into L2; false-positive expert 2 MUST NOT pollute L2!
        assert!(store.contains_l2(0, 1));
        assert!(store.contains_l2(0, 3));
        assert!(!store.contains_l2(0, 2), "mispredicted expert 2 must not pollute L2");
        assert_eq!(store.stats().lookahead_issued, 2);
        assert_eq!(store.stats().lookahead_hits, 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn lookahead_parallel_overlap_stress_no_deadlock() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("ocak_lookahead_stress_{}.bin", std::process::id()));
        let n_exp = 16usize;
        let u_sl = 65536usize;
        let d_sl = 65536usize;
        let u_off = 512u64;
        let d_off = u_off + (n_exp * u_sl) as u64;
        let mut file_data = vec![0u8; d_off as usize + n_exp * d_sl + 4096];
        for e in 0..n_exp {
            file_data[u_off as usize + e * u_sl..u_off as usize + (e + 1) * u_sl].fill((e as u8).wrapping_mul(13).wrapping_add(7));
            file_data[d_off as usize + e * d_sl..d_off as usize + (e + 1) * d_sl].fill((e as u8).wrapping_mul(29).wrapping_add(3));
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&file_data).unwrap();
            f.sync_all().unwrap();
        }
        let shard = open_shard(&path, true).unwrap();
        let prefill_shard = open_prefill_shard(&path, true).unwrap();
        let desc = LayerDiskDesc {
            n_tensors: 2,
            shard_idx: [0, 0, 0],
            base_off: [u_off, d_off, 0],
            slice_bytes: [u_sl as u64, d_sl as u64, 0],
            total_bytes: [(n_exp * u_sl) as u64, (n_exp * d_sl) as u64, 0],
            n_expert: n_exp,
        };
        let stride = u_sl + d_sl;
        let now = Instant::now();
        let mut store = DiskExpertStore {
            shards: Arc::new(vec![shard]),
            prefill_shards: Arc::new(vec![prefill_shard]),
            layers: Arc::new(vec![Some(desc)]),
            freq: vec![vec![0u16; n_exp]],
            access_ticks: 0,
            // 6 L2 slots for 16 experts forces constant L2 hits + LFU evictions + parallel L2 admits.
            cache: ExpertRamCache::new_chunked((stride * 6) as u64, stride, stride * 6),
            policy: RamBudgetPolicy::fixed((stride * 6) as u64),
            low_mem: LowMemWatcher::new(),
            last_check: now,
            last_grow: now,
            bounce: AlignedBuf::new(256 * 1024),
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io: true,
            prefill_direct_io: true,
        };
        let mut out = vec![0u8; 8 * stride];
        for iter in 0..80usize {
            let pred0 = (iter * 3 + 1) % n_exp;
            let pred1 = (iter * 5 + 2) % n_exp;
            store.start_lookahead(0, &[pred0, pred1], 2);
            // Mix L2 hits, LA hit (pred0 on even iters), LA miss, and multiple L3 misses.
            let mut req = Vec::with_capacity(6);
            for k in 0..6usize {
                let e = if k == 0 && iter % 2 == 0 { pred0 } else { (iter + k * 3) % n_exp };
                if !req.contains(&e) {
                    req.push(e);
                }
            }
            let buf_len = req.len() * stride;
            out[..buf_len].fill(0);
            store
                .fetch_experts_batch_with_lookahead(0, &req, &mut out[..buf_len], stride)
                .unwrap();
            for (j, &e) in req.iter().enumerate() {
                let eu = (e as u8).wrapping_mul(13).wrapping_add(7);
                let ed = (e as u8).wrapping_mul(29).wrapping_add(3);
                let rec = &out[j * stride..(j + 1) * stride];
                assert_eq!(rec[0], eu, "iter={iter} e={e} up start mismatch");
                assert_eq!(rec[u_sl - 1], eu, "iter={iter} e={e} up end mismatch");
                assert_eq!(rec[u_sl], ed, "iter={iter} e={e} down start mismatch");
                assert_eq!(rec[stride - 1], ed, "iter={iter} e={e} down end mismatch");
            }
        }
        assert!(store.stats().l2_hits > 0);
        assert!(store.stats().lookahead_hits > 0);
        assert!(store.stats().l3_reads > 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn deferred_l2_admit_flushes_both_lookahead_and_l3_exact_bytes() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("ocak_defer_admit_test_{}.bin", std::process::id()));
        let n_exp = 6usize;
        let u_sl = 8192usize;
        let d_sl = 4096usize;
        let u_off = 512u64;
        let d_off = u_off + (n_exp * u_sl) as u64;
        let mut file_data = vec![0u8; d_off as usize + n_exp * d_sl + 4096];
        for e in 0..n_exp {
            file_data[u_off as usize + e * u_sl..u_off as usize + (e + 1) * u_sl].fill((e as u8 + 1) * 19);
            file_data[d_off as usize + e * d_sl..d_off as usize + (e + 1) * d_sl].fill((e as u8 + 1) * 37);
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&file_data).unwrap();
            f.sync_all().unwrap();
        }
        let shard = open_shard(&path, true).unwrap();
        let prefill_shard = open_prefill_shard(&path, true).unwrap();
        let desc = LayerDiskDesc {
            n_tensors: 2,
            shard_idx: [0, 0, 0],
            base_off: [u_off, d_off, 0],
            slice_bytes: [u_sl as u64, d_sl as u64, 0],
            total_bytes: [(n_exp * u_sl) as u64, (n_exp * d_sl) as u64, 0],
            n_expert: n_exp,
        };
        let stride = (u_sl + d_sl).next_multiple_of(256);
        let now = Instant::now();
        let mut store = DiskExpertStore {
            shards: Arc::new(vec![shard]),
            prefill_shards: Arc::new(vec![prefill_shard]),
            layers: Arc::new(vec![Some(desc)]),
            freq: vec![vec![0u16; n_exp]],
            access_ticks: 0,
            cache: ExpertRamCache::new_chunked(((u_sl + d_sl) * 4) as u64, u_sl + d_sl, (u_sl + d_sl) * 4),
            policy: RamBudgetPolicy::fixed(((u_sl + d_sl) * 4) as u64),
            low_mem: LowMemWatcher::new(),
            last_check: now,
            last_grow: now,
            bounce: AlignedBuf::new(32 * 1024),
            #[cfg(windows)]
            ov_pool: OverlappedPool::new(),
            lookahead: None,
            pending_l2_admits: Vec::new(),
            stats: DiskStoreStats::default(),
            direct_io: true,
            prefill_direct_io: true,
        };
        // Prefetch expert 1 via lookahead, then fetch [1 (LA hit), 4 (L3 miss)] with defer enabled.
        store.start_lookahead(0, &[1], 1);
        let mut miss_stage = vec![0u8; 2 * stride];
        let (hits, issued) = store
            .fetch_experts_batch_with_lookahead_deferred(0, &[1, 4], &mut miss_stage, stride, true)
            .unwrap();
        assert_eq!((hits, issued), (1, 1));
        assert!(store.has_pending_l2_admits());
        assert!(!store.contains_l2(0, 1) && !store.contains_l2(0, 4), "must not admit before flush");

        // Flush read-only from `miss_stage` (simulating GPU submit .. wait_and_read overlap).
        store.flush_pending_l2_admits(&miss_stage);
        assert!(!store.has_pending_l2_admits());
        assert!(store.contains_l2(0, 1) && store.contains_l2(0, 4));
        assert!(store.stats().prof_l2_admit_deferred_s >= 0.0);

        // Next fetch of [1, 4] must come 100% from L2 RAM with exact bytes and 0 extra L3 reads!
        let l3_before = store.stats().l3_reads;
        miss_stage.fill(0);
        store
            .fetch_experts_batch_with_lookahead_deferred(0, &[1, 4], &mut miss_stage, stride, true)
            .unwrap();
        assert_eq!(store.stats().l3_reads, l3_before);
        assert_eq!(store.stats().l2_hits, 2);
        assert_eq!(&miss_stage[..u_sl], &vec![38u8; u_sl][..]);
        assert_eq!(&miss_stage[u_sl..u_sl + d_sl], &vec![74u8; d_sl][..]);
        assert_eq!(&miss_stage[stride..stride + u_sl], &vec![95u8; u_sl][..]);
        assert_eq!(&miss_stage[stride + u_sl..stride + u_sl + d_sl], &vec![185u8; d_sl][..]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_shard_chunked_parallel_bands_match_exact_unaligned_bytes() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("ocak_chunked_par_test_{}.bin", std::process::id()));
        // 18 MiB (> 4 * 4 MiB threshold) starting at an unaligned offset (777 bytes) exercises all parallel bands.
        let unaligned_off = 777usize;
        let payload_len = (18 << 20) + 12345;
        let mut file_data = vec![0u8; unaligned_off + payload_len + 4096];
        for (i, b) in file_data[unaligned_off..unaligned_off + payload_len].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 11)) & 0xff) as u8;
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&file_data).unwrap();
            f.sync_all().unwrap();
        }
        let shard = open_prefill_shard(&path, true).unwrap();
        let mut got = vec![0u8; payload_len];
        let mut bounce = AlignedBuf::new(4 << 20);
        read_shard_chunked(&shard, unaligned_off as u64, &mut got, &mut bounce).unwrap();
        assert_eq!(got, &file_data[unaligned_off..unaligned_off + payload_len]);
        let _ = std::fs::remove_file(&path);
    }
}
