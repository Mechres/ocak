//! Phase 2 NVMe cold KV backing store for Residency-Biased Attention (RBA).
//!
//! Keeps KV memory bounded in both VRAM (`RbaGpuBank`) and host RAM (`KvRamPool`) across
//! `128K–1M` contexts on both discrete GPUs and UMA APUs:
//! - **Active tail** (`1` incomplete 16-token page per full-attention layer in RAM): zero disk I/O
//!   while appending decoded tokens into an in-progress page.
//! - **L2 RAM LRU pool** (`KvRamPool`): elastic OS-backed `16 MiB` chunks (`VirtualAlloc`/`VirtualFree`
//!   on Windows, `mmap`/`munmap` on Unix), lazily growing from `OCAK_RBA_RAM_MIN_MB` (default `128`)
//!   up to `OCAK_RBA_RAM_MAX_MB` (default `512`) while respecting OS free-RAM reserves and shrinking
//!   immediately under memory pressure.
//! - **L3 NVMe backing** (`KvFile`, 1 temporary 4K-aligned file per full-attention layer):
//!   - Linux: `O_DIRECT` + lock-free parallel `pread`/`pwrite`, unlinked immediately after open.
//!   - Windows: `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS |
//!     FILE_FLAG_DELETE_ON_CLOSE` with thread-local events for lock-free parallel reads/writes and
//!     guaranteed cleanup even on abnormal termination.
//!   - Decode writes run asynchronously on a dedicated background writer thread with an `Arc::ptr_eq`
//!     guarded `in_flight` map so read-after-write and cross-page MTP rollbacks stay linearizable.

use crate::exec::EngineError;
use rayon::prelude::*;
use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const ALIGN: usize = 4096;
const SENTINEL: u32 = u32::MAX;
const CHUNK_TARGET_BYTES: usize = 16 << 20;
const ADAPT_CHECK_INTERVAL: Duration = Duration::from_millis(250);
const GROW_COOLDOWN: Duration = Duration::from_millis(250);
const DEFAULT_HYSTERESIS_BYTES: u64 = 256 << 20;

/// Default minimum L2 KV RAM pool size in elastic auto mode (MiB).
pub const DEFAULT_RBA_RAM_MIN_MB: u64 = 128;
/// Default maximum L2 KV RAM pool size in elastic auto mode (MiB).
pub const DEFAULT_RBA_RAM_MAX_MB: u64 = 512;

static FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Backing tier policy for RBA cold KV (`OCAK_RBA_COLD=auto|gtt|nvme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RbaColdMode {
    /// Adaptive: keeps Phase 1 GTT (0 CPU stalls) on discrete GPUs while `cold_kv` fits comfortably
    /// in free host RAM, and switches to Phase 2 NVMe on large contexts (256K–1M) or UMA APUs.
    Auto,
    /// Always keep cold KV in Host GTT (Phase 1 behavior).
    Gtt,
    /// Always store cold KV in `RbaNvmeStore` (L2 bounded RAM + L3 4K-aligned NVMe temp files).
    Nvme,
}

impl RbaColdMode {
    pub fn from_env() -> Self {
        match std::env::var("OCAK_RBA_COLD").ok().as_deref().map(str::trim) {
            Some("gtt" | "GTT" | "ram" | "RAM") => Self::Gtt,
            Some("nvme" | "NVME" | "disk" | "DISK") => Self::Nvme,
            _ => Self::Auto,
        }
    }
}

/// Direct-I/O mode for the NVMe cold KV files (`OCAK_RBA_DIRECT_IO=auto|0|1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RbaDirectIo {
    Auto,
    Off,
    On,
}

impl RbaDirectIo {
    pub fn from_env() -> Self {
        match std::env::var("OCAK_RBA_DIRECT_IO").ok().as_deref().map(str::trim) {
            Some("0" | "off" | "OFF" | "false" | "FALSE") => Self::Off,
            Some("1" | "on" | "ON" | "true" | "TRUE") => Self::On,
            _ => Self::Auto,
        }
    }

    pub fn want_direct(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Adaptive sizing policy for the L2 KV RAM LRU pool (`OCAK_RBA_RAM_MB=auto|N`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RbaRamPolicy {
    pub dynamic: bool,
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub reserve_bytes: u64,
    pub hysteresis_bytes: u64,
}

impl RbaRamPolicy {
    pub fn from_env(is_apu: bool) -> Self {
        if let Ok(raw) = std::env::var("OCAK_RBA_RAM_MB") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
                if let Ok(mb) = trimmed.parse::<u64>() {
                    return Self::fixed(mb << 20);
                }
            }
        }
        let read_mb = |k: &str, def: u64| -> u64 { std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(def) << 20 };
        let min_bytes = read_mb("OCAK_RBA_RAM_MIN_MB", DEFAULT_RBA_RAM_MIN_MB);
        let max_bytes = read_mb("OCAK_RBA_RAM_MAX_MB", DEFAULT_RBA_RAM_MAX_MB).max(min_bytes);
        let default_res_mb = if is_apu { 2048 } else { 3072 };
        let raw_reserve = std::env::var("OCAK_RBA_RAM_RESERVE_MB")
            .ok()
            .or_else(|| std::env::var("OCAK_EXPERT_RAM_RESERVE_MB").ok())
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(default_res_mb << 20, |mb| mb << 20);
        // Never demand a reserve above half of physical RAM so small-RAM hosts (e.g. 7.45 GiB APU)
        // still allow bounded L2 caching when healthy headroom exists.
        let total = ocak_sysfs::amdgpu::host_memory().total_bytes;
        let reserve_bytes = if total > 0 { raw_reserve.min(total / 2) } else { raw_reserve };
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

/// Configuration for [`RbaNvmeStore`].
#[derive(Debug, Clone)]
pub struct RbaNvmeConfig {
    pub ram_policy: RbaRamPolicy,
    pub direct_io: RbaDirectIo,
    pub dir: PathBuf,
}

impl RbaNvmeConfig {
    pub fn from_env(is_apu: bool) -> Self {
        let dir = std::env::var("OCAK_RBA_NVME_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(default_kv_temp_dir);
        Self {
            ram_policy: RbaRamPolicy::from_env(is_apu),
            direct_io: RbaDirectIo::from_env(),
            dir,
        }
    }
}

fn default_kv_temp_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.is_empty() {
                return PathBuf::from(local).join("ocak").join("kv");
            }
        }
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("ocak").join("kv");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home).join(".cache").join("ocak").join("kv");
            }
        }
    }
    std::env::temp_dir().join("ocak-kv")
}

/// Cumulative L2 RAM / L3 NVMe diagnostics for `OCAK_RBA_PROF=1`.
#[derive(Debug, Default, Clone, Copy)]
pub struct RbaNvmeStats {
    pub tail_hits: u64,
    pub inflight_hits: u64,
    pub l2_hits: u64,
    pub l3_reads: u64,
    pub l3_ops: u64,
    pub l3_bytes: u64,
    pub l3_time_s: f64,
    pub writes_pages: u64,
    pub writes_bytes: u64,
    pub l2_grows: u64,
    pub l2_shrinks: u64,
}

impl RbaNvmeStats {
    pub fn ram_hits(&self) -> u64 {
        self.tail_hits + self.inflight_hits + self.l2_hits
    }

    pub fn l2_hit_rate(&self) -> f64 {
        let tot = self.ram_hits() + self.l3_reads;
        if tot == 0 {
            0.0
        } else {
            self.ram_hits() as f64 / tot as f64
        }
    }
}

/// 4K-aligned heap scratch buffer for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` I/O.
struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

// SAFETY: `AlignedBuf` exclusively owns its aligned heap allocation and is never aliased.
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(min_bytes: usize) -> Self {
        let cap = min_bytes.max(ALIGN).next_multiple_of(ALIGN);
        let layout = Layout::from_size_align(cap, ALIGN).expect("aligned layout");
        // SAFETY: `cap >= ALIGN > 0` and `ALIGN` is a power of two.
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null(), "out of memory allocating {cap}-byte aligned KV buffer");
        Self { ptr, cap }
    }

    fn ensure(&mut self, min_bytes: usize) {
        if min_bytes <= self.cap {
            return;
        }
        *self = Self::new(min_bytes);
    }

    #[inline]
    fn slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.cap);
        // SAFETY: `len <= self.cap` and `self.ptr` is valid for `self.cap` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }

    #[inline]
    fn slice_mut(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.cap);
        // SAFETY: `len <= self.cap` and `self.ptr` is exclusively owned.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, ALIGN).expect("aligned layout");
        // SAFETY: matches `alloc(layout)` in `AlignedBuf::new`.
        unsafe { dealloc(self.ptr, layout) };
    }
}

/// OS-backed memory chunk whose physical pages and commit charge return immediately on `Drop`.
struct OsChunk {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `OsChunk` exclusively owns its OS memory mapping.
unsafe impl Send for OsChunk {}
unsafe impl Sync for OsChunk {}

#[cfg(windows)]
mod win_sys {
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const LOW_MEMORY_RESOURCE_NOTIFICATION: i32 = 0;

    pub const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    pub const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    pub const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    pub const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

    const ERROR_HANDLE_EOF: u32 = 38;
    const ERROR_IO_PENDING: u32 = 997;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }

    extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        pub fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        pub fn CreateMemoryResourceNotification(notification_type: i32) -> *mut c_void;
        pub fn QueryMemoryResourceNotification(handle: *mut c_void, resource_state: *mut i32) -> i32;
        pub fn CreateEventW(attrs: *const c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
        pub fn ResetEvent(h_event: *mut c_void) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
        fn ReadFile(file: *mut c_void, buf: *mut c_void, len: u32, read: *mut u32, overlapped: *mut Overlapped) -> i32;
        fn WriteFile(file: *mut c_void, buf: *const c_void, len: u32, written: *mut u32, overlapped: *mut Overlapped) -> i32;
        fn GetOverlappedResult(file: *mut c_void, overlapped: *mut Overlapped, transferred: *mut u32, wait: i32) -> i32;
        fn GetLastError() -> u32;
    }

    struct ThreadEvent(*mut c_void);

    impl ThreadEvent {
        fn new() -> io::Result<Self> {
            // SAFETY: null security attributes and name create an unnamed manual-reset event.
            let h = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if h.is_null() {
                Err(io::Error::last_os_error())
            } else {
                Ok(Self(h))
            }
        }
    }

    impl Drop for ThreadEvent {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by `CreateEventW`.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    thread_local! {
        static IO_EVENT: RefCell<Option<ThreadEvent>> = const { RefCell::new(None) };
    }

    fn thread_event() -> io::Result<*mut c_void> {
        IO_EVENT.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                *slot = Some(ThreadEvent::new()?);
            }
            Ok(slot.as_ref().unwrap().0)
        })
    }

    pub fn read_overlapped(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let len = dst.len().min(u32::MAX as usize) as u32;
        let h_event = thread_event()?;
        // SAFETY: `ov` and `dst` stay alive until synchronous completion or `GetOverlappedResult(..., wait=1)`.
        unsafe {
            ResetEvent(h_event);
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: offset as u32,
                offset_high: (offset >> 32) as u32,
                h_event,
            };
            let mut got = 0u32;
            let raw = file.as_raw_handle();
            if ReadFile(raw, dst.as_mut_ptr().cast(), len, &mut got, &mut ov) != 0 {
                return Ok(got as usize);
            }
            let err = GetLastError();
            if err == ERROR_HANDLE_EOF {
                return Ok(0);
            }
            if err == ERROR_IO_PENDING {
                if GetOverlappedResult(raw, &mut ov, &mut got, 1) != 0 {
                    return Ok(got as usize);
                }
                let werr = GetLastError();
                if werr == ERROR_HANDLE_EOF {
                    return Ok(0);
                }
                return Err(io::Error::from_raw_os_error(werr as i32));
            }
            Err(io::Error::from_raw_os_error(err as i32))
        }
    }

    pub fn write_overlapped(file: &File, offset: u64, src: &[u8]) -> io::Result<usize> {
        if src.is_empty() {
            return Ok(0);
        }
        let len = src.len().min(u32::MAX as usize) as u32;
        let h_event = thread_event()?;
        // SAFETY: `ov` and `src` stay alive until synchronous completion or `GetOverlappedResult(..., wait=1)`.
        unsafe {
            ResetEvent(h_event);
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: offset as u32,
                offset_high: (offset >> 32) as u32,
                h_event,
            };
            let mut put = 0u32;
            let raw = file.as_raw_handle();
            if WriteFile(raw, src.as_ptr().cast(), len, &mut put, &mut ov) != 0 {
                return Ok(put as usize);
            }
            let err = GetLastError();
            if err == ERROR_IO_PENDING {
                if GetOverlappedResult(raw, &mut ov, &mut put, 1) != 0 {
                    return Ok(put as usize);
                }
                return Err(io::Error::from_raw_os_error(GetLastError() as i32));
            }
            Err(io::Error::from_raw_os_error(err as i32))
        }
    }
}

impl OsChunk {
    fn new(len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        #[cfg(windows)]
        {
            // SAFETY: anonymous private RW allocation from Windows virtual memory manager.
            let p = unsafe {
                win_sys::VirtualAlloc(
                    std::ptr::null_mut(),
                    len,
                    win_sys::MEM_COMMIT | win_sys::MEM_RESERVE,
                    win_sys::PAGE_READWRITE,
                )
            };
            if p.is_null() {
                None
            } else {
                Some(Self { ptr: p as *mut u8, len })
            }
        }
        #[cfg(unix)]
        {
            // SAFETY: anonymous private RW mapping.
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
                None
            } else {
                Some(Self { ptr: p as *mut u8, len })
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let layout = Layout::from_size_align(len, ALIGN).ok()?;
            let p = unsafe { alloc(layout) };
            if p.is_null() {
                None
            } else {
                Some(Self { ptr: p, len })
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusively owned and valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for OsChunk {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        #[cfg(windows)]
        // SAFETY: matches `VirtualAlloc` in `OsChunk::new`.
        unsafe {
            win_sys::VirtualFree(self.ptr as *mut _, 0, win_sys::MEM_RELEASE);
        }
        #[cfg(unix)]
        // SAFETY: matches `mmap` in `OsChunk::new`.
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

struct LowMemWatcher {
    #[cfg(windows)]
    handle: *mut std::ffi::c_void,
}

// SAFETY: kernel resource notification handle is safe to move across threads.
unsafe impl Send for LowMemWatcher {}

impl LowMemWatcher {
    fn new() -> Self {
        #[cfg(windows)]
        {
            // SAFETY: constant 0 = LowMemoryResourceNotification.
            let handle = unsafe { win_sys::CreateMemoryResourceNotification(win_sys::LOW_MEMORY_RESOURCE_NOTIFICATION) };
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
            let mut state = 0i32;
            // SAFETY: valid handle created by `CreateMemoryResourceNotification`.
            let ok = unsafe { win_sys::QueryMemoryResourceNotification(self.handle, &mut state) };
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
            // SAFETY: owned handle.
            unsafe {
                win_sys::CloseHandle(self.handle);
            }
        }
    }
}

/// One temporary 4K-aligned backing file for a single full-attention layer.
struct KvFile {
    file: File,
    direct: bool,
    /// Flips to `false` if the OS/GPU driver rejects direct DMA straight into a `vkMapMemory` buffer.
    zero_copy_ok: AtomicBool,
}

impl KvFile {
    fn create_temp(dir: &Path, layer: usize, want_direct: bool) -> Result<Self, EngineError> {
        std::fs::create_dir_all(dir).map_err(|e| EngineError::Backend(format!("rba_nvme: create dir {}: {e}", dir.display())))?;
        let pid = std::process::id();
        let seq = FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("rba-kv-{pid}-{seq}-L{layer}.bin"));

        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let base_flags = win_sys::FILE_FLAG_OVERLAPPED | win_sys::FILE_FLAG_RANDOM_ACCESS | win_sys::FILE_FLAG_DELETE_ON_CLOSE;
            if want_direct {
                if let Ok(file) = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .custom_flags(base_flags | win_sys::FILE_FLAG_NO_BUFFERING)
                    .open(&path)
                {
                    return Ok(Self {
                        file,
                        direct: true,
                        zero_copy_ok: AtomicBool::new(true),
                    });
                }
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(base_flags)
                .open(&path)
                .map_err(|e| EngineError::Backend(format!("rba_nvme: create {}: {e}", path.display())))?;
            Ok(Self {
                file,
                direct: false,
                zero_copy_ok: AtomicBool::new(true),
            })
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let mut direct = false;
            let file = if want_direct {
                #[cfg(target_os = "linux")]
                let attempt = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path);
                #[cfg(not(target_os = "linux"))]
                let attempt: io::Result<File> = Err(io::Error::new(io::ErrorKind::Unsupported, "O_DIRECT"));
                match attempt {
                    Ok(f) => {
                        direct = true;
                        f
                    }
                    Err(_) => OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create_new(true)
                        .open(&path)
                        .map_err(|e| EngineError::Backend(format!("rba_nvme: create {}: {e}", path.display())))?,
                }
            } else {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(|e| EngineError::Backend(format!("rba_nvme: create {}: {e}", path.display())))?
            };
            // On Linux Btrfs (e.g. `compress=zstd`), mark the empty inode `FS_NOCOW_FL` before any
            // writes so `O_DIRECT` performs real hardware direct I/O without silent page-cache
            // fallback or CoW extent fragmentation. Ignored on filesystems that don't support it.
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::io::AsRawFd;
                #[cfg(target_pointer_width = "64")]
                const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
                #[cfg(target_pointer_width = "64")]
                const FS_IOC_SETFLAGS: u64 = 0x4008_6602;
                #[cfg(target_pointer_width = "32")]
                const FS_IOC_GETFLAGS: u32 = 0x8004_6601;
                #[cfg(target_pointer_width = "32")]
                const FS_IOC_SETFLAGS: u32 = 0x4004_6602;
                const FS_NOCOW_FL: libc::c_int = 0x0080_0000;
                let fd = file.as_raw_fd();
                let mut flags: libc::c_int = 0;
                // SAFETY: `fd` is a valid open file descriptor and `flags` is an initialized `c_int`.
                unsafe {
                    if libc::ioctl(fd, FS_IOC_GETFLAGS as _, &mut flags) == 0 {
                        flags |= FS_NOCOW_FL;
                        let _ = libc::ioctl(fd, FS_IOC_SETFLAGS as _, &flags);
                    }
                }
            }
            // POSIX unlink-on-open guarantees zero leaked temp files even on SIGKILL.
            let _ = std::fs::remove_file(&path);
            Ok(Self {
                file,
                direct,
                zero_copy_ok: AtomicBool::new(true),
            })
        }
    }

    /// Opens an existing file read-only so tests can trigger deterministic `write_all_at` failures
    /// on both Windows (`ERROR_ACCESS_DENIED`) and Unix (`EBADF`, even when running as root).
    #[cfg(test)]
    fn open_read_only_for_test(path: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(win_sys::FILE_FLAG_OVERLAPPED)
                .open(path)?;
            Ok(Self {
                file,
                direct: false,
                zero_copy_ok: AtomicBool::new(true),
            })
        }
        #[cfg(unix)]
        {
            let file = OpenOptions::new().read(true).open(path)?;
            Ok(Self {
                file,
                direct: false,
                zero_copy_ok: AtomicBool::new(true),
            })
        }
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let mut done = 0usize;
        while done < dst.len() {
            let n = self.read_once(offset + done as u64, &mut dst[done..])?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("rba_nvme short read at offset {}", offset + done as u64),
                ));
            }
            done += n;
        }
        Ok(())
    }

    fn write_all_at(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        let mut done = 0usize;
        while done < src.len() {
            let n = self.write_once(offset + done as u64, &src[done..])?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!("rba_nvme zero-byte write at offset {}", offset + done as u64),
                ));
            }
            done += n;
        }
        Ok(())
    }

    fn read_once(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        #[cfg(windows)]
        {
            win_sys::read_overlapped(&self.file, offset, dst)
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_at(dst, offset)
        }
    }

    fn write_once(&self, offset: u64, src: &[u8]) -> io::Result<usize> {
        #[cfg(windows)]
        {
            win_sys::write_overlapped(&self.file, offset, src)
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.write_at(src, offset)
        }
    }

    /// Reads one 4K-aligned page slot at `offset` directly into `dst_aligned` (length `disk_stride`)
    /// if direct DMA is accepted, else via a thread-local 4K bounce buffer.
    fn read_page_direct_or_bounce(
        &self,
        offset: u64,
        dst_slot: &mut [u8],
        page_bytes: usize,
        disk_stride: usize,
        bounce: &mut AlignedBuf,
    ) -> io::Result<()> {
        debug_assert!(offset.is_multiple_of(ALIGN as u64));
        debug_assert!(disk_stride.is_multiple_of(ALIGN));
        let can_zero_copy = (!self.direct || self.zero_copy_ok.load(Ordering::Relaxed))
            && (dst_slot.as_ptr() as usize).is_multiple_of(ALIGN)
            && dst_slot.len() >= disk_stride;
        if can_zero_copy {
            match self.read_exact_at(offset, &mut dst_slot[..disk_stride]) {
                Ok(()) => return Ok(()),
                Err(_) if self.direct => {
                    self.zero_copy_ok.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }
        bounce.ensure(disk_stride);
        self.read_exact_at(offset, bounce.slice_mut(disk_stride))?;
        dst_slot[..page_bytes].copy_from_slice(&bounce.slice(disk_stride)[..page_bytes]);
        Ok(())
    }

    fn truncate_zero(&self) -> io::Result<()> {
        self.file.set_len(0)
    }
}

thread_local! {
    static WORKER_BOUNCE: std::cell::RefCell<Option<AlignedBuf>> = const { std::cell::RefCell::new(None) };
}

fn with_worker_bounce<R>(min_bytes: usize, f: impl FnOnce(&mut AlignedBuf) -> R) -> R {
    WORKER_BOUNCE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let buf = slot.get_or_insert_with(|| AlignedBuf::new(min_bytes));
        buf.ensure(min_bytes);
        f(buf)
    })
}

/// Elastic chunked OS-backed L2 RAM LRU cache for cold KV pages.
struct KvRamPool {
    policy: RbaRamPolicy,
    page_bytes: usize,
    slots_per_chunk: usize,
    chunk_bytes: usize,
    min_chunks: usize,
    max_chunks: usize,
    chunks: Vec<OsChunk>,
    keys: Vec<Option<(u16, u32)>>,
    prev: Vec<u32>,
    next: Vec<u32>,
    free: Vec<u32>,
    map: HashMap<(u16, u32), u32>,
    head: u32,
    tail: u32,
    low_mem: LowMemWatcher,
    last_check: Instant,
    last_grow: Instant,
    grows: u64,
    shrinks: u64,
}

impl KvRamPool {
    fn new(page_bytes: usize, policy: RbaRamPolicy) -> Self {
        let page_bytes = page_bytes.max(16);
        let slots_per_chunk = (CHUNK_TARGET_BYTES / page_bytes).max(16);
        let chunk_bytes = (slots_per_chunk * page_bytes).next_multiple_of(ALIGN);
        let min_chunks = if policy.min_bytes == 0 {
            0
        } else {
            (policy.min_bytes as usize).div_ceil(chunk_bytes).max(1)
        };
        let max_chunks = if policy.max_bytes == 0 {
            0
        } else {
            (policy.max_bytes as usize).div_ceil(chunk_bytes).max(min_chunks)
        };
        let init_chunks = if policy.dynamic { min_chunks } else { max_chunks };
        let mut pool = Self {
            policy,
            page_bytes,
            slots_per_chunk,
            chunk_bytes,
            min_chunks,
            max_chunks,
            chunks: Vec::with_capacity(max_chunks),
            keys: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            free: Vec::new(),
            map: HashMap::new(),
            head: SENTINEL,
            tail: SENTINEL,
            low_mem: LowMemWatcher::new(),
            last_check: Instant::now() - ADAPT_CHECK_INTERVAL,
            last_grow: Instant::now() - GROW_COOLDOWN,
            grows: 0,
            shrinks: 0,
        };
        for _ in 0..init_chunks {
            if !pool.push_chunk() {
                break;
            }
        }
        pool
    }

    fn capacity_bytes(&self) -> u64 {
        (self.chunks.len() * self.chunk_bytes) as u64
    }

    fn push_chunk(&mut self) -> bool {
        if self.chunks.len() >= self.max_chunks {
            return false;
        }
        let Some(chunk) = OsChunk::new(self.chunk_bytes) else {
            return false;
        };
        let base = self.keys.len();
        self.chunks.push(chunk);
        self.keys.resize(base + self.slots_per_chunk, None);
        self.prev.resize(base + self.slots_per_chunk, SENTINEL);
        self.next.resize(base + self.slots_per_chunk, SENTINEL);
        for s in (base..base + self.slots_per_chunk).rev() {
            self.free.push(s as u32);
        }
        true
    }

    #[inline]
    fn slot_slice(&self, slot: u32) -> &[u8] {
        let s = slot as usize;
        let ci = s / self.slots_per_chunk;
        let off = (s % self.slots_per_chunk) * self.page_bytes;
        &self.chunks[ci].as_slice()[off..off + self.page_bytes]
    }

    #[inline]
    fn slot_slice_mut(&mut self, slot: u32) -> &mut [u8] {
        let s = slot as usize;
        let ci = s / self.slots_per_chunk;
        let off = (s % self.slots_per_chunk) * self.page_bytes;
        &mut self.chunks[ci].as_mut_slice()[off..off + self.page_bytes]
    }

    fn unlink(&mut self, s: u32) {
        let p = self.prev[s as usize];
        let n = self.next[s as usize];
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
        self.prev[s as usize] = SENTINEL;
        self.next[s as usize] = SENTINEL;
    }

    fn push_front(&mut self, s: u32) {
        self.prev[s as usize] = SENTINEL;
        self.next[s as usize] = self.head;
        if self.head != SENTINEL {
            self.prev[self.head as usize] = s;
        } else {
            self.tail = s;
        }
        self.head = s;
    }

    fn peek(&self, layer: u16, page: u32) -> Option<&[u8]> {
        let &slot = self.map.get(&(layer, page))?;
        Some(self.slot_slice(slot))
    }

    fn get_slot(&mut self, layer: u16, page: u32) -> Option<u32> {
        let &slot = self.map.get(&(layer, page))?;
        if self.head != slot {
            self.unlink(slot);
            self.push_front(slot);
        }
        Some(slot)
    }

    fn get(&mut self, layer: u16, page: u32) -> Option<&[u8]> {
        let slot = self.get_slot(layer, page)?;
        Some(self.slot_slice(slot))
    }

    fn put(&mut self, layer: u16, page: u32, data: &[u8]) {
        if self.max_chunks == 0 {
            return;
        }
        let pb = self.page_bytes;
        debug_assert!(data.len() >= pb);
        if let Some(&slot) = self.map.get(&(layer, page)) {
            self.slot_slice_mut(slot).copy_from_slice(&data[..pb]);
            if self.head != slot {
                self.unlink(slot);
                self.push_front(slot);
            }
            return;
        }
        if self.free.is_empty() && self.policy.dynamic && self.chunks.len() < self.max_chunks {
            self.try_grow_one();
        }
        let slot = if let Some(s) = self.free.pop() {
            s
        } else if self.tail != SENTINEL {
            let victim = self.tail;
            self.unlink(victim);
            if let Some(old_k) = self.keys[victim as usize].take() {
                self.map.remove(&old_k);
            }
            victim
        } else {
            return;
        };
        self.slot_slice_mut(slot).copy_from_slice(&data[..pb]);
        self.keys[slot as usize] = Some((layer, page));
        self.map.insert((layer, page), slot);
        self.push_front(slot);
    }

    fn try_grow_one(&mut self) {
        let now = Instant::now();
        if now.duration_since(self.last_grow) < GROW_COOLDOWN || self.low_mem.is_low() {
            return;
        }
        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        if avail == 0 {
            return;
        }
        let need = self.policy.reserve_bytes + self.policy.hysteresis_bytes + self.chunk_bytes as u64;
        if avail >= need && self.push_chunk() {
            self.last_grow = now;
            self.grows += 1;
        }
    }

    fn adapt(&mut self, force: bool) {
        if !self.policy.dynamic || self.chunks.len() <= self.min_chunks {
            return;
        }
        let now = Instant::now();
        if !force && now.duration_since(self.last_check) < ADAPT_CHECK_INTERVAL {
            return;
        }
        self.last_check = now;
        let low = self.low_mem.is_low();
        let avail = ocak_sysfs::amdgpu::host_memory().available_bytes;
        if !low && (avail == 0 || avail >= self.policy.reserve_bytes) {
            return;
        }
        let deficit = if low {
            (self.chunk_bytes * 2) as u64
        } else {
            self.policy.reserve_bytes.saturating_sub(avail)
        };
        let drop_n = ((deficit as usize).div_ceil(self.chunk_bytes)).max(1);
        for _ in 0..drop_n {
            if self.chunks.len() <= self.min_chunks {
                break;
            }
            self.pop_chunk();
            self.shrinks += 1;
        }
    }

    fn pop_chunk(&mut self) {
        if self.chunks.is_empty() {
            return;
        }
        let new_limit = (self.chunks.len() - 1) * self.slots_per_chunk;
        // Remove any free-list entries belonging to the popped tail chunk.
        self.free.retain(|&s| (s as usize) < new_limit);

        // Relocate hot entries from the popped chunk into lower free/cold slots if available.
        let mut to_relocate: Vec<((u16, u32), Vec<u8>)> = Vec::new();
        for s in new_limit..self.keys.len() {
            if let Some(k) = self.keys[s].take() {
                self.unlink(s as u32);
                self.map.remove(&k);
                if new_limit > 0 {
                    to_relocate.push((k, self.slot_slice(s as u32).to_vec()));
                }
            }
        }
        self.keys.truncate(new_limit);
        self.prev.truncate(new_limit);
        self.next.truncate(new_limit);
        self.chunks.pop();

        // Keep as many relocated entries as fit in remaining free slots (MRU-preserving best effort).
        for (k, data) in to_relocate {
            let Some(dst) = self.free.pop() else {
                break;
            };
            self.slot_slice_mut(dst).copy_from_slice(&data);
            self.keys[dst as usize] = Some(k);
            self.map.insert(k, dst);
            self.push_front(dst);
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.keys.fill(None);
        self.prev.fill(SENTINEL);
        self.next.fill(SENTINEL);
        self.head = SENTINEL;
        self.tail = SENTINEL;
        self.free.clear();
        for s in (0..self.keys.len()).rev() {
            self.free.push(s as u32);
        }
    }

    fn invalidate_from(&mut self, from_page: u32) {
        if from_page == 0 {
            self.clear();
            return;
        }
        let victims: Vec<((u16, u32), u32)> = self
            .map
            .iter()
            .filter(|(&(_, pg), _)| pg >= from_page)
            .map(|(&k, &s)| (k, s))
            .collect();
        for (k, s) in victims {
            self.map.remove(&k);
            self.keys[s as usize] = None;
            self.unlink(s);
            self.free.push(s);
        }
    }
}

enum WriteReq {
    Page { layer: u16, page: u32, data: Arc<[u8]> },
    Flush(mpsc::Sender<()>),
    Shutdown,
}

/// Raw mutable pointer wrapper for disjoint parallel writes into a caller-owned staging buffer.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);
// SAFETY: each rayon task writes to a strictly disjoint 4K-aligned slot `k * disk_stride`.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    unsafe fn slot_mut(self, byte_off: usize, len: usize) -> &'static mut [u8] {
        // SAFETY: caller guarantees disjoint ranges and lifetime bounded by the rayon scope.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(byte_off), len) }
    }
}

/// Hierarchical Phase 2 NVMe cold KV store: `active_tail` + elastic L2 RAM LRU + 4K-aligned NVMe files.
pub struct RbaNvmeStore {
    n_layers: usize,
    page_bytes: usize,
    disk_stride: usize,
    files: Arc<Vec<KvFile>>,
    l2: KvRamPool,
    /// Per-layer active incomplete tail page `(page_id, page_bytes)` kept hot in RAM.
    active_tail: Vec<Option<(u32, Vec<u8>)>>,
    /// Linearizable read-after-write guard for async decode writes still queued/in-progress.
    in_flight: Arc<Mutex<HashMap<(u16, u32), Arc<[u8]>>>>,
    in_flight_count: Arc<AtomicUsize>,
    /// Latched error from the background writer thread; kept non-empty until `reset()`.
    write_error: Arc<Mutex<Option<String>>>,
    has_write_error: Arc<AtomicBool>,
    writer_tx: Option<mpsc::SyncSender<WriteReq>>,
    writer_join: Option<JoinHandle<()>>,
    write_bounce: AlignedBuf,
    stats: RbaNvmeStats,
    direct_active: bool,
}

impl RbaNvmeStore {
    pub fn new(n_layers: usize, page_bytes: usize, cfg: &RbaNvmeConfig) -> Result<Self, EngineError> {
        let want_direct = cfg.direct_io.want_direct();
        let mut files = Vec::with_capacity(n_layers);
        for fi in 0..n_layers {
            files.push(KvFile::create_temp(&cfg.dir, fi, want_direct)?);
        }
        Self::from_files(files, page_bytes, cfg)
    }

    fn from_files(files: Vec<KvFile>, page_bytes: usize, cfg: &RbaNvmeConfig) -> Result<Self, EngineError> {
        let n_layers = files.len();
        let disk_stride = page_bytes.next_multiple_of(ALIGN);
        let direct_active = files.iter().all(|f| f.direct);
        let files = Arc::new(files);
        let in_flight: Arc<Mutex<HashMap<(u16, u32), Arc<[u8]>>>> = Arc::new(Mutex::new(HashMap::new()));
        let in_flight_count = Arc::new(AtomicUsize::new(0));
        let write_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let has_write_error = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::sync_channel::<WriteReq>(64);
        let w_files = Arc::clone(&files);
        let w_in_flight = Arc::clone(&in_flight);
        let w_count = Arc::clone(&in_flight_count);
        let w_error = Arc::clone(&write_error);
        let w_has_error = Arc::clone(&has_write_error);
        let join = std::thread::Builder::new()
            .name("ocak-rba-kv-writer".into())
            .spawn(move || {
                let mut bounce = AlignedBuf::new(disk_stride);
                while let Ok(req) = rx.recv() {
                    match req {
                        WriteReq::Page { layer, page, data } => {
                            let buf = bounce.slice_mut(disk_stride);
                            buf[..page_bytes].copy_from_slice(&data[..page_bytes]);
                            if disk_stride > page_bytes {
                                buf[page_bytes..disk_stride].fill(0);
                            }
                            let off = page as u64 * disk_stride as u64;
                            match w_files[layer as usize].write_all_at(off, bounce.slice(disk_stride)) {
                                Ok(()) => {
                                    let mut map = w_in_flight.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(cur) = map.get(&(layer, page)) {
                                        if Arc::ptr_eq(cur, &data) {
                                            map.remove(&(layer, page));
                                            w_count.store(map.len(), Ordering::Release);
                                        }
                                    }
                                }
                                Err(e) => {
                                    // Keep the page in `in_flight` so reads never see stale disk bytes,
                                    // and latch the error so the next store call reports it.
                                    let mut err = w_error.lock().unwrap_or_else(|e| e.into_inner());
                                    if err.is_none() {
                                        *err = Some(format!("rba_nvme: async write L{layer} p={page}: {e}"));
                                    }
                                    w_has_error.store(true, Ordering::Release);
                                }
                            }
                        }
                        WriteReq::Flush(ack) => {
                            let _ = ack.send(());
                        }
                        WriteReq::Shutdown => break,
                    }
                }
            })
            .map_err(|e| EngineError::Backend(format!("rba_nvme: spawn writer thread: {e}")))?;

        Ok(Self {
            n_layers,
            page_bytes,
            disk_stride,
            files,
            l2: KvRamPool::new(page_bytes, cfg.ram_policy),
            active_tail: vec![None; n_layers],
            in_flight,
            in_flight_count,
            write_error,
            has_write_error,
            writer_tx: Some(tx),
            writer_join: Some(join),
            write_bounce: AlignedBuf::new(disk_stride * 16),
            stats: RbaNvmeStats::default(),
            direct_active,
        })
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn disk_stride(&self) -> usize {
        self.disk_stride
    }

    pub fn direct_active(&self) -> bool {
        self.direct_active
    }

    pub fn zero_copy_active(&self) -> bool {
        self.files.iter().all(|f| f.zero_copy_ok.load(Ordering::Relaxed))
    }

    pub fn l2_capacity_bytes(&self) -> u64 {
        self.l2.capacity_bytes()
    }

    pub fn stats(&self) -> RbaNvmeStats {
        let mut s = self.stats;
        s.l2_grows = self.l2.grows;
        s.l2_shrinks = self.l2.shrinks;
        s
    }

    pub fn adapt_memory(&mut self, force: bool) {
        self.l2.adapt(force);
    }

    fn check_write_error(&self) -> Result<(), EngineError> {
        if self.has_write_error.load(Ordering::Acquire) {
            let msg = self
                .write_error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "rba_nvme: background write failed".into());
            return Err(EngineError::Backend(msg));
        }
        Ok(())
    }

    fn drain_writer(&self) -> Result<(), EngineError> {
        if let Some(tx) = &self.writer_tx {
            let (ack_tx, ack_rx) = mpsc::channel();
            tx.send(WriteReq::Flush(ack_tx))
                .map_err(|_| EngineError::Backend("rba_nvme: writer thread exited unexpectedly".into()))?;
            ack_rx
                .recv()
                .map_err(|_| EngineError::Backend("rba_nvme: writer thread exited during flush".into()))?;
        }
        Ok(())
    }

    /// Blocks until every queued async decode write has reached the backing files, returning any
    /// latched background write error.
    pub fn flush_async(&self) -> Result<(), EngineError> {
        self.drain_writer()?;
        self.check_write_error()
    }

    fn enqueue_page_write(&mut self, layer: usize, page: u32, data: &[u8]) -> Result<(), EngineError> {
        self.check_write_error()?;
        let arc: Arc<[u8]> = Arc::from(&data[..self.page_bytes]);
        {
            let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            map.insert((layer as u16, page), Arc::clone(&arc));
            self.in_flight_count.store(map.len(), Ordering::Release);
        }
        if let Some(tx) = &self.writer_tx {
            tx.send(WriteReq::Page {
                layer: layer as u16,
                page,
                data: arc,
            })
            .map_err(|_| EngineError::Backend("rba_nvme: writer thread exited unexpectedly".into()))?;
        }
        self.stats.writes_pages += 1;
        self.stats.writes_bytes += self.disk_stride as u64;
        Ok(())
    }

    /// Ingests `n_pages` newly written contiguous pages `p_lo .. p_lo + n_pages` from `src`
    /// (packed at `src_stride` bytes per page, e.g. `page_bytes` from `kv_write_batch`) into L2 RAM
    /// and persists them in one sequential 4K-aligned NVMe write.
    pub fn ingest_prefill_chunk(
        &mut self,
        layer: usize,
        p_lo: u32,
        src: &[u8],
        n_pages: usize,
        src_stride: usize,
        last_partial: bool,
    ) -> Result<(), EngineError> {
        self.check_write_error()?;
        if n_pages == 0 {
            return Ok(());
        }
        if self.in_flight_count.load(Ordering::Acquire) > 0 {
            self.flush_async()?;
        }
        let total_disk = n_pages * self.disk_stride;
        self.write_bounce.ensure(total_disk);
        let dst = self.write_bounce.slice_mut(total_disk);
        for i in 0..n_pages {
            let src_page = &src[i * src_stride..i * src_stride + self.page_bytes];
            let d_off = i * self.disk_stride;
            dst[d_off..d_off + self.page_bytes].copy_from_slice(src_page);
            if self.disk_stride > self.page_bytes {
                dst[d_off + self.page_bytes..d_off + self.disk_stride].fill(0);
            }
            let pg = p_lo + i as u32;
            self.l2.put(layer as u16, pg, src_page);
        }
        let off = p_lo as u64 * self.disk_stride as u64;
        self.files[layer]
            .write_all_at(off, self.write_bounce.slice(total_disk))
            .map_err(|e| EngineError::Backend(format!("rba_nvme: prefill write L{layer} p={p_lo} n={n_pages}: {e}")))?;
        self.stats.writes_pages += n_pages as u64;
        self.stats.writes_bytes += total_disk as u64;

        let last_pg = p_lo + (n_pages - 1) as u32;
        if last_partial {
            let last_src = &src[(n_pages - 1) * src_stride..(n_pages - 1) * src_stride + self.page_bytes];
            self.set_active_tail(layer, last_pg, last_src);
        } else {
            self.active_tail[layer] = None;
        }
        Ok(())
    }

    /// Ingests `n_pages` (`1..=2`) pages written by decode/verify (`bt <= 4`) from `src`
    /// (packed at `src_stride` bytes/page). Keeps the trailing incomplete page in `active_tail`
    /// and queues any completed page for async NVMe persistence.
    pub fn ingest_decode_pages(
        &mut self,
        layer: usize,
        p_lo: u32,
        src: &[u8],
        n_pages: usize,
        src_stride: usize,
        last_partial: bool,
    ) -> Result<(), EngineError> {
        self.check_write_error()?;
        for i in 0..n_pages {
            let pg = p_lo + i as u32;
            let page_src = &src[i * src_stride..i * src_stride + self.page_bytes];
            self.l2.put(layer as u16, pg, page_src);
            let is_last_partial = last_partial && (i + 1 == n_pages);
            if is_last_partial {
                self.set_active_tail(layer, pg, page_src);
            } else {
                if self.active_tail[layer].as_ref().is_some_and(|(tp, _)| *tp == pg) {
                    self.active_tail[layer] = None;
                }
                self.enqueue_page_write(layer, pg, page_src)?;
            }
        }
        Ok(())
    }

    fn set_active_tail(&mut self, layer: usize, pg: u32, data: &[u8]) {
        if let Some((cur_pg, buf)) = &mut self.active_tail[layer] {
            *cur_pg = pg;
            buf.resize(self.page_bytes, 0);
            buf.copy_from_slice(&data[..self.page_bytes]);
        } else {
            self.active_tail[layer] = Some((pg, data[..self.page_bytes].to_vec()));
        }
    }

    /// Immutable page read (for `&self` callers like `save_sequence`): checks `active_tail`,
    /// `in_flight`, L2 RAM (`peek`, without touching LRU), then falls back to L3 NVMe.
    pub fn read_page_snapshot(&self, layer: usize, page: u32, dst: &mut [u8]) -> Result<(), EngineError> {
        self.check_write_error()?;
        debug_assert!(dst.len() >= self.page_bytes);
        if let Some((tp, buf)) = &self.active_tail[layer] {
            if *tp == page {
                dst[..self.page_bytes].copy_from_slice(&buf[..self.page_bytes]);
                return Ok(());
            }
        }
        if self.in_flight_count.load(Ordering::Acquire) > 0 {
            let map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(arc) = map.get(&(layer as u16, page)) {
                dst[..self.page_bytes].copy_from_slice(&arc[..self.page_bytes]);
                return Ok(());
            }
        }
        if let Some(hit) = self.l2.peek(layer as u16, page) {
            dst[..self.page_bytes].copy_from_slice(hit);
            return Ok(());
        }
        let off = page as u64 * self.disk_stride as u64;
        let page_bytes = self.page_bytes;
        let disk_stride = self.disk_stride;
        with_worker_bounce(disk_stride, |bounce| {
            self.files[layer].read_page_direct_or_bounce(off, dst, page_bytes, disk_stride, bounce)
        })
        .map_err(|e| EngineError::Backend(format!("rba_nvme: snapshot read L{layer} p={page}: {e}")))
    }

    /// Reads one logical page `(layer, page)` into `dst[..page_bytes]` (used for `kv_write` partial
    /// tail pre-fill, dense chunk 0 restore, and `save_sequence`).
    pub fn read_page_into(&mut self, layer: usize, page: u32, dst: &mut [u8]) -> Result<(), EngineError> {
        self.check_write_error()?;
        debug_assert!(dst.len() >= self.page_bytes);
        if let Some((tp, buf)) = &self.active_tail[layer] {
            if *tp == page {
                dst[..self.page_bytes].copy_from_slice(&buf[..self.page_bytes]);
                self.stats.tail_hits += 1;
                return Ok(());
            }
        }
        if self.in_flight_count.load(Ordering::Acquire) > 0 {
            let map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(arc) = map.get(&(layer as u16, page)) {
                dst[..self.page_bytes].copy_from_slice(&arc[..self.page_bytes]);
                self.stats.inflight_hits += 1;
                return Ok(());
            }
        }
        if let Some(hit) = self.l2.get(layer as u16, page) {
            dst[..self.page_bytes].copy_from_slice(hit);
            self.stats.l2_hits += 1;
            return Ok(());
        }
        let off = page as u64 * self.disk_stride as u64;
        let page_bytes = self.page_bytes;
        let disk_stride = self.disk_stride;
        let t0 = Instant::now();
        with_worker_bounce(disk_stride, |bounce| {
            self.files[layer].read_page_direct_or_bounce(off, dst, page_bytes, disk_stride, bounce)
        })
        .map_err(|e| EngineError::Backend(format!("rba_nvme: read L{layer} p={page}: {e}")))?;
        self.stats.l3_reads += 1;
        self.stats.l3_ops += 1;
        self.stats.l3_bytes += disk_stride as u64;
        self.stats.l3_time_s += t0.elapsed().as_secs_f64();
        self.l2.put(layer as u16, page, &dst[..page_bytes]);
        Ok(())
    }

    /// Fetches all `pages` for `layer` into `dst_stage` at 4K-aligned slot stride `self.disk_stride`.
    /// RAM hits (`active_tail`, `in_flight`, L2 LRU) copy in parallel; L3 NVMe misses coalesce
    /// contiguous runs (up to 8 pages) and execute in parallel across rayon workers.
    pub fn fetch_misses_to_stage(&mut self, layer: usize, pages: &[u32], dst_stage: &mut [u8]) -> Result<(), EngineError> {
        let stride = self.disk_stride;
        self.fetch_misses_inner(layer, pages, dst_stage, stride, true)
    }

    /// Fetches all `pages` for `layer` into `dst_packed` packed at exact stride `self.page_bytes`
    /// (for direct GPU `attn_sparse_rba_from` reads from `overflow_stage` during 64-tok prefill).
    pub fn fetch_misses_packed(&mut self, layer: usize, pages: &[u32], dst_packed: &mut [u8]) -> Result<(), EngineError> {
        let stride = self.page_bytes;
        self.fetch_misses_inner(layer, pages, dst_packed, stride, false)
    }

    fn fetch_misses_inner(
        &mut self,
        layer: usize,
        pages: &[u32],
        dst: &mut [u8],
        dst_stride: usize,
        allow_zero_copy: bool,
    ) -> Result<(), EngineError> {
        self.check_write_error()?;
        if pages.is_empty() {
            return Ok(());
        }
        debug_assert!(dst_stride >= self.page_bytes);
        debug_assert!(dst.len() >= pages.len() * dst_stride);
        self.l2.adapt(false);

        let mut l2_hits: Vec<(usize, u32)> = Vec::new();
        let mut l3_misses: Vec<(usize, u32)> = Vec::new();
        let check_inflight = self.in_flight_count.load(Ordering::Acquire) > 0;
        let inflight_guard = check_inflight.then(|| self.in_flight.lock().unwrap_or_else(|e| e.into_inner()));

        for (k, &pg) in pages.iter().enumerate() {
            let slot_off = k * dst_stride;
            if let Some((tp, buf)) = &self.active_tail[layer] {
                if *tp == pg {
                    dst[slot_off..slot_off + self.page_bytes].copy_from_slice(&buf[..self.page_bytes]);
                    self.stats.tail_hits += 1;
                    continue;
                }
            }
            if let Some(map) = &inflight_guard {
                if let Some(arc) = map.get(&(layer as u16, pg)) {
                    dst[slot_off..slot_off + self.page_bytes].copy_from_slice(&arc[..self.page_bytes]);
                    self.stats.inflight_hits += 1;
                    continue;
                }
            }
            if let Some(slot) = self.l2.get_slot(layer as u16, pg) {
                l2_hits.push((k, slot));
                self.stats.l2_hits += 1;
                continue;
            }
            l3_misses.push((k, pg));
        }
        drop(inflight_guard);

        let page_bytes = self.page_bytes;
        let disk_stride = self.disk_stride;
        let base = SendMutPtr(dst.as_mut_ptr());

        if !l2_hits.is_empty() {
            if l2_hits.len() < 16 {
                for &(k, slot) in &l2_hits {
                    let slot_off = k * dst_stride;
                    dst[slot_off..slot_off + page_bytes].copy_from_slice(self.l2.slot_slice(slot));
                }
            } else {
                let chunks = &self.l2.chunks;
                let spc = self.l2.slots_per_chunk;
                l2_hits.par_iter().for_each(|&(k, slot)| {
                    let s = slot as usize;
                    let src_off = (s % spc) * page_bytes;
                    let src = &chunks[s / spc].as_slice()[src_off..src_off + page_bytes];
                    // SAFETY: each `(k, _)` in `l2_hits` has a distinct `k < pages.len()`, so
                    // destination slots `[k * dst_stride .. k * dst_stride + page_bytes]` are disjoint.
                    let out = unsafe { base.slot_mut(k * dst_stride, page_bytes) };
                    out.copy_from_slice(src);
                });
            }
        }

        if !l3_misses.is_empty() {
            let t0 = Instant::now();
            let file = &self.files[layer];
            let n_ops: usize;

            if l3_misses.len() == 1 {
                n_ops = 1;
                let (k, pg) = l3_misses[0];
                let off = pg as u64 * disk_stride as u64;
                if allow_zero_copy {
                    let out = &mut dst[k * dst_stride..k * dst_stride + disk_stride];
                    with_worker_bounce(disk_stride, |bounce| {
                        file.read_page_direct_or_bounce(off, out, page_bytes, disk_stride, bounce)
                    })
                    .map_err(|e| EngineError::Backend(format!("rba_nvme: read L{layer} p={pg}: {e}")))?;
                } else {
                    let out = &mut dst[k * dst_stride..k * dst_stride + page_bytes];
                    with_worker_bounce(disk_stride, |bounce| -> io::Result<()> {
                        file.read_exact_at(off, bounce.slice_mut(disk_stride))?;
                        out.copy_from_slice(&bounce.slice(disk_stride)[..page_bytes]);
                        Ok(())
                    })
                    .map_err(|e| EngineError::Backend(format!("rba_nvme: read L{layer} p={pg}: {e}")))?;
                }
            } else {
                // Sort by logical page and coalesce contiguous runs (up to 8 pages = <= 160 KiB)
                // into single 4K-aligned Direct-I/O reads to cut random IOPS on both NTFS and Linux.
                const MAX_COALESCE: usize = 8;
                l3_misses.sort_unstable_by_key(|&(_, pg)| pg);
                let mut runs: Vec<(usize, usize)> = Vec::with_capacity(l3_misses.len());
                let mut i = 0usize;
                while i < l3_misses.len() {
                    let mut j = i + 1;
                    while j < l3_misses.len() && j - i < MAX_COALESCE && l3_misses[j].1 == l3_misses[j - 1].1 + 1 {
                        j += 1;
                    }
                    runs.push((i, j));
                    i = j;
                }
                n_ops = runs.len();
                runs.par_iter().try_for_each(|&(lo, hi)| -> Result<(), EngineError> {
                    let cnt = hi - lo;
                    let pg0 = l3_misses[lo].1;
                    let off = pg0 as u64 * disk_stride as u64;
                    if cnt == 1 {
                        let (k, pg) = l3_misses[lo];
                        if allow_zero_copy {
                            // SAFETY: each `k` across `l3_misses` is strictly distinct.
                            let out = unsafe { base.slot_mut(k * dst_stride, disk_stride) };
                            with_worker_bounce(disk_stride, |bounce| {
                                file.read_page_direct_or_bounce(off, out, page_bytes, disk_stride, bounce)
                            })
                            .map_err(|e| EngineError::Backend(format!("rba_nvme: read L{layer} p={pg}: {e}")))
                        } else {
                            // SAFETY: each `k` across `l3_misses` is strictly distinct.
                            let out = unsafe { base.slot_mut(k * dst_stride, page_bytes) };
                            with_worker_bounce(disk_stride, |bounce| -> io::Result<()> {
                                file.read_exact_at(off, bounce.slice_mut(disk_stride))?;
                                out.copy_from_slice(&bounce.slice(disk_stride)[..page_bytes]);
                                Ok(())
                            })
                            .map_err(|e| EngineError::Backend(format!("rba_nvme: read L{layer} p={pg}: {e}")))
                        }
                    } else {
                        let run_bytes = cnt * disk_stride;
                        with_worker_bounce(run_bytes, |bounce| -> io::Result<()> {
                            file.read_exact_at(off, bounce.slice_mut(run_bytes))?;
                            let raw = bounce.slice(run_bytes);
                            for m in 0..cnt {
                                let k = l3_misses[lo + m].0;
                                // SAFETY: each `k` across all runs is strictly distinct.
                                let out = unsafe { base.slot_mut(k * dst_stride, page_bytes) };
                                let src_off = m * disk_stride;
                                out.copy_from_slice(&raw[src_off..src_off + page_bytes]);
                            }
                            Ok(())
                        })
                        .map_err(|e| EngineError::Backend(format!("rba_nvme: coalesced read L{layer} p={pg0}+{cnt}: {e}")))
                    }
                })?;
            }

            self.stats.l3_reads += l3_misses.len() as u64;
            self.stats.l3_ops += n_ops as u64;
            self.stats.l3_bytes += (l3_misses.len() * disk_stride) as u64;
            self.stats.l3_time_s += t0.elapsed().as_secs_f64();

            for &(k, pg) in &l3_misses {
                let off = k * dst_stride;
                self.l2.put(layer as u16, pg, &dst[off..off + page_bytes]);
            }
        }
        Ok(())
    }

    /// Rewinds logical sequence state to `keep_pos` tokens (MTP rollback or prefix truncation).
    /// Ensures `active_tail[layer]` stays coherent if rollback crossed a 16-token page boundary.
    pub fn rollback_to(&mut self, keep_pos: usize) -> Result<(), EngineError> {
        if keep_pos == 0 {
            return self.reset();
        }
        self.check_write_error()?;
        let keep_page = (keep_pos >> 4) as u32;
        let has_partial = (keep_pos & 15) != 0;
        let page_bytes = self.page_bytes;
        let mut tmp = vec![0u8; page_bytes];
        for layer in 0..self.n_layers {
            if has_partial {
                let same_tail = self.active_tail[layer].as_ref().is_some_and(|(tp, _)| *tp == keep_page);
                if !same_tail {
                    self.read_page_into(layer, keep_page, &mut tmp)?;
                    self.set_active_tail(layer, keep_page, &tmp);
                }
            } else {
                self.active_tail[layer] = None;
            }
        }
        self.l2.invalidate_from(keep_page);
        Ok(())
    }

    /// Clears RAM caches and truncates all temporary NVMe backing files to 0 bytes.
    pub fn reset(&mut self) -> Result<(), EngineError> {
        let _ = self.drain_writer();
        {
            let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            map.clear();
            self.in_flight_count.store(0, Ordering::Release);
        }
        {
            let mut err = self.write_error.lock().unwrap_or_else(|e| e.into_inner());
            *err = None;
            self.has_write_error.store(false, Ordering::Release);
        }
        self.l2.clear();
        self.active_tail.fill(None);
        for f in self.files.iter() {
            f.truncate_zero()
                .map_err(|e| EngineError::Backend(format!("rba_nvme: truncate: {e}")))?;
        }
        Ok(())
    }
}

impl Drop for RbaNvmeStore {
    fn drop(&mut self) {
        if let Some(tx) = self.writer_tx.take() {
            let _ = tx.send(WriteReq::Shutdown);
        }
        if let Some(join) = self.writer_join.take() {
            let _ = join.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ocak-rba-nvme-test-{name}-{}", std::process::id()))
    }

    fn pattern_page(layer: usize, page: u32, page_bytes: usize, salt: u8) -> Vec<u8> {
        (0..page_bytes)
            .map(|i| ((i as u32).wrapping_mul(31) ^ (page * 17) ^ ((layer as u32) << 5) ^ (salt as u32)) as u8)
            .collect()
    }

    #[test]
    fn alignment_and_roundtrip_across_all_kv_layouts() {
        // Test all 4 Qwen4 KV page sizes: Q8 (18432), K8V4 (14336), Q4 (10240), K4V2 (8192).
        for &(page_bytes, want_stride) in &[(18432usize, 20480usize), (14336, 16384), (10240, 12288), (8192, 8192)] {
            let cfg = RbaNvmeConfig {
                ram_policy: RbaRamPolicy::fixed(0), // force every miss straight to L3 NVMe!
                direct_io: RbaDirectIo::Auto,
                dir: test_dir("layouts"),
            };
            let mut store = RbaNvmeStore::new(2, page_bytes, &cfg).unwrap();
            assert_eq!(store.disk_stride(), want_stride);

            // Prefill 6 pages sequentially on layer 1 (last page partial).
            let mut chunk = Vec::with_capacity(6 * page_bytes);
            for pg in 0..6u32 {
                chunk.extend_from_slice(&pattern_page(1, pg, page_bytes, 1));
            }
            store.ingest_prefill_chunk(1, 0, &chunk, 6, page_bytes, true).unwrap();

            // Fetch pages [0, 3, 5, 2] into 4K-aligned staging buffer (mix of active_tail=5 + L3 NVMe).
            let mut stage_ab = AlignedBuf::new(4 * want_stride);
            let pages = [0u32, 3, 5, 2];
            store.fetch_misses_to_stage(1, &pages, stage_ab.slice_mut(4 * want_stride)).unwrap();
            for (k, &pg) in pages.iter().enumerate() {
                let got = &stage_ab.slice(4 * want_stride)[k * want_stride..k * want_stride + page_bytes];
                assert_eq!(got, pattern_page(1, pg, page_bytes, 1), "page_bytes={page_bytes} pg={pg}");
            }
            assert_eq!(store.stats().tail_hits, 1);
            assert_eq!(store.stats().l3_reads, 3);
        }
        let _ = std::fs::remove_dir_all(test_dir("layouts"));
    }

    #[test]
    fn decode_async_write_inflight_coherence_and_cross_page_rollback() {
        let page_bytes = 18432usize;
        let cfg = RbaNvmeConfig {
            ram_policy: RbaRamPolicy::fixed(0), // no L2 so reads test active_tail -> in_flight -> NVMe!
            direct_io: RbaDirectIo::Auto,
            dir: test_dir("rollback"),
        };
        let mut store = RbaNvmeStore::new(2, page_bytes, &cfg).unwrap();

        // Write pages 0, 1, 2 via decode path (page 0 & 1 complete -> async NVMe, page 2 partial -> active_tail).
        let p0 = pattern_page(0, 0, page_bytes, 10);
        let p1 = pattern_page(0, 1, page_bytes, 11);
        let p2 = pattern_page(0, 2, page_bytes, 12);
        let mut p01 = Vec::with_capacity(2 * page_bytes);
        p01.extend_from_slice(&p0);
        p01.extend_from_slice(&p1);
        store.ingest_decode_pages(0, 0, &p01, 2, page_bytes, false).unwrap();
        store.ingest_decode_pages(0, 2, &p2, 1, page_bytes, true).unwrap();

        // Immediately read back BEFORE flush_async (hits in_flight or NVMe cleanly).
        let mut got = vec![0u8; page_bytes];
        store.read_page_into(0, 0, &mut got).unwrap();
        assert_eq!(got, p0);
        store.read_page_into(0, 1, &mut got).unwrap();
        assert_eq!(got, p1);
        store.read_page_into(0, 2, &mut got).unwrap();
        assert_eq!(got, p2);

        // Flush async writes, then rollback across page boundary to token 20 (page 1, partial offset 4).
        store.flush_async().unwrap();
        // Also populate layer 1 page 1 so rollback_to succeeds for all layers.
        let l1p1 = pattern_page(1, 1, page_bytes, 21);
        store.ingest_decode_pages(1, 1, &l1p1, 1, page_bytes, false).unwrap();
        store.flush_async().unwrap();

        store.rollback_to(20).unwrap();
        // Active tail for layer 0 must now hold page 1 (reloaded from NVMe).
        let mut got_tail = vec![0u8; page_bytes];
        store.read_page_into(0, 1, &mut got_tail).unwrap();
        assert_eq!(got_tail, p1);

        // Overwrite page 1 with new version (salt=99) and verify read sees v2 immediately.
        let p1_v2 = pattern_page(0, 1, page_bytes, 99);
        store.ingest_decode_pages(0, 1, &p1_v2, 1, page_bytes, false).unwrap();
        store.read_page_into(0, 1, &mut got).unwrap();
        assert_eq!(got, p1_v2);
        store.flush_async().unwrap();
        store.read_page_into(0, 1, &mut got).unwrap();
        assert_eq!(got, p1_v2);

        store.reset().unwrap();
        let _ = std::fs::remove_dir_all(test_dir("rollback"));
    }

    #[test]
    fn async_write_error_keeps_inflight_and_reports_on_next_call() {
        let dir = test_dir("write_err");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let page_bytes = 18432usize;
        let disk_stride = page_bytes.next_multiple_of(ALIGN);
        let path = dir.join("readonly-layer0.kv");

        // Pre-populate page 0 with stale bytes, then reopen read-only so background writes fail.
        let p0_old = pattern_page(0, 0, page_bytes, 1);
        let mut on_disk = vec![0u8; disk_stride];
        on_disk[..page_bytes].copy_from_slice(&p0_old);
        std::fs::write(&path, &on_disk).unwrap();

        let ro_file = KvFile::open_read_only_for_test(&path).unwrap();
        let cfg = RbaNvmeConfig {
            ram_policy: RbaRamPolicy::fixed(0), // no L2 so a removed in_flight entry would read stale disk bytes
            direct_io: RbaDirectIo::Off,
            dir: dir.clone(),
        };
        let mut store = RbaNvmeStore::from_files(vec![ro_file], page_bytes, &cfg).unwrap();

        let p0_new = pattern_page(0, 0, page_bytes, 99);
        store.ingest_decode_pages(0, 0, &p0_new, 1, page_bytes, false).unwrap();

        // Waiting for the background writer must report the write failure instead of swallowing it.
        let err = store.flush_async().expect_err("background write to read-only file must fail");
        assert!(err.to_string().contains("async write"), "unexpected error message: {err}");

        // The failed page must remain in `in_flight` so stale disk bytes are never served.
        assert_eq!(store.in_flight_count.load(Ordering::Acquire), 1);
        {
            let map = store.in_flight.lock().unwrap();
            assert_eq!(map.get(&(0, 0)).map(|a| a.as_ref()), Some(p0_new.as_slice()));
        }

        // Every subsequent read/write call must also surface the latched error (never returning p0_old).
        let mut got = vec![0u8; page_bytes];
        assert!(store.read_page_into(0, 0, &mut got).is_err());
        assert!(store.read_page_snapshot(0, 0, &mut got).is_err());
        let mut stage = AlignedBuf::new(disk_stride);
        assert!(store.fetch_misses_to_stage(0, &[0], stage.slice_mut(disk_stride)).is_err());
        assert!(store.ingest_decode_pages(0, 1, &p0_new, 1, page_bytes, false).is_err());

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l2_ram_pool_eviction_and_shrink_preserve_bit_exact_data() {
        let page_bytes = 18432usize;
        // 1 chunk of ~16 MiB (~910 pages), write 1200 pages to force L2 eviction -> NVMe fallback!
        let cfg = RbaNvmeConfig {
            ram_policy: RbaRamPolicy {
                dynamic: true,
                min_bytes: 16 << 20,
                max_bytes: 32 << 20,
                reserve_bytes: 0,
                hysteresis_bytes: 0,
            },
            direct_io: RbaDirectIo::Off,
            dir: test_dir("l2evict"),
        };
        let mut store = RbaNvmeStore::new(1, page_bytes, &cfg).unwrap();
        let n_pages = 1000u32;
        for chunk_start in (0..n_pages).step_by(50) {
            let cnt = (n_pages - chunk_start).min(50) as usize;
            let mut src = Vec::with_capacity(cnt * page_bytes);
            for pg in chunk_start..chunk_start + cnt as u32 {
                src.extend_from_slice(&pattern_page(0, pg, page_bytes, 7));
            }
            store.ingest_prefill_chunk(0, chunk_start, &src, cnt, page_bytes, false).unwrap();
        }
        // Force shrink of L2 chunk if grown.
        store.l2.pop_chunk();
        let stride = store.disk_stride();
        let check_pages: Vec<u32> = (0..n_pages).step_by(17).collect();
        let mut stage = AlignedBuf::new(check_pages.len() * stride);
        store
            .fetch_misses_to_stage(0, &check_pages, stage.slice_mut(check_pages.len() * stride))
            .unwrap();
        for (k, &pg) in check_pages.iter().enumerate() {
            let got = &stage.slice(check_pages.len() * stride)[k * stride..k * stride + page_bytes];
            assert_eq!(got, pattern_page(0, pg, page_bytes, 7), "mismatch at pg={pg}");
        }
        let _ = std::fs::remove_dir_all(test_dir("l2evict"));
    }

    #[test]
    fn fetch_misses_packed_and_l3_run_coalescing_bit_exact() {
        for &page_bytes in &[18432usize, 14336, 10240, 6144] {
            let dir = test_dir(&format!("coalesce_{page_bytes}"));
            let cfg = RbaNvmeConfig {
                ram_policy: RbaRamPolicy::fixed(0), // force 100% L3 disk reads
                direct_io: RbaDirectIo::Auto,
                dir: dir.clone(),
            };
            let mut store = RbaNvmeStore::new(1, page_bytes, &cfg).unwrap();
            let n_pages = 40u32;
            let mut src = Vec::with_capacity(n_pages as usize * page_bytes);
            for pg in 0..n_pages {
                src.extend_from_slice(&pattern_page(0, pg, page_bytes, 42));
            }
            store.ingest_prefill_chunk(0, 0, &src, n_pages as usize, page_bytes, false).unwrap();

            // Unsorted mix of contiguous runs (e.g. 10..15, 2..6, 30..39 -> split at MAX_COALESCE=8)
            // plus isolated pages (0, 20, 25).
            let req: Vec<u32> = vec![14, 10, 12, 11, 13, 0, 35, 31, 30, 32, 33, 34, 36, 37, 38, 25, 20, 4, 2, 3, 5];
            let mut packed = vec![0u8; req.len() * page_bytes];
            store.fetch_misses_packed(0, &req, &mut packed).unwrap();
            for (k, &pg) in req.iter().enumerate() {
                assert_eq!(
                    &packed[k * page_bytes..(k + 1) * page_bytes],
                    pattern_page(0, pg, page_bytes, 42),
                    "packed coalesced mismatch at page_bytes={page_bytes} k={k} pg={pg}"
                );
            }
            let st = store.stats();
            assert_eq!(st.l3_reads, req.len() as u64);
            // 21 pages coalesced into 7 runs: [0], [2..6], [10..15], [20], [25], [30..38], [38]
            assert!(
                st.l3_ops < st.l3_reads,
                "expected contiguous coalescing (ops={} < reads={})",
                st.l3_ops,
                st.l3_reads
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
