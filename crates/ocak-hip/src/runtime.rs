//! Safe RAII wrappers around the AMD HIP runtime (`HipContext`, `HipBuffer`, `HipPinnedBuffer`,
//! `HipStream`, `HipEvent`, `HipModule`, `HipFunction`, `HipGraphExec`).
use crate::ffi::{
    DeviceInfo, HipApi, HipError, MemcpyKind, HIP_ATTR_CLOCK_RATE, HIP_ATTR_L2_CACHE_SIZE, HIP_ATTR_MAX_SHARED_MEM_PER_BLOCK,
    HIP_ATTR_MEM_BUS_WIDTH, HIP_ATTR_MEM_CLOCK_RATE, HIP_ATTR_MULTIPROCESSOR_COUNT, HIP_ATTR_WARP_SIZE, HIP_EVENT_DEFAULT,
    HIP_EVENT_DISABLE_TIMING, HIP_HOST_MALLOC_MAPPED, HIP_HOST_MALLOC_NON_COHERENT, HIP_PROP_R0600_GCN_ARCH_LEN,
    HIP_PROP_R0600_GCN_ARCH_OFFSET, HIP_PROP_R0600_MIN_SIZE, HIP_STREAM_CAPTURE_MODE_RELAXED, HIP_STREAM_NON_BLOCKING,
};
use crate::rtc::Hiprtc;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, OnceLock, RwLock};

/// Runtime GPU preference override (`None` = defer to `OCAK_GPU`, `Some(None)` = explicit auto,
/// `Some(Some(s))` = explicit index or name substring).
static PREFERRED_GPU: RwLock<Option<Option<String>>> = RwLock::new(None);

/// Sets or clears the process-wide preferred HIP GPU used by subsequent [`HipContext::new_default`] calls.
pub fn set_preferred_gpu(selector: Option<String>) {
    let clean = selector
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
    if let Ok(mut g) = PREFERRED_GPU.write() {
        *g = Some(clean);
    }
}

fn preferred_gpu() -> Option<String> {
    if let Ok(g) = PREFERRED_GPU.read() {
        if let Some(over) = g.as_ref() {
            return over.clone();
        }
    }
    std::env::var("OCAK_GPU")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
}

/// Process-wide lock separating synchronous HIP memory operations (`hipMemcpy`, `hipMemset`)
/// from `hipStreamBeginCapture..hipStreamEndCapture` so concurrent threads cannot hit
/// `hipErrorStreamCaptureImplicit (906)`.
static CAPTURE_LOCK: RwLock<()> = RwLock::new(());

/// Number of launch event pairs recorded before waiting and accumulating them.
const PROFILE_EVENT_PAIRS: usize = 256;

/// Reusable timing events and pending launch names for the GPU-event per-kernel profiler.
struct ProfileEvents {
    ctx: Arc<HipContext>,
    events: Vec<HipEvent>,
    pending: Vec<(String, usize)>,
}

thread_local! {
    static IN_CAPTURE: Cell<usize> = const { Cell::new(0) };
    /// Timing events reused by the GPU-event per-kernel profiler (`OCAK_HIP_PROFILE_EVENTS=1`).
    static PROFILE_EVENTS: RefCell<Option<ProfileEvents>> = const { RefCell::new(None) };
}

fn acquire_sync_mem_guard() -> Result<std::sync::RwLockReadGuard<'static, ()>, HipError> {
    if IN_CAPTURE.with(|c| c.get() > 0) {
        return Err(HipError::InvalidArg(
            "synchronous HIP memory operation called during stream capture".into(),
        ));
    }
    Ok(CAPTURE_LOCK.read().unwrap_or_else(|e| e.into_inner()))
}

/// Extra trailing bytes allocated on every `HipBuffer` so unaligned 32-bit funnel-shift loads
/// at the end of quantized rows never read past the allocation.
const BUFFER_TAIL_PAD: usize = 16;

pub struct HipContext {
    pub(crate) api: Arc<HipApi>,
    pub info: DeviceInfo,
    rtc: OnceLock<Result<Hiprtc, (bool, String)>>,
}

impl HipContext {
    /// Initializes HIP on `device_id` (typically `0`) and queries device properties.
    pub fn new(device_id: i32) -> Result<Arc<Self>, HipError> {
        let api = HipApi::load()?;
        let mut count: c_int = 0;
        api.check(unsafe { (api.get_device_count)(&mut count) })?;
        if device_id < 0 || device_id >= count {
            return Err(HipError::InvalidArg(format!(
                "device_id {device_id} out of range (found {count} HIP devices)"
            )));
        }
        api.check(unsafe { (api.set_device)(device_id) })?;
        let info = query_device_info(&api, device_id)?;
        Ok(Arc::new(Self {
            api,
            info,
            rtc: OnceLock::new(),
        }))
    }

    /// Initializes HIP on the device selected by [`set_preferred_gpu`] / `OCAK_GPU` (0-based index or
    /// case-insensitive name substring), defaulting to device `0` when unset.
    pub fn new_default() -> Result<Arc<Self>, HipError> {
        let api = HipApi::load()?;
        Self::new(Self::selected_device(&api)?)
    }

    /// PCI address ("0000:0d:00.0") of the device [`Self::new_default`] would take.
    pub fn selected_pci() -> Option<String> {
        let api = HipApi::load().ok()?;
        let get = api.device_get_pci_bus_id?;
        let device = Self::selected_device(&api).ok()?;
        let mut buf = [0u8; 64];
        api.check(unsafe { get(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, device) })
            .ok()?;
        Some(CStr::from_bytes_until_nul(&buf).ok()?.to_str().ok()?.to_ascii_lowercase())
    }

    fn selected_device(api: &HipApi) -> Result<c_int, HipError> {
        let sel = preferred_gpu();
        let Some(sel) = sel.as_deref() else {
            return Ok(0);
        };
        let mut count: c_int = 0;
        api.check(unsafe { (api.get_device_count)(&mut count) })?;
        if let Ok(idx) = sel.parse::<i32>() {
            if idx >= 0 && idx < count {
                return Ok(idx);
            }
            if sel.len() < 3 {
                return Err(HipError::InvalidArg(format!(
                    "OCAK_GPU={sel} out of range (found {count} HIP devices)"
                )));
            }
        }
        let needle = sel.to_ascii_lowercase();
        let mut names = Vec::with_capacity(count.max(0) as usize);
        for i in 0..count {
            if let Ok(info) = query_device_info(api, i) {
                if info.name.to_ascii_lowercase().contains(&needle) {
                    return Ok(i);
                }
                names.push(format!("[{i}] {}", info.name));
            }
        }
        Err(HipError::InvalidArg(format!(
            "OCAK_GPU={sel:?} matched no HIP device (available: {})",
            names.join(", ")
        )))
    }

    pub fn library_name(&self) -> &str {
        &self.api.library_name
    }

    /// Queries current `(free_bytes, total_bytes)` of VRAM.
    pub fn mem_info(&self) -> Result<(usize, usize), HipError> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.api.check(unsafe { (self.api.mem_get_info)(&mut free, &mut total) })?;
        Ok((free, total))
    }

    /// Synchronizes all work on the current device.
    pub fn synchronize(&self) -> Result<(), HipError> {
        self.api.check(unsafe { (self.api.device_sync)() })
    }

    /// Resets the current HIP device (releases KFD compute queues and all allocations).
    ///
    /// # Safety
    /// No live `HipBuffer`, `HipStream`, `HipEvent`, `HipModule`, or `HipGraphExec` may be used
    /// after calling `reset_device()`.
    pub unsafe fn reset_device(&self) -> Result<(), HipError> {
        self.api.check(unsafe { (self.api.device_reset)() })
    }

    /// Creates a non-blocking HIP stream.
    pub fn create_stream(self: &Arc<Self>) -> Result<HipStream, HipError> {
        let mut raw: *mut c_void = ptr::null_mut();
        self.api
            .check(unsafe { (self.api.stream_create_with_flags)(&mut raw, HIP_STREAM_NON_BLOCKING) })?;
        Ok(HipStream {
            ctx: Arc::clone(self),
            raw,
        })
    }

    /// Creates a HIP event. Set `timing = true` if you will call `elapsed_ms`.
    pub fn create_event(self: &Arc<Self>, timing: bool) -> Result<HipEvent, HipError> {
        let flags = if timing { HIP_EVENT_DEFAULT } else { HIP_EVENT_DISABLE_TIMING };
        let mut raw: *mut c_void = ptr::null_mut();
        self.api.check(unsafe { (self.api.event_create_with_flags)(&mut raw, flags) })?;
        Ok(HipEvent {
            ctx: Arc::clone(self),
            raw,
        })
    }

    /// Allocates `size` bytes of device VRAM (with small tail padding for safe funnel-shift reads).
    pub fn alloc_buffer(self: &Arc<Self>, size: usize) -> Result<HipBuffer, HipError> {
        let alloc_bytes = size.max(1).saturating_add(BUFFER_TAIL_PAD);
        let mut ptr: *mut c_void = ptr::null_mut();
        self.api.check(unsafe { (self.api.malloc)(&mut ptr, alloc_bytes) })?;
        let alloc = Arc::new(HipAlloc {
            ctx: Arc::clone(self),
            raw: ptr,
            is_host: false,
        });
        Ok(HipBuffer { alloc, ptr, size })
    }

    /// Allocates `size` bytes of page-locked, device-mapped host memory (GTT) exposed as a `HipBuffer`.
    pub fn alloc_host_mapped_buffer(self: &Arc<Self>, size: usize) -> Result<HipBuffer, HipError> {
        let alloc_bytes = size.max(1).saturating_add(BUFFER_TAIL_PAD);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        // Request non-coherent (GPU L2 cached) GTT mapping for read-only weight tensors;
        // fall back to plain mapped if unsupported.
        let rc = unsafe { (self.api.host_malloc)(&mut host_ptr, alloc_bytes, HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_NON_COHERENT) };
        if rc != 0 {
            self.api
                .check(unsafe { (self.api.host_malloc)(&mut host_ptr, alloc_bytes, HIP_HOST_MALLOC_MAPPED) })?;
        }
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        if let Err(e) = self.api.check(unsafe { (self.api.host_get_device_ptr)(&mut dev_ptr, host_ptr, 0) }) {
            let _ = unsafe { (self.api.host_free)(host_ptr) };
            return Err(e);
        }
        let alloc = Arc::new(HipAlloc {
            ctx: Arc::clone(self),
            raw: host_ptr,
            is_host: true,
        });
        Ok(HipBuffer { alloc, ptr: dev_ptr, size })
    }

    /// Allocates a host-mapped GTT `HipBuffer` and copies `data` directly into host RAM
    /// (multi-threaded for large tensors to parallelize first-touch page faults + memcpy).
    pub fn host_mapped_buffer_from_slice<T: bytemuck::Pod>(self: &Arc<Self>, data: &[T]) -> Result<HipBuffer, HipError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buf = self.alloc_host_mapped_buffer(bytes.len())?;
        if !bytes.is_empty() {
            let dst_addr = buf.alloc.raw as usize;
            let n = bytes.len();
            let n_threads = if n >= (4 << 20) {
                std::thread::available_parallelism().map(|p| p.get().min(8)).unwrap_or(4)
            } else {
                1
            };
            if n_threads <= 1 {
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), dst_addr as *mut u8, n);
                }
            } else {
                let chunk = n.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (t, src_chunk) in bytes.chunks(chunk).enumerate() {
                        let off = t * chunk;
                        let len = src_chunk.len();
                        s.spawn(move || unsafe {
                            ptr::copy_nonoverlapping(src_chunk.as_ptr(), (dst_addr + off) as *mut u8, len);
                        });
                    }
                });
            }
        }
        Ok(buf)
    }

    /// Allocates a device buffer and synchronously uploads `data`.
    pub fn buffer_from_slice<T: bytemuck::Pod>(self: &Arc<Self>, data: &[T]) -> Result<HipBuffer, HipError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.upload(bytes)?;
        }
        Ok(buf)
    }

    /// Allocates `size` bytes of page-locked, device-mapped host memory (pinned GTT).
    pub fn alloc_pinned(self: &Arc<Self>, size: usize) -> Result<HipPinnedBuffer, HipError> {
        let alloc_bytes = size.max(1);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        self.api
            .check(unsafe { (self.api.host_malloc)(&mut host_ptr, alloc_bytes, HIP_HOST_MALLOC_MAPPED) })?;
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        if let Err(e) = self.api.check(unsafe { (self.api.host_get_device_ptr)(&mut dev_ptr, host_ptr, 0) }) {
            let _ = unsafe { (self.api.host_free)(host_ptr) };
            return Err(e);
        }
        Ok(HipPinnedBuffer {
            ctx: Arc::clone(self),
            host_ptr,
            dev_ptr,
            size,
        })
    }

    /// Loads an HSACO binary into a `HipModule` (unloaded automatically on drop).
    pub fn load_module(self: &Arc<Self>, hsaco: &[u8]) -> Result<HipModule, HipError> {
        if hsaco.is_empty() {
            return Err(HipError::InvalidArg("empty HSACO binary".into()));
        }
        let mut module: *mut c_void = ptr::null_mut();
        self.api
            .check(unsafe { (self.api.module_load_data)(&mut module, hsaco.as_ptr() as *const c_void) })?;
        Ok(HipModule {
            ctx: Arc::clone(self),
            raw: module,
        })
    }

    /// Compiles HIP C++ source with `libhiprtc` (cached on disk by arch + options + source hash)
    /// and loads the resulting HSACO into a `HipModule`.
    pub fn compile_module(self: &Arc<Self>, source: &str, unit_name: &str, extra_opts: &[&str]) -> Result<HipModule, HipError> {
        let rtc = self.rtc()?;
        crate::audit::record_module(unit_name, &self.info.gfx_arch, extra_opts);
        let patched;
        let source = if crate::prelude::needs_portable_prelude(&self.info.gfx_arch) {
            patched = crate::prelude::portable_for_rdna3(source);
            patched.as_str()
        } else {
            source
        };
        let hsaco = rtc.compile_cached(source, unit_name, &self.info.gfx_arch, extra_opts)?;
        match self.load_module(&hsaco) {
            Ok(m) => Ok(m),
            // A cached binary the runtime rejects (built by another ROCm, damaged): compile once more and retry.
            Err(first) => {
                let fresh = rtc.compile_fresh(source, unit_name, &self.info.gfx_arch, extra_opts)?;
                self.load_module(&fresh).map_err(|_| first)
            }
        }
    }

    fn rtc(&self) -> Result<&Hiprtc, HipError> {
        let res = self.rtc.get_or_init(|| {
            Hiprtc::load().map_err(|e| match e {
                HipError::RtcUnavailable => (true, String::new()),
                other => (false, other.to_string()),
            })
        });
        match res {
            Ok(r) => Ok(r),
            Err((true, _)) => Err(HipError::RtcUnavailable),
            Err((false, msg)) => Err(HipError::Symbol(msg.clone())),
        }
    }
}

fn query_device_info(api: &HipApi, device_id: i32) -> Result<DeviceInfo, HipError> {
    let mut name_buf = [0u8; 256];
    api.check(unsafe { (api.device_get_name)(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_int, device_id) })?;
    name_buf[name_buf.len() - 1] = 0;
    let name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
        .to_string_lossy()
        .into_owned();

    let attr = |a: c_int| -> Result<i32, HipError> {
        let mut v: c_int = 0;
        api.check(unsafe { (api.device_get_attr)(&mut v, a, device_id) })?;
        Ok(v)
    };

    let mut gcn_arch_name = String::new();
    if let Some(get_props) = api.get_device_props_r0600 {
        let mut raw = vec![0u8; HIP_PROP_R0600_MIN_SIZE];
        api.check(unsafe { get_props(raw.as_mut_ptr() as *mut c_void, device_id) })?;
        let slice = &raw[HIP_PROP_R0600_GCN_ARCH_OFFSET..HIP_PROP_R0600_GCN_ARCH_OFFSET + HIP_PROP_R0600_GCN_ARCH_LEN];
        let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        gcn_arch_name = String::from_utf8_lossy(&slice[..nul]).into_owned();
    }
    let gfx_arch = gcn_arch_name.split(':').next().unwrap_or("").to_string();

    let mut free_vram_bytes: usize = 0;
    let mut total_vram_bytes: usize = 0;
    api.check(unsafe { (api.mem_get_info)(&mut free_vram_bytes, &mut total_vram_bytes) })?;

    Ok(DeviceInfo {
        device_id,
        name,
        gcn_arch_name,
        gfx_arch,
        warp_size: attr(HIP_ATTR_WARP_SIZE)?,
        cu_count: attr(HIP_ATTR_MULTIPROCESSOR_COUNT)?,
        max_shared_mem_per_block: attr(HIP_ATTR_MAX_SHARED_MEM_PER_BLOCK)?,
        clock_khz: attr(HIP_ATTR_CLOCK_RATE)?,
        mem_clock_khz: attr(HIP_ATTR_MEM_CLOCK_RATE)?,
        mem_bus_width_bits: attr(HIP_ATTR_MEM_BUS_WIDTH)?,
        l2_cache_bytes: attr(HIP_ATTR_L2_CACHE_SIZE)?,
        total_vram_bytes,
        free_vram_bytes,
    })
}

struct HipAlloc {
    ctx: Arc<HipContext>,
    raw: *mut c_void,
    is_host: bool,
}

unsafe impl Send for HipAlloc {}
unsafe impl Sync for HipAlloc {}

impl Drop for HipAlloc {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if self.is_host {
                let _ = unsafe { (self.ctx.api.host_free)(self.raw) };
            } else {
                let _ = unsafe { (self.ctx.api.free)(self.raw) };
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Device-resident VRAM buffer (`hipMalloc` / `hipFree`), cheaply cloneable & sub-sliceable.
#[derive(Clone)]
pub struct HipBuffer {
    alloc: Arc<HipAlloc>,
    ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for HipBuffer {}
unsafe impl Sync for HipBuffer {}

impl HipBuffer {
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn as_device_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Returns a bounds-checked sub-buffer view sharing the underlying `hipMalloc` allocation.
    pub fn sub_buffer(&self, byte_offset: usize, size: usize) -> Result<HipBuffer, HipError> {
        let end = byte_offset
            .checked_add(size)
            .ok_or_else(|| HipError::InvalidArg("sub_buffer range overflow".into()))?;
        if end > self.size {
            return Err(HipError::InvalidArg(format!(
                "sub_buffer {byte_offset}..{end} exceeds buffer size {}",
                self.size
            )));
        }
        let ptr = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        Ok(HipBuffer {
            alloc: Arc::clone(&self.alloc),
            ptr,
            size,
        })
    }

    /// Byte-offset device pointer (bounds-checked against `self.size`).
    pub fn device_ptr_at(&self, byte_offset: usize) -> Result<*mut c_void, HipError> {
        if byte_offset > self.size {
            return Err(HipError::InvalidArg(format!("offset {byte_offset} > buffer size {}", self.size)));
        }
        Ok(unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void })
    }

    pub fn upload(&self, src: &[u8]) -> Result<(), HipError> {
        self.upload_at(0, src)
    }

    pub fn upload_at(&self, byte_offset: usize, src: &[u8]) -> Result<(), HipError> {
        let end = byte_offset
            .checked_add(src.len())
            .ok_or_else(|| HipError::InvalidArg("upload range overflow".into()))?;
        if end > self.size {
            return Err(HipError::InvalidArg(format!(
                "upload {byte_offset}..{end} exceeds buffer size {}",
                self.size
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let _guard = acquire_sync_mem_guard()?;
        let dst = self.device_ptr_at(byte_offset)?;
        crate::audit::record_memcpy("h2d", src.len());
        self.alloc
            .ctx
            .api
            .check(unsafe { (self.alloc.ctx.api.memcpy)(dst, src.as_ptr() as *const c_void, src.len(), MemcpyKind::H2D.raw()) })
    }

    pub fn download(&self, dst: &mut [u8]) -> Result<(), HipError> {
        self.download_at(0, dst)
    }

    pub fn download_at(&self, byte_offset: usize, dst: &mut [u8]) -> Result<(), HipError> {
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| HipError::InvalidArg("download range overflow".into()))?;
        if end > self.size {
            return Err(HipError::InvalidArg(format!(
                "download {byte_offset}..{end} exceeds buffer size {}",
                self.size
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let _guard = acquire_sync_mem_guard()?;
        let src = self.device_ptr_at(byte_offset)?;
        crate::audit::record_memcpy("d2h", dst.len());
        self.alloc.ctx.api.check(unsafe {
            (self.alloc.ctx.api.memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                src as *const c_void,
                dst.len(),
                MemcpyKind::D2H.raw(),
            )
        })
    }

    /// Asynchronously uploads from a pinned host buffer on `stream`.
    ///
    /// # Safety
    /// `src` (and `self`) must remain alive and `src`'s contents must not be mutated until
    /// `stream` has synchronized past this transfer.
    pub unsafe fn upload_pinned_async(
        &self,
        byte_offset: usize,
        src: &HipPinnedBuffer,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| HipError::InvalidArg("upload range overflow".into()))?;
        if end > self.size || bytes > src.size() {
            return Err(HipError::InvalidArg("pinned upload out of bounds".into()));
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst = self.device_ptr_at(byte_offset)?;
        crate::audit::record_memcpy("h2d", bytes);
        self.alloc.ctx.api.check(unsafe {
            (self.alloc.ctx.api.memcpy_async)(dst, src.host_ptr as *const c_void, bytes, MemcpyKind::H2D.raw(), stream.raw)
        })
    }

    /// Asynchronously downloads into a pinned host buffer on `stream`.
    ///
    /// # Safety
    /// `dst` (and `self`) must remain alive and `dst`'s contents must not be read or mutated
    /// until `stream` has synchronized past this transfer.
    pub unsafe fn download_pinned_async(
        &self,
        byte_offset: usize,
        dst: &mut HipPinnedBuffer,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| HipError::InvalidArg("download range overflow".into()))?;
        if end > self.size || bytes > dst.size() {
            return Err(HipError::InvalidArg("pinned download out of bounds".into()));
        }
        if bytes == 0 {
            return Ok(());
        }
        let src = self.device_ptr_at(byte_offset)?;
        crate::audit::record_memcpy("d2h", bytes);
        self.alloc.ctx.api.check(unsafe {
            (self.alloc.ctx.api.memcpy_async)(dst.host_ptr, src as *const c_void, bytes, MemcpyKind::D2H.raw(), stream.raw)
        })
    }

    /// Synchronously zeros the entire buffer by uploading zeros. `hipMemset` may return before device memory is written, and
    /// other streams do not wait for it: kernels launched right after a state reset could still read the old state, or lose
    /// their results. Waiting for the whole device instead can hang in ROCm while other threads use their streams.
    pub fn zero(&self) -> Result<(), HipError> {
        static ZEROS: [u8; 1 << 20] = [0; 1 << 20];
        for off in (0..self.size).step_by(ZEROS.len()) {
            self.upload_at(off, &ZEROS[..ZEROS.len().min(self.size - off)])?;
        }
        Ok(())
    }

    /// Asynchronously zeros the entire buffer on `stream`.
    pub fn zero_async(&self, stream: &HipStream) -> Result<(), HipError> {
        if self.size == 0 {
            return Ok(());
        }
        self.alloc
            .ctx
            .api
            .check(unsafe { (self.alloc.ctx.api.memset_async)(self.ptr, 0, self.size, stream.raw) })
    }

    /// Asynchronously copies `bytes` from `src[src_offset..]` to `self[dst_offset..]` on `stream`.
    pub fn copy_from_at_async(
        &self,
        dst_offset: usize,
        src: &HipBuffer,
        src_offset: usize,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        let d_end = dst_offset
            .checked_add(bytes)
            .ok_or_else(|| HipError::InvalidArg("copy dst overflow".into()))?;
        let s_end = src_offset
            .checked_add(bytes)
            .ok_or_else(|| HipError::InvalidArg("copy src overflow".into()))?;
        if d_end > self.size || s_end > src.size {
            return Err(HipError::InvalidArg("D2D copy out of bounds".into()));
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst_p = self.device_ptr_at(dst_offset)?;
        let src_p = src.device_ptr_at(src_offset)?;
        crate::audit::record_memcpy("d2d", bytes);
        self.alloc
            .ctx
            .api
            .check(unsafe { (self.alloc.ctx.api.memcpy_async)(dst_p, src_p as *const c_void, bytes, MemcpyKind::D2D.raw(), stream.raw) })
    }
}

/// Page-locked, device-mapped host buffer (`hipHostMalloc` with `hipHostMallocMapped`).
pub struct HipPinnedBuffer {
    ctx: Arc<HipContext>,
    host_ptr: *mut c_void,
    dev_ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for HipPinnedBuffer {}

impl HipPinnedBuffer {
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn as_device_ptr(&self) -> *mut c_void {
        self.dev_ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host_ptr as *const u8, self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr as *mut u8, self.size) }
    }
}

impl Drop for HipPinnedBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            let _ = unsafe { (self.ctx.api.host_free)(self.host_ptr) };
            self.host_ptr = ptr::null_mut();
            self.dev_ptr = ptr::null_mut();
        }
    }
}

/// Non-blocking HIP execution stream.
pub struct HipStream {
    ctx: Arc<HipContext>,
    pub(crate) raw: *mut c_void,
}

unsafe impl Send for HipStream {}

impl HipStream {
    pub fn synchronize(&self) -> Result<(), HipError> {
        flush_profile_events();
        if !crate::audit::enabled() {
            return self.ctx.api.check(unsafe { (self.ctx.api.stream_sync)(self.raw) });
        }
        let t0 = std::time::Instant::now();
        let r = self.ctx.api.check(unsafe { (self.ctx.api.stream_sync)(self.raw) });
        crate::audit::record_sync(t0.elapsed().as_nanos() as u64);
        r
    }

    pub fn wait_event(&self, event: &HipEvent) -> Result<(), HipError> {
        self.ctx
            .api
            .check(unsafe { (self.ctx.api.stream_wait_event)(self.raw, event.raw, 0) })
    }

    /// Captures all launches recorded inside `f` into a reusable `HipGraphExec`.
    pub fn capture_graph<F>(&self, f: F) -> Result<HipGraphExec, HipError>
    where
        F: FnOnce(&HipStream) -> Result<(), HipError>,
    {
        self.capture_graph_labeled("hipGraph", f)
    }

    /// Like [`capture_graph`](Self::capture_graph), but the replay is reported under `label` in the
    /// `OCAK_HIP_PROFILE=1` report (e.g. `hipGraph:draft` vs `hipGraph:verify_batch`).
    pub fn capture_graph_labeled<F>(&self, label: &str, f: F) -> Result<HipGraphExec, HipError>
    where
        F: FnOnce(&HipStream) -> Result<(), HipError>,
    {
        let (Some(begin), Some(end), Some(inst), Some(gdestroy), Some(_launch), Some(_exec_destroy)) = (
            self.ctx.api.stream_begin_capture,
            self.ctx.api.stream_end_capture,
            self.ctx.api.graph_instantiate,
            self.ctx.api.graph_destroy,
            self.ctx.api.graph_launch,
            self.ctx.api.graph_exec_destroy,
        ) else {
            return Err(HipError::Symbol("HIP graph APIs unavailable".into()));
        };

        let _cap_lock = CAPTURE_LOCK.write().unwrap_or_else(|e| e.into_inner());
        struct InCaptureGuard;
        impl Drop for InCaptureGuard {
            fn drop(&mut self) {
                IN_CAPTURE.with(|c| c.set(c.get().saturating_sub(1)));
            }
        }
        IN_CAPTURE.with(|c| c.set(c.get() + 1));
        let _in_cap = InCaptureGuard;

        self.ctx.api.check(unsafe { begin(self.raw, HIP_STREAM_CAPTURE_MODE_RELAXED) })?;
        struct CaptureGuard<'a> {
            stream: &'a HipStream,
            end: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
            gdestroy: unsafe extern "C" fn(*mut c_void) -> c_int,
            armed: bool,
        }
        impl Drop for CaptureGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut graph: *mut c_void = ptr::null_mut();
                    let _ = unsafe { (self.end)(self.stream.raw, &mut graph) };
                    if !graph.is_null() {
                        let _ = unsafe { (self.gdestroy)(graph) };
                    }
                }
            }
        }
        struct GraphGuard {
            graph: *mut c_void,
            gdestroy: unsafe extern "C" fn(*mut c_void) -> c_int,
        }
        impl Drop for GraphGuard {
            fn drop(&mut self) {
                if !self.graph.is_null() {
                    let _ = unsafe { (self.gdestroy)(self.graph) };
                    self.graph = ptr::null_mut();
                }
            }
        }
        let mut guard = CaptureGuard {
            stream: self,
            end,
            gdestroy,
            armed: true,
        };
        let body_res = f(self);
        guard.armed = false;
        let mut raw_graph: *mut c_void = ptr::null_mut();
        let end_rc = unsafe { end(self.raw, &mut raw_graph) };
        let graph_guard = GraphGuard {
            graph: raw_graph,
            gdestroy,
        };
        body_res?;
        self.ctx.api.check(end_rc)?;
        if graph_guard.graph.is_null() {
            return Err(HipError::Api {
                code: -1,
                msg: "hipStreamEndCapture returned null graph".into(),
            });
        }
        let mut exec: *mut c_void = ptr::null_mut();
        let inst_rc = unsafe { inst(&mut exec, graph_guard.graph, ptr::null_mut(), ptr::null_mut(), 0) };
        drop(graph_guard);
        self.ctx.api.check(inst_rc)?;
        crate::audit::record_graph_capture();
        Ok(HipGraphExec {
            ctx: Arc::clone(&self.ctx),
            raw: exec,
            label: label.to_string(),
        })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { (self.ctx.api.stream_destroy)(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// HIP event for GPU-side timing and cross-stream synchronization.
pub struct HipEvent {
    ctx: Arc<HipContext>,
    pub(crate) raw: *mut c_void,
}

unsafe impl Send for HipEvent {}

impl HipEvent {
    pub fn record(&self, stream: &HipStream) -> Result<(), HipError> {
        self.ctx.api.check(unsafe { (self.ctx.api.event_record)(self.raw, stream.raw) })
    }

    pub fn synchronize(&self) -> Result<(), HipError> {
        self.ctx.api.check(unsafe { (self.ctx.api.event_sync)(self.raw) })
    }

    /// Elapsed milliseconds between `start` and `self` (both must be created with `timing = true`
    /// and `self` must have completed).
    pub fn elapsed_ms(&self, start: &HipEvent) -> Result<f32, HipError> {
        let mut ms: f32 = 0.0;
        self.ctx
            .api
            .check(unsafe { (self.ctx.api.event_elapsed_time)(&mut ms, start.raw, self.raw) })?;
        Ok(ms)
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { (self.ctx.api.event_destroy)(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Executable HIP graph captured from a stream.
pub struct HipGraphExec {
    ctx: Arc<HipContext>,
    raw: *mut c_void,
    label: String,
}

unsafe impl Send for HipGraphExec {}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<(), HipError> {
        let launch = self
            .ctx
            .api
            .graph_launch
            .ok_or_else(|| HipError::Symbol("hipGraphLaunch unavailable".into()))?;
        let prof = hip_profile_on() && !IN_CAPTURE.with(|c| c.get() > 0);
        // GPU-event mode times graph replays between events without a host sync per replay, so the
        // queue stays full and host gaps do not inflate the measured graph time.
        let prof_events = prof && hip_profile_events_on() && ensure_profile_events(&self.ctx);
        if prof && !prof_events {
            let _ = stream.synchronize();
        }
        let t0 = (prof && !prof_events).then(std::time::Instant::now);
        if prof_events {
            if PROFILE_EVENTS.with(|cell| cell.borrow().as_ref().is_some_and(|pe| pe.pending.len() >= PROFILE_EVENT_PAIRS)) {
                flush_profile_events();
            }
            PROFILE_EVENTS.with(|cell| {
                if let Some(pe) = cell.borrow().as_ref() {
                    let p = pe.pending.len();
                    let _ = pe.events[2 * p].record(stream);
                }
            });
        }
        crate::audit::record_graph_launch();
        let rc = self.ctx.api.check(unsafe { launch(self.raw, stream.raw) });
        if prof_events {
            PROFILE_EVENTS.with(|cell| {
                let mut slot = cell.borrow_mut();
                if let Some(pe) = slot.as_mut() {
                    let p = pe.pending.len();
                    let _ = pe.events[2 * p + 1].record(stream);
                    pe.pending.push((self.label.clone(), p));
                }
            });
        } else if prof {
            let _ = stream.synchronize();
            if let Some(t0) = t0 {
                hip_profile_add(&self.label, t0.elapsed().as_secs_f64());
            }
        }
        rc
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(destroy) = self.ctx.api.graph_exec_destroy {
                let _ = unsafe { destroy(self.raw) };
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Loaded HSACO module (`hipModuleUnload` on drop).
pub struct HipModule {
    ctx: Arc<HipContext>,
    raw: *mut c_void,
}

unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

impl HipModule {
    /// Resolves a kernel entry point by `extern "C"` name.
    pub fn function(self: &Arc<Self>, name: &str) -> Result<HipFunction, HipError> {
        let cname = CString::new(name).map_err(|e| HipError::Symbol(e.to_string()))?;
        let mut func: *mut c_void = ptr::null_mut();
        self.ctx
            .api
            .check(unsafe { (self.ctx.api.module_get_function)(&mut func, self.raw, cname.as_ptr()) })?;
        Ok(HipFunction {
            name: name.to_string(),
            _module: Arc::clone(self),
            ctx: Arc::clone(&self.ctx),
            raw: func,
        })
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { (self.ctx.api.module_unload)(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Resolved kernel handle that keeps its parent `HipModule` alive.
pub struct HipFunction {
    name: String,
    _module: Arc<HipModule>,
    ctx: Arc<HipContext>,
    raw: *mut c_void,
}

unsafe impl Send for HipFunction {}
unsafe impl Sync for HipFunction {}

impl HipFunction {
    /// Launches the kernel on `stream`.
    ///
    /// # Safety
    /// `params` must point to valid argument storage matching the kernel's parameter list, and
    /// any device pointers passed must remain alive until `stream` completes.
    pub unsafe fn launch(
        &self,
        stream: &HipStream,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(()); // an empty grid is a no-op (the driver would reject it)
        }
        crate::audit::record_launch(&self.name, grid, block, shared_bytes);
        // A captured launch cannot synchronize; graph-level timing is recorded at HipGraphExec::launch.
        let prof = hip_profile_on() && !IN_CAPTURE.with(|c| c.get() > 0);
        // GPU-event mode (`OCAK_HIP_PROFILE_EVENTS=1`): time only the kernel span with timing
        // events, batched so the GPU stays busy instead of idling between host submissions.
        let prof_events = prof && hip_profile_events_on() && ensure_profile_events(&self.ctx);
        if prof && !prof_events {
            let _ = stream.synchronize();
        }
        let t0 = (prof && !prof_events).then(std::time::Instant::now);
        if prof_events {
            if PROFILE_EVENTS.with(|cell| cell.borrow().as_ref().is_some_and(|pe| pe.pending.len() >= PROFILE_EVENT_PAIRS)) {
                flush_profile_events();
            }
            PROFILE_EVENTS.with(|cell| {
                if let Some(pe) = cell.borrow().as_ref() {
                    let p = pe.pending.len();
                    let _ = pe.events[2 * p].record(stream);
                }
            });
        }
        let rc = unsafe {
            (self.ctx.api.module_launch_kernel)(
                self.raw,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                shared_bytes as c_uint,
                stream.raw,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if prof_events {
            PROFILE_EVENTS.with(|cell| {
                let mut slot = cell.borrow_mut();
                if let Some(pe) = slot.as_mut() {
                    let p = pe.pending.len();
                    let _ = pe.events[2 * p + 1].record(stream);
                    pe.pending.push((self.name.clone(), p));
                }
            });
        } else if prof {
            let _ = stream.synchronize();
            if let Some(t0) = t0 {
                hip_profile_add(&self.name, t0.elapsed().as_secs_f64());
            }
        }
        self.ctx.api.check(rc)
    }
}

fn hip_profile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("OCAK_HIP_PROFILE").is_ok();
        if on {
            unsafe extern "C" {
                fn atexit(cb: extern "C" fn()) -> i32;
            }
            extern "C" fn report() {
                let m = hip_profile_map().lock().unwrap_or_else(|e| e.into_inner());
                let mut v: Vec<_> = m.iter().collect();
                v.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
                let total: f64 = v.iter().map(|x| x.1 .1).sum();
                eprintln!("[hip-profile] total {:.1} ms", total * 1e3);
                if hip_profile_events_on() && std::env::var_os("OCAK_HIP_PROFILE_KERNELS").is_some() {
                    eprintln!("[hip-profile] per-kernel times from GPU events (OCAK_HIP_PROFILE_EVENTS=1)");
                }
                let top = std::env::var("OCAK_HIP_PROFILE_TOP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(14);
                for (n, (c, t)) in v.iter().take(top) {
                    eprintln!(
                        "[hip-profile] {:>9.1} ms {:>7} calls {:>8.1} us/call  {}",
                        t * 1e3,
                        c,
                        t * 1e6 / *c as f64,
                        n
                    );
                }
            }
            unsafe { atexit(report) };
        }
        on
    })
}

/// Whether per-kernel GPU-event timing is requested (`OCAK_HIP_PROFILE_EVENTS=1` with `OCAK_HIP_PROFILE=1`).
fn hip_profile_events_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OCAK_HIP_PROFILE_EVENTS").is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false")))
}

/// Ensures this thread has a pool of timing events created on `ctx` for the GPU-event profiler.
fn ensure_profile_events(ctx: &Arc<HipContext>) -> bool {
    PROFILE_EVENTS.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(pe) = slot.as_ref() {
            if Arc::ptr_eq(&pe.ctx, ctx) {
                return true;
            }
        }
        let mut events = Vec::with_capacity(2 * PROFILE_EVENT_PAIRS);
        for _ in 0..2 * PROFILE_EVENT_PAIRS {
            match ctx.create_event(true) {
                Ok(e) => events.push(e),
                Err(_) => return false,
            }
        }
        *slot = Some(ProfileEvents {
            ctx: Arc::clone(ctx),
            events,
            pending: Vec::with_capacity(PROFILE_EVENT_PAIRS),
        });
        true
    })
}

/// Waits for all recorded launch event pairs and adds their GPU durations to the profile.
fn flush_profile_events() {
    PROFILE_EVENTS.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(pe) = slot.as_mut() else { return };
        for (name, p) in pe.pending.drain(..) {
            let start = &pe.events[2 * p];
            let end = &pe.events[2 * p + 1];
            let _ = end.synchronize();
            if let Ok(ms) = end.elapsed_ms(start) {
                hip_profile_add(&name, ms as f64 / 1000.0);
            }
        }
    });
}

fn hip_profile_map() -> &'static std::sync::Mutex<std::collections::HashMap<String, (u64, f64)>> {
    static M: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, (u64, f64)>>> = std::sync::OnceLock::new();
    M.get_or_init(Default::default)
}

fn hip_profile_add(name: &str, secs: f64) {
    let mut m = hip_profile_map().lock().unwrap_or_else(|e| e.into_inner());
    let e = m.entry(name.to_string()).or_insert((0, 0.0));
    e.0 += 1;
    e.1 += secs;
}
