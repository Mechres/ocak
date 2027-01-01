//! Dynamic `dlopen` wrapper for `libhiprtc.so` with an on-disk HSACO cache.
//! Compiles HIP C++ kernels at runtime with zero ROCm SDK build-time dependency.
use crate::ffi::HipError;
use libloading::{Library, Symbol};
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

const CACHE_MAGIC: &[u8; 8] = b"OCAKHS02";
const CACHE_HEADER_LEN: usize = 8 + 8 + 32; // magic + payload_len (u64 LE) + sha256
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns `["-ffast-math"]` when `OCAK_HIP_FAST_MATH=1|true` is set, else `[]`.
/// Applied only to matmul kernel modules (`HipKernels`, `HipIqKernels`); attention,
/// norms, RoPE, argmax, and MoE routing always stay strict `-O3`.
pub(crate) fn matmul_fast_math_opts() -> &'static [&'static str] {
    if fast_math_enabled() {
        &["-ffast-math"]
    } else {
        &[]
    }
}

/// Whether `OCAK_HIP_FAST_MATH=1|true` compiles the matmul modules with `-ffast-math`. That
/// module also holds the verify path's activation quantizer, so decode (strict, fused) and
/// verify can round differently: callers must not attach lossless MTP when this is on.
pub fn fast_math_enabled() -> bool {
    std::env::var("OCAK_HIP_FAST_MATH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Validates that `gfx_arch` is a non-empty ROCm target like `"gfx1031"`.
pub fn validate_gfx_arch(gfx_arch: &str) -> Result<(), HipError> {
    if gfx_arch.len() < 4 || !gfx_arch.starts_with("gfx") || !gfx_arch.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(HipError::InvalidArg(format!("invalid or empty gfx_arch: {gfx_arch:?}")));
    }
    Ok(())
}

type HiprtcVersionFn = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
type HiprtcCreateProgramFn =
    unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
type HiprtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type HiprtcCompileProgramFn = unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type HiprtcGetProgramLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type HiprtcGetProgramLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type HiprtcGetCodeSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type HiprtcGetCodeFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;

pub struct Hiprtc {
    _lib: Library,
    pub version: (i32, i32),
    /// The ROCm libraries the compiler came from (path, size, mtime): hiprtc reports only major.minor, so a patch
    /// update with a changed compiler would otherwise reuse binaries built by the old one.
    build_id: String,
    create_program: HiprtcCreateProgramFn,
    destroy_program: HiprtcDestroyProgramFn,
    compile_program: HiprtcCompileProgramFn,
    get_log_size: HiprtcGetProgramLogSizeFn,
    get_log: HiprtcGetProgramLogFn,
    get_code_size: HiprtcGetCodeSizeFn,
    get_code: HiprtcGetCodeFn,
}

unsafe impl Send for Hiprtc {}
unsafe impl Sync for Hiprtc {}

fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, HipError> {
    unsafe {
        let s: Symbol<T> = lib
            .get(name)
            .map_err(|e| HipError::Symbol(format!("{}: {e}", String::from_utf8_lossy(name))))?;
        Ok(*s)
    }
}

impl Hiprtc {
    pub fn load() -> Result<Self, HipError> {
        let mut found = None;
        for cand in crate::libpath::candidates(&["hiprtc"]) {
            crate::libpath::prepare(&cand);
            if let Ok(lib) = unsafe { Library::new(&cand) } {
                found = Some(lib);
                break;
            }
        }
        let lib = found.ok_or(HipError::RtcUnavailable)?;
        let version_fn: HiprtcVersionFn = sym(&lib, b"hiprtcVersion\0")?;
        let (mut maj, mut min): (c_int, c_int) = (0, 0);
        let vrc = unsafe { version_fn(&mut maj, &mut min) };
        if vrc != 0 {
            return Err(HipError::RtcCompile {
                code: vrc,
                log: "hiprtcVersion failed".into(),
            });
        }

        Ok(Self {
            version: (maj, min),
            build_id: rocm_build_id(),
            create_program: sym(&lib, b"hiprtcCreateProgram\0")?,
            destroy_program: sym(&lib, b"hiprtcDestroyProgram\0")?,
            compile_program: sym(&lib, b"hiprtcCompileProgram\0")?,
            get_log_size: sym(&lib, b"hiprtcGetProgramLogSize\0")?,
            get_log: sym(&lib, b"hiprtcGetProgramLog\0")?,
            get_code_size: sym(&lib, b"hiprtcGetCodeSize\0")?,
            get_code: sym(&lib, b"hiprtcGetCode\0")?,
            _lib: lib,
        })
    }

    /// Compiles HIP C++ source to an HSACO binary for `gfx_arch` (e.g. `"gfx1031"`).
    pub fn compile_to_hsaco(&self, source: &str, unit_name: &str, gfx_arch: &str, extra_opts: &[&str]) -> Result<Vec<u8>, HipError> {
        validate_gfx_arch(gfx_arch)?;
        let c_src = CString::new(source).map_err(|e| HipError::InvalidArg(e.to_string()))?;
        let c_name = CString::new(unit_name).map_err(|e| HipError::InvalidArg(e.to_string()))?;

        let mut opts_c: Vec<CString> = Vec::with_capacity(extra_opts.len() + 3);
        opts_c.push(CString::new(format!("--offload-arch={gfx_arch}")).map_err(|e| HipError::InvalidArg(e.to_string()))?);
        opts_c.push(CString::new("-O3").unwrap());
        for &o in extra_opts {
            opts_c.push(CString::new(o).map_err(|e| HipError::InvalidArg(e.to_string()))?);
        }
        let opt_ptrs: Vec<*const c_char> = opts_c.iter().map(|s| s.as_ptr()).collect();

        let mut prog: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.create_program)(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, ptr::null(), ptr::null()) };
        if rc != 0 {
            return Err(HipError::RtcCompile {
                code: rc,
                log: "hiprtcCreateProgram failed".into(),
            });
        }

        struct ProgGuard<'a> {
            rtc: &'a Hiprtc,
            prog: *mut c_void,
        }
        impl Drop for ProgGuard<'_> {
            fn drop(&mut self) {
                if !self.prog.is_null() {
                    let _ = unsafe { (self.rtc.destroy_program)(&mut self.prog) };
                }
            }
        }
        let guard = ProgGuard { rtc: self, prog };

        let rc = unsafe { (self.compile_program)(guard.prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr()) };
        if rc != 0 {
            let mut log_sz: usize = 0;
            let _ = unsafe { (self.get_log_size)(guard.prog, &mut log_sz) };
            let mut log_buf = vec![0u8; log_sz.max(1)];
            if log_sz > 0 {
                let _ = unsafe { (self.get_log)(guard.prog, log_buf.as_mut_ptr() as *mut c_char) };
            }
            while log_buf.last() == Some(&0) {
                log_buf.pop();
            }
            return Err(HipError::RtcCompile {
                code: rc,
                log: String::from_utf8_lossy(&log_buf).into_owned(),
            });
        }

        let mut code_sz: usize = 0;
        let rc = unsafe { (self.get_code_size)(guard.prog, &mut code_sz) };
        if rc != 0 || code_sz == 0 {
            return Err(HipError::RtcCompile {
                code: rc,
                log: "hiprtcGetCodeSize returned 0".into(),
            });
        }
        let mut code = vec![0u8; code_sz];
        let rc = unsafe { (self.get_code)(guard.prog, code.as_mut_ptr() as *mut c_char) };
        if rc != 0 {
            return Err(HipError::RtcCompile {
                code: rc,
                log: "hiprtcGetCode failed".into(),
            });
        }
        Ok(code)
    }

    /// Compiles to HSACO with an on-disk cache keyed by `(hiprtc_version, gfx_arch, unit_name, opts, source)`.
    /// Compiles without looking at the cache and replaces the cached binary (used when the runtime rejected a cached
    /// one).
    pub fn compile_fresh(&self, source: &str, unit_name: &str, gfx_arch: &str, extra_opts: &[&str]) -> Result<Vec<u8>, HipError> {
        validate_gfx_arch(gfx_arch)?;
        let key = cache_key(self.version, &self.build_id, gfx_arch, unit_name, extra_opts, source);
        let hsaco = self.compile_to_hsaco(source, unit_name, gfx_arch, extra_opts)?;
        if let Some(dir) = cache_dir() {
            let _ = write_cache_file(&dir.join(format!("{gfx_arch}_{key}.hsaco")), &hsaco);
        }
        Ok(hsaco)
    }

    pub fn compile_cached(&self, source: &str, unit_name: &str, gfx_arch: &str, extra_opts: &[&str]) -> Result<Vec<u8>, HipError> {
        validate_gfx_arch(gfx_arch)?;
        let cache_disabled = std::env::var("OCAK_HIP_CACHE_DISABLE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let key = cache_key(self.version, &self.build_id, gfx_arch, unit_name, extra_opts, source);
        let path = cache_dir()
            .filter(|_| !cache_disabled)
            .map(|d| d.join(format!("{gfx_arch}_{key}.hsaco")));
        if let Some(bytes) = path.as_deref().and_then(read_cache_file) {
            return Ok(bytes);
        }

        let hsaco = self.compile_to_hsaco(source, unit_name, gfx_arch, extra_opts)?;
        if let Some(path) = path {
            let _ = write_cache_file(&path, &hsaco);
        }
        Ok(hsaco)
    }
}

pub(crate) fn read_cache_file(path: &Path) -> Option<Vec<u8>> {
    let raw = fs::read(path).ok()?;
    if raw.len() <= CACHE_HEADER_LEN || &raw[..8] != CACHE_MAGIC {
        return None;
    }
    let payload_len = u64::from_le_bytes(raw[8..16].try_into().ok()?) as usize;
    if payload_len == 0 || raw.len() != CACHE_HEADER_LEN + payload_len {
        return None;
    }
    let stored_hash = &raw[16..48];
    let payload = &raw[CACHE_HEADER_LEN..];
    let actual_hash = Sha256::digest(payload);
    if actual_hash.as_slice() != stored_hash {
        return None;
    }
    Some(payload.to_vec())
}

pub(crate) fn write_cache_file(path: &Path, hsaco: &[u8]) -> std::io::Result<()> {
    if hsaco.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let digest = Sha256::digest(hsaco);
    let pid = std::process::id();
    let tid = format!("{:?}", std::thread::current().id())
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{pid}.{tid}.{seq}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(CACHE_MAGIC)?;
        f.write_all(&(hsaco.len() as u64).to_le_bytes())?;
        f.write_all(digest.as_slice())?;
        f.write_all(hsaco)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Path, size and mtime of the ROCm compiler/runtime libraries mapped into this process (Linux; empty elsewhere).
fn rocm_build_id() -> String {
    let Ok(maps) = fs::read_to_string("/proc/self/maps") else {
        return String::new();
    };
    let mut libs: Vec<&str> = maps
        .lines()
        .filter_map(|l| l.split_whitespace().nth(5))
        .filter(|p| ["libhiprtc", "libamd_comgr", "libamdhip64"].iter().any(|n| p.contains(n)))
        .collect();
    libs.sort_unstable();
    libs.dedup();
    libs.iter()
        .map(|p| {
            let m = fs::metadata(p).ok();
            let mtime = m
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            format!("{p}:{}:{mtime};", m.map_or(0, |m| m.len()))
        })
        .collect()
}

pub(crate) fn cache_key(ver: (i32, i32), build_id: &str, gfx_arch: &str, unit_name: &str, opts: &[&str], source: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"ocak-hip-v2-strict:");
    h.update(format!("{}.{}:{}:{}:", ver.0, ver.1, gfx_arch, unit_name).as_bytes());
    h.update(build_id.as_bytes());
    h.update(b"\0");
    for o in opts {
        h.update(o.as_bytes());
        h.update(b"\0");
    }
    h.update(b"\0");
    h.update(source.as_bytes());
    let digest = h.finalize();
    let mut hex = String::with_capacity(24);
    for b in &digest[..12] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Where compiled kernels are kept, `None` without a directory of the user's own: in a shared `/tmp` another user could
/// leave a file for us to run.
fn cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("ocak").join("hip"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".cache").join("ocak").join("hip"));
        }
    }
    // The temporary directory of Windows belongs to the user.
    cfg!(windows).then(|| std::env::temp_dir().join("ocak-hip-cache"))
}
