//! Locating the dynamically loaded HIP runtime / HIPRTC libraries on Unix and Windows.
//!
//! The crate keeps a zero build-time ROCm dependency: the libraries are found at run time.
//! On Windows the TheRock/ROCm wheels install versioned DLLs (`amdhip64_7.dll`,
//! `hiprtc0717.dll`, ...) under a non-default directory, so `OCAK_HIP_DIR`, `HIP_PATH` and
//! `ROCM_PATH` are searched for matching DLLs before falling back to the loader's PATH.

#[cfg(windows)]
fn set_dll_dir(cand: &str) {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    if let Some(dir) = Path::new(cand).parent() {
        if dir.as_os_str().is_empty() {
            return;
        }
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        #[link(name = "kernel32")]
        extern "system" {
            fn SetDllDirectoryW(lpPathName: *const u16) -> i32;
        }
        // SetDllDirectoryW sets the directory used when resolving dependencies of libraries loaded
        // by name (notably hiprtc-builtins*.dll beside hiprtc*.dll). It is process-wide, which is
        // fine: the HIP runtime is loaded once per process.
        unsafe {
            SetDllDirectoryW(wide.as_ptr());
        }
    }
}

/// Numeric version key of a DLL filename, so `amdhip64_10.dll` sorts above `amdhip64_7.dll`.
#[cfg(windows)]
fn version_key(path: &str) -> Vec<u32> {
    let Some(stem) = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cur = 0u32;
    let mut in_num = false;
    for c in stem.chars() {
        if let Some(d) = c.to_digit(10) {
            cur = cur.saturating_mul(10).saturating_add(d);
            in_num = true;
        } else if in_num {
            out.push(cur);
            cur = 0;
            in_num = false;
        }
    }
    if in_num {
        out.push(cur);
    }
    out
}

/// Candidate library names/paths for the given Windows DLL stem (e.g. `amdhip64`, `hiprtc`).
#[cfg(windows)]
pub(crate) fn candidates(stems: &[&str]) -> Vec<String> {
    use std::path::PathBuf;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_dir = |p: &str| {
        let p = p.trim();
        if p.is_empty() {
            return;
        }
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            dirs.push(pb);
        }
    };
    for key in ["OCAK_HIP_DIR", "HIP_PATH", "ROCM_PATH", "ROCM_HOME"] {
        if let Ok(v) = std::env::var(key) {
            for part in std::env::split_paths(&v) {
                let s = part.to_string_lossy();
                push_dir(&s);
                push_dir(&format!("{s}/bin"));
                push_dir(&format!("{s}/lib"));
                // TheRock wheel layout: Lib/site-packages/_rocm_sdk_core/bin
                push_dir(&format!("{s}/Lib/site-packages/_rocm_sdk_core/bin"));
                push_dir(&format!("{s}/lib/site-packages/_rocm_sdk_core/bin"));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("bin"));
        }
    }
    let mut out: Vec<String> = Vec::new();
    if !dirs.is_empty() {
        for dir in dirs {
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            let mut found: Vec<String> = rd
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    let lower = name.to_ascii_lowercase();
                    if !lower.ends_with(".dll") || lower.starts_with("hiprtc-builtins") && stems.contains(&"hiprtc") {
                        return None;
                    }
                    let ok = stems.iter().any(|s| {
                        let p = s.to_ascii_lowercase();
                        lower == format!("{p}.dll") || (lower.starts_with(&p) && !lower.starts_with("hiprtc-builtins"))
                    });
                    if ok {
                        Some(e.path().to_string_lossy().to_string())
                    } else {
                        None
                    }
                })
                .collect();
            // Prefer newer versioned names (amdhip64_7.dll over amdhip64_6.dll, _10 over _7).
            found.sort_by(|a, b| version_key(b).cmp(&version_key(a)).then_with(|| b.cmp(a)));
            out.extend(found);
        }
    }
    // Fallback: let the Windows loader search PATH/system directories.
    for s in stems {
        let l = s.to_ascii_lowercase();
        if l == "amdhip64" {
            out.extend(["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"].iter().map(|s| s.to_string()));
        } else if l == "hiprtc" {
            out.extend(
                ["hiprtc0717.dll", "hiprtc64_7.dll", "hiprtc64_6.dll", "hiprtc.dll"]
                    .iter()
                    .map(|s| s.to_string()),
            );
        }
    }
    out
}

/// Candidate library names/paths on non-Windows platforms (kept compatible with the existing
/// Linux ROCm layout).
#[cfg(not(windows))]
pub(crate) fn candidates(stems: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for s in stems {
        if *s == "amdhip64" {
            out.extend(
                [
                    "libamdhip64.so.7",
                    "libamdhip64.so.6",
                    "libamdhip64.so",
                    "/opt/rocm/lib/libamdhip64.so.7",
                    "/opt/rocm/lib/libamdhip64.so.6",
                    "/opt/rocm/lib/libamdhip64.so",
                ]
                .iter()
                .map(|s| s.to_string()),
            );
        } else if *s == "hiprtc" {
            out.extend(
                [
                    "libhiprtc.so.7",
                    "libhiprtc.so.6",
                    "libhiprtc.so",
                    "/opt/rocm/lib/libhiprtc.so.7",
                    "/opt/rocm/lib/libhiprtc.so.6",
                    "/opt/rocm/lib/libhiprtc.so",
                ]
                .iter()
                .map(|s| s.to_string()),
            );
        }
    }
    out
}

/// Set the Windows dependency search directory for a full DLL path before loading it.
#[cfg(windows)]
pub(crate) fn prepare(cand: &str) {
    set_dll_dir(cand);
}

#[cfg(not(windows))]
pub(crate) fn prepare(_cand: &str) {}
