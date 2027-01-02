//! `ocak shrink`: a 3-bit copy of a dense model that does not fit in VRAM.

use anyhow::{bail, Context, Result};
use ocak_gguf::{shrink, GgufFile};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Free space on the file system of `dir`, where the platform tells.
fn disk_free(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        // SAFETY: a NUL-terminated path and a zeroed result struct that statvfs fills.
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
            return None;
        }
        #[allow(clippy::unnecessary_cast)] // the field types differ between platforms
        Some(s.f_bavail as u64 * s.f_frsize as u64)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn GetDiskFreeSpaceExW(
                dir_name: *const u16,
                free_bytes_avail: *mut u64,
                total_bytes: *mut u64,
                total_free_bytes: *mut u64,
            ) -> i32;
        }
        let mut p = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        while !p.exists() {
            match p.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => p = parent,
                _ => {
                    p = Path::new(".");
                    break;
                }
            }
        }
        let wide: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut avail = 0u64;
        // SAFETY: `wide` is NUL-terminated UTF-16 and `avail` is a valid out-pointer; optional pointers may be null.
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, std::ptr::null_mut(), std::ptr::null_mut()) };
        (ok != 0).then_some(avail)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = dir;
        None
    }
}

pub fn run(model: &str, models_dir: &Path, out: Option<PathBuf>, force: bool, opts: shrink::ShrinkOpts) -> Result<()> {
    let src = crate::assess::resolve(model, models_dir)?;
    let g = GgufFile::open(&src).with_context(|| format!("reading {}", src.display()))?;
    if !force && !opts.experts_only && !ocak_engine::fit::can_shrink(&g).map_err(|e| anyhow::anyhow!("{e}"))? {
        bail!(
            "this is a mixture-of-experts model or one with its own executor: Ocak keeps what does not fit in system RAM at little cost, \
             so a 3-bit copy would lose quality for a small gain (--force or --experts-only makes one anyway)"
        );
    }
    let Some(small) = shrink::shrunk_header_with(&g, opts) else {
        bail!(
            "{} would hardly get smaller: its target matrices are at about 3 bits or less already",
            src.display()
        );
    };
    let dst = out.unwrap_or_else(|| shrink::output_name(&src));
    if dst.exists() {
        bail!("{} exists already (--out names another file)", dst.display());
    }
    let need = small.file_len();
    if let Some(free) = dst.parent().and_then(disk_free) {
        if free < need + (256 << 20) {
            bail!(
                "the copy needs {:.1} GiB, {} has {:.1} GiB free",
                gib(need),
                dst.display(),
                gib(free)
            );
        }
    }
    println!("{} ({:.1} GiB)", src.display(), gib(g.file_len()));
    println!("  -> {} ({:.1} GiB, Q3_K)", dst.display(), gib(need));
    drop(g);
    let tty = std::io::stderr().is_terminal();
    let mut shown = u64::MAX;
    shrink::shrink_with(&src, &dst, opts, &mut |read, total| {
        let pct = read * 100 / total.max(1);
        if tty && pct != shown {
            shown = pct;
            eprint!("\r  {pct:3} %");
            let _ = std::io::stderr().flush();
        }
    })
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    if tty {
        eprintln!();
    }
    println!("Done. The original is untouched. Expect somewhat worse answers than from it; a Q3 file made by the model's");
    println!("publisher with an importance matrix may be better, if there is one.");
    Ok(())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn windows_disk_free_reports_space() {
        let tmp = disk_free(&std::env::temp_dir()).expect("disk_free on temp dir");
        let cur = disk_free(Path::new("")).expect("disk_free on empty path");
        assert!(tmp > 0);
        assert!(cur > 0);
    }
}
