//! `HIP_AUDIT=1` telemetry: kernel launches, host<->device traffic, stream synchronizations, module compiles,
//! graph activity and a tensor-placement inventory, summarised at process exit.
//!
//! Off by default: every hook is one cached bool check when `HIP_AUDIT`/`OCAK_HIP_AUDIT` is unset, so the
//! counters cost nothing on a normal run. Unlike `OCAK_HIP_PROFILE`, nothing is synchronized for measurement:
//! sync time is only what the executor was already waiting on.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Whether auditing is enabled (`HIP_AUDIT=1` or `OCAK_HIP_AUDIT=1|true`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("HIP_AUDIT").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            || std::env::var("OCAK_HIP_AUDIT").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[derive(Default)]
struct Counters {
    launches: AtomicU64,
    graph_launches: AtomicU64,
    graph_captures: AtomicU64,
    h2d_bytes: AtomicU64,
    d2h_bytes: AtomicU64,
    d2d_bytes: AtomicU64,
    syncs: AtomicU64,
    sync_nanos: AtomicU64,
    uploads: AtomicU64,
    downloads: AtomicU64,
    /// Launches per kernel name, and the total shared bytes requested.
    kernels: Mutex<BTreeMap<String, (u64, u64)>>,
    modules: Mutex<Vec<String>>,
    /// (ggml type, device) -> (tensor count, bytes).
    tensors: Mutex<BTreeMap<(String, String), (u64, u64)>>,
    /// Unique dispatch notes, e.g. a kernel fallback that only happens for one weight type.
    dispatches: Mutex<BTreeSet<String>>,
    /// Expert-cache state buffers and the byte offset of their (hits, misses) counters, read at exit.
    expert_caches: Mutex<Vec<(crate::runtime::HipBuffer, u64)>>,
}

fn counters() -> &'static Counters {
    static C: OnceLock<Counters> = OnceLock::new();
    C.get_or_init(|| {
        unsafe extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        extern "C" fn report_at_exit() {
            report();
        }
        unsafe {
            atexit(report_at_exit);
        }
        Counters::default()
    })
}

/// True once anything has been recorded (so an empty report is not printed).
fn touched() -> bool {
    counters().launches.load(Ordering::Relaxed) > 0
        || counters().graph_launches.load(Ordering::Relaxed) > 0
        || !counters_tensors().is_empty()
}

fn counters_tensors() -> Vec<((String, String), (u64, u64))> {
    counters().tensors.lock().map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect()).unwrap_or_default()
}

/// One kernel launch.
pub fn record_launch(name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), shared: u32) {
    if !enabled() {
        return;
    }
    let c = counters();
    c.launches.fetch_add(1, Ordering::Relaxed);
    let mut m = c.kernels.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.entry(name.to_string()).or_insert((0, 0));
    e.0 += 1;
    e.1 += shared as u64;
    let _ = (grid, block);
}

/// A host<->device copy: `kind` is `"h2d"`, `"d2h"` or `"d2d"`.
pub fn record_memcpy(kind: &str, bytes: usize) {
    if !enabled() {
        return;
    }
    let c = counters();
    match kind {
        "h2d" => {
            c.h2d_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
            c.uploads.fetch_add(1, Ordering::Relaxed);
        }
        "d2h" => {
            c.d2h_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
            c.downloads.fetch_add(1, Ordering::Relaxed);
        }
        _ => {
            c.d2d_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }
}

/// A stream synchronization that took `nanos` nanoseconds.
pub fn record_sync(nanos: u64) {
    if !enabled() {
        return;
    }
    let c = counters();
    c.syncs.fetch_add(1, Ordering::Relaxed);
    c.sync_nanos.fetch_add(nanos, Ordering::Relaxed);
}

/// A HIP C++ module compiled (or loaded from the on-disk cache) for `arch`.
pub fn record_module(unit: &str, arch: &str, opts: &[&str]) {
    if !enabled() {
        return;
    }
    let mut m = counters().modules.lock().unwrap_or_else(|e| e.into_inner());
    let line = format!("{unit} {arch} -O3 {}", opts.join(" "));
    if !m.iter().any(|x| x.starts_with(unit)) {
        m.push(line);
    }
}

/// A stream capture that produced a replayable graph.
pub fn record_graph_capture() {
    if enabled() {
        counters().graph_captures.fetch_add(1, Ordering::Relaxed);
    }
}

/// A HIP graph replay.
pub fn record_graph_launch() {
    if enabled() {
        counters().graph_launches.fetch_add(1, Ordering::Relaxed);
    }
}

/// One tensor placed somewhere: `ty` is the GGML type name, `device` e.g. `"vram"`, `"gtt"`, `"cpu-mmap"`,
/// `"vram-expert"`, `"cpu-expert"`.
pub fn record_tensor(ty: &str, device: &str, bytes: u64) {
    if !enabled() {
        return;
    }
    let mut m = counters().tensors.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.entry((ty.to_string(), device.to_string())).or_insert((0, 0));
    e.0 += 1;
    e.1 += bytes;
}

/// Records a dispatch note once (a fallback kernel, a CPU expert path, ...): repeats are free.
pub fn note_dispatch(desc: impl Into<String>) {
    if !enabled() {
        return;
    }
    let mut m = counters().dispatches.lock().unwrap_or_else(|e| e.into_inner());
    if m.len() < 256 {
        m.insert(desc.into());
    }
}

/// Sum of the bytes recorded with [`record_tensor`].
pub fn recorded_tensor_bytes() -> u64 {
    counters_tensors().iter().map(|(_, (_, b))| *b).sum()
}

fn human(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
    } else if bytes >= 1 << 20 {
        format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64)
    } else {
        format!("{bytes} B")
    }
}

/// Registers an expert cache's state buffer (counters at `counter_off` bytes) to be summed at exit.
pub fn register_expert_cache(state: crate::runtime::HipBuffer, counter_off: u64) {
    if !enabled() {
        return;
    }
    let mut m = counters().expert_caches.lock().unwrap_or_else(|e| e.into_inner());
    m.push((state, counter_off));
}

/// Sums the registered expert-cache counters into `(hits, misses)` at exit.
fn expert_cache_totals() -> (u64, u64) {
    let m = counters().expert_caches.lock().unwrap_or_else(|e| e.into_inner());
    let (mut hits, mut misses) = (0u64, 0u64);
    for (state, off) in m.iter() {
        let mut c = [0u32; 2];
        if state.download_at(*off as usize, bytemuck::cast_slice_mut(&mut c)).is_ok() {
            hits += c[0] as u64;
            misses += c[1] as u64;
        }
    }
    (hits, misses)
}

/// Prints the audit summary to stderr (no-op when auditing is off or nothing was recorded).
pub fn report() {
    if !enabled() || !touched() {
        return;
    }
    let c = counters();
    let syncs = c.syncs.load(Ordering::Relaxed);
    let nanos = c.sync_nanos.load(Ordering::Relaxed);
    eprintln!("[hip-audit] kernel launches {}", c.launches.load(Ordering::Relaxed));
    eprintln!(
        "[hip-audit] graph captures {} launches {}",
        c.graph_captures.load(Ordering::Relaxed),
        c.graph_launches.load(Ordering::Relaxed)
    );
    eprintln!(
        "[hip-audit] memcpy: H2D {} in {} calls, D2H {} in {} calls, D2D {}",
        human(c.h2d_bytes.load(Ordering::Relaxed)),
        c.uploads.load(Ordering::Relaxed),
        human(c.d2h_bytes.load(Ordering::Relaxed)),
        c.downloads.load(Ordering::Relaxed),
        human(c.d2d_bytes.load(Ordering::Relaxed))
    );
    eprintln!(
        "[hip-audit] stream syncs {syncs} waiting {:.3} s",
        nanos as f64 / 1e9
    );
    if let Ok(m) = c.modules.lock() {
        for line in m.iter() {
            eprintln!("[hip-audit] module {line}");
        }
    }
    let (hits, misses) = expert_cache_totals();
    if hits + misses > 0 {
        eprintln!(
            "[hip-audit] expert cache: {hits} hits, {misses} misses ({:.1}% hit rate)",
            100.0 * hits as f64 / (hits + misses) as f64
        );
    }
    if let Ok(m) = c.dispatches.lock() {
        for line in m.iter() {
            eprintln!("[hip-audit] dispatch {line}");
        }
    }
    let tensors = counters_tensors();
    if !tensors.is_empty() {
        let (n, bytes) = tensors.iter().fold((0u64, 0u64), |(n, b), (_, (c2, b2))| (n + c2, b + b2));
        eprintln!("[hip-audit] tensors: {n} recorded, {}", human(bytes));
        let mut by_device: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        for ((_, dev), (c2, b2)) in &tensors {
            let e = by_device.entry(dev.as_str()).or_insert((0, 0));
            e.0 += c2;
            e.1 += b2;
        }
        for (dev, (c2, b2)) in by_device {
            eprintln!("[hip-audit]   {dev:12} {c2:5} tensors {:>10}", human(b2));
        }
        for ((ty, dev), (c2, b2)) in &tensors {
            eprintln!("[hip-audit]   {ty:8} {dev:12} {c2:5} tensors {:>10}", human(*b2));
        }
    }
    let mut kernels: Vec<_> = c
        .kernels
        .lock()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect::<Vec<_>>())
        .unwrap_or_default();
    kernels.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    for (name, (count, shared)) in kernels.iter().take(15) {
        eprintln!("[hip-audit] kernel {count:8} launches {:>6} B shared  {name}", shared / (*count).max(1));
    }
}
