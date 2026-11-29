//! Per-kernel GPU timing (`OCAK_GPU_PROFILE=1`).
use std::sync::Mutex;

/// Accumulated per-pipeline GPU time (name -> (dispatches, ns)) when profiling.
pub(crate) static GPU_PROF: Mutex<Option<std::collections::HashMap<&'static str, (u64, f64)>>> = Mutex::new(None);

/// Timestamp queries per recording (2 per timed dispatch); later dispatches go untimed.
pub(crate) const PROF_QUERIES: u32 = 16384;

/// Per-pipeline GPU time table accumulated since the last call, then reset (None unless
/// OCAK_GPU_PROFILE is set and something was recorded).
pub fn take_gpu_profile_report() -> Option<String> {
    let prof = GPU_PROF.lock().ok()?.take()?;
    if prof.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = prof.iter().map(|(k, v)| (*k, *v)).collect();
    rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    let total: f64 = rows.iter().map(|r| r.1 .1).sum();
    let mut s = format!("ocak GPU profile (dispatches serialized), total {:.1} ms\n", total / 1e6);
    s += &format!("{:<40} {:>9} {:>10} {:>6} {:>9}\n", "pipeline", "calls", "ms", "%", "us/call");
    for (name, (n, ns)) in rows {
        s += &format!(
            "{:<40} {:>9} {:>10.2} {:>6.1} {:>9.1}\n",
            name,
            n,
            ns / 1e6,
            100.0 * ns / total,
            ns / 1e3 / n as f64
        );
    }
    Some(s)
}

/// Profile row key of a dispatch: the pipeline name, or with `OCAK_GPU_PROFILE=grid` the name
/// plus its workgroup grid (separates e.g. the matmul shapes behind one pipeline).
pub(crate) fn profile_key(name: &'static str, gx: u32, gy: u32, gz: u32) -> &'static str {
    static GRID: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*GRID.get_or_init(|| std::env::var("OCAK_GPU_PROFILE").is_ok_and(|v| v == "grid")) {
        return name;
    }
    type Keys = std::collections::HashMap<(&'static str, u32, u32, u32), &'static str>;
    static KEYS: Mutex<Option<Keys>> = Mutex::new(None);
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    keys.get_or_insert_with(Default::default)
        .entry((name, gx, gy, gz))
        // Profiling only: a handful of distinct keys per run, leaked once each.
        .or_insert_with(|| Box::leak(format!("{name} [{gx}x{gy}x{gz}]").into_boxed_str()))
}

pub(crate) fn gpu_profile() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_GPU_PROFILE").is_ok_and(|v| v != "0"))
}
