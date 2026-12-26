use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct GpuDevice {
    pub card: String,
    pub device_path: PathBuf,
    pub vendor_id: u32,
    pub device_id: u32,
    pub hwmon_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct GpuTelemetry {
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub gtt_total_bytes: u64,
    pub gtt_used_bytes: u64,
    pub gpu_busy_percent: u8,
    pub power_watts: f64,
    pub temp_celsius: f64,
}

/// `OCAK_GPU_KIND=apu|discrete` (read once): forces the APU / discrete decision of [`GpuTelemetry::is_apu`].
fn gpu_kind_override() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(
        || match std::env::var("OCAK_GPU_KIND").ok().map(|v| v.to_ascii_lowercase()).as_deref() {
            Some("apu") | Some("integrated") => Some(true),
            Some("discrete") | Some("dgpu") => Some(false),
            _ => None,
        },
    )
}

impl GpuTelemetry {
    /// True when this AMD GPU is an integrated APU with a small BIOS UMA carve-out (<= 2 GiB)
    /// backed by a larger unified GTT pool in system RAM. Discrete Vulkan 1.3 AMD GPUs have at
    /// least 4 GiB of dedicated VRAM, so they return false.
    ///
    /// sysfs has no integrated-GPU flag, so this is a size heuristic; a discrete card with 2 GiB of VRAM or less (and a
    /// bigger GTT) would be taken for an APU. `OCAK_GPU_KIND=apu|discrete` overrides it either way.
    pub fn is_apu(&self) -> bool {
        self.is_apu_with(gpu_kind_override())
    }

    /// [`Self::is_apu`] with the override passed in (`Some(true)` forces an APU, `Some(false)` a discrete card).
    pub fn is_apu_with(&self, forced: Option<bool>) -> bool {
        const APU_CARVEOUT_MAX: u64 = 2 << 30;
        if self.vram_total_bytes == 0 {
            return false;
        }
        forced.unwrap_or(self.vram_total_bytes <= APU_CARVEOUT_MAX && self.gtt_total_bytes > self.vram_total_bytes)
    }

    /// Total GPU-usable memory: dedicated VRAM on discrete cards, or VRAM + GTT on an APU.
    pub fn effective_total_bytes(&self) -> u64 {
        if self.is_apu() {
            self.vram_total_bytes.saturating_add(self.gtt_total_bytes)
        } else {
            self.vram_total_bytes
        }
    }

    /// Currently used GPU memory matching [`Self::effective_total_bytes`].
    pub fn effective_used_bytes(&self) -> u64 {
        if self.is_apu() {
            self.vram_used_bytes.saturating_add(self.gtt_used_bytes)
        } else {
            self.vram_used_bytes
        }
    }

    /// Free GPU-usable memory, clamped on APUs by available host RAM (`host_available_bytes`) so
    /// raising `ttm.pages_limit` cannot overcommit memory already held by other processes.
    pub fn effective_free_bytes_with_host(&self, host_available_bytes: u64) -> u64 {
        if self.is_apu() {
            let vram_free = self.vram_total_bytes.saturating_sub(self.vram_used_bytes);
            let gtt_free = self.gtt_total_bytes.saturating_sub(self.gtt_used_bytes);
            let unified_free = vram_free.saturating_add(gtt_free);
            if host_available_bytes > 0 {
                unified_free.min(host_available_bytes)
            } else {
                unified_free
            }
        } else {
            self.vram_total_bytes.saturating_sub(self.vram_used_bytes)
        }
    }

    /// Free GPU-usable memory, reading `/proc/meminfo` when on an APU to clamp against available
    /// system RAM.
    pub fn effective_free_bytes(&self) -> u64 {
        if self.is_apu() {
            self.effective_free_bytes_with_host(host_memory().available_bytes)
        } else {
            self.vram_total_bytes.saturating_sub(self.vram_used_bytes)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct HostMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CpuInfo {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub logical_cpus: usize,
}

/// Physical CPU cores (Linux), counting each set of SMT siblings once.
pub fn physical_cores() -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    for e in fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        if let Some(l) = read_trim(e.path().join("topology/thread_siblings_list")) {
            cores.insert(l);
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

fn read_trim(p: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn read_u64(p: impl AsRef<Path>) -> Option<u64> {
    read_trim(p).and_then(|s| s.parse().ok())
}

fn read_hex(p: impl AsRef<Path>) -> Option<u32> {
    read_trim(p).and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
}

/// Finds the AMD (vendor 0x1002) DRM card with the most VRAM. Never hardcodes `card1`. With an AMD integrated GPU next
/// to a discrete one the integrated card can enumerate first; its small carve-out would then pass for the free VRAM of
/// the card Vulkan runs on (Vulkan prefers the discrete GPU).
pub fn discover_amd_gpu() -> Option<GpuDevice> {
    discover_amd_gpu_in(Path::new("/sys/class/drm"))
}

pub fn discover_amd_gpu_in(root: &Path) -> Option<GpuDevice> {
    let mut cards: Vec<_> = fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("card") && n.len() > 4 && n[4..].chars().all(|c| c.is_ascii_digit()))
        .collect();
    // Numeric order (card2 before card10), so ties keep the lowest card.
    cards.sort_by_key(|n| n[4..].parse::<u64>().unwrap_or(u64::MAX));
    let mut best: Option<(u64, String)> = None;
    for card in cards {
        let dev = root.join(&card).join("device");
        if read_hex(dev.join("vendor")) != Some(0x1002) {
            continue;
        }
        let Some(total) = read_u64(dev.join("mem_info_vram_total")) else {
            continue;
        };
        if best.as_ref().is_none_or(|(b, _)| total > *b) {
            best = Some((total, card));
        }
    }
    let (_, card) = best?;
    let dev = root.join(&card).join("device");
    let hwmon_path = fs::read_dir(dev.join("hwmon"))
        .ok()
        .and_then(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).min());
    Some(GpuDevice {
        device_id: read_hex(dev.join("device")).unwrap_or(0),
        vendor_id: 0x1002,
        card,
        device_path: dev,
        hwmon_path,
    })
}

impl GpuDevice {
    pub fn telemetry(&self) -> GpuTelemetry {
        let d = &self.device_path;
        let (mut power, mut temp) = (0.0, 0.0);
        if let Some(h) = &self.hwmon_path {
            power = read_u64(h.join("power1_average"))
                .or_else(|| read_u64(h.join("power1_input")))
                .unwrap_or(0) as f64
                / 1_000_000.0;
            temp = read_u64(h.join("temp1_input")).unwrap_or(0) as f64 / 1000.0;
        }
        GpuTelemetry {
            vram_total_bytes: read_u64(d.join("mem_info_vram_total")).unwrap_or(0),
            vram_used_bytes: read_u64(d.join("mem_info_vram_used")).unwrap_or(0),
            gtt_total_bytes: read_u64(d.join("mem_info_gtt_total")).unwrap_or(0),
            gtt_used_bytes: read_u64(d.join("mem_info_gtt_used")).unwrap_or(0),
            gpu_busy_percent: read_u64(d.join("gpu_busy_percent")).unwrap_or(0).min(100) as u8,
            power_watts: power,
            temp_celsius: temp,
        }
    }
}

/// Memory the GPU driver keeps for reuse after a model is unloaded (`GPUReclaim`, recent kernels) counts as available:
/// the next model's host buffers come out of it, and the kernel takes it back under pressure. `MemAvailable` leaves it out.
pub fn parse_meminfo(text: &str) -> HostMemory {
    let mut m = HostMemory::default();
    let mut gpu_pool = 0u64;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match (it.next(), it.next().and_then(|v| v.parse::<u64>().ok())) {
            (Some("MemTotal:"), Some(kb)) => m.total_bytes = kb.saturating_mul(1024),
            (Some("MemAvailable:"), Some(kb)) => m.available_bytes = kb.saturating_mul(1024),
            (Some("GPUReclaim:"), Some(kb)) => gpu_pool = kb.saturating_mul(1024),
            _ => {}
        }
    }
    if m.available_bytes > 0 {
        m.available_bytes = m.available_bytes.saturating_add(gpu_pool).min(m.total_bytes.max(m.available_bytes));
    }
    m
}

#[cfg(windows)]
pub fn host_memory() -> HostMemory {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `st` is a correctly sized, initialised MEMORYSTATUSEX with `length` set.
    if unsafe { GlobalMemoryStatusEx(&mut st) } == 0 {
        return HostMemory::default();
    }
    HostMemory {
        total_bytes: st.total_phys,
        available_bytes: st.avail_phys,
    }
}

#[cfg(not(windows))]
pub fn host_memory() -> HostMemory {
    fs::read_to_string("/proc/meminfo").map(|t| parse_meminfo(&t)).unwrap_or_default()
}

/// True when any battery under `root` (normally `/sys/class/power_supply`) reports `Discharging`.
pub fn on_battery_in(root: &Path) -> bool {
    let Ok(rd) = fs::read_dir(root) else { return false };
    for e in rd.flatten() {
        let p = e.path();
        let is_bat = read_trim(p.join("type")).is_some_and(|t| t.eq_ignore_ascii_case("battery"))
            || e.file_name().to_str().is_some_and(|n| n.starts_with("BAT"));
        if is_bat && read_trim(p.join("status")).is_some_and(|s| s.eq_ignore_ascii_case("discharging")) {
            return true;
        }
    }
    false
}

/// True when the system is currently running on battery power (Linux `/sys/class/power_supply`).
pub fn on_battery() -> bool {
    #[cfg(target_os = "linux")]
    {
        on_battery_in(Path::new("/sys/class/power_supply"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

pub fn cpu_info() -> CpuInfo {
    #[cfg(target_arch = "x86_64")]
    let (avx2, fma, f16c) = (
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("f16c"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (avx2, fma, f16c) = (false, false, false);
    CpuInfo {
        avx2,
        fma,
        f16c,
        logical_cpus: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn meminfo_parses() {
        let m = parse_meminfo("MemTotal:       1000 kB\nMemFree: 5 kB\nMemAvailable:    400 kB\n");
        assert_eq!(m.total_bytes, 1000 * 1024);
        assert_eq!(m.available_bytes, 400 * 1024);
        let pool = |kb: u64| parse_meminfo(&format!("MemTotal: 1000 kB\nMemAvailable: 400 kB\nGPUReclaim: {kb} kB\n")).available_bytes;
        assert_eq!((pool(300), pool(5000)), (700 * 1024, 1000 * 1024));
    }

    #[test]
    fn battery_status_detection() {
        let root = std::env::temp_dir().join(format!("ocak-bat-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bat = root.join("BAT0");
        fs::create_dir_all(&bat).unwrap();
        fs::write(bat.join("type"), "Battery\n").unwrap();
        fs::write(bat.join("status"), "Full\n").unwrap();
        assert!(!on_battery_in(&root));
        fs::write(bat.join("status"), "Discharging\n").unwrap();
        assert!(on_battery_in(&root));
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn discovery_on_fake_tree() {
        let root = std::env::temp_dir().join(format!("ocak-sysfs-test-{}", std::process::id()));
        let dev = root.join("card7/device");
        fs::create_dir_all(dev.join("hwmon/hwmon3")).unwrap();
        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev.join("device"), "0x73df\n").unwrap();
        fs::write(dev.join("mem_info_vram_total"), "1000\n").unwrap();
        fs::write(dev.join("mem_info_vram_used"), "100\n").unwrap();
        fs::write(dev.join("hwmon/hwmon3/power1_average"), "29000000\n").unwrap();
        fs::write(dev.join("hwmon/hwmon3/temp1_input"), "45000\n").unwrap();
        let g = discover_amd_gpu_in(&root).unwrap();
        assert_eq!(g.card, "card7");
        assert_eq!(g.device_id, 0x73df);
        let t = g.telemetry();
        assert_eq!(t.vram_total_bytes, 1000);
        assert!((t.power_watts - 29.0).abs() < 1e-9);
        assert!((t.temp_celsius - 45.0).abs() < 1e-9);
        let _ = fs::remove_dir_all(root);
    }

    /// An integrated card that enumerates first (small carve-out) loses to the discrete one.
    #[test]
    fn discovery_prefers_the_card_with_most_vram() {
        let root = std::env::temp_dir().join(format!("ocak-sysfs-test2-{}", std::process::id()));
        for (card, total) in [("card1", "536870912"), ("card10", "12884901888"), ("card2", "1000")] {
            let dev = root.join(card).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::write(dev.join("vendor"), "0x1002\n").unwrap();
            fs::write(dev.join("mem_info_vram_total"), format!("{total}\n")).unwrap();
        }
        assert_eq!(discover_amd_gpu_in(&root).unwrap().card, "card10");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn apu_and_discrete_effective_memory() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Discrete 12 GiB card (e.g. RX 6700 XT) with 16 GiB GTT must NOT be treated as an APU.
        let discrete = GpuTelemetry {
            vram_total_bytes: 12 * GIB,
            vram_used_bytes: GIB,
            gtt_total_bytes: 16 * GIB,
            gtt_used_bytes: 200 * MIB,
            ..Default::default()
        };
        assert!(!discrete.is_apu());
        assert_eq!(discrete.effective_total_bytes(), 12 * GIB);
        assert_eq!(discrete.effective_used_bytes(), GIB);
        assert_eq!(discrete.effective_free_bytes_with_host(24 * GIB), 11 * GIB);

        // 4 GiB discrete card on a 32 GiB desktop must NOT be treated as an APU.
        let small_discrete = GpuTelemetry {
            vram_total_bytes: 4 * GIB,
            vram_used_bytes: 512 * MIB,
            gtt_total_bytes: 16 * GIB,
            gtt_used_bytes: 0,
            ..Default::default()
        };
        assert!(!small_discrete.is_apu());
        assert_eq!(small_discrete.effective_total_bytes(), 4 * GIB);

        // The override wins over the size heuristic in both directions.
        assert!(discrete.is_apu_with(Some(true)));
        assert!(!discrete.is_apu_with(Some(false)));
        // A 2 GiB discrete card looks like an APU to the heuristic; `discrete` corrects it.
        let tiny_discrete = GpuTelemetry {
            vram_total_bytes: 2 * GIB,
            gtt_total_bytes: 16 * GIB,
            ..Default::default()
        };
        assert!(tiny_discrete.is_apu_with(None));
        assert!(!tiny_discrete.is_apu_with(Some(false)));
        // No GPU memory reported: never an APU.
        assert!(!GpuTelemetry::default().is_apu_with(Some(true)));

        // AMD APU (512 MiB UMA carve-out + 5.5 GiB GTT).
        let apu = GpuTelemetry {
            vram_total_bytes: 512 * MIB,
            vram_used_bytes: 384 * MIB,
            gtt_total_bytes: 5632 * MIB,
            gtt_used_bytes: 256 * MIB,
            ..Default::default()
        };
        assert!(apu.is_apu());
        assert_eq!(apu.effective_total_bytes(), 6144 * MIB);
        assert_eq!(apu.effective_used_bytes(), 640 * MIB);
        // Plenty of host RAM -> full VRAM + GTT free (128 + 5376 = 5504 MiB).
        assert_eq!(apu.effective_free_bytes_with_host(7 * GIB), 5504 * MIB);
        // Tight host RAM -> clamped to available host RAM.
        assert_eq!(apu.effective_free_bytes_with_host(4 * GIB), 4 * GIB);
    }
}
