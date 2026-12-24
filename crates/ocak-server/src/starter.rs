//! Model picks for a first start (`GET /v1/ocak/starter`): two or three of the models Ocak is tested with, chosen for
//! this PC with the loader's own fit check. The check needs only a model's header, and those are built in
//! (`starter/*.gz`, made by `scripts/starter_headers.py`), so the answer needs no network.
use crate::state::AppState;
use ocak_engine::fit::{assess, FitReport, FreeMem, Verdict};
use ocak_engine::BackendKind;
use ocak_gguf::GgufFile;
use serde_json::{json, Value};
use std::io::Read;

struct Entry {
    name: &'static str,
    /// What it is good for, in plain words.
    about: &'static str,
    repo: &'static str,
    /// The model file in the repository (first part of a split model); its header is `starter/<stem>.gz`.
    file: &'static str,
    /// Image projector and its size.
    proj: Option<(&'static str, u64)>,
    audio: bool,
    header: &'static [u8],
}

macro_rules! header {
    ($f:literal) => {
        include_bytes!(concat!("starter/", $f, ".gz"))
    };
}

/// Best answers first.
const ENTRIES: &[Entry] = &[
    Entry {
        name: "Qwen4 35B",
        about: "The most capable one: writing, code, long documents and tools.",
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        file: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        proj: Some(("mmproj-BF16.gguf", 902_822_144)),
        audio: false,
        header: header!("Qwen4-35B-A3B-UD-IQ4_XS"),
    },
    Entry {
        name: "Muse Glimmer 1.5 30B",
        about: "A large all-rounder for graphics cards with a lot of memory.",
        repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        file: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        proj: Some(("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 1_664_293_760)),
        audio: false,
        header: header!("Muse-Glimmer-1.5-30B-INT4-Q4_K"),
    },
    Entry {
        name: "Gemma 4 26B",
        about: "A strong all-rounder that is good with many languages.",
        repo: "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        file: "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        proj: Some(("mmproj-BF16.gguf", 1_194_828_256)),
        audio: false,
        header: header!("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL"),
    },
    Entry {
        name: "gpt-oss 20B",
        about: "Good at reasoning, code and tools.",
        repo: "unsloth/gpt-oss-20b-GGUF",
        file: "gpt-oss-20b-Q4_K_M.gguf",
        proj: None,
        audio: false,
        header: header!("gpt-oss-20b-Q4_K_M"),
    },
    Entry {
        name: "Gemma 4 12B",
        about: "A solid all-rounder that is good with many languages.",
        repo: "unsloth/gemma-4-12b-it-GGUF",
        file: "gemma-4-12b-it-Q4_K_M.gguf",
        proj: Some(("mmproj-F16.gguf", 175_115_840)),
        audio: true,
        header: header!("gemma-4-12b-it-Q4_K_M"),
    },
    Entry {
        name: "Gemma 4 E4B",
        about: "Compact, for everyday questions in many languages.",
        repo: "unsloth/gemma-4-E4B-it-GGUF",
        file: "gemma-4-E4B-it-Q4_K_M.gguf",
        proj: Some(("mmproj-F16.gguf", 990_372_672)),
        audio: true,
        header: header!("gemma-4-E4B-it-Q4_K_M"),
    },
    Entry {
        name: "Qwen3.5 4B",
        about: "Small and quick, for everyday questions and simple code.",
        repo: "unsloth/Qwen3.5-4B-GGUF",
        file: "Qwen3.5-4B-Q4_K_M.gguf",
        proj: None,
        audio: false,
        header: header!("Qwen3.5-4B-Q4_K_M"),
    },
    Entry {
        name: "LFM2.5 2.6B",
        about: "Very quick, for short questions and simple text work.",
        repo: "LiquidAI/LFM2.5-2.6B-GGUF",
        file: "LFM2.5-2.6B-Q4_K_M.gguf",
        proj: None,
        audio: false,
        header: header!("LFM2.5-2.6B-Q4_K_M"),
    },
    Entry {
        name: "Qwen3 1.7B",
        about: "The smallest one, for simple questions on almost any PC.",
        repo: "unsloth/Qwen3-1.7B-GGUF",
        file: "Qwen3-1.7B-Q4_K_M.gguf",
        proj: None,
        audio: false,
        header: header!("Qwen3-1.7B-Q4_K_M"),
    },
];

/// Shortest context worth recommending a model with.
const MIN_CTX: usize = 8192;
/// Largest download of the quick pick.
const LIGHT_BYTES: u64 = 3_200_000_000;

/// Room next to a streamed model for its KV cache, scratch buffers and other programs.
const STREAM_HEADROOM: u64 = 4 << 30;
/// Largest dense model for a GPU that shares the system RAM.
const SHARED_DENSE_BYTES: u64 = 5_500_000_000;

/// The bytes a model keeps reading; the per-layer embedding table is looked up on disk a few rows at a time.
fn working_bytes(g: &GgufFile) -> u64 {
    let table = g.tensor("per_layer_token_embd.weight").map_or(0, |t| t.n_bytes);
    g.file_len().saturating_sub(table)
}

impl Entry {
    fn header(&self) -> Result<GgufFile, String> {
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(self.header)
            .read_to_end(&mut raw)
            .map_err(|e| e.to_string())?;
        let mut parts = Vec::new();
        let mut rest = &raw[..];
        while rest.len() >= 16 {
            let u = |at: usize| u64::from_le_bytes(rest[at..at + 8].try_into().expect("8 bytes"));
            let (file_len, n) = (u(0), u(8) as usize);
            let mut part = rest.get(16..16 + n).ok_or("truncated header")?;
            parts.push(ocak_gguf::read_header(self.file, file_len, &mut part).map_err(|e| e.to_string())?);
            rest = &rest[16 + n..];
        }
        GgufFile::from_headers(parts).map_err(|e| e.to_string())
    }
}

struct Pick {
    role: &'static str,
    entry: &'static Entry,
    /// Model and projector.
    bytes: u64,
    fit: FitReport,
}

/// How `e` would run here, if well enough to recommend.
fn check(e: &'static Entry, backend: BackendKind, ctx: usize, mem: FreeMem, disk: Option<u64>) -> Option<(u64, FitReport)> {
    let g = e.header().ok()?;
    let proj = e.proj.map_or(0, |p| p.1);
    let bytes = g.file_len() + proj;
    if disk.is_some_and(|d| bytes + (1 << 30) > d) {
        return None;
    }
    // The projector shares the card with the model.
    let mem = FreeMem {
        vram: mem.vram.map(|v| v.saturating_sub(proj)),
        ..mem
    };
    let fit = assess(&g, backend, ctx, mem).ok()?;
    let shared = mem.uma || mem.shared;
    let quick = match fit.verdict {
        // Such a model also starts when part of it has to come from disk again and again: too slow to recommend.
        Verdict::FitsExpertsStreamed => {
            let vram = if shared { 0 } else { mem.vram.unwrap_or(0) };
            mem.host.is_none_or(|h| working_bytes(&g) + STREAM_HEADROOM <= vram + h)
        }
        // Laptop memory is slow for a dense model that is read whole for every token.
        Verdict::Fits if shared => {
            (fit.moe_layers > 0 || g.file_len() <= SHARED_DENSE_BYTES) && mem.host.is_none_or(|h| bytes + (1 << 30) <= h)
        }
        _ => true,
    };
    let ok = match fit.verdict {
        Verdict::Fits | Verdict::FitsExpertsInHost | Verdict::FitsExpertsStreamed => quick && fit.ctx >= MIN_CTX.min(ctx),
        // On the CPU only small models answer at a comfortable speed.
        Verdict::Cpu => bytes <= LIGHT_BYTES && mem.host.is_none_or(|h| bytes * 2 <= h),
        _ => false,
    };
    ok.then_some((bytes, fit))
}

/// The best model that runs well here, a quick small one, and one in between that sees images.
fn picks(backend: BackendKind, ctx: usize, mem: FreeMem, disk: Option<u64>) -> Vec<Pick> {
    let mut ok = ENTRIES
        .iter()
        .filter_map(|e| check(e, backend, ctx, mem, disk).map(|(bytes, fit)| (e, bytes, fit)));
    let Some(best) = ok.next() else { return Vec::new() };
    let rest: Vec<_> = ok.collect();
    let light = rest.iter().find(|r| r.1 <= LIGHT_BYTES && r.1 * 3 <= best.1 * 2);
    let smallest = light.map_or(0, |l| l.1);
    let middle = rest
        .iter()
        .find(|r| r.0.proj.is_some() && r.1 * 5 <= best.1 * 3 && r.1 * 3 >= smallest * 4)
        .or_else(|| best.0.proj.is_none().then(|| rest.iter().find(|r| r.0.proj.is_some())).flatten());
    let pick = |role, r: &(&'static Entry, u64, FitReport)| Pick {
        role,
        entry: r.0,
        bytes: r.1,
        fit: r.2.clone(),
    };
    let mut out = vec![pick("best", &best)];
    out.extend(middle.map(|m| pick("middle", m)));
    out.extend(light.map(|l| pick("light", l)));
    out
}

pub(crate) fn starter(st: &AppState) -> Result<Value, String> {
    let (mem, busy) = st.usual_mem();
    let dir = st.cfg.models_dirs.first();
    let disk = dir.and_then(|d| crate::hf::free_bytes(d));
    let list: Vec<Value> = picks(st.cfg.backend, st.cfg.max_ctx, mem, disk)
        .iter()
        .map(|p| {
            let e = p.entry;
            // The projector first: once the model itself is there, everything is.
            let files: Vec<&str> = e.proj.map(|m| m.0).into_iter().chain([e.file]).collect();
            json!({
                "role": p.role, "name": e.name, "about": e.about, "repo": e.repo, "files": files, "bytes": p.bytes,
                "model": crate::hf::model_id(e.file.rsplit('/').next().unwrap_or(e.file)),
                "vision": e.proj.is_some(), "audio": e.audio, "fit": p.fit,
            })
        })
        .collect();
    let (_, devs) = st.gpu_devices_status();
    let gpu = devs.iter().find(|d| d.selected).or(devs.first());
    Ok(json!({
        "picks": list,
        "gpu": gpu.map(|d| json!({ "name": d.name, "vram_bytes": d.vram_bytes, "discrete": d.discrete })),
        "ram_bytes": ocak_sysfs::amdgpu::host_memory().total_bytes,
        "disk_free_bytes": disk,
        // Graphics memory other programs hold right now, when it is enough to matter.
        "vram_busy_bytes": busy,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    fn pc(vram: u64, host: u64) -> FreeMem {
        FreeMem {
            vram: Some(vram * G),
            host: Some(host * G),
            ..Default::default()
        }
    }

    /// A GPU that uses the system RAM.
    fn shared(host: u64) -> FreeMem {
        FreeMem {
            gtt: Some(host * G),
            uma: true,
            shared: true,
            ..pc(host, host)
        }
    }

    fn names(backend: BackendKind, mem: FreeMem, disk: Option<u64>) -> Vec<(&'static str, &'static str)> {
        picks(backend, 16384, mem, disk).iter().map(|p| (p.role, p.entry.name)).collect()
    }

    #[test]
    fn built_in_headers_parse() {
        for e in ENTRIES {
            let g = e.header().unwrap_or_else(|err| panic!("{}: {err}", e.name));
            assert!(g.file_len() > 1_000_000_000, "{}", e.name);
        }
    }

    /// The answer from a built-in header must be the one the real file gives. Needs the models: set
    /// `OCAK_STARTER_MODELS` to their directory (reads headers only, no GPU).
    #[test]
    fn built_in_headers_answer_like_the_files() {
        let Ok(dir) = std::env::var("OCAK_STARTER_MODELS") else { return };
        for e in ENTRIES {
            let path = std::path::Path::new(&dir).join(e.file.rsplit('/').next().unwrap());
            if !path.exists() {
                eprintln!("{}: not here, skipped", e.name);
                continue;
            }
            let mut real = GgufFile::open(&path).unwrap();
            // Away from an image projector next to it, which would reserve memory.
            real.path = std::path::PathBuf::from("/nonexistent/model.gguf");
            let small = e.header().unwrap();
            for (vram, host) in [(4, 8), (8, 16), (12, 32), (16, 32), (24, 64)] {
                for backend in [BackendKind::Vulkan, BackendKind::Hip, BackendKind::CpuAvx2] {
                    for ctx in [8192, 16384, 131072] {
                        let a = assess(&small, backend, ctx, pc(vram, host)).map(|f| json!(f));
                        let b = assess(&real, backend, ctx, pc(vram, host)).map(|f| json!(f));
                        assert_eq!(a.ok(), b.ok(), "{} {vram}/{host} {backend:?} {ctx}", e.name);
                    }
                }
            }
            eprintln!("{}: same", e.name);
        }
    }

    #[test]
    fn picks_suit_the_pc() {
        let vk = BackendKind::Vulkan;
        let show = |what: &str, mem, disk| {
            for p in picks(vk, 16384, mem, disk) {
                eprintln!(
                    "{what}: {} {} {:.1} GB {:?} {}",
                    p.role,
                    p.entry.name,
                    p.bytes as f64 / 1e9,
                    p.fit.verdict,
                    p.fit.ctx
                );
            }
        };
        // Free video memory / RAM of PCs with 4/8, 6/16, 8/16, 8/32, 12/16, 12/32, 16/32 and 24/64 GB.
        for (vram, host) in [(3, 5), (5, 11), (7, 11), (7, 22), (11, 11), (11, 22), (15, 22), (23, 44)] {
            show(&format!("{vram}/{host}"), pc(vram, host), None);
        }
        for host in [5, 11, 22, 44] {
            show(&format!("shared {host}"), shared(host), None);
        }
        show("small disk", pc(11, 22), Some(10 * G));
        eprintln!("cpu {:?}", names(BackendKind::CpuAvx2, pc(0, 11), None));

        let best = |mem, disk| names(vk, mem, disk).first().map(|p| p.1);
        assert_eq!(best(pc(11, 22), None), Some("Qwen4 35B"));
        // 16 GB of RAM cannot hold Qwen4's experts next to an 8 GB card.
        assert_ne!(best(pc(7, 11), None), Some("Qwen4 35B"));
        assert_eq!(best(pc(11, 22), Some(2 * G)), None);
        for (vram, host) in [(3, 5), (5, 11), (7, 11), (7, 22), (11, 22), (23, 44)] {
            let p = picks(vk, 16384, pc(vram, host), None);
            assert!(!p.is_empty(), "{vram}/{host}");
            assert!(p.windows(2).all(|w| w[0].bytes > w[1].bytes), "{vram}/{host}: largest first");
        }
        // On the CPU everything recommended is small.
        assert!(picks(BackendKind::CpuAvx2, 16384, pc(0, 11), None)
            .iter()
            .all(|p| p.bytes <= LIGHT_BYTES));
    }
}
