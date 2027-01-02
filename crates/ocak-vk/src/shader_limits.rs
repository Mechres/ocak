//! Checks every compiled shader against device limits, from the SPIR-V alone (no GPU: runs in CI).
//!
//! Drivers do not report a shader that uses more shared memory than the device has: it runs, and the result is
//! undefined (issue #8: AMD has 64 KB, NVIDIA 48 KB, so a 54 KB shader lost the device on RTX cards only).
use crate::pipelines::OVER_32K;
use std::collections::HashMap;

struct Limits {
    shared_bytes: u32,
    invocations: u32,
    uses_fp16: bool,
}

/// Workgroup shared memory, local size, and whether `OpCapability Float16` is declared in a SPIR-V module.
fn limits(name: &str, spv: &[u8]) -> Limits {
    let w: Vec<u32> = spv.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(w[0], 0x0723_0203, "{name}: not SPIR-V");
    const WORKGROUP: u32 = 4;
    const CAP_FLOAT16: u32 = 9;
    let mut size: HashMap<u32, u32> = HashMap::new(); // type id -> bytes
    let mut constant: HashMap<u32, u32> = HashMap::new();
    let mut pointee: HashMap<u32, u32> = HashMap::new(); // workgroup pointer type -> type
    let (mut shared_bytes, mut invocations, mut uses_fp16) = (0, 0, false);
    let mut i = 5;
    while i < w.len() {
        let (len, op) = ((w[i] >> 16) as usize, w[i] & 0xffff);
        assert!(len > 0 && i + len <= w.len(), "{name}: malformed SPIR-V");
        let a = &w[i + 1..i + len];
        match op {
            // OpCapability Float16
            17 if a.first() == Some(&CAP_FLOAT16) => uses_fp16 = true,
            // OpExecutionMode LocalSize
            16 if a[1] == 17 => invocations = a[2] * a[3] * a[4],
            // OpTypeBool, OpTypeInt / OpTypeFloat, OpTypeVector
            20 => drop(size.insert(a[0], 4)),
            21 | 22 => drop(size.insert(a[0], a[1] / 8)),
            23 => drop(size.insert(a[0], size[&a[1]] * a[2])),
            // OpTypeArray: element type, length (runtime arrays and other opaque types have no size here)
            28 => {
                if let (Some(&e), Some(&n)) = (size.get(&a[1]), constant.get(&a[2])) {
                    size.insert(a[0], e * n);
                }
            }
            // OpTypeStruct
            30 => {
                if let Some(s) = a[1..].iter().map(|m| size.get(m).copied()).sum::<Option<u32>>() {
                    size.insert(a[0], s);
                }
            }
            // OpTypePointer
            32 if a[1] == WORKGROUP => drop(pointee.insert(a[0], a[2])),
            // OpConstant
            43 => drop(constant.insert(a[1], a[2])),
            // OpVariable
            59 if a[2] == WORKGROUP => {
                shared_bytes += size
                    .get(&pointee[&a[0]])
                    .unwrap_or_else(|| panic!("{name}: shared variable of unknown size (teach shader_limits its type)"));
            }
            _ => {}
        }
        i += len;
    }
    assert!(invocations > 0, "{name}: no constant local size");
    Limits {
        shared_bytes,
        invocations,
        uses_fp16,
    }
}

/// Whether a SPIR-V module name belongs to the set of pipelines gated on `has_fp16` in `Pipelines::create`.
fn is_fp16_gated(base: &str) -> bool {
    (base.starts_with("qmmt_") && !base.ends_with("_f32s"))
        || base.starts_with("qmmg_")
        || base.starts_with("qmv_p16_")
        || base.starts_with("attn_sparse")
        || base.starts_with("attention_prefill_cm")
        || base.ends_with("_f2")
        || base.ends_with("_p16")
}

#[test]
fn shader_limits() {
    let mut checked = 0;
    let mut seen = Vec::new();
    let mut errors = Vec::new();
    for entry in std::fs::read_dir(env!("OUT_DIR")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "spv") {
            continue;
        }
        let name = path.file_stem().unwrap().to_str().unwrap().to_string();
        let l = limits(&name, &std::fs::read(&path).unwrap());
        checked += 1;
        if l.invocations > 1024 {
            errors.push(format!("{name}: {} invocations per workgroup, NVIDIA allows 1024", l.invocations));
        }
        // The KV layout twins (_v4, _q4, _k4v2) are chosen together with their base build.
        let base = ["_v4", "_q4", "_k4v2"].iter().find_map(|s| name.strip_suffix(s)).unwrap_or(&name);
        if l.uses_fp16 && !is_fp16_gated(base) {
            errors.push(format!(
                "{name}: uses OpCapability Float16 but is not gated on `has_fp16` in Pipelines::create"
            ));
        }
        match OVER_32K.iter().find(|(n, _)| *n == base) {
            Some((n, max)) => {
                seen.push(*n);
                if l.shared_bytes > *max {
                    errors.push(format!(
                        "{name}: {} bytes of shared memory, its limit check says {max}",
                        l.shared_bytes
                    ));
                }
            }
            None if l.shared_bytes > 32 * 1024 => errors.push(format!(
                "{name}: {} bytes of shared memory. Devices may have only 32 KB (NVIDIA 48 KB): shrink it, or add a \
                 smaller build, pick it in Pipelines::create by `shared_max` and list this one in OVER_32K",
                l.shared_bytes
            )),
            None => {}
        }
    }
    assert!(checked > 100, "only {checked} shaders found");
    for (n, _) in OVER_32K {
        assert!(seen.contains(n), "OVER_32K lists {n}, which is not built");
    }
    assert!(errors.is_empty(), "\n{}", errors.join("\n"));
}
