//! `ocak shrink`: a smaller copy of a GGUF model, its large matrices re-quantized to Q3_K.

use crate::gguf::{raw_metadata, GgufError, GgufFile, TensorInfo};
use crate::quant::{dequantize_row, quantize_q3_k, GgmlType, QK_K};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Matrices worth shrinking: nearly all of a dense model. The key and value projections, embeddings, output head and
/// everything else keep their type: small, and quality depends on them more.
const SHRINK: [&str; 7] = [
    "attn_q.weight",
    "attn_gate.weight",
    "attn_output.weight",
    "attn_qkv.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// `general.file_type` of llama.cpp's "mostly Q3_K, small".
const FTYPE_Q3_K_S: u32 = 11;

/// Bytes of `t` as Q3_K, when it is one of the matrices to shrink and gets smaller.
fn shrunk_bytes(t: &TensorInfo) -> Option<u64> {
    let (_, rest) = t.name.strip_prefix("blk.")?.split_once('.')?;
    let whole = t.n_cols().is_multiple_of(QK_K) && t.n_dims == 2;
    if !SHRINK.contains(&rest) || !whole || !t.ty.dequant_supported() {
        return None;
    }
    let n = GgmlType::Q3K.row_bytes(t.n_cols())? as u64 * t.n_rows() as u64;
    (n < t.n_bytes).then_some(n)
}

/// `g`'s header as `shrink` would leave it (types, sizes, file length; no data), for memory estimates. `None` when
/// less than a twentieth would be saved.
pub fn shrunk_header(g: &GgufFile) -> Option<GgufFile> {
    let mut saved = 0;
    let tensors = g
        .tensors
        .iter()
        .map(|t| {
            let mut t = t.clone();
            if let Some(n) = shrunk_bytes(&t) {
                saved += t.n_bytes - n;
                t.n_bytes = n;
                t.ty = GgmlType::Q3K;
            }
            t
        })
        .collect();
    (saved > g.file_len() / 20).then(|| g.with_tensors(tensors, g.file_len().saturating_sub(saved)).ok())?
}

/// File name for the shrunk copy: the quantization at the end of the name replaced, else added.
pub fn output_name(src: &Path) -> PathBuf {
    let stem = match crate::split_name(src) {
        Some((prefix, _, _)) => prefix,
        None => src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
    };
    let is_quant = |s: &str| {
        let s = s.to_ascii_uppercase();
        let digit = |p: &str| s.strip_prefix(p).is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
        digit("Q") && s.contains('_') || digit("IQ") || matches!(s.as_str(), "F16" | "BF16" | "F32")
    };
    let base = match stem.rfind(['-', '.']) {
        Some(i) if i > 0 && is_quant(&stem[i + 1..]) => &stem[..i],
        _ => stem.as_str(),
    };
    src.with_file_name(format!("{base}-Q3_K_S.gguf"))
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Re-quantizes one matrix, rows spread over the CPU's threads.
fn convert(t: &TensorInfo, src: &[u8]) -> Result<Vec<u8>, GgufError> {
    let (k, rows) = (t.n_cols(), t.n_rows());
    let src_row = t.row_bytes();
    let dst_row = GgmlType::Q3K.row_bytes(k).unwrap_or(0);
    let mut dst = vec![0u8; dst_row * rows];
    const ROWS: usize = 16;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = std::sync::Mutex::new(dst.chunks_mut(dst_row * ROWS).zip(src.chunks(src_row * ROWS)));
    let finite = AtomicBool::new(true);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut row = vec![0f32; k];
                loop {
                    let Some((d, q)) = jobs.lock().unwrap().next() else { break };
                    for (d, q) in d.chunks_exact_mut(dst_row).zip(q.chunks_exact(src_row)) {
                        dequantize_row(t.ty, q, &mut row, k);
                        if row.iter().any(|v| !v.is_finite()) {
                            finite.store(false, Ordering::Relaxed);
                        }
                        quantize_q3_k(&row, d);
                    }
                }
            });
        }
    });
    if !finite.into_inner() {
        return Err(GgufError::Bad(format!("tensor {} has values that are not numbers", t.name)));
    }
    Ok(dst)
}

/// Writes the shrunk copy of the model at `src` to `dst` (via `dst` + `.partial`; an existing `dst` is an error).
/// `progress` gets the bytes read so far and in total.
pub fn shrink(src: &Path, dst: &Path, progress: &mut dyn FnMut(u64, u64)) -> Result<(), GgufError> {
    if dst.exists() {
        return Err(GgufError::Bad(format!("{} exists already", dst.display())));
    }
    let g = GgufFile::open_as_stored(src)?;
    let mut partial = dst.as_os_str().to_owned();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let done = write(&g, &partial, progress).and_then(|()| {
        // Reads back like any model before it gets its name.
        GgufFile::open_as_stored(&partial)?;
        Ok(std::fs::rename(&partial, dst)?)
    });
    if done.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    done
}

fn write(g: &GgufFile, path: &Path, progress: &mut dyn FnMut(u64, u64)) -> Result<(), GgufError> {
    let align = g.alignment;
    let pad = |n: u64| n.div_ceil(align) * align;
    // Metadata is copied byte for byte, except what no longer holds.
    let meta = raw_metadata(&g.path)?;
    let keep: Vec<_> = meta
        .iter()
        .filter(|(k, _)| !k.starts_with("split.") && k != "general.file_type")
        .collect();
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(g.tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(keep.len() as u64 + 1).to_le_bytes());
    for (k, v) in keep {
        put_str(&mut head, k);
        head.extend_from_slice(v);
    }
    put_str(&mut head, "general.file_type");
    head.extend_from_slice(&4u32.to_le_bytes());
    head.extend_from_slice(&FTYPE_Q3_K_S.to_le_bytes());
    let mut off = 0u64;
    let mut changed = 0;
    for t in &g.tensors {
        if t.ty.block().is_none() {
            return Err(GgufError::Bad(format!("tensor {} has the unknown type {}", t.name, t.ty.name())));
        }
        let (ty, n) = match shrunk_bytes(t) {
            Some(n) => {
                changed += 1;
                (GgmlType::Q3K, n)
            }
            None => (t.ty, t.n_bytes),
        };
        put_str(&mut head, &t.name);
        head.extend_from_slice(&t.n_dims.to_le_bytes());
        for d in &t.ne[..t.n_dims as usize] {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&ty.id().to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
        off = pad(off + n);
    }
    if changed == 0 {
        return Err(GgufError::Bad(
            "nothing to shrink: its matrices are at 3 bits or less already".into(),
        ));
    }
    head.resize(pad(head.len() as u64) as usize, 0);

    let mut out = BufWriter::with_capacity(8 << 20, std::fs::File::create(path)?);
    out.write_all(&head)?;
    let total: u64 = g.tensors.iter().map(|t| t.n_bytes).sum();
    let mut read = 0;
    let zeros = vec![0u8; align as usize];
    for t in &g.tensors {
        let src = g.tensor_data(t);
        let n = if shrunk_bytes(t).is_some() {
            let d = convert(t, src)?;
            out.write_all(&d)?;
            d.len()
        } else {
            out.write_all(src)?;
            src.len()
        } as u64;
        out.write_all(&zeros[..(pad(n) - n) as usize])?;
        read += t.n_bytes;
        progress(read, total);
    }
    out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_names() {
        for (a, b) in [
            ("m/Qwen3.8-27B-Q4_K_M.gguf", "m/Qwen3.8-27B-Q3_K_S.gguf"),
            ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-INT4-Q3_K_S.gguf"),
            ("a.IQ4_XS.gguf", "a-Q3_K_S.gguf"),
            ("a-BF16-00001-of-00003.gguf", "a-Q3_K_S.gguf"),
            ("Qwen3.gguf", "Qwen3-Q3_K_S.gguf"),
            ("some-model.gguf", "some-model-Q3_K_S.gguf"),
        ] {
            assert_eq!(output_name(Path::new(a)), PathBuf::from(b));
        }
    }

    /// A tiny model: a matrix to shrink, one that stays (attn_k), one with rows too short for Q3_K.
    #[test]
    fn shrinks_the_large_matrices_only() {
        let dir = std::env::temp_dir().join(format!("ocak-shrink-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, dst) = (dir.join("t-F32.gguf"), dir.join("t-Q3_K_S.gguf"));
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        put_str(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut b, "llama");
        put_str(&mut b, "general.file_type");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        // An array of i16, which `Value` would not keep as such.
        put_str(&mut b, "x.shorts");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&[1, 0, 255, 255]);
        let shapes = [
            ("blk.0.ffn_up.weight", 512u64, 40u64),
            ("blk.0.attn_k.weight", 256, 2),
            ("blk.1.ffn_up.weight", 96, 3),
        ];
        let mut off = 0u64;
        for (name, k, m) in shapes {
            put_str(&mut b, name);
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&k.to_le_bytes());
            b.extend_from_slice(&m.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            off += k * m * 4;
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        let val = |i: u64| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0;
        for i in 0..off / 4 {
            b.extend_from_slice(&val(i).to_le_bytes());
        }
        std::fs::write(&src, &b).unwrap();
        let mut last = (0, 1);
        shrink(&src, &dst, &mut |a, b| last = (a, b)).unwrap();
        assert_eq!(last.0, last.1);
        let (a, z) = (GgufFile::open(&src).unwrap(), GgufFile::open(&dst).unwrap());
        assert_eq!(z.get_u64("general.file_type"), Some(FTYPE_Q3_K_S as u64));
        assert_eq!(z.ints("x.shorts"), Some(&vec![1, -1]));
        let types: Vec<_> = z.tensors.iter().map(|t| t.ty).collect();
        assert_eq!(types, [GgmlType::Q3K, GgmlType::F32, GgmlType::F32]);
        for i in 1..3 {
            assert_eq!(a.tensor_data(&a.tensors[i]), z.tensor_data(&z.tensors[i]));
        }
        let (x, y) = (a.tensor_to_f32(&a.tensors[0]), z.tensor_to_f32(&z.tensors[0]));
        let err: f32 = x.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
        let sig: f32 = x.iter().map(|a| a * a).sum();
        assert!(err < sig * 0.05, "{}", err / sig);
        let est = shrunk_header(&a).unwrap();
        assert_eq!(est.tensors[0].n_bytes, z.tensors[0].n_bytes);
        assert!(shrunk_header(&z).is_none());
        assert!(shrink(&dst, &dir.join("again.gguf"), &mut |_, _| {}).is_err());
        assert!(!dir.join("again.gguf.partial").exists());
        assert!(shrink(&src, &dst, &mut |_, _| {}).is_err(), "must not overwrite");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
