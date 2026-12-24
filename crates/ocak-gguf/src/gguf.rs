use crate::quant::GgmlType;
use memmap2::{Mmap, MmapMut};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad GGUF: {0}")]
    Bad(String),
    /// The bytes end inside the header: a damaged file, or (`read_header`) not enough of it read yet.
    #[error("bad GGUF: truncated")]
    Truncated,
}

type R<T> = Result<T, GgufError>;

#[derive(Debug, Clone)]
pub enum ArrayValue {
    Strings(Vec<String>),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(ArrayValue),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I8(v) if *v >= 0 => *v as u64,
            Value::I16(v) if *v >= 0 => *v as u64,
            Value::I32(v) if *v >= 0 => *v as u64,
            Value::I64(v) if *v >= 0 => *v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            o => o.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
    pub fn display(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::Array(ArrayValue::Strings(v)) => format!("[{} strings]", v.len()),
            Value::Array(ArrayValue::Ints(v)) => format!("[{} ints]", v.len()),
            Value::Array(ArrayValue::Floats(v)) => format!("[{} floats]", v.len()),
            Value::Bool(b) => b.to_string(),
            Value::F32(v) => v.to_string(),
            Value::F64(v) => v.to_string(),
            o => o.as_u64().map(|v| v.to_string()).unwrap_or_else(|| format!("{o:?}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub ne: [u64; 4],
    pub n_dims: u32,
    pub ty: GgmlType,
    /// Offset relative to the data section.
    pub offset: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.ne.iter().product()
    }
    /// ne[0] is the contiguous dimension (columns / K).
    pub fn n_cols(&self) -> usize {
        self.ne[0] as usize
    }
    pub fn n_rows(&self) -> usize {
        (self.ne[1] * self.ne[2] * self.ne[3]) as usize
    }
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.n_cols()).unwrap_or(0)
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub kv: HashMap<String, Value>,
    pub kv_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    /// The file, or the parts of a split model (`name-00001-of-00003.gguf`, ...): tensor offsets run through all
    /// parts' data sections as one space, each part starting at an aligned `base`.
    shards: Vec<Shard>,
}

struct Shard {
    path: PathBuf,
    /// The whole file; a placeholder when only the header is known (`GgufFile::from_headers`).
    mmap: Mmap,
    file_len: u64,
    /// Where this part's data section starts in the file.
    data_offset: u64,
    /// Where it starts in the virtual data space of the whole model.
    base: u64,
}

/// One file's header, parsed.
struct Parsed {
    mmap: Mmap,
    file_len: u64,
    version: u32,
    alignment: u64,
    data_offset: u64,
    kv: HashMap<String, Value>,
    kv_order: Vec<String>,
    tensors: Vec<TensorInfo>,
}

/// `(prefix, part number, part count)` of a split model's file name (`prefix-00002-of-00004.gguf`, parts numbered
/// from 1), `None` for an ordinary file.
pub fn split_name(path: &Path) -> Option<(String, u32, u32)> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (head, count) = stem.rsplit_once("-of-")?;
    let (prefix, no) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(no) || !digits(count) || prefix.is_empty() {
        return None;
    }
    let (no, count) = (no.parse().ok()?, count.parse().ok()?);
    (no >= 1 && count >= 1 && no <= count).then(|| (prefix.to_string(), no, count))
}

/// All the files of the model at `path`: the parts of a split model when `path` is its first part, else just `path`.
pub fn model_files(path: &Path) -> Vec<PathBuf> {
    match split_name(path) {
        Some((prefix, 1, count)) if count > 1 => (1..=count)
            .map(|i| path.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
            .collect(),
        _ => vec![path.to_path_buf()],
    }
}

/// Fraction of a mapping resident in the page cache, sampled (see `GgufFile::resident_fraction`).
fn mapped_fraction(mmap: &Mmap) -> f64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sysconf has no preconditions.
        let page = match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
            p if p > 0 => p as usize,
            _ => 4096,
        };
        let pages = mmap.len() / page;
        if pages == 0 {
            return 0.0;
        }
        let samples = pages.min(256);
        let mut hit = 0usize;
        for i in 0..samples {
            let off = (i * pages / samples) * page;
            let mut v = 0u8;
            // SAFETY: page-aligned address inside the live mapping, one page, one result byte.
            let r = unsafe { libc::mincore(mmap.as_ptr().add(off) as *mut libc::c_void, page, &mut v) };
            if r == 0 && v & 1 != 0 {
                hit += 1;
            }
        }
        hit as f64 / samples as f64
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mmap;
        0.0
    }
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        if self.p.checked_add(n).is_none_or(|e| e > self.b.len()) {
            return Err(GgufError::Truncated);
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> R<String> {
        let n = self.u64()? as usize;
        if n > 256 << 20 {
            return Err(GgufError::Bad("string too long".into()));
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn scalar(&mut self, ty: u32) -> R<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return Err(GgufError::Bad(format!("unknown value type {t}"))),
        })
    }
    fn value(&mut self, ty: u32) -> R<Value> {
        if ty != 9 {
            return self.scalar(ty);
        }
        let et = self.u32()?;
        let n = self.u64()? as usize;
        let rem = self.b.len().saturating_sub(self.p);
        if n > 64_000_000 {
            return Err(GgufError::Bad("array too large".into()));
        }
        if n > rem {
            return Err(GgufError::Truncated);
        }
        Ok(Value::Array(match et {
            8 => ArrayValue::Strings((0..n).map(|_| self.string()).collect::<R<_>>()?),
            6 | 12 => ArrayValue::Floats((0..n).map(|_| self.scalar(et).map(|v| v.as_f64().unwrap())).collect::<R<_>>()?),
            9 => return Err(GgufError::Bad("nested arrays".into())),
            _ => ArrayValue::Ints(
                (0..n)
                    .map(|_| {
                        self.scalar(et).map(|v| match v {
                            Value::Bool(b) => b as i64,
                            Value::I8(x) => x as i64,
                            Value::I16(x) => x as i64,
                            Value::I32(x) => x as i64,
                            Value::I64(x) => x,
                            o => o.as_u64().unwrap_or(0) as i64,
                        })
                    })
                    .collect::<R<_>>()?,
            ),
        }))
    }
}

impl GgufFile {
    /// Opens a model file, or a split model through its first part (the other parts are found next to it).
    pub fn open(path: impl AsRef<Path>) -> R<Self> {
        let mut file = Self::open_as_stored(path)?;
        file.apply_arch_views();
        Ok(file)
    }

    /// `open` without the per-architecture views of fused tensors: the tensors exactly as the file has them.
    pub(crate) fn open_as_stored(path: impl AsRef<Path>) -> R<Self> {
        let path = path.as_ref().to_path_buf();
        let first = read_one(&path)?;
        let files = model_files(&path);
        if let Some((prefix, no, count)) = split_name(&path) {
            if no > 1 {
                return Err(GgufError::Bad(format!(
                    "this is part {no} of {count} of a split model: open the first part ({prefix}-00001-of-{count:05}.gguf)"
                )));
            }
        }
        let mut parts = vec![(path, first)];
        for (i, f) in files.into_iter().enumerate().skip(1) {
            let part = read_one(&f).map_err(|e| match e {
                GgufError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
                    GgufError::Bad(format!("part {} of the split model is missing: {}", i + 1, f.display()))
                }
                other => other,
            })?;
            parts.push((f, part));
        }
        Self::assemble(parts)
    }

    /// A model known only by its header (`read_header`), all parts of a split model in order. Metadata, tensor shapes
    /// and `file_len` are right, which is what planning a load needs; tensor data is empty.
    pub fn from_headers(parts: Vec<HeaderPart>) -> R<Self> {
        let mut file = Self::assemble(parts.into_iter().map(|p| (p.name, p.parsed)).collect())?;
        file.apply_arch_views();
        Ok(file)
    }

    /// This model's header with the tensors scaled to a `file_len`-byte file: a stand-in for another quantization of
    /// the same model, for estimates only.
    pub fn scaled(&self, file_len: u64) -> R<Self> {
        let ratio = file_len as f64 / self.file_len().max(1) as f64;
        let mut tensors = self.tensors.clone();
        for t in &mut tensors {
            t.n_bytes = (t.n_bytes as f64 * ratio) as u64;
        }
        self.with_tensors(tensors, file_len)
    }

    /// This model's header with other tensor types and sizes (same names and order), without data.
    pub(crate) fn with_tensors(&self, tensors: Vec<TensorInfo>, file_len: u64) -> R<Self> {
        Ok(Self {
            path: self.path.clone(),
            version: self.version,
            alignment: self.alignment,
            data_offset: self.data_offset,
            kv: self.kv.clone(),
            kv_order: self.kv_order.clone(),
            tensors,
            index: self.index.clone(),
            shards: vec![Shard {
                path: self.path.clone(),
                mmap: no_data()?,
                file_len,
                data_offset: self.data_offset,
                base: 0,
            }],
        })
    }

    fn assemble(parts: Vec<(PathBuf, Parsed)>) -> R<Self> {
        let n_parts = parts.len();
        let mut parts = parts.into_iter();
        let Some((path, first)) = parts.next() else {
            return Err(GgufError::Bad("no file".into()));
        };
        let alignment = first.alignment;
        let mut shards = vec![Shard {
            path: path.clone(),
            data_offset: first.data_offset,
            base: 0,
            mmap: first.mmap,
            file_len: first.file_len,
        }];
        let (version, data_offset) = (first.version, first.data_offset);
        let (kv, kv_order) = (first.kv, first.kv_order);
        let mut tensors = first.tensors;
        if n_parts > 1 {
            // llama.cpp numbers the parts from 0 in `split.no`; the first part also says how many tensors the whole has.
            let expect_count = kv.get("split.count").and_then(|v| v.as_u64());
            if expect_count != Some(n_parts as u64) {
                return Err(GgufError::Bad(format!(
                    "{}: split.count is {:?}, the file name says {n_parts}",
                    path.display(),
                    expect_count,
                )));
            }
            for (i, (f, part)) in parts.enumerate().map(|(i, p)| (i + 1, p)) {
                if part.kv.get("split.no").and_then(|v| v.as_u64()) != Some(i as u64)
                    || part.kv.get("split.count").and_then(|v| v.as_u64()) != Some(n_parts as u64)
                {
                    return Err(GgufError::Bad(format!("{}: not part {} of {}", f.display(), i + 1, n_parts)));
                }
                if part.version != version || part.alignment != alignment {
                    return Err(GgufError::Bad(format!("{}: format differs from the first part", f.display())));
                }
                let prev = shards.last().unwrap();
                let prev_len = prev.file_len.saturating_sub(prev.data_offset);
                let base = (prev.base + prev_len).div_ceil(alignment) * alignment;
                tensors.extend(part.tensors.into_iter().map(|mut t| {
                    t.offset += base;
                    t
                }));
                shards.push(Shard {
                    path: f,
                    mmap: part.mmap,
                    file_len: part.file_len,
                    data_offset: part.data_offset,
                    base,
                });
            }
            if let Some(n) = kv.get("split.tensors.count").and_then(|v| v.as_u64()) {
                if n != tensors.len() as u64 {
                    return Err(GgufError::Bad(format!(
                        "the split model has {} tensors, the first part says {n}",
                        tensors.len()
                    )));
                }
            }
        }
        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            if index.insert(t.name.clone(), i).is_some() {
                return Err(GgufError::Bad(format!("duplicate tensor name {}", t.name)));
            }
        }
        Ok(Self {
            path,
            version,
            alignment,
            data_offset,
            kv,
            kv_order,
            tensors,
            index,
            shards,
        })
    }
}

/// A file's metadata as stored: each key with its value's bytes, type tag included.
pub(crate) fn raw_metadata(path: &Path) -> R<Vec<(String, Vec<u8>)>> {
    let mmap = unsafe { Mmap::map(&File::open(path)?)? };
    let mut c = Cur { b: &mmap, p: 16 }; // after magic, version and tensor count, which `open` has checked
    (0..c.u64()?)
        .map(|_| {
            let k = c.string()?;
            let start = c.p;
            let ty = c.u32()?;
            c.value(ty)?;
            Ok((k, mmap[start..c.p].to_vec()))
        })
        .collect()
}

/// Parses one GGUF file's header and checks every tensor lies inside it.
fn read_one(path: &Path) -> R<Parsed> {
    {
        let path = path.to_path_buf();
        // Model paths can come from API callers: refuse FIFOs / devices (open would block or the
        // mapping would be meaningless) before opening.
        let file = File::open(&path)?;
        // Checked on the opened handle (not the path) so the file cannot be swapped in between.
        if !file.metadata()?.is_file() {
            return Err(GgufError::Bad("not a regular file".into()));
        }
        let mmap = unsafe { Mmap::map(&file)? };
        let mut p = parse_header(&mmap, mmap.len() as u64)?;
        p.mmap = mmap;
        Ok(p)
    }
}

/// An empty mapping for files whose data is not here.
fn no_data() -> R<Mmap> {
    Ok(MmapMut::map_anon(1)?.make_read_only()?)
}

/// The header of one GGUF file whose data is elsewhere (see `read_header`).
pub struct HeaderPart {
    name: PathBuf,
    parsed: Parsed,
}

/// Longest header `read_header` reads (tokenizers of 250k tokens take about 10 MiB).
pub const MAX_HEADER_BYTES: usize = 128 << 20;

/// Reads the header of a `file_len`-byte GGUF file called `name` from the start of `r`, no further than needed (rounded
/// up to a power of two): for remote files, without downloading the weights.
pub fn read_header(name: impl Into<PathBuf>, file_len: u64, r: &mut dyn std::io::Read) -> R<HeaderPart> {
    use std::io::Read;
    let mut buf = Vec::new();
    let mut want = 1usize << 20;
    loop {
        let more = (want - buf.len()) as u64;
        let ended = r.take(more).read_to_end(&mut buf)? < more as usize;
        match parse_header(&buf, file_len) {
            Ok(parsed) => return Ok(HeaderPart { name: name.into(), parsed }),
            Err(GgufError::Truncated) if !ended && want < MAX_HEADER_BYTES => want *= 2,
            Err(e) => return Err(e),
        }
    }
}

/// Parses the header at the start of `b`, the first bytes (or all) of a `file_len`-byte file.
fn parse_header(b: &[u8], file_len: u64) -> R<Parsed> {
    {
        let mut c = Cur { b, p: 0 };
        if c.take(4)? != b"GGUF" {
            return Err(GgufError::Bad("magic".into()));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::Bad(format!("version {version}")));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;
        let rem = file_len.saturating_sub(c.p as u64);
        if n_tensors > 1_000_000 || n_kv > 1_000_000 || n_tensors as u64 > rem || n_kv as u64 > rem {
            return Err(GgufError::Bad("counts".into()));
        }
        let mut kv = HashMap::new();
        let mut kv_order = Vec::new();
        // Array elements decode into up to ~24x their file size (String / i64 per element), so a
        // small hostile file could otherwise claim gigabytes: cap the total across all keys
        // (real vocabularies are ~250k tokens + merges).
        let mut array_elems = 0usize;
        for _ in 0..n_kv {
            let k = c.string()?;
            let t = c.u32()?;
            let v = c.value(t)?;
            if let Value::Array(a) = &v {
                array_elems += match a {
                    ArrayValue::Strings(x) => x.len(),
                    ArrayValue::Floats(x) => x.len(),
                    ArrayValue::Ints(x) => x.len(),
                };
                if array_elems > 64_000_000 {
                    return Err(GgufError::Bad("metadata arrays too large".into()));
                }
            }
            kv_order.push(k.clone());
            if kv.insert(k.clone(), v).is_some() {
                // ggml rejects these too: which value wins would depend on the reader.
                return Err(GgufError::Bad(format!("duplicate metadata key {k}")));
            }
        }
        let alignment = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32);
        if !alignment.is_power_of_two() {
            return Err(GgufError::Bad(format!("general.alignment {alignment} is not a power of two")));
        }
        let mut tensors = Vec::with_capacity(n_tensors.min(16_384));
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims == 0 || n_dims > 4 {
                return Err(GgufError::Bad(format!("n_dims {n_dims}")));
            }
            let mut ne = [1u64; 4];
            for d in 0..n_dims as usize {
                ne[d] = c.u64()?;
            }
            let ty = GgmlType::from_u32(c.u32()?);
            let offset = c.u64()?;
            let mut n_elems: u64 = 1;
            if ne.contains(&0) {
                return Err(GgufError::Bad(format!("tensor {name} has a zero dimension")));
            }
            for &dim in &ne {
                n_elems = n_elems
                    .checked_mul(dim)
                    .ok_or_else(|| GgufError::Bad(format!("tensor {name} dims overflow")))?;
            }
            if offset % alignment != 0 {
                return Err(GgufError::Bad(format!("tensor {name} offset {offset} not aligned to {alignment}")));
            }
            let n_bytes = match ty.block() {
                Some((be, bb)) => {
                    // Rows are whole blocks: otherwise the byte size (and row_bytes) would
                    // silently truncate and kernels would read past the tensor.
                    if ne[0] % be as u64 != 0 {
                        return Err(GgufError::Bad(format!(
                            "tensor {name}: row length {} is not a multiple of the {be}-element block",
                            ne[0]
                        )));
                    }
                    let blocks = n_elems / be as u64;
                    blocks
                        .checked_mul(bb as u64)
                        .ok_or_else(|| GgufError::Bad(format!("tensor {name} byte size overflow")))?
                }
                None => 0,
            };
            tensors.push(TensorInfo {
                name,
                ne,
                n_dims,
                ty,
                offset,
                n_bytes,
            });
        }
        let data_offset = (c.p as u64)
            .checked_add(alignment - 1)
            .and_then(|v| (v / alignment).checked_mul(alignment))
            .ok_or_else(|| GgufError::Bad("data_offset overflow".into()))?;
        for t in &tensors {
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|v| v.checked_add(t.n_bytes))
                .ok_or_else(|| GgufError::Bad(format!("tensor {} offset overflow", t.name)))?;
            if end > file_len {
                return Err(GgufError::Bad(format!("tensor {} out of bounds", t.name)));
            }
        }
        Ok(Parsed {
            mmap: no_data()?,
            file_len,
            version,
            alignment,
            data_offset,
            kv,
            kv_order,
            tensors,
        })
    }
}

/// Rows `row0..row0 + rows` of the matrix `t` as a tensor of their own (quantized rows are independent).
fn row_view(t: &TensorInfo, name: String, row0: u64, rows: u64) -> TensorInfo {
    let rb = t.row_bytes() as u64;
    TensorInfo {
        name,
        ne: [t.ne[0], rows, 1, 1],
        n_dims: 2,
        ty: t.ty,
        offset: t.offset + row0 * rb,
        n_bytes: rows * rb,
    }
}

impl GgufFile {
    fn rebuild_index(&mut self) {
        self.index = self.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
    }

    /// Gated DeltaNet layers may store `attn_qkv` and `attn_gate` as one `attn_qkv_gate` tensor, and `ssm_beta` and
    /// `ssm_alpha` as one `ssm_beta_alpha` (SenseNova Loop): exposed as row-range views under the separate names,
    /// which the generic executors read. Qwen4 has both tensors too, but its executor reads them whole.
    fn split_deltanet_views(&mut self) {
        if !matches!(self.architecture(), Some("qwen35" | "qwen35moe" | "sensenova_loop")) {
            return;
        }
        let heads = self.arch_u64("ssm.time_step_rank").unwrap_or(0);
        let v_rows = heads.saturating_mul(self.arch_u64("ssm.state_size").unwrap_or(0));
        let mut out = Vec::with_capacity(self.tensors.len() + 64);
        for t in &self.tensors {
            let (blk, [a, b], rows1) = match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                Some((i, "attn_qkv_gate.weight")) => (i, ["attn_qkv", "attn_gate"], v_rows),
                Some((i, "ssm_beta_alpha.weight")) => (i, ["ssm_beta", "ssm_alpha"], heads),
                _ => {
                    out.push(t.clone());
                    continue;
                }
            };
            if rows1 == 0 || t.ne[1] <= rows1 || t.ne[2] != 1 || t.ne[3] != 1 || t.row_bytes() == 0 {
                out.push(t.clone());
                continue;
            }
            let rows0 = t.ne[1] - rows1;
            out.push(row_view(t, format!("blk.{blk}.{a}.weight"), 0, rows0));
            out.push(row_view(t, format!("blk.{blk}.{b}.weight"), rows0, rows1));
        }
        if out.len() != self.tensors.len() {
            self.tensors = out;
            self.rebuild_index();
        }
    }

    /// Phi-3 and Spark X2.5 store fused `attn_qkv` (q, k, v rows stacked), Phi-3 also `ffn_up` (gate rows then up rows).
    /// Quantized rows are independent, so each fused tensor is exposed as separate row-range views
    /// under the llama tensor names and the rest of the engine sees a plain llama layout.
    /// LongRoPE: `rope_factors_short` is published as `rope_freqs.weight` (see `select_longrope`).
    fn apply_arch_views(&mut self) {
        self.split_deltanet_views();
        if !matches!(self.architecture(), Some("phi3" | "spark2_5")) {
            return;
        }
        let n_head = self.arch_u64("attention.head_count").unwrap_or(0);
        let n_kv = self.arch_u64("attention.head_count_kv").unwrap_or(n_head);
        let n_embd = self.arch_u64("embedding_length").unwrap_or(0);
        if n_head == 0 || n_embd == 0 {
            return;
        }
        let hd = self.arch_u64("attention.key_length").unwrap_or(n_embd / n_head);
        // Untrusted metadata: bail out (leave the tensors unsplit) instead of overflowing.
        let (Some(q_rows), Some(kv_rows)) = (n_head.checked_mul(hd), n_kv.checked_mul(hd)) else {
            return;
        };
        let Some(qkv_rows) = kv_rows.checked_mul(2).and_then(|r| r.checked_add(q_rows)) else {
            return;
        };
        let ffn_len = self.arch_u64("feed_forward_length");
        let has_gate: std::collections::HashSet<String> = self
            .tensors
            .iter()
            .filter_map(|t| t.name.strip_prefix("blk.")?.split_once('.'))
            .filter(|(_, rest)| *rest == "ffn_gate.weight")
            .map(|(i, _)| i.to_string())
            .collect();
        let mut out = Vec::with_capacity(self.tensors.len() + 8);
        for t in &self.tensors {
            let blk = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
            match blk {
                Some((i, "attn_qkv.weight")) if t.ne[1] == qkv_rows && t.ne[2] == 1 && t.ne[3] == 1 && t.row_bytes() > 0 => {
                    out.push(row_view(t, format!("blk.{i}.attn_q.weight"), 0, q_rows));
                    out.push(row_view(t, format!("blk.{i}.attn_k.weight"), q_rows, kv_rows));
                    out.push(row_view(t, format!("blk.{i}.attn_v.weight"), q_rows + kv_rows, kv_rows));
                }
                Some((i, "ffn_up.weight"))
                    if t.ne[1] % 2 == 0
                        && t.ne[2] == 1
                        && t.ne[3] == 1
                        && t.row_bytes() > 0
                        && !has_gate.contains(i)
                        && ffn_len.is_none_or(|f| t.ne[1] == f.saturating_mul(2)) =>
                {
                    let half = t.ne[1] / 2;
                    // ggml_swiglu: silu(first half) * second half.
                    out.push(row_view(t, format!("blk.{i}.ffn_gate.weight"), 0, half));
                    out.push(row_view(t, format!("blk.{i}.ffn_up.weight"), half, half));
                }
                _ => out.push(t.clone()),
            }
        }
        self.tensors = out;
        if let Some(t) = self.tensors.iter_mut().find(|t| t.name == "rope_factors_short.weight") {
            t.name = "rope_freqs.weight".into();
        }
        self.rebuild_index();
    }

    /// Phi-3 LongRoPE: use the long factor set (contexts beyond `original_context_length`) as
    /// `rope_freqs.weight`. A no-op for other architectures or files without both sets.
    pub fn select_longrope(&mut self) {
        self.set_longrope(true);
    }

    /// Phi-3 LongRoPE: publish the long (`true`) or short factor set as `rope_freqs.weight`; the other set keeps its
    /// own name. Reversible, so the choice can follow the context size actually used.
    pub fn set_longrope(&mut self, long: bool) {
        if self.architecture() != Some("phi3") {
            return;
        }
        let (want, other) = if long {
            ("rope_factors_long.weight", "rope_factors_short.weight")
        } else {
            ("rope_factors_short.weight", "rope_factors_long.weight")
        };
        if !self.index.contains_key(want) {
            return; // that set is already published (or the file has no LongRoPE sets)
        }
        for t in &mut self.tensors {
            if t.name == "rope_freqs.weight" {
                t.name = other.into();
            } else if t.name == want {
                t.name = "rope_freqs.weight".into();
            }
        }
        self.rebuild_index();
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// A tensor's bytes; empty when only the header is known (`from_headers`).
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        // The part holding the tensor: the last one starting at or before its offset.
        let sh = &self.shards[self.shards.partition_point(|sh| sh.base <= t.offset).saturating_sub(1)];
        if sh.mmap.len() as u64 != sh.file_len {
            return &[];
        }
        let s = (sh.data_offset + t.offset - sh.base) as usize;
        &sh.mmap[s..s + t.n_bytes as usize]
    }

    /// Size of the model on disk: all the parts of a split model.
    pub fn file_len(&self) -> u64 {
        self.shards.iter().map(|sh| sh.file_len).sum()
    }

    /// Estimated fraction of the mapped file resident in the page cache (mincore on 256 evenly
    /// spaced pages; a full scan of a 10 GB mapping costs tens of ms). 0 when unknown. For a split model, the
    /// parts' fractions weighted by their sizes.
    pub fn resident_fraction(&self) -> f64 {
        let total: u64 = self.shards.iter().map(|sh| sh.mmap.len() as u64).sum();
        if total == 0 {
            return 0.0;
        }
        self.shards
            .iter()
            .map(|sh| mapped_fraction(&sh.mmap) * sh.mmap.len() as f64)
            .sum::<f64>()
            / total as f64
    }

    /// Pull the tensor data into the page cache on a background thread with large sequential
    /// reads (in file order), so a cold load's uploads hit the page cache instead of faulting
    /// the mmap in small pieces. posix_fadvise(WILLNEED) did not help (5.5 s either way).
    pub fn prefetch_background(&self) {
        if self.resident_fraction() > 0.9 {
            return; // already cached: reading it again only competes for memory bandwidth (~110 ms)
        }
        let parts: Vec<(PathBuf, u64, u64)> = self
            .shards
            .iter()
            .map(|sh| (sh.path.clone(), sh.data_offset, sh.mmap.len() as u64))
            .collect();
        std::thread::spawn(move || {
            use std::io::{Read, Seek, SeekFrom};
            let mut buf = vec![0u8; 16 << 20];
            for (path, start, end) in parts {
                let Ok(mut f) = File::open(&path) else { return };
                if f.seek(SeekFrom::Start(start)).is_err() {
                    return;
                }
                let mut left = end.saturating_sub(start);
                while left > 0 {
                    let n = (left as usize).min(buf.len());
                    match f.read(&mut buf[..n]) {
                        Ok(0) | Err(_) => return,
                        Ok(r) => left -= r as u64,
                    }
                }
            }
        });
    }

    /// Unmaps the tensor pages from this process (`MADV_DONTNEED` on Unix). After the weights were copied to the GPU, on
    /// unified memory: the pages stay in the system's page cache, but nothing here holds them, so it can drop them first
    /// when RAM gets short. A later access maps them again (from disk if they were dropped).
    pub fn unmap_pages(&self) {
        #[cfg(unix)]
        for sh in &self.shards {
            let start = sh.data_offset as usize;
            if sh.mmap.len() > start {
                let _ = unsafe {
                    sh.mmap
                        .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, sh.mmap.len() - start)
                };
            }
        }
    }

    pub fn get_str(&self, k: &str) -> Option<&str> {
        self.kv.get(k).and_then(|v| v.as_str())
    }
    pub fn get_u64(&self, k: &str) -> Option<u64> {
        self.kv.get(k).and_then(|v| v.as_u64())
    }
    pub fn get_f64(&self, k: &str) -> Option<f64> {
        self.kv.get(k).and_then(|v| v.as_f64())
    }
    pub fn get_bool(&self, k: &str) -> Option<bool> {
        self.kv.get(k).and_then(|v| v.as_bool())
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// Looks up `<arch>.<suffix>`.
    pub fn arch_u64(&self, suffix: &str) -> Option<u64> {
        let a = self.architecture()?;
        self.get_u64(&format!("{a}.{suffix}"))
    }
    pub fn arch_str(&self, suffix: &str) -> Option<&str> {
        let a = self.architecture()?;
        self.get_str(&format!("{a}.{suffix}"))
    }
    pub fn arch_f64(&self, suffix: &str) -> Option<f64> {
        let a = self.architecture()?;
        self.get_f64(&format!("{a}.{suffix}"))
    }

    pub fn strings(&self, k: &str) -> Option<&Vec<String>> {
        match self.kv.get(k) {
            Some(Value::Array(ArrayValue::Strings(v))) => Some(v),
            _ => None,
        }
    }
    pub fn ints(&self, k: &str) -> Option<&Vec<i64>> {
        match self.kv.get(k) {
            Some(Value::Array(ArrayValue::Ints(v))) => Some(v),
            _ => None,
        }
    }
    pub fn floats(&self, k: &str) -> Option<&Vec<f64>> {
        match self.kv.get(k) {
            Some(Value::Array(ArrayValue::Floats(v))) => Some(v),
            _ => None,
        }
    }

    /// Dequantizes a full tensor to f32 (reference path; used for embeddings, norms and tests).
    /// Dequantizes a whole tensor. Types the dequantizer cannot handle (unknown ids, MXFP4, ...)
    /// are refused before anything is allocated: their byte size was never checked against the
    /// file (it is 0), so a crafted shape would otherwise request an arbitrarily large buffer and
    /// abort the process instead of failing the model load.
    pub fn tensor_to_f32(&self, t: &TensorInfo) -> Vec<f32> {
        self.try_tensor_to_f32(t).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible `tensor_to_f32`: unsupported types and truncated tensor data are errors, not panics.
    pub fn try_tensor_to_f32(&self, t: &TensorInfo) -> Result<Vec<f32>, GgufError> {
        if !t.ty.dequant_supported() {
            return Err(GgufError::Bad(format!(
                "tensor {}: type {} is not supported by the dequantizer",
                t.name,
                t.ty.name()
            )));
        }
        let n = t.n_elems() as usize;
        let need =
            t.ty.row_bytes(n)
                .ok_or_else(|| GgufError::Bad(format!("tensor {}: element count {n} is not block aligned", t.name)))?;
        let data = self.tensor_data(t);
        if data.len() < need {
            return Err(GgufError::Bad(format!("tensor {}: data is truncated", t.name)));
        }
        let mut out = vec![0f32; n];
        crate::quant::dequantize_row(t.ty, data, &mut out, n);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_minimal_synthetic_file() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&3u64.to_le_bytes()); // kv
        push_str(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, "llama");
        push_str(&mut b, "llama.block_count");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&22u32.to_le_bytes());
        push_str(&mut b, "tokenizer.ggml.tokens");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut b, "a");
        push_str(&mut b, "b");
        push_str(&mut b, "w");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..8 {
            b.extend_from_slice(&(i as f32).to_le_bytes());
        }
        let p = std::env::temp_dir().join(format!("ocak-gguf-test-{}.gguf", std::process::id()));
        std::fs::File::create(&p).unwrap().write_all(&b).unwrap();
        let g = GgufFile::open(&p).unwrap();
        assert_eq!(g.architecture(), Some("llama"));
        assert_eq!(g.arch_u64("block_count"), Some(22));
        assert_eq!(g.strings("tokenizer.ggml.tokens").unwrap().len(), 2);
        let t = g.tensor("w").unwrap();
        assert_eq!((t.n_cols(), t.n_rows(), t.row_bytes()), (4, 2, 16));
        assert_eq!(g.tensor_to_f32(t)[7], 7.0);
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn fused_deltanet_tensors_split_only_for_generic_executors() {
        let file = |arch: &str| {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes()); // tensors
            b.extend_from_slice(&2u64.to_le_bytes()); // kv
            push_str(&mut b, "general.architecture");
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut b, arch);
            push_str(&mut b, &format!("{arch}.ssm.time_step_rank"));
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            push_str(&mut b, "blk.0.ssm_beta_alpha.weight");
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&4u64.to_le_bytes());
            b.extend_from_slice(&2u64.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&0u64.to_le_bytes());
            b.resize(b.len().next_multiple_of(32) + 32, 0);
            let p = std::env::temp_dir().join(format!("ocak-gguf-fused-{arch}-{}.gguf", std::process::id()));
            std::fs::write(&p, &b).unwrap();
            let g = GgufFile::open(&p).unwrap();
            let _ = std::fs::remove_file(p);
            let mut names: Vec<String> = g.tensors.iter().map(|t| t.name.clone()).collect();
            names.sort();
            names
        };
        assert_eq!(file("sensenova_loop"), ["blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"]);
        // Its executor reads the fused tensors.
        assert_eq!(file("qwen4exp"), ["blk.0.ssm_beta_alpha.weight"]);
    }

    /// A file with `n_tok` tokens and one 8-element F32 tensor "w".
    fn synthetic(n_tok: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut b, "tokenizer.ggml.tokens");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&n_tok.to_le_bytes());
        for i in 0..n_tok {
            push_str(&mut b, &format!("token{i}"));
        }
        push_str(&mut b, "w");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&8u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 32, 0);
        b
    }

    #[test]
    fn header_only_reads_as_little_as_it_needs() {
        // About 3.5 MiB of tokens: the first reads end inside the array and must ask for more, not fail.
        let mut b = synthetic(200_000);
        let full = b.len() as u64 + (64 << 20);
        b.resize(full as usize, 0);
        let mut r = std::io::Cursor::new(&b);
        let h = read_header("m.gguf", full, &mut r).unwrap();
        assert!(r.position() <= 4 << 20, "read {} bytes", r.position());
        let g = GgufFile::from_headers(vec![h]).unwrap();
        assert_eq!((g.file_len(), g.strings("tokenizer.ggml.tokens").unwrap().len()), (full, 200_000));
        let t = g.tensor("w").unwrap();
        assert_eq!(t.n_bytes, 32);
        assert!(
            g.tensor_data(t).is_empty() && g.try_tensor_to_f32(t).is_err(),
            "no data, and no panic"
        );
        let half = g.scaled(full / 2).unwrap();
        assert_eq!((half.file_len(), half.tensor("w").unwrap().n_bytes), (full / 2, 16));
    }

    #[test]
    fn header_only_rejects_short_and_foreign_input() {
        let b = synthetic(10);
        let read = |b: &[u8], len: u64| read_header("m.gguf", len, &mut std::io::Cursor::new(b)).err();
        assert!(matches!(read(&b[..60], b.len() as u64), Some(GgufError::Truncated)));
        assert!(matches!(read(b"<!doctype html><html>", 21), Some(GgufError::Bad(_))));
        assert!(
            matches!(read(&b, b.len() as u64 - 8), Some(GgufError::Bad(_))),
            "tensor past the end of the file"
        );
        assert!(GgufFile::from_headers(Vec::new()).is_err());
    }

    #[test]
    fn rejects_bad_magic() {
        let p = std::env::temp_dir().join(format!("ocak-gguf-bad-{}.gguf", std::process::id()));
        std::fs::write(&p, b"NOPE0000000000000000").unwrap();
        assert!(GgufFile::open(&p).is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn rejects_overflowing_tensor_sizes() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        b.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
        push_str(&mut b, "evil");
        b.extend_from_slice(&2u32.to_le_bytes()); // 2 dims
        b.extend_from_slice(&(1u64 << 40).to_le_bytes());
        b.extend_from_slice(&(1u64 << 40).to_le_bytes()); // product overflows u64
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
        let p = std::env::temp_dir().join(format!("ocak-gguf-ovf-{}.gguf", std::process::id()));
        std::fs::File::create(&p).unwrap().write_all(&b).unwrap();
        assert!(matches!(GgufFile::open(&p), Err(GgufError::Bad(_))));
        let _ = std::fs::remove_file(p);
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    fn header(n_tensors: u64, n_kv: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&n_tensors.to_le_bytes());
        b.extend_from_slice(&n_kv.to_le_bytes());
        b
    }

    fn tensor(b: &mut Vec<u8>, name: &str, ne0: u64, ty: u32, offset: u64) {
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&ne0.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&offset.to_le_bytes());
    }

    fn open_bytes(tag: &str, b: &[u8]) -> R<GgufFile> {
        let p = std::env::temp_dir().join(format!("ocak-gguf-{tag}-{}.gguf", std::process::id()));
        std::fs::write(&p, b).unwrap();
        let r = GgufFile::open(&p);
        std::fs::remove_file(&p).ok();
        r
    }

    #[test]
    fn rejects_partial_blocks_unaligned_offsets_and_non_files() {
        // Q4_0 (type 2, 32-element blocks): 33 columns is not a whole number of blocks.
        let mut b = header(1, 0);
        tensor(&mut b, "t", 33, 2, 0);
        b.resize(b.len() + 4096, 0);
        assert!(open_bytes("partial", &b).is_err());
        // Offset not aligned to the default 32 bytes.
        let mut b = header(1, 0);
        tensor(&mut b, "t", 32, 2, 7);
        b.resize(b.len() + 4096, 0);
        assert!(open_bytes("unaligned", &b).is_err());
        // A well-formed file still opens.
        let mut b = header(1, 0);
        tensor(&mut b, "t", 32, 2, 0);
        b.resize(b.len() + 4096, 0);
        assert!(open_bytes("ok", &b).is_ok());
        // Directories (and FIFOs / devices) are refused before open.
        assert!(GgufFile::open(std::env::temp_dir()).is_err());
    }

    #[test]
    fn unknown_type_with_huge_shape_fails_without_allocating() {
        // Type id 200 (unknown): byte size 0, so the shape is unchecked; 2^40 elements.
        let mut b = header(1, 0);
        tensor(&mut b, "t", 1u64 << 40, 200, 0);
        b.resize(b.len() + 4096, 0);
        let g = open_bytes("unknown", &b).expect("unknown types still parse (bridge models)");
        let t = g.tensor("t").unwrap().clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.tensor_to_f32(&t)));
        assert!(r.is_err(), "must refuse, not allocate 4 TiB");
    }

    fn push_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    /// A GGUF with the given u16 / string metadata and F32 tensors (name, values), data aligned to 32.
    fn gguf_with(strs: &[(&str, &str)], u16s: &[(&str, u16)], tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&((strs.len() + u16s.len()) as u64).to_le_bytes());
        for (k, v) in strs {
            push_str(&mut b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut b, v);
        }
        for (k, v) in u16s {
            push_str(&mut b, k);
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        let mut off = 0u64;
        for (name, vals) in tensors {
            push_str(&mut b, name);
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&off.to_le_bytes());
            off += (vals.len() as u64 * 4).div_ceil(32) * 32;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for (_, vals) in tensors {
            let start = b.len();
            for v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            while (b.len() - start) % 32 != 0 {
                b.push(0);
            }
        }
        b
    }

    fn floats(g: &GgufFile, name: &str) -> Vec<f32> {
        g.tensor_to_f32(g.tensor(name).unwrap())
    }

    #[test]
    fn split_model_reads_through_all_parts() {
        let dir = std::env::temp_dir().join(format!("ocak-gguf-split-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let part = |n: u32| dir.join(format!("m-{n:05}-of-00003.gguf"));
        std::fs::write(
            part(1),
            gguf_with(
                &[("general.architecture", "llama")],
                &[("split.no", 0), ("split.count", 3)],
                &[("a", vec![1.0; 8])],
            ),
        )
        .unwrap();
        std::fs::write(
            part(2),
            gguf_with(
                &[],
                &[("split.no", 1), ("split.count", 3)],
                &[("b", (0..40).map(|i| i as f32).collect()), ("c", vec![7.0; 3])],
            ),
        )
        .unwrap();
        std::fs::write(
            part(3),
            gguf_with(&[], &[("split.no", 2), ("split.count", 3)], &[("d", vec![-2.0; 5])]),
        )
        .unwrap();

        let g = GgufFile::open(part(1)).unwrap();
        assert_eq!(g.tensors.len(), 4);
        assert_eq!(floats(&g, "a"), vec![1.0; 8]);
        assert_eq!(floats(&g, "b"), (0..40).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(floats(&g, "c"), vec![7.0; 3]);
        assert_eq!(floats(&g, "d"), vec![-2.0; 5]);
        assert_eq!(
            g.file_len(),
            (1..=3).map(|n| std::fs::metadata(part(n)).unwrap().len()).sum::<u64>()
        );
        assert_eq!(g.architecture(), Some("llama"));
        assert_eq!(model_files(&part(1)), vec![part(1), part(2), part(3)]);
        assert_eq!(model_files(&part(2)), vec![part(2)]);
        assert_eq!(split_name(&part(2)), Some(("m".into(), 2, 3)));
        assert_eq!(split_name(Path::new("model-Q4_K_M.gguf")), None);
        assert_eq!(split_name(Path::new("x-1-of-3.gguf")), None);

        // Part 2 alone is no model; a missing or mismatched part is named.
        let e = GgufFile::open(part(2)).err().unwrap().to_string();
        assert!(e.contains("part 2 of 3") && e.contains("m-00001-of-00003.gguf"), "{e}");
        std::fs::rename(part(3), dir.join("away.gguf")).unwrap();
        let e = GgufFile::open(part(1)).err().unwrap().to_string();
        assert!(e.contains("part 3") && e.contains("missing"), "{e}");
        std::fs::write(
            part(3),
            gguf_with(&[], &[("split.no", 0), ("split.count", 3)], &[("d", vec![0.0; 2])]),
        )
        .unwrap();
        let e = GgufFile::open(part(1)).err().unwrap().to_string();
        assert!(e.contains("not part 3 of 3"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real split (`OCAK_SPLIT_CHECK=whole.gguf,first-part.gguf`) has the original's tensors, byte for byte.
    #[test]
    #[ignore = "needs OCAK_SPLIT_CHECK"]
    fn real_split_matches_the_whole_file() {
        let Ok(spec) = std::env::var("OCAK_SPLIT_CHECK") else { return };
        let (whole, first) = spec.split_once(',').unwrap();
        let (a, b) = (GgufFile::open(whole).unwrap(), GgufFile::open(first).unwrap());
        assert_eq!(a.tensors.len(), b.tensors.len());
        for t in &a.tensors {
            let u = b.tensor(&t.name).unwrap_or_else(|| panic!("{} missing", t.name));
            assert_eq!((t.ne, t.n_bytes), (u.ne, u.n_bytes), "{}", t.name);
            assert!(a.tensor_data(t) == b.tensor_data(u), "{} differs", t.name);
        }
        assert_eq!(a.get_str("general.architecture"), b.get_str("general.architecture"));
        eprintln!("{} tensors identical across {} bytes", a.tensors.len(), b.file_len());
    }
}
