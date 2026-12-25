//! Small reader for safetensors files: the drafting parts that model makers publish beside their weights.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(crate) struct Safetensors {
    file: File,
    size: u64,
    /// Where the tensor data starts.
    base: u64,
    header: serde_json::Value,
}

/// A matrix with its values as `f32`, row by row.
pub(crate) struct Matrix {
    pub rows: usize,
    pub cols: usize,
    raw: Vec<u8>,
    bf16: bool,
}

impl Matrix {
    pub fn at(&self, row: usize, col: usize) -> f32 {
        let i = row * self.cols + col;
        if self.bf16 {
            f32::from_bits((u16::from_le_bytes([self.raw[2 * i], self.raw[2 * i + 1]]) as u32) << 16)
        } else {
            f32::from_le_bytes([self.raw[4 * i], self.raw[4 * i + 1], self.raw[4 * i + 2], self.raw[4 * i + 3]])
        }
    }
}

impl Safetensors {
    /// `None` when there is no such file.
    pub fn open(path: &Path) -> Option<Result<Self, String>> {
        let file = File::open(path).ok()?;
        Some(Self::read_header(file).map_err(|e| format!("{}: {e}", path.display())))
    }

    fn read_header(file: File) -> Result<Self, String> {
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        let mut st = Self {
            file,
            size,
            base: 0,
            header: serde_json::Value::Null,
        };
        let len = u64::from_le_bytes(st.read(0, 8)?.try_into().unwrap_or_default());
        if len > 1 << 24 {
            return Err("not a safetensors file".into());
        }
        st.header = serde_json::from_slice(&st.read(8, len as usize)?).map_err(|e| e.to_string())?;
        st.base = 8 + len;
        Ok(st)
    }

    fn read(&self, at: u64, n: usize) -> Result<Vec<u8>, String> {
        if at.checked_add(n as u64).is_none_or(|end| end > self.size) {
            return Err("the file is cut off".into());
        }
        let mut buf = vec![0u8; n];
        let mut f = &self.file;
        f.seek(SeekFrom::Start(at))
            .and_then(|_| f.read_exact(&mut buf))
            .map_err(|e| e.to_string())?;
        Ok(buf)
    }

    /// Tensor `name`, which must be a bf16 or f32 matrix.
    pub fn matrix(&self, name: &str) -> Result<Matrix, String> {
        let t = &self.header[name];
        let num = |v: &serde_json::Value| v.as_u64().filter(|v| *v < 1 << 40).map(|v| v as usize);
        let at = (num(&t["data_offsets"][0]), num(&t["data_offsets"][1]));
        let (Some(rows), Some(cols), (Some(a), Some(b))) = (num(&t["shape"][0]), num(&t["shape"][1]), at) else {
            return Err(format!("no matrix {name}"));
        };
        let bytes = match t["dtype"].as_str() {
            Some("BF16") => 2,
            Some("F32") => 4,
            _ => return Err(format!("{name} is neither bf16 nor f32")),
        };
        let want = rows.checked_mul(cols).and_then(|n| n.checked_mul(bytes));
        if want.is_none() || want != b.checked_sub(a) {
            return Err(format!("{name} has the wrong size"));
        }
        Ok(Matrix {
            rows,
            cols,
            raw: self.read(self.base + a as u64, b - a)?,
            bf16: bytes == 2,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Safetensors;

    #[test]
    fn reads_matrices_and_refuses_broken_files() {
        let header = r#"{"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},
            "b":{"dtype":"F32","shape":[1,2],"data_offsets":[12,20]},
            "c":{"dtype":"F32","shape":[9,9],"data_offsets":[12,20]},
            "d":{"dtype":"F32","shape":[1,2],"data_offsets":[400,408]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        for v in [1.0f32, 2.0, 3.0, -4.0, 0.5, 6.0] {
            file.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        file.extend([1.25f32, -7.1].iter().flat_map(|v| v.to_le_bytes()));
        let path = std::env::temp_dir().join(format!("ocak-st-{}.safetensors", std::process::id()));
        assert!(Safetensors::open(&path).is_none());
        std::fs::write(&path, &file).unwrap();
        let st = Safetensors::open(&path).unwrap().unwrap();
        let a = st.matrix("a").unwrap();
        assert_eq!((a.rows, a.cols, a.at(0, 1), a.at(1, 0), a.at(1, 2)), (2, 3, 2.0, -4.0, 6.0));
        assert_eq!(st.matrix("b").unwrap().at(0, 1), -7.1);
        assert!(["c", "d", "e"].iter().all(|n| st.matrix(n).is_err()));
        std::fs::write(&path, [255u8; 40]).unwrap();
        assert!(Safetensors::open(&path).unwrap().is_err());
        std::fs::remove_file(&path).ok();
    }
}
