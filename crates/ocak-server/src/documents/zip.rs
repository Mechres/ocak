//! A minimal zip reader for the office formats (stored and deflated entries, bounded output against zip bombs).

pub(crate) struct Zip<'a> {
    data: &'a [u8],
    /// (name, compression method, compressed size, local header offset)
    entries: Vec<(String, usize, usize, usize)>,
}

/// Most bytes one entry may inflate to.
const MAX_ENTRY: u64 = 64 << 20;

fn u16_at(b: &[u8], o: usize) -> Result<usize, String> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]) as usize)
        .ok_or_else(|| "truncated zip".to_string())
}
fn u32_at(b: &[u8], o: usize) -> Result<usize, String> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
        .ok_or_else(|| "truncated zip".to_string())
}

impl<'a> Zip<'a> {
    pub(crate) fn open(data: &'a [u8]) -> Result<Self, String> {
        // End of central directory: the last `PK\x05\x06` within 64 KiB of the end.
        let tail = data.len().saturating_sub(65_557);
        let eocd = (tail..data.len().saturating_sub(21))
            .rev()
            .find(|&i| data[i..i + 4] == *b"PK\x05\x06")
            .ok_or("not a zip file")?;
        let n = u16_at(data, eocd + 10)?;
        let mut at = u32_at(data, eocd + 16)?;
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            if data.get(at..at + 4) != Some(b"PK\x01\x02") {
                return Err("bad zip directory".into());
            }
            let method = u16_at(data, at + 10)?;
            let csize = u32_at(data, at + 20)?;
            let (nl, el, cl) = (u16_at(data, at + 28)?, u16_at(data, at + 30)?, u16_at(data, at + 32)?);
            let local = u32_at(data, at + 42)?;
            let name = data.get(at + 46..at + 46 + nl).ok_or("truncated zip")?;
            entries.push((String::from_utf8_lossy(name).into_owned(), method, csize, local));
            at += 46 + nl + el + cl;
        }
        Ok(Self { data, entries })
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.0 == name)
    }

    /// The bytes of entry `name` (None when absent).
    pub(crate) fn read(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        use std::io::Read;
        let Some(&(_, method, csize, local)) = self.entries.iter().find(|e| e.0 == name) else {
            return Ok(None);
        };
        if self.data.get(local..local + 4) != Some(b"PK\x03\x04") {
            return Err("bad zip entry".into());
        }
        let start = local + 30 + u16_at(self.data, local + 26)? + u16_at(self.data, local + 28)?;
        let raw = self.data.get(start..start + csize).ok_or("truncated zip")?;
        match method {
            0 => Ok(Some(raw.to_vec())),
            8 => {
                let mut out = Vec::new();
                flate2::read::DeflateDecoder::new(raw)
                    .take(MAX_ENTRY + 1)
                    .read_to_end(&mut out)
                    .map_err(|_| "corrupt zip entry")?;
                if out.len() as u64 > MAX_ENTRY {
                    return Err("zip entry too large".into());
                }
                Ok(Some(out))
            }
            _ => Err("unsupported zip compression".into()),
        }
    }

    /// Entry `name` as text (lossy UTF-8), None when absent.
    pub(crate) fn text(&self, name: &str) -> Result<Option<String>, String> {
        Ok(self.read(name)?.map(|b| String::from_utf8_lossy(&b).into_owned()))
    }
}

/// `target` of a relationship or manifest entry, resolved against the folder of `base` (`../` and `/` handled,
/// `%20`-style escapes decoded).
pub(crate) fn resolve(base: &str, target: &str) -> String {
    let target = percent_decode(target);
    let mut parts: Vec<&str> = if let Some(abs) = target.strip_prefix('/') {
        return abs.to_string();
    } else {
        base.rsplit_once('/').map_or(Vec::new(), |(dir, _)| dir.split('/').collect())
    };
    for seg in target.split('/') {
        match seg {
            "." | "" => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok())
            {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    #[test]
    fn resolves_relative_targets() {
        assert_eq!(
            super::resolve("xl/workbook.xml", "worksheets/sheet1.xml"),
            "xl/worksheets/sheet1.xml"
        );
        assert_eq!(
            super::resolve("ppt/slides/slide1.xml", "../notesSlides/n1.xml"),
            "ppt/notesSlides/n1.xml"
        );
        assert_eq!(super::resolve("x/y.xml", "/xl/a.xml"), "xl/a.xml");
        assert_eq!(super::resolve("OEBPS/content.opf", "Text/ch%201.xhtml"), "OEBPS/Text/ch 1.xhtml");
    }
}
