//! Legacy binary Office files, which are OLE compound files: Word 97-2003 `.doc`, Excel 97-2003 `.xls` and PowerPoint
//! 97-2003 `.ppt`. Only the text is read, in the layout of the modern formats (`[sheet NAME]` blocks, `[slide N]`
//! blocks with notes). Word 6 / 95 and Excel 5 / 95 files, and password-protected ones, are refused with a hint.
//!
//! The formats are the [MS-DOC], [MS-XLS] and [MS-PPT] binary specifications; the readers follow the shortest path to
//! the text and tolerate damage by stopping at the first record they cannot place.
use super::text_fits;
use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read};

/// Largest stream read into memory.
const MAX_STREAM: u64 = 256 << 20;
/// Largest number of cells collected from one workbook.
const MAX_CELLS: usize = 4_000_000;

const SAVE_AS: &str = "save it as .docx / .xlsx / .pptx (or PDF) and attach that";

struct Ole<'a>(cfb::CompoundFile<Cursor<&'a [u8]>>);

impl<'a> Ole<'a> {
    fn open(bytes: &'a [u8]) -> Result<Self, String> {
        cfb::CompoundFile::open(Cursor::new(bytes))
            .map(Ole)
            .map_err(|e| format!("not a readable Office file ({e})"))
    }

    fn has(&self, name: &str) -> bool {
        self.0.exists(format!("/{name}"))
    }

    fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>, String> {
        let path = format!("/{name}");
        if !self.0.exists(&path) {
            return Ok(None);
        }
        let mut s = self.0.open_stream(&path).map_err(|e| format!("{name}: {e}"))?;
        if s.len() > MAX_STREAM {
            return Err(format!("{name}: stream too large"));
        }
        let mut v = Vec::with_capacity((s.len() as usize).min(16 << 20));
        s.read_to_end(&mut v).map_err(|e| format!("{name}: {e}"))?;
        Ok(Some(v))
    }
}

/// The text of a legacy Office file.
pub(crate) fn text(bytes: &[u8]) -> Result<String, String> {
    let mut ole = Ole::open(bytes)?;
    if ole.has("EncryptedPackage") || ole.has("EncryptionInfo") {
        return Err("the file is password-protected".into());
    }
    if ole.has("WordDocument") {
        word(&mut ole)
    } else if ole.has("Workbook") {
        excel(&mut ole)
    } else if ole.has("Book") {
        Err(format!("Excel 5 / 95 workbook: {SAVE_AS}"))
    } else if ole.has("PowerPoint Document") {
        powerpoint(&mut ole)
    } else {
        Err("unsupported Office file (Word .doc, Excel .xls and PowerPoint .ppt are read)".into())
    }
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(o..o + 2)?.try_into().ok()?))
}
fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(o..o + 4)?.try_into().ok()?))
}

// ---------------------------------------------------------------------------------------------------- Word

fn word(ole: &mut Ole) -> Result<String, String> {
    let doc = ole.read("WordDocument")?.ok_or("no WordDocument stream")?;
    let bad = || "damaged Word file".to_string();
    match u16_at(&doc, 0) {
        Some(0xA5EC) => {}
        Some(0xA5DC) => return Err(format!("Word 6 / 95 document: {SAVE_AS}")),
        _ => return Err(bad()),
    }
    let flags = u16_at(&doc, 0x0A).ok_or_else(bad)?;
    if flags & 0x0100 != 0 {
        return Err("the document is password-protected".into());
    }
    let table = ole.read(if flags & 0x0200 != 0 { "1Table" } else { "0Table" })?.ok_or_else(bad)?;
    // FIB: base (32 bytes), csw + FibRgW97, cslw + FibRgLw97 (ccpText is its fourth value), cbRgFcLcb + the
    // (offset, length) pairs, of which the 34th is the piece table (Clx).
    let csw = u16_at(&doc, 0x20).ok_or_else(bad)? as usize;
    let cslw_at = 0x22 + 2 * csw;
    let cslw = u16_at(&doc, cslw_at).ok_or_else(bad)? as usize;
    let rglw = cslw_at + 2;
    if cslw < 4 {
        return Err(bad());
    }
    let ccp_text = u32_at(&doc, rglw + 12).ok_or_else(bad)? as usize;
    let fclcb = rglw + 4 * cslw;
    if (u16_at(&doc, fclcb).ok_or_else(bad)? as usize) < 34 {
        return Err(bad());
    }
    let pair = fclcb + 2 + 33 * 8;
    let (fc_clx, lcb_clx) = (
        u32_at(&doc, pair).ok_or_else(bad)? as usize,
        u32_at(&doc, pair + 4).ok_or_else(bad)? as usize,
    );
    let clx = table.get(fc_clx..fc_clx.checked_add(lcb_clx).ok_or_else(bad)?).ok_or_else(bad)?;
    // Clx: property-modifier groups (type 1), then the piece table (type 2).
    let mut p = 0;
    let plc = loop {
        match clx.get(p) {
            Some(1) => p += 3 + u16_at(clx, p + 1).ok_or_else(bad)? as usize,
            Some(2) => {
                let n = u32_at(clx, p + 1).ok_or_else(bad)? as usize;
                break clx.get(p + 5..p + 5 + n).ok_or_else(bad)?;
            }
            _ => return Err(bad()),
        }
    };
    let pieces = plc.len().saturating_sub(4) / 12;
    let mut units: Vec<u16> = Vec::new();
    for i in 0..pieces {
        let cp0 = u32_at(plc, 4 * i).ok_or_else(bad)? as usize;
        let cp1 = u32_at(plc, 4 * i + 4).ok_or_else(bad)? as usize;
        if cp0 >= ccp_text || cp1 <= cp0 {
            if cp0 >= ccp_text {
                break;
            }
            continue;
        }
        let len = cp1.min(ccp_text) - cp0;
        // Pieces may name the same bytes again.
        text_fits(units.len() + len)?;
        let fc = u32_at(plc, 4 * (pieces + 1) + 8 * i + 2).ok_or_else(bad)?;
        if fc & 0x4000_0000 != 0 {
            // 8-bit characters (code page 1252), stored at half the offset.
            let at = ((fc & 0x3FFF_FFFF) / 2) as usize;
            let raw = doc.get(at..at + len).ok_or_else(bad)?;
            let (s, ..) = encoding_rs::WINDOWS_1252.decode(raw);
            units.extend(s.encode_utf16());
        } else {
            let at = fc as usize;
            let raw = doc.get(at..at + 2 * len).ok_or_else(bad)?;
            units.extend(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
        }
    }
    Ok(word_text(&units))
}

/// Word's control characters: paragraph / line / page ends become line breaks, cell ends tabs (the end of a row, a
/// second cell mark, a line break), field codes (`HYPERLINK "..."`, `PAGEREF`, ...) are dropped and their results kept.
fn word_text(units: &[u16]) -> String {
    let mut out: Vec<u16> = Vec::with_capacity(units.len());
    // One entry per open field: true once its result part (after 0x14) has started.
    let mut fields: Vec<bool> = Vec::new();
    // How many open fields are still in their code part: text is dropped while there is one (a count, not a scan of
    // `fields` per character, which is quadratic on deeply nested fields).
    let mut in_code = 0usize;
    let mut prev = 0u16;
    for &u in units {
        match u {
            0x13 => {
                fields.push(false);
                in_code += 1;
            }
            0x14 => {
                if let Some(r) = fields.last_mut() {
                    if !*r {
                        in_code -= 1;
                    }
                    *r = true;
                }
            }
            0x15 => {
                if fields.pop() == Some(false) {
                    in_code -= 1;
                }
            }
            _ if in_code > 0 => {}
            0x0B..=0x0D => out.push(b'\n' as u16),
            0x07 if prev == 0x07 => {
                if out.last() == Some(&(b'\t' as u16)) {
                    out.pop();
                }
                out.push(b'\n' as u16);
            }
            0x07 | 0x09 => out.push(b'\t' as u16),
            0x1E => out.push(b'-' as u16),
            0..=0x1F => {}
            _ => out.push(u),
        }
        prev = u;
    }
    String::from_utf16_lossy(&out)
}

// ---------------------------------------------------------------------------------------------------- Excel

/// The records of a BIFF stream, each with its `CONTINUE` records' data appended as further chunks.
struct Biff<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Biff<'a> {
    fn raw(&mut self) -> Option<(u16, &'a [u8])> {
        let id = u16_at(self.d, self.pos)?;
        let len = u16_at(self.d, self.pos + 2)? as usize;
        let data = self.d.get(self.pos + 4..self.pos + 4 + len)?;
        self.pos += 4 + len;
        Some((id, data))
    }

    /// Next record and the data of the `CONTINUE` records that follow it.
    fn next(&mut self) -> Option<(u16, Vec<&'a [u8]>)> {
        let (id, data) = self.raw()?;
        let mut chunks = vec![data];
        while u16_at(self.d, self.pos) == Some(0x003C) {
            let (_, c) = self.raw()?;
            chunks.push(c);
        }
        Some((id, chunks))
    }
}

/// A reader over a record's chunks. Where a string's characters run into a `CONTINUE` record, that record starts with
/// one more flag byte (the encoding of the rest), which is the classic way to garble the shared string table.
struct Chunks<'a> {
    c: Vec<&'a [u8]>,
    i: usize,
    p: usize,
}

impl<'a> Chunks<'a> {
    fn new(c: Vec<&'a [u8]>) -> Self {
        Chunks { c, i: 0, p: 0 }
    }
    fn avail(&self) -> usize {
        self.c.get(self.i).map_or(0, |c| c.len() - self.p)
    }
    fn next_chunk(&mut self) -> bool {
        if self.i + 1 < self.c.len() {
            self.i += 1;
            self.p = 0;
            true
        } else {
            false
        }
    }
    fn u8(&mut self) -> Option<u8> {
        while self.avail() == 0 {
            if !self.next_chunk() {
                return None;
            }
        }
        let b = self.c[self.i][self.p];
        self.p += 1;
        Some(b)
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes([self.u8()?, self.u8()?]))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes([self.u8()?, self.u8()?, self.u8()?, self.u8()?]))
    }
    fn skip(&mut self, mut n: usize) -> Option<()> {
        while n > 0 {
            if self.avail() == 0 {
                if !self.next_chunk() {
                    return None;
                }
                continue;
            }
            let k = n.min(self.avail());
            self.p += k;
            n -= k;
        }
        Some(())
    }
    /// An `XLUnicodeRichExtendedString` (also the plain `XLUnicodeString`: no rich or extended parts then).
    fn string(&mut self) -> Option<String> {
        let cch = self.u16()? as usize;
        let flags = self.u8()?;
        self.string_body(cch, flags)
    }
    fn string_body(&mut self, cch: usize, flags: u8) -> Option<String> {
        let runs = if flags & 0x08 != 0 { self.u16()? as usize } else { 0 };
        let ext = if flags & 0x04 != 0 { self.u32()? as usize } else { 0 };
        let mut wide = flags & 0x01 != 0;
        let mut s = String::with_capacity(cch);
        let mut left = cch;
        let mut units: Vec<u16> = Vec::new();
        while left > 0 {
            if self.avail() == 0 {
                if !self.next_chunk() {
                    return None;
                }
                wide = self.u8()? & 1 != 0;
                continue;
            }
            let per = if wide { 2 } else { 1 };
            let n = left.min(self.avail() / per);
            if n == 0 {
                // A character split between records cannot happen in a valid file.
                return None;
            }
            let chunk = &self.c[self.i][self.p..self.p + n * per];
            if wide {
                units.extend(chunk.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
            } else {
                units.extend(chunk.iter().map(|&b| b as u16));
            }
            self.p += n * per;
            left -= n;
        }
        s.push_str(&String::from_utf16_lossy(&units));
        self.skip(runs * 4 + ext)?;
        Some(s)
    }
}

fn rk(v: u32) -> f64 {
    let x = if v & 2 != 0 {
        ((v as i32) >> 2) as f64
    } else {
        f64::from_bits(((v & !3) as u64) << 32)
    };
    if v & 1 != 0 {
        x / 100.0
    } else {
        x
    }
}

fn number(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn error_name(code: u8) -> &'static str {
    match code {
        0x00 => "#NULL!",
        0x07 => "#DIV/0!",
        0x0F => "#VALUE!",
        0x17 => "#REF!",
        0x1D => "#NAME?",
        0x24 => "#NUM!",
        0x2A => "#N/A",
        _ => "#ERR",
    }
}

fn excel(ole: &mut Ole) -> Result<String, String> {
    let wb = ole.read("Workbook")?.ok_or("no Workbook stream")?;
    let bad = || "damaged Excel file".to_string();
    // Workbook globals: BOF (version 0x0600 = BIFF8), the shared strings, the sheet list, up to the first EOF.
    let mut r = Biff { d: &wb, pos: 0 };
    let (id, first) = r.raw().ok_or_else(bad)?;
    if id != 0x0809 {
        return Err(bad());
    }
    if u16_at(first, 0) != Some(0x0600) {
        return Err(format!("Excel 5 / 95 workbook: {SAVE_AS}"));
    }
    let mut sst: Vec<String> = Vec::new();
    let mut sheets: Vec<(String, usize)> = Vec::new();
    while let Some((id, chunks)) = r.next() {
        match id {
            0x002F => return Err("the workbook is password-protected".into()),
            0x00FC => {
                let mut c = Chunks::new(chunks);
                let _total = c.u32();
                let unique = c.u32().unwrap_or(0) as usize;
                while sst.len() < unique.min(2_000_000) {
                    match c.string() {
                        Some(s) => sst.push(s),
                        None => break,
                    }
                }
            }
            0x0085 => {
                let d = chunks[0];
                // lbPlyPos u32, hidden state u8, sheet type u8 (0 = worksheet), then a short unicode string.
                if d.len() >= 8 && d[5] == 0 {
                    let off = u32_at(d, 0).unwrap_or(0) as usize;
                    let mut c = Chunks::new(vec![&d[6..]]);
                    if let (Some(cch), Some(fl)) = (c.u8(), c.u8()) {
                        if let Some(name) = c.string_body(cch as usize, fl) {
                            sheets.push((name, off));
                        }
                    }
                }
            }
            0x000A => break,
            _ => {}
        }
    }
    let mut out = String::new();
    let (mut total_cells, mut total_bytes) = (0usize, 0usize);
    for (name, off) in sheets {
        out.push_str(&format!("[sheet {name}]\n"));
        let mut rows: BTreeMap<u16, Vec<(usize, String)>> = BTreeMap::new();
        let mut put = |row: u16, col: u16, v: String| {
            total_bytes += v.len();
            if total_cells < MAX_CELLS && text_fits(total_bytes).is_ok() {
                rows.entry(row).or_default().push((col as usize, v));
                total_cells += 1;
            }
        };
        let mut r = Biff { d: &wb, pos: off };
        let mut depth = 0i32;
        let mut formula_cell: Option<(u16, u16)> = None;
        while let Some((id, chunks)) = r.next() {
            let d = chunks[0];
            match id {
                0x0809 => depth += 1,
                0x000A => {
                    depth -= 1;
                    if depth <= 0 {
                        break;
                    }
                }
                _ if depth != 1 => {}
                // LABELSST: shared string by index.
                0x00FD => {
                    if let (Some(row), Some(col), Some(i)) = (u16_at(d, 0), u16_at(d, 2), u32_at(d, 6)) {
                        put(row, col, sst.get(i as usize).cloned().unwrap_or_default());
                    }
                }
                0x0203 => {
                    if let (Some(row), Some(col), Some(b)) = (u16_at(d, 0), u16_at(d, 2), d.get(6..14)) {
                        put(row, col, number(f64::from_le_bytes(b.try_into().unwrap())));
                    }
                }
                0x027E => {
                    if let (Some(row), Some(col), Some(v)) = (u16_at(d, 0), u16_at(d, 2), u32_at(d, 6)) {
                        put(row, col, number(rk(v)));
                    }
                }
                0x00BD => {
                    if let (Some(row), Some(first)) = (u16_at(d, 0), u16_at(d, 2)) {
                        let n = d.len().saturating_sub(6) / 6;
                        for k in 0..n {
                            if let Some(v) = u32_at(d, 4 + 6 * k + 2) {
                                put(row, first.saturating_add(k as u16), number(rk(v)));
                            }
                        }
                    }
                }
                // LABEL: an inline string.
                0x0204 => {
                    if let (Some(row), Some(col)) = (u16_at(d, 0), u16_at(d, 2)) {
                        let mut c = Chunks::new(chunks.iter().map(|c| &c[..]).collect());
                        c.skip(6);
                        if let Some(s) = c.string() {
                            put(row, col, s);
                        }
                    }
                }
                0x0205 => {
                    if let (Some(row), Some(col), Some(&v), Some(&is_err)) = (u16_at(d, 0), u16_at(d, 2), d.get(6), d.get(7)) {
                        put(
                            row,
                            col,
                            if is_err != 0 {
                                error_name(v).into()
                            } else {
                                (if v != 0 { "TRUE" } else { "FALSE" }).into()
                            },
                        );
                    }
                }
                // FORMULA: the cached result; a string result follows in a STRING record.
                0x0006 => {
                    if let (Some(row), Some(col), Some(res)) = (u16_at(d, 0), u16_at(d, 2), d.get(6..14)) {
                        formula_cell = None;
                        if res[6] == 0xFF && res[7] == 0xFF {
                            match res[0] {
                                0 => formula_cell = Some((row, col)),
                                1 => put(row, col, (if res[2] != 0 { "TRUE" } else { "FALSE" }).into()),
                                2 => put(row, col, error_name(res[2]).into()),
                                _ => {}
                            }
                        } else {
                            put(row, col, number(f64::from_le_bytes(res.try_into().unwrap())));
                        }
                    }
                }
                0x0207 => {
                    if let Some((row, col)) = formula_cell.take() {
                        let mut c = Chunks::new(chunks.iter().map(|c| &c[..]).collect());
                        if let Some(s) = c.string() {
                            put(row, col, s);
                        }
                    }
                }
                _ => {}
            }
        }
        text_fits(total_bytes)?;
        for (_, mut cells) in rows {
            cells.sort_by_key(|c| c.0);
            super::office::push_row(&mut out, &mut cells);
            text_fits(out.len())?;
        }
        out.push('\n');
    }
    if out.trim().is_empty() {
        return Err("no worksheets in this workbook".into());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------- PowerPoint

const RT_DOCUMENT: u16 = 0x03E8;
const RT_SLIDE: u16 = 0x03EE;
const RT_NOTES_ATOM: u16 = 0x03F1;
const RT_SLIDE_PERSIST_ATOM: u16 = 0x03F3;
const RT_SLIDE_LIST: u16 = 0x0FF0;
const RT_TEXT_CHARS: u16 = 0x0FA0;
const RT_TEXT_BYTES: u16 = 0x0FA8;
const RT_USER_EDIT: u16 = 0x0FF5;
const RT_PERSIST_DIR: u16 = 0x1772;

/// One record header at `pos`: (version, instance, type, body range).
fn rec(d: &[u8], pos: usize, end: usize) -> Option<(u8, u16, u16, std::ops::Range<usize>)> {
    let v = u16_at(d, pos)?;
    let ty = u16_at(d, pos + 2)?;
    let len = u32_at(d, pos + 4)? as usize;
    let body = pos + 8..(pos + 8).checked_add(len)?;
    (body.end <= end.min(d.len())).then_some(((v & 0xF) as u8, v >> 4, ty, body))
}

fn children(d: &[u8], body: std::ops::Range<usize>) -> Vec<(u8, u16, u16, std::ops::Range<usize>)> {
    let mut v = Vec::new();
    let mut pos = body.start;
    while let Some(r) = rec(d, pos, body.end) {
        pos = r.3.end;
        v.push(r);
    }
    v
}

/// Text of a TextCharsAtom (UTF-16) or TextBytesAtom (Latin-1): paragraphs end in CR, line breaks are VT.
fn ppt_text(d: &[u8], ty: u16, body: std::ops::Range<usize>) -> String {
    let raw = &d[body];
    let s: String = if ty == RT_TEXT_CHARS {
        String::from_utf16_lossy(&raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>())
    } else {
        raw.iter().map(|&b| b as char).collect()
    };
    s.chars()
        .filter_map(|c| match c {
            '\r' | '\u{0B}' | '\u{2028}' => Some('\n'),
            '\t' | '\n' => Some(c),
            c if (c as u32) < 0x20 => None,
            c => Some(c),
        })
        .collect::<String>()
        .trim()
        .to_string()
}

/// Every text atom below `body` (shapes keep theirs in nested Escher containers, which share the header layout).
fn collect_text(d: &[u8], body: std::ops::Range<usize>, out: &mut Vec<String>, depth: usize) {
    if depth > 24 {
        return;
    }
    for (ver, _, ty, b) in children(d, body) {
        if ver == 0xF {
            collect_text(d, b, out, depth + 1);
        } else if ty == RT_TEXT_CHARS || ty == RT_TEXT_BYTES {
            let t = ppt_text(d, ty, b);
            if !t.is_empty() {
                out.push(t);
            }
        }
    }
}

struct SlideEntry {
    persist: u32,
    slide_id: u32,
    texts: Vec<String>,
}

/// The slide (instance 0) or notes (instance 2) list: a SlidePersistAtom per page, then the page's text atoms.
fn slide_list(d: &[u8], body: std::ops::Range<usize>) -> Vec<SlideEntry> {
    let mut v: Vec<SlideEntry> = Vec::new();
    for (_, _, ty, b) in children(d, body) {
        match ty {
            RT_SLIDE_PERSIST_ATOM => v.push(SlideEntry {
                persist: u32_at(d, b.start).unwrap_or(0),
                slide_id: u32_at(d, b.start + 12).unwrap_or(0),
                texts: Vec::new(),
            }),
            RT_TEXT_CHARS | RT_TEXT_BYTES => {
                let t = ppt_text(d, ty, b);
                if let (Some(e), false) = (v.last_mut(), t.is_empty()) {
                    e.texts.push(t);
                }
            }
            _ => {}
        }
    }
    v
}

/// persist id -> byte offset in the "PowerPoint Document" stream, from the newest edit back to the oldest.
fn persist_offsets(d: &[u8], current_user: &[u8]) -> HashMap<u32, usize> {
    let mut map = HashMap::new();
    if u32_at(current_user, 12) != Some(0xE391_C05F) {
        return map;
    }
    let mut edits = Vec::new();
    let mut at = u32_at(current_user, 16).unwrap_or(0) as usize;
    while edits.len() < 64 {
        let Some((_, _, RT_USER_EDIT, b)) = rec(d, at, d.len()) else {
            break;
        };
        let (Some(prev), Some(dir)) = (u32_at(d, b.start + 8), u32_at(d, b.start + 12)) else {
            break;
        };
        edits.push(dir as usize);
        if prev == 0 {
            break;
        }
        at = prev as usize;
    }
    // The oldest directory first, so that newer entries replace its.
    for dir in edits.into_iter().rev() {
        let Some((_, _, RT_PERSIST_DIR, b)) = rec(d, dir, d.len()) else {
            continue;
        };
        let mut p = b.start;
        while p + 4 <= b.end {
            let Some(head) = u32_at(d, p) else { break };
            let (first, count) = (head & 0xF_FFFF, (head >> 20) as usize);
            p += 4;
            for k in 0..count {
                let Some(off) = u32_at(d, p + 4 * k) else { break };
                map.insert(first + k as u32, off as usize);
            }
            p += 4 * count;
        }
    }
    map
}

fn powerpoint(ole: &mut Ole) -> Result<String, String> {
    if ole.has("EncryptedSummary") {
        return Err("the presentation is password-protected".into());
    }
    let d = ole.read("PowerPoint Document")?.ok_or("no PowerPoint Document stream")?;
    let cu = ole.read("Current User")?.unwrap_or_default();
    let persist = persist_offsets(&d, &cu);
    // The Document container holds the slide list (instance 0) and the notes list (instance 2).
    let top = children(&d, 0..d.len());
    let doc = top.iter().find(|r| r.2 == RT_DOCUMENT).ok_or("damaged PowerPoint file")?;
    let (mut slides, mut notes) = (Vec::new(), Vec::new());
    for (_, inst, ty, b) in children(&d, doc.3.clone()) {
        if ty == RT_SLIDE_LIST {
            match inst {
                0 => slides = slide_list(&d, b),
                2 => notes = slide_list(&d, b),
                _ => {}
            }
        }
    }
    // Notes pages name the slide they belong to in their NotesAtom.
    let mut notes_of: HashMap<u32, Vec<String>> = HashMap::new();
    let mut notes_bytes = 0usize;
    for n in &notes {
        let Some(off) = persist.get(&n.persist) else { continue };
        let Some((_, _, _, b)) = rec(&d, *off, d.len()) else { continue };
        let slide_id = children(&d, b.clone())
            .iter()
            .find(|r| r.2 == RT_NOTES_ATOM)
            .and_then(|r| u32_at(&d, r.3.start))
            .unwrap_or(n.slide_id);
        let mut texts = n.texts.clone();
        let mut extra = Vec::new();
        collect_text(&d, b, &mut extra, 0);
        texts.extend(extra.into_iter().filter(|t| !n.texts.contains(t)));
        // Several entries may name one page.
        notes_bytes += texts.iter().map(String::len).sum::<usize>();
        text_fits(notes_bytes)?;
        notes_of.entry(slide_id).or_default().extend(texts);
    }
    let mut out = String::new();
    for (i, s) in slides.iter().enumerate() {
        out.push_str(&format!("[slide {}]\n", i + 1));
        let mut texts = s.texts.clone();
        // Text boxes (not placeholders) live in the slide's own drawing.
        if let Some(off) = persist.get(&s.persist) {
            if let Some((_, _, RT_SLIDE, b)) = rec(&d, *off, d.len()) {
                let mut extra = Vec::new();
                collect_text(&d, b, &mut extra, 0);
                texts.extend(extra.into_iter().filter(|t| !s.texts.contains(t)));
            }
        }
        text_fits(out.len() + texts.iter().map(String::len).sum::<usize>())?;
        for t in &texts {
            out.push_str(t);
            out.push('\n');
        }
        if let Some(n) = notes_of.get(&s.slide_id) {
            let lines: Vec<&str> = n
                .iter()
                .map(|t| t.trim())
                .filter(|l| !l.is_empty() && l.parse::<u32>().is_err())
                .collect();
            if !lines.is_empty() {
                text_fits(out.len() + lines.iter().map(|l| l.len()).sum::<usize>())?;
                out.push_str("Notes: ");
                out.push_str(&lines.join("\n"));
                out.push('\n');
            }
        }
        out.push('\n');
    }
    if out.trim().is_empty() || slides.is_empty() {
        return Err("no slides in this presentation".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/office")
                .join(name),
        )
        .unwrap()
    }

    /// The compound file `bytes` with the named stream's bytes changed by `patch`.
    fn patched(bytes: &[u8], stream: &str, patch: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut src = cfb::CompoundFile::open(Cursor::new(bytes)).unwrap();
        let paths: Vec<String> = src
            .walk()
            .filter(|e| e.is_stream())
            .map(|e| e.path().display().to_string())
            .collect();
        let mut out = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
        let mut patch = Some(patch);
        for p in paths {
            let mut data = Vec::new();
            src.open_stream(&p).unwrap().read_to_end(&mut data).unwrap();
            if p == format!("/{stream}") {
                (patch.take().unwrap())(&mut data);
            }
            std::io::Write::write_all(&mut out.create_stream(&p).unwrap(), &data).unwrap();
        }
        out.flush().unwrap();
        out.into_inner().into_inner()
    }

    #[test]
    fn word_document() {
        let t = text(&fixture("sample.doc")).unwrap();
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines[0], "Quarterly report");
        assert_eq!(lines[1], "Plain ASCII paragraph about revenue.");
        // Characters outside code page 1252 (ş ğ ı İ) force UTF-16 pieces; the rest stays readable either way.
        assert_eq!(lines[2], "Türkçe karakterler: şğıİöüç ve café, naïve, “quotes” – dash €5.");
        // The HYPERLINK field keeps its visible text and loses its code.
        assert_eq!(lines[3], "See the example site for details.");
        assert!(!t.contains("HYPERLINK") && !t.contains("example.com"), "{t}");
        // Cells are tab-separated, rows are lines.
        assert_eq!(&lines[4..6], ["Region\tSales", "North\t1200"]);
        assert!(lines[6].starts_with("Sentence 1 of the long paragraph. Sentence 2"));
        assert!(t.contains("Sentence 399 of the long paragraph."));
        assert_eq!(lines.last(), Some(&"Last paragraph."));
        assert!(!t.chars().any(|c| (c as u32) < 0x20 && c != '\n' && c != '\t'));
    }

    #[test]
    fn excel_workbook() {
        let t = text(&fixture("sample.xls")).unwrap();
        assert!(
            t.starts_with(
                "[sheet Sales]\nRegion\tUnits\tPrice\tTotal\nKuzey şehir\t12\t2.5\t30\nSouth\t100000\t0.125\t12500\nNeg\t-7\t1\tx\n\n\
                 [sheet Notes]\nsecond sheet cell\n\n[sheet Big]\n"
            ),
            "{t}"
        );
        // 300 unique strings of two kinds: the shared string table runs over several CONTINUE records, and a
        // string can be cut anywhere (even between a record's flag byte and its characters).
        for i in 1..=300 {
            let row = format!(
                "Item {i} plain ascii description text\tÖğe {i} şğı İstanbul çalışma açıklaması\t{}",
                number(i as f64 * 1.5 - 300.0)
            );
            assert!(t.lines().any(|l| l == row), "row {i} missing or garbled");
        }
        assert!(!t.contains('\u{FFFD}'));
    }

    #[test]
    fn powerpoint_presentation() {
        let t = text(&fixture("sample.ppt")).unwrap();
        assert_eq!(
            t,
            "[slide 1]\nRoadmap title slide\nSubtitle with şğ chars\nNotes: Speaker note for slide one\n\n\
             [slide 2]\nSecond slide\nFirst bullet\nSecond bullet\n\n"
        );
    }

    #[test]
    fn old_and_protected_files_are_refused_with_a_reason() {
        let doc = fixture("sample.doc");
        let encrypted = patched(&doc, "WordDocument", |d| d[0x0B] |= 0x01);
        assert!(text(&encrypted).unwrap_err().contains("password-protected"));
        let word6 = patched(&doc, "WordDocument", |d| d[0..2].copy_from_slice(&0xA5DCu16.to_le_bytes()));
        assert!(text(&word6).unwrap_err().contains("Word 6 / 95"));
        let xls5 = patched(&fixture("sample.xls"), "Workbook", |d| {
            d[4..6].copy_from_slice(&0x0500u16.to_le_bytes())
        });
        assert!(text(&xls5).unwrap_err().contains("Excel 5 / 95"));
        assert!(text(b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1 and then nothing")
            .unwrap_err()
            .contains("not a readable Office file"));
    }

    /// Damaged files give an error or some text, never a panic.
    #[test]
    fn damaged_files_do_not_panic() {
        for name in ["sample.doc", "sample.xls", "sample.ppt"] {
            let good = fixture(name);
            let mut seed = 0x2545F491u32;
            for round in 0..60 {
                let mut bad = good.clone();
                for _ in 0..(1 + round % 12) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let at = (seed >> 8) as usize % bad.len();
                    bad[at] = (seed >> 3) as u8;
                }
                let _ = text(&bad);
            }
            let _ = text(&good[..good.len() / 3]);
            // The streams themselves, damaged inside valid containers.
            let stream = match name {
                "sample.doc" => "WordDocument",
                "sample.xls" => "Workbook",
                _ => "PowerPoint Document",
            };
            for step in [3usize, 17, 101] {
                let bad = patched(&good, stream, |d| {
                    for i in (0..d.len()).step_by(step) {
                        d[i] = d[i].wrapping_mul(31).wrapping_add(7);
                    }
                });
                let _ = text(&bad);
            }
        }
    }

    #[test]
    fn deeply_nested_fields_are_linear_and_keep_their_results() {
        // field(code) result -> "code" dropped, "result" kept
        let u: Vec<u16> = [0x13u16]
            .iter()
            .copied()
            .chain("HYPERLINK".encode_utf16())
            .chain([0x14])
            .chain("shown".encode_utf16())
            .chain([0x15])
            .collect();
        assert_eq!(word_text(&u), "shown");
        // 2M unclosed nested fields followed by text: dropped, in time
        let mut v = vec![0x13u16; 2_000_000];
        v.extend("x".repeat(500_000).encode_utf16());
        let start = std::time::Instant::now();
        assert_eq!(word_text(&v), "");
        assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
    }
}
