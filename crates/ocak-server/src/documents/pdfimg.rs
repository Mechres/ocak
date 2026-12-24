//! Page images of a scanned PDF. A scanner stores each page as one image, so there is nothing to render: the image of
//! each page is taken out and handed to a vision model. DCT (JPEG) streams pass through untouched; Flate / LZW /
//! ASCII85 pixel data (gray, RGB, CMYK or indexed colour, 1 to 16 bits) is re-encoded as PNG. CCITT fax, JBIG2 and
//! JPEG 2000 (common in black-and-white scans) are refused by name.
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// A page image must have at least this many pixels (smaller ones are logos, stamps, bullets).
const MIN_AREA: i64 = 160_000;
/// Largest image decoded from raw pixels (RGB in memory is three times this).
const MAX_PIXELS: i64 = 40 << 20;
/// How many pages are looked at to find `max` page images (pages without one are skipped).
const MAX_SCAN_PAGES: usize = 64;
/// Largest decoded content stream / form XObject, and the sum over a document's streams (`check_doc`).
const MAX_STREAM: u64 = 128 << 20;
const MAX_TOTAL_STREAMS: u64 = 1 << 30;
/// Most bytes of page images one document may hand to the model (they are cached, and base64 doubles them in the
/// request): real scans are a few MB a page.
const MAX_SCAN_BYTES: usize = 64 << 20;

/// Collects at most `max` bytes, then fails.
struct Capped {
    out: Vec<u8>,
    max: usize,
}

impl std::io::Write for Capped {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.out.len() + b.len() > self.max {
            return Err(std::io::Error::other("too large"));
        }
        self.out.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Decoded size of Flate data without keeping it: stops one byte past `limit`.
fn flate_len(data: &[u8], limit: u64) -> u64 {
    let count = |dec: &mut dyn std::io::Read| {
        let mut n = 0u64;
        let mut buf = [0u8; 64 << 10];
        while n <= limit {
            match dec.read(&mut buf) {
                Ok(k) if k > 0 => n += k as u64,
                _ => break,
            }
        }
        n.min(limit + 1)
    };
    let n = count(&mut flate2::read::ZlibDecoder::new(data));
    if n == 0 && data.len() > 2 {
        // lopdf tries again without the header.
        return count(&mut flate2::read::DeflateDecoder::new(&data[2..]));
    }
    n
}

/// How many bytes lopdf's `decompressed_content` (which has no limit) would make of a stream: stops past `limit`.
fn inflated_len(st: &Stream, limit: u64) -> u64 {
    use std::io::Read;
    let filters = st.filters().unwrap_or_default();
    if let [b"FlateDecode"] = filters[..] {
        return flate_len(&st.content, limit);
    }
    let mut data = std::borrow::Cow::Borrowed(st.content.as_slice());
    for f in filters {
        let next = match f {
            b"FlateDecode" => {
                if flate_len(&data, limit) > limit {
                    return limit + 1;
                }
                let mut v = Vec::new();
                let _ = flate2::read::ZlibDecoder::new(&data[..]).read_to_end(&mut v);
                if v.is_empty() && data.len() > 2 {
                    let _ = flate2::read::DeflateDecoder::new(&data[2..]).read_to_end(&mut v);
                }
                v
            }
            b"LZWDecode" => {
                let early = st.dict.get(b"DecodeParms").and_then(Object::as_dict).ok();
                let early = early.and_then(|p| p.get(b"EarlyChange").and_then(Object::as_i64).ok()) != Some(0);
                let mut dec = if early {
                    weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                } else {
                    weezl::decode::Decoder::new(weezl::BitOrder::Msb, 8)
                };
                let mut w = Capped {
                    out: Vec::new(),
                    max: limit as usize,
                };
                if let Err(e) = dec.into_stream(&mut w).decode_all(&data[..]).status {
                    if e.kind() == std::io::ErrorKind::Other {
                        return limit + 1;
                    }
                }
                w.out
            }
            // Never larger than its input, so lopdf can decode it here.
            b"ASCII85Decode" => {
                let mut d = Dictionary::new();
                d.set("Filter", Object::Name(b"ASCII85Decode".to_vec()));
                match Stream::new(d, data.into_owned()).decompressed_content() {
                    Ok(v) => v,
                    Err(_) => return 0,
                }
            }
            // lopdf gives up here too.
            _ => return 0,
        };
        data = std::borrow::Cow::Owned(next);
    }
    data.len() as u64
}

/// `Stream::decompressed_content` (which has no output limit: a few KB of Flate can inflate to gigabytes) after a
/// bounded dry run. Only unfiltered and single-FlateDecode streams are decoded; chains are refused.
fn decoded(st: &Stream, limit: u64) -> Result<Vec<u8>, String> {
    match st.filters() {
        Err(_) => Ok(st.content.clone()),
        Ok(f) if f.len() == 1 && f[0] == b"FlateDecode" => {
            if flate_len(&st.content, limit) > limit {
                return Err(format!("a stream inflates to more than {} MiB", limit >> 20));
            }
            st.decompressed_content().map_err(|e| e.to_string())
        }
        Ok(_) => Err("the stream uses a filter chain that is not supported".into()),
    }
}

fn find(b: &[u8], what: &[u8]) -> Option<usize> {
    b.windows(what.len()).position(|w| w == what)
}

/// The parser inflates object streams and compressed cross-reference tables while it loads a file, without a limit:
/// look at those in the raw bytes first.
fn check_packed(bytes: &[u8]) -> Result<(), String> {
    let (mut from, mut total) = (0, 0u64);
    while let Some(p) = find(&bytes[from..], b"stream") {
        let at = from + p;
        let start = std::mem::replace(&mut from, at + 6);
        if bytes[..at].ends_with(b"end") {
            continue;
        }
        // The stream's dictionary, after the end of the previous stream's data.
        let head = &bytes[start..at];
        let head = &head[find(head, b"endstream").unwrap_or(0)..];
        // `#` may spell the names in hexadecimal.
        if find(head, b"ObjStm").is_none() && find(head, b"XRef").is_none() && !head.contains(&b'#') {
            continue;
        }
        let data = &bytes[at + 6..];
        let data = data.strip_prefix(b"\r").unwrap_or(data);
        let data = data.strip_prefix(b"\n").unwrap_or(data);
        let n = flate_len(data, MAX_STREAM);
        total += n;
        if n > MAX_STREAM || total > MAX_TOTAL_STREAMS {
            return Err("the PDF inflates to an absurd size".into());
        }
    }
    Ok(())
}

fn load(bytes: &[u8]) -> Result<Document, String> {
    check_packed(bytes)?;
    // The parser panics on some malformed files: contain it.
    std::panic::catch_unwind(|| Document::load_mem(bytes))
        .map_err(|_| "the PDF could not be parsed".to_string())?
        .map_err(|e| format!("the PDF could not be read ({e})"))
}

/// Rejects a PDF with a stream (or streams in all) that inflates to an absurd size, before anything inflates it.
fn check_doc(doc: &Document) -> Result<(), String> {
    let mut total = 0u64;
    for obj in doc.objects.values() {
        if let Object::Stream(st) = obj {
            // Images are inflated only by `decoded`, under a limit from their declared size.
            if is_image(st) {
                continue;
            }
            let n = inflated_len(st, MAX_STREAM);
            if n > MAX_STREAM {
                return Err(format!("a stream inflates to more than {} MiB", MAX_STREAM >> 20));
            }
            total += n;
            if total > MAX_TOTAL_STREAMS {
                return Err("the PDF inflates to more than 1 GiB of stream data".into());
            }
        }
    }
    Ok(())
}

fn is_image(st: &Stream) -> bool {
    st.dict.get(b"Subtype").and_then(Object::as_name).is_ok_and(|n| n == b"Image")
}

/// The text of each page.
pub(super) fn page_texts(bytes: &[u8]) -> Result<Vec<String>, String> {
    let doc = load(bytes)?;
    // The parser and the text extractor panic on some malformed files: contain it.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texts(doc))).map_err(|_| "the PDF could not be parsed".to_string())?
}

fn texts(mut doc: Document) -> Result<Vec<String>, String> {
    if doc.is_encrypted() {
        // Many files are encrypted with an empty password.
        doc.decrypt("").map_err(|e| format!("the PDF could not be read ({e})"))?;
    }
    // The text extractor inflates images it meets, to no use.
    for o in doc.objects.values_mut() {
        if let Object::Stream(st) = o {
            if is_image(st) {
                st.set_plain_content(Vec::new());
            }
        }
    }
    check_doc(&doc)?;
    cut_parent_loops(&mut doc);
    cut_form_loops(&mut doc)?;
    let mut out = Vec::new();
    for page in 1.. {
        let mut s = String::new();
        if pdf_extract::output_doc_page(&doc, &mut pdf_extract::PlainTextOutput::new(&mut s), page).is_err() {
            break;
        }
        out.push(s);
    }
    Ok(out)
}

/// The text extractor looks up a page's inherited settings along `Parent` with a recursive call per step: cut chains
/// that lead back to themselves, or are absurdly long.
fn cut_parent_loops(doc: &mut Document) {
    let mut cut = Vec::new();
    for page in doc.get_pages().into_values() {
        let (mut cur, mut seen) = (page, HashSet::new());
        while let Ok(up) = doc
            .get_dictionary(cur)
            .and_then(|d| d.get(b"Parent"))
            .and_then(Object::as_reference)
        {
            seen.insert(cur);
            if seen.contains(&up) || seen.len() > 256 {
                cut.push(cur);
                break;
            }
            cur = up;
        }
    }
    for id in cut {
        // `get_dictionary` follows references; so does this.
        let id = doc.dereference(&Object::Reference(id)).ok().and_then(|(i, _)| i).unwrap_or(id);
        if let Ok(d) = doc.get_object_mut(id).and_then(Object::as_dict_mut) {
            d.remove(b"Parent");
        }
    }
}

/// Deepest nesting of forms the text extractor is given (one recursive call each), and how much content all pages may
/// draw, forms counted each time they are drawn.
const MAX_FORM_DEPTH: usize = 24;
const MAX_DRAWN_FORMS: usize = 1_000_000;

struct Forms<'a> {
    doc: &'a Document,
    /// The names a stream draws, and its size.
    draws: HashMap<ObjectId, (Rc<Vec<Vec<u8>>>, u64)>,
    path: Vec<ObjectId>,
    drawn: usize,
    bytes: u64,
    /// Forms, and names they must not draw.
    cut: HashMap<ObjectId, HashSet<Vec<u8>>>,
}

fn drawn_names(content: &[u8]) -> Vec<Vec<u8>> {
    let Ok(c) = lopdf::content::Content::decode(content) else {
        return Vec::new();
    };
    let mut v = Vec::new();
    for op in &c.operations {
        if let ("Do", Some(Object::Name(n))) = (op.operator.as_str(), op.operands.first()) {
            v.push(n.clone());
        }
    }
    v
}

fn plain(st: &Stream) -> Vec<u8> {
    st.decompressed_content().unwrap_or_else(|_| st.content.clone())
}

impl<'a> Forms<'a> {
    fn spend(&mut self, n: u64) -> Result<(), String> {
        self.drawn += 1;
        self.bytes += n;
        if self.drawn > MAX_DRAWN_FORMS || self.bytes > MAX_TOTAL_STREAMS {
            return Err("the PDF draws an absurd amount of content".into());
        }
        Ok(())
    }

    /// Follows the drawn forms the way the text extractor does.
    fn walk(&mut self, resources: &'a Dictionary, names: &[Vec<u8>]) -> Result<(), String> {
        for name in names {
            let doc = self.doc;
            let entry = resources
                .get(b"XObject")
                .and_then(|x| doc.dereference(x))
                .and_then(|(_, x)| x.as_dict());
            let Ok((Some(id), Object::Stream(st))) = entry.and_then(|x| x.get(name)).and_then(|x| doc.dereference(x)) else {
                continue;
            };
            if let Some(&from) = self.path.last() {
                if self.cut.get(&from).is_some_and(|c| c.contains(name)) {
                    continue;
                }
                if self.path.contains(&id) || self.path.len() >= MAX_FORM_DEPTH {
                    self.cut.entry(from).or_default().insert(name.clone());
                    continue;
                }
            }
            let (inner, size) = self.draws.entry(id).or_insert_with(|| {
                let c = plain(st);
                (Rc::new(drawn_names(&c)), c.len() as u64)
            });
            let (inner, size) = (inner.clone(), *size);
            self.spend(size)?;
            let res = st
                .dict
                .get(b"Resources")
                .and_then(|r| doc.dereference(r))
                .and_then(|(_, r)| r.as_dict());
            self.path.push(id);
            self.walk(res.unwrap_or(resources), &inner)?;
            self.path.pop();
        }
        Ok(())
    }
}

/// The text extractor follows forms (content that other content draws) with a recursive call each: take the drawing
/// that closes a loop out of a form that ends up drawing itself, and refuse a file whose forms multiply without end.
fn cut_form_loops(doc: &mut Document) -> Result<(), String> {
    let cut = {
        let doc = &*doc;
        let mut f = Forms {
            doc,
            draws: HashMap::new(),
            path: Vec::new(),
            drawn: 0,
            bytes: 0,
            cut: HashMap::new(),
        };
        let mut sizes: HashMap<ObjectId, u64> = HashMap::new();
        for page in doc.get_pages().into_values() {
            // A page may list the same stream any number of times.
            for id in doc.get_page_contents(page) {
                let n = *sizes.entry(id).or_insert_with(|| {
                    doc.get_object(id)
                        .and_then(Object::as_stream)
                        .map_or(0, |s| inflated_len(s, MAX_STREAM))
                });
                f.spend(n)?;
            }
            let Some(&res) = page_resources(doc, page).first() else { continue };
            // Nothing to follow without forms (images are XObjects too).
            let Ok(xo) = res.get(b"XObject").and_then(|x| doc.dereference(x)).and_then(|(_, x)| x.as_dict()) else {
                continue;
            };
            let forms = |v: &Object| matches!(doc.dereference(v), Ok((_, Object::Stream(s))) if !is_image(s));
            if !xo.iter().any(|(_, v)| forms(v)) {
                continue;
            }
            let names = drawn_names(&doc.get_page_content(page).unwrap_or_default());
            f.walk(res, &names)?;
        }
        f.cut
    };
    for (id, names) in cut {
        let Ok(st) = doc.get_object_mut(id).and_then(Object::as_stream_mut) else {
            continue;
        };
        let Ok(mut c) = lopdf::content::Content::decode(&plain(st)) else {
            continue;
        };
        c.operations
            .retain(|op| !(op.operator == "Do" && matches!(op.operands.first(), Some(Object::Name(n)) if names.contains(n))));
        st.set_plain_content(c.encode().unwrap_or_default());
    }
    Ok(())
}

pub(super) struct PageImage {
    pub page: u32,
    pub bytes: Vec<u8>,
    pub mime: &'static str,
}

pub(super) struct Scan {
    pub pages: Vec<PageImage>,
    /// Pages in the document.
    pub total: usize,
}

/// The image of each of the first pages that have one, at most `max`.
pub(super) fn scan(bytes: &[u8], max: usize) -> Result<Scan, String> {
    let doc = load(bytes)?;
    if doc.is_encrypted() {
        return Err("the PDF is encrypted".into());
    }
    check_doc(&doc)?;
    let pages = doc.get_pages();
    let mut out = Vec::new();
    let mut first_err: Option<String> = None;
    for (&no, &id) in pages.iter().take(MAX_SCAN_PAGES) {
        if out.len() >= max {
            break;
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| page_image(&doc, id))) {
            Ok(Ok(Some((bytes, mime)))) => out.push(PageImage { page: no, bytes, mime }),
            Ok(Ok(None)) => {}
            Ok(Err(e)) => {
                first_err.get_or_insert(format!("page {no}: {e}"));
            }
            Err(_) => {
                first_err.get_or_insert(format!("page {no}: the image could not be read"));
            }
        }
    }
    if out.is_empty() {
        return Err(first_err.unwrap_or_else(|| "it has no text layer and no page images".into()));
    }
    if out.iter().map(|p| p.bytes.len()).sum::<usize>() > MAX_SCAN_BYTES {
        return Err(format!("its page images add up to more than {} MiB", MAX_SCAN_BYTES >> 20));
    }
    Ok(Scan {
        pages: out,
        total: pages.len(),
    })
}

fn int(doc: &Document, d: &Dictionary, key: &[u8]) -> Option<i64> {
    let (_, o) = doc.dereference(d.get(key).ok()?).ok()?;
    o.as_i64().ok()
}

/// The XObject resources of a page: its own and those inherited from the page tree.
fn page_resources(doc: &Document, page: ObjectId) -> Vec<&Dictionary> {
    let mut out = Vec::new();
    let (mut cur, mut seen) = (Some(page), HashSet::new());
    while let Some(id) = cur {
        if !seen.insert(id) || seen.len() > 64 {
            break;
        }
        let Ok(d) = doc.get_dictionary(id) else { break };
        if let Some(r) = d
            .get(b"Resources")
            .ok()
            .and_then(|r| doc.dereference(r).ok())
            .and_then(|(_, o)| o.as_dict().ok())
        {
            out.push(r);
        }
        cur = d.get(b"Parent").and_then(Object::as_reference).ok();
    }
    out
}

/// The named XObject stream of the first resource dictionary that has it.
fn xobject<'a>(doc: &'a Document, resources: &[&'a Dictionary], name: &[u8]) -> Option<&'a Stream> {
    resources.iter().find_map(|r| {
        let xo = doc.dereference(r.get(b"XObject").ok()?).ok()?.1.as_dict().ok()?;
        doc.dereference(xo.get(name).ok()?).ok()?.1.as_stream().ok()
    })
}

/// The images a content stream paints, following the Form XObjects it paints (nearest resources first).
fn painted<'a>(doc: &'a Document, resources: &[&'a Dictionary], content: &[u8], depth: usize, out: &mut Vec<&'a Stream>) {
    let Ok(c) = lopdf::content::Content::decode(content) else { return };
    for op in &c.operations {
        let (true, Some(Object::Name(name))) = (op.operator == "Do", op.operands.first()) else {
            continue;
        };
        let Some(st) = xobject(doc, resources, name) else { continue };
        match st.dict.get(b"Subtype").and_then(Object::as_name) {
            Ok(b"Image") => out.push(st),
            Ok(b"Form") if depth < 4 => {
                let mut inner: Vec<&Dictionary> = Vec::new();
                if let Some(r) = st
                    .dict
                    .get(b"Resources")
                    .ok()
                    .and_then(|r| doc.dereference(r).ok())
                    .and_then(|(_, o)| o.as_dict().ok())
                {
                    inner.push(r);
                }
                inner.extend(resources.iter().copied());
                if let Ok(body) = decoded(st, MAX_STREAM) {
                    painted(doc, &inner, &body, depth + 1, out);
                }
            }
            _ => {}
        }
    }
}

/// Image streams among `resources`' XObjects, looking one level into Form XObjects (and a few more for nesting).
fn collect_images<'a>(doc: &'a Document, resources: &'a Dictionary, depth: usize, out: &mut Vec<&'a Stream>) {
    let Some(xobjects) = resources
        .get(b"XObject")
        .ok()
        .and_then(|x| doc.dereference(x).ok())
        .and_then(|(_, o)| o.as_dict().ok())
    else {
        return;
    };
    for (_, v) in xobjects.iter() {
        let Some(st) = doc.dereference(v).ok().and_then(|(_, o)| o.as_stream().ok()) else {
            continue;
        };
        match st.dict.get(b"Subtype").and_then(Object::as_name) {
            Ok(b"Image") => out.push(st),
            Ok(b"Form") if depth < 4 => {
                if let Some(r) = st
                    .dict
                    .get(b"Resources")
                    .ok()
                    .and_then(|r| doc.dereference(r).ok())
                    .and_then(|(_, o)| o.as_dict().ok())
                {
                    collect_images(doc, r, depth + 1, out);
                }
            }
            _ => {}
        }
    }
}

/// The largest image of a page (a stencil mask is not a picture), as file bytes and their MIME type.
fn page_image(doc: &Document, page: ObjectId) -> Result<Option<(Vec<u8>, &'static str)>, String> {
    let resources = page_resources(doc, page);
    let mut images = Vec::new();
    // The images the page paints (`Do`), not every image its resources list: resources inherited from the page tree
    // can name the images of other pages. Without a readable content stream, fall back to the listed ones.
    match doc
        .get_page_content(page)
        .ok()
        .filter(|c| lopdf::content::Content::decode(c).is_ok())
    {
        Some(content) => painted(doc, &resources, &content, 0, &mut images),
        None => {
            for r in &resources {
                collect_images(doc, r, 0, &mut images);
            }
        }
    }
    let size = |s: &&Stream| int(doc, &s.dict, b"Width").unwrap_or(0) * int(doc, &s.dict, b"Height").unwrap_or(0);
    images.retain(|s| !s.dict.get(b"ImageMask").and_then(Object::as_bool).unwrap_or(false));
    let Some(best) = images.iter().max_by_key(|s| size(s)) else {
        return Ok(None);
    };
    if size(best) < MIN_AREA {
        return Ok(None);
    }
    let (w, h) = (
        int(doc, &best.dict, b"Width").unwrap_or(0),
        int(doc, &best.dict, b"Height").unwrap_or(0),
    );
    image_file(doc, best, w, h).map(Some)
}

fn image_file(doc: &Document, st: &Stream, w: i64, h: i64) -> Result<(Vec<u8>, &'static str), String> {
    let filters: Vec<Vec<u8>> = st.filters().map(|f| f.iter().map(|n| n.to_vec()).collect()).unwrap_or_default();
    for f in &filters {
        match f.as_slice() {
            b"CCITTFaxDecode" | b"CCF" => return Err("the scan uses CCITT fax compression, which is not supported yet".into()),
            b"JBIG2Decode" => return Err("the scan uses JBIG2 compression, which is not supported yet".into()),
            b"JPXDecode" => return Err("the scan uses JPEG 2000, which is not supported yet".into()),
            b"RunLengthDecode" | b"RL" | b"Crypt" => return Err("the scan uses an unsupported compression".into()),
            _ => {}
        }
    }
    if filters.last().map(Vec::as_slice) == Some(b"DCTDecode") || filters.last().map(Vec::as_slice) == Some(b"DCT") {
        if filters.len() != 1 {
            return Err("the scan's JPEG is wrapped in another filter".into());
        }
        check_jpeg(&st.content)?;
        return Ok((st.content.clone(), "image/jpeg"));
    }
    if w <= 0 || h <= 0 || w * h > MAX_PIXELS {
        return Err(format!("image of {w}x{h} pixels is out of range"));
    }
    // Raw pixels: at most 4 components of 16 bits per pixel, plus slack for predictor rows.
    let data = decoded(st, (w as u64 * h as u64 * 8 + (64 << 10)).min(MAX_STREAM * 2))
        .map_err(|e| format!("the pixel data could not be decoded ({e})"))?;
    Ok((raw_to_png(doc, st, w as usize, h as usize, &data)?, "image/png"))
}

/// A JPEG the server can decode: not CMYK / YCCK (four components).
fn check_jpeg(d: &[u8]) -> Result<(), String> {
    if !d.starts_with(&[0xFF, 0xD8]) {
        return Err("the scan's JPEG data is damaged".into());
    }
    let mut p = 2;
    while p + 4 <= d.len() {
        if d[p] != 0xFF {
            p += 1;
            continue;
        }
        let m = d[p + 1];
        if m == 0xFF || (0xD0..=0xD8).contains(&m) || m == 0x01 {
            p += if m == 0xFF { 1 } else { 2 };
            continue;
        }
        let len = u16::from_be_bytes([d[p + 2], d[p + 3]]) as usize;
        if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
            return match d.get(p + 9) {
                Some(4) => Err("the scan is a CMYK JPEG, which is not supported yet".into()),
                Some(_) => Ok(()),
                None => Err("the scan's JPEG data is damaged".into()),
            };
        }
        p += 2 + len;
    }
    Err("the scan's JPEG data is damaged".into())
}

enum Cs {
    Gray,
    Rgb,
    Cmyk,
    /// base space, palette bytes of that space, highest index
    Indexed(Box<Cs>, Vec<u8>, usize),
}

impl Cs {
    fn comps(&self) -> usize {
        match self {
            Cs::Gray | Cs::Indexed(..) => 1,
            Cs::Rgb => 3,
            Cs::Cmyk => 4,
        }
    }
}

fn color_space(doc: &Document, o: &Object, depth: usize) -> Result<Cs, String> {
    let bad = || "the scan's colour space is not supported".to_string();
    if depth > 4 {
        return Err(bad());
    }
    let (_, o) = doc.dereference(o).map_err(|_| bad())?;
    match o {
        Object::Name(n) => match n.as_slice() {
            b"DeviceGray" | b"G" | b"CalGray" => Ok(Cs::Gray),
            b"DeviceRGB" | b"RGB" | b"CalRGB" => Ok(Cs::Rgb),
            b"DeviceCMYK" | b"CMYK" => Ok(Cs::Cmyk),
            _ => Err(bad()),
        },
        Object::Array(a) => {
            let name = a.first().and_then(|n| n.as_name().ok()).ok_or_else(bad)?;
            match name {
                b"CalGray" => Ok(Cs::Gray),
                b"CalRGB" => Ok(Cs::Rgb),
                b"ICCBased" => {
                    let st = a
                        .get(1)
                        .and_then(|r| doc.dereference(r).ok())
                        .and_then(|(_, o)| o.as_stream().ok())
                        .ok_or_else(bad)?;
                    match int(doc, &st.dict, b"N") {
                        Some(1) => Ok(Cs::Gray),
                        Some(3) => Ok(Cs::Rgb),
                        Some(4) => Ok(Cs::Cmyk),
                        _ => Err(bad()),
                    }
                }
                b"Indexed" | b"I" => {
                    let base = color_space(doc, a.get(1).ok_or_else(bad)?, depth + 1)?;
                    if matches!(base, Cs::Indexed(..)) {
                        return Err(bad());
                    }
                    let hival = a
                        .get(2)
                        .and_then(|h| h.as_i64().ok())
                        .filter(|h| (0..=255).contains(h))
                        .ok_or_else(bad)? as usize;
                    let table = match a.get(3).and_then(|l| doc.dereference(l).ok()).map(|(_, o)| o) {
                        Some(Object::String(s, _)) => s.clone(),
                        Some(Object::Stream(st)) => decoded(st, 1 << 20).map_err(|_| bad())?,
                        _ => return Err(bad()),
                    };
                    Ok(Cs::Indexed(Box::new(base), table, hival))
                }
                _ => Err(bad()),
            }
        }
        _ => Err(bad()),
    }
}

/// One sample of `bpc` bits at index `i` of a packed row.
fn sample(row: &[u8], i: usize, bpc: usize) -> u32 {
    match bpc {
        8 => row[i] as u32,
        16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]) as u32,
        _ => {
            let bit = i * bpc;
            ((row[bit / 8] >> (8 - bpc - bit % 8)) as u32) & ((1 << bpc) - 1)
        }
    }
}

fn raw_to_png(doc: &Document, st: &Stream, w: usize, h: usize, data: &[u8]) -> Result<Vec<u8>, String> {
    let bpc = int(doc, &st.dict, b"BitsPerComponent").unwrap_or(8) as usize;
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        return Err(format!("{bpc} bits per component is not supported"));
    }
    let cs = match st.dict.get(b"ColorSpace") {
        Ok(o) => color_space(doc, o, 0)?,
        Err(_) => return Err("the scan has no colour space".into()),
    };
    let comps = cs.comps();
    let stride = (w * comps * bpc).div_ceil(8);
    if data.len() < stride * h {
        return Err("the pixel data is shorter than the image size".into());
    }
    // /Decode [1 0] inverts a gray image.
    let invert = matches!(cs, Cs::Gray)
        && st
            .dict
            .get(b"Decode")
            .ok()
            .and_then(|d| doc.dereference(d).ok())
            .and_then(|(_, o)| o.as_array().ok())
            .is_some_and(|a| a.len() >= 2 && a[0].as_float().unwrap_or(0.0) > a[1].as_float().unwrap_or(1.0));
    let max = (1u32 << bpc) - 1;
    let scale = |v: u32| -> u8 { (v * 255 / max) as u8 };
    let cmyk = |c: u8, m: u8, y: u8, k: u8| -> [u8; 3] {
        let f = |v: u8| ((255 - v as u32) * (255 - k as u32) / 255) as u8;
        [f(c), f(m), f(y)]
    };
    let mut buf = std::io::Cursor::new(Vec::new());
    let png = image::ImageFormat::Png;
    if matches!(cs, Cs::Gray) {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            let row = &data[y * stride..(y + 1) * stride];
            px.extend((0..w).map(|x| {
                let v = scale(sample(row, x, bpc));
                if invert {
                    255 - v
                } else {
                    v
                }
            }));
        }
        let img = image::GrayImage::from_raw(w as u32, h as u32, px).ok_or("bad image size")?;
        image::DynamicImage::ImageLuma8(img)
            .write_to(&mut buf, png)
            .map_err(|e| e.to_string())?;
    } else {
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let row = &data[y * stride..(y + 1) * stride];
            for x in 0..w {
                match &cs {
                    Cs::Rgb => px.extend((0..3).map(|c| scale(sample(row, 3 * x + c, bpc)))),
                    Cs::Cmyk => {
                        let v: Vec<u8> = (0..4).map(|c| scale(sample(row, 4 * x + c, bpc))).collect();
                        px.extend(cmyk(v[0], v[1], v[2], v[3]));
                    }
                    Cs::Indexed(base, table, hival) => {
                        let i = (sample(row, x, bpc) as usize).min(*hival);
                        let n = base.comps();
                        let e = table
                            .get(i * n..(i + 1) * n)
                            .ok_or("the palette is shorter than its highest index")?;
                        match **base {
                            Cs::Gray => px.extend([e[0]; 3]),
                            Cs::Rgb => px.extend(&e[..3]),
                            Cs::Cmyk => px.extend(cmyk(e[0], e[1], e[2], e[3])),
                            Cs::Indexed(..) => unreachable!(),
                        }
                    }
                    Cs::Gray => unreachable!(),
                }
            }
        }
        let img = image::RgbImage::from_raw(w as u32, h as u32, px).ok_or("bad image size")?;
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, png)
            .map_err(|e| e.to_string())?;
    }
    Ok(buf.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/pdf")
                .join(name),
        )
        .unwrap()
    }

    /// The first page image of a fixture, decoded.
    fn first(name: &str) -> image::DynamicImage {
        let scan = scan(&fixture(name), 8).unwrap_or_else(|e| panic!("{name}: {e}"));
        image::load_from_memory(&scan.pages[0].bytes).unwrap()
    }

    #[test]
    fn raw_pixels_come_out_exactly() {
        // 1 bit per pixel, gray: 10 px squares, white first.
        let g = first("gray1.pdf").to_luma8();
        assert_eq!(g.dimensions(), (500, 400));
        assert_eq!(
            (g.get_pixel(5, 5).0[0], g.get_pixel(15, 5).0[0], g.get_pixel(15, 15).0[0]),
            (255, 0, 255)
        );
        // RGB through the PNG "Sub" predictor.
        let c = first("rgb8-predictor.pdf").to_rgb8();
        assert_eq!(c.get_pixel(100, 50).0, [100, 50, 150]);
        assert_eq!(c.get_pixel(300, 200).0, [44, 200, 244]);
        // 4-bit indexed colour: index (x / 25 + y / 25) % 16 into a palette of (16 i, 255 - 16 i, 37 i mod 256).
        let c = first("indexed4.pdf").to_rgb8();
        assert_eq!(c.get_pixel(30, 60).0, [48, 207, 111]);
        assert_eq!(
            c.get_pixel(499, 399).0,
            [32, 223, 74] // index 34 % 16 = 2: (2 * 16, 255 - 2 * 16, 2 * 37)
        );
        // /Decode [1 0] inverts.
        let g = first("gray8-inverted.pdf").to_luma8();
        assert_eq!((g.get_pixel(0, 0).0[0], g.get_pixel(499, 0).0[0]), (255, 0));
        // CMYK magenta + yellow is red; ICCBased with N 3 is RGB.
        assert_eq!(first("cmyk8.pdf").to_rgb8().get_pixel(7, 7).0, [255, 0, 0]);
        assert_eq!(first("icc-rgb.pdf").to_rgb8().get_pixel(7, 7).0, [10, 200, 30]);
    }

    #[test]
    fn jpeg_scans_pass_through_untouched() {
        let s = scan(&fixture("scan-jpeg.pdf"), 8).unwrap();
        assert_eq!((s.pages.len(), s.total), (3, 3));
        assert_eq!(s.pages.iter().map(|p| p.page).collect::<Vec<_>>(), [1, 2, 3]);
        for p in &s.pages {
            assert_eq!(p.mime, "image/jpeg");
            assert!(p.bytes.starts_with(&[0xFF, 0xD8]));
            assert_eq!(image::load_from_memory(&p.bytes).unwrap().to_luma8().dimensions(), (480, 640));
        }
    }

    #[test]
    fn inherited_resources_forms_and_the_largest_image() {
        // Page 1: a 40x40 logo and the page image (100); page 2: its image inside a Form XObject (150); page 3: none.
        let s = scan(&fixture("inherited.pdf"), 8).unwrap();
        assert_eq!((s.pages.len(), s.total), (2, 3));
        let v = |i: usize| image::load_from_memory(&s.pages[i].bytes).unwrap().to_luma8().get_pixel(9, 9).0[0];
        assert_eq!((s.pages[0].page, v(0)), (1, 100));
        assert_eq!((s.pages[1].page, v(1)), (2, 150));
    }

    #[test]
    fn page_cap_and_total() {
        let s = scan(&fixture("twelve-pages.pdf"), 8).unwrap();
        assert_eq!((s.pages.len(), s.total), (8, 12));
        let last = image::load_from_memory(&s.pages[7].bytes).unwrap().to_luma8().get_pixel(0, 0).0[0];
        assert_eq!(last, 160);
        assert_eq!(scan(&fixture("twelve-pages.pdf"), 3).unwrap().pages.len(), 3);
    }

    #[test]
    fn fax_jbig2_and_jpx_scans_are_refused_by_name() {
        for (f, word) in [("ccitt.pdf", "CCITT"), ("jbig2.pdf", "JBIG2"), ("jpx.pdf", "JPEG 2000")] {
            let e = scan(&fixture(f), 8).err().unwrap_or_else(|| panic!("{f} was read"));
            assert!(e.starts_with("page 1: ") && e.contains(word), "{f}: {e}");
        }
        // A stencil mask is no picture.
        assert!(scan(&fixture("stencil.pdf"), 8).err().unwrap().contains("no page images"));
    }

    /// Damaged PDFs give an error or fewer pages, never a panic.
    #[test]
    fn damaged_pdfs_do_not_panic() {
        for name in ["scan-jpeg.pdf", "indexed4.pdf", "inherited.pdf", "rgb8-predictor.pdf"] {
            let good = fixture(name);
            let mut seed = 0x9E3779B9u32;
            for round in 0..80 {
                let mut bad = good.clone();
                for _ in 0..(1 + round % 9) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let at = (seed >> 8) as usize % bad.len();
                    bad[at] = (seed >> 3) as u8;
                }
                let _ = scan(&bad, 8);
            }
            let _ = scan(&good[..good.len() / 2], 8);
        }
    }

    /// A one-page-less PDF whose only stream is a Flate bomb of `n` zero bytes (a few hundred KB encoded).
    fn pdf_with_inflating_stream(n: usize) -> Vec<u8> {
        use std::io::Write;
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        let zeros = vec![0u8; 1 << 20];
        for _ in 0..n >> 20 {
            enc.write_all(&zeros).unwrap();
        }
        let packed = enc.finish().unwrap();
        let mut doc = Document::with_version("1.5");
        let mut dict = Dictionary::new();
        dict.set("Filter", "FlateDecode");
        let id = doc.add_object(Stream::new(dict, packed));
        let mut cat = Dictionary::new();
        cat.set("Type", "Catalog");
        cat.set("Bomb", Object::Reference(id));
        let cat = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat));
        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    #[test]
    fn inflating_streams_are_refused_before_they_are_expanded() {
        let bomb = pdf_with_inflating_stream((MAX_STREAM as usize) + (8 << 20));
        assert!(bomb.len() < 1 << 20, "the bomb itself is small: {} bytes", bomb.len());
        let err = page_texts(&bomb).unwrap_err();
        assert!(err.contains("inflates"), "{err}");
        assert!(scan(&bomb, 8).is_err());
        // The same shape under the limit is fine.
        assert!(page_texts(&pdf_with_inflating_stream(8 << 20)).is_ok());
    }
}
