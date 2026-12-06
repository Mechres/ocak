//! Page images of a scanned PDF. A scanner stores each page as one image, so there is nothing to render: the image of
//! each page is taken out and handed to a vision model. DCT (JPEG) streams pass through untouched; Flate / LZW /
//! ASCII85 pixel data (gray, RGB, CMYK or indexed colour, 1 to 16 bits) is re-encoded as PNG. CCITT fax, JBIG2 and
//! JPEG 2000 (common in black-and-white scans) are refused by name.
use lopdf::{Dictionary, Document, Object, Stream};
use std::collections::HashSet;

/// A page image must have at least this many pixels (smaller ones are logos, stamps, bullets).
const MIN_AREA: i64 = 160_000;
/// Largest image decoded from raw pixels (RGB in memory is three times this).
const MAX_PIXELS: i64 = 40 << 20;
/// How many pages are looked at to find `max` page images (pages without one are skipped).
const MAX_SCAN_PAGES: usize = 64;
/// Largest decoded content stream / form XObject, and the sum over a document's streams (`check_streams`).
const MAX_STREAM: u64 = 128 << 20;
const MAX_TOTAL_STREAMS: u64 = 1 << 30;
/// Most bytes of page images one document may hand to the model (they are cached, and base64 doubles them in the
/// request): real scans are a few MB a page.
const MAX_SCAN_BYTES: usize = 64 << 20;

/// Decoded size of a Flate stream without keeping it: stops one byte past `limit`.
fn flate_len(st: &Stream, limit: u64) -> u64 {
    use std::io::Read;
    let mut n = 0u64;
    let mut buf = [0u8; 64 << 10];
    let mut dec = flate2::read::ZlibDecoder::new(st.content.as_slice()).take(limit + 1);
    while let Ok(k) = dec.read(&mut buf) {
        if k == 0 {
            break;
        }
        n += k as u64;
    }
    n
}

/// `Stream::decompressed_content` (which has no output limit: a few KB of Flate can inflate to gigabytes) after a
/// bounded dry run. Only unfiltered and single-FlateDecode streams are decoded; chains are refused, since their
/// inflated size cannot be checked without decoding the first stage.
fn decoded(st: &Stream, limit: u64) -> Result<Vec<u8>, String> {
    match st.filters() {
        Err(_) => Ok(st.content.clone()),
        Ok(f) if f.len() == 1 && f[0] == b"FlateDecode" => {
            if flate_len(st, limit) > limit {
                return Err(format!("a stream inflates to more than {} MiB", limit >> 20));
            }
            st.decompressed_content().map_err(|e| e.to_string())
        }
        Ok(_) => Err("the stream uses a filter chain that is not supported".into()),
    }
}

/// Rejects a PDF with a stream (or streams in all) that inflates to an absurd size, before the text extractor, which
/// inflates through lopdf without a limit, sees it.
pub(super) fn check_streams(bytes: &[u8]) -> Result<(), String> {
    let doc = std::panic::catch_unwind(|| Document::load_mem(bytes))
        .map_err(|_| "the PDF could not be parsed".to_string())?
        .map_err(|e| format!("the PDF could not be read ({e})"))?;
    check_doc(&doc)
}

fn check_doc(doc: &Document) -> Result<(), String> {
    let mut total = 0u64;
    for obj in doc.objects.values() {
        if let Object::Stream(st) = obj {
            // Images are inflated only by `decoded`, under a limit from their declared size.
            if st.dict.get(b"Subtype").and_then(Object::as_name).is_ok_and(|n| n == b"Image") {
                continue;
            }
            if let Ok(f) = st.filters() {
                if f.len() == 1 && f[0] == b"FlateDecode" {
                    let n = flate_len(st, MAX_STREAM);
                    if n > MAX_STREAM {
                        return Err(format!("a stream inflates to more than {} MiB", MAX_STREAM >> 20));
                    }
                    total += n;
                    if total > MAX_TOTAL_STREAMS {
                        return Err("the PDF inflates to more than 1 GiB of stream data".into());
                    }
                }
            }
        }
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
    // The parser panics on some malformed files: contain it.
    let doc = std::panic::catch_unwind(|| Document::load_mem(bytes))
        .map_err(|_| "the PDF could not be parsed".to_string())?
        .map_err(|e| format!("the PDF could not be read ({e})"))?;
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
fn page_resources(doc: &Document, page: lopdf::ObjectId) -> Vec<&Dictionary> {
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
fn page_image(doc: &Document, page: lopdf::ObjectId) -> Result<Option<(Vec<u8>, &'static str)>, String> {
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
        let err = check_streams(&bomb).unwrap_err();
        assert!(err.contains("inflates"), "{err}");
        assert!(scan(&bomb, 8).is_err());
        // The same shape under the limit is fine.
        assert!(check_streams(&pdf_with_inflating_stream(8 << 20)).is_ok());
    }
}
