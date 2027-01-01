//! Documents attached to chat messages: OpenAI `file` / `input_file` content parts and Anthropic `document` blocks
//! (inline data only; the server never fetches URLs or stored file ids). Their text replaces them as a text part, so
//! every model, native or bridged, reads them like typed text:
//!
//! - PDF: the text layer, page by page (`[page N]` markers). A scanned PDF has none: for a model with image input its
//!   page images are sent instead (`pdfimg`), otherwise it is refused with a hint.
//! - Office Open XML: DOCX (paragraphs, tables), XLSX (`[sheet NAME]` blocks of tab-separated rows), PPTX (`[slide N]`
//!   blocks with speaker notes); OpenDocument ODT / ODS / ODP the same way; EPUB chapters in reading order.
//! - RTF (code pages and Unicode escapes), HTML (to readable text).
//! - Text: UTF-8 (BOM or not) or UTF-16 with a BOM: plain text, Markdown, CSV, JSON, source code.
//! - Legacy binary Office files: Word 97-2003 `.doc`, Excel 97-2003 `.xls` (`[sheet NAME]` blocks), PowerPoint
//!   97-2003 `.ppt` (`[slide N]` blocks with notes). Older (Word 6 / Excel 5) and encrypted ones are refused with a hint.
mod html;
mod legacy;
mod office;
mod pdfimg;
mod rtf;
mod xml;
mod zip;

use base64::Engine as _;
use serde_json::Value;
use std::sync::{Arc, Mutex, OnceLock};

/// Largest document accepted (encoded size), and the most characters one document may add to a prompt.
const MAX_DOC_BYTES: usize = 32 << 20;
const MAX_DOC_CHARS: usize = 2_000_000;
/// Bytes of text an extractor may collect before the clean-up that `MAX_DOC_CHARS` is checked after. A small file can name
/// one long text many times.
const MAX_RAW_TEXT: usize = 32 << 20;
/// Documents in one request.
const MAX_DOCS: usize = 16;

fn text_fits(bytes: usize) -> Result<(), String> {
    if bytes > MAX_RAW_TEXT {
        return Err(format!("more than {MAX_DOC_CHARS} characters of text"));
    }
    Ok(())
}

pub(crate) fn is_document_part(p: &Value) -> bool {
    matches!(p.get("type").and_then(|t| t.as_str()), Some("file" | "input_file" | "document"))
}

/// True when any message carries a document part (also inside Anthropic `tool_result` blocks).
pub(crate) fn has_document_parts(messages: &[Value]) -> bool {
    fn any(content: &Value) -> bool {
        content
            .as_array()
            .is_some_and(|parts| parts.iter().any(|p| is_document_part(p) || p.get("content").is_some_and(any)))
    }
    messages.iter().any(|m| m.get("content").is_some_and(any))
}

/// (file name, raw bytes) of one document part.
fn part_bytes(p: &Value) -> Result<(String, Vec<u8>), String> {
    let b64 = |data: &str| -> Result<Vec<u8>, String> {
        // `data:<mime>;base64,<data>` or bare base64.
        let data = match data.strip_prefix("data:") {
            Some(rest) => {
                let (meta, d) = rest.split_once(',').ok_or("malformed data: URL")?;
                if !meta.ends_with(";base64") {
                    return Err("document data: URLs must be base64 encoded".into());
                }
                d
            }
            None => data,
        };
        if data.len() / 4 * 3 > MAX_DOC_BYTES {
            return Err(format!("document larger than {} MiB", MAX_DOC_BYTES >> 20));
        }
        base64::engine::general_purpose::STANDARD
            .decode(data.trim())
            .map_err(|_| "document data is not valid base64".to_string())
    };
    let str_at = |v: &Value, k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
    match p.get("type").and_then(|t| t.as_str()) {
        // OpenAI chat: {"type": "file", "file": {"filename", "file_data" | "file_id"}}
        Some("file") => {
            let f = p.get("file").ok_or("file part without `file`")?;
            if f.get("file_data").is_none() && f.get("file_id").is_some() {
                return Err("uploaded file ids are not supported: send the document inline as `file_data`".into());
            }
            let data = str_at(f, "file_data").ok_or("file part without `file_data`")?;
            Ok((str_at(f, "filename").unwrap_or_else(|| "document".into()), b64(&data)?))
        }
        // OpenAI Responses: {"type": "input_file", "filename", "file_data"}
        Some("input_file") => {
            let data = str_at(p, "file_data").ok_or("input_file part without `file_data` (file ids and URLs are not supported)")?;
            Ok((str_at(p, "filename").unwrap_or_else(|| "document".into()), b64(&data)?))
        }
        // Anthropic: {"type": "document", "source": {"type": "base64" | "text", ...}, "title"}
        _ => {
            let src = p.get("source").ok_or("document block without `source`")?;
            let name = str_at(p, "title").unwrap_or_else(|| "document".into());
            match src.get("type").and_then(|t| t.as_str()) {
                Some("base64") => Ok((name, b64(&str_at(src, "data").ok_or("document source without data")?)?)),
                Some("text") => Ok((name, str_at(src, "data").ok_or("document source without data")?.into_bytes())),
                _ => Err("only base64 and text document sources are accepted (the server does not fetch URLs)".into()),
            }
        }
    }
}

/// The text of a document, formatted for the prompt. A scanned PDF has none: see `extract_doc`.
#[cfg(test)]
pub(crate) fn extract(name: &str, bytes: &[u8]) -> Result<String, String> {
    match raw_text(name, bytes)? {
        Raw::Text(text) => wrap(name, &text),
        // The few characters a scan carries (page numbers) are no document.
        Raw::Scan(_) => Err(scan_hint(name)),
    }
}

fn scan_hint(name: &str) -> String {
    format!("{name}: this PDF is a scan (it has no text layer): attach it to a model with image input, or run OCR on it first")
}

/// What a document gives the prompt: its text, or for a scanned PDF the images of its pages.
pub(crate) enum Extracted {
    Text(String),
    Scanned(Scanned),
}

pub(crate) struct Scanned {
    name: String,
    pages: Vec<pdfimg::PageImage>,
    total: usize,
}

/// Most pages of scanned PDFs in one request, apart from the images the client sends itself.
pub(crate) const MAX_SCAN_PAGES: usize = 32;
/// Pages every model with image input takes, also with a small context.
const MIN_SCAN_PAGES: usize = 8;

fn extract_doc(name: &str, bytes: &[u8], scan_pages: usize) -> Result<Extracted, String> {
    match raw_text(name, bytes)? {
        Raw::Text(text) => Ok(Extracted::Text(wrap(name, &text)?)),
        Raw::Scan(weak) => match pdfimg::scan(bytes, scan_pages) {
            Ok(scan) => Ok(Extracted::Scanned(Scanned {
                name: name.to_string(),
                pages: scan.pages,
                total: scan.total,
            })),
            // A short text PDF (a note, a receipt, slides with only titles) has little text and no scanned pages:
            // its text is the document.
            Err(_) if !weak.trim().is_empty() => Ok(Extracted::Text(wrap(name, &weak)?)),
            Err(e) => Err(format!("{name}: this PDF is a scan and its pages could not be read as images: {e}")),
        },
    }
}

/// A document's text, or for a PDF with next to none (page numbers at most) what little there is.
enum Raw {
    Text(String),
    Scan(String),
}

fn raw_text(name: &str, bytes: &[u8]) -> Result<Raw, String> {
    let lower = name.to_ascii_lowercase();
    let text = if bytes.starts_with(b"%PDF") {
        match pdf_text(name, bytes)? {
            (t, false) => t,
            (t, true) => return Ok(Raw::Scan(t)),
        }
    } else if bytes.starts_with(b"PK\x03\x04") {
        zipped_text(bytes).map_err(|e| format!("{name}: {e}"))?
    } else if bytes.starts_with(b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1") {
        // Like the PDF parser, the readers index into untrusted records: contain a panic as an error.
        std::panic::catch_unwind(|| legacy::text(bytes))
            .map_err(|_| format!("{name}: the file could not be parsed"))?
            .map_err(|e| format!("{name}: {e}"))?
    } else if bytes.starts_with(b"{\\rtf") {
        rtf::to_text(bytes)
    } else {
        let t = plain_text(bytes).ok_or_else(|| {
            format!("{name}: unsupported document (PDF, Office / OpenDocument, EPUB, RTF, HTML and text files are read; this looks binary)")
        })?;
        let head: String = t.trim_start().chars().take(64).collect::<String>().to_ascii_lowercase();
        let is_html = [".html", ".htm", ".xhtml"].iter().any(|e| lower.ends_with(e))
            || head.starts_with("<!doctype html")
            || head.starts_with("<html");
        if is_html {
            html::to_text(&t)
        } else {
            t
        }
    };
    Ok(Raw::Text(text))
}

fn safe_name(name: &str) -> String {
    // The name goes into an attribute: no quotes, angle brackets or line breaks.
    name.chars()
        .filter(|c| !matches!(c, '"' | '<' | '>' | '\n' | '\r'))
        .take(120)
        .collect()
}

/// Normalizes `text`, checks its size and puts it in the `<document>` wrapper.
fn wrap(name: &str, text: &str) -> Result<String, String> {
    let text = normalize(text);
    if text.trim().is_empty() {
        return Err(format!("{name}: no text in this document"));
    }
    if text.chars().count() > MAX_DOC_CHARS {
        return Err(format!("{name}: more than {MAX_DOC_CHARS} characters of text"));
    }
    Ok(format!("<document name=\"{}\">\n{text}\n</document>", safe_name(name)))
}

/// The text layer by pages, and whether there is next to none of it (a scan carries at most a page number per page:
/// four characters or fewer on average, and under 400 in all).
fn pdf_text(name: &str, bytes: &[u8]) -> Result<(String, bool), String> {
    let pages = pdfimg::page_texts(bytes).map_err(|e| format!("{name}: {e}"))?;
    let chars: usize = pages.iter().map(|p| p.chars().filter(|c| !c.is_whitespace()).count()).sum();
    let scan_like = chars < 400 && chars <= 4 * pages.len();
    let mut out = String::new();
    for (i, p) in pages.iter().enumerate() {
        if pages.len() > 1 {
            out.push_str(&format!("[page {}]\n", i + 1));
        }
        out.push_str(p.trim());
        out.push_str("\n\n");
    }
    Ok((out, scan_like))
}

fn plain_text(bytes: &[u8]) -> Option<String> {
    if let Some(rest) = bytes.strip_prefix(b"\xEF\xBB\xBF") {
        return std::str::from_utf8(rest).ok().map(str::to_string);
    }
    let utf16 = |le: bool, b: &[u8]| -> Option<String> {
        let units: Vec<u16> = b
            .chunks_exact(2)
            .map(|c| {
                if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                }
            })
            .collect();
        String::from_utf16(&units).ok()
    };
    if let Some(rest) = bytes.strip_prefix(b"\xFF\xFE") {
        return utf16(true, rest);
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFE\xFF") {
        return utf16(false, rest);
    }
    let s = std::str::from_utf8(bytes).ok()?;
    // NULs and other control characters (besides whitespace) mean a binary file that happens to be valid UTF-8.
    let ctrl = s
        .chars()
        .filter(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t' | '\x0C'))
        .count();
    (ctrl * 100 <= s.len().max(1)).then(|| s.to_string())
}

/// `\r\n` to `\n`, trailing spaces dropped, at most one blank line in a row.
fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank = 0;
    for line in s.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim_matches('\n').to_string()
}

/// The text of a zip-based document, by the parts it contains.
fn zipped_text(bytes: &[u8]) -> Result<String, String> {
    let z = zip::Zip::open(bytes)?;
    if z.has("word/document.xml") {
        return office::docx(&z);
    }
    if z.has("xl/workbook.xml") {
        return office::xlsx(&z);
    }
    if z.has("ppt/presentation.xml") {
        return office::pptx(&z);
    }
    let mime = z.text("mimetype")?.unwrap_or_default();
    match mime.trim() {
        "application/epub+zip" => office::epub(&z),
        m if m.starts_with("application/vnd.oasis.opendocument.") => {
            let kind = m.trim_start_matches("application/vnd.oasis.opendocument.");
            match kind {
                "text" | "spreadsheet" | "presentation" => office::odf(&z, kind),
                other => Err(format!("unsupported OpenDocument type `{other}`")),
            }
        }
        _ => Err("unsupported zip-based document (DOCX, XLSX, PPTX, ODT, ODS, ODP and EPUB are read)".into()),
    }
}

/// `expand_documents` off the async workers (PDF parsing is CPU work); a no-op without document parts.
pub(crate) async fn expand_documents_async(messages: &mut Vec<Value>, scan_pages: usize) -> Result<(), String> {
    if !has_document_parts(messages) {
        return Ok(());
    }
    let mut owned = std::mem::take(messages);
    let (owned, r) = tokio::task::spawn_blocking(move || {
        let r = expand_documents(&mut owned, scan_pages);
        (owned, r)
    })
    .await
    .map_err(|e| e.to_string())?;
    *messages = owned;
    r.map(|_| ())
}

/// Recently extracted documents by content hash (conversations resend the same file every turn).
fn cache() -> &'static Mutex<Vec<([u8; 32], Arc<Extracted>)>> {
    static C: OnceLock<Mutex<Vec<([u8; 32], Arc<Extracted>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

fn extract_cached(name: &str, bytes: &[u8], scan_pages: usize) -> Result<Arc<Extracted>, String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update([0, scan_pages as u8]);
    h.update(bytes);
    let key: [u8; 32] = h.finalize().into();
    if let Some((_, t)) = cache().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key) {
        return Ok(Arc::clone(t));
    }
    let text = Arc::new(extract_doc(name, bytes, scan_pages)?);
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    c.push((key, Arc::clone(&text)));
    if c.len() > 8 {
        c.remove(0);
    }
    Ok(text)
}

/// The parts that stand for a scanned PDF: its page images, each after a `[page N]` marker, inside the document wrapper.
/// `anthropic`: the request is an Anthropic one, whose image blocks differ from the OpenAI `image_url` parts.
fn scanned_parts(s: &Scanned, anthropic: bool, scan_pages: usize, budget: &mut usize) -> Result<Vec<Value>, String> {
    use crate::vision::SCAN_PAGE;
    use serde_json::json;
    if scan_pages == 0 {
        return Err(scan_hint(&s.name));
    }
    if *budget == 0 {
        return Err(format!(
            "{}: a request to this model carries at most {scan_pages} pages of scanned PDFs, and there is no room left for this one",
            s.name
        ));
    }
    let take = s.pages.len().min(*budget);
    *budget -= take;
    let b64 = base64::engine::general_purpose::STANDARD;
    let mut parts = Vec::new();
    for (i, p) in s.pages.iter().take(take).enumerate() {
        let mut label = String::new();
        if i == 0 {
            label.push_str(&format!(
                "<document name=\"{}\">\n[scanned PDF, {} pages",
                safe_name(&s.name),
                s.total
            ));
            if take < s.total {
                label.push_str(&format!("; the first {take} with an image are attached as images"));
            } else {
                label.push_str("; attached as images");
            }
            label.push_str("]\n");
        }
        label.push_str(&format!("[page {}]", p.page));
        parts.push(json!({ "type": "text", "text": label }));
        let data = b64.encode(&p.bytes);
        parts.push(if anthropic {
            json!({ "type": "image", SCAN_PAGE: true, "source": { "type": "base64", "media_type": p.mime, "data": data } })
        } else {
            json!({ "type": "image_url", SCAN_PAGE: true, "image_url": { "url": format!("data:{};base64,{data}", p.mime) } })
        });
    }
    parts.push(json!({ "type": "text", "text": "</document>" }));
    Ok(parts)
}

/// Replaces every document part of `messages` (top level and inside `tool_result` blocks) by a text part with its
/// extracted text; a scanned PDF becomes the images of its pages, at most `scan_pages` per request (0: the model takes no images). Returns how many
/// were replaced; the error is a message for a 400.
pub(crate) fn expand_documents(messages: &mut [Value], scan_pages: usize) -> Result<usize, String> {
    fn walk(content: &mut Value, n: &mut usize, budget: &mut usize, scan_pages: usize) -> Result<(), String> {
        let Some(parts) = content.as_array_mut() else { return Ok(()) };
        let mut out = Vec::with_capacity(parts.len());
        for mut p in std::mem::take(parts) {
            if is_document_part(&p) {
                if *n >= MAX_DOCS {
                    return Err(format!("at most {MAX_DOCS} documents per request"));
                }
                let anthropic = p.get("type").and_then(|t| t.as_str()) == Some("document");
                let (name, bytes) = part_bytes(&p)?;
                match &*extract_cached(&name, &bytes, scan_pages.max(1))? {
                    Extracted::Text(t) => out.push(serde_json::json!({ "type": "text", "text": t })),
                    Extracted::Scanned(s) => out.extend(scanned_parts(s, anthropic, scan_pages, budget)?),
                }
                *n += 1;
            } else {
                if let Some(inner) = p.get_mut("content") {
                    walk(inner, n, budget, scan_pages)?;
                }
                out.push(p);
            }
        }
        *parts = out;
        Ok(())
    }
    let mut budget = scan_pages;
    let mut n = 0;
    for m in messages.iter_mut() {
        if let Some(c) = m.get_mut("content") {
            walk(c, &mut n, &mut budget, scan_pages)?;
        }
    }
    Ok(n)
}

/// Pages of scanned PDFs a request to the model `id` may carry, 0 when it takes no image input.
pub(crate) fn scan_pages(st: &crate::AppState, id: &str) -> usize {
    let Some(e) = st.find_model(id).filter(|e| st.modalities(e).contains(&"image")) else {
        return 0;
    };
    // From the configured context, not the loaded one: the number must not change between the turns of a chat.
    let asked = st.requested_ctx(&e.id, e.n_ctx_train);
    let ctx = if e.n_ctx_train == 0 {
        asked
    } else {
        asked.min(e.n_ctx_train as usize)
    };
    pages_for(ctx, st.cfg.vision_max_tokens)
}

/// As many pages as fit in a quarter of the context.
fn pages_for(ctx: usize, page_tokens: usize) -> usize {
    (ctx / 4 / page_tokens.max(1)).clamp(MIN_SCAN_PAGES, MAX_SCAN_PAGES)
}

#[cfg(test)]
mod hostile;
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pdf_fixture(name: &str) -> Vec<u8> {
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/pdf")
                .join(name),
        )
        .unwrap()
    }

    fn file_part(name: &str, bytes: &[u8]) -> Value {
        json!({ "type": "file", "file": { "filename": name, "file_data": format!("data:application/pdf;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)) } })
    }

    #[test]
    fn a_pdf_with_a_text_layer_is_not_a_scan() {
        let Extracted::Text(t) = extract_doc("t.pdf", &pdf_fixture("text-layer.pdf"), 8).unwrap() else {
            panic!("read as a scan")
        };
        assert!(t.contains("Quarterly report"), "{t}");
    }

    /// A one-line note and slides with only titles carry little text and no page images: their text is the document, for
    /// any model (they are not scans).
    #[test]
    fn short_text_pdfs_are_not_mistaken_for_scans() {
        for (f, want) in [("short-note.pdf", "Short note: pay 40 EUR."), ("short-titles.pdf", "Slide 5")] {
            let bytes = pdf_fixture(f);
            let Extracted::Text(t) = extract_doc(f, &bytes, 8).unwrap() else {
                panic!("{f}: read as a scan")
            };
            assert!(t.contains(want), "{f}: {t}");
            for pages in [0, 8] {
                let mut msgs = vec![json!({ "role": "user", "content": [ file_part(f, &bytes) ] })];
                expand_documents(&mut msgs, pages).unwrap_or_else(|e| panic!("{f} ({pages}): {e}"));
                assert_eq!(msgs[0]["content"][0]["type"], "text");
                assert!(msgs[0]["content"][0]["text"].as_str().unwrap().contains(want));
            }
        }
        // And what a scan-like file with no images and no text at all says.
        assert!(extract("short-note.pdf", &pdf_fixture("short-note.pdf"))
            .unwrap()
            .contains("pay 40 EUR"));
    }

    #[test]
    fn scanned_pdf_becomes_page_images_for_a_vision_model() {
        let scan = pdf_fixture("scan-jpeg.pdf");
        let mut msgs =
            vec![json!({ "role": "user", "content": [ { "type": "text", "text": "read this" }, file_part("scan.pdf", &scan) ] })];
        assert_eq!(expand_documents(&mut msgs, 8).unwrap(), 1);
        let parts = msgs[0]["content"].as_array().unwrap();
        let kinds: Vec<&str> = parts.iter().map(|p| p["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            ["text", "text", "image_url", "text", "image_url", "text", "image_url", "text"]
        );
        assert!(parts[1]["text"]
            .as_str()
            .unwrap()
            .starts_with("<document name=\"scan.pdf\">\n[scanned PDF, 3 pages; attached as images]\n[page 1]"));
        assert_eq!(parts[3]["text"], "[page 2]");
        assert_eq!(parts[7]["text"], "</document>");
        assert!(parts[2]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/jpeg;base64,/9j/"));
        // The server's own media extraction picks them up, in order.
        assert_eq!(crate::vision::extract_media(&msgs, false).unwrap().len(), 3);
        // A model without image input gets the reason, not an empty prompt.
        let mut again = vec![json!({ "role": "user", "content": [ file_part("scan.pdf", &scan) ] })];
        let e = expand_documents(&mut again, 0).unwrap_err();
        assert!(e.contains("scan") && e.contains("image input"), "{e}");
    }

    #[test]
    fn scanned_pdf_pages_have_their_own_limit() {
        let png = json!({ "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } });
        let scan = pdf_fixture("scan-jpeg.pdf");
        let media = |msgs: &[Value]| crate::vision::extract_media(msgs, false).map(|m| m.len());
        // As many pictures as a client may send, and the three pages on top.
        let mut content = vec![png.clone(); crate::vision::MAX_MEDIA];
        content.push(file_part("scan.pdf", &scan));
        let mut msgs = vec![json!({ "role": "user", "content": content })];
        expand_documents(&mut msgs, 8).unwrap();
        assert_eq!(media(&msgs).unwrap(), crate::vision::MAX_MEDIA + 3);
        // One picture more is too many.
        msgs.push(json!({ "role": "user", "content": [png] }));
        assert!(media(&msgs).unwrap_err().contains("at most 32 images"));

        // Room for four pages: the second PDF gives one and says so, the third has no room.
        let mut two = vec![json!({ "role": "user", "content": [file_part("a.pdf", &scan), file_part("b.pdf", &scan)] })];
        expand_documents(&mut two, 4).unwrap();
        assert_eq!(media(&two).unwrap(), 4);
        assert!(two[0]
            .to_string()
            .contains("3 pages; the first 1 with an image are attached as images]"));
        let part = || file_part("c.pdf", &scan);
        let mut three = vec![json!({ "role": "user", "content": [part(), part(), part()] })];
        assert!(expand_documents(&mut three, 4).unwrap_err().contains("no room"));
    }

    #[test]
    fn a_request_has_at_most_sixteen_documents() {
        let parts = |n: usize| {
            let p = json!({"type": "file", "file": {"filename": "n.txt", "file_data": "data:text/plain;base64,aGk="}});
            vec![json!({ "role": "user", "content": vec![p; n] })]
        };
        assert_eq!(expand_documents(&mut parts(16), 0).unwrap(), 16);
        // The seventeenth is not even read.
        let mut many = parts(17);
        many[0]["content"][16]["file"]["file_data"] = json!("not a document");
        assert!(expand_documents(&mut many, 0).unwrap_err().contains("at most 16 documents"));
    }

    #[test]
    fn scan_pages_follow_the_context() {
        assert_eq!(pages_for(4096, 512), 8);
        assert_eq!(pages_for(16384, 512), 8);
        assert_eq!(pages_for(32768, 512), 16);
        assert_eq!(pages_for(262_144, 512), 32);
    }

    #[test]
    fn scanned_pdf_in_an_anthropic_document_block_gives_anthropic_image_blocks() {
        let scan = pdf_fixture("scan-jpeg.pdf");
        let block = json!({ "type": "document", "title": "scan", "source": { "type": "base64", "media_type": "application/pdf", "data": base64::engine::general_purpose::STANDARD.encode(&scan) } });
        let mut msgs = vec![json!({ "role": "user", "content": [ block ] })];
        expand_documents(&mut msgs, 8).unwrap();
        let img = &msgs[0]["content"][1];
        assert_eq!(
            (img["type"].as_str(), img["source"]["media_type"].as_str()),
            (Some("image"), Some("image/jpeg"))
        );
        assert_eq!(crate::vision::extract_media(&msgs, false).unwrap().len(), 3);
    }

    #[test]
    fn legacy_office_files_are_read_through_extract() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/office");
        let doc = extract("old report.doc", &std::fs::read(dir.join("sample.doc")).unwrap()).unwrap();
        assert!(doc.starts_with("<document name=\"old report.doc\">\nQuarterly report\n"), "{doc}");
        let xls = extract("data.xls", &std::fs::read(dir.join("sample.xls")).unwrap()).unwrap();
        assert!(xls.contains("[sheet Sales]\nRegion\tUnits"), "{xls}");
        let ppt = extract("deck.ppt", &std::fs::read(dir.join("sample.ppt")).unwrap()).unwrap();
        assert!(ppt.contains("[slide 2]\nSecond slide"), "{ppt}");
        // A compound file that is none of the three (and a truncated one) is an error naming the file.
        let e = extract("x.doc", b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1 truncated").unwrap_err();
        assert!(e.starts_with("x.doc: "), "{e}");
    }

    /// A DOCX holding `document.xml` (stored or deflated).
    fn docx(xml: &str, deflate: bool) -> Vec<u8> {
        use std::io::Write;
        let data = if deflate {
            let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            e.write_all(xml.as_bytes()).unwrap();
            e.finish().unwrap()
        } else {
            xml.as_bytes().to_vec()
        };
        let name = b"word/document.xml";
        let method: u16 = if deflate { 8 } else { 0 };
        let mut z = Vec::new();
        z.extend_from_slice(b"PK\x03\x04");
        z.extend_from_slice(&[20, 0, 0, 0]);
        z.extend_from_slice(&method.to_le_bytes());
        z.extend_from_slice(&[0; 8]); // time, date, crc
        z.extend_from_slice(&(data.len() as u32).to_le_bytes());
        z.extend_from_slice(&(xml.len() as u32).to_le_bytes());
        z.extend_from_slice(&(name.len() as u16).to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z.extend_from_slice(name);
        z.extend_from_slice(&data);
        let cd = z.len();
        z.extend_from_slice(b"PK\x01\x02");
        z.extend_from_slice(&[20, 0, 20, 0, 0, 0]);
        z.extend_from_slice(&method.to_le_bytes());
        z.extend_from_slice(&[0; 8]);
        z.extend_from_slice(&(data.len() as u32).to_le_bytes());
        z.extend_from_slice(&(xml.len() as u32).to_le_bytes());
        z.extend_from_slice(&(name.len() as u16).to_le_bytes());
        z.extend_from_slice(&[0; 12]); // extra, comment, disk, internal attrs, external attrs
        z.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        z.extend_from_slice(name);
        let cd_len = z.len() - cd;
        z.extend_from_slice(b"PK\x05\x06");
        z.extend_from_slice(&[0; 4]);
        z.extend_from_slice(&1u16.to_le_bytes());
        z.extend_from_slice(&1u16.to_le_bytes());
        z.extend_from_slice(&(cd_len as u32).to_le_bytes());
        z.extend_from_slice(&(cd as u32).to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z
    }

    #[test]
    fn text_docx_and_parts_become_text() {
        let xml = r#"<?xml version="1.0"?><w:document><w:body><w:p><w:r><w:t>Hello &amp; welcome</w:t></w:r></w:p><w:p><w:r><w:t xml:space="preserve">Line </w:t><w:tab/><w:t>two</w:t></w:r></w:p></w:body></w:document>"#;
        for deflate in [false, true] {
            let t = extract("a.docx", &docx(xml, deflate)).unwrap();
            assert_eq!(
                t, "<document name=\"a.docx\">\nHello & welcome\nLine \ttwo\n</document>",
                "deflate={deflate}"
            );
        }
        assert!(extract("x.txt", "\u{FEFF}héllo\r\n\r\n\r\n\r\nworld  ".as_bytes())
            .unwrap()
            .contains("héllo\n\nworld\n"));
        let utf16: Vec<u8> = [0xFF, 0xFE]
            .into_iter()
            .chain("hi".encode_utf16().flat_map(|u| u.to_le_bytes()))
            .collect();
        assert!(extract("u.txt", &utf16).unwrap().contains("\nhi\n"));
        assert!(extract("bin", &[0u8, 1, 2, 3, 0, 0, 7, 8]).unwrap_err().contains("binary"));
        assert!(extract("e.txt", b"   \n ").unwrap_err().contains("no text"));
        assert!(extract("bad.pdf", b"%PDF-1.4 garbage").is_err());
        // Quotes in the name cannot break out of the attribute.
        assert!(extract("a\"><x.txt", b"t").unwrap().starts_with("<document name=\"ax.txt\">"));

        let b64 = base64::engine::general_purpose::STANDARD.encode(b"notes body");
        let mut msgs = vec![
            json!({"role": "user", "content": [
                {"type": "file", "file": {"filename": "notes.txt", "file_data": format!("data:text/plain;base64,{b64}")}},
                {"type": "text", "text": "summarize"}]}),
            json!({"role": "user", "content": [
                {"type": "document", "title": "anth.txt", "source": {"type": "text", "media_type": "text/plain", "data": "anthropic body"}}]}),
        ];
        assert!(has_document_parts(&msgs));
        assert_eq!(expand_documents(&mut msgs, 0).unwrap(), 2);
        assert!(!has_document_parts(&msgs));
        assert_eq!(
            msgs[0]["content"][0]["text"],
            "<document name=\"notes.txt\">\nnotes body\n</document>"
        );
        assert_eq!(
            msgs[1]["content"][0]["text"],
            "<document name=\"anth.txt\">\nanthropic body\n</document>"
        );
        let mut ids = vec![json!({"role": "user", "content": [{"type": "file", "file": {"file_id": "file-123"}}]})];
        assert!(expand_documents(&mut ids, 0).unwrap_err().contains("file ids"));
    }
}

#[cfg(test)]
mod file_checks {
    /// Extracts files (`OCAK_DOC_CHECK=a,b,...`); prints the text with `OCAK_DOC_SHOW=1`, else only sizes.
    #[test]
    #[ignore = "needs OCAK_DOC_CHECK"]
    fn extract_files() {
        let Ok(list) = std::env::var("OCAK_DOC_CHECK") else { return };
        let show = std::env::var_os("OCAK_DOC_SHOW").is_some();
        for f in list.split('|') {
            let bytes = std::fs::read(f).unwrap();
            let name = std::path::Path::new(f).file_name().unwrap().to_string_lossy().to_string();
            let t0 = std::time::Instant::now();
            match super::extract(&name, &bytes) {
                Ok(t) => {
                    let pages = t.matches("[page ").count();
                    eprintln!(
                        "{} bytes -> {} chars, {} page markers, {:.0} ms",
                        bytes.len(),
                        t.chars().count(),
                        pages,
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                    if show {
                        eprintln!("{t}");
                    }
                }
                Err(e) => eprintln!(
                    "{} bytes -> error: {}",
                    bytes.len(),
                    if show {
                        e
                    } else {
                        e.split(':').skip(1).collect::<Vec<_>>().join(":")
                    }
                ),
            }
        }
    }
}
