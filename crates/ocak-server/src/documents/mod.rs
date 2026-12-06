//! Documents attached to chat messages: OpenAI `file` / `input_file` content parts and Anthropic `document` blocks
//! (inline data only; the server never fetches URLs or stored file ids). Their text replaces them as a text part, so
//! every model, native or bridged, reads them like typed text:
//!
//! - PDF: the text layer, page by page (`[page N]` markers). Scanned PDFs have none and are refused with a hint.
//! - Office Open XML: DOCX (paragraphs, tables), XLSX (`[sheet NAME]` blocks of tab-separated rows), PPTX (`[slide N]`
//!   blocks with speaker notes); OpenDocument ODT / ODS / ODP the same way; EPUB chapters in reading order.
//! - RTF (code pages and Unicode escapes), HTML (to readable text).
//! - Text: UTF-8 (BOM or not) or UTF-16 with a BOM: plain text, Markdown, CSV, JSON, source code.
//! - Legacy binary Office files: Word 97-2003 `.doc`, Excel 97-2003 `.xls` (`[sheet NAME]` blocks), PowerPoint
//!   97-2003 `.ppt` (`[slide N]` blocks with notes). Older (Word 6 / Excel 5) and encrypted ones are refused with a hint.
mod html;
mod legacy;
mod office;
mod rtf;
mod xml;
mod zip;

use base64::Engine as _;
use serde_json::Value;
use std::sync::{Arc, Mutex, OnceLock};

/// Largest document accepted (encoded size), and the most characters one document may add to a prompt.
const MAX_DOC_BYTES: usize = 32 << 20;
const MAX_DOC_CHARS: usize = 2_000_000;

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

/// The text of a document, formatted for the prompt.
pub(crate) fn extract(name: &str, bytes: &[u8]) -> Result<String, String> {
    let lower = name.to_ascii_lowercase();
    let text = if bytes.starts_with(b"%PDF") {
        pdf_text(name, bytes)?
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
    let text = normalize(&text);
    if text.trim().is_empty() {
        return Err(format!("{name}: no text in this document"));
    }
    if text.chars().count() > MAX_DOC_CHARS {
        return Err(format!("{name}: more than {MAX_DOC_CHARS} characters of text"));
    }
    // The name goes into an attribute: no quotes, angle brackets or line breaks.
    let safe: String = name
        .chars()
        .filter(|c| !matches!(c, '"' | '<' | '>' | '\n' | '\r'))
        .take(120)
        .collect();
    Ok(format!("<document name=\"{safe}\">\n{text}\n</document>"))
}

fn pdf_text(name: &str, bytes: &[u8]) -> Result<String, String> {
    // The parser panics on some malformed files: contain it.
    let pages = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem_by_pages(bytes))
        .map_err(|_| format!("{name}: the PDF could not be parsed"))?
        .map_err(|e| format!("{name}: the PDF could not be read ({e})"))?;
    if pages.iter().all(|p| p.trim().is_empty()) {
        return Err(format!(
            "{name}: this PDF has no text layer (a scan?): attach page images to a vision model instead"
        ));
    }
    let mut out = String::new();
    for (i, p) in pages.iter().enumerate() {
        if pages.len() > 1 {
            out.push_str(&format!("[page {}]\n", i + 1));
        }
        out.push_str(p.trim());
        out.push_str("\n\n");
    }
    Ok(out)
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
pub(crate) async fn expand_documents_async(messages: &mut Vec<Value>) -> Result<(), String> {
    if !has_document_parts(messages) {
        return Ok(());
    }
    let mut owned = std::mem::take(messages);
    let (owned, r) = tokio::task::spawn_blocking(move || {
        let r = expand_documents(&mut owned);
        (owned, r)
    })
    .await
    .map_err(|e| e.to_string())?;
    *messages = owned;
    r.map(|_| ())
}

/// Recently extracted documents by content hash (conversations resend the same file every turn).
fn cache() -> &'static Mutex<Vec<([u8; 32], Arc<String>)>> {
    static C: OnceLock<Mutex<Vec<([u8; 32], Arc<String>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

fn extract_cached(name: &str, bytes: &[u8]) -> Result<Arc<String>, String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update([0]);
    h.update(bytes);
    let key: [u8; 32] = h.finalize().into();
    if let Some((_, t)) = cache().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key) {
        return Ok(Arc::clone(t));
    }
    let text = Arc::new(extract(name, bytes)?);
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    c.push((key, Arc::clone(&text)));
    if c.len() > 8 {
        c.remove(0);
    }
    Ok(text)
}

/// Replaces every document part of `messages` (top level and inside `tool_result` blocks) by a text part with its
/// extracted text. Returns how many were replaced; the error is a message for a 400.
pub(crate) fn expand_documents(messages: &mut [Value]) -> Result<usize, String> {
    fn walk(content: &mut Value, n: &mut usize) -> Result<(), String> {
        let Some(parts) = content.as_array_mut() else { return Ok(()) };
        for p in parts.iter_mut() {
            if is_document_part(p) {
                let (name, bytes) = part_bytes(p)?;
                let text = extract_cached(&name, &bytes)?;
                *p = serde_json::json!({ "type": "text", "text": text.as_str() });
                *n += 1;
            } else if let Some(inner) = p.get_mut("content") {
                walk(inner, n)?;
            }
        }
        Ok(())
    }
    let mut n = 0;
    for m in messages.iter_mut() {
        if let Some(c) = m.get_mut("content") {
            walk(c, &mut n)?;
        }
        if n > 16 {
            return Err("at most 16 documents per request".into());
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
        assert_eq!(expand_documents(&mut msgs).unwrap(), 2);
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
        assert!(expand_documents(&mut ids).unwrap_err().contains("file ids"));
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
