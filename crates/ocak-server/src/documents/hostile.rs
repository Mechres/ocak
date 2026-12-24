//! Damaged and malicious attachments must end in an error, never in a crash of the server (a stack overflow or a failed
//! allocation cannot be caught) or a request that runs for minutes.
use super::extract;
use std::io::Write;

fn fixtures() -> Vec<(String, Vec<u8>)> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut v = Vec::new();
    for d in ["office", "pdf"] {
        for e in std::fs::read_dir(format!("{root}/{d}")).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|e| e != "py") {
                v.push((p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap()));
            }
        }
    }
    v.sort();
    v.push((
        "a.html".into(),
        b"<html><head><title>T</title></head><body><ul><li>a &amp; b</li></ul><pre>x</pre></body></html>".to_vec(),
    ));
    v.push((
        "a.rtf".into(),
        br"{\rtf1\ansi\ansicpg1252{\fonttbl{\f0 Arial;}}\f0 Hello \'e9\u8364? {\b bold}\par{\*\x y}}".to_vec(),
    ));
    v
}

/// Decodes like the server does: images of scanned PDFs too.
fn read(name: &str, bytes: &[u8]) -> Result<(), String> {
    let r = std::panic::catch_unwind(|| extract(name, bytes));
    match r {
        Ok(r) => r.map(|_| ()),
        Err(_) => Err("panic".into()),
    }
}

fn next(s: &mut u64) -> usize {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 8) as usize
}

fn fuzz(seed: u64, iters: u64, verbose: bool) {
    let files = fixtures();
    for i in seed..seed + iters {
        let mut s = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let (name, data) = &files[next(&mut s) % files.len()];
        let mut b = data.clone();
        for _ in 0..1 + next(&mut s) % 6 {
            if b.is_empty() {
                break;
            }
            let at = next(&mut s) % b.len();
            match next(&mut s) % 6 {
                0 => b[at] ^= 1 << (next(&mut s) % 8),
                1 => b[at] = [0, 0xFF, b'9', b'0', b'-'][next(&mut s) % 5],
                2 => b.truncate(at),
                3 => {
                    // Copy a piece of the file elsewhere: object numbers, lengths and offsets that point wrong.
                    let n = (1 + next(&mut s) % 64).min(b.len() - at);
                    let piece = b[at..at + n].to_vec();
                    let to = next(&mut s) % (b.len() - n + 1);
                    b[to..to + n].copy_from_slice(&piece);
                }
                4 => {
                    // Another digit in the next number.
                    if let Some(p) = b[at..].iter().position(|c| c.is_ascii_digit()) {
                        b[at + p] = b'0' + (next(&mut s) % 10) as u8;
                    }
                }
                _ => {
                    let n = (next(&mut s) % 32).min(b.len() - at);
                    b.drain(at..at + n);
                }
            }
        }
        if verbose {
            eprintln!("seed {i} {name}");
        }
        let t = std::time::Instant::now();
        let r = read(name, &b);
        assert!(t.elapsed().as_secs() < 30, "seed {i} {name} took {:?}: {r:?}", t.elapsed());
    }
}

#[test]
fn documents_damaged_files_fail_cleanly() {
    fuzz(0, 300, false);
}

#[test]
#[ignore = "long: OCAK_FUZZ_SEED, OCAK_FUZZ_ITERS"]
fn documents_fuzz() {
    let v = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    fuzz(v("OCAK_FUZZ_SEED", 1000), v("OCAK_FUZZ_ITERS", 5000), true);
}

/// A PDF with these objects (numbered from 1, the first is the catalog) and a correct cross-reference table.
fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut b = b"%PDF-1.4\n".to_vec();
    let mut at = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        at.push(b.len());
        writeln!(b, "{} 0 obj", i + 1).unwrap();
        b.extend_from_slice(o);
        b.extend_from_slice(b"\nendobj\n");
    }
    let x = b.len();
    write!(b, "xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).unwrap();
    for a in at {
        writeln!(b, "{a:010} 00000 n ").unwrap();
    }
    write!(b, "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF", objects.len() + 1).unwrap();
    b
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut o = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    o.extend_from_slice(data);
    o.extend_from_slice(b"\nendstream");
    o
}

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    z.write_all(data).unwrap();
    z.finish().unwrap()
}

fn zeros(n: usize) -> Vec<u8> {
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    let block = vec![0u8; 1 << 20];
    for _ in 0..n >> 20 {
        z.write_all(&block).unwrap();
    }
    z.finish().unwrap()
}

fn hostile_pdfs() -> Vec<(&'static str, Vec<u8>)> {
    let o = |s: &str| s.as_bytes().to_vec();
    let page = |res: &str| {
        o(&format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << {res} >> >>"
        ))
    };
    let root = o("<< /Type /Catalog /Pages 2 0 R >>");
    let pages = o("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    let nest = |a: &str, z: &str, n: usize| format!("{}1{}", a.repeat(n), z.repeat(n));
    vec![
        (
            "nested arrays",
            pdf(&[root.clone(), pages.clone(), page(""), o(&nest("[", "]", 200_000))]),
        ),
        (
            "nested dictionaries",
            pdf(&[root.clone(), pages.clone(), page(""), o(&nest("<</A ", ">>", 100_000))]),
        ),
        (
            "nested arrays in the page content",
            pdf(&[
                root.clone(),
                pages.clone(),
                page(""),
                stream("", format!("{} TJ", nest("[", "]", 200_000)).as_bytes()),
            ]),
        ),
        (
            "nested strings",
            pdf(&[
                root.clone(),
                pages.clone(),
                page(""),
                stream("", format!("({}) Tj", nest("(", ")", 200_000)).as_bytes()),
            ]),
        ),
        (
            "page tree containing itself",
            pdf(&[root.clone(), o("<< /Type /Pages /Kids [2 0 R 2 0 R] /Count 1 >>")]),
        ),
        (
            "page tree parent loop",
            pdf(&[
                root.clone(),
                o("<< /Type /Pages /Parent 2 0 R /Kids [3 0 R] /Count 1 >>"),
                o("<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>"),
                stream("", b"BT (x) Tj ET"),
            ]),
        ),
        (
            "form drawing itself",
            pdf(&[
                root.clone(),
                pages.clone(),
                page("/XObject << /F 5 0 R >>"),
                stream("", b"/F Do"),
                stream(
                    "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /F 5 0 R >> >>",
                    b"/F Do",
                ),
            ]),
        ),
        (
            "two forms drawing each other",
            pdf(&[
                root.clone(),
                pages.clone(),
                page("/XObject << /F 5 0 R >>"),
                stream("", b"/F Do"),
                stream(
                    "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /F 6 0 R >> >>",
                    b"/F Do",
                ),
                stream(
                    "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /F 5 0 R >> >>",
                    b"/F Do",
                ),
            ]),
        ),
        (
            "reference to itself",
            pdf(&[
                root.clone(),
                pages.clone(),
                page("/Font 5 0 R"),
                stream("", b"BT /F 1 Tf (x) Tj ET"),
                o("5 0 R"),
            ]),
        ),
        (
            "forms that double at each level",
            pdf(&{
                let mut v = vec![root.clone(), pages.clone(), page("/XObject << /F 5 0 R >>"), stream("", b"/F Do")];
                for i in 6..=45 {
                    v.push(stream(
                        &format!("/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /F {i} 0 R >> >>"),
                        b"/F Do /F Do",
                    ));
                }
                v.push(stream("/Type /XObject /Subtype /Form /BBox [0 0 1 1]", b""));
                v
            }),
        ),
        (
            "a form without resources drawing itself",
            pdf(&[
                root.clone(),
                pages.clone(),
                page("/XObject << /F 5 0 R >>"),
                stream("", b"/F Do"),
                stream("/Type /XObject /Subtype /Form /BBox [0 0 1 1]", b"/F Do"),
            ]),
        ),
        (
            "an object stream that inflates to 2 GiB",
            pdf(&[
                root.clone(),
                pages.clone(),
                page(""),
                stream("/Type /ObjStm /N 1 /First 5 /Filter /FlateDecode", &zeros(2 << 30)),
            ]),
        ),
        (
            "a doubly packed stream",
            pdf(&[
                root.clone(),
                pages.clone(),
                page(""),
                stream("/Filter [/FlateDecode /FlateDecode]", &deflate(&zeros(1 << 30))),
            ]),
        ),
        (
            "length that refers to its own stream",
            pdf(&[root, pages, page(""), o("<< /Length 4 0 R >>\nstream\nBT (x) Tj ET\nendstream")]),
        ),
    ]
}

#[test]
#[ignore = "names each file before reading it"]
fn documents_hostile_pdf_one() {
    let i: usize = std::env::var("OCAK_CASE").unwrap().parse().unwrap();
    if let Some((what, b)) = hostile_pdfs().get(i) {
        eprintln!("case {i}: {what}");
        let t = std::time::Instant::now();
        let r = read("a.pdf", b);
        eprintln!(
            "  -> {:?} in {:?}",
            r.map_err(|e| e.chars().take(120).collect::<String>()),
            t.elapsed()
        );
    }
}

#[test]
fn documents_hostile_pdfs_fail_cleanly() {
    for (what, b) in hostile_pdfs() {
        let t = std::time::Instant::now();
        let _ = read("a.pdf", &b);
        assert!(t.elapsed().as_secs() < 60, "{what} took {:?}", t.elapsed());
    }
}

/// The text around a loop survives.
#[test]
fn documents_pdf_loops_keep_their_text() {
    let o = |s: &str| s.as_bytes().to_vec();
    let form = |res: &str, body: &str| stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] {res}"), body.as_bytes());
    let b = pdf(&[
        o("<< /Type /Catalog /Pages 2 0 R >>"),
        o("<< /Type /Pages /Parent 2 0 R /Kids [3 0 R] /Count 1 /MediaBox [0 0 100 100] >>"),
        o("<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << /Font << /T 7 0 R >> /XObject << /F 5 0 R >> >> >>"),
        stream("", b"BT /T 9 Tf 10 80 Td (alpha) Tj ET /F Do BT /T 9 Tf 10 20 Td (delta) Tj ET"),
        form(
            "/Resources << /Font << /T 7 0 R >> /XObject << /G 6 0 R >> >>",
            "BT /T 9 Tf 10 60 Td (bravo) Tj ET /G Do",
        ),
        form(
            "/Resources << /Font << /T 7 0 R >> /XObject << /F 5 0 R >> >>",
            "/F Do BT /T 9 Tf 10 40 Td (charlie) Tj ET",
        ),
        o("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]);
    let (text, _) = super::pdf_text("a.pdf", &b).unwrap();
    for w in ["alpha", "bravo", "charlie", "delta"] {
        assert_eq!(text.matches(w).count(), 1, "{w} in {text:?}");
    }
}
