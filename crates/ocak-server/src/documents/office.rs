//! Zip-based documents: Office Open XML (DOCX, XLSX, PPTX), OpenDocument (ODT, ODS, ODP) and EPUB.
use super::html;
use super::text_fits;
use super::xml::{attr, events, unescape, Ev};
use super::zip::{resolve, Zip};

/// Empty cells filled in before a far-right cell (`A1` then `XFD1` would be 16 000 tabs otherwise).
const MAX_GAP: usize = 64;
/// Columns of the largest spreadsheets.
const MAX_COLUMNS: usize = 1 << 14;

fn need(z: &Zip, name: &str) -> Result<String, String> {
    z.text(name)?.ok_or_else(|| format!("missing {name}"))
}

/// Relationship id -> resolved target for the part `part` (`<dir>/_rels/<file>.rels`).
fn rels(z: &Zip, part: &str) -> Result<Vec<(String, String, String)>, String> {
    let (dir, file) = part.rsplit_once('/').unwrap_or(("", part));
    let path = if dir.is_empty() {
        format!("_rels/{file}.rels")
    } else {
        format!("{dir}/_rels/{file}.rels")
    };
    let Some(x) = z.text(&path)? else { return Ok(Vec::new()) };
    Ok(events(&x)
        .filter_map(|e| match e {
            Ev::Start {
                name: "Relationship",
                attrs,
                ..
            } => Some((
                attr(attrs, "Id")?,
                resolve(part, &attr(attrs, "Target")?),
                attr(attrs, "Type").unwrap_or_default(),
            )),
            _ => None,
        })
        .collect())
}

/// Text of WordprocessingML / DrawingML runs: `text_tag` holds text, `para` ends a paragraph, table cells become
/// tab-separated with a line per row (`cell`, `row`).
fn runs_text(xml: &str, text_tag: &str, para: &str, cell: &str, row: &str) -> String {
    let mut out = String::new();
    let mut in_text = false;
    let mut cell_depth = 0usize;
    for e in events(xml) {
        match e {
            Ev::Start { name, empty, .. } if name == text_tag && !empty => in_text = true,
            Ev::End(name) if name == text_tag => in_text = false,
            Ev::Text(t) if in_text => out.push_str(&unescape(t)),
            Ev::Cdata(t) if in_text => out.push_str(t),
            Ev::Start { name, empty: false, .. } if name == cell => cell_depth += 1,
            Ev::End(name) if name == cell => {
                cell_depth = cell_depth.saturating_sub(1);
                while out.ends_with(' ') {
                    out.pop();
                }
                out.push('\t');
            }
            Ev::End(name) if name == row => {
                while out.ends_with('\t') {
                    out.pop();
                }
                out.push('\n');
            }
            Ev::End(name) if name == para => out.push(if cell_depth > 0 { ' ' } else { '\n' }),
            Ev::Start {
                name: "w:tab" | "a:tab", ..
            } => out.push('\t'),
            Ev::Start {
                name: "w:br" | "w:cr" | "a:br",
                ..
            } => out.push('\n'),
            _ => {}
        }
    }
    out
}

pub(crate) fn docx(z: &Zip) -> Result<String, String> {
    Ok(runs_text(&need(z, "word/document.xml")?, "w:t", "w:p", "w:tc", "w:tr"))
}

/// Column index of a cell reference (`C7` -> 2).
fn col_of(r: &str) -> Option<usize> {
    let letters: Vec<u8> = r.bytes().take_while(|b| b.is_ascii_alphabetic()).collect();
    // Excel's last column is XFD: a longer run of letters is no cell reference (and would overflow, or pad a row with
    // trillions of tabs).
    if letters.is_empty() || letters.len() > 3 {
        return None;
    }
    Some(
        letters
            .iter()
            .fold(0usize, |a, b| a * 26 + (b.to_ascii_uppercase() - b'A' + 1) as usize)
            - 1,
    )
}

pub(super) fn push_row(out: &mut String, cells: &mut Vec<(usize, String)>) {
    while cells.last().is_some_and(|(_, v)| v.trim().is_empty()) {
        cells.pop();
    }
    if cells.is_empty() {
        return;
    }
    let mut col = 0;
    for (i, (c, v)) in cells.iter().enumerate() {
        if i > 0 {
            out.push('\t');
        }
        for _ in col..(*c).min(col + MAX_GAP) {
            out.push('\t');
        }
        out.push_str(&v.replace(['\t', '\n'], " "));
        col = c + 1;
    }
    out.push('\n');
    cells.clear();
}

/// One `[sheet NAME]` block per worksheet, a line per row, cells tab-separated (raw stored values: dates show as
/// serial numbers, formulas as their cached result).
pub(crate) fn xlsx(z: &Zip) -> Result<String, String> {
    let mut shared: Vec<String> = Vec::new();
    if let Some(x) = z.text("xl/sharedStrings.xml")? {
        let (mut cur, mut in_t, mut in_ph) = (String::new(), false, false);
        for e in events(&x) {
            match e {
                Ev::Start { name: "si", .. } => cur.clear(),
                Ev::End("si") => shared.push(std::mem::take(&mut cur)),
                Ev::Start {
                    name: "rPh", empty: false, ..
                } => in_ph = true,
                Ev::End("rPh") => in_ph = false,
                Ev::Start {
                    name: "t", empty: false, ..
                } => in_t = !in_ph,
                Ev::End("t") => in_t = false,
                Ev::Text(t) if in_t => cur.push_str(&unescape(t)),
                _ => {}
            }
        }
    }
    let wb = need(z, "xl/workbook.xml")?;
    let rel = rels(z, "xl/workbook.xml")?;
    let mut out = String::new();
    for e in events(&wb) {
        let Ev::Start { name: "sheet", attrs, .. } = e else { continue };
        let name = attr(attrs, "name").unwrap_or_default();
        let Some(rid) = attr(attrs, "r:id") else { continue };
        let Some((_, path, _)) = rel.iter().find(|(id, ..)| *id == rid) else {
            continue;
        };
        let Some(sx) = z.text(path)? else { continue };
        out.push_str(&format!("[sheet {name}]\n"));
        let mut cells: Vec<(usize, String)> = Vec::new();
        let mut row_bytes = 0usize;
        let (mut ty, mut col, mut val, mut in_v, mut in_is) = (String::new(), 0usize, String::new(), false, false);
        for e in events(&sx) {
            match e {
                Ev::End("row") => {
                    push_row(&mut out, &mut cells);
                    row_bytes = 0;
                    text_fits(out.len())?;
                }
                Ev::Start { name: "c", attrs, empty } => {
                    ty = attr(attrs, "t").unwrap_or_default();
                    col = attr(attrs, "r")
                        .as_deref()
                        .and_then(col_of)
                        .unwrap_or(cells.last().map_or(0, |c| c.0 + 1));
                    val.clear();
                    if empty {
                        cells.push((col, String::new()));
                    }
                }
                Ev::End("c") => {
                    let v = match ty.as_str() {
                        "s" => val.trim().parse::<usize>().ok().and_then(|i| shared.get(i)).map_or("", |s| s),
                        "b" if val.trim() == "1" => "TRUE",
                        "b" => "FALSE",
                        _ => &val,
                    };
                    row_bytes += v.len();
                    text_fits(out.len() + row_bytes)?;
                    cells.push((col, v.to_string()));
                }
                Ev::Start {
                    name: "v", empty: false, ..
                } => in_v = true,
                Ev::End("v") => in_v = false,
                Ev::Start {
                    name: "is", empty: false, ..
                } => in_is = true,
                Ev::End("is") => in_is = false,
                Ev::Text(t) if in_v || in_is => val.push_str(&unescape(t)),
                _ => {}
            }
        }
        push_row(&mut out, &mut cells);
        out.push('\n');
    }
    Ok(out)
}

/// `[slide N]` blocks in presentation order, with the speaker notes.
pub(crate) fn pptx(z: &Zip) -> Result<String, String> {
    let pres = need(z, "ppt/presentation.xml")?;
    let rel = rels(z, "ppt/presentation.xml")?;
    let mut out = String::new();
    let mut n = 0;
    for e in events(&pres) {
        let Ev::Start {
            name: "p:sldId", attrs, ..
        } = e
        else {
            continue;
        };
        let Some(rid) = attr(attrs, "r:id") else { continue };
        let Some((_, path, _)) = rel.iter().find(|(id, ..)| *id == rid) else {
            continue;
        };
        let Some(sx) = z.text(path)? else { continue };
        n += 1;
        out.push_str(&format!("[slide {n}]\n"));
        out.push_str(runs_text(&sx, "a:t", "a:p", "a:tc", "a:tr").trim());
        out.push('\n');
        let notes = rels(z, path)?.into_iter().find(|(_, _, ty)| ty.ends_with("/notesSlide"));
        if let Some((_, np, _)) = notes {
            if let Some(nx) = z.text(&np)? {
                // The notes page repeats the slide number in a field: drop a lone number.
                let t = runs_text(&nx, "a:t", "a:p", "a:tc", "a:tr");
                let t: Vec<&str> = t
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && l.parse::<u32>().is_err())
                    .collect();
                if !t.is_empty() {
                    out.push_str("Notes: ");
                    out.push_str(&t.join("\n"));
                    out.push('\n');
                }
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// OpenDocument `content.xml`: paragraphs and headings on lines; spreadsheets as `[sheet NAME]` blocks of
/// tab-separated rows; presentations as `[slide N]` blocks with the speaker notes.
pub(crate) fn odf(z: &Zip, kind: &str) -> Result<String, String> {
    let x = need(z, "content.xml")?;
    let sheet = kind == "spreadsheet";
    let mut out = String::new();
    let (mut cells, mut cell, mut in_cell, mut cell_rep) = (Vec::<(usize, String)>::new(), String::new(), 0usize, 1usize);
    let (mut col, mut row_rep, mut slide) = (0usize, 1usize, 0usize);
    let mut notes_at: Option<usize> = None;
    let mut row_start = 0usize;
    let mut row_bytes = 0usize;
    for e in events(&x) {
        match e {
            Ev::Start {
                name: "presentation:notes",
                empty: false,
                ..
            } => notes_at = Some(out.len()),
            Ev::End("presentation:notes") => {
                // The notes page's text was written to `out`: label it like the PPTX speaker notes.
                if let Some(at) = notes_at.take() {
                    let t = out.split_off(at.min(out.len()));
                    let t: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                    if !t.is_empty() {
                        out.push_str("Notes: ");
                        out.push_str(&t.join("\n"));
                        out.push('\n');
                    }
                }
            }
            Ev::Start { name: "draw:page", .. } => {
                slide += 1;
                out.push_str(&format!("\n[slide {slide}]\n"));
            }
            Ev::Start {
                name: "table:table",
                attrs,
                ..
            } if sheet => {
                out.push_str(&format!("[sheet {}]\n", attr(attrs, "table:name").unwrap_or_default()));
            }
            Ev::End("table:table") if sheet => out.push('\n'),
            Ev::Start {
                name: "table:table-row",
                attrs,
                ..
            } => {
                row_rep = attr(attrs, "table:number-rows-repeated")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
                    .min(1000);
                col = 0;
                row_start = out.len();
            }
            Ev::End("table:table-row") => {
                if sheet {
                    let line_start = out.len();
                    push_row(&mut out, &mut cells);
                    row_bytes = 0;
                    // A repeated row with content is written out again (empty repeats were dropped by push_row).
                    let line = out[line_start..].to_string();
                    text_fits(out.len() + line.len() * row_rep.min(100))?;
                    for _ in 1..row_rep.min(100) {
                        if !line.is_empty() {
                            out.push_str(&line);
                        }
                    }
                } else {
                    while out.len() > row_start && out.ends_with(['\t', ' ']) {
                        out.pop();
                    }
                    out.push('\n');
                }
            }
            Ev::Start {
                name: "table:table-cell" | "table:covered-table-cell",
                attrs,
                empty,
            } => {
                cell_rep = attr(attrs, "table:number-columns-repeated")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
                    .min(MAX_COLUMNS);
                cell.clear();
                if empty {
                    col = (col + cell_rep).min(MAX_COLUMNS);
                } else {
                    in_cell += 1;
                }
            }
            Ev::End("table:table-cell" | "table:covered-table-cell") => {
                in_cell = in_cell.saturating_sub(1);
                let v = cell.trim().to_string();
                if sheet {
                    if !v.is_empty() {
                        row_bytes += v.len() * cell_rep.min(MAX_GAP);
                        text_fits(out.len() + row_bytes)?;
                        for k in 0..cell_rep.min(MAX_GAP) {
                            cells.push((col + k, v.clone()));
                        }
                    }
                } else {
                    out.push_str(&v);
                    out.push('\t');
                }
                col = (col + cell_rep).min(MAX_COLUMNS);
            }
            Ev::End("text:p" | "text:h") => {
                if in_cell > 0 {
                    cell.push(' ');
                } else {
                    out.push('\n');
                }
            }
            Ev::Start { name: "text:s", attrs, .. } => {
                let n = attr(attrs, "text:c").and_then(|v| v.parse().ok()).unwrap_or(1usize).min(64);
                (if in_cell > 0 { &mut cell } else { &mut out }).push_str(&" ".repeat(n));
            }
            Ev::Start { name: "text:tab", .. } => (if in_cell > 0 { &mut cell } else { &mut out }).push('\t'),
            Ev::Start {
                name: "text:line-break", ..
            } => (if in_cell > 0 { &mut cell } else { &mut out }).push('\n'),
            Ev::Text(t) => {
                let t = unescape(t);
                // Text between elements is indentation unless inside a paragraph; ODF keeps real spaces in text:s.
                if !t.trim().is_empty() || !t.contains('\n') {
                    (if in_cell > 0 { &mut cell } else { &mut out }).push_str(&t);
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The chapters of an EPUB in reading order (the OPF spine), each through the HTML converter.
pub(crate) fn epub(z: &Zip) -> Result<String, String> {
    let container = need(z, "META-INF/container.xml")?;
    let opf_path = events(&container)
        .find_map(|e| match e {
            Ev::Start {
                name: "rootfile", attrs, ..
            } => attr(attrs, "full-path"),
            _ => None,
        })
        .ok_or("EPUB without a rootfile")?;
    let opf = need(z, &opf_path)?;
    let mut manifest: Vec<(String, String)> = Vec::new();
    let mut spine: Vec<String> = Vec::new();
    let (mut title, mut in_title) = (String::new(), false);
    for e in events(&opf) {
        match e {
            Ev::Start {
                name: "item" | "opf:item",
                attrs,
                ..
            } => {
                if let (Some(id), Some(href)) = (attr(attrs, "id"), attr(attrs, "href")) {
                    manifest.push((id, resolve(&opf_path, &href)));
                }
            }
            Ev::Start {
                name: "itemref" | "opf:itemref",
                attrs,
                ..
            } => spine.extend(attr(attrs, "idref")),
            Ev::Start {
                name: "dc:title",
                empty: false,
                ..
            } => in_title = title.is_empty(),
            Ev::End("dc:title") => in_title = false,
            Ev::Text(t) if in_title => title.push_str(&unescape(t)),
            _ => {}
        }
    }
    let mut out = String::new();
    if !title.trim().is_empty() {
        out.push_str(title.trim());
        out.push_str("\n\n");
    }
    for id in spine {
        let Some((_, path)) = manifest.iter().find(|(i, _)| *i == id) else {
            continue;
        };
        if let Some(h) = z.text(path)? {
            out.push_str(&html::to_text(&h));
            out.push_str("\n\n");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::col_of;

    #[test]
    fn cell_references_stay_within_excels_columns() {
        assert_eq!(col_of("A1"), Some(0));
        assert_eq!(col_of("C7"), Some(2));
        assert_eq!(col_of("AA3"), Some(26));
        assert_eq!(col_of("XFD1"), Some(16383));
        // Not a cell reference: no panic (overflow), no trillion-column row.
        assert_eq!(col_of("ABCD1"), None);
        assert_eq!(col_of(&format!("{}1", "Z".repeat(40))), None);
        assert_eq!(col_of("7"), None);
    }
}
