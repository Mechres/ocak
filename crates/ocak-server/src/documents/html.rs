//! HTML to readable text (HTML files and EPUB chapters): scripts, styles and markup dropped, blocks on their own
//! lines, list items bulleted, table cells tab-separated, whitespace collapsed outside `<pre>`.
use super::xml::unescape;

const BLOCK: &[&str] = &[
    "p",
    "div",
    "section",
    "article",
    "header",
    "footer",
    "main",
    "aside",
    "nav",
    "blockquote",
    "pre",
    "table",
    "tr",
    "ul",
    "ol",
    "dl",
    "dt",
    "dd",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "figure",
    "figcaption",
    "address",
    "form",
    "fieldset",
    "details",
    "summary",
    "caption",
    "body",
    "html",
];
const SKIP: &[&str] = &["script", "style", "noscript", "template", "svg", "head"];

pub(crate) fn to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut title = None;
    let mut rest = html;
    let mut pre = 0usize;
    let push_text = |out: &mut String, t: &str, pre: bool| {
        let t = unescape(t);
        if pre {
            out.push_str(&t);
            return;
        }
        for (i, w) in t.split_whitespace().enumerate() {
            let at_break = out.is_empty() || out.ends_with(['\n', ' ', '\t']);
            if i > 0 || (!at_break && t.starts_with(char::is_whitespace)) {
                out.push(' ');
            }
            out.push_str(w);
        }
        if t.ends_with(char::is_whitespace) && !t.trim().is_empty() {
            out.push(' ');
        }
    };
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            push_text(&mut out, rest, pre > 0);
            break;
        };
        push_text(&mut out, &rest[..lt], pre > 0);
        rest = &rest[lt..];
        if rest.starts_with("<!--") {
            rest = rest.find("-->").map_or("", |i| &rest[i + 3..]);
            continue;
        }
        let Some(gt) = rest.find('>') else { break };
        let tag = &rest[1..gt];
        rest = &rest[gt + 1..];
        let closing = tag.starts_with('/');
        let name: String = tag
            .trim_start_matches('/')
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase();
        if name.is_empty() {
            continue;
        }
        if !closing && SKIP.contains(&name.as_str()) && !tag.ends_with('/') {
            // Raw content up to the matching close tag (scripts may contain '<'); keep the title.
            let end = find_ci(rest, &format!("</{name}")).unwrap_or(rest.len());
            if name == "head" {
                let head = &rest[..end];
                if let (Some(a), Some(b)) = (find_ci(head, "<title"), find_ci(head, "</title")) {
                    if let Some(gt) = rest.get(a..b).and_then(|t| t.find('>')) {
                        let t = unescape(rest[a + gt + 1..b].trim());
                        if !t.is_empty() {
                            title = Some(t);
                        }
                    }
                }
            }
            rest = &rest[end..];
            rest = rest.find('>').map_or("", |i| &rest[i + 1..]);
            continue;
        }
        match name.as_str() {
            "br" => out.push('\n'),
            "li" if !closing => {
                trim_line_end(&mut out);
                out.push_str("\n- ");
            }
            "td" | "th" if closing => out.push('\t'),
            "pre" => {
                pre = if closing { pre.saturating_sub(1) } else { pre + 1 };
                out.push('\n');
            }
            n if BLOCK.contains(&n) => {
                trim_line_end(&mut out);
                out.push('\n');
            }
            _ => {}
        }
    }
    let body = out.trim().to_string();
    match title {
        Some(t) if !body.starts_with(&t) => format!("{t}\n\n{body}"),
        _ => body,
    }
}

/// Byte offset of the first ASCII-case-insensitive match of `needle` (lowercase ASCII) in `hay`, without copying `hay`.
fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    let first = n[0];
    (0..=h.len() - n.len()).find(|&i| h[i].to_ascii_lowercase() == first && h[i..i + n.len()].eq_ignore_ascii_case(n))
}

fn trim_line_end(out: &mut String) {
    while out.ends_with(' ') {
        out.pop();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn html_becomes_text() {
        let h = "<!doctype html><html><head><title>T &amp; co</title><style>p{x:1}</style></head><body>\
                 <h1>Head</h1><p>One <b>bold</b>\n  word.</p><script>if (a < b) x();</script>\
                 <ul><li>a</li><li>b</li></ul><table><tr><td>1</td><td>2</td></tr></table><pre>x  y\n z</pre></body></html>";
        let t = super::to_text(h);
        assert_eq!(
            super::super::normalize(&t),
            "T & co\n\nHead\n\nOne bold word.\n\n- a\n- b\n\n1\t2\n\nx  y\n z"
        );
    }

    #[test]
    fn many_skipped_tags_take_linear_time_and_uppercase_tags_work() {
        let t = super::to_text("<HEAD><TITLE>Upper</TITLE><STYLE>x{}</STYLE></HEAD><BODY>kept</BODY>");
        assert!(t.contains("Upper") && t.contains("kept") && !t.contains("x{}"), "{t:?}");
        // 8 MB of back-to-back scripts: each skipped tag used to lowercase a copy of all the text after it.
        let doc = format!("<body>{}end</body>", "<script>a<b</script>".repeat(400_000));
        let start = std::time::Instant::now();
        let t = super::to_text(&doc);
        assert!(t.contains("end"));
        // Quadratic time would take many minutes; slow CI machines have needed 6 s.
        assert!(start.elapsed().as_secs() < 30, "took {:?}", start.elapsed());
    }
}
