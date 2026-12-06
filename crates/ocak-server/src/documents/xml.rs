//! A tolerant XML tokenizer for the office formats: start / end tags and text, comments, processing instructions and
//! doctypes skipped. Names are qualified names as written (`w:t`, `text:p`): these formats use fixed prefixes.

#[derive(Debug, PartialEq)]
pub(crate) enum Ev<'a> {
    Start {
        name: &'a str,
        attrs: &'a str,
        empty: bool,
    },
    End(&'a str),
    /// Raw text (entities still escaped; see `unescape`).
    Text(&'a str),
    /// CDATA content (no entities).
    Cdata(&'a str),
}

pub(crate) struct Events<'a> {
    s: &'a str,
}

pub(crate) fn events(s: &str) -> Events<'_> {
    Events { s }
}

impl<'a> Iterator for Events<'a> {
    type Item = Ev<'a>;
    fn next(&mut self) -> Option<Ev<'a>> {
        loop {
            if self.s.is_empty() {
                return None;
            }
            if !self.s.starts_with('<') {
                let end = self.s.find('<').unwrap_or(self.s.len());
                let (t, rest) = self.s.split_at(end);
                self.s = rest;
                return Some(Ev::Text(t));
            }
            let skip_to = |s: &'a str, pat: &str| -> &'a str { s.find(pat).map_or("", |i| &s[i + pat.len()..]) };
            if self.s.starts_with("<!--") {
                self.s = skip_to(self.s, "-->");
                continue;
            }
            if let Some(rest) = self.s.strip_prefix("<![CDATA[") {
                let end = rest.find("]]>").unwrap_or(rest.len());
                self.s = rest.get(end + 3..).unwrap_or("");
                return Some(Ev::Cdata(&rest[..end]));
            }
            if self.s.starts_with("<?") || self.s.starts_with("<!") {
                self.s = skip_to(self.s, ">");
                continue;
            }
            // The tag ends at the first '>' outside quotes.
            let b = self.s.as_bytes();
            let mut i = 1;
            let mut quote = 0u8;
            while i < b.len() {
                match (quote, b[i]) {
                    (0, b'"' | b'\'') => quote = b[i],
                    (0, b'>') => break,
                    (q, c) if q != 0 && c == q => quote = 0,
                    _ => {}
                }
                i += 1;
            }
            let tag = &self.s[1..i.min(self.s.len())];
            self.s = self.s.get(i + 1..).unwrap_or("");
            if let Some(name) = tag.strip_prefix('/') {
                return Some(Ev::End(name.trim()));
            }
            let empty = tag.ends_with('/');
            let tag = tag.trim_end_matches('/');
            let split = tag.find(|c: char| c.is_whitespace()).unwrap_or(tag.len());
            return Some(Ev::Start {
                name: &tag[..split],
                attrs: &tag[split..],
                empty,
            });
        }
    }
}

/// The unescaped value of attribute `key` in a tag's attribute text.
pub(crate) fn attr(attrs: &str, key: &str) -> Option<String> {
    let mut rest = attrs;
    while let Some(i) = rest.find(key) {
        let before_ok = i == 0 || rest[..i].ends_with(|c: char| c.is_whitespace());
        let after = rest[i + key.len()..].trim_start();
        if before_ok {
            if let Some(v) = after.strip_prefix('=') {
                let v = v.trim_start();
                let q = v.chars().next()?;
                if q == '"' || q == '\'' {
                    let end = v[1..].find(q)?;
                    return Some(unescape(&v[1..1 + end]));
                }
                let end = v.find(|c: char| c.is_whitespace()).unwrap_or(v.len());
                return Some(unescape(&v[..end]));
            }
        }
        rest = &rest[i + key.len()..];
    }
    None
}

/// XML entities, numeric references, and the HTML named entities that show up in documents.
pub(crate) fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let Some(semi) = tail.find(';').filter(|&j| j <= 12) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let ent = &tail[1..semi];
        let ch = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            "ndash" => Some('–'),
            "mdash" => Some('—'),
            "hellip" => Some('…'),
            "lsquo" => Some('‘'),
            "rsquo" => Some('’'),
            "ldquo" => Some('“'),
            "rdquo" => Some('”'),
            "laquo" => Some('«'),
            "raquo" => Some('»'),
            "bull" => Some('•'),
            "middot" => Some('·'),
            "copy" => Some('©'),
            "reg" => Some('®'),
            "trade" => Some('™'),
            "euro" => Some('€'),
            "pound" => Some('£'),
            "deg" => Some('°'),
            "times" => Some('×'),
            "shy" => Some('\u{AD}'),
            _ => ent
                .strip_prefix("#x")
                .or_else(|| ent.strip_prefix("#X"))
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match ch {
            Some(c) => out.push(c),
            None => out.push_str(&tail[..=semi]),
        }
        rest = &tail[semi + 1..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_attrs_and_entities() {
        let x = r#"<?xml version="1.0"?><!-- c --><a x="1 > 2" y='q'><b/>t &amp; u<![CDATA[<raw>]]></a>"#;
        let ev: Vec<Ev> = events(x).collect();
        assert_eq!(
            ev,
            vec![
                Ev::Start {
                    name: "a",
                    attrs: r#" x="1 > 2" y='q'"#,
                    empty: false
                },
                Ev::Start {
                    name: "b",
                    attrs: "",
                    empty: true
                },
                Ev::Text("t &amp; u"),
                Ev::Cdata("<raw>"),
                Ev::End("a"),
            ]
        );
        assert_eq!(attr(r#" x="1 &lt; 2" y='q' xy="no""#, "y").as_deref(), Some("q"));
        assert_eq!(attr(r#" r:id="rId3""#, "r:id").as_deref(), Some("rId3"));
        assert_eq!(unescape("&#x41;&#66;&nbsp;&bogus; &"), "AB &bogus; &");
    }
}
