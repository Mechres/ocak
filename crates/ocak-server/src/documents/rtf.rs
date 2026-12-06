//! RTF to text: groups and control words parsed, metadata destinations (fonts, colors, styles, pictures, field
//! instructions...) skipped, `\'hh` bytes decoded with the document's code page (`\ansicpg`, Windows-1252 by default),
//! `\uN` Unicode escapes with their `\ucN` fallback skipped.

const SKIP_DEST: &[&str] = &[
    "fonttbl",
    "colortbl",
    "stylesheet",
    "info",
    "pict",
    "object",
    "header",
    "headerl",
    "headerr",
    "headerf",
    "footer",
    "footerl",
    "footerr",
    "footerf",
    "generator",
    "listtable",
    "listoverridetable",
    "rsidtbl",
    "themedata",
    "colorschememapping",
    "datastore",
    "latentstyles",
    "xmlnstbl",
    "mmathPr",
    "fldinst",
    "filetbl",
    "revtbl",
    "pgdsctbl",
    "nonshppict",
    "bkmkstart",
    "bkmkend",
    "xe",
    "tc",
    "datafield",
    "wgrffmtfilter",
    "passwordhash",
];

#[derive(Clone, Copy)]
struct State {
    skip: bool,
    uc: usize,
}

pub(crate) fn to_text(rtf: &[u8]) -> String {
    let mut out = String::new();
    let mut bytes: Vec<u8> = Vec::new(); // pending \'hh bytes
    let mut enc: &'static encoding_rs::Encoding = encoding_rs::WINDOWS_1252;
    let mut st = State { skip: false, uc: 1 };
    let mut stack: Vec<State> = Vec::new();
    let mut skip_chars = 0usize; // fallback characters after \uN
    let mut i = 0;
    let flush = |bytes: &mut Vec<u8>, out: &mut String, enc: &'static encoding_rs::Encoding| {
        if !bytes.is_empty() {
            out.push_str(&enc.decode_without_bom_handling(bytes).0);
            bytes.clear();
        }
    };
    while i < rtf.len() {
        let c = rtf[i];
        match c {
            b'{' => {
                stack.push(st);
                i += 1;
            }
            b'}' => {
                flush(&mut bytes, &mut out, enc);
                st = stack.pop().unwrap_or(st);
                i += 1;
            }
            b'\\' => {
                i += 1;
                let Some(&n) = rtf.get(i) else { break };
                if n == b'\'' {
                    let hex = rtf
                        .get(i + 1..i + 3)
                        .and_then(|h| std::str::from_utf8(h).ok())
                        .and_then(|h| u8::from_str_radix(h, 16).ok());
                    i += 3;
                    if let Some(b) = hex {
                        if skip_chars > 0 {
                            skip_chars -= 1;
                        } else if !st.skip {
                            bytes.push(b);
                        }
                    }
                    continue;
                }
                if !n.is_ascii_alphabetic() {
                    // Control symbols: escaped braces / backslash, \~ (nbsp), \- (soft hyphen), \* (unknown destination).
                    i += 1;
                    match n {
                        b'\\' | b'{' | b'}' if !st.skip => {
                            flush(&mut bytes, &mut out, enc);
                            out.push(n as char);
                        }
                        b'~' if !st.skip => out.push(' '),
                        b'*' => st.skip = true,
                        b'\n' | b'\r' if !st.skip => {
                            flush(&mut bytes, &mut out, enc);
                            out.push('\n');
                        }
                        _ => {}
                    }
                    continue;
                }
                let start = i;
                while i < rtf.len() && rtf[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let word = std::str::from_utf8(&rtf[start..i]).unwrap_or("");
                let pstart = i;
                if i < rtf.len() && (rtf[i] == b'-' || rtf[i].is_ascii_digit()) {
                    i += 1;
                    while i < rtf.len() && rtf[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let param: Option<i64> = std::str::from_utf8(&rtf[pstart..i]).ok().and_then(|p| p.parse().ok());
                if i < rtf.len() && rtf[i] == b' ' {
                    i += 1;
                }
                if SKIP_DEST.contains(&word) {
                    st.skip = true;
                    continue;
                }
                match word {
                    "ansicpg" => {
                        if let Some(e) = param.and_then(|p| encoding_rs::Encoding::for_label(format!("windows-{p}").as_bytes())) {
                            enc = e;
                        }
                    }
                    "uc" => st.uc = param.unwrap_or(1).max(0) as usize,
                    "u" => {
                        if let Some(p) = param {
                            let cp = if p < 0 { (p + 65536) as u32 } else { p as u32 };
                            if !st.skip {
                                flush(&mut bytes, &mut out, enc);
                                // Surrogate halves arrive as two \u words; pair them.
                                if (0xDC00..0xE000).contains(&cp) {
                                    if let Some(hi) = out.pop().filter(|c| ('\u{E000}'..='\u{E3FF}').contains(c)) {
                                        let hi = hi as u32 - 0xE000 + 0xD800;
                                        if let Some(ch) = char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (cp - 0xDC00)) {
                                            out.push(ch);
                                        }
                                    }
                                } else if (0xD800..0xDC00).contains(&cp) {
                                    // Park the high half in the private use area until its low half arrives.
                                    out.push(char::from_u32(cp - 0xD800 + 0xE000).unwrap_or(' '));
                                } else if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                }
                            }
                            skip_chars = st.uc;
                        }
                    }
                    _ if st.skip => {}
                    "par" | "line" | "sect" | "page" | "row" => {
                        flush(&mut bytes, &mut out, enc);
                        out.push('\n');
                    }
                    "tab" | "cell" => {
                        flush(&mut bytes, &mut out, enc);
                        out.push('\t');
                    }
                    "emdash" => out.push('—'),
                    "endash" => out.push('–'),
                    "bullet" => out.push('•'),
                    "lquote" => out.push('‘'),
                    "rquote" => out.push('’'),
                    "ldblquote" => out.push('“'),
                    "rdblquote" => out.push('”'),
                    _ => {}
                }
            }
            b'\r' | b'\n' => i += 1,
            _ => {
                i += 1;
                if skip_chars > 0 {
                    skip_chars -= 1;
                    continue;
                }
                if !st.skip {
                    if c < 0x80 {
                        flush(&mut bytes, &mut out, enc);
                        out.push(c as char);
                    } else {
                        bytes.push(c);
                    }
                }
            }
        }
    }
    flush(&mut bytes, &mut out, enc);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn rtf_becomes_text() {
        let r = br"{\rtf1\ansi\ansicpg1254\deff0{\fonttbl{\f0 Arial;}}{\colortbl;\red0\green0\blue0;}
{\*\generator Test;}\pard Merhaba d\'fcnya \'fe\'f0\par
Unicode: \u351?\u287? and \{braces\}\tab end.\par
{\field{\*\fldinst HYPERLINK x}{\fldrslt link}}}";
        assert_eq!(super::to_text(r), "Merhaba dünya şğ\nUnicode: şğ and {braces}\tend.\nlink");
    }
}
