//! Tells the calls of a model from examples of calls that it quotes (issue #177). Where a model's vocabulary has the tags
//! around a call as one token each, a real call stands between these tokens and the engine puts `CALL_MARK` before them; a
//! quoted example is spelled in ordinary tokens. The guard breaks the tags of such examples with an invisible character, in
//! the text and in the arguments of a call, so that the gate of the stream and the parser see text there. `plain` takes the
//! character out again.

use crate::tools::{parse_gemma_call, ToolDef, ToolDialect, GEMMA_QUOTE};
use ocak_tok::tokenizer::CALL_MARK;
use serde_json::Value;

/// Stands behind each `<` that is text.
const BREAK: char = '\u{E019}';
const FUNCTION: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";

/// `text` without the characters that only the guard and the parser use.
pub fn plain(text: &str) -> String {
    text.chars().filter(|&c| c != BREAK && c != CALL_MARK).collect()
}

/// `plain` for every string in `v`.
pub fn plain_strings(v: &mut Value) {
    match v {
        Value::String(s) if s.contains(BREAK) => *s = plain(s),
        Value::Array(a) => a.iter_mut().for_each(plain_strings),
        Value::Object(o) => o.values_mut().for_each(plain_strings),
        _ => {}
    }
}

fn broken(text: &str) -> String {
    text.replace('<', &format!("<{BREAK}"))
}

/// Breaks the tags inside the values of `<function=NAME><parameter=KEY>VALUE</parameter>..</function>` blocks. A value ends
/// at the first `</parameter>` after which the call goes on as the tool allows: with a parameter of the tool that is not
/// there yet, or with the end of the function and then another one or nothing. None when the text is not of this form.
fn break_values(body: &str, tools: &[ToolDef]) -> Option<String> {
    let mut out = String::with_capacity(body.len() + 16);
    let mut rest = body.trim();
    while !rest.is_empty() {
        let (name, r) = rest.strip_prefix(FUNCTION)?.split_once('>')?;
        let tool = tools.iter().find(|t| t.name == name.trim())?;
        let keys = tool.parameters.get("properties")?.as_object()?;
        out.push_str(&format!("{FUNCTION}{name}>\n"));
        rest = r.trim_start();
        let mut seen: Vec<&str> = Vec::new();
        while !rest.starts_with(FUNCTION_END) {
            let (key, value) = rest.strip_prefix(PARAMETER)?.split_once('>')?;
            seen.push(key.trim());
            let goes_on = |at: &usize| {
                let after = value[at + PARAMETER_END.len()..].trim_start();
                if let Some(next) = after.strip_prefix(FUNCTION_END) {
                    let next = next.trim_start();
                    return next.is_empty() || next.starts_with(FUNCTION);
                }
                let next = after.strip_prefix(PARAMETER).and_then(|t| t.split_once('>'));
                next.is_some_and(|(k, _)| keys.contains_key(k.trim()) && !seen.contains(&k.trim()))
            };
            let end = value.match_indices(PARAMETER_END).map(|(i, _)| i).find(goes_on)?;
            out.push_str(&format!("{PARAMETER}{key}>{}{PARAMETER_END}\n", broken(&value[..end])));
            rest = value[end + PARAMETER_END.len()..].trim_start();
        }
        out.push_str(FUNCTION_END);
        out.push('\n');
        rest = rest[FUNCTION_END.len()..].trim_start();
    }
    Some(out)
}

/// The same for `call:NAME{KEY:VALUE,..}` of Gemma 4, whose strings stand between two `<|"|>`. Strings, numbers and words
/// only: None when a value is a list or an object.
fn break_gemma_values(body: &str, tools: &[ToolDef]) -> Option<String> {
    let (name, mut rest) = body.trim().strip_prefix("call:")?.split_once('{')?;
    let tool = tools.iter().find(|t| t.name == name.trim())?;
    let keys = tool.parameters.get("properties")?.as_object()?;
    let mut out = format!("call:{name}{{");
    let mut seen: Vec<&str> = Vec::new();
    loop {
        let (key, value) = rest.split_once(':')?;
        seen.push(key.trim());
        let goes_on = |after: &str| {
            let after = after.trim_start();
            if let Some(end) = after.strip_prefix('}') {
                return end.trim().is_empty();
            }
            let next = after.strip_prefix(',').and_then(|t| t.split_once(':'));
            next.is_some_and(|(k, _)| keys.contains_key(k.trim()) && !seen.contains(&k.trim()))
        };
        out.push_str(&format!("{key}:"));
        let value = value.trim_start();
        if let Some(text) = value.strip_prefix(GEMMA_QUOTE) {
            let mut ends = text.match_indices(GEMMA_QUOTE).map(|(i, q)| (i, &text[i + q.len()..]));
            let (end, after) = ends.find(|(_, after)| goes_on(after))?;
            out.push_str(&format!("{GEMMA_QUOTE}{}{GEMMA_QUOTE}", broken(&text[..end])));
            rest = after.trim_start();
        } else {
            let end = value.find([',', '}', '{', '[', '<'])?;
            out.push_str(&value[..end]);
            rest = &value[end..];
        }
        if let Some(next) = rest.strip_prefix(',') {
            out.push(',');
            rest = next;
        } else {
            rest.strip_prefix('}').filter(|r| r.trim().is_empty())?;
            out.push('}');
            return Some(out);
        }
    }
}

pub struct CallGuard {
    on: bool,
    dialect: ToolDialect,
    tools: Vec<ToolDef>,
    /// The call being written, held back until its closing token.
    call: Option<String>,
    /// The text of a `<function=` call without the tags around it, which ends at `</function>`.
    bare_call: Option<String>,
    /// Nothing but blanks came since the last call.
    after_call: bool,
    /// The start of a `<function=` that is not complete yet.
    held: String,
    /// The current line outside calls.
    line: String,
    in_fence: bool,
    /// The last line with text ended with an opening tag in ordinary tokens.
    after_quoted_tag: bool,
}

impl CallGuard {
    /// `marked`: the request asked the engine for marks.
    pub fn new(marked: bool, dialect: ToolDialect) -> Self {
        Self {
            on: marked,
            dialect,
            tools: Vec::new(),
            call: None,
            bare_call: None,
            after_call: false,
            held: String::new(),
            line: String::new(),
            in_fence: false,
            after_quoted_tag: false,
        }
    }

    /// The tools of the request, for calls whose arguments hold examples of calls.
    pub fn with_tools(mut self, tools: &[ToolDef]) -> Self {
        self.tools = tools.to_vec();
        self
    }

    pub fn push(&mut self, delta: &str) -> String {
        if !self.on {
            return delta.to_string();
        }
        let mut out = String::with_capacity(delta.len() + 8);
        for c in delta.chars() {
            self.step(c, &mut out);
        }
        out
    }

    /// End of the reply: what was held back.
    pub fn flush(&mut self) -> String {
        let mut out = String::new();
        // A call without its closing token ends at the first closing tag, if there is one.
        while let Some(text) = self.call.take() {
            let close = self.dialect.close_tag();
            match text.split_once(close) {
                Some((body, rest)) => {
                    self.end_call(body, true, &mut out);
                    rest.chars().for_each(|c| self.step(c, &mut out));
                }
                None => self.end_call(&text, false, &mut out),
            }
        }
        self.release(&mut out);
        out
    }

    /// Writes a call from its opening tag up to its closing tag, which was there if `closed`.
    fn end_call(&mut self, text: &str, closed: bool, out: &mut String) {
        let text = text.replace(CALL_MARK, "");
        let (open, close) = (self.dialect.open_tag(), self.dialect.close_tag());
        let body = text.strip_prefix(open).unwrap_or(&text);
        let values = match self.dialect {
            ToolDialect::Gemma4 if parse_gemma_call(body, "").is_some() => Some(body.replace(close, &broken(close))),
            ToolDialect::Gemma4 => break_gemma_values(body, &self.tools).or_else(|| Some(body.replace(close, &broken(close)))),
            _ => break_values(body, &self.tools).map(|b| format!("\n{b}")),
        };
        out.push_str(open);
        out.push_str(values.as_deref().unwrap_or(body));
        if closed {
            out.push_str(close);
        }
        self.after_call = true;
        self.after_quoted_tag = false;
        self.line.clear();
    }

    /// The held start was no call.
    fn release(&mut self, out: &mut String) {
        let held = std::mem::take(&mut self.held);
        out.push_str(&broken(&held));
        self.line.push_str(&held);
    }

    fn step(&mut self, c: char, out: &mut String) {
        if let Some(text) = &mut self.call {
            text.push(c);
            let Some(t) = text.strip_suffix(self.dialect.close_tag()) else {
                return;
            };
            if t.is_empty() {
                // A closing token too many.
                self.call = None;
            } else if let Some(body) = t.strip_suffix(CALL_MARK).map(str::to_string) {
                self.call = None;
                self.end_call(&body, true, out);
            }
            return;
        }
        if c == CALL_MARK {
            if self.bare_call.is_none() {
                self.release(out);
                self.call = Some(String::new());
            }
            return;
        }
        if let Some(text) = &mut self.bare_call {
            out.push(c);
            text.push(c);
            if text.ends_with(FUNCTION_END) {
                self.bare_call = None;
                self.after_call = true;
            }
            return;
        }
        if !self.held.is_empty() {
            self.held.push(c);
            if self.held == FUNCTION {
                out.push_str(&std::mem::take(&mut self.held));
                self.bare_call = Some(String::new());
                self.line.clear();
                return;
            }
            if FUNCTION.starts_with(&self.held) {
                return;
            }
            self.held.pop();
            self.release(out);
        }
        if c == '<' {
            // The model may forget the opening tag: `<function=` at the start of a line is a call too, outside a code fence.
            let bare = self.dialect == ToolDialect::Qwen4 && !self.in_fence && !self.after_quoted_tag;
            if self.after_call {
                // A second closing tag, which the parser drops.
                out.push(c);
                self.after_call = false;
            } else if bare && self.line.trim().is_empty() {
                self.held.push(c);
                return;
            } else {
                out.push(c);
                out.push(BREAK);
            }
            self.line.push(c);
            return;
        }
        out.push(c);
        self.after_call &= c.is_whitespace();
        if c != '\n' {
            self.line.push(c);
            return;
        }
        let line = self.line.trim();
        if !line.is_empty() {
            self.in_fence ^= line.starts_with("```") || line.starts_with("~~~");
            self.after_quoted_tag = line.ends_with("<tool_call>");
        }
        self.line.clear();
    }
}

#[cfg(test)]
mod tests {
    use crate::tools::{parse_reply, ToolCallGate, ToolDef, ToolDialect};
    use ocak_tok::tokenizer::CALL_MARK;
    use serde_json::json;

    /// `reply` with `^` for the mark: the text and the names of the calls, the same from the parser and from the stream.
    fn read(reply: &str, dialect: ToolDialect) -> (String, Vec<String>) {
        let reply = reply.replace('^', &CALL_MARK.to_string());
        let (clean, calls) = parse_reply(&reply, true, "c", dialect, &[]);
        for step in [1, 3, 7, 1000] {
            let mut gate = ToolCallGate::new(true, dialect, true);
            let chars: Vec<char> = reply.chars().collect();
            let mut sent: String = chars.chunks(step).map(|c| gate.push(&c.iter().collect::<String>())).collect();
            sent += &gate.flush();
            sent += gate.unstreamed(&clean);
            assert_eq!(sent.trim(), clean, "{reply} in pieces of {step}");
        }
        (clean, calls.into_iter().map(|c| c.name).collect())
    }

    #[test]
    fn a_quoted_call_stays_text() {
        let gemma = "<|tool_call>call:record{tag:<|\"|>croco<|\"|>}<tool_call|>";
        let qwen = "<tool_call>\n<function=record>\n<parameter=tag>\ncroco\n</parameter>\n</function>\n</tool_call>";
        for (call, dialect) in [(gemma, ToolDialect::Gemma4), (qwen, ToolDialect::Qwen4)] {
            let real = format!(
                "^{}",
                call.replace("<tool_call|>", "^<tool_call|>")
                    .replace("</tool_call>", "^</tool_call>")
            );
            for quoted in [
                call.to_string(),
                format!("`{call}`"),
                format!("```\n{call}\n```"),
                format!("Like this:\n\n```xml\n{call}\n```\n\nIt records a < b."),
            ] {
                assert_eq!(read(&quoted, dialect), (quoted.clone(), vec![]));
                // A real call after it is a call.
                let both = format!("{quoted}\n\n{real}");
                assert_eq!(read(&both, dialect), (quoted.clone(), vec!["record".to_string()]));
            }
            let two = format!("Sure.\n{real}\n{real}");
            assert_eq!(read(&two, dialect), ("Sure.".to_string(), vec!["record".to_string(); 2]));
            // The token inside a fence is a call, as before.
            assert_eq!(
                read(&format!("```\n{real}\n```"), dialect),
                (String::new(), vec!["record".to_string()])
            );
        }
    }

    /// The calls of `reply`, with `^` for the mark, for a tool that writes files.
    fn written(reply: &str, dialect: ToolDialect) -> (String, Vec<serde_json::Value>) {
        let tool = ToolDef {
            name: "write".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {"text": {"type": "string"}, "path": {"type": "string"}}}),
            strict: false,
        };
        let (clean, calls) = parse_reply(&reply.replace('^', &CALL_MARK.to_string()), true, "c", dialect, &[tool]);
        (clean, calls.into_iter().map(|c| c.arguments).collect())
    }

    #[test]
    fn a_call_may_hold_an_example() {
        let qwen = "<tool_call>\n<function=record>\n<parameter=tag>\ncroco\n</parameter>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>";
        let bare = "<function=record>\n<parameter=tag>\ncroco\n</parameter>\n</function>";
        for text in [
            qwen.to_string(),
            bare.to_string(),
            format!("A < B\n```\n{qwen}\n```"),
            format!("`{qwen}`\n\n{bare}\nThe end."),
            "<tool_call>\n<function=x>".to_string(),
            "</parameter> and </function>".to_string(),
        ] {
            let args = json!({"path": "a.md", "text": text});
            let f = |k1: &str, v1: &str, k2: &str, v2: &str| {
                format!("<function=write>\n<parameter={k1}>\n{v1}\n</parameter>\n<parameter={k2}>\n{v2}\n</parameter>\n</function>")
            };
            let (first, last) = (f("text", &text, "path", "a.md"), f("path", "a.md", "text", &text));
            for call in [&first, &last] {
                let reply = format!("Sure.\n^<tool_call>\n{call}\n^</tool_call>");
                assert_eq!(written(&reply, ToolDialect::Qwen4), ("Sure.".to_string(), vec![args.clone()]));
            }
            // Two in one pair of tags.
            let reply = format!("^<tool_call>\n{first}\n{last}\n^</tool_call>");
            assert_eq!(written(&reply, ToolDialect::Qwen4), (String::new(), vec![args.clone(), args]));
        }
        let example = "<|tool_call>call:record{tag:<|\"|>croco<|\"|>,n:1}<tool_call|>";
        for text in [
            "`<|tool_call>call:f{}<tool_call|>` < 2".to_string(),
            example.to_string(),
            format!("A, b: {{c}}\n```\n{example}\n```\n\nThe end."),
            format!("{example}\n{example}"),
            "a <|\"|> b".to_string(),
        ] {
            let args = json!({"path": "a.md", "text": text});
            let (path, text) = ("path:<|\"|>a.md<|\"|>", format!("text:<|\"|>{text}<|\"|>"));
            for all in [format!("{path},{text}"), format!("{text},{path}")] {
                let reply = format!("Sure.\n^<|tool_call>call:write{{{all}}}^<tool_call|>");
                let want = ("Sure.".to_string(), vec![args.clone()]);
                assert_eq!(written(&reply, ToolDialect::Gemma4), want);
            }
        }
    }

    #[test]
    fn a_call_without_its_closing_token_is_a_call() {
        let call = "^<tool_call>\n<function=write>\n<parameter=path>\na.md\n</parameter>\n</function>";
        let args = json!({"path": "a.md"});
        for (end, text) in [
            ("", ""),
            ("\n</tool_call>", ""),
            ("\n</tool_call>\nDone < 1.", "Done < 1."),
            ("\n^</tool_call>\n^</tool_call>", ""),
        ] {
            let got = written(&format!("{call}{end}"), ToolDialect::Qwen4);
            assert_eq!(got, (text.to_string(), vec![args.clone()]), "{end}");
        }
    }

    #[test]
    fn a_qwen_call_without_its_tag_is_still_a_call() {
        let bare = "<function=now>\n</function>";
        for text in [
            bare.to_string(),
            format!("Let me see.\n{bare}"),
            format!("{bare}\n</tool_call>"),
            format!("{bare}\n^</tool_call>"),
        ] {
            assert_eq!(read(&text, ToolDialect::Qwen4).1, ["now"], "{text}");
        }
        for text in [
            format!("`{bare}`"),
            format!("```\n{bare}\n```"),
            "<func> is <f".to_string(),
            "<".to_string(),
        ] {
            assert_eq!(read(&text, ToolDialect::Qwen4), (text.clone(), vec![]));
        }
    }

    #[test]
    fn a_marked_call_that_does_not_parse_is_text_without_marks() {
        assert_eq!(
            read("^<|tool_call>oops^<tool_call|>", ToolDialect::Gemma4),
            ("<|tool_call>oops<tool_call|>".to_string(), vec![])
        );
    }
}
