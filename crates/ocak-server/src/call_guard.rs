//! Tells the calls of a model from examples of calls that it quotes (issue #177). Where a model's vocabulary has the opening
//! tag of a call as one token, a real call starts with that token and the engine puts `CALL_MARK` before it; a quoted
//! example is spelled in ordinary tokens. The guard breaks the tags of such examples with an invisible character, so that
//! the gate of the stream and the parser see text there. `plain` takes the character out again.

use crate::tools::ToolDialect;
use ocak_tok::tokenizer::CALL_MARK;

/// Stands behind each `<` that starts no call.
const BREAK: char = '\u{E019}';
const BARE: &str = "<function=";

/// `text` without the characters that only the guard and the parser use.
pub fn plain(text: &str) -> String {
    text.chars().filter(|&c| c != BREAK && c != CALL_MARK).collect()
}

pub struct CallGuard {
    on: bool,
    /// The model may forget the opening tag: `<function=` at the start of a line is a call too, outside a code fence.
    bare: bool,
    close: &'static str,
    /// Inside a call: what ends it, and its text so far.
    call: Option<(&'static str, String)>,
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
            bare: dialect == ToolDialect::Qwen4,
            close: if dialect == ToolDialect::Gemma4 {
                "<tool_call|>"
            } else {
                "</tool_call>"
            },
            call: None,
            after_call: false,
            held: String::new(),
            line: String::new(),
            in_fence: false,
            after_quoted_tag: false,
        }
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
        self.release(&mut out);
        out
    }

    fn begin(&mut self, close: &'static str) {
        self.call = Some((close, String::new()));
        self.line.clear();
    }

    /// The held start was no call.
    fn release(&mut self, out: &mut String) {
        let held = std::mem::take(&mut self.held);
        if let Some(rest) = held.strip_prefix('<') {
            out.push('<');
            out.push(BREAK);
            out.push_str(rest);
            self.line.push_str(&held);
        }
    }

    fn step(&mut self, c: char, out: &mut String) {
        if let Some((close, text)) = &mut self.call {
            // A tag inside a call is part of its arguments.
            if c != CALL_MARK {
                out.push(c);
                text.push(c);
                if text.ends_with(*close) {
                    self.call = None;
                    self.after_call = true;
                    self.after_quoted_tag = false;
                }
            }
            return;
        }
        if c == CALL_MARK {
            self.release(out);
            self.begin(self.close);
            return;
        }
        if !self.held.is_empty() {
            self.held.push(c);
            if self.held == BARE {
                out.push_str(&std::mem::take(&mut self.held));
                self.begin("</function>");
                return;
            }
            if BARE.starts_with(&self.held) {
                return;
            }
            self.held.pop();
            self.release(out);
        }
        if c == '<' {
            if self.after_call {
                // A second closing tag, which the parser drops.
                out.push(c);
                self.after_call = false;
            } else if self.bare && !self.in_fence && !self.after_quoted_tag && self.line.trim().is_empty() {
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
    use crate::tools::{parse_reply, ToolCallGate, ToolDialect};
    use ocak_tok::tokenizer::CALL_MARK;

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
            for quoted in [
                call.to_string(),
                format!("`{call}`"),
                format!("```\n{call}\n```"),
                format!("Like this:\n\n```xml\n{call}\n```\n\nIt records a < b."),
            ] {
                assert_eq!(read(&quoted, dialect), (quoted.clone(), vec![]));
                // A real call after it is a call.
                let both = format!("{quoted}\n\n^{call}");
                assert_eq!(read(&both, dialect), (quoted.clone(), vec!["record".to_string()]));
            }
            let two = format!("Sure.\n^{call}\n^{call}");
            assert_eq!(read(&two, dialect), ("Sure.".to_string(), vec!["record".to_string(); 2]));
            // The token inside a fence is a call, as before.
            assert_eq!(
                read(&format!("```\n^{call}\n```"), dialect),
                (String::new(), vec!["record".to_string()])
            );
        }
    }

    #[test]
    fn a_call_may_hold_an_example() {
        let inner = "<tool_call>\n<function=x>";
        let call = format!("^<tool_call>\n<function=write>\n<parameter=text>\nA < B\n{inner}\n</parameter>\n</function>\n</tool_call>");
        let (clean, calls) = parse_reply(&call.replace('^', &CALL_MARK.to_string()), true, "c", ToolDialect::Qwen4, &[]);
        assert_eq!(clean, "");
        assert_eq!(calls[0].arguments["text"], format!("A < B\n{inner}"));
    }

    #[test]
    fn a_qwen_call_without_its_tag_is_still_a_call() {
        let bare = "<function=now>\n</function>";
        for text in [bare.to_string(), format!("Let me see.\n{bare}"), format!("{bare}\n</tool_call>")] {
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
            read("^<|tool_call>oops<tool_call|>", ToolDialect::Gemma4),
            ("<|tool_call>oops<tool_call|>".to_string(), vec![])
        );
    }
}
