//! Reasoning vs final-answer splitting for OpenAI (`reasoning_content`) and Anthropic (`thinking` blocks).
//! Handles `<think>...</think>` (Qwen3.5, Xing) and `<|content_thinking|>...<|content_text|>` (Inkling).

/// Inkling's message-structure markers (tokens the detokenizer keeps visible for it).
const INKLING_MARKERS: &[&str] = &[
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
];

#[derive(Clone, Copy, PartialEq)]
enum InklingMode {
    Think,
    Content,
    /// The JSON of a tool call: kept with the content for the tool-call parser.
    ToolTail,
}

fn inkling_push(mode: &mut InklingMode, seg: &str, reasoning: &mut String, content: &mut String) {
    match mode {
        InklingMode::Think => reasoning.push_str(seg),
        InklingMode::Content | InklingMode::ToolTail => content.push_str(seg),
    }
}

/// Splits a completed model output into `(reasoning, content)`.
/// `started_in_think` is true when the prompt itself opened `<think>` (e.g. Xing with thinking enabled).
pub fn split_reasoning(raw: &str, started_in_think: bool) -> (Option<String>, String) {
    // 1. Inkling messages: `<|message_model|>` opens a message whose header is `<|content_thinking|>`,
    // `<|content_text|>` or `TOOL_NAME<|content_invoke_tool_json|>` (a tool call, kept in the content for
    // `parse_tool_calls` as "\nNAME<|content_invoke_tool_json|>{json}"), and `<|end_message|>` closes it.
    if INKLING_MARKERS.iter().any(|m| raw.contains(m)) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut mode = InklingMode::Content;
        let mut header = String::new();
        let mut in_header = false;
        let mut rest = raw;
        while !rest.is_empty() {
            let next = INKLING_MARKERS
                .iter()
                .filter_map(|m| rest.find(m).map(|p| (p, *m)))
                .min_by_key(|(p, _)| *p);
            let Some((pos, marker)) = next else {
                let seg = rest;
                if in_header {
                    header.push_str(seg);
                } else {
                    inkling_push(&mut mode, seg, &mut reasoning, &mut content);
                }
                break;
            };
            let seg = &rest[..pos];
            if in_header {
                header.push_str(seg);
            } else {
                inkling_push(&mut mode, seg, &mut reasoning, &mut content);
            }
            match marker {
                "<|message_model|>" => {
                    in_header = true;
                    header.clear();
                }
                "<|content_thinking|>" => {
                    in_header = false;
                    mode = InklingMode::Think;
                }
                "<|content_text|>" => {
                    in_header = false;
                    mode = InklingMode::Content;
                }
                "<|content_invoke_tool_json|>" => {
                    in_header = false;
                    content.push('\n');
                    content.push_str(header.trim());
                    content.push_str("<|content_invoke_tool_json|>");
                    mode = InklingMode::ToolTail;
                }
                _ => {
                    // `<|end_message|>`
                    in_header = false;
                    mode = InklingMode::Content;
                }
            }
            rest = &rest[pos + marker.len()..];
        }
        if in_header {
            // A header that never turned into a message: it was plain text.
            content.push_str(&header);
        }
        let r = reasoning.trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, content.trim_start().to_string());
    }

    // 1b. Gemma 4 thinking channel: `<|channel>thought\n ... <channel|>`.
    if raw.contains("<|channel>") || raw.contains("<channel|>") {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut in_think = started_in_think;
        let mut rest = raw;
        loop {
            let open = rest.find("<|channel>");
            let close = rest.find("<channel|>");
            let (pos, marker) = match (open, close) {
                (Some(o), Some(c)) if o < c => (o, "<|channel>"),
                (_, Some(c)) => (c, "<channel|>"),
                (Some(o), None) => (o, "<|channel>"),
                (None, None) => {
                    if in_think {
                        reasoning.push_str(rest);
                    } else {
                        content.push_str(rest);
                    }
                    break;
                }
            };
            let seg = &rest[..pos];
            if in_think {
                reasoning.push_str(seg);
            } else {
                content.push_str(seg);
            }
            rest = &rest[pos + marker.len()..];
            if marker == "<|channel>" {
                in_think = true;
                // The channel's label ("thought") and the newline after it are not reasoning text.
                rest = rest
                    .strip_prefix("thought")
                    .map(|r| r.strip_prefix('\n').unwrap_or(r))
                    .unwrap_or(rest);
            } else {
                in_think = false;
            }
        }
        let r = reasoning.trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, content.trim_start().to_string());
    }

    // 2. Standard <think> ... </think> (Qwen3.5 & Xing) and [THINK] ... [/THINK] (Mistral / NemoChonk)
    for (open_tag, close_tag) in [("<think>", "</think>"), ("[THINK]", "[/THINK]")] {
        if let Some(end_idx) = raw.find(close_tag) {
            let before = &raw[..end_idx];
            let after = &raw[end_idx + close_tag.len()..];
            let before_clean = before.trim_start().strip_prefix(open_tag).unwrap_or(before).trim();
            let r_opt = if before_clean.is_empty() {
                None
            } else {
                Some(before_clean.to_string())
            };
            return (r_opt, after.trim_start().to_string());
        }
    }

    if started_in_think {
        let trimmed = raw.trim_start();
        let r = trimmed
            .strip_prefix("<think>")
            .or_else(|| trimmed.strip_prefix("[THINK]"))
            .unwrap_or(raw)
            .trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, String::new());
    }

    if let Some(after_open) = raw
        .trim_start()
        .strip_prefix("<think>")
        .or_else(|| raw.trim_start().strip_prefix("[THINK]"))
    {
        let r = after_open.trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, String::new());
    }

    (None, raw.to_string())
}

const TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|message_model|>",
    "<|end_message|>",
    "<|content_invoke_tool_json|>",
    "<|channel>",
    "<channel|>",
];

/// Incremental streaming splitter emitting `(reasoning_delta, content_delta)` chunks.
pub struct StreamReasoningSplitter {
    in_think: bool,
    buf: String,
    trim_leading_content_ws: bool,
    /// Inkling: inside a message header (after `<|message_model|>`, before its `<|content_*|>` marker).
    header: bool,
    header_buf: String,
    /// Inkling: inside a tool call's JSON, which is not streamed (the final parse reads it).
    tool_tail: bool,
    /// Gemma 4: just opened a `<|channel>`; its "thought\n" label is not reasoning text.
    strip_label: bool,
    label_buf: String,
}

impl StreamReasoningSplitter {
    pub fn new(started_in_think: bool) -> Self {
        Self {
            in_think: started_in_think,
            buf: String::new(),
            trim_leading_content_ws: false,
            header: false,
            header_buf: String::new(),
            tool_tail: false,
            strip_label: false,
            label_buf: String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> (String, String) {
        self.buf.push_str(piece);
        self.drain(false)
    }

    pub fn flush(&mut self) -> (String, String) {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> (String, String) {
        let mut out_r = String::new();
        let mut out_c = String::new();
        loop {
            // Find earliest complete tag in self.buf
            let mut best: Option<(usize, &str)> = None;
            for &tag in TAGS {
                if let Some(pos) = self.buf.find(tag) {
                    if best.is_none_or(|(bp, _)| pos < bp) {
                        best = Some((pos, tag));
                    }
                }
            }
            if let Some((pos, tag)) = best {
                let seg: String = self.buf.drain(..pos).collect();
                self.emit_seg(&seg, &mut out_r, &mut out_c);
                match tag {
                    "<think>" | "[THINK]" | "<|content_thinking|>" => {
                        self.in_think = true;
                        self.header = false;
                    }
                    "</think>" | "[/THINK]" | "<|content_text|>" => {
                        self.in_think = false;
                        self.header = false;
                        self.trim_leading_content_ws = true;
                    }
                    "<|channel>" => {
                        self.in_think = true;
                        self.header = false;
                        self.strip_label = true;
                        self.label_buf.clear();
                    }
                    "<channel|>" => {
                        // A label that never completed was reasoning text.
                        if self.strip_label {
                            self.strip_label = false;
                            let pending = std::mem::take(&mut self.label_buf);
                            out_r.push_str(&pending);
                        }
                        self.in_think = false;
                        self.trim_leading_content_ws = true;
                    }
                    "<|message_model|>" => {
                        self.header = true;
                        self.header_buf.clear();
                    }
                    "<|content_invoke_tool_json|>" => {
                        // The header was the tool's name; the call itself is parsed from the full text.
                        self.header = false;
                        self.header_buf.clear();
                        self.tool_tail = true;
                    }
                    "<|end_message|>" => {
                        self.header = false;
                        self.tool_tail = false;
                        self.in_think = false;
                    }
                    _ => {}
                }
                self.buf.drain(..tag.len());
                continue;
            }
            if eof {
                let rem = std::mem::take(&mut self.buf);
                self.emit_seg(&rem, &mut out_r, &mut out_c);
                if self.header {
                    // A header that never turned into a message was plain text.
                    self.header = false;
                    let h = std::mem::take(&mut self.header_buf);
                    self.emit_seg(&h, &mut out_r, &mut out_c);
                }
                if self.strip_label {
                    self.strip_label = false;
                    out_r.push_str(&std::mem::take(&mut self.label_buf));
                }
                break;
            }
            // Hold back any suffix that could be a prefix of a tag
            let keep = self.partial_tag_suffix_len();
            let emit_len = self.buf.len().saturating_sub(keep);
            if emit_len > 0 {
                // Ensure UTF-8 char boundary
                let mut safe = emit_len;
                while safe > 0 && !self.buf.is_char_boundary(safe) {
                    safe -= 1;
                }
                if safe > 0 {
                    let seg: String = self.buf.drain(..safe).collect();
                    self.emit_seg(&seg, &mut out_r, &mut out_c);
                }
            }
            break;
        }
        (out_r, out_c)
    }

    fn emit_seg(&mut self, seg: &str, out_r: &mut String, out_c: &mut String) {
        if seg.is_empty() || self.tool_tail {
            return;
        }
        if self.header {
            self.header_buf.push_str(seg);
            return;
        }
        if self.strip_label && self.in_think {
            self.label_buf.push_str(seg);
            const LABEL: &str = "thought\n";
            let b = self.label_buf.as_str();
            if let Some(after) = b.strip_prefix(LABEL) {
                out_r.push_str(after);
            } else if LABEL.starts_with(b) {
                return; // still could be the label
            } else if let Some(after) = b.strip_prefix("thought") {
                out_r.push_str(after);
            } else {
                out_r.push_str(b);
            }
            self.strip_label = false;
            self.label_buf.clear();
            return;
        }
        if self.in_think {
            out_r.push_str(seg);
        } else if self.trim_leading_content_ws {
            let trimmed = seg.trim_start();
            if !trimmed.is_empty() {
                self.trim_leading_content_ws = false;
                out_c.push_str(trimmed);
            }
        } else {
            out_c.push_str(seg);
        }
    }

    fn partial_tag_suffix_len(&self) -> usize {
        let mut max_keep = 0usize;
        for &tag in TAGS {
            let limit = (tag.len() - 1).min(self.buf.len());
            for len in 1..=limit {
                if self.buf.ends_with(&tag[..len]) {
                    max_keep = max_keep.max(len);
                }
            }
        }
        max_keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_qwen_xing_and_inkling_reasoning() {
        // Qwen3.5 empty think leak
        assert_eq!(split_reasoning("<think>\n\n</think>\n\nParis", false), (None, "Paris".into()));
        // Qwen3.5 real think
        assert_eq!(
            split_reasoning("<think>\nFrance -> Paris\n</think>\n\nParis", false),
            (Some("France -> Paris".into()), "Paris".into())
        );
        // Xing (started inside <think>)
        assert_eq!(
            split_reasoning("Thinking...\n</think>\nParis", true),
            (Some("Thinking...".into()), "Paris".into())
        );
        // Inkling
        assert_eq!(
            split_reasoning("<|content_thinking|>Need one word.<|content_text|>Paris", false),
            (Some("Need one word.".into()), "Paris".into())
        );
        assert_eq!(split_reasoning("<|content_text|>Paris", false), (None, "Paris".into()));

        // Streaming splitter across arbitrary chunk boundaries
        let mut sp = StreamReasoningSplitter::new(false);
        let mut r_all = String::new();
        let mut c_all = String::new();
        for ch in ["<|content_", "thinking|>Step 1", "<|content_te", "xt|>\nParis"] {
            let (r, c) = sp.push(ch);
            r_all.push_str(&r);
            c_all.push_str(&c);
        }
        let (r, c) = sp.flush();
        r_all.push_str(&r);
        c_all.push_str(&c);
        assert_eq!(r_all, "Step 1");
        assert_eq!(c_all, "Paris");
    }

    #[test]
    fn mistral_think_brackets_split_in_both_splitters() {
        // NemoChonk / Mistral [THINK]...[/THINK]
        assert_eq!(
            split_reasoning("[THINK]France -> Paris[/THINK]Paris", false),
            (Some("France -> Paris".into()), "Paris".into())
        );
        assert_eq!(split_reasoning("[THINK][/THINK]\nParis", false), (None, "Paris".into()));
        assert_eq!(
            split_reasoning("[THINK]still going", false),
            (Some("still going".into()), String::new())
        );

        let mut sp = StreamReasoningSplitter::new(false);
        let (mut r_all, mut c_all) = (String::new(), String::new());
        for ch in ["[TH", "INK]Step", " 1[/TH", "INK]\nPar", "is"] {
            let (r, c) = sp.push(ch);
            r_all.push_str(&r);
            c_all.push_str(&c);
        }
        let (r, c) = sp.flush();
        r_all.push_str(&r);
        c_all.push_str(&c);
        assert_eq!(r_all.trim(), "Step 1");
        assert_eq!(c_all, "Paris");
    }

    const INKLING_CALL: &str = "<|message_model|><|content_thinking|>Let me look at the directory first.<|end_message|>\
        <|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}<|end_message|>";

    #[test]
    fn inkling_tool_call_message_is_not_reasoning() {
        let (r, c) = split_reasoning(INKLING_CALL, false);
        assert_eq!(r.as_deref(), Some("Let me look at the directory first."));
        assert_eq!(
            c,
            "bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}"
                .replace("bash<", "\nbash<")
                .trim_start()
        );
        // Thinking, then a text message.
        let (r, c) = split_reasoning(
            "<|message_model|><|content_thinking|>Need a word.<|end_message|><|message_model|><|content_text|>Paris<|end_message|>",
            false,
        );
        assert_eq!((r.as_deref(), c.as_str()), (Some("Need a word."), "Paris"));
        // Plain text after a header that never became a message is kept.
        assert_eq!(split_reasoning("<|message_model|>hello", false).1, "hello");
    }

    #[test]
    fn inkling_stream_never_leaks_the_tool_call() {
        // Every possible split of the output into two chunks gives the same streamed text.
        let want_r = "Let me look at the directory first.";
        for cut in 0..=INKLING_CALL.len() {
            if !INKLING_CALL.is_char_boundary(cut) {
                continue;
            }
            let mut sp = StreamReasoningSplitter::new(false);
            let (mut r_all, mut c_all) = (String::new(), String::new());
            for chunk in [&INKLING_CALL[..cut], &INKLING_CALL[cut..]] {
                let (r, c) = sp.push(chunk);
                r_all.push_str(&r);
                c_all.push_str(&c);
            }
            let (r, c) = sp.flush();
            r_all.push_str(&r);
            c_all.push_str(&c);
            assert_eq!(r_all, want_r, "cut {cut}");
            assert_eq!(c_all, "", "cut {cut}: the call leaked into the content stream");
        }
    }

    #[test]
    fn gemma_thinking_channel_splits_in_both_splitters() {
        let raw = "<|channel>thought\nUser wants files.<channel|><|channel>thought\n<channel|><|tool_call>call:ls{}<tool_call|>";
        let (r, c) = split_reasoning(raw, false);
        assert_eq!(r.as_deref(), Some("User wants files."));
        assert_eq!(c, "<|tool_call>call:ls{}<tool_call|>");
        // The prompt itself opened the channel (after a tool result): no marker, no label.
        let (r, c) = split_reasoning("Still thinking.<channel|>Done.", true);
        assert_eq!((r.as_deref(), c.as_str()), (Some("Still thinking."), "Done."));
        // Streaming, split at every position: the label never reaches the reasoning text.
        for cut in 0..=raw.len() {
            if !raw.is_char_boundary(cut) {
                continue;
            }
            let mut sp = StreamReasoningSplitter::new(false);
            let (mut r_all, mut c_all) = (String::new(), String::new());
            for chunk in [&raw[..cut], &raw[cut..]] {
                let (r, c) = sp.push(chunk);
                r_all.push_str(&r);
                c_all.push_str(&c);
            }
            let (r, c) = sp.flush();
            r_all.push_str(&r);
            c_all.push_str(&c);
            assert_eq!(r_all, "User wants files.", "cut {cut}");
            assert_eq!(c_all, "<|tool_call>call:ls{}<tool_call|>", "cut {cut}");
        }
    }
}
