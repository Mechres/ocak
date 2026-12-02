//! Native OpenAI & Anthropic tool-calling prompt injection and `<tool_call>` parser.
use ocak_tok::ChatMessage;
use serde_json::{json, Value};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

pub fn extract_openai_tools(raw: &[Value]) -> Vec<ToolDef> {
    raw.iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name")?.as_str()?.to_string();
            let description = f.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let parameters = f
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(ToolDef {
                name,
                description,
                parameters,
            })
        })
        .collect()
}

pub fn extract_anthropic_tools(raw: &[Value]) -> Vec<ToolDef> {
    raw.iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?.to_string();
            let description = t.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let parameters = t
                .get("input_schema")
                .or_else(|| t.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(ToolDef {
                name,
                description,
                parameters,
            })
        })
        .collect()
}

/// `tool_choice` of either API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    /// Tools must not be called: they are left out of the prompt.
    None,
    /// At least one tool must be called (OpenAI "required", Anthropic "any").
    Required,
    /// This tool must be called.
    Named(String),
}

impl ToolChoice {
    /// OpenAI: "auto" | "none" | "required" | {"type": "function", "function": {"name": ..}}.
    /// Anthropic: {"type": "auto" | "any" | "none" | "tool", "name": ..}.
    pub fn parse(v: Option<&Value>) -> Self {
        let Some(v) = v else { return Self::Auto };
        if let Some(s) = v.as_str() {
            return match s {
                "none" => Self::None,
                "required" | "any" => Self::Required,
                _ => Self::Auto,
            };
        }
        let name = v
            .get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| v.get("name"))
            .and_then(|n| n.as_str());
        match (v.get("type").and_then(|t| t.as_str()), name) {
            (Some("none"), _) => Self::None,
            (Some("any") | Some("required"), _) => Self::Required,
            (Some("function") | Some("tool"), Some(n)) => Self::Named(n.to_string()),
            _ => Self::Auto,
        }
    }

    /// Restricts the tool list (none / one named tool).
    pub fn filter(&self, tools: Vec<ToolDef>) -> Vec<ToolDef> {
        match self {
            Self::None => Vec::new(),
            Self::Named(n) => tools.into_iter().filter(|t| &t.name == n).collect(),
            _ => tools,
        }
    }

    /// Assistant-turn prefill that forces the call when the reply starts with the answer (not
    /// inside an open reasoning block): a named tool gets `<tool_call>` plus its name, so the model
    /// can only write the arguments; "required" gets the bare tag and the model picks the tool.
    /// The prefill is prepended to the generated text before parsing.
    pub fn prefill(&self) -> Option<String> {
        match self {
            Self::Required => Some("<tool_call>\n".to_string()),
            Self::Named(n) => Some(format!(
                "<tool_call>\n{{\"name\": {}, \"arguments\": ",
                serde_json::to_string(n).ok()?
            )),
            _ => None,
        }
    }

    /// Appends the "must call" instruction to the tools system message (models without
    /// constrained decoding follow it reliably enough; nothing is forced).
    pub fn instruct(&self, msgs: &mut [ChatMessage]) {
        let text = match self {
            Self::Required => "You must call at least one of these functions in your reply.".to_string(),
            Self::Named(n) => format!("You must call the function `{n}` in your reply."),
            _ => return,
        };
        if let Some(first) = msgs.first_mut().filter(|m| m.role == "system" && m.content.contains("<tools>")) {
            first.content.push_str("\n\n");
            first.content.push_str(&text);
        }
    }
}

pub fn format_tools_system(tools: &[ToolDef]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let entry = json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
        });
        let mut serialized = entry.to_string();
        if serialized.contains("</tools>") {
            serialized = serialized.replace("</tools>", "<\u{200B}/tools>");
        }
        s.push_str(&serialized);
        s.push('\n');
    }
    s.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and arguments within \
         <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    s
}

pub fn inject_tools_system(msgs: &mut Vec<ChatMessage>, tools: &[ToolDef]) {
    if tools.is_empty() {
        return;
    }
    let block = format_tools_system(tools);
    if let Some(first) = msgs.first_mut() {
        if first.role == "system" {
            if !first.content.is_empty() {
                first.content.push_str("\n\n");
            }
            first.content.push_str(&block);
            return;
        }
    }
    msgs.insert(
        0,
        ChatMessage {
            role: "system".into(),
            content: block,
        },
    );
}

fn value_content_to_string(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => crate::vision::clean_text(s),
        Some(Value::Array(arr)) => parts_to_string(arr),
        _ => String::new(),
    }
}

/// Text parts joined by newlines; an image part becomes the model's image marker (glued to its neighbours,
/// as the Qwen3-VL chat template does) that the engine later expands to the image's tokens.
fn parts_to_string(parts: &[Value]) -> String {
    let mut out = String::new();
    let mut prev_text = false;
    for p in parts {
        if crate::vision::is_image_part(p) {
            out.push(crate::vision::IMAGE_PLACEHOLDER);
            prev_text = false;
            continue;
        }
        let nested = p.get("content").filter(|c| c.is_array());
        // Nested parts are already cleaned (and keep their real image placeholders).
        let text = match nested {
            Some(Value::Array(inner)) => Some(parts_to_string(inner)),
            _ => p
                .get("text")
                .or_else(|| p.get("content"))
                .and_then(|t| t.as_str())
                .map(crate::vision::clean_text),
        };
        if let Some(t) = text {
            if prev_text {
                out.push('\n');
            }
            out.push_str(&t);
            prev_text = true;
        }
    }
    out
}

pub fn openai_to_chat(messages: &[Value], tools: &[ToolDef]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + 1);
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let mut content = value_content_to_string(m.get("content"));
        if role == "tool" {
            let wrapped = format!("<tool_response>\n{content}\n</tool_response>");
            out.push(ChatMessage {
                role: "user".into(),
                content: wrapped,
            });
            continue;
        }
        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let f = tc.get("function").unwrap_or(tc);
                    if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
                        let args: Value = match f.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&crate::vision::clean_text(&format!(
                            "<tool_call>\n{}\n</tool_call>",
                            json!({ "name": name, "arguments": args })
                        )));
                    }
                }
            }
        }
        out.push(ChatMessage {
            role: role.to_string(),
            content,
        });
    }
    inject_tools_system(&mut out, tools);
    out
}

pub fn anthropic_messages_to_chat(system: Option<&Value>, messages: &[Value], tools: &[ToolDef]) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        let s = match sys {
            Value::String(s) => crate::vision::clean_text(s),
            Value::Array(a) => a
                .iter()
                .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
                .map(crate::vision::clean_text)
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !s.is_empty() {
            out.push(ChatMessage {
                role: "system".into(),
                content: s,
            });
        }
    }
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
        let content = match m.get("content") {
            Some(Value::String(s)) => crate::vision::clean_text(s),
            Some(Value::Array(arr)) => {
                let mut parts = Vec::new();
                for b in arr {
                    match b.get("type").and_then(|v| v.as_str()) {
                        Some("tool_use") => {
                            if let Some(name) = b.get("name").and_then(|v| v.as_str()) {
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                parts.push(crate::vision::clean_text(&format!(
                                    "<tool_call>\n{}\n</tool_call>",
                                    json!({ "name": name, "arguments": input })
                                )));
                            }
                        }
                        Some("tool_result") => {
                            let mut body = value_content_to_string(b.get("content"));
                            if b.get("is_error").and_then(|v| v.as_bool()) == Some(true) {
                                body = format!("Error: {body}");
                            }
                            parts.push(format!("<tool_response>\n{body}\n</tool_response>"));
                        }
                        Some("image") => parts.push(crate::vision::IMAGE_PLACEHOLDER.to_string()),
                        _ => {
                            if let Some(t) = b.get("text").or_else(|| b.get("content")).and_then(|t| t.as_str()) {
                                parts.push(crate::vision::clean_text(t));
                            }
                        }
                    }
                }
                parts.join("\n")
            }
            _ => String::new(),
        };
        out.push(ChatMessage { role, content });
    }
    inject_tools_system(&mut out, tools);
    out
}

/// Parses `<tool_call>...</tool_call>` blocks from model output, returning `(remaining_text, tool_calls)`.
/// Streams answer text up to the first `<tool_call>` tag when tools are enabled: text that could
/// be the start of the tag is held back, nothing after the tag is streamed (tool calls are parsed
/// from the full text at the end). Without tools it passes everything through.
pub struct ToolCallGate {
    filter: Option<ocak_engine::stop::StopFilter>,
    streamed: String,
}

impl ToolCallGate {
    pub fn new(has_tools: bool) -> Self {
        Self {
            filter: has_tools.then(|| ocak_engine::stop::StopFilter::new(&["<tool_call>".to_string()])),
            streamed: String::new(),
        }
    }

    /// The reply was prefilled with an open `<tool_call>`: nothing is streamed as text.
    pub fn in_call() -> Self {
        let mut f = ocak_engine::stop::StopFilter::new(&["<tool_call>".to_string()]);
        let _ = f.push("<tool_call>");
        Self {
            filter: Some(f),
            streamed: String::new(),
        }
    }

    /// Text of `delta` that may be streamed now.
    pub fn push(&mut self, delta: &str) -> String {
        let out = match &mut self.filter {
            Some(f) => f.push(delta).0,
            None => return delta.to_string(),
        };
        self.streamed.push_str(&out);
        out
    }

    /// End of generation: held-back text that turned out not to be a tag.
    pub fn flush(&mut self) -> String {
        let out = self.filter.as_mut().map(|f| f.flush()).unwrap_or_default();
        self.streamed.push_str(&out);
        out
    }

    /// The part of the final clean answer text (tool calls removed, trimmed) that was not
    /// streamed yet: text after the tool calls, or a malformed call left as text.
    pub fn unstreamed<'a>(&self, clean: &'a str) -> &'a str {
        let sent = self.streamed.trim();
        if sent.is_empty() {
            return clean;
        }
        clean.strip_prefix(sent).map(str::trim_start).unwrap_or("")
    }
}

/// One call object `{"name": .., "arguments" | "input": ..}`, optionally in a code fence.
/// Arguments given as a JSON string must parse: running the tool with `{}` instead would silently
/// drop what the model asked for, so such a call is rejected (and stays text).
fn parse_call_json(inner: &str, id_prefix: &str) -> Option<ParsedToolCall> {
    let mut inner = inner;
    if let Some(stripped) = inner.strip_prefix("```json").or_else(|| inner.strip_prefix("```")) {
        inner = stripped.trim().trim_end_matches("```").trim();
    }
    let v = serde_json::from_str::<Value>(inner).ok()?;
    let name = v.get("name")?.as_str()?;
    let arguments = match v.get("arguments").or_else(|| v.get("input")) {
        Some(Value::String(s)) => serde_json::from_str(s).ok()?,
        Some(obj) => obj.clone(),
        None => json!({}),
    };
    let id = format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]);
    Some(ParsedToolCall {
        id,
        name: name.to_string(),
        arguments,
    })
}

pub fn parse_tool_calls(text: &str, id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            // Unclosed tag at the end of the reply: some models stop right after the call's JSON
            // (seen with a forced tool_choice prefill). Accept it when the rest is a complete
            // call object; otherwise leave the text untouched.
            if let Some(call) = parse_call_json(after.trim(), id_prefix) {
                calls.push(call);
            } else {
                clean.push_str(&rest[start..]);
            }
            rest = "";
            break;
        };
        if let Some(call) = parse_call_json(after[..end].trim(), id_prefix) {
            calls.push(call);
            rest = &after[end + "</tool_call>".len()..];
            continue;
        }
        clean.push_str(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]);
        rest = &after[end + "</tool_call>".len()..];
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unclosed_final_call_is_accepted_only_when_complete() {
        let (clean, calls) = parse_tool_calls("<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n", "call_");
        assert_eq!((clean.as_str(), calls.len()), ("", 1));
        let t = "<tool_call>\n{\"name\": \"f\", \"argu";
        let (clean, calls) = parse_tool_calls(t, "call_");
        assert_eq!((clean.as_str(), calls.len()), (t, 0));
    }

    #[test]
    fn named_prefill_parses_as_a_call() {
        let pre = ToolChoice::Named("get_time".into()).prefill().unwrap();
        let generated = "{\"city\": \"Tokyo\"}}\n</tool_call>";
        let (clean, calls) = parse_tool_calls(&format!("{pre}{generated}"), "call_");
        assert!(clean.is_empty());
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, json!({"city": "Tokyo"}));
        let mut g = ToolCallGate::in_call();
        assert_eq!(g.push("anything"), "");
        assert_eq!(g.flush(), "");
    }

    #[test]
    fn tool_choice_parsing_and_filtering() {
        assert_eq!(ToolChoice::parse(Some(&json!("none"))), ToolChoice::None);
        assert_eq!(ToolChoice::parse(Some(&json!("required"))), ToolChoice::Required);
        assert_eq!(ToolChoice::parse(Some(&json!({"type": "any"}))), ToolChoice::Required);
        assert_eq!(
            ToolChoice::parse(Some(&json!({"type": "function", "function": {"name": "f"}}))),
            ToolChoice::Named("f".into())
        );
        assert_eq!(
            ToolChoice::parse(Some(&json!({"type": "tool", "name": "g"}))),
            ToolChoice::Named("g".into())
        );
        assert_eq!(ToolChoice::parse(None), ToolChoice::Auto);
        let tools = extract_openai_tools(&[
            json!({"type": "function", "function": {"name": "f"}}),
            json!({"type": "function", "function": {"name": "g"}}),
        ]);
        assert_eq!(ToolChoice::Named("g".into()).filter(tools.clone()).len(), 1);
        assert!(ToolChoice::None.filter(tools).is_empty());
    }

    #[test]
    fn tool_call_gate_streams_text_before_the_tag_only() {
        let mut g = ToolCallGate::new(true);
        let mut out = String::new();
        for p in ["Let me check.", " <tool", "_call>{\"name\": \"f\"", "}</tool_call>"] {
            out.push_str(&g.push(p));
        }
        out.push_str(&g.flush());
        assert_eq!(out, "Let me check. ");
        let full = "Let me check. <tool_call>{\"name\": \"f\"}</tool_call> done";
        let (clean, calls) = parse_tool_calls(full, "call_");
        assert_eq!(calls.len(), 1);
        assert_eq!(g.unstreamed(&clean), "done");
    }

    #[test]
    fn malformed_string_arguments_stay_text() {
        let t = r#"<tool_call>{"name": "f", "arguments": "{\"a\": 1"}</tool_call>"#;
        let (clean, calls) = parse_tool_calls(t, "call_");
        assert!(calls.is_empty());
        assert_eq!(clean, t);
        let ok = r#"<tool_call>{"name": "f", "arguments": "{\"a\": 1}"}</tool_call>"#;
        let (_, calls) = parse_tool_calls(ok, "call_");
        assert_eq!(calls[0].arguments, json!({"a": 1}));
    }

    #[test]
    fn tool_call_roundtrip_and_parsing() {
        let oa = extract_openai_tools(&[json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        })]);
        assert_eq!(oa.len(), 1);
        assert_eq!(oa[0].name, "get_weather");

        let ant = extract_anthropic_tools(&[json!({
            "name": "read_file",
            "description": "Read a file",
            "input_schema": { "type": "object", "properties": { "path": { "type": "string" } } }
        })]);
        assert_eq!(ant.len(), 1);
        assert_eq!(ant[0].name, "read_file");

        let msgs = openai_to_chat(
            &[
                json!({ "role": "user", "content": "Weather in Istanbul?" }),
                json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Istanbul\"}" } }]
                }),
                json!({ "role": "tool", "tool_call_id": "call_1", "content": "22C sunny" }),
            ],
            &oa,
        );
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].content.contains("<tools>"));
        assert!(msgs[2].content.contains("<tool_call>"));
        assert!(msgs[3].content.contains("<tool_response>"));

        let raw = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Istanbul\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"README.md\\\"}\"}\n</tool_call>";
        let (clean, calls) = parse_tool_calls(raw, "call_");
        assert_eq!(clean, "Let me check.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Istanbul");
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[1].arguments["path"], "README.md");
    }
}
