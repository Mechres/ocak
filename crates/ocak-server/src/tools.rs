//! Native OpenAI & Anthropic tool-calling prompt injection and `<tool_call>` parser.
pub(crate) use crate::call_guard::plain;
use ocak_tok::{ChatMessage, TemplateFamily, ToolCallMsg};
use serde_json::{json, Value};
use uuid::Uuid;

/// How a model family writes and reads tool calls. Each family was trained on its own layout, so a call
/// prompt in another layout is followed unreliably (or not at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolDialect {
    /// `<tool_call>{"name": .., "arguments": {..}}</tool_call>` (Qwen, Hermes, most others).
    #[default]
    Hermes,
    /// `<tool_call>NAME<param_key>k</param_key><param_value>v</param_value>..</tool_call>`.
    Xing,
    /// `<|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}<|end_message|>`, with the
    /// tools declared in a `tool_declare` message (Inkling).
    Inkling,
    /// `<|tool_call>call:NAME{key:<|"|>text<|"|>,..}<tool_call|>`, tools declared and results returned in the
    /// model's own Jinja template (Gemma 4).
    Gemma4,
    /// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>` (the Qwen3.5
    /// family: RVN, Ternary Bonsai, ...).
    QwenXml,
    /// Qwen4 and Nemotron 3: the QwenXml call layout, but tools, calls and results go through the model's own Jinja
    /// template (`tool_declare` + structured messages, results as `tool` turns).
    Qwen4,
    /// ZAYA1.5: as `Qwen4`, between `<zyphra_tool_call>` tags.
    Zyphra,
    /// MiniCPM5 MoE: `<function name="NAME"><param name="KEY">VALUE</param></function>` (with optional CDATA),
    /// tools declared and results returned through the model's own Jinja template.
    MiniCpm5,
    /// Muse Glimmer: a message to the tool (`<|start|>assistant to=NAME<|message|>`) holding
    /// `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="KEY">VALUE</atem:parameter>..`, tools
    /// declared and results returned through the model's own Jinja template.
    Atem,
    /// GigaChat 4: `<｜GCML｜tool_calls>` with `<｜GCML｜invoke name="NAME">` and `<｜GCML｜parameter name="KEY"
    /// string="true">VALUE</｜GCML｜parameter>`, tools declared and results returned through the model's own Jinja template.
    Gcml,
    /// GLM-4.5 and later, Spark X2.5: `<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>..</tool_call>`, tools declared and
    /// results returned through the model's own Jinja template. Hy-MT2 30B puts `<tool_sep>` after the name and
    /// `<tool_calls>` around all calls.
    ArgKey,
    /// Liquid LFM2 / LFM2.5: `<|tool_call_start|>[NAME(key='text', n=1), ..]<|tool_call_end|>`, tools declared in the system
    /// message as `List of tools: [..]`, results as `tool` turns.
    Lfm,
    /// OpenAI Harmony (gpt-oss): `<|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>{...}<|call|>`,
    /// tools declared and results returned through the model's own Jinja template.
    Harmony,
    /// Granite 4.0: Hermes' calls, tools declared and results returned through the model's own Jinja template.
    Granite,
}

const LFM_TOOLS_OPEN: &str = "List of tools: [";
const ZYPHRA_CALL_OPEN: &str = "<zyphra_tool_call>";
const ZYPHRA_CALL_CLOSE: &str = "</zyphra_tool_call>";

impl ToolDialect {
    pub fn for_family(fam: TemplateFamily) -> Self {
        match fam {
            TemplateFamily::Xing => Self::Xing,
            TemplateFamily::Inkling => Self::Inkling,
            _ => Self::Hermes,
        }
    }

    /// Auto-detects a non-Hermes tool dialect from the model's GGUF `tokenizer.chat_template` so new
    /// architectures reusing an existing tool format work without editing `ocak-server`.
    pub fn from_template(chat_template: Option<&str>) -> Option<Self> {
        let t = chat_template?;
        if t.contains("<|tool_call>call:") {
            Some(Self::Gemma4)
        } else if t.contains("<atem:function_calls>") {
            Some(Self::Atem)
        } else if t.contains(GCML.open) {
            Some(Self::Gcml)
        } else if t.contains("<|channel|>analysis<|message|>") || (t.contains("<|channel|>commentary") && t.contains("<|call|>")) {
            Some(Self::Harmony)
        } else if t.contains("<|content_invoke_tool_json|>") {
            Some(Self::Inkling)
        } else if t.contains(LFM_CALL_OPEN) && t.contains(LFM_TOOLS_OPEN) {
            Some(Self::Lfm)
        } else if t.contains(ZYPHRA_CALL_OPEN) {
            Some(Self::Zyphra)
        } else if t.contains("<param_key>") {
            Some(Self::Xing)
        } else if t.contains("<tool_call>") && t.contains("<arg_key>") {
            // GLM-4.5 and later, and the models listed at `ArgKey`.
            Some(Self::ArgKey)
        } else if t.contains("<function name=") && t.contains("<param name=") {
            Some(Self::MiniCpm5)
        } else if (t.contains("truncate_history_thinking") && t.contains("<function=example_function_name>"))
            || (t.contains("<additional_tools>") && t.contains("<function="))
        {
            // The second one is LFM3.
            Some(Self::Qwen4)
        } else if t.contains("<|start_of_role|>") && t.contains("<tool_call>") {
            Some(Self::Granite)
        } else {
            None
        }
    }

    /// The dialect of a loaded model: template detection first, then architecture / family fallback.
    pub fn for_model(fam: TemplateFamily, arch: &str) -> Self {
        if matches!(arch, "gemma4" | "diffusion-gemma") {
            Self::Gemma4
        } else if arch == "qwen4exp" || arch.starts_with("nemotron_h") || matches!(arch, "dory2" | "aion" | "raon1") {
            // Nemotron 3 uses the same XML calls and declares tools in its own template.
            Self::Qwen4
        } else if matches!(arch, "qwen35" | "qwen35moe" | "sensenova_loop" | "nanbeige") {
            Self::QwenXml
        } else if arch == "minicpm5_moe" {
            Self::MiniCpm5
        } else if arch == "muse-glimmer" {
            Self::Atem
        } else if arch == "gigachat4" {
            Self::Gcml
        } else if arch == "zaya1" {
            Self::Zyphra
        } else if arch == "gpt-oss" {
            Self::Harmony
        } else if matches!(arch, "spark2_5" | "flint" | "hy_v3" | "bailingmoe3") {
            Self::ArgKey
        } else if arch == "lfm2moe" {
            Self::Lfm
        } else {
            Self::for_family(fam)
        }
    }

    /// The text a tool call starts with in the model's output (the streamed answer stops before it).
    pub(crate) fn open_tag(self) -> &'static str {
        match self {
            Self::Gemma4 => "<|tool_call>",
            Self::MiniCpm5 => "<function",
            Self::Atem => ATEM.open,
            Self::Gcml => GCML.open,
            Self::Lfm => LFM_CALL_OPEN,
            Self::Zyphra => ZYPHRA_CALL_OPEN,
            // Also the start of `<tool_calls>`.
            Self::ArgKey => "<tool_call",
            _ => "<tool_call>",
        }
    }

    /// The tags around one call, for the dialects whose models have each tag as one token (see `call_guard`).
    pub(crate) fn call_tags(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Gemma4 => Some(("<|tool_call>", "<tool_call|>")),
            Self::Hermes | Self::Granite | Self::QwenXml | Self::Qwen4 | Self::Xing | Self::ArgKey => Some(("<tool_call>", "</tool_call>")),
            Self::Lfm => Some((LFM_CALL_OPEN, LFM_CALL_CLOSE)),
            Self::MiniCpm5 => Some(("<function", "</function>")),
            Self::Inkling | Self::Zyphra | Self::Atem | Self::Gcml | Self::Harmony => None,
        }
    }

    /// The opening tags of `call_tags` that the vocabulary has, with the tokens of the tag and of its closing tag.
    pub(crate) fn call_tokens(tok: &ocak_tok::Tokenizer) -> Vec<(&'static str, [u32; 2])> {
        let id = |tag: &str| tok.token_id(tag).filter(|&id| tok.is_special(id));
        [Self::Gemma4, Self::Hermes, Self::Lfm, Self::MiniCpm5]
            .iter()
            .filter_map(|d| d.call_tags())
            .filter_map(|(open, close)| Some((open, [id(open)?, id(close)?])))
            .collect()
    }

    /// Dialects whose history is kept as structured messages for the model's own renderer.
    pub(crate) fn structured(self) -> bool {
        !matches!(self, Self::Hermes | Self::QwenXml)
    }
}

/// Models that reason before every answer and have no switch for it: after the empty think block that ChatML prompts
/// end with when thinking is off, LFM2 MoE reasons in the answer instead; Flint's template has no switch.
pub(crate) fn always_thinks(arch: &str) -> bool {
    matches!(arch, "lfm2moe" | "flint")
}

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    /// OpenAI / Anthropic `strict: true`: enforce JSON Schema conformance on arguments.
    pub strict: bool,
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
            let strict = f.get("strict").and_then(|v| v.as_bool()).unwrap_or(false);
            Some(ToolDef {
                name,
                description,
                parameters,
                strict,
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
            let strict = t.get("strict").and_then(|v| v.as_bool()).unwrap_or(false);
            Some(ToolDef {
                name,
                description,
                parameters,
                strict,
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
    /// Anything else is an error: read as `auto`, it would silently drop what the client asked for.
    pub fn parse(v: Option<&Value>) -> Result<Self, String> {
        let Some(v) = v else { return Ok(Self::Auto) };
        let kind = v.as_str().or_else(|| v.get("type")?.as_str());
        let name = v
            .get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| v.get("name"))
            .and_then(|n| n.as_str());
        match (kind, name) {
            (Some("auto"), _) => Ok(Self::Auto),
            (Some("none"), _) => Ok(Self::None),
            (Some("any") | Some("required"), _) => Ok(Self::Required),
            (Some("function") | Some("tool"), Some(n)) => Ok(Self::Named(n.to_string())),
            (Some("function") | Some("tool"), None) => Err("tool_choice needs the name of a tool".into()),
            _ => Err(format!("unsupported tool_choice: {v}")),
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

    /// Checks that a forced choice has declared tools to choose from, and that a named tool exists.
    pub fn validate(&self, tools: &[ToolDef]) -> Result<(), String> {
        match self {
            Self::Required if tools.is_empty() => Err("tool_choice requires at least one tool".into()),
            Self::Named(name) if !tools.iter().any(|t| &t.name == name) => Err(format!("tool_choice refers to unknown tool `{name}`")),
            _ => Ok(()),
        }
    }

    /// Assistant-turn prefill that forces the call when the reply starts with the answer (not
    /// inside an open reasoning block): a named tool gets `<tool_call>` plus its name, so the model
    /// can only write the arguments; "required" gets the bare tag and the model picks the tool.
    /// The prefill is prepended to the generated text before parsing. It ends where the model's own tokenization of a
    /// call has a token boundary: `<function=` would end on `=` where the natural text has `=get` as one token, and the
    /// model then drifts (it wrote `weather` for `get_weather`).
    /// The forced-call prefill is written in the Hermes layout, so other dialects do not use it.
    pub fn prefill_for(&self, dialect: ToolDialect) -> Option<String> {
        match dialect {
            ToolDialect::Hermes | ToolDialect::Granite => self.prefill(),
            ToolDialect::QwenXml | ToolDialect::Qwen4 => match self {
                Self::Required => Some("<tool_call>\n".to_string()),
                Self::Named(n) => Some(format!("<tool_call>\n<function={}>\n", fenced_name(n))),
                _ => None,
            },
            ToolDialect::Zyphra => match self {
                Self::Required => Some(format!("{ZYPHRA_CALL_OPEN}\n")),
                Self::Named(n) => Some(format!("{ZYPHRA_CALL_OPEN}\n<function={}>\n", fenced_name(n))),
                _ => None,
            },
            ToolDialect::MiniCpm5 => match self {
                Self::Required => Some("<function name=\"".to_string()),
                Self::Named(n) => Some(format!("<function name=\"{}\">", fenced_name(n))),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn prefill(&self) -> Option<String> {
        match self {
            // Opening the JSON holds the model to a call (after the bare tag Qwen3 still wrote prose); ` "` is a token
            // boundary in the model's own `{"name": "get_weather", ...}`.
            Self::Required => Some("<tool_call>\n{\"name\": \"".to_string()),
            // No trailing space: the model's next token is ` {` with the space attached.
            Self::Named(n) => Some(format!(
                "<tool_call>\n{{\"name\": {}, \"arguments\":",
                fenced_name(&serde_json::to_string(n).ok()?)
            )),
            _ => None,
        }
    }

    /// Holds the reply to a call of one of `tools` where `prefill_for` cannot: the format has no pre-fill, or the prompt
    /// ends inside a reasoning block.
    pub fn forced_call(&self, dialect: ToolDialect, tools: &[ToolDef]) -> Option<std::sync::Arc<ocak_tok::ForcedCall>> {
        if !matches!(self, Self::Required | Self::Named(_)) {
            return None;
        }
        let openings = |t: &ToolDef| {
            let n = fenced_name(&t.name);
            match dialect {
                ToolDialect::Hermes | ToolDialect::Granite => {
                    let n = fenced_name(&json!(t.name).to_string());
                    vec![format!("<tool_call>\n{{\"name\": {n}, \"arguments\":")]
                }
                ToolDialect::QwenXml | ToolDialect::Qwen4 => vec![format!("<tool_call>\n<function={n}>\n")],
                ToolDialect::Zyphra => vec![format!("{ZYPHRA_CALL_OPEN}\n<function={n}>\n")],
                ToolDialect::MiniCpm5 => vec![format!("<function name=\"{n}\">")],
                // The tag after the name ends it: one name can be the start of another.
                ToolDialect::Xing => vec![format!("<tool_call>{n}<param_key>"), format!("<tool_call>{n}</tool_call>")],
                ToolDialect::ArgKey => vec![format!("<tool_call>{n}<arg_key>"), format!("<tool_call>{n}</tool_call>")],
                ToolDialect::Gemma4 => vec![format!("<|tool_call>call:{n}{{")],
                ToolDialect::Lfm => vec![format!("{LFM_CALL_OPEN}[{n}(")],
                ToolDialect::Inkling => vec![format!("<|message_model|>{n}<|content_invoke_tool_json|>")],
                ToolDialect::Harmony => vec![format!(" to=functions.{n}<|channel|>commentary")],
                ToolDialect::Atem => vec![format!(" to={n}<|message|>{}\n{} name=\"{n}\">", ATEM.open, ATEM.invoke)],
                ToolDialect::Gcml => vec![format!("{}\n{} name=\"{n}\">", GCML.open, GCML.invoke)],
            }
        };
        let reasoning = match dialect {
            ToolDialect::Inkling => Some(["<|message_model|><|content_thinking|>", "<|end_message|>", ""]),
            ToolDialect::Harmony => Some(["<|channel|>analysis<|message|>", "<|end|>", "<|start|>assistant"]),
            ToolDialect::Atem => Some([" to=self<|message|>", "<|eom|>", "<|start|>assistant"]),
            _ => None,
        };
        let calls = tools.iter().flat_map(openings).collect();
        Some(std::sync::Arc::new(ocak_tok::ForcedCall { calls, reasoning }))
    }

    /// Appends the "must call" instruction to the tools system message. The reply is held to a call
    /// anyway (`prefill_for`, `forced_call`), but a model that expects it reasons about the call. When the model's own template
    /// declares the tools, it goes to the client's system prompt right after them, or to a new one.
    pub fn instruct(&self, msgs: &mut Vec<ChatMessage>, tools: &[ToolDef]) {
        let text = match self {
            // The names matter: without them Gemma 4 answered most requests with plain text.
            Self::Required => format!(
                "You must reply with a call to at least one of these functions: {}. Do not answer in plain text, even if no function seems needed.",
                tools.iter().map(|t| format!("`{}`", t.name)).collect::<Vec<_>>().join(", ")
            ),
            Self::Named(n) => format!(
                "You must reply with a call to the function `{n}`. Do not answer in plain text, even if the function does not seem needed."
            ),
            _ => return,
        };
        if msgs.first().is_some_and(|m| m.role == "tool_declare") {
            match msgs.get_mut(1).filter(|m| matches!(m.role.as_str(), "system" | "developer")) {
                Some(system) if !system.content.is_empty() => system.content.push_str(&format!("\n\n{text}")),
                Some(system) => system.content = text,
                None => msgs.insert(1, ChatMessage::new("system", text)),
            }
            return;
        }
        let declares = |c: &str| c.contains("<tools>") || c.contains(LFM_TOOLS_OPEN);
        if let Some(first) = msgs.first_mut().filter(|m| m.role == "system" && declares(&m.content)) {
            first.content.push_str("\n\n");
            first.content.push_str(&text);
        }
    }
}

/// A client-chosen tool name as it goes into the reply prefill, which is appended to the prompt outside any message:
/// fenced so special-token text in the name stays text.
fn fenced_name(name: &str) -> String {
    use ocak_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    let clean: String = name.chars().filter(|&c| c != LITERAL_OPEN && c != LITERAL_CLOSE).collect();
    format!("{LITERAL_OPEN}{clean}{LITERAL_CLOSE}")
}

/// A prefill as the reply text it stands for (the fence characters around a tool name removed), for parsing.
pub fn prefill_text(prefill: &str) -> String {
    use ocak_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    prefill.chars().filter(|&c| c != LITERAL_OPEN && c != LITERAL_CLOSE).collect()
}

/// Bounds on client stop sequences: each one is matched against the pending text at every token, under the engine
/// lock, so a request with thousands of them (or very long ones) would slow every request batched with it. OpenAI
/// allows 4; 16 of up to 256 bytes leaves room for agents.
pub fn check_stop_sequences(stop: &[String]) -> Result<(), String> {
    if stop.len() > 16 {
        return Err(format!("at most 16 stop sequences (got {})", stop.len()));
    }
    if let Some(s) = stop.iter().find(|s| s.len() > 256) {
        return Err(format!("stop sequences are limited to 256 bytes (one has {})", s.len()));
    }
    Ok(())
}

/// Whether a reasoning limit applies. gpt-oss chooses between an answer and a call after its reasoning; cut short, it
/// often answered although a call was needed, so with tools it reasons without a limit.
pub fn reasoning_limit_applies(dialect: ToolDialect, has_tools: bool) -> bool {
    !(has_tools && dialect == ToolDialect::Harmony)
}

/// Stop sequence for a reply prefilled with a forced call: the reply is the call, so generation ends at its closing
/// tag. Without it a thinking model (Qwen3) went on with `</think>` and an answer, which made the call look like
/// reasoning. `None` when the user's own stop sequences already hold the tag (their stop then reports as usual).
pub fn forced_call_stop(dialect: ToolDialect, call_prefix: &str, user_stops: &[String]) -> Option<&'static str> {
    let tag = match dialect {
        ToolDialect::Hermes | ToolDialect::Granite | ToolDialect::QwenXml | ToolDialect::Qwen4 => "</tool_call>",
        ToolDialect::MiniCpm5 => "</function>",
        ToolDialect::Zyphra => ZYPHRA_CALL_CLOSE,
        _ => return None,
    };
    (!call_prefix.is_empty() && !user_stops.iter().any(|s| s == tag)).then_some(tag)
}

/// Undoes `forced_call_stop` on a finished generation: the closing tag goes back into the text and the stop is not
/// reported as one of the client's stop sequences.
pub fn finish_forced_call(gr: &mut ocak_engine::GenResult, internal_stop: Option<&str>) {
    if let (Some(tag), Some(s)) = (internal_stop, gr.stop_sequence.as_deref()) {
        if s == tag {
            gr.text.push_str(tag);
            gr.stop_sequence = None;
        }
    }
}

pub fn format_tools_system(tools: &[ToolDef], dialect: ToolDialect) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    if dialect == ToolDialect::QwenXml {
        s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
    }
    for t in tools {
        let entry = json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
        });
        let mut serialized = crate::vision::clean_text(&entry.to_string());
        if serialized.contains("</tools>") {
            serialized = serialized.replace("</tools>", "<\u{200B}/tools>");
        }
        s.push_str(&serialized);
        s.push('\n');
    }
    let tail_start = s.len();
    match dialect {
        ToolDialect::QwenXml => s.push_str(
            "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
             <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
             <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
             </parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified \
             format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required \
             parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE \
             the function call, but NOT after\n- If there is no function call available, answer the question like normal with \
             your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
        ),
        ToolDialect::Hermes
        | ToolDialect::Inkling
        | ToolDialect::Gemma4
        | ToolDialect::Qwen4
        | ToolDialect::Zyphra
        | ToolDialect::MiniCpm5
        | ToolDialect::Atem
        | ToolDialect::Gcml
        | ToolDialect::ArgKey
        | ToolDialect::Lfm
        | ToolDialect::Harmony
        | ToolDialect::Granite => s.push_str(
            "</tools>\n\nFor each function call, return a json object with function name and arguments within \
             <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        ),
        ToolDialect::Xing => s.push_str(
            "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n\
             <tool_call>{function-name}<param_key>{param-key-1}</param_key><param_value>{param-value-1}</param_value>\
             <param_key>{param-key-2}</param_key><param_value>{param-value-2}</param_value>...</tool_call>",
        ),
    }
    // The format instructions name the call tags: written as placeholders, they reach the model as the added tokens it
    // generates (Hermes / Qwen XML), not as text pieces inside the fenced system message.
    if matches!(dialect, ToolDialect::Hermes | ToolDialect::QwenXml) {
        let tail = s.split_off(tail_start);
        s.push_str(
            &tail
                .replace("</tool_call>", &crate::vision::TOOL_CALL_CLOSE.to_string())
                .replace("<tool_call>", &crate::vision::TOOL_CALL_OPEN.to_string()),
        );
    }
    s
}

pub fn inject_tools_system(msgs: &mut Vec<ChatMessage>, tools: &[ToolDef], dialect: ToolDialect) {
    if tools.is_empty() {
        return;
    }
    if dialect == ToolDialect::Inkling {
        // Inkling declares its tools in a message of their own (compact JSON, sorted keys).
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "description": t.description,
                    "name": t.name,
                    "parameters": t.parameters,
                    "type": "function",
                })
            })
            .collect();
        let payload = ocak_tok::template::sorted_json(&Value::Array(specs)).to_string();
        msgs.insert(0, ChatMessage::new("tool_declare", payload));
        return;
    }
    if matches!(
        dialect,
        ToolDialect::Gemma4
            | ToolDialect::Qwen4
            | ToolDialect::Zyphra
            | ToolDialect::MiniCpm5
            | ToolDialect::Atem
            | ToolDialect::Gcml
            | ToolDialect::ArgKey
            | ToolDialect::Harmony
            | ToolDialect::Granite
    ) {
        // The model's own template declares the tools: hand it the OpenAI-shaped definitions.
        let defs: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": { "name": t.name, "description": t.description, "parameters": t.parameters }
                })
            })
            .collect();
        msgs.insert(0, ChatMessage::new("tool_declare", Value::Array(defs).to_string()));
        return;
    }
    let block = match dialect {
        ToolDialect::Lfm => lfm_tools_line(tools),
        _ => format_tools_system(tools, dialect),
    };
    if let Some(first) = msgs.first_mut() {
        if first.role == "system" {
            if !first.content.is_empty() {
                first.content.push_str(if dialect == ToolDialect::Lfm { "\n" } else { "\n\n" });
            }
            first.content.push_str(&block);
            return;
        }
    }
    msgs.insert(0, ChatMessage::new("system", block));
}

/// A tool call as the model's own template writes it in an assistant message (text dialects).
/// An earlier call in the history, as the model wrote it. The client's name and arguments are cleaned of placeholder
/// characters; the outer tags are placeholders that become real tags outside the literal fence (`splice_tool_tags`).
fn render_call_text(dialect: ToolDialect, name: &str, args: &Value) -> String {
    use crate::vision::{clean_text, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
    let name = clean_text(name);
    if dialect == ToolDialect::QwenXml {
        let mut out = format!("{TOOL_CALL_OPEN}\n<function={name}>\n");
        if let Some(obj) = args.as_object() {
            for (k, v) in obj {
                let val = match v {
                    Value::String(s) => clean_text(s),
                    other => clean_text(&other.to_string()),
                };
                out.push_str(&format!("<parameter={}>\n{val}\n</parameter>\n", clean_text(k)));
            }
        }
        out.push_str(&format!("</function>\n{TOOL_CALL_CLOSE}"));
        out
    } else {
        let body = clean_text(&json!({ "name": name, "arguments": args }).to_string());
        format!("{TOOL_CALL_OPEN}\n{body}\n{TOOL_CALL_CLOSE}")
    }
}

fn value_content_to_string(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => crate::vision::clean_text(s),
        Some(Value::Array(arr)) => parts_to_string(arr),
        _ => String::new(),
    }
}

/// Text parts joined by newlines; an image, audio or video part becomes its marker (glued to its neighbours,
/// as the Qwen3-VL chat template does) that the engine later expands to the image's tokens.
fn parts_to_string(parts: &[Value]) -> String {
    let mut out = String::new();
    let mut prev_text = false;
    for p in parts {
        if let Some(c) = crate::vision::placeholder(p) {
            out.push(c);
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

pub fn openai_to_chat(messages: &[Value], tools: &[ToolDef], dialect: ToolDialect) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + 1);
    // tool_call id -> function name, to label tool results for dialects that name them.
    let mut call_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    // Reasoning the client sent back with earlier assistant turns, by index in `out` (Qwen3.5 history layout).
    let mut reasoning: Vec<(usize, String)> = Vec::new();
    let mut prev_tool_result = false;
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let mut content = value_content_to_string(m.get("content"));
        let was_tool_result = std::mem::replace(&mut prev_tool_result, role == "tool");
        if role == "assistant" && dialect == ToolDialect::QwenXml {
            if let Some(r) = m.get("reasoning_content").or_else(|| m.get("reasoning")).and_then(|v| v.as_str()) {
                reasoning.push((out.len(), r.to_string()));
            }
        }
        if role == "tool" {
            if dialect.structured() {
                let name = m.get("name").and_then(|v| v.as_str()).map(str::to_string).or_else(|| {
                    m.get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .and_then(|id| call_names.get(id).cloned())
                });
                out.push(ChatMessage {
                    role: "tool".into(),
                    content,
                    tool_name: name,
                    ..Default::default()
                });
            } else {
                let wrapped = format!(
                    "{}\n{content}\n{}",
                    crate::vision::TOOL_RESPONSE_OPEN,
                    crate::vision::TOOL_RESPONSE_CLOSE
                );
                // Consecutive tool results share one user turn (as the Qwen3.5 template renders them).
                match out.last_mut() {
                    Some(last) if was_tool_result && dialect == ToolDialect::QwenXml && last.role == "user" => {
                        last.content.push('\n');
                        last.content.push_str(&wrapped);
                    }
                    _ => out.push(ChatMessage::new("user", wrapped)),
                }
            }
            continue;
        }
        let mut structured_calls = Vec::new();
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
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            call_names.insert(id.to_string(), name.to_string());
                        }
                        if dialect.structured() {
                            structured_calls.push(ToolCallMsg {
                                name: name.to_string(),
                                arguments: args,
                            });
                            continue;
                        }
                        if !content.is_empty() {
                            // Qwen3.5: a blank line between the text and the first call, one newline between calls.
                            let first_call = !content.contains(crate::vision::TOOL_CALL_OPEN);
                            content.push_str(if dialect == ToolDialect::QwenXml && first_call {
                                "\n\n"
                            } else {
                                "\n"
                            });
                        }
                        content.push_str(&render_call_text(dialect, name, &args));
                    }
                }
            }
        }
        out.push(ChatMessage {
            role: role.to_string(),
            content,
            tool_calls: structured_calls,
            ..Default::default()
        });
    }
    if dialect == ToolDialect::QwenXml {
        qwen35_history_layout(&mut out, &reasoning);
    }
    if dialect == ToolDialect::Lfm {
        lfm_history_layout(&mut out);
    }
    inject_tools_system(&mut out, tools, dialect);
    out
}

/// `system` without the line that Claude Code puts before its instructions, `x-anthropic-billing-header: cc_version=..;
/// cc_entrypoint=..;`. Anthropic's API removes it too. It changes with the conversation (before v2.1.181 with every
/// request), so no prompt would begin like an earlier one. Text that is more than these fields stays.
fn without_billing_header(system: &str) -> &str {
    let (line, rest) = system.split_once('\n').unwrap_or((system, ""));
    let fields = line.trim_end().strip_prefix("x-anthropic-billing-header: ");
    let is_header = fields
        .and_then(|f| f.strip_suffix(';'))
        .is_some_and(|f| f.starts_with("cc_version=") && f.split("; ").all(|p| p.contains('=') && !p.contains(char::is_whitespace)));
    if is_header {
        rest
    } else {
        system
    }
}

pub fn anthropic_messages_to_chat(system: Option<&Value>, messages: &[Value], tools: &[ToolDef], dialect: ToolDialect) -> Vec<ChatMessage> {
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
        let s = without_billing_header(&s);
        if !s.is_empty() {
            out.push(ChatMessage::new("system", s));
        }
    }
    // tool_use id -> tool name, to label tool results for dialects that name them.
    let mut call_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut reasoning: Vec<(usize, String)> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
        let mut structured_calls = Vec::new();
        let mut tool_results: Vec<ChatMessage> = Vec::new();
        let mut thinking = String::new();
        let content = match m.get("content") {
            Some(Value::String(s)) => crate::vision::clean_text(s),
            Some(Value::Array(arr)) => {
                let mut parts = Vec::new();
                for b in arr {
                    match b.get("type").and_then(|v| v.as_str()) {
                        Some("tool_use") => {
                            if let Some(name) = b.get("name").and_then(|v| v.as_str()) {
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                if let Some(id) = b.get("id").and_then(|v| v.as_str()) {
                                    call_names.insert(id.to_string(), name.to_string());
                                }
                                if dialect.structured() {
                                    structured_calls.push(ToolCallMsg {
                                        name: name.to_string(),
                                        arguments: input,
                                    });
                                } else {
                                    parts.push(render_call_text(dialect, name, &input));
                                }
                            }
                        }
                        Some("tool_result") => {
                            let mut body = value_content_to_string(b.get("content"));
                            if b.get("is_error").and_then(|v| v.as_bool()) == Some(true) {
                                body = format!("Error: {body}");
                            }
                            if dialect.structured() {
                                let name = b
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .and_then(|id| call_names.get(id).cloned());
                                tool_results.push(ChatMessage {
                                    role: "tool".into(),
                                    content: body,
                                    tool_name: name,
                                    ..Default::default()
                                });
                            } else {
                                parts.push(format!(
                                    "{}\n{body}\n{}",
                                    crate::vision::TOOL_RESPONSE_OPEN,
                                    crate::vision::TOOL_RESPONSE_CLOSE
                                ));
                            }
                        }
                        Some("image") => parts.push(crate::vision::IMAGE_PLACEHOLDER.to_string()),
                        Some("thinking") => {
                            if let Some(t) = b.get("thinking").and_then(|t| t.as_str()) {
                                thinking.push_str(t);
                            }
                        }
                        Some("redacted_thinking") => {}
                        _ => {
                            if let Some(t) = b.get("text").or_else(|| b.get("content")).and_then(|t| t.as_str()) {
                                parts.push(crate::vision::clean_text(t));
                            }
                        }
                    }
                }
                // Qwen3.5: a blank line between the text and the first call.
                let mut joined = String::new();
                for p in &parts {
                    if !joined.is_empty() {
                        let call = p.starts_with(crate::vision::TOOL_CALL_OPEN);
                        let first_call = call && !joined.contains(crate::vision::TOOL_CALL_OPEN);
                        joined.push_str(if dialect == ToolDialect::QwenXml && first_call {
                            "\n\n"
                        } else {
                            "\n"
                        });
                    }
                    joined.push_str(p);
                }
                joined
            }
            _ => String::new(),
        };
        // Tool results lead the message that carried them; any text that came with them follows.
        let had_results = !tool_results.is_empty();
        out.extend(tool_results);
        if role == "assistant" && dialect == ToolDialect::QwenXml && !thinking.is_empty() {
            reasoning.push((out.len(), crate::vision::clean_text(&thinking)));
        }
        if !had_results || !content.is_empty() || !structured_calls.is_empty() {
            out.push(ChatMessage {
                role,
                content,
                tool_calls: structured_calls,
                ..Default::default()
            });
        }
    }
    if dialect == ToolDialect::QwenXml {
        qwen35_history_layout(&mut out, &reasoning);
    }
    if dialect == ToolDialect::Lfm {
        lfm_history_layout(&mut out);
    }
    inject_tools_system(&mut out, tools, dialect);
    out
}

/// The Qwen3.5 template's history layout: assistant turns after the last real user query (one that is not only tool
/// results) keep a reasoning block, `<think>\n{reasoning}\n</think>\n\n{content}`, empty when the client sent none;
/// earlier turns are content only. In an agent loop every tool step after the question is rendered as the model
/// wrote it, instead of with its reasoning block dropped.
fn qwen35_history_layout(out: &mut [ChatMessage], reasoning: &[(usize, String)]) {
    use crate::vision::{THINK_CLOSE, THINK_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN};
    let only_results = |c: &str| {
        let t = c.trim();
        t.starts_with(TOOL_RESPONSE_OPEN) && t.ends_with(TOOL_RESPONSE_CLOSE)
    };
    let Some(last_query) = out.iter().rposition(|m| m.role == "user" && !only_results(&m.content)) else {
        return;
    };
    for (i, m) in out.iter_mut().enumerate().skip(last_query + 1) {
        if m.role != "assistant" {
            continue;
        }
        let r = reasoning.iter().find(|(k, _)| *k == i).map_or("", |(_, r)| r.trim());
        let r = crate::vision::clean_text(r);
        m.content = format!("{THINK_OPEN}\n{r}\n{THINK_CLOSE}\n\n{}", m.content.trim());
    }
}

/// Languages of code fences that models put around tool calls.
const FENCE_LANGS: [&str; 4] = ["", "xml", "json", "tool_call"];

/// Removes the code fences that have nothing left in them once the calls are gone. A fence that the reply ends in
/// counts too.
fn drop_empty_fences(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    let mut open = false;
    let mut i = 0;
    while i < lines.len() {
        let fence = lines[i].trim().strip_prefix("```");
        if !open && fence.is_some_and(|l| FENCE_LANGS.contains(&l)) {
            let next = (i + 1..lines.len()).find(|&j| !lines[j].trim().is_empty());
            match next {
                Some(j) if lines[j].trim() == "```" => {
                    i = j + 1;
                    continue;
                }
                None => break,
                _ => {}
            }
        }
        open ^= fence.is_some();
        out.push(lines[i]);
        i += 1;
    }
    out.join("\n").trim().to_string()
}

/// Streams answer text up to the first `<tool_call>` tag when tools are enabled: text that could
/// be the start of the tag is held back, nothing after the tag is streamed (tool calls are parsed
/// from the full text at the end). Without tools it passes everything through.
pub struct ToolCallGate {
    guard: crate::call_guard::CallGuard,
    filter: Option<ocak_engine::stop::StopFilter>,
    streamed: String,
}

impl ToolCallGate {
    /// `marked`: the request has a `call_tokens`.
    pub fn new(has_tools: bool, dialect: ToolDialect, marked: bool) -> Self {
        Self {
            guard: crate::call_guard::CallGuard::new(marked, dialect),
            filter: has_tools.then(|| {
                // The Qwen XML parser also accepts a bare `<function=` block (models drop the wrapper), so streaming
                // must stop there too or the call goes out as text before the parsed call.
                let mut tags = vec![dialect.open_tag().to_string()];
                if matches!(dialect, ToolDialect::QwenXml | ToolDialect::Qwen4 | ToolDialect::Zyphra) {
                    tags.push("<function=".to_string());
                }
                if dialect == ToolDialect::MiniCpm5 {
                    tags.push("{\"name\":".to_string());
                }
                // A code fence around a call goes with it (Phi-4-mini).
                for lang in FENCE_LANGS {
                    tags.push(format!("```{lang}\n{}", dialect.open_tag()));
                }
                ocak_engine::stop::StopFilter::new(&tags)
            }),
            streamed: String::new(),
        }
    }

    /// The reply was prefilled with an open `<tool_call>`: nothing is streamed as text.
    pub fn in_call() -> Self {
        let mut f = ocak_engine::stop::StopFilter::new(&["<tool_call>".to_string()]);
        let _ = f.push("<tool_call>");
        Self {
            guard: crate::call_guard::CallGuard::new(false, ToolDialect::Hermes),
            filter: Some(f),
            streamed: String::new(),
        }
    }

    /// Text of `delta` that may be streamed now.
    pub fn push(&mut self, delta: &str) -> String {
        let out = match &mut self.filter {
            Some(f) => plain(&f.push(&self.guard.push(delta)).0),
            None => return delta.to_string(),
        };
        self.streamed.push_str(&out);
        out
    }

    /// End of generation: held-back text that turned out not to be a tag.
    pub fn flush(&mut self) -> String {
        let held = self.guard.flush();
        let out = self.filter.as_mut().map(|f| f.push(&held).0 + &f.flush()).unwrap_or_default();
        let out = plain(&out);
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
    let v = serde_json::from_str::<Value>(inner)
        .ok()
        .or_else(|| serde_json::from_str::<Value>(&repair_json(inner)?).ok())?;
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

/// Completes JSON a model left slightly broken: brackets it never closed, a closer of the wrong kind,
/// a comma it forgot between two values, extra closers at the end. Returns `None` when the text ends
/// inside a string. The result still has to parse; anything beyond these slips stays text.
pub fn repair_json(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len() + 4);
    let mut stack: Vec<char> = Vec::new();
    let (mut in_str, mut esc) = (false, false);
    // 'v': just finished a value (needs a comma, closer or end); anything else: not.
    let mut after = ' ';
    let mut str_is_key = false;
    // Inside a number / true / false / null (one value, however many characters).
    let mut in_atom = false;
    for c in s.chars() {
        if in_str {
            out.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
                after = if str_is_key { 'k' } else { 'v' };
            }
            continue;
        }
        let atom_char = !c.is_whitespace() && !matches!(c, '"' | '{' | '[' | '}' | ']' | ':' | ',');
        let was_atom = in_atom;
        in_atom = atom_char;
        match c {
            c if c.is_whitespace() => out.push(c),
            '"' => {
                if after == 'v' && !stack.is_empty() {
                    out.push(',');
                }
                // A string is a key right after '{' or ',' inside an object.
                str_is_key = stack.last() == Some(&'}') && matches!(after, '{' | ',' | ' ');
                in_str = true;
                out.push(c);
            }
            '{' | '[' => {
                if after == 'v' && !stack.is_empty() {
                    out.push(',');
                }
                stack.push(if c == '{' { '}' } else { ']' });
                out.push(c);
                after = c;
            }
            '}' | ']' => {
                // Close any inner container the model forgot to close first.
                while let Some(&top) = stack.last() {
                    if top == c {
                        break;
                    }
                    out.push(top);
                    stack.pop();
                }
                if stack.pop().is_none() {
                    break; // extra closer: ignore the rest
                }
                out.push(c);
                after = 'v';
            }
            ':' => {
                out.push(c);
                after = ':';
            }
            ',' => {
                out.push(c);
                after = ',';
            }
            _ => {
                // number / true / false / null
                if !was_atom && after == 'v' && !stack.is_empty() {
                    out.push(',');
                }
                out.push(c);
                after = 'v';
            }
        }
    }
    if in_str {
        return None;
    }
    while let Some(c) = stack.pop() {
        out.push(c);
    }
    Some(out)
}

/// The JSON-schema `type` names of parameter `key` of tool `name`, when the tool is known.
fn param_types(tools: &[ToolDef], name: &str, key: &str) -> Option<Vec<String>> {
    let t = tools.iter().find(|t| t.name == name)?;
    let ty = t.parameters.get("properties")?.get(key)?.get("type")?;
    Some(match ty {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    })
}

/// One `<param_value>` text as the argument value: a string stays a string when the schema says so,
/// anything else is JSON when it parses (the model writes non-strings as JSON, strings raw).
fn coerce_param(raw: &str, types: Option<&[String]>) -> Value {
    if types.is_some_and(|t| t.len() == 1 && t[0] == "string") {
        return Value::String(raw.to_string());
    }
    match serde_json::from_str::<Value>(raw.trim()) {
        Ok(v) => v,
        Err(_) => Value::String(raw.to_string()),
    }
}

/// `NAME<param_key>k</param_key><param_value>v</param_value>...` (the body of a Xing `<tool_call>`), or the same layout
/// with other tag names (`arg` for Spark X2.5's `<arg_key>` / `<arg_value>`).
fn parse_keyed_call(body: &str, tag: &str, tools: &[ToolDef], id_prefix: &str) -> Option<ParsedToolCall> {
    let [k_open, k_close] = [format!("<{tag}_key>"), format!("</{tag}_key>")];
    let [v_open, v_close] = [format!("<{tag}_value>"), format!("</{tag}_value>")];
    let body = body.trim();
    if body.starts_with('{') {
        // A model that answers in the JSON layout anyway.
        return parse_call_json(body, id_prefix);
    }
    let id = format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]);
    let first = body.find(&k_open).unwrap_or(body.len());
    if let Some(at) = body[..first].find('{') {
        // `NAME{"key": value}`, which Xing writes now and then.
        let name = body[..at].trim();
        let args = serde_json::from_str::<serde_json::Map<String, Value>>(&body[at..]).ok()?;
        let ok = !name.is_empty() && !name.contains(char::is_whitespace) && !name.contains('<');
        return ok.then(|| ParsedToolCall {
            id,
            name: name.to_string(),
            arguments: Value::Object(args),
        });
    }
    let name = body[..first].trim().trim_end_matches("<tool_sep>").trim_end();
    if name.is_empty() || name.contains(char::is_whitespace) || name.contains('<') {
        return None;
    }
    let mut rest = &body[first..];
    let mut args = serde_json::Map::new();
    while let Some(k0) = rest.find(&k_open) {
        let after_k = &rest[k0 + k_open.len()..];
        let k1 = after_k.find(&k_close)?;
        let key = after_k[..k1].trim().to_string();
        let after_key = &after_k[k1 + k_close.len()..];
        let v0 = after_key.find(&v_open)?;
        if !after_key[..v0].trim().is_empty() {
            return None;
        }
        let after_v = &after_key[v0 + v_open.len()..];
        let v1 = after_v.find(&v_close)?;
        let types = param_types(tools, name, &key);
        args.insert(key, coerce_param(&after_v[..v1], types.as_deref()));
        rest = &after_v[v1 + v_close.len()..];
    }
    if !rest.trim().is_empty() {
        return None;
    }
    Some(ParsedToolCall {
        id,
        name: name.to_string(),
        arguments: Value::Object(args),
    })
}

const LFM_CALL_OPEN: &str = "<|tool_call_start|>";
const LFM_CALL_CLOSE: &str = "<|tool_call_end|>";

/// LFM2's tool declaration, as its chat template writes it into the system message.
fn lfm_tools_line(tools: &[ToolDef]) -> String {
    let defs: Vec<String> = tools
        .iter()
        .map(|t| {
            let def = json!({
                "type": "function",
                "function": { "name": t.name, "description": t.description, "parameters": t.parameters }
            });
            crate::vision::clean_text(&ocak_tok::template::python_json(&def))
        })
        .collect();
    format!("{LFM_TOOLS_OPEN}{}]", defs.join(", "))
}

/// Writes the calls of earlier assistant turns into their text, as LFM2's chat template does. The tags are placeholders
/// that become real tags outside the literal fence (`splice_tool_tags`).
fn lfm_history_layout(msgs: &mut [ChatMessage]) {
    use crate::vision::{clean_text, LFM_CALL_CLOSE, LFM_CALL_OPEN};
    let value = |v: &Value| match v {
        Value::String(s) => format!("'{s}'"),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => ocak_tok::template::python_json(other),
    };
    for m in msgs.iter_mut().filter(|m| !m.tool_calls.is_empty()) {
        let calls: Vec<String> = std::mem::take(&mut m.tool_calls)
            .iter()
            .map(|c| {
                let args: Vec<String> = c
                    .arguments
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(k, v)| format!("{k}={}", value(v)))
                    .collect();
                clean_text(&format!("{}({})", c.name, args.join(", ")))
            })
            .collect();
        m.content
            .push_str(&format!("{LFM_CALL_OPEN}[{}]{LFM_CALL_CLOSE}", calls.join(", ")));
    }
}

/// The tool calls of an LFM2 reply: Python-style call lists between the call tags. A block that does not parse stays
/// in the text.
fn parse_lfm_text(text: &str, id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    let (mut clean, mut calls, mut rest) = (String::new(), Vec::new(), text);
    while let Some(i) = rest.find(LFM_CALL_OPEN) {
        let body = &rest[i + LFM_CALL_OPEN.len()..];
        // Without the closing tag the reply ended right after the call.
        let (body, after) = body.split_once(LFM_CALL_CLOSE).unwrap_or((body, ""));
        match (PyArgs { s: body, i: 0 }).calls() {
            Some(found) => {
                clean.push_str(&rest[..i]);
                calls.extend(found.into_iter().map(|(name, args)| ParsedToolCall {
                    id: format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]),
                    name,
                    arguments: Value::Object(args),
                }));
            }
            None => clean.push_str(&rest[..rest.len() - after.len()]),
        }
        rest = after;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// Reader for Python call syntax with literal keyword arguments: `[f(a='x', n=1, l=[True, None]), g()]`.
struct PyArgs<'a> {
    s: &'a str,
    i: usize,
}

impl PyArgs<'_> {
    fn ws(&mut self) {
        self.i += self.s[self.i..].len() - self.s[self.i..].trim_start().len();
    }

    /// Skips white space, then `c` if it is next.
    fn eat(&mut self, c: char) -> bool {
        self.ws();
        let hit = self.s[self.i..].starts_with(c);
        if hit {
            self.i += c.len_utf8();
        }
        hit
    }

    fn name(&mut self) -> Option<String> {
        self.ws();
        let rest = &self.s[self.i..];
        let n = rest
            .find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.')))
            .unwrap_or(rest.len());
        self.i += n;
        (n > 0).then(|| rest[..n].to_string())
    }

    /// The whole text as one call or a list of calls.
    fn calls(mut self) -> Option<Vec<(String, serde_json::Map<String, Value>)>> {
        let list = self.eat('[');
        let mut out = Vec::new();
        loop {
            let name = self.name()?;
            if !self.eat('(') {
                return None;
            }
            let mut args = serde_json::Map::new();
            while !self.eat(')') {
                let key = self.name()?;
                if !self.eat('=') {
                    return None;
                }
                args.insert(key, self.value(0)?);
                if !self.eat(',') {
                    if !self.eat(')') {
                        return None;
                    }
                    break;
                }
            }
            out.push((name, args));
            if !self.eat(',') {
                break;
            }
        }
        if list && !self.eat(']') {
            return None;
        }
        self.ws();
        (self.i == self.s.len()).then_some(out)
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        self.ws();
        match self.s[self.i..].chars().next()? {
            q @ ('\'' | '"') => self.string(q).map(Value::String),
            '[' | '(' => {
                let close = if self.eat('[') { ']' } else { ')' };
                self.i += usize::from(close == ')');
                let mut a = Vec::new();
                while !self.eat(close) {
                    a.push(self.value(depth + 1)?);
                    if !self.eat(',') {
                        return self.eat(close).then_some(Value::Array(a));
                    }
                }
                Some(Value::Array(a))
            }
            '{' => {
                self.i += 1;
                let mut m = serde_json::Map::new();
                while !self.eat('}') {
                    let key = match self.value(depth + 1)? {
                        Value::String(s) => s,
                        other => other.to_string(),
                    };
                    if !self.eat(':') {
                        return None;
                    }
                    m.insert(key, self.value(depth + 1)?);
                    if !self.eat(',') {
                        return self.eat('}').then_some(Value::Object(m));
                    }
                }
                Some(Value::Object(m))
            }
            _ => {
                let rest = &self.s[self.i..];
                let n = rest
                    .find(|c: char| c.is_whitespace() || matches!(c, ',' | ')' | ']' | '}' | ':'))
                    .unwrap_or(rest.len());
                self.i += n;
                match &rest[..n] {
                    "True" => Some(Value::Bool(true)),
                    "False" => Some(Value::Bool(false)),
                    "None" => Some(Value::Null),
                    word => serde_json::from_str(word).ok(),
                }
            }
        }
    }

    /// A quoted string. The model's template writes text between quotes as it is, so a quote only ends the string when
    /// what follows can follow a value (`'It's ok'` is one string).
    fn string(&mut self, q: char) -> Option<String> {
        self.i += 1;
        let mut out = String::new();
        let rest = &self.s[self.i..];
        let mut it = rest.char_indices();
        while let Some((at, c)) = it.next() {
            if c == q {
                let next = rest[at + 1..].trim_start().chars().next();
                if next.is_none_or(|n| matches!(n, ',' | ')' | ']' | '}' | ':')) {
                    self.i += at + 1;
                    return Some(out);
                }
                out.push(c);
            } else if c == '\\' {
                match it.next()?.1 {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    e @ ('\\' | '\'' | '"') => out.push(e),
                    e => out.extend(['\\', e]),
                }
            } else {
                out.push(c);
            }
        }
        None
    }
}

/// The JSON object at the start of `s` (balanced braces, string-aware) and how many bytes it spans;
/// when the text ends before the object does, the whole remainder.
fn take_json_object(s: &str) -> Option<(&str, usize)> {
    let start = s.len() - s.trim_start().len();
    if !s[start..].starts_with('{') {
        return None;
    }
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for (i, c) in s[start..].char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let end = start + i + 1;
                    return Some((&s[start..end], end));
                }
            }
            _ => {}
        }
    }
    Some((&s[start..], s.len()))
}

/// Inkling calls arrive as `\nNAME<|content_invoke_tool_json|>{"name": .., "args": {..}}` (see
/// `split_reasoning`); each is removed from the text and returned as a call.
fn parse_inkling_calls(text: &str, id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    const MARK: &str = "<|content_invoke_tool_json|>";
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(MARK) {
        let before = &rest[..pos];
        let (pre, header) = match before.rfind('\n') {
            Some(i) => (&before[..i], before[i + 1..].trim()),
            None => ("", before.trim()),
        };
        let after = &rest[pos + MARK.len()..];
        let Some((json_text, used)) = take_json_object(after) else {
            clean.push_str(rest);
            rest = "";
            break;
        };
        let parsed = serde_json::from_str::<Value>(json_text)
            .ok()
            .or_else(|| serde_json::from_str::<Value>(&repair_json(json_text)?).ok());
        let call = parsed.and_then(|v| {
            let name = v.get("name").and_then(|n| n.as_str()).unwrap_or(header);
            if name.is_empty() {
                return None;
            }
            let arguments = match v.get("args").or_else(|| v.get("arguments")).or_else(|| v.get("input")) {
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
        });
        match call {
            Some(c) => {
                clean.push_str(pre);
                calls.push(c);
            }
            None => clean.push_str(&rest[..pos + MARK.len() + used]),
        }
        rest = &after[used..];
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// Parser for Gemma 4's argument syntax: `key:value` pairs where a string is `<|"|>text<|"|>`, keys are bare
/// (or quoted the same way), and objects / arrays nest with `{}` / `[]`.
struct GemmaArgs<'a> {
    s: &'a str,
    i: usize,
}

pub(crate) const GEMMA_QUOTE: &str = "<|\"|>";

impl GemmaArgs<'_> {
    fn ws(&mut self) {
        self.i += self.s[self.i..].len() - self.s[self.i..].trim_start().len();
    }

    fn eat(&mut self, c: char) -> bool {
        self.ws();
        if self.s[self.i..].starts_with(c) {
            self.i += c.len_utf8();
            true
        } else {
            false
        }
    }

    fn string(&mut self) -> Option<String> {
        self.ws();
        let rest = self.s[self.i..].strip_prefix(GEMMA_QUOTE)?;
        let end = rest.find(GEMMA_QUOTE)?;
        self.i += GEMMA_QUOTE.len() + end + GEMMA_QUOTE.len();
        Some(rest[..end].to_string())
    }

    fn key(&mut self) -> Option<String> {
        self.ws();
        if self.s[self.i..].starts_with(GEMMA_QUOTE) {
            return self.string();
        }
        let rest = &self.s[self.i..];
        let end = rest.find(':')?;
        let key = rest[..end].trim().to_string();
        self.i += end;
        (!key.is_empty()).then_some(key)
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        self.ws();
        let rest = &self.s[self.i..];
        if rest.starts_with(GEMMA_QUOTE) {
            return self.string().map(Value::String);
        }
        if rest.starts_with('{') {
            self.i += 1;
            let mut map = serde_json::Map::new();
            if self.eat('}') {
                return Some(Value::Object(map));
            }
            loop {
                let k = self.key()?;
                if !self.eat(':') {
                    return None;
                }
                map.insert(k, self.value(depth + 1)?);
                if self.eat(',') {
                    continue;
                }
                return self.eat('}').then_some(Value::Object(map));
            }
        }
        if rest.starts_with('[') {
            self.i += 1;
            let mut items = Vec::new();
            if self.eat(']') {
                return Some(Value::Array(items));
            }
            loop {
                items.push(self.value(depth + 1)?);
                if self.eat(',') {
                    continue;
                }
                return self.eat(']').then_some(Value::Array(items));
            }
        }
        // number / true / false / null
        let end = rest.find([',', '}', ']']).unwrap_or(rest.len());
        let lit = rest[..end].trim();
        if lit.is_empty() {
            return None;
        }
        self.i += end;
        Some(serde_json::from_str::<Value>(lit).unwrap_or_else(|_| Value::String(lit.to_string())))
    }
}

/// `call:NAME{key:value,..}` (the body of a Gemma 4 `<|tool_call>`).
pub(crate) fn parse_gemma_call(body: &str, id_prefix: &str) -> Option<ParsedToolCall> {
    let rest = body.trim().strip_prefix("call:")?;
    let brace = rest.find('{').unwrap_or(rest.len());
    let name = rest[..brace].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.')) {
        return None;
    }
    let arguments = if brace == rest.len() {
        json!({})
    } else {
        let mut p = GemmaArgs { s: &rest[brace..], i: 0 };
        let v = p.value(0)?;
        p.ws();
        if p.i != p.s.len() || !v.is_object() {
            return None;
        }
        v
    };
    let id = format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]);
    Some(ParsedToolCall {
        id,
        name: name.to_string(),
        arguments,
    })
}

/// Body of a Qwen3.5-family call: `<function=NAME>` with `<parameter=KEY>\nVALUE\n</parameter>` blocks. Tolerates a
/// model that names the tag after the parameter (`<command>..</command>`) and one that answers in JSON.
fn parse_qwen_xml_call(body: &str, tools: &[ToolDef], id_prefix: &str) -> Option<ParsedToolCall> {
    let body = body.trim();
    if body.starts_with('{') {
        return parse_call_json(body, id_prefix);
    }
    let after = &body[body.find("<function=")? + "<function=".len()..];
    let gt = after.find('>')?;
    let name = after[..gt].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.')) {
        return None;
    }
    let rest = &after[gt + 1..];
    let params = &rest[..rest.rfind("</function>").unwrap_or(rest.len())];
    let mut args = serde_json::Map::new();
    let mut cur = params;
    while let Some(lt) = cur.find('<') {
        let tag_rest = &cur[lt + 1..];
        let Some(gt) = tag_rest.find('>') else { break };
        let tag = &tag_rest[..gt];
        let (key, close, exact) = if let Some(k) = tag.strip_prefix("parameter=") {
            (k.trim().to_string(), "</parameter>".to_string(), true)
        } else if !tag.is_empty() && !tag.starts_with('/') && tag.chars().all(|c| c.is_alphanumeric() || c == '_') {
            (tag.to_string(), format!("</{tag}>"), false)
        } else {
            cur = &tag_rest[gt + 1..];
            continue;
        };
        let value_start = &tag_rest[gt + 1..];
        let end = value_start.find(close.as_str())?;
        let raw = &value_start[..end];
        let raw = if exact {
            let v = raw.trim_matches('\n');
            // `<parameter=k> value </parameter>` on one line: the padding is not part of the value, but a
            // multi-line value (code!) keeps its leading spaces.
            if !v.contains('\n') && v.starts_with(' ') && v.ends_with(' ') {
                v.trim()
            } else {
                v
            }
        } else {
            raw.trim()
        };
        let types = param_types(tools, name, &key);
        args.insert(key, coerce_param(raw, types.as_deref()));
        cur = &value_start[end + close.len()..];
    }
    let id = format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]);
    Some(ParsedToolCall {
        id,
        name: name.to_string(),
        arguments: Value::Object(args),
    })
}

/// Qwen3.5-family calls in a whole reply: every `<function=...>...</function>` block is a call, however the
/// `<tool_call>` wrappers around them were (or were not) written; a reply with no function block falls back
/// to wrapped bodies (a model that answers in JSON).
fn parse_qwen_xml_text(text: &str, tools: &[ToolDef], id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    if !text.contains("<function=") {
        return parse_tagged(text, "<tool_call>", "</tool_call>", &|b| parse_qwen_xml_call(b, tools, id_prefix));
    }
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find("<function=") {
        let mut before = &rest[..pos];
        // A `<tool_call>` opener right in front of the block belongs to the call.
        if let Some(b) = before.trim_end().strip_suffix("<tool_call>") {
            before = b;
        }
        clean.push_str(before);
        let after = &rest[pos..];
        let (block, remain) = match after.find("</function>") {
            Some(e) => after.split_at(e + "</function>".len()),
            None => (after, ""),
        };
        match parse_qwen_xml_call(block, tools, id_prefix) {
            Some(c) => calls.push(c),
            None => clean.push_str(block),
        }
        // ... and so do closers right after it.
        let mut r = remain;
        while let Some(x) = r.trim_start().strip_prefix("</tool_call>") {
            r = x;
        }
        rest = r;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// Extracts `<tool_call>...</tool_call>` blocks, parsing each body with `parse_body`.
fn parse_tagged(text: &str, open: &str, close: &str, parse_body: &dyn Fn(&str) -> Option<ParsedToolCall>) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(open) {
        clean.push_str(&rest[..start]);
        let after = &rest[start + open.len()..];
        let Some(end) = after.find(close) else {
            // Unclosed tag at the end of the reply: some models stop right after the call's body
            // (seen with a forced tool_choice prefill). Accept it when the rest is a complete
            // call; otherwise leave the text untouched.
            if let Some(call) = parse_body(after.trim()) {
                calls.push(call);
            } else {
                clean.push_str(&rest[start..]);
            }
            rest = "";
            break;
        };
        // A model that wraps the call twice: skip the repeated open tags and the extra close tag.
        let mut inner = after[..end].trim();
        let mut dup_open = false;
        while let Some(r) = inner.strip_prefix(open) {
            inner = r.trim();
            dup_open = true;
        }
        if let Some(call) = parse_body(inner) {
            calls.push(call);
            rest = &after[end + close.len()..];
            if dup_open {
                while let Some(r) = rest.trim_start().strip_prefix(close) {
                    rest = r;
                }
            }
            continue;
        }
        clean.push_str(&rest[start..start + open.len() + end + close.len()]);
        rest = &after[end + close.len()..];
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// MiniCPM5 MoE XML tool call: `<function name="NAME"><param name="KEY">VAL</param></function>` (with optional
/// `<![CDATA[...]]>` around parameter values).
fn parse_minicpm5_xml_call(body: &str, tools: &[ToolDef], id_prefix: &str) -> Option<ParsedToolCall> {
    let body = body.trim();
    if body.starts_with('{') {
        return parse_call_json(body, id_prefix);
    }
    let after = &body[body.find("<function")? + "<function".len()..];
    let gt = after.find('>')?;
    let header = &after[..gt];
    let name_pos = header.find("name=")?;
    let name_rest = header[name_pos + "name=".len()..].trim_start();
    let quote = name_rest.chars().next().filter(|&c| c == '"' || c == '\'')?;
    let name_inner = &name_rest[1..];
    let name = name_inner[..name_inner.find(quote)?].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.')) {
        return None;
    }
    let rest = &after[gt + 1..];
    let params = &rest[..rest.rfind("</function>").unwrap_or(rest.len())];
    let mut args = serde_json::Map::new();
    let mut cur = params;
    while let Some(pos) = cur.find("<param") {
        let tag_rest = &cur[pos + "<param".len()..];
        let Some(gt) = tag_rest.find('>') else { break };
        let attr = &tag_rest[..gt];
        let Some(kp) = attr.find("name=") else {
            cur = &tag_rest[gt + 1..];
            continue;
        };
        let k_rest = attr[kp + "name=".len()..].trim_start();
        let Some(q) = k_rest.chars().next().filter(|&c| c == '"' || c == '\'') else {
            cur = &tag_rest[gt + 1..];
            continue;
        };
        let k_inner = &k_rest[1..];
        let Some(ke) = k_inner.find(q) else { break };
        let key = k_inner[..ke].trim().to_string();
        let value_start = &tag_rest[gt + 1..];
        let Some(end) = value_start.find("</param>") else { break };
        let mut raw = &value_start[..end];
        let trimmed = raw.trim();
        if let Some(cd) = trimmed.strip_prefix("<![CDATA[").and_then(|s| s.strip_suffix("]]>")) {
            raw = cd;
        }
        let types = param_types(tools, name, &key);
        args.insert(key, coerce_param(raw, types.as_deref()));
        cur = &value_start[end + "</param>".len()..];
    }
    let id = format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]);
    Some(ParsedToolCall {
        id,
        name: name.to_string(),
        arguments: Value::Object(args),
    })
}

fn parse_minicpm5_xml_text(text: &str, tools: &[ToolDef], id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    if !text.contains("<function") {
        return parse_tagged(text, "<tool_call>", "</tool_call>", &|b| {
            parse_minicpm5_xml_call(b, tools, id_prefix)
        });
    }
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find("<function") {
        let mut before = &rest[..pos];
        if let Some(b) = before.trim_end().strip_suffix("<tool_call>") {
            before = b;
        }
        clean.push_str(before);
        let after = &rest[pos..];
        let (block, remain) = match after.find("</function>") {
            Some(e) => after.split_at(e + "</function>".len()),
            None => (after, ""),
        };
        match parse_minicpm5_xml_call(block, tools, id_prefix) {
            Some(c) => calls.push(c),
            None => clean.push_str(block),
        }
        let mut r = remain;
        while let Some(x) = r.trim_start().strip_prefix("</tool_call>") {
            r = x;
        }
        rest = r;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// The value of the `name="..."` attribute in a tag's attribute text.
fn attr_name(attr: &str) -> Option<&str> {
    let rest = attr[attr.find("name=")? + "name=".len()..].trim_start();
    let quote = rest.chars().next().filter(|&c| c == '"' || c == '\'')?;
    let inner = &rest[1..];
    Some(&inner[..inner.find(quote)?])
}

/// Undoes the template's attribute escaping (`esc_attr`).
fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// The tags of a call layout with `invoke` and `parameter` elements in a wrapper.
struct InvokeTags {
    open: &'static str,
    close: &'static str,
    invoke: &'static str,
    invoke_end: &'static str,
    param: &'static str,
    param_end: &'static str,
}

const ATEM: InvokeTags = InvokeTags {
    open: "<atem:function_calls>",
    close: "</atem:function_calls>",
    invoke: "<atem:invoke",
    invoke_end: "</atem:invoke>",
    param: "<atem:parameter",
    param_end: "</atem:parameter>",
};

const GCML: InvokeTags = InvokeTags {
    open: "<｜GCML｜tool_calls>",
    close: "</｜GCML｜tool_calls>",
    invoke: "<｜GCML｜invoke",
    invoke_end: "</｜GCML｜invoke>",
    param: "<｜GCML｜parameter",
    param_end: "</｜GCML｜parameter>",
};

/// Muse Glimmer and GigaChat 4: every `invoke name="NAME"` with its `parameter name="KEY"` elements. Values are written
/// as-is for strings and scalars and as JSON for lists and objects; the tool's schema types them, unless the element says
/// `string="true"`.
fn parse_invoke_text(text: &str, tags: &InvokeTags, tools: &[ToolDef], id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(tags.invoke) {
        let mut before = &rest[..pos];
        if let Some(b) = before.trim_end().strip_suffix(tags.open) {
            before = b;
        }
        clean.push_str(before);
        let after = &rest[pos..];
        let (block, remain) = match after.find(tags.invoke_end) {
            Some(e) => after.split_at(e + tags.invoke_end.len()),
            // An invoke the model never closed is not a call.
            None => (after, ""),
        };
        let call = (|| {
            if !block.ends_with(tags.invoke_end) {
                return None;
            }
            let head = &block[tags.invoke.len()..];
            let gt = head.find('>')?;
            let name = unescape_attr(attr_name(&head[..gt])?.trim());
            if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.')) {
                return None;
            }
            let mut args = serde_json::Map::new();
            let mut cur = &head[gt + 1..];
            while let Some(p) = cur.find(tags.param) {
                let tag_rest = &cur[p + tags.param.len()..];
                let gt = tag_rest.find('>')?;
                let key = unescape_attr(attr_name(&tag_rest[..gt])?.trim());
                let value_start = &tag_rest[gt + 1..];
                let end = value_start.find(tags.param_end)?;
                let types = param_types(tools, &name, &key);
                let raw = &value_start[..end];
                let value = if tag_rest[..gt].contains("string=\"true\"") {
                    Value::String(raw.to_string())
                } else {
                    coerce_param(raw, types.as_deref())
                };
                args.insert(key, value);
                cur = &value_start[end + tags.param_end.len()..];
            }
            let id = format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..16]);
            Some(ParsedToolCall {
                id,
                name,
                arguments: Value::Object(args),
            })
        })();
        match call {
            Some(c) => calls.push(c),
            None => clean.push_str(block),
        }
        let mut r = remain;
        while let Some(x) = r.trim_start().strip_prefix(tags.close) {
            r = x;
        }
        rest = r;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// OpenAI Harmony (gpt-oss) tool calls: `<|start|>... to=functions.NAME...<|message|>{json}<|call|>`.
fn parse_harmony_text(text: &str, id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    let mut clean = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(msg_pos) = rest.find("<|message|>") {
        let before = &rest[..msg_pos];
        let (prefix_text, header) = match before.rfind("<|start|>") {
            Some(s) => (&before[..s], &before[s + "<|start|>".len()..]),
            None => ("", before),
        };
        let after_msg = &rest[msg_pos + "<|message|>".len()..];
        let (body, tail) = match after_msg.find("<|call|>").or_else(|| after_msg.find("<|end|>")) {
            Some(e) => {
                let tag_len = if after_msg[e..].starts_with("<|call|>") {
                    "<|call|>".len()
                } else {
                    "<|end|>".len()
                };
                (&after_msg[..e], &after_msg[e + tag_len..])
            }
            None => (after_msg, ""),
        };
        let recipient = header.split_once("to=").map(|(_, r)| {
            let r = r.split(|c: char| c.is_whitespace() || c == '<').next().unwrap_or("");
            r.strip_prefix("functions.").unwrap_or(r)
        });
        let parsed = recipient.filter(|n| !n.is_empty()).and_then(|name| {
            let trimmed = body.trim();
            let args: Value = if trimmed.is_empty() {
                json!({})
            } else {
                serde_json::from_str(trimmed).ok()?
            };
            Some(ParsedToolCall {
                id: format!("{id_prefix}{}", Uuid::new_v4().simple()),
                name: name.to_string(),
                arguments: args,
            })
        });
        if let Some(c) = parsed {
            clean.push_str(prefix_text);
            calls.push(c);
        } else {
            let consumed = rest.len() - tail.len();
            clean.push_str(&rest[..consumed]);
        }
        rest = tail;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// When a forced named Hermes tool call has `strict: true`, returns its parameter JSON Schema so the engine
/// can constrain the generated arguments object directly via `ocak_tok::SchemaGrammar`.
pub fn strict_forced_schema(dialect: ToolDialect, choice: &ToolChoice, tools: &[ToolDef]) -> Option<std::sync::Arc<Value>> {
    if dialect != ToolDialect::Hermes {
        return None;
    }
    let ToolChoice::Named(name) = choice else { return None };
    let tool = tools.iter().find(|t| t.name == *name && t.strict)?;
    ocak_tok::SchemaGrammar::new(&tool.parameters).ok()?;
    Some(std::sync::Arc::new(tool.parameters.clone()))
}

/// Applies `strict: true` schema post-enforcement to parsed tool calls: strips undeclared keys when
/// `additionalProperties` is `false` and coerces scalar string/number/boolean mismatches to the declared type.
fn enforce_strict_calls(calls: &mut [ParsedToolCall], tools: &[ToolDef]) {
    for call in calls.iter_mut() {
        let Some(tool) = tools.iter().find(|t| t.name == call.name && t.strict) else {
            continue;
        };
        let Some(obj) = call.arguments.as_object_mut() else {
            continue;
        };
        let props = tool.parameters.get("properties").and_then(|v| v.as_object());
        if tool.parameters.get("additionalProperties").and_then(|v| v.as_bool()) == Some(false) {
            if let Some(p) = props {
                obj.retain(|k, _| p.contains_key(k));
            }
        }
        if let Some(p) = props {
            for (k, v) in obj.iter_mut() {
                let Some(ty) = p.get(k).and_then(|s| s.get("type")).and_then(|t| t.as_str()) else {
                    continue;
                };
                if let Some(s) = v.as_str() {
                    match ty {
                        "integer" => {
                            if let Ok(n) = s.trim().parse::<i64>() {
                                *v = Value::from(n);
                            }
                        }
                        "number" => {
                            if let Ok(f) = s.trim().parse::<f64>() {
                                if let Some(n) = serde_json::Number::from_f64(f) {
                                    *v = Value::Number(n);
                                }
                            }
                        }
                        "boolean" => match s.trim() {
                            "true" => *v = Value::Bool(true),
                            "false" => *v = Value::Bool(false),
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
        }
    }
}

/// Parses the tool calls of a model reply written in `dialect`, returning `(remaining_text, calls)`.
/// `tools` are the request's tool definitions (used to type Xing's untyped parameter text and enforce `strict: true`).
/// `parse_tool_calls` for a reply as the engine wrote it. `marked`: the request had a `call_tokens`, so a call spelled in
/// ordinary tokens is text.
pub fn parse_reply(text: &str, marked: bool, id_prefix: &str, dialect: ToolDialect, tools: &[ToolDef]) -> (String, Vec<ParsedToolCall>) {
    let mut guard = crate::call_guard::CallGuard::new(marked, dialect).with_tools(tools);
    let text = guard.push(text) + &guard.flush();
    let (clean, calls) = parse_tool_calls(&text, id_prefix, dialect, tools);
    (plain(&clean), calls)
}

/// `parse_reply` for a reply that ended for the reason `finish`. A call that the output limit cut stays text: arguments may
/// be missing, and the client could not tell.
pub fn parse_reply_calls(
    text: &str,
    marked: bool,
    id_prefix: &str,
    dialect: ToolDialect,
    tools: &[ToolDef],
    finish: ocak_engine::FinishReason,
) -> (String, Vec<ParsedToolCall>) {
    if finish != ocak_engine::FinishReason::Length {
        return parse_reply(text, marked, id_prefix, dialect, tools);
    }
    let mut guard = crate::call_guard::CallGuard::new(marked, dialect).with_tools(tools);
    let text = guard.push(text) + &guard.flush();
    let (whole, cut) = text.split_at(cut_call(&text, dialect).unwrap_or(text.len()));
    let (clean, calls) = parse_tool_calls(whole, id_prefix, dialect, tools);
    if cut.is_empty() {
        return (plain(&clean), calls);
    }
    let clean = if calls.is_empty() { text } else { format!("{clean}\n{cut}") };
    (plain(clean.trim()), calls)
}

/// Where the call starts that `text` ends in without its closing tag, unless nothing else is missing, which only calls in
/// JSON and Gemma 4's show. LFM2's, Muse Glimmer's and GigaChat 4's parsers refuse unfinished calls themselves; gpt-oss has no
/// tag to look for.
fn cut_call(text: &str, dialect: ToolDialect) -> Option<usize> {
    // The length of the JSON object that `s` starts with, if it is closed.
    let whole_json = |s: &str| {
        let (v, used) = take_json_object(s)?;
        (used < s.len() || serde_json::from_str::<Value>(v).is_ok()).then_some(used)
    };
    let mut at = 0;
    if dialect == ToolDialect::Inkling {
        const MARK: &str = "<|content_invoke_tool_json|>";
        loop {
            let mark = at + text[at..].find(MARK)?;
            let body = mark + MARK.len();
            match whole_json(&text[body..]) {
                Some(used) => at = body + used,
                // The name stands before the mark.
                None => return Some(text[at..mark].rfind('\n').map_or(at, |i| at + i + 1)),
            }
        }
    }
    const XML: (&str, &[&str]) = ("<function", &["</function>", "</tool_call>", ZYPHRA_CALL_CLOSE]);
    const JSON: (&str, &[&str]) = ("<tool_call>", &["</tool_call>"]);
    let (open, close) = match dialect {
        ToolDialect::Lfm => return None,
        ToolDialect::Qwen4 | ToolDialect::QwenXml | ToolDialect::Zyphra if text.contains("<function=") => XML,
        ToolDialect::Zyphra => (ZYPHRA_CALL_OPEN, &[ZYPHRA_CALL_CLOSE][..]),
        ToolDialect::MiniCpm5 if text.contains("<function") => (XML.0, &XML.1[..1]),
        ToolDialect::MiniCpm5 if text.contains(JSON.0) => JSON,
        // The whole reply is a call in JSON.
        ToolDialect::MiniCpm5 => return (text.trim_start().starts_with('{') && whole_json(text).is_none()).then_some(0),
        ToolDialect::Gemma4 => ("<|tool_call>", &["<tool_call|>"][..]),
        ToolDialect::Inkling | ToolDialect::Atem | ToolDialect::Gcml | ToolDialect::Harmony => return None,
        _ => JSON,
    };
    loop {
        let start = at + text[at..].find(open)?;
        let body = &text[start + open.len()..];
        if let Some(end) = close.iter().filter_map(|c| Some(body.find(c)? + c.len())).min() {
            at = start + open.len() + end;
            continue;
        }
        let args = body.find('{').filter(|&i| !body[..i].contains('<'));
        let whole = args.is_some_and(|i| dialect == ToolDialect::Gemma4 || whole_json(&body[i..]).is_some());
        return (!whole).then_some(start);
    }
}

pub fn parse_tool_calls(text: &str, id_prefix: &str, dialect: ToolDialect, tools: &[ToolDef]) -> (String, Vec<ParsedToolCall>) {
    let (clean, mut calls) = match dialect {
        ToolDialect::Hermes | ToolDialect::Granite => parse_tagged(text, "<tool_call>", "</tool_call>", &|b| parse_call_json(b, id_prefix)),
        ToolDialect::Xing => parse_tagged(text, "<tool_call>", "</tool_call>", &|b| {
            parse_keyed_call(b, "param", tools, id_prefix)
        }),
        ToolDialect::ArgKey => {
            let (text, calls) = parse_tagged(text, "<tool_call>", "</tool_call>", &|b| {
                parse_keyed_call(b, "arg", tools, id_prefix)
            });
            if calls.is_empty() {
                (text, calls)
            } else {
                let text = text.replace("<tool_calls>", "").replace("</tool_calls>", "");
                (text.trim().to_string(), calls)
            }
        }
        ToolDialect::Lfm => parse_lfm_text(text, id_prefix),
        ToolDialect::Inkling => parse_inkling_calls(text, id_prefix),
        ToolDialect::QwenXml | ToolDialect::Qwen4 => parse_qwen_xml_text(text, tools, id_prefix),
        ToolDialect::Zyphra => {
            let text = text
                .replace(ZYPHRA_CALL_OPEN, "<tool_call>")
                .replace(ZYPHRA_CALL_CLOSE, "</tool_call>");
            parse_qwen_xml_text(&text, tools, id_prefix)
        }
        ToolDialect::MiniCpm5 => {
            let (text, calls) = parse_minicpm5_xml_text(text, tools, id_prefix);
            // Now and then the whole reply is a call in Hermes' JSON, without a tag.
            let bare = calls.is_empty() && text.starts_with('{') && text.ends_with('}');
            match bare.then(|| parse_call_json(&text, id_prefix)).flatten() {
                Some(c) if c.arguments.is_object() && tools.iter().any(|t| t.name == c.name) => (String::new(), vec![c]),
                _ => (text, calls),
            }
        }
        ToolDialect::Atem => parse_invoke_text(text, &ATEM, tools, id_prefix),
        ToolDialect::Gcml => parse_invoke_text(text, &GCML, tools, id_prefix),
        ToolDialect::Harmony => parse_harmony_text(text, id_prefix),
        ToolDialect::Gemma4 => parse_tagged(text, "<|tool_call>", "<tool_call|>", &|b| parse_gemma_call(b, id_prefix)),
    };
    for c in &mut calls {
        crate::call_guard::plain_strings(&mut c.arguments);
    }
    enforce_strict_calls(&mut calls, tools);
    if !calls.is_empty() && clean.contains("```") {
        return (drop_empty_fences(&clean), calls);
    }
    (clean, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt_oss_reasons_without_a_limit_when_it_may_call_a_tool() {
        assert!(!reasoning_limit_applies(ToolDialect::Harmony, true));
        assert!(reasoning_limit_applies(ToolDialect::Harmony, false));
        assert!(reasoning_limit_applies(ToolDialect::Hermes, true));
    }

    #[test]
    fn lfm_python_calls_round_trip() {
        let (text, calls) = parse_tool_calls(
            "Sure.<|tool_call_start|>[get_weather(city='St. John's', days=3, tags=[\"a\", 'b'], opt={'x': None}), stop()]<|tool_call_end|>",
            "call_",
            ToolDialect::Lfm,
            &[],
        );
        assert_eq!(text, "Sure.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments,
            json!({"city": "St. John's", "days": 3, "tags": ["a", "b"], "opt": {"x": null}})
        );
        assert_eq!((calls[1].name.as_str(), &calls[1].arguments), ("stop", &json!({})));
        // Not a call: left as text. Cut off or nested without end: no panic.
        for bad in ["[f(a=", "[f(a='x", "f", "[f(1)]", "[f(a=1]", "[f(a='é\\"] {
            let t = format!("<|tool_call_start|>{bad}<|tool_call_end|>");
            assert_eq!(parse_tool_calls(&t, "c", ToolDialect::Lfm, &[]).0, t);
        }
        let deep = format!("<|tool_call_start|>[f(a={})]", "[".repeat(100_000));
        assert!(parse_tool_calls(&deep, "c", ToolDialect::Lfm, &[]).1.is_empty());

        // History and declarations in the model's own layout.
        let tools = [ToolDef {
            name: "f".into(),
            description: "d".into(),
            parameters: json!({"type": "object"}),
            strict: false,
        }];
        let msgs = [
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "function": {"name": "f", "arguments": "{\"a\": \"x\", \"b\": true}"}}]}),
            json!({"role": "tool", "tool_call_id": "1", "content": "42"}),
        ];
        let chat = openai_to_chat(&msgs, &tools, ToolDialect::Lfm);
        let p = ocak_tok::template::render(TemplateFamily::ChatMl, &chat, true, true);
        let p = prefill_text(&crate::vision::splice_tool_tags(&p));
        assert_eq!(
            p,
            "<|im_start|>system\nList of tools: [{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \
             \"parameters\": {\"type\": \"object\"}}}]<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n\
             <|tool_call_start|>[f(a='x', b=True)]<|tool_call_end|><|im_end|>\n<|im_start|>tool\n42<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn spark_arg_key_calls_parse() {
        let tools = [ToolDef {
            name: "find".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}),
            strict: false,
        }];
        let (text, calls) = parse_tool_calls(
            "<tool_call>find<arg_key>q</arg_key><arg_value>12</arg_value><arg_key>n</arg_key><arg_value>5</arg_value></tool_call>",
            "call_",
            ToolDialect::ArgKey,
            &tools,
        );
        assert_eq!(text, "");
        assert_eq!(calls[0].arguments, json!({"q": "12", "n": 5}));
        // Hy-MT2 30B
        let (text, calls) = parse_tool_calls(
            "Sure.<tool_calls>\n<tool_call>find<tool_sep>\n<arg_key>q</arg_key>\n<arg_value>a</arg_value>\n</tool_call>\n\
             <tool_call>find<tool_sep>\n<arg_key>n</arg_key>\n<arg_value>2</arg_value>\n</tool_call>\n</tool_calls>",
            "call_",
            ToolDialect::ArgKey,
            &tools,
        );
        assert_eq!((text.as_str(), calls.len(), calls[1].name.as_str()), ("Sure.", 2, "find"));
        assert_eq!(calls[1].arguments, json!({"n": 2}));
    }

    #[test]
    fn unclosed_final_call_is_accepted_only_when_complete() {
        let (clean, calls) = parse_tool_calls(
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n",
            "call_",
            ToolDialect::Hermes,
            &[],
        );
        assert_eq!((clean.as_str(), calls.len()), ("", 1));
        let t = "<tool_call>\n{\"name\": \"f\", \"argu";
        let (clean, calls) = parse_tool_calls(t, "call_", ToolDialect::Hermes, &[]);
        assert_eq!((clean.as_str(), calls.len()), (t, 0));
    }

    #[test]
    fn a_call_cut_by_the_output_limit_is_sent_whole_or_not_at_all() {
        use ocak_engine::FinishReason::Length;
        use ocak_tok::tokenizer::CALL_MARK;
        let json = "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\", \"timeout\": 12}}\n</tool_call>";
        let xml = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n12\n</parameter>\n</function>\n</tool_call>";
        let xing = "<tool_call>bash\n<param_key>command</param_key>\n<param_value>ls</param_value>\n<param_key>timeout</param_key>\n<param_value>12</param_value>\n</tool_call>";
        for (dialect, call) in [
            (ToolDialect::Hermes, json),
            (ToolDialect::Granite, json),
            (ToolDialect::QwenXml, json),
            (ToolDialect::QwenXml, xml),
            (ToolDialect::Qwen4, xml),
            (ToolDialect::Zyphra, &xml.replace("tool_call>", "zyphra_tool_call>")),
            (ToolDialect::Xing, xing),
            (
                ToolDialect::Xing,
                "<tool_call>bash{\"command\": \"ls\", \"timeout\": 12}</tool_call>",
            ),
            (ToolDialect::ArgKey, &xing.replace("param_", "arg_")),
            (
                ToolDialect::Gemma4,
                "<|tool_call>call:bash{command:<|\"|>ls<|\"|>,timeout:12}<tool_call|>",
            ),
            (
                ToolDialect::MiniCpm5,
                "<function name=\"bash\"><param name=\"command\">ls</param><param name=\"timeout\">12</param></function>",
            ),
            (
                ToolDialect::Lfm,
                "<|tool_call_start|>[bash(command=\"ls\", timeout=12)]<|tool_call_end|>",
            ),
            (ToolDialect::MiniCpm5, json),
            (ToolDialect::Zyphra, &json.replace("tool_call>", "zyphra_tool_call>")),
            (
                ToolDialect::Inkling,
                "bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls\",\"timeout\":12}}",
            ),
        ] {
            let tags = dialect.call_tags();
            for marked in [false, true] {
                let call = match tags.filter(|_| marked) {
                    Some((open, close)) => call
                        .replace(open, &format!("{CALL_MARK}{open}"))
                        .replace(close, &format!("{CALL_MARK}{close}")),
                    None => call.to_string(),
                };
                let reply = format!("{call}\n{call}");
                for end in (0..=reply.len()).filter(|&i| reply.is_char_boundary(i)) {
                    let cut = &reply[..end];
                    // A tag after a mark is one token.
                    if let Some((_, tag)) = cut.rsplit_once(CALL_MARK) {
                        if tags.is_some_and(|(open, close)| [open, close].iter().any(|t| t.starts_with(tag) && *t != tag)) {
                            continue;
                        }
                    }
                    let (clean, calls) = parse_reply_calls(cut, marked, "c", dialect, &bash_tool(), Length);
                    for c in &calls {
                        assert_eq!(c.arguments, json!({"command": "ls", "timeout": 12}), "{dialect:?} {cut}");
                    }
                    assert!(calls.len() >= (end + 1) / (call.len() + 1), "{dialect:?} {cut}");
                    if calls.is_empty() {
                        let text = |s: &str| plain(s).replace("zyphra_", "").split_whitespace().collect::<String>();
                        assert_eq!(text(&clean), text(cut), "{dialect:?}");
                    }
                }
            }
        }
        // The text around the calls and the cut call stay, once.
        let cut = "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"";
        let reply = format!("One.\n{json}\nTwo.\n{cut}");
        let (clean, sent) = parse_reply_calls(&reply, false, "c", ToolDialect::Hermes, &bash_tool(), Length);
        assert_eq!(sent.len(), 1);
        assert_eq!(
            clean.split_whitespace().collect::<Vec<_>>(),
            format!("One. Two. {cut}").split_whitespace().collect::<Vec<_>>()
        );
        let calls = |text: &str, dialect| parse_reply_calls(text, false, "c", dialect, &bash_tool(), Length).1.len();
        // Only the closing tag is missing.
        let unclosed = json.strip_suffix("\n</tool_call>").unwrap();
        assert_eq!(calls(unclosed, ToolDialect::Hermes), 1);
        assert_eq!(calls(unclosed, ToolDialect::QwenXml), 1);
        // The call is closed, only without `</function>`.
        assert_eq!(calls(&xml.replace("</function>\n", ""), ToolDialect::Qwen4), 1);
        // A slip in a closed call is not a cut, and something after the call is not one either.
        let slip = "a<|content_invoke_tool_json|>{\"args\":{\"x\":1 \"y\":2}}\nb<|content_invoke_tool_json|>{\"args\":{}}";
        assert_eq!(calls(slip, ToolDialect::Inkling), 2);
        assert_eq!(calls(&format!("{unclosed}}}"), ToolDialect::Hermes), 1);
        assert_eq!(
            calls(
                &format!("{}\n```", unclosed.replace("<tool_call>\n", "<tool_call>\n```json\n")),
                ToolDialect::Hermes
            ),
            1
        );
        // MiniCPM5: the whole reply is a call in JSON.
        let bare = unclosed.strip_prefix("<tool_call>\n").unwrap();
        assert_eq!(calls(bare, ToolDialect::MiniCpm5), 1);
        assert_eq!(calls(&bare[..bare.len() - 1], ToolDialect::MiniCpm5), 0);
    }

    #[test]
    fn gate_holds_back_a_bare_qwen_xml_call() {
        let mut g = ToolCallGate::new(true, ToolDialect::QwenXml, false);
        let mut out = String::new();
        for piece in ["Sure.", "\n<func", "tion=bash>\n<parameter=command>\nls\n</parameter>\n</function>"] {
            out.push_str(&g.push(piece));
        }
        out.push_str(&g.flush());
        assert_eq!(out, "Sure.\n");
        let (_, calls) = parse_tool_calls(
            "Sure.\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>",
            "call_",
            ToolDialect::QwenXml,
            &[],
        );
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn minicpm5_xml_tool_call_and_cdata_parse() {
        let raw = "Checking now.\n<function name=\"get_weather\"><param name=\"city\">Istanbul</param><param name=\"note\"><![CDATA[line1\n<tag>&2]]></param></function>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::MiniCpm5, &[]);
        assert_eq!(clean, "Checking now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Istanbul");
        assert_eq!(calls[0].arguments["note"], "line1\n<tag>&2");
    }

    #[test]
    fn minicpm5_bare_json_is_a_call_only_for_a_known_tool() {
        let tools = [ToolDef {
            name: "get_weather".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            strict: false,
        }];
        let raw = r#"{"name":"get_weather","arguments":{"city":"Paris"}}"#;
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::MiniCpm5, &tools);
        assert_eq!((clean.as_str(), calls.len()), ("", 1));
        assert_eq!(calls[0].arguments, json!({"city": "Paris"}));
        let other = r#"{"name":"Ada","arguments":{"born":1815}}"#;
        for t in [other.to_string(), format!("For example: {raw}")] {
            let (clean, calls) = parse_tool_calls(&t, "call_", ToolDialect::MiniCpm5, &tools);
            assert_eq!((clean, calls.len()), (t, 0));
        }
        let mut g = ToolCallGate::new(true, ToolDialect::MiniCpm5, false);
        assert_eq!(g.push(r#"{"na"#) + &g.push(&raw[4..]) + &g.flush(), "");
    }

    #[test]
    fn glm_templates_declare_arg_key_calls() {
        let t = "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value></tool_call>";
        assert_eq!(ToolDialect::from_template(Some(t)), Some(ToolDialect::ArgKey));
    }

    #[test]
    fn qwen_xml_models_by_architecture() {
        // Ornith (qwen35moe) and Nanbeige got Hermes' JSON instructions once and wrote calls that nobody could parse.
        for arch in ["qwen35", "qwen35moe", "sensenova_loop", "nanbeige"] {
            assert_eq!(ToolDialect::for_model(TemplateFamily::ChatMl, arch), ToolDialect::QwenXml, "{arch}");
        }
    }

    #[test]
    fn named_prefill_parses_as_a_call() {
        let fenced = ToolChoice::Named("get_time".into()).prefill().unwrap();
        // The name is fenced in the prompt (special-token text in a name stays text) and parsed as plain text.
        assert!(fenced.contains(ocak_tok::tokenizer::LITERAL_OPEN));
        let pre = prefill_text(&fenced);
        let generated = " {\"city\": \"Tokyo\"}}\n</tool_call>";
        let (clean, calls) = parse_tool_calls(&format!("{pre}{generated}"), "call_", ToolDialect::Hermes, &[]);
        assert!(clean.is_empty());
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, json!({"city": "Tokyo"}));
        let mut g = ToolCallGate::in_call();
        assert_eq!(g.push("anything"), "");
        assert_eq!(g.flush(), "");
    }

    #[test]
    fn tool_choice_instruction_reaches_every_dialect() {
        let tools = extract_openai_tools(&[json!({"type": "function", "function": {"name": "f"}})]);
        let text =
            "You must reply with a call to the function `f`. Do not answer in plain text, even if the function does not seem needed.";
        let user = json!({"role": "user", "content": "hi"});
        let late = json!({"role": "system", "content": "late"});
        for dialect in [
            ToolDialect::Hermes,
            ToolDialect::Xing,
            ToolDialect::Inkling,
            ToolDialect::Gemma4,
            ToolDialect::QwenXml,
            ToolDialect::Qwen4,
            ToolDialect::Zyphra,
            ToolDialect::MiniCpm5,
            ToolDialect::Atem,
            ToolDialect::Gcml,
            ToolDialect::ArgKey,
            ToolDialect::Lfm,
            ToolDialect::Harmony,
            ToolDialect::Granite,
        ] {
            for role in [None, Some("system"), Some("developer")] {
                let first = role.map(|r| json!({"role": r, "content": "be brief"}));
                let raw: Vec<Value> = first.into_iter().chain([user.clone(), late.clone()]).collect();
                let mut msgs = openai_to_chat(&raw, &tools, dialect);
                let before = msgs.clone();
                ToolChoice::Auto.instruct(&mut msgs, &tools);
                assert_eq!(msgs.len(), before.len());
                ToolChoice::Named("f".into()).instruct(&mut msgs, &tools);
                let with: Vec<_> = msgs.iter().filter(|m| m.content.contains(text)).collect();
                assert_eq!(with.len(), 1, "{dialect:?} {role:?}: {msgs:?}");
                // Templates read only the first message as the system prompt: the client's own stays there.
                let head = msgs.iter().find(|m| m.role != "tool_declare").unwrap();
                assert!(head.content.contains(text), "{dialect:?} {role:?}: {msgs:?}");
                if role.is_some() && before[0].role == "tool_declare" {
                    assert_eq!(head.content, format!("be brief\n\n{text}"), "{dialect:?} {role:?}");
                }
                assert_eq!(msgs.last().unwrap().content, "late", "{dialect:?} {role:?}");
            }
        }
        // Without tools there is nothing to call.
        let mut msgs = openai_to_chat(&[user], &[], ToolDialect::Gemma4);
        ToolChoice::Required.instruct(&mut msgs, &[]);
        assert_eq!(msgs.len(), 1);
        // "required" names every tool.
        let tools = extract_openai_tools(&[json!({"name": "f"}), json!({"name": "g"})]);
        let mut msgs = openai_to_chat(&[], &tools, ToolDialect::Gemma4);
        ToolChoice::Required.instruct(&mut msgs, &tools);
        assert!(msgs[1].content.contains("these functions: `f`, `g`."), "{msgs:?}");
    }

    #[test]
    fn forced_openings_parse_as_calls() {
        let tools = extract_openai_tools(&[json!({"name": "f"}), json!({"name": "g"})]);
        for (dialect, rest) in [
            (ToolDialect::Hermes, " {}}\n</tool_call>"),
            (ToolDialect::Granite, " {}}\n</tool_call>"),
            (ToolDialect::QwenXml, "</function>\n</tool_call>"),
            (ToolDialect::Qwen4, "</function>\n</tool_call>"),
            (ToolDialect::Zyphra, "</function>\n</zyphra_tool_call>"),
            (ToolDialect::MiniCpm5, "</function>"),
            (ToolDialect::Xing, "k</param_key><param_value>1</param_value></tool_call>"),
            (ToolDialect::ArgKey, "k</arg_key><arg_value>1</arg_value></tool_call>"),
            (ToolDialect::Gemma4, "}<tool_call|>"),
            (ToolDialect::Lfm, ")]<|tool_call_end|>"),
            (ToolDialect::Inkling, "{\"name\":\"g\",\"args\":{}}<|end_message|>"),
            (ToolDialect::Harmony, " <|constrain|>json<|message|>{}<|call|>"),
            (ToolDialect::Atem, "\n</atem:invoke>\n</atem:function_calls>"),
            (ToolDialect::Gcml, "\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>"),
        ] {
            assert_eq!(ToolChoice::Auto.forced_call(dialect, &tools), None);
            let forced = ToolChoice::Required.forced_call(dialect, &tools).unwrap();
            // An opening that ends with the call's closing tag is a whole call.
            for opening in &forced.calls {
                let name = if opening.contains(&fenced_name("f")) || opening.contains(&fenced_name("\"f\"")) {
                    "f"
                } else {
                    "g"
                };
                let opening = prefill_text(opening);
                let rest = if opening.ends_with("</tool_call>") { "" } else { rest }.replace("\"g\"", &format!("\"{name}\""));
                let mut replies = vec![format!("{opening}{rest}")];
                if let Some([open, close, before]) = forced.reasoning {
                    replies.push(format!("{open}Hm.{close}{before}{opening}{rest}"));
                }
                for reply in replies {
                    let (thought, answer) = crate::reasoning::split_reasoning(&reply, false);
                    assert_eq!(thought.is_some(), reply.contains("Hm."), "{dialect:?}: {reply}");
                    let (clean, calls) = parse_tool_calls(&answer, "call_", dialect, &tools);
                    assert_eq!((clean.as_str(), calls.len()), ("", 1), "{dialect:?}: {reply}");
                    assert_eq!(calls[0].name, name, "{dialect:?}: {reply}");
                }
            }
        }
    }

    #[test]
    fn tool_choice_parsing_and_filtering() {
        assert_eq!(ToolChoice::parse(Some(&json!("none"))), Ok(ToolChoice::None));
        assert_eq!(ToolChoice::parse(Some(&json!("required"))), Ok(ToolChoice::Required));
        assert_eq!(ToolChoice::parse(Some(&json!({"type": "any"}))), Ok(ToolChoice::Required));
        assert_eq!(
            ToolChoice::parse(Some(&json!({"type": "function", "function": {"name": "f"}}))),
            Ok(ToolChoice::Named("f".into()))
        );
        assert_eq!(
            ToolChoice::parse(Some(&json!({"type": "tool", "name": "g"}))),
            Ok(ToolChoice::Named("g".into()))
        );
        for auto in [None, Some(json!("auto")), Some(json!({"type": "auto"}))] {
            assert_eq!(ToolChoice::parse(auto.as_ref()), Ok(ToolChoice::Auto));
        }
        for bad in [
            json!("bogus"),
            json!(1),
            json!({}),
            json!({"type": "made_up"}),
            json!({"type": "tool"}),
            json!({"type": "function", "function": {}}),
        ] {
            assert!(ToolChoice::parse(Some(&bad)).is_err(), "{bad}");
        }
        let tools = extract_openai_tools(&[
            json!({"type": "function", "function": {"name": "f"}}),
            json!({"type": "function", "function": {"name": "g"}}),
        ]);
        assert!(ToolChoice::Named("g".into()).validate(&tools).is_ok());
        let err = ToolChoice::Named("missing".into()).validate(&tools).unwrap_err();
        assert!(err.contains("missing"), "{err}");
        assert_eq!(ToolChoice::Named("g".into()).filter(tools.clone()).len(), 1);
        assert!(ToolChoice::None.filter(tools).is_empty());
    }

    #[test]
    fn tool_call_gate_streams_text_before_the_tag_only() {
        let mut g = ToolCallGate::new(true, ToolDialect::Hermes, false);
        let mut out = String::new();
        for p in ["Let me check.", " <tool", "_call>{\"name\": \"f\"", "}</tool_call>"] {
            out.push_str(&g.push(p));
        }
        out.push_str(&g.flush());
        assert_eq!(out, "Let me check. ");
        let full = "Let me check. <tool_call>{\"name\": \"f\"}</tool_call> done";
        let (clean, calls) = parse_tool_calls(full, "call_", ToolDialect::Hermes, &[]);
        assert_eq!(calls.len(), 1);
        assert_eq!(g.unstreamed(&clean), "done");
    }

    #[test]
    fn malformed_string_arguments_stay_text() {
        let t = r#"<tool_call>{"name": "f", "arguments": "{\"a\": 1"}</tool_call>"#;
        let (clean, calls) = parse_tool_calls(t, "call_", ToolDialect::Hermes, &[]);
        assert!(calls.is_empty());
        assert_eq!(clean, t);
        let ok = r#"<tool_call>{"name": "f", "arguments": "{\"a\": 1}"}</tool_call>"#;
        let (_, calls) = parse_tool_calls(ok, "call_", ToolDialect::Hermes, &[]);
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
            ToolDialect::Hermes,
        );
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].content.contains("<tools>"));
        // The server's tags travel as placeholders and are spliced in outside the literal fence after rendering.
        let plain = |i: usize| crate::vision::plain_tool_tags(&msgs[i].content);
        assert!(!msgs[2].content.contains("<tool_call>") && plain(2).contains("<tool_call>"));
        assert!(plain(3).contains("<tool_response>"));
        let spliced = crate::vision::splice_tool_tags(&msgs[3].content);
        let (o, c) = (ocak_tok::tokenizer::LITERAL_OPEN, ocak_tok::tokenizer::LITERAL_CLOSE);
        assert!(spliced.starts_with(&format!("{c}<tool_response>{o}\n")), "{spliced:?}");
        // A client cannot smuggle a placeholder in: its text is cleaned.
        assert_eq!(crate::vision::clean_text("a\u{E010}b\u{E013}c"), "abc");

        let raw = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Istanbul\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"README.md\\\"}\"}\n</tool_call>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::Hermes, &[]);
        assert_eq!(clean, "Let me check.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Istanbul");
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[1].arguments["path"], "README.md");
    }

    fn bash_tool() -> Vec<ToolDef> {
        vec![ToolDef {
            name: "bash".into(),
            description: "run".into(),
            parameters: json!({"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}),
            strict: false,
        }]
    }

    #[test]
    fn claude_code_billing_header_is_not_in_the_prompt() {
        let chat = |system: Value, user: &str| -> Vec<(String, String)> {
            anthropic_messages_to_chat(Some(&system), &[json!({"role": "user", "content": user})], &[], ToolDialect::Hermes)
                .into_iter()
                .map(|m| (m.role, m.content))
                .collect()
        };
        let text = |t: &str| json!({"type": "text", "text": t});
        let without = chat(json!([text("You are Claude Code."), text("Be brief.")]), "Hi");
        assert_eq!(without[0].1, "You are Claude Code.\nBe brief.");
        let headers = [
            "x-anthropic-billing-header: cc_version=2.1.358.b9e; cc_entrypoint=cli;",
            "x-anthropic-billing-header: cc_version=2.1.358.589; cc_entrypoint=cli;",
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=sdk-cli; cch=a5145;",
        ];
        for h in headers {
            // A block of its own, as Claude Code sends it, and in one string.
            assert_eq!(
                chat(json!([text(h), text("You are Claude Code."), text("Be brief.")]), "Hi"),
                without
            );
            assert_eq!(chat(json!(format!("{h}\nYou are Claude Code.\nBe brief.")), "Hi"), without);
            // Nothing else: no system message.
            assert_eq!(chat(json!([text(h)]), "Hi"), [("user".to_string(), "Hi".to_string())]);
            // Later in the instructions, or from the user, it is text.
            let later = chat(json!([text("Explain this line:"), text(h)]), h);
            assert_eq!(later[0].1, format!("Explain this line:\n{h}"));
            assert_eq!(later[1].1, h);
        }
        for kept in [
            "x-anthropic-billing-header",
            "x-anthropic-billing-header: what is it for?",
            "x-anthropic-billing-header: cc_version=2.1.358; is the line to explain;",
            "x-anthropic-billing-header: cc_version=2.1.358; cc_entrypoint=cli; You are Claude Code.",
            "The x-anthropic-billing-header: cc_version=2.1.358; line changes.",
        ] {
            assert_eq!(chat(json!(kept), "Hi")[0].1, kept);
            assert_eq!(
                chat(json!([text(kept), text("Be brief.")]), "Hi")[0].1,
                format!("{kept}\nBe brief.")
            );
        }
    }

    #[test]
    fn xing_calls_parse_with_schema_typed_values() {
        // The exact text Xing produced in the agent eval (now with the control-token tags kept).
        let raw = "I will look.<tool_call>bash<param_key>command</param_key><param_value>ls -la</param_value><param_key>timeout</param_key><param_value>10</param_value></tool_call>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::Xing, &bash_tool());
        assert_eq!(clean, "I will look.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        // `command` is a string even when it looks like a number; `timeout` is a number.
        assert_eq!(calls[0].arguments, json!({"command": "ls -la", "timeout": 10}));
        let (_, calls) = parse_tool_calls(
            "<tool_call>bash<param_key>command</param_key><param_value>123</param_value></tool_call>",
            "call_",
            ToolDialect::Xing,
            &bash_tool(),
        );
        assert_eq!(calls[0].arguments, json!({"command": "123"}));
        // Two calls in a row; arguments of a tool with no schema fall back to JSON-or-string.
        let two = "<tool_call>a<param_key>x</param_key><param_value>[1, 2]</param_value></tool_call><tool_call>b</tool_call>";
        let (_, calls) = parse_tool_calls(two, "call_", ToolDialect::Xing, &[]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments, json!({"x": [1, 2]}));
        assert_eq!(calls[1].arguments, json!({}));
        // The arguments as JSON right after the name (IQ3 file, 2026-12-28).
        let (_, calls) = parse_tool_calls(
            "<tool_call>bash{\"command\": \"ls {a,b}\"}</tool_call>",
            "call_",
            ToolDialect::Xing,
            &bash_tool(),
        );
        assert_eq!(
            (calls[0].name.as_str(), &calls[0].arguments),
            ("bash", &json!({"command": "ls {a,b}"}))
        );
        let cut = "<tool_call>bash{\"command\": </tool_call>";
        assert!(parse_tool_calls(cut, "call_", ToolDialect::Xing, &bash_tool()).1.is_empty());
        // A broken body stays text.
        let bad = "<tool_call>bash<param_key>command</param_key><param_value>ls</tool_call>";
        let (clean, calls) = parse_tool_calls(bad, "call_", ToolDialect::Xing, &bash_tool());
        assert!(calls.is_empty());
        assert_eq!(clean, bad);
    }

    #[test]
    fn json_repair_fixes_the_slips_seen_in_agent_runs() {
        // RVN closed the `edits` object but never the array.
        let broken = r#"{"name":"edit","arguments":{"path":"a.py","edits":[{"oldText":"x","newText":"y"}}"#;
        assert!(serde_json::from_str::<Value>(broken).is_err());
        let (clean, calls) = parse_tool_calls(&format!("<tool_call>{broken}</tool_call>"), "call_", ToolDialect::Hermes, &[]);
        assert!(clean.is_empty());
        assert_eq!(calls[0].name, "edit");
        assert_eq!(calls[0].arguments["edits"][0]["newText"], "y");
        // A forgotten comma between two members, a missing final brace, numbers stay whole.
        let fixed = repair_json(r#"{"a": 12 "b": [1, 22] "c": "s""#).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&fixed).unwrap(),
            json!({"a": 12, "b": [1, 22], "c": "s"})
        );
        // Valid JSON is unchanged in meaning; text that ends inside a string is not repaired.
        assert_eq!(
            serde_json::from_str::<Value>(&repair_json(r#"{"k": "v\"q"}"#).unwrap()).unwrap(),
            json!({"k": "v\"q"})
        );
        assert!(repair_json(r#"{"k": "unterminated"#).is_none());
        // Something that is not a call stays text.
        let (clean, calls) = parse_tool_calls("<tool_call>just words</tool_call>", "call_", ToolDialect::Hermes, &[]);
        assert!(calls.is_empty());
        assert_eq!(clean, "<tool_call>just words</tool_call>");
    }

    #[test]
    fn xing_history_is_structured_and_renders_natively() {
        let oa = extract_openai_tools(&[
            json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
        ]);
        let msgs = openai_to_chat(
            &[
                json!({ "role": "user", "content": "list files" }),
                json!({"role": "assistant", "content": "", "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" } }]}),
                json!({ "role": "tool", "tool_call_id": "c1", "content": "a.py" }),
            ],
            &oa,
            ToolDialect::Xing,
        );
        // system (tools block), user, assistant with a structured call, tool result named after its call
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].content.contains("<param_key>"));
        assert_eq!(msgs[2].tool_calls[0].name, "bash");
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_name.as_deref(), Some("bash"));
        let prompt = ocak_tok::template::render(TemplateFamily::Xing, &msgs, true, true);
        assert!(
            prompt.contains("<_bot></think>") || prompt.contains("<_bot><think>\n\n</think>"),
            "{prompt}"
        );
        assert!(prompt.contains("<tool_call>\u{E000}bash\u{E001}<param_key>\u{E000}command\u{E001}</param_key><param_value>\u{E000}ls\u{E001}</param_value></tool_call><_end>\n"), "{prompt}");
        assert!(
            prompt.contains("<_observation><tool_response>\u{E000}a.py\u{E001}</tool_response><_bot>"),
            "{prompt}"
        );
    }

    #[test]
    fn a_call_wrapped_twice_still_parses() {
        let raw = "<tool_call> <tool_call> {\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}} </tool_call> </tool_call>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::Hermes, &[]);
        assert!(clean.is_empty(), "{clean:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"command": "ls"}));
        // Two separate calls are not merged.
        let two = "<tool_call>{\"name\": \"a\"}</tool_call><tool_call>{\"name\": \"b\"}</tool_call>";
        assert_eq!(parse_tool_calls(two, "call_", ToolDialect::Hermes, &[]).1.len(), 2);
    }

    #[test]
    fn inkling_calls_parse_and_history_renders_natively() {
        // What the splitter leaves in the content for a call (see reasoning.rs).
        let content = "Checking.\nbash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\",\"timeout\":10}}";
        let (clean, calls) = parse_tool_calls(content, "call_", ToolDialect::Inkling, &[]);
        assert_eq!(clean, "Checking.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments, json!({"command": "ls -la", "timeout": 10}));
        // A call whose JSON lost its last brace still parses; two calls in a row both do.
        let two = "\na<|content_invoke_tool_json|>{\"name\":\"a\",\"args\":{\"x\":1}}\nb<|content_invoke_tool_json|>{\"name\":\"b\",\"args\":{\"y\":[1,2]}";
        let (clean, calls) = parse_tool_calls(two, "call_", ToolDialect::Inkling, &[]);
        assert_eq!((clean.as_str(), calls.len()), ("", 2));
        assert_eq!(calls[1].arguments, json!({"y": [1, 2]}));
        // The name from the header is used when the JSON has none; garbage stays text.
        let (_, calls) = parse_tool_calls(
            "\nbash<|content_invoke_tool_json|>{\"args\":{}}",
            "call_",
            ToolDialect::Inkling,
            &[],
        );
        assert_eq!(calls[0].name, "bash");
        let junk = "\nbash<|content_invoke_tool_json|>not json";
        assert!(parse_tool_calls(junk, "call_", ToolDialect::Inkling, &[]).1.is_empty());

        let oa = extract_openai_tools(&[
            json!({"type": "function", "function": {"name": "bash", "description": "run", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
        ]);
        let msgs = openai_to_chat(
            &[
                json!({ "role": "user", "content": "list files" }),
                json!({"role": "assistant", "content": "", "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "bash", "arguments": "{\"timeout\":5,\"command\":\"ls\"}" } }]}),
                json!({ "role": "tool", "tool_call_id": "c1", "content": "a.py" }),
            ],
            &oa,
            ToolDialect::Inkling,
        );
        assert_eq!(msgs[0].role, "tool_declare");
        assert!(msgs[0].content.starts_with(r#"[{"description":"run","name":"bash","parameters":{"properties":{"command":{"type":"string"}},"type":"object"},"type":"function"}]"#), "{}", msgs[0].content);
        let prompt = ocak_tok::template::render(TemplateFamily::Inkling, &msgs, true, true);
        assert!(prompt.starts_with("<|message_system|>tool_declare<|content_xml|>"), "{prompt}");
        // The model's template writes name first and sorts only the argument keys; the call is its own message.
        assert!(prompt.contains("<|message_model|>\u{E000}bash\u{E001}<|content_invoke_tool_json|>\u{E000}{\"name\":\"bash\",\"args\":{\"command\":\"ls\",\"timeout\":5}}\u{E001}<|end_message|><|content_model_end_sampling|>"), "{prompt}");
        assert!(
            prompt.contains("<|message_tool|>\u{E000}bash\u{E001}<|content_text|>\u{E000}a.py\u{E001}<|end_message|>"),
            "{prompt}"
        );
    }

    #[test]
    fn gemma_calls_parse_the_models_argument_syntax() {
        let call = "call:edit{path:<|\"|>a.py<|\"|>,edits:[{newText:<|\"|>x = {1}\nreturn 2<|\"|>,oldText:<|\"|>x<|\"|>}],replace_all:true,count:3,note:null}";
        let raw = format!("Sure.<|tool_call>{call}<tool_call|>");
        let (clean, calls) = parse_tool_calls(&raw, "call_", ToolDialect::Gemma4, &[]);
        assert_eq!(clean, "Sure.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "edit");
        assert_eq!(
            calls[0].arguments,
            json!({"path": "a.py", "edits": [{"newText": "x = {1}\nreturn 2", "oldText": "x"}], "replace_all": true, "count": 3, "note": null})
        );
        // No arguments, quoted keys, and two calls back to back.
        let two = "<|tool_call>call:ls{}<tool_call|><|tool_call>call:cat{<|\"|>file<|\"|>:<|\"|>b<|\"|>}<tool_call|>";
        let (clean, calls) = parse_tool_calls(two, "call_", ToolDialect::Gemma4, &[]);
        assert_eq!((clean.as_str(), calls.len()), ("", 2));
        assert_eq!(calls[0].arguments, json!({}));
        assert_eq!(calls[1].arguments, json!({"file": "b"}));
        // What the model wrote when it was prompted in the wrong layout stays text.
        let bad = "<|tool_call>call:tool_call:bash:{\"command\":\"ls\"}<tool_call|>";
        assert!(parse_tool_calls(bad, "call_", ToolDialect::Gemma4, &[]).1.is_empty());
        // The stream gate stops at the opening tag and holds back a partial one.
        let mut g = ToolCallGate::new(true, ToolDialect::Gemma4, false);
        let mut out = String::new();
        for p in ["Let me look. <|tool", "_call>call:ls{}", "<tool_call|>"] {
            out.push_str(&g.push(p));
        }
        out.push_str(&g.flush());
        assert_eq!(out, "Let me look. ");
    }

    #[test]
    fn qwen_xml_calls_parse_canonical_and_deviating_forms() {
        let tools = bash_tool();
        // The template's layout (multi-line values keep their inner newlines).
        let canon = "I'll check.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\nwc -l *.py\n</parameter>\n<parameter=timeout>\n10\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_tool_calls(canon, "call_", ToolDialect::QwenXml, &tools);
        assert_eq!(clean, "I'll check.");
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments, json!({"command": "ls -la\nwc -l *.py", "timeout": 10}));
        // What RVN actually produced: the tag named after the parameter.
        let rvn = "<tool_call> <function=bash> <command> pwd && ls -la</command> </function> </tool_call>";
        let (clean, calls) = parse_tool_calls(rvn, "call_", ToolDialect::QwenXml, &tools);
        assert!(clean.is_empty(), "{clean:?}");
        assert_eq!(calls[0].arguments, json!({"command": "pwd && ls -la"}));
        // A string parameter that looks like a number stays a string; a model answering in JSON works too.
        let num = "<tool_call>\n<function=bash>\n<parameter=command>\n123\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            parse_tool_calls(num, "call_", ToolDialect::QwenXml, &tools).1[0].arguments,
            json!({"command": "123"})
        );
        let js = "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>";
        assert_eq!(
            parse_tool_calls(js, "call_", ToolDialect::QwenXml, &tools).1[0].arguments,
            json!({"command": "ls"})
        );
        // Not a function block at all: stays text.
        let junk = "<tool_call>just words</tool_call>";
        assert!(parse_tool_calls(junk, "call_", ToolDialect::QwenXml, &tools).1.is_empty());
    }

    #[test]
    fn qwen_xml_history_and_tools_block_use_the_models_layout() {
        let oa = extract_openai_tools(&[
            json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
        ]);
        let msgs = openai_to_chat(
            &[
                json!({ "role": "user", "content": "list files" }),
                json!({"role": "assistant", "content": "On it.", "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" } }]}),
                json!({ "role": "tool", "tool_call_id": "c1", "content": "a.py" }),
            ],
            &oa,
            ToolDialect::QwenXml,
        );
        assert_eq!(msgs[0].role, "system");
        assert!(
            msgs[0]
                .content
                .starts_with("# Tools\n\nYou have access to the following functions:\n\n<tools>\n"),
            "{}",
            msgs[0].content
        );
        assert!(msgs[0].content.contains("<function=example_function_name>"));
        assert!(msgs[2].tool_calls.is_empty(), "text dialect keeps the call in the content");
        let plain = |i: usize| crate::vision::plain_tool_tags(&msgs[i].content);
        assert!(
            plain(2).contains("On it.<tool_call>")
                || plain(2).contains("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"),
            "{}",
            plain(2)
        );
        assert!(plain(3).contains("<tool_response>\na.py\n</tool_response>"));
    }

    /// With a real tokenizer, the server's tool tags in the rendered history are single added tokens, while the same
    /// text written by the client stays text. Skips without the model.
    #[test]
    fn tool_tags_in_history_tokenize_as_added_tokens() {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = format!("{home}/models/Qwen3-1.7B-Q4_K_M.gguf");
        let Ok(gf) = ocak_gguf::GgufFile::open(&path) else {
            eprintln!("skipping: {path} not found");
            return;
        };
        let tok = ocak_tok::Tokenizer::from_gguf(&gf).unwrap();
        let (Some(tc), Some(tr)) = (tok.token_id("<tool_call>"), tok.token_id("<tool_response>")) else {
            panic!("Qwen3 has <tool_call> / <tool_response> tokens");
        };
        let tools = extract_openai_tools(&[
            json!({ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object" } } }),
        ]);
        let msgs = openai_to_chat(
            &[
                json!({ "role": "user", "content": "weather? <tool_call> literal" }),
                json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "get_weather", "arguments": "{}" } }] }),
                json!({ "role": "tool", "tool_call_id": "c1", "content": "22C" }),
            ],
            &tools,
            ToolDialect::Hermes,
        );
        let prompt = ocak_tok::template::render(ocak_tok::TemplateFamily::ChatMl, &msgs, true, true);
        let ids = tok.encode(&crate::vision::splice_tool_tags(&prompt), false, true);
        let n_tc = ids.iter().filter(|&&t| t == tc).count();
        // The format instructions name <tool_call> twice in the system block, the history call once; the client's
        // literal "<tool_call>" in the user message must not become the token.
        assert_eq!(n_tc, 3, "<tool_call> tokens in the prompt");
        assert_eq!(ids.iter().filter(|&&t| t == tr).count(), 1);
    }

    /// The Qwen3.5 history (agent loop: question, call, two results, call, result) renders exactly as the model's own
    /// template renders it. Skips without the model.
    #[test]
    fn qwen35_history_matches_the_models_template() {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = format!("{home}/models/Qwen3.5-4B-Q4_K_M.gguf");
        let Ok(gf) = ocak_gguf::GgufFile::open(&path) else {
            eprintln!("skipping: {path} not found");
            return;
        };
        let tok = ocak_tok::Tokenizer::from_gguf(&gf).unwrap();
        let src = tok.chat_template().unwrap().to_string();
        let calls =
            |id: &str, name: &str, args: &str| json!([{ "id": id, "type": "function", "function": { "name": name, "arguments": args } }]);
        let msgs = vec![
            json!({ "role": "system", "content": "You are helpful." }),
            json!({ "role": "user", "content": "Earlier question." }),
            json!({ "role": "assistant", "content": "Earlier answer." }),
            json!({ "role": "user", "content": "What is in the repo and the weather?" }),
            json!({ "role": "assistant", "content": "Let me look.", "tool_calls": [
                { "id": "a", "type": "function", "function": { "name": "bash", "arguments": "{\"command\": \"ls\"}" } },
                { "id": "b", "type": "function", "function": { "name": "weather", "arguments": "{\"city\": \"Istanbul\"}" } }
            ] }),
            json!({ "role": "tool", "tool_call_id": "a", "content": "a.py" }),
            json!({ "role": "tool", "tool_call_id": "b", "content": "17C" }),
            json!({ "role": "assistant", "content": "", "tool_calls": calls("c", "bash", "{\"command\": \"cat a.py\"}") }),
            json!({ "role": "tool", "tool_call_id": "c", "content": "print(1)" }),
        ];
        let strip = |s: String| -> String {
            s.chars()
                .filter(|&c| c != ocak_tok::tokenizer::LITERAL_OPEN && c != ocak_tok::tokenizer::LITERAL_CLOSE)
                .collect()
        };
        let ours = openai_to_chat(&msgs, &[], ToolDialect::QwenXml);
        let ours = strip(crate::vision::splice_tool_tags(&ocak_tok::template::render(
            ocak_tok::TemplateFamily::ChatMl,
            &ours,
            false,
            true,
        )));
        // The model's template with structured messages (role "tool", tool_calls).
        let structured = openai_to_chat(&msgs, &[], ToolDialect::Qwen4);
        let theirs = strip(
            ocak_tok::template::JinjaTemplate::new(&src, "", "")
                .unwrap()
                .render(&structured, false, true)
                .unwrap(),
        );
        assert_eq!(ours, theirs);
    }

    #[test]
    fn qwen_xml_reply_with_several_or_sloppily_wrapped_blocks() {
        // Two function blocks under one opener, a second opener before the first was closed (Bonsai).
        let raw = "Reading both.\n<tool_call> <function=read> <parameter=path> a.py </parameter> </function> <tool_call> <function=read> <parameter=path> b.py </parameter> </function> </tool_call>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::QwenXml, &[]);
        assert_eq!(clean, "Reading both.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments, json!({"path": "a.py"}));
        assert_eq!(calls[1].arguments, json!({"path": "b.py"}));
        // Properly wrapped consecutive calls, and text after them is kept.
        let two = "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call>\nDone.";
        let (clean, calls) = parse_tool_calls(two, "call_", ToolDialect::QwenXml, &[]);
        assert_eq!((clean.as_str(), calls.len()), ("Done.", 2));
        // An unfinished block at the end of the reply is still parsed when its parameters are complete.
        let cut = "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n";
        assert_eq!(parse_tool_calls(cut, "call_", ToolDialect::QwenXml, &[]).1.len(), 1);
    }

    #[test]
    fn atem_calls_parse_with_schema_types() {
        let tools = vec![ToolDef {
            name: "get_weather".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "object"}}}),
            strict: false,
        }];
        let text =
            "Checking.\n<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">42</atem:parameter>\n\
                    <atem:parameter name=\"days\">3</atem:parameter>\n<atem:parameter name=\"units\">{\"t\": \"c\"}</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        let (clean, calls) = parse_tool_calls(text, "call_", ToolDialect::Atem, &tools);
        assert_eq!(clean, "Checking.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, json!({"city": "42", "days": 3, "units": {"t": "c"}}));
        // An invoke that was cut off is text, not a call.
        let (_, calls) = parse_tool_calls(
            "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"a\">1",
            "call_",
            ToolDialect::Atem,
            &[],
        );
        assert!(calls.is_empty());
        assert_eq!(
            ToolDialect::from_template(Some("x <atem:function_calls> y")),
            Some(ToolDialect::Atem)
        );
    }

    #[test]
    fn zyphra_calls() {
        let text = "I will look.\n\n<zyphra_tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n\
                    </zyphra_tool_call>\n";
        assert_eq!(
            ToolDialect::from_template(Some("truncate_history_thinking .. <tool_call>\n<function=example_function_name>")),
            Some(ToolDialect::Qwen4)
        );
        assert_eq!(
            ToolDialect::from_template(Some("..<zyphra_tool_call>..")),
            Some(ToolDialect::Zyphra)
        );
        let (clean, calls) = parse_tool_calls(text, "call_", ToolDialect::Zyphra, &[]);
        assert_eq!((clean.as_str(), calls.len()), ("I will look.", 1));
        assert_eq!((calls[0].name.as_str(), &calls[0].arguments["command"]), ("bash", &json!("ls -la")));
        let mut gate = ToolCallGate::new(true, ToolDialect::Zyphra, false);
        assert_eq!(gate.push(text), "I will look.\n\n");
    }

    #[test]
    fn gcml_calls_parse_with_their_types() {
        let tools = bash_tool();
        let text = "Ok.\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"bash\">\n<｜GCML｜parameter name=\"command\" string=\"true\">echo \"a < b\"\n1</｜GCML｜parameter>\n<｜GCML｜parameter name=\"n\" string=\"false\">[1, 2]</｜GCML｜parameter>\n</｜GCML｜invoke>\n<｜GCML｜invoke name=\"now\">\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
        let (clean, calls) = parse_tool_calls(text, "call_", ToolDialect::Gcml, &tools);
        assert_eq!(clean, "Ok.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments, json!({"command": "echo \"a < b\"\n1", "n": [1, 2]}));
        assert_eq!((calls[1].name.as_str(), &calls[1].arguments), ("now", &json!({})));
        assert_eq!(ToolDialect::for_model(TemplateFamily::Jinja, "gigachat4"), ToolDialect::Gcml);
    }

    #[test]
    fn code_fences_around_calls_go_away() {
        let call = "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";
        for (text, want) in [
            (format!("```xml\n{call}\n```"), ""),
            (format!("```xml\n{call}\n{call}\n```"), ""),
            (format!("Sure:\n\n```\n{call}"), "Sure:"),
            (format!("```json\n{{}}\n```\n{call}"), "```json\n{}\n```"),
            (format!("```\na\n```\n\n```\nb\n```\n{call}"), "```\na\n```\n\n```\nb\n```"),
        ] {
            let (clean, calls) = parse_tool_calls(&text, "c", ToolDialect::Hermes, &[]);
            assert_eq!((clean.as_str(), calls.is_empty()), (want, false), "{text}");
            // The stream, one character at a time, sends the same text.
            let mut gate = ToolCallGate::new(true, ToolDialect::Hermes, false);
            let mut sent: String = text.chars().map(|ch| gate.push(&ch.to_string())).collect();
            sent += &gate.flush();
            sent += gate.unstreamed(&clean);
            assert_eq!(sent.trim(), want, "{text}");
        }
        // Without a call, an empty fence is the answer.
        assert_eq!(parse_tool_calls("```\n```", "c", ToolDialect::Hermes, &[]).0, "```\n```");
        let lfm3 = "<|im_start|>{{ '<tool_call>\n<function=' }}<additional_tools>";
        assert_eq!(ToolDialect::from_template(Some(lfm3)), Some(ToolDialect::Qwen4));
    }

    #[test]
    fn granite_calls_parse_and_detect() {
        let own = "{%- if tools %}<|start_of_role|>system<|end_of_role|><tool_call></tool_call>{%- endif %}";
        assert_eq!(ToolDialect::from_template(Some(own)), Some(ToolDialect::Granite));
        let raw = "<tool_call>\n{\"name\": \"now\", \"arguments\": {\"zone\": \"UTC\"}}\n</tool_call>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::Granite, &[]);
        assert_eq!((clean.as_str(), calls.len()), ("", 1));
        assert_eq!((calls[0].name.as_str(), &calls[0].arguments), ("now", &json!({"zone": "UTC"})));
    }

    #[test]
    fn harmony_calls_parse_and_detect() {
        let raw = "Checking now.\n<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Istanbul\"}<|call|>";
        let (clean, calls) = parse_tool_calls(raw, "call_", ToolDialect::Harmony, &[]);
        assert_eq!(clean, "Checking now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, json!({"city": "Istanbul"}));

        // Alternate Harmony ordering: `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>`
        let alt = "<|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{\"path\":\"a.rs\"}<|call|>";
        let (clean2, calls2) = parse_tool_calls(alt, "call_", ToolDialect::Harmony, &[]);
        assert_eq!(clean2, "");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "read_file");
        assert_eq!(calls2[0].arguments, json!({"path": "a.rs"}));

        assert_eq!(
            ToolDialect::from_template(Some("<|start|>assistant<|channel|>analysis<|message|>")),
            Some(ToolDialect::Harmony)
        );
        assert_eq!(ToolDialect::for_model(TemplateFamily::Jinja, "gpt-oss"), ToolDialect::Harmony);
    }

    #[test]
    fn strict_tool_schema_enforcement() {
        let raw_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "set_alarm",
                "description": "Set an alarm",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hour": {"type": "integer"},
                        "enabled": {"type": "boolean"}
                    },
                    "required": ["hour", "enabled"],
                    "additionalProperties": false
                }
            }
        })];
        let defs = extract_openai_tools(&raw_tools);
        assert_eq!(defs.len(), 1);
        assert!(defs[0].strict);
        assert!(strict_forced_schema(ToolDialect::Hermes, &ToolChoice::Named("set_alarm".into()), &defs).is_some());
        let raw = "<tool_call>{\"name\":\"set_alarm\",\"arguments\":{\"hour\":\"7\",\"enabled\":\"true\",\"extra\":123}}</tool_call>";
        let (_, calls) = parse_tool_calls(raw, "call_", ToolDialect::Hermes, &defs);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"hour": 7, "enabled": true}));
    }
}

#[cfg(test)]
mod gemma_depth_tests {
    use super::parse_gemma_call;

    #[test]
    fn nested_arguments_have_a_limit() {
        let call = |n: usize| format!("call:f{{a:{}1{}}}", "[".repeat(n), "]".repeat(n));
        assert!(parse_gemma_call(&call(20), "").is_some());
        for n in [100, 200_000] {
            assert!(parse_gemma_call(&call(n), "").is_none());
            assert!(parse_gemma_call(&format!("call:f{}", "{a:".repeat(n)), "").is_none());
        }
    }
}
