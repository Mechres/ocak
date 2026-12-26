//! A single user message in a model's own chat format, for `ocak run`: the same prompt and the same split of reasoning
//! and answer as a chat request without tools or images.
use crate::reasoning::StreamReasoningSplitter;
use crate::tools::ToolDialect;
use ocak_tok::{ChatMessage, TemplateFamily, Tokenizer};

pub struct ChatPrompt {
    pub prompt: String,
    /// Splits the reply into (reasoning, answer).
    pub splitter: StreamReasoningSplitter,
}

/// `None` when the model has no chat template (base models): it takes the text as is.
pub fn chat_prompt(tok: &Tokenizer, arch: &str, user: &str, think: bool) -> Option<ChatPrompt> {
    tok.chat_template()?;
    let (fam, jinja) = crate::state::resolve_for(tok);
    let dialect = ToolDialect::from_template(tok.chat_template()).unwrap_or_else(|| ToolDialect::for_model(fam, arch));
    let think = think && jinja.as_ref().is_none_or(|j| j.thinks_by_default()) || crate::tools::always_thinks(arch);
    let msgs = [ChatMessage::new("user", user)];
    let effort = (!think).then_some("off");
    let mut prompt = ocak_tok::template::render_resolved_effort(fam, jinja.as_deref(), &msgs, true, think, effort);
    // As in the chat route: a template that thinks only on request (Qwen3.5) gets its block opened.
    let think_opened = think && fam == TemplateFamily::ChatMl && ocak_tok::template::opens_think_on_request(tok.chat_template());
    if think_opened {
        prompt.push_str("<think>\n");
    }
    let end = prompt.trim_end();
    let message_opened = end.ends_with("<|message|>");
    let jinja_opened = fam == TemplateFamily::Jinja && (end.ends_with("<think>") || end.ends_with("<|channel>thought"));
    let splitter = match dialect {
        ToolDialect::Atem => StreamReasoningSplitter::new_muse(message_opened),
        ToolDialect::Harmony => StreamReasoningSplitter::new_harmony(message_opened),
        _ => StreamReasoningSplitter::new((fam == TemplateFamily::Xing && think) || think_opened || jinja_opened),
    };
    Some(ChatPrompt { prompt, splitter })
}
