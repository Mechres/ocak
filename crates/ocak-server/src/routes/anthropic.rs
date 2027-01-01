//! Anthropic-compatible messages and token counting.
use crate::*;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ocak_engine::{FinishReason, GenRequest, ThinkingCfg};
use ocak_gguf::catalog::CatalogEntry;
use ocak_tok::template::ChatMessage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

/// Anthropic Messages API (`/v1/messages`) with streaming SSE + tool_use for Claude Code compatibility.
#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicReq {
    pub(crate) model: String,
    #[serde(default = "def_max_tok")]
    pub(crate) max_tokens: usize,
    pub(crate) system: Option<Value>,
    pub(crate) messages: Vec<Value>,
    #[serde(default)]
    pub(crate) stream: bool,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) stop_sequences: Vec<String>,
    #[serde(default)]
    pub(crate) tools: Vec<Value>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) thinking: Option<Value>,
}

fn invalid_request(message: impl std::fmt::Display) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": message.to_string() } })),
    )
        .into_response()
}

fn prepare_tools(req: &AnthropicReq) -> Result<(tools::ToolChoice, Vec<tools::ToolDef>), String> {
    let choice = tools::ToolChoice::parse(req.tool_choice.as_ref())?;
    let all_tools = tools::extract_anthropic_tools(&req.tools);
    choice.validate(&all_tools)?;
    let tool_defs = choice.filter(all_tools);
    Ok((choice, tool_defs))
}

pub(crate) fn anthropic_to_chat(
    req: &AnthropicReq,
    dialect: tools::ToolDialect,
    choice: &tools::ToolChoice,
    tool_defs: &[tools::ToolDef],
) -> Vec<ChatMessage> {
    let mut msgs = tools::anthropic_messages_to_chat(req.system.as_ref(), &req.messages, tool_defs, dialect);
    choice.instruct(&mut msgs, tool_defs);
    msgs
}

/// A request as the text that the model reads.
struct Rendered {
    prompt: String,
    /// The start of a forced call, which `prompt` ends with.
    call_prefix: String,
    started_in_think: bool,
    /// Muse Glimmer and OpenAI Harmony (gpt-oss): the reply is a series of messages; whether the prompt opened one.
    muse_opened: Option<bool>,
    harmony_opened: Option<bool>,
    n_image_markers: usize,
}

fn render(
    st: &AppState,
    entry: &CatalogEntry,
    fam: ocak_tok::TemplateFamily,
    req: &AnthropicReq,
    tool_choice: &tools::ToolChoice,
    tool_defs: &[tools::ToolDef],
    vision_model: bool,
) -> Rendered {
    let dialect = st.tool_dialect_for(&entry.id, fam, &entry.arch);
    let has_tools = !tool_defs.is_empty();
    let enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .map(|t| t != "disabled")
        .unwrap_or_else(|| st.thinks_by_default(&entry.id));
    let chat_msgs = anthropic_to_chat(req, dialect, tool_choice, tool_defs);
    // A template that only thinks when asked (Qwen3.5) gets its reasoning block opened whenever thinking is on (the
    // default; same rule as /v1/chat/completions), except when a forced call must be prefilled at the reply's start.
    let think_on_request = fam == ocak_tok::TemplateFamily::ChatMl && st.template_opens_think(&entry.id);
    let forced_call = has_tools && tool_choice.prefill_for(dialect).is_some();
    let enable_thinking = enable_thinking && !(forced_call && think_on_request) || tools::always_thinks(&entry.arch);
    let think_opened = enable_thinking && think_on_request;
    let mut prompt = st.render_prompt(&entry.id, fam, &chat_msgs, enable_thinking);
    prompt = crate::vision::splice_tool_tags(&prompt);
    // A template that ends the prompt inside an open reasoning block: `<think>` (DeepSeek-R1 distills) or
    // Gemma 4's `<|channel>thought` (after a tool result with thinking on).
    let jinja_opened = fam == ocak_tok::TemplateFamily::Jinja
        && (prompt.trim_end().ends_with("<think>") || prompt.trim_end().ends_with("<|channel>thought"));
    let started_in_think = (fam == ocak_tok::TemplateFamily::Xing && enable_thinking) || think_opened || jinja_opened;
    let muse_opened = (dialect == tools::ToolDialect::Atem).then(|| prompt.trim_end().ends_with("<|message|>"));
    let harmony_opened = (dialect == tools::ToolDialect::Harmony).then(|| prompt.trim_end().ends_with("<|message|>"));
    // Image markers counted as placeholders (one per image part), before they become marker text: a client's literal
    // "<|image_pad|>" is fenced text, not a marker, and must not fail the count.
    let n_image_markers = crate::vision::count_placeholders(&prompt);
    if vision_model {
        prompt = crate::vision::splice_markers(&prompt, st.marker_arch(entry));
    }
    if think_opened {
        prompt.push_str("<think>\n");
    }
    // Forced tool_choice: prefill the reply with the open call when it starts with the answer.
    let call_prefix = if has_tools && !started_in_think {
        tool_choice.prefill_for(dialect).unwrap_or_default()
    } else {
        String::new()
    };
    prompt.push_str(&call_prefix);
    Rendered {
        prompt,
        call_prefix,
        started_in_think,
        muse_opened,
        harmony_opened,
        n_image_markers,
    }
}

pub(crate) async fn anthropic_messages(
    State(st): State<Arc<AppState>>,
    crate::body::Body(mut req): crate::body::Body<AnthropicReq>,
) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let images_ok = crate::documents::takes_images(&st, &req.model);
    if let Err(e) = crate::documents::expand_documents_async(&mut req.messages, images_ok).await {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": e } })),
        )
            .into_response();
    }
    let Some(entry) = st.find_model(&req.model) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "type": "error", "error": { "type": "not_found_error", "message": "model not found" } })),
        )
            .into_response();
    };
    if let Some(e) = not_a_chat_model(&entry) {
        return invalid_request(e);
    }
    if st.engine_kind(&entry) != "native-vulkan" {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({ "type": "error", "error": { "type": "api_error", "message": "this endpoint needs the native engine; the model is served by a llama-server bridge" } })),
        )
            .into_response();
    }
    if let Err(e) = tools::check_stop_sequences(&req.stop_sequences) {
        return invalid_request(e);
    }
    let (tool_choice, tool_defs) = match prepare_tools(&req) {
        Ok(v) => v,
        Err(e) => return invalid_request(e),
    };
    let has_tools = !tool_defs.is_empty();
    if let Err((code, msg)) = st.check_media(&entry, &req.messages) {
        return (
            code,
            Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": msg } })),
        )
            .into_response();
    }
    let (fam, _multi_slot) = match st.ensure_native(&entry).await {
        Ok(m) => m,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "type": "error", "error": { "type": "api_error", "message": e } })),
            )
                .into_response()
        }
    };
    let images = if super::openai::has_image_parts(&req.messages) {
        // Structured tool dialects render a message's tool results before its text; images follow that order.
        let results_first = st.tool_dialect_for(&entry.id, fam, &entry.arch).structured();
        match st.prepare_images(&entry, &req.messages, results_first).await {
            Ok(v) => v,
            Err((code, msg)) => {
                return (
                    code,
                    Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": msg } })),
                )
                    .into_response()
            }
        }
    } else {
        Vec::new()
    };
    let dialect = st.tool_dialect_for(&entry.id, fam, &entry.arch);
    // `thinking: {"type": "enabled", "budget_tokens": N}` caps the reasoning block.
    let think_budget = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("budget_tokens"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let vision_model = !images.is_empty() || st.takes_media(&entry);
    let Rendered {
        prompt,
        call_prefix,
        started_in_think,
        muse_opened,
        harmony_opened,
        n_image_markers,
    } = render(&st, &entry, fam, &req, &tool_choice, &tool_defs, vision_model);
    let strict_schema = if !call_prefix.is_empty() {
        tools::strict_forced_schema(dialect, &tool_choice, &tool_defs)
    } else {
        None
    };
    let forced_call = if call_prefix.is_empty() {
        tool_choice.forced_call(dialect, &tool_defs)
    } else {
        None
    };
    let internal_stop = tools::forced_call_stop(dialect, &call_prefix, &req.stop_sequences);
    // From here on the prefill is reply text: it is prepended to the generated text before parsing.
    let call_prefix = tools::prefill_text(&call_prefix);
    // Count the prompt up front: `message_start` must carry the real input size (Claude Code uses
    // it to decide when to compact), and a prompt that does not fit must be rejected with the
    // standard "prompt is too long" error rather than silently trimmed (which would drop the
    // system prompt / tool definitions).
    if vision_model && n_image_markers != images.len() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": "the number of media markers does not match the number of images and audio clips" } })),
        )
            .into_response();
    }
    // Every image marker expands to one token per image patch.
    let image_extra: usize = images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
    let input_tokens = cached_token_count(entry.path.clone(), prompt.clone(), true)
        .await
        .map(|n| n + image_extra);
    let max_ctx = st.max_ctx_of(&entry.id);
    if let Some(n) = input_tokens {
        if max_ctx > 0 && n >= max_ctx {
            let msg = format!("prompt is too long: {n} tokens > {} maximum", max_ctx - 1);
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": msg } })),
            )
                .into_response();
        }
    }
    let input_tokens = input_tokens.unwrap_or(0);
    // A forced call begins in the prompt or under a grammar.
    let call_tokens = st
        .call_tokens_for(&entry.id, dialect)
        .filter(|_| has_tools && call_prefix.is_empty() && forced_call.is_none());
    let marked = call_tokens.is_some();
    let greq = GenRequest {
        prompt: prompt.into(),
        parse_special: true,
        max_tokens: req.max_tokens,
        sampler: preset_sampler(&st, &entry.id, req.temperature, req.top_p, req.top_k),
        stop: req
            .stop_sequences
            .iter()
            .cloned()
            .chain(internal_stop.map(str::to_string))
            .collect(),
        json_mode: strict_schema.is_some(),
        json_schema: strict_schema,
        forced_call,
        logprobs: None,
        thinking: think_budget
            .filter(|_| tools::reasoning_limit_applies(dialect, has_tools))
            .map(|m| ThinkingCfg { max_tokens: m }),
        images,
        hiddens: None,
        call_tokens,
    };
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    // Opaque `signature` for thinking blocks: clients echo it back unchanged; ocak never needs
    // to verify it (prior-turn thinking is dropped from the prompt).
    let signature = format!("ocak-{}", Uuid::new_v4().simple());
    let model_id = entry.id.clone();

    if req.stream {
        let (tok_tx, mut tok_rx) = mpsc::channel::<String>(batch::TOKEN_CHANNEL_CAP);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        st.batcher.submit(
            Arc::clone(&st),
            batch::BatchJob {
                model_id: model_id.clone(),
                greq,
                token_tx: Some(tok_tx),
                lp_tx: None,
                done_tx,
            },
        );
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(256);
        tokio::spawn(async move {
            let start = json!({
                "type": "message_start",
                "message": { "id": msg_id, "type": "message", "role": "assistant", "content": [], "model": model_id, "stop_reason": null, "usage": { "input_tokens": input_tokens, "output_tokens": 0 } }
            });
            if tx
                .send(Ok(Event::default().event("message_start").data(start.to_string())))
                .await
                .is_err()
            {
                return;
            }
            let mut splitter = match (muse_opened, harmony_opened) {
                (Some(opened), _) => reasoning::StreamReasoningSplitter::new_muse(opened),
                (_, Some(opened)) => reasoning::StreamReasoningSplitter::new_harmony(opened),
                (None, None) => reasoning::StreamReasoningSplitter::new(started_in_think),
            };
            let mut gate = if call_prefix.is_empty() {
                tools::ToolCallGate::new(has_tools, dialect, marked)
            } else {
                tools::ToolCallGate::in_call()
            };
            let mut cur_block_idx = 0usize;
            let mut cur_block_kind: Option<&'static str> = None;
            loop {
                // Watch the client too (a tool call is buffered, so a send error alone would not
                // reveal a disconnect). Returning drops `tok_rx`, which makes the batcher's next
                // send fail and cancels the generation.
                let piece = tokio::select! {
                    p = tok_rx.recv() => match p { Some(p) => p, None => break },
                    _ = tx.closed() => return,
                };
                if piece.is_empty() {
                    continue;
                }
                let (r_delta, c_delta) = splitter.push(&piece);
                let r_delta = tools::plain(&r_delta);
                // With tools, text streams up to a `<tool_call>` tag; calls are parsed at the end.
                let c_delta = gate.push(&c_delta);
                if !r_delta.is_empty() {
                    if cur_block_kind != Some("thinking") {
                        if cur_block_kind.is_some() {
                            if tx
                                .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(cur_block_idx))))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            cur_block_idx += 1;
                        }
                        let blk = sse_block_start(cur_block_idx, "thinking");
                        if tx.send(Ok(Event::default().event("content_block_start").data(blk))).await.is_err() {
                            return;
                        }
                        cur_block_kind = Some("thinking");
                    }
                    let d = sse_block_delta(cur_block_idx, true, &r_delta);
                    if tx.send(Ok(Event::default().event("content_block_delta").data(d))).await.is_err() {
                        return;
                    }
                }
                if !c_delta.is_empty() {
                    if cur_block_kind != Some("text") {
                        if cur_block_kind.is_some() {
                            if cur_block_kind == Some("thinking")
                                && tx
                                    .send(Ok(Event::default()
                                        .event("content_block_delta")
                                        .data(sse_signature(cur_block_idx, &signature))))
                                    .await
                                    .is_err()
                            {
                                return;
                            }
                            if tx
                                .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(cur_block_idx))))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            cur_block_idx += 1;
                        }
                        let blk = sse_block_start(cur_block_idx, "text");
                        if tx.send(Ok(Event::default().event("content_block_start").data(blk))).await.is_err() {
                            return;
                        }
                        cur_block_kind = Some("text");
                    }
                    let d = sse_block_delta(cur_block_idx, false, &c_delta);
                    if tx.send(Ok(Event::default().event("content_block_delta").data(d))).await.is_err() {
                        return;
                    }
                }
            }
            let done = tokio::select! {
                d = done_rx => d,
                _ = tx.closed() => return,
            };
            match done {
                Ok(Ok(gr)) if gr.finish_reason == FinishReason::Cancelled => {
                    // Cancelled while the client is still connected (token channel overflow or
                    // shutdown): an error event, not a normal end_turn for a cut-off reply.
                    let err = json!({ "type": "error", "error": { "type": "api_error", "message": "generation was cancelled before it finished" } });
                    let _ = tx.send(Ok(Event::default().event("error").data(err.to_string()))).await;
                }
                Ok(Ok(mut gr)) => {
                    tools::finish_forced_call(&mut gr, internal_stop);
                    let mut stop_reason = match gr.finish_reason {
                        FinishReason::Length => "max_tokens",
                        _ if gr.stop_sequence.is_some() => "stop_sequence",
                        _ => "end_turn",
                    };
                    let (r_tail, c_tail) = splitter.flush();
                    let r_tail = tools::plain(&r_tail);
                    let mut c_tail = gate.push(&c_tail);
                    c_tail.push_str(&gate.flush());
                    if !r_tail.is_empty() {
                        if cur_block_kind != Some("thinking") {
                            if cur_block_kind.is_some() {
                                let _ = tx
                                    .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(cur_block_idx))))
                                    .await;
                                cur_block_idx += 1;
                            }
                            let blk = sse_block_start(cur_block_idx, "thinking");
                            let _ = tx.send(Ok(Event::default().event("content_block_start").data(blk))).await;
                            cur_block_kind = Some("thinking");
                        }
                        let d = sse_block_delta(cur_block_idx, true, &r_tail);
                        let _ = tx.send(Ok(Event::default().event("content_block_delta").data(d))).await;
                    }
                    if !c_tail.is_empty() {
                        if cur_block_kind != Some("text") {
                            if cur_block_kind.is_some() {
                                if cur_block_kind == Some("thinking") {
                                    let _ = tx
                                        .send(Ok(Event::default()
                                            .event("content_block_delta")
                                            .data(sse_signature(cur_block_idx, &signature))))
                                        .await;
                                }
                                let _ = tx
                                    .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(cur_block_idx))))
                                    .await;
                                cur_block_idx += 1;
                            }
                            let blk = sse_block_start(cur_block_idx, "text");
                            let _ = tx.send(Ok(Event::default().event("content_block_start").data(blk))).await;
                            cur_block_kind = Some("text");
                        }
                        let d = sse_block_delta(cur_block_idx, false, &c_tail);
                        let _ = tx.send(Ok(Event::default().event("content_block_delta").data(d))).await;
                    }
                    if cur_block_kind.is_some() {
                        if cur_block_kind == Some("thinking") {
                            let _ = tx
                                .send(Ok(Event::default()
                                    .event("content_block_delta")
                                    .data(sse_signature(cur_block_idx, &signature))))
                                .await;
                        }
                        let _ = tx
                            .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(cur_block_idx))))
                            .await;
                    }
                    if has_tools {
                        let (_, answer) = reasoning::split_reasoning(&format!("{call_prefix}{}", gr.text), started_in_think);
                        let (clean, calls) = tools::parse_reply_calls(&answer, marked, "toolu_", dialect, &tool_defs, gr.finish_reason);
                        let mut idx = if cur_block_kind.is_some() { cur_block_idx + 1 } else { 0 };
                        // Text after the calls (or a malformed call kept as text) was not streamed.
                        let rest = gate.unstreamed(&clean);
                        if !rest.is_empty() || (calls.is_empty() && cur_block_kind.is_none()) {
                            let blk = sse_block_start(idx, "text");
                            let _ = tx.send(Ok(Event::default().event("content_block_start").data(blk))).await;
                            if !rest.is_empty() {
                                let d = sse_block_delta(idx, false, rest);
                                let _ = tx.send(Ok(Event::default().event("content_block_delta").data(d))).await;
                            }
                            let _ = tx
                                .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(idx))))
                                .await;
                            idx += 1;
                        }
                        if !calls.is_empty() {
                            stop_reason = "tool_use";
                            for tc in &calls {
                                let blk = json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "tool_use", "id": tc.id, "name": tc.name, "input": {} }
                                });
                                let _ = tx
                                    .send(Ok(Event::default().event("content_block_start").data(blk.to_string())))
                                    .await;
                                let d = json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": { "type": "input_json_delta", "partial_json": tc.arguments.to_string() }
                                });
                                let _ = tx.send(Ok(Event::default().event("content_block_delta").data(d.to_string()))).await;
                                let _ = tx
                                    .send(Ok(Event::default().event("content_block_stop").data(sse_block_stop(idx))))
                                    .await;
                                idx += 1;
                            }
                        }
                    }
                    let cache_read = gr.timings.cache_n.min(gr.timings.prompt_n);
                    let uncached_in = gr.timings.prompt_n - cache_read;
                    let md = json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": stop_reason, "stop_sequence": gr.stop_sequence },
                        "usage": {
                            "input_tokens": uncached_in,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": cache_read,
                            "output_tokens": gr.timings.predicted_n
                        }
                    });
                    let _ = tx.send(Ok(Event::default().event("message_delta").data(md.to_string()))).await;
                    let _ = tx
                        .send(Ok(Event::default()
                            .event("message_stop")
                            .data(json!({ "type": "message_stop" }).to_string())))
                        .await;
                }
                Ok(Err(e)) => {
                    let err = json!({ "type": "error", "error": { "type": "api_error", "message": e } });
                    let _ = tx.send(Ok(Event::default().event("error").data(err.to_string()))).await;
                }
                Err(e) => {
                    let err = json!({ "type": "error", "error": { "type": "api_error", "message": e.to_string() } });
                    let _ = tx.send(Ok(Event::default().event("error").data(err.to_string()))).await;
                }
            }
        });
        return Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response();
    }

    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    st.batcher.submit(
        Arc::clone(&st),
        batch::BatchJob {
            model_id: model_id.clone(),
            greq,
            token_tx: None,
            lp_tx: None,
            done_tx,
        },
    );
    match done_rx.await {
        Ok(Ok(mut gr)) => {
            tools::finish_forced_call(&mut gr, internal_stop);
            let default_stop = match gr.finish_reason {
                FinishReason::Length => "max_tokens",
                _ if gr.stop_sequence.is_some() => "stop_sequence",
                _ => "end_turn",
            };
            let (r_opt, answer) = reasoning::split_reasoning(&format!("{call_prefix}{}", gr.text), started_in_think);
            let mut blocks = Vec::new();
            if let Some(r_txt) = r_opt.map(|r| tools::plain(&r)) {
                blocks.push(json!({ "type": "thinking", "thinking": r_txt, "signature": signature }));
            }
            let stop_reason = if has_tools {
                let (clean, calls) = tools::parse_reply_calls(&answer, marked, "toolu_", dialect, &tool_defs, gr.finish_reason);
                if !calls.is_empty() {
                    if !clean.is_empty() {
                        blocks.push(json!({ "type": "text", "text": clean }));
                    }
                    for tc in &calls {
                        blocks.push(json!({ "type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments }));
                    }
                    "tool_use"
                } else {
                    blocks.push(json!({ "type": "text", "text": tools::plain(&answer) }));
                    default_stop
                }
            } else {
                blocks.push(json!({ "type": "text", "text": answer }));
                default_stop
            };
            let content = blocks;
            let cache_read = gr.timings.cache_n.min(gr.timings.prompt_n);
            let uncached_in = gr.timings.prompt_n - cache_read;
            Json(json!({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": gr.stop_sequence,
                "usage": {
                    "input_tokens": uncached_in,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cache_read,
                    "output_tokens": gr.timings.predicted_n
                }
            }))
            .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "type": "error", "error": { "type": "api_error", "message": e } })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "type": "error", "error": { "type": "api_error", "message": e.to_string() } })),
        )
            .into_response(),
    }
}

pub(crate) async fn anthropic_count_tokens(
    State(st): State<Arc<AppState>>,
    crate::body::Body(mut req): crate::body::Body<AnthropicReq>,
) -> Response {
    let images_ok = crate::documents::takes_images(&st, &req.model);
    if let Err(e) = crate::documents::expand_documents_async(&mut req.messages, images_ok).await {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": e } })),
        )
            .into_response();
    }
    let Some(entry) = st.find_model(&req.model) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "type": "error", "error": { "type": "not_found_error", "message": "model not found" } })),
        )
            .into_response();
    };
    let (tool_choice, tool_defs) = match prepare_tools(&req) {
        Ok(v) => v,
        Err(e) => return invalid_request(e),
    };
    let text = match cached_tokenizer(entry.path.clone()).await {
        // The prompt of the same request to /v1/messages.
        Some(tok) => {
            let fam = st.template_of(&entry.id, &tok);
            render(&st, &entry, fam, &req, &tool_choice, &tool_defs, st.takes_media(&entry)).prompt
        }
        None => anthropic_to_chat(&req, tools::ToolDialect::Hermes, &tool_choice, &tool_defs)
            .iter()
            .map(|m| crate::vision::plain_tool_tags(&m.content))
            .collect::<Vec<_>>()
            .join("\n"),
    };
    let fallback = text.len() / 4;
    let n = cached_token_count(entry.path.clone(), text, true).await.unwrap_or(fallback);
    Json(json!({ "input_tokens": n })).into_response()
}

/// The tokenizer of the GGUF at `path`. Opening the GGUF and building the tokenizer is blocking work, so it runs off the
/// async workers and is cached per model file.
pub(crate) async fn cached_tokenizer(path: std::path::PathBuf) -> Option<Arc<ocak_tok::Tokenizer>> {
    tokio::task::spawn_blocking(move || {
        static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<std::path::PathBuf, Arc<ocak_tok::Tokenizer>>>> =
            std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        let cached = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&path).cloned();
        if cached.is_some() {
            return cached;
        }
        let gf = ocak_gguf::GgufFile::open(&path).ok()?;
        let t = Arc::new(ocak_tok::Tokenizer::from_gguf(&gf).ok()?);
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 16 {
            guard.clear();
        }
        guard.insert(path, Arc::clone(&t));
        Some(t)
    })
    .await
    .ok()
    .flatten()
}

/// Token count of `text` with the tokenizer of the GGUF at `path`.
pub(crate) async fn cached_token_count(path: std::path::PathBuf, text: String, parse_special: bool) -> Option<usize> {
    let tok = cached_tokenizer(path).await?;
    tokio::task::spawn_blocking(move || tok.encode(&text, true, parse_special).len())
        .await
        .ok()
}

// Per-token SSE events are built from typed structs instead of `json!` Value trees
// (one allocation for the output string, no intermediate map).
#[derive(serde::Serialize)]
struct BlockDelta<'a> {
    #[serde(rename = "type")]
    ty: &'static str,
    index: usize,
    delta: DeltaBody<'a>,
}

#[derive(serde::Serialize)]
struct DeltaBody<'a> {
    #[serde(rename = "type")]
    ty: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
}

fn sse_block_delta(index: usize, thinking: bool, s: &str) -> String {
    let delta = if thinking {
        DeltaBody {
            ty: "thinking_delta",
            thinking: Some(s),
            text: None,
        }
    } else {
        DeltaBody {
            ty: "text_delta",
            thinking: None,
            text: Some(s),
        }
    };
    serde_json::to_string(&BlockDelta {
        ty: "content_block_delta",
        index,
        delta,
    })
    .unwrap_or_default()
}

/// `kind` is "thinking" or "text"; the block starts with that field empty.
fn sse_block_start(index: usize, kind: &'static str) -> String {
    format!(r#"{{"type":"content_block_start","index":{index},"content_block":{{"type":"{kind}","{kind}":""}}}}"#)
}

/// `signature_delta` sent just before a thinking block's `content_block_stop`.
fn sse_signature(index: usize, signature: &str) -> String {
    format!(r#"{{"type":"content_block_delta","index":{index},"delta":{{"type":"signature_delta","signature":"{signature}"}}}}"#)
}

fn sse_block_stop(index: usize) -> String {
    format!(r#"{{"type":"content_block_stop","index":{index}}}"#)
}
